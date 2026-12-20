//! Ultra-Fast MSB-First Deferred-Projection Unified Degree-3 Sumcheck for Peregrine.
//!
//! Zero-materialization architecture combining six exact algebraic optimizations:
//! 1. **MSB-first binding** matches `StructuredKaneNelson`'s outer-to-inner stage hierarchy (`J_{L-1} .. J_0`),
//!    running all upper-stage projection terms on tiny `<= 16,384`-element tables.
//! 2. **Exact Negacyclic Parseval NTT-Domain `s2` & `h_ntt` (ZERO `w2_ring` materialization!):**
//!    Eliminates the `805 MiB` `w2_ring` allocation and all `327,680` inverse NTTs by keeping `s2` and
//!    `h_w` in negacyclic NTT domain across all upper signature rounds (`0..n_upper`):
//!    - `sum_j w2_ring[j] * s2[j] == 512^{-1} * sum_s gt_ntt[s] * h_w[s] * s2_ntt[s]`
//!    - `sum_j s2[j]^2 == 256^{-1} * sum_{s=0}^{255} s2_ntt[s] * s2_ntt[511 ^ s]` (2x fewer muls!)
//!    Only `<= 8` inverse NTTs are run once at the Stage-0 handoff (`< 0.15 ms`)!
//! 3. **Pure-Integer Rounds 0, 1, AND 2 (`ZERO` `ExtElem`/`Gl2` allocation until `N/8`!):**
//!    Defers field-vector materialization all the way down to `N/8` (`4,096` sigs at 32K = 8x smaller
//!    than Round 0, cutting >2.6 GiB of DRAM allocation & page-fault traffic!), using pure 32-bit
//!    NEON `lincomb4_u32_12289` & `lincomb8_u32_12289` and ping-pong buffer reuse for `rd >= 4`!
//! 4. **Compact 4-element `e_compact`** (`128x` smaller than `e_pad`).
//! 5. **Rank-1 factored `w1_ring`** (`n_sigs`-element dot product instead of `N`).

use talon_math::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    gl_add, gl_from_i64, DeferredSknStateGl2, Gl2, Gl2Acc, SumcheckRoundDeg3Gl2,
    UnifiedSumcheckProofGl2,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::kn::structured::{DeferredSknState, SknProjection, StructuredKaneNelson};
use talon_math::sumcheck::generic::{SumcheckRoundDeg3, UnifiedSumcheckProof};
use talon_math::transcript::Transcript;

use crate::FALCON_N;

const PAR_THRESH: usize = 2048;
/// `256^{-1} mod 12289 = 12241` (`256 * 12241 = 3,133,696 = 255 * 12289 + 1`).
const INV_256_MOD_12289: u32 = 12241;

fn nthreads(work: usize) -> usize {
    if work < PAR_THRESH {
        1
    } else {
        talon_math::config::num_threads()
            .min(work / 1024)
            .max(1)
    }
}

#[inline(always)]
fn fast_mod_12289(v: i64, fp: ExtFieldParams) -> u32 {
    if v >= 0 && v < 12289 {
        v as u32
    } else if v >= -12288 && v < 0 {
        (v + 12289) as u32
    } else {
        fp.reduce_i64(v)
    }
}

#[inline(always)]
fn fold_ext(v0: ExtElem, v1: ExtElem, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == v1 {
        v0
    } else {
        v0.add(r.mul(v1.sub(v0, fp), fp), fp)
    }
}

#[inline(always)]
fn fold_i64(v0: i64, v1: i64, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == 0 && v1 == 0 {
        return ExtElem::ZERO;
    }
    let diff = v1 - v0;
    let mut res = if diff == 0 {
        ExtElem::ZERO
    } else {
        r.scale_base(fast_mod_12289(diff, fp), fp)
    };
    if v0 != 0 {
        let v0_m = fast_mod_12289(v0, fp);
        let c0 = res.c[0] + v0_m;
        res.c[0] = if c0 >= fp.p { c0 - fp.p } else { c0 };
    }
    res
}

#[inline(always)]
fn fold4_i64_ext(x: [i64; 4], b: [ExtElem; 4], fp: ExtFieldParams) -> ExtElem {
    if (x[0] | x[1] | x[2] | x[3]) == 0 {
        return ExtElem::ZERO;
    }
    ExtElem::lincomb4_u32_12289(
        b,
        [
            fast_mod_12289(x[0], fp),
            fast_mod_12289(x[1], fp),
            fast_mod_12289(x[2], fp),
            fast_mod_12289(x[3], fp),
        ],
        fp,
    )
}

#[inline(always)]
fn fold8_i64_ext(x: [i64; 8], b: &[ExtElem; 8], fp: ExtFieldParams) -> ExtElem {
    if (x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7]) == 0 {
        return ExtElem::ZERO;
    }
    ExtElem::lincomb8_u32_12289(
        b,
        [
            fast_mod_12289(x[0], fp),
            fast_mod_12289(x[1], fp),
            fast_mod_12289(x[2], fp),
            fast_mod_12289(x[3], fp),
            fast_mod_12289(x[4], fp),
            fast_mod_12289(x[5], fp),
            fast_mod_12289(x[6], fp),
            fast_mod_12289(x[7], fp),
        ],
        fp,
    )
}

#[inline(always)]
fn fold8_u16_ext(x: [u16; 8], b: &[ExtElem; 8], fp: ExtFieldParams) -> ExtElem {
    ExtElem::lincomb8_u32_12289(
        b,
        [
            x[0] as u32,
            x[1] as u32,
            x[2] as u32,
            x[3] as u32,
            x[4] as u32,
            x[5] as u32,
            x[6] as u32,
            x[7] as u32,
        ],
        fp,
    )
}

fn intt_ext_512(slots: &[ExtElem], ntt: &NttPlan, fp: ExtFieldParams) -> Vec<ExtElem> {
    let mut poly = vec![ExtElem::ZERO; FALCON_N];
    let mut buf = [0i32; FALCON_N];
    for d in 0..fp.deg {
        for s in 0..FALCON_N {
            buf[s] = slots[s].c[d] as i32;
        }
        ntt.inverse(&mut buf);
        for j in 0..FALCON_N {
            poly[j].c[d] = fast_mod_12289(buf[j] as i64, fp);
        }
    }
    poly
}

fn hw_ntt_to_w2_ring_512(
    hw_slots: &[ExtElem],
    gt_ntt: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> Vec<ExtElem> {
    let prod_slots: Vec<ExtElem> = (0..FALCON_N)
        .map(|s| gt_ntt[s].mul(hw_slots[s], fp))
        .collect();
    let prod = intt_ext_512(&prod_slots, ntt, fp);
    let mut row = vec![ExtElem::ZERO; FALCON_N];
    row[0] = prod[0];
    for j in 1..FALCON_N {
        row[j] = prod[FALCON_N - j].neg(fp);
    }
    row
}

/// Zero-materialization Prime-0 Falcon ring context using exact negacyclic Parseval NTT domain!
pub struct FalconRingMsbCtx<'a> {
    pub eq_sig_scaled: Vec<ExtElem>,
    pub eq_coef: Vec<ExtElem>,
    pub h_ntt: &'a [u16],
    pub ntt: &'a NttPlan,
}

fn build_gt_ntt_and_alpha(
    eq_coef: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>) {
    let p = fp.p as i64;
    let mut gt_ntt = vec![ExtElem::ZERO; FALCON_N];
    let mut buf = [0i32; FALCON_N];
    for d in 0..fp.deg {
        buf[0] = eq_coef[0].c[d] as i32;
        for k in 1..FALCON_N {
            let v = eq_coef[k].c[d] as i64;
            buf[FALCON_N - k] = if v == 0 { 0 } else { (p - v) as i32 };
        }
        ntt.forward(&mut buf);
        for s in 0..FALCON_N {
            gt_ntt[s].c[d] = fast_mod_12289(buf[s] as i64, fp);
        }
    }
    let inv_n = ntt.n_inv;
    let alpha: Vec<ExtElem> = gt_ntt.iter().map(|&g| g.scale_base(inv_n, fp)).collect();
    (gt_ntt, alpha)
}

fn compute_s2_ntt_par(s2_flat: &[i64], n_sigs: usize, ntt: &NttPlan, fp: ExtFieldParams) -> Vec<u16> {
    let mut s2_ntt = vec![0u16; n_sigs * FALCON_N];
    let nt = nthreads(n_sigs * 16).min(n_sigs).max(1);
    let ch = (n_sigs + nt - 1) / nt;
    talon_math::config::par_scope(|s| {
        for (tid, dst_ch) in s2_ntt.chunks_mut(ch * FALCON_N).enumerate() {
            let s_start = tid * ch;
            let s_cnt = dst_ch.len() / FALCON_N;
            s.spawn(move || {
                let mut buf = [0i32; FALCON_N];
                for li in 0..s_cnt {
                    let i = s_start + li;
                    let src = &s2_flat[i * FALCON_N..(i + 1) * FALCON_N];
                    for j in 0..FALCON_N {
                        buf[j] = src[j] as i32;
                    }
                    ntt.forward(&mut buf);
                    let dst = &mut dst_ch[li * FALCON_N..(li + 1) * FALCON_N];
                    for k in 0..FALCON_N {
                        dst[k] = fast_mod_12289(buf[k] as i64, fp) as u16;
                    }
                }
            });
        }
    });
    s2_ntt
}

/// Run the MSB-first deferred-projection unified degree-3 sumcheck for Prime 0 (`12289`).
#[allow(clippy::too_many_arguments)]
pub fn prove_peregrine_msb_deferred(
    mut e_norm: Vec<ExtElem>,
    s1_flat: &[i64],
    s2_flat: &[i64],
    e_compact_i64: &[i64],
    skn: &StructuredKaneNelson,
    projs: [&SknProjection; 3],
    lams: [&[ExtElem]; 3],
    mut ring_ctx: Option<FalconRingMsbCtx<'_>>,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (UnifiedSumcheckProof, Vec<ExtElem>) {
    let n_sigs = e_norm.len();
    let n = n_sigs * FALCON_N;
    assert_eq!(s1_flat.len(), n);
    assert_eq!(s2_flat.len(), n);
    assert_eq!(e_compact_i64.len(), n_sigs * 4);
    assert!(n.is_power_of_two() && n >= FALCON_N);
    let n_vars = n.trailing_zeros() as usize;
    let j0 = skn.stage_j[0];
    let s0_vars = j0.trailing_zeros() as usize;
    let n_upper = n_vars - s0_vars;
    assert!(j0 >= FALCON_N);

    let mut skn_states = [
        DeferredSknState::new(skn, projs[0], lams[0], fp),
        DeferredSknState::new(skn, projs[1], lams[1], fp),
        DeferredSknState::new(skn, projs[2], lams[2], fp),
    ];

    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);

    let prof = false;
    let t_s0 = std::time::Instant::now();
    let (gt_ntt, alpha, s2_ntt, es_orig, mut s1_dot_c) = if let Some(rc) = ring_ctx.as_ref() {
        let (gt, al) = build_gt_ntt_and_alpha(&rc.eq_coef, rc.ntt, fp);
        let s2n = compute_s2_ntt_par(s2_flat, n_sigs, rc.ntt, fp);
        let es_o = rc.eq_sig_scaled.clone();

        let mut dots = vec![ExtElem::ZERO; n_sigs];
        let nt = nthreads(n_sigs * 16).min(n_sigs).max(1);
        let ch = (n_sigs + nt - 1) / nt;
        let eq_c = rc.eq_coef.as_slice();
        talon_math::config::par_scope(|s| {
            for (tid, dst_ch) in dots.chunks_mut(ch).enumerate() {
                let s_start = tid * ch;
                s.spawn(move || {
                    for (loc, slot) in dst_ch.iter_mut().enumerate() {
                        let i = s_start + loc;
                        let row = &s1_flat[i * FALCON_N..(i + 1) * FALCON_N];
                        let mut acc = ExtAcc::ZERO;
                        for j in 0..FALCON_N {
                            let v = row[j];
                            if v != 0 {
                                acc.add_scaled_u32(eq_c[j], fast_mod_12289(v, fp), fp.deg);
                            }
                        }
                        *slot = acc.finalize(fp);
                    }
                });
            }
        });
        (gt, al, s2n, es_o, Some(dots))
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), None)
    };
    let ms_pre = if prof { t_s0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
    let mut t_rd = std::time::Instant::now();
    let (mut ms_r0, mut ms_r1, mut ms_r2, mut ms_r3, mut ms_r4p) = (0.0, 0.0, 0.0, 0.0, 0.0);

    let fold_e_compact_ext = |src: &[ExtElem], r: ExtElem| -> Vec<ExtElem> {
        let half = src.len() / 2;
        let mut dst = vec![ExtElem::ZERO; half];
        for i in 0..half {
            dst[i] = fold_ext(src[i], src[i + half], r, fp);
        }
        dst
    };

    let mut s1_ext: Vec<ExtElem> = Vec::new();
    let mut s2_ext: Vec<ExtElem> = Vec::new();
    let mut s2_ntt_ext: Vec<ExtElem> = Vec::new();
    let mut hw_ntt_ext: Vec<ExtElem> = Vec::new();
    let mut e_comp_ext: Vec<ExtElem>;
    let mut w2_stage0_ring: Vec<ExtElem> = Vec::new();

    if n_upper > 0 {
        // =========================================================================
        // ROUND 0 (PURE INTEGER i64 NORM + ZERO-ALLOC NTT-DOMAIN RING)
        // =========================================================================
        let half_sigs = n_sigs / 2;
        let half_n = n / 2;
        let nt0 = nthreads(half_n).min(half_sigs).max(1);
        let sig_chunk = (half_sigs + nt0 - 1) / nt0;
        let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt0];

        let h_ntt_ref = ring_ctx.as_ref().map(|rc| rc.h_ntt);
        let s2_ntt_ref = if ring_ctx.is_some() { Some(s2_ntt.as_slice()) } else { None };
        let alpha_ref = &alpha;
        let eq_sig_ref = ring_ctx.as_ref().map(|rc| rc.eq_sig_scaled.as_slice());
        let s1_dot_ref = s1_dot_c.as_deref();
        let e_norm_ref = &e_norm;

        talon_math::config::par_scope(|s| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let s_start = tid * sig_chunk;
                let s_end = (s_start + sig_chunk).min(half_sigs);
                if s_start >= s_end {
                    continue;
                }
                s.spawn(move || {
                    let mut a0 = ExtAcc::ZERO;
                    let mut a2 = ExtAcc::ZERO;
                    let mut a3 = ExtAcc::ZERO;
                    for i in s_start..s_end {
                        let i2 = i + half_sigs;
                        let en0 = e_norm_ref[i];
                        let en1 = e_norm_ref[i2];
                        let den = en1.sub(en0, fp);
                        let en2 = en1.add(den, fp);
                        let en3 = en2.add(den, fp);

                        let base0 = i * FALCON_N;
                        let base1 = i2 * FALCON_N;
                        let r1_0 = &s1_flat[base0..base0 + FALCON_N];
                        let r1_1 = &s1_flat[base1..base1 + FALCON_N];
                        let r2_0 = &s2_flat[base0..base0 + FALCON_N];
                        let r2_1 = &s2_flat[base1..base1 + FALCON_N];
                        let ec0 = &e_compact_i64[i * 4..i * 4 + 4];
                        let ec1 = &e_compact_i64[i2 * 4..i2 * 4 + 4];

                        let mut q0_i: i64 = 0;
                        let mut q2_i: i64 = 0;
                        let mut q3_i: i64 = 0;
                        for j in 0..FALCON_N {
                            let u0 = r1_0[j];
                            let u1 = r1_1[j];
                            let du = u1 - u0;
                            let u2 = u1 + du;
                            let u3 = u2 + du;
                            q0_i += u0 * u0;
                            q2_i += u2 * u2;
                            q3_i += u3 * u3;

                            let v0 = r2_0[j];
                            let v1 = r2_1[j];
                            let dv = v1 - v0;
                            let v2 = v1 + dv;
                            let v3 = v2 + dv;
                            q0_i += v0 * v0;
                            q2_i += v2 * v2;
                            q3_i += v3 * v3;
                        }
                        for c in 0..4 {
                            let u0 = ec0[c];
                            let u1 = ec1[c];
                            let du = u1 - u0;
                            let u2 = u1 + du;
                            let u3 = u2 + du;
                            q0_i += u0 * u0;
                            q2_i += u2 * u2;
                            q3_i += u3 * u3;
                        }
                        a0.add_scaled_u32(en0, fp.reduce_i64(q0_i), fp.deg);
                        a2.add_scaled_u32(en2, fp.reduce_i64(q2_i), fp.deg);
                        a3.add_scaled_u32(en3, fp.reduce_i64(q3_i), fp.deg);

                        if let (Some(hn), Some(sn), Some(eqs), Some(s1d)) =
                            (h_ntt_ref, s2_ntt_ref, eq_sig_ref, s1_dot_ref)
                        {
                            let es0 = eqs[i];
                            let es1 = eqs[i2];
                            let des = es1.sub(es0, fp);
                            let es2 = es1.add(des, fp);
                            let es3 = es2.add(des, fp);
                            let d0 = s1d[i];
                            let d1 = s1d[i2];
                            let dd = d1.sub(d0, fp);
                            let d2 = d1.add(dd, fp);
                            let d3 = d2.add(dd, fp);
                            a0.add_assign(es0.mul(d0, fp), fp.deg);
                            a2.add_assign(es2.mul(d2, fp), fp.deg);
                            a3.add_assign(es3.mul(d3, fp), fp.deg);

                            let h0 = &hn[base0..base0 + FALCON_N];
                            let h1 = &hn[base1..base1 + FALCON_N];
                            let s0 = &sn[base0..base0 + FALCON_N];
                            let s1 = &sn[base1..base1 + FALCON_N];
                            let mut c00 = ExtAcc::ZERO;
                            let mut c01 = ExtAcc::ZERO;
                            let mut c10 = ExtAcc::ZERO;
                            let mut c11 = ExtAcc::ZERO;
                            for k in 0..FALCON_N {
                                let al = alpha_ref[k];
                                let hk0 = h0[k] as u32;
                                let hk1 = h1[k] as u32;
                                let sk0 = s0[k] as u32;
                                let sk1 = s1[k] as u32;
                                c00.add_scaled_u32(al, fp.reduce_u32(hk0 * sk0), fp.deg);
                                c01.add_scaled_u32(al, fp.reduce_u32(hk0 * sk1), fp.deg);
                                c10.add_scaled_u32(al, fp.reduce_u32(hk1 * sk0), fp.deg);
                                c11.add_scaled_u32(al, fp.reduce_u32(hk1 * sk1), fp.deg);
                            }
                            let d00 = c00.finalize(fp);
                            let d01 = c01.finalize(fp);
                            let d10 = c10.finalize(fp);
                            let d11 = c11.finalize(fp);
                            a0.add_assign(es0.mul(d00, fp), fp.deg);
                            let t2_1 = d11.scale_base(4, fp).sub(d10.scale_base(2, fp), fp);
                            let t2_0 = d00.sub(d01.scale_base(2, fp), fp);
                            a2.add_assign(es1.mul(t2_1, fp), fp.deg);
                            a2.add_assign(es0.mul(t2_0, fp), fp.deg);
                            let t3_1 = d11.scale_base(9, fp).sub(d10.scale_base(6, fp), fp);
                            let t3_0 = d00.scale_base(4, fp).sub(d01.scale_base(6, fp), fp);
                            a3.add_assign(es1.mul(t3_1, fp), fp.deg);
                            a3.add_assign(es0.mul(t3_0, fp), fp.deg);
                        }
                    }
                    *slot = (a0, a2, a3);
                });
            }
        });

        let mut t0 = ExtAcc::ZERO;
        let mut t2 = ExtAcc::ZERO;
        let mut t3 = ExtAcc::ZERO;
        for (a0, a2, a3) in &partials {
            t0.add_acc(a0, fp.deg);
            t2.add_acc(a2, fp.deg);
            t3.add_acc(a3, fp.deg);
        }
        for st in &skn_states {
            let (p0, p2, p3) = st.round_evals();
            t0.add_assign(p0, fp.deg);
            t2.add_assign(p2, fp.deg);
            t3.add_assign(p3, fp.deg);
        }

        let g0 = t0.finalize(fp);
        let g2 = t2.finalize(fp);
        let g3 = t3.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        tr.absorb_ext(label, &g3, fp);
        let r0 = tr.challenge_ext(label, fp);
        let mut r_prev = r0;
        rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
        ch_msb.push(r0);

        for st in &mut skn_states {
            st.fold_round(r0);
        }
        for i in 0..half_sigs {
            e_norm[i] = fold_ext(e_norm[i], e_norm[i + half_sigs], r0, fp);
        }
        e_norm.truncate(half_sigs);
        e_comp_ext = (0..half_sigs * 4)
            .map(|i| fold_i64(e_compact_i64[i], e_compact_i64[i + half_sigs * 4], r0, fp))
            .collect();
        if let (Some(rc), Some(s1d)) = (ring_ctx.as_mut(), s1_dot_c.as_mut()) {
            for i in 0..half_sigs {
                rc.eq_sig_scaled[i] =
                    fold_ext(rc.eq_sig_scaled[i], rc.eq_sig_scaled[i + half_sigs], r0, fp);
                s1d[i] = fold_ext(s1d[i], s1d[i + half_sigs], r0, fp);
            }
            rc.eq_sig_scaled.truncate(half_sigs);
            s1d.truncate(half_sigs);
        }
        if prof {
            ms_r0 = t_rd.elapsed().as_secs_f64() * 1000.0;
            t_rd = std::time::Instant::now();
        }

        // =========================================================================
        // ROUND 1 (PURE INTEGER i64 NORM + L2-RESIDENT NTT-DOMAIN RING, ZERO ALLOC!)
        // =========================================================================
        let mut r1 = ExtElem::ZERO;
        if n_upper >= 2 {
            let cur_sigs = e_norm.len(); // n_sigs / 2
            let half_sigs = cur_sigs / 2;
            let half_n = half_sigs * FALCON_N;
            let nt1 = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt1 - 1) / nt1;

            let om_r0 = ExtElem::one().sub(r0, fp);
            let r0_sq = r0.square(fp);
            let two_r0 = r0.add(r0, fp);

            let mut partials1 = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt1];
            let has_ring = ring_ctx.is_some();
            let mut ring_partials: Vec<Vec<ExtAcc>> = if has_ring {
                (0..nt1).map(|_| vec![ExtAcc::ZERO; 6 * FALCON_N]).collect()
            } else {
                Vec::new()
            };

            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;
            let h_ntt_ref = ring_ctx.as_ref().map(|rc| rc.h_ntt);
            let s2_ntt_ref = if has_ring { Some(s2_ntt.as_slice()) } else { None };
            let es_orig_ref = &es_orig;

            talon_math::config::par_scope(|s| {
                let mut ring_it = ring_partials.iter_mut();
                for (tid, slot) in partials1.iter_mut().enumerate() {
                    let s_start = tid * sig_chunk;
                    let s_end = (s_start + sig_chunk).min(half_sigs);
                    let r_buf = if has_ring { ring_it.next() } else { None };
                    if s_start >= s_end {
                        continue;
                    }
                    s.spawn(move || {
                        let mut a0 = ExtAcc::ZERO;
                        let mut a2 = ExtAcc::ZERO;
                        let mut a3 = ExtAcc::ZERO;
                        let mut r_buf = r_buf;

                        for i in s_start..s_end {
                            let i2 = i + half_sigs;
                            let en0 = e_norm_ref[i];
                            let en1 = e_norm_ref[i2];
                            let den = en1.sub(en0, fp);
                            let en2 = en1.add(den, fp);
                            let en3 = en2.add(den, fp);

                            let mut q0 = ExtAcc::ZERO;
                            let mut q2 = ExtAcc::ZERO;
                            let mut q3 = ExtAcc::ZERO;

                            for c in 0..4 {
                                let v0 = e_comp_ref[i * 4 + c];
                                let v1 = e_comp_ref[i2 * 4 + c];
                                if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                    continue;
                                }
                                let dv = v1.sub(v0, fp);
                                let v2 = v1.add(dv, fp);
                                let v3 = v2.add(dv, fp);
                                q0.add_assign(v0.square(fp), fp.deg);
                                q2.add_assign(v2.square(fp), fp.deg);
                                q3.add_assign(v3.square(fp), fp.deg);
                            }

                            let k0 = i * FALCON_N;
                            let k1 = (i + cur_sigs) * FALCON_N;
                            let k2 = i2 * FALCON_N;
                            let k3 = (i2 + cur_sigs) * FALCON_N;

                            let (mut aa0, mut ab0, mut bb0) = (0i64, 0i64, 0i64);
                            let (mut aa2, mut ab2, mut bb2) = (0i64, 0i64, 0i64);
                            let (mut aa3, mut ab3, mut bb3) = (0i64, 0i64, 0i64);

                            for src in [s1_flat, s2_flat] {
                                let x0 = &src[k0..k0 + FALCON_N];
                                let x1 = &src[k1..k1 + FALCON_N];
                                let x2 = &src[k2..k2 + FALCON_N];
                                let x3 = &src[k3..k3 + FALCON_N];
                                for j in 0..FALCON_N {
                                    let p0 = x0[j];
                                    let dq0 = x1[j] - p0;
                                    let p1 = x2[j];
                                    let dq1 = x3[j] - p1;
                                    let dp = p1 - p0;
                                    let ddq = dq1 - dq0;
                                    let p2 = p1 + dp;
                                    let dq2 = dq1 + ddq;
                                    let p3 = p2 + dp;
                                    let dq3 = dq2 + ddq;

                                    aa0 += p0 * p0;
                                    ab0 += p0 * dq0;
                                    bb0 += dq0 * dq0;

                                    aa2 += p2 * p2;
                                    ab2 += p2 * dq2;
                                    bb2 += dq2 * dq2;

                                    aa3 += p3 * p3;
                                    ab3 += p3 * dq3;
                                    bb3 += dq3 * dq3;
                                }
                            }

                            let add_poly_r0 = |acc: &mut ExtAcc, aa: i64, ab: i64, bb: i64| {
                                acc.c[0] += fp.reduce_i64(aa) as u64;
                                acc.add_scaled_u32(two_r0, fp.reduce_i64(ab), fp.deg);
                                acc.add_scaled_u32(r0_sq, fp.reduce_i64(bb), fp.deg);
                            };
                            add_poly_r0(&mut q0, aa0, ab0, bb0);
                            add_poly_r0(&mut q2, aa2, ab2, bb2);
                            add_poly_r0(&mut q3, aa3, ab3, bb3);

                            a0.add_assign(en0.mul(q0.finalize(fp), fp), fp.deg);
                            a2.add_assign(en2.mul(q2.finalize(fp), fp), fp.deg);
                            a3.add_assign(en3.mul(q3.finalize(fp), fp), fp.deg);

                            if let (Some(hn), Some(sn), Some(rb)) =
                                (h_ntt_ref, s2_ntt_ref, r_buf.as_deref_mut())
                            {
                                let w_a = om_r0.mul(es_orig_ref[i], fp);
                                let w_b = r0.mul(es_orig_ref[i + cur_sigs], fp);
                                let w_c = om_r0.mul(es_orig_ref[i2], fp);
                                let w_d = r0.mul(es_orig_ref[i2 + cur_sigs], fp);

                                let h0 = &hn[k0..k0 + FALCON_N];
                                let h1 = &hn[k1..k1 + FALCON_N];
                                let h2 = &hn[k2..k2 + FALCON_N];
                                let h3 = &hn[k3..k3 + FALCON_N];
                                let s0 = &sn[k0..k0 + FALCON_N];
                                let s1 = &sn[k1..k1 + FALCON_N];
                                let s2 = &sn[k2..k2 + FALCON_N];
                                let s3 = &sn[k3..k3 + FALCON_N];

                                for sl in 0..FALCON_N {
                                    let hw0 = w_a
                                        .scale_base(h0[sl] as u32, fp)
                                        .add(w_b.scale_base(h1[sl] as u32, fp), fp);
                                    let hw1 = w_c
                                        .scale_base(h2[sl] as u32, fp)
                                        .add(w_d.scale_base(h3[sl] as u32, fp), fp);
                                    let dhw = hw1.sub(hw0, fp);
                                    let hw2 = hw1.add(dhw, fp);
                                    let hw3 = hw2.add(dhw, fp);

                                    let u0 = s0[sl] as i32;
                                    let v0 = s1[sl] as i32;
                                    let u1 = s2[sl] as i32;
                                    let v1 = s3[sl] as i32;
                                    let u2 = fp.reduce_u32((2 * u1 - u0 + 12289) as u32);
                                    let v2 = fp.reduce_u32((2 * v1 - v0 + 12289) as u32);
                                    let u3 = fp.reduce_u32((3 * u1 - 2 * u0 + 24578) as u32);
                                    let v3 = fp.reduce_u32((3 * v1 - 2 * v0 + 24578) as u32);

                                    rb[sl].add_scaled_u32(hw0, u0 as u32, fp.deg);
                                    rb[FALCON_N + sl].add_scaled_u32(hw0, v0 as u32, fp.deg);
                                    rb[2 * FALCON_N + sl].add_scaled_u32(hw2, u2, fp.deg);
                                    rb[3 * FALCON_N + sl].add_scaled_u32(hw2, v2, fp.deg);
                                    rb[4 * FALCON_N + sl].add_scaled_u32(hw3, u3, fp.deg);
                                    rb[5 * FALCON_N + sl].add_scaled_u32(hw3, v3, fp.deg);
                                }
                            }
                        }
                        *slot = (a0, a2, a3);
                    });
                }
            });

            let mut t0 = ExtAcc::ZERO;
            let mut t2 = ExtAcc::ZERO;
            let mut t3 = ExtAcc::ZERO;
            for (a0, a2, a3) in &partials1 {
                t0.add_acc(a0, fp.deg);
                t2.add_acc(a2, fp.deg);
                t3.add_acc(a3, fp.deg);
            }
            if has_ring {
                let mut dot_u = [ExtAcc::ZERO; 3];
                let mut dot_v = [ExtAcc::ZERO; 3];
                for sl in 0..FALCON_N {
                    let al = alpha[sl];
                    for t_idx in 0..3 {
                        let mut su = ExtAcc::ZERO;
                        let mut sv = ExtAcc::ZERO;
                        for rb in &ring_partials {
                            su.add_acc(&rb[(2 * t_idx) * FALCON_N + sl], fp.deg);
                            sv.add_acc(&rb[(2 * t_idx + 1) * FALCON_N + sl], fp.deg);
                        }
                        dot_u[t_idx].add_assign(al.mul(su.finalize(fp), fp), fp.deg);
                        dot_v[t_idx].add_assign(al.mul(sv.finalize(fp), fp), fp.deg);
                    }
                }
                t0.add_assign(om_r0.mul(dot_u[0].finalize(fp), fp), fp.deg);
                t0.add_assign(r0.mul(dot_v[0].finalize(fp), fp), fp.deg);
                t2.add_assign(om_r0.mul(dot_u[1].finalize(fp), fp), fp.deg);
                t2.add_assign(r0.mul(dot_v[1].finalize(fp), fp), fp.deg);
                t3.add_assign(om_r0.mul(dot_u[2].finalize(fp), fp), fp.deg);
                t3.add_assign(r0.mul(dot_v[2].finalize(fp), fp), fp.deg);
            }
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_ref(), s1_dot_c.as_ref()) {
                for i in 0..half_sigs {
                    let es0 = rc.eq_sig_scaled[i];
                    let es1 = rc.eq_sig_scaled[i + half_sigs];
                    let des = es1.sub(es0, fp);
                    let es2 = es1.add(des, fp);
                    let es3 = es2.add(des, fp);
                    let d0 = s1d[i];
                    let d1 = s1d[i + half_sigs];
                    let dd = d1.sub(d0, fp);
                    let d2 = d1.add(dd, fp);
                    let d3 = d2.add(dd, fp);
                    t0.add_assign(es0.mul(d0, fp), fp.deg);
                    t2.add_assign(es2.mul(d2, fp), fp.deg);
                    t3.add_assign(es3.mul(d3, fp), fp.deg);
                }
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0, fp.deg);
                t2.add_assign(p2, fp.deg);
                t3.add_assign(p3, fp.deg);
            }

            let g0 = t0.finalize(fp);
            let g2 = t2.finalize(fp);
            let g3 = t3.finalize(fp);
            tr.absorb_ext(label, &g0, fp);
            tr.absorb_ext(label, &g2, fp);
            tr.absorb_ext(label, &g3, fp);
            r1 = tr.challenge_ext(label, fp);
            r_prev = r1;
            rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
            ch_msb.push(r1);

            for st in &mut skn_states {
                st.fold_round(r1);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_ext(e_norm[i], e_norm[i + half_sigs], r1, fp);
            }
            e_norm.truncate(half_sigs);
            e_comp_ext = fold_e_compact_ext(&e_comp_ext, r1);
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_mut(), s1_dot_c.as_mut()) {
                for i in 0..half_sigs {
                    rc.eq_sig_scaled[i] =
                        fold_ext(rc.eq_sig_scaled[i], rc.eq_sig_scaled[i + half_sigs], r1, fp);
                    s1d[i] = fold_ext(s1d[i], s1d[i + half_sigs], r1, fp);
                }
                rc.eq_sig_scaled.truncate(half_sigs);
                s1d.truncate(half_sigs);
            }
            if prof {
                ms_r1 = t_rd.elapsed().as_secs_f64() * 1000.0;
                t_rd = std::time::Instant::now();
            }
        }

        // =========================================================================
        // ROUND 2 (PURE INTEGER i64 NORM + NEON `lincomb4` NTT RING, ZERO 603 MiB ALLOC!)
        // =========================================================================
        let om_r0 = ExtElem::one().sub(r0, fp);
        let om_r1 = ExtElem::one().sub(r1, fp);
        let b4 = [
            om_r0.mul(om_r1, fp),
            om_r0.mul(r1, fp),
            r0.mul(om_r1, fp),
            r0.mul(r1, fp),
        ];
        let mut r2 = ExtElem::ZERO;
        if n_upper >= 3 {
            let cur_sigs = e_norm.len(); // n_sigs / 4
            let half_sigs = cur_sigs / 2; // n_sigs / 8
            let half_n = half_sigs * FALCON_N;
            let nt2 = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt2 - 1) / nt2;

            // Precompute 10 symmetric quadratic basis constants:
            // diag: b4[a]^2 (4), off-diag: 2 * b4[a] * b4[b] (6)
            let b_sq = [
                b4[0].square(fp),
                b4[1].square(fp),
                b4[2].square(fp),
                b4[3].square(fp),
            ];
            let b_2p = [
                b4[0].mul(b4[1], fp).scale_base(2, fp), // (0,1)
                b4[0].mul(b4[2], fp).scale_base(2, fp), // (0,2)
                b4[0].mul(b4[3], fp).scale_base(2, fp), // (0,3)
                b4[1].mul(b4[2], fp).scale_base(2, fp), // (1,2)
                b4[1].mul(b4[3], fp).scale_base(2, fp), // (1,3)
                b4[2].mul(b4[3], fp).scale_base(2, fp), // (2,3)
            ];

            let mut partials2 = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt2];
            let has_ring = ring_ctx.is_some();
            // 12 * 512 ExtAccs per thread = 576 KiB (3 evals * 4 basis terms!)
            let mut ring_partials: Vec<Vec<ExtAcc>> = if has_ring {
                (0..nt2).map(|_| vec![ExtAcc::ZERO; 12 * FALCON_N]).collect()
            } else {
                Vec::new()
            };

            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;
            let h_ntt_ref = ring_ctx.as_ref().map(|rc| rc.h_ntt);
            let s2_ntt_ref = if has_ring { Some(s2_ntt.as_slice()) } else { None };
            let es_orig_ref = &es_orig;
            let cur_n = cur_sigs * FALCON_N;

            talon_math::config::par_scope(|s| {
                let mut ring_it = ring_partials.iter_mut();
                for (tid, slot) in partials2.iter_mut().enumerate() {
                    let s_start = tid * sig_chunk;
                    let s_end = (s_start + sig_chunk).min(half_sigs);
                    let r_buf = if has_ring { ring_it.next() } else { None };
                    if s_start >= s_end {
                        continue;
                    }
                    s.spawn(move || {
                        let mut a0 = ExtAcc::ZERO;
                        let mut a2 = ExtAcc::ZERO;
                        let mut a3 = ExtAcc::ZERO;
                        let mut r_buf = r_buf;

                        for i in s_start..s_end {
                            let i2 = i + half_sigs;
                            let en0 = e_norm_ref[i];
                            let en1 = e_norm_ref[i2];
                            let den = en1.sub(en0, fp);
                            let en2 = en1.add(den, fp);
                            let en3 = en2.add(den, fp);

                            let mut q0 = ExtAcc::ZERO;
                            let mut q2 = ExtAcc::ZERO;
                            let mut q3 = ExtAcc::ZERO;

                            for c in 0..4 {
                                let v0 = e_comp_ref[i * 4 + c];
                                let v1 = e_comp_ref[i2 * 4 + c];
                                if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                    continue;
                                }
                                let dv = v1.sub(v0, fp);
                                let v2 = v1.add(dv, fp);
                                let v3 = v2.add(dv, fp);
                                q0.add_assign(v0.square(fp), fp.deg);
                                q2.add_assign(v2.square(fp), fp.deg);
                                q3.add_assign(v3.square(fp), fp.deg);
                            }

                            let off_lo = i * FALCON_N;
                            let off_hi = i2 * FALCON_N;
                            let mut s0_sq = [0i64; 4];
                            let mut s0_cr = [0i64; 6];
                            let mut s2_sq = [0i64; 4];
                            let mut s2_cr = [0i64; 6];
                            let mut s3_sq = [0i64; 4];
                            let mut s3_cr = [0i64; 6];

                            for src in [s1_flat, s2_flat] {
                                let lo0 = &src[off_lo..off_lo + FALCON_N];
                                let lo1 = &src[off_lo + cur_n..off_lo + cur_n + FALCON_N];
                                let lo2 = &src[off_lo + 2 * cur_n..off_lo + 2 * cur_n + FALCON_N];
                                let lo3 = &src[off_lo + 3 * cur_n..off_lo + 3 * cur_n + FALCON_N];
                                let hi0 = &src[off_hi..off_hi + FALCON_N];
                                let hi1 = &src[off_hi + cur_n..off_hi + cur_n + FALCON_N];
                                let hi2 = &src[off_hi + 2 * cur_n..off_hi + 2 * cur_n + FALCON_N];
                                let hi3 = &src[off_hi + 3 * cur_n..off_hi + 3 * cur_n + FALCON_N];

                                for j in 0..FALCON_N {
                                    let p00 = lo0[j];
                                    let p01 = lo1[j];
                                    let p02 = lo2[j];
                                    let p03 = lo3[j];
                                    let p10 = hi0[j];
                                    let p11 = hi1[j];
                                    let p12 = hi2[j];
                                    let p13 = hi3[j];

                                    s0_sq[0] += p00 * p00;
                                    s0_sq[1] += p01 * p01;
                                    s0_sq[2] += p02 * p02;
                                    s0_sq[3] += p03 * p03;
                                    s0_cr[0] += p00 * p01;
                                    s0_cr[1] += p00 * p02;
                                    s0_cr[2] += p00 * p03;
                                    s0_cr[3] += p01 * p02;
                                    s0_cr[4] += p01 * p03;
                                    s0_cr[5] += p02 * p03;

                                    let d0 = p10 - p00;
                                    let d1 = p11 - p01;
                                    let d2 = p12 - p02;
                                    let d3 = p13 - p03;
                                    let x0 = p10 + d0;
                                    let x1 = p11 + d1;
                                    let x2 = p12 + d2;
                                    let x3 = p13 + d3;

                                    s2_sq[0] += x0 * x0;
                                    s2_sq[1] += x1 * x1;
                                    s2_sq[2] += x2 * x2;
                                    s2_sq[3] += x3 * x3;
                                    s2_cr[0] += x0 * x1;
                                    s2_cr[1] += x0 * x2;
                                    s2_cr[2] += x0 * x3;
                                    s2_cr[3] += x1 * x2;
                                    s2_cr[4] += x1 * x3;
                                    s2_cr[5] += x2 * x3;

                                    let y0 = x0 + d0;
                                    let y1 = x1 + d1;
                                    let y2 = x2 + d2;
                                    let y3 = x3 + d3;

                                    s3_sq[0] += y0 * y0;
                                    s3_sq[1] += y1 * y1;
                                    s3_sq[2] += y2 * y2;
                                    s3_sq[3] += y3 * y3;
                                    s3_cr[0] += y0 * y1;
                                    s3_cr[1] += y0 * y2;
                                    s3_cr[2] += y0 * y3;
                                    s3_cr[3] += y1 * y2;
                                    s3_cr[4] += y1 * y3;
                                    s3_cr[5] += y2 * y3;
                                }
                            }

                            let add_quad = |acc: &mut ExtAcc, sq: &[i64; 4], cr: &[i64; 6]| {
                                for a in 0..4 {
                                    acc.add_scaled_u32(b_sq[a], fp.reduce_i64(sq[a]), fp.deg);
                                }
                                for p in 0..6 {
                                    acc.add_scaled_u32(b_2p[p], fp.reduce_i64(cr[p]), fp.deg);
                                }
                            };
                            add_quad(&mut q0, &s0_sq, &s0_cr);
                            add_quad(&mut q2, &s2_sq, &s2_cr);
                            add_quad(&mut q3, &s3_sq, &s3_cr);

                            a0.add_assign(en0.mul(q0.finalize(fp), fp), fp.deg);
                            a2.add_assign(en2.mul(q2.finalize(fp), fp), fp.deg);
                            a3.add_assign(en3.mul(q3.finalize(fp), fp), fp.deg);

                            if let (Some(hn), Some(sn), Some(rb)) =
                                (h_ntt_ref, s2_ntt_ref, r_buf.as_deref_mut())
                            {
                                let wa = [
                                    b4[0].mul(es_orig_ref[i], fp),
                                    b4[1].mul(es_orig_ref[i + cur_sigs], fp),
                                    b4[2].mul(es_orig_ref[i + 2 * cur_sigs], fp),
                                    b4[3].mul(es_orig_ref[i + 3 * cur_sigs], fp),
                                ];
                                let wb = [
                                    b4[0].mul(es_orig_ref[i2], fp),
                                    b4[1].mul(es_orig_ref[i2 + cur_sigs], fp),
                                    b4[2].mul(es_orig_ref[i2 + 2 * cur_sigs], fp),
                                    b4[3].mul(es_orig_ref[i2 + 3 * cur_sigs], fp),
                                ];
                                for sl in 0..FALCON_N {
                                    let hw0 = ExtElem::lincomb4_u32_12289(
                                        wa,
                                        [
                                            hn[off_lo + sl] as u32,
                                            hn[off_lo + cur_n + sl] as u32,
                                            hn[off_lo + 2 * cur_n + sl] as u32,
                                            hn[off_lo + 3 * cur_n + sl] as u32,
                                        ],
                                        fp,
                                    );
                                    let hw1 = ExtElem::lincomb4_u32_12289(
                                        wb,
                                        [
                                            hn[off_hi + sl] as u32,
                                            hn[off_hi + cur_n + sl] as u32,
                                            hn[off_hi + 2 * cur_n + sl] as u32,
                                            hn[off_hi + 3 * cur_n + sl] as u32,
                                        ],
                                        fp,
                                    );
                                    let dhw = hw1.sub(hw0, fp);
                                    let hw2 = hw1.add(dhw, fp);
                                    let hw3 = hw2.add(dhw, fp);

                                    for a in 0..4 {
                                        let u0 = sn[off_lo + a * cur_n + sl] as i32;
                                        let u1 = sn[off_hi + a * cur_n + sl] as i32;
                                        let u2 = fp.reduce_u32((2 * u1 - u0 + 12289) as u32);
                                        let u3 = fp.reduce_u32((3 * u1 - 2 * u0 + 24578) as u32);
                                        rb[(a * 3) * FALCON_N + sl].add_scaled_u32(hw0, u0 as u32, fp.deg);
                                        rb[(a * 3 + 1) * FALCON_N + sl].add_scaled_u32(hw2, u2, fp.deg);
                                        rb[(a * 3 + 2) * FALCON_N + sl].add_scaled_u32(hw3, u3, fp.deg);
                                    }
                                }
                            }
                        }
                        *slot = (a0, a2, a3);
                    });
                }
            });

            let mut t0 = ExtAcc::ZERO;
            let mut t2 = ExtAcc::ZERO;
            let mut t3 = ExtAcc::ZERO;
            for (a0, a2, a3) in &partials2 {
                t0.add_acc(a0, fp.deg);
                t2.add_acc(a2, fp.deg);
                t3.add_acc(a3, fp.deg);
            }
            if has_ring {
                for a in 0..4 {
                    let mut d0 = ExtAcc::ZERO;
                    let mut d2 = ExtAcc::ZERO;
                    let mut d3 = ExtAcc::ZERO;
                    for sl in 0..FALCON_N {
                        let al = alpha[sl];
                        let mut s0 = ExtAcc::ZERO;
                        let mut s2 = ExtAcc::ZERO;
                        let mut s3 = ExtAcc::ZERO;
                        for rb in &ring_partials {
                            s0.add_acc(&rb[(a * 3) * FALCON_N + sl], fp.deg);
                            s2.add_acc(&rb[(a * 3 + 1) * FALCON_N + sl], fp.deg);
                            s3.add_acc(&rb[(a * 3 + 2) * FALCON_N + sl], fp.deg);
                        }
                        d0.add_assign(al.mul(s0.finalize(fp), fp), fp.deg);
                        d2.add_assign(al.mul(s2.finalize(fp), fp), fp.deg);
                        d3.add_assign(al.mul(s3.finalize(fp), fp), fp.deg);
                    }
                    t0.add_assign(b4[a].mul(d0.finalize(fp), fp), fp.deg);
                    t2.add_assign(b4[a].mul(d2.finalize(fp), fp), fp.deg);
                    t3.add_assign(b4[a].mul(d3.finalize(fp), fp), fp.deg);
                }
            }
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_ref(), s1_dot_c.as_ref()) {
                for i in 0..half_sigs {
                    let es0 = rc.eq_sig_scaled[i];
                    let es1 = rc.eq_sig_scaled[i + half_sigs];
                    let des = es1.sub(es0, fp);
                    let es2 = es1.add(des, fp);
                    let es3 = es2.add(des, fp);
                    let d0 = s1d[i];
                    let d1 = s1d[i + half_sigs];
                    let dd = d1.sub(d0, fp);
                    let d2 = d1.add(dd, fp);
                    let d3 = d2.add(dd, fp);
                    t0.add_assign(es0.mul(d0, fp), fp.deg);
                    t2.add_assign(es2.mul(d2, fp), fp.deg);
                    t3.add_assign(es3.mul(d3, fp), fp.deg);
                }
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0, fp.deg);
                t2.add_assign(p2, fp.deg);
                t3.add_assign(p3, fp.deg);
            }

            let g0 = t0.finalize(fp);
            let g2 = t2.finalize(fp);
            let g3 = t3.finalize(fp);
            tr.absorb_ext(label, &g0, fp);
            tr.absorb_ext(label, &g2, fp);
            tr.absorb_ext(label, &g3, fp);
            r2 = tr.challenge_ext(label, fp);
            r_prev = r2;
            rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
            ch_msb.push(r2);

            for st in &mut skn_states {
                st.fold_round(r2);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_ext(e_norm[i], e_norm[i + half_sigs], r2, fp);
            }
            e_norm.truncate(half_sigs);
            e_comp_ext = fold_e_compact_ext(&e_comp_ext, r2);
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_mut(), s1_dot_c.as_mut()) {
                for i in 0..half_sigs {
                    rc.eq_sig_scaled[i] =
                        fold_ext(rc.eq_sig_scaled[i], rc.eq_sig_scaled[i + half_sigs], r2, fp);
                    s1d[i] = fold_ext(s1d[i], s1d[i + half_sigs], r2, fp);
                }
                rc.eq_sig_scaled.truncate(half_sigs);
                s1d.truncate(half_sigs);
            }
            if prof {
                ms_r2 = t_rd.elapsed().as_secs_f64() * 1000.0;
                t_rd = std::time::Instant::now();
            }
        }

        // =========================================================================
        // ROUNDS 3 .. n_upper (MATERIALIZE ONLY AT N/8 + PING-PONG BUFFER REUSE!)
        // =========================================================================
        let om_r2 = ExtElem::one().sub(r2, fp);
        let b8 = [
            b4[0].mul(om_r2, fp),
            b4[0].mul(r2, fp),
            b4[1].mul(om_r2, fp),
            b4[1].mul(r2, fp),
            b4[2].mul(om_r2, fp),
            b4[2].mul(r2, fp),
            b4[3].mul(om_r2, fp),
            b4[3].mul(r2, fp),
        ];

        // Zero-alloc in-place folding for ALL rounds `4..n_upper`!
        for rd in 3..n_upper {
            let cur_sigs = e_norm.len(); // starts at n_sigs / 8!
            let half_sigs = cur_sigs / 2;
            let cur_n = cur_sigs * FALCON_N;
            let half_n = cur_n / 2;

            let nt = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt - 1) / nt;
            let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt];
            let has_ring = ring_ctx.is_some();
            let mut ring_partials: Vec<Vec<ExtAcc>> = if has_ring {
                (0..nt).map(|_| vec![ExtAcc::ZERO; 3 * FALCON_N]).collect()
            } else {
                Vec::new()
            };

            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;

            if rd == 3 {
                s1_ext = vec![ExtElem::ZERO; cur_n];
                let mut next_s2 = vec![ExtElem::ZERO; cur_n];
                hw_ntt_ext = if has_ring { vec![ExtElem::ZERO; cur_n] } else { Vec::new() };

                let (n1_lo, n1_hi) = s1_ext.split_at_mut(half_n);
                let (n2_lo, n2_hi) = next_s2.split_at_mut(half_n);
                let (nw_lo, nw_hi) = if has_ring {
                    hw_ntt_ext.split_at_mut(half_n)
                } else {
                    (&mut [][..], &mut [][..])
                };

                let h_ntt_ref = ring_ctx.as_ref().map(|rc| rc.h_ntt);
                let s2_ntt_ref = if has_ring { Some(s2_ntt.as_slice()) } else { None };
                let es_orig_ref = &es_orig;
                let b8_ref = &b8;

                talon_math::config::par_scope(|s| {
                    let mut n1_lo_it = n1_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n1_hi_it = n1_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_lo_it = n2_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_hi_it = n2_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut nw_lo_it = if has_ring { Some(nw_lo.chunks_mut(sig_chunk * FALCON_N)) } else { None };
                    let mut nw_hi_it = if has_ring { Some(nw_hi.chunks_mut(sig_chunk * FALCON_N)) } else { None };
                    let mut ring_it = ring_partials.iter_mut();

                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let s_start = tid * sig_chunk;
                        let Some(d1_lo) = n1_lo_it.next() else { break };
                        let d1_hi = n1_hi_it.next().unwrap();
                        let d2_lo = n2_lo_it.next().unwrap();
                        let d2_hi = n2_hi_it.next().unwrap();
                        let dw_lo = nw_lo_it.as_mut().and_then(|it| it.next());
                        let dw_hi = nw_hi_it.as_mut().and_then(|it| it.next());
                        let r_buf = if has_ring { ring_it.next() } else { None };
                        let s_cnt = d1_lo.len() / FALCON_N;

                        s.spawn(move || {
                            let mut a0 = ExtAcc::ZERO;
                            let mut a2 = ExtAcc::ZERO;
                            let mut a3 = ExtAcc::ZERO;
                            let mut dw_lo = dw_lo;
                            let mut dw_hi = dw_hi;
                            let mut r_buf = r_buf;

                            for loc in 0..s_cnt {
                                let i = s_start + loc;
                                let i2 = i + half_sigs;
                                let en0 = e_norm_ref[i];
                                let en1 = e_norm_ref[i2];
                                let den = en1.sub(en0, fp);
                                let en2 = en1.add(den, fp);
                                let en3 = en2.add(den, fp);

                                let mut q0 = ExtAcc::ZERO;
                                let mut q2 = ExtAcc::ZERO;
                                let mut q3 = ExtAcc::ZERO;

                                for c in 0..4 {
                                    let v0 = e_comp_ref[i * 4 + c];
                                    let v1 = e_comp_ref[i2 * 4 + c];
                                    if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                        continue;
                                    }
                                    let dv = v1.sub(v0, fp);
                                    let v2 = v1.add(dv, fp);
                                    let v3 = v2.add(dv, fp);
                                    q0.add_assign(v0.square(fp), fp.deg);
                                    q2.add_assign(v2.square(fp), fp.deg);
                                    q3.add_assign(v3.square(fp), fp.deg);
                                }

                                let off_lo = i * FALCON_N;
                                let off_hi = i2 * FALCON_N;
                                let dst_off = loc * FALCON_N;

                                // 8-way pure 32-bit NEON fold for `s1` (split lo/hi into 8 streams each -> L1 friendly!)
                                for j in 0..FALCON_N {
                                    d1_lo[dst_off + j] = fold8_i64_ext(
                                        std::array::from_fn(|k| s1_flat[off_lo + k * cur_n + j]),
                                        b8_ref,
                                        fp,
                                    );
                                }
                                for j in 0..FALCON_N {
                                    let v0 = d1_lo[dst_off + j];
                                    let v1 = fold8_i64_ext(
                                        std::array::from_fn(|k| s1_flat[off_hi + k * cur_n + j]),
                                        b8_ref,
                                        fp,
                                    );
                                    d1_hi[dst_off + j] = v1;
                                    let dv = v1.sub(v0, fp);
                                    let v2 = v1.add(dv, fp);
                                    let v3 = v2.add(dv, fp);
                                    q0.add_assign(v0.square(fp), fp.deg);
                                    q2.add_assign(v2.square(fp), fp.deg);
                                    q3.add_assign(v3.square(fp), fp.deg);
                                }

                                if let (Some(hn), Some(sn), Some(wl), Some(wh), Some(rb)) = (
                                    h_ntt_ref,
                                    s2_ntt_ref,
                                    dw_lo.as_deref_mut(),
                                    dw_hi.as_deref_mut(),
                                    r_buf.as_deref_mut(),
                                ) {
                                    let w_lo: [ExtElem; 8] =
                                        std::array::from_fn(|k| b8_ref[k].mul(es_orig_ref[i + k * cur_sigs], fp));
                                    let w_hi: [ExtElem; 8] =
                                        std::array::from_fn(|k| b8_ref[k].mul(es_orig_ref[i2 + k * cur_sigs], fp));

                                    // Split into 4 separate 8-stream loops to stay within Apple M3 Pro's hardware prefetcher!
                                    for sl in 0..FALCON_N {
                                        d2_lo[dst_off + sl] = fold8_u16_ext(
                                            std::array::from_fn(|k| sn[off_lo + k * cur_n + sl]),
                                            b8_ref,
                                            fp,
                                        );
                                    }
                                    for sl in 0..FALCON_N {
                                        d2_hi[dst_off + sl] = fold8_u16_ext(
                                            std::array::from_fn(|k| sn[off_hi + k * cur_n + sl]),
                                            b8_ref,
                                            fp,
                                        );
                                    }
                                    for sl in 0..FALCON_N {
                                        wl[dst_off + sl] = fold8_u16_ext(
                                            std::array::from_fn(|k| hn[off_lo + k * cur_n + sl]),
                                            &w_lo,
                                            fp,
                                        );
                                    }
                                    for sl in 0..FALCON_N {
                                        wh[dst_off + sl] = fold8_u16_ext(
                                            std::array::from_fn(|k| hn[off_hi + k * cur_n + sl]),
                                            &w_hi,
                                            fp,
                                        );
                                    }

                                    let mut v2_row = [ExtElem::ZERO; FALCON_N];
                                    let mut v3_row = [ExtElem::ZERO; FALCON_N];
                                    for sl in 0..FALCON_N {
                                        let v0 = d2_lo[dst_off + sl];
                                        let v1 = d2_hi[dst_off + sl];
                                        let dv = v1.sub(v0, fp);
                                        let v2 = v1.add(dv, fp);
                                        let v3 = v2.add(dv, fp);
                                        v2_row[sl] = v2;
                                        v3_row[sl] = v3;

                                        let hw0 = wl[dst_off + sl];
                                        let hw1 = wh[dst_off + sl];
                                        let dhw = hw1.sub(hw0, fp);
                                        let hw2 = hw1.add(dhw, fp);
                                        let hw3 = hw2.add(dhw, fp);
                                        rb[sl].add_assign(hw0.mul(v0, fp), fp.deg);
                                        rb[FALCON_N + sl].add_assign(hw2.mul(v2, fp), fp.deg);
                                        rb[2 * FALCON_N + sl].add_assign(hw3.mul(v3, fp), fp.deg);
                                    }

                                    let mut p0 = ExtAcc::ZERO;
                                    let mut p2 = ExtAcc::ZERO;
                                    let mut p3 = ExtAcc::ZERO;
                                    let s2_0_row = &d2_lo[dst_off..dst_off + FALCON_N];
                                    for sl in 0..(FALCON_N / 2) {
                                        let opp = (FALCON_N - 1) ^ sl;
                                        p0.add_assign(s2_0_row[sl].mul(s2_0_row[opp], fp), fp.deg);
                                        p2.add_assign(v2_row[sl].mul(v2_row[opp], fp), fp.deg);
                                        p3.add_assign(v3_row[sl].mul(v3_row[opp], fp), fp.deg);
                                    }
                                    q0.add_assign(p0.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                    q2.add_assign(p2.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                    q3.add_assign(p3.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                } else {
                                    for j in 0..FALCON_N {
                                        let v0 = fold8_i64_ext(
                                            std::array::from_fn(|k| s2_flat[off_lo + k * cur_n + j]),
                                            b8_ref,
                                            fp,
                                        );
                                        let v1 = fold8_i64_ext(
                                            std::array::from_fn(|k| s2_flat[off_hi + k * cur_n + j]),
                                            b8_ref,
                                            fp,
                                        );
                                        d2_lo[dst_off + j] = v0;
                                        d2_hi[dst_off + j] = v1;
                                        let dv = v1.sub(v0, fp);
                                        let v2 = v1.add(dv, fp);
                                        let v3 = v2.add(dv, fp);
                                        q0.add_assign(v0.square(fp), fp.deg);
                                        q2.add_assign(v2.square(fp), fp.deg);
                                        q3.add_assign(v3.square(fp), fp.deg);
                                    }
                                }

                                a0.add_assign(en0.mul(q0.finalize(fp), fp), fp.deg);
                                a2.add_assign(en2.mul(q2.finalize(fp), fp), fp.deg);
                                a3.add_assign(en3.mul(q3.finalize(fp), fp), fp.deg);
                            }
                            *slot = (a0, a2, a3);
                        });
                    }
                });
                if has_ring {
                    s2_ntt_ext = next_s2;
                } else {
                    s2_ext = next_s2;
                }
            } else {
                // Rounds `4..n_upper`: ZERO-ALLOCATION IN-PLACE FOLD!
                // Overwrites `[0..cur_n]` directly while reading `[cur_n..2*cur_n]` — ZERO heap allocs!
                let (s1_dst, s1_src_hi) = s1_ext[..2 * cur_n].split_at_mut(cur_n);
                let (n1_lo, n1_hi) = s1_dst.split_at_mut(half_n);
                let (s1_hi_lo, s1_hi_hi) = s1_src_hi.split_at(half_n);

                let s2_vec = if has_ring { &mut s2_ntt_ext } else { &mut s2_ext };
                let (s2_dst, s2_src_hi) = s2_vec[..2 * cur_n].split_at_mut(cur_n);
                let (n2_lo, n2_hi) = s2_dst.split_at_mut(half_n);
                let (s2_hi_lo, s2_hi_hi) = s2_src_hi.split_at(half_n);

                let (nw_lo, nw_hi, hw_hi_lo, hw_hi_hi) = if has_ring {
                    let (hw_dst, hw_src_hi) = hw_ntt_ext[..2 * cur_n].split_at_mut(cur_n);
                    let (a, b) = hw_dst.split_at_mut(half_n);
                    let (c, d) = hw_src_hi.split_at(half_n);
                    (a, b, c, d)
                } else {
                    (&mut [][..], &mut [][..], &[][..], &[][..])
                };

                talon_math::config::par_scope(|s| {
                    let mut n1_lo_it = n1_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n1_hi_it = n1_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut s1_hl_it = s1_hi_lo.chunks(sig_chunk * FALCON_N);
                    let mut s1_hh_it = s1_hi_hi.chunks(sig_chunk * FALCON_N);
                    let mut n2_lo_it = n2_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_hi_it = n2_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut s2_hl_it = s2_hi_lo.chunks(sig_chunk * FALCON_N);
                    let mut s2_hh_it = s2_hi_hi.chunks(sig_chunk * FALCON_N);
                    let mut nw_lo_it = if has_ring { Some(nw_lo.chunks_mut(sig_chunk * FALCON_N)) } else { None };
                    let mut nw_hi_it = if has_ring { Some(nw_hi.chunks_mut(sig_chunk * FALCON_N)) } else { None };
                    let mut hw_hl_it = if has_ring { Some(hw_hi_lo.chunks(sig_chunk * FALCON_N)) } else { None };
                    let mut hw_hh_it = if has_ring { Some(hw_hi_hi.chunks(sig_chunk * FALCON_N)) } else { None };
                    let mut ring_it = ring_partials.iter_mut();

                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let s_start = tid * sig_chunk;
                        let Some(d1_lo) = n1_lo_it.next() else { break };
                        let d1_hi = n1_hi_it.next().unwrap();
                        let r1_hl = s1_hl_it.next().unwrap();
                        let r1_hh = s1_hh_it.next().unwrap();
                        let d2_lo = n2_lo_it.next().unwrap();
                        let d2_hi = n2_hi_it.next().unwrap();
                        let r2_hl = s2_hl_it.next().unwrap();
                        let r2_hh = s2_hh_it.next().unwrap();
                        let dw_lo = nw_lo_it.as_mut().and_then(|it| it.next());
                        let dw_hi = nw_hi_it.as_mut().and_then(|it| it.next());
                        let rw_hl = hw_hl_it.as_mut().and_then(|it| it.next());
                        let rw_hh = hw_hh_it.as_mut().and_then(|it| it.next());
                        let r_buf = if has_ring { ring_it.next() } else { None };
                        let s_cnt = d1_lo.len() / FALCON_N;

                        s.spawn(move || {
                            let mut a0 = ExtAcc::ZERO;
                            let mut a2 = ExtAcc::ZERO;
                            let mut a3 = ExtAcc::ZERO;
                            let mut dw_lo = dw_lo;
                            let mut dw_hi = dw_hi;
                            let mut r_buf = r_buf;

                            for loc in 0..s_cnt {
                                let i = s_start + loc;
                                let i2 = i + half_sigs;
                                let en0 = e_norm_ref[i];
                                let en1 = e_norm_ref[i2];
                                let den = en1.sub(en0, fp);
                                let en2 = en1.add(den, fp);
                                let en3 = en2.add(den, fp);

                                let mut q0 = ExtAcc::ZERO;
                                let mut q2 = ExtAcc::ZERO;
                                let mut q3 = ExtAcc::ZERO;

                                for c in 0..4 {
                                    let v0 = e_comp_ref[i * 4 + c];
                                    let v1 = e_comp_ref[i2 * 4 + c];
                                    if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                        continue;
                                    }
                                    let dv = v1.sub(v0, fp);
                                    let v2 = v1.add(dv, fp);
                                    let v3 = v2.add(dv, fp);
                                    q0.add_assign(v0.square(fp), fp.deg);
                                    q2.add_assign(v2.square(fp), fp.deg);
                                    q3.add_assign(v3.square(fp), fp.deg);
                                }

                                let dst_off = loc * FALCON_N;

                                for j in 0..FALCON_N {
                                    let k = dst_off + j;
                                    let v0 = fold_ext(d1_lo[k], r1_hl[k], r_prev, fp);
                                    let v1 = fold_ext(d1_hi[k], r1_hh[k], r_prev, fp);
                                    d1_lo[k] = v0;
                                    d1_hi[k] = v1;
                                    let dv = v1.sub(v0, fp);
                                    let v2 = v1.add(dv, fp);
                                    let v3 = v2.add(dv, fp);
                                    q0.add_assign(v0.square(fp), fp.deg);
                                    q2.add_assign(v2.square(fp), fp.deg);
                                    q3.add_assign(v3.square(fp), fp.deg);
                                }

                                if let (Some(wl), Some(wh), Some(whl), Some(whh), Some(rb)) = (
                                    dw_lo.as_deref_mut(),
                                    dw_hi.as_deref_mut(),
                                    rw_hl,
                                    rw_hh,
                                    r_buf.as_deref_mut(),
                                ) {
                                    let mut v2_row = [ExtElem::ZERO; FALCON_N];
                                    let mut v3_row = [ExtElem::ZERO; FALCON_N];
                                    for sl in 0..FALCON_N {
                                        let k = dst_off + sl;
                                        let v0 = fold_ext(d2_lo[k], r2_hl[k], r_prev, fp);
                                        let v1 = fold_ext(d2_hi[k], r2_hh[k], r_prev, fp);
                                        d2_lo[k] = v0;
                                        d2_hi[k] = v1;
                                        let dv = v1.sub(v0, fp);
                                        let v2 = v1.add(dv, fp);
                                        let v3 = v2.add(dv, fp);
                                        v2_row[sl] = v2;
                                        v3_row[sl] = v3;

                                        let hw0 = fold_ext(wl[k], whl[k], r_prev, fp);
                                        let hw1 = fold_ext(wh[k], whh[k], r_prev, fp);
                                        wl[k] = hw0;
                                        wh[k] = hw1;
                                        let dhw = hw1.sub(hw0, fp);
                                        let hw2 = hw1.add(dhw, fp);
                                        let hw3 = hw2.add(dhw, fp);
                                        rb[sl].add_assign(hw0.mul(v0, fp), fp.deg);
                                        rb[FALCON_N + sl].add_assign(hw2.mul(v2, fp), fp.deg);
                                        rb[2 * FALCON_N + sl].add_assign(hw3.mul(v3, fp), fp.deg);
                                    }
                                    let mut p0 = ExtAcc::ZERO;
                                    let mut p2 = ExtAcc::ZERO;
                                    let mut p3 = ExtAcc::ZERO;
                                    let s2_0_row = &d2_lo[dst_off..dst_off + FALCON_N];
                                    for sl in 0..(FALCON_N / 2) {
                                        let opp = (FALCON_N - 1) ^ sl;
                                        p0.add_assign(s2_0_row[sl].mul(s2_0_row[opp], fp), fp.deg);
                                        p2.add_assign(v2_row[sl].mul(v2_row[opp], fp), fp.deg);
                                        p3.add_assign(v3_row[sl].mul(v3_row[opp], fp), fp.deg);
                                    }
                                    q0.add_assign(p0.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                    q2.add_assign(p2.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                    q3.add_assign(p3.finalize(fp).scale_base(INV_256_MOD_12289, fp), fp.deg);
                                } else {
                                    for j in 0..FALCON_N {
                                        let k = dst_off + j;
                                        let v0 = fold_ext(d2_lo[k], r2_hl[k], r_prev, fp);
                                        let v1 = fold_ext(d2_hi[k], r2_hh[k], r_prev, fp);
                                        d2_lo[k] = v0;
                                        d2_hi[k] = v1;
                                        let dv = v1.sub(v0, fp);
                                        let v2 = v1.add(dv, fp);
                                        let v3 = v2.add(dv, fp);
                                        q0.add_assign(v0.square(fp), fp.deg);
                                        q2.add_assign(v2.square(fp), fp.deg);
                                        q3.add_assign(v3.square(fp), fp.deg);
                                    }
                                }

                                a0.add_assign(en0.mul(q0.finalize(fp), fp), fp.deg);
                                a2.add_assign(en2.mul(q2.finalize(fp), fp), fp.deg);
                                a3.add_assign(en3.mul(q3.finalize(fp), fp), fp.deg);
                            }
                            *slot = (a0, a2, a3);
                        });
                    }
                });
            }

            let mut t0 = ExtAcc::ZERO;
            let mut t2 = ExtAcc::ZERO;
            let mut t3 = ExtAcc::ZERO;
            for (a0, a2, a3) in &partials {
                t0.add_acc(a0, fp.deg);
                t2.add_acc(a2, fp.deg);
                t3.add_acc(a3, fp.deg);
            }
            if has_ring {
                for sl in 0..FALCON_N {
                    let al = alpha[sl];
                    let mut r0a = ExtAcc::ZERO;
                    let mut r2a = ExtAcc::ZERO;
                    let mut r3a = ExtAcc::ZERO;
                    for rb in &ring_partials {
                        r0a.add_acc(&rb[sl], fp.deg);
                        r2a.add_acc(&rb[FALCON_N + sl], fp.deg);
                        r3a.add_acc(&rb[2 * FALCON_N + sl], fp.deg);
                    }
                    t0.add_assign(al.mul(r0a.finalize(fp), fp), fp.deg);
                    t2.add_assign(al.mul(r2a.finalize(fp), fp), fp.deg);
                    t3.add_assign(al.mul(r3a.finalize(fp), fp), fp.deg);
                }
            }
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_ref(), s1_dot_c.as_ref()) {
                for i in 0..half_sigs {
                    let es0 = rc.eq_sig_scaled[i];
                    let es1 = rc.eq_sig_scaled[i + half_sigs];
                    let des = es1.sub(es0, fp);
                    let es2 = es1.add(des, fp);
                    let es3 = es2.add(des, fp);
                    let d0 = s1d[i];
                    let d1 = s1d[i + half_sigs];
                    let dd = d1.sub(d0, fp);
                    let d2 = d1.add(dd, fp);
                    let d3 = d2.add(dd, fp);
                    t0.add_assign(es0.mul(d0, fp), fp.deg);
                    t2.add_assign(es2.mul(d2, fp), fp.deg);
                    t3.add_assign(es3.mul(d3, fp), fp.deg);
                }
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0, fp.deg);
                t2.add_assign(p2, fp.deg);
                t3.add_assign(p3, fp.deg);
            }

            let g0 = t0.finalize(fp);
            let g2 = t2.finalize(fp);
            let g3 = t3.finalize(fp);
            tr.absorb_ext(label, &g0, fp);
            tr.absorb_ext(label, &g2, fp);
            tr.absorb_ext(label, &g3, fp);
            r_prev = tr.challenge_ext(label, fp);
            rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
            ch_msb.push(r_prev);

            for st in &mut skn_states {
                st.fold_round(r_prev);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_ext(e_norm[i], e_norm[i + half_sigs], r_prev, fp);
            }
            e_norm.truncate(half_sigs);
            e_comp_ext = fold_e_compact_ext(&e_comp_ext, r_prev);
            if let (Some(rc), Some(s1d)) = (ring_ctx.as_mut(), s1_dot_c.as_mut()) {
                for i in 0..half_sigs {
                    rc.eq_sig_scaled[i] =
                        fold_ext(rc.eq_sig_scaled[i], rc.eq_sig_scaled[i + half_sigs], r_prev, fp);
                    s1d[i] = fold_ext(s1d[i], s1d[i + half_sigs], r_prev, fp);
                }
                rc.eq_sig_scaled.truncate(half_sigs);
                s1d.truncate(half_sigs);
            }
            if prof {
                let dt = t_rd.elapsed().as_secs_f64() * 1000.0;
                if rd == 3 {
                    ms_r3 = dt;
                } else {
                    ms_r4p += dt;
                }
                t_rd = std::time::Instant::now();
            }
        }
        if prof && n_sigs >= 32768 {
            eprintln!(
                "    [sc_p0 breakdown] pre={:.1}ms | r0={:.1}ms | r1={:.1}ms | r2={:.1}ms | r3={:.1}ms | r4..={:.1}ms",
                ms_pre, ms_r0, ms_r1, ms_r2, ms_r3, ms_r4p
            );
        }

        // Complete the final fold down to `J_0 <= 4096` (`rem_sigs <= 8`) and INTT back to coefficient domain!
        let rem_sigs = j0 / FALCON_N;
        if n_upper == 1 {
            s1_ext = (0..j0)
                .map(|i| fold_i64(s1_flat[i], s1_flat[i + j0], r0, fp))
                .collect();
            s2_ext = (0..j0)
                .map(|i| fold_i64(s2_flat[i], s2_flat[i + j0], r0, fp))
                .collect();
            if let Some(rc) = ring_ctx.as_ref() {
                w2_stage0_ring = vec![ExtElem::ZERO; j0];
                for sig in 0..rem_sigs {
                    let w0 = om_r0.mul(es_orig[sig], fp);
                    let w1 = r0.mul(es_orig[sig + rem_sigs], fp);
                    let hw: Vec<ExtElem> = (0..FALCON_N)
                        .map(|sl| {
                            w0.scale_base(rc.h_ntt[sig * FALCON_N + sl] as u32, fp)
                                .add(w1.scale_base(rc.h_ntt[(sig + rem_sigs) * FALCON_N + sl] as u32, fp), fp)
                        })
                        .collect();
                    let row = hw_ntt_to_w2_ring_512(&hw, &gt_ntt, rc.ntt, fp);
                    w2_stage0_ring[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&row);
                }
            }
        } else if n_upper == 2 {
            s1_ext = (0..j0)
                .map(|i| {
                    fold4_i64_ext(
                        [s1_flat[i], s1_flat[i + j0], s1_flat[i + 2 * j0], s1_flat[i + 3 * j0]],
                        b4,
                        fp,
                    )
                })
                .collect();
            s2_ext = (0..j0)
                .map(|i| {
                    fold4_i64_ext(
                        [s2_flat[i], s2_flat[i + j0], s2_flat[i + 2 * j0], s2_flat[i + 3 * j0]],
                        b4,
                        fp,
                    )
                })
                .collect();
            if let Some(rc) = ring_ctx.as_ref() {
                w2_stage0_ring = vec![ExtElem::ZERO; j0];
                for sig in 0..rem_sigs {
                    let w: [ExtElem; 4] = std::array::from_fn(|k| b4[k].mul(es_orig[sig + k * rem_sigs], fp));
                    let hw: Vec<ExtElem> = (0..FALCON_N)
                        .map(|sl| {
                            ExtElem::lincomb4_u32_12289(
                                w,
                                std::array::from_fn(|k| rc.h_ntt[(sig + k * rem_sigs) * FALCON_N + sl] as u32),
                                fp,
                            )
                        })
                        .collect();
                    let row = hw_ntt_to_w2_ring_512(&hw, &gt_ntt, rc.ntt, fp);
                    w2_stage0_ring[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&row);
                }
            }
        } else if n_upper == 3 {
            s1_ext = (0..j0)
                .map(|i| fold8_i64_ext(std::array::from_fn(|k| s1_flat[i + k * j0]), &b8, fp))
                .collect();
            s2_ext = (0..j0)
                .map(|i| fold8_i64_ext(std::array::from_fn(|k| s2_flat[i + k * j0]), &b8, fp))
                .collect();
            if let Some(rc) = ring_ctx.as_ref() {
                w2_stage0_ring = vec![ExtElem::ZERO; j0];
                for sig in 0..rem_sigs {
                    let w: [ExtElem; 8] = std::array::from_fn(|k| b8[k].mul(es_orig[sig + k * rem_sigs], fp));
                    let hw: Vec<ExtElem> = (0..FALCON_N)
                        .map(|sl| {
                            fold8_u16_ext(
                                std::array::from_fn(|k| rc.h_ntt[(sig + k * rem_sigs) * FALCON_N + sl]),
                                &w,
                                fp,
                            )
                        })
                        .collect();
                    let row = hw_ntt_to_w2_ring_512(&hw, &gt_ntt, rc.ntt, fp);
                    w2_stage0_ring[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&row);
                }
            }
        } else {
            for i in 0..j0 {
                s1_ext[i] = fold_ext(s1_ext[i], s1_ext[i + j0], r_prev, fp);
            }
            s1_ext.truncate(j0);
            if let Some(rc) = ring_ctx.as_ref() {
                for i in 0..j0 {
                    s2_ntt_ext[i] = fold_ext(s2_ntt_ext[i], s2_ntt_ext[i + j0], r_prev, fp);
                    hw_ntt_ext[i] = fold_ext(hw_ntt_ext[i], hw_ntt_ext[i + j0], r_prev, fp);
                }
                s2_ext = vec![ExtElem::ZERO; j0];
                w2_stage0_ring = vec![ExtElem::ZERO; j0];
                for sig in 0..rem_sigs {
                    let s2_row = intt_ext_512(&s2_ntt_ext[sig * FALCON_N..(sig + 1) * FALCON_N], rc.ntt, fp);
                    s2_ext[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&s2_row);
                    let w2_row = hw_ntt_to_w2_ring_512(
                        &hw_ntt_ext[sig * FALCON_N..(sig + 1) * FALCON_N],
                        &gt_ntt,
                        rc.ntt,
                        fp,
                    );
                    w2_stage0_ring[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&w2_row);
                }
            } else {
                for i in 0..j0 {
                    s2_ext[i] = fold_ext(s2_ext[i], s2_ext[i + j0], r_prev, fp);
                }
                s2_ext.truncate(j0);
            }
        }
    } else {
        s1_ext = s1_flat.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();
        s2_ext = s2_flat.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();
        e_comp_ext = e_compact_i64.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();
        if let Some(rc) = ring_ctx.as_ref() {
            w2_stage0_ring = vec![ExtElem::ZERO; j0];
            for sig in 0..n_sigs {
                let es = rc.eq_sig_scaled[sig];
                let hw: Vec<ExtElem> = (0..FALCON_N)
                    .map(|sl| es.scale_base(rc.h_ntt[sig * FALCON_N + sl] as u32, fp))
                    .collect();
                let row = hw_ntt_to_w2_ring_512(&hw, &gt_ntt, rc.ntt, fp);
                w2_stage0_ring[sig * FALCON_N..(sig + 1) * FALCON_N].copy_from_slice(&row);
            }
        }
    }

    // =========================================================================
    // STAGE 0 TAIL (`len = J_0 <= 4096`)
    // =========================================================================
    debug_assert!(skn_states[0].in_stage0());
    debug_assert_eq!(s1_ext.len(), j0);
    debug_assert_eq!(s2_ext.len(), j0);

    let rem_sigs = j0 / FALCON_N;
    let mut e_ext = vec![ExtElem::ZERO; j0];
    for i in 0..rem_sigs {
        e_ext[i * FALCON_N..i * FALCON_N + 4].copy_from_slice(&e_comp_ext[i * 4..i * 4 + 4]);
    }
    let mut e_norm_full = vec![ExtElem::ZERO; j0];
    for i in 0..rem_sigs {
        e_norm_full[i * FALCON_N..(i + 1) * FALCON_N].fill(e_norm[i]);
    }

    let mut w1 = skn_states[0].materialize_stage0_weights();
    let mut w2 = skn_states[1].materialize_stage0_weights();
    let mut we = skn_states[2].materialize_stage0_weights();

    if let Some(rc) = ring_ctx.as_ref() {
        for i in 0..rem_sigs {
            let es = rc.eq_sig_scaled[i];
            for j in 0..FALCON_N {
                let idx = i * FALCON_N + j;
                w1[idx] = w1[idx].add(es.mul(rc.eq_coef[j], fp), fp);
                w2[idx] = w2[idx].add(w2_stage0_ring[idx], fp);
            }
        }
    }

    let mut cur_len = j0;
    for _ in 0..s0_vars {
        let half = cur_len / 2;
        let mut a0 = ExtAcc::ZERO;
        let mut a2 = ExtAcc::ZERO;
        let mut a3 = ExtAcc::ZERO;
        for i in 0..half {
            let en0 = e_norm_full[i];
            let en1 = e_norm_full[i + half];
            let den = en1.sub(en0, fp);
            let en2 = en1.add(den, fp);
            let en3 = en2.add(den, fp);

            let mut q0 = ExtElem::ZERO;
            let mut q2 = ExtElem::ZERO;
            let mut q3 = ExtElem::ZERO;
            for (v_tbl, w_tbl) in [(&s1_ext, &w1), (&s2_ext, &w2), (&e_ext, &we)] {
                let v0 = v_tbl[i];
                let v1 = v_tbl[i + half];
                if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                    continue;
                }
                let dv = v1.sub(v0, fp);
                let v2 = v1.add(dv, fp);
                let v3 = v2.add(dv, fp);
                q0 = q0.add(v0.square(fp), fp);
                q2 = q2.add(v2.square(fp), fp);
                q3 = q3.add(v3.square(fp), fp);

                let w0 = w_tbl[i];
                let w1v = w_tbl[i + half];
                let dw = w1v.sub(w0, fp);
                let w2v = w1v.add(dw, fp);
                let w3v = w2v.add(dw, fp);
                a0.add_assign(w0.mul(v0, fp), fp.deg);
                a2.add_assign(w2v.mul(v2, fp), fp.deg);
                a3.add_assign(w3v.mul(v3, fp), fp.deg);
            }
            a0.add_assign(en0.mul(q0, fp), fp.deg);
            a2.add_assign(en2.mul(q2, fp), fp.deg);
            a3.add_assign(en3.mul(q3, fp), fp.deg);
        }

        let g0 = a0.finalize(fp);
        let g2 = a2.finalize(fp);
        let g3 = a3.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        tr.absorb_ext(label, &g3, fp);
        let r = tr.challenge_ext(label, fp);
        rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
        ch_msb.push(r);

        for i in 0..half {
            e_norm_full[i] = fold_ext(e_norm_full[i], e_norm_full[i + half], r, fp);
            s1_ext[i] = fold_ext(s1_ext[i], s1_ext[i + half], r, fp);
            s2_ext[i] = fold_ext(s2_ext[i], s2_ext[i + half], r, fp);
            e_ext[i] = fold_ext(e_ext[i], e_ext[i + half], r, fp);
            w1[i] = fold_ext(w1[i], w1[i + half], r, fp);
            w2[i] = fold_ext(w2[i], w2[i + half], r, fp);
            we[i] = fold_ext(we[i], we[i + half], r, fp);
        }
        cur_len = half;
    }

    ch_msb.reverse();
    let proof = UnifiedSumcheckProof {
        rounds,
        final_v: vec![s1_ext[0], s2_ext[0], e_ext[0]],
    };
    (proof, ch_msb)
}

#[inline(always)]
fn fold_gl2(v0: Gl2, v1: Gl2, r: Gl2) -> Gl2 {
    if v0 == v1 {
        v0
    } else {
        v0.add(r.mul(v1.sub(v0)))
    }
}

#[inline(always)]
fn fold_i64_gl2(v0: i64, v1: i64, r: Gl2) -> Gl2 {
    if v0 == 0 && v1 == 0 {
        return Gl2::ZERO;
    }
    let diff = v1 - v0;
    let mut res = if diff == 0 {
        Gl2::ZERO
    } else {
        r.scale_i64(diff)
    };
    if v0 != 0 {
        res.c0 = gl_add(res.c0, gl_from_i64(v0));
    }
    res
}

#[inline(always)]
fn fold4_i64_gl2(x: [i64; 4], b: [Gl2; 4]) -> Gl2 {
    if (x[0] | x[1] | x[2] | x[3]) == 0 {
        return Gl2::ZERO;
    }
    let mut acc = Gl2Acc::ZERO;
    for k in 0..4 {
        if x[k] != 0 {
            acc.add_scaled_i64(b[k], x[k]);
        }
    }
    acc.finalize()
}

#[inline(always)]
fn fold8_i64_gl2(x: [i64; 8], b: &[Gl2; 8]) -> Gl2 {
    if (x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7]) == 0 {
        return Gl2::ZERO;
    }
    let mut acc = Gl2Acc::ZERO;
    for k in 0..8 {
        if x[k] != 0 {
            acc.add_scaled_i64(b[k], x[k]);
        }
    }
    acc.finalize()
}

/// Ultra-fast Goldilocks `F_{p^2}` MSB-First Deferred-Projection Unified Degree-3 Sumcheck!
/// Pure `i64` Rounds 0, 1, AND 2 (ZERO `Gl2` allocation until `N/8`!) + ping-pong reuse for `rd >= 4`!
#[allow(clippy::too_many_arguments)]
pub fn prove_peregrine_msb_deferred_gl2(
    mut e_norm: Vec<Gl2>,
    s1_flat: &[i64],
    s2_flat: &[i64],
    e_compact_i64: &[i64],
    skn: &StructuredKaneNelson,
    projs: [&SknProjection; 3],
    lams: [&[Gl2]; 3],
    tr: &mut Transcript,
    label: &[u8],
) -> (UnifiedSumcheckProofGl2, Vec<Gl2>) {
    let n_sigs = e_norm.len();
    let n = n_sigs * FALCON_N;
    assert_eq!(s1_flat.len(), n);
    assert_eq!(s2_flat.len(), n);
    assert_eq!(e_compact_i64.len(), n_sigs * 4);
    let n_vars = n.trailing_zeros() as usize;
    let j0 = skn.stage_j[0];
    let s0_vars = j0.trailing_zeros() as usize;
    let n_upper = n_vars - s0_vars;
    assert!(j0 >= FALCON_N);

    let mut skn_states = [
        DeferredSknStateGl2::new(skn, projs[0], lams[0]),
        DeferredSknStateGl2::new(skn, projs[1], lams[1]),
        DeferredSknStateGl2::new(skn, projs[2], lams[2]),
    ];

    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);

    let mut s1_ext: Vec<Gl2> = Vec::new();
    let mut s2_ext: Vec<Gl2> = Vec::new();
    let mut e_comp_ext: Vec<Gl2>;

    if n_upper > 0 {
        // ROUND 0: pure i64 sums of squares!
        let half_sigs = n_sigs / 2;
        let half_n = n / 2;
        let nt0 = nthreads(half_n).min(half_sigs).max(1);
        let sig_chunk = (half_sigs + nt0 - 1) / nt0;
        let mut partials = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO, Gl2Acc::ZERO); nt0];
        let e_norm_ref = &e_norm;

        talon_math::config::par_scope(|s| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let s_start = tid * sig_chunk;
                let s_end = (s_start + sig_chunk).min(half_sigs);
                if s_start >= s_end {
                    continue;
                }
                s.spawn(move || {
                    let mut a0 = Gl2Acc::ZERO;
                    let mut a2 = Gl2Acc::ZERO;
                    let mut a3 = Gl2Acc::ZERO;
                    for i in s_start..s_end {
                        let i2 = i + half_sigs;
                        let en0 = e_norm_ref[i];
                        let en1 = e_norm_ref[i2];
                        let den = en1.sub(en0);
                        let en2 = en1.add(den);
                        let en3 = en2.add(den);

                        let base0 = i * FALCON_N;
                        let base1 = i2 * FALCON_N;
                        let r1_0 = &s1_flat[base0..base0 + FALCON_N];
                        let r1_1 = &s1_flat[base1..base1 + FALCON_N];
                        let r2_0 = &s2_flat[base0..base0 + FALCON_N];
                        let r2_1 = &s2_flat[base1..base1 + FALCON_N];
                        let ec0 = &e_compact_i64[i * 4..i * 4 + 4];
                        let ec1 = &e_compact_i64[i2 * 4..i2 * 4 + 4];

                        let mut q0_i: i64 = 0;
                        let mut q2_i: i64 = 0;
                        let mut q3_i: i64 = 0;
                        for j in 0..FALCON_N {
                            let u0 = r1_0[j];
                            let u1 = r1_1[j];
                            let du = u1 - u0;
                            let u2 = u1 + du;
                            let u3 = u2 + du;
                            q0_i += u0 * u0;
                            q2_i += u2 * u2;
                            q3_i += u3 * u3;

                            let v0 = r2_0[j];
                            let v1 = r2_1[j];
                            let dv = v1 - v0;
                            let v2 = v1 + dv;
                            let v3 = v2 + dv;
                            q0_i += v0 * v0;
                            q2_i += v2 * v2;
                            q3_i += v3 * v3;
                        }
                        for c in 0..4 {
                            let u0 = ec0[c];
                            let u1 = ec1[c];
                            let du = u1 - u0;
                            let u2 = u1 + du;
                            let u3 = u2 + du;
                            q0_i += u0 * u0;
                            q2_i += u2 * u2;
                            q3_i += u3 * u3;
                        }
                        a0.add_scaled_i64(en0, q0_i);
                        a2.add_scaled_i64(en2, q2_i);
                        a3.add_scaled_i64(en3, q3_i);
                    }
                    *slot = (a0, a2, a3);
                });
            }
        });

        let mut t0 = Gl2Acc::ZERO;
        let mut t2 = Gl2Acc::ZERO;
        let mut t3 = Gl2Acc::ZERO;
        for (a0, a2, a3) in &partials {
            t0.add_acc(a0);
            t2.add_acc(a2);
            t3.add_acc(a3);
        }
        for st in &skn_states {
            let (p0, p2, p3) = st.round_evals();
            t0.add_assign(p0);
            t2.add_assign(p2);
            t3.add_assign(p3);
        }
        let g0 = t0.finalize();
        let g2 = t2.finalize();
        let g3 = t3.finalize();
        tr.absorb_gl2(label, &g0);
        tr.absorb_gl2(label, &g2);
        tr.absorb_gl2(label, &g3);
        let r0 = tr.challenge_gl2(label);
        let mut r_prev = r0;
        rounds.push(SumcheckRoundDeg3Gl2 { g0, g2, g3 });
        ch_msb.push(r0);

        for st in &mut skn_states {
            st.fold_round(r0);
        }
        for i in 0..half_sigs {
            e_norm[i] = fold_gl2(e_norm[i], e_norm[i + half_sigs], r0);
        }
        e_norm.truncate(half_sigs);
        e_comp_ext = (0..half_sigs * 4)
            .map(|i| fold_i64_gl2(e_compact_i64[i], e_compact_i64[i + half_sigs * 4], r0))
            .collect();

        // ROUND 1: PURE INTEGER `i64` QUADRATIC SUMS (ZERO ALLOC!)
        let mut r1 = Gl2::ZERO;
        if n_upper >= 2 {
            let cur_sigs = e_norm.len();
            let half_sigs = cur_sigs / 2;
            let half_n = half_sigs * FALCON_N;
            let nt1 = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt1 - 1) / nt1;
            let mut partials1 = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO, Gl2Acc::ZERO); nt1];

            let two_r0 = r0.add(r0);
            let r0_sq = r0.square();
            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;

            talon_math::config::par_scope(|s| {
                for (tid, slot) in partials1.iter_mut().enumerate() {
                    let s_start = tid * sig_chunk;
                    let s_end = (s_start + sig_chunk).min(half_sigs);
                    if s_start >= s_end {
                        continue;
                    }
                    s.spawn(move || {
                        let mut a0 = Gl2Acc::ZERO;
                        let mut a2 = Gl2Acc::ZERO;
                        let mut a3 = Gl2Acc::ZERO;
                        for i in s_start..s_end {
                            let i2 = i + half_sigs;
                            let en0 = e_norm_ref[i];
                            let en1 = e_norm_ref[i2];
                            let den = en1.sub(en0);
                            let en2 = en1.add(den);
                            let en3 = en2.add(den);

                            let mut q0 = Gl2Acc::ZERO;
                            let mut q2 = Gl2Acc::ZERO;
                            let mut q3 = Gl2Acc::ZERO;

                            for c in 0..4 {
                                let v0 = e_comp_ref[i * 4 + c];
                                let v1 = e_comp_ref[i2 * 4 + c];
                                if v0 == Gl2::ZERO && v1 == Gl2::ZERO {
                                    continue;
                                }
                                let dv = v1.sub(v0);
                                let v2 = v1.add(dv);
                                let v3 = v2.add(dv);
                                q0.add_assign(v0.square());
                                q2.add_assign(v2.square());
                                q3.add_assign(v3.square());
                            }

                            let k0 = i * FALCON_N;
                            let k1 = (i + cur_sigs) * FALCON_N;
                            let k2 = i2 * FALCON_N;
                            let k3 = (i2 + cur_sigs) * FALCON_N;

                            let (mut aa0, mut ab0, mut bb0) = (0i64, 0i64, 0i64);
                            let (mut aa2, mut ab2, mut bb2) = (0i64, 0i64, 0i64);
                            let (mut aa3, mut ab3, mut bb3) = (0i64, 0i64, 0i64);

                            for src in [s1_flat, s2_flat] {
                                let x0 = &src[k0..k0 + FALCON_N];
                                let x1 = &src[k1..k1 + FALCON_N];
                                let x2 = &src[k2..k2 + FALCON_N];
                                let x3 = &src[k3..k3 + FALCON_N];
                                for j in 0..FALCON_N {
                                    let p0 = x0[j];
                                    let dq0 = x1[j] - p0;
                                    let p1 = x2[j];
                                    let dq1 = x3[j] - p1;
                                    let dp = p1 - p0;
                                    let ddq = dq1 - dq0;
                                    let p2 = p1 + dp;
                                    let dq2 = dq1 + ddq;
                                    let p3 = p2 + dp;
                                    let dq3 = dq2 + ddq;

                                    aa0 += p0 * p0;
                                    ab0 += p0 * dq0;
                                    bb0 += dq0 * dq0;

                                    aa2 += p2 * p2;
                                    ab2 += p2 * dq2;
                                    bb2 += dq2 * dq2;

                                    aa3 += p3 * p3;
                                    ab3 += p3 * dq3;
                                    bb3 += dq3 * dq3;
                                }
                            }

                            q0.add_assign(Gl2::from_i64(aa0));
                            q0.add_scaled_i64(two_r0, ab0);
                            q0.add_scaled_i64(r0_sq, bb0);

                            q2.add_assign(Gl2::from_i64(aa2));
                            q2.add_scaled_i64(two_r0, ab2);
                            q2.add_scaled_i64(r0_sq, bb2);

                            q3.add_assign(Gl2::from_i64(aa3));
                            q3.add_scaled_i64(two_r0, ab3);
                            q3.add_scaled_i64(r0_sq, bb3);

                            a0.add_assign(en0.mul(q0.finalize()));
                            a2.add_assign(en2.mul(q2.finalize()));
                            a3.add_assign(en3.mul(q3.finalize()));
                        }
                        *slot = (a0, a2, a3);
                    });
                }
            });

            let mut t0 = Gl2Acc::ZERO;
            let mut t2 = Gl2Acc::ZERO;
            let mut t3 = Gl2Acc::ZERO;
            for (a0, a2, a3) in &partials1 {
                t0.add_acc(a0);
                t2.add_acc(a2);
                t3.add_acc(a3);
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0);
                t2.add_assign(p2);
                t3.add_assign(p3);
            }
            let g0 = t0.finalize();
            let g2 = t2.finalize();
            let g3 = t3.finalize();
            tr.absorb_gl2(label, &g0);
            tr.absorb_gl2(label, &g2);
            tr.absorb_gl2(label, &g3);
            r1 = tr.challenge_gl2(label);
            r_prev = r1;
            rounds.push(SumcheckRoundDeg3Gl2 { g0, g2, g3 });
            ch_msb.push(r1);

            for st in &mut skn_states {
                st.fold_round(r1);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_gl2(e_norm[i], e_norm[i + half_sigs], r1);
            }
            e_norm.truncate(half_sigs);
            let half_ec = e_comp_ext.len() / 2;
            for i in 0..half_ec {
                e_comp_ext[i] = fold_gl2(e_comp_ext[i], e_comp_ext[i + half_ec], r1);
            }
            e_comp_ext.truncate(half_ec);
        }

        // ROUND 2: PURE INTEGER `i64` QUADRATIC SUMS (ZERO ALLOC!)
        let om_r0 = Gl2::ONE.sub(r0);
        let om_r1 = Gl2::ONE.sub(r1);
        let b4 = [
            om_r0.mul(om_r1),
            om_r0.mul(r1),
            r0.mul(om_r1),
            r0.mul(r1),
        ];
        let mut r2 = Gl2::ZERO;
        if n_upper >= 3 {
            let cur_sigs = e_norm.len(); // n_sigs / 4
            let half_sigs = cur_sigs / 2;
            let cur_n = cur_sigs * FALCON_N;
            let half_n = half_sigs * FALCON_N;
            let nt2 = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt2 - 1) / nt2;
            let mut partials2 = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO, Gl2Acc::ZERO); nt2];

            let b_sq = [
                b4[0].square(),
                b4[1].square(),
                b4[2].square(),
                b4[3].square(),
            ];
            let b_2p = [
                b4[0].mul(b4[1]).scale_u64(2),
                b4[0].mul(b4[2]).scale_u64(2),
                b4[0].mul(b4[3]).scale_u64(2),
                b4[1].mul(b4[2]).scale_u64(2),
                b4[1].mul(b4[3]).scale_u64(2),
                b4[2].mul(b4[3]).scale_u64(2),
            ];
            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;

            talon_math::config::par_scope(|s| {
                for (tid, slot) in partials2.iter_mut().enumerate() {
                    let s_start = tid * sig_chunk;
                    let s_end = (s_start + sig_chunk).min(half_sigs);
                    if s_start >= s_end {
                        continue;
                    }
                    s.spawn(move || {
                        let mut a0 = Gl2Acc::ZERO;
                        let mut a2 = Gl2Acc::ZERO;
                        let mut a3 = Gl2Acc::ZERO;
                        for i in s_start..s_end {
                            let i2 = i + half_sigs;
                            let en0 = e_norm_ref[i];
                            let en1 = e_norm_ref[i2];
                            let den = en1.sub(en0);
                            let en2 = en1.add(den);
                            let en3 = en2.add(den);

                            let mut q0 = Gl2Acc::ZERO;
                            let mut q2 = Gl2Acc::ZERO;
                            let mut q3 = Gl2Acc::ZERO;

                            for c in 0..4 {
                                let v0 = e_comp_ref[i * 4 + c];
                                let v1 = e_comp_ref[i2 * 4 + c];
                                if v0 == Gl2::ZERO && v1 == Gl2::ZERO {
                                    continue;
                                }
                                let dv = v1.sub(v0);
                                let v2 = v1.add(dv);
                                let v3 = v2.add(dv);
                                q0.add_assign(v0.square());
                                q2.add_assign(v2.square());
                                q3.add_assign(v3.square());
                            }

                            let off_lo = i * FALCON_N;
                            let off_hi = i2 * FALCON_N;
                            let mut s0_sq = [0i64; 4];
                            let mut s0_cr = [0i64; 6];
                            let mut s2_sq = [0i64; 4];
                            let mut s2_cr = [0i64; 6];
                            let mut s3_sq = [0i64; 4];
                            let mut s3_cr = [0i64; 6];

                            for src in [s1_flat, s2_flat] {
                                let lo0 = &src[off_lo..off_lo + FALCON_N];
                                let lo1 = &src[off_lo + cur_n..off_lo + cur_n + FALCON_N];
                                let lo2 = &src[off_lo + 2 * cur_n..off_lo + 2 * cur_n + FALCON_N];
                                let lo3 = &src[off_lo + 3 * cur_n..off_lo + 3 * cur_n + FALCON_N];
                                let hi0 = &src[off_hi..off_hi + FALCON_N];
                                let hi1 = &src[off_hi + cur_n..off_hi + cur_n + FALCON_N];
                                let hi2 = &src[off_hi + 2 * cur_n..off_hi + 2 * cur_n + FALCON_N];
                                let hi3 = &src[off_hi + 3 * cur_n..off_hi + 3 * cur_n + FALCON_N];

                                for j in 0..FALCON_N {
                                    let p00 = lo0[j];
                                    let p01 = lo1[j];
                                    let p02 = lo2[j];
                                    let p03 = lo3[j];
                                    let p10 = hi0[j];
                                    let p11 = hi1[j];
                                    let p12 = hi2[j];
                                    let p13 = hi3[j];

                                    s0_sq[0] += p00 * p00;
                                    s0_sq[1] += p01 * p01;
                                    s0_sq[2] += p02 * p02;
                                    s0_sq[3] += p03 * p03;
                                    s0_cr[0] += p00 * p01;
                                    s0_cr[1] += p00 * p02;
                                    s0_cr[2] += p00 * p03;
                                    s0_cr[3] += p01 * p02;
                                    s0_cr[4] += p01 * p03;
                                    s0_cr[5] += p02 * p03;

                                    let d0 = p10 - p00;
                                    let d1 = p11 - p01;
                                    let d2 = p12 - p02;
                                    let d3 = p13 - p03;
                                    let x0 = p10 + d0;
                                    let x1 = p11 + d1;
                                    let x2 = p12 + d2;
                                    let x3 = p13 + d3;

                                    s2_sq[0] += x0 * x0;
                                    s2_sq[1] += x1 * x1;
                                    s2_sq[2] += x2 * x2;
                                    s2_sq[3] += x3 * x3;
                                    s2_cr[0] += x0 * x1;
                                    s2_cr[1] += x0 * x2;
                                    s2_cr[2] += x0 * x3;
                                    s2_cr[3] += x1 * x2;
                                    s2_cr[4] += x1 * x3;
                                    s2_cr[5] += x2 * x3;

                                    let y0 = x0 + d0;
                                    let y1 = x1 + d1;
                                    let y2 = x2 + d2;
                                    let y3 = x3 + d3;

                                    s3_sq[0] += y0 * y0;
                                    s3_sq[1] += y1 * y1;
                                    s3_sq[2] += y2 * y2;
                                    s3_sq[3] += y3 * y3;
                                    s3_cr[0] += y0 * y1;
                                    s3_cr[1] += y0 * y2;
                                    s3_cr[2] += y0 * y3;
                                    s3_cr[3] += y1 * y2;
                                    s3_cr[4] += y1 * y3;
                                    s3_cr[5] += y2 * y3;
                                }
                            }

                            let add_quad = |acc: &mut Gl2Acc, sq: &[i64; 4], cr: &[i64; 6]| {
                                for a in 0..4 {
                                    acc.add_scaled_i64(b_sq[a], sq[a]);
                                }
                                for p in 0..6 {
                                    acc.add_scaled_i64(b_2p[p], cr[p]);
                                }
                            };
                            add_quad(&mut q0, &s0_sq, &s0_cr);
                            add_quad(&mut q2, &s2_sq, &s2_cr);
                            add_quad(&mut q3, &s3_sq, &s3_cr);

                            a0.add_assign(en0.mul(q0.finalize()));
                            a2.add_assign(en2.mul(q2.finalize()));
                            a3.add_assign(en3.mul(q3.finalize()));
                        }
                        *slot = (a0, a2, a3);
                    });
                }
            });

            let mut t0 = Gl2Acc::ZERO;
            let mut t2 = Gl2Acc::ZERO;
            let mut t3 = Gl2Acc::ZERO;
            for (a0, a2, a3) in &partials2 {
                t0.add_acc(a0);
                t2.add_acc(a2);
                t3.add_acc(a3);
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0);
                t2.add_assign(p2);
                t3.add_assign(p3);
            }
            let g0 = t0.finalize();
            let g2 = t2.finalize();
            let g3 = t3.finalize();
            tr.absorb_gl2(label, &g0);
            tr.absorb_gl2(label, &g2);
            tr.absorb_gl2(label, &g3);
            r2 = tr.challenge_gl2(label);
            r_prev = r2;
            rounds.push(SumcheckRoundDeg3Gl2 { g0, g2, g3 });
            ch_msb.push(r2);

            for st in &mut skn_states {
                st.fold_round(r2);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_gl2(e_norm[i], e_norm[i + half_sigs], r2);
            }
            e_norm.truncate(half_sigs);
            let half_ec = e_comp_ext.len() / 2;
            for i in 0..half_ec {
                e_comp_ext[i] = fold_gl2(e_comp_ext[i], e_comp_ext[i + half_ec], r2);
            }
            e_comp_ext.truncate(half_ec);
        }

        // ROUNDS 3 .. n_upper: materialize only at `N/8` + ping-pong reuse!
        let om_r2 = Gl2::ONE.sub(r2);
        let b8 = [
            b4[0].mul(om_r2),
            b4[0].mul(r2),
            b4[1].mul(om_r2),
            b4[1].mul(r2),
            b4[2].mul(om_r2),
            b4[2].mul(r2),
            b4[3].mul(om_r2),
            b4[3].mul(r2),
        ];
        for rd in 3..n_upper {
            let cur_sigs = e_norm.len();
            let half_sigs = cur_sigs / 2;
            let cur_n = cur_sigs * FALCON_N;
            let half_n = cur_n / 2;

            let nt = nthreads(half_n).min(half_sigs).max(1);
            let sig_chunk = (half_sigs + nt - 1) / nt;
            let mut partials = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO, Gl2Acc::ZERO); nt];
            let e_norm_ref = &e_norm;
            let e_comp_ref = &e_comp_ext;

            if rd == 3 {
                s1_ext = vec![Gl2::ZERO; cur_n];
                s2_ext = vec![Gl2::ZERO; cur_n];
                let (n1_lo, n1_hi) = s1_ext.split_at_mut(half_n);
                let (n2_lo, n2_hi) = s2_ext.split_at_mut(half_n);
                let b8_ref = &b8;
                talon_math::config::par_scope(|s| {
                    let mut n1_lo_it = n1_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n1_hi_it = n1_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_lo_it = n2_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_hi_it = n2_hi.chunks_mut(sig_chunk * FALCON_N);
                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let s_start = tid * sig_chunk;
                        let Some(d1_lo) = n1_lo_it.next() else { break };
                        let d1_hi = n1_hi_it.next().unwrap();
                        let d2_lo = n2_lo_it.next().unwrap();
                        let d2_hi = n2_hi_it.next().unwrap();
                        let s_cnt = d1_lo.len() / FALCON_N;
                        s.spawn(move || {
                            let mut a0 = Gl2Acc::ZERO;
                            let mut a2 = Gl2Acc::ZERO;
                            let mut a3 = Gl2Acc::ZERO;
                            for loc in 0..s_cnt {
                                let i = s_start + loc;
                                let en0 = e_norm_ref[i];
                                let en1 = e_norm_ref[i + half_sigs];
                                let den = en1.sub(en0);
                                let en2 = en1.add(den);
                                let en3 = en2.add(den);

                                let mut q0 = Gl2Acc::ZERO;
                                let mut q2 = Gl2Acc::ZERO;
                                let mut q3 = Gl2Acc::ZERO;

                                for c in 0..4 {
                                    let v0 = e_comp_ref[i * 4 + c];
                                    let v1 = e_comp_ref[(i + half_sigs) * 4 + c];
                                    if v0 == Gl2::ZERO && v1 == Gl2::ZERO {
                                        continue;
                                    }
                                    let dv = v1.sub(v0);
                                    let v2 = v1.add(dv);
                                    let v3 = v2.add(dv);
                                    q0.add_assign(v0.square());
                                    q2.add_assign(v2.square());
                                    q3.add_assign(v3.square());
                                }

                                let off_lo = i * FALCON_N;
                                let off_hi = (i + half_sigs) * FALCON_N;
                                let dst_off = loc * FALCON_N;
                                for j in 0..FALCON_N {
                                    let u0 = fold8_i64_gl2(
                                        std::array::from_fn(|k| s1_flat[off_lo + k * cur_n + j]),
                                        b8_ref,
                                    );
                                    let u1 = fold8_i64_gl2(
                                        std::array::from_fn(|k| s1_flat[off_hi + k * cur_n + j]),
                                        b8_ref,
                                    );
                                    d1_lo[dst_off + j] = u0;
                                    d1_hi[dst_off + j] = u1;
                                    let du = u1.sub(u0);
                                    let u2 = u1.add(du);
                                    let u3 = u2.add(du);
                                    q0.add_assign(u0.square());
                                    q2.add_assign(u2.square());
                                    q3.add_assign(u3.square());

                                    let v0 = fold8_i64_gl2(
                                        std::array::from_fn(|k| s2_flat[off_lo + k * cur_n + j]),
                                        b8_ref,
                                    );
                                    let v1 = fold8_i64_gl2(
                                        std::array::from_fn(|k| s2_flat[off_hi + k * cur_n + j]),
                                        b8_ref,
                                    );
                                    d2_lo[dst_off + j] = v0;
                                    d2_hi[dst_off + j] = v1;
                                    let dv = v1.sub(v0);
                                    let v2 = v1.add(dv);
                                    let v3 = v2.add(dv);
                                    q0.add_assign(v0.square());
                                    q2.add_assign(v2.square());
                                    q3.add_assign(v3.square());
                                }
                                a0.add_assign(en0.mul(q0.finalize()));
                                a2.add_assign(en2.mul(q2.finalize()));
                                a3.add_assign(en3.mul(q3.finalize()));
                            }
                            *slot = (a0, a2, a3);
                        });
                    }
                });
            } else {
                // ZERO-ALLOCATION IN-PLACE FOLD for `rd >= 4`!
                let (s1_dst, s1_src_hi) = s1_ext[..2 * cur_n].split_at_mut(cur_n);
                let (n1_lo, n1_hi) = s1_dst.split_at_mut(half_n);
                let (s1_hi_lo, s1_hi_hi) = s1_src_hi.split_at(half_n);

                let (s2_dst, s2_src_hi) = s2_ext[..2 * cur_n].split_at_mut(cur_n);
                let (n2_lo, n2_hi) = s2_dst.split_at_mut(half_n);
                let (s2_hi_lo, s2_hi_hi) = s2_src_hi.split_at(half_n);

                talon_math::config::par_scope(|s| {
                    let mut n1_lo_it = n1_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n1_hi_it = n1_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut s1_hl_it = s1_hi_lo.chunks(sig_chunk * FALCON_N);
                    let mut s1_hh_it = s1_hi_hi.chunks(sig_chunk * FALCON_N);
                    let mut n2_lo_it = n2_lo.chunks_mut(sig_chunk * FALCON_N);
                    let mut n2_hi_it = n2_hi.chunks_mut(sig_chunk * FALCON_N);
                    let mut s2_hl_it = s2_hi_lo.chunks(sig_chunk * FALCON_N);
                    let mut s2_hh_it = s2_hi_hi.chunks(sig_chunk * FALCON_N);
                    for (tid, slot) in partials.iter_mut().enumerate() {
                        let s_start = tid * sig_chunk;
                        let Some(d1_lo) = n1_lo_it.next() else { break };
                        let d1_hi = n1_hi_it.next().unwrap();
                        let r1_hl = s1_hl_it.next().unwrap();
                        let r1_hh = s1_hh_it.next().unwrap();
                        let d2_lo = n2_lo_it.next().unwrap();
                        let d2_hi = n2_hi_it.next().unwrap();
                        let r2_hl = s2_hl_it.next().unwrap();
                        let r2_hh = s2_hh_it.next().unwrap();
                        let s_cnt = d1_lo.len() / FALCON_N;
                        s.spawn(move || {
                            let mut a0 = Gl2Acc::ZERO;
                            let mut a2 = Gl2Acc::ZERO;
                            let mut a3 = Gl2Acc::ZERO;
                            for loc in 0..s_cnt {
                                let i = s_start + loc;
                                let en0 = e_norm_ref[i];
                                let en1 = e_norm_ref[i + half_sigs];
                                let den = en1.sub(en0);
                                let en2 = en1.add(den);
                                let en3 = en2.add(den);

                                let mut q0 = Gl2Acc::ZERO;
                                let mut q2 = Gl2Acc::ZERO;
                                let mut q3 = Gl2Acc::ZERO;

                                for c in 0..4 {
                                    let v0 = e_comp_ref[i * 4 + c];
                                    let v1 = e_comp_ref[(i + half_sigs) * 4 + c];
                                    if v0 == Gl2::ZERO && v1 == Gl2::ZERO {
                                        continue;
                                    }
                                    let dv = v1.sub(v0);
                                    let v2 = v1.add(dv);
                                    let v3 = v2.add(dv);
                                    q0.add_assign(v0.square());
                                    q2.add_assign(v2.square());
                                    q3.add_assign(v3.square());
                                }

                                let dst_off = loc * FALCON_N;
                                for j in 0..FALCON_N {
                                    let k = dst_off + j;
                                    let u0 = fold_gl2(d1_lo[k], r1_hl[k], r_prev);
                                    let u1 = fold_gl2(d1_hi[k], r1_hh[k], r_prev);
                                    d1_lo[k] = u0;
                                    d1_hi[k] = u1;
                                    let du = u1.sub(u0);
                                    let u2 = u1.add(du);
                                    let u3 = u2.add(du);
                                    q0.add_assign(u0.square());
                                    q2.add_assign(u2.square());
                                    q3.add_assign(u3.square());

                                    let v0 = fold_gl2(d2_lo[k], r2_hl[k], r_prev);
                                    let v1 = fold_gl2(d2_hi[k], r2_hh[k], r_prev);
                                    d2_lo[k] = v0;
                                    d2_hi[k] = v1;
                                    let dv = v1.sub(v0);
                                    let v2 = v1.add(dv);
                                    let v3 = v2.add(dv);
                                    q0.add_assign(v0.square());
                                    q2.add_assign(v2.square());
                                    q3.add_assign(v3.square());
                                }
                                a0.add_assign(en0.mul(q0.finalize()));
                                a2.add_assign(en2.mul(q2.finalize()));
                                a3.add_assign(en3.mul(q3.finalize()));
                            }
                            *slot = (a0, a2, a3);
                        });
                    }
                });
            }

            let mut t0 = Gl2Acc::ZERO;
            let mut t2 = Gl2Acc::ZERO;
            let mut t3 = Gl2Acc::ZERO;
            for (a0, a2, a3) in &partials {
                t0.add_acc(a0);
                t2.add_acc(a2);
                t3.add_acc(a3);
            }
            for st in &skn_states {
                let (p0, p2, p3) = st.round_evals();
                t0.add_assign(p0);
                t2.add_assign(p2);
                t3.add_assign(p3);
            }

            let g0 = t0.finalize();
            let g2 = t2.finalize();
            let g3 = t3.finalize();
            tr.absorb_gl2(label, &g0);
            tr.absorb_gl2(label, &g2);
            tr.absorb_gl2(label, &g3);
            r_prev = tr.challenge_gl2(label);
            rounds.push(SumcheckRoundDeg3Gl2 { g0, g2, g3 });
            ch_msb.push(r_prev);

            for st in &mut skn_states {
                st.fold_round(r_prev);
            }
            for i in 0..half_sigs {
                e_norm[i] = fold_gl2(e_norm[i], e_norm[i + half_sigs], r_prev);
            }
            e_norm.truncate(half_sigs);
            let half_ec = e_comp_ext.len() / 2;
            for i in 0..half_ec {
                e_comp_ext[i] = fold_gl2(e_comp_ext[i], e_comp_ext[i + half_ec], r_prev);
            }
            e_comp_ext.truncate(half_ec);
        }

        if n_upper == 1 {
            s1_ext = (0..j0)
                .map(|i| fold_i64_gl2(s1_flat[i], s1_flat[i + j0], r0))
                .collect();
            s2_ext = (0..j0)
                .map(|i| fold_i64_gl2(s2_flat[i], s2_flat[i + j0], r0))
                .collect();
        } else if n_upper == 2 {
            s1_ext = (0..j0)
                .map(|i| {
                    fold4_i64_gl2(
                        [s1_flat[i], s1_flat[i + j0], s1_flat[i + 2 * j0], s1_flat[i + 3 * j0]],
                        b4,
                    )
                })
                .collect();
            s2_ext = (0..j0)
                .map(|i| {
                    fold4_i64_gl2(
                        [s2_flat[i], s2_flat[i + j0], s2_flat[i + 2 * j0], s2_flat[i + 3 * j0]],
                        b4,
                    )
                })
                .collect();
        } else if n_upper == 3 {
            s1_ext = (0..j0)
                .map(|i| fold8_i64_gl2(std::array::from_fn(|k| s1_flat[i + k * j0]), &b8))
                .collect();
            s2_ext = (0..j0)
                .map(|i| fold8_i64_gl2(std::array::from_fn(|k| s2_flat[i + k * j0]), &b8))
                .collect();
        } else {
            for i in 0..j0 {
                s1_ext[i] = fold_gl2(s1_ext[i], s1_ext[i + j0], r_prev);
                s2_ext[i] = fold_gl2(s2_ext[i], s2_ext[i + j0], r_prev);
            }
            s1_ext.truncate(j0);
            s2_ext.truncate(j0);
        }
    } else {
        s1_ext = s1_flat.iter().map(|&x| Gl2::from_i64(x)).collect();
        s2_ext = s2_flat.iter().map(|&x| Gl2::from_i64(x)).collect();
        e_comp_ext = e_compact_i64.iter().map(|&x| Gl2::from_i64(x)).collect();
    }

    // STAGE 0 TAIL (`len = J_0 <= 4096`)
    debug_assert!(skn_states[0].in_stage0());
    let rem_sigs = j0 / FALCON_N;
    let mut e_ext = vec![Gl2::ZERO; j0];
    for i in 0..rem_sigs {
        e_ext[i * FALCON_N..i * FALCON_N + 4].copy_from_slice(&e_comp_ext[i * 4..i * 4 + 4]);
    }
    let mut e_norm_full = vec![Gl2::ZERO; j0];
    for i in 0..rem_sigs {
        e_norm_full[i * FALCON_N..(i + 1) * FALCON_N].fill(e_norm[i]);
    }
    let mut w1 = skn_states[0].materialize_stage0_weights();
    let mut w2 = skn_states[1].materialize_stage0_weights();
    let mut we = skn_states[2].materialize_stage0_weights();

    let mut cur_len = j0;
    for _ in 0..s0_vars {
        let half = cur_len / 2;
        let mut a0 = Gl2Acc::ZERO;
        let mut a2 = Gl2Acc::ZERO;
        let mut a3 = Gl2Acc::ZERO;
        for i in 0..half {
            let en0 = e_norm_full[i];
            let en1 = e_norm_full[i + half];
            let den = en1.sub(en0);
            let en2 = en1.add(den);
            let en3 = en2.add(den);

            let mut q0 = Gl2::ZERO;
            let mut q2 = Gl2::ZERO;
            let mut q3 = Gl2::ZERO;
            for (v_tbl, w_tbl) in [(&s1_ext, &w1), (&s2_ext, &w2), (&e_ext, &we)] {
                let v0 = v_tbl[i];
                let v1 = v_tbl[i + half];
                if v0 == Gl2::ZERO && v1 == Gl2::ZERO {
                    continue;
                }
                let dv = v1.sub(v0);
                let v2 = v1.add(dv);
                let v3 = v2.add(dv);
                q0 = q0.add(v0.square());
                q2 = q2.add(v2.square());
                q3 = q3.add(v3.square());

                let w0 = w_tbl[i];
                let w1v = w_tbl[i + half];
                let dw = w1v.sub(w0);
                let w2v = w1v.add(dw);
                let w3v = w2v.add(dw);
                a0.add_assign(w0.mul(v0));
                a2.add_assign(w2v.mul(v2));
                a3.add_assign(w3v.mul(v3));
            }
            a0.add_assign(en0.mul(q0));
            a2.add_assign(en2.mul(q2));
            a3.add_assign(en3.mul(q3));
        }

        let g0 = a0.finalize();
        let g2 = a2.finalize();
        let g3 = a3.finalize();
        tr.absorb_gl2(label, &g0);
        tr.absorb_gl2(label, &g2);
        tr.absorb_gl2(label, &g3);
        let r = tr.challenge_gl2(label);
        rounds.push(SumcheckRoundDeg3Gl2 { g0, g2, g3 });
        ch_msb.push(r);

        for i in 0..half {
            e_norm_full[i] = fold_gl2(e_norm_full[i], e_norm_full[i + half], r);
            s1_ext[i] = fold_gl2(s1_ext[i], s1_ext[i + half], r);
            s2_ext[i] = fold_gl2(s2_ext[i], s2_ext[i + half], r);
            e_ext[i] = fold_gl2(e_ext[i], e_ext[i + half], r);
            w1[i] = fold_gl2(w1[i], w1[i + half], r);
            w2[i] = fold_gl2(w2[i], w2[i + half], r);
            we[i] = fold_gl2(we[i], we[i + half], r);
        }
        cur_len = half;
    }

    ch_msb.reverse();
    let proof = UnifiedSumcheckProofGl2 {
        rounds,
        final_v: vec![s1_ext[0], s2_ext[0], e_ext[0]],
    };
    (proof, ch_msb)
}
