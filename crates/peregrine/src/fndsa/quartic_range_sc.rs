//! Degree-5 quartic digit-range sumcheck (`QuarticRangeProof`) for exact compressed-encoding
//! FN-DSA-512 aggregation.
//!
//! Proves `Q8(P_{a0}) = 0` and links `Q16_{lo,hi}(P_{a1,a2})` to the four [`super::DigitSplitProof`]
//! final claims over `log_n + 9` MSB-first rounds:
//! - **Rounds 0 & 1:** fused split-`eq` bivariate quartet histograms (`256` / `4,096` buckets;
//!   `0` field muls per entry in both rounds).
//! - **Round 2:** compact octet sweep via Depressed Taylor Quartics (`22` muls vs `48`) +
//!   zero-mul eighth-size materialization already shifted into depressed coordinates.
//! - **Rounds `3..log_n`:** eighth-size Gruen `eq`-factored Depressed Taylor rounds + fused
//!   AVX-512 multi-array folds.
//! - **Last 9 rounds:** unshift `512` elements back to `(P_0, P_1, P_2)` and fold `512 -> 1`.

use talon_math::arch::avx512::Avx512Q64Token;
use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext};
use talon_math::transcript::Transcript;

use super::codec::build_eq_table_512;
use super::range_poly::{
    CombinedDeg4Q64, DepressedDeg4Q64, P_VALS, build_split_eq_weights, eq_bit_at_ext, eval_q8_i64,
    eval_q8_q64, eval_q16_hi_i64, finish_deg5_gruen, finish_deg5_gruen_taylor, flush_dirty_hist,
    pack_quartet_p4, pack_quartet_p8, taylor_q8_depressed_0234, taylor_q8_depressed_234,
};
use crate::piop::{
    SumcheckRoundDeg5Q64, absorb_u64s, eval_deg5_from_012345, fold_multi_q64_in_place,
    fold_q64_in_place,
};
use crate::wire::deg5_rounds_canonical;
use crate::{FALCON_N, is_canon_q64_ext};

/// Complete degree-5 quartic digit-range (`range_leaf`) sumcheck proof.
#[derive(Clone, Debug)]
pub struct QuarticRangeProof {
    pub rounds: Vec<SumcheckRoundDeg5Q64>,
    pub v_p0: Q64Ext,
    pub v_p1: Q64Ext,
    pub v_p2: Q64Ext,
}

/// Verify canonicality of every `Q64Ext` element inside [`QuarticRangeProof`].
pub(crate) fn quartic_range_canonical(p: &QuarticRangeProof) -> bool {
    deg5_rounds_canonical(&p.rounds)
        && is_canon_q64_ext(p.v_p0)
        && is_canon_q64_ext(p.v_p1)
        && is_canon_q64_ext(p.v_p2)
}

/// Depressed monic quartic parameterization for `(f1, f2)` when both leading coefficients are non-zero.
#[derive(Clone, Copy)]
struct DepressedPair {
    c4_1: Q64Ext,
    d1: DepressedDeg4Q64,
    c4_2: Q64Ext,
    d2: DepressedDeg4Q64,
}

/// Mutable state carried across the `log_n + 9` rounds of [`prove_quartic_range_sumcheck`].
struct QuarticState {
    rounds: Vec<SumcheckRoundDeg5Q64>,
    ch_msb: Vec<Q64Ext>,
    claim_cur: Q64Ext,
    eq_prefix: Q64Ext,
}

impl QuarticState {
    fn new(n_vars: usize, init_claim: Q64Ext) -> Self {
        Self {
            rounds: Vec::with_capacity(n_vars),
            ch_msb: Vec::with_capacity(n_vars),
            claim_cur: init_claim,
            eq_prefix: Q64Ext::ONE,
        }
    }

    fn record_round(&mut self, gv: [Q64Ext; 6], zk: Q64Ext, tr: &mut Transcript) -> Q64Ext {
        absorb_u64s(
            tr,
            b"pf_s2",
            &[
                gv[0].c0, gv[0].c1, gv[2].c0, gv[2].c1, gv[3].c0, gv[3].c1, gv[4].c0, gv[4].c1,
                gv[5].c0, gv[5].c1,
            ],
        );
        let r = challenge_q64_ext(tr, b"pf_s2");
        self.claim_cur = eval_deg5_from_012345(gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], r);
        self.eq_prefix = self.eq_prefix.mul(eq_bit_at_ext(zk, r));
        self.rounds.push(SumcheckRoundDeg5Q64 {
            g0: gv[0],
            g2: gv[2],
            g3: gv[3],
            g4: gv[4],
            g5: gv[5],
        });
        self.ch_msb.push(r);
        r
    }
}

/// Accumulate `(q0_mass[256], q1_mass[4096], q2_mass[4096])` bivariate quartet masses for Rounds 0 & 1.
fn accumulate_quartic_quartets(
    n_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    r1_rem1: &[Q64Ext],
    eq_r1_coef: &[Q64Ext; FALCON_N],
) -> ([Q64Ext; 256], Vec<Q64Ext>, Vec<Q64Ext>) {
    let q_sigs = n_sigs / 4;
    let (lo_bits, eq_hi, w_lo) = build_split_eq_weights(r1_rem1, eq_r1_coef);
    let lo_sigs = 1usize << lo_bits;
    let hi_sigs = q_sigs >> lo_bits;

    let nt = num_threads().min(hi_sigs).max(1);
    let ch = hi_sigs.div_ceil(nt);
    let mut thread_qhists: Vec<(Vec<Q64ExtAcc>, Vec<Q64ExtAcc>, Vec<Q64ExtAcc>)> = (0..nt)
        .map(|_| {
            (
                vec![Q64ExtAcc::ZERO; 256],
                vec![Q64ExtAcc::ZERO; 4096],
                vec![Q64ExtAcc::ZERO; 4096],
            )
        })
        .collect();

    par_scope(|scope| {
        let eq_hi_s = eq_hi.as_slice();
        let w_lo_s = w_lo.as_slice();
        for (tid, slot) in thread_qhists.iter_mut().enumerate() {
            let h_start = tid * ch;
            let h_end = (h_start + ch).min(hi_sigs);
            if h_start >= h_end {
                continue;
            }
            scope.spawn(move || {
                let (h0, h1, h2) = slot;
                let mut r0 = [Q64Ext::ZERO; 256];
                let mut r1 = vec![Q64Ext::ZERO; 4096];
                let mut r2 = vec![Q64Ext::ZERO; 4096];
                let mut m0 = [0u64; 4];
                let mut m1 = [0u64; 64];
                let mut m2 = [0u64; 64];
                for hi in h_start..h_end {
                    let eh = eq_hi_s[hi];
                    let i_base = hi << lo_bits;
                    for lo in 0..lo_sigs {
                        let i = i_base | lo;
                        let b00 = i * FALCON_N;
                        let b01 = (i + q_sigs) * FALCON_N;
                        let b10 = (i + 2 * q_sigs) * FALCON_N;
                        let b11 = (i + 3 * q_sigs) * FALCON_N;
                        let w_off = lo * FALCON_N;
                        for j in 0..FALCON_N {
                            let w = w_lo_s[w_off + j];
                            let q0 = pack_quartet_p4(
                                a0_i16[b00 + j],
                                a0_i16[b01 + j],
                                a0_i16[b10 + j],
                                a0_i16[b11 + j],
                            );
                            r0[q0] = r0[q0].add(w);
                            m0[q0 >> 6] |= 1u64 << (q0 & 63);

                            let q1 = pack_quartet_p8(
                                a1_i16[b00 + j],
                                a1_i16[b01 + j],
                                a1_i16[b10 + j],
                                a1_i16[b11 + j],
                            );
                            r1[q1] = r1[q1].add(w);
                            m1[q1 >> 6] |= 1u64 << (q1 & 63);

                            let q2 = pack_quartet_p8(
                                a2_i16[b00 + j],
                                a2_i16[b01 + j],
                                a2_i16[b10 + j],
                                a2_i16[b11 + j],
                            );
                            r2[q2] = r2[q2].add(w);
                            m2[q2 >> 6] |= 1u64 << (q2 & 63);
                        }
                    }
                    flush_dirty_hist(eh, &mut r0, &mut m0, h0);
                    flush_dirty_hist(eh, &mut r1, &mut m1, h1);
                    flush_dirty_hist(eh, &mut r2, &mut m2, h2);
                }
            });
        }
    });

    let mut q0_mass = [Q64Ext::ZERO; 256];
    for (q, dst) in q0_mass.iter_mut().enumerate() {
        let mut acc = Q64ExtAcc::ZERO;
        for (h0, _, _) in &thread_qhists {
            acc.add_assign(h0[q].finalize());
        }
        *dst = acc.finalize();
    }
    let mut q1_mass = vec![Q64Ext::ZERO; 4096];
    let mut q2_mass = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let mut a1 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        for (_, h1, h2) in &thread_qhists {
            a1.add_assign(h1[q].finalize());
            a2.add_assign(h2[q].finalize());
        }
        q1_mass[q] = a1.finalize();
        q2_mass[q] = a2.finalize();
    }
    (q0_mass, q1_mass, q2_mass)
}

/// Evaluate Rounds 0 & 1 directly from `(q0_mass, q1_mass, q2_mass)`, returning
/// `(r1, p_a0_16, p_lut)` for Round 2.
#[allow(clippy::too_many_arguments)]
fn run_quartic_r0_r1(
    q0_mass: &[Q64Ext; 256],
    q1_mass: &[Q64Ext],
    q2_mass: &[Q64Ext],
    z0: Q64Ext,
    z1: Q64Ext,
    g2: &[Q64Ext; 5],
    f1: CombinedDeg4Q64,
    f2: CombinedDeg4Q64,
    state: &mut QuarticState,
    tr: &mut Transcript,
) -> (Q64Ext, [Q64Ext; 16], [Q64Ext; 64]) {
    let one_m_z1 = Q64Ext::ONE.sub(z1);
    let mut pair0_m = [Q64ExtAcc::ZERO; 16];
    for (q, &m) in q0_mass.iter().enumerate() {
        if m == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 6) & 3) << 2) | ((q >> 2) & 3);
        let k1 = (((q >> 4) & 3) << 2) | (q & 3);
        pair0_m[k0].add_mul(one_m_z1, m);
        pair0_m[k1].add_mul(z1, m);
    }
    let mut pair1_m = [Q64ExtAcc::ZERO; 64];
    let mut pair2_m = [Q64ExtAcc::ZERO; 64];
    for q in 0..4096 {
        let m1 = q1_mass[q];
        let m2 = q2_mass[q];
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        if m1 != Q64Ext::ZERO {
            pair1_m[k0].add_mul(one_m_z1, m1);
            pair1_m[k1].add_mul(z1, m1);
        }
        if m2 != Q64Ext::ZERO {
            pair2_m[k0].add_mul(one_m_z1, m2);
            pair2_m[k1].add_mul(z1, m2);
        }
    }

    let mut s_r0 = [Q64ExtAcc::ZERO; 4]; // t = 0, 2, 3, 4
    for p0 in 0..4 {
        let v0 = P_VALS[p0];
        for p1 in 0..4 {
            let k = (p0 << 2) | p1;
            let w = g2[0].mul(pair0_m[k].finalize());
            let dv = P_VALS[p1] - v0;
            let pts = [
                v0,
                P_VALS[p1] + dv,
                P_VALS[p1] + 2 * dv,
                P_VALS[p1] + 3 * dv,
            ];
            for e in 0..4 {
                let q = eval_q8_i64(pts[e]);
                if q != 0 {
                    s_r0[e].add_scaled_i64(w, q);
                }
            }
        }
    }
    for p0 in 0..8 {
        let v0 = P_VALS[p0];
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let w1 = pair1_m[k].finalize();
            let w2 = pair2_m[k].finalize();
            let dv = P_VALS[p1] - v0;
            let pts = [
                v0,
                P_VALS[p1] + dv,
                P_VALS[p1] + 2 * dv,
                P_VALS[p1] + 3 * dv,
            ];
            let w1_lo = g2[1].mul(w1);
            let w1_hi = g2[2].mul(w1);
            let w2_lo = g2[3].mul(w2);
            let w2_hi = g2[4].mul(w2);
            for e in 0..4 {
                let ql = eval_q8_i64(pts[e]);
                let qh = eval_q16_hi_i64(pts[e]);
                if ql != 0 {
                    s_r0[e].add_scaled_i64(w1_lo.add(w2_lo), ql);
                }
                if qh != 0 {
                    s_r0[e].add_scaled_i64(w1_hi.add(w2_hi), qh);
                }
            }
        }
    }
    let gv0 = finish_deg5_gruen(
        std::array::from_fn(|e| s_r0[e].finalize()),
        z0,
        state.eq_prefix,
        state.claim_cur,
    );
    let r0 = state.record_round(gv0, z0, tr);

    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let mut p_lut = [Q64Ext::ZERO; 64];
    let mut f1_0_lut = [Q64Ext::ZERO; 64];
    let mut f2_0_lut = [Q64Ext::ZERO; 64];
    for p0 in 0..8 {
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let pv = one_m_r0
                .scale_base(P_VALS[p0] as u64)
                .add(r0.scale_base(P_VALS[p1] as u64));
            p_lut[k] = pv;
            f1_0_lut[k] = f1.eval(pv);
            f2_0_lut[k] = f2.eval(pv);
        }
    }
    let mut p_a0_16 = [Q64Ext::ZERO; 16];
    let mut a0_q8_0 = [Q64Ext::ZERO; 16];
    for p0 in 0..4 {
        for p1 in 0..4 {
            let k = (p0 << 2) | p1;
            let pv = p_lut[(p0 << 3) | p1];
            p_a0_16[k] = pv;
            a0_q8_0[k] = g2[0].mul(eval_q8_q64(pv));
        }
    }

    let mut s_r1 = [Q64ExtAcc::ZERO; 4]; // t = 0, 2, 3, 4
    for (q, &m) in q0_mass.iter().enumerate() {
        if m == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 6) & 3) << 2) | ((q >> 2) & 3);
        let k1 = (((q >> 4) & 3) << 2) | (q & 3);
        let u0 = p_a0_16[k0];
        let u1 = p_a0_16[k1];
        let du = u1.sub(u0);
        let u2 = u1.add(du);
        let u3 = u2.add(du);
        let u4 = u3.add(du);
        s_r1[0].add_mul(m, a0_q8_0[k0]);
        s_r1[1].add_mul(m, g2[0].mul(eval_q8_q64(u2)));
        s_r1[2].add_mul(m, g2[0].mul(eval_q8_q64(u3)));
        s_r1[3].add_mul(m, g2[0].mul(eval_q8_q64(u4)));
    }
    for q in 0..4096 {
        let m1 = q1_mass[q];
        let m2 = q2_mass[q];
        if m1 == Q64Ext::ZERO && m2 == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        let u0 = p_lut[k0];
        let u1 = p_lut[k1];
        let du = u1.sub(u0);
        let u2 = u1.add(du);
        let u3 = u2.add(du);
        let u4 = u3.add(du);
        if m1 != Q64Ext::ZERO {
            s_r1[0].add_mul(m1, f1_0_lut[k0]);
            s_r1[1].add_mul(m1, f1.eval(u2));
            s_r1[2].add_mul(m1, f1.eval(u3));
            s_r1[3].add_mul(m1, f1.eval(u4));
        }
        if m2 != Q64Ext::ZERO {
            s_r1[0].add_mul(m2, f2_0_lut[k0]);
            s_r1[1].add_mul(m2, f2.eval(u2));
            s_r1[2].add_mul(m2, f2.eval(u3));
            s_r1[3].add_mul(m2, f2.eval(u4));
        }
    }
    let gv1 = finish_deg5_gruen(
        std::array::from_fn(|e| s_r1[e].finalize()),
        z1,
        state.eq_prefix,
        state.claim_cur,
    );
    let r1 = state.record_round(gv1, z1, tr);

    (r1, p_a0_16, p_lut)
}

/// Round-2 octet sweep via Depressed Taylor Quartics (`22` muls per entry).
#[allow(clippy::too_many_arguments)]
fn eval_quartic_r2_depressed(
    o_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    eq_rem2: &[Q64Ext],
    eq_r1_coef: &[Q64Ext; FALCON_N],
    g2_0: Q64Ext,
    s0_q8: Q64Ext,
    dep: DepressedPair,
    p0_r01: &[Q64Ext; 256],
    a0_r01_0: &[Q64Ext; 256],
    c2_0_r01: &[Q64Ext; 256],
    p_r01: &[Q64Ext],
    f1_r01_0: &[Q64Ext],
    f2_r01_0: &[Q64Ext],
) -> [Q64Ext; 4] {
    let y0_r01: [Q64Ext; 256] = std::array::from_fn(|q| p0_r01[q].add(s0_q8));
    let mut y1_r01 = vec![Q64Ext::ZERO; 4096];
    let mut c2_1_r01 = vec![Q64Ext::ZERO; 4096];
    let mut y2_r01 = vec![Q64Ext::ZERO; 4096];
    let mut c2_2_r01 = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let y1 = p_r01[q].add(dep.d1.shift);
        y1_r01[q] = y1;
        c2_1_r01[q] = y1.mul(y1).scale_base(6).add(dep.d1.b2);
        let y2 = p_r01[q].add(dep.d2.shift);
        y2_r01[q] = y2;
        c2_2_r01[q] = y2.mul(y2).scale_base(6).add(dep.d2.b2);
    }

    let nt = num_threads().min(o_sigs).max(1);
    let ch = o_sigs.div_ceil(nt);
    let mut parts = vec![[Q64ExtAcc::ZERO; 4]; nt];
    par_scope(|scope| {
        let y0_s = &y0_r01;
        let y1_s = y1_r01.as_slice();
        let c21_s = c2_1_r01.as_slice();
        let y2_s = y2_r01.as_slice();
        let c22_s = c2_2_r01.as_slice();
        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(o_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut m_acc = [Q64ExtAcc::ZERO; 4]; // A0, A2, A3, A4
                for i in s_start..s_end {
                    let es = eq_rem2[i];
                    let b0 = i * FALCON_N;
                    let b1 = (i + o_sigs) * FALCON_N;
                    let b2 = (i + 2 * o_sigs) * FALCON_N;
                    let b3 = (i + 3 * o_sigs) * FALCON_N;
                    let b4 = (i + 4 * o_sigs) * FALCON_N;
                    let b5 = (i + 5 * o_sigs) * FALCON_N;
                    let b6 = (i + 6 * o_sigs) * FALCON_N;
                    let b7 = (i + 7 * o_sigs) * FALCON_N;
                    let mut r0_acc = Q64ExtAcc::ZERO;
                    let mut q0_t = [Q64ExtAcc::ZERO; 3]; // A2, A3, A4
                    let mut q1_t = [Q64ExtAcc::ZERO; 3];
                    let mut q2_t = [Q64ExtAcc::ZERO; 3];

                    for j in 0..FALCON_N {
                        let ec = eq_r1_coef[j];
                        let q0_lo = pack_quartet_p4(
                            a0_i16[b0 + j],
                            a0_i16[b2 + j],
                            a0_i16[b4 + j],
                            a0_i16[b6 + j],
                        );
                        let q0_hi = pack_quartet_p4(
                            a0_i16[b1 + j],
                            a0_i16[b3 + j],
                            a0_i16[b5 + j],
                            a0_i16[b7 + j],
                        );
                        let q1_lo = pack_quartet_p8(
                            a1_i16[b0 + j],
                            a1_i16[b2 + j],
                            a1_i16[b4 + j],
                            a1_i16[b6 + j],
                        );
                        let q1_hi = pack_quartet_p8(
                            a1_i16[b1 + j],
                            a1_i16[b3 + j],
                            a1_i16[b5 + j],
                            a1_i16[b7 + j],
                        );
                        let q2_lo = pack_quartet_p8(
                            a2_i16[b0 + j],
                            a2_i16[b2 + j],
                            a2_i16[b4 + j],
                            a2_i16[b6 + j],
                        );
                        let q2_hi = pack_quartet_p8(
                            a2_i16[b1 + j],
                            a2_i16[b3 + j],
                            a2_i16[b5 + j],
                            a2_i16[b7 + j],
                        );

                        r0_acc.add_mul(
                            ec,
                            a0_r01_0[q0_lo].add(f1_r01_0[q1_lo]).add(f2_r01_0[q2_lo]),
                        );
                        let u0 = y0_s[q0_lo];
                        let t0 = taylor_q8_depressed_234(u0, c2_0_r01[q0_lo], y0_s[q0_hi].sub(u0));
                        let v0 = y1_s[q1_lo];
                        let t1 = DepressedDeg4Q64::taylor_234_from_c2(
                            v0,
                            c21_s[q1_lo],
                            y1_s[q1_hi].sub(v0),
                        );
                        let w0 = y2_s[q2_lo];
                        let t2 = DepressedDeg4Q64::taylor_234_from_c2(
                            w0,
                            c22_s[q2_lo],
                            y2_s[q2_hi].sub(w0),
                        );
                        for e in 0..3 {
                            q0_t[e].add_mul(ec, t0[e]);
                            q1_t[e].add_mul(ec, t1[e]);
                            q2_t[e].add_mul(ec, t2[e]);
                        }
                    }
                    m_acc[0].add_mul(es, r0_acc.finalize());
                    for e in 0..3 {
                        let row = g2_0
                            .mul(q0_t[e].finalize())
                            .add(dep.c4_1.mul(q1_t[e].finalize()))
                            .add(dep.c4_2.mul(q2_t[e].finalize()));
                        m_acc[e + 1].add_mul(es, row);
                    }
                }
                *slot = m_acc;
            });
        }
    });

    let mut m_tot = [Q64ExtAcc::ZERO; 4];
    for p in parts {
        for e in 0..4 {
            m_tot[e].add_assign(p[e].finalize());
        }
    }
    std::array::from_fn(|e| m_tot[e].finalize())
}

/// Round-2 octet sweep fallback when either combined quartic has a degenerate `c4 == 0` leading term.
#[allow(clippy::too_many_arguments)]
fn eval_quartic_r2_general(
    o_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    eq_rem2: &[Q64Ext],
    eq_r1_coef: &[Q64Ext; FALCON_N],
    g2_0: Q64Ext,
    f1: CombinedDeg4Q64,
    f2: CombinedDeg4Q64,
    p0_r01: &[Q64Ext; 256],
    a0_r01_0: &[Q64Ext; 256],
    p_r01: &[Q64Ext],
    f1_r01_0: &[Q64Ext],
    f2_r01_0: &[Q64Ext],
) -> [Q64Ext; 4] {
    let nt = num_threads().min(o_sigs).max(1);
    let ch = o_sigs.div_ceil(nt);
    let mut parts = vec![[Q64ExtAcc::ZERO; 4]; nt];
    par_scope(|scope| {
        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(o_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut s_acc = [Q64ExtAcc::ZERO; 4];
                for i in s_start..s_end {
                    let es = eq_rem2[i];
                    let b0 = i * FALCON_N;
                    let b1 = (i + o_sigs) * FALCON_N;
                    let b2 = (i + 2 * o_sigs) * FALCON_N;
                    let b3 = (i + 3 * o_sigs) * FALCON_N;
                    let b4 = (i + 4 * o_sigs) * FALCON_N;
                    let b5 = (i + 5 * o_sigs) * FALCON_N;
                    let b6 = (i + 6 * o_sigs) * FALCON_N;
                    let b7 = (i + 7 * o_sigs) * FALCON_N;
                    let mut r0_acc = Q64ExtAcc::ZERO;
                    let mut q0_t = [Q64ExtAcc::ZERO; 3];
                    let mut f12_t = [Q64ExtAcc::ZERO; 3];

                    for j in 0..FALCON_N {
                        let ec = eq_r1_coef[j];
                        let q0_lo = pack_quartet_p4(
                            a0_i16[b0 + j],
                            a0_i16[b2 + j],
                            a0_i16[b4 + j],
                            a0_i16[b6 + j],
                        );
                        let q0_hi = pack_quartet_p4(
                            a0_i16[b1 + j],
                            a0_i16[b3 + j],
                            a0_i16[b5 + j],
                            a0_i16[b7 + j],
                        );
                        let q1_lo = pack_quartet_p8(
                            a1_i16[b0 + j],
                            a1_i16[b2 + j],
                            a1_i16[b4 + j],
                            a1_i16[b6 + j],
                        );
                        let q1_hi = pack_quartet_p8(
                            a1_i16[b1 + j],
                            a1_i16[b3 + j],
                            a1_i16[b5 + j],
                            a1_i16[b7 + j],
                        );
                        let q2_lo = pack_quartet_p8(
                            a2_i16[b0 + j],
                            a2_i16[b2 + j],
                            a2_i16[b4 + j],
                            a2_i16[b6 + j],
                        );
                        let q2_hi = pack_quartet_p8(
                            a2_i16[b1 + j],
                            a2_i16[b3 + j],
                            a2_i16[b5 + j],
                            a2_i16[b7 + j],
                        );

                        r0_acc.add_mul(
                            ec,
                            a0_r01_0[q0_lo].add(f1_r01_0[q1_lo]).add(f2_r01_0[q2_lo]),
                        );
                        let u0 = p0_r01[q0_lo];
                        let u1 = p0_r01[q0_hi];
                        let du = u1.sub(u0);
                        let us = [u1.add(du), u1.add(du).add(du), u1.add(du).add(du).add(du)];
                        let v0 = p_r01[q1_lo];
                        let v1 = p_r01[q1_hi];
                        let dv = v1.sub(v0);
                        let vs = [v1.add(dv), v1.add(dv).add(dv), v1.add(dv).add(dv).add(dv)];
                        let w0 = p_r01[q2_lo];
                        let w1 = p_r01[q2_hi];
                        let dw = w1.sub(w0);
                        let ws = [w1.add(dw), w1.add(dw).add(dw), w1.add(dw).add(dw).add(dw)];
                        for e in 0..3 {
                            q0_t[e].add_mul(ec, eval_q8_q64(us[e]));
                            f12_t[e].add_mul(ec, f1.eval(vs[e]).add(f2.eval(ws[e])));
                        }
                    }
                    s_acc[0].add_mul(es, r0_acc.finalize());
                    for e in 0..3 {
                        s_acc[e + 1]
                            .add_mul(es, g2_0.mul(q0_t[e].finalize()).add(f12_t[e].finalize()));
                    }
                }
                *slot = s_acc;
            });
        }
    });

    let mut s_tot = [Q64ExtAcc::ZERO; 4];
    for p in parts {
        for e in 0..4 {
            s_tot[e].add_assign(p[e].finalize());
        }
    }
    std::array::from_fn(|e| s_tot[e].finalize())
}

/// Materialize eighth-size `[p0_v, p1_v, p2_v]` (already shifted by `shifts` when depressed)
/// with zero per-element multiplications.
#[allow(clippy::too_many_arguments)]
fn materialize_eighth_shifted(
    o_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    p0_r01: &[Q64Ext; 256],
    p_r01: &[Q64Ext],
    r2: Q64Ext,
    shifts: [Q64Ext; 3],
) -> [Vec<Q64Ext>; 3] {
    let one_m_r2 = Q64Ext::ONE.sub(r2);
    let p0_a: [Q64Ext; 256] = std::array::from_fn(|q| one_m_r2.mul(p0_r01[q].add(shifts[0])));
    let p0_b: [Q64Ext; 256] = std::array::from_fn(|q| r2.mul(p0_r01[q].add(shifts[0])));
    let p1_a: Vec<Q64Ext> = p_r01
        .iter()
        .map(|&v| one_m_r2.mul(v.add(shifts[1])))
        .collect();
    let p1_b: Vec<Q64Ext> = p_r01.iter().map(|&v| r2.mul(v.add(shifts[1]))).collect();
    let p2_a: Vec<Q64Ext> = p_r01
        .iter()
        .map(|&v| one_m_r2.mul(v.add(shifts[2])))
        .collect();
    let p2_b: Vec<Q64Ext> = p_r01.iter().map(|&v| r2.mul(v.add(shifts[2]))).collect();

    let o_m = o_sigs * FALCON_N;
    let mut p0_v = vec![Q64Ext::ZERO; o_m];
    let mut p1_v = vec![Q64Ext::ZERO; o_m];
    let mut p2_v = vec![Q64Ext::ZERO; o_m];
    let nt = num_threads().min(o_sigs).max(1);
    let ch = o_sigs.div_ceil(nt) * FALCON_N;
    par_scope(|scope| {
        let p0a = &p0_a;
        let p0b = &p0_b;
        let p1a = p1_a.as_slice();
        let p1b = p1_b.as_slice();
        let p2a = p2_a.as_slice();
        let p2b = p2_b.as_slice();
        for (tid, ((d0, d1), d2)) in p0_v
            .chunks_mut(ch)
            .zip(p1_v.chunks_mut(ch))
            .zip(p2_v.chunks_mut(ch))
            .enumerate()
        {
            let off = tid * ch;
            scope.spawn(move || {
                for loc in 0..d0.len() {
                    let i0 = off + loc;
                    let i1 = i0 + o_m;
                    let i2 = i0 + 2 * o_m;
                    let i3 = i0 + 3 * o_m;
                    let i4 = i0 + 4 * o_m;
                    let i5 = i0 + 5 * o_m;
                    let i6 = i0 + 6 * o_m;
                    let i7 = i0 + 7 * o_m;

                    let q0_lo = pack_quartet_p4(a0_i16[i0], a0_i16[i2], a0_i16[i4], a0_i16[i6]);
                    let q0_hi = pack_quartet_p4(a0_i16[i1], a0_i16[i3], a0_i16[i5], a0_i16[i7]);
                    d0[loc] = p0a[q0_lo].add(p0b[q0_hi]);

                    let q1_lo = pack_quartet_p8(a1_i16[i0], a1_i16[i2], a1_i16[i4], a1_i16[i6]);
                    let q1_hi = pack_quartet_p8(a1_i16[i1], a1_i16[i3], a1_i16[i5], a1_i16[i7]);
                    d1[loc] = p1a[q1_lo].add(p1b[q1_hi]);

                    let q2_lo = pack_quartet_p8(a2_i16[i0], a2_i16[i2], a2_i16[i4], a2_i16[i6]);
                    let q2_hi = pack_quartet_p8(a2_i16[i1], a2_i16[i3], a2_i16[i5], a2_i16[i7]);
                    d2[loc] = p2a[q2_lo].add(p2b[q2_hi]);
                }
            });
        }
    });
    [p0_v, p1_v, p2_v]
}

/// Run signature rounds `3..log_n` on eighth-size `[p0_v, p1_v, p2_v]`.
#[allow(clippy::too_many_arguments)]
fn run_quartic_sig_rounds(
    log_n: usize,
    r1_sig: &[Q64Ext],
    eq_r1_coef: &[Q64Ext; FALCON_N],
    g2_0: Q64Ext,
    f1: CombinedDeg4Q64,
    f2: CombinedDeg4Q64,
    depressed: Option<DepressedPair>,
    tables: &mut [Vec<Q64Ext>; 3],
    avx: Option<Avx512Q64Token>,
    state: &mut QuarticState,
    tr: &mut Transcript,
) {
    let mut cur_sigs = 1usize << (log_n - 3);
    for round in 3..log_n {
        let bit_idx = log_n - 1 - round;
        let zk = r1_sig[bit_idx];
        let hs = cur_sigs / 2;
        let eq_rem = build_eq_table_q64_lsb(&r1_sig[..bit_idx]);
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![[Q64ExtAcc::ZERO; 4]; nt];
        let gv = if let Some(dep) = depressed {
            par_scope(|scope| {
                let eq_s = eq_rem.as_slice();
                let p0_s = tables[0].as_slice();
                let p1_s = tables[1].as_slice();
                let p2_s = tables[2].as_slice();
                for (tid, slot) in parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(hs);
                    if s_start >= s_end {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut m_acc = [Q64ExtAcc::ZERO; 4];
                        for i in s_start..s_end {
                            let es = eq_s[i];
                            let b0 = i * FALCON_N;
                            let b1 = (i + hs) * FALCON_N;
                            let mut q0_acc = [Q64ExtAcc::ZERO; 4];
                            let mut q1_acc = [Q64ExtAcc::ZERO; 4];
                            let mut q2_acc = [Q64ExtAcc::ZERO; 4];
                            for j in 0..FALCON_N {
                                let ec = eq_r1_coef[j];
                                let u0 = p0_s[b0 + j];
                                let t0 = taylor_q8_depressed_0234(u0, p0_s[b1 + j].sub(u0));
                                let v0 = p1_s[b0 + j];
                                let t1 = dep.d1.taylor_0234(v0, p1_s[b1 + j].sub(v0));
                                let w0 = p2_s[b0 + j];
                                let t2 = dep.d2.taylor_0234(w0, p2_s[b1 + j].sub(w0));
                                for e in 0..4 {
                                    q0_acc[e].add_mul(ec, t0[e]);
                                    q1_acc[e].add_mul(ec, t1[e]);
                                    q2_acc[e].add_mul(ec, t2[e]);
                                }
                            }
                            for e in 0..4 {
                                let row = g2_0
                                    .mul(q0_acc[e].finalize())
                                    .add(dep.c4_1.mul(q1_acc[e].finalize()))
                                    .add(dep.c4_2.mul(q2_acc[e].finalize()));
                                m_acc[e].add_mul(es, row);
                            }
                        }
                        *slot = m_acc;
                    });
                }
            });
            let mut m_tot = [Q64ExtAcc::ZERO; 4];
            for p in parts {
                for e in 0..4 {
                    m_tot[e].add_assign(p[e].finalize());
                }
            }
            finish_deg5_gruen_taylor(
                std::array::from_fn(|e| m_tot[e].finalize()),
                zk,
                state.eq_prefix,
                state.claim_cur,
            )
        } else {
            par_scope(|scope| {
                let eq_s = eq_rem.as_slice();
                let p0_s = tables[0].as_slice();
                let p1_s = tables[1].as_slice();
                let p2_s = tables[2].as_slice();
                for (tid, slot) in parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(hs);
                    if s_start >= s_end {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut s_acc = [Q64ExtAcc::ZERO; 4];
                        for i in s_start..s_end {
                            let es = eq_s[i];
                            let b0 = i * FALCON_N;
                            let b1 = (i + hs) * FALCON_N;
                            let mut q0_acc = [Q64ExtAcc::ZERO; 4];
                            let mut f12_acc = [Q64ExtAcc::ZERO; 4];
                            for j in 0..FALCON_N {
                                let ec = eq_r1_coef[j];
                                let u0 = p0_s[b0 + j];
                                let u1 = p0_s[b1 + j];
                                let du = u1.sub(u0);
                                let us = [
                                    u0,
                                    u1.add(du),
                                    u1.add(du).add(du),
                                    u1.add(du).add(du).add(du),
                                ];
                                let v0 = p1_s[b0 + j];
                                let v1 = p1_s[b1 + j];
                                let dv = v1.sub(v0);
                                let vs = [
                                    v0,
                                    v1.add(dv),
                                    v1.add(dv).add(dv),
                                    v1.add(dv).add(dv).add(dv),
                                ];
                                let w0 = p2_s[b0 + j];
                                let w1 = p2_s[b1 + j];
                                let dw = w1.sub(w0);
                                let ws = [
                                    w0,
                                    w1.add(dw),
                                    w1.add(dw).add(dw),
                                    w1.add(dw).add(dw).add(dw),
                                ];
                                for e in 0..4 {
                                    q0_acc[e].add_mul(ec, eval_q8_q64(us[e]));
                                    f12_acc[e].add_mul(ec, f1.eval(vs[e]).add(f2.eval(ws[e])));
                                }
                            }
                            for e in 0..4 {
                                let row = g2_0.mul(q0_acc[e].finalize()).add(f12_acc[e].finalize());
                                s_acc[e].add_mul(es, row);
                            }
                        }
                        *slot = s_acc;
                    });
                }
            });
            let mut s_tot = [Q64ExtAcc::ZERO; 4];
            for p in parts {
                for e in 0..4 {
                    s_tot[e].add_assign(p[e].finalize());
                }
            }
            finish_deg5_gruen(
                std::array::from_fn(|e| s_tot[e].finalize()),
                zk,
                state.eq_prefix,
                state.claim_cur,
            )
        };
        let r = state.record_round(gv, zk, tr);
        let [t0, t1, t2] = tables;
        fold_multi_q64_in_place(&mut [t0, t1, t2], r, avx);
        cur_sigs = hs;
    }
}

/// Run the final 9 coefficient rounds (`512 -> 1`) on unshifted `(p0_v, p1_v, p2_v)`.
#[allow(clippy::too_many_arguments)]
fn run_quartic_coef_rounds(
    eq_r1_coef: &[Q64Ext; FALCON_N],
    g2_0: Q64Ext,
    f1: CombinedDeg4Q64,
    f2: CombinedDeg4Q64,
    tables: &mut [Vec<Q64Ext>; 3],
    avx: Option<Avx512Q64Token>,
    state: &mut QuarticState,
    tr: &mut Transcript,
) {
    let es_final = state.eq_prefix;
    let mut ec_cur: Vec<Q64Ext> = eq_r1_coef.to_vec();
    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut row_acc = [Q64ExtAcc::ZERO; 5];
        for j in 0..half {
            let j2 = j + half;
            let ec0 = ec_cur[j];
            let ec1 = ec_cur[j2];
            let dec = ec1.sub(ec0);
            let ec2 = ec1.add(dec);
            let ec3 = ec2.add(dec);
            let ec4 = ec3.add(dec);
            let ec5 = ec4.add(dec);
            let ecs = [ec0, ec2, ec3, ec4, ec5];

            let extrap = |arr: &[Q64Ext]| -> [Q64Ext; 5] {
                let x0 = arr[j];
                let x1 = arr[j2];
                let dx = x1.sub(x0);
                let x2 = x1.add(dx);
                let x3 = x2.add(dx);
                let x4 = x3.add(dx);
                let x5 = x4.add(dx);
                [x0, x2, x3, x4, x5]
            };
            let us = extrap(&tables[0]);
            let vs = extrap(&tables[1]);
            let ws = extrap(&tables[2]);

            for e in 0..5 {
                let comb = g2_0
                    .mul(eval_q8_q64(us[e]))
                    .add(f1.eval(vs[e]))
                    .add(f2.eval(ws[e]));
                row_acc[e].add_mul(ecs[e], comb);
            }
        }
        let g_vals: [Q64Ext; 5] = std::array::from_fn(|e| es_final.mul(row_acc[e].finalize()));
        absorb_u64s(
            tr,
            b"pf_s2",
            &[
                g_vals[0].c0,
                g_vals[0].c1,
                g_vals[1].c0,
                g_vals[1].c1,
                g_vals[2].c0,
                g_vals[2].c1,
                g_vals[3].c0,
                g_vals[3].c1,
                g_vals[4].c0,
                g_vals[4].c1,
            ],
        );
        let r = challenge_q64_ext(tr, b"pf_s2");
        state.rounds.push(SumcheckRoundDeg5Q64 {
            g0: g_vals[0],
            g2: g_vals[1],
            g3: g_vals[2],
            g4: g_vals[3],
            g5: g_vals[4],
        });
        state.ch_msb.push(r);

        for t in tables.iter_mut() {
            fold_q64_in_place(t, r, avx);
        }
        fold_q64_in_place(&mut ec_cur, r, avx);
        cur_len = half;
    }
}

/// Prove the degree-5 quartic digit-range sumcheck on `(a0, a1, a2)`, returning
/// `(proof, r_range_lsb)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_quartic_range_sumcheck(
    n_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    r1_lsb: &[Q64Ext],
    g2: &[Q64Ext; 5],
    init_claim: Q64Ext,
    tr: &mut Transcript,
) -> (QuarticRangeProof, Vec<Q64Ext>) {
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 3);
    let eq_r1_coef = build_eq_table_512(&r1_lsb[..9]);
    let r1_sig = &r1_lsb[9..];
    let f1 = CombinedDeg4Q64::new(g2[1], g2[2]);
    let f2 = CombinedDeg4Q64::new(g2[3], g2[4]);
    let depressed = match (f1.try_monic(), f2.try_monic()) {
        (Some((c4_1, m1)), Some((c4_2, m2))) => Some(DepressedPair {
            c4_1,
            d1: DepressedDeg4Q64::from_monic(m1),
            c4_2,
            d2: DepressedDeg4Q64::from_monic(m2),
        }),
        _ => None,
    };
    let s0_q8 = Q64Ext::from_base(5).neg();
    let avx = Avx512Q64Token::try_new();

    let mut state = QuarticState::new(log_n + 9, init_claim);
    let (q0_mass, q1_mass, q2_mass) = accumulate_quartic_quartets(
        n_sigs,
        a0_i16,
        a1_i16,
        a2_i16,
        &r1_sig[..log_n - 2],
        &eq_r1_coef,
    );
    let (r1, p_a0_16, p_lut) = run_quartic_r0_r1(
        &q0_mass,
        &q1_mass,
        &q2_mass,
        r1_sig[log_n - 1],
        r1_sig[log_n - 2],
        g2,
        f1,
        f2,
        &mut state,
        tr,
    );
    drop(q1_mass);
    drop(q2_mass);

    // Build Round-2 256 / 4,096 LUTs.
    let one_m_r1 = Q64Ext::ONE.sub(r1);
    let mut p0_r01 = [Q64Ext::ZERO; 256];
    let mut a0_r01_0 = [Q64Ext::ZERO; 256];
    let mut c2_0_r01 = [Q64Ext::ZERO; 256];
    for q in 0..256 {
        let k0 = (((q >> 6) & 3) << 2) | ((q >> 2) & 3);
        let k1 = (((q >> 4) & 3) << 2) | (q & 3);
        let pv = one_m_r1.mul(p_a0_16[k0]).add(r1.mul(p_a0_16[k1]));
        p0_r01[q] = pv;
        a0_r01_0[q] = g2[0].mul(eval_q8_q64(pv));
        let y0 = pv.add(s0_q8);
        c2_0_r01[q] = y0.mul(y0).scale_base(6).sub(Q64Ext::from_base(42));
    }
    let mut p_r01 = vec![Q64Ext::ZERO; 4096];
    let mut f1_r01_0 = vec![Q64Ext::ZERO; 4096];
    let mut f2_r01_0 = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        let pv = one_m_r1.mul(p_lut[k0]).add(r1.mul(p_lut[k1]));
        p_r01[q] = pv;
        f1_r01_0[q] = f1.eval(pv);
        f2_r01_0[q] = f2.eval(pv);
    }

    let o_sigs = n_sigs / 8;
    let eq_rem2 = build_eq_table_q64_lsb(&r1_sig[..log_n - 3]);
    let z2 = r1_sig[log_n - 3];
    let gv2 = if let Some(dep) = depressed {
        let m_raw = eval_quartic_r2_depressed(
            o_sigs,
            a0_i16,
            a1_i16,
            a2_i16,
            &eq_rem2,
            &eq_r1_coef,
            g2[0],
            s0_q8,
            dep,
            &p0_r01,
            &a0_r01_0,
            &c2_0_r01,
            &p_r01,
            &f1_r01_0,
            &f2_r01_0,
        );
        finish_deg5_gruen_taylor(m_raw, z2, state.eq_prefix, state.claim_cur)
    } else {
        let s_raw = eval_quartic_r2_general(
            o_sigs,
            a0_i16,
            a1_i16,
            a2_i16,
            &eq_rem2,
            &eq_r1_coef,
            g2[0],
            f1,
            f2,
            &p0_r01,
            &a0_r01_0,
            &p_r01,
            &f1_r01_0,
            &f2_r01_0,
        );
        finish_deg5_gruen(s_raw, z2, state.eq_prefix, state.claim_cur)
    };
    let r2 = state.record_round(gv2, z2, tr);

    let shifts = if let Some(dep) = depressed {
        [s0_q8, dep.d1.shift, dep.d2.shift]
    } else {
        [Q64Ext::ZERO; 3]
    };
    let mut tables =
        materialize_eighth_shifted(o_sigs, a0_i16, a1_i16, a2_i16, &p0_r01, &p_r01, r2, shifts);
    drop(p_r01);
    drop(f1_r01_0);
    drop(f2_r01_0);

    run_quartic_sig_rounds(
        log_n,
        r1_sig,
        &eq_r1_coef,
        g2[0],
        f1,
        f2,
        depressed,
        &mut tables,
        avx,
        &mut state,
        tr,
    );

    if depressed.is_some() {
        for j in 0..FALCON_N {
            tables[0][j] = tables[0][j].sub(shifts[0]);
            tables[1][j] = tables[1][j].sub(shifts[1]);
            tables[2][j] = tables[2][j].sub(shifts[2]);
        }
    }
    run_quartic_coef_rounds(&eq_r1_coef, g2[0], f1, f2, &mut tables, avx, &mut state, tr);

    let mut r2_lsb = state.ch_msb;
    r2_lsb.reverse();
    let proof = QuarticRangeProof {
        rounds: state.rounds,
        v_p0: tables[0][0],
        v_p1: tables[1][0],
        v_p2: tables[2][0],
    };
    (proof, r2_lsb)
}
