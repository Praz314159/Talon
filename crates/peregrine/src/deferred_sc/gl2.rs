//! MSB-first deferred-projection unified degree-3 sumcheck over Goldilocks `Gl2` (Prime 1).

use super::*;
use talon_math::field::goldilocks::{
    gl_add, gl_from_i64, DeferredSknStateGl2, Gl2, Gl2Acc, SumcheckRoundDeg3Gl2,
    UnifiedSumcheckProofGl2,
};
use talon_math::projections::structured::{SknProjection, StructuredKaneNelson};
use talon_math::transcript::Transcript;

use crate::FALCON_N;


#[inline(always)]
pub(crate) fn fold_gl2(v0: Gl2, v1: Gl2, r: Gl2) -> Gl2 {
    if v0 == v1 {
        v0
    } else {
        v0.add(r.mul(v1.sub(v0)))
    }
}

#[inline(always)]
pub(crate) fn fold_i64_gl2(v0: i64, v1: i64, r: Gl2) -> Gl2 {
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
pub(crate) fn fold4_i64_gl2(x: [i64; 4], b: [Gl2; 4]) -> Gl2 {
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
pub(crate) fn fold8_i64_gl2(x: [i64; 8], b: &[Gl2; 8]) -> Gl2 {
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
        let sig_chunk = half_sigs.div_ceil(nt0);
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
            let sig_chunk = half_sigs.div_ceil(nt1);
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
            let sig_chunk = half_sigs.div_ceil(nt2);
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
            let sig_chunk = half_sigs.div_ceil(nt);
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
