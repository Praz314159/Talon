//! Rounds 0 & 1 and quarter-size witness/`w_ring` materialization for the 7-block unified
//! FN-DSA-512 relation sumcheck ([`super::relation_sc`]).
//!
//! Keeps peak prover memory minimal and eliminates full-size `Q64Ext` witness allocations:
//! - **Round 0:** zero `w_ring` allocation (`t = 0` uses the exact Falcon identity
//!   `s1 + h * s2 - q * k == target_c`; `t = 2, 3` run 6 L1-resident IFMA-512 NTTs), dropping
//!   `targets` immediately upon completion.
//! - **Round 1:** evaluates all 7 blocks directly from compact `i16` + tiny L1 LUTs with
//!   on-the-fly L1-resident `w_ring` pairs (`compute_w_ring_pair_ifma512`).
//! - **Quarter-size materialization:** builds quarter-size `w_ring^(2)` via 4-way IFMA-512
//!   Shoup MAC (`compute_w_ring_quad_ifma512`), drops `h_ntt_ifma` BEFORE allocating the six
//!   quarter-size witness vectors, and populates them in 3 cache-friendly 10-stream passes.

use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, q_from_i64};
use talon_math::ring::ifma_ntt512::{
    IfmaNttPlan512, ifma512_from_small_i64, ifma512_to_centered_i64,
};

use super::range_poly::{M_CONST_SHIFT, NUM_WIT_BLOCKS, P_IDX_LUT, P_VALS, scale_q64_i64};
use crate::ntt_ring::{EqKernelIfma512, compute_w_ring_pair_ifma512, compute_w_ring_quad_ifma512};
use crate::{FALCON_N, FALCON_Q};

/// Borrowed view of the 7 compact `i16` witness blocks `[S1 | K | E | sigma | a0 | a1 | a2]`.
#[derive(Clone, Copy)]
pub(crate) struct WitBlocksI16<'a> {
    pub s1: &'a [i16],
    pub k: &'a [i16],
    pub e: &'a [i16],
    pub sig: &'a [i16],
    pub a0: &'a [i16],
    pub a1: &'a [i16],
    pub a2: &'a [i16],
}

impl<'a> WitBlocksI16<'a> {
    pub(crate) fn from_flat(w_i16: &'a [i16], m_sig: usize) -> Self {
        debug_assert_eq!(w_i16.len(), NUM_WIT_BLOCKS * m_sig);
        Self {
            s1: &w_i16[0..m_sig],
            k: &w_i16[m_sig..2 * m_sig],
            e: &w_i16[2 * m_sig..3 * m_sig],
            sig: &w_i16[3 * m_sig..4 * m_sig],
            a0: &w_i16[4 * m_sig..5 * m_sig],
            a1: &w_i16[5 * m_sig..6 * m_sig],
            a2: &w_i16[6 * m_sig..7 * m_sig],
        }
    }

    #[inline]
    fn as_array(&self) -> [&'a [i16]; NUM_WIT_BLOCKS] {
        [self.s1, self.k, self.e, self.sig, self.a0, self.a1, self.a2]
    }
}

/// Precomputed L1/L2 LUTs for Round 1 (after folding bit 0 with `r0`) and quarter-size
/// witness materialization (after folding bit 1 with `r1`).
pub(crate) struct Round1Luts {
    pub sig_lut: [Q64Ext; 4],
    pub sg_dp: [Q64Ext; 4],
    pub a0_lut: [Q64Ext; 64],
    pub a0_dp: [Q64Ext; 64],
    pub a16_lut: [Q64Ext; 256],
    pub a1_dp: [Q64Ext; 256],
    pub a2_dp: [Q64Ext; 256],
    pub sg_dc2: [Q64Ext; 9],
    pub a0_dc2: [Q64Ext; 225],
    pub a1_dc2: Vec<Q64Ext>,
    pub a2_dc2: Vec<Q64Ext>,
}

impl Round1Luts {
    pub(crate) fn new(r0: Q64Ext, deltas: &[Q64Ext; 4]) -> Self {
        let one_m_r0 = Q64Ext::ONE.sub(r0);

        let mut sig_lut = [Q64Ext::ZERO; 4];
        let mut sg_dp = [Q64Ext::ZERO; 4];
        for s0 in 0..2 {
            let v0 = if s0 == 0 { -1i64 } else { 1i64 };
            for s1b in 0..2 {
                let v1 = if s1b == 0 { -1i64 } else { 1i64 };
                let k = (s0 << 1) | s1b;
                let sv = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
                sig_lut[k] = sv;
                sg_dp[k] = deltas[3].mul(sv.mul(sv));
            }
        }

        let mut a0_lut = [Q64Ext::ZERO; 64];
        let mut a0_dp = [Q64Ext::ZERO; 64];
        for d0 in 0..8 {
            let v0 = (d0 as i64) - 4;
            for d1 in 0..8 {
                let v1 = (d1 as i64) - 4;
                let k = (d0 << 3) | d1;
                let av = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
                a0_lut[k] = av;
                a0_dp[k] = deltas[0].mul(av.mul(av.add(Q64Ext::ONE)));
            }
        }

        let mut a16_lut = [Q64Ext::ZERO; 256];
        let mut a1_dp = [Q64Ext::ZERO; 256];
        let mut a2_dp = [Q64Ext::ZERO; 256];
        for d0 in 0..16 {
            let v0 = (d0 as i64) - 8;
            for d1 in 0..16 {
                let v1 = (d1 as i64) - 8;
                let k = (d0 << 4) | d1;
                let av = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
                let pv = av.mul(av.add(Q64Ext::ONE));
                a16_lut[k] = av;
                a1_dp[k] = deltas[1].mul(pv);
                a2_dp[k] = deltas[2].mul(pv);
            }
        }

        let mut sg_dc2 = [Q64Ext::ZERO; 9];
        for iu in 0..3 {
            let du = (iu as i64 - 1) * 2;
            for iv in 0..3 {
                let dv = (iv as i64 - 1) * 2;
                let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
                sg_dc2[iu * 3 + iv] = deltas[3].mul(d.mul(d));
            }
        }

        let mut a0_dc2 = [Q64Ext::ZERO; 225];
        for iu in 0..15 {
            let du = (iu as i64) - 7;
            for iv in 0..15 {
                let dv = (iv as i64) - 7;
                let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
                a0_dc2[iu * 15 + iv] = deltas[0].mul(d.mul(d));
            }
        }

        let mut a1_dc2 = vec![Q64Ext::ZERO; 961];
        let mut a2_dc2 = vec![Q64Ext::ZERO; 961];
        for iu in 0..31 {
            let du = (iu as i64) - 15;
            for iv in 0..31 {
                let dv = (iv as i64) - 15;
                let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
                let d2 = d.mul(d);
                let idx = iu * 31 + iv;
                a1_dc2[idx] = deltas[1].mul(d2);
                a2_dc2[idx] = deltas[2].mul(d2);
            }
        }

        Self {
            sig_lut,
            sg_dp,
            a0_lut,
            a0_dp,
            a16_lut,
            a1_dp,
            a2_dp,
            sg_dc2,
            a0_dc2,
            a1_dc2,
            a2_dc2,
        }
    }
}

/// Quarter-size folded witness tables and `w_ring^(2)` consumed by Rounds `2..log_n + 9`.
pub(crate) struct QuarterRelationState {
    pub s1: Vec<Q64Ext>,
    pub kv: Vec<Q64Ext>,
    pub ev_compact: Vec<Q64Ext>,
    pub sigv: Vec<Q64Ext>,
    pub a0v: Vec<Q64Ext>,
    pub a1v: Vec<Q64Ext>,
    pub a2v: Vec<Q64Ext>,
    pub w_ring: Vec<Q64Ext>,
}

/// Evaluate Round 0 of the 7-block unified relation sumcheck (zero `w_ring` table, exact `target_c`
/// identity at `t = 0`, L1 IFMA-512 NTTs at `t = 2, 3`), consuming and dropping `targets`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_relation_round0(
    n_sigs: usize,
    wit: WitBlocksI16<'_>,
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: &[[u64; FALCON_N]],
    targets: Vec<[i16; FALCON_N]>,
    eq_r2_sig: &[Q64Ext],
    eq_rsig_g: &[Q64Ext],
    eq_r2_coef: &[Q64Ext; FALCON_N],
    eq_rcoef: &[Q64Ext; FALCON_N],
    deltas: &[Q64Ext; 4],
    gamma_bud: Q64Ext,
    dense_bin1: Option<&[Vec<Q64Ext>; NUM_WIT_BLOCKS]>,
) -> (Q64Ext, Q64Ext, Q64Ext) {
    let d0_p: [Q64Ext; 4] = std::array::from_fn(|k| deltas[0].scale_base(P_VALS[k] as u64));
    let d1_p: [Q64Ext; 8] = std::array::from_fn(|k| deltas[1].scale_base(P_VALS[k] as u64));
    let d2_p: [Q64Ext; 8] = std::array::from_fn(|k| deltas[2].scale_base(P_VALS[k] as u64));
    let d0_c2: [Q64Ext; 8] = std::array::from_fn(|d| deltas[0].scale_base((d * d) as u64));
    let d1_c2: [Q64Ext; 16] = std::array::from_fn(|d| deltas[1].scale_base((d * d) as u64));
    let d2_c2: [Q64Ext; 16] = std::array::from_fn(|d| deltas[2].scale_base((d * d) as u64));
    let d3_c2: [Q64Ext; 2] = [Q64Ext::ZERO, deltas[3].scale_base(4)];
    let sum_ec2_d3 = deltas[3];

    let half_sigs = n_sigs / 2;
    let nt = num_threads().min(half_sigs).max(1);
    let ch = half_sigs.div_ceil(nt);
    let mut partials = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
    let tgt_s = targets.as_slice();

    par_scope(|scope| {
        let d0p = &d0_p;
        let d1p = &d1_p;
        let d2p = &d2_p;
        let d0c = &d0_c2;
        let d1c = &d1_c2;
        let d2c = &d2_c2;
        let d3c = &d3_c2;

        for (tid, slot) in partials.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(half_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut g0_acc = Q64ExtAcc::ZERO;
                let mut g2_acc = Q64ExtAcc::ZERO;
                let mut g3_acc = Q64ExtAcc::ZERO;
                let mut p2_hat = [0u64; FALCON_N];
                let mut p3_hat = [0u64; FALCON_N];
                let mut prod = [0u64; FALCON_N];

                let conv_dot = |h_hat: &[u64; FALCON_N],
                                p_hat: &[u64; FALCON_N],
                                prod: &mut [u64; FALCON_N]|
                 -> Q64Ext {
                    ntt_ifma.pointwise_mul_general(h_hat, p_hat, prod);
                    ntt_ifma.inverse_unscaled(prod);
                    let mut acc = Q64ExtAcc::ZERO;
                    for j in 0..FALCON_N {
                        acc.add_scaled_i64(eq_rcoef[j], ifma512_to_centered_i64(prod[j]));
                    }
                    acc.finalize()
                };

                for i in s_start..s_end {
                    let i2 = i + half_sigs;
                    let er0 = eq_r2_sig[i];
                    let er1 = eq_r2_sig[i2];
                    let der = er1.sub(er0);
                    let er2 = er1.add(der);
                    let er3 = er2.add(der);

                    let es0 = eq_rsig_g[i];
                    let es1 = eq_rsig_g[i2];
                    let des = es1.sub(es0);
                    let es2 = es1.add(des);
                    let es3 = es2.add(des);

                    let b0 = i * FALCON_N;
                    let b1 = i2 * FALCON_N;

                    let mut n0_i: i64 = 0;
                    let mut n2_i: i64 = 0;
                    let mut n3_i: i64 = 0;
                    let mut bud0_i: i64 = 0;
                    let mut bud1_i: i64 = 0;

                    let mut rg_p0 = Q64ExtAcc::ZERO;
                    let mut rg_p1 = Q64ExtAcc::ZERO;
                    let mut rg_c2 = Q64ExtAcc::ZERO;

                    let mut rl0 = Q64ExtAcc::ZERO;
                    let mut rl1 = Q64ExtAcc::ZERO;
                    let mut c0_dot = Q64ExtAcc::ZERO;
                    let tgt_i = &tgt_s[i];

                    for j in 0..FALCON_N {
                        let s1_0 = wit.s1[b0 + j] as i64;
                        let s1_1 = wit.s1[b1 + j] as i64;
                        let ds1 = s1_1 - s1_0;
                        let s1_2 = s1_1 + ds1;
                        let s1_3 = s1_2 + ds1;

                        let k0 = wit.k[b0 + j] as i64;
                        let k1 = wit.k[b1 + j] as i64;

                        let sg0 = wit.sig[b0 + j] as i64;
                        let sg1 = wit.sig[b1 + j] as i64;
                        let dsg = sg1 - sg0;
                        let sg2 = sg1 + dsg;
                        let sg3 = sg2 + dsg;

                        let x0 = wit.a0[b0 + j] as i64;
                        let x1 = wit.a0[b1 + j] as i64;
                        let dx = x1 - x0;

                        let y0 = wit.a1[b0 + j] as i64;
                        let y1 = wit.a1[b1 + j] as i64;
                        let dy = y1 - y0;

                        let z0 = wit.a2[b0 + j] as i64;
                        let z1 = wit.a2[b1 + j] as i64;
                        let dz = z1 - z0;

                        let m0 = x0 + 8 * y0 + 128 * z0 + (M_CONST_SHIFT as i64);
                        let m1 = x1 + 8 * y1 + 128 * z1 + (M_CONST_SHIFT as i64);
                        let dm = m1 - m0;
                        let m2 = m1 + dm;
                        let m3 = m2 + dm;

                        n0_i += s1_0 * s1_0 + m0 * m0;
                        n2_i += s1_2 * s1_2 + m2 * m2;
                        n3_i += s1_3 * s1_3 + m3 * m3;

                        bud0_i += z0;
                        bud1_i += z1;

                        let ec2 = eq_r2_coef[j];
                        let comb_p0 = d0p[P_IDX_LUT[(x0 + 8) as usize]]
                            .add(d1p[P_IDX_LUT[(y0 + 8) as usize]])
                            .add(d2p[P_IDX_LUT[(z0 + 8) as usize]]);
                        let comb_p1 = d0p[P_IDX_LUT[(x1 + 8) as usize]]
                            .add(d1p[P_IDX_LUT[(y1 + 8) as usize]])
                            .add(d2p[P_IDX_LUT[(z1 + 8) as usize]]);
                        let comb_c2 = d0c[dx.unsigned_abs() as usize]
                            .add(d1c[dy.unsigned_abs() as usize])
                            .add(d2c[dz.unsigned_abs() as usize])
                            .add(d3c[(sg0 != sg1) as usize]);
                        rg_p0.add_mul(ec2, comb_p0);
                        rg_p1.add_mul(ec2, comb_p1);
                        rg_c2.add_mul(ec2, comb_c2);

                        let ecr = eq_rcoef[j];
                        rl0.add_scaled_i64(ecr, s1_0 - FALCON_Q * k0);
                        rl1.add_scaled_i64(ecr, s1_1 - FALCON_Q * k1);
                        c0_dot.add_scaled_i64(ecr, tgt_i[j] as i64);

                        p2_hat[j] = ifma512_from_small_i64(sg2 * m2);
                        p3_hat[j] = ifma512_from_small_i64(sg3 * m3);
                    }

                    let dbud = bud1_i - bud0_i;
                    let mut bud2_i = bud1_i + dbud;
                    let mut bud3_i = bud2_i + dbud;
                    for j in 0..4 {
                        let e0 = wit.e[b0 + j] as i64;
                        let e1 = wit.e[b1 + j] as i64;
                        let de = e1 - e0;
                        let e2 = e1 + de;
                        let e3 = e2 + de;
                        n0_i += e0 * e0;
                        n2_i += e2 * e2;
                        n3_i += e3 * e3;
                    }
                    for j in 4..8 {
                        let e0 = wit.e[b0 + j] as i64;
                        let e1 = wit.e[b1 + j] as i64;
                        let de = e1 - e0;
                        let e2 = e1 + de;
                        let e3 = e2 + de;
                        bud0_i += e0 * e0;
                        bud2_i += e2 * e2;
                        bud3_i += e3 * e3;
                    }

                    let rp0 = rg_p0.finalize().add(sum_ec2_d3);
                    let rp1 = rg_p1.finalize().add(sum_ec2_d3);
                    let rc2 = rg_c2.finalize();
                    let two_c2 = rc2.add(rc2);
                    let rg0 = rp0;
                    let rg2 = rp1.add(rp1).sub(rp0).add(two_c2);
                    let rg3 = rp1
                        .scale_base(3)
                        .sub(rp0.add(rp0))
                        .add(two_c2.scale_base(3));

                    let comb0 = Q64Ext::from_base(q_from_i64(n0_i))
                        .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud0_i))))
                        .add(rg0);
                    let comb2 = Q64Ext::from_base(q_from_i64(n2_i))
                        .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud2_i))))
                        .add(rg2);
                    let comb3 = Q64Ext::from_base(q_from_i64(n3_i))
                        .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud3_i))))
                        .add(rg3);
                    g0_acc.add_mul(er0, comb0);
                    g2_acc.add_mul(er2, comb2);
                    g3_acc.add_mul(er3, comb3);

                    // Exact `t=0` ring identity: `es0 * rl0 + rb0 == es0 * <eq_rcoef, c_i>` (0 NTTs).
                    g0_acc.add_mul(es0, c0_dot.finalize());

                    let rl0_v = rl0.finalize();
                    let rl1_v = rl1.finalize();
                    let drl = rl1_v.sub(rl0_v);
                    let rl2_v = rl1_v.add(drl);
                    let rl3_v = rl2_v.add(drl);
                    g2_acc.add_mul(es2, rl2_v);
                    g3_acc.add_mul(es3, rl3_v);

                    ntt_ifma.forward(&mut p2_hat);
                    ntt_ifma.forward(&mut p3_hat);
                    let d_i_p2 = conv_dot(&h_ntt_ifma[i], &p2_hat, &mut prod);
                    let d_i2_p2 = conv_dot(&h_ntt_ifma[i2], &p2_hat, &mut prod);
                    let d_i_p3 = conv_dot(&h_ntt_ifma[i], &p3_hat, &mut prod);
                    let d_i2_p3 = conv_dot(&h_ntt_ifma[i2], &p3_hat, &mut prod);
                    let two_es1 = es1.add(es1);
                    let rb2 = two_es1.mul(d_i2_p2).sub(es0.mul(d_i_p2));
                    let rb3 = es1.scale_base(3).mul(d_i2_p3).sub(es0.add(es0).mul(d_i_p3));
                    g2_acc.add_assign(rb2);
                    g3_acc.add_assign(rb3);

                    if let Some(d_arr) = dense_bin1 {
                        let blks = wit.as_array();
                        for q in 0..NUM_WIT_BLOCKS {
                            let pq = &d_arr[q];
                            let wq = blks[q];
                            for j in 0..FALCON_N {
                                let w0 = wq[b0 + j] as i64;
                                let w1 = wq[b1 + j] as i64;
                                let dw = w1 - w0;
                                let w2 = w1 + dw;
                                let w3 = w2 + dw;
                                let p0 = pq[b0 + j];
                                let p1 = pq[b1 + j];
                                let dp = p1.sub(p0);
                                let p2 = p1.add(dp);
                                let p3 = p2.add(dp);
                                g0_acc.add_scaled_i64(p0, w0);
                                g2_acc.add_scaled_i64(p2, w2);
                                g3_acc.add_scaled_i64(p3, w3);
                            }
                        }
                    }
                }
                *slot = (g0_acc, g2_acc, g3_acc);
            });
        }
    });
    drop(targets);

    let mut g0_t = Q64ExtAcc::ZERO;
    let mut g2_t = Q64ExtAcc::ZERO;
    let mut g3_t = Q64ExtAcc::ZERO;
    for (a0, a2, a3) in partials {
        g0_t.add_assign(a0.finalize());
        g2_t.add_assign(a2.finalize());
        g3_t.add_assign(a3.finalize());
    }
    (g0_t.finalize(), g2_t.finalize(), g3_t.finalize())
}

/// Evaluate Round 1 directly from compact `i16` witnesses + L1 LUTs + on-the-fly L1 `wr0/wr1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_relation_round1(
    n_sigs: usize,
    wit: WitBlocksI16<'_>,
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: &[[u64; FALCON_N]],
    r0: Q64Ext,
    alpha_rsig: &[Q64Ext],
    gamma_ring: Q64Ext,
    eq_r2_sig: &[Q64Ext],
    eq_rsig_g: &[Q64Ext],
    eq_r2_coef: &[Q64Ext; FALCON_N],
    eq_rcoef: &[Q64Ext; FALCON_N],
    gamma_bud: Q64Ext,
    luts: &Round1Luts,
    dense_bin1: Option<&[Vec<Q64Ext>; NUM_WIT_BLOCKS]>,
) -> (Q64Ext, Q64Ext, Q64Ext) {
    let log_n = n_sigs.trailing_zeros() as usize;
    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let rho0 = alpha_rsig[log_n - 1];
    let c0_r0 = one_m_r0.mul(Q64Ext::ONE.sub(rho0));
    let c1_r0 = r0.mul(rho0);
    let k0_r1 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0);
    let k1_r1 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0);
    let mut e_rest1 = build_eq_table_q64_lsb(&alpha_rsig[..log_n - 1]);
    for v in &mut e_rest1 {
        *v = v.mul(gamma_ring);
    }

    let c_aa = one_m_r0.square();
    let c_ab_half = r0.mul(one_m_r0);
    let c_ab = c_ab_half.add(c_ab_half);
    let c_bb = r0.square();

    let q_sigs = n_sigs / 4;
    let nt = num_threads().min(q_sigs).max(1);
    let ch = q_sigs.div_ceil(nt);
    let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];

    par_scope(|scope| {
        let er1_s = e_rest1.as_slice();
        let k0_ref = &k0_r1;
        let k1_ref = &k1_r1;
        let sg_dp_r = &luts.sg_dp;
        let a0_dp_r = &luts.a0_dp;
        let a1_dp_r = &luts.a1_dp;
        let a2_dp_r = &luts.a2_dp;
        let sg_c2_r = &luts.sg_dc2;
        let a0_c2_r = &luts.a0_dc2;
        let a1_c2_r = luts.a1_dc2.as_slice();
        let a2_c2_r = luts.a2_dc2.as_slice();
        let sg_l = &luts.sig_lut;
        let a0_l = &luts.a0_lut;
        let a16_l = &luts.a16_lut;

        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(q_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut g0_acc = Q64ExtAcc::ZERO;
                let mut g2_acc = Q64ExtAcc::ZERO;
                let mut g3_acc = Q64ExtAcc::ZERO;
                let mut wr0_buf = [Q64Ext::ZERO; FALCON_N];
                let mut wr1_buf = [Q64Ext::ZERO; FALCON_N];

                for i in s_start..s_end {
                    let i2 = i + q_sigs;
                    let er0 = eq_r2_sig[i];
                    let er1 = eq_r2_sig[i2];
                    let der = er1.sub(er0);
                    let er2 = er1.add(der);
                    let er3 = er2.add(der);

                    let es0 = eq_rsig_g[i];
                    let es1 = eq_rsig_g[i2];
                    let des = es1.sub(es0);
                    let es2 = es1.add(des);
                    let es3 = es2.add(des);

                    let b00 = i * FALCON_N;
                    let b01 = i2 * FALCON_N;
                    let b10 = (i + 2 * q_sigs) * FALCON_N;
                    let b11 = (i + 3 * q_sigs) * FALCON_N;

                    compute_w_ring_pair_ifma512(
                        ntt_ifma,
                        &h_ntt_ifma[i],
                        &h_ntt_ifma[i + 2 * q_sigs],
                        k0_ref,
                        k1_ref,
                        er1_s[i],
                        &mut wr0_buf,
                    );
                    compute_w_ring_pair_ifma512(
                        ntt_ifma,
                        &h_ntt_ifma[i2],
                        &h_ntt_ifma[i + 3 * q_sigs],
                        k0_ref,
                        k1_ref,
                        er1_s[i2],
                        &mut wr1_buf,
                    );

                    let mut naa = [0i64; 3];
                    let mut nab = [0i64; 3];
                    let mut nbb = [0i64; 3];
                    let mut ba0: i64 = 0;
                    let mut ba1: i64 = 0;
                    let mut bb0: i64 = 0;
                    let mut bb1: i64 = 0;

                    let mut rg_p0 = Q64ExtAcc::ZERO;
                    let mut rg_p1 = Q64ExtAcc::ZERO;
                    let mut rg_c2 = Q64ExtAcc::ZERO;

                    let mut rl_a0 = Q64ExtAcc::ZERO;
                    let mut rl_b0 = Q64ExtAcc::ZERO;
                    let mut rl_a1 = Q64ExtAcc::ZERO;
                    let mut rl_b1 = Q64ExtAcc::ZERO;

                    let mut rb_aa = [Q64ExtAcc::ZERO; 3];
                    let mut rb_ab = [Q64ExtAcc::ZERO; 3];
                    let mut rb_bb = [Q64ExtAcc::ZERO; 3];

                    for j in 0..FALCON_N {
                        let s00 = wit.s1[b00 + j] as i64;
                        let s01 = wit.s1[b01 + j] as i64;
                        let s10 = wit.s1[b10 + j] as i64;
                        let s11 = wit.s1[b11 + j] as i64;
                        let dsa = s01 - s00;
                        let sa2 = s01 + dsa;
                        let sa3 = sa2 + dsa;
                        let dsb = s11 - s10;
                        let sb2 = s11 + dsb;
                        let sb3 = sb2 + dsb;

                        let k00 = wit.k[b00 + j] as i64;
                        let k01 = wit.k[b01 + j] as i64;
                        let k10 = wit.k[b10 + j] as i64;
                        let k11 = wit.k[b11 + j] as i64;

                        let sg00 = wit.sig[b00 + j] as i64;
                        let sg01 = wit.sig[b01 + j] as i64;
                        let sg10 = wit.sig[b10 + j] as i64;
                        let sg11 = wit.sig[b11 + j] as i64;
                        let dsga = sg01 - sg00;
                        let sga2 = sg01 + dsga;
                        let sga3 = sga2 + dsga;
                        let dsgb = sg11 - sg10;
                        let sgb2 = sg11 + dsgb;
                        let sgb3 = sgb2 + dsgb;

                        let x00 = wit.a0[b00 + j] as i64;
                        let x01 = wit.a0[b01 + j] as i64;
                        let x10 = wit.a0[b10 + j] as i64;
                        let x11 = wit.a0[b11 + j] as i64;

                        let y00 = wit.a1[b00 + j] as i64;
                        let y01 = wit.a1[b01 + j] as i64;
                        let y10 = wit.a1[b10 + j] as i64;
                        let y11 = wit.a1[b11 + j] as i64;

                        let z00 = wit.a2[b00 + j] as i64;
                        let z01 = wit.a2[b01 + j] as i64;
                        let z10 = wit.a2[b10 + j] as i64;
                        let z11 = wit.a2[b11 + j] as i64;

                        let ma0 = x00 + 8 * y00 + 128 * z00 + (M_CONST_SHIFT as i64);
                        let ma1 = x01 + 8 * y01 + 128 * z01 + (M_CONST_SHIFT as i64);
                        let dma = ma1 - ma0;
                        let ma2 = ma1 + dma;
                        let ma3 = ma2 + dma;

                        let mb0 = x10 + 8 * y10 + 128 * z10 + (M_CONST_SHIFT as i64);
                        let mb1 = x11 + 8 * y11 + 128 * z11 + (M_CONST_SHIFT as i64);
                        let dmb = mb1 - mb0;
                        let mb2 = mb1 + dmb;
                        let mb3 = mb2 + dmb;

                        naa[0] += s00 * s00 + ma0 * ma0;
                        nab[0] += s00 * s10 + ma0 * mb0;
                        nbb[0] += s10 * s10 + mb0 * mb0;
                        naa[1] += sa2 * sa2 + ma2 * ma2;
                        nab[1] += sa2 * sb2 + ma2 * mb2;
                        nbb[1] += sb2 * sb2 + mb2 * mb2;
                        naa[2] += sa3 * sa3 + ma3 * ma3;
                        nab[2] += sa3 * sb3 + ma3 * mb3;
                        nbb[2] += sb3 * sb3 + mb3 * mb3;

                        ba0 += z00;
                        ba1 += z01;
                        bb0 += z10;
                        bb1 += z11;

                        let ks0 = (((sg00 > 0) as usize) << 1) | ((sg10 > 0) as usize);
                        let ks1 = (((sg01 > 0) as usize) << 1) | ((sg11 > 0) as usize);
                        let kx0 = (((x00 + 4) as usize) << 3) | ((x10 + 4) as usize);
                        let kx1 = (((x01 + 4) as usize) << 3) | ((x11 + 4) as usize);
                        let ky0 = (((y00 + 8) as usize) << 4) | ((y10 + 8) as usize);
                        let ky1 = (((y01 + 8) as usize) << 4) | ((y11 + 8) as usize);
                        let kz0 = (((z00 + 8) as usize) << 4) | ((z10 + 8) as usize);
                        let kz1 = (((z01 + 8) as usize) << 4) | ((z11 + 8) as usize);

                        let ec2 = eq_r2_coef[j];
                        let comb_p0 = a0_dp_r[kx0]
                            .add(a1_dp_r[ky0])
                            .add(a2_dp_r[kz0])
                            .add(sg_dp_r[ks0]);
                        let comb_p1 = a0_dp_r[kx1]
                            .add(a1_dp_r[ky1])
                            .add(a2_dp_r[kz1])
                            .add(sg_dp_r[ks1]);
                        let comb_c2 = a0_c2_r[((x01 - x00 + 7) * 15 + (x11 - x10 + 7)) as usize]
                            .add(a1_c2_r[((y01 - y00 + 15) * 31 + (y11 - y10 + 15)) as usize])
                            .add(a2_c2_r[((z01 - z00 + 15) * 31 + (z11 - z10 + 15)) as usize])
                            .add(
                                sg_c2_r[((((sg01 - sg00) >> 1) + 1) * 3
                                    + (((sg11 - sg10) >> 1) + 1))
                                    as usize],
                            );
                        rg_p0.add_mul(ec2, comb_p0);
                        rg_p1.add_mul(ec2, comb_p1);
                        rg_c2.add_mul(ec2, comb_c2);

                        let ecr = eq_rcoef[j];
                        rl_a0.add_scaled_i64(ecr, s00 - FALCON_Q * k00);
                        rl_b0.add_scaled_i64(ecr, s10 - FALCON_Q * k10);
                        rl_a1.add_scaled_i64(ecr, s01 - FALCON_Q * k01);
                        rl_b1.add_scaled_i64(ecr, s11 - FALCON_Q * k11);

                        let wr0 = wr0_buf[j];
                        let wr1 = wr1_buf[j];
                        let dwr = wr1.sub(wr0);
                        let wr2 = wr1.add(dwr);
                        let wr3 = wr2.add(dwr);

                        rb_aa[0].add_scaled_i64(wr0, sg00 * ma0);
                        rb_ab[0].add_scaled_i64(wr0, sg00 * mb0 + sg10 * ma0);
                        rb_bb[0].add_scaled_i64(wr0, sg10 * mb0);

                        rb_aa[1].add_scaled_i64(wr2, sga2 * ma2);
                        rb_ab[1].add_scaled_i64(wr2, sga2 * mb2 + sgb2 * ma2);
                        rb_bb[1].add_scaled_i64(wr2, sgb2 * mb2);

                        rb_aa[2].add_scaled_i64(wr3, sga3 * ma3);
                        rb_ab[2].add_scaled_i64(wr3, sga3 * mb3 + sgb3 * ma3);
                        rb_bb[2].add_scaled_i64(wr3, sgb3 * mb3);
                    }

                    for j in 0..4 {
                        let e00 = wit.e[b00 + j] as i64;
                        let e01 = wit.e[b01 + j] as i64;
                        let e10 = wit.e[b10 + j] as i64;
                        let e11 = wit.e[b11 + j] as i64;
                        let dea = e01 - e00;
                        let ea2 = e01 + dea;
                        let ea3 = ea2 + dea;
                        let deb = e11 - e10;
                        let eb2 = e11 + deb;
                        let eb3 = eb2 + deb;
                        naa[0] += e00 * e00;
                        nab[0] += e00 * e10;
                        nbb[0] += e10 * e10;
                        naa[1] += ea2 * ea2;
                        nab[1] += ea2 * eb2;
                        nbb[1] += eb2 * eb2;
                        naa[2] += ea3 * ea3;
                        nab[2] += ea3 * eb3;
                        nbb[2] += eb3 * eb3;
                    }
                    let mut eaa = [0i64; 3];
                    let mut eab = [0i64; 3];
                    let mut ebb = [0i64; 3];
                    for j in 4..8 {
                        let e00 = wit.e[b00 + j] as i64;
                        let e01 = wit.e[b01 + j] as i64;
                        let e10 = wit.e[b10 + j] as i64;
                        let e11 = wit.e[b11 + j] as i64;
                        let dea = e01 - e00;
                        let ea2 = e01 + dea;
                        let ea3 = ea2 + dea;
                        let deb = e11 - e10;
                        let eb2 = e11 + deb;
                        let eb3 = eb2 + deb;
                        eaa[0] += e00 * e00;
                        eab[0] += e00 * e10;
                        ebb[0] += e10 * e10;
                        eaa[1] += ea2 * ea2;
                        eab[1] += ea2 * eb2;
                        ebb[1] += eb2 * eb2;
                        eaa[2] += ea3 * ea3;
                        eab[2] += ea3 * eb3;
                        ebb[2] += eb3 * eb3;
                    }

                    let dba = ba1 - ba0;
                    let ba_t = [ba0, ba1 + dba, ba1 + 2 * dba];
                    let dbb = bb1 - bb0;
                    let bb_t = [bb0, bb1 + dbb, bb1 + 2 * dbb];

                    let rp0 = rg_p0.finalize();
                    let rp1 = rg_p1.finalize();
                    let rc2 = rg_c2.finalize();
                    let two_c2 = rc2.add(rc2);
                    let rg_t = [
                        rp0,
                        rp1.add(rp1).sub(rp0).add(two_c2),
                        rp1.scale_base(3)
                            .sub(rp0.add(rp0))
                            .add(two_c2.scale_base(3)),
                    ];
                    let er_t = [er0, er2, er3];
                    let mut n_bud_rg = [Q64Ext::ZERO; 3];
                    for t in 0..3 {
                        let nv = scale_q64_i64(c_aa, naa[t])
                            .add(scale_q64_i64(c_ab, nab[t]))
                            .add(scale_q64_i64(c_bb, nbb[t]));
                        let bv = scale_q64_i64(one_m_r0, ba_t[t])
                            .add(scale_q64_i64(r0, bb_t[t]))
                            .add(scale_q64_i64(c_aa, eaa[t]))
                            .add(scale_q64_i64(c_ab, eab[t]))
                            .add(scale_q64_i64(c_bb, ebb[t]));
                        n_bud_rg[t] = nv.add(gamma_bud.mul(bv)).add(rg_t[t]);
                    }
                    g0_acc.add_mul(er_t[0], n_bud_rg[0]);
                    g2_acc.add_mul(er_t[1], n_bud_rg[1]);
                    g3_acc.add_mul(er_t[2], n_bud_rg[2]);

                    let rl0_v = one_m_r0.mul(rl_a0.finalize()).add(r0.mul(rl_b0.finalize()));
                    let rl1_v = one_m_r0.mul(rl_a1.finalize()).add(r0.mul(rl_b1.finalize()));
                    let drl = rl1_v.sub(rl0_v);
                    let rl2_v = rl1_v.add(drl);
                    let rl3_v = rl2_v.add(drl);
                    g0_acc.add_mul(es0, rl0_v);
                    g2_acc.add_mul(es2, rl2_v);
                    g3_acc.add_mul(es3, rl3_v);

                    g0_acc.add_assign(
                        c_aa.mul(rb_aa[0].finalize())
                            .add(c_ab_half.mul(rb_ab[0].finalize()))
                            .add(c_bb.mul(rb_bb[0].finalize())),
                    );
                    g2_acc.add_assign(
                        c_aa.mul(rb_aa[1].finalize())
                            .add(c_ab_half.mul(rb_ab[1].finalize()))
                            .add(c_bb.mul(rb_bb[1].finalize())),
                    );
                    g3_acc.add_assign(
                        c_aa.mul(rb_aa[2].finalize())
                            .add(c_ab_half.mul(rb_ab[2].finalize()))
                            .add(c_bb.mul(rb_bb[2].finalize())),
                    );

                    if let Some(d_arr) = dense_bin1 {
                        for j in 0..FALCON_N {
                            let idx0 = b00 + j;
                            let idx1 = b01 + j;
                            let ks0 = (((wit.sig[b00 + j] > 0) as usize) << 1)
                                | ((wit.sig[b10 + j] > 0) as usize);
                            let ks1 = (((wit.sig[b01 + j] > 0) as usize) << 1)
                                | ((wit.sig[b11 + j] > 0) as usize);
                            let kx0 = (((wit.a0[b00 + j] + 4) as usize) << 3)
                                | ((wit.a0[b10 + j] + 4) as usize);
                            let kx1 = (((wit.a0[b01 + j] + 4) as usize) << 3)
                                | ((wit.a0[b11 + j] + 4) as usize);
                            let ky0 = (((wit.a1[b00 + j] + 8) as usize) << 4)
                                | ((wit.a1[b10 + j] + 8) as usize);
                            let ky1 = (((wit.a1[b01 + j] + 8) as usize) << 4)
                                | ((wit.a1[b11 + j] + 8) as usize);
                            let kz0 = (((wit.a2[b00 + j] + 8) as usize) << 4)
                                | ((wit.a2[b10 + j] + 8) as usize);
                            let kz1 = (((wit.a2[b01 + j] + 8) as usize) << 4)
                                | ((wit.a2[b11 + j] + 8) as usize);
                            let fold0 = |arr: &[i16]| -> Q64Ext {
                                scale_q64_i64(one_m_r0, arr[b00 + j] as i64)
                                    .add(scale_q64_i64(r0, arr[b10 + j] as i64))
                            };
                            let fold1 = |arr: &[i16]| -> Q64Ext {
                                scale_q64_i64(one_m_r0, arr[b01 + j] as i64)
                                    .add(scale_q64_i64(r0, arr[b11 + j] as i64))
                            };
                            let ws0 = [
                                fold0(wit.s1),
                                fold0(wit.k),
                                if j < 8 { fold0(wit.e) } else { Q64Ext::ZERO },
                                sg_l[ks0],
                                a0_l[kx0],
                                a16_l[ky0],
                                a16_l[kz0],
                            ];
                            let ws1 = [
                                fold1(wit.s1),
                                fold1(wit.k),
                                if j < 8 { fold1(wit.e) } else { Q64Ext::ZERO },
                                sg_l[ks1],
                                a0_l[kx1],
                                a16_l[ky1],
                                a16_l[kz1],
                            ];
                            for q in 0..NUM_WIT_BLOCKS {
                                let w0 = ws0[q];
                                let w1 = ws1[q];
                                let dw = w1.sub(w0);
                                let w2 = w1.add(dw);
                                let w3 = w2.add(dw);
                                let p0 = d_arr[q][idx0];
                                let p1 = d_arr[q][idx1];
                                let dp = p1.sub(p0);
                                let p2 = p1.add(dp);
                                let p3 = p2.add(dp);
                                g0_acc.add_mul(p0, w0);
                                g2_acc.add_mul(p2, w2);
                                g3_acc.add_mul(p3, w3);
                            }
                        }
                    }
                }
                *slot = (g0_acc, g2_acc, g3_acc);
            });
        }
    });

    let mut g0_t = Q64ExtAcc::ZERO;
    let mut g2_t = Q64ExtAcc::ZERO;
    let mut g3_t = Q64ExtAcc::ZERO;
    for (a0, a2, a3) in parts {
        g0_t.add_assign(a0.finalize());
        g2_t.add_assign(a2.finalize());
        g3_t.add_assign(a3.finalize());
    }
    (g0_t.finalize(), g2_t.finalize(), g3_t.finalize())
}

/// Build quarter-size `w_ring^(2)` via 4-way IFMA-512 Shoup MAC, drop `h_ntt_ifma` BEFORE
/// allocating the six quarter-size witness vectors, and populate them in 3 10-stream passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn materialize_quarter_state(
    n_sigs: usize,
    wit: WitBlocksI16<'_>,
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: Vec<[u64; FALCON_N]>,
    alpha_rsig: &[Q64Ext],
    gamma_ring: Q64Ext,
    eq_rcoef: &[Q64Ext; FALCON_N],
    r0: Q64Ext,
    r1: Q64Ext,
    luts: &Round1Luts,
) -> QuarterRelationState {
    let log_n = n_sigs.trailing_zeros() as usize;
    let q_sigs = n_sigs / 4;
    let q_m = q_sigs * FALCON_N;
    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let one_m_r1 = Q64Ext::ONE.sub(r1);

    let mut w_ring = vec![Q64Ext::ZERO; q_m];
    {
        let rho0 = alpha_rsig[log_n - 1];
        let rho1 = alpha_rsig[log_n - 2];
        let c0_r0 = one_m_r0.mul(Q64Ext::ONE.sub(rho0));
        let c1_r0 = r0.mul(rho0);
        let d0_r1 = one_m_r1.mul(Q64Ext::ONE.sub(rho1));
        let d1_r1 = r1.mul(rho1);
        let k00 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0.mul(d0_r1));
        let k01 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0.mul(d1_r1));
        let k10 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0.mul(d0_r1));
        let k11 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0.mul(d1_r1));
        let mut e_rest2 = build_eq_table_q64_lsb(&alpha_rsig[..log_n - 2]);
        for v in &mut e_rest2 {
            *v = v.mul(gamma_ring);
        }
        let nt = num_threads().min(q_sigs).max(1);
        let ch = q_sigs.div_ceil(nt);
        let h_ntt_s = h_ntt_ifma.as_slice();
        let er2_s = e_rest2.as_slice();
        let ks = [&k00, &k01, &k10, &k11];
        par_scope(|scope| {
            for (tid, dst_ch) in w_ring.chunks_mut(ch * FALCON_N).enumerate() {
                let start = tid * ch;
                let cnt = dst_ch.len() / FALCON_N;
                scope.spawn(move || {
                    for loc in 0..cnt {
                        let i = start + loc;
                        let dst: &mut [Q64Ext; FALCON_N] = (&mut dst_ch
                            [loc * FALCON_N..(loc + 1) * FALCON_N])
                            .try_into()
                            .unwrap();
                        compute_w_ring_quad_ifma512(
                            ntt_ifma,
                            [
                                &h_ntt_s[i],
                                &h_ntt_s[i + q_sigs],
                                &h_ntt_s[i + 2 * q_sigs],
                                &h_ntt_s[i + 3 * q_sigs],
                            ],
                            ks,
                            er2_s[i],
                            dst,
                        );
                    }
                });
            }
        });
    }
    // Critical peak-RSS optimization: release `h_ntt_ifma` (`134 MiB` at 32k) before witness allocs.
    drop(h_ntt_ifma);

    let w00 = one_m_r0.mul(one_m_r1);
    let w01 = one_m_r0.mul(r1);
    let w10 = r0.mul(one_m_r1);
    let w11 = r0.mul(r1);

    let sg_a: [Q64Ext; 4] = std::array::from_fn(|k| one_m_r1.mul(luts.sig_lut[k]));
    let sg_b: [Q64Ext; 4] = std::array::from_fn(|k| r1.mul(luts.sig_lut[k]));
    let a0_a: [Q64Ext; 64] = std::array::from_fn(|k| one_m_r1.mul(luts.a0_lut[k]));
    let a0_b: [Q64Ext; 64] = std::array::from_fn(|k| r1.mul(luts.a0_lut[k]));
    let a16_a: [Q64Ext; 256] = std::array::from_fn(|k| one_m_r1.mul(luts.a16_lut[k]));
    let a16_b: [Q64Ext; 256] = std::array::from_fn(|k| r1.mul(luts.a16_lut[k]));

    let mut s1 = vec![Q64Ext::ZERO; q_m];
    let mut kv = vec![Q64Ext::ZERO; q_m];
    let mut sigv = vec![Q64Ext::ZERO; q_m];
    let mut a0v = vec![Q64Ext::ZERO; q_m];
    let mut a1v = vec![Q64Ext::ZERO; q_m];
    let mut a2v = vec![Q64Ext::ZERO; q_m];
    {
        let nt = num_threads().min(q_sigs).max(1);
        let ch = q_sigs.div_ceil(nt) * FALCON_N;
        let sga = &sg_a;
        let sgb = &sg_b;
        let a0a = &a0_a;
        let a0b = &a0_b;
        let a16a = &a16_a;
        let a16b = &a16_b;
        par_scope(|scope| {
            for (tid, (((((ds1, dk), dsg), da0), da1), da2)) in s1
                .chunks_mut(ch)
                .zip(kv.chunks_mut(ch))
                .zip(sigv.chunks_mut(ch))
                .zip(a0v.chunks_mut(ch))
                .zip(a1v.chunks_mut(ch))
                .zip(a2v.chunks_mut(ch))
                .enumerate()
            {
                let off = tid * ch;
                scope.spawn(move || {
                    // 3 separate 10-stream passes prevent HW prefetcher & L1 dTLB thrashing.
                    for loc in 0..ds1.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let mut a_s1 = Q64ExtAcc::ZERO;
                        a_s1.add_scaled_i64(w00, wit.s1[i00] as i64);
                        a_s1.add_scaled_i64(w01, wit.s1[i01] as i64);
                        a_s1.add_scaled_i64(w10, wit.s1[i10] as i64);
                        a_s1.add_scaled_i64(w11, wit.s1[i11] as i64);
                        ds1[loc] = a_s1.finalize();

                        let mut a_k = Q64ExtAcc::ZERO;
                        a_k.add_scaled_i64(w00, wit.k[i00] as i64);
                        a_k.add_scaled_i64(w01, wit.k[i01] as i64);
                        a_k.add_scaled_i64(w10, wit.k[i10] as i64);
                        a_k.add_scaled_i64(w11, wit.k[i11] as i64);
                        dk[loc] = a_k.finalize();
                    }
                    for loc in 0..dsg.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let ks0 =
                            (((wit.sig[i00] > 0) as usize) << 1) | ((wit.sig[i10] > 0) as usize);
                        let ks1 =
                            (((wit.sig[i01] > 0) as usize) << 1) | ((wit.sig[i11] > 0) as usize);
                        dsg[loc] = sga[ks0].add(sgb[ks1]);

                        let kx0 =
                            (((wit.a0[i00] + 4) as usize) << 3) | ((wit.a0[i10] + 4) as usize);
                        let kx1 =
                            (((wit.a0[i01] + 4) as usize) << 3) | ((wit.a0[i11] + 4) as usize);
                        da0[loc] = a0a[kx0].add(a0b[kx1]);
                    }
                    for loc in 0..da1.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let ky0 =
                            (((wit.a1[i00] + 8) as usize) << 4) | ((wit.a1[i10] + 8) as usize);
                        let ky1 =
                            (((wit.a1[i01] + 8) as usize) << 4) | ((wit.a1[i11] + 8) as usize);
                        da1[loc] = a16a[ky0].add(a16b[ky1]);

                        let kz0 =
                            (((wit.a2[i00] + 8) as usize) << 4) | ((wit.a2[i10] + 8) as usize);
                        let kz1 =
                            (((wit.a2[i01] + 8) as usize) << 4) | ((wit.a2[i11] + 8) as usize);
                        da2[loc] = a16a[kz0].add(a16b[kz1]);
                    }
                });
            }
        });
    }

    let mut ev_compact = vec![Q64Ext::ZERO; q_sigs * 8];
    for i in 0..q_sigs {
        let b00 = i * FALCON_N;
        let b01 = (i + q_sigs) * FALCON_N;
        let b10 = (i + 2 * q_sigs) * FALCON_N;
        let b11 = (i + 3 * q_sigs) * FALCON_N;
        for j in 0..8 {
            let mut ae = Q64ExtAcc::ZERO;
            ae.add_scaled_i64(w00, wit.e[b00 + j] as i64);
            ae.add_scaled_i64(w01, wit.e[b01 + j] as i64);
            ae.add_scaled_i64(w10, wit.e[b10 + j] as i64);
            ae.add_scaled_i64(w11, wit.e[b11 + j] as i64);
            ev_compact[i * 8 + j] = ae.finalize();
        }
    }

    QuarterRelationState {
        s1,
        kv,
        ev_compact,
        sigv,
        a0v,
        a1v,
        a2v,
        w_ring,
    }
}
