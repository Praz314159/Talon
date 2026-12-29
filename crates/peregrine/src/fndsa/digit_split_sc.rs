//! Degree-3 upper-digit factorization sumcheck (`DigitSplitProof`) for exact compressed-encoding
//! FN-DSA-512 aggregation.
//!
//! Proves `Q16_lo(P_Z) * Q16_hi(P_Z) = 0` for `Z in {a1, a2}` over all `n_sigs * 512` coordinates
//! via `log_n + 9` MSB-first rounds:
//! - **Rounds 0 & 1:** fused split-`eq` bivariate quartet histogram (`0` field muls per entry in
//!   both rounds, evaluating `Q16` only `64` / `4,096` times total).
//! - **Round 2:** compact octet sweep via 4,096-entry LUTs + zero-mul eighth-size materialization.
//! - **Rounds `3..log_n`:** eighth-size Gruen `eq`-factored rounds (`t = 0, 2` only) + fused
//!   AVX-512 multi-array folds.
//! - **Last 9 rounds:** L1-resident coefficient folding (`512 -> 1`).

use talon_math::arch::avx512::Avx512Q64Token;
use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext};
use talon_math::transcript::Transcript;

use super::codec::build_eq_table_512;
use super::range_poly::{
    Q16_HI_BY_P, Q16_LO_BY_P, build_split_eq_weights, eq_bit_at_ext, finish_deg3_gruen,
    flush_dirty_hist, pack_quartet_p8,
};
use crate::piop::{
    SumcheckRoundDeg3Q64, absorb_u64s, eval_deg3_from_0123, fold_multi_q64_in_place,
    fold_q64_in_place,
};
use crate::wire::deg3_rounds_canonical;
use crate::{FALCON_N, is_canon_q64_ext};

/// Complete degree-3 upper-digit factorization (`basis16_product`) sumcheck proof.
#[derive(Clone, Debug)]
pub struct DigitSplitProof {
    pub rounds: Vec<SumcheckRoundDeg3Q64>,
    pub v_a1_lo: Q64Ext,
    pub v_a1_hi: Q64Ext,
    pub v_a2_lo: Q64Ext,
    pub v_a2_hi: Q64Ext,
}

/// Verify canonicality of every `Q64Ext` element inside [`DigitSplitProof`].
pub(crate) fn digit_split_canonical(p: &DigitSplitProof) -> bool {
    deg3_rounds_canonical(&p.rounds)
        && is_canon_q64_ext(p.v_a1_lo)
        && is_canon_q64_ext(p.v_a1_hi)
        && is_canon_q64_ext(p.v_a2_lo)
        && is_canon_q64_ext(p.v_a2_hi)
}

/// Mutable state carried across the `log_n + 9` rounds of [`prove_digit_split_sumcheck`].
struct DigitSplitState {
    rounds: Vec<SumcheckRoundDeg3Q64>,
    ch_msb: Vec<Q64Ext>,
    claim_cur: Q64Ext,
    eq_prefix: Q64Ext,
}

impl DigitSplitState {
    fn new(n_vars: usize) -> Self {
        Self {
            rounds: Vec::with_capacity(n_vars),
            ch_msb: Vec::with_capacity(n_vars),
            claim_cur: Q64Ext::ZERO,
            eq_prefix: Q64Ext::ONE,
        }
    }

    fn finish_gruen_round(
        &mut self,
        s0_raw: Q64Ext,
        s2_raw: Q64Ext,
        zk: Q64Ext,
        tr: &mut Transcript,
    ) -> Q64Ext {
        let (g0, g1, g2, g3) =
            finish_deg3_gruen(s0_raw, s2_raw, zk, self.eq_prefix, self.claim_cur);
        absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s1");
        self.claim_cur = eval_deg3_from_0123(g0, g1, g2, g3, r);
        self.eq_prefix = self.eq_prefix.mul(eq_bit_at_ext(zk, r));
        self.rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        self.ch_msb.push(r);
        r
    }
}

/// Accumulate combined `(a1 + gamma_s1 * a2)` 4,096-entry bivariate quartet masses for Rounds 0 & 1.
fn accumulate_digit_split_quartets(
    n_sigs: usize,
    a1_i16: &[i16],
    a2_i16: &[i16],
    tau_rem1: &[Q64Ext],
    eq_tau_coef: &[Q64Ext; FALCON_N],
    gamma_s1: Q64Ext,
) -> Vec<Q64Ext> {
    let q_sigs = n_sigs / 4;
    let (lo_bits, eq_hi, w_lo) = build_split_eq_weights(tau_rem1, eq_tau_coef);
    let lo_sigs = 1usize << lo_bits;
    let hi_sigs = q_sigs >> lo_bits;

    let nt = num_threads().min(hi_sigs).max(1);
    let ch = hi_sigs.div_ceil(nt);
    let mut thread_qhists: Vec<(Vec<Q64ExtAcc>, Vec<Q64ExtAcc>)> = (0..nt)
        .map(|_| (vec![Q64ExtAcc::ZERO; 4096], vec![Q64ExtAcc::ZERO; 4096]))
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
                let (h1, h2) = slot;
                // `16 B` `Q64Ext` scratch halves L2 cache footprint (`64 KiB` vs `128 KiB` each).
                let mut r1 = vec![Q64Ext::ZERO; 4096];
                let mut r2 = vec![Q64Ext::ZERO; 4096];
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
                    flush_dirty_hist(eh, &mut r1, &mut m1, h1);
                    flush_dirty_hist(eh, &mut r2, &mut m2, h2);
                }
            });
        }
    });

    let mut q_mass = vec![Q64Ext::ZERO; 4096];
    for (q, dst) in q_mass.iter_mut().enumerate() {
        let mut a1 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        for (h1, h2) in &thread_qhists {
            a1.add_assign(h1[q].finalize());
            a2.add_assign(h2[q].finalize());
        }
        *dst = a1.finalize().add(gamma_s1.mul(a2.finalize()));
    }
    q_mass
}

/// Evaluate Rounds 0 & 1 directly from the 4,096-entry quartet histogram (`~0.05 ms`), returning
/// `(r1, lo_lut, hi_lut)` for Round 2.
fn run_digit_split_r0_r1(
    q_mass: &[Q64Ext],
    z0: Q64Ext,
    z1: Q64Ext,
    state: &mut DigitSplitState,
    tr: &mut Transcript,
) -> (Q64Ext, [Q64Ext; 64], [Q64Ext; 64]) {
    let one_m_z1 = Q64Ext::ONE.sub(z1);
    let mut pair_mass = [Q64ExtAcc::ZERO; 64];
    for (q, &m) in q_mass.iter().enumerate() {
        if m == Q64Ext::ZERO {
            continue;
        }
        let p00 = (q >> 9) & 7;
        let p01 = (q >> 6) & 7;
        let p10 = (q >> 3) & 7;
        let p11 = q & 7;
        pair_mass[(p00 << 3) | p10].add_mul(one_m_z1, m);
        pair_mass[(p01 << 3) | p11].add_mul(z1, m);
    }

    let mut s0_r0 = Q64ExtAcc::ZERO;
    let mut s2_r0 = Q64ExtAcc::ZERO;
    for p0 in 0..8 {
        let lo0 = Q16_LO_BY_P[p0];
        let hi0 = Q16_HI_BY_P[p0];
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let lo2 = 2 * Q16_LO_BY_P[p1] - lo0;
            let hi2 = 2 * Q16_HI_BY_P[p1] - hi0;
            let prod0 = lo0 * hi0;
            let prod2 = lo2 * hi2;
            if prod0 == 0 && prod2 == 0 {
                continue;
            }
            let wk = pair_mass[k].finalize();
            if prod0 != 0 {
                s0_r0.add_scaled_i64(wk, prod0);
            }
            if prod2 != 0 {
                s2_r0.add_scaled_i64(wk, prod2);
            }
        }
    }
    let r0 = state.finish_gruen_round(s0_r0.finalize(), s2_r0.finalize(), z0, tr);

    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let mut lo_lut = [Q64Ext::ZERO; 64];
    let mut hi_lut = [Q64Ext::ZERO; 64];
    let mut prod0_lut = [Q64Ext::ZERO; 64];
    for p0 in 0..8 {
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let lo = one_m_r0
                .scale_base(Q16_LO_BY_P[p0] as u64)
                .add(r0.scale_base(Q16_LO_BY_P[p1] as u64));
            let hi = one_m_r0
                .scale_base(Q16_HI_BY_P[p0] as u64)
                .add(r0.scale_base(Q16_HI_BY_P[p1] as u64));
            lo_lut[k] = lo;
            hi_lut[k] = hi;
            prod0_lut[k] = lo.mul(hi);
        }
    }

    let mut s0_r1 = Q64ExtAcc::ZERO;
    let mut s2_r1 = Q64ExtAcc::ZERO;
    for (q, &m) in q_mass.iter().enumerate() {
        if m == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        s0_r1.add_mul(m, prod0_lut[k0]);
        let l2 = lo_lut[k1].add(lo_lut[k1].sub(lo_lut[k0]));
        let h2 = hi_lut[k1].add(hi_lut[k1].sub(hi_lut[k0]));
        s2_r1.add_mul(m, l2.mul(h2));
    }
    let r1 = state.finish_gruen_round(s0_r1.finalize(), s2_r1.finalize(), z1, tr);

    (r1, lo_lut, hi_lut)
}

/// Evaluate Round 2 via compact octet LUT sweep (`0` muls at `t = 0`), then materialize
/// eighth-size `(a1_lo, a1_hi, a2_lo, a2_hi)` with zero per-element multiplications.
#[allow(clippy::too_many_arguments)]
fn run_digit_split_r2_and_materialize(
    n_sigs: usize,
    a1_i16: &[i16],
    a2_i16: &[i16],
    tau_sig: &[Q64Ext],
    eq_tau_coef: &[Q64Ext; FALCON_N],
    gamma_s1: Q64Ext,
    r1: Q64Ext,
    lo_lut: &[Q64Ext; 64],
    hi_lut: &[Q64Ext; 64],
    state: &mut DigitSplitState,
    tr: &mut Transcript,
) -> [Vec<Q64Ext>; 4] {
    let log_n = n_sigs.trailing_zeros() as usize;
    let scale_a2 = gamma_s1 != Q64Ext::ZERO;
    let one_m_r1 = Q64Ext::ONE.sub(r1);

    let mut lo_r01 = vec![Q64Ext::ZERO; 4096];
    let mut hi_r01 = vec![Q64Ext::ZERO; 4096];
    let mut lo2_r01 = vec![Q64Ext::ZERO; 4096];
    let mut prod_r01 = vec![Q64Ext::ZERO; 4096];
    let mut prod_g_r01 = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        let lo = one_m_r1.mul(lo_lut[k0]).add(r1.mul(lo_lut[k1]));
        let hi = one_m_r1.mul(hi_lut[k0]).add(r1.mul(hi_lut[k1]));
        let pr = lo.mul(hi);
        lo_r01[q] = lo;
        hi_r01[q] = hi;
        lo2_r01[q] = if scale_a2 { gamma_s1.mul(lo) } else { lo };
        prod_r01[q] = pr;
        prod_g_r01[q] = gamma_s1.mul(pr);
    }

    let o_sigs = n_sigs / 8;
    let eq_rem2 = build_eq_table_q64_lsb(&tau_sig[..log_n - 3]);
    let nt = num_threads().min(o_sigs).max(1);
    let ch = o_sigs.div_ceil(nt);
    let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
    par_scope(|scope| {
        let eq_s = eq_rem2.as_slice();
        let lo_s = lo_r01.as_slice();
        let hi_s = hi_r01.as_slice();
        let lo2_s = lo2_r01.as_slice();
        let pr_s = prod_r01.as_slice();
        let prg_s = prod_g_r01.as_slice();
        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(o_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut s0_acc = Q64ExtAcc::ZERO;
                let mut s2_acc = Q64ExtAcc::ZERO;
                for i in s_start..s_end {
                    let es = eq_s[i];
                    let b0 = i * FALCON_N;
                    let b1 = (i + o_sigs) * FALCON_N;
                    let b2 = (i + 2 * o_sigs) * FALCON_N;
                    let b3 = (i + 3 * o_sigs) * FALCON_N;
                    let b4 = (i + 4 * o_sigs) * FALCON_N;
                    let b5 = (i + 5 * o_sigs) * FALCON_N;
                    let b6 = (i + 6 * o_sigs) * FALCON_N;
                    let b7 = (i + 7 * o_sigs) * FALCON_N;
                    let mut r0_acc = Q64ExtAcc::ZERO;
                    let mut r2_acc = Q64ExtAcc::ZERO;
                    for j in 0..FALCON_N {
                        let ec = eq_tau_coef[j];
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

                        r0_acc.add_mul(ec, pr_s[q1_lo].add(prg_s[q2_lo]));
                        let l2 = lo_s[q1_hi].add(lo_s[q1_hi].sub(lo_s[q1_lo]));
                        let h2 = hi_s[q1_hi].add(hi_s[q1_hi].sub(hi_s[q1_lo]));
                        let mut comb2 = l2.mul(h2);
                        if scale_a2 {
                            let m2 = lo2_s[q2_hi].add(lo2_s[q2_hi].sub(lo2_s[q2_lo]));
                            let n2 = hi_s[q2_hi].add(hi_s[q2_hi].sub(hi_s[q2_lo]));
                            comb2 = comb2.add(m2.mul(n2));
                        }
                        r2_acc.add_mul(ec, comb2);
                    }
                    s0_acc.add_mul(es, r0_acc.finalize());
                    s2_acc.add_mul(es, r2_acc.finalize());
                }
                *slot = (s0_acc, s2_acc);
            });
        }
    });

    let mut s0_r2 = Q64ExtAcc::ZERO;
    let mut s2_r2 = Q64ExtAcc::ZERO;
    for (a0, a2) in parts {
        s0_r2.add_assign(a0.finalize());
        s2_r2.add_assign(a2.finalize());
    }
    let r2 = state.finish_gruen_round(s0_r2.finalize(), s2_r2.finalize(), tau_sig[log_n - 3], tr);

    let one_m_r2 = Q64Ext::ONE.sub(r2);
    let lo_a: Vec<Q64Ext> = lo_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let lo_b: Vec<Q64Ext> = lo_r01.iter().map(|&v| r2.mul(v)).collect();
    let hi_a: Vec<Q64Ext> = hi_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let hi_b: Vec<Q64Ext> = hi_r01.iter().map(|&v| r2.mul(v)).collect();
    let lo2_a: Vec<Q64Ext> = lo2_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let lo2_b: Vec<Q64Ext> = lo2_r01.iter().map(|&v| r2.mul(v)).collect();

    let o_m = o_sigs * FALCON_N;
    let mut a1_lo = vec![Q64Ext::ZERO; o_m];
    let mut a1_hi = vec![Q64Ext::ZERO; o_m];
    let mut a2_lo = vec![Q64Ext::ZERO; o_m];
    let mut a2_hi = vec![Q64Ext::ZERO; o_m];
    let ch_m = o_sigs.div_ceil(nt) * FALCON_N;
    par_scope(|scope| {
        let la = lo_a.as_slice();
        let lb = lo_b.as_slice();
        let ha = hi_a.as_slice();
        let hb = hi_b.as_slice();
        let l2a = lo2_a.as_slice();
        let l2b = lo2_b.as_slice();
        for (tid, (((d1l, d1h), d2l), d2h)) in a1_lo
            .chunks_mut(ch_m)
            .zip(a1_hi.chunks_mut(ch_m))
            .zip(a2_lo.chunks_mut(ch_m))
            .zip(a2_hi.chunks_mut(ch_m))
            .enumerate()
        {
            let off = tid * ch_m;
            scope.spawn(move || {
                for loc in 0..d1l.len() {
                    let i0 = off + loc;
                    let i1 = i0 + o_m;
                    let i2 = i0 + 2 * o_m;
                    let i3 = i0 + 3 * o_m;
                    let i4 = i0 + 4 * o_m;
                    let i5 = i0 + 5 * o_m;
                    let i6 = i0 + 6 * o_m;
                    let i7 = i0 + 7 * o_m;
                    let q1_lo = pack_quartet_p8(a1_i16[i0], a1_i16[i2], a1_i16[i4], a1_i16[i6]);
                    let q1_hi = pack_quartet_p8(a1_i16[i1], a1_i16[i3], a1_i16[i5], a1_i16[i7]);
                    d1l[loc] = la[q1_lo].add(lb[q1_hi]);
                    d1h[loc] = ha[q1_lo].add(hb[q1_hi]);

                    let q2_lo = pack_quartet_p8(a2_i16[i0], a2_i16[i2], a2_i16[i4], a2_i16[i6]);
                    let q2_hi = pack_quartet_p8(a2_i16[i1], a2_i16[i3], a2_i16[i5], a2_i16[i7]);
                    d2l[loc] = l2a[q2_lo].add(l2b[q2_hi]);
                    d2h[loc] = ha[q2_lo].add(hb[q2_hi]);
                }
            });
        }
    });

    [a1_lo, a1_hi, a2_lo, a2_hi]
}

/// Run signature rounds `3..log_n` on eighth-size tables with Gruen `t = 0, 2` and fused folds.
#[allow(clippy::too_many_arguments)]
fn run_digit_split_sig_rounds(
    log_n: usize,
    tau_sig: &[Q64Ext],
    eq_tau_coef: &[Q64Ext; FALCON_N],
    scale_a2: bool,
    tables: &mut [Vec<Q64Ext>; 4],
    avx: Option<Avx512Q64Token>,
    state: &mut DigitSplitState,
    tr: &mut Transcript,
) {
    let mut cur_sigs = 1usize << (log_n - 3);
    for round in 3..log_n {
        let bit_idx = log_n - 1 - round;
        let zk = tau_sig[bit_idx];
        let hs = cur_sigs / 2;
        let eq_rem = build_eq_table_q64_lsb(&tau_sig[..bit_idx]);
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
        par_scope(|scope| {
            let eq_s = eq_rem.as_slice();
            let s1l = tables[0].as_slice();
            let s1h = tables[1].as_slice();
            let s2l = tables[2].as_slice();
            let s2h = tables[3].as_slice();
            for (tid, slot) in parts.iter_mut().enumerate() {
                let s_start = tid * ch;
                let s_end = (s_start + ch).min(hs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut s0_acc = Q64ExtAcc::ZERO;
                    let mut s2_acc = Q64ExtAcc::ZERO;
                    for i in s_start..s_end {
                        let es = eq_s[i];
                        let b0 = i * FALCON_N;
                        let b1 = (i + hs) * FALCON_N;
                        let mut r0_acc = Q64ExtAcc::ZERO;
                        let mut r2_acc = Q64ExtAcc::ZERO;
                        if scale_a2 {
                            for j in 0..FALCON_N {
                                let ec = eq_tau_coef[j];
                                let l0 = s1l[b0 + j];
                                let l1 = s1l[b1 + j];
                                let l2 = l1.add(l1.sub(l0));
                                let h0 = s1h[b0 + j];
                                let h1 = s1h[b1 + j];
                                let h2 = h1.add(h1.sub(h0));

                                let m0 = s2l[b0 + j];
                                let m1 = s2l[b1 + j];
                                let m2 = m1.add(m1.sub(m0));
                                let n0 = s2h[b0 + j];
                                let n1 = s2h[b1 + j];
                                let n2 = n1.add(n1.sub(n0));

                                r0_acc.add_mul(ec, l0.mul(h0).add(m0.mul(n0)));
                                r2_acc.add_mul(ec, l2.mul(h2).add(m2.mul(n2)));
                            }
                        } else {
                            for j in 0..FALCON_N {
                                let ec = eq_tau_coef[j];
                                let l0 = s1l[b0 + j];
                                let l1 = s1l[b1 + j];
                                let l2 = l1.add(l1.sub(l0));
                                let h0 = s1h[b0 + j];
                                let h1 = s1h[b1 + j];
                                let h2 = h1.add(h1.sub(h0));
                                r0_acc.add_mul(ec, l0.mul(h0));
                                r2_acc.add_mul(ec, l2.mul(h2));
                            }
                        }
                        s0_acc.add_mul(es, r0_acc.finalize());
                        s2_acc.add_mul(es, r2_acc.finalize());
                    }
                    *slot = (s0_acc, s2_acc);
                });
            }
        });
        let mut s0_t = Q64ExtAcc::ZERO;
        let mut s2_t = Q64ExtAcc::ZERO;
        for (a0, a2) in parts {
            s0_t.add_assign(a0.finalize());
            s2_t.add_assign(a2.finalize());
        }
        let r = state.finish_gruen_round(s0_t.finalize(), s2_t.finalize(), zk, tr);
        let [t0, t1, t2, t3] = tables;
        fold_multi_q64_in_place(&mut [t0, t1, t2, t3], r, avx);
        cur_sigs = hs;
    }
}

/// Run the final 9 coefficient rounds (`512 -> 1`) on L1-resident tables.
fn run_digit_split_coef_rounds(
    eq_tau_coef: &[Q64Ext; FALCON_N],
    scale_a2: bool,
    tables: &mut [Vec<Q64Ext>; 4],
    avx: Option<Avx512Q64Token>,
    state: &mut DigitSplitState,
    tr: &mut Transcript,
) {
    let es_final = state.eq_prefix;
    let mut ec_cur: Vec<Q64Ext> = eq_tau_coef.to_vec();
    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut p1_0 = Q64ExtAcc::ZERO;
        let mut p1_2 = Q64ExtAcc::ZERO;
        let mut p1_3 = Q64ExtAcc::ZERO;
        let mut p2_0 = Q64ExtAcc::ZERO;
        let mut p2_2 = Q64ExtAcc::ZERO;
        let mut p2_3 = Q64ExtAcc::ZERO;
        for j in 0..half {
            let j2 = j + half;
            let ec0 = ec_cur[j];
            let ec1 = ec_cur[j2];
            let dec = ec1.sub(ec0);
            let ec2 = ec1.add(dec);
            let ec3 = ec2.add(dec);

            let l0 = tables[0][j];
            let l1 = tables[0][j2];
            let dl = l1.sub(l0);
            let l2 = l1.add(dl);
            let l3 = l2.add(dl);
            let h0 = tables[1][j];
            let h1 = tables[1][j2];
            let dh = h1.sub(h0);
            let h2 = h1.add(dh);
            let h3 = h2.add(dh);
            p1_0.add_mul(ec0, l0.mul(h0));
            p1_2.add_mul(ec2, l2.mul(h2));
            p1_3.add_mul(ec3, l3.mul(h3));

            let l0 = tables[2][j];
            let l1 = tables[2][j2];
            let dl = l1.sub(l0);
            let l2 = l1.add(dl);
            let l3 = l2.add(dl);
            let h0 = tables[3][j];
            let h1 = tables[3][j2];
            let dh = h1.sub(h0);
            let h2 = h1.add(dh);
            let h3 = h2.add(dh);
            p2_0.add_mul(ec0, l0.mul(h0));
            p2_2.add_mul(ec2, l2.mul(h2));
            p2_3.add_mul(ec3, l3.mul(h3));
        }
        let g0 = if scale_a2 {
            es_final.mul(p1_0.finalize().add(p2_0.finalize()))
        } else {
            es_final.mul(p1_0.finalize())
        };
        let g2 = if scale_a2 {
            es_final.mul(p1_2.finalize().add(p2_2.finalize()))
        } else {
            es_final.mul(p1_2.finalize())
        };
        let g3 = if scale_a2 {
            es_final.mul(p1_3.finalize().add(p2_3.finalize()))
        } else {
            es_final.mul(p1_3.finalize())
        };
        absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s1");
        state.rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        state.ch_msb.push(r);

        for t in tables.iter_mut() {
            fold_q64_in_place(t, r, avx);
        }
        fold_q64_in_place(&mut ec_cur, r, avx);
        cur_len = half;
    }
}

/// Prove the degree-3 upper-digit factorization sumcheck on `(a1, a2)`, returning
/// `(proof, r_split_lsb)`.
pub(crate) fn prove_digit_split_sumcheck(
    n_sigs: usize,
    a1_i16: &[i16],
    a2_i16: &[i16],
    tau_lsb: &[Q64Ext],
    gamma_s1: Q64Ext,
    tr: &mut Transcript,
) -> (DigitSplitProof, Vec<Q64Ext>) {
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 3);
    let eq_tau_coef = build_eq_table_512(&tau_lsb[..9]);
    let tau_sig = &tau_lsb[9..];
    let scale_a2 = gamma_s1 != Q64Ext::ZERO;
    let avx = Avx512Q64Token::try_new();

    let mut state = DigitSplitState::new(log_n + 9);
    let q_mass = accumulate_digit_split_quartets(
        n_sigs,
        a1_i16,
        a2_i16,
        &tau_sig[..log_n - 2],
        &eq_tau_coef,
        gamma_s1,
    );
    let (r1, lo_lut, hi_lut) = run_digit_split_r0_r1(
        &q_mass,
        tau_sig[log_n - 1],
        tau_sig[log_n - 2],
        &mut state,
        tr,
    );
    drop(q_mass);

    let mut tables = run_digit_split_r2_and_materialize(
        n_sigs,
        a1_i16,
        a2_i16,
        tau_sig,
        &eq_tau_coef,
        gamma_s1,
        r1,
        &lo_lut,
        &hi_lut,
        &mut state,
        tr,
    );
    run_digit_split_sig_rounds(
        log_n,
        tau_sig,
        &eq_tau_coef,
        scale_a2,
        &mut tables,
        avx,
        &mut state,
        tr,
    );
    run_digit_split_coef_rounds(&eq_tau_coef, scale_a2, &mut tables, avx, &mut state, tr);

    let mut r1_lsb = state.ch_msb;
    r1_lsb.reverse();
    let v_a2_lo = if scale_a2 {
        tables[2][0].mul(gamma_s1.inv())
    } else {
        tables[2][0]
    };
    let proof = DigitSplitProof {
        rounds: state.rounds,
        v_a1_lo: tables[0][0],
        v_a1_hi: tables[1][0],
        v_a2_lo,
        v_a2_hi: tables[3][0],
    };
    (proof, r1_lsb)
}
