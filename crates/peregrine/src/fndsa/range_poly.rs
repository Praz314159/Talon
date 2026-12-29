//! Shared algebraic constants, quartic digit-range polynomials, Gruen `eq`-factoring round
//! evaluators, and split-`eq` quartet-histogram utilities for exact compressed-encoding FN-DSA-512
//! aggregation ([`super::digit_split_sc`], [`super::quartic_range_sc`], [`super::relation_sc`]).

use talon_math::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, q_inv};

use super::FNDSA_UNARY_BUDGET;
use crate::FALCON_N;

/// Number of active compact `i16` witness blocks `[S1 | K | E | sigma | a0 | a1 | a2]`.
pub(crate) const NUM_WIT_BLOCKS: usize = 7;

/// Constant shift in `M = a0 + 8*a1 + 128*a2 + 1092`, mapping balanced digits
/// `(a0, a1, a2) in [-4, 3] x [-8, 7] x [-8, 7]` onto `[0, 2047]`.
pub(crate) const M_CONST_SHIFT: u64 = 1_092;

/// Shifted unary-budget RHS `392 - 512 * 8 = -3704` after factoring `+8` per coefficient out of
/// `sum_j (a2_j + 8) + sum_{k=4..8} E_k^2 = 392`.
pub(crate) const BUDGET_SHIFTED_RHS: i64 = (FNDSA_UNARY_BUDGET as i64) - (FALCON_N as i64) * 8;

/// The 8 distinct values of `P(a) = a*(a + 1)` for balanced signed digits `a in [-8, 7]`.
pub(crate) const P_VALS: [i64; 8] = [0, 2, 6, 12, 20, 30, 42, 56];

/// Map `(a + 8) as usize` (for `a in [-8, 7]`) to `p_idx in 0..8` so `P_VALS[p_idx] == a*(a + 1)`.
/// Note: for `a0 in [-4, 3]`, `(a0 + 8) in 4..=11` always maps into `0..4`.
pub(crate) const P_IDX_LUT: [usize; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7];

/// `Q16_lo(P_VALS[k]) = P*(P - 2)*(P - 6)*(P - 12)` for `k in 0..8`.
pub(crate) const Q16_LO_BY_P: [i64; 8] = {
    let mut lut = [0i64; 8];
    let mut k = 0usize;
    while k < 8 {
        let p = P_VALS[k];
        lut[k] = p * (p - 2) * (p - 6) * (p - 12);
        k += 1;
    }
    lut
};

/// `Q16_hi(P_VALS[k]) = (P - 20)*(P - 30)*(P - 42)*(P - 56)` for `k in 0..8`.
pub(crate) const Q16_HI_BY_P: [i64; 8] = {
    let mut lut = [0i64; 8];
    let mut k = 0usize;
    while k < 8 {
        let p = P_VALS[k];
        lut[k] = (p - 20) * (p - 30) * (p - 42) * (p - 56);
        k += 1;
    }
    lut
};

/// Evaluate `Q8(p) = Q16_lo(p) = p*(p - 2)*(p - 6)*(p - 12)` over `i64`.
#[inline(always)]
pub(crate) fn eval_q8_i64(p: i64) -> i64 {
    p * (p - 2) * (p - 6) * (p - 12)
}

/// Evaluate `Q16_hi(p) = (p - 20)*(p - 30)*(p - 42)*(p - 56)` over `i64`.
#[inline(always)]
pub(crate) fn eval_q16_hi_i64(p: i64) -> i64 {
    (p - 20) * (p - 30) * (p - 42) * (p - 56)
}

/// Evaluate `Q8(p) = Q16_lo(p) = p*(p - 2)*(p - 6)*(p - 12)` over `Q64Ext`.
#[inline(always)]
pub(crate) fn eval_q8_q64(p: Q64Ext) -> Q64Ext {
    let p2 = p.sub(Q64Ext::from_base(2));
    let p6 = p.sub(Q64Ext::from_base(6));
    let p12 = p.sub(Q64Ext::from_base(12));
    p.mul(p2).mul(p6.mul(p12))
}

/// Evaluate `Q16_hi(p) = (p - 20)*(p - 30)*(p - 42)*(p - 56)` over `Q64Ext`.
#[inline(always)]
pub(crate) fn eval_q16_hi_q64(p: Q64Ext) -> Q64Ext {
    let p20 = p.sub(Q64Ext::from_base(20));
    let p30 = p.sub(Q64Ext::from_base(30));
    let p42 = p.sub(Q64Ext::from_base(42));
    let p56 = p.sub(Q64Ext::from_base(56));
    p20.mul(p30).mul(p42.mul(p56))
}

/// Pre-combined degree-4 polynomial `g_lo * Q16_lo(P) + g_hi * Q16_hi(P)` in Horner form:
/// `(((c4 * P + c3) * P + c2) * P + c1) * P + c0` (`4` `Q64Ext` muls instead of `8`).
#[derive(Clone, Copy)]
pub(crate) struct CombinedDeg4Q64 {
    c0: Q64Ext,
    c1: Q64Ext,
    c2: Q64Ext,
    c3: Q64Ext,
    c4: Q64Ext,
}

/// Monic degree-4 polynomial `p^4 + a3*p^3 + a2*p^2 + a1*p + a0`.
#[derive(Clone, Copy)]
pub(crate) struct MonicDeg4Q64 {
    a0: Q64Ext,
    a1: Q64Ext,
    a2: Q64Ext,
    a3: Q64Ext,
}

impl CombinedDeg4Q64 {
    /// Exact expansion:
    /// - `Q16_lo(P) = P^4 - 20 P^3 + 108 P^2 - 144 P`
    /// - `Q16_hi(P) = P^4 - 148 P^3 + 7852 P^2 - 176400 P + 1411200`
    #[inline]
    pub(crate) fn new(g_lo: Q64Ext, g_hi: Q64Ext) -> Self {
        Self {
            c4: g_lo.add(g_hi),
            c3: g_lo.scale_base(20).add(g_hi.scale_base(148)).neg(),
            c2: g_lo.scale_base(108).add(g_hi.scale_base(7_852)),
            c1: g_lo.scale_base(144).add(g_hi.scale_base(176_400)).neg(),
            c0: g_hi.scale_base(1_411_200),
        }
    }

    #[inline(always)]
    pub(crate) fn eval(&self, p: Q64Ext) -> Q64Ext {
        self.c4
            .mul(p)
            .add(self.c3)
            .mul(p)
            .add(self.c2)
            .mul(p)
            .add(self.c1)
            .mul(p)
            .add(self.c0)
    }

    /// Factor out `c4 != 0` into a monic quartic (`3` `Q64Ext` muls per eval instead of `4`).
    #[inline]
    pub(crate) fn try_monic(&self) -> Option<(Q64Ext, MonicDeg4Q64)> {
        if self.c4 == Q64Ext::ZERO {
            return None;
        }
        let inv = self.c4.inv();
        Some((
            self.c4,
            MonicDeg4Q64 {
                a3: self.c3.mul(inv),
                a2: self.c2.mul(inv),
                a1: self.c1.mul(inv),
                a0: self.c0.mul(inv),
            },
        ))
    }
}

/// Depressed monic degree-4 polynomial `y^4 + b2*y^2 + b1*y + b0` (where `y = u + shift`),
/// enabling `(A0, A2, A3, A4)` Taylor evaluation of `f(y0 + t*d)` in `8` `Q64Ext` muls
/// (`7` for `Q8` whose `b1 = -64` is a small integer).
#[derive(Clone, Copy)]
pub(crate) struct DepressedDeg4Q64 {
    pub(crate) shift: Q64Ext,
    pub(crate) b0: Q64Ext,
    pub(crate) b1: Q64Ext,
    pub(crate) b2: Q64Ext,
}

impl DepressedDeg4Q64 {
    #[inline]
    pub(crate) fn from_monic(m: MonicDeg4Q64) -> Self {
        const INV4: u64 = q_inv(4);
        let s = m.a3.scale_base(INV4);
        let s2 = s.mul(s);
        let s3 = s2.mul(s);
        let s4 = s2.mul(s2);
        let b2 = m.a2.sub(s2.scale_base(6));
        let b1 = s3.scale_base(8).sub(m.a2.mul(s).scale_base(2)).add(m.a1);
        let b0 =
            m.a2.mul(s2)
                .sub(s4.scale_base(3))
                .sub(m.a1.mul(s))
                .add(m.a0);
        Self {
            shift: s,
            b0,
            b1,
            b2,
        }
    }

    /// Evaluate `(A0, A2, A3, A4)` of `f(y0 + t*d)` using 2-mul `Q64Ext::square()`.
    #[inline(always)]
    pub(crate) fn taylor_0234(&self, y0: Q64Ext, d: Q64Ext) -> [Q64Ext; 4] {
        let y2 = y0.square();
        let d2 = d.square();
        let a0 = y2.mul(y2.add(self.b2)).add(self.b1.mul(y0)).add(self.b0);
        let a2 = y2.scale_base(6).add(self.b2).mul(d2);
        let a3 = y0.scale_base(4).mul(d).mul(d2);
        let a4 = d2.square();
        [a0, a2, a3, a4]
    }

    /// Evaluate `(A2, A3, A4)` of `f(y0 + t*d)` given precomputed `c2 = 6*y0^2 + b2`.
    #[inline(always)]
    pub(crate) fn taylor_234_from_c2(y0: Q64Ext, c2: Q64Ext, d: Q64Ext) -> [Q64Ext; 3] {
        let d2 = d.square();
        let a2 = c2.mul(d2);
        let a3 = y0.scale_base(4).mul(d).mul(d2);
        let a4 = d2.square();
        [a2, a3, a4]
    }
}

/// Exact depressed `Q8(y + 5) = y^4 - 42*y^2 - 64*y + 105` using 2-mul `Q64Ext::square()`.
#[inline(always)]
pub(crate) fn taylor_q8_depressed_0234(y0: Q64Ext, d: Q64Ext) -> [Q64Ext; 4] {
    let y2 = y0.square();
    let d2 = d.square();
    let a0 = y2
        .mul(y2.sub(Q64Ext::from_base(42)))
        .sub(y0.scale_base(64))
        .add(Q64Ext::from_base(105));
    let a2 = y2.scale_base(6).sub(Q64Ext::from_base(42)).mul(d2);
    let a3 = y0.scale_base(4).mul(d).mul(d2);
    let a4 = d2.square();
    [a0, a2, a3, a4]
}

/// Evaluate `(A2, A3, A4)` of depressed `Q8(y0 + t*d)` given precomputed `c2 = 6*y0^2 - 42`.
#[inline(always)]
pub(crate) fn taylor_q8_depressed_234(y0: Q64Ext, c2: Q64Ext, d: Q64Ext) -> [Q64Ext; 3] {
    let d2 = d.square();
    let a2 = c2.mul(d2);
    let a3 = y0.scale_base(4).mul(d).mul(d2);
    let a4 = d2.square();
    [a2, a3, a4]
}

#[inline(always)]
pub(crate) fn eq_bit_at(z: Q64Ext, t: u64) -> Q64Ext {
    let one_m_z = Q64Ext::ONE.sub(z);
    let slope = z.add(z).sub(Q64Ext::ONE);
    one_m_z.add(slope.scale_base(t))
}

#[inline(always)]
pub(crate) fn eq_bit_at_ext(z: Q64Ext, r: Q64Ext) -> Q64Ext {
    let one_m_z = Q64Ext::ONE.sub(z);
    let slope = z.add(z).sub(Q64Ext::ONE);
    one_m_z.add(slope.mul(r))
}

#[inline(always)]
pub(crate) fn scale_q64_i64(x: Q64Ext, v: i64) -> Q64Ext {
    if v >= 0 {
        x.scale_base(v as u64)
    } else {
        x.scale_base((-v) as u64).neg()
    }
}

/// Evaluate the slack-block selector `mu_E(r_coef)`: `1` on `j in 0..4` (norm slack),
/// `gamma_bud` on `j in 4..8` (unary-budget slack), and `0` on `j in 8..512`.
#[inline]
pub(crate) fn eval_mu_e_at_r_coef(r_coef: &[Q64Ext], gamma_bud: Q64Ext) -> Q64Ext {
    debug_assert_eq!(r_coef.len(), 9);
    let one = Q64Ext::ONE;
    let mut acc = one.sub(r_coef[2]).add(gamma_bud.mul(r_coef[2]));
    for &rc in &r_coef[3..9] {
        acc = acc.mul(one.sub(rc));
    }
    acc
}

/// Complete a Gruen `eq`-factored degree-3 round from `(S(0), S(2))`, recovering `(g0, g1, g2, g3)`.
#[inline]
pub(crate) fn finish_deg3_gruen(
    s0_raw: Q64Ext,
    s2_raw: Q64Ext,
    zk: Q64Ext,
    eq_pref: Q64Ext,
    claim: Q64Ext,
) -> (Q64Ext, Q64Ext, Q64Ext, Q64Ext) {
    let eq0 = Q64Ext::ONE.sub(zk);
    let eq2 = eq_bit_at(zk, 2);
    let eq3 = eq_bit_at(zk, 3);
    let s0 = eq_pref.mul(s0_raw);
    let s2 = eq_pref.mul(s2_raw);
    let g0 = eq0.mul(s0);
    let g1 = claim.sub(g0);
    let s1 = g1.mul(zk.inv());
    let s3 = s2.scale_base(3).sub(s1.scale_base(3)).add(s0);
    (g0, g1, eq2.mul(s2), eq3.mul(s3))
}

/// Complete a Gruen `eq`-factored degree-5 round from `(S(0), S(2), S(3), S(4))`, recovering
/// `[g(0), g(1), g(2), g(3), g(4), g(5)]`.
#[inline]
pub(crate) fn finish_deg5_gruen(
    s_raw: [Q64Ext; 4],
    zk: Q64Ext,
    eq_pref: Q64Ext,
    claim: Q64Ext,
) -> [Q64Ext; 6] {
    let eq0 = Q64Ext::ONE.sub(zk);
    let s0 = eq_pref.mul(s_raw[0]);
    let s2 = eq_pref.mul(s_raw[1]);
    let s3 = eq_pref.mul(s_raw[2]);
    let s4 = eq_pref.mul(s_raw[3]);
    let g0 = eq0.mul(s0);
    let g1 = claim.sub(g0);
    let s1 = g1.mul(zk.inv());
    let s5 = s4
        .scale_base(5)
        .sub(s3.scale_base(10))
        .add(s2.scale_base(10))
        .sub(s1.scale_base(5))
        .add(s0);
    [
        g0,
        g1,
        eq_bit_at(zk, 2).mul(s2),
        eq_bit_at(zk, 3).mul(s3),
        eq_bit_at(zk, 4).mul(s4),
        eq_bit_at(zk, 5).mul(s5),
    ]
}

/// Complete a Gruen `eq`-factored degree-5 round from monomial Taylor coefficients
/// `(A0, A2, A3, A4)` of `S(t) = c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4`.
#[inline]
pub(crate) fn finish_deg5_gruen_taylor(
    m_raw: [Q64Ext; 4],
    zk: Q64Ext,
    eq_pref: Q64Ext,
    claim: Q64Ext,
) -> [Q64Ext; 6] {
    let eq0 = Q64Ext::ONE.sub(zk);
    let c0 = eq_pref.mul(m_raw[0]);
    let c2 = eq_pref.mul(m_raw[1]);
    let c3 = eq_pref.mul(m_raw[2]);
    let c4 = eq_pref.mul(m_raw[3]);
    let g0 = eq0.mul(c0);
    let g1 = claim.sub(g0);
    let s1 = g1.mul(zk.inv());
    let c1 = s1.sub(c0).sub(c2).sub(c3).sub(c4);
    let eval_s = |t: u64| -> Q64Ext {
        c4.scale_base(t)
            .add(c3)
            .scale_base(t)
            .add(c2)
            .scale_base(t)
            .add(c1)
            .scale_base(t)
            .add(c0)
    };
    [
        g0,
        g1,
        eq_bit_at(zk, 2).mul(eval_s(2)),
        eq_bit_at(zk, 3).mul(eval_s(3)),
        eq_bit_at(zk, 4).mul(eval_s(4)),
        eq_bit_at(zk, 5).mul(eval_s(5)),
    ]
}

/// Pack 4 `a0 in [-4, 3]` digits into an 8-bit `P(a)` quartet index (`0..256`).
#[inline(always)]
pub(crate) fn pack_quartet_p4(a0: i16, a1: i16, a2: i16, a3: i16) -> usize {
    (P_IDX_LUT[(a0 + 8) as usize] << 6)
        | (P_IDX_LUT[(a1 + 8) as usize] << 4)
        | (P_IDX_LUT[(a2 + 8) as usize] << 2)
        | P_IDX_LUT[(a3 + 8) as usize]
}

/// Pack 4 `a1/a2 in [-8, 7]` digits into a 12-bit `P(a)` quartet index (`0..4096`).
#[inline(always)]
pub(crate) fn pack_quartet_p8(a0: i16, a1: i16, a2: i16, a3: i16) -> usize {
    (P_IDX_LUT[(a0 + 8) as usize] << 9)
        | (P_IDX_LUT[(a1 + 8) as usize] << 6)
        | (P_IDX_LUT[(a2 + 8) as usize] << 3)
        | P_IDX_LUT[(a3 + 8) as usize]
}

/// Flush dirty entries tracked by `mask` from a `16 B` `Q64Ext` scratch buffer into a histogram
/// accumulator weighted by `eh`, resetting each touched scratch entry and mask word to zero.
#[inline(always)]
pub(crate) fn flush_dirty_hist(
    eh: Q64Ext,
    scratch: &mut [Q64Ext],
    mask: &mut [u64],
    hist: &mut [Q64ExtAcc],
) {
    for (word, mask_word) in mask.iter_mut().enumerate() {
        let mut bits = *mask_word;
        if bits != 0 {
            *mask_word = 0;
            let base = word << 6;
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let q = base | bit;
                hist[q].add_mul(eh, scratch[q]);
                scratch[q] = Q64Ext::ZERO;
            }
        }
    }
}

/// Split `eq(z_sig[..log_n - 2], i) * eq(z_coef, j)` into `(lo_bits, eq_hi, w_lo)` for L2-resident
/// bivariate quartet histogramming across Rounds 0 & 1.
pub(crate) fn build_split_eq_weights(
    z_sig_rem: &[Q64Ext],
    eq_coef: &[Q64Ext; FALCON_N],
) -> (usize, Vec<Q64Ext>, Vec<Q64Ext>) {
    let log_q = z_sig_rem.len();
    let lo_bits = (log_q / 2).min(5);
    let lo_sigs = 1usize << lo_bits;
    let eq_lo = build_eq_table_q64_lsb(&z_sig_rem[..lo_bits]);
    let eq_hi = build_eq_table_q64_lsb(&z_sig_rem[lo_bits..]);
    let mut w_lo = vec![Q64Ext::ZERO; lo_sigs * FALCON_N];
    for lo in 0..lo_sigs {
        let el = eq_lo[lo];
        let base = lo * FALCON_N;
        for j in 0..FALCON_N {
            w_lo[base + j] = el.mul(eq_coef[j]);
        }
    }
    (lo_bits, eq_hi, w_lo)
}
