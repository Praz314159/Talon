//! Exact 64-bit integer 648-point cyclotomic convolution over $S_{648}$ via single-prime
//! 50-bit Crandall AVX-512IFMA NTT (`p0 = 2^50 - 4287`, exact up to `±5.63e14`, with automatic
//! 2-prime `p0 * p1 ≈ 2^100` fallback for pathological witnesses where `max(|w_1|) > 25,000`).

use talon_math::arch::avx512::Avx512IfmaToken;
use talon_math::config::{num_threads, par_map_range};
use talon_math::ring::ifma_ntt::ifma_p_to_centered_i64;
use talon_math::ring::s648::{
    Challenge162Signed, IFMA_S648_P0, IFMA_S648_P1, IfmaNttPlan648, S648_D, S648_N81,
    crt_s648_ifma2_i64,
};

pub(crate) fn pow_mod_u64(b: u64, mut e: u64, p: u64) -> u64 {
    let mut a = 1u128;
    let mut base = (b % p) as u128;
    let pm = p as u128;
    while e > 0 {
        if e & 1 == 1 {
            a = (a * base) % pm;
        }
        base = (base * base) % pm;
        e >>= 1;
    }
    a as u64
}

/// Exact 648-point cyclotomic convolution engine over $S_{648}$ powered by 50-bit Crandall IFMA NTTs.
pub struct ExactS648Mul64 {
    pub p0: IfmaNttPlan648,
    p1: IfmaNttPlan648,
    inv_p0_mod_p1: u64,
}

impl ExactS648Mul64 {
    pub fn new() -> Self {
        let p0 = IfmaNttPlan648::new_p0();
        let p1 = IfmaNttPlan648::new_p1();
        let inv_p0_mod_p1 =
            pow_mod_u64(IFMA_S648_P0 % IFMA_S648_P1, IFMA_S648_P1 - 2, IFMA_S648_P1);
        Self {
            p0,
            p1,
            inv_p0_mod_p1,
        }
    }

    /// Compute exact `A_1[ps] * w_1` across ALL `NP` primes and `KAPPA_S` rows in one pass:
    /// computes `w_ntt = p0.forward_i64(&w1[rho])` ONCE across all `NP` primes (`3x–6x` fewer NTTs!),
    /// with zero-reduction deferred AVX-512IFMA MACs.
    /// Automatically switches to exact 2-prime CRT (`p0 * p1 ≈ 2^100`) if `max(|w1|) > 25,000`.
    pub fn dot_ajtai_all_primes<const KAPPA_S: usize, const NP: usize>(
        &self,
        a_coeffs: &[Vec<[i16; S648_D]>; NP],
        w1: &[[i64; S648_D]],
        r_s: usize,
    ) -> [[[i64; S648_D]; KAPPA_S]; NP] {
        // Unconditional single-prime capacity: `972 * r_s * 9720 * 25000 <= 4.84e14 < p0 / 2 = 5.63e14`
        // for all `r_s <= 2048` (scale dynamically if `r_s > 2048`).
        let max_safe = (500_000_000_000_000i64 / (972i64 * 9720i64 * (r_s as i64).max(1))).max(1);
        let fits_single = w1
            .iter()
            .take(r_s)
            .all(|row| row.iter().all(|&v| v.abs() <= max_safe));

        let n_chunks = num_threads().min(r_s).max(1);
        let chunk_sz = r_s.div_ceil(n_chunks);
        let ifma = Avx512IfmaToken::try_new();

        let dot_one_prime = |plan: &IfmaNttPlan648| -> [[[u64; S648_D]; KAPPA_S]; NP] {
            let partials: Vec<[[[[u64; 8]; S648_N81]; KAPPA_S]; NP]> =
                par_map_range(n_chunks, |ci| {
                    let start = ci * chunk_sz;
                    let end = (start + chunk_sz).min(r_s);
                    let mut lo = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
                    let mut hi = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
                    for rho in start..end {
                        let w_ntt = plan.forward_i64(&w1[rho]);
                        for ps in 0..NP {
                            for k in 0..KAPPA_S {
                                let a_ntt = plan.forward_i16(&a_coeffs[ps][rho * KAPPA_S + k]);
                                if let Some(tok) = ifma {
                                    tok.ifma_s648_mac_deferred(
                                        &mut lo[ps][k],
                                        &mut hi[ps][k],
                                        &a_ntt,
                                        &w_ntt,
                                    );
                                } else {
                                    IfmaNttPlan648::mac_deferred(
                                        &mut lo[ps][k],
                                        &mut hi[ps][k],
                                        &a_ntt,
                                        &w_ntt,
                                    );
                                }
                            }
                        }
                    }
                    let mut red = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
                    for ps in 0..NP {
                        for k in 0..KAPPA_S {
                            if let Some(tok) = ifma {
                                tok.ifma_s648_reduce_acc(
                                    &lo[ps][k],
                                    &hi[ps][k],
                                    plan,
                                    &mut red[ps][k],
                                );
                            } else {
                                red[ps][k] = plan.reduce_acc_to_ntt(&lo[ps][k], &hi[ps][k]);
                            }
                        }
                    }
                    red
                });

            let p = plan.p;
            let mut tot = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
            for part in partials {
                for ps in 0..NP {
                    for k in 0..KAPPA_S {
                        for i in 0..S648_N81 {
                            for l in 0..8 {
                                let s = tot[ps][k][i][l] + part[ps][k][i][l];
                                tot[ps][k][i][l] = if s >= p { s - p } else { s };
                            }
                        }
                    }
                }
            }
            let mut out = [[[0u64; S648_D]; KAPPA_S]; NP];
            for ps in 0..NP {
                for k in 0..KAPPA_S {
                    out[ps][k] = plan.inverse_u64(&tot[ps][k]);
                }
            }
            out
        };

        let r0 = dot_one_prime(&self.p0);
        if fits_single {
            let mut out = [[[0i64; S648_D]; KAPPA_S]; NP];
            for ps in 0..NP {
                for k in 0..KAPPA_S {
                    for c in 0..S648_D {
                        out[ps][k][c] = ifma_p_to_centered_i64(r0[ps][k][c], self.p0.p);
                    }
                }
            }
            return out;
        }
        let r1 = dot_one_prime(&self.p1);
        let mut out = [[[0i64; S648_D]; KAPPA_S]; NP];
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                for c in 0..S648_D {
                    out[ps][k][c] =
                        crt_s648_ifma2_i64(r0[ps][k][c], r1[ps][k][c], self.inv_p0_mod_p1);
                }
            }
        }
        out
    }

    /// Unified `(KAPPA_S, NP)` exact `T_1 * c_1` dot product over $S_{648}$:
    /// computes `c_ntt = p0.forward_i16(&cs[j].to_s648_i16())` ONCE across ALL `NP * KAPPA_S` channels
    /// (`6x–12x` fewer challenge NTTs!) with zero-reduction deferred AVX-512IFMA MACs.
    /// Always exact in single prime `p0` (`|T_1 * c_1| <= 1.6e9 << p0 / 2 = 5.63e14`).
    pub fn dot_t_challenges_kp<const KAPPA_S: usize, const NP: usize>(
        &self,
        t_cols: &[[[[i16; S648_D]; KAPPA_S]; NP]],
        cs: &[Challenge162Signed],
    ) -> [[[i64; S648_D]; KAPPA_S]; NP] {
        let m_s = t_cols.len();
        let n_chunks = num_threads().min(m_s).max(1);
        let chunk_sz = m_s.div_ceil(n_chunks);
        let ifma = Avx512IfmaToken::try_new();
        let plan = &self.p0;

        let partials: Vec<[[[[u64; 8]; S648_N81]; KAPPA_S]; NP]> = par_map_range(n_chunks, |ci| {
            let start = ci * chunk_sz;
            let end = (start + chunk_sz).min(m_s);
            let mut lo = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
            let mut hi = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
            for j in start..end {
                let c_poly = cs[j].to_s648_i16();
                let c_ntt = plan.forward_i16(&c_poly);
                for ps in 0..NP {
                    for k in 0..KAPPA_S {
                        let t_ntt = plan.forward_i16(&t_cols[j][ps][k]);
                        if let Some(tok) = ifma {
                            tok.ifma_s648_mac_deferred(
                                &mut lo[ps][k],
                                &mut hi[ps][k],
                                &t_ntt,
                                &c_ntt,
                            );
                        } else {
                            IfmaNttPlan648::mac_deferred(
                                &mut lo[ps][k],
                                &mut hi[ps][k],
                                &t_ntt,
                                &c_ntt,
                            );
                        }
                    }
                }
            }
            let mut red = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
            for ps in 0..NP {
                for k in 0..KAPPA_S {
                    if let Some(tok) = ifma {
                        tok.ifma_s648_reduce_acc(&lo[ps][k], &hi[ps][k], plan, &mut red[ps][k]);
                    } else {
                        red[ps][k] = plan.reduce_acc_to_ntt(&lo[ps][k], &hi[ps][k]);
                    }
                }
            }
            red
        });

        let p = plan.p;
        let mut tot = [[[[0u64; 8]; S648_N81]; KAPPA_S]; NP];
        for part in partials {
            for ps in 0..NP {
                for k in 0..KAPPA_S {
                    for i in 0..S648_N81 {
                        for l in 0..8 {
                            let s = tot[ps][k][i][l] + part[ps][k][i][l];
                            tot[ps][k][i][l] = if s >= p { s - p } else { s };
                        }
                    }
                }
            }
        }
        let mut out = [[[0i64; S648_D]; KAPPA_S]; NP];
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                let raw = plan.inverse_u64(&tot[ps][k]);
                for c in 0..S648_D {
                    out[ps][k][c] = ifma_p_to_centered_i64(raw[c], p);
                }
            }
        }
        out
    }
}

impl Default for ExactS648Mul64 {
    fn default() -> Self {
        Self::new()
    }
}
