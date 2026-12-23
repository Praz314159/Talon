//! Admissible weight-32 ternary challenge set `Challenge128` ($|\mathcal{C}_{128}| > 2^{131}$, $T = 12$).

use super::arith::*;
use crate::transcript::{Shake256, Transcript};
use std::sync::OnceLock;

// =============================================================================
// 5. Admissible Weight-32 Ternary Challenge Set `C_128` (`|C_128| > 2^131`, `T = 12`)
// =============================================================================

/// Exact `(2^131, 12)`-admissible ternary polynomial in `C_128` (Lemma 2.3):
/// weight 32 in `{-1, 0, +1}^128` with negacyclic operator norm `||M_c||_op <= 12`.
#[derive(Clone, Debug)]
pub struct Challenge128 {
    pub nz_idx: [u8; 32],
    pub nz_sgn: [i8; 32],
}

struct TrigTable128 {
    /// Transposed `cos_t[idx][k]` and `sin_t[idx][k]` for contiguous 8-wide AVX-512 accumulation.
    cos_t: [[f64; 64]; 128],
    sin_t: [[f64; 64]; 128],
}

fn trig_table_128() -> &'static TrigTable128 {
    static TBL: OnceLock<TrigTable128> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut cos_t = [[0.0f64; 64]; 128];
        let mut sin_t = [[0.0f64; 64]; 128];
        for k in 0..64 {
            let theta = std::f64::consts::PI * (2 * k + 1) as f64 / 128.0;
            for j in 0..128 {
                let ang = theta * (j as f64);
                cos_t[j][k] = ang.cos();
                sin_t[j][k] = ang.sin();
            }
        }
        TrigTable128 { cos_t, sin_t }
    })
}

impl Challenge128 {
    /// Exact negacyclic operator norm `max_{k in [128]} |c(e^{i pi (2k+1)/128})|` using L1-cached trig table.
    pub fn operator_norm(&self) -> f64 {
        let tbl = trig_table_128();
        let mut re = [0.0f64; 64];
        let mut im = [0.0f64; 64];
        for t in 0..32 {
            let idx = self.nz_idx[t] as usize;
            let ct = &tbl.cos_t[idx];
            let st = &tbl.sin_t[idx];
            if self.nz_sgn[t] > 0 {
                for k in 0..64 {
                    re[k] += ct[k];
                    im[k] += st[k];
                }
            } else {
                for k in 0..64 {
                    re[k] -= ct[k];
                    im[k] -= st[k];
                }
            }
        }
        let mut max_sq = 0.0f64;
        for k in 0..64 {
            let mag_sq = re[k] * re[k] + im[k] * im[k];
            if mag_sq > max_sq {
                max_sq = mag_sq;
            }
        }
        max_sq.sqrt()
    }

    /// Exact bit-identical `operator_norm() <= 12.0` predicate (8-wide AVX-512 on x86_64!).
    #[inline]
    pub fn operator_norm_le_12(&self) -> bool {
        let tbl = trig_table_128();
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            return unsafe {
                crate::arch::avx512::x86::c128_op_norm_le_12_avx512(
                    &self.nz_idx,
                    &self.nz_sgn,
                    &tbl.cos_t,
                    &tbl.sin_t,
                )
            };
        }
        let mut re = [0.0f64; 64];
        let mut im = [0.0f64; 64];
        for t in 0..32 {
            let idx = self.nz_idx[t] as usize;
            let ct = &tbl.cos_t[idx];
            let st = &tbl.sin_t[idx];
            if self.nz_sgn[t] > 0 {
                for k in 0..64 {
                    re[k] += ct[k];
                    im[k] += st[k];
                }
            } else {
                for k in 0..64 {
                    re[k] -= ct[k];
                    im[k] -= st[k];
                }
            }
        }
        for k in 0..64 {
            if re[k] * re[k] + im[k] * im[k] > 144.0 {
                return false;
            }
        }
        true
    }

    pub fn sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Self> {
        let seed = tr.challenge_seed(label);
        let sample_one = |i: usize| -> Self {
            let mut xof = Shake256::from_seed_domain(&seed, 0xC128_0000 + i as u64);
            loop {
                // Fisher-Yates partial shuffle for 32 distinct indices in 0..128
                let mut pool = [0u8; 128];
                for idx in 0..128 {
                    pool[idx] = idx as u8;
                }
                let mut nz_idx = [0u8; 32];
                let mut nz_sgn = [0i8; 32];
                let sgn_bits = xof.squeeze_u64();
                for t in 0..32 {
                    let rem = (128 - t) as u64;
                    let lim = (u64::MAX / rem) * rem;
                    let r = loop {
                        let x = xof.squeeze_u64();
                        if x < lim {
                            break (x % rem) as usize;
                        }
                    };
                    pool.swap(t, t + r);
                    nz_idx[t] = pool[t];
                    nz_sgn[t] = if ((sgn_bits >> t) & 1) == 0 { 1 } else { -1 };
                }
                let cand = Self { nz_idx, nz_sgn };
                if cand.operator_norm_le_12() {
                    break cand;
                }
            }
        };
        if count >= 32 && crate::config::num_threads() > 1 {
            crate::config::par_map_range(count, sample_one)
        } else {
            (0..count).map(sample_one).collect()
        }
    }

    /// Sparse negacyclic integer MAC: `dst += c * y mod (Y^128 + 1)` in ONLY 32 additions/subtractions!
    #[inline]
    pub fn mac_i64(&self, dst: &mut [i64; R128_D], y: &[i64]) {
        debug_assert_eq!(y.len(), R128_D);
        for t in 0..32 {
            let shift = self.nz_idx[t] as usize;
            let split = R128_D - shift;
            if self.nz_sgn[t] > 0 {
                for k in 0..split {
                    dst[k + shift] += y[k];
                }
                for k in split..R128_D {
                    dst[k - split] -= y[k];
                }
            } else {
                for k in 0..split {
                    dst[k + shift] -= y[k];
                }
                for k in split..R128_D {
                    dst[k - split] += y[k];
                }
            }
        }
    }

    /// Sparse negacyclic integer MAC with a single monomial `Y^{pos}`:
    /// `dst += c * Y^{pos} mod (Y^128 + 1)` in 32 integer additions/subtractions.
    #[inline]
    pub fn mac_monomial_i64(&self, dst: &mut [i64; R128_D], pos: usize) {
        debug_assert!(pos < R128_D);
        for t in 0..32 {
            let sum = pos + (self.nz_idx[t] as usize);
            let sgn = self.nz_sgn[t] as i64;
            if sum < R128_D {
                dst[sum] += sgn;
            } else {
                dst[sum - R128_D] -= sgn;
            }
        }
    }

    /// Sparse negacyclic MAC over `F_q`: `dst += c * y mod (Y^128 + 1, q)`.
    #[inline]
    pub fn mac_q64(&self, dst: &mut [u64; R128_D], y: &[u64]) {
        debug_assert_eq!(y.len(), R128_D);
        for t in 0..32 {
            let shift = self.nz_idx[t] as usize;
            let split = R128_D - shift;
            if self.nz_sgn[t] > 0 {
                for k in 0..split {
                    dst[k + shift] = q_add(dst[k + shift], y[k]);
                }
                for k in split..R128_D {
                    dst[k - split] = q_sub(dst[k - split], y[k]);
                }
            } else {
                for k in 0..split {
                    dst[k + shift] = q_sub(dst[k + shift], y[k]);
                }
                for k in split..R128_D {
                    dst[k - split] = q_add(dst[k - split], y[k]);
                }
            }
        }
    }

    /// Sparse negacyclic adjoint over `F_{q^2}`: computes `out[j] = sum_k alpha[k] * (c * Y^j)_k`.
    /// Note: `<alpha, c * x> == <out, x>` for every `x in F_{q^2}^128`!
    #[inline]
    pub fn mul_adjoint_q64_ext(&self, alpha: &[Q64Ext]) -> [Q64Ext; R128_D] {
        debug_assert_eq!(alpha.len(), R128_D);
        let mut out = [Q64Ext::ZERO; R128_D];
        for t in 0..32 {
            let shift = self.nz_idx[t] as usize;
            let split = R128_D - shift;
            if self.nz_sgn[t] > 0 {
                for j in 0..split {
                    out[j] = out[j].add(alpha[j + shift]);
                }
                for j in split..R128_D {
                    out[j] = out[j].sub(alpha[j - split]);
                }
            } else {
                for j in 0..split {
                    out[j] = out[j].sub(alpha[j + shift]);
                }
                for j in split..R128_D {
                    out[j] = out[j].add(alpha[j - split]);
                }
            }
        }
        out
    }

    /// Sparse negacyclic forward multiply over `F_{q^2}`: `out = c * x mod (Y^128 + 1)`.
    #[inline]
    pub fn mul_q64_ext(&self, x: &[Q64Ext]) -> [Q64Ext; R128_D] {
        debug_assert_eq!(x.len(), R128_D);
        let mut out = [Q64Ext::ZERO; R128_D];
        for t in 0..32 {
            let shift = self.nz_idx[t] as usize;
            let split = R128_D - shift;
            if self.nz_sgn[t] > 0 {
                for k in 0..split {
                    out[k + shift] = out[k + shift].add(x[k]);
                }
                for k in split..R128_D {
                    out[k - split] = out[k - split].sub(x[k]);
                }
            } else {
                for k in 0..split {
                    out[k + shift] = out[k + shift].sub(x[k]);
                }
                for k in split..R128_D {
                    out[k - split] = out[k - split].add(x[k]);
                }
            }
        }
        out
    }
}

