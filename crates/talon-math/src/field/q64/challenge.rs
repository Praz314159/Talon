//! Admissible weight-32 ternary challenge set `Challenge128` ($|\mathcal{C}_{128}| > 2^{131}$, $T = 12$).

use super::arith::*;
use crate::transcript::{Shake256, Transcript};
use std::sync::OnceLock;

// =============================================================================
// 5. Admissible Weight-32 Ternary Challenge Set `C_128` (`|C_128| > 2^131`, `T = 12`)
// =============================================================================

/// Deterministic draw limit $L$ per challenge in `Challenge128::sample_vec`, ensuring strict
/// polynomial-time verification (acceptance rate $\approx 15\% \implies (1 - 0.10)^{2048} < 2^{-310}$).
pub const CHALLENGE128_MAX_DRAWS: usize = 2048;

/// Certified fixed-point scale $\Delta = 2^{24}$ for quarter-wave 256th-root cosine tables.
pub(crate) const COS_SCALE_BITS: u32 = 24;

/// Exact quarter-wave cosine table $\mathrm{round}(2^{24}\cos(m\pi/128))$ for $m \in \{0,\dots,64\}$,
/// computed via 100-digit Machin-$\pi$ Taylor series (max rounding error $0.4989 < 1/2$, zero `libm`).
pub(crate) const COS_Q1_256_SCALE24: [i32; 65] = [
    16777216, 16772163, 16757007, 16731757, 16696429, 16651044, 16595628, 16530216, 16454846,
    16369565, 16274424, 16169479, 16054795, 15930439, 15796488, 15653022, 15500126, 15337895,
    15166424, 14985817, 14796184, 14597637, 14390298, 14174291, 13949745, 13716797, 13475586,
    13226258, 12968963, 12703856, 12431097, 12150850, 11863283, 11568571, 11266890, 10958422,
    10643353, 10321873, 9994176, 9660458, 9320922, 8975771, 8625213, 8269459, 7908725, 7543226,
    7173184, 6798821, 6420363, 6038037, 5652074, 5262706, 4870169, 4474698, 4076531, 3675909,
    3273072, 2868265, 2461729, 2053710, 1644455, 1234209, 823219, 411733, 0,
];

/// Exact fixed-point $\mathrm{round}(2^{24}\cos(m\pi/128))$ for any $m \pmod{256}$ (zero `libm`).
#[inline]
pub(crate) const fn cos_256_scale24(m: usize) -> i32 {
    let idx = m & 255;
    if idx <= 64 {
        COS_Q1_256_SCALE24[idx]
    } else if idx <= 128 {
        -COS_Q1_256_SCALE24[128 - idx]
    } else if idx <= 192 {
        -COS_Q1_256_SCALE24[idx - 128]
    } else {
        COS_Q1_256_SCALE24[256 - idx]
    }
}

/// Exact fixed-point $\mathrm{round}(2^{24}\sin(m\pi/128))$ for any $m \pmod{256}$ (zero `libm`).
#[inline]
pub(crate) const fn sin_256_scale24(m: usize) -> i32 {
    cos_256_scale24((m + 192) & 255)
}

/// Exact `(2^131, 12)`-admissible ternary polynomial in `C_128` (Lemma 2.3):
/// weight 32 in `{-1, 0, +1}^128` with certified integer negacyclic operator norm `||M_c||_op <= 12`.
#[derive(Clone, Debug)]
pub struct Challenge128 {
    pub nz_idx: [u8; 32],
    pub nz_sgn: [i8; 32],
}

struct TrigTable128 {
    /// Transposed integer fixed-point `cos_t[idx][k]` and `sin_t[idx][k]` ($\Delta = 2^{24}$,
    /// error $\le 1/2$ ULP, zero `libm`) for contiguous 16-wide AVX-512 / scalar accumulation.
    cos_t: [[i32; 64]; 128],
    sin_t: [[i32; 64]; 128],
}

fn trig_table_128() -> &'static TrigTable128 {
    static TBL: OnceLock<TrigTable128> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut cos_t = [[0i32; 64]; 128];
        let mut sin_t = [[0i32; 64]; 128];
        for j in 0..128usize {
            for k in 0..64usize {
                let m = ((2 * k + 1) * j) & 255;
                cos_t[j][k] = cos_256_scale24(m);
                sin_t[j][k] = sin_256_scale24(m);
            }
        }
        TrigTable128 { cos_t, sin_t }
    })
}

#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn trig_table_128_tables() -> (&'static [[i32; 64]; 128], &'static [[i32; 64]; 128]) {
    let tbl = trig_table_128();
    (&tbl.cos_t, &tbl.sin_t)
}

impl Challenge128 {
    /// Negacyclic operator norm `max_{k in [64]} |c(e^{i pi (2k+1)/128})|` evaluated from the
    /// deterministic fixed-point integer table (diagnostic helper; use `operator_norm_le_12` for checks).
    pub fn operator_norm(&self) -> f64 {
        let tbl = trig_table_128();
        let mut re = [0i32; 64];
        let mut im = [0i32; 64];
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
        let mut max_sq = 0u64;
        for k in 0..64 {
            let r = re[k].unsigned_abs() as u64;
            let i = im[k].unsigned_abs() as u64;
            let mag_sq = r * r + i * i;
            if mag_sq > max_sq {
                max_sq = mag_sq;
            }
        }
        (max_sq as f64).sqrt() / ((1u64 << COS_SCALE_BITS) as f64)
    }

    /// Certified integer-only `||M_c||_op <= 12` predicate (HIGH-8, zero `f64`/`libm`, 100% bit-exact
    /// across all CPUs/OSes and 16-wide AVX-512F on x86_64).
    ///
    /// Because $|C_{j,k} - 2^{24}\cos\theta| \le 1$ and $\|c\|_1 = 32$, each frequency satisfies
    /// $|2^{24}\operatorname{Re}(c) - R_k| \le 32$ and $|2^{24}\operatorname{Im}(c) - I_k| \le 32$,
    /// so checking $(|R_k| + 32)^2 + (|I_k| + 32)^2 \le 144 \cdot 2^{48}$ in exact `u64`
    /// mathematically guarantees true real $\|M_c\|_{\mathrm{op}} \le 12.0$ with zero rounding slip.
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
        Self::operator_norm_le_12_scalar(&self.nz_idx, &self.nz_sgn, &tbl.cos_t, &tbl.sin_t)
    }

    /// Portable integer-only reference implementation of `operator_norm_le_12`.
    #[inline]
    pub(crate) fn operator_norm_le_12_scalar(
        nz_idx: &[u8; 32],
        nz_sgn: &[i8; 32],
        cos_t: &[[i32; 64]; 128],
        sin_t: &[[i32; 64]; 128],
    ) -> bool {
        const ERR_RAD: u64 = 32;
        const LIM_SQ: u64 = 144u64 << (2 * COS_SCALE_BITS);
        let mut re = [0i32; 64];
        let mut im = [0i32; 64];
        for t in 0..32 {
            let idx = nz_idx[t] as usize;
            let ct = &cos_t[idx];
            let st = &sin_t[idx];
            if nz_sgn[t] > 0 {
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
            let r_hi = (re[k].unsigned_abs() as u64) + ERR_RAD;
            let i_hi = (im[k].unsigned_abs() as u64) + ERR_RAD;
            if r_hi * r_hi + i_hi * i_hi > LIM_SQ {
                return false;
            }
        }
        true
    }

    /// Fallible variant of `sample_vec` enforcing the deterministic draw cap `CHALLENGE128_MAX_DRAWS`.
    pub fn try_sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Option<Vec<Self>> {
        let seed = tr.challenge_seed(label);
        let sample_one = |i: usize| -> Option<Self> {
            let mut xof = Shake256::from_seed_domain(&seed, 0xC128_0000 + i as u64);
            for _ in 0..CHALLENGE128_MAX_DRAWS {
                // Unbiased Fisher-Yates partial shuffle for 32 distinct indices in 0..128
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
                    return Some(cand);
                }
            }
            None
        };
        let raw: Vec<Option<Self>> = if count >= 32 && crate::config::num_threads() > 1 {
            crate::config::par_map_range(count, sample_one)
        } else {
            (0..count).map(sample_one).collect()
        };
        raw.into_iter().collect()
    }

    pub fn sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Self> {
        Self::try_sample_vec(tr, label, count)
            .expect("Challenge128 rejection sampling exceeded CHALLENGE128_MAX_DRAWS")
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
