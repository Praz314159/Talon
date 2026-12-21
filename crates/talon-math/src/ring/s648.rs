#![allow(unused_unsafe)]
//! **14-Bit RNS Exact 648-Point Cyclotomic NTT** over the superring
//! $S = \Z\[Y\] / (Y^{648} - Y^{324} + 1)$ (conductor $1944 = 2^3 \cdot 3^5$).
//!
//! Designed for Stage-1 of `Kestrel-Bin` v2:
//! - Three fully-splitting `< 2^{15}` primes $p_\ell \equiv 1 \pmod{1944}$:
//!   `P0 = 9721`, `P1 = 17497`, `P2 = 19441` ($q_1 = p_0 p_1 p_2 \approx 2^{41.59}$).
//! - Exact 648-slot cyclotomic transform (zero zero-padding!):
//!   - Levels 0–2 (`648 -> 2x324 -> 4x162 -> 8x81`) map 8 bits `(w[i + 81*k])_{k=0..7}`
//!     through a single 4 KiB L1-resident `256 x I16x8` lookup table (zero muls/adds!).
//!   - Levels 3–6 (`81 -> 27 -> 9 -> 3 -> 1`) run 4 in-register radix-3 stages across all
//!     8 blocks simultaneously in one `int16x8_t` NEON register (3-instruction Kyber `fqmul`
//!     + 3-instruction signed `barrett`).
//! - Exact $R^{(3)} = \Z\[X\]/(X^{162} + X^{81} + 1) \hookrightarrow S$ embedding via
//!   $X \mapsto -Y^4$: packs 4 elements of $\F_{2^{162}}$ into 1 element of $S$ with zero
//!   cross-talk under $R^{(3)}$-challenge multiplication.

use crate::field::f2_162::{F2_162, R162_D};
use crate::transcript::Transcript;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Runtime check for 512-bit AVX-512BW+VL+BMI2 support (32 signed `i16` lanes per register).
#[inline(always)]
pub fn has_avx512bw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Degree of the cyclotomic superring $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$.
pub const S648_D: usize = 648;
/// Number of size-81 blocks after Levels 0–2 (`648 = 8 * 81`).
pub const S648_N81: usize = 81;
/// Number of 14/15-bit RNS primes in Stage 1.
pub const S648_NUM_PRIMES: usize = 3;

/// Three fully-splitting `< 2^{15}` primes $p_\ell \equiv 1 \pmod{1944}$:
/// $q_1 = 9721 \cdot 17497 \cdot 19441 = 3{,}306{,}687{,}359{,}617 \approx 2^{41.59}$.
pub const S648_PRIMES: [i16; S648_NUM_PRIMES] = [9721, 17497, 19441];
/// Primitive 1944th roots of unity $\zeta_{1944} \pmod{p_\ell}$.
pub const S648_Z1944: [i64; S648_NUM_PRIMES] = [7086, 10958, 8488];
/// Signed Barrett multipliers `round(2^26 / p_l)` for 3-instruction NEON Barrett reduction.
pub const S648_VBAR: [i16; S648_NUM_PRIMES] = [6903, 3835, 3452];
/// Modular inverses `p_l^{-1} mod 2^16` (signed `i16`).
pub const S648_PINV: [i16; S648_NUM_PRIMES] = [-29623, -15383, 17681];
/// Weight of signed $R^{(3)}$ challenges ($\binom{162}{40} > 2^{130.9}$, injective mod 2!).
pub const S648_CHALLENGE_WEIGHT: usize = 40;

// =============================================================================
// 1. 8-wide signed 16-bit SIMD wrapper `I16x8` + 3-instruction `fqmul` & `barrett`
// =============================================================================

#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
#[repr(transparent)]
pub struct I16x8(pub int16x8_t);

#[cfg(not(target_arch = "aarch64"))]
#[derive(Copy, Clone)]
#[repr(align(16))]
pub struct I16x8(pub [i16; 8]);

impl Default for I16x8 {
    #[inline(always)]
    fn default() -> Self {
        Self::splat(0)
    }
}

impl I16x8 {
    #[inline(always)]
    pub fn splat(v: i16) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(vdupq_n_s16(v))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self([v; 8])
        }
    }

    #[inline(always)]
    pub fn from_array(a: [i16; 8]) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(vld1q_s16(a.as_ptr()))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self(a)
        }
    }

    #[inline(always)]
    pub fn to_array(self) -> [i16; 8] {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let mut out = [0i16; 8];
            vst1q_s16(out.as_mut_ptr(), self.0);
            out
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.0
        }
    }

    #[inline(always)]
    pub fn add(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(vaddq_s16(self.0, rhs.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                out[i] = self.0[i].wrapping_add(rhs.0[i]);
            }
            Self(out)
        }
    }

    #[inline(always)]
    pub fn sub(self, rhs: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Self(vsubq_s16(self.0, rhs.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                out[i] = self.0[i].wrapping_sub(rhs.0[i]);
            }
            Self(out)
        }
    }

    /// 3-instruction NEON signed Montgomery multiplication by precomputed `(b_mont, b_pinv)`:
    /// returns `r ≡ a * b (mod p)` with `|r| <= |p|/2 + |a|*|p|/2^{17} < p`.
    #[inline(always)]
    pub fn fqmul(self, b_mont: Self, b_pinv: Self, p_vec: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let t = vqdmulhq_s16(self.0, b_mont.0);
            let m = vmulq_s16(self.0, b_pinv.0);
            let u = vqdmulhq_s16(m, p_vec.0);
            Self(vhsubq_s16(t, u))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                let a = self.0[i] as i32;
                let bm = b_mont.0[i] as i32;
                let bp = b_pinv.0[i];
                let p = p_vec.0[i] as i32;
                let t = (2 * a * bm) >> 16;
                let m = self.0[i].wrapping_mul(bp) as i32;
                let u = (2 * m * p) >> 16;
                out[i] = ((t - u) >> 1) as i16;
            }
            Self(out)
        }
    }

    /// 3-instruction NEON signed Barrett reduction: maps any `i16` into `[-(p/2+3), +(p/2+3)]`.
    #[inline(always)]
    pub fn barrett(self, p_vec: Self, vbar_vec: Self) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let t = vqdmulhq_s16(self.0, vbar_vec.0);
            let q = vrshrq_n_s16::<11>(t);
            Self(vmlsq_s16(self.0, q, p_vec.0))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                let a = self.0[i] as i32;
                let vb = vbar_vec.0[i] as i32;
                let p = p_vec.0[i] as i32;
                let t = (2 * a * vb) >> 16;
                let q = (t + (1 << 10)) >> 11;
                out[i] = (a - q * p) as i16;
            }
            Self(out)
        }
    }
}

/// 8-wide signed 32-bit accumulator (`[int32x4_t; 2]` on NEON) for zero-reduction
/// 16-term `vmlal_s16` inner products (`a_i16 * b_i16 -> acc_i32`).
#[cfg(target_arch = "aarch64")]
#[derive(Copy, Clone)]
pub struct I32x8 {
    pub lo: int32x4_t,
    pub hi: int32x4_t,
}

#[cfg(not(target_arch = "aarch64"))]
#[derive(Copy, Clone, Default)]
pub struct I32x8(pub [i32; 8]);

impl I32x8 {
    #[inline(always)]
    pub fn zero() -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let z = vdupq_n_s32(0);
            Self { lo: z, hi: z }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self([0i32; 8])
        }
    }

    /// Accumulate `self += a * b` (8 signed 16x16 -> 32 MACs in 2 NEON `vmlal_s16` instructions!).
    #[inline(always)]
    pub fn mac_s16(&mut self, a: I16x8, b: I16x8) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            self.lo = vmlal_s16(self.lo, vget_low_s16(a.0), vget_low_s16(b.0));
            self.hi = vmlal_high_s16(self.hi, a.0, b.0);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..8 {
                self.0[i] += (a.0[i] as i32) * (b.0[i] as i32);
            }
        }
    }

    /// Reduce each 32-bit lane modulo `p` into a centered `I16x8` in `[-(p/2), +(p/2)]`.
    /// Uses 1-step signed Montgomery or exact scalar/vector Barrett (called only once per 16 rows!).
    #[inline(always)]
    pub fn reduce_mod_to_i16(self, p: i16) -> I16x8 {
        let p32 = p as i32;
        let half = p32 >> 1;
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let mut arr = [0i32; 8];
            vst1q_s32(arr.as_mut_ptr(), self.lo);
            vst1q_s32(arr.as_mut_ptr().add(4), self.hi);
            let mut out = [0i16; 8];
            for i in 0..8 {
                let mut r = arr[i] % p32;
                if r > half {
                    r -= p32;
                } else if r < -half {
                    r += p32;
                }
                out[i] = r as i16;
            }
            I16x8::from_array(out)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                let mut r = self.0[i] % p32;
                if r > half {
                    r -= p32;
                } else if r < -half {
                    r += p32;
                }
                out[i] = r as i16;
            }
            I16x8(out)
        }
    }

    /// Fast vectorized Montgomery-like reduction for `self` mod `p` into `I16x8` (`|r| < p`),
    /// returning `self * 2^{-16} mod p` (when `a` was pre-scaled by `2^{16} mod p`!).
    /// ZERO divisions — just 4 NEON instructions for all 8 lanes!!
    #[inline(always)]
    pub fn mont_reduce_to_i16(self, p_vec: I16x8, pinv_vec: I16x8) -> I16x8 {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            // t_lo = low 16 bits of each i32 lane
            let lo16 = vmovn_s32(self.lo);
            let hi16 = vmovn_s32(self.hi);
            let t_lo = vcombine_s16(lo16, hi16);
            // m = (t_lo * p_inv) mod 2^16
            let m = vmulq_s16(t_lo, pinv_vec.0);
            // (self - m * p) >> 16
            let mp_lo = vmull_s16(vget_low_s16(m), vget_low_s16(p_vec.0));
            let mp_hi = vmull_high_s16(m, p_vec.0);
            let d_lo = vsubq_s32(self.lo, mp_lo);
            let d_hi = vsubq_s32(self.hi, mp_hi);
            let r_lo = vshrn_n_s32::<16>(d_lo);
            let r_hi = vshrn_n_s32::<16>(d_hi);
            I16x8(vcombine_s16(r_lo, r_hi))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0i16; 8];
            for i in 0..8 {
                let t = self.0[i];
                let m = (t as i16).wrapping_mul(pinv_vec.0[i]) as i32;
                let p = p_vec.0[i] as i32;
                out[i] = ((t - m * p) >> 16) as i16;
            }
            I16x8(out)
        }
    }
}

// =============================================================================
// 2. Modular helper functions & precomputed Montgomery constants
// =============================================================================

#[inline]
fn pow_mod_i64(mut base: i64, mut exp: u64, p: i64) -> i64 {
    let mut acc = 1i64;
    base = base.rem_euclid(p);
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * base) % p;
        }
        base = (base * base) % p;
        exp >>= 1;
    }
    acc
}

#[inline]
fn inv_mod_i64(a: i64, p: i64) -> i64 {
    pow_mod_i64(a, (p - 2) as u64, p)
}

#[inline]
fn center_i16(a: i64, p: i64) -> i16 {
    let r = a.rem_euclid(p);
    if r > p / 2 {
        (r - p) as i16
    } else {
        r as i16
    }
}

#[derive(Copy, Clone, Default)]
pub struct MontPair16x8 {
    pub mont: I16x8,
    pub pinv: I16x8,
}

impl MontPair16x8 {
    fn from_vals(vals: [i64; 8], p: i16, pinv_scalar: i16) -> Self {
        let p64 = p as i64;
        let mut m = [0i16; 8];
        let mut pi = [0i16; 8];
        for lane in 0..8 {
            let bm = center_i16(vals[lane] * 65536, p64);
            m[lane] = bm;
            pi[lane] = bm.wrapping_mul(pinv_scalar);
        }
        Self {
            mont: I16x8::from_array(m),
            pinv: I16x8::from_array(pi),
        }
    }

    fn splat(val: i64, p: i16, pinv_scalar: i16) -> Self {
        Self::from_vals([val; 8], p, pinv_scalar)
    }
}

// =============================================================================
// 3. Exact 648-Point Cyclotomic NTT Engine for one prime `p_l`
// =============================================================================

/// Exact 648-point cyclotomic NTT for $S = \Z_{p}\[Y\]/(Y^{648} - Y^{324} + 1)$.
///
/// Coefficient layout in the NTT domain: `[I16x8; 81]` where slot `(idx, lane)`
/// (`idx in 0..81`, `lane in 0..8`) is the evaluation of $f(Y)$ at one of the
/// 648 primitive 1944th roots of unity.
pub struct S648PrimeNtt {
    pub p: i16,
    pub p_vec: I16x8,
    pub vbar_vec: I16x8,
    pub pinv_vec: I16x8,
    pub pinv_scalar: i16,

    /// L1-resident 4 KiB LUT for Levels 0–2 on binary inputs (`byte -> 8 block residues`)!
    /// Bit `k` (`0..8`) of `byte` is `w[i + 81 * k]`.
    pub lut8: [I16x8; 256],
    /// Pre-multiplied Stage-0 LUTs (`lut8 * r3_fwd_a1[0][0]` and `lut8 * r3_fwd_a2[0][0]`, centered in `[-p/2, p/2]`)!
    /// Eliminates 54 `fqmul`s (216 vector ops) and 162 stack load/stores per 4-way binary NTT!
    pub lut8_1: [I16x8; 256],
    pub lut8_2: [I16x8; 256],

    /// Primitive cube root $\omega_3 = \zeta_{1944}^{648} \pmod p$.
    pub w3: MontPair16x8,
    /// Inverse scaling `(1/81) * (1/8) * 2^{16}?` -> exact inverse scaling for 4 radix-3 + 3 radix-2/6 levels.
    pub inv_scale: MontPair16x8,
    /// Forward Levels 0–2 constants (for general non-binary `forward_i16`):
    pub fwd_w6: i64,
    pub fwd_l1: [i64; 2],
    pub fwd_l2: [i64; 4],
    /// Inverse Levels 2, 1, 0 constants:
    pub inv_l2: [i64; 4],
    pub inv_l1: [i64; 2],
    pub inv_w6: i64,
    pub inv_2w6m1: i64,

    /// Radix-3 forward twiddles for the 4 stages (`m = 27, 9, 3, 1`):
    /// Stage `s` has `3^s` sub-blocks, each with `(alpha, alpha^2)` across the 8 lanes.
    pub r3_fwd_a1: [Vec<MontPair16x8>; 4],
    pub r3_fwd_a2: [Vec<MontPair16x8>; 4],
    /// Fixed-size inline stage twiddles for zero-indirection unrolled Stages 1, 2, 3!
    pub r3_fwd_s1_a1: [MontPair16x8; 3],
    pub r3_fwd_s1_a2: [MontPair16x8; 3],
    pub r3_fwd_s2_a1: [MontPair16x8; 9],
    pub r3_fwd_s2_a2: [MontPair16x8; 9],
    pub r3_fwd_s3_a1: [MontPair16x8; 27],
    pub r3_fwd_s3_a2: [MontPair16x8; 27],
    /// Radix-3 inverse twiddles for the 4 stages (`m = 1, 3, 9, 27`):
    pub r3_inv_a1: [Vec<MontPair16x8>; 4],
    pub r3_inv_a2: [Vec<MontPair16x8>; 4],
}

impl S648PrimeNtt {
    pub fn new(prime_idx: usize) -> Self {
        let p = S648_PRIMES[prime_idx];
        let p64 = p as i64;
        let z1944 = S648_Z1944[prime_idx];
        let vbar = S648_VBAR[prime_idx];
        let pinv_scalar = S648_PINV[prime_idx];

        let p_vec = I16x8::splat(p);
        let vbar_vec = I16x8::splat(vbar);
        let pinv_vec = I16x8::splat(pinv_scalar);

        // Levels 0-2 splitting tree of Y^648 - Y^324 + 1:
        // Level 0: Y^648 - Y^324 + 1 = (Y^324 - z^324) * (Y^324 - z^{-324})
        //   Note z^324 = w6 satisfies w6^2 - w6 + 1 = 0, and z^{-324} = 1 - w6 = z^{1620}.
        //   Exponents e0 in {324, 1620} (mod 1944).
        let e0 = [324u64, 1620u64];
        let fwd_w6 = pow_mod_i64(z1944, 324, p64);
        let inv_w6 = inv_mod_i64(fwd_w6, p64);
        let inv_2w6m1 = inv_mod_i64((2 * fwd_w6 - 1).rem_euclid(p64), p64);

        // Level 1: Y^324 - z^e = (Y^162 - z^{e/2}) * (Y^162 + z^{e/2})
        //   Since -1 = z^{972}, exponents e1 = [162, 162+972, 810, 810+972] = [162, 1134, 810, 1782].
        let mut e1 = [0u64; 4];
        let mut fwd_l1 = [0i64; 2];
        let mut inv_l1 = [0i64; 2];
        for b in 0..2 {
            let half = e0[b] / 2;
            fwd_l1[b] = pow_mod_i64(z1944, half, p64);
            inv_l1[b] = inv_mod_i64(fwd_l1[b], p64);
            e1[2 * b] = half;
            e1[2 * b + 1] = (half + 972) % 1944;
        }

        // Level 2: Y^162 - z^e = (Y^81 - z^{e/2}) * (Y^81 + z^{e/2})
        //   Exponents e2 (length 8): each lane `l` ends with modulus `Y^81 - z^{e2[l]}`!
        let mut e2 = [0u64; 8];
        let mut fwd_l2 = [0i64; 4];
        let mut inv_l2 = [0i64; 4];
        for b in 0..4 {
            let half = e1[b] / 2;
            fwd_l2[b] = pow_mod_i64(z1944, half, p64);
            inv_l2[b] = inv_mod_i64(fwd_l2[b], p64);
            e2[2 * b] = half;
            e2[2 * b + 1] = (half + 972) % 1944;
        }

        // Build L1-resident 256-entry LUT for Levels 0-2 on 8 bits (w[i + 81*k], k=0..7):
        let mut lut8 = [I16x8::default(); 256];
        for byte in 0..256usize {
            let mut v = [0i64; 8];
            for k in 0..8 {
                v[k] = ((byte >> k) & 1) as i64;
            }
            // Level 0:
            let mut l0 = [0i64; 8];
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                let t = (fwd_w6 * b) % p64;
                l0[j] = (a + t) % p64;
                l0[j + 4] = (a + b - t).rem_euclid(p64);
            }
            // Level 1:
            let mut l1 = [0i64; 8];
            for blk in 0..2 {
                let zeta = fwd_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = (zeta * b) % p64;
                    l1[base + j] = (a + t) % p64;
                    l1[base + j + 2] = (a - t).rem_euclid(p64);
                }
            }
            // Level 2:
            let mut l2 = [0i16; 8];
            for blk in 0..4 {
                let zeta = fwd_l2[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = (zeta * b) % p64;
                l2[base] = center_i16(a + t, p64);
                l2[base + 1] = center_i16(a - t, p64);
            }
            lut8[byte] = I16x8::from_array(l2);
        }

        // Radix-3 splitting tree for each of the 8 lanes (Y^81 - z^{e2[lane]}):
        // Note: every e2[lane] is divisible by 81 (check: 324/4=81, (324/2+972)/2=567=7*81, etc.)!
        // At stage s (0..4), each sub-block has exponent E divisible by 3^{4-s},
        // and splits Y^{3m} - z^E into:
        //   Y^m - z^{E/3},  Y^m - w3 * z^{E/3},  Y^m - w3^2 * z^{E/3}
        // where w3 = z^{648} (so adding 648 and 1296 to E/3!).
        let w3_val = pow_mod_i64(z1944, 648, p64);
        let w3 = MontPair16x8::splat(w3_val, p, pinv_scalar);

        let mut exps: Vec<[u64; 8]> = vec![e2];
        let mut r3_fwd_a1: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_fwd_a2: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_inv_a1: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_inv_a2: [Vec<MontPair16x8>; 4] = Default::default();

        for s in 0..4 {
            let mut next_exps = Vec::with_capacity(exps.len() * 3);
            let mut fa1 = Vec::with_capacity(exps.len());
            let mut fa2 = Vec::with_capacity(exps.len());
            let mut ia1 = Vec::with_capacity(exps.len());
            let mut ia2 = Vec::with_capacity(exps.len());

            for e_blk in &exps {
                let mut a1_vals = [0i64; 8];
                let mut a2_vals = [0i64; 8];
                let mut ia1_vals = [0i64; 8];
                let mut ia2_vals = [0i64; 8];
                let mut c0 = [0u64; 8];
                let mut c1 = [0u64; 8];
                let mut c2 = [0u64; 8];

                for lane in 0..8 {
                    debug_assert_eq!(e_blk[lane] % 3, 0);
                    let e_third = e_blk[lane] / 3;
                    let alpha = pow_mod_i64(z1944, e_third, p64);
                    let alpha2 = (alpha * alpha) % p64;
                    let inv_a = inv_mod_i64(alpha, p64);
                    let inv_a2 = (inv_a * inv_a) % p64;
                    a1_vals[lane] = alpha;
                    a2_vals[lane] = alpha2;
                    ia1_vals[lane] = inv_a;
                    ia2_vals[lane] = inv_a2;
                    c0[lane] = e_third;
                    c1[lane] = (e_third + 648) % 1944;
                    c2[lane] = (e_third + 1296) % 1944;
                }
                fa1.push(MontPair16x8::from_vals(a1_vals, p, pinv_scalar));
                fa2.push(MontPair16x8::from_vals(a2_vals, p, pinv_scalar));
                ia1.push(MontPair16x8::from_vals(ia1_vals, p, pinv_scalar));
                ia2.push(MontPair16x8::from_vals(ia2_vals, p, pinv_scalar));
                next_exps.push(c0);
                next_exps.push(c1);
                next_exps.push(c2);
            }
            r3_fwd_a1[s] = fa1;
            r3_fwd_a2[s] = fa2;
            r3_inv_a1[s] = ia1;
            r3_inv_a2[s] = ia2;
            exps = next_exps;
        }

        // Build Stage-0 pre-multiplied LUTs (`lut8 * a1[0][0]` and `lut8 * a2[0][0]`, centered in `[-p/2, p/2]`)!
        let mut s0_a1 = [0i64; 8];
        let mut s0_a2 = [0i64; 8];
        for lane in 0..8 {
            let alpha = pow_mod_i64(z1944, e2[lane] / 3, p64);
            s0_a1[lane] = alpha;
            s0_a2[lane] = (alpha * alpha) % p64;
        }
        let mut lut8_1 = [I16x8::default(); 256];
        let mut lut8_2 = [I16x8::default(); 256];
        for byte in 0..256usize {
            let base = lut8[byte].to_array();
            let mut m1 = [0i16; 8];
            let mut m2 = [0i16; 8];
            for lane in 0..8 {
                m1[lane] = center_i16((base[lane] as i64) * s0_a1[lane], p64);
                m2[lane] = center_i16((base[lane] as i64) * s0_a2[lane], p64);
            }
            lut8_1[byte] = I16x8::from_array(m1);
            lut8_2[byte] = I16x8::from_array(m2);
        }

        let r3_fwd_s1_a1: [MontPair16x8; 3] = std::array::from_fn(|i| r3_fwd_a1[1][i]);
        let r3_fwd_s1_a2: [MontPair16x8; 3] = std::array::from_fn(|i| r3_fwd_a2[1][i]);
        let r3_fwd_s2_a1: [MontPair16x8; 9] = std::array::from_fn(|i| r3_fwd_a1[2][i]);
        let r3_fwd_s2_a2: [MontPair16x8; 9] = std::array::from_fn(|i| r3_fwd_a2[2][i]);
        let r3_fwd_s3_a1: [MontPair16x8; 27] = std::array::from_fn(|i| r3_fwd_a1[3][i]);
        let r3_fwd_s3_a2: [MontPair16x8; 27] = std::array::from_fn(|i| r3_fwd_a2[3][i]);

        // Inverse scaling: 4 radix-3 levels multiply by 3^4 = 81; Levels 2 & 1 multiply by 4;
        // total scalar factor = 324 (Level 0 uses exact inv_2w6m1!).
        let inv324 = inv_mod_i64(324, p64);
        let inv_scale = MontPair16x8::splat(inv324, p, pinv_scalar);

        Self {
            p,
            p_vec,
            vbar_vec,
            pinv_vec,
            pinv_scalar,
            lut8,
            lut8_1,
            lut8_2,
            w3,
            inv_scale,
            fwd_w6,
            fwd_l1,
            fwd_l2,
            inv_l2,
            inv_l1,
            inv_w6,
            inv_2w6m1,
            r3_fwd_a1,
            r3_fwd_a2,
            r3_fwd_s1_a1,
            r3_fwd_s1_a2,
            r3_fwd_s2_a1,
            r3_fwd_s2_a2,
            r3_fwd_s3_a1,
            r3_fwd_s3_a2,
            r3_inv_a1,
            r3_inv_a2,
        }
    }

    /// Run the 4 in-register radix-3 forward stages (`81 -> 27 -> 9 -> 3 -> 1`) on `buf`.
    /// Uses tight exact `i16` bounds: `p_0=9721` and `p_1=17497` need ZERO intermediate Barretts
    /// (only 3 at output), while `p_2=19441` needs only 1 intermediate Barrett on `t1 - t2`.
    #[inline(always)]
    fn radix3_forward_inplace(&self, buf: &mut [I16x8; S648_N81]) {
        let p_vec = self.p_vec;
        let vbar = self.vbar_vec;
        let w3_m = self.w3.mont;
        let w3_p = self.w3.pinv;
        let need_mid_barrett = self.p > 18000;

        let mut step = 27usize;
        for s in 0..4 {
            let n_blks = self.r3_fwd_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let a1 = self.r3_fwd_a1[s][blk];
                let a2 = self.r3_fwd_a2[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    let x0 = buf[i0];
                    let t1 = buf[i1].fqmul(a1.mont, a1.pinv, p_vec);
                    let t2 = buf[i2].fqmul(a2.mont, a2.pinv, p_vec);
                    let y0 = x0.add(t1).add(t2).barrett(p_vec, vbar);
                    let diff = if need_mid_barrett {
                        t1.sub(t2).barrett(p_vec, vbar)
                    } else {
                        t1.sub(t2)
                    };
                    let d = diff.fqmul(w3_m, w3_p, p_vec);
                    let y1 = x0.sub(t2).add(d).barrett(p_vec, vbar);
                    let y2 = x0.sub(t1).sub(d).barrett(p_vec, vbar);
                    buf[i0] = y0;
                    buf[i1] = y1;
                    buf[i2] = y2;
                }
            }
            step /= 3;
        }
    }

    /// Run the 4 in-register radix-3 inverse stages (`1 -> 3 -> 9 -> 27 -> 81`) on `buf`.
    #[inline(always)]
    fn radix3_inverse_inplace(&self, buf: &mut [I16x8; S648_N81]) {
        let p_vec = self.p_vec;
        let vbar = self.vbar_vec;
        let w3_m = self.w3.mont;
        let w3_p = self.w3.pinv;

        let mut step = 1usize;
        for s in (0..4).rev() {
            let n_blks = self.r3_inv_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let ia1 = self.r3_inv_a1[s][blk];
                let ia2 = self.r3_inv_a2[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    let y0 = buf[i0];
                    let y1 = buf[i1];
                    let y2 = buf[i2];
                    // 3*x0 = y0 + y1 + y2
                    let x0 = y0.add(y1).add(y2).barrett(p_vec, vbar);
                    // d = w3 * barrett(y1 - y2)
                    let diff = y1.sub(y2).barrett(p_vec, vbar);
                    let d = diff.fqmul(w3_m, w3_p, p_vec);
                    // 3*t1 = (y0 - y1) - d; 3*t2 = (y0 - y2) + d
                    let u1 = y0.sub(y1).barrett(p_vec, vbar).sub(d).barrett(p_vec, vbar);
                    let u2 = y0.sub(y2).barrett(p_vec, vbar).add(d).barrett(p_vec, vbar);
                    let x1 = u1.fqmul(ia1.mont, ia1.pinv, p_vec).barrett(p_vec, vbar);
                    let x2 = u2.fqmul(ia2.mont, ia2.pinv, p_vec).barrett(p_vec, vbar);
                    buf[i0] = x0;
                    buf[i1] = x1;
                    buf[i2] = x2;
                }
            }
            step *= 3;
        }
    }

    /// **Ultra-fast binary forward NTT:** takes 81 pre-packed bytes where bit `k` of `bytes[i]`
    /// is `w[i + 81 * k]`, runs Levels 0–2 via 81 L1-cache LUT loads, and runs Levels 3–6 in registers!
    #[inline]
    pub fn forward_bin_bytes(&self, bytes: &[u8; S648_N81]) -> [I16x8; S648_N81] {
        let mut buf = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            buf[i] = self.lut8[bytes[i] as usize];
        }
        self.radix3_forward_inplace(&mut buf);
        buf
    }

    /// General forward NTT for arbitrary centered `i16` coefficients in `[-p/2, p/2]`.
    pub fn forward_i16(&self, coeffs: &[i16; S648_D]) -> [I16x8; S648_N81] {
        let p64 = self.p as i64;
        let mut buf = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            // Gather 8 coefficients w[i + 81*k] and apply Levels 0, 1, 2
            let mut v = [0i64; 8];
            for k in 0..8 {
                v[k] = (coeffs[i + S648_N81 * k] as i64).rem_euclid(p64);
            }
            let mut l0 = [0i64; 8];
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                let t = (self.fwd_w6 * b) % p64;
                l0[j] = (a + t) % p64;
                l0[j + 4] = (a + b - t).rem_euclid(p64);
            }
            let mut l1 = [0i64; 8];
            for blk in 0..2 {
                let zeta = self.fwd_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = (zeta * b) % p64;
                    l1[base + j] = (a + t) % p64;
                    l1[base + j + 2] = (a - t).rem_euclid(p64);
                }
            }
            let mut l2 = [0i16; 8];
            for blk in 0..4 {
                let zeta = self.fwd_l2[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = (zeta * b) % p64;
                l2[base] = center_i16(a + t, p64);
                l2[base + 1] = center_i16(a - t, p64);
            }
            buf[i] = I16x8::from_array(l2);
        }
        self.radix3_forward_inplace(&mut buf);
        buf
    }

    /// Precompute a forward NTT polynomial scaled by `2^{16} mod p` (so `I32x8::mont_reduce_to_i16`
    /// recovers exact centered `A * w mod p` with ZERO divisions!).
    pub fn forward_i16_mont_scaled(&self, coeffs: &[i16; S648_D]) -> [I16x8; S648_N81] {
        let mut ntt = self.forward_i16(coeffs);
        let p64 = self.p as i64;
        for i in 0..S648_N81 {
            let a = ntt[i].to_array();
            let mut scaled = [0i16; 8];
            for lane in 0..8 {
                scaled[lane] = center_i16((a[lane] as i64) * 65536, p64);
            }
            ntt[i] = I16x8::from_array(scaled);
        }
        ntt
    }

    /// Exact inverse NTT returning centered coefficients in `[-p/2, p/2]`.
    pub fn inverse_i16(&self, ntt: &[I16x8; S648_N81]) -> [i16; S648_D] {
        let mut buf = *ntt;
        self.radix3_inverse_inplace(&mut buf);

        let p64 = self.p as i64;
        let inv324 = inv_mod_i64(324, p64);
        let mut out = [0i16; S648_D];
        for i in 0..S648_N81 {
            let arr = buf[i].to_array();
            // Inverse Level 2 (4 pairs, factor of 2 absorbed into inv324):
            let mut l1 = [0i64; 8];
            for blk in 0..4 {
                let iz = self.inv_l2[blk];
                let base = blk * 2;
                let u = arr[base] as i64;
                let v = arr[base + 1] as i64;
                l1[base] = (u + v).rem_euclid(p64);
                l1[base + 1] = ((u - v) * iz).rem_euclid(p64);
            }
            // Inverse Level 1 (2 blocks of 4, factor of 2 absorbed into inv324):
            let mut l0 = [0i64; 8];
            for blk in 0..2 {
                let iz = self.inv_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let u = l1[base + j];
                    let v = l1[base + j + 2];
                    l0[base + j] = (u + v).rem_euclid(p64);
                    l0[base + j + 2] = ((u - v) * iz).rem_euclid(p64);
                }
            }
            // Inverse Level 0: g+ = f0 + w6*f1, g- = f0 + (1-w6)*f1
            // => f1 = (2*w6 - 1)^{-1} * (g+ - g-), f0 = g+ - w6 * f1
            for j in 0..4 {
                let gp = l0[j];
                let gm = l0[j + 4];
                let f1 = ((gp - gm).rem_euclid(p64) * self.inv_2w6m1) % p64;
                let f0 = (gp - self.fwd_w6 * f1).rem_euclid(p64);
                out[i + S648_N81 * j] = center_i16(f0 * inv324, p64);
                out[i + S648_N81 * (j + 4)] = center_i16(f1 * inv324, p64);
            }
        }
        out
    }

    /// Exact pointwise multiplication of two NTT polynomials in `S_{p}`.
    #[inline]
    pub fn mul_ntt(&self, a: &[I16x8; S648_N81], b: &[I16x8; S648_N81]) -> [I16x8; S648_N81] {
        let p64 = self.p as i64;
        let mut out = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            let aa = a[i].to_array();
            let bb = b[i].to_array();
            let mut rr = [0i16; 8];
            for lane in 0..8 {
                rr[lane] = center_i16((aa[lane] as i64) * (bb[lane] as i64), p64);
            }
            out[i] = I16x8::from_array(rr);
        }
        out
    }

    // =========================================================================
    // 512-bit AVX-512BW 4-Way Lockstep Kernel (32 signed `i16` lanes / register)
    // =========================================================================
    // Packs 4 independent 8-lane polynomials into the 4 × 128-bit lanes of `__m512i`
    // (`[poly0(8), poly1(8), poly2(8), poly3(8)]`), achieving 4x SIMD throughput with
    // ZERO cross-lane shuffles in all 4 radix-3 stages and 64 MACs / 6 ops via `madd_epi16`!

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fqmul_avx512(a: __m512i, bm: __m512i, bp: __m512i, p_vec: __m512i) -> __m512i {
        unsafe {
        let t_hi = _mm512_mulhi_epi16(a, bm);
        let m = _mm512_mullo_epi16(a, bp);
        let u_hi = _mm512_mulhi_epi16(m, p_vec);
        _mm512_sub_epi16(t_hi, u_hi)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn barrett_avx512(
        a: __m512i,
        p_vec: __m512i,
        vbar_vec: __m512i,
        c512: __m512i,
    ) -> __m512i {
        unsafe {
            let t = _mm512_mulhi_epi16(a, vbar_vec);
            let q = _mm512_srai_epi16(_mm512_add_epi16(t, c512), 10);
            _mm512_sub_epi16(a, _mm512_mullo_epi16(q, p_vec))
        }
    }

    /// 3-instruction signed reduction `a - round(2*a / 2^15) * p` via `vpmulhrsw`:
    /// - For `p = 17497`, maps EVERY `a in [-32768, 32767]` to `|r| <= 10418` (`0.595 p`)!
    /// - For `p = 19441`, maps EVERY `|a| <= 22324` (`diff = t1 - t2`) to `|r| <= 11249`!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn barrett_hrsw2_avx512(a: __m512i, p_vec: __m512i, c2: __m512i) -> __m512i {
        unsafe {
            let q = _mm512_mulhrs_epi16(a, c2);
            _mm512_sub_epi16(a, _mm512_mullo_epi16(q, p_vec))
        }
    }

    /// Direct pointer-based 4-way aligned LUT gather into one `__m512i` (zero bounds checks,
    /// allows LLVM to fold `v1`/`v3` directly into memory-operand `vinserti128`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn pack4_lut_avx512(
        lut: *const I16x8,
        i0: u8,
        i1: u8,
        i2: u8,
        i3: u8,
    ) -> __m512i {
        unsafe {
            let v0 = _mm_load_si128(lut.add(i0 as usize) as *const __m128i);
            let v1 = _mm_load_si128(lut.add(i1 as usize) as *const __m128i);
            let v2 = _mm_load_si128(lut.add(i2 as usize) as *const __m128i);
            let v3 = _mm_load_si128(lut.add(i3 as usize) as *const __m128i);
            let lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
            let hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
        }
    }

    /// Center every slot of a `[__m512i; S648_N81]` via exact Barrett reduction before unpacking.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn barrett_slice_avx512(&self, buf: &mut [__m512i; S648_N81]) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            for i in 0..S648_N81 {
                buf[i] = Self::barrett_avx512(buf[i], p_vec, vbar_vec, c512);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn bcast_i16x8_avx512(v: I16x8) -> __m512i {
        unsafe {
        let v128 = _mm_loadu_si128(v.0.as_ptr() as *const __m128i);
        _mm512_broadcast_i32x4(v128)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn unpack4_i16x8_avx512(v: __m512i) -> [I16x8; 4] {
        unsafe {
        let mut raw = [0i16; 32];
        _mm512_storeu_si512(raw.as_mut_ptr() as *mut __m512i, v);
        let mut out = [I16x8::default(); 4];
        for lane in 0..4 {
            let mut a = [0i16; 8];
            a.copy_from_slice(&raw[lane * 8..(lane + 1) * 8]);
            out[lane] = I16x8(a);
        }
        out
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn mont_reduce_pair_avx512(
        acc_lo: __m512i,
        acc_hi: __m512i,
        p32: __m512i,
        pinv32: __m512i,
    ) -> __m512i {
        unsafe {
        let m_lo = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_mullo_epi32(acc_lo, pinv32), 16), 16);
        let m_hi = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_mullo_epi32(acc_hi, pinv32), 16), 16);
        let r_lo = _mm512_srai_epi32(_mm512_sub_epi32(acc_lo, _mm512_mullo_epi32(m_lo, p32)), 16);
        let r_hi = _mm512_srai_epi32(_mm512_sub_epi32(acc_hi, _mm512_mullo_epi32(m_hi, p32)), 16);
        _mm512_packs_epi32(r_lo, r_hi)
        }
    }

    /// **Ultra-optimized 4-way lockstep binary forward NTT (lazy Stage-3 output)** over AVX-512:
    /// - Fuses Levels 0–2 LUT loads directly with Stage 0 (`lut8`, `lut8_1`, `lut8_2`), eliminating
    ///   54 `fqmul`s (216 vector ops) and 162 stack load/stores per 4-way NTT!
    /// - Fully unrolled compile-time Stages 1 (`3x9`), 2 (`9x3`), 3 (`27x1`) with zero `Vec` indirection.
    /// - Prime-specialized lazy Barrett schedule with proven zero `i16` overflow:
    ///   - `p = 9721`:  **27 Barretts total** (ONLY `x0` in Stage 2; `|out| <= 31197`)!
    ///   - `p = 17497`: **243 3-insn `vpmulhrsw` Barretts** (0 in Stage 3; `|out| <= 32013`)!
    ///   - `p = 19441`: **243 exact Barretts + 81 3-insn `vpmulhrsw` mid-Barretts** (0 in Stage 0 mid, 0 in Stage 3 out; `|out| <= 32272`)!
    ///
    /// Safe to feed directly into 4-row / 4-col paired `madd_epi16` MACs (max `|acc - m*p| <= 1.88e9 < 2^31`)!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn forward_bin_bytes_4way_lazy_avx512(
        &self,
        b0: &[u8; S648_N81],
        b1: &[u8; S648_N81],
        b2: &[u8; S648_N81],
        b3: &[u8; S648_N81],
        buf: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);
            let w3_m = Self::bcast_i16x8_avx512(self.w3.mont);
            let w3_p = Self::bcast_i16x8_avx512(self.w3.pinv);
            let l0_ptr = self.lut8.as_ptr();
            let l1_ptr = self.lut8_1.as_ptr();
            let l2_ptr = self.lut8_2.as_ptr();

            if self.p == 17497 {
                // Stage 0 fused with lut8 / lut8_1 / lut8_2 (step = 27, 1 block): 0 a1/a2 fqmuls!
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                        p_vec,
                        c2,
                    );
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                        p_vec,
                        c2,
                    );
                    let y2 = Self::barrett_hrsw2_avx512(
                        _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                        p_vec,
                        c2,
                    );
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1 (step = 9, 3 blocks): 3-insn fast Barretts
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            c2,
                        );
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            c2,
                        );
                        let y2 = Self::barrett_hrsw2_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            c2,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2 (step = 3, 9 blocks): 3-insn fast Barretts
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            c2,
                        );
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            c2,
                        );
                        let y2 = Self::barrett_hrsw2_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            c2,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3 (step = 1, 27 blocks): ZERO output Barretts! (|y| <= 32013)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            } else if self.p == 9721 {
                // Stage 0 fused: ZERO Barretts! (|y| <= 15717)
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1: ZERO Barretts! (|y| <= 27771)
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                        let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2: ONLY 1 exact Barrett on `x0`! (27 Barretts total in entire NTT! |y| <= 18701)
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 = Self::barrett_avx512(*buf.get_unchecked(i0), p_vec, vbar_vec, c512);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                        let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3: ZERO Barretts! (|y| <= 31197)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            } else {
                // p = 19441:
                // Stage 0 fused: ZERO mid-Barrett! (|x0|,|t1|,|t2| <= 9720 -> |y_raw| <= 32035)
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = Self::barrett_avx512(
                        _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = Self::barrett_avx512(
                        _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    let y2 = Self::barrett_avx512(
                        _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1: 3-insn fast mid-Barrett on `t1 - t2` + exact output Barretts
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                        let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let y2 = Self::barrett_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2: 3-insn fast mid-Barrett + exact output Barretts
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                        let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let y2 = Self::barrett_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3: 3-insn fast mid-Barrett + ZERO output Barretts! (|y| <= 32272)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                    let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            }
        }
    }

    /// 4-way lockstep binary forward NTT over AVX-512 with centered `[-p/2, p/2]` output.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn forward_bin_bytes_4way_avx512(
        &self,
        b0: &[u8; S648_N81],
        b1: &[u8; S648_N81],
        b2: &[u8; S648_N81],
        b3: &[u8; S648_N81],
        buf: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            self.forward_bin_bytes_4way_lazy_avx512(b0, b1, b2, b3, buf);
            self.barrett_slice_avx512(buf);
        }
    }

    /// L1d-resident 4-row × 4-col paired `madd_epi16` Ajtai MAC (`kappa_S = 2`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_4rows_4cols_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 4],
        dst0: &mut [__m512i; S648_N81],
        dst1: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);
            let p32 = _mm512_set1_epi32(self.p as i32);
            let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);
            let fast_b = self.p == 17497;

            let a0_0 = &a_slice[rho_blk * 2];
            let a0_1 = &a_slice[(rho_blk + 1) * 2];
            let a0_2 = &a_slice[(rho_blk + 2) * 2];
            let a0_3 = &a_slice[(rho_blk + 3) * 2];
            let a1_0 = &a_slice[rho_blk * 2 + 1];
            let a1_1 = &a_slice[(rho_blk + 1) * 2 + 1];
            let a1_2 = &a_slice[(rho_blk + 2) * 2 + 1];
            let a1_3 = &a_slice[(rho_blk + 3) * 2 + 1];

            for i in 0..S648_N81 {
                let wr0 = *w_rows[0].get_unchecked(i);
                let wr1 = *w_rows[1].get_unchecked(i);
                let w01_lo = _mm512_unpacklo_epi16(wr0, wr1);
                let w01_hi = _mm512_unpackhi_epi16(wr0, wr1);

                let wr2 = *w_rows[2].get_unchecked(i);
                let wr3 = *w_rows[3].get_unchecked(i);
                let w23_lo = _mm512_unpacklo_epi16(wr2, wr3);
                let w23_hi = _mm512_unpackhi_epi16(wr2, wr3);

                let a0r0 = Self::bcast_i16x8_avx512(*a0_0.get_unchecked(i));
                let a0r1 = Self::bcast_i16x8_avx512(*a0_1.get_unchecked(i));
                let a0r2 = Self::bcast_i16x8_avx512(*a0_2.get_unchecked(i));
                let a0r3 = Self::bcast_i16x8_avx512(*a0_3.get_unchecked(i));
                let acc0_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a0r0, a0r1), w01_lo),
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a0r2, a0r3), w23_lo),
                );
                let acc0_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a0r0, a0r1), w01_hi),
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a0r2, a0r3), w23_hi),
                );

                let a1r0 = Self::bcast_i16x8_avx512(*a1_0.get_unchecked(i));
                let a1r1 = Self::bcast_i16x8_avx512(*a1_1.get_unchecked(i));
                let a1r2 = Self::bcast_i16x8_avx512(*a1_2.get_unchecked(i));
                let a1r3 = Self::bcast_i16x8_avx512(*a1_3.get_unchecked(i));
                let acc1_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a1r0, a1r1), w01_lo),
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a1r2, a1r3), w23_lo),
                );
                let acc1_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a1r0, a1r1), w01_hi),
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a1r2, a1r3), w23_hi),
                );

                let m0 = Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p32, pinv32);
                let m1 = Self::mont_reduce_pair_avx512(acc1_lo, acc1_hi, p32, pinv32);
                if fast_b {
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    let red1 = Self::barrett_hrsw2_avx512(m1, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        c2,
                    );
                    *dst1.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst1.get_unchecked(i), red1),
                        p_vec,
                        c2,
                    );
                } else {
                    let red0 = Self::barrett_avx512(m0, p_vec, vbar_vec, c512);
                    let red1 = Self::barrett_avx512(m1, p_vec, vbar_vec, c512);
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    *dst1.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst1.get_unchecked(i), red1),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                }
            }
        }
    }

    /// L1d-resident 4-row × 4-col paired `madd_epi16` Ajtai MAC (`kappa_S = 1`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_4rows_4cols_rank1_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 4],
        dst0: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);
            let p32 = _mm512_set1_epi32(self.p as i32);
            let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);
            let fast_b = self.p == 17497;

            let a0_0 = &a_slice[rho_blk];
            let a0_1 = &a_slice[rho_blk + 1];
            let a0_2 = &a_slice[rho_blk + 2];
            let a0_3 = &a_slice[rho_blk + 3];

            for i in 0..S648_N81 {
                let wr0 = *w_rows[0].get_unchecked(i);
                let wr1 = *w_rows[1].get_unchecked(i);
                let wr2 = *w_rows[2].get_unchecked(i);
                let wr3 = *w_rows[3].get_unchecked(i);

                let a0r0 = Self::bcast_i16x8_avx512(*a0_0.get_unchecked(i));
                let a0r1 = Self::bcast_i16x8_avx512(*a0_1.get_unchecked(i));
                let a0r2 = Self::bcast_i16x8_avx512(*a0_2.get_unchecked(i));
                let a0r3 = Self::bcast_i16x8_avx512(*a0_3.get_unchecked(i));

                let acc0_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(a0r0, a0r1),
                        _mm512_unpacklo_epi16(wr0, wr1),
                    ),
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(a0r2, a0r3),
                        _mm512_unpacklo_epi16(wr2, wr3),
                    ),
                );
                let acc0_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(a0r0, a0r1),
                        _mm512_unpackhi_epi16(wr0, wr1),
                    ),
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(a0r2, a0r3),
                        _mm512_unpackhi_epi16(wr2, wr3),
                    ),
                );

                let m0 = Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p32, pinv32);
                if fast_b {
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        c2,
                    );
                } else {
                    let red0 = Self::barrett_avx512(m0, p_vec, vbar_vec, c512);
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                }
            }
        }
    }

    /// L1d-resident `n_c <= 4` columns × 4 rows fold MAC (`p = 17497`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fold_mac_4cols_4rows_avx512(
        &self,
        c_ntts: &[[I16x8; S648_N81]],
        w_cols: &[[__m512i; S648_N81]],
        dst: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let n_c = c_ntts.len();
            debug_assert_eq!(n_c, w_cols.len());
            debug_assert!(n_c <= 4);
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);
            let p32 = _mm512_set1_epi32(self.p as i32);
            let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);
            let fast_b = self.p == 17497;

            if n_c == 4 {
                let c0_s = &c_ntts[0];
                let c1_s = &c_ntts[1];
                let c2_s = &c_ntts[2];
                let c3_s = &c_ntts[3];
                let w0_s = &w_cols[0];
                let w1_s = &w_cols[1];
                let w2_s = &w_cols[2];
                let w3_s = &w_cols[3];
                for i in 0..S648_N81 {
                    let c0 = Self::bcast_i16x8_avx512(*c0_s.get_unchecked(i));
                    let c1 = Self::bcast_i16x8_avx512(*c1_s.get_unchecked(i));
                    let c2v = Self::bcast_i16x8_avx512(*c2_s.get_unchecked(i));
                    let c3 = Self::bcast_i16x8_avx512(*c3_s.get_unchecked(i));
                    let w0 = *w0_s.get_unchecked(i);
                    let w1 = *w1_s.get_unchecked(i);
                    let w2 = *w2_s.get_unchecked(i);
                    let w3 = *w3_s.get_unchecked(i);
                    let acc_lo = _mm512_add_epi32(
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c0, c1),
                            _mm512_unpacklo_epi16(w0, w1),
                        ),
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c2v, c3),
                            _mm512_unpacklo_epi16(w2, w3),
                        ),
                    );
                    let acc_hi = _mm512_add_epi32(
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c0, c1),
                            _mm512_unpackhi_epi16(w0, w1),
                        ),
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c2v, c3),
                            _mm512_unpackhi_epi16(w2, w3),
                        ),
                    );
                    let m0 = Self::mont_reduce_pair_avx512(acc_lo, acc_hi, p32, pinv32);
                    if fast_b {
                        let red = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                        *dst.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(*dst.get_unchecked(i), red),
                            p_vec,
                            c2,
                        );
                    } else {
                        let red = Self::barrett_avx512(m0, p_vec, vbar_vec, c512);
                        *dst.get_unchecked_mut(i) = Self::barrett_avx512(
                            _mm512_add_epi16(*dst.get_unchecked(i), red),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                    }
                }
            } else {
                self.fold_mac_cols_4rows_avx512(c_ntts, w_cols, dst);
            }
        }
    }

    /// AVX-512 paired-row `madd_epi16` Ajtai MAC across 8 rows and 4 columns simultaneously!
    /// Accumulates `dst0 += sum_{r=0..8} a_slice[(rho_blk+r)*2] * w_rows[r]` and
    /// `dst1 += sum_{r=0..8} a_slice[(rho_blk+r)*2+1] * w_rows[r]` with Montgomery reduction once per 8 rows.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_8rows_4cols_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 8],
        dst0: &mut [__m512i; S648_N81],
        dst1: &mut [__m512i; S648_N81],
    ) {
        unsafe {
        let p_vec = _mm512_set1_epi16(self.p);
        let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
        let c512 = _mm512_set1_epi16(512);
        let p32 = _mm512_set1_epi32(self.p as i32);
        let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);

        let a0 = [
            &a_slice[(rho_blk) * 2],
            &a_slice[(rho_blk + 1) * 2],
            &a_slice[(rho_blk + 2) * 2],
            &a_slice[(rho_blk + 3) * 2],
            &a_slice[(rho_blk + 4) * 2],
            &a_slice[(rho_blk + 5) * 2],
            &a_slice[(rho_blk + 6) * 2],
            &a_slice[(rho_blk + 7) * 2],
        ];
        let a1 = [
            &a_slice[(rho_blk) * 2 + 1],
            &a_slice[(rho_blk + 1) * 2 + 1],
            &a_slice[(rho_blk + 2) * 2 + 1],
            &a_slice[(rho_blk + 3) * 2 + 1],
            &a_slice[(rho_blk + 4) * 2 + 1],
            &a_slice[(rho_blk + 5) * 2 + 1],
            &a_slice[(rho_blk + 6) * 2 + 1],
            &a_slice[(rho_blk + 7) * 2 + 1],
        ];

        for i in 0..S648_N81 {
            let mut acc0_lo = _mm512_setzero_si512();
            let mut acc0_hi = _mm512_setzero_si512();
            let mut acc1_lo = _mm512_setzero_si512();
            let mut acc1_hi = _mm512_setzero_si512();

            for pair in 0..4 {
                let r0 = pair * 2;
                let r1 = r0 + 1;
                let wr0 = w_rows[r0][i];
                let wr1 = w_rows[r1][i];
                let w_lo = _mm512_unpacklo_epi16(wr0, wr1);
                let w_hi = _mm512_unpackhi_epi16(wr0, wr1);

                let a0_r0 = Self::bcast_i16x8_avx512(a0[r0][i]);
                let a0_r1 = Self::bcast_i16x8_avx512(a0[r1][i]);
                acc0_lo = _mm512_add_epi32(
                    acc0_lo,
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a0_r0, a0_r1), w_lo),
                );
                acc0_hi = _mm512_add_epi32(
                    acc0_hi,
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a0_r0, a0_r1), w_hi),
                );

                let a1_r0 = Self::bcast_i16x8_avx512(a1[r0][i]);
                let a1_r1 = Self::bcast_i16x8_avx512(a1[r1][i]);
                acc1_lo = _mm512_add_epi32(
                    acc1_lo,
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a1_r0, a1_r1), w_lo),
                );
                acc1_hi = _mm512_add_epi32(
                    acc1_hi,
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a1_r0, a1_r1), w_hi),
                );
            }

            let red0 = Self::barrett_avx512(
                Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p32, pinv32),
                p_vec,
                vbar_vec,
                c512,
            );
            let red1 = Self::barrett_avx512(
                Self::mont_reduce_pair_avx512(acc1_lo, acc1_hi, p32, pinv32),
                p_vec,
                vbar_vec,
                c512,
            );
            dst0[i] = Self::barrett_avx512(_mm512_add_epi16(dst0[i], red0), p_vec, vbar_vec, c512);
            dst1[i] = Self::barrett_avx512(_mm512_add_epi16(dst1[i], red1), p_vec, vbar_vec, c512);
        }
        }
    }

    /// AVX-512 paired-row `madd_epi16` Ajtai MAC for rank-1 (`kappa_S = 1`) across 8 rows and 4 columns!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_8rows_4cols_rank1_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 8],
        dst0: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let p32 = _mm512_set1_epi32(self.p as i32);
            let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);

            let a0 = [
                &a_slice[rho_blk],
                &a_slice[rho_blk + 1],
                &a_slice[rho_blk + 2],
                &a_slice[rho_blk + 3],
                &a_slice[rho_blk + 4],
                &a_slice[rho_blk + 5],
                &a_slice[rho_blk + 6],
                &a_slice[rho_blk + 7],
            ];

            for i in 0..S648_N81 {
                let mut acc0_lo = _mm512_setzero_si512();
                let mut acc0_hi = _mm512_setzero_si512();

                for pair in 0..4 {
                    let r0 = pair * 2;
                    let r1 = r0 + 1;
                    let wr0 = w_rows[r0][i];
                    let wr1 = w_rows[r1][i];
                    let w_lo = _mm512_unpacklo_epi16(wr0, wr1);
                    let w_hi = _mm512_unpackhi_epi16(wr0, wr1);

                    let a0_r0 = Self::bcast_i16x8_avx512(a0[r0][i]);
                    let a0_r1 = Self::bcast_i16x8_avx512(a0[r1][i]);
                    acc0_lo = _mm512_add_epi32(
                        acc0_lo,
                        _mm512_madd_epi16(_mm512_unpacklo_epi16(a0_r0, a0_r1), w_lo),
                    );
                    acc0_hi = _mm512_add_epi32(
                        acc0_hi,
                        _mm512_madd_epi16(_mm512_unpackhi_epi16(a0_r0, a0_r1), w_hi),
                    );
                }

                let red0 = Self::barrett_avx512(
                    Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p32, pinv32),
                    p_vec,
                    vbar_vec,
                    c512,
                );
                dst0[i] =
                    Self::barrett_avx512(_mm512_add_epi16(dst0[i], red0), p_vec, vbar_vec, c512);
            }
        }
    }

    /// AVX-512 paired-column `madd_epi16` fold MAC across `n_c <= 8` columns and 4 rows simultaneously!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fold_mac_cols_4rows_avx512(
        &self,
        c_ntts: &[[I16x8; S648_N81]],
        w_cols: &[[__m512i; S648_N81]],
        dst: &mut [__m512i; S648_N81],
    ) {
        unsafe {
        let n_c = c_ntts.len();
        debug_assert_eq!(n_c, w_cols.len());
        debug_assert!(n_c <= 8);
        let p_vec = _mm512_set1_epi16(self.p);
        let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
        let c512 = _mm512_set1_epi16(512);
        let p32 = _mm512_set1_epi32(self.p as i32);
        let pinv32 = _mm512_set1_epi32(self.pinv_scalar as i32);

        let pairs = n_c / 2;
        let rem = n_c & 1;

        for i in 0..S648_N81 {
            let mut acc_lo = _mm512_setzero_si512();
            let mut acc_hi = _mm512_setzero_si512();

            for p in 0..pairs {
                let c0 = Self::bcast_i16x8_avx512(c_ntts[2 * p][i]);
                let c1 = Self::bcast_i16x8_avx512(c_ntts[2 * p + 1][i]);
                let w0 = w_cols[2 * p][i];
                let w1 = w_cols[2 * p + 1][i];
                acc_lo = _mm512_add_epi32(
                    acc_lo,
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(c0, c1),
                        _mm512_unpacklo_epi16(w0, w1),
                    ),
                );
                acc_hi = _mm512_add_epi32(
                    acc_hi,
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(c0, c1),
                        _mm512_unpackhi_epi16(w0, w1),
                    ),
                );
            }
            if rem == 1 {
                let z = _mm512_setzero_si512();
                let c0 = Self::bcast_i16x8_avx512(c_ntts[n_c - 1][i]);
                let w0 = w_cols[n_c - 1][i];
                acc_lo = _mm512_add_epi32(
                    acc_lo,
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(c0, z),
                        _mm512_unpacklo_epi16(w0, z),
                    ),
                );
                acc_hi = _mm512_add_epi32(
                    acc_hi,
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(c0, z),
                        _mm512_unpackhi_epi16(w0, z),
                    ),
                );
            }

            let red = Self::barrett_avx512(
                Self::mont_reduce_pair_avx512(acc_lo, acc_hi, p32, pinv32),
                p_vec,
                vbar_vec,
                c512,
            );
            dst[i] = Self::barrett_avx512(_mm512_add_epi16(dst[i], red), p_vec, vbar_vec, c512);
        }
        }
    }
}

/// Complete 3-prime 14/15-bit RNS NTT engine for $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$.
pub struct S648RnsNtt {
    pub primes: [S648PrimeNtt; S648_NUM_PRIMES],
}

impl Default for S648RnsNtt {
    fn default() -> Self {
        Self::new()
    }
}

impl S648RnsNtt {
    pub fn new() -> Self {
        Self {
            primes: [
                S648PrimeNtt::new(0),
                S648PrimeNtt::new(1),
                S648PrimeNtt::new(2),
            ],
        }
    }
}

// =============================================================================
// 4. Exact 4-way F_{2^162} <-> S_{648} Bit Packing & Signed Injective-Mod-2 Challenges
// =============================================================================

/// **Ultra-fast inlined AVX-512BW+BMI2 4×`F2_162` -> `[u8; 81]` bit packer** (ZERO `vzeroupper`,
/// ZERO feature checks, writes 64 bytes via 8× `vpmovb2m` + 4× 16B vector stores!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
#[inline]
pub unsafe fn pack_4_f2_162_to_s648_bytes_avx512(
    elems: &[F2_162; 4],
    out: &mut [u8; S648_N81],
) {
    unsafe {
        const M0: u64 = 0x1111_1111_1111_1111;
        const M1: u64 = 0x2222_2222_2222_2222;
        const M2: u64 = 0x4444_4444_4444_4444;
        const M3: u64 = 0x8888_8888_8888_8888;
        #[inline(always)]
        unsafe fn il16(x0: u64, x1: u64, x2: u64, x3: u64) -> u64 {
            unsafe {
                _pdep_u64(x0, M0) | _pdep_u64(x1, M1) | _pdep_u64(x2, M2) | _pdep_u64(x3, M3)
            }
        }

        let (e0, e1, e2, e3) = (elems[0].w, elems[1].w, elems[2].w, elems[3].w);
        let s = [
            il16(e0[0], e1[0], e2[0], e3[0]),
            il16(e0[0] >> 16, e1[0] >> 16, e2[0] >> 16, e3[0] >> 16),
            il16(e0[0] >> 32, e1[0] >> 32, e2[0] >> 32, e3[0] >> 32),
            il16(e0[0] >> 48, e1[0] >> 48, e2[0] >> 48, e3[0] >> 48),
            il16(e0[1], e1[1], e2[1], e3[1]),
            il16(e0[1] >> 16, e1[1] >> 16, e2[1] >> 16, e3[1] >> 16),
            il16(e0[1] >> 32, e1[1] >> 32, e2[1] >> 32, e3[1] >> 32),
            il16(e0[1] >> 48, e1[1] >> 48, e2[1] >> 48, e3[1] >> 48),
            il16(e0[2], e1[2], e2[2], e3[2]),
            il16(e0[2] >> 16, e1[2] >> 16, e2[2] >> 16, e3[2] >> 16),
            il16(e0[2] >> 32, e1[2] >> 32, e2[2] >> 32, e3[2] >> 32),
        ];

        let r_lo = [
            s[0],
            (s[1] >> 17) | (s[2] << 47),
            (s[2] >> 34) | (s[3] << 30),
            (s[3] >> 51) | (s[4] << 13),
            (s[5] >> 4) | (s[6] << 60),
            (s[6] >> 21) | (s[7] << 43),
            (s[7] >> 38) | (s[8] << 26),
            (s[8] >> 55) | (s[9] << 9),
        ];
        let r_hi = [
            s[1],
            (s[2] >> 17) | (s[3] << 47),
            (s[3] >> 34) | (s[4] << 30),
            (s[4] >> 51) | (s[5] << 13),
            (s[6] >> 4) | (s[7] << 60),
            (s[7] >> 21) | (s[8] << 43),
            (s[8] >> 38) | (s[9] << 26),
            (s[9] >> 55) | (s[10] << 9),
        ];

        // 8x8 byte transpose of r_lo[0..8] -> pack into one __m512i
        let a0 = _mm_set_epi64x(r_lo[4] as i64, r_lo[0] as i64);
        let a1 = _mm_set_epi64x(r_lo[5] as i64, r_lo[1] as i64);
        let a2 = _mm_set_epi64x(r_lo[6] as i64, r_lo[2] as i64);
        let a3 = _mm_set_epi64x(r_lo[7] as i64, r_lo[3] as i64);

        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);
        let b2 = _mm_unpacklo_epi8(a2, a3);
        let b3 = _mm_unpackhi_epi8(a2, a3);

        let c0 = _mm_unpacklo_epi16(b0, b2);
        let c1 = _mm_unpackhi_epi16(b0, b2);
        let c2 = _mm_unpacklo_epi16(b1, b3);
        let c3 = _mm_unpackhi_epi16(b1, b3);

        let t0 = _mm_unpacklo_epi32(c0, c2);
        let t1 = _mm_unpackhi_epi32(c0, c2);
        let t2 = _mm_unpacklo_epi32(c1, c3);
        let t3 = _mm_unpackhi_epi32(c1, c3);

        let v_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(t0), t1, 1);
        let v_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(t2), t3, 1);
        let mut v = _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);

        // 8x vpmovb2m extracts 64 transposed bytes in 16 instructions!
        let m7 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m6 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m5 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m4 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m3 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m2 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m1 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m0 = _mm512_movepi8_mask(v);

        // 8x8 byte transpose of [m0..m7] -> 64 contiguous output bytes!
        let p0 = _mm_set_epi64x(m4 as i64, m0 as i64);
        let p1 = _mm_set_epi64x(m5 as i64, m1 as i64);
        let p2 = _mm_set_epi64x(m6 as i64, m2 as i64);
        let p3 = _mm_set_epi64x(m7 as i64, m3 as i64);

        let q0 = _mm_unpacklo_epi8(p0, p1);
        let q1 = _mm_unpackhi_epi8(p0, p1);
        let q2 = _mm_unpacklo_epi8(p2, p3);
        let q3 = _mm_unpackhi_epi8(p2, p3);

        let u0 = _mm_unpacklo_epi16(q0, q2);
        let u1 = _mm_unpackhi_epi16(q0, q2);
        let u2 = _mm_unpacklo_epi16(q1, q3);
        let u3 = _mm_unpackhi_epi16(q1, q3);

        let o0 = _mm_unpacklo_epi32(u0, u2);
        let o1 = _mm_unpackhi_epi32(u0, u2);
        let o2 = _mm_unpacklo_epi32(u1, u3);
        let o3 = _mm_unpackhi_epi32(u1, u3);

        let dst = out.as_mut_ptr();
        _mm_storeu_si128(dst as *mut __m128i, o0);
        _mm_storeu_si128(dst.add(16) as *mut __m128i, o1);
        _mm_storeu_si128(dst.add(32) as *mut __m128i, o2);
        _mm_storeu_si128(dst.add(48) as *mut __m128i, o3);

        // Remaining 16 bytes (`out[64..80]`) + byte 80
        let h_raw = _mm_set_epi16(
            r_hi[7] as i16,
            r_hi[6] as i16,
            r_hi[5] as i16,
            r_hi[4] as i16,
            r_hi[3] as i16,
            r_hi[2] as i16,
            r_hi[1] as i16,
            r_hi[0] as i16,
        );
        let shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        let mut t4 = _mm_shuffle_epi8(h_raw, shuf);
        for bit in (0..8).rev() {
            let m = _mm_movemask_epi8(t4) as u16;
            *out.get_unchecked_mut(64 + bit) = (m & 0xFF) as u8;
            *out.get_unchecked_mut(72 + bit) = (m >> 8) as u8;
            t4 = _mm_add_epi8(t4, t4);
        }
        *out.get_unchecked_mut(80) = (((r_hi[0] >> 16) & 1)
            | (((r_hi[1] >> 16) & 1) << 1)
            | (((r_hi[2] >> 16) & 1) << 2)
            | (((r_hi[3] >> 16) & 1) << 3)
            | (((r_hi[4] >> 16) & 1) << 4)
            | (((r_hi[5] >> 16) & 1) << 5)
            | (((r_hi[6] >> 16) & 1) << 6)
            | (((r_hi[7] >> 16) & 1) << 7)) as u8;
    }
}

/// **Ultra-fast AVX-512BW+BMI2 unpack `[u8; 81]` -> `[F2_162; 4]`** (ZERO byte transposes:
/// 1 load + 8× `vpmovb2m` + `_pext_u64`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
#[inline]
pub unsafe fn unpack_s648_bytes_to_4_f2_162_avx512(bytes: &[u8; S648_N81]) -> [F2_162; 4] {
    unsafe {
        const M0: u64 = 0x1111_1111_1111_1111;
        const M1: u64 = 0x2222_2222_2222_2222;
        const M2: u64 = 0x4444_4444_4444_4444;
        const M3: u64 = 0x8888_8888_8888_8888;

        let mut v = _mm512_loadu_si512(bytes.as_ptr() as *const __m512i);
        let mut r_lo = [0u64; 8];
        for k in (0..8).rev() {
            r_lo[k] = _mm512_movepi8_mask(v);
            v = _mm512_add_epi8(v, v);
        }

        let mut vh = _mm_loadu_si128(bytes.as_ptr().add(64) as *const __m128i);
        let b80 = *bytes.get_unchecked(80);
        let mut r_hi = [0u64; 8];
        for k in (0..8).rev() {
            let m = (_mm_movemask_epi8(vh) as u16) as u64;
            r_hi[k] = m | ((((b80 >> k) & 1) as u64) << 16);
            vh = _mm_add_epi8(vh, vh);
        }

        let s = [
            r_lo[0],
            r_hi[0] | (r_lo[1] << 17),
            (r_lo[1] >> 47) | (r_hi[1] << 17) | (r_lo[2] << 34),
            (r_lo[2] >> 30) | (r_hi[2] << 34) | (r_lo[3] << 51),
            (r_lo[3] >> 13) | (r_hi[3] << 51),
            (r_hi[3] >> 13) | (r_lo[4] << 4),
            (r_lo[4] >> 60) | (r_hi[4] << 4) | (r_lo[5] << 21),
            (r_lo[5] >> 43) | (r_hi[5] << 21) | (r_lo[6] << 38),
            (r_lo[6] >> 26) | (r_hi[6] << 38) | (r_lo[7] << 55),
            (r_lo[7] >> 9) | (r_hi[7] << 55),
            r_hi[7] >> 9,
        ];

        let masks = [M0, M1, M2, M3];
        std::array::from_fn(|u| {
            let m = masks[u];
            let w0 = _pext_u64(s[0], m)
                | (_pext_u64(s[1], m) << 16)
                | (_pext_u64(s[2], m) << 32)
                | (_pext_u64(s[3], m) << 48);
            let w1 = _pext_u64(s[4], m)
                | (_pext_u64(s[5], m) << 16)
                | (_pext_u64(s[6], m) << 32)
                | (_pext_u64(s[7], m) << 48);
            let w2 = _pext_u64(s[8], m)
                | (_pext_u64(s[9], m) << 16)
                | (_pext_u64(s[10], m) << 32);
            F2_162::from_limbs(w0, w1, w2)
        })
    }
}

/// Unpack 81 `S648`-packed bytes back into 4 elements `[a0, a1, a2, a3]` of $\F_{2^{162}}$.
#[inline]
pub fn unpack_s648_bytes_to_4_f2_162(bytes: &[u8; S648_N81]) -> [F2_162; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512bw() {
        return unsafe { unpack_s648_bytes_to_4_f2_162_avx512(bytes) };
    }
    let mut w = [[0u64; 3]; 4];
    for i in 0..S648_N81 {
        let b = bytes[i];
        if b == 0 {
            continue;
        }
        for k in 0..8 {
            if ((b >> k) & 1) != 0 {
                let idx = i + S648_N81 * k;
                let c = idx >> 2;
                let u = idx & 3;
                w[u][c >> 6] |= 1u64 << (c & 63);
            }
        }
    }
    [
        F2_162 { w: w[0] },
        F2_162 { w: w[1] },
        F2_162 { w: w[2] },
        F2_162 { w: w[3] },
    ]
}

/// Pack a witness `&[F2_162]` (length divisible by 4) into native compact `S648`-packed bytes
/// (`Vec<[u8; S648_N81]>`, exact `162` bits per element, ZERO padding waste!).
pub fn pack_witness_f2_to_s648(w1: &[F2_162]) -> Vec<[u8; S648_N81]> {
    assert_eq!(w1.len() % 4, 0);
    let n_s = w1.len() / 4;
    let mut out = vec![[0u8; S648_N81]; n_s];
    let n_threads = crate::config::num_threads().min(16).min(n_s.max(1));
    let chunk = n_s.div_ceil(n_threads);
    crate::config::par_scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let src = &w1[start * 4..(start + dst_chunk.len()) * 4];
            s.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if has_avx512bw() {
                    #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
                    unsafe fn run_avx(src: &[F2_162], dst: &mut [[u8; S648_N81]]) {
                        for (idx, slot) in dst.iter_mut().enumerate() {
                            let base = idx * 4;
                            let quad = [src[base], src[base + 1], src[base + 2], src[base + 3]];
                            unsafe { pack_4_f2_162_to_s648_bytes_avx512(&quad, slot) };
                        }
                    }
                    unsafe { run_avx(src, dst_chunk) };
                    return;
                }
                for (idx, slot) in dst_chunk.iter_mut().enumerate() {
                    let base = idx * 4;
                    let quad = [src[base], src[base + 1], src[base + 2], src[base + 3]];
                    *slot = pack_4_f2_162_to_s648_bytes(&quad);
                }
            });
        }
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn pack_4_f2_162_to_s648_bytes_bmi2(elems: &[F2_162; 4]) -> [u8; S648_N81] {
        unsafe {
    const M0: u64 = 0x1111_1111_1111_1111;
    const M1: u64 = 0x2222_2222_2222_2222;
    const M2: u64 = 0x4444_4444_4444_4444;
    const M3: u64 = 0x8888_8888_8888_8888;
    #[inline(always)]
    unsafe fn il16(x0: u64, x1: u64, x2: u64, x3: u64) -> u64 {
        unsafe {
            _pdep_u64(x0, M0) | _pdep_u64(x1, M1) | _pdep_u64(x2, M2) | _pdep_u64(x3, M3)
        }
    }

    let (e0, e1, e2, e3) = (elems[0].w, elems[1].w, elems[2].w, elems[3].w);
    let s = unsafe {
        [
            il16(e0[0], e1[0], e2[0], e3[0]),
            il16(e0[0] >> 16, e1[0] >> 16, e2[0] >> 16, e3[0] >> 16),
            il16(e0[0] >> 32, e1[0] >> 32, e2[0] >> 32, e3[0] >> 32),
            il16(e0[0] >> 48, e1[0] >> 48, e2[0] >> 48, e3[0] >> 48),
            il16(e0[1], e1[1], e2[1], e3[1]),
            il16(e0[1] >> 16, e1[1] >> 16, e2[1] >> 16, e3[1] >> 16),
            il16(e0[1] >> 32, e1[1] >> 32, e2[1] >> 32, e3[1] >> 32),
            il16(e0[1] >> 48, e1[1] >> 48, e2[1] >> 48, e3[1] >> 48),
            il16(e0[2], e1[2], e2[2], e3[2]),
            il16(e0[2] >> 16, e1[2] >> 16, e2[2] >> 16, e3[2] >> 16),
            il16(e0[2] >> 32, e1[2] >> 32, e2[2] >> 32, e3[2] >> 32),
            0u64,
        ]
    };

    // Extract 8 rows of 81 bits: r_lo[k] = bits [0..64), r_hi[k] = bits [64..81)
    let r_lo = [
        s[0],
        (s[1] >> 17) | (s[2] << 47),
        (s[2] >> 34) | (s[3] << 30),
        (s[3] >> 51) | (s[4] << 13),
        (s[5] >> 4) | (s[6] << 60),
        (s[6] >> 21) | (s[7] << 43),
        (s[7] >> 38) | (s[8] << 26),
        (s[8] >> 55) | (s[9] << 9),
    ];
    let r_hi = [
        s[1],
        (s[2] >> 17) | (s[3] << 47),
        (s[3] >> 34) | (s[4] << 30),
        (s[4] >> 51) | (s[5] << 13),
        (s[6] >> 4) | (s[7] << 60),
        (s[7] >> 21) | (s[8] << 43),
        (s[8] >> 38) | (s[9] << 26),
        (s[9] >> 55) | (s[10] << 9),
    ];

    // 3-step 8x8 byte transpose on r_lo[0..8] into 4 x __m128i (each holding 2 byte columns!)
    let a0 = _mm_set_epi64x(r_lo[4] as i64, r_lo[0] as i64);
    let a1 = _mm_set_epi64x(r_lo[5] as i64, r_lo[1] as i64);
    let a2 = _mm_set_epi64x(r_lo[6] as i64, r_lo[2] as i64);
    let a3 = _mm_set_epi64x(r_lo[7] as i64, r_lo[3] as i64);

    let b0 = _mm_unpacklo_epi8(a0, a1);
    let b1 = _mm_unpackhi_epi8(a0, a1);
    let b2 = _mm_unpacklo_epi8(a2, a3);
    let b3 = _mm_unpackhi_epi8(a2, a3);

    let c0 = _mm_unpacklo_epi16(b0, b2);
    let c1 = _mm_unpackhi_epi16(b0, b2);
    let c2 = _mm_unpacklo_epi16(b1, b3);
    let c3 = _mm_unpackhi_epi16(b1, b3);

    let mut t0 = _mm_unpacklo_epi32(c0, c2);
    let mut t1 = _mm_unpackhi_epi32(c0, c2);
    let mut t2 = _mm_unpacklo_epi32(c1, c3);
    let mut t3 = _mm_unpackhi_epi32(c1, c3);

    let h_raw = _mm_set_epi16(
        r_hi[7] as i16,
        r_hi[6] as i16,
        r_hi[5] as i16,
        r_hi[4] as i16,
        r_hi[3] as i16,
        r_hi[2] as i16,
        r_hi[1] as i16,
        r_hi[0] as i16,
    );
    let shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    let mut t4 = _mm_shuffle_epi8(h_raw, shuf);

    let mut bytes = [0u8; S648_N81];
    macro_rules! extract_16 {
        ($reg:ident, $base:expr) => {
            for bit in (0..8).rev() {
                let m = _mm_movemask_epi8($reg) as u16;
                bytes[$base + bit] = (m & 0xFF) as u8;
                bytes[$base + 8 + bit] = (m >> 8) as u8;
                $reg = _mm_add_epi8($reg, $reg);
            }
        };
    }
    extract_16!(t0, 0);
    extract_16!(t1, 16);
    extract_16!(t2, 32);
    extract_16!(t3, 48);
    extract_16!(t4, 64);

    bytes[80] = (((r_hi[0] >> 16) & 1)
        | (((r_hi[1] >> 16) & 1) << 1)
        | (((r_hi[2] >> 16) & 1) << 2)
        | (((r_hi[3] >> 16) & 1) << 3)
        | (((r_hi[4] >> 16) & 1) << 4)
        | (((r_hi[5] >> 16) & 1) << 5)
        | (((r_hi[6] >> 16) & 1) << 6)
        | (((r_hi[7] >> 16) & 1) << 7)) as u8;
    bytes
        }
}

/// Pack 4 elements `[a0, a1, a2, a3]` of $\F_{2^{162}}$ into 81 bytes for `forward_bin_bytes`:
/// Coefficient `idx = 4*c + u` (`c in 0..162`, `u in 0..4`) holds bit `c` of `a_u`.
/// Byte `i in 0..81` has bit `k in 0..8` equal to coefficient `i + 81 * k`.
#[inline(always)]
pub fn pack_4_f2_162_to_s648_bytes(elems: &[F2_162; 4]) -> [u8; S648_N81] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            return unsafe { pack_4_f2_162_to_s648_bytes_bmi2(elems) };
        }
    }
    #[inline(always)]
    fn bit_at(elems: &[F2_162; 4], idx: usize) -> u8 {
        let c = idx >> 2;
        let u = idx & 3;
        ((elems[u].w[c >> 6] >> (c & 63)) & 1) as u8
    }
    let mut bytes = [0u8; S648_N81];
    for i in 0..S648_N81 {
        bytes[i] = bit_at(elems, i)
            | (bit_at(elems, i + 81) << 1)
            | (bit_at(elems, i + 162) << 2)
            | (bit_at(elems, i + 243) << 3)
            | (bit_at(elems, i + 324) << 4)
            | (bit_at(elems, i + 405) << 5)
            | (bit_at(elems, i + 486) << 6)
            | (bit_at(elems, i + 567) << 7);
    }
    bytes
}

/// Extract the 4 $R^{(3)}$ integer polynomials $\pi_u(g)$ from $g \in S$:
/// $\pi_u(g)\[c\] = (-1)^c \cdot g[4c + u]$ for $c \in [0, 162)$, $u \in [0, 4)$.
/// Under $X \mapsto -Y^4$, $\pi_u(c(-Y^4) \cdot g(Y)) = c(X) \cdot \pi_u(g)(X)$ identically over $\Z$!
#[inline]
pub fn unpack_s648_to_4_r162_i64(g: &[i64; S648_D]) -> [[i64; R162_D]; 4] {
    let mut out = [[0i64; R162_D]; 4];
    for c in 0..R162_D {
        let base = c << 2;
        if (c & 1) == 0 {
            out[0][c] = g[base];
            out[1][c] = g[base + 1];
            out[2][c] = g[base + 2];
            out[3][c] = g[base + 3];
        } else {
            out[0][c] = -g[base];
            out[1][c] = -g[base + 1];
            out[2][c] = -g[base + 2];
            out[3][c] = -g[base + 3];
        }
    }
    out
}

/// Signed weight-40 challenge in $R^{(3)} = \Z\[X\]/(X^{162} + X^{81} + 1)$:
/// - Support has exact weight 40 ($\binom{162}{40} > 2^{130.9}$).
/// - Signs in $\{-1, +1\}$ are a deterministic function of the support (LaBinius §5.1.3),
///   guaranteeing **injectivity modulo 2**: distinct challenges always satisfy $c - c' \notin 2 R^{(3)}$!
/// - Embeds into $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ via $X \mapsto -Y^4$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Challenge162Signed {
    /// Sorted support indices in `0..162`.
    pub pos: [u8; S648_CHALLENGE_WEIGHT],
    /// Deterministic signs `+1` or `-1` derived from `pos`.
    pub sgn: [i8; S648_CHALLENGE_WEIGHT],
}

impl Challenge162Signed {
    /// Deterministic sign derivation from sorted support `pos` (injectivity mod 2!).
    fn derive_signs(pos: &[u8; S648_CHALLENGE_WEIGHT]) -> [i8; S648_CHALLENGE_WEIGHT] {
        // SplitMix64 hash of the sorted support vector
        let mut h = 0x9e37_79b9_7f4a_7c15u64;
        for &idx in pos {
            h ^= (idx as u64).wrapping_add(0x517c_c1b7_2722_0a95);
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        }
        let mut sgn = [1i8; S648_CHALLENGE_WEIGHT];
        for i in 0..S648_CHALLENGE_WEIGHT {
            h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = h;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            sgn[i] = if (z & 1) == 0 { 1 } else { -1 };
        }
        sgn
    }

    /// Sample one weight-40 signed challenge from transcript `tr` via partial Fisher–Yates.
    pub fn sample(tr: &mut Transcript, label: &[u8]) -> Self {
        let mut deck = [0u8; R162_D];
        for i in 0..R162_D {
            deck[i] = i as u8;
        }
        let seed_bytes = tr.challenge_seed(label);
        let mut state = u64::from_le_bytes(seed_bytes[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(seed_bytes[8..16].try_into().unwrap()).rotate_left(17)
            ^ u64::from_le_bytes(seed_bytes[16..24].try_into().unwrap()).rotate_left(33)
            ^ u64::from_le_bytes(seed_bytes[24..32].try_into().unwrap()).rotate_left(49);
        let mut next_u64 = || -> u64 {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };

        for i in 0..S648_CHALLENGE_WEIGHT {
            let rem = (R162_D - i) as u64;
            let lim = u64::MAX - (u64::MAX % rem);
            let r = loop {
                let v = next_u64();
                if v < lim {
                    break (v % rem) as usize;
                }
            };
            deck.swap(i, i + r);
        }
        let mut pos = [0u8; S648_CHALLENGE_WEIGHT];
        pos.copy_from_slice(&deck[..S648_CHALLENGE_WEIGHT]);
        pos.sort_unstable();
        let sgn = Self::derive_signs(&pos);
        Self { pos, sgn }
    }

    pub fn sample_vec(tr: &mut Transcript, label: &[u8], n: usize) -> Vec<Self> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut l = Vec::with_capacity(label.len() + 8);
            l.extend_from_slice(label);
            l.extend_from_slice(&(i as u64).to_le_bytes());
            out.push(Self::sample(tr, &l));
        }
        out
    }

    /// Reduction modulo 2 into $\F_{2^{162}}$ (since $\pm 1 \equiv 1 \pmod 2$).
    pub fn to_f2_162(&self) -> F2_162 {
        let mut w = [0u64; 3];
        for &p in &self.pos {
            let idx = p as usize;
            w[idx >> 6] |= 1u64 << (idx & 63);
        }
        F2_162 { w }
    }

    /// Embed $c(X) \in R^{(3)}$ into $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ via $X \mapsto -Y^4$:
    /// coefficient `4 * k` receives `(-1)^k * c[k]`.
    pub fn to_s648_i16(&self) -> [i16; S648_D] {
        let mut out = [0i16; S648_D];
        for i in 0..S648_CHALLENGE_WEIGHT {
            let k = self.pos[i] as usize;
            let s = self.sgn[i] as i16;
            out[k << 2] = if (k & 1) == 0 { s } else { -s };
        }
        out
    }

    /// Multiply `a(X) in R^{(3)}` by `self` over $\Z$ (used in tests and small ops).
    pub fn mul_r162_i64(&self, a: &[i64; R162_D]) -> [i64; R162_D] {
        let mut cyc = [0i64; 243];
        for t in 0..S648_CHALLENGE_WEIGHT {
            let k = self.pos[t] as usize;
            let s = self.sgn[t] as i64;
            for j in 0..R162_D {
                let mut idx = j + k;
                if idx >= 243 {
                    idx -= 243;
                }
                cyc[idx] += s * a[j];
            }
        }
        let mut out = [0i64; R162_D];
        for r in 0..81 {
            let top = cyc[162 + r];
            out[r] = cyc[r] - top;
            out[81 + r] = cyc[81 + r] - top;
        }
        out
    }
}

/// Exact schoolbook multiplication in $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ over $\Z$ (for tests!).
pub fn mul_s648_schoolbook_i64(a: &[i64; S648_D], b: &[i64; S648_D]) -> [i64; S648_D] {
    let mut raw = [0i64; 2 * S648_D];
    for i in 0..S648_D {
        if a[i] == 0 {
            continue;
        }
        let ai = a[i];
        for j in 0..S648_D {
            raw[i + j] += ai * b[j];
        }
    }
    // Reduce mod (Y^648 - Y^324 + 1): Y^648 = Y^324 - 1, Y^972 = -1
    let mut out = [0i64; S648_D];
    out.copy_from_slice(&raw[..S648_D]);
    for i in S648_D..(S648_D + 324) {
        let v = raw[i];
        let r = i - S648_D;
        out[r] -= v;
        out[r + 324] += v;
    }
    for i in (S648_D + 324)..(2 * S648_D) {
        let v = raw[i];
        let r = i - (S648_D + 324);
        out[r] -= v;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::FastPrng;

    #[test]
    fn test_s648_ntt_roundtrip_and_mul_all_primes() {
        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[42u8; 32], 1);

        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let mut a = [0i16; S648_D];
            let mut b = [0i16; S648_D];
            let mut a64 = [0i64; S648_D];
            let mut b64 = [0i64; S648_D];
            for i in 0..S648_D {
                let va = ((prng.next_u64() as i64).rem_euclid(p)) - p / 2;
                let vb = ((prng.next_u64() as i64).rem_euclid(p)) - p / 2;
                a[i] = va as i16;
                b[i] = vb as i16;
                a64[i] = va;
                b64[i] = vb;
            }
            // Roundtrip
            let fa = ntt.forward_i16(&a);
            let ra = ntt.inverse_i16(&fa);
            for i in 0..S648_D {
                assert_eq!((ra[i] as i64 - a[i] as i64).rem_euclid(p), 0, "roundtrip p={p} i={i}");
            }
            // Product vs schoolbook mod (Y^648 - Y^324 + 1)
            let fb = ntt.forward_i16(&b);
            let prod_ntt = ntt.mul_ntt(&fa, &fb);
            let prod_got = ntt.inverse_i16(&prod_ntt);
            let prod_ref = mul_s648_schoolbook_i64(&a64, &b64);
            for i in 0..S648_D {
                assert_eq!(
                    (prod_got[i] as i64 - prod_ref[i]).rem_euclid(p),
                    0,
                    "mul mismatch p={p} i={i}"
                );
            }
            // Test I32x8::mac_s16 + mont_reduce_to_i16 against exact product!
            let fa_mont = ntt.forward_i16_mont_scaled(&a);
            let mut acc_out = [I16x8::default(); S648_N81];
            for i in 0..S648_N81 {
                let mut acc = I32x8::zero();
                acc.mac_s16(fa_mont[i], fb[i]);
                acc_out[i] = acc.mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec);
            }
            let got_mac = ntt.inverse_i16(&acc_out);
            for i in 0..S648_D {
                assert_eq!(
                    (got_mac[i] as i64 - prod_ref[i]).rem_euclid(p),
                    0,
                    "mac_mont mismatch p={p} i={i}"
                );
            }
        }
    }

    #[test]
    fn test_s648_binary_lut_and_4lane_interleaving() {
        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[7u8; 32], 2);
        let mut rand_f2 = || {
            F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64())
        };
        let elems = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
        let bytes = pack_4_f2_162_to_s648_bytes(&elems);
        let unpacked = unpack_s648_bytes_to_4_f2_162(&bytes);
        assert_eq!(unpacked, elems, "unpack_s648_bytes_to_4_f2_162 roundtrip mismatch");

        // Build explicit binary coefficient vector in S
        let mut w_s = [0i16; S648_D];
        let mut w_s64 = [0i64; S648_D];
        for c in 0..R162_D {
            for u in 0..4 {
                let bit = ((elems[u].w[c >> 6] >> (c & 63)) & 1) as i16;
                w_s[(c << 2) + u] = bit;
                w_s64[(c << 2) + u] = bit as i64;
            }
        }

        // Verify LUT binary forward NTT matches general forward_i16 bit-for-bit mod p!
        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let f_lut = ntt.forward_bin_bytes(&bytes);
            let f_gen = ntt.forward_i16(&w_s);
            for i in 0..S648_N81 {
                let a = f_lut[i].to_array();
                let b = f_gen[i].to_array();
                for lane in 0..8 {
                    assert_eq!((a[lane] as i64 - b[lane] as i64).rem_euclid(p), 0);
                }
            }
        }

        // Verify exact 4-lane R^(3) -> S challenge interleaving over Z (via prime 19441, no wrap!)
        let mut tr = Transcript::new(b"test_s648_ch");
        let ch = Challenge162Signed::sample(&mut tr, b"c0");
        let ch_s = ch.to_s648_i16();
        let ntt2 = &rns.primes[2]; // p = 19441
        let f_w = ntt2.forward_bin_bytes(&bytes);
        let f_c = ntt2.forward_i16(&ch_s);
        let prod_s = ntt2.inverse_i16(&ntt2.mul_ntt(&f_w, &f_c));
        let mut prod_s64 = [0i64; S648_D];
        for i in 0..S648_D {
            prod_s64[i] = prod_s[i] as i64;
        }
        let lanes_got = unpack_s648_to_4_r162_i64(&prod_s64);
        let lanes_in = unpack_s648_to_4_r162_i64(&w_s64);
        for u in 0..4 {
            let lane_ref = ch.mul_r162_i64(&lanes_in[u]);
            assert_eq!(lanes_got[u], lane_ref, "4-lane interleaving mismatch on lane {u}");
            // And check reduction mod 2 matches F_{2^162} multiplication!
            let mut got_f2 = [0u64; 3];
            for c in 0..R162_D {
                if (lanes_got[u][c] & 1) != 0 {
                    got_f2[c >> 6] |= 1u64 << (c & 63);
                }
            }
            let expected_f2 = elems[u].mul(ch.to_f2_162());
            assert_eq!(F2_162 { w: got_f2 }, expected_f2, "mod-2 F2_162 mismatch on lane {u}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_s648_avx512_bit_exact_vs_scalar() {
        if !has_avx512bw() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn run_4way(
            ntt: &S648PrimeNtt,
            b: &[[u8; S648_N81]; 4],
        ) -> [[I16x8; S648_N81]; 4] {
            unsafe {
            let mut buf = [_mm512_setzero_si512(); S648_N81];
            ntt.forward_bin_bytes_4way_avx512(&b[0], &b[1], &b[2], &b[3], &mut buf);
            let mut out = [[I16x8::default(); S648_N81]; 4];
            for i in 0..S648_N81 {
                let u = S648PrimeNtt::unpack4_i16x8_avx512(buf[i]);
                for k in 0..4 {
                    out[k][i] = u[k];
                }
            }
            out
            }
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn run_ajtai_8x4(
            ntt: &S648PrimeNtt,
            a_slice: &[[I16x8; S648_N81]],
            w_bytes: &[[[u8; S648_N81]; 4]; 8],
        ) -> ([[I16x8; S648_N81]; 4], [[I16x8; S648_N81]; 4]) {
            unsafe {
            let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 8];
            for r in 0..8 {
                ntt.forward_bin_bytes_4way_avx512(
                    &w_bytes[r][0],
                    &w_bytes[r][1],
                    &w_bytes[r][2],
                    &w_bytes[r][3],
                    &mut w_rows[r],
                );
            }
            let mut dst0 = [_mm512_setzero_si512(); S648_N81];
            let mut dst1 = [_mm512_setzero_si512(); S648_N81];
            ntt.ajtai_mac_8rows_4cols_avx512(a_slice, 0, &w_rows, &mut dst0, &mut dst1);
            let mut o0 = [[I16x8::default(); S648_N81]; 4];
            let mut o1 = [[I16x8::default(); S648_N81]; 4];
            for i in 0..S648_N81 {
                let u0 = S648PrimeNtt::unpack4_i16x8_avx512(dst0[i]);
                let u1 = S648PrimeNtt::unpack4_i16x8_avx512(dst1[i]);
                for k in 0..4 {
                    o0[k][i] = u0[k];
                    o1[k][i] = u1[k];
                }
            }
            (o0, o1)
            }
        }

        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[99u8; 32], 7);
        let mut rand_f2 = || {
            F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64())
        };
        let mut w_bytes = [[[[0u8; S648_N81]; 4]; 8]; 1][0];
        for r in 0..8 {
            for k in 0..4 {
                let q = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
                w_bytes[r][k] = pack_4_f2_162_to_s648_bytes(&q);
            }
        }
        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let refs = [
                ntt.forward_bin_bytes(&w_bytes[0][0]),
                ntt.forward_bin_bytes(&w_bytes[0][1]),
                ntt.forward_bin_bytes(&w_bytes[0][2]),
                ntt.forward_bin_bytes(&w_bytes[0][3]),
            ];
            let got = unsafe { run_4way(ntt, &w_bytes[0]) };
            for k in 0..4 {
                for i in 0..S648_N81 {
                    let a = got[k][i].to_array();
                    let b = refs[k][i].to_array();
                    for lane in 0..8 {
                        assert_eq!(
                            (a[lane] as i64 - b[lane] as i64).rem_euclid(p),
                            0,
                            "AVX-512 4-way forward mismatch p={p} i={i} k={k} lane={lane}"
                        );
                    }
                }
            }
            // Test 8-row x 4-col Ajtai MAC vs scalar
            let mut a_slice = vec![[I16x8::default(); S648_N81]; 16];
            for idx in 0..16 {
                let mut coeffs = [0i16; S648_D];
                for c in 0..S648_D {
                    coeffs[c] = (((prng.next_u64() as i64).rem_euclid(p)) - p / 2) as i16;
                }
                a_slice[idx] = ntt.forward_i16_mont_scaled(&coeffs);
            }
            let (avx0, avx1) = unsafe { run_ajtai_8x4(ntt, &a_slice, &w_bytes) };
            for k in 0..4 {
                let mut acc0 = [I32x8::zero(); S648_N81];
                let mut acc1 = [I32x8::zero(); S648_N81];
                for r in 0..8 {
                    let wn = ntt.forward_bin_bytes(&w_bytes[r][k]);
                    for i in 0..S648_N81 {
                        acc0[i].mac_s16(a_slice[r * 2][i], wn[i]);
                        acc1[i].mac_s16(a_slice[r * 2 + 1][i], wn[i]);
                    }
                }
                for i in 0..S648_N81 {
                    let ref0 = acc0[i].mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec).to_array();
                    let ref1 = acc1[i].mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec).to_array();
                    let g0 = avx0[k][i].to_array();
                    let g1 = avx1[k][i].to_array();
                    for lane in 0..8 {
                        assert_eq!((g0[lane] as i64 - ref0[lane] as i64).rem_euclid(p), 0);
                        assert_eq!((g1[lane] as i64 - ref1[lane] as i64).rem_euclid(p), 0);
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_s648_avx512_lazy_barrett_4row_mac_and_pack_adversarial() {
        if !has_avx512bw() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
        unsafe fn test_all() {
            unsafe {
                // 1. Exhaustive check of barrett_hrsw2_avx512 for p = 17497 over ALL 65536 i16s!
                let p_vec = _mm512_set1_epi16(17497);
                let c2 = _mm512_set1_epi16(2);
                let mut max_abs = 0i32;
                let mut vals = [0i16; 32];
                for chunk in 0..(65536 / 32) {
                    for j in 0..32 {
                        vals[j] = ((chunk * 32 + j) as i32 - 32768) as i16;
                    }
                    let v = _mm512_loadu_si512(vals.as_ptr() as *const __m512i);
                    let r = S648PrimeNtt::barrett_hrsw2_avx512(v, p_vec, c2);
                    let mut out = [0i16; 32];
                    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, r);
                    for j in 0..32 {
                        assert_eq!(
                            ((out[j] as i64) - (vals[j] as i64)).rem_euclid(17497),
                            0,
                            "hrsw2 residue mismatch for {}",
                            vals[j]
                        );
                        max_abs = max_abs.max((out[j] as i32).abs());
                    }
                }
                assert!(max_abs <= 10418, "hrsw2 max_abs={max_abs} > 10418");

                // 2. Test pack_4_f2_162_to_s648_bytes_avx512 & unpack_s648_bytes_to_4_f2_162_avx512
                let mut prng = FastPrng::from_seed(&[123u8; 32], 55);
                let mut rand_f2 = || {
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64())
                };
                for _ in 0..128 {
                    let q = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
                    let ref_b = pack_4_f2_162_to_s648_bytes(&q);
                    let mut avx_b = [0u8; S648_N81];
                    pack_4_f2_162_to_s648_bytes_avx512(&q, &mut avx_b);
                    assert_eq!(avx_b, ref_b, "pack AVX-512 mismatch vs BMI2 ref");
                    let unp = unpack_s648_bytes_to_4_f2_162_avx512(&avx_b);
                    assert_eq!(unp, q, "unpack AVX-512 roundtrip mismatch");
                }

                // 3. Adversarial + random stress test of forward_bin_bytes_4way_lazy_avx512
                //    + 4-row rank-1 & rank-2 Ajtai MAC + 4-col fold MAC for ALL 3 primes!
                let rns = S648RnsNtt::new();
                let mut patterns: Vec<[u8; S648_N81]> = vec![
                    [0x00; S648_N81],
                    [0xFF; S648_N81],
                    [0x55; S648_N81],
                    [0xAA; S648_N81],
                    [0x0F; S648_N81],
                    [0xF0; S648_N81],
                    [0x33; S648_N81],
                    [0xCC; S648_N81],
                ];
                for _ in 0..24 {
                    let mut p = [0u8; S648_N81];
                    for b in &mut p {
                        *b = (prng.next_u64() & 0xFF) as u8;
                    }
                    patterns.push(p);
                }

                for pi in 0..S648_NUM_PRIMES {
                    let ntt = &rns.primes[pi];
                    let p = ntt.p as i64;
                    let mut a_slice = vec![[I16x8::default(); S648_N81]; 16];
                    for idx in 0..16 {
                        let mut coeffs = [0i16; S648_D];
                        for c in 0..S648_D {
                            coeffs[c] = (((prng.next_u64() as i64).rem_euclid(p)) - p / 2) as i16;
                        }
                        a_slice[idx] = ntt.forward_i16_mont_scaled(&coeffs);
                    }

                    // Test lazy forward NTT on all pattern quads
                    for q_idx in (0..patterns.len()).step_by(4) {
                        let mut buf = [_mm512_setzero_si512(); S648_N81];
                        ntt.forward_bin_bytes_4way_lazy_avx512(
                            &patterns[q_idx],
                            &patterns[q_idx + 1],
                            &patterns[q_idx + 2],
                            &patterns[q_idx + 3],
                            &mut buf,
                        );
                        for k in 0..4 {
                            let r = ntt.forward_bin_bytes(&patterns[q_idx + k]);
                            for i in 0..S648_N81 {
                                let u = S648PrimeNtt::unpack4_i16x8_avx512(buf[i])[k].to_array();
                                let ra = r[i].to_array();
                                for lane in 0..8 {
                                    assert_eq!(
                                        (u[lane] as i64 - ra[lane] as i64).rem_euclid(p),
                                        0,
                                        "lazy NTT mismatch p={p} q={q_idx} k={k} i={i} lane={lane}"
                                    );
                                }
                            }
                        }
                    }

                    // Test 4-row Ajtai MAC (rank-2 & rank-1) and 4-col fold MAC with lazy inputs
                    let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 4];
                    for r in 0..4 {
                        ntt.forward_bin_bytes_4way_lazy_avx512(
                            &patterns[r * 4],
                            &patterns[r * 4 + 1],
                            &patterns[r * 4 + 2],
                            &patterns[r * 4 + 3],
                            &mut w_rows[r],
                        );
                    }
                    let mut dst0 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst1 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst_r1 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst_fold = [_mm512_setzero_si512(); S648_N81];
                    ntt.ajtai_mac_4rows_4cols_avx512(&a_slice, 0, &w_rows, &mut dst0, &mut dst1);
                    ntt.ajtai_mac_4rows_4cols_rank1_avx512(&a_slice, 0, &w_rows, &mut dst_r1);
                    ntt.fold_mac_4cols_4rows_avx512(&a_slice[..4], &w_rows, &mut dst_fold);
                    ntt.barrett_slice_avx512(&mut dst0);
                    ntt.barrett_slice_avx512(&mut dst1);
                    ntt.barrett_slice_avx512(&mut dst_r1);
                    ntt.barrett_slice_avx512(&mut dst_fold);

                    for k in 0..4 {
                        let mut acc0 = [I32x8::zero(); S648_N81];
                        let mut acc1 = [I32x8::zero(); S648_N81];
                        let mut acc_r1 = [I32x8::zero(); S648_N81];
                        for r in 0..4 {
                            let wn = ntt.forward_bin_bytes(&patterns[r * 4 + k]);
                            for i in 0..S648_N81 {
                                acc0[i].mac_s16(a_slice[r * 2][i], wn[i]);
                                acc1[i].mac_s16(a_slice[r * 2 + 1][i], wn[i]);
                                acc_r1[i].mac_s16(a_slice[r][i], wn[i]);
                            }
                        }
                        for i in 0..S648_N81 {
                            let ref0 = acc0[i].mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec).to_array();
                            let ref1 = acc1[i].mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec).to_array();
                            let refr1 = acc_r1[i].mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec).to_array();
                            let g0 = S648PrimeNtt::unpack4_i16x8_avx512(dst0[i])[k].to_array();
                            let g1 = S648PrimeNtt::unpack4_i16x8_avx512(dst1[i])[k].to_array();
                            let gr1 = S648PrimeNtt::unpack4_i16x8_avx512(dst_r1[i])[k].to_array();
                            let gf = S648PrimeNtt::unpack4_i16x8_avx512(dst_fold[i])[k].to_array();
                            for lane in 0..8 {
                                assert_eq!((g0[lane] as i64 - ref0[lane] as i64).rem_euclid(p), 0);
                                assert_eq!((g1[lane] as i64 - ref1[lane] as i64).rem_euclid(p), 0);
                                assert_eq!((gr1[lane] as i64 - refr1[lane] as i64).rem_euclid(p), 0);
                                assert_eq!((gf[lane] as i64 - refr1[lane] as i64).rem_euclid(p), 0);
                            }
                        }
                    }
                }
            }
        }
        unsafe { test_all() };
    }
}
