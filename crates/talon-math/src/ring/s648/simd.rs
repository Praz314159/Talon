//! Portable 8-lane `I16x8` / `I32x8` SIMD types and Montgomery multiplication helpers.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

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
pub(crate) fn pow_mod_i64(mut base: i64, mut exp: u64, p: i64) -> i64 {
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
pub(crate) fn inv_mod_i64(a: i64, p: i64) -> i64 {
    pow_mod_i64(a, (p - 2) as u64, p)
}

#[inline]
pub(crate) fn center_i16(a: i64, p: i64) -> i16 {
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
    pub(crate) fn from_vals(vals: [i64; 8], p: i16, pinv_scalar: i16) -> Self {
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

    pub(crate) fn splat(val: i64, p: i16, pinv_scalar: i16) -> Self {
        Self::from_vals([val; 8], p, pinv_scalar)
    }
}

