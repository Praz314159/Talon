//! High-performance SIMD-vectorized extension fields F_{p^e} (>135-bit soundness)
//! for our 14-16-bit CRT primes.
//!
//! Features:
//! - 16-byte aligned 12-lane backing storage (`MAX_EXT_DEG = 12`; active degree `fp.deg` is 9 or 10,
//!   trailing lanes guaranteed 0) so ARM64 NEON operates on 3 aligned 128-bit vectors with ZERO
//!   branches and x86-64 AVX-512 operates on 1 single masked 512-bit register!
//! - Single-pass branchless trinomial reduction `X^d = -X - c_const` using `mul_bias` (10 Barrett
//!   reductions per `mul`/`square` instead of 19, zero hardware divisions!).
//! - Even/odd register-resident NEON `vmlal_u32` convolution for `mul` and `square`.
//! - Unreduced lazy `[u64; 12]` SIMD accumulator `ExtAcc` for sumcheck inner loops.
//!
//! Provably irreducible trinomials X^e + X + c over F_p:
//! - p = 12289, e = 10 (135.9 bits): X^10 + X + 4
//! - p = 18433, e = 10 (141.7 bits): X^10 + X + 25
//! - p = 40961, e =  9 (137.9 bits): X^9  + X + 15
//! - p = 59393, e =  9 (142.7 bits): X^9  + X + 14

#[inline]
pub const fn mod_pow_const(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1u64;
    base %= m;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = ((acc as u128 * base as u128) % (m as u128)) as u64;
        }
        base = ((base as u128 * base as u128) % (m as u128)) as u64;
        exp >>= 1;
    }
    acc
}

#[inline]
pub const fn mod_inv_const(a: u64, p: u64) -> u64 {
    mod_pow_const(a, p - 2, p)
}

#[inline]
pub const fn center_u32(v: u32, p: u32) -> i32 {
    if v > p / 2 {
        (v as i64 - p as i64) as i32
    } else {
        v as i32
    }
}

/// Backing SIMD-aligned lane count (3 × 4-lane NEON vectors; active degree is `fp.deg <= 10`,
/// trailing lanes `fp.deg..12` are always 0).
pub const MAX_EXT_DEG: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtFieldParams {
    pub p: u32,
    pub deg: usize,
    /// Irreducible modulus X^deg + X + c_const
    pub c_const: u32,
    /// Precomputed floor(2^64 / p) for division-free Barrett reduction of u64 values < 2^48
    pub barrett_mu: u64,
    /// Precomputed floor(2^32 / p) for division-free 32-bit Barrett reduction of u32 products
    pub barrett_mu32: u32,
    /// Exact positive multiple of `p` >= 2^42 - p so trinomial subtraction stays non-negative
    pub mul_bias: u64,
}

impl ExtFieldParams {
    pub const F_12289: Self = Self::new(12289, 10, 4);
    pub const F_18433: Self = Self::new(18433, 10, 25);
    pub const F_40961: Self = Self::new(40961, 9, 15);
    pub const F_59393: Self = Self::new(59393, 9, 14);

    pub const fn new(p: u32, deg: usize, c_const: u32) -> Self {
        let p64 = p as u64;
        let barrett_mu = ((1u128 << 64) / (p as u128)) as u64;
        let barrett_mu32 = ((1u64 << 32) / p64) as u32;
        let mul_bias = ((1u64 << 42) / p64) * p64;
        Self {
            p,
            deg,
            c_const,
            barrett_mu,
            barrett_mu32,
            mul_bias,
        }
    }

    pub const fn for_prime(p: u32) -> Self {
        match p {
            12289 => Self::F_12289,
            18433 => Self::F_18433,
            40961 => Self::F_40961,
            59393 => Self::F_59393,
            _ => panic!("unsupported CRT prime"),
        }
    }

    /// Division-free exact reduction of any `x: u64` (`x < 2^48`) modulo `self.p` into `[0, p)`.
    /// Proof: `x - q*p < p + x*p/2^64 < p + 1` for `p < 2^16, x < 2^48`, so 1 subtract is exact.
    #[inline(always)]
    pub fn reduce_u64(self, x: u64) -> u32 {
        let q = (((x as u128) * (self.barrett_mu as u128)) >> 64) as u64;
        let p64 = self.p as u64;
        let r = x - q * p64;
        (if r >= p64 { r - p64 } else { r }) as u32
    }

    /// Division-free exact reduction of any `x: u32` modulo `self.p` into `[0, p)`.
    #[inline(always)]
    pub fn reduce_u32(self, x: u32) -> u32 {
        let q = (((x as u64) * (self.barrett_mu32 as u64)) >> 32) as u32;
        let r = x - q * self.p;
        if r >= self.p { r - self.p } else { r }
    }

    #[inline(always)]
    pub fn reduce_i64(self, x: i64) -> u32 {
        if x >= 0 {
            self.reduce_u64(x as u64)
        } else {
            let r = self.reduce_u64(x.unsigned_abs());
            if r == 0 { 0 } else { self.p - r }
        }
    }
}

/// Element of F_{p^e} represented as coefficients `[c_0, ..., c_{e-1}]` in `[0, p)`
/// (with trailing lanes `e..12` always 0, 16-byte aligned for NEON/AVX-512).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct ExtElem {
    pub c: [u32; MAX_EXT_DEG],
}

/// Unreduced lazy SIMD accumulator in `[u64; 12]` for summing millions of `ExtElem`s
/// with ZERO modular reductions inside the loop!
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtAcc {
    pub c: [u64; MAX_EXT_DEG],
}

impl ExtAcc {
    pub const ZERO: Self = Self {
        c: [0; MAX_EXT_DEG],
    };

    #[inline(always)]
    pub fn add_assign(&mut self, rhs: ExtElem, _deg: usize) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let ap = self.c.as_mut_ptr();
            let bp = rhs.c.as_ptr();
            let b0 = vld1q_u32(bp);
            let b1 = vld1q_u32(bp.add(4));
            let b2 = vld1q_u32(bp.add(8));
            vst1q_u64(ap, vaddw_u32(vld1q_u64(ap), vget_low_u32(b0)));
            vst1q_u64(ap.add(2), vaddw_high_u32(vld1q_u64(ap.add(2)), b0));
            vst1q_u64(ap.add(4), vaddw_u32(vld1q_u64(ap.add(4)), vget_low_u32(b1)));
            vst1q_u64(ap.add(6), vaddw_high_u32(vld1q_u64(ap.add(6)), b1));
            vst1q_u64(ap.add(8), vaddw_u32(vld1q_u64(ap.add(8)), vget_low_u32(b2)));
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..10 {
                self.c[i] += rhs.c[i] as u64;
            }
        }
    }

    #[inline(always)]
    pub fn add_acc(&mut self, rhs: &Self, _deg: usize) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let ap = self.c.as_mut_ptr();
            let bp = rhs.c.as_ptr();
            vst1q_u64(ap, vaddq_u64(vld1q_u64(ap), vld1q_u64(bp)));
            vst1q_u64(
                ap.add(2),
                vaddq_u64(vld1q_u64(ap.add(2)), vld1q_u64(bp.add(2))),
            );
            vst1q_u64(
                ap.add(4),
                vaddq_u64(vld1q_u64(ap.add(4)), vld1q_u64(bp.add(4))),
            );
            vst1q_u64(
                ap.add(6),
                vaddq_u64(vld1q_u64(ap.add(6)), vld1q_u64(bp.add(6))),
            );
            vst1q_u64(
                ap.add(8),
                vaddq_u64(vld1q_u64(ap.add(8)), vld1q_u64(bp.add(8))),
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..10 {
                self.c[i] += rhs.c[i];
            }
        }
    }

    /// Add `elem * s` where `s: u32` (`s < p`) without reducing!
    #[inline(always)]
    pub fn add_scaled_u32(&mut self, elem: ExtElem, s: u32, _deg: usize) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let ap = self.c.as_mut_ptr();
            let bp = elem.c.as_ptr();
            let vs2 = vdup_n_u32(s);
            let vs4 = vdupq_n_u32(s);
            let b0 = vld1q_u32(bp);
            let b1 = vld1q_u32(bp.add(4));
            let b2 = vld1q_u32(bp.add(8));
            vst1q_u64(ap, vmlal_u32(vld1q_u64(ap), vget_low_u32(b0), vs2));
            vst1q_u64(ap.add(2), vmlal_high_u32(vld1q_u64(ap.add(2)), b0, vs4));
            vst1q_u64(
                ap.add(4),
                vmlal_u32(vld1q_u64(ap.add(4)), vget_low_u32(b1), vs2),
            );
            vst1q_u64(ap.add(6), vmlal_high_u32(vld1q_u64(ap.add(6)), b1, vs4));
            vst1q_u64(
                ap.add(8),
                vmlal_u32(vld1q_u64(ap.add(8)), vget_low_u32(b2), vs2),
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let sv = s as u64;
            for i in 0..10 {
                self.c[i] += (elem.c[i] as u64) * sv;
            }
        }
    }

    /// Add `elem * (s mod p)` using ONLY 1 scalar reduction for `s` + lazy SIMD MAC (ZERO per-lane Barretts!).
    #[inline(always)]
    pub fn add_scaled_i64(&mut self, elem: ExtElem, s: i64, fp: ExtFieldParams) {
        let sm = fp.reduce_i64(s);
        if sm != 0 {
            self.add_scaled_u32(elem, sm, fp.deg);
        }
    }

    #[inline(always)]
    pub fn finalize(self, fp: ExtFieldParams) -> ExtElem {
        let mut out = [0u32; MAX_EXT_DEG];
        for i in 0..fp.deg {
            out[i] = fp.reduce_u64(self.c[i]);
        }
        ExtElem { c: out }
    }
}

impl ExtElem {
    pub const ZERO: Self = Self {
        c: [0; MAX_EXT_DEG],
    };

    #[inline(always)]
    pub fn one() -> Self {
        let mut c = [0u32; MAX_EXT_DEG];
        c[0] = 1;
        Self { c }
    }

    #[inline(always)]
    pub fn from_base(val: u32, fp: ExtFieldParams) -> Self {
        let mut c = [0u32; MAX_EXT_DEG];
        c[0] = if val < fp.p { val } else { fp.reduce_u32(val) };
        Self { c }
    }

    #[inline(always)]
    pub fn from_i64(val: i64, fp: ExtFieldParams) -> Self {
        let mut c = [0u32; MAX_EXT_DEG];
        c[0] = fp.reduce_i64(val);
        Self { c }
    }

    #[inline(always)]
    pub fn is_zero(&self, fp: ExtFieldParams) -> bool {
        let mut acc = 0u32;
        for i in 0..fp.deg {
            acc |= self.c[i];
        }
        acc == 0
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn add(self, rhs: Self, fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let vp = vdupq_n_u32(fp.p);
            let ap = self.c.as_ptr();
            let bp = rhs.c.as_ptr();
            let op = out.as_mut_ptr();
            macro_rules! add4 {
                ($off:expr) => {{
                    let s = vaddq_u32(vld1q_u32(ap.add($off)), vld1q_u32(bp.add($off)));
                    let ge = vcgeq_u32(s, vp);
                    vst1q_u32(op.add($off), vsubq_u32(s, vandq_u32(ge, vp)));
                }};
            }
            add4!(0);
            add4!(4);
            add4!(8);
            Self { c: out }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use std::arch::x86_64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let mask: __mmask16 = (1u16 << fp.deg) - 1;
            let vp = _mm512_set1_epi32(fp.p as i32);
            let va = _mm512_maskz_loadu_epi32(mask, self.c.as_ptr() as *const i32);
            let vb = _mm512_maskz_loadu_epi32(mask, rhs.c.as_ptr() as *const i32);
            let s = _mm512_add_epi32(va, vb);
            let ge = _mm512_cmpge_epu32_mask(s, vp);
            let r = _mm512_mask_sub_epi32(s, ge, s, vp);
            _mm512_mask_storeu_epi32(out.as_mut_ptr() as *mut i32, mask, r);
            Self { c: out }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx512f")
        )))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            let p = fp.p;
            for i in 0..fp.deg {
                let s = self.c[i] + rhs.c[i];
                out[i] = if s >= p { s - p } else { s };
            }
            Self { c: out }
        }
    }

    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn sub(self, rhs: Self, fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let vp = vdupq_n_u32(fp.p);
            let ap = self.c.as_ptr();
            let bp = rhs.c.as_ptr();
            let op = out.as_mut_ptr();
            macro_rules! sub4 {
                ($off:expr) => {{
                    let a = vld1q_u32(ap.add($off));
                    let b = vld1q_u32(bp.add($off));
                    let lt = vcltq_u32(a, b);
                    vst1q_u32(op.add($off), vaddq_u32(vsubq_u32(a, b), vandq_u32(lt, vp)));
                }};
            }
            sub4!(0);
            sub4!(4);
            sub4!(8);
            Self { c: out }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
        unsafe {
            use std::arch::x86_64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let mask: __mmask16 = (1u16 << fp.deg) - 1;
            let vp = _mm512_set1_epi32(fp.p as i32);
            let va = _mm512_maskz_loadu_epi32(mask, self.c.as_ptr() as *const i32);
            let vb = _mm512_maskz_loadu_epi32(mask, rhs.c.as_ptr() as *const i32);
            let lt = _mm512_cmplt_epu32_mask(va, vb);
            let d = _mm512_sub_epi32(va, vb);
            let r = _mm512_mask_add_epi32(d, lt, d, vp);
            _mm512_mask_storeu_epi32(out.as_mut_ptr() as *mut i32, mask, r);
            Self { c: out }
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            all(target_arch = "x86_64", target_feature = "avx512f")
        )))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            let p = fp.p;
            for i in 0..fp.deg {
                out[i] = if self.c[i] >= rhs.c[i] {
                    self.c[i] - rhs.c[i]
                } else {
                    self.c[i] + p - rhs.c[i]
                };
            }
            Self { c: out }
        }
    }

    #[inline(always)]
    pub fn neg(self, fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let vp = vdupq_n_u32(fp.p);
            let ap = self.c.as_ptr();
            let op = out.as_mut_ptr();
            macro_rules! neg4 {
                ($off:expr) => {{
                    let a = vld1q_u32(ap.add($off));
                    let nz = vtstq_u32(a, a);
                    vst1q_u32(op.add($off), vandq_u32(vsubq_u32(vp, a), nz));
                }};
            }
            neg4!(0);
            neg4!(4);
            neg4!(8);
            Self { c: out }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            let p = fp.p;
            for i in 0..fp.deg {
                out[i] = if self.c[i] == 0 { 0 } else { p - self.c[i] };
            }
            Self { c: out }
        }
    }

    /// Division-free base-field scaling `self * s` (`s in [0, p)`).
    /// Exploits `p^2 < 2^32` for all 4 CRT primes (`<= 59393^2 = 3.53e9 < 2^32`) for 32-bit SIMD Barrett!
    #[inline(always)]
    pub fn scale_base(self, s: u32, fp: ExtFieldParams) -> Self {
        let sv = if s < fp.p { s } else { fp.reduce_u32(s) };
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let mut out = [0u32; MAX_EXT_DEG];
            let vs = vdupq_n_u32(sv);
            let vmu2 = vdup_n_u32(fp.barrett_mu32);
            let vmu4 = vdupq_n_u32(fp.barrett_mu32);
            let vp = vdupq_n_u32(fp.p);
            let ap = self.c.as_ptr();
            let op = out.as_mut_ptr();
            macro_rules! scale4 {
                ($off:expr) => {{
                    let prod = vmulq_u32(vld1q_u32(ap.add($off)), vs);
                    let q_lo = vshrn_n_u64(vmull_u32(vget_low_u32(prod), vmu2), 32);
                    let q_hi = vshrn_n_u64(vmull_high_u32(prod, vmu4), 32);
                    let q = vcombine_u32(q_lo, q_hi);
                    let r = vmlsq_u32(prod, q, vp);
                    let ge = vcgeq_u32(r, vp);
                    vst1q_u32(op.add($off), vsubq_u32(r, vandq_u32(ge, vp)));
                }};
            }
            scale4!(0);
            scale4!(4);
            scale4!(8);
            Self { c: out }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            for i in 0..fp.deg {
                out[i] = fp.reduce_u32(self.c[i] * sv);
            }
            Self { c: out }
        }
    }

    /// Fast 4-term linear combination `sum_{k=0}^{3} w[k] * c[k]` over `F_{12289^{10}}`
    /// where `c[k] < 12289`. Since `4 * 12288^2 = 6.04e8 < 2^30 << 2^32`, runs in pure 32-bit 4-lane NEON!
    #[inline(always)]
    pub fn lincomb4_u32_12289(w: [Self; 4], c: [u32; 4], fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let vc0 = vdupq_n_u32(c[0]);
            let vc1 = vdupq_n_u32(c[1]);
            let vc2 = vdupq_n_u32(c[2]);
            let vc3 = vdupq_n_u32(c[3]);
            let vp = vdupq_n_u32(fp.p);
            let vmu2 = vdup_n_u32(fp.barrett_mu32);
            let vmu4 = vdupq_n_u32(fp.barrett_mu32);
            let mut out = [0u32; MAX_EXT_DEG];
            let op = out.as_mut_ptr();
            macro_rules! lc4 {
                ($off:expr) => {{
                    let mut acc = vmulq_u32(vld1q_u32(w[0].c.as_ptr().add($off)), vc0);
                    acc = vmlaq_u32(acc, vld1q_u32(w[1].c.as_ptr().add($off)), vc1);
                    acc = vmlaq_u32(acc, vld1q_u32(w[2].c.as_ptr().add($off)), vc2);
                    acc = vmlaq_u32(acc, vld1q_u32(w[3].c.as_ptr().add($off)), vc3);
                    let q_lo = vshrn_n_u64(vmull_u32(vget_low_u32(acc), vmu2), 32);
                    let q_hi = vshrn_n_u64(vmull_high_u32(acc, vmu4), 32);
                    let q = vcombine_u32(q_lo, q_hi);
                    let r = vmlsq_u32(acc, q, vp);
                    let ge = vcgeq_u32(r, vp);
                    vst1q_u32(op.add($off), vsubq_u32(r, vandq_u32(ge, vp)));
                }};
            }
            lc4!(0);
            lc4!(4);
            lc4!(8);
            Self { c: out }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            for i in 0..10 {
                let s = w[0].c[i] * c[0] + w[1].c[i] * c[1] + w[2].c[i] * c[2] + w[3].c[i] * c[3];
                out[i] = fp.reduce_u32(s);
            }
            Self { c: out }
        }
    }

    /// Fast 8-term linear combination `sum_{k=0}^{7} w[k] * c[k]` over `F_{12289^{10}}`
    /// where `c[k] < 12289`. Since `8 * 12288^2 = 1.21e9 < 2^31 << 2^32`, runs in pure 32-bit 4-lane NEON!
    #[inline(always)]
    pub fn lincomb8_u32_12289(w: &[Self; 8], c: [u32; 8], fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let vc0 = vdupq_n_u32(c[0]);
            let vc1 = vdupq_n_u32(c[1]);
            let vc2 = vdupq_n_u32(c[2]);
            let vc3 = vdupq_n_u32(c[3]);
            let vc4 = vdupq_n_u32(c[4]);
            let vc5 = vdupq_n_u32(c[5]);
            let vc6 = vdupq_n_u32(c[6]);
            let vc7 = vdupq_n_u32(c[7]);
            let vp = vdupq_n_u32(fp.p);
            let vmu2 = vdup_n_u32(fp.barrett_mu32);
            let vmu4 = vdupq_n_u32(fp.barrett_mu32);
            let mut out = [0u32; MAX_EXT_DEG];
            let op = out.as_mut_ptr();
            macro_rules! lc8 {
                ($off:expr) => {{
                    let mut acc = vmulq_u32(vld1q_u32(w[0].c.as_ptr().add($off)), vc0);
                    acc = vmlaq_u32(acc, vld1q_u32(w[1].c.as_ptr().add($off)), vc1);
                    acc = vmlaq_u32(acc, vld1q_u32(w[2].c.as_ptr().add($off)), vc2);
                    acc = vmlaq_u32(acc, vld1q_u32(w[3].c.as_ptr().add($off)), vc3);
                    acc = vmlaq_u32(acc, vld1q_u32(w[4].c.as_ptr().add($off)), vc4);
                    acc = vmlaq_u32(acc, vld1q_u32(w[5].c.as_ptr().add($off)), vc5);
                    acc = vmlaq_u32(acc, vld1q_u32(w[6].c.as_ptr().add($off)), vc6);
                    acc = vmlaq_u32(acc, vld1q_u32(w[7].c.as_ptr().add($off)), vc7);
                    let q_lo = vshrn_n_u64(vmull_u32(vget_low_u32(acc), vmu2), 32);
                    let q_hi = vshrn_n_u64(vmull_high_u32(acc, vmu4), 32);
                    let q = vcombine_u32(q_lo, q_hi);
                    let r = vmlsq_u32(acc, q, vp);
                    let ge = vcgeq_u32(r, vp);
                    vst1q_u32(op.add($off), vsubq_u32(r, vandq_u32(ge, vp)));
                }};
            }
            lc8!(0);
            lc8!(4);
            lc8!(8);
            Self { c: out }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut out = [0u32; MAX_EXT_DEG];
            for i in 0..10 {
                let mut s = 0u32;
                for k in 0..8 {
                    s += w[k].c[i] * c[k];
                }
                out[i] = fp.reduce_u32(s);
            }
            Self { c: out }
        }
    }

    #[inline(always)]
    pub fn scale_i64(self, s: i64, fp: ExtFieldParams) -> Self {
        self.scale_base(fp.reduce_i64(s), fp)
    }

    /// Division-free, branchless extension-field multiplication modulo `X^deg + X + c_const`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn mul(self, rhs: Self, fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if fp.p == 12289 && fp.deg == 10 {
                unsafe { self.mul_neon_12289_d10(rhs, fp) }
            } else if fp.deg == 10 {
                unsafe { self.mul_neon_d10(rhs, fp) }
            } else {
                unsafe { self.mul_neon_d9(rhs, fp) }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            if fp.deg == 10 {
                self.mul_const::<10>(rhs, fp)
            } else {
                self.mul_const::<9>(rhs, fp)
            }
        }
    }

    /// Specialized branchless squaring `self * self`.
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub fn square(self, fp: ExtFieldParams) -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if fp.p == 12289 && fp.deg == 10 {
                return unsafe { self.mul_neon_12289_d10(self, fp) };
            }
        }
        if fp.deg == 10 {
            self.square_const::<10>(fp)
        } else {
            self.square_const::<9>(fp)
        }
    }

    /// 100% register-resident 4-lane 32-bit NEON multiplication for `F_{12289^{10}} = F_{12289}[X]/(X^{10} + X + 4)`:
    /// Since `10 * 12288^2 = 1.51e9 < 2^31`, the ENTIRE degree-18 convolution fits in 5 `uint32x4_t` registers
    /// with ZERO stack spills, ZERO 64-bit widening, and pure 4-lane NEON Barrett + shift trinomial reduction!
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn mul_neon_12289_d10(self, rhs: Self, fp: ExtFieldParams) -> Self {
        use std::arch::aarch64::*;
        unsafe {
            let ap = self.c.as_ptr();
            let bp = rhs.c.as_ptr();
            let a0 = vld1q_u32(ap);
            let a1 = vld1q_u32(ap.add(4));
            let a2 = vld1q_u32(ap.add(8));
            let b0_0 = vld1q_u32(bp);
            let b1_0 = vld1q_u32(bp.add(4));
            let b2_0 = vld1q_u32(bp.add(8));
            let zero = vdupq_n_u32(0);

            // 1-, 2-, 3-lane shifted copies of `b` (all in NEON registers!)
            let b0_1 = vextq_u32::<3>(zero, b0_0);
            let b1_1 = vextq_u32::<3>(b0_0, b1_0);
            let b2_1 = vextq_u32::<3>(b1_0, b2_0);

            let b0_2 = vextq_u32::<2>(zero, b0_0);
            let b1_2 = vextq_u32::<2>(b0_0, b1_0);
            let b2_2 = vextq_u32::<2>(b1_0, b2_0);

            let b0_3 = vextq_u32::<1>(zero, b0_0);
            let b1_3 = vextq_u32::<1>(b0_0, b1_0);
            let b2_3 = vextq_u32::<1>(b1_0, b2_0);
            let b3_3 = vextq_u32::<1>(b2_0, zero);

            // 32 register-resident 4-lane `vmulq`/`vmlaq_laneq_u32` ops!
            let mut p0 = vmulq_laneq_u32::<0>(b0_0, a0);
            let mut p1 = vmulq_laneq_u32::<0>(b1_0, a0);
            let mut p2 = vmulq_laneq_u32::<0>(b2_0, a0);

            p0 = vmlaq_laneq_u32::<1>(p0, b0_1, a0);
            p1 = vmlaq_laneq_u32::<1>(p1, b1_1, a0);
            p2 = vmlaq_laneq_u32::<1>(p2, b2_1, a0);

            p0 = vmlaq_laneq_u32::<2>(p0, b0_2, a0);
            p1 = vmlaq_laneq_u32::<2>(p1, b1_2, a0);
            p2 = vmlaq_laneq_u32::<2>(p2, b2_2, a0);

            p0 = vmlaq_laneq_u32::<3>(p0, b0_3, a0);
            p1 = vmlaq_laneq_u32::<3>(p1, b1_3, a0);
            p2 = vmlaq_laneq_u32::<3>(p2, b2_3, a0);
            let mut p3 = vmulq_laneq_u32::<3>(b3_3, a0);

            p1 = vmlaq_laneq_u32::<0>(p1, b0_0, a1);
            p2 = vmlaq_laneq_u32::<0>(p2, b1_0, a1);
            p3 = vmlaq_laneq_u32::<0>(p3, b2_0, a1);

            p1 = vmlaq_laneq_u32::<1>(p1, b0_1, a1);
            p2 = vmlaq_laneq_u32::<1>(p2, b1_1, a1);
            p3 = vmlaq_laneq_u32::<1>(p3, b2_1, a1);

            p1 = vmlaq_laneq_u32::<2>(p1, b0_2, a1);
            p2 = vmlaq_laneq_u32::<2>(p2, b1_2, a1);
            p3 = vmlaq_laneq_u32::<2>(p3, b2_2, a1);

            p1 = vmlaq_laneq_u32::<3>(p1, b0_3, a1);
            p2 = vmlaq_laneq_u32::<3>(p2, b1_3, a1);
            p3 = vmlaq_laneq_u32::<3>(p3, b2_3, a1);
            let mut p4 = vmulq_laneq_u32::<3>(b3_3, a1);

            p2 = vmlaq_laneq_u32::<0>(p2, b0_0, a2);
            p3 = vmlaq_laneq_u32::<0>(p3, b1_0, a2);
            p4 = vmlaq_laneq_u32::<0>(p4, b2_0, a2);

            p2 = vmlaq_laneq_u32::<1>(p2, b0_1, a2);
            p3 = vmlaq_laneq_u32::<1>(p3, b1_1, a2);
            p4 = vmlaq_laneq_u32::<1>(p4, b2_1, a2);

            // Exact 4-lane NEON Barrett reduction mod 12289 for any `u32`:
            let vp = vdupq_n_u32(fp.p);
            let vmu2 = vdup_n_u32(fp.barrett_mu32);
            let vmu4 = vdupq_n_u32(fp.barrett_mu32);
            macro_rules! barrett4 {
                ($x:expr) => {{
                    let q_lo = vshrn_n_u64(vmull_u32(vget_low_u32($x), vmu2), 32);
                    let q_hi = vshrn_n_u64(vmull_high_u32($x, vmu4), 32);
                    let q = vcombine_u32(q_lo, q_hi);
                    let r = vmlsq_u32($x, q, vp);
                    let ge = vcgeq_u32(r, vp);
                    vsubq_u32(r, vandq_u32(ge, vp))
                }};
            }

            let r0 = barrett4!(p0);
            let r1 = barrett4!(p1);
            let r2 = barrett4!(p2);
            let r3 = barrett4!(p3);
            let r4 = barrett4!(p4);

            // Trinomial reduction `X^10 + X + 4 = 0`:
            // lo = [r0..r9, 0, 0], hi = [r10..r18, 0, 0, 0], hi_s = [0, r10..r18, 0, 0]
            let hi0 = vextq_u32::<2>(r2, r3); // [r10, r11, r12, r13]
            let hi1 = vextq_u32::<2>(r3, r4); // [r14, r15, r16, r17]
            let hi2 = vextq_u32::<2>(r4, zero); // [r18, 0, 0, 0]

            let hi_s0 = vextq_u32::<3>(zero, hi0); // [0, r10, r11, r12]
            let hi_s1 = vextq_u32::<3>(hi0, hi1); // [r13, r14, r15, r16]
            let hi_s2 = vextq_u32::<3>(hi1, hi2); // [r17, r18, 0, 0]

            // Mask lo2 = [r8, r9, 0, 0]
            let lo2 = vcombine_u32(vget_low_u32(r2), vdup_n_u32(0));
            let v5p = vdupq_n_u32(5 * fp.p);

            let t0 = vsubq_u32(vsubq_u32(vaddq_u32(r0, v5p), hi_s0), vshlq_n_u32::<2>(hi0));
            let t1 = vsubq_u32(vsubq_u32(vaddq_u32(r1, v5p), hi_s1), vshlq_n_u32::<2>(hi1));
            let t2 = vsubq_u32(vsubq_u32(vaddq_u32(lo2, v5p), hi_s2), vshlq_n_u32::<2>(hi2));

            let mut out = [0u32; MAX_EXT_DEG];
            let op = out.as_mut_ptr();
            vst1q_u32(op, barrett4!(t0));
            vst1q_u32(op.add(4), barrett4!(t1));
            vst1q_u32(op.add(8), barrett4!(t2));
            Self { c: out }
        }
    }

    /// Single-pass branchless trinomial reduction for `D = 9` or `D = 10` (`X^D + X + c_const = 0`):
    /// Only `D` Barrett reductions total (down from `2D - 1`)!
    #[inline(always)]
    fn finish_trinomial<const D: usize>(prod: &[u64; 20], fp: ExtFieldParams) -> Self {
        let cc = fp.c_const as u64;
        let bias = fp.mul_bias;
        let mut out = [0u32; MAX_EXT_DEG];
        // i = 0: prod[0] - cc * prod[D]
        out[0] = fp.reduce_u64(prod[0] + bias - cc * prod[D]);
        // i = 1..D-1: prod[i] - prod[i + D - 1] - cc * prod[i + D]
        let mut i = 1;
        while i < D - 1 {
            out[i] = fp.reduce_u64(prod[i] + bias - prod[i + D - 1] - cc * prod[i + D]);
            i += 1;
        }
        // i = D-1: prod[D-1] - prod[2*D - 2] (prod[2*D - 1] == 0)
        out[D - 1] = fp.reduce_u64(prod[D - 1] + bias - prod[2 * D - 2]);
        Self { c: out }
    }

    #[cfg(not(target_arch = "aarch64"))]
    #[inline(always)]
    fn mul_const<const D: usize>(self, rhs: Self, fp: ExtFieldParams) -> Self {
        let mut prod = [0u64; 20];
        let mut i = 0;
        while i < D {
            let ai = self.c[i] as u64;
            let mut j = 0;
            while j < D {
                prod[i + j] += ai * (rhs.c[j] as u64);
                j += 1;
            }
            i += 1;
        }
        Self::finish_trinomial::<D>(&prod, fp)
    }

    #[inline(always)]
    fn square_const<const D: usize>(self, fp: ExtFieldParams) -> Self {
        let mut prod = [0u64; 20];
        let mut i = 0;
        while i < D {
            let ai = self.c[i] as u64;
            prod[2 * i] += ai * ai;
            let ai2 = ai << 1;
            let mut j = i + 1;
            while j < D {
                prod[i + j] += ai2 * (self.c[j] as u64);
                j += 1;
            }
            i += 1;
        }
        Self::finish_trinomial::<D>(&prod, fp)
    }

    /// Register-resident NEON even/odd `vmlal_u32` convolution for `deg = 10` (F_{12289^10}, F_{18433^10}).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn mul_neon_d10(self, rhs: Self, fp: ExtFieldParams) -> Self {
        use std::arch::aarch64::*;
        unsafe {
            let bp = rhs.c.as_ptr();
            let b0 = vld1q_u32(bp); // [b0, b1, b2, b3]
            let b1 = vld1q_u32(bp.add(4)); // [b4, b5, b6, b7]
            let b2 = vld1q_u32(bp.add(8)); // [b8, b9, 0,  0 ]
            // Split b into even [b0,b2,b4,b6], [b8,0] and odd [b1,b3,b5,b7], [b9,0]
            let be0 = vuzp1q_u32(b0, b1); // [b0, b2, b4, b6]
            let bo0 = vuzp2q_u32(b0, b1); // [b1, b3, b5, b7]
            let be0_lo = vget_low_u32(be0);
            let bo0_lo = vget_low_u32(bo0);
            let be1 = vuzp1_u32(vget_low_u32(b2), vdup_n_u32(0)); // [b8, 0]
            let bo1 = vuzp2_u32(vget_low_u32(b2), vdup_n_u32(0)); // [b9, 0]

            // 10 register-resident uint64x2_t accumulators:
            // pe[0..5] hold prod[0,2], [4,6], [8,10], [12,14], [16,18]
            // po[0..5] hold prod[1,3], [5,7], [9,11], [13,15], [17,19]
            let mut pe = [vdupq_n_u64(0); 5];
            let mut po = [vdupq_n_u64(0); 5];

            // Accumulate even rows a[2k] and odd rows a[2k+1]
            // Even i = 2*k contributes to pe[k..k+3] and po[k..k+3] (with 1-lane shifts for odd k!).
            // To keep all stores/adds lane-aligned, accumulate 5 pairs directly into [u64; 20] via
            // 2-lane NEON vmlal_u32 on aligned even/odd arrays `[u64; 10]`!
            let mut e_arr = [0u64; 10]; // prod[2*m]
            let mut o_arr = [0u64; 10]; // prod[2*m + 1]
            let ep = e_arr.as_mut_ptr();
            let op = o_arr.as_mut_ptr();

            // k = 0 (a0, a1)
            let a0_2 = vdup_n_u32(self.c[0]);
            let a0_4 = vdupq_n_u32(self.c[0]);
            pe[0] = vmull_u32(be0_lo, a0_2);
            pe[1] = vmull_high_u32(be0, a0_4);
            pe[2] = vmull_u32(be1, a0_2);
            po[0] = vmull_u32(bo0_lo, a0_2);
            po[1] = vmull_high_u32(bo0, a0_4);
            po[2] = vmull_u32(bo1, a0_2);

            let a1_2 = vdup_n_u32(self.c[1]);
            let a1_4 = vdupq_n_u32(self.c[1]);
            po[0] = vmlal_u32(po[0], be0_lo, a1_2);
            po[1] = vmlal_high_u32(po[1], be0, a1_4);
            po[2] = vmlal_u32(po[2], be1, a1_2);
            // Odd * Odd shifts e_arr by +1 u64 element!
            vst1q_u64(ep, pe[0]);
            vst1q_u64(ep.add(2), pe[1]);
            vst1q_u64(ep.add(4), pe[2]);
            vst1q_u64(op, po[0]);
            vst1q_u64(op.add(2), po[1]);
            vst1q_u64(op.add(4), po[2]);

            macro_rules! add_odd_x_odd {
                ($base:expr, $a2:expr, $a4:expr) => {{
                    vst1q_u64(
                        ep.add($base),
                        vmlal_u32(vld1q_u64(ep.add($base)), bo0_lo, $a2),
                    );
                    vst1q_u64(
                        ep.add($base + 2),
                        vmlal_high_u32(vld1q_u64(ep.add($base + 2)), bo0, $a4),
                    );
                    vst1q_u64(
                        ep.add($base + 4),
                        vmlal_u32(vld1q_u64(ep.add($base + 4)), bo1, $a2),
                    );
                }};
            }
            macro_rules! add_even_row {
                ($k:expr) => {{
                    let a2 = vdup_n_u32(self.c[2 * $k]);
                    let a4 = vdupq_n_u32(self.c[2 * $k]);
                    vst1q_u64(ep.add($k), vmlal_u32(vld1q_u64(ep.add($k)), be0_lo, a2));
                    vst1q_u64(
                        ep.add($k + 2),
                        vmlal_high_u32(vld1q_u64(ep.add($k + 2)), be0, a4),
                    );
                    vst1q_u64(
                        ep.add($k + 4),
                        vmlal_u32(vld1q_u64(ep.add($k + 4)), be1, a2),
                    );
                    vst1q_u64(op.add($k), vmlal_u32(vld1q_u64(op.add($k)), bo0_lo, a2));
                    vst1q_u64(
                        op.add($k + 2),
                        vmlal_high_u32(vld1q_u64(op.add($k + 2)), bo0, a4),
                    );
                    vst1q_u64(
                        op.add($k + 4),
                        vmlal_u32(vld1q_u64(op.add($k + 4)), bo1, a2),
                    );
                }};
            }
            macro_rules! add_odd_row {
                ($k:expr) => {{
                    let a2 = vdup_n_u32(self.c[2 * $k + 1]);
                    let a4 = vdupq_n_u32(self.c[2 * $k + 1]);
                    vst1q_u64(op.add($k), vmlal_u32(vld1q_u64(op.add($k)), be0_lo, a2));
                    vst1q_u64(
                        op.add($k + 2),
                        vmlal_high_u32(vld1q_u64(op.add($k + 2)), be0, a4),
                    );
                    vst1q_u64(
                        op.add($k + 4),
                        vmlal_u32(vld1q_u64(op.add($k + 4)), be1, a2),
                    );
                    add_odd_x_odd!($k + 1, a2, a4);
                }};
            }

            add_odd_x_odd!(1, a1_2, a1_4);
            add_even_row!(1);
            add_odd_row!(1);
            add_even_row!(2);
            add_odd_row!(2);
            add_even_row!(3);
            add_odd_row!(3);
            add_even_row!(4);
            // k = 4 odd (a9): o_arr[4..9] += a9 * be[0..5], e_arr[5..10] += a9 * bo[0..5]
            let a9_2 = vdup_n_u32(self.c[9]);
            let a9_4 = vdupq_n_u32(self.c[9]);
            vst1q_u64(op.add(4), vmlal_u32(vld1q_u64(op.add(4)), be0_lo, a9_2));
            vst1q_u64(op.add(6), vmlal_high_u32(vld1q_u64(op.add(6)), be0, a9_4));
            o_arr[8] += (self.c[9] as u64) * (rhs.c[8] as u64);
            vst1q_u64(ep.add(5), vmlal_u32(vld1q_u64(ep.add(5)), bo0_lo, a9_2));
            vst1q_u64(ep.add(7), vmlal_high_u32(vld1q_u64(ep.add(7)), bo0, a9_4));
            e_arr[9] += (self.c[9] as u64) * (rhs.c[9] as u64);

            // Single-pass trinomial reduction X^10 + X + cc = 0 directly from e_arr (even) & o_arr (odd)!
            // prod[2m] = e_arr[m], prod[2m+1] = o_arr[m]
            let cc = fp.c_const as u64;
            let bias = fp.mul_bias;
            let mut out = [0u32; MAX_EXT_DEG];
            // i = 0: prod[0] - cc*prod[10] = e[0] - cc*e[5]
            out[0] = fp.reduce_u64(e_arr[0] + bias - cc * e_arr[5]);
            // i = 1: prod[1] - prod[10] - cc*prod[11] = o[0] - e[5] - cc*o[5]
            out[1] = fp.reduce_u64(o_arr[0] + bias - e_arr[5] - cc * o_arr[5]);
            // i = 2: e[1] - o[5] - cc*e[6]
            out[2] = fp.reduce_u64(e_arr[1] + bias - o_arr[5] - cc * e_arr[6]);
            // i = 3: o[1] - e[6] - cc*o[6]
            out[3] = fp.reduce_u64(o_arr[1] + bias - e_arr[6] - cc * o_arr[6]);
            // i = 4: e[2] - o[6] - cc*e[7]
            out[4] = fp.reduce_u64(e_arr[2] + bias - o_arr[6] - cc * e_arr[7]);
            // i = 5: o[2] - e[7] - cc*o[7]
            out[5] = fp.reduce_u64(o_arr[2] + bias - e_arr[7] - cc * o_arr[7]);
            // i = 6: e[3] - o[7] - cc*e[8]
            out[6] = fp.reduce_u64(e_arr[3] + bias - o_arr[7] - cc * e_arr[8]);
            // i = 7: o[3] - e[8] - cc*o[8]
            out[7] = fp.reduce_u64(o_arr[3] + bias - e_arr[8] - cc * o_arr[8]);
            // i = 8: e[4] - o[8] - cc*e[9]
            out[8] = fp.reduce_u64(e_arr[4] + bias - o_arr[8] - cc * e_arr[9]);
            // i = 9: o[4] - e[9] (prod[18] = e_arr[9], prod[19] = 0)
            out[9] = fp.reduce_u64(o_arr[4] + bias - e_arr[9]);
            Self { c: out }
        }
    }

    /// Register-resident NEON even/odd `vmlal_u32` convolution for `deg = 9` (F_{40961^9}, F_{59393^9}).
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    unsafe fn mul_neon_d9(self, rhs: Self, fp: ExtFieldParams) -> Self {
        use std::arch::aarch64::*;
        unsafe {
            let bp = rhs.c.as_ptr();
            let b0 = vld1q_u32(bp); // [b0, b1, b2, b3]
            let b1 = vld1q_u32(bp.add(4)); // [b4, b5, b6, b7]
            let b2 = vld1q_u32(bp.add(8)); // [b8, 0,  0,  0 ]
            let be0 = vuzp1q_u32(b0, b1); // [b0, b2, b4, b6]
            let bo0 = vuzp2q_u32(b0, b1); // [b1, b3, b5, b7]
            let be0_lo = vget_low_u32(be0);
            let bo0_lo = vget_low_u32(bo0);
            let b8 = rhs.c[8] as u64;

            let mut e_arr = [0u64; 10]; // prod[2*m] (active 0..9 -> e_arr[0..9])
            let mut o_arr = [0u64; 10]; // prod[2*m + 1] (active 0..8 -> o_arr[0..8])
            let ep = e_arr.as_mut_ptr();
            let op = o_arr.as_mut_ptr();

            macro_rules! add_even_row9 {
                ($k:expr) => {{
                    let ak = self.c[2 * $k];
                    let a2 = vdup_n_u32(ak);
                    let a4 = vdupq_n_u32(ak);
                    vst1q_u64(ep.add($k), vmlal_u32(vld1q_u64(ep.add($k)), be0_lo, a2));
                    vst1q_u64(
                        ep.add($k + 2),
                        vmlal_high_u32(vld1q_u64(ep.add($k + 2)), be0, a4),
                    );
                    e_arr[$k + 4] += (ak as u64) * b8;
                    vst1q_u64(op.add($k), vmlal_u32(vld1q_u64(op.add($k)), bo0_lo, a2));
                    vst1q_u64(
                        op.add($k + 2),
                        vmlal_high_u32(vld1q_u64(op.add($k + 2)), bo0, a4),
                    );
                }};
            }
            macro_rules! add_odd_row9 {
                ($k:expr) => {{
                    let ak = self.c[2 * $k + 1];
                    let a2 = vdup_n_u32(ak);
                    let a4 = vdupq_n_u32(ak);
                    vst1q_u64(op.add($k), vmlal_u32(vld1q_u64(op.add($k)), be0_lo, a2));
                    vst1q_u64(
                        op.add($k + 2),
                        vmlal_high_u32(vld1q_u64(op.add($k + 2)), be0, a4),
                    );
                    o_arr[$k + 4] += (ak as u64) * b8;
                    vst1q_u64(
                        ep.add($k + 1),
                        vmlal_u32(vld1q_u64(ep.add($k + 1)), bo0_lo, a2),
                    );
                    vst1q_u64(
                        ep.add($k + 3),
                        vmlal_high_u32(vld1q_u64(ep.add($k + 3)), bo0, a4),
                    );
                }};
            }

            let _ = b2;
            add_even_row9!(0);
            add_odd_row9!(0);
            add_even_row9!(1);
            add_odd_row9!(1);
            add_even_row9!(2);
            add_odd_row9!(2);
            add_even_row9!(3);
            add_odd_row9!(3);
            add_even_row9!(4);

            // Single-pass trinomial reduction X^9 + X + cc = 0 directly from e_arr & o_arr!
            // prod[2m] = e_arr[m], prod[2m+1] = o_arr[m], max degree = 16 (e_arr[8])
            let cc = fp.c_const as u64;
            let bias = fp.mul_bias;
            let mut out = [0u32; MAX_EXT_DEG];
            // i = 0: prod[0] - cc*prod[9] = e[0] - cc*o[4]
            out[0] = fp.reduce_u64(e_arr[0] + bias - cc * o_arr[4]);
            // i = 1: prod[1] - prod[9] - cc*prod[10] = o[0] - o[4] - cc*e[5]
            out[1] = fp.reduce_u64(o_arr[0] + bias - o_arr[4] - cc * e_arr[5]);
            // i = 2: prod[2] - prod[10] - cc*prod[11] = e[1] - e[5] - cc*o[5]
            out[2] = fp.reduce_u64(e_arr[1] + bias - e_arr[5] - cc * o_arr[5]);
            // i = 3: prod[3] - prod[11] - cc*prod[12] = o[1] - o[5] - cc*e[6]
            out[3] = fp.reduce_u64(o_arr[1] + bias - o_arr[5] - cc * e_arr[6]);
            // i = 4: prod[4] - prod[12] - cc*prod[13] = e[2] - e[6] - cc*o[6]
            out[4] = fp.reduce_u64(e_arr[2] + bias - e_arr[6] - cc * o_arr[6]);
            // i = 5: prod[5] - prod[13] - cc*prod[14] = o[2] - o[6] - cc*e[7]
            out[5] = fp.reduce_u64(o_arr[2] + bias - o_arr[6] - cc * e_arr[7]);
            // i = 6: prod[6] - prod[14] - cc*prod[15] = e[3] - e[7] - cc*o[7]
            out[6] = fp.reduce_u64(e_arr[3] + bias - e_arr[7] - cc * o_arr[7]);
            // i = 7: prod[7] - prod[15] - cc*prod[16] = o[3] - o[7] - cc*e[8]
            out[7] = fp.reduce_u64(o_arr[3] + bias - o_arr[7] - cc * e_arr[8]);
            // i = 8: prod[8] - prod[16] = e[4] - e[8]
            out[8] = fp.reduce_u64(e_arr[4] + bias - e_arr[8]);
            Self { c: out }
        }
    }

    /// Exact multiplicative inverse via extended Euclidean algorithm in F_p\[X\].
    pub fn inv(self, fp: ExtFieldParams) -> Option<Self> {
        if self.is_zero(fp) {
            return None;
        }
        let d = fp.deg;
        let p = fp.p as u64;
        let mut r0 = vec![0u64; d + 1];
        r0[d] = 1;
        r0[1] = 1;
        r0[0] = fp.c_const as u64;
        let mut r1 = vec![0u64; d];
        for i in 0..d {
            r1[i] = self.c[i] as u64;
        }
        let mut t0 = vec![0u64; 1];
        let mut t1 = vec![1u64];

        fn trim(v: &mut Vec<u64>) {
            while v.len() > 1 && *v.last().unwrap() == 0 {
                v.pop();
            }
        }
        trim(&mut r0);
        trim(&mut r1);

        while !(r1.len() == 1 && r1[0] == 0) {
            let deg0 = r0.len() - 1;
            let deg1 = r1.len() - 1;
            if deg0 < deg1 {
                std::mem::swap(&mut r0, &mut r1);
                std::mem::swap(&mut t0, &mut t1);
                continue;
            }
            let inv_lead = mod_inv_const(r1[deg1], p);
            let mut q_poly = vec![0u64; deg0 - deg1 + 1];
            let mut rem = r0.clone();
            for k in (deg1..=deg0).rev() {
                let c = rem[k] % p;
                if c != 0 {
                    let factor = (c * inv_lead) % p;
                    q_poly[k - deg1] = factor;
                    for j in 0..=deg1 {
                        let sub = (factor * r1[j]) % p;
                        rem[k - deg1 + j] = (rem[k - deg1 + j] + p - sub) % p;
                    }
                }
            }
            trim(&mut rem);
            let new_len = t0.len().max(q_poly.len() + t1.len());
            let mut t_new = vec![0u64; new_len];
            t_new[..t0.len()].copy_from_slice(&t0);
            for i in 0..q_poly.len() {
                for j in 0..t1.len() {
                    let sub = (q_poly[i] * t1[j]) % p;
                    t_new[i + j] = (t_new[i + j] + p - sub) % p;
                }
            }
            trim(&mut t_new);
            r0 = r1;
            r1 = rem;
            t0 = t1;
            t1 = t_new;
        }
        if r0.len() != 1 || r0[0] == 0 {
            return None;
        }
        let inv_const = mod_inv_const(r0[0], p);
        let mut out = [0u32; MAX_EXT_DEG];
        for i in 0..t0.len().min(d) {
            out[i] = ((t0[i] * inv_const) % p) as u32;
        }
        Some(Self { c: out })
    }

    pub fn to_bytes(&self, fp: ExtFieldParams) -> Vec<u8> {
        let mut out = Vec::with_capacity(fp.deg * 2);
        for i in 0..fp.deg {
            out.extend_from_slice(&(self.c[i] as u16).to_le_bytes());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ext_field_mul_square_inv_barrett() {
        for fp in [
            ExtFieldParams::F_12289,
            ExtFieldParams::F_18433,
            ExtFieldParams::F_40961,
            ExtFieldParams::F_59393,
        ] {
            // Test 64-bit & 32-bit Barrett reductions on edge values
            for &x in &[
                0u64,
                1,
                fp.p as u64 - 1,
                fp.p as u64,
                1_000_000_007,
                (1u64 << 47) - 13,
            ] {
                assert_eq!(fp.reduce_u64(x), (x % fp.p as u64) as u32);
            }
            for &x in &[0u32, 1, fp.p - 1, fp.p, (fp.p - 1) * (fp.p - 1), u32::MAX] {
                assert_eq!(fp.reduce_u32(x), x % fp.p);
            }
            let mut a = ExtElem::ZERO;
            let mut b = ExtElem::ZERO;
            for i in 0..fp.deg {
                a.c[i] = (i as u32 * 1337 + 42) % fp.p;
                b.c[i] = (i as u32 * 7919 + 99) % fp.p;
            }
            // Test add, sub, neg, scale_base
            assert_eq!(a.add(b, fp).sub(b, fp), a);
            assert_eq!(a.add(a.neg(fp), fp), ExtElem::ZERO);
            assert_eq!(a.scale_base(fp.p - 1, fp), a.neg(fp));

            // Test ExtAcc SIMD add_assign + add_scaled_u32
            let mut acc = ExtAcc::ZERO;
            acc.add_assign(a, fp.deg);
            acc.add_scaled_u32(b, 777, fp.deg);
            assert_eq!(acc.finalize(fp), a.add(b.scale_base(777, fp), fp));

            // Test mul, square, inv (including max-coefficient stress test!)
            let ab = a.mul(b, fp);
            assert_eq!(ab, b.mul(a, fp));
            assert_eq!(a.square(fp), a.mul(a, fp));
            let a_inv = a.inv(fp).unwrap();
            assert_eq!(a.mul(a_inv, fp), ExtElem::one());
            assert_eq!(ab.mul(a_inv, fp), b);

            let mut max_e = ExtElem::ZERO;
            for i in 0..fp.deg {
                max_e.c[i] = fp.p - 1;
            }
            assert_eq!(max_e.square(fp), max_e.mul(max_e, fp));
            assert_eq!(max_e.mul(max_e.inv(fp).unwrap(), fp), ExtElem::one());
        }
    }
}
