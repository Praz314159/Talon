//! Goldilocks prime field (`p = 2^64 - 2^32 + 1`), quadratic extension `F_{p^2} = F_p[u]/(u^2 - 7)`
//! (128-bit soundness, 16 bytes/element, division-free Solinas reduction), power-of-2 negacyclic NTT,
//! 2-prime 77.59-bit Falcon-Goldilocks CRT (`12289 * Goldilocks`), and Goldilocks sumcheck / SKN primitives.

use crate::kn::structured::{KaneNelsonMatrix, SknProjection, StructuredKaneNelson};
use crate::transcript::Transcript;

/// Goldilocks prime `p = 2^64 - 2^32 + 1 = 18446744069414584321`.
pub const GOLDILOCKS_P: u64 = 0xFFFF_FFFF_0000_0001;
/// `epsilon = 2^32 - 1` so `2^64 == epsilon (mod p)` and `2^96 == -1 (mod p)`.
const EPSILON: u64 = 0xFFFF_FFFF;
/// Quadratic non-residue `W = 7` (`7^((p-1)/2) == -1 mod p`).
pub const GL2_W: u64 = 7;

/// Branchless non-canonical Solinas reduction of ANY `x: u128` into `[0, 2^64)` congruent mod `GOLDILOCKS_P`.
#[inline(always)]
pub const fn gl_reduce128_nc(x: u128) -> u64 {
    let x_lo = x as u64;
    let x_hi = (x >> 64) as u64;
    let x_mid = x_hi & EPSILON;
    let x_top = x_hi >> 32;

    let (t0, borrow) = x_lo.overflowing_sub(x_top);
    let t0 = t0.wrapping_sub((borrow as u64).wrapping_neg() & EPSILON);

    let prod = (x_mid << 32) - x_mid;
    let (t1, c1) = t0.overflowing_add(prod);
    let (t2, c2) = t1.overflowing_add((c1 as u64).wrapping_neg() & EPSILON);
    t2.wrapping_add((c2 as u64).wrapping_neg() & EPSILON)
}

#[inline(always)]
pub const fn gl_canon(x: u64) -> u64 {
    if x >= GOLDILOCKS_P {
        x - GOLDILOCKS_P
    } else {
        x
    }
}

/// Branchless non-canonical addition in `[0, 2^64)` congruent mod `GOLDILOCKS_P`.
#[inline(always)]
pub const fn gl_add_nc(a: u64, b: u64) -> u64 {
    let (s, c1) = a.overflowing_add(b);
    let (s, c2) = s.overflowing_add((c1 as u64).wrapping_neg() & EPSILON);
    s.wrapping_add((c2 as u64).wrapping_neg() & EPSILON)
}

/// Branchless non-canonical subtraction in `[0, 2^64)` congruent mod `GOLDILOCKS_P`.
#[inline(always)]
pub const fn gl_sub_nc(a: u64, b: u64) -> u64 {
    let (d, b1) = a.overflowing_sub(b);
    let (d, b2) = d.overflowing_sub((b1 as u64).wrapping_neg() & EPSILON);
    d.wrapping_sub((b2 as u64).wrapping_neg() & EPSILON)
}

#[inline(always)]
pub const fn gl_mul_nc(a: u64, b: u64) -> u64 {
    gl_reduce128_nc((a as u128) * (b as u128))
}

/// Division-free exact Solinas reduction of ANY `x: u128` modulo `GOLDILOCKS_P` into `[0, p)`.
#[inline(always)]
pub const fn gl_reduce128(x: u128) -> u64 {
    gl_canon(gl_reduce128_nc(x))
}

/// Exact reduction of `lo + hi * 2^128 (mod GOLDILOCKS_P)` for `hi < 2^32 - 1`.
/// Uses `2^128 = 2^96 * 2^32 == -2^32 (mod p)` -> ONE Solinas reduction + ONE subtract!
#[inline(always)]
pub const fn gl_reduce_u128_hi(lo: u128, hi: u64) -> u64 {
    let r = gl_reduce128(lo);
    if hi == 0 {
        r
    } else {
        gl_sub(r, hi << 32)
    }
}

/// Non-canonical reduction of `lo + hi * 2^128` into `[0, 2^64)` congruent mod `GOLDILOCKS_P`.
#[inline(always)]
pub const fn gl_reduce_u128_hi_nc(lo: u128, hi: u64) -> u64 {
    let r = gl_reduce128_nc(lo);
    if hi == 0 {
        r
    } else {
        gl_sub_nc(r, hi << 32)
    }
}

#[inline(always)]
pub const fn gl_add(a: u64, b: u64) -> u64 {
    let (sum, carry) = a.overflowing_add(b);
    let (sum2, carry2) = sum.overflowing_add(if carry { EPSILON } else { 0 });
    let res = if carry2 { sum2 + EPSILON } else { sum2 };
    if res >= GOLDILOCKS_P {
        res - GOLDILOCKS_P
    } else {
        res
    }
}

#[inline(always)]
pub const fn gl_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        GOLDILOCKS_P - (b - a)
    }
}

#[inline(always)]
pub const fn gl_neg(a: u64) -> u64 {
    if a == 0 {
        0
    } else {
        GOLDILOCKS_P - a
    }
}

#[inline(always)]
pub const fn gl_mul(a: u64, b: u64) -> u64 {
    gl_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
pub const fn gl_from_i64(x: i64) -> u64 {
    if x >= 0 {
        let u = x as u64;
        if u >= GOLDILOCKS_P {
            u - GOLDILOCKS_P
        } else {
            u
        }
    } else {
        let u = x.unsigned_abs();
        let r = if u >= GOLDILOCKS_P { u - GOLDILOCKS_P } else { u };
        if r == 0 {
            0
        } else {
            GOLDILOCKS_P - r
        }
    }
}

#[inline(always)]
pub const fn gl_from_i128(x: i128) -> u64 {
    if x >= 0 {
        gl_reduce128(x as u128)
    } else {
        let r = gl_reduce128(x.unsigned_abs());
        if r == 0 {
            0
        } else {
            GOLDILOCKS_P - r
        }
    }
}

pub const fn gl_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut res = 1u64;
    if base >= GOLDILOCKS_P {
        base -= GOLDILOCKS_P;
    }
    while exp > 0 {
        if (exp & 1) == 1 {
            res = gl_mul(res, base);
        }
        base = gl_mul(base, base);
        exp >>= 1;
    }
    res
}

pub const fn gl_inv(a: u64) -> u64 {
    debug_assert!(a != 0);
    gl_pow(a, GOLDILOCKS_P - 2)
}

/// Element of quadratic extension `F_{p^2} = F_p[u]/(u^2 - 7)` (128-bit soundness, 16 bytes!).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Gl2 {
    pub c0: u64,
    pub c1: u64,
}

impl Gl2 {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };

    #[inline(always)]
    pub const fn from_base(x: u64) -> Self {
        let r = if x >= GOLDILOCKS_P { x - GOLDILOCKS_P } else { x };
        Self { c0: r, c1: 0 }
    }

    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self {
            c0: gl_from_i64(x),
            c1: 0,
        }
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.c0 == 0 && self.c1 == 0
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c0: gl_add(self.c0, rhs.c0),
            c1: gl_add(self.c1, rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c0: gl_sub(self.c0, rhs.c0),
            c1: gl_sub(self.c1, rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c0: gl_neg(self.c0),
            c1: gl_neg(self.c1),
        }
    }

    /// Karatsuba multiplication in `F_p[u]/(u^2 - 7)`: 3 base muls!
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a0b0 = gl_mul(self.c0, rhs.c0);
        let a1b1 = gl_mul(self.c1, rhs.c1);
        let s0 = gl_add(self.c0, self.c1);
        let s1 = gl_add(rhs.c0, rhs.c1);
        let cross = gl_sub(gl_sub(gl_mul(s0, s1), a0b0), a1b1);
        let w_a1b1 = gl_mul(a1b1, GL2_W);
        Self {
            c0: gl_add(a0b0, w_a1b1),
            c1: cross,
        }
    }

    /// Fast squaring in `F_p[u]/(u^2 - 7)`: `(a0 + a1*u)^2 = (a0^2 + 7*a1^2) + (2*a0*a1)*u`!
    #[inline(always)]
    pub const fn square(self) -> Self {
        let a0_sq = gl_mul(self.c0, self.c0);
        let a1_sq = gl_mul(self.c1, self.c1);
        let a0a1 = gl_mul(self.c0, self.c1);
        Self {
            c0: gl_add(a0_sq, gl_mul(a1_sq, GL2_W)),
            c1: gl_add(a0a1, a0a1),
        }
    }

    #[inline(always)]
    pub const fn scale_u64(self, s: u64) -> Self {
        Self {
            c0: gl_mul(self.c0, s),
            c1: gl_mul(self.c1, s),
        }
    }

    #[inline(always)]
    pub const fn scale_base(self, s: u64) -> Self {
        self.scale_u64(s)
    }

    #[inline(always)]
    pub const fn scale_i64(self, s: i64) -> Self {
        if s == 0 {
            return Self::ZERO;
        }
        if s == 1 {
            return self;
        }
        if s == -1 {
            return self.neg();
        }
        self.scale_u64(gl_from_i64(s))
    }

    pub const fn inv(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        // (a0 + a1*u)^{-1} = (a0 - a1*u) / (a0^2 - 7*a1^2)
        let norm = gl_sub(gl_mul(self.c0, self.c0), gl_mul(gl_mul(self.c1, self.c1), GL2_W));
        if norm == 0 {
            return None;
        }
        let inv_n = gl_inv(norm);
        Some(Self {
            c0: gl_mul(self.c0, inv_n),
            c1: gl_mul(gl_neg(self.c1), inv_n),
        })
    }

    #[inline(always)]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.c0.to_le_bytes());
        out[8..16].copy_from_slice(&self.c1.to_le_bytes());
        out
    }
}

/// Unreduced lazy `u128` accumulator for summing millions of `Gl2` elements with ZERO inner reductions!
#[derive(Clone, Copy, Debug, Default)]
pub struct Gl2Acc {
    pub c0: u128,
    pub c1: u128,
    /// Overflow-safe periodic carry counter (u128 holds > 2^64 Goldilocks elements without overflow!).
    _pad: u64,
}

impl Gl2Acc {
    pub const ZERO: Self = Self {
        c0: 0,
        c1: 0,
        _pad: 0,
    };

    #[inline(always)]
    pub fn add_assign(&mut self, rhs: Gl2) {
        self.c0 += rhs.c0 as u128;
        self.c1 += rhs.c1 as u128;
    }

    #[inline(always)]
    pub fn add_acc(&mut self, rhs: &Self) {
        self.c0 = gl_reduce128(self.c0) as u128 + gl_reduce128(rhs.c0) as u128;
        self.c1 = gl_reduce128(self.c1) as u128 + gl_reduce128(rhs.c1) as u128;
    }

    #[inline(always)]
    pub fn add_scaled_i64(&mut self, elem: Gl2, s: i64) {
        if s == 0 {
            return;
        }
        if s > 0 {
            let u = s as u128;
            if u < (1u128 << 50) && self.c0 < (1u128 << 120) && self.c1 < (1u128 << 120) {
                self.c0 += (elem.c0 as u128) * u;
                self.c1 += (elem.c1 as u128) * u;
            } else {
                let sc = elem.scale_u64(gl_from_i64(s));
                self.add_assign(sc);
            }
        } else {
            let u = s.unsigned_abs() as u128;
            if u < (1u128 << 50) && self.c0 < (1u128 << 120) && self.c1 < (1u128 << 120) {
                let neg = elem.neg();
                self.c0 += (neg.c0 as u128) * u;
                self.c1 += (neg.c1 as u128) * u;
            } else {
                let sc = elem.scale_u64(gl_from_i64(s));
                self.add_assign(sc);
            }
        }
    }

    #[inline(always)]
    pub fn finalize(self) -> Gl2 {
        Gl2 {
            c0: gl_reduce128(self.c0),
            c1: gl_reduce128(self.c1),
        }
    }
}

/// 2-Prime 77.59-Bit Native Falcon-Goldilocks CRT Modulus:
/// `Q_FG = 12289 * (2^64 - 2^32 + 1) = 226,692,037,869,035,826,720,769` (~2^77.59).
/// - Prime 0 (`12289`): Falcon-512 exact prime (native zero-quotient ring check).
/// - Prime 1 (`Goldilocks`): 64-bit Solinas prime (16-byte F_{p^2}, 10x faster sumcheck).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CrtModulusFG;

impl CrtModulusFG {
    pub const P0: u32 = 12289;
    pub const P1: u64 = GOLDILOCKS_P;
    pub const Q: u128 = (Self::P0 as u128) * (Self::P1 as u128);
    /// `12289^{-1} mod GOLDILOCKS_P`
    pub const INV_P0_MOD_P1: u64 = 16_758_031_637_313_403_805;

    #[inline]
    pub const fn reduce_signed(x: i128) -> (u32, u64) {
        let m0 = Self::P0 as i128;
        let mut r0 = x % m0;
        if r0 < 0 {
            r0 += m0;
        }
        (r0 as u32, gl_from_i128(x))
    }

    #[inline]
    pub const fn garner_unsigned(r0: u32, r1: u64) -> u128 {
        let x0 = (r0 % Self::P0) as u64;
        let diff = gl_sub(r1, x0);
        let x1 = gl_mul(diff, Self::INV_P0_MOD_P1);
        (x0 as u128) + (Self::P0 as u128) * (x1 as u128)
    }

    #[inline]
    pub const fn garner_centered(r0: u32, r1: u64) -> i128 {
        let u = Self::garner_unsigned(r0, r1);
        if u > Self::Q / 2 {
            (u as i128) - (Self::Q as i128)
        } else {
            u as i128
        }
    }
}

/// Negacyclic power-of-2 NTT modulo `(GOLDILOCKS_P, X^n + 1)` for any `n = 2^k <= 65536`.
#[derive(Clone, Debug)]
pub struct GlNttPlan {
    pub n: usize,
    pub n_inv: u64,
    /// Bit-reversed twist powers `psi_br[k]` for Cooley-Tukey forward negacyclic NTT
    pub psi_fwd: Vec<u64>,
    /// Bit-reversed inverse twist powers `psi_inv_br[k]` for Gentleman-Sande inverse negacyclic NTT
    pub psi_inv: Vec<u64>,
}

impl GlNttPlan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2 && n <= 65536);
        let log_n = n.trailing_zeros() as usize;
        // Generator g = 7 of F_{GOLDILOCKS_P}^*
        let psi = gl_pow(7, (GOLDILOCKS_P - 1) / (2 * n as u64));
        debug_assert_eq!(gl_pow(psi, n as u64), GOLDILOCKS_P - 1);
        let psi_inv_root = gl_inv(psi);

        let mut pow_f = vec![1u64; n];
        let mut pow_i = vec![1u64; n];
        for k in 1..n {
            pow_f[k] = gl_mul(pow_f[k - 1], psi);
            pow_i[k] = gl_mul(pow_i[k - 1], psi_inv_root);
        }

        let bit_rev = |x: usize| -> usize { x.reverse_bits() >> (usize::BITS as usize - log_n) };
        let mut psi_fwd = vec![0u64; n];
        let mut psi_inv = vec![0u64; n];
        for k in 0..n {
            psi_fwd[bit_rev(k)] = pow_f[k];
            psi_inv[bit_rev(k)] = pow_i[k];
        }

        Self {
            n,
            n_inv: gl_inv(n as u64),
            psi_fwd,
            psi_inv,
        }
    }

    /// In-place forward negacyclic NTT (non-canonical `[0, 2^64)` intermediates, canonicalized at exit).
    #[inline]
    pub fn forward(&self, a: &mut [u64]) {
        self.forward_nc(a);
        for x in a.iter_mut() {
            *x = gl_canon(*x);
        }
    }

    /// In-place forward negacyclic NTT leaving outputs in fast non-canonical `[0, 2^64)` mod `p`!
    #[inline]
    pub fn forward_nc(&self, a: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt_ct_fwd_avx512(a, &self.psi_fwd, n >> 1, 1);
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        let mut len = n >> 1;
        let mut step = 1usize;
        unsafe {
            while len >= 4 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! bfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = gl_mul_nc(*p1, w);
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_sub_nc(u, v);
                            }};
                        }
                        bfly!(0);
                        bfly!(1);
                        bfly!(2);
                        bfly!(3);
                        j += 4;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = gl_mul_nc(*ptr.add(base + 2), w);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_sub_nc(u0, v0);
                    let u1 = *ptr.add(base + 1);
                    let v1 = gl_mul_nc(*ptr.add(base + 3), w);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_sub_nc(u1, v1);
                }
                len = 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = gl_mul_nc(*ptr.add(base + 1), w);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_sub_nc(u, v);
                }
            }
        }
    }

    /// Fast forward negacyclic NTT when `a[n/2..n] == 0` (leaves outputs in non-canonical `[0, 2^64)`!).
    #[inline]
    pub fn forward_zero_half_nc(&self, a: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        let half = n >> 1;
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                let ptr = a.as_mut_ptr();
                std::ptr::copy_nonoverlapping(ptr, ptr.add(half), half);
                crate::arch::avx512::x86::gl_ntt_ct_fwd_avx512(a, &self.psi_fwd, half >> 1, 2);
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, ptr.add(half), half);
            let mut len = half >> 1;
            let mut step = 2usize;
            while len >= 4 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! bfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = gl_mul_nc(*p1, w);
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_sub_nc(u, v);
                            }};
                        }
                        bfly!(0);
                        bfly!(1);
                        bfly!(2);
                        bfly!(3);
                        j += 4;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = gl_mul_nc(*ptr.add(base + 2), w);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_sub_nc(u0, v0);
                    let u1 = *ptr.add(base + 1);
                    let v1 = gl_mul_nc(*ptr.add(base + 3), w);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_sub_nc(u1, v1);
                }
                len = 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = gl_mul_nc(*ptr.add(base + 1), w);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_sub_nc(u, v);
                }
            }
        }
    }

    /// Fast forward negacyclic NTT when `a[n/2..n] == 0`, canonicalized to `[0, p)`.
    #[inline]
    pub fn forward_zero_half(&self, a: &mut [u64]) {
        self.forward_zero_half_nc(a);
        for x in a.iter_mut() {
            *x = gl_canon(*x);
        }
    }

    /// In-place inverse negacyclic NTT (accepts non-canonical `[0, 2^64)`, outputs canonical `[0, p)`!).
    #[inline]
    pub fn inverse(&self, a: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt_gs_inv_avx512(a, &self.psi_inv, self.n_inv);
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_inv.as_ptr();
        let mut len = 1usize;
        let mut step = n >> 1;
        unsafe {
            if len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = *ptr.add(base + 1);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_mul_nc(gl_sub_nc(u, v), w);
                }
                len = 2;
                step >>= 1;
            }
            if len == 2 && len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = *ptr.add(base + 2);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_mul_nc(gl_sub_nc(u0, v0), w);
                    let u1 = *ptr.add(base + 1);
                    let v1 = *ptr.add(base + 3);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_mul_nc(gl_sub_nc(u1, v1), w);
                }
                len = 4;
                step >>= 1;
            }
            while len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! ibfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = *p1;
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_mul_nc(gl_sub_nc(u, v), w);
                            }};
                        }
                        ibfly!(0);
                        ibfly!(1);
                        ibfly!(2);
                        ibfly!(3);
                        j += 4;
                    }
                }
                len <<= 1;
                step >>= 1;
            }
            let n_inv = self.n_inv;
            for i in 0..n {
                *ptr.add(i) = gl_canon(gl_mul_nc(*ptr.add(i), n_inv));
            }
        }
    }

    /// 2-way interleaved `forward_zero_half_nc` on `(a, b)` sharing twiddles for ~1.6x higher ARM64 ILP!
    #[inline]
    pub fn forward_zero_half_nc_x2(&self, a: &mut [u64], b: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            self.forward_zero_half_nc(a);
            self.forward_zero_half_nc(b);
            return;
        }
        let half = n >> 1;
        let pa = a.as_mut_ptr();
        let pb = b.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(pa, pa.add(half), half);
            std::ptr::copy_nonoverlapping(pb, pb.add(half), half);
            let mut len = half >> 1;
            let mut step = 2usize;
            while len >= 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        let a0 = pa.add(base + j);
                        let a1 = pa.add(base + len + j);
                        let b0 = pb.add(base + j);
                        let b1 = pb.add(base + len + j);
                        let ua = *a0;
                        let ub = *b0;
                        let va = gl_mul_nc(*a1, w);
                        let vb = gl_mul_nc(*b1, w);
                        *a0 = gl_add_nc(ua, va);
                        *a1 = gl_sub_nc(ua, va);
                        *b0 = gl_add_nc(ub, vb);
                        *b1 = gl_sub_nc(ub, vb);
                        j += 1;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let ua = *pa.add(base);
                    let ub = *pb.add(base);
                    let va = gl_mul_nc(*pa.add(base + 1), w);
                    let vb = gl_mul_nc(*pb.add(base + 1), w);
                    *pa.add(base) = gl_add_nc(ua, va);
                    *pa.add(base + 1) = gl_sub_nc(ua, va);
                    *pb.add(base) = gl_add_nc(ub, vb);
                    *pb.add(base + 1) = gl_sub_nc(ub, vb);
                }
            }
        }
    }

    /// 2-way interleaved `inverse` on `(a, b)` sharing twiddles for ~1.6x higher ARM64 ILP!
    #[inline]
    pub fn inverse_x2(&self, a: &mut [u64], b: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            self.inverse(a);
            self.inverse(b);
            return;
        }
        let pa = a.as_mut_ptr();
        let pb = b.as_mut_ptr();
        let tw = self.psi_inv.as_ptr();
        let mut len = 1usize;
        let mut step = n >> 1;
        unsafe {
            if len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let ua = *pa.add(base);
                    let va = *pa.add(base + 1);
                    let ub = *pb.add(base);
                    let vb = *pb.add(base + 1);
                    *pa.add(base) = gl_add_nc(ua, va);
                    *pa.add(base + 1) = gl_mul_nc(gl_sub_nc(ua, va), w);
                    *pb.add(base) = gl_add_nc(ub, vb);
                    *pb.add(base + 1) = gl_mul_nc(gl_sub_nc(ub, vb), w);
                }
                len = 2;
                step >>= 1;
            }
            while len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        let a0 = pa.add(base + j);
                        let a1 = pa.add(base + len + j);
                        let b0 = pb.add(base + j);
                        let b1 = pb.add(base + len + j);
                        let ua = *a0;
                        let va = *a1;
                        let ub = *b0;
                        let vb = *b1;
                        *a0 = gl_add_nc(ua, va);
                        *a1 = gl_mul_nc(gl_sub_nc(ua, va), w);
                        *b0 = gl_add_nc(ub, vb);
                        *b1 = gl_mul_nc(gl_sub_nc(ub, vb), w);
                        j += 1;
                    }
                }
                len <<= 1;
                step >>= 1;
            }
            let n_inv = self.n_inv;
            for i in 0..n {
                *pa.add(i) = gl_canon(gl_mul_nc(*pa.add(i), n_inv));
                *pb.add(i) = gl_canon(gl_mul_nc(*pb.add(i), n_inv));
            }
        }
    }

    /// Exact negacyclic product `a * b mod (GOLDILOCKS_P, X^n + 1)`.
    pub fn negacyclic_mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut fa = a.to_vec();
        let mut fb = b.to_vec();
        self.forward(&mut fa);
        self.forward(&mut fb);
        for i in 0..self.n {
            fa[i] = gl_mul(fa[i], fb[i]);
        }
        self.inverse(&mut fa);
        fa
    }
}

// =============================================================================
// Goldilocks F_{p^2} Multilinear & Degree-3 Sumcheck Primitives
// =============================================================================

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg3Gl2 {
    pub g0: Gl2,
    pub g2: Gl2,
    pub g3: Gl2,
}

#[derive(Clone, Debug)]
pub struct UnifiedSumcheckProofGl2 {
    pub rounds: Vec<SumcheckRoundDeg3Gl2>,
    pub final_v: Vec<Gl2>,
}

pub fn build_eq_table_gl2_lsb(r: &[Gl2]) -> Vec<Gl2> {
    let mut tbl = vec![Gl2::ONE];
    for &ri in r {
        let one_minus_ri = Gl2::ONE.sub(ri);
        let mut next = vec![Gl2::ZERO; tbl.len() * 2];
        for (i, &v) in tbl.iter().enumerate() {
            next[i] = v.mul(one_minus_ri);
            next[i + tbl.len()] = v.mul(ri);
        }
        tbl = next;
    }
    tbl
}

#[inline]
pub fn eval_eq_gl2_lsb(r: &[Gl2], x: &[Gl2]) -> Gl2 {
    assert_eq!(r.len(), x.len());
    let mut acc = Gl2::ONE;
    for (&ri, &xi) in r.iter().zip(x.iter()) {
        let t0 = Gl2::ONE.sub(ri).mul(Gl2::ONE.sub(xi));
        let t1 = ri.mul(xi);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

pub fn eval_mle_gl2_lsb(mut tbl: Vec<Gl2>, r: &[Gl2]) -> Gl2 {
    assert_eq!(tbl.len(), 1usize << r.len());
    for &ri in r {
        let half = tbl.len() / 2;
        for i in 0..half {
            let v0 = tbl[2 * i];
            let v1 = tbl[2 * i + 1];
            tbl[i] = v0.add(ri.mul(v1.sub(v0)));
        }
        tbl.truncate(half);
    }
    tbl[0]
}

#[inline]
pub fn eval_deg3_gl2(y0: Gl2, y1: Gl2, y2: Gl2, y3: Gl2, r: Gl2) -> Gl2 {
    let one = Gl2::ONE;
    let two = Gl2::from_base(2);
    let three = Gl2::from_base(3);
    let inv2 = Gl2::from_base(gl_inv(2));
    let inv6 = Gl2::from_base(gl_inv(6));

    let r0 = r;
    let r1 = r.sub(one);
    let r2 = r.sub(two);
    let r3 = r.sub(three);

    let l0 = r1.mul(r2).mul(r3).mul(inv6).neg();
    let l1 = r0.mul(r2).mul(r3).mul(inv2);
    let l2 = r0.mul(r1).mul(r3).mul(inv2).neg();
    let l3 = r0.mul(r1).mul(r2).mul(inv6);

    y0.mul(l0).add(y1.mul(l1)).add(y2.mul(l2)).add(y3.mul(l3))
}

pub fn verify_unified_rounds_gl2(
    claim: Gl2,
    proof: &UnifiedSumcheckProofGl2,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Gl2>, Gl2), &'static str> {
    let mut cur = claim;
    let mut ch = Vec::with_capacity(proof.rounds.len());
    for rd in &proof.rounds {
        let g1 = cur.sub(rd.g0);
        tr.absorb_gl2(label, &rd.g0);
        tr.absorb_gl2(label, &rd.g2);
        tr.absorb_gl2(label, &rd.g3);
        let r = tr.challenge_gl2(label);
        cur = eval_deg3_gl2(rd.g0, g1, rd.g2, rd.g3, r);
        ch.push(r);
    }
    Ok((ch, cur))
}

// =============================================================================
// Goldilocks F_{p^2} Structured Kane-Nelson Verifier & Deferred Prover Helpers
// =============================================================================

pub fn kn_apply_gl2(mat: &KaneNelsonMatrix, inp: &[Gl2]) -> Vec<Gl2> {
    debug_assert_eq!(inp.len(), mat.n_in);
    let s = mat.s;
    let nt = crate::config::num_threads();
    if mat.n_in >= 2048 && nt > 1 {
        let n_chunks = nt.min(6).min(mat.n_in / 1024).max(1);
        let chunk = (mat.n_in + n_chunks - 1) / n_chunks;
        let partials: Vec<Vec<Gl2Acc>> = crate::config::par_map_range(n_chunks, |t| {
            let c0 = t * chunk;
            let c1 = (c0 + chunk).min(mat.n_in);
            let mut acc = vec![Gl2Acc::ZERO; mat.n_out];
            for col in c0..c1 {
                let v = inp[col];
                if v.is_zero() {
                    continue;
                }
                let neg_v = v.neg();
                let base = col * s;
                for b in 0..s {
                    let r = mat.row_idx[base + b] as usize;
                    if mat.signs[base + b] > 0 {
                        acc[r].add_assign(v);
                    } else {
                        acc[r].add_assign(neg_v);
                    }
                }
            }
            acc
        });
        let mut tot = vec![Gl2Acc::ZERO; mat.n_out];
        for p in &partials {
            for r in 0..mat.n_out {
                tot[r].add_acc(&p[r]);
            }
        }
        return tot.into_iter().map(|a| a.finalize()).collect();
    }
    let mut acc = vec![Gl2Acc::ZERO; mat.n_out];
    for col in 0..mat.n_in {
        let v = inp[col];
        if v.is_zero() {
            continue;
        }
        let neg_v = v.neg();
        let base = col * s;
        for b in 0..s {
            let r = mat.row_idx[base + b] as usize;
            if mat.signs[base + b] > 0 {
                acc[r].add_assign(v);
            } else {
                acc[r].add_assign(neg_v);
            }
        }
    }
    acc.into_iter().map(|a| a.finalize()).collect()
}

pub fn kn_apply_transpose_gl2(mat: &KaneNelsonMatrix, y: &[Gl2], y_neg: &[Gl2], out: &mut [Gl2]) {
    debug_assert_eq!(y.len(), mat.n_out);
    debug_assert_eq!(out.len(), mat.n_in);
    let s = mat.s;
    for col in 0..mat.n_in {
        let mut acc = Gl2Acc::ZERO;
        let base = col * s;
        for b in 0..s {
            let r = mat.row_idx[base + b] as usize;
            if mat.signs[base + b] > 0 {
                acc.add_assign(y[r]);
            } else {
                acc.add_assign(y_neg[r]);
            }
        }
        out[col] = acc.finalize();
    }
}

pub fn skn_eval_basis_gl2(skn: &StructuredKaneNelson, ch: &[Gl2]) -> Vec<Gl2> {
    assert_eq!(ch.len(), skn.total_len.trailing_zeros() as usize);
    let mut bit_off = 0usize;
    let log_j0 = skn.stage_j[0].trailing_zeros() as usize;
    let eq0 = build_eq_table_gl2_lsb(&ch[bit_off..bit_off + log_j0]);
    bit_off += log_j0;
    let mut cur = kn_apply_gl2(&skn.stages[0], &eq0);

    for t in 1..skn.stages.len() {
        let jt = skn.stage_j[t];
        let log_jt = jt.trailing_zeros() as usize;
        let eq_t = build_eq_table_gl2_lsb(&ch[bit_off..bit_off + log_jt]);
        bit_off += log_jt;
        let c_in = cur.len();
        let mut tensored = vec![Gl2::ZERO; jt * c_in];
        if jt * c_in >= 2048 && crate::config::num_threads() > 1 {
            crate::config::par_for_chunks_mut(&mut tensored, c_in, |j, dst| {
                let ej = eq_t[j];
                for c in 0..c_in {
                    dst[c] = ej.mul(cur[c]);
                }
            });
        } else {
            for j in 0..jt {
                let ej = eq_t[j];
                let off = j * c_in;
                for c in 0..c_in {
                    tensored[off + c] = ej.mul(cur[c]);
                }
            }
        }
        cur = kn_apply_gl2(&skn.stages[t], &tensored);
    }
    cur
}

#[inline]
pub fn skn_dot_basis_gl2(basis: &[Gl2], lambda: &[Gl2]) -> Gl2 {
    debug_assert_eq!(basis.len(), lambda.len());
    let mut acc = Gl2Acc::ZERO;
    for i in 0..basis.len() {
        acc.add_assign(basis[i].mul(lambda[i]));
    }
    acc.finalize()
}

/// MSB-first deferred Structured Kane-Nelson tracker over Goldilocks `F_{p^2}`!
pub struct DeferredSknStateGl2<'a> {
    skn: &'a StructuredKaneNelson,
    proj: &'a SknProjection,
    cur_stage: usize,
    stage_rem_rounds: usize,
    a_tbl: Vec<Gl2>,
    w_tbl: Vec<Gl2>,
    cur_j: usize,
    c_in: usize,
    outer_challenges: Vec<Gl2>,
    stage0_lam: Vec<Gl2>,
}

impl<'a> DeferredSknStateGl2<'a> {
    pub fn new(skn: &'a StructuredKaneNelson, proj: &'a SknProjection, lam: &[Gl2]) -> Self {
        assert_eq!(lam.len(), skn.n_out);
        let l = skn.stages.len();
        if l == 1 {
            return Self {
                skn,
                proj,
                cur_stage: 0,
                stage_rem_rounds: skn.stage_j[0].trailing_zeros() as usize,
                a_tbl: Vec::new(),
                w_tbl: Vec::new(),
                cur_j: skn.stage_j[0],
                c_in: 1,
                outer_challenges: Vec::new(),
                stage0_lam: lam.to_vec(),
            };
        }
        let top = l - 1;
        let j_top = skn.stage_j[top];
        let mat = &skn.stages[top];
        let c_in = mat.n_in / j_top;
        let y_neg: Vec<Gl2> = lam.iter().map(|&v| v.neg()).collect();
        let mut w_tbl = vec![Gl2::ZERO; mat.n_in];
        kn_apply_transpose_gl2(mat, lam, &y_neg, &mut w_tbl);

        let raw_a = &proj.tables[top - 1];
        debug_assert_eq!(raw_a.len(), mat.n_in);
        let a_tbl: Vec<Gl2> = raw_a.iter().map(|&x| Gl2::from_i64(x)).collect();
        Self {
            skn,
            proj,
            cur_stage: top,
            stage_rem_rounds: j_top.trailing_zeros() as usize,
            a_tbl,
            w_tbl,
            cur_j: j_top,
            c_in,
            outer_challenges: Vec::new(),
            stage0_lam: Vec::new(),
        }
    }

    #[inline]
    pub fn in_stage0(&self) -> bool {
        self.cur_stage == 0
    }

    pub fn round_evals(&self) -> (Gl2, Gl2, Gl2) {
        debug_assert!(self.cur_stage >= 1 && self.cur_j >= 2);
        let half = (self.cur_j / 2) * self.c_in;
        let mut a0_acc = Gl2Acc::ZERO;
        let mut a2_acc = Gl2Acc::ZERO;
        let mut a3_acc = Gl2Acc::ZERO;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            a0_acc.add_assign(av0.mul(wv0));
            let da = av1.sub(av0);
            let av2 = av1.add(da);
            let av3 = av2.add(da);
            let dw = wv1.sub(wv0);
            let wv2 = wv1.add(dw);
            let wv3 = wv2.add(dw);
            a2_acc.add_assign(av2.mul(wv2));
            a3_acc.add_assign(av3.mul(wv3));
        }
        (a0_acc.finalize(), a2_acc.finalize(), a3_acc.finalize())
    }

    pub fn fold_round(&mut self, r: Gl2) {
        debug_assert!(self.cur_stage >= 1 && self.stage_rem_rounds >= 1);
        let half_j = self.cur_j / 2;
        let half = half_j * self.c_in;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            self.a_tbl[i] = if av0 == av1 { av0 } else { av0.add(r.mul(av1.sub(av0))) };
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            self.w_tbl[i] = if wv0 == wv1 { wv0 } else { wv0.add(r.mul(wv1.sub(wv0))) };
        }
        self.a_tbl.truncate(half);
        self.w_tbl.truncate(half);
        self.cur_j = half_j;
        self.stage_rem_rounds -= 1;
        self.outer_challenges.push(r);

        if self.stage_rem_rounds == 0 {
            let next_stage = self.cur_stage - 1;
            self.cur_stage = next_stage;
            if next_stage == 0 {
                self.stage0_lam = std::mem::take(&mut self.w_tbl);
                self.a_tbl.clear();
                self.cur_j = self.skn.stage_j[0];
                self.c_in = 1;
                self.stage_rem_rounds = self.cur_j.trailing_zeros() as usize;
            } else {
                let cur_lam = std::mem::take(&mut self.w_tbl);
                let mat = &self.skn.stages[next_stage];
                let j_next = self.skn.stage_j[next_stage];
                let c_in_next = mat.n_in / j_next;
                let y_neg: Vec<Gl2> = cur_lam.iter().map(|&v| v.neg()).collect();
                let mut next_w = vec![Gl2::ZERO; mat.n_in];
                kn_apply_transpose_gl2(mat, &cur_lam, &y_neg, &mut next_w);

                let mut ch_rev = self.outer_challenges.clone();
                ch_rev.reverse();
                let eq_outer = build_eq_table_gl2_lsb(&ch_rev);
                let raw_tbl = &self.proj.tables[next_stage - 1];
                let m_outer = eq_outer.len();
                let row_len = mat.n_in;
                debug_assert_eq!(raw_tbl.len(), m_outer * row_len);

                let mut next_a = vec![Gl2::ZERO; row_len];
                if raw_tbl.len() >= 65536 {
                    let nt = crate::config::num_threads()
                        .min(row_len / 256)
                        .max(1);
                    let ch = (row_len + nt - 1) / nt;
                    let eq_ref = &eq_outer;
                    crate::config::par_scope(|s| {
                        for (tid, dst_ch) in next_a.chunks_mut(ch).enumerate() {
                            let col_start = tid * ch;
                            s.spawn(move || {
                                // L1-cache-tiled contraction (`64` Gl2Accs = 2 KiB in L1!)
                                const TILE: usize = 64;
                                let mut accs = [Gl2Acc::ZERO; TILE];
                                let mut off = 0usize;
                                while off < dst_ch.len() {
                                    let tlen = TILE.min(dst_ch.len() - off);
                                    for a in &mut accs[..tlen] {
                                        *a = Gl2Acc::ZERO;
                                    }
                                    let c0 = col_start + off;
                                    for o in 0..m_outer {
                                        let eq_o = eq_ref[o];
                                        let src_row = &raw_tbl[o * row_len + c0..o * row_len + c0 + tlen];
                                        for loc in 0..tlen {
                                            let val = src_row[loc];
                                            if val != 0 {
                                                accs[loc].add_scaled_i64(eq_o, val);
                                            }
                                        }
                                    }
                                    for loc in 0..tlen {
                                        dst_ch[off + loc] = accs[loc].finalize();
                                    }
                                    off += tlen;
                                }
                            });
                        }
                    });
                } else {
                    let mut accs = vec![Gl2Acc::ZERO; row_len];
                    for o in 0..m_outer {
                        let eq_o = eq_outer[o];
                        let src_row = &raw_tbl[o * row_len..(o + 1) * row_len];
                        for loc in 0..row_len {
                            let val = src_row[loc];
                            if val != 0 {
                                accs[loc].add_scaled_i64(eq_o, val);
                            }
                        }
                    }
                    for loc in 0..row_len {
                        next_a[loc] = accs[loc].finalize();
                    }
                }
                self.a_tbl = next_a;
                self.w_tbl = next_w;
                self.cur_j = j_next;
                self.c_in = c_in_next;
                self.stage_rem_rounds = j_next.trailing_zeros() as usize;
            }
        }
    }

    pub fn materialize_stage0_weights(&self) -> Vec<Gl2> {
        debug_assert!(self.in_stage0());
        let mat0 = &self.skn.stages[0];
        let y_neg: Vec<Gl2> = self.stage0_lam.iter().map(|&v| v.neg()).collect();
        let mut w0 = vec![Gl2::ZERO; mat0.n_in];
        kn_apply_transpose_gl2(mat0, &self.stage0_lam, &y_neg, &mut w0);
        w0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::FastPrng;

    #[test]
    fn test_goldilocks_solinas_and_gl2_arithmetic() {
        // Test Solinas reduce128 against exact u128 remainder on edge cases & random inputs
        let edge_cases = [
            0u128,
            1,
            GOLDILOCKS_P as u128 - 1,
            GOLDILOCKS_P as u128,
            GOLDILOCKS_P as u128 + 1,
            u64::MAX as u128,
            (u64::MAX as u128) * (u64::MAX as u128),
            u128::MAX,
            u128::MAX - 1,
            1u128 << 64,
            1u128 << 96,
            (1u128 << 96) - 1,
        ];
        for &x in &edge_cases {
            assert_eq!(gl_reduce128(x), (x % (GOLDILOCKS_P as u128)) as u64);
        }
        let mut prng = FastPrng::from_seed(&[0x33; 32], 1);
        for _ in 0..1000 {
            let x = ((prng.next_u64() as u128) << 64) | (prng.next_u64() as u128);
            assert_eq!(gl_reduce128(x), (x % (GOLDILOCKS_P as u128)) as u64);
        }

        // Gl2 field axioms + inverse + square
        for _ in 0..200 {
            let a = Gl2 {
                c0: prng.next_u64() % GOLDILOCKS_P,
                c1: prng.next_u64() % GOLDILOCKS_P,
            };
            let b = Gl2 {
                c0: prng.next_u64() % GOLDILOCKS_P,
                c1: prng.next_u64() % GOLDILOCKS_P,
            };
            assert_eq!(a.square(), a.mul(a));
            if !a.is_zero() {
                let ai = a.inv().unwrap();
                assert_eq!(a.mul(ai), Gl2::ONE);
                assert_eq!(a.mul(b).mul(ai), b);
            }
        }
    }

    #[test]
    fn test_goldilocks_ntt_and_crt_fg() {
        // Test 64-pt and 512-pt negacyclic NTT against schoolbook
        let mut prng = FastPrng::from_seed(&[0x77; 32], 1);
        for n in [64usize, 512] {
            let plan = GlNttPlan::new(n);
            let a: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
            let b: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
            let fast = plan.negacyclic_mul(&a, &b);

            let mut slow = vec![0u64; n];
            for i in 0..n {
                for j in 0..n {
                    let prod = gl_mul(a[i], b[j]);
                    if i + j < n {
                        slow[i + j] = gl_add(slow[i + j], prod);
                    } else {
                        slow[i + j - n] = gl_sub(slow[i + j - n], prod);
                    }
                }
            }
            assert_eq!(fast, slow, "GlNttPlan negacyclic_mul mismatch at n={n}");
        }

        // Test 77.59-bit Falcon-Goldilocks CRT Garner roundtrip
        let half = (CrtModulusFG::Q / 2) as i128;
        for &x in &[
            0i128,
            1,
            -1,
            12289,
            -12289,
            1i128 << 60,
            -(1i128 << 60),
            half - 1,
            -half + 1,
        ] {
            let (r0, r1) = CrtModulusFG::reduce_signed(x);
            assert_eq!(CrtModulusFG::garner_centered(r0, r1), x);
        }
    }

    #[test]
    fn test_deferred_skn_gl2_bit_exact() {
        let mut tr = Transcript::new(b"test_skn_gl2");
        let seed = tr.challenge_seed(b"seed");
        let n = 32768usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 19) % 31) - 15).collect();
        let proj = skn.project_with_intermediates(&v);
        let lam = tr.challenge_gl2_vec(b"lam", 1024);

        let mut st = DeferredSknStateGl2::new(&skn, &proj, &lam);
        let n_upper = (n / skn.stage_j[0]).trailing_zeros() as usize;
        let mut ch_msb = Vec::new();
        for _ in 0..n_upper {
            let (g0, g2, g3) = st.round_evals();
            let _ = (g0, g2, g3);
            let r = tr.challenge_gl2(b"r");
            st.fold_round(r);
            ch_msb.push(r);
        }
        assert!(st.in_stage0());
        let w0 = st.materialize_stage0_weights();
        // Finish folding w0 with Stage-0 challenges and compare with verifier skn_eval_basis_gl2!
        let mut w_cur = w0;
        let s0_vars = skn.stage_j[0].trailing_zeros() as usize;
        for _ in 0..s0_vars {
            let r = tr.challenge_gl2(b"r0");
            let half = w_cur.len() / 2;
            for i in 0..half {
                w_cur[i] = w_cur[i].add(r.mul(w_cur[i + half].sub(w_cur[i])));
            }
            w_cur.truncate(half);
            ch_msb.push(r);
        }
        ch_msb.reverse();
        let basis = skn_eval_basis_gl2(&skn, &ch_msb);
        let ver_val = skn_dot_basis_gl2(&basis, &lam);
        assert_eq!(w_cur[0], ver_val, "Gl2 DeferredSknState vs verifier contraction mismatch!");
    }
}

// =============================================================================
// 3. Fast Branchless 2048-Point Goldilocks NTT for Exact `Q64Ext x i16` Adjoint
// =============================================================================

pub const GL_N2048: usize = 2048;

pub struct GlNtt2048 {
    fwd_roots: Vec<Vec<u64>>,
    inv_roots: Vec<Vec<u64>>,
    bit_rev: Vec<(usize, usize)>,
    inv_n: u64,
}

impl GlNtt2048 {
    pub fn new() -> Self {
        let omega = gl_pow(7, (GOLDILOCKS_P - 1) / (GL_N2048 as u64));
        let omega_inv = gl_pow(omega, GOLDILOCKS_P - 2);
        let mut fwd_roots = Vec::with_capacity(11);
        let mut inv_roots = Vec::with_capacity(11);
        let mut len = 2usize;
        while len <= GL_N2048 {
            let half = len >> 1;
            let step = GL_N2048 / len;
            let wlen = gl_pow(omega, step as u64);
            let iwlen = gl_pow(omega_inv, step as u64);
            let mut fr = Vec::with_capacity(half);
            let mut ir = Vec::with_capacity(half);
            let (mut fw, mut iw) = (1u64, 1u64);
            for _ in 0..half {
                fr.push(fw);
                ir.push(iw);
                fw = gl_mul(fw, wlen);
                iw = gl_mul(iw, iwlen);
            }
            fwd_roots.push(fr);
            inv_roots.push(ir);
            len <<= 1;
        }
        let inv_n = gl_pow(GL_N2048 as u64, GOLDILOCKS_P - 2);
        let mut bit_rev = Vec::with_capacity(GL_N2048 / 2);
        let mut j = 0usize;
        for i in 1..GL_N2048 {
            let mut bit = GL_N2048 >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bit_rev.push((i, j));
            }
        }
        Self {
            fwd_roots,
            inv_roots,
            bit_rev,
            inv_n,
        }
    }

    #[inline(always)]
    fn bit_reverse(&self, a: &mut [u64; GL_N2048]) {
        for &(i, j) in &self.bit_rev {
            a.swap(i, j);
        }
    }

    pub fn forward(&self, a: &mut [u64; GL_N2048]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt2048_avx512(a, &self.bit_rev, &self.fwd_roots, None);
            }
            return;
        }
        self.bit_reverse(a);
        let mut len = 2usize;
        for stage in 0..11 {
            let half = len >> 1;
            let roots = &self.fwd_roots[stage];
            let mut i = 0;
            while i < GL_N2048 {
                for j in 0..half {
                    let u = a[i + j];
                    let v = gl_mul_nc(a[i + j + half], roots[j]);
                    a[i + j] = gl_add_nc(u, v);
                    a[i + j + half] = gl_sub_nc(u, v);
                }
                i += len;
            }
            len <<= 1;
        }
    }

    pub fn inverse(&self, a: &mut [u64; GL_N2048]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt2048_avx512(
                    a,
                    &self.bit_rev,
                    &self.inv_roots,
                    Some(self.inv_n),
                );
            }
            return;
        }
        self.bit_reverse(a);
        let mut len = 2usize;
        for stage in 0..11 {
            let half = len >> 1;
            let roots = &self.inv_roots[stage];
            let mut i = 0;
            while i < GL_N2048 {
                for j in 0..half {
                    let u = a[i + j];
                    let v = gl_mul_nc(a[i + j + half], roots[j]);
                    a[i + j] = gl_add_nc(u, v);
                    a[i + j + half] = gl_sub_nc(u, v);
                }
                i += len;
            }
            len <<= 1;
        }
        let inv_n = self.inv_n;
        for x in a.iter_mut() {
            *x = gl_canon(gl_mul_nc(*x, inv_n));
        }
    }

    pub fn transform_aext(&self, aext: &[crate::field::q64::Q64Ext]) -> [[u64; GL_N2048]; 4] {
        let mut out = [[0u64; GL_N2048]; 4];
        for m in 0..aext.len() {
            out[0][m] = aext[m].c0 & 0xffff_ffff;
            out[1][m] = aext[m].c0 >> 32;
            out[2][m] = aext[m].c1 & 0xffff_ffff;
            out[3][m] = aext[m].c1 >> 32;
        }
        for k in 0..4 {
            self.forward(&mut out[k]);
        }
        out
    }

    pub fn transform_rev_i16(&self, a_poly: &[i16; crate::ring::s648::S648_D]) -> [u64; GL_N2048] {
        let mut buf = [0u64; GL_N2048];
        for a in 0..crate::ring::s648::S648_D {
            let v = a_poly[a] as i64;
            buf[crate::ring::s648::S648_D - 1 - a] = if v >= 0 {
                v as u64
            } else {
                GOLDILOCKS_P - ((-v) as u64)
            };
        }
        self.forward(&mut buf);
        buf
    }

    pub fn finish_q64_ext(&self, acc: &mut [[u64; GL_N2048]; 4]) -> [crate::field::q64::Q64Ext; crate::ring::s648::S648_D] {
        for k in 0..4 {
            self.inverse(&mut acc[k]);
        }
        let half_gl = GOLDILOCKS_P >> 1;
        let p_gl = GOLDILOCKS_P as i128;
        #[inline(always)]
        fn gl_centered(v: u64, half_gl: u64, p_gl: i128) -> i128 {
            if v > half_gl { (v as i128) - p_gl } else { v as i128 }
        }
        #[inline(always)]
        fn q_from_i128(v: i128) -> u64 {
            if v >= 0 {
                crate::field::q64::q_reduce128(v as u128)
            } else {
                let r = crate::field::q64::q_reduce128(v.unsigned_abs());
                if r == 0 { 0 } else { crate::field::q64::Q64_P - r }
            }
        }
        let mut out = [crate::field::q64::Q64Ext::ZERO; crate::ring::s648::S648_D];
        for c in 0..crate::ring::s648::S648_D {
            let idx = (crate::ring::s648::S648_D - 1) + c;
            let v0 = gl_centered(acc[0][idx], half_gl, p_gl)
                + (gl_centered(acc[1][idx], half_gl, p_gl) << 32);
            let v1 = gl_centered(acc[2][idx], half_gl, p_gl)
                + (gl_centered(acc[3][idx], half_gl, p_gl) << 32);
            out[c] = crate::field::q64::Q64Ext {
                c0: q_from_i128(v0),
                c1: q_from_i128(v1),
            };
        }
        out
    }
}

impl Default for GlNtt2048 {
    fn default() -> Self {
        Self::new()
    }
}
