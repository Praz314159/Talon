//! Single-Prime 64-bit Crandall Field `F_q` (`q = 2^64 - 59`), Quadratic Extension `F_{q^2} = F_q[u]/(u^2 - 2)`,
//! Exact 2-Prime Solinas NTT Engine for `R_q = Z_q[Y]/(Y^128 + 1)` (and `R^(3)_q` cyclic-512),
//! Admissible Weight-32 Ternary Challenges `C_128`, and Degree-2 Sumcheck over `F_{q^2}`.
//!
//! Why `q = 2^64 - 59`?
//! 1. `q == 5 (mod 8)` => `2` is a quadratic non-residue (`u^2 - 2` irreducible) AND `Y^128 + 1` splits into
//!    just 2 irreducible factors of degree 64, making every difference in `C_128 - C_128` unconditionally invertible!
//! 2. `ord_243(q) = 162` => `Phi_243(X) = X^162 + X^81 + 1` is ALSO irreducible mod `q` (for `Kestrel_{F_2}`)!
//! 3. Ultra-fast Crandall reduction (`2^64 == 59 mod q`): 1 multiply by 59 + 1 add, zero division.

use std::sync::OnceLock;

use crate::field::goldilocks::{gl_add_nc, gl_canon, gl_mul, gl_mul_nc, gl_pow, gl_sub_nc, GOLDILOCKS_P};
use crate::transcript::{FastPrng, Transcript};

/// Crandall prime `q = 2^64 - 59 = 18446744073709551557`.
pub const Q64_P: u64 = 0xFFFF_FFFF_FFFF_FFC5;
/// `2^64 == 59 (mod q)`.
pub const Q64_C: u64 = 59;
/// Degree of the cyclotomic commitment ring `R = Z[Y]/(Y^128 + 1)`.
pub const R128_D: usize = 128;
pub const R128_LOG_D: usize = 7;

// =============================================================================
// 1. Base Field `F_q` (`q = 2^64 - 59`)
// =============================================================================

#[inline(always)]
pub const fn q_canon(x: u64) -> u64 {
    if x >= Q64_P {
        x - Q64_P
    } else {
        x
    }
}

#[inline(always)]
pub const fn q_add(a: u64, b: u64) -> u64 {
    let (s, c1) = a.overflowing_add(b);
    let (s2, c2) = s.overflowing_add(if c1 { Q64_C } else { 0 });
    let r = if c2 { s2 + Q64_C } else { s2 };
    q_canon(r)
}

#[inline(always)]
pub const fn q_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        Q64_P - (b - a)
    }
}

#[inline(always)]
pub const fn q_neg(a: u64) -> u64 {
    if a == 0 {
        0
    } else {
        Q64_P - a
    }
}

/// Exact division-free Crandall reduction of ANY `x: u128` modulo `q = 2^64 - 59`.
#[inline(always)]
pub const fn q_reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_c = (hi as u128) * (Q64_C as u128);
    let mid_lo = hi_c as u64;
    let mid_hi = (hi_c >> 64) as u64; // <= 58
    let (s1, c1) = lo.overflowing_add(mid_lo);
    let carry = (mid_hi + c1 as u64) * Q64_C; // <= 59 * 59 = 3481
    let (s2, c2) = s1.overflowing_add(carry);
    let s3 = if c2 { s2 + Q64_C } else { s2 };
    q_canon(s3)
}

/// Exact reduction of `lo + hi * 2^128 (mod q)` for `hi < 2^50`.
#[inline(always)]
pub const fn q_reduce_u128_hi(lo: u128, hi: u64) -> u64 {
    let r = q_reduce128(lo);
    if hi == 0 {
        r
    } else {
        // 2^128 == 59^2 = 3481 (mod q)
        let extra = q_reduce128((hi as u128) * (Q64_C as u128 * Q64_C as u128));
        q_add(r, extra)
    }
}

#[inline(always)]
pub const fn q_mul(a: u64, b: u64) -> u64 {
    q_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
pub const fn q_from_i64(x: i64) -> u64 {
    if x >= 0 {
        q_canon(x as u64)
    } else {
        Q64_P - (x.unsigned_abs())
    }
}

#[inline(always)]
pub const fn q_to_centered_i64(x: u64) -> i64 {
    let c = q_canon(x);
    if c > Q64_P / 2 {
        -((Q64_P - c) as i64)
    } else {
        c as i64
    }
}

pub const fn q_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = q_mul(acc, base);
        }
        base = q_mul(base, base);
        exp >>= 1;
    }
    acc
}

#[inline]
pub const fn q_inv(a: u64) -> u64 {
    q_pow(a, Q64_P - 2)
}

// =============================================================================
// 2. Quadratic Extension `F_{q^2} = F_q[u] / (u^2 - 2)` (128-bit Soundness, 16 B)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q64Ext {
    pub c0: u64,
    pub c1: u64,
}

impl Q64Ext {
    pub const ZERO: Self = Self { c0: 0, c1: 0 };
    pub const ONE: Self = Self { c0: 1, c1: 0 };
    pub const WIRE_BYTES: usize = 16;

    #[inline(always)]
    pub const fn from_base(c0: u64) -> Self {
        Self { c0: q_canon(c0), c1: 0 }
    }

    #[inline(always)]
    pub const fn from_i64(v: i64) -> Self {
        Self { c0: q_from_i64(v), c1: 0 }
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.c0 == 0 && self.c1 == 0
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c0: q_add(self.c0, rhs.c0),
            c1: q_add(self.c1, rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c0: q_sub(self.c0, rhs.c0),
            c1: q_sub(self.c1, rhs.c1),
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c0: q_neg(self.c0),
            c1: q_neg(self.c1),
        }
    }

    #[inline(always)]
    pub const fn scale_base(self, s: u64) -> Self {
        Self {
            c0: q_mul(self.c0, s),
            c1: q_mul(self.c1, s),
        }
    }

    #[inline(always)]
    pub const fn scale_i64(self, s: i64) -> Self {
        if s >= 0 {
            self.scale_base(s as u64)
        } else {
            self.neg().scale_base(s.unsigned_abs())
        }
    }

    /// Karatsuba multiplication in `F_q[u]/(u^2 - 2)`: `u^2 = 2`, so `2 * b1` is just `q_add(b1, b1)`.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a0b0 = (self.c0 as u128) * (rhs.c0 as u128);
        let a1b1 = (self.c1 as u128) * (rhs.c1 as u128);
        let a0b1 = (self.c0 as u128) * (rhs.c1 as u128);
        let a1b0 = (self.c1 as u128) * (rhs.c0 as u128);
        let c0 = q_add(q_reduce128(a0b0), q_add(q_reduce128(a1b1), q_reduce128(a1b1)));
        let (s, carry) = a0b1.overflowing_add(a1b0);
        let c1 = q_reduce_u128_hi(s, carry as u64);
        Self { c0, c1 }
    }

    #[inline]
    pub const fn inv(self) -> Self {
        // (a + b u)^{-1} = (a - b u) / (a^2 - 2 b^2)
        let a2 = q_mul(self.c0, self.c0);
        let b2 = q_mul(self.c1, self.c1);
        let norm = q_sub(a2, q_add(b2, b2));
        let inv_norm = q_inv(norm);
        Self {
            c0: q_mul(self.c0, inv_norm),
            c1: q_mul(q_neg(self.c1), inv_norm),
        }
    }

    #[inline]
    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.c0.to_le_bytes());
        out[8..].copy_from_slice(&self.c1.to_le_bytes());
        out
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        tr.absorb_bytes(label, &self.to_bytes());
    }
}

/// Lazy 192-bit accumulator for `Q64Ext` inner products and sumcheck rounds.
#[derive(Clone, Copy, Debug, Default)]
pub struct Q64ExtAcc {
    lo0: u128,
    hi0: u64,
    lo1: u128,
    hi1: u64,
}

impl Q64ExtAcc {
    pub const ZERO: Self = Self { lo0: 0, hi0: 0, lo1: 0, hi1: 0 };

    #[inline(always)]
    pub fn add_assign(&mut self, v: Q64Ext) {
        let (s0, c0) = self.lo0.overflowing_add(v.c0 as u128);
        self.lo0 = s0;
        self.hi0 += c0 as u64;
        let (s1, c1) = self.lo1.overflowing_add(v.c1 as u128);
        self.lo1 = s1;
        self.hi1 += c1 as u64;
    }

    #[inline(always)]
    pub fn add_scaled_u64(&mut self, v: Q64Ext, s: u64) {
        let (s0, c0) = self.lo0.overflowing_add((v.c0 as u128) * (s as u128));
        self.lo0 = s0;
        self.hi0 += c0 as u64;
        let (s1, c1) = self.lo1.overflowing_add((v.c1 as u128) * (s as u128));
        self.lo1 = s1;
        self.hi1 += c1 as u64;
    }

    #[inline(always)]
    pub fn add_scaled_i64(&mut self, v: Q64Ext, s: i64) {
        if s > 0 {
            self.add_scaled_u64(v, s as u64);
        } else if s < 0 {
            self.add_scaled_u64(v.neg(), s.unsigned_abs());
        }
    }

    #[inline(always)]
    pub fn add_mul(&mut self, a: Q64Ext, b: Q64Ext) {
        let p0 = (a.c0 as u128) * (b.c0 as u128);
        let p1 = (a.c1 as u128) * (b.c1 as u128);
        let (s0a, c0a) = self.lo0.overflowing_add(p0);
        let (s0b, c0b) = s0a.overflowing_add(p1);
        let (s0c, c0c) = s0b.overflowing_add(p1);
        self.lo0 = s0c;
        self.hi0 += (c0a as u64) + (c0b as u64) + (c0c as u64);

        let q0 = (a.c0 as u128) * (b.c1 as u128);
        let q1 = (a.c1 as u128) * (b.c0 as u128);
        let (s1a, c1a) = self.lo1.overflowing_add(q0);
        let (s1b, c1b) = s1a.overflowing_add(q1);
        self.lo1 = s1b;
        self.hi1 += (c1a as u64) + (c1b as u64);
    }

    #[inline(always)]
    pub const fn finalize(self) -> Q64Ext {
        Q64Ext {
            c0: q_reduce_u128_hi(self.lo0, self.hi0),
            c1: q_reduce_u128_hi(self.lo1, self.hi1),
        }
    }
}

pub fn challenge_q64_ext(tr: &mut Transcript, label: &[u8]) -> Q64Ext {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0x5164_0001);
    let lim = u64::MAX - (u64::MAX % Q64_P);
    let c0 = loop {
        let r = prng.next_u64();
        if r < lim {
            break r % Q64_P;
        }
    };
    let c1 = loop {
        let r = prng.next_u64();
        if r < lim {
            break r % Q64_P;
        }
    };
    Q64Ext { c0, c1 }
}

pub fn challenge_q64_ext_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Q64Ext> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0x5164_0002);
    let lim = u64::MAX - (u64::MAX % Q64_P);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c0 = loop {
            let r = prng.next_u64();
            if r < lim {
                break r % Q64_P;
            }
        };
        let c1 = loop {
            let r = prng.next_u64();
            if r < lim {
                break r % Q64_P;
            }
        };
        out.push(Q64Ext { c0, c1 });
    }
    out
}

// =============================================================================
// 3. Second 64-bit Solinas NTT Prime `p2 = 2^64 - 2^34 + 1` & Exact 2-Prime CRT -> `q`
// =============================================================================

/// `p2 = 2^64 - 4*2^32 + 1 = 2^64 - 2^34 + 1 = 18446744056529682433` (`2^34 | p2 - 1`).
pub const P2: u64 = 0xFFFF_FFFC_0000_0001;
/// `eps2 = 2^34 - 1 = 0x3_FFFF_FFFF`, so `2^64 == eps2 (mod p2)`.
const P2_EPS: u64 = 0x0000_0003_FFFF_FFFF;
const INV_P1_MOD_P2: u64 = 0xFFFF_FFFB_AAAA_AAAD;
const P1_MOD_Q64: u64 = GOLDILOCKS_P; // since GOLDILOCKS_P < Q64_P
const P1P2_MOD_Q64: u64 = 0xFFFF_FED4_0000_0EC1;

#[inline(always)]
pub const fn p2_canon(x: u64) -> u64 {
    if x >= P2 {
        x - P2
    } else {
        x
    }
}

#[inline(always)]
pub const fn p2_add(a: u64, b: u64) -> u64 {
    let (s, c1) = a.overflowing_add(b);
    let (s2, c2) = s.overflowing_add(if c1 { P2_EPS } else { 0 });
    let r = if c2 { s2 + P2_EPS } else { s2 };
    p2_canon(r)
}

#[inline(always)]
pub const fn p2_sub(a: u64, b: u64) -> u64 {
    if a >= b {
        a - b
    } else {
        P2 - (b - a)
    }
}

#[inline(always)]
pub const fn p2_add_nc(a: u64, b: u64) -> u64 {
    let (s, c1) = a.overflowing_add(b);
    let (s, c2) = s.overflowing_add((c1 as u64).wrapping_neg() & P2_EPS);
    s.wrapping_add((c2 as u64).wrapping_neg() & P2_EPS)
}

#[inline(always)]
pub const fn p2_sub_nc(a: u64, b: u64) -> u64 {
    let (d, b1) = a.overflowing_sub(b);
    let (d, b2) = d.overflowing_sub((b1 as u64).wrapping_neg() & P2_EPS);
    d.wrapping_sub((b2 as u64).wrapping_neg() & P2_EPS)
}

/// Branchless non-canonical Solinas reduction of ANY `x: u128` into `[0, 2^64)` congruent mod `P2 = 2^64 - 2^34 + 1`.
#[inline(always)]
pub const fn p2_reduce128_nc(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    // hi * (2^34 - 1) = (hi << 34) - hi (128-bit):
    let hi_lo = hi.wrapping_shl(34);
    let hi_hi = hi >> 30; // < 2^34
    let (p_lo, b0) = hi_lo.overflowing_sub(hi);
    let p_hi = hi_hi - (b0 as u64); // < 2^34
    let (s1, c1) = lo.overflowing_add(p_lo);
    let hi2 = p_hi + (c1 as u64); // <= 2^34
    // hi2 * (2^34 - 1) <= 2^68 - 2^34:
    let hi2_lo = hi2.wrapping_shl(34);
    let hi2_hi = hi2 >> 30; // <= 16
    let (p2_lo, b1) = hi2_lo.overflowing_sub(hi2);
    let p2_hi = hi2_hi - (b1 as u64); // <= 16
    let (s2, c2) = s1.overflowing_add(p2_lo);
    let carry = (p2_hi + c2 as u64) * P2_EPS; // <= 17 * 2^34 < 2^39
    let (s3, c3) = s2.overflowing_add(carry);
    s3.wrapping_add((c3 as u64).wrapping_neg() & P2_EPS)
}

#[inline(always)]
pub const fn p2_mul_nc(a: u64, b: u64) -> u64 {
    p2_reduce128_nc((a as u128) * (b as u128))
}

/// Exact division-free Solinas reduction of ANY `x: u128` modulo `p2 = 2^64 - 2^34 + 1`.
#[inline(always)]
pub const fn p2_reduce128(x: u128) -> u64 {
    p2_canon(p2_reduce128_nc(x))
}

#[inline(always)]
pub const fn p2_mul(a: u64, b: u64) -> u64 {
    p2_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
pub const fn p2_from_i64(x: i64) -> u64 {
    if x >= 0 {
        p2_canon(x as u64)
    } else {
        P2 - x.unsigned_abs()
    }
}

pub const fn p2_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = p2_mul(acc, base);
        }
        base = p2_mul(base, base);
        exp >>= 1;
    }
    acc
}

#[inline]
pub const fn p2_inv(a: u64) -> u64 {
    p2_pow(a, P2 - 2)
}

/// Exact signed 2-prime CRT lift from `(r1 mod p1, r2 mod p2)` directly into `F_q` (`q = 2^64 - 59`).
/// Exact for every signed integer `x` with `|x| < (p1 * p2) / 2 ~ 2^127`!
#[inline(always)]
pub const fn crt_p1_p2_to_q(r1: u64, r2: u64) -> u64 {
    let r1_mod_p2 = p2_canon(r1);
    let diff = p2_sub(r2, r1_mod_p2);
    let t = p2_mul(diff, INV_P1_MOD_P2);
    let is_neg = t > (P2 >> 1) || (t == (P2 >> 1) && r1 > (GOLDILOCKS_P >> 1));
    let val = q_add(r1, q_mul(t, P1_MOD_Q64));
    if is_neg {
        q_sub(val, P1P2_MOD_Q64)
    } else {
        val
    }
}

// =============================================================================
// 4. Direct 128-Point Negacyclic Dual-Prime NTT for `R_q = Z_q[Y]/(Y^128 + 1)`
// =============================================================================

/// Primitive 256th roots of unity: `psi^128 == -1 (mod p)`.
const PSI1_256: u64 = 0xBF79_143C_E60C_A966;
const PSI2_256: u64 = 0xD616_1BF7_2949_4E18;

#[derive(Clone)]
pub struct DualNegacyclicNtt128 {
    pub psi1_pow: [u64; R128_D],
    pub psi1_inv_pow: [u64; R128_D],
    /// Flat packed twiddles: stage `st` (`half = 1 << st`) lives at `[half .. 2*half)`.
    pub tw1_fwd: [u64; R128_D],
    pub tw1_inv: [u64; R128_D],
    pub inv_n1: u64,

    pub psi2_pow: [u64; R128_D],
    pub psi2_inv_pow: [u64; R128_D],
    pub tw2_fwd: [u64; R128_D],
    pub tw2_inv: [u64; R128_D],
    pub inv_n2: u64,
}

impl Default for DualNegacyclicNtt128 {
    fn default() -> Self {
        Self::new()
    }
}

impl DualNegacyclicNtt128 {
    pub fn new() -> Self {
        let n = R128_D;
        let psi1_inv = gl_pow(PSI1_256, GOLDILOCKS_P - 2);
        let psi2_inv = p2_inv(PSI2_256);
        let mut psi1_pow = [1u64; R128_D];
        let mut psi1_inv_pow = [1u64; R128_D];
        let mut psi2_pow = [1u64; R128_D];
        let mut psi2_inv_pow = [1u64; R128_D];
        for i in 1..n {
            psi1_pow[i] = gl_mul(psi1_pow[i - 1], PSI1_256);
            psi1_inv_pow[i] = gl_mul(psi1_inv_pow[i - 1], psi1_inv);
            psi2_pow[i] = p2_mul(psi2_pow[i - 1], PSI2_256);
            psi2_inv_pow[i] = p2_mul(psi2_inv_pow[i - 1], psi2_inv);
        }
        let w1 = gl_mul(PSI1_256, PSI1_256);
        let w1_inv = gl_pow(w1, GOLDILOCKS_P - 2);
        let w2 = p2_mul(PSI2_256, PSI2_256);
        let w2_inv = p2_inv(w2);

        let build_tw = |w_root: u64, mul_fn: fn(u64, u64) -> u64, pow_fn: fn(u64, u64) -> u64| {
            let mut tws = [1u64; R128_D];
            let mut len = 2usize;
            while len <= n {
                let half = len / 2;
                let step = pow_fn(w_root, (n / len) as u64);
                let mut cur = 1u64;
                for j in 0..half {
                    tws[half + j] = cur;
                    cur = mul_fn(cur, step);
                }
                len <<= 1;
            }
            tws
        };

        let inv_n1 = gl_pow(n as u64, GOLDILOCKS_P - 2);
        let inv_n2 = p2_inv(n as u64);
        for i in 0..n {
            psi1_inv_pow[i] = gl_mul(psi1_inv_pow[i], inv_n1);
            psi2_inv_pow[i] = p2_mul(psi2_inv_pow[i], inv_n2);
        }

        Self {
            psi1_pow,
            psi1_inv_pow,
            tw1_fwd: build_tw(w1, gl_mul, gl_pow),
            tw1_inv: build_tw(w1_inv, gl_mul, gl_pow),
            inv_n1,
            psi2_pow,
            psi2_inv_pow,
            tw2_fwd: build_tw(w2, p2_mul, p2_pow),
            tw2_inv: build_tw(w2_inv, p2_mul, p2_pow),
            inv_n2,
        }
    }

    #[inline(always)]
    fn bit_reverse(a: &mut [u64; R128_D]) {
        const BITREV128: [u8; 128] = [
            0, 64, 32, 96, 16, 80, 48, 112, 8, 72, 40, 104, 24, 88, 56, 120,
            4, 68, 36, 100, 20, 84, 52, 116, 12, 76, 44, 108, 28, 92, 60, 124,
            2, 66, 34, 98, 18, 82, 50, 114, 10, 74, 42, 106, 26, 90, 58, 122,
            6, 70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62, 126,
            1, 65, 33, 97, 17, 81, 49, 113, 9, 73, 41, 105, 25, 89, 57, 121,
            5, 69, 37, 101, 21, 85, 53, 117, 13, 77, 45, 109, 29, 93, 61, 125,
            3, 67, 35, 99, 19, 83, 51, 115, 11, 75, 43, 107, 27, 91, 59, 123,
            7, 71, 39, 103, 23, 87, 55, 119, 15, 79, 47, 111, 31, 95, 63, 127,
        ];
        for i in 0..R128_D {
            let j = BITREV128[i] as usize;
            if i < j {
                a.swap(i, j);
            }
        }
    }

    #[inline]
    pub fn forward_p1(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt128_fwd_avx512(a, &self.psi1_pow, &self.tw1_fwd);
            }
            return;
        }
        for i in 0..R128_D {
            a[i] = gl_mul_nc(a[i], self.psi1_pow[i]);
        }
        Self::bit_reverse(a);
        // Stage 0 (half = 1, tw = 1): zero muls!
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = gl_add_nc(u, v);
            a[base + 1] = gl_sub_nc(u, v);
            base += 2;
        }
        // Stages 1..7 (half = 2, 4, 8, 16, 32, 64)
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw1_fwd[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = gl_add_nc(u0, v0);
                a[base + half] = gl_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = gl_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = gl_add_nc(u, v);
                    a[base + j + half] = gl_sub_nc(u, v);
                }
                base += len;
            }
        }
    }

    #[inline]
    pub fn inverse_p1(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt128_inv_avx512(a, &self.psi1_inv_pow, &self.tw1_inv);
            }
            return;
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = gl_add_nc(u, v);
            a[base + 1] = gl_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw1_inv[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = gl_add_nc(u0, v0);
                a[base + half] = gl_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = gl_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = gl_add_nc(u, v);
                    a[base + j + half] = gl_sub_nc(u, v);
                }
                base += len;
            }
        }
        for i in 0..R128_D {
            a[i] = gl_canon(gl_mul_nc(a[i], self.psi1_inv_pow[i]));
        }
    }

    #[inline]
    pub fn forward_p2(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::p2_ntt128_fwd_avx512(a, &self.psi2_pow, &self.tw2_fwd);
            }
            return;
        }
        for i in 0..R128_D {
            a[i] = p2_mul_nc(a[i], self.psi2_pow[i]);
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = p2_add_nc(u, v);
            a[base + 1] = p2_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw2_fwd[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = p2_add_nc(u0, v0);
                a[base + half] = p2_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = p2_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = p2_add_nc(u, v);
                    a[base + j + half] = p2_sub_nc(u, v);
                }
                base += len;
            }
        }
    }

    #[inline]
    pub fn inverse_p2(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::p2_ntt128_inv_avx512(a, &self.psi2_inv_pow, &self.tw2_inv);
            }
            return;
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = p2_add_nc(u, v);
            a[base + 1] = p2_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw2_inv[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = p2_add_nc(u0, v0);
                a[base + half] = p2_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = p2_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = p2_add_nc(u, v);
                    a[base + j + half] = p2_sub_nc(u, v);
                }
                base += len;
            }
        }
        for i in 0..R128_D {
            a[i] = p2_canon(p2_mul_nc(a[i], self.psi2_inv_pow[i]));
        }
    }

    /// Precompute `(ntt_p1, ntt_p2)` of a polynomial in `R_q` (coefficients in `[0, q)`).
    #[inline]
    pub fn precompute_q(&self, a: &[u64; R128_D]) -> ([u64; R128_D], [u64; R128_D]) {
        let mut a1 = [0u64; R128_D];
        let mut a2 = [0u64; R128_D];
        for i in 0..R128_D {
            let c = q_canon(a[i]);
            a1[i] = if c >= GOLDILOCKS_P { c - GOLDILOCKS_P } else { c };
            a2[i] = p2_canon(c);
        }
        self.forward_p1(&mut a1);
        self.forward_p2(&mut a2);
        (a1, a2)
    }

    /// Exact product of two arbitrary polynomials in `R_q = Z_q[Y]/(Y^128 + 1)`.
    /// Splits `b = b_lo + 2^32 * b_hi` (each limb `< 2^32`) so exact product `< 128 * 2^32 * q < 2^103 << p1*p2/2`.
    pub fn mul_full_q(&self, a_p1: &[u64; R128_D], a_p2: &[u64; R128_D], b: &[u64; R128_D]) -> [u64; R128_D] {
        let mut bl1 = [0u64; R128_D];
        let mut bl2 = [0u64; R128_D];
        let mut bh1 = [0u64; R128_D];
        let mut bh2 = [0u64; R128_D];
        for i in 0..R128_D {
            let v = q_canon(b[i]);
            let lo = v & 0xFFFF_FFFF;
            let hi = v >> 32;
            bl1[i] = lo;
            bl2[i] = lo;
            bh1[i] = hi;
            bh2[i] = hi;
        }
        self.forward_p1(&mut bl1);
        self.forward_p2(&mut bl2);
        self.forward_p1(&mut bh1);
        self.forward_p2(&mut bh2);
        for s in 0..R128_D {
            bl1[s] = gl_mul(bl1[s], a_p1[s]);
            bl2[s] = p2_mul(bl2[s], a_p2[s]);
            bh1[s] = gl_mul(bh1[s], a_p1[s]);
            bh2[s] = p2_mul(bh2[s], a_p2[s]);
        }
        self.inverse_p1(&mut bl1);
        self.inverse_p2(&mut bl2);
        self.inverse_p1(&mut bh1);
        self.inverse_p2(&mut bh2);
        let shift32 = 1u64 << 32;
        let mut out = [0u64; R128_D];
        for i in 0..R128_D {
            let lo_q = crt_p1_p2_to_q(bl1[i], bl2[i]);
            let hi_q = crt_p1_p2_to_q(bh1[i], bh2[i]);
            out[i] = q_add(lo_q, q_mul(hi_q, shift32));
        }
        out
    }

    /// Exact negacyclic product `a * b mod (Y^128 + 1)` over `F_{q^2}` (for verifier Tree-Ajtai MLE).
    pub fn mul_q64_ext_by_precomp(
        &self,
        a_p1: &[u64; R128_D],
        a_p2: &[u64; R128_D],
        b: &[Q64Ext; R128_D],
    ) -> [Q64Ext; R128_D] {
        let mut b0 = [0u64; R128_D];
        let mut b1 = [0u64; R128_D];
        for i in 0..R128_D {
            b0[i] = b[i].c0;
            b1[i] = b[i].c1;
        }
        let r0 = self.mul_full_q(a_p1, a_p2, &b0);
        let r1 = self.mul_full_q(a_p1, a_p2, &b1);
        let mut out = [Q64Ext::ZERO; R128_D];
        for i in 0..R128_D {
            out[i] = Q64Ext { c0: r0[i], c1: r1[i] };
        }
        out
    }
}

/// Adjoint of negacyclic multiplication by `a in R_q`: for `alpha in F_{q^2}^128`,
/// computes `out[j] = sum_k alpha[k] * (a * Y^j)_k = sum_k alpha[k] * a_{k - j}` (negacyclic).
/// Notice `(a^adj)_0 = a_0` and `(a^adj)_t = -a_{128 - t}` for `1 <= t < 128`!
#[inline]
pub fn negacyclic_adjoint_poly_q(a: &[u64; R128_D]) -> [u64; R128_D] {
    let mut adj = [0u64; R128_D];
    adj[0] = q_canon(a[0]);
    for t in 1..R128_D {
        adj[t] = q_neg(q_canon(a[R128_D - t]));
    }
    adj
}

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
            let mut prng = FastPrng::from_seed(&seed, 0xC128_0000 + i as u64);
            loop {
                // Fisher-Yates partial shuffle for 32 distinct indices in 0..128
                let mut pool = [0u8; 128];
                for idx in 0..128 {
                    pool[idx] = idx as u8;
                }
                let mut nz_idx = [0u8; 32];
                let mut nz_sgn = [0i8; 32];
                let sgn_bits = prng.next_u64();
                for t in 0..32 {
                    let rem = (128 - t) as u64;
                    let lim = (u64::MAX / rem) * rem;
                    let r = loop {
                        let x = prng.next_u64();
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

// =============================================================================
// 6. Multilinear `eq` & Degree-2 Sumcheck over `F_{q^2}`
// =============================================================================

pub fn build_eq_table_q64_lsb(r: &[Q64Ext]) -> Vec<Q64Ext> {
    let mut tbl = vec![Q64Ext::ONE];
    for &ri in r {
        let one_minus = Q64Ext::ONE.sub(ri);
        let prev_len = tbl.len();
        tbl.resize(prev_len * 2, Q64Ext::ZERO);
        for j in 0..prev_len {
            let v = tbl[j];
            tbl[j] = v.mul(one_minus);
            tbl[j + prev_len] = v.mul(ri);
        }
    }
    tbl
}

pub fn eval_eq_q64_lsb(r: &[Q64Ext], x: &[Q64Ext]) -> Q64Ext {
    assert_eq!(r.len(), x.len());
    let mut acc = Q64Ext::ONE;
    for i in 0..r.len() {
        let t1 = r[i].mul(x[i]);
        let t0 = Q64Ext::ONE.sub(r[i]).mul(Q64Ext::ONE.sub(x[i]));
        acc = acc.mul(t1.add(t0));
    }
    acc
}

/// Evaluate the MLE of a small-integer vector `w` at LSB-first point `r` over `F_{q^2}`.
pub fn eval_mle_i64_q64_lsb(w: &[i64], r: &[Q64Ext]) -> Q64Ext {
    let eq = build_eq_table_q64_lsb(r);
    assert_eq!(w.len(), eq.len());
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..w.len() {
        let v = w[i];
        if v != 0 {
            acc.add_scaled_i64(eq[i], v);
        }
    }
    acc.finalize()
}

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg2Q64 {
    pub g0: Q64Ext,
    pub g2: Q64Ext,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg2Q64 {
    pub rounds: Vec<SumcheckRoundDeg2Q64>,
    pub final_a: Q64Ext,
    pub final_b: Q64Ext,
}

impl SumcheckProofDeg2Q64 {
    pub fn wire_bytes(&self) -> usize {
        (self.rounds.len() * 2 + 2) * Q64Ext::WIRE_BYTES
    }

    pub fn write_to(&self, w: &mut crate::wire::ByteWriter) {
        w.write_u8(self.rounds.len() as u8);
        for rd in &self.rounds {
            rd.g0.write_to(w);
            rd.g2.write_to(w);
        }
        self.final_a.write_to(w);
        self.final_b.write_to(w);
    }

    pub fn read_from(
        r: &mut crate::wire::ByteReader<'_>,
        expected_rounds: usize,
    ) -> Result<Self, crate::error::WireError> {
        let n_rounds = r.read_u8()? as usize;
        if n_rounds != expected_rounds {
            return Err(crate::error::WireError::LengthMismatch {
                expected: expected_rounds,
                got: n_rounds,
            });
        }
        let mut rounds = Vec::with_capacity(n_rounds);
        for _ in 0..n_rounds {
            let g0 = Q64Ext::read_from(r)?;
            let g2 = Q64Ext::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        }
        let final_a = Q64Ext::read_from(r)?;
        let final_b = Q64Ext::read_from(r)?;
        Ok(Self {
            rounds,
            final_a,
            final_b,
        })
    }
}

impl Q64Ext {
    #[inline]
    pub fn write_to(&self, w: &mut crate::wire::ByteWriter) {
        w.write_u64(self.c0);
        w.write_u64(self.c1);
    }

    #[inline]
    pub fn read_from(r: &mut crate::wire::ByteReader<'_>) -> Result<Self, crate::error::WireError> {
        let c0 = r.read_u64()?;
        let c1 = r.read_u64()?;
        if c0 >= Q64_P || c1 >= Q64_P {
            return Err(crate::error::WireError::NonCanonicalFieldElement);
        }
        Ok(Self { c0, c1 })
    }
}

#[inline]
fn q64_num_threads() -> usize {
    crate::config::num_threads()
}

/// Prove `sum_{x in {0,1}^mu} a(x) * b(x) = claim` in LSB-first order over `F_{q^2}`,
/// where `a` starts as small `i64` values (round 0 uses pure integer-scaled additions;
/// rounds with `half >= 16384` run in parallel across threads!).
pub fn prove_deg2_q64_small(
    a_small: &[i64],
    mut b: Vec<Q64Ext>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q64, Vec<Q64Ext>) {
    let n = a_small.len();
    assert!(n.is_power_of_two() && b.len() == n);
    let mu = n.trailing_zeros() as usize;
    let nt = q64_num_threads();
    let mut rounds = Vec::with_capacity(mu);
    let mut chs = Vec::with_capacity(mu);

    // Round 0: integer-scaled `a_small` (AVX-512 8-wide on Zen 4/5, scalar fallback otherwise!)
    let half0 = n / 2;
    let use_avx = crate::arch::avx512::has_avx512_q64();
    let eval_r0 = |start: usize, end: usize, b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            return unsafe {
                crate::arch::avx512::x86::sumcheck_round0_eval_avx512(a_small, b_ref, start, end)
            };
        }
        let _ = use_avx;
        let mut g0_acc = Q64ExtAcc::ZERO;
        let mut g2_acc = Q64ExtAcc::ZERO;
        for i in start..end {
            let a0 = a_small[2 * i];
            let a1 = a_small[2 * i + 1];
            let b0 = b_ref[2 * i];
            let b1 = b_ref[2 * i + 1];
            if a0 != 0 {
                g0_acc.add_scaled_i64(b0, a0);
            }
            let a2 = 2 * a1 - a0;
            if a2 != 0 {
                let b2 = b1.add(b1).sub(b0);
                g2_acc.add_scaled_i64(b2, a2);
            }
        }
        (g0_acc.finalize(), g2_acc.finalize())
    };
    let (g0, g2) = if nt > 1 && half0 >= 4096 {
        let n_chunks = (nt * 2).min(half0 / 1024).max(1);
        let chunk = half0.div_ceil(n_chunks);
        let b_ref = &b;
        let partials = crate::config::par_map_range(n_chunks, |t| {
            let start = t * chunk;
            if start >= half0 {
                return (Q64Ext::ZERO, Q64Ext::ZERO);
            }
            let end = (start + chunk).min(half0);
            eval_r0(start, end, b_ref)
        });
        let mut s0 = Q64Ext::ZERO;
        let mut s2 = Q64Ext::ZERO;
        for (p0, p2) in partials {
            s0 = s0.add(p0);
            s2 = s2.add(p2);
        }
        (s0, s2)
    } else {
        eval_r0(0, half0, &b)
    };
    g0.absorb_into(label, tr);
    g2.absorb_into(label, tr);
    let r0 = challenge_q64_ext(tr, label);
    rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
    chs.push(r0);

    let fold_r0 = |base: usize, a_ch: &mut [Q64Ext], b_ch: &mut [Q64Ext], b_ref: &[Q64Ext]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            unsafe {
                crate::arch::avx512::x86::sumcheck_round0_fold_avx512(
                    a_small, b_ref, a_ch, b_ch, base, r0,
                );
            }
            return;
        }
        for off in 0..a_ch.len() {
            let i = base + off;
            let a0 = a_small[2 * i];
            let a1 = a_small[2 * i + 1];
            a_ch[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            let b0 = b_ref[2 * i];
            let b1 = b_ref[2 * i + 1];
            b_ch[off] = b0.add(r0.mul(b1.sub(b0)));
        }
    };
    let mut a = vec![Q64Ext::ZERO; half0];
    let mut next_b = vec![Q64Ext::ZERO; half0];
    if nt > 1 && half0 >= 4096 {
        use rayon::prelude::*;
        let n_chunks = (nt * 2).min(half0 / 1024).max(1);
        let chunk = half0.div_ceil(n_chunks);
        let b_ref = &b;
        a.par_chunks_mut(chunk)
            .zip(next_b.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(t, (a_ch, b_ch))| fold_r0(t * chunk, a_ch, b_ch, b_ref));
    } else {
        fold_r0(0, &mut a, &mut next_b, &b);
    }
    b = next_b;

    let mut na_buf: Vec<Q64Ext> = Vec::new();
    let mut nb_buf: Vec<Q64Ext> = Vec::new();
    for _rd in 1..mu {
        let half = a.len() / 2;
        let eval_rk = |start: usize, end: usize, a_ref: &[Q64Ext], b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
            #[cfg(target_arch = "x86_64")]
            if use_avx {
                return unsafe {
                    crate::arch::avx512::x86::sumcheck_roundk_eval_avx512(a_ref, b_ref, start, end)
                };
            }
            let mut g0_acc = Q64ExtAcc::ZERO;
            let mut g2_acc = Q64ExtAcc::ZERO;
            for i in start..end {
                let a0 = a_ref[2 * i];
                let a1 = a_ref[2 * i + 1];
                let b0 = b_ref[2 * i];
                let b1 = b_ref[2 * i + 1];
                g0_acc.add_mul(a0, b0);
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                g2_acc.add_mul(a2, b2);
            }
            (g0_acc.finalize(), g2_acc.finalize())
        };
        let (g0, g2) = if nt > 1 && half >= 4096 {
            let n_chunks = (nt * 2).min(half / 1024).max(1);
            let chunk = half.div_ceil(n_chunks);
            let a_ref = &a;
            let b_ref = &b;
            let partials = crate::config::par_map_range(n_chunks, |t| {
                let start = t * chunk;
                if start >= half {
                    return (Q64Ext::ZERO, Q64Ext::ZERO);
                }
                let end = (start + chunk).min(half);
                eval_rk(start, end, a_ref, b_ref)
            });
            let mut s0 = Q64Ext::ZERO;
            let mut s2 = Q64Ext::ZERO;
            for (p0, p2) in partials {
                s0 = s0.add(p0);
                s2 = s2.add(p2);
            }
            (s0, s2)
        } else {
            eval_rk(0, half, &a, &b)
        };
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        chs.push(r);

        let fold_rk = |base: usize, a_ch: &mut [Q64Ext], b_ch: &mut [Q64Ext], a_ref: &[Q64Ext], b_ref: &[Q64Ext]| {
            #[cfg(target_arch = "x86_64")]
            if use_avx {
                unsafe {
                    crate::arch::avx512::x86::sumcheck_roundk_fold_avx512(
                        a_ref, b_ref, a_ch, b_ch, base, r,
                    );
                }
                return;
            }
            for off in 0..a_ch.len() {
                let i = base + off;
                let a0 = a_ref[2 * i];
                let a1 = a_ref[2 * i + 1];
                a_ch[off] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b_ref[2 * i];
                let b1 = b_ref[2 * i + 1];
                b_ch[off] = b0.add(r.mul(b1.sub(b0)));
            }
        };
        if nt > 1 && half >= 4096 {
            use rayon::prelude::*;
            let n_chunks = (nt * 2).min(half / 1024).max(1);
            let chunk = half.div_ceil(n_chunks);
            na_buf.resize(half, Q64Ext::ZERO);
            nb_buf.resize(half, Q64Ext::ZERO);
            let a_ref = &a;
            let b_ref = &b;
            na_buf
                .par_chunks_mut(chunk)
                .zip(nb_buf.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(t, (a_ch, b_ch))| fold_rk(t * chunk, a_ch, b_ch, a_ref, b_ref));
            std::mem::swap(&mut a, &mut na_buf);
            std::mem::swap(&mut b, &mut nb_buf);
        } else if use_avx && half >= 16 {
            na_buf.resize(half, Q64Ext::ZERO);
            nb_buf.resize(half, Q64Ext::ZERO);
            fold_rk(0, &mut na_buf, &mut nb_buf, &a, &b);
            std::mem::swap(&mut a, &mut na_buf);
            std::mem::swap(&mut b, &mut nb_buf);
        } else {
            for i in 0..half {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                a[i] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                b[i] = b0.add(r.mul(b1.sub(b0)));
            }
            a.truncate(half);
            b.truncate(half);
        }
    }

    (
        SumcheckProofDeg2Q64 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        chs,
    )
}

/// Verify a degree-2 sumcheck proof over `F_{q^2}`. Returns `(challenges, final_a, final_b)`.
pub fn verify_deg2_q64(
    claim: Q64Ext,
    mu: usize,
    proof: &SumcheckProofDeg2Q64,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Q64Ext>, Q64Ext, Q64Ext), &'static str> {
    if proof.rounds.len() != mu {
        return Err("q64 deg2 sumcheck round count mismatch");
    }
    let inv2 = Q64Ext::from_base(q_inv(2));
    let mut cur = claim;
    let mut chs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        rd.g0.absorb_into(label, tr);
        rd.g2.absorb_into(label, tr);
        let r = challenge_q64_ext(tr, label);
        chs.push(r);

        let g0 = rd.g0;
        let g1 = cur.sub(g0);
        let g2 = rd.g2;
        // Quadratic Lagrange interpolation at r from (0, g0), (1, g1), (2, g2):
        // g(r) = g0 + r * (g1 - g0) + r*(r - 1)/2 * (g2 - 2*g1 + g0)
        let d1 = g1.sub(g0);
        let d2 = g2.sub(g1.add(g1)).add(g0);
        let quad = r.mul(r.sub(Q64Ext::ONE)).mul(inv2).mul(d2);
        cur = g0.add(r.mul(d1)).add(quad);
    }
    if cur != proof.final_a.mul(proof.final_b) {
        return Err("q64 deg2 sumcheck terminal check failed");
    }
    Ok((chs, proof.final_a, proof.final_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q64_field_and_ext_and_crt() {
        let mut prng = FastPrng::from_seed(&[0x42; 32], 1);
        for _ in 0..5000 {
            let a = prng.next_u64() % Q64_P;
            let b = prng.next_u64() % Q64_P;
            assert_eq!(q_add(a, b), (((a as u128) + (b as u128)) % (Q64_P as u128)) as u64);
            assert_eq!(q_mul(a, b), (((a as u128) * (b as u128)) % (Q64_P as u128)) as u64);
            if a != 0 {
                assert_eq!(q_mul(a, q_inv(a)), 1);
            }
            let x = Q64Ext { c0: a, c1: b };
            if !x.is_zero() {
                assert_eq!(x.mul(x.inv()), Q64Ext::ONE);
            }
        }
        // Test exact 2-prime CRT for large positive and negative signed 120-bit integers
        for _ in 0..5000 {
            let lo = prng.next_u64() as i128;
            let hi = ((prng.next_u64() % (1u64 << 55)) as i128) - (1i128 << 54);
            let x: i128 = (hi << 64) + lo;
            let r1 = x.rem_euclid(GOLDILOCKS_P as i128) as u64;
            let r2 = x.rem_euclid(P2 as i128) as u64;
            let expected = x.rem_euclid(Q64_P as i128) as u64;
            assert_eq!(crt_p1_p2_to_q(r1, r2), expected);
        }
    }

    #[test]
    fn test_dual_ntt128_and_challenge128_adjoint() {
        let ntt = DualNegacyclicNtt128::new();
        let mut prng = FastPrng::from_seed(&[0x77; 32], 2);
        let mut a = [0u64; R128_D];
        let mut b = [0u64; R128_D];
        for i in 0..R128_D {
            a[i] = prng.next_u64() % Q64_P;
            b[i] = prng.next_u64() % Q64_P;
        }
        let (ap1, ap2) = ntt.precompute_q(&a);
        let got = ntt.mul_full_q(&ap1, &ap2, &b);
        // Schoolbook negacyclic reference
        let mut expected = [0u64; R128_D];
        for i in 0..R128_D {
            for j in 0..R128_D {
                let prod = q_mul(a[i], b[j]);
                if i + j < R128_D {
                    expected[i + j] = q_add(expected[i + j], prod);
                } else {
                    expected[i + j - R128_D] = q_sub(expected[i + j - R128_D], prod);
                }
            }
        }
        assert_eq!(got, expected);

        // Verify Challenge128 operator norm <= 12 and exact adjoint identity
        let mut tr = Transcript::new(b"test_c128");
        let cs = Challenge128::sample_vec(&mut tr, b"c", 4);
        let alpha = challenge_q64_ext_vec(&mut tr, b"alpha", R128_D);
        let x: Vec<i64> = (0..R128_D).map(|i| (i as i64 * 17) - 900).collect();
        for c in &cs {
            assert!(c.operator_norm() <= 12.0);
            let mut cx = [0i64; R128_D];
            c.mac_i64(&mut cx, &x);
            let mut lhs = Q64Ext::ZERO;
            for i in 0..R128_D {
                lhs = lhs.add(alpha[i].scale_i64(cx[i]));
            }
            let adj = c.mul_adjoint_q64_ext(&alpha);
            let mut rhs = Q64Ext::ZERO;
            for i in 0..R128_D {
                rhs = rhs.add(adj[i].scale_i64(x[i]));
            }
            assert_eq!(lhs, rhs);
        }
    }
}
