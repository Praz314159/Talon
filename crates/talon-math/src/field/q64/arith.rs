//! Base Crandall field $\F_q$ ($q = 2^{64} - 59$), quadratic extension $\F_{q^2}$, and Solinas-2 `P2` CRT.

use crate::field::goldilocks::GOLDILOCKS_P;
use crate::transcript::Transcript;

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
    if x >= Q64_P { x - Q64_P } else { x }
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
    if a >= b { a - b } else { Q64_P - (b - a) }
}

#[inline(always)]
pub const fn q_neg(a: u64) -> u64 {
    if a == 0 { 0 } else { Q64_P - a }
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
        Self {
            c0: q_canon(c0),
            c1: 0,
        }
    }

    #[inline(always)]
    pub const fn from_i64(v: i64) -> Self {
        Self {
            c0: q_from_i64(v),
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
        let c0 = q_add(
            q_reduce128(a0b0),
            q_add(q_reduce128(a1b1), q_reduce128(a1b1)),
        );
        let (s, carry) = a0b1.overflowing_add(a1b0);
        let c1 = q_reduce_u128_hi(s, carry as u64);
        Self { c0, c1 }
    }

    /// 2-multiply squaring in `F_q[u]/(u^2 - 2)`:
    /// `m0 = a0 * a1`, `m1 = (a0 + a1) * (a0 + 2*a1)`, `c0 = m1 - 3*m0`, `c1 = 2*m0`.
    #[inline(always)]
    pub const fn square(self) -> Self {
        let m0 = q_mul(self.c0, self.c1);
        let s1 = q_add(self.c0, self.c1);
        let s2 = q_add(s1, self.c1);
        let m1 = q_mul(s1, s2);
        let c1 = q_add(m0, m0);
        let c0 = q_sub(m1, q_add(m0, c1));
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
    pub const ZERO: Self = Self {
        lo0: 0,
        hi0: 0,
        lo1: 0,
        hi1: 0,
    };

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
    let mut xof = tr.fork_xof(label);
    let lim = u64::MAX - (u64::MAX % Q64_P);
    let c0 = loop {
        let r = xof.squeeze_u64();
        if r < lim {
            break r % Q64_P;
        }
    };
    let c1 = loop {
        let r = xof.squeeze_u64();
        if r < lim {
            break r % Q64_P;
        }
    };
    Q64Ext { c0, c1 }
}

pub fn challenge_q64_ext_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Q64Ext> {
    let mut xof = tr.fork_xof(label);
    let lim = u64::MAX - (u64::MAX % Q64_P);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let c0 = loop {
            let r = xof.squeeze_u64();
            if r < lim {
                break r % Q64_P;
            }
        };
        let c1 = loop {
            let r = xof.squeeze_u64();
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
    if x >= P2 { x - P2 } else { x }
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
    if a >= b { a - b } else { P2 - (b - a) }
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
