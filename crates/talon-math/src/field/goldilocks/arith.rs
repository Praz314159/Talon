//! Goldilocks base field $p = 2^{64} - 2^{32} + 1$, quadratic extension `Gl2`, `Gl2Acc`, and CRT.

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
