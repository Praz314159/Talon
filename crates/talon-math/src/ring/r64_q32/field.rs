//! Base field $\F_{q_{32}}$ ($q_{32} = 2^{32} - 527$), gadget decomposition, and quartic extension $\F_{q_{32}^4}$.

use crate::error::WireError;
use crate::transcript::{FastPrng, Transcript};
use crate::wire::{ByteReader, ByteWriter};

pub const Q32_P: u32 = 4_294_966_769;
pub const Q32_P64: u64 = Q32_P as u64;
/// Crandall offset $2^{32} - q_{32} = 527$.
pub const Q32_C: u64 = 527;
/// Bit-width of $q_{32}$.
pub const Q32_BITS: u32 = 32;
/// Primitive 16-th root of unity $\omega \in \F_{q_{32}}$ ($\omega^8 \equiv -1 \pmod{q_{32}}$).
pub const Q32_OMEGA16: u32 = 934_114_644;
/// Non-residue $g = 3$ defining $\F_{q_{32}^4} = \F_{q_{32}}\[u\]/(u^4 - 3)$.
pub const Q32_EXT_NR: u64 = 3;

// =============================================================================
// 1. Native u64 Base-Field Arithmetic over F_{q_{32}} (ZERO u128!)
// =============================================================================

#[inline(always)]
pub const fn q32_canon(x: u64) -> u32 {
    let mut r = x;
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    r as u32
}

#[inline(always)]
pub const fn q32_add(a: u32, b: u32) -> u32 {
    let s = (a as u64) + (b as u64);
    if s >= Q32_P64 { (s - Q32_P64) as u32 } else { s as u32 }
}

#[inline(always)]
pub const fn q32_sub(a: u32, b: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        ((a as u64) + Q32_P64 - (b as u64)) as u32
    }
}

#[inline(always)]
pub const fn q32_neg(a: u32) -> u32 {
    if a == 0 { 0 } else { Q32_P - a }
}

/// Fast Crandall reduction of any `u64` modulo $q_{32} = 2^{32} - 527$ (ZERO division, ZERO `u128`!).
#[inline(always)]
pub const fn q32_reduce64(x: u64) -> u32 {
    let lo = x & 0xFFFF_FFFF;
    let hi = x >> 32;
    // t = lo + 527 * hi < 2^32 + 527 * 2^32 = 528 * 2^32 < 2^42
    let t = lo + hi * Q32_C;
    let lo2 = t & 0xFFFF_FFFF;
    let hi2 = t >> 32; // <= 528
    // r = lo2 + 527 * hi2 < 2^32 + 527 * 528 < 2 * Q32_P
    let mut r = lo2 + hi2 * Q32_C;
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    r as u32
}

/// Fast Crandall reduction of ANY `u128` modulo $q_{32} = 2^{32} - 527$ (ZERO division!).
/// Uses $2^{32} \equiv 527$, $2^{64} \equiv 527^2 = 277729$, $2^{96} \equiv 527^3 = 146363183 \pmod{q_{32}}$:
/// total sum $< 1.47 \times 10^8 \cdot 2^{32} < 2^{60} < 2^{64}$.
#[inline(always)]
pub const fn q32_reduce128(x: u128) -> u32 {
    const C1: u64 = Q32_C; // 527
    const C2: u64 = Q32_C * Q32_C; // 277_729
    const C3: u64 = C2 * Q32_C; // 146_363_183
    let x0 = (x as u64) & 0xFFFF_FFFF;
    let x1 = ((x >> 32) as u64) & 0xFFFF_FFFF;
    let x2 = ((x >> 64) as u64) & 0xFFFF_FFFF;
    let x3 = (x >> 96) as u64;
    q32_reduce64(x0 + x1 * C1 + x2 * C2 + x3 * C3)
}

#[inline(always)]
pub const fn q32_mul(a: u32, b: u32) -> u32 {
    q32_reduce64((a as u64) * (b as u64))
}

#[inline(always)]
pub const fn q32_from_i64(v: i64) -> u32 {
    if v >= 0 {
        q32_reduce64(v as u64)
    } else {
        let r = q32_reduce64(v.unsigned_abs());
        if r == 0 { 0 } else { Q32_P - r }
    }
}

/// Zero-division Crandall reduction of any signed `i128` modulo $q_{32} = 2^{32} - 527$.
#[inline(always)]
pub const fn q32_from_i128(v: i128) -> u32 {
    if v >= 0 {
        q32_reduce128(v as u128)
    } else {
        let r = q32_reduce128(v.unsigned_abs());
        if r == 0 { 0 } else { Q32_P - r }
    }
}

#[inline(always)]
pub const fn q32_to_centered_i64(v: u32) -> i64 {
    if v <= Q32_P / 2 {
        v as i64
    } else {
        -((Q32_P - v) as i64)
    }
}

pub const fn q32_pow(mut base: u32, mut exp: u32) -> u32 {
    let mut acc = 1u32;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = q32_mul(acc, base);
        }
        base = q32_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub const fn q32_inv(a: u32) -> u32 {
    debug_assert!(a != 0);
    q32_pow(a, Q32_P - 2)
}

/// Exact signed balanced arbitrary-base decomposition of a 32-bit residue `v in [0, Q32_P)`
/// into `ell` digits in `[-(base-1)/2, base/2]` (`sum_{l=0}^{ell-1} base^l * out[l] == centered(v)`).
#[inline(always)]
pub fn gadget_decompose_q32_base(v: u32, base: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(base >= 3 && out.len() >= ell);
    let mut rem = q32_to_centered_i64(v);
    let half = base / 2;
    for l in 0..(ell - 1) {
        let mut r = rem.rem_euclid(base);
        if r > half {
            r -= base;
        }
        out[l] = r;
        rem = (rem - r) / base;
    }
    out[ell - 1] = rem;
}

/// Exact signed 2-digit decomposition of an `i64` in base `base`: `d0 + base * d1 == v` with `|d0| <= base/2`.
#[inline(always)]
pub fn gadget_decompose_i64_2(v: i64, base: i64) -> (i64, i64) {
    let half = base / 2;
    let mut d0 = v.rem_euclid(base);
    if d0 > half {
        d0 -= base;
    }
    (d0, (v - d0) / base)
}

/// Exact signed balanced base-$2^8$ decomposition of a 32-bit residue `v in [0, Q32_P)` into `4` digits
/// in `[-128, 128]` (`sum_{d=0}^3 256^d * digs[d] == centered(v)`).
#[inline(always)]
pub fn gadget_decompose_q32_b8(v: u32, out: &mut [i64; 4]) {
    let mut rem = q32_to_centered_i64(v);
    for l in 0..3 {
        let mut r = rem & 255;
        if r >= 128 {
            r -= 256;
        }
        out[l] = r;
        rem = (rem - r) >> 8;
    }
    out[3] = rem;
}

/// Exact signed balanced base-$2^4$ decomposition of a 64-bit residue `v in [0, Q64_P)` into `16` limbs
/// in `[-8, 8]` (`sum_{a=0}^{15} 16^a * out[a] == centered(v)`).
/// Pure branchless `i64` (since `Q64_P / 2 = 2^{63} - 30`, `|rem - r| <= 2^{63} - 22 <= i64::MAX`).
#[inline(always)]
pub fn gadget_decompose_q64_b4(v: u64, q64_p: u64) -> [i64; 16] {
    let mut rem: i64 = if v <= q64_p / 2 {
        v as i64
    } else {
        -((q64_p - v) as i64)
    };
    let mut out = [0i64; 16];
    for l in 0..15 {
        let r = (rem << 60) >> 60;
        out[l] = r;
        rem = (rem - r) >> 4;
    }
    out[15] = rem;
    out
}

/// Exact signed balanced base-$2^5$ decomposition of a 64-bit residue `v in [0, Q64_P)` into `13` limbs
/// in `[-16, 16]` (`sum_{a=0}^{12} 32^a * out[a] == centered(v)`).
/// Pure branchless `i64` (since `Q64_P / 2 = 2^{63} - 30`, `|rem - r| <= 2^{63} - 14 <= i64::MAX`).
#[inline(always)]
pub fn gadget_decompose_q64_b5(v: u64, q64_p: u64) -> [i64; 13] {
    let mut rem: i64 = if v <= q64_p / 2 {
        v as i64
    } else {
        -((q64_p - v) as i64)
    };
    let mut out = [0i64; 13];
    for l in 0..12 {
        // Sign-extend low 5 bits into [-16, 15] (exact match for `if r >= 16 { r -= 32; }`).
        let r = (rem << 59) >> 59;
        out[l] = r;
        rem = (rem - r) >> 5;
    }
    out[12] = rem;
    out
}

// =============================================================================
// 2. Degree-4 Extension Field F_{q_{32}^4} = F_{q_{32}}[u] / (u^4 - 3) (128-bit)
// =============================================================================

/// Element $c_0 + c_1 u + c_2 u^2 + c_3 u^3 \in \F_{q_{32}^4}$ ($u^4 = 3$, exact 16-byte wire size).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q32Ext4 {
    pub c: [u32; 4],
}

impl Q32Ext4 {
    pub const ZERO: Self = Self { c: [0; 4] };
    pub const ONE: Self = Self { c: [1, 0, 0, 0] };
    /// Exact canonical wire size: $4 \times 32 = 128$ bits = **16 bytes**.
    pub const WIRE_BYTES: usize = 16;

    #[inline(always)]
    pub const fn from_base(x: u32) -> Self {
        Self { c: [x, 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self { c: [q32_from_i64(x), 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c: [
                q32_add(self.c[0], rhs.c[0]),
                q32_add(self.c[1], rhs.c[1]),
                q32_add(self.c[2], rhs.c[2]),
                q32_add(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c: [
                q32_sub(self.c[0], rhs.c[0]),
                q32_sub(self.c[1], rhs.c[1]),
                q32_sub(self.c[2], rhs.c[2]),
                q32_sub(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c: [
                q32_neg(self.c[0]),
                q32_neg(self.c[1]),
                q32_neg(self.c[2]),
                q32_neg(self.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn scale(self, s: u32) -> Self {
        Self {
            c: [
                q32_mul(self.c[0], s),
                q32_mul(self.c[1], s),
                q32_mul(self.c[2], s),
                q32_mul(self.c[3], s),
            ],
        }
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
        self.scale(q32_from_i64(s))
    }

    /// Fast multiplication in $\F_{q_{32}}\[u\]/(u^4 - 3)$ using 4 Crandall reductions instead of 20.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a0 = self.c[0] as u64;
        let a1 = self.c[1] as u64;
        let a2 = self.c[2] as u64;
        let a3 = self.c[3] as u64;
        let b0 = rhs.c[0] as u64;
        let b1 = rhs.c[1] as u64;
        let b2 = rhs.c[2] as u64;
        let b3 = rhs.c[3] as u64;

        let d0 = (a0 * b0) as u128
            + 3u128 * ((a1 * b3) as u128 + (a2 * b2) as u128 + (a3 * b1) as u128);
        let d1 = (a0 * b1) as u128
            + (a1 * b0) as u128
            + 3u128 * ((a2 * b3) as u128 + (a3 * b2) as u128);
        let d2 = (a0 * b2) as u128
            + (a1 * b1) as u128
            + (a2 * b0) as u128
            + 3u128 * ((a3 * b3) as u128);
        let d3 = (a0 * b3) as u128
            + (a1 * b2) as u128
            + (a2 * b1) as u128
            + (a3 * b0) as u128;

        Self {
            c: [
                q32_reduce128(d0),
                q32_reduce128(d1),
                q32_reduce128(d2),
                q32_reduce128(d3),
            ],
        }
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        let mut buf = [0u8; 16];
        for i in 0..4 {
            buf[i * 4..(i + 1) * 4].copy_from_slice(&self.c[i].to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    #[inline]
    pub fn write_to(self, w: &mut ByteWriter) {
        for &limb in &self.c {
            w.write_u32(limb);
        }
    }

    #[inline]
    pub fn read_from(r: &mut ByteReader<'_>) -> Result<Self, WireError> {
        let mut c = [0u32; 4];
        for limb in &mut c {
            let v = r.read_u32()?;
            if v >= Q32_P {
                return Err(WireError::NonCanonicalFieldElement);
            }
            *limb = v;
        }
        Ok(Self { c })
    }
}

/// Fast native `i64` accumulator for inner products of small signed integers against [`Q32Ext4`].
/// Safely accumulates up to `2^{20}` terms with `|s| <= 2^{11}` with zero overflow and zero `i128`!
#[derive(Clone, Copy, Debug, Default)]
pub struct Q32Ext4Acc {
    pub c: [i64; 4],
}

impl Q32Ext4Acc {
    #[inline(always)]
    pub fn add_scaled_i64(&mut self, x: Q32Ext4, s: i64) {
        self.c[0] += (x.c[0] as i64) * s;
        self.c[1] += (x.c[1] as i64) * s;
        self.c[2] += (x.c[2] as i64) * s;
        self.c[3] += (x.c[3] as i64) * s;
    }

    #[inline(always)]
    pub fn finish(self) -> Q32Ext4 {
        Q32Ext4 {
            c: [
                q32_from_i64(self.c[0]),
                q32_from_i64(self.c[1]),
                q32_from_i64(self.c[2]),
                q32_from_i64(self.c[3]),
            ],
        }
    }
}

pub fn challenge_q32_ext4(tr: &mut Transcript, label: &[u8]) -> Q32Ext4 {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut c = [0u32; 4];
    for limb in &mut c {
        loop {
            let v = prng.next_u64() as u32;
            if v < Q32_P {
                *limb = v;
                break;
            }
        }
    }
    Q32Ext4 { c }
}

pub fn challenge_q32_ext4_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q32Ext4> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u32; 4];
        for limb in &mut c {
            loop {
                let v = prng.next_u64() as u32;
                if v < Q32_P {
                    *limb = v;
                    break;
                }
            }
        }
        out.push(Q32Ext4 { c });
    }
    out
}

pub fn build_eq_table_q32_lsb(r: &[Q32Ext4]) -> Vec<Q32Ext4> {
    let mut eq = Vec::with_capacity(1usize << r.len());
    eq.push(Q32Ext4::ONE);
    for &ri in r {
        let one_m = Q32Ext4::ONE.sub(ri);
        let cur = eq.len();
        eq.resize(cur * 2, Q32Ext4::ZERO);
        for j in 0..cur {
            let v = eq[j];
            eq[j] = v.mul(one_m);
            eq[j + cur] = v.mul(ri);
        }
    }
    eq
}

#[inline]
pub fn eval_eq_q32_lsb(r: &[Q32Ext4], s: &[Q32Ext4]) -> Q32Ext4 {
    debug_assert_eq!(r.len(), s.len());
    let mut acc = Q32Ext4::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        let t0 = Q32Ext4::ONE.sub(ri).mul(Q32Ext4::ONE.sub(si));
        let t1 = ri.mul(si);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

