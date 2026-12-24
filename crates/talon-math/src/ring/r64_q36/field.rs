//! Base field $\F_{q_{36}}$ ($q_{36} = 2^{36} - 399$), gadget decomposition, and quartic extension $\F_{q_{36}^4}$.

use crate::error::WireError;
use crate::transcript::Transcript;
use crate::wire::{ByteReader, ByteWriter};

/// 36-bit Crandall prime $q_{36} = 2^{36} - 303 \equiv 17 \pmod{32}$.
pub const Q36_P: u64 = (1u64 << 36) - 303;
/// Crandall offset $c = 2^{36} - q_{36} = 303$.
pub const Q36_C: u64 = 303;
/// Bit-width of $q_{36}$.
pub const Q36_BITS: u32 = 36;
/// Mask for the low 36 bits.
const Q36_MASK: u64 = (1u64 << 36) - 1;
/// Primitive 16-th root of unity $\omega \in \F_{q_{36}}$ ($\omega^8 \equiv -1 \pmod{q_{36}}$).
pub const Q36_OMEGA16: u64 = 56_092_626_265;
/// Non-residue $g = 5$ defining $\F_{q_{36}^4} = \F_{q_{36}}\[u\]/(u^4 - 5)$.
pub const Q36_EXT_NR: u64 = 5;

/// Ring degree $d = 64$ for $R_{64} = \Z_{q_{36}}\[X\]/(X^{64} + 1)$.
pub const R64_D: usize = 64;
/// $\log_2(64) = 6$.
pub const R64_LOG_D: usize = 6;
/// Number of degree-8 irreducible slots in $R_{64}$.
pub const R64_SLOTS: usize = 8;
/// Degree of each irreducible slot factor $X^8 - \omega_j$.
pub const R64_SLOT_DEG: usize = 8;

/// Integer ceiling of the operator norm bound enforced on [`super::Challenge64`].
pub const CHALLENGE64_OP_BOUND: u128 = 15;
/// Exact spectral operator norm bound $\|c\|_{\mathrm{op}} \le 14.5$ enforced on ball-sampled [`super::Challenge64`]
/// ($\mathcal{B}_{72} \subset \{-2,-1,0,1,2\}^{64}$, $|\mathcal{B}_{72}| = 2^{131.60}$, $p_{\mathrm{acc}} \approx 12\%$,
/// exact uniform min-entropy $\ge 128.5$ bits!).
pub const CHALLENGE64_OP_BOUND_F64: f64 = 14.5;

// =============================================================================
// 1. Base Field Arithmetic over F_{q_{36}}
// =============================================================================

#[inline(always)]
pub const fn q36_canon(x: u64) -> u64 {
    if x >= Q36_P { x - Q36_P } else { x }
}

#[inline(always)]
pub const fn q36_add(a: u64, b: u64) -> u64 {
    q36_canon(a + b)
}

#[inline(always)]
pub const fn q36_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + Q36_P - b }
}

#[inline(always)]
pub const fn q36_neg(a: u64) -> u64 {
    if a == 0 { 0 } else { Q36_P - a }
}

/// Exact Crandall reduction of any `u128` modulo $q_{36} = 2^{36} - 303$.
#[inline(always)]
pub const fn q36_reduce128(x: u128) -> u64 {
    let lo0 = x & (Q36_MASK as u128);
    let mid = (x >> 36) & (Q36_MASK as u128);
    let hi = x >> 72; // < 2^56
    // t < 2^36 + 303 * 2^36 + 303^2 * 2^56 < 2^73
    let t = lo0 + mid * (Q36_C as u128) + hi * ((Q36_C * Q36_C) as u128);
    let lo1 = (t as u64) & Q36_MASK;
    let hi1 = (t >> 36) as u64; // < 2^37
    let t2 = (lo1 as u128) + (hi1 as u128) * (Q36_C as u128); // < 2^46
    let lo2 = (t2 as u64) & Q36_MASK;
    let hi2 = (t2 >> 36) as u64; // < 2^10
    let mut r = lo2 + hi2 * Q36_C;
    if r >= Q36_P {
        r -= Q36_P;
    }
    if r >= Q36_P {
        r -= Q36_P;
    }
    r
}

#[inline(always)]
pub const fn q36_mul(a: u64, b: u64) -> u64 {
    q36_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
pub const fn q36_mul5(a: u64) -> u64 {
    // 5 * a < 5 * 2^36, reduce via Crandall fold
    let t = a * 5;
    let lo = t & Q36_MASK;
    let hi = t >> 36;
    let mut r = lo + hi * Q36_C;
    if r >= Q36_P {
        r -= Q36_P;
    }
    r
}

/// Fast Crandall reduction of a signed `i64` with `|v| < 2^{50}` modulo $q_{36} = 2^{36} - 303$.
#[inline(always)]
pub const fn q36_from_small_i64(v: i64) -> u64 {
    if v >= 0 {
        let u = v as u64;
        let lo = u & Q36_MASK;
        let hi = u >> 36;
        let t = lo + hi * Q36_C;
        let lo2 = t & Q36_MASK;
        let hi2 = t >> 36;
        let mut r = lo2 + hi2 * Q36_C;
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r >= Q36_P {
            r -= Q36_P;
        }
        r
    } else {
        let u = v.unsigned_abs();
        let lo = u & Q36_MASK;
        let hi = u >> 36;
        let t = lo + hi * Q36_C;
        let lo2 = t & Q36_MASK;
        let hi2 = t >> 36;
        let mut r = lo2 + hi2 * Q36_C;
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_from_i64(v: i64) -> u64 {
    if v >= 0 {
        let u = v as u64;
        if u < Q36_P { u } else { u % Q36_P }
    } else {
        let u = v.unsigned_abs();
        let r = if u < Q36_P { u } else { u % Q36_P };
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_from_i128(v: i128) -> u64 {
    if v >= 0 {
        q36_reduce128(v as u128)
    } else {
        let r = q36_reduce128(v.unsigned_abs());
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_to_centered_i64(v: u64) -> i64 {
    if v <= Q36_P / 2 {
        v as i64
    } else {
        -((Q36_P - v) as i64)
    }
}

pub const fn q36_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = q36_mul(acc, base);
        }
        base = q36_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub const fn q36_inv(a: u64) -> u64 {
    debug_assert!(a != 0);
    q36_pow(a, Q36_P - 2)
}

/// Signed balanced base-$2^9$ decomposition of `v in [0, Q36_P)` into `ell` digits
/// (`ell = 4` covers all 36-bit centered values with digits in `[-256, 256]`).
#[inline(always)]
pub fn gadget_decompose_q36_b9(v: u64, out: &mut [i64; 4]) {
    let mut rem = q36_to_centered_i64(v);
    for l in 0..3 {
        // Signed balanced remainder mod 512 in [-256, 255]
        let mut r = rem & 511;
        if r >= 256 {
            r -= 512;
        }
        out[l] = r;
        rem = (rem - r) >> 9;
    }
    out[3] = rem;
}

/// Signed balanced base-$2^9$ decomposition of a small integer `v` into `ell` digits (`ell in 1..=4`).
#[inline(always)]
pub fn decompose_i64_b9(v: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(ell >= 1 && out.len() >= ell);
    let mut rem = v;
    for l in 0..(ell - 1) {
        let mut r = rem & 511;
        if r >= 256 {
            r -= 512;
        }
        out[l] = r;
        rem = (rem - r) >> 9;
    }
    out[ell - 1] = rem;
}

// =============================================================================
// 2. Degree-4 Extension Field F_{q_{36}^4} = F_{q_{36}}[u] / (u^4 - 5) (144-bit)
// =============================================================================

/// Element $c_0 + c_1 u + c_2 u^2 + c_3 u^3 \in \F_{q_{36}^4}$ ($u^4 = 5$).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q36Ext4 {
    pub c: [u64; 4],
}

impl Q36Ext4 {
    pub const ZERO: Self = Self { c: [0; 4] };
    pub const ONE: Self = Self { c: [1, 0, 0, 0] };
    /// Exact canonical wire size: $4 \times 36 = 144$ bits = **18 bytes**.
    pub const WIRE_BYTES: usize = 18;

    #[inline(always)]
    pub const fn from_base(x: u64) -> Self {
        Self { c: [x, 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self {
            c: [q36_from_i64(x), 0, 0, 0],
        }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c: [
                q36_add(self.c[0], rhs.c[0]),
                q36_add(self.c[1], rhs.c[1]),
                q36_add(self.c[2], rhs.c[2]),
                q36_add(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c: [
                q36_sub(self.c[0], rhs.c[0]),
                q36_sub(self.c[1], rhs.c[1]),
                q36_sub(self.c[2], rhs.c[2]),
                q36_sub(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c: [
                q36_neg(self.c[0]),
                q36_neg(self.c[1]),
                q36_neg(self.c[2]),
                q36_neg(self.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn scale(self, s: u64) -> Self {
        Self {
            c: [
                q36_mul(self.c[0], s),
                q36_mul(self.c[1], s),
                q36_mul(self.c[2], s),
                q36_mul(self.c[3], s),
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
        self.scale(q36_from_i64(s))
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a = self.c;
        let b = rhs.c;
        // Products accumulated in u128 before a single Crandall reduction per lane!
        let p00 = (a[0] as u128) * (b[0] as u128);
        let p01 = (a[0] as u128) * (b[1] as u128);
        let p02 = (a[0] as u128) * (b[2] as u128);
        let p03 = (a[0] as u128) * (b[3] as u128);

        let p10 = (a[1] as u128) * (b[0] as u128);
        let p11 = (a[1] as u128) * (b[1] as u128);
        let p12 = (a[1] as u128) * (b[2] as u128);
        let p13 = (a[1] as u128) * (b[3] as u128);

        let p20 = (a[2] as u128) * (b[0] as u128);
        let p21 = (a[2] as u128) * (b[1] as u128);
        let p22 = (a[2] as u128) * (b[2] as u128);
        let p23 = (a[2] as u128) * (b[3] as u128);

        let p30 = (a[3] as u128) * (b[0] as u128);
        let p31 = (a[3] as u128) * (b[1] as u128);
        let p32 = (a[3] as u128) * (b[2] as u128);
        let p33 = (a[3] as u128) * (b[3] as u128);

        // u^4 = 5, max sum < 16 * 2^72 = 2^76, fits in q36_reduce128!
        let d0 = p00 + 5 * (p13 + p22 + p31);
        let d1 = p01 + p10 + 5 * (p23 + p32);
        let d2 = p02 + p11 + p20 + 5 * p33;
        let d3 = p03 + p12 + p21 + p30;
        Self {
            c: [
                q36_reduce128(d0),
                q36_reduce128(d1),
                q36_reduce128(d2),
                q36_reduce128(d3),
            ],
        }
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        let mut buf = [0u8; 32];
        for i in 0..4 {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&self.c[i].to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    /// Canonical 18-byte packing of four 36-bit limbs.
    pub fn write_to(self, w: &mut ByteWriter) {
        let b0 = self.c[0] | (self.c[1] << 36);
        let b1 = (self.c[1] >> 28) | (self.c[2] << 8) | (self.c[3] << 44);
        let b2 = (self.c[3] >> 20) as u16;
        w.write_u64(b0);
        w.write_u64(b1);
        w.write_bytes(&b2.to_le_bytes());
    }

    /// Strict canonical 18-byte reader verifying every limb `< Q36_P`.
    pub fn read_from(r: &mut ByteReader<'_>) -> Result<Self, WireError> {
        let b0 = r.read_u64()?;
        let b1 = r.read_u64()?;
        let tail = r.read_bytes(2)?;
        let b2 = u16::from_le_bytes([tail[0], tail[1]]) as u64;
        let c0 = b0 & Q36_MASK;
        let c1 = ((b0 >> 36) | (b1 << 28)) & Q36_MASK;
        let c2 = (b1 >> 8) & Q36_MASK;
        let c3 = ((b1 >> 44) | (b2 << 20)) & Q36_MASK;
        if (b2 >> 16) != 0 {
            return Err(WireError::NonZeroPadding);
        }
        if c0 >= Q36_P || c1 >= Q36_P || c2 >= Q36_P || c3 >= Q36_P {
            return Err(WireError::NonCanonicalFieldElement);
        }
        Ok(Self {
            c: [c0, c1, c2, c3],
        })
    }
}

/// Wide unreduced `i128` accumulator for inner products of small signed integers against [`Q36Ext4`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Q36Ext4Acc {
    pub c: [i128; 4],
}

impl Q36Ext4Acc {
    #[inline(always)]
    pub fn add_scaled_i64(&mut self, x: Q36Ext4, s: i64) {
        let s128 = s as i128;
        self.c[0] += (x.c[0] as i128) * s128;
        self.c[1] += (x.c[1] as i128) * s128;
        self.c[2] += (x.c[2] as i128) * s128;
        self.c[3] += (x.c[3] as i128) * s128;
    }

    #[inline(always)]
    pub fn add_ext(&mut self, x: Q36Ext4) {
        self.c[0] += x.c[0] as i128;
        self.c[1] += x.c[1] as i128;
        self.c[2] += x.c[2] as i128;
        self.c[3] += x.c[3] as i128;
    }

    #[inline(always)]
    pub fn sub_ext(&mut self, x: Q36Ext4) {
        self.c[0] -= x.c[0] as i128;
        self.c[1] -= x.c[1] as i128;
        self.c[2] -= x.c[2] as i128;
        self.c[3] -= x.c[3] as i128;
    }

    #[inline(always)]
    pub fn finish(self) -> Q36Ext4 {
        Q36Ext4 {
            c: [
                q36_from_i128(self.c[0]),
                q36_from_i128(self.c[1]),
                q36_from_i128(self.c[2]),
                q36_from_i128(self.c[3]),
            ],
        }
    }
}

/// Sample a uniform challenge in $\F_{q_{36}^4}$ from the Fiat–Shamir transcript.
pub fn challenge_q36_ext4(tr: &mut Transcript, label: &[u8]) -> Q36Ext4 {
    let mut xof = tr.fork_xof(label);
    let mut c = [0u64; 4];
    for limb in &mut c {
        loop {
            let v = xof.squeeze_u64() & Q36_MASK;
            if v < Q36_P {
                *limb = v;
                break;
            }
        }
    }
    Q36Ext4 { c }
}

/// Sample a vector of `len` uniform challenges in $\F_{q_{36}^4}$.
pub fn challenge_q36_ext4_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q36Ext4> {
    let mut xof = tr.fork_xof(label);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u64; 4];
        for limb in &mut c {
            loop {
                let v = xof.squeeze_u64() & Q36_MASK;
                if v < Q36_P {
                    *limb = v;
                    break;
                }
            }
        }
        out.push(Q36Ext4 { c });
    }
    out
}

/// Build multilinear Lagrange basis table `eq(r)` (LSB variable order: bit `i` = `r[i]`).
pub fn build_eq_table_q36_lsb(r: &[Q36Ext4]) -> Vec<Q36Ext4> {
    let mut eq = Vec::with_capacity(1usize << r.len());
    eq.push(Q36Ext4::ONE);
    for &ri in r {
        let one_m = Q36Ext4::ONE.sub(ri);
        let cur = eq.len();
        eq.resize(cur * 2, Q36Ext4::ZERO);
        for j in 0..cur {
            let v = eq[j];
            eq[j] = v.mul(one_m);
            eq[j + cur] = v.mul(ri);
        }
    }
    eq
}

/// Evaluate $\eq(\bm r, \bm s) = \prod_i ((1 - r_i)(1 - s_i) + r_i s_i)$ in $O(\ell)$ operations.
#[inline]
pub fn eval_eq_q36_lsb(r: &[Q36Ext4], s: &[Q36Ext4]) -> Q36Ext4 {
    debug_assert_eq!(r.len(), s.len());
    let mut acc = Q36Ext4::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        let t0 = Q36Ext4::ONE.sub(ri).mul(Q36Ext4::ONE.sub(si));
        let t1 = ri.mul(si);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

#[cfg(test)]
mod low1_tests {
    use super::*;

    #[test]
    fn test_q36_reduce128_full_range() {
        for &x in &[
            0u128,
            1,
            Q36_P as u128 - 1,
            Q36_P as u128,
            1u128 << 72,
            1u128 << 100,
            1u128 << 127,
            u128::MAX - 1,
            u128::MAX,
        ] {
            assert_eq!(q36_reduce128(x), (x % (Q36_P as u128)) as u64);
        }
    }
}
