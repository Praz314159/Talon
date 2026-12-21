//! Binary Extension Field $\F_{2^{162}} = \F_2\[X\]/(X^{162} + X^{81} + 1)$,
//! Conductor-$243$ Cyclotomic Ring $R^{(3)} = \Z\[X\]/(X^{162} + X^{81} + 1)$,
//! Admissible Weight-44 Binary Challenges $\mathcal{C}_{162}^{\mathrm{bin}}$ ($T_3 = 38$, $|\mathcal{C}| > 2^{132}$),
//! and 31-bit Crandall Radix-$243$ NTT Engine (`3`-prime binary commit + `4`-prime full $R^{(3)}_q$ arithmetic).

use crate::transcript::{FastPrng, Transcript};

/// Degree of the conductor-$243$ cyclotomic ring $R^{(3)} = \Z\[X\]/(X^{162} + X^{81} + 1)$.
pub const R162_D: usize = 162;
/// Cyclic NTT size dividing $X^{243} - 1 = (X^{81} - 1)(X^{162} + X^{81} + 1)$.
pub const NTT_243: usize = 243;
/// Exact wire size of an element of $\F_{2^{162}}$ (`ceil(162 / 8) = 21` bytes).
pub const F2_162_WIRE_BYTES: usize = 21;

// =============================================================================
// 1. Hardware-Accelerated Binary Extension Field `F_{2^162} = F_2[X]/(X^162 + X^81 + 1)`
// =============================================================================

/// Carry-less 64x64 -> 128-bit multiplication over `F_2[X]`.
#[inline(always)]
#[allow(unreachable_code)]
fn clmul64(a: u64, b: u64) -> u128 {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // Note: `pmull` is standard on Apple Silicon (M1/M2/M3/M4) and ARMv8 crypto CPUs.
        // We check runtime feature or compile-time `aes` feature safely.
        #[cfg(target_feature = "aes")]
        unsafe {
            return std::arch::aarch64::vmull_p64(a, b);
        }
        #[cfg(not(target_feature = "aes"))]
        {
            if std::arch::is_aarch64_feature_detected!("aes") {
                #[target_feature(enable = "aes")]
                unsafe fn pmull_impl(x: u64, y: u64) -> u128 {
                    std::arch::aarch64::vmull_p64(x, y)
                }
                return unsafe { pmull_impl(a, b) };
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            #[target_feature(enable = "pclmulqdq,sse4.1")]
            unsafe fn pclmul_impl(x: u64, y: u64) -> u128 {
                use std::arch::x86_64::*;
                let vx = _mm_set_epi64x(0, x as i64);
                let vy = _mm_set_epi64x(0, y as i64);
                let r = _mm_clmulepi64_si128(vx, vy, 0x00);
                let lo = _mm_cvtsi128_si64(r) as u64 as u128;
                let hi = _mm_extract_epi64(r, 1) as u64 as u128;
                lo | (hi << 64)
            }
            return unsafe { pclmul_impl(a, b) };
        }
    }
    // Portable 4-bit windowed carry-less multiply fallback
    clmul64_portable(a, b)
}

#[inline]
fn clmul64_portable(a: u64, b: u64) -> u128 {
    let mut tbl = [0u128; 16];
    let a128 = a as u128;
    tbl[1] = a128;
    tbl[2] = a128 << 1;
    tbl[3] = tbl[2] ^ tbl[1];
    tbl[4] = a128 << 2;
    for i in 5..8 {
        tbl[i] = tbl[4] ^ tbl[i - 4];
    }
    tbl[8] = a128 << 3;
    for i in 9..16 {
        tbl[i] = tbl[8] ^ tbl[i - 8];
    }
    let mut acc = 0u128;
    let mut shift = 0u32;
    let mut rem = b;
    while rem != 0 {
        let nib = (rem & 0xF) as usize;
        if nib != 0 {
            acc ^= tbl[nib] << shift;
        }
        rem >>= 4;
        shift += 4;
    }
    acc
}

/// Mask for the top limb (`bits 128..162` = 34 bits).
const TOP_MASK_34: u64 = (1u64 << 34) - 1;

/// Element of $\F_{2^{162}} = \F_2\[X\]/(X^{162} + X^{81} + 1)$ stored as 3 little-endian `u64` limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct F2_162 {
    pub w: [u64; 3],
}

impl F2_162 {
    pub const ZERO: Self = Self { w: [0, 0, 0] };
    pub const ONE: Self = Self { w: [1, 0, 0] };
    pub const WIRE_BYTES: usize = F2_162_WIRE_BYTES;

    #[inline(always)]
    pub const fn from_limbs(w0: u64, w1: u64, w2: u64) -> Self {
        Self {
            w: [w0, w1, w2 & TOP_MASK_34],
        }
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.w[0] == 0 && self.w[1] == 0 && self.w[2] == 0
    }

    #[inline(always)]
    pub const fn bit(self, idx: usize) -> u8 {
        ((self.w[idx >> 6] >> (idx & 63)) & 1) as u8
    }

    #[inline(always)]
    pub fn set_bit(&mut self, idx: usize) {
        self.w[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline(always)]
    pub fn from_bits_u8(bits: &[u8]) -> Self {
        debug_assert_eq!(bits.len(), R162_D);
        let mut w = [0u64; 3];
        for i in 0..64 {
            w[0] |= ((bits[i] & 1) as u64) << i;
        }
        for i in 0..64 {
            w[1] |= ((bits[64 + i] & 1) as u64) << i;
        }
        for i in 0..34 {
            w[2] |= ((bits[128 + i] & 1) as u64) << i;
        }
        Self { w }
    }

    #[inline(always)]
    pub fn from_i64_mod2(coeffs: &[i64]) -> Self {
        debug_assert_eq!(coeffs.len(), R162_D);
        let mut w = [0u64; 3];
        for i in 0..64 {
            w[0] |= ((coeffs[i] & 1) as u64) << i;
        }
        for i in 0..64 {
            w[1] |= ((coeffs[64 + i] & 1) as u64) << i;
        }
        for i in 0..34 {
            w[2] |= ((coeffs[128 + i] & 1) as u64) << i;
        }
        Self { w }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            w: [
                self.w[0] ^ rhs.w[0],
                self.w[1] ^ rhs.w[1],
                self.w[2] ^ rhs.w[2],
            ],
        }
    }

    /// Reduce a 324-bit polynomial `p[0..6]` (top bit <= 322) modulo `X^162 + X^81 + 1`.
    #[inline(always)]
    const fn reduce_324(p: [u64; 6]) -> Self {
        // Low 162 bits: p[0], p[1], p[2] & TOP_MASK_34
        let mut l0 = p[0];
        let mut l1 = p[1];
        let mut l2 = p[2] & TOP_MASK_34;

        // High 161 bits (shifted down by 162 = 2*64 + 34):
        // h0 = bits 162..226 = (p[2] >> 34) | (p[3] << 30)
        // h1 = bits 226..290 = (p[3] >> 34) | (p[4] << 30)
        // h2 = bits 290..323 = (p[4] >> 34) | (p[5] << 30)  (<= 33 bits!)
        let h0 = (p[2] >> 34) | (p[3] << 30);
        let h1 = (p[3] >> 34) | (p[4] << 30);
        let h2 = (p[4] >> 34) | (p[5] << 30);

        // X^162 == 1 + X^81: add `h` (at offset 0) and `h << 81` (offset 64 + 17)!
        l0 ^= h0;
        l1 ^= h1;
        l2 ^= h2;

        // Add `h << 81` into `l`:
        // bit 0..47 of h0 -> l1 bits 17..64
        // bit 47..64 of h0 (17 bits) + bit 0..17 of h1 -> l2 bits 0..34
        l1 ^= h0 << 17;
        l2 ^= ((h0 >> 47) | (h1 << 17)) & TOP_MASK_34;

        // Overflow of `h << 81` above bit 162 is `top = h >> 81` (80 bits: `t0` 64 bits, `t1` 16 bits):
        // bit 81 = word 1 bit 17!
        let t0 = (h1 >> 17) | (h2 << 47);
        let t1 = h2 >> 17; // <= 16 bits!

        // Add `top` (at offset 0) and `top << 81` (fits completely in `< 162` bits since `80 + 81 = 161`!):
        l0 ^= t0;
        l1 ^= t1;
        l1 ^= t0 << 17;
        l2 ^= (t0 >> 47) | (t1 << 17);

        Self {
            w: [l0, l1, l2 & TOP_MASK_34],
        }
    }

    /// 3-limb Karatsuba multiplication in $\F_{2^{162}}$ (ONLY 6 hardware `clmul64` instructions!).
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let a0 = self.w[0];
        let a1 = self.w[1];
        let a2 = self.w[2];
        let b0 = rhs.w[0];
        let b1 = rhs.w[1];
        let b2 = rhs.w[2];

        let p0 = clmul64(a0, b0);
        let p1 = clmul64(a1, b1);
        let p2 = clmul64(a2, b2);
        let p01 = clmul64(a0 ^ a1, b0 ^ b1) ^ p0 ^ p1;
        let p02 = clmul64(a0 ^ a2, b0 ^ b2) ^ p0 ^ p2;
        let p12 = clmul64(a1 ^ a2, b1 ^ b2) ^ p1 ^ p2;

        // Assemble 324-bit product at 64-bit limb offsets:
        // p0 at 0, p01 at 1, (p1 ^ p02) at 2, p12 at 3, p2 at 4!
        let mid2 = p1 ^ p02;
        let c0 = p0 as u64;
        let c1 = ((p0 >> 64) as u64) ^ (p01 as u64);
        let c2 = ((p01 >> 64) as u64) ^ (mid2 as u64);
        let c3 = ((mid2 >> 64) as u64) ^ (p12 as u64);
        let c4 = ((p12 >> 64) as u64) ^ (p2 as u64);
        let c5 = (p2 >> 64) as u64;

        Self::reduce_324([c0, c1, c2, c3, c4, c5])
    }

    /// Fast squaring in $\F_{2^{162}}$ (ONLY 3 hardware `clmul64` instructions!).
    #[inline]
    pub fn square(self) -> Self {
        let p0 = clmul64(self.w[0], self.w[0]);
        let p1 = clmul64(self.w[1], self.w[1]);
        let p2 = clmul64(self.w[2], self.w[2]);
        Self::reduce_324([
            p0 as u64,
            (p0 >> 64) as u64,
            p1 as u64,
            (p1 >> 64) as u64,
            p2 as u64,
            (p2 >> 64) as u64,
        ])
    }

    #[inline]
    pub fn pow_2k(mut self, k: usize) -> Self {
        for _ in 0..k {
            self = self.square();
        }
        self
    }

    /// Exact multiplicative inverse via Itoh–Tsujii addition chain for $a^{2^{162} - 2}$ (10 muls!).
    /// Since $161 = 10100001_2 = 1 + 2^5 + 2^7$:
    /// build $a^{2^n - 1}$ for $n = 1, 2, 4, 8, 16, 32, 64, 128, 160, 161$, then square once!
    pub fn inv(self) -> Self {
        debug_assert!(!self.is_zero(), "F2_162::inv(0)");
        let a1 = self; // 2^1 - 1
        let a2 = a1.pow_2k(1).mul(a1); // 2^2 - 1
        let a4 = a2.pow_2k(2).mul(a2); // 2^4 - 1
        let a8 = a4.pow_2k(4).mul(a4); // 2^8 - 1
        let a16 = a8.pow_2k(8).mul(a8); // 2^16 - 1
        let a32 = a16.pow_2k(16).mul(a16); // 2^32 - 1
        let a64 = a32.pow_2k(32).mul(a32); // 2^64 - 1
        let a128 = a64.pow_2k(64).mul(a64); // 2^128 - 1
        let a160 = a128.pow_2k(32).mul(a32); // 2^160 - 1
        let a161 = a160.pow_2k(1).mul(a1); // 2^161 - 1
        a161.square() // 2^162 - 2
    }

    #[inline]
    pub fn to_bytes_21(self) -> [u8; F2_162_WIRE_BYTES] {
        let mut out = [0u8; F2_162_WIRE_BYTES];
        out[0..8].copy_from_slice(&self.w[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.w[1].to_le_bytes());
        let top = self.w[2].to_le_bytes();
        out[16..21].copy_from_slice(&top[0..5]);
        out
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        tr.absorb_bytes(label, &self.to_bytes_21());
    }
}

pub fn challenge_f2_162(tr: &mut Transcript, label: &[u8]) -> F2_162 {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0xF2A2_0001);
    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64())
}

pub fn challenge_f2_162_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<F2_162> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0xF2A2_0002);
    (0..count)
        .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
        .collect()
}

/// LSB-first multilinear `eq` table over $\F_{2^{162}}$ (`tbl[idx] = prod_i (bit_i ? r[i] : 1 ^ r[i])`).
pub fn build_eq_table_f2_162_lsb(r: &[F2_162]) -> Vec<F2_162> {
    let mut tbl = vec![F2_162::ONE];
    for &ri in r {
        let one_minus = F2_162::ONE.add(ri);
        let prev_len = tbl.len();
        tbl.resize(prev_len * 2, F2_162::ZERO);
        for j in 0..prev_len {
            let v = tbl[j];
            tbl[j] = v.mul(one_minus);
            tbl[j + prev_len] = v.mul(ri);
        }
    }
    tbl
}

pub fn eval_eq_f2_162_lsb(r: &[F2_162], x: &[F2_162]) -> F2_162 {
    assert_eq!(r.len(), x.len());
    let mut acc = F2_162::ONE;
    for i in 0..r.len() {
        // In char 2: r*x + (1+r)*(1+x) = 1 + r + x
        let term = F2_162::ONE.add(r[i]).add(x[i]);
        acc = acc.mul(term);
    }
    acc
}

/// Direct MLE evaluation of a slice of $\F_{2^{162}}$ elements at LSB-first point `r`.
pub fn eval_mle_f2_162_lsb(vals: &[F2_162], r: &[F2_162]) -> F2_162 {
    let eq = build_eq_table_f2_162_lsb(r);
    assert_eq!(vals.len(), eq.len());
    let mut acc = F2_162::ZERO;
    for i in 0..vals.len() {
        if !vals[i].is_zero() {
            acc = acc.add(vals[i].mul(eq[i]));
        }
    }
    acc
}


impl F2_162 {
    /// Canonical 21-byte little-endian encoding (top 6 padding bits guaranteed zero).
    #[inline]
    pub fn to_wire_bytes(self) -> [u8; F2_162_WIRE_BYTES] {
        let mut out = [0u8; F2_162_WIRE_BYTES];
        out[0..8].copy_from_slice(&self.w[0].to_le_bytes());
        out[8..16].copy_from_slice(&self.w[1].to_le_bytes());
        let top = self.w[2].to_le_bytes();
        out[16..21].copy_from_slice(&top[0..5]);
        out
    }

    /// Decode from canonical 21-byte little-endian encoding, rejecting non-zero padding bits.
    #[inline]
    pub fn from_wire_bytes(bytes: &[u8; F2_162_WIRE_BYTES]) -> Result<Self, crate::error::WireError> {
        let w0 = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let mut top = [0u8; 8];
        top[0..5].copy_from_slice(&bytes[16..21]);
        let w2 = u64::from_le_bytes(top);
        if (w2 & !TOP_MASK_34) != 0 {
            return Err(crate::error::WireError::NonZeroPadding);
        }
        Ok(Self { w: [w0, w1, w2] })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f2_162_field_and_wire_roundtrip() {
        let mut prng = FastPrng::from_seed(&[0x33u8; 32], 1);
        for _ in 0..64 {
            let a = F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
            let b = F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
            let c = F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
            assert_eq!(a.mul(b), b.mul(a));
            assert_eq!(a.mul(b.add(c)), a.mul(b).add(a.mul(c)));
            let enc = a.to_wire_bytes();
            assert_eq!(F2_162::from_wire_bytes(&enc).unwrap(), a);
        }
        let mut bad = F2_162::ONE.to_wire_bytes();
        bad[20] |= 0x80;
        assert!(F2_162::from_wire_bytes(&bad).is_err());
    }
}
