//! FIPS-197 AES-128-CTR pseudorandom generator for unstructured flat Module-SIS matrices.
//!
//! Provides a bit-exact, cross-architecture cryptographic PRG over $R_q = \Z_q\[Y\]/(Y^{128}+1)$
//! ($q = 2^{64} - 59$) with runtime-dispatched hardware acceleration:
//! - **x86-64 VAES-512** (`_mm512_aesenc_epi128`, 4 AES blocks = 8 `u64` coefficients per ZMM),
//! - **x86-64 AES-NI** (`_mm_aesenc_si128`, 1 AES block = 2 `u64` coefficients per XMM),
//! - **ARM64 Crypto** (`vaeseq_u8`/`vaesmcq_u8`, 4-way interleaved hardware AES on Apple Silicon / Graviton),
//! - **Portable FIPS-197 scalar Rust** fallback (zero `unsafe`).
//!
//! Counter layout for matrix entry `M[row_k, j]` and 128-bit block `b in 0..64` (producing
//! coefficients `2*b` and `2*b + 1` in little-endian `u64` order):
//! - `lo = ((row_k as u64) << 40) | ((j as u64) << 6) | (b as u64)`
//! - `hi = retry as u64` (`0` on the initial encryption; `1, 2, ...` on rare `>= Q64_P` rejection).

use crate::field::q64::{Q64_P, R128_D, q_neg};

/// Standard NIST FIPS-197 AES SubBytes S-box.
pub(crate) const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

pub(crate) const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline(always)]
pub(crate) fn xtime(x: u8) -> u8 {
    (x << 1) ^ (0x1b & (0u8.wrapping_sub(x >> 7)))
}

/// Pre-expanded FIPS-197 AES-128 encryption key schedule (`rk[0]` is the 16-byte raw key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aes128Key {
    pub rk: [[u8; 16]; 11],
}

impl Aes128Key {
    /// Expand a 16-byte key into the 11 FIPS-197 AES-128 round keys.
    pub fn new(key: [u8; 16]) -> Self {
        let mut rk = [[0u8; 16]; 11];
        rk[0] = key;
        for r in 0..10 {
            let prev = rk[r];
            let mut next = [0u8; 16];
            // RotWord + SubWord + Rcon on last word (bytes 12..16)
            next[0] = prev[0] ^ SBOX[prev[13] as usize] ^ RCON[r];
            next[1] = prev[1] ^ SBOX[prev[14] as usize];
            next[2] = prev[2] ^ SBOX[prev[15] as usize];
            next[3] = prev[3] ^ SBOX[prev[12] as usize];
            for i in 4..16 {
                next[i] = prev[i] ^ next[i - 4];
            }
            rk[r + 1] = next;
        }
        Self { rk }
    }

    /// Borrow the 16-byte raw AES-128 key (`rk[0]`).
    #[inline]
    pub fn key_bytes(&self) -> &[u8; 16] {
        &self.rk[0]
    }

    /// Portable FIPS-197 scalar AES-128 single-block encryption (`16 bytes -> 16 bytes`).
    #[inline]
    pub fn encrypt_block_scalar(&self, block: [u8; 16]) -> [u8; 16] {
        let mut s = block;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..10 {
            // SubBytes
            for b in &mut s {
                *b = SBOX[*b as usize];
            }
            // ShiftRows (column-major: index = 4*col + row)
            let t1 = s[1];
            s[1] = s[5];
            s[5] = s[9];
            s[9] = s[13];
            s[13] = t1;

            let (t2, t6) = (s[2], s[6]);
            s[2] = s[10];
            s[6] = s[14];
            s[10] = t2;
            s[14] = t6;

            let t15 = s[15];
            s[15] = s[11];
            s[11] = s[7];
            s[7] = s[3];
            s[3] = t15;

            // MixColumns
            for c in 0..4 {
                let i = c * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                let t = a0 ^ a1 ^ a2 ^ a3;
                s[i] ^= t ^ xtime(a0 ^ a1);
                s[i + 1] ^= t ^ xtime(a1 ^ a2);
                s[i + 2] ^= t ^ xtime(a2 ^ a3);
                s[i + 3] ^= t ^ xtime(a3 ^ a0);
            }
            // AddRoundKey
            let kr = &self.rk[r];
            for i in 0..16 {
                s[i] ^= kr[i];
            }
        }
        // Final round (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
        for b in &mut s {
            *b = SBOX[*b as usize];
        }
        let t1 = s[1];
        s[1] = s[5];
        s[5] = s[9];
        s[9] = s[13];
        s[13] = t1;

        let (t2, t6) = (s[2], s[6]);
        s[2] = s[10];
        s[6] = s[14];
        s[10] = t2;
        s[14] = t6;

        let t15 = s[15];
        s[15] = s[11];
        s[11] = s[7];
        s[7] = s[3];
        s[3] = t15;

        let kr = &self.rk[10];
        for i in 0..16 {
            s[i] ^= kr[i];
        }
        s
    }

    /// Cold-path exact `< Q64_P` rejection retry for one 64-bit lane (`half in 0..2`) of counter `lo`.
    #[cold]
    #[inline(never)]
    pub fn retry_q64_lane(&self, lo: u64, half: usize) -> u64 {
        let mut pt = [0u8; 16];
        pt[0..8].copy_from_slice(&lo.to_le_bytes());
        let mut retry = 1u64;
        loop {
            pt[8..16].copy_from_slice(&retry.to_le_bytes());
            let ct = self.encrypt_block_scalar(pt);
            let v = if half == 0 {
                u64::from_le_bytes(ct[0..8].try_into().unwrap())
            } else {
                u64::from_le_bytes(ct[8..16].try_into().unwrap())
            };
            if v < Q64_P {
                return v;
            }
            retry = retry.wrapping_add(1);
        }
    }

    /// Portable scalar generator for canonical uniform polynomial `M[row_k, j] in R_q` (`< Q64_P`).
    pub fn gen_poly_q64_scalar(&self, row_k: usize, j: usize, out: &mut [u64; R128_D]) {
        let base_lo = ((row_k as u64) << 40) | ((j as u64) << 6);
        let mut pt = [0u8; 16];
        for b in 0..64u64 {
            let lo = base_lo | b;
            pt[0..8].copy_from_slice(&lo.to_le_bytes());
            let ct = self.encrypt_block_scalar(pt);
            let mut v0 = u64::from_le_bytes(ct[0..8].try_into().unwrap());
            let mut v1 = u64::from_le_bytes(ct[8..16].try_into().unwrap());
            if v0 >= Q64_P {
                v0 = self.retry_q64_lane(lo, 0);
            }
            if v1 >= Q64_P {
                v1 = self.retry_q64_lane(lo, 1);
            }
            out[(2 * b) as usize] = v0;
            out[(2 * b + 1) as usize] = v1;
        }
    }

    /// Generate canonical uniform polynomial `M[row_k, j] in R_q` (`< Q64_P`), dispatching to
    /// VAES-512 / AES-NI / ARMv8-AES / portable scalar (bit-identical across all backends).
    #[inline]
    pub fn gen_poly_q64(&self, row_k: usize, j: usize, out: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::arch::avx512::has_avx512_vaes() {
                unsafe {
                    crate::arch::avx512::x86::q64_flat_gen_poly_vaes512(&self.rk, row_k, j, out);
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("aes") {
                unsafe {
                    crate::arch::avx512::x86::q64_flat_gen_poly_aesni(&self.rk, row_k, j, out);
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::arch::aarch64_aes::has_aarch64_aes() {
                unsafe {
                    crate::arch::aarch64_aes::q64_flat_gen_poly_arm64(self, row_k, j, out);
                }
                return;
            }
        }
        self.gen_poly_q64_scalar(row_k, j, out);
    }

    /// Generate doubled `[-M[row_k, j] || +M[row_k, j]]` coefficient table for zero-NTT sparse Ajtai.
    #[inline]
    pub fn gen_poly_ext_q64(&self, row_k: usize, j: usize, out: &mut [u64; 2 * R128_D]) {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::arch::avx512::has_avx512_vaes() {
                unsafe {
                    crate::arch::avx512::x86::q64_flat_gen_poly_ext_vaes512(
                        &self.rk, row_k, j, out,
                    );
                }
                return;
            }
        }
        let mut raw = [0u64; R128_D];
        self.gen_poly_q64(row_k, j, &mut raw);
        for i in 0..R128_D {
            out[i] = q_neg(raw[i]);
            out[R128_D + i] = raw[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aes128_nist_fips197_vectors_and_hw_parity() {
        // NIST FIPS-197 Appendix B
        let k_b: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt_b: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let ct_b: [u8; 16] = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        assert_eq!(Aes128Key::new(k_b).encrypt_block_scalar(pt_b), ct_b);

        // NIST FIPS-197 Appendix C.1
        let k_c: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let pt_c: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let ct_c: [u8; 16] = [
            0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
            0xc5, 0x5a,
        ];
        let aes = Aes128Key::new(k_c);
        assert_eq!(aes.encrypt_block_scalar(pt_c), ct_c);

        // Hardware vs scalar bit-exactness across multiple (row_k, j) polynomials
        for &(row_k, j) in &[(0usize, 0usize), (3, 17), (7, 131_071), (11, 1_000_003)] {
            let mut ref_p = [0u64; R128_D];
            let mut hw_p = [0u64; R128_D];
            aes.gen_poly_q64_scalar(row_k, j, &mut ref_p);
            aes.gen_poly_q64(row_k, j, &mut hw_p);
            assert_eq!(hw_p, ref_p, "AES-128 gen_poly_q64 HW != scalar");
            assert!(hw_p.iter().all(|&c| c < Q64_P));

            let mut hw_ext = [0u64; 2 * R128_D];
            aes.gen_poly_ext_q64(row_k, j, &mut hw_ext);
            for i in 0..R128_D {
                assert_eq!(hw_ext[R128_D + i], ref_p[i]);
                assert_eq!(hw_ext[i], q_neg(ref_p[i]));
            }
        }
    }
}
