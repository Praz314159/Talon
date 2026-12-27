//! FIPS-197 AES-256-CTR pseudorandom generator for cryptographic projection mask & core expansion.
//!
//! Provides a bit-exact, zero-dependency, cross-architecture cryptographic PRG keyed directly
//! with 256-bit Fiat–Shamir `SHAKE256` seeds (14 rounds, 128-bit post-quantum Grover security
//! against key recovery, public-key CTR expansion with no secret data) and runtime-dispatched
//! hardware acceleration:
//! - **x86-64 VAES-512** (`_mm512_aesenc_epi128`, 4-ZMM interleaved = 16 AES-256 blocks per iter),
//! - **x86-64 AES-NI** (`_mm_aesenc_si128`, 4-way XMM interleaved),
//! - **ARM64 Crypto** (`vaeseq_u8` / `vaesmcq_u8`, 4-way interleaved on Apple Silicon / Graviton),
//! - **Portable FIPS-197 scalar Rust** fallback (zero `unsafe`).
//!
//! Every counter block is encoded in little-endian `[lo.to_le_bytes(), hi.to_le_bytes()]`
//! and decrypted/read back as `[ct_lo, ct_hi]` (`[u64; 2]`) in little-endian word order.

use crate::aes128::{RCON, SBOX, xtime};

/// Domain separator (`"BIN1"` in ASCII) for `Bin1Proj256` 256-row binary projection masks.
pub const BIN1_AES_DOMAIN: u64 = 0x4249_4E31;

/// Domain separator (`"KN32"` in ASCII) for `Kn32x32` sparse Kane–Nelson projection masks.
pub const KN32_AES_DOMAIN: u64 = 0x4B4E_3332;

/// Pre-expanded FIPS-197 AES-256 encryption key schedule (`rk[0..2]` is the 32-byte raw key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Aes256Key {
    pub rk: [[u8; 16]; 15],
}

impl Aes256Key {
    /// Expand a 32-byte key into the 15 FIPS-197 AES-256 round keys (`Nk = 8`, `Nr = 14`).
    pub fn new(key: [u8; 32]) -> Self {
        let mut w = [[0u8; 4]; 60];
        for i in 0..8 {
            w[i].copy_from_slice(&key[i * 4..(i + 1) * 4]);
        }
        for i in 8..60 {
            let mut temp = w[i - 1];
            if i % 8 == 0 {
                // RotWord + SubWord + Rcon[i / 8 - 1]
                temp = [
                    SBOX[temp[1] as usize] ^ RCON[i / 8 - 1],
                    SBOX[temp[2] as usize],
                    SBOX[temp[3] as usize],
                    SBOX[temp[0] as usize],
                ];
            } else if i % 8 == 4 {
                // Extra SubWord for AES-256 (FIPS-197 Section 5.2)
                temp = [
                    SBOX[temp[0] as usize],
                    SBOX[temp[1] as usize],
                    SBOX[temp[2] as usize],
                    SBOX[temp[3] as usize],
                ];
            }
            let prev = w[i - 8];
            w[i] = [
                prev[0] ^ temp[0],
                prev[1] ^ temp[1],
                prev[2] ^ temp[2],
                prev[3] ^ temp[3],
            ];
        }
        let mut rk = [[0u8; 16]; 15];
        for r in 0..15 {
            for c in 0..4 {
                rk[r][c * 4..(c + 1) * 4].copy_from_slice(&w[r * 4 + c]);
            }
        }
        Self { rk }
    }

    /// Portable FIPS-197 scalar AES-256 single-block encryption (`16 bytes -> 16 bytes`).
    #[inline]
    pub fn encrypt_block_scalar(&self, block: [u8; 16]) -> [u8; 16] {
        let mut s = block;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..14 {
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

        let kr = &self.rk[14];
        for i in 0..16 {
            s[i] ^= kr[i];
        }
        s
    }

    /// Scalar encryption of one `(lo, hi)` counter block to `[ct_lo, ct_hi]`.
    #[inline]
    pub fn encrypt_ctr_scalar(&self, lo: u64, hi: u64) -> [u64; 2] {
        let mut pt = [0u8; 16];
        pt[0..8].copy_from_slice(&lo.to_le_bytes());
        pt[8..16].copy_from_slice(&hi.to_le_bytes());
        let ct = self.encrypt_block_scalar(pt);
        [
            u64::from_le_bytes(ct[0..8].try_into().unwrap()),
            u64::from_le_bytes(ct[8..16].try_into().unwrap()),
        ]
    }

    /// Portable scalar encryption of 4 counter blocks sharing `hi`.
    #[inline]
    pub fn encrypt_4_blocks_scalar(&self, lo: [u64; 4], hi: u64) -> [[u64; 2]; 4] {
        [
            self.encrypt_ctr_scalar(lo[0], hi),
            self.encrypt_ctr_scalar(lo[1], hi),
            self.encrypt_ctr_scalar(lo[2], hi),
            self.encrypt_ctr_scalar(lo[3], hi),
        ]
    }

    /// Hardware-dispatched encryption of 4 counter blocks `(lo[k], hi)` (`k = 0..4`).
    /// Bit-identical across VAES-512, AES-NI, ARMv8 Crypto, and FIPS-197 scalar.
    #[inline]
    pub fn encrypt_4_blocks(&self, lo: [u64; 4], hi: u64) -> [[u64; 2]; 4] {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::arch::avx512::has_avx512_vaes() {
                return unsafe {
                    crate::arch::avx512::x86::aes256_encrypt_4_vaes512(&self.rk, lo, hi)
                };
            }
            if std::arch::is_x86_feature_detected!("aes") {
                return unsafe {
                    crate::arch::avx512::x86::aes256_encrypt_4_aesni(&self.rk, lo, hi)
                };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::arch::aarch64_aes::has_aarch64_aes() {
                return unsafe { crate::arch::aarch64_aes::aes256_encrypt_4_arm64(self, lo, hi) };
            }
        }
        self.encrypt_4_blocks_scalar(lo, hi)
    }

    /// Portable scalar implementation of [`Self::fill_stream_u64`].
    pub fn fill_stream_u64_scalar(&self, hi: u64, lo_base: u64, dst: &mut [u64]) {
        let n_full = dst.len() / 2;
        for b in 0..n_full {
            let [w0, w1] = self.encrypt_ctr_scalar(lo_base.wrapping_add(b as u64), hi);
            dst[2 * b] = w0;
            dst[2 * b + 1] = w1;
        }
        if dst.len() & 1 != 0 {
            let [w0, _] = self.encrypt_ctr_scalar(lo_base.wrapping_add(n_full as u64), hi);
            dst[2 * n_full] = w0;
        }
    }

    /// Fill `dst` with contiguous little-endian `u64` words from AES-256-CTR starting at counter
    /// `(lo_base, hi)` and incrementing `lo` by `1` per 128-bit AES block (2 `u64` words).
    ///
    /// Bit-identical across VAES-512, AES-NI, ARMv8 Crypto, and portable scalar.
    #[inline]
    pub fn fill_stream_u64(&self, hi: u64, lo_base: u64, dst: &mut [u64]) {
        if dst.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if crate::arch::avx512::has_avx512_vaes() {
                unsafe {
                    crate::arch::avx512::x86::aes256_fill_stream_u64_vaes512(
                        &self.rk, hi, lo_base, dst,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("aes") {
                unsafe {
                    crate::arch::avx512::x86::aes256_fill_stream_u64_aesni(
                        &self.rk, hi, lo_base, dst,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::arch::aarch64_aes::has_aarch64_aes() {
                unsafe {
                    crate::arch::aarch64_aes::aes256_fill_stream_u64_arm64(self, hi, lo_base, dst);
                }
                return;
            }
        }
        self.fill_stream_u64_scalar(hi, lo_base, dst);
    }

    /// Domain-tagged high counter half for `Bin1Proj256`.
    #[inline(always)]
    pub const fn bin1_hi(nonce: u16) -> u64 {
        (BIN1_AES_DOMAIN << 16) | (nonce as u64)
    }

    /// Generate all 8 `u64` words (`512` bits = `256` 2-bit $\mathrm{Bin}_1$ codes) for column `x`
    /// in a single 4-block AES-256 burst (`lo = (x << 2) | b`, `b in 0..4`).
    #[inline]
    pub fn bin1_col_words(&self, nonce: u16, x: usize) -> [u64; 8] {
        let base = (x as u64) << 2;
        let hi = Self::bin1_hi(nonce);
        let blk = self.encrypt_4_blocks([base, base | 1, base | 2, base | 3], hi);
        [
            blk[0][0], blk[0][1], blk[1][0], blk[1][1], blk[2][0], blk[2][1], blk[3][0], blk[3][1],
        ]
    }

    /// Portable scalar implementation of [`Self::fill_bin1_word_pair`].
    pub fn fill_bin1_word_pair_scalar(
        &self,
        nonce: u16,
        pair_idx: usize,
        start: usize,
        len: usize,
        wds0: &mut [u64],
        wds1: &mut [u64],
    ) {
        debug_assert!(pair_idx < 4 && wds0.len() >= len && wds1.len() >= len);
        let hi = Self::bin1_hi(nonce);
        let p = pair_idx as u64;
        for j in 0..len {
            let lo = (((start + j) as u64) << 2) | p;
            let [w0, w1] = self.encrypt_ctr_scalar(lo, hi);
            wds0[j] = w0;
            wds1[j] = w1;
        }
    }

    /// Fill word pair `wi = 2 * pair_idx` (`wds0[0..len]`) and `wi = 2 * pair_idx + 1`
    /// (`wds1[0..len]`) for columns `start .. start + len` (`pair_idx in 0..4`) with 100% AES
    /// bit utilization (1 AES-256 block per column produces both words simultaneously).
    ///
    /// Bit-identical to [`Self::bin1_col_words`] across all ISAs.
    #[inline]
    pub fn fill_bin1_word_pair(
        &self,
        nonce: u16,
        pair_idx: usize,
        start: usize,
        len: usize,
        wds0: &mut [u64],
        wds1: &mut [u64],
    ) {
        debug_assert!(pair_idx < 4 && wds0.len() >= len && wds1.len() >= len);
        if len == 0 {
            return;
        }
        let hi = Self::bin1_hi(nonce);
        #[cfg(target_arch = "x86_64")]
        {
            if crate::arch::avx512::has_avx512_vaes() {
                unsafe {
                    crate::arch::avx512::x86::aes256_fill_bin1_word_pair_vaes512(
                        &self.rk, hi, pair_idx, start, len, wds0, wds1,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("aes") {
                unsafe {
                    crate::arch::avx512::x86::aes256_fill_bin1_word_pair_aesni(
                        &self.rk, hi, pair_idx, start, len, wds0, wds1,
                    );
                }
                return;
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            if crate::arch::aarch64_aes::has_aarch64_aes() {
                unsafe {
                    crate::arch::aarch64_aes::aes256_fill_bin1_word_pair_arm64(
                        self, hi, pair_idx, start, len, wds0, wds1,
                    );
                }
                return;
            }
        }
        self.fill_bin1_word_pair_scalar(nonce, pair_idx, start, len, wds0, wds1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aes256_nist_fips197_c3_and_sp800_38a_f55() {
        // NIST FIPS-197 Appendix C.3 (AES-256)
        let key_c3: [u8; 32] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f, 0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
            0x1c, 0x1d, 0x1e, 0x1f,
        ];
        let pt_c3: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let ct_c3: [u8; 16] = [
            0x8e, 0xa2, 0xb7, 0xca, 0x51, 0x67, 0x45, 0xbf, 0xea, 0xfc, 0x49, 0x90, 0x4b, 0x49,
            0x60, 0x89,
        ];
        let aes_c3 = Aes256Key::new(key_c3);
        assert_eq!(aes_c3.encrypt_block_scalar(pt_c3), ct_c3);

        // NIST SP 800-38A Appendix F.5.5 (AES-256-CTR keystream blocks 0..4)
        let key_f55: [u8; 32] = [
            0x60, 0x3d, 0xeb, 0x10, 0x15, 0xca, 0x71, 0xbe, 0x2b, 0x73, 0xae, 0xf0, 0x85, 0x7d,
            0x77, 0x81, 0x1f, 0x35, 0x2c, 0x07, 0x3b, 0x61, 0x08, 0xd7, 0x2d, 0x98, 0x10, 0xa3,
            0x09, 0x14, 0xdf, 0xf4,
        ];
        let ctrs_f55: [[u8; 16]; 4] = [
            [
                0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
                0xfe, 0xff,
            ],
            [
                0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
                0xff, 0x00,
            ],
            [
                0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
                0xff, 0x01,
            ],
            [
                0xf0, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa, 0xfb, 0xfc, 0xfd,
                0xff, 0x02,
            ],
        ];
        let exp_f55: [[u8; 16]; 4] = [
            [
                0x0b, 0xdf, 0x7d, 0xf1, 0x59, 0x17, 0x16, 0x33, 0x5e, 0x9a, 0x8b, 0x15, 0xc8, 0x60,
                0xc5, 0x02,
            ],
            [
                0x5a, 0x6e, 0x69, 0x9d, 0x53, 0x61, 0x19, 0x06, 0x54, 0x33, 0x86, 0x3c, 0x8f, 0x65,
                0x7b, 0x94,
            ],
            [
                0x1b, 0xc1, 0x2c, 0x9c, 0x01, 0x61, 0x0d, 0x5d, 0x0d, 0x8b, 0xd6, 0xa3, 0x37, 0x8e,
                0xca, 0x62,
            ],
            [
                0x29, 0x56, 0xe1, 0xc8, 0x69, 0x35, 0x36, 0xb1, 0xbe, 0xe9, 0x9c, 0x73, 0xa3, 0x15,
                0x76, 0xb6,
            ],
        ];
        let aes_f55 = Aes256Key::new(key_f55);
        for k in 0..4 {
            assert_eq!(
                aes_f55.encrypt_block_scalar(ctrs_f55[k]),
                exp_f55[k],
                "SP 800-38A F.5.5 block {k} mismatch"
            );
        }

        // Cross-check hardware encrypt_4_blocks against FIPS-197 Appendix C.3!
        let lo_c3 = u64::from_le_bytes(pt_c3[0..8].try_into().unwrap());
        let hi_c3 = u64::from_le_bytes(pt_c3[8..16].try_into().unwrap());
        let hw4 = aes_c3.encrypt_4_blocks([lo_c3, lo_c3 ^ 1, lo_c3 ^ 2, lo_c3 ^ 3], hi_c3);
        let sc4 = aes_c3.encrypt_4_blocks_scalar([lo_c3, lo_c3 ^ 1, lo_c3 ^ 2, lo_c3 ^ 3], hi_c3);
        assert_eq!(hw4, sc4, "encrypt_4_blocks HW != scalar");
        let mut out0 = [0u8; 16];
        out0[0..8].copy_from_slice(&hw4[0][0].to_le_bytes());
        out0[8..16].copy_from_slice(&hw4[0][1].to_le_bytes());
        assert_eq!(out0, ct_c3, "encrypt_4_blocks HW != FIPS-197 C.3");
    }

    #[test]
    fn test_aes256_hw_vs_scalar_stream_and_bin1_parity() {
        let key = Aes256Key::new([0xA5u8; 32]);

        // 1. fill_stream_u64 across odd/even/tail/multi-ZMM lengths + lo_base wraparound
        for &len in &[0usize, 1, 2, 3, 7, 8, 9, 15, 16, 31, 32, 33, 67, 255] {
            for &lo_base in &[0u64, 17, u64::MAX - 3] {
                let hi = 0x5554_5431_0007_0003u64;
                let mut hw = vec![0u64; len];
                let mut sc = vec![0u64; len];
                key.fill_stream_u64(hi, lo_base, &mut hw);
                key.fill_stream_u64_scalar(hi, lo_base, &mut sc);
                assert_eq!(
                    hw, sc,
                    "fill_stream_u64 mismatch at len={len}, lo_base={lo_base}"
                );
            }
        }

        // 2. fill_bin1_word_pair vs scalar AND vs bin1_col_words across all 4 pairs & edge lengths
        for &len in &[0usize, 1, 2, 3, 4, 5, 15, 16, 17, 19, 63, 255, 257] {
            let start = 13usize;
            let nonce = 42u16;
            let mut cols_from_pairs = vec![[0u64; 8]; len];
            for pair in 0..4 {
                let mut hw0 = vec![0u64; len];
                let mut hw1 = vec![0u64; len];
                let mut sc0 = vec![0u64; len];
                let mut sc1 = vec![0u64; len];
                key.fill_bin1_word_pair(nonce, pair, start, len, &mut hw0, &mut hw1);
                key.fill_bin1_word_pair_scalar(nonce, pair, start, len, &mut sc0, &mut sc1);
                assert_eq!(hw0, sc0, "bin1 pair {pair} wds0 mismatch at len={len}");
                assert_eq!(hw1, sc1, "bin1 pair {pair} wds1 mismatch at len={len}");
                for j in 0..len {
                    cols_from_pairs[j][2 * pair] = hw0[j];
                    cols_from_pairs[j][2 * pair + 1] = hw1[j];
                }
            }
            for j in 0..len {
                assert_eq!(
                    cols_from_pairs[j],
                    key.bin1_col_words(nonce, start + j),
                    "bin1_col_words != fill_bin1_word_pair at col {}",
                    start + j
                );
            }
        }
    }
}
