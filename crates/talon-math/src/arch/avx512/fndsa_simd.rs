//! AVX-512 SIMD front-end kernels for FN-DSA-512 (Falcon-512):
//! - `compact_h2p_candidates_falcon512_avx512`: AVX-512VBMI2 (`vpcompressw`) branchless
//!   rejection-sampling compaction (`< 61445`) + exact branchless `mod 12289` centering.
//! - `unpack_fndsa512_pk_avx512`: AVX-512BW 14-bit big-endian public-key unpacking (`896 B -> 512 i16`)
//!   with canonical `< 12289` validation and centering in `[-6144, 6144]`.

use std::arch::x86_64::*;

const FALCON_N: usize = 512;
const FALCON_Q_U16: u16 = 12_289;
const FALCON_HALF_Q_U16: u16 = 6_144;
const H2P_ACCEPT_BOUND_U16: u16 = 61_445; // 5 * 12289

/// Runtime check for AVX-512VBMI2 (`vpcompressw`, AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_vbmi2() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vbmi2")
}

/// Branchless AVX-512VBMI2 `HashToPoint` rejection-sampling compaction for Falcon-512.
///
/// Parses big-endian `u16` candidates from `xof_bytes`, keeps every candidate `< 61445`,
/// reduces modulo `12289`, centers to `[-6144, 6144]`, and writes up to `512` coefficients
/// into `out`. Returns the number of filled coefficients (`<= 512`; `512` means complete).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi2")]
pub unsafe fn compact_h2p_candidates_falcon512_avx512(
    xof_bytes: &[u8],
    out: &mut [i16; FALCON_N],
) -> usize {
    unsafe {
        let shuf_bswap = _mm512_set_epi8(
            14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6,
            7, 4, 5, 2, 3, 0, 1, 14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1, 14, 15, 12,
            13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1,
        );
        let v_bound = _mm512_set1_epi16(H2P_ACCEPT_BOUND_U16 as i16);
        let v_3q = _mm512_set1_epi16((3 * FALCON_Q_U16) as i16);
        let v_2q = _mm512_set1_epi16((2 * FALCON_Q_U16) as i16);
        let v_q = _mm512_set1_epi16(FALCON_Q_U16 as i16);
        let v_half = _mm512_set1_epi16(FALCON_HALF_Q_U16 as i16);

        // Padded by 32 lanes so every 64-byte unaligned store is strictly in-bounds.
        let mut scratch = [0i16; FALCON_N + 32];
        let mut filled = 0usize;
        let mut off = 0usize;
        let len = xof_bytes.len();
        let src_ptr = xof_bytes.as_ptr();
        let dst_ptr = scratch.as_mut_ptr();

        while off + 64 <= len {
            let raw = _mm512_loadu_si512(src_ptr.add(off) as *const __m512i);
            let bswap = _mm512_shuffle_epi8(raw, shuf_bswap);
            let mask = _mm512_cmplt_epu16_mask(bswap, v_bound);
            let cnt = mask.count_ones() as usize;
            if cnt > 0 {
                let comp = _mm512_maskz_compress_epi16(mask, bswap);
                // Exact branchless reduction for unsigned `comp in [0, 61444]` (< 5 * 12289):
                // 1) >= 3q -> subtract 3q (max 61444 - 36867 = 24577 < 2q; others < 3q)
                // 2) >= 2q -> subtract 2q (all now < 2q)
                // 3) >=  q -> subtract  q (all now in [0, q - 1])
                // 4) > q/2 -> subtract  q (all now centered in [-6144, 6144])
                let m3 = _mm512_cmpge_epu16_mask(comp, v_3q);
                let r = _mm512_mask_sub_epi16(comp, m3, comp, v_3q);
                let m2 = _mm512_cmpge_epu16_mask(r, v_2q);
                let r = _mm512_mask_sub_epi16(r, m2, r, v_2q);
                let m1 = _mm512_cmpge_epu16_mask(r, v_q);
                let r = _mm512_mask_sub_epi16(r, m1, r, v_q);
                let mh = _mm512_cmpgt_epu16_mask(r, v_half);
                let c = _mm512_mask_sub_epi16(r, mh, r, v_q);
                _mm512_storeu_si512(dst_ptr.add(filled) as *mut __m512i, c);
                filled += cnt;
                if filled >= FALCON_N {
                    out.copy_from_slice(&scratch[..FALCON_N]);
                    return FALCON_N;
                }
            }
            off += 64;
        }

        while off + 2 <= len && filled < FALCON_N {
            let cand = u16::from_be_bytes([*src_ptr.add(off), *src_ptr.add(off + 1)]);
            if cand < H2P_ACCEPT_BOUND_U16 {
                let r = cand % FALCON_Q_U16;
                scratch[filled] = if r > FALCON_HALF_Q_U16 {
                    (r as i16) - (FALCON_Q_U16 as i16)
                } else {
                    r as i16
                };
                filled += 1;
            }
            off += 2;
        }

        let n_copy = filled.min(FALCON_N);
        out[..n_copy].copy_from_slice(&scratch[..n_copy]);
        n_copy
    }
}

/// Branchless AVX-512BW 14-bit big-endian Falcon-512 public-key unpacker (`896 B -> 512 i16`).
///
/// Validates that EVERY unpacked 14-bit residue lies strictly in `[0, 12288]` and writes
/// centered signed coefficients in `[-6144, 6144]` to `out`. Returns `false` if any
/// coefficient is non-canonical (`>= 12289`).
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn unpack_fndsa512_pk_avx512(payload: &[u8; 896], out: &mut [i16; FALCON_N]) -> bool {
    unsafe {
        // Each 128-bit lane holds 14 bytes (2 seven-byte blocks = 8 coefficients).
        // `vpshufb` byte-reverses bytes [0..7] -> low u64 and [7..14] -> high u64 (MSB byte zeroed),
        // placing each 56-bit big-endian word in bits `0..56` of its 64-bit lane.
        let shuf_7b = _mm512_set_epi8(
            -1, 7, 8, 9, 10, 11, 12, 13, -1, 0, 1, 2, 3, 4, 5, 6, -1, 7, 8, 9, 10, 11, 12, 13, -1,
            0, 1, 2, 3, 4, 5, 6, -1, 7, 8, 9, 10, 11, 12, 13, -1, 0, 1, 2, 3, 4, 5, 6, -1, 7, 8, 9,
            10, 11, 12, 13, -1, 0, 1, 2, 3, 4, 5, 6,
        );
        let mask_c1 = _mm512_set1_epi64(0x0000_0000_3FFF_0000u64 as i64);
        let mask_c2 = _mm512_set1_epi64(0x0000_3FFF_0000_0000u64 as i64);
        let mask_c3 = _mm512_set1_epi64(0x3FFF_0000_0000_0000u64 as i64);
        let v_q = _mm512_set1_epi16(FALCON_Q_U16 as i16);
        let v_half = _mm512_set1_epi16(FALCON_HALF_Q_U16 as i16);

        let src = payload.as_ptr();
        let dst = out.as_mut_ptr();
        let mut bad: u32 = 0;
        let mut tail_buf = [0u8; 64];

        // 15 full 56-byte groups (`0..840`, highest byte read is `14*56 + 42 + 16 = 842 <= 896`),
        // plus the final 56-byte group (`840..896`) copied into a 64-byte stack pad.
        for grp in 0..16usize {
            let base_ptr = if grp < 15 {
                src.add(grp * 56)
            } else {
                tail_buf[..56].copy_from_slice(&payload[840..896]);
                tail_buf.as_ptr()
            };

            let l0 = _mm_loadu_si128(base_ptr as *const __m128i);
            let l1 = _mm_loadu_si128(base_ptr.add(14) as *const __m128i);
            let l2 = _mm_loadu_si128(base_ptr.add(28) as *const __m128i);
            let l3 = _mm_loadu_si128(base_ptr.add(42) as *const __m128i);

            let lo256 = _mm256_inserti128_si256(_mm256_castsi128_si256(l0), l1, 1);
            let hi256 = _mm256_inserti128_si256(_mm256_castsi128_si256(l2), l3, 1);
            let raw = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);

            let w = _mm512_shuffle_epi8(raw, shuf_7b);
            let c0 = _mm512_srli_epi64(w, 42);
            let c1 = _mm512_and_si512(_mm512_srli_epi64(w, 12), mask_c1);
            let c2 = _mm512_and_si512(_mm512_slli_epi64(w, 18), mask_c2);
            let c3 = _mm512_and_si512(_mm512_slli_epi64(w, 48), mask_c3);

            let packed = _mm512_or_si512(_mm512_or_si512(c0, c1), _mm512_or_si512(c2, c3));
            bad |= _mm512_cmpge_epu16_mask(packed, v_q);
            let mh = _mm512_cmpgt_epu16_mask(packed, v_half);
            let centered = _mm512_mask_sub_epi16(packed, mh, packed, v_q);
            _mm512_storeu_si512(dst.add(grp * 32) as *mut __m512i, centered);
        }

        bad == 0
    }
}
