//! AVX-512 SIMD kernels for FN-DSA-512 (Falcon-512) front-end decoding and unified-relation sumcheck:
//! - `compact_h2p_candidates_falcon512_avx512`: AVX-512VBMI2 (`vpcompressw`) branchless
//!   rejection-sampling compaction (`< 61445`) + exact branchless `mod 12289` centering.
//! - `unpack_fndsa512_pk_avx512`: AVX-512BW 14-bit big-endian public-key unpacking (`896 B -> 512 i16`)
//!   with canonical `< 12289` validation and centering in `[-6144, 6144]`.
//! - `peregrine_fndsa_unified_round2plus_pair_avx512`: 8-wide AVX-512 unified-relation Round-2+
//!   512-coefficient pair evaluator for compressed-encoding FN-DSA-512 aggregation.

use std::arch::x86_64::*;

use super::dispatch::{FndsaUnifiedRound2PairIn, FndsaUnifiedRound2PairOut};
use super::q64::{
    hsum_q64_x8, load8_q64ext_soa, q64_add_x8, q64_mul_small_x8, q64_sub_x8, q64ext_mul_x8,
    q64ext_sq_x8,
};
use crate::field::q64::Q64Ext;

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
/// coefficient is non-canonical (`>= 12289`); when `false` is returned, `out` may contain
/// partially unpacked values and must be discarded by the caller.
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

/// Linearly extrapolate an 8-lane SoA pair `(u0, u1)` to points `t in {2, 3}`:
/// `u2 = 2*u1 - u0`, `u3 = 3*u1 - 2*u0`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn extrap_23_soa_x8(
    u0: (__m512i, __m512i),
    u1: (__m512i, __m512i),
) -> ((__m512i, __m512i), (__m512i, __m512i)) {
    unsafe {
        let d0 = q64_sub_x8(u1.0, u0.0);
        let d1 = q64_sub_x8(u1.1, u0.1);
        let u2 = (q64_add_x8(u1.0, d0), q64_add_x8(u1.1, d1));
        let u3 = (q64_add_x8(u2.0, d0), q64_add_x8(u2.1, d1));
        (u2, u3)
    }
}

/// Accumulate `acc_{0,2,3} += sq(u_{0,2,3})` across points `t in {0, 2, 3}`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn acc_sq_023_x8(
    u0: (__m512i, __m512i),
    u2: (__m512i, __m512i),
    u3: (__m512i, __m512i),
    acc: &mut [(__m512i, __m512i); 3],
) {
    unsafe {
        for (idx, u) in [u0, u2, u3].into_iter().enumerate() {
            let (s0, s1) = q64ext_sq_x8(u.0, u.1);
            acc[idx].0 = q64_add_x8(acc[idx].0, s0);
            acc[idx].1 = q64_add_x8(acc[idx].1, s1);
        }
    }
}

/// Accumulate `rg_{0,2,3} += w * (x^2 + x)` across points `t in {0, 2, 3}` for one digit block.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn acc_weighted_quad_023_x8(
    w: (__m512i, __m512i),
    x0: (__m512i, __m512i),
    x2: (__m512i, __m512i),
    x3: (__m512i, __m512i),
    rg: &mut [(__m512i, __m512i); 3],
) {
    unsafe {
        for (idx, x) in [x0, x2, x3].into_iter().enumerate() {
            let (sq0, sq1) = q64ext_sq_x8(x.0, x.1);
            let (p0, p1) = q64ext_mul_x8(w.0, w.1, q64_add_x8(sq0, x.0), q64_add_x8(sq1, x.1));
            rg[idx].0 = q64_add_x8(rg[idx].0, p0);
            rg[idx].1 = q64_add_x8(rg[idx].1, p1);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn finalize_soa_x8(v: (__m512i, __m512i)) -> Q64Ext {
    unsafe {
        Q64Ext {
            c0: hsum_q64_x8(v.0),
            c1: hsum_q64_x8(v.1),
        }
    }
}

/// 8-wide AVX-512 unified-relation Round-2+ inner 512-coefficient pair kernel for compressed-encoding
/// FN-DSA-512 aggregation: computes `(n0, n2, n3, bud0, bud1, rg0, rg2, rg3, rl0, rl1, rb0, rb2, rb3)`
/// in ONE unit-stride 64-iteration AVX-512 pass using 2-mul `q64ext_sq_x8` and 3-mul `q64ext_mul_x8`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn peregrine_fndsa_unified_round2plus_pair_avx512(
    inp: &FndsaUnifiedRound2PairIn<'_>,
) -> FndsaUnifiedRound2PairOut {
    unsafe {
        let zero = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let v8 = _mm512_set1_epi64(8);
        let v128 = _mm512_set1_epi64(128);
        let v1092 = _mm512_set1_epi64(1_092);
        let vfq = _mm512_set1_epi64(12_289);

        let mut norm = [zero; 3]; // t in {0, 2, 3}
        let mut bud = [zero; 2]; // t in {0, 1}
        let mut rg = [zero; 3]; // t in {0, 2, 3}
        let mut rl = [zero; 2]; // t in {0, 1}
        let mut rb = [zero; 3]; // t in {0, 2, 3}

        let mut j = 0usize;
        while j < FALCON_N {
            // 1. s1 + k -> norm(s1^2) + linear ring term eq_rcoef * (s1 - 12289*k)
            let u0 = load8_q64ext_soa(inp.s1_0.as_ptr().add(j));
            let u1 = load8_q64ext_soa(inp.s1_1.as_ptr().add(j));
            let (u2, u3) = extrap_23_soa_x8(u0, u1);
            acc_sq_023_x8(u0, u2, u3, &mut norm);

            let k0 = load8_q64ext_soa(inp.k_0.as_ptr().add(j));
            let k1 = load8_q64ext_soa(inp.k_1.as_ptr().add(j));
            let ecr = load8_q64ext_soa(inp.eq_rcoef.as_ptr().add(j));
            for (idx, (u, k)) in [(u0, k0), (u1, k1)].into_iter().enumerate() {
                let lin0 = q64_sub_x8(u.0, q64_mul_small_x8(k.0, vfq));
                let lin1 = q64_sub_x8(u.1, q64_mul_small_x8(k.1, vfq));
                let (p0, p1) = q64ext_mul_x8(ecr.0, ecr.1, lin0, lin1);
                rl[idx].0 = q64_add_x8(rl[idx].0, p0);
                rl[idx].1 = q64_add_x8(rl[idx].1, p1);
            }

            // 2. Compressed digits a0, a1, a2 -> M = a0 + 8*a1 + 128*a2 + 1092, bud, rg(a0, a1, a2)
            let x0 = load8_q64ext_soa(inp.a0_0.as_ptr().add(j));
            let x1 = load8_q64ext_soa(inp.a0_1.as_ptr().add(j));
            let (x2, x3) = extrap_23_soa_x8(x0, x1);
            let d0 = load8_q64ext_soa(inp.ec2_d0.as_ptr().add(j));
            acc_weighted_quad_023_x8(d0, x0, x2, x3, &mut rg);

            let y0 = load8_q64ext_soa(inp.a1_0.as_ptr().add(j));
            let y1 = load8_q64ext_soa(inp.a1_1.as_ptr().add(j));
            let (y2, y3) = extrap_23_soa_x8(y0, y1);
            let d1 = load8_q64ext_soa(inp.ec2_d1.as_ptr().add(j));
            acc_weighted_quad_023_x8(d1, y0, y2, y3, &mut rg);

            let z0 = load8_q64ext_soa(inp.a2_0.as_ptr().add(j));
            let z1 = load8_q64ext_soa(inp.a2_1.as_ptr().add(j));
            bud[0] = (q64_add_x8(bud[0].0, z0.0), q64_add_x8(bud[0].1, z0.1));
            bud[1] = (q64_add_x8(bud[1].0, z1.0), q64_add_x8(bud[1].1, z1.1));
            let (z2, z3) = extrap_23_soa_x8(z0, z1);
            let d2 = load8_q64ext_soa(inp.ec2_d2.as_ptr().add(j));
            acc_weighted_quad_023_x8(d2, z0, z2, z3, &mut rg);

            let m0 = (
                q64_add_x8(
                    q64_add_x8(x0.0, q64_mul_small_x8(y0.0, v8)),
                    q64_add_x8(q64_mul_small_x8(z0.0, v128), v1092),
                ),
                q64_add_x8(
                    q64_add_x8(x0.1, q64_mul_small_x8(y0.1, v8)),
                    q64_mul_small_x8(z0.1, v128),
                ),
            );
            let m1 = (
                q64_add_x8(
                    q64_add_x8(x1.0, q64_mul_small_x8(y1.0, v8)),
                    q64_add_x8(q64_mul_small_x8(z1.0, v128), v1092),
                ),
                q64_add_x8(
                    q64_add_x8(x1.1, q64_mul_small_x8(y1.1, v8)),
                    q64_mul_small_x8(z1.1, v128),
                ),
            );
            let (m2, m3) = extrap_23_soa_x8(m0, m1);
            acc_sq_023_x8(m0, m2, m3, &mut norm);

            // 3. Sign bits sigma -> rg(sigma^2) + bilinear ring term wr * sigma * M
            let sg0 = load8_q64ext_soa(inp.sg_0.as_ptr().add(j));
            let sg1 = load8_q64ext_soa(inp.sg_1.as_ptr().add(j));
            let (sg2, sg3) = extrap_23_soa_x8(sg0, sg1);
            let d3 = load8_q64ext_soa(inp.ec2_d3.as_ptr().add(j));
            for (idx, sg) in [sg0, sg2, sg3].into_iter().enumerate() {
                let (sq0, sq1) = q64ext_sq_x8(sg.0, sg.1);
                let (p0, p1) = q64ext_mul_x8(d3.0, d3.1, sq0, sq1);
                rg[idx].0 = q64_add_x8(rg[idx].0, p0);
                rg[idx].1 = q64_add_x8(rg[idx].1, p1);
            }

            let w0 = load8_q64ext_soa(inp.wr_0.as_ptr().add(j));
            let w1 = load8_q64ext_soa(inp.wr_1.as_ptr().add(j));
            let (w2, w3) = extrap_23_soa_x8(w0, w1);
            for (idx, (w, sg, m)) in [(w0, sg0, m0), (w2, sg2, m2), (w3, sg3, m3)]
                .into_iter()
                .enumerate()
            {
                let (sm0, sm1) = q64ext_mul_x8(sg.0, sg.1, m.0, m.1);
                let (p0, p1) = q64ext_mul_x8(w.0, w.1, sm0, sm1);
                rb[idx].0 = q64_add_x8(rb[idx].0, p0);
                rb[idx].1 = q64_add_x8(rb[idx].1, p1);
            }

            j += 8;
        }

        FndsaUnifiedRound2PairOut {
            n0: finalize_soa_x8(norm[0]),
            n2: finalize_soa_x8(norm[1]),
            n3: finalize_soa_x8(norm[2]),
            bud0: finalize_soa_x8(bud[0]),
            bud1: finalize_soa_x8(bud[1]),
            rg0: finalize_soa_x8(rg[0]),
            rg2: finalize_soa_x8(rg[1]),
            rg3: finalize_soa_x8(rg[2]),
            rl0: finalize_soa_x8(rl[0]),
            rl1: finalize_soa_x8(rl[1]),
            rb0: finalize_soa_x8(rb[0]),
            rb2: finalize_soa_x8(rb[1]),
            rb3: finalize_soa_x8(rb[2]),
        }
    }
}
