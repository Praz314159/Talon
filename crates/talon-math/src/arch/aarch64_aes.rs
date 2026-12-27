//! ARMv8 Crypto (Apple Silicon / Graviton) 4-way interleaved hardware AES-128 / AES-256 CTR generators.

use std::arch::aarch64::*;

use crate::aes128::Aes128Key;
use crate::aes256::Aes256Key;
use crate::field::q64::{Q64_P, R128_D};

/// Runtime check for ARMv8 AES crypto instructions (`vaeseq_u8` / `vaesmcq_u8`).
#[inline]
pub fn has_aarch64_aes() -> bool {
    std::arch::is_aarch64_feature_detected!("aes")
}

/// Generate `M[row_k, j]` (`128` canonical `< Q64_P` coefficients) using 4-way interleaved
/// ARMv8 hardware AES instructions (`vaeseq_u8` + `vaesmcq_u8`), bit-exact with FIPS-197 scalar.
#[target_feature(enable = "aes")]
pub unsafe fn q64_flat_gen_poly_arm64(
    key: &Aes128Key,
    row_k: usize,
    j: usize,
    out: &mut [u64; R128_D],
) {
    let base_lo = ((row_k as u64) << 40) | ((j as u64) << 6);
    unsafe {
        let mut rks = [vdupq_n_u8(0); 11];
        for r in 0..11 {
            rks[r] = vld1q_u8(key.rk[r].as_ptr());
        }
        let vq = vdupq_n_u64(Q64_P);

        // 16 iterations × 4 AES blocks = 64 AES blocks = 128 u64 coefficients.
        for g in 0..16u64 {
            let b = g * 4;
            let lo0 = base_lo | b;
            let lo1 = base_lo | (b + 1);
            let lo2 = base_lo | (b + 2);
            let lo3 = base_lo | (b + 3);

            let mut s0 = vreinterpretq_u8_u64(vsetq_lane_u64(lo0, vdupq_n_u64(0), 0));
            let mut s1 = vreinterpretq_u8_u64(vsetq_lane_u64(lo1, vdupq_n_u64(0), 0));
            let mut s2 = vreinterpretq_u8_u64(vsetq_lane_u64(lo2, vdupq_n_u64(0), 0));
            let mut s3 = vreinterpretq_u8_u64(vsetq_lane_u64(lo3, vdupq_n_u64(0), 0));

            for kr in &rks[..9] {
                s0 = vaesmcq_u8(vaeseq_u8(s0, *kr));
                s1 = vaesmcq_u8(vaeseq_u8(s1, *kr));
                s2 = vaesmcq_u8(vaeseq_u8(s2, *kr));
                s3 = vaesmcq_u8(vaeseq_u8(s3, *kr));
            }
            s0 = veorq_u8(vaeseq_u8(s0, rks[9]), rks[10]);
            s1 = veorq_u8(vaeseq_u8(s1, rks[9]), rks[10]);
            s2 = veorq_u8(vaeseq_u8(s2, rks[9]), rks[10]);
            s3 = veorq_u8(vaeseq_u8(s3, rks[9]), rks[10]);

            let u0 = vreinterpretq_u64_u8(s0);
            let u1 = vreinterpretq_u64_u8(s1);
            let u2 = vreinterpretq_u64_u8(s2);
            let u3 = vreinterpretq_u64_u8(s3);

            let dst = out.as_mut_ptr().add((b * 2) as usize);
            vst1q_u64(dst, u0);
            vst1q_u64(dst.add(2), u1);
            vst1q_u64(dst.add(4), u2);
            vst1q_u64(dst.add(6), u3);

            // Fast aggregate `< Q64_P` check across all 8 lanes (`1 - 2.5e-17` fast path!).
            let ge01 = vorrq_u64(vcgeq_u64(u0, vq), vcgeq_u64(u1, vq));
            let ge23 = vorrq_u64(vcgeq_u64(u2, vq), vcgeq_u64(u3, vq));
            let any_bad = vorrq_u64(ge01, ge23);
            if (vgetq_lane_u64(any_bad, 0) | vgetq_lane_u64(any_bad, 1)) != 0 {
                let off = (b * 2) as usize;
                for lane in 0..8usize {
                    if out[off + lane] >= Q64_P {
                        out[off + lane] =
                            key.retry_q64_lane(base_lo | (b + (lane as u64 / 2)), lane & 1);
                    }
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "aes")]
unsafe fn load_arm64_rks256(key: &Aes256Key) -> [uint8x16_t; 15] {
    unsafe {
        let mut rks = [vdupq_n_u8(0); 15];
        for r in 0..15 {
            rks[r] = vld1q_u8(key.rk[r].as_ptr());
        }
        rks
    }
}

/// 4-way interleaved ARMv8 hardware AES-256 encryption (14 rounds: 13× `vaeseq+vaesmcq`, 1× `vaeseq+veorq`).
#[inline]
#[target_feature(enable = "aes")]
unsafe fn arm64_aes256_enc4(
    rks: &[uint8x16_t; 15],
    mut s0: uint8x16_t,
    mut s1: uint8x16_t,
    mut s2: uint8x16_t,
    mut s3: uint8x16_t,
) -> (uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t) {
    for kr in &rks[..13] {
        s0 = vaesmcq_u8(vaeseq_u8(s0, *kr));
        s1 = vaesmcq_u8(vaeseq_u8(s1, *kr));
        s2 = vaesmcq_u8(vaeseq_u8(s2, *kr));
        s3 = vaesmcq_u8(vaeseq_u8(s3, *kr));
    }
    s0 = veorq_u8(vaeseq_u8(s0, rks[13]), rks[14]);
    s1 = veorq_u8(vaeseq_u8(s1, rks[13]), rks[14]);
    s2 = veorq_u8(vaeseq_u8(s2, rks[13]), rks[14]);
    s3 = veorq_u8(vaeseq_u8(s3, rks[13]), rks[14]);
    (
        vreinterpretq_u64_u8(s0),
        vreinterpretq_u64_u8(s1),
        vreinterpretq_u64_u8(s2),
        vreinterpretq_u64_u8(s3),
    )
}

/// 4-way ARMv8 hardware AES-256 encryption of 4 counter blocks `(lo[k], hi)`.
#[target_feature(enable = "aes")]
pub unsafe fn aes256_encrypt_4_arm64(key: &Aes256Key, lo: [u64; 4], hi: u64) -> [[u64; 2]; 4] {
    unsafe {
        let rks = load_arm64_rks256(key);
        let vhi = vdupq_n_u64(hi);
        let (u0, u1, u2, u3) = arm64_aes256_enc4(
            &rks,
            vreinterpretq_u8_u64(vsetq_lane_u64(lo[0], vhi, 0)),
            vreinterpretq_u8_u64(vsetq_lane_u64(lo[1], vhi, 0)),
            vreinterpretq_u8_u64(vsetq_lane_u64(lo[2], vhi, 0)),
            vreinterpretq_u8_u64(vsetq_lane_u64(lo[3], vhi, 0)),
        );
        let mut tmp = [0u64; 8];
        vst1q_u64(tmp.as_mut_ptr(), u0);
        vst1q_u64(tmp.as_mut_ptr().add(2), u1);
        vst1q_u64(tmp.as_mut_ptr().add(4), u2);
        vst1q_u64(tmp.as_mut_ptr().add(6), u3);
        [
            [tmp[0], tmp[1]],
            [tmp[2], tmp[3]],
            [tmp[4], tmp[5]],
            [tmp[6], tmp[7]],
        ]
    }
}

/// 4-way interleaved ARMv8 hardware AES-256-CTR sequential `u64` stream generator.
#[target_feature(enable = "aes")]
pub unsafe fn aes256_fill_stream_u64_arm64(
    key: &Aes256Key,
    hi: u64,
    lo_base: u64,
    dst: &mut [u64],
) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    unsafe {
        let rks = load_arm64_rks256(key);
        let vhi = vdupq_n_u64(hi);
        let ptr = dst.as_mut_ptr();
        let mut off = 0usize;
        let mut ctr = lo_base;
        while off + 8 <= len {
            let (u0, u1, u2, u3) = arm64_aes256_enc4(
                &rks,
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr, vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(1), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(2), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(3), vhi, 0)),
            );
            vst1q_u64(ptr.add(off), u0);
            vst1q_u64(ptr.add(off + 2), u1);
            vst1q_u64(ptr.add(off + 4), u2);
            vst1q_u64(ptr.add(off + 6), u3);
            ctr = ctr.wrapping_add(4);
            off += 8;
        }
        if off < len {
            let (u0, u1, u2, u3) = arm64_aes256_enc4(
                &rks,
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr, vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(1), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(2), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(3), vhi, 0)),
            );
            let mut tmp = [0u64; 8];
            vst1q_u64(tmp.as_mut_ptr(), u0);
            vst1q_u64(tmp.as_mut_ptr().add(2), u1);
            vst1q_u64(tmp.as_mut_ptr().add(4), u2);
            vst1q_u64(tmp.as_mut_ptr().add(6), u3);
            let rem = len - off;
            dst[off..len].copy_from_slice(&tmp[..rem]);
        }
    }
}

/// 4-way interleaved ARMv8 hardware AES-256 `Bin1Proj256` word-pair generator (`1` AES block/col).
#[target_feature(enable = "aes")]
pub unsafe fn aes256_fill_bin1_word_pair_arm64(
    key: &Aes256Key,
    hi: u64,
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
    unsafe {
        let rks = load_arm64_rks256(key);
        let vhi = vdupq_n_u64(hi);
        let mut ctr = ((start as u64) << 2) | (pair_idx as u64);
        let p0 = wds0.as_mut_ptr();
        let p1 = wds1.as_mut_ptr();
        let mut off = 0usize;
        while off + 4 <= len {
            let (u0, u1, u2, u3) = arm64_aes256_enc4(
                &rks,
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr, vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(4), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(8), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(12), vhi, 0)),
            );
            vst1q_u64(p0.add(off), vuzp1q_u64(u0, u1));
            vst1q_u64(p1.add(off), vuzp2q_u64(u0, u1));
            vst1q_u64(p0.add(off + 2), vuzp1q_u64(u2, u3));
            vst1q_u64(p1.add(off + 2), vuzp2q_u64(u2, u3));
            ctr = ctr.wrapping_add(16);
            off += 4;
        }
        if off < len {
            let (u0, u1, u2, u3) = arm64_aes256_enc4(
                &rks,
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr, vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(4), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(8), vhi, 0)),
                vreinterpretq_u8_u64(vsetq_lane_u64(ctr.wrapping_add(12), vhi, 0)),
            );
            let mut tmp = [0u64; 8];
            vst1q_u64(tmp.as_mut_ptr(), u0);
            vst1q_u64(tmp.as_mut_ptr().add(2), u1);
            vst1q_u64(tmp.as_mut_ptr().add(4), u2);
            vst1q_u64(tmp.as_mut_ptr().add(6), u3);
            for k in 0..(len - off) {
                *p0.add(off + k) = tmp[2 * k];
                *p1.add(off + k) = tmp[2 * k + 1];
            }
        }
    }
}
