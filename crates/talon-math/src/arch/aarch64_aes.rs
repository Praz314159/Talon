//! ARMv8 Crypto (Apple Silicon / Graviton) 4-way interleaved hardware AES-128-CTR generator.

use std::arch::aarch64::*;

use crate::aes128::Aes128Key;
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
