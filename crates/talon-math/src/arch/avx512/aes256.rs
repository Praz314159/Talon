//! x86-64 VAES-512 (4-ZMM interleaved) and AES-NI (4-way XMM interleaved) AES-256-CTR kernels.
//!
//! Bit-identical to [`crate::aes256::Aes256Key`] scalar FIPS-197 encryption.

#![allow(unused_unsafe)]

use std::arch::x86_64::*;

/// Load 15 FIPS-197 AES-256 round keys broadcast across all four 128-bit lanes of ZMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_vaes512_rks256(rk: &[[u8; 16]; 15]) -> [__m512i; 15] {
    unsafe {
        let mut vrk = [_mm512_setzero_si512(); 15];
        for (dst, rk_r) in vrk.iter_mut().zip(rk.iter()) {
            *dst = _mm512_broadcast_i32x4(_mm_loadu_si128(rk_r.as_ptr() as *const __m128i));
        }
        vrk
    }
}

/// 1-ZMM (4 AES-256 blocks) VAES-512 encryption.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
unsafe fn vaes512_enc1_256(ctr: __m512i, vrk: &[__m512i; 15]) -> __m512i {
    unsafe {
        let mut s = _mm512_xor_si512(ctr, vrk[0]);
        for kr in &vrk[1..14] {
            s = _mm512_aesenc_epi128(s, *kr);
        }
        _mm512_aesenclast_epi128(s, vrk[14])
    }
}

/// 4-ZMM interleaved (16 AES-256 blocks) VAES-512 encryption, hiding VAES pipeline latency.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
unsafe fn vaes512_enc4_256(
    c0: __m512i,
    c1: __m512i,
    c2: __m512i,
    c3: __m512i,
    vrk: &[__m512i; 15],
) -> (__m512i, __m512i, __m512i, __m512i) {
    unsafe {
        let mut s0 = _mm512_xor_si512(c0, vrk[0]);
        let mut s1 = _mm512_xor_si512(c1, vrk[0]);
        let mut s2 = _mm512_xor_si512(c2, vrk[0]);
        let mut s3 = _mm512_xor_si512(c3, vrk[0]);
        for kr in &vrk[1..14] {
            s0 = _mm512_aesenc_epi128(s0, *kr);
            s1 = _mm512_aesenc_epi128(s1, *kr);
            s2 = _mm512_aesenc_epi128(s2, *kr);
            s3 = _mm512_aesenc_epi128(s3, *kr);
        }
        s0 = _mm512_aesenclast_epi128(s0, vrk[14]);
        s1 = _mm512_aesenclast_epi128(s1, vrk[14]);
        s2 = _mm512_aesenclast_epi128(s2, vrk[14]);
        s3 = _mm512_aesenclast_epi128(s3, vrk[14]);
        (s0, s1, s2, s3)
    }
}

/// Encrypt 4 AES-256 counter blocks `(lo[k], hi)` in a single VAES-512 ZMM register.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn aes256_encrypt_4_vaes512(
    rk: &[[u8; 16]; 15],
    lo: [u64; 4],
    hi: u64,
) -> [[u64; 2]; 4] {
    unsafe {
        let vrk = load_vaes512_rks256(rk);
        let ctr = _mm512_setr_epi64(
            lo[0] as i64,
            hi as i64,
            lo[1] as i64,
            hi as i64,
            lo[2] as i64,
            hi as i64,
            lo[3] as i64,
            hi as i64,
        );
        let r = vaes512_enc1_256(ctr, &vrk);
        let mut tmp = [0u64; 8];
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, r);
        [
            [tmp[0], tmp[1]],
            [tmp[2], tmp[3]],
            [tmp[4], tmp[5]],
            [tmp[6], tmp[7]],
        ]
    }
}

/// 4-ZMM interleaved VAES-512 sequential AES-256-CTR stream generator (`dst` in little-endian `u64`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn aes256_fill_stream_u64_vaes512(
    rk: &[[u8; 16]; 15],
    hi: u64,
    lo_base: u64,
    dst: &mut [u64],
) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    unsafe {
        let vrk = load_vaes512_rks256(rk);
        let step4 = _mm512_setr_epi64(4, 0, 4, 0, 4, 0, 4, 0);
        let step16 = _mm512_setr_epi64(16, 0, 16, 0, 16, 0, 16, 0);
        let mut c0 = _mm512_setr_epi64(
            lo_base as i64,
            hi as i64,
            lo_base.wrapping_add(1) as i64,
            hi as i64,
            lo_base.wrapping_add(2) as i64,
            hi as i64,
            lo_base.wrapping_add(3) as i64,
            hi as i64,
        );
        let mut c1 = _mm512_add_epi64(c0, step4);
        let mut c2 = _mm512_add_epi64(c1, step4);
        let mut c3 = _mm512_add_epi64(c2, step4);

        let ptr = dst.as_mut_ptr();
        let mut off = 0usize;
        while off + 32 <= len {
            let (r0, r1, r2, r3) = vaes512_enc4_256(c0, c1, c2, c3, &vrk);
            _mm512_storeu_si512(ptr.add(off) as *mut __m512i, r0);
            _mm512_storeu_si512(ptr.add(off + 8) as *mut __m512i, r1);
            _mm512_storeu_si512(ptr.add(off + 16) as *mut __m512i, r2);
            _mm512_storeu_si512(ptr.add(off + 24) as *mut __m512i, r3);
            c0 = _mm512_add_epi64(c0, step16);
            c1 = _mm512_add_epi64(c1, step16);
            c2 = _mm512_add_epi64(c2, step16);
            c3 = _mm512_add_epi64(c3, step16);
            off += 32;
        }
        while off + 8 <= len {
            let r0 = vaes512_enc1_256(c0, &vrk);
            _mm512_storeu_si512(ptr.add(off) as *mut __m512i, r0);
            c0 = _mm512_add_epi64(c0, step4);
            off += 8;
        }
        if off < len {
            let r0 = vaes512_enc1_256(c0, &vrk);
            let mut tmp = [0u64; 8];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, r0);
            let rem = len - off;
            dst[off..len].copy_from_slice(&tmp[..rem]);
        }
    }
}

/// 4-ZMM interleaved VAES-512 `Bin1Proj256` word-pair generator: fills `wds0[0..len]` (`wi = 2*pair_idx`)
/// and `wds1[0..len]` (`wi = 2*pair_idx + 1`) with 100% AES bit utilization (`1` AES-256 block/col).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn aes256_fill_bin1_word_pair_vaes512(
    rk: &[[u8; 16]; 15],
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
        let vrk = load_vaes512_rks256(rk);
        let base_lo = ((start as u64) << 2) | (pair_idx as u64);
        let step16_lo = _mm512_setr_epi64(16, 0, 16, 0, 16, 0, 16, 0);
        let step64_lo = _mm512_setr_epi64(64, 0, 64, 0, 64, 0, 64, 0);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);

        let mut c0 = _mm512_setr_epi64(
            base_lo as i64,
            hi as i64,
            base_lo.wrapping_add(4) as i64,
            hi as i64,
            base_lo.wrapping_add(8) as i64,
            hi as i64,
            base_lo.wrapping_add(12) as i64,
            hi as i64,
        );
        let mut c1 = _mm512_add_epi64(c0, step16_lo);
        let mut c2 = _mm512_add_epi64(c1, step16_lo);
        let mut c3 = _mm512_add_epi64(c2, step16_lo);

        let p0 = wds0.as_mut_ptr();
        let p1 = wds1.as_mut_ptr();
        let mut off = 0usize;
        while off + 16 <= len {
            let (r0, r1, r2, r3) = vaes512_enc4_256(c0, c1, c2, c3, &vrk);
            let e0 = _mm512_permutex2var_epi64(r0, idx_even, r1);
            let o0 = _mm512_permutex2var_epi64(r0, idx_odd, r1);
            let e1 = _mm512_permutex2var_epi64(r2, idx_even, r3);
            let o1 = _mm512_permutex2var_epi64(r2, idx_odd, r3);
            _mm512_storeu_si512(p0.add(off) as *mut __m512i, e0);
            _mm512_storeu_si512(p1.add(off) as *mut __m512i, o0);
            _mm512_storeu_si512(p0.add(off + 8) as *mut __m512i, e1);
            _mm512_storeu_si512(p1.add(off + 8) as *mut __m512i, o1);
            c0 = _mm512_add_epi64(c0, step64_lo);
            c1 = _mm512_add_epi64(c1, step64_lo);
            c2 = _mm512_add_epi64(c2, step64_lo);
            c3 = _mm512_add_epi64(c3, step64_lo);
            off += 16;
        }
        let mut tmp = [0u64; 8];
        while off + 4 <= len {
            let r0 = vaes512_enc1_256(c0, &vrk);
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, r0);
            for k in 0..4 {
                *p0.add(off + k) = tmp[2 * k];
                *p1.add(off + k) = tmp[2 * k + 1];
            }
            c0 = _mm512_add_epi64(c0, step16_lo);
            off += 4;
        }
        if off < len {
            let r0 = vaes512_enc1_256(c0, &vrk);
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, r0);
            for k in 0..(len - off) {
                *p0.add(off + k) = tmp[2 * k];
                *p1.add(off + k) = tmp[2 * k + 1];
            }
        }
    }
}

/// Load 15 FIPS-197 AES-256 round keys into 128-bit XMM registers for AES-NI.
#[inline]
#[target_feature(enable = "aes")]
unsafe fn load_aesni_rks256(rk: &[[u8; 16]; 15]) -> [__m128i; 15] {
    unsafe {
        let mut rks = [_mm_setzero_si128(); 15];
        for (dst, rk_r) in rks.iter_mut().zip(rk.iter()) {
            *dst = _mm_loadu_si128(rk_r.as_ptr() as *const __m128i);
        }
        rks
    }
}

/// 4-way XMM interleaved AES-NI encryption of 4 AES-256 blocks.
#[inline]
#[target_feature(enable = "aes")]
unsafe fn aesni_enc4_256(
    c0: __m128i,
    c1: __m128i,
    c2: __m128i,
    c3: __m128i,
    rks: &[__m128i; 15],
) -> (__m128i, __m128i, __m128i, __m128i) {
    unsafe {
        let mut s0 = _mm_xor_si128(c0, rks[0]);
        let mut s1 = _mm_xor_si128(c1, rks[0]);
        let mut s2 = _mm_xor_si128(c2, rks[0]);
        let mut s3 = _mm_xor_si128(c3, rks[0]);
        for kr in &rks[1..14] {
            s0 = _mm_aesenc_si128(s0, *kr);
            s1 = _mm_aesenc_si128(s1, *kr);
            s2 = _mm_aesenc_si128(s2, *kr);
            s3 = _mm_aesenc_si128(s3, *kr);
        }
        s0 = _mm_aesenclast_si128(s0, rks[14]);
        s1 = _mm_aesenclast_si128(s1, rks[14]);
        s2 = _mm_aesenclast_si128(s2, rks[14]);
        s3 = _mm_aesenclast_si128(s3, rks[14]);
        (s0, s1, s2, s3)
    }
}

/// 4-way AES-NI encryption of 4 counter blocks `(lo[k], hi)`.
#[target_feature(enable = "aes")]
pub unsafe fn aes256_encrypt_4_aesni(rk: &[[u8; 16]; 15], lo: [u64; 4], hi: u64) -> [[u64; 2]; 4] {
    unsafe {
        let rks = load_aesni_rks256(rk);
        let (s0, s1, s2, s3) = aesni_enc4_256(
            _mm_set_epi64x(hi as i64, lo[0] as i64),
            _mm_set_epi64x(hi as i64, lo[1] as i64),
            _mm_set_epi64x(hi as i64, lo[2] as i64),
            _mm_set_epi64x(hi as i64, lo[3] as i64),
            &rks,
        );
        let mut tmp = [0u64; 8];
        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, s0);
        _mm_storeu_si128(tmp.as_mut_ptr().add(2) as *mut __m128i, s1);
        _mm_storeu_si128(tmp.as_mut_ptr().add(4) as *mut __m128i, s2);
        _mm_storeu_si128(tmp.as_mut_ptr().add(6) as *mut __m128i, s3);
        [
            [tmp[0], tmp[1]],
            [tmp[2], tmp[3]],
            [tmp[4], tmp[5]],
            [tmp[6], tmp[7]],
        ]
    }
}

/// 4-way AES-NI sequential AES-256-CTR stream generator.
#[target_feature(enable = "aes")]
pub unsafe fn aes256_fill_stream_u64_aesni(
    rk: &[[u8; 16]; 15],
    hi: u64,
    lo_base: u64,
    dst: &mut [u64],
) {
    let len = dst.len();
    if len == 0 {
        return;
    }
    unsafe {
        let rks = load_aesni_rks256(rk);
        let ptr = dst.as_mut_ptr();
        let mut off = 0usize;
        let mut ctr = lo_base;
        while off + 8 <= len {
            let (s0, s1, s2, s3) = aesni_enc4_256(
                _mm_set_epi64x(hi as i64, ctr as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(1) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(2) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(3) as i64),
                &rks,
            );
            _mm_storeu_si128(ptr.add(off) as *mut __m128i, s0);
            _mm_storeu_si128(ptr.add(off + 2) as *mut __m128i, s1);
            _mm_storeu_si128(ptr.add(off + 4) as *mut __m128i, s2);
            _mm_storeu_si128(ptr.add(off + 6) as *mut __m128i, s3);
            ctr = ctr.wrapping_add(4);
            off += 8;
        }
        if off < len {
            let (s0, s1, s2, s3) = aesni_enc4_256(
                _mm_set_epi64x(hi as i64, ctr as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(1) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(2) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(3) as i64),
                &rks,
            );
            let mut tmp = [0u64; 8];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, s0);
            _mm_storeu_si128(tmp.as_mut_ptr().add(2) as *mut __m128i, s1);
            _mm_storeu_si128(tmp.as_mut_ptr().add(4) as *mut __m128i, s2);
            _mm_storeu_si128(tmp.as_mut_ptr().add(6) as *mut __m128i, s3);
            let rem = len - off;
            dst[off..len].copy_from_slice(&tmp[..rem]);
        }
    }
}

/// 4-way AES-NI `Bin1Proj256` word-pair generator (`1` AES-256 block/col).
#[target_feature(enable = "aes")]
pub unsafe fn aes256_fill_bin1_word_pair_aesni(
    rk: &[[u8; 16]; 15],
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
        let rks = load_aesni_rks256(rk);
        let mut ctr = ((start as u64) << 2) | (pair_idx as u64);
        let p0 = wds0.as_mut_ptr();
        let p1 = wds1.as_mut_ptr();
        let mut off = 0usize;
        while off + 4 <= len {
            let (s0, s1, s2, s3) = aesni_enc4_256(
                _mm_set_epi64x(hi as i64, ctr as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(4) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(8) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(12) as i64),
                &rks,
            );
            _mm_storeu_si128(p0.add(off) as *mut __m128i, _mm_unpacklo_epi64(s0, s1));
            _mm_storeu_si128(p1.add(off) as *mut __m128i, _mm_unpackhi_epi64(s0, s1));
            _mm_storeu_si128(p0.add(off + 2) as *mut __m128i, _mm_unpacklo_epi64(s2, s3));
            _mm_storeu_si128(p1.add(off + 2) as *mut __m128i, _mm_unpackhi_epi64(s2, s3));
            ctr = ctr.wrapping_add(16);
            off += 4;
        }
        if off < len {
            let (s0, s1, s2, s3) = aesni_enc4_256(
                _mm_set_epi64x(hi as i64, ctr as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(4) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(8) as i64),
                _mm_set_epi64x(hi as i64, ctr.wrapping_add(12) as i64),
                &rks,
            );
            let mut tmp = [0u64; 8];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, s0);
            _mm_storeu_si128(tmp.as_mut_ptr().add(2) as *mut __m128i, s1);
            _mm_storeu_si128(tmp.as_mut_ptr().add(4) as *mut __m128i, s2);
            _mm_storeu_si128(tmp.as_mut_ptr().add(6) as *mut __m128i, s3);
            for k in 0..(len - off) {
                *p0.add(off + k) = tmp[2 * k];
                *p1.add(off + k) = tmp[2 * k + 1];
            }
        }
    }
}
