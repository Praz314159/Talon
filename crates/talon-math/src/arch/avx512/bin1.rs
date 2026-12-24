//! AVX-512F / AVX-512DQ / AVX-512IFMA kernels for:
//! 1. L1-resident `Bin1Proj256` verifier transpose-eval (`avx512_bin1_eval_block_dots_l1` & nibble)
//!    using 8-wide AVX-512 `mix64` hashing and 32 KiB 4-LUT half-passes.
//! 2. 8-lane Mersenne-$q_{32}$ (`2^31 - 1`) `Q32Ext8` batch accumulation (`avx512_acc_q32_ext8_poly`).
//! 3. 512-element Falcon `i16` dot product over `Q64Ext` via AVX-512IFMA (`Avx512FalconDotPlan`).
//! 4. 8-way parallel AVX-512 FIPS-202 SHAKE256 (`shake256_x8_32`, using `vpternlogq` + `vprolvq`).

#![allow(unused_unsafe)]

use std::arch::x86_64::*;

use crate::field::q64::{Q64Ext, q_reduce128};
use crate::ring::r64_q32::{Q32_C, Q32_OMEGA16, Q32_P64, Q32Ext8, q32_from_i64, q32_mul};

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn avx512_mix64_8x(mut z: __m512i) -> __m512i {
    unsafe {
        let c1 = _mm512_set1_epi64(0xBF58_476D_1CE4_E5B9u64 as i64);
        let c2 = _mm512_set1_epi64(0x94D0_49BB_1331_11EBu64 as i64);
        z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 30)), c1);
        z = _mm512_mullo_epi64(_mm512_xor_si512(z, _mm512_srli_epi64(z, 27)), c2);
        _mm512_xor_si512(z, _mm512_srli_epi64(z, 31))
    }
}

#[inline(always)]
fn scalar_mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
unsafe fn fill_wds_avx512(k0: u64, w_off: u64, start: usize, len: usize, wds: &mut [u64]) {
    unsafe {
        let v_gold = _mm512_set1_epi64(0x9E37_79B9_7F4A_7C15u64 as i64);
        let v_k0 = _mm512_set1_epi64(k0 as i64);
        let v_woff = _mm512_set1_epi64(w_off as i64);
        let v_step8 = _mm512_set1_epi64(8);
        let mut vx = _mm512_set_epi64(
            (start + 7) as i64,
            (start + 6) as i64,
            (start + 5) as i64,
            (start + 4) as i64,
            (start + 3) as i64,
            (start + 2) as i64,
            (start + 1) as i64,
            start as i64,
        );
        let mut j = 0usize;
        while j + 8 <= len {
            let cur = _mm512_add_epi64(
                _mm512_xor_si512(_mm512_mullo_epi64(vx, v_gold), v_k0),
                v_woff,
            );
            let wd = avx512_mix64_8x(cur);
            _mm512_storeu_si512(wds.as_mut_ptr().add(j) as *mut __m512i, wd);
            vx = _mm512_add_epi64(vx, v_step8);
            j += 8;
        }
        while j < len {
            let x = (start + j) as u64;
            let cur = (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0).wrapping_add(w_off);
            wds[j] = scalar_mix64(cur);
            j += 1;
        }
    }
}

/// Public 8-wide AVX-512 `Bin1Proj256` word generator for precomputing shared `p1` hash words once.
#[target_feature(enable = "avx512f,avx512dq")]
pub unsafe fn avx512_bin1_fill_wds(k0: u64, w_off: u64, start: usize, len: usize, wds: &mut [u64]) {
    unsafe {
        fill_wds_avx512(k0, w_off, start, len, wds);
    }
}

/// AVX-512 + 32 KiB L1-fit 4-LUT half-pass block evaluation from precomputed `wds[8][len]` (`len <= 1024`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn avx512_bin1_eval_block_dots_l1_from_wds(
    wds: &[&[u64]; 8],
    luts: &[[[i64; 4]; 256]],
    acc: &mut [[i64; 4]],
) {
    let len = wds[0].len();
    debug_assert!(len <= 1024 && acc.len() >= len);
    unsafe {
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        for wi in 0..8 {
            let wd_sl = wds[wi];
            let l0 = luts[wi * 8].as_ptr();
            let l1 = luts[wi * 8 + 1].as_ptr();
            let l2 = luts[wi * 8 + 2].as_ptr();
            let l3 = luts[wi * 8 + 3].as_ptr();
            for j in 0..len {
                let wd = *wd_sl.get_unchecked(j);
                let v0 = _mm256_loadu_si256(l0.add((wd & 0xFF) as usize) as *const __m256i);
                let v1 = _mm256_loadu_si256(l1.add(((wd >> 8) & 0xFF) as usize) as *const __m256i);
                let v2 = _mm256_loadu_si256(l2.add(((wd >> 16) & 0xFF) as usize) as *const __m256i);
                let v3 = _mm256_loadu_si256(l3.add(((wd >> 24) & 0xFF) as usize) as *const __m256i);
                let sum = _mm256_add_epi64(_mm256_add_epi64(v0, v1), _mm256_add_epi64(v2, v3));
                let dst = acc.as_mut_ptr().add(j) as *mut __m256i;
                let cur = _mm256_loadu_si256(dst);
                _mm256_storeu_si256(dst, _mm256_add_epi64(cur, sum));
            }

            let l4 = luts[wi * 8 + 4].as_ptr();
            let l5 = luts[wi * 8 + 5].as_ptr();
            let l6 = luts[wi * 8 + 6].as_ptr();
            let l7 = luts[wi * 8 + 7].as_ptr();
            for j in 0..len {
                let wd = *wd_sl.get_unchecked(j);
                let v4 = _mm256_loadu_si256(l4.add(((wd >> 32) & 0xFF) as usize) as *const __m256i);
                let v5 = _mm256_loadu_si256(l5.add(((wd >> 40) & 0xFF) as usize) as *const __m256i);
                let v6 = _mm256_loadu_si256(l6.add(((wd >> 48) & 0xFF) as usize) as *const __m256i);
                let v7 = _mm256_loadu_si256(l7.add((wd >> 56) as usize) as *const __m256i);
                let sum = _mm256_add_epi64(_mm256_add_epi64(v4, v5), _mm256_add_epi64(v6, v7));
                let dst = acc.as_mut_ptr().add(j) as *mut __m256i;
                let cur = _mm256_loadu_si256(dst);
                _mm256_storeu_si256(dst, _mm256_add_epi64(cur, sum));
            }
        }
    }
}

/// AVX-512 + 32 KiB L1-fit 4-LUT half-pass block evaluation of `(J^T eta)[start..start+len]` (`len <= 1024`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn avx512_bin1_eval_block_dots_l1(
    k0: u64,
    k1: u64,
    start: usize,
    len: usize,
    luts: &[[[i64; 4]; 256]],
    acc: &mut [[i64; 4]],
) {
    debug_assert!(len <= 1024 && acc.len() >= len);
    unsafe {
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let step = k1 | 1;
        let mut wds = [0u64; 1024];
        for wi in 0..8 {
            let w_off = (wi as u64).wrapping_mul(step);
            fill_wds_avx512(k0, w_off, start, len, &mut wds[..len]);

            // Half-pass A: 4 byte-LUTs (32 KiB, 100% L1D resident!)
            let l0 = luts[wi * 8].as_ptr();
            let l1 = luts[wi * 8 + 1].as_ptr();
            let l2 = luts[wi * 8 + 2].as_ptr();
            let l3 = luts[wi * 8 + 3].as_ptr();
            for j in 0..len {
                let wd = *wds.get_unchecked(j);
                let v0 = _mm256_loadu_si256(l0.add((wd & 0xFF) as usize) as *const __m256i);
                let v1 = _mm256_loadu_si256(l1.add(((wd >> 8) & 0xFF) as usize) as *const __m256i);
                let v2 = _mm256_loadu_si256(l2.add(((wd >> 16) & 0xFF) as usize) as *const __m256i);
                let v3 = _mm256_loadu_si256(l3.add(((wd >> 24) & 0xFF) as usize) as *const __m256i);
                let sum = _mm256_add_epi64(_mm256_add_epi64(v0, v1), _mm256_add_epi64(v2, v3));
                let dst = acc.as_mut_ptr().add(j) as *mut __m256i;
                let cur = _mm256_loadu_si256(dst);
                _mm256_storeu_si256(dst, _mm256_add_epi64(cur, sum));
            }

            // Half-pass B: next 4 byte-LUTs (32 KiB, 100% L1D resident!)
            let l4 = luts[wi * 8 + 4].as_ptr();
            let l5 = luts[wi * 8 + 5].as_ptr();
            let l6 = luts[wi * 8 + 6].as_ptr();
            let l7 = luts[wi * 8 + 7].as_ptr();
            for j in 0..len {
                let wd = *wds.get_unchecked(j);
                let v4 = _mm256_loadu_si256(l4.add(((wd >> 32) & 0xFF) as usize) as *const __m256i);
                let v5 = _mm256_loadu_si256(l5.add(((wd >> 40) & 0xFF) as usize) as *const __m256i);
                let v6 = _mm256_loadu_si256(l6.add(((wd >> 48) & 0xFF) as usize) as *const __m256i);
                let v7 = _mm256_loadu_si256(l7.add((wd >> 56) as usize) as *const __m256i);
                let sum = _mm256_add_epi64(_mm256_add_epi64(v4, v5), _mm256_add_epi64(v6, v7));
                let dst = acc.as_mut_ptr().add(j) as *mut __m256i;
                let cur = _mm256_loadu_si256(dst);
                _mm256_storeu_si256(dst, _mm256_add_epi64(cur, sum));
            }
        }
    }
}

/// AVX-512 nibble-LUT block evaluation (`8 KiB` working set per word, 8-wide `mix64` + 256-bit adds).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn avx512_bin1_eval_block_dots_nibble_l1(
    k0: u64,
    k1: u64,
    start: usize,
    len: usize,
    luts: &[[[i64; 4]; 16]],
    acc: &mut [[i64; 4]],
) {
    debug_assert!(len <= 1024 && acc.len() >= len);
    unsafe {
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let step = k1 | 1;
        let mut wds = [0u64; 1024];
        for wi in 0..8 {
            let w_off = (wi as u64).wrapping_mul(step);
            fill_wds_avx512(k0, w_off, start, len, &mut wds[..len]);
            let base = wi * 16;
            for j in 0..len {
                let mut wd = *wds.get_unchecked(j);
                let dst = acc.as_mut_ptr().add(j) as *mut __m256i;
                let mut cur = _mm256_loadu_si256(dst);
                let mut n = 0usize;
                while n < 16 {
                    let p0 = luts.get_unchecked(base + n).as_ptr();
                    let p1 = luts.get_unchecked(base + n + 1).as_ptr();
                    let p2 = luts.get_unchecked(base + n + 2).as_ptr();
                    let p3 = luts.get_unchecked(base + n + 3).as_ptr();
                    let v0 = _mm256_loadu_si256(p0.add((wd & 0xF) as usize) as *const __m256i);
                    let v1 =
                        _mm256_loadu_si256(p1.add(((wd >> 4) & 0xF) as usize) as *const __m256i);
                    let v2 =
                        _mm256_loadu_si256(p2.add(((wd >> 8) & 0xF) as usize) as *const __m256i);
                    let v3 =
                        _mm256_loadu_si256(p3.add(((wd >> 12) & 0xF) as usize) as *const __m256i);
                    let s = _mm256_add_epi64(_mm256_add_epi64(v0, v1), _mm256_add_epi64(v2, v3));
                    cur = _mm256_add_epi64(cur, s);
                    wd >>= 16;
                    n += 4;
                }
                _mm256_storeu_si256(dst, cur);
            }
        }
    }
}

/// Accumulate one 64-coefficient polynomial (`vals[t][b] * eqp[0..8] mod Q32_P`, where
/// `Q32_P = 2^32 - 527`) into `acc[64][4][8]` using branchless 4-lane AVX-512 signed Crandall
/// reduction + 8-wide `_mm512_mul_epu32` + 1-step Crandall fold (`lo + 527 * hi < 2^41.1`,
/// supporting `> 7M` polys in `u64` with zero overflow!).
#[target_feature(enable = "avx512f,avx512vl")]
pub unsafe fn avx512_acc_q32_ext8_poly(
    vals: &[[i64; 4]],
    lim: usize,
    eqp: [u32; 8],
    acc: &mut [[[u64; 8]; 4]; 64],
) {
    debug_assert!(lim <= 64 && vals.len() >= lim);
    unsafe {
        let ve = _mm512_set_epi64(
            eqp[7] as i64,
            eqp[6] as i64,
            eqp[5] as i64,
            eqp[4] as i64,
            eqp[3] as i64,
            eqp[2] as i64,
            eqp[1] as i64,
            eqp[0] as i64,
        );
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFFu64 as i64);
        let v527 = _mm512_set1_epi64(Q32_C as i64);
        let zero256 = _mm256_setzero_si256();
        let mask32_256 = _mm256_set1_epi64x(0xFFFF_FFFFu64 as i64);
        let v527_256 = _mm256_set1_epi64x(Q32_C as i64);
        let vp_256 = _mm256_set1_epi64x(Q32_P64 as i64);
        let mut r4 = [0u64; 4];

        for t in 0..lim {
            let vv = _mm256_loadu_si256(vals.as_ptr().add(t) as *const __m256i);
            let is_neg = _mm256_cmplt_epi64_mask(vv, zero256);
            let av = _mm256_abs_epi64(vv);
            let t1 = _mm256_add_epi64(
                _mm256_and_si256(av, mask32_256),
                _mm256_mul_epu32(_mm256_srli_epi64(av, 32), v527_256),
            );
            let r1 = _mm256_add_epi64(
                _mm256_and_si256(t1, mask32_256),
                _mm256_mul_epu32(_mm256_srli_epi64(t1, 32), v527_256),
            );
            let ge = _mm256_cmpge_epu64_mask(r1, vp_256);
            let mut rc = _mm256_mask_sub_epi64(r1, ge, r1, vp_256);
            let nz = _mm256_cmpneq_epi64_mask(rc, zero256);
            rc = _mm256_mask_sub_epi64(rc, is_neg & nz, vp_256, rc);
            _mm256_storeu_si256(r4.as_mut_ptr() as *mut __m256i, rc);

            let acc_t = acc.get_unchecked_mut(t);
            for b in 0..4 {
                let vb = _mm512_set1_epi64(r4[b] as i64);
                let prod = _mm512_mul_epu32(vb, ve);
                let lo = _mm512_and_si512(prod, mask32);
                let hi = _mm512_srli_epi64(prod, 32);
                let red = _mm512_add_epi64(lo, _mm512_mul_epu32(hi, v527));
                let ptr = acc_t.get_unchecked_mut(b).as_mut_ptr() as *mut __m512i;
                let sum = _mm512_add_epi64(_mm512_loadu_si512(ptr), red);
                _mm512_storeu_si512(ptr, sum);
            }
        }
    }
}

/// Pre-split `u[0..512]` (`Q64Ext`) for AVX-512IFMA 512-element Falcon `i16` dot products.
pub struct Avx512FalconDotPlan {
    pub u_lo_c0: [u64; 512],
    pub u_hi_c0: [u64; 512],
    pub u_lo_c1: [u64; 512],
    pub u_hi_c1: [u64; 512],
    /// `6144 * sum_{b=0..511} u[b] (mod Q64_P)` subtracted after shifted unsigned IFMA MAC.
    pub shift_offset: Q64Ext,
}

impl Avx512FalconDotPlan {
    pub fn new(u: &[Q64Ext; 512]) -> Self {
        let mut u_lo_c0 = [0u64; 512];
        let mut u_hi_c0 = [0u64; 512];
        let mut u_lo_c1 = [0u64; 512];
        let mut u_hi_c1 = [0u64; 512];
        let mut sum_c0: u128 = 0;
        let mut sum_c1: u128 = 0;
        for b in 0..512 {
            u_lo_c0[b] = u[b].c0 & 0xFFFF_FFFF;
            u_hi_c0[b] = u[b].c0 >> 32;
            u_lo_c1[b] = u[b].c1 & 0xFFFF_FFFF;
            u_hi_c1[b] = u[b].c1 >> 32;
            sum_c0 += u[b].c0 as u128;
            sum_c1 += u[b].c1 as u128;
        }
        let shift_offset = Q64Ext {
            c0: q_reduce128(sum_c0 * 6144u128),
            c1: q_reduce128(sum_c1 * 6144u128),
        };
        Self {
            u_lo_c0,
            u_hi_c0,
            u_lo_c1,
            u_hi_c1,
            shift_offset,
        }
    }

    /// Safe runtime-dispatched wrapper for [`Self::dot_i16_avx512_ifma`].
    #[inline]
    pub fn dot_i16(&self, _tok: super::Avx512IfmaToken, row: &[i16; 512]) -> Q64Ext {
        unsafe { self.dot_i16_avx512_ifma(row) }
    }

    /// Safe runtime-dispatched wrapper for 4-row vertically batched [`Self::dot_i16_x4_avx512_ifma`].
    #[inline]
    pub fn dot_i16_x4(&self, _tok: super::Avx512IfmaToken, rows: &[[i16; 512]; 4]) -> [Q64Ext; 4] {
        unsafe { self.dot_i16_x4_avx512_ifma(rows) }
    }

    /// 4-row vertically batched `<u, rows[0..4]>` in `Q64Ext` sharing every L1D load of `u_lo/u_hi`
    /// across 4 Falcon rows (`4×` fewer L1D loads of `u`, 24 ZMMs peak, zero spills!).
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub unsafe fn dot_i16_x4_avx512_ifma(&self, rows: &[[i16; 512]; 4]) -> [Q64Ext; 4] {
        unsafe {
            let v_shift = _mm512_set1_epi64(6144);
            let z = _mm512_setzero_si512();
            let (mut a0_lc0, mut a0_hc0, mut a0_lc1, mut a0_hc1) = (z, z, z, z);
            let (mut a1_lc0, mut a1_hc0, mut a1_lc1, mut a1_hc1) = (z, z, z, z);
            let (mut a2_lc0, mut a2_hc0, mut a2_lc1, mut a2_hc1) = (z, z, z, z);
            let (mut a3_lc0, mut a3_hc0, mut a3_lc1, mut a3_hc1) = (z, z, z, z);

            let p0 = rows[0].as_ptr();
            let p1 = rows[1].as_ptr();
            let p2 = rows[2].as_ptr();
            let p3 = rows[3].as_ptr();
            let p_lc0 = self.u_lo_c0.as_ptr();
            let p_hc0 = self.u_hi_c0.as_ptr();
            let p_lc1 = self.u_lo_c1.as_ptr();
            let p_hc1 = self.u_hi_c1.as_ptr();

            let mut b = 0usize;
            while b < 512 {
                let vw0 = _mm512_add_epi64(
                    _mm512_cvtepi16_epi64(_mm_loadu_si128(p0.add(b) as *const __m128i)),
                    v_shift,
                );
                let vw1 = _mm512_add_epi64(
                    _mm512_cvtepi16_epi64(_mm_loadu_si128(p1.add(b) as *const __m128i)),
                    v_shift,
                );
                let vw2 = _mm512_add_epi64(
                    _mm512_cvtepi16_epi64(_mm_loadu_si128(p2.add(b) as *const __m128i)),
                    v_shift,
                );
                let vw3 = _mm512_add_epi64(
                    _mm512_cvtepi16_epi64(_mm_loadu_si128(p3.add(b) as *const __m128i)),
                    v_shift,
                );

                let ulc0 = _mm512_loadu_si512(p_lc0.add(b) as *const __m512i);
                a0_lc0 = _mm512_madd52lo_epu64(a0_lc0, vw0, ulc0);
                a1_lc0 = _mm512_madd52lo_epu64(a1_lc0, vw1, ulc0);
                a2_lc0 = _mm512_madd52lo_epu64(a2_lc0, vw2, ulc0);
                a3_lc0 = _mm512_madd52lo_epu64(a3_lc0, vw3, ulc0);

                let uhc0 = _mm512_loadu_si512(p_hc0.add(b) as *const __m512i);
                a0_hc0 = _mm512_madd52lo_epu64(a0_hc0, vw0, uhc0);
                a1_hc0 = _mm512_madd52lo_epu64(a1_hc0, vw1, uhc0);
                a2_hc0 = _mm512_madd52lo_epu64(a2_hc0, vw2, uhc0);
                a3_hc0 = _mm512_madd52lo_epu64(a3_hc0, vw3, uhc0);

                let ulc1 = _mm512_loadu_si512(p_lc1.add(b) as *const __m512i);
                a0_lc1 = _mm512_madd52lo_epu64(a0_lc1, vw0, ulc1);
                a1_lc1 = _mm512_madd52lo_epu64(a1_lc1, vw1, ulc1);
                a2_lc1 = _mm512_madd52lo_epu64(a2_lc1, vw2, ulc1);
                a3_lc1 = _mm512_madd52lo_epu64(a3_lc1, vw3, ulc1);

                let uhc1 = _mm512_loadu_si512(p_hc1.add(b) as *const __m512i);
                a0_hc1 = _mm512_madd52lo_epu64(a0_hc1, vw0, uhc1);
                a1_hc1 = _mm512_madd52lo_epu64(a1_hc1, vw1, uhc1);
                a2_hc1 = _mm512_madd52lo_epu64(a2_hc1, vw2, uhc1);
                a3_hc1 = _mm512_madd52lo_epu64(a3_hc1, vw3, uhc1);

                b += 8;
            }

            macro_rules! fin_row {
                ($lc0:expr, $hc0:expr, $lc1:expr, $hc1:expr) => {{
                    let s_lc0 = _mm512_reduce_add_epi64($lc0) as u64;
                    let s_hc0 = _mm512_reduce_add_epi64($hc0) as u64;
                    let s_lc1 = _mm512_reduce_add_epi64($lc1) as u64;
                    let s_hc1 = _mm512_reduce_add_epi64($hc1) as u64;
                    Q64Ext {
                        c0: q_reduce128((s_lc0 as u128) + ((s_hc0 as u128) << 32)),
                        c1: q_reduce128((s_lc1 as u128) + ((s_hc1 as u128) << 32)),
                    }
                    .sub(self.shift_offset)
                }};
            }

            [
                fin_row!(a0_lc0, a0_hc0, a0_lc1, a0_hc1),
                fin_row!(a1_lc0, a1_hc0, a1_lc1, a1_hc1),
                fin_row!(a2_lc0, a2_hc0, a2_lc1, a2_hc1),
                fin_row!(a3_lc0, a3_hc0, a3_lc1, a3_hc1),
            ]
        }
    }

    /// Compute `<u, row>` in `Q64Ext` for centered Falcon coefficients `row[b] in [-6144, 6144]`
    /// using 256 AVX-512IFMA (`vpmadd52lo`) instructions with zero 52-bit overflow!
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub unsafe fn dot_i16_avx512_ifma(&self, row: &[i16; 512]) -> Q64Ext {
        unsafe {
            let v_shift = _mm512_set1_epi64(6144);
            let mut a_lo_c0 = _mm512_setzero_si512();
            let mut a_hi_c0 = _mm512_setzero_si512();
            let mut a_lo_c1 = _mm512_setzero_si512();
            let mut a_hi_c1 = _mm512_setzero_si512();

            let p_row = row.as_ptr();
            let p_lc0 = self.u_lo_c0.as_ptr();
            let p_hc0 = self.u_hi_c0.as_ptr();
            let p_lc1 = self.u_lo_c1.as_ptr();
            let p_hc1 = self.u_hi_c1.as_ptr();

            let mut b = 0usize;
            while b < 512 {
                let r128 = _mm_loadu_si128(p_row.add(b) as *const __m128i);
                let vw = _mm512_add_epi64(_mm512_cvtepi16_epi64(r128), v_shift);
                a_lo_c0 = _mm512_madd52lo_epu64(
                    a_lo_c0,
                    vw,
                    _mm512_loadu_si512(p_lc0.add(b) as *const __m512i),
                );
                a_hi_c0 = _mm512_madd52lo_epu64(
                    a_hi_c0,
                    vw,
                    _mm512_loadu_si512(p_hc0.add(b) as *const __m512i),
                );
                a_lo_c1 = _mm512_madd52lo_epu64(
                    a_lo_c1,
                    vw,
                    _mm512_loadu_si512(p_lc1.add(b) as *const __m512i),
                );
                a_hi_c1 = _mm512_madd52lo_epu64(
                    a_hi_c1,
                    vw,
                    _mm512_loadu_si512(p_hc1.add(b) as *const __m512i),
                );
                b += 8;
            }

            let s_lc0 = _mm512_reduce_add_epi64(a_lo_c0) as u64;
            let s_hc0 = _mm512_reduce_add_epi64(a_hi_c0) as u64;
            let s_lc1 = _mm512_reduce_add_epi64(a_lo_c1) as u64;
            let s_hc1 = _mm512_reduce_add_epi64(a_hi_c1) as u64;

            let raw = Q64Ext {
                c0: q_reduce128((s_lc0 as u128) + ((s_hc0 as u128) << 32)),
                c1: q_reduce128((s_lc1 as u128) + ((s_hc1 as u128) << 32)),
            };
            raw.sub(self.shift_offset)
        }
    }
}

const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

const KECCAK_RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];

const KECCAK_PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn rol64_8x(v: __m512i, n: u32) -> __m512i {
    unsafe { _mm512_rolv_epi64(v, _mm512_set1_epi64(n as i64)) }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn keccak_f1600_x8(st: &mut [__m512i; 25]) {
    unsafe {
        for &rc in &KECCAK_RC {
            let mut c = [_mm512_setzero_si512(); 5];
            for x in 0..5 {
                let t = _mm512_ternarylogic_epi64(st[x], st[x + 5], st[x + 10], 0x96);
                c[x] = _mm512_ternarylogic_epi64(t, st[x + 15], st[x + 20], 0x96);
            }
            for x in 0..5 {
                let d = _mm512_xor_si512(c[(x + 4) % 5], rol64_8x(c[(x + 1) % 5], 1));
                for y in 0..5 {
                    st[x + 5 * y] = _mm512_xor_si512(st[x + 5 * y], d);
                }
            }
            let mut cur = st[1];
            for i in 0..24 {
                let j = KECCAK_PI[i];
                let tmp = st[j];
                st[j] = rol64_8x(cur, KECCAK_RHO[i]);
                cur = tmp;
            }
            for y in 0..5 {
                let b = 5 * y;
                let t = [st[b], st[b + 1], st[b + 2], st[b + 3], st[b + 4]];
                for x in 0..5 {
                    st[b + x] =
                        _mm512_ternarylogic_epi64(t[x], t[(x + 1) % 5], t[(x + 2) % 5], 0xD2);
                }
            }
            st[0] = _mm512_xor_si512(st[0], _mm512_set1_epi64(rc as i64));
        }
    }
}

/// 8-way parallel AVX-512 FIPS-202 SHAKE256 (32-byte output per lane) on 8 equal-length byte buffers.
/// Bit-for-bit identical to running `Shake256` independently on each of the 8 slices!
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_x8_32(inputs: [&[u8]; 8]) -> [[u8; 32]; 8] {
    let len = inputs[0].len();
    for s in &inputs {
        debug_assert_eq!(s.len(), len);
    }
    const RATE: usize = 136;
    unsafe {
        let mut st = [_mm512_setzero_si512(); 25];
        let mut off = 0usize;
        while off + RATE <= len {
            for w in 0..17 {
                let bo = off + w * 8;
                let mut lanes = [0u64; 8];
                for k in 0..8 {
                    lanes[k] = u64::from_le_bytes(inputs[k][bo..bo + 8].try_into().unwrap());
                }
                let vw = _mm512_loadu_si512(lanes.as_ptr() as *const __m512i);
                st[w] = _mm512_xor_si512(st[w], vw);
            }
            keccak_f1600_x8(&mut st);
            off += RATE;
        }
        let rem = len - off;
        let mut pad_blocks = [[0u8; RATE]; 8];
        for k in 0..8 {
            pad_blocks[k][..rem].copy_from_slice(&inputs[k][off..]);
            pad_blocks[k][rem] ^= 0x1F;
            pad_blocks[k][RATE - 1] ^= 0x80;
        }
        for w in 0..17 {
            let bo = w * 8;
            let mut lanes = [0u64; 8];
            for k in 0..8 {
                lanes[k] = u64::from_le_bytes(pad_blocks[k][bo..bo + 8].try_into().unwrap());
            }
            let vw = _mm512_loadu_si512(lanes.as_ptr() as *const __m512i);
            st[w] = _mm512_xor_si512(st[w], vw);
        }
        keccak_f1600_x8(&mut st);

        let mut out = [[0u8; 32]; 8];
        for w in 0..4 {
            let mut lanes = [0u64; 8];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, st[w]);
            for k in 0..8 {
                out[k][w * 8..(w + 1) * 8].copy_from_slice(&lanes[k].to_le_bytes());
            }
        }
        out
    }
}

/// 8-way parallel AVX-512 FIPS-202 SHAKE256 XOF squeezing arbitrary equal-length outputs per lane
/// from 8 equal-length byte buffers. Bit-for-bit identical to 8 independent scalar `Shake256` XOFs.
#[target_feature(enable = "avx512f")]
pub unsafe fn shake256_x8_squeeze(inputs: [&[u8]; 8], outputs: &mut [&mut [u8]; 8]) {
    let in_len = inputs[0].len();
    let out_len = outputs[0].len();
    for k in 0..8 {
        debug_assert_eq!(inputs[k].len(), in_len);
        debug_assert_eq!(outputs[k].len(), out_len);
    }
    const RATE: usize = 136;
    unsafe {
        let mut st = [_mm512_setzero_si512(); 25];
        let mut off = 0usize;
        while off + RATE <= in_len {
            for w in 0..17 {
                let bo = off + w * 8;
                let mut lanes = [0u64; 8];
                for k in 0..8 {
                    lanes[k] = u64::from_le_bytes(inputs[k][bo..bo + 8].try_into().unwrap());
                }
                let vw = _mm512_loadu_si512(lanes.as_ptr() as *const __m512i);
                st[w] = _mm512_xor_si512(st[w], vw);
            }
            keccak_f1600_x8(&mut st);
            off += RATE;
        }
        let rem = in_len - off;
        let mut pad_blocks = [[0u8; RATE]; 8];
        for k in 0..8 {
            pad_blocks[k][..rem].copy_from_slice(&inputs[k][off..]);
            pad_blocks[k][rem] ^= 0x1F;
            pad_blocks[k][RATE - 1] ^= 0x80;
        }
        for w in 0..17 {
            let bo = w * 8;
            let mut lanes = [0u64; 8];
            for k in 0..8 {
                lanes[k] = u64::from_le_bytes(pad_blocks[k][bo..bo + 8].try_into().unwrap());
            }
            let vw = _mm512_loadu_si512(lanes.as_ptr() as *const __m512i);
            st[w] = _mm512_xor_si512(st[w], vw);
        }

        let mut out_off = 0usize;
        let mut blk = [[0u8; RATE]; 8];
        while out_off < out_len {
            keccak_f1600_x8(&mut st);
            let take = (out_len - out_off).min(RATE);
            let full_words = take.div_ceil(8);
            for w in 0..full_words {
                let mut lanes = [0u64; 8];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, st[w]);
                for k in 0..8 {
                    blk[k][w * 8..(w + 1) * 8].copy_from_slice(&lanes[k].to_le_bytes());
                }
            }
            for k in 0..8 {
                outputs[k][out_off..out_off + take].copy_from_slice(&blk[k][..take]);
            }
            out_off += take;
        }
    }
}

/// AVX-512BW + BMI2 batched `Bin1Proj256` forward projection `out[b] += J * blocks[b]` for
/// 1..=8 slices of equal length `len` starting at column index `start`.
///
/// Shares 8-wide `avx512_mix64_8x` + `_pext_u64` mask generation across all blocks in the group,
/// keeping all 256 row accumulators in ZMM registers (`8 × i16` for `|w| <= 128`, `16 × i32` for
/// `|w| <= 8_388_607`, exact masked `i64` fallback for larger entries) with zero overflow!
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,bmi2")]
pub unsafe fn avx512_bin1_apply_blocks(
    k0: u64,
    k1: u64,
    start: usize,
    blocks: &[&[i64]],
    out: &mut [[i64; 256]],
) {
    debug_assert!(!blocks.is_empty() && blocks.len() == out.len());
    let len = blocks[0].len();
    if len == 0 {
        return;
    }
    const TILE: usize = 255;
    let step = k1 | 1;
    let mut wds = [0u64; TILE];
    let mut add_m = [[0u32; TILE]; 8];
    let mut sub_m = [[0u32; TILE]; 8];

    unsafe {
        let mut off = 0usize;
        while off < len {
            let cur_len = TILE.min(len - off);
            // 1. Generate all 8 × cur_len 32-bit add/sub bitmasks ONCE for all blocks in the group!
            for wi in 0..8 {
                let w_off = (wi as u64).wrapping_mul(step);
                fill_wds_avx512(k0, w_off, start + off, cur_len, &mut wds[..cur_len]);
                let am = &mut add_m[wi];
                let sm = &mut sub_m[wi];
                for j in 0..cur_len {
                    let wd = *wds.get_unchecked(j);
                    let lo = _pext_u64(wd, 0x5555_5555_5555_5555);
                    let hi = _pext_u64(wd, 0xAAAA_AAAA_AAAA_AAAA);
                    *am.get_unchecked_mut(j) = (lo & !hi) as u32;
                    *sm.get_unchecked_mut(j) = (hi & !lo) as u32;
                }
            }

            // 2. Accumulate each block in ZMM registers, selecting i16 / i32 / i64 by exact `or_mag`.
            for (b_idx, blk) in blocks.iter().enumerate() {
                let sl = &blk[off..off + cur_len];
                let mut or_mag = 0u64;
                for &v in sl {
                    or_mag |= v.unsigned_abs();
                }
                if or_mag == 0 {
                    continue;
                }
                let dst_out = &mut out[b_idx];
                if or_mag <= 128 {
                    // Exact overflow-free `i16`: `255 * 128 = 32,640 <= i16::MAX`!
                    // All 256 rows live in 8 ZMM registers (zero memory traffic inside `j` loop)!
                    let mut a0 = _mm512_setzero_si512();
                    let mut a1 = _mm512_setzero_si512();
                    let mut a2 = _mm512_setzero_si512();
                    let mut a3 = _mm512_setzero_si512();
                    let mut a4 = _mm512_setzero_si512();
                    let mut a5 = _mm512_setzero_si512();
                    let mut a6 = _mm512_setzero_si512();
                    let mut a7 = _mm512_setzero_si512();
                    for j in 0..cur_len {
                        let v = *sl.get_unchecked(j);
                        if v == 0 {
                            continue;
                        }
                        let vv = _mm512_set1_epi16(v as i16);
                        a0 = _mm512_mask_add_epi16(a0, *add_m[0].get_unchecked(j), a0, vv);
                        a0 = _mm512_mask_sub_epi16(a0, *sub_m[0].get_unchecked(j), a0, vv);
                        a1 = _mm512_mask_add_epi16(a1, *add_m[1].get_unchecked(j), a1, vv);
                        a1 = _mm512_mask_sub_epi16(a1, *sub_m[1].get_unchecked(j), a1, vv);
                        a2 = _mm512_mask_add_epi16(a2, *add_m[2].get_unchecked(j), a2, vv);
                        a2 = _mm512_mask_sub_epi16(a2, *sub_m[2].get_unchecked(j), a2, vv);
                        a3 = _mm512_mask_add_epi16(a3, *add_m[3].get_unchecked(j), a3, vv);
                        a3 = _mm512_mask_sub_epi16(a3, *sub_m[3].get_unchecked(j), a3, vv);
                        a4 = _mm512_mask_add_epi16(a4, *add_m[4].get_unchecked(j), a4, vv);
                        a4 = _mm512_mask_sub_epi16(a4, *sub_m[4].get_unchecked(j), a4, vv);
                        a5 = _mm512_mask_add_epi16(a5, *add_m[5].get_unchecked(j), a5, vv);
                        a5 = _mm512_mask_sub_epi16(a5, *sub_m[5].get_unchecked(j), a5, vv);
                        a6 = _mm512_mask_add_epi16(a6, *add_m[6].get_unchecked(j), a6, vv);
                        a6 = _mm512_mask_sub_epi16(a6, *sub_m[6].get_unchecked(j), a6, vv);
                        a7 = _mm512_mask_add_epi16(a7, *add_m[7].get_unchecked(j), a7, vv);
                        a7 = _mm512_mask_sub_epi16(a7, *sub_m[7].get_unchecked(j), a7, vv);
                    }
                    let regs = [a0, a1, a2, a3, a4, a5, a6, a7];
                    let mut tmp = [0i16; 32];
                    for (wi, &reg) in regs.iter().enumerate() {
                        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, reg);
                        let base = wi * 32;
                        for r in 0..32 {
                            dst_out[base + r] += tmp[r] as i64;
                        }
                    }
                } else if or_mag <= 8_388_607 {
                    // Exact overflow-free `i32`: `255 * 8,388,607 = 2.139e9 < i32::MAX`!
                    // All 256 rows live in 16 ZMM registers (zero memory traffic inside `j` loop)!
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for j in 0..cur_len {
                        let v = *sl.get_unchecked(j);
                        if v == 0 {
                            continue;
                        }
                        let vv = _mm512_set1_epi32(v as i32);
                        for wi in 0..8 {
                            let am = *add_m[wi].get_unchecked(j);
                            let sm = *sub_m[wi].get_unchecked(j);
                            let lo = 2 * wi;
                            acc[lo] = _mm512_mask_add_epi32(acc[lo], am as u16, acc[lo], vv);
                            acc[lo] = _mm512_mask_sub_epi32(acc[lo], sm as u16, acc[lo], vv);
                            let hi = lo + 1;
                            acc[hi] =
                                _mm512_mask_add_epi32(acc[hi], (am >> 16) as u16, acc[hi], vv);
                            acc[hi] =
                                _mm512_mask_sub_epi32(acc[hi], (sm >> 16) as u16, acc[hi], vv);
                        }
                    }
                    let mut tmp = [0i32; 16];
                    for (idx, &reg) in acc.iter().enumerate() {
                        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, reg);
                        let base = idx * 16;
                        for r in 0..16 {
                            dst_out[base + r] += tmp[r] as i64;
                        }
                    }
                } else {
                    // Arbitrary `i64` fallback using 8-wide masked `vpaddq`/`vpsubq` directly on `dst_out`.
                    for j in 0..cur_len {
                        let v = *sl.get_unchecked(j);
                        if v == 0 {
                            continue;
                        }
                        let vv = _mm512_set1_epi64(v);
                        for wi in 0..8 {
                            let am = *add_m[wi].get_unchecked(j);
                            let sm = *sub_m[wi].get_unchecked(j);
                            for seg in 0..4 {
                                let ptr =
                                    dst_out.as_mut_ptr().add(wi * 32 + seg * 8) as *mut __m512i;
                                let mut cur = _mm512_loadu_si512(ptr);
                                cur = _mm512_mask_add_epi64(
                                    cur,
                                    ((am >> (seg * 8)) & 0xFF) as u8,
                                    cur,
                                    vv,
                                );
                                cur = _mm512_mask_sub_epi64(
                                    cur,
                                    ((sm >> (seg * 8)) & 0xFF) as u8,
                                    cur,
                                    vv,
                                );
                                _mm512_storeu_si512(ptr, cur);
                            }
                        }
                    }
                }
            }
            off += cur_len;
        }
    }
}

/// AVX-512BW + BMI2 batched `Bin1Proj256` forward projection `out[b] += J * blocks[b]` directly on
/// compact `&[&[i16]]` witness slices (zero widening to `i64`!).
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,bmi2")]
pub unsafe fn avx512_bin1_apply_blocks_i16(
    k0: u64,
    k1: u64,
    start: usize,
    blocks: &[&[i16]],
    out: &mut [[i64; 256]],
) {
    debug_assert!(!blocks.is_empty() && blocks.len() == out.len());
    let len = blocks[0].len();
    if len == 0 {
        return;
    }
    const TILE: usize = 255;
    let step = k1 | 1;
    let mut wds = [0u64; TILE];
    let mut add_m = [[0u32; TILE]; 8];
    let mut sub_m = [[0u32; TILE]; 8];

    unsafe {
        let mut off = 0usize;
        while off < len {
            let cur_len = TILE.min(len - off);
            for wi in 0..8 {
                let w_off = (wi as u64).wrapping_mul(step);
                fill_wds_avx512(k0, w_off, start + off, cur_len, &mut wds[..cur_len]);
                let am = &mut add_m[wi];
                let sm = &mut sub_m[wi];
                for j in 0..cur_len {
                    let wd = *wds.get_unchecked(j);
                    let lo = _pext_u64(wd, 0x5555_5555_5555_5555);
                    let hi = _pext_u64(wd, 0xAAAA_AAAA_AAAA_AAAA);
                    *am.get_unchecked_mut(j) = (lo & !hi) as u32;
                    *sm.get_unchecked_mut(j) = (hi & !lo) as u32;
                }
            }

            for (b_idx, blk) in blocks.iter().enumerate() {
                let sl = &blk[off..off + cur_len];
                let mut or_mag = 0u32;
                for &v in sl {
                    or_mag |= (v as i32).unsigned_abs();
                }
                if or_mag == 0 {
                    continue;
                }
                let dst_out = &mut out[b_idx];
                if or_mag <= 128 {
                    let mut a0 = _mm512_setzero_si512();
                    let mut a1 = _mm512_setzero_si512();
                    let mut a2 = _mm512_setzero_si512();
                    let mut a3 = _mm512_setzero_si512();
                    let mut a4 = _mm512_setzero_si512();
                    let mut a5 = _mm512_setzero_si512();
                    let mut a6 = _mm512_setzero_si512();
                    let mut a7 = _mm512_setzero_si512();
                    for j in 0..cur_len {
                        let v = *sl.get_unchecked(j);
                        if v == 0 {
                            continue;
                        }
                        let vv = _mm512_set1_epi16(v);
                        a0 = _mm512_mask_add_epi16(a0, *add_m[0].get_unchecked(j), a0, vv);
                        a0 = _mm512_mask_sub_epi16(a0, *sub_m[0].get_unchecked(j), a0, vv);
                        a1 = _mm512_mask_add_epi16(a1, *add_m[1].get_unchecked(j), a1, vv);
                        a1 = _mm512_mask_sub_epi16(a1, *sub_m[1].get_unchecked(j), a1, vv);
                        a2 = _mm512_mask_add_epi16(a2, *add_m[2].get_unchecked(j), a2, vv);
                        a2 = _mm512_mask_sub_epi16(a2, *sub_m[2].get_unchecked(j), a2, vv);
                        a3 = _mm512_mask_add_epi16(a3, *add_m[3].get_unchecked(j), a3, vv);
                        a3 = _mm512_mask_sub_epi16(a3, *sub_m[3].get_unchecked(j), a3, vv);
                        a4 = _mm512_mask_add_epi16(a4, *add_m[4].get_unchecked(j), a4, vv);
                        a4 = _mm512_mask_sub_epi16(a4, *sub_m[4].get_unchecked(j), a4, vv);
                        a5 = _mm512_mask_add_epi16(a5, *add_m[5].get_unchecked(j), a5, vv);
                        a5 = _mm512_mask_sub_epi16(a5, *sub_m[5].get_unchecked(j), a5, vv);
                        a6 = _mm512_mask_add_epi16(a6, *add_m[6].get_unchecked(j), a6, vv);
                        a6 = _mm512_mask_sub_epi16(a6, *sub_m[6].get_unchecked(j), a6, vv);
                        a7 = _mm512_mask_add_epi16(a7, *add_m[7].get_unchecked(j), a7, vv);
                        a7 = _mm512_mask_sub_epi16(a7, *sub_m[7].get_unchecked(j), a7, vv);
                    }
                    let regs = [a0, a1, a2, a3, a4, a5, a6, a7];
                    let mut tmp = [0i16; 32];
                    for (wi, &reg) in regs.iter().enumerate() {
                        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, reg);
                        let base = wi * 32;
                        for r in 0..32 {
                            dst_out[base + r] += tmp[r] as i64;
                        }
                    }
                } else {
                    // `255 * 32768 = 8.36e6 << i32::MAX`: always fits in 16 ZMM i32 registers!
                    let mut acc = [_mm512_setzero_si512(); 16];
                    for j in 0..cur_len {
                        let v = *sl.get_unchecked(j) as i32;
                        if v == 0 {
                            continue;
                        }
                        let vv = _mm512_set1_epi32(v);
                        for wi in 0..8 {
                            let am = *add_m[wi].get_unchecked(j);
                            let sm = *sub_m[wi].get_unchecked(j);
                            let lo = 2 * wi;
                            acc[lo] = _mm512_mask_add_epi32(acc[lo], am as u16, acc[lo], vv);
                            acc[lo] = _mm512_mask_sub_epi32(acc[lo], sm as u16, acc[lo], vv);
                            let hi = lo + 1;
                            acc[hi] =
                                _mm512_mask_add_epi32(acc[hi], (am >> 16) as u16, acc[hi], vv);
                            acc[hi] =
                                _mm512_mask_sub_epi32(acc[hi], (sm >> 16) as u16, acc[hi], vv);
                        }
                    }
                    let mut tmp = [0i32; 16];
                    for (idx, &reg) in acc.iter().enumerate() {
                        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, reg);
                        let base = idx * 16;
                        for r in 0..16 {
                            dst_out[base + r] += tmp[r] as i64;
                        }
                    }
                }
            }
            off += cur_len;
        }
    }
}

/// AVX-512BW + BMI2 batched `Bin1Proj256` forward projection `out[b] += J * blocks[b]` directly on
/// compact `&[&[i8]]` witness slices (guaranteed `<= 128`, pure 8-ZMM `i16` path, zero widening!).
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl,bmi2")]
pub unsafe fn avx512_bin1_apply_blocks_i8(
    k0: u64,
    k1: u64,
    start: usize,
    blocks: &[&[i8]],
    out: &mut [[i64; 256]],
) {
    debug_assert!(!blocks.is_empty() && blocks.len() == out.len());
    let len = blocks[0].len();
    if len == 0 {
        return;
    }
    const TILE: usize = 255;
    let step = k1 | 1;
    let mut wds = [0u64; TILE];
    let mut add_m = [[0u32; TILE]; 8];
    let mut sub_m = [[0u32; TILE]; 8];

    unsafe {
        let mut off = 0usize;
        while off < len {
            let cur_len = TILE.min(len - off);
            for wi in 0..8 {
                let w_off = (wi as u64).wrapping_mul(step);
                fill_wds_avx512(k0, w_off, start + off, cur_len, &mut wds[..cur_len]);
                let am = &mut add_m[wi];
                let sm = &mut sub_m[wi];
                for j in 0..cur_len {
                    let wd = *wds.get_unchecked(j);
                    let lo = _pext_u64(wd, 0x5555_5555_5555_5555);
                    let hi = _pext_u64(wd, 0xAAAA_AAAA_AAAA_AAAA);
                    *am.get_unchecked_mut(j) = (lo & !hi) as u32;
                    *sm.get_unchecked_mut(j) = (hi & !lo) as u32;
                }
            }

            for (b_idx, blk) in blocks.iter().enumerate() {
                let sl = &blk[off..off + cur_len];
                let mut any_nz = 0u8;
                for &v in sl {
                    any_nz |= v as u8;
                }
                if any_nz == 0 {
                    continue;
                }
                let dst_out = &mut out[b_idx];
                let mut a0 = _mm512_setzero_si512();
                let mut a1 = _mm512_setzero_si512();
                let mut a2 = _mm512_setzero_si512();
                let mut a3 = _mm512_setzero_si512();
                let mut a4 = _mm512_setzero_si512();
                let mut a5 = _mm512_setzero_si512();
                let mut a6 = _mm512_setzero_si512();
                let mut a7 = _mm512_setzero_si512();
                for j in 0..cur_len {
                    let v = *sl.get_unchecked(j) as i16;
                    if v == 0 {
                        continue;
                    }
                    let vv = _mm512_set1_epi16(v);
                    a0 = _mm512_mask_add_epi16(a0, *add_m[0].get_unchecked(j), a0, vv);
                    a0 = _mm512_mask_sub_epi16(a0, *sub_m[0].get_unchecked(j), a0, vv);
                    a1 = _mm512_mask_add_epi16(a1, *add_m[1].get_unchecked(j), a1, vv);
                    a1 = _mm512_mask_sub_epi16(a1, *sub_m[1].get_unchecked(j), a1, vv);
                    a2 = _mm512_mask_add_epi16(a2, *add_m[2].get_unchecked(j), a2, vv);
                    a2 = _mm512_mask_sub_epi16(a2, *sub_m[2].get_unchecked(j), a2, vv);
                    a3 = _mm512_mask_add_epi16(a3, *add_m[3].get_unchecked(j), a3, vv);
                    a3 = _mm512_mask_sub_epi16(a3, *sub_m[3].get_unchecked(j), a3, vv);
                    a4 = _mm512_mask_add_epi16(a4, *add_m[4].get_unchecked(j), a4, vv);
                    a4 = _mm512_mask_sub_epi16(a4, *sub_m[4].get_unchecked(j), a4, vv);
                    a5 = _mm512_mask_add_epi16(a5, *add_m[5].get_unchecked(j), a5, vv);
                    a5 = _mm512_mask_sub_epi16(a5, *sub_m[5].get_unchecked(j), a5, vv);
                    a6 = _mm512_mask_add_epi16(a6, *add_m[6].get_unchecked(j), a6, vv);
                    a6 = _mm512_mask_sub_epi16(a6, *sub_m[6].get_unchecked(j), a6, vv);
                    a7 = _mm512_mask_add_epi16(a7, *add_m[7].get_unchecked(j), a7, vv);
                    a7 = _mm512_mask_sub_epi16(a7, *sub_m[7].get_unchecked(j), a7, vv);
                }
                let regs = [a0, a1, a2, a3, a4, a5, a6, a7];
                let mut tmp = [0i16; 32];
                for (wi, &reg) in regs.iter().enumerate() {
                    _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, reg);
                    let base = wi * 32;
                    for r in 0..32 {
                        dst_out[base + r] += tmp[r] as i64;
                    }
                }
            }
            off += cur_len;
        }
    }
}

/// Helper: canonical `Q32` add on 8 `u64` lanes (`< Q32_P`).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn q32_add_u64x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
    unsafe {
        let s = _mm512_add_epi64(a, b);
        let ge = _mm512_cmpge_epu64_mask(s, vp);
        _mm512_mask_sub_epi64(s, ge, s, vp)
    }
}

/// Helper: canonical `Q32` sub on 8 `u64` lanes (`< Q32_P`).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn q32_sub_u64x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
    unsafe {
        let lt = _mm512_cmplt_epu64_mask(a, b);
        let d = _mm512_sub_epi64(a, b);
        _mm512_mask_add_epi64(d, lt, d, vp)
    }
}

/// AVX-512 deferred `Q32Ext8` sumcheck evaluation over pairs `(a[2*j], a[2*j+1])`, `(b[2*j], b[2*j+1])`
/// for `j in lo..hi` (`hi - lo <= 4_000_000`). Uses 2 × 8 ZMM Crandall-folded `u64` row accumulators
/// and reduces modulo `(Q32_P, Y^8 - omega_16)` ONCE at the end of the chunk!
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_q32ext8_sc_eval(
    a: &[Q32Ext8],
    b: &[Q32Ext8],
    lo: usize,
    hi: usize,
) -> (Q32Ext8, Q32Ext8) {
    debug_assert!(hi - lo <= 4_000_000);
    unsafe {
        let vp = _mm512_set1_epi64(Q32_P64 as i64);
        let v527 = _mm512_set1_epi64(Q32_C as i64);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);

        let mut acc0 = [_mm512_setzero_si512(); 8];
        let mut acc2 = [_mm512_setzero_si512(); 8];
        let mut a2_buf = [0u64; 8];

        for j in lo..hi {
            let a0_s = a.get_unchecked(2 * j);
            let a1_s = a.get_unchecked(2 * j + 1);
            let b0_s = b.get_unchecked(2 * j);
            let b1_s = b.get_unchecked(2 * j + 1);

            let va0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(a0_s.c.as_ptr() as *const __m256i));
            let va1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(a1_s.c.as_ptr() as *const __m256i));
            let vb0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b0_s.c.as_ptr() as *const __m256i));
            let vb1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b1_s.c.as_ptr() as *const __m256i));

            let va2 = q32_sub_u64x8(q32_add_u64x8(va1, va1, vp), va0, vp);
            let vb2 = q32_sub_u64x8(q32_add_u64x8(vb1, vb1, vp), vb0, vp);
            _mm512_storeu_si512(a2_buf.as_mut_ptr() as *mut __m512i, va2);

            for i in 0..8 {
                let p0 = _mm512_mul_epu32(_mm512_set1_epi64(a0_s.c[i] as i64), vb0);
                let f0 = _mm512_add_epi64(
                    _mm512_and_si512(p0, mask32),
                    _mm512_mul_epu32(_mm512_srli_epi64(p0, 32), v527),
                );
                acc0[i] = _mm512_add_epi64(acc0[i], f0);

                let p2 = _mm512_mul_epu32(_mm512_set1_epi64(a2_buf[i] as i64), vb2);
                let f2 = _mm512_add_epi64(
                    _mm512_and_si512(p2, mask32),
                    _mm512_mul_epu32(_mm512_srli_epi64(p2, 32), v527),
                );
                acc2[i] = _mm512_add_epi64(acc2[i], f2);
            }
        }

        let mut conv0 = [0u128; 15];
        let mut conv2 = [0u128; 15];
        let mut tmp0 = [0u64; 8];
        let mut tmp2 = [0u64; 8];
        for i in 0..8 {
            _mm512_storeu_si512(tmp0.as_mut_ptr() as *mut __m512i, acc0[i]);
            _mm512_storeu_si512(tmp2.as_mut_ptr() as *mut __m512i, acc2[i]);
            for k in 0..8 {
                conv0[i + k] += tmp0[k] as u128;
                conv2[i + k] += tmp2[k] as u128;
            }
        }
        (
            Q32Ext8::reduce_conv15(&conv0),
            Q32Ext8::reduce_conv15(&conv2),
        )
    }
}

/// AVX-512 `Q32Ext8` sumcheck fold: `dst[k] = src[2*(base+k)] + r * (src[2*(base+k)+1] - src[2*(base+k)])`.
/// Precomputes the 8×8 multiplication matrix of fixed `r` mod `(Y^8 - omega_16)` once in 8 ZMMs!
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_q32ext8_sc_fold_slice(
    src: &[Q32Ext8],
    dst: &mut [Q32Ext8],
    base: usize,
    r: Q32Ext8,
) {
    unsafe {
        // Precompute `r_col[i] = r * Y^i mod (Y^8 - omega_16)` for `i = 0..8` as 8 ZMMs of `u64` lanes!
        let mut r_cols = [_mm512_setzero_si512(); 8];
        let mut cur = r.c;
        for i in 0..8 {
            r_cols[i] = _mm512_cvtepu32_epi64(_mm256_loadu_si256(cur.as_ptr() as *const __m256i));
            // Multiply `cur` by `Y mod (Y^8 - omega_16)`: shift right by 1, wrap `cur[7] * omega_16` to slot 0!
            let top = q32_mul(cur[7], Q32_OMEGA16);
            cur = [top, cur[0], cur[1], cur[2], cur[3], cur[4], cur[5], cur[6]];
        }

        let vp = _mm512_set1_epi64(Q32_P64 as i64);
        let v527 = _mm512_set1_epi64(Q32_C as i64);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
        let mut d_buf = [0u64; 8];

        for (k, out_slot) in dst.iter_mut().enumerate() {
            let j = base + k;
            let a0_s = src.get_unchecked(2 * j);
            let a1_s = src.get_unchecked(2 * j + 1);
            let va0 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(a0_s.c.as_ptr() as *const __m256i));
            let va1 = _mm512_cvtepu32_epi64(_mm256_loadu_si256(a1_s.c.as_ptr() as *const __m256i));
            let vd = q32_sub_u64x8(va1, va0, vp);
            _mm512_storeu_si512(d_buf.as_mut_ptr() as *mut __m512i, vd);

            let mut acc = _mm512_setzero_si512();
            for i in 0..8 {
                let p = _mm512_mul_epu32(_mm512_set1_epi64(d_buf[i] as i64), r_cols[i]);
                let f = _mm512_add_epi64(
                    _mm512_and_si512(p, mask32),
                    _mm512_mul_epu32(_mm512_srli_epi64(p, 32), v527),
                );
                acc = _mm512_add_epi64(acc, f);
            }
            // Reduce `acc` (`< 8 * 528 * 2^32 < 2^44.05`) mod `Q32_P` in 2 Crandall steps + 1 conditional sub!
            let s1 = _mm512_add_epi64(
                _mm512_and_si512(acc, mask32),
                _mm512_mul_epu32(_mm512_srli_epi64(acc, 32), v527),
            );
            let s2 = _mm512_add_epi64(
                _mm512_and_si512(s1, mask32),
                _mm512_mul_epu32(_mm512_srli_epi64(s1, 32), v527),
            );
            let ge = _mm512_cmpge_epu64_mask(s2, vp);
            let prod = _mm512_mask_sub_epi64(s2, ge, s2, vp);
            let res = q32_add_u64x8(va0, prod, vp);
            let packed = _mm512_cvtepi64_epi32(res);
            _mm256_storeu_si256(out_slot.c.as_mut_ptr() as *mut __m256i, packed);
        }
    }
}

/// AVX-512 contiguous SoA deferred `Q32Ext8` dot product across 8 slots for
/// `Q32TruncatedTreeAjtai::eval_transpose_weights_k0`: `a_row_soa` is laid out as
/// `[8][row_stride]` so every slot `s` streams contiguously (`32 B` stride, zero cache-line waste!).
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_q32ext8_eval_row_slots_soa(
    weights: &[Q32Ext8],
    a_row_soa: &[Q32Ext8],
    row_stride: usize,
) -> [Q32Ext8; 8] {
    let len = weights.len().min(row_stride);
    debug_assert!(a_row_soa.len() >= 8 * row_stride && len <= 4_000_000);
    unsafe {
        let v527 = _mm512_set1_epi64(Q32_C as i64);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
        let mut out = [Q32Ext8::ZERO; 8];
        for s in 0..8 {
            let a_slot = &a_row_soa[s * row_stride..s * row_stride + len];
            let mut acc = [_mm512_setzero_si512(); 8];
            for j in 0..len {
                let w = weights.get_unchecked(j);
                let vb = _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                    a_slot.get_unchecked(j).c.as_ptr() as *const __m256i,
                ));
                for i in 0..8 {
                    let p = _mm512_mul_epu32(_mm512_set1_epi64(w.c[i] as i64), vb);
                    let f = _mm512_add_epi64(
                        _mm512_and_si512(p, mask32),
                        _mm512_mul_epu32(_mm512_srli_epi64(p, 32), v527),
                    );
                    acc[i] = _mm512_add_epi64(acc[i], f);
                }
            }
            let mut conv = [0u128; 15];
            let mut tmp = [0u64; 8];
            for i in 0..8 {
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc[i]);
                for k in 0..8 {
                    conv[i + k] += tmp[k] as u128;
                }
            }
            out[s] = Q32Ext8::reduce_conv15(&conv);
        }
        out
    }
}

/// AVX-512IFMA (`vpmadd52lo/hi`) contiguous SoA `Q32Ext8` dot product across 8 slots:
/// 2 IFMA instructions per `(j, i)` (3× fewer instructions than non-IFMA Crandall fold!),
/// flushing into exact `u128` convolution accumulators once every 2048 elements (`< 2^63` max).
#[target_feature(enable = "avx512f,avx512ifma")]
pub unsafe fn avx512_ifma_q32ext8_eval_row_slots_soa(
    weights: &[Q32Ext8],
    a_row_soa: &[Q32Ext8],
    row_stride: usize,
) -> [Q32Ext8; 8] {
    let len = weights.len().min(row_stride);
    debug_assert!(a_row_soa.len() >= 8 * row_stride);
    const FLUSH: usize = 2048;
    unsafe {
        let mut out = [Q32Ext8::ZERO; 8];
        let mut tmp_lo = [0u64; 8];
        let mut tmp_hi = [0u64; 8];
        for s in 0..8 {
            let a_slot = &a_row_soa[s * row_stride..s * row_stride + len];
            let mut conv = [0u128; 15];
            let mut off = 0usize;
            while off < len {
                let end = (off + FLUSH).min(len);
                let mut acc_lo = [_mm512_setzero_si512(); 8];
                let mut acc_hi = [_mm512_setzero_si512(); 8];
                for j in off..end {
                    let w = weights.get_unchecked(j);
                    let vb = _mm512_cvtepu32_epi64(_mm256_loadu_si256(
                        a_slot.get_unchecked(j).c.as_ptr() as *const __m256i,
                    ));
                    for i in 0..8 {
                        let vw = _mm512_set1_epi64(w.c[i] as i64);
                        acc_lo[i] = _mm512_madd52lo_epu64(acc_lo[i], vw, vb);
                        acc_hi[i] = _mm512_madd52hi_epu64(acc_hi[i], vw, vb);
                    }
                }
                for i in 0..8 {
                    _mm512_storeu_si512(tmp_lo.as_mut_ptr() as *mut __m512i, acc_lo[i]);
                    _mm512_storeu_si512(tmp_hi.as_mut_ptr() as *mut __m512i, acc_hi[i]);
                    for k in 0..8 {
                        conv[i + k] += (tmp_lo[k] as u128) + ((tmp_hi[k] as u128) << 52);
                    }
                }
                off = end;
            }
            out[s] = Q32Ext8::reduce_conv15(&conv);
        }
        out
    }
}

/// AVX-512IFMA 8-slot `R_{64, q_{32}}` NTT row dot product for `Q32TruncatedTreeAjtai::commit_i64`:
/// bit-exact to `SlotAcc64Q32::mac` across `a_row[0..len]` and `w_ntt[0..len]`.
#[target_feature(enable = "avx512f,avx512ifma")]
pub unsafe fn avx512_ifma_q32_slot_dot_row(
    a_row: &[[u32; 64]],
    w_ntt: &[[u32; 64]],
    slot_roots: &[u32; 8],
) -> [u32; 64] {
    use crate::ring::r64_q32::{q32_reduce64, q32_reduce128};
    let len = a_row.len().min(w_ntt.len());
    const FLUSH: usize = 2048;
    let mut out = [0u32; 64];
    let mut tmp_lo = [0u64; 8];
    let mut tmp_hi = [0u64; 8];
    unsafe {
        for s in 0..8 {
            let slot_off = s * 8;
            let mut conv = [0u128; 15];
            let mut off = 0usize;
            while off < len {
                let end = (off + FLUSH).min(len);
                let mut acc_lo = [_mm512_setzero_si512(); 8];
                let mut acc_hi = [_mm512_setzero_si512(); 8];
                for j in off..end {
                    let a_ptr = a_row.get_unchecked(j).as_ptr().add(slot_off);
                    let b_ptr = w_ntt.get_unchecked(j).as_ptr().add(slot_off);
                    let vb = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr as *const __m256i));
                    for i in 0..8 {
                        let va = _mm512_set1_epi64((*a_ptr.add(i)) as i64);
                        acc_lo[i] = _mm512_madd52lo_epu64(acc_lo[i], va, vb);
                        acc_hi[i] = _mm512_madd52hi_epu64(acc_hi[i], va, vb);
                    }
                }
                for i in 0..8 {
                    _mm512_storeu_si512(tmp_lo.as_mut_ptr() as *mut __m512i, acc_lo[i]);
                    _mm512_storeu_si512(tmp_hi.as_mut_ptr() as *mut __m512i, acc_hi[i]);
                    for k in 0..8 {
                        conv[i + k] += (tmp_lo[k] as u128) + ((tmp_hi[k] as u128) << 52);
                    }
                }
                off = end;
            }
            let w = slot_roots[s] as u64;
            for k in 0..7 {
                let lo_val = q32_reduce128(conv[k]) as u64;
                let hi_val = q32_reduce128(conv[k + 8]) as u64;
                out[slot_off + k] = q32_reduce64(lo_val + hi_val * w);
            }
            out[slot_off + 7] = q32_reduce128(conv[7]);
        }
    }
    out
}

/// Non-IFMA AVX-512 8-slot `R_{64, q_{32}}` NTT row dot product fallback.
#[target_feature(enable = "avx512f")]
pub unsafe fn avx512_q32_slot_dot_row(
    a_row: &[[u32; 64]],
    w_ntt: &[[u32; 64]],
    slot_roots: &[u32; 8],
) -> [u32; 64] {
    use crate::ring::r64_q32::{q32_reduce64, q32_reduce128};
    let len = a_row.len().min(w_ntt.len());
    debug_assert!(len <= 4_000_000);
    let mut out = [0u32; 64];
    unsafe {
        let v527 = _mm512_set1_epi64(Q32_C as i64);
        let mask32 = _mm512_set1_epi64(0xFFFF_FFFF);
        let mut tmp = [0u64; 8];
        for s in 0..8 {
            let slot_off = s * 8;
            let mut acc = [_mm512_setzero_si512(); 8];
            for j in 0..len {
                let a_ptr = a_row.get_unchecked(j).as_ptr().add(slot_off);
                let b_ptr = w_ntt.get_unchecked(j).as_ptr().add(slot_off);
                let vb = _mm512_cvtepu32_epi64(_mm256_loadu_si256(b_ptr as *const __m256i));
                for i in 0..8 {
                    let p = _mm512_mul_epu32(_mm512_set1_epi64((*a_ptr.add(i)) as i64), vb);
                    let f = _mm512_add_epi64(
                        _mm512_and_si512(p, mask32),
                        _mm512_mul_epu32(_mm512_srli_epi64(p, 32), v527),
                    );
                    acc[i] = _mm512_add_epi64(acc[i], f);
                }
            }
            let mut conv = [0u128; 15];
            for i in 0..8 {
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc[i]);
                for k in 0..8 {
                    conv[i + k] += tmp[k] as u128;
                }
            }
            let w = slot_roots[s] as u64;
            for k in 0..7 {
                let lo_val = q32_reduce128(conv[k]) as u64;
                let hi_val = q32_reduce128(conv[k + 8]) as u64;
                out[slot_off + k] = q32_reduce64(lo_val + hi_val * w);
            }
            out[slot_off + 7] = q32_reduce128(conv[7]);
        }
    }
    out
}

/// 8-wide AVX-512IFMA `KestrelBin` verifier `a_bar` chunk contraction:
/// computes `out[c] = sum_{rho = r_lo..r_hi} a_polys[rho * kappa_s + k][c] * eq_r[rho]` over `F_{q^2}`
/// where `|a_polys| <= 9720` (`BIAS = 10240 -> u in [520, 19960] < 2^15`, `u * 32b < 2^47 < 2^52`).
/// Tiles `rho` in L2-resident 256-row blocks and accumulates 32 coefficients (4 ZMMs) in registers!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn avx512_ifma_s648_a_bar_chunk(
    a_polys: &[[i16; 648]],
    eq_r: &[Q64Ext],
    r_lo: usize,
    r_hi: usize,
    kappa_s: usize,
    k: usize,
    out: &mut [Q64Ext; 648],
) {
    use crate::field::q64::{q_add, q_mul, q_reduce128, q_sub};
    const BIAS: i64 = 10_240;
    const RHO_TILE: usize = 256;
    const MASK32: u64 = 0xFFFF_FFFF;

    out.fill(Q64Ext::ZERO);
    if r_lo >= r_hi {
        return;
    }

    unsafe {
        let v_bias = _mm512_set1_epi64(BIAS);
        let zero = _mm512_setzero_si512();
        let mut acc_c0 = [0u64; 648];
        let mut acc_c1 = [0u64; 648];
        let mut sum_eq = Q64Ext::ZERO;

        let mut e0_lo = [0u64; RHO_TILE];
        let mut e0_hi = [0u64; RHO_TILE];
        let mut e1_lo = [0u64; RHO_TILE];
        let mut e1_hi = [0u64; RHO_TILE];

        let mut r_base = r_lo;
        while r_base < r_hi {
            let r_len = RHO_TILE.min(r_hi - r_base);
            for t in 0..r_len {
                let e = *eq_r.get_unchecked(r_base + t);
                sum_eq = sum_eq.add(e);
                e0_lo[t] = e.c0 & MASK32;
                e0_hi[t] = e.c0 >> 32;
                e1_lo[t] = e.c1 & MASK32;
                e1_hi[t] = e.c1 >> 32;
            }

            // Sweep `c` in 20 × 32-coeff tiles (`640`) + 1 × 8-coeff tail (`648`)
            let mut c = 0usize;
            while c + 32 <= 648 {
                let mut l0 = [zero; 4];
                let mut h0 = [zero; 4];
                let mut l1 = [zero; 4];
                let mut h1 = [zero; 4];
                for t in 0..r_len {
                    let row_ptr = a_polys
                        .get_unchecked((r_base + t) * kappa_s + k)
                        .as_ptr()
                        .add(c);
                    let ve0l = _mm512_set1_epi64(e0_lo[t] as i64);
                    let ve0h = _mm512_set1_epi64(e0_hi[t] as i64);
                    let ve1l = _mm512_set1_epi64(e1_lo[t] as i64);
                    let ve1h = _mm512_set1_epi64(e1_hi[t] as i64);
                    for g in 0..4 {
                        let u = _mm512_add_epi64(
                            _mm512_cvtepi16_epi64(_mm_loadu_si128(
                                row_ptr.add(g * 8) as *const __m128i
                            )),
                            v_bias,
                        );
                        l0[g] = _mm512_madd52lo_epu64(l0[g], u, ve0l);
                        h0[g] = _mm512_madd52lo_epu64(h0[g], u, ve0h);
                        l1[g] = _mm512_madd52lo_epu64(l1[g], u, ve1l);
                        h1[g] = _mm512_madd52lo_epu64(h1[g], u, ve1h);
                    }
                }
                let mut t_l0 = [0u64; 8];
                let mut t_h0 = [0u64; 8];
                let mut t_l1 = [0u64; 8];
                let mut t_h1 = [0u64; 8];
                for g in 0..4 {
                    _mm512_storeu_si512(t_l0.as_mut_ptr() as *mut __m512i, l0[g]);
                    _mm512_storeu_si512(t_h0.as_mut_ptr() as *mut __m512i, h0[g]);
                    _mm512_storeu_si512(t_l1.as_mut_ptr() as *mut __m512i, l1[g]);
                    _mm512_storeu_si512(t_h1.as_mut_ptr() as *mut __m512i, h1[g]);
                    let base = c + g * 8;
                    for lane in 0..8 {
                        let v0 = (t_l0[lane] as u128) + ((t_h0[lane] as u128) << 32);
                        let v1 = (t_l1[lane] as u128) + ((t_h1[lane] as u128) << 32);
                        acc_c0[base + lane] = q_add(acc_c0[base + lane], q_reduce128(v0));
                        acc_c1[base + lane] = q_add(acc_c1[base + lane], q_reduce128(v1));
                    }
                }
                c += 32;
            }
            // Final 8 coefficients `640..648`
            {
                let mut l0 = zero;
                let mut h0 = zero;
                let mut l1 = zero;
                let mut h1 = zero;
                for t in 0..r_len {
                    let row_ptr = a_polys
                        .get_unchecked((r_base + t) * kappa_s + k)
                        .as_ptr()
                        .add(640);
                    let ve0l = _mm512_set1_epi64(e0_lo[t] as i64);
                    let ve0h = _mm512_set1_epi64(e0_hi[t] as i64);
                    let ve1l = _mm512_set1_epi64(e1_lo[t] as i64);
                    let ve1h = _mm512_set1_epi64(e1_hi[t] as i64);
                    let u = _mm512_add_epi64(
                        _mm512_cvtepi16_epi64(_mm_loadu_si128(row_ptr as *const __m128i)),
                        v_bias,
                    );
                    l0 = _mm512_madd52lo_epu64(l0, u, ve0l);
                    h0 = _mm512_madd52lo_epu64(h0, u, ve0h);
                    l1 = _mm512_madd52lo_epu64(l1, u, ve1l);
                    h1 = _mm512_madd52lo_epu64(h1, u, ve1h);
                }
                let mut t_l0 = [0u64; 8];
                let mut t_h0 = [0u64; 8];
                let mut t_l1 = [0u64; 8];
                let mut t_h1 = [0u64; 8];
                _mm512_storeu_si512(t_l0.as_mut_ptr() as *mut __m512i, l0);
                _mm512_storeu_si512(t_h0.as_mut_ptr() as *mut __m512i, h0);
                _mm512_storeu_si512(t_l1.as_mut_ptr() as *mut __m512i, l1);
                _mm512_storeu_si512(t_h1.as_mut_ptr() as *mut __m512i, h1);
                for lane in 0..8 {
                    let v0 = (t_l0[lane] as u128) + ((t_h0[lane] as u128) << 32);
                    let v1 = (t_l1[lane] as u128) + ((t_h1[lane] as u128) << 32);
                    acc_c0[640 + lane] = q_add(acc_c0[640 + lane], q_reduce128(v0));
                    acc_c1[640 + lane] = q_add(acc_c1[640 + lane], q_reduce128(v1));
                }
            }
            r_base += r_len;
        }

        let sub0 = q_mul(sum_eq.c0, BIAS as u64);
        let sub1 = q_mul(sum_eq.c1, BIAS as u64);
        for c in 0..648 {
            out[c] = Q64Ext {
                c0: q_sub(acc_c0[c], sub0),
                c1: q_sub(acc_c1[c], sub1),
            };
        }
    }
}
