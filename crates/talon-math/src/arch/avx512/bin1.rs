//! AVX-512F / AVX-512DQ / AVX-512IFMA kernels for:
//! 1. L1-resident `Bin1Proj256` verifier transpose-eval (`avx512_bin1_eval_block_dots_l1` & nibble)
//!    using 8-wide AVX-512 `mix64` hashing and 32 KiB 4-LUT half-passes.
//! 2. 8-lane Mersenne-$q_{32}$ (`2^31 - 1`) `Q32Ext8` batch accumulation (`avx512_acc_q32_ext8_poly`).
//! 3. 512-element Falcon `i16` dot product over `Q64Ext` via AVX-512IFMA (`Avx512FalconDotPlan`).
//! 4. 8-way parallel AVX-512 FIPS-202 SHAKE256 (`shake256_x8_32`, using `vpternlogq` + `vprolvq`).

#![allow(unused_unsafe)]

use std::arch::x86_64::*;

use crate::field::q64::{q_reduce128, Q64Ext};
use crate::ring::r64_q32::q32_from_i64;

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
            let cur =
                _mm512_add_epi64(_mm512_xor_si512(_mm512_mullo_epi64(vx, v_gold), v_k0), v_woff);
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
                let v1 =
                    _mm256_loadu_si256(l1.add(((wd >> 8) & 0xFF) as usize) as *const __m256i);
                let v2 =
                    _mm256_loadu_si256(l2.add(((wd >> 16) & 0xFF) as usize) as *const __m256i);
                let v3 =
                    _mm256_loadu_si256(l3.add(((wd >> 24) & 0xFF) as usize) as *const __m256i);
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
                let v4 =
                    _mm256_loadu_si256(l4.add(((wd >> 32) & 0xFF) as usize) as *const __m256i);
                let v5 =
                    _mm256_loadu_si256(l5.add(((wd >> 40) & 0xFF) as usize) as *const __m256i);
                let v6 =
                    _mm256_loadu_si256(l6.add(((wd >> 48) & 0xFF) as usize) as *const __m256i);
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
/// `Q32_P = 2^32 - 527`) into `acc[64][4][8]` using 8-wide AVX-512 `_mm512_mul_epu32` +
/// 1-step Crandall fold (`lo + 527 * hi < 2^41.1`, supporting `> 7M` polys in `u64` with zero overflow!).
#[target_feature(enable = "avx512f")]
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
        let v527 = _mm512_set1_epi64(527);
        for t in 0..lim {
            let row = *vals.get_unchecked(t);
            let acc_t = acc.get_unchecked_mut(t);
            for b in 0..4 {
                let vb = _mm512_set1_epi64(q32_from_i64(row[b]) as i64);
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
    0x0000_0000_0000_0001, 0x0000_0000_0000_8082, 0x8000_0000_0000_808a, 0x8000_0000_8000_8000,
    0x0000_0000_0000_808b, 0x0000_0000_8000_0001, 0x8000_0000_8000_8081, 0x8000_0000_0000_8009,
    0x0000_0000_0000_008a, 0x0000_0000_0000_0088, 0x0000_0000_8000_8009, 0x0000_0000_8000_000a,
    0x0000_0000_8000_808b, 0x8000_0000_0000_008b, 0x8000_0000_0000_8089, 0x8000_0000_0000_8003,
    0x8000_0000_0000_8002, 0x8000_0000_0000_0080, 0x0000_0000_0000_800a, 0x8000_0000_8000_000a,
    0x8000_0000_8000_8081, 0x8000_0000_0000_8080, 0x0000_0000_8000_0001, 0x8000_0000_8000_8008,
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
