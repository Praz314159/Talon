//! AVX-512BW 4-way fused LUT-NTT and Ajtai MAC kernels for `S648PrimeNtt`.

#![cfg(target_arch = "x86_64")]
#![allow(unused_unsafe)]

use super::embed::{pack_4_f2_162_to_s648_bytes_avx512, unpack_s648_bytes_to_4_f2_162_avx512};
use super::ntt::{S648PrimeNtt, S648RnsNtt};
use super::simd::I16x8;
use super::{S648_D, S648_N81};
use crate::field::f2_162::F2_162;
use std::arch::x86_64::*;

impl S648PrimeNtt {
    // =========================================================================
    // 512-bit AVX-512BW 4-Way Lockstep Kernel (32 signed `i16` lanes / register)
    // =========================================================================
    // Packs 4 independent 8-lane polynomials into the 4 × 128-bit lanes of `__m512i`
    // (`[poly0(8), poly1(8), poly2(8), poly3(8)]`), achieving 4x SIMD throughput with
    // ZERO cross-lane shuffles in all 4 radix-3 stages and 64 MACs / 6 ops via `madd_epi16`!

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn fqmul_avx512(a: __m512i, bm: __m512i, bp: __m512i, p_vec: __m512i) -> __m512i {
        unsafe {
            let t_hi = _mm512_mulhi_epi16(a, bm);
            let m = _mm512_mullo_epi16(a, bp);
            let u_hi = _mm512_mulhi_epi16(m, p_vec);
            _mm512_sub_epi16(t_hi, u_hi)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn barrett_avx512(
        a: __m512i,
        p_vec: __m512i,
        vbar_vec: __m512i,
        c512: __m512i,
    ) -> __m512i {
        unsafe {
            let t = _mm512_mulhi_epi16(a, vbar_vec);
            let q = _mm512_srai_epi16(_mm512_add_epi16(t, c512), 10);
            _mm512_sub_epi16(a, _mm512_mullo_epi16(q, p_vec))
        }
    }

    /// 3-instruction signed reduction `a - round(2*a / 2^15) * p` via `vpmulhrsw`:
    /// - For `p = 17497`, maps EVERY `a in [-32768, 32767]` to `|r| <= 10418` (`0.595 p`)!
    /// - For `p = 19441`, maps EVERY `|a| <= 22324` (`diff = t1 - t2`) to `|r| <= 11249`!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    pub(super) unsafe fn barrett_hrsw2_avx512(a: __m512i, p_vec: __m512i, c2: __m512i) -> __m512i {
        unsafe {
            let q = _mm512_mulhrs_epi16(a, c2);
            _mm512_sub_epi16(a, _mm512_mullo_epi16(q, p_vec))
        }
    }

    /// Direct pointer-based 4-way aligned LUT gather into one `__m512i` (zero bounds checks,
    /// allows LLVM to fold `v1`/`v3` directly into memory-operand `vinserti128`).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn pack4_lut_avx512(lut: *const I16x8, i0: u8, i1: u8, i2: u8, i3: u8) -> __m512i {
        unsafe {
            let v0 = _mm_load_si128(lut.add(i0 as usize) as *const __m128i);
            let v1 = _mm_load_si128(lut.add(i1 as usize) as *const __m128i);
            let v2 = _mm_load_si128(lut.add(i2 as usize) as *const __m128i);
            let v3 = _mm_load_si128(lut.add(i3 as usize) as *const __m128i);
            let lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
            let hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
            _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
        }
    }

    /// Center every slot of a `[__m512i; S648_N81]` via exact Barrett reduction before unpacking.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn barrett_slice_avx512(&self, buf: &mut [__m512i; S648_N81]) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            for i in 0..S648_N81 {
                buf[i] = Self::barrett_avx512(buf[i], p_vec, vbar_vec, c512);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn bcast_i16x8_avx512(v: I16x8) -> __m512i {
        unsafe {
            let v128 = _mm_loadu_si128(v.0.as_ptr() as *const __m128i);
            _mm512_broadcast_i32x4(v128)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn unpack4_i16x8_avx512(v: __m512i) -> [I16x8; 4] {
        unsafe {
            let mut raw = [0i16; 32];
            _mm512_storeu_si512(raw.as_mut_ptr() as *mut __m512i, v);
            let mut out = [I16x8::default(); 4];
            for lane in 0..4 {
                let mut a = [0i16; 8];
                a.copy_from_slice(&raw[lane * 8..(lane + 1) * 8]);
                out[lane] = I16x8(a);
            }
            out
        }
    }

    /// 5-instruction 16-bit Montgomery reduction (`acc_lo/hi: 32 × i32 -> 32 × i16`, ZERO `vpmulld`s!):
    /// Extracts low 16-bit halves `L` and high 16-bit halves `H = acc >> 16` via `vpermi2w` in the
    /// exact `_mm512_packs_epi32` lane order, then computes `H - mulhi_epi16(mullo_epi16(L, pinv16), p16)`.
    /// Exact for every signed `acc` where `|H - mulhi| <= 32767` (proven `<= 28866` for all 3 primes!).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn mont_reduce_pair_avx512(
        acc_lo: __m512i,
        acc_hi: __m512i,
        p16: __m512i,
        pinv16: __m512i,
        idx_l: __m512i,
        idx_h: __m512i,
    ) -> __m512i {
        unsafe {
            let l = _mm512_permutex2var_epi16(acc_lo, idx_l, acc_hi);
            let h = _mm512_permutex2var_epi16(acc_lo, idx_h, acc_hi);
            let m = _mm512_mullo_epi16(l, pinv16);
            let t = _mm512_mulhi_epi16(m, p16);
            _mm512_sub_epi16(h, t)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[inline]
    unsafe fn mont_pair_indices_avx512() -> (__m512i, __m512i) {
        const IDX_L: [i16; 32] = [
            0, 2, 4, 6, 32, 34, 36, 38, 8, 10, 12, 14, 40, 42, 44, 46, 16, 18, 20, 22, 48, 50, 52,
            54, 24, 26, 28, 30, 56, 58, 60, 62,
        ];
        const IDX_H: [i16; 32] = [
            1, 3, 5, 7, 33, 35, 37, 39, 9, 11, 13, 15, 41, 43, 45, 47, 17, 19, 21, 23, 49, 51, 53,
            55, 25, 27, 29, 31, 57, 59, 61, 63,
        ];
        unsafe {
            (
                _mm512_loadu_si512(IDX_L.as_ptr() as *const __m512i),
                _mm512_loadu_si512(IDX_H.as_ptr() as *const __m512i),
            )
        }
    }

    /// **Ultra-optimized 4-way lockstep binary forward NTT (lazy Stage-3 output)** over AVX-512:
    /// - Fuses Levels 0–2 LUT loads directly with Stage 0 (`lut8`, `lut8_1`, `lut8_2`), eliminating
    ///   54 `fqmul`s (216 vector ops) and 162 stack load/stores per 4-way NTT!
    /// - Fully unrolled compile-time Stages 1 (`3x9`), 2 (`9x3`), 3 (`27x1`) with zero `Vec` indirection.
    /// - Prime-specialized lazy Barrett schedule with proven zero `i16` overflow:
    ///   - `p = 9721`:  **27 Barretts total** (ONLY `x0` in Stage 2; `|out| <= 31197`)!
    ///   - `p = 17497`: **243 3-insn `vpmulhrsw` Barretts** (0 in Stage 3; `|out| <= 32013`)!
    ///   - `p = 19441`: **243 exact Barretts + 81 3-insn `vpmulhrsw` mid-Barretts** (0 in Stage 0 mid, 0 in Stage 3 out; `|out| <= 32272`)!
    ///
    /// Safe to feed directly into 4-row / 4-col paired `madd_epi16` MACs (max `|acc - m*p| <= 1.88e9 < 2^31`)!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn forward_bin_bytes_4way_lazy_avx512(
        &self,
        b0: &[u8; S648_N81],
        b1: &[u8; S648_N81],
        b2: &[u8; S648_N81],
        b3: &[u8; S648_N81],
        buf: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);
            let w3_m = Self::bcast_i16x8_avx512(self.w3.mont);
            let w3_p = Self::bcast_i16x8_avx512(self.w3.pinv);
            let l0_ptr = self.lut8.as_ptr();
            let l1_ptr = self.lut8_1.as_ptr();
            let l2_ptr = self.lut8_2.as_ptr();

            if self.p == 17497 {
                // Stage 0 fused with lut8 / lut8_1 / lut8_2 (step = 27, 1 block): 0 a1/a2 fqmuls!
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                        p_vec,
                        c2,
                    );
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                        p_vec,
                        c2,
                    );
                    let y2 = Self::barrett_hrsw2_avx512(
                        _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                        p_vec,
                        c2,
                    );
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1 (step = 9, 3 blocks): 3-insn fast Barretts
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            c2,
                        );
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            c2,
                        );
                        let y2 = Self::barrett_hrsw2_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            c2,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2 (step = 3, 9 blocks): 3-insn fast Barretts
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            c2,
                        );
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            c2,
                        );
                        let y2 = Self::barrett_hrsw2_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            c2,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3 (step = 1, 27 blocks): ZERO output Barretts! (|y| <= 32013)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            } else if self.p == 9721 {
                // Stage 0 fused: ZERO Barretts! (|y| <= 15717)
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1: ZERO Barretts! (|y| <= 27771)
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                        let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2: ONLY 1 exact Barrett on `x0`! (27 Barretts total in entire NTT! |y| <= 18701)
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 =
                            Self::barrett_avx512(*buf.get_unchecked(i0), p_vec, vbar_vec, c512);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                        let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                        let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                        let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3: ZERO Barretts! (|y| <= 31197)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            } else {
                // p = 19441:
                // Stage 0 fused: ZERO mid-Barrett! (|x0|,|t1|,|t2| <= 9720 -> |y_raw| <= 32035)
                for j in 0..27 {
                    let i1 = j + 27;
                    let i2 = j + 54;
                    let x0 = Self::pack4_lut_avx512(
                        l0_ptr,
                        *b0.get_unchecked(j),
                        *b1.get_unchecked(j),
                        *b2.get_unchecked(j),
                        *b3.get_unchecked(j),
                    );
                    let t1 = Self::pack4_lut_avx512(
                        l1_ptr,
                        *b0.get_unchecked(i1),
                        *b1.get_unchecked(i1),
                        *b2.get_unchecked(i1),
                        *b3.get_unchecked(i1),
                    );
                    let t2 = Self::pack4_lut_avx512(
                        l2_ptr,
                        *b0.get_unchecked(i2),
                        *b1.get_unchecked(i2),
                        *b2.get_unchecked(i2),
                        *b3.get_unchecked(i2),
                    );
                    let y0 = Self::barrett_avx512(
                        _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    let d = Self::fqmul_avx512(_mm512_sub_epi16(t1, t2), w3_m, w3_p, p_vec);
                    let y1 = Self::barrett_avx512(
                        _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    let y2 = Self::barrett_avx512(
                        _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    *buf.get_unchecked_mut(j) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
                // Stage 1: 3-insn fast mid-Barrett on `t1 - t2` + exact output Barretts
                for blk in 0..3 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s1_a2[blk].pinv);
                    let base = blk * 27;
                    for j in 0..9 {
                        let i0 = base + j;
                        let i1 = i0 + 9;
                        let i2 = i0 + 18;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                        let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let y2 = Self::barrett_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 2: 3-insn fast mid-Barrett + exact output Barretts
                for blk in 0..9 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s2_a2[blk].pinv);
                    let base = blk * 9;
                    for j in 0..3 {
                        let i0 = base + j;
                        let i1 = i0 + 3;
                        let i2 = i0 + 6;
                        let x0 = *buf.get_unchecked(i0);
                        let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                        let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                        let y0 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                        let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                        let y1 = Self::barrett_avx512(
                            _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        let y2 = Self::barrett_avx512(
                            _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                        *buf.get_unchecked_mut(i0) = y0;
                        *buf.get_unchecked_mut(i1) = y1;
                        *buf.get_unchecked_mut(i2) = y2;
                    }
                }
                // Stage 3: 3-insn fast mid-Barrett + ZERO output Barretts! (|y| <= 32272)
                for blk in 0..27 {
                    let a1_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].mont);
                    let a1_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a1[blk].pinv);
                    let a2_m = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].mont);
                    let a2_p = Self::bcast_i16x8_avx512(self.r3_fwd_s3_a2[blk].pinv);
                    let i0 = blk * 3;
                    let i1 = i0 + 1;
                    let i2 = i0 + 2;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 = Self::fqmul_avx512(*buf.get_unchecked(i1), a1_m, a1_p, p_vec);
                    let t2 = Self::fqmul_avx512(*buf.get_unchecked(i2), a2_m, a2_p, p_vec);
                    let y0 = _mm512_add_epi16(_mm512_add_epi16(x0, t1), t2);
                    let diff = Self::barrett_hrsw2_avx512(_mm512_sub_epi16(t1, t2), p_vec, c2);
                    let d = Self::fqmul_avx512(diff, w3_m, w3_p, p_vec);
                    let y1 = _mm512_add_epi16(_mm512_sub_epi16(x0, t2), d);
                    let y2 = _mm512_sub_epi16(_mm512_sub_epi16(x0, t1), d);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            }
        }
    }

    /// 4-way lockstep binary forward NTT over AVX-512 with centered `[-p/2, p/2]` output.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn forward_bin_bytes_4way_avx512(
        &self,
        b0: &[u8; S648_N81],
        b1: &[u8; S648_N81],
        b2: &[u8; S648_N81],
        b3: &[u8; S648_N81],
        buf: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            self.forward_bin_bytes_4way_lazy_avx512(b0, b1, b2, b3, buf);
            self.barrett_slice_avx512(buf);
        }
    }

    /// L1d-resident 4-row × 4-col paired `madd_epi16` Ajtai MAC (`kappa_S = 2`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_4rows_4cols_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 4],
        dst0: &mut [__m512i; S648_N81],
        dst1: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);

            let a0_0 = &a_slice[rho_blk * 2];
            let a0_1 = &a_slice[(rho_blk + 1) * 2];
            let a0_2 = &a_slice[(rho_blk + 2) * 2];
            let a0_3 = &a_slice[(rho_blk + 3) * 2];
            let a1_0 = &a_slice[rho_blk * 2 + 1];
            let a1_1 = &a_slice[(rho_blk + 1) * 2 + 1];
            let a1_2 = &a_slice[(rho_blk + 2) * 2 + 1];
            let a1_3 = &a_slice[(rho_blk + 3) * 2 + 1];

            for i in 0..S648_N81 {
                let wr0 = *w_rows[0].get_unchecked(i);
                let wr1 = *w_rows[1].get_unchecked(i);
                let w01_lo = _mm512_unpacklo_epi16(wr0, wr1);
                let w01_hi = _mm512_unpackhi_epi16(wr0, wr1);

                let wr2 = *w_rows[2].get_unchecked(i);
                let wr3 = *w_rows[3].get_unchecked(i);
                let w23_lo = _mm512_unpacklo_epi16(wr2, wr3);
                let w23_hi = _mm512_unpackhi_epi16(wr2, wr3);

                let a0r0 = Self::bcast_i16x8_avx512(*a0_0.get_unchecked(i));
                let a0r1 = Self::bcast_i16x8_avx512(*a0_1.get_unchecked(i));
                let a0r2 = Self::bcast_i16x8_avx512(*a0_2.get_unchecked(i));
                let a0r3 = Self::bcast_i16x8_avx512(*a0_3.get_unchecked(i));
                let acc0_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a0r0, a0r1), w01_lo),
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a0r2, a0r3), w23_lo),
                );
                let acc0_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a0r0, a0r1), w01_hi),
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a0r2, a0r3), w23_hi),
                );

                let a1r0 = Self::bcast_i16x8_avx512(*a1_0.get_unchecked(i));
                let a1r1 = Self::bcast_i16x8_avx512(*a1_1.get_unchecked(i));
                let a1r2 = Self::bcast_i16x8_avx512(*a1_2.get_unchecked(i));
                let a1r3 = Self::bcast_i16x8_avx512(*a1_3.get_unchecked(i));
                let acc1_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a1r0, a1r1), w01_lo),
                    _mm512_madd_epi16(_mm512_unpacklo_epi16(a1r2, a1r3), w23_lo),
                );
                let acc1_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a1r0, a1r1), w01_hi),
                    _mm512_madd_epi16(_mm512_unpackhi_epi16(a1r2, a1r3), w23_hi),
                );

                let m0 =
                    Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p_vec, pinv16, idx_l, idx_h);
                let m1 =
                    Self::mont_reduce_pair_avx512(acc1_lo, acc1_hi, p_vec, pinv16, idx_l, idx_h);
                if self.p == 9721 {
                    // |m0| <= 14116, |dst| <= 4861 -> |dst + m0| <= 18977 < 32767 (0 first Barrett!)
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), m0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    *dst1.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst1.get_unchecked(i), m1),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                } else if self.p == 17497 {
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    let red1 = Self::barrett_hrsw2_avx512(m1, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        c2,
                    );
                    *dst1.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst1.get_unchecked(i), red1),
                        p_vec,
                        c2,
                    );
                } else {
                    // p = 19441: 3-insn hrsw2 maps |m| <= 28866 to |red| <= 14305; + |dst|<=9721 < 24026!
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    let red1 = Self::barrett_hrsw2_avx512(m1, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                    *dst1.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst1.get_unchecked(i), red1),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                }
            }
        }
    }

    /// L1d-resident 4-row × 4-col paired `madd_epi16` Ajtai MAC (`kappa_S = 1`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_4rows_4cols_rank1_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 4],
        dst0: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);

            let a0_0 = &a_slice[rho_blk];
            let a0_1 = &a_slice[rho_blk + 1];
            let a0_2 = &a_slice[rho_blk + 2];
            let a0_3 = &a_slice[rho_blk + 3];

            for i in 0..S648_N81 {
                let wr0 = *w_rows[0].get_unchecked(i);
                let wr1 = *w_rows[1].get_unchecked(i);
                let wr2 = *w_rows[2].get_unchecked(i);
                let wr3 = *w_rows[3].get_unchecked(i);

                let a0r0 = Self::bcast_i16x8_avx512(*a0_0.get_unchecked(i));
                let a0r1 = Self::bcast_i16x8_avx512(*a0_1.get_unchecked(i));
                let a0r2 = Self::bcast_i16x8_avx512(*a0_2.get_unchecked(i));
                let a0r3 = Self::bcast_i16x8_avx512(*a0_3.get_unchecked(i));

                let acc0_lo = _mm512_add_epi32(
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(a0r0, a0r1),
                        _mm512_unpacklo_epi16(wr0, wr1),
                    ),
                    _mm512_madd_epi16(
                        _mm512_unpacklo_epi16(a0r2, a0r3),
                        _mm512_unpacklo_epi16(wr2, wr3),
                    ),
                );
                let acc0_hi = _mm512_add_epi32(
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(a0r0, a0r1),
                        _mm512_unpackhi_epi16(wr0, wr1),
                    ),
                    _mm512_madd_epi16(
                        _mm512_unpackhi_epi16(a0r2, a0r3),
                        _mm512_unpackhi_epi16(wr2, wr3),
                    ),
                );

                let m0 =
                    Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p_vec, pinv16, idx_l, idx_h);
                if self.p == 9721 {
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), m0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                } else if self.p == 17497 {
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        c2,
                    );
                } else {
                    let red0 = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                    *dst0.get_unchecked_mut(i) = Self::barrett_avx512(
                        _mm512_add_epi16(*dst0.get_unchecked(i), red0),
                        p_vec,
                        vbar_vec,
                        c512,
                    );
                }
            }
        }
    }

    /// L1d-resident `n_c <= 4` columns × 4 rows fold MAC (`p = 17497`), safe with lazy Stage-3 NTT outputs!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fold_mac_4cols_4rows_avx512(
        &self,
        c_ntts: &[[I16x8; S648_N81]],
        w_cols: &[[__m512i; S648_N81]],
        dst: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let n_c = c_ntts.len();
            debug_assert_eq!(n_c, w_cols.len());
            debug_assert!(n_c <= 4);
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);
            let c2 = _mm512_set1_epi16(2);

            if n_c == 4 {
                let c0_s = &c_ntts[0];
                let c1_s = &c_ntts[1];
                let c2_s = &c_ntts[2];
                let c3_s = &c_ntts[3];
                let w0_s = &w_cols[0];
                let w1_s = &w_cols[1];
                let w2_s = &w_cols[2];
                let w3_s = &w_cols[3];
                for i in 0..S648_N81 {
                    let c0 = Self::bcast_i16x8_avx512(*c0_s.get_unchecked(i));
                    let c1 = Self::bcast_i16x8_avx512(*c1_s.get_unchecked(i));
                    let c2v = Self::bcast_i16x8_avx512(*c2_s.get_unchecked(i));
                    let c3 = Self::bcast_i16x8_avx512(*c3_s.get_unchecked(i));
                    let w0 = *w0_s.get_unchecked(i);
                    let w1 = *w1_s.get_unchecked(i);
                    let w2 = *w2_s.get_unchecked(i);
                    let w3 = *w3_s.get_unchecked(i);
                    let acc_lo = _mm512_add_epi32(
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c0, c1),
                            _mm512_unpacklo_epi16(w0, w1),
                        ),
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c2v, c3),
                            _mm512_unpacklo_epi16(w2, w3),
                        ),
                    );
                    let acc_hi = _mm512_add_epi32(
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c0, c1),
                            _mm512_unpackhi_epi16(w0, w1),
                        ),
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c2v, c3),
                            _mm512_unpackhi_epi16(w2, w3),
                        ),
                    );
                    let m0 =
                        Self::mont_reduce_pair_avx512(acc_lo, acc_hi, p_vec, pinv16, idx_l, idx_h);
                    if self.p == 9721 {
                        *dst.get_unchecked_mut(i) = Self::barrett_avx512(
                            _mm512_add_epi16(*dst.get_unchecked(i), m0),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                    } else if self.p == 17497 {
                        let red = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                        *dst.get_unchecked_mut(i) = Self::barrett_hrsw2_avx512(
                            _mm512_add_epi16(*dst.get_unchecked(i), red),
                            p_vec,
                            c2,
                        );
                    } else {
                        let red = Self::barrett_hrsw2_avx512(m0, p_vec, c2);
                        *dst.get_unchecked_mut(i) = Self::barrett_avx512(
                            _mm512_add_epi16(*dst.get_unchecked(i), red),
                            p_vec,
                            vbar_vec,
                            c512,
                        );
                    }
                }
            } else {
                self.fold_mac_cols_4rows_avx512(c_ntts, w_cols, dst);
            }
        }
    }

    /// AVX-512 paired-row `madd_epi16` Ajtai MAC across 8 rows and 4 columns simultaneously!
    /// Accumulates `dst0 += sum_{r=0..8} a_slice[(rho_blk+r)*2] * w_rows[r]` and
    /// `dst1 += sum_{r=0..8} a_slice[(rho_blk+r)*2+1] * w_rows[r]` with Montgomery reduction once per 8 rows.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_8rows_4cols_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 8],
        dst0: &mut [__m512i; S648_N81],
        dst1: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);

            let a0 = [
                &a_slice[(rho_blk) * 2],
                &a_slice[(rho_blk + 1) * 2],
                &a_slice[(rho_blk + 2) * 2],
                &a_slice[(rho_blk + 3) * 2],
                &a_slice[(rho_blk + 4) * 2],
                &a_slice[(rho_blk + 5) * 2],
                &a_slice[(rho_blk + 6) * 2],
                &a_slice[(rho_blk + 7) * 2],
            ];
            let a1 = [
                &a_slice[(rho_blk) * 2 + 1],
                &a_slice[(rho_blk + 1) * 2 + 1],
                &a_slice[(rho_blk + 2) * 2 + 1],
                &a_slice[(rho_blk + 3) * 2 + 1],
                &a_slice[(rho_blk + 4) * 2 + 1],
                &a_slice[(rho_blk + 5) * 2 + 1],
                &a_slice[(rho_blk + 6) * 2 + 1],
                &a_slice[(rho_blk + 7) * 2 + 1],
            ];

            for i in 0..S648_N81 {
                let mut acc0_lo = _mm512_setzero_si512();
                let mut acc0_hi = _mm512_setzero_si512();
                let mut acc1_lo = _mm512_setzero_si512();
                let mut acc1_hi = _mm512_setzero_si512();

                for pair in 0..4 {
                    let r0 = pair * 2;
                    let r1 = r0 + 1;
                    let wr0 = w_rows[r0][i];
                    let wr1 = w_rows[r1][i];
                    let w_lo = _mm512_unpacklo_epi16(wr0, wr1);
                    let w_hi = _mm512_unpackhi_epi16(wr0, wr1);

                    let a0_r0 = Self::bcast_i16x8_avx512(a0[r0][i]);
                    let a0_r1 = Self::bcast_i16x8_avx512(a0[r1][i]);
                    acc0_lo = _mm512_add_epi32(
                        acc0_lo,
                        _mm512_madd_epi16(_mm512_unpacklo_epi16(a0_r0, a0_r1), w_lo),
                    );
                    acc0_hi = _mm512_add_epi32(
                        acc0_hi,
                        _mm512_madd_epi16(_mm512_unpackhi_epi16(a0_r0, a0_r1), w_hi),
                    );

                    let a1_r0 = Self::bcast_i16x8_avx512(a1[r0][i]);
                    let a1_r1 = Self::bcast_i16x8_avx512(a1[r1][i]);
                    acc1_lo = _mm512_add_epi32(
                        acc1_lo,
                        _mm512_madd_epi16(_mm512_unpacklo_epi16(a1_r0, a1_r1), w_lo),
                    );
                    acc1_hi = _mm512_add_epi32(
                        acc1_hi,
                        _mm512_madd_epi16(_mm512_unpackhi_epi16(a1_r0, a1_r1), w_hi),
                    );
                }

                let red0 = Self::barrett_avx512(
                    Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p_vec, pinv16, idx_l, idx_h),
                    p_vec,
                    vbar_vec,
                    c512,
                );
                let red1 = Self::barrett_avx512(
                    Self::mont_reduce_pair_avx512(acc1_lo, acc1_hi, p_vec, pinv16, idx_l, idx_h),
                    p_vec,
                    vbar_vec,
                    c512,
                );
                dst0[i] =
                    Self::barrett_avx512(_mm512_add_epi16(dst0[i], red0), p_vec, vbar_vec, c512);
                dst1[i] =
                    Self::barrett_avx512(_mm512_add_epi16(dst1[i], red1), p_vec, vbar_vec, c512);
            }
        }
    }

    /// AVX-512 paired-row `madd_epi16` Ajtai MAC for rank-1 (`kappa_S = 1`) across 8 rows and 4 columns!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn ajtai_mac_8rows_4cols_rank1_avx512(
        &self,
        a_slice: &[[I16x8; S648_N81]],
        rho_blk: usize,
        w_rows: &[[__m512i; S648_N81]; 8],
        dst0: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);

            let a0 = [
                &a_slice[rho_blk],
                &a_slice[rho_blk + 1],
                &a_slice[rho_blk + 2],
                &a_slice[rho_blk + 3],
                &a_slice[rho_blk + 4],
                &a_slice[rho_blk + 5],
                &a_slice[rho_blk + 6],
                &a_slice[rho_blk + 7],
            ];

            for i in 0..S648_N81 {
                let mut acc0_lo = _mm512_setzero_si512();
                let mut acc0_hi = _mm512_setzero_si512();

                for pair in 0..4 {
                    let r0 = pair * 2;
                    let r1 = r0 + 1;
                    let wr0 = w_rows[r0][i];
                    let wr1 = w_rows[r1][i];
                    let w_lo = _mm512_unpacklo_epi16(wr0, wr1);
                    let w_hi = _mm512_unpackhi_epi16(wr0, wr1);

                    let a0_r0 = Self::bcast_i16x8_avx512(a0[r0][i]);
                    let a0_r1 = Self::bcast_i16x8_avx512(a0[r1][i]);
                    acc0_lo = _mm512_add_epi32(
                        acc0_lo,
                        _mm512_madd_epi16(_mm512_unpacklo_epi16(a0_r0, a0_r1), w_lo),
                    );
                    acc0_hi = _mm512_add_epi32(
                        acc0_hi,
                        _mm512_madd_epi16(_mm512_unpackhi_epi16(a0_r0, a0_r1), w_hi),
                    );
                }

                let red0 = Self::barrett_avx512(
                    Self::mont_reduce_pair_avx512(acc0_lo, acc0_hi, p_vec, pinv16, idx_l, idx_h),
                    p_vec,
                    vbar_vec,
                    c512,
                );
                dst0[i] =
                    Self::barrett_avx512(_mm512_add_epi16(dst0[i], red0), p_vec, vbar_vec, c512);
            }
        }
    }

    /// AVX-512 paired-column `madd_epi16` fold MAC across `n_c <= 8` columns and 4 rows simultaneously!
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub unsafe fn fold_mac_cols_4rows_avx512(
        &self,
        c_ntts: &[[I16x8; S648_N81]],
        w_cols: &[[__m512i; S648_N81]],
        dst: &mut [__m512i; S648_N81],
    ) {
        unsafe {
            let n_c = c_ntts.len();
            debug_assert_eq!(n_c, w_cols.len());
            debug_assert!(n_c <= 8);
            let p_vec = _mm512_set1_epi16(self.p);
            let pinv16 = _mm512_set1_epi16(self.pinv_scalar);
            let (idx_l, idx_h) = Self::mont_pair_indices_avx512();
            let vbar_vec = _mm512_set1_epi16(self.vbar_vec.0[0]);
            let c512 = _mm512_set1_epi16(512);

            let pairs = n_c / 2;
            let rem = n_c & 1;

            for i in 0..S648_N81 {
                let mut acc_lo = _mm512_setzero_si512();
                let mut acc_hi = _mm512_setzero_si512();

                for p in 0..pairs {
                    let c0 = Self::bcast_i16x8_avx512(c_ntts[2 * p][i]);
                    let c1 = Self::bcast_i16x8_avx512(c_ntts[2 * p + 1][i]);
                    let w0 = w_cols[2 * p][i];
                    let w1 = w_cols[2 * p + 1][i];
                    acc_lo = _mm512_add_epi32(
                        acc_lo,
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c0, c1),
                            _mm512_unpacklo_epi16(w0, w1),
                        ),
                    );
                    acc_hi = _mm512_add_epi32(
                        acc_hi,
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c0, c1),
                            _mm512_unpackhi_epi16(w0, w1),
                        ),
                    );
                }
                if rem == 1 {
                    let z = _mm512_setzero_si512();
                    let c0 = Self::bcast_i16x8_avx512(c_ntts[n_c - 1][i]);
                    let w0 = w_cols[n_c - 1][i];
                    acc_lo = _mm512_add_epi32(
                        acc_lo,
                        _mm512_madd_epi16(
                            _mm512_unpacklo_epi16(c0, z),
                            _mm512_unpacklo_epi16(w0, z),
                        ),
                    );
                    acc_hi = _mm512_add_epi32(
                        acc_hi,
                        _mm512_madd_epi16(
                            _mm512_unpackhi_epi16(c0, z),
                            _mm512_unpackhi_epi16(w0, z),
                        ),
                    );
                }

                let red = Self::barrett_avx512(
                    Self::mont_reduce_pair_avx512(acc_lo, acc_hi, p_vec, pinv16, idx_l, idx_h),
                    p_vec,
                    vbar_vec,
                    c512,
                );
                dst[i] = Self::barrett_avx512(_mm512_add_epi16(dst[i], red), p_vec, vbar_vec, c512);
            }
        }
    }
}

/// 4-way 512-bit `vpclmulqdq` deferred-reduction column evaluation over $\F_{2^{162}}$:
/// evaluates all 4 Karatsuba products in parallel per `bytes` block, XOR-accumulates unreduced
/// 324-bit limbs across the entire column, and calls `F2_162::reduce_324` ONCE!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2,vpclmulqdq")]
unsafe fn s648_z1_col_packed_vpclmul_avx512(col: &[[u8; S648_N81]], eq: &[F2_162]) -> F2_162 {
    unsafe {
        debug_assert!(eq.len() >= col.len() * 4);
        let mut acc_p0 = _mm512_setzero_si512();
        let mut acc_p1 = _mm512_setzero_si512();
        let mut acc_p2 = _mm512_setzero_si512();
        let mut acc_p01 = _mm512_setzero_si512();
        let mut acc_p02 = _mm512_setzero_si512();
        let mut acc_p12 = _mm512_setzero_si512();

        for (rho, bytes) in col.iter().enumerate() {
            let q = unpack_s648_bytes_to_4_f2_162_avx512(bytes);
            let base = rho * 4;
            let e0 = *eq.get_unchecked(base);
            let e1 = *eq.get_unchecked(base + 1);
            let e2 = *eq.get_unchecked(base + 2);
            let e3 = *eq.get_unchecked(base + 3);

            let va01 = _mm512_setr_epi64(
                q[0].w[0] as i64,
                q[0].w[1] as i64,
                q[1].w[0] as i64,
                q[1].w[1] as i64,
                q[2].w[0] as i64,
                q[2].w[1] as i64,
                q[3].w[0] as i64,
                q[3].w[1] as i64,
            );
            let vb01 = _mm512_setr_epi64(
                e0.w[0] as i64,
                e0.w[1] as i64,
                e1.w[0] as i64,
                e1.w[1] as i64,
                e2.w[0] as i64,
                e2.w[1] as i64,
                e3.w[0] as i64,
                e3.w[1] as i64,
            );
            let va_x = _mm512_setr_epi64(
                (q[0].w[0] ^ q[0].w[1]) as i64,
                (q[0].w[0] ^ q[0].w[2]) as i64,
                (q[1].w[0] ^ q[1].w[1]) as i64,
                (q[1].w[0] ^ q[1].w[2]) as i64,
                (q[2].w[0] ^ q[2].w[1]) as i64,
                (q[2].w[0] ^ q[2].w[2]) as i64,
                (q[3].w[0] ^ q[3].w[1]) as i64,
                (q[3].w[0] ^ q[3].w[2]) as i64,
            );
            let vb_x = _mm512_setr_epi64(
                (e0.w[0] ^ e0.w[1]) as i64,
                (e0.w[0] ^ e0.w[2]) as i64,
                (e1.w[0] ^ e1.w[1]) as i64,
                (e1.w[0] ^ e1.w[2]) as i64,
                (e2.w[0] ^ e2.w[1]) as i64,
                (e2.w[0] ^ e2.w[2]) as i64,
                (e3.w[0] ^ e3.w[1]) as i64,
                (e3.w[0] ^ e3.w[2]) as i64,
            );
            let va_t = _mm512_setr_epi64(
                q[0].w[2] as i64,
                (q[0].w[1] ^ q[0].w[2]) as i64,
                q[1].w[2] as i64,
                (q[1].w[1] ^ q[1].w[2]) as i64,
                q[2].w[2] as i64,
                (q[2].w[1] ^ q[2].w[2]) as i64,
                q[3].w[2] as i64,
                (q[3].w[1] ^ q[3].w[2]) as i64,
            );
            let vb_t = _mm512_setr_epi64(
                e0.w[2] as i64,
                (e0.w[1] ^ e0.w[2]) as i64,
                e1.w[2] as i64,
                (e1.w[1] ^ e1.w[2]) as i64,
                e2.w[2] as i64,
                (e2.w[1] ^ e2.w[2]) as i64,
                e3.w[2] as i64,
                (e3.w[1] ^ e3.w[2]) as i64,
            );

            acc_p0 = _mm512_xor_si512(acc_p0, _mm512_clmulepi64_epi128::<0x00>(va01, vb01));
            acc_p1 = _mm512_xor_si512(acc_p1, _mm512_clmulepi64_epi128::<0x11>(va01, vb01));
            acc_p01 = _mm512_xor_si512(acc_p01, _mm512_clmulepi64_epi128::<0x00>(va_x, vb_x));
            acc_p02 = _mm512_xor_si512(acc_p02, _mm512_clmulepi64_epi128::<0x11>(va_x, vb_x));
            acc_p2 = _mm512_xor_si512(acc_p2, _mm512_clmulepi64_epi128::<0x00>(va_t, vb_t));
            acc_p12 = _mm512_xor_si512(acc_p12, _mm512_clmulepi64_epi128::<0x11>(va_t, vb_t));
        }

        #[inline]
        #[target_feature(enable = "avx512f")]
        unsafe fn hxor128(v: __m512i) -> u128 {
            unsafe {
                let mut lanes = [0u64; 8];
                _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v);
                let lo = lanes[0] ^ lanes[2] ^ lanes[4] ^ lanes[6];
                let hi = lanes[1] ^ lanes[3] ^ lanes[5] ^ lanes[7];
                (lo as u128) | ((hi as u128) << 64)
            }
        }

        let p0 = hxor128(acc_p0);
        let p1 = hxor128(acc_p1);
        let p2 = hxor128(acc_p2);
        let p01 = hxor128(acc_p01) ^ p0 ^ p1;
        let p02 = hxor128(acc_p02) ^ p0 ^ p2;
        let p12 = hxor128(acc_p12) ^ p1 ^ p2;

        let mid2 = p1 ^ p02;
        let c0 = p0 as u64;
        let c1 = ((p0 >> 64) as u64) ^ (p01 as u64);
        let c2 = ((p01 >> 64) as u64) ^ (mid2 as u64);
        let c3 = ((mid2 >> 64) as u64) ^ (p12 as u64);
        let c4 = ((p12 >> 64) as u64) ^ (p2 as u64);
        let c5 = (p2 >> 64) as u64;
        F2_162::reduce_324([c0, c1, c2, c3, c4, c5])
    }
}

/// Evaluate a packed `S648` column against `eq` over $\F_{2^{162}}$ using AVX-512BW unpacking
/// and 4-way 512-bit `vpclmulqdq` deferred-reduce when supported.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
pub unsafe fn s648_z1_col_packed_avx512(col: &[[u8; S648_N81]], eq: &[F2_162]) -> F2_162 {
    if std::arch::is_x86_feature_detected!("vpclmulqdq") {
        return unsafe { s648_z1_col_packed_vpclmul_avx512(col, eq) };
    }
    let mut acc = F2_162::ZERO;
    for (rho, bytes) in col.iter().enumerate() {
        let q = unsafe { unpack_s648_bytes_to_4_f2_162_avx512(bytes) };
        let base = rho * 4;
        for u in 0..4 {
            if !q[u].is_zero() {
                acc = acc.add(q[u].mul(eq[base + u]));
            }
        }
    }
    acc
}

/// Commit up to 32 columns (`n_cols <= 32`, multiple of 4) of `F2_162` witness entries over `S648`
/// via L1d-resident 4-way AVX-512BW LUT-NTT (`a_slice` reused across all `n_quads`!).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
pub unsafe fn s648_commit_col_block_f2_avx512<const KAPPA_S: usize, const NP: usize>(
    rns: &S648RnsNtt,
    p_idx: [usize; NP],
    ntt_mont: &[Vec<[I16x8; S648_N81]>; NP],
    w1: &[F2_162],
    r_s: usize,
    j_start: usize,
    n_cols: usize,
) -> Vec<[[[i16; S648_D]; KAPPA_S]; NP]> {
    unsafe {
        debug_assert!(n_cols <= 32 && n_cols.is_multiple_of(4) && r_s.is_multiple_of(4));
        let col_elems = r_s * 4;
        let n_quads = n_cols / 4;
        let mut col_ntt_avx = vec![[[[_mm512_setzero_si512(); S648_N81]; KAPPA_S]; NP]; n_quads];
        let mut packed_bytes = [[[0u8; S648_N81]; 4]; 32];
        let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 4];

        for rho_blk in (0..r_s).step_by(4) {
            for c_idx in 0..n_cols {
                let col_base = (j_start + c_idx) * col_elems;
                for r in 0..4 {
                    let elem_base = col_base + (rho_blk + r) * 4;
                    let quad = [
                        *w1.get_unchecked(elem_base),
                        *w1.get_unchecked(elem_base + 1),
                        *w1.get_unchecked(elem_base + 2),
                        *w1.get_unchecked(elem_base + 3),
                    ];
                    pack_4_f2_162_to_s648_bytes_avx512(&quad, &mut packed_bytes[c_idx][r]);
                }
            }
            for ps in 0..NP {
                let ntt_p = &rns.primes[p_idx[ps]];
                let a_slice = &ntt_mont[ps];
                for q_idx in 0..n_quads {
                    let c0 = q_idx * 4;
                    for r in 0..4 {
                        ntt_p.forward_bin_bytes_4way_lazy_avx512(
                            &packed_bytes[c0][r],
                            &packed_bytes[c0 + 1][r],
                            &packed_bytes[c0 + 2][r],
                            &packed_bytes[c0 + 3][r],
                            &mut w_rows[r],
                        );
                    }
                    if KAPPA_S == 1 {
                        ntt_p.ajtai_mac_4rows_4cols_rank1_avx512(
                            a_slice,
                            rho_blk,
                            &w_rows,
                            &mut col_ntt_avx[q_idx][ps][0],
                        );
                    } else {
                        let (s0, s1) = col_ntt_avx[q_idx][ps].split_at_mut(1);
                        ntt_p.ajtai_mac_4rows_4cols_avx512(
                            a_slice, rho_blk, &w_rows, &mut s0[0], &mut s1[0],
                        );
                    }
                }
            }
        }

        let mut out = vec![[[[0i16; S648_D]; KAPPA_S]; NP]; n_cols];
        for q_idx in 0..n_quads {
            let c0 = q_idx * 4;
            for ps in 0..NP {
                let ntt_p = &rns.primes[p_idx[ps]];
                for k in 0..KAPPA_S {
                    ntt_p.barrett_slice_avx512(&mut col_ntt_avx[q_idx][ps][k]);
                    let mut unpacked = [[I16x8::default(); S648_N81]; 4];
                    for i in 0..S648_N81 {
                        let u = S648PrimeNtt::unpack4_i16x8_avx512(col_ntt_avx[q_idx][ps][k][i]);
                        for lane in 0..4 {
                            unpacked[lane][i] = u[lane];
                        }
                    }
                    for lane in 0..4 {
                        out[c0 + lane][ps][k] = ntt_p.inverse_i16(&unpacked[lane]);
                    }
                }
            }
        }
        out
    }
}

/// Commit up to 32 columns (`n_cols <= 32`, multiple of 4) of native packed `S648` witness bytes
/// via L1d-tiled (`RHO_TILE = 8` outer, `ps` middle, `q_idx` inner) 4-way AVX-512BW LUT-NTT!
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn s648_commit_col_block_packed_avx512<const KAPPA_S: usize, const NP: usize>(
    rns: &S648RnsNtt,
    p_idx: [usize; NP],
    ntt_mont: &[Vec<[I16x8; S648_N81]>; NP],
    w1_packed: &[[u8; S648_N81]],
    r_s: usize,
    j_start: usize,
    n_cols: usize,
) -> Vec<[[[i16; S648_D]; KAPPA_S]; NP]> {
    unsafe {
        debug_assert!(n_cols <= 32 && n_cols.is_multiple_of(4) && r_s.is_multiple_of(4));
        const RHO_TILE: usize = 8;
        let n_quads = n_cols / 4;
        let mut col_ntt_avx = vec![[[[_mm512_setzero_si512(); S648_N81]; KAPPA_S]; NP]; n_quads];
        let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 4];

        for rho_t in (0..r_s).step_by(RHO_TILE) {
            let rho_end = (rho_t + RHO_TILE).min(r_s);
            for ps in 0..NP {
                let ntt_p = &rns.primes[p_idx[ps]];
                let a_slice = &ntt_mont[ps];
                for q_idx in 0..n_quads {
                    let c0 = j_start + q_idx * 4;
                    let col0 = c0 * r_s;
                    let col1 = (c0 + 1) * r_s;
                    let col2 = (c0 + 2) * r_s;
                    let col3 = (c0 + 3) * r_s;
                    for rho_blk in (rho_t..rho_end).step_by(4) {
                        for r in 0..4 {
                            ntt_p.forward_bin_bytes_4way_lazy_avx512(
                                w1_packed.get_unchecked(col0 + rho_blk + r),
                                w1_packed.get_unchecked(col1 + rho_blk + r),
                                w1_packed.get_unchecked(col2 + rho_blk + r),
                                w1_packed.get_unchecked(col3 + rho_blk + r),
                                &mut w_rows[r],
                            );
                        }
                        if KAPPA_S == 1 {
                            ntt_p.ajtai_mac_4rows_4cols_rank1_avx512(
                                a_slice,
                                rho_blk,
                                &w_rows,
                                &mut col_ntt_avx[q_idx][ps][0],
                            );
                        } else {
                            let (s0, s1) = col_ntt_avx[q_idx][ps].split_at_mut(1);
                            ntt_p.ajtai_mac_4rows_4cols_avx512(
                                a_slice, rho_blk, &w_rows, &mut s0[0], &mut s1[0],
                            );
                        }
                    }
                }
            }
        }

        let mut out = vec![[[[0i16; S648_D]; KAPPA_S]; NP]; n_cols];
        for q_idx in 0..n_quads {
            let c0 = q_idx * 4;
            for ps in 0..NP {
                let ntt_p = &rns.primes[p_idx[ps]];
                for k in 0..KAPPA_S {
                    ntt_p.barrett_slice_avx512(&mut col_ntt_avx[q_idx][ps][k]);
                    let mut unpacked = [[I16x8::default(); S648_N81]; 4];
                    for i in 0..S648_N81 {
                        let u = S648PrimeNtt::unpack4_i16x8_avx512(col_ntt_avx[q_idx][ps][k][i]);
                        for lane in 0..4 {
                            unpacked[lane][i] = u[lane];
                        }
                    }
                    for lane in 0..4 {
                        out[c0 + lane][ps][k] = ntt_p.inverse_i16(&unpacked[lane]);
                    }
                }
            }
        }
        out
    }
}

/// Row-partitioned 1-prime (`p = 17497`) AVX-512BW fold of `F2_162` rows `[rho_begin..rho_end)`
/// across all `m_s` columns with L1d-resident `RQ_TILE = 4` (`20.7 KiB`) and fused `inverse_i16`!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
pub unsafe fn s648_fold_1prime_rows_f2_avx512(
    ntt1: &S648PrimeNtt,
    w1: &[F2_162],
    c_ntt1: &[[I16x8; S648_N81]],
    r_s: usize,
    m_s: usize,
    rho_begin: usize,
    rho_end: usize,
    out: &mut [[i64; S648_D]],
) {
    unsafe {
        debug_assert!(rho_begin.is_multiple_of(4) && rho_end.is_multiple_of(4));
        debug_assert_eq!(out.len(), rho_end - rho_begin);
        let col_elems = r_s * 4;
        let rq_begin = rho_begin / 4;
        let rq_end = rho_end / 4;
        const RQ_TILE: usize = 4;
        let mut tile_acc = [[_mm512_setzero_si512(); S648_N81]; RQ_TILE];
        let mut w_cols = [[_mm512_setzero_si512(); S648_N81]; 4];
        let mut b4 = [[0u8; S648_N81]; 4];

        for rq_base in (rq_begin..rq_end).step_by(RQ_TILE) {
            let tile_len = (rq_end - rq_base).min(RQ_TILE);
            for t in 0..tile_len {
                tile_acc[t] = [_mm512_setzero_si512(); S648_N81];
            }
            for j_blk in (0..m_s).step_by(4) {
                let n_c = (m_s - j_blk).min(4);
                let c_slice = &c_ntt1[j_blk..j_blk + n_c];
                for t in 0..tile_len {
                    let rho0 = (rq_base + t) * 4;
                    for o in 0..n_c {
                        let col_base = (j_blk + o) * col_elems + rho0 * 4;
                        for r in 0..4 {
                            let base = col_base + r * 4;
                            let quad = [
                                *w1.get_unchecked(base),
                                *w1.get_unchecked(base + 1),
                                *w1.get_unchecked(base + 2),
                                *w1.get_unchecked(base + 3),
                            ];
                            pack_4_f2_162_to_s648_bytes_avx512(&quad, &mut b4[r]);
                        }
                        ntt1.forward_bin_bytes_4way_lazy_avx512(
                            &b4[0],
                            &b4[1],
                            &b4[2],
                            &b4[3],
                            &mut w_cols[o],
                        );
                    }
                    ntt1.fold_mac_4cols_4rows_avx512(c_slice, &w_cols[..n_c], &mut tile_acc[t]);
                }
            }
            for t in 0..tile_len {
                let loc_rho0 = (rq_base + t) * 4 - rho_begin;
                ntt1.barrett_slice_avx512(&mut tile_acc[t]);
                let mut unpacked = [[I16x8::default(); S648_N81]; 4];
                for i in 0..S648_N81 {
                    let u = S648PrimeNtt::unpack4_i16x8_avx512(tile_acc[t][i]);
                    for r in 0..4 {
                        unpacked[r][i] = u[r];
                    }
                }
                for r in 0..4 {
                    let poly = ntt1.inverse_i16(&unpacked[r]);
                    let dst = &mut out[loc_rho0 + r];
                    for idx in 0..S648_D {
                        dst[idx] = poly[idx] as i64;
                    }
                }
            }
        }
    }
}

/// Row-partitioned 1-prime (`p = 17497`) AVX-512BW fold of packed `S648` rows `[rho_begin..rho_end)`
/// across all `m_s` columns with L1d-resident `RQ_TILE = 4` (`20.7 KiB`) and fused `inverse_i16`!
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn s648_fold_1prime_rows_packed_avx512(
    ntt1: &S648PrimeNtt,
    w1_packed: &[[u8; S648_N81]],
    c_ntt1: &[[I16x8; S648_N81]],
    r_s: usize,
    m_s: usize,
    rho_begin: usize,
    rho_end: usize,
    out: &mut [[i64; S648_D]],
) {
    unsafe {
        debug_assert!(rho_begin.is_multiple_of(4) && rho_end.is_multiple_of(4));
        debug_assert_eq!(out.len(), rho_end - rho_begin);
        let rq_begin = rho_begin / 4;
        let rq_end = rho_end / 4;
        const RQ_TILE: usize = 4;
        let mut tile_acc = [[_mm512_setzero_si512(); S648_N81]; RQ_TILE];
        let mut w_cols = [[_mm512_setzero_si512(); S648_N81]; 4];

        for rq_base in (rq_begin..rq_end).step_by(RQ_TILE) {
            let tile_len = (rq_end - rq_base).min(RQ_TILE);
            for t in 0..tile_len {
                tile_acc[t] = [_mm512_setzero_si512(); S648_N81];
            }
            for j_blk in (0..m_s).step_by(4) {
                let n_c = (m_s - j_blk).min(4);
                let c_slice = &c_ntt1[j_blk..j_blk + n_c];
                for t in 0..tile_len {
                    let rho0 = (rq_base + t) * 4;
                    for o in 0..n_c {
                        let base = (j_blk + o) * r_s + rho0;
                        ntt1.forward_bin_bytes_4way_lazy_avx512(
                            w1_packed.get_unchecked(base),
                            w1_packed.get_unchecked(base + 1),
                            w1_packed.get_unchecked(base + 2),
                            w1_packed.get_unchecked(base + 3),
                            &mut w_cols[o],
                        );
                    }
                    ntt1.fold_mac_4cols_4rows_avx512(c_slice, &w_cols[..n_c], &mut tile_acc[t]);
                }
            }
            for t in 0..tile_len {
                let loc_rho0 = (rq_base + t) * 4 - rho_begin;
                ntt1.barrett_slice_avx512(&mut tile_acc[t]);
                let mut unpacked = [[I16x8::default(); S648_N81]; 4];
                for i in 0..S648_N81 {
                    let u = S648PrimeNtt::unpack4_i16x8_avx512(tile_acc[t][i]);
                    for r in 0..4 {
                        unpacked[r][i] = u[r];
                    }
                }
                for r in 0..4 {
                    let poly = ntt1.inverse_i16(&unpacked[r]);
                    let dst = &mut out[loc_rho0 + r];
                    for idx in 0..S648_D {
                        dst[idx] = poly[idx] as i64;
                    }
                }
            }
        }
    }
}

/// 1-prime (`p = 17497`) AVX-512BW worker folding `F2_162` columns `[j_begin..j_end)` over `S648`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
pub unsafe fn s648_fold_1prime_worker_f2_avx512(
    ntt1: &S648PrimeNtt,
    w1: &[F2_162],
    c_ntt1: &[[I16x8; S648_N81]],
    r_s: usize,
    j_begin: usize,
    j_end: usize,
) -> Vec<[I16x8; S648_N81]> {
    unsafe {
        let col_elems = r_s * 4;
        let n_rquads = r_s / 4;
        let mut acc1 = vec![[I16x8::default(); S648_N81]; r_s];
        const RQ_TILE: usize = 16;
        let mut tile_acc = [[_mm512_setzero_si512(); S648_N81]; RQ_TILE];
        let mut w_cols = [[_mm512_setzero_si512(); S648_N81]; 4];
        let mut b4 = [[0u8; S648_N81]; 4];

        for rq_base in (0..n_rquads).step_by(RQ_TILE) {
            let tile_len = (n_rquads - rq_base).min(RQ_TILE);
            for t in 0..tile_len {
                tile_acc[t] = [_mm512_setzero_si512(); S648_N81];
            }
            for j_blk in (j_begin..j_end).step_by(4) {
                let n_c = (j_end - j_blk).min(4);
                let c_slice = &c_ntt1[j_blk..j_blk + n_c];
                for t in 0..tile_len {
                    let rho0 = (rq_base + t) * 4;
                    for o in 0..n_c {
                        let col_base = (j_blk + o) * col_elems + rho0 * 4;
                        for r in 0..4 {
                            let base = col_base + r * 4;
                            let quad = [
                                *w1.get_unchecked(base),
                                *w1.get_unchecked(base + 1),
                                *w1.get_unchecked(base + 2),
                                *w1.get_unchecked(base + 3),
                            ];
                            pack_4_f2_162_to_s648_bytes_avx512(&quad, &mut b4[r]);
                        }
                        ntt1.forward_bin_bytes_4way_lazy_avx512(
                            &b4[0],
                            &b4[1],
                            &b4[2],
                            &b4[3],
                            &mut w_cols[o],
                        );
                    }
                    ntt1.fold_mac_4cols_4rows_avx512(c_slice, &w_cols[..n_c], &mut tile_acc[t]);
                }
            }
            for t in 0..tile_len {
                let rho0 = (rq_base + t) * 4;
                ntt1.barrett_slice_avx512(&mut tile_acc[t]);
                for i in 0..S648_N81 {
                    let u = S648PrimeNtt::unpack4_i16x8_avx512(tile_acc[t][i]);
                    for r in 0..4 {
                        acc1[rho0 + r][i] = u[r];
                    }
                }
            }
        }
        acc1
    }
}

/// 1-prime (`p = 17497`) AVX-512BW worker folding packed `S648` columns `[j_begin..j_end)`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
pub unsafe fn s648_fold_1prime_worker_packed_avx512(
    ntt1: &S648PrimeNtt,
    w1_packed: &[[u8; S648_N81]],
    c_ntt1: &[[I16x8; S648_N81]],
    r_s: usize,
    j_begin: usize,
    j_end: usize,
) -> Vec<[I16x8; S648_N81]> {
    unsafe {
        let n_rquads = r_s / 4;
        let mut acc1 = vec![[I16x8::default(); S648_N81]; r_s];
        const RQ_TILE: usize = 16;
        let mut tile_acc = [[_mm512_setzero_si512(); S648_N81]; RQ_TILE];
        let mut w_cols = [[_mm512_setzero_si512(); S648_N81]; 4];

        for rq_base in (0..n_rquads).step_by(RQ_TILE) {
            let tile_len = (n_rquads - rq_base).min(RQ_TILE);
            for t in 0..tile_len {
                tile_acc[t] = [_mm512_setzero_si512(); S648_N81];
            }
            for j_blk in (j_begin..j_end).step_by(4) {
                let n_c = (j_end - j_blk).min(4);
                let c_slice = &c_ntt1[j_blk..j_blk + n_c];
                for t in 0..tile_len {
                    let rho0 = (rq_base + t) * 4;
                    for o in 0..n_c {
                        let base = (j_blk + o) * r_s + rho0;
                        ntt1.forward_bin_bytes_4way_lazy_avx512(
                            w1_packed.get_unchecked(base),
                            w1_packed.get_unchecked(base + 1),
                            w1_packed.get_unchecked(base + 2),
                            w1_packed.get_unchecked(base + 3),
                            &mut w_cols[o],
                        );
                    }
                    ntt1.fold_mac_4cols_4rows_avx512(c_slice, &w_cols[..n_c], &mut tile_acc[t]);
                }
            }
            for t in 0..tile_len {
                let rho0 = (rq_base + t) * 4;
                ntt1.barrett_slice_avx512(&mut tile_acc[t]);
                for i in 0..S648_N81 {
                    let u = S648PrimeNtt::unpack4_i16x8_avx512(tile_acc[t][i]);
                    for r in 0..4 {
                        acc1[rho0 + r][i] = u[r];
                    }
                }
            }
        }
        acc1
    }
}
