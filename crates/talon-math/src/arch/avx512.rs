//! **512-bit AVX-512F/DQ/BW/VL Vectorized Arithmetic, NTT, Sumcheck & Adjoint Kernels**
//! for 64-bit Goldilocks (`2^64 - 2^32 + 1`), Solinas-2 (`2^64 - 2^34 + 1`),
//! Crandall `Q64` (`2^64 - 59`) / `Q64Ext`, and 31-bit Montgomery `S648` NTTs.
//!
//! All kernels are strictly bit-exact with scalar reference implementations and gated
//! on runtime `avx512f + avx512dq + avx512bw + avx512vl` detection.

/// Runtime check for full AVX-512F/DQ/BW/VL support (AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_q64() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime check for AVX-512IFMA (`vpmadd52`, AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_ifma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512ifma")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
pub mod x86 {
    use std::arch::x86_64::*;

    use crate::field::goldilocks::{gl_add_nc, gl_mul_nc, gl_sub_nc, GOLDILOCKS_P};
    use crate::field::q64::{
        p2_add_nc, p2_mul_nc, p2_sub_nc, q_add, q_mul, q_reduce128, q_sub, Q64Ext, P2, Q64_P,
        R128_D,
    };
    use crate::ring::ifma_ntt::IfmaNttPlan128;
    use crate::ring::s648::{S648_D, S648_N81};

    const GL_EPS: u64 = 0xFFFF_FFFF;
    const P2_EPS: u64 = 0x0000_0003_FFFF_FFFF;
    const Q64_C: u64 = 59;

    // =========================================================================
    // 1. Exact 8-wide 64x64 -> 128-bit multiply using `vpmuludq`
    // =========================================================================

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn mul64x64_to_128_x8(a: __m512i, b: __m512i) -> (__m512i, __m512i) {
        unsafe {
            let mask32 = _mm512_set1_epi64(0xFFFF_FFFFu64 as i64);
            let one = _mm512_set1_epi64(1);
            let a_hi = _mm512_srli_epi64(a, 32);
            let b_hi = _mm512_srli_epi64(b, 32);
            let ll = _mm512_mul_epu32(a, b);
            let lh = _mm512_mul_epu32(a, b_hi);
            let hl = _mm512_mul_epu32(a_hi, b);
            let hh = _mm512_mul_epu32(a_hi, b_hi);

            let mid_lo =
                _mm512_add_epi64(_mm512_and_si512(lh, mask32), _mm512_and_si512(hl, mask32));
            let mid_hi = _mm512_add_epi64(_mm512_srli_epi64(lh, 32), _mm512_srli_epi64(hl, 32));
            let lo = _mm512_add_epi64(ll, _mm512_slli_epi64(mid_lo, 32));
            let c0 = _mm512_cmplt_epu64_mask(lo, ll);
            let hi0 = _mm512_add_epi64(hh, mid_hi);
            let hi1 = _mm512_add_epi64(hi0, _mm512_srli_epi64(mid_lo, 32));
            let hi = _mm512_mask_add_epi64(hi1, c0, hi1, one);
            (lo, hi)
        }
    }

    // =========================================================================
    // 2. 8-wide Goldilocks (`P = 2^64 - 2^32 + 1`) Arithmetic, MAC & NTTs
    // =========================================================================

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_add_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let eps = _mm512_set1_epi64(GL_EPS as i64);
            let s1 = _mm512_add_epi64(a, b);
            let c1 = _mm512_cmplt_epu64_mask(s1, a);
            let s2 = _mm512_mask_add_epi64(s1, c1, s1, eps);
            let c2 = _mm512_cmplt_epu64_mask(s2, s1);
            _mm512_mask_add_epi64(s2, c2, s2, eps)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_sub_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let eps = _mm512_set1_epi64(GL_EPS as i64);
            let d1 = _mm512_sub_epi64(a, b);
            let b1 = _mm512_cmplt_epu64_mask(a, b);
            let d2 = _mm512_mask_sub_epi64(d1, b1, d1, eps);
            let b2 = _mm512_cmpgt_epu64_mask(d2, d1);
            _mm512_mask_sub_epi64(d2, b2, d2, eps)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_reduce128_nc_x8(lo: __m512i, hi: __m512i) -> __m512i {
        unsafe {
            let eps = _mm512_set1_epi64(GL_EPS as i64);
            let x_mid = _mm512_and_si512(hi, eps);
            let x_top = _mm512_srli_epi64(hi, 32);

            let t0 = _mm512_sub_epi64(lo, x_top);
            let b0 = _mm512_cmplt_epu64_mask(lo, x_top);
            let t0 = _mm512_mask_sub_epi64(t0, b0, t0, eps);

            let prod = _mm512_sub_epi64(_mm512_slli_epi64(x_mid, 32), x_mid);
            let t1 = _mm512_add_epi64(t0, prod);
            let c1 = _mm512_cmplt_epu64_mask(t1, t0);
            let t2 = _mm512_mask_add_epi64(t1, c1, t1, eps);
            let c2 = _mm512_cmplt_epu64_mask(t2, t1);
            _mm512_mask_add_epi64(t2, c2, t2, eps)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_mul_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let (lo, hi) = mul64x64_to_128_x8(a, b);
            gl_reduce128_nc_x8(lo, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_canon_x8(a: __m512i) -> __m512i {
        unsafe {
            let vp = _mm512_set1_epi64(GOLDILOCKS_P as i64);
            let ge = _mm512_cmpge_epu64_mask(a, vp);
            _mm512_mask_sub_epi64(a, ge, a, vp)
        }
    }

    /// 8-wide AVX-512 pointwise MAC: `acc[i] = gl_add_nc(acc[i], gl_mul_nc(a[i], b[i]))` for slices of length multiple of 8!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_mac_slice_avx512(acc: &mut [u64], a: &[u64], b: &[u64]) {
        debug_assert_eq!(acc.len(), a.len());
        debug_assert_eq!(acc.len(), b.len());
        debug_assert_eq!(acc.len() % 8, 0);
        unsafe {
            let mut i = 0usize;
            while i < acc.len() {
                let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
                let vacc = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
                let prod = gl_mul_nc_x8(va, vb);
                let res = gl_add_nc_x8(vacc, prod);
                _mm512_storeu_si512(acc.as_mut_ptr().add(i) as *mut __m512i, res);
                i += 8;
            }
        }
    }

    /// 8-wide AVX-512 Goldilocks 128-point negacyclic forward NTT!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_ntt128_fwd_avx512(
        a: &mut [u64; R128_D],
        psi_pow: &[u64; R128_D],
        tw_fwd: &[u64; R128_D],
    ) {
        unsafe {
            // 1. 8-wide twist by `psi_pow`
            for blk in 0..(R128_D / 8) {
                let off = blk * 8;
                let va = _mm512_loadu_si512(a.as_ptr().add(off) as *const __m512i);
                let vp = _mm512_loadu_si512(psi_pow.as_ptr().add(off) as *const __m512i);
                _mm512_storeu_si512(a.as_mut_ptr().add(off) as *mut __m512i, gl_mul_nc_x8(va, vp));
            }
            // 2. Bit-reverse
            bit_reverse_128(a);
            // 3. Stages 0, 1, 2 (half = 1, 2, 4): scalar (short L1 register loops)
            let mut base = 0usize;
            while base < R128_D {
                let u = a[base];
                let v = a[base + 1];
                a[base] = gl_add_nc(u, v);
                a[base + 1] = gl_sub_nc(u, v);
                base += 2;
            }
            for st in 1..3 {
                let half = 1usize << st;
                let len = half << 1;
                let tw = &tw_fwd[half..len];
                let mut base = 0usize;
                while base < R128_D {
                    let u0 = a[base];
                    let v0 = a[base + half];
                    a[base] = gl_add_nc(u0, v0);
                    a[base + half] = gl_sub_nc(u0, v0);
                    for j in 1..half {
                        let u = a[base + j];
                        let v = gl_mul_nc(a[base + j + half], tw[j]);
                        a[base + j] = gl_add_nc(u, v);
                        a[base + j + half] = gl_sub_nc(u, v);
                    }
                    base += len;
                }
            }
            // 4. Stages 3, 4, 5, 6 (half = 8, 16, 32, 64): pure 8-wide AVX-512!
            for st in 3..7 {
                let half = 1usize << st;
                let len = half << 1;
                let tw_ptr = tw_fwd.as_ptr().add(half);
                let mut base = 0usize;
                while base < R128_D {
                    let mut j = 0usize;
                    while j < half {
                        let u = _mm512_loadu_si512(a.as_ptr().add(base + j) as *const __m512i);
                        let w = _mm512_loadu_si512(a.as_ptr().add(base + j + half) as *const __m512i);
                        let t = _mm512_loadu_si512(tw_ptr.add(j) as *const __m512i);
                        let v = gl_mul_nc_x8(w, t);
                        _mm512_storeu_si512(a.as_mut_ptr().add(base + j) as *mut __m512i, gl_add_nc_x8(u, v));
                        _mm512_storeu_si512(
                            a.as_mut_ptr().add(base + j + half) as *mut __m512i,
                            gl_sub_nc_x8(u, v),
                        );
                        j += 8;
                    }
                    base += len;
                }
            }
        }
    }

    /// 8-wide AVX-512 Goldilocks 128-point negacyclic inverse NTT (canonical output)!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_ntt128_inv_avx512(
        a: &mut [u64; R128_D],
        psi_inv_pow: &[u64; R128_D],
        tw_inv: &[u64; R128_D],
    ) {
        unsafe {
            bit_reverse_128(a);
            let mut base = 0usize;
            while base < R128_D {
                let u = a[base];
                let v = a[base + 1];
                a[base] = gl_add_nc(u, v);
                a[base + 1] = gl_sub_nc(u, v);
                base += 2;
            }
            for st in 1..3 {
                let half = 1usize << st;
                let len = half << 1;
                let tw = &tw_inv[half..len];
                let mut base = 0usize;
                while base < R128_D {
                    let u0 = a[base];
                    let v0 = a[base + half];
                    a[base] = gl_add_nc(u0, v0);
                    a[base + half] = gl_sub_nc(u0, v0);
                    for j in 1..half {
                        let u = a[base + j];
                        let v = gl_mul_nc(a[base + j + half], tw[j]);
                        a[base + j] = gl_add_nc(u, v);
                        a[base + j + half] = gl_sub_nc(u, v);
                    }
                    base += len;
                }
            }
            for st in 3..7 {
                let half = 1usize << st;
                let len = half << 1;
                let tw_ptr = tw_inv.as_ptr().add(half);
                let mut base = 0usize;
                while base < R128_D {
                    let mut j = 0usize;
                    while j < half {
                        let u = _mm512_loadu_si512(a.as_ptr().add(base + j) as *const __m512i);
                        let w = _mm512_loadu_si512(a.as_ptr().add(base + j + half) as *const __m512i);
                        let t = _mm512_loadu_si512(tw_ptr.add(j) as *const __m512i);
                        let v = gl_mul_nc_x8(w, t);
                        _mm512_storeu_si512(a.as_mut_ptr().add(base + j) as *mut __m512i, gl_add_nc_x8(u, v));
                        _mm512_storeu_si512(
                            a.as_mut_ptr().add(base + j + half) as *mut __m512i,
                            gl_sub_nc_x8(u, v),
                        );
                        j += 8;
                    }
                    base += len;
                }
            }
            // 8-wide untwist + canonicalize
            for blk in 0..(R128_D / 8) {
                let off = blk * 8;
                let va = _mm512_loadu_si512(a.as_ptr().add(off) as *const __m512i);
                let vp = _mm512_loadu_si512(psi_inv_pow.as_ptr().add(off) as *const __m512i);
                let res = gl_canon_x8(gl_mul_nc_x8(va, vp));
                _mm512_storeu_si512(a.as_mut_ptr().add(off) as *mut __m512i, res);
            }
        }
    }

    /// 8-wide AVX-512 Goldilocks 2048-point cyclic forward/inverse NTT (stages 3..11 fully 8-wide!).
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_ntt2048_avx512(
        a: &mut [u64; 2048],
        bit_rev: &[(usize, usize)],
        roots: &[Vec<u64>],
        inv_n: Option<u64>,
    ) {
        unsafe {
            for &(i, j) in bit_rev {
                a.swap(i, j);
            }
            // Stage 0 (len = 2, half = 1, root = 1): zero muls!
            let mut i = 0usize;
            while i < 2048 {
                let u = a[i];
                let v = a[i + 1];
                a[i] = gl_add_nc(u, v);
                a[i + 1] = gl_sub_nc(u, v);
                i += 2;
            }
            // Stages 1..3 (half = 2, 4)
            for stage in 1..3 {
                let half = 1usize << stage;
                let len = half << 1;
                let r = &roots[stage];
                let mut base = 0usize;
                while base < 2048 {
                    let u0 = a[base];
                    let v0 = a[base + half];
                    a[base] = gl_add_nc(u0, v0);
                    a[base + half] = gl_sub_nc(u0, v0);
                    for j in 1..half {
                        let u = a[base + j];
                        let v = gl_mul_nc(a[base + j + half], r[j]);
                        a[base + j] = gl_add_nc(u, v);
                        a[base + j + half] = gl_sub_nc(u, v);
                    }
                    base += len;
                }
            }
            // Stages 3..11 (half = 8, 16, 32, 64, 128, 256, 512, 1024): 100% 8-wide AVX-512!
            for stage in 3..11 {
                let half = 1usize << stage;
                let len = half << 1;
                let r_ptr = roots[stage].as_ptr();
                let mut base = 0usize;
                while base < 2048 {
                    let mut j = 0usize;
                    while j < half {
                        let u = _mm512_loadu_si512(a.as_ptr().add(base + j) as *const __m512i);
                        let w = _mm512_loadu_si512(a.as_ptr().add(base + j + half) as *const __m512i);
                        let t = _mm512_loadu_si512(r_ptr.add(j) as *const __m512i);
                        let v = gl_mul_nc_x8(w, t);
                        _mm512_storeu_si512(a.as_mut_ptr().add(base + j) as *mut __m512i, gl_add_nc_x8(u, v));
                        _mm512_storeu_si512(
                            a.as_mut_ptr().add(base + j + half) as *mut __m512i,
                            gl_sub_nc_x8(u, v),
                        );
                        j += 8;
                    }
                    base += len;
                }
            }
            if let Some(scale) = inv_n {
                let vs = _mm512_set1_epi64(scale as i64);
                let mut off = 0usize;
                while off < 2048 {
                    let va = _mm512_loadu_si512(a.as_ptr().add(off) as *const __m512i);
                    let res = gl_canon_x8(gl_mul_nc_x8(va, vs));
                    _mm512_storeu_si512(a.as_mut_ptr().add(off) as *mut __m512i, res);
                    off += 8;
                }
            }
        }
    }

    // =========================================================================
    // 3. 8-wide Solinas-2 (`P2 = 2^64 - 2^34 + 1`) Arithmetic, MAC & NTTs
    // =========================================================================

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_add_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let eps = _mm512_set1_epi64(P2_EPS as i64);
            let s1 = _mm512_add_epi64(a, b);
            let c1 = _mm512_cmplt_epu64_mask(s1, a);
            let s2 = _mm512_mask_add_epi64(s1, c1, s1, eps);
            let c2 = _mm512_cmplt_epu64_mask(s2, s1);
            _mm512_mask_add_epi64(s2, c2, s2, eps)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_sub_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let eps = _mm512_set1_epi64(P2_EPS as i64);
            let d1 = _mm512_sub_epi64(a, b);
            let b1 = _mm512_cmplt_epu64_mask(a, b);
            let d2 = _mm512_mask_sub_epi64(d1, b1, d1, eps);
            let b2 = _mm512_cmpgt_epu64_mask(d2, d1);
            _mm512_mask_sub_epi64(d2, b2, d2, eps)
        }
    }

    /// Exact 8-wide non-canonical Solinas-2 reduction of `(lo, hi)` mod `P2 = 2^64 - 2^34 + 1`!
    /// Uses identity `2^64 == 2^34 - 1 (mod P2)` and `2^94 == 2^34 - 2^30 - 1 (mod P2)` — ZERO multiplies!
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_reduce128_nc_x8(lo: __m512i, hi: __m512i) -> __m512i {
        unsafe {
            let mask30 = _mm512_set1_epi64(((1u64 << 30) - 1) as i64);
            let hi_lo30 = _mm512_and_si512(hi, mask30);
            let hi_hi34 = _mm512_srli_epi64(hi, 30);

            // term1 = hi_lo30 * (2^34 - 1) < 2^64
            let term1 = _mm512_sub_epi64(_mm512_slli_epi64(hi_lo30, 34), hi_lo30);
            let s1 = p2_add_nc_x8(lo, term1);
            // subtract hi_hi34 * 2^30 < 2^64
            let s2 = p2_sub_nc_x8(s1, _mm512_slli_epi64(hi_hi34, 30));

            let hi2_lo30 = _mm512_and_si512(hi_hi34, mask30);
            let hi2_hi4 = _mm512_srli_epi64(hi_hi34, 30); // <= 15

            // term2 = hi2_lo30 * (2^34 - 1) < 2^64
            let term2 = _mm512_sub_epi64(_mm512_slli_epi64(hi2_lo30, 34), hi2_lo30);
            let s3 = p2_add_nc_x8(s2, term2);

            // term3 = hi2_hi4 * (2^34 - 2^30 - 1) < 2^38
            let t3_a = _mm512_sub_epi64(
                _mm512_slli_epi64(hi2_hi4, 34),
                _mm512_slli_epi64(hi2_hi4, 30),
            );
            let term3 = _mm512_sub_epi64(t3_a, hi2_hi4);
            p2_add_nc_x8(s3, term3)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_mul_nc_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let (lo, hi) = mul64x64_to_128_x8(a, b);
            p2_reduce128_nc_x8(lo, hi)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_canon_x8(a: __m512i) -> __m512i {
        unsafe {
            let vp = _mm512_set1_epi64(P2 as i64);
            let ge = _mm512_cmpge_epu64_mask(a, vp);
            _mm512_mask_sub_epi64(a, ge, a, vp)
        }
    }

    /// 8-wide AVX-512 pointwise MAC mod `P2 = 2^64 - 2^34 + 1`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_mac_slice_avx512(acc: &mut [u64], a: &[u64], b: &[u64]) {
        debug_assert_eq!(acc.len(), a.len());
        debug_assert_eq!(acc.len(), b.len());
        debug_assert_eq!(acc.len() % 8, 0);
        unsafe {
            let mut i = 0usize;
            while i < acc.len() {
                let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
                let vacc = _mm512_loadu_si512(acc.as_ptr().add(i) as *const __m512i);
                let prod = p2_mul_nc_x8(va, vb);
                let res = p2_add_nc_x8(vacc, prod);
                _mm512_storeu_si512(acc.as_mut_ptr().add(i) as *mut __m512i, res);
                i += 8;
            }
        }
    }

    /// 8-wide AVX-512 Solinas-2 128-point negacyclic forward NTT!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_ntt128_fwd_avx512(
        a: &mut [u64; R128_D],
        psi_pow: &[u64; R128_D],
        tw_fwd: &[u64; R128_D],
    ) {
        unsafe {
            for blk in 0..(R128_D / 8) {
                let off = blk * 8;
                let va = _mm512_loadu_si512(a.as_ptr().add(off) as *const __m512i);
                let vp = _mm512_loadu_si512(psi_pow.as_ptr().add(off) as *const __m512i);
                _mm512_storeu_si512(a.as_mut_ptr().add(off) as *mut __m512i, p2_mul_nc_x8(va, vp));
            }
            bit_reverse_128(a);
            let mut base = 0usize;
            while base < R128_D {
                let u = a[base];
                let v = a[base + 1];
                a[base] = p2_add_nc(u, v);
                a[base + 1] = p2_sub_nc(u, v);
                base += 2;
            }
            for st in 1..3 {
                let half = 1usize << st;
                let len = half << 1;
                let tw = &tw_fwd[half..len];
                let mut base = 0usize;
                while base < R128_D {
                    let u0 = a[base];
                    let v0 = a[base + half];
                    a[base] = p2_add_nc(u0, v0);
                    a[base + half] = p2_sub_nc(u0, v0);
                    for j in 1..half {
                        let u = a[base + j];
                        let v = p2_mul_nc(a[base + j + half], tw[j]);
                        a[base + j] = p2_add_nc(u, v);
                        a[base + j + half] = p2_sub_nc(u, v);
                    }
                    base += len;
                }
            }
            for st in 3..7 {
                let half = 1usize << st;
                let len = half << 1;
                let tw_ptr = tw_fwd.as_ptr().add(half);
                let mut base = 0usize;
                while base < R128_D {
                    let mut j = 0usize;
                    while j < half {
                        let u = _mm512_loadu_si512(a.as_ptr().add(base + j) as *const __m512i);
                        let w = _mm512_loadu_si512(a.as_ptr().add(base + j + half) as *const __m512i);
                        let t = _mm512_loadu_si512(tw_ptr.add(j) as *const __m512i);
                        let v = p2_mul_nc_x8(w, t);
                        _mm512_storeu_si512(a.as_mut_ptr().add(base + j) as *mut __m512i, p2_add_nc_x8(u, v));
                        _mm512_storeu_si512(
                            a.as_mut_ptr().add(base + j + half) as *mut __m512i,
                            p2_sub_nc_x8(u, v),
                        );
                        j += 8;
                    }
                    base += len;
                }
            }
        }
    }

    /// 8-wide AVX-512 Solinas-2 128-point negacyclic inverse NTT (canonical output)!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn p2_ntt128_inv_avx512(
        a: &mut [u64; R128_D],
        psi_inv_pow: &[u64; R128_D],
        tw_inv: &[u64; R128_D],
    ) {
        unsafe {
            bit_reverse_128(a);
            let mut base = 0usize;
            while base < R128_D {
                let u = a[base];
                let v = a[base + 1];
                a[base] = p2_add_nc(u, v);
                a[base + 1] = p2_sub_nc(u, v);
                base += 2;
            }
            for st in 1..3 {
                let half = 1usize << st;
                let len = half << 1;
                let tw = &tw_inv[half..len];
                let mut base = 0usize;
                while base < R128_D {
                    let u0 = a[base];
                    let v0 = a[base + half];
                    a[base] = p2_add_nc(u0, v0);
                    a[base + half] = p2_sub_nc(u0, v0);
                    for j in 1..half {
                        let u = a[base + j];
                        let v = p2_mul_nc(a[base + j + half], tw[j]);
                        a[base + j] = p2_add_nc(u, v);
                        a[base + j + half] = p2_sub_nc(u, v);
                    }
                    base += len;
                }
            }
            for st in 3..7 {
                let half = 1usize << st;
                let len = half << 1;
                let tw_ptr = tw_inv.as_ptr().add(half);
                let mut base = 0usize;
                while base < R128_D {
                    let mut j = 0usize;
                    while j < half {
                        let u = _mm512_loadu_si512(a.as_ptr().add(base + j) as *const __m512i);
                        let w = _mm512_loadu_si512(a.as_ptr().add(base + j + half) as *const __m512i);
                        let t = _mm512_loadu_si512(tw_ptr.add(j) as *const __m512i);
                        let v = p2_mul_nc_x8(w, t);
                        _mm512_storeu_si512(a.as_mut_ptr().add(base + j) as *mut __m512i, p2_add_nc_x8(u, v));
                        _mm512_storeu_si512(
                            a.as_mut_ptr().add(base + j + half) as *mut __m512i,
                            p2_sub_nc_x8(u, v),
                        );
                        j += 8;
                    }
                    base += len;
                }
            }
            for blk in 0..(R128_D / 8) {
                let off = blk * 8;
                let va = _mm512_loadu_si512(a.as_ptr().add(off) as *const __m512i);
                let vp = _mm512_loadu_si512(psi_inv_pow.as_ptr().add(off) as *const __m512i);
                let res = p2_canon_x8(p2_mul_nc_x8(va, vp));
                _mm512_storeu_si512(a.as_mut_ptr().add(off) as *mut __m512i, res);
            }
        }
    }

    #[inline(always)]
    fn bit_reverse_128(a: &mut [u64; R128_D]) {
        const BITREV128: [u8; 128] = [
            0, 64, 32, 96, 16, 80, 48, 112, 8, 72, 40, 104, 24, 88, 56, 120,
            4, 68, 36, 100, 20, 84, 52, 116, 12, 76, 44, 108, 28, 92, 60, 124,
            2, 66, 34, 98, 18, 82, 50, 114, 10, 74, 42, 106, 26, 90, 58, 122,
            6, 70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62, 126,
            1, 65, 33, 97, 17, 81, 49, 113, 9, 73, 41, 105, 25, 89, 57, 121,
            5, 69, 37, 101, 21, 85, 53, 117, 13, 77, 45, 109, 29, 93, 61, 125,
            3, 67, 35, 99, 19, 83, 51, 115, 11, 75, 43, 107, 27, 91, 59, 123,
            7, 71, 39, 103, 23, 87, 55, 119, 15, 79, 47, 111, 31, 95, 63, 127,
        ];
        for i in 0..R128_D {
            let j = BITREV128[i] as usize;
            if i < j {
                a.swap(i, j);
            }
        }
    }

    // =========================================================================
    // 4. 8-wide Crandall `Q64` (`q = 2^64 - 59`) & `Q64Ext` (`u^2 - 2`) Sumcheck
    // =========================================================================

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_add_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let vc = _mm512_set1_epi64(Q64_C as i64);
            let vq = _mm512_set1_epi64(Q64_P as i64);
            let s1 = _mm512_add_epi64(a, b);
            let c1 = _mm512_cmplt_epu64_mask(s1, a);
            let s2 = _mm512_mask_add_epi64(s1, c1, s1, vc);
            let c2 = _mm512_cmplt_epu64_mask(s2, s1);
            let s3 = _mm512_mask_add_epi64(s2, c2, s2, vc);
            let ge = _mm512_cmpge_epu64_mask(s3, vq);
            _mm512_mask_sub_epi64(s3, ge, s3, vq)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_sub_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let vc = _mm512_set1_epi64(Q64_C as i64);
            let d1 = _mm512_sub_epi64(a, b);
            let b1 = _mm512_cmplt_epu64_mask(a, b);
            // When `a < b` (both canonical < q), `a - b + q = d1 - 59` (guaranteed no underflow since `a - b + 2^64 >= 2^64 - (q-1) = 60 > 59`!)
            _mm512_mask_sub_epi64(d1, b1, d1, vc)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_reduce128_x8(lo: __m512i, hi: __m512i) -> __m512i {
        unsafe {
            let v59 = _mm512_set1_epi64(Q64_C as i64);
            let vq = _mm512_set1_epi64(Q64_P as i64);
            let one = _mm512_set1_epi64(1);
            let m_lo = _mm512_mul_epu32(hi, v59);
            let m_hi = _mm512_mul_epu32(_mm512_srli_epi64(hi, 32), v59);
            let mid_lo = _mm512_add_epi64(m_lo, _mm512_slli_epi64(m_hi, 32));
            let c_mid = _mm512_cmplt_epu64_mask(mid_lo, m_lo);
            let mid_hi0 = _mm512_srli_epi64(m_hi, 32);
            let mid_hi = _mm512_mask_add_epi64(mid_hi0, c_mid, mid_hi0, one);

            let s1 = _mm512_add_epi64(lo, mid_lo);
            let c1 = _mm512_cmplt_epu64_mask(s1, lo);
            let carry_cnt = _mm512_mask_add_epi64(mid_hi, c1, mid_hi, one); // <= 60
            let carry = _mm512_mul_epu32(carry_cnt, v59); // <= 3540
            let s2 = _mm512_add_epi64(s1, carry);
            let c2 = _mm512_cmplt_epu64_mask(s2, s1);
            let s3 = _mm512_mask_add_epi64(s2, c2, s2, v59);
            let ge = _mm512_cmpge_epu64_mask(s3, vq);
            _mm512_mask_sub_epi64(s3, ge, s3, vq)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_mul_x8(a: __m512i, b: __m512i) -> __m512i {
        unsafe {
            let (lo, hi) = mul64x64_to_128_x8(a, b);
            q64_reduce128_x8(lo, hi)
        }
    }

    /// 8-wide Karatsuba `Q64Ext` multiply in `F_q[u]/(u^2 - 2)` (only 3 `q64_mul_x8`s!).
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64ext_mul_x8(
        a0: __m512i,
        a1: __m512i,
        b0: __m512i,
        b1: __m512i,
    ) -> (__m512i, __m512i) {
        unsafe {
            let t0 = q64_mul_x8(a0, b0);
            let t1 = q64_mul_x8(a1, b1);
            let sa = q64_add_x8(a0, a1);
            let sb = q64_add_x8(b0, b1);
            let t2 = q64_mul_x8(sa, sb);
            let c0 = q64_add_x8(t0, q64_add_x8(t1, t1));
            let c1 = q64_sub_x8(q64_sub_x8(t2, t0), t1);
            (c0, c1)
        }
    }

    /// Load 8 `Q64Ext`s from `slice[off..off+8]` into SoA `(c0_vec, c1_vec)`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn load8_q64ext_soa(ptr: *const Q64Ext) -> (__m512i, __m512i) {
        unsafe {
            // `Q64Ext` is `#[repr(C)]` or 2×u64 contiguous (`c0, c1`); deinterleave with `permutex2var`!
            let p = ptr as *const u64;
            let v0 = _mm512_loadu_si512(p as *const __m512i); // [e0.c0, e0.c1, e1.c0, e1.c1, e2.c0, e2.c1, e3.c0, e3.c1]
            let v1 = _mm512_loadu_si512(p.add(8) as *const __m512i); // [e4.c0, e4.c1, e5.c0, e5.c1, e6.c0, e6.c1, e7.c0, e7.c1]
            let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let c0 = _mm512_permutex2var_epi64(v0, idx_even, v1);
            let c1 = _mm512_permutex2var_epi64(v0, idx_odd, v1);
            (c0, c1)
        }
    }

    /// Store SoA `(c0_vec, c1_vec)` into 8 `Q64Ext`s at `ptr[0..8]`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn store8_q64ext_soa(ptr: *mut Q64Ext, c0: __m512i, c1: __m512i) {
        unsafe {
            let p = ptr as *mut u64;
            let idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
            let v0 = _mm512_permutex2var_epi64(c0, idx_lo, c1);
            let v1 = _mm512_permutex2var_epi64(c0, idx_hi, c1);
            _mm512_storeu_si512(p as *mut __m512i, v0);
            _mm512_storeu_si512(p.add(8) as *mut __m512i, v1);
        }
    }

    /// Load 8 pairs `(arr[2*i], arr[2*i+1])` for `i in 0..8` (`16` `Q64Ext`s) into `(even_c0, even_c1, odd_c0, odd_c1)`!
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn load8_pairs_q64ext_soa(
        ptr: *const Q64Ext,
    ) -> (__m512i, __m512i, __m512i, __m512i) {
        unsafe {
            // 16 Q64Ext = 32 u64s = 4 __m512i registers!
            // Each __m512i holds 2 pairs: [e0.c0, e0.c1, o0.c0, o0.c1, e1.c0, e1.c1, o1.c0, o1.c1]
            let p = ptr as *const u64;
            let w0 = _mm512_loadu_si512(p as *const __m512i);
            let w1 = _mm512_loadu_si512(p.add(8) as *const __m512i);
            let w2 = _mm512_loadu_si512(p.add(16) as *const __m512i);
            let w3 = _mm512_loadu_si512(p.add(24) as *const __m512i);
            // First extract all c0s and c1s across w0..w1 (8 elements: e0,o0,e1,o1,e2,o2,e3,o3) and w2..w3 (e4..o7)
            let idx_c0 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_c1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let c0_lo = _mm512_permutex2var_epi64(w0, idx_c0, w1); // [e0,o0,e1,o1,e2,o2,e3,o3].c0
            let c0_hi = _mm512_permutex2var_epi64(w2, idx_c0, w3); // [e4,o4,e5,o5,e6,o6,e7,o7].c0
            let c1_lo = _mm512_permutex2var_epi64(w0, idx_c1, w1);
            let c1_hi = _mm512_permutex2var_epi64(w2, idx_c1, w3);
            let e_c0 = _mm512_permutex2var_epi64(c0_lo, idx_c0, c0_hi);
            let o_c0 = _mm512_permutex2var_epi64(c0_lo, idx_c1, c0_hi);
            let e_c1 = _mm512_permutex2var_epi64(c1_lo, idx_c0, c1_hi);
            let o_c1 = _mm512_permutex2var_epi64(c1_lo, idx_c1, c1_hi);
            (e_c0, e_c1, o_c0, o_c1)
        }
    }

    /// Horizontal sum of 8 canonical `Q64` lanes in `__m512i` -> `u64` mod `Q64_P`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn hsum_q64_x8(v: __m512i) -> u64 {
        unsafe {
            let mut tmp = [0u64; 8];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, v);
            let mut s = 0u64;
            for &x in &tmp {
                s = crate::field::q64::q_add(s, x);
            }
            s
        }
    }

    /// 8-wide AVX-512 Round-k evaluation for `prove_deg2_q64_small`: computes `(g0, g2)` over `[start..end)`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn sumcheck_roundk_eval_avx512(
        a: &[Q64Ext],
        b: &[Q64Ext],
        start: usize,
        end: usize,
    ) -> (Q64Ext, Q64Ext) {
        unsafe {
            let mut g0_c0 = _mm512_setzero_si512();
            let mut g0_c1 = _mm512_setzero_si512();
            let mut g2_c0 = _mm512_setzero_si512();
            let mut g2_c1 = _mm512_setzero_si512();

            let mut i = start;
            let end8 = start + ((end - start) & !7);
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            while i < end8 {
                let (a0_0, a0_1, a1_0, a1_1) = load8_pairs_q64ext_soa(ap.add(2 * i));
                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));

                let (p0_0, p0_1) = q64ext_mul_x8(a0_0, a0_1, b0_0, b0_1);
                g0_c0 = q64_add_x8(g0_c0, p0_0);
                g0_c1 = q64_add_x8(g0_c1, p0_1);

                let a2_0 = q64_sub_x8(q64_add_x8(a1_0, a1_0), a0_0);
                let a2_1 = q64_sub_x8(q64_add_x8(a1_1, a1_1), a0_1);
                let b2_0 = q64_sub_x8(q64_add_x8(b1_0, b1_0), b0_0);
                let b2_1 = q64_sub_x8(q64_add_x8(b1_1, b1_1), b0_1);
                let (p2_0, p2_1) = q64ext_mul_x8(a2_0, a2_1, b2_0, b2_1);
                g2_c0 = q64_add_x8(g2_c0, p2_0);
                g2_c1 = q64_add_x8(g2_c1, p2_1);
                i += 8;
            }

            let mut g0 = Q64Ext {
                c0: hsum_q64_x8(g0_c0),
                c1: hsum_q64_x8(g0_c1),
            };
            let mut g2 = Q64Ext {
                c0: hsum_q64_x8(g2_c0),
                c1: hsum_q64_x8(g2_c1),
            };
            while i < end {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                g0 = g0.add(a0.mul(b0));
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                g2 = g2.add(a2.mul(b2));
                i += 1;
            }
            (g0, g2)
        }
    }

    /// 8-wide AVX-512 Round-k fold for `prove_deg2_q64_small`: folds pairs `(2*i, 2*i+1)` into `(a_dst, b_dst)`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn sumcheck_roundk_fold_avx512(
        a_src: &[Q64Ext],
        b_src: &[Q64Ext],
        a_dst: &mut [Q64Ext],
        b_dst: &mut [Q64Ext],
        base: usize,
        r: Q64Ext,
    ) {
        unsafe {
            let n = a_dst.len();
            let r0 = _mm512_set1_epi64(r.c0 as i64);
            let r1 = _mm512_set1_epi64(r.c1 as i64);
            let ap = a_src.as_ptr();
            let bp = b_src.as_ptr();
            let adp = a_dst.as_mut_ptr();
            let bdp = b_dst.as_mut_ptr();
            let n8 = n & !7;
            let mut off = 0usize;
            while off < n8 {
                let i = base + off;
                let (a0_0, a0_1, a1_0, a1_1) = load8_pairs_q64ext_soa(ap.add(2 * i));
                let da0 = q64_sub_x8(a1_0, a0_0);
                let da1 = q64_sub_x8(a1_1, a0_1);
                let (ma0, ma1) = q64ext_mul_x8(r0, r1, da0, da1);
                store8_q64ext_soa(adp.add(off), q64_add_x8(a0_0, ma0), q64_add_x8(a0_1, ma1));

                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));
                let db0 = q64_sub_x8(b1_0, b0_0);
                let db1 = q64_sub_x8(b1_1, b0_1);
                let (mb0, mb1) = q64ext_mul_x8(r0, r1, db0, db1);
                store8_q64ext_soa(bdp.add(off), q64_add_x8(b0_0, mb0), q64_add_x8(b0_1, mb1));
                off += 8;
            }
            while off < n {
                let i = base + off;
                let a0 = a_src[2 * i];
                let a1 = a_src[2 * i + 1];
                a_dst[off] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b_src[2 * i];
                let b1 = b_src[2 * i + 1];
                b_dst[off] = b0.add(r.mul(b1.sub(b0)));
                off += 1;
            }
        }
    }

    /// Convert 8 signed `i64`s (`|v| < q`) into canonical `F_q` lanes in `__m512i`!
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn q64_from_i64_x8(v: __m512i) -> __m512i {
        unsafe {
            let zero = _mm512_setzero_si512();
            let vq = _mm512_set1_epi64(Q64_P as i64);
            let neg = _mm512_cmplt_epi64_mask(v, zero);
            // For negative `v` (`-q < v < 0`): `v.wrapping_add(Q64_P) == Q64_P - |v|`!
            _mm512_mask_add_epi64(v, neg, v, vq)
        }
    }

    /// 8-wide AVX-512 Round-0 evaluation (`a_small: &[i64]`, `b: &[Q64Ext]`) for `prove_deg2_q64_small`!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn sumcheck_round0_eval_avx512(
        a_small: &[i64],
        b: &[Q64Ext],
        start: usize,
        end: usize,
    ) -> (Q64Ext, Q64Ext) {
        unsafe {
            let mut g0_c0 = _mm512_setzero_si512();
            let mut g0_c1 = _mm512_setzero_si512();
            let mut g2_c0 = _mm512_setzero_si512();
            let mut g2_c1 = _mm512_setzero_si512();

            let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let ap = a_small.as_ptr();
            let bp = b.as_ptr();
            let end8 = start + ((end - start) & !7);
            let mut i = start;
            while i < end8 {
                let aw0 = _mm512_loadu_si512(ap.add(2 * i) as *const __m512i);
                let aw1 = _mm512_loadu_si512(ap.add(2 * i + 8) as *const __m512i);
                let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
                let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
                let a2_i = _mm512_sub_epi64(_mm512_add_epi64(a1_i, a1_i), a0_i);

                let a0_q = q64_from_i64_x8(a0_i);
                let a2_q = q64_from_i64_x8(a2_i);
                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));

                g0_c0 = q64_add_x8(g0_c0, q64_mul_x8(b0_0, a0_q));
                g0_c1 = q64_add_x8(g0_c1, q64_mul_x8(b0_1, a0_q));

                let b2_0 = q64_sub_x8(q64_add_x8(b1_0, b1_0), b0_0);
                let b2_1 = q64_sub_x8(q64_add_x8(b1_1, b1_1), b0_1);
                g2_c0 = q64_add_x8(g2_c0, q64_mul_x8(b2_0, a2_q));
                g2_c1 = q64_add_x8(g2_c1, q64_mul_x8(b2_1, a2_q));
                i += 8;
            }

            let mut g0 = Q64Ext {
                c0: hsum_q64_x8(g0_c0),
                c1: hsum_q64_x8(g0_c1),
            };
            let mut g2 = Q64Ext {
                c0: hsum_q64_x8(g2_c0),
                c1: hsum_q64_x8(g2_c1),
            };
            while i < end {
                let a0 = a_small[2 * i];
                let a1 = a_small[2 * i + 1];
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                if a0 != 0 {
                    g0 = g0.add(b0.scale_i64(a0));
                }
                let a2 = 2 * a1 - a0;
                if a2 != 0 {
                    g2 = g2.add(b1.add(b1).sub(b0).scale_i64(a2));
                }
                i += 1;
            }
            (g0, g2)
        }
    }

    /// 8-wide AVX-512 Round-0 fold (`a_small: &[i64]`, `b: &[Q64Ext]`) for `prove_deg2_q64_small`!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn sumcheck_round0_fold_avx512(
        a_small: &[i64],
        b_src: &[Q64Ext],
        a_dst: &mut [Q64Ext],
        b_dst: &mut [Q64Ext],
        base: usize,
        r0: Q64Ext,
    ) {
        unsafe {
            let n = a_dst.len();
            let vr0 = _mm512_set1_epi64(r0.c0 as i64);
            let vr1 = _mm512_set1_epi64(r0.c1 as i64);
            let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let ap = a_small.as_ptr();
            let bp = b_src.as_ptr();
            let adp = a_dst.as_mut_ptr();
            let bdp = b_dst.as_mut_ptr();
            let n8 = n & !7;
            let mut off = 0usize;
            while off < n8 {
                let i = base + off;
                let aw0 = _mm512_loadu_si512(ap.add(2 * i) as *const __m512i);
                let aw1 = _mm512_loadu_si512(ap.add(2 * i + 8) as *const __m512i);
                let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
                let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
                let da_q = q64_from_i64_x8(_mm512_sub_epi64(a1_i, a0_i));
                let a0_q = q64_from_i64_x8(a0_i);
                let fa0 = q64_add_x8(a0_q, q64_mul_x8(vr0, da_q));
                let fa1 = q64_mul_x8(vr1, da_q);
                store8_q64ext_soa(adp.add(off), fa0, fa1);

                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));
                let db0 = q64_sub_x8(b1_0, b0_0);
                let db1 = q64_sub_x8(b1_1, b0_1);
                let (mb0, mb1) = q64ext_mul_x8(vr0, vr1, db0, db1);
                store8_q64ext_soa(bdp.add(off), q64_add_x8(b0_0, mb0), q64_add_x8(b0_1, mb1));
                off += 8;
            }
            while off < n {
                let i = base + off;
                let a0 = a_small[2 * i];
                let a1 = a_small[2 * i + 1];
                a_dst[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
                let b0 = b_src[2 * i];
                let b1 = b_src[2 * i + 1];
                b_dst[off] = b0.add(r0.mul(b1.sub(b0)));
                off += 1;
            }
        }
    }

    /// 8-wide AVX-512 `adjT` kernel for Bridge 1 (`c0..c0+8` contiguous in `aext`, `B8_W1 = 256` scaling)!
    /// Computes `out_chunk[dc * 2*ms + j] = sum_t ±aext[(k<<2) + c0 + dc]` and `out_chunk[dc * 2*ms + ms + j] = 256 * val`!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn adj_t_8cols_avx512(
        aext: &[Q64Ext],
        c0: usize,
        cs_pos: &[[u8; 40]],
        cs_sgn: &[[i8; 40]],
        out_chunk: &mut [Q64Ext],
        ms: usize,
    ) {
        debug_assert_eq!(out_chunk.len(), 8 * 2 * ms);
        let slot_stride = 2 * ms;
        unsafe {
            let v256 = _mm512_set1_epi64(256);
            let aext_ptr = aext.as_ptr();
            let mut val0 = [0u64; 8];
            let mut val1 = [0u64; 8];
            let mut sc0 = [0u64; 8];
            let mut sc1 = [0u64; 8];
            for j in 0..ms {
                let pos = &cs_pos[j];
                let sgn = &cs_sgn[j];
                let mut acc0 = _mm512_setzero_si512();
                let mut acc1 = _mm512_setzero_si512();
                for t in 0..40 {
                    let k = pos[t] as usize;
                    let sg = sgn[t];
                    let signed_s = if (k & 1) == 0 { sg } else { -sg };
                    let (v0, v1) = load8_q64ext_soa(aext_ptr.add((k << 2) + c0));
                    if signed_s > 0 {
                        acc0 = q64_add_x8(acc0, v0);
                        acc1 = q64_add_x8(acc1, v1);
                    } else {
                        acc0 = q64_sub_x8(acc0, v0);
                        acc1 = q64_sub_x8(acc1, v1);
                    }
                }
                let s0 = q64_mul_x8(acc0, v256);
                let s1 = q64_mul_x8(acc1, v256);
                _mm512_storeu_si512(val0.as_mut_ptr() as *mut __m512i, acc0);
                _mm512_storeu_si512(val1.as_mut_ptr() as *mut __m512i, acc1);
                _mm512_storeu_si512(sc0.as_mut_ptr() as *mut __m512i, s0);
                _mm512_storeu_si512(sc1.as_mut_ptr() as *mut __m512i, s1);
                for dc in 0..8 {
                    let base = dc * slot_stride + j;
                    out_chunk[base] = Q64Ext { c0: val0[dc], c1: val1[dc] };
                    out_chunk[base + ms] = Q64Ext { c0: sc0[dc], c1: sc1[dc] };
                }
            }
        }
    }

    // =========================================================================
    // 5. 8-wide AVX-512 31-bit Montgomery `S648` NTT (`ExactS648Mul64` `quot`)
    // =========================================================================

    /// 8-wide 31-bit Montgomery multiply: inputs `a, b in [0, p)` (`p < 2^31`) in low 32 bits of `u64` lanes!
    /// `pinv = -p^{-1} mod 2^32`. Returns `a * b * 2^{-32} mod p` in `[0, p)` (3 `vpmuludq`, ZERO divisions!).
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn mont31_mul_x8(a: __m512i, b: __m512i, vp: __m512i, vpinv: __m512i) -> __m512i {
        unsafe {
            let prod = _mm512_mul_epu32(a, b); // < p^2 < 2^62
            let m = _mm512_mul_epu32(prod, vpinv); // low 32 bits = (prod * pinv) mod 2^32
            let mp = _mm512_mul_epu32(m, vp);
            let t = _mm512_srli_epi64(_mm512_add_epi64(prod, mp), 32); // < 2p
            let ge = _mm512_cmpge_epu64_mask(t, vp);
            _mm512_mask_sub_epi64(t, ge, t, vp)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn mod31_add_x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
        unsafe {
            let s = _mm512_add_epi64(a, b);
            let ge = _mm512_cmpge_epu64_mask(s, vp);
            _mm512_mask_sub_epi64(s, ge, s, vp)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn mod31_sub_x8(a: __m512i, b: __m512i, vp: __m512i) -> __m512i {
        unsafe {
            let d = _mm512_sub_epi64(a, b);
            let lt = _mm512_cmplt_epu64_mask(a, b);
            _mm512_mask_add_epi64(d, lt, d, vp)
        }
    }

    /// 8-wide AVX-512 Montgomery radix-3 forward `S648` NTT!
    /// All twiddles (`w3_m`, `r3_a1_m`, `r3_a2_m`) are pre-scaled by `R = 2^32 mod p`.
    /// Input `buf: &mut [__m512i; 81]` holds Levels 0..2 output in standard `[0, p)` (or Montgomery form);
    /// Output is in the SAME domain (standard if inputs are standard, Montgomery if inputs are Montgomery)!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn ntt648_radix3_fwd_mont_avx512(
        buf: &mut [__m512i; S648_N81],
        p: u64,
        pinv: u64,
        w3_m: u64,
        r3_a1_m: &[Vec<[u64; 8]>; 4],
        r3_a2_m: &[Vec<[u64; 8]>; 4],
    ) {
        unsafe {
            let vp = _mm512_set1_epi64(p as i64);
            let vpinv = _mm512_set1_epi64(pinv as i64);
            let vw3 = _mm512_set1_epi64(w3_m as i64);
            let mut step = 27usize;
            for s in 0..4 {
                let n_blks = r3_a1_m[s].len();
                let stride = step * 3;
                for blk in 0..n_blks {
                    let a1 = _mm512_loadu_si512(r3_a1_m[s][blk].as_ptr() as *const __m512i);
                    let a2 = _mm512_loadu_si512(r3_a2_m[s][blk].as_ptr() as *const __m512i);
                    let base = blk * stride;
                    for j in 0..step {
                        let i0 = base + j;
                        let i1 = i0 + step;
                        let i2 = i1 + step;
                        let x0 = buf[i0];
                        let t1 = mont31_mul_x8(buf[i1], a1, vp, vpinv);
                        let t2 = mont31_mul_x8(buf[i2], a2, vp, vpinv);
                        let sum12 = mod31_add_x8(t1, t2, vp);
                        let y0 = mod31_add_x8(x0, sum12, vp);
                        let diff12 = mod31_sub_x8(t1, t2, vp);
                        let d = mont31_mul_x8(diff12, vw3, vp, vpinv);
                        let y1 = mod31_add_x8(mod31_sub_x8(x0, t2, vp), d, vp);
                        let y2 = mod31_sub_x8(mod31_sub_x8(x0, t1, vp), d, vp);
                        buf[i0] = y0;
                        buf[i1] = y1;
                        buf[i2] = y2;
                    }
                }
                step /= 3;
            }
        }
    }

    /// 8-wide AVX-512 Levels 0..2 + radix-3 forward `S648` NTT on `i16` coefficients, returning Montgomery-ready `[__m512i; 81]`!
    /// Twiddles `w6_m`, `l1_m`, `l2_m` are pre-scaled by `R = 2^32 mod p`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn ntt648_fwd_i16_avx512(
        coeffs: &[i16; S648_D],
        p: u64,
        pinv: u64,
        w6_m: u64,
        l1_m: [u64; 2],
        l2_m: [u64; 4],
        w3_m: u64,
        r3_a1_m: &[Vec<[u64; 8]>; 4],
        r3_a2_m: &[Vec<[u64; 8]>; 4],
    ) -> [__m512i; S648_N81] {
        unsafe {
            let mut buf = [_mm512_setzero_si512(); S648_N81];
            let p_i = p as i64;
            let mont_sc = |a: u64, b_m: u64| -> u64 {
                let prod = a * b_m;
                let m = ((prod as u32).wrapping_mul(pinv as u32)) as u64;
                let t = (prod + m * p) >> 32;
                if t >= p { t - p } else { t }
            };
            let add_p = |a: u64, b: u64| -> u64 {
                let s = a + b;
                if s >= p { s - p } else { s }
            };
            let sub_p = |a: u64, b: u64| -> u64 {
                if a >= b { a - b } else { a + p - b }
            };
            let mut row = [0u64; 8];
            for i in 0..S648_N81 {
                let mut v = [0u64; 8];
                for k in 0..8 {
                    let c = coeffs[i + S648_N81 * k] as i64;
                    v[k] = if c >= 0 { c as u64 } else { (c + p_i) as u64 };
                }
                let mut l0 = [0u64; 8];
                for j in 0..4 {
                    let a = v[j];
                    let b = v[j + 4];
                    let t = mont_sc(b, w6_m);
                    l0[j] = add_p(a, t);
                    l0[j + 4] = sub_p(add_p(a, b), t);
                }
                let mut l1 = [0u64; 8];
                for blk in 0..2 {
                    let z = l1_m[blk];
                    let base = blk * 4;
                    for j in 0..2 {
                        let a = l0[base + j];
                        let b = l0[base + j + 2];
                        let t = mont_sc(b, z);
                        l1[base + j] = add_p(a, t);
                        l1[base + j + 2] = sub_p(a, t);
                    }
                }
                for blk in 0..4 {
                    let z = l2_m[blk];
                    let base = blk * 2;
                    let a = l1[base];
                    let b = l1[base + 1];
                    let t = mont_sc(b, z);
                    row[base] = add_p(a, t);
                    row[base + 1] = sub_p(a, t);
                }
                buf[i] = _mm512_loadu_si512(row.as_ptr() as *const __m512i);
            }
            ntt648_radix3_fwd_mont_avx512(&mut buf, p, pinv, w3_m, r3_a1_m, r3_a2_m);
            buf
        }
    }

    /// 8-wide AVX-512 Levels 0..2 + radix-3 forward `S648` NTT on small `i64` coefficients (`|c| < p`)!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn ntt648_fwd_i64_avx512(
        coeffs: &[i64; S648_D],
        p: u64,
        pinv: u64,
        w6_m: u64,
        l1_m: [u64; 2],
        l2_m: [u64; 4],
        w3_m: u64,
        r3_a1_m: &[Vec<[u64; 8]>; 4],
        r3_a2_m: &[Vec<[u64; 8]>; 4],
    ) -> [__m512i; S648_N81] {
        unsafe {
            let mut buf = [_mm512_setzero_si512(); S648_N81];
            let p_i = p as i64;
            let mont_sc = |a: u64, b_m: u64| -> u64 {
                let prod = a * b_m;
                let m = ((prod as u32).wrapping_mul(pinv as u32)) as u64;
                let t = (prod + m * p) >> 32;
                if t >= p { t - p } else { t }
            };
            let add_p = |a: u64, b: u64| -> u64 {
                let s = a + b;
                if s >= p { s - p } else { s }
            };
            let sub_p = |a: u64, b: u64| -> u64 {
                if a >= b { a - b } else { a + p - b }
            };
            let mut row = [0u64; 8];
            for i in 0..S648_N81 {
                let mut v = [0u64; 8];
                for k in 0..8 {
                    let c = coeffs[i + S648_N81 * k];
                    v[k] = if c >= 0 && c < p_i {
                        c as u64
                    } else if c < 0 && c > -p_i {
                        (c + p_i) as u64
                    } else {
                        c.rem_euclid(p_i) as u64
                    };
                }
                let mut l0 = [0u64; 8];
                for j in 0..4 {
                    let a = v[j];
                    let b = v[j + 4];
                    let t = mont_sc(b, w6_m);
                    l0[j] = add_p(a, t);
                    l0[j + 4] = sub_p(add_p(a, b), t);
                }
                let mut l1 = [0u64; 8];
                for blk in 0..2 {
                    let z = l1_m[blk];
                    let base = blk * 4;
                    for j in 0..2 {
                        let a = l0[base + j];
                        let b = l0[base + j + 2];
                        let t = mont_sc(b, z);
                        l1[base + j] = add_p(a, t);
                        l1[base + j + 2] = sub_p(a, t);
                    }
                }
                for blk in 0..4 {
                    let z = l2_m[blk];
                    let base = blk * 2;
                    let a = l1[base];
                    let b = l1[base + 1];
                    let t = mont_sc(b, z);
                    row[base] = add_p(a, t);
                    row[base + 1] = sub_p(a, t);
                }
                buf[i] = _mm512_loadu_si512(row.as_ptr() as *const __m512i);
            }
            ntt648_radix3_fwd_mont_avx512(&mut buf, p, pinv, w3_m, r3_a1_m, r3_a2_m);
            buf
        }
    }

    /// 8-wide AVX-512 Montgomery MAC: `acc[i] = mod31_add(acc[i], mont31_mul(a[i], b[i]))` over all `i in 0..81`!
    /// Remember: if `a` and `b` are in standard `[0, p)` form, `mont31_mul(a, b) = a * b * R^{-1} mod p`,
    /// so multiply the final reduced accumulator ONCE by `R mod p` (only 81 ops total — ZERO extra muls in loop!!).
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn ntt648_mont_mac_avx512(
        acc: &mut [__m512i; S648_N81],
        a: &[__m512i; S648_N81],
        b: &[__m512i; S648_N81],
        p: u64,
        pinv: u64,
    ) {
        unsafe {
            let vp = _mm512_set1_epi64(p as i64);
            let vpinv = _mm512_set1_epi64(pinv as i64);
            for i in 0..S648_N81 {
                let prod = mont31_mul_x8(a[i], b[i], vp, vpinv);
                acc[i] = mod31_add_x8(acc[i], prod, vp);
            }
        }
    }

    // =========================================================================
    // 6. 8-wide AVX-512 `KN(32, 32)` Transpose & Verifier MLE Kernel
    //    Uses pre-signed 32 KiB L1 interleaved pairs (`[[c0, c1]; 2048]`)
    //    + 128-bit zero-gather loads + 128-bit carry-add -> ONE reduction per 32 blocks!
    // =========================================================================

    /// Compute 8 consecutive KN column dot products `(Pi^T eta)[x .. x+8]` using 4-column
    /// 128-bit interleaved loads (`_mm_loadu_si128` -> ZMM, ZERO `vpgatherqq` microcode stalls!)
    /// + 512-bit carry-count accumulation (`2.5x` faster on AMD Zen 5!).
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn kn_col8_dot_eta_x8(
        k0: u64,
        k1: u64,
        x_base: u64,
        eta_pair_ptr: *const __m128i,
    ) -> (__m512i, __m512i) {
        #[inline(always)]
        fn mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        #[inline(always)]
        fn col_words(k0: u64, d1: u64, d2: u64, x: u64) -> (u64, u64, u64) {
            let base = x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0;
            (mix(base), mix(base.wrapping_add(d1)), mix(base.wrapping_add(d2)))
        }
        unsafe {
            let d1 = k1 | 1;
            let d2 = (k1 ^ 0xA076_1D64_78BD_642F) | 1;
            let one = _mm512_set1_epi64(1);
            let zero = _mm512_setzero_si512();

            macro_rules! do_4cols {
                ($xb:expr) => {{
                    let (mut w00, mut w01, mut w02) = col_words(k0, d1, d2, $xb);
                    let (mut w10, mut w11, mut w12) = col_words(k0, d1, d2, $xb + 1);
                    let (mut w20, mut w21, mut w22) = col_words(k0, d1, d2, $xb + 2);
                    let (mut w30, mut w31, mut w32) = col_words(k0, d1, d2, $xb + 3);
                    let mut slo = zero;
                    let mut shi = zero;
                    macro_rules! step4 {
                        ($b:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {{
                            let v0 = _mm_loadu_si128(eta_pair_ptr.add(($b << 6) | ($i0 as usize)));
                            let v1 = _mm_loadu_si128(eta_pair_ptr.add(($b << 6) | ($i1 as usize)));
                            let v2 = _mm_loadu_si128(eta_pair_ptr.add(($b << 6) | ($i2 as usize)));
                            let v3 = _mm_loadu_si128(eta_pair_ptr.add(($b << 6) | ($i3 as usize)));
                            let lo256 = _mm256_inserti128_si256(_mm256_castsi128_si256(v0), v1, 1);
                            let hi256 = _mm256_inserti128_si256(_mm256_castsi128_si256(v2), v3, 1);
                            let v = _mm512_inserti64x4(_mm512_castsi256_si512(lo256), hi256, 1);
                            let nlo = _mm512_add_epi64(slo, v);
                            let c = _mm512_cmplt_epu64_mask(nlo, slo);
                            slo = nlo;
                            shi = _mm512_mask_add_epi64(shi, c, shi, one);
                        }};
                    }
                    for b in 0..10usize {
                        step4!(b, w00 & 63, w10 & 63, w20 & 63, w30 & 63);
                        w00 >>= 6;
                        w10 >>= 6;
                        w20 >>= 6;
                        w30 >>= 6;
                    }
                    for b in 10..20usize {
                        step4!(b, w01 & 63, w11 & 63, w21 & 63, w31 & 63);
                        w01 >>= 6;
                        w11 >>= 6;
                        w21 >>= 6;
                        w31 >>= 6;
                    }
                    for b in 20..30usize {
                        step4!(b, w02 & 63, w12 & 63, w22 & 63, w32 & 63);
                        w02 >>= 6;
                        w12 >>= 6;
                        w22 >>= 6;
                        w32 >>= 6;
                    }
                    let r0 = (w00 & 15) | ((w01 & 15) << 4) | ((w02 & 15) << 8);
                    let r1 = (w10 & 15) | ((w11 & 15) << 4) | ((w12 & 15) << 8);
                    let r2 = (w20 & 15) | ((w21 & 15) << 4) | ((w22 & 15) << 8);
                    let r3 = (w30 & 15) | ((w31 & 15) << 4) | ((w32 & 15) << 8);
                    step4!(30usize, r0 & 63, r1 & 63, r2 & 63, r3 & 63);
                    step4!(
                        31usize,
                        (r0 >> 6) & 63,
                        (r1 >> 6) & 63,
                        (r2 >> 6) & 63,
                        (r3 >> 6) & 63
                    );
                    q64_reduce128_x8(slo, shi)
                }};
            }

            let lo4 = do_4cols!(x_base);
            let hi4 = do_4cols!(x_base + 4);
            let idx_c0 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_c1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            (
                _mm512_permutex2var_epi64(lo4, idx_c0, hi4),
                _mm512_permutex2var_epi64(lo4, idx_c1, hi4),
            )
        }
    }

    /// 8-wide AVX-512 `dst[off] += (Pi^T eta_signed)[x_base + off]` for `off in 0..dst.len()`!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn kn_add_scaled_transpose_avx512(
        k0: u64,
        k1: u64,
        x_base: usize,
        eta_pair: &[[u64; 2]; 2048],
        dst: &mut [Q64Ext],
    ) {
        unsafe {
            let n = dst.len();
            let n8 = n & !7;
            let ep = eta_pair.as_ptr() as *const __m128i;
            let dp = dst.as_mut_ptr();
            let mut off = 0usize;
            while off < n8 {
                let (c0, c1) = kn_col8_dot_eta_x8(k0, k1, (x_base + off) as u64, ep);
                let (d0, d1) = load8_q64ext_soa(dp.add(off));
                store8_q64ext_soa(dp.add(off), q64_add_x8(d0, c0), q64_add_x8(d1, c1));
                off += 8;
            }
            // Tail (`< 8` elements)
            while off < n {
                let x = (x_base + off) as u64;
                let (c0, c1) = kn_col8_dot_eta_x8(k0, k1, x, ep);
                let mut t0 = [0u64; 8];
                let mut t1 = [0u64; 8];
                _mm512_storeu_si512(t0.as_mut_ptr() as *mut __m512i, c0);
                _mm512_storeu_si512(t1.as_mut_ptr() as *mut __m512i, c1);
                let rem = n - off;
                for r in 0..rem {
                    dst[off + r] = dst[off + r].add(Q64Ext { c0: t0[r], c1: t1[r] });
                }
                break;
            }
        }
    }

    /// 8-wide AVX-512 verifier block evaluation: `sum_{off=0..len} (Pi^T eta)[x_base + off] * eq_lo[off]`!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn kn_eval_transpose_block_avx512(
        k0: u64,
        k1: u64,
        x_base: usize,
        len: usize,
        eta_pair: &[[u64; 2]; 2048],
        eq_lo: &[Q64Ext],
    ) -> Q64Ext {
        unsafe {
            let ep = eta_pair.as_ptr() as *const __m128i;
            let eqp = eq_lo.as_ptr();
            let mut acc0 = _mm512_setzero_si512();
            let mut acc1 = _mm512_setzero_si512();
            let n8 = len & !7;
            let mut off = 0usize;
            while off < n8 {
                let (c0, c1) = kn_col8_dot_eta_x8(k0, k1, (x_base + off) as u64, ep);
                let (q0, q1) = load8_q64ext_soa(eqp.add(off));
                let (p0, p1) = q64ext_mul_x8(c0, c1, q0, q1);
                acc0 = q64_add_x8(acc0, p0);
                acc1 = q64_add_x8(acc1, p1);
                off += 8;
            }
            let mut out = Q64Ext {
                c0: hsum_q64_x8(acc0),
                c1: hsum_q64_x8(acc1),
            };
            if off < len {
                let (c0, c1) = kn_col8_dot_eta_x8(k0, k1, (x_base + off) as u64, ep);
                let mut t0 = [0u64; 8];
                let mut t1 = [0u64; 8];
                _mm512_storeu_si512(t0.as_mut_ptr() as *mut __m512i, c0);
                _mm512_storeu_si512(t1.as_mut_ptr() as *mut __m512i, c1);
                for r in 0..(len - off) {
                    out = out.add(Q64Ext { c0: t0[r], c1: t1[r] }.mul(eq_lo[off + r]));
                }
            }
            out
        }
    }

    /// 8-wide AVX-512 linear combination of leaf `R_q` polynomials weighted by `eq_leaf: &[Q64Ext]`:
    /// `out[i] = sum_{j=0..eq_leaf.len()} eq_leaf[j] * leaf_ext[j][128 + i] (mod Q64_P)`.
    ///
    /// Uses deferred 3-limb (`ll, mid, hh`) carry-count accumulation so only ONE Crandall
    /// reduction per 8-lane block is performed across the entire leaf!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_leaf_comb_avx512(
        leaf_ext: &[[u64; 2 * R128_D]],
        eq_leaf: &[Q64Ext],
        out: &mut [Q64Ext; R128_D],
    ) {
        debug_assert!(eq_leaf.len() <= 65536);
        unsafe {
            let zero = _mm512_setzero_si512();
            let one = _mm512_set1_epi64(1);
            let v59 = _mm512_set1_epi64(Q64_C as i64);
            let v3481 = _mm512_set1_epi64((Q64_C * Q64_C) as i64);
            let mut c0_buf = [0u64; R128_D];
            let mut c1_buf = [0u64; R128_D];

            macro_rules! lazy_mac_limb {
                ($s:ident, $c:ident, $p:expr) => {{
                    let n = _mm512_add_epi64($s, $p);
                    let m = _mm512_cmplt_epu64_mask(n, $s);
                    $s = n;
                    $c = _mm512_mask_add_epi64($c, m, $c, one);
                }};
            }

            macro_rules! fold_lazy_q64 {
                ($s_ll:expr, $c_ll:expr, $s_mid:expr, $c_mid:expr, $s_hh:expr, $c_hh:expr) => {{
                    let mid_lo = _mm512_slli_epi64($s_mid, 32);
                    let mid_hi = _mm512_srli_epi64($s_mid, 32);
                    let lo0 = _mm512_add_epi64($s_ll, mid_lo);
                    let c_lo0 = _mm512_cmplt_epu64_mask(lo0, $s_ll);
                    let t0 = _mm512_add_epi64($c_ll, mid_hi);
                    let t1 = _mm512_add_epi64(t0, _mm512_slli_epi64($c_mid, 32));
                    let t2 = _mm512_add_epi64(t1, _mm512_mul_epu32($c_hh, v59));
                    let t_extra = _mm512_mask_add_epi64(t2, c_lo0, t2, one);
                    let hi_sum = _mm512_add_epi64($s_hh, t_extra);
                    let c_hi = _mm512_cmplt_epu64_mask(hi_sum, $s_hh);
                    let red = q64_reduce128_x8(lo0, hi_sum);
                    let extra_hi = _mm512_maskz_mov_epi64(c_hi, v3481);
                    q64_add_x8(red, extra_hi)
                }};
            }

            // Process 16 coefficients (2 ZMM blocks) per pass -> 24 live ZMMs, zero spills!
            for blk_pair in 0..(R128_D / 16) {
                let off0 = R128_D + blk_pair * 16;
                let off1 = off0 + 8;

                let mut ll0a = zero; let mut cll0a = zero;
                let mut md0a = zero; let mut cmd0a = zero;
                let mut hh0a = zero; let mut chh0a = zero;
                let mut ll1a = zero; let mut cll1a = zero;
                let mut md1a = zero; let mut cmd1a = zero;
                let mut hh1a = zero; let mut chh1a = zero;

                let mut ll0b = zero; let mut cll0b = zero;
                let mut md0b = zero; let mut cmd0b = zero;
                let mut hh0b = zero; let mut chh0b = zero;
                let mut ll1b = zero; let mut cll1b = zero;
                let mut md1b = zero; let mut cmd1b = zero;
                let mut hh1b = zero; let mut chh1b = zero;

                for (j, &ej) in eq_leaf.iter().enumerate() {
                    if ej.c0 == 0 && ej.c1 == 0 {
                        continue;
                    }
                    let e0_lo = _mm512_set1_epi64((ej.c0 & 0xFFFF_FFFF) as i64);
                    let e0_hi = _mm512_set1_epi64((ej.c0 >> 32) as i64);
                    let e1_lo = _mm512_set1_epi64((ej.c1 & 0xFFFF_FFFF) as i64);
                    let e1_hi = _mm512_set1_epi64((ej.c1 >> 32) as i64);

                    let rp = leaf_ext.get_unchecked(j).as_ptr();
                    let va = _mm512_loadu_si512(rp.add(off0) as *const __m512i);
                    let va_hi = _mm512_srli_epi64(va, 32);
                    lazy_mac_limb!(ll0a, cll0a, _mm512_mul_epu32(va, e0_lo));
                    lazy_mac_limb!(md0a, cmd0a, _mm512_mul_epu32(va, e0_hi));
                    lazy_mac_limb!(md0a, cmd0a, _mm512_mul_epu32(va_hi, e0_lo));
                    lazy_mac_limb!(hh0a, chh0a, _mm512_mul_epu32(va_hi, e0_hi));
                    lazy_mac_limb!(ll1a, cll1a, _mm512_mul_epu32(va, e1_lo));
                    lazy_mac_limb!(md1a, cmd1a, _mm512_mul_epu32(va, e1_hi));
                    lazy_mac_limb!(md1a, cmd1a, _mm512_mul_epu32(va_hi, e1_lo));
                    lazy_mac_limb!(hh1a, chh1a, _mm512_mul_epu32(va_hi, e1_hi));

                    let vb = _mm512_loadu_si512(rp.add(off1) as *const __m512i);
                    let vb_hi = _mm512_srli_epi64(vb, 32);
                    lazy_mac_limb!(ll0b, cll0b, _mm512_mul_epu32(vb, e0_lo));
                    lazy_mac_limb!(md0b, cmd0b, _mm512_mul_epu32(vb, e0_hi));
                    lazy_mac_limb!(md0b, cmd0b, _mm512_mul_epu32(vb_hi, e0_lo));
                    lazy_mac_limb!(hh0b, chh0b, _mm512_mul_epu32(vb_hi, e0_hi));
                    lazy_mac_limb!(ll1b, cll1b, _mm512_mul_epu32(vb, e1_lo));
                    lazy_mac_limb!(md1b, cmd1b, _mm512_mul_epu32(vb, e1_hi));
                    lazy_mac_limb!(md1b, cmd1b, _mm512_mul_epu32(vb_hi, e1_lo));
                    lazy_mac_limb!(hh1b, chh1b, _mm512_mul_epu32(vb_hi, e1_hi));
                }

                let r0a = fold_lazy_q64!(ll0a, cll0a, md0a, cmd0a, hh0a, chh0a);
                let r1a = fold_lazy_q64!(ll1a, cll1a, md1a, cmd1a, hh1a, chh1a);
                let r0b = fold_lazy_q64!(ll0b, cll0b, md0b, cmd0b, hh0b, chh0b);
                let r1b = fold_lazy_q64!(ll1b, cll1b, md1b, cmd1b, hh1b, chh1b);

                let dst_off = blk_pair * 16;
                _mm512_storeu_si512(c0_buf.as_mut_ptr().add(dst_off) as *mut __m512i, r0a);
                _mm512_storeu_si512(c1_buf.as_mut_ptr().add(dst_off) as *mut __m512i, r1a);
                _mm512_storeu_si512(c0_buf.as_mut_ptr().add(dst_off + 8) as *mut __m512i, r0b);
                _mm512_storeu_si512(c1_buf.as_mut_ptr().add(dst_off + 8) as *mut __m512i, r1b);
            }
            for i in 0..R128_D {
                out[i] = Q64Ext {
                    c0: c0_buf[i],
                    c1: c1_buf[i],
                };
            }
        }
    }

    /// 8-wide AVX-512 exact IEEE-754 `Challenge128` operator-norm check (`||M_c||_op <= 12.0`).
    /// Uses transposed `cos_t[idx][k], sin_t[idx][k]` tables so all 64 roots stay in 16 ZMMs
    /// and summation order over `t = 0..32` is bit-identical to the scalar reference!
    #[target_feature(enable = "avx512f")]
    pub unsafe fn c128_op_norm_le_12_avx512(
        nz_idx: &[u8; 32],
        nz_sgn: &[i8; 32],
        cos_t: &[[f64; 64]; 128],
        sin_t: &[[f64; 64]; 128],
    ) -> bool {
        unsafe {
            let z = _mm512_setzero_pd();
            let mut re0 = z; let mut re1 = z; let mut re2 = z; let mut re3 = z;
            let mut re4 = z; let mut re5 = z; let mut re6 = z; let mut re7 = z;
            let mut im0 = z; let mut im1 = z; let mut im2 = z; let mut im3 = z;
            let mut im4 = z; let mut im5 = z; let mut im6 = z; let mut im7 = z;

            for t in 0..32 {
                let idx = *nz_idx.get_unchecked(t) as usize;
                let cp = cos_t.get_unchecked(idx).as_ptr();
                let sp = sin_t.get_unchecked(idx).as_ptr();
                let c0 = _mm512_loadu_pd(cp.add(0));  let s0 = _mm512_loadu_pd(sp.add(0));
                let c1 = _mm512_loadu_pd(cp.add(8));  let s1 = _mm512_loadu_pd(sp.add(8));
                let c2 = _mm512_loadu_pd(cp.add(16)); let s2 = _mm512_loadu_pd(sp.add(16));
                let c3 = _mm512_loadu_pd(cp.add(24)); let s3 = _mm512_loadu_pd(sp.add(24));
                let c4 = _mm512_loadu_pd(cp.add(32)); let s4 = _mm512_loadu_pd(sp.add(32));
                let c5 = _mm512_loadu_pd(cp.add(40)); let s5 = _mm512_loadu_pd(sp.add(40));
                let c6 = _mm512_loadu_pd(cp.add(48)); let s6 = _mm512_loadu_pd(sp.add(48));
                let c7 = _mm512_loadu_pd(cp.add(56)); let s7 = _mm512_loadu_pd(sp.add(56));
                if *nz_sgn.get_unchecked(t) > 0 {
                    re0 = _mm512_add_pd(re0, c0); im0 = _mm512_add_pd(im0, s0);
                    re1 = _mm512_add_pd(re1, c1); im1 = _mm512_add_pd(im1, s1);
                    re2 = _mm512_add_pd(re2, c2); im2 = _mm512_add_pd(im2, s2);
                    re3 = _mm512_add_pd(re3, c3); im3 = _mm512_add_pd(im3, s3);
                    re4 = _mm512_add_pd(re4, c4); im4 = _mm512_add_pd(im4, s4);
                    re5 = _mm512_add_pd(re5, c5); im5 = _mm512_add_pd(im5, s5);
                    re6 = _mm512_add_pd(re6, c6); im6 = _mm512_add_pd(im6, s6);
                    re7 = _mm512_add_pd(re7, c7); im7 = _mm512_add_pd(im7, s7);
                } else {
                    re0 = _mm512_sub_pd(re0, c0); im0 = _mm512_sub_pd(im0, s0);
                    re1 = _mm512_sub_pd(re1, c1); im1 = _mm512_sub_pd(im1, s1);
                    re2 = _mm512_sub_pd(re2, c2); im2 = _mm512_sub_pd(im2, s2);
                    re3 = _mm512_sub_pd(re3, c3); im3 = _mm512_sub_pd(im3, s3);
                    re4 = _mm512_sub_pd(re4, c4); im4 = _mm512_sub_pd(im4, s4);
                    re5 = _mm512_sub_pd(re5, c5); im5 = _mm512_sub_pd(im5, s5);
                    re6 = _mm512_sub_pd(re6, c6); im6 = _mm512_sub_pd(im6, s6);
                    re7 = _mm512_sub_pd(re7, c7); im7 = _mm512_sub_pd(im7, s7);
                }
            }

            let lim = _mm512_set1_pd(144.0);
            let m0 = _mm512_add_pd(_mm512_mul_pd(re0, re0), _mm512_mul_pd(im0, im0));
            let m1 = _mm512_add_pd(_mm512_mul_pd(re1, re1), _mm512_mul_pd(im1, im1));
            let m2 = _mm512_add_pd(_mm512_mul_pd(re2, re2), _mm512_mul_pd(im2, im2));
            let m3 = _mm512_add_pd(_mm512_mul_pd(re3, re3), _mm512_mul_pd(im3, im3));
            let m4 = _mm512_add_pd(_mm512_mul_pd(re4, re4), _mm512_mul_pd(im4, im4));
            let m5 = _mm512_add_pd(_mm512_mul_pd(re5, re5), _mm512_mul_pd(im5, im5));
            let m6 = _mm512_add_pd(_mm512_mul_pd(re6, re6), _mm512_mul_pd(im6, im6));
            let m7 = _mm512_add_pd(_mm512_mul_pd(re7, re7), _mm512_mul_pd(im7, im7));

            let mx = _mm512_max_pd(
                _mm512_max_pd(_mm512_max_pd(m0, m1), _mm512_max_pd(m2, m3)),
                _mm512_max_pd(_mm512_max_pd(m4, m5), _mm512_max_pd(m6, m7)),
            );
            _mm512_cmp_pd_mask::<_CMP_GT_OQ>(mx, lim) == 0
        }
    }

    /// 8-wide AVX-512 `w_row` binary-evaluation adjoint accumulation:
    /// For each `c in 0..162`, adds `(-1)^c * sum_{b in bits} alpha_e_ext[b + c]` into `row_w[(c << 2) + u]`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn add_alpha_e_row_weights_avx512(
        ae_c0: &[u64; 324],
        ae_c1: &[u64; 324],
        bits: &[usize],
        row_w: &mut [Q64Ext; S648_D],
        u: usize,
    ) {
        unsafe {
            let one = _mm512_set1_epi64(1);
            let p0 = ae_c0.as_ptr();
            let p1 = ae_c1.as_ptr();
            let mut c_blk = 0usize;
            while c_blk < 160 {
                let mut s0_lo = _mm512_setzero_si512();
                let mut s0_hi = _mm512_setzero_si512();
                let mut s1_lo = _mm512_setzero_si512();
                let mut s1_hi = _mm512_setzero_si512();
                for &b in bits {
                    let off = b + c_blk;
                    let v0 = _mm512_loadu_si512(p0.add(off) as *const __m512i);
                    let v1 = _mm512_loadu_si512(p1.add(off) as *const __m512i);
                    let n0 = _mm512_add_epi64(s0_lo, v0);
                    let m0 = _mm512_cmplt_epu64_mask(n0, s0_lo);
                    s0_lo = n0;
                    s0_hi = _mm512_mask_add_epi64(s0_hi, m0, s0_hi, one);
                    let n1 = _mm512_add_epi64(s1_lo, v1);
                    let m1 = _mm512_cmplt_epu64_mask(n1, s1_lo);
                    s1_lo = n1;
                    s1_hi = _mm512_mask_add_epi64(s1_hi, m1, s1_hi, one);
                }
                let r0 = q64_reduce128_x8(s0_lo, s0_hi);
                let r1 = q64_reduce128_x8(s1_lo, s1_hi);
                let mut t0 = [0u64; 8];
                let mut t1 = [0u64; 8];
                _mm512_storeu_si512(t0.as_mut_ptr() as *mut __m512i, r0);
                _mm512_storeu_si512(t1.as_mut_ptr() as *mut __m512i, r1);
                for k in 0..8 {
                    let c = c_blk + k;
                    let v = Q64Ext { c0: t0[k], c1: t1[k] };
                    let sv = if (c & 1) == 0 { v } else { v.neg() };
                    row_w[(c << 2) + u] = row_w[(c << 2) + u].add(sv);
                }
                c_blk += 8;
            }
            for c in 160..162 {
                let mut acc = crate::field::q64::Q64ExtAcc::ZERO;
                for &b in bits {
                    acc.add_assign(Q64Ext {
                        c0: *ae_c0.get_unchecked(b + c),
                        c1: *ae_c1.get_unchecked(b + c),
                    });
                }
                let v = acc.finalize();
                let sv = if (c & 1) == 0 { v } else { v.neg() };
                row_w[(c << 2) + u] = row_w[(c << 2) + u].add(sv);
            }
        }
    }

    /// Zero-NTT, zero-multiply L1-tiled AVX-512 sparse one-hot Ajtai leaf accumulator
    /// over $R_q = \Z_q[Y]/(Y^{128} + 1)$ ($q = 2^{64} - 59$).
    ///
    /// Processes `ops` in L1d-resident tiles of 128 ops (~16 polynomials = 32 KiB) so each
    /// `table[poly_idx]` is fetched once and stays hot in L1d across both 64-lane halves.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64_sparse_leaf_acc_avx512(
        table: &[[u64; 2 * R128_D]],
        ops: &[(u16, u8)],
        out: &mut [u64; R128_D],
    ) {
        unsafe {
            let one = _mm512_set1_epi64(1);
            let mut acc_lo = [0u64; R128_D];
            let mut acc_hi = [0u64; R128_D];

            macro_rules! acc_lane {
                ($lo:ident, $hi:ident, $ptr:expr, $off:expr) => {{
                    let v = _mm512_loadu_si512($ptr.add($off) as *const __m512i);
                    let n = _mm512_add_epi64($lo, v);
                    let c = _mm512_cmplt_epu64_mask(n, $lo);
                    $lo = n;
                    $hi = _mm512_mask_add_epi64($hi, c, $hi, one);
                }};
            }

            for tile in ops.chunks(128) {
                for half in [0usize, 64usize] {
                    let lo_ptr = acc_lo.as_mut_ptr().add(half);
                    let hi_ptr = acc_hi.as_mut_ptr().add(half);
                    let mut lo0 = _mm512_loadu_si512(lo_ptr.add(0) as *const __m512i);
                    let mut lo1 = _mm512_loadu_si512(lo_ptr.add(8) as *const __m512i);
                    let mut lo2 = _mm512_loadu_si512(lo_ptr.add(16) as *const __m512i);
                    let mut lo3 = _mm512_loadu_si512(lo_ptr.add(24) as *const __m512i);
                    let mut lo4 = _mm512_loadu_si512(lo_ptr.add(32) as *const __m512i);
                    let mut lo5 = _mm512_loadu_si512(lo_ptr.add(40) as *const __m512i);
                    let mut lo6 = _mm512_loadu_si512(lo_ptr.add(48) as *const __m512i);
                    let mut lo7 = _mm512_loadu_si512(lo_ptr.add(56) as *const __m512i);
                    let mut hi0 = _mm512_loadu_si512(hi_ptr.add(0) as *const __m512i);
                    let mut hi1 = _mm512_loadu_si512(hi_ptr.add(8) as *const __m512i);
                    let mut hi2 = _mm512_loadu_si512(hi_ptr.add(16) as *const __m512i);
                    let mut hi3 = _mm512_loadu_si512(hi_ptr.add(24) as *const __m512i);
                    let mut hi4 = _mm512_loadu_si512(hi_ptr.add(32) as *const __m512i);
                    let mut hi5 = _mm512_loadu_si512(hi_ptr.add(40) as *const __m512i);
                    let mut hi6 = _mm512_loadu_si512(hi_ptr.add(48) as *const __m512i);
                    let mut hi7 = _mm512_loadu_si512(hi_ptr.add(56) as *const __m512i);

                    for &(poly_idx, off) in tile {
                        let ptr = table
                            .get_unchecked(poly_idx as usize)
                            .as_ptr()
                            .add(off as usize + half);
                        acc_lane!(lo0, hi0, ptr, 0);
                        acc_lane!(lo1, hi1, ptr, 8);
                        acc_lane!(lo2, hi2, ptr, 16);
                        acc_lane!(lo3, hi3, ptr, 24);
                        acc_lane!(lo4, hi4, ptr, 32);
                        acc_lane!(lo5, hi5, ptr, 40);
                        acc_lane!(lo6, hi6, ptr, 48);
                        acc_lane!(lo7, hi7, ptr, 56);
                    }

                    _mm512_storeu_si512(lo_ptr.add(0) as *mut __m512i, lo0);
                    _mm512_storeu_si512(lo_ptr.add(8) as *mut __m512i, lo1);
                    _mm512_storeu_si512(lo_ptr.add(16) as *mut __m512i, lo2);
                    _mm512_storeu_si512(lo_ptr.add(24) as *mut __m512i, lo3);
                    _mm512_storeu_si512(lo_ptr.add(32) as *mut __m512i, lo4);
                    _mm512_storeu_si512(lo_ptr.add(40) as *mut __m512i, lo5);
                    _mm512_storeu_si512(lo_ptr.add(48) as *mut __m512i, lo6);
                    _mm512_storeu_si512(lo_ptr.add(56) as *mut __m512i, lo7);
                    _mm512_storeu_si512(hi_ptr.add(0) as *mut __m512i, hi0);
                    _mm512_storeu_si512(hi_ptr.add(8) as *mut __m512i, hi1);
                    _mm512_storeu_si512(hi_ptr.add(16) as *mut __m512i, hi2);
                    _mm512_storeu_si512(hi_ptr.add(24) as *mut __m512i, hi3);
                    _mm512_storeu_si512(hi_ptr.add(32) as *mut __m512i, hi4);
                    _mm512_storeu_si512(hi_ptr.add(40) as *mut __m512i, hi5);
                    _mm512_storeu_si512(hi_ptr.add(48) as *mut __m512i, hi6);
                    _mm512_storeu_si512(hi_ptr.add(56) as *mut __m512i, hi7);
                }
            }

            for blk in 0..(R128_D / 8) {
                let off = blk * 8;
                let lo = _mm512_loadu_si512(acc_lo.as_ptr().add(off) as *const __m512i);
                let hi = _mm512_loadu_si512(acc_hi.as_ptr().add(off) as *const __m512i);
                _mm512_storeu_si512(
                    out.as_mut_ptr().add(off) as *mut __m512i,
                    q64_reduce128_x8(lo, hi),
                );
            }
        }
    }

    /// 8-wide AVX-512 negacyclic convolution + inner product `<a * b mod (Y^128 + 1), target>`
    /// over `Q64Ext` (`F_q[u]/(u^2 - 2)`), where `b_ext_c0/c1` hold `[-b || +b]` (`256` u64s).
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64ext_negacyclic_conv_dot_avx512(
        a: &[Q64Ext; R128_D],
        b_ext_c0: &[u64; 2 * R128_D],
        b_ext_c1: &[u64; 2 * R128_D],
        target: &[Q64Ext; R128_D],
    ) -> Q64Ext {
        use crate::field::q64::{q_add, Q64ExtAcc};
        unsafe {
            let mut conv_c0 = [0u64; R128_D];
            let mut conv_c1 = [0u64; R128_D];
            let zero = _mm512_setzero_si512();

            for half in [0usize, 64usize] {
                let mut r0 = [zero; 8];
                let mut r1 = [zero; 8];
                for shift in 0..R128_D {
                    let av = a[shift];
                    if av.c0 == 0 && av.c1 == 0 {
                        continue;
                    }
                    let va0 = _mm512_set1_epi64(av.c0 as i64);
                    let va1 = _mm512_set1_epi64(av.c1 as i64);
                    let va1_2 = _mm512_set1_epi64(q_add(av.c1, av.c1) as i64);
                    let off = R128_D - shift + half;
                    let p0 = b_ext_c0.as_ptr().add(off);
                    let p1 = b_ext_c1.as_ptr().add(off);
                    for blk in 0..8usize {
                        let vb0 = _mm512_loadu_si512(p0.add(blk * 8) as *const __m512i);
                        let vb1 = _mm512_loadu_si512(p1.add(blk * 8) as *const __m512i);
                        let c0_term = q64_add_x8(q64_mul_x8(va0, vb0), q64_mul_x8(va1_2, vb1));
                        let c1_term = q64_add_x8(q64_mul_x8(va0, vb1), q64_mul_x8(va1, vb0));
                        r0[blk] = q64_add_x8(r0[blk], c0_term);
                        r1[blk] = q64_add_x8(r1[blk], c1_term);
                    }
                }
                for blk in 0..8usize {
                    _mm512_storeu_si512(
                        conv_c0.as_mut_ptr().add(half + blk * 8) as *mut __m512i,
                        r0[blk],
                    );
                    _mm512_storeu_si512(
                        conv_c1.as_mut_ptr().add(half + blk * 8) as *mut __m512i,
                        r1[blk],
                    );
                }
            }

            let mut acc = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                acc.add_mul(
                    Q64Ext {
                        c0: conv_c0[i],
                        c1: conv_c1[i],
                    },
                    target[i],
                );
            }
            acc.finalize()
        }
    }

    /// 16-wide AVX-512 `i32` register-resident sparse one-hot challenge folding:
    /// computes `out = sum_{(j, off) in ops} cs_ext[j][off .. off + 128]` using 8 ZMM `vpaddd`
    /// registers (holding all 128 coefficients simultaneously with zero branches!).
    #[target_feature(enable = "avx512f")]
    pub unsafe fn fold_one_hot_i32_avx512(
        cs_ext: &[[i32; 2 * R128_D]],
        ops: &[(u16, u8)],
        out: &mut [i64; R128_D],
    ) {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut a4 = zero;
            let mut a5 = zero;
            let mut a6 = zero;
            let mut a7 = zero;

            for &(col_j, off) in ops {
                let ptr = cs_ext
                    .get_unchecked(col_j as usize)
                    .as_ptr()
                    .add(off as usize);
                a0 = _mm512_add_epi32(a0, _mm512_loadu_si512(ptr.add(0) as *const __m512i));
                a1 = _mm512_add_epi32(a1, _mm512_loadu_si512(ptr.add(16) as *const __m512i));
                a2 = _mm512_add_epi32(a2, _mm512_loadu_si512(ptr.add(32) as *const __m512i));
                a3 = _mm512_add_epi32(a3, _mm512_loadu_si512(ptr.add(48) as *const __m512i));
                a4 = _mm512_add_epi32(a4, _mm512_loadu_si512(ptr.add(64) as *const __m512i));
                a5 = _mm512_add_epi32(a5, _mm512_loadu_si512(ptr.add(80) as *const __m512i));
                a6 = _mm512_add_epi32(a6, _mm512_loadu_si512(ptr.add(96) as *const __m512i));
                a7 = _mm512_add_epi32(a7, _mm512_loadu_si512(ptr.add(112) as *const __m512i));
            }

            let mut tmp = [0i32; R128_D];
            _mm512_storeu_si512(tmp.as_mut_ptr().add(0) as *mut __m512i, a0);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(16) as *mut __m512i, a1);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(32) as *mut __m512i, a2);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(48) as *mut __m512i, a3);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(64) as *mut __m512i, a4);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(80) as *mut __m512i, a5);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(96) as *mut __m512i, a6);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(112) as *mut __m512i, a7);
            for i in 0..R128_D {
                out[i] = tmp[i] as i64;
            }
        }
    }

    // =========================================================================
    // 7. Generic Power-of-2 Goldilocks Harvey NTT (`GlNttPlan`, n >= 16)
    //    + 8-wide AVX-512 `Gl2` (`u^2 - 7`) Sumcheck Eval & Fold Kernels
    // =========================================================================

    /// 8-wide AVX-512 Cooley-Tukey Harvey forward negacyclic Goldilocks NTT
    /// (leaves outputs in non-canonical `[0, 2^64)` mod `GOLDILOCKS_P`).
    /// Works for any power-of-2 `n >= 16`, supporting both full (`start_len = n/2, start_step = 1`)
    /// and zero-half (`start_len = n/4, start_step = 2`) entry points!
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_ntt_ct_fwd_avx512(
        a: &mut [u64],
        tw: &[u64],
        mut len: usize,
        mut step: usize,
    ) {
        unsafe {
            let ptr = a.as_mut_ptr();
            let twp = tw.as_ptr();
            while len >= 8 {
                for s in 0..step {
                    let vw = _mm512_set1_epi64(*twp.add(step + s) as i64);
                    let base = 2 * s * len;
                    let mut j = 0usize;
                    while j < len {
                        let p0 = ptr.add(base + j);
                        let p1 = ptr.add(base + len + j);
                        let u = _mm512_loadu_si512(p0 as *const __m512i);
                        let w = _mm512_loadu_si512(p1 as *const __m512i);
                        let v = gl_mul_nc_x8(w, vw);
                        _mm512_storeu_si512(p0 as *mut __m512i, gl_add_nc_x8(u, v));
                        _mm512_storeu_si512(p1 as *mut __m512i, gl_sub_nc_x8(u, v));
                        j += 8;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 4 {
                for s in 0..step {
                    let w = *twp.add(step + s);
                    let base = 8 * s;
                    for j in 0..4 {
                        let p0 = ptr.add(base + j);
                        let p1 = ptr.add(base + 4 + j);
                        let u = *p0;
                        let v = gl_mul_nc(*p1, w);
                        *p0 = gl_add_nc(u, v);
                        *p1 = gl_sub_nc(u, v);
                    }
                }
                len = 2;
                step <<= 1;
            }
            if len == 2 {
                for s in 0..step {
                    let w = *twp.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = gl_mul_nc(*ptr.add(base + 2), w);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_sub_nc(u0, v0);
                    let u1 = *ptr.add(base + 1);
                    let v1 = gl_mul_nc(*ptr.add(base + 3), w);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_sub_nc(u1, v1);
                }
                len = 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *twp.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = gl_mul_nc(*ptr.add(base + 1), w);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_sub_nc(u, v);
                }
            }
        }
    }

    /// 8-wide AVX-512 Gentleman-Sande inverse negacyclic Goldilocks NTT (canonical output in `[0, p)`).
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl_ntt_gs_inv_avx512(a: &mut [u64], tw: &[u64], n_inv: u64) {
        unsafe {
            let n = a.len();
            let ptr = a.as_mut_ptr();
            let twp = tw.as_ptr();
            let mut step = n >> 1;
            // len = 1
            for s in 0..step {
                let w = *twp.add(step + s);
                let base = 2 * s;
                let u = *ptr.add(base);
                let v = *ptr.add(base + 1);
                *ptr.add(base) = gl_add_nc(u, v);
                *ptr.add(base + 1) = gl_mul_nc(gl_sub_nc(u, v), w);
            }
            step >>= 1;
            // len = 2
            for s in 0..step {
                let w = *twp.add(step + s);
                let base = 4 * s;
                let u0 = *ptr.add(base);
                let v0 = *ptr.add(base + 2);
                *ptr.add(base) = gl_add_nc(u0, v0);
                *ptr.add(base + 2) = gl_mul_nc(gl_sub_nc(u0, v0), w);
                let u1 = *ptr.add(base + 1);
                let v1 = *ptr.add(base + 3);
                *ptr.add(base + 1) = gl_add_nc(u1, v1);
                *ptr.add(base + 3) = gl_mul_nc(gl_sub_nc(u1, v1), w);
            }
            step >>= 1;
            // len = 4
            for s in 0..step {
                let w = *twp.add(step + s);
                let base = 8 * s;
                for j in 0..4 {
                    let p0 = ptr.add(base + j);
                    let p1 = ptr.add(base + 4 + j);
                    let u = *p0;
                    let v = *p1;
                    *p0 = gl_add_nc(u, v);
                    *p1 = gl_mul_nc(gl_sub_nc(u, v), w);
                }
            }
            let mut len = 8usize;
            step >>= 1;
            while len < n {
                for s in 0..step {
                    let vw = _mm512_set1_epi64(*twp.add(step + s) as i64);
                    let base = 2 * s * len;
                    let mut j = 0usize;
                    while j < len {
                        let p0 = ptr.add(base + j);
                        let p1 = ptr.add(base + len + j);
                        let u = _mm512_loadu_si512(p0 as *const __m512i);
                        let v = _mm512_loadu_si512(p1 as *const __m512i);
                        _mm512_storeu_si512(p0 as *mut __m512i, gl_add_nc_x8(u, v));
                        _mm512_storeu_si512(p1 as *mut __m512i, gl_mul_nc_x8(gl_sub_nc_x8(u, v), vw));
                        j += 8;
                    }
                }
                len <<= 1;
                step >>= 1;
            }
            let vn = _mm512_set1_epi64(n_inv as i64);
            let mut i = 0usize;
            while i < n {
                let p = ptr.add(i);
                let v = _mm512_loadu_si512(p as *const __m512i);
                _mm512_storeu_si512(p as *mut __m512i, gl_canon_x8(gl_mul_nc_x8(v, vn)));
                i += 8;
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    unsafe fn gl2_mul_nc_x8(
        a0: __m512i,
        a1: __m512i,
        b0: __m512i,
        b1: __m512i,
    ) -> (__m512i, __m512i) {
        unsafe {
            // Karatsuba in F_p[u]/(u^2 - 7): 3 base muls!
            let v7 = _mm512_set1_epi64(7);
            let a0b0 = gl_mul_nc_x8(a0, b0);
            let a1b1 = gl_mul_nc_x8(a1, b1);
            let s0 = gl_add_nc_x8(a0, a1);
            let s1 = gl_add_nc_x8(b0, b1);
            let c1 = gl_sub_nc_x8(gl_sub_nc_x8(gl_mul_nc_x8(s0, s1), a0b0), a1b1);
            let c0 = gl_add_nc_x8(a0b0, gl_mul_nc_x8(a1b1, v7));
            (c0, c1)
        }
    }

    /// 8-wide AVX-512 Round-k evaluation for `Gl2` degree-2 sumcheck: computes `(g0, g2)` over `[start..end)`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl2_sc_roundk_eval_avx512(
        a: &[crate::field::goldilocks::Gl2],
        b: &[crate::field::goldilocks::Gl2],
        start: usize,
        end: usize,
    ) -> (crate::field::goldilocks::Gl2, crate::field::goldilocks::Gl2) {
        use crate::field::goldilocks::{gl_add, gl_canon, Gl2};
        unsafe {
            let mut g0_c0 = _mm512_setzero_si512();
            let mut g0_c1 = _mm512_setzero_si512();
            let mut g2_c0 = _mm512_setzero_si512();
            let mut g2_c1 = _mm512_setzero_si512();

            let mut i = start;
            let end8 = start + ((end - start) & !7);
            let ap = a.as_ptr() as *const Q64Ext;
            let bp = b.as_ptr() as *const Q64Ext;
            while i < end8 {
                let (a0_0, a0_1, a1_0, a1_1) = load8_pairs_q64ext_soa(ap.add(2 * i));
                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));

                let (p0_0, p0_1) = gl2_mul_nc_x8(a0_0, a0_1, b0_0, b0_1);
                g0_c0 = gl_add_nc_x8(g0_c0, p0_0);
                g0_c1 = gl_add_nc_x8(g0_c1, p0_1);

                let a2_0 = gl_sub_nc_x8(gl_add_nc_x8(a1_0, a1_0), a0_0);
                let a2_1 = gl_sub_nc_x8(gl_add_nc_x8(a1_1, a1_1), a0_1);
                let b2_0 = gl_sub_nc_x8(gl_add_nc_x8(b1_0, b1_0), b0_0);
                let b2_1 = gl_sub_nc_x8(gl_add_nc_x8(b1_1, b1_1), b0_1);
                let (p2_0, p2_1) = gl2_mul_nc_x8(a2_0, a2_1, b2_0, b2_1);
                g2_c0 = gl_add_nc_x8(g2_c0, p2_0);
                g2_c1 = gl_add_nc_x8(g2_c1, p2_1);
                i += 8;
            }

            let hsum_gl = |v: __m512i| -> u64 {
                let mut tmp = [0u64; 8];
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, gl_canon_x8(v));
                let mut s = 0u64;
                for &x in &tmp {
                    s = gl_add(s, x);
                }
                s
            };
            let mut g0 = Gl2 { c0: hsum_gl(g0_c0), c1: hsum_gl(g0_c1) };
            let mut g2 = Gl2 { c0: hsum_gl(g2_c0), c1: hsum_gl(g2_c1) };
            while i < end {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                g0 = g0.add(a0.mul(b0));
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                g2 = g2.add(a2.mul(b2));
                i += 1;
            }
            (
                Gl2 { c0: gl_canon(g0.c0), c1: gl_canon(g0.c1) },
                Gl2 { c0: gl_canon(g2.c0), c1: gl_canon(g2.c1) },
            )
        }
    }

    /// 8-wide AVX-512 `Gl2` sumcheck fold: `dst[loc] = src[2*(start+loc)] + r * (src[2*(start+loc)+1] - src[2*(start+loc)])`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn gl2_sc_fold_slice_avx512(
        src: &[crate::field::goldilocks::Gl2],
        dst: &mut [crate::field::goldilocks::Gl2],
        start: usize,
        r: crate::field::goldilocks::Gl2,
    ) {
        unsafe {
            let vr0 = _mm512_set1_epi64(r.c0 as i64);
            let vr1 = _mm512_set1_epi64(r.c1 as i64);
            let sp = src.as_ptr() as *const Q64Ext;
            let dp = dst.as_mut_ptr() as *mut Q64Ext;
            let cnt = dst.len();
            let cnt8 = cnt & !7;
            let mut loc = 0usize;
            while loc < cnt8 {
                let (e0, e1, o0, o1) = load8_pairs_q64ext_soa(sp.add(2 * (start + loc)));
                let d0 = gl_sub_nc_x8(o0, e0);
                let d1 = gl_sub_nc_x8(o1, e1);
                let (p0, p1) = gl2_mul_nc_x8(d0, d1, vr0, vr1);
                let f0 = gl_canon_x8(gl_add_nc_x8(e0, p0));
                let f1 = gl_canon_x8(gl_add_nc_x8(e1, p1));
                store8_q64ext_soa(dp.add(loc), f0, f1);
                loc += 8;
            }
            while loc < cnt {
                let i = start + loc;
                let v0 = src[2 * i];
                let v1 = src[2 * i + 1];
                dst[loc] = v0.add(r.mul(v1.sub(v0)));
                loc += 1;
            }
        }
    }

    // =========================================================================
    // 11. 50-bit AVX-512IFMA (`vpmadd52`) Register-Resident 128-pt Negacyclic NTT,
    //     Zero-Reduction Deferred Leaf MAC, and Biased-32b Stage-0 `zs` Accumulator
    // =========================================================================

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    unsafe fn ifma_shoup_mul_x8(
        x: __m512i,
        w: __m512i,
        ws: __m512i,
        p_neg52: __m512i,
        mask52: __m512i,
        zero: __m512i,
    ) -> __m512i {
        unsafe {
            let q = _mm512_madd52hi_epu64(zero, x, ws);
            let t = _mm512_madd52lo_epu64(zero, x, w);
            let t = _mm512_madd52lo_epu64(t, q, p_neg52);
            _mm512_and_si512(t, mask52)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    unsafe fn ifma_ct_bfly_x8(
        u: __m512i,
        v: __m512i,
        w: __m512i,
        ws: __m512i,
        two_p: __m512i,
        p_neg52: __m512i,
        mask52: __m512i,
        zero: __m512i,
    ) -> (__m512i, __m512i) {
        unsafe {
            let t = ifma_shoup_mul_x8(v, w, ws, p_neg52, mask52, zero);
            let sum = _mm512_add_epi64(u, t);
            let u_new = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, two_p));
            let diff = _mm512_add_epi64(u, _mm512_sub_epi64(two_p, t));
            let v_new = _mm512_min_epu64(diff, _mm512_sub_epi64(diff, two_p));
            (u_new, v_new)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    unsafe fn ifma_gs_bfly_x8(
        u: __m512i,
        v: __m512i,
        wi: __m512i,
        wis: __m512i,
        two_p: __m512i,
        p_neg52: __m512i,
        mask52: __m512i,
        zero: __m512i,
    ) -> (__m512i, __m512i) {
        unsafe {
            let sum = _mm512_add_epi64(u, v);
            let u_new = _mm512_min_epu64(sum, _mm512_sub_epi64(sum, two_p));
            let diff = _mm512_add_epi64(u, _mm512_sub_epi64(two_p, v));
            let v_new = ifma_shoup_mul_x8(diff, wi, wis, p_neg52, mask52, zero);
            (u_new, v_new)
        }
    }

    /// 100% register-resident 8-wide AVX-512IFMA 128-point negacyclic CT forward NTT (`normal -> bitrev`).
    /// Zero bit-reversal, zero twist pass, zero scalar stages. Output lanes in `[0, 2*p)`.
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    pub unsafe fn ifma_ntt128_fwd_avx512(a: &mut [u64; R128_D], plan: &IfmaNttPlan128) {
        unsafe {
            let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
            let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
            let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
            let zero = _mm512_setzero_si512();

            let ap = a.as_mut_ptr();
            let mut v = [_mm512_setzero_si512(); 16];
            for i in 0..16 {
                v[i] = _mm512_loadu_si512(ap.add(i * 8) as *const __m512i);
            }

            // Stage 0: len = 64 (step = 8 ZMMs, k = 1)
            {
                let w = _mm512_set1_epi64(plan.fwd_w[1] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[1] as i64);
                for i in 0..8 {
                    let (u_n, v_n) =
                        ifma_ct_bfly_x8(v[i], v[i + 8], w, ws, two_p, p_neg52, mask52, zero);
                    v[i] = u_n;
                    v[i + 8] = v_n;
                }
            }
            // Stage 1: len = 32 (step = 4 ZMMs, k = 2..4)
            for b in 0..2 {
                let w = _mm512_set1_epi64(plan.fwd_w[2 + b] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[2 + b] as i64);
                let base = b * 8;
                for i in 0..4 {
                    let (u_n, v_n) = ifma_ct_bfly_x8(
                        v[base + i],
                        v[base + i + 4],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = u_n;
                    v[base + i + 4] = v_n;
                }
            }
            // Stage 2: len = 16 (step = 2 ZMMs, k = 4..8)
            for b in 0..4 {
                let w = _mm512_set1_epi64(plan.fwd_w[4 + b] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[4 + b] as i64);
                let base = b * 4;
                for i in 0..2 {
                    let (u_n, v_n) = ifma_ct_bfly_x8(
                        v[base + i],
                        v[base + i + 2],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = u_n;
                    v[base + i + 2] = v_n;
                }
            }
            // Stage 3: len = 8 (step = 1 ZMM, k = 8..16)
            for b in 0..8 {
                let w = _mm512_set1_epi64(plan.fwd_w[8 + b] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[8 + b] as i64);
                let (u_n, v_n) = ifma_ct_bfly_x8(
                    v[2 * b],
                    v[2 * b + 1],
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                v[2 * b] = u_n;
                v[2 * b + 1] = v_n;
            }
            // Stage 4: len = 4 (in-register 128-bit lane shuffle)
            {
                let wp = plan.fwd_w4.as_ptr();
                let wsp = plan.fwd_ws4.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_shuffle_i64x2(v0, v1, 0x44);
                    let xv = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_shuffle_i64x2(u_n, v_n, 0x44);
                    v[2 * b + 1] = _mm512_shuffle_i64x2(u_n, v_n, 0xEE);
                }
            }
            // Stage 5: len = 2
            {
                let idx_u2 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
                let idx_v2 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
                let idx_lo2 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
                let idx_hi2 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
                let wp = plan.fwd_w2.as_ptr();
                let wsp = plan.fwd_ws2.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_permutex2var_epi64(v0, idx_u2, v1);
                    let xv = _mm512_permutex2var_epi64(v0, idx_v2, v1);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_permutex2var_epi64(u_n, idx_lo2, v_n);
                    v[2 * b + 1] = _mm512_permutex2var_epi64(u_n, idx_hi2, v_n);
                }
            }
            // Stage 6: len = 1
            {
                let idx_u1 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
                let idx_v1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
                let idx_lo1 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
                let idx_hi1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
                let wp = plan.fwd_w1.as_ptr();
                let wsp = plan.fwd_ws1.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_permutex2var_epi64(v0, idx_u1, v1);
                    let xv = _mm512_permutex2var_epi64(v0, idx_v1, v1);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_permutex2var_epi64(u_n, idx_lo1, v_n);
                    v[2 * b + 1] = _mm512_permutex2var_epi64(u_n, idx_hi1, v_n);
                }
            }

            for i in 0..16 {
                _mm512_storeu_si512(ap.add(i * 8) as *mut __m512i, v[i]);
            }
        }
    }

    /// 100% register-resident 8-wide AVX-512IFMA 128-point negacyclic GS inverse NTT (`bitrev -> normal`).
    /// Output lanes are strictly canonical in `[0, p)`.
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    pub unsafe fn ifma_ntt128_inv_avx512(a: &mut [u64; R128_D], plan: &IfmaNttPlan128) {
        unsafe {
            let vp = _mm512_set1_epi64(plan.p as i64);
            let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
            let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
            let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
            let zero = _mm512_setzero_si512();

            let ap = a.as_mut_ptr();
            let mut v = [_mm512_setzero_si512(); 16];
            for i in 0..16 {
                v[i] = _mm512_loadu_si512(ap.add(i * 8) as *const __m512i);
            }

            // Stage 6: len = 1
            {
                let idx_u1 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
                let idx_v1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
                let idx_lo1 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
                let idx_hi1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
                let wp = plan.inv_w1.as_ptr();
                let wsp = plan.inv_ws1.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_permutex2var_epi64(v0, idx_u1, v1);
                    let xv = _mm512_permutex2var_epi64(v0, idx_v1, v1);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_permutex2var_epi64(u_n, idx_lo1, v_n);
                    v[2 * b + 1] = _mm512_permutex2var_epi64(u_n, idx_hi1, v_n);
                }
            }
            // Stage 5: len = 2
            {
                let idx_u2 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
                let idx_v2 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
                let idx_lo2 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
                let idx_hi2 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
                let wp = plan.inv_w2.as_ptr();
                let wsp = plan.inv_ws2.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_permutex2var_epi64(v0, idx_u2, v1);
                    let xv = _mm512_permutex2var_epi64(v0, idx_v2, v1);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_permutex2var_epi64(u_n, idx_lo2, v_n);
                    v[2 * b + 1] = _mm512_permutex2var_epi64(u_n, idx_hi2, v_n);
                }
            }
            // Stage 4: len = 4
            {
                let wp = plan.inv_w4.as_ptr();
                let wsp = plan.inv_ws4.as_ptr();
                for b in 0..8 {
                    let v0 = v[2 * b];
                    let v1 = v[2 * b + 1];
                    let xu = _mm512_shuffle_i64x2(v0, v1, 0x44);
                    let xv = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                    let w = _mm512_loadu_si512(wp.add(b * 8) as *const __m512i);
                    let ws = _mm512_loadu_si512(wsp.add(b * 8) as *const __m512i);
                    let (u_n, v_n) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                    v[2 * b] = _mm512_shuffle_i64x2(u_n, v_n, 0x44);
                    v[2 * b + 1] = _mm512_shuffle_i64x2(u_n, v_n, 0xEE);
                }
            }
            // Stage 3: len = 8
            for b in 0..8 {
                let w = _mm512_set1_epi64(plan.inv_w[8 + b] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[8 + b] as i64);
                let (u_n, v_n) = ifma_gs_bfly_x8(
                    v[2 * b],
                    v[2 * b + 1],
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                v[2 * b] = u_n;
                v[2 * b + 1] = v_n;
            }
            // Stage 2: len = 16
            for b in 0..4 {
                let w = _mm512_set1_epi64(plan.inv_w[4 + b] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[4 + b] as i64);
                let base = b * 4;
                for i in 0..2 {
                    let (u_n, v_n) = ifma_gs_bfly_x8(
                        v[base + i],
                        v[base + i + 2],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = u_n;
                    v[base + i + 2] = v_n;
                }
            }
            // Stage 1: len = 32
            for b in 0..2 {
                let w = _mm512_set1_epi64(plan.inv_w[2 + b] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[2 + b] as i64);
                let base = b * 8;
                for i in 0..4 {
                    let (u_n, v_n) = ifma_gs_bfly_x8(
                        v[base + i],
                        v[base + i + 4],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = u_n;
                    v[base + i + 4] = v_n;
                }
            }
            // Stage 0: len = 64 with `inv_128` folded into both halves + canonical `[0, p)`!
            {
                let inv_n = _mm512_set1_epi64(plan.inv_n as i64);
                let inv_ns = _mm512_set1_epi64(plan.inv_n_s as i64);
                let inv_nw = _mm512_set1_epi64(plan.inv_n_w1 as i64);
                let inv_nws = _mm512_set1_epi64(plan.inv_n_w1_s as i64);
                for i in 0..8 {
                    let u = v[i];
                    let w = v[i + 8];
                    let sum = _mm512_add_epi64(u, w);
                    let diff = _mm512_add_epi64(u, _mm512_sub_epi64(two_p, w));
                    let r0 = ifma_shoup_mul_x8(sum, inv_n, inv_ns, p_neg52, mask52, zero);
                    let r1 = ifma_shoup_mul_x8(diff, inv_nw, inv_nws, p_neg52, mask52, zero);
                    v[i] = _mm512_min_epu64(r0, _mm512_sub_epi64(r0, vp));
                    v[i + 8] = _mm512_min_epu64(r1, _mm512_sub_epi64(r1, vp));
                }
            }

            for i in 0..16 {
                _mm512_storeu_si512(ap.add(i * 8) as *mut __m512i, v[i]);
            }
        }
    }

    /// Zero-reduction 8-wide AVX-512IFMA deferred MAC across 128 elements:
    /// `acc_lo[i] += (a[i]*b[i]) mod 2^52`, `acc_hi[i] += floor(a[i]*b[i] / 2^52)`.
    /// Exact for up to 512 accumulations with `a < 2^50, b < 2^51`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512ifma,avx512vl")]
    pub unsafe fn ifma_deferred_mac_128_avx512(
        acc_lo: &mut [u64; R128_D],
        acc_hi: &mut [u64; R128_D],
        a: &[u64; R128_D],
        b: &[u64; R128_D],
    ) {
        unsafe {
            let lp = acc_lo.as_mut_ptr();
            let hp = acc_hi.as_mut_ptr();
            let ap = a.as_ptr();
            let bp = b.as_ptr();
            for blk in 0..16 {
                let off = blk * 8;
                let va = _mm512_loadu_si512(ap.add(off) as *const __m512i);
                let vb = _mm512_loadu_si512(bp.add(off) as *const __m512i);
                let vlo = _mm512_loadu_si512(lp.add(off) as *const __m512i);
                let vhi = _mm512_loadu_si512(hp.add(off) as *const __m512i);
                _mm512_storeu_si512(
                    lp.add(off) as *mut __m512i,
                    _mm512_madd52lo_epu64(vlo, va, vb),
                );
                _mm512_storeu_si512(
                    hp.add(off) as *mut __m512i,
                    _mm512_madd52hi_epu64(vhi, va, vb),
                );
            }
        }
    }

    /// Convert 128 small signed `i64`s (`|v| < p`) to `[0, p)` in 16 AVX-512 masked adds,
    /// returning the bitwise OR of `|v|` across all 128 lanes (`0` iff all zero, `< 2^k` iff all `|v| < 2^k`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn ifma_i64_small_to_p_128_avx512(
        src: &[i64],
        dst: &mut [u64; R128_D],
        p: u64,
    ) -> u64 {
        debug_assert_eq!(src.len(), R128_D);
        unsafe {
            let zero = _mm512_setzero_si512();
            let vp = _mm512_set1_epi64(p as i64);
            let mut v_or = zero;
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            for blk in 0..16 {
                let off = blk * 8;
                let vx = _mm512_loadu_si512(sp.add(off) as *const __m512i);
                v_or = _mm512_or_si512(v_or, _mm512_abs_epi64(vx));
                let neg_mask = _mm512_cmplt_epi64_mask(vx, zero);
                let res = _mm512_mask_add_epi64(vx, neg_mask, vx, vp);
                _mm512_storeu_si512(dp.add(off) as *mut __m512i, res);
            }
            let mut lanes = [0u64; 8];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v_or);
            (lanes[0] | lanes[1])
                | (lanes[2] | lanes[3])
                | (lanes[4] | lanes[5])
                | (lanes[6] | lanes[7])
        }
    }

    /// 8-wide AVX-512IFMA biased-32-bit Stage `zs` column accumulator:
    /// Computes `out[k] = sum_{rho=0}^{r_i - 1} eq_poly[rho] * col[rho * 128 + k]` over `F_{q^2}`
    /// when every entry satisfies `col[i] in [-2^31, 2^31 - 1]`.
    /// Checks the 32-bit range on the fly with zero extra memory passes; returns `true` if exact,
    /// or `false` if any entry lay outside `i32` (caller falls back to general scalar `Q64ExtAcc`).
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
    pub unsafe fn ifma_stage_zs_col_32b_avx512(
        col: &[i64],
        eq_poly: &[Q64Ext],
        r_i: usize,
        out: &mut [Q64Ext; R128_D],
    ) -> bool {
        debug_assert_eq!(col.len(), r_i * R128_D);
        debug_assert_eq!(eq_poly.len(), r_i);
        unsafe {
            const MASK52: u64 = (1u64 << 52) - 1;
            const BIAS: u64 = 1u64 << 31;
            let v_bias = _mm512_set1_epi64(BIAS as i64);
            let mut v_ov = _mm512_setzero_si512();

            let mut acc_c0 = [0u64; R128_D];
            let mut acc_c1 = [0u64; R128_D];
            let mut sum_eq = Q64Ext::ZERO;

            // Process in blocks of at most 2048 rows so `lo < 2048 * 2^52 = 2^63 < 2^64` never overflows!
            let mut rho_start = 0usize;
            while rho_start < r_i {
                let rho_end = (rho_start + 2048).min(r_i);
                let mut c0_lo = [0u64; R128_D];
                let mut c0_hi = [0u64; R128_D];
                let mut c1_lo = [0u64; R128_D];
                let mut c1_hi = [0u64; R128_D];

                let p_c0_lo = c0_lo.as_mut_ptr();
                let p_c0_hi = c0_hi.as_mut_ptr();
                let p_c1_lo = c1_lo.as_mut_ptr();
                let p_c1_hi = c1_hi.as_mut_ptr();

                for rho in rho_start..rho_end {
                    let e = eq_poly[rho];
                    sum_eq = sum_eq.add(e);
                    let ve0_lo = _mm512_set1_epi64((e.c0 & MASK52) as i64);
                    let ve0_hi = _mm512_set1_epi64((e.c0 >> 52) as i64);
                    let ve1_lo = _mm512_set1_epi64((e.c1 & MASK52) as i64);
                    let ve1_hi = _mm512_set1_epi64((e.c1 >> 52) as i64);

                    let row_ptr = col.as_ptr().add(rho * R128_D);
                    for blk in 0..16 {
                        let off = blk * 8;
                        let u = _mm512_add_epi64(
                            _mm512_loadu_si512(row_ptr.add(off) as *const __m512i),
                            v_bias,
                        );
                        v_ov = _mm512_or_si512(v_ov, u);
                        let l0 = _mm512_loadu_si512(p_c0_lo.add(off) as *const __m512i);
                        let h0 = _mm512_loadu_si512(p_c0_hi.add(off) as *const __m512i);
                        let l0 = _mm512_madd52lo_epu64(l0, ve0_lo, u);
                        let h0 = _mm512_madd52hi_epu64(h0, ve0_lo, u);
                        let h0 = _mm512_madd52lo_epu64(h0, ve0_hi, u);
                        _mm512_storeu_si512(p_c0_lo.add(off) as *mut __m512i, l0);
                        _mm512_storeu_si512(p_c0_hi.add(off) as *mut __m512i, h0);

                        let l1 = _mm512_loadu_si512(p_c1_lo.add(off) as *const __m512i);
                        let h1 = _mm512_loadu_si512(p_c1_hi.add(off) as *const __m512i);
                        let l1 = _mm512_madd52lo_epu64(l1, ve1_lo, u);
                        let h1 = _mm512_madd52hi_epu64(h1, ve1_lo, u);
                        let h1 = _mm512_madd52lo_epu64(h1, ve1_hi, u);
                        _mm512_storeu_si512(p_c1_lo.add(off) as *mut __m512i, l1);
                        _mm512_storeu_si512(p_c1_hi.add(off) as *mut __m512i, h1);
                    }
                }

                for k in 0..R128_D {
                    let t0 = (c0_lo[k] as u128) + ((c0_hi[k] as u128) << 52);
                    let t1 = (c1_lo[k] as u128) + ((c1_hi[k] as u128) << 52);
                    acc_c0[k] = q_add(acc_c0[k], q_reduce128(t0));
                    acc_c1[k] = q_add(acc_c1[k], q_reduce128(t1));
                }
                rho_start = rho_end;
            }

            let mut ov_lanes = [0u64; 8];
            _mm512_storeu_si512(ov_lanes.as_mut_ptr() as *mut __m512i, v_ov);
            let mut ov_all = 0u64;
            for &x in &ov_lanes {
                ov_all |= x;
            }
            if (ov_all >> 32) != 0 {
                return false;
            }

            let sub_c0 = q_mul(sum_eq.c0, BIAS);
            let sub_c1 = q_mul(sum_eq.c1, BIAS);
            for k in 0..R128_D {
                out[k] = Q64Ext {
                    c0: q_sub(acc_c0[k], sub_c0),
                    c1: q_sub(acc_c1[k], sub_c1),
                };
            }
            true
        }
    }

    /// 8-wide AVX-512 `Q64Ext` AXPY: `acc[i] += s * x[i]` for `i = 0..len` (`len % 8 == 0`).
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn q64ext_axpy_slice_avx512(acc: &mut [Q64Ext], s: Q64Ext, x: &[Q64Ext]) {
        debug_assert_eq!(acc.len(), x.len());
        debug_assert_eq!(acc.len() % 8, 0);
        unsafe {
            let vs0 = _mm512_set1_epi64(s.c0 as i64);
            let vs1 = _mm512_set1_epi64(s.c1 as i64);
            let ap = acc.as_mut_ptr();
            let xp = x.as_ptr();
            let mut i = 0usize;
            while i < acc.len() {
                let (a0, a1) = load8_q64ext_soa(ap.add(i));
                let (x0, x1) = load8_q64ext_soa(xp.add(i));
                let (p0, p1) = q64ext_mul_x8(vs0, vs1, x0, x1);
                let r0 = q64_add_x8(a0, p0);
                let r1 = q64_add_x8(a1, p1);
                store8_q64ext_soa(ap.add(i), r0, r1);
                i += 8;
            }
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::has_avx512_q64;
    use super::x86::*;
    use crate::field::goldilocks::{gl_add_nc, gl_canon, gl_mul_nc, gl_sub_nc, GOLDILOCKS_P};
    use crate::field::q64::{
        p2_add_nc, p2_canon, p2_mul_nc, p2_sub_nc, q_add, q_mul, q_sub, DualNegacyclicNtt128,
        Q64Ext, P2, Q64_P, R128_D,
    };
    use crate::transcript::FastPrng;
    use std::arch::x86_64::*;

    #[test]
    fn test_avx512_q64_gl_p2_sumcheck_bit_exact() {
        if !has_avx512_q64() {
            return;
        }
        let mut prng = FastPrng::from_seed(&[0x5Au8; 32], 123);
        unsafe {
            // 1. Goldilocks, P2, Q64, Q64Ext arithmetic including extreme edge values!
            let edges_gl = [0u64, 1, 2, GOLDILOCKS_P - 1, GOLDILOCKS_P, u64::MAX - 1, u64::MAX, 0x1234_5678_9abc_def0];
            let edges_p2 = [0u64, 1, 2, P2 - 1, P2, u64::MAX - 1, u64::MAX, 0xdead_beef_cafe_babe];
            let edges_q = [0u64, 1, 2, Q64_P - 1, Q64_P - 2, 1u64 << 63, 0x8000_0000_0000_0001, 0x1234_5678_9abc_def0];

            for round in 0..200 {
                let mut a = [0u64; 8];
                let mut b = [0u64; 8];
                for i in 0..8 {
                    if round == 0 {
                        a[i] = edges_gl[i];
                        b[i] = edges_gl[7 - i];
                    } else if round == 1 {
                        a[i] = edges_gl[i];
                        b[i] = edges_gl[i];
                    } else {
                        a[i] = prng.next_u64();
                        b[i] = prng.next_u64();
                    }
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                let mut out = [0u64; 8];

                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_mul_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_mul_nc(a[i], b[i])), "gl_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_add_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_add_nc(a[i], b[i])), "gl_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_sub_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_sub_nc(a[i], b[i])), "gl_sub mismatch");
                }

                // Generic Harvey Goldilocks NTT & Gl2 sumcheck kernels (once on round 0)
                if round == 0 {
                    use crate::field::goldilocks::{Gl2, GlNttPlan};
                    for &n in &[32usize, 64, 128, 256] {
                        let plan = GlNttPlan::new(n);
                        let orig: Vec<u64> = (0..n).map(|k| (prng.next_u64() + k as u64) % GOLDILOCKS_P).collect();
                        let mut a_ref = orig.clone();
                        let mut a_avx = orig.clone();
                        plan.forward(&mut a_ref);
                        gl_ntt_ct_fwd_avx512(&mut a_avx, &plan.psi_fwd, n >> 1, 1);
                        for x in &mut a_avx {
                            *x = gl_canon(*x);
                        }
                        assert_eq!(a_avx, a_ref, "gl_ntt_ct_fwd mismatch n={n}");
                        gl_ntt_gs_inv_avx512(&mut a_avx, &plan.psi_inv, plan.n_inv);
                        assert_eq!(a_avx, orig, "gl_ntt_gs_inv roundtrip mismatch n={n}");
                    }
                    let m = 64usize;
                    let a_v: Vec<Gl2> = (0..m).map(|_| Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P }).collect();
                    let b_v: Vec<Gl2> = (0..m).map(|_| Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P }).collect();
                    let (g0_a, g2_a) = gl2_sc_roundk_eval_avx512(&a_v, &b_v, 0, m / 2);
                    let mut g0_s = Gl2::ZERO;
                    let mut g2_s = Gl2::ZERO;
                    for i in 0..(m / 2) {
                        g0_s = g0_s.add(a_v[2 * i].mul(b_v[2 * i]));
                        let a2 = a_v[2 * i + 1].add(a_v[2 * i + 1]).sub(a_v[2 * i]);
                        let b2 = b_v[2 * i + 1].add(b_v[2 * i + 1]).sub(b_v[2 * i]);
                        g2_s = g2_s.add(a2.mul(b2));
                    }
                    assert_eq!((g0_a, g2_a), (g0_s, g2_s), "gl2_sc_roundk mismatch");
                    let r = Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P };
                    let mut dst_a = vec![Gl2::ZERO; m / 2];
                    gl2_sc_fold_slice_avx512(&a_v, &mut dst_a, 0, r);
                    for i in 0..(m / 2) {
                        assert_eq!(dst_a[i], a_v[2 * i].add(r.mul(a_v[2 * i + 1].sub(a_v[2 * i]))), "gl2_sc_fold mismatch");
                    }
                }

                // P2
                if round == 0 {
                    a = edges_p2;
                    for i in 0..8 { b[i] = edges_p2[7 - i]; }
                } else if round == 1 {
                    a = edges_p2;
                    b = edges_p2;
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_mul_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_mul_nc(a[i], b[i])), "p2_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_add_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_add_nc(a[i], b[i])), "p2_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_sub_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_sub_nc(a[i], b[i])), "p2_sub mismatch");
                }

                // Q64 canonical inputs
                for i in 0..8 {
                    if round == 0 {
                        a[i] = edges_q[i];
                        b[i] = edges_q[7 - i];
                    } else if round == 1 {
                        a[i] = edges_q[i];
                        b[i] = edges_q[i];
                    } else {
                        a[i] = prng.next_u64() % Q64_P;
                        b[i] = prng.next_u64() % Q64_P;
                    }
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_mul_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_mul(a[i], b[i]), "q64_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_add_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_add(a[i], b[i]), "q64_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_sub_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_sub(a[i], b[i]), "q64_sub mismatch");
                }
            }

            // 2. DualNegacyclicNtt128 forward + inverse bit-exactness
            let ntt = DualNegacyclicNtt128::new();
            let mut p1_a = [0u64; R128_D];
            let mut p2_a = [0u64; R128_D];
            for i in 0..R128_D {
                p1_a[i] = prng.next_u64() % GOLDILOCKS_P;
                p2_a[i] = prng.next_u64() % P2;
            }
            let p1_orig = p1_a;
            let p2_orig = p2_a;
            gl_ntt128_fwd_avx512(&mut p1_a, &ntt.psi1_pow, &ntt.tw1_fwd);
            gl_ntt128_inv_avx512(&mut p1_a, &ntt.psi1_inv_pow, &ntt.tw1_inv);
            assert_eq!(p1_a, p1_orig, "gl_ntt128 roundtrip mismatch");

            p2_ntt128_fwd_avx512(&mut p2_a, &ntt.psi2_pow, &ntt.tw2_fwd);
            p2_ntt128_inv_avx512(&mut p2_a, &ntt.psi2_inv_pow, &ntt.tw2_inv);
            assert_eq!(p2_a, p2_orig, "p2_ntt128 roundtrip mismatch");

            // 3. Sumcheck round 0 & round k bit-exactness vs scalar!
            let n = 64usize;
            let a_i: Vec<i64> = (0..n).map(|_| (prng.next_u64() % 2001) as i64 - 1000).collect();
            let b_e: Vec<Q64Ext> = (0..n)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let (vg0, vg2) = sumcheck_round0_eval_avx512(&a_i, &b_e, 0, n / 2);
            let (mut sg0, mut sg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
            for i in 0..(n / 2) {
                sg0 = sg0.add(b_e[2 * i].scale_i64(a_i[2 * i]));
                let a2 = 2 * a_i[2 * i + 1] - a_i[2 * i];
                let b2 = b_e[2 * i + 1].add(b_e[2 * i + 1]).sub(b_e[2 * i]);
                sg2 = sg2.add(b2.scale_i64(a2));
            }
            assert_eq!(vg0, sg0, "round0 g0 mismatch");
            assert_eq!(vg2, sg2, "round0 g2 mismatch");

            let r0 = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
            let mut va_next = vec![Q64Ext::ZERO; n / 2];
            let mut vb_next = vec![Q64Ext::ZERO; n / 2];
            sumcheck_round0_fold_avx512(&a_i, &b_e, &mut va_next, &mut vb_next, 0, r0);
            for i in 0..(n / 2) {
                let ea = Q64Ext::from_i64(a_i[2 * i]).add(r0.scale_i64(a_i[2 * i + 1] - a_i[2 * i]));
                let eb = b_e[2 * i].add(r0.mul(b_e[2 * i + 1].sub(b_e[2 * i])));
                assert_eq!(va_next[i], ea, "round0 fold a mismatch");
                assert_eq!(vb_next[i], eb, "round0 fold b mismatch");
            }

            let (vkg0, vkg2) = sumcheck_roundk_eval_avx512(&va_next, &vb_next, 0, n / 4);
            let (mut skg0, mut skg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
            for i in 0..(n / 4) {
                skg0 = skg0.add(va_next[2 * i].mul(vb_next[2 * i]));
                let a2 = va_next[2 * i + 1].add(va_next[2 * i + 1]).sub(va_next[2 * i]);
                let b2 = vb_next[2 * i + 1].add(vb_next[2 * i + 1]).sub(vb_next[2 * i]);
                skg2 = skg2.add(a2.mul(b2));
            }
            assert_eq!(vkg0, skg0, "roundk g0 mismatch");
            assert_eq!(vkg2, skg2, "roundk g2 mismatch");

            // 4. Zero-NTT sparse one-hot leaf accumulator bit-exactness vs scalar u128!
            let lp = 32usize;
            let mut table = vec![[0u64; 2 * R128_D]; lp];
            for j in 0..lp {
                for i in 0..R128_D {
                    let v = if j == 0 && i < 8 {
                        edges_q[i]
                    } else {
                        prng.next_u64() % Q64_P
                    };
                    table[j][i] = if v == 0 { 0 } else { Q64_P - v };
                    table[j][R128_D + i] = v;
                }
            }
            let mut ops = Vec::with_capacity(lp * 8);
            for j in 0..lp {
                for _ in 0..8 {
                    let pos = (prng.next_u64() as usize) % R128_D;
                    ops.push((j as u16, (R128_D - pos) as u8));
                }
            }
            let mut got = [0u64; R128_D];
            q64_sparse_leaf_acc_avx512(&table, &ops, &mut got);
            let mut acc = [0u128; R128_D];
            for &(pidx, off) in &ops {
                for i in 0..R128_D {
                    acc[i] += table[pidx as usize][off as usize + i] as u128;
                }
            }
            for i in 0..R128_D {
                assert_eq!(got[i], crate::field::q64::q_reduce128(acc[i]), "sparse_leaf_acc mismatch at {}", i);
            }

            // 5. Q64Ext negacyclic conv-dot AVX-512 bit-exactness vs scalar!
            let mut pa = [Q64Ext::ZERO; R128_D];
            let mut pb = [Q64Ext::ZERO; R128_D];
            let mut pt = [Q64Ext::ZERO; R128_D];
            let mut b_ext_c0 = [0u64; 2 * R128_D];
            let mut b_ext_c1 = [0u64; 2 * R128_D];
            for i in 0..R128_D {
                pa[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                pb[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                pt[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                let nb = pb[i].neg();
                b_ext_c0[i] = nb.c0;
                b_ext_c1[i] = nb.c1;
                b_ext_c0[R128_D + i] = pb[i].c0;
                b_ext_c1[R128_D + i] = pb[i].c1;
            }
            let got_dot = q64ext_negacyclic_conv_dot_avx512(&pa, &b_ext_c0, &b_ext_c1, &pt);
            let mut conv = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
            for s in 0..R128_D {
                let split = R128_D - s;
                for k in 0..split {
                    conv[k + s].add_mul(pa[s], pb[k]);
                }
                let neg_a = pa[s].neg();
                for k in split..R128_D {
                    conv[k - split].add_mul(neg_a, pb[k]);
                }
            }
            let mut exp_dot = crate::field::q64::Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                exp_dot.add_mul(conv[i].finalize(), pt[i]);
            }
            assert_eq!(got_dot, exp_dot.finalize(), "q64ext_negacyclic_conv_dot mismatch");

            // 6. AVX-512IFMA 50-bit NTT, deferred MAC, and biased-32b `zs` accumulator bit-exactness!
            if super::has_avx512_ifma() {
                use crate::ring::ifma_ntt::{
                    i64_small_to_ifma_p, reduce_ifma_acc, IfmaCrtNtt128,
                };
                let ifma = IfmaCrtNtt128::new();
                for plan in &ifma.plans {
                    let mut a = [0u64; R128_D];
                    let mut b = [0u64; R128_D];
                    for i in 0..R128_D {
                        a[i] = prng.next_u64() % plan.p;
                        b[i] = prng.next_u64() % plan.p;
                    }
                    let mut fwd_avx = a;
                    let mut fwd_sca = a;
                    ifma_ntt128_fwd_avx512(&mut fwd_avx, plan);
                    plan.forward_scalar(&mut fwd_sca);
                    for i in 0..R128_D {
                        assert_eq!(
                            fwd_avx[i] % plan.p,
                            fwd_sca[i] % plan.p,
                            "ifma_ntt_fwd mismatch at {} for p={}",
                            i,
                            plan.p
                        );
                    }
                    let mut inv_avx = fwd_avx;
                    let mut inv_sca = fwd_sca;
                    ifma_ntt128_inv_avx512(&mut inv_avx, plan);
                    plan.inverse_scalar(&mut inv_sca);
                    assert_eq!(inv_avx, a, "ifma_ntt_inv roundtrip mismatch for p={}", plan.p);
                    assert_eq!(inv_avx, inv_sca, "ifma_ntt_inv vs scalar mismatch for p={}", plan.p);

                    let mut acc_lo = [0u64; R128_D];
                    let mut acc_hi = [0u64; R128_D];
                    let mut ref_acc = [0u128; R128_D];
                    let mut bh = b;
                    ifma_ntt128_fwd_avx512(&mut bh, plan);
                    let mut ah = a;
                    plan.forward_canonical(&mut ah);
                    for _ in 0..16 {
                        ifma_deferred_mac_128_avx512(&mut acc_lo, &mut acc_hi, &ah, &bh);
                        for i in 0..R128_D {
                            ref_acc[i] = (ref_acc[i] + (ah[i] as u128) * (bh[i] as u128))
                                % (plan.p as u128);
                        }
                    }
                    for i in 0..R128_D {
                        assert_eq!(
                            reduce_ifma_acc(acc_lo[i], acc_hi[i], plan.p, plan.c),
                            ref_acc[i] as u64,
                            "ifma_deferred_mac mismatch at {}",
                            i
                        );
                    }

                    // Small i64 -> p conversion
                    let mut src_i64 = [0i64; R128_D];
                    for i in 0..R128_D {
                        src_i64[i] = (prng.next_u64() as i32) as i64;
                    }
                    src_i64[0] = i32::MIN as i64;
                    src_i64[1] = i32::MAX as i64;
                    src_i64[2] = 0;
                    src_i64[3] = -1;
                    let mut dst_avx = [0u64; R128_D];
                    let or_mag = ifma_i64_small_to_p_128_avx512(&src_i64, &mut dst_avx, plan.p);
                    assert!(or_mag >= (1u64 << 31) && or_mag < (1u64 << 32));
                    for i in 0..R128_D {
                        assert_eq!(dst_avx[i], i64_small_to_ifma_p(src_i64[i], plan.p));
                    }
                }

                // Biased-32b Stage `zs` column accumulator over 2500 rows (tests 2048-row flush!)
                let r_i = 2500usize;
                let mut col = vec![0i64; r_i * R128_D];
                for i in 0..col.len() {
                    col[i] = (prng.next_u64() as i32) as i64;
                }
                col[0] = i32::MIN as i64;
                col[1] = i32::MAX as i64;
                col[2] = 0;
                col[3] = -1;
                let eq_poly: Vec<Q64Ext> = (0..r_i)
                    .map(|_| Q64Ext {
                        c0: prng.next_u64() % Q64_P,
                        c1: prng.next_u64() % Q64_P,
                    })
                    .collect();
                let mut got_zs = [Q64Ext::ZERO; R128_D];
                assert!(ifma_stage_zs_col_32b_avx512(&col, &eq_poly, r_i, &mut got_zs));
                let mut exp_acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
                for rho in 0..r_i {
                    let e = eq_poly[rho];
                    for k in 0..R128_D {
                        exp_acc[k].add_scaled_i64(e, col[rho * R128_D + k]);
                    }
                }
                for k in 0..R128_D {
                    assert_eq!(got_zs[k], exp_acc[k].finalize(), "ifma_stage_zs mismatch at {}", k);
                }
            }

            // 7. q64ext_axpy_slice_avx512 bit-exactness vs scalar
            let mut ax_acc = vec![Q64Ext::ZERO; 64];
            let mut ax_ref = vec![Q64Ext::ZERO; 64];
            let mut ax_x = vec![Q64Ext::ZERO; 64];
            for i in 0..64 {
                let a = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                let x = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                ax_acc[i] = a;
                ax_ref[i] = a;
                ax_x[i] = x;
            }
            let s = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
            q64ext_axpy_slice_avx512(&mut ax_acc, s, &ax_x);
            for i in 0..64 {
                ax_ref[i] = ax_ref[i].add(s.mul(ax_x[i]));
            }
            assert_eq!(ax_acc, ax_ref, "q64ext_axpy_slice_avx512 mismatch");
        }
    }
}
