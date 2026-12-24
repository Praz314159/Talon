//! 8-wide AVX-512 Goldilocks, Solinas-2 (`P2`), Harvey NTT, and `Gl2` sumcheck kernels.

use std::arch::x86_64::*;

use super::q64::{load8_pairs_q64ext_soa, store8_q64ext_soa};
use crate::field::goldilocks::{GOLDILOCKS_P, gl_add_nc, gl_mul_nc, gl_sub_nc};
use crate::field::q64::{P2, Q64Ext, R128_D, p2_add_nc, p2_mul_nc, p2_sub_nc};

const GL_EPS: u64 = 0xFFFF_FFFF;
const P2_EPS: u64 = 0x0000_0003_FFFF_FFFF;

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

        let mid_lo = _mm512_add_epi64(_mm512_and_si512(lh, mask32), _mm512_and_si512(hl, mask32));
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

/// 8-wide AVX-512 4-way pointwise Goldilocks product `out_r[i] = gl_mul_nc(h[i], eq[r][i])`
/// (shared load of `h[i]` across all 4 limbs for Peregrine `compute_h_tilde_from_hat`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn gl_mul4_slice_avx512(
    h: &[u64],
    e0: &[u64],
    e1: &[u64],
    e2: &[u64],
    e3: &[u64],
    o0: &mut [u64],
    o1: &mut [u64],
    o2: &mut [u64],
    o3: &mut [u64],
) {
    let n = h.len();
    debug_assert_eq!(n % 8, 0);
    unsafe {
        let mut i = 0usize;
        while i < n {
            let vh = _mm512_loadu_si512(h.as_ptr().add(i) as *const __m512i);
            let v0 = _mm512_loadu_si512(e0.as_ptr().add(i) as *const __m512i);
            let v1 = _mm512_loadu_si512(e1.as_ptr().add(i) as *const __m512i);
            let v2 = _mm512_loadu_si512(e2.as_ptr().add(i) as *const __m512i);
            let v3 = _mm512_loadu_si512(e3.as_ptr().add(i) as *const __m512i);
            _mm512_storeu_si512(o0.as_mut_ptr().add(i) as *mut __m512i, gl_mul_nc_x8(vh, v0));
            _mm512_storeu_si512(o1.as_mut_ptr().add(i) as *mut __m512i, gl_mul_nc_x8(vh, v1));
            _mm512_storeu_si512(o2.as_mut_ptr().add(i) as *mut __m512i, gl_mul_nc_x8(vh, v2));
            _mm512_storeu_si512(o3.as_mut_ptr().add(i) as *mut __m512i, gl_mul_nc_x8(vh, v3));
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
            _mm512_storeu_si512(
                a.as_mut_ptr().add(off) as *mut __m512i,
                gl_mul_nc_x8(va, vp),
            );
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
                    _mm512_storeu_si512(
                        a.as_mut_ptr().add(base + j) as *mut __m512i,
                        gl_add_nc_x8(u, v),
                    );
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
                    _mm512_storeu_si512(
                        a.as_mut_ptr().add(base + j) as *mut __m512i,
                        gl_add_nc_x8(u, v),
                    );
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
                    _mm512_storeu_si512(
                        a.as_mut_ptr().add(base + j) as *mut __m512i,
                        gl_add_nc_x8(u, v),
                    );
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
            _mm512_storeu_si512(
                a.as_mut_ptr().add(off) as *mut __m512i,
                p2_mul_nc_x8(va, vp),
            );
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
                    _mm512_storeu_si512(
                        a.as_mut_ptr().add(base + j) as *mut __m512i,
                        p2_add_nc_x8(u, v),
                    );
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
                    _mm512_storeu_si512(
                        a.as_mut_ptr().add(base + j) as *mut __m512i,
                        p2_add_nc_x8(u, v),
                    );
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
        0, 64, 32, 96, 16, 80, 48, 112, 8, 72, 40, 104, 24, 88, 56, 120, 4, 68, 36, 100, 20, 84,
        52, 116, 12, 76, 44, 108, 28, 92, 60, 124, 2, 66, 34, 98, 18, 82, 50, 114, 10, 74, 42, 106,
        26, 90, 58, 122, 6, 70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62, 126, 1, 65,
        33, 97, 17, 81, 49, 113, 9, 73, 41, 105, 25, 89, 57, 121, 5, 69, 37, 101, 21, 85, 53, 117,
        13, 77, 45, 109, 29, 93, 61, 125, 3, 67, 35, 99, 19, 83, 51, 115, 11, 75, 43, 107, 27, 91,
        59, 123, 7, 71, 39, 103, 23, 87, 55, 119, 15, 79, 47, 111, 31, 95, 63, 127,
    ];
    for i in 0..R128_D {
        let j = BITREV128[i] as usize;
        if i < j {
            a.swap(i, j);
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
/// and zero-half (`start_len = n/4, start_step = 2`) entry points, with register-fused
/// vectorized `len = 4 -> 2 -> 1` stages!
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn gl_ntt_ct_fwd_avx512(a: &mut [u64], tw: &[u64], mut len: usize, mut step: usize) {
    debug_assert!(a.len() >= 16 && a.len().is_power_of_two() && len >= 4);
    unsafe {
        let n = a.len();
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
        // Register-fused vectorized `len = 4 -> 2 -> 1` on 16-element blocks (2 ZMMs stay live!).
        debug_assert_eq!(len, 4);
        let step4 = step;
        let step2 = step4 << 1;
        let step1 = step2 << 1;
        let idx_l2_u = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
        let idx_l2_w = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
        let idx_l2_o0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let idx_l2_o1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let idx_dup2 = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
        let idx_l1_u = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_l1_w = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let idx_l1_o0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let idx_l1_o1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

        let n_blocks = n >> 4;
        for g in 0..n_blocks {
            let p0 = ptr.add(g << 4);
            let p1 = p0.add(8);
            let mut v0 = _mm512_loadu_si512(p0 as *const __m512i);
            let mut v1 = _mm512_loadu_si512(p1 as *const __m512i);

            // Stage len = 4
            let w4_0 = *twp.add(step4 + 2 * g) as i64;
            let w4_1 = *twp.add(step4 + 2 * g + 1) as i64;
            let vw4 = _mm512_setr_epi64(w4_0, w4_0, w4_0, w4_0, w4_1, w4_1, w4_1, w4_1);
            let u4 = _mm512_shuffle_i64x2(v0, v1, 0x44);
            let w4 = _mm512_shuffle_i64x2(v0, v1, 0xEE);
            let prod4 = gl_mul_nc_x8(w4, vw4);
            let lo4 = gl_add_nc_x8(u4, prod4);
            let hi4 = gl_sub_nc_x8(u4, prod4);
            v0 = _mm512_shuffle_i64x2(lo4, hi4, 0x44);
            v1 = _mm512_shuffle_i64x2(lo4, hi4, 0xEE);

            // Stage len = 2
            let t2 = _mm256_loadu_si256(twp.add(step2 + 4 * g) as *const __m256i);
            let vw2 = _mm512_permutexvar_epi64(idx_dup2, _mm512_castsi256_si512(t2));
            let u2 = _mm512_permutex2var_epi64(v0, idx_l2_u, v1);
            let w2 = _mm512_permutex2var_epi64(v0, idx_l2_w, v1);
            let prod2 = gl_mul_nc_x8(w2, vw2);
            let lo2 = gl_add_nc_x8(u2, prod2);
            let hi2 = gl_sub_nc_x8(u2, prod2);
            v0 = _mm512_permutex2var_epi64(lo2, idx_l2_o0, hi2);
            v1 = _mm512_permutex2var_epi64(lo2, idx_l2_o1, hi2);

            // Stage len = 1
            let vw1 = _mm512_loadu_si512(twp.add(step1 + 8 * g) as *const __m512i);
            let u1 = _mm512_permutex2var_epi64(v0, idx_l1_u, v1);
            let w1 = _mm512_permutex2var_epi64(v0, idx_l1_w, v1);
            let prod1 = gl_mul_nc_x8(w1, vw1);
            let lo1 = gl_add_nc_x8(u1, prod1);
            let hi1 = gl_sub_nc_x8(u1, prod1);
            v0 = _mm512_permutex2var_epi64(lo1, idx_l1_o0, hi1);
            v1 = _mm512_permutex2var_epi64(lo1, idx_l1_o1, hi1);

            _mm512_storeu_si512(p0 as *mut __m512i, v0);
            _mm512_storeu_si512(p1 as *mut __m512i, v1);
        }
    }
}

/// Core 8-wide AVX-512 Gentleman-Sande inverse negacyclic Goldilocks NTT with register-fused
/// vectorized `len = 1 -> 2 -> 4` stages and optional final `n_inv` scaling (canonical output).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn gl_ntt_gs_inv_core_avx512(a: &mut [u64], tw: &[u64], n_inv_opt: Option<u64>) {
    debug_assert!(a.len() >= 16 && a.len().is_power_of_two());
    unsafe {
        let n = a.len();
        let ptr = a.as_mut_ptr();
        let twp = tw.as_ptr();
        let step1 = n >> 1;
        let step2 = n >> 2;
        let step4 = n >> 3;

        let idx_l1_u = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_l1_w = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let idx_l1_o0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let idx_l1_o1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
        let idx_l2_u = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
        let idx_l2_w = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
        let idx_l2_o0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let idx_l2_o1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let idx_dup2 = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);

        // Register-fused vectorized `len = 1 -> 2 -> 4` on 16-element blocks.
        let n_blocks = n >> 4;
        for g in 0..n_blocks {
            let p0 = ptr.add(g << 4);
            let p1 = p0.add(8);
            let mut v0 = _mm512_loadu_si512(p0 as *const __m512i);
            let mut v1 = _mm512_loadu_si512(p1 as *const __m512i);

            // Stage len = 1
            let vw1 = _mm512_loadu_si512(twp.add(step1 + 8 * g) as *const __m512i);
            let u1 = _mm512_permutex2var_epi64(v0, idx_l1_u, v1);
            let w1 = _mm512_permutex2var_epi64(v0, idx_l1_w, v1);
            let lo1 = gl_add_nc_x8(u1, w1);
            let hi1 = gl_mul_nc_x8(gl_sub_nc_x8(u1, w1), vw1);
            v0 = _mm512_permutex2var_epi64(lo1, idx_l1_o0, hi1);
            v1 = _mm512_permutex2var_epi64(lo1, idx_l1_o1, hi1);

            // Stage len = 2
            let t2 = _mm256_loadu_si256(twp.add(step2 + 4 * g) as *const __m256i);
            let vw2 = _mm512_permutexvar_epi64(idx_dup2, _mm512_castsi256_si512(t2));
            let u2 = _mm512_permutex2var_epi64(v0, idx_l2_u, v1);
            let w2 = _mm512_permutex2var_epi64(v0, idx_l2_w, v1);
            let lo2 = gl_add_nc_x8(u2, w2);
            let hi2 = gl_mul_nc_x8(gl_sub_nc_x8(u2, w2), vw2);
            v0 = _mm512_permutex2var_epi64(lo2, idx_l2_o0, hi2);
            v1 = _mm512_permutex2var_epi64(lo2, idx_l2_o1, hi2);

            // Stage len = 4
            let w4_0 = *twp.add(step4 + 2 * g) as i64;
            let w4_1 = *twp.add(step4 + 2 * g + 1) as i64;
            let vw4 = _mm512_setr_epi64(w4_0, w4_0, w4_0, w4_0, w4_1, w4_1, w4_1, w4_1);
            let u4 = _mm512_shuffle_i64x2(v0, v1, 0x44);
            let w4 = _mm512_shuffle_i64x2(v0, v1, 0xEE);
            let lo4 = gl_add_nc_x8(u4, w4);
            let hi4 = gl_mul_nc_x8(gl_sub_nc_x8(u4, w4), vw4);
            v0 = _mm512_shuffle_i64x2(lo4, hi4, 0x44);
            v1 = _mm512_shuffle_i64x2(lo4, hi4, 0xEE);

            _mm512_storeu_si512(p0 as *mut __m512i, v0);
            _mm512_storeu_si512(p1 as *mut __m512i, v1);
        }

        let mut len = 8usize;
        let mut step = n >> 4;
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
        if let Some(n_inv) = n_inv_opt {
            let vn = _mm512_set1_epi64(n_inv as i64);
            let mut i = 0usize;
            while i < n {
                let p = ptr.add(i);
                let v = _mm512_loadu_si512(p as *const __m512i);
                _mm512_storeu_si512(p as *mut __m512i, gl_canon_x8(gl_mul_nc_x8(v, vn)));
                i += 8;
            }
        } else {
            let mut i = 0usize;
            while i < n {
                let p = ptr.add(i);
                let v = _mm512_loadu_si512(p as *const __m512i);
                _mm512_storeu_si512(p as *mut __m512i, gl_canon_x8(v));
                i += 8;
            }
        }
    }
}

/// 8-wide AVX-512 Gentleman-Sande inverse negacyclic Goldilocks NTT (canonical output in `[0, p)`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn gl_ntt_gs_inv_avx512(a: &mut [u64], tw: &[u64], n_inv: u64) {
    unsafe { gl_ntt_gs_inv_core_avx512(a, tw, Some(n_inv)) }
}

/// 8-wide AVX-512 unscaled Gentleman-Sande inverse negacyclic Goldilocks NTT (canonical output in `[0, p)`).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn gl_ntt_gs_inv_unscaled_avx512(a: &mut [u64], tw: &[u64]) {
    unsafe { gl_ntt_gs_inv_core_avx512(a, tw, None) }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn gl2_mul_nc_x8(a0: __m512i, a1: __m512i, b0: __m512i, b1: __m512i) -> (__m512i, __m512i) {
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
    use crate::field::goldilocks::{Gl2, gl_add, gl_canon};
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
        let mut g0 = Gl2 {
            c0: hsum_gl(g0_c0),
            c1: hsum_gl(g0_c1),
        };
        let mut g2 = Gl2 {
            c0: hsum_gl(g2_c0),
            c1: hsum_gl(g2_c1),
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
        (
            Gl2 {
                c0: gl_canon(g0.c0),
                c1: gl_canon(g0.c1),
            },
            Gl2 {
                c0: gl_canon(g2.c0),
                c1: gl_canon(g2.c1),
            },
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
