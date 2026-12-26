//! 8-wide AVX-512 Crandall `Q64` / `Q64Ext` sumcheck, KN(32, 32) transpose, and leaf kernels.

use std::arch::x86_64::*;

use super::goldilocks::mul64x64_to_128_x8;
use crate::field::q64::{Q64_P, Q64Ext, R128_D};
use crate::ring::s648::S648_D;

const Q64_C: u64 = 59;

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

/// Fast 8-wide canonical multiply `a * c mod Q64_P` for any small constant `c < 2^16`
/// (e.g. `FALCON_Q = 12289`): 11 instructions, 3 `vpmuludq`s (half the cost of `q64_mul_x8`).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64_mul_small_x8(a: __m512i, vc: __m512i) -> __m512i {
    unsafe {
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let lo = _mm512_mul_epu32(a, vc);
        let hi = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), vc);
        let hi_hi = _mm512_srli_epi64(hi, 32);
        let s = _mm512_add_epi64(lo, _mm512_mul_epu32(hi_hi, v59));
        let hi_lo = _mm512_slli_epi64(hi, 32);
        let sum = _mm512_add_epi64(s, hi_lo);
        let c0 = _mm512_cmplt_epu64_mask(sum, s);
        let sum2 = _mm512_mask_add_epi64(sum, c0, sum, v59);
        let ge = _mm512_cmpge_epu64_mask(sum2, vq);
        _mm512_mask_sub_epi64(sum2, ge, sum2, vq)
    }
}

/// 8-wide 2-mul `Q64Ext` squaring in `F_q[u]/(u^2 - 2)`:
/// `m0 = a0 * a1`, `m1 = (a0 + a1) * (a0 + 2*a1)`, `c0 = m1 - 3*m0`, `c1 = 2*m0`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64ext_sq_x8(a0: __m512i, a1: __m512i) -> (__m512i, __m512i) {
    unsafe {
        let m0 = q64_mul_x8(a0, a1);
        let s1 = q64_add_x8(a0, a1);
        let s2 = q64_add_x8(s1, a1);
        let m1 = q64_mul_x8(s1, s2);
        let c1 = q64_add_x8(m0, m0);
        let c0 = q64_sub_x8(m1, q64_add_x8(m0, c1));
        (c0, c1)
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
pub(super) unsafe fn store8_q64ext_soa(ptr: *mut Q64Ext, c0: __m512i, c1: __m512i) {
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
pub(super) unsafe fn load8_pairs_q64ext_soa(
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

/// 8-wide AVX-512 single-vector fold `dst[off] = src[2*off] + r * (src[2*off+1] - src[2*off])`,
/// supporting odd `src.len()` (implicit trailing zero) for zero-RAM reverse-wavefront folding!
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn sumcheck_fold_q64_slice_avx512(src: &[Q64Ext], dst: &mut [Q64Ext], r: Q64Ext) {
    unsafe {
        let n = dst.len();
        let full_pairs = (src.len() / 2).min(n);
        let vr0 = _mm512_set1_epi64(r.c0 as i64);
        let vr1 = _mm512_set1_epi64(r.c1 as i64);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let n8 = full_pairs & !7;
        let mut off = 0usize;
        while off < n8 {
            let (x0_0, x0_1, x1_0, x1_1) = load8_pairs_q64ext_soa(sp.add(2 * off));
            let d0 = q64_sub_x8(x1_0, x0_0);
            let d1 = q64_sub_x8(x1_1, x0_1);
            let (m0, m1) = q64ext_mul_x8(vr0, vr1, d0, d1);
            store8_q64ext_soa(dp.add(off), q64_add_x8(x0_0, m0), q64_add_x8(x0_1, m1));
            off += 8;
        }
        while off < n {
            let x0 = if 2 * off < src.len() {
                src[2 * off]
            } else {
                Q64Ext::ZERO
            };
            let x1 = if 2 * off + 1 < src.len() {
                src[2 * off + 1]
            } else {
                Q64Ext::ZERO
            };
            dst[off] = x0.add(r.mul(x1.sub(x0)));
            off += 1;
        }
    }
}

/// 8-wide AVX-512IFMA biased Round-0 evaluation for compact `a_small: &[i16]`:
/// shifts `a0, a2 = 2*a1 - a0` by `BIAS = 2^17` (`< 2^18`), splits `b` into 32+32 limbs,
/// and accumulates `18b x 32b = 50b < 52b` in 8 `vpmadd52lo_epu64`s (6.5× fewer insns than 64x64)!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn sumcheck_round0_eval_i16_ifma_avx512(
    a_small: &[i16],
    b: &[Q64Ext],
    start: usize,
    end: usize,
) -> (Q64Ext, Q64Ext) {
    use crate::field::q64::{q_add, q_neg, q_reduce128};
    const BIAS: i64 = 1i64 << 17; // 131_072 > 3 * 32768 = 98_304
    const FLUSH_PAIRS: usize = 2048 * 8; // 2048 SIMD iterations -> max acc = 2048 * 2^50 = 2^61 < 2^64
    let full_end = (a_small.len().min(b.len()) / 2).min(end);
    unsafe {
        let v_bias = _mm512_set1_epi64(BIAS);
        let v_mask32 = _mm512_set1_epi64(0xFFFF_FFFFu64 as i64);
        let v_zero = _mm512_setzero_si512();
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let ap = a_small.as_ptr();
        let bp = b.as_ptr();

        let reduce_biased = |alo: __m512i, ahi: __m512i, slo: __m512i, shi: __m512i| -> u64 {
            let mut a_lo = [0u64; 8];
            let mut a_hi = [0u64; 8];
            let mut s_lo = [0u64; 8];
            let mut s_hi = [0u64; 8];
            _mm512_storeu_si512(a_lo.as_mut_ptr() as *mut __m512i, alo);
            _mm512_storeu_si512(a_hi.as_mut_ptr() as *mut __m512i, ahi);
            _mm512_storeu_si512(s_lo.as_mut_ptr() as *mut __m512i, slo);
            _mm512_storeu_si512(s_hi.as_mut_ptr() as *mut __m512i, shi);
            let mut acc_i128 = 0i128;
            for k in 0..8 {
                let pos = (a_lo[k] as u128) + ((a_hi[k] as u128) << 32);
                let sub = (BIAS as u128) * ((s_lo[k] as u128) + ((s_hi[k] as u128) << 32));
                acc_i128 += (pos as i128) - (sub as i128);
            }
            if acc_i128 >= 0 {
                q_reduce128(acc_i128 as u128)
            } else {
                q_neg(q_reduce128(acc_i128.unsigned_abs()))
            }
        };

        let mut g0 = Q64Ext::ZERO;
        let mut g2 = Q64Ext::ZERO;
        let mut i = start;
        let end8 = start + ((full_end.saturating_sub(start)) & !7);
        while i < end8 {
            let blk_end = (i + FLUSH_PAIRS).min(end8);
            let mut g0_c0_lo = v_zero;
            let mut g0_c0_hi = v_zero;
            let mut g0_c1_lo = v_zero;
            let mut g0_c1_hi = v_zero;
            let mut s0_c0_lo = v_zero;
            let mut s0_c0_hi = v_zero;
            let mut s0_c1_lo = v_zero;
            let mut s0_c1_hi = v_zero;

            let mut g2_c0_lo = v_zero;
            let mut g2_c0_hi = v_zero;
            let mut g2_c1_lo = v_zero;
            let mut g2_c1_hi = v_zero;
            let mut s2_c0_lo = v_zero;
            let mut s2_c0_hi = v_zero;
            let mut s2_c1_lo = v_zero;
            let mut s2_c1_hi = v_zero;

            while i < blk_end {
                let raw0 = _mm_loadu_si128(ap.add(2 * i) as *const __m128i);
                let raw1 = _mm_loadu_si128(ap.add(2 * i + 8) as *const __m128i);
                let aw0 = _mm512_cvtepi16_epi64(raw0);
                let aw1 = _mm512_cvtepi16_epi64(raw1);
                let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
                let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
                let a2_i = _mm512_sub_epi64(_mm512_add_epi64(a1_i, a1_i), a0_i);
                let u0 = _mm512_add_epi64(a0_i, v_bias);
                let u2 = _mm512_add_epi64(a2_i, v_bias);

                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));

                let b0_0l = _mm512_and_si512(b0_0, v_mask32);
                let b0_0h = _mm512_srli_epi64(b0_0, 32);
                let b0_1l = _mm512_and_si512(b0_1, v_mask32);
                let b0_1h = _mm512_srli_epi64(b0_1, 32);

                g0_c0_lo = _mm512_madd52lo_epu64(g0_c0_lo, u0, b0_0l);
                g0_c0_hi = _mm512_madd52lo_epu64(g0_c0_hi, u0, b0_0h);
                g0_c1_lo = _mm512_madd52lo_epu64(g0_c1_lo, u0, b0_1l);
                g0_c1_hi = _mm512_madd52lo_epu64(g0_c1_hi, u0, b0_1h);
                s0_c0_lo = _mm512_add_epi64(s0_c0_lo, b0_0l);
                s0_c0_hi = _mm512_add_epi64(s0_c0_hi, b0_0h);
                s0_c1_lo = _mm512_add_epi64(s0_c1_lo, b0_1l);
                s0_c1_hi = _mm512_add_epi64(s0_c1_hi, b0_1h);

                let b2_0 = q64_sub_x8(q64_add_x8(b1_0, b1_0), b0_0);
                let b2_1 = q64_sub_x8(q64_add_x8(b1_1, b1_1), b0_1);
                let b2_0l = _mm512_and_si512(b2_0, v_mask32);
                let b2_0h = _mm512_srli_epi64(b2_0, 32);
                let b2_1l = _mm512_and_si512(b2_1, v_mask32);
                let b2_1h = _mm512_srli_epi64(b2_1, 32);

                g2_c0_lo = _mm512_madd52lo_epu64(g2_c0_lo, u2, b2_0l);
                g2_c0_hi = _mm512_madd52lo_epu64(g2_c0_hi, u2, b2_0h);
                g2_c1_lo = _mm512_madd52lo_epu64(g2_c1_lo, u2, b2_1l);
                g2_c1_hi = _mm512_madd52lo_epu64(g2_c1_hi, u2, b2_1h);
                s2_c0_lo = _mm512_add_epi64(s2_c0_lo, b2_0l);
                s2_c0_hi = _mm512_add_epi64(s2_c0_hi, b2_0h);
                s2_c1_lo = _mm512_add_epi64(s2_c1_lo, b2_1l);
                s2_c1_hi = _mm512_add_epi64(s2_c1_hi, b2_1h);

                i += 8;
            }
            g0.c0 = q_add(g0.c0, reduce_biased(g0_c0_lo, g0_c0_hi, s0_c0_lo, s0_c0_hi));
            g0.c1 = q_add(g0.c1, reduce_biased(g0_c1_lo, g0_c1_hi, s0_c1_lo, s0_c1_hi));
            g2.c0 = q_add(g2.c0, reduce_biased(g2_c0_lo, g2_c0_hi, s2_c0_lo, s2_c0_hi));
            g2.c1 = q_add(g2.c1, reduce_biased(g2_c1_lo, g2_c1_hi, s2_c1_lo, s2_c1_hi));
        }

        while i < end {
            let a0 = if 2 * i < a_small.len() {
                a_small[2 * i] as i64
            } else {
                0
            };
            let a1 = if 2 * i + 1 < a_small.len() {
                a_small[2 * i + 1] as i64
            } else {
                0
            };
            let b0 = if 2 * i < b.len() {
                b[2 * i]
            } else {
                Q64Ext::ZERO
            };
            let b1 = if 2 * i + 1 < b.len() {
                b[2 * i + 1]
            } else {
                Q64Ext::ZERO
            };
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

/// 8-wide AVX-512IFMA biased Round-0 evaluation for compact `a_small: &[i8]`:
/// shifts `a0, a2 = 2*a1 - a0` by `BIAS = 512` (`< 2^10`), splits `b` into 32+32 limbs,
/// and accumulates `10b x 32b = 42b < 52b` in 8 `vpmadd52lo_epu64`s!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn sumcheck_round0_eval_i8_ifma_avx512(
    a_small: &[i8],
    b: &[Q64Ext],
    start: usize,
    end: usize,
) -> (Q64Ext, Q64Ext) {
    use crate::field::q64::{q_add, q_neg, q_reduce128};
    const BIAS: i64 = 512; // > 3 * 128 = 384
    const FLUSH_PAIRS: usize = 2048 * 8;
    let full_end = (a_small.len().min(b.len()) / 2).min(end);
    unsafe {
        let v_bias = _mm512_set1_epi64(BIAS);
        let v_mask32 = _mm512_set1_epi64(0xFFFF_FFFFu64 as i64);
        let v_zero = _mm512_setzero_si512();
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let ap = a_small.as_ptr();
        let bp = b.as_ptr();

        let reduce_biased = |alo: __m512i, ahi: __m512i, slo: __m512i, shi: __m512i| -> u64 {
            let mut a_lo = [0u64; 8];
            let mut a_hi = [0u64; 8];
            let mut s_lo = [0u64; 8];
            let mut s_hi = [0u64; 8];
            _mm512_storeu_si512(a_lo.as_mut_ptr() as *mut __m512i, alo);
            _mm512_storeu_si512(a_hi.as_mut_ptr() as *mut __m512i, ahi);
            _mm512_storeu_si512(s_lo.as_mut_ptr() as *mut __m512i, slo);
            _mm512_storeu_si512(s_hi.as_mut_ptr() as *mut __m512i, shi);
            let mut acc_i128 = 0i128;
            for k in 0..8 {
                let pos = (a_lo[k] as u128) + ((a_hi[k] as u128) << 32);
                let sub = (BIAS as u128) * ((s_lo[k] as u128) + ((s_hi[k] as u128) << 32));
                acc_i128 += (pos as i128) - (sub as i128);
            }
            if acc_i128 >= 0 {
                q_reduce128(acc_i128 as u128)
            } else {
                q_neg(q_reduce128(acc_i128.unsigned_abs()))
            }
        };

        let mut g0 = Q64Ext::ZERO;
        let mut g2 = Q64Ext::ZERO;
        let mut i = start;
        let end8 = start + ((full_end.saturating_sub(start)) & !7);
        while i < end8 {
            let blk_end = (i + FLUSH_PAIRS).min(end8);
            let mut g0_c0_lo = v_zero;
            let mut g0_c0_hi = v_zero;
            let mut g0_c1_lo = v_zero;
            let mut g0_c1_hi = v_zero;
            let mut s0_c0_lo = v_zero;
            let mut s0_c0_hi = v_zero;
            let mut s0_c1_lo = v_zero;
            let mut s0_c1_hi = v_zero;

            let mut g2_c0_lo = v_zero;
            let mut g2_c0_hi = v_zero;
            let mut g2_c1_lo = v_zero;
            let mut g2_c1_hi = v_zero;
            let mut s2_c0_lo = v_zero;
            let mut s2_c0_hi = v_zero;
            let mut s2_c1_lo = v_zero;
            let mut s2_c1_hi = v_zero;

            while i < blk_end {
                let raw0 = _mm_loadl_epi64(ap.add(2 * i) as *const __m128i);
                let raw1 = _mm_loadl_epi64(ap.add(2 * i + 8) as *const __m128i);
                let aw0 = _mm512_cvtepi8_epi64(raw0);
                let aw1 = _mm512_cvtepi8_epi64(raw1);
                let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
                let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
                let a2_i = _mm512_sub_epi64(_mm512_add_epi64(a1_i, a1_i), a0_i);
                let u0 = _mm512_add_epi64(a0_i, v_bias);
                let u2 = _mm512_add_epi64(a2_i, v_bias);

                let (b0_0, b0_1, b1_0, b1_1) = load8_pairs_q64ext_soa(bp.add(2 * i));

                let b0_0l = _mm512_and_si512(b0_0, v_mask32);
                let b0_0h = _mm512_srli_epi64(b0_0, 32);
                let b0_1l = _mm512_and_si512(b0_1, v_mask32);
                let b0_1h = _mm512_srli_epi64(b0_1, 32);

                g0_c0_lo = _mm512_madd52lo_epu64(g0_c0_lo, u0, b0_0l);
                g0_c0_hi = _mm512_madd52lo_epu64(g0_c0_hi, u0, b0_0h);
                g0_c1_lo = _mm512_madd52lo_epu64(g0_c1_lo, u0, b0_1l);
                g0_c1_hi = _mm512_madd52lo_epu64(g0_c1_hi, u0, b0_1h);
                s0_c0_lo = _mm512_add_epi64(s0_c0_lo, b0_0l);
                s0_c0_hi = _mm512_add_epi64(s0_c0_hi, b0_0h);
                s0_c1_lo = _mm512_add_epi64(s0_c1_lo, b0_1l);
                s0_c1_hi = _mm512_add_epi64(s0_c1_hi, b0_1h);

                let b2_0 = q64_sub_x8(q64_add_x8(b1_0, b1_0), b0_0);
                let b2_1 = q64_sub_x8(q64_add_x8(b1_1, b1_1), b0_1);
                let b2_0l = _mm512_and_si512(b2_0, v_mask32);
                let b2_0h = _mm512_srli_epi64(b2_0, 32);
                let b2_1l = _mm512_and_si512(b2_1, v_mask32);
                let b2_1h = _mm512_srli_epi64(b2_1, 32);

                g2_c0_lo = _mm512_madd52lo_epu64(g2_c0_lo, u2, b2_0l);
                g2_c0_hi = _mm512_madd52lo_epu64(g2_c0_hi, u2, b2_0h);
                g2_c1_lo = _mm512_madd52lo_epu64(g2_c1_lo, u2, b2_1l);
                g2_c1_hi = _mm512_madd52lo_epu64(g2_c1_hi, u2, b2_1h);
                s2_c0_lo = _mm512_add_epi64(s2_c0_lo, b2_0l);
                s2_c0_hi = _mm512_add_epi64(s2_c0_hi, b2_0h);
                s2_c1_lo = _mm512_add_epi64(s2_c1_lo, b2_1l);
                s2_c1_hi = _mm512_add_epi64(s2_c1_hi, b2_1h);

                i += 8;
            }
            g0.c0 = q_add(g0.c0, reduce_biased(g0_c0_lo, g0_c0_hi, s0_c0_lo, s0_c0_hi));
            g0.c1 = q_add(g0.c1, reduce_biased(g0_c1_lo, g0_c1_hi, s0_c1_lo, s0_c1_hi));
            g2.c0 = q_add(g2.c0, reduce_biased(g2_c0_lo, g2_c0_hi, s2_c0_lo, s2_c0_hi));
            g2.c1 = q_add(g2.c1, reduce_biased(g2_c1_lo, g2_c1_hi, s2_c1_lo, s2_c1_hi));
        }

        while i < end {
            let a0 = if 2 * i < a_small.len() {
                a_small[2 * i] as i64
            } else {
                0
            };
            let a1 = if 2 * i + 1 < a_small.len() {
                a_small[2 * i + 1] as i64
            } else {
                0
            };
            let b0 = if 2 * i < b.len() {
                b[2 * i]
            } else {
                Q64Ext::ZERO
            };
            let b1 = if 2 * i + 1 < b.len() {
                b[2 * i + 1]
            } else {
                Q64Ext::ZERO
            };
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

/// 8-wide AVX-512 Round-0 `a`-only fold for compact `a_small: &[i8]` (`b` already folded in-place!).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn sumcheck_round0_fold_a_i8_avx512(
    a_small: &[i8],
    a_dst: &mut [Q64Ext],
    base: usize,
    r0: Q64Ext,
) {
    unsafe {
        let n = a_dst.len();
        let full_pairs = (a_small.len() / 2).saturating_sub(base).min(n);
        let vr0 = _mm512_set1_epi64(r0.c0 as i64);
        let vr1 = _mm512_set1_epi64(r0.c1 as i64);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let ap = a_small.as_ptr();
        let adp = a_dst.as_mut_ptr();
        let n8 = full_pairs & !7;
        let mut off = 0usize;
        while off < n8 {
            let i = base + off;
            let raw0 = _mm_loadl_epi64(ap.add(2 * i) as *const __m128i);
            let raw1 = _mm_loadl_epi64(ap.add(2 * i + 8) as *const __m128i);
            let aw0 = _mm512_cvtepi8_epi64(raw0);
            let aw1 = _mm512_cvtepi8_epi64(raw1);
            let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
            let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
            let da_q = q64_from_i64_x8(_mm512_sub_epi64(a1_i, a0_i));
            let a0_q = q64_from_i64_x8(a0_i);
            let fa0 = q64_add_x8(a0_q, q64_mul_x8(vr0, da_q));
            let fa1 = q64_mul_x8(vr1, da_q);
            store8_q64ext_soa(adp.add(off), fa0, fa1);
            off += 8;
        }
        while off < n {
            let i = base + off;
            let a0 = if 2 * i < a_small.len() {
                a_small[2 * i] as i64
            } else {
                0
            };
            let a1 = if 2 * i + 1 < a_small.len() {
                a_small[2 * i + 1] as i64
            } else {
                0
            };
            a_dst[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            off += 1;
        }
    }
}

/// 8-wide AVX-512 Round-0 `a`-only fold for compact `a_small: &[i16]` (`b` already folded in-place!).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn sumcheck_round0_fold_a_i16_avx512(
    a_small: &[i16],
    a_dst: &mut [Q64Ext],
    base: usize,
    r0: Q64Ext,
) {
    unsafe {
        let n = a_dst.len();
        let full_pairs = (a_small.len() / 2).saturating_sub(base).min(n);
        let vr0 = _mm512_set1_epi64(r0.c0 as i64);
        let vr1 = _mm512_set1_epi64(r0.c1 as i64);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let ap = a_small.as_ptr();
        let adp = a_dst.as_mut_ptr();
        let n8 = full_pairs & !7;
        let mut off = 0usize;
        while off < n8 {
            let i = base + off;
            let raw0 = _mm_loadu_si128(ap.add(2 * i) as *const __m128i);
            let raw1 = _mm_loadu_si128(ap.add(2 * i + 8) as *const __m128i);
            let aw0 = _mm512_cvtepi16_epi64(raw0);
            let aw1 = _mm512_cvtepi16_epi64(raw1);
            let a0_i = _mm512_permutex2var_epi64(aw0, idx_even, aw1);
            let a1_i = _mm512_permutex2var_epi64(aw0, idx_odd, aw1);
            let da_q = q64_from_i64_x8(_mm512_sub_epi64(a1_i, a0_i));
            let a0_q = q64_from_i64_x8(a0_i);
            let fa0 = q64_add_x8(a0_q, q64_mul_x8(vr0, da_q));
            let fa1 = q64_mul_x8(vr1, da_q);
            store8_q64ext_soa(adp.add(off), fa0, fa1);
            off += 8;
        }
        while off < n {
            let i = base + off;
            let a0 = if 2 * i < a_small.len() {
                a_small[2 * i] as i64
            } else {
                0
            };
            let a1 = if 2 * i + 1 < a_small.len() {
                a_small[2 * i + 1] as i64
            } else {
                0
            };
            a_dst[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            off += 1;
        }
    }
}

/// 8-wide AVX-512 Round-0 `a`-only fold for `a_small: &[i64]` (`b` already folded in-place!).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn sumcheck_round0_fold_a_i64_avx512(
    a_small: &[i64],
    a_dst: &mut [Q64Ext],
    base: usize,
    r0: Q64Ext,
) {
    unsafe {
        let n = a_dst.len();
        let full_pairs = (a_small.len() / 2).saturating_sub(base).min(n);
        let vr0 = _mm512_set1_epi64(r0.c0 as i64);
        let vr1 = _mm512_set1_epi64(r0.c1 as i64);
        let idx_even = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_odd = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let ap = a_small.as_ptr();
        let adp = a_dst.as_mut_ptr();
        let n8 = full_pairs & !7;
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
            off += 8;
        }
        while off < n {
            let i = base + off;
            let a0 = if 2 * i < a_small.len() {
                a_small[2 * i]
            } else {
                0
            };
            let a1 = if 2 * i + 1 < a_small.len() {
                a_small[2 * i + 1]
            } else {
                0
            };
            a_dst[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            off += 1;
        }
    }
}

/// 8-wide AVX-512 `adjT` kernel for Bridge 1 (`c0..c0+8` contiguous in `aext`, `B8_W1 = 256` scaling)!
/// Uses deferred `pos`/`neg` carry-count accumulation (`1` reduction per 40 terms instead of 40)
/// and exact 5-instruction Crandall shift-fold `x * 256 mod (2^64 - 59)`!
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
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let aext_ptr = aext.as_ptr();
        let mut val0 = [0u64; 8];
        let mut val1 = [0u64; 8];
        let mut sc0 = [0u64; 8];
        let mut sc1 = [0u64; 8];

        #[inline]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
        unsafe fn mul256_q64_x8(x: __m512i, vq: __m512i, v59: __m512i) -> __m512i {
            unsafe {
                // x < Q64_P -> x * 256 == (x << 8) + 59 * (x >> 56)  (mod 2^64 - 59)
                let lo = _mm512_slli_epi64(x, 8);
                let hi59 = _mm512_mul_epu32(_mm512_srli_epi64(x, 56), v59);
                let s = _mm512_add_epi64(lo, hi59);
                let c = _mm512_cmplt_epu64_mask(s, lo);
                let s2 = _mm512_mask_add_epi64(s, c, s, v59);
                let ge = _mm512_cmpge_epu64_mask(s2, vq);
                _mm512_mask_sub_epi64(s2, ge, s2, vq)
            }
        }

        for j in 0..ms {
            let pos = &cs_pos[j];
            let sgn = &cs_sgn[j];
            let mut p0_lo = zero;
            let mut p0_hi = zero;
            let mut p1_lo = zero;
            let mut p1_hi = zero;
            let mut n0_lo = zero;
            let mut n0_hi = zero;
            let mut n1_lo = zero;
            let mut n1_hi = zero;
            for t in 0..40 {
                let k = pos[t] as usize;
                let sg = sgn[t];
                let signed_s = if (k & 1) == 0 { sg } else { -sg };
                let (v0, v1) = load8_q64ext_soa(aext_ptr.add((k << 2) + c0));
                if signed_s > 0 {
                    let s0 = _mm512_add_epi64(p0_lo, v0);
                    let c0m = _mm512_cmplt_epu64_mask(s0, p0_lo);
                    p0_lo = s0;
                    p0_hi = _mm512_mask_add_epi64(p0_hi, c0m, p0_hi, one);

                    let s1 = _mm512_add_epi64(p1_lo, v1);
                    let c1m = _mm512_cmplt_epu64_mask(s1, p1_lo);
                    p1_lo = s1;
                    p1_hi = _mm512_mask_add_epi64(p1_hi, c1m, p1_hi, one);
                } else {
                    let s0 = _mm512_add_epi64(n0_lo, v0);
                    let c0m = _mm512_cmplt_epu64_mask(s0, n0_lo);
                    n0_lo = s0;
                    n0_hi = _mm512_mask_add_epi64(n0_hi, c0m, n0_hi, one);

                    let s1 = _mm512_add_epi64(n1_lo, v1);
                    let c1m = _mm512_cmplt_epu64_mask(s1, n1_lo);
                    n1_lo = s1;
                    n1_hi = _mm512_mask_add_epi64(n1_hi, c1m, n1_hi, one);
                }
            }
            let acc0 = q64_sub_x8(
                q64_reduce128_x8(p0_lo, p0_hi),
                q64_reduce128_x8(n0_lo, n0_hi),
            );
            let acc1 = q64_sub_x8(
                q64_reduce128_x8(p1_lo, p1_hi),
                q64_reduce128_x8(n1_lo, n1_hi),
            );
            let s0 = mul256_q64_x8(acc0, vq, v59);
            let s1 = mul256_q64_x8(acc1, vq, v59);
            _mm512_storeu_si512(val0.as_mut_ptr() as *mut __m512i, acc0);
            _mm512_storeu_si512(val1.as_mut_ptr() as *mut __m512i, acc1);
            _mm512_storeu_si512(sc0.as_mut_ptr() as *mut __m512i, s0);
            _mm512_storeu_si512(sc1.as_mut_ptr() as *mut __m512i, s1);
            for dc in 0..8 {
                let base = dc * slot_stride + j;
                out_chunk[base] = Q64Ext {
                    c0: val0[dc],
                    c1: val1[dc],
                };
                out_chunk[base + ms] = Q64Ext {
                    c0: sc0[dc],
                    c1: sc1[dc],
                };
            }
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
        (
            mix(base),
            mix(base.wrapping_add(d1)),
            mix(base.wrapping_add(d2)),
        )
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
        if off < n {
            let x = (x_base + off) as u64;
            let (c0, c1) = kn_col8_dot_eta_x8(k0, k1, x, ep);
            let mut t0 = [0u64; 8];
            let mut t1 = [0u64; 8];
            _mm512_storeu_si512(t0.as_mut_ptr() as *mut __m512i, c0);
            _mm512_storeu_si512(t1.as_mut_ptr() as *mut __m512i, c1);
            let rem = n - off;
            for r in 0..rem {
                dst[off + r] = dst[off + r].add(Q64Ext {
                    c0: t0[r],
                    c1: t1[r],
                });
            }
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
                out = out.add(
                    Q64Ext {
                        c0: t0[r],
                        c1: t1[r],
                    }
                    .mul(eq_lo[off + r]),
                );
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

            let mut ll0a = zero;
            let mut cll0a = zero;
            let mut md0a = zero;
            let mut cmd0a = zero;
            let mut hh0a = zero;
            let mut chh0a = zero;
            let mut ll1a = zero;
            let mut cll1a = zero;
            let mut md1a = zero;
            let mut cmd1a = zero;
            let mut hh1a = zero;
            let mut chh1a = zero;

            let mut ll0b = zero;
            let mut cll0b = zero;
            let mut md0b = zero;
            let mut cmd0b = zero;
            let mut hh0b = zero;
            let mut chh0b = zero;
            let mut ll1b = zero;
            let mut cll1b = zero;
            let mut md1b = zero;
            let mut cmd1b = zero;
            let mut hh1b = zero;
            let mut chh1b = zero;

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
        let mut re0 = z;
        let mut re1 = z;
        let mut re2 = z;
        let mut re3 = z;
        let mut re4 = z;
        let mut re5 = z;
        let mut re6 = z;
        let mut re7 = z;
        let mut im0 = z;
        let mut im1 = z;
        let mut im2 = z;
        let mut im3 = z;
        let mut im4 = z;
        let mut im5 = z;
        let mut im6 = z;
        let mut im7 = z;

        for t in 0..32 {
            let idx = *nz_idx.get_unchecked(t) as usize;
            let cp = cos_t.get_unchecked(idx).as_ptr();
            let sp = sin_t.get_unchecked(idx).as_ptr();
            let c0 = _mm512_loadu_pd(cp.add(0));
            let s0 = _mm512_loadu_pd(sp.add(0));
            let c1 = _mm512_loadu_pd(cp.add(8));
            let s1 = _mm512_loadu_pd(sp.add(8));
            let c2 = _mm512_loadu_pd(cp.add(16));
            let s2 = _mm512_loadu_pd(sp.add(16));
            let c3 = _mm512_loadu_pd(cp.add(24));
            let s3 = _mm512_loadu_pd(sp.add(24));
            let c4 = _mm512_loadu_pd(cp.add(32));
            let s4 = _mm512_loadu_pd(sp.add(32));
            let c5 = _mm512_loadu_pd(cp.add(40));
            let s5 = _mm512_loadu_pd(sp.add(40));
            let c6 = _mm512_loadu_pd(cp.add(48));
            let s6 = _mm512_loadu_pd(sp.add(48));
            let c7 = _mm512_loadu_pd(cp.add(56));
            let s7 = _mm512_loadu_pd(sp.add(56));
            if *nz_sgn.get_unchecked(t) > 0 {
                re0 = _mm512_add_pd(re0, c0);
                im0 = _mm512_add_pd(im0, s0);
                re1 = _mm512_add_pd(re1, c1);
                im1 = _mm512_add_pd(im1, s1);
                re2 = _mm512_add_pd(re2, c2);
                im2 = _mm512_add_pd(im2, s2);
                re3 = _mm512_add_pd(re3, c3);
                im3 = _mm512_add_pd(im3, s3);
                re4 = _mm512_add_pd(re4, c4);
                im4 = _mm512_add_pd(im4, s4);
                re5 = _mm512_add_pd(re5, c5);
                im5 = _mm512_add_pd(im5, s5);
                re6 = _mm512_add_pd(re6, c6);
                im6 = _mm512_add_pd(im6, s6);
                re7 = _mm512_add_pd(re7, c7);
                im7 = _mm512_add_pd(im7, s7);
            } else {
                re0 = _mm512_sub_pd(re0, c0);
                im0 = _mm512_sub_pd(im0, s0);
                re1 = _mm512_sub_pd(re1, c1);
                im1 = _mm512_sub_pd(im1, s1);
                re2 = _mm512_sub_pd(re2, c2);
                im2 = _mm512_sub_pd(im2, s2);
                re3 = _mm512_sub_pd(re3, c3);
                im3 = _mm512_sub_pd(im3, s3);
                re4 = _mm512_sub_pd(re4, c4);
                im4 = _mm512_sub_pd(im4, s4);
                re5 = _mm512_sub_pd(re5, c5);
                im5 = _mm512_sub_pd(im5, s5);
                re6 = _mm512_sub_pd(re6, c6);
                im6 = _mm512_sub_pd(im6, s6);
                re7 = _mm512_sub_pd(re7, c7);
                im7 = _mm512_sub_pd(im7, s7);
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
                let v = Q64Ext {
                    c0: t0[k],
                    c1: t1[k],
                };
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
/// over `R_q = Z_q[Y]/(Y^128 + 1)` (`q = 2^64 - 59`).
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
    use crate::field::q64::{Q64ExtAcc, q_add};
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

/// Load 11 FIPS-197 AES-128 round keys broadcast across all four 128-bit lanes of ZMM registers.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn load_vaes512_rks(rk: &[[u8; 16]; 11]) -> [__m512i; 11] {
    unsafe {
        let mut vrk = [_mm512_setzero_si512(); 11];
        for r in 0..11 {
            vrk[r] = _mm512_broadcast_i32x4(_mm_loadu_si128(rk[r].as_ptr() as *const __m128i));
        }
        vrk
    }
}

/// Cold-path exact `< Q64_P` rejection retry for one ZMM (`4` AES blocks = `8` `u64` lanes).
#[cold]
#[inline(never)]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn vaes512_fix_bad_lanes(
    st: __m512i,
    ctr: __m512i,
    rk: &[[u8; 16]; 11],
    vq: __m512i,
) -> __m512i {
    unsafe {
        let bad = _mm512_cmpge_epu64_mask(st, vq);
        if bad == 0 {
            return st;
        }
        let mut ctr_arr = [0u64; 8];
        let mut r_arr = [0u64; 8];
        _mm512_storeu_si512(ctr_arr.as_mut_ptr() as *mut __m512i, ctr);
        _mm512_storeu_si512(r_arr.as_mut_ptr() as *mut __m512i, st);
        let aes = crate::aes128::Aes128Key { rk: *rk };
        for lane in 0..8usize {
            if ((bad >> lane) & 1) != 0 {
                r_arr[lane] = aes.retry_q64_lane(ctr_arr[lane & !1], lane & 1);
            }
        }
        _mm512_loadu_si512(r_arr.as_ptr() as *const __m512i)
    }
}

/// 2-ZMM interleaved VAES-512 encryption of `(ctr_a, ctr_b)` (`8` AES blocks = `16` `< Q64_P` `u64`s).
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
unsafe fn vaes512_ctr2_q64_x16(
    ctr_a: __m512i,
    ctr_b: __m512i,
    vrk: &[__m512i; 11],
    rk: &[[u8; 16]; 11],
    vq: __m512i,
) -> (__m512i, __m512i) {
    unsafe {
        let mut sa = _mm512_xor_si512(ctr_a, vrk[0]);
        let mut sb = _mm512_xor_si512(ctr_b, vrk[0]);
        for kr in &vrk[1..10] {
            sa = _mm512_aesenc_epi128(sa, *kr);
            sb = _mm512_aesenc_epi128(sb, *kr);
        }
        sa = _mm512_aesenclast_epi128(sa, vrk[10]);
        sb = _mm512_aesenclast_epi128(sb, vrk[10]);
        let bad = _mm512_cmpge_epu64_mask(sa, vq) | _mm512_cmpge_epu64_mask(sb, vq);
        if bad != 0 {
            sa = vaes512_fix_bad_lanes(sa, ctr_a, rk, vq);
            sb = vaes512_fix_bad_lanes(sb, ctr_b, rk, vq);
        }
        (sa, sb)
    }
}

/// 4-ZMM interleaved VAES-512 encryption of 16 AES blocks (`32` `< Q64_P` `u64`s), hiding VAES latency.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
#[allow(clippy::too_many_arguments)]
unsafe fn vaes512_ctr4_q64_x32(
    c0: __m512i,
    c1: __m512i,
    c2: __m512i,
    c3: __m512i,
    vrk: &[__m512i; 11],
    rk: &[[u8; 16]; 11],
    vq: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    unsafe {
        let mut s0 = _mm512_xor_si512(c0, vrk[0]);
        let mut s1 = _mm512_xor_si512(c1, vrk[0]);
        let mut s2 = _mm512_xor_si512(c2, vrk[0]);
        let mut s3 = _mm512_xor_si512(c3, vrk[0]);
        for kr in &vrk[1..10] {
            s0 = _mm512_aesenc_epi128(s0, *kr);
            s1 = _mm512_aesenc_epi128(s1, *kr);
            s2 = _mm512_aesenc_epi128(s2, *kr);
            s3 = _mm512_aesenc_epi128(s3, *kr);
        }
        s0 = _mm512_aesenclast_epi128(s0, vrk[10]);
        s1 = _mm512_aesenclast_epi128(s1, vrk[10]);
        s2 = _mm512_aesenclast_epi128(s2, vrk[10]);
        s3 = _mm512_aesenclast_epi128(s3, vrk[10]);
        let bad = _mm512_cmpge_epu64_mask(s0, vq)
            | _mm512_cmpge_epu64_mask(s1, vq)
            | _mm512_cmpge_epu64_mask(s2, vq)
            | _mm512_cmpge_epu64_mask(s3, vq);
        if bad != 0 {
            s0 = vaes512_fix_bad_lanes(s0, c0, rk, vq);
            s1 = vaes512_fix_bad_lanes(s1, c1, rk, vq);
            s2 = vaes512_fix_bad_lanes(s2, c2, rk, vq);
            s3 = vaes512_fix_bad_lanes(s3, c3, rk, vq);
        }
        (s0, s1, s2, s3)
    }
}

/// 4-way interleaved x86-64 AES-NI fallback generator (`128` `< Q64_P` coefficients, bit-exact with FIPS-197).
#[target_feature(enable = "aes")]
pub unsafe fn q64_flat_gen_poly_aesni(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j: usize,
    out: &mut [u64; R128_D],
) {
    let base_lo = ((row_k as u64) << 40) | ((j as u64) << 6);
    unsafe {
        let mut rks = [_mm_setzero_si128(); 11];
        for r in 0..11 {
            rks[r] = _mm_loadu_si128(rk[r].as_ptr() as *const __m128i);
        }
        let aes = crate::aes128::Aes128Key { rk: *rk };
        let dst = out.as_mut_ptr();
        for g in 0..16u64 {
            let b = g * 4;
            let mut s0 = _mm_xor_si128(_mm_set_epi64x(0, (base_lo | b) as i64), rks[0]);
            let mut s1 = _mm_xor_si128(_mm_set_epi64x(0, (base_lo | (b + 1)) as i64), rks[0]);
            let mut s2 = _mm_xor_si128(_mm_set_epi64x(0, (base_lo | (b + 2)) as i64), rks[0]);
            let mut s3 = _mm_xor_si128(_mm_set_epi64x(0, (base_lo | (b + 3)) as i64), rks[0]);
            for kr in &rks[1..10] {
                s0 = _mm_aesenc_si128(s0, *kr);
                s1 = _mm_aesenc_si128(s1, *kr);
                s2 = _mm_aesenc_si128(s2, *kr);
                s3 = _mm_aesenc_si128(s3, *kr);
            }
            s0 = _mm_aesenclast_si128(s0, rks[10]);
            s1 = _mm_aesenclast_si128(s1, rks[10]);
            s2 = _mm_aesenclast_si128(s2, rks[10]);
            s3 = _mm_aesenclast_si128(s3, rks[10]);
            let off = (b * 2) as usize;
            _mm_storeu_si128(dst.add(off) as *mut __m128i, s0);
            _mm_storeu_si128(dst.add(off + 2) as *mut __m128i, s1);
            _mm_storeu_si128(dst.add(off + 4) as *mut __m128i, s2);
            _mm_storeu_si128(dst.add(off + 6) as *mut __m128i, s3);
            for lane in 0..8usize {
                if out[off + lane] >= Q64_P {
                    out[off + lane] =
                        aes.retry_q64_lane(base_lo | (b + (lane as u64 / 2)), lane & 1);
                }
            }
        }
    }
}

/// 4-ZMM interleaved VAES-512 flat Ajtai polynomial generator: fills `out[0..128]` with canonical
/// `< Q64_P` coefficients bit-exact with `Aes128Key::gen_poly_q64_scalar(row_k, j)`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn q64_flat_gen_poly_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j: usize,
    out: &mut [u64; R128_D],
) {
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let base_lo = ((row_k as u64) << 40) | ((j as u64) << 6);
        let step4 = _mm512_setr_epi64(4, 0, 4, 0, 4, 0, 4, 0);
        let step16 = _mm512_setr_epi64(16, 0, 16, 0, 16, 0, 16, 0);
        let mut c0 = _mm512_setr_epi64(
            base_lo as i64,
            0,
            (base_lo | 1) as i64,
            0,
            (base_lo | 2) as i64,
            0,
            (base_lo | 3) as i64,
            0,
        );
        let mut c1 = _mm512_add_epi64(c0, step4);
        let mut c2 = _mm512_add_epi64(c1, step4);
        let mut c3 = _mm512_add_epi64(c2, step4);
        let dst = out.as_mut_ptr();
        for g in 0..4usize {
            let (r0, r1, r2, r3) = vaes512_ctr4_q64_x32(c0, c1, c2, c3, &vrk, rk, vq);
            let off = g * 32;
            _mm512_storeu_si512(dst.add(off) as *mut __m512i, r0);
            _mm512_storeu_si512(dst.add(off + 8) as *mut __m512i, r1);
            _mm512_storeu_si512(dst.add(off + 16) as *mut __m512i, r2);
            _mm512_storeu_si512(dst.add(off + 24) as *mut __m512i, r3);
            c0 = _mm512_add_epi64(c0, step16);
            c1 = _mm512_add_epi64(c1, step16);
            c2 = _mm512_add_epi64(c2, step16);
            c3 = _mm512_add_epi64(c3, step16);
        }
    }
}

/// 4-ZMM interleaved VAES-512 doubled flat Ajtai generator: fills `out[0..256]` with `[-A || +A]`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn q64_flat_gen_poly_ext_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j: usize,
    out: &mut [u64; 2 * R128_D],
) {
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let base_lo = ((row_k as u64) << 40) | ((j as u64) << 6);
        let step4 = _mm512_setr_epi64(4, 0, 4, 0, 4, 0, 4, 0);
        let step16 = _mm512_setr_epi64(16, 0, 16, 0, 16, 0, 16, 0);
        let mut c0 = _mm512_setr_epi64(
            base_lo as i64,
            0,
            (base_lo | 1) as i64,
            0,
            (base_lo | 2) as i64,
            0,
            (base_lo | 3) as i64,
            0,
        );
        let mut c1 = _mm512_add_epi64(c0, step4);
        let mut c2 = _mm512_add_epi64(c1, step4);
        let mut c3 = _mm512_add_epi64(c2, step4);
        let dst = out.as_mut_ptr();
        for g in 0..4usize {
            let (r0, r1, r2, r3) = vaes512_ctr4_q64_x32(c0, c1, c2, c3, &vrk, rk, vq);
            let off = g * 32;
            for (di, r) in [(0usize, r0), (8, r1), (16, r2), (24, r3)] {
                let nz = _mm512_cmpneq_epi64_mask(r, zero);
                let nr = _mm512_mask_sub_epi64(zero, nz, vq, r);
                _mm512_storeu_si512(dst.add(off + di) as *mut __m512i, nr);
                _mm512_storeu_si512(dst.add(R128_D + off + di) as *mut __m512i, r);
            }
            c0 = _mm512_add_epi64(c0, step16);
            c1 = _mm512_add_epi64(c1, step16);
            c2 = _mm512_add_epi64(c2, step16);
            c3 = _mm512_add_epi64(c3, step16);
        }
    }
}

/// Convert a canonical `[u64; 128]` polynomial in `R_q` to `n_primes` centered 50-bit IFMA NTTs.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn q64_flat_poly_to_ifma_ntt_avx512(
    raw: &[u64; R128_D],
    plans: &[crate::ring::ifma_ntt::IfmaNttPlan128; 3],
    n_primes: usize,
    out: &mut [[u64; R128_D]; 3],
) {
    const HALF_Q: u64 = (Q64_P - 1) / 2;
    const MASK50: u64 = (1u64 << 50) - 1;
    debug_assert!(n_primes == 2 || n_primes == 3);
    unsafe {
        let vq64 = _mm512_set1_epi64(Q64_P as i64);
        let vhalf_q = _mm512_set1_epi64(HALF_Q as i64);
        let vmask50 = _mm512_set1_epi64(MASK50 as i64);
        let zero = _mm512_setzero_si512();
        let vp0 = _mm512_set1_epi64(plans[0].p as i64);
        let vc0 = _mm512_set1_epi64(plans[0].c as i64);
        let vp1 = _mm512_set1_epi64(plans[1].p as i64);
        let vc1 = _mm512_set1_epi64(plans[1].c as i64);
        let vp2 = _mm512_set1_epi64(plans[2].p as i64);
        let vc2 = _mm512_set1_epi64(plans[2].c as i64);

        macro_rules! map_centered {
            ($mag:expr, $is_neg:expr, $vp:expr, $vc:expr) => {{
                let lo = _mm512_and_si512($mag, vmask50);
                let hi = _mm512_srli_epi64($mag, 50);
                let t = _mm512_add_epi64(lo, _mm512_mul_epu32(hi, $vc));
                let ge = _mm512_cmpge_epu64_mask(t, $vp);
                let r = _mm512_mask_sub_epi64(t, ge, t, $vp);
                let nz = _mm512_cmpneq_epi64_mask(r, zero);
                _mm512_mask_sub_epi64(r, $is_neg & nz, $vp, r)
            }};
        }

        let rp = raw.as_ptr();
        let p0 = out[0].as_mut_ptr();
        let p1 = out[1].as_mut_ptr();
        let p2 = out[2].as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let v = _mm512_loadu_si512(rp.add(off) as *const __m512i);
            let is_neg = _mm512_cmpgt_epu64_mask(v, vhalf_q);
            let mag = _mm512_mask_sub_epi64(v, is_neg, vq64, v);
            _mm512_storeu_si512(
                p0.add(off) as *mut __m512i,
                map_centered!(mag, is_neg, vp0, vc0),
            );
            _mm512_storeu_si512(
                p1.add(off) as *mut __m512i,
                map_centered!(mag, is_neg, vp1, vc1),
            );
            if n_primes == 3 {
                _mm512_storeu_si512(
                    p2.add(off) as *mut __m512i,
                    map_centered!(mag, is_neg, vp2, vc2),
                );
            }
        }
        for r in 0..n_primes {
            super::ifma::ifma_ntt128_fwd_avx512(&mut out[r], &plans[r]);
        }
    }
}

/// Fused 4-ZMM VAES-512 + centered-to-CRT conversion + AVX-512IFMA forward NTT across `n_primes`!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl,vaes")]
pub unsafe fn q64_flat_gen_poly_ifma_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j: usize,
    plans: &[crate::ring::ifma_ntt::IfmaNttPlan128; 3],
    n_primes: usize,
    out: &mut [[u64; R128_D]; 3],
) {
    unsafe {
        let mut raw = [0u64; R128_D];
        q64_flat_gen_poly_vaes512(rk, row_k, j, &mut raw);
        q64_flat_poly_to_ifma_ntt_avx512(&raw, plans, n_primes, out);
    }
}

/// Fused 4-ZMM VAES-512 + negacyclic adjoint + 3-prime centered CRT + IFMA forward NTT
/// (used in `flat_expand_transpose_*_into_q64`, eliminating scalar adjoint & mod-`p` loops!).
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl,vaes")]
pub unsafe fn q64_flat_gen_adj_ifma_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j: usize,
    plans: &[crate::ring::ifma_ntt::IfmaNttPlan128; 3],
    out: &mut [[u64; R128_D]; 3],
) {
    unsafe {
        let mut raw = [0u64; R128_D];
        q64_flat_gen_poly_vaes512(rk, row_k, j, &mut raw);
        let mut adj = [0u64; R128_D];
        adj[0] = raw[0];
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let rev_idx = _mm512_setr_epi64(7, 6, 5, 4, 3, 2, 1, 0);
        // `adj[1..128]` = negated reverse of `raw[1..128]`: load 8-element blocks ending at `128 - 8*blk`
        let rp = raw.as_ptr();
        let ap = adj.as_mut_ptr();
        for blk in 0..15usize {
            let src_lo = R128_D - 8 - blk * 8;
            let v = _mm512_loadu_si512(rp.add(src_lo) as *const __m512i);
            let vr = _mm512_permutexvar_epi64(rev_idx, v);
            let nz = _mm512_cmpneq_epi64_mask(vr, zero);
            let neg = _mm512_mask_sub_epi64(zero, nz, vq, vr);
            _mm512_storeu_si512(ap.add(1 + blk * 8) as *mut __m512i, neg);
        }
        // Remaining 7 lanes `t in 121..128` -> `raw[7..0]`
        for t in 121..R128_D {
            let v = raw[R128_D - t];
            adj[t] = if v == 0 { 0 } else { Q64_P - v };
        }
        q64_flat_poly_to_ifma_ntt_avx512(&adj, plans, 3, out);
    }
}

/// Zero-spill AVX-512IFMA + VAES-512 (`52+12` `vpmadd52`) seed-streamed flat Ajtai verifier contraction:
/// computes `out[i] = sum_{dj=0..eq_slice.len()} eq_slice[dj] * A[row_k, j_start + dj][i] (mod Q64_P)`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl,vaes")]
pub unsafe fn q64_flat_stream_comb_ifma_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j_start: usize,
    eq_slice: &[Q64Ext],
    out: &mut [Q64Ext; R128_D],
) {
    const MASK52: u64 = (1u64 << 52) - 1;
    const MASK24: u64 = (1u64 << 24) - 1;
    const CHUNK: usize = 1024;
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vmask52 = _mm512_set1_epi64(MASK52 as i64);
        let vmask24 = _mm512_set1_epi64(MASK24 as i64);
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let v3481 = _mm512_set1_epi64((Q64_C * Q64_C) as i64);
        let vstep_j = _mm512_setr_epi64(64, 0, 64, 0, 64, 0, 64, 0);

        let mut acc_c0 = [zero; R128_D / 8];
        let mut acc_c1 = [zero; R128_D / 8];

        macro_rules! fold_ifma_q64 {
            ($s0:expr, $s1:expr, $s2:expr) => {{
                let s1_lo = _mm512_slli_epi64($s1, 52);
                let s1_hi = _mm512_srli_epi64($s1, 12);
                let lo0 = _mm512_add_epi64($s0, s1_lo);
                let c0 = _mm512_cmplt_epu64_mask(lo0, $s0);
                let hi0 = _mm512_mask_add_epi64(s1_hi, c0, s1_hi, one);

                let s2_lo = _mm512_and_si512($s2, vmask24);
                let s2_hi = _mm512_srli_epi64($s2, 24);
                let p59 = _mm512_mul_epu32(s2_lo, v59);
                let p59_lo = _mm512_slli_epi64(_mm512_and_si512(p59, vmask24), 40);
                let p59_hi = _mm512_srli_epi64(p59, 24);
                let term_hi = _mm512_mul_epu32(s2_hi, v3481);

                let lo1 = _mm512_add_epi64(lo0, p59_lo);
                let c1 = _mm512_cmplt_epu64_mask(lo1, lo0);
                let lo2 = _mm512_add_epi64(lo1, term_hi);
                let c2 = _mm512_cmplt_epu64_mask(lo2, lo1);

                let hi1 = _mm512_add_epi64(hi0, p59_hi);
                let hi2 = _mm512_mask_add_epi64(hi1, c1, hi1, one);
                let hi3 = _mm512_mask_add_epi64(hi2, c2, hi2, one);
                q64_reduce128_x8(lo2, hi3)
            }};
        }

        let mut ch_off = 0usize;
        while ch_off < eq_slice.len() {
            let ch_len = CHUNK.min(eq_slice.len() - ch_off);
            let ch_eq = &eq_slice[ch_off..ch_off + ch_len];
            let base_lo = ((row_k as u64) << 40) | (((j_start + ch_off) as u64) << 6);

            for blk_pair in 0..(R128_D / 16) {
                let b0 = blk_pair * 2;
                let b1 = b0 + 1;
                let blk_a = (b0 * 4) as u64;
                let blk_b = (b1 * 4) as u64;
                let mut ctr_a = _mm512_setr_epi64(
                    (base_lo | blk_a) as i64,
                    0,
                    (base_lo | (blk_a + 1)) as i64,
                    0,
                    (base_lo | (blk_a + 2)) as i64,
                    0,
                    (base_lo | (blk_a + 3)) as i64,
                    0,
                );
                let mut ctr_b = _mm512_setr_epi64(
                    (base_lo | blk_b) as i64,
                    0,
                    (base_lo | (blk_b + 1)) as i64,
                    0,
                    (base_lo | (blk_b + 2)) as i64,
                    0,
                    (base_lo | (blk_b + 3)) as i64,
                    0,
                );

                let mut a0_s0 = zero;
                let mut a0_s1 = zero;
                let mut a0_s2 = zero;
                let mut a1_s0 = zero;
                let mut a1_s1 = zero;
                let mut a1_s2 = zero;
                let mut b0_s0 = zero;
                let mut b0_s1 = zero;
                let mut b0_s2 = zero;
                let mut b1_s0 = zero;
                let mut b1_s1 = zero;
                let mut b1_s2 = zero;

                for &ej in ch_eq {
                    if ej.c0 != 0 || ej.c1 != 0 {
                        let e0_lo = _mm512_set1_epi64((ej.c0 & MASK52) as i64);
                        let e0_hi = _mm512_set1_epi64((ej.c0 >> 52) as i64);
                        let e1_lo = _mm512_set1_epi64((ej.c1 & MASK52) as i64);
                        let e1_hi = _mm512_set1_epi64((ej.c1 >> 52) as i64);

                        let (va, vb) = vaes512_ctr2_q64_x16(ctr_a, ctr_b, &vrk, rk, vq);
                        let va_lo = _mm512_and_si512(va, vmask52);
                        let va_hi = _mm512_srli_epi64(va, 52);

                        a0_s0 = _mm512_madd52lo_epu64(a0_s0, va_lo, e0_lo);
                        a0_s1 = _mm512_madd52hi_epu64(a0_s1, va_lo, e0_lo);
                        a0_s1 = _mm512_madd52lo_epu64(a0_s1, va_lo, e0_hi);
                        a0_s1 = _mm512_madd52lo_epu64(a0_s1, va_hi, e0_lo);
                        a0_s2 = _mm512_madd52hi_epu64(a0_s2, va_lo, e0_hi);
                        a0_s2 = _mm512_madd52hi_epu64(a0_s2, va_hi, e0_lo);
                        a0_s2 = _mm512_madd52lo_epu64(a0_s2, va_hi, e0_hi);

                        a1_s0 = _mm512_madd52lo_epu64(a1_s0, va_lo, e1_lo);
                        a1_s1 = _mm512_madd52hi_epu64(a1_s1, va_lo, e1_lo);
                        a1_s1 = _mm512_madd52lo_epu64(a1_s1, va_lo, e1_hi);
                        a1_s1 = _mm512_madd52lo_epu64(a1_s1, va_hi, e1_lo);
                        a1_s2 = _mm512_madd52hi_epu64(a1_s2, va_lo, e1_hi);
                        a1_s2 = _mm512_madd52hi_epu64(a1_s2, va_hi, e1_lo);
                        a1_s2 = _mm512_madd52lo_epu64(a1_s2, va_hi, e1_hi);

                        let vb_lo = _mm512_and_si512(vb, vmask52);
                        let vb_hi = _mm512_srli_epi64(vb, 52);

                        b0_s0 = _mm512_madd52lo_epu64(b0_s0, vb_lo, e0_lo);
                        b0_s1 = _mm512_madd52hi_epu64(b0_s1, vb_lo, e0_lo);
                        b0_s1 = _mm512_madd52lo_epu64(b0_s1, vb_lo, e0_hi);
                        b0_s1 = _mm512_madd52lo_epu64(b0_s1, vb_hi, e0_lo);
                        b0_s2 = _mm512_madd52hi_epu64(b0_s2, vb_lo, e0_hi);
                        b0_s2 = _mm512_madd52hi_epu64(b0_s2, vb_hi, e0_lo);
                        b0_s2 = _mm512_madd52lo_epu64(b0_s2, vb_hi, e0_hi);

                        b1_s0 = _mm512_madd52lo_epu64(b1_s0, vb_lo, e1_lo);
                        b1_s1 = _mm512_madd52hi_epu64(b1_s1, vb_lo, e1_lo);
                        b1_s1 = _mm512_madd52lo_epu64(b1_s1, vb_lo, e1_hi);
                        b1_s1 = _mm512_madd52lo_epu64(b1_s1, vb_hi, e1_lo);
                        b1_s2 = _mm512_madd52hi_epu64(b1_s2, vb_lo, e1_hi);
                        b1_s2 = _mm512_madd52hi_epu64(b1_s2, vb_hi, e1_lo);
                        b1_s2 = _mm512_madd52lo_epu64(b1_s2, vb_hi, e1_hi);
                    }
                    ctr_a = _mm512_add_epi64(ctr_a, vstep_j);
                    ctr_b = _mm512_add_epi64(ctr_b, vstep_j);
                }

                acc_c0[b0] = q64_add_x8(acc_c0[b0], fold_ifma_q64!(a0_s0, a0_s1, a0_s2));
                acc_c1[b0] = q64_add_x8(acc_c1[b0], fold_ifma_q64!(a1_s0, a1_s1, a1_s2));
                acc_c0[b1] = q64_add_x8(acc_c0[b1], fold_ifma_q64!(b0_s0, b0_s1, b0_s2));
                acc_c1[b1] = q64_add_x8(acc_c1[b1], fold_ifma_q64!(b1_s0, b1_s1, b1_s2));
            }
            ch_off += ch_len;
        }

        let mut c0_buf = [0u64; R128_D];
        let mut c1_buf = [0u64; R128_D];
        for blk in 0..(R128_D / 8) {
            let off = blk * 8;
            _mm512_storeu_si512(c0_buf.as_mut_ptr().add(off) as *mut __m512i, acc_c0[blk]);
            _mm512_storeu_si512(c1_buf.as_mut_ptr().add(off) as *mut __m512i, acc_c1[blk]);
        }
        for i in 0..R128_D {
            out[i] = Q64Ext {
                c0: c0_buf[i],
                c1: c1_buf[i],
            };
        }
    }
}

/// 2-row batched AVX-512IFMA + VAES-512 flat Ajtai verifier contraction: processes rows
/// `(row_k0, row_k1)` simultaneously with 2-way `j` unrolling so `vaes512_ctr4_q64_x32` keeps all
/// 4 VAES-512 pipes 100% saturated while sharing `eq_slice` splits across both rows (22 ZMMs peak).
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl,vaes")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q64_flat_stream_comb_ifma_2rows_vaes512(
    rk: &[[u8; 16]; 11],
    row_k0: usize,
    row_k1: usize,
    j_start: usize,
    eq_slice: &[Q64Ext],
    out0: &mut [Q64Ext; R128_D],
    out1: &mut [Q64Ext; R128_D],
) {
    const MASK52: u64 = (1u64 << 52) - 1;
    const MASK24: u64 = (1u64 << 24) - 1;
    const CHUNK: usize = 1024;
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vmask52 = _mm512_set1_epi64(MASK52 as i64);
        let vmask24 = _mm512_set1_epi64(MASK24 as i64);
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let v3481 = _mm512_set1_epi64((Q64_C * Q64_C) as i64);
        let vstep_j1 = _mm512_setr_epi64(64, 0, 64, 0, 64, 0, 64, 0);
        let vstep_j2 = _mm512_setr_epi64(128, 0, 128, 0, 128, 0, 128, 0);

        let mut acc0_c0 = [zero; R128_D / 8];
        let mut acc0_c1 = [zero; R128_D / 8];
        let mut acc1_c0 = [zero; R128_D / 8];
        let mut acc1_c1 = [zero; R128_D / 8];

        macro_rules! fold_ifma_q64_2r {
            ($s0:expr, $s1:expr, $s2:expr) => {{
                let s1_lo = _mm512_slli_epi64($s1, 52);
                let s1_hi = _mm512_srli_epi64($s1, 12);
                let lo0 = _mm512_add_epi64($s0, s1_lo);
                let c0 = _mm512_cmplt_epu64_mask(lo0, $s0);
                let hi0 = _mm512_mask_add_epi64(s1_hi, c0, s1_hi, one);

                let s2_lo = _mm512_and_si512($s2, vmask24);
                let s2_hi = _mm512_srli_epi64($s2, 24);
                let p59 = _mm512_mul_epu32(s2_lo, v59);
                let p59_lo = _mm512_slli_epi64(_mm512_and_si512(p59, vmask24), 40);
                let p59_hi = _mm512_srli_epi64(p59, 24);
                let term_hi = _mm512_mul_epu32(s2_hi, v3481);

                let lo1 = _mm512_add_epi64(lo0, p59_lo);
                let c1 = _mm512_cmplt_epu64_mask(lo1, lo0);
                let lo2 = _mm512_add_epi64(lo1, term_hi);
                let c2 = _mm512_cmplt_epu64_mask(lo2, lo1);

                let hi1 = _mm512_add_epi64(hi0, p59_hi);
                let hi2 = _mm512_mask_add_epi64(hi1, c1, hi1, one);
                let hi3 = _mm512_mask_add_epi64(hi2, c2, hi2, one);
                q64_reduce128_x8(lo2, hi3)
            }};
        }

        macro_rules! mac_pair_ej {
            ($va0:expr, $va1:expr, $ej:expr,
             $a0_s0:ident, $a0_s1:ident, $a0_s2:ident,
             $a1_s0:ident, $a1_s1:ident, $a1_s2:ident,
             $b0_s0:ident, $b0_s1:ident, $b0_s2:ident,
             $b1_s0:ident, $b1_s1:ident, $b1_s2:ident) => {{
                let e0_lo = _mm512_set1_epi64(($ej.c0 & MASK52) as i64);
                let e0_hi = _mm512_set1_epi64(($ej.c0 >> 52) as i64);
                let e1_lo = _mm512_set1_epi64(($ej.c1 & MASK52) as i64);
                let e1_hi = _mm512_set1_epi64(($ej.c1 >> 52) as i64);

                let v0_lo = _mm512_and_si512($va0, vmask52);
                let v0_hi = _mm512_srli_epi64($va0, 52);
                $a0_s0 = _mm512_madd52lo_epu64($a0_s0, v0_lo, e0_lo);
                $a0_s1 = _mm512_madd52hi_epu64($a0_s1, v0_lo, e0_lo);
                $a0_s1 = _mm512_madd52lo_epu64($a0_s1, v0_lo, e0_hi);
                $a0_s1 = _mm512_madd52lo_epu64($a0_s1, v0_hi, e0_lo);
                $a0_s2 = _mm512_madd52hi_epu64($a0_s2, v0_lo, e0_hi);
                $a0_s2 = _mm512_madd52hi_epu64($a0_s2, v0_hi, e0_lo);
                $a0_s2 = _mm512_madd52lo_epu64($a0_s2, v0_hi, e0_hi);

                $a1_s0 = _mm512_madd52lo_epu64($a1_s0, v0_lo, e1_lo);
                $a1_s1 = _mm512_madd52hi_epu64($a1_s1, v0_lo, e1_lo);
                $a1_s1 = _mm512_madd52lo_epu64($a1_s1, v0_lo, e1_hi);
                $a1_s1 = _mm512_madd52lo_epu64($a1_s1, v0_hi, e1_lo);
                $a1_s2 = _mm512_madd52hi_epu64($a1_s2, v0_lo, e1_hi);
                $a1_s2 = _mm512_madd52hi_epu64($a1_s2, v0_hi, e1_lo);
                $a1_s2 = _mm512_madd52lo_epu64($a1_s2, v0_hi, e1_hi);

                let v1_lo = _mm512_and_si512($va1, vmask52);
                let v1_hi = _mm512_srli_epi64($va1, 52);
                $b0_s0 = _mm512_madd52lo_epu64($b0_s0, v1_lo, e0_lo);
                $b0_s1 = _mm512_madd52hi_epu64($b0_s1, v1_lo, e0_lo);
                $b0_s1 = _mm512_madd52lo_epu64($b0_s1, v1_lo, e0_hi);
                $b0_s1 = _mm512_madd52lo_epu64($b0_s1, v1_hi, e0_lo);
                $b0_s2 = _mm512_madd52hi_epu64($b0_s2, v1_lo, e0_hi);
                $b0_s2 = _mm512_madd52hi_epu64($b0_s2, v1_hi, e0_lo);
                $b0_s2 = _mm512_madd52lo_epu64($b0_s2, v1_hi, e0_hi);

                $b1_s0 = _mm512_madd52lo_epu64($b1_s0, v1_lo, e1_lo);
                $b1_s1 = _mm512_madd52hi_epu64($b1_s1, v1_lo, e1_lo);
                $b1_s1 = _mm512_madd52lo_epu64($b1_s1, v1_lo, e1_hi);
                $b1_s1 = _mm512_madd52lo_epu64($b1_s1, v1_hi, e1_lo);
                $b1_s2 = _mm512_madd52hi_epu64($b1_s2, v1_lo, e1_hi);
                $b1_s2 = _mm512_madd52hi_epu64($b1_s2, v1_hi, e1_lo);
                $b1_s2 = _mm512_madd52lo_epu64($b1_s2, v1_hi, e1_hi);
            }};
        }

        let mut ch_off = 0usize;
        while ch_off < eq_slice.len() {
            let ch_len = CHUNK.min(eq_slice.len() - ch_off);
            let ch_eq = &eq_slice[ch_off..ch_off + ch_len];
            let base0 = ((row_k0 as u64) << 40) | (((j_start + ch_off) as u64) << 6);
            let base1 = ((row_k1 as u64) << 40) | (((j_start + ch_off) as u64) << 6);

            for blk in 0..(R128_D / 8) {
                let b_off = (blk * 4) as u64;
                let mut ctr0 = _mm512_setr_epi64(
                    (base0 | b_off) as i64,
                    0,
                    (base0 | (b_off + 1)) as i64,
                    0,
                    (base0 | (b_off + 2)) as i64,
                    0,
                    (base0 | (b_off + 3)) as i64,
                    0,
                );
                let mut ctr1 = _mm512_setr_epi64(
                    (base1 | b_off) as i64,
                    0,
                    (base1 | (b_off + 1)) as i64,
                    0,
                    (base1 | (b_off + 2)) as i64,
                    0,
                    (base1 | (b_off + 3)) as i64,
                    0,
                );

                let mut a0_s0 = zero;
                let mut a0_s1 = zero;
                let mut a0_s2 = zero;
                let mut a1_s0 = zero;
                let mut a1_s1 = zero;
                let mut a1_s2 = zero;
                let mut b0_s0 = zero;
                let mut b0_s1 = zero;
                let mut b0_s2 = zero;
                let mut b1_s0 = zero;
                let mut b1_s1 = zero;
                let mut b1_s2 = zero;

                let mut idx = 0usize;
                while idx + 1 < ch_len {
                    let ej0 = ch_eq[idx];
                    let ej1 = ch_eq[idx + 1];
                    let nz0 = ej0.c0 != 0 || ej0.c1 != 0;
                    let nz1 = ej1.c0 != 0 || ej1.c1 != 0;
                    if nz0 && nz1 {
                        let c0_1 = _mm512_add_epi64(ctr0, vstep_j1);
                        let c1_1 = _mm512_add_epi64(ctr1, vstep_j1);
                        let (v0_0, v0_1, v1_0, v1_1) =
                            vaes512_ctr4_q64_x32(ctr0, c0_1, ctr1, c1_1, &vrk, rk, vq);
                        mac_pair_ej!(
                            v0_0, v1_0, ej0, a0_s0, a0_s1, a0_s2, a1_s0, a1_s1, a1_s2, b0_s0,
                            b0_s1, b0_s2, b1_s0, b1_s1, b1_s2
                        );
                        mac_pair_ej!(
                            v0_1, v1_1, ej1, a0_s0, a0_s1, a0_s2, a1_s0, a1_s1, a1_s2, b0_s0,
                            b0_s1, b0_s2, b1_s0, b1_s1, b1_s2
                        );
                    } else if nz0 {
                        let (v0_0, v1_0) = vaes512_ctr2_q64_x16(ctr0, ctr1, &vrk, rk, vq);
                        mac_pair_ej!(
                            v0_0, v1_0, ej0, a0_s0, a0_s1, a0_s2, a1_s0, a1_s1, a1_s2, b0_s0,
                            b0_s1, b0_s2, b1_s0, b1_s1, b1_s2
                        );
                    } else if nz1 {
                        let c0_1 = _mm512_add_epi64(ctr0, vstep_j1);
                        let c1_1 = _mm512_add_epi64(ctr1, vstep_j1);
                        let (v0_1, v1_1) = vaes512_ctr2_q64_x16(c0_1, c1_1, &vrk, rk, vq);
                        mac_pair_ej!(
                            v0_1, v1_1, ej1, a0_s0, a0_s1, a0_s2, a1_s0, a1_s1, a1_s2, b0_s0,
                            b0_s1, b0_s2, b1_s0, b1_s1, b1_s2
                        );
                    }
                    ctr0 = _mm512_add_epi64(ctr0, vstep_j2);
                    ctr1 = _mm512_add_epi64(ctr1, vstep_j2);
                    idx += 2;
                }
                if idx < ch_len {
                    let ej = ch_eq[idx];
                    if ej.c0 != 0 || ej.c1 != 0 {
                        let (v0, v1) = vaes512_ctr2_q64_x16(ctr0, ctr1, &vrk, rk, vq);
                        mac_pair_ej!(
                            v0, v1, ej, a0_s0, a0_s1, a0_s2, a1_s0, a1_s1, a1_s2, b0_s0, b0_s1,
                            b0_s2, b1_s0, b1_s1, b1_s2
                        );
                    }
                }

                acc0_c0[blk] = q64_add_x8(acc0_c0[blk], fold_ifma_q64_2r!(a0_s0, a0_s1, a0_s2));
                acc0_c1[blk] = q64_add_x8(acc0_c1[blk], fold_ifma_q64_2r!(a1_s0, a1_s1, a1_s2));
                acc1_c0[blk] = q64_add_x8(acc1_c0[blk], fold_ifma_q64_2r!(b0_s0, b0_s1, b0_s2));
                acc1_c1[blk] = q64_add_x8(acc1_c1[blk], fold_ifma_q64_2r!(b1_s0, b1_s1, b1_s2));
            }
            ch_off += ch_len;
        }

        let mut c0_0 = [0u64; R128_D];
        let mut c1_0 = [0u64; R128_D];
        let mut c0_1 = [0u64; R128_D];
        let mut c1_1 = [0u64; R128_D];
        for blk in 0..(R128_D / 8) {
            let off = blk * 8;
            _mm512_storeu_si512(c0_0.as_mut_ptr().add(off) as *mut __m512i, acc0_c0[blk]);
            _mm512_storeu_si512(c1_0.as_mut_ptr().add(off) as *mut __m512i, acc0_c1[blk]);
            _mm512_storeu_si512(c0_1.as_mut_ptr().add(off) as *mut __m512i, acc1_c0[blk]);
            _mm512_storeu_si512(c1_1.as_mut_ptr().add(off) as *mut __m512i, acc1_c1[blk]);
        }
        for i in 0..R128_D {
            out0[i] = Q64Ext {
                c0: c0_0[i],
                c1: c1_0[i],
            };
            out1[i] = Q64Ext {
                c0: c0_1[i],
                c1: c1_1[i],
            };
        }
    }
}

/// Zero-spill AVX-512IFMA + VAES-512 masked flat Ajtai verifier contraction over periodic active groups.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl,vaes")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn q64_flat_stream_comb_ifma_masked_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    g_start: usize,
    n_groups: usize,
    active_in_stride: usize,
    stride: usize,
    eq_poly: &[Q64Ext],
    out: &mut [Q64Ext; R128_D],
) {
    const MASK52: u64 = (1u64 << 52) - 1;
    const MASK24: u64 = (1u64 << 24) - 1;
    const CHUNK: usize = 1024;
    if n_groups == 0 || active_in_stride == 0 {
        *out = [Q64Ext::ZERO; R128_D];
        return;
    }
    if active_in_stride > CHUNK {
        *out = [Q64Ext::ZERO; R128_D];
        let mut tmp = [Q64Ext::ZERO; R128_D];
        for g in g_start..(g_start + n_groups) {
            let j_lo = g * stride;
            unsafe {
                q64_flat_stream_comb_ifma_vaes512(
                    rk,
                    row_k,
                    j_lo,
                    &eq_poly[j_lo..j_lo + active_in_stride],
                    &mut tmp,
                );
            }
            for i in 0..R128_D {
                out[i] = out[i].add(tmp[i]);
            }
        }
        return;
    }
    let groups_per_chunk = (CHUNK / active_in_stride).max(1);
    let gap_step = ((stride - active_in_stride) as u64) << 6;
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vmask52 = _mm512_set1_epi64(MASK52 as i64);
        let vmask24 = _mm512_set1_epi64(MASK24 as i64);
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let v3481 = _mm512_set1_epi64((Q64_C * Q64_C) as i64);
        let vstep_j = _mm512_setr_epi64(64, 0, 64, 0, 64, 0, 64, 0);
        let gs = gap_step as i64;
        let vstep_gap = _mm512_setr_epi64(gs, 0, gs, 0, gs, 0, gs, 0);

        let mut acc_c0 = [zero; R128_D / 8];
        let mut acc_c1 = [zero; R128_D / 8];

        macro_rules! fold_ifma_q64_m {
            ($s0:expr, $s1:expr, $s2:expr) => {{
                let s1_lo = _mm512_slli_epi64($s1, 52);
                let s1_hi = _mm512_srli_epi64($s1, 12);
                let lo0 = _mm512_add_epi64($s0, s1_lo);
                let c0 = _mm512_cmplt_epu64_mask(lo0, $s0);
                let hi0 = _mm512_mask_add_epi64(s1_hi, c0, s1_hi, one);

                let s2_lo = _mm512_and_si512($s2, vmask24);
                let s2_hi = _mm512_srli_epi64($s2, 24);
                let p59 = _mm512_mul_epu32(s2_lo, v59);
                let p59_lo = _mm512_slli_epi64(_mm512_and_si512(p59, vmask24), 40);
                let p59_hi = _mm512_srli_epi64(p59, 24);
                let term_hi = _mm512_mul_epu32(s2_hi, v3481);

                let lo1 = _mm512_add_epi64(lo0, p59_lo);
                let c1 = _mm512_cmplt_epu64_mask(lo1, lo0);
                let lo2 = _mm512_add_epi64(lo1, term_hi);
                let c2 = _mm512_cmplt_epu64_mask(lo2, lo1);

                let hi1 = _mm512_add_epi64(hi0, p59_hi);
                let hi2 = _mm512_mask_add_epi64(hi1, c1, hi1, one);
                let hi3 = _mm512_mask_add_epi64(hi2, c2, hi2, one);
                q64_reduce128_x8(lo2, hi3)
            }};
        }

        let mut g_off = 0usize;
        while g_off < n_groups {
            let g_cnt = groups_per_chunk.min(n_groups - g_off);
            let g0 = g_start + g_off;
            let base_lo = ((row_k as u64) << 40) | (((g0 * stride) as u64) << 6);

            for blk_pair in 0..(R128_D / 16) {
                let b0 = blk_pair * 2;
                let b1 = b0 + 1;
                let blk_a = (b0 * 4) as u64;
                let blk_b = (b1 * 4) as u64;
                let mut ctr_a = _mm512_setr_epi64(
                    (base_lo | blk_a) as i64,
                    0,
                    (base_lo | (blk_a + 1)) as i64,
                    0,
                    (base_lo | (blk_a + 2)) as i64,
                    0,
                    (base_lo | (blk_a + 3)) as i64,
                    0,
                );
                let mut ctr_b = _mm512_setr_epi64(
                    (base_lo | blk_b) as i64,
                    0,
                    (base_lo | (blk_b + 1)) as i64,
                    0,
                    (base_lo | (blk_b + 2)) as i64,
                    0,
                    (base_lo | (blk_b + 3)) as i64,
                    0,
                );

                let mut a0_s0 = zero;
                let mut a0_s1 = zero;
                let mut a0_s2 = zero;
                let mut a1_s0 = zero;
                let mut a1_s1 = zero;
                let mut a1_s2 = zero;
                let mut b0_s0 = zero;
                let mut b0_s1 = zero;
                let mut b0_s2 = zero;
                let mut b1_s0 = zero;
                let mut b1_s1 = zero;
                let mut b1_s2 = zero;

                for dg in 0..g_cnt {
                    let j_lo = (g0 + dg) * stride;
                    let sl = &eq_poly[j_lo..j_lo + active_in_stride];
                    for &ej in sl {
                        if ej.c0 != 0 || ej.c1 != 0 {
                            let e0_lo = _mm512_set1_epi64((ej.c0 & MASK52) as i64);
                            let e0_hi = _mm512_set1_epi64((ej.c0 >> 52) as i64);
                            let e1_lo = _mm512_set1_epi64((ej.c1 & MASK52) as i64);
                            let e1_hi = _mm512_set1_epi64((ej.c1 >> 52) as i64);

                            let (va, vb) = vaes512_ctr2_q64_x16(ctr_a, ctr_b, &vrk, rk, vq);
                            let va_lo = _mm512_and_si512(va, vmask52);
                            let va_hi = _mm512_srli_epi64(va, 52);

                            a0_s0 = _mm512_madd52lo_epu64(a0_s0, va_lo, e0_lo);
                            a0_s1 = _mm512_madd52hi_epu64(a0_s1, va_lo, e0_lo);
                            a0_s1 = _mm512_madd52lo_epu64(a0_s1, va_lo, e0_hi);
                            a0_s1 = _mm512_madd52lo_epu64(a0_s1, va_hi, e0_lo);
                            a0_s2 = _mm512_madd52hi_epu64(a0_s2, va_lo, e0_hi);
                            a0_s2 = _mm512_madd52hi_epu64(a0_s2, va_hi, e0_lo);
                            a0_s2 = _mm512_madd52lo_epu64(a0_s2, va_hi, e0_hi);

                            a1_s0 = _mm512_madd52lo_epu64(a1_s0, va_lo, e1_lo);
                            a1_s1 = _mm512_madd52hi_epu64(a1_s1, va_lo, e1_lo);
                            a1_s1 = _mm512_madd52lo_epu64(a1_s1, va_lo, e1_hi);
                            a1_s1 = _mm512_madd52lo_epu64(a1_s1, va_hi, e1_lo);
                            a1_s2 = _mm512_madd52hi_epu64(a1_s2, va_lo, e1_hi);
                            a1_s2 = _mm512_madd52hi_epu64(a1_s2, va_hi, e1_lo);
                            a1_s2 = _mm512_madd52lo_epu64(a1_s2, va_hi, e1_hi);

                            let vb_lo = _mm512_and_si512(vb, vmask52);
                            let vb_hi = _mm512_srli_epi64(vb, 52);

                            b0_s0 = _mm512_madd52lo_epu64(b0_s0, vb_lo, e0_lo);
                            b0_s1 = _mm512_madd52hi_epu64(b0_s1, vb_lo, e0_lo);
                            b0_s1 = _mm512_madd52lo_epu64(b0_s1, vb_lo, e0_hi);
                            b0_s1 = _mm512_madd52lo_epu64(b0_s1, vb_hi, e0_lo);
                            b0_s2 = _mm512_madd52hi_epu64(b0_s2, vb_lo, e0_hi);
                            b0_s2 = _mm512_madd52hi_epu64(b0_s2, vb_hi, e0_lo);
                            b0_s2 = _mm512_madd52lo_epu64(b0_s2, vb_hi, e0_hi);

                            b1_s0 = _mm512_madd52lo_epu64(b1_s0, vb_lo, e1_lo);
                            b1_s1 = _mm512_madd52hi_epu64(b1_s1, vb_lo, e1_lo);
                            b1_s1 = _mm512_madd52lo_epu64(b1_s1, vb_lo, e1_hi);
                            b1_s1 = _mm512_madd52lo_epu64(b1_s1, vb_hi, e1_lo);
                            b1_s2 = _mm512_madd52hi_epu64(b1_s2, vb_lo, e1_hi);
                            b1_s2 = _mm512_madd52hi_epu64(b1_s2, vb_hi, e1_lo);
                            b1_s2 = _mm512_madd52lo_epu64(b1_s2, vb_hi, e1_hi);
                        }
                        ctr_a = _mm512_add_epi64(ctr_a, vstep_j);
                        ctr_b = _mm512_add_epi64(ctr_b, vstep_j);
                    }
                    ctr_a = _mm512_add_epi64(ctr_a, vstep_gap);
                    ctr_b = _mm512_add_epi64(ctr_b, vstep_gap);
                }

                acc_c0[b0] = q64_add_x8(acc_c0[b0], fold_ifma_q64_m!(a0_s0, a0_s1, a0_s2));
                acc_c1[b0] = q64_add_x8(acc_c1[b0], fold_ifma_q64_m!(a1_s0, a1_s1, a1_s2));
                acc_c0[b1] = q64_add_x8(acc_c0[b1], fold_ifma_q64_m!(b0_s0, b0_s1, b0_s2));
                acc_c1[b1] = q64_add_x8(acc_c1[b1], fold_ifma_q64_m!(b1_s0, b1_s1, b1_s2));
            }
            g_off += g_cnt;
        }

        let mut c0_buf = [0u64; R128_D];
        let mut c1_buf = [0u64; R128_D];
        for blk in 0..(R128_D / 8) {
            let off = blk * 8;
            _mm512_storeu_si512(c0_buf.as_mut_ptr().add(off) as *mut __m512i, acc_c0[blk]);
            _mm512_storeu_si512(c1_buf.as_mut_ptr().add(off) as *mut __m512i, acc_c1[blk]);
        }
        for i in 0..R128_D {
            out[i] = Q64Ext {
                c0: c0_buf[i],
                c1: c1_buf[i],
            };
        }
    }
}

/// 8-wide AVX-512 `dst[t] = s * src[t]` over `F_{q^2}` for 64-element blocks (UltraTail limb bridge).
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64ext_mul_scalar_64_avx512(
    s: Q64Ext,
    src_c0: &[u64; 64],
    src_c1: &[u64; 64],
    dst_c0: &mut [u64; 64],
    dst_c1: &mut [u64; 64],
) {
    use crate::field::q64::q_add;
    unsafe {
        let vs0 = _mm512_set1_epi64(s.c0 as i64);
        let vs1 = _mm512_set1_epi64(s.c1 as i64);
        let vs1_2 = _mm512_set1_epi64(q_add(s.c1, s.c1) as i64);
        for blk in 0..8usize {
            let off = blk * 8;
            let b0 = _mm512_loadu_si512(src_c0.as_ptr().add(off) as *const __m512i);
            let b1 = _mm512_loadu_si512(src_c1.as_ptr().add(off) as *const __m512i);
            let r0 = q64_add_x8(q64_mul_x8(vs0, b0), q64_mul_x8(vs1_2, b1));
            let r1 = q64_add_x8(q64_mul_x8(vs0, b1), q64_mul_x8(vs1, b0));
            _mm512_storeu_si512(dst_c0.as_mut_ptr().add(off) as *mut __m512i, r0);
            _mm512_storeu_si512(dst_c1.as_mut_ptr().add(off) as *mut __m512i, r1);
        }
    }
}

/// Fused 8-wide VAES-512 seed-streamed flat Ajtai verifier contraction over `R_q` (non-IFMA fallback).
#[target_feature(enable = "avx512f,avx512dq,avx512vl,vaes")]
pub unsafe fn q64_flat_stream_comb_vaes512(
    rk: &[[u8; 16]; 11],
    row_k: usize,
    j_start: usize,
    eq_slice: &[Q64Ext],
    out: &mut [Q64Ext; R128_D],
) {
    debug_assert!(eq_slice.len() <= 65536);
    unsafe {
        let vrk = load_vaes512_rks(rk);
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let v59 = _mm512_set1_epi64(Q64_C as i64);
        let v3481 = _mm512_set1_epi64((Q64_C * Q64_C) as i64);
        let vstep_j = _mm512_setr_epi64(64, 0, 64, 0, 64, 0, 64, 0);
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

        let base_lo = ((row_k as u64) << 40) | ((j_start as u64) << 6);
        for blk in 0..(R128_D / 8) {
            let b0 = (blk * 4) as u64;
            let mut ctr = _mm512_setr_epi64(
                (base_lo | b0) as i64,
                0,
                (base_lo | (b0 + 1)) as i64,
                0,
                (base_lo | (b0 + 2)) as i64,
                0,
                (base_lo | (b0 + 3)) as i64,
                0,
            );

            let mut ll0 = zero;
            let mut cll0 = zero;
            let mut md0 = zero;
            let mut cmd0 = zero;
            let mut hh0 = zero;
            let mut chh0 = zero;
            let mut ll1 = zero;
            let mut cll1 = zero;
            let mut md1 = zero;
            let mut cmd1 = zero;
            let mut hh1 = zero;
            let mut chh1 = zero;

            for &ej in eq_slice {
                if ej.c0 != 0 || ej.c1 != 0 {
                    let e0_lo = _mm512_set1_epi64((ej.c0 & 0xFFFF_FFFF) as i64);
                    let e0_hi = _mm512_set1_epi64((ej.c0 >> 32) as i64);
                    let e1_lo = _mm512_set1_epi64((ej.c1 & 0xFFFF_FFFF) as i64);
                    let e1_hi = _mm512_set1_epi64((ej.c1 >> 32) as i64);

                    let mut va = _mm512_xor_si512(ctr, vrk[0]);
                    for kr in &vrk[1..10] {
                        va = _mm512_aesenc_epi128(va, *kr);
                    }
                    va = _mm512_aesenclast_epi128(va, vrk[10]);
                    if _mm512_cmpge_epu64_mask(va, vq) != 0 {
                        va = vaes512_fix_bad_lanes(va, ctr, rk, vq);
                    }
                    let va_hi = _mm512_srli_epi64(va, 32);
                    lazy_mac_limb!(ll0, cll0, _mm512_mul_epu32(va, e0_lo));
                    lazy_mac_limb!(md0, cmd0, _mm512_mul_epu32(va, e0_hi));
                    lazy_mac_limb!(md0, cmd0, _mm512_mul_epu32(va_hi, e0_lo));
                    lazy_mac_limb!(hh0, chh0, _mm512_mul_epu32(va_hi, e0_hi));
                    lazy_mac_limb!(ll1, cll1, _mm512_mul_epu32(va, e1_lo));
                    lazy_mac_limb!(md1, cmd1, _mm512_mul_epu32(va, e1_hi));
                    lazy_mac_limb!(md1, cmd1, _mm512_mul_epu32(va_hi, e1_lo));
                    lazy_mac_limb!(hh1, chh1, _mm512_mul_epu32(va_hi, e1_hi));
                }
                ctr = _mm512_add_epi64(ctr, vstep_j);
            }

            let r0 = fold_lazy_q64!(ll0, cll0, md0, cmd0, hh0, chh0);
            let r1 = fold_lazy_q64!(ll1, cll1, md1, cmd1, hh1, chh1);

            let dst_off = blk * 8;
            _mm512_storeu_si512(c0_buf.as_mut_ptr().add(dst_off) as *mut __m512i, r0);
            _mm512_storeu_si512(c1_buf.as_mut_ptr().add(dst_off) as *mut __m512i, r1);
        }
        for i in 0..R128_D {
            out[i] = Q64Ext {
                c0: c0_buf[i],
                c1: c1_buf[i],
            };
        }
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

/// 8-wide AVX-512 in-place MSB fold: `lo[i] <- lo[i] + r * (hi[i] - lo[i])`!
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64ext_msb_fold_in_place_avx512(lo: &mut [Q64Ext], hi: &[Q64Ext], r: Q64Ext) {
    debug_assert_eq!(lo.len(), hi.len());
    unsafe {
        let r0 = _mm512_set1_epi64(r.c0 as i64);
        let r1 = _mm512_set1_epi64(r.c1 as i64);
        let lp = lo.as_mut_ptr();
        let hp = hi.as_ptr();
        let n8 = lo.len() & !7;
        let mut i = 0usize;
        while i < n8 {
            let (a0, a1) = load8_q64ext_soa(lp.add(i));
            let (b0, b1) = load8_q64ext_soa(hp.add(i));
            let (p0, p1) = q64ext_mul_x8(r0, r1, q64_sub_x8(b0, a0), q64_sub_x8(b1, a1));
            store8_q64ext_soa(lp.add(i), q64_add_x8(a0, p0), q64_add_x8(a1, p1));
            i += 8;
        }
        while i < lo.len() {
            let a = lo[i];
            lo[i] = a.add(r.mul(hi[i].sub(a)));
            i += 1;
        }
    }
}

/// 8-wide AVX-512 Round-0 MSB fold from `i64` (`|v| < 2^60`): `dst[i] = lo[i] + r * (hi[i] - lo[i])`!
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64ext_msb_fold_i64_avx512(lo: &[i64], hi: &[i64], dst: &mut [Q64Ext], r: Q64Ext) {
    debug_assert_eq!(lo.len(), hi.len());
    debug_assert_eq!(lo.len(), dst.len());
    unsafe {
        let r0 = _mm512_set1_epi64(r.c0 as i64);
        let r1 = _mm512_set1_epi64(r.c1 as i64);
        let lp = lo.as_ptr();
        let hp = hi.as_ptr();
        let dp = dst.as_mut_ptr();
        let n8 = lo.len() & !7;
        let mut i = 0usize;
        while i < n8 {
            let va_i = _mm512_loadu_si512(lp.add(i) as *const __m512i);
            let vb_i = _mm512_loadu_si512(hp.add(i) as *const __m512i);
            let vd_q = q64_from_i64_x8(_mm512_sub_epi64(vb_i, va_i));
            let va_q = q64_from_i64_x8(va_i);
            let p0 = q64_mul_x8(r0, vd_q);
            let p1 = q64_mul_x8(r1, vd_q);
            store8_q64ext_soa(dp.add(i), q64_add_x8(va_q, p0), p1);
            i += 8;
        }
        while i < lo.len() {
            let a = lo[i];
            let d = hi[i] - a;
            let rd = r.scale_i64(d);
            dst[i] = Q64Ext {
                c0: crate::field::q64::q_add(crate::field::q64::q_from_i64(a), rd.c0),
                c1: rd.c1,
            };
            i += 1;
        }
    }
}

/// 8-wide Crandall `Q64` multiply by a signed 32-bit integer `x` (`|x| <= 2^32 - 59`, passed as
/// `(abs_x, neg_mask)` from `_mm512_abs_epi64` / `_mm512_cmplt_epi64_mask`): 13 insns vs 28!
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn q64_mul_signed_i32_x8(a: __m512i, abs_x: __m512i, neg_mask: __mmask8) -> __m512i {
    unsafe {
        let zero = _mm512_setzero_si512();
        let vq = _mm512_set1_epi64(Q64_P as i64);
        let p = q64_mul_small_x8(a, abs_x);
        let nz = _mm512_cmpgt_epu64_mask(p, zero);
        _mm512_mask_sub_epi64(p, neg_mask & nz, vq, p)
    }
}

/// 8-wide AVX-512 Round-0 MSB fold from compact `i16`: `dst[i] = lo[i] + r * (hi[i] - lo[i])`!
/// Uses 13-insn `q64_mul_signed_i32_x8` since `|hi - lo| <= 65535 < 2^32 - 59`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn q64ext_msb_fold_i16_avx512(lo: &[i16], hi: &[i16], dst: &mut [Q64Ext], r: Q64Ext) {
    debug_assert_eq!(lo.len(), hi.len());
    debug_assert_eq!(lo.len(), dst.len());
    unsafe {
        let zero = _mm512_setzero_si512();
        let r0 = _mm512_set1_epi64(r.c0 as i64);
        let r1 = _mm512_set1_epi64(r.c1 as i64);
        let lp = lo.as_ptr();
        let hp = hi.as_ptr();
        let dp = dst.as_mut_ptr();
        let n8 = lo.len() & !7;
        let mut i = 0usize;
        while i < n8 {
            let va_i = _mm512_cvtepi16_epi64(_mm_loadu_si128(lp.add(i) as *const __m128i));
            let vb_i = _mm512_cvtepi16_epi64(_mm_loadu_si128(hp.add(i) as *const __m128i));
            let vd_i = _mm512_sub_epi64(vb_i, va_i);
            let neg_d = _mm512_cmplt_epi64_mask(vd_i, zero);
            let abs_d = _mm512_abs_epi64(vd_i);
            let va_q = q64_from_i64_x8(va_i);
            let p0 = q64_mul_signed_i32_x8(r0, abs_d, neg_d);
            let p1 = q64_mul_signed_i32_x8(r1, abs_d, neg_d);
            store8_q64ext_soa(dp.add(i), q64_add_x8(va_q, p0), p1);
            i += 8;
        }
        while i < lo.len() {
            let a = lo[i] as i64;
            let d = (hi[i] as i64) - a;
            let rd = r.scale_i64(d);
            dst[i] = Q64Ext {
                c0: crate::field::q64::q_add(crate::field::q64::q_from_i64(a), rd.c0),
                c1: rd.c1,
            };
            i += 1;
        }
    }
}

/// 8-wide AVX-512 Peregrine PIOP Round-0 signature-pair inner loop over 512 coefficients directly
/// from compact `i16` witnesses `[S1 | S2 | K]`:
/// - 1-uop `vpmuldq` for `s1^2 + s2^2` (`|s| <= 163_840`),
/// - shift-add `(k << 13) + (k << 12) + k` for `12289 * k`,
/// - 13-insn `q64_mul_signed_i32_x8` for all 12 field products (`|lin| <= 2.02e9 < 2^31`)!
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn peregrine_round0_sig_eval_i16_avx512(
    s1_0: &[i16],
    s1_1: &[i16],
    s2_0: &[i16],
    s2_1: &[i16],
    k_0: &[i16],
    k_1: &[i16],
    ht_0: &[Q64Ext],
    ht_1: &[Q64Ext],
    eq_rcoef: &[Q64Ext],
) -> (i128, i128, i128, Q64Ext, Q64Ext, Q64Ext) {
    debug_assert_eq!(s1_0.len(), 512);
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut vn0 = zero;
        let mut vn2 = zero;
        let mut vn3 = zero;
        let mut r0_c0 = zero;
        let mut r0_c1 = zero;
        let mut r2_c0 = zero;
        let mut r2_c1 = zero;
        let mut r3_c0 = zero;
        let mut r3_c1 = zero;

        macro_rules! mul_12289_i64 {
            ($k:expr) => {{
                let t13 = _mm512_slli_epi64($k, 13);
                let t12 = _mm512_slli_epi64($k, 12);
                _mm512_add_epi64(_mm512_add_epi64(t13, t12), $k)
            }};
        }

        let mut j = 0usize;
        while j < 512 {
            let u0 = _mm512_cvtepi16_epi64(_mm_loadu_si128(s1_0.as_ptr().add(j) as *const __m128i));
            let u1 = _mm512_cvtepi16_epi64(_mm_loadu_si128(s1_1.as_ptr().add(j) as *const __m128i));
            let du = _mm512_sub_epi64(u1, u0);
            let u2 = _mm512_add_epi64(u1, du);
            let u3 = _mm512_add_epi64(u2, du);

            let v0 = _mm512_cvtepi16_epi64(_mm_loadu_si128(s2_0.as_ptr().add(j) as *const __m128i));
            let v1 = _mm512_cvtepi16_epi64(_mm_loadu_si128(s2_1.as_ptr().add(j) as *const __m128i));
            let dv = _mm512_sub_epi64(v1, v0);
            let v2 = _mm512_add_epi64(v1, dv);
            let v3 = _mm512_add_epi64(v2, dv);

            vn0 = _mm512_add_epi64(
                vn0,
                _mm512_add_epi64(_mm512_mul_epi32(u0, u0), _mm512_mul_epi32(v0, v0)),
            );
            vn2 = _mm512_add_epi64(
                vn2,
                _mm512_add_epi64(_mm512_mul_epi32(u2, u2), _mm512_mul_epi32(v2, v2)),
            );
            vn3 = _mm512_add_epi64(
                vn3,
                _mm512_add_epi64(_mm512_mul_epi32(u3, u3), _mm512_mul_epi32(v3, v3)),
            );

            let kv0 = _mm512_cvtepi16_epi64(_mm_loadu_si128(k_0.as_ptr().add(j) as *const __m128i));
            let kv1 = _mm512_cvtepi16_epi64(_mm_loadu_si128(k_1.as_ptr().add(j) as *const __m128i));
            let dkv = _mm512_sub_epi64(kv1, kv0);
            let kv2 = _mm512_add_epi64(kv1, dkv);
            let kv3 = _mm512_add_epi64(kv2, dkv);

            let lin0_i = _mm512_sub_epi64(u0, mul_12289_i64!(kv0));
            let lin2_i = _mm512_sub_epi64(u2, mul_12289_i64!(kv2));
            let lin3_i = _mm512_sub_epi64(u3, mul_12289_i64!(kv3));
            let neg_l0 = _mm512_cmplt_epi64_mask(lin0_i, zero);
            let abs_l0 = _mm512_abs_epi64(lin0_i);
            let neg_l2 = _mm512_cmplt_epi64_mask(lin2_i, zero);
            let abs_l2 = _mm512_abs_epi64(lin2_i);
            let neg_l3 = _mm512_cmplt_epi64_mask(lin3_i, zero);
            let abs_l3 = _mm512_abs_epi64(lin3_i);

            let neg_v0 = _mm512_cmplt_epi64_mask(v0, zero);
            let abs_v0 = _mm512_abs_epi64(v0);
            let neg_v2 = _mm512_cmplt_epi64_mask(v2, zero);
            let abs_v2 = _mm512_abs_epi64(v2);
            let neg_v3 = _mm512_cmplt_epi64_mask(v3, zero);
            let abs_v3 = _mm512_abs_epi64(v3);

            let (ec0, ec1) = load8_q64ext_soa(eq_rcoef.as_ptr().add(j));
            let (h0_0, h0_1) = load8_q64ext_soa(ht_0.as_ptr().add(j));
            let (h1_0, h1_1) = load8_q64ext_soa(ht_1.as_ptr().add(j));
            let dh0 = q64_sub_x8(h1_0, h0_0);
            let dh1 = q64_sub_x8(h1_1, h0_1);
            let h2_0 = q64_add_x8(h1_0, dh0);
            let h2_1 = q64_add_x8(h1_1, dh1);
            let h3_0 = q64_add_x8(h2_0, dh0);
            let h3_1 = q64_add_x8(h2_1, dh1);

            r0_c0 = q64_add_x8(
                r0_c0,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec0, abs_l0, neg_l0),
                    q64_mul_signed_i32_x8(h0_0, abs_v0, neg_v0),
                ),
            );
            r0_c1 = q64_add_x8(
                r0_c1,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec1, abs_l0, neg_l0),
                    q64_mul_signed_i32_x8(h0_1, abs_v0, neg_v0),
                ),
            );
            r2_c0 = q64_add_x8(
                r2_c0,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec0, abs_l2, neg_l2),
                    q64_mul_signed_i32_x8(h2_0, abs_v2, neg_v2),
                ),
            );
            r2_c1 = q64_add_x8(
                r2_c1,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec1, abs_l2, neg_l2),
                    q64_mul_signed_i32_x8(h2_1, abs_v2, neg_v2),
                ),
            );
            r3_c0 = q64_add_x8(
                r3_c0,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec0, abs_l3, neg_l3),
                    q64_mul_signed_i32_x8(h3_0, abs_v3, neg_v3),
                ),
            );
            r3_c1 = q64_add_x8(
                r3_c1,
                q64_add_x8(
                    q64_mul_signed_i32_x8(ec1, abs_l3, neg_l3),
                    q64_mul_signed_i32_x8(h3_1, abs_v3, neg_v3),
                ),
            );
            j += 8;
        }

        let mut b_n0 = [0i64; 8];
        let mut b_n2 = [0i64; 8];
        let mut b_n3 = [0i64; 8];
        _mm512_storeu_si512(b_n0.as_mut_ptr() as *mut __m512i, vn0);
        _mm512_storeu_si512(b_n2.as_mut_ptr() as *mut __m512i, vn2);
        _mm512_storeu_si512(b_n3.as_mut_ptr() as *mut __m512i, vn3);
        let n0: i128 = b_n0.iter().map(|&x| x as i128).sum();
        let n2: i128 = b_n2.iter().map(|&x| x as i128).sum();
        let n3: i128 = b_n3.iter().map(|&x| x as i128).sum();
        let r0 = Q64Ext {
            c0: hsum_q64_x8(r0_c0),
            c1: hsum_q64_x8(r0_c1),
        };
        let r2 = Q64Ext {
            c0: hsum_q64_x8(r2_c0),
            c1: hsum_q64_x8(r2_c1),
        };
        let r3 = Q64Ext {
            c0: hsum_q64_x8(r3_c0),
            c1: hsum_q64_x8(r3_c1),
        };
        (n0, n2, n3, r0, r2, r3)
    }
}

/// 8-wide AVX-512 Peregrine PIOP Round-0 signature-pair inner loop over 512 coefficients (`i64` witnesses):
/// returns `(n0, n2, n3, r0, r2, r3)` where `n_t = sum_j (s1_t^2 + s2_t^2)` and
/// `r_t = sum_j (eq_rcoef[j]*(s1_t - q*k_t) + ht_t[j]*s2_t)`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn peregrine_round0_sig_eval_avx512(
    s1_0: &[i64],
    s1_1: &[i64],
    s2_0: &[i64],
    s2_1: &[i64],
    k_0: &[i64],
    k_1: &[i64],
    ht_0: &[Q64Ext],
    ht_1: &[Q64Ext],
    eq_rcoef: &[Q64Ext],
    falcon_q: i64,
) -> (i128, i128, i128, Q64Ext, Q64Ext, Q64Ext) {
    debug_assert_eq!(s1_0.len(), 512);
    unsafe {
        let vfq = _mm512_set1_epi64(falcon_q);
        let mut vn0 = _mm512_setzero_si512();
        let mut vn2 = _mm512_setzero_si512();
        let mut vn3 = _mm512_setzero_si512();
        let mut r0_c0 = _mm512_setzero_si512();
        let mut r0_c1 = _mm512_setzero_si512();
        let mut r2_c0 = _mm512_setzero_si512();
        let mut r2_c1 = _mm512_setzero_si512();
        let mut r3_c0 = _mm512_setzero_si512();
        let mut r3_c1 = _mm512_setzero_si512();

        let mut j = 0usize;
        while j < 512 {
            let u0 = _mm512_loadu_si512(s1_0.as_ptr().add(j) as *const __m512i);
            let u1 = _mm512_loadu_si512(s1_1.as_ptr().add(j) as *const __m512i);
            let du = _mm512_sub_epi64(u1, u0);
            let u2 = _mm512_add_epi64(u1, du);
            let u3 = _mm512_add_epi64(u2, du);

            let v0 = _mm512_loadu_si512(s2_0.as_ptr().add(j) as *const __m512i);
            let v1 = _mm512_loadu_si512(s2_1.as_ptr().add(j) as *const __m512i);
            let dv = _mm512_sub_epi64(v1, v0);
            let v2 = _mm512_add_epi64(v1, dv);
            let v3 = _mm512_add_epi64(v2, dv);

            vn0 = _mm512_add_epi64(
                vn0,
                _mm512_add_epi64(_mm512_mullo_epi64(u0, u0), _mm512_mullo_epi64(v0, v0)),
            );
            vn2 = _mm512_add_epi64(
                vn2,
                _mm512_add_epi64(_mm512_mullo_epi64(u2, u2), _mm512_mullo_epi64(v2, v2)),
            );
            vn3 = _mm512_add_epi64(
                vn3,
                _mm512_add_epi64(_mm512_mullo_epi64(u3, u3), _mm512_mullo_epi64(v3, v3)),
            );

            let kv0 = _mm512_loadu_si512(k_0.as_ptr().add(j) as *const __m512i);
            let kv1 = _mm512_loadu_si512(k_1.as_ptr().add(j) as *const __m512i);
            let dkv = _mm512_sub_epi64(kv1, kv0);
            let kv2 = _mm512_add_epi64(kv1, dkv);
            let kv3 = _mm512_add_epi64(kv2, dkv);

            let lin0 = q64_from_i64_x8(_mm512_sub_epi64(u0, _mm512_mullo_epi64(vfq, kv0)));
            let lin2 = q64_from_i64_x8(_mm512_sub_epi64(u2, _mm512_mullo_epi64(vfq, kv2)));
            let lin3 = q64_from_i64_x8(_mm512_sub_epi64(u3, _mm512_mullo_epi64(vfq, kv3)));
            let (ec0, ec1) = load8_q64ext_soa(eq_rcoef.as_ptr().add(j));

            let v0q = q64_from_i64_x8(v0);
            let v2q = q64_from_i64_x8(v2);
            let v3q = q64_from_i64_x8(v3);
            let (h0_0, h0_1) = load8_q64ext_soa(ht_0.as_ptr().add(j));
            let (h1_0, h1_1) = load8_q64ext_soa(ht_1.as_ptr().add(j));
            let dh0 = q64_sub_x8(h1_0, h0_0);
            let dh1 = q64_sub_x8(h1_1, h0_1);
            let h2_0 = q64_add_x8(h1_0, dh0);
            let h2_1 = q64_add_x8(h1_1, dh1);
            let h3_0 = q64_add_x8(h2_0, dh0);
            let h3_1 = q64_add_x8(h2_1, dh1);

            r0_c0 = q64_add_x8(
                r0_c0,
                q64_add_x8(q64_mul_x8(ec0, lin0), q64_mul_x8(h0_0, v0q)),
            );
            r0_c1 = q64_add_x8(
                r0_c1,
                q64_add_x8(q64_mul_x8(ec1, lin0), q64_mul_x8(h0_1, v0q)),
            );
            r2_c0 = q64_add_x8(
                r2_c0,
                q64_add_x8(q64_mul_x8(ec0, lin2), q64_mul_x8(h2_0, v2q)),
            );
            r2_c1 = q64_add_x8(
                r2_c1,
                q64_add_x8(q64_mul_x8(ec1, lin2), q64_mul_x8(h2_1, v2q)),
            );
            r3_c0 = q64_add_x8(
                r3_c0,
                q64_add_x8(q64_mul_x8(ec0, lin3), q64_mul_x8(h3_0, v3q)),
            );
            r3_c1 = q64_add_x8(
                r3_c1,
                q64_add_x8(q64_mul_x8(ec1, lin3), q64_mul_x8(h3_1, v3q)),
            );
            j += 8;
        }

        let mut b_n0 = [0i64; 8];
        let mut b_n2 = [0i64; 8];
        let mut b_n3 = [0i64; 8];
        _mm512_storeu_si512(b_n0.as_mut_ptr() as *mut __m512i, vn0);
        _mm512_storeu_si512(b_n2.as_mut_ptr() as *mut __m512i, vn2);
        _mm512_storeu_si512(b_n3.as_mut_ptr() as *mut __m512i, vn3);
        let n0: i128 = b_n0.iter().map(|&x| x as i128).sum();
        let n2: i128 = b_n2.iter().map(|&x| x as i128).sum();
        let n3: i128 = b_n3.iter().map(|&x| x as i128).sum();
        let r0 = Q64Ext {
            c0: hsum_q64_x8(r0_c0),
            c1: hsum_q64_x8(r0_c1),
        };
        let r2 = Q64Ext {
            c0: hsum_q64_x8(r2_c0),
            c1: hsum_q64_x8(r2_c1),
        };
        let r3 = Q64Ext {
            c0: hsum_q64_x8(r3_c0),
            c1: hsum_q64_x8(r3_c1),
        };
        (n0, n2, n3, r0, r2, r3)
    }
}

/// 8-wide AVX-512 Peregrine PIOP Round-k (`k >= 1`) signature-pair inner loop over 512 `Q64Ext`s:
/// returns `(n0, n2, n3, r0, r2, r3)` bit-identical to the scalar loop.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn peregrine_roundk_sig_eval_avx512(
    s1_0: &[Q64Ext],
    s1_1: &[Q64Ext],
    s2_0: &[Q64Ext],
    s2_1: &[Q64Ext],
    k_0: &[Q64Ext],
    k_1: &[Q64Ext],
    ht_0: &[Q64Ext],
    ht_1: &[Q64Ext],
    eq_rcoef: &[Q64Ext],
    falcon_q: u64,
) -> (Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext) {
    debug_assert_eq!(s1_0.len(), 512);
    unsafe {
        let vfq = _mm512_set1_epi64(falcon_q as i64);
        let mut n0_0 = _mm512_setzero_si512();
        let mut n0_1 = _mm512_setzero_si512();
        let mut n2_0 = _mm512_setzero_si512();
        let mut n2_1 = _mm512_setzero_si512();
        let mut n3_0 = _mm512_setzero_si512();
        let mut n3_1 = _mm512_setzero_si512();
        let mut r0_0 = _mm512_setzero_si512();
        let mut r0_1 = _mm512_setzero_si512();
        let mut r2_0 = _mm512_setzero_si512();
        let mut r2_1 = _mm512_setzero_si512();
        let mut r3_0 = _mm512_setzero_si512();
        let mut r3_1 = _mm512_setzero_si512();

        // Fast squaring in F_q[u]/(u^2 - 2): (a0 + a1*u)^2 = (a0^2 + 2*a1^2) + (2*a0*a1)*u (3 muls -> 2? Still 3 muls: a0^2, a1^2, a0*a1, 1 fewer add!)
        macro_rules! sq_add {
            ($acc0:expr, $acc1:expr, $x0:expr, $x1:expr) => {{
                let x0sq = q64_mul_x8($x0, $x0);
                let x1sq = q64_mul_x8($x1, $x1);
                let x01 = q64_mul_x8($x0, $x1);
                $acc0 = q64_add_x8($acc0, q64_add_x8(x0sq, q64_add_x8(x1sq, x1sq)));
                $acc1 = q64_add_x8($acc1, q64_add_x8(x01, x01));
            }};
        }

        let mut j = 0usize;
        while j < 512 {
            let (u0_0, u0_1) = load8_q64ext_soa(s1_0.as_ptr().add(j));
            let (u1_0, u1_1) = load8_q64ext_soa(s1_1.as_ptr().add(j));
            let du0 = q64_sub_x8(u1_0, u0_0);
            let du1 = q64_sub_x8(u1_1, u0_1);
            let u2_0 = q64_add_x8(u1_0, du0);
            let u2_1 = q64_add_x8(u1_1, du1);
            let u3_0 = q64_add_x8(u2_0, du0);
            let u3_1 = q64_add_x8(u2_1, du1);

            let (v0_0, v0_1) = load8_q64ext_soa(s2_0.as_ptr().add(j));
            let (v1_0, v1_1) = load8_q64ext_soa(s2_1.as_ptr().add(j));
            let dv0 = q64_sub_x8(v1_0, v0_0);
            let dv1 = q64_sub_x8(v1_1, v0_1);
            let v2_0 = q64_add_x8(v1_0, dv0);
            let v2_1 = q64_add_x8(v1_1, dv1);
            let v3_0 = q64_add_x8(v2_0, dv0);
            let v3_1 = q64_add_x8(v2_1, dv1);

            sq_add!(n0_0, n0_1, u0_0, u0_1);
            sq_add!(n0_0, n0_1, v0_0, v0_1);
            sq_add!(n2_0, n2_1, u2_0, u2_1);
            sq_add!(n2_0, n2_1, v2_0, v2_1);
            sq_add!(n3_0, n3_1, u3_0, u3_1);
            sq_add!(n3_0, n3_1, v3_0, v3_1);

            let (k0_0, k0_1) = load8_q64ext_soa(k_0.as_ptr().add(j));
            let (k1_0, k1_1) = load8_q64ext_soa(k_1.as_ptr().add(j));
            let dk0 = q64_sub_x8(k1_0, k0_0);
            let dk1 = q64_sub_x8(k1_1, k0_1);
            let k2_0 = q64_add_x8(k1_0, dk0);
            let k2_1 = q64_add_x8(k1_1, dk1);
            let k3_0 = q64_add_x8(k2_0, dk0);
            let k3_1 = q64_add_x8(k2_1, dk1);

            let (ec0, ec1) = load8_q64ext_soa(eq_rcoef.as_ptr().add(j));
            let lin0_0 = q64_sub_x8(u0_0, q64_mul_small_x8(k0_0, vfq));
            let lin0_1 = q64_sub_x8(u0_1, q64_mul_small_x8(k0_1, vfq));
            let lin2_0 = q64_sub_x8(u2_0, q64_mul_small_x8(k2_0, vfq));
            let lin2_1 = q64_sub_x8(u2_1, q64_mul_small_x8(k2_1, vfq));
            let lin3_0 = q64_sub_x8(u3_0, q64_mul_small_x8(k3_0, vfq));
            let lin3_1 = q64_sub_x8(u3_1, q64_mul_small_x8(k3_1, vfq));

            let (p0, p1) = q64ext_mul_x8(ec0, ec1, lin0_0, lin0_1);
            r0_0 = q64_add_x8(r0_0, p0);
            r0_1 = q64_add_x8(r0_1, p1);
            let (p0, p1) = q64ext_mul_x8(ec0, ec1, lin2_0, lin2_1);
            r2_0 = q64_add_x8(r2_0, p0);
            r2_1 = q64_add_x8(r2_1, p1);
            let (p0, p1) = q64ext_mul_x8(ec0, ec1, lin3_0, lin3_1);
            r3_0 = q64_add_x8(r3_0, p0);
            r3_1 = q64_add_x8(r3_1, p1);

            let (h0_0, h0_1) = load8_q64ext_soa(ht_0.as_ptr().add(j));
            let (h1_0, h1_1) = load8_q64ext_soa(ht_1.as_ptr().add(j));
            let dh0 = q64_sub_x8(h1_0, h0_0);
            let dh1 = q64_sub_x8(h1_1, h0_1);
            let h2_0 = q64_add_x8(h1_0, dh0);
            let h2_1 = q64_add_x8(h1_1, dh1);
            let h3_0 = q64_add_x8(h2_0, dh0);
            let h3_1 = q64_add_x8(h2_1, dh1);

            let (p0, p1) = q64ext_mul_x8(h0_0, h0_1, v0_0, v0_1);
            r0_0 = q64_add_x8(r0_0, p0);
            r0_1 = q64_add_x8(r0_1, p1);
            let (p0, p1) = q64ext_mul_x8(h2_0, h2_1, v2_0, v2_1);
            r2_0 = q64_add_x8(r2_0, p0);
            r2_1 = q64_add_x8(r2_1, p1);
            let (p0, p1) = q64ext_mul_x8(h3_0, h3_1, v3_0, v3_1);
            r3_0 = q64_add_x8(r3_0, p0);
            r3_1 = q64_add_x8(r3_1, p1);

            j += 8;
        }

        (
            Q64Ext {
                c0: hsum_q64_x8(n0_0),
                c1: hsum_q64_x8(n0_1),
            },
            Q64Ext {
                c0: hsum_q64_x8(n2_0),
                c1: hsum_q64_x8(n2_1),
            },
            Q64Ext {
                c0: hsum_q64_x8(n3_0),
                c1: hsum_q64_x8(n3_1),
            },
            Q64Ext {
                c0: hsum_q64_x8(r0_0),
                c1: hsum_q64_x8(r0_1),
            },
            Q64Ext {
                c0: hsum_q64_x8(r2_0),
                c1: hsum_q64_x8(r2_1),
            },
            Q64Ext {
                c0: hsum_q64_x8(r3_0),
                c1: hsum_q64_x8(r3_1),
            },
        )
    }
}

/// 8-wide AVX-512 Stage-3 Round-2+ inner 512-coefficient pair kernel for `Peregrine-FNDSA`:
/// computes `(n0, n2, n3, bud0, bud1, rg0, rg2, rg3, rl0, rl1, rb0, rb2, rb3)` in ONE
/// unit-stride 64-iteration AVX-512 pass using 2-mul `q64ext_sq_x8` and 3-mul `q64ext_mul_x8`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn fndsa_s3_round2p_pair_avx512(
    s1_0: &[Q64Ext; 512],
    s1_1: &[Q64Ext; 512],
    k_0: &[Q64Ext; 512],
    k_1: &[Q64Ext; 512],
    sg_0: &[Q64Ext; 512],
    sg_1: &[Q64Ext; 512],
    a0_0: &[Q64Ext; 512],
    a0_1: &[Q64Ext; 512],
    a1_0: &[Q64Ext; 512],
    a1_1: &[Q64Ext; 512],
    a2_0: &[Q64Ext; 512],
    a2_1: &[Q64Ext; 512],
    wr_0: &[Q64Ext; 512],
    wr_1: &[Q64Ext; 512],
    ec2_d0: &[Q64Ext; 512],
    ec2_d1: &[Q64Ext; 512],
    ec2_d2: &[Q64Ext; 512],
    ec2_d3: &[Q64Ext; 512],
    eq_rcoef: &[Q64Ext; 512],
) -> super::dispatch::FndsaS3Round2PairOut {
    unsafe {
        let zero = _mm512_setzero_si512();
        let v8 = _mm512_set1_epi64(8);
        let v128 = _mm512_set1_epi64(128);
        let v1092 = _mm512_set1_epi64(1_092);
        let vfq = _mm512_set1_epi64(12_289);

        let mut n0_0 = zero;
        let mut n0_1 = zero;
        let mut n2_0 = zero;
        let mut n2_1 = zero;
        let mut n3_0 = zero;
        let mut n3_1 = zero;
        let mut b0_0 = zero;
        let mut b0_1 = zero;
        let mut b1_0 = zero;
        let mut b1_1 = zero;
        let mut rg0_0 = zero;
        let mut rg0_1 = zero;
        let mut rg2_0 = zero;
        let mut rg2_1 = zero;
        let mut rg3_0 = zero;
        let mut rg3_1 = zero;
        let mut rl0_0 = zero;
        let mut rl0_1 = zero;
        let mut rl1_0 = zero;
        let mut rl1_1 = zero;
        let mut rb0_0 = zero;
        let mut rb0_1 = zero;
        let mut rb2_0 = zero;
        let mut rb2_1 = zero;
        let mut rb3_0 = zero;
        let mut rb3_1 = zero;

        let mut j = 0usize;
        while j < 512 {
            // 1. s1 + k -> n(s1^2) + rl(eq_rcoef * (s1 - 12289*k))
            let (u0_0, u0_1) = load8_q64ext_soa(s1_0.as_ptr().add(j));
            let (u1_0, u1_1) = load8_q64ext_soa(s1_1.as_ptr().add(j));
            let du0 = q64_sub_x8(u1_0, u0_0);
            let du1 = q64_sub_x8(u1_1, u0_1);
            let u2_0 = q64_add_x8(u1_0, du0);
            let u2_1 = q64_add_x8(u1_1, du1);
            let u3_0 = q64_add_x8(u2_0, du0);
            let u3_1 = q64_add_x8(u2_1, du1);

            let (sq0, sq1) = q64ext_sq_x8(u0_0, u0_1);
            n0_0 = q64_add_x8(n0_0, sq0);
            n0_1 = q64_add_x8(n0_1, sq1);
            let (sq0, sq1) = q64ext_sq_x8(u2_0, u2_1);
            n2_0 = q64_add_x8(n2_0, sq0);
            n2_1 = q64_add_x8(n2_1, sq1);
            let (sq0, sq1) = q64ext_sq_x8(u3_0, u3_1);
            n3_0 = q64_add_x8(n3_0, sq0);
            n3_1 = q64_add_x8(n3_1, sq1);

            let (k0_0, k0_1) = load8_q64ext_soa(k_0.as_ptr().add(j));
            let (k1_0, k1_1) = load8_q64ext_soa(k_1.as_ptr().add(j));
            let (ecr0, ecr1) = load8_q64ext_soa(eq_rcoef.as_ptr().add(j));
            let lin0_0 = q64_sub_x8(u0_0, q64_mul_small_x8(k0_0, vfq));
            let lin0_1 = q64_sub_x8(u0_1, q64_mul_small_x8(k0_1, vfq));
            let lin1_0 = q64_sub_x8(u1_0, q64_mul_small_x8(k1_0, vfq));
            let lin1_1 = q64_sub_x8(u1_1, q64_mul_small_x8(k1_1, vfq));
            let (p0, p1) = q64ext_mul_x8(ecr0, ecr1, lin0_0, lin0_1);
            rl0_0 = q64_add_x8(rl0_0, p0);
            rl0_1 = q64_add_x8(rl0_1, p1);
            let (p0, p1) = q64ext_mul_x8(ecr0, ecr1, lin1_0, lin1_1);
            rl1_0 = q64_add_x8(rl1_0, p0);
            rl1_1 = q64_add_x8(rl1_1, p1);

            // 2. a0, a1, a2 -> M = a0 + 8*a1 + 128*a2 + 1092, bud, rg(a0, a1, a2)
            let (x0_0, x0_1) = load8_q64ext_soa(a0_0.as_ptr().add(j));
            let (x1_0, x1_1) = load8_q64ext_soa(a0_1.as_ptr().add(j));
            let dx0 = q64_sub_x8(x1_0, x0_0);
            let dx1 = q64_sub_x8(x1_1, x0_1);
            let x2_0 = q64_add_x8(x1_0, dx0);
            let x2_1 = q64_add_x8(x1_1, dx1);
            let x3_0 = q64_add_x8(x2_0, dx0);
            let x3_1 = q64_add_x8(x2_1, dx1);

            let (d0_0, d0_1) = load8_q64ext_soa(ec2_d0.as_ptr().add(j));
            let (px0, px1) = q64ext_sq_x8(x0_0, x0_1);
            let (p0, p1) = q64ext_mul_x8(d0_0, d0_1, q64_add_x8(px0, x0_0), q64_add_x8(px1, x0_1));
            rg0_0 = q64_add_x8(rg0_0, p0);
            rg0_1 = q64_add_x8(rg0_1, p1);
            let (px0, px1) = q64ext_sq_x8(x2_0, x2_1);
            let (p0, p1) = q64ext_mul_x8(d0_0, d0_1, q64_add_x8(px0, x2_0), q64_add_x8(px1, x2_1));
            rg2_0 = q64_add_x8(rg2_0, p0);
            rg2_1 = q64_add_x8(rg2_1, p1);
            let (px0, px1) = q64ext_sq_x8(x3_0, x3_1);
            let (p0, p1) = q64ext_mul_x8(d0_0, d0_1, q64_add_x8(px0, x3_0), q64_add_x8(px1, x3_1));
            rg3_0 = q64_add_x8(rg3_0, p0);
            rg3_1 = q64_add_x8(rg3_1, p1);

            let (y0_0, y0_1) = load8_q64ext_soa(a1_0.as_ptr().add(j));
            let (y1_0, y1_1) = load8_q64ext_soa(a1_1.as_ptr().add(j));
            let dy0 = q64_sub_x8(y1_0, y0_0);
            let dy1 = q64_sub_x8(y1_1, y0_1);
            let y2_0 = q64_add_x8(y1_0, dy0);
            let y2_1 = q64_add_x8(y1_1, dy1);
            let y3_0 = q64_add_x8(y2_0, dy0);
            let y3_1 = q64_add_x8(y2_1, dy1);

            let (d1_0, d1_1) = load8_q64ext_soa(ec2_d1.as_ptr().add(j));
            let (py0, py1) = q64ext_sq_x8(y0_0, y0_1);
            let (p0, p1) = q64ext_mul_x8(d1_0, d1_1, q64_add_x8(py0, y0_0), q64_add_x8(py1, y0_1));
            rg0_0 = q64_add_x8(rg0_0, p0);
            rg0_1 = q64_add_x8(rg0_1, p1);
            let (py0, py1) = q64ext_sq_x8(y2_0, y2_1);
            let (p0, p1) = q64ext_mul_x8(d1_0, d1_1, q64_add_x8(py0, y2_0), q64_add_x8(py1, y2_1));
            rg2_0 = q64_add_x8(rg2_0, p0);
            rg2_1 = q64_add_x8(rg2_1, p1);
            let (py0, py1) = q64ext_sq_x8(y3_0, y3_1);
            let (p0, p1) = q64ext_mul_x8(d1_0, d1_1, q64_add_x8(py0, y3_0), q64_add_x8(py1, y3_1));
            rg3_0 = q64_add_x8(rg3_0, p0);
            rg3_1 = q64_add_x8(rg3_1, p1);

            let (z0_0, z0_1) = load8_q64ext_soa(a2_0.as_ptr().add(j));
            let (z1_0, z1_1) = load8_q64ext_soa(a2_1.as_ptr().add(j));
            b0_0 = q64_add_x8(b0_0, z0_0);
            b0_1 = q64_add_x8(b0_1, z0_1);
            b1_0 = q64_add_x8(b1_0, z1_0);
            b1_1 = q64_add_x8(b1_1, z1_1);
            let dz0 = q64_sub_x8(z1_0, z0_0);
            let dz1 = q64_sub_x8(z1_1, z0_1);
            let z2_0 = q64_add_x8(z1_0, dz0);
            let z2_1 = q64_add_x8(z1_1, dz1);
            let z3_0 = q64_add_x8(z2_0, dz0);
            let z3_1 = q64_add_x8(z2_1, dz1);

            let (d2_0, d2_1) = load8_q64ext_soa(ec2_d2.as_ptr().add(j));
            let (pz0, pz1) = q64ext_sq_x8(z0_0, z0_1);
            let (p0, p1) = q64ext_mul_x8(d2_0, d2_1, q64_add_x8(pz0, z0_0), q64_add_x8(pz1, z0_1));
            rg0_0 = q64_add_x8(rg0_0, p0);
            rg0_1 = q64_add_x8(rg0_1, p1);
            let (pz0, pz1) = q64ext_sq_x8(z2_0, z2_1);
            let (p0, p1) = q64ext_mul_x8(d2_0, d2_1, q64_add_x8(pz0, z2_0), q64_add_x8(pz1, z2_1));
            rg2_0 = q64_add_x8(rg2_0, p0);
            rg2_1 = q64_add_x8(rg2_1, p1);
            let (pz0, pz1) = q64ext_sq_x8(z3_0, z3_1);
            let (p0, p1) = q64ext_mul_x8(d2_0, d2_1, q64_add_x8(pz0, z3_0), q64_add_x8(pz1, z3_1));
            rg3_0 = q64_add_x8(rg3_0, p0);
            rg3_1 = q64_add_x8(rg3_1, p1);

            let m0_0 = q64_add_x8(
                q64_add_x8(x0_0, q64_mul_small_x8(y0_0, v8)),
                q64_add_x8(q64_mul_small_x8(z0_0, v128), v1092),
            );
            let m0_1 = q64_add_x8(
                q64_add_x8(x0_1, q64_mul_small_x8(y0_1, v8)),
                q64_mul_small_x8(z0_1, v128),
            );
            let m1_0 = q64_add_x8(
                q64_add_x8(x1_0, q64_mul_small_x8(y1_0, v8)),
                q64_add_x8(q64_mul_small_x8(z1_0, v128), v1092),
            );
            let m1_1 = q64_add_x8(
                q64_add_x8(x1_1, q64_mul_small_x8(y1_1, v8)),
                q64_mul_small_x8(z1_1, v128),
            );
            let dm0 = q64_sub_x8(m1_0, m0_0);
            let dm1 = q64_sub_x8(m1_1, m0_1);
            let m2_0 = q64_add_x8(m1_0, dm0);
            let m2_1 = q64_add_x8(m1_1, dm1);
            let m3_0 = q64_add_x8(m2_0, dm0);
            let m3_1 = q64_add_x8(m2_1, dm1);

            let (sq0, sq1) = q64ext_sq_x8(m0_0, m0_1);
            n0_0 = q64_add_x8(n0_0, sq0);
            n0_1 = q64_add_x8(n0_1, sq1);
            let (sq0, sq1) = q64ext_sq_x8(m2_0, m2_1);
            n2_0 = q64_add_x8(n2_0, sq0);
            n2_1 = q64_add_x8(n2_1, sq1);
            let (sq0, sq1) = q64ext_sq_x8(m3_0, m3_1);
            n3_0 = q64_add_x8(n3_0, sq0);
            n3_1 = q64_add_x8(n3_1, sq1);

            // 3. sigma -> rg(sigma^2) + rb(wr * sigma * M)
            let (sg0_0, sg0_1) = load8_q64ext_soa(sg_0.as_ptr().add(j));
            let (sg1_0, sg1_1) = load8_q64ext_soa(sg_1.as_ptr().add(j));
            let dsg0 = q64_sub_x8(sg1_0, sg0_0);
            let dsg1 = q64_sub_x8(sg1_1, sg0_1);
            let sg2_0 = q64_add_x8(sg1_0, dsg0);
            let sg2_1 = q64_add_x8(sg1_1, dsg1);
            let sg3_0 = q64_add_x8(sg2_0, dsg0);
            let sg3_1 = q64_add_x8(sg2_1, dsg1);

            let (d3_0, d3_1) = load8_q64ext_soa(ec2_d3.as_ptr().add(j));
            let (ps0, ps1) = q64ext_sq_x8(sg0_0, sg0_1);
            let (p0, p1) = q64ext_mul_x8(d3_0, d3_1, ps0, ps1);
            rg0_0 = q64_add_x8(rg0_0, p0);
            rg0_1 = q64_add_x8(rg0_1, p1);
            let (ps0, ps1) = q64ext_sq_x8(sg2_0, sg2_1);
            let (p0, p1) = q64ext_mul_x8(d3_0, d3_1, ps0, ps1);
            rg2_0 = q64_add_x8(rg2_0, p0);
            rg2_1 = q64_add_x8(rg2_1, p1);
            let (ps0, ps1) = q64ext_sq_x8(sg3_0, sg3_1);
            let (p0, p1) = q64ext_mul_x8(d3_0, d3_1, ps0, ps1);
            rg3_0 = q64_add_x8(rg3_0, p0);
            rg3_1 = q64_add_x8(rg3_1, p1);

            let (w0_0, w0_1) = load8_q64ext_soa(wr_0.as_ptr().add(j));
            let (w1_0, w1_1) = load8_q64ext_soa(wr_1.as_ptr().add(j));
            let dw0 = q64_sub_x8(w1_0, w0_0);
            let dw1 = q64_sub_x8(w1_1, w0_1);
            let w2_0 = q64_add_x8(w1_0, dw0);
            let w2_1 = q64_add_x8(w1_1, dw1);
            let w3_0 = q64_add_x8(w2_0, dw0);
            let w3_1 = q64_add_x8(w2_1, dw1);

            let (sm0, sm1) = q64ext_mul_x8(sg0_0, sg0_1, m0_0, m0_1);
            let (p0, p1) = q64ext_mul_x8(w0_0, w0_1, sm0, sm1);
            rb0_0 = q64_add_x8(rb0_0, p0);
            rb0_1 = q64_add_x8(rb0_1, p1);
            let (sm0, sm1) = q64ext_mul_x8(sg2_0, sg2_1, m2_0, m2_1);
            let (p0, p1) = q64ext_mul_x8(w2_0, w2_1, sm0, sm1);
            rb2_0 = q64_add_x8(rb2_0, p0);
            rb2_1 = q64_add_x8(rb2_1, p1);
            let (sm0, sm1) = q64ext_mul_x8(sg3_0, sg3_1, m3_0, m3_1);
            let (p0, p1) = q64ext_mul_x8(w3_0, w3_1, sm0, sm1);
            rb3_0 = q64_add_x8(rb3_0, p0);
            rb3_1 = q64_add_x8(rb3_1, p1);

            j += 8;
        }

        super::dispatch::FndsaS3Round2PairOut {
            n0: Q64Ext {
                c0: hsum_q64_x8(n0_0),
                c1: hsum_q64_x8(n0_1),
            },
            n2: Q64Ext {
                c0: hsum_q64_x8(n2_0),
                c1: hsum_q64_x8(n2_1),
            },
            n3: Q64Ext {
                c0: hsum_q64_x8(n3_0),
                c1: hsum_q64_x8(n3_1),
            },
            bud0: Q64Ext {
                c0: hsum_q64_x8(b0_0),
                c1: hsum_q64_x8(b0_1),
            },
            bud1: Q64Ext {
                c0: hsum_q64_x8(b1_0),
                c1: hsum_q64_x8(b1_1),
            },
            rg0: Q64Ext {
                c0: hsum_q64_x8(rg0_0),
                c1: hsum_q64_x8(rg0_1),
            },
            rg2: Q64Ext {
                c0: hsum_q64_x8(rg2_0),
                c1: hsum_q64_x8(rg2_1),
            },
            rg3: Q64Ext {
                c0: hsum_q64_x8(rg3_0),
                c1: hsum_q64_x8(rg3_1),
            },
            rl0: Q64Ext {
                c0: hsum_q64_x8(rl0_0),
                c1: hsum_q64_x8(rl0_1),
            },
            rl1: Q64Ext {
                c0: hsum_q64_x8(rl1_0),
                c1: hsum_q64_x8(rl1_1),
            },
            rb0: Q64Ext {
                c0: hsum_q64_x8(rb0_0),
                c1: hsum_q64_x8(rb0_1),
            },
            rb2: Q64Ext {
                c0: hsum_q64_x8(rb2_0),
                c1: hsum_q64_x8(rb2_1),
            },
            rb3: Q64Ext {
                c0: hsum_q64_x8(rb3_0),
                c1: hsum_q64_x8(rb3_1),
            },
        }
    }
}
