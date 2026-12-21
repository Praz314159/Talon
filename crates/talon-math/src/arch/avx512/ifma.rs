//! 50-bit AVX-512IFMA (`vpmadd52`) register-resident 128-pt negacyclic NTT & MAC kernels.

use std::arch::x86_64::*;

use crate::field::q64::{q_add, q_mul, q_reduce128, q_sub, Q64Ext, R128_D};
use crate::ring::ifma_ntt::IfmaNttPlan128;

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
