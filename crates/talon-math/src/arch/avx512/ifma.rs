//! 50-bit AVX-512IFMA (`vpmadd52`) register-resident 128-pt negacyclic NTT & MAC kernels.

use std::arch::x86_64::*;

use super::q64::{q64_add_x8, q64_mul_x8, q64_reduce128_x8, q64_sub_x8, store8_q64ext_soa};
use crate::field::q64::{Q64Ext, R128_D, q_add, q_mul, q_reduce128, q_sub};
use crate::ring::ifma_ntt::{
    HALF_P0P1, HALF_P2, IFMA_CS, IFMA_P0, IFMA_P1, IFMA_P2, INV_P0_MOD_P1, INV_P0P1_MOD_P2,
    IfmaNttPlan128, P0P1_MOD_Q, P0P1P2_MOD_Q,
};
use crate::ring::ifma_ntt512::{IfmaNttPlan512, R512_D};

// =========================================================================
// 11. 50-bit AVX-512IFMA (`vpmadd52`) Register-Resident 128-pt Negacyclic NTT,
//     Zero-Reduction Deferred Leaf MAC, and Biased-32b Stage-0 `zs` Accumulator
// =========================================================================

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub(crate) unsafe fn ifma_shoup_mul_x8(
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
            let (u_n, v_n) =
                ifma_ct_bfly_x8(v[2 * b], v[2 * b + 1], w, ws, two_p, p_neg52, mask52, zero);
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
            let (u_n, v_n) =
                ifma_gs_bfly_x8(v[2 * b], v[2 * b + 1], w, ws, two_p, p_neg52, mask52, zero);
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
pub unsafe fn ifma_i64_small_to_p_128_avx512(src: &[i64], dst: &mut [u64; R128_D], p: u64) -> u64 {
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

/// 8-wide AVX-512IFMA Crandall-50 deferred accumulator reduction (`lo + 2^52 * hi mod p`),
/// exact for all `lo < 2^64, hi < 2^62`, returning strictly canonical `[0, p)`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn ifma_reduce_acc_x8(
    lo: __m512i,
    hi: __m512i,
    vp: __m512i,
    vc: __m512i,
    v4c: __m512i,
    v16c2: __m512i,
    vmask50: __m512i,
    vmask52: __m512i,
    zero: __m512i,
) -> __m512i {
    unsafe {
        let lo_lo = _mm512_and_si512(lo, vmask50);
        let lo_hi = _mm512_srli_epi64(lo, 50);
        let t_lo = _mm512_add_epi64(lo_lo, _mm512_mul_epu32(lo_hi, vc));

        let hi_lo52 = _mm512_and_si512(hi, vmask52);
        let hi_hi52 = _mm512_srli_epi64(hi, 52);
        let p_lo = _mm512_madd52lo_epu64(zero, hi_lo52, v4c);
        let p_hi = _mm512_madd52hi_epu64(zero, hi_lo52, v4c);

        let t_plo = _mm512_add_epi64(
            _mm512_and_si512(p_lo, vmask50),
            _mm512_mul_epu32(_mm512_srli_epi64(p_lo, 50), vc),
        );
        let t_phi = _mm512_mul_epu32(p_hi, v4c);
        let t_hihi = _mm512_madd52lo_epu64(zero, hi_hi52, v16c2);

        let t = _mm512_add_epi64(
            _mm512_add_epi64(t_lo, t_plo),
            _mm512_add_epi64(t_phi, t_hihi),
        );
        let t2 = _mm512_add_epi64(
            _mm512_and_si512(t, vmask50),
            _mm512_mul_epu32(_mm512_srli_epi64(t, 50), vc),
        );
        _mm512_min_epu64(t2, _mm512_sub_epi64(t2, vp))
    }
}

/// 8-wide AVX-512IFMA reduction of a 128-element deferred accumulator `(acc_lo, acc_hi)` mod `p`,
/// storing canonical `[0, p)` values into `dst`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_reduce_acc_store_128_avx512(
    acc_lo: &[u64; R128_D],
    acc_hi: &[u64; R128_D],
    dst: &mut [u64; R128_D],
    p: u64,
    c: u64,
) {
    unsafe {
        let vp = _mm512_set1_epi64(p as i64);
        let vc = _mm512_set1_epi64(c as i64);
        let v4c = _mm512_set1_epi64((4 * c) as i64);
        let v16c2 = _mm512_set1_epi64((16 * c * c) as i64);
        let vmask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let vmask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let lp = acc_lo.as_ptr();
        let hp = acc_hi.as_ptr();
        let dp = dst.as_mut_ptr();
        for blk in 0..16 {
            let off = blk * 8;
            let lo = _mm512_loadu_si512(lp.add(off) as *const __m512i);
            let hi = _mm512_loadu_si512(hp.add(off) as *const __m512i);
            let red = ifma_reduce_acc_x8(lo, hi, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
            _mm512_storeu_si512(dp.add(off) as *mut __m512i, red);
        }
    }
}

/// 8-wide AVX-512IFMA reduction of a 128-element deferred accumulator `(acc_lo, acc_hi)` mod `p`,
/// accumulating canonical `[0, p)` values into `dst_mod[i] = (dst_mod[i] + red) mod p`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_reduce_acc_add_128_avx512(
    acc_lo: &[u64; R128_D],
    acc_hi: &[u64; R128_D],
    dst_mod: &mut [u64; R128_D],
    p: u64,
    c: u64,
) {
    unsafe {
        let vp = _mm512_set1_epi64(p as i64);
        let vc = _mm512_set1_epi64(c as i64);
        let v4c = _mm512_set1_epi64((4 * c) as i64);
        let v16c2 = _mm512_set1_epi64((16 * c * c) as i64);
        let vmask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let vmask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let lp = acc_lo.as_ptr();
        let hp = acc_hi.as_ptr();
        let dp = dst_mod.as_mut_ptr();
        for blk in 0..16 {
            let off = blk * 8;
            let lo = _mm512_loadu_si512(lp.add(off) as *const __m512i);
            let hi = _mm512_loadu_si512(hp.add(off) as *const __m512i);
            let red = ifma_reduce_acc_x8(lo, hi, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
            let cur = _mm512_loadu_si512(dp.add(off) as *const __m512i);
            let s = _mm512_add_epi64(cur, red);
            let r = _mm512_min_epu64(s, _mm512_sub_epi64(s, vp));
            _mm512_storeu_si512(dp.add(off) as *mut __m512i, r);
        }
    }
}

/// Register-tiled AVX-512IFMA batch subtile MAC (`blk_pair` outer over `sdj in 0..sub_cnt`):
/// holds 16 NTT-slot accumulators (`lo/hi` for 1 or 2 columns) live in ZMM registers across all
/// `sub_cnt <= 256` polynomials (42x fewer L1D accumulator ops!) and folds with 8-wide Crandall-50
/// directly into `acc_mod0[0..kappa]` and optional `acc_mod1[0..kappa]`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ifma_accum_subtile_avx512(
    a_plane: &[[u64; R128_D]],
    x_buf: &[[[u64; R128_D]; 2]],
    x_nz: &[[bool; 2]],
    sub_cnt: usize,
    kappa: usize,
    plan: &IfmaNttPlan128,
    acc_mod0: &mut [[u64; R128_D]],
    acc_mod1: Option<&mut [[u64; R128_D]]>,
) {
    debug_assert!(sub_cnt <= 256);
    debug_assert!(a_plane.len() >= sub_cnt * kappa);
    debug_assert!(x_buf.len() >= sub_cnt && x_nz.len() >= sub_cnt);
    debug_assert_eq!(acc_mod0.len(), kappa);
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let vc = _mm512_set1_epi64(plan.c as i64);
        let v4c = _mm512_set1_epi64((4 * plan.c) as i64);
        let v16c2 = _mm512_set1_epi64((16 * plan.c * plan.c) as i64);
        let vmask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let vmask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();

        if let Some(mod1) = acc_mod1 {
            debug_assert_eq!(mod1.len(), kappa);
            for k in 0..kappa {
                let d0p = acc_mod0[k].as_mut_ptr();
                let d1p = mod1[k].as_mut_ptr();
                for blk_pair in 0..8usize {
                    let off_a = blk_pair * 16;
                    let off_b = off_a + 8;
                    let mut lo0a = zero;
                    let mut hi0a = zero;
                    let mut lo0b = zero;
                    let mut hi0b = zero;
                    let mut lo1a = zero;
                    let mut hi1a = zero;
                    let mut lo1b = zero;
                    let mut hi1b = zero;

                    for sdj in 0..sub_cnt {
                        let nz0 = x_nz[sdj][0];
                        let nz1 = x_nz[sdj][1];
                        if !nz0 && !nz1 {
                            continue;
                        }
                        let ap = a_plane[sdj * kappa + k].as_ptr();
                        let vaa = _mm512_loadu_si512(ap.add(off_a) as *const __m512i);
                        let vab = _mm512_loadu_si512(ap.add(off_b) as *const __m512i);
                        if nz0 {
                            let xp0 = x_buf[sdj][0].as_ptr();
                            let vx0a = _mm512_loadu_si512(xp0.add(off_a) as *const __m512i);
                            let vx0b = _mm512_loadu_si512(xp0.add(off_b) as *const __m512i);
                            lo0a = _mm512_madd52lo_epu64(lo0a, vaa, vx0a);
                            hi0a = _mm512_madd52hi_epu64(hi0a, vaa, vx0a);
                            lo0b = _mm512_madd52lo_epu64(lo0b, vab, vx0b);
                            hi0b = _mm512_madd52hi_epu64(hi0b, vab, vx0b);
                        }
                        if nz1 {
                            let xp1 = x_buf[sdj][1].as_ptr();
                            let vx1a = _mm512_loadu_si512(xp1.add(off_a) as *const __m512i);
                            let vx1b = _mm512_loadu_si512(xp1.add(off_b) as *const __m512i);
                            lo1a = _mm512_madd52lo_epu64(lo1a, vaa, vx1a);
                            hi1a = _mm512_madd52hi_epu64(hi1a, vaa, vx1a);
                            lo1b = _mm512_madd52lo_epu64(lo1b, vab, vx1b);
                            hi1b = _mm512_madd52hi_epu64(hi1b, vab, vx1b);
                        }
                    }

                    let r0a =
                        ifma_reduce_acc_x8(lo0a, hi0a, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let r0b =
                        ifma_reduce_acc_x8(lo0b, hi0b, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let s0a =
                        _mm512_add_epi64(_mm512_loadu_si512(d0p.add(off_a) as *const __m512i), r0a);
                    let s0b =
                        _mm512_add_epi64(_mm512_loadu_si512(d0p.add(off_b) as *const __m512i), r0b);
                    _mm512_storeu_si512(
                        d0p.add(off_a) as *mut __m512i,
                        _mm512_min_epu64(s0a, _mm512_sub_epi64(s0a, vp)),
                    );
                    _mm512_storeu_si512(
                        d0p.add(off_b) as *mut __m512i,
                        _mm512_min_epu64(s0b, _mm512_sub_epi64(s0b, vp)),
                    );

                    let r1a =
                        ifma_reduce_acc_x8(lo1a, hi1a, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let r1b =
                        ifma_reduce_acc_x8(lo1b, hi1b, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let s1a =
                        _mm512_add_epi64(_mm512_loadu_si512(d1p.add(off_a) as *const __m512i), r1a);
                    let s1b =
                        _mm512_add_epi64(_mm512_loadu_si512(d1p.add(off_b) as *const __m512i), r1b);
                    _mm512_storeu_si512(
                        d1p.add(off_a) as *mut __m512i,
                        _mm512_min_epu64(s1a, _mm512_sub_epi64(s1a, vp)),
                    );
                    _mm512_storeu_si512(
                        d1p.add(off_b) as *mut __m512i,
                        _mm512_min_epu64(s1b, _mm512_sub_epi64(s1b, vp)),
                    );
                }
            }
        } else {
            for k in 0..kappa {
                let d0p = acc_mod0[k].as_mut_ptr();
                for blk_pair in 0..8usize {
                    let off_a = blk_pair * 16;
                    let off_b = off_a + 8;
                    let mut lo0a = zero;
                    let mut hi0a = zero;
                    let mut lo0b = zero;
                    let mut hi0b = zero;

                    for sdj in 0..sub_cnt {
                        if !x_nz[sdj][0] {
                            continue;
                        }
                        let ap = a_plane[sdj * kappa + k].as_ptr();
                        let vaa = _mm512_loadu_si512(ap.add(off_a) as *const __m512i);
                        let vab = _mm512_loadu_si512(ap.add(off_b) as *const __m512i);
                        let xp0 = x_buf[sdj][0].as_ptr();
                        let vx0a = _mm512_loadu_si512(xp0.add(off_a) as *const __m512i);
                        let vx0b = _mm512_loadu_si512(xp0.add(off_b) as *const __m512i);
                        lo0a = _mm512_madd52lo_epu64(lo0a, vaa, vx0a);
                        hi0a = _mm512_madd52hi_epu64(hi0a, vaa, vx0a);
                        lo0b = _mm512_madd52lo_epu64(lo0b, vab, vx0b);
                        hi0b = _mm512_madd52hi_epu64(hi0b, vab, vx0b);
                    }

                    let r0a =
                        ifma_reduce_acc_x8(lo0a, hi0a, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let r0b =
                        ifma_reduce_acc_x8(lo0b, hi0b, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
                    let s0a =
                        _mm512_add_epi64(_mm512_loadu_si512(d0p.add(off_a) as *const __m512i), r0a);
                    let s0b =
                        _mm512_add_epi64(_mm512_loadu_si512(d0p.add(off_b) as *const __m512i), r0b);
                    _mm512_storeu_si512(
                        d0p.add(off_a) as *mut __m512i,
                        _mm512_min_epu64(s0a, _mm512_sub_epi64(s0a, vp)),
                    );
                    _mm512_storeu_si512(
                        d0p.add(off_b) as *mut __m512i,
                        _mm512_min_epu64(s0b, _mm512_sub_epi64(s0b, vp)),
                    );
                }
            }
        }
    }
}

/// Fused 8-wide AVX-512 balanced 2x16-bit `i32` unpack + mod-`p` conversion in ONE DRAM pass:
/// computes `dst0[i] = d0 mod p` and `dst1[i] = d1 mod p` where `d0 in [-32768, 32767]`,
/// `d1 in [-32768, 32768]`, `d0 + 2^16 * d1 == src[i]`, returning `(or_mag0, or_mag1)`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn ifma_i32_b16_to_p_128_avx512(
    src: &[i32],
    dst0: &mut [u64; R128_D],
    dst1: &mut [u64; R128_D],
    p: u64,
) -> (u64, u64) {
    debug_assert_eq!(src.len(), R128_D);
    unsafe {
        let zero = _mm512_setzero_si512();
        let vp = _mm512_set1_epi64(p as i64);
        let mut v_or0 = zero;
        let mut v_or1 = zero;
        let sp = src.as_ptr();
        let d0p = dst0.as_mut_ptr();
        let d1p = dst1.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let raw = _mm256_loadu_si256(sp.add(off) as *const __m256i);
            let vx = _mm512_cvtepi32_epi64(raw);
            let vd0 = _mm512_srai_epi64(_mm512_slli_epi64(vx, 48), 48);
            let vd1 = _mm512_srai_epi64(_mm512_sub_epi64(vx, vd0), 16);
            v_or0 = _mm512_or_si512(v_or0, _mm512_abs_epi64(vd0));
            v_or1 = _mm512_or_si512(v_or1, _mm512_abs_epi64(vd1));
            let m0 = _mm512_cmplt_epi64_mask(vd0, zero);
            let m1 = _mm512_cmplt_epi64_mask(vd1, zero);
            _mm512_storeu_si512(
                d0p.add(off) as *mut __m512i,
                _mm512_mask_add_epi64(vd0, m0, vd0, vp),
            );
            _mm512_storeu_si512(
                d1p.add(off) as *mut __m512i,
                _mm512_mask_add_epi64(vd1, m1, vd1, vp),
            );
        }
        let mut l0 = [0u64; 8];
        let mut l1 = [0u64; 8];
        _mm512_storeu_si512(l0.as_mut_ptr() as *mut __m512i, v_or0);
        _mm512_storeu_si512(l1.as_mut_ptr() as *mut __m512i, v_or1);
        let o0 = (l0[0] | l0[1]) | (l0[2] | l0[3]) | (l0[4] | l0[5]) | (l0[6] | l0[7]);
        let o1 = (l1[0] | l1[1]) | (l1[2] | l1[3]) | (l1[4] | l1[5]) | (l1[6] | l1[7]);
        (o0, o1)
    }
}

/// Convert 128 signed `i16`s directly to `[0, p)` in 16 AVX-512 loads/adds, returning OR of `|v|`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn ifma_i16_to_p_128_avx512(src: &[i16], dst: &mut [u64; R128_D], p: u64) -> u64 {
    debug_assert_eq!(src.len(), R128_D);
    unsafe {
        let zero = _mm512_setzero_si512();
        let vp = _mm512_set1_epi64(p as i64);
        let mut v_or = zero;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let raw = _mm_loadu_si128(sp.add(off) as *const __m128i);
            let vx = _mm512_cvtepi16_epi64(raw);
            v_or = _mm512_or_si512(v_or, _mm512_abs_epi64(vx));
            let m = _mm512_cmplt_epi64_mask(vx, zero);
            _mm512_storeu_si512(
                dp.add(off) as *mut __m512i,
                _mm512_mask_add_epi64(vx, m, vx, vp),
            );
        }
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v_or);
        (lanes[0] | lanes[1])
            | (lanes[2] | lanes[3])
            | (lanes[4] | lanes[5])
            | (lanes[6] | lanes[7])
    }
}

/// Convert 128 signed `i8`s directly to `[0, p)` in 16 AVX-512 loads/adds, returning OR of `|v|`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn ifma_i8_to_p_128_avx512(src: &[i8], dst: &mut [u64; R128_D], p: u64) -> u64 {
    debug_assert_eq!(src.len(), R128_D);
    unsafe {
        let zero = _mm512_setzero_si512();
        let vp = _mm512_set1_epi64(p as i64);
        let mut v_or = zero;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let raw = _mm_loadl_epi64(sp.add(off) as *const __m128i);
            let vx = _mm512_cvtepi8_epi64(raw);
            v_or = _mm512_or_si512(v_or, _mm512_abs_epi64(vx));
            let m = _mm512_cmplt_epi64_mask(vx, zero);
            _mm512_storeu_si512(
                dp.add(off) as *mut __m512i,
                _mm512_mask_add_epi64(vx, m, vx, vp),
            );
        }
        let mut lanes = [0u64; 8];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, v_or);
        (lanes[0] | lanes[1])
            | (lanes[2] | lanes[3])
            | (lanes[4] | lanes[5])
            | (lanes[6] | lanes[7])
    }
}

/// Zero-alloc single-DRAM-pass 8-wide AVX-512IFMA Stage `zs` column accumulator for `FlatWitness::I32B16`:
/// reads each `i32` ONCE, extracts balanced `(d0, d1)` in ZMMs, and accumulates BOTH limb columns
/// `(out0, out1)` sharing `eq_poly` broadcasts!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_stage_zs_col_i32_b16_avx512(
    col: &[i32],
    eq_poly: &[Q64Ext],
    r_i: usize,
    out0: &mut [Q64Ext; R128_D],
    out1: &mut [Q64Ext; R128_D],
) {
    debug_assert_eq!(col.len(), r_i * R128_D);
    debug_assert_eq!(eq_poly.len(), r_i);
    unsafe {
        const MASK52: u64 = (1u64 << 52) - 1;
        const BIAS: u64 = 1u64 << 16;
        let v_bias = _mm512_set1_epi64(BIAS as i64);

        let mut acc0_c0 = [0u64; R128_D];
        let mut acc0_c1 = [0u64; R128_D];
        let mut acc1_c0 = [0u64; R128_D];
        let mut acc1_c1 = [0u64; R128_D];
        let mut sum_eq = Q64Ext::ZERO;

        let mut rho_start = 0usize;
        while rho_start < r_i {
            let rho_end = (rho_start + 2048).min(r_i);
            let mut a0_lo = [0u64; R128_D];
            let mut a0_hi = [0u64; R128_D];
            let mut a1_lo = [0u64; R128_D];
            let mut a1_hi = [0u64; R128_D];
            let mut b0_lo = [0u64; R128_D];
            let mut b0_hi = [0u64; R128_D];
            let mut b1_lo = [0u64; R128_D];
            let mut b1_hi = [0u64; R128_D];

            let pa0l = a0_lo.as_mut_ptr();
            let pa0h = a0_hi.as_mut_ptr();
            let pa1l = a1_lo.as_mut_ptr();
            let pa1h = a1_hi.as_mut_ptr();
            let pb0l = b0_lo.as_mut_ptr();
            let pb0h = b0_hi.as_mut_ptr();
            let pb1l = b1_lo.as_mut_ptr();
            let pb1h = b1_hi.as_mut_ptr();

            for rho in rho_start..rho_end {
                let e = eq_poly[rho];
                sum_eq = sum_eq.add(e);
                let ve0_lo = _mm512_set1_epi64((e.c0 & MASK52) as i64);
                let ve0_hi = _mm512_set1_epi64((e.c0 >> 52) as i64);
                let ve1_lo = _mm512_set1_epi64((e.c1 & MASK52) as i64);
                let ve1_hi = _mm512_set1_epi64((e.c1 >> 52) as i64);

                let row_ptr = col.as_ptr().add(rho * R128_D);
                for blk in 0..16usize {
                    let off = blk * 8;
                    let raw = _mm256_loadu_si256(row_ptr.add(off) as *const __m256i);
                    let vx = _mm512_cvtepi32_epi64(raw);
                    let vd0 = _mm512_srai_epi64(_mm512_slli_epi64(vx, 48), 48);
                    let vd1 = _mm512_srai_epi64(_mm512_sub_epi64(vx, vd0), 16);
                    let u0 = _mm512_add_epi64(vd0, v_bias);
                    let u1 = _mm512_add_epi64(vd1, v_bias);

                    // Limb 0
                    let l0 = _mm512_loadu_si512(pa0l.add(off) as *const __m512i);
                    let h0 = _mm512_loadu_si512(pa0h.add(off) as *const __m512i);
                    let l0 = _mm512_madd52lo_epu64(l0, ve0_lo, u0);
                    let h0 = _mm512_madd52hi_epu64(h0, ve0_lo, u0);
                    let h0 = _mm512_madd52lo_epu64(h0, ve0_hi, u0);
                    _mm512_storeu_si512(pa0l.add(off) as *mut __m512i, l0);
                    _mm512_storeu_si512(pa0h.add(off) as *mut __m512i, h0);

                    let l1 = _mm512_loadu_si512(pa1l.add(off) as *const __m512i);
                    let h1 = _mm512_loadu_si512(pa1h.add(off) as *const __m512i);
                    let l1 = _mm512_madd52lo_epu64(l1, ve1_lo, u0);
                    let h1 = _mm512_madd52hi_epu64(h1, ve1_lo, u0);
                    let h1 = _mm512_madd52lo_epu64(h1, ve1_hi, u0);
                    _mm512_storeu_si512(pa1l.add(off) as *mut __m512i, l1);
                    _mm512_storeu_si512(pa1h.add(off) as *mut __m512i, h1);

                    // Limb 1
                    let m0 = _mm512_loadu_si512(pb0l.add(off) as *const __m512i);
                    let n0 = _mm512_loadu_si512(pb0h.add(off) as *const __m512i);
                    let m0 = _mm512_madd52lo_epu64(m0, ve0_lo, u1);
                    let n0 = _mm512_madd52hi_epu64(n0, ve0_lo, u1);
                    let n0 = _mm512_madd52lo_epu64(n0, ve0_hi, u1);
                    _mm512_storeu_si512(pb0l.add(off) as *mut __m512i, m0);
                    _mm512_storeu_si512(pb0h.add(off) as *mut __m512i, n0);

                    let m1 = _mm512_loadu_si512(pb1l.add(off) as *const __m512i);
                    let n1 = _mm512_loadu_si512(pb1h.add(off) as *const __m512i);
                    let m1 = _mm512_madd52lo_epu64(m1, ve1_lo, u1);
                    let n1 = _mm512_madd52hi_epu64(n1, ve1_lo, u1);
                    let n1 = _mm512_madd52lo_epu64(n1, ve1_hi, u1);
                    _mm512_storeu_si512(pb1l.add(off) as *mut __m512i, m1);
                    _mm512_storeu_si512(pb1h.add(off) as *mut __m512i, n1);
                }
            }

            for k in 0..R128_D {
                acc0_c0[k] = q_add(
                    acc0_c0[k],
                    q_reduce128((a0_lo[k] as u128) + ((a0_hi[k] as u128) << 52)),
                );
                acc0_c1[k] = q_add(
                    acc0_c1[k],
                    q_reduce128((a1_lo[k] as u128) + ((a1_hi[k] as u128) << 52)),
                );
                acc1_c0[k] = q_add(
                    acc1_c0[k],
                    q_reduce128((b0_lo[k] as u128) + ((b0_hi[k] as u128) << 52)),
                );
                acc1_c1[k] = q_add(
                    acc1_c1[k],
                    q_reduce128((b1_lo[k] as u128) + ((b1_hi[k] as u128) << 52)),
                );
            }
            rho_start = rho_end;
        }

        let sub_c0 = q_mul(sum_eq.c0, BIAS);
        let sub_c1 = q_mul(sum_eq.c1, BIAS);
        for k in 0..R128_D {
            out0[k] = Q64Ext {
                c0: q_sub(acc0_c0[k], sub_c0),
                c1: q_sub(acc0_c1[k], sub_c1),
            };
            out1[k] = Q64Ext {
                c0: q_sub(acc1_c0[k], sub_c0),
                c1: q_sub(acc1_c1[k], sub_c1),
            };
        }
    }
}

/// Zero-alloc 8-wide AVX-512IFMA Stage `zs` column accumulator for compact `i16` columns.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_stage_zs_col_i16_avx512(
    col: &[i16],
    eq_poly: &[Q64Ext],
    r_i: usize,
    out: &mut [Q64Ext; R128_D],
) {
    debug_assert_eq!(col.len(), r_i * R128_D);
    debug_assert_eq!(eq_poly.len(), r_i);
    unsafe {
        const MASK52: u64 = (1u64 << 52) - 1;
        const BIAS: u64 = 1u64 << 15;
        let v_bias = _mm512_set1_epi64(BIAS as i64);

        let mut acc_c0 = [0u64; R128_D];
        let mut acc_c1 = [0u64; R128_D];
        let mut sum_eq = Q64Ext::ZERO;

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
                for blk in 0..16usize {
                    let off = blk * 8;
                    let raw = _mm_loadu_si128(row_ptr.add(off) as *const __m128i);
                    let u = _mm512_add_epi64(_mm512_cvtepi16_epi64(raw), v_bias);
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
                acc_c0[k] = q_add(
                    acc_c0[k],
                    q_reduce128((c0_lo[k] as u128) + ((c0_hi[k] as u128) << 52)),
                );
                acc_c1[k] = q_add(
                    acc_c1[k],
                    q_reduce128((c1_lo[k] as u128) + ((c1_hi[k] as u128) << 52)),
                );
            }
            rho_start = rho_end;
        }
        let sub_c0 = q_mul(sum_eq.c0, BIAS);
        let sub_c1 = q_mul(sum_eq.c1, BIAS);
        for k in 0..R128_D {
            out[k] = Q64Ext {
                c0: q_sub(acc_c0[k], sub_c0),
                c1: q_sub(acc_c1[k], sub_c1),
            };
        }
    }
}

/// Zero-alloc 8-wide AVX-512IFMA Stage `zs` column accumulator for signed-byte `i8` columns.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_stage_zs_col_i8_avx512(
    col: &[i8],
    eq_poly: &[Q64Ext],
    r_i: usize,
    out: &mut [Q64Ext; R128_D],
) {
    debug_assert_eq!(col.len(), r_i * R128_D);
    debug_assert_eq!(eq_poly.len(), r_i);
    unsafe {
        const MASK52: u64 = (1u64 << 52) - 1;
        const BIAS: u64 = 128;
        let v_bias = _mm512_set1_epi64(BIAS as i64);

        let mut acc_c0 = [0u64; R128_D];
        let mut acc_c1 = [0u64; R128_D];
        let mut sum_eq = Q64Ext::ZERO;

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
                for blk in 0..16usize {
                    let off = blk * 8;
                    let raw = _mm_loadl_epi64(row_ptr.add(off) as *const __m128i);
                    let u = _mm512_add_epi64(_mm512_cvtepi8_epi64(raw), v_bias);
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
                acc_c0[k] = q_add(
                    acc_c0[k],
                    q_reduce128((c0_lo[k] as u128) + ((c0_hi[k] as u128) << 52)),
                );
                acc_c1[k] = q_add(
                    acc_c1[k],
                    q_reduce128((c1_lo[k] as u128) + ((c1_hi[k] as u128) << 52)),
                );
            }
            rho_start = rho_end;
        }
        let sub_c0 = q_mul(sum_eq.c0, BIAS);
        let sub_c1 = q_mul(sum_eq.c1, BIAS);
        for k in 0..R128_D {
            out[k] = Q64Ext {
                c0: q_sub(acc_c0[k], sub_c0),
                c1: q_sub(acc_c1[k], sub_c1),
            };
        }
    }
}

/// 8-wide AVX-512IFMA 2-prime signed Garner CRT (`(r0, r1) -> Z_{Q64_P}`), bit-exact with `crt_ifma2_to_q`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_crt2_to_q_128_avx512(
    r0: &[u64; R128_D],
    r1: &[u64; R128_D],
    dst: &mut [u64; R128_D],
) {
    const MASK50: u64 = (1u64 << 50) - 1;
    const MASK52: u64 = (1u64 << 52) - 1;
    unsafe {
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vmask50 = _mm512_set1_epi64(MASK50 as i64);
        let vmask52 = _mm512_set1_epi64(MASK52 as i64);
        let vp0 = _mm512_set1_epi64(IFMA_P0 as i64);
        let vp1 = _mm512_set1_epi64(IFMA_P1 as i64);
        let vc1 = _mm512_set1_epi64(IFMA_CS[1] as i64);
        let v4c1 = _mm512_set1_epi64((4 * IFMA_CS[1]) as i64);
        let v16c1_2 = _mm512_set1_epi64((16 * IFMA_CS[1] * IFMA_CS[1]) as i64);
        let v_inv0_m1 = _mm512_set1_epi64(INV_P0_MOD_P1 as i64);
        let v_half_hi = _mm512_set1_epi64((HALF_P0P1 >> 52) as u64 as i64);
        let v_half_lo = _mm512_set1_epi64((HALF_P0P1 as u64 & MASK52) as i64);
        let v_p0p1_q = _mm512_set1_epi64(P0P1_MOD_Q as i64);

        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let dp = dst.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let vr0 = _mm512_loadu_si512(p0.add(off) as *const __m512i);
            let vr1 = _mm512_loadu_si512(p1.add(off) as *const __m512i);
            let r0_m1 = _mm512_min_epu64(vr0, _mm512_sub_epi64(vr0, vp1));
            let lt1 = _mm512_cmplt_epu64_mask(vr1, r0_m1);
            let diff1 = _mm512_sub_epi64(_mm512_mask_add_epi64(vr1, lt1, vr1, vp1), r0_m1);
            let k1_lo = _mm512_madd52lo_epu64(zero, diff1, v_inv0_m1);
            let k1_hi = _mm512_madd52hi_epu64(zero, diff1, v_inv0_m1);
            let k1 = ifma_reduce_acc_x8(
                k1_lo, k1_hi, vp1, vc1, v4c1, v16c1_2, vmask50, vmask52, zero,
            );

            let x_lo_raw = _mm512_madd52lo_epu64(vr0, k1, vp0);
            let x_lo52 = _mm512_and_si512(x_lo_raw, vmask52);
            let carry = _mm512_srli_epi64(x_lo_raw, 52);
            let x_hi48 = _mm512_madd52hi_epu64(carry, k1, vp0);

            let lo = _mm512_add_epi64(x_lo52, _mm512_slli_epi64(x_hi48, 52));
            let c_lo = _mm512_cmplt_epu64_mask(lo, x_lo52);
            let hi0 = _mm512_srli_epi64(x_hi48, 12);
            let hi = _mm512_mask_add_epi64(hi0, c_lo, hi0, one);
            let x_q = q64_reduce128_x8(lo, hi);

            let is_neg = _mm512_cmpgt_epu64_mask(x_hi48, v_half_hi)
                | (_mm512_cmpeq_epu64_mask(x_hi48, v_half_hi)
                    & _mm512_cmpgt_epu64_mask(x_lo52, v_half_lo));
            let res = _mm512_mask_mov_epi64(x_q, is_neg, q64_sub_x8(x_q, v_p0p1_q));
            _mm512_storeu_si512(dp.add(off) as *mut __m512i, res);
        }
    }
}

/// 8-wide AVX-512IFMA 3-prime signed Garner CRT (`(r0, r1, r2) -> Z_{Q64_P}`), bit-exact with `crt_ifma3_to_q`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn ifma_crt3_to_q_x8(vr0: __m512i, vr1: __m512i, vr2: __m512i) -> __m512i {
    const MASK50: u64 = (1u64 << 50) - 1;
    const MASK52: u64 = (1u64 << 52) - 1;
    unsafe {
        let zero = _mm512_setzero_si512();
        let one = _mm512_set1_epi64(1);
        let vmask50 = _mm512_set1_epi64(MASK50 as i64);
        let vmask52 = _mm512_set1_epi64(MASK52 as i64);
        let vp0 = _mm512_set1_epi64(IFMA_P0 as i64);
        let vp1 = _mm512_set1_epi64(IFMA_P1 as i64);
        let vc1 = _mm512_set1_epi64(IFMA_CS[1] as i64);
        let v4c1 = _mm512_set1_epi64((4 * IFMA_CS[1]) as i64);
        let v16c1_2 = _mm512_set1_epi64((16 * IFMA_CS[1] * IFMA_CS[1]) as i64);
        let vp2 = _mm512_set1_epi64(IFMA_P2 as i64);
        let vc2 = _mm512_set1_epi64(IFMA_CS[2] as i64);
        let v4c2 = _mm512_set1_epi64((4 * IFMA_CS[2]) as i64);
        let v16c2_2 = _mm512_set1_epi64((16 * IFMA_CS[2] * IFMA_CS[2]) as i64);

        let v_inv0_m1 = _mm512_set1_epi64(INV_P0_MOD_P1 as i64);
        let v_inv01_m2 = _mm512_set1_epi64(INV_P0P1_MOD_P2 as i64);
        let v_half_hi = _mm512_set1_epi64((HALF_P0P1 >> 52) as u64 as i64);
        let v_half_lo = _mm512_set1_epi64((HALF_P0P1 as u64 & MASK52) as i64);
        let v_half_p2 = _mm512_set1_epi64(HALF_P2 as i64);
        let v_p0p1_q = _mm512_set1_epi64(P0P1_MOD_Q as i64);
        let v_p0p1p2_q = _mm512_set1_epi64(P0P1P2_MOD_Q as i64);

        let r0_m1 = _mm512_min_epu64(vr0, _mm512_sub_epi64(vr0, vp1));
        let lt1 = _mm512_cmplt_epu64_mask(vr1, r0_m1);
        let diff1 = _mm512_sub_epi64(_mm512_mask_add_epi64(vr1, lt1, vr1, vp1), r0_m1);
        let k1_lo = _mm512_madd52lo_epu64(zero, diff1, v_inv0_m1);
        let k1_hi = _mm512_madd52hi_epu64(zero, diff1, v_inv0_m1);
        let k1 = ifma_reduce_acc_x8(
            k1_lo, k1_hi, vp1, vc1, v4c1, v16c1_2, vmask50, vmask52, zero,
        );

        let x_lo_raw = _mm512_madd52lo_epu64(vr0, k1, vp0);
        let x_lo52 = _mm512_and_si512(x_lo_raw, vmask52);
        let carry = _mm512_srli_epi64(x_lo_raw, 52);
        let x_hi48 = _mm512_madd52hi_epu64(carry, k1, vp0);

        let x01_m2 = ifma_reduce_acc_x8(
            x_lo52, x_hi48, vp2, vc2, v4c2, v16c2_2, vmask50, vmask52, zero,
        );
        let lt2 = _mm512_cmplt_epu64_mask(vr2, x01_m2);
        let diff2 = _mm512_sub_epi64(_mm512_mask_add_epi64(vr2, lt2, vr2, vp2), x01_m2);
        let k2_lo = _mm512_madd52lo_epu64(zero, diff2, v_inv01_m2);
        let k2_hi = _mm512_madd52hi_epu64(zero, diff2, v_inv01_m2);
        let k2 = ifma_reduce_acc_x8(
            k2_lo, k2_hi, vp2, vc2, v4c2, v16c2_2, vmask50, vmask52, zero,
        );

        let lo = _mm512_add_epi64(x_lo52, _mm512_slli_epi64(x_hi48, 52));
        let c_lo = _mm512_cmplt_epu64_mask(lo, x_lo52);
        let hi0 = _mm512_srli_epi64(x_hi48, 12);
        let hi = _mm512_mask_add_epi64(hi0, c_lo, hi0, one);
        let x01_q = q64_reduce128_x8(lo, hi);
        let x_q = q64_add_x8(x01_q, q64_mul_x8(k2, v_p0p1_q));

        let x01_gt_half = _mm512_cmpgt_epu64_mask(x_hi48, v_half_hi)
            | (_mm512_cmpeq_epu64_mask(x_hi48, v_half_hi)
                & _mm512_cmpgt_epu64_mask(x_lo52, v_half_lo));
        let is_neg = _mm512_cmpgt_epu64_mask(k2, v_half_p2)
            | (_mm512_cmpeq_epu64_mask(k2, v_half_p2) & x01_gt_half);
        _mm512_mask_mov_epi64(x_q, is_neg, q64_sub_x8(x_q, v_p0p1p2_q))
    }
}

/// 8-wide AVX-512IFMA 3-prime signed Garner CRT (`(r0, r1, r2) -> [u64; 128]`), bit-exact with `crt_ifma3_to_q`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_crt3_to_q_128_avx512(
    r0: &[u64; R128_D],
    r1: &[u64; R128_D],
    r2: &[u64; R128_D],
    dst: &mut [u64; R128_D],
) {
    unsafe {
        let p0 = r0.as_ptr();
        let p1 = r1.as_ptr();
        let p2 = r2.as_ptr();
        let dp = dst.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let vr0 = _mm512_loadu_si512(p0.add(off) as *const __m512i);
            let vr1 = _mm512_loadu_si512(p1.add(off) as *const __m512i);
            let vr2 = _mm512_loadu_si512(p2.add(off) as *const __m512i);
            let res = ifma_crt3_to_q_x8(vr0, vr1, vr2);
            _mm512_storeu_si512(dp.add(off) as *mut __m512i, res);
        }
    }
}

/// 8-wide AVX-512IFMA 3-prime signed Garner CRT writing paired `(c0, c1)` directly into `[Q64Ext; 128]`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_crt3_to_q64ext_128_avx512(
    c0: &[[u64; R128_D]; 3],
    c1: &[[u64; R128_D]; 3],
    dst: &mut [Q64Ext],
) {
    debug_assert_eq!(dst.len(), R128_D);
    unsafe {
        let dp = dst.as_mut_ptr();
        for blk in 0..16usize {
            let off = blk * 8;
            let a0 = _mm512_loadu_si512(c0[0].as_ptr().add(off) as *const __m512i);
            let a1 = _mm512_loadu_si512(c0[1].as_ptr().add(off) as *const __m512i);
            let a2 = _mm512_loadu_si512(c0[2].as_ptr().add(off) as *const __m512i);
            let q0 = ifma_crt3_to_q_x8(a0, a1, a2);
            let b0 = _mm512_loadu_si512(c1[0].as_ptr().add(off) as *const __m512i);
            let b1 = _mm512_loadu_si512(c1[1].as_ptr().add(off) as *const __m512i);
            let b2 = _mm512_loadu_si512(c1[2].as_ptr().add(off) as *const __m512i);
            let q1 = ifma_crt3_to_q_x8(b0, b1, b2);
            store8_q64ext_soa(dp.add(off), q0, q1);
        }
    }
}

// =========================================================================
// 12. 50-bit AVX-512IFMA (`vpmadd52`) 512-Point Negacyclic NTT & Pointwise Kernels
// =========================================================================

/// 8-wide AVX-512IFMA 512-point negacyclic CT forward NTT (`normal -> bitrev`).
/// Stages 0..2 run over L1-resident `4 KiB`, then Stages 3..8 run 100% register-resident
/// across 4 independent 128-element tiles. Output lanes in `[0, 2*p)`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_fwd_avx512(a: &mut [u64; R512_D], plan: &IfmaNttPlan512) {
    unsafe {
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let ap = a.as_mut_ptr();

        // Stage 0: len = 256 (32 ZMMs, k = 1)
        {
            let w = _mm512_set1_epi64(plan.fwd_w[1] as i64);
            let ws = _mm512_set1_epi64(plan.fwd_ws[1] as i64);
            for j in 0..32usize {
                let pu = ap.add(j * 8) as *mut __m512i;
                let pv = ap.add((j + 32) * 8) as *mut __m512i;
                let (un, vn) = ifma_ct_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                _mm512_storeu_si512(pu, un);
                _mm512_storeu_si512(pv, vn);
            }
        }
        // Stage 1: len = 128 (2 blocks × 16 ZMMs, k = 2..4)
        for b in 0..2usize {
            let w = _mm512_set1_epi64(plan.fwd_w[2 + b] as i64);
            let ws = _mm512_set1_epi64(plan.fwd_ws[2 + b] as i64);
            let base = b * 32;
            for j in 0..16usize {
                let pu = ap.add((base + j) * 8) as *mut __m512i;
                let pv = ap.add((base + j + 16) * 8) as *mut __m512i;
                let (un, vn) = ifma_ct_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                _mm512_storeu_si512(pu, un);
                _mm512_storeu_si512(pv, vn);
            }
        }
        // Stage 2: len = 64 (4 blocks × 8 ZMMs, k = 4..8)
        for b in 0..4usize {
            let w = _mm512_set1_epi64(plan.fwd_w[4 + b] as i64);
            let ws = _mm512_set1_epi64(plan.fwd_ws[4 + b] as i64);
            let base = b * 16;
            for j in 0..8usize {
                let pu = ap.add((base + j) * 8) as *mut __m512i;
                let pv = ap.add((base + j + 8) * 8) as *mut __m512i;
                let (un, vn) = ifma_ct_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                _mm512_storeu_si512(pu, un);
                _mm512_storeu_si512(pv, vn);
            }
        }

        // Stages 3..8: 4 independent 128-element register-resident tiles!
        let idx_u2 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
        let idx_v2 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
        let idx_lo2 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let idx_hi2 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let idx_u1 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_v1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let idx_lo1 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let idx_hi1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);

        for tile in 0..4usize {
            let tp = ap.add(tile * 128);
            let mut v = [_mm512_setzero_si512(); 16];
            for (i, vi) in v.iter_mut().enumerate() {
                *vi = _mm512_loadu_si512(tp.add(i * 8) as *const __m512i);
            }
            // Stage 3: len = 32
            for b in 0..2usize {
                let k = 8 + tile * 2 + b;
                let w = _mm512_set1_epi64(plan.fwd_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[k] as i64);
                let base = b * 8;
                for i in 0..4usize {
                    let (un, vn) = ifma_ct_bfly_x8(
                        v[base + i],
                        v[base + i + 4],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = un;
                    v[base + i + 4] = vn;
                }
            }
            // Stage 4: len = 16
            for b in 0..4usize {
                let k = 16 + tile * 4 + b;
                let w = _mm512_set1_epi64(plan.fwd_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[k] as i64);
                let base = b * 4;
                for i in 0..2usize {
                    let (un, vn) = ifma_ct_bfly_x8(
                        v[base + i],
                        v[base + i + 2],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = un;
                    v[base + i + 2] = vn;
                }
            }
            // Stage 5: len = 8
            for b in 0..8usize {
                let k = 32 + tile * 8 + b;
                let w = _mm512_set1_epi64(plan.fwd_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.fwd_ws[k] as i64);
                let (un, vn) =
                    ifma_ct_bfly_x8(v[2 * b], v[2 * b + 1], w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = un;
                v[2 * b + 1] = vn;
            }
            // Stage 6: len = 4
            let wp4 = plan.fwd_w4.as_ptr().add(tile * 64);
            let wsp4 = plan.fwd_ws4.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_shuffle_i64x2(v0, v1, 0x44);
                let xv = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                let w = _mm512_loadu_si512(wp4.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp4.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_shuffle_i64x2(un, vn, 0x44);
                v[2 * b + 1] = _mm512_shuffle_i64x2(un, vn, 0xEE);
            }
            // Stage 7: len = 2
            let wp2 = plan.fwd_w2.as_ptr().add(tile * 64);
            let wsp2 = plan.fwd_ws2.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_permutex2var_epi64(v0, idx_u2, v1);
                let xv = _mm512_permutex2var_epi64(v0, idx_v2, v1);
                let w = _mm512_loadu_si512(wp2.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp2.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_permutex2var_epi64(un, idx_lo2, vn);
                v[2 * b + 1] = _mm512_permutex2var_epi64(un, idx_hi2, vn);
            }
            // Stage 8: len = 1
            let wp1 = plan.fwd_w1.as_ptr().add(tile * 64);
            let wsp1 = plan.fwd_ws1.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_permutex2var_epi64(v0, idx_u1, v1);
                let xv = _mm512_permutex2var_epi64(v0, idx_v1, v1);
                let w = _mm512_loadu_si512(wp1.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp1.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_ct_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_permutex2var_epi64(un, idx_lo1, vn);
                v[2 * b + 1] = _mm512_permutex2var_epi64(un, idx_hi1, vn);
            }
            for (i, &vi) in v.iter().enumerate() {
                _mm512_storeu_si512(tp.add(i * 8) as *mut __m512i, vi);
            }
        }
    }
}

/// 8-wide AVX-512IFMA 512-point negacyclic GS unscaled inverse NTT (`bitrev -> normal`).
/// Output lanes are strictly canonical in `[0, p)`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_inv_unscaled_avx512(a: &mut [u64; R512_D], plan: &IfmaNttPlan512) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let ap = a.as_mut_ptr();

        let idx_u1 = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
        let idx_v1 = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
        let idx_lo1 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let idx_hi1 = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
        let idx_u2 = _mm512_setr_epi64(0, 1, 4, 5, 8, 9, 12, 13);
        let idx_v2 = _mm512_setr_epi64(2, 3, 6, 7, 10, 11, 14, 15);
        let idx_lo2 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let idx_hi2 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);

        // Stages 8..3: 4 independent 128-element register-resident tiles!
        for tile in 0..4usize {
            let tp = ap.add(tile * 128);
            let mut v = [_mm512_setzero_si512(); 16];
            for (i, vi) in v.iter_mut().enumerate() {
                *vi = _mm512_loadu_si512(tp.add(i * 8) as *const __m512i);
            }
            // Stage 8: len = 1
            let wp1 = plan.inv_w1.as_ptr().add(tile * 64);
            let wsp1 = plan.inv_ws1.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_permutex2var_epi64(v0, idx_u1, v1);
                let xv = _mm512_permutex2var_epi64(v0, idx_v1, v1);
                let w = _mm512_loadu_si512(wp1.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp1.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_permutex2var_epi64(un, idx_lo1, vn);
                v[2 * b + 1] = _mm512_permutex2var_epi64(un, idx_hi1, vn);
            }
            // Stage 7: len = 2
            let wp2 = plan.inv_w2.as_ptr().add(tile * 64);
            let wsp2 = plan.inv_ws2.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_permutex2var_epi64(v0, idx_u2, v1);
                let xv = _mm512_permutex2var_epi64(v0, idx_v2, v1);
                let w = _mm512_loadu_si512(wp2.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp2.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_permutex2var_epi64(un, idx_lo2, vn);
                v[2 * b + 1] = _mm512_permutex2var_epi64(un, idx_hi2, vn);
            }
            // Stage 6: len = 4
            let wp4 = plan.inv_w4.as_ptr().add(tile * 64);
            let wsp4 = plan.inv_ws4.as_ptr().add(tile * 64);
            for b in 0..8usize {
                let v0 = v[2 * b];
                let v1 = v[2 * b + 1];
                let xu = _mm512_shuffle_i64x2(v0, v1, 0x44);
                let xv = _mm512_shuffle_i64x2(v0, v1, 0xEE);
                let w = _mm512_loadu_si512(wp4.add(b * 8) as *const __m512i);
                let ws = _mm512_loadu_si512(wsp4.add(b * 8) as *const __m512i);
                let (un, vn) = ifma_gs_bfly_x8(xu, xv, w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = _mm512_shuffle_i64x2(un, vn, 0x44);
                v[2 * b + 1] = _mm512_shuffle_i64x2(un, vn, 0xEE);
            }
            // Stage 5: len = 8
            for b in 0..8usize {
                let k = 32 + tile * 8 + b;
                let w = _mm512_set1_epi64(plan.inv_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[k] as i64);
                let (un, vn) =
                    ifma_gs_bfly_x8(v[2 * b], v[2 * b + 1], w, ws, two_p, p_neg52, mask52, zero);
                v[2 * b] = un;
                v[2 * b + 1] = vn;
            }
            // Stage 4: len = 16
            for b in 0..4usize {
                let k = 16 + tile * 4 + b;
                let w = _mm512_set1_epi64(plan.inv_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[k] as i64);
                let base = b * 4;
                for i in 0..2usize {
                    let (un, vn) = ifma_gs_bfly_x8(
                        v[base + i],
                        v[base + i + 2],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = un;
                    v[base + i + 2] = vn;
                }
            }
            // Stage 3: len = 32
            for b in 0..2usize {
                let k = 8 + tile * 2 + b;
                let w = _mm512_set1_epi64(plan.inv_w[k] as i64);
                let ws = _mm512_set1_epi64(plan.inv_ws[k] as i64);
                let base = b * 8;
                for i in 0..4usize {
                    let (un, vn) = ifma_gs_bfly_x8(
                        v[base + i],
                        v[base + i + 4],
                        w,
                        ws,
                        two_p,
                        p_neg52,
                        mask52,
                        zero,
                    );
                    v[base + i] = un;
                    v[base + i + 4] = vn;
                }
            }
            for (i, &vi) in v.iter().enumerate() {
                _mm512_storeu_si512(tp.add(i * 8) as *mut __m512i, vi);
            }
        }

        // Stage 2: len = 64
        for b in 0..4usize {
            let w = _mm512_set1_epi64(plan.inv_w[4 + b] as i64);
            let ws = _mm512_set1_epi64(plan.inv_ws[4 + b] as i64);
            let base = b * 16;
            for j in 0..8usize {
                let pu = ap.add((base + j) * 8) as *mut __m512i;
                let pv = ap.add((base + j + 8) * 8) as *mut __m512i;
                let (un, vn) = ifma_gs_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                _mm512_storeu_si512(pu, un);
                _mm512_storeu_si512(pv, vn);
            }
        }
        // Stage 1: len = 128
        for b in 0..2usize {
            let w = _mm512_set1_epi64(plan.inv_w[2 + b] as i64);
            let ws = _mm512_set1_epi64(plan.inv_ws[2 + b] as i64);
            let base = b * 32;
            for j in 0..16usize {
                let pu = ap.add((base + j) * 8) as *mut __m512i;
                let pv = ap.add((base + j + 16) * 8) as *mut __m512i;
                let (un, vn) = ifma_gs_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                _mm512_storeu_si512(pu, un);
                _mm512_storeu_si512(pv, vn);
            }
        }
        // Stage 0: len = 256 + final canonical clamp `[0, p)` merged into store!
        {
            let w = _mm512_set1_epi64(plan.inv_w[1] as i64);
            let ws = _mm512_set1_epi64(plan.inv_ws[1] as i64);
            for j in 0..32usize {
                let pu = ap.add(j * 8) as *mut __m512i;
                let pv = ap.add((j + 32) * 8) as *mut __m512i;
                let (un, vn) = ifma_gs_bfly_x8(
                    _mm512_loadu_si512(pu),
                    _mm512_loadu_si512(pv),
                    w,
                    ws,
                    two_p,
                    p_neg52,
                    mask52,
                    zero,
                );
                let uc = _mm512_min_epu64(un, _mm512_sub_epi64(un, vp));
                let vc = _mm512_min_epu64(vn, _mm512_sub_epi64(vn, vp));
                _mm512_storeu_si512(pu, uc);
                _mm512_storeu_si512(pv, vc);
            }
        }
    }
}

/// 8-wide AVX-512IFMA `a[k] = (a[k] * n_inv) mod p` canonicalized to `[0, p)`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_scale_n_inv_avx512(a: &mut [u64; R512_D], plan: &IfmaNttPlan512) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let w = _mm512_set1_epi64(plan.n_inv as i64);
        let ws = _mm512_set1_epi64(plan.n_inv_s as i64);
        let ap = a.as_mut_ptr();
        for j in 0..64usize {
            let p_j = ap.add(j * 8) as *mut __m512i;
            let x = _mm512_loadu_si512(p_j);
            let t = ifma_shoup_mul_x8(x, w, ws, p_neg52, mask52, zero);
            let c = _mm512_min_epu64(t, _mm512_sub_epi64(t, vp));
            _mm512_storeu_si512(p_j, c);
        }
    }
}

/// 8-wide AVX-512IFMA Shoup pointwise multiply `out[k] = a[k] * b[k] mod 2*p`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_mul_shoup_avx512(
    a: &[u64; R512_D],
    b: &[u64; R512_D],
    bs: &[u64; R512_D],
    out: &mut [u64; R512_D],
    plan: &IfmaNttPlan512,
) {
    unsafe {
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let pbs = bs.as_ptr();
        let po = out.as_mut_ptr();
        for j in 0..64usize {
            let off = j * 8;
            let va = _mm512_loadu_si512(pa.add(off) as *const __m512i);
            let vb = _mm512_loadu_si512(pb.add(off) as *const __m512i);
            let vbs = _mm512_loadu_si512(pbs.add(off) as *const __m512i);
            let r = ifma_shoup_mul_x8(va, vb, vbs, p_neg52, mask52, zero);
            _mm512_storeu_si512(po.add(off) as *mut __m512i, r);
        }
    }
}

/// 8-wide AVX-512IFMA 2-term Shoup pointwise MAC `out[k] = (a0*b0 + a1*b1) mod 2*p`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
#[allow(clippy::too_many_arguments)]
pub unsafe fn ifma_ntt512_mac2_shoup_avx512(
    a0: &[u64; R512_D],
    b0: &[u64; R512_D],
    bs0: &[u64; R512_D],
    a1: &[u64; R512_D],
    b1: &[u64; R512_D],
    bs1: &[u64; R512_D],
    out: &mut [u64; R512_D],
    plan: &IfmaNttPlan512,
) {
    unsafe {
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let po = out.as_mut_ptr();
        for j in 0..64usize {
            let off = j * 8;
            let t0 = ifma_shoup_mul_x8(
                _mm512_loadu_si512(a0.as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(b0.as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(bs0.as_ptr().add(off) as *const __m512i),
                p_neg52,
                mask52,
                zero,
            );
            let t1 = ifma_shoup_mul_x8(
                _mm512_loadu_si512(a1.as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(b1.as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(bs1.as_ptr().add(off) as *const __m512i),
                p_neg52,
                mask52,
                zero,
            );
            let s = _mm512_add_epi64(t0, t1);
            let r = _mm512_min_epu64(s, _mm512_sub_epi64(s, two_p));
            _mm512_storeu_si512(po.add(off) as *mut __m512i, r);
        }
    }
}

/// 8-wide AVX-512IFMA 4-term Shoup pointwise MAC `out[k] = sum_{q=0..4} a_q*b_q mod 2*p`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_mac4_shoup_avx512(
    a: [&[u64; R512_D]; 4],
    b: [&[u64; R512_D]; 4],
    bs: [&[u64; R512_D]; 4],
    out: &mut [u64; R512_D],
    plan: &IfmaNttPlan512,
) {
    unsafe {
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let po = out.as_mut_ptr();
        for j in 0..64usize {
            let off = j * 8;
            let mut acc = ifma_shoup_mul_x8(
                _mm512_loadu_si512(a[0].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(b[0].as_ptr().add(off) as *const __m512i),
                _mm512_loadu_si512(bs[0].as_ptr().add(off) as *const __m512i),
                p_neg52,
                mask52,
                zero,
            );
            for q in 1..4usize {
                let t = ifma_shoup_mul_x8(
                    _mm512_loadu_si512(a[q].as_ptr().add(off) as *const __m512i),
                    _mm512_loadu_si512(b[q].as_ptr().add(off) as *const __m512i),
                    _mm512_loadu_si512(bs[q].as_ptr().add(off) as *const __m512i),
                    p_neg52,
                    mask52,
                    zero,
                );
                let s = _mm512_add_epi64(acc, t);
                acc = _mm512_min_epu64(s, _mm512_sub_epi64(s, two_p));
            }
            _mm512_storeu_si512(po.add(off) as *mut __m512i, acc);
        }
    }
}

/// 8-wide AVX-512IFMA general Crandall `p = 2^50 - 16383` pointwise multiply `a[k] * b[k] mod p`
/// (`a[k], b[k] < 2*p < 2^51`, canonical output in `[0, p)`).
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt512_mul_general_avx512(
    a: &[u64; R512_D],
    b: &[u64; R512_D],
    out: &mut [u64; R512_D],
    plan: &IfmaNttPlan512,
) {
    unsafe {
        const C: u64 = 16_383;
        let vp = _mm512_set1_epi64(plan.p as i64);
        let v_c = _mm512_set1_epi64(C as i64);
        let v_4c = _mm512_set1_epi64((4 * C) as i64);
        let mask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let po = out.as_mut_ptr();
        for j in 0..64usize {
            let off = j * 8;
            let va = _mm512_loadu_si512(pa.add(off) as *const __m512i);
            let vb = _mm512_loadu_si512(pb.add(off) as *const __m512i);
            let lo = _mm512_madd52lo_epu64(zero, va, vb);
            let hi = _mm512_madd52hi_epu64(zero, va, vb);
            // `lo + hi * 2^52 == (lo & MASK50) + (lo >> 50)*C + hi*(4*C) (mod p)`
            // All shifted factors are `< 2^32`, so 1-uop `vpmuludq` (`_mm512_mul_epu32`) is exact!
            let lo50 = _mm512_and_si512(lo, mask50);
            let lo_top = _mm512_mul_epu32(_mm512_srli_epi64(lo, 50), v_c);
            let m_lo = _mm512_madd52lo_epu64(zero, hi, v_4c);
            let m_hi = _mm512_mul_epu32(_mm512_madd52hi_epu64(zero, hi, v_4c), v_4c);
            let s = _mm512_add_epi64(_mm512_add_epi64(lo50, lo_top), _mm512_add_epi64(m_lo, m_hi));
            // `s < 6 * 2^50`, so 1 Crandall fold lands strictly in `[0, 2*p)`!
            let r = _mm512_add_epi64(
                _mm512_and_si512(s, mask50),
                _mm512_mul_epu32(_mm512_srli_epi64(s, 50), v_c),
            );
            let rc = _mm512_min_epu64(r, _mm512_sub_epi64(r, vp));
            _mm512_storeu_si512(po.add(off) as *mut __m512i, rc);
        }
    }
}
