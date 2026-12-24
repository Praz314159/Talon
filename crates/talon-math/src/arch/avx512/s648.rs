//! 8-wide AVX-512 31-bit Montgomery `S648` NTT and MAC kernels.

use std::arch::x86_64::*;

use super::dispatch::{S648MontParamsRef, S648NttPair, S648NttU64};
use super::ifma::{ifma_reduce_acc_x8, ifma_shoup_mul_x8};
use crate::field::q64::Q64Ext;
use crate::ring::ifma_ntt::ifma_p_to_centered_i64;
use crate::ring::s648::{
    Challenge162Signed, IfmaNttPlan648, S648_D, S648_N81, recombine_adjoint_6limbs,
};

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
        let sub_p = |a: u64, b: u64| -> u64 { if a >= b { a - b } else { a + p - b } };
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
        let sub_p = |a: u64, b: u64| -> u64 { if a >= b { a - b } else { a + p - b } };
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

/// Rank-2 (`kappa_S = 2`) chunked exact `A_1 * w_1` Montgomery dot product over `S_{648}`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn s648_mont_dot_ajtai_chunk_avx512(
    n0: S648MontParamsRef<'_>,
    n1: S648MontParamsRef<'_>,
    a_coeffs: &[[i16; S648_D]],
    w1: &[[i64; S648_D]],
    start: usize,
    end: usize,
) -> S648NttPair<2> {
    unsafe {
        let mut acc0 = [[_mm512_setzero_si512(); S648_N81]; 2];
        let mut acc1 = [[_mm512_setzero_si512(); S648_N81]; 2];
        for rho in start..end {
            let w0 = ntt648_fwd_i64_avx512(
                &w1[rho],
                n0.p,
                n0.pinv,
                n0.w6_m,
                n0.fwd_l1_m,
                n0.fwd_l2_m,
                n0.w3_m,
                n0.r3_fwd_a1_m,
                n0.r3_fwd_a2_m,
            );
            let w1n = ntt648_fwd_i64_avx512(
                &w1[rho],
                n1.p,
                n1.pinv,
                n1.w6_m,
                n1.fwd_l1_m,
                n1.fwd_l2_m,
                n1.w3_m,
                n1.r3_fwd_a1_m,
                n1.r3_fwd_a2_m,
            );
            for k in 0..2 {
                let a0 = ntt648_fwd_i16_avx512(
                    &a_coeffs[rho * 2 + k],
                    n0.p,
                    n0.pinv,
                    n0.w6_m,
                    n0.fwd_l1_m,
                    n0.fwd_l2_m,
                    n0.w3_m,
                    n0.r3_fwd_a1_m,
                    n0.r3_fwd_a2_m,
                );
                let a1 = ntt648_fwd_i16_avx512(
                    &a_coeffs[rho * 2 + k],
                    n1.p,
                    n1.pinv,
                    n1.w6_m,
                    n1.fwd_l1_m,
                    n1.fwd_l2_m,
                    n1.w3_m,
                    n1.r3_fwd_a1_m,
                    n1.r3_fwd_a2_m,
                );
                ntt648_mont_mac_avx512(&mut acc0[k], &a0, &w0, n0.p, n0.pinv);
                ntt648_mont_mac_avx512(&mut acc1[k], &a1, &w1n, n1.p, n1.pinv);
            }
        }
        let mut out0 = [[[0u64; 8]; S648_N81]; 2];
        let mut out1 = [[[0u64; 8]; S648_N81]; 2];
        for k in 0..2 {
            for i in 0..S648_N81 {
                _mm512_storeu_si512(out0[k][i].as_mut_ptr() as *mut __m512i, acc0[k][i]);
                _mm512_storeu_si512(out1[k][i].as_mut_ptr() as *mut __m512i, acc1[k][i]);
            }
        }
        (out0, out1)
    }
}

/// Rank-1 (`kappa_S = 1`) chunked exact `A_1 * w_1` Montgomery dot product over `S_{648}`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn s648_mont_dot_ajtai_rank1_chunk_avx512(
    n0: S648MontParamsRef<'_>,
    n1: S648MontParamsRef<'_>,
    a_coeffs: &[[i16; S648_D]],
    w1: &[[i64; S648_D]],
    start: usize,
    end: usize,
) -> (S648NttU64, S648NttU64) {
    unsafe {
        let mut acc0 = [_mm512_setzero_si512(); S648_N81];
        let mut acc1 = [_mm512_setzero_si512(); S648_N81];
        for rho in start..end {
            let w0 = ntt648_fwd_i64_avx512(
                &w1[rho],
                n0.p,
                n0.pinv,
                n0.w6_m,
                n0.fwd_l1_m,
                n0.fwd_l2_m,
                n0.w3_m,
                n0.r3_fwd_a1_m,
                n0.r3_fwd_a2_m,
            );
            let w1n = ntt648_fwd_i64_avx512(
                &w1[rho],
                n1.p,
                n1.pinv,
                n1.w6_m,
                n1.fwd_l1_m,
                n1.fwd_l2_m,
                n1.w3_m,
                n1.r3_fwd_a1_m,
                n1.r3_fwd_a2_m,
            );
            let a0 = ntt648_fwd_i16_avx512(
                &a_coeffs[rho],
                n0.p,
                n0.pinv,
                n0.w6_m,
                n0.fwd_l1_m,
                n0.fwd_l2_m,
                n0.w3_m,
                n0.r3_fwd_a1_m,
                n0.r3_fwd_a2_m,
            );
            let a1 = ntt648_fwd_i16_avx512(
                &a_coeffs[rho],
                n1.p,
                n1.pinv,
                n1.w6_m,
                n1.fwd_l1_m,
                n1.fwd_l2_m,
                n1.w3_m,
                n1.r3_fwd_a1_m,
                n1.r3_fwd_a2_m,
            );
            ntt648_mont_mac_avx512(&mut acc0, &a0, &w0, n0.p, n0.pinv);
            ntt648_mont_mac_avx512(&mut acc1, &a1, &w1n, n1.p, n1.pinv);
        }
        let mut out0 = [[0u64; 8]; S648_N81];
        let mut out1 = [[0u64; 8]; S648_N81];
        for i in 0..S648_N81 {
            _mm512_storeu_si512(out0[i].as_mut_ptr() as *mut __m512i, acc0[i]);
            _mm512_storeu_si512(out1[i].as_mut_ptr() as *mut __m512i, acc1[i]);
        }
        (out0, out1)
    }
}

/// `NC`-channel chunked exact `T_1 * c_1` Montgomery dot product over `S_{648}`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
pub unsafe fn s648_mont_dot_t_chunk_avx512<const NC: usize>(
    n0: S648MontParamsRef<'_>,
    n1: S648MontParamsRef<'_>,
    t_cols: &[[[i16; S648_D]; NC]],
    cs: &[Challenge162Signed],
    start: usize,
    end: usize,
) -> S648NttPair<NC> {
    unsafe {
        let mut acc0 = [[_mm512_setzero_si512(); S648_N81]; NC];
        let mut acc1 = [[_mm512_setzero_si512(); S648_N81]; NC];
        for j in start..end {
            let c_poly = cs[j].to_s648_i16();
            let c0 = ntt648_fwd_i16_avx512(
                &c_poly,
                n0.p,
                n0.pinv,
                n0.w6_m,
                n0.fwd_l1_m,
                n0.fwd_l2_m,
                n0.w3_m,
                n0.r3_fwd_a1_m,
                n0.r3_fwd_a2_m,
            );
            let c1 = ntt648_fwd_i16_avx512(
                &c_poly,
                n1.p,
                n1.pinv,
                n1.w6_m,
                n1.fwd_l1_m,
                n1.fwd_l2_m,
                n1.w3_m,
                n1.r3_fwd_a1_m,
                n1.r3_fwd_a2_m,
            );
            for ch in 0..NC {
                let t0 = ntt648_fwd_i16_avx512(
                    &t_cols[j][ch],
                    n0.p,
                    n0.pinv,
                    n0.w6_m,
                    n0.fwd_l1_m,
                    n0.fwd_l2_m,
                    n0.w3_m,
                    n0.r3_fwd_a1_m,
                    n0.r3_fwd_a2_m,
                );
                let t1 = ntt648_fwd_i16_avx512(
                    &t_cols[j][ch],
                    n1.p,
                    n1.pinv,
                    n1.w6_m,
                    n1.fwd_l1_m,
                    n1.fwd_l2_m,
                    n1.w3_m,
                    n1.r3_fwd_a1_m,
                    n1.r3_fwd_a2_m,
                );
                ntt648_mont_mac_avx512(&mut acc0[ch], &t0, &c0, n0.p, n0.pinv);
                ntt648_mont_mac_avx512(&mut acc1[ch], &t1, &c1, n1.p, n1.pinv);
            }
        }
        let mut out0 = [[[0u64; 8]; S648_N81]; NC];
        let mut out1 = [[[0u64; 8]; S648_N81]; NC];
        for ch in 0..NC {
            for i in 0..S648_N81 {
                _mm512_storeu_si512(out0[ch][i].as_mut_ptr() as *mut __m512i, acc0[ch][i]);
                _mm512_storeu_si512(out1[ch][i].as_mut_ptr() as *mut __m512i, acc1[ch][i]);
            }
        }
        (out0, out1)
    }
}

// =========================================================================
// 6. 8-wide 50-bit AVX-512IFMA (`vpmadd52`) 648-Point Cyclotomic NTT &
//    Exact Factor-Free S_{648} Trace-Adjoint (`p0 = 2^50 - 4287`)
// =========================================================================

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn ifma_mod_add_2p_x8(a: __m512i, b: __m512i, two_p: __m512i) -> __m512i {
    unsafe {
        let s = _mm512_add_epi64(a, b);
        _mm512_min_epu64(s, _mm512_sub_epi64(s, two_p))
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn ifma_mod_sub_2p_x8(a: __m512i, b: __m512i, two_p: __m512i) -> __m512i {
    unsafe {
        let d = _mm512_add_epi64(a, _mm512_sub_epi64(two_p, b));
        _mm512_min_epu64(d, _mm512_sub_epi64(d, two_p))
    }
}

/// In-register 8×8 `u64` ZMM transpose (24 register shuffles, zero memory traffic).
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn transpose_8x8_u64_avx512(r: [__m512i; 8]) -> [__m512i; 8] {
    unsafe {
        let t0 = _mm512_unpacklo_epi64(r[0], r[1]);
        let t1 = _mm512_unpackhi_epi64(r[0], r[1]);
        let t2 = _mm512_unpacklo_epi64(r[2], r[3]);
        let t3 = _mm512_unpackhi_epi64(r[2], r[3]);
        let t4 = _mm512_unpacklo_epi64(r[4], r[5]);
        let t5 = _mm512_unpackhi_epi64(r[4], r[5]);
        let t6 = _mm512_unpacklo_epi64(r[6], r[7]);
        let t7 = _mm512_unpackhi_epi64(r[6], r[7]);

        let s0 = _mm512_shuffle_i64x2(t0, t2, 0x88);
        let s1 = _mm512_shuffle_i64x2(t0, t2, 0xDD);
        let s2 = _mm512_shuffle_i64x2(t1, t3, 0x88);
        let s3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);
        let s4 = _mm512_shuffle_i64x2(t4, t6, 0x88);
        let s5 = _mm512_shuffle_i64x2(t4, t6, 0xDD);
        let s6 = _mm512_shuffle_i64x2(t5, t7, 0x88);
        let s7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);

        [
            _mm512_shuffle_i64x2(s0, s4, 0x88),
            _mm512_shuffle_i64x2(s2, s6, 0x88),
            _mm512_shuffle_i64x2(s1, s5, 0x88),
            _mm512_shuffle_i64x2(s3, s7, 0x88),
            _mm512_shuffle_i64x2(s0, s4, 0xDD),
            _mm512_shuffle_i64x2(s2, s6, 0xDD),
            _mm512_shuffle_i64x2(s1, s5, 0xDD),
            _mm512_shuffle_i64x2(s3, s7, 0xDD),
        ]
    }
}

/// Shared 8-wide AVX-512IFMA radix-3 forward NTT (`step = 27, 9, 3, 1`) on `buf: &mut [__m512i; 81]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
unsafe fn ifma_ntt648_radix3_fwd_reg_avx512(buf: &mut [__m512i; S648_N81], plan: &IfmaNttPlan648) {
    unsafe {
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let vw3 = _mm512_set1_epi64(plan.w3 as i64);
        let vw3_s = _mm512_set1_epi64(plan.w3_s as i64);

        let mut step = 27usize;
        for s in 0..4 {
            let n_blks = plan.r3_fwd_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let a1 = _mm512_loadu_si512(plan.r3_fwd_a1[s][blk].as_ptr() as *const __m512i);
                let a1_s = _mm512_loadu_si512(plan.r3_fwd_a1_s[s][blk].as_ptr() as *const __m512i);
                let a2 = _mm512_loadu_si512(plan.r3_fwd_a2[s][blk].as_ptr() as *const __m512i);
                let a2_s = _mm512_loadu_si512(plan.r3_fwd_a2_s[s][blk].as_ptr() as *const __m512i);
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    let x0 = *buf.get_unchecked(i0);
                    let t1 =
                        ifma_shoup_mul_x8(*buf.get_unchecked(i1), a1, a1_s, p_neg52, mask52, zero);
                    let t2 =
                        ifma_shoup_mul_x8(*buf.get_unchecked(i2), a2, a2_s, p_neg52, mask52, zero);
                    let sum12 = ifma_mod_add_2p_x8(t1, t2, two_p);
                    let y0 = ifma_mod_add_2p_x8(x0, sum12, two_p);
                    // diff12 = t1 + (2*p - t2) < 4*p < 2^52 -> feeds Shoup directly!
                    let diff12 = _mm512_add_epi64(t1, _mm512_sub_epi64(two_p, t2));
                    let d = ifma_shoup_mul_x8(diff12, vw3, vw3_s, p_neg52, mask52, zero);
                    let y1 = ifma_mod_add_2p_x8(ifma_mod_sub_2p_x8(x0, t2, two_p), d, two_p);
                    let y2 = ifma_mod_sub_2p_x8(ifma_mod_sub_2p_x8(x0, t1, two_p), d, two_p);
                    *buf.get_unchecked_mut(i0) = y0;
                    *buf.get_unchecked_mut(i1) = y1;
                    *buf.get_unchecked_mut(i2) = y2;
                }
            }
            step /= 3;
        }
    }
}

/// Vectorized 8-wide Levels 0–2 forward butterfly on 8 ZMMs `v[0..8]` (groups `k=0..8`),
/// returning 8 transposed output rows `[buf[i+0] .. buf[i+7]]`.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
unsafe fn ifma_ntt648_levels012_fwd_x8(
    v: [__m512i; 8],
    plan: &IfmaNttPlan648,
    two_p: __m512i,
    p_neg52: __m512i,
    mask52: __m512i,
    zero: __m512i,
) -> [__m512i; 8] {
    unsafe {
        let w6 = _mm512_set1_epi64(plan.w6 as i64);
        let w6_s = _mm512_set1_epi64(plan.w6_s as i64);
        let mut l0 = [zero; 8];
        for j in 0..4 {
            let a = v[j];
            let b = v[j + 4];
            let t = ifma_shoup_mul_x8(b, w6, w6_s, p_neg52, mask52, zero);
            l0[j] = ifma_mod_add_2p_x8(a, t, two_p);
            l0[j + 4] = ifma_mod_sub_2p_x8(ifma_mod_add_2p_x8(a, b, two_p), t, two_p);
        }
        let mut l1 = [zero; 8];
        for blk in 0..2 {
            let z = _mm512_set1_epi64(plan.fwd_l1[blk] as i64);
            let zs = _mm512_set1_epi64(plan.fwd_l1_s[blk] as i64);
            let base = blk * 4;
            for j in 0..2 {
                let a = l0[base + j];
                let b = l0[base + j + 2];
                let t = ifma_shoup_mul_x8(b, z, zs, p_neg52, mask52, zero);
                l1[base + j] = ifma_mod_add_2p_x8(a, t, two_p);
                l1[base + j + 2] = ifma_mod_sub_2p_x8(a, t, two_p);
            }
        }
        let mut l2 = [zero; 8];
        for blk in 0..4 {
            let z = _mm512_set1_epi64(plan.fwd_l2[blk] as i64);
            let zs = _mm512_set1_epi64(plan.fwd_l2_s[blk] as i64);
            let base = blk * 2;
            let a = l1[base];
            let b = l1[base + 1];
            let t = ifma_shoup_mul_x8(b, z, zs, p_neg52, mask52, zero);
            l2[base] = ifma_mod_add_2p_x8(a, t, two_p);
            l2[base + 1] = ifma_mod_sub_2p_x8(a, t, two_p);
        }
        transpose_8x8_u64_avx512(l2)
    }
}

/// 100% vectorized 8-wide AVX-512IFMA forward 648-pt NTT on canonical `u64` inputs in `[0, p)`.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt648_fwd_u64_avx512(
    coeffs: &[u64; S648_D],
    plan: &IfmaNttPlan648,
    out: &mut [[u64; 8]; S648_N81],
) {
    unsafe {
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let cp = coeffs.as_ptr();
        let mut buf = [zero; S648_N81];

        for blk in 0..10usize {
            let i = blk * 8;
            let mut v = [zero; 8];
            for k in 0..8 {
                v[k] = _mm512_loadu_si512(cp.add(i + S648_N81 * k) as *const __m512i);
            }
            let rows = ifma_ntt648_levels012_fwd_x8(v, plan, two_p, p_neg52, mask52, zero);
            for r in 0..8 {
                *buf.get_unchecked_mut(i + r) = rows[r];
            }
        }
        // Final row `i = 80` (broadcast into lane 0 of 8 ZMMs and extract `rows[0]`)
        {
            let mut v = [zero; 8];
            for k in 0..8 {
                v[k] = _mm512_set1_epi64(coeffs[80 + S648_N81 * k] as i64);
            }
            let rows = ifma_ntt648_levels012_fwd_x8(v, plan, two_p, p_neg52, mask52, zero);
            buf[80] = rows[0];
        }
        ifma_ntt648_radix3_fwd_reg_avx512(&mut buf, plan);
        for i in 0..S648_N81 {
            _mm512_storeu_si512(out[i].as_mut_ptr() as *mut __m512i, buf[i]);
        }
    }
}

/// 100% vectorized 8-wide AVX-512IFMA forward 648-pt NTT directly on `i16` coefficients!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt648_fwd_i16_avx512(
    coeffs: &[i16; S648_D],
    plan: &IfmaNttPlan648,
    out: &mut [[u64; 8]; S648_N81],
) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let cp = coeffs.as_ptr();
        let mut buf = [zero; S648_N81];

        for blk in 0..10usize {
            let i = blk * 8;
            let mut v = [zero; 8];
            for k in 0..8 {
                let raw = _mm_loadu_si128(cp.add(i + S648_N81 * k) as *const __m128i);
                let s = _mm512_cvtepi16_epi64(raw);
                let neg = _mm512_cmplt_epi64_mask(s, zero);
                v[k] = _mm512_mask_add_epi64(s, neg, s, vp);
            }
            let rows = ifma_ntt648_levels012_fwd_x8(v, plan, two_p, p_neg52, mask52, zero);
            for r in 0..8 {
                *buf.get_unchecked_mut(i + r) = rows[r];
            }
        }
        {
            let mut v = [zero; 8];
            for k in 0..8 {
                let c = coeffs[80 + S648_N81 * k] as i64;
                let u = if c >= 0 {
                    c as u64
                } else {
                    (c + plan.p as i64) as u64
                };
                v[k] = _mm512_set1_epi64(u as i64);
            }
            let rows = ifma_ntt648_levels012_fwd_x8(v, plan, two_p, p_neg52, mask52, zero);
            buf[80] = rows[0];
        }
        ifma_ntt648_radix3_fwd_reg_avx512(&mut buf, plan);
        for i in 0..S648_N81 {
            _mm512_storeu_si512(out[i].as_mut_ptr() as *mut __m512i, buf[i]);
        }
    }
}

/// 100% vectorized 8-wide AVX-512IFMA inverse 648-pt NTT (`[0, 2*p) -> canonical [0, p)`).
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_ntt648_inv_u64_avx512(
    ntt: &[[u64; 8]; S648_N81],
    plan: &IfmaNttPlan648,
    out: &mut [u64; S648_D],
) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let two_p = _mm512_set1_epi64((plan.p << 1) as i64);
        let p_neg52 = _mm512_set1_epi64(plan.p_neg52 as i64);
        let mask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        let vw3 = _mm512_set1_epi64(plan.w3 as i64);
        let vw3_s = _mm512_set1_epi64(plan.w3_s as i64);

        let mut buf = [zero; S648_N81];
        for i in 0..S648_N81 {
            buf[i] = _mm512_loadu_si512(ntt[i].as_ptr() as *const __m512i);
        }

        let mut step = 1usize;
        for s in (0..4).rev() {
            let n_blks = plan.r3_inv_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let ia1 = _mm512_loadu_si512(plan.r3_inv_a1[s][blk].as_ptr() as *const __m512i);
                let ia1_s = _mm512_loadu_si512(plan.r3_inv_a1_s[s][blk].as_ptr() as *const __m512i);
                let ia2 = _mm512_loadu_si512(plan.r3_inv_a2[s][blk].as_ptr() as *const __m512i);
                let ia2_s = _mm512_loadu_si512(plan.r3_inv_a2_s[s][blk].as_ptr() as *const __m512i);
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    let y0 = *buf.get_unchecked(i0);
                    let y1 = *buf.get_unchecked(i1);
                    let y2 = *buf.get_unchecked(i2);
                    let diff12 = _mm512_add_epi64(y1, _mm512_sub_epi64(two_p, y2));
                    let d = ifma_shoup_mul_x8(diff12, vw3, vw3_s, p_neg52, mask52, zero);
                    *buf.get_unchecked_mut(i0) =
                        ifma_mod_add_2p_x8(y0, ifma_mod_add_2p_x8(y1, y2, two_p), two_p);
                    let u1 = _mm512_add_epi64(
                        ifma_mod_sub_2p_x8(y0, y1, two_p),
                        _mm512_sub_epi64(two_p, d),
                    );
                    let u2 = _mm512_add_epi64(ifma_mod_sub_2p_x8(y0, y2, two_p), d);
                    *buf.get_unchecked_mut(i1) =
                        ifma_shoup_mul_x8(u1, ia1, ia1_s, p_neg52, mask52, zero);
                    *buf.get_unchecked_mut(i2) =
                        ifma_shoup_mul_x8(u2, ia2, ia2_s, p_neg52, mask52, zero);
                }
            }
            step *= 3;
        }

        let w6 = _mm512_set1_epi64(plan.w6 as i64);
        let w6_s = _mm512_set1_epi64(plan.w6_s as i64);
        let inv_f1 = _mm512_set1_epi64(plan.inv_2w6m1_324 as i64);
        let inv_f1_s = _mm512_set1_epi64(plan.inv_2w6m1_324_s as i64);
        let inv324 = _mm512_set1_epi64(plan.inv324 as i64);
        let inv324_s = _mm512_set1_epi64(plan.inv324_s as i64);

        macro_rules! inv_levels_x8 {
            ($rows:expr) => {{
                let arr = transpose_8x8_u64_avx512($rows);
                let mut l1 = [zero; 8];
                for blk in 0..4 {
                    let iz = _mm512_set1_epi64(plan.inv_l2[blk] as i64);
                    let izs = _mm512_set1_epi64(plan.inv_l2_s[blk] as i64);
                    let base = blk * 2;
                    let u = arr[base];
                    let v = arr[base + 1];
                    l1[base] = ifma_mod_add_2p_x8(u, v, two_p);
                    let diff = _mm512_add_epi64(u, _mm512_sub_epi64(two_p, v));
                    l1[base + 1] = ifma_shoup_mul_x8(diff, iz, izs, p_neg52, mask52, zero);
                }
                let mut l0 = [zero; 8];
                for blk in 0..2 {
                    let iz = _mm512_set1_epi64(plan.inv_l1[blk] as i64);
                    let izs = _mm512_set1_epi64(plan.inv_l1_s[blk] as i64);
                    let base = blk * 4;
                    for j in 0..2 {
                        let u = l1[base + j];
                        let v = l1[base + j + 2];
                        l0[base + j] = ifma_mod_add_2p_x8(u, v, two_p);
                        let diff = _mm512_add_epi64(u, _mm512_sub_epi64(two_p, v));
                        l0[base + j + 2] = ifma_shoup_mul_x8(diff, iz, izs, p_neg52, mask52, zero);
                    }
                }
                let mut res = [zero; 8];
                for j in 0..4 {
                    let gp = l0[j];
                    let gm = l0[j + 4];
                    let diff = _mm512_add_epi64(gp, _mm512_sub_epi64(two_p, gm));
                    let f1 = ifma_shoup_mul_x8(diff, inv_f1, inv_f1_s, p_neg52, mask52, zero);
                    let gp_s = ifma_shoup_mul_x8(gp, inv324, inv324_s, p_neg52, mask52, zero);
                    let w6_f1 = ifma_shoup_mul_x8(f1, w6, w6_s, p_neg52, mask52, zero);
                    let r0 = ifma_mod_sub_2p_x8(gp_s, w6_f1, two_p);
                    res[j] = _mm512_min_epu64(r0, _mm512_sub_epi64(r0, vp));
                    res[j + 4] = _mm512_min_epu64(f1, _mm512_sub_epi64(f1, vp));
                }
                res
            }};
        }

        let op = out.as_mut_ptr();
        for blk in 0..10usize {
            let i = blk * 8;
            let rows = [
                buf[i],
                buf[i + 1],
                buf[i + 2],
                buf[i + 3],
                buf[i + 4],
                buf[i + 5],
                buf[i + 6],
                buf[i + 7],
            ];
            let res = inv_levels_x8!(rows);
            for k in 0..8 {
                _mm512_storeu_si512(op.add(i + S648_N81 * k) as *mut __m512i, res[k]);
            }
        }
        // Final row `i = 80`
        {
            let rows = [buf[80], zero, zero, zero, zero, zero, zero, zero];
            let res = inv_levels_x8!(rows);
            let mut tmp = [0u64; 8];
            for k in 0..8 {
                _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, res[k]);
                out[80 + S648_N81 * k] = tmp[0];
            }
        }
    }
}

/// Fused AVX-512IFMA 6-limb exact $S_{648}$ trace-adjoint evaluation across `n_ch` channels for one row `rho`!
/// Replaces 2048-pt Goldilocks `GlNtt2048`: zero intermediate reductions across channels, 648-pt IFMA NTT!
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_s648_adjoint_row_q64_avx512(
    plan: &IfmaNttPlan648,
    u_ntts: &[[[[u64; 8]; S648_N81]; 6]],
    a_polys: &[&[i16; S648_D]],
    out: &mut [Q64Ext; S648_D],
) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let vc = _mm512_set1_epi64(plan.c as i64);
        let v4c = _mm512_set1_epi64((4 * plan.c) as i64);
        let v16c2 = _mm512_set1_epi64((16 * plan.c * plan.c) as i64);
        let vmask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let vmask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();

        let mut acc_lo = [[zero; S648_N81]; 6];
        let mut acc_hi = [[zero; S648_N81]; 6];
        let mut a_ntt = [[0u64; 8]; S648_N81];

        for (u_ch, a_poly) in u_ntts.iter().zip(a_polys.iter()) {
            ifma_ntt648_fwd_i16_avx512(a_poly, plan, &mut a_ntt);
            for i in 0..S648_N81 {
                let va = _mm512_loadu_si512(a_ntt[i].as_ptr() as *const __m512i);
                for limb in 0..6 {
                    let vu = _mm512_loadu_si512(u_ch[limb][i].as_ptr() as *const __m512i);
                    acc_lo[limb][i] = _mm512_madd52lo_epu64(acc_lo[limb][i], va, vu);
                    acc_hi[limb][i] = _mm512_madd52hi_epu64(acc_hi[limb][i], va, vu);
                }
            }
        }

        let mut z_centered = [[0i64; S648_D]; 6];
        let mut red_ntt = [[0u64; 8]; S648_N81];
        let mut z_u = [0u64; S648_D];
        for limb in 0..6 {
            for i in 0..S648_N81 {
                let r = ifma_reduce_acc_x8(
                    acc_lo[limb][i],
                    acc_hi[limb][i],
                    vp,
                    vc,
                    v4c,
                    v16c2,
                    vmask50,
                    vmask52,
                    zero,
                );
                _mm512_storeu_si512(red_ntt[i].as_mut_ptr() as *mut __m512i, r);
            }
            ifma_ntt648_inv_u64_avx512(&red_ntt, plan, &mut z_u);
            for j in 0..S648_D {
                z_centered[limb][j] = ifma_p_to_centered_i64(z_u[j], plan.p);
            }
        }
        *out = recombine_adjoint_6limbs(&z_centered);
    }
}

/// 8-wide AVX-512IFMA deferred MAC across all `81 × 8` `S_{648}` NTT slots (`acc_lo/hi += a * b`).
#[target_feature(enable = "avx512f,avx512ifma,avx512vl")]
pub unsafe fn ifma_s648_mac_deferred_avx512(
    acc_lo: &mut [[u64; 8]; S648_N81],
    acc_hi: &mut [[u64; 8]; S648_N81],
    a: &[[u64; 8]; S648_N81],
    b: &[[u64; 8]; S648_N81],
) {
    unsafe {
        for i in 0..S648_N81 {
            let va = _mm512_loadu_si512(a[i].as_ptr() as *const __m512i);
            let vb = _mm512_loadu_si512(b[i].as_ptr() as *const __m512i);
            let vlo = _mm512_loadu_si512(acc_lo[i].as_ptr() as *const __m512i);
            let vhi = _mm512_loadu_si512(acc_hi[i].as_ptr() as *const __m512i);
            _mm512_storeu_si512(
                acc_lo[i].as_mut_ptr() as *mut __m512i,
                _mm512_madd52lo_epu64(vlo, va, vb),
            );
            _mm512_storeu_si512(
                acc_hi[i].as_mut_ptr() as *mut __m512i,
                _mm512_madd52hi_epu64(vhi, va, vb),
            );
        }
    }
}

/// 8-wide AVX-512IFMA Crandall-50 accumulator reduction across all `81 × 8` `S_{648}` NTT slots.
#[target_feature(enable = "avx512f,avx512dq,avx512ifma,avx512vl")]
pub unsafe fn ifma_s648_reduce_acc_avx512(
    acc_lo: &[[u64; 8]; S648_N81],
    acc_hi: &[[u64; 8]; S648_N81],
    plan: &IfmaNttPlan648,
    out: &mut [[u64; 8]; S648_N81],
) {
    unsafe {
        let vp = _mm512_set1_epi64(plan.p as i64);
        let vc = _mm512_set1_epi64(plan.c as i64);
        let v4c = _mm512_set1_epi64((4 * plan.c) as i64);
        let v16c2 = _mm512_set1_epi64((16 * plan.c * plan.c) as i64);
        let vmask50 = _mm512_set1_epi64(((1u64 << 50) - 1) as i64);
        let vmask52 = _mm512_set1_epi64(((1u64 << 52) - 1) as i64);
        let zero = _mm512_setzero_si512();
        for i in 0..S648_N81 {
            let vlo = _mm512_loadu_si512(acc_lo[i].as_ptr() as *const __m512i);
            let vhi = _mm512_loadu_si512(acc_hi[i].as_ptr() as *const __m512i);
            let r = ifma_reduce_acc_x8(vlo, vhi, vp, vc, v4c, v16c2, vmask50, vmask52, zero);
            _mm512_storeu_si512(out[i].as_mut_ptr() as *mut __m512i, r);
        }
    }
}
