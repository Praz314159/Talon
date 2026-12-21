//! 8-wide AVX-512 31-bit Montgomery `S648` NTT and MAC kernels.

use std::arch::x86_64::*;

use crate::ring::s648::{S648_D, S648_N81};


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

