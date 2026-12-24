//! Balanced base-2^8 gadget decomposition and negacyclic convolution helpers over `Q64Ext`.

use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{
    Q64_P, Q64Ext, Q64ExtAcc, R128_D, build_eq_table_q64_lsb, q_inv, q_mul, q_neg,
    q_to_centered_i64,
};
use talon_math::projections::kane_nelson::checked_l2_norm_sq_i64;

use crate::error::VerifyError;

/// Balanced base-2^8 gadget decomposition parameters (`ell_g = 8` digits cover all centered mod-`q` values).
pub const KR_GADGET_BITS: u32 = 8;
pub const KR_GADGET_BASE: i64 = 1i64 << KR_GADGET_BITS; // 256
pub const KR_GADGET_HALF: i64 = 1i64 << (KR_GADGET_BITS - 1); // 128
pub const KR_ELL_G: usize = 8;
pub const KR_LOG_ELL_G: usize = 3;

// =============================================================================
// 1. Gadget Decomposition & Helpers
// =============================================================================

/// Exact balanced base-$2^8$ decomposition of a residue `v in [0, q)`:
/// returns `d[0..8]` with `d[l] in [-128, 128]` such that `sum_{l=0}^7 256^l * d[l] == v (mod q)`.
#[inline(always)]
pub fn gadget_decompose_q64_b8(v: u64) -> [i64; KR_ELL_G] {
    let mut rem: i128 = q_to_centered_i64(v) as i128;
    let mut d = [0i64; KR_ELL_G];
    for l in 0..(KR_ELL_G - 1) {
        let r = (rem as u8) as i8 as i64;
        d[l] = r;
        rem = (rem - r as i128) >> 8;
    }
    d[KR_ELL_G - 1] = rem as i64;
    d
}

/// Balanced base-$2^8$ decomposition of a signed integer `v` into `ell` limbs (`1 <= ell <= 4`).
/// Guarantees `sum_{l=0}^{ell-1} 256^l * out[l] == v` over `Z`!
#[inline(always)]
pub fn decompose_i64_b8(v: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(ell >= 1 && out.len() >= ell);
    if ell == 1 {
        out[0] = v;
        return;
    }
    let mut rem = v as i128;
    for l in 0..(ell - 1) {
        let r = (rem as u8) as i8 as i64;
        out[l] = r;
        rem = (rem - r as i128) >> 8;
    }
    out[ell - 1] = rem as i64;
}

/// Powers `256^l` for `l = 0..8`.
pub(crate) const B8_POWS_U64: [u64; KR_ELL_G] = [
    1,
    1u64 << 8,
    1u64 << 16,
    1u64 << 24,
    1u64 << 32,
    1u64 << 40,
    1u64 << 48,
    1u64 << 56,
];

/// Constant 3-coordinate LSB gadget evaluation point `(r_0, r_1, r_2)` and scale factor `C`
/// such that for any base-`2^8` decomposed `F_q` polynomial `w[l * L + i] = d_l(f[i])` (`l = 0..8`):
/// `w~(r_poly || [r_0, r_1, r_2]) == C * f~(r_poly)`.
pub const fn gadget_b8_point_q64() -> ([Q64Ext; 3], Q64Ext) {
    let inv0 = q_inv((1u64 << 8) + 1);
    let inv1 = q_inv((1u64 << 16) + 1);
    let inv2 = q_inv((1u64 << 32) + 1);
    let r0 = Q64Ext::from_base(q_mul(1u64 << 8, inv0));
    let r1 = Q64Ext::from_base(q_mul(1u64 << 16, inv1));
    let r2 = Q64Ext::from_base(q_mul(1u64 << 32, inv2));
    let c = Q64Ext::from_base(q_mul(q_mul(inv0, inv1), inv2));
    ([r0, r1, r2], c)
}

/// Constant 4-coordinate LSB gadget evaluation point `(r_0, r_1, r_2, r_3)` and scale factor `C_ext`
/// such that for any base-`2^8` decomposed `F_{q^2}` polynomial `w[l * L + i]` (`l = 0..8` for `c0`,
/// `l = 8..16` for `c1`): `w~(r_poly || [r_0, r_1, r_2, r_3]) == C_ext * f~(r_poly)`.
pub const fn gadget_b8_point_ext2() -> ([Q64Ext; 4], Q64Ext) {
    let ([r0, r1, r2], c_base) = gadget_b8_point_q64();
    let r3 = Q64Ext {
        c0: 2,
        c1: q_neg(1),
    };
    let u_minus_1 = Q64Ext {
        c0: q_neg(1),
        c1: 1,
    };
    let c_ext = c_base.mul(u_minus_1);
    ([r0, r1, r2, r3], c_ext)
}

/// Decompose a base-field `F_q` polynomial of length `L` into `8 * L` signed bytes in `[-128, 128]`
/// laid out as limb-major `w[l * L + i] = d_l(f[i])` for `l = 0..8`.
pub fn decompose_q64_poly_b8(vals: &[u64]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; KR_ELL_G * len];
    if len >= 16_384 && num_threads() > 1 {
        let nt = num_threads();
        let ch = len.div_ceil(nt);
        let mut it = w.chunks_mut(len);
        let mut limb_iters: [std::slice::ChunksMut<'_, i64>; KR_ELL_G] =
            std::array::from_fn(|_| it.next().unwrap().chunks_mut(ch));
        par_scope(|s| {
            for v_ch in vals.chunks(ch) {
                let dsts: [&mut [i64]; KR_ELL_G] =
                    std::array::from_fn(|l| limb_iters[l].next().unwrap());
                s.spawn(move || {
                    for (i, &v) in v_ch.iter().enumerate() {
                        let ds = gadget_decompose_q64_b8(v);
                        for l in 0..KR_ELL_G {
                            dsts[l][i] = ds[l];
                        }
                    }
                });
            }
        });
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let ds = gadget_decompose_q64_b8(v);
            for l in 0..KR_ELL_G {
                w[l * len + i] = ds[l];
            }
        }
    }
    w
}

/// Decompose an `F_{q^2}` polynomial of length `L` into `16 * L` signed bytes in `[-128, 128]`
/// laid out as `w[l * L + i] = d_l(c0)` (`l = 0..8`) and `w[(8 + l) * L + i] = d_l(c1)`.
pub fn decompose_q64_ext_poly_b8(vals: &[Q64Ext]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; 2 * KR_ELL_G * len];
    if len >= 16_384 && num_threads() > 1 {
        let nt = num_threads();
        let ch = len.div_ceil(nt);
        let mut it = w.chunks_mut(len);
        let mut limb_iters: [std::slice::ChunksMut<'_, i64>; 2 * KR_ELL_G] =
            std::array::from_fn(|_| it.next().unwrap().chunks_mut(ch));
        par_scope(|s| {
            for v_ch in vals.chunks(ch) {
                let dsts: [&mut [i64]; 2 * KR_ELL_G] =
                    std::array::from_fn(|l| limb_iters[l].next().unwrap());
                s.spawn(move || {
                    for (i, &v) in v_ch.iter().enumerate() {
                        let d0 = gadget_decompose_q64_b8(v.c0);
                        let d1 = gadget_decompose_q64_b8(v.c1);
                        for l in 0..KR_ELL_G {
                            dsts[l][i] = d0[l];
                            dsts[KR_ELL_G + l][i] = d1[l];
                        }
                    }
                });
            }
        });
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let d0 = gadget_decompose_q64_b8(v.c0);
            let d1 = gadget_decompose_q64_b8(v.c1);
            for l in 0..KR_ELL_G {
                w[l * len + i] = d0[l];
                w[(KR_ELL_G + l) * len + i] = d1[l];
            }
        }
    }
    w
}

/// Prebuild doubled `[-b || +b]` arrays for zero-branch AVX-512 negacyclic `Q64Ext` convolution.
#[inline]
pub(crate) fn build_doubled_q64ext(b: &[Q64Ext]) -> ([u64; 2 * R128_D], [u64; 2 * R128_D]) {
    debug_assert_eq!(b.len(), R128_D);
    let mut c0 = [0u64; 2 * R128_D];
    let mut c1 = [0u64; 2 * R128_D];
    for i in 0..R128_D {
        let nb = b[i].neg();
        c0[i] = nb.c0;
        c1[i] = nb.c1;
        c0[R128_D + i] = b[i].c0;
        c1[R128_D + i] = b[i].c1;
    }
    (c0, c1)
}

/// Compute `<a * b mod (Y^128 + 1), target>` over `Q64Ext` using 8-wide AVX-512 when available.
#[inline]
pub(crate) fn negacyclic_conv_dot_q64ext(
    a: &[Q64Ext; R128_D],
    b: &[Q64Ext],
    b_ext_c0: &[u64; 2 * R128_D],
    b_ext_c1: &[u64; 2 * R128_D],
    target: &[Q64Ext; R128_D],
) -> Q64Ext {
    if let Some(avx) = talon_math::arch::avx512::Avx512Q64Token::try_new() {
        return avx.q64ext_negacyclic_conv_dot(a, b_ext_c0, b_ext_c1, target);
    }
    let _ = (b_ext_c0, b_ext_c1);
    let mut conv = [Q64ExtAcc::ZERO; R128_D];
    for shift in 0..R128_D {
        let av = a[shift];
        if av.is_zero() {
            continue;
        }
        let split = R128_D - shift;
        for c in 0..split {
            conv[c + shift].add_mul(av, b[c]);
        }
        let neg_av = av.neg();
        for c in split..R128_D {
            conv[c - split].add_mul(neg_av, b[c]);
        }
    }
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..R128_D {
        acc.add_mul(conv[i].finalize(), target[i]);
    }
    acc.finalize()
}

/// Evaluate `sum_{l=0}^{ell-1} eq(r_l, l) * 256^l` over `F_{q^2}`.
#[inline]
pub(crate) fn eval_gadget_weight_q64(r_l: &[Q64Ext], ell: usize) -> Q64Ext {
    if r_l.is_empty() {
        return Q64Ext::ONE;
    }
    let eq_l = build_eq_table_q64_lsb(r_l);
    let mut acc = Q64ExtAcc::ZERO;
    for l in 0..ell {
        acc.add_scaled_u64(eq_l[l], B8_POWS_U64[l]);
    }
    acc.finalize()
}

/// Evaluate `eq(r_high, idx)` where `r_high` is LSB-first bits of the block index `idx`.
#[inline]
pub(crate) fn eval_eq_bits_q64(r_high: &[Q64Ext], mut idx: usize) -> Q64Ext {
    let mut acc = Q64Ext::ONE;
    for &ri in r_high {
        let bit = idx & 1;
        idx >>= 1;
        acc = acc.mul(if bit == 1 { ri } else { Q64Ext::ONE.sub(ri) });
    }
    acc
}

/// Constant 1-coordinate LSB gadget evaluation point `r_0` and scale factor `C_16`
/// such that for any 2-limb base-`2^16` decomposed signed 32-bit polynomial `w[l * L + i] = d_l(f[i])`
/// (`l = 0..2`, `d_0 in [-32768, 32767]`, `d_1 in [-32768, 32768]`):
/// `w~(r_poly || [r_0]) == C_16 * f~(r_poly)`.
pub const fn gadget_b16_point_i32() -> (Q64Ext, Q64Ext) {
    let inv0 = q_inv((1u64 << 16) + 1);
    let r0 = Q64Ext::from_base(q_mul(1u64 << 16, inv0));
    let c = Q64Ext::from_base(inv0);
    (r0, c)
}

/// Decompose a signed 32-bit polynomial of length `L` into `2 * L` signed 16-bit limbs
/// (`d_0 in [-32768, 32767]`, `d_1 in [-32768, 32768]`) laid out limb-major
/// `w[l * L + i] = d_l(vals[i])` (`l = 0..2`), exact over `Z` for every `i32` (`d_0 + 2^16 d_1 == v`)!
///
/// Halves witness length and peak RAM relative to 4-byte decomposition while keeping Stage-0
/// flat Ajtai on the 2-prime AVX-512IFMA path (`stage1_ell_w = 4`, $\ge 128$-bit PQ Core-SVP).
pub fn decompose_i32_poly_b16(vals: &[i32]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; 2 * len];
    if len >= 16_384 && num_threads() > 1 {
        let (w0, w1) = w.split_at_mut(len);
        let nt = num_threads();
        let ch = len.div_ceil(nt);
        par_scope(|s| {
            for ((c0, c1), v_ch) in w0
                .chunks_mut(ch)
                .zip(w1.chunks_mut(ch))
                .zip(vals.chunks(ch))
            {
                s.spawn(move || {
                    for i in 0..v_ch.len() {
                        let rem = v_ch[i] as i64;
                        let d0 = (rem as u16) as i16 as i64;
                        c0[i] = d0;
                        c1[i] = (rem - d0) >> 16;
                    }
                });
            }
        });
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let rem = v as i64;
            let d0 = (rem as u16) as i16 as i64;
            w[i] = d0;
            w[len + i] = (rem - d0) >> 16;
        }
    }
    w
}

/// Constant 2-coordinate LSB gadget evaluation point `(r_0, r_1)` and scale factor `C_32`
/// such that for any 4-limb base-`2^8` decomposed signed 32-bit polynomial `w[l * L + i] = d_l(f[i])`
/// (`l = 0..4`): `w~(r_poly || [r_0, r_1]) == C_32 * f~(r_poly)`.
pub const fn gadget_b8_point_i32() -> ([Q64Ext; 2], Q64Ext) {
    let inv0 = q_inv((1u64 << 8) + 1);
    let inv1 = q_inv((1u64 << 16) + 1);
    let r0 = Q64Ext::from_base(q_mul(1u64 << 8, inv0));
    let r1 = Q64Ext::from_base(q_mul(1u64 << 16, inv1));
    let c = Q64Ext::from_base(q_mul(inv0, inv1));
    ([r0, r1], c)
}

/// Decompose a signed 32-bit polynomial of length `L` into `4 * L` signed bytes in `[-128, 128]`
/// laid out limb-major `w[l * L + i] = d_l(vals[i])` (`l = 0..4`), exact over `Z` for every `i32`!
///
/// Enables standalone 32-bit witnesses to run at `stage1_ell_w = 2` with >= 128-bit PQ MSIS
/// (matching `BaseFieldB8` in `jolt-kestrel` and eliminating `ell_w = 6` norm blowup).
pub fn decompose_i32_poly_b8(vals: &[i32]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; 4 * len];
    if len >= 16_384 && num_threads() > 1 {
        let (w0, rest) = w.split_at_mut(len);
        let (w1, rest) = rest.split_at_mut(len);
        let (w2, w3) = rest.split_at_mut(len);
        let nt = num_threads();
        let ch = len.div_ceil(nt);
        par_scope(|s| {
            for (((c0, c1), (c2, c3)), v_ch) in w0
                .chunks_mut(ch)
                .zip(w1.chunks_mut(ch))
                .zip(w2.chunks_mut(ch).zip(w3.chunks_mut(ch)))
                .zip(vals.chunks(ch))
            {
                s.spawn(move || {
                    for i in 0..v_ch.len() {
                        let mut rem = v_ch[i] as i64;
                        let r0 = (rem as u8) as i8 as i64;
                        c0[i] = r0;
                        rem = (rem - r0) >> 8;
                        let r1 = (rem as u8) as i8 as i64;
                        c1[i] = r1;
                        rem = (rem - r1) >> 8;
                        let r2 = (rem as u8) as i8 as i64;
                        c2[i] = r2;
                        c3[i] = (rem - r2) >> 8;
                    }
                });
            }
        });
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let mut rem = v as i64;
            let r0 = (rem as u8) as i8 as i64;
            w[i] = r0;
            rem = (rem - r0) >> 8;
            let r1 = (rem as u8) as i8 as i64;
            w[len + i] = r1;
            rem = (rem - r1) >> 8;
            let r2 = (rem as u8) as i8 as i64;
            w[2 * len + i] = r2;
            w[3 * len + i] = (rem - r2) >> 8;
        }
    }
    w
}

/// Reconstruct `w_folded = G_w(w_hat) = sum_{l=0}^{ell_w-1} 256^l * w_hat[l]` (`r_i * 128` scalars)
/// from limb-major `w_hat` using exact `i128` accumulation.
pub(crate) fn reconstruct_w_folded_b8(w_hat: &[i64], r_i: usize, ell_w: usize) -> Vec<i64> {
    let r_scalars = r_i * R128_D;
    debug_assert!((1..=KR_ELL_G).contains(&ell_w) && w_hat.len() >= ell_w * r_scalars);
    if ell_w == 1 {
        return w_hat[..r_scalars].to_vec();
    }
    let mut out = vec![0i64; r_scalars];
    for idx in 0..r_scalars {
        let mut acc = 0i128;
        for l in 0..ell_w {
            acc += (w_hat[l * r_scalars + idx] as i128) * (B8_POWS_U64[l] as i128);
        }
        out[idx] =
            i64::try_from(acc).expect("reconstruct_w_folded_b8: folded scalar overflowed i64");
    }
    out
}

/// Compute exact max absolute value `max_i |v[i]|`.
#[inline]
pub fn linf_norm_i64(v: &[i64]) -> u64 {
    let mut mx = 0u64;
    for &x in v {
        let a = x.unsigned_abs();
        if a > mx {
            mx = a;
        }
    }
    mx
}

/// Check `x` has strictly canonical coordinates `< Q64_P`.
#[inline]
pub(crate) fn is_canon_q64_ext(x: Q64Ext) -> bool {
    x.c0 < Q64_P && x.c1 < Q64_P
}

/// Strict checked `L_inf` + `L_2` verifier norm guard (`||v||_2 <= max_l2`, zero `u128` wraparound).
#[inline]
pub(crate) fn check_l2_and_linf_bound(
    v: &[i64],
    max_l2: u128,
    err: &'static str,
) -> Result<(), VerifyError> {
    if (linf_norm_i64(v) as u128) > max_l2 {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    let max_sq = max_l2
        .checked_mul(max_l2)
        .ok_or(VerifyError::NormBoundExceeded(err))?;
    let norm_sq = checked_l2_norm_sq_i64(v).ok_or(VerifyError::NormBoundExceeded(err))?;
    if norm_sq > max_sq {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    Ok(())
}

/// Strict checked `Bin1` verifier norm guard (`||y||_2^2 <= mult_num * beta^2`, zero `u128` wraparound).
#[inline]
pub(crate) fn check_bin1_norm(
    y: &[i64],
    beta: u128,
    mult_num: u128,
    err: &'static str,
) -> Result<(), VerifyError> {
    let max_sq = beta
        .checked_mul(beta)
        .and_then(|b2| b2.checked_mul(mult_num))
        .ok_or(VerifyError::NormBoundExceeded(err))?;
    let linf = linf_norm_i64(y) as u128;
    if linf.checked_mul(linf).is_none_or(|l2| l2 > max_sq) {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    let norm_sq = checked_l2_norm_sq_i64(y).ok_or(VerifyError::NormBoundExceeded(err))?;
    if norm_sq > max_sq {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    Ok(())
}
