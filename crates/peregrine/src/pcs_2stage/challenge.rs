#![allow(dead_code)]
//! Jointly irreducible Goldilocks ring arithmetic (`f_64`, `g_32`) and `GlRingChallenge64` / `GlRingChallenge32`.

use super::{
    GADGET_BASE, GADGET_HALF, KESTREL_D, KESTREL_ELL, NTT_64, TAIL_D,
};
use talon_math::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    gl_add, gl_from_i64, gl_mul, gl_sub, Gl2, Gl2Acc, GlNttPlan, GOLDILOCKS_P,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::transcript::{FastPrng, Transcript};


// =============================================================================
// Ring Arithmetic: f_64(Y) = Y^64 + Y^11 + Y^9 - Y^2 + 1  &  g_32(Y) = Y^32 + Y^13 - Y^11 + Y + 1
// =============================================================================

#[inline]
pub(crate) fn reduce_mod_f64_i64(w: &mut [i64; 128]) {
    for i in (KESTREL_D..2 * KESTREL_D - 1).rev() {
        let v = w[i];
        if v != 0 {
            let s = i - KESTREL_D;
            w[s + 11] -= v;
            w[s + 9] -= v;
            w[s + 2] += v;
            w[s] -= v;
        }
    }
}

#[inline]
pub(crate) fn reduce_mod_f64_gl(w: &mut [u64; 128]) {
    for i in (KESTREL_D..2 * KESTREL_D - 1).rev() {
        let v = w[i];
        if v != 0 {
            let s = i - KESTREL_D;
            w[s + 11] = gl_sub(w[s + 11], v);
            w[s + 9] = gl_sub(w[s + 9], v);
            w[s + 2] = gl_add(w[s + 2], v);
            w[s] = gl_sub(w[s], v);
        }
    }
}

#[inline]
pub(crate) fn reduce_mod_f64_adjoint_gl2(alpha: &[Gl2], out: &mut [Gl2; 128]) {
    debug_assert_eq!(alpha.len(), KESTREL_D);
    out[..KESTREL_D].copy_from_slice(alpha);
    for i in KESTREL_D..2 * KESTREL_D - 1 {
        let s = i - KESTREL_D;
        out[i] = out[s + 2].sub(out[s]).sub(out[s + 9]).sub(out[s + 11]);
    }
    out[2 * KESTREL_D - 1] = Gl2::ZERO;
}

#[inline]
pub(crate) fn reduce_mod_f64_adjoint_ext(alpha: &[ExtElem], fp0: ExtFieldParams, out: &mut [ExtElem; 128]) {
    debug_assert_eq!(alpha.len(), KESTREL_D);
    out[..KESTREL_D].copy_from_slice(alpha);
    for i in KESTREL_D..2 * KESTREL_D - 1 {
        let s = i - KESTREL_D;
        out[i] = out[s + 2]
            .sub(out[s], fp0)
            .sub(out[s + 9], fp0)
            .sub(out[s + 11], fp0);
    }
    out[2 * KESTREL_D - 1] = ExtElem::ZERO;
}

#[inline]
pub(crate) fn reduce_mod_g32_i64(w: &mut [i64; 64]) {
    for i in (TAIL_D..2 * TAIL_D - 1).rev() {
        let v = w[i];
        if v != 0 {
            let s = i - TAIL_D;
            w[s + 13] -= v;
            w[s + 11] += v;
            w[s + 1] -= v;
            w[s] -= v;
        }
    }
}

#[inline]
pub(crate) fn reduce_mod_g32_gl(w: &mut [u64; 64]) {
    for i in (TAIL_D..2 * TAIL_D - 1).rev() {
        let v = w[i];
        if v != 0 {
            let s = i - TAIL_D;
            w[s + 13] = gl_sub(w[s + 13], v);
            w[s + 11] = gl_add(w[s + 11], v);
            w[s + 1] = gl_sub(w[s + 1], v);
            w[s] = gl_sub(w[s], v);
        }
    }
}

#[inline]
pub(crate) fn reduce_mod_g32_adjoint_gl2(alpha: &[Gl2], out: &mut [Gl2; 64]) {
    debug_assert_eq!(alpha.len(), TAIL_D);
    out[..TAIL_D].copy_from_slice(alpha);
    for i in TAIL_D..2 * TAIL_D - 1 {
        let s = i - TAIL_D;
        out[i] = out[s + 11].sub(out[s + 13]).sub(out[s + 1]).sub(out[s]);
    }
    out[2 * TAIL_D - 1] = Gl2::ZERO;
}

#[inline]
pub(crate) fn gadget_decompose_u64(v: u64) -> [i64; KESTREL_ELL] {
    let mut rem: i128 = if v > GOLDILOCKS_P / 2 {
        (v as i128) - (GOLDILOCKS_P as i128)
    } else {
        v as i128
    };
    let mut d = [0i64; KESTREL_ELL];
    for l in 0..(KESTREL_ELL - 1) {
        let q = (rem + GADGET_HALF as i128).div_euclid(GADGET_BASE as i128);
        let r = rem - q * (GADGET_BASE as i128);
        d[l] = r as i64;
        rem = q;
    }
    d[KESTREL_ELL - 1] = rem as i64;
    d
}

#[inline]
pub(crate) fn center_12289(v: u32) -> i64 {
    if v > 6144 {
        v as i64 - 12289
    } else {
        v as i64
    }
}

#[inline]
pub(crate) fn ext_basis_elem(d: usize) -> ExtElem {
    let mut e = ExtElem::ZERO;
    e.c[d] = 1;
    e
}

#[inline]
pub(crate) fn zero_pad_factor_gl2(bits: &[Gl2]) -> Gl2 {
    let mut acc = Gl2::ONE;
    for &b in bits {
        acc = acc.mul(Gl2::ONE.sub(b));
    }
    acc
}

#[inline]
pub(crate) fn zero_pad_factor_ext(bits: &[ExtElem], fp0: ExtFieldParams) -> ExtElem {
    let mut acc = ExtElem::one();
    for &b in bits {
        acc = acc.mul(ExtElem::one().sub(b, fp0), fp0);
    }
    acc
}

pub(crate) const GADGET_POWS: [u64; KESTREL_ELL] = [1, 1u64 << 16, 1u64 << 32, 1u64 << 48];

// =============================================================================
// Ring Challenges (`d = 64` for Stage 1 & 2, `d = 32` for Tail!)
// =============================================================================

#[derive(Clone, Debug)]
pub struct GlRingChallenge64 {
    pub coeffs: [i8; KESTREL_D],
}

impl GlRingChallenge64 {
    pub fn sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Self> {
        let seed = tr.challenge_seed(label);
        let limit = (u64::MAX / 5) * 5;
        (0..count)
            .map(|i| {
                let mut prng = FastPrng::from_seed(&seed, 0xC4A2_0000 + i as u64);
                let mut coeffs = [0i8; KESTREL_D];
                for j in 0..KESTREL_D {
                    let v = loop {
                        let r = prng.next_u64();
                        if r < limit {
                            break (r % 5) as i8 - 2;
                        }
                    };
                    coeffs[j] = v;
                }
                Self { coeffs }
            })
            .collect()
    }
}

/// 128-bit `d = 32` ring challenge over irreducible `g_32(Y)`:
/// `20` coords uniform in `[-8..8]` and `12` coords uniform in `[-7..7]` (`17^20 * 15^12 ~ 2^128.65 > 2^128`!).
#[derive(Clone, Debug)]
pub struct GlRingChallenge32 {
    pub coeffs: [i8; TAIL_D],
    pub ntt0_64: [u32; NTT_64],
    pub ntt1_64: [u64; NTT_64],
}

impl GlRingChallenge32 {
    pub fn sample(tr: &mut Transcript, label: &[u8], ntt0_64: &NttPlan, ntt1_64: &GlNttPlan) -> Self {
        let seed = tr.challenge_seed(label);
        let fp0 = ExtFieldParams::F_12289;
        let mut prng = FastPrng::from_seed(&seed, 0xC321_32F1);
        let mut coeffs = [0i8; TAIL_D];
        let mut b0 = [0i32; NTT_64];
        let mut b1 = [0u64; NTT_64];
        let lim17 = (u64::MAX / 17) * 17;
        let lim15 = (u64::MAX / 15) * 15;
        for i in 0..TAIL_D {
            let v = if i < 20 {
                loop {
                    let r = prng.next_u64();
                    if r < lim17 {
                        break (r % 17) as i8 - 8;
                    }
                }
            } else {
                loop {
                    let r = prng.next_u64();
                    if r < lim15 {
                        break (r % 15) as i8 - 7;
                    }
                }
            };
            coeffs[i] = v;
            b0[i] = if v >= 0 { v as i32 } else { 12289 + v as i32 };
            b1[i] = gl_from_i64(v as i64);
        }
        ntt0_64.forward(&mut b0);
        ntt1_64.forward(&mut b1);
        let mut ntt0 = [0u32; NTT_64];
        for s in 0..NTT_64 {
            ntt0[s] = fp0.reduce_i64(b0[s] as i64);
        }
        Self {
            coeffs,
            ntt0_64: ntt0,
            ntt1_64: b1,
        }
    }
}

pub(crate) fn ring_mul_ext_p0_32(
    c_ntt0: &[u32; NTT_64],
    u: &[ExtElem],
    ntt0: &NttPlan,
    fp0: ExtFieldParams,
) -> Vec<ExtElem> {
    debug_assert_eq!(u.len(), TAIL_D);
    let mut out = vec![ExtElem::ZERO; TAIL_D];
    let mut buf = [0i32; NTT_64];
    let mut tmp = [0i64; NTT_64];
    for d in 0..fp0.deg {
        for j in 0..TAIL_D {
            buf[j] = u[j].c[d] as i32;
        }
        for j in TAIL_D..NTT_64 {
            buf[j] = 0;
        }
        ntt0.forward(&mut buf);
        for s in 0..NTT_64 {
            let bs = fp0.reduce_i64(buf[s] as i64) as u64;
            buf[s] = ((bs * c_ntt0[s] as u64) % 12289) as i32;
        }
        ntt0.inverse(&mut buf);
        for j in 0..NTT_64 {
            tmp[j] = fp0.reduce_i64(buf[j] as i64) as i64;
        }
        reduce_mod_g32_i64(&mut tmp);
        for j in 0..TAIL_D {
            out[j].c[d] = fp0.reduce_i64(tmp[j]);
        }
    }
    out
}

pub(crate) fn ring_mul_gl2_32(c_ntt1: &[u64; NTT_64], u: &[Gl2], ntt1: &GlNttPlan) -> Vec<Gl2> {
    debug_assert_eq!(u.len(), TAIL_D);
    let mut b0 = [0u64; NTT_64];
    let mut b1 = [0u64; NTT_64];
    for j in 0..TAIL_D {
        b0[j] = u[j].c0;
        b1[j] = u[j].c1;
    }
    ntt1.forward(&mut b0);
    ntt1.forward(&mut b1);
    for s in 0..NTT_64 {
        b0[s] = gl_mul(b0[s], c_ntt1[s]);
        b1[s] = gl_mul(b1[s], c_ntt1[s]);
    }
    ntt1.inverse(&mut b0);
    ntt1.inverse(&mut b1);
    reduce_mod_g32_gl(&mut b0);
    reduce_mod_g32_gl(&mut b1);
    (0..TAIL_D).map(|j| Gl2 { c0: b0[j], c1: b1[j] }).collect()
}

#[inline]
pub(crate) fn ring_mul_adjoint_small_gl2_64(coeffs: &[i8; KESTREL_D], alpha: &[Gl2]) -> [Gl2; KESTREL_D] {
    let mut w = [Gl2::ZERO; 128];
    reduce_mod_f64_adjoint_gl2(alpha, &mut w);
    let mut out = [Gl2::ZERO; KESTREL_D];
    for j in 0..KESTREL_D {
        let mut acc = Gl2Acc::ZERO;
        for k in 0..KESTREL_D {
            let ck = coeffs[k];
            if ck != 0 {
                acc.add_scaled_i64(w[j + k], ck as i64);
            }
        }
        out[j] = acc.finalize();
    }
    out
}

#[inline]
pub(crate) fn ring_mul_adjoint_gl2_poly_64(c_bar: &[Gl2; KESTREL_D], alpha: &[Gl2]) -> [Gl2; KESTREL_D] {
    let mut w = [Gl2::ZERO; 128];
    reduce_mod_f64_adjoint_gl2(alpha, &mut w);
    let mut out = [Gl2::ZERO; KESTREL_D];
    for j in 0..KESTREL_D {
        let mut acc = Gl2Acc::ZERO;
        for k in 0..KESTREL_D {
            acc.add_assign(c_bar[k].mul(w[j + k]));
        }
        out[j] = acc.finalize();
    }
    out
}

#[inline]
pub(crate) fn ring_mul_adjoint_small_ext_64(
    coeffs: &[i8; KESTREL_D],
    alpha: &[ExtElem],
    fp0: ExtFieldParams,
) -> [ExtElem; KESTREL_D] {
    let mut w = [ExtElem::ZERO; 128];
    reduce_mod_f64_adjoint_ext(alpha, fp0, &mut w);
    let mut out = [ExtElem::ZERO; KESTREL_D];
    for j in 0..KESTREL_D {
        let mut acc = ExtAcc::ZERO;
        for k in 0..KESTREL_D {
            let ck = coeffs[k];
            if ck != 0 {
                acc.add_scaled_i64(w[j + k], ck as i64, fp0);
            }
        }
        out[j] = acc.finalize(fp0);
    }
    out
}

#[inline]
pub(crate) fn ring_mul_adjoint_ext_poly_64(
    c_bar: &[ExtElem; KESTREL_D],
    alpha: &[ExtElem],
    fp0: ExtFieldParams,
) -> [ExtElem; KESTREL_D] {
    let mut w = [ExtElem::ZERO; 128];
    reduce_mod_f64_adjoint_ext(alpha, fp0, &mut w);
    let mut out = [ExtElem::ZERO; KESTREL_D];
    for j in 0..KESTREL_D {
        let mut acc = ExtAcc::ZERO;
        for k in 0..KESTREL_D {
            acc.add_assign(c_bar[k].mul(w[j + k], fp0), fp0.deg);
        }
        out[j] = acc.finalize(fp0);
    }
    out
}

#[inline]
pub(crate) fn ring_mac_z_64(dst: &mut [i64], y: &[i64], coeffs: &[i8; KESTREL_D]) {
    let mut w = [0i64; 128];
    for j in 0..KESTREL_D {
        let cj = coeffs[j];
        if cj == 1 {
            for k in 0..KESTREL_D {
                w[j + k] += y[k];
            }
        } else if cj == -1 {
            for k in 0..KESTREL_D {
                w[j + k] -= y[k];
            }
        } else if cj == 2 {
            for k in 0..KESTREL_D {
                w[j + k] += y[k] << 1;
            }
        } else if cj == -2 {
            for k in 0..KESTREL_D {
                w[j + k] -= y[k] << 1;
            }
        }
    }
    reduce_mod_f64_i64(&mut w);
    for j in 0..KESTREL_D {
        dst[j] += w[j];
    }
}

/// Fast NEON unreduced polynomial MAC `w[0..128] += y[0..64] * c[0..64]` in `i32` for `c in {-2,-1,0,1,2}`
/// and small `y` (`|y| <= 8192`, `m1 <= 512` => `max |w| < 2^29 << i32::MAX`).
/// Accumulates across ALL `m1` columns BEFORE reducing mod `f_64(Y)` ONCE per row!
#[inline]
pub(crate) fn ring_mac_unreduced_i32_64(w: &mut [i32; 128], y: &[i64], c: &[i8; KESTREL_D]) {
    let mut y32 = [0i32; KESTREL_D];
    let mut nz = 0i64;
    for k in 0..KESTREL_D {
        let v = y[k];
        nz |= v;
        y32[k] = v as i32;
    }
    if nz == 0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let wp = w.as_mut_ptr();
        let yp = y32.as_ptr();
        let yv: [int32x4_t; 16] = std::array::from_fn(|t| vld1q_s32(yp.add(t * 4)));
        for j in 0..KESTREL_D {
            let cj = *c.get_unchecked(j);
            if cj == 0 {
                continue;
            }
            let dst = wp.add(j);
            match cj {
                1 => {
                    for t in 0..16 {
                        let p = dst.add(t * 4);
                        vst1q_s32(p, vaddq_s32(vld1q_s32(p), yv[t]));
                    }
                }
                -1 => {
                    for t in 0..16 {
                        let p = dst.add(t * 4);
                        vst1q_s32(p, vsubq_s32(vld1q_s32(p), yv[t]));
                    }
                }
                2 => {
                    for t in 0..16 {
                        let p = dst.add(t * 4);
                        vst1q_s32(p, vaddq_s32(vld1q_s32(p), vshlq_n_s32::<1>(yv[t])));
                    }
                }
                -2 => {
                    for t in 0..16 {
                        let p = dst.add(t * 4);
                        vst1q_s32(p, vsubq_s32(vld1q_s32(p), vshlq_n_s32::<1>(yv[t])));
                    }
                }
                _ => {}
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for j in 0..KESTREL_D {
            let cj = c[j] as i32;
            if cj == 0 {
                continue;
            }
            for k in 0..KESTREL_D {
                w[j + k] += cj * y32[k];
            }
        }
    }
}

/// Fast sparse 4-coeff unreduced polynomial MAC for `E` (`y[0..4]` nonzero, `y[4..64] == 0`).
#[inline]
pub(crate) fn ring_mac_unreduced_e4_i32_64(w: &mut [i32; 128], y4: &[i64], c: &[i8; KESTREL_D]) {
    let e0 = y4[0] as i32;
    let e1 = y4[1] as i32;
    let e2 = y4[2] as i32;
    let e3 = y4[3] as i32;
    if (e0 | e1 | e2 | e3) == 0 {
        return;
    }
    for j in 0..KESTREL_D {
        let cj = c[j] as i32;
        if cj != 0 {
            w[j] += cj * e0;
            w[j + 1] += cj * e1;
            w[j + 2] += cj * e2;
            w[j + 3] += cj * e3;
        }
    }
}

pub(crate) fn fold_poly_vecs_z_32(x: &[i64], y: &[i64], c: &GlRingChallenge32) -> Vec<i64> {
    debug_assert_eq!(x.len(), y.len());
    let n_polys = x.len() / TAIL_D;
    let mut out = x.to_vec();
    let coeffs = c.coeffs;
    let mut w = [0i64; 64];
    for b in 0..n_polys {
        let off = b * TAIL_D;
        let ys = &y[off..off + TAIL_D];
        w.fill(0);
        for j in 0..TAIL_D {
            let cj = coeffs[j] as i64;
            if cj != 0 {
                for k in 0..TAIL_D {
                    w[j + k] += cj * ys[k];
                }
            }
        }
        reduce_mod_g32_i64(&mut w);
        let dst = &mut out[off..off + TAIL_D];
        for j in 0..TAIL_D {
            dst[j] += w[j];
        }
    }
    out
}

