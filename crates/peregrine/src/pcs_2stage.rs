#![allow(dead_code)]
//! **Full 2-Stage Kestrel PCS (`KestrelPcs`)** — Pure-Linear Ring Module-SIS Compression
//! over jointly irreducible 64-bit Goldilocks rings:
//!
//!   Stage 1 & 2 (`d = 64`): `R_64 = Z_{p_GL}[Y] / (Y^64 + Y^11 + Y^9 - Y^2 + 1)`  (`kappa = 6 -> n_SIS = 384`, `3.00 KiB/node`)
//!   Stage 2/Tail (`d = 32`): `R_32 = Z_{p_GL}[Y] / (Y^32 + Y^13 - Y^11 + Y + 1)`  (`kappa = 12 -> n_SIS = 384`, `3.00 KiB/node`)
//!
//! Zero LaBRADOR, zero `O(r^2)` quadratic garbage polynomials, zero inner JL projections!
//!
//! Key features:
//! - **Joint Irreducibility (ZERO Single-Slot NTT Attacks):** Both `f_64(Y)` and `g_32(Y)` are
//!   verified irreducible over BOTH `F_{12289}` AND Goldilocks `F_{2^64 - 2^32 + 1}`:
//!   - `d = 64` challenges `c in {-2..2}^64` have `|C| = 5^64 ~ 2^148.6` soundness.
//!   - `d = 32` challenges `c in {-8..8}^20 x {-7..7}^12` have `|C| = 17^20 * 15^12 ~ 2^128.65` soundness.
//! - **True 128-Bit+ Post-Quantum Module-SIS (`n_SIS = 384`, `q = 2^64 - 2^32 + 1`):**
//!   Strict leaf L2 norm enforcement `||leaf||_2 <= 2^22` (`KESTREL_MAX_LEAF_L2_SQ = 2^44`) gives
//!   **145.6 bits classical / 132.1 bits Post-Quantum** Core-SVP BKZ security!
//! - **Shared Right-Subtree `u_w3` Elimination:**
//!   `bt2` and `bz2` are level-2 subtrees of `a3` (`GlTreeAjtai32`), so the prover sends `u_w2`
//!   before Bridge 2, the verifier derives `u_w3 = M_0[0]*u_w2 + (M_0[1]*u_t2 + u_z2)` for free,
//!   and `tail` level 0 sends ZERO commitment node!
//! - **Exact Lossless Packed Wire Sizes:**
//!   `F_{12289^{10}}` packs into `17 bytes` (`12289^{10} < 2^{136}`), leaf packs into `21 bits/int`
//!   (`|leaf_i| < 2^{20}` enforced by verifier -> `5.25 KiB`), hitting **~60 KiB at Ethereum 32K scale**!

use talon_math::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    build_eq_table_gl2_lsb, eval_eq_gl2_lsb, gl_add, gl_from_i64, gl_inv, gl_mul,
    gl_reduce_u128_hi_nc, gl_sub, Gl2, Gl2Acc, GlNttPlan, GOLDILOCKS_P,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::sumcheck::generic::{build_eq_table_lsb, eval_eq_lsb, prove_deg2_small, verify_deg2, SumcheckProofDeg2};
use talon_math::transcript::{FastPrng, Transcript};

/// Exact packed wire size of an `ExtElem` in `F_{12289^{10}}` (`12289^{10} < 2^{136} = 17` bytes!).
pub const EXT_ELEM_WIRE_BYTES: usize = 17;

// ---- Stage 1 & 2 (`d = 64`) Constants ----
pub const KESTREL_D: usize = 64;
pub const KESTREL_LOG_D: usize = 6;
const NTT_128: usize = 128;
const NTT_256: usize = 256;
/// Module-SIS rank `kappa = 6` (`d = 64`) => `n_SIS = 384` scalar rows over 64-bit Goldilocks (`3.00 KiB/node`!).
/// At enforced `||leaf||_2 <= 2^22`, BKZ Core-SVP gives **145.6 bits classical / 132.1 bits PQ**!
pub const KESTREL_KAPPA: usize = 6;
pub const KESTREL_N_SIS: usize = KESTREL_KAPPA * KESTREL_D; // 384
pub const KESTREL_ELL: usize = 4;
/// Power-of-2 padded slot stride per column in `T_hat` (`0..24` active for `kappa=6, ell=4`, `24..32` zero!).
pub const KESTREL_KL_STRIDE: usize = 32;
const GADGET_SHIFT: u32 = 16;
const GADGET_BASE: i64 = 1i64 << GADGET_SHIFT;
const GADGET_HALF: i64 = 1i64 << (GADGET_SHIFT - 1);
pub const TREE_LEAF_POLYS: usize = 16;

// ---- Stage 2 Subtree & Tail (`d = 32`) Constants ----
pub const TAIL_D: usize = 32;
pub const TAIL_LOG_D: usize = 5;
const NTT_64: usize = 64;
/// `kappa_32 = 12` (`d = 32`) => `n_SIS = 384` scalar rows (IDENTICAL `3.00 KiB/node` & `132.1b PQ`!).
pub const TAIL_KAPPA: usize = 12;
/// Tail leaf holds `64` deg-32 polys = `2,048` scalars (enforced signed 20-bit -> `5.00 KiB`!).
pub const TAIL_LEAF_POLYS_32: usize = 64;
pub const TAIL_LEAF_LEN: usize = TAIL_LEAF_POLYS_32 * TAIL_D; // 2048
/// Intermediate dynamic-shift reset threshold (`2^45` — >7.5 full bits of worst-case `i64` headroom since `fold_poly_vecs_z_32` expands `< 2^{11.7}`).
const TAIL_MID_RESET_TRIGGER: u64 = 1u64 << 45;
/// Strict enforced signed 21-bit wire bound (`|v| < 2^20`) and leaf L2 norm bound (`||leaf||_2 <= 2^22` -> **132.1b PQ**!).
const TAIL_LEAF_MAX_ABS: i64 = 1i64 << 20;
pub const KESTREL_MAX_LEAF_L2_SQ: u128 = 1u128 << 44;

// =============================================================================
// Ring Arithmetic: f_64(Y) = Y^64 + Y^11 + Y^9 - Y^2 + 1  &  g_32(Y) = Y^32 + Y^13 - Y^11 + Y + 1
// =============================================================================

#[inline]
fn reduce_mod_f64_i64(w: &mut [i64; 128]) {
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
fn reduce_mod_f64_gl(w: &mut [u64; 128]) {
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
fn reduce_mod_f64_adjoint_gl2(alpha: &[Gl2], out: &mut [Gl2; 128]) {
    debug_assert_eq!(alpha.len(), KESTREL_D);
    out[..KESTREL_D].copy_from_slice(alpha);
    for i in KESTREL_D..2 * KESTREL_D - 1 {
        let s = i - KESTREL_D;
        out[i] = out[s + 2].sub(out[s]).sub(out[s + 9]).sub(out[s + 11]);
    }
    out[2 * KESTREL_D - 1] = Gl2::ZERO;
}

#[inline]
fn reduce_mod_f64_adjoint_ext(alpha: &[ExtElem], fp0: ExtFieldParams, out: &mut [ExtElem; 128]) {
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
fn reduce_mod_g32_i64(w: &mut [i64; 64]) {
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
fn reduce_mod_g32_gl(w: &mut [u64; 64]) {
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
fn reduce_mod_g32_adjoint_gl2(alpha: &[Gl2], out: &mut [Gl2; 64]) {
    debug_assert_eq!(alpha.len(), TAIL_D);
    out[..TAIL_D].copy_from_slice(alpha);
    for i in TAIL_D..2 * TAIL_D - 1 {
        let s = i - TAIL_D;
        out[i] = out[s + 11].sub(out[s + 13]).sub(out[s + 1]).sub(out[s]);
    }
    out[2 * TAIL_D - 1] = Gl2::ZERO;
}

#[inline]
fn gadget_decompose_u64(v: u64) -> [i64; KESTREL_ELL] {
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
fn center_12289(v: u32) -> i64 {
    if v > 6144 {
        v as i64 - 12289
    } else {
        v as i64
    }
}

#[inline]
fn ext_basis_elem(d: usize) -> ExtElem {
    let mut e = ExtElem::ZERO;
    e.c[d] = 1;
    e
}

#[inline]
fn zero_pad_factor_gl2(bits: &[Gl2]) -> Gl2 {
    let mut acc = Gl2::ONE;
    for &b in bits {
        acc = acc.mul(Gl2::ONE.sub(b));
    }
    acc
}

#[inline]
fn zero_pad_factor_ext(bits: &[ExtElem], fp0: ExtFieldParams) -> ExtElem {
    let mut acc = ExtElem::one();
    for &b in bits {
        acc = acc.mul(ExtElem::one().sub(b, fp0), fp0);
    }
    acc
}

const GADGET_POWS: [u64; KESTREL_ELL] = [1, 1u64 << 16, 1u64 << 32, 1u64 << 48];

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

fn ring_mul_ext_p0_32(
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

fn ring_mul_gl2_32(c_ntt1: &[u64; NTT_64], u: &[Gl2], ntt1: &GlNttPlan) -> Vec<Gl2> {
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
fn ring_mul_adjoint_small_gl2_64(coeffs: &[i8; KESTREL_D], alpha: &[Gl2]) -> [Gl2; KESTREL_D] {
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
fn ring_mul_adjoint_gl2_poly_64(c_bar: &[Gl2; KESTREL_D], alpha: &[Gl2]) -> [Gl2; KESTREL_D] {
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
fn ring_mul_adjoint_small_ext_64(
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
fn ring_mul_adjoint_ext_poly_64(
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
fn ring_mac_z_64(dst: &mut [i64], y: &[i64], coeffs: &[i8; KESTREL_D]) {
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
fn ring_mac_unreduced_i32_64(w: &mut [i32; 128], y: &[i64], c: &[i8; KESTREL_D]) {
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
        return;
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
fn ring_mac_unreduced_e4_i32_64(w: &mut [i32; 128], y4: &[i64], c: &[i8; KESTREL_D]) {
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

fn fold_poly_vecs_z_32(x: &[i64], y: &[i64], c: &GlRingChallenge32) -> Vec<i64> {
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

// =============================================================================
// Goldilocks-Only Module-SIS Node (`384 * 8 B = 3.00 KiB`!)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlSisNode {
    pub v: Vec<u64>,
}

impl GlSisNode {
    pub fn zero() -> Self {
        Self {
            v: vec![0u64; KESTREL_N_SIS],
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        let mut acc = 0u64;
        for &x in &self.v {
            acc |= x;
        }
        acc == 0
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            v: (0..KESTREL_N_SIS)
                .map(|i| gl_add(self.v[i], other.v[i]))
                .collect(),
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        Self {
            v: (0..KESTREL_N_SIS)
                .map(|i| gl_sub(self.v[i], other.v[i]))
                .collect(),
        }
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(KESTREL_N_SIS * 8);
        for &x in &self.v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    pub fn digest(&self, label: &[u8]) -> [u8; 32] {
        let mut tr = Transcript::new(label);
        self.absorb_into(b"root", &mut tr);
        tr.challenge_seed(b"digest")
    }

    pub fn dot_alpha_64(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Gl2 {
        let mut acc = Gl2Acc::ZERO;
        for kap in 0..KESTREL_KAPPA {
            for j in 0..KESTREL_D {
                let sv = self.v[kap * KESTREL_D + j];
                if sv != 0 {
                    acc.add_assign(alpha[kap][j].scale_base(sv));
                }
            }
        }
        acc.finalize()
    }

    pub fn dot_alpha_32(&self, alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA]) -> Gl2 {
        let mut acc = Gl2Acc::ZERO;
        for kap in 0..TAIL_KAPPA {
            for j in 0..TAIL_D {
                let sv = self.v[kap * TAIL_D + j];
                if sv != 0 {
                    acc.add_assign(alpha[kap][j].scale_base(sv));
                }
            }
        }
        acc.finalize()
    }

    pub const fn wire_bytes() -> usize {
        KESTREL_N_SIS * 8 // 384 * 8 = 3,072 bytes = 3.00 KiB!
    }
}

fn sample_alpha_64(tr: &mut Transcript, label: &[u8]) -> [[Gl2; KESTREL_D]; KESTREL_KAPPA] {
    let flat = tr.challenge_gl2_vec(label, KESTREL_N_SIS);
    let mut out = [[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA];
    for kap in 0..KESTREL_KAPPA {
        out[kap].copy_from_slice(&flat[kap * KESTREL_D..(kap + 1) * KESTREL_D]);
    }
    out
}

fn sample_alpha_32(tr: &mut Transcript, label: &[u8]) -> [[Gl2; TAIL_D]; TAIL_KAPPA] {
    let flat = tr.challenge_gl2_vec(label, KESTREL_N_SIS);
    let mut out = [[Gl2::ZERO; TAIL_D]; TAIL_KAPPA];
    for kap in 0..TAIL_KAPPA {
        out[kap].copy_from_slice(&flat[kap * TAIL_D..(kap + 1) * TAIL_D]);
    }
    out
}

// =============================================================================
// Goldilocks-Only Tree-Ajtai (`GlTreeAjtai` for `d = 64`, `GlTreeAjtai32` for `d = 32`)
// =============================================================================

pub struct GlTreeAjtai {
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub n_levels: usize,
    pub ntt128: GlNttPlan,
    pub ntt256: GlNttPlan,
    pub a_leaf_128: Vec<u64>,
    pub a_leaf_rev256: Vec<u64>,
    pub m0_128: Vec<Vec<u64>>,
    pub m0_rev256: Vec<Vec<u64>>,
}

impl GlTreeAjtai {
    pub fn setup(seed: [u8; 32], domain: u64, n_polys: usize, leaf_polys: usize) -> Self {
        assert!(n_polys.is_power_of_two() && leaf_polys.is_power_of_two() && n_polys >= leaf_polys);
        let n_leaves = n_polys / leaf_polys;
        let n_levels = n_leaves.trailing_zeros() as usize;
        let ntt128 = GlNttPlan::new(NTT_128);
        let ntt256 = GlNttPlan::new(NTT_256);

        let sample_mats = |prng: &mut FastPrng, cnt: usize| -> (Vec<u64>, Vec<u64>) {
            let mut m128 = vec![0u64; cnt * NTT_128];
            let mut m256 = vec![0u64; cnt * NTT_256];
            let mut b128 = [0u64; NTT_128];
            let mut b256 = [0u64; NTT_256];
            for idx in 0..cnt {
                b128.fill(0);
                b256.fill(0);
                for j in 0..KESTREL_D {
                    let v = prng.next_u64() % GOLDILOCKS_P;
                    b128[j] = v;
                    b256[KESTREL_D - 1 - j] = v;
                }
                ntt128.forward(&mut b128);
                ntt256.forward(&mut b256);
                m128[idx * NTT_128..(idx + 1) * NTT_128].copy_from_slice(&b128);
                m256[idx * NTT_256..(idx + 1) * NTT_256].copy_from_slice(&b256);
            }
            (m128, m256)
        };

        let mut prng = FastPrng::from_seed(&seed, domain);
        let (a_leaf_128, a_leaf_rev256) = sample_mats(&mut prng, KESTREL_KAPPA * leaf_polys);
        let mut m0_128 = Vec::with_capacity(n_levels);
        let mut m0_rev256 = Vec::with_capacity(n_levels);
        for lvl in 0..n_levels {
            let mut lp = FastPrng::from_seed(&seed, domain.wrapping_add(0x1000 + lvl as u64));
            let (f128, r256) = sample_mats(&mut lp, KESTREL_KAPPA * KESTREL_KAPPA);
            m0_128.push(f128);
            m0_rev256.push(r256);
        }

        Self {
            n_polys,
            leaf_polys,
            n_levels,
            ntt128,
            ntt256,
            a_leaf_128,
            a_leaf_rev256,
            m0_128,
            m0_rev256,
        }
    }

    pub fn commit_leaf(&self, slice: &[i64]) -> GlSisNode {
        debug_assert_eq!(self.leaf_polys, TREE_LEAF_POLYS);
        let mut x_ntt = [[0u64; NTT_128]; TREE_LEAF_POLYS];
        let mut nz_cols = [0usize; TREE_LEAF_POLYS];
        let mut nz_cnt = 0usize;
        for col in 0..TREE_LEAF_POLYS {
            let base = col * KESTREL_D;
            let mut or_bits = 0i64;
            for j in 0..KESTREL_D {
                or_bits |= slice[base + j];
            }
            if or_bits == 0 {
                continue;
            }
            let buf = &mut x_ntt[col];
            for j in 0..KESTREL_D {
                buf[j] = gl_from_i64(slice[base + j]);
            }
            nz_cols[nz_cnt] = col;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut p = 0usize;
        while p + 1 < nz_cnt {
            let c0 = nz_cols[p];
            let c1 = nz_cols[p + 1];
            let (lo, hi) = x_ntt.split_at_mut(c1);
            self.ntt128.forward_zero_half_nc_x2(&mut lo[c0], &mut hi[0]);
            p += 2;
        }
        if p < nz_cnt {
            self.ntt128.forward_zero_half_nc(&mut x_ntt[nz_cols[p]]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_bufs = [[0u64; NTT_128]; KESTREL_KAPPA];
        #[cfg(target_arch = "x86_64")]
        let done_avx_mac = if talon_math::arch::avx512::has_avx512_q64() {
            for kap in 0..KESTREL_KAPPA {
                let row_base = kap * TREE_LEAF_POLYS;
                let acc_buf = &mut acc_bufs[kap];
                for idx in 0..nz_cnt {
                    let col = nz_cols[idx];
                    let a_off = (row_base + col) * NTT_128;
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(
                            acc_buf,
                            &self.a_leaf_128[a_off..a_off + NTT_128],
                            &x_ntt[col],
                        );
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done_avx_mac = false;
        if !done_avx_mac {
            for kap in 0..KESTREL_KAPPA {
                let row_base = kap * TREE_LEAF_POLYS;
                let acc_buf = &mut acc_bufs[kap];
                let mut s = 0usize;
                while s < NTT_128 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    let (mut l2, mut h2) = (0u128, 0u64);
                    let (mut l3, mut h3) = (0u128, 0u64);
                    for idx in 0..nz_cnt {
                        let col = nz_cols[idx];
                        let a_off = (row_base + col) * NTT_128 + s;
                        let x_row = &x_ntt[col];
                        unsafe {
                            let ap = self.a_leaf_128.as_ptr().add(a_off);
                            let xp = x_row.as_ptr().add(s);
                            let (sum, c) = l0.overflowing_add((*ap as u128) * (*xp as u128));
                            l0 = sum;
                            h0 += c as u64;
                            let (sum, c) = l1.overflowing_add((*ap.add(1) as u128) * (*xp.add(1) as u128));
                            l1 = sum;
                            h1 += c as u64;
                            let (sum, c) = l2.overflowing_add((*ap.add(2) as u128) * (*xp.add(2) as u128));
                            l2 = sum;
                            h2 += c as u64;
                            let (sum, c) = l3.overflowing_add((*ap.add(3) as u128) * (*xp.add(3) as u128));
                            l3 = sum;
                            h3 += c as u64;
                        }
                    }
                    acc_buf[s] = gl_reduce_u128_hi_nc(l0, h0);
                    acc_buf[s + 1] = gl_reduce_u128_hi_nc(l1, h1);
                    acc_buf[s + 2] = gl_reduce_u128_hi_nc(l2, h2);
                    acc_buf[s + 3] = gl_reduce_u128_hi_nc(l3, h3);
                    s += 4;
                }
            }
        }
        // 3 interleaved `inverse_x2` pairs for `KESTREL_KAPPA = 6`!
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = acc_bufs.split_at_mut(k0 + 1);
            self.ntt128.inverse_x2(&mut lo[k0], &mut hi[0]);
            reduce_mod_f64_gl(&mut lo[k0]);
            reduce_mod_f64_gl(&mut hi[0]);
            out[k0 * KESTREL_D..(k0 + 1) * KESTREL_D].copy_from_slice(&lo[k0][..KESTREL_D]);
            out[(k0 + 1) * KESTREL_D..(k0 + 2) * KESTREL_D].copy_from_slice(&hi[0][..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    /// Fast sparse leaf commit for `E` (`TREE_LEAF_POLYS = 16` polys = 2 Falcon signatures:
    /// ONLY `col = 0` (`e0[0..4]`) and `col = 8` (`e1[0..4]`) are nonzero — 8x fewer NTTs & MACs!).
    pub fn commit_leaf_sparse_e(&self, e8: &[i64]) -> GlSisNode {
        debug_assert_eq!(self.leaf_polys, TREE_LEAF_POLYS);
        debug_assert_eq!(e8.len(), 8);
        let mut x_ntt = [[0u64; NTT_128]; 2];
        let mut nz_cols = [0usize; 2];
        let mut nz_idx = [0usize; 2];
        let mut nz_cnt = 0usize;
        for (slot, col) in [(0usize, 0usize), (1usize, 8usize)] {
            let e4 = &e8[slot * 4..slot * 4 + 4];
            if (e4[0] | e4[1] | e4[2] | e4[3]) == 0 {
                continue;
            }
            let buf = &mut x_ntt[slot];
            for j in 0..4 {
                buf[j] = gl_from_i64(e4[j]);
            }
            self.ntt128.forward_zero_half_nc(buf);
            nz_cols[nz_cnt] = col;
            nz_idx[nz_cnt] = slot;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_128];
        let mut acc_hi = [0u64; NTT_128];
        let mut acc_buf = [0u64; NTT_128];
        for kap in 0..KESTREL_KAPPA {
            let row_base = kap * TREE_LEAF_POLYS;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for k in 0..nz_cnt {
                let col = nz_cols[k];
                let a_row = &self.a_leaf_128[(row_base + col) * NTT_128..(row_base + col + 1) * NTT_128];
                let x_row = &x_ntt[nz_idx[k]];
                for s in 0..NTT_128 {
                    let prod = (a_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_128 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt128.inverse(&mut acc_buf);
            reduce_mod_f64_gl(&mut acc_buf);
            out[kap * KESTREL_D..(kap + 1) * KESTREL_D].copy_from_slice(&acc_buf[..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn mul_m0(&self, node: &GlSisNode, lvl: usize) -> GlSisNode {
        if node.is_zero() {
            return GlSisNode::zero();
        }
        let m0 = &self.m0_128[lvl];
        let mut l_ntt = [[0u64; NTT_128]; KESTREL_KAPPA];
        for ki in 0..KESTREL_KAPPA {
            let src = ki * KESTREL_D;
            l_ntt[ki][..KESTREL_D].copy_from_slice(&node.v[src..src + KESTREL_D]);
        }
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = l_ntt.split_at_mut(k0 + 1);
            self.ntt128.forward_zero_half_nc_x2(&mut lo[k0], &mut hi[0]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_bufs = [[0u64; NTT_128]; KESTREL_KAPPA];
        for ko in 0..KESTREL_KAPPA {
            let row_base = ko * KESTREL_KAPPA;
            let acc_buf = &mut acc_bufs[ko];
            let mut s = 0usize;
            while s < NTT_128 {
                let (mut l0, mut h0) = (0u128, 0u64);
                let (mut l1, mut h1) = (0u128, 0u64);
                let (mut l2, mut h2) = (0u128, 0u64);
                let (mut l3, mut h3) = (0u128, 0u64);
                for ki in 0..KESTREL_KAPPA {
                    let m_off = (row_base + ki) * NTT_128 + s;
                    let x_row = &l_ntt[ki];
                    unsafe {
                        let mp = m0.as_ptr().add(m_off);
                        let xp = x_row.as_ptr().add(s);
                        let (sum, c) = l0.overflowing_add((*mp as u128) * (*xp as u128));
                        l0 = sum;
                        h0 += c as u64;
                        let (sum, c) = l1.overflowing_add((*mp.add(1) as u128) * (*xp.add(1) as u128));
                        l1 = sum;
                        h1 += c as u64;
                        let (sum, c) = l2.overflowing_add((*mp.add(2) as u128) * (*xp.add(2) as u128));
                        l2 = sum;
                        h2 += c as u64;
                        let (sum, c) = l3.overflowing_add((*mp.add(3) as u128) * (*xp.add(3) as u128));
                        l3 = sum;
                        h3 += c as u64;
                    }
                }
                acc_buf[s] = gl_reduce_u128_hi_nc(l0, h0);
                acc_buf[s + 1] = gl_reduce_u128_hi_nc(l1, h1);
                acc_buf[s + 2] = gl_reduce_u128_hi_nc(l2, h2);
                acc_buf[s + 3] = gl_reduce_u128_hi_nc(l3, h3);
                s += 4;
            }
        }
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = acc_bufs.split_at_mut(k0 + 1);
            self.ntt128.inverse_x2(&mut lo[k0], &mut hi[0]);
            reduce_mod_f64_gl(&mut lo[k0]);
            reduce_mod_f64_gl(&mut hi[0]);
            out[k0 * KESTREL_D..(k0 + 1) * KESTREL_D].copy_from_slice(&lo[k0][..KESTREL_D]);
            out[(k0 + 1) * KESTREL_D..(k0 + 2) * KESTREL_D].copy_from_slice(&hi[0][..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn combine_binary(&self, left: &GlSisNode, right: &GlSisNode, lvl: usize) -> GlSisNode {
        if left.is_zero() {
            return right.clone();
        }
        let mut prod = self.mul_m0(left, lvl);
        if !right.is_zero() {
            for i in 0..KESTREL_N_SIS {
                prod.v[i] = gl_add(prod.v[i], right.v[i]);
            }
        }
        prod
    }

    /// Single-threaded stack-reduced tree commitment (ZERO nested thread spawning when called from parallel loops!).
    pub fn commit_seq(&self, x: &[i64]) -> GlSisNode {
        assert_eq!(x.len(), self.n_polys * KESTREL_D);
        let leaf_len = self.leaf_polys * KESTREL_D;
        let n_leaves = x.len() / leaf_len;
        let mut stack: Vec<(usize, GlSisNode)> = Vec::with_capacity(self.n_levels + 1);
        for idx in 0..n_leaves {
            let mut cur = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
            let mut cur_lvl = self.n_levels;
            while let Some(&(top_lvl, _)) = stack.last() {
                if top_lvl != cur_lvl {
                    break;
                }
                let (_, left) = stack.pop().unwrap();
                cur_lvl -= 1;
                cur = self.combine_binary(&left, &cur, cur_lvl);
            }
            stack.push((cur_lvl, cur));
        }
        debug_assert_eq!(stack.len(), 1);
        stack.pop().unwrap().1
    }

    /// Single-threaded sparse tree commitment for one column of `E` (`e_compact_col` has `n_leaves * 8` ints!).
    pub fn commit_seq_sparse_e(&self, e_compact_col: &[i64]) -> GlSisNode {
        let n_leaves = self.n_polys / self.leaf_polys;
        assert_eq!(e_compact_col.len(), n_leaves * 8);
        let mut stack: Vec<(usize, GlSisNode)> = Vec::with_capacity(self.n_levels + 1);
        for idx in 0..n_leaves {
            let mut cur = self.commit_leaf_sparse_e(&e_compact_col[idx * 8..(idx + 1) * 8]);
            let mut cur_lvl = self.n_levels;
            while let Some(&(top_lvl, _)) = stack.last() {
                if top_lvl != cur_lvl {
                    break;
                }
                let (_, left) = stack.pop().unwrap();
                cur_lvl -= 1;
                cur = self.combine_binary(&left, &cur, cur_lvl);
            }
            stack.push((cur_lvl, cur));
        }
        debug_assert_eq!(stack.len(), 1);
        stack.pop().unwrap().1
    }

    pub fn commit(&self, x: &[i64]) -> GlSisNode {
        assert_eq!(x.len(), self.n_polys * KESTREL_D);
        let leaf_len = self.leaf_polys * KESTREL_D;
        let n_leaves = x.len() / leaf_len;
        let mut nodes: Vec<GlSisNode> = if n_leaves >= 8 {
            let nt = talon_math::config::num_threads()
                .min(n_leaves / 2)
                .max(1);
            let ch = (n_leaves + nt - 1) / nt;
            let mut res = vec![GlSisNode::zero(); n_leaves];
            talon_math::config::par_scope(|s| {
                for (tid, dst) in res.chunks_mut(ch).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len();
                    s.spawn(move || {
                        for k in 0..cnt {
                            let idx = start + k;
                            dst[k] = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
                        }
                    });
                }
            });
            res
        } else {
            (0..n_leaves)
                .map(|idx| self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]))
                .collect()
        };

        let mut lvl = self.n_levels;
        while nodes.len() > 1 {
            lvl -= 1;
            let half = nodes.len() / 2;
            if half >= 8 {
                let nt = talon_math::config::num_threads()
                    .min(half / 2)
                    .max(1);
                let ch = (half + nt - 1) / nt;
                let mut next = vec![GlSisNode::zero(); half];
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len();
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[k] = self.combine_binary(&prev[2 * i], &prev[2 * i + 1], lvl);
                            }
                        });
                    }
                });
                nodes = next;
            } else {
                nodes = (0..half)
                    .map(|i| self.combine_binary(&nodes[2 * i], &nodes[2 * i + 1], lvl))
                    .collect();
            }
        }
        nodes.into_iter().next().unwrap()
    }

    fn mul_m0_transpose(
        &self,
        v: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        lvl: usize,
    ) -> [[Gl2; KESTREL_D]; KESTREL_KAPPA] {
        let mut w0_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 128];
        for ko in 0..KESTREL_KAPPA {
            reduce_mod_f64_adjoint_gl2(&v[ko], &mut w_tmp);
            for i in 0..127 {
                w0_ntt[ko][i] = w_tmp[i].c0;
                w1_ntt[ko][i] = w_tmp[i].c1;
            }
            self.ntt256.forward_zero_half_nc_x2(&mut w0_ntt[ko], &mut w1_ntt[ko]);
        }
        let m_rev = &self.m0_rev256[lvl];
        let mut out = [[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA];
        let mut b0 = [0u64; NTT_256];
        let mut b1 = [0u64; NTT_256];
        for ki in 0..KESTREL_KAPPA {
            #[cfg(target_arch = "x86_64")]
            let done_avx_m0 = if talon_math::arch::avx512::has_avx512_q64() {
                b0.fill(0);
                b1.fill(0);
                for ko in 0..KESTREL_KAPPA {
                    let off = (ko * KESTREL_KAPPA + ki) * NTT_256;
                    let m_sl = &m_rev[off..off + NTT_256];
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b0, m_sl, &w0_ntt[ko]);
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b1, m_sl, &w1_ntt[ko]);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx_m0 = false;
            if !done_avx_m0 {
                for s in 0..NTT_256 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    for ko in 0..KESTREL_KAPPA {
                        let m_val = m_rev[(ko * KESTREL_KAPPA + ki) * NTT_256 + s] as u128;
                        let (s0, c0) = l0.overflowing_add(m_val * (w0_ntt[ko][s] as u128));
                        l0 = s0;
                        h0 += c0 as u64;
                        let (s1, c1) = l1.overflowing_add(m_val * (w1_ntt[ko][s] as u128));
                        l1 = s1;
                        h1 += c1 as u64;
                    }
                    b0[s] = gl_reduce_u128_hi_nc(l0, h0);
                    b1[s] = gl_reduce_u128_hi_nc(l1, h1);
                }
            }
            self.ntt256.inverse_x2(&mut b0, &mut b1);
            for j in 0..KESTREL_D {
                out[ki][j] = Gl2 {
                    c0: b0[KESTREL_D - 1 + j],
                    c1: b1[KESTREL_D - 1 + j],
                };
            }
        }
        out
    }

    fn mul_a_leaf_transpose(&self, v: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Vec<[Gl2; KESTREL_D]> {
        let mut w0_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 128];
        for kap in 0..KESTREL_KAPPA {
            reduce_mod_f64_adjoint_gl2(&v[kap], &mut w_tmp);
            for i in 0..127 {
                w0_ntt[kap][i] = w_tmp[i].c0;
                w1_ntt[kap][i] = w_tmp[i].c1;
            }
            self.ntt256.forward_zero_half_nc_x2(&mut w0_ntt[kap], &mut w1_ntt[kap]);
        }
        let mut out = vec![[Gl2::ZERO; KESTREL_D]; self.leaf_polys];
        let mut b0 = [0u64; NTT_256];
        let mut b1 = [0u64; NTT_256];
        for col in 0..self.leaf_polys {
            #[cfg(target_arch = "x86_64")]
            let done_avx_leaf = if talon_math::arch::avx512::has_avx512_q64() {
                b0.fill(0);
                b1.fill(0);
                for kap in 0..KESTREL_KAPPA {
                    let off = (kap * self.leaf_polys + col) * NTT_256;
                    let a_sl = &self.a_leaf_rev256[off..off + NTT_256];
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b0, a_sl, &w0_ntt[kap]);
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b1, a_sl, &w1_ntt[kap]);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx_leaf = false;
            if !done_avx_leaf {
                for s in 0..NTT_256 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    for kap in 0..KESTREL_KAPPA {
                        let a_val = self.a_leaf_rev256[(kap * self.leaf_polys + col) * NTT_256 + s] as u128;
                        let (s0, c0) = l0.overflowing_add(a_val * (w0_ntt[kap][s] as u128));
                        l0 = s0;
                        h0 += c0 as u64;
                        let (s1, c1) = l1.overflowing_add(a_val * (w1_ntt[kap][s] as u128));
                        l1 = s1;
                        h1 += c1 as u64;
                    }
                    b0[s] = gl_reduce_u128_hi_nc(l0, h0);
                    b1[s] = gl_reduce_u128_hi_nc(l1, h1);
                }
            }
            self.ntt256.inverse_x2(&mut b0, &mut b1);
            for j in 0..KESTREL_D {
                out[col][j] = Gl2 {
                    c0: b0[KESTREL_D - 1 + j],
                    c1: b1[KESTREL_D - 1 + j],
                };
            }
        }
        out
    }

    pub fn expand_transpose(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Vec<Gl2> {
        let mut nodes = vec![*alpha];
        for lvl in 0..self.n_levels {
            let mut next = vec![[[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA]; nodes.len() * 2];
            if nodes.len() >= 8 {
                let nt = talon_math::config::num_threads()
                    .min(nodes.len() / 2)
                    .max(1);
                let ch = (nodes.len() + nt - 1) / nt;
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch * 2).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len() / 2;
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[2 * k] = self.mul_m0_transpose(&prev[i], lvl);
                                dst[2 * k + 1] = prev[i];
                            }
                        });
                    }
                });
            } else {
                for (i, n) in nodes.iter().enumerate() {
                    next[2 * i] = self.mul_m0_transpose(n, lvl);
                    next[2 * i + 1] = *n;
                }
            }
            nodes = next;
        }
        let leaf_len = self.leaf_polys * KESTREL_D;
        let mut out = vec![Gl2::ZERO; self.n_polys * KESTREL_D];
        if nodes.len() >= 8 {
            let nt = talon_math::config::num_threads()
                .min(nodes.len() / 2)
                .max(1);
            let ch = (nodes.len() + nt - 1) / nt;
            let nodes_ref = &nodes;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in out.chunks_mut(ch * leaf_len).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len() / leaf_len;
                    s.spawn(move || {
                        for k in 0..cnt {
                            let polys = self.mul_a_leaf_transpose(&nodes_ref[start + k]);
                            for (c, poly) in polys.iter().enumerate() {
                                let off = (k * self.leaf_polys + c) * KESTREL_D;
                                dst[off..off + KESTREL_D].copy_from_slice(poly);
                            }
                        }
                    });
                }
            });
        } else {
            for (i, n) in nodes.iter().enumerate() {
                let polys = self.mul_a_leaf_transpose(n);
                for (c, poly) in polys.iter().enumerate() {
                    let off = (i * self.leaf_polys + c) * KESTREL_D;
                    out[off..off + KESTREL_D].copy_from_slice(poly);
                }
            }
        }
        out
    }

    pub fn eval_transpose_at(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA], r: &[Gl2]) -> Gl2 {
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        let total_vars = KESTREL_LOG_D + log_leaf + self.n_levels;
        assert_eq!(r.len(), total_vars);
        let mut v = *alpha;
        for lvl in 0..self.n_levels {
            let r_bit = r[total_vars - 1 - lvl];
            let one_m_r = Gl2::ONE.sub(r_bit);
            let v_left = self.mul_m0_transpose(&v, lvl);
            for kap in 0..KESTREL_KAPPA {
                for j in 0..KESTREL_D {
                    v[kap][j] = one_m_r.mul(v_left[kap][j]).add(r_bit.mul(v[kap][j]));
                }
            }
        }
        let leaf_polys = self.mul_a_leaf_transpose(&v);
        let eq_leaf = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + log_leaf]);
        let eq_inner = build_eq_table_gl2_lsb(&r[..KESTREL_LOG_D]);
        let mut acc = Gl2Acc::ZERO;
        for col in 0..self.leaf_polys {
            let ec = eq_leaf[col];
            for j in 0..KESTREL_D {
                acc.add_assign(ec.mul(eq_inner[j]).mul(leaf_polys[col][j]));
            }
        }
        acc.finalize()
    }
}

/// Degree-32 Goldilocks-only Tree-Ajtai (`g_32(Y) = Y^32 + Y^13 - Y^11 + Y + 1`, `TAIL_KAPPA = 12 -> 3.00 KiB/node`)!
/// Serves simultaneously as `a3` (from level `0`), `u_w2` (from level `1`), and `bt2` / `bz2` (from level `2`)
/// so `u_w3` is derived by the verifier for free and `tail` level `0` sends ZERO commitment node!
pub struct GlTreeAjtai32 {
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub n_levels: usize,
    pub ntt64: GlNttPlan,
    pub ntt128: GlNttPlan,
    pub a_leaf_64: Vec<u64>,
    pub a_leaf_rev128: Vec<u64>,
    pub m0_64: Vec<Vec<u64>>,
    pub m0_rev128: Vec<Vec<u64>>,
}

impl GlTreeAjtai32 {
    pub fn setup(seed: [u8; 32], domain: u64, n_polys: usize, leaf_polys: usize) -> Self {
        assert!(n_polys.is_power_of_two() && leaf_polys.is_power_of_two() && n_polys >= leaf_polys);
        let n_leaves = n_polys / leaf_polys;
        let n_levels = n_leaves.trailing_zeros() as usize;
        assert!(n_levels >= 2, "GlTreeAjtai32 requires n_levels >= 2 for shared subtree u_w3 elimination");
        let ntt64 = GlNttPlan::new(NTT_64);
        let ntt128 = GlNttPlan::new(NTT_128);

        let sample_mats = |prng: &mut FastPrng, cnt: usize| -> (Vec<u64>, Vec<u64>) {
            let mut m64 = vec![0u64; cnt * NTT_64];
            let mut m128 = vec![0u64; cnt * NTT_128];
            let mut b64 = [0u64; NTT_64];
            let mut b128 = [0u64; NTT_128];
            for idx in 0..cnt {
                b64.fill(0);
                b128.fill(0);
                for j in 0..TAIL_D {
                    let v = prng.next_u64() % GOLDILOCKS_P;
                    b64[j] = v;
                    b128[TAIL_D - 1 - j] = v;
                }
                ntt64.forward(&mut b64);
                ntt128.forward(&mut b128);
                m64[idx * NTT_64..(idx + 1) * NTT_64].copy_from_slice(&b64);
                m128[idx * NTT_128..(idx + 1) * NTT_128].copy_from_slice(&b128);
            }
            (m64, m128)
        };

        let mut prng = FastPrng::from_seed(&seed, domain);
        let (a_leaf_64, a_leaf_rev128) = sample_mats(&mut prng, TAIL_KAPPA * leaf_polys);
        let mut m0_64 = Vec::with_capacity(n_levels);
        let mut m0_rev128 = Vec::with_capacity(n_levels);
        for lvl in 0..n_levels {
            let mut lp = FastPrng::from_seed(&seed, domain.wrapping_add(0x2000 + lvl as u64));
            let (f64, r128) = sample_mats(&mut lp, TAIL_KAPPA * TAIL_KAPPA);
            m0_64.push(f64);
            m0_rev128.push(r128);
        }

        Self {
            n_polys,
            leaf_polys,
            n_levels,
            ntt64,
            ntt128,
            a_leaf_64,
            a_leaf_rev128,
            m0_64,
            m0_rev128,
        }
    }

    pub fn commit_leaf(&self, slice: &[i64]) -> GlSisNode {
        debug_assert_eq!(slice.len(), self.leaf_polys * TAIL_D);
        debug_assert_eq!(self.leaf_polys, TAIL_LEAF_POLYS_32);
        let mut x_ntt = [[0u64; NTT_64]; TAIL_LEAF_POLYS_32];
        let mut nz_cols = [0usize; TAIL_LEAF_POLYS_32];
        let mut nz_cnt = 0usize;
        for col in 0..TAIL_LEAF_POLYS_32 {
            let base = col * TAIL_D;
            let mut or_bits = 0i64;
            for j in 0..TAIL_D {
                or_bits |= slice[base + j];
            }
            if or_bits == 0 {
                continue;
            }
            let buf = &mut x_ntt[col];
            for j in 0..TAIL_D {
                buf[j] = gl_from_i64(slice[base + j]);
            }
            self.ntt64.forward_zero_half_nc(buf);
            nz_cols[nz_cnt] = col;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_64];
        let mut acc_hi = [0u64; NTT_64];
        let mut acc_buf = [0u64; NTT_64];
        for kap in 0..TAIL_KAPPA {
            let row_base = kap * TAIL_LEAF_POLYS_32;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for k in 0..nz_cnt {
                let col = nz_cols[k];
                let a_row = &self.a_leaf_64[(row_base + col) * NTT_64..(row_base + col + 1) * NTT_64];
                let x_row = &x_ntt[col];
                for s in 0..NTT_64 {
                    let prod = (a_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_64 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt64.inverse(&mut acc_buf);
            reduce_mod_g32_gl(&mut acc_buf);
            out[kap * TAIL_D..(kap + 1) * TAIL_D].copy_from_slice(&acc_buf[..TAIL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn mul_m0(&self, node: &GlSisNode, lvl: usize) -> GlSisNode {
        if node.is_zero() {
            return GlSisNode::zero();
        }
        let m0 = &self.m0_64[lvl];
        let mut l_ntt = [[0u64; NTT_64]; TAIL_KAPPA];
        for ki in 0..TAIL_KAPPA {
            let src = ki * TAIL_D;
            l_ntt[ki][..TAIL_D].copy_from_slice(&node.v[src..src + TAIL_D]);
            self.ntt64.forward_zero_half_nc(&mut l_ntt[ki]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_64];
        let mut acc_hi = [0u64; NTT_64];
        let mut acc_buf = [0u64; NTT_64];
        for ko in 0..TAIL_KAPPA {
            let row_base = ko * TAIL_KAPPA;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for ki in 0..TAIL_KAPPA {
                let m_row = &m0[(row_base + ki) * NTT_64..(row_base + ki + 1) * NTT_64];
                let x_row = &l_ntt[ki];
                for s in 0..NTT_64 {
                    let prod = (m_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_64 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt64.inverse(&mut acc_buf);
            reduce_mod_g32_gl(&mut acc_buf);
            out[ko * TAIL_D..(ko + 1) * TAIL_D].copy_from_slice(&acc_buf[..TAIL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn combine_binary(&self, left: &GlSisNode, right: &GlSisNode, lvl: usize) -> GlSisNode {
        if left.is_zero() {
            return right.clone();
        }
        let mut prod = self.mul_m0(left, lvl);
        if !right.is_zero() {
            for i in 0..KESTREL_N_SIS {
                prod.v[i] = gl_add(prod.v[i], right.v[i]);
            }
        }
        prod
    }

    pub fn reconstruct_right(&self, parent: &GlSisNode, left: &GlSisNode, lvl: usize) -> GlSisNode {
        let prod = self.mul_m0(left, lvl);
        parent.sub(&prod)
    }

    pub fn fold_nodes(&self, a: &GlSisNode, b: &GlSisNode, c: &GlRingChallenge32) -> GlSisNode {
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut buf = [0u64; NTT_64];
        for kap in 0..TAIL_KAPPA {
            let base = kap * TAIL_D;
            buf.fill(0);
            buf[..TAIL_D].copy_from_slice(&b.v[base..base + TAIL_D]);
            self.ntt64.forward(&mut buf);
            for s in 0..NTT_64 {
                buf[s] = gl_mul(buf[s], c.ntt1_64[s]);
            }
            self.ntt64.inverse(&mut buf);
            reduce_mod_g32_gl(&mut buf);
            for j in 0..TAIL_D {
                out[base + j] = gl_add(a.v[base + j], buf[j]);
            }
        }
        GlSisNode { v: out }
    }

    pub fn commit_subtree(&self, x: &[i64], start_lvl: usize) -> GlSisNode {
        let leaf_len = self.leaf_polys * TAIL_D;
        let n_leaves = x.len() / leaf_len;
        debug_assert!(n_leaves.is_power_of_two() && n_leaves >= 1);
        debug_assert_eq!(start_lvl + n_leaves.trailing_zeros() as usize, self.n_levels);
        let mut nodes: Vec<GlSisNode> = if n_leaves >= 4 {
            let nt = talon_math::config::num_threads()
                .min(n_leaves)
                .max(1);
            let ch = (n_leaves + nt - 1) / nt;
            let mut res = vec![GlSisNode::zero(); n_leaves];
            talon_math::config::par_scope(|s| {
                for (tid, dst) in res.chunks_mut(ch).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len();
                    s.spawn(move || {
                        for k in 0..cnt {
                            let idx = start + k;
                            dst[k] = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
                        }
                    });
                }
            });
            res
        } else {
            (0..n_leaves)
                .map(|idx| self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]))
                .collect()
        };
        let mut lvl = self.n_levels;
        while nodes.len() > 1 {
            lvl -= 1;
            let half = nodes.len() / 2;
            if half >= 4 {
                let nt = talon_math::config::num_threads()
                    .min(half)
                    .max(1);
                let ch = (half + nt - 1) / nt;
                let mut next = vec![GlSisNode::zero(); half];
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len();
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[k] = self.combine_binary(&prev[2 * i], &prev[2 * i + 1], lvl);
                            }
                        });
                    }
                });
                nodes = next;
            } else {
                nodes = (0..half)
                    .map(|i| self.combine_binary(&nodes[2 * i], &nodes[2 * i + 1], lvl))
                    .collect();
            }
        }
        nodes.into_iter().next().unwrap()
    }

    fn mul_m0_transpose(
        &self,
        v: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        lvl: usize,
    ) -> [[Gl2; TAIL_D]; TAIL_KAPPA] {
        let mut w0_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 64];
        for ko in 0..TAIL_KAPPA {
            reduce_mod_g32_adjoint_gl2(&v[ko], &mut w_tmp);
            for i in 0..63 {
                w0_ntt[ko][i] = w_tmp[i].c0;
                w1_ntt[ko][i] = w_tmp[i].c1;
            }
            self.ntt128.forward(&mut w0_ntt[ko]);
            self.ntt128.forward(&mut w1_ntt[ko]);
        }
        let m_rev = &self.m0_rev128[lvl];
        let mut out = [[Gl2::ZERO; TAIL_D]; TAIL_KAPPA];
        let mut b0 = [0u64; NTT_128];
        let mut b1 = [0u64; NTT_128];
        for ki in 0..TAIL_KAPPA {
            for s in 0..NTT_128 {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                for ko in 0..TAIL_KAPPA {
                    let m_val = m_rev[(ko * TAIL_KAPPA + ki) * NTT_128 + s];
                    a0 = gl_add(a0, gl_mul(m_val, w0_ntt[ko][s]));
                    a1 = gl_add(a1, gl_mul(m_val, w1_ntt[ko][s]));
                }
                b0[s] = a0;
                b1[s] = a1;
            }
            self.ntt128.inverse(&mut b0);
            self.ntt128.inverse(&mut b1);
            for j in 0..TAIL_D {
                out[ki][j] = Gl2 {
                    c0: b0[TAIL_D - 1 + j],
                    c1: b1[TAIL_D - 1 + j],
                };
            }
        }
        out
    }

    fn mul_a_leaf_transpose(&self, v: &[[Gl2; TAIL_D]; TAIL_KAPPA]) -> Vec<[Gl2; TAIL_D]> {
        let mut w0_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 64];
        for kap in 0..TAIL_KAPPA {
            reduce_mod_g32_adjoint_gl2(&v[kap], &mut w_tmp);
            for i in 0..63 {
                w0_ntt[kap][i] = w_tmp[i].c0;
                w1_ntt[kap][i] = w_tmp[i].c1;
            }
            self.ntt128.forward(&mut w0_ntt[kap]);
            self.ntt128.forward(&mut w1_ntt[kap]);
        }
        let mut out = vec![[Gl2::ZERO; TAIL_D]; self.leaf_polys];
        let mut b0 = [0u64; NTT_128];
        let mut b1 = [0u64; NTT_128];
        for col in 0..self.leaf_polys {
            for s in 0..NTT_128 {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                for kap in 0..TAIL_KAPPA {
                    let a_val = self.a_leaf_rev128[(kap * self.leaf_polys + col) * NTT_128 + s];
                    a0 = gl_add(a0, gl_mul(a_val, w0_ntt[kap][s]));
                    a1 = gl_add(a1, gl_mul(a_val, w1_ntt[kap][s]));
                }
                b0[s] = a0;
                b1[s] = a1;
            }
            self.ntt128.inverse(&mut b0);
            self.ntt128.inverse(&mut b1);
            for j in 0..TAIL_D {
                out[col][j] = Gl2 {
                    c0: b0[TAIL_D - 1 + j],
                    c1: b1[TAIL_D - 1 + j],
                };
            }
        }
        out
    }

    pub fn expand_transpose_from_lvl(
        &self,
        alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        start_lvl: usize,
    ) -> Vec<Gl2> {
        let mut nodes = vec![*alpha];
        for lvl in start_lvl..self.n_levels {
            let mut next = vec![[[Gl2::ZERO; TAIL_D]; TAIL_KAPPA]; nodes.len() * 2];
            for (i, n) in nodes.iter().enumerate() {
                next[2 * i] = self.mul_m0_transpose(n, lvl);
                next[2 * i + 1] = *n;
            }
            nodes = next;
        }
        let leaf_len = self.leaf_polys * TAIL_D;
        let mut out = vec![Gl2::ZERO; nodes.len() * leaf_len];
        for (i, n) in nodes.iter().enumerate() {
            let polys = self.mul_a_leaf_transpose(n);
            for (c, poly) in polys.iter().enumerate() {
                let off = (i * self.leaf_polys + c) * TAIL_D;
                out[off..off + TAIL_D].copy_from_slice(poly);
            }
        }
        out
    }

    pub fn eval_transpose_from_lvl(
        &self,
        alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        r: &[Gl2],
        start_lvl: usize,
    ) -> Gl2 {
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        let rem_levels = self.n_levels - start_lvl;
        let total_vars = TAIL_LOG_D + log_leaf + rem_levels;
        assert_eq!(r.len(), total_vars);
        let mut v = *alpha;
        for step in 0..rem_levels {
            let lvl = start_lvl + step;
            let r_bit = r[total_vars - 1 - step];
            let one_m_r = Gl2::ONE.sub(r_bit);
            let v_left = self.mul_m0_transpose(&v, lvl);
            for kap in 0..TAIL_KAPPA {
                for j in 0..TAIL_D {
                    v[kap][j] = one_m_r.mul(v_left[kap][j]).add(r_bit.mul(v[kap][j]));
                }
            }
        }
        let leaf_polys = self.mul_a_leaf_transpose(&v);
        let eq_leaf = build_eq_table_gl2_lsb(&r[TAIL_LOG_D..TAIL_LOG_D + log_leaf]);
        let eq_inner = build_eq_table_gl2_lsb(&r[..TAIL_LOG_D]);
        let mut acc = Gl2Acc::ZERO;
        for col in 0..self.leaf_polys {
            let ec = eq_leaf[col];
            for j in 0..TAIL_D {
                acc.add_assign(ec.mul(eq_inner[j]).mul(leaf_polys[col][j]));
            }
        }
        acc.finalize()
    }
}

// =============================================================================
// Goldilocks `Gl2` Degree-2 Linear Sumcheck (Bridge Between Stages!)
// =============================================================================

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg2Gl2 {
    pub g0: Gl2,
    pub g2: Gl2,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg2Gl2 {
    pub rounds: Vec<SumcheckRoundDeg2Gl2>,
    pub final_a: Gl2,
    pub final_b: Gl2,
}

impl SumcheckProofDeg2Gl2 {
    pub fn wire_bytes(&self) -> usize {
        self.rounds.len() * 32 + 32
    }
}

pub fn prove_deg2_gl2_small(
    mut a: Vec<Gl2>,
    b_i64: &[i64],
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Gl2, Vec<Gl2>) {
    let n = a.len();
    assert_eq!(n, b_i64.len());
    assert!(n.is_power_of_two());
    let n_vars = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch = Vec::with_capacity(n_vars);
    if n_vars == 0 {
        return (
            SumcheckProofDeg2Gl2 {
                rounds,
                final_a: a[0],
                final_b: Gl2::from_i64(b_i64[0]),
            },
            ch,
        );
    }

    let half0 = n / 2;
    let (g0, g2) = if half0 >= 4096 {
        let nt = talon_math::config::num_threads()
            .min(half0 / 2048)
            .max(1);
        let chunk = (half0 + nt - 1) / nt;
        let mut partials = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO); nt];
        let a_ref = &a;
        talon_math::config::par_scope(|s| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * chunk;
                let end = (start + chunk).min(half0);
                if start >= end {
                    continue;
                }
                s.spawn(move || {
                    let mut p0 = Gl2Acc::ZERO;
                    let mut p2 = Gl2Acc::ZERO;
                    for i in start..end {
                        let a0 = a_ref[2 * i];
                        let a1 = a_ref[2 * i + 1];
                        let b0 = b_i64[2 * i];
                        let b1 = b_i64[2 * i + 1];
                        if b0 != 0 {
                            p0.add_scaled_i64(a0, b0);
                        }
                        let b2 = 2 * b1 - b0;
                        if b2 != 0 {
                            let a2 = a1.add(a1).sub(a0);
                            p2.add_scaled_i64(a2, b2);
                        }
                    }
                    *slot = (p0, p2);
                });
            }
        });
        let mut t0 = Gl2Acc::ZERO;
        let mut t2 = Gl2Acc::ZERO;
        for (p0, p2) in &partials {
            t0.add_acc(p0);
            t2.add_acc(p2);
        }
        (t0.finalize(), t2.finalize())
    } else {
        let mut p0 = Gl2Acc::ZERO;
        let mut p2 = Gl2Acc::ZERO;
        for i in 0..half0 {
            let a0 = a[2 * i];
            let a1 = a[2 * i + 1];
            let b0 = b_i64[2 * i];
            let b1 = b_i64[2 * i + 1];
            if b0 != 0 {
                p0.add_scaled_i64(a0, b0);
            }
            let b2 = 2 * b1 - b0;
            if b2 != 0 {
                let a2 = a1.add(a1).sub(a0);
                p2.add_scaled_i64(a2, b2);
            }
        }
        (p0.finalize(), p2.finalize())
    };
    tr.absorb_gl2(label, &g0);
    tr.absorb_gl2(label, &g2);
    let r0 = tr.challenge_gl2(label);
    rounds.push(SumcheckRoundDeg2Gl2 { g0, g2 });
    ch.push(r0);

    let mut a_next = vec![Gl2::ZERO; half0];
    let mut b = vec![Gl2::ZERO; half0];
    if half0 >= 2048 && talon_math::config::num_threads() > 1 {
        let nt = talon_math::config::num_threads().min(half0 / 1024).max(1);
        let chunk = (half0 + nt - 1) / nt;
        let a_ref = &a;
        talon_math::config::par_scope(|s| {
            for (tid, (a_dst, b_dst)) in a_next
                .chunks_mut(chunk)
                .zip(b.chunks_mut(chunk))
                .enumerate()
            {
                let start = tid * chunk;
                s.spawn(move || {
                    #[cfg(target_arch = "x86_64")]
                    let folded_a = if talon_math::arch::avx512::has_avx512_q64() {
                        unsafe {
                            talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                a_ref, a_dst, start, r0,
                            );
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let folded_a = false;
                    for loc in 0..a_dst.len() {
                        let i = start + loc;
                        if !folded_a {
                            let a0 = a_ref[2 * i];
                            let a1 = a_ref[2 * i + 1];
                            a_dst[loc] = a0.add(r0.mul(a1.sub(a0)));
                        }
                        let b0 = b_i64[2 * i];
                        let b1 = b_i64[2 * i + 1];
                        let diff = b1 - b0;
                        let mut res = if diff == 0 { Gl2::ZERO } else { r0.scale_i64(diff) };
                        if b0 != 0 {
                            res.c0 = gl_add(res.c0, gl_from_i64(b0));
                        }
                        b_dst[loc] = res;
                    }
                });
            }
        });
    } else {
        for i in 0..half0 {
            let a0 = a[2 * i];
            let a1 = a[2 * i + 1];
            a_next[i] = a0.add(r0.mul(a1.sub(a0)));
            let b0 = b_i64[2 * i];
            let b1 = b_i64[2 * i + 1];
            let diff = b1 - b0;
            let mut res = if diff == 0 { Gl2::ZERO } else { r0.scale_i64(diff) };
            if b0 != 0 {
                res.c0 = gl_add(res.c0, gl_from_i64(b0));
            }
            b[i] = res;
        }
    }
    a = a_next;

    for _ in 1..n_vars {
        let half = a.len() / 2;
        let nt_rd = if half >= 2048 {
            talon_math::config::num_threads().min(half / 1024).max(1)
        } else {
            1
        };
        let (g0, g2) = if nt_rd > 1 {
            let chunk = (half + nt_rd - 1) / nt_rd;
            let a_ref = &a;
            let b_ref = &b;
            let partials: Vec<(Gl2, Gl2)> = talon_math::config::par_map_range(nt_rd, |tid| {
                let start = tid * chunk;
                let end = (start + chunk).min(half);
                if start >= end {
                    return (Gl2::ZERO, Gl2::ZERO);
                }
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    return unsafe {
                        talon_math::arch::avx512::x86::gl2_sc_roundk_eval_avx512(
                            a_ref, b_ref, start, end,
                        )
                    };
                }
                let mut p0 = Gl2Acc::ZERO;
                let mut p2 = Gl2Acc::ZERO;
                for i in start..end {
                    let a0 = a_ref[2 * i];
                    let a1 = a_ref[2 * i + 1];
                    let b0 = b_ref[2 * i];
                    let b1 = b_ref[2 * i + 1];
                    p0.add_assign(a0.mul(b0));
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    p2.add_assign(a2.mul(b2));
                }
                (p0.finalize(), p2.finalize())
            });
            let mut t0 = Gl2::ZERO;
            let mut t2 = Gl2::ZERO;
            for (p0, p2) in partials {
                t0 = t0.add(p0);
                t2 = t2.add(p2);
            }
            (t0, t2)
        } else {
            #[cfg(target_arch = "x86_64")]
            let res_avx = if half >= 16 && talon_math::arch::avx512::has_avx512_q64() {
                Some(unsafe {
                    talon_math::arch::avx512::x86::gl2_sc_roundk_eval_avx512(&a, &b, 0, half)
                })
            } else {
                None
            };
            #[cfg(not(target_arch = "x86_64"))]
            let res_avx: Option<(Gl2, Gl2)> = None;
            if let Some(res) = res_avx {
                res
            } else {
                let mut p0 = Gl2Acc::ZERO;
                let mut p2 = Gl2Acc::ZERO;
                for i in 0..half {
                    let a0 = a[2 * i];
                    let a1 = a[2 * i + 1];
                    let b0 = b[2 * i];
                    let b1 = b[2 * i + 1];
                    p0.add_assign(a0.mul(b0));
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    p2.add_assign(a2.mul(b2));
                }
                (p0.finalize(), p2.finalize())
            }
        };
        tr.absorb_gl2(label, &g0);
        tr.absorb_gl2(label, &g2);
        let r = tr.challenge_gl2(label);
        rounds.push(SumcheckRoundDeg2Gl2 { g0, g2 });
        ch.push(r);
        if nt_rd > 1 {
            let chunk = (half + nt_rd - 1) / nt_rd;
            let mut a_new = vec![Gl2::ZERO; half];
            let mut b_new = vec![Gl2::ZERO; half];
            let a_ref = &a;
            let b_ref = &b;
            talon_math::config::par_scope(|s| {
                for (tid, (a_dst, b_dst)) in a_new
                    .chunks_mut(chunk)
                    .zip(b_new.chunks_mut(chunk))
                    .enumerate()
                {
                    let start = tid * chunk;
                    s.spawn(move || {
                        #[cfg(target_arch = "x86_64")]
                        if talon_math::arch::avx512::has_avx512_q64() {
                            unsafe {
                                talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                    a_ref, a_dst, start, r,
                                );
                                talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                    b_ref, b_dst, start, r,
                                );
                            }
                            return;
                        }
                        for loc in 0..a_dst.len() {
                            let i = start + loc;
                            let a0 = a_ref[2 * i];
                            let a1 = a_ref[2 * i + 1];
                            a_dst[loc] = a0.add(r.mul(a1.sub(a0)));
                            let b0 = b_ref[2 * i];
                            let b1 = b_ref[2 * i + 1];
                            b_dst[loc] = b0.add(r.mul(b1.sub(b0)));
                        }
                    });
                }
            });
            a = a_new;
            b = b_new;
        } else {
            for i in 0..half {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                a[i] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                b[i] = b0.add(r.mul(b1.sub(b0)));
            }
            a.truncate(half);
            b.truncate(half);
        }
    }

    (
        SumcheckProofDeg2Gl2 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        ch,
    )
}

pub fn verify_deg2_gl2(
    claim: Gl2,
    proof: &SumcheckProofDeg2Gl2,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<Vec<Gl2>, &'static str> {
    let inv2 = Gl2::from_base(gl_inv(2));
    let two = Gl2::from_base(2);
    let mut cur = claim;
    let mut ch = Vec::with_capacity(proof.rounds.len());
    for rd in &proof.rounds {
        let g1 = cur.sub(rd.g0);
        tr.absorb_gl2(label, &rd.g0);
        tr.absorb_gl2(label, &rd.g2);
        let r = tr.challenge_gl2(label);
        let r0 = r;
        let r1 = r.sub(Gl2::ONE);
        let r2 = r.sub(two);
        let l0 = r1.mul(r2).mul(inv2);
        let l1 = r0.mul(r2).neg();
        let l2 = r0.mul(r1).mul(inv2);
        cur = rd.g0.mul(l0).add(g1.mul(l1)).add(rd.g2.mul(l2));
        ch.push(r);
    }
    if cur != proof.final_a.mul(proof.final_b) {
        return Err("kestrel bridge sumcheck terminal mismatch");
    }
    Ok(ch)
}

// =============================================================================
// Tiny `d = 32` Dual-Point Binary Tail (`GlTail32Opening`) with Free Level-0 Node!
// =============================================================================

#[derive(Clone, Debug)]
pub enum GlTail32Round {
    /// Binary fold: at `lvl == 0`, `c_left` is `None` (verifier already holds `u_w2` & `c_right = M_0[1]*u_t2 + u_z2`!).
    BinaryFold {
        c_left: Option<GlSisNode>,
        u_left_p0: Vec<ExtElem>, // length 32 (0.53 KiB packed!)
        u_left_p1: Vec<Gl2>,     // length 32 (0.50 KiB!)
        u_right_p0_opt: Option<Vec<ExtElem>>,
        u_right_p1_opt: Option<Vec<Gl2>>,
    },
    /// Perfectly balanced dynamic-shift `NormReset` (`shift = (max_bits + 6) / 2`, balancing `x_lo` vs `c * x_hi`)!
    NormReset {
        shift: u8,
        c_lo: GlSisNode,
        u_lo_p0: Vec<ExtElem>,
        u_lo_p1: Vec<Gl2>,
    },
}

#[derive(Clone, Debug)]
pub struct GlTail32Opening {
    pub init_p0: Vec<ExtElem>, // length 32
    pub init_p1: Vec<Gl2>,     // length 32
    pub rounds: Vec<GlTail32Round>,
    /// Final leaf (`TAIL_LEAF_LEN = 2048` ints, enforced `|v| < 2^20` -> exact 21-bit = `5.25 KiB`!)
    pub leaf: Vec<i64>,
}

impl GlTail32Opening {
    pub fn wire_bytes(&self) -> usize {
        let b0 = TAIL_D * EXT_ELEM_WIRE_BYTES; // 32 * 17 = 544 B
        let b1 = TAIL_D * 16;                  // 32 * 16 = 512 B
        let mut bytes = b0 + b1;               // init_p0 + init_p1 (1,056 B = 1.03 KiB)
        for rd in &self.rounds {
            match rd {
                GlTail32Round::BinaryFold {
                    c_left,
                    u_right_p0_opt,
                    u_right_p1_opt,
                    ..
                } => {
                    if c_left.is_some() {
                        bytes += GlSisNode::wire_bytes();
                    }
                    bytes += b0 + b1;
                    if u_right_p0_opt.is_some() {
                        bytes += b0;
                    }
                    if u_right_p1_opt.is_some() {
                        bytes += b1;
                    }
                }
                GlTail32Round::NormReset { .. } => {
                    bytes += 1 + GlSisNode::wire_bytes() + b0 + b1;
                }
            }
        }
        // Enforced signed 21-bit range (`|v| < 2^20`) -> exact 21 bits/int = 5,376 B = 5.25 KiB!
        bytes += (self.leaf.len() * 21 + 7) / 8;
        bytes
    }
}

#[inline(always)]
fn fast_mod_12289(v: i64, fp0: ExtFieldParams) -> u32 {
    if v >= 0 && v < 12289 {
        v as u32
    } else if v >= -12288 && v < 0 {
        (v + 12289) as u32
    } else {
        fp0.reduce_i64(v)
    }
}

/// Fused 3-point Stage-1 column evaluation (`eq0, eqh, eq1`) in ONE single cache-friendly pass!
fn eval_col_p0_ph_p1_fused(
    x: &[i64],
    eq0: &[ExtElem],
    eqh: &[ExtElem],
    eq1: &[Gl2],
    fp0: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>, Vec<Gl2>) {
    let n_polys = x.len() / KESTREL_D;
    let mut t0 = [ExtAcc::ZERO; KESTREL_D];
    let mut th = [ExtAcc::ZERO; KESTREL_D];
    let mut t1 = [Gl2Acc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        let mut or_bits = 0i64;
        for j in 0..KESTREL_D {
            or_bits |= sl[j];
        }
        if or_bits == 0 {
            continue;
        }
        let e0 = eq0[b];
        let eh = eqh[b];
        let e1 = eq1[b];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    t0[j].add_scaled_u32(e0, vm, fp0.deg);
                    th[j].add_scaled_u32(eh, vm, fp0.deg);
                }
                t1[j].add_scaled_i64(e1, v);
            }
        }
    }
    (
        t0.into_iter().map(|a| a.finalize(fp0)).collect(),
        th.into_iter().map(|a| a.finalize(fp0)).collect(),
        t1.into_iter().map(|a| a.finalize()).collect(),
    )
}

/// Fused 3-point Stage-1 evaluation on a compact sparse `E` column (`4` nonzeros at `poly % 8 == 0`, coeffs `0..4`)!
fn eval_col_sparse_e_fused(
    e_compact_col: &[i64],
    eq0: &[ExtElem],
    eqh: &[ExtElem],
    eq1: &[Gl2],
    fp0: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>, Vec<Gl2>) {
    let n_sigs_col = e_compact_col.len() / 4;
    let mut t0 = [ExtAcc::ZERO; 4];
    let mut th = [ExtAcc::ZERO; 4];
    let mut t1 = [Gl2Acc::ZERO; 4];
    for s_idx in 0..n_sigs_col {
        let b = s_idx * 8;
        let e4 = &e_compact_col[s_idx * 4..s_idx * 4 + 4];
        let e0 = eq0[b];
        let eh = eqh[b];
        let e1 = eq1[b];
        for j in 0..4 {
            let v = e4[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    t0[j].add_scaled_u32(e0, vm, fp0.deg);
                    th[j].add_scaled_u32(eh, vm, fp0.deg);
                }
                t1[j].add_scaled_i64(e1, v);
            }
        }
    }
    let mut o0 = vec![ExtElem::ZERO; KESTREL_D];
    let mut oh = vec![ExtElem::ZERO; KESTREL_D];
    let mut o1 = vec![Gl2::ZERO; KESTREL_D];
    for j in 0..4 {
        o0[j] = t0[j].finalize(fp0);
        oh[j] = th[j].finalize(fp0);
        o1[j] = t1[j].finalize();
    }
    (o0, oh, o1)
}

fn eval_ring_poly_p0_64(x: &[i64], eq0: &[ExtElem], fp0: ExtFieldParams) -> Vec<ExtElem> {
    let n_polys = x.len() / KESTREL_D;
    let mut tot = vec![ExtAcc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let eb = eq0[b];
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    tot[j].add_scaled_u32(eb, vm, fp0.deg);
                }
            }
        }
    }
    tot.into_iter().map(|a| a.finalize(fp0)).collect()
}

fn eval_ring_poly_p1_64(x: &[i64], eq1: &[Gl2]) -> Vec<Gl2> {
    let n_polys = x.len() / KESTREL_D;
    let mut tot = vec![Gl2Acc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let eb = eq1[b];
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize()).collect()
}

fn eval_ring_poly_p0_32(x: &[i64], eq0: &[ExtElem], fp0: ExtFieldParams) -> Vec<ExtElem> {
    let n_polys = x.len() / TAIL_D;
    let mut tot = vec![ExtAcc::ZERO; TAIL_D];
    for b in 0..n_polys {
        let eb = eq0[b];
        let sl = &x[b * TAIL_D..(b + 1) * TAIL_D];
        for j in 0..TAIL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v, fp0);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize(fp0)).collect()
}

fn eval_ring_poly_p1_32(x: &[i64], eq1: &[Gl2]) -> Vec<Gl2> {
    let n_polys = x.len() / TAIL_D;
    let mut tot = vec![Gl2Acc::ZERO; TAIL_D];
    for b in 0..n_polys {
        let eb = eq1[b];
        let sl = &x[b * TAIL_D..(b + 1) * TAIL_D];
        for j in 0..TAIL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize()).collect()
}

#[allow(clippy::too_many_arguments)]
fn open_gl_tail_32(
    tree: &GlTreeAjtai32,
    ntt0_64: &NttPlan,
    fp0: ExtFieldParams,
    x: &[i64],
    pt0: &[ExtElem],
    pt1: &[Gl2],
    u_w2: &GlSisNode,
    tr: &mut Transcript,
    max_leaf_l2_sq: u128,
) -> GlTail32Opening {
    assert_eq!(tree.leaf_polys, TAIL_LEAF_POLYS_32);
    let total_vars = (tree.n_polys * TAIL_D).trailing_zeros() as usize;
    assert_eq!(pt0.len(), total_vars);
    assert_eq!(pt1.len(), total_vars);
    assert_eq!(x.len(), tree.n_polys * TAIL_D);

    let eq0_outer = build_eq_table_lsb(&pt0[TAIL_LOG_D..], fp0);
    let eq1_outer = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..]);
    let init_p0 = eval_ring_poly_p0_32(x, &eq0_outer, fp0);
    let init_p1 = eval_ring_poly_p1_32(x, &eq1_outer);
    for v in &init_p0 {
        tr.absorb_ext(b"kt32_i0", v, fp0);
    }
    for v in &init_p1 {
        tr.absorb_gl2(b"kt32_i1", v);
    }

    let mut cur_x = x.to_vec();
    let mut rem_vars = total_vars;
    let mut rounds = Vec::with_capacity(tree.n_levels + 4);

    let do_reset = |cur_x: &mut Vec<i64>,
                    lvl: usize,
                    is_leaf: bool,
                    rem_vars: usize,
                    rounds: &mut Vec<GlTail32Round>,
                    tr: &mut Transcript| {
        let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(1);
        let bits = 64 - max_abs.leading_zeros();
        let shift = (((bits + 6) / 2).clamp(8, 30)) as u8;
        let base = 1i64 << shift;
        let half = base >> 1;
        let mut x_lo = vec![0i64; cur_x.len()];
        let mut x_hi = vec![0i64; cur_x.len()];
        for i in 0..cur_x.len() {
            let v = cur_x[i];
            let hi = (v + half).div_euclid(base);
            x_lo[i] = v - hi * base;
            x_hi[i] = hi;
        }
        let c_lo = if is_leaf {
            tree.commit_leaf(&x_lo)
        } else {
            tree.commit_subtree(&x_lo, lvl)
        };
        let eq0_cur = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
        let eq1_cur = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
        let u_lo_p0 = eval_ring_poly_p0_32(&x_lo, &eq0_cur, fp0);
        let u_lo_p1 = eval_ring_poly_p1_32(&x_lo, &eq1_cur);
        tr.absorb_bytes(b"kt32_tag", &[1u8, shift]);
        c_lo.absorb_into(b"kt32_c_lo", tr);
        for v in &u_lo_p0 {
            tr.absorb_ext(b"kt32_u0", v, fp0);
        }
        for v in &u_lo_p1 {
            tr.absorb_gl2(b"kt32_u1", v);
        }
        let c_d = GlRingChallenge32::sample(tr, b"kt32_reset_c", ntt0_64, &tree.ntt64);
        *cur_x = fold_poly_vecs_z_32(&x_lo, &x_hi, &c_d);
        rounds.push(GlTail32Round::NormReset {
            shift,
            c_lo,
            u_lo_p0,
            u_lo_p1,
        });
    };

    for lvl in 0..tree.n_levels {
        // Note: skip reset before lvl == 0 (max|W_3| ~ 2^25 < 2^30) so lvl == 0 reuses `u_w2` for free!
        if lvl > 0 {
            let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(0);
            if max_abs > TAIL_MID_RESET_TRIGGER {
                do_reset(&mut cur_x, lvl, false, rem_vars, &mut rounds, tr);
            }
        }

        rem_vars -= 1;
        let half = cur_x.len() / 2;
        let (x_left, x_right) = cur_x.split_at(half);
        let (c_left_wire, c_left_abs) = if lvl == 0 {
            (None, u_w2.clone())
        } else {
            let cl = tree.commit_subtree(x_left, lvl + 1);
            (Some(cl.clone()), cl)
        };
        let eq0_low = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
        let eq1_low = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
        let u_left_p0 = eval_ring_poly_p0_32(x_left, &eq0_low, fp0);
        let u_left_p1 = eval_ring_poly_p1_32(x_left, &eq1_low);
        let u_right_p0_opt = if pt0[rem_vars].is_zero(fp0) {
            Some(eval_ring_poly_p0_32(x_right, &eq0_low, fp0))
        } else {
            None
        };
        let u_right_p1_opt = if pt1[rem_vars].is_zero() {
            Some(eval_ring_poly_p1_32(x_right, &eq1_low))
        } else {
            None
        };

        tr.absorb_bytes(b"kt32_tag", &[0u8]);
        c_left_abs.absorb_into(b"kt32_c_left", tr);
        for v in &u_left_p0 {
            tr.absorb_ext(b"kt32_l0", v, fp0);
        }
        for v in &u_left_p1 {
            tr.absorb_gl2(b"kt32_l1", v);
        }
        if let Some(ur) = &u_right_p0_opt {
            for v in ur {
                tr.absorb_ext(b"kt32_r0", v, fp0);
            }
        }
        if let Some(ur) = &u_right_p1_opt {
            for v in ur {
                tr.absorb_gl2(b"kt32_r1", v);
            }
        }
        let c_fold = GlRingChallenge32::sample(tr, b"kt32_fold_c", ntt0_64, &tree.ntt64);
        cur_x = fold_poly_vecs_z_32(x_left, x_right, &c_fold);
        rounds.push(GlTail32Round::BinaryFold {
            c_left: c_left_wire,
            u_left_p0,
            u_left_p1,
            u_right_p0_opt,
            u_right_p1_opt,
        });
    }

    // Ensure leaf strictly fits signed 20-bit (`|v| < 2^19`) AND `||leaf||_2^2 <= max_leaf_l2_sq` (`2^44`, 132b PQ!)
    for _ in 0..3 {
        let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(0);
        let l2_sq: u128 = cur_x
            .iter()
            .map(|&v| {
                let a = v.unsigned_abs() as u128;
                a * a
            })
            .fold(0u128, |a, b| a.saturating_add(b));
        if max_abs < TAIL_LEAF_MAX_ABS as u64 && l2_sq <= max_leaf_l2_sq {
            break;
        }
        do_reset(&mut cur_x, tree.n_levels, true, rem_vars, &mut rounds, tr);
    }

    GlTail32Opening {
        init_p0,
        init_p1,
        rounds,
        leaf: cur_x,
    }
}

#[allow(clippy::too_many_arguments)]
fn verify_gl_tail_32(
    tree: &GlTreeAjtai32,
    ntt0_64: &NttPlan,
    fp0: ExtFieldParams,
    u_w2: &GlSisNode,
    c_right_0: &GlSisNode,
    pt0: &[ExtElem],
    pt1: &[Gl2],
    claimed_p0: ExtElem,
    claimed_p1: Gl2,
    opening: &GlTail32Opening,
    tr: &mut Transcript,
    max_leaf_l2_sq: u128,
) -> Result<(), &'static str> {
    assert_eq!(tree.leaf_polys, TAIL_LEAF_POLYS_32);
    let total_vars = (tree.n_polys * TAIL_D).trailing_zeros() as usize;
    if pt0.len() != total_vars
        || pt1.len() != total_vars
        || opening.init_p0.len() != TAIL_D
        || opening.init_p1.len() != TAIL_D
        || opening.leaf.len() != TAIL_LEAF_LEN
    {
        return Err("kt32 dimension mismatch");
    }

    let eq0_d = build_eq_table_lsb(&pt0[..TAIL_LOG_D], fp0);
    let mut acc0 = ExtAcc::ZERO;
    for j in 0..TAIL_D {
        acc0.add_assign(eq0_d[j].mul(opening.init_p0[j], fp0), fp0.deg);
    }
    if acc0.finalize(fp0) != claimed_p0 {
        return Err("kt32 init_p0 eval mismatch");
    }
    let eq1_d = build_eq_table_gl2_lsb(&pt1[..TAIL_LOG_D]);
    let mut acc1 = Gl2Acc::ZERO;
    for j in 0..TAIL_D {
        acc1.add_assign(eq1_d[j].mul(opening.init_p1[j]));
    }
    if acc1.finalize() != claimed_p1 {
        return Err("kt32 init_p1 eval mismatch");
    }
    for v in &opening.init_p0 {
        tr.absorb_ext(b"kt32_i0", v, fp0);
    }
    for v in &opening.init_p1 {
        tr.absorb_gl2(b"kt32_i1", v);
    }

    let mut cur_root = tree.combine_binary(u_w2, c_right_0, 0);
    let mut cur_eval0 = opening.init_p0.clone();
    let mut cur_eval1 = opening.init_p1.clone();
    let mut lvl = 0usize;
    let mut rem_vars = total_vars;
    let mut resets = 0usize;

    for rd in &opening.rounds {
        match rd {
            GlTail32Round::NormReset {
                shift,
                c_lo,
                u_lo_p0,
                u_lo_p1,
            } => {
                resets += 1;
                let sh = *shift;
                if resets > 5
                    || !(8..=30).contains(&sh)
                    || c_lo.v.len() != KESTREL_N_SIS
                    || u_lo_p0.len() != TAIL_D
                    || u_lo_p1.len() != TAIL_D
                {
                    return Err("kt32 norm_reset invalid");
                }
                let base_u64 = 1u64 << sh;
                let inv_base_p0 = talon_math::field::ext_field::mod_inv_const(base_u64 % 12289, 12289) as u32;
                let inv_base_p0_ext = ExtElem::from_base(inv_base_p0, fp0);
                let inv_base_p1 = gl_inv(base_u64);
                let inv_base_p1_gl2 = Gl2::from_base(inv_base_p1);

                tr.absorb_bytes(b"kt32_tag", &[1u8, sh]);
                c_lo.absorb_into(b"kt32_c_lo", tr);
                for v in u_lo_p0 {
                    tr.absorb_ext(b"kt32_u0", v, fp0);
                }
                for v in u_lo_p1 {
                    tr.absorb_gl2(b"kt32_u1", v);
                }
                let c_d = GlRingChallenge32::sample(tr, b"kt32_reset_c", ntt0_64, &tree.ntt64);

                let c_hi = GlSisNode {
                    v: (0..KESTREL_N_SIS)
                        .map(|i| gl_mul(gl_sub(cur_root.v[i], c_lo.v[i]), inv_base_p1))
                        .collect(),
                };
                cur_root = tree.fold_nodes(c_lo, &c_hi, &c_d);

                let u_hi0: Vec<ExtElem> = (0..TAIL_D)
                    .map(|j| cur_eval0[j].sub(u_lo_p0[j], fp0).mul(inv_base_p0_ext, fp0))
                    .collect();
                let prod0 = ring_mul_ext_p0_32(&c_d.ntt0_64, &u_hi0, ntt0_64, fp0);
                for j in 0..TAIL_D {
                    cur_eval0[j] = u_lo_p0[j].add(prod0[j], fp0);
                }

                let u_hi1: Vec<Gl2> = (0..TAIL_D)
                    .map(|j| cur_eval1[j].sub(u_lo_p1[j]).mul(inv_base_p1_gl2))
                    .collect();
                let prod1 = ring_mul_gl2_32(&c_d.ntt1_64, &u_hi1, &tree.ntt64);
                for j in 0..TAIL_D {
                    cur_eval1[j] = u_lo_p1[j].add(prod1[j]);
                }
            }
            GlTail32Round::BinaryFold {
                c_left,
                u_left_p0,
                u_left_p1,
                u_right_p0_opt,
                u_right_p1_opt,
            } => {
                if lvl >= tree.n_levels || u_left_p0.len() != TAIL_D || u_left_p1.len() != TAIL_D {
                    return Err("kt32 binary_fold invalid");
                }
                rem_vars -= 1;
                let (cl_ref, c_right) = if lvl == 0 && resets == 0 {
                    if c_left.is_some() {
                        return Err("kt32 unexpected c_left at lvl=0");
                    }
                    (u_w2, c_right_0.clone())
                } else {
                    let cl = c_left.as_ref().ok_or("kt32 missing c_left")?;
                    if cl.v.len() != KESTREL_N_SIS {
                        return Err("kt32 c_left dim mismatch");
                    }
                    let cr = tree.reconstruct_right(&cur_root, cl, lvl);
                    (cl, cr)
                };

                let r0 = pt0[rem_vars];
                let one_m_r0 = ExtElem::one().sub(r0, fp0);
                let u_right0 = if let Some(inv_r0) = r0.inv(fp0) {
                    (0..TAIL_D)
                        .map(|j| {
                            cur_eval0[j]
                                .sub(one_m_r0.mul(u_left_p0[j], fp0), fp0)
                                .mul(inv_r0, fp0)
                        })
                        .collect()
                } else {
                    if cur_eval0 != *u_left_p0 {
                        return Err("kt32 r0=0 eval mismatch");
                    }
                    u_right_p0_opt.clone().ok_or("kt32 missing u_right_p0")?
                };

                let r1 = pt1[rem_vars];
                let one_m_r1 = Gl2::ONE.sub(r1);
                let u_right1 = if let Some(inv_r1) = r1.inv() {
                    (0..TAIL_D)
                        .map(|j| cur_eval1[j].sub(one_m_r1.mul(u_left_p1[j])).mul(inv_r1))
                        .collect()
                } else {
                    if cur_eval1 != *u_left_p1 {
                        return Err("kt32 r1=0 eval mismatch");
                    }
                    u_right_p1_opt.clone().ok_or("kt32 missing u_right_p1")?
                };

                tr.absorb_bytes(b"kt32_tag", &[0u8]);
                cl_ref.absorb_into(b"kt32_c_left", tr);
                for v in u_left_p0 {
                    tr.absorb_ext(b"kt32_l0", v, fp0);
                }
                for v in u_left_p1 {
                    tr.absorb_gl2(b"kt32_l1", v);
                }
                if let Some(ur) = u_right_p0_opt {
                    for v in ur {
                        tr.absorb_ext(b"kt32_r0", v, fp0);
                    }
                }
                if let Some(ur) = u_right_p1_opt {
                    for v in ur {
                        tr.absorb_gl2(b"kt32_r1", v);
                    }
                }
                let c_fold = GlRingChallenge32::sample(tr, b"kt32_fold_c", ntt0_64, &tree.ntt64);
                cur_root = tree.fold_nodes(cl_ref, &c_right, &c_fold);

                let prod0 = ring_mul_ext_p0_32(&c_fold.ntt0_64, &u_right0, ntt0_64, fp0);
                for j in 0..TAIL_D {
                    cur_eval0[j] = u_left_p0[j].add(prod0[j], fp0);
                }
                let prod1 = ring_mul_gl2_32(&c_fold.ntt1_64, &u_right1, &tree.ntt64);
                for j in 0..TAIL_D {
                    cur_eval1[j] = u_left_p1[j].add(prod1[j]);
                }
                lvl += 1;
            }
        }
    }
    if lvl != tree.n_levels {
        return Err("kt32 incomplete binary folds");
    }

    // Strict signed 21-bit wire bound (`|v| < 2^20`) AND L2 norm bound (`||leaf||_2 <= 2^22` -> 132.1b PQ!)
    let mut l2_sq: u128 = 0;
    for &v in &opening.leaf {
        if v < -TAIL_LEAF_MAX_ABS || v >= TAIL_LEAF_MAX_ABS {
            return Err("kt32 leaf exceeds 21-bit wire bound");
        }
        let av = v.unsigned_abs() as u128;
        l2_sq = l2_sq.saturating_add(av * av);
    }
    if l2_sq > max_leaf_l2_sq {
        return Err("kt32 leaf norm bound exceeded");
    }

    let got_root = tree.commit_leaf(&opening.leaf);
    if got_root != cur_root {
        return Err("kt32 leaf Module-SIS commitment mismatch");
    }
    let eq0_leaf = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
    if eval_ring_poly_p0_32(&opening.leaf, &eq0_leaf, fp0) != cur_eval0 {
        return Err("kt32 leaf p0 ring evaluation mismatch");
    }
    let eq1_leaf = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
    if eval_ring_poly_p1_32(&opening.leaf, &eq1_leaf) != cur_eval1 {
        return Err("kt32 leaf p1 ring evaluation mismatch");
    }
    Ok(())
}

// =============================================================================
// Full 2-Stage Kestrel PCS (`KestrelPcs`, `KestrelCommit`, `KestrelOpening`)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KestrelCommit {
    pub root: GlSisNode,
    pub digest: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct KestrelCommitState {
    pub comm: KestrelCommit,
    pub t_hat_slice: Vec<i64>,
}

/// Complete Full 2-Stage Kestrel Opening Proof (~55–58 KiB opening + ~7.3 KiB outer = **< 65 KiB at 32K!**).
#[derive(Clone, Debug)]
pub struct KestrelOpening {
    /// Stage 1: commitment to base-digit column evaluations `Z_1` (`3.00 KiB`)
    pub u_z1: GlSisNode,
    /// Stage 1->2 binding: level-2 `a3` commitment to `T_hat_2` (`3.00 KiB`)
    pub u_t2: GlSisNode,
    /// Bridge 1 linear sumchecks on `W_2`
    pub sc_b1_p0: SumcheckProofDeg2,
    pub sc_b1_p1: SumcheckProofDeg2Gl2,
    /// Stage 2: level-2 `a3` commitment to `Z_2` (`3.00 KiB`)
    pub u_z2: GlSisNode,
    /// Stage 2->3 binding: level-1 `a3` commitment to `w_2` (`3.00 KiB`; replaces `u_w3` AND tail lvl-0 `c_left`!)
    pub u_w2: GlSisNode,
    /// Bridge 2 linear sumchecks on `W_3`
    pub sc_b2_p0: SumcheckProofDeg2,
    pub sc_b2_p1: SumcheckProofDeg2Gl2,
    /// Tiny `d = 32` Goldilocks-only binary tail settling `W_3` (`<= 4,096` deg-32 polys) at `(r3_p0, r3_p1)`!
    pub tail: GlTail32Opening,
}

impl KestrelOpening {
    pub fn wire_bytes(&self) -> usize {
        let sz_nodes = 4 * GlSisNode::wire_bytes(); // u_z1, u_t2, u_z2, u_w2 (4 * 3.00 = 12.00 KiB)
        let sz_b1 = self.sc_b1_p0.rounds.len() * 2 * EXT_ELEM_WIRE_BYTES
            + 2 * EXT_ELEM_WIRE_BYTES
            + self.sc_b1_p1.wire_bytes();
        let sz_b2 = self.sc_b2_p0.rounds.len() * 2 * EXT_ELEM_WIRE_BYTES
            + 2 * EXT_ELEM_WIRE_BYTES
            + self.sc_b2_p1.wire_bytes();
        let sz_tail = self.tail.wire_bytes();
        sz_nodes + sz_b1 + sz_b2 + sz_tail
    }
}

pub struct KestrelPcs {
    pub s_len: usize,
    pub s_polys: usize,
    pub fp0: ExtFieldParams,
    pub ntt0_64: NttPlan,

    // Stage 1 shape (`d = 64`)
    pub r1: usize,
    pub m_per: usize,
    pub m1: usize,
    pub t1_polys: usize, // 32 * m1
    pub z1_polys: usize, // 32 * m1
    pub s1_half: usize,  // max(r1, 64 * m1)
    pub n_w2: usize,     // 2 * s1_half

    // Stage 2 shape (`d = 64` for `a2`, `d = 32` shared tree `a3` for `bt2, bz2, u_w2, tail`!)
    pub r2: usize,
    pub m2: usize,
    pub t2_polys: usize, // 32 * m2 (deg-64 polys)
    pub z2_polys: usize, // 32 * m2 (deg-64 polys)
    pub s2_half: usize,  // max(r2, 64 * m2) (deg-64 polys)
    pub n_w3: usize,     // 2 * s2_half (deg-64 polys -> 4 * s2_half deg-32 polys!)

    // Tree-Ajtai matrices (Goldilocks-only, `3.00 KiB/node`!)
    pub a1: GlTreeAjtai,    // n_polys = r1 (d = 64)
    pub b1: GlTreeAjtai,    // n_polys = t1_polys (d = 64)
    pub bz1: GlTreeAjtai,   // n_polys = z1_polys (d = 64)
    pub a2: GlTreeAjtai,    // n_polys = r2 (d = 64)
    /// Shared `d = 32` Tree-Ajtai (`n_polys_32 = 2 * n_w3`):
    /// - lvl 0: full `W_3`, lvl 1 left: `w_2` (`u_w2`), lvl 2: `T_hat_2` (`u_t2`) & `Z_2` (`u_z2`)!
    pub a3: GlTreeAjtai32,
}

impl KestrelPcs {
    pub fn setup(seed: [u8; 32], s_len: usize) -> Self {
        assert!(
            s_len.is_power_of_two() && s_len >= 4096,
            "KestrelPcs requires power-of-2 s_len >= 4096 (n_sigs >= 8)"
        );
        let s_polys = s_len / KESTREL_D;
        let mut m_per = 2usize;
        while m_per * 2 * 16 <= s_polys && (s_polys / (m_per * 2)) >= 64 * (4 * m_per) {
            m_per *= 2;
        }
        while s_polys / m_per < TREE_LEAF_POLYS && m_per > 1 {
            m_per /= 2;
        }
        let r1 = s_polys / m_per;
        let m1 = 4 * m_per;
        let t1_polys = KESTREL_KL_STRIDE * m1;
        let z1_polys = 32 * m1;
        let s1_half = r1.max(t1_polys + z1_polys).next_power_of_two();
        let n_w2 = 2 * s1_half;

        let mut m2 = 2usize;
        while m2 * 2 * TREE_LEAF_POLYS <= n_w2 && (n_w2 / (m2 * 2)) >= 64 * (m2 * 2) {
            m2 *= 2;
        }
        if m2 * 2 * TREE_LEAF_POLYS <= n_w2 {
            let cur_h = (n_w2 / m2).max(64 * m2);
            let nxt_h = (n_w2 / (m2 * 2)).max(64 * m2 * 2);
            if nxt_h <= cur_h {
                m2 *= 2;
            }
        }
        let r2 = n_w2 / m2;
        let t2_polys = KESTREL_KL_STRIDE * m2;
        let z2_polys = 32 * m2;
        let s2_half = r2.max(t2_polys + z2_polys).next_power_of_two();
        // Ensure `2 * n_w3 >= 4 * TAIL_LEAF_POLYS_32` so `a3.n_levels >= 2`!
        let n_w3 = (2 * s2_half).max(2 * TAIL_LEAF_POLYS_32);

        let a1 = GlTreeAjtai::setup(seed, 0xA100_0002, r1, TREE_LEAF_POLYS);
        let b1 = GlTreeAjtai::setup(seed, 0xB100_0002, t1_polys, TREE_LEAF_POLYS);
        let bz1 = GlTreeAjtai::setup(seed, 0xB101_0002, z1_polys, TREE_LEAF_POLYS);
        let a2 = GlTreeAjtai::setup(seed, 0xA200_0002, r2, TREE_LEAF_POLYS);
        let a3 = GlTreeAjtai32::setup(seed, 0xA300_0002, 2 * n_w3, TAIL_LEAF_POLYS_32);

        Self {
            s_len,
            s_polys,
            fp0: ExtFieldParams::F_12289,
            ntt0_64: NttPlan::new(12289, NTT_64),
            r1,
            m_per,
            m1,
            t1_polys,
            z1_polys,
            s1_half,
            n_w2,
            r2,
            m2,
            t2_polys,
            z2_polys,
            s2_half,
            n_w3,
            a1,
            b1,
            bz1,
            a2,
            a3,
        }
    }

    fn commit_stage1_cols(&self, cols: &[&[i64]]) -> Vec<i64> {
        let n_cols = cols.len();
        let col_stride = KESTREL_KL_STRIDE * KESTREL_D; // 32 * 64 = 2048
        let mut t_hat = vec![0i64; n_cols * col_stride];
        let nt = talon_math::config::num_threads()
            .min(n_cols)
            .max(1);
        let ch = (n_cols + nt - 1) / nt;
        talon_math::config::par_scope(|s| {
            for (tid, dst) in t_hat.chunks_mut(ch * col_stride).enumerate() {
                let start = tid * ch;
                let cnt = dst.len() / col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let col = cols[start + k];
                        let t_node = self.a1.commit_seq(col);
                        let out_col = &mut dst[k * col_stride..(k + 1) * col_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        t_hat
    }

    pub fn commit_witness(&self, s1: &[i64], s2: &[i64], e: &[i64]) -> KestrelCommitState {
        assert_eq!(s1.len(), self.s_len);
        assert_eq!(s2.len(), self.s_len);
        assert_eq!(e.len(), self.s_len);
        let col_len = self.r1 * KESTREL_D;
        let mut cols = Vec::with_capacity(3 * self.m_per);
        for vec in [s1, s2, e] {
            for j in 0..self.m_per {
                cols.push(&vec[j * col_len..(j + 1) * col_len]);
            }
        }
        let t_hat_w = self.commit_stage1_cols(&cols);
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        full_t[..t_hat_w.len()].copy_from_slice(&t_hat_w);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_w");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_w,
        }
    }

    /// Zero-padding compact witness commit taking `e_compact` (`4` ints per 512 scalars, ZERO `e_pad` allocation!).
    /// 100% bit-exact to `commit_witness(s1, s2, &e_pad)`!
    pub fn commit_witness_compact(&self, s1: &[i64], s2: &[i64], e_compact: &[i64]) -> KestrelCommitState {
        assert_eq!(s1.len(), self.s_len);
        assert_eq!(s2.len(), self.s_len);
        assert_eq!(e_compact.len(), (self.s_len / 512) * 4);
        let col_len = self.r1 * KESTREL_D;
        let e_col_len = (col_len / 512) * 4;
        let col_stride = KESTREL_KL_STRIDE * KESTREL_D;
        let n_cols = 3 * self.m_per;
        let mut t_hat_w = vec![0i64; n_cols * col_stride];
        let nt = talon_math::config::num_threads()
            .min(n_cols)
            .max(1);
        let ch = (n_cols + nt - 1) / nt;
        let m_per = self.m_per;
        talon_math::config::par_scope(|s| {
            for (tid, dst) in t_hat_w.chunks_mut(ch * col_stride).enumerate() {
                let start = tid * ch;
                let cnt = dst.len() / col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let c_idx = start + k;
                        let t_node = if c_idx < m_per {
                            self.a1.commit_seq(&s1[c_idx * col_len..(c_idx + 1) * col_len])
                        } else if c_idx < 2 * m_per {
                            let j = c_idx - m_per;
                            self.a1.commit_seq(&s2[j * col_len..(j + 1) * col_len])
                        } else {
                            let j = c_idx - 2 * m_per;
                            self.a1.commit_seq_sparse_e(&e_compact[j * e_col_len..(j + 1) * e_col_len])
                        };
                        let out_col = &mut dst[k * col_stride..(k + 1) * col_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        full_t[..t_hat_w.len()].copy_from_slice(&t_hat_w);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_w");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_w,
        }
    }

    pub fn commit_h(&self, h_centered: &[i64]) -> KestrelCommitState {
        assert_eq!(h_centered.len(), self.s_len);
        let col_len = self.r1 * KESTREL_D;
        let mut cols = Vec::with_capacity(self.m_per);
        for j in 0..self.m_per {
            cols.push(&h_centered[j * col_len..(j + 1) * col_len]);
        }
        let t_hat_h = self.commit_stage1_cols(&cols);
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        let offset = 3 * self.m_per * KESTREL_KL_STRIDE * KESTREL_D;
        full_t[offset..offset + t_hat_h.len()].copy_from_slice(&t_hat_h);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_h");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_h,
        }
    }

    /// High-speed compact epoch opening taking `e_compact` (`4` ints per 512 scalars, ZERO `e_pad` allocation!).
    /// Uses fused 3-point Stage-1 evaluation, NEON `i32` Stage-1 folding, stack-reduced `a2.commit_seq`,
    /// and parallel Stage-2 evaluation & folding. 100% bit-exact to `open_epoch`!
    #[allow(clippy::too_many_arguments)]
    pub fn open_epoch_compact(
        &self,
        s1: &[i64],
        s2: &[i64],
        e_compact: &[i64],
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        self.open_epoch_inner(s1, s2, None, Some(e_compact), h_centered, st_w, st_h, pt0, pt_h, pt1, tr)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_epoch(
        &self,
        s1: &[i64],
        s2: &[i64],
        e: &[i64],
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        self.open_epoch_inner(s1, s2, Some(e), None, h_centered, st_w, st_h, pt0, pt_h, pt1, tr)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_epoch_inner(
        &self,
        s1: &[i64],
        s2: &[i64],
        e_full: Option<&[i64]>,
        e_compact: Option<&[i64]>,
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        let prof = std::env::var_os("PEREGRINE_PROFILE").is_some();
        let t_k = std::time::Instant::now();
        let fp0 = self.fp0;
        let col_len = self.r1 * KESTREL_D;
        let e_col_len = (col_len / 512) * 4;
        let log_r1 = self.r1.trailing_zeros() as usize;
        let m_per = self.m_per;

        // ---- STAGE 1: Fused 3-point base-digit column evaluations `Z_1` & commit `u_z1` ----
        let eq_row0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_rowh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_row1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1]);

        let z_col_stride = 32 * KESTREL_D;
        let mut z1 = vec![0i64; self.z1_polys * KESTREL_D];
        let nt = talon_math::config::num_threads()
            .min(self.m1)
            .max(1);
        let ch_m1 = (self.m1 + nt - 1) / nt;
        talon_math::config::par_scope(|s| {
            let eq0_ref = &eq_row0;
            let eqh_ref = &eq_rowh;
            let eq1_ref = &eq_row1;
            for (tid, dst) in z1.chunks_mut(ch_m1 * z_col_stride).enumerate() {
                let start = tid * ch_m1;
                let cnt = dst.len() / z_col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let c_idx = start + k;
                        let out_col = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];
                        let (p0_poly, ph_poly, p1_poly) = if c_idx < m_per {
                            eval_col_p0_ph_p1_fused(
                                &s1[c_idx * col_len..(c_idx + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        } else if c_idx < 2 * m_per {
                            let j = c_idx - m_per;
                            eval_col_p0_ph_p1_fused(
                                &s2[j * col_len..(j + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        } else if c_idx < 3 * m_per {
                            let j = c_idx - 2 * m_per;
                            if let Some(ec) = e_compact {
                                eval_col_sparse_e_fused(
                                    &ec[j * e_col_len..(j + 1) * e_col_len],
                                    eq0_ref,
                                    eqh_ref,
                                    eq1_ref,
                                    fp0,
                                )
                            } else {
                                let ef = e_full.unwrap();
                                eval_col_p0_ph_p1_fused(
                                    &ef[j * col_len..(j + 1) * col_len],
                                    eq0_ref,
                                    eqh_ref,
                                    eq1_ref,
                                    fp0,
                                )
                            }
                        } else {
                            let j = c_idx - 3 * m_per;
                            eval_col_p0_ph_p1_fused(
                                &h_centered[j * col_len..(j + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        };
                        for coef in 0..KESTREL_D {
                            for d in 0..10 {
                                out_col[d * KESTREL_D + coef] = center_12289(p0_poly[coef].c[d]);
                                out_col[(10 + d) * KESTREL_D + coef] = center_12289(ph_poly[coef].c[d]);
                            }
                            let d0 = gadget_decompose_u64(p1_poly[coef].c0);
                            let d1 = gadget_decompose_u64(p1_poly[coef].c1);
                            for l in 0..KESTREL_ELL {
                                out_col[(20 + l) * KESTREL_D + coef] = d0[l];
                                out_col[(24 + l) * KESTREL_D + coef] = d1[l];
                            }
                        }
                    }
                });
            }
        });

        let u_z1 = self.bz1.commit(&z1);
        u_z1.absorb_into(b"kestrel_u_z1", tr);
        let ms_z1 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        let c1 = GlRingChallenge64::sample_vec(tr, b"kestrel_c1", self.m1);

        // NEON `i32` Stage-1 folding (accumulates unreduced across ALL `m1` cols, reduces mod `f_64` ONCE/row!)
        let mut w1 = vec![0i64; self.r1 * KESTREL_D];
        let nt_r = talon_math::config::num_threads()
            .min(self.r1 / 16)
            .max(1);
        let ch_r = (self.r1 + nt_r - 1) / nt_r;
        talon_math::config::par_scope(|s| {
            let c1_ref = &c1;
            for (tid, dst) in w1.chunks_mut(ch_r * KESTREL_D).enumerate() {
                let row_start = tid * ch_r;
                let row_cnt = dst.len() / KESTREL_D;
                s.spawn(move || {
                    let mut w32 = [0i32; 128];
                    let mut w64 = [0i64; 128];
                    for lr in 0..row_cnt {
                        let row = row_start + lr;
                        let r_off = row * KESTREL_D;
                        w32.fill(0);
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &s1[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[j].coeffs,
                            );
                        }
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &s2[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[m_per + j].coeffs,
                            );
                        }
                        if let Some(ec) = e_compact {
                            if row % 8 == 0 {
                                let sig_in_col = row / 8;
                                for j in 0..m_per {
                                    let off = j * e_col_len + sig_in_col * 4;
                                    ring_mac_unreduced_e4_i32_64(
                                        &mut w32,
                                        &ec[off..off + 4],
                                        &c1_ref[2 * m_per + j].coeffs,
                                    );
                                }
                            }
                        } else {
                            let ef = e_full.unwrap();
                            for j in 0..m_per {
                                ring_mac_unreduced_i32_64(
                                    &mut w32,
                                    &ef[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                    &c1_ref[2 * m_per + j].coeffs,
                                );
                            }
                        }
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &h_centered[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[3 * m_per + j].coeffs,
                            );
                        }
                        for t in 0..128 {
                            w64[t] = w32[t] as i64;
                        }
                        reduce_mod_f64_i64(&mut w64);
                        dst[lr * KESTREL_D..(lr + 1) * KESTREL_D].copy_from_slice(&w64[..KESTREL_D]);
                    }
                });
            }
        });

        let mut w2 = vec![0i64; self.n_w2 * KESTREL_D];
        w2[..self.r1 * KESTREL_D].copy_from_slice(&w1);
        let t1_off = self.s1_half * KESTREL_D;
        let t1_w_len = st_w.t_hat_slice.len();
        w2[t1_off..t1_off + t1_w_len].copy_from_slice(&st_w.t_hat_slice);
        w2[t1_off + t1_w_len..t1_off + t1_w_len + st_h.t_hat_slice.len()]
            .copy_from_slice(&st_h.t_hat_slice);
        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        w2[z1_off..z1_off + z1.len()].copy_from_slice(&z1);
        drop((w1, z1));

        // ---- BIND `W_2` BEFORE BRIDGE 1 via `a3` level-2 commitment `u_t2` (ZERO nested threads!) ----
        let col2_len = self.r2 * KESTREL_D;
        let col2_stride = KESTREL_KL_STRIDE * KESTREL_D;
        let qtr_w3_len = (self.n_w3 / 4) * KESTREL_D; // exact level-2 subtree length in scalars!
        let mut t_hat_2_pad = vec![0i64; qtr_w3_len];
        talon_math::config::par_scope(|s| {
            let w2_ref = &w2;
            let nt2 = talon_math::config::num_threads()
                .min(self.m2)
                .max(1);
            let ch2 = (self.m2 + nt2 - 1) / nt2;
            let active_slice = &mut t_hat_2_pad[..self.t2_polys * KESTREL_D];
            for (tid, dst) in active_slice.chunks_mut(ch2 * col2_stride).enumerate() {
                let start = tid * ch2;
                let cnt = dst.len() / col2_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let col = &w2_ref[(start + k) * col2_len..(start + k + 1) * col2_len];
                        let t_node = self.a2.commit_seq(col);
                        let out_col = &mut dst[k * col2_stride..(k + 1) * col2_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        let u_t2 = self.a3.commit_subtree(&t_hat_2_pad, 2);
        u_t2.absorb_into(b"kestrel_u_t2", tr);
        let ms_w1_t2 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        // ---- BRIDGE 1 ----
        let gamma_row0 = tr.challenge_ext_vec(b"kb1_gr0", KESTREL_D, fp0);
        let gamma_rowh = tr.challenge_ext_vec(b"kb1_grh", KESTREL_D, fp0);
        let eta_0 = tr.challenge_ext_vec(b"kb1_eta0", 4, fp0);
        let l1_p0 = self.build_bridge1_l_p0(pt0, pt_h, &c1, &gamma_row0, &gamma_rowh, &eta_0);
        let (sc_b1_p0, pt2_p0) = prove_deg2_small(l1_p0, &w2, fp0, tr, b"kb1_sc0");

        let alpha_b1 = sample_alpha_64(tr, b"kb1_ab1");
        let alpha_bz1 = sample_alpha_64(tr, b"kb1_abz1");
        let alpha_a1 = sample_alpha_64(tr, b"kb1_aa1");
        let gamma_row1 = tr.challenge_gl2_vec(b"kb1_gr1", KESTREL_D);
        let eta_1 = tr.challenge_gl2_vec(b"kb1_eta1", 3);
        let l1_p1 = self.build_bridge1_l_p1(
            pt1,
            &c1,
            &alpha_b1,
            &alpha_bz1,
            &alpha_a1,
            &gamma_row1,
            &eta_1,
        );
        let (sc_b1_p1, pt2_p1) = prove_deg2_gl2_small(l1_p1, &w2, tr, b"kb1_sc1");
        let ms_b1 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        // ---- STAGE 2: Parallel `Z_2` -> `u_z2`, parallel fold `W_2 -> w_2` -> `u_w2`! ----
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq2_row0 = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2], fp0);
        let eq2_row1 = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2]);
        let mut z2_pad = vec![0i64; qtr_w3_len];
        {
            let nt2 = talon_math::config::num_threads()
                .min(self.m2)
                .max(1);
            let ch2 = (self.m2 + nt2 - 1) / nt2;
            let active_z2 = &mut z2_pad[..self.m2 * z_col_stride];
            let w2_ref = &w2;
            let eq0_ref = &eq2_row0;
            let eq1_ref = &eq2_row1;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in active_z2.chunks_mut(ch2 * z_col_stride).enumerate() {
                    let start = tid * ch2;
                    let cnt = dst.len() / z_col_stride;
                    s.spawn(move || {
                        for k in 0..cnt {
                            let j = start + k;
                            let col = &w2_ref[j * col2_len..(j + 1) * col2_len];
                            let out_col = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];
                            let p0_poly = eval_ring_poly_p0_64(col, eq0_ref, fp0);
                            let p1_poly = eval_ring_poly_p1_64(col, eq1_ref);
                            for coef in 0..KESTREL_D {
                                for d in 0..10 {
                                    out_col[d * KESTREL_D + coef] = center_12289(p0_poly[coef].c[d]);
                                }
                                let d0 = gadget_decompose_u64(p1_poly[coef].c0);
                                let d1 = gadget_decompose_u64(p1_poly[coef].c1);
                                for l in 0..KESTREL_ELL {
                                    out_col[(10 + l) * KESTREL_D + coef] = d0[l];
                                    out_col[(14 + l) * KESTREL_D + coef] = d1[l];
                                }
                            }
                        }
                    });
                }
            });
        }
        let u_z2 = self.a3.commit_subtree(&z2_pad, 2);
        u_z2.absorb_into(b"kestrel_u_z2", tr);

        let c2 = GlRingChallenge64::sample_vec(tr, b"kestrel_c2", self.m2);
        let half_w3_len = (self.n_w3 / 2) * KESTREL_D;
        let mut w3 = vec![0i64; self.n_w3 * KESTREL_D];
        {
            let nt_r2 = talon_math::config::num_threads()
                .min(self.r2 / 8)
                .max(1);
            let ch_r2 = (self.r2 + nt_r2 - 1) / nt_r2;
            let w2_ref = &w2;
            let c2_ref = &c2;
            let m2 = self.m2;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in w3[..self.r2 * KESTREL_D].chunks_mut(ch_r2 * KESTREL_D).enumerate() {
                    let r_start = tid * ch_r2;
                    let r_cnt = dst.len() / KESTREL_D;
                    s.spawn(move || {
                        for lr in 0..r_cnt {
                            let r_off = (r_start + lr) * KESTREL_D;
                            let dst_poly = &mut dst[lr * KESTREL_D..(lr + 1) * KESTREL_D];
                            for j in 0..m2 {
                                let src = &w2_ref[j * col2_len + r_off..j * col2_len + r_off + KESTREL_D];
                                ring_mac_z_64(dst_poly, src, &c2_ref[j].coeffs);
                            }
                        }
                    });
                }
            });
        }
        drop(w2);
        w3[half_w3_len..half_w3_len + qtr_w3_len].copy_from_slice(&t_hat_2_pad);
        w3[half_w3_len + qtr_w3_len..].copy_from_slice(&z2_pad);
        drop((t_hat_2_pad, z2_pad));

        // Commit ONLY the left half of `W_3` (`w_2` padded) at level 1 -> `u_w2`!
        // Verifier derives `u_w3 = M_0[0]*u_w2 + (M_0[1]*u_t2 + u_z2)` AND skips `c_left` at tail lvl 0!
        let u_w2 = self.a3.commit_subtree(&w3[..half_w3_len], 1);
        u_w2.absorb_into(b"kestrel_u_w2", tr);

        // ---- BRIDGE 2 ----
        let gamma2_row0 = tr.challenge_ext_vec(b"kb2_gr0", KESTREL_D, fp0);
        let eta2_0 = tr.challenge_ext(b"kb2_eta0", fp0);
        let l2_p0 = self.build_bridge2_l_p0(&pt2_p0, &c2, &gamma2_row0, eta2_0);
        let (sc_b2_p0, pt3_p0) = prove_deg2_small(l2_p0, &w3, fp0, tr, b"kb2_sc0");

        let alpha_bt2 = sample_alpha_32(tr, b"kb2_abt2");
        let alpha_bz2 = sample_alpha_32(tr, b"kb2_abz2");
        let alpha_a2 = sample_alpha_64(tr, b"kb2_aa2");
        let gamma2_row1 = tr.challenge_gl2_vec(b"kb2_gr1", KESTREL_D);
        let eta2_1 = tr.challenge_gl2(b"kb2_eta1");
        let l2_p1 = self.build_bridge2_l_p1(
            &pt2_p1,
            &c2,
            &alpha_bt2,
            &alpha_bz2,
            &alpha_a2,
            &gamma2_row1,
            eta2_1,
        );
        let (sc_b2_p1, pt3_p1) = prove_deg2_gl2_small(l2_p1, &w3, tr, b"kb2_sc1");

        // ---- TINY `d = 32` BINARY TAIL ON `W_3` (FREE LEVEL-0 COMMITMENT!) ----
        let tail = open_gl_tail_32(
            &self.a3,
            &self.ntt0_64,
            fp0,
            &w3,
            &pt3_p0,
            &pt3_p1,
            &u_w2,
            tr,
            KESTREL_MAX_LEAF_L2_SQ,
        );
        if prof && self.s_len >= 16_000_000 {
            let ms_s2_tail = t_k.elapsed().as_secs_f64() * 1000.0;
            eprintln!("    [kestrel breakdown] z1+u_z1={:.1}ms | w1+u_t2={:.1}ms | bridge1={:.1}ms | s2+b2+tail={:.1}ms", ms_z1, ms_w1_t2, ms_b1, ms_s2_tail);
        }

        KestrelOpening {
            u_z1,
            u_t2,
            sc_b1_p0,
            sc_b1_p1,
            u_z2,
            u_w2,
            sc_b2_p0,
            sc_b2_p1,
            tail,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_epoch(
        &self,
        comm_w: &KestrelCommit,
        comm_h: &KestrelCommit,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        claimed_p0: [ExtElem; 3],
        claimed_h: ExtElem,
        claimed_p1: [Gl2; 3],
        opening: &KestrelOpening,
        tr: &mut Transcript,
        max_leaf_l2_sq: u128,
    ) -> Result<(), &'static str> {
        let fp0 = self.fp0;
        let s_vars = self.s_len.trailing_zeros() as usize;
        if pt0.len() != s_vars
            || pt_h.len() != s_vars
            || pt1.len() != s_vars
            || opening.u_z1.v.len() != KESTREL_N_SIS
            || opening.u_t2.v.len() != KESTREL_N_SIS
            || opening.u_z2.v.len() != KESTREL_N_SIS
            || opening.u_w2.v.len() != KESTREL_N_SIS
        {
            return Err("kestrel dimension mismatch");
        }

        // ---- STAGE 1 Replay ----
        opening.u_z1.absorb_into(b"kestrel_u_z1", tr);
        let c1 = GlRingChallenge64::sample_vec(tr, b"kestrel_c1", self.m1);
        opening.u_t2.absorb_into(b"kestrel_u_t2", tr);

        // ---- BRIDGE 1 ----
        let gamma_row0 = tr.challenge_ext_vec(b"kb1_gr0", KESTREL_D, fp0);
        let gamma_rowh = tr.challenge_ext_vec(b"kb1_grh", KESTREL_D, fp0);
        let eta_0 = tr.challenge_ext_vec(b"kb1_eta0", 4, fp0);
        let claim_b1_p0 = eta_0[0]
            .mul(claimed_p0[0], fp0)
            .add(eta_0[1].mul(claimed_p0[1], fp0), fp0)
            .add(eta_0[2].mul(claimed_p0[2], fp0), fp0)
            .add(eta_0[3].mul(claimed_h, fp0), fp0);
        let pt2_p0 = verify_deg2(claim_b1_p0, &opening.sc_b1_p0, fp0, tr, b"kb1_sc0")?;
        let got_l1_p0 = self.eval_bridge1_l_p0(pt0, pt_h, &c1, &gamma_row0, &gamma_rowh, &eta_0, &pt2_p0);
        if opening.sc_b1_p0.final_a != got_l1_p0 {
            return Err("kestrel bridge1 p0 weight mismatch");
        }
        let v2_p0 = opening.sc_b1_p0.final_b;

        let alpha_b1 = sample_alpha_64(tr, b"kb1_ab1");
        let alpha_bz1 = sample_alpha_64(tr, b"kb1_abz1");
        let alpha_a1 = sample_alpha_64(tr, b"kb1_aa1");
        let gamma_row1 = tr.challenge_gl2_vec(b"kb1_gr1", KESTREL_D);
        let eta_1 = tr.challenge_gl2_vec(b"kb1_eta1", 3);
        let comm_sum = comm_w.root.add(&comm_h.root);
        let claim_b1_p1 = comm_sum
            .dot_alpha_64(&alpha_b1)
            .add(opening.u_z1.dot_alpha_64(&alpha_bz1))
            .add(eta_1[0].mul(claimed_p1[0]))
            .add(eta_1[1].mul(claimed_p1[1]))
            .add(eta_1[2].mul(claimed_p1[2]));
        let pt2_p1 = verify_deg2_gl2(claim_b1_p1, &opening.sc_b1_p1, tr, b"kb1_sc1")?;
        let got_l1_p1 = self.eval_bridge1_l_p1(
            pt1,
            &c1,
            &alpha_b1,
            &alpha_bz1,
            &alpha_a1,
            &gamma_row1,
            &eta_1,
            &pt2_p1,
        );
        if opening.sc_b1_p1.final_a != got_l1_p1 {
            return Err("kestrel bridge1 p1 weight mismatch");
        }
        let v2_p1 = opening.sc_b1_p1.final_b;

        // ---- STAGE 2 Replay ----
        opening.u_z2.absorb_into(b"kestrel_u_z2", tr);
        let c2 = GlRingChallenge64::sample_vec(tr, b"kestrel_c2", self.m2);
        opening.u_w2.absorb_into(b"kestrel_u_w2", tr);

        // ---- BRIDGE 2 ----
        let gamma2_row0 = tr.challenge_ext_vec(b"kb2_gr0", KESTREL_D, fp0);
        let eta2_0 = tr.challenge_ext(b"kb2_eta0", fp0);
        let claim_b2_p0 = eta2_0.mul(v2_p0, fp0);
        let pt3_p0 = verify_deg2(claim_b2_p0, &opening.sc_b2_p0, fp0, tr, b"kb2_sc0")?;
        let got_l2_p0 = self.eval_bridge2_l_p0(&pt2_p0, &c2, &gamma2_row0, eta2_0, &pt3_p0);
        if opening.sc_b2_p0.final_a != got_l2_p0 {
            return Err("kestrel bridge2 p0 weight mismatch");
        }
        let v3_p0 = opening.sc_b2_p0.final_b;

        let alpha_bt2 = sample_alpha_32(tr, b"kb2_abt2");
        let alpha_bz2 = sample_alpha_32(tr, b"kb2_abz2");
        let alpha_a2 = sample_alpha_64(tr, b"kb2_aa2");
        let gamma2_row1 = tr.challenge_gl2_vec(b"kb2_gr1", KESTREL_D);
        let eta2_1 = tr.challenge_gl2(b"kb2_eta1");
        let claim_b2_p1 = opening
            .u_t2
            .dot_alpha_32(&alpha_bt2)
            .add(opening.u_z2.dot_alpha_32(&alpha_bz2))
            .add(eta2_1.mul(v2_p1));
        let pt3_p1 = verify_deg2_gl2(claim_b2_p1, &opening.sc_b2_p1, tr, b"kb2_sc1")?;
        let got_l2_p1 = self.eval_bridge2_l_p1(
            &pt2_p1,
            &c2,
            &alpha_bt2,
            &alpha_bz2,
            &alpha_a2,
            &gamma2_row1,
            eta2_1,
            &pt3_p1,
        );
        if opening.sc_b2_p1.final_a != got_l2_p1 {
            return Err("kestrel bridge2 p1 weight mismatch");
        }
        let v3_p1 = opening.sc_b2_p1.final_b;

        // ---- TINY `d = 32` BINARY TAIL VERIFICATION (FREE `u_w3` & LVL-0 `c_left`!) ----
        let c_right_0 = self.a3.combine_binary(&opening.u_t2, &opening.u_z2, 1);
        verify_gl_tail_32(
            &self.a3,
            &self.ntt0_64,
            fp0,
            &opening.u_w2,
            &c_right_0,
            &pt3_p0,
            &pt3_p1,
            v3_p0,
            v3_p1,
            &opening.tail,
            tr,
            max_leaf_l2_sq,
        )
    }

    // -------------------------------------------------------------------------
    // Exact Bridge 1 & Bridge 2 Linear Weight Builders & O(log N) Evaluators
    // -------------------------------------------------------------------------

    fn build_bridge1_l_p0(
        &self,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        c1: &[GlRingChallenge64],
        gamma_row0: &[ExtElem],
        gamma_rowh: &[ExtElem],
        eta_0: &[ExtElem],
    ) -> Vec<ExtElem> {
        let fp0 = self.fp0;
        let log_r1 = self.r1.trailing_zeros() as usize;
        let eq_inner0 = build_eq_table_lsb(&pt0[..KESTREL_LOG_D], fp0);
        let eq_row0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_col0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D + log_r1..], fp0);

        let eq_innerh = build_eq_table_lsb(&pt_h[..KESTREL_LOG_D], fp0);
        let eq_rowh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_colh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D + log_r1..], fp0);

        let mut l_vec = vec![ExtElem::ZERO; self.n_w2 * KESTREL_D];
        for i in 0..self.r1 {
            let e0 = eq_row0[i];
            let eh = eq_rowh[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = e0.mul(gamma_row0[coef], fp0).add(eh.mul(gamma_rowh[coef], fp0), fp0);
            }
        }
        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let z_col_stride = 32 * KESTREL_D;
        let nt = talon_math::config::num_threads()
            .min(self.m1)
            .max(1);
        let ch_m = (self.m1 + nt - 1) / nt;
        let z1_slice = &mut l_vec[z1_off..z1_off + self.m1 * z_col_stride];
        let m_per = self.m_per;
        talon_math::config::par_scope(|s| {
            let eq_i0 = &eq_inner0;
            let eq_c0 = &eq_col0;
            let eq_ih = &eq_innerh;
            let eq_ch = &eq_colh;
            for (tid, dst) in z1_slice.chunks_mut(ch_m * z_col_stride).enumerate() {
                let start = tid * ch_m;
                let cnt = dst.len() / z_col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let j = start + k;
                        let adj0 = ring_mul_adjoint_small_ext_64(&c1[j].coeffs, gamma_row0, fp0);
                        let adjh = ring_mul_adjoint_small_ext_64(&c1[j].coeffs, gamma_rowh, fp0);
                        let slice_id = j / m_per;
                        let local_j = j % m_per;
                        let col_dst = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];

                        let claim_s0 = if slice_id < 3 {
                            Some(eta_0[slice_id].mul(eq_c0[local_j], fp0))
                        } else {
                            None
                        };
                        let mut base_vec0 = [ExtElem::ZERO; KESTREL_D];
                        for coef in 0..KESTREL_D {
                            let mut v = adj0[coef].neg(fp0);
                            if let Some(cs) = claim_s0 {
                                v = v.add(cs.mul(eq_i0[coef], fp0), fp0);
                            }
                            base_vec0[coef] = v;
                        }
                        for d in 0..10 {
                            let bd = bases[d];
                            let slot_off = d * KESTREL_D;
                            for coef in 0..KESTREL_D {
                                col_dst[slot_off + coef] = base_vec0[coef].mul(bd, fp0);
                            }
                        }

                        let claim_sh = if slice_id == 3 {
                            Some(eta_0[3].mul(eq_ch[local_j], fp0))
                        } else {
                            None
                        };
                        let mut base_vech = [ExtElem::ZERO; KESTREL_D];
                        for coef in 0..KESTREL_D {
                            let mut v = adjh[coef].neg(fp0);
                            if let Some(cs) = claim_sh {
                                v = v.add(cs.mul(eq_ih[coef], fp0), fp0);
                            }
                            base_vech[coef] = v;
                        }
                        for d in 0..10 {
                            let bd = bases[d];
                            let slot_off = (10 + d) * KESTREL_D;
                            for coef in 0..KESTREL_D {
                                col_dst[slot_off + coef] = base_vech[coef].mul(bd, fp0);
                            }
                        }
                    }
                });
            }
        });
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge1_l_p0(
        &self,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        c1: &[GlRingChallenge64],
        gamma_row0: &[ExtElem],
        gamma_rowh: &[ExtElem],
        eta_0: &[ExtElem],
        r: &[ExtElem],
    ) -> ExtElem {
        let fp0 = self.fp0;
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_lsb(r_inner, fp0);
        let log_r1 = self.r1.trailing_zeros() as usize;
        let log_m1 = self.m1.trailing_zeros() as usize;
        let log_mper = self.m_per.trailing_zeros() as usize;

        let w1_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + log_r1..total_vars - 1], fp0);
        let w1_sel = ExtElem::one().sub(b_top, fp0).mul(w1_pad, fp0);
        let mut g0_dot = ExtElem::ZERO;
        let mut gh_dot = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            g0_dot = g0_dot.add(eq_r_inner[coef].mul(gamma_row0[coef], fp0), fp0);
            gh_dot = gh_dot.add(eq_r_inner[coef].mul(gamma_rowh[coef], fp0), fp0);
        }
        let eq_r_w1_0 = eval_eq_lsb(
            &pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            fp0,
        );
        let eq_r_w1_h = eval_eq_lsb(
            &pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            fp0,
        );
        let term_w1 = w1_sel.mul(eq_r_w1_0.mul(g0_dot, fp0).add(eq_r_w1_h.mul(gh_dot, fp0), fp0), fp0);

        let z1_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + 5 + log_m1..total_vars - 2], fp0);
        let z1_sel = b_top.mul(b_mid, fp0).mul(z1_pad, fp0);
        let eq_slot = build_eq_table_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5], fp0);
        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m1];
        let eq_j = build_eq_table_lsb(r_j, fp0);

        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let mut basis_sum0 = ExtElem::ZERO;
        let mut basis_sumh = ExtElem::ZERO;
        for d in 0..10 {
            basis_sum0 = basis_sum0.add(eq_slot[d].mul(bases[d], fp0), fp0);
            basis_sumh = basis_sumh.add(eq_slot[10 + d].mul(bases[d], fp0), fp0);
        }

        let mut c_bar = [ExtElem::ZERO; KESTREL_D];
        for j in 0..self.m1 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c1[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64, fp0), fp0);
                }
            }
        }
        let adj0_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma_row0, fp0);
        let adjh_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma_rowh, fp0);
        let mut dot_adj0 = ExtElem::ZERO;
        let mut dot_adjh = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj0 = dot_adj0.add(eq_r_inner[coef].mul(adj0_bar[coef], fp0), fp0);
            dot_adjh = dot_adjh.add(eq_r_inner[coef].mul(adjh_bar[coef], fp0), fp0);
        }
        let neg_row_terms = basis_sum0
            .mul(dot_adj0, fp0)
            .add(basis_sumh.mul(dot_adjh, fp0), fp0)
            .neg(fp0);

        let eq_slice = build_eq_table_lsb(&r_j[log_mper..log_mper + 2], fp0);
        let eta_012 = eq_slice[0]
            .mul(eta_0[0], fp0)
            .add(eq_slice[1].mul(eta_0[1], fp0), fp0)
            .add(eq_slice[2].mul(eta_0[2], fp0), fp0);
        let claim0_term = basis_sum0
            .mul(eta_012, fp0)
            .mul(eval_eq_lsb(&pt0[KESTREL_LOG_D + log_r1..], &r_j[..log_mper], fp0), fp0)
            .mul(eval_eq_lsb(&pt0[..KESTREL_LOG_D], r_inner, fp0), fp0);
        let claimh_term = basis_sumh
            .mul(eq_slice[3].mul(eta_0[3], fp0), fp0)
            .mul(eval_eq_lsb(&pt_h[KESTREL_LOG_D + log_r1..], &r_j[..log_mper], fp0), fp0)
            .mul(eval_eq_lsb(&pt_h[..KESTREL_LOG_D], r_inner, fp0), fp0);

        let term_z1 = z1_sel.mul(neg_row_terms.add(claim0_term, fp0).add(claimh_term, fp0), fp0);
        term_w1.add(term_z1, fp0)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bridge1_l_p1(
        &self,
        pt1: &[Gl2],
        c1: &[GlRingChallenge64],
        alpha_b1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_bz1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_a1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma_row1: &[Gl2],
        eta_1: &[Gl2],
    ) -> Vec<Gl2> {
        let log_r1 = self.r1.trailing_zeros() as usize;
        let eq_inner1 = build_eq_table_gl2_lsb(&pt1[..KESTREL_LOG_D]);
        let eq_row1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1]);
        let eq_col1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D + log_r1..]);
        let u_gen = Gl2 { c0: 0, c1: 1 };

        let (l_a1, l_b1, l_bz1) = talon_math::config::par_join3(
            || self.a1.expand_transpose(alpha_a1),
            || self.b1.expand_transpose(alpha_b1),
            || self.bz1.expand_transpose(alpha_bz1),
        );

        let mut l_vec = vec![Gl2::ZERO; self.n_w2 * KESTREL_D];
        talon_math::config::par_for_chunks_mut(&mut l_vec[..self.r1 * KESTREL_D], KESTREL_D, |i, dst| {
            let e1 = eq_row1[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                dst[coef] = l_a1[off + coef].add(e1.mul(gamma_row1[coef]));
            }
        });

        let t1_off = self.s1_half * KESTREL_D;
        l_vec[t1_off..t1_off + l_b1.len()].copy_from_slice(&l_b1);
        let t_col_stride = KESTREL_KL_STRIDE * KESTREL_D;
        talon_math::config::par_for_chunks_mut(
            &mut l_vec[t1_off..t1_off + self.m1 * t_col_stride],
            t_col_stride,
            |j, col_dst| {
                for kap in 0..KESTREL_KAPPA {
                    let adj = ring_mul_adjoint_small_gl2_64(&c1[j].coeffs, &alpha_a1[kap]);
                    for l in 0..KESTREL_ELL {
                        let g_pow = GADGET_POWS[l];
                        let off = (kap * KESTREL_ELL + l) * KESTREL_D;
                        for coef in 0..KESTREL_D {
                            col_dst[off + coef] = col_dst[off + coef].sub(adj[coef].scale_base(g_pow));
                        }
                    }
                }
            },
        );

        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        l_vec[z1_off..z1_off + l_bz1.len()].copy_from_slice(&l_bz1);
        let z_col_stride = 32 * KESTREL_D;
        let m_per = self.m_per;
        talon_math::config::par_for_chunks_mut(
            &mut l_vec[z1_off..z1_off + self.m1 * z_col_stride],
            z_col_stride,
            |j, col_dst| {
                let adj1 = ring_mul_adjoint_small_gl2_64(&c1[j].coeffs, gamma_row1);
                let slice_id = j / m_per;
                let local_j = j % m_per;
                let claim_s = if slice_id < 3 {
                    Some(eta_1[slice_id].mul(eq_col1[local_j]))
                } else {
                    None
                };
                for l in 0..KESTREL_ELL {
                    let g_pow = GADGET_POWS[l];
                    let off_c0 = (20 + l) * KESTREL_D;
                    let off_c1 = (24 + l) * KESTREL_D;
                    for coef in 0..KESTREL_D {
                        let mut delta = adj1[coef].neg();
                        if let Some(cs) = claim_s {
                            delta = delta.add(cs.mul(eq_inner1[coef]));
                        }
                        let d_scaled = delta.scale_base(g_pow);
                        col_dst[off_c0 + coef] = col_dst[off_c0 + coef].add(d_scaled);
                        col_dst[off_c1 + coef] = col_dst[off_c1 + coef].add(d_scaled.mul(u_gen));
                    }
                }
            },
        );
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge1_l_p1(
        &self,
        pt1: &[Gl2],
        c1: &[GlRingChallenge64],
        alpha_b1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_bz1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_a1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma_row1: &[Gl2],
        eta_1: &[Gl2],
        r: &[Gl2],
    ) -> Gl2 {
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_gl2_lsb(r_inner);
        let u_gen = Gl2 { c0: 0, c1: 1 };
        let log_r1 = self.r1.trailing_zeros() as usize;
        let log_m1 = self.m1.trailing_zeros() as usize;
        let log_mper = self.m_per.trailing_zeros() as usize;

        let r_a1 = &r[..KESTREL_LOG_D + log_r1];
        let r_tz1 = &r[..KESTREL_LOG_D + 5 + log_m1];
        let (a1_ev, b1_ev, bz1_ev) = talon_math::config::par_join3(
            || self.a1.eval_transpose_at(alpha_a1, r_a1),
            || self.b1.eval_transpose_at(alpha_b1, r_tz1),
            || self.bz1.eval_transpose_at(alpha_bz1, r_tz1),
        );

        let w1_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + log_r1..total_vars - 1]);
        let w1_sel = Gl2::ONE.sub(b_top).mul(w1_pad);
        let mut g1_dot = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            g1_dot = g1_dot.add(eq_r_inner[coef].mul(gamma_row1[coef]));
        }
        let eq_r_w1_1 = eval_eq_gl2_lsb(
            &pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
        );
        let term_w1 = w1_sel.mul(a1_ev.add(eq_r_w1_1.mul(g1_dot)));

        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m1];
        let eq_j = build_eq_table_gl2_lsb(r_j);
        let mut c_bar = [Gl2::ZERO; KESTREL_D];
        for j in 0..self.m1 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c1[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64));
                }
            }
        }

        let t1_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + 5 + log_m1..total_vars - 2]);
        let t1_sel = b_top.mul(Gl2::ONE.sub(b_mid)).mul(t1_pad);
        let eq_l = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 2]);
        let g_ev = (0..KESTREL_ELL).fold(Gl2::ZERO, |acc, l| acc.add(eq_l[l].scale_base(GADGET_POWS[l])));
        let eq_kap = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D + 2..KESTREL_LOG_D + 5]);
        let mut alpha_bar = [Gl2::ZERO; KESTREL_D];
        for kap in 0..KESTREL_KAPPA {
            let ek = eq_kap[kap];
            for coef in 0..KESTREL_D {
                alpha_bar[coef] = alpha_bar[coef].add(ek.mul(alpha_a1[kap][coef]));
            }
        }
        let adj_a1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, &alpha_bar);
        let mut dot_a1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_a1 = dot_a1.add(eq_r_inner[coef].mul(adj_a1_bar[coef]));
        }
        let term_t1 = t1_sel.mul(b1_ev.sub(g_ev.mul(dot_a1)));

        let z1_sel = b_top.mul(b_mid).mul(t1_pad);
        let eq_slot = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5]);
        let mut gl_slot_w = Gl2::ZERO;
        for l in 0..KESTREL_ELL {
            let gp = GADGET_POWS[l];
            gl_slot_w = gl_slot_w
                .add(eq_slot[20 + l].scale_base(gp))
                .add(eq_slot[24 + l].scale_base(gp).mul(u_gen));
        }
        let adj1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, gamma_row1);
        let mut dot_adj1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj1 = dot_adj1.add(eq_r_inner[coef].mul(adj1_bar[coef]));
        }
        let eq_slice = build_eq_table_gl2_lsb(&r_j[log_mper..log_mper + 2]);
        let eta_012 = eq_slice[0]
            .mul(eta_1[0])
            .add(eq_slice[1].mul(eta_1[1]))
            .add(eq_slice[2].mul(eta_1[2]));
        let claim1_ev = eta_012
            .mul(eval_eq_gl2_lsb(&pt1[KESTREL_LOG_D + log_r1..], &r_j[..log_mper]))
            .mul(eval_eq_gl2_lsb(&pt1[..KESTREL_LOG_D], r_inner));
        let term_z1 = z1_sel.mul(bz1_ev.add(gl_slot_w.mul(claim1_ev.sub(dot_adj1))));
        term_w1.add(term_t1).add(term_z1)
    }

    fn build_bridge2_l_p0(
        &self,
        pt2_p0: &[ExtElem],
        c2: &[GlRingChallenge64],
        gamma2_row0: &[ExtElem],
        eta2_0: ExtElem,
    ) -> Vec<ExtElem> {
        let fp0 = self.fp0;
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq_inner = build_eq_table_lsb(&pt2_p0[..KESTREL_LOG_D], fp0);
        let eq_row = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2], fp0);
        let eq_col = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D + log_r2..], fp0);

        let mut l_vec = vec![ExtElem::ZERO; self.n_w3 * KESTREL_D];
        for i in 0..self.r2 {
            let e0 = eq_row[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = e0.mul(gamma2_row0[coef], fp0);
            }
        }
        let z2_off = (self.n_w3 / 2 + self.n_w3 / 4) * KESTREL_D;
        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        for j in 0..self.m2 {
            let adj0 = ring_mul_adjoint_small_ext_64(&c2[j].coeffs, gamma2_row0, fp0);
            let col_off = z2_off + j * 32 * KESTREL_D;
            let cs = eta2_0.mul(eq_col[j], fp0);
            for d in 0..10 {
                let bd = bases[d];
                let slot_off = col_off + d * KESTREL_D;
                for coef in 0..KESTREL_D {
                    l_vec[slot_off + coef] = cs
                        .mul(eq_inner[coef], fp0)
                        .sub(adj0[coef], fp0)
                        .mul(bd, fp0);
                }
            }
        }
        l_vec
    }

    fn eval_bridge2_l_p0(
        &self,
        pt2_p0: &[ExtElem],
        c2: &[GlRingChallenge64],
        gamma2_row0: &[ExtElem],
        eta2_0: ExtElem,
        r: &[ExtElem],
    ) -> ExtElem {
        let fp0 = self.fp0;
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_lsb(r_inner, fp0);
        let log_r2 = self.r2.trailing_zeros() as usize;
        let log_m2 = self.m2.trailing_zeros() as usize;

        let w2_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + log_r2..total_vars - 1], fp0);
        let w2_sel = ExtElem::one().sub(b_top, fp0).mul(w2_pad, fp0);
        let mut g0_dot = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            g0_dot = g0_dot.add(eq_r_inner[coef].mul(gamma2_row0[coef], fp0), fp0);
        }
        let eq_r_w2 = eval_eq_lsb(
            &pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            fp0,
        );
        let term_w2 = w2_sel.mul(eq_r_w2.mul(g0_dot, fp0), fp0);

        let z2_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + 5 + log_m2..total_vars - 2], fp0);
        let z2_sel = b_top.mul(b_mid, fp0).mul(z2_pad, fp0);
        let eq_slot = build_eq_table_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5], fp0);
        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m2];
        let eq_j = build_eq_table_lsb(r_j, fp0);

        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let mut basis_sum = ExtElem::ZERO;
        for d in 0..10 {
            basis_sum = basis_sum.add(eq_slot[d].mul(bases[d], fp0), fp0);
        }
        let mut c_bar = [ExtElem::ZERO; KESTREL_D];
        for j in 0..self.m2 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c2[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64, fp0), fp0);
                }
            }
        }
        let adj0_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma2_row0, fp0);
        let mut dot_adj0 = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj0 = dot_adj0.add(eq_r_inner[coef].mul(adj0_bar[coef], fp0), fp0);
        }
        let claim_ev = eta2_0
            .mul(eval_eq_lsb(&pt2_p0[KESTREL_LOG_D + log_r2..], r_j, fp0), fp0)
            .mul(eval_eq_lsb(&pt2_p0[..KESTREL_LOG_D], r_inner, fp0), fp0);
        let term_z2 = z2_sel.mul(basis_sum.mul(claim_ev.sub(dot_adj0, fp0), fp0), fp0);
        term_w2.add(term_z2, fp0)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bridge2_l_p1(
        &self,
        pt2_p1: &[Gl2],
        c2: &[GlRingChallenge64],
        alpha_bt2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_bz2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_a2: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma2_row1: &[Gl2],
        eta2_1: Gl2,
    ) -> Vec<Gl2> {
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq_inner = build_eq_table_gl2_lsb(&pt2_p1[..KESTREL_LOG_D]);
        let eq_row = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2]);
        let eq_col = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D + log_r2..]);
        let u_gen = Gl2 { c0: 0, c1: 1 };

        let (l_a2, l_bt2, l_bz2) = talon_math::config::par_join3(
            || self.a2.expand_transpose(alpha_a2),
            || self.a3.expand_transpose_from_lvl(alpha_bt2, 2),
            || self.a3.expand_transpose_from_lvl(alpha_bz2, 2),
        );

        let mut l_vec = vec![Gl2::ZERO; self.n_w3 * KESTREL_D];
        for i in 0..self.r2 {
            let e1 = eq_row[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = l_a2[off + coef].add(e1.mul(gamma2_row1[coef]));
            }
        }

        let t2_off = (self.n_w3 / 2) * KESTREL_D;
        l_vec[t2_off..t2_off + l_bt2.len()].copy_from_slice(&l_bt2);
        for j in 0..self.m2 {
            for kap in 0..KESTREL_KAPPA {
                let adj = ring_mul_adjoint_small_gl2_64(&c2[j].coeffs, &alpha_a2[kap]);
                for l in 0..KESTREL_ELL {
                    let g_pow = GADGET_POWS[l];
                    let off = t2_off + (j * KESTREL_KL_STRIDE + kap * KESTREL_ELL + l) * KESTREL_D;
                    for coef in 0..KESTREL_D {
                        l_vec[off + coef] = l_vec[off + coef].sub(adj[coef].scale_base(g_pow));
                    }
                }
            }
        }

        let z2_off = (self.n_w3 / 2 + self.n_w3 / 4) * KESTREL_D;
        l_vec[z2_off..z2_off + l_bz2.len()].copy_from_slice(&l_bz2);
        for j in 0..self.m2 {
            let adj1 = ring_mul_adjoint_small_gl2_64(&c2[j].coeffs, gamma2_row1);
            let col_off = z2_off + j * 32 * KESTREL_D;
            let cs = eta2_1.mul(eq_col[j]);
            for l in 0..KESTREL_ELL {
                let g_pow = GADGET_POWS[l];
                let off_c0 = col_off + (10 + l) * KESTREL_D;
                let off_c1 = col_off + (14 + l) * KESTREL_D;
                for coef in 0..KESTREL_D {
                    let delta = cs.mul(eq_inner[coef]).sub(adj1[coef]);
                    let d_scaled = delta.scale_base(g_pow);
                    l_vec[off_c0 + coef] = l_vec[off_c0 + coef].add(d_scaled);
                    l_vec[off_c1 + coef] = l_vec[off_c1 + coef].add(d_scaled.mul(u_gen));
                }
            }
        }
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge2_l_p1(
        &self,
        pt2_p1: &[Gl2],
        c2: &[GlRingChallenge64],
        alpha_bt2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_bz2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_a2: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma2_row1: &[Gl2],
        eta2_1: Gl2,
        r: &[Gl2],
    ) -> Gl2 {
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_gl2_lsb(r_inner);
        let u_gen = Gl2 { c0: 0, c1: 1 };
        let log_r2 = self.r2.trailing_zeros() as usize;
        let log_m2 = self.m2.trailing_zeros() as usize;

        let r_a2 = &r[..KESTREL_LOG_D + log_r2];
        let r_qtr = &r[..total_vars - 2]; // exact quarter-W3 variables (`a3` level-2 subtree!)
        let (a2_ev, bt2_ev, bz2_ev) = talon_math::config::par_join3(
            || self.a2.eval_transpose_at(alpha_a2, r_a2),
            || self.a3.eval_transpose_from_lvl(alpha_bt2, r_qtr, 2),
            || self.a3.eval_transpose_from_lvl(alpha_bz2, r_qtr, 2),
        );

        let w2_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + log_r2..total_vars - 1]);
        let w2_sel = Gl2::ONE.sub(b_top).mul(w2_pad);
        let mut g1_dot = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            g1_dot = g1_dot.add(eq_r_inner[coef].mul(gamma2_row1[coef]));
        }
        let eq_r_w2 = eval_eq_gl2_lsb(
            &pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
        );
        let term_w2 = w2_sel.mul(a2_ev.add(eq_r_w2.mul(g1_dot)));

        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m2];
        let eq_j = build_eq_table_gl2_lsb(r_j);
        let mut c_bar = [Gl2::ZERO; KESTREL_D];
        for j in 0..self.m2 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c2[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64));
                }
            }
        }

        // Note: `bt2_ev` and `bz2_ev` act on the ENTIRE quarter-W3 slice (`total_vars - 2` vars),
        // whereas the `c_2` and `Z_2` algebraic terms act on `t2_polys = 32 * m2` (weighted by `t2_pad`)!
        let t2_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + 5 + log_m2..total_vars - 2]);
        let eq_l = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 2]);
        let g_ev = (0..KESTREL_ELL).fold(Gl2::ZERO, |acc, l| acc.add(eq_l[l].scale_base(GADGET_POWS[l])));
        let eq_kap = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D + 2..KESTREL_LOG_D + 5]);
        let mut alpha_bar = [Gl2::ZERO; KESTREL_D];
        for kap in 0..KESTREL_KAPPA {
            let ek = eq_kap[kap];
            for coef in 0..KESTREL_D {
                alpha_bar[coef] = alpha_bar[coef].add(ek.mul(alpha_a2[kap][coef]));
            }
        }
        let adj_a2_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, &alpha_bar);
        let mut dot_a2 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_a2 = dot_a2.add(eq_r_inner[coef].mul(adj_a2_bar[coef]));
        }
        let term_t2 = b_top
            .mul(Gl2::ONE.sub(b_mid))
            .mul(bt2_ev.sub(t2_pad.mul(g_ev.mul(dot_a2))));

        let eq_slot = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5]);
        let mut gl_slot_w = Gl2::ZERO;
        for l in 0..KESTREL_ELL {
            let gp = GADGET_POWS[l];
            gl_slot_w = gl_slot_w
                .add(eq_slot[10 + l].scale_base(gp))
                .add(eq_slot[14 + l].scale_base(gp).mul(u_gen));
        }
        let adj1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, gamma2_row1);
        let mut dot_adj1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj1 = dot_adj1.add(eq_r_inner[coef].mul(adj1_bar[coef]));
        }
        let claim1_ev = eta2_1
            .mul(eval_eq_gl2_lsb(&pt2_p1[KESTREL_LOG_D + log_r2..], r_j))
            .mul(eval_eq_gl2_lsb(&pt2_p1[..KESTREL_LOG_D], r_inner));
        let term_z2 = b_top
            .mul(b_mid)
            .mul(bz2_ev.add(t2_pad.mul(gl_slot_w.mul(claim1_ev.sub(dot_adj1)))));

        term_w2.add(term_t2).add(term_z2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::goldilocks::eval_mle_gl2_lsb;
    use talon_math::sumcheck::generic::eval_mle_lsb;

    #[test]
    fn test_gl_tree_ajtai_transpose_and_ologn_mle_bit_exact() {
        let tree = GlTreeAjtai::setup([0x5A; 32], 0x1234, 64, TREE_LEAF_POLYS);
        let mut prng = FastPrng::from_seed(&[0x91; 32], 1);
        let x: Vec<i64> = (0..64 * KESTREL_D)
            .map(|_| (prng.next_u64() % 2001) as i64 - 1000)
            .collect();
        let mut tr = Transcript::new(b"test_gl_tree_adj");
        let alpha = sample_alpha_64(&mut tr, b"alpha");
        let r = tr.challenge_gl2_vec(b"r", (64 * KESTREL_D).trailing_zeros() as usize);

        let comm = tree.commit(&x);
        let lhs = comm.dot_alpha_64(&alpha);
        let l_vec = tree.expand_transpose(&alpha);
        let mut rhs = Gl2Acc::ZERO;
        for i in 0..x.len() {
            rhs.add_scaled_i64(l_vec[i], x[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "GlTreeAjtai transpose identity mismatch!");
        assert_eq!(eval_mle_gl2_lsb(l_vec, &r), tree.eval_transpose_at(&alpha, &r));
    }

    #[test]
    fn test_gl_tree_ajtai32_subtree_transpose_and_mle_bit_exact() {
        let tree = GlTreeAjtai32::setup([0x6B; 32], 0x4321, 512, TAIL_LEAF_POLYS_32);
        let mut prng = FastPrng::from_seed(&[0x92; 32], 1);
        // Quarter-tree slice at start_lvl = 2 (`128` deg-32 polys = `4096` scalars)
        let x: Vec<i64> = (0..128 * TAIL_D)
            .map(|_| (prng.next_u64() % 2001) as i64 - 1000)
            .collect();
        let mut tr = Transcript::new(b"test_gl_tree32_adj");
        let alpha = sample_alpha_32(&mut tr, b"alpha");
        let r = tr.challenge_gl2_vec(b"r", (128 * TAIL_D).trailing_zeros() as usize);

        let comm = tree.commit_subtree(&x, 2);
        let lhs = comm.dot_alpha_32(&alpha);
        let l_vec = tree.expand_transpose_from_lvl(&alpha, 2);
        let mut rhs = Gl2Acc::ZERO;
        for i in 0..x.len() {
            rhs.add_scaled_i64(l_vec[i], x[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "GlTreeAjtai32 subtree transpose mismatch!");
        assert_eq!(
            eval_mle_gl2_lsb(l_vec, &r),
            tree.eval_transpose_from_lvl(&alpha, &r, 2)
        );
    }

    #[test]
    fn test_kestrel_2stage_pcs_honest_and_forgeries() {
        let s_len = 8192;
        let pcs = KestrelPcs::setup([0x4B; 32], s_len);
        let fp0 = pcs.fp0;
        let mut prng = FastPrng::from_seed(&[0x73; 32], 1);

        let s1: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 301) as i64 - 150).collect();
        let s2: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 301) as i64 - 150).collect();
        let e: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 1001) as i64 - 500).collect();
        let h: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 12289) as i64 - 6144).collect();

        let st_w = pcs.commit_witness(&s1, &s2, &e);
        let st_h = pcs.commit_h(&h);

        let n_vars = s_len.trailing_zeros() as usize;
        let mut tr_p = Transcript::new(b"test_kestrel_2stage_d32");
        let pt0 = tr_p.challenge_ext_vec(b"pt0", n_vars, fp0);
        let pt_h = tr_p.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let pt1 = tr_p.challenge_gl2_vec(b"pt1", n_vars);

        let eval0 = |v: &[i64], pt: &[ExtElem]| -> ExtElem {
            let tbl: Vec<ExtElem> = v.iter().map(|&a| ExtElem::from_i64(a, fp0)).collect();
            eval_mle_lsb(tbl, pt, fp0)
        };
        let eval1 = |v: &[i64], pt: &[Gl2]| -> Gl2 {
            let tbl: Vec<Gl2> = v.iter().map(|&a| Gl2::from_i64(a)).collect();
            eval_mle_gl2_lsb(tbl, pt)
        };

        let claimed_p0 = [eval0(&s1, &pt0), eval0(&s2, &pt0), eval0(&e, &pt0)];
        let claimed_h = eval0(&h, &pt_h);
        let claimed_p1 = [eval1(&s1, &pt1), eval1(&s2, &pt1), eval1(&e, &pt1)];

        let mut tr_v = tr_p.clone();
        let opening = pcs.open_epoch(&s1, &s2, &e, &h, &st_w, &st_h, &pt0, &pt_h, &pt1, &mut tr_p);
        pcs.verify_epoch(
            &st_w.comm,
            &st_h.comm,
            &pt0,
            &pt_h,
            &pt1,
            claimed_p0,
            claimed_h,
            claimed_p1,
            &opening,
            &mut tr_v,
            KESTREL_MAX_LEAF_L2_SQ,
        )
        .expect("honest compact Full 2-Stage Kestrel opening MUST verify!");

        // Forgery 1: tamper S1 Prime-0 claim
        let mut tr_f = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f.challenge_gl2_vec(b"pt1", n_vars);
        let mut bad_p0 = claimed_p0;
        bad_p0[0] = bad_p0[0].add(ExtElem::one(), fp0);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                bad_p0,
                claimed_h,
                claimed_p1,
                &opening,
                &mut tr_f,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 2: tamper H claim
        let mut tr_f2 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f2.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f2.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f2.challenge_gl2_vec(b"pt1", n_vars);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h.add(ExtElem::one(), fp0),
                claimed_p1,
                &opening,
                &mut tr_f2,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 3: tamper Prime-1 claim
        let mut tr_f3 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f3.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f3.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f3.challenge_gl2_vec(b"pt1", n_vars);
        let mut bad_p1 = claimed_p1;
        bad_p1[2] = bad_p1[2].add(Gl2::ONE);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h,
                bad_p1,
                &opening,
                &mut tr_f3,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 4: tamper tail leaf past 21-bit wire bound
        let mut bad_open = opening.clone();
        bad_open.tail.leaf[0] += 1i64 << 21;
        let mut tr_f4 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f4.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f4.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f4.challenge_gl2_vec(b"pt1", n_vars);
        assert_eq!(
            pcs.verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h,
                claimed_p1,
                &bad_open,
                &mut tr_f4,
                KESTREL_MAX_LEAF_L2_SQ,
            ),
            Err("kt32 leaf exceeds 21-bit wire bound")
        );
    }
}
