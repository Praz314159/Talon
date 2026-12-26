//! Fast 512-point negacyclic ring helpers over Goldilocks (`GlNttPlan(512)`) and `Q64Ext`.
//!
//! Exploits `1024 | (p_GL - 1)` for `p_GL = 2^64 - 2^32 + 1` to compute:
//! 1. Exact integer Falcon quotients `k_i = (s1_i + (h_i * s2_i) - c_i) / 12289` in `Z[X]/(X^512 + 1)`.
//! 2. Adjoint-rotated public keys `h_tilde_i[a] = sum_b sign(a,b) eq_coef[(a+b)%512] h_i[b]` in `Q64Ext`.
//! 3. Exact verifier-side `u_ring[b] = sum_a sign(a,b) eq_coef[(a+b)%512] eq_r_coef[a]` in `Q64Ext`
//!    via 3-limb 22-bit splitting (max intermediate `512 * 2^44 = 2^53 << p_GL`, zero CRT needed!).

use talon_math::field::goldilocks::{GOLDILOCKS_P, GlNttPlan, gl_canon, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{Q64_P, Q64Ext, q_add, q_from_i64, q_neg, q_reduce128};
use talon_math::ring::ifma_ntt512::{
    IFMA512_P, IfmaNttPlan512, ifma512_to_centered_i64, shoup_const_52_p512,
};

use crate::{FALCON_N, FALCON_Q};

const HALF_GL: u64 = GOLDILOCKS_P / 2;

/// Exact multiplicative inverse of `FALCON_Q = 12289` modulo `2^64` (for division-free exact
/// quotient extraction: `k = (num as u64).wrapping_mul(INV_12289_U64) as i64`, verified via
/// `(k as i128) * 12289 == num as i128` with ZERO hardware `idiv`s!).
const INV_12289_U64: u64 = {
    let q = FALCON_Q as u64;
    let mut x = 1u64;
    let mut i = 0;
    while i < 6 {
        x = x.wrapping_mul(2u64.wrapping_sub(q.wrapping_mul(x)));
        i += 1;
    }
    x
};
const _: () = assert!((FALCON_Q as u64).wrapping_mul(INV_12289_U64) == 1);

/// Convert a canonical Goldilocks residue `v in [0, p_GL)` representing a small signed integer
/// `|x| < p_GL / 2` back to exact signed `i64`.
#[inline(always)]
fn gl_to_centered_i64(v: u64) -> i64 {
    if v > HALF_GL {
        -((GOLDILOCKS_P - v) as i64)
    } else {
        v as i64
    }
}

/// Negacyclic reversal in `R[X]/(X^512 + 1)`: `out[0] = v[0]`, `out[k] = -v[512 - k]` for `k >= 1`.
#[inline]
pub fn negacyclic_reverse_q64(v: &[Q64Ext; FALCON_N]) -> [Q64Ext; FALCON_N] {
    let mut out = [Q64Ext::ZERO; FALCON_N];
    out[0] = v[0];
    for k in 1..FALCON_N {
        out[k] = v[FALCON_N - k].neg();
    }
    out
}

/// Forward 512-pt Goldilocks NTT of a small signed integer polynomial `h`, pre-multiplied by
/// `ntt.n_inv` in the frequency domain so EVERY downstream convolution (`compute_falcon_quotient_*`
/// and all 4 inverse NTTs in `compute_h_tilde_from_hat`) skips the final `* n_inv` scaling loop!
#[inline]
pub fn forward_i64_gl512_scaled(ntt: &GlNttPlan, poly: &[i64; FALCON_N]) -> [u64; FALCON_N] {
    let mut buf = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        buf[j] = gl_from_i64(poly[j]);
    }
    ntt.forward_nc(&mut buf);
    let n_inv = ntt.n_inv;
    for v in &mut buf {
        *v = gl_canon(gl_mul_nc(*v, n_inv));
    }
    buf
}

/// Compact `i16` variant of [`forward_i64_gl512_scaled`].
#[inline]
pub fn forward_i16_gl512_scaled(ntt: &GlNttPlan, poly: &[i16; FALCON_N]) -> [u64; FALCON_N] {
    let mut buf = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        buf[j] = gl_from_i64(poly[j] as i64);
    }
    ntt.forward_nc(&mut buf);
    let n_inv = ntt.n_inv;
    for v in &mut buf {
        *v = gl_canon(gl_mul_nc(*v, n_inv));
    }
    buf
}

/// Forward 512-pt Goldilocks NTT of a small signed integer polynomial `h` (unscaled).
#[inline]
pub fn forward_i64_gl512(ntt: &GlNttPlan, poly: &[i64; FALCON_N]) -> [u64; FALCON_N] {
    let mut buf = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        buf[j] = gl_from_i64(poly[j]);
    }
    ntt.forward(&mut buf);
    buf
}

/// Exact division-free `num / 12289` returning `None` if `num` is not exactly divisible by `12289`.
#[inline(always)]
fn exact_div_falcon_q(num: i64) -> Option<i64> {
    let k = (num as u64).wrapping_mul(INV_12289_U64) as i64;
    if (k as i128) * (FALCON_Q as i128) == (num as i128) {
        Some(k)
    } else {
        None
    }
}

/// Compute exact Falcon quotient `k = (s1 + (h * s2 mod X^512+1) - target_c) / 12289` directly
/// into compact `i16` using pre-scaled `h_ntt_scaled = n_inv * NTT_GL512(h)` (zero `idiv`s,
/// zero `n_inv` pass on inverse NTT!).
///
/// Returns `false` if any coefficient is not divisible by `12289` or exceeds `i16` capacity.
#[inline]
pub fn compute_falcon_quotient_i16_gl(
    ntt: &GlNttPlan,
    h_ntt_scaled: &[u64; FALCON_N],
    s1: &[i16; FALCON_N],
    s2: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    k_out: &mut [i16],
) -> bool {
    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = gl_from_i64(s2[j] as i64);
    }
    ntt.forward_nc(&mut s2_hat);
    for j in 0..FALCON_N {
        s2_hat[j] = gl_mul_nc(h_ntt_scaled[j], s2_hat[j]);
    }
    ntt.inverse_unscaled(&mut s2_hat);
    for j in 0..FALCON_N {
        let prod = gl_to_centered_i64(s2_hat[j]);
        let num = (s1[j] as i64) + prod - (target_c[j] as i64);
        let Some(k) = exact_div_falcon_q(num) else {
            return false;
        };
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&k) {
            return false;
        }
        k_out[j] = k as i16;
    }
    true
}

/// `i64`-input variant of [`compute_falcon_quotient_i16_gl`] (for legacy `i64` APIs).
#[inline]
pub fn compute_falcon_quotient_from_i64_gl(
    ntt: &GlNttPlan,
    h_ntt_scaled: &[u64; FALCON_N],
    s1: &[i64; FALCON_N],
    s2: &[i64; FALCON_N],
    target_c: &[i16; FALCON_N],
    k_out: &mut [i16],
) -> bool {
    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = gl_from_i64(s2[j]);
    }
    ntt.forward_nc(&mut s2_hat);
    for j in 0..FALCON_N {
        s2_hat[j] = gl_mul_nc(h_ntt_scaled[j], s2_hat[j]);
    }
    ntt.inverse_unscaled(&mut s2_hat);
    for j in 0..FALCON_N {
        let prod = gl_to_centered_i64(s2_hat[j]);
        let num = s1[j] + prod - (target_c[j] as i64);
        let Some(k) = exact_div_falcon_q(num) else {
            return false;
        };
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&k) {
            return false;
        }
        k_out[j] = k as i16;
    }
    true
}

/// Precompute the 4 Goldilocks NTTs of the 32-bit limbs of `negacyclic_reverse(eq_coef)`.
///
/// Since `|h_i[b]| <= 6144` and limbs `< 2^32`, each convolution term is `< 512 * 6144 * 2^32 < 2^44 << p_GL / 2`,
/// so 4 single-prime Goldilocks NTTs reconstruct `h_tilde_i` bit-exactly over `Q64Ext`!
pub fn precompute_eq_coef_limbs_hat(
    ntt: &GlNttPlan,
    eq_coef: &[Q64Ext; FALCON_N],
) -> [[u64; FALCON_N]; 4] {
    let rev = negacyclic_reverse_q64(eq_coef);
    let mut hats = [[0u64; FALCON_N]; 4];
    for j in 0..FALCON_N {
        hats[0][j] = rev[j].c0 & 0xFFFF_FFFF;
        hats[1][j] = rev[j].c0 >> 32;
        hats[2][j] = rev[j].c1 & 0xFFFF_FFFF;
        hats[3][j] = rev[j].c1 >> 32;
    }
    for hat in &mut hats {
        ntt.forward(hat);
    }
    hats
}

/// Compute `h_tilde_i = rev(rev(eq_coef) * h_i) in Q64Ext^512` from pre-scaled
/// `h_ntt_scaled = n_inv * NTT_GL512(h_i)` and `eq_hat` (4 unscaled 512-pt inverse NTTs!).
pub fn compute_h_tilde_from_hat(
    ntt: &GlNttPlan,
    h_ntt_scaled: &[u64; FALCON_N],
    eq_hat: &[[u64; FALCON_N]; 4],
    out: &mut [Q64Ext; FALCON_N],
) {
    let mut b0 = [0u64; FALCON_N];
    let mut b1 = [0u64; FALCON_N];
    let mut b2 = [0u64; FALCON_N];
    let mut b3 = [0u64; FALCON_N];
    if let Some(avx) = talon_math::arch::avx512::Avx512Q64Token::try_new() {
        avx.gl_mul4_slice(
            h_ntt_scaled,
            &eq_hat[0],
            &eq_hat[1],
            &eq_hat[2],
            &eq_hat[3],
            &mut b0,
            &mut b1,
            &mut b2,
            &mut b3,
        );
    } else {
        for k in 0..FALCON_N {
            let hk = h_ntt_scaled[k];
            b0[k] = gl_mul_nc(hk, eq_hat[0][k]);
            b1[k] = gl_mul_nc(hk, eq_hat[1][k]);
            b2[k] = gl_mul_nc(hk, eq_hat[2][k]);
            b3[k] = gl_mul_nc(hk, eq_hat[3][k]);
        }
    }
    ntt.inverse_unscaled(&mut b0);
    ntt.inverse_unscaled(&mut b1);
    ntt.inverse_unscaled(&mut b2);
    ntt.inverse_unscaled(&mut b3);

    #[inline(always)]
    fn recombine_2x32_to_q64(lo_gl: u64, hi_gl: u64) -> u64 {
        let lo = gl_to_centered_i64(lo_gl);
        let hi = gl_to_centered_i64(hi_gl);
        let lo_q = q_from_i64(lo);
        let hi_q = q_from_i64(hi);
        // Since 2^64 == 59 (mod Q64_P), `hi_q * 2^32 == ((hi_q & 0xFFFF_FFFF) << 32) + 59 * (hi_q >> 32)`.
        let hi_shift = q_add((hi_q & 0xFFFF_FFFF) << 32, (hi_q >> 32) * 59);
        q_add(lo_q, hi_shift)
    }

    // Apply `negacyclic_reverse` on the fly while writing `out`:
    // `out[0] = conv[0]`, `out[a] = -conv[512 - a]` for `a = 1..512`.
    out[0] = Q64Ext {
        c0: recombine_2x32_to_q64(b0[0], b1[0]),
        c1: recombine_2x32_to_q64(b2[0], b3[0]),
    };
    for a in 1..FALCON_N {
        let idx = FALCON_N - a;
        let c0 = recombine_2x32_to_q64(b0[idx], b1[idx]);
        let c1 = recombine_2x32_to_q64(b2[idx], b3[idx]);
        out[a] = Q64Ext {
            c0: q_neg(c0),
            c1: q_neg(c1),
        };
    }
}

/// Exact 512-point negacyclic convolution of two `u64` arrays mod `(Q64_P, X^512 + 1)`
/// via 3-limb 22-bit splitting in single-prime Goldilocks (`max term 512 * 2^44 = 2^53 << p_GL/2`).
fn negacyclic_conv_q64_base(
    ntt: &GlNttPlan,
    a: &[u64; FALCON_N],
    b: &[u64; FALCON_N],
) -> [u64; FALCON_N] {
    const MASK22: u64 = (1u64 << 22) - 1;
    let mut ah = [[0u64; FALCON_N]; 3];
    let mut bh = [[0u64; FALCON_N]; 3];
    for j in 0..FALCON_N {
        let av = a[j];
        ah[0][j] = av & MASK22;
        ah[1][j] = (av >> 22) & MASK22;
        ah[2][j] = av >> 44;
        let bv = b[j];
        bh[0][j] = bv & MASK22;
        bh[1][j] = (bv >> 22) & MASK22;
        bh[2][j] = bv >> 44;
    }
    for l in 0..3 {
        ntt.forward(&mut ah[l]);
        ntt.forward(&mut bh[l]);
    }
    // 5 diagonal sums `d[s] = sum_{i+j=s} ah[i] * bh[j]` for `s = 0..5`
    let mut dh = [[0u64; FALCON_N]; 5];
    for k in 0..FALCON_N {
        dh[0][k] = gl_mul_nc(ah[0][k], bh[0][k]);
        let t10 = gl_mul_nc(ah[0][k], bh[1][k]);
        let t11 = gl_mul_nc(ah[1][k], bh[0][k]);
        dh[1][k] = talon_math::field::goldilocks::gl_add_nc(t10, t11);
        let t20 = gl_mul_nc(ah[0][k], bh[2][k]);
        let t21 = gl_mul_nc(ah[1][k], bh[1][k]);
        let t22 = gl_mul_nc(ah[2][k], bh[0][k]);
        dh[2][k] = talon_math::field::goldilocks::gl_add_nc(
            talon_math::field::goldilocks::gl_add_nc(t20, t21),
            t22,
        );
        let t30 = gl_mul_nc(ah[1][k], bh[2][k]);
        let t31 = gl_mul_nc(ah[2][k], bh[1][k]);
        dh[3][k] = talon_math::field::goldilocks::gl_add_nc(t30, t31);
        dh[4][k] = gl_mul_nc(ah[2][k], bh[2][k]);
    }
    for d in &mut dh {
        ntt.inverse(d);
    }
    const POW22: u64 = 1u64 << 22;
    const POW44: u64 = 1u64 << 44;
    // `2^66 mod q64 = 4 * 59 = 236`
    const POW66: u64 = 4 * 59;
    // `2^88 mod q64 = 2^24 * 59`
    const POW88: u64 = (1u64 << 24) * 59;
    let mut out = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        let mut acc: u128 = 0;
        let v0 = q_from_i64(gl_to_centered_i64(gl_canon(dh[0][j])));
        let v1 = q_from_i64(gl_to_centered_i64(gl_canon(dh[1][j])));
        let v2 = q_from_i64(gl_to_centered_i64(gl_canon(dh[2][j])));
        let v3 = q_from_i64(gl_to_centered_i64(gl_canon(dh[3][j])));
        let v4 = q_from_i64(gl_to_centered_i64(gl_canon(dh[4][j])));
        acc += v0 as u128;
        acc += (v1 as u128) * (POW22 as u128);
        acc += (v2 as u128) * (POW44 as u128);
        acc += (v3 as u128) * (POW66 as u128);
        acc += (v4 as u128) * (POW88 as u128);
        out[j] = q_reduce128(acc);
    }
    out
}

/// Exact verifier-side `u_ring = rev(rev(eq_coef) * eq_r_coef) in Q64Ext^512`
/// (`Q64Ext = F_q[u]/(u^2 - 2)`), satisfying `<eq(r_coef), h_tilde> == <u_ring, h>` for every `h`.
pub fn compute_u_ring_q64(
    ntt: &GlNttPlan,
    eq_coef: &[Q64Ext; FALCON_N],
    eq_r_coef: &[Q64Ext; FALCON_N],
) -> [Q64Ext; FALCON_N] {
    let rev = negacyclic_reverse_q64(eq_coef);
    let mut a0 = [0u64; FALCON_N];
    let mut a1 = [0u64; FALCON_N];
    let mut b0 = [0u64; FALCON_N];
    let mut b1 = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        a0[j] = rev[j].c0;
        a1[j] = rev[j].c1;
        b0[j] = eq_r_coef[j].c0;
        b1[j] = eq_r_coef[j].c1;
    }
    // Karatsuba over `F_q[u]/(u^2 - 2)`: 3 base convolutions instead of 4!
    let mut a_sum = [0u64; FALCON_N];
    let mut b_sum = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        a_sum[j] = q_add(a0[j], a1[j]);
        b_sum[j] = q_add(b0[j], b1[j]);
    }
    let p00 = negacyclic_conv_q64_base(ntt, &a0, &b0);
    let p11 = negacyclic_conv_q64_base(ntt, &a1, &b1);
    let psum = negacyclic_conv_q64_base(ntt, &a_sum, &b_sum);

    let mut conv = [Q64Ext::ZERO; FALCON_N];
    for j in 0..FALCON_N {
        // c0 = p00 + 2 * p11; c1 = psum - p00 - p11
        let c0 = q_add(p00[j], q_add(p11[j], p11[j]));
        let c1 =
            talon_math::field::q64::q_sub(talon_math::field::q64::q_sub(psum[j], p00[j]), p11[j]);
        debug_assert!(c0 < Q64_P && c1 < Q64_P);
        conv[j] = Q64Ext { c0, c1 };
    }
    negacyclic_reverse_q64(&conv)
}

/// Precomputed 6-limb (`3 × 22`-bit per `c0, c1`) 50-bit IFMA Shoup NTT kernel for a scaled
/// reversed `eq_rcoef` polynomial over `Q64Ext`.
///
/// Exact single-prime integer convolution in `IFMA512_P = 2^50 - 16383` supports summing up to
/// `4` public-key convolutions simultaneously (`4 * 512 * 6144 * 2^22 = 5.28e13 << 2^49`, >10x
/// headroom) with ZERO CRT and ZERO intermediate DRAM buffers!
pub struct EqKernelIfma512 {
    pub hat: [[u64; FALCON_N]; 6],
    pub shoup: [[u64; FALCON_N]; 6],
}

impl EqKernelIfma512 {
    /// Build a 6-limb 50-bit IFMA Shoup kernel for `scale * negacyclic_reverse_q64(eq_rcoef)`.
    pub fn new(plan: &IfmaNttPlan512, eq_rcoef: &[Q64Ext; FALCON_N], scale: Q64Ext) -> Self {
        const MASK22: u64 = (1u64 << 22) - 1;
        let rev = negacyclic_reverse_q64(eq_rcoef);
        let mut hat = [[0u64; FALCON_N]; 6];
        let mut shoup = [[0u64; FALCON_N]; 6];
        for j in 0..FALCON_N {
            let v = rev[j].mul(scale);
            hat[0][j] = v.c0 & MASK22;
            hat[1][j] = (v.c0 >> 22) & MASK22;
            hat[2][j] = v.c0 >> 44;
            hat[3][j] = v.c1 & MASK22;
            hat[4][j] = (v.c1 >> 22) & MASK22;
            hat[5][j] = v.c1 >> 44;
        }
        for l in 0..6 {
            plan.forward(&mut hat[l]);
            for k in 0..FALCON_N {
                if hat[l][k] >= IFMA512_P {
                    hat[l][k] -= IFMA512_P;
                }
                shoup[l][k] = shoup_const_52_p512(hat[l][k]);
            }
        }
        Self { hat, shoup }
    }
}

#[inline(always)]
fn recombine_3x22_ifma_to_q64(l0: u64, l1: u64, l2: u64) -> u64 {
    let v0 = q_from_i64(ifma512_to_centered_i64(l0)) as u128;
    let v1 = q_from_i64(ifma512_to_centered_i64(l1)) as u128;
    let v2 = q_from_i64(ifma512_to_centered_i64(l2)) as u128;
    q_reduce128(v0 + (v1 << 22) + (v2 << 44))
}

#[inline]
fn finalize_ifma_6limbs_rev_scaled(
    b: &[[u64; FALCON_N]; 6],
    scale: Q64Ext,
    out: &mut [Q64Ext; FALCON_N],
) {
    let neg_scale = scale.neg();
    let v0 = Q64Ext {
        c0: recombine_3x22_ifma_to_q64(b[0][0], b[1][0], b[2][0]),
        c1: recombine_3x22_ifma_to_q64(b[3][0], b[4][0], b[5][0]),
    };
    out[0] = v0.mul(scale);
    for a in 1..FALCON_N {
        let idx = FALCON_N - a;
        let va = Q64Ext {
            c0: recombine_3x22_ifma_to_q64(b[0][idx], b[1][idx], b[2][idx]),
            c1: recombine_3x22_ifma_to_q64(b[3][idx], b[4][idx], b[5][idx]),
        };
        out[a] = va.mul(neg_scale);
    }
}

/// Compute `out = rev(K * h_i)` using 50-bit AVX-512IFMA 512-pt NTT (`6` unscaled INTTs).
#[inline]
pub fn compute_h_tilde_ifma512(
    plan: &IfmaNttPlan512,
    h_ntt_scaled: &[u64; FALCON_N],
    kernel: &EqKernelIfma512,
    out: &mut [Q64Ext; FALCON_N],
) {
    let mut b = [[0u64; FALCON_N]; 6];
    for l in 0..6 {
        plan.pointwise_mul_shoup(h_ntt_scaled, &kernel.hat[l], &kernel.shoup[l], &mut b[l]);
        plan.inverse_unscaled(&mut b[l]);
    }
    out[0] = Q64Ext {
        c0: recombine_3x22_ifma_to_q64(b[0][0], b[1][0], b[2][0]),
        c1: recombine_3x22_ifma_to_q64(b[3][0], b[4][0], b[5][0]),
    };
    for a in 1..FALCON_N {
        let idx = FALCON_N - a;
        let c0 = recombine_3x22_ifma_to_q64(b[0][idx], b[1][idx], b[2][idx]);
        let c1 = recombine_3x22_ifma_to_q64(b[3][idx], b[4][idx], b[5][idx]);
        out[a] = Q64Ext {
            c0: q_neg(c0),
            c1: q_neg(c1),
        };
    }
}

/// Compute L1-resident Round-1 folded ring row:
/// `out = scale * rev(K0 * h0 + K1 * h1)` in ONE 6-INTT pass (`0` heap allocations!).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn compute_w_ring_pair_ifma512(
    plan: &IfmaNttPlan512,
    h0: &[u64; FALCON_N],
    h1: &[u64; FALCON_N],
    k0: &EqKernelIfma512,
    k1: &EqKernelIfma512,
    scale: Q64Ext,
    out: &mut [Q64Ext; FALCON_N],
) {
    let mut b = [[0u64; FALCON_N]; 6];
    for l in 0..6 {
        plan.pointwise_mac2_shoup(
            h0,
            &k0.hat[l],
            &k0.shoup[l],
            h1,
            &k1.hat[l],
            &k1.shoup[l],
            &mut b[l],
        );
        plan.inverse_unscaled(&mut b[l]);
    }
    finalize_ifma_6limbs_rev_scaled(&b, scale, out);
}

/// Compute quarter-size Round-2 folded ring row:
/// `out = scale * rev(sum_{q=0..4} K_q * h_q)` in ONE 6-INTT pass (`4x` smaller memory!).
#[inline]
pub fn compute_w_ring_quad_ifma512(
    plan: &IfmaNttPlan512,
    hs: [&[u64; FALCON_N]; 4],
    ks: [&EqKernelIfma512; 4],
    scale: Q64Ext,
    out: &mut [Q64Ext; FALCON_N],
) {
    let mut b = [[0u64; FALCON_N]; 6];
    for l in 0..6 {
        plan.pointwise_mac4_shoup(
            hs,
            [&ks[0].hat[l], &ks[1].hat[l], &ks[2].hat[l], &ks[3].hat[l]],
            [
                &ks[0].shoup[l],
                &ks[1].shoup[l],
                &ks[2].shoup[l],
                &ks[3].shoup[l],
            ],
            &mut b[l],
        );
        plan.inverse_unscaled(&mut b[l]);
    }
    finalize_ifma_6limbs_rev_scaled(&b, scale, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::q64::Q64ExtAcc;
    use talon_math::transcript::FastPrng;

    #[test]
    fn test_h_tilde_and_u_ring_match_schoolbook_exact() {
        let ntt = GlNttPlan::new(FALCON_N);
        let mut prng = FastPrng::from_seed(&[0x5Au8; 32], 1);
        let mut h = [0i64; FALCON_N];
        let mut s2 = [0i64; FALCON_N];
        let mut eq_c = [Q64Ext::ZERO; FALCON_N];
        let mut eq_r = [Q64Ext::ZERO; FALCON_N];
        for j in 0..FALCON_N {
            h[j] = ((prng.next_u64() % 12289) as i64) - 6144;
            s2[j] = ((prng.next_u64() % 401) as i64) - 200;
            eq_c[j] = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
            eq_r[j] = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
        }

        // Schoolbook `(h * s2) mod (X^512 + 1)`
        let mut prod = [0i64; FALCON_N];
        for a in 0..FALCON_N {
            for b in 0..FALCON_N {
                if a + b < FALCON_N {
                    prod[a + b] += h[b] * s2[a];
                } else {
                    prod[a + b - FALCON_N] -= h[b] * s2[a];
                }
            }
        }
        let mut lhs = Q64ExtAcc::ZERO;
        for j in 0..FALCON_N {
            lhs.add_scaled_i64(eq_c[j], prod[j]);
        }
        let lhs = lhs.finalize();

        let h_hat = forward_i64_gl512_scaled(&ntt, &h);
        let eq_hat = precompute_eq_coef_limbs_hat(&ntt, &eq_c);
        let mut h_tilde = [Q64Ext::ZERO; FALCON_N];
        compute_h_tilde_from_hat(&ntt, &h_hat, &eq_hat, &mut h_tilde);

        // Also test exact zero-idiv Falcon quotient directly into compact i16!
        let mut s1 = [0i16; FALCON_N];
        let mut s2_16 = [0i16; FALCON_N];
        let mut tc_16 = [0i16; FALCON_N];
        for j in 0..FALCON_N {
            s1[j] = ((prng.next_u64() % 401) as i16) - 200;
            s2_16[j] = s2[j] as i16;
            let r = (s1[j] as i64 + prod[j]).rem_euclid(FALCON_Q);
            tc_16[j] = (if r > 6144 { r - FALCON_Q } else { r }) as i16;
        }
        let mut k16 = [0i16; FALCON_N];
        assert!(compute_falcon_quotient_i16_gl(
            &ntt, &h_hat, &s1, &s2_16, &tc_16, &mut k16,
        ));
        for j in 0..FALCON_N {
            assert_eq!(
                (k16[j] as i64) * FALCON_Q,
                (s1[j] as i64) + prod[j] - (tc_16[j] as i64)
            );
        }

        let mut rhs = Q64ExtAcc::ZERO;
        for a in 0..FALCON_N {
            rhs.add_scaled_i64(h_tilde[a], s2[a]);
        }
        assert_eq!(
            lhs,
            rhs.finalize(),
            "h_tilde adjoint mismatch vs schoolbook"
        );

        // Now check `<eq_r, h_tilde> == <u_ring, h>`!
        let u_ring = compute_u_ring_q64(&ntt, &eq_c, &eq_r);
        let mut dot_ht = Q64ExtAcc::ZERO;
        let mut dot_ur = Q64ExtAcc::ZERO;
        for j in 0..FALCON_N {
            dot_ht.add_mul(eq_r[j], h_tilde[j]);
            dot_ur.add_scaled_i64(u_ring[j], h[j]);
        }
        assert_eq!(
            dot_ht.finalize(),
            dot_ur.finalize(),
            "u_ring mismatch vs <eq_r, h_tilde>"
        );
    }

    #[test]
    fn test_ifma512_h_tilde_pair_and_quad_match_gl_exact() {
        let gl_ntt = GlNttPlan::new(FALCON_N);
        let ifma = IfmaNttPlan512::new();
        let mut prng = FastPrng::from_seed(&[0xC3u8; 32], 42);

        let mut hs = [[0i16; FALCON_N]; 4];
        for q in 0..4 {
            for j in 0..FALCON_N {
                hs[q][j] = ((prng.next_u64() % 12289) as i32 - 6144) as i16;
            }
        }
        let mut eq_c = [Q64Ext::ZERO; FALCON_N];
        for j in 0..FALCON_N {
            eq_c[j] = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
        }
        let scales: [Q64Ext; 4] = std::array::from_fn(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        });
        let outer = Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        };

        let gl_eq_hat = precompute_eq_coef_limbs_hat(&gl_ntt, &eq_c);
        let mut ref_ht = [[Q64Ext::ZERO; FALCON_N]; 4];
        let mut ifma_h_hat = [[0u64; FALCON_N]; 4];
        for q in 0..4 {
            let gl_h = forward_i16_gl512_scaled(&gl_ntt, &hs[q]);
            compute_h_tilde_from_hat(&gl_ntt, &gl_h, &gl_eq_hat, &mut ref_ht[q]);
            ifma_h_hat[q] = ifma.forward_i16_scaled(&hs[q]);
        }

        // 1. Single `compute_h_tilde_ifma512`
        let k_one = EqKernelIfma512::new(&ifma, &eq_c, Q64Ext::ONE);
        let mut got_single = [Q64Ext::ZERO; FALCON_N];
        compute_h_tilde_ifma512(&ifma, &ifma_h_hat[0], &k_one, &mut got_single);
        assert_eq!(got_single, ref_ht[0], "compute_h_tilde_ifma512 mismatch");

        // 2. Pair `compute_w_ring_pair_ifma512`
        let k0 = EqKernelIfma512::new(&ifma, &eq_c, scales[0]);
        let k1 = EqKernelIfma512::new(&ifma, &eq_c, scales[1]);
        let mut got_pair = [Q64Ext::ZERO; FALCON_N];
        compute_w_ring_pair_ifma512(
            &ifma,
            &ifma_h_hat[0],
            &ifma_h_hat[1],
            &k0,
            &k1,
            outer,
            &mut got_pair,
        );
        for j in 0..FALCON_N {
            let exp = outer.mul(scales[0].mul(ref_ht[0][j]).add(scales[1].mul(ref_ht[1][j])));
            assert_eq!(
                got_pair[j], exp,
                "compute_w_ring_pair_ifma512 mismatch at {j}"
            );
        }

        // 3. Quad `compute_w_ring_quad_ifma512`
        let k2 = EqKernelIfma512::new(&ifma, &eq_c, scales[2]);
        let k3 = EqKernelIfma512::new(&ifma, &eq_c, scales[3]);
        let mut got_quad = [Q64Ext::ZERO; FALCON_N];
        compute_w_ring_quad_ifma512(
            &ifma,
            [
                &ifma_h_hat[0],
                &ifma_h_hat[1],
                &ifma_h_hat[2],
                &ifma_h_hat[3],
            ],
            [&k0, &k1, &k2, &k3],
            outer,
            &mut got_quad,
        );
        for j in 0..FALCON_N {
            let mut sum = Q64Ext::ZERO;
            for q in 0..4 {
                sum = sum.add(scales[q].mul(ref_ht[q][j]));
            }
            assert_eq!(
                got_quad[j],
                outer.mul(sum),
                "compute_w_ring_quad_ifma512 mismatch at {j}"
            );
        }
    }
}
