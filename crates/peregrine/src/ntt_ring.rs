//! Fast 512-point negacyclic ring helpers over Goldilocks (`GlNttPlan(512)`) and `Q64Ext`.
//!
//! Exploits `1024 | (p_GL - 1)` for `p_GL = 2^64 - 2^32 + 1` to compute:
//! 1. Exact integer Falcon quotients `k_i = (s1_i + (h_i * s2_i) - c_i) / 12289` in `Z[X]/(X^512 + 1)`.
//! 2. Adjoint-rotated public keys `h_tilde_i[a] = sum_b sign(a,b) eq_coef[(a+b)%512] h_i[b]` in `Q64Ext`.
//! 3. Exact verifier-side `u_ring[b] = sum_a sign(a,b) eq_coef[(a+b)%512] eq_r_coef[a]` in `Q64Ext`
//!    via 3-limb 22-bit splitting (max intermediate `512 * 2^44 = 2^53 << p_GL`, zero CRT needed!).

use talon_math::field::goldilocks::{gl_canon, gl_from_i64, gl_mul_nc, GlNttPlan, GOLDILOCKS_P};
use talon_math::field::q64::{q_add, q_from_i64, q_neg, q_reduce128, Q64Ext, Q64_P};

use crate::{FALCON_N, FALCON_Q};

const HALF_GL: u64 = GOLDILOCKS_P / 2;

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

/// Forward 512-pt Goldilocks NTT of a small signed integer polynomial `h` (e.g. `h_i in [-6144, 6144]`).
#[inline]
pub fn forward_i64_gl512(ntt: &GlNttPlan, poly: &[i64; FALCON_N]) -> [u64; FALCON_N] {
    let mut buf = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        buf[j] = gl_from_i64(poly[j]);
    }
    ntt.forward(&mut buf);
    buf
}

/// Compute exact integer Falcon quotient `k = (s1 + (h * s2 mod X^512+1) - target_c) / 12289`
/// using precomputed `h_ntt_gl = NTT_GL512(h)`.
///
/// Returns `None` if any coefficient is not divisible by `12289` (invalid signature).
pub fn compute_falcon_quotient_gl(
    ntt: &GlNttPlan,
    h_ntt_gl: &[u64; FALCON_N],
    s1: &[i64; FALCON_N],
    s2: &[i64; FALCON_N],
    target_c: &[i64; FALCON_N],
) -> Option<[i64; FALCON_N]> {
    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = gl_from_i64(s2[j]);
    }
    ntt.forward_nc(&mut s2_hat);
    for j in 0..FALCON_N {
        s2_hat[j] = gl_mul_nc(h_ntt_gl[j], s2_hat[j]);
    }
    ntt.inverse(&mut s2_hat);
    let mut k_out = [0i64; FALCON_N];
    for j in 0..FALCON_N {
        let prod = gl_to_centered_i64(gl_canon(s2_hat[j]));
        let num = s1[j] + prod - target_c[j];
        if num % FALCON_Q != 0 {
            return None;
        }
        k_out[j] = num / FALCON_Q;
    }
    Some(k_out)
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

/// Compute `h_tilde_i = rev(rev(eq_coef) * h_i) in Q64Ext^512` from `h_ntt_gl` and `eq_hat`
/// (takes 4 512-pt Goldilocks inverse NTTs).
pub fn compute_h_tilde_from_hat(
    ntt: &GlNttPlan,
    h_ntt_gl: &[u64; FALCON_N],
    eq_hat: &[[u64; FALCON_N]; 4],
    out: &mut [Q64Ext; FALCON_N],
) {
    let mut b0 = [0u64; FALCON_N];
    let mut b1 = [0u64; FALCON_N];
    let mut b2 = [0u64; FALCON_N];
    let mut b3 = [0u64; FALCON_N];
    #[cfg(target_arch = "x86_64")]
    let used_avx = if talon_math::arch::avx512::has_avx512_q64() {
        unsafe {
            talon_math::arch::avx512::x86::gl_mul4_slice_avx512(
                h_ntt_gl,
                &eq_hat[0],
                &eq_hat[1],
                &eq_hat[2],
                &eq_hat[3],
                &mut b0,
                &mut b1,
                &mut b2,
                &mut b3,
            );
        }
        true
    } else {
        false
    };
    #[cfg(not(target_arch = "x86_64"))]
    let used_avx = false;
    if !used_avx {
        for k in 0..FALCON_N {
            let hk = h_ntt_gl[k];
            b0[k] = gl_mul_nc(hk, eq_hat[0][k]);
            b1[k] = gl_mul_nc(hk, eq_hat[1][k]);
            b2[k] = gl_mul_nc(hk, eq_hat[2][k]);
            b3[k] = gl_mul_nc(hk, eq_hat[3][k]);
        }
    }
    ntt.inverse(&mut b0);
    ntt.inverse(&mut b1);
    ntt.inverse(&mut b2);
    ntt.inverse(&mut b3);

    #[inline(always)]
    fn recombine_2x32_to_q64(lo_gl: u64, hi_gl: u64) -> u64 {
        let lo = gl_to_centered_i64(gl_canon(lo_gl));
        let hi = gl_to_centered_i64(gl_canon(hi_gl));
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
        let c1 = talon_math::field::q64::q_sub(
            talon_math::field::q64::q_sub(psum[j], p00[j]),
            p11[j],
        );
        debug_assert!(c0 < Q64_P && c1 < Q64_P);
        conv[j] = Q64Ext { c0, c1 };
    }
    negacyclic_reverse_q64(&conv)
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

        let h_hat = forward_i64_gl512(&ntt, &h);
        let eq_hat = precompute_eq_coef_limbs_hat(&ntt, &eq_c);
        let mut h_tilde = [Q64Ext::ZERO; FALCON_N];
        compute_h_tilde_from_hat(&ntt, &h_hat, &eq_hat, &mut h_tilde);

        let mut rhs = Q64ExtAcc::ZERO;
        for a in 0..FALCON_N {
            rhs.add_scaled_i64(h_tilde[a], s2[a]);
        }
        assert_eq!(lhs, rhs.finalize(), "h_tilde adjoint mismatch vs schoolbook");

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
}
