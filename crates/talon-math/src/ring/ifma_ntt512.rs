//! 50-bit Single-Prime AVX-512IFMA (`vpmadd52`) 512-Point Negacyclic NTT over $\Z\[X\]/(X^{512}+1)$.
//!
//! Uses the largest 50-bit Crandall prime $p = 2^{50} - 16383 = 1\,125\,899\,906\,826\,241$
//! satisfying $1024 \mid (p - 1)$ (identical to [`super::ifma_ntt::IFMA_P1`]), providing exact
//! single-prime signed integer convolution up to $\pm 2^{49} \approx \pm 5.63 \times 10^{14}$
//! with zero CRT:
//! - Exact Falcon-512 integer products $h_i \star_{512} s_{2,i}$ ($\le 6.44 \times 10^9$),
//! - Exact Stage-3 Round-0 ring polynomials $h_i \star_{512} p_{2/3}$ ($\le 1.61 \times 10^{11}$),
//! - Exact 3-limb ($22$-bit) adjoint $Q_{64}^2$ ring convolutions summed across up to 4 public keys
//!   ($\le 4 \cdot 512 \cdot 6144 \cdot 2^{22} \approx 5.28 \times 10^{13} \ll 5.63 \times 10^{14}$).

use super::ifma_ntt::{IFMA_P1, shoup_mul_50};

/// Ring dimension ($512$, matching Falcon-512 / FN-DSA-512).
pub const R512_D: usize = 512;

/// 50-bit Crandall prime $p = 2^{50} - 16383 \equiv 1 \pmod{1024}$.
pub const IFMA512_P: u64 = IFMA_P1; // 1_125_899_906_826_241
pub const IFMA512_HALF_P: u64 = IFMA512_P / 2;
/// Primitive $1024$-th root of unity $\psi \pmod{p}$ ($\psi^{512} \equiv -1 \pmod{p}$).
pub const IFMA512_PSI: u64 = 798_127_026_872_112;
/// $512^{-1} \pmod{p}$.
pub const IFMA512_N_INV: u64 = 1_123_700_883_570_721;

#[inline(always)]
fn mod_pow_u64(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut acc = 1u128;
    let mut b = (base % p) as u128;
    let pm = p as u128;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % pm;
        }
        b = (b * b) % pm;
        exp >>= 1;
    }
    base = acc as u64;
    base
}

#[inline(always)]
fn bitrev9(x: usize) -> usize {
    let mut r = 0usize;
    let mut v = x;
    for _ in 0..9 {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

/// Shoup 52-bit constant `floor(w * 2^52 / p)` for AVX-512IFMA `vpmadd52hi`.
#[inline(always)]
pub const fn shoup_const_52_p512(w: u64) -> u64 {
    (((w as u128) << 52) / (IFMA512_P as u128)) as u64
}

/// Convert a canonical residue `v in [0, IFMA512_P)` representing a small signed integer
/// `|x| <= IFMA512_HALF_P` back to exact signed `i64`.
#[inline(always)]
pub const fn ifma512_to_centered_i64(v: u64) -> i64 {
    if v > IFMA512_HALF_P {
        -((IFMA512_P - v) as i64)
    } else {
        v as i64
    }
}

/// Map a small signed `i64` with `|v| < IFMA512_P` into `[0, IFMA512_P)`.
#[inline(always)]
pub const fn ifma512_from_small_i64(v: i64) -> u64 {
    if v >= 0 {
        v as u64
    } else {
        (v + IFMA512_P as i64) as u64
    }
}

/// Precomputed Shoup 52-bit negacyclic 512-point NTT plan for `IFMA512_P = 2^50 - 16383`.
#[derive(Clone, Debug)]
pub struct IfmaNttPlan512 {
    pub p: u64,
    pub p_neg52: u64,
    pub n_inv: u64,
    pub n_inv_s: u64,
    pub fwd_w: [u64; R512_D],
    pub fwd_ws: [u64; R512_D],
    pub inv_w: [u64; R512_D],
    pub inv_ws: [u64; R512_D],
    // Pre-packed 8-lane SIMD twiddles for the 3 register-level stages (`len = 4, 2, 1`, 32 ZMMs each).
    pub fwd_w4: [u64; 256],
    pub fwd_ws4: [u64; 256],
    pub fwd_w2: [u64; 256],
    pub fwd_ws2: [u64; 256],
    pub fwd_w1: [u64; 256],
    pub fwd_ws1: [u64; 256],
    pub inv_w4: [u64; 256],
    pub inv_ws4: [u64; 256],
    pub inv_w2: [u64; 256],
    pub inv_ws2: [u64; 256],
    pub inv_w1: [u64; 256],
    pub inv_ws1: [u64; 256],
}

impl Default for IfmaNttPlan512 {
    fn default() -> Self {
        Self::new()
    }
}

impl IfmaNttPlan512 {
    /// Build the exact negacyclic 512-point Shoup NTT plan for `IFMA512_P`.
    pub fn new() -> Self {
        let p = IFMA512_P;
        let psi = IFMA512_PSI;
        let psi_inv = mod_pow_u64(psi, p - 2, p);
        debug_assert_eq!(mod_pow_u64(psi, R512_D as u64, p), p - 1);
        debug_assert_eq!(((psi as u128 * psi_inv as u128) % p as u128) as u64, 1);

        let n_inv = IFMA512_N_INV;
        debug_assert_eq!(((R512_D as u128 * n_inv as u128) % p as u128) as u64, 1);

        let mut psi_pow = [1u64; R512_D];
        let mut psi_inv_pow = [1u64; R512_D];
        for i in 1..R512_D {
            psi_pow[i] = ((psi_pow[i - 1] as u128 * psi as u128) % p as u128) as u64;
            psi_inv_pow[i] = ((psi_inv_pow[i - 1] as u128 * psi_inv as u128) % p as u128) as u64;
        }

        let mut fwd_w = [1u64; R512_D];
        let mut fwd_ws = [0u64; R512_D];
        let mut inv_w = [1u64; R512_D];
        let mut inv_ws = [0u64; R512_D];

        let mut step = 1usize;
        while step < R512_D {
            for b in 0..step {
                let idx = step + b;
                let w = psi_pow[bitrev9(idx)];
                let wi = psi_inv_pow[bitrev9(idx)];
                fwd_w[idx] = w;
                fwd_ws[idx] = shoup_const_52_p512(w);
                inv_w[idx] = wi;
                inv_ws[idx] = shoup_const_52_p512(wi);
            }
            step <<= 1;
        }

        let mut fwd_w4 = [0u64; 256];
        let mut fwd_ws4 = [0u64; 256];
        let mut inv_w4 = [0u64; 256];
        let mut inv_ws4 = [0u64; 256];
        for b in 0..32 {
            let wa = fwd_w[64 + 2 * b];
            let wb = fwd_w[64 + 2 * b + 1];
            let wsa = fwd_ws[64 + 2 * b];
            let wsb = fwd_ws[64 + 2 * b + 1];
            let ia = inv_w[64 + 2 * b];
            let ib = inv_w[64 + 2 * b + 1];
            let isa = inv_ws[64 + 2 * b];
            let isb = inv_ws[64 + 2 * b + 1];
            for k in 0..4 {
                fwd_w4[b * 8 + k] = wa;
                fwd_w4[b * 8 + 4 + k] = wb;
                fwd_ws4[b * 8 + k] = wsa;
                fwd_ws4[b * 8 + 4 + k] = wsb;
                inv_w4[b * 8 + k] = ia;
                inv_w4[b * 8 + 4 + k] = ib;
                inv_ws4[b * 8 + k] = isa;
                inv_ws4[b * 8 + 4 + k] = isb;
            }
        }

        let mut fwd_w2 = [0u64; 256];
        let mut fwd_ws2 = [0u64; 256];
        let mut inv_w2 = [0u64; 256];
        let mut inv_ws2 = [0u64; 256];
        for b in 0..32 {
            for g in 0..4 {
                let idx = 128 + 4 * b + g;
                fwd_w2[b * 8 + 2 * g] = fwd_w[idx];
                fwd_w2[b * 8 + 2 * g + 1] = fwd_w[idx];
                fwd_ws2[b * 8 + 2 * g] = fwd_ws[idx];
                fwd_ws2[b * 8 + 2 * g + 1] = fwd_ws[idx];
                inv_w2[b * 8 + 2 * g] = inv_w[idx];
                inv_w2[b * 8 + 2 * g + 1] = inv_w[idx];
                inv_ws2[b * 8 + 2 * g] = inv_ws[idx];
                inv_ws2[b * 8 + 2 * g + 1] = inv_ws[idx];
            }
        }

        let mut fwd_w1 = [0u64; 256];
        let mut fwd_ws1 = [0u64; 256];
        let mut inv_w1 = [0u64; 256];
        let mut inv_ws1 = [0u64; 256];
        fwd_w1.copy_from_slice(&fwd_w[256..512]);
        fwd_ws1.copy_from_slice(&fwd_ws[256..512]);
        inv_w1.copy_from_slice(&inv_w[256..512]);
        inv_ws1.copy_from_slice(&inv_ws[256..512]);

        Self {
            p,
            p_neg52: (1u64 << 52) - p,
            n_inv,
            n_inv_s: shoup_const_52_p512(n_inv),
            fwd_w,
            fwd_ws,
            inv_w,
            inv_ws,
            fwd_w4,
            fwd_ws4,
            fwd_w2,
            fwd_ws2,
            fwd_w1,
            fwd_ws1,
            inv_w4,
            inv_ws4,
            inv_w2,
            inv_ws2,
            inv_w1,
            inv_ws1,
        }
    }

    /// Forward CT negacyclic 512-pt NTT (`normal -> bitrev`). Input lanes in `[0, p)`,
    /// output lanes in `[0, 2*p)`. Dispatches to AVX-512IFMA when available.
    #[inline]
    pub fn forward(&self, a: &mut [u64; R512_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_fwd_avx512(a, self);
            }
            return;
        }
        self.forward_scalar(a);
    }

    /// Forward CT negacyclic 512-pt NTT, pre-scaled by `n_inv` and canonicalized to `[0, p)`
    /// (for pre-scaled public-key tables reused across downstream unscaled inverse NTTs).
    #[inline]
    pub fn forward_i16_scaled(&self, poly: &[i16; R512_D]) -> [u64; R512_D] {
        let mut a = [0u64; R512_D];
        let p = self.p as i64;
        for j in 0..R512_D {
            let v = poly[j] as i64;
            a[j] = if v >= 0 { v as u64 } else { (v + p) as u64 };
        }
        self.forward(&mut a);
        self.scale_n_inv_canon(&mut a);
        a
    }

    /// Canonicalize `a` (lanes in `[0, 2*p)`) and multiply by `n_inv` into `[0, p)`.
    #[inline]
    pub fn scale_n_inv_canon(&self, a: &mut [u64; R512_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_scale_n_inv_avx512(a, self);
            }
            return;
        }
        let p = self.p;
        for v in a.iter_mut() {
            let t = shoup_mul_50(*v, self.n_inv, self.n_inv_s, p);
            *v = if t >= p { t - p } else { t };
        }
    }

    /// Unscaled inverse GS negacyclic 512-pt NTT (`bitrev -> normal`). Input lanes in `[0, 2*p)`,
    /// output lanes strictly canonical in `[0, p)`. Dispatches to AVX-512IFMA when available.
    #[inline]
    pub fn inverse_unscaled(&self, a: &mut [u64; R512_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_inv_unscaled_avx512(a, self);
            }
            return;
        }
        self.inverse_unscaled_scalar(a);
    }

    /// Full scaled inverse GS negacyclic 512-pt NTT (`bitrev -> normal`, divides by `512`).
    #[inline]
    pub fn inverse(&self, a: &mut [u64; R512_D]) {
        self.inverse_unscaled(a);
        self.scale_n_inv_canon(a);
    }

    /// Pointwise modular multiply `out[k] = a[k] * b[k] mod p` in `[0, 2*p)` using precomputed
    /// Shoup constants `b_shoup` (where `a[k] < 2*p`, `b[k] < p`).
    #[inline]
    pub fn pointwise_mul_shoup(
        &self,
        a: &[u64; R512_D],
        b: &[u64; R512_D],
        b_shoup: &[u64; R512_D],
        out: &mut [u64; R512_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_mul_shoup_avx512(a, b, b_shoup, out, self);
            }
            return;
        }
        let p = self.p;
        for k in 0..R512_D {
            out[k] = shoup_mul_50(a[k], b[k], b_shoup[k], p);
        }
    }

    /// Pointwise Shoup multiply-accumulate of 2 pairs:
    /// `out[k] = (a0[k] * b0[k] + a1[k] * b1[k]) mod 2*p` (`a_i < 2*p`, `b_i < p`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn pointwise_mac2_shoup(
        &self,
        a0: &[u64; R512_D],
        b0: &[u64; R512_D],
        bs0: &[u64; R512_D],
        a1: &[u64; R512_D],
        b1: &[u64; R512_D],
        bs1: &[u64; R512_D],
        out: &mut [u64; R512_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_mac2_shoup_avx512(
                    a0, b0, bs0, a1, b1, bs1, out, self,
                );
            }
            return;
        }
        let p = self.p;
        let two_p = p << 1;
        for k in 0..R512_D {
            let t0 = shoup_mul_50(a0[k], b0[k], bs0[k], p);
            let t1 = shoup_mul_50(a1[k], b1[k], bs1[k], p);
            let s = t0 + t1;
            out[k] = if s >= two_p { s - two_p } else { s };
        }
    }

    /// Pointwise Shoup multiply-accumulate of 4 pairs:
    /// `out[k] = sum_{q=0..4} (a_q[k] * b_q[k]) mod 2*p` (`a_q < 2*p`, `b_q < p`).
    #[inline]
    pub fn pointwise_mac4_shoup(
        &self,
        a: [&[u64; R512_D]; 4],
        b: [&[u64; R512_D]; 4],
        bs: [&[u64; R512_D]; 4],
        out: &mut [u64; R512_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_mac4_shoup_avx512(a, b, bs, out, self);
            }
            return;
        }
        let p = self.p;
        let two_p = p << 1;
        for k in 0..R512_D {
            let mut acc = shoup_mul_50(a[0][k], b[0][k], bs[0][k], p);
            for q in 1..4 {
                let t = shoup_mul_50(a[q][k], b[q][k], bs[q][k], p);
                let s = acc + t;
                acc = if s >= two_p { s - two_p } else { s };
            }
            out[k] = acc;
        }
    }

    /// General pointwise multiply `out[k] = (a[k] * b[k]) mod p` in `[0, p)` (for dynamic `b`).
    #[inline]
    pub fn pointwise_mul_general(
        &self,
        a: &[u64; R512_D],
        b: &[u64; R512_D],
        out: &mut [u64; R512_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::ifma::ifma_ntt512_mul_general_avx512(a, b, out, self);
            }
            return;
        }
        let p = self.p as u128;
        for k in 0..R512_D {
            out[k] = ((a[k] as u128 * b[k] as u128) % p) as u64;
        }
    }

    /// Portable scalar forward CT negacyclic 512-pt NTT (`normal -> bitrev`, outputs in `[0, 2*p)`).
    pub fn forward_scalar(&self, a: &mut [u64; R512_D]) {
        let p = self.p;
        let two_p = p << 1;
        let mut len = R512_D >> 1;
        let mut step = 1usize;
        while len >= 1 {
            for b in 0..step {
                let w = self.fwd_w[step + b];
                let ws = self.fwd_ws[step + b];
                let base = b * (len << 1);
                for j in 0..len {
                    let u = a[base + j];
                    let v = a[base + j + len];
                    let t = shoup_mul_50(v, w, ws, p);
                    let sum = u + t;
                    a[base + j] = if sum >= two_p { sum - two_p } else { sum };
                    let diff = u + two_p - t;
                    a[base + j + len] = if diff >= two_p { diff - two_p } else { diff };
                }
            }
            len >>= 1;
            step <<= 1;
        }
    }

    /// Portable scalar unscaled inverse GS negacyclic 512-pt NTT (`bitrev -> normal`, outputs in `[0, p)`).
    pub fn inverse_unscaled_scalar(&self, a: &mut [u64; R512_D]) {
        let p = self.p;
        let two_p = p << 1;
        let mut len = 1usize;
        let mut step = R512_D >> 1;
        while step >= 1 {
            for b in 0..step {
                let wi = self.inv_w[step + b];
                let wis = self.inv_ws[step + b];
                let base = b * (len << 1);
                for j in 0..len {
                    let u = a[base + j];
                    let v = a[base + j + len];
                    let sum = u + v;
                    a[base + j] = if sum >= two_p { sum - two_p } else { sum };
                    let diff = u + two_p - v;
                    a[base + j + len] = shoup_mul_50(diff, wi, wis, p);
                }
            }
            len <<= 1;
            step >>= 1;
        }
        for v in a.iter_mut() {
            if *v >= p {
                *v -= p;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ifma_ntt512_matches_schoolbook_negacyclic_exact() {
        let plan = IfmaNttPlan512::new();
        let mut a = [0i16; R512_D];
        let mut b = [0i16; R512_D];
        for i in 0..R512_D {
            a[i] = (((i * 137 + 29) % 12289) as i32 - 6144) as i16;
            b[i] = (((i * 251 + 73) % 4095) as i32 - 2047) as i16;
        }
        let mut expected = [0i64; R512_D];
        for i in 0..R512_D {
            for j in 0..R512_D {
                let prod = (a[i] as i64) * (b[j] as i64);
                if i + j < R512_D {
                    expected[i + j] += prod;
                } else {
                    expected[i + j - R512_D] -= prod;
                }
            }
        }

        let a_hat_scaled = plan.forward_i16_scaled(&a);
        let mut b_hat = [0u64; R512_D];
        for j in 0..R512_D {
            b_hat[j] = ifma512_from_small_i64(b[j] as i64);
        }
        plan.forward(&mut b_hat);
        let mut prod_hat = [0u64; R512_D];
        plan.pointwise_mul_general(&a_hat_scaled, &b_hat, &mut prod_hat);
        plan.inverse_unscaled(&mut prod_hat);
        for j in 0..R512_D {
            assert_eq!(ifma512_to_centered_i64(prod_hat[j]), expected[j]);
        }

        // Also test Shoup pointwise multiply + mac2 + mac4 bit-exactness
        let mut a_shoup = [0u64; R512_D];
        for k in 0..R512_D {
            a_shoup[k] = shoup_const_52_p512(a_hat_scaled[k]);
        }
        let mut prod_shoup = [0u64; R512_D];
        plan.pointwise_mul_shoup(&b_hat, &a_hat_scaled, &a_shoup, &mut prod_shoup);
        plan.inverse_unscaled(&mut prod_shoup);
        for j in 0..R512_D {
            assert_eq!(ifma512_to_centered_i64(prod_shoup[j]), expected[j]);
        }

        // Test mac2 and mac4 bit-exactness against 2x and 4x schoolbook sum
        let mut mac2 = [0u64; R512_D];
        plan.pointwise_mac2_shoup(
            &b_hat,
            &a_hat_scaled,
            &a_shoup,
            &b_hat,
            &a_hat_scaled,
            &a_shoup,
            &mut mac2,
        );
        plan.inverse_unscaled(&mut mac2);
        for j in 0..R512_D {
            assert_eq!(ifma512_to_centered_i64(mac2[j]), 2 * expected[j]);
        }

        let mut mac4 = [0u64; R512_D];
        plan.pointwise_mac4_shoup(
            [&b_hat, &b_hat, &b_hat, &b_hat],
            [&a_hat_scaled, &a_hat_scaled, &a_hat_scaled, &a_hat_scaled],
            [&a_shoup, &a_shoup, &a_shoup, &a_shoup],
            &mut mac4,
        );
        plan.inverse_unscaled(&mut mac4);
        for j in 0..R512_D {
            assert_eq!(ifma512_to_centered_i64(mac4[j]), 4 * expected[j]);
        }
    }
}
