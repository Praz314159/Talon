//! 128-point negacyclic dual-prime NTT (`Goldilocks x Solinas-2`) for $R_q = \Z_q\[Y\]/(Y^{128} + 1)$.

use super::arith::*;
use crate::field::goldilocks::{
    GOLDILOCKS_P, gl_add_nc, gl_canon, gl_mul, gl_mul_nc, gl_pow, gl_sub_nc,
};

// =============================================================================
// 4. Direct 128-Point Negacyclic Dual-Prime NTT for `R_q = Z_q[Y]/(Y^128 + 1)`
// =============================================================================

/// Primitive 256th roots of unity: `psi^128 == -1 (mod p)`.
const PSI1_256: u64 = 0xBF79_143C_E60C_A966;
const PSI2_256: u64 = 0xD616_1BF7_2949_4E18;

#[derive(Clone)]
pub struct DualNegacyclicNtt128 {
    pub psi1_pow: [u64; R128_D],
    pub psi1_inv_pow: [u64; R128_D],
    /// Flat packed twiddles: stage `st` (`half = 1 << st`) lives at `[half .. 2*half)`.
    pub tw1_fwd: [u64; R128_D],
    pub tw1_inv: [u64; R128_D],
    pub inv_n1: u64,

    pub psi2_pow: [u64; R128_D],
    pub psi2_inv_pow: [u64; R128_D],
    pub tw2_fwd: [u64; R128_D],
    pub tw2_inv: [u64; R128_D],
    pub inv_n2: u64,
}

impl Default for DualNegacyclicNtt128 {
    fn default() -> Self {
        Self::new()
    }
}

impl DualNegacyclicNtt128 {
    pub fn new() -> Self {
        let n = R128_D;
        let psi1_inv = gl_pow(PSI1_256, GOLDILOCKS_P - 2);
        let psi2_inv = p2_inv(PSI2_256);
        let mut psi1_pow = [1u64; R128_D];
        let mut psi1_inv_pow = [1u64; R128_D];
        let mut psi2_pow = [1u64; R128_D];
        let mut psi2_inv_pow = [1u64; R128_D];
        for i in 1..n {
            psi1_pow[i] = gl_mul(psi1_pow[i - 1], PSI1_256);
            psi1_inv_pow[i] = gl_mul(psi1_inv_pow[i - 1], psi1_inv);
            psi2_pow[i] = p2_mul(psi2_pow[i - 1], PSI2_256);
            psi2_inv_pow[i] = p2_mul(psi2_inv_pow[i - 1], psi2_inv);
        }
        let w1 = gl_mul(PSI1_256, PSI1_256);
        let w1_inv = gl_pow(w1, GOLDILOCKS_P - 2);
        let w2 = p2_mul(PSI2_256, PSI2_256);
        let w2_inv = p2_inv(w2);

        let build_tw = |w_root: u64, mul_fn: fn(u64, u64) -> u64, pow_fn: fn(u64, u64) -> u64| {
            let mut tws = [1u64; R128_D];
            let mut len = 2usize;
            while len <= n {
                let half = len / 2;
                let step = pow_fn(w_root, (n / len) as u64);
                let mut cur = 1u64;
                for j in 0..half {
                    tws[half + j] = cur;
                    cur = mul_fn(cur, step);
                }
                len <<= 1;
            }
            tws
        };

        let inv_n1 = gl_pow(n as u64, GOLDILOCKS_P - 2);
        let inv_n2 = p2_inv(n as u64);
        for i in 0..n {
            psi1_inv_pow[i] = gl_mul(psi1_inv_pow[i], inv_n1);
            psi2_inv_pow[i] = p2_mul(psi2_inv_pow[i], inv_n2);
        }

        Self {
            psi1_pow,
            psi1_inv_pow,
            tw1_fwd: build_tw(w1, gl_mul, gl_pow),
            tw1_inv: build_tw(w1_inv, gl_mul, gl_pow),
            inv_n1,
            psi2_pow,
            psi2_inv_pow,
            tw2_fwd: build_tw(w2, p2_mul, p2_pow),
            tw2_inv: build_tw(w2_inv, p2_mul, p2_pow),
            inv_n2,
        }
    }

    #[inline(always)]
    fn bit_reverse(a: &mut [u64; R128_D]) {
        const BITREV128: [u8; 128] = [
            0, 64, 32, 96, 16, 80, 48, 112, 8, 72, 40, 104, 24, 88, 56, 120, 4, 68, 36, 100, 20,
            84, 52, 116, 12, 76, 44, 108, 28, 92, 60, 124, 2, 66, 34, 98, 18, 82, 50, 114, 10, 74,
            42, 106, 26, 90, 58, 122, 6, 70, 38, 102, 22, 86, 54, 118, 14, 78, 46, 110, 30, 94, 62,
            126, 1, 65, 33, 97, 17, 81, 49, 113, 9, 73, 41, 105, 25, 89, 57, 121, 5, 69, 37, 101,
            21, 85, 53, 117, 13, 77, 45, 109, 29, 93, 61, 125, 3, 67, 35, 99, 19, 83, 51, 115, 11,
            75, 43, 107, 27, 91, 59, 123, 7, 71, 39, 103, 23, 87, 55, 119, 15, 79, 47, 111, 31, 95,
            63, 127,
        ];
        for i in 0..R128_D {
            let j = BITREV128[i] as usize;
            if i < j {
                a.swap(i, j);
            }
        }
    }

    #[inline]
    pub fn forward_p1(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt128_fwd_avx512(a, &self.psi1_pow, &self.tw1_fwd);
            }
            return;
        }
        for i in 0..R128_D {
            a[i] = gl_mul_nc(a[i], self.psi1_pow[i]);
        }
        Self::bit_reverse(a);
        // Stage 0 (half = 1, tw = 1): zero muls!
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = gl_add_nc(u, v);
            a[base + 1] = gl_sub_nc(u, v);
            base += 2;
        }
        // Stages 1..7 (half = 2, 4, 8, 16, 32, 64)
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw1_fwd[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = gl_add_nc(u0, v0);
                a[base + half] = gl_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = gl_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = gl_add_nc(u, v);
                    a[base + j + half] = gl_sub_nc(u, v);
                }
                base += len;
            }
        }
    }

    #[inline]
    pub fn inverse_p1(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt128_inv_avx512(
                    a,
                    &self.psi1_inv_pow,
                    &self.tw1_inv,
                );
            }
            return;
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = gl_add_nc(u, v);
            a[base + 1] = gl_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw1_inv[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = gl_add_nc(u0, v0);
                a[base + half] = gl_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = gl_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = gl_add_nc(u, v);
                    a[base + j + half] = gl_sub_nc(u, v);
                }
                base += len;
            }
        }
        for i in 0..R128_D {
            a[i] = gl_canon(gl_mul_nc(a[i], self.psi1_inv_pow[i]));
        }
    }

    #[inline]
    pub fn forward_p2(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::p2_ntt128_fwd_avx512(a, &self.psi2_pow, &self.tw2_fwd);
            }
            return;
        }
        for i in 0..R128_D {
            a[i] = p2_mul_nc(a[i], self.psi2_pow[i]);
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = p2_add_nc(u, v);
            a[base + 1] = p2_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw2_fwd[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = p2_add_nc(u0, v0);
                a[base + half] = p2_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = p2_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = p2_add_nc(u, v);
                    a[base + j + half] = p2_sub_nc(u, v);
                }
                base += len;
            }
        }
    }

    #[inline]
    pub fn inverse_p2(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::p2_ntt128_inv_avx512(
                    a,
                    &self.psi2_inv_pow,
                    &self.tw2_inv,
                );
            }
            return;
        }
        Self::bit_reverse(a);
        let mut base = 0usize;
        while base < R128_D {
            let u = a[base];
            let v = a[base + 1];
            a[base] = p2_add_nc(u, v);
            a[base + 1] = p2_sub_nc(u, v);
            base += 2;
        }
        for st in 1..7 {
            let half = 1usize << st;
            let len = half << 1;
            let tw = &self.tw2_inv[half..len];
            let mut base = 0usize;
            while base < R128_D {
                let u0 = a[base];
                let v0 = a[base + half];
                a[base] = p2_add_nc(u0, v0);
                a[base + half] = p2_sub_nc(u0, v0);
                for j in 1..half {
                    let u = a[base + j];
                    let v = p2_mul_nc(a[base + j + half], tw[j]);
                    a[base + j] = p2_add_nc(u, v);
                    a[base + j + half] = p2_sub_nc(u, v);
                }
                base += len;
            }
        }
        for i in 0..R128_D {
            a[i] = p2_canon(p2_mul_nc(a[i], self.psi2_inv_pow[i]));
        }
    }

    /// Precompute `(ntt_p1, ntt_p2)` of a polynomial in `R_q` (coefficients in `[0, q)`).
    #[inline]
    pub fn precompute_q(&self, a: &[u64; R128_D]) -> ([u64; R128_D], [u64; R128_D]) {
        let mut a1 = [0u64; R128_D];
        let mut a2 = [0u64; R128_D];
        for i in 0..R128_D {
            let c = q_canon(a[i]);
            a1[i] = if c >= GOLDILOCKS_P {
                c - GOLDILOCKS_P
            } else {
                c
            };
            a2[i] = p2_canon(c);
        }
        self.forward_p1(&mut a1);
        self.forward_p2(&mut a2);
        (a1, a2)
    }

    /// Exact product of two arbitrary polynomials in `R_q = Z_q[Y]/(Y^128 + 1)`.
    /// Splits `b = b_lo + 2^32 * b_hi` (each limb `< 2^32`) so exact product `< 128 * 2^32 * q < 2^103 << p1*p2/2`.
    pub fn mul_full_q(
        &self,
        a_p1: &[u64; R128_D],
        a_p2: &[u64; R128_D],
        b: &[u64; R128_D],
    ) -> [u64; R128_D] {
        let mut bl1 = [0u64; R128_D];
        let mut bl2 = [0u64; R128_D];
        let mut bh1 = [0u64; R128_D];
        let mut bh2 = [0u64; R128_D];
        for i in 0..R128_D {
            let v = q_canon(b[i]);
            let lo = v & 0xFFFF_FFFF;
            let hi = v >> 32;
            bl1[i] = lo;
            bl2[i] = lo;
            bh1[i] = hi;
            bh2[i] = hi;
        }
        self.forward_p1(&mut bl1);
        self.forward_p2(&mut bl2);
        self.forward_p1(&mut bh1);
        self.forward_p2(&mut bh2);
        for s in 0..R128_D {
            bl1[s] = gl_mul(bl1[s], a_p1[s]);
            bl2[s] = p2_mul(bl2[s], a_p2[s]);
            bh1[s] = gl_mul(bh1[s], a_p1[s]);
            bh2[s] = p2_mul(bh2[s], a_p2[s]);
        }
        self.inverse_p1(&mut bl1);
        self.inverse_p2(&mut bl2);
        self.inverse_p1(&mut bh1);
        self.inverse_p2(&mut bh2);
        let shift32 = 1u64 << 32;
        let mut out = [0u64; R128_D];
        for i in 0..R128_D {
            let lo_q = crt_p1_p2_to_q(bl1[i], bl2[i]);
            let hi_q = crt_p1_p2_to_q(bh1[i], bh2[i]);
            out[i] = q_add(lo_q, q_mul(hi_q, shift32));
        }
        out
    }

    /// Exact negacyclic product `a * b mod (Y^128 + 1)` over `F_{q^2}` (for verifier Tree-Ajtai MLE).
    pub fn mul_q64_ext_by_precomp(
        &self,
        a_p1: &[u64; R128_D],
        a_p2: &[u64; R128_D],
        b: &[Q64Ext; R128_D],
    ) -> [Q64Ext; R128_D] {
        let mut b0 = [0u64; R128_D];
        let mut b1 = [0u64; R128_D];
        for i in 0..R128_D {
            b0[i] = b[i].c0;
            b1[i] = b[i].c1;
        }
        let r0 = self.mul_full_q(a_p1, a_p2, &b0);
        let r1 = self.mul_full_q(a_p1, a_p2, &b1);
        let mut out = [Q64Ext::ZERO; R128_D];
        for i in 0..R128_D {
            out[i] = Q64Ext {
                c0: r0[i],
                c1: r1[i],
            };
        }
        out
    }
}

/// Adjoint of negacyclic multiplication by `a in R_q`: for `alpha in F_{q^2}^128`,
/// computes `out[j] = sum_k alpha[k] * (a * Y^j)_k = sum_k alpha[k] * a_{k - j}` (negacyclic).
/// Notice `(a^adj)_0 = a_0` and `(a^adj)_t = -a_{128 - t}` for `1 <= t < 128`!
#[inline]
pub fn negacyclic_adjoint_poly_q(a: &[u64; R128_D]) -> [u64; R128_D] {
    let mut adj = [0u64; R128_D];
    adj[0] = q_canon(a[0]);
    for t in 1..R128_D {
        adj[t] = q_neg(q_canon(a[R128_D - t]));
    }
    adj
}
