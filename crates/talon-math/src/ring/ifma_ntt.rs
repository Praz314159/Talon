//! 50-bit Multi-Prime AVX-512IFMA (`vpmadd52`) Negacyclic $R_{128} = \Z\[Y\]/(Y^{128}+1)$ NTT & CRT Engine.
//!
//! Uses three 50-bit Crandall NTT primes $p_0, p_1, p_2 \in (2^{49}, 2^{50})$ with $p_r \equiv 1 \pmod{256}$:
//! - $p_0 = 2^{50} - 1791$
//! - $p_1 = 2^{50} - 16383$
//! - $p_2 = 2^{50} - 17663$
//!
//! Capacity:
//! - **2-prime CRT** ($p_0 p_1 \approx 2^{100}$): exact signed reconstruction up to $\pm 2^{99}$,
//!   covering all leaves with $L \le 512, |w_i| \le 2^{19}$ or $L \le 128, |w_i| \le 2^{21}$
//!   (Stage 1+, Jolt, Falcon, binary, 8/16-bit witnesses).
//! - **3-prime CRT** ($p_0 p_1 p_2 \approx 2^{150}$): exact signed reconstruction up to $\pm 2^{149}$,
//!   covering arbitrary 32-bit/62-bit witnesses AND full $Q_{64} \times Q_{64}$ products.
//! - **1-prime fold** ($p_0 \approx 2^{50}$): exact signed integer reconstruction up to $\pm 2^{49}$,
//!   covering exact Stage-0 challenge folding $\sum_{j=0}^{m-1} c_j W_{j,\rho}$ for 32-bit witnesses.

use crate::field::q64::{Q64_P, R128_D, q_add, q_mul, q_reduce128, q_sub};

/// Three largest 50-bit primes congruent to $1 \pmod{256}$.
pub const IFMA_P0: u64 = (1u64 << 50) - 1791; // 1_125_899_906_840_833
pub const IFMA_P1: u64 = (1u64 << 50) - 16383; // 1_125_899_906_826_241
pub const IFMA_P2: u64 = (1u64 << 50) - 17663; // 1_125_899_906_824_961

pub const IFMA_PRIMES: [u64; 3] = [IFMA_P0, IFMA_P1, IFMA_P2];
pub const IFMA_CS: [u64; 3] = [1791, 16383, 17663];

/// Primitive 256th roots of unity $\psi_r \pmod{p_r}$ ($\psi_r^{128} \equiv -1 \pmod{p_r}$).
pub const IFMA_PSIS: [u64; 3] = [
    519_714_843_716_310,
    240_623_462_320_751,
    659_524_819_489_429,
];

/// Exact CRT constants for signed 2-prime and 3-prime Garner reconstruction into $\Z_{Q_{64}}$.
pub(crate) const INV_P0_MOD_P1: u64 = 1_125_822_748_115_521;
pub(crate) const INV_P0P1_MOD_P2: u64 = 939_692_237_027_530;
pub(crate) const P0P1: u128 = (IFMA_P0 as u128) * (IFMA_P1 as u128);
pub(crate) const HALF_P0P1: u128 = (P0P1 - 1) / 2;
pub(crate) const HALF_P2: u64 = (IFMA_P2 - 1) / 2;
pub(crate) const P0P1_MOD_Q: u64 = 16_431_387_294_939_723_915;
pub(crate) const P0P1P2_MOD_Q: u64 = 11_387_292_948_744_221_726;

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
fn mod_inv_u64(a: u64, p: u64) -> u64 {
    mod_pow_u64(a, p - 2, p)
}

#[inline(always)]
fn bitrev7(x: usize) -> usize {
    let mut r = 0usize;
    let mut v = x;
    for _ in 0..7 {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

/// Shoup 52-bit constant `floor(w * 2^52 / p)` for AVX-512IFMA `vpmadd52hi`.
#[inline(always)]
fn shoup_const_52(w: u64, p: u64) -> u64 {
    (((w as u128) << 52) / (p as u128)) as u64
}

/// Scalar Shoup modular multiply (`x < 4*p < 2^52`, `w < p`, returns `x * w mod p` in `[0, 2*p)`).
#[inline(always)]
pub fn shoup_mul_50(x: u64, w: u64, w_shoup: u64, p: u64) -> u64 {
    let q = (((x as u128) * (w_shoup as u128)) >> 52) as u64;

    (x.wrapping_mul(w)).wrapping_sub(q.wrapping_mul(p)) & ((1u64 << 52) - 1)
}

/// Reduce a 50-bit Crandall `p = 2^50 - c` deferred IFMA accumulator `lo + 2^52 * hi`
/// (with `lo < 2^64`, `hi < 2^62`) to canonical `[0, p)`.
#[inline(always)]
pub fn reduce_ifma_acc(lo: u64, hi: u64, p: u64, c: u64) -> u64 {
    // Exact: lo + (hi << 52) == (lo & MASK50) + (lo >> 50)*c + hi*(4*c)  (mod p)
    // Using u128 with Crandall fold avoids any division completely!
    const MASK50: u64 = (1u64 << 50) - 1;
    let t: u128 = (lo & MASK50) as u128
        + ((lo >> 50) as u128) * (c as u128)
        + (hi as u128) * ((4 * c) as u128);
    // t < 2^50 + 2^14*2^15 + 2^62*2^17 < 2^80 -> 2 Crandall folds reduce to < 2*p!
    let t1: u64 = (t as u64 & MASK50) + ((t >> 50) as u64) * c;
    let t2: u64 = (t1 & MASK50) + (t1 >> 50) * c;
    let r = if t2 >= p { t2 - p } else { t2 };
    if r >= p { r - p } else { r }
}

/// Reduce signed `i64` (`|v| < 2^62`) to `[0, p)` for 50-bit prime `p`.
#[inline(always)]
pub fn i64_to_ifma_p(v: i64, p: u64) -> u64 {
    let r = v.rem_euclid(p as i64);
    r as u64
}

/// Reduce signed `i64` with `|v| < p` (e.g., 32-bit signed `|v| < 2^31`) to `[0, p)` in 1 branchless add.
#[inline(always)]
pub fn i64_small_to_ifma_p(v: i64, p: u64) -> u64 {
    if v >= 0 {
        v as u64
    } else {
        (v + p as i64) as u64
    }
}

/// Center `[0, p)` into `(-(p-1)/2, (p-1)/2]` as `i64`.
#[inline(always)]
pub fn ifma_p_to_centered_i64(v: u64, p: u64) -> i64 {
    let half = p >> 1;
    if v <= half {
        v as i64
    } else {
        (v as i64) - (p as i64)
    }
}

/// Division-free Crandall-50 reduction of `x < 2^100` modulo `p = 2^50 - c` (`c < 2^16`).
#[inline(always)]
pub fn reduce_u128_crandall50(x: u128, p: u64, c: u64) -> u64 {
    const MASK50: u64 = (1u64 << 50) - 1;
    let x0 = (x as u64) & MASK50;
    let x1 = (x >> 50) as u64;
    let t = (x0 as u128) + (x1 as u128) * (c as u128);
    let t1 = ((t as u64) & MASK50) + ((t >> 50) as u64) * c;
    if t1 >= p { t1 - p } else { t1 }
}

/// Center `u64 in [0, Q64_P)` to `(-Q64_P/2, Q64_P/2)` and reduce mod 50-bit Crandall prime `p = 2^50 - c`
/// using a division-free Crandall fold.
#[inline(always)]
pub fn centered_q64_to_ifma_p(v: u64, p: u64) -> u64 {
    const HALF_Q: u64 = (Q64_P - 1) / 2;
    const MASK50: u64 = (1u64 << 50) - 1;
    let c = (1u64 << 50) - p;
    if v <= HALF_Q {
        let t = (v & MASK50) + (v >> 50) * c;
        if t >= p { t - p } else { t }
    } else {
        let neg = Q64_P - v; // in [1, HALF_Q]
        let t = (neg & MASK50) + (neg >> 50) * c;
        let r = if t >= p { t - p } else { t };
        if r == 0 { 0 } else { p - r }
    }
}

/// Exact 2-prime signed Garner CRT (`(r0, r1)` in `[0, P0) x [0, P1)`) reconstructing
/// the unique centered integer `S in (-P0*P1/2, P0*P1/2)` and reducing `S mod Q64_P` (division-free).
#[inline(always)]
pub fn crt_ifma2_to_q(r0: u64, r1: u64) -> u64 {
    let r0_m1 = if r0 >= IFMA_P1 { r0 - IFMA_P1 } else { r0 };
    let diff = if r1 >= r0_m1 {
        r1 - r0_m1
    } else {
        r1 + IFMA_P1 - r0_m1
    };
    let k1 = reduce_u128_crandall50(
        (diff as u128) * (INV_P0_MOD_P1 as u128),
        IFMA_P1,
        IFMA_CS[1],
    );
    let x: u128 = (r0 as u128) + (k1 as u128) * (IFMA_P0 as u128);
    if x <= HALF_P0P1 {
        q_reduce128(x)
    } else {
        let mag = P0P1 - x;
        let qm = q_reduce128(mag);
        if qm == 0 { 0 } else { Q64_P - qm }
    }
}

/// Exact 3-prime signed Garner CRT (`(r0, r1, r2)` in `[0, P0) x [0, P1) x [0, P2)`) reconstructing
/// the unique centered integer `S in (-P0*P1*P2/2, P0*P1*P2/2)` and reducing `S mod Q64_P` (division-free).
#[inline(always)]
pub fn crt_ifma3_to_q(r0: u64, r1: u64, r2: u64) -> u64 {
    let r0_m1 = if r0 >= IFMA_P1 { r0 - IFMA_P1 } else { r0 };
    let diff1 = if r1 >= r0_m1 {
        r1 - r0_m1
    } else {
        r1 + IFMA_P1 - r0_m1
    };
    let k1 = reduce_u128_crandall50(
        (diff1 as u128) * (INV_P0_MOD_P1 as u128),
        IFMA_P1,
        IFMA_CS[1],
    );
    let x01: u128 = (r0 as u128) + (k1 as u128) * (IFMA_P0 as u128);

    let x01_m2 = reduce_u128_crandall50(x01, IFMA_P2, IFMA_CS[2]);
    let diff2 = if r2 >= x01_m2 {
        r2 - x01_m2
    } else {
        r2 + IFMA_P2 - x01_m2
    };
    let k2 = reduce_u128_crandall50(
        (diff2 as u128) * (INV_P0P1_MOD_P2 as u128),
        IFMA_P2,
        IFMA_CS[2],
    );

    let x_mod_q = q_add(q_reduce128(x01), q_mul(k2, P0P1_MOD_Q));
    let is_neg = k2 > HALF_P2 || (k2 == HALF_P2 && x01 > HALF_P0P1);
    if is_neg {
        q_sub(x_mod_q, P0P1P2_MOD_Q)
    } else {
        x_mod_q
    }
}

/// Precomputed 128-point negacyclic NTT plan for one 50-bit IFMA prime `p`.
///
/// - **Forward (Cooley-Tukey DIT, `len = 64, 32, 16, 8, 4, 2, 1`):** normal order -> bit-reversed order.
///   Zero bit-reversal, zero separate $\psi$ twist pass! Output lanes lie in `[0, 2*p) subset [0, 2^51)`.
/// - **Inverse (Gentleman-Sande DIF, `len = 1, 2, 4, 8, 16, 32, 64`):** bit-reversed order -> normal order.
///   Zero bit-reversal, `128^{-1}` folded into the final stage! Output lanes lie in `[0, p)`.
#[derive(Clone, Debug)]
pub struct IfmaNttPlan128 {
    pub p: u64,
    pub c: u64,
    pub p_neg52: u64,
    /// Scalar CT forward twiddles `fwd_w[k] = psi^{bitrev7(k)} mod p` (`k = 1..128`).
    pub fwd_w: [u64; R128_D],
    pub fwd_ws: [u64; R128_D],
    /// Scalar GS inverse twiddles `inv_w[k] = fwd_w[k]^{-1} mod p` (`k = 1..128`).
    pub inv_w: [u64; R128_D],
    pub inv_ws: [u64; R128_D],
    /// `inv_128 = 128^{-1} mod p` and `inv_128 * inv_w[1] mod p` (folded into final GS stage).
    pub inv_n: u64,
    pub inv_n_s: u64,
    pub inv_n_w1: u64,
    pub inv_n_w1_s: u64,

    // Pre-packed 8-lane vectors for AVX-512IFMA stages `len = 4, 2, 1` (8 pairs each = 64 u64s).
    pub fwd_w4: [u64; 64],
    pub fwd_ws4: [u64; 64],
    pub fwd_w2: [u64; 64],
    pub fwd_ws2: [u64; 64],
    pub fwd_w1: [u64; 64],
    pub fwd_ws1: [u64; 64],

    pub inv_w4: [u64; 64],
    pub inv_ws4: [u64; 64],
    pub inv_w2: [u64; 64],
    pub inv_ws2: [u64; 64],
    pub inv_w1: [u64; 64],
    pub inv_ws1: [u64; 64],
}

impl IfmaNttPlan128 {
    pub fn new(p: u64, c: u64, psi: u64) -> Self {
        debug_assert_eq!(p + c, 1u64 << 50);
        debug_assert_eq!(mod_pow_u64(psi, 128, p), p - 1);

        let mut fwd_w = [0u64; R128_D];
        let mut fwd_ws = [0u64; R128_D];
        let mut inv_w = [0u64; R128_D];
        let mut inv_ws = [0u64; R128_D];

        for k in 0..R128_D {
            let e = bitrev7(k) as u64;
            let w = mod_pow_u64(psi, e, p);
            let wi = mod_inv_u64(w, p);
            fwd_w[k] = w;
            fwd_ws[k] = shoup_const_52(w, p);
            inv_w[k] = wi;
            inv_ws[k] = shoup_const_52(wi, p);
        }

        let inv_n = mod_inv_u64(R128_D as u64, p);
        let inv_n_s = shoup_const_52(inv_n, p);
        let inv_n_w1 = (((inv_n as u128) * (inv_w[1] as u128)) % (p as u128)) as u64;
        let inv_n_w1_s = shoup_const_52(inv_n_w1, p);

        // Pack stage `len = 4`: `k = 16..32` (16 blocks, 2 per 8-lane vector, each repeated x4)
        let mut fwd_w4 = [0u64; 64];
        let mut fwd_ws4 = [0u64; 64];
        let mut inv_w4 = [0u64; 64];
        let mut inv_ws4 = [0u64; 64];
        for b in 0..8 {
            let k0 = 16 + 2 * b;
            let k1 = 16 + 2 * b + 1;
            for t in 0..4 {
                fwd_w4[b * 8 + t] = fwd_w[k0];
                fwd_ws4[b * 8 + t] = fwd_ws[k0];
                fwd_w4[b * 8 + 4 + t] = fwd_w[k1];
                fwd_ws4[b * 8 + 4 + t] = fwd_ws[k1];

                inv_w4[b * 8 + t] = inv_w[k0];
                inv_ws4[b * 8 + t] = inv_ws[k0];
                inv_w4[b * 8 + 4 + t] = inv_w[k1];
                inv_ws4[b * 8 + 4 + t] = inv_ws[k1];
            }
        }

        // Pack stage `len = 2`: `k = 32..64` (32 blocks, 4 per 8-lane vector, each repeated x2)
        let mut fwd_w2 = [0u64; 64];
        let mut fwd_ws2 = [0u64; 64];
        let mut inv_w2 = [0u64; 64];
        let mut inv_ws2 = [0u64; 64];
        for b in 0..8 {
            for g in 0..4 {
                let k = 32 + 4 * b + g;
                fwd_w2[b * 8 + 2 * g] = fwd_w[k];
                fwd_w2[b * 8 + 2 * g + 1] = fwd_w[k];
                fwd_ws2[b * 8 + 2 * g] = fwd_ws[k];
                fwd_ws2[b * 8 + 2 * g + 1] = fwd_ws[k];

                inv_w2[b * 8 + 2 * g] = inv_w[k];
                inv_w2[b * 8 + 2 * g + 1] = inv_w[k];
                inv_ws2[b * 8 + 2 * g] = inv_ws[k];
                inv_ws2[b * 8 + 2 * g + 1] = inv_ws[k];
            }
        }

        // Pack stage `len = 1`: `k = 64..128` (64 blocks, 8 per 8-lane vector)
        let mut fwd_w1 = [0u64; 64];
        let mut fwd_ws1 = [0u64; 64];
        let mut inv_w1 = [0u64; 64];
        let mut inv_ws1 = [0u64; 64];
        fwd_w1.copy_from_slice(&fwd_w[64..128]);
        fwd_ws1.copy_from_slice(&fwd_ws[64..128]);
        inv_w1.copy_from_slice(&inv_w[64..128]);
        inv_ws1.copy_from_slice(&inv_ws[64..128]);

        Self {
            p,
            c,
            p_neg52: (1u64 << 52) - p,
            fwd_w,
            fwd_ws,
            inv_w,
            inv_ws,
            inv_n,
            inv_n_s,
            inv_n_w1,
            inv_n_w1_s,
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

    /// Forward Cooley-Tukey negacyclic NTT (`normal -> bitrev`).
    /// Input lanes in `[0, 2*p)`, output lanes in `[0, 2*p)`.
    #[inline]
    pub fn forward(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::x86::ifma_ntt128_fwd_avx512(a, self);
            }
            return;
        }
        self.forward_scalar(a);
    }

    /// Forward NTT + canonical reduction to `[0, p)` (used when precomputing keys).
    #[inline]
    pub fn forward_canonical(&self, a: &mut [u64; R128_D]) {
        self.forward(a);
        let p = self.p;
        for v in a.iter_mut() {
            if *v >= p {
                *v -= p;
            }
        }
    }

    /// Inverse Gentleman-Sande negacyclic NTT (`bitrev -> normal`).
    /// Input lanes in `[0, 2*p)`, output lanes strictly canonical in `[0, p)`.
    #[inline]
    pub fn inverse(&self, a: &mut [u64; R128_D]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            unsafe {
                crate::arch::avx512::x86::ifma_ntt128_inv_avx512(a, self);
            }
            return;
        }
        self.inverse_scalar(a);
    }

    /// Portable reference CT forward NTT (`normal -> bitrev`), output in `[0, 2*p)`.
    pub fn forward_scalar(&self, a: &mut [u64; R128_D]) {
        let p = self.p;
        let two_p = p << 1;
        let mut k = 1usize;
        let mut len = R128_D >> 1;
        while len >= 1 {
            let mut start = 0usize;
            while start < R128_D {
                let w = self.fwd_w[k];
                let ws = self.fwd_ws[k];
                k += 1;
                for j in start..(start + len) {
                    let u = a[j];
                    let t = shoup_mul_50(a[j + len], w, ws, p);
                    let sum = u + t;
                    a[j] = if sum >= two_p { sum - two_p } else { sum };
                    let diff = u + two_p - t;
                    a[j + len] = if diff >= two_p { diff - two_p } else { diff };
                }
                start += 2 * len;
            }
            len >>= 1;
        }
    }

    /// Portable reference GS inverse NTT (`bitrev -> normal`), output canonical in `[0, p)`.
    pub fn inverse_scalar(&self, a: &mut [u64; R128_D]) {
        let p = self.p;
        let two_p = p << 1;
        let mut len = 1usize;
        while len < R128_D / 2 {
            let mut k = R128_D / (2 * len);
            let mut start = 0usize;
            while start < R128_D {
                let wi = self.inv_w[k];
                let wis = self.inv_ws[k];
                k += 1;
                for j in start..(start + len) {
                    let u = a[j];
                    let v = a[j + len];
                    let sum = u + v;
                    a[j] = if sum >= two_p { sum - two_p } else { sum };
                    let diff = u + two_p - v;
                    a[j + len] = shoup_mul_50(diff, wi, wis, p);
                }
                start += 2 * len;
            }
            len <<= 1;
        }
        // Final stage `len = 64` with `inv_128` folded into both branches
        for j in 0..64 {
            let u = a[j];
            let v = a[j + 64];
            let sum = u + v; // < 4*p < 2^52
            let diff = u + two_p - v; // < 4*p < 2^52
            let r0 = shoup_mul_50(sum, self.inv_n, self.inv_n_s, p);
            let r1 = shoup_mul_50(diff, self.inv_n_w1, self.inv_n_w1_s, p);
            a[j] = if r0 >= p { r0 - p } else { r0 };
            a[j + 64] = if r1 >= p { r1 - p } else { r1 };
        }
    }
}

/// Complete 3-prime 50-bit IFMA CRT NTT engine over $R_{128} = \Z\[Y\]/(Y^{128}+1)$.
#[derive(Clone, Debug)]
pub struct IfmaCrtNtt128 {
    pub plans: [IfmaNttPlan128; 3],
}

impl IfmaCrtNtt128 {
    pub fn new() -> Self {
        Self {
            plans: [
                IfmaNttPlan128::new(IFMA_P0, IFMA_CS[0], IFMA_PSIS[0]),
                IfmaNttPlan128::new(IFMA_P1, IFMA_CS[1], IFMA_PSIS[1]),
                IfmaNttPlan128::new(IFMA_P2, IFMA_CS[2], IFMA_PSIS[2]),
            ],
        }
    }
}

impl Default for IfmaCrtNtt128 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks::{GOLDILOCKS_P, gl_add_nc, gl_mul_nc};
    use crate::field::q64::{
        DualNegacyclicNtt128, crt_p1_p2_to_q, p2_add_nc, p2_from_i64, p2_mul_nc, q_from_i64,
    };
    use crate::transcript::FastPrng;

    fn gl_from_i64(v: i64) -> u64 {
        if v >= 0 {
            v as u64
        } else {
            GOLDILOCKS_P - ((-v) as u64)
        }
    }

    fn schoolbook_negacyclic_mod_p(a: &[u64; R128_D], b: &[u64; R128_D], p: u64) -> [u64; R128_D] {
        let mut out = [0u128; R128_D];
        let pm = p as u128;
        for i in 0..R128_D {
            for j in 0..R128_D {
                let prod = ((a[i] as u128) * (b[j] as u128)) % pm;
                if i + j < R128_D {
                    out[i + j] = (out[i + j] + prod) % pm;
                } else {
                    let idx = i + j - R128_D;
                    out[idx] = (out[idx] + pm - prod) % pm;
                }
            }
        }
        let mut res = [0u64; R128_D];
        for i in 0..R128_D {
            res[i] = out[i] as u64;
        }
        res
    }

    #[test]
    fn test_ifma_ntt128_exact_all_primes() {
        let crt = IfmaCrtNtt128::new();
        let mut prng = FastPrng::from_seed(&[0x5Au8; 32], 1);
        for plan in &crt.plans {
            let mut a = [0u64; R128_D];
            let mut b = [0u64; R128_D];
            for i in 0..R128_D {
                a[i] = prng.next_u64() % plan.p;
                b[i] = prng.next_u64() % plan.p;
            }
            // 1. Roundtrip
            let mut rt = a;
            plan.forward(&mut rt);
            plan.inverse(&mut rt);
            assert_eq!(rt, a, "roundtrip failed for p={}", plan.p);

            // 2. Negacyclic convolution matches schoolbook
            let expected = schoolbook_negacyclic_mod_p(&a, &b, plan.p);
            let mut ah = a;
            let mut bh = b;
            plan.forward_canonical(&mut ah);
            plan.forward(&mut bh);
            let mut prod = [0u64; R128_D];
            for i in 0..R128_D {
                let ab = (ah[i] as u128) * (bh[i] as u128);
                let lo = (ab & ((1u128 << 52) - 1)) as u64;
                let hi = (ab >> 52) as u64;
                prod[i] = reduce_ifma_acc(lo, hi, plan.p, plan.c);
            }
            plan.inverse(&mut prod);
            assert_eq!(prod, expected, "conv failed for p={}", plan.p);
        }
    }

    #[test]
    fn test_ifma_crt_2prime_and_3prime_match_dual_ntt() {
        let dual = DualNegacyclicNtt128::new();
        let ifma = IfmaCrtNtt128::new();
        let mut prng = FastPrng::from_seed(&[0x77u8; 32], 2);

        for &(label, leaf_polys, max_abs, use_3prime) in &[
            ("small_16b_L128_2p", 128usize, (1i64 << 16) - 1, false),
            ("small_20b_L128_2p", 128, (1i64 << 20) - 1, false),
            ("small_16b_L512_2p", 512, (1i64 << 16) - 1, false),
            ("signed_32b_L128_3p", 128, (1i64 << 31) - 1, true),
        ] {
            let mut ref_p1 = [0u64; R128_D];
            let mut ref_p2 = [0u64; R128_D];
            let mut acc_lo = [[0u64; R128_D]; 3];
            let mut acc_hi = [[0u64; R128_D]; 3];
            let n_primes = if use_3prime { 3 } else { 2 };

            for _j in 0..leaf_polys {
                let mut a_poly = [0u64; R128_D];
                let mut w_poly = [0i64; R128_D];
                for i in 0..R128_D {
                    a_poly[i] = prng.next_u64() % Q64_P;
                    let raw = (prng.next_u64() % (2 * max_abs as u64 + 1)) as i64 - max_abs;
                    w_poly[i] = raw;
                }
                // Reference via DualNegacyclicNtt128
                let mut a1 = a_poly;
                let mut a2 = a_poly;
                for i in 0..R128_D {
                    let c = crate::field::q64::q_to_centered_i64(a_poly[i]);
                    a1[i] = gl_from_i64(c);
                    a2[i] = p2_from_i64(c);
                }
                let mut x1 = [0u64; R128_D];
                let mut x2 = [0u64; R128_D];
                for i in 0..R128_D {
                    x1[i] = gl_from_i64(w_poly[i]);
                    x2[i] = p2_from_i64(w_poly[i]);
                }
                dual.forward_p1(&mut a1);
                dual.forward_p2(&mut a2);
                dual.forward_p1(&mut x1);
                dual.forward_p2(&mut x2);
                for i in 0..R128_D {
                    ref_p1[i] = gl_add_nc(ref_p1[i], gl_mul_nc(a1[i], x1[i]));
                    ref_p2[i] = p2_add_nc(ref_p2[i], p2_mul_nc(a2[i], x2[i]));
                }

                // IFMA multi-prime CRT path
                for r in 0..n_primes {
                    let plan = &ifma.plans[r];
                    let mut ar = [0u64; R128_D];
                    let mut xr = [0u64; R128_D];
                    for i in 0..R128_D {
                        ar[i] = centered_q64_to_ifma_p(a_poly[i], plan.p);
                        xr[i] = i64_small_to_ifma_p(w_poly[i], plan.p);
                    }
                    plan.forward_canonical(&mut ar);
                    plan.forward(&mut xr);
                    for i in 0..R128_D {
                        let prod = (ar[i] as u128) * (xr[i] as u128);
                        acc_lo[r][i] += (prod & ((1u128 << 52) - 1)) as u64;
                        acc_hi[r][i] += (prod >> 52) as u64;
                    }
                }
            }

            dual.inverse_p1(&mut ref_p1);
            dual.inverse_p2(&mut ref_p2);
            let mut ref_out = [0u64; R128_D];
            for i in 0..R128_D {
                ref_out[i] = crt_p1_p2_to_q(ref_p1[i], ref_p2[i]);
            }

            let mut res_r = [[0u64; R128_D]; 3];
            for r in 0..n_primes {
                let plan = &ifma.plans[r];
                for i in 0..R128_D {
                    res_r[r][i] = reduce_ifma_acc(acc_lo[r][i], acc_hi[r][i], plan.p, plan.c);
                }
                plan.inverse(&mut res_r[r]);
            }
            let mut got = [0u64; R128_D];
            for i in 0..R128_D {
                got[i] = if use_3prime {
                    crt_ifma3_to_q(res_r[0][i], res_r[1][i], res_r[2][i])
                } else {
                    crt_ifma2_to_q(res_r[0][i], res_r[1][i])
                };
            }
            assert_eq!(got, ref_out, "IFMA CRT mismatch for case {label}");
            let _ = q_from_i64(0);
        }
    }
}
