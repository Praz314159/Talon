//! 50-bit Crandall AVX-512IFMA (`vpmadd52`) 648-point cyclotomic NTT over
//! $S_{648} = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ and exact factor-free $S_{648}$ trace-adjoint!
//!
//! Primes congruent to $1 \pmod{1944}$ in $(2^{49}, 2^{50})$:
//! - `IFMA_S648_P0 = 2^50 - 4287`  (`±5.63e14` single-prime exact integer capacity!)
//! - `IFMA_S648_P1 = 2^50 - 12063` (2-prime fallback capacity `±6.34e29` for pathological inputs)
//!
//! Replaces both 2×31-bit CRT `ExactS648Mul64` (single prime!) and 2048-pt Goldilocks `GlNtt2048`
//! (exact factor-free $S_{648}$ trace-adjoint in 648 points with `22+21+21`-bit limb splitting).

use crate::field::q64::{Q64_P, Q64Ext, q_add, q_neg, q_reduce128};
use crate::ring::ifma_ntt::{
    i64_small_to_ifma_p, i64_to_ifma_p, ifma_p_to_centered_i64, reduce_ifma_acc,
    reduce_u128_crandall50, shoup_mul_50,
};

use super::{S648_D, S648_N81};

/// Largest 50-bit Crandall prime congruent to `1 (mod 1944)`.
pub const IFMA_S648_P0: u64 = (1u64 << 50) - 4287; // 1_125_899_906_838_337
pub const IFMA_S648_C0: u64 = 4287;
pub const IFMA_S648_Z0: u64 = 966_515_411_692_518;

/// Second-largest 50-bit Crandall prime congruent to `1 (mod 1944)` (pathological 2-prime fallback).
pub const IFMA_S648_P1: u64 = (1u64 << 50) - 12063; // 1_125_899_906_830_561
pub const IFMA_S648_C1: u64 = 12063;
pub const IFMA_S648_Z1: u64 = 547_044_222_236_405;

#[inline(always)]
fn mod_pow_u64(base: u64, mut exp: u64, p: u64) -> u64 {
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
    acc as u64
}

#[inline(always)]
fn shoup_const_52(w: u64, p: u64) -> u64 {
    (((w as u128) << 52) / (p as u128)) as u64
}

#[inline(always)]
fn mod_add_2p(a: u64, b: u64, two_p: u64) -> u64 {
    let s = a + b;
    if s >= two_p { s - two_p } else { s }
}

#[inline(always)]
fn mod_sub_2p(a: u64, b: u64, two_p: u64) -> u64 {
    let d = a + two_p - b;
    if d >= two_p { d - two_p } else { d }
}

/// Precomputed 648-point Shoup 50-bit Crandall NTT plan over $S_{648}$.
#[derive(Clone, Debug)]
pub struct IfmaNttPlan648 {
    pub p: u64,
    pub c: u64,
    pub p_neg52: u64,
    pub w6: u64,
    pub w6_s: u64,
    pub inv_2w6m1_324: u64,
    pub inv_2w6m1_324_s: u64,
    pub inv324: u64,
    pub inv324_s: u64,
    pub fwd_l1: [u64; 2],
    pub fwd_l1_s: [u64; 2],
    pub fwd_l2: [u64; 4],
    pub fwd_l2_s: [u64; 4],
    pub inv_l1: [u64; 2],
    pub inv_l1_s: [u64; 2],
    pub inv_l2: [u64; 4],
    pub inv_l2_s: [u64; 4],
    pub w3: u64,
    pub w3_s: u64,
    pub r3_fwd_a1: [Vec<[u64; 8]>; 4],
    pub r3_fwd_a1_s: [Vec<[u64; 8]>; 4],
    pub r3_fwd_a2: [Vec<[u64; 8]>; 4],
    pub r3_fwd_a2_s: [Vec<[u64; 8]>; 4],
    pub r3_inv_a1: [Vec<[u64; 8]>; 4],
    pub r3_inv_a1_s: [Vec<[u64; 8]>; 4],
    pub r3_inv_a2: [Vec<[u64; 8]>; 4],
    pub r3_inv_a2_s: [Vec<[u64; 8]>; 4],
}

impl IfmaNttPlan648 {
    /// Construct the primary 50-bit Crandall plan (`p0 = 2^50 - 4287`).
    pub fn new_p0() -> Self {
        Self::new(IFMA_S648_P0, IFMA_S648_C0, IFMA_S648_Z0)
    }

    /// Construct the secondary 50-bit Crandall plan (`p1 = 2^50 - 12063`).
    pub fn new_p1() -> Self {
        Self::new(IFMA_S648_P1, IFMA_S648_C1, IFMA_S648_Z1)
    }

    pub fn new(p: u64, c: u64, z: u64) -> Self {
        debug_assert_eq!(p + c, 1u64 << 50);
        debug_assert_eq!(mod_pow_u64(z, 1944, p), 1);
        debug_assert_ne!(mod_pow_u64(z, 972, p), 1);
        debug_assert_ne!(mod_pow_u64(z, 648, p), 1);

        let p_neg52 = (1u64 << 52) - p;
        let e0 = [324u64, 1620u64];
        let w6 = mod_pow_u64(z, 324, p);
        let two_w6_m1 = (2 * w6 + p - 1) % p;
        let inv_2w6m1 = mod_pow_u64(two_w6_m1, p - 2, p);
        let inv324 = mod_pow_u64(324, p - 2, p);
        let inv_2w6m1_324 = ((inv_2w6m1 as u128 * inv324 as u128) % p as u128) as u64;

        let mut e1 = [0u64; 4];
        let mut fwd_l1 = [0u64; 2];
        let mut inv_l1 = [0u64; 2];
        for b in 0..2 {
            let half = e0[b] / 2;
            fwd_l1[b] = mod_pow_u64(z, half, p);
            inv_l1[b] = mod_pow_u64(fwd_l1[b], p - 2, p);
            e1[2 * b] = half;
            e1[2 * b + 1] = (half + 972) % 1944;
        }
        let mut e2 = [0u64; 8];
        let mut fwd_l2 = [0u64; 4];
        let mut inv_l2 = [0u64; 4];
        for b in 0..4 {
            let half = e1[b] / 2;
            fwd_l2[b] = mod_pow_u64(z, half, p);
            inv_l2[b] = mod_pow_u64(fwd_l2[b], p - 2, p);
            e2[2 * b] = half;
            e2[2 * b + 1] = (half + 972) % 1944;
        }
        let w3 = mod_pow_u64(z, 648, p);

        let mut exps: Vec<[u64; 8]> = vec![e2];
        let mut r3_fwd_a1: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_fwd_a1_s: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_fwd_a2: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_fwd_a2_s: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a1: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a1_s: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a2: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a2_s: [Vec<[u64; 8]>; 4] = Default::default();

        for s in 0..4 {
            let mut next = Vec::with_capacity(exps.len() * 3);
            let mut fa1 = Vec::with_capacity(exps.len());
            let mut fa1s = Vec::with_capacity(exps.len());
            let mut fa2 = Vec::with_capacity(exps.len());
            let mut fa2s = Vec::with_capacity(exps.len());
            let mut ia1 = Vec::with_capacity(exps.len());
            let mut ia1s = Vec::with_capacity(exps.len());
            let mut ia2 = Vec::with_capacity(exps.len());
            let mut ia2s = Vec::with_capacity(exps.len());
            for eb in &exps {
                let (mut a1, mut a2, mut i1, mut i2) = ([0u64; 8], [0u64; 8], [0u64; 8], [0u64; 8]);
                let (mut a1s, mut a2s, mut i1s, mut i2s) =
                    ([0u64; 8], [0u64; 8], [0u64; 8], [0u64; 8]);
                let (mut c0, mut c1, mut c2) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                for l in 0..8 {
                    let et = eb[l] / 3;
                    let al = mod_pow_u64(z, et, p);
                    let al2 = ((al as u128 * al as u128) % p as u128) as u64;
                    let ial = mod_pow_u64(al, p - 2, p);
                    let ial2 = ((ial as u128 * ial as u128) % p as u128) as u64;
                    a1[l] = al;
                    a1s[l] = shoup_const_52(al, p);
                    a2[l] = al2;
                    a2s[l] = shoup_const_52(al2, p);
                    i1[l] = ial;
                    i1s[l] = shoup_const_52(ial, p);
                    i2[l] = ial2;
                    i2s[l] = shoup_const_52(ial2, p);
                    c0[l] = et;
                    c1[l] = (et + 648) % 1944;
                    c2[l] = (et + 1296) % 1944;
                }
                fa1.push(a1);
                fa1s.push(a1s);
                fa2.push(a2);
                fa2s.push(a2s);
                ia1.push(i1);
                ia1s.push(i1s);
                ia2.push(i2);
                ia2s.push(i2s);
                next.push(c0);
                next.push(c1);
                next.push(c2);
            }
            r3_fwd_a1[s] = fa1;
            r3_fwd_a1_s[s] = fa1s;
            r3_fwd_a2[s] = fa2;
            r3_fwd_a2_s[s] = fa2s;
            r3_inv_a1[s] = ia1;
            r3_inv_a1_s[s] = ia1s;
            r3_inv_a2[s] = ia2;
            r3_inv_a2_s[s] = ia2s;
            exps = next;
        }

        Self {
            p,
            c,
            p_neg52,
            w6,
            w6_s: shoup_const_52(w6, p),
            inv_2w6m1_324,
            inv_2w6m1_324_s: shoup_const_52(inv_2w6m1_324, p),
            inv324,
            inv324_s: shoup_const_52(inv324, p),
            fwd_l1,
            fwd_l1_s: std::array::from_fn(|i| shoup_const_52(fwd_l1[i], p)),
            fwd_l2,
            fwd_l2_s: std::array::from_fn(|i| shoup_const_52(fwd_l2[i], p)),
            inv_l1,
            inv_l1_s: std::array::from_fn(|i| shoup_const_52(inv_l1[i], p)),
            inv_l2,
            inv_l2_s: std::array::from_fn(|i| shoup_const_52(inv_l2[i], p)),
            w3,
            w3_s: shoup_const_52(w3, p),
            r3_fwd_a1,
            r3_fwd_a1_s,
            r3_fwd_a2,
            r3_fwd_a2_s,
            r3_inv_a1,
            r3_inv_a1_s,
            r3_inv_a2,
            r3_inv_a2_s,
        }
    }

    /// Forward NTT on canonical `u64` inputs in `[0, p)`. Output lanes lie in `[0, 2*p)`.
    pub fn forward_u64(&self, coeffs: &[u64; S648_D]) -> [[u64; 8]; S648_N81] {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            let mut out = [[0u64; 8]; S648_N81];
            unsafe {
                crate::arch::avx512::x86::ifma_ntt648_fwd_u64_avx512(coeffs, self, &mut out);
            }
            return out;
        }
        self.forward_u64_scalar(coeffs)
    }

    /// Portable Shoup forward NTT on canonical `u64` inputs in `[0, p)`. Output in `[0, 2*p)`.
    pub fn forward_u64_scalar(&self, coeffs: &[u64; S648_D]) -> [[u64; 8]; S648_N81] {
        let p = self.p;
        let two_p = p << 1;
        let mut buf = [[0u64; 8]; S648_N81];
        for i in 0..S648_N81 {
            let mut l0 = [0u64; 8];
            for j in 0..4 {
                let a = coeffs[i + S648_N81 * j];
                let b = coeffs[i + S648_N81 * (j + 4)];
                let t = shoup_mul_50(b, self.w6, self.w6_s, p);
                l0[j] = mod_add_2p(a, t, two_p);
                l0[j + 4] = mod_sub_2p(mod_add_2p(a, b, two_p), t, two_p);
            }
            let mut l1 = [0u64; 8];
            for blk in 0..2 {
                let z = self.fwd_l1[blk];
                let zs = self.fwd_l1_s[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = shoup_mul_50(b, z, zs, p);
                    l1[base + j] = mod_add_2p(a, t, two_p);
                    l1[base + j + 2] = mod_sub_2p(a, t, two_p);
                }
            }
            for blk in 0..4 {
                let z = self.fwd_l2[blk];
                let zs = self.fwd_l2_s[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = shoup_mul_50(b, z, zs, p);
                buf[i][base] = mod_add_2p(a, t, two_p);
                buf[i][base + 1] = mod_sub_2p(a, t, two_p);
            }
        }
        let mut step = 27usize;
        for s in 0..4 {
            let n_blks = self.r3_fwd_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let a1 = self.r3_fwd_a1[s][blk];
                let a1s = self.r3_fwd_a1_s[s][blk];
                let a2 = self.r3_fwd_a2[s][blk];
                let a2s = self.r3_fwd_a2_s[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    for l in 0..8 {
                        let x0 = buf[i0][l];
                        let t1 = shoup_mul_50(buf[i1][l], a1[l], a1s[l], p);
                        let t2 = shoup_mul_50(buf[i2][l], a2[l], a2s[l], p);
                        let sum12 = mod_add_2p(t1, t2, two_p);
                        let y0 = mod_add_2p(x0, sum12, two_p);
                        let diff12 = t1 + two_p - t2; // < 4*p < 2^52
                        let d = shoup_mul_50(diff12, self.w3, self.w3_s, p);
                        let y1 = mod_add_2p(mod_sub_2p(x0, t2, two_p), d, two_p);
                        let y2 = mod_sub_2p(mod_sub_2p(x0, t1, two_p), d, two_p);
                        buf[i0][l] = y0;
                        buf[i1][l] = y1;
                        buf[i2][l] = y2;
                    }
                }
            }
            step /= 3;
        }
        buf
    }

    /// Forward NTT on `i16` coefficients (automatically maps negative values into `[0, p)`).
    #[inline]
    pub fn forward_i16(&self, coeffs: &[i16; S648_D]) -> [[u64; 8]; S648_N81] {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            let mut out = [[0u64; 8]; S648_N81];
            unsafe {
                crate::arch::avx512::x86::ifma_ntt648_fwd_i16_avx512(coeffs, self, &mut out);
            }
            return out;
        }
        let mut u = [0u64; S648_D];
        for i in 0..S648_D {
            u[i] = i64_small_to_ifma_p(coeffs[i] as i64, self.p);
        }
        self.forward_u64_scalar(&u)
    }

    /// Forward NTT on `i64` coefficients (`|c| < 2^62`).
    #[inline]
    pub fn forward_i64(&self, coeffs: &[i64; S648_D]) -> [[u64; 8]; S648_N81] {
        let mut u = [0u64; S648_D];
        let p_i = self.p as i64;
        for i in 0..S648_D {
            let c = coeffs[i];
            u[i] = if c >= 0 && c < p_i {
                c as u64
            } else if c < 0 && c > -p_i {
                (c + p_i) as u64
            } else {
                i64_to_ifma_p(c, self.p)
            };
        }
        self.forward_u64(&u)
    }

    /// Inverse NTT on inputs in `[0, 2*p)`. Output lanes are strictly canonical in `[0, p)`.
    pub fn inverse_u64(&self, ntt: &[[u64; 8]; S648_N81]) -> [u64; S648_D] {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            let mut out = [0u64; S648_D];
            unsafe {
                crate::arch::avx512::x86::ifma_ntt648_inv_u64_avx512(ntt, self, &mut out);
            }
            return out;
        }
        self.inverse_u64_scalar(ntt)
    }

    /// Portable Shoup inverse NTT on inputs in `[0, 2*p)`. Output canonical in `[0, p)`.
    pub fn inverse_u64_scalar(&self, ntt: &[[u64; 8]; S648_N81]) -> [u64; S648_D] {
        let p = self.p;
        let two_p = p << 1;
        let mut buf = *ntt;
        let mut step = 1usize;
        for s in (0..4).rev() {
            let n_blks = self.r3_inv_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let ia1 = self.r3_inv_a1[s][blk];
                let ia1s = self.r3_inv_a1_s[s][blk];
                let ia2 = self.r3_inv_a2[s][blk];
                let ia2s = self.r3_inv_a2_s[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    for l in 0..8 {
                        let y0 = buf[i0][l];
                        let y1 = buf[i1][l];
                        let y2 = buf[i2][l];
                        let d = shoup_mul_50(y1 + two_p - y2, self.w3, self.w3_s, p);
                        buf[i0][l] = mod_add_2p(y0, mod_add_2p(y1, y2, two_p), two_p);
                        let u1 = mod_sub_2p(y0, y1, two_p) + two_p - d; // < 4*p < 2^52
                        let u2 = mod_sub_2p(y0, y2, two_p) + d; // < 4*p < 2^52
                        buf[i1][l] = shoup_mul_50(u1, ia1[l], ia1s[l], p);
                        buf[i2][l] = shoup_mul_50(u2, ia2[l], ia2s[l], p);
                    }
                }
            }
            step *= 3;
        }
        let mut out = [0u64; S648_D];
        for i in 0..S648_N81 {
            let arr = buf[i];
            let mut l1 = [0u64; 8];
            for blk in 0..4 {
                let iz = self.inv_l2[blk];
                let izs = self.inv_l2_s[blk];
                let base = blk * 2;
                let u = arr[base];
                let v = arr[base + 1];
                l1[base] = mod_add_2p(u, v, two_p);
                l1[base + 1] = shoup_mul_50(u + two_p - v, iz, izs, p);
            }
            let mut l0 = [0u64; 8];
            for blk in 0..2 {
                let iz = self.inv_l1[blk];
                let izs = self.inv_l1_s[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let u = l1[base + j];
                    let v = l1[base + j + 2];
                    l0[base + j] = mod_add_2p(u, v, two_p);
                    l0[base + j + 2] = shoup_mul_50(u + two_p - v, iz, izs, p);
                }
            }
            for j in 0..4 {
                let gp = l0[j];
                let gm = l0[j + 4];
                // f1 / 324 = (gp - gm) * (inv_2w6m1 * inv324)
                let f1 = shoup_mul_50(gp + two_p - gm, self.inv_2w6m1_324, self.inv_2w6m1_324_s, p);
                // f0 / 324 = gp * inv324 - w6 * (f1 / 324)
                let gp_s = shoup_mul_50(gp, self.inv324, self.inv324_s, p);
                let w6_f1 = shoup_mul_50(f1, self.w6, self.w6_s, p);
                let mut r0 = mod_sub_2p(gp_s, w6_f1, two_p);
                let mut r1 = f1;
                if r0 >= p {
                    r0 -= p;
                }
                if r1 >= p {
                    r1 -= p;
                }
                out[i + S648_N81 * j] = r0;
                out[i + S648_N81 * (j + 4)] = r1;
            }
        }
        out
    }

    /// Portable deferred-reduction multiply-accumulate (`acc_lo/hi += a * b`) across all 648 slots.
    #[inline]
    pub fn mac_deferred(
        acc_lo: &mut [[u64; 8]; S648_N81],
        acc_hi: &mut [[u64; 8]; S648_N81],
        a: &[[u64; 8]; S648_N81],
        b: &[[u64; 8]; S648_N81],
    ) {
        const MASK52: u64 = (1u64 << 52) - 1;
        for i in 0..S648_N81 {
            for l in 0..8 {
                let prod = (a[i][l] as u128) * (b[i][l] as u128);
                acc_lo[i][l] += (prod as u64) & MASK52;
                acc_hi[i][l] += (prod >> 52) as u64;
            }
        }
    }

    /// Reduce a deferred 50-bit IFMA accumulator pair `(acc_lo, acc_hi)` to canonical `[0, p)`.
    #[inline]
    pub fn reduce_acc_to_ntt(
        &self,
        acc_lo: &[[u64; 8]; S648_N81],
        acc_hi: &[[u64; 8]; S648_N81],
    ) -> [[u64; 8]; S648_N81] {
        let mut out = [[0u64; 8]; S648_N81];
        for i in 0..S648_N81 {
            for l in 0..8 {
                out[i][l] = reduce_ifma_acc(acc_lo[i][l], acc_hi[i][l], self.p, self.c);
            }
        }
        out
    }

    /// Exact factor-free $S_{648}$ trace-adjoint preprocessing for one `alpha: &[Q64Ext; 648]`:
    /// splits each `c0, c1` into 3 unsigned limbs (`22 + 21 + 21` bits) and computes the forward NTTs
    /// of $u(\alpha) \in S_{648}$ where:
    /// - $u_0 = \alpha_0$
    /// - $u_r = \alpha_{324 - r} - \alpha_{648 - r}$ for $r \in [1, 324)$
    /// - $u_{324} = -\alpha_{324}$
    /// - $u_r = -\alpha_{648 - r}$ for $r \in [325, 648)$
    ///
    /// Every limb satisfies $|u_r| < 2^{22}$, guaranteeing unconditional zero wraparound mod `p0`
    /// even when summed across all 6 Stage-1 channels (`1.90e14 < p0 / 2 = 5.63e14`)!
    pub fn transform_alpha_adjoint_6limbs(
        &self,
        alpha: &[Q64Ext; S648_D],
    ) -> [[[u64; 8]; S648_N81]; 6] {
        const MASK22: u64 = (1u64 << 22) - 1;
        const MASK21: u64 = (1u64 << 21) - 1;
        let mut limbs = [[0i64; S648_D]; 6];
        for (i, &a) in alpha.iter().enumerate() {
            limbs[0][i] = (a.c0 & MASK22) as i64;
            limbs[1][i] = ((a.c0 >> 22) & MASK21) as i64;
            limbs[2][i] = (a.c0 >> 43) as i64;
            limbs[3][i] = (a.c1 & MASK22) as i64;
            limbs[4][i] = ((a.c1 >> 22) & MASK21) as i64;
            limbs[5][i] = (a.c1 >> 43) as i64;
        }
        std::array::from_fn(|limb| {
            let src = &limbs[limb];
            let mut u = [0u64; S648_D];
            u[0] = i64_small_to_ifma_p(src[0], self.p);
            for r in 1..324 {
                u[r] = i64_small_to_ifma_p(src[324 - r] - src[648 - r], self.p);
            }
            u[324] = i64_small_to_ifma_p(-src[324], self.p);
            for r in 325..S648_D {
                u[r] = i64_small_to_ifma_p(-src[648 - r], self.p);
            }
            self.forward_u64(&u)
        })
    }

    /// Exact factor-free $S_{648}$ trace-adjoint evaluation for one `rho` row across `n_ch` channels:
    /// computes `out[j] = sum_{ch=0..n_ch} <alpha[ch], a_polys[ch] *_{S648} Y^j>` in `Q64Ext`!
    pub fn eval_adjoint_row_q64(
        &self,
        u_ntts: &[[[[u64; 8]; S648_N81]; 6]],
        a_polys: &[&[i16; S648_D]],
    ) -> [Q64Ext; S648_D] {
        debug_assert_eq!(u_ntts.len(), a_polys.len());
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_ifma() {
            let mut out = [Q64Ext::ZERO; S648_D];
            unsafe {
                crate::arch::avx512::x86::ifma_s648_adjoint_row_q64_avx512(
                    self, u_ntts, a_polys, &mut out,
                );
            }
            return out;
        }
        let mut acc_lo = [[[0u64; 8]; S648_N81]; 6];
        let mut acc_hi = [[[0u64; 8]; S648_N81]; 6];
        for (u_ch, a_poly) in u_ntts.iter().zip(a_polys.iter()) {
            let a_ntt = self.forward_i16(a_poly);
            for limb in 0..6 {
                Self::mac_deferred(&mut acc_lo[limb], &mut acc_hi[limb], &a_ntt, &u_ch[limb]);
            }
        }
        let z_centered: [[i64; S648_D]; 6] = std::array::from_fn(|limb| {
            let red = self.reduce_acc_to_ntt(&acc_lo[limb], &acc_hi[limb]);
            let z_u = self.inverse_u64(&red);
            std::array::from_fn(|j| ifma_p_to_centered_i64(z_u[j], self.p))
        });
        recombine_adjoint_6limbs(&z_centered)
    }
}

/// Exact readout & `22+21+21`-bit recombination of the 6 centered $z = \sum U(\alpha) \cdot a$ limbs
/// into `beta[j] = [Y^0](z * Y^j)` in `Q64Ext`!
#[inline]
pub fn recombine_adjoint_6limbs(z: &[[i64; S648_D]; 6]) -> [Q64Ext; S648_D] {
    #[inline(always)]
    fn comb3(l0: i64, l1: i64, l2: i64) -> u64 {
        let sum = (l0 as i128) + ((l1 as i128) << 22) + ((l2 as i128) << 43);
        if sum >= 0 {
            q_reduce128(sum as u128)
        } else {
            q_neg(q_reduce128(sum.unsigned_abs()))
        }
    }
    let mut out = [Q64Ext::ZERO; S648_D];
    out[0] = Q64Ext {
        c0: comb3(z[0][0], z[1][0], z[2][0]),
        c1: comb3(z[3][0], z[4][0], z[5][0]),
    };
    for j in 1..=324 {
        let idx = S648_D - j;
        out[j] = Q64Ext {
            c0: comb3(-z[0][idx], -z[1][idx], -z[2][idx]),
            c1: comb3(-z[3][idx], -z[4][idx], -z[5][idx]),
        };
    }
    for j in 325..S648_D {
        let i1 = S648_D - j;
        let i2 = 972 - j;
        out[j] = Q64Ext {
            c0: comb3(
                -z[0][i1] - z[0][i2],
                -z[1][i1] - z[1][i2],
                -z[2][i1] - z[2][i2],
            ),
            c1: comb3(
                -z[3][i1] - z[3][i2],
                -z[4][i1] - z[4][i2],
                -z[5][i1] - z[5][i2],
            ),
        };
    }
    // Sanity canonicalization is guaranteed by `comb3` (output in `[0, Q64_P)`).
    let _ = (Q64_P, q_add);
    out
}

/// 2-prime signed Garner CRT (`P0 * P1 ≈ 2^100`) reconstructing centered `i64` for pathological fallback.
#[inline]
pub fn crt_s648_ifma2_i64(r0: u64, r1: u64, inv_p0_mod_p1: u64) -> i64 {
    let r0_m1 = if r0 >= IFMA_S648_P1 {
        r0 - IFMA_S648_P1
    } else {
        r0
    };
    let diff = if r1 >= r0_m1 {
        r1 - r0_m1
    } else {
        r1 + IFMA_S648_P1 - r0_m1
    };
    let k1 = reduce_u128_crandall50(
        (diff as u128) * (inv_p0_mod_p1 as u128),
        IFMA_S648_P1,
        IFMA_S648_C1,
    );
    let x: u128 = (r0 as u128) + (k1 as u128) * (IFMA_S648_P0 as u128);
    let prod: u128 = (IFMA_S648_P0 as u128) * (IFMA_S648_P1 as u128);
    if x <= prod / 2 {
        x as i64
    } else {
        -((prod - x) as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::s648::{S648_PRIMES, mul_s648_schoolbook_i64};
    use crate::transcript::FastPrng;

    #[test]
    fn test_ifma_ntt648_exact_both_primes_and_trace_adjoint() {
        let p0 = IfmaNttPlan648::new_p0();
        let p1 = IfmaNttPlan648::new_p1();
        let mut prng = FastPrng::from_seed(&[0x3Cu8; 32], 17);

        // 1. Roundtrip & exact convolution vs schoolbook on BOTH p0 and p1!
        for plan in [&p0, &p1] {
            let mut a = [0i64; S648_D];
            let mut b = [0i64; S648_D];
            let mut a16 = [0i16; S648_D];
            for i in 0..S648_D {
                let va = ((prng.next_u64() % 19_441) as i64) - 9720;
                let vb = ((prng.next_u64() % 17_497) as i64) - 8748;
                a[i] = va;
                a16[i] = va as i16;
                b[i] = vb;
            }
            let fa = plan.forward_i16(&a16);
            let fb = plan.forward_i64(&b);
            let mut lo = [[0u64; 8]; S648_N81];
            let mut hi = [[0u64; 8]; S648_N81];
            IfmaNttPlan648::mac_deferred(&mut lo, &mut hi, &fa, &fb);
            let prod_ntt = plan.reduce_acc_to_ntt(&lo, &hi);
            let got = plan.inverse_u64(&prod_ntt);
            let exp = mul_s648_schoolbook_i64(&a, &b);
            for i in 0..S648_D {
                assert_eq!(
                    ifma_p_to_centered_i64(got[i], plan.p),
                    exp[i],
                    "ifma648 mul mismatch p={} i={i}",
                    plan.p
                );
            }
        }

        // 2. Exact S648 trace-adjoint identity vs explicit schoolbook <alpha, a * w> across 6 channels!
        let alphas: Vec<[Q64Ext; S648_D]> = (0..6)
            .map(|_| {
                std::array::from_fn(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
            })
            .collect();
        let a_polys_owned: Vec<[i16; S648_D]> = (0..6)
            .map(|ch| {
                let p_lim = S648_PRIMES[ch / 2] as i64;
                std::array::from_fn(|_| {
                    let v = ((prng.next_u64() % p_lim as u64) as i64) - p_lim / 2;
                    v as i16
                })
            })
            .collect();
        let u_ntts: Vec<_> = alphas
            .iter()
            .map(|al| p0.transform_alpha_adjoint_6limbs(al))
            .collect();
        let a_refs: Vec<&[i16; S648_D]> = a_polys_owned.iter().collect();
        let beta = p0.eval_adjoint_row_q64(&u_ntts, &a_refs);

        // Verify <beta, w> == sum_ch <alpha[ch], a[ch] *_{S648} w> for random w!
        let mut w = [0i64; S648_D];
        for i in 0..S648_D {
            w[i] = ((prng.next_u64() % 16_001) as i64) - 8000;
        }
        let mut lhs = Q64Ext::ZERO;
        for i in 0..S648_D {
            lhs = lhs.add(beta[i].scale_i64(w[i]));
        }
        let mut rhs = Q64Ext::ZERO;
        for ch in 0..6 {
            let a64: [i64; S648_D] = std::array::from_fn(|i| a_polys_owned[ch][i] as i64);
            let prod = mul_s648_schoolbook_i64(&a64, &w);
            for i in 0..S648_D {
                rhs = rhs.add(alphas[ch][i].scale_i64(prod[i]));
            }
        }
        assert_eq!(lhs, rhs, "exact S648 trace-adjoint identity mismatch");
    }
}
