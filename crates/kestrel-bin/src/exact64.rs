//! Exact 64-bit integer 648-point cyclotomic convolution over `S_{648}` via 2×31-bit Montgomery CRT
//! (AVX-512F/DQ vectorized on x86-64, portable scalar fallback otherwise).

use talon_math::config::{num_threads, par_map_range};
use talon_math::ring::s648::{Challenge162Signed, S648_D, S648_N81};

// =============================================================================
// 2. Exact 64-Bit Integer 648-Point Cyclotomic Convolution (2 x 31-bit CRT)
// =============================================================================

#[allow(dead_code)]
struct PrimeNtt648U64 {
    p: u64,
    pinv: u64,
    r_mod_p: u64,
    w6: u64,
    w6_m: u64,
    inv_2w6m1: u64,
    fwd_l1: [u64; 2],
    fwd_l1_m: [u64; 2],
    fwd_l2: [u64; 4],
    fwd_l2_m: [u64; 4],
    inv_l1: [u64; 2],
    inv_l2: [u64; 4],
    w3: u64,
    w3_m: u64,
    inv324: u64,
    r3_fwd_a1: [Vec<[u64; 8]>; 4],
    r3_fwd_a2: [Vec<[u64; 8]>; 4],
    r3_fwd_a1_m: [Vec<[u64; 8]>; 4],
    r3_fwd_a2_m: [Vec<[u64; 8]>; 4],
    r3_inv_a1: [Vec<[u64; 8]>; 4],
    r3_inv_a2: [Vec<[u64; 8]>; 4],
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 || n % 2 == 0 {
        return n == 2;
    }
    let mut d = 3u64;
    while d * d <= n {
        if n % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub(crate) fn pow_mod_u64(b: u64, mut e: u64, p: u64) -> u64 {
    let mut a = 1u128;
    let mut base = (b % p) as u128;
    let pm = p as u128;
    while e > 0 {
        if e & 1 == 1 {
            a = (a * base) % pm;
        }
        base = (base * base) % pm;
        e >>= 1;
    }
    a as u64
}

fn find_prim_1944_u64(p: u64) -> u64 {
    for x in 2..p {
        let g = pow_mod_u64(x, (p - 1) / 1944, p);
        if pow_mod_u64(g, 1944, p) == 1
            && pow_mod_u64(g, 972, p) != 1
            && pow_mod_u64(g, 648, p) != 1
        {
            return g;
        }
    }
    unreachable!()
}

impl PrimeNtt648U64 {
    fn new(p: u64) -> Self {
        let z = find_prim_1944_u64(p);
        let e0 = [324u64, 1620u64];
        let w6 = pow_mod_u64(z, 324, p);
        let two_w6_m1 = (2 * w6 + p - 1) % p;
        let inv_2w6m1 = pow_mod_u64(two_w6_m1, p - 2, p);
        let mut e1 = [0u64; 4];
        let mut fwd_l1 = [0u64; 2];
        let mut inv_l1 = [0u64; 2];
        for b in 0..2 {
            let half = e0[b] / 2;
            fwd_l1[b] = pow_mod_u64(z, half, p);
            inv_l1[b] = pow_mod_u64(fwd_l1[b], p - 2, p);
            e1[2 * b] = half;
            e1[2 * b + 1] = (half + 972) % 1944;
        }
        let mut e2 = [0u64; 8];
        let mut fwd_l2 = [0u64; 4];
        let mut inv_l2 = [0u64; 4];
        for b in 0..4 {
            let half = e1[b] / 2;
            fwd_l2[b] = pow_mod_u64(z, half, p);
            inv_l2[b] = pow_mod_u64(fwd_l2[b], p - 2, p);
            e2[2 * b] = half;
            e2[2 * b + 1] = (half + 972) % 1944;
        }
        let w3 = pow_mod_u64(z, 648, p);
        let inv324 = pow_mod_u64(324, p - 2, p);
        let mut exps: Vec<[u64; 8]> = vec![e2];
        let mut r3_fwd_a1: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_fwd_a2: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a1: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_inv_a2: [Vec<[u64; 8]>; 4] = Default::default();
        for s in 0..4 {
            let mut next = Vec::with_capacity(exps.len() * 3);
            let mut fa1 = Vec::with_capacity(exps.len());
            let mut fa2 = Vec::with_capacity(exps.len());
            let mut ia1 = Vec::with_capacity(exps.len());
            let mut ia2 = Vec::with_capacity(exps.len());
            for eb in &exps {
                let (mut a1, mut a2, mut i1, mut i2) = ([0u64; 8], [0u64; 8], [0u64; 8], [0u64; 8]);
                let (mut c0, mut c1, mut c2) = ([0u64; 8], [0u64; 8], [0u64; 8]);
                for l in 0..8 {
                    let et = eb[l] / 3;
                    let al = pow_mod_u64(z, et, p);
                    a1[l] = al;
                    a2[l] = ((al as u128 * al as u128) % p as u128) as u64;
                    let ial = pow_mod_u64(al, p - 2, p);
                    i1[l] = ial;
                    i2[l] = ((ial as u128 * ial as u128) % p as u128) as u64;
                    c0[l] = et;
                    c1[l] = (et + 648) % 1944;
                    c2[l] = (et + 1296) % 1944;
                }
                fa1.push(a1);
                fa2.push(a2);
                ia1.push(i1);
                ia2.push(i2);
                next.push(c0);
                next.push(c1);
                next.push(c2);
            }
            r3_fwd_a1[s] = fa1;
            r3_fwd_a2[s] = fa2;
            r3_inv_a1[s] = ia1;
            r3_inv_a2[s] = ia2;
            exps = next;
        }
        // Precompute 31-bit Montgomery constants (`R = 2^32`, `pinv = -p^{-1} mod 2^32`) for AVX-512!
        let mut inv32 = 1u32;
        for _ in 0..5 {
            inv32 = inv32.wrapping_mul(2u32.wrapping_sub((p as u32).wrapping_mul(inv32)));
        }
        let pinv = inv32.wrapping_neg() as u64;
        let r_mod_p = (1u64 << 32) % p;
        let to_m = |x: u64| -> u64 { ((x as u128 * r_mod_p as u128) % p as u128) as u64 };
        let w6_m = to_m(w6);
        let fwd_l1_m = [to_m(fwd_l1[0]), to_m(fwd_l1[1])];
        let fwd_l2_m = [to_m(fwd_l2[0]), to_m(fwd_l2[1]), to_m(fwd_l2[2]), to_m(fwd_l2[3])];
        let w3_m = to_m(w3);
        let mut r3_fwd_a1_m: [Vec<[u64; 8]>; 4] = Default::default();
        let mut r3_fwd_a2_m: [Vec<[u64; 8]>; 4] = Default::default();
        for s in 0..4 {
            r3_fwd_a1_m[s] = r3_fwd_a1[s]
                .iter()
                .map(|a| std::array::from_fn(|l| to_m(a[l])))
                .collect();
            r3_fwd_a2_m[s] = r3_fwd_a2[s]
                .iter()
                .map(|a| std::array::from_fn(|l| to_m(a[l])))
                .collect();
        }
        Self {
            p,
            pinv,
            r_mod_p,
            w6,
            w6_m,
            inv_2w6m1,
            fwd_l1,
            fwd_l1_m,
            fwd_l2,
            fwd_l2_m,
            inv_l1,
            inv_l2,
            w3,
            w3_m,
            inv324,
            r3_fwd_a1,
            r3_fwd_a2,
            r3_fwd_a1_m,
            r3_fwd_a2_m,
            r3_inv_a1,
            r3_inv_a2,
        }
    }

    #[inline(always)]
    fn m(&self, a: u64, b: u64) -> u64 {
        (a * b) % self.p
    }

    fn forward_i64(&self, coeffs: &[i64; S648_D]) -> [[u64; 8]; S648_N81] {
        let p = self.p;
        let p_i = p as i64;
        let mut buf = [[0u64; 8]; S648_N81];
        for i in 0..S648_N81 {
            let mut v = [0u64; 8];
            for k in 0..8 {
                v[k] = coeffs[i + S648_N81 * k].rem_euclid(p_i) as u64;
            }
            let mut l0 = [0u64; 8];
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                let t = self.m(self.w6, b);
                l0[j] = (a + t) % p;
                l0[j + 4] = (a + b + p - t) % p;
            }
            let mut l1 = [0u64; 8];
            for blk in 0..2 {
                let z = self.fwd_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = self.m(z, b);
                    l1[base + j] = (a + t) % p;
                    l1[base + j + 2] = (a + p - t) % p;
                }
            }
            for blk in 0..4 {
                let z = self.fwd_l2[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = self.m(z, b);
                buf[i][base] = (a + t) % p;
                buf[i][base + 1] = (a + p - t) % p;
            }
        }
        let mut step = 27usize;
        for s in 0..4 {
            let n_blks = self.r3_fwd_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let a1 = self.r3_fwd_a1[s][blk];
                let a2 = self.r3_fwd_a2[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    for l in 0..8 {
                        let x0 = buf[i0][l];
                        let t1 = self.m(buf[i1][l], a1[l]);
                        let t2 = self.m(buf[i2][l], a2[l]);
                        let d = self.m((t1 + p - t2) % p, self.w3);
                        buf[i0][l] = (x0 + t1 + t2) % p;
                        buf[i1][l] = (x0 + p - t2 + d) % p;
                        buf[i2][l] = (x0 + p - t1 + p - d) % p;
                    }
                }
            }
            step /= 3;
        }
        buf
    }

    fn forward_i16(&self, coeffs: &[i16; S648_D]) -> [[u64; 8]; S648_N81] {
        let mut c64 = [0i64; S648_D];
        for i in 0..S648_D {
            c64[i] = coeffs[i] as i64;
        }
        self.forward_i64(&c64)
    }

    fn inverse_u64(&self, ntt: &[[u64; 8]; S648_N81]) -> [u64; S648_D] {
        let p = self.p;
        let mut buf = *ntt;
        let mut step = 1usize;
        for s in (0..4).rev() {
            let n_blks = self.r3_inv_a1[s].len();
            let stride = step * 3;
            for blk in 0..n_blks {
                let ia1 = self.r3_inv_a1[s][blk];
                let ia2 = self.r3_inv_a2[s][blk];
                let base = blk * stride;
                for j in 0..step {
                    let i0 = base + j;
                    let i1 = i0 + step;
                    let i2 = i1 + step;
                    for l in 0..8 {
                        let y0 = buf[i0][l];
                        let y1 = buf[i1][l];
                        let y2 = buf[i2][l];
                        let d = self.m((y1 + p - y2) % p, self.w3);
                        buf[i0][l] = (y0 + y1 + y2) % p;
                        let u1 = (y0 + p - y1 + p - d) % p;
                        let u2 = (y0 + p - y2 + d) % p;
                        buf[i1][l] = self.m(u1, ia1[l]);
                        buf[i2][l] = self.m(u2, ia2[l]);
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
                let base = blk * 2;
                let u = arr[base];
                let v = arr[base + 1];
                l1[base] = (u + v) % p;
                l1[base + 1] = self.m((u + p - v) % p, iz);
            }
            let mut l0 = [0u64; 8];
            for blk in 0..2 {
                let iz = self.inv_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let u = l1[base + j];
                    let v = l1[base + j + 2];
                    l0[base + j] = (u + v) % p;
                    l0[base + j + 2] = self.m((u + p - v) % p, iz);
                }
            }
            for j in 0..4 {
                let gp = l0[j];
                let gm = l0[j + 4];
                let f1 = self.m((gp + p - gm) % p, self.inv_2w6m1);
                let f0 = (gp + p - self.m(self.w6, f1)) % p;
                out[i + S648_N81 * j] = self.m(f0, self.inv324);
                out[i + S648_N81 * (j + 4)] = self.m(f1, self.inv324);
            }
        }
        out
    }
}

pub struct ExactS648Mul64 {
    n0: PrimeNtt648U64,
    n1: PrimeNtt648U64,
    inv_p0_mod_p1: u64,
}

impl ExactS648Mul64 {
    pub fn new() -> Self {
        let mut found = Vec::new();
        let mut k = (1u64 << 31) / 1944;
        while found.len() < 2 {
            let cand = k * 1944 + 1;
            if cand < (1u64 << 31) && is_prime_u64(cand) {
                found.push(cand);
            }
            k -= 1;
        }
        let p0 = found[0];
        let p1 = found[1];
        let inv_p0_mod_p1 = pow_mod_u64(p0 % p1, p1 - 2, p1);
        Self {
            n0: PrimeNtt648U64::new(p0),
            n1: PrimeNtt648U64::new(p1),
            inv_p0_mod_p1,
        }
    }

    #[inline]
    fn crt_centered(&self, r0: u64, r1: u64) -> i64 {
        let p0 = self.n0.p as i128;
        let p1 = self.n1.p as i128;
        let diff = (r1 + self.n1.p - (r0 % self.n1.p)) % self.n1.p;
        let t = ((diff as u128 * self.inv_p0_mod_p1 as u128) % self.n1.p as u128) as i128;
        let val = (r0 as i128) + p0 * t;
        let prod = p0 * p1;
        if val > prod / 2 {
            (val - prod) as i64
        } else {
            val as i64
        }
    }

    pub fn dot_ajtai_rows(
        &self,
        a_coeffs: &[[i16; S648_D]],
        w1: &[[i64; S648_D]],
        r_s: usize,
    ) -> [[i64; S648_D]; 2] {
        let n_chunks = num_threads().min(r_s).max(1);
        let chunk_sz = (r_s + n_chunks - 1) / n_chunks;
        let use_avx = talon_math::arch::avx512::has_avx512_q64();
        let partials: Vec<([[[u64; 8]; S648_N81]; 2], [[[u64; 8]; S648_N81]; 2])> =
            par_map_range(n_chunks, |ci| {
                let start = ci * chunk_sz;
                let end = (start + chunk_sz).min(r_s);
                #[cfg(target_arch = "x86_64")]
                if use_avx {
                    return unsafe {
                        use std::arch::x86_64::*;
                        let mut acc0 = [[_mm512_setzero_si512(); S648_N81]; 2];
                        let mut acc1 = [[_mm512_setzero_si512(); S648_N81]; 2];
                        for rho in start..end {
                            let w0 = talon_math::arch::avx512::x86::ntt648_fwd_i64_avx512(
                                &w1[rho], self.n0.p, self.n0.pinv, self.n0.w6_m, self.n0.fwd_l1_m,
                                self.n0.fwd_l2_m, self.n0.w3_m, &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                            );
                            let w1n = talon_math::arch::avx512::x86::ntt648_fwd_i64_avx512(
                                &w1[rho], self.n1.p, self.n1.pinv, self.n1.w6_m, self.n1.fwd_l1_m,
                                self.n1.fwd_l2_m, self.n1.w3_m, &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                            );
                            for k in 0..2 {
                                let a0 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                    &a_coeffs[rho * 2 + k], self.n0.p, self.n0.pinv, self.n0.w6_m,
                                    self.n0.fwd_l1_m, self.n0.fwd_l2_m, self.n0.w3_m,
                                    &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                                );
                                let a1 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                    &a_coeffs[rho * 2 + k], self.n1.p, self.n1.pinv, self.n1.w6_m,
                                    self.n1.fwd_l1_m, self.n1.fwd_l2_m, self.n1.w3_m,
                                    &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                                );
                                talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc0[k], &a0, &w0, self.n0.p, self.n0.pinv);
                                talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc1[k], &a1, &w1n, self.n1.p, self.n1.pinv);
                            }
                        }
                        let mut out0 = [[[0u64; 8]; S648_N81]; 2];
                        let mut out1 = [[[0u64; 8]; S648_N81]; 2];
                        for k in 0..2 {
                            for i in 0..S648_N81 {
                                _mm512_storeu_si512(out0[k][i].as_mut_ptr() as *mut __m512i, acc0[k][i]);
                                _mm512_storeu_si512(out1[k][i].as_mut_ptr() as *mut __m512i, acc1[k][i]);
                            }
                        }
                        (out0, out1)
                    };
                }
                let mut acc0 = [[[0u64; 8]; S648_N81]; 2];
                let mut acc1 = [[[0u64; 8]; S648_N81]; 2];
                let p0 = self.n0.p;
                let p1 = self.n1.p;
                for rho in start..end {
                    let w0 = self.n0.forward_i64(&w1[rho]);
                    let w1n = self.n1.forward_i64(&w1[rho]);
                    for k in 0..2 {
                        let a0 = self.n0.forward_i16(&a_coeffs[rho * 2 + k]);
                        let a1 = self.n1.forward_i16(&a_coeffs[rho * 2 + k]);
                        for i in 0..S648_N81 {
                            for l in 0..8 {
                                acc0[k][i][l] = (acc0[k][i][l] + (a0[i][l] * w0[i][l]) % p0) % p0;
                                acc1[k][i][l] = (acc1[k][i][l] + (a1[i][l] * w1n[i][l]) % p1) % p1;
                            }
                        }
                    }
                }
                (acc0, acc1)
            });

        let mut tot0 = [[[0u64; 8]; S648_N81]; 2];
        let mut tot1 = [[[0u64; 8]; S648_N81]; 2];
        for (p0a, p1a) in partials {
            for k in 0..2 {
                for i in 0..S648_N81 {
                    for l in 0..8 {
                        tot0[k][i][l] = (tot0[k][i][l] + p0a[k][i][l]) % self.n0.p;
                        tot1[k][i][l] = (tot1[k][i][l] + p1a[k][i][l]) % self.n1.p;
                    }
                }
            }
        }
        if use_avx {
            // Cancel the single Montgomery R^{-1} factor from `ntt648_mont_mac_avx512`!
            for k in 0..2 {
                for i in 0..S648_N81 {
                    for l in 0..8 {
                        tot0[k][i][l] = (tot0[k][i][l] * self.n0.r_mod_p) % self.n0.p;
                        tot1[k][i][l] = (tot1[k][i][l] * self.n1.r_mod_p) % self.n1.p;
                    }
                }
            }
        }
        let mut out = [[0i64; S648_D]; 2];
        for k in 0..2 {
            let c0 = self.n0.inverse_u64(&tot0[k]);
            let c1 = self.n1.inverse_u64(&tot1[k]);
            for idx in 0..S648_D {
                out[k][idx] = self.crt_centered(c0[idx], c1[idx]);
            }
        }
        out
    }


    /// Rank-1 (`kappa_S = 1`) exact `A_1 * w_1` dot product over `S_{648}` (AVX-512 31-bit Montgomery!).
    pub fn dot_ajtai_rows_rank1(
        &self,
        a_coeffs: &[[i16; S648_D]],
        w1: &[[i64; S648_D]],
        r_s: usize,
    ) -> [i64; S648_D] {
        let n_chunks = num_threads().min(r_s).max(1);
        let chunk_sz = (r_s + n_chunks - 1) / n_chunks;
        let use_avx = talon_math::arch::avx512::has_avx512_q64();
        let partials: Vec<([[u64; 8]; S648_N81], [[u64; 8]; S648_N81])> =
            par_map_range(n_chunks, |ci| {
                let start = ci * chunk_sz;
                let end = (start + chunk_sz).min(r_s);
                #[cfg(target_arch = "x86_64")]
                if use_avx {
                    return unsafe {
                        use std::arch::x86_64::*;
                        let mut acc0 = [_mm512_setzero_si512(); S648_N81];
                        let mut acc1 = [_mm512_setzero_si512(); S648_N81];
                        for rho in start..end {
                            let w0 = talon_math::arch::avx512::x86::ntt648_fwd_i64_avx512(
                                &w1[rho], self.n0.p, self.n0.pinv, self.n0.w6_m, self.n0.fwd_l1_m,
                                self.n0.fwd_l2_m, self.n0.w3_m, &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                            );
                            let w1n = talon_math::arch::avx512::x86::ntt648_fwd_i64_avx512(
                                &w1[rho], self.n1.p, self.n1.pinv, self.n1.w6_m, self.n1.fwd_l1_m,
                                self.n1.fwd_l2_m, self.n1.w3_m, &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                            );
                            let a0 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                &a_coeffs[rho], self.n0.p, self.n0.pinv, self.n0.w6_m,
                                self.n0.fwd_l1_m, self.n0.fwd_l2_m, self.n0.w3_m,
                                &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                            );
                            let a1 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                &a_coeffs[rho], self.n1.p, self.n1.pinv, self.n1.w6_m,
                                self.n1.fwd_l1_m, self.n1.fwd_l2_m, self.n1.w3_m,
                                &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                            );
                            talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc0, &a0, &w0, self.n0.p, self.n0.pinv);
                            talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc1, &a1, &w1n, self.n1.p, self.n1.pinv);
                        }
                        let mut out0 = [[0u64; 8]; S648_N81];
                        let mut out1 = [[0u64; 8]; S648_N81];
                        for i in 0..S648_N81 {
                            _mm512_storeu_si512(out0[i].as_mut_ptr() as *mut __m512i, acc0[i]);
                            _mm512_storeu_si512(out1[i].as_mut_ptr() as *mut __m512i, acc1[i]);
                        }
                        (out0, out1)
                    };
                }
                let mut acc0 = [[0u64; 8]; S648_N81];
                let mut acc1 = [[0u64; 8]; S648_N81];
                let p0 = self.n0.p;
                let p1 = self.n1.p;
                for rho in start..end {
                    let w0 = self.n0.forward_i64(&w1[rho]);
                    let w1n = self.n1.forward_i64(&w1[rho]);
                    let a0 = self.n0.forward_i16(&a_coeffs[rho]);
                    let a1 = self.n1.forward_i16(&a_coeffs[rho]);
                    for i in 0..S648_N81 {
                        for l in 0..8 {
                            acc0[i][l] = (acc0[i][l] + (a0[i][l] * w0[i][l]) % p0) % p0;
                            acc1[i][l] = (acc1[i][l] + (a1[i][l] * w1n[i][l]) % p1) % p1;
                        }
                    }
                }
                (acc0, acc1)
            });
        let mut tot0 = [[0u64; 8]; S648_N81];
        let mut tot1 = [[0u64; 8]; S648_N81];
        for (p0a, p1a) in partials {
            for i in 0..S648_N81 {
                for l in 0..8 {
                    tot0[i][l] = (tot0[i][l] + p0a[i][l]) % self.n0.p;
                    tot1[i][l] = (tot1[i][l] + p1a[i][l]) % self.n1.p;
                }
            }
        }
        if use_avx {
            for i in 0..S648_N81 {
                for l in 0..8 {
                    tot0[i][l] = (tot0[i][l] * self.n0.r_mod_p) % self.n0.p;
                    tot1[i][l] = (tot1[i][l] * self.n1.r_mod_p) % self.n1.p;
                }
            }
        }
        let c0 = self.n0.inverse_u64(&tot0);
        let c1 = self.n1.inverse_u64(&tot1);
        let mut out = [0i64; S648_D];
        for idx in 0..S648_D {
            out[idx] = self.crt_centered(c0[idx], c1[idx]);
        }
        out
    }

    /// Const-generic `NC`-channel exact `T_1 * c_1` dot product over `S_{648}` (AVX-512 31-bit Montgomery!).
    pub fn dot_t_challenges_n<const NC: usize>(
        &self,
        t_cols: &[[[i16; S648_D]; NC]],
        cs: &[Challenge162Signed],
    ) -> [[i64; S648_D]; NC] {
        let m_s = t_cols.len();
        let n_chunks = num_threads().min(m_s).max(1);
        let chunk_sz = (m_s + n_chunks - 1) / n_chunks;
        let use_avx = talon_math::arch::avx512::has_avx512_q64();
        let partials: Vec<([[[u64; 8]; S648_N81]; NC], [[[u64; 8]; S648_N81]; NC])> =
            par_map_range(n_chunks, |ci| {
                let start = ci * chunk_sz;
                let end = (start + chunk_sz).min(m_s);
                #[cfg(target_arch = "x86_64")]
                if use_avx {
                    return unsafe {
                        use std::arch::x86_64::*;
                        let mut acc0 = [[_mm512_setzero_si512(); S648_N81]; NC];
                        let mut acc1 = [[_mm512_setzero_si512(); S648_N81]; NC];
                        for j in start..end {
                            let c_poly = cs[j].to_s648_i16();
                            let c0 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                &c_poly, self.n0.p, self.n0.pinv, self.n0.w6_m, self.n0.fwd_l1_m,
                                self.n0.fwd_l2_m, self.n0.w3_m, &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                            );
                            let c1 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                &c_poly, self.n1.p, self.n1.pinv, self.n1.w6_m, self.n1.fwd_l1_m,
                                self.n1.fwd_l2_m, self.n1.w3_m, &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                            );
                            for ch in 0..NC {
                                let t0 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                    &t_cols[j][ch], self.n0.p, self.n0.pinv, self.n0.w6_m,
                                    self.n0.fwd_l1_m, self.n0.fwd_l2_m, self.n0.w3_m,
                                    &self.n0.r3_fwd_a1_m, &self.n0.r3_fwd_a2_m,
                                );
                                let t1 = talon_math::arch::avx512::x86::ntt648_fwd_i16_avx512(
                                    &t_cols[j][ch], self.n1.p, self.n1.pinv, self.n1.w6_m,
                                    self.n1.fwd_l1_m, self.n1.fwd_l2_m, self.n1.w3_m,
                                    &self.n1.r3_fwd_a1_m, &self.n1.r3_fwd_a2_m,
                                );
                                talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc0[ch], &t0, &c0, self.n0.p, self.n0.pinv);
                                talon_math::arch::avx512::x86::ntt648_mont_mac_avx512(&mut acc1[ch], &t1, &c1, self.n1.p, self.n1.pinv);
                            }
                        }
                        let mut out0 = [[[0u64; 8]; S648_N81]; NC];
                        let mut out1 = [[[0u64; 8]; S648_N81]; NC];
                        for ch in 0..NC {
                            for i in 0..S648_N81 {
                                _mm512_storeu_si512(out0[ch][i].as_mut_ptr() as *mut __m512i, acc0[ch][i]);
                                _mm512_storeu_si512(out1[ch][i].as_mut_ptr() as *mut __m512i, acc1[ch][i]);
                            }
                        }
                        (out0, out1)
                    };
                }
                let mut acc0 = [[[0u64; 8]; S648_N81]; NC];
                let mut acc1 = [[[0u64; 8]; S648_N81]; NC];
                let p0 = self.n0.p;
                let p1 = self.n1.p;
                for j in start..end {
                    let c_poly = cs[j].to_s648_i16();
                    let c0 = self.n0.forward_i16(&c_poly);
                    let c1 = self.n1.forward_i16(&c_poly);
                    for ch in 0..NC {
                        let t0 = self.n0.forward_i16(&t_cols[j][ch]);
                        let t1 = self.n1.forward_i16(&t_cols[j][ch]);
                        for i in 0..S648_N81 {
                            for l in 0..8 {
                                acc0[ch][i][l] = (acc0[ch][i][l] + (t0[i][l] * c0[i][l]) % p0) % p0;
                                acc1[ch][i][l] = (acc1[ch][i][l] + (t1[i][l] * c1[i][l]) % p1) % p1;
                            }
                        }
                    }
                }
                (acc0, acc1)
            });
        let mut tot0 = [[[0u64; 8]; S648_N81]; NC];
        let mut tot1 = [[[0u64; 8]; S648_N81]; NC];
        for (p0a, p1a) in partials {
            for ch in 0..NC {
                for i in 0..S648_N81 {
                    for l in 0..8 {
                        tot0[ch][i][l] = (tot0[ch][i][l] + p0a[ch][i][l]) % self.n0.p;
                        tot1[ch][i][l] = (tot1[ch][i][l] + p1a[ch][i][l]) % self.n1.p;
                    }
                }
            }
        }
        if use_avx {
            for ch in 0..NC {
                for i in 0..S648_N81 {
                    for l in 0..8 {
                        tot0[ch][i][l] = (tot0[ch][i][l] * self.n0.r_mod_p) % self.n0.p;
                        tot1[ch][i][l] = (tot1[ch][i][l] * self.n1.r_mod_p) % self.n1.p;
                    }
                }
            }
        }
        let mut out = [[0i64; S648_D]; NC];
        for ch in 0..NC {
            let c0 = self.n0.inverse_u64(&tot0[ch]);
            let c1 = self.n1.inverse_u64(&tot1[ch]);
            for idx in 0..S648_D {
                out[ch][idx] = self.crt_centered(c0[idx], c1[idx]);
            }
        }
        out
    }

    /// Unified `(KAPPA_S, NP)` exact `T_1 * c_1` dot product over `S_{648}` (AVX-512 31-bit Montgomery!).
    pub fn dot_t_challenges_kp<const KAPPA_S: usize, const NP: usize>(
        &self,
        t_cols: &[[[[i16; S648_D]; KAPPA_S]; NP]],
        cs: &[Challenge162Signed],
    ) -> [[[i64; S648_D]; KAPPA_S]; NP] {
        let mut out = [[[0i64; S648_D]; KAPPA_S]; NP];
        if KAPPA_S == 1 {
            let flat: Vec<[[i16; S648_D]; NP]> = t_cols
                .iter()
                .map(|c| std::array::from_fn(|ps| c[ps][0]))
                .collect();
            let res = self.dot_t_challenges_n::<NP>(&flat, cs);
            for ps in 0..NP {
                out[ps][0] = res[ps];
            }
        } else {
            // KAPPA_S == 2, NP in {2, 3}: evaluate each prime's 2 channels via dot_t_challenges_n::<2>
            for ps in 0..NP {
                let flat: Vec<[[i16; S648_D]; 2]> = t_cols
                    .iter()
                    .map(|c| [c[ps][0], c[ps][1]])
                    .collect();
                let res = self.dot_t_challenges_n::<2>(&flat, cs);
                out[ps][0] = res[0];
                out[ps][1] = res[1];
            }
        }
        out
    }
}

impl Default for ExactS648Mul64 {
    fn default() -> Self {
        Self::new()
    }
}
