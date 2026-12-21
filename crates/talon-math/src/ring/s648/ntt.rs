//! 14/15-bit `S648PrimeNtt` radix-3 / binary-LUT NTT (portable + NEON) and `S648RnsNtt`.

use super::simd::*;
use super::{S648_D, S648_N81, S648_NUM_PRIMES, S648_PINV, S648_PRIMES, S648_VBAR, S648_Z1944};

// =============================================================================
// 3. Exact 648-Point Cyclotomic NTT Engine for one prime `p_l`
// =============================================================================

/// Exact 648-point cyclotomic NTT for $S = \Z_{p}\[Y\]/(Y^{648} - Y^{324} + 1)$.
///
/// Coefficient layout in the NTT domain: `[I16x8; 81]` where slot `(idx, lane)`
/// (`idx in 0..81`, `lane in 0..8`) is the evaluation of $f(Y)$ at one of the
/// 648 primitive 1944th roots of unity.
pub struct S648PrimeNtt {
    pub p: i16,
    pub p_vec: I16x8,
    pub vbar_vec: I16x8,
    pub pinv_vec: I16x8,
    pub pinv_scalar: i16,

    /// L1-resident 4 KiB LUT for Levels 0–2 on binary inputs (`byte -> 8 block residues`)!
    /// Bit `k` (`0..8`) of `byte` is `w[i + 81 * k]`.
    pub lut8: [I16x8; 256],
    /// Pre-multiplied Stage-0 LUTs (`lut8 * r3_fwd_a1[0][0]` and `lut8 * r3_fwd_a2[0][0]`, centered in `[-p/2, p/2]`)!
    /// Eliminates 54 `fqmul`s (216 vector ops) and 162 stack load/stores per 4-way binary NTT!
    pub lut8_1: [I16x8; 256],
    pub lut8_2: [I16x8; 256],

    /// Primitive cube root $\omega_3 = \zeta_{1944}^{648} \pmod p$.
    pub w3: MontPair16x8,
    /// Inverse scaling `(1/81) * (1/8) * 2^{16}?` -> exact inverse scaling for 4 radix-3 + 3 radix-2/6 levels.
    pub inv_scale: MontPair16x8,
    /// Forward Levels 0–2 constants (for general non-binary `forward_i16`):
    pub fwd_w6: i64,
    pub fwd_l1: [i64; 2],
    pub fwd_l2: [i64; 4],
    /// Inverse Levels 2, 1, 0 constants:
    pub inv_l2: [i64; 4],
    pub inv_l1: [i64; 2],
    pub inv_w6: i64,
    pub inv_2w6m1: i64,

    /// Radix-3 forward twiddles for the 4 stages (`m = 27, 9, 3, 1`):
    /// Stage `s` has `3^s` sub-blocks, each with `(alpha, alpha^2)` across the 8 lanes.
    pub r3_fwd_a1: [Vec<MontPair16x8>; 4],
    pub r3_fwd_a2: [Vec<MontPair16x8>; 4],
    /// Fixed-size inline stage twiddles for zero-indirection unrolled Stages 1, 2, 3!
    pub r3_fwd_s1_a1: [MontPair16x8; 3],
    pub r3_fwd_s1_a2: [MontPair16x8; 3],
    pub r3_fwd_s2_a1: [MontPair16x8; 9],
    pub r3_fwd_s2_a2: [MontPair16x8; 9],
    pub r3_fwd_s3_a1: [MontPair16x8; 27],
    pub r3_fwd_s3_a2: [MontPair16x8; 27],
    /// Radix-3 inverse twiddles for the 4 stages (`m = 1, 3, 9, 27`):
    pub r3_inv_a1: [Vec<MontPair16x8>; 4],
    pub r3_inv_a2: [Vec<MontPair16x8>; 4],
}

impl S648PrimeNtt {
    pub fn new(prime_idx: usize) -> Self {
        let p = S648_PRIMES[prime_idx];
        let p64 = p as i64;
        let z1944 = S648_Z1944[prime_idx];
        let vbar = S648_VBAR[prime_idx];
        let pinv_scalar = S648_PINV[prime_idx];

        let p_vec = I16x8::splat(p);
        let vbar_vec = I16x8::splat(vbar);
        let pinv_vec = I16x8::splat(pinv_scalar);

        // Levels 0-2 splitting tree of Y^648 - Y^324 + 1:
        // Level 0: Y^648 - Y^324 + 1 = (Y^324 - z^324) * (Y^324 - z^{-324})
        //   Note z^324 = w6 satisfies w6^2 - w6 + 1 = 0, and z^{-324} = 1 - w6 = z^{1620}.
        //   Exponents e0 in {324, 1620} (mod 1944).
        let e0 = [324u64, 1620u64];
        let fwd_w6 = pow_mod_i64(z1944, 324, p64);
        let inv_w6 = inv_mod_i64(fwd_w6, p64);
        let inv_2w6m1 = inv_mod_i64((2 * fwd_w6 - 1).rem_euclid(p64), p64);

        // Level 1: Y^324 - z^e = (Y^162 - z^{e/2}) * (Y^162 + z^{e/2})
        //   Since -1 = z^{972}, exponents e1 = [162, 162+972, 810, 810+972] = [162, 1134, 810, 1782].
        let mut e1 = [0u64; 4];
        let mut fwd_l1 = [0i64; 2];
        let mut inv_l1 = [0i64; 2];
        for b in 0..2 {
            let half = e0[b] / 2;
            fwd_l1[b] = pow_mod_i64(z1944, half, p64);
            inv_l1[b] = inv_mod_i64(fwd_l1[b], p64);
            e1[2 * b] = half;
            e1[2 * b + 1] = (half + 972) % 1944;
        }

        // Level 2: Y^162 - z^e = (Y^81 - z^{e/2}) * (Y^81 + z^{e/2})
        //   Exponents e2 (length 8): each lane `l` ends with modulus `Y^81 - z^{e2[l]}`!
        let mut e2 = [0u64; 8];
        let mut fwd_l2 = [0i64; 4];
        let mut inv_l2 = [0i64; 4];
        for b in 0..4 {
            let half = e1[b] / 2;
            fwd_l2[b] = pow_mod_i64(z1944, half, p64);
            inv_l2[b] = inv_mod_i64(fwd_l2[b], p64);
            e2[2 * b] = half;
            e2[2 * b + 1] = (half + 972) % 1944;
        }

        // Build L1-resident 256-entry LUT for Levels 0-2 on 8 bits (w[i + 81*k], k=0..7):
        let mut lut8 = [I16x8::default(); 256];
        for byte in 0..256usize {
            let mut v = [0i64; 8];
            for k in 0..8 {
                v[k] = ((byte >> k) & 1) as i64;
            }
            // Level 0:
            let mut l0 = [0i64; 8];
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                let t = (fwd_w6 * b) % p64;
                l0[j] = (a + t) % p64;
                l0[j + 4] = (a + b - t).rem_euclid(p64);
            }
            // Level 1:
            let mut l1 = [0i64; 8];
            for blk in 0..2 {
                let zeta = fwd_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = (zeta * b) % p64;
                    l1[base + j] = (a + t) % p64;
                    l1[base + j + 2] = (a - t).rem_euclid(p64);
                }
            }
            // Level 2:
            let mut l2 = [0i16; 8];
            for blk in 0..4 {
                let zeta = fwd_l2[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = (zeta * b) % p64;
                l2[base] = center_i16(a + t, p64);
                l2[base + 1] = center_i16(a - t, p64);
            }
            lut8[byte] = I16x8::from_array(l2);
        }

        // Radix-3 splitting tree for each of the 8 lanes (Y^81 - z^{e2[lane]}):
        // Note: every e2[lane] is divisible by 81 (check: 324/4=81, (324/2+972)/2=567=7*81, etc.)!
        // At stage s (0..4), each sub-block has exponent E divisible by 3^{4-s},
        // and splits Y^{3m} - z^E into:
        //   Y^m - z^{E/3},  Y^m - w3 * z^{E/3},  Y^m - w3^2 * z^{E/3}
        // where w3 = z^{648} (so adding 648 and 1296 to E/3!).
        let w3_val = pow_mod_i64(z1944, 648, p64);
        let w3 = MontPair16x8::splat(w3_val, p, pinv_scalar);

        let mut exps: Vec<[u64; 8]> = vec![e2];
        let mut r3_fwd_a1: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_fwd_a2: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_inv_a1: [Vec<MontPair16x8>; 4] = Default::default();
        let mut r3_inv_a2: [Vec<MontPair16x8>; 4] = Default::default();

        for s in 0..4 {
            let mut next_exps = Vec::with_capacity(exps.len() * 3);
            let mut fa1 = Vec::with_capacity(exps.len());
            let mut fa2 = Vec::with_capacity(exps.len());
            let mut ia1 = Vec::with_capacity(exps.len());
            let mut ia2 = Vec::with_capacity(exps.len());

            for e_blk in &exps {
                let mut a1_vals = [0i64; 8];
                let mut a2_vals = [0i64; 8];
                let mut ia1_vals = [0i64; 8];
                let mut ia2_vals = [0i64; 8];
                let mut c0 = [0u64; 8];
                let mut c1 = [0u64; 8];
                let mut c2 = [0u64; 8];

                for lane in 0..8 {
                    debug_assert_eq!(e_blk[lane] % 3, 0);
                    let e_third = e_blk[lane] / 3;
                    let alpha = pow_mod_i64(z1944, e_third, p64);
                    let alpha2 = (alpha * alpha) % p64;
                    let inv_a = inv_mod_i64(alpha, p64);
                    let inv_a2 = (inv_a * inv_a) % p64;
                    a1_vals[lane] = alpha;
                    a2_vals[lane] = alpha2;
                    ia1_vals[lane] = inv_a;
                    ia2_vals[lane] = inv_a2;
                    c0[lane] = e_third;
                    c1[lane] = (e_third + 648) % 1944;
                    c2[lane] = (e_third + 1296) % 1944;
                }
                fa1.push(MontPair16x8::from_vals(a1_vals, p, pinv_scalar));
                fa2.push(MontPair16x8::from_vals(a2_vals, p, pinv_scalar));
                ia1.push(MontPair16x8::from_vals(ia1_vals, p, pinv_scalar));
                ia2.push(MontPair16x8::from_vals(ia2_vals, p, pinv_scalar));
                next_exps.push(c0);
                next_exps.push(c1);
                next_exps.push(c2);
            }
            r3_fwd_a1[s] = fa1;
            r3_fwd_a2[s] = fa2;
            r3_inv_a1[s] = ia1;
            r3_inv_a2[s] = ia2;
            exps = next_exps;
        }

        // Build Stage-0 pre-multiplied LUTs (`lut8 * a1[0][0]` and `lut8 * a2[0][0]`, centered in `[-p/2, p/2]`)!
        let mut s0_a1 = [0i64; 8];
        let mut s0_a2 = [0i64; 8];
        for lane in 0..8 {
            let alpha = pow_mod_i64(z1944, e2[lane] / 3, p64);
            s0_a1[lane] = alpha;
            s0_a2[lane] = (alpha * alpha) % p64;
        }
        let mut lut8_1 = [I16x8::default(); 256];
        let mut lut8_2 = [I16x8::default(); 256];
        for byte in 0..256usize {
            let base = lut8[byte].to_array();
            let mut m1 = [0i16; 8];
            let mut m2 = [0i16; 8];
            for lane in 0..8 {
                m1[lane] = center_i16((base[lane] as i64) * s0_a1[lane], p64);
                m2[lane] = center_i16((base[lane] as i64) * s0_a2[lane], p64);
            }
            lut8_1[byte] = I16x8::from_array(m1);
            lut8_2[byte] = I16x8::from_array(m2);
        }

        let r3_fwd_s1_a1: [MontPair16x8; 3] = std::array::from_fn(|i| r3_fwd_a1[1][i]);
        let r3_fwd_s1_a2: [MontPair16x8; 3] = std::array::from_fn(|i| r3_fwd_a2[1][i]);
        let r3_fwd_s2_a1: [MontPair16x8; 9] = std::array::from_fn(|i| r3_fwd_a1[2][i]);
        let r3_fwd_s2_a2: [MontPair16x8; 9] = std::array::from_fn(|i| r3_fwd_a2[2][i]);
        let r3_fwd_s3_a1: [MontPair16x8; 27] = std::array::from_fn(|i| r3_fwd_a1[3][i]);
        let r3_fwd_s3_a2: [MontPair16x8; 27] = std::array::from_fn(|i| r3_fwd_a2[3][i]);

        // Inverse scaling: 4 radix-3 levels multiply by 3^4 = 81; Levels 2 & 1 multiply by 4;
        // total scalar factor = 324 (Level 0 uses exact inv_2w6m1!).
        let inv324 = inv_mod_i64(324, p64);
        let inv_scale = MontPair16x8::splat(inv324, p, pinv_scalar);

        Self {
            p,
            p_vec,
            vbar_vec,
            pinv_vec,
            pinv_scalar,
            lut8,
            lut8_1,
            lut8_2,
            w3,
            inv_scale,
            fwd_w6,
            fwd_l1,
            fwd_l2,
            inv_l2,
            inv_l1,
            inv_w6,
            inv_2w6m1,
            r3_fwd_a1,
            r3_fwd_a2,
            r3_fwd_s1_a1,
            r3_fwd_s1_a2,
            r3_fwd_s2_a1,
            r3_fwd_s2_a2,
            r3_fwd_s3_a1,
            r3_fwd_s3_a2,
            r3_inv_a1,
            r3_inv_a2,
        }
    }

    /// Run the 4 in-register radix-3 forward stages (`81 -> 27 -> 9 -> 3 -> 1`) on `buf`.
    /// Uses tight exact `i16` bounds: `p_0=9721` and `p_1=17497` need ZERO intermediate Barretts
    /// (only 3 at output), while `p_2=19441` needs only 1 intermediate Barrett on `t1 - t2`.
    #[inline(always)]
    fn radix3_forward_inplace(&self, buf: &mut [I16x8; S648_N81]) {
        let p_vec = self.p_vec;
        let vbar = self.vbar_vec;
        let w3_m = self.w3.mont;
        let w3_p = self.w3.pinv;
        let need_mid_barrett = self.p > 18000;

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
                    let x0 = buf[i0];
                    let t1 = buf[i1].fqmul(a1.mont, a1.pinv, p_vec);
                    let t2 = buf[i2].fqmul(a2.mont, a2.pinv, p_vec);
                    let y0 = x0.add(t1).add(t2).barrett(p_vec, vbar);
                    let diff = if need_mid_barrett {
                        t1.sub(t2).barrett(p_vec, vbar)
                    } else {
                        t1.sub(t2)
                    };
                    let d = diff.fqmul(w3_m, w3_p, p_vec);
                    let y1 = x0.sub(t2).add(d).barrett(p_vec, vbar);
                    let y2 = x0.sub(t1).sub(d).barrett(p_vec, vbar);
                    buf[i0] = y0;
                    buf[i1] = y1;
                    buf[i2] = y2;
                }
            }
            step /= 3;
        }
    }

    /// Run the 4 in-register radix-3 inverse stages (`1 -> 3 -> 9 -> 27 -> 81`) on `buf`.
    #[inline(always)]
    fn radix3_inverse_inplace(&self, buf: &mut [I16x8; S648_N81]) {
        let p_vec = self.p_vec;
        let vbar = self.vbar_vec;
        let w3_m = self.w3.mont;
        let w3_p = self.w3.pinv;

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
                    let y0 = buf[i0];
                    let y1 = buf[i1];
                    let y2 = buf[i2];
                    // 3*x0 = y0 + y1 + y2
                    let x0 = y0.add(y1).add(y2).barrett(p_vec, vbar);
                    // d = w3 * barrett(y1 - y2)
                    let diff = y1.sub(y2).barrett(p_vec, vbar);
                    let d = diff.fqmul(w3_m, w3_p, p_vec);
                    // 3*t1 = (y0 - y1) - d; 3*t2 = (y0 - y2) + d
                    let u1 = y0.sub(y1).barrett(p_vec, vbar).sub(d).barrett(p_vec, vbar);
                    let u2 = y0.sub(y2).barrett(p_vec, vbar).add(d).barrett(p_vec, vbar);
                    let x1 = u1.fqmul(ia1.mont, ia1.pinv, p_vec).barrett(p_vec, vbar);
                    let x2 = u2.fqmul(ia2.mont, ia2.pinv, p_vec).barrett(p_vec, vbar);
                    buf[i0] = x0;
                    buf[i1] = x1;
                    buf[i2] = x2;
                }
            }
            step *= 3;
        }
    }

    /// **Ultra-fast binary forward NTT:** takes 81 pre-packed bytes where bit `k` of `bytes[i]`
    /// is `w[i + 81 * k]`, runs Levels 0–2 via 81 L1-cache LUT loads, and runs Levels 3–6 in registers!
    #[inline]
    pub fn forward_bin_bytes(&self, bytes: &[u8; S648_N81]) -> [I16x8; S648_N81] {
        let mut buf = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            buf[i] = self.lut8[bytes[i] as usize];
        }
        self.radix3_forward_inplace(&mut buf);
        buf
    }

    /// General forward NTT for arbitrary centered `i16` coefficients in `[-p/2, p/2]`.
    pub fn forward_i16(&self, coeffs: &[i16; S648_D]) -> [I16x8; S648_N81] {
        let p64 = self.p as i64;
        let mut buf = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            // Gather 8 coefficients w[i + 81*k] and apply Levels 0, 1, 2
            let mut v = [0i64; 8];
            for k in 0..8 {
                v[k] = (coeffs[i + S648_N81 * k] as i64).rem_euclid(p64);
            }
            let mut l0 = [0i64; 8];
            for j in 0..4 {
                let a = v[j];
                let b = v[j + 4];
                let t = (self.fwd_w6 * b) % p64;
                l0[j] = (a + t) % p64;
                l0[j + 4] = (a + b - t).rem_euclid(p64);
            }
            let mut l1 = [0i64; 8];
            for blk in 0..2 {
                let zeta = self.fwd_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let a = l0[base + j];
                    let b = l0[base + j + 2];
                    let t = (zeta * b) % p64;
                    l1[base + j] = (a + t) % p64;
                    l1[base + j + 2] = (a - t).rem_euclid(p64);
                }
            }
            let mut l2 = [0i16; 8];
            for blk in 0..4 {
                let zeta = self.fwd_l2[blk];
                let base = blk * 2;
                let a = l1[base];
                let b = l1[base + 1];
                let t = (zeta * b) % p64;
                l2[base] = center_i16(a + t, p64);
                l2[base + 1] = center_i16(a - t, p64);
            }
            buf[i] = I16x8::from_array(l2);
        }
        self.radix3_forward_inplace(&mut buf);
        buf
    }

    /// Precompute a forward NTT polynomial scaled by `2^{16} mod p` (so `I32x8::mont_reduce_to_i16`
    /// recovers exact centered `A * w mod p` with ZERO divisions!).
    pub fn forward_i16_mont_scaled(&self, coeffs: &[i16; S648_D]) -> [I16x8; S648_N81] {
        let mut ntt = self.forward_i16(coeffs);
        let p64 = self.p as i64;
        for i in 0..S648_N81 {
            let a = ntt[i].to_array();
            let mut scaled = [0i16; 8];
            for lane in 0..8 {
                scaled[lane] = center_i16((a[lane] as i64) * 65536, p64);
            }
            ntt[i] = I16x8::from_array(scaled);
        }
        ntt
    }

    /// Exact inverse NTT returning centered coefficients in `[-p/2, p/2]`.
    pub fn inverse_i16(&self, ntt: &[I16x8; S648_N81]) -> [i16; S648_D] {
        let mut buf = *ntt;
        self.radix3_inverse_inplace(&mut buf);

        let p64 = self.p as i64;
        let inv324 = inv_mod_i64(324, p64);
        let mut out = [0i16; S648_D];
        for i in 0..S648_N81 {
            let arr = buf[i].to_array();
            // Inverse Level 2 (4 pairs, factor of 2 absorbed into inv324):
            let mut l1 = [0i64; 8];
            for blk in 0..4 {
                let iz = self.inv_l2[blk];
                let base = blk * 2;
                let u = arr[base] as i64;
                let v = arr[base + 1] as i64;
                l1[base] = (u + v).rem_euclid(p64);
                l1[base + 1] = ((u - v) * iz).rem_euclid(p64);
            }
            // Inverse Level 1 (2 blocks of 4, factor of 2 absorbed into inv324):
            let mut l0 = [0i64; 8];
            for blk in 0..2 {
                let iz = self.inv_l1[blk];
                let base = blk * 4;
                for j in 0..2 {
                    let u = l1[base + j];
                    let v = l1[base + j + 2];
                    l0[base + j] = (u + v).rem_euclid(p64);
                    l0[base + j + 2] = ((u - v) * iz).rem_euclid(p64);
                }
            }
            // Inverse Level 0: g+ = f0 + w6*f1, g- = f0 + (1-w6)*f1
            // => f1 = (2*w6 - 1)^{-1} * (g+ - g-), f0 = g+ - w6 * f1
            for j in 0..4 {
                let gp = l0[j];
                let gm = l0[j + 4];
                let f1 = ((gp - gm).rem_euclid(p64) * self.inv_2w6m1) % p64;
                let f0 = (gp - self.fwd_w6 * f1).rem_euclid(p64);
                out[i + S648_N81 * j] = center_i16(f0 * inv324, p64);
                out[i + S648_N81 * (j + 4)] = center_i16(f1 * inv324, p64);
            }
        }
        out
    }

    /// Exact pointwise multiplication of two NTT polynomials in `S_{p}`.
    #[inline]
    pub fn mul_ntt(&self, a: &[I16x8; S648_N81], b: &[I16x8; S648_N81]) -> [I16x8; S648_N81] {
        let p64 = self.p as i64;
        let mut out = [I16x8::default(); S648_N81];
        for i in 0..S648_N81 {
            let aa = a[i].to_array();
            let bb = b[i].to_array();
            let mut rr = [0i16; 8];
            for lane in 0..8 {
                rr[lane] = center_i16((aa[lane] as i64) * (bb[lane] as i64), p64);
            }
            out[i] = I16x8::from_array(rr);
        }
        out
    }

}

pub struct S648RnsNtt {
    pub primes: [S648PrimeNtt; S648_NUM_PRIMES],
}

impl Default for S648RnsNtt {
    fn default() -> Self {
        Self::new()
    }
}

impl S648RnsNtt {
    pub fn new() -> Self {
        Self {
            primes: [
                S648PrimeNtt::new(0),
                S648PrimeNtt::new(1),
                S648PrimeNtt::new(2),
            ],
        }
    }
}

