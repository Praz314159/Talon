//! Cyclotomic ring $S_{648} = \Z\[X\]/(\Phi_{1944}(X))$ with 14/15-bit binary-LUT RNS NTT
//! and $\F_{2^{162}}$ embedding:
//! - [`simd`]: 8-lane `I16x8` / `I32x8` SIMD primitives and `MontPair16x8`.
//! - [`ntt`]: `S648PrimeNtt` (portable + NEON) and 3-prime `S648RnsNtt`.
//! - `avx512`: x86-64 AVX-512BW 4-way fused LUT-NTT & Ajtai MAC kernels.
//! - [`embed`]: $\F_{2^{162}}$ pack/unpack, `Challenge162Signed`, and schoolbook multiplication.

#[cfg(target_arch = "x86_64")]
pub mod avx512;
pub mod embed;
pub mod ifma648;
pub mod ntt;
pub mod simd;

pub use embed::*;
pub use ifma648::*;
pub use ntt::*;
pub use simd::*;

/// Runtime check for 512-bit AVX-512BW+VL+BMI2 support (32 signed `i16` lanes per register).
#[inline(always)]
pub fn has_avx512bw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Degree of the cyclotomic superring $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$.
pub const S648_D: usize = 648;
/// Number of size-81 blocks after Levels 0–2 (`648 = 8 * 81`).
pub const S648_N81: usize = 81;
/// Number of 14/15-bit RNS primes in Stage 1.
pub const S648_NUM_PRIMES: usize = 3;

/// Three fully-splitting `< 2^{15}` primes $p_\ell \equiv 1 \pmod{1944}$:
/// $q_1 = 9721 \cdot 17497 \cdot 19441 = 3{,}306{,}687{,}359{,}617 \approx 2^{41.59}$.
pub const S648_PRIMES: [i16; S648_NUM_PRIMES] = [9721, 17497, 19441];
/// Primitive 1944th roots of unity $\zeta_{1944} \pmod{p_\ell}$.
pub const S648_Z1944: [i64; S648_NUM_PRIMES] = [7086, 10958, 8488];
/// Signed Barrett multipliers `round(2^26 / p_l)` for 3-instruction NEON Barrett reduction.
pub const S648_VBAR: [i16; S648_NUM_PRIMES] = [6903, 3835, 3452];
/// Modular inverses `p_l^{-1} mod 2^16` (signed `i16`).
pub const S648_PINV: [i16; S648_NUM_PRIMES] = [-29623, -15383, 17681];
/// Weight of signed $R^{(3)}$ challenges ($\binom{162}{40} > 2^{130.9}$, injective mod 2!).
pub const S648_CHALLENGE_WEIGHT: usize = 40;

#[cfg(test)]
#[allow(unused_unsafe)]
mod tests {
    use super::*;
    use crate::field::f2_162::{F2_162, R162_D};
    use crate::transcript::FastPrng;
    use crate::transcript::Transcript;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[test]
    fn test_s648_ntt_roundtrip_and_mul_all_primes() {
        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[42u8; 32], 1);

        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let mut a = [0i16; S648_D];
            let mut b = [0i16; S648_D];
            let mut a64 = [0i64; S648_D];
            let mut b64 = [0i64; S648_D];
            for i in 0..S648_D {
                let va = ((prng.next_u64() as i64).rem_euclid(p)) - p / 2;
                let vb = ((prng.next_u64() as i64).rem_euclid(p)) - p / 2;
                a[i] = va as i16;
                b[i] = vb as i16;
                a64[i] = va;
                b64[i] = vb;
            }
            // Roundtrip
            let fa = ntt.forward_i16(&a);
            let ra = ntt.inverse_i16(&fa);
            for i in 0..S648_D {
                assert_eq!(
                    (ra[i] as i64 - a[i] as i64).rem_euclid(p),
                    0,
                    "roundtrip p={p} i={i}"
                );
            }
            // Product vs schoolbook mod (Y^648 - Y^324 + 1)
            let fb = ntt.forward_i16(&b);
            let prod_ntt = ntt.mul_ntt(&fa, &fb);
            let prod_got = ntt.inverse_i16(&prod_ntt);
            let prod_ref = mul_s648_schoolbook_i64(&a64, &b64);
            for i in 0..S648_D {
                assert_eq!(
                    (prod_got[i] as i64 - prod_ref[i]).rem_euclid(p),
                    0,
                    "mul mismatch p={p} i={i}"
                );
            }
            // Test I32x8::mac_s16 + mont_reduce_to_i16 against exact product!
            let fa_mont = ntt.forward_i16_mont_scaled(&a);
            let mut acc_out = [I16x8::default(); S648_N81];
            for i in 0..S648_N81 {
                let mut acc = I32x8::zero();
                acc.mac_s16(fa_mont[i], fb[i]);
                acc_out[i] = acc.mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec);
            }
            let got_mac = ntt.inverse_i16(&acc_out);
            for i in 0..S648_D {
                assert_eq!(
                    (got_mac[i] as i64 - prod_ref[i]).rem_euclid(p),
                    0,
                    "mac_mont mismatch p={p} i={i}"
                );
            }
        }
    }

    #[test]
    fn test_s648_binary_lut_and_4lane_interleaving() {
        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[7u8; 32], 2);
        let mut rand_f2 = || F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
        let elems = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
        let bytes = pack_4_f2_162_to_s648_bytes(&elems);
        let unpacked = unpack_s648_bytes_to_4_f2_162(&bytes);
        assert_eq!(
            unpacked, elems,
            "unpack_s648_bytes_to_4_f2_162 roundtrip mismatch"
        );

        // Build explicit binary coefficient vector in S
        let mut w_s = [0i16; S648_D];
        let mut w_s64 = [0i64; S648_D];
        for c in 0..R162_D {
            for u in 0..4 {
                let bit = ((elems[u].w[c >> 6] >> (c & 63)) & 1) as i16;
                w_s[(c << 2) + u] = bit;
                w_s64[(c << 2) + u] = bit as i64;
            }
        }

        // Verify LUT binary forward NTT matches general forward_i16 bit-for-bit mod p!
        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let f_lut = ntt.forward_bin_bytes(&bytes);
            let f_gen = ntt.forward_i16(&w_s);
            for i in 0..S648_N81 {
                let a = f_lut[i].to_array();
                let b = f_gen[i].to_array();
                for lane in 0..8 {
                    assert_eq!((a[lane] as i64 - b[lane] as i64).rem_euclid(p), 0);
                }
            }
        }

        // Verify exact 4-lane R^(3) -> S challenge interleaving over Z (via prime 19441, no wrap!)
        let mut tr = Transcript::new(b"test_s648_ch");
        let ch = Challenge162Signed::sample(&mut tr, b"c0");
        let ch_s = ch.to_s648_i16();
        let ntt2 = &rns.primes[2]; // p = 19441
        let f_w = ntt2.forward_bin_bytes(&bytes);
        let f_c = ntt2.forward_i16(&ch_s);
        let prod_s = ntt2.inverse_i16(&ntt2.mul_ntt(&f_w, &f_c));
        let mut prod_s64 = [0i64; S648_D];
        for i in 0..S648_D {
            prod_s64[i] = prod_s[i] as i64;
        }
        let lanes_got = unpack_s648_to_4_r162_i64(&prod_s64);
        let lanes_in = unpack_s648_to_4_r162_i64(&w_s64);
        for u in 0..4 {
            let lane_ref = ch.mul_r162_i64(&lanes_in[u]);
            assert_eq!(
                lanes_got[u], lane_ref,
                "4-lane interleaving mismatch on lane {u}"
            );
            // And check reduction mod 2 matches F_{2^162} multiplication!
            let mut got_f2 = [0u64; 3];
            for c in 0..R162_D {
                if (lanes_got[u][c] & 1) != 0 {
                    got_f2[c >> 6] |= 1u64 << (c & 63);
                }
            }
            let expected_f2 = elems[u].mul(ch.to_f2_162());
            assert_eq!(
                F2_162 { w: got_f2 },
                expected_f2,
                "mod-2 F2_162 mismatch on lane {u}"
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_s648_avx512_bit_exact_vs_scalar() {
        if !has_avx512bw() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn run_4way(ntt: &S648PrimeNtt, b: &[[u8; S648_N81]; 4]) -> [[I16x8; S648_N81]; 4] {
            unsafe {
                let mut buf = [_mm512_setzero_si512(); S648_N81];
                ntt.forward_bin_bytes_4way_avx512(&b[0], &b[1], &b[2], &b[3], &mut buf);
                let mut out = [[I16x8::default(); S648_N81]; 4];
                for i in 0..S648_N81 {
                    let u = S648PrimeNtt::unpack4_i16x8_avx512(buf[i]);
                    for k in 0..4 {
                        out[k][i] = u[k];
                    }
                }
                out
            }
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
        unsafe fn run_ajtai_8x4(
            ntt: &S648PrimeNtt,
            a_slice: &[[I16x8; S648_N81]],
            w_bytes: &[[[u8; S648_N81]; 4]; 8],
        ) -> ([[I16x8; S648_N81]; 4], [[I16x8; S648_N81]; 4]) {
            unsafe {
                let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 8];
                for r in 0..8 {
                    ntt.forward_bin_bytes_4way_avx512(
                        &w_bytes[r][0],
                        &w_bytes[r][1],
                        &w_bytes[r][2],
                        &w_bytes[r][3],
                        &mut w_rows[r],
                    );
                }
                let mut dst0 = [_mm512_setzero_si512(); S648_N81];
                let mut dst1 = [_mm512_setzero_si512(); S648_N81];
                ntt.ajtai_mac_8rows_4cols_avx512(a_slice, 0, &w_rows, &mut dst0, &mut dst1);
                let mut o0 = [[I16x8::default(); S648_N81]; 4];
                let mut o1 = [[I16x8::default(); S648_N81]; 4];
                for i in 0..S648_N81 {
                    let u0 = S648PrimeNtt::unpack4_i16x8_avx512(dst0[i]);
                    let u1 = S648PrimeNtt::unpack4_i16x8_avx512(dst1[i]);
                    for k in 0..4 {
                        o0[k][i] = u0[k];
                        o1[k][i] = u1[k];
                    }
                }
                (o0, o1)
            }
        }

        let rns = S648RnsNtt::new();
        let mut prng = FastPrng::from_seed(&[99u8; 32], 7);
        let mut rand_f2 = || F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
        let mut w_bytes = [[[[0u8; S648_N81]; 4]; 8]; 1][0];
        for r in 0..8 {
            for k in 0..4 {
                let q = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
                w_bytes[r][k] = pack_4_f2_162_to_s648_bytes(&q);
            }
        }
        for pi in 0..S648_NUM_PRIMES {
            let ntt = &rns.primes[pi];
            let p = ntt.p as i64;
            let refs = [
                ntt.forward_bin_bytes(&w_bytes[0][0]),
                ntt.forward_bin_bytes(&w_bytes[0][1]),
                ntt.forward_bin_bytes(&w_bytes[0][2]),
                ntt.forward_bin_bytes(&w_bytes[0][3]),
            ];
            let got = unsafe { run_4way(ntt, &w_bytes[0]) };
            for k in 0..4 {
                for i in 0..S648_N81 {
                    let a = got[k][i].to_array();
                    let b = refs[k][i].to_array();
                    for lane in 0..8 {
                        assert_eq!(
                            (a[lane] as i64 - b[lane] as i64).rem_euclid(p),
                            0,
                            "AVX-512 4-way forward mismatch p={p} i={i} k={k} lane={lane}"
                        );
                    }
                }
            }
            // Test 8-row x 4-col Ajtai MAC vs scalar
            let mut a_slice = vec![[I16x8::default(); S648_N81]; 16];
            for idx in 0..16 {
                let mut coeffs = [0i16; S648_D];
                for c in 0..S648_D {
                    coeffs[c] = (((prng.next_u64() as i64).rem_euclid(p)) - p / 2) as i16;
                }
                a_slice[idx] = ntt.forward_i16_mont_scaled(&coeffs);
            }
            let (avx0, avx1) = unsafe { run_ajtai_8x4(ntt, &a_slice, &w_bytes) };
            for k in 0..4 {
                let mut acc0 = [I32x8::zero(); S648_N81];
                let mut acc1 = [I32x8::zero(); S648_N81];
                for r in 0..8 {
                    let wn = ntt.forward_bin_bytes(&w_bytes[r][k]);
                    for i in 0..S648_N81 {
                        acc0[i].mac_s16(a_slice[r * 2][i], wn[i]);
                        acc1[i].mac_s16(a_slice[r * 2 + 1][i], wn[i]);
                    }
                }
                for i in 0..S648_N81 {
                    let ref0 = acc0[i]
                        .mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec)
                        .to_array();
                    let ref1 = acc1[i]
                        .mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec)
                        .to_array();
                    let g0 = avx0[k][i].to_array();
                    let g1 = avx1[k][i].to_array();
                    for lane in 0..8 {
                        assert_eq!((g0[lane] as i64 - ref0[lane] as i64).rem_euclid(p), 0);
                        assert_eq!((g1[lane] as i64 - ref1[lane] as i64).rem_euclid(p), 0);
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_s648_avx512_lazy_barrett_4row_mac_and_pack_adversarial() {
        if !has_avx512bw() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
        unsafe fn test_all() {
            unsafe {
                // 1. Exhaustive check of barrett_hrsw2_avx512 for p = 17497 over ALL 65536 i16s!
                let p_vec = _mm512_set1_epi16(17497);
                let c2 = _mm512_set1_epi16(2);
                let mut max_abs = 0i32;
                let mut vals = [0i16; 32];
                for chunk in 0..(65536 / 32) {
                    for j in 0..32 {
                        vals[j] = ((chunk * 32 + j) as i32 - 32768) as i16;
                    }
                    let v = _mm512_loadu_si512(vals.as_ptr() as *const __m512i);
                    let r = S648PrimeNtt::barrett_hrsw2_avx512(v, p_vec, c2);
                    let mut out = [0i16; 32];
                    _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, r);
                    for j in 0..32 {
                        assert_eq!(
                            ((out[j] as i64) - (vals[j] as i64)).rem_euclid(17497),
                            0,
                            "hrsw2 residue mismatch for {}",
                            vals[j]
                        );
                        max_abs = max_abs.max((out[j] as i32).abs());
                    }
                }
                assert!(max_abs <= 10418, "hrsw2 max_abs={max_abs} > 10418");

                // 2. Test pack_4_f2_162_to_s648_bytes_avx512 & unpack_s648_bytes_to_4_f2_162_avx512
                let mut prng = FastPrng::from_seed(&[123u8; 32], 55);
                let mut rand_f2 =
                    || F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64());
                for _ in 0..128 {
                    let q = [rand_f2(), rand_f2(), rand_f2(), rand_f2()];
                    let ref_b = pack_4_f2_162_to_s648_bytes(&q);
                    let mut avx_b = [0u8; S648_N81];
                    pack_4_f2_162_to_s648_bytes_avx512(&q, &mut avx_b);
                    assert_eq!(avx_b, ref_b, "pack AVX-512 mismatch vs BMI2 ref");
                    let unp = unpack_s648_bytes_to_4_f2_162_avx512(&avx_b);
                    assert_eq!(unp, q, "unpack AVX-512 roundtrip mismatch");
                }

                // 3. Adversarial + random stress test of forward_bin_bytes_4way_lazy_avx512
                //    + 4-row rank-1 & rank-2 Ajtai MAC + 4-col fold MAC for ALL 3 primes!
                let rns = S648RnsNtt::new();
                let mut patterns: Vec<[u8; S648_N81]> = vec![
                    [0x00; S648_N81],
                    [0xFF; S648_N81],
                    [0x55; S648_N81],
                    [0xAA; S648_N81],
                    [0x0F; S648_N81],
                    [0xF0; S648_N81],
                    [0x33; S648_N81],
                    [0xCC; S648_N81],
                ];
                for _ in 0..24 {
                    let mut p = [0u8; S648_N81];
                    for b in &mut p {
                        *b = (prng.next_u64() & 0xFF) as u8;
                    }
                    patterns.push(p);
                }

                for pi in 0..S648_NUM_PRIMES {
                    let ntt = &rns.primes[pi];
                    let p = ntt.p as i64;
                    let mut a_slice = vec![[I16x8::default(); S648_N81]; 16];
                    for idx in 0..16 {
                        let mut coeffs = [0i16; S648_D];
                        for c in 0..S648_D {
                            coeffs[c] = (((prng.next_u64() as i64).rem_euclid(p)) - p / 2) as i16;
                        }
                        a_slice[idx] = ntt.forward_i16_mont_scaled(&coeffs);
                    }

                    // Test lazy forward NTT on all pattern quads
                    for q_idx in (0..patterns.len()).step_by(4) {
                        let mut buf = [_mm512_setzero_si512(); S648_N81];
                        ntt.forward_bin_bytes_4way_lazy_avx512(
                            &patterns[q_idx],
                            &patterns[q_idx + 1],
                            &patterns[q_idx + 2],
                            &patterns[q_idx + 3],
                            &mut buf,
                        );
                        for k in 0..4 {
                            let r = ntt.forward_bin_bytes(&patterns[q_idx + k]);
                            for i in 0..S648_N81 {
                                let u = S648PrimeNtt::unpack4_i16x8_avx512(buf[i])[k].to_array();
                                let ra = r[i].to_array();
                                for lane in 0..8 {
                                    assert_eq!(
                                        (u[lane] as i64 - ra[lane] as i64).rem_euclid(p),
                                        0,
                                        "lazy NTT mismatch p={p} q={q_idx} k={k} i={i} lane={lane}"
                                    );
                                }
                            }
                        }
                    }

                    // Test 4-row Ajtai MAC (rank-2 & rank-1) and 4-col fold MAC with lazy inputs
                    let mut w_rows = [[_mm512_setzero_si512(); S648_N81]; 4];
                    for r in 0..4 {
                        ntt.forward_bin_bytes_4way_lazy_avx512(
                            &patterns[r * 4],
                            &patterns[r * 4 + 1],
                            &patterns[r * 4 + 2],
                            &patterns[r * 4 + 3],
                            &mut w_rows[r],
                        );
                    }
                    let mut dst0 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst1 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst_r1 = [_mm512_setzero_si512(); S648_N81];
                    let mut dst_fold = [_mm512_setzero_si512(); S648_N81];
                    ntt.ajtai_mac_4rows_4cols_avx512(&a_slice, 0, &w_rows, &mut dst0, &mut dst1);
                    ntt.ajtai_mac_4rows_4cols_rank1_avx512(&a_slice, 0, &w_rows, &mut dst_r1);
                    ntt.fold_mac_4cols_4rows_avx512(&a_slice[..4], &w_rows, &mut dst_fold);
                    ntt.barrett_slice_avx512(&mut dst0);
                    ntt.barrett_slice_avx512(&mut dst1);
                    ntt.barrett_slice_avx512(&mut dst_r1);
                    ntt.barrett_slice_avx512(&mut dst_fold);

                    for k in 0..4 {
                        let mut acc0 = [I32x8::zero(); S648_N81];
                        let mut acc1 = [I32x8::zero(); S648_N81];
                        let mut acc_r1 = [I32x8::zero(); S648_N81];
                        for r in 0..4 {
                            let wn = ntt.forward_bin_bytes(&patterns[r * 4 + k]);
                            for i in 0..S648_N81 {
                                acc0[i].mac_s16(a_slice[r * 2][i], wn[i]);
                                acc1[i].mac_s16(a_slice[r * 2 + 1][i], wn[i]);
                                acc_r1[i].mac_s16(a_slice[r][i], wn[i]);
                            }
                        }
                        for i in 0..S648_N81 {
                            let ref0 = acc0[i]
                                .mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec)
                                .to_array();
                            let ref1 = acc1[i]
                                .mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec)
                                .to_array();
                            let refr1 = acc_r1[i]
                                .mont_reduce_to_i16(ntt.p_vec, ntt.pinv_vec)
                                .to_array();
                            let g0 = S648PrimeNtt::unpack4_i16x8_avx512(dst0[i])[k].to_array();
                            let g1 = S648PrimeNtt::unpack4_i16x8_avx512(dst1[i])[k].to_array();
                            let gr1 = S648PrimeNtt::unpack4_i16x8_avx512(dst_r1[i])[k].to_array();
                            let gf = S648PrimeNtt::unpack4_i16x8_avx512(dst_fold[i])[k].to_array();
                            for lane in 0..8 {
                                assert_eq!((g0[lane] as i64 - ref0[lane] as i64).rem_euclid(p), 0);
                                assert_eq!((g1[lane] as i64 - ref1[lane] as i64).rem_euclid(p), 0);
                                assert_eq!(
                                    (gr1[lane] as i64 - refr1[lane] as i64).rem_euclid(p),
                                    0
                                );
                                assert_eq!((gf[lane] as i64 - refr1[lane] as i64).rem_euclid(p), 0);
                            }
                        }
                    }
                }
            }
        }
        unsafe { test_all() };
    }
}
