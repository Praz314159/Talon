//! AVX-512F / AVX-512DQ / AVX-512IFMA / AVX-512VBMI2 x86-64 SIMD kernels (runtime-detected):
//! - `aes256`: VAES-512 / AES-NI FIPS-197 AES-256-CTR PRG streams.
//! - `bin1`: 2-level binary projection kernels.
//! - `fndsa_simd`: FN-DSA-512 `HashToPoint` VBMI2 compaction, 14-bit PK unpack, and unified-relation pair kernel.
//! - `goldilocks`: 8-wide Goldilocks, Solinas-2 `P2`, Harvey NTT, and `Gl2` sumcheck.
//! - `q64`: 8-wide Crandall `Q64` / `Q64Ext` sumcheck, `KN(32, 32)` transpose, and leaf kernels.
//! - `s648`: 8-wide 31-bit Montgomery `S648` NTT.
//! - `ifma`: 50-bit AVX-512IFMA (`vpmadd52`) 128-pt and 512-pt negacyclic NTT & deferred MAC.

#![allow(unused_unsafe, clippy::missing_safety_doc)]

/// Runtime check for full AVX-512F/DQ/BW/VL support (AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_q64() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("bmi2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime check for AVX-512IFMA (`vpmadd52`, AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_ifma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512ifma")
            && std::arch::is_x86_feature_detected!("avx512vl")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime check for AVX-512F/DQ/VL + VAES (`_mm512_aesenc_epi128`, AMD Zen 4/5, Intel Ice Lake+).
#[inline]
pub fn has_avx512_vaes() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512_q64() && std::arch::is_x86_feature_detected!("vaes")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime check for combined AVX-512IFMA + VAES-512.
#[inline]
pub fn has_avx512_ifma_vaes() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx512_ifma() && std::arch::is_x86_feature_detected!("vaes")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Runtime check for AVX-512VBMI2 (`vpcompressw`, AMD Zen 4/5, Intel Ice Lake / Sapphire Rapids+).
#[inline]
pub fn has_avx512_vbmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        fndsa_simd::has_avx512_vbmi2()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

pub mod dispatch;
pub use dispatch::{
    Avx512BwToken, Avx512IfmaToken, Avx512Q64Token, Avx512Vbmi2Token, FndsaUnifiedRound2PairIn,
    FndsaUnifiedRound2PairOut, S648MontParamsRef,
};

#[cfg(target_arch = "x86_64")]
pub mod aes256;
#[cfg(target_arch = "x86_64")]
pub mod bin1;
#[cfg(target_arch = "x86_64")]
pub mod fndsa_simd;
#[cfg(target_arch = "x86_64")]
pub mod goldilocks;
#[cfg(target_arch = "x86_64")]
pub mod ifma;
#[cfg(target_arch = "x86_64")]
pub mod q64;
#[cfg(target_arch = "x86_64")]
pub mod s648;

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    pub use super::aes256::*;
    pub use super::bin1::*;
    pub use super::fndsa_simd::*;
    pub use super::goldilocks::*;
    pub use super::ifma::*;
    pub use super::q64::*;
    pub use super::s648::*;
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::has_avx512_q64;
    use super::x86::*;
    use crate::field::goldilocks::{GOLDILOCKS_P, gl_add_nc, gl_canon, gl_mul_nc, gl_sub_nc};
    use crate::field::q64::{
        DualNegacyclicNtt128, P2, Q64_P, Q64Ext, R128_D, p2_add_nc, p2_canon, p2_mul_nc, p2_sub_nc,
        q_add, q_mul, q_sub,
    };
    use crate::transcript::FastPrng;
    use std::arch::x86_64::*;

    #[test]
    fn test_avx512_q64_gl_p2_sumcheck_bit_exact() {
        if !has_avx512_q64() {
            return;
        }
        let mut prng = FastPrng::from_seed(&[0x5Au8; 32], 123);
        unsafe {
            // 1. Goldilocks, P2, Q64, Q64Ext arithmetic including extreme edge values!
            let edges_gl = [
                0u64,
                1,
                2,
                GOLDILOCKS_P - 1,
                GOLDILOCKS_P,
                u64::MAX - 1,
                u64::MAX,
                0x1234_5678_9abc_def0,
            ];
            let edges_p2 = [
                0u64,
                1,
                2,
                P2 - 1,
                P2,
                u64::MAX - 1,
                u64::MAX,
                0xdead_beef_cafe_babe,
            ];
            let edges_q = [
                0u64,
                1,
                2,
                Q64_P - 1,
                Q64_P - 2,
                1u64 << 63,
                0x8000_0000_0000_0001,
                0x1234_5678_9abc_def0,
            ];

            for round in 0..200 {
                let mut a = [0u64; 8];
                let mut b = [0u64; 8];
                for i in 0..8 {
                    if round == 0 {
                        a[i] = edges_gl[i];
                        b[i] = edges_gl[7 - i];
                    } else if round == 1 {
                        a[i] = edges_gl[i];
                        b[i] = edges_gl[i];
                    } else {
                        a[i] = prng.next_u64();
                        b[i] = prng.next_u64();
                    }
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                let mut out = [0u64; 8];

                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    gl_canon_x8(gl_mul_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_mul_nc(a[i], b[i])), "gl_mul mismatch");
                }
                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    gl_canon_x8(gl_add_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_add_nc(a[i], b[i])), "gl_add mismatch");
                }
                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    gl_canon_x8(gl_sub_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_sub_nc(a[i], b[i])), "gl_sub mismatch");
                }

                // Generic Harvey Goldilocks NTT & Gl2 sumcheck kernels (once on round 0)
                if round == 0 {
                    use crate::field::goldilocks::{Gl2, GlNttPlan};
                    for &n in &[32usize, 64, 128, 256] {
                        let plan = GlNttPlan::new(n);
                        let orig: Vec<u64> = (0..n)
                            .map(|k| (prng.next_u64() + k as u64) % GOLDILOCKS_P)
                            .collect();
                        let mut a_ref = orig.clone();
                        let mut a_avx = orig.clone();
                        plan.forward(&mut a_ref);
                        gl_ntt_ct_fwd_avx512(&mut a_avx, &plan.psi_fwd, n >> 1, 1);
                        for x in &mut a_avx {
                            *x = gl_canon(*x);
                        }
                        assert_eq!(a_avx, a_ref, "gl_ntt_ct_fwd mismatch n={n}");
                        gl_ntt_gs_inv_avx512(&mut a_avx, &plan.psi_inv, plan.n_inv);
                        assert_eq!(a_avx, orig, "gl_ntt_gs_inv roundtrip mismatch n={n}");
                    }
                    let m = 64usize;
                    let a_v: Vec<Gl2> = (0..m)
                        .map(|_| Gl2 {
                            c0: prng.next_u64() % GOLDILOCKS_P,
                            c1: prng.next_u64() % GOLDILOCKS_P,
                        })
                        .collect();
                    let b_v: Vec<Gl2> = (0..m)
                        .map(|_| Gl2 {
                            c0: prng.next_u64() % GOLDILOCKS_P,
                            c1: prng.next_u64() % GOLDILOCKS_P,
                        })
                        .collect();
                    let (g0_a, g2_a) = gl2_sc_roundk_eval_avx512(&a_v, &b_v, 0, m / 2);
                    let mut g0_s = Gl2::ZERO;
                    let mut g2_s = Gl2::ZERO;
                    for i in 0..(m / 2) {
                        g0_s = g0_s.add(a_v[2 * i].mul(b_v[2 * i]));
                        let a2 = a_v[2 * i + 1].add(a_v[2 * i + 1]).sub(a_v[2 * i]);
                        let b2 = b_v[2 * i + 1].add(b_v[2 * i + 1]).sub(b_v[2 * i]);
                        g2_s = g2_s.add(a2.mul(b2));
                    }
                    assert_eq!((g0_a, g2_a), (g0_s, g2_s), "gl2_sc_roundk mismatch");
                    let r = Gl2 {
                        c0: prng.next_u64() % GOLDILOCKS_P,
                        c1: prng.next_u64() % GOLDILOCKS_P,
                    };
                    let mut dst_a = vec![Gl2::ZERO; m / 2];
                    gl2_sc_fold_slice_avx512(&a_v, &mut dst_a, 0, r);
                    for i in 0..(m / 2) {
                        assert_eq!(
                            dst_a[i],
                            a_v[2 * i].add(r.mul(a_v[2 * i + 1].sub(a_v[2 * i]))),
                            "gl2_sc_fold mismatch"
                        );
                    }
                }

                // P2
                if round == 0 {
                    a = edges_p2;
                    for i in 0..8 {
                        b[i] = edges_p2[7 - i];
                    }
                } else if round == 1 {
                    a = edges_p2;
                    b = edges_p2;
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    p2_canon_x8(p2_mul_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_mul_nc(a[i], b[i])), "p2_mul mismatch");
                }
                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    p2_canon_x8(p2_add_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_add_nc(a[i], b[i])), "p2_add mismatch");
                }
                _mm512_storeu_si512(
                    out.as_mut_ptr() as *mut __m512i,
                    p2_canon_x8(p2_sub_nc_x8(va, vb)),
                );
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_sub_nc(a[i], b[i])), "p2_sub mismatch");
                }

                // Q64 canonical inputs
                for i in 0..8 {
                    if round == 0 {
                        a[i] = edges_q[i];
                        b[i] = edges_q[7 - i];
                    } else if round == 1 {
                        a[i] = edges_q[i];
                        b[i] = edges_q[i];
                    } else {
                        a[i] = prng.next_u64() % Q64_P;
                        b[i] = prng.next_u64() % Q64_P;
                    }
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_mul_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_mul(a[i], b[i]), "q64_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_add_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_add(a[i], b[i]), "q64_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, q64_sub_x8(va, vb));
                for i in 0..8 {
                    assert_eq!(out[i], q_sub(a[i], b[i]), "q64_sub mismatch");
                }
            }

            // 2. DualNegacyclicNtt128 forward + inverse bit-exactness
            let ntt = DualNegacyclicNtt128::new();
            let mut p1_a = [0u64; R128_D];
            let mut p2_a = [0u64; R128_D];
            for i in 0..R128_D {
                p1_a[i] = prng.next_u64() % GOLDILOCKS_P;
                p2_a[i] = prng.next_u64() % P2;
            }
            let p1_orig = p1_a;
            let p2_orig = p2_a;
            gl_ntt128_fwd_avx512(&mut p1_a, &ntt.psi1_pow, &ntt.tw1_fwd);
            gl_ntt128_inv_avx512(&mut p1_a, &ntt.psi1_inv_pow, &ntt.tw1_inv);
            assert_eq!(p1_a, p1_orig, "gl_ntt128 roundtrip mismatch");

            p2_ntt128_fwd_avx512(&mut p2_a, &ntt.psi2_pow, &ntt.tw2_fwd);
            p2_ntt128_inv_avx512(&mut p2_a, &ntt.psi2_inv_pow, &ntt.tw2_inv);
            assert_eq!(p2_a, p2_orig, "p2_ntt128 roundtrip mismatch");

            // 3. Sumcheck round 0 & round k bit-exactness vs scalar!
            let n = 64usize;
            let a_i: Vec<i64> = (0..n)
                .map(|_| (prng.next_u64() % 2001) as i64 - 1000)
                .collect();
            let b_e: Vec<Q64Ext> = (0..n)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let (vg0, vg2) = sumcheck_round0_eval_avx512(&a_i, &b_e, 0, n / 2);
            let (mut sg0, mut sg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
            for i in 0..(n / 2) {
                sg0 = sg0.add(b_e[2 * i].scale_i64(a_i[2 * i]));
                let a2 = 2 * a_i[2 * i + 1] - a_i[2 * i];
                let b2 = b_e[2 * i + 1].add(b_e[2 * i + 1]).sub(b_e[2 * i]);
                sg2 = sg2.add(b2.scale_i64(a2));
            }
            assert_eq!(vg0, sg0, "round0 g0 mismatch");
            assert_eq!(vg2, sg2, "round0 g2 mismatch");

            let r0 = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
            let mut va_next = vec![Q64Ext::ZERO; n / 2];
            let mut vb_next = vec![Q64Ext::ZERO; n / 2];
            sumcheck_round0_fold_avx512(&a_i, &b_e, &mut va_next, &mut vb_next, 0, r0);
            for i in 0..(n / 2) {
                let ea =
                    Q64Ext::from_i64(a_i[2 * i]).add(r0.scale_i64(a_i[2 * i + 1] - a_i[2 * i]));
                let eb = b_e[2 * i].add(r0.mul(b_e[2 * i + 1].sub(b_e[2 * i])));
                assert_eq!(va_next[i], ea, "round0 fold a mismatch");
                assert_eq!(vb_next[i], eb, "round0 fold b mismatch");
            }

            let (vkg0, vkg2) = sumcheck_roundk_eval_avx512(&va_next, &vb_next, 0, n / 4);
            let (mut skg0, mut skg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
            for i in 0..(n / 4) {
                skg0 = skg0.add(va_next[2 * i].mul(vb_next[2 * i]));
                let a2 = va_next[2 * i + 1]
                    .add(va_next[2 * i + 1])
                    .sub(va_next[2 * i]);
                let b2 = vb_next[2 * i + 1]
                    .add(vb_next[2 * i + 1])
                    .sub(vb_next[2 * i]);
                skg2 = skg2.add(a2.mul(b2));
            }
            assert_eq!(vkg0, skg0, "roundk g0 mismatch");
            assert_eq!(vkg2, skg2, "roundk g2 mismatch");

            // 3b. Compact i16 IFMA Round-0 eval + fold + single-slice wavefront fold bit-exactness!
            let a16: Vec<i16> = (0..n)
                .map(|i| match i {
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => -128,
                    3 => 128,
                    4 => 0,
                    _ => ((prng.next_u64() % 65536) as u16) as i16,
                })
                .collect();
            if super::has_avx512_ifma() {
                let (ig0, ig2) = sumcheck_round0_eval_i16_ifma_avx512(&a16, &b_e, 0, n / 2);
                let (mut eg0, mut eg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
                for i in 0..(n / 2) {
                    let x0 = a16[2 * i] as i64;
                    let x1 = a16[2 * i + 1] as i64;
                    eg0 = eg0.add(b_e[2 * i].scale_i64(x0));
                    let x2 = 2 * x1 - x0;
                    let b2 = b_e[2 * i + 1].add(b_e[2 * i + 1]).sub(b_e[2 * i]);
                    eg2 = eg2.add(b2.scale_i64(x2));
                }
                assert_eq!((ig0, ig2), (eg0, eg2), "round0 i16 IFMA eval mismatch");
            }
            let mut a16_folded = vec![Q64Ext::ZERO; n / 2];
            sumcheck_round0_fold_a_i16_avx512(&a16, &mut a16_folded, 0, r0);
            for i in 0..(n / 2) {
                let x0 = a16[2 * i] as i64;
                let x1 = a16[2 * i + 1] as i64;
                let exp = Q64Ext::from_i64(x0).add(r0.scale_i64(x1 - x0));
                assert_eq!(a16_folded[i], exp, "round0_fold_a_i16 mismatch at {i}");
            }
            let mut b_folded_s = vec![Q64Ext::ZERO; n / 2];
            sumcheck_fold_q64_slice_avx512(&b_e, &mut b_folded_s, r0);
            assert_eq!(b_folded_s, vb_next, "sumcheck_fold_q64_slice mismatch");

            // 3c. Compact i8 IFMA Round-0 eval + fold + Bin1Proj256 i8 projection bit-exactness!
            let a8: Vec<i8> = (0..n)
                .map(|i| match i {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    2 => -64,
                    3 => 63,
                    4 => 0,
                    _ => ((prng.next_u64() % 256) as u8) as i8,
                })
                .collect();
            if super::has_avx512_ifma() {
                let (ig0, ig2) = sumcheck_round0_eval_i8_ifma_avx512(&a8, &b_e, 0, n / 2);
                let (mut eg0, mut eg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
                for i in 0..(n / 2) {
                    let x0 = a8[2 * i] as i64;
                    let x1 = a8[2 * i + 1] as i64;
                    eg0 = eg0.add(b_e[2 * i].scale_i64(x0));
                    let x2 = 2 * x1 - x0;
                    let b2 = b_e[2 * i + 1].add(b_e[2 * i + 1]).sub(b_e[2 * i]);
                    eg2 = eg2.add(b2.scale_i64(x2));
                }
                assert_eq!((ig0, ig2), (eg0, eg2), "round0 i8 IFMA eval mismatch");
            }
            let mut a8_folded = vec![Q64Ext::ZERO; n / 2];
            sumcheck_round0_fold_a_i8_avx512(&a8, &mut a8_folded, 0, r0);
            for i in 0..(n / 2) {
                let x0 = a8[2 * i] as i64;
                let x1 = a8[2 * i + 1] as i64;
                let exp = Q64Ext::from_i64(x0).add(r0.scale_i64(x1 - x0));
                assert_eq!(a8_folded[i], exp, "round0_fold_a_i8 mismatch at {i}");
            }
            {
                use crate::projections::bin1::Bin1Proj256;
                let proj = Bin1Proj256::from_seed_and_nonce([0x77u8; 32], 0, 513);
                let key = proj.stream_key();
                let blk0: Vec<i8> = (0..513)
                    .map(|i| match i {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        254 => i8::MIN,
                        255 => i8::MAX,
                        _ => ((prng.next_u64() & 0xFF) as u8) as i8,
                    })
                    .collect();
                let blk1: Vec<i8> = vec![i8::MIN; 513]; // worst-case TILE=255 magnitude check!
                let mut out_avx = [[0i64; 256]; 2];
                avx512_bin1_apply_blocks_i8(&key, 0, &[&blk0[..], &blk1[..]], &mut out_avx);
                let scalar_ref = |w: &[i8]| -> [i64; 256] {
                    let mut loc = [0i64; 256];
                    for (x, &vs) in w.iter().enumerate() {
                        let v = vs as i64;
                        let lut4 = [0i64, v, -v, 0];
                        let words = key.col_words(x);
                        for (wi, &word) in words.iter().enumerate() {
                            let mut wd = word;
                            for r in 0..32 {
                                loc[wi * 32 + r] += lut4[(wd & 3) as usize];
                                wd >>= 2;
                            }
                        }
                    }
                    loc
                };
                assert_eq!(
                    out_avx[0],
                    scalar_ref(&blk0),
                    "avx512_bin1_apply_blocks_i8 blk0 mismatch"
                );
                assert_eq!(
                    out_avx[1],
                    scalar_ref(&blk1),
                    "avx512_bin1_apply_blocks_i8 blk1 mismatch"
                );
            }

            // 4. Zero-NTT sparse one-hot leaf accumulator bit-exactness vs scalar u128!
            let lp = 32usize;
            let mut table = vec![[0u64; 2 * R128_D]; lp];
            for j in 0..lp {
                for i in 0..R128_D {
                    let v = if j == 0 && i < 8 {
                        edges_q[i]
                    } else {
                        prng.next_u64() % Q64_P
                    };
                    table[j][i] = if v == 0 { 0 } else { Q64_P - v };
                    table[j][R128_D + i] = v;
                }
            }
            let mut ops = Vec::with_capacity(lp * 8);
            for j in 0..lp {
                for _ in 0..8 {
                    let pos = (prng.next_u64() as usize) % R128_D;
                    ops.push((j as u16, (R128_D - pos) as u8));
                }
            }
            let mut got = [0u64; R128_D];
            q64_sparse_leaf_acc_avx512(&table, &ops, &mut got);
            let mut acc = [0u128; R128_D];
            for &(pidx, off) in &ops {
                for i in 0..R128_D {
                    acc[i] += table[pidx as usize][off as usize + i] as u128;
                }
            }
            for i in 0..R128_D {
                assert_eq!(
                    got[i],
                    crate::field::q64::q_reduce128(acc[i]),
                    "sparse_leaf_acc mismatch at {}",
                    i
                );
            }

            // 5. Q64Ext negacyclic conv-dot AVX-512 bit-exactness vs scalar!
            let mut pa = [Q64Ext::ZERO; R128_D];
            let mut pb = [Q64Ext::ZERO; R128_D];
            let mut pt = [Q64Ext::ZERO; R128_D];
            let mut b_ext_c0 = [0u64; 2 * R128_D];
            let mut b_ext_c1 = [0u64; 2 * R128_D];
            for i in 0..R128_D {
                pa[i] = Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                };
                pb[i] = Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                };
                pt[i] = Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                };
                let nb = pb[i].neg();
                b_ext_c0[i] = nb.c0;
                b_ext_c1[i] = nb.c1;
                b_ext_c0[R128_D + i] = pb[i].c0;
                b_ext_c1[R128_D + i] = pb[i].c1;
            }
            let got_dot = q64ext_negacyclic_conv_dot_avx512(&pa, &b_ext_c0, &b_ext_c1, &pt);
            let mut conv = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
            for s in 0..R128_D {
                let split = R128_D - s;
                for k in 0..split {
                    conv[k + s].add_mul(pa[s], pb[k]);
                }
                let neg_a = pa[s].neg();
                for k in split..R128_D {
                    conv[k - split].add_mul(neg_a, pb[k]);
                }
            }
            let mut exp_dot = crate::field::q64::Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                exp_dot.add_mul(conv[i].finalize(), pt[i]);
            }
            assert_eq!(
                got_dot,
                exp_dot.finalize(),
                "q64ext_negacyclic_conv_dot mismatch"
            );

            // 6. AVX-512IFMA 50-bit NTT, deferred MAC, and biased-32b `zs` accumulator bit-exactness!
            if super::has_avx512_ifma() {
                use crate::ring::ifma_ntt::{IfmaCrtNtt128, i64_small_to_ifma_p, reduce_ifma_acc};
                let ifma = IfmaCrtNtt128::new();
                for plan in &ifma.plans {
                    let mut a = [0u64; R128_D];
                    let mut b = [0u64; R128_D];
                    for i in 0..R128_D {
                        a[i] = prng.next_u64() % plan.p;
                        b[i] = prng.next_u64() % plan.p;
                    }
                    let mut fwd_avx = a;
                    let mut fwd_sca = a;
                    ifma_ntt128_fwd_avx512(&mut fwd_avx, plan);
                    plan.forward_scalar(&mut fwd_sca);
                    for i in 0..R128_D {
                        assert_eq!(
                            fwd_avx[i] % plan.p,
                            fwd_sca[i] % plan.p,
                            "ifma_ntt_fwd mismatch at {} for p={}",
                            i,
                            plan.p
                        );
                    }
                    let mut inv_avx = fwd_avx;
                    let mut inv_sca = fwd_sca;
                    ifma_ntt128_inv_avx512(&mut inv_avx, plan);
                    plan.inverse_scalar(&mut inv_sca);
                    assert_eq!(
                        inv_avx, a,
                        "ifma_ntt_inv roundtrip mismatch for p={}",
                        plan.p
                    );
                    assert_eq!(
                        inv_avx, inv_sca,
                        "ifma_ntt_inv vs scalar mismatch for p={}",
                        plan.p
                    );

                    let mut acc_lo = [0u64; R128_D];
                    let mut acc_hi = [0u64; R128_D];
                    let mut ref_acc = [0u128; R128_D];
                    let mut bh = b;
                    ifma_ntt128_fwd_avx512(&mut bh, plan);
                    let mut ah = a;
                    plan.forward_canonical(&mut ah);
                    for _ in 0..16 {
                        ifma_deferred_mac_128_avx512(&mut acc_lo, &mut acc_hi, &ah, &bh);
                        for i in 0..R128_D {
                            ref_acc[i] =
                                (ref_acc[i] + (ah[i] as u128) * (bh[i] as u128)) % (plan.p as u128);
                        }
                    }
                    for i in 0..R128_D {
                        assert_eq!(
                            reduce_ifma_acc(acc_lo[i], acc_hi[i], plan.p, plan.c),
                            ref_acc[i] as u64,
                            "ifma_deferred_mac mismatch at {}",
                            i
                        );
                    }

                    // Small i64 -> p conversion
                    let mut src_i64 = [0i64; R128_D];
                    for i in 0..R128_D {
                        src_i64[i] = (prng.next_u64() as i32) as i64;
                    }
                    src_i64[0] = i32::MIN as i64;
                    src_i64[1] = i32::MAX as i64;
                    src_i64[2] = 0;
                    src_i64[3] = -1;
                    let mut dst_avx = [0u64; R128_D];
                    let or_mag = ifma_i64_small_to_p_128_avx512(&src_i64, &mut dst_avx, plan.p);
                    assert!(((1u64 << 31)..(1u64 << 32)).contains(&or_mag));
                    for i in 0..R128_D {
                        assert_eq!(dst_avx[i], i64_small_to_ifma_p(src_i64[i], plan.p));
                    }
                }

                // Biased-32b Stage `zs` column accumulator over 2500 rows (tests 2048-row flush!)
                let r_i = 2500usize;
                let mut col = vec![0i64; r_i * R128_D];
                for i in 0..col.len() {
                    col[i] = (prng.next_u64() as i32) as i64;
                }
                col[0] = i32::MIN as i64;
                col[1] = i32::MAX as i64;
                col[2] = 0;
                col[3] = -1;
                let eq_poly: Vec<Q64Ext> = (0..r_i)
                    .map(|_| Q64Ext {
                        c0: prng.next_u64() % Q64_P,
                        c1: prng.next_u64() % Q64_P,
                    })
                    .collect();
                let mut got_zs = [Q64Ext::ZERO; R128_D];
                assert!(ifma_stage_zs_col_32b_avx512(
                    &col,
                    &eq_poly,
                    r_i,
                    &mut got_zs
                ));
                let mut exp_acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
                for rho in 0..r_i {
                    let e = eq_poly[rho];
                    for k in 0..R128_D {
                        exp_acc[k].add_scaled_i64(e, col[rho * R128_D + k]);
                    }
                }
                for k in 0..R128_D {
                    assert_eq!(
                        got_zs[k],
                        exp_acc[k].finalize(),
                        "ifma_stage_zs mismatch at {}",
                        k
                    );
                }
            }

            // 7. q64ext_axpy_slice_avx512 bit-exactness vs scalar
            let mut ax_acc = vec![Q64Ext::ZERO; 64];
            let mut ax_ref = vec![Q64Ext::ZERO; 64];
            let mut ax_x = vec![Q64Ext::ZERO; 64];
            for i in 0..64 {
                let a = Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                };
                let x = Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                };
                ax_acc[i] = a;
                ax_ref[i] = a;
                ax_x[i] = x;
            }
            let s = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
            q64ext_axpy_slice_avx512(&mut ax_acc, s, &ax_x);
            for i in 0..64 {
                ax_ref[i] = ax_ref[i].add(s.mul(ax_x[i]));
            }
            assert_eq!(ax_acc, ax_ref, "q64ext_axpy_slice_avx512 mismatch");

            // 8. Flat VAES-512 / AES-NI gen_poly / gen_poly_ext / gen_poly_ifma / gen_adj_ifma + stream comb bit-exactness!
            // Cross the 1024-element IFMA chunk boundary + include edge values (0, Q64_P-1)!
            let eq_stream: Vec<Q64Ext> = (0..1300)
                .map(|j| {
                    if j == 7 {
                        Q64Ext::ZERO
                    } else if j == 0 || j == 1023 || j == 1024 {
                        Q64Ext {
                            c0: Q64_P - 1,
                            c1: Q64_P - 1,
                        }
                    } else {
                        Q64Ext {
                            c0: prng.next_u64() % Q64_P,
                            c1: prng.next_u64() % Q64_P,
                        }
                    }
                })
                .collect();
            let row_k = 3usize;
            let j_start = 17usize;
            let ifma_test = crate::ring::ifma_ntt::IfmaCrtNtt128::new();
            let mut key_bytes = [0u8; 16];
            for b in &mut key_bytes {
                *b = (prng.next_u64() & 0xff) as u8;
            }
            let aes_key = crate::aes128::Aes128Key::new(key_bytes);
            let mut ref_poly = [0u64; R128_D];
            aes_key.gen_poly_q64_scalar(row_k, j_start, &mut ref_poly);

            if super::has_avx512_vaes() {
                let mut got_poly = [0u64; R128_D];
                let mut got_ext = [0u64; 2 * R128_D];
                q64_flat_gen_poly_vaes512(&aes_key.rk, row_k, j_start, &mut got_poly);
                q64_flat_gen_poly_ext_vaes512(&aes_key.rk, row_k, j_start, &mut got_ext);
                assert_eq!(got_poly, ref_poly, "q64_flat_gen_poly_vaes512 mismatch");
                for i in 0..R128_D {
                    assert_eq!(got_ext[R128_D + i], ref_poly[i]);
                    assert_eq!(
                        got_ext[i],
                        if ref_poly[i] == 0 {
                            0
                        } else {
                            Q64_P - ref_poly[i]
                        }
                    );
                }
                let mut got_comb = [Q64Ext::ZERO; R128_D];
                q64_flat_stream_comb_vaes512(
                    &aes_key.rk,
                    row_k,
                    j_start,
                    &eq_stream,
                    &mut got_comb,
                );
                let mut got_ifma_comb = [Q64Ext::ZERO; R128_D];
                if super::has_avx512_ifma_vaes() {
                    q64_flat_stream_comb_ifma_vaes512(
                        &aes_key.rk,
                        row_k,
                        j_start,
                        &eq_stream,
                        &mut got_ifma_comb,
                    );
                    let mut got_ifma_ntt = [[0u64; R128_D]; 3];
                    q64_flat_gen_poly_ifma_vaes512(
                        &aes_key.rk,
                        row_k,
                        j_start,
                        &ifma_test.plans,
                        3,
                        &mut got_ifma_ntt,
                    );
                    let mut got_adj_ntt = [[0u64; R128_D]; 3];
                    q64_flat_gen_adj_ifma_vaes512(
                        &aes_key.rk,
                        row_k,
                        j_start,
                        &ifma_test.plans,
                        &mut got_adj_ntt,
                    );
                    let adj_ref = crate::field::q64::negacyclic_adjoint_poly_q(&ref_poly);
                    for r in 0..3 {
                        let mut exp_p = [0u64; R128_D];
                        let mut exp_a = [0u64; R128_D];
                        for i in 0..R128_D {
                            exp_p[i] = crate::ring::ifma_ntt::centered_q64_to_ifma_p(
                                ref_poly[i],
                                ifma_test.plans[r].p,
                            );
                            exp_a[i] = crate::ring::ifma_ntt::centered_q64_to_ifma_p(
                                adj_ref[i],
                                ifma_test.plans[r].p,
                            );
                        }
                        ifma_ntt128_fwd_avx512(&mut exp_p, &ifma_test.plans[r]);
                        ifma_ntt128_fwd_avx512(&mut exp_a, &ifma_test.plans[r]);
                        assert_eq!(
                            got_ifma_ntt[r], exp_p,
                            "q64_flat_gen_poly_ifma mismatch r={r}"
                        );
                        assert_eq!(
                            got_adj_ntt[r], exp_a,
                            "q64_flat_gen_adj_ifma mismatch r={r}"
                        );
                    }
                }
                let mut ref_acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
                let mut tmp_p = [0u64; R128_D];
                for (dj, &ej) in eq_stream.iter().enumerate() {
                    aes_key.gen_poly_q64_scalar(row_k, j_start + dj, &mut tmp_p);
                    for i in 0..R128_D {
                        ref_acc[i].add_scaled_u64(ej, tmp_p[i]);
                    }
                }
                for i in 0..R128_D {
                    let exp = ref_acc[i].finalize();
                    assert_eq!(
                        got_comb[i], exp,
                        "q64_flat_stream_comb_vaes512 mismatch at {i}"
                    );
                    if super::has_avx512_ifma_vaes() {
                        assert_eq!(
                            got_ifma_comb[i], exp,
                            "q64_flat_stream_comb_ifma_vaes512 mismatch at {i}"
                        );
                    }
                }
            }
            if std::arch::is_x86_feature_detected!("aes") {
                let mut got_aesni = [0u64; R128_D];
                q64_flat_gen_poly_aesni(&aes_key.rk, row_k, j_start, &mut got_aesni);
                assert_eq!(got_aesni, ref_poly, "q64_flat_gen_poly_aesni mismatch");
            }
        }
    }

    #[test]
    fn test_avx512_bin1_falcon_dot_and_shake256x8_bit_exact() {
        if !has_avx512_q64() {
            return;
        }
        let mut prng = FastPrng::from_seed(&[0xB7u8; 32], 99);
        // 1. Shake256 x8 vs scalar Shake256 across non-multiple-of-rate length (400 B)
        let bufs: [Vec<u8>; 8] = std::array::from_fn(|k| {
            (0..400)
                .map(|i| ((prng.next_u64() as usize + k + i) & 0xFF) as u8)
                .collect()
        });
        let refs: [&[u8]; 8] = std::array::from_fn(|k| bufs[k].as_slice());
        let d8 = unsafe { shake256_x8_32(refs) };
        for k in 0..8 {
            let mut sh = crate::transcript::Shake256::new();
            sh.absorb(&bufs[k]);
            let mut exp = [0u8; 32];
            sh.squeeze(&mut exp);
            assert_eq!(d8[k], exp, "shake256_x8 lane {k} mismatch");
        }
        // 1b. Multi-block shake256_x8_squeeze vs scalar Shake256 (73 B in -> 1000 B out)
        let in73: [[u8; 73]; 8] = std::array::from_fn(|k| {
            std::array::from_fn(|i| ((prng.next_u64() as usize + 7 * k + i) & 0xFF) as u8)
        });
        let in73_refs: [&[u8]; 8] = std::array::from_fn(|k| in73[k].as_slice());
        let mut out_vecs: [Vec<u8>; 8] = std::array::from_fn(|_| vec![0u8; 1000]);
        {
            let [o0, o1, o2, o3, o4, o5, o6, o7] = &mut out_vecs;
            let mut out_refs: [&mut [u8]; 8] = [
                o0.as_mut_slice(),
                o1.as_mut_slice(),
                o2.as_mut_slice(),
                o3.as_mut_slice(),
                o4.as_mut_slice(),
                o5.as_mut_slice(),
                o6.as_mut_slice(),
                o7.as_mut_slice(),
            ];
            unsafe { shake256_x8_squeeze(in73_refs, &mut out_refs) };
        }
        for k in 0..8 {
            let mut sh = crate::transcript::Shake256::new();
            sh.absorb(&in73[k]);
            let mut exp = vec![0u8; 1000];
            sh.squeeze(&mut exp);
            assert_eq!(out_vecs[k], exp, "shake256_x8_squeeze lane {k} mismatch");
        }

        // 2. Avx512FalconDotPlan vs exact scalar dot
        if super::has_avx512_ifma() {
            let u: [Q64Ext; 512] = std::array::from_fn(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            });
            let row: [i16; 512] =
                std::array::from_fn(|_| ((prng.next_u64() % 12289) as i16) - 6144);
            let plan = Avx512FalconDotPlan::new(&u);
            let got = unsafe { plan.dot_i16_avx512_ifma(&row) };
            let mut acc = crate::field::q64::Q64ExtAcc::ZERO;
            for b in 0..512 {
                acc.add_scaled_i64(u[b], row[b] as i64);
            }
            assert_eq!(got, acc.finalize(), "Avx512FalconDotPlan mismatch");
        }

        // 3. avx512_bin1_apply_blocks across all 3 magnitude paths (i16 <= 128, i32 <= 8e6, arbitrary i64)
        let mut seed_b = [0u8; 32];
        for b in &mut seed_b {
            *b = (prng.next_u64() & 0xFF) as u8;
        }
        let key = crate::projections::bin1::Bin1StreamKey::new(seed_b, 19);
        let len = 600usize; // spans >2 TILE=255 chunks!
        let start = 37usize;
        let b_small: Vec<i64> = (0..len)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let b_med: Vec<i64> = (0..len)
            .map(|_| ((prng.next_u64() % 1_000_001) as i64) - 500_000)
            .collect();
        let b_big: Vec<i64> = (0..len)
            .map(|_| ((prng.next_u64() % 1_000_000_000_000) as i64) - 500_000_000_000)
            .collect();
        let blocks = [b_small.as_slice(), b_med.as_slice(), b_big.as_slice()];
        let mut got_b = [[0i64; 256]; 3];
        unsafe { avx512_bin1_apply_blocks(&key, start, &blocks, &mut got_b) };
        for (bi, sl) in blocks.iter().enumerate() {
            let mut exp = [0i64; 256];
            for (j, &v) in sl.iter().enumerate() {
                if v == 0 {
                    continue;
                }
                let x = start + j;
                let lut = [0i64, v, -v, 0i64];
                let words = key.col_words(x);
                for (wi, &word) in words.iter().enumerate() {
                    let mut wd = word;
                    for r in 0..32 {
                        exp[wi * 32 + r] += lut[(wd & 3) as usize];
                        wd >>= 2;
                    }
                }
            }
            assert_eq!(
                got_b[bi], exp,
                "avx512_bin1_apply_blocks mismatch on block {bi}"
            );
        }

        // 3b. Direct VAES-512 & AES-NI parity for Aes256Key stream & Bin1 word-pair generators!
        {
            let aes256 = crate::aes256::Aes256Key::new(seed_b);
            let hi = crate::aes256::Aes256Key::bin1_hi(19);
            if super::has_avx512_vaes() {
                let mut v_stream = vec![0u64; 73];
                let mut s_stream = vec![0u64; 73];
                unsafe {
                    aes256_fill_stream_u64_vaes512(&aes256.rk, hi, u64::MAX - 5, &mut v_stream);
                }
                aes256.fill_stream_u64_scalar(hi, u64::MAX - 5, &mut s_stream);
                assert_eq!(
                    v_stream, s_stream,
                    "aes256_fill_stream_u64_vaes512 mismatch"
                );

                let mut v0 = vec![0u64; 53];
                let mut v1 = vec![0u64; 53];
                let mut s0 = vec![0u64; 53];
                let mut s1 = vec![0u64; 53];
                unsafe {
                    aes256_fill_bin1_word_pair_vaes512(&aes256.rk, hi, 2, 17, 53, &mut v0, &mut v1);
                }
                aes256.fill_bin1_word_pair_scalar(19, 2, 17, 53, &mut s0, &mut s1);
                assert_eq!(v0, s0, "aes256_fill_bin1_word_pair_vaes512 wds0 mismatch");
                assert_eq!(v1, s1, "aes256_fill_bin1_word_pair_vaes512 wds1 mismatch");
            }
            if std::arch::is_x86_feature_detected!("aes") {
                let mut a_stream = vec![0u64; 73];
                let mut s_stream = vec![0u64; 73];
                unsafe {
                    aes256_fill_stream_u64_aesni(&aes256.rk, hi, u64::MAX - 5, &mut a_stream);
                }
                aes256.fill_stream_u64_scalar(hi, u64::MAX - 5, &mut s_stream);
                assert_eq!(a_stream, s_stream, "aes256_fill_stream_u64_aesni mismatch");

                let mut a0 = vec![0u64; 53];
                let mut a1 = vec![0u64; 53];
                let mut s0 = vec![0u64; 53];
                let mut s1 = vec![0u64; 53];
                unsafe {
                    aes256_fill_bin1_word_pair_aesni(&aes256.rk, hi, 2, 17, 53, &mut a0, &mut a1);
                }
                aes256.fill_bin1_word_pair_scalar(19, 2, 17, 53, &mut s0, &mut s1);
                assert_eq!(a0, s0, "aes256_fill_bin1_word_pair_aesni wds0 mismatch");
                assert_eq!(a1, s1, "aes256_fill_bin1_word_pair_aesni wds1 mismatch");
            }
        }

        // 4. avx512_q32ext8_sc_eval, avx512_q32ext8_sc_fold_slice, and avx512_q32ext8_eval_row_slots
        use crate::ring::r64_q32::{Q32_P, Q32Ext8};
        let n_k0 = 64usize;
        let ak0: Vec<Q32Ext8> = (0..n_k0)
            .map(|_| Q32Ext8 {
                c: std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P),
            })
            .collect();
        let bk0: Vec<Q32Ext8> = (0..n_k0)
            .map(|_| Q32Ext8 {
                c: std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P),
            })
            .collect();
        let (vg0, vg2) = unsafe { avx512_q32ext8_sc_eval(&ak0, &bk0, 0, n_k0 / 2) };
        let (mut sg0, mut sg2) = (Q32Ext8::ZERO, Q32Ext8::ZERO);
        for j in 0..(n_k0 / 2) {
            let a0 = ak0[2 * j];
            let a1 = ak0[2 * j + 1];
            let b0 = bk0[2 * j];
            let b1 = bk0[2 * j + 1];
            sg0 = sg0.add(a0.mul(b0));
            sg2 = sg2.add(a1.add(a1).sub(a0).mul(b1.add(b1).sub(b0)));
        }
        assert_eq!((vg0, vg2), (sg0, sg2), "avx512_q32ext8_sc_eval mismatch");

        let rk0 = Q32Ext8 {
            c: std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P),
        };
        let mut fk0 = vec![Q32Ext8::ZERO; n_k0 / 2];
        unsafe { avx512_q32ext8_sc_fold_slice(&ak0, &mut fk0, 0, rk0) };
        for j in 0..(n_k0 / 2) {
            assert_eq!(
                fk0[j],
                ak0[2 * j].add(rk0.mul(ak0[2 * j + 1].sub(ak0[2 * j]))),
                "avx512_q32ext8_sc_fold_slice mismatch at {j}"
            );
        }

        let mut a_row_soa = vec![Q32Ext8::ZERO; 8 * n_k0];
        for j in 0..n_k0 {
            for s in 0..8 {
                a_row_soa[s * n_k0 + j] = Q32Ext8 {
                    c: std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P),
                };
            }
        }
        let got_slots = unsafe { avx512_q32ext8_eval_row_slots_soa(&ak0, &a_row_soa, n_k0) };
        let got_slots_ifma = if super::has_avx512_ifma() {
            Some(unsafe { avx512_ifma_q32ext8_eval_row_slots_soa(&ak0, &a_row_soa, n_k0) })
        } else {
            None
        };
        for s in 0..8 {
            let mut exp = Q32Ext8::ZERO;
            for j in 0..n_k0 {
                exp = exp.add(ak0[j].mul(a_row_soa[s * n_k0 + j]));
            }
            assert_eq!(
                got_slots[s], exp,
                "avx512_q32ext8_eval_row_slots_soa mismatch at slot {s}"
            );
            if let Some(gi) = got_slots_ifma {
                assert_eq!(
                    gi[s], exp,
                    "avx512_ifma_q32ext8_eval_row_slots_soa mismatch at slot {s}"
                );
            }
        }

        // 4b. avx512_acc_q32_ext8_poly (including i64::MIN/MAX/negative edges) + q32_slot_dot_row
        {
            use crate::ring::r64_q32::{PartialNtt64Q32, Q32_P64, SlotAcc64Q32, q32_from_i64};
            let mut vals = [[0i64; 4]; 64];
            for t in 0..64 {
                for b in 0..4 {
                    vals[t][b] = prng.next_u64() as i64;
                }
            }
            vals[0] = [0, 1, -1, i64::MIN];
            vals[1] = [i64::MAX, -(Q32_P64 as i64), Q32_P64 as i64, -(1i64 << 40)];
            let eqp: [u32; 8] = std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P);
            let mut acc_avx = [[[0u64; 8]; 4]; 64];
            unsafe { avx512_acc_q32_ext8_poly(&vals, 64, eqp, &mut acc_avx) };
            for t in 0..64 {
                for b in 0..4 {
                    let vb = q32_from_i64(vals[t][b]) as u64;
                    for l in 0..8 {
                        let got = (acc_avx[t][b][l] % Q32_P64) as u32;
                        let exp = ((vb * (eqp[l] as u64)) % Q32_P64) as u32;
                        assert_eq!(
                            got, exp,
                            "avx512_acc_q32_ext8_poly mismatch at t={t},b={b},l={l}"
                        );
                    }
                }
            }

            let ntt32 = PartialNtt64Q32::new();
            let a_slot_rows: Vec<[u32; 64]> = (0..70)
                .map(|_| std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P))
                .collect();
            let w_slot_rows: Vec<[u32; 64]> = (0..70)
                .map(|_| std::array::from_fn(|_| (prng.next_u64() as u32) % Q32_P))
                .collect();
            let mut ref_acc = SlotAcc64Q32::default();
            for j in 0..70 {
                ref_acc.mac(&a_slot_rows[j], &w_slot_rows[j]);
            }
            let exp_dot = ref_acc.finish(&ntt32);
            let got_dot =
                unsafe { avx512_q32_slot_dot_row(&a_slot_rows, &w_slot_rows, &ntt32.slot_roots) };
            assert_eq!(got_dot, exp_dot, "avx512_q32_slot_dot_row mismatch");
            if super::has_avx512_ifma() {
                let got_ifma_dot = unsafe {
                    avx512_ifma_q32_slot_dot_row(&a_slot_rows, &w_slot_rows, &ntt32.slot_roots)
                };
                assert_eq!(
                    got_ifma_dot, exp_dot,
                    "avx512_ifma_q32_slot_dot_row mismatch"
                );
            }
        }

        // 4c. q64_flat_stream_comb_ifma_masked_vaes512 & Wave-3 IFMA reduce/CRT/stage-zs kernels
        {
            let stride = 64usize;
            let active = 48usize;
            let n_groups = 30usize; // crosses 1024-element chunk (30 * 48 = 1440)!
            let eq_m: Vec<Q64Ext> = (0..(n_groups + 5) * stride)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let aes_m = crate::aes128::Aes128Key::new([0x3Cu8; 16]);
            if super::has_avx512_ifma_vaes() {
                let mut got_m = [Q64Ext::ZERO; R128_D];
                unsafe {
                    q64_flat_stream_comb_ifma_masked_vaes512(
                        &aes_m.rk, 2, 3, n_groups, active, stride, &eq_m, &mut got_m,
                    );
                }
                let mut exp_m = [Q64Ext::ZERO; R128_D];
                let mut tmp = [Q64Ext::ZERO; R128_D];
                for g in 3..(3 + n_groups) {
                    let j_lo = g * stride;
                    unsafe {
                        q64_flat_stream_comb_ifma_vaes512(
                            &aes_m.rk,
                            2,
                            j_lo,
                            &eq_m[j_lo..j_lo + active],
                            &mut tmp,
                        );
                    }
                    for i in 0..R128_D {
                        exp_m[i] = exp_m[i].add(tmp[i]);
                    }
                }
                assert_eq!(
                    got_m, exp_m,
                    "q64_flat_stream_comb_ifma_masked_vaes512 mismatch"
                );
            }

            if super::has_avx512_ifma() {
                use crate::ring::ifma_ntt::{
                    IFMA_CS, IFMA_P0, IFMA_P1, IFMA_P2, crt_ifma2_to_q, crt_ifma3_to_q,
                    reduce_ifma_acc,
                };
                // Edge-case test of vectorized ifma_reduce_acc_store_128 + crt2 + crt3
                let mut lo = [0u64; R128_D];
                let mut hi = [0u64; R128_D];
                lo[0] = u64::MAX;
                hi[0] = (1u64 << 62) - 1;
                lo[1] = 0;
                hi[1] = 0;
                for i in 2..R128_D {
                    lo[i] = prng.next_u64();
                    hi[i] = prng.next_u64() & ((1u64 << 62) - 1);
                }
                for r in 0..3 {
                    let p = [IFMA_P0, IFMA_P1, IFMA_P2][r];
                    let c = IFMA_CS[r];
                    let mut got_red = [0u64; R128_D];
                    unsafe { ifma_reduce_acc_store_128_avx512(&lo, &hi, &mut got_red, p, c) };
                    for i in 0..R128_D {
                        assert_eq!(
                            got_red[i],
                            reduce_ifma_acc(lo[i], hi[i], p, c),
                            "ifma_reduce_acc_store_128 mismatch r={r} i={i}"
                        );
                    }
                }
                let r0: [u64; R128_D] = std::array::from_fn(|i| match i {
                    0 => 0,
                    1 => IFMA_P0 - 1,
                    2 => IFMA_P1,
                    _ => prng.next_u64() % IFMA_P0,
                });
                let r1: [u64; R128_D] = std::array::from_fn(|i| match i {
                    0 => 0,
                    1 => IFMA_P1 - 1,
                    2 => 0,
                    _ => prng.next_u64() % IFMA_P1,
                });
                let r2: [u64; R128_D] = std::array::from_fn(|i| match i {
                    0 => 0,
                    1 => IFMA_P2 - 1,
                    2 => (IFMA_P2 - 1) / 2,
                    _ => prng.next_u64() % IFMA_P2,
                });
                let mut got_c2 = [0u64; R128_D];
                let mut got_c3 = [0u64; R128_D];
                let mut got_c3_ext = [Q64Ext::ZERO; R128_D];
                let c0_arr = [r0, r1, r2];
                let c1_arr = [r2, r0, r1];
                unsafe {
                    ifma_crt2_to_q_128_avx512(&r0, &r1, &mut got_c2);
                    ifma_crt3_to_q_128_avx512(&r0, &r1, &r2, &mut got_c3);
                    ifma_crt3_to_q64ext_128_avx512(&c0_arr, &c1_arr, &mut got_c3_ext);
                }
                for i in 0..R128_D {
                    assert_eq!(got_c2[i], crt_ifma2_to_q(r0[i], r1[i]), "crt2 mismatch {i}");
                    assert_eq!(
                        got_c3[i],
                        crt_ifma3_to_q(r0[i], r1[i], r2[i]),
                        "crt3 mismatch {i}"
                    );
                    assert_eq!(
                        got_c3_ext[i],
                        Q64Ext {
                            c0: crt_ifma3_to_q(c0_arr[0][i], c0_arr[1][i], c0_arr[2][i]),
                            c1: crt_ifma3_to_q(c1_arr[0][i], c1_arr[1][i], c1_arr[2][i]),
                        },
                        "crt3_ext mismatch {i}"
                    );
                }

                // Register-tiled ifma_accum_subtile_avx512 (both 2-col and 1-col paths!)
                let ifma_sub = crate::ring::ifma_ntt::IfmaCrtNtt128::new();
                let plan_s = &ifma_sub.plans[0];
                let sub_cnt = 13usize;
                let kappa_s = 5usize;
                let a_plane: Vec<[u64; R128_D]> = (0..sub_cnt * kappa_s)
                    .map(|_| std::array::from_fn(|_| prng.next_u64() % plan_s.p))
                    .collect();
                let x_buf: Vec<[[u64; R128_D]; 2]> = (0..sub_cnt)
                    .map(|_| {
                        [
                            std::array::from_fn(|_| prng.next_u64() % (2 * plan_s.p)),
                            std::array::from_fn(|_| prng.next_u64() % (2 * plan_s.p)),
                        ]
                    })
                    .collect();
                let x_nz: Vec<[bool; 2]> = (0..sub_cnt).map(|j| [j % 3 != 0, j % 4 != 1]).collect();
                let mut acc0_got = vec![[0u64; R128_D]; kappa_s];
                let mut acc1_got = vec![[0u64; R128_D]; kappa_s];
                let mut acc_single_got = vec![[0u64; R128_D]; kappa_s];
                for k in 0..kappa_s {
                    for i in 0..R128_D {
                        let init = prng.next_u64() % plan_s.p;
                        acc0_got[k][i] = init;
                        acc_single_got[k][i] = init;
                        acc1_got[k][i] = prng.next_u64() % plan_s.p;
                    }
                }
                let mut acc0_exp = acc0_got.clone();
                let mut acc1_exp = acc1_got.clone();
                for k in 0..kappa_s {
                    for i in 0..R128_D {
                        let mut s0 = acc0_exp[k][i] as u128;
                        let mut s1 = acc1_exp[k][i] as u128;
                        for sdj in 0..sub_cnt {
                            let av = a_plane[sdj * kappa_s + k][i] as u128;
                            if x_nz[sdj][0] {
                                s0 += av * (x_buf[sdj][0][i] as u128);
                            }
                            if x_nz[sdj][1] {
                                s1 += av * (x_buf[sdj][1][i] as u128);
                            }
                        }
                        acc0_exp[k][i] = (s0 % (plan_s.p as u128)) as u64;
                        acc1_exp[k][i] = (s1 % (plan_s.p as u128)) as u64;
                    }
                }
                unsafe {
                    ifma_accum_subtile_avx512(
                        &a_plane,
                        &x_buf,
                        &x_nz,
                        sub_cnt,
                        kappa_s,
                        plan_s,
                        &mut acc0_got,
                        Some(&mut acc1_got),
                    );
                    ifma_accum_subtile_avx512(
                        &a_plane,
                        &x_buf,
                        &x_nz,
                        sub_cnt,
                        kappa_s,
                        plan_s,
                        &mut acc_single_got,
                        None,
                    );
                }
                assert_eq!(acc0_got, acc0_exp, "ifma_accum_subtile 2-col col0 mismatch");
                assert_eq!(acc1_got, acc1_exp, "ifma_accum_subtile 2-col col1 mismatch");
                assert_eq!(
                    acc_single_got, acc0_exp,
                    "ifma_accum_subtile 1-col mismatch"
                );

                // Fused i32_b16 converter + i16 + i8 converters + stage_zs_col_{i32_b16,i16,i8}
                let r_rows = 20usize;
                let mut col_i32: Vec<i32> = (0..r_rows * R128_D)
                    .map(|_| prng.next_u64() as i32)
                    .collect();
                col_i32[0] = i32::MIN;
                col_i32[1] = i32::MAX;
                col_i32[2] = -32768;
                col_i32[3] = 32767;
                let eq_r: Vec<Q64Ext> = (0..r_rows)
                    .map(|_| Q64Ext {
                        c0: prng.next_u64() % Q64_P,
                        c1: prng.next_u64() % Q64_P,
                    })
                    .collect();
                let mut d0_p = [0u64; R128_D];
                let mut d1_p = [0u64; R128_D];
                unsafe {
                    ifma_i32_b16_to_p_128_avx512(&col_i32[..R128_D], &mut d0_p, &mut d1_p, IFMA_P0);
                }
                for i in 0..R128_D {
                    let rem = col_i32[i] as i64;
                    let d0 = (rem as u16) as i16 as i64;
                    let d1 = (rem - d0) >> 16;
                    assert_eq!(
                        d0_p[i],
                        crate::ring::ifma_ntt::i64_small_to_ifma_p(d0, IFMA_P0)
                    );
                    assert_eq!(
                        d1_p[i],
                        crate::ring::ifma_ntt::i64_small_to_ifma_p(d1, IFMA_P0)
                    );
                }
                let mut z0_got = [Q64Ext::ZERO; R128_D];
                let mut z1_got = [Q64Ext::ZERO; R128_D];
                unsafe {
                    ifma_stage_zs_col_i32_b16_avx512(
                        &col_i32,
                        &eq_r,
                        r_rows,
                        &mut z0_got,
                        &mut z1_got,
                    );
                }
                for k in 0..R128_D {
                    let mut e0 = crate::field::q64::Q64ExtAcc::ZERO;
                    let mut e1 = crate::field::q64::Q64ExtAcc::ZERO;
                    for rho in 0..r_rows {
                        let rem = col_i32[rho * R128_D + k] as i64;
                        let d0 = (rem as u16) as i16 as i64;
                        let d1 = (rem - d0) >> 16;
                        e0.add_scaled_i64(eq_r[rho], d0);
                        e1.add_scaled_i64(eq_r[rho], d1);
                    }
                    assert_eq!(z0_got[k], e0.finalize(), "zs_i32_b16 z0 mismatch {k}");
                    assert_eq!(z1_got[k], e1.finalize(), "zs_i32_b16 z1 mismatch {k}");
                }
                let col_i16: Vec<i16> = (0..r_rows * R128_D)
                    .map(|_| prng.next_u64() as i16)
                    .collect();
                let mut d16_p = [0u64; R128_D];
                unsafe { ifma_i16_to_p_128_avx512(&col_i16[..R128_D], &mut d16_p, IFMA_P0) };
                for i in 0..R128_D {
                    assert_eq!(
                        d16_p[i],
                        crate::ring::ifma_ntt::i64_small_to_ifma_p(col_i16[i] as i64, IFMA_P0)
                    );
                }
                let mut z16_got = [Q64Ext::ZERO; R128_D];
                unsafe { ifma_stage_zs_col_i16_avx512(&col_i16, &eq_r, r_rows, &mut z16_got) };
                for k in 0..R128_D {
                    let mut e = crate::field::q64::Q64ExtAcc::ZERO;
                    for rho in 0..r_rows {
                        e.add_scaled_i64(eq_r[rho], col_i16[rho * R128_D + k] as i64);
                    }
                    assert_eq!(z16_got[k], e.finalize(), "zs_i16 mismatch {k}");
                }
                let col_i8: Vec<i8> = (0..r_rows * R128_D)
                    .map(|_| prng.next_u64() as i8)
                    .collect();
                let mut d8_p = [0u64; R128_D];
                unsafe { ifma_i8_to_p_128_avx512(&col_i8[..R128_D], &mut d8_p, IFMA_P0) };
                for i in 0..R128_D {
                    assert_eq!(
                        d8_p[i],
                        crate::ring::ifma_ntt::i64_small_to_ifma_p(col_i8[i] as i64, IFMA_P0)
                    );
                }
                let mut z8_got = [Q64Ext::ZERO; R128_D];
                unsafe { ifma_stage_zs_col_i8_avx512(&col_i8, &eq_r, r_rows, &mut z8_got) };
                for k in 0..R128_D {
                    let mut e = crate::field::q64::Q64ExtAcc::ZERO;
                    for rho in 0..r_rows {
                        e.add_scaled_i64(eq_r[rho], col_i8[rho * R128_D + k] as i64);
                    }
                    assert_eq!(z8_got[k], e.finalize(), "zs_i8 mismatch {k}");
                }
            }

            let s_q = Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            };
            let src0: [u64; 64] = std::array::from_fn(|_| prng.next_u64() % Q64_P);
            let src1: [u64; 64] = std::array::from_fn(|_| prng.next_u64() % Q64_P);
            let mut dst0 = [0u64; 64];
            let mut dst1 = [0u64; 64];
            unsafe { q64ext_mul_scalar_64_avx512(s_q, &src0, &src1, &mut dst0, &mut dst1) };
            for t in 0..64 {
                let exp = s_q.mul(Q64Ext {
                    c0: src0[t],
                    c1: src1[t],
                });
                assert_eq!(
                    (dst0[t], dst1[t]),
                    (exp.c0, exp.c1),
                    "q64ext_mul_scalar_64 mismatch at {t}"
                );
            }
        }

        // 5. Peregrine AVX-512 MSB-fold + Round-0/Round-k eval bit-exactness!
        let rand_q = |p: &mut FastPrng| Q64Ext {
            c0: p.next_u64() % Q64_P,
            c1: p.next_u64() % Q64_P,
        };
        let s1_0i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
            .collect();
        let s1_1i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
            .collect();
        let s2_0i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
            .collect();
        let s2_1i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
            .collect();
        let k_0i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 2001) as i64) - 1000)
            .collect();
        let k_1i: Vec<i64> = (0..512)
            .map(|_| ((prng.next_u64() % 2001) as i64) - 1000)
            .collect();
        let ht0: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let ht1: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let eqc: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let (gn0, gn2, gn3, gr0, gr2, gr3) = unsafe {
            peregrine_round0_sig_eval_avx512(
                &s1_0i, &s1_1i, &s2_0i, &s2_1i, &k_0i, &k_1i, &ht0, &ht1, &eqc, 12289,
            )
        };
        let (mut en0, mut en2, mut en3) = (0i128, 0i128, 0i128);
        let (mut er0, mut er2, mut er3) = (
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
        );
        for j in 0..512 {
            let (u0, u1) = (s1_0i[j], s1_1i[j]);
            let (u2, u3) = (2 * u1 - u0, 3 * u1 - 2 * u0);
            let (v0, v1) = (s2_0i[j], s2_1i[j]);
            let (v2, v3) = (2 * v1 - v0, 3 * v1 - 2 * v0);
            en0 += (u0 * u0 + v0 * v0) as i128;
            en2 += (u2 * u2 + v2 * v2) as i128;
            en3 += (u3 * u3 + v3 * v3) as i128;
            let (kv0, kv1) = (k_0i[j], k_1i[j]);
            let (kv2, kv3) = (2 * kv1 - kv0, 3 * kv1 - 2 * kv0);
            er0.add_scaled_i64(eqc[j], u0 - 12289 * kv0);
            er2.add_scaled_i64(eqc[j], u2 - 12289 * kv2);
            er3.add_scaled_i64(eqc[j], u3 - 12289 * kv3);
            let dh = ht1[j].sub(ht0[j]);
            let h2 = ht1[j].add(dh);
            let h3 = h2.add(dh);
            er0.add_scaled_i64(ht0[j], v0);
            er2.add_scaled_i64(h2, v2);
            er3.add_scaled_i64(h3, v3);
        }
        assert_eq!(
            (gn0, gn2, gn3),
            (en0, en2, en3),
            "peregrine_round0_sig_eval norm mismatch"
        );
        assert_eq!(
            (gr0, gr2, gr3),
            (er0.finalize(), er2.finalize(), er3.finalize()),
            "peregrine_round0_sig_eval ring mismatch"
        );

        let r_f = rand_q(&mut prng);
        let mut s1_f = vec![Q64Ext::ZERO; 512];
        unsafe { q64ext_msb_fold_i64_avx512(&s1_0i, &s1_1i, &mut s1_f, r_f) };
        for j in 0..512 {
            let exp = Q64Ext::from_i64(s1_0i[j]).add(r_f.scale_i64(s1_1i[j] - s1_0i[j]));
            assert_eq!(s1_f[j], exp, "q64ext_msb_fold_i64 mismatch at {j}");
        }
        let mut ht_f = ht0.clone();
        unsafe { q64ext_msb_fold_in_place_avx512(&mut ht_f, &ht1, r_f) };
        for j in 0..512 {
            assert_eq!(
                ht_f[j],
                ht0[j].add(r_f.mul(ht1[j].sub(ht0[j]))),
                "q64ext_msb_fold_in_place mismatch at {j}"
            );
        }

        let s1_0q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let s1_1q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let s2_0q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let s2_1q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let k_0q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let k_1q: Vec<Q64Ext> = (0..512).map(|_| rand_q(&mut prng)).collect();
        let got_k = unsafe {
            peregrine_roundk_sig_eval_avx512(
                &s1_0q, &s1_1q, &s2_0q, &s2_1q, &k_0q, &k_1q, &ht0, &ht1, &eqc, 12289,
            )
        };
        let (mut kn0, mut kn2, mut kn3, mut kr0, mut kr2, mut kr3) = (
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
            crate::field::q64::Q64ExtAcc::ZERO,
        );
        for j in 0..512 {
            let du = s1_1q[j].sub(s1_0q[j]);
            let u2 = s1_1q[j].add(du);
            let u3 = u2.add(du);
            let dv = s2_1q[j].sub(s2_0q[j]);
            let v2 = s2_1q[j].add(dv);
            let v3 = v2.add(dv);
            kn0.add_mul(s1_0q[j], s1_0q[j]);
            kn0.add_mul(s2_0q[j], s2_0q[j]);
            kn2.add_mul(u2, u2);
            kn2.add_mul(v2, v2);
            kn3.add_mul(u3, u3);
            kn3.add_mul(v3, v3);
            let dk = k_1q[j].sub(k_0q[j]);
            let k2 = k_1q[j].add(dk);
            let k3 = k2.add(dk);
            kr0.add_mul(eqc[j], s1_0q[j].sub(k_0q[j].scale_base(12289)));
            kr2.add_mul(eqc[j], u2.sub(k2.scale_base(12289)));
            kr3.add_mul(eqc[j], u3.sub(k3.scale_base(12289)));
            let dh = ht1[j].sub(ht0[j]);
            let h2 = ht1[j].add(dh);
            let h3 = h2.add(dh);
            kr0.add_mul(ht0[j], s2_0q[j]);
            kr2.add_mul(h2, v2);
            kr3.add_mul(h3, v3);
        }
        assert_eq!(
            got_k,
            (
                kn0.finalize(),
                kn2.finalize(),
                kn3.finalize(),
                kr0.finalize(),
                kr2.finalize(),
                kr3.finalize()
            ),
            "peregrine_roundk_sig_eval mismatch"
        );

        // 6. Step 7 Wave-3 kernels: fused GlNttPlan AVX-512 len=4/2/1 + unscaled inv,
        //    2-row batched VAES+IFMA flat stream comb, 4-row Falcon dot, i16 k-split PIOP!
        {
            use crate::field::goldilocks::{GlNttPlan, gl_mul};
            for &n in &[16usize, 64, 512] {
                let plan = GlNttPlan::new(n);
                let a: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
                let b: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
                let mut fa = a.clone();
                let mut fb = b.clone();
                plan.forward(&mut fa);
                plan.forward(&mut fb);
                let mut prod = vec![0u64; n];
                for i in 0..n {
                    prod[i] = gl_mul(gl_mul(fa[i], plan.n_inv), fb[i]);
                }
                plan.inverse_unscaled(&mut prod);
                let exp = plan.negacyclic_mul(&a, &b);
                assert_eq!(prod, exp, "GlNttPlan inverse_unscaled mismatch n={n}");
            }

            if super::has_avx512_ifma_vaes() {
                let aes = crate::aes128::Aes128Key::new([0x5Cu8; 16]);
                let mut eq_2r: Vec<Q64Ext> = (0..1031)
                    .map(|i| {
                        if i % 17 == 0 {
                            Q64Ext::ZERO
                        } else {
                            rand_q(&mut prng)
                        }
                    })
                    .collect();
                eq_2r[0] = Q64Ext::ZERO;
                let (mut g0, mut g1) = ([Q64Ext::ZERO; R128_D], [Q64Ext::ZERO; R128_D]);
                let (mut e0, mut e1) = ([Q64Ext::ZERO; R128_D], [Q64Ext::ZERO; R128_D]);
                unsafe {
                    q64_flat_stream_comb_ifma_2rows_vaes512(
                        &aes.rk, 1, 4, 7, &eq_2r, &mut g0, &mut g1,
                    );
                    q64_flat_stream_comb_ifma_vaes512(&aes.rk, 1, 7, &eq_2r, &mut e0);
                    q64_flat_stream_comb_ifma_vaes512(&aes.rk, 4, 7, &eq_2r, &mut e1);
                }
                assert_eq!(g0, e0, "2rows comb row0 mismatch");
                assert_eq!(g1, e1, "2rows comb row1 mismatch");
            }

            if super::has_avx512_ifma() {
                let u: [Q64Ext; 512] = std::array::from_fn(|_| rand_q(&mut prng));
                let rows4: [[i16; 512]; 4] = std::array::from_fn(|_| {
                    std::array::from_fn(|_| ((prng.next_u64() % 12289) as i16) - 6144)
                });
                let plan = Avx512FalconDotPlan::new(&u);
                let got4 = unsafe { plan.dot_i16_x4_avx512_ifma(&rows4) };
                for r in 0..4 {
                    let exp = unsafe { plan.dot_i16_avx512_ifma(&rows4[r]) };
                    assert_eq!(
                        got4[r], exp,
                        "Avx512FalconDotPlan dot_i16_x4 mismatch r={r}"
                    );
                }
            }

            let s1_0_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 11669) as i16) - 5834)
                .collect();
            let s1_1_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 11669) as i16) - 5834)
                .collect();
            let s2_0_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 11669) as i16) - 5834)
                .collect();
            let s2_1_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 11669) as i16) - 5834)
                .collect();
            let s1_0_w: Vec<i64> = s1_0_16.iter().map(|&v| v as i64).collect();
            let s1_1_w: Vec<i64> = s1_1_16.iter().map(|&v| v as i64).collect();
            let s2_0_w: Vec<i64> = s2_0_16.iter().map(|&v| v as i64).collect();
            let s2_1_w: Vec<i64> = s2_1_16.iter().map(|&v| v as i64).collect();

            // Test direct i16 Round-0 kernel including extreme i16::MIN/MAX edges!
            let mut k0_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 65535) as i64 - 32767) as i16)
                .collect();
            let mut k1_16: Vec<i16> = (0..512)
                .map(|_| ((prng.next_u64() % 65535) as i64 - 32767) as i16)
                .collect();
            k0_16[0] = i16::MIN;
            k1_16[0] = i16::MAX;
            k0_16[1] = i16::MAX;
            k1_16[1] = i16::MIN;
            k0_16[2] = 0;
            k1_16[2] = 0;
            let got_i16_r0 = unsafe {
                peregrine_round0_sig_eval_i16_avx512(
                    &s1_0_16, &s1_1_16, &s2_0_16, &s2_1_16, &k0_16, &k1_16, &ht0, &ht1, &eqc,
                )
            };
            let k0_16w: Vec<i64> = k0_16.iter().map(|&v| v as i64).collect();
            let k1_16w: Vec<i64> = k1_16.iter().map(|&v| v as i64).collect();
            let exp_i16_r0 = unsafe {
                peregrine_round0_sig_eval_avx512(
                    &s1_0_w, &s1_1_w, &s2_0_w, &s2_1_w, &k0_16w, &k1_16w, &ht0, &ht1, &eqc, 12289,
                )
            };
            assert_eq!(
                got_i16_r0, exp_i16_r0,
                "peregrine_round0_sig_eval_i16 mismatch"
            );

            let mut f_i16 = vec![Q64Ext::ZERO; 512];
            unsafe {
                q64ext_msb_fold_i16_avx512(&s1_0_16, &s1_1_16, &mut f_i16, r_f);
            }
            for j in 0..512 {
                assert_eq!(
                    f_i16[j],
                    Q64Ext::from_i64(s1_0_w[j]).add(r_f.scale_i64(s1_1_w[j] - s1_0_w[j])),
                    "q64ext_msb_fold_i16 mismatch at {j}"
                );
            }
        }
    }

    #[test]
    fn test_avx512_step6b_s648_ifma_vpclmul_and_abar_bit_exact() {
        use crate::field::f2_162::F2_162;
        use crate::field::q64::Q64ExtAcc;
        use crate::ring::ifma_ntt::ifma_p_to_centered_i64;
        use crate::ring::s648::{
            Challenge162Signed, IfmaNttPlan648, S648_D, S648_N81, S648_PRIMES, S648RnsNtt,
            has_avx512bw, mul_s648_schoolbook_i64, pack_4_f2_162_to_s648_bytes,
            unpack_s648_bytes_to_4_f2_162,
        };
        use crate::transcript::Transcript;

        let mut prng = FastPrng::from_seed(&[0xB6u8; 32], 606);

        // 1. 50-bit AVX-512IFMA 648-pt NTT & 6-limb exact trace-adjoint vs scalar
        if super::has_avx512_ifma() {
            let plan = IfmaNttPlan648::new_p0();
            let mut a16 = [0i16; S648_D];
            let mut b64 = [0i64; S648_D];
            let mut bu = [0u64; S648_D];
            for i in 0..S648_D {
                a16[i] = (((prng.next_u64() % 19_441) as i64) - 9720) as i16;
                b64[i] = ((prng.next_u64() % 17_497) as i64) - 8748;
                bu[i] = if b64[i] >= 0 {
                    b64[i] as u64
                } else {
                    (b64[i] + plan.p as i64) as u64
                };
            }
            let fa_sc = plan.forward_u64_scalar(&std::array::from_fn(|i| {
                let v = a16[i] as i64;
                if v >= 0 {
                    v as u64
                } else {
                    (v + plan.p as i64) as u64
                }
            }));
            let fb_sc = plan.forward_u64_scalar(&bu);
            let mut fa_avx = [[0u64; 8]; S648_N81];
            let mut fb_avx = [[0u64; 8]; S648_N81];
            unsafe {
                ifma_ntt648_fwd_i16_avx512(&a16, &plan, &mut fa_avx);
                ifma_ntt648_fwd_u64_avx512(&bu, &plan, &mut fb_avx);
            }
            for i in 0..S648_N81 {
                for l in 0..8 {
                    assert_eq!(fa_avx[i][l] % plan.p, fa_sc[i][l] % plan.p);
                    assert_eq!(fb_avx[i][l] % plan.p, fb_sc[i][l] % plan.p);
                }
            }
            let mut acc_lo = [[0u64; 8]; S648_N81];
            let mut acc_hi = [[0u64; 8]; S648_N81];
            let mut red = [[0u64; 8]; S648_N81];
            let mut prod_avx = [0u64; S648_D];
            unsafe {
                ifma_s648_mac_deferred_avx512(&mut acc_lo, &mut acc_hi, &fa_avx, &fb_avx);
                ifma_s648_reduce_acc_avx512(&acc_lo, &acc_hi, &plan, &mut red);
                ifma_ntt648_inv_u64_avx512(&red, &plan, &mut prod_avx);
            }
            let a64: [i64; S648_D] = std::array::from_fn(|i| a16[i] as i64);
            let prod_ref = mul_s648_schoolbook_i64(&a64, &b64);
            for i in 0..S648_D {
                assert_eq!(
                    ifma_p_to_centered_i64(prod_avx[i], plan.p),
                    prod_ref[i],
                    "ifma_ntt648 AVX-512 conv mismatch at {i}"
                );
            }

            // 6-limb exact trace-adjoint vs scalar
            let alphas: Vec<[Q64Ext; S648_D]> = (0..6)
                .map(|_| {
                    std::array::from_fn(|_| Q64Ext {
                        c0: prng.next_u64() % Q64_P,
                        c1: prng.next_u64() % Q64_P,
                    })
                })
                .collect();
            let a_polys: Vec<[i16; S648_D]> = (0..6)
                .map(|ch| {
                    let pl = S648_PRIMES[ch / 2] as i64;
                    std::array::from_fn(|_| {
                        (((prng.next_u64() % pl as u64) as i64) - pl / 2) as i16
                    })
                })
                .collect();
            let u_ntts: Vec<_> = alphas
                .iter()
                .map(|al| plan.transform_alpha_adjoint_6limbs(al))
                .collect();
            let a_refs: Vec<&[i16; S648_D]> = a_polys.iter().collect();
            let mut beta_avx = [Q64Ext::ZERO; S648_D];
            unsafe {
                ifma_s648_adjoint_row_q64_avx512(&plan, &u_ntts, &a_refs, &mut beta_avx);
            }
            let mut w = [0i64; S648_D];
            for v in &mut w {
                *v = ((prng.next_u64() % 16_001) as i64) - 8000;
            }
            let mut lhs = Q64Ext::ZERO;
            for i in 0..S648_D {
                lhs = lhs.add(beta_avx[i].scale_i64(w[i]));
            }
            let mut rhs = Q64Ext::ZERO;
            for ch in 0..6 {
                let a64c: [i64; S648_D] = std::array::from_fn(|i| a_polys[ch][i] as i64);
                let pr = mul_s648_schoolbook_i64(&a64c, &w);
                for i in 0..S648_D {
                    rhs = rhs.add(alphas[ch][i].scale_i64(pr[i]));
                }
            }
            assert_eq!(lhs, rhs, "ifma_s648_adjoint_row_q64_avx512 mismatch");

            // avx512_ifma_s648_a_bar_chunk over 300 rows (> RHO_TILE=256!)
            let r_s = 300usize;
            let a_rows: Vec<[i16; S648_D]> = (0..r_s * 2)
                .map(|_| {
                    std::array::from_fn(|_| (((prng.next_u64() % 19_441) as i64) - 9720) as i16)
                })
                .collect();
            let eq_r: Vec<Q64Ext> = (0..r_s)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let mut ab_avx = [Q64Ext::ZERO; S648_D];
            unsafe {
                avx512_ifma_s648_a_bar_chunk(&a_rows, &eq_r, 17, r_s, 2, 1, &mut ab_avx);
            }
            let mut ab_ref = [Q64ExtAcc::ZERO; S648_D];
            for rho in 17..r_s {
                for c in 0..S648_D {
                    ab_ref[c].add_scaled_i64(eq_r[rho], a_rows[rho * 2 + 1][c] as i64);
                }
            }
            for c in 0..S648_D {
                assert_eq!(ab_avx[c], ab_ref[c].finalize(), "a_bar mismatch at {c}");
            }
        }

        // 2. Deferred-carry + Crandall x256 adj_t_8cols_avx512 vs scalar (including Q64_P-1 edge!)
        if has_avx512_q64() {
            let mut aext: Vec<Q64Ext> = (0..2 * S648_D)
                .map(|i| {
                    if i < 16 {
                        Q64Ext {
                            c0: Q64_P - 1,
                            c1: Q64_P - 2,
                        }
                    } else {
                        Q64Ext {
                            c0: prng.next_u64() % Q64_P,
                            c1: prng.next_u64() % Q64_P,
                        }
                    }
                })
                .collect();
            aext[0] = Q64Ext {
                c0: Q64_P - 1,
                c1: 0,
            };
            let mut tr = Transcript::new(b"adj_t_test");
            let ms = 16usize;
            let cs = Challenge162Signed::sample_vec(&mut tr, b"c", ms);
            let pos: Vec<[u8; 40]> = cs.iter().map(|c| c.pos).collect();
            let sgn: Vec<[i8; 40]> = cs.iter().map(|c| c.sgn).collect();
            let mut got = vec![Q64Ext::ZERO; 8 * 2 * ms];
            unsafe { adj_t_8cols_avx512(&aext, 8, &pos, &sgn, &mut got, ms) };
            for dc in 0..8 {
                let c = 8 + dc;
                for j in 0..ms {
                    let mut acc = Q64ExtAcc::ZERO;
                    for t in 0..40 {
                        let k = pos[j][t] as usize;
                        let sg = if (k & 1) == 0 { sgn[j][t] } else { -sgn[j][t] };
                        let v = aext[(k << 2) + c];
                        if sg > 0 {
                            acc.add_assign(v);
                        } else {
                            acc.add_assign(v.neg());
                        }
                    }
                    let exp = acc.finalize();
                    let exp256 = exp.mul(Q64Ext::from_base(256));
                    assert_eq!(got[dc * 2 * ms + j], exp, "adj_t mismatch dc={dc} j={j}");
                    assert_eq!(
                        got[dc * 2 * ms + ms + j],
                        exp256,
                        "adj_t x256 mismatch dc={dc} j={j}"
                    );
                }
            }
        }

        // 3. 4-way vpclmulqdq s648_z1_col_packed_avx512 + 16-col RHO_TILE=8 commit + row-partitioned fold
        if has_avx512bw() {
            let r_s = 16usize;
            let m_s = 16usize;
            let mut pk = vec![[0u8; S648_N81]; m_s * r_s];
            for b in &mut pk {
                let q = std::array::from_fn(|_| {
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64())
                });
                *b = pack_4_f2_162_to_s648_bytes(&q);
            }
            let eq: Vec<F2_162> = (0..r_s * 4)
                .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
                .collect();
            let got_z1 =
                unsafe { crate::ring::s648::avx512::s648_z1_col_packed_avx512(&pk[..r_s], &eq) };
            let mut exp_z1 = F2_162::ZERO;
            for (rho, bytes) in pk[..r_s].iter().enumerate() {
                let q = unpack_s648_bytes_to_4_f2_162(bytes);
                for u in 0..4 {
                    exp_z1 = exp_z1.add(q[u].mul(eq[rho * 4 + u]));
                }
            }
            assert_eq!(got_z1, exp_z1, "vpclmulqdq z1_col mismatch");

            let rns = S648RnsNtt::new();
            let ntt1 = &rns.primes[1];
            let mut tr = Transcript::new(b"fold_rows_test");
            let cs = Challenge162Signed::sample_vec(&mut tr, b"c", m_s);
            let c_ntt1: Vec<_> = cs
                .iter()
                .map(|c| ntt1.forward_i16_mont_scaled(&c.to_s648_i16()))
                .collect();
            let mut got_fold = vec![[0i64; S648_D]; r_s];
            unsafe {
                crate::ring::s648::avx512::s648_fold_1prime_rows_packed_avx512(
                    ntt1,
                    &pk,
                    &c_ntt1,
                    r_s,
                    m_s,
                    0,
                    r_s,
                    &mut got_fold,
                );
            }
            let ref_ntt = unsafe {
                crate::ring::s648::avx512::s648_fold_1prime_worker_packed_avx512(
                    ntt1, &pk, &c_ntt1, r_s, 0, m_s,
                )
            };
            for rho in 0..r_s {
                let p_ref = ntt1.inverse_i16(&ref_ntt[rho]);
                for c in 0..S648_D {
                    assert_eq!(
                        got_fold[rho][c], p_ref[c] as i64,
                        "fold_rows mismatch {rho} {c}"
                    );
                }
            }

            // 16-col RHO_TILE=8 + 5-insn 16-bit Mont + 3-prime Barrett commit vs scalar
            let p_idx = [0usize, 1, 2];
            let ntt_mont: [Vec<[crate::ring::s648::I16x8; S648_N81]>; 3] =
                std::array::from_fn(|ps| {
                    let ntt_p = &rns.primes[p_idx[ps]];
                    let pl = ntt_p.p as i64;
                    (0..r_s * 2)
                        .map(|_| {
                            let coeffs: [i16; S648_D] = std::array::from_fn(|_| {
                                (((prng.next_u64() % pl as u64) as i64) - pl / 2) as i16
                            });
                            ntt_p.forward_i16_mont_scaled(&coeffs)
                        })
                        .collect()
                });
            let got_cm = unsafe {
                crate::ring::s648::avx512::s648_commit_col_block_packed_avx512::<2, 3>(
                    &rns, p_idx, &ntt_mont, &pk, r_s, 0, m_s,
                )
            };
            for j in 0..m_s {
                for ps in 0..3 {
                    let ntt_p = &rns.primes[p_idx[ps]];
                    let p_i = ntt_p.p as i64;
                    for k in 0..2 {
                        let mut acc = [crate::ring::s648::I32x8::zero(); S648_N81];
                        for rho in 0..r_s {
                            let wn = ntt_p.forward_bin_bytes(&pk[j * r_s + rho]);
                            for i in 0..S648_N81 {
                                acc[i].mac_s16(ntt_mont[ps][rho * 2 + k][i], wn[i]);
                            }
                        }
                        let mut ntt_red = [crate::ring::s648::I16x8::default(); S648_N81];
                        for i in 0..S648_N81 {
                            ntt_red[i] = acc[i].mont_reduce_to_i16(ntt_p.p_vec, ntt_p.pinv_vec);
                        }
                        let exp_poly = ntt_p.inverse_i16(&ntt_red);
                        for c in 0..S648_D {
                            assert_eq!(
                                (got_cm[j][ps][k][c] as i64 - exp_poly[c] as i64).rem_euclid(p_i),
                                0,
                                "commit16 mismatch j={j} ps={ps} k={k} c={c}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_avx512_c128_op_norm_le_12_bit_exact() {
        if !has_avx512_q64() {
            return;
        }
        use crate::field::q64::challenge::{Challenge128, trig_table_128_tables};
        let (cos_t, sin_t) = trig_table_128_tables();
        let mut prng = FastPrng::from_seed(&[0xC8u8; 32], 999);
        let mut n_accept = 0usize;
        let mut n_reject = 0usize;
        for trial in 0..2000usize {
            let mut pool = [0u8; 128];
            for i in 0..128 {
                pool[i] = i as u8;
            }
            let mut nz_idx = [0u8; 32];
            let mut nz_sgn = [0i8; 32];
            let sgn_bits = prng.next_u64();
            for t in 0..32 {
                let rem = (128 - t) as u64;
                let r = (prng.next_u64() % rem) as usize;
                pool.swap(t, t + r);
                nz_idx[t] = pool[t];
                nz_sgn[t] = if ((sgn_bits >> t) & 1) == 0 { 1 } else { -1 };
            }
            let scalar = Challenge128::operator_norm_le_12_scalar(&nz_idx, &nz_sgn, cos_t, sin_t);
            let avx = unsafe { c128_op_norm_le_12_avx512(&nz_idx, &nz_sgn, cos_t, sin_t) };
            assert_eq!(avx, scalar, "HIGH-8 AVX-512 mismatch on trial {trial}");
            if scalar {
                n_accept += 1;
            } else {
                n_reject += 1;
            }
        }
        assert!(n_accept > 100 && n_reject > 1000);
    }

    #[test]
    fn test_avx512_fndsa_pk_unpack_and_h2p_compact_bit_exact() {
        let mut prng = FastPrng::from_seed(&[0x9Bu8; 32], 512);

        // 1. AVX-512BW 14-bit FN-DSA-512 public-key unpacker via safe Avx512Q64Token
        if let Some(tok) = super::Avx512Q64Token::try_new() {
            let pack_pk = |vals: &[u16; 512]| -> [u8; 896] {
                let mut buf = [0u8; 896];
                for blk in 0..128 {
                    let w: u64 = ((vals[blk * 4] as u64 & 0x3fff) << 42)
                        | ((vals[blk * 4 + 1] as u64 & 0x3fff) << 28)
                        | ((vals[blk * 4 + 2] as u64 & 0x3fff) << 14)
                        | (vals[blk * 4 + 3] as u64 & 0x3fff);
                    for k in 0..7 {
                        buf[blk * 7 + k] = ((w >> (48 - 8 * k)) & 0xff) as u8;
                    }
                }
                buf
            };
            let edges = [0u16, 1, 6144, 6145, 12287, 12288];
            let mut vals = [0u16; 512];
            for (i, v) in vals.iter_mut().enumerate() {
                *v = if !(24..480).contains(&i) {
                    edges[i % edges.len()]
                } else {
                    (prng.next_u64() % 12289) as u16
                };
            }
            let packed = pack_pk(&vals);
            let mut got = [0i16; 512];
            assert!(tok.unpack_fndsa512_pk(&packed, &mut got));
            for (i, (&g, &v)) in got.iter().zip(vals.iter()).enumerate() {
                let exp = if v > 6144 { v as i16 - 12289 } else { v as i16 };
                assert_eq!(g, exp, "unpack_fndsa512_pk mismatch at {i}");
            }
            for &bad_pos in &[0usize, 1, 2, 3, 255, 479, 480, 508, 509, 510, 511] {
                for &bad_val in &[12289u16, 16383u16] {
                    let mut bad_vals = vals;
                    bad_vals[bad_pos] = bad_val;
                    let bad_packed = pack_pk(&bad_vals);
                    let mut tmp = [0i16; 512];
                    assert!(
                        !tok.unpack_fndsa512_pk(&bad_packed, &mut tmp),
                        "failed to reject non-canonical pk coeff {bad_val} at {bad_pos}"
                    );
                }
            }
        }

        // 2. AVX-512VBMI2 HashToPoint compaction via safe Avx512Vbmi2Token
        if let Some(tok) = super::Avx512Vbmi2Token::try_new() {
            let scalar_h2p = |bytes: &[u8]| -> (usize, [i16; 512]) {
                let mut out = [0i16; 512];
                let mut filled = 0usize;
                for pair in bytes.as_chunks::<2>().0 {
                    let c = u16::from_be_bytes(*pair);
                    if c < 61_445 {
                        let r = c % 12_289;
                        out[filled] = if r > 6_144 {
                            r as i16 - 12_289
                        } else {
                            r as i16
                        };
                        filled += 1;
                        if filled == 512 {
                            break;
                        }
                    }
                }
                (filled, out)
            };

            // Exhaustively test all 65,536 u16 values
            let mut all_be = Vec::with_capacity(65536 * 2);
            for v in 0u32..=65535 {
                all_be.extend_from_slice(&(v as u16).to_be_bytes());
            }
            for chunk in all_be.chunks(1024) {
                let (exp_n, exp_out) = scalar_h2p(chunk);
                let mut got_out = [0i16; 512];
                let got_n = tok.compact_h2p_candidates_falcon512(chunk, &mut got_out);
                assert_eq!(got_n, exp_n, "h2p count mismatch on exhaustive chunk");
                assert_eq!(got_out[..got_n], exp_out[..exp_n], "h2p coeffs mismatch");
            }
            // Edge lengths including empty, odd-byte tails, and 1224-byte SHAKE256 bursts
            for &len in &[0usize, 1, 62, 64, 65, 70, 1224] {
                let buf: Vec<u8> = (0..len).map(|_| (prng.next_u64() & 0xff) as u8).collect();
                let (exp_n, exp_out) = scalar_h2p(&buf);
                let mut got_out = [0i16; 512];
                let got_n = tok.compact_h2p_candidates_falcon512(&buf, &mut got_out);
                assert_eq!(got_n, exp_n, "h2p count mismatch len={len}");
                assert_eq!(
                    got_out[..got_n],
                    exp_out[..exp_n],
                    "h2p data mismatch len={len}"
                );
            }
            // Worst-case scratch-padding boundary: `filled = 511` then 32 accepted candidates
            // writing lanes `511..543` into the 544-lane stack scratch buffer.
            let mut boundary = Vec::with_capacity((511 + 1 + 32) * 2);
            for i in 0..511u16 {
                boundary.extend_from_slice(&((i * 17) % 61_445).to_be_bytes());
            }
            boundary.extend_from_slice(&65_535u16.to_be_bytes()); // rejected slot completing 512th u16 (1024 B)
            for i in 0..32u16 {
                boundary.extend_from_slice(&(i + 1).to_be_bytes()); // 32 accepted lanes in one 64 B chunk
            }
            let (exp_n, exp_out) = scalar_h2p(&boundary);
            let mut got_out = [0i16; 512];
            let got_n = tok.compact_h2p_candidates_falcon512(&boundary, &mut got_out);
            assert_eq!(got_n, 512);
            assert_eq!(got_n, exp_n);
            assert_eq!(got_out, exp_out, "h2p filled=511 scratch boundary mismatch");
        }
    }

    #[test]
    fn test_avx512_ifma_ntt512_bit_exact() {
        if !super::has_avx512_ifma() {
            return;
        }
        use crate::ring::ifma_ntt512::{IFMA512_P, IfmaNttPlan512, R512_D, shoup_const_52_p512};

        let mut prng = FastPrng::from_seed(&[0x9Bu8; 32], 513);
        let plan = IfmaNttPlan512::new();
        let p = IFMA512_P;
        let two_p = p << 1;

        let mut a = [0u64; R512_D];
        let edges = [0u64, 1, 2, p - 2, p - 1, p, two_p - 2, two_p - 1];
        for (i, ai) in a.iter_mut().enumerate() {
            *ai = if i < 8 {
                edges[i] % p
            } else {
                prng.next_u64() % p
            };
        }

        let mut fwd_avx = a;
        let mut fwd_sca = a;
        unsafe { ifma_ntt512_fwd_avx512(&mut fwd_avx, &plan) };
        plan.forward_scalar(&mut fwd_sca);
        for i in 0..R512_D {
            assert!(fwd_avx[i] < two_p);
            assert_eq!(
                fwd_avx[i] % p,
                fwd_sca[i] % p,
                "ifma_ntt512_fwd mismatch at {i}"
            );
        }

        let mut inv_avx = fwd_avx;
        let mut inv_sca = fwd_sca;
        unsafe { ifma_ntt512_inv_unscaled_avx512(&mut inv_avx, &plan) };
        plan.inverse_unscaled_scalar(&mut inv_sca);
        assert_eq!(inv_avx, inv_sca, "ifma_ntt512_inv_unscaled mismatch");

        let mut scaled = inv_avx;
        unsafe { ifma_ntt512_scale_n_inv_avx512(&mut scaled, &plan) };
        assert_eq!(scaled, a, "ifma_ntt512 roundtrip mismatch");

        // Also test scale_n_inv on non-canonical `[p, 2*p)` inputs (e.g., direct forward_i16_scaled)
        let mut non_canon: [u64; R512_D] = std::array::from_fn(|i| {
            if i < 8 {
                edges[i]
            } else {
                prng.next_u64() % two_p
            }
        });
        let orig_nc = non_canon;
        unsafe { ifma_ntt512_scale_n_inv_avx512(&mut non_canon, &plan) };
        for i in 0..R512_D {
            let exp = ((orig_nc[i] as u128 * crate::ring::ifma_ntt512::IFMA512_N_INV as u128)
                % (p as u128)) as u64;
            assert_eq!(
                non_canon[i], exp,
                "ifma_ntt512_scale_n_inv non-canonical mismatch at {i}"
            );
        }

        // General pointwise multiply on extreme inputs up to `2*p - 1`
        let gx: [u64; R512_D] = std::array::from_fn(|i| {
            if i < 64 {
                edges[i % 8]
            } else {
                prng.next_u64() % two_p
            }
        });
        let gy: [u64; R512_D] = std::array::from_fn(|i| {
            if i < 64 {
                edges[(i / 8) % 8]
            } else {
                prng.next_u64() % two_p
            }
        });
        let mut g_out = [0u64; R512_D];
        unsafe { ifma_ntt512_mul_general_avx512(&gx, &gy, &mut g_out, &plan) };
        for i in 0..R512_D {
            let exp = ((gx[i] as u128 * gy[i] as u128) % (p as u128)) as u64;
            assert_eq!(g_out[i], exp, "ifma_ntt512_mul_general mismatch at {i}");
        }

        // Shoup mul, mac2, mac4 on distinct inputs up to `2*p - 1`
        let mut c = [[0u64; R512_D]; 4];
        let mut cs = [[0u64; R512_D]; 4];
        let mut x = [[0u64; R512_D]; 4];
        for q in 0..4 {
            for i in 0..R512_D {
                c[q][i] = if i < 8 {
                    edges[i] % p
                } else {
                    prng.next_u64() % p
                };
                cs[q][i] = shoup_const_52_p512(c[q][i]);
                x[q][i] = if i < 8 {
                    edges[7 - i]
                } else {
                    prng.next_u64() % two_p
                };
            }
        }
        let mut out1 = [0u64; R512_D];
        let mut out2 = [0u64; R512_D];
        let mut out4 = [0u64; R512_D];
        unsafe {
            ifma_ntt512_mul_shoup_avx512(&x[0], &c[0], &cs[0], &mut out1, &plan);
            ifma_ntt512_mac2_shoup_avx512(
                &x[0], &c[0], &cs[0], &x[1], &c[1], &cs[1], &mut out2, &plan,
            );
            ifma_ntt512_mac4_shoup_avx512(
                [&x[0], &x[1], &x[2], &x[3]],
                [&c[0], &c[1], &c[2], &c[3]],
                [&cs[0], &cs[1], &cs[2], &cs[3]],
                &mut out4,
                &plan,
            );
        }
        for i in 0..R512_D {
            assert!(out1[i] < two_p && out2[i] < two_p && out4[i] < two_p);
            let m0 = ((x[0][i] as u128 * c[0][i] as u128) % p as u128) as u64;
            let m1 = ((x[1][i] as u128 * c[1][i] as u128) % p as u128) as u64;
            let m2 = ((x[2][i] as u128 * c[2][i] as u128) % p as u128) as u64;
            let m3 = ((x[3][i] as u128 * c[3][i] as u128) % p as u128) as u64;
            assert_eq!(out1[i] % p, m0, "ifma_ntt512_mul_shoup mismatch at {i}");
            assert_eq!(
                out2[i] % p,
                (m0 + m1) % p,
                "ifma_ntt512_mac2_shoup mismatch at {i}"
            );
            assert_eq!(
                out4[i] % p,
                (m0 + m1 + m2 + m3) % p,
                "ifma_ntt512_mac4_shoup mismatch at {i}"
            );
        }
    }

    #[test]
    fn test_avx512_q64ext_sq_edges_bit_exact() {
        if !has_avx512_q64() {
            return;
        }
        let samples = [
            Q64Ext::ZERO,
            Q64Ext::ONE,
            Q64Ext { c0: 0, c1: 1 },
            Q64Ext {
                c0: Q64_P - 1,
                c1: 0,
            },
            Q64Ext {
                c0: 0,
                c1: Q64_P - 1,
            },
            Q64Ext {
                c0: Q64_P - 1,
                c1: Q64_P - 1,
            },
            Q64Ext {
                c0: Q64_P / 2,
                c1: Q64_P - 2,
            },
            Q64Ext {
                c0: 0xDEAD_BEEF_CAFE_0001,
                c1: 0x1234_5678_9ABC_DEF0,
            },
        ];
        let a0_arr: [u64; 8] = std::array::from_fn(|i| samples[i].c0);
        let a1_arr: [u64; 8] = std::array::from_fn(|i| samples[i].c1);
        let mut r0_arr = [0u64; 8];
        let mut r1_arr = [0u64; 8];
        unsafe {
            let va0 = _mm512_loadu_si512(a0_arr.as_ptr() as *const __m512i);
            let va1 = _mm512_loadu_si512(a1_arr.as_ptr() as *const __m512i);
            let (vr0, vr1) = q64ext_sq_x8(va0, va1);
            _mm512_storeu_si512(r0_arr.as_mut_ptr() as *mut __m512i, vr0);
            _mm512_storeu_si512(r1_arr.as_mut_ptr() as *mut __m512i, vr1);
        }
        for i in 0..8 {
            let got = Q64Ext {
                c0: r0_arr[i],
                c1: r1_arr[i],
            };
            let exp = samples[i].mul(samples[i]);
            assert_eq!(got, exp, "q64ext_sq_x8 mismatch at lane {i}");
            assert_eq!(samples[i].square(), exp, "Q64Ext::square mismatch at {i}");
        }
    }

    #[test]
    fn test_avx512_peregrine_fndsa_unified_round2plus_pair_bit_exact() {
        let Some(tok) = super::Avx512Q64Token::try_new() else {
            return;
        };
        let mut prng = FastPrng::from_seed(&[0x9Bu8; 32], 514);
        let edges = [
            Q64Ext::ZERO,
            Q64Ext::ONE,
            Q64Ext {
                c0: Q64_P - 1,
                c1: 0,
            },
            Q64Ext {
                c0: 0,
                c1: Q64_P - 1,
            },
            Q64Ext {
                c0: Q64_P - 1,
                c1: Q64_P - 1,
            },
        ];
        let mut gen_arr = |offset: usize| -> [Q64Ext; 512] {
            std::array::from_fn(|j| {
                if j < 16 {
                    edges[(j + offset) % edges.len()]
                } else {
                    Q64Ext {
                        c0: prng.next_u64() % Q64_P,
                        c1: prng.next_u64() % Q64_P,
                    }
                }
            })
        };
        let s1_0 = gen_arr(0);
        let s1_1 = gen_arr(1);
        let k_0 = gen_arr(2);
        let k_1 = gen_arr(3);
        let sg_0 = gen_arr(4);
        let sg_1 = gen_arr(0);
        let a0_0 = gen_arr(1);
        let a0_1 = gen_arr(2);
        let a1_0 = gen_arr(3);
        let a1_1 = gen_arr(4);
        let a2_0 = gen_arr(0);
        let a2_1 = gen_arr(1);
        let wr_0 = gen_arr(2);
        let wr_1 = gen_arr(3);
        let ec2_d0 = gen_arr(4);
        let ec2_d1 = gen_arr(0);
        let ec2_d2 = gen_arr(1);
        let ec2_d3 = gen_arr(2);
        let eq_rcoef = gen_arr(3);

        let inp = super::FndsaUnifiedRound2PairIn {
            s1_0: &s1_0,
            s1_1: &s1_1,
            k_0: &k_0,
            k_1: &k_1,
            sg_0: &sg_0,
            sg_1: &sg_1,
            a0_0: &a0_0,
            a0_1: &a0_1,
            a1_0: &a1_0,
            a1_1: &a1_1,
            a2_0: &a2_0,
            a2_1: &a2_1,
            wr_0: &wr_0,
            wr_1: &wr_1,
            ec2_d0: &ec2_d0,
            ec2_d1: &ec2_d1,
            ec2_d2: &ec2_d2,
            ec2_d3: &ec2_d3,
            eq_rcoef: &eq_rcoef,
        };
        let got = tok.peregrine_fndsa_unified_round2plus_pair(&inp);

        let mut n0 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut n2 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut n3 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut bud0 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut bud1 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rg0 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rg2 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rg3 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rl0 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rl1 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rb0 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rb2 = crate::field::q64::Q64ExtAcc::ZERO;
        let mut rb3 = crate::field::q64::Q64ExtAcc::ZERO;
        let m_shift = Q64Ext::from_base(1_092);
        for j in 0..512 {
            let u0 = s1_0[j];
            let u1 = s1_1[j];
            let du = u1.sub(u0);
            let u2 = u1.add(du);
            let u3 = u2.add(du);
            let sg0 = sg_0[j];
            let sg1 = sg_1[j];
            let dsg = sg1.sub(sg0);
            let sg2 = sg1.add(dsg);
            let sg3 = sg2.add(dsg);
            let x0 = a0_0[j];
            let x1 = a0_1[j];
            let dx = x1.sub(x0);
            let x2 = x1.add(dx);
            let x3 = x2.add(dx);
            let y0 = a1_0[j];
            let y1 = a1_1[j];
            let dy = y1.sub(y0);
            let y2 = y1.add(dy);
            let y3 = y2.add(dy);
            let z0 = a2_0[j];
            let z1 = a2_1[j];
            let dz = z1.sub(z0);
            let z2 = z1.add(dz);
            let z3 = z2.add(dz);
            let m0 = x0
                .add(y0.scale_base(8))
                .add(z0.scale_base(128))
                .add(m_shift);
            let m1 = x1
                .add(y1.scale_base(8))
                .add(z1.scale_base(128))
                .add(m_shift);
            let dm = m1.sub(m0);
            let m2 = m1.add(dm);
            let m3 = m2.add(dm);
            n0.add_mul(u0, u0);
            n0.add_mul(m0, m0);
            n2.add_mul(u2, u2);
            n2.add_mul(m2, m2);
            n3.add_mul(u3, u3);
            n3.add_mul(m3, m3);
            bud0.add_assign(z0);
            bud1.add_assign(z1);
            rg0.add_mul(ec2_d0[j], x0.mul(x0.add(Q64Ext::ONE)));
            rg0.add_mul(ec2_d1[j], y0.mul(y0.add(Q64Ext::ONE)));
            rg0.add_mul(ec2_d2[j], z0.mul(z0.add(Q64Ext::ONE)));
            rg0.add_mul(ec2_d3[j], sg0.mul(sg0));
            rg2.add_mul(ec2_d0[j], x2.mul(x2.add(Q64Ext::ONE)));
            rg2.add_mul(ec2_d1[j], y2.mul(y2.add(Q64Ext::ONE)));
            rg2.add_mul(ec2_d2[j], z2.mul(z2.add(Q64Ext::ONE)));
            rg2.add_mul(ec2_d3[j], sg2.mul(sg2));
            rg3.add_mul(ec2_d0[j], x3.mul(x3.add(Q64Ext::ONE)));
            rg3.add_mul(ec2_d1[j], y3.mul(y3.add(Q64Ext::ONE)));
            rg3.add_mul(ec2_d2[j], z3.mul(z3.add(Q64Ext::ONE)));
            rg3.add_mul(ec2_d3[j], sg3.mul(sg3));
            rl0.add_mul(eq_rcoef[j], u0.sub(k_0[j].scale_base(12_289)));
            rl1.add_mul(eq_rcoef[j], u1.sub(k_1[j].scale_base(12_289)));
            let w0 = wr_0[j];
            let w1 = wr_1[j];
            let dw = w1.sub(w0);
            let w2 = w1.add(dw);
            let w3 = w2.add(dw);
            rb0.add_mul(w0, sg0.mul(m0));
            rb2.add_mul(w2, sg2.mul(m2));
            rb3.add_mul(w3, sg3.mul(m3));
        }
        let exp = super::FndsaUnifiedRound2PairOut {
            n0: n0.finalize(),
            n2: n2.finalize(),
            n3: n3.finalize(),
            bud0: bud0.finalize(),
            bud1: bud1.finalize(),
            rg0: rg0.finalize(),
            rg2: rg2.finalize(),
            rg3: rg3.finalize(),
            rl0: rl0.finalize(),
            rl1: rl1.finalize(),
            rb0: rb0.finalize(),
            rb2: rb2.finalize(),
            rb3: rb3.finalize(),
        };
        assert_eq!(got, exp, "peregrine_fndsa_unified_round2plus_pair mismatch");
    }
}
