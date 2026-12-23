//! AVX-512F / AVX-512DQ / AVX-512IFMA x86-64 SIMD kernels (runtime-detected, zero-fallback on Zen 5):
//! - `goldilocks`: 8-wide Goldilocks, Solinas-2 `P2`, Harvey NTT, and `Gl2` sumcheck.
//! - `q64`: 8-wide Crandall `Q64` / `Q64Ext` sumcheck, `KN(32, 32)` transpose, and leaf kernels.
//! - `s648`: 8-wide 31-bit Montgomery `S648` NTT.
//! - `ifma`: 50-bit AVX-512IFMA (`vpmadd52`) 128-pt negacyclic NTT & deferred MAC.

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

#[cfg(target_arch = "x86_64")]
pub mod bin1;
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
    pub use super::bin1::*;
    pub use super::goldilocks::*;
    pub use super::ifma::*;
    pub use super::q64::*;
    pub use super::s648::*;
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::has_avx512_q64;
    use super::x86::*;
    use crate::field::goldilocks::{gl_add_nc, gl_canon, gl_mul_nc, gl_sub_nc, GOLDILOCKS_P};
    use crate::field::q64::{
        p2_add_nc, p2_canon, p2_mul_nc, p2_sub_nc, q_add, q_mul, q_sub, DualNegacyclicNtt128,
        Q64Ext, P2, Q64_P, R128_D,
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
            let edges_gl = [0u64, 1, 2, GOLDILOCKS_P - 1, GOLDILOCKS_P, u64::MAX - 1, u64::MAX, 0x1234_5678_9abc_def0];
            let edges_p2 = [0u64, 1, 2, P2 - 1, P2, u64::MAX - 1, u64::MAX, 0xdead_beef_cafe_babe];
            let edges_q = [0u64, 1, 2, Q64_P - 1, Q64_P - 2, 1u64 << 63, 0x8000_0000_0000_0001, 0x1234_5678_9abc_def0];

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

                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_mul_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_mul_nc(a[i], b[i])), "gl_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_add_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_add_nc(a[i], b[i])), "gl_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, gl_canon_x8(gl_sub_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], gl_canon(gl_sub_nc(a[i], b[i])), "gl_sub mismatch");
                }

                // Generic Harvey Goldilocks NTT & Gl2 sumcheck kernels (once on round 0)
                if round == 0 {
                    use crate::field::goldilocks::{Gl2, GlNttPlan};
                    for &n in &[32usize, 64, 128, 256] {
                        let plan = GlNttPlan::new(n);
                        let orig: Vec<u64> = (0..n).map(|k| (prng.next_u64() + k as u64) % GOLDILOCKS_P).collect();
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
                    let a_v: Vec<Gl2> = (0..m).map(|_| Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P }).collect();
                    let b_v: Vec<Gl2> = (0..m).map(|_| Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P }).collect();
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
                    let r = Gl2 { c0: prng.next_u64() % GOLDILOCKS_P, c1: prng.next_u64() % GOLDILOCKS_P };
                    let mut dst_a = vec![Gl2::ZERO; m / 2];
                    gl2_sc_fold_slice_avx512(&a_v, &mut dst_a, 0, r);
                    for i in 0..(m / 2) {
                        assert_eq!(dst_a[i], a_v[2 * i].add(r.mul(a_v[2 * i + 1].sub(a_v[2 * i]))), "gl2_sc_fold mismatch");
                    }
                }

                // P2
                if round == 0 {
                    a = edges_p2;
                    for i in 0..8 { b[i] = edges_p2[7 - i]; }
                } else if round == 1 {
                    a = edges_p2;
                    b = edges_p2;
                }
                let va = _mm512_loadu_si512(a.as_ptr() as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr() as *const __m512i);
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_mul_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_mul_nc(a[i], b[i])), "p2_mul mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_add_nc_x8(va, vb)));
                for i in 0..8 {
                    assert_eq!(out[i], p2_canon(p2_add_nc(a[i], b[i])), "p2_add mismatch");
                }
                _mm512_storeu_si512(out.as_mut_ptr() as *mut __m512i, p2_canon_x8(p2_sub_nc_x8(va, vb)));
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
            let a_i: Vec<i64> = (0..n).map(|_| (prng.next_u64() % 2001) as i64 - 1000).collect();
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

            let r0 = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
            let mut va_next = vec![Q64Ext::ZERO; n / 2];
            let mut vb_next = vec![Q64Ext::ZERO; n / 2];
            sumcheck_round0_fold_avx512(&a_i, &b_e, &mut va_next, &mut vb_next, 0, r0);
            for i in 0..(n / 2) {
                let ea = Q64Ext::from_i64(a_i[2 * i]).add(r0.scale_i64(a_i[2 * i + 1] - a_i[2 * i]));
                let eb = b_e[2 * i].add(r0.mul(b_e[2 * i + 1].sub(b_e[2 * i])));
                assert_eq!(va_next[i], ea, "round0 fold a mismatch");
                assert_eq!(vb_next[i], eb, "round0 fold b mismatch");
            }

            let (vkg0, vkg2) = sumcheck_roundk_eval_avx512(&va_next, &vb_next, 0, n / 4);
            let (mut skg0, mut skg2) = (Q64Ext::ZERO, Q64Ext::ZERO);
            for i in 0..(n / 4) {
                skg0 = skg0.add(va_next[2 * i].mul(vb_next[2 * i]));
                let a2 = va_next[2 * i + 1].add(va_next[2 * i + 1]).sub(va_next[2 * i]);
                let b2 = vb_next[2 * i + 1].add(vb_next[2 * i + 1]).sub(vb_next[2 * i]);
                skg2 = skg2.add(a2.mul(b2));
            }
            assert_eq!(vkg0, skg0, "roundk g0 mismatch");
            assert_eq!(vkg2, skg2, "roundk g2 mismatch");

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
                assert_eq!(got[i], crate::field::q64::q_reduce128(acc[i]), "sparse_leaf_acc mismatch at {}", i);
            }

            // 5. Q64Ext negacyclic conv-dot AVX-512 bit-exactness vs scalar!
            let mut pa = [Q64Ext::ZERO; R128_D];
            let mut pb = [Q64Ext::ZERO; R128_D];
            let mut pt = [Q64Ext::ZERO; R128_D];
            let mut b_ext_c0 = [0u64; 2 * R128_D];
            let mut b_ext_c1 = [0u64; 2 * R128_D];
            for i in 0..R128_D {
                pa[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                pb[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                pt[i] = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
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
            assert_eq!(got_dot, exp_dot.finalize(), "q64ext_negacyclic_conv_dot mismatch");

            // 6. AVX-512IFMA 50-bit NTT, deferred MAC, and biased-32b `zs` accumulator bit-exactness!
            if super::has_avx512_ifma() {
                use crate::ring::ifma_ntt::{
                    i64_small_to_ifma_p, reduce_ifma_acc, IfmaCrtNtt128,
                };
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
                    assert_eq!(inv_avx, a, "ifma_ntt_inv roundtrip mismatch for p={}", plan.p);
                    assert_eq!(inv_avx, inv_sca, "ifma_ntt_inv vs scalar mismatch for p={}", plan.p);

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
                            ref_acc[i] = (ref_acc[i] + (ah[i] as u128) * (bh[i] as u128))
                                % (plan.p as u128);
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
                assert!(ifma_stage_zs_col_32b_avx512(&col, &eq_poly, r_i, &mut got_zs));
                let mut exp_acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
                for rho in 0..r_i {
                    let e = eq_poly[rho];
                    for k in 0..R128_D {
                        exp_acc[k].add_scaled_i64(e, col[rho * R128_D + k]);
                    }
                }
                for k in 0..R128_D {
                    assert_eq!(got_zs[k], exp_acc[k].finalize(), "ifma_stage_zs mismatch at {}", k);
                }
            }

            // 7. q64ext_axpy_slice_avx512 bit-exactness vs scalar
            let mut ax_acc = vec![Q64Ext::ZERO; 64];
            let mut ax_ref = vec![Q64Ext::ZERO; 64];
            let mut ax_x = vec![Q64Ext::ZERO; 64];
            for i in 0..64 {
                let a = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                let x = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
                ax_acc[i] = a;
                ax_ref[i] = a;
                ax_x[i] = x;
            }
            let s = Q64Ext { c0: prng.next_u64() % Q64_P, c1: prng.next_u64() % Q64_P };
            q64ext_axpy_slice_avx512(&mut ax_acc, s, &ax_x);
            for i in 0..64 {
                ax_ref[i] = ax_ref[i].add(s.mul(ax_x[i]));
            }
            assert_eq!(ax_acc, ax_ref, "q64ext_axpy_slice_avx512 mismatch");

            // 8. Flat AVX-512 gen_poly / gen_poly_ext / gen_poly_ifma + IFMA/non-IFMA stream comb bit-exactness!
            let inv_sm64 = |mut z: u64| -> u64 {
                z ^= z >> 31;
                z ^= z >> 62;
                z = z.wrapping_mul(0x319642b2d24d8ec3);
                z ^= z >> 27;
                z ^= z >> 54;
                z = z.wrapping_mul(0x96de1b173f119089);
                z ^= z >> 30;
                z ^= z >> 60;
                z
            };
            // Cross the 1024-element IFMA chunk boundary + include edge values (0, Q64_P-1)!
            let eq_stream: Vec<Q64Ext> = (0..1300)
                .map(|j| {
                    if j == 7 {
                        Q64Ext::ZERO
                    } else if j == 0 || j == 1023 || j == 1024 {
                        Q64Ext { c0: Q64_P - 1, c1: Q64_P - 1 }
                    } else {
                        Q64Ext {
                            c0: prng.next_u64() % Q64_P,
                            c1: prng.next_u64() % Q64_P,
                        }
                    }
                })
                .collect();
            let k1_s = prng.next_u64() | 1;
            let row_k = 3usize;
            let j_start = 17usize;
            let base_idx = ((row_k as u64) << 40) | ((j_start as u64) << 7);
            // Force lane 0 of j_start to hit `u64::MAX >= Q64_P` so rejection fallback is tested!
            let k0_reject = inv_sm64(u64::MAX).wrapping_sub(base_idx.wrapping_mul(0x9e3779b97f4a7c15));
            let ifma_test = crate::ring::ifma_ntt::IfmaCrtNtt128::new();
            for &k0_s in &[prng.next_u64(), k0_reject] {
                let mut got_poly = [0u64; R128_D];
                let mut got_ext = [0u64; 2 * R128_D];
                q64_flat_gen_poly_avx512(k0_s, k1_s, row_k, j_start, &mut got_poly);
                q64_flat_gen_poly_ext_avx512(k0_s, k1_s, row_k, j_start, &mut got_ext);

                let mut got_comb = [Q64Ext::ZERO; R128_D];
                q64_flat_stream_comb_avx512(k0_s, k1_s, row_k, j_start, &eq_stream, &mut got_comb);
                let mut got_ifma_comb = [Q64Ext::ZERO; R128_D];
                if super::has_avx512_ifma() {
                    q64_flat_stream_comb_ifma_avx512(k0_s, k1_s, row_k, j_start, &eq_stream, &mut got_ifma_comb);
                    let mut got_ifma_ntt = [[0u64; R128_D]; 3];
                    q64_flat_gen_poly_ifma_avx512(k0_s, k1_s, row_k, j_start, &ifma_test.plans, 3, &mut got_ifma_ntt);
                    for r in 0..3 {
                        let mut exp_p = [0u64; R128_D];
                        for i in 0..R128_D {
                            exp_p[i] = crate::ring::ifma_ntt::centered_q64_to_ifma_p(got_poly[i], ifma_test.plans[r].p);
                        }
                        ifma_ntt128_fwd_avx512(&mut exp_p, &ifma_test.plans[r]);
                        assert_eq!(got_ifma_ntt[r], exp_p, "q64_flat_gen_poly_ifma mismatch r={r}");
                    }
                }

                let mut ref_acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
                for (dj, &ej) in eq_stream.iter().enumerate() {
                    let j = j_start + dj;
                    for i in 0..R128_D {
                        let idx = ((row_k as u64) << 40) | ((j as u64) << 7) | (i as u64);
                        let mut st = k0_s.wrapping_add(idx.wrapping_mul(0x9e3779b97f4a7c15));
                        let r = loop {
                            let mut z = st;
                            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                            let cand = z ^ (z >> 31);
                            if cand < Q64_P {
                                break cand;
                            }
                            st = st.wrapping_add(k1_s);
                        };
                        if dj == 0 {
                            assert_eq!(got_poly[i], r, "q64_flat_gen_poly mismatch at {i}");
                            assert_eq!(got_ext[R128_D + i], r, "q64_flat_gen_poly_ext + mismatch at {i}");
                            assert_eq!(got_ext[i], if r == 0 { 0 } else { Q64_P - r }, "q64_flat_gen_poly_ext - mismatch at {i}");
                        }
                        ref_acc[i].add_scaled_u64(ej, r);
                    }
                }
                for i in 0..R128_D {
                    let exp = ref_acc[i].finalize();
                    assert_eq!(got_comb[i], exp, "q64_flat_stream_comb mismatch at {i}");
                    if super::has_avx512_ifma() {
                        assert_eq!(got_ifma_comb[i], exp, "q64_flat_stream_comb_ifma mismatch at {i}");
                    }
                }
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
            (0..400).map(|i| ((prng.next_u64() as usize + k + i) & 0xFF) as u8).collect()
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

        // 2. Avx512FalconDotPlan vs exact scalar dot
        if super::has_avx512_ifma() {
            let u: [Q64Ext; 512] = std::array::from_fn(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            });
            let row: [i16; 512] = std::array::from_fn(|_| ((prng.next_u64() % 12289) as i16) - 6144);
            let plan = Avx512FalconDotPlan::new(&u);
            let got = unsafe { plan.dot_i16_avx512_ifma(&row) };
            let mut acc = crate::field::q64::Q64ExtAcc::ZERO;
            for b in 0..512 {
                acc.add_scaled_i64(u[b], row[b] as i64);
            }
            assert_eq!(got, acc.finalize(), "Avx512FalconDotPlan mismatch");
        }
    }
}
