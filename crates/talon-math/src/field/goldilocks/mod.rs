//! Goldilocks field $p = 2^{64} - 2^{32} + 1$, quadratic extension `Gl2`, Harvey NTTs,
//! degree-3 sumcheck, and `Gl2` SKN deferred state:
//! - [`arith`]: Base field ops, `Gl2`, `Gl2Acc`, and `CrtModulusFG`.
//! - [`ntt`]: `GlNttPlan` and negacyclic `GlNtt2048`.
//! - [`sumcheck`]: Degree-3 sumcheck and `eq` tables over `Gl2`.
//! - [`skn`]: `Gl2` Kane–Nelson and `DeferredSknStateGl2` kernels.

pub mod arith;
pub mod ntt;
pub mod skn;
pub mod sumcheck;

pub use arith::*;
pub use ntt::*;
pub use skn::*;
pub use sumcheck::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projections::structured::StructuredKaneNelson;
    use crate::transcript::FastPrng;
    use crate::transcript::Transcript;

    #[test]
    fn test_goldilocks_solinas_and_gl2_arithmetic() {
        // Test Solinas reduce128 against exact u128 remainder on edge cases & random inputs
        let edge_cases = [
            0u128,
            1,
            GOLDILOCKS_P as u128 - 1,
            GOLDILOCKS_P as u128,
            GOLDILOCKS_P as u128 + 1,
            u64::MAX as u128,
            (u64::MAX as u128) * (u64::MAX as u128),
            u128::MAX,
            u128::MAX - 1,
            1u128 << 64,
            1u128 << 96,
            (1u128 << 96) - 1,
        ];
        for &x in &edge_cases {
            assert_eq!(gl_reduce128(x), (x % (GOLDILOCKS_P as u128)) as u64);
        }
        let mut prng = FastPrng::from_seed(&[0x33; 32], 1);
        for _ in 0..1000 {
            let x = ((prng.next_u64() as u128) << 64) | (prng.next_u64() as u128);
            assert_eq!(gl_reduce128(x), (x % (GOLDILOCKS_P as u128)) as u64);
        }

        // Gl2 field axioms + inverse + square
        for _ in 0..200 {
            let a = Gl2 {
                c0: prng.next_u64() % GOLDILOCKS_P,
                c1: prng.next_u64() % GOLDILOCKS_P,
            };
            let b = Gl2 {
                c0: prng.next_u64() % GOLDILOCKS_P,
                c1: prng.next_u64() % GOLDILOCKS_P,
            };
            assert_eq!(a.square(), a.mul(a));
            if !a.is_zero() {
                let ai = a.inv().unwrap();
                assert_eq!(a.mul(ai), Gl2::ONE);
                assert_eq!(a.mul(b).mul(ai), b);
            }
        }
    }

    #[test]
    fn test_goldilocks_ntt_and_crt_fg() {
        // Test 64-pt and 512-pt negacyclic NTT against schoolbook
        let mut prng = FastPrng::from_seed(&[0x77; 32], 1);
        for n in [64usize, 512] {
            let plan = GlNttPlan::new(n);
            let a: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
            let b: Vec<u64> = (0..n).map(|_| prng.next_u64() % GOLDILOCKS_P).collect();
            let fast = plan.negacyclic_mul(&a, &b);

            let mut slow = vec![0u64; n];
            for i in 0..n {
                for j in 0..n {
                    let prod = gl_mul(a[i], b[j]);
                    if i + j < n {
                        slow[i + j] = gl_add(slow[i + j], prod);
                    } else {
                        slow[i + j - n] = gl_sub(slow[i + j - n], prod);
                    }
                }
            }
            assert_eq!(fast, slow, "GlNttPlan negacyclic_mul mismatch at n={n}");
        }

        // Test 77.59-bit Falcon-Goldilocks CRT Garner roundtrip
        let half = (CrtModulusFG::Q / 2) as i128;
        for &x in &[
            0i128,
            1,
            -1,
            12289,
            -12289,
            1i128 << 60,
            -(1i128 << 60),
            half - 1,
            -half + 1,
        ] {
            let (r0, r1) = CrtModulusFG::reduce_signed(x);
            assert_eq!(CrtModulusFG::garner_centered(r0, r1), x);
        }
    }

    #[test]
    fn test_deferred_skn_gl2_bit_exact() {
        let mut tr = Transcript::new(b"test_skn_gl2");
        let seed = tr.challenge_seed(b"seed");
        let n = 32768usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 19) % 31) - 15).collect();
        let proj = skn.project_with_intermediates(&v);
        let lam = tr.challenge_gl2_vec(b"lam", 1024);

        let mut st = DeferredSknStateGl2::new(&skn, &proj, &lam);
        let n_upper = (n / skn.stage_j[0]).trailing_zeros() as usize;
        let mut ch_msb = Vec::new();
        for _ in 0..n_upper {
            let (g0, g2, g3) = st.round_evals();
            let _ = (g0, g2, g3);
            let r = tr.challenge_gl2(b"r");
            st.fold_round(r);
            ch_msb.push(r);
        }
        assert!(st.in_stage0());
        let w0 = st.materialize_stage0_weights();
        // Finish folding w0 with Stage-0 challenges and compare with verifier skn_eval_basis_gl2!
        let mut w_cur = w0;
        let s0_vars = skn.stage_j[0].trailing_zeros() as usize;
        for _ in 0..s0_vars {
            let r = tr.challenge_gl2(b"r0");
            let half = w_cur.len() / 2;
            for i in 0..half {
                w_cur[i] = w_cur[i].add(r.mul(w_cur[i + half].sub(w_cur[i])));
            }
            w_cur.truncate(half);
            ch_msb.push(r);
        }
        ch_msb.reverse();
        let basis = skn_eval_basis_gl2(&skn, &ch_msb);
        let ver_val = skn_dot_basis_gl2(&basis, &lam);
        assert_eq!(
            w_cur[0], ver_val,
            "Gl2 DeferredSknState vs verifier contraction mismatch!"
        );
    }
}
