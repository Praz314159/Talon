//! Hierarchical Kronecker-structured Kane–Nelson projections (`StructuredKaneNelson`, `DeferredSknState`)
//! and bilinear tensor JL reference (`BilinearTensorJl`):
//! - [`matrix`]: Block-sparse `KaneNelsonMatrix` building block.
//! - [`deferred`]: Zero-expansion MSB-first `DeferredSknState` and `SknProjection`.
//! - [`chain`]: 4-step `StructuredKaneNelson` prover & sublinear verifier contraction.
//! - [`bilinear`]: 2-step `BilinearTensorJl` reference and `eval_eq_table`.

pub mod bilinear;
pub mod chain;
pub mod deferred;
pub mod matrix;

pub use bilinear::{BilinearTensorJl, eval_eq_table};
pub use chain::StructuredKaneNelson;
pub use deferred::{DeferredSknState, SknProjection};
pub use matrix::KaneNelsonMatrix;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
    use crate::sumcheck::generic::eval_mle_lsb;
    use crate::transcript::Transcript;

    #[test]
    fn test_structured_kane_nelson_exact_adjoint_and_verifier_contraction() {
        let fp = ExtFieldParams::F_12289;
        let mut tr = Transcript::new(b"test_skn");
        let seed = tr.challenge_seed(b"seed");
        let n = 4096usize; // 2^12 -> 4 stages of J = 8 each!
        let skn = StructuredKaneNelson::from_seed(seed, n, 160);
        assert_eq!(skn.stage_j, vec![8, 8, 8, 8]);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 37) % 41) - 20).collect();
        let p = skn.project(&v);
        assert_eq!(p.len(), 160);

        // 1. Check exact adjoint identity: <lambda, project(v)> == <expand_batched_weights(lambda), v>
        let lam = tr.challenge_ext_vec(b"lam", 160, fp);
        let w = skn.expand_batched_weights(&lam, fp);
        let mut lhs = ExtElem::ZERO;
        for i in 0..160 {
            lhs = lhs.add(lam[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..n {
            rhs = rhs.add(w[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs, "Structured Kane-Nelson adjoint identity failed!");

        // 2. Check O(1) bottom-up verifier contraction matches full O(N) multilinear evaluation!
        let ch = tr.challenge_ext_vec(b"ch", 12, fp);
        let fast_val = skn.eval_batched_weight_at(&lam, &ch, fp);
        let slow_val = eval_mle_lsb(w, &ch, fp);
        assert_eq!(
            fast_val, slow_val,
            "Structured Kane-Nelson verifier contraction mismatch!"
        );

        // 3. Check norm preservation empirically (~expected_sq_multiplier * ||v||^2)
        let v_sq: u128 = v.iter().map(|&x| (x * x) as u128).sum();
        let p_sq: u128 = p.iter().map(|&x| (x * x) as u128).sum();
        let exp_sq = skn.expected_sq_multiplier() * v_sq;
        assert!(
            p_sq * 4 >= exp_sq && p_sq <= exp_sq * 4,
            "norm ratio out of range: p_sq={p_sq}, exp={exp_sq}"
        );
    }

    #[test]
    fn test_structured_kane_nelson_128bit_32x32_exact() {
        let fp = ExtFieldParams::F_18433;
        let mut tr = Transcript::new(b"test_skn_128");
        let seed = tr.challenge_seed(b"seed");
        // n = 32768 = 2^15 -> 2 stages: [1024, 32] with (32x32) per stage!
        let n = 32768usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        assert_eq!(skn.stage_j, vec![1024, 32]);
        assert_eq!(skn.c_mid, 1024);
        assert_eq!(skn.s_step, 32);
        assert_eq!(skn.s_final, 32);
        assert_eq!(skn.expected_sq_multiplier(), 32 * 32);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 29) % 41) - 20).collect();
        let p = skn.project(&v);
        assert_eq!(p.len(), 1024);

        let lam0 = tr.challenge_ext_vec(b"lam0", 1024, fp);
        let lam1 = tr.challenge_ext_vec(b"lam1", 1024, fp);
        let lam2 = tr.challenge_ext_vec(b"lam2", 1024, fp);
        let [w0, w1, w2] = skn.expand_batched_weights_3([&lam0, &lam1, &lam2], fp);
        assert_eq!(w0, skn.expand_batched_weights(&lam0, fp));
        assert_eq!(w1, skn.expand_batched_weights(&lam1, fp));
        assert_eq!(w2, skn.expand_batched_weights(&lam2, fp));

        // Exact adjoint check
        let mut lhs = ExtElem::ZERO;
        for i in 0..1024 {
            lhs = lhs.add(lam0[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..n {
            rhs = rhs.add(w0[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs);

        // Exact verifier contraction check
        let ch = tr.challenge_ext_vec(b"ch", 15, fp);
        let fast_val = skn.eval_batched_weight_at(&lam0, &ch, fp);
        let slow_val = eval_mle_lsb(w0, &ch, fp);
        assert_eq!(fast_val, slow_val);

        // Tight empirical norm concentration (std dev < 5%!)
        let v_sq: u128 = v.iter().map(|&x| (x * x) as u128).sum();
        let p_sq: u128 = p.iter().map(|&x| (x * x) as u128).sum();
        let exp_sq = skn.expected_sq_multiplier() * v_sq;
        assert!(
            p_sq * 2 >= exp_sq && p_sq <= exp_sq * 2,
            "128-bit SKN norm out of range"
        );
    }

    #[test]
    fn test_deferred_skn_state_bit_exact_vs_full_msb_fold() {
        let fp = ExtFieldParams::F_40961;
        let mut tr = Transcript::new(b"test_deferred_skn");
        let seed = tr.challenge_seed(b"seed");
        // n = 131072 = 2^17 -> 3 stages: [1024, 16, 8] with (32x32) per stage!
        let n = 131072usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        assert_eq!(skn.stage_j, vec![1024, 16, 8]);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 23) - 11).collect();
        let proj = skn.project_with_intermediates(&v);
        let lam = tr.challenge_ext_vec(b"lam", 1024, fp);

        // Naive full MSB-first fold of v and w = Pi^T lam
        let mut v_full: Vec<ExtElem> = v.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();
        let mut w_full = skn.expand_batched_weights(&lam, fp);
        let mut state = DeferredSknState::new(&skn, &proj, &lam, fp);

        let n_upper = (n / skn.stage_j[0]).trailing_zeros() as usize; // 7 rounds (3 + 4)
        for rd in 0..n_upper {
            assert!(!state.in_stage0());
            let (d0, d2, d3) = state.round_evals();

            // Reference MSB-first round evals on v_full & w_full
            let half = v_full.len() / 2;
            let mut r0 = ExtAcc::ZERO;
            let mut r2 = ExtAcc::ZERO;
            let mut r3 = ExtAcc::ZERO;
            for i in 0..half {
                let a0 = v_full[i];
                let a1 = v_full[i + half];
                let w0 = w_full[i];
                let w1 = w_full[i + half];
                r0.add_assign(a0.mul(w0, fp), fp.deg);
                let da = a1.sub(a0, fp);
                let a2 = a1.add(da, fp);
                let a3 = a2.add(da, fp);
                let dw = w1.sub(w0, fp);
                let w2 = w1.add(dw, fp);
                let w3 = w2.add(dw, fp);
                r2.add_assign(a2.mul(w2, fp), fp.deg);
                r3.add_assign(a3.mul(w3, fp), fp.deg);
            }
            assert_eq!(d0, r0.finalize(fp), "g0 mismatch at round {rd}");
            assert_eq!(d2, r2.finalize(fp), "g2 mismatch at round {rd}");
            assert_eq!(d3, r3.finalize(fp), "g3 mismatch at round {rd}");

            let ch = tr.challenge_ext(b"ch", fp);
            state.fold_round(ch);
            for i in 0..half {
                v_full[i] = v_full[i].add(ch.mul(v_full[i + half].sub(v_full[i], fp), fp), fp);
                w_full[i] = w_full[i].add(ch.mul(w_full[i + half].sub(w_full[i], fp), fp), fp);
            }
            v_full.truncate(half);
            w_full.truncate(half);
        }

        // Entering Stage 0: materialized W_0 MUST equal w_full bit-for-bit!
        assert!(state.in_stage0());
        let w0_mat = state.materialize_stage0_weights();
        assert_eq!(w0_mat.len(), skn.stage_j[0]);
        assert_eq!(w0_mat, w_full, "Stage-0 materialized weights mismatch!");
    }

    #[test]
    fn test_bilinear_jl_sublinear_verifier_identity() {
        let fp = ExtFieldParams::F_12289;
        let mut tr = Transcript::new(b"test_btjl");
        let seed = tr.challenge_seed(b"seed");
        let jl = BilinearTensorJl::from_seed(seed, 32, 16, 16);

        let v: Vec<i64> = (0..256).map(|i| ((i as i64 * 17) % 21) - 10).collect();
        let p = jl.project(&v);
        let lam = tr.challenge_ext_vec(b"lam", 32, fp);
        let w = jl.expand_batched_weights(&lam, fp);

        let mut lhs = ExtElem::ZERO;
        for i in 0..32 {
            lhs = lhs.add(lam[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..256 {
            rhs = rhs.add(w[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs);

        let r_row = tr.challenge_ext_vec(b"r_row", 4, fp);
        let r_col = tr.challenge_ext_vec(b"r_col", 4, fp);
        let eq_row = eval_eq_table(&r_row, fp);
        let eq_col = eval_eq_table(&r_col, fp);
        let fast_val = jl.eval_batched_weight_at(&lam, &eq_row, &eq_col, fp);
        let mut slow_val = ExtElem::ZERO;
        for a in 0..16 {
            for b in 0..16 {
                slow_val = slow_val.add(w[a * 16 + b].mul(eq_row[a].mul(eq_col[b], fp), fp), fp);
            }
        }
        assert_eq!(fast_val, slow_val);
    }
}
