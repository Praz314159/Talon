//! Core multi-stage Kestrel PCS commit, open, split-root, fused, and verify engine:
//! - [`commit`]: Witness commitment (dense, split-half, and sparse one-hot).
//! - [`open`]: Multi-stage folding & tail opening prover.
//! - [`verify`]: Multi-stage folding & tail opening verifier.
//! - [`fused`]: Fused Stage-0 + Stage-1 batched prover & verifier for Jolt/Twist.

mod commit;
mod fused;
mod open;
mod verify;

pub use commit::{
    combine_half_states_inner, commit_half_inner, commit_inner, commit_one_hot_inner,
    KestrelHalfState,
};
pub use fused::{
    fused_effective_params, open_fused_one_hot_with_seed_ext_inner,
    open_fused_one_hot_with_seed_inner, plan_fused_aux_slots, plan_fused_stage0,
    verify_fused_with_seed_ext_inner, verify_fused_with_seed_inner, FusedAuxOpenItem,
    FusedAuxSlot, FusedAuxVerifyItem, FusedStage0Plan,
};
pub(crate) use open::open_remaining_stages_and_tail;
pub use open::{
    open_inner, open_one_hot_with_seed_inner, open_split_inner, open_split_with_seed_inner,
    open_with_seed_inner,
};
pub(crate) use verify::verify_remaining_stages_and_tail;
pub use verify::{
    verify_inner, verify_split_inner, verify_split_with_seed_inner, verify_with_seed_inner,
};

// =============================================================================
// 8. Comprehensive Unit & Forgery Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::SparseOneHotWitness;
    use crate::params::{KestrelParams, TailMode};
    use talon_math::field::q64::{
        build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, Q64Ext, Q64ExtAcc, R128_D,
    };
    
    use talon_math::projections::kane_nelson::{dot_eta_y, Kn32x32, KnProjection, KN_OUT};
    use talon_math::transcript::Transcript;
    use crate::gadget::*;
    use crate::params::*;
    use crate::tree_ajtai::*;
    use std::sync::Arc;
    use talon_math::field::q64::{eval_mle_i64_q64_lsb, q_add, q_canon, DualNegacyclicNtt128};
    use talon_math::projections::kane_nelson::Kn2Level;
    use talon_math::transcript::FastPrng;

    #[test]
    fn test_q64_tree_ajtai_transpose_and_mle() {
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let seed = [0x33u8; 32];
        let tree = Q64TreeAjtai::setup(ntt, &seed, 1, 5, 64);
        let mut prng = FastPrng::from_seed(&seed, 99);
        let w: Vec<i64> = (0..64 * R128_D)
            .map(|_| (prng.next_u64() % 255) as i64 - 127)
            .collect();
        let mut tr = Transcript::new(b"test_tree");
        let alpha = challenge_q64_ext_vec(&mut tr, b"alpha", 5 * R128_D);
        let r = challenge_q64_ext_vec(&mut tr, b"r", (64 * R128_D).trailing_zeros() as usize);

        // 1. Verify `<alpha, A w> == <A^T alpha, w>`
        let u = tree.commit_i64(&w);
        let lhs = u.dot_q64_ext(&alpha);
        let at_alpha = tree.expand_transpose_q64(&alpha);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..w.len() {
            rhs.add_scaled_i64(at_alpha[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "Tree-Ajtai adjoint identity failed");

        // 2. Verify Lemma 2.5 logarithmic verifier MLE `(A^T alpha)~(r)` == direct MLE
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..at_alpha.len() {
            direct.add_mul(at_alpha[i], eq[i]);
        }
        let fast = tree.eval_transpose_at_q64(&alpha, &r);
        assert_eq!(fast, direct.finalize(), "Lemma 2.5 Tree-Ajtai MLE mismatch");
    }

    #[test]
    fn test_q64_flat_stream_adjoint_mle_split_and_batch() {
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let seed = [0x44u8; 32];
        let flat = Q64TreeAjtai::setup_flat_stream(ntt, &seed, 77, 5, 128);
        let mut prng = FastPrng::from_seed(&seed, 101);
        let w: Vec<i64> = (0..128 * R128_D)
            .map(|_| (prng.next_u64() % 60_001) as i64 - 30_000)
            .collect();
        let mut tr = Transcript::new(b"test_flat_stream");
        let alpha = challenge_q64_ext_vec(&mut tr, b"alpha", 5 * R128_D);
        let alpha_r = challenge_q64_ext_vec(&mut tr, b"alpha_r", 5 * R128_D);
        let r = challenge_q64_ext_vec(&mut tr, b"r", (128 * R128_D).trailing_zeros() as usize);

        // 1. Thread-count invariance (serial vs parallel commit)
        let u_ser = flat.commit_i64_serial(&w);
        let u_par = flat.commit_i64(&w);
        assert_eq!(u_ser, u_par, "FlatStream serial vs parallel commit mismatch");

        // 2. Adjoint identity `<alpha, A w> == <A^T alpha, w>`
        let lhs = u_par.dot_q64_ext(&alpha);
        let at_alpha = flat.expand_transpose_q64(&alpha);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..w.len() {
            rhs.add_scaled_i64(at_alpha[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "FlatStream adjoint identity failed");

        // 3. Zero-NTT verifier MLE `(A^T alpha)~(r)` == direct MLE
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..at_alpha.len() {
            direct.add_mul(at_alpha[i], eq[i]);
        }
        let fast = flat.eval_transpose_at_q64(&alpha, &r);
        assert_eq!(fast, direct.finalize(), "FlatStream verifier MLE mismatch");

        // 4. Split-root adjoint & verifier MLE
        let half = w.len() / 2;
        let u_l = flat.commit_half_i64(&w[..half]);
        let u_r = flat.commit_half_i64(&w[half..]);
        let lhs_split = u_l.dot_q64_ext(&alpha).add(u_r.dot_q64_ext(&alpha_r));
        let bt_split = flat.expand_transpose_split_q64(&alpha, &alpha_r);
        let mut rhs_split = Q64ExtAcc::ZERO;
        for i in 0..w.len() {
            rhs_split.add_scaled_i64(bt_split[i], w[i]);
        }
        assert_eq!(lhs_split, rhs_split.finalize(), "FlatStream split adjoint failed");
        let mut direct_split = Q64ExtAcc::ZERO;
        for i in 0..bt_split.len() {
            direct_split.add_mul(bt_split[i], eq[i]);
        }
        let fast_split = flat.eval_transpose_split_at_q64(&alpha, &alpha_r, &r);
        assert_eq!(fast_split, direct_split.finalize(), "FlatStream split verifier MLE mismatch");

        // 5. `rho`-tiled `commit_many_cols_i64` == column-by-column `commit_i64_serial`
        let n_cols = 8usize;
        let mut cols_w = vec![0i64; n_cols * w.len()];
        for c in 0..n_cols {
            if c == 3 {
                continue; // keep an all-zero column to test zero-skipping
            }
            for x in &mut cols_w[c * w.len()..(c + 1) * w.len()] {
                *x = (prng.next_u64() as i32) as i64; // full 32-bit signed!
            }
        }
        let batch_nodes = flat.commit_many_cols_i64(&cols_w, n_cols);
        for c in 0..n_cols {
            let exp = flat.commit_i64_serial(&cols_w[c * w.len()..(c + 1) * w.len()]);
            assert_eq!(batch_nodes[c], exp, "FlatStream commit_many_cols mismatch at col {c}");
        }
    }

    #[test]
    fn test_flat_msis_and_tree_vsis_both_modes_e2e_and_tamper() {
        let seed = [0x9Bu8; 32];
        let m_len = 1usize << 18;
        let mut prng = FastPrng::from_seed(&seed, 515);
        let w: Vec<i64> = (0..m_len)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let mut tr = Transcript::new(b"test_matrix_modes");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", 18);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        for &matrix_mode in &[MatrixMode::FlatMsIs, MatrixMode::TreeVsis] {
            for &tail_mode in &[TailMode::Fanned, TailMode::Tucked] {
                let params = KestrelParams::setup_with_tail_and_matrix_mode(
                    &seed,
                    m_len,
                    KestrelProfile::Profile160,
                    2,
                    None,
                    tail_mode,
                    matrix_mode,
                );
                let st = commit_inner(&params, &w);
                let proof = open_inner(&params, &st, &w, &r_q, claim);
                let bytes = proof.to_bytes();
                let dec = KestrelProof::from_bytes(&bytes, &params)
                    .unwrap_or_else(|e| panic!("wire decode failed ({matrix_mode:?}, {tail_mode:?}): {e:?}"));
                verify_inner(&params, &st.commitment, &r_q, claim, &dec)
                    .unwrap_or_else(|e| panic!("verify failed ({matrix_mode:?}, {tail_mode:?}): {e:?}"));

                // Tamper hash / chunk nodes in FlatMsIs
                if matrix_mode == MatrixMode::FlatMsIs {
                    if tail_mode == TailMode::Fanned {
                        let mut bad = dec.clone();
                        bad.stages.last_mut().unwrap().u_next_hash.as_mut().unwrap()[0] ^= 1;
                        assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad).is_err());

                        let mut bad2 = dec.clone();
                        bad2.tail_rounds[0].chunk_nodes[0].polys[0][0] =
                            q_add(bad2.tail_rounds[0].chunk_nodes[0].polys[0][0], 1);
                        assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad2).is_err());
                    } else {
                        let mut bad = dec.clone();
                        let ul = bad.ultra_tail.as_mut().unwrap();
                        ul.stages.last_mut().unwrap().u_next_hash.as_mut().unwrap()[0] ^= 1;
                        assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn test_kn32x32_adjoint_and_mle() {
        let mut tr = Transcript::new(b"test_kn");
        let n = 10_000usize;
        let n_pad = n.next_power_of_two();
        let kn = Kn32x32::sample(&mut tr, b"pi", n);
        let eta = challenge_q64_ext_vec(&mut tr, b"eta", KN_OUT);
        let gamma = challenge_q64_ext(&mut tr, b"gamma");
        let r = challenge_q64_ext_vec(&mut tr, b"r", n_pad.trailing_zeros() as usize);

        let mut prng = FastPrng::from_seed(&[0x55; 32], 7);
        let w: Vec<i64> = (0..n)
            .map(|_| (prng.next_u64() % 255) as i64 - 127)
            .collect();

        // 1. `<gamma * eta, Pi w> == <gamma * Pi^T eta, w>`
        let y = kn.apply_i64(&w);
        let lhs = gamma.mul(dot_eta_y(&eta, &y));
        let mut pt_eta = vec![Q64Ext::ZERO; n_pad];
        kn.add_scaled_transpose_into(&mut pt_eta, &eta, gamma);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..n {
            rhs.add_scaled_i64(pt_eta[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "KN32x32 adjoint failed");

        // 2. Verifier `eval_transpose_at_q64` matches direct MLE of `Pi^T eta`
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..n_pad {
            direct.add_mul(pt_eta[i], eq[i]);
        }
        let fast = gamma.mul(kn.eval_transpose_at_q64(&eta, &r));
        assert_eq!(fast, direct.finalize(), "KN32x32 verifier MLE mismatch");

        // 3. Bit-exact 2-level Composed KN (`Kn2Level`) adjoint AND sublinear verifier MLE!
        let n2 = 200_000usize;
        let n2_pad = n2.next_power_of_two(); // 262,144
        let kn2 = Kn2Level::sample(&mut tr, b"pi2", n2, n2_pad);
        let r2 = challenge_q64_ext_vec(&mut tr, b"r2", n2_pad.trailing_zeros() as usize);
        let mut w2 = vec![0i64; n2_pad];
        for i in 0..n2 {
            w2[i] = (prng.next_u64() % 255) as i64 - 127;
        }
        let y2 = kn2.apply_i64(&w2);
        let lhs2 = gamma.mul(dot_eta_y(&eta, &y2));
        let mut pt2 = vec![Q64Ext::ZERO; n2_pad];
        kn2.add_scaled_transpose_into(&mut pt2, &eta, gamma);
        let mut rhs2 = Q64ExtAcc::ZERO;
        for i in 0..n2_pad {
            rhs2.add_scaled_i64(pt2[i], w2[i]);
        }
        assert_eq!(lhs2, rhs2.finalize(), "Kn2Level adjoint failed");

        let eq2 = build_eq_table_q64_lsb(&r2);
        let mut direct2 = Q64ExtAcc::ZERO;
        for i in 0..n2_pad {
            direct2.add_mul(pt2[i], eq2[i]);
        }
        let fast2 = gamma.mul(kn2.eval_transpose_at_q64(&eta, &r2));
        assert_eq!(fast2, direct2.finalize(), "Kn2Level sublinear verifier MLE mismatch");
    }

    fn run_end_to_end_and_forgeries(
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) {
        let seed = [0xA5u8; 32];
        let params = KestrelParams::setup(&seed, m_len, profile, stage1_ell_w, stage1_kn_beta);
        let mut prng = FastPrng::from_seed(&seed, 12345);
        let max_val: i64 = if stage1_ell_w == 1 { 1 } else if stage1_ell_w == 2 { 100 } else { 4000 };
        let w: Vec<i64> = (0..m_len)
            .map(|_| (prng.next_u64() % (2 * max_val as u64 + 1)) as i64 - max_val)
            .collect();

        let state = commit_inner(&params, &w);
        let mut tr = Transcript::new(b"query");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        let proof = open_inner(&params, &state, &w, &r_q, claim);
        verify_inner(&params, &state.commitment, &r_q, claim, &proof)
            .expect("honest KN-reset Kestrel proof MUST verify");

        let wb = proof.wire_breakdown(&params);
        println!(
            "[{}] M=2^{} stages={} tail={:?}->{:2}p({}b) | total={:.2} KiB (stg_u={:.1}, stg_y={:.1}, tail_u={:.1}, tail_Z={:.1}, tail_y={:.1}, leaf={:.1}) | log2(beta_ext)={:.2}",
            profile.name(),
            params.mu,
            params.stages.len(),
            params.tail.arities,
            params.tail.leaf_polys,
            params.tail.leaf_bits,
            wb.total_opening_bytes as f64 / 1024.0,
            wb.stage_nodes_bytes as f64 / 1024.0,
            wb.stage_kn_bytes as f64 / 1024.0,
            wb.tail_nodes_bytes as f64 / 1024.0,
            wb.tail_z_bytes as f64 / 1024.0,
            wb.tail_kn_bytes as f64 / 1024.0,
            wb.leaf_bytes as f64 / 1024.0,
            (params.extracted_msis_norm() as f64).log2(),
        );

        // Forgery 1: Wrong evaluation claim
        let bad_claim = claim.add(Q64Ext::ONE);
        assert!(verify_inner(&params, &state.commitment, &r_q, bad_claim, &proof).is_err());

        // Forgery 2: Tampered root commitment
        let mut bad_comm = state.commitment.clone();
        bad_comm.root.polys[0][0] = q_add(bad_comm.root.polys[0][0], 1);
        assert!(verify_inner(&params, &bad_comm, &r_q, claim, &proof).is_err());

        // Forgery 3: Tampered leaf entry
        let mut p_bad_leaf = proof.clone();
        p_bad_leaf.leaf[0] += 1;
        assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_leaf).is_err());

        // Forgery 4: Tampered stage KN projection `y`
        if !proof.stages.is_empty() {
            let mut p_bad_y = proof.clone();
            p_bad_y.stages[0].y_next[0] += 1;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_y).is_err());

            // Forgery 5: Exceeded KN norm bound
            let mut p_big_y = proof.clone();
            let cfac = KnProjection::completeness_factor(params.stages[0].layout.active_polys * R128_D);
            p_big_y.stages[0].y_next[0] = ((cfac + 1) * params.stages[0].layout.beta_next) as i64;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_big_y).is_err());
        }

        // Forgery 6: Tampered tail node
        if !proof.tail_rounds.is_empty() {
            let mut p_bad_t = proof.clone();
            p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0] =
                q_add(p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0], 1);
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_t).is_err());
        }
    }

    #[test]
    fn test_kestrel_reset_m18_and_m20_profiles() {
        // M = 2^18 (1 stage + tail), Profile160
        run_end_to_end_and_forgeries(1 << 18, KestrelProfile::Profile160, 1, None);
        // M = 2^20 (2 stages + tail), Profile128 & Profile160 & Stage-1 Deferred KN
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile128, 1, None);
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 2, Some(1 << 18));
        // M = 2^20 Falcon-scale Stage-1 (`ell_w = 3`, |W_1| <= 4000)
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 3, Some(1 << 22));
        // M = 2^20 Profile192 (kappa = 6)
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile192, 1, None);
    }

    #[test]
    fn test_kestrel_reset_split_root_honest_and_forgery() {
        let seed = [0x33u8; 32];
        let m_len = 1usize << 19; // 1 stage + tail (depth >= 1 on b_tree & b_tree_b)
        let params = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile160, 2, None);
        let mut prng = FastPrng::from_seed(&seed, 88);
        let mut w = vec![0i64; m_len];
        for x in w.iter_mut() {
            *x = ((prng.next_u64() % 255) as i64) - 127;
        }
        let half = m_len / 2;
        let left_st = commit_half_inner(&params, &w[..half]);
        let right_st = commit_half_inner(&params, &w[half..]);

        let mut tr = Transcript::new(b"test_split_q");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        let proof = open_split_inner(&params, &left_st, &right_st, &w, &r_q, claim);
        assert!(
            verify_split_inner(&params, &left_st.root, &right_st.root, &r_q, claim, &proof).is_ok(),
            "honest split-root proof must verify!"
        );

        // Forgery: tamper u_left or u_right
        let mut bad_left = left_st.root.clone();
        bad_left.polys[0][0] = q_add(bad_left.polys[0][0], 1);
        assert!(verify_split_inner(&params, &bad_left, &right_st.root, &r_q, claim, &proof).is_err());

        let mut bad_right = right_st.root.clone();
        bad_right.polys[0][0] = q_add(bad_right.polys[0][0], 1);
        assert!(verify_split_inner(&params, &left_st.root, &bad_right, &r_q, claim, &proof).is_err());
    }

    #[test]
    fn test_sparse_one_hot_bit_exact_and_gadget_b8_points() {
        let seed = [0x5Au8; 32];
        let ext_seed = [0xA5u8; 32];
        let num_cols = 5usize; // padded to 8
        let t_len = 1usize << 11; // 2048 cycles
        let k_len = 16usize; // K = 16 -> poly_len = 2^15 -> m_len = 8 * 2^15 = 2^18
        let m_len = num_cols.next_power_of_two() * t_len * k_len;
        let params = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile128, 1, None);

        let mut prng = FastPrng::from_seed(&seed, 777);
        let mut hot_indices = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            let mut col = vec![u8::MAX; t_len];
            for item in col.iter_mut() {
                let r = prng.next_u64();
                if r & 7 != 0 {
                    *item = (r % (k_len as u64)) as u8;
                }
            }
            hot_indices.push(col);
        }
        let oh = SparseOneHotWitness {
            num_cols,
            t_len,
            k_len,
            hot_indices,
        };
        let dense = oh.to_dense_i64(m_len);

        let st_oh = commit_one_hot_inner(&params, &oh);
        let st_dn = commit_inner(&params, &dense);
        assert_eq!(st_oh.commitment, st_dn.commitment, "one-hot root must match dense bit-exactly");
        assert_eq!(st_oh.stage0_t_hat_a, st_dn.stage0_t_hat_a);
        assert_eq!(st_oh.stage0_t_hat_b, st_dn.stage0_t_hat_b);

        let mut tr = Transcript::new(b"test_oh_q");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&dense, &r_q);

        let pf_oh = open_one_hot_with_seed_inner(&params, &st_oh, &oh, &r_q, claim, Some(&ext_seed));
        let pf_dn = open_with_seed_inner(&params, &st_dn, &dense, &r_q, claim, &ext_seed);
        assert_eq!(pf_oh.to_bytes(), pf_dn.to_bytes(), "one-hot proof must match dense bit-exactly");
        assert!(verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &ext_seed).is_ok());
        let bad_seed = [0xA4u8; 32];
        assert!(verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &bad_seed).is_err());

        // Gadget base-2^8 point for F_q and Q64Ext polynomials
        let len = 1usize << 12;
        let f_base: Vec<u64> = (0..len).map(|_| q_canon(prng.next_u64())).collect();
        let w_base = decompose_q64_poly_b8(&f_base);
        let r_poly = challenge_q64_ext_vec(&mut tr, b"r_poly", 12);
        let eq_poly = build_eq_table_q64_lsb(&r_poly);
        let mut expected_base = Q64Ext::ZERO;
        for i in 0..len {
            expected_base = expected_base.add(eq_poly[i].scale_base(f_base[i]));
        }
        let (r_gad, c_base) = gadget_b8_point_q64();
        let mut r_full = r_poly.clone();
        r_full.extend_from_slice(&r_gad);
        assert_eq!(eval_mle_i64_q64_lsb(&w_base, &r_full), expected_base.mul(c_base));

        let f_ext: Vec<Q64Ext> = (0..len)
            .map(|_| Q64Ext { c0: q_canon(prng.next_u64()), c1: q_canon(prng.next_u64()) })
            .collect();
        let w_ext = decompose_q64_ext_poly_b8(&f_ext);
        let mut expected_ext = Q64Ext::ZERO;
        for i in 0..len {
            expected_ext = expected_ext.add(eq_poly[i].mul(f_ext[i]));
        }
        let (r_gad_ext, c_ext) = gadget_b8_point_ext2();
        let mut r_full_ext = r_poly;
        r_full_ext.extend_from_slice(&r_gad_ext);
        assert_eq!(eval_mle_i64_q64_lsb(&w_ext, &r_full_ext), expected_ext.mul(c_ext));
    }

    #[test]
    fn test_fused_one_hot_and_aux_both_modes_and_tamper() {
        let seed = [0x61u8; 32];
        let ext_seed = [0x99u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 777);

        // Test BOTH DirectTailTree (aux m_len = 2^14 -> 128p) AND TwoTierStage0 (Jolt 40-col ratio: main 2^24, aux 2^19)
        // across BOTH TailMode::Fanned and TailMode::Tucked!
        for &tail_mode in &[TailMode::Fanned, TailMode::Tucked] {
            for &(t_len, num_cols, aux_m_len) in &[
                (1usize << 11, 10usize, 1usize << 14),
                (1usize << 14, 40usize, 1usize << 19),
            ] {
                let k_len = 16usize;
                let main_m_len = (num_cols.next_power_of_two()) * t_len * k_len;
                let main_params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    main_m_len,
                    KestrelProfile::Profile128,
                    1,
                    None,
                    tail_mode,
                );
                let aux_params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    aux_m_len,
                    KestrelProfile::Profile128,
                    2,
                    None,
                    tail_mode,
                );
                let slots = plan_fused_aux_slots(&main_params, &[&aux_params]).expect("must fit in padding");
                assert_eq!(slots[0].is_two_tier, !aux_params.stages.is_empty());

                let mut hot_indices = vec![vec![u8::MAX; t_len]; num_cols];
                for c in 0..num_cols {
                    for t in 0..t_len {
                        if (prng.next_u64() & 3) != 0 {
                            hot_indices[c][t] = (prng.next_u64() % k_len as u64) as u8;
                        }
                    }
                }
                let oh = SparseOneHotWitness { num_cols, t_len, k_len, hot_indices };
                let main_state = commit_one_hot_inner(&main_params, &oh);
                let main_dense = oh.to_dense_i64(main_m_len);

                let aux_w: Vec<i64> = (0..aux_m_len)
                    .map(|_| ((prng.next_u64() % 255) as i64) - 127)
                    .collect();
                let aux_state = commit_inner(&aux_params, &aux_w);

                let mut tr = Transcript::new(b"fused_test");
                let r_main = challenge_q64_ext_vec(&mut tr, b"rm", main_params.mu);
                let claim_main = eval_mle_i64_q64_lsb(&main_dense, &r_main);
                let r_aux = challenge_q64_ext_vec(&mut tr, b"ra", aux_params.mu);
                let claim_aux = eval_mle_i64_q64_lsb(&aux_w, &r_aux);

                let proof = open_fused_one_hot_with_seed_inner(
                    &main_params,
                    &main_state,
                    &oh,
                    &r_main,
                    claim_main,
                    &[FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux_state,
                        witness: &aux_w,
                        r_query: &r_aux,
                        claim: claim_aux,
                    }],
                    &ext_seed,
                );
                let bytes = proof.to_bytes();
                let dec = KestrelProof::from_bytes(&bytes, &main_params).expect("wire decode");

                let verify_items = [FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_state.commitment,
                    r_query: &r_aux,
                    claim: claim_aux,
                }];
                verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main,
                    &verify_items,
                    &dec,
                    &ext_seed,
                )
                .expect("honest fused proof must verify");

                // Tamper 1: wrong aux claim must fail
                let bad_aux_items = [FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_state.commitment,
                    r_query: &r_aux,
                    claim: claim_aux.add(Q64Ext::ONE),
                }];
                assert!(verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main,
                    &bad_aux_items,
                    &dec,
                    &ext_seed,
                )
                .is_err());

                // Tamper 2: wrong main claim must fail
                assert!(verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main.add(Q64Ext::ONE),
                    &verify_items,
                    &dec,
                    &ext_seed,
                )
                .is_err());
            }
        }
    }
}
