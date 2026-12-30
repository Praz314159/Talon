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
    KestrelHalfState, combine_half_states_inner, commit_half_inner, commit_i8_inner,
    commit_i16_inner, commit_i32_b16_inner, commit_inner, commit_one_hot_inner,
    commit_q64_b8_inner, commit_split_part_view_inner,
};
pub use fused::{
    FusedAuxOpenItem, FusedAuxSlot, FusedAuxVerifyItem, FusedStage0Plan, fused_effective_params,
    open_fused_one_hot_with_seed_ext_inner, open_fused_one_hot_with_seed_inner,
    plan_fused_aux_slots, plan_fused_stage0, verify_fused_with_seed_ext_inner,
    verify_fused_with_seed_inner,
};
pub(crate) use open::{CompactWitness, open_remaining_stages_and_tail};
pub use open::{
    open_i8_inner, open_i8_with_seed_inner, open_i16_inner, open_i16_with_seed_inner,
    open_i32_b16_inner, open_i32_b16_with_seed_inner, open_inner, open_one_hot_with_seed_inner,
    open_q64_b8_with_seed_inner, open_split_inner, open_split_view_with_seed_inner,
    open_split_with_seed_inner, open_with_seed_inner,
};
pub(crate) use verify::verify_remaining_stages_and_tail;
pub use verify::{
    verify_inner, verify_split_inner, verify_split_prefix_with_seed_inner,
    verify_split_with_seed_inner, verify_with_seed_inner,
};

// =============================================================================
// 8. Comprehensive Unit & Forgery Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::{ONE_HOT_ABSENT, ONE_HOT_ABSENT_U8, SparseOneHotWitness};
    use crate::flat_ajtai::FlatWitness;
    use crate::gadget::*;
    use crate::params::*;
    use crate::tree_ajtai::*;
    use std::sync::Arc;
    use talon_math::field::q64::{
        DualNegacyclicNtt128, Q64Ext, Q64ExtAcc, R128_D, build_eq_table_q64_lsb, challenge_q64_ext,
        challenge_q64_ext_vec, eval_mle_i64_q64_lsb, q_add, q_canon,
    };
    use talon_math::projections::kane_nelson::{
        KN_OUT, Kn2Level, Kn32x32, KnProjection, dot_eta_y,
    };
    use talon_math::transcript::{FastPrng, Transcript};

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
        assert_eq!(
            u_ser, u_par,
            "FlatStream serial vs parallel commit mismatch"
        );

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
        assert_eq!(
            lhs_split,
            rhs_split.finalize(),
            "FlatStream split adjoint failed"
        );
        let mut direct_split = Q64ExtAcc::ZERO;
        for i in 0..bt_split.len() {
            direct_split.add_mul(bt_split[i], eq[i]);
        }
        let fast_split = flat.eval_transpose_split_at_q64(&alpha, &alpha_r, &r);
        assert_eq!(
            fast_split,
            direct_split.finalize(),
            "FlatStream split verifier MLE mismatch"
        );

        // 5. `rho`-tiled `commit_many_cols_i64` == column-by-column `commit_i64_serial`
        let n_cols = 8usize;
        let mut cols_w = vec![0i64; n_cols * w.len()];
        for c in 0..n_cols {
            if c == 3 {
                continue;
            }
            for x in &mut cols_w[c * w.len()..(c + 1) * w.len()] {
                *x = (prng.next_u64() as i32) as i64;
            }
        }
        let batch_nodes = flat.commit_many_cols_i64(&cols_w, n_cols);
        for c in 0..n_cols {
            let exp = flat.commit_i64_serial(&cols_w[c * w.len()..(c + 1) * w.len()]);
            assert_eq!(
                batch_nodes[c], exp,
                "FlatStream commit_many_cols mismatch at col {c}"
            );
        }

        // 6. Masked periodic zero-padding adjoint & verifier MLE (for `b_tree_b` with `kappa_b < kappa_b_pad`)
        let stride = 32usize;
        let active_in_stride = 20usize;
        let mut w_masked = w.clone();
        for p in 0..128 {
            if p % stride >= active_in_stride {
                w_masked[p * R128_D..(p + 1) * R128_D].fill(0);
            }
        }
        let u_masked = flat.commit_i64(&w_masked);
        let at_masked = flat.expand_transpose_masked_q64(&alpha, active_in_stride, stride);
        let mut rhs_masked = Q64ExtAcc::ZERO;
        for i in 0..w_masked.len() {
            rhs_masked.add_scaled_i64(at_masked[i], w_masked[i]);
        }
        assert_eq!(
            u_masked.dot_q64_ext(&alpha),
            rhs_masked.finalize(),
            "FlatStream masked adjoint identity failed"
        );
        let mut direct_masked = Q64ExtAcc::ZERO;
        for i in 0..at_masked.len() {
            direct_masked.add_mul(at_masked[i], eq[i]);
        }
        let fast_masked = flat.eval_transpose_masked_at_q64(&alpha, &r, active_in_stride, stride);
        assert_eq!(
            fast_masked,
            direct_masked.finalize(),
            "FlatStream masked verifier MLE mismatch"
        );
    }

    #[test]
    fn test_flat_msis_all_tail_modes_e2e_and_tamper() {
        let seed = [0x9Bu8; 32];
        let m_len = 1usize << 18;
        let mut prng = FastPrng::from_seed(&seed, 515);
        let w: Vec<i64> = (0..m_len)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let mut tr = Transcript::new(b"test_tail_modes");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", 18);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        for &tail_mode in &[TailMode::Fanned, TailMode::Tucked] {
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m_len,
                KestrelProfile::Profile160,
                2,
                None,
                tail_mode,
            );
            let st = commit_inner(&params, &w);
            let proof = open_inner(&params, &st, &w, &r_q, claim);
            let bytes = proof.to_bytes();
            let dec = KestrelProof::from_bytes(&bytes, &params)
                .unwrap_or_else(|e| panic!("wire decode failed ({tail_mode:?}): {e:?}"));
            verify_inner(&params, &st.commitment, &r_q, claim, &dec)
                .unwrap_or_else(|e| panic!("verify failed ({tail_mode:?}): {e:?}"));

            // Tamper pre-challenge u_z
            let mut bad_uz = dec.clone();
            bad_uz.stages[0].u_z.polys[0][0] = q_add(bad_uz.stages[0].u_z.polys[0][0], 1);
            assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad_uz).is_err());

            // Tamper direct y_w (ell_w == 2)
            let mut bad_yw = dec.clone();
            bad_yw.stages[0].y_w[0] += 1;
            assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad_yw).is_err());

            if tail_mode == TailMode::Fanned {
                let mut bad = dec.clone();
                bad.stages.last_mut().unwrap().u_next_hash.as_mut().unwrap()[0] ^= 1;
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad).is_err());

                let mut bad2 = dec.clone();
                bad2.tail_rounds[0].chunk_nodes[0].polys[0][0] =
                    q_add(bad2.tail_rounds[0].chunk_nodes[0].polys[0][0], 1);
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad2).is_err());

                // Tamper final-round omitted u_0/Z_0 pre-challenge z_hash and Z_1
                let mut bad3 = dec.clone();
                bad3.tail_rounds
                    .last_mut()
                    .unwrap()
                    .z_hash
                    .as_mut()
                    .unwrap()[0] ^= 1;
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad3).is_err());

                let mut bad4 = dec.clone();
                let last_rd = bad4.tail_rounds.last_mut().unwrap();
                last_rd.chunk_zs[0][0] = last_rd.chunk_zs[0][0].add(Q64Ext::ONE);
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad4).is_err());
            } else {
                let mut bad = dec.clone();
                let ul = bad.ultra_tail.as_mut().unwrap();
                ul.stages.last_mut().unwrap().u_next_hash.as_mut().unwrap()[0] ^= 1;
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad).is_err());

                let mut bad_zh = dec.clone();
                bad_zh.ultra_tail.as_mut().unwrap().leaf_z_hash[0] ^= 1;
                assert!(verify_inner(&params, &st.commitment, &r_q, claim, &bad_zh).is_err());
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

        let y = kn.apply_i64(&w);
        let lhs = gamma.mul(dot_eta_y(&eta, &y));
        let mut pt_eta = vec![Q64Ext::ZERO; n_pad];
        kn.add_scaled_transpose_into(&mut pt_eta, &eta, gamma);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..n {
            rhs.add_scaled_i64(pt_eta[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "KN32x32 adjoint failed");

        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..n_pad {
            direct.add_mul(pt_eta[i], eq[i]);
        }
        let fast = gamma.mul(kn.eval_transpose_at_q64(&eta, &r));
        assert_eq!(fast, direct.finalize(), "KN32x32 verifier MLE mismatch");

        let n2 = 200_000usize;
        let n2_pad = n2.next_power_of_two();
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
        assert_eq!(
            fast2,
            direct2.finalize(),
            "Kn2Level sublinear verifier MLE mismatch"
        );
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
        let max_val: i64 = if stage1_ell_w == 1 {
            1
        } else if stage1_ell_w == 2 {
            100
        } else {
            4000
        };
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

        let bad_claim = claim.add(Q64Ext::ONE);
        assert!(verify_inner(&params, &state.commitment, &r_q, bad_claim, &proof).is_err());

        let mut bad_comm = state.commitment.clone();
        bad_comm.root.polys[0][0] = q_add(bad_comm.root.polys[0][0], 1);
        assert!(verify_inner(&params, &bad_comm, &r_q, claim, &proof).is_err());

        let mut p_bad_leaf = proof.clone();
        p_bad_leaf.leaf[0] += 1;
        assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_leaf).is_err());

        if !proof.stages.is_empty() {
            let mut p_bad_y = proof.clone();
            p_bad_y.stages[0].y_next[0] += 1;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_y).is_err());

            let mut p_big_y = proof.clone();
            let cfac =
                KnProjection::completeness_factor(params.stages[0].layout.active_polys * R128_D);
            p_big_y.stages[0].y_next[0] = ((cfac + 1) * params.stages[0].layout.beta_next) as i64;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_big_y).is_err());
        }

        if !proof.tail_rounds.is_empty() {
            let mut p_bad_t = proof.clone();
            p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0] =
                q_add(p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0], 1);
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_t).is_err());
        }
    }

    #[test]
    fn test_kestrel_reset_m18_and_m20_profiles() {
        run_end_to_end_and_forgeries(1 << 18, KestrelProfile::Profile160, 1, None);
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile128, 1, None);
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 2, Some(1 << 18));
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 3, Some(1 << 22));
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile192, 1, None);
    }

    #[test]
    fn test_kestrel_reset_split_root_honest_and_forgery() {
        let seed = [0x33u8; 32];
        let m_len = 1usize << 19;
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

        let mut bad_left = left_st.root.clone();
        bad_left.polys[0][0] = q_add(bad_left.polys[0][0], 1);
        assert!(
            verify_split_inner(&params, &bad_left, &right_st.root, &r_q, claim, &proof).is_err()
        );

        let mut bad_right = right_st.root.clone();
        bad_right.polys[0][0] = q_add(bad_right.polys[0][0], 1);
        assert!(
            verify_split_inner(&params, &left_st.root, &bad_right, &r_q, claim, &proof).is_err()
        );

        // HIGH-4: empty stages rejected cleanly by verify_split
        let tiny_params = KestrelParams::setup(&seed, 1 << 14, KestrelProfile::Profile128, 2, None);
        assert!(tiny_params.stages.is_empty());
        let dummy = Q64SisNode::zero(tiny_params.commit_kappa());
        let tiny_r = vec![Q64Ext::ZERO; tiny_params.mu];
        assert!(
            verify_split_inner(&tiny_params, &dummy, &dummy, &tiny_r, Q64Ext::ZERO, &proof)
                .is_err()
        );
    }

    #[test]
    fn test_sparse_one_hot_bit_exact_and_gadget_b8_points() {
        let seed = [0x5Au8; 32];
        let ext_seed = [0xA5u8; 32];
        let num_cols = 5usize;
        let t_len = 1usize << 11;
        let k_len = 16usize;
        let m_len = num_cols.next_power_of_two() * t_len * k_len;
        let params = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile128, 1, None);

        let mut prng = FastPrng::from_seed(&seed, 777);
        let mut hot_indices = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            let mut col = vec![ONE_HOT_ABSENT; t_len];
            for item in col.iter_mut() {
                let r = prng.next_u64();
                if r & 7 != 0 {
                    *item = (r % (k_len as u64)) as u16;
                }
            }
            hot_indices.push(col);
        }
        let oh = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
        let dense = oh.to_dense_i64(m_len);

        let st_oh = commit_one_hot_inner(&params, &oh);
        let st_dn = commit_inner(&params, &dense);
        assert_eq!(
            st_oh.commitment, st_dn.commitment,
            "one-hot root must match dense bit-exactly"
        );
        assert_eq!(st_oh.stage0_col_nodes, st_dn.stage0_col_nodes);

        let mut tr = Transcript::new(b"test_oh_q");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&dense, &r_q);

        let pf_oh =
            open_one_hot_with_seed_inner(&params, &st_oh, &oh, &r_q, claim, Some(&ext_seed));
        let pf_dn = open_with_seed_inner(&params, &st_dn, &dense, &r_q, claim, &ext_seed);
        assert_eq!(
            pf_oh.to_bytes(),
            pf_dn.to_bytes(),
            "one-hot proof must match dense bit-exactly"
        );
        assert!(
            verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &ext_seed)
                .is_ok()
        );
        let bad_seed = [0xA4u8; 32];
        assert!(
            verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &bad_seed)
                .is_err()
        );

        // HIGH-6: K = 256 with hot index hk = 255 must NOT be treated as absent!
        let k256 = 256usize;
        let t256 = 1024usize;
        let m256 = k256 * t256; // 2^18
        let p256 = KestrelParams::setup(&seed, m256, KestrelProfile::Profile128, 1, None);
        let mut row256 = vec![ONE_HOT_ABSENT; t256];
        for t in 0..t256 {
            row256[t] = if t % 3 == 0 {
                255u16
            } else {
                (t % k256) as u16
            };
        }
        let oh256 = SparseOneHotWitness::from_u16(1, t256, k256, vec![row256]);
        let dn256 = oh256.to_dense_i64(m256);
        assert_eq!(dn256[255], 1, "hot index 255 must be preserved for K = 256");
        let st_oh256 = commit_one_hot_inner(&p256, &oh256);
        let st_dn256 = commit_inner(&p256, &dn256);
        assert_eq!(st_oh256.commitment, st_dn256.commitment);

        // Gadget base-2^8 points for i32, F_q, and Q64Ext polynomials
        let len = 1usize << 12;
        let f_i32: Vec<i32> = (0..len).map(|_| prng.next_u64() as i32).collect();
        let w_i32 = decompose_i32_poly_b8(&f_i32);
        let r_poly = challenge_q64_ext_vec(&mut tr, b"r_poly", 12);
        let eq_poly = build_eq_table_q64_lsb(&r_poly);
        let mut expected_i32 = Q64Ext::ZERO;
        for i in 0..len {
            expected_i32 = expected_i32.add(eq_poly[i].scale_i64(f_i32[i] as i64));
        }
        let (r_gad_i32, c_i32) = gadget_b8_point_i32();
        let mut r_full_i32 = r_poly.clone();
        r_full_i32.extend_from_slice(&r_gad_i32);
        assert_eq!(
            eval_mle_i64_q64_lsb(&w_i32, &r_full_i32),
            expected_i32.mul(c_i32)
        );

        let mut f_i32_edge = f_i32.clone();
        f_i32_edge[0] = i32::MIN;
        f_i32_edge[1] = i32::MAX;
        f_i32_edge[2] = -32768;
        f_i32_edge[3] = 32768;
        let w_i32_b16 = crate::gadget::decompose_i32_poly_b16(&f_i32_edge);
        for i in 0..len {
            let d0 = w_i32_b16[i];
            let d1 = w_i32_b16[len + i];
            assert!((-32768..=32767).contains(&d0) && (-32768..=32768).contains(&d1));
            assert_eq!(d0 + (d1 << 16), f_i32_edge[i] as i64);
        }
        let mut expected_edge = Q64Ext::ZERO;
        for i in 0..len {
            expected_edge = expected_edge.add(eq_poly[i].scale_i64(f_i32_edge[i] as i64));
        }
        let (r_gad_b16, c_b16) = crate::gadget::gadget_b16_point_i32();
        let mut r_full_b16 = r_poly.clone();
        r_full_b16.push(r_gad_b16);
        assert_eq!(
            eval_mle_i64_q64_lsb(&w_i32_b16, &r_full_b16),
            expected_edge.mul(c_b16)
        );

        let f_base: Vec<u64> = (0..len).map(|_| q_canon(prng.next_u64())).collect();
        let w_base = decompose_q64_poly_b8(&f_base);
        let mut expected_base = Q64Ext::ZERO;
        for i in 0..len {
            expected_base = expected_base.add(eq_poly[i].scale_base(f_base[i]));
        }
        let (r_gad, c_base) = gadget_b8_point_q64();
        let mut r_full = r_poly.clone();
        r_full.extend_from_slice(&r_gad);
        assert_eq!(
            eval_mle_i64_q64_lsb(&w_base, &r_full),
            expected_base.mul(c_base)
        );

        let f_ext: Vec<Q64Ext> = (0..len)
            .map(|_| Q64Ext {
                c0: q_canon(prng.next_u64()),
                c1: q_canon(prng.next_u64()),
            })
            .collect();
        let w_ext = decompose_q64_ext_poly_b8(&f_ext);
        let mut expected_ext = Q64Ext::ZERO;
        for i in 0..len {
            expected_ext = expected_ext.add(eq_poly[i].mul(f_ext[i]));
        }
        let (r_gad_ext, c_ext) = gadget_b8_point_ext2();
        let mut r_full_ext = r_poly;
        r_full_ext.extend_from_slice(&r_gad_ext);
        assert_eq!(
            eval_mle_i64_q64_lsb(&w_ext, &r_full_ext),
            expected_ext.mul(c_ext)
        );
    }

    #[test]
    fn test_fused_one_hot_and_aux_both_modes_and_tamper() {
        let seed = [0x61u8; 32];
        let ext_seed = [0x99u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 777);

        for &tail_mode in &[TailMode::Fanned, TailMode::Tucked] {
            for &(t_len, num_cols, aux_m_len) in &[
                (1usize << 11, 10usize, 1usize << 13),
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
                let plan =
                    plan_fused_stage0(&main_params, &[&aux_params]).expect("must fit in padding");
                assert_eq!(plan.joint_out_polys, main_params.stages[0].layout.out_polys);
                assert_eq!(plan.slots[0].is_two_tier, !aux_params.stages.is_empty());

                let mut hot_indices = vec![vec![ONE_HOT_ABSENT; t_len]; num_cols];
                for c in 0..num_cols {
                    for t in 0..t_len {
                        if (prng.next_u64() & 3) != 0 {
                            hot_indices[c][t] = (prng.next_u64() % k_len as u64) as u16;
                        }
                    }
                }
                let oh = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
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
                        witness: FlatWitness::I64(&aux_w),
                        r_query: &r_aux,
                        claim: claim_aux,
                    }],
                    &ext_seed,
                );
                let bytes = proof.to_bytes();
                let dec = KestrelProof::from_bytes_fused(&bytes, &main_params, &plan, None)
                    .expect("wire decode");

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

                let bad_aux_items = [FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_state.commitment,
                    r_query: &r_aux,
                    claim: claim_aux.add(Q64Ext::ONE),
                }];
                assert!(
                    verify_fused_with_seed_inner(
                        &main_params,
                        &main_state.commitment,
                        &r_main,
                        claim_main,
                        &bad_aux_items,
                        &dec,
                        &ext_seed,
                    )
                    .is_err()
                );

                assert!(
                    verify_fused_with_seed_inner(
                        &main_params,
                        &main_state.commitment,
                        &r_main,
                        claim_main.add(Q64Ext::ONE),
                        &verify_items,
                        &dec,
                        &ext_seed,
                    )
                    .is_err()
                );
            }
        }
    }

    /// Explicitly construct and verify rejection of the CRIT-1 post-challenge `Z_{0,0} = lambda c_1, Z_{0,1} = -lambda c_0`
    /// zero-commitment forgery, plus CRIT-3 wrapping sum-of-squares, CRIT-5 Core-SVP sizing, and HIGH-2 nonce caps.
    #[test]
    fn test_kestrel_pcs_security_audit_regressions() {
        use crate::bridge::{
            Bin1WProj, build_bridge_linear_vec, build_bridge_linear_vec_core, decompose_zs,
            hash_q64_nodes,
        };
        use crate::error::VerifyError;
        use crate::tail::core_svp_bits_generic;
        use crate::tail::ultra::precommit_ultra_tail;
        use talon_math::field::ext_field::mod_inv_const;
        use talon_math::field::q64::{
            Challenge128, Q64_P, R128_LOG_D, prove_deg2_q64_small, q_mul, q_neg, q_sub,
        };
        use talon_math::projections::bin1::{BIN1_MAX_NONCE, BIN1_OUT, Bin1Proj256};
        use talon_math::projections::kane_nelson::absorb_kn_y;

        let seed = [0xC5u8; 32];

        // CRIT-5a: infeasible Core-SVP returns (0.0, 0.0)
        assert_eq!(core_svp_bits_generic(512, 65.0, 64.0), (0.0, 0.0));
        assert_eq!(core_svp_bits_generic(512, 64.0, 64.0), (0.0, 0.0));

        // CRIT-5b: Profile160 achieves >= 128b PQ / >= 141b classical across M = 2^20..2^28 and all 4 tail modes
        for &log_m in &[20usize, 24, 26, 28] {
            for &tail_mode in &[
                TailMode::Fanned,
                TailMode::Compact36,
                TailMode::Compact32,
                TailMode::Tucked,
            ] {
                let p = KestrelParams::setup_with_tail_mode(
                    &seed,
                    1usize << log_m,
                    KestrelProfile::Profile160,
                    2,
                    None,
                    tail_mode,
                );
                let (pq, cl) = p.core_svp_bits();
                assert!(
                    pq >= 128.0 && cl >= 141.0,
                    "CRIT-5: M=2^{log_m} {tail_mode:?} Profile160 fell below 128b PQ / 141b cl (got {pq:.1}b/{cl:.1}b)"
                );
            }
        }

        // Helper: exact inverse in F_{q^2} = F_q[u]/(u^2 - 2)
        let q64_ext_inv = |x: Q64Ext| -> Q64Ext {
            let a2 = q_mul(x.c0, x.c0);
            let b2 = q_mul(x.c1, x.c1);
            let norm = q_sub(a2, q_add(b2, b2));
            let inv_norm = mod_inv_const(norm, Q64_P);
            Q64Ext {
                c0: q_mul(x.c0, inv_norm),
                c1: q_mul(q_neg(x.c1), inv_norm),
            }
        };

        // CRIT-1: Post-challenge Z_{0,0} = lambda * c_1, Z_{0,1} = -lambda * c_0 zero-commitment forgery
        for &tail_mode in &[TailMode::Fanned, TailMode::Tucked] {
            let m_len = 1usize << 18;
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m_len,
                KestrelProfile::Profile128,
                2,
                None,
                tail_mode,
            );
            assert_eq!(params.stages.len(), 1);
            let st0 = &params.stages[0];
            let lay = &st0.layout;

            let w_zero = vec![0i64; m_len];
            let state = commit_inner(&params, &w_zero);
            let mut tr_q = Transcript::new(b"crit1_query");
            let r_query = challenge_q64_ext_vec(&mut tr_q, b"r", params.mu);
            let fake_claim = Q64Ext {
                c0: 0x1337_55AA,
                c1: 0x4242_BEEF,
            };

            let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
            tr.absorb_bytes(b"params_digest", &params.params_digest());
            state.commitment.root.absorb_into(b"u1", &mut tr);
            for &ri in &r_query {
                ri.absorb_into(b"rq", &mut tr);
            }
            fake_claim.absorb_into(b"claim", &mut tr);

            // Forger commits fake u_z = 0 BEFORE learning fold_c
            let fake_u_z = Q64SisNode::zero(lay.kappa_z);
            fake_u_z.absorb_into(b"u_z", &mut tr);

            let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

            // Solve scalar lambda so eq_col[0]*<eq_coeff, lambda*c_1> + eq_col[1]*<eq_coeff, -lambda*c_0> = fake_claim
            let eq_coeff = build_eq_table_q64_lsb(&r_query[..R128_LOG_D]);
            let log_r = lay.r_i.trailing_zeros() as usize;
            let eq_col = build_eq_table_q64_lsb(&r_query[R128_LOG_D + log_r..]);
            let challenge_to_poly = |c: &Challenge128| -> [Q64Ext; R128_D] {
                let mut p = [Q64Ext::ZERO; R128_D];
                for t in 0..32 {
                    let idx = c.nz_idx[t] as usize;
                    p[idx] = if c.nz_sgn[t] > 0 {
                        Q64Ext::ONE
                    } else {
                        Q64Ext::ONE.neg()
                    };
                }
                p
            };
            let p_c0 = challenge_to_poly(&cs[0]);
            let p_c1 = challenge_to_poly(&cs[1]);
            let mut dot0 = Q64Ext::ZERO;
            let mut dot1 = Q64Ext::ZERO;
            for i in 0..R128_D {
                dot0 = dot0.add(eq_coeff[i].mul(p_c1[i]));
                dot1 = dot1.add(eq_coeff[i].mul(p_c0[i].neg()));
            }
            let denom = eq_col[0].mul(dot0).add(eq_col[1].mul(dot1));
            assert_ne!(denom, Q64Ext::ZERO);
            let lambda = fake_claim.mul(q64_ext_inv(denom));

            let mut zs_forged = vec![[Q64Ext::ZERO; R128_D]; lay.m_i];
            for i in 0..R128_D {
                zs_forged[0][i] = lambda.mul(p_c1[i]);
                zs_forged[1][i] = lambda.mul(p_c0[i].neg());
            }
            let z_hat = decompose_zs(&zs_forged);

            // Pack w_next with w_hat = 0, t_hat = 0, and forged z_hat
            let mut w_next = vec![0i64; lay.out_polys * R128_D];
            let z_off = lay.z_block.offset * R128_D;
            w_next[z_off..z_off + z_hat.len()].copy_from_slice(&z_hat);

            let mut ul_pre = None;
            let mut tail_nodes = None;
            let (u_next, u_next_hash, y_next, kn_opt) = if tail_mode == TailMode::Tucked {
                let ul_p = params.ultra_tail.as_ref().unwrap();
                ul_pre = Some(precommit_ultra_tail(
                    ul_p,
                    &w_next[..ul_p.n_scalars],
                    &mut tr,
                ));
                (Q64SisNode::zero(0), None, Vec::new(), None)
            } else {
                let k0 = params.tail.arities[0];
                let mat0 = &params.tail.flat_round_mats[0];
                let chunk_sc = mat0.n_polys * R128_D;
                let nodes: Vec<Q64SisNode> = (0..k0)
                    .map(|j| mat0.commit_i64(&w_next[j * chunk_sc..(j + 1) * chunk_sc]))
                    .collect();
                let h = hash_q64_nodes(b"flat_tail_u", &nodes);
                tr.absorb_bytes(b"u_next_hash", &h);
                tail_nodes = Some(nodes);
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                let y_n = kn_next.apply_i64(&w_next);
                absorb_kn_y(b"kn_y", &y_n, &mut tr);
                let eta_n = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                (Q64SisNode::zero(0), Some(h), y_n, Some((kn_next, eta_n)))
            };

            // w_folded = 0 -> y_w = 0 cleanly satisfies Bin1_w
            let w_folded = vec![0i64; lay.r_i * R128_D];
            let (bw, y_w) = Bin1Proj256::sample_and_apply_resampled(
                &mut tr,
                b"bin1_w_pi",
                &w_folded,
                lay.r_i * R128_D,
                lay.beta_w,
            );
            tr.absorb_bytes(b"bin1_w_nonce", &bw.nonce.to_le_bytes());
            absorb_kn_y(b"bin1_w_y", &y_w, &mut tr);
            let eta_w = challenge_q64_ext_vec(&mut tr, b"bin1_w_eta", BIN1_OUT);

            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_bz = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay.kappa_z * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa_a_mat * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let l_vec = match &kn_opt {
                None => build_bridge_linear_vec_core(
                    st0,
                    &cs,
                    &r_query,
                    &alpha_b,
                    None,
                    &alpha_bz,
                    &alpha_a,
                    &alpha_z,
                    Some(Bin1WProj::Single(&bw, &eta_w)),
                    gamma,
                ),
                Some((kn_next, eta_next)) => build_bridge_linear_vec(
                    st0,
                    &cs,
                    &r_query,
                    &alpha_b,
                    None,
                    &alpha_bz,
                    &alpha_a,
                    &alpha_z,
                    Some(Bin1WProj::Single(&bw, &eta_w)),
                    kn_next,
                    eta_next,
                    gamma,
                ),
            };
            let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");
            let cur_claim = bridge_sc.final_a;
            let stage_proofs = vec![KestrelStageProof {
                u_z: fake_u_z,
                aux_u_z: Vec::new(),
                u_next,
                u_next_hash,
                y_next,
                y_nonce: 0,
                y_w,
                y_w_nonce: bw.nonce,
                aux_y_w: Vec::new(),
                bridge_sc,
            }];
            let forged_proof = open_remaining_stages_and_tail(
                &params,
                1,
                CompactWitness::I64(w_next),
                Vec::new(),
                r_next,
                cur_claim,
                None,
                None,
                stage_proofs,
                None,
                None,
                ul_pre,
                tail_nodes,
                tr,
            );
            assert!(
                verify_inner(
                    &params,
                    &state.commitment,
                    &r_query,
                    fake_claim,
                    &forged_proof
                )
                .is_err(),
                "CRIT-1: post-challenge Z_{{0,0}}=lambda*c1, Z_{{0,1}}=-lambda*c0 forgery MUST be rejected ({tail_mode:?})"
            );
        }

        // CRIT-3 (wrapping u128 sum-of-squares) & HIGH-2 (nonce > BIN1_MAX_NONCE) across all 4 tail modes
        let m_len = 1usize << 18;
        let mut prng = FastPrng::from_seed(&seed, 909);
        let w: Vec<i64> = (0..m_len)
            .map(|_| ((prng.next_u64() % 255) as i64) - 127)
            .collect();
        let mut tr_q = Transcript::new(b"crit3_query");
        let r_query = challenge_q64_ext_vec(&mut tr_q, b"r", 18);
        let claim = eval_mle_i64_q64_lsb(&w, &r_query);

        for &tail_mode in &[
            TailMode::Fanned,
            TailMode::Compact36,
            TailMode::Compact32,
            TailMode::Tucked,
        ] {
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m_len,
                KestrelProfile::Profile128,
                2,
                None,
                tail_mode,
            );
            let state = commit_inner(&params, &w);
            let proof = open_inner(&params, &state, &w, &r_query, claim);
            verify_inner(&params, &state.commitment, &r_query, claim, &proof)
                .expect("honest proof must verify");

            // Helper to inject wrapping sum-of-squares vectors (4 * i64::MIN^2 = 2^128 == 0; 16 * (2^62)^2 == 0)
            let make_wrap_vecs = |len: usize| -> [Vec<i64>; 2] {
                let mut v1 = vec![0i64; len];
                for x in v1.iter_mut().take(4.min(len)) {
                    *x = i64::MIN;
                }
                let mut v2 = vec![0i64; len];
                for x in v2.iter_mut().take(16.min(len)) {
                    *x = 1i64 << 62;
                }
                [v1, v2]
            };

            // Stage-0 y_w wrapping & nonce cap
            for bad_y in make_wrap_vecs(proof.stages[0].y_w.len()) {
                let mut p = proof.clone();
                p.stages[0].y_w = bad_y;
                assert!(matches!(
                    verify_inner(&params, &state.commitment, &r_query, claim, &p),
                    Err(VerifyError::NormBoundExceeded(_))
                ));
            }
            {
                let mut p = proof.clone();
                p.stages[0].y_w_nonce = BIN1_MAX_NONCE + 1;
                assert!(matches!(
                    verify_inner(&params, &state.commitment, &r_query, claim, &p),
                    Err(VerifyError::NormBoundExceeded(_))
                ));
            }

            // Tail-specific y_0, leaf, and nonce cap checks
            match tail_mode {
                TailMode::Fanned => {
                    for bad_y in make_wrap_vecs(proof.stages[0].y_next.len()) {
                        let mut p = proof.clone();
                        p.stages[0].y_next = bad_y;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    for bad_leaf in make_wrap_vecs(proof.leaf.len()) {
                        let mut p = proof.clone();
                        p.leaf = bad_leaf;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                }
                TailMode::Tucked => {
                    let y0_len = proof.ultra_tail.as_ref().unwrap().y_0.len();
                    let lf_len = proof.ultra_tail.as_ref().unwrap().leaf.len();
                    for bad_y in make_wrap_vecs(y0_len) {
                        let mut p = proof.clone();
                        p.ultra_tail.as_mut().unwrap().y_0 = bad_y;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    for bad_leaf in make_wrap_vecs(lf_len) {
                        let mut p = proof.clone();
                        p.ultra_tail.as_mut().unwrap().leaf = bad_leaf;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    let mut p = proof.clone();
                    p.ultra_tail.as_mut().unwrap().y0_nonce = BIN1_MAX_NONCE + 1;
                    assert!(matches!(
                        verify_inner(&params, &state.commitment, &r_query, claim, &p),
                        Err(VerifyError::NormBoundExceeded(_))
                    ));
                }
                TailMode::Compact32 => {
                    let y0_len = proof.compact32_tail.as_ref().unwrap().y_0.len();
                    let lf_len = proof.compact32_tail.as_ref().unwrap().leaf.len();
                    for bad_y in make_wrap_vecs(y0_len) {
                        let mut p = proof.clone();
                        p.compact32_tail.as_mut().unwrap().y_0 = bad_y;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    for bad_leaf in make_wrap_vecs(lf_len) {
                        let mut p = proof.clone();
                        p.compact32_tail.as_mut().unwrap().leaf = bad_leaf;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    let mut p = proof.clone();
                    p.compact32_tail.as_mut().unwrap().y0_nonce = BIN1_MAX_NONCE + 1;
                    assert!(matches!(
                        verify_inner(&params, &state.commitment, &r_query, claim, &p),
                        Err(VerifyError::NormBoundExceeded(_))
                    ));
                }
                TailMode::Compact36 => {
                    let y0_len = proof.compact_tail.as_ref().unwrap().y_0.len();
                    let lf_len = proof.compact_tail.as_ref().unwrap().leaf.len();
                    for bad_y in make_wrap_vecs(y0_len) {
                        let mut p = proof.clone();
                        p.compact_tail.as_mut().unwrap().y_0 = bad_y;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                    for bad_leaf in make_wrap_vecs(lf_len) {
                        let mut p = proof.clone();
                        p.compact_tail.as_mut().unwrap().leaf = bad_leaf;
                        assert!(matches!(
                            verify_inner(&params, &state.commitment, &r_query, claim, &p),
                            Err(VerifyError::NormBoundExceeded(_))
                        ));
                    }
                }
            }
        }
    }

    #[test]
    fn test_strict_tail_decoupling_across_jolt_and_dense_scales() {
        let seed = [0x42u8; 32];
        for &prof in &[KestrelProfile::Profile160, KestrelProfile::Profile192] {
            let (min_cl, min_pq) = prof.min_svp_targets();
            for &ell_w in &[1usize, 2] {
                for &mu in &[18usize, 24, 26, 28, 29, 30, 31] {
                    let m_len = 1usize << mu;
                    let p_fan = KestrelParams::setup_with_tail_mode(
                        &seed,
                        m_len,
                        prof,
                        ell_w,
                        None,
                        TailMode::Fanned,
                    );
                    let p_tuck = KestrelParams::setup_with_tail_mode(
                        &seed,
                        m_len,
                        prof,
                        ell_w,
                        None,
                        TailMode::Tucked,
                    );
                    let s_fan = &p_fan.stages[0];
                    let s_tuck = &p_tuck.stages[0];
                    assert_eq!(s_fan.layout.kappa, s_tuck.layout.kappa);
                    assert_eq!(
                        s_fan.layout.kappa_a_mat, s_tuck.layout.kappa_a_mat,
                        "Stage-0 kappa_a_mat diverged at mu={mu} ell_w={ell_w} {prof:?}"
                    );
                    assert_eq!(s_fan.layout.r_i, s_tuck.layout.r_i);
                    assert_eq!(s_fan.layout.m_i, s_tuck.layout.m_i);
                    assert_eq!(s_fan.layout.active_polys, s_tuck.layout.active_polys);
                    assert_eq!(s_fan.layout.out_polys, s_tuck.layout.out_polys);
                    assert_eq!(
                        s_fan.a_tree.flat_stream_key(),
                        s_tuck.a_tree.flat_stream_key()
                    );
                    assert_eq!(
                        s_fan.b_tree.flat_stream_key(),
                        s_tuck.b_tree.flat_stream_key()
                    );
                    let (pq_f, cl_f) = p_fan.core_svp_bits();
                    let (pq_t, cl_t) = p_tuck.core_svp_bits();
                    assert!(
                        pq_f >= min_pq && cl_f >= min_cl,
                        "Fanned Core-SVP below target at mu={mu} ell_w={ell_w}: ({pq_f:.1}, {cl_f:.1})"
                    );
                    assert!(
                        pq_t >= min_pq && cl_t >= min_cl,
                        "Tucked Core-SVP below target at mu={mu} ell_w={ell_w}: ({pq_t:.1}, {cl_t:.1})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fused_overflow_continuation_unpadded_ultra_tail() {
        let seed = [0x77u8; 32];
        let ext_seed = [0x88u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 909);
        // Choose main one-hot (`2^18`) + large aux dense (`2^18`) so Stage 0 overflows and needs `overflow_next`.
        let t_len = 1usize << 12;
        let k_len = 16usize;
        let num_cols = 4usize;
        let main_m = num_cols * t_len * k_len; // 2^18
        let mut hot_indices = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            let mut col = vec![ONE_HOT_ABSENT; t_len];
            for item in col.iter_mut() {
                *item = (prng.next_u64() % (k_len as u64)) as u16;
            }
            hot_indices.push(col);
        }
        let oh = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
        let main_dense = oh.to_dense_i64(main_m);
        let aux_m = 1usize << 18;
        let aux_w: Vec<i64> = (0..aux_m)
            .map(|_| (prng.next_u64() % 255) as i64 - 127)
            .collect();

        let mut tr = Transcript::new(b"test_overflow_cont");
        let main_r = challenge_q64_ext_vec(&mut tr, b"mr", main_m.trailing_zeros() as usize);
        let aux_r = challenge_q64_ext_vec(&mut tr, b"ar", aux_m.trailing_zeros() as usize);
        let main_claim = eval_mle_i64_q64_lsb(&main_dense, &main_r);
        let aux_claim = eval_mle_i64_q64_lsb(&aux_w, &aux_r);

        for &tm in &[TailMode::Fanned, TailMode::Tucked] {
            let main_p = KestrelParams::setup_with_tail_mode(
                &seed,
                main_m,
                KestrelProfile::Profile160,
                1,
                None,
                tm,
            );
            let aux_p = KestrelParams::setup_with_tail_mode(
                &seed,
                aux_m,
                KestrelProfile::Profile160,
                2,
                None,
                tm,
            );
            let plan = plan_fused_stage0(&main_p, &[&aux_p]).expect("plan fused");
            assert!(
                plan.joint_out_polys > main_p.stages[0].layout.out_polys,
                "expected overflow_next trigger for {tm:?}"
            );
            let cont = KestrelParams::setup_fused_continuation(
                &seed,
                plan.joint_out_polys,
                KestrelProfile::Profile160,
                tm,
            );
            if tm == TailMode::Tucked {
                let ut = cont.ultra_tail.as_ref().expect("ultra tail");
                assert_eq!(
                    ut.n_scalars,
                    cont.stages.last().unwrap().layout.active_polys * R128_D,
                    "overflow continuation must hand off exact unpadded active_polys to UltraTail"
                );
            }
            let main_st = commit_one_hot_inner(&main_p, &oh);
            let aux_st = commit_inner(&aux_p, &aux_w);
            let proof = open_fused_one_hot_with_seed_ext_inner(
                &main_p,
                Some(&cont),
                &main_st,
                &oh,
                &main_r,
                main_claim,
                &[FusedAuxOpenItem {
                    params: &aux_p,
                    state: &aux_st,
                    witness: FlatWitness::I64(&aux_w),
                    r_query: &aux_r,
                    claim: aux_claim,
                }],
                &ext_seed,
            );
            let bytes = proof.to_bytes();
            let dec = KestrelProof::from_bytes_fused(&bytes, &main_p, &plan, Some(&cont))
                .unwrap_or_else(|e| panic!("from_bytes_fused failed ({tm:?}): {e:?}"));
            verify_fused_with_seed_ext_inner(
                &main_p,
                Some(&cont),
                &main_st.commitment,
                &main_r,
                main_claim,
                &[FusedAuxVerifyItem {
                    params: &aux_p,
                    commitment: &aux_st.commitment,
                    r_query: &aux_r,
                    claim: aux_claim,
                }],
                &dec,
                &ext_seed,
            )
            .unwrap_or_else(|e| panic!("verify_fused failed ({tm:?}): {e:?}"));
        }
    }

    #[test]
    fn test_streaming_i32_b16_and_i8_bit_exact() {
        use talon_math::field::q64::{eval_mle_i8_q64_lsb, eval_mle_i32_q64_lsb};

        let seed = [0x88u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 909);

        // 1. Streaming 2x16-bit i32 across both 2-tier (m_len = 2^18) and tail-only (m_len = 2^14)
        for &mu_i32 in &[13usize, 17usize] {
            let n_i32 = 1usize << mu_i32;
            let mut w_i32: Vec<i32> = (0..n_i32).map(|_| prng.next_u64() as i32).collect();
            w_i32[0] = i32::MIN;
            w_i32[1] = i32::MAX;
            w_i32[2] = -32768;
            w_i32[3] = 32767;
            w_i32[4] = 32768;
            w_i32[5] = 0;
            let w_dense = decompose_i32_poly_b16(&w_i32);

            let mut tr = Transcript::new(b"stream_i32");
            let r_base = challenge_q64_ext_vec(&mut tr, b"r", mu_i32);
            let claim_fast = eval_mle_i32_q64_lsb(&w_i32, &r_base);
            let eq = build_eq_table_q64_lsb(&r_base);
            let mut claim_ref = Q64ExtAcc::ZERO;
            for i in 0..n_i32 {
                claim_ref.add_scaled_i64(eq[i], w_i32[i] as i64);
            }
            assert_eq!(
                claim_fast,
                claim_ref.finalize(),
                "factored i32 MLE mismatch"
            );

            let (r_gad, c_16) = gadget_b16_point_i32();
            let mut r_full = r_base.clone();
            r_full.push(r_gad);
            let claim_scaled = claim_fast.mul(c_16);
            let rms16 = 32768.0f64 / 3.0f64.sqrt();
            let beta_w = ((32.0 * (2 * n_i32) as f64).sqrt() * rms16 * 1.15).ceil() as u128;

            for &tm in &[TailMode::Fanned, TailMode::Tucked] {
                let params = KestrelParams::setup_with_tail_mode_and_beta_w(
                    &seed,
                    2 * n_i32,
                    KestrelProfile::Profile160,
                    4,
                    None,
                    tm,
                    Some(beta_w),
                );
                let st_stream = commit_i32_b16_inner(&params, &w_i32);
                let st_dense = commit_inner(&params, &w_dense);
                assert_eq!(st_stream.commitment, st_dense.commitment);
                assert_eq!(st_stream.stage0_col_nodes, st_dense.stage0_col_nodes);

                let pf_stream =
                    open_i32_b16_inner(&params, &st_stream, &w_i32, &r_full, claim_scaled);
                let pf_dense = open_inner(&params, &st_dense, &w_dense, &r_full, claim_scaled);
                assert_eq!(
                    pf_stream.to_bytes(),
                    pf_dense.to_bytes(),
                    "streaming i32_b16 proof must be byte-exact ({tm:?}, mu_i32={mu_i32})"
                );
                verify_inner(
                    &params,
                    &st_stream.commitment,
                    &r_full,
                    claim_scaled,
                    &pf_stream,
                )
                .expect("streaming i32_b16 proof must verify");
            }
        }

        // 2. Streaming i8 across both 2-tier (2^18) and tail-only (2^14)
        for &mu_i8 in &[14usize, 18usize] {
            let n_i8 = 1usize << mu_i8;
            let mut w_i8: Vec<i8> = (0..n_i8).map(|_| (prng.next_u64() & 0xff) as i8).collect();
            w_i8[0] = i8::MIN;
            w_i8[1] = i8::MAX;
            w_i8[2] = 0;
            let w_dense: Vec<i64> = w_i8.iter().map(|&x| x as i64).collect();

            let mut tr = Transcript::new(b"stream_i8");
            let r = challenge_q64_ext_vec(&mut tr, b"r", mu_i8);
            let claim_fast = eval_mle_i8_q64_lsb(&w_i8, &r);
            assert_eq!(claim_fast, eval_mle_i64_q64_lsb(&w_dense, &r));

            for &tm in &[TailMode::Fanned, TailMode::Tucked] {
                let params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    n_i8,
                    KestrelProfile::Profile160,
                    2,
                    None,
                    tm,
                );
                let st_stream = commit_i8_inner(&params, &w_i8);
                let st_dense = commit_inner(&params, &w_dense);
                assert_eq!(st_stream.commitment, st_dense.commitment);
                assert_eq!(st_stream.stage0_col_nodes, st_dense.stage0_col_nodes);

                let pf_stream = open_i8_inner(&params, &st_stream, &w_i8, &r, claim_fast);
                let pf_dense = open_inner(&params, &st_dense, &w_dense, &r, claim_fast);
                assert_eq!(
                    pf_stream.to_bytes(),
                    pf_dense.to_bytes(),
                    "streaming i8 proof must be byte-exact ({tm:?}, mu_i8={mu_i8})"
                );
                verify_inner(&params, &st_stream.commitment, &r, claim_fast, &pf_stream)
                    .expect("streaming i8 proof must verify");
            }
        }
    }

    #[test]
    fn test_fused_joint_uz_multiple_identical_aux_and_tamper() {
        use crate::bridge::{ONE_HOT_ABSENT, SparseOneHotWitness};
        use crate::engine::fused::{
            FusedAuxOpenItem, FusedAuxVerifyItem, open_fused_one_hot_with_seed_ext_inner,
            plan_fused_stage0, verify_fused_with_seed_ext_inner,
        };
        use talon_math::field::q64::Q64_P;

        let seed = [0x61u8; 32];
        let ext_seed = [0x72u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 0xFA1E);

        // Primary 2^19 one-hot witness + TWO identical-size 2^18 two-tier auxiliaries
        // verifying that domain-separated `B_{z,main}, B_{z,1}, B_{z,2}` bind all three
        // into one joint `u_z_joint` with `aux_u_z.is_empty()` and reject tampering.
        let t_len = 1usize << 11;
        let k_len = 16usize;
        let num_cols = 12usize;
        let main_len = num_cols.next_power_of_two() * t_len * k_len; // 2^19
        let main_mu = main_len.trailing_zeros() as usize;
        let aux_len = 1usize << 18;
        let aux_mu = 18usize;

        let mut hot_indices = vec![vec![ONE_HOT_ABSENT; t_len]; num_cols];
        for col in &mut hot_indices {
            for slot in col.iter_mut() {
                if (prng.next_u64() & 3) != 0 {
                    *slot = (prng.next_u64() % k_len as u64) as u16;
                }
            }
        }
        let main_w = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
        let main_dense = main_w.to_dense_i64(main_len);

        let aux_w1: Vec<i64> = (0..aux_len)
            .map(|_| (prng.next_u64() % 17) as i64 - 8)
            .collect();
        let aux_w2: Vec<i64> = (0..aux_len)
            .map(|_| (prng.next_u64() % 17) as i64 - 8)
            .collect();

        let mut tr = Transcript::new(b"fused_joint_uz_test");
        let r_main = challenge_q64_ext_vec(&mut tr, b"rm", main_mu);
        let r_aux1 = challenge_q64_ext_vec(&mut tr, b"ra1", aux_mu);
        let r_aux2 = challenge_q64_ext_vec(&mut tr, b"ra2", aux_mu);
        let claim_main = eval_mle_i64_q64_lsb(&main_dense, &r_main);
        let claim_aux1 = eval_mle_i64_q64_lsb(&aux_w1, &r_aux1);
        let claim_aux2 = eval_mle_i64_q64_lsb(&aux_w2, &r_aux2);

        for &tm in &[TailMode::Fanned, TailMode::Tucked] {
            let main_params = KestrelParams::setup_with_tail_mode(
                &seed,
                main_len,
                KestrelProfile::Profile160,
                1,
                None,
                tm,
            );
            let aux_params = KestrelParams::setup_with_tail_mode(
                &seed,
                aux_len,
                KestrelProfile::Profile160,
                2,
                None,
                tm,
            );
            let plan = plan_fused_stage0(&main_params, &[&aux_params, &aux_params])
                .expect("plan must succeed");
            assert!(plan.slots.iter().all(|s| s.is_two_tier));
            let overflow_next = if plan.joint_out_polys > main_params.stages[0].layout.out_polys {
                Some(KestrelParams::setup_fused_continuation(
                    &seed,
                    plan.joint_out_polys,
                    KestrelProfile::Profile160,
                    tm,
                ))
            } else {
                None
            };

            let main_st = commit_one_hot_inner(&main_params, &main_w);
            let aux_st1 = commit_inner(&aux_params, &aux_w1);
            let aux_st2 = commit_inner(&aux_params, &aux_w2);

            let proof = open_fused_one_hot_with_seed_ext_inner(
                &main_params,
                overflow_next.as_ref(),
                &main_st,
                &main_w,
                &r_main,
                claim_main,
                &[
                    FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux_st1,
                        witness: FlatWitness::I64(&aux_w1),
                        r_query: &r_aux1,
                        claim: claim_aux1,
                    },
                    FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux_st2,
                        witness: FlatWitness::I64(&aux_w2),
                        r_query: &r_aux2,
                        claim: claim_aux2,
                    },
                ],
                &ext_seed,
            );
            assert!(
                proof.stages[0].aux_u_z.is_empty(),
                "joint u_z must eliminate separate aux_u_z nodes"
            );
            assert_eq!(proof.stages[0].u_z.kappa(), plan.joint_u_z_kappa);

            let bytes = proof.to_bytes();
            let dec =
                KestrelProof::from_bytes_fused(&bytes, &main_params, &plan, overflow_next.as_ref())
                    .expect("canonical wire round-trip");

            let verify_items = [
                FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_st1.commitment,
                    r_query: &r_aux1,
                    claim: claim_aux1,
                },
                FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_st2.commitment,
                    r_query: &r_aux2,
                    claim: claim_aux2,
                },
            ];
            verify_fused_with_seed_ext_inner(
                &main_params,
                overflow_next.as_ref(),
                &main_st.commitment,
                &r_main,
                claim_main,
                &verify_items,
                &dec,
                &ext_seed,
            )
            .expect("honest multi-aux joint-u_z proof must verify");

            // Tampering `u_z_joint` by +1 mod Q64_P must fail verification.
            let mut bad_uz = dec.clone();
            let v0 = bad_uz.stages[0].u_z.polys[0][0];
            bad_uz.stages[0].u_z.polys[0][0] = if v0 + 1 >= Q64_P { 0 } else { v0 + 1 };
            assert!(
                verify_fused_with_seed_ext_inner(
                    &main_params,
                    overflow_next.as_ref(),
                    &main_st.commitment,
                    &r_main,
                    claim_main,
                    &verify_items,
                    &bad_uz,
                    &ext_seed,
                )
                .is_err(),
                "tampered joint u_z must be rejected"
            );

            // Re-attaching a spurious aux_u_z node must fail verification.
            let mut bad_aux_uz = dec.clone();
            let extra_uz = bad_aux_uz.stages[0].u_z.clone();
            bad_aux_uz.stages[0].aux_u_z.push(extra_uz);
            assert!(
                verify_fused_with_seed_ext_inner(
                    &main_params,
                    overflow_next.as_ref(),
                    &main_st.commitment,
                    &r_main,
                    claim_main,
                    &verify_items,
                    &bad_aux_uz,
                    &ext_seed,
                )
                .is_err(),
                "unexpected aux_u_z node must be rejected"
            );
        }
    }

    #[test]
    fn test_stage0_active_m_dense_onehot_fused_and_split_root() {
        use crate::bridge::{ONE_HOT_ABSENT, SparseOneHotWitness};
        use crate::engine::fused::{
            FusedAuxOpenItem, FusedAuxVerifyItem, open_fused_one_hot_with_seed_ext_inner,
            plan_fused_stage0, verify_fused_with_seed_ext_inner,
        };

        let seed = [0x83u8; 32];
        let ext_seed = [0x94u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 0xAC71);

        // 1. Dense + Split-Root with exact 5/8 active prefix (matching Peregrine Epoch layout!)
        let m_len = 1usize << 20;
        let mu = 20usize;
        let active_scalars = (5 * m_len) / 8;
        let mut w = vec![0i64; m_len];
        for v in &mut w[..active_scalars] {
            *v = (prng.next_u64() % 255) as i64 - 127;
        }
        let mut tr = Transcript::new(b"active_m_test");
        let r = challenge_q64_ext_vec(&mut tr, b"r", mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r);

        let p_fan = KestrelParams::setup_with_tail_mode_and_active(
            &seed,
            m_len,
            KestrelProfile::Profile160,
            2,
            None,
            TailMode::Fanned,
            None,
            Some(active_scalars),
        );
        let p_tuck = KestrelParams::setup_with_tail_mode_and_active(
            &seed,
            m_len,
            KestrelProfile::Profile160,
            2,
            None,
            TailMode::Tucked,
            None,
            Some(active_scalars),
        );
        assert!(p_fan.stages[0].layout.active_m < p_fan.stages[0].layout.m_i);
        assert_eq!(
            p_fan.stages[0].layout.active_m,
            p_tuck.stages[0].layout.active_m
        );

        let st_fan = commit_inner(&p_fan, &w);
        let st_tuck = commit_inner(&p_tuck, &w);
        assert_eq!(
            st_fan.commitment, st_tuck.commitment,
            "strict tail decoupling must hold with active_m < m_i"
        );

        for (params, state) in [(&p_fan, &st_fan), (&p_tuck, &st_tuck)] {
            // Dense open + wire round-trip + verify + tamper
            let pf = open_inner(params, state, &w, &r, claim);
            let bytes = pf.to_bytes();
            let dec = KestrelProof::from_bytes(&bytes, params).expect("dense active_m decode");
            verify_inner(params, &state.commitment, &r, claim, &dec)
                .expect("dense active_m verify");
            assert!(
                verify_inner(params, &state.commitment, &r, claim.add(Q64Ext::ONE), &dec).is_err()
            );

            // Split-Root open + wire round-trip + verify + tamper
            let left = commit_half_inner(params, &w[..m_len / 2]);
            let right = commit_half_inner(params, &w[m_len / 2..]);
            let pf_sp =
                open_split_with_seed_inner(params, &left, &right, &w, &r, claim, Some(&ext_seed));
            let bytes_sp = pf_sp.to_bytes();
            let dec_sp =
                KestrelProof::from_bytes(&bytes_sp, params).expect("split active_m decode");
            verify_split_with_seed_inner(
                params,
                &left.root,
                &right.root,
                &r,
                claim,
                &dec_sp,
                Some(&ext_seed),
            )
            .expect("split active_m verify");
            assert!(
                verify_split_with_seed_inner(
                    params,
                    &left.root,
                    &right.root,
                    &r,
                    claim.add(Q64Ext::ONE),
                    &dec_sp,
                    Some(&ext_seed),
                )
                .is_err()
            );
        }

        // 2. Fused OneHot (`20/32 = 5/8` active cols) + two-tier auxiliary
        let t_len = 1usize << 11;
        let k_len = 16usize;
        let num_cols = 20usize;
        let oh_len = num_cols.next_power_of_two() * t_len * k_len; // 2^20
        let oh_active = num_cols * t_len * k_len; // 5/8 of 2^20
        let mut hot_indices = vec![vec![ONE_HOT_ABSENT; t_len]; num_cols];
        for col in &mut hot_indices {
            for slot in col.iter_mut() {
                if (prng.next_u64() & 3) != 0 {
                    *slot = (prng.next_u64() % k_len as u64) as u16;
                }
            }
        }
        let oh = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
        let oh_dense = oh.to_dense_i64(oh_len);
        let aux_len = 1usize << 18;
        let aux_w: Vec<i64> = (0..aux_len)
            .map(|_| (prng.next_u64() % 17) as i64 - 8)
            .collect();

        let r_oh = challenge_q64_ext_vec(&mut tr, b"roh", oh_len.trailing_zeros() as usize);
        let r_aux = challenge_q64_ext_vec(&mut tr, b"raux", 18);
        let claim_oh = eval_mle_i64_q64_lsb(&oh_dense, &r_oh);
        let claim_aux = eval_mle_i64_q64_lsb(&aux_w, &r_aux);

        for &tm in &[TailMode::Fanned, TailMode::Tucked] {
            let main_p = KestrelParams::setup_with_tail_mode_and_active(
                &seed,
                oh_len,
                KestrelProfile::Profile160,
                1,
                None,
                tm,
                None,
                Some(oh_active),
            );
            assert!(main_p.stages[0].layout.active_m < main_p.stages[0].layout.m_i);
            let aux_p = KestrelParams::setup_with_tail_mode(
                &seed,
                aux_len,
                KestrelProfile::Profile160,
                2,
                None,
                tm,
            );
            let plan = plan_fused_stage0(&main_p, &[&aux_p]).expect("fused plan must succeed");
            let ov = if plan.joint_out_polys > main_p.stages[0].layout.out_polys {
                Some(KestrelParams::setup_fused_continuation(
                    &seed,
                    plan.joint_out_polys,
                    KestrelProfile::Profile160,
                    tm,
                ))
            } else {
                None
            };
            let main_st = commit_one_hot_inner(&main_p, &oh);
            let aux_st = commit_inner(&aux_p, &aux_w);
            let pf = open_fused_one_hot_with_seed_ext_inner(
                &main_p,
                ov.as_ref(),
                &main_st,
                &oh,
                &r_oh,
                claim_oh,
                &[FusedAuxOpenItem {
                    params: &aux_p,
                    state: &aux_st,
                    witness: FlatWitness::I64(&aux_w),
                    r_query: &r_aux,
                    claim: claim_aux,
                }],
                &ext_seed,
            );
            let bytes = pf.to_bytes();
            let dec = KestrelProof::from_bytes_fused(&bytes, &main_p, &plan, ov.as_ref())
                .expect("fused active_m decode");
            let v_items = [FusedAuxVerifyItem {
                params: &aux_p,
                commitment: &aux_st.commitment,
                r_query: &r_aux,
                claim: claim_aux,
            }];
            verify_fused_with_seed_ext_inner(
                &main_p,
                ov.as_ref(),
                &main_st.commitment,
                &r_oh,
                claim_oh,
                &v_items,
                &dec,
                &ext_seed,
            )
            .expect("fused active_m verify");
            assert!(
                verify_fused_with_seed_ext_inner(
                    &main_p,
                    ov.as_ref(),
                    &main_st.commitment,
                    &r_oh,
                    claim_oh.add(Q64Ext::ONE),
                    &v_items,
                    &dec,
                    &ext_seed,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn test_compact_u8_onehot_nz_rows_and_streaming_q64_b8_bit_exact() {
        let seed = [0xD1u8; 32];
        let ext_seed = [0xE2u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 0xBEEF);

        // 1. Compact `u8` one-hot with partial `nz_rows`, all-`k=0` polys, all-absent polys,
        //    and general patterns across both `K = 16` and `K = 32`!
        for &(k_len, num_cols, t_len, nz_rows) in &[
            (16usize, 12usize, 1usize << 11, 1300usize),
            (32usize, 6usize, 1usize << 10, 610usize),
        ] {
            let m_len = num_cols.next_power_of_two() * t_len * k_len;
            let active_sc = num_cols * t_len * k_len;
            let mut cols_u8: Vec<Vec<u8>> = (0..num_cols)
                .map(|c| {
                    let mut row = vec![ONE_HOT_ABSENT_U8; nz_rows];
                    for (t, slot) in row.iter_mut().enumerate() {
                        // Exercise all-k=0 blocks, all-absent blocks, and mixed random patterns.
                        if c == 0 && (t / 64).is_multiple_of(3) {
                            *slot = 0;
                        } else if c == 1 && (t / 32).is_multiple_of(2) {
                            *slot = ONE_HOT_ABSENT_U8;
                        } else if (prng.next_u64() & 5) != 0 {
                            *slot = (prng.next_u64() % k_len as u64) as u8;
                        }
                    }
                    row
                })
                .collect();
            // Ensure an entire trailing column is all-absent in a sub-range.
            cols_u8[num_cols - 1][nz_rows / 2..].fill(ONE_HOT_ABSENT_U8);
            let oh = SparseOneHotWitness::from_u8(num_cols, t_len, k_len, nz_rows, cols_u8);
            let dense = oh.to_dense_i64(m_len);

            let mut tr = Transcript::new(b"u8_oh_test");
            let r_oh = challenge_q64_ext_vec(&mut tr, b"r", m_len.trailing_zeros() as usize);
            let claim_oh = eval_mle_i64_q64_lsb(&dense, &r_oh);

            for &tm in &[TailMode::Fanned, TailMode::Tucked] {
                let params = KestrelParams::setup_with_tail_mode_and_active(
                    &seed,
                    m_len,
                    KestrelProfile::Profile160,
                    1,
                    None,
                    tm,
                    None,
                    Some(active_sc),
                );
                let st_oh = commit_one_hot_inner(&params, &oh);
                let st_dn = commit_inner(&params, &dense);
                assert_eq!(
                    st_oh.commitment, st_dn.commitment,
                    "u8 one-hot commitment must match dense bit-exactly (K={k_len}, {tm:?})"
                );
                assert_eq!(st_oh.stage0_col_nodes, st_dn.stage0_col_nodes);

                let pf_oh = open_one_hot_with_seed_inner(
                    &params,
                    &st_oh,
                    &oh,
                    &r_oh,
                    claim_oh,
                    Some(&ext_seed),
                );
                let pf_dn =
                    open_with_seed_inner(&params, &st_dn, &dense, &r_oh, claim_oh, &ext_seed);
                assert_eq!(
                    pf_oh.to_bytes(),
                    pf_dn.to_bytes(),
                    "u8 one-hot proof must be byte-exact with dense (K={k_len}, {tm:?})"
                );
                verify_with_seed_inner(
                    &params,
                    &st_oh.commitment,
                    &r_oh,
                    claim_oh,
                    &pf_oh,
                    &ext_seed,
                )
                .expect("u8 one-hot proof must verify");
            }
        }

        // 2. Streaming `FlatWitness::Q64B8` with `vals.len() < domain_len`, sparse zeros, small
        //    deltas (`< 256`, upper limbs zero), and full `F_q` elements across standalone (both
        //    2-tier `2^18` and tail-only `2^12`) AND fused Stage-0!
        for &(domain_len, prefix_len) in &[(1usize << 9, 317usize), (1usize << 15, 19_300usize)] {
            let m_len = KR_ELL_G * domain_len;
            let mut vals_prefix = vec![0u64; prefix_len];
            for (i, slot) in vals_prefix.iter_mut().enumerate() {
                match i % 5 {
                    0 => *slot = 0,
                    1 => *slot = (i as u64 % 127) + 1, // small positive (upper 7 limbs zero)
                    2 => *slot = talon_math::field::q64::Q64_P - ((i as u64 % 63) + 1), // small negative
                    _ => *slot = q_canon(prng.next_u64()), // full 64-bit F_q
                }
            }
            let mut vals_full = vec![0u64; domain_len];
            vals_full[..prefix_len].copy_from_slice(&vals_prefix);
            let dense_b8 = decompose_q64_poly_b8(&vals_full);
            assert_eq!(dense_b8.len(), m_len);

            let mut tr = Transcript::new(b"q64_b8_test");
            let r_b8 = challenge_q64_ext_vec(&mut tr, b"r", m_len.trailing_zeros() as usize);
            let claim_b8 = eval_mle_i64_q64_lsb(&dense_b8, &r_b8);

            for &tm in &[TailMode::Fanned, TailMode::Tucked] {
                let params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    m_len,
                    KestrelProfile::Profile160,
                    2,
                    None,
                    tm,
                );
                let st_stream = commit_q64_b8_inner(&params, &vals_prefix, domain_len);
                let st_dense = commit_inner(&params, &dense_b8);
                assert_eq!(
                    st_stream.commitment, st_dense.commitment,
                    "Q64B8 commit must be bit-exact with dense (m_len={m_len}, {tm:?})"
                );
                assert_eq!(st_stream.stage0_col_nodes, st_dense.stage0_col_nodes);

                let pf_stream = open_q64_b8_with_seed_inner(
                    &params,
                    &st_stream,
                    &vals_prefix,
                    domain_len,
                    &r_b8,
                    claim_b8,
                    Some(&ext_seed),
                );
                let pf_dense =
                    open_with_seed_inner(&params, &st_dense, &dense_b8, &r_b8, claim_b8, &ext_seed);
                assert_eq!(
                    pf_stream.to_bytes(),
                    pf_dense.to_bytes(),
                    "Q64B8 proof must be byte-exact with dense (m_len={m_len}, {tm:?})"
                );
                verify_with_seed_inner(
                    &params,
                    &st_stream.commitment,
                    &r_b8,
                    claim_b8,
                    &pf_stream,
                    &ext_seed,
                )
                .expect("Q64B8 standalone proof must verify");
            }
        }

        // 3. Fused Stage-0 combining compact `u8` one-hot (`K = 16`, partial `nz_rows`) + streaming
        //    `FlatWitness::Q64B8` auxiliary (matching Jolt `OneHotTrace + FusedInc`!)
        let t_len = 1usize << 11;
        let k_len = 16usize;
        let num_cols = 20usize;
        let nz_rows = 1234usize;
        let main_m = num_cols.next_power_of_two() * t_len * k_len; // 2^20
        let main_act = num_cols * t_len * k_len;
        let cols_u8: Vec<Vec<u8>> = (0..num_cols)
            .map(|_| {
                (0..nz_rows)
                    .map(|_| {
                        if (prng.next_u64() & 3) != 0 {
                            (prng.next_u64() % k_len as u64) as u8
                        } else {
                            ONE_HOT_ABSENT_U8
                        }
                    })
                    .collect()
            })
            .collect();
        let main_oh = SparseOneHotWitness::from_u8(num_cols, t_len, k_len, nz_rows, cols_u8);
        let main_dense = main_oh.to_dense_i64(main_m);

        let aux_domain = 1usize << 15;
        let aux_m = KR_ELL_G * aux_domain; // 2^18
        let aux_vals: Vec<u64> = (0..21_000usize)
            .map(|i| {
                if i % 4 == 0 {
                    0
                } else {
                    q_canon(prng.next_u64())
                }
            })
            .collect();
        let mut aux_full = vec![0u64; aux_domain];
        aux_full[..aux_vals.len()].copy_from_slice(&aux_vals);
        let aux_dense = decompose_q64_poly_b8(&aux_full);

        let mut tr = Transcript::new(b"fused_u8_q64b8");
        let r_main = challenge_q64_ext_vec(&mut tr, b"rm", main_m.trailing_zeros() as usize);
        let r_aux = challenge_q64_ext_vec(&mut tr, b"ra", aux_m.trailing_zeros() as usize);
        let claim_main = eval_mle_i64_q64_lsb(&main_dense, &r_main);
        let claim_aux = eval_mle_i64_q64_lsb(&aux_dense, &r_aux);

        for &tm in &[TailMode::Fanned, TailMode::Tucked] {
            let main_p = KestrelParams::setup_with_tail_mode_and_active(
                &seed,
                main_m,
                KestrelProfile::Profile160,
                1,
                None,
                tm,
                None,
                Some(main_act),
            );
            let aux_p = KestrelParams::setup_with_tail_mode(
                &seed,
                aux_m,
                KestrelProfile::Profile160,
                2,
                None,
                tm,
            );
            let plan = plan_fused_stage0(&main_p, &[&aux_p]).expect("fused plan");
            let ov = if plan.joint_out_polys > main_p.stages[0].layout.out_polys {
                Some(KestrelParams::setup_fused_continuation(
                    &seed,
                    plan.joint_out_polys,
                    KestrelProfile::Profile160,
                    tm,
                ))
            } else {
                None
            };
            let main_st = commit_one_hot_inner(&main_p, &main_oh);
            let aux_st_stream = commit_q64_b8_inner(&aux_p, &aux_vals, aux_domain);
            let aux_st_dense = commit_inner(&aux_p, &aux_dense);
            assert_eq!(aux_st_stream.commitment, aux_st_dense.commitment);

            let pf_stream = open_fused_one_hot_with_seed_ext_inner(
                &main_p,
                ov.as_ref(),
                &main_st,
                &main_oh,
                &r_main,
                claim_main,
                &[FusedAuxOpenItem {
                    params: &aux_p,
                    state: &aux_st_stream,
                    witness: FlatWitness::Q64B8 {
                        vals: &aux_vals,
                        domain_len: aux_domain,
                    },
                    r_query: &r_aux,
                    claim: claim_aux,
                }],
                &ext_seed,
            );
            let pf_dense = open_fused_one_hot_with_seed_ext_inner(
                &main_p,
                ov.as_ref(),
                &main_st,
                &main_oh,
                &r_main,
                claim_main,
                &[FusedAuxOpenItem {
                    params: &aux_p,
                    state: &aux_st_dense,
                    witness: FlatWitness::I64(&aux_dense),
                    r_query: &r_aux,
                    claim: claim_aux,
                }],
                &ext_seed,
            );
            assert_eq!(
                pf_stream.to_bytes(),
                pf_dense.to_bytes(),
                "fused streaming Q64B8 + compact u8 one-hot must be byte-exact ({tm:?})"
            );
            let dec =
                KestrelProof::from_bytes_fused(&pf_stream.to_bytes(), &main_p, &plan, ov.as_ref())
                    .expect("wire decode");
            verify_fused_with_seed_ext_inner(
                &main_p,
                ov.as_ref(),
                &main_st.commitment,
                &r_main,
                claim_main,
                &[FusedAuxVerifyItem {
                    params: &aux_p,
                    commitment: &aux_st_stream.commitment,
                    r_query: &r_aux,
                    claim: claim_aux,
                }],
                &dec,
                &ext_seed,
            )
            .expect("fused streaming Q64B8 proof must verify");
        }
    }

    /// Audit v2 regression tests for HIGH-7 (no silent `.min(kappa)` rank clamp on outer
    /// commitments) and MED-7 (full per-stage parameter binding in `params_digest()` for
    /// `Compact32` and `Compact36` tails).
    #[test]
    fn test_audit_v2_high7_rank_and_med7_params_digest() {
        let seed = [0xA2u8; 32];

        // HIGH-7a: Large `stage1_kn_beta` forces outer Stage-0 commitment rank above `profile.kappa()`.
        // Verify rank auto-scales cleanly, meets strict Profile128 Core-SVP (>= 116b PQ / >= 128b cl),
        // and roundtrips commit -> open -> wire -> verify end-to-end.
        let m_len = 1usize << 18;
        let large_b1 = 1u128 << 34;
        let p_high7 = KestrelParams::setup_with_tail_mode(
            &seed,
            m_len,
            KestrelProfile::Profile128,
            2,
            Some(large_b1),
            TailMode::Fanned,
        );
        assert!(
            p_high7.commit_kappa() > p_high7.profile.kappa(),
            "HIGH-7: expected commit_kappa ({}) > profile.kappa() ({}) for large stage1_kn_beta",
            p_high7.commit_kappa(),
            p_high7.profile.kappa()
        );
        let (pq, cl) = p_high7.core_svp_bits();
        assert!(
            pq >= 116.0 && cl >= 128.0,
            "HIGH-7: Profile128 fell below 116b PQ / 128b cl (got {pq:.1}b/{cl:.1}b)"
        );

        let w: Vec<i64> = (0..m_len).map(|i| ((i as i64 * 13) % 17) - 8).collect();
        let st = commit_inner(&p_high7, &w);
        assert_eq!(st.commitment.root.kappa(), p_high7.commit_kappa());
        let mut tr_q = Transcript::new(b"high7_e2e");
        let r_q = challenge_q64_ext_vec(&mut tr_q, b"rq", p_high7.mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);
        let proof = open_inner(&p_high7, &st, &w, &r_q, claim);
        let bytes = proof.to_bytes();
        let dec = KestrelProof::from_bytes(&bytes, &p_high7).expect("HIGH-7 wire decode");
        verify_inner(&p_high7, &st.commitment, &r_q, claim, &dec)
            .expect("HIGH-7 proof with expanded commit_kappa must verify");

        // HIGH-7b: Huge witness size M = 2^30 with Profile128 + stage1_kn_beta never silently clamps.
        let p_big = KestrelParams::setup_with_tail_mode(
            &seed,
            1usize << 30,
            KestrelProfile::Profile128,
            2,
            Some(1u128 << 33),
            TailMode::Tucked,
        );
        let (pq_big, cl_big) = p_big.core_svp_bits();
        assert!(
            pq_big >= 116.0 && cl_big >= 128.0,
            "HIGH-7b: M=2^30 Profile128 fell below 116b PQ / 128b cl (got {pq_big:.1}b/{cl_big:.1}b)"
        );

        // MED-7a: Compact32 per-stage fields must all influence `params_digest()`.
        let base_c32 = KestrelParams::setup_with_tail_mode(
            &seed,
            1usize << 22,
            KestrelProfile::Profile128,
            2,
            None,
            TailMode::Compact32,
        );
        let ct32 = base_c32
            .compact32_tail
            .as_ref()
            .expect("compact32_tail present");
        assert!(
            !ct32.stages.is_empty(),
            "MED-7a requires non-empty Compact32 tail stages"
        );
        let d_c32 = base_c32.params_digest();

        for mutator in [
            Box::new(|p: &mut KestrelParams| p.compact32_tail.as_mut().unwrap().limb_bits += 1)
                as Box<dyn Fn(&mut KestrelParams)>,
            Box::new(|p: &mut KestrelParams| p.compact32_tail.as_mut().unwrap().stages[0].k1 += 1),
            Box::new(|p: &mut KestrelParams| p.compact32_tail.as_mut().unwrap().stages[0].k2 += 1),
            Box::new(|p: &mut KestrelParams| p.compact32_tail.as_mut().unwrap().stages[0].k_z += 1),
            Box::new(|p: &mut KestrelParams| {
                p.compact32_tail.as_mut().unwrap().stages[0].beta_w += 1
            }),
            Box::new(|p: &mut KestrelParams| {
                p.compact32_tail.as_mut().unwrap().stages[0].beta_next += 1
            }),
            Box::new(|p: &mut KestrelParams| {
                p.compact32_tail.as_mut().unwrap().stages[0].max_row_fill += 1
            }),
        ] {
            let mut mutated = base_c32.clone();
            mutator(&mut mutated);
            mutated.refresh_params_digest();
            assert_ne!(
                mutated.params_digest(),
                d_c32,
                "MED-7a: Compact32 per-stage mutation did not change params_digest"
            );
        }

        // MED-7b: Compact36 per-stage fields must all influence `params_digest()`.
        let base_c36 = KestrelParams::setup_with_tail_mode(
            &seed,
            1usize << 22,
            KestrelProfile::Profile128,
            2,
            None,
            TailMode::Compact36,
        );
        let ct36 = base_c36
            .compact_tail
            .as_ref()
            .expect("compact_tail present");
        assert!(
            !ct36.stages.is_empty(),
            "MED-7b requires non-empty Compact36 tail stages"
        );
        let d_c36 = base_c36.params_digest();

        for mutator in [
            Box::new(|p: &mut KestrelParams| p.compact_tail.as_mut().unwrap().stages[0].k1 += 1)
                as Box<dyn Fn(&mut KestrelParams)>,
            Box::new(|p: &mut KestrelParams| p.compact_tail.as_mut().unwrap().stages[0].k2 += 1),
            Box::new(|p: &mut KestrelParams| p.compact_tail.as_mut().unwrap().stages[0].k_z += 1),
            Box::new(|p: &mut KestrelParams| {
                p.compact_tail.as_mut().unwrap().stages[0].beta_w += 1
            }),
            Box::new(|p: &mut KestrelParams| {
                p.compact_tail.as_mut().unwrap().stages[0].beta_next += 1
            }),
        ] {
            let mut mutated = base_c36.clone();
            mutator(&mut mutated);
            mutated.refresh_params_digest();
            assert_ne!(
                mutated.params_digest(),
                d_c36,
                "MED-7b: Compact36 per-stage mutation did not change params_digest"
            );
        }
    }

    #[test]
    fn test_kestrel_nist3_security_and_e2e() {
        use crate::{
            commit_i8, commit_i32_b16, gadget_b16_point_i32, open_i8, open_i32_b16, verify,
        };
        use talon_math::config::ProverConfig;
        use talon_math::field::q64::{eval_mle_i8_q64_lsb, eval_mle_i32_q64_lsb};

        let seed = [0x33u8; 32];
        // 1. Audit Core-SVP >= (169b PQ, 186b Cl) across all tail modes, witness encodings, and scales.
        for tail in [
            TailMode::Fanned,
            TailMode::Tucked,
            TailMode::Compact32,
            TailMode::Compact36,
        ] {
            for &ell_w in &[1usize, 2, 4] {
                for &mu in &[18usize, 22, 26, 28, 30] {
                    let m_len = 1usize << mu;
                    let beta_w_ov = if ell_w == 4 {
                        let rms16 = 32_768.0f64 / 3.0f64.sqrt();
                        Some(((32.0 * (m_len as f64)).sqrt() * rms16 * 1.10).ceil() as u128)
                    } else {
                        None
                    };
                    let p = KestrelParams::setup_with_tail_mode_and_beta_w(
                        &seed,
                        m_len,
                        KestrelProfile::Nist3,
                        ell_w,
                        None,
                        tail,
                        beta_w_ov,
                    );
                    let (pq, cl) = p.core_svp_bits();
                    assert!(
                        pq >= 169.0 && cl >= 186.0,
                        "Nist3 Core-SVP below Cat. 3 for tail={tail:?} ell_w={ell_w} mu={mu}: pq={pq:.2} cl={cl:.2}"
                    );
                }
            }
        }

        // 2. Verify domain separation & PLAN_CACHE non-collision against Profile192.
        let p192 = KestrelParams::setup_tucked(&seed, 1 << 22, KestrelProfile::Profile192, 2, None);
        let pn3 = KestrelParams::setup_tucked(&seed, 1 << 22, KestrelProfile::Nist3, 2, None);
        assert_ne!(p192.params_digest(), pn3.params_digest());
        let (pq_192, _) = p192.core_svp_bits();
        let (pq_n3, cl_n3) = pn3.core_svp_bits();
        assert!(pq_n3 >= 169.0 && cl_n3 >= 186.0 && pq_n3 > pq_192);

        // 3. End-to-end commit/open/wire/verify + tamper rejection for Nist3 (Fanned & Tucked, i8 & i32_b16).
        let cfg = ProverConfig::with_threads(2);
        let mu = 18usize;
        let m = 1usize << mu;
        let w_i8: Vec<i8> = (0..m).map(|i| (i.wrapping_mul(37)) as i8).collect();
        let r: Vec<Q64Ext> = (0..mu)
            .map(|i| Q64Ext {
                c0: (i as u64 + 17) * 997,
                c1: (i as u64 + 31) * 1301,
            })
            .collect();
        let claim_i8 = eval_mle_i8_q64_lsb(&w_i8, &r);
        for tail in [TailMode::Fanned, TailMode::Tucked] {
            let p =
                KestrelParams::setup_with_tail_mode(&seed, m, KestrelProfile::Nist3, 2, None, tail);
            let st = commit_i8(&p, &w_i8, &cfg);
            let pf = open_i8(&p, &st, &w_i8, &r, claim_i8, &cfg);
            let bytes = pf.to_bytes();
            let dec = KestrelProof::from_bytes(&bytes, &p).expect("nist3 i8 decode");
            verify(&p, &st.commitment, &r, claim_i8, &dec, &cfg).expect("nist3 i8 verify");
            let bad = Q64Ext {
                c0: claim_i8.c0.wrapping_add(1),
                c1: claim_i8.c1,
            };
            assert!(verify(&p, &st.commitment, &r, bad, &dec, &cfg).is_err());
        }

        // 4. Zero-materialization 32-bit (ell_w = 4) Nist3 e2e round-trip (Fanned & Tucked).
        let m32 = 1usize << 17;
        let n_sc = 2 * m32;
        let w_i32: Vec<i32> = (0..m32)
            .map(|i| ((i as u32).wrapping_mul(2654435761)) as i32)
            .collect();
        let r32 = &r[..17];
        let (r_gad, c16) = gadget_b16_point_i32();
        let mut r_full = r32.to_vec();
        r_full.push(r_gad);
        let claim32 = eval_mle_i32_q64_lsb(&w_i32, r32).mul(c16);
        let rms16 = 32_768.0f64 / 3.0f64.sqrt();
        let bw = ((32.0 * (n_sc as f64)).sqrt() * rms16 * 1.10).ceil() as u128;
        for tail in [TailMode::Fanned, TailMode::Tucked] {
            let p = KestrelParams::setup_with_tail_mode_and_beta_w(
                &seed,
                n_sc,
                KestrelProfile::Nist3,
                4,
                None,
                tail,
                Some(bw),
            );
            let st = commit_i32_b16(&p, &w_i32, &cfg);
            let pf = open_i32_b16(&p, &st, &w_i32, &r_full, claim32, &cfg);
            let bytes = pf.to_bytes();
            let dec = KestrelProof::from_bytes(&bytes, &p).expect("nist3 i32 decode");
            verify(&p, &st.commitment, &r_full, claim32, &dec, &cfg).expect("nist3 i32 verify");
        }
    }
}
