//! Top-level `TailMode::Compact32` precommit, prove, and verify protocol entry points.

use super::params::*;
use super::stage::*;
use super::wire::*;
use super::C32_ELL_W;

use talon_math::config::{par_for_chunks_mut, par_join};
use talon_math::field::q64::Q64Ext;
use talon_math::projections::bin1::{
    dot_eta_y_bin1_q32, Bin1Proj256, BIN1_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::projections::kane_nelson::{absorb_kn_y, l2_norm_sq_i64};
use talon_math::ring::r64_q32::{
    build_eq_table_q32_lsb, challenge64_mac_q32, challenge64_mac_q32_ext4, challenge_q32_ext4, challenge_q32_ext4_vec,
    prove_deg2_q32_small, verify_deg2_q32, Q32Ext4,
};
use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_LOG_D};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::tail::{
    compute_limb_dots, verify_limb_recombination_q64,
    Q32SisNode,
};


// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

pub fn precommit_compact32_tail(
    params: &Compact32TailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (Compact32PreCommit, Bin1Proj256) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = if let Some(st0) = params.stages.first() {
        commit_c32_stage_t(st0, w0)
    } else {
        (params.leaf_tree.commit_i64(w0), Vec::new())
    };
    u_init.absorb_into(b"c32_u_init", tr);

    let (bin1_0, y_0) =
        Bin1Proj256::sample_and_apply_resampled(tr, b"c32_b0", w0, params.n_scalars, params.beta_0);
    tr.absorb_bytes(b"c32_n0", &bin1_0.nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &y_0, tr);

    (
        Compact32PreCommit {
            u_init,
            stage0_t_hat,
            y0_nonce: bin1_0.nonce,
            y_0,
        },
        bin1_0,
    )
}

pub fn verify_precommit_compact32_tail(
    params: &Compact32TailParams,
    proof: &Compact32TailProof,
    tr: &mut Transcript,
) -> Result<Bin1Proj256, VerifyError> {
    let init_kappa = params
        .stages
        .first()
        .map(|s| s.k2)
        .unwrap_or(params.leaf_kappa);
    if proof.u_init.kappa() != init_kappa {
        return Err(VerifyError::CommitmentMismatch("compact32: u_init rank mismatch"));
    }
    if proof.y_0.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch("compact32: y_0 length mismatch"));
    }
    proof.u_init.absorb_into(b"c32_u_init", tr);
    let seed0 = tr.challenge_seed(b"c32_b0");
    let bin1_0 = Bin1Proj256::from_seed_and_nonce(seed0, proof.y0_nonce, params.n_scalars);
    tr.absorb_bytes(b"c32_n0", &proof.y0_nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &proof.y_0, tr);
    let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(params.beta_0.saturating_mul(params.beta_0));
    if l2_norm_sq_i64(&proof.y_0) > max_sq {
        return Err(VerifyError::CommitmentMismatch("compact32: y_0 Bin1 norm bound exceeded"));
    }
    Ok(bin1_0)
}

pub fn prove_compact32_tail(
    params: &Compact32TailParams,
    pre: Compact32PreCommit,
    bin1_0: &Bin1Proj256,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> Compact32TailProof {
    // 1. Exact Limb Bridge (4-bit or 5-bit) + Bin1_0 sumcheck over F_{q_{32}^4}
    let total_limbs = 2 * params.limbs_per_coord;
    let (eq_q64, limb_dots) =
        compute_limb_dots(r_q64, w0, params.limb_bits, params.limbs_per_coord);
    absorb_kn_y(b"c32_limbs", &limb_dots, tr);
    let rhos = challenge_q32_ext4_vec(tr, b"c32_rhos", total_limbs);
    let eta_0 = challenge_q32_ext4_vec(tr, b"c32_eta0", BIN1_OUT);
    let gamma_0 = challenge_q32_ext4(tr, b"c32_gam0");

    let mut l0 = build_limb_linear_vec(&eq_q64, &rhos, params.limb_bits, params.limbs_per_coord);
    bin1_0.add_scaled_transpose_into_q32(&mut l0, &eta_0, gamma_0);
    let (limb_sc, mut cur_r) = prove_deg2_q32_small(w0, l0, tr, b"c32_limb_sc");

    // 2. Compact 2-tier Kestrel stages (R0, R1, R2)
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q32(&cur_w, st.n_i, st.r_active, r_col);
        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        let w_hat = fold_and_decompose_w_q32(&cur_w, st.n_i, st.r_active, &cs);

        let mut s_next = vec![0i64; st.out_polys * R64_D];
        for wb in &st.w_blocks {
            let src_lo = wb.col_start * C32_ELL_W * R64_D;
            let len = wb.col_len * C32_ELL_W * R64_D;
            let dst_lo = wb.blk.offset * R64_D;
            s_next[dst_lo..dst_lo + len].copy_from_slice(&w_hat[src_lo..src_lo + len]);
        }
        for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
            let tree_off = st.t_tree_offsets[blk_idx];
            for p_rel in 0..blk.size {
                let dst = (blk.offset + p_rel) * R64_D;
                s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[tree_off + p_rel]);
            }
        }
        write_decomposed_zs_q32_into(st, &zs, &mut s_next);

        let (u_next, next_t_hat) = if idx + 1 < params.stages.len() {
            commit_c32_stage_t(&params.stages[idx + 1], &s_next)
        } else {
            (params.leaf_tree.commit_i64(&s_next), Vec::new())
        };
        u_next.absorb_into(b"c32_u_next", tr);

        let bin1_len = if idx + 1 < params.stages.len() {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let (bin1_next, y_next) =
            Bin1Proj256::sample_and_apply_resampled(tr, b"c32_bn", &s_next, bin1_len, st.beta_next);
        tr.absorb_bytes(b"c32_nn", &bin1_next.nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &y_next, tr);

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let l_vec = build_c32_bridge_linear_vec(
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q32_small(&s_next, l_vec, tr, b"c32_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(Compact32StageProof {
            u_next,
            y_nonce: bin1_next.nonce,
            y_next,
            bridge_sc,
        });
    }

    // 3. Final Balanced 4-Row 1-Tier Tree-Ajtai Leaf (`leaf_active_polys` nonzero cols per chunk!)
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    let active_polys = params.leaf_active_polys;
    let sub_tree = params.leaf_tree.subtree(stride_polys);
    let chunk_scalars = stride_polys * R64_D;
    let active_scalars = active_polys * R64_D;

    let leaf_chunk_nodes: Vec<Q32SisNode> = (0..ar.saturating_sub(1))
        .map(|j| sub_tree.commit_i64(&cur_w[j * chunk_scalars..j * chunk_scalars + active_scalars]))
        .collect();
    for u in &leaf_chunk_nodes {
        u.absorb_into(b"c32_lu", tr);
    }

    let log_sub = stride_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let leaf_chunk_zs = compute_stage_zs_q32(&cur_w, stride_polys, ar, r_col);
    absorb_z_polys_q32(b"c32_lz", &leaf_chunk_zs, tr);

    let cs_leaf = Challenge64::sample_vec(tr, b"c32_lc", ar.saturating_sub(1));
    let mut leaf = cur_w[..active_scalars].to_vec();
    if ar > 1 {
        par_for_chunks_mut(&mut leaf, R64_D, |rho, dst_slice| {
            let mut dst = [0i64; R64_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R64_D;
            for j in 1..ar {
                let src = &cur_w[j * chunk_scalars + row_off..j * chunk_scalars + row_off + R64_D];
                cs_leaf[j - 1].mac_i64(&mut dst, src);
            }
            dst_slice.copy_from_slice(&dst);
        });
    }

    Compact32TailProof {
        u_init: pre.u_init,
        y0_nonce: pre.y0_nonce,
        y_0: pre.y_0,
        limb_dots,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_chunk_zs,
        leaf,
    }
}

pub fn verify_compact32_tail(
    params: &Compact32TailParams,
    bin1_0: &Bin1Proj256,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &Compact32TailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("compact32: stage count mismatch"));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity
    {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf chunk count mismatch"));
    }
    if proof.leaf.len() != params.leaf_active_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf length mismatch"));
    }

    // 1. Verify Exact Limb Bridge (4-bit or 5-bit)
    let total_limbs = 2 * params.limbs_per_coord;
    if proof.limb_dots.len() != total_limbs {
        return Err(VerifyError::CommitmentMismatch("compact32: limb dot count mismatch"));
    }
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::CommitmentMismatch("compact32: limb dot exceeds no-wrap bound"));
        }
    }
    if !verify_limb_recombination_q64(
        &proof.limb_dots,
        claim_q64,
        params.limb_bits,
        params.limbs_per_coord,
    ) {
        return Err(VerifyError::CommitmentMismatch("compact32: limb recombination mod q64 failed"));
    }
    absorb_kn_y(b"c32_limbs", &proof.limb_dots, tr);
    let rhos = challenge_q32_ext4_vec(tr, b"c32_rhos", total_limbs);
    let eta_0 = challenge_q32_ext4_vec(tr, b"c32_eta0", BIN1_OUT);
    let gamma_0 = challenge_q32_ext4(tr, b"c32_gam0");

    let mut rhs0 = Q32Ext4::ZERO;
    for k in 0..total_limbs {
        rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
    }
    rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_bin1_q32(&eta_0, &proof.y_0)));

    let mu0 = params.n_scalars.trailing_zeros() as usize;
    let (mut cur_r, mut cur_claim, final_b0) =
        verify_deg2_q32(rhs0, mu0, &proof.limb_sc, tr, b"c32_limb_sc")
            .map_err(VerifyError::SumcheckFailed)?;
    let (v_limb, v_bin0) = par_join(
        || {
            eval_limb_linear_at(
                r_q64,
                &rhos,
                &cur_r,
                params.limb_bits,
                params.limbs_per_coord,
            )
        },
        || bin1_0.eval_transpose_at_q32(&eta_0, &cur_r),
    );
    let exp_b0 = v_limb.add(gamma_0.mul(v_bin0));
    if final_b0 != exp_b0 {
        return Err(VerifyError::CommitmentMismatch("compact32: limb sumcheck final_b mismatch"));
    }

    // 2. Verify Compact 2-tier stages
    let mut cur_u = proof.u_init.clone();
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let next_kappa = if idx + 1 < params.stages.len() {
            params.stages[idx + 1].k2
        } else {
            params.leaf_kappa
        };
        if st_proof.u_next.kappa() != next_kappa {
            return Err(VerifyError::CommitmentMismatch("compact32: u_next rank mismatch"));
        }
        if st_proof.y_next.len() != BIN1_OUT {
            return Err(VerifyError::CommitmentMismatch("compact32: y_next length mismatch"));
        }
        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        st_proof.u_next.absorb_into(b"c32_u_next", tr);

        let bin1_len = if idx + 1 < params.stages.len() {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let seed_n = tr.challenge_seed(b"c32_bn");
        let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
        tr.absorb_bytes(b"c32_nn", &st_proof.y_nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &st_proof.y_next, tr);
        let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(st.beta_next.saturating_mul(st.beta_next));
        if l2_norm_sq_i64(&st_proof.y_next) > max_sq {
            return Err(VerifyError::CommitmentMismatch("compact32: stage Bin1 norm bound exceeded"));
        }

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let rhs = cur_u
            .dot_q32_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_bin1_q32(&eta_next, &st_proof.y_next)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q32(rhs, mu_next, &st_proof.bridge_sc, tr, b"c32_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_c32_bridge_linear_at(
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta_next,
            gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch("compact32: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Balanced 4-Row 1-Tier Leaf
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    let sub_tree = params.leaf_tree.subtree(stride_polys);
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa {
            return Err(VerifyError::CommitmentMismatch("compact32: leaf chunk rank mismatch"));
        }
        u.absorb_into(b"c32_lu", tr);
    }

    let all_nodes: Vec<Q32SisNode> = match ar {
        1 => vec![cur_u.clone()],
        2 => {
            let top = params.leaf_tree.tree_depth - 1;
            let u0 = &proof.leaf_chunk_nodes[0];
            let u1 = cur_u.sub(&params.leaf_tree.apply_m0_node(top, u0));
            vec![u0.clone(), u1]
        }
        4 => {
            let top = params.leaf_tree.tree_depth - 1;
            let u0 = &proof.leaf_chunk_nodes[0];
            let u1 = &proof.leaf_chunk_nodes[1];
            let u2 = &proof.leaf_chunk_nodes[2];
            let u01 = params.leaf_tree.combine_nodes(top - 1, u0, u1);
            let u23 = cur_u.sub(&params.leaf_tree.apply_m0_node(top, &u01));
            let u3 = u23.sub(&params.leaf_tree.apply_m0_node(top - 1, u2));
            vec![u0.clone(), u1.clone(), u2.clone(), u3]
        }
        _ => return Err(VerifyError::InvalidDimension("compact32: unsupported leaf arity")),
    };

    absorb_z_polys_q32(b"c32_lz", &proof.leaf_chunk_zs, tr);

    let log_sub = stride_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let eq_coef = build_eq_table_q32_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q32_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q32Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q32Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(proof.leaf_chunk_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf Z_j evaluation mismatch"));
    }

    let cs_leaf = Challenge64::sample_vec(tr, b"c32_lc", ar.saturating_sub(1));
    if l2_norm_sq_i64(&proof.leaf) > params.leaf_beta.saturating_mul(params.leaf_beta) {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf L2 norm exceeded"));
    }

    let mut expected_u = all_nodes[0].clone();
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            challenge64_mac_q32(&cs_leaf[j - 1], &mut expected_u.polys[row], &all_nodes[j].polys[row]);
        }
    }
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let (got_u, got_zs) = par_join(
        || sub_tree.commit_i64(&proof.leaf),
        || compute_stage_zs_q32(&proof.leaf, stride_polys, 1, r_col),
    );
    if got_u != expected_u {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf Ajtai opening mismatch"));
    }

    let mut expected_z = proof.leaf_chunk_zs[0];
    for j in 1..ar {
        challenge64_mac_q32_ext4(&cs_leaf[j - 1], &mut expected_z, &proof.leaf_chunk_zs[j]);
    }
    let got_z = got_zs[0];
    if got_z != expected_z {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf folded evaluation mismatch"));
    }

    Ok(())
}

