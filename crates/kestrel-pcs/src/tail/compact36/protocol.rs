//! Top-level `TailMode::Compact36` precommit, prove, and verify protocol entry points.

use super::params::*;
use super::stage::*;
use super::tree::*;
use super::wire::*;

use talon_math::config::par_for_chunks_mut;
use talon_math::field::q64::Q64Ext;
use talon_math::projections::kane_nelson::{
    absorb_kn_y, dot_eta_y_q36, l2_norm_sq_i64, Kn32x32, KN_COMPLETENESS_FACTOR, KN_OUT,
};
use talon_math::ring::r64_q36::{
    build_eq_table_q36_lsb, challenge_q36_ext4, challenge_q36_ext4_vec,
    prove_deg2_q36_small, verify_deg2_q36, Challenge64, Q36Ext4, R64_D, R64_LOG_D,
};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;


// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

/// Step A (called BEFORE the final outer 64-bit Kestrel bridge sumcheck):
/// Pre-commit `w0` (`N_0` signed integers) into the 36-bit tail (`u_init`), absorb `u_init`,
/// compute 1-shot `KN(32, 32)` projection `y_0`, and absorb `y_0` into `tr`.
pub fn precommit_compact_tail(
    params: &CompactTailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (CompactPreCommit, Kn32x32) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = if let Some(st0) = params.stages.first() {
        commit_compact_stage_t(st0, w0)
    } else {
        (params.leaf_tree.commit_i64(w0), Vec::new())
    };
    u_init.absorb_into(b"ct_u_init", tr);

    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    let y_0 = kn_0.apply_i64(w0);
    absorb_kn_y(b"ct_y0", &y_0, tr);

    (
        CompactPreCommit {
            u_init,
            stage0_t_hat,
            y_0,
        },
        kn_0,
    )
}

/// Verifier counterpart of [`precommit_compact_tail`]: absorb `u_init`, sample `kn_0`,
/// absorb `y_0`, and check `||y_0||_2 <= 10 * beta_0` (1-shot Lean `Theorem 3.4` bound!).
pub fn verify_precommit_compact_tail(
    params: &CompactTailParams,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<Kn32x32, VerifyError> {
    let init_kappa = params
        .stages
        .first()
        .map(|s| s.k2)
        .unwrap_or(params.leaf_kappa);
    if proof.u_init.kappa() != init_kappa {
        return Err(VerifyError::CommitmentMismatch("compact_tail: u_init rank mismatch"));
    }
    if proof.y_0.len() != KN_OUT {
        return Err(VerifyError::CommitmentMismatch("compact_tail: y_0 length mismatch"));
    }
    proof.u_init.absorb_into(b"ct_u_init", tr);
    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    absorb_kn_y(b"ct_y0", &proof.y_0, tr);
    let max_l2 = KN_COMPLETENESS_FACTOR * params.beta_0;
    if l2_norm_sq_i64(&proof.y_0) > max_l2.saturating_mul(max_l2) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: y_0 KN norm bound exceeded"));
    }
    Ok(kn_0)
}

/// Step B (Prover): Given `w0` bound by `pre`, `kn_0`, and the 64-bit MLE claim
/// `(r_q64, claim_q64)`, run the Exact Limb Bridge + `R0` + `R1` + `1T-LEAF`!
pub fn prove_compact_tail(
    params: &CompactTailParams,
    pre: CompactPreCommit,
    kn_0: &Kn32x32,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> CompactTailProof {
    // 1. Exact Limb Bridge (`16` integer dot products + batched F_{q36^4} sumcheck with `kn_0`)
    let (eq_q64, limb_dots) = compute_limb_dots(r_q64, w0);
    absorb_kn_y(b"ct_limbs", &limb_dots, tr);
    let rhos = challenge_q36_ext4_vec(tr, b"ct_rhos", 16);
    let eta_0 = challenge_q36_ext4_vec(tr, b"ct_eta0", KN_OUT);
    let gamma_0 = challenge_q36_ext4(tr, b"ct_gam0");

    let mut l0 = build_limb_linear_vec(&eq_q64, &rhos);
    kn_0.add_scaled_transpose_into_q36(&mut l0, &eta_0, gamma_0);
    let (limb_sc, mut cur_r) = prove_deg2_q36_small(w0, l0, tr, b"ct_limb_sc");

    // 2. Compact 2-tier Kestrel stages (R0, R1)
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q36(&cur_w, st.n_i, st.r_active, r_col);
        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        let w_hat = fold_and_decompose_w_q36(&cur_w, st.n_i, st.r_active, &cs);

        // Assemble S_next (`out_polys * 64` scalars)
        let mut s_next = vec![0i64; st.out_polys * R64_D];
        let w_off = st.w_block.offset * R64_D;
        s_next[w_off..w_off + w_hat.len()].copy_from_slice(&w_hat);
        for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
            let tree_off = st.t_tree_offsets[blk_idx];
            for p_rel in 0..blk.size {
                let dst = (blk.offset + p_rel) * R64_D;
                s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[tree_off + p_rel]);
            }
        }
        write_decomposed_zs_into(st, &zs, &mut s_next);

        let (u_next, next_t_hat) = if idx + 1 < params.stages.len() {
            commit_compact_stage_t(&params.stages[idx + 1], &s_next)
        } else {
            (params.leaf_tree.commit_i64(&s_next), Vec::new())
        };
        u_next.absorb_into(b"ct_u_next", tr);

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        let y_next = kn_next.apply_i64(&s_next);
        absorb_kn_y(b"ct_y_next", &y_next, tr);

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let l_vec = build_compact_bridge_linear_vec(
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q36_small(&s_next, l_vec, tr, b"ct_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(CompactStageProof {
            u_next,
            y_next,
            bridge_sc,
        });
    }

    // 3. Final 1-tier Tree-Ajtai Leaf (`leaf_arity`-way fold)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    let sub_tree = params.leaf_tree.subtree(sub_polys);
    let chunk_scalars = sub_polys * R64_D;

    let leaf_chunk_nodes: Vec<Q36SisNode> = (0..ar.saturating_sub(1))
        .map(|j| sub_tree.commit_i64(&cur_w[j * chunk_scalars..(j + 1) * chunk_scalars]))
        .collect();
    for u in &leaf_chunk_nodes {
        u.absorb_into(b"ct_lu", tr);
    }

    let log_sub = sub_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let leaf_chunk_zs = compute_stage_zs_q36(&cur_w, sub_polys, ar, r_col);
    absorb_z_polys_q36(b"ct_lz", &leaf_chunk_zs, tr);

    let cs_leaf = Challenge64::sample_vec(tr, b"ct_lc", ar.saturating_sub(1));
    let mut leaf = cur_w[..chunk_scalars].to_vec();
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

    CompactTailProof {
        u_init: pre.u_init,
        y_0: pre.y_0,
        limb_dots,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_chunk_zs,
        leaf,
    }
}

/// Step B (Verifier): Verify the Exact Limb Bridge + `R0` + `R1` + `1T-LEAF`.
pub fn verify_compact_tail(
    params: &CompactTailParams,
    kn_0: &Kn32x32,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("compact_tail: stage count mismatch"));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity
    {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf chunk count mismatch"));
    }
    if proof.leaf.len() != params.leaf_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf length mismatch"));
    }

    // 1. Verify Exact Limb Bridge
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::CommitmentMismatch("compact_tail: limb dot exceeds no-wrap bound"));
        }
    }
    if !verify_limb_recombination_q64(&proof.limb_dots, claim_q64) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: limb recombination mod q64 failed"));
    }
    absorb_kn_y(b"ct_limbs", &proof.limb_dots, tr);
    let rhos = challenge_q36_ext4_vec(tr, b"ct_rhos", 16);
    let eta_0 = challenge_q36_ext4_vec(tr, b"ct_eta0", KN_OUT);
    let gamma_0 = challenge_q36_ext4(tr, b"ct_gam0");

    let mut rhs0 = Q36Ext4::ZERO;
    for k in 0..16 {
        rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
    }
    rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_q36(&eta_0, &proof.y_0)));

    let mu0 = params.n_scalars.trailing_zeros() as usize;
    let (mut cur_r, mut cur_claim, final_b0) =
        verify_deg2_q36(rhs0, mu0, &proof.limb_sc, tr, b"ct_limb_sc")
            .map_err(VerifyError::SumcheckFailed)?;
    let exp_b0 = eval_limb_linear_at(r_q64, &rhos, &cur_r)
        .add(gamma_0.mul(kn_0.eval_transpose_at_q36(&eta_0, &cur_r)));
    if final_b0 != exp_b0 {
        return Err(VerifyError::CommitmentMismatch("compact_tail: limb sumcheck final_b mismatch"));
    }

    // 2. Verify Compact 2-tier Kestrel stages
    let mut cur_u = proof.u_init.clone();
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let next_kappa = if idx + 1 < params.stages.len() {
            params.stages[idx + 1].k2
        } else {
            params.leaf_kappa
        };
        if st_proof.u_next.kappa() != next_kappa {
            return Err(VerifyError::CommitmentMismatch("compact_tail: u_next rank mismatch"));
        }
        if st_proof.y_next.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch("compact_tail: y_next length mismatch"));
        }
        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        st_proof.u_next.absorb_into(b"ct_u_next", tr);

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        absorb_kn_y(b"ct_y_next", &st_proof.y_next, tr);
        let max_l2 = KN_COMPLETENESS_FACTOR * st.beta_next;
        if l2_norm_sq_i64(&st_proof.y_next) > max_l2.saturating_mul(max_l2) {
            return Err(VerifyError::CommitmentMismatch("compact_tail: stage KN norm bound exceeded"));
        }

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let rhs = cur_u
            .dot_q36_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_q36(&eta_next, &st_proof.y_next)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q36(rhs, mu_next, &st_proof.bridge_sc, tr, b"ct_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_compact_bridge_linear_at(
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch("compact_tail: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify 1-tier Tree-Ajtai Leaf (`leaf_arity`-way fold)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    let sub_tree = params.leaf_tree.subtree(sub_polys);
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa {
            return Err(VerifyError::CommitmentMismatch("compact_tail: leaf chunk rank mismatch"));
        }
        u.absorb_into(b"ct_lu", tr);
    }

    // Derive final chunk commitment `u_{ar-1}` from `cur_u` using `combine = M_{lvl,0} * left + right`!
    let all_nodes: Vec<Q36SisNode> = match ar {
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
        _ => return Err(VerifyError::InvalidDimension("compact_tail: unsupported leaf arity")),
    };

    absorb_z_polys_q36(b"ct_lz", &proof.leaf_chunk_zs, tr);

    // Check sum_j eq(r_row)_j * <Z_j, eq(r_coef)> == cur_claim
    let log_sub = sub_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let eq_coef = build_eq_table_q36_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q36_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q36Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q36Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(proof.leaf_chunk_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf Z_j evaluation mismatch"));
    }

    let cs_leaf = Challenge64::sample_vec(tr, b"ct_lc", ar.saturating_sub(1));

    // Check L2 norm of leaf
    if l2_norm_sq_i64(&proof.leaf) > params.leaf_beta.saturating_mul(params.leaf_beta) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf L2 norm exceeded"));
    }

    // Check sub_tree.commit_i64(&proof.leaf) == u_0 + sum_{j=1}^{ar-1} c_{j-1} * u_j
    let mut expected_u = all_nodes[0].clone();
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            cs_leaf[j - 1].mac_q36(&mut expected_u.polys[row], &all_nodes[j].polys[row]);
        }
    }
    let got_u = sub_tree.commit_i64(&proof.leaf);
    if got_u != expected_u {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf Ajtai opening mismatch"));
    }

    // Check sum_k eq(r_col)_k * leaf[k](X) == Z_0(X) + sum_{j=1}^{ar-1} c_{j-1}(X) * Z_j(X)
    let mut expected_z = proof.leaf_chunk_zs[0];
    for j in 1..ar {
        cs_leaf[j - 1].mac_q36_ext4(&mut expected_z, &proof.leaf_chunk_zs[j]);
    }
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let got_z = compute_stage_zs_q36(&proof.leaf, sub_polys, 1, r_col)[0];
    if got_z != expected_z {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf folded evaluation mismatch"));
    }

    Ok(())
}

