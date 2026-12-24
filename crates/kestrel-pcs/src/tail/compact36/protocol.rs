//! Top-level `TailMode::Compact36` precommit, prove, and verify protocol entry points.

use super::params::*;
use super::stage::*;
use super::tree::*;
use super::wire::*;

use talon_math::config::{par_for_chunks_mut, par_join};
use talon_math::field::q64::Q64Ext;
use talon_math::projections::kane_nelson::{
    KN_COMPLETENESS_FACTOR, KN_OUT, Kn32x32, absorb_kn_y, checked_l2_norm_sq_i64, dot_eta_y_q36,
};
use talon_math::ring::r64_q36::{
    Challenge64, Q36_P, Q36Ext4, R64_D, R64_LOG_D, build_eq_table_q36_lsb, challenge_q36_ext4,
    challenge_q36_ext4_vec, prove_deg2_q36_small, q36_sub, verify_deg2_q36,
};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::gadget::linf_norm_i64;

#[inline]
fn check_l2_bound(v: &[i64], max_l2: u128, err: &'static str) -> Result<(), VerifyError> {
    if (linf_norm_i64(v) as u128) > max_l2 {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    let max_sq = max_l2
        .checked_mul(max_l2)
        .ok_or(VerifyError::NormBoundExceeded(err))?;
    let norm_sq = checked_l2_norm_sq_i64(v).ok_or(VerifyError::NormBoundExceeded(err))?;
    if norm_sq > max_sq {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    Ok(())
}

#[inline]
fn check_z_polys_canonical(zs: &[[Q36Ext4; R64_D]], err: &'static str) -> Result<(), VerifyError> {
    if zs
        .iter()
        .all(|p| p.iter().all(|e| e.c.iter().all(|&c| c < Q36_P)))
    {
        Ok(())
    } else {
        Err(VerifyError::CommitmentMismatch(err))
    }
}

pub fn precommit_compact_tail(
    params: &CompactTailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (CompactPreCommit, Kn32x32) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, u_init_hash, stage0_t_hat, leaf_nodes) = if let Some(st0) = params.stages.first() {
        let (u, t_hat) = commit_compact_stage_t(st0, w0);
        u.absorb_into(b"ct_u_init", tr);
        (u, None, t_hat, None)
    } else {
        let chunk_scalars = params.leaf_polys * R64_D;
        let nodes: Vec<Q36SisNode> = (0..params.leaf_arity)
            .map(|j| {
                params
                    .leaf_mat
                    .commit_i64(&w0[j * chunk_scalars..(j + 1) * chunk_scalars])
            })
            .collect();
        let h = hash_q36_nodes(b"ct_leaf_root", &nodes);
        tr.absorb_bytes(b"ct_u_init_hash", &h);
        (Q36SisNode::zero(0), Some(h), Vec::new(), Some(nodes))
    };

    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    let y_0 = kn_0.apply_i64(w0);
    absorb_kn_y(b"ct_y0", &y_0, tr);

    (
        CompactPreCommit {
            u_init,
            u_init_hash,
            stage0_t_hat,
            leaf_nodes,
            y_0,
        },
        kn_0,
    )
}

pub fn verify_precommit_compact_tail(
    params: &CompactTailParams,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<Kn32x32, VerifyError> {
    if let Some(st0) = params.stages.first() {
        if proof.u_init_hash.is_some()
            || proof.u_init.kappa() != st0.k2
            || !proof.u_init.is_canonical()
        {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: u_init rank or canonicality mismatch",
            ));
        }
        proof.u_init.absorb_into(b"ct_u_init", tr);
    } else {
        let h = proof.u_init_hash.ok_or(VerifyError::CommitmentMismatch(
            "compact_tail: missing u_init_hash for zero-stage tail",
        ))?;
        if proof.u_init.kappa() != 0 {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: unexpected u_init node with hash",
            ));
        }
        tr.absorb_bytes(b"ct_u_init_hash", &h);
    }
    if proof.y_0.len() != KN_OUT {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: y_0 length mismatch",
        ));
    }
    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    absorb_kn_y(b"ct_y0", &proof.y_0, tr);
    let max_l2 =
        KN_COMPLETENESS_FACTOR
            .checked_mul(params.beta_0)
            .ok_or(VerifyError::NormBoundExceeded(
                "compact_tail: beta_0 overflow",
            ))?;
    check_l2_bound(
        &proof.y_0,
        max_l2,
        "compact_tail: y_0 KN norm bound exceeded",
    )?;
    Ok(kn_0)
}

pub fn prove_compact_tail(
    params: &CompactTailParams,
    pre: CompactPreCommit,
    kn_0: &Kn32x32,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> CompactTailProof {
    let (eq_q64, limb_dots) = compute_limb_dots(r_q64, w0);
    absorb_kn_y(b"ct_limbs", &limb_dots, tr);
    let rhos = challenge_q36_ext4_vec(tr, b"ct_rhos", 16);
    let eta_0 = challenge_q36_ext4_vec(tr, b"ct_eta0", KN_OUT);
    let gamma_0 = challenge_q36_ext4(tr, b"ct_gam0");

    let mut l0 = build_limb_linear_vec(&eq_q64, &rhos);
    kn_0.add_scaled_transpose_into_q36(&mut l0, &eta_0, gamma_0);
    let (limb_sc, mut cur_r) = prove_deg2_q36_small(w0, l0, tr, b"ct_limb_sc");

    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());
    let mut cached_leaf_nodes = pre.leaf_nodes;

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q36(&cur_w, st.n_i, st.r_active, r_col);
        // CRIT-1: Commit & absorb `u_z = B_z * z_hat` STRICTLY BEFORE sampling `fold_c`!
        let (u_z, z_buf) = commit_compact_stage_z(st, &zs);
        u_z.absorb_into(b"ct_uz", tr);

        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        let (w_hat, w_folded) = fold_and_decompose_w_q36(&cur_w, st.n_i, st.r_active, &cs);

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
        for (blk_idx, &(_, blk)) in st.z_blocks.iter().enumerate() {
            let tree_off = st.z_tree_offsets[blk_idx];
            let len = blk.size * R64_D;
            s_next[blk.offset * R64_D..blk.offset * R64_D + len]
                .copy_from_slice(&z_buf[tree_off * R64_D..tree_off * R64_D + len]);
        }

        let (u_next, u_next_hash, next_t_hat) = if idx + 1 < params.stages.len() {
            let (u, t_hat) = commit_compact_stage_t(&params.stages[idx + 1], &s_next);
            u.absorb_into(b"ct_u_next", tr);
            (u, None, t_hat)
        } else {
            let chunk_scalars = params.leaf_polys * R64_D;
            let nodes: Vec<Q36SisNode> = (0..params.leaf_arity)
                .map(|j| {
                    params
                        .leaf_mat
                        .commit_i64(&s_next[j * chunk_scalars..(j + 1) * chunk_scalars])
                })
                .collect();
            let h = hash_q36_nodes(b"ct_leaf_root", &nodes);
            tr.absorb_bytes(b"ct_u_next_hash", &h);
            cached_leaf_nodes = Some(nodes);
            (Q36SisNode::zero(0), Some(h), Vec::new())
        };

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        let y_next = kn_next.apply_i64(&s_next);
        absorb_kn_y(b"ct_y_next", &y_next, tr);

        // CRIT-5: Direct linear Kn32x32 projection on reconstructed `w_folded = G_w(w_hat)`!
        let kn_w = Kn32x32::sample(tr, b"ct_kn_w", st.n_i * R64_D);
        let y_w = kn_w.apply_i64(&w_folded);
        absorb_kn_y(b"ct_y_w", &y_w, tr);

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let eta_w = challenge_q36_ext4_vec(tr, b"ct_eta_w", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_bz = challenge_q36_ext4_vec(tr, b"ct_abz", st.k_z * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let l_vec = build_compact_bridge_linear_vec(
            st, &cs, &cur_r, &alpha_b, &alpha_bz, &alpha_a, &alpha_z, &kn_next, &eta_next, &kn_w,
            &eta_w, gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q36_small(&s_next, l_vec, tr, b"ct_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(CompactStageProof {
            u_z,
            u_next,
            u_next_hash,
            y_next,
            y_w,
            bridge_sc,
        });
    }

    // 3. Final Flat 1-Tier Leaf (omit u_0 and z_0; verifier reconstructs and checks pre-challenge digests!)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    let chunk_scalars = sub_polys * R64_D;

    let all_leaf_nodes = cached_leaf_nodes.expect("compact36 leaf chunk nodes missing");
    let leaf_chunk_nodes = all_leaf_nodes[1..].to_vec();

    let log_sub = sub_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let all_leaf_zs = compute_stage_zs_q36(&cur_w, sub_polys, ar, r_col);
    let leaf_z_hash = hash_z_polys_q36(b"ct_leaf_z", &all_leaf_zs);
    tr.absorb_bytes(b"ct_lz_hash", &leaf_z_hash);
    let leaf_chunk_zs = all_leaf_zs[1..].to_vec();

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
        u_init_hash: pre.u_init_hash,
        y_0: pre.y_0,
        limb_dots,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_z_hash,
        leaf_chunk_zs,
        leaf,
    }
}

pub fn verify_compact_tail(
    params: &CompactTailParams,
    kn_0: &Kn32x32,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: stage count mismatch",
        ));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity.saturating_sub(1)
    {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: leaf chunk count mismatch",
        ));
    }
    if proof.leaf.len() != params.leaf_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: leaf length mismatch",
        ));
    }

    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::NormBoundExceeded(
                "compact_tail: limb dot exceeds no-wrap bound",
            ));
        }
    }
    if !verify_limb_recombination_q64(&proof.limb_dots, claim_q64) {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: limb recombination mod q64 failed",
        ));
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
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: limb sumcheck final_b mismatch",
        ));
    }

    let mut cur_u = proof.u_init.clone();
    let mut leaf_root_hash = proof.u_init_hash;

    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let is_last = idx + 1 == params.stages.len();
        if st_proof.u_z.kappa() != st.k_z || !st_proof.u_z.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: u_z rank or canonicality mismatch",
            ));
        }
        if is_last {
            if st_proof.u_next_hash.is_none() || st_proof.u_next.kappa() != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "compact_tail: missing flat leaf hash",
                ));
            }
        } else {
            let next_kappa = params.stages[idx + 1].k2;
            if st_proof.u_next_hash.is_some()
                || st_proof.u_next.kappa() != next_kappa
                || !st_proof.u_next.is_canonical()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "compact_tail: u_next rank or canonicality mismatch",
                ));
            }
        }
        if st_proof.y_next.len() != KN_OUT || st_proof.y_w.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: y length mismatch",
            ));
        }
        // CRIT-1: Absorb pre-challenge `u_z` strictly BEFORE sampling `fold_c`!
        st_proof.u_z.absorb_into(b"ct_uz", tr);

        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        if let Some(h) = st_proof.u_next_hash {
            tr.absorb_bytes(b"ct_u_next_hash", &h);
            leaf_root_hash = Some(h);
        } else {
            st_proof.u_next.absorb_into(b"ct_u_next", tr);
        }

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        absorb_kn_y(b"ct_y_next", &st_proof.y_next, tr);
        let max_l2 = KN_COMPLETENESS_FACTOR.checked_mul(st.beta_next).ok_or(
            VerifyError::NormBoundExceeded("compact_tail: beta_next overflow"),
        )?;
        check_l2_bound(
            &st_proof.y_next,
            max_l2,
            "compact_tail: stage KN norm bound exceeded",
        )?;

        let kn_w = Kn32x32::sample(tr, b"ct_kn_w", st.n_i * R64_D);
        absorb_kn_y(b"ct_y_w", &st_proof.y_w, tr);
        let max_l2_w =
            KN_COMPLETENESS_FACTOR
                .checked_mul(st.beta_w)
                .ok_or(VerifyError::NormBoundExceeded(
                    "compact_tail: beta_w overflow",
                ))?;
        check_l2_bound(
            &st_proof.y_w,
            max_l2_w,
            "compact_tail: stage y_w KN norm bound exceeded",
        )?;

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let eta_w = challenge_q36_ext4_vec(tr, b"ct_eta_w", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_bz = challenge_q36_ext4_vec(tr, b"ct_abz", st.k_z * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let g5 = g4.mul(gamma);
        let g6 = g5.mul(gamma);
        let rhs = cur_u
            .dot_q36_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_q36(&eta_next, &st_proof.y_next)))
            .add(g5.mul(st_proof.u_z.dot_q36_ext4(&alpha_bz)))
            .add(g6.mul(dot_eta_y_q36(&eta_w, &st_proof.y_w)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q36(rhs, mu_next, &st_proof.bridge_sc, tr, b"ct_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_compact_bridge_linear_at(
            st, &cs, &cur_r, &r_next, &alpha_b, &alpha_bz, &alpha_a, &alpha_z, &kn_next, &eta_next,
            &kn_w, &eta_w, gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: bridge sumcheck final_b mismatch",
            ));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Flat 1-Tier Leaf (reconstruct u_0, z_0 and verify pre-challenge digests!)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa || !u.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "compact_tail: leaf chunk rank or canonicality mismatch",
            ));
        }
    }
    check_z_polys_canonical(
        &proof.leaf_chunk_zs,
        "compact_tail: non-canonical leaf_chunk_zs",
    )?;
    let exp_hash = leaf_root_hash.ok_or(VerifyError::CommitmentMismatch(
        "compact_tail: missing leaf hash",
    ))?;
    tr.absorb_bytes(b"ct_lz_hash", &proof.leaf_z_hash);

    let cs_leaf = Challenge64::sample_vec(tr, b"ct_lc", ar.saturating_sub(1));
    check_l2_bound(
        &proof.leaf,
        params.leaf_beta,
        "compact_tail: leaf norm exceeded",
    )?;

    let log_sub = sub_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let (got_u, got_zs) = par_join(
        || params.leaf_mat.commit_i64(&proof.leaf),
        || compute_stage_zs_q36(&proof.leaf, sub_polys, 1, r_col),
    );

    // Reconstruct u_0 = leaf_mat * leaf - sum_{j=1}^{ar-1} c_j u_j and verify pre-challenge SHAKE256 digest
    let mut sum_u = Q36SisNode::zero(params.leaf_kappa);
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            cs_leaf[j - 1].mac_q36(
                &mut sum_u.polys[row],
                &proof.leaf_chunk_nodes[j - 1].polys[row],
            );
        }
    }
    let mut u0 = Q36SisNode::zero(params.leaf_kappa);
    for row in 0..params.leaf_kappa {
        for c in 0..R64_D {
            u0.polys[row][c] = q36_sub(got_u.polys[row][c], sum_u.polys[row][c]);
        }
    }
    let mut full_nodes = Vec::with_capacity(ar);
    full_nodes.push(u0);
    full_nodes.extend_from_slice(&proof.leaf_chunk_nodes);
    if hash_q36_nodes(b"ct_leaf_root", &full_nodes) != exp_hash {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: leaf Ajtai opening / hash mismatch",
        ));
    }

    // Reconstruct z_0 = z_folded - sum_{j=1}^{ar-1} c_j z_j, verify pre-challenge digest & scalar claim
    let mut sum_z = [Q36Ext4::ZERO; R64_D];
    for j in 1..ar {
        cs_leaf[j - 1].mac_q36_ext4(&mut sum_z, &proof.leaf_chunk_zs[j - 1]);
    }
    let mut z0 = [Q36Ext4::ZERO; R64_D];
    for c in 0..R64_D {
        z0[c] = got_zs[0][c].sub(sum_z[c]);
    }
    let mut full_zs = Vec::with_capacity(ar);
    full_zs.push(z0);
    full_zs.extend_from_slice(&proof.leaf_chunk_zs);
    if hash_z_polys_q36(b"ct_leaf_z", &full_zs) != proof.leaf_z_hash {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: leaf Z_j hash / opening mismatch",
        ));
    }

    let eq_coef = build_eq_table_q36_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q36_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q36Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q36Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(full_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch(
            "compact_tail: leaf Z_j evaluation mismatch",
        ));
    }

    Ok(())
}
