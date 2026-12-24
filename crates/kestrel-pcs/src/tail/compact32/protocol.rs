//! Top-level `TailMode::Compact32` precommit, prove, and verify protocol entry points.

use super::C32_ELL_W;
use super::params::*;
use super::stage::*;
use super::tree::hash_z_polys_q32;
use super::wire::*;

use talon_math::config::{par_for_chunks_mut, par_join};
use talon_math::field::q64::Q64Ext;
use talon_math::projections::bin1::{BIN1_NORM_SQ_NUM, BIN1_OUT, Bin1Proj256, dot_eta_y_bin1_q32};
use talon_math::projections::kane_nelson::{absorb_kn_y, checked_l2_norm_sq_i64};
use talon_math::ring::r64_q32::{
    Q32_P, Q32Ext4, build_eq_table_q32_lsb, challenge_q32_ext4, challenge_q32_ext4_vec,
    challenge64_mac_q32, challenge64_mac_q32_ext4, prove_deg2_q32_small, q32_sub, verify_deg2_q32,
};
use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_LOG_D};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::gadget::linf_norm_i64;
use crate::tail::ultra::tree::hash_q32_nodes;
use crate::tail::{Q32SisNode, compute_limb_dots, verify_limb_recombination_q64};

#[inline]
fn check_bin1_y_norm(y: &[i64], beta: u128, err: &'static str) -> Result<(), VerifyError> {
    let max_sq = beta
        .checked_mul(beta)
        .and_then(|b2| b2.checked_mul(BIN1_NORM_SQ_NUM))
        .ok_or(VerifyError::NormBoundExceeded(err))?;
    let linf = linf_norm_i64(y) as u128;
    if linf.checked_mul(linf).is_none_or(|l2| l2 > max_sq) {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    let norm_sq = checked_l2_norm_sq_i64(y).ok_or(VerifyError::NormBoundExceeded(err))?;
    if norm_sq > max_sq {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    Ok(())
}

#[inline]
fn check_z_polys_canonical(zs: &[[Q32Ext4; R64_D]], err: &'static str) -> Result<(), VerifyError> {
    if zs
        .iter()
        .all(|p| p.iter().all(|e| e.c.iter().all(|&c| c < Q32_P)))
    {
        Ok(())
    } else {
        Err(VerifyError::CommitmentMismatch(err))
    }
}

// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

pub fn precommit_compact32_tail(
    params: &Compact32TailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (Compact32PreCommit, Bin1Proj256) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, u_init_hash, stage0_t_hat, leaf_nodes) = if let Some(st0) = params.stages.first() {
        let (u, t_hat) = commit_c32_stage_t(st0, w0);
        u.absorb_into(b"c32_u_init", tr);
        (u, None, t_hat, None)
    } else {
        let chunk_scalars = params.leaf_stride_polys * R64_D;
        let active_scalars = params.leaf_active_polys * R64_D;
        let nodes: Vec<Q32SisNode> = (0..params.leaf_arity)
            .map(|j| {
                let lo = j * chunk_scalars;
                let hi = (lo + active_scalars).min(w0.len());
                if lo >= w0.len() {
                    Q32SisNode::zero(params.leaf_kappa)
                } else {
                    params.leaf_mat.commit_i64(&w0[lo..hi])
                }
            })
            .collect();
        let h = hash_q32_nodes(b"c32_leaf_root", &nodes);
        tr.absorb_bytes(b"c32_u_init_hash", &h);
        (Q32SisNode::zero(0), Some(h), Vec::new(), Some(nodes))
    };

    let (bin1_0, y_0) =
        Bin1Proj256::sample_and_apply_resampled(tr, b"c32_b0", w0, params.n_scalars, params.beta_0);
    tr.absorb_bytes(b"c32_n0", &bin1_0.nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &y_0, tr);

    (
        Compact32PreCommit {
            u_init,
            u_init_hash,
            stage0_t_hat,
            leaf_nodes,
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
    if let Some(st0) = params.stages.first() {
        if proof.u_init_hash.is_some()
            || proof.u_init.kappa() != st0.k2
            || !proof.u_init.is_canonical()
        {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: u_init rank or canonicality mismatch",
            ));
        }
        proof.u_init.absorb_into(b"c32_u_init", tr);
    } else {
        let h = proof.u_init_hash.ok_or(VerifyError::CommitmentMismatch(
            "compact32: missing u_init_hash for zero-stage tail",
        ))?;
        if proof.u_init.kappa() != 0 {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: unexpected u_init node with hash",
            ));
        }
        tr.absorb_bytes(b"c32_u_init_hash", &h);
    }
    if proof.y_0.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: y_0 length mismatch",
        ));
    }
    let seed0 = tr.challenge_seed(b"c32_b0");
    let bin1_0 = Bin1Proj256::try_from_seed_and_nonce(seed0, proof.y0_nonce, params.n_scalars)
        .ok_or(VerifyError::NormBoundExceeded(
            "compact32: y0 nonce exceeds BIN1_MAX_NONCE",
        ))?;
    tr.absorb_bytes(b"c32_n0", &proof.y0_nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &proof.y_0, tr);
    check_bin1_y_norm(
        &proof.y_0,
        params.beta_0,
        "compact32: y_0 Bin1 norm bound exceeded",
    )?;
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

    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());
    let mut cached_leaf_nodes = pre.leaf_nodes;

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q32(&cur_w, st.n_i, st.r_active, r_col);
        // CRIT-1: Commit & absorb `u_z = B_z * z_hat` STRICTLY BEFORE sampling `fold_c`!
        let (u_z, z_buf) = commit_c32_stage_z(st, &zs);
        u_z.absorb_into(b"c32_uz", tr);

        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        let (w_hat, w_folded) = fold_and_decompose_w_q32(&cur_w, st.n_i, st.r_active, &cs);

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
        for (blk_idx, &(_, blk)) in st.z_blocks.iter().enumerate() {
            let tree_off = st.z_tree_offsets[blk_idx];
            let len = blk.size * R64_D;
            s_next[blk.offset * R64_D..blk.offset * R64_D + len]
                .copy_from_slice(&z_buf[tree_off * R64_D..tree_off * R64_D + len]);
        }

        let (u_next, u_next_hash, next_t_hat) = if idx + 1 < params.stages.len() {
            let (u, t_hat) = commit_c32_stage_t(&params.stages[idx + 1], &s_next);
            u.absorb_into(b"c32_u_next", tr);
            (u, None, t_hat)
        } else {
            let chunk_scalars = params.leaf_stride_polys * R64_D;
            let active_scalars = params.leaf_active_polys * R64_D;
            let nodes: Vec<Q32SisNode> = (0..params.leaf_arity)
                .map(|j| {
                    params
                        .leaf_mat
                        .commit_i64(&s_next[j * chunk_scalars..j * chunk_scalars + active_scalars])
                })
                .collect();
            let h = hash_q32_nodes(b"c32_leaf_root", &nodes);
            tr.absorb_bytes(b"c32_u_next_hash", &h);
            cached_leaf_nodes = Some(nodes);
            (Q32SisNode::zero(0), Some(h), Vec::new())
        };

        let bin1_len = if idx + 1 < params.stages.len() {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let (bin1_next, y_next) =
            Bin1Proj256::sample_and_apply_resampled(tr, b"c32_bn", &s_next, bin1_len, st.beta_next);
        tr.absorb_bytes(b"c32_nn", &bin1_next.nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &y_next, tr);

        // CRIT-5: Direct linear Bin1 projection on reconstructed `w_folded = G_w(w_hat)`!
        let (bin1_w, y_w) = Bin1Proj256::sample_and_apply_resampled(
            tr,
            b"c32_bw",
            &w_folded,
            st.n_i * R64_D,
            st.beta_w,
        );
        tr.absorb_bytes(b"c32_nw", &bin1_w.nonce.to_le_bytes());
        absorb_kn_y(b"c32_yw", &y_w, tr);

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let eta_w = challenge_q32_ext4_vec(tr, b"c32_eta_w", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_bz = challenge_q32_ext4_vec(tr, b"c32_abz", st.k_z * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let l_vec = build_c32_bridge_linear_vec(
            st, &cs, &cur_r, &alpha_b, &alpha_bz, &alpha_a, &alpha_z, &bin1_next, &eta_next,
            &bin1_w, &eta_w, gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q32_small(&s_next, l_vec, tr, b"c32_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(Compact32StageProof {
            u_z,
            u_next,
            u_next_hash,
            y_nonce: bin1_next.nonce,
            y_next,
            y_w_nonce: bin1_w.nonce,
            y_w,
            bridge_sc,
        });
    }

    // 3. Final Balanced 4-Row Flat 1-Tier Leaf (omit u_0 and z_0; verifier reconstructs and checks pre-challenge digests!)
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    let active_polys = params.leaf_active_polys;
    let chunk_scalars = stride_polys * R64_D;
    let active_scalars = active_polys * R64_D;

    let all_leaf_nodes = cached_leaf_nodes.expect("compact32 leaf chunk nodes missing");
    let leaf_chunk_nodes = all_leaf_nodes[1..].to_vec();

    let log_sub = stride_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let all_leaf_zs = compute_stage_zs_q32(&cur_w, stride_polys, ar, r_col);
    let leaf_z_hash = hash_z_polys_q32(b"c32_leaf_z", &all_leaf_zs);
    tr.absorb_bytes(b"c32_lz_hash", &leaf_z_hash);
    let leaf_chunk_zs = all_leaf_zs[1..].to_vec();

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
        u_init_hash: pre.u_init_hash,
        y0_nonce: pre.y0_nonce,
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

pub fn verify_compact32_tail(
    params: &Compact32TailParams,
    bin1_0: &Bin1Proj256,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &Compact32TailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: stage count mismatch",
        ));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity.saturating_sub(1)
    {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: leaf chunk count mismatch",
        ));
    }
    if proof.leaf.len() != params.leaf_active_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: leaf length mismatch",
        ));
    }

    let total_limbs = 2 * params.limbs_per_coord;
    if proof.limb_dots.len() != total_limbs {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: limb dot count mismatch",
        ));
    }
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::NormBoundExceeded(
                "compact32: limb dot exceeds no-wrap bound",
            ));
        }
    }
    if !verify_limb_recombination_q64(
        &proof.limb_dots,
        claim_q64,
        params.limb_bits,
        params.limbs_per_coord,
    ) {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: limb recombination mod q64 failed",
        ));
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
        return Err(VerifyError::CommitmentMismatch(
            "compact32: limb sumcheck final_b mismatch",
        ));
    }

    let mut cur_u = proof.u_init.clone();
    let mut leaf_root_hash = proof.u_init_hash;

    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let is_last = idx + 1 == params.stages.len();
        if st_proof.u_z.kappa() != st.k_z || !st_proof.u_z.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: u_z rank or canonicality mismatch",
            ));
        }
        if is_last {
            if st_proof.u_next_hash.is_none() || st_proof.u_next.kappa() != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "compact32: missing flat leaf hash",
                ));
            }
        } else {
            let next_kappa = params.stages[idx + 1].k2;
            if st_proof.u_next_hash.is_some()
                || st_proof.u_next.kappa() != next_kappa
                || !st_proof.u_next.is_canonical()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "compact32: u_next rank or canonicality mismatch",
                ));
            }
        }
        if st_proof.y_next.len() != BIN1_OUT || st_proof.y_w.len() != BIN1_OUT {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: y length mismatch",
            ));
        }
        // CRIT-1: Absorb pre-challenge `u_z` strictly BEFORE sampling `fold_c`!
        st_proof.u_z.absorb_into(b"c32_uz", tr);

        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        if let Some(h) = st_proof.u_next_hash {
            tr.absorb_bytes(b"c32_u_next_hash", &h);
            leaf_root_hash = Some(h);
        } else {
            st_proof.u_next.absorb_into(b"c32_u_next", tr);
        }

        let bin1_len = if !is_last {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let seed_n = tr.challenge_seed(b"c32_bn");
        let bin1_next = Bin1Proj256::try_from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len)
            .ok_or(VerifyError::NormBoundExceeded(
                "compact32: y_next nonce exceeds BIN1_MAX_NONCE",
            ))?;
        tr.absorb_bytes(b"c32_nn", &st_proof.y_nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &st_proof.y_next, tr);
        check_bin1_y_norm(
            &st_proof.y_next,
            st.beta_next,
            "compact32: stage Bin1 norm bound exceeded",
        )?;

        let seed_w = tr.challenge_seed(b"c32_bw");
        let bin1_w =
            Bin1Proj256::try_from_seed_and_nonce(seed_w, st_proof.y_w_nonce, st.n_i * R64_D)
                .ok_or(VerifyError::NormBoundExceeded(
                    "compact32: y_w nonce exceeds BIN1_MAX_NONCE",
                ))?;
        tr.absorb_bytes(b"c32_nw", &st_proof.y_w_nonce.to_le_bytes());
        absorb_kn_y(b"c32_yw", &st_proof.y_w, tr);
        check_bin1_y_norm(
            &st_proof.y_w,
            st.beta_w,
            "compact32: stage y_w Bin1 norm bound exceeded",
        )?;

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let eta_w = challenge_q32_ext4_vec(tr, b"c32_eta_w", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_bz = challenge_q32_ext4_vec(tr, b"c32_abz", st.k_z * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let g5 = g4.mul(gamma);
        let g6 = g5.mul(gamma);
        let rhs = cur_u
            .dot_q32_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_bin1_q32(&eta_next, &st_proof.y_next)))
            .add(g5.mul(st_proof.u_z.dot_q32_ext4(&alpha_bz)))
            .add(g6.mul(dot_eta_y_bin1_q32(&eta_w, &st_proof.y_w)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q32(rhs, mu_next, &st_proof.bridge_sc, tr, b"c32_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_c32_bridge_linear_at(
            st, &cs, &cur_r, &r_next, &alpha_b, &alpha_bz, &alpha_a, &alpha_z, &bin1_next,
            &eta_next, &bin1_w, &eta_w, gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: bridge sumcheck final_b mismatch",
            ));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Balanced 4-Row Flat 1-Tier Leaf (reconstruct u_0, z_0 and verify pre-challenge digests!)
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa || !u.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "compact32: leaf chunk rank or canonicality mismatch",
            ));
        }
    }
    check_z_polys_canonical(
        &proof.leaf_chunk_zs,
        "compact32: non-canonical leaf_chunk_zs",
    )?;
    let exp_hash = leaf_root_hash.ok_or(VerifyError::CommitmentMismatch(
        "compact32: missing leaf hash",
    ))?;
    tr.absorb_bytes(b"c32_lz_hash", &proof.leaf_z_hash);

    let cs_leaf = Challenge64::sample_vec(tr, b"c32_lc", ar.saturating_sub(1));
    let leaf_linf = linf_norm_i64(&proof.leaf) as u128;
    if leaf_linf > params.leaf_beta {
        return Err(VerifyError::NormBoundExceeded(
            "compact32: leaf L_inf norm exceeded",
        ));
    }
    let leaf_max_sq =
        params
            .leaf_beta
            .checked_mul(params.leaf_beta)
            .ok_or(VerifyError::NormBoundExceeded(
                "compact32: leaf_beta^2 overflow",
            ))?;
    let leaf_norm_sq = checked_l2_norm_sq_i64(&proof.leaf).ok_or(
        VerifyError::NormBoundExceeded("compact32: leaf L2 norm overflow"),
    )?;
    if leaf_norm_sq > leaf_max_sq {
        return Err(VerifyError::NormBoundExceeded(
            "compact32: leaf L2 norm exceeded",
        ));
    }

    let log_sub = stride_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let (got_u, got_zs) = par_join(
        || params.leaf_mat.commit_i64(&proof.leaf),
        || compute_stage_zs_q32(&proof.leaf, stride_polys, 1, r_col),
    );

    // Reconstruct u_0 = leaf_mat * leaf - sum_{j=1}^{ar-1} c_j u_j and verify pre-challenge SHAKE256 digest
    let mut sum_u = Q32SisNode::zero(params.leaf_kappa);
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            challenge64_mac_q32(
                &cs_leaf[j - 1],
                &mut sum_u.polys[row],
                &proof.leaf_chunk_nodes[j - 1].polys[row],
            );
        }
    }
    let mut u0 = Q32SisNode::zero(params.leaf_kappa);
    for row in 0..params.leaf_kappa {
        for c in 0..R64_D {
            u0.polys[row][c] = q32_sub(got_u.polys[row][c], sum_u.polys[row][c]);
        }
    }
    let mut full_nodes = Vec::with_capacity(ar);
    full_nodes.push(u0);
    full_nodes.extend_from_slice(&proof.leaf_chunk_nodes);
    if hash_q32_nodes(b"c32_leaf_root", &full_nodes) != exp_hash {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: leaf Ajtai opening / hash mismatch",
        ));
    }

    // Reconstruct z_0 = z_folded - sum_{j=1}^{ar-1} c_j z_j, verify pre-challenge digest & scalar claim
    let mut sum_z = [Q32Ext4::ZERO; R64_D];
    for j in 1..ar {
        challenge64_mac_q32_ext4(&cs_leaf[j - 1], &mut sum_z, &proof.leaf_chunk_zs[j - 1]);
    }
    let mut z0 = [Q32Ext4::ZERO; R64_D];
    for c in 0..R64_D {
        z0[c] = got_zs[0][c].sub(sum_z[c]);
    }
    let mut full_zs = Vec::with_capacity(ar);
    full_zs.push(z0);
    full_zs.extend_from_slice(&proof.leaf_chunk_zs);
    if hash_z_polys_q32(b"c32_leaf_z", &full_zs) != proof.leaf_z_hash {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: leaf Z_j hash / opening mismatch",
        ));
    }

    let eq_coef = build_eq_table_q32_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q32_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q32Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q32Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(full_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch(
            "compact32: leaf Z_j evaluation mismatch",
        ));
    }

    Ok(())
}
