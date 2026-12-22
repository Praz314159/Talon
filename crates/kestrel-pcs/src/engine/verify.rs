//! Kestrel PCS multi-stage opening verifier (`verify_inner`, `verify_with_seed_inner`, `verify_split_inner`).

use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, eval_eq_q64_lsb, verify_deg2_q64, Challenge128, Q64Ext, Q64ExtAcc,
    R128_D, R128_LOG_D,
};
use talon_math::projections::bin1::{
    Bin1Proj256, Bin1Proj2Level, BIN1_2L_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::projections::kane_nelson::{absorb_kn_y, dot_eta_y, l2_norm_sq_i64, Kn32x32, KnProjection, KN_OUT};
use talon_math::transcript::Transcript;

use crate::bridge::{
    absorb_z_polys, derive_last_tail_node, eval_bridge_linear_at, eval_bridge_linear_at_bin1_2l,
    eval_bridge_linear_at_core, fold_tail_nodes, fold_tail_zs, hash_q64_nodes,
};
use crate::error::VerifyError;
use crate::gadget::linf_norm_i64;
use crate::params::{KestrelCommitment, KestrelParams, KestrelProof, MatrixMode, TailMode};
use crate::tail::compact32::{
    verify_compact32_tail,
    verify_precommit_compact32_tail,
};
use crate::tail::compact36::{
    verify_compact_tail,
    verify_precommit_compact_tail,
};
use crate::tail::ultra::{
    verify_precommit_ultra_tail, verify_ultra_tail,
};
use crate::tree_ajtai::Q64SisNode;


/// Verify a Split-Root `KestrelResetPcs` proof binding `u_left` to `w[0..m_len/2]` and `u_right` to `w[m_len/2..m_len]`.
/// Verify a Multi-Stage KN-Reset $\Kestrel$ opening proof.
pub fn verify_split_inner(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    verify_split_with_seed_inner(params, u_left, u_right, r_query, claim, proof, None)
}

pub fn verify_split_with_seed_inner(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    extra_seed: Option<&[u8; 32]>,
) -> Result<(), VerifyError> {
    if u_right.kappa() != params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: right root commitment rank mismatch"));
    }
    let comm = KestrelCommitment {
        root: u_left.clone(),
    };
    verify_inner_impl(params, &comm, Some(u_right), r_query, claim, proof, extra_seed)
}

pub fn verify_inner(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    verify_inner_impl(params, comm, None, r_query, claim, proof, None)
}

pub fn verify_with_seed_inner(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    verify_inner_impl(params, comm, None, r_query, claim, proof, Some(extra_seed))
}

fn verify_inner_impl(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    split_right_root: Option<&Q64SisNode>,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    extra_seed: Option<&[u8; 32]>,
) -> Result<(), VerifyError> {
    if r_query.len() != params.mu {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: query dimension mismatch"));
    }
    if comm.root.kappa() != params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: root commitment rank mismatch"));
    }
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage proof count mismatch"));
    }
    if params.tail_mode == TailMode::Fanned {
        if proof.tail_rounds.len() != params.tail.arities.len()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail round count mismatch"));
        }
    } else if params.tail_mode == TailMode::Compact36 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_none()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: compact tail presence mismatch"));
        }
    } else if params.tail_mode == TailMode::Compact32 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_none()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: compact32 tail presence mismatch"));
        }
    } else if !proof.tail_rounds.is_empty()
        || proof.compact_tail.is_some()
        || proof.compact32_tail.is_some()
        || proof.ultra_tail.is_none()
    {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: ultra tail presence mismatch"));
    }

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    if let Some(seed) = extra_seed {
        tr.absorb_bytes(b"ext_seed", seed);
    }
    comm.root.absorb_into(b"u1", &mut tr);
    if let Some(ur) = split_right_root {
        ur.absorb_into(b"u1_right", &mut tr);
    }
    for &ri in r_query {
        ri.absorb_into(b"rq", &mut tr);
    }
    claim.absorb_into(b"claim", &mut tr);

    let mut cur_r = r_query.to_vec();
    let mut cur_claim = claim;
    let mut cur_u = comm.root.clone();

    // Optional Stage-1 Deferred KN verification
    if let Some(beta1) = params.stage1_kn_beta {
        let y1 = proof
            .stage1_y
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing stage1 KN projection"))?;
        let sc1 = proof
            .stage1_sc
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing stage1 KN sumcheck"))?;
        if y1.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 y length mismatch"));
        }
        let kn1 = KnProjection::sample(&mut tr, b"kn1_pi", params.m_len, params.m_len);
        absorb_kn_y(b"kn1_y", y1, &mut tr);
        let cfac1 = KnProjection::completeness_factor(params.m_len);
        let max_l2_sq = (cfac1 * beta1).saturating_mul(cfac1 * beta1);
        if l2_norm_sq_i64(y1) > max_l2_sq {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 KN norm bound exceeded"));
        }
        let eta1 = challenge_q64_ext_vec(&mut tr, b"kn1_eta", KN_OUT);
        let gamma1 = challenge_q64_ext(&mut tr, b"kn1_gamma");

        let rhs = cur_claim.add(gamma1.mul(dot_eta_y(&eta1, y1)));
        let (r_new, final_a, final_b) = verify_deg2_q64(rhs, params.mu, sc1, &mut tr, b"kn1_sc")
            .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = eval_eq_q64_lsb(&cur_r, &r_new)
            .add(gamma1.mul(kn1.eval_transpose_at_q64(&eta1, &r_new)));
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 KN sumcheck final_b mismatch"));
        }
        cur_r = r_new;
        cur_claim = final_a;
    }

    // Verify Stage 0 (if present), then hand off to shared remaining stages + tail verifier
    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;
    let mut cur_u_hash: Option<[u8; 32]> = None;
    if let Some((st0, st0_proof)) = params.stages.first().zip(proof.stages.first()) {
        let lay = &st0.layout;
        let is_compact_last = params.stages.len() == 1
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let (r_next, final_a, final_b, expected_b) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof = proof
                    .compact32_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
                stage0_ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_b_right = if split_right_root.is_some() {
                Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
            } else {
                None
            };
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let g3 = gamma.mul(gamma).mul(gamma);
            let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
            if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
                b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
            }
            let rhs = b_rhs.add(g3.mul(cur_claim));

            let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
            let (r_next, final_a, final_b) =
                verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                    .map_err(VerifyError::SumcheckFailed)?;
            let expected_b = eval_bridge_linear_at_core(
                st0,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (r_next, final_a, final_b, expected_b)
        } else {
            let is_flat_hash_last = params.stages.len() == 1
                && params.matrix_mode == MatrixMode::FlatMsIs
                && !params.tail.arities.is_empty();
            if is_flat_hash_last {
                let h = st0_proof.u_next_hash.ok_or(VerifyError::CommitmentMismatch(
                    "kestrel_reset: missing flat tail hash",
                ))?;
                if st0_proof.u_next.kappa() != 0 {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: unexpected u_next node with flat tail hash",
                    ));
                }
                tr.absorb_bytes(b"u_next_hash", &h);
                cur_u_hash = Some(h);
            } else {
                let expected_next_kappa = if params.stages.len() > 1 {
                    params.stages[1].layout.kappa
                } else {
                    params.profile.kappa()
                };
                if st0_proof.u_next_hash.is_some() || st0_proof.u_next.kappa() != expected_next_kappa {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
                }
                st0_proof.u_next.absorb_into(b"u_next", &mut tr);
            }

            if params.tail_mode == TailMode::Tucked {
                if st0_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L y_next length mismatch"));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::from_seed_and_nonce(
                    seed1,
                    seed2,
                    st0_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

                let max_sq = BIN1_2L_NORM_SQ_NUM
                    .saturating_mul(lay.beta_next.saturating_mul(lay.beta_next));
                if l2_norm_sq_i64(&st0_proof.y_next) > max_sq {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
                    Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
                } else {
                    None
                };
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
                if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
                    b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
                }
                let rhs = b_rhs
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;
                let expected_b = eval_bridge_linear_at_bin1_2l(
                    st0,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            } else {
                if st0_proof.y_next.len() != KN_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage y_next length mismatch"));
                }
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

                let cfac = KnProjection::completeness_factor_with_threshold(
                    lay.active_polys * R128_D,
                    params.kn2_threshold,
                );
                let max_l2 = cfac * lay.beta_next;
                if l2_norm_sq_i64(&st0_proof.y_next) > max_l2.saturating_mul(max_l2) {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage KN projection norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
                    Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
                } else {
                    None
                };
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
                if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
                    b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
                }
                let rhs = b_rhs
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;
                let expected_b = eval_bridge_linear_at(
                    st0,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            }
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: bridge sumcheck final_b mismatch"));
        }

        cur_u = st0_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    verify_remaining_stages_and_tail(
        params,
        1,
        cur_u,
        cur_u_hash,
        cur_r,
        cur_claim,
        proof,
        stage0_ct_kn0,
        stage0_ct32_b0,
        stage0_ul_b0,
        tr,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_remaining_stages_and_tail(
    params: &KestrelParams,
    start_stage: usize,
    mut cur_u: Q64SisNode,
    mut cur_u_hash: Option<[u8; 32]>,
    mut cur_r: Vec<Q64Ext>,
    mut cur_claim: Q64Ext,
    proof: &KestrelProof,
    mut ct_kn0: Option<Kn32x32>,
    mut ct32_b0: Option<Bin1Proj256>,
    mut ul_b0: Option<Bin1Proj256>,
    mut tr: Transcript,
) -> Result<(), VerifyError> {
    for (offset, (st, st_proof)) in params
        .stages
        .iter()
        .skip(start_stage)
        .zip(proof.stages.iter().skip(1))
        .enumerate()
    {
        let st_idx = start_stage + offset;
        let lay = &st.layout;
        let is_compact_last = st_idx + 1 == params.stages.len()
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let (r_next, final_a, final_b, expected_b) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof = proof
                    .compact32_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
                ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let g3 = gamma.mul(gamma).mul(gamma);
            let rhs = cur_u.dot_q64_ext(&alpha_b).add(g3.mul(cur_claim));

            let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
            let (r_next, final_a, final_b) =
                verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                    .map_err(VerifyError::SumcheckFailed)?;
            let expected_b = eval_bridge_linear_at_core(
                st,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                None,
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (r_next, final_a, final_b, expected_b)
        } else {
            let is_flat_hash_last = st_idx + 1 == params.stages.len()
                && params.matrix_mode == MatrixMode::FlatMsIs
                && !params.tail.arities.is_empty();
            if is_flat_hash_last {
                let h = st_proof.u_next_hash.ok_or(VerifyError::CommitmentMismatch(
                    "kestrel_reset: missing flat tail hash",
                ))?;
                if st_proof.u_next.kappa() != 0 {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: unexpected u_next node with flat tail hash",
                    ));
                }
                tr.absorb_bytes(b"u_next_hash", &h);
                cur_u_hash = Some(h);
            } else {
                let expected_next_kappa = if st_idx + 1 < params.stages.len() {
                    params.stages[st_idx + 1].layout.kappa
                } else {
                    params.profile.kappa()
                };
                if st_proof.u_next_hash.is_some() || st_proof.u_next.kappa() != expected_next_kappa {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
                }
                st_proof.u_next.absorb_into(b"u_next", &mut tr);
            }

            if params.tail_mode == TailMode::Tucked {
                if st_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L y_next length mismatch"));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::from_seed_and_nonce(
                    seed1,
                    seed2,
                    st_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &st_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);

                let max_sq = BIN1_2L_NORM_SQ_NUM
                    .saturating_mul(lay.beta_next.saturating_mul(lay.beta_next));
                if l2_norm_sq_i64(&st_proof.y_next) > max_sq {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let rhs = cur_u
                    .dot_q64_ext(&alpha_b)
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;

                let expected_b = eval_bridge_linear_at_bin1_2l(
                    st,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            } else {
                if st_proof.y_next.len() != KN_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage y_next length mismatch"));
                }
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);

                let cfac = KnProjection::completeness_factor_with_threshold(
                    lay.active_polys * R128_D,
                    params.kn2_threshold,
                );
                let max_l2 = cfac * lay.beta_next;
                if l2_norm_sq_i64(&st_proof.y_next) > max_l2.saturating_mul(max_l2) {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage KN projection norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let rhs = cur_u
                    .dot_q64_ext(&alpha_b)
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;

                let expected_b = eval_bridge_linear_at(
                    st,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            }
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    if let Some(ct_p) = &params.compact_tail {
        let ct_proof = proof
            .compact_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
        let kn_0 = ct_kn0.ok_or(VerifyError::InvalidDimension("missing compact tail kn0"))?;
        return verify_compact_tail(ct_p, &kn_0, &cur_r, cur_claim, ct_proof, &mut tr);
    }

    if let Some(ct32_p) = &params.compact32_tail {
        let ct32_proof = proof
            .compact32_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
        let b0 = ct32_b0.ok_or(VerifyError::InvalidDimension("missing compact32 tail bin1_0"))?;
        return verify_compact32_tail(ct32_p, &b0, &cur_r, cur_claim, ct32_proof, &mut tr);
    }

    if let Some(ul_p) = &params.ultra_tail {
        let ul_proof = proof
            .ultra_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
        let b0 = ul_b0.ok_or(VerifyError::InvalidDimension("missing ultra tail bin1_0"))?;
        return verify_ultra_tail(ul_p, &b0, &cur_r, cur_claim, ul_proof, &mut tr);
    }

    // Verify 1-tier KN-reset Tail
    let mut cur_polys = params.tail.tree.n_polys;
    let mut cur_depth = params.tail.tree.depth;
    let mut last_folded_z: Option<[Q64Ext; R128_D]> = None;
    let kappa = params.profile.kappa();

    let expect_flat_init = params.matrix_mode == MatrixMode::FlatMsIs
        && proof.stages.is_empty()
        && !params.tail.arities.is_empty();
    if expect_flat_init {
        let h0 = proof.flat_init_hash.ok_or(VerifyError::InvalidDimension(
            "missing flat_init_hash for zero-stage FlatMsIs",
        ))?;
        let sc0 = proof.flat_init_sc.as_ref().ok_or(VerifyError::InvalidDimension(
            "missing flat_init_sc for zero-stage FlatMsIs",
        ))?;
        tr.absorb_bytes(b"flat_init_hash", &h0);
        let alpha_u = challenge_q64_ext_vec(&mut tr, b"flat_init_alpha", kappa * R128_D);
        let gamma_0 = challenge_q64_ext(&mut tr, b"flat_init_gamma");
        let rhs = cur_u.dot_q64_ext(&alpha_u).add(gamma_0.mul(cur_claim));
        let mu_tail = (cur_polys * R128_D).trailing_zeros() as usize;
        let (r_new, final_a, final_b) = verify_deg2_q64(rhs, mu_tail, sc0, &mut tr, b"flat_init_sc")
            .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = params
            .tail
            .tree
            .eval_transpose_at_q64(&alpha_u, &r_new)
            .add(gamma_0.mul(eval_eq_q64_lsb(&cur_r, &r_new)));
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: flat_init sumcheck final_b mismatch",
            ));
        }
        cur_r = r_new;
        cur_claim = final_a;
        cur_u_hash = Some(h0);
    } else if proof.flat_init_hash.is_some() || proof.flat_init_sc.is_some() {
        return Err(VerifyError::InvalidDimension("unexpected flat_init proof"));
    }

    for (rd_idx, (&k, trd)) in params
        .tail
        .arities
        .iter()
        .zip(proof.tail_rounds.iter())
        .enumerate()
    {
        let log_k = k.trailing_zeros() as usize;
        let sub_polys = cur_polys / k;
        let log_sub = sub_polys.trailing_zeros() as usize;
        let expected_chunk_nodes = if params.matrix_mode == MatrixMode::FlatMsIs {
            k
        } else {
            k - 1
        };
        if trd.chunk_nodes.len() != expected_chunk_nodes {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_nodes count mismatch"));
        }
        if trd.chunk_zs.len() != k {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_zs count mismatch"));
        }
        for u in &trd.chunk_nodes {
            if u.kappa() != kappa {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail node rank mismatch"));
            }
            u.absorb_into(b"tail_u", &mut tr);
        }
        absorb_z_polys(b"tail_z", &trd.chunk_zs, &mut tr);

        // Verify scalar consistency: `sum_{j=0}^{k-1} eq(r_top, j) * <eq(r_coeff), Z_j> == cur_claim`
        let eq_coeff = build_eq_table_q64_lsb(&cur_r[..R128_LOG_D]);
        let eq_top = build_eq_table_q64_lsb(&cur_r[R128_LOG_D + log_sub..]);
        let mut z_scalar_acc = Q64Ext::ZERO;
        for j in 0..k {
            let mut dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                dot.add_mul(eq_coeff[i], trd.chunk_zs[j][i]);
            }
            z_scalar_acc = z_scalar_acc.add(eq_top[j].mul(dot.finalize()));
        }
        if z_scalar_acc != cur_claim {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_zs scalar consistency failed"));
        }

        // Verify SHAKE256 digest (`FlatMsIs`) or derive last chunk node (`TreeVsis`), then fold!
        let all_nodes = if params.matrix_mode == MatrixMode::FlatMsIs {
            let exp_h = cur_u_hash.ok_or(VerifyError::CommitmentMismatch(
                "kestrel_reset: missing tail chunk hash",
            ))?;
            if hash_q64_nodes(b"flat_tail_u", &trd.chunk_nodes) != exp_h {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: tail chunk hash mismatch",
                ));
            }
            trd.chunk_nodes.clone()
        } else {
            let last_u =
                derive_last_tail_node(&params.tail.tree, cur_depth, &cur_u, &trd.chunk_nodes, k);
            let mut v = trd.chunk_nodes.clone();
            v.push(last_u);
            v
        };

        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        cur_u = fold_tail_nodes(&all_nodes, &cs);
        let folded_z = fold_tail_zs(&trd.chunk_zs, &cs);

        let is_last = rd_idx + 1 == params.tail.arities.len();
        if !is_last {
            let kn = trd
                .kn_reset
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing tail KN reset"))?;
            if params.matrix_mode == MatrixMode::FlatMsIs {
                let nh = kn.next_hash.ok_or(VerifyError::CommitmentMismatch(
                    "kestrel_reset: missing tail next_hash",
                ))?;
                tr.absorb_bytes(b"tail_next_hash", &nh);
                cur_u_hash = Some(nh);
            } else if kn.next_hash.is_some() {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: unexpected tail next_hash in TreeVsis",
                ));
            }
            if kn.y.len() != KN_OUT {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN y length mismatch"));
            }
            let chunk_scalars = sub_polys * R128_D;
            let kn_t = Kn32x32::sample(&mut tr, b"tail_kn_pi", chunk_scalars);
            absorb_kn_y(b"tail_kn_y", &kn.y, &mut tr);

            let max_l2 = 11u128 * params.tail.round_betas[rd_idx];
            if l2_norm_sq_i64(&kn.y) > max_l2.saturating_mul(max_l2) {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN norm bound exceeded"));
            }
            let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", KN_OUT);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
            let alpha_u = if params.matrix_mode == MatrixMode::FlatMsIs {
                Some(challenge_q64_ext_vec(&mut tr, b"tail_alpha_u", kappa * R128_D))
            } else {
                None
            };
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            let mut z_dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                z_dot.add_mul(alpha_z[i], folded_z[i]);
            }
            let mut rhs = z_dot
                .finalize()
                .add(gamma_t.mul(dot_eta_y(&eta_t, &kn.y)));
            if let Some(au) = &alpha_u {
                let g2 = gamma_t.mul(gamma_t);
                rhs = rhs.add(g2.mul(cur_u.dot_q64_ext(au)));
            }
            let mu_sub = chunk_scalars.trailing_zeros() as usize;
            let (r_new, final_a, final_b) =
                verify_deg2_q64(rhs, mu_sub, &kn.sc, &mut tr, b"tail_sc")
                    .map_err(VerifyError::SumcheckFailed)?;

            // Expected `final_b = eq(r_poly_rest, r_new_poly) * <eq(r_new_coeff), alpha_z> + gamma_t * (Pi_t^T eta_t)~(r_new) [+ gamma_t^2 * (A_rd^T alpha_u)~(r_new)]`
            let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
            let eq_new_coeff = build_eq_table_q64_lsb(&r_new[..R128_LOG_D]);
            let mut az_new = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                az_new.add_mul(eq_new_coeff[i], alpha_z[i]);
            }
            let mut expected_b = eval_eq_q64_lsb(r_poly_rest, &r_new[R128_LOG_D..])
                .mul(az_new.finalize())
                .add(gamma_t.mul(kn_t.eval_transpose_at_q64(&eta_t, &r_new)));
            if let Some(au) = &alpha_u {
                let g2 = gamma_t.mul(gamma_t);
                expected_b = expected_b.add(
                    g2.mul(
                        params.tail.flat_round_mats[rd_idx].eval_transpose_at_q64(au, &r_new),
                    ),
                );
            }
            if final_b != expected_b {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN sumcheck final_b mismatch"));
            }
            cur_r = r_new;
            cur_claim = final_a;
        } else {
            cur_r.truncate(R128_LOG_D + log_sub);
            last_folded_z = Some(folded_z);
        }

        cur_polys = sub_polys;
        if params.matrix_mode == MatrixMode::TreeVsis {
            cur_depth -= log_k;
        }
    }

    // Final leaf checks!
    let expected_leaf_len = params.tail.leaf_polys * R128_D;
    if proof.leaf.len() != expected_leaf_len {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf length mismatch"));
    }
    // 1. Strict L_inf wire-packing bound & strict L2 norm bound
    let max_abs = 1u64 << (params.tail.leaf_bits - 1);
    if linf_norm_i64(&proof.leaf) >= max_abs {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf L_inf packing bound exceeded"));
    }
    if l2_norm_sq_i64(&proof.leaf)
        > params
            .tail
            .leaf_beta
            .saturating_mul(params.tail.leaf_beta)
    {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf L2 norm bound exceeded"));
    }
    // 2. Leaf commitment check: `A_leaf * leaf == cur_u (mod q)`
    let leaf_comm = if params.matrix_mode == MatrixMode::FlatMsIs {
        if let Some(last_mat) = params.tail.flat_round_mats.last() {
            last_mat.commit_i64(&proof.leaf)
        } else {
            params.tail.tree.commit_i64(&proof.leaf)
        }
    } else {
        let leaf_tree = params.tail.tree.subtree(params.tail.leaf_polys);
        leaf_tree.commit_i64(&proof.leaf)
    };
    if leaf_comm != cur_u {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf commitment mismatch"));
    }
    // 3. Leaf evaluation check
    if let Some(expected_z) = last_folded_z {
        let eq_poly = build_eq_table_q64_lsb(&cur_r[R128_LOG_D..]);
        let mut got_z = [Q64ExtAcc::ZERO; R128_D];
        for rho in 0..params.tail.leaf_polys {
            let e = eq_poly[rho];
            let sl = &proof.leaf[rho * R128_D..(rho + 1) * R128_D];
            for i in 0..R128_D {
                if sl[i] != 0 {
                    got_z[i].add_scaled_i64(e, sl[i]);
                }
            }
        }
        for i in 0..R128_D {
            if got_z[i].finalize() != expected_z[i] {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf evaluation polynomial mismatch"));
            }
        }
    } else {
        // Zero tail rounds (tiny `m_len` where `cur_polys <= leaf_polys`): direct scalar MLE check!
        let eq = build_eq_table_q64_lsb(&cur_r);
        let mut acc = Q64ExtAcc::ZERO;
        for i in 0..proof.leaf.len() {
            if proof.leaf[i] != 0 {
                acc.add_scaled_i64(eq[i], proof.leaf[i]);
            }
        }
        if acc.finalize() != cur_claim {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: direct leaf scalar MLE mismatch"));
        }
    }

    Ok(())
}

