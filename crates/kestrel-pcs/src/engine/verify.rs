//! Kestrel PCS multi-stage opening verifier (`verify_inner`, `verify_with_seed_inner`, `verify_split_inner`).

use talon_math::config::par_join;
use talon_math::field::q64::{
    Challenge128, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D, build_eq_table_q64_lsb, challenge_q64_ext,
    challenge_q64_ext_vec, eval_eq_q64_lsb, verify_deg2_q64,
};
use talon_math::projections::bin1::{
    BIN1_2L_NORM_SQ_NUM, BIN1_NORM_SQ_NUM, BIN1_OUT, Bin1Proj2Level, Bin1Proj256,
};
use talon_math::projections::kane_nelson::{KN_OUT, Kn32x32, KnProjection, absorb_kn_y, dot_eta_y};
use talon_math::transcript::Transcript;

use crate::bridge::{
    absorb_z_polys, eval_bridge_linear_at, eval_bridge_linear_at_bin1_2l,
    eval_bridge_linear_at_core, fold_tail_nodes, fold_tail_zs, hash_q64_nodes, hash_z_polys_q64,
};
use crate::error::VerifyError;
use crate::gadget::{check_bin1_norm, check_l2_and_linf_bound, is_canon_q64_ext, linf_norm_i64};
use crate::params::{KestrelCommitment, KestrelParams, KestrelProof, TailMode};
use crate::tail::compact32::{verify_compact32_tail, verify_precommit_compact32_tail};
use crate::tail::compact36::{verify_compact_tail, verify_precommit_compact_tail};
use crate::tail::ultra::{verify_precommit_ultra_tail, verify_ultra_tail};
use crate::tree_ajtai::Q64SisNode;

/// Verify a Split-Root `KestrelResetPcs` proof binding `u_left` to `w[0..m_len/2]` and `u_right` to `w[m_len/2..m_len]`.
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
    if params.stages.is_empty() {
        return Err(VerifyError::InvalidDimension(
            "kestrel_reset: split-root verification requires at least one 2-tier outer stage",
        ));
    }
    if u_right.kappa() != params.profile.kappa() || !u_right.is_canonical() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: right root commitment rank or canonicality mismatch",
        ));
    }
    let comm = KestrelCommitment {
        root: u_left.clone(),
    };
    verify_inner_impl(
        params,
        &comm,
        Some(u_right),
        r_query,
        claim,
        proof,
        extra_seed,
    )
}

/// Verify a Multi-Stage KN-Reset Kestrel opening proof.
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
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: query dimension mismatch",
        ));
    }
    if !r_query.iter().all(|&ri| is_canon_q64_ext(ri)) || !is_canon_q64_ext(claim) {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: non-canonical query or claim",
        ));
    }
    if comm.root.kappa() != params.profile.kappa() || !comm.root.is_canonical() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: root commitment rank or canonicality mismatch",
        ));
    }
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: stage proof count mismatch",
        ));
    }
    if params.tail_mode == TailMode::Fanned {
        if proof.tail_rounds.len() != params.tail.arities.len()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail round count mismatch",
            ));
        }
    } else if params.tail_mode == TailMode::Compact36 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_none()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: compact tail presence mismatch",
            ));
        }
    } else if params.tail_mode == TailMode::Compact32 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_none()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: compact32 tail presence mismatch",
            ));
        }
    } else if !proof.tail_rounds.is_empty()
        || proof.compact_tail.is_some()
        || proof.compact32_tail.is_some()
        || proof.ultra_tail.is_none()
    {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: ultra tail presence mismatch",
        ));
    }

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    tr.absorb_bytes(b"params_digest", &params.params_digest());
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
            .ok_or(VerifyError::InvalidDimension(
                "missing stage1 KN projection",
            ))?;
        let sc1 = proof
            .stage1_sc
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing stage1 KN sumcheck"))?;
        if y1.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: stage1 y length mismatch",
            ));
        }
        let kn1 = KnProjection::sample(&mut tr, b"kn1_pi", params.m_len, params.m_len);
        absorb_kn_y(b"kn1_y", y1, &mut tr);
        let cfac1 = KnProjection::completeness_factor(params.m_len);
        let max_l2 = cfac1
            .checked_mul(beta1)
            .ok_or(VerifyError::NormBoundExceeded(
                "kestrel_reset: stage1 KN norm bound overflow",
            ))?;
        check_l2_and_linf_bound(y1, max_l2, "kestrel_reset: stage1 KN norm bound exceeded")?;
        let eta1 = challenge_q64_ext_vec(&mut tr, b"kn1_eta", KN_OUT);
        let gamma1 = challenge_q64_ext(&mut tr, b"kn1_gamma");

        let rhs = cur_claim.add(gamma1.mul(dot_eta_y(&eta1, y1)));
        let (r_new, final_a, final_b) = verify_deg2_q64(rhs, params.mu, sc1, &mut tr, b"kn1_sc")
            .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = eval_eq_q64_lsb(&cur_r, &r_new)
            .add(gamma1.mul(kn1.eval_transpose_at_q64(&eta1, &r_new)));
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: stage1 KN sumcheck final_b mismatch",
            ));
        }
        cur_r = r_new;
        cur_claim = final_a;
    } else if proof.stage1_y.is_some() || proof.stage1_sc.is_some() {
        return Err(VerifyError::InvalidDimension("unexpected stage1 KN proof"));
    }

    // Verify Stage 0 (if present), then hand off to shared remaining stages + tail verifier
    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;
    let mut cur_u_hash: Option<[u8; 32]> = None;
    if let Some((st0, st0_proof)) = params.stages.first().zip(proof.stages.first()) {
        let lay = &st0.layout;
        if !st0_proof.aux_u_z.is_empty() || !st0_proof.aux_y_w.is_empty() {
            return Err(VerifyError::InvalidDimension(
                "kestrel_reset: unexpected fused aux fields in standard proof",
            ));
        }
        // CRIT-1: validate & absorb pre-challenge `u_z` strictly before `fold_c`
        if st0_proof.u_z.kappa() != lay.kappa_z || !st0_proof.u_z.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: stage0 u_z rank or canonicality mismatch",
            ));
        }
        st0_proof.u_z.absorb_into(b"u_z", &mut tr);

        let is_compact_last = params.stages.len() == 1
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        enum NextProj {
            None,
            Kn(KnProjection, Vec<Q64Ext>),
            Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
        }
        let next_proj = if is_compact_last {
            if st0_proof.u_next.kappa() != 0
                || st0_proof.u_next_hash.is_some()
                || !st0_proof.y_next.is_empty()
                || st0_proof.y_nonce != 0
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: unexpected stage0 u_next/y_next with compact tail",
                ));
            }
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof =
                    proof
                        .compact32_tail
                        .as_ref()
                        .ok_or(VerifyError::InvalidDimension(
                            "missing compact32 tail proof",
                        ))?;
                stage0_ct32_b0 = Some(verify_precommit_compact32_tail(
                    ct32_p, ct32_proof, &mut tr,
                )?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            NextProj::None
        } else {
            let is_flat_hash_last = params.stages.len() == 1 && !params.tail.arities.is_empty();
            if is_flat_hash_last {
                let h = st0_proof
                    .u_next_hash
                    .ok_or(VerifyError::CommitmentMismatch(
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
                if st0_proof.u_next_hash.is_some()
                    || st0_proof.u_next.kappa() != expected_next_kappa
                    || !st0_proof.u_next.is_canonical()
                {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage u_next rank or canonicality mismatch",
                    ));
                }
                st0_proof.u_next.absorb_into(b"u_next", &mut tr);
            }

            if params.stage_uses_bin1_2l(0) {
                if st0_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage Bin1_2L y_next length mismatch",
                    ));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::try_from_seed_and_nonce(
                    seed1,
                    seed2,
                    st0_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                )
                .ok_or(VerifyError::NormBoundExceeded(
                    "kestrel_reset: stage Bin1_2L nonce exceeds BIN1_MAX_NONCE",
                ))?;
                tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);
                check_bin1_norm(
                    &st0_proof.y_next,
                    lay.beta_next,
                    BIN1_2L_NORM_SQ_NUM,
                    "kestrel_reset: stage Bin1_2L norm bound exceeded",
                )?;
                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                NextProj::Bin1_2L(b2, eta_next)
            } else {
                if st0_proof.y_next.len() != KN_OUT || st0_proof.y_nonce != 0 {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage y_next length or nonce mismatch",
                    ));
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
                let max_l2 =
                    cfac.checked_mul(lay.beta_next)
                        .ok_or(VerifyError::NormBoundExceeded(
                            "kestrel_reset: stage KN norm bound overflow",
                        ))?;
                check_l2_and_linf_bound(
                    &st0_proof.y_next,
                    max_l2,
                    "kestrel_reset: stage KN projection norm bound exceeded",
                )?;
                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                NextProj::Kn(kn_next, eta_next)
            }
        };

        // CRIT-5: verify direct `Bin1Proj256` on `G_w(w_hat)` when `ell_w > 1`
        let bin1_w_state = if lay.ell_w > 1 {
            if st0_proof.y_w.len() != BIN1_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: stage0 y_w length mismatch",
                ));
            }
            let seed_w = tr.challenge_seed(b"bin1_w_pi");
            let bw =
                Bin1Proj256::try_from_seed_and_nonce(seed_w, st0_proof.y_w_nonce, lay.r_i * R128_D)
                    .ok_or(VerifyError::NormBoundExceeded(
                        "kestrel_reset: stage0 y_w nonce exceeds BIN1_MAX_NONCE",
                    ))?;
            tr.absorb_bytes(b"bin1_w_nonce", &st0_proof.y_w_nonce.to_le_bytes());
            absorb_kn_y(b"bin1_w_y", &st0_proof.y_w, &mut tr);
            check_bin1_norm(
                &st0_proof.y_w,
                lay.beta_w,
                BIN1_NORM_SQ_NUM,
                "kestrel_reset: stage0 Bin1_w norm bound exceeded",
            )?;
            let eta_w = challenge_q64_ext_vec(&mut tr, b"bin1_w_eta", BIN1_OUT);
            Some((bw, eta_w))
        } else {
            if !st0_proof.y_w.is_empty() || st0_proof.y_w_nonce != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: unexpected stage0 y_w for ell_w == 1",
                ));
            }
            None
        };
        let bin1_w_pair = bin1_w_state.as_ref().map(|(bw, eta)| (bw, eta.as_slice()));

        let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
        let alpha_b_right = if split_right_root.is_some() {
            Some(challenge_q64_ext_vec(
                &mut tr,
                b"alpha_b_r",
                lay.kappa * R128_D,
            ))
        } else {
            None
        };
        let alpha_bz = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay.kappa_z * R128_D);
        let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa_a_mat * R128_D);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let g5 = g4.mul(gamma);
        let g6 = g3.mul(g3);
        let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
        if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
            b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
        }
        let mut rhs = b_rhs
            .add(g3.mul(cur_claim))
            .add(g4.mul(st0_proof.u_z.dot_q64_ext(&alpha_bz)));
        if let Some((_, eta_w)) = &bin1_w_state {
            rhs = rhs.add(g5.mul(dot_eta_y(eta_w, &st0_proof.y_w)));
        }
        match &next_proj {
            NextProj::None => {}
            NextProj::Kn(_, eta_next) | NextProj::Bin1_2L(_, eta_next) => {
                rhs = rhs.add(g6.mul(dot_eta_y(eta_next, &st0_proof.y_next)));
            }
        }

        let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = match &next_proj {
            NextProj::None => eval_bridge_linear_at_core(
                st0,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                gamma,
            ),
            NextProj::Kn(kn_next, eta_next) => eval_bridge_linear_at(
                st0,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                kn_next,
                eta_next,
                gamma,
            ),
            NextProj::Bin1_2L(b2, eta_next) => eval_bridge_linear_at_bin1_2l(
                st0,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                b2,
                eta_next,
                gamma,
            ),
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: bridge sumcheck final_b mismatch",
            ));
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
        if !st_proof.aux_u_z.is_empty() || !st_proof.aux_y_w.is_empty() {
            return Err(VerifyError::InvalidDimension(
                "kestrel_reset: unexpected fused aux fields in continuation stage",
            ));
        }
        // CRIT-1: validate & absorb pre-challenge `u_z` strictly before `fold_c`
        if st_proof.u_z.kappa() != lay.kappa_z || !st_proof.u_z.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: stage u_z rank or canonicality mismatch",
            ));
        }
        st_proof.u_z.absorb_into(b"u_z", &mut tr);

        let is_compact_last = st_idx + 1 == params.stages.len()
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        enum NextProj {
            None,
            Kn(KnProjection, Vec<Q64Ext>),
            Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
        }
        let next_proj = if is_compact_last {
            if st_proof.u_next.kappa() != 0
                || st_proof.u_next_hash.is_some()
                || !st_proof.y_next.is_empty()
                || st_proof.y_nonce != 0
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: unexpected stage u_next/y_next with compact tail",
                ));
            }
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof =
                    proof
                        .compact32_tail
                        .as_ref()
                        .ok_or(VerifyError::InvalidDimension(
                            "missing compact32 tail proof",
                        ))?;
                ct32_b0 = Some(verify_precommit_compact32_tail(
                    ct32_p, ct32_proof, &mut tr,
                )?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            NextProj::None
        } else {
            let is_flat_hash_last =
                st_idx + 1 == params.stages.len() && !params.tail.arities.is_empty();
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
                if st_proof.u_next_hash.is_some()
                    || st_proof.u_next.kappa() != expected_next_kappa
                    || !st_proof.u_next.is_canonical()
                {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage u_next rank or canonicality mismatch",
                    ));
                }
                st_proof.u_next.absorb_into(b"u_next", &mut tr);
            }

            if params.stage_uses_bin1_2l(st_idx) {
                if st_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage Bin1_2L y_next length mismatch",
                    ));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::try_from_seed_and_nonce(
                    seed1,
                    seed2,
                    st_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                )
                .ok_or(VerifyError::NormBoundExceeded(
                    "kestrel_reset: stage Bin1_2L nonce exceeds BIN1_MAX_NONCE",
                ))?;
                tr.absorb_bytes(b"bin1_2l_nonce", &st_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);
                check_bin1_norm(
                    &st_proof.y_next,
                    lay.beta_next,
                    BIN1_2L_NORM_SQ_NUM,
                    "kestrel_reset: stage Bin1_2L norm bound exceeded",
                )?;
                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                NextProj::Bin1_2L(b2, eta_next)
            } else {
                if st_proof.y_next.len() != KN_OUT || st_proof.y_nonce != 0 {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: stage y_next length or nonce mismatch",
                    ));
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
                let max_l2 =
                    cfac.checked_mul(lay.beta_next)
                        .ok_or(VerifyError::NormBoundExceeded(
                            "kestrel_reset: stage KN norm bound overflow",
                        ))?;
                check_l2_and_linf_bound(
                    &st_proof.y_next,
                    max_l2,
                    "kestrel_reset: stage KN projection norm bound exceeded",
                )?;
                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                NextProj::Kn(kn_next, eta_next)
            }
        };

        // CRIT-5: verify direct `Bin1Proj256` on `G_w(w_hat)` when `ell_w > 1`
        let bin1_w_state = if lay.ell_w > 1 {
            if st_proof.y_w.len() != BIN1_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: stage y_w length mismatch",
                ));
            }
            let seed_w = tr.challenge_seed(b"bin1_w_pi");
            let bw =
                Bin1Proj256::try_from_seed_and_nonce(seed_w, st_proof.y_w_nonce, lay.r_i * R128_D)
                    .ok_or(VerifyError::NormBoundExceeded(
                        "kestrel_reset: stage y_w nonce exceeds BIN1_MAX_NONCE",
                    ))?;
            tr.absorb_bytes(b"bin1_w_nonce", &st_proof.y_w_nonce.to_le_bytes());
            absorb_kn_y(b"bin1_w_y", &st_proof.y_w, &mut tr);
            check_bin1_norm(
                &st_proof.y_w,
                lay.beta_w,
                BIN1_NORM_SQ_NUM,
                "kestrel_reset: stage Bin1_w norm bound exceeded",
            )?;
            let eta_w = challenge_q64_ext_vec(&mut tr, b"bin1_w_eta", BIN1_OUT);
            Some((bw, eta_w))
        } else {
            if !st_proof.y_w.is_empty() || st_proof.y_w_nonce != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: unexpected stage y_w for ell_w == 1",
                ));
            }
            None
        };
        let bin1_w_pair = bin1_w_state.as_ref().map(|(bw, eta)| (bw, eta.as_slice()));

        let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
        let alpha_bz = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay.kappa_z * R128_D);
        let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa_a_mat * R128_D);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let g5 = g4.mul(gamma);
        let g6 = g3.mul(g3);
        let mut rhs = cur_u
            .dot_q64_ext(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(st_proof.u_z.dot_q64_ext(&alpha_bz)));
        if let Some((_, eta_w)) = &bin1_w_state {
            rhs = rhs.add(g5.mul(dot_eta_y(eta_w, &st_proof.y_w)));
        }
        match &next_proj {
            NextProj::None => {}
            NextProj::Kn(_, eta_next) | NextProj::Bin1_2L(_, eta_next) => {
                rhs = rhs.add(g6.mul(dot_eta_y(eta_next, &st_proof.y_next)));
            }
        }

        let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = match &next_proj {
            NextProj::None => eval_bridge_linear_at_core(
                st,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                None,
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                gamma,
            ),
            NextProj::Kn(kn_next, eta_next) => eval_bridge_linear_at(
                st,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                None,
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                kn_next,
                eta_next,
                gamma,
            ),
            NextProj::Bin1_2L(b2, eta_next) => eval_bridge_linear_at_bin1_2l(
                st,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                None,
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                b2,
                eta_next,
                gamma,
            ),
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: bridge sumcheck final_b mismatch",
            ));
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
            .ok_or(VerifyError::InvalidDimension(
                "missing compact32 tail proof",
            ))?;
        let b0 = ct32_b0.ok_or(VerifyError::InvalidDimension(
            "missing compact32 tail bin1_0",
        ))?;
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

    // Verify 1-tier flat Ajtai KN-reset Tail
    struct FinalTailRoundState<'a> {
        k: usize,
        log_sub: usize,
        exp_h: [u8; 32],
        z_hash: [u8; 32],
        cs: Vec<Challenge128>,
        chunk_nodes: &'a [Q64SisNode],
        chunk_zs: &'a [[Q64Ext; R128_D]],
        r_full: Vec<Q64Ext>,
        claim: Q64Ext,
    }
    let mut cur_polys = params.tail.tree.n_polys;
    let mut final_round_state: Option<FinalTailRoundState<'_>> = None;
    let kappa = params.profile.kappa();

    let expect_flat_init = proof.stages.is_empty() && !params.tail.arities.is_empty();
    if expect_flat_init {
        let h0 = proof.flat_init_hash.ok_or(VerifyError::InvalidDimension(
            "missing flat_init_hash for zero-stage Fanned tail",
        ))?;
        let sc0 = proof
            .flat_init_sc
            .as_ref()
            .ok_or(VerifyError::InvalidDimension(
                "missing flat_init_sc for zero-stage Fanned tail",
            ))?;
        tr.absorb_bytes(b"flat_init_hash", &h0);
        let alpha_u = challenge_q64_ext_vec(&mut tr, b"flat_init_alpha", kappa * R128_D);
        let gamma_0 = challenge_q64_ext(&mut tr, b"flat_init_gamma");
        let rhs = cur_u.dot_q64_ext(&alpha_u).add(gamma_0.mul(cur_claim));
        let mu_tail = (cur_polys * R128_D).trailing_zeros() as usize;
        let (r_new, final_a, final_b) =
            verify_deg2_q64(rhs, mu_tail, sc0, &mut tr, b"flat_init_sc")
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
        let is_last = rd_idx + 1 == params.tail.arities.len();
        let sub_polys = cur_polys / k;
        let log_sub = sub_polys.trailing_zeros() as usize;

        if is_last {
            if trd.chunk_nodes.len() != k.saturating_sub(1) {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: final tail chunk_nodes count mismatch",
                ));
            }
            if trd.chunk_zs.len() != k.saturating_sub(1) {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: final tail chunk_zs count mismatch",
                ));
            }
            if trd.kn_reset.is_some() {
                return Err(VerifyError::InvalidDimension(
                    "unexpected tail KN reset on final round",
                ));
            }
            let z_hash = trd.z_hash.ok_or(VerifyError::CommitmentMismatch(
                "kestrel_reset: missing final tail z_hash",
            ))?;
            let exp_h = cur_u_hash.ok_or(VerifyError::CommitmentMismatch(
                "kestrel_reset: missing tail chunk hash",
            ))?;
            for u in &trd.chunk_nodes {
                if u.kappa() != kappa || !u.is_canonical() {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: tail node rank or canonicality mismatch",
                    ));
                }
            }
            for z_poly in &trd.chunk_zs {
                if !z_poly.iter().all(|&c| is_canon_q64_ext(c)) {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_reset: non-canonical tail chunk_z",
                    ));
                }
            }
            tr.absorb_bytes(b"tail_z_hash", &z_hash);
            let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
            final_round_state = Some(FinalTailRoundState {
                k,
                log_sub,
                exp_h,
                z_hash,
                cs,
                chunk_nodes: &trd.chunk_nodes,
                chunk_zs: &trd.chunk_zs,
                r_full: cur_r.clone(),
                claim: cur_claim,
            });
            cur_r.truncate(R128_LOG_D + log_sub);
            cur_polys = sub_polys;
            continue;
        }

        if trd.z_hash.is_some() {
            return Err(VerifyError::InvalidDimension(
                "unexpected tail z_hash on non-final round",
            ));
        }
        if trd.chunk_nodes.len() != k {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail chunk_nodes count mismatch",
            ));
        }
        if trd.chunk_zs.len() != k {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail chunk_zs count mismatch",
            ));
        }
        for u in &trd.chunk_nodes {
            if u.kappa() != kappa || !u.is_canonical() {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: tail node rank or canonicality mismatch",
                ));
            }
            u.absorb_into(b"tail_u", &mut tr);
        }
        for z_poly in &trd.chunk_zs {
            if !z_poly.iter().all(|&c| is_canon_q64_ext(c)) {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_reset: non-canonical tail chunk_z",
                ));
            }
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
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail chunk_zs scalar consistency failed",
            ));
        }

        // Verify SHAKE256 digest binding the `k` flat chunk commitments, then fold!
        let exp_h = cur_u_hash.ok_or(VerifyError::CommitmentMismatch(
            "kestrel_reset: missing tail chunk hash",
        ))?;
        if hash_q64_nodes(b"flat_tail_u", &trd.chunk_nodes) != exp_h {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail chunk hash mismatch",
            ));
        }

        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        cur_u = fold_tail_nodes(&trd.chunk_nodes, &cs);
        let folded_z = fold_tail_zs(&trd.chunk_zs, &cs);

        let kn = trd
            .kn_reset
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing tail KN reset"))?;
        let nh = kn.next_hash.ok_or(VerifyError::CommitmentMismatch(
            "kestrel_reset: missing tail next_hash",
        ))?;
        tr.absorb_bytes(b"tail_next_hash", &nh);
        cur_u_hash = Some(nh);

        if kn.y.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail KN y length mismatch",
            ));
        }
        let chunk_scalars = sub_polys * R128_D;
        let kn_t = Kn32x32::sample(&mut tr, b"tail_kn_pi", chunk_scalars);
        absorb_kn_y(b"tail_kn_y", &kn.y, &mut tr);

        let max_l2 = 11u128.checked_mul(params.tail.round_betas[rd_idx]).ok_or(
            VerifyError::NormBoundExceeded("kestrel_reset: tail KN norm bound overflow"),
        )?;
        check_l2_and_linf_bound(&kn.y, max_l2, "kestrel_reset: tail KN norm bound exceeded")?;

        let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", KN_OUT);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
        let alpha_u = challenge_q64_ext_vec(&mut tr, b"tail_alpha_u", kappa * R128_D);
        let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

        let mut z_dot = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            z_dot.add_mul(alpha_z[i], folded_z[i]);
        }
        let g2 = gamma_t.mul(gamma_t);
        let rhs = z_dot
            .finalize()
            .add(gamma_t.mul(dot_eta_y(&eta_t, &kn.y)))
            .add(g2.mul(cur_u.dot_q64_ext(&alpha_u)));
        let mu_sub = chunk_scalars.trailing_zeros() as usize;
        let (r_new, final_a, final_b) = verify_deg2_q64(rhs, mu_sub, &kn.sc, &mut tr, b"tail_sc")
            .map_err(VerifyError::SumcheckFailed)?;

        // Expected `final_b = eq(r_poly_rest, r_new_poly) * <eq(r_new_coeff), alpha_z> + gamma_t * (Pi_t^T eta_t)~(r_new) + gamma_t^2 * (A_rd^T alpha_u)~(r_new)`
        let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
        let eq_new_coeff = build_eq_table_q64_lsb(&r_new[..R128_LOG_D]);
        let mut az_new = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            az_new.add_mul(eq_new_coeff[i], alpha_z[i]);
        }
        let expected_b = eval_eq_q64_lsb(r_poly_rest, &r_new[R128_LOG_D..])
            .mul(az_new.finalize())
            .add(gamma_t.mul(kn_t.eval_transpose_at_q64(&eta_t, &r_new)))
            .add(
                g2.mul(params.tail.flat_round_mats[rd_idx].eval_transpose_at_q64(&alpha_u, &r_new)),
            );
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: tail KN sumcheck final_b mismatch",
            ));
        }
        cur_r = r_new;
        cur_claim = final_a;
        cur_polys = sub_polys;
    }

    // Final leaf checks!
    let expected_leaf_len = params.tail.leaf_polys * R128_D;
    if proof.leaf.len() != expected_leaf_len {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: leaf length mismatch",
        ));
    }
    // 1. Strict L_inf wire-packing bound & strict checked L2 norm bound
    let max_abs = if params.tail.leaf_bits >= 64 {
        u64::MAX
    } else {
        1u64 << (params.tail.leaf_bits - 1)
    };
    if linf_norm_i64(&proof.leaf) >= max_abs {
        return Err(VerifyError::NormBoundExceeded(
            "kestrel_reset: leaf L_inf packing bound exceeded",
        ));
    }
    check_l2_and_linf_bound(
        &proof.leaf,
        params.tail.leaf_beta,
        "kestrel_reset: leaf L2 norm bound exceeded",
    )?;

    if let Some(fr) = final_round_state {
        // 2 & 3. Reconstruct u_0 and Z_0 from `leaf`, verify pre-challenge SHAKE256 digests and scalar claim!
        let last_mat = params.tail.flat_round_mats.last().unwrap();
        let eq_poly = build_eq_table_q64_lsb(&cur_r[R128_LOG_D..]);
        let (leaf_comm, got_z) = par_join(
            || last_mat.commit_i64(&proof.leaf),
            || {
                let mut acc = [Q64ExtAcc::ZERO; R128_D];
                for rho in 0..params.tail.leaf_polys {
                    let e = eq_poly[rho];
                    let sl = &proof.leaf[rho * R128_D..(rho + 1) * R128_D];
                    for i in 0..R128_D {
                        if sl[i] != 0 {
                            acc[i].add_scaled_i64(e, sl[i]);
                        }
                    }
                }
                std::array::from_fn::<Q64Ext, R128_D, _>(|i| acc[i].finalize())
            },
        );

        let mut sum_u = Q64SisNode::zero(kappa);
        for j in 1..fr.k {
            for r in 0..kappa {
                fr.cs[j - 1].mac_q64(&mut sum_u.polys[r], &fr.chunk_nodes[j - 1].polys[r]);
            }
        }
        let u0 = leaf_comm.sub(&sum_u);
        let mut full_nodes = Vec::with_capacity(fr.k);
        full_nodes.push(u0);
        full_nodes.extend_from_slice(fr.chunk_nodes);
        if hash_q64_nodes(b"flat_tail_u", &full_nodes) != fr.exp_h {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: final tail leaf Ajtai opening / hash mismatch",
            ));
        }

        let mut sum_z = [Q64Ext::ZERO; R128_D];
        for j in 1..fr.k {
            let prod = fr.cs[j - 1].mul_q64_ext(&fr.chunk_zs[j - 1]);
            for i in 0..R128_D {
                sum_z[i] = sum_z[i].add(prod[i]);
            }
        }
        let mut z0 = [Q64Ext::ZERO; R128_D];
        for i in 0..R128_D {
            z0[i] = got_z[i].sub(sum_z[i]);
        }
        let mut full_zs = Vec::with_capacity(fr.k);
        full_zs.push(z0);
        full_zs.extend_from_slice(fr.chunk_zs);
        if hash_z_polys_q64(b"flat_tail_z", &full_zs) != fr.z_hash {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: final tail Z_j hash / opening mismatch",
            ));
        }

        let eq_coeff = build_eq_table_q64_lsb(&fr.r_full[..R128_LOG_D]);
        let eq_top = build_eq_table_q64_lsb(&fr.r_full[R128_LOG_D + fr.log_sub..]);
        let mut z_scalar_acc = Q64Ext::ZERO;
        for j in 0..fr.k {
            let mut dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                dot.add_mul(eq_coeff[i], full_zs[j][i]);
            }
            z_scalar_acc = z_scalar_acc.add(eq_top[j].mul(dot.finalize()));
        }
        if z_scalar_acc != fr.claim {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: final tail chunk_zs scalar consistency failed",
            ));
        }
    } else {
        // Zero tail rounds (tiny `m_len` where `cur_polys <= leaf_polys`): direct commitment + scalar MLE check!
        let leaf_comm = params.tail.tree.commit_i64(&proof.leaf);
        if leaf_comm != cur_u {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: leaf commitment mismatch",
            ));
        }
        let eq = build_eq_table_q64_lsb(&cur_r);
        let mut acc = Q64ExtAcc::ZERO;
        for i in 0..proof.leaf.len() {
            if proof.leaf[i] != 0 {
                acc.add_scaled_i64(eq[i], proof.leaf[i]);
            }
        }
        if acc.finalize() != cur_claim {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: direct leaf scalar MLE mismatch",
            ));
        }
    }

    Ok(())
}
