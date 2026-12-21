//! Core multi-stage Kestrel PCS commit, open, split-root, and verify engine.

mod fused;

pub use fused::{
    open_fused_one_hot_with_seed_inner, plan_fused_aux_slots, verify_fused_with_seed_inner,
    FusedAuxOpenItem, FusedAuxSlot, FusedAuxVerifyItem,
};

use talon_math::config::par_for_chunks_mut;
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, eval_eq_q64_lsb,
    prove_deg2_q64_small, verify_deg2_q64, Challenge128, Q64Ext, Q64ExtAcc, SumcheckProofDeg2Q64,
    R128_D, R128_LOG_D,
};
use talon_math::kn::bin1::{
    Bin1Proj256, Bin1Proj2Level, BIN1_2L_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::kn::flat::{absorb_kn_y, dot_eta_y, l2_norm_sq_i64, Kn32x32, KnProjection, KN_OUT};
use talon_math::transcript::Transcript;

use crate::bridge::{
    absorb_z_polys, build_bridge_linear_vec, build_bridge_linear_vec_bin1_2l,
    build_bridge_linear_vec_core, commit_2tier_stage, commit_2tier_stage_half,
    commit_2tier_stage_one_hot, compute_stage_zs, compute_stage_zs_one_hot, decompose_zs,
    derive_last_tail_node, eval_bridge_linear_at, eval_bridge_linear_at_bin1_2l,
    eval_bridge_linear_at_core, fold_and_decompose_w, fold_and_decompose_w_one_hot,
    fold_tail_nodes, fold_tail_zs, SparseOneHotWitness,
};
use crate::error::VerifyError;
use crate::gadget::linf_norm_i64;
use crate::params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof,
    KestrelTailKnReset, KestrelTailRoundProof, TailMode,
};
use crate::tail::compact32::{
    precommit_compact32_tail, prove_compact32_tail, verify_compact32_tail,
    verify_precommit_compact32_tail, Compact32PreCommit,
};
use crate::tail::compact36::{
    precommit_compact_tail, prove_compact_tail, verify_compact_tail,
    verify_precommit_compact_tail, CompactPreCommit,
};
use crate::tail::ultra::{
    precommit_ultra_tail, prove_ultra_tail, verify_precommit_ultra_tail, verify_ultra_tail,
    UltraPreCommit,
};
use crate::tree_ajtai::Q64SisNode;

// =============================================================================
// 7. Public Commit / Open / Verify API
// =============================================================================

/// Commit to a witness `w in Z^{m_len}` under `params`.
pub fn commit_inner(params: &KestrelParams, w: &[i64]) -> KestrelCommitState {
    assert_eq!(w.len(), params.m_len);
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage(st0, w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let root = params.tail.tree.commit_i64(w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a: Vec::new(),
            stage0_t_hat_b: Vec::new(),
        }
    }
}

/// Half-commitment state for Split-Root `KestrelResetPcs` (left half committed before challenge,
/// right half committed after challenge, opened together in one single shared Kestrel proof!).
pub struct KestrelHalfState {
    pub root: Q64SisNode,
    pub stage0_t_hat_a: Vec<i64>,
    pub stage0_t_hat_b: Vec<i64>,
}

/// Commit to the left half (`m_len / 2` scalars) of a Split-Root `KestrelResetPcs` witness.
pub fn commit_half_inner(params: &KestrelParams, w_half: &[i64]) -> KestrelHalfState {
    let st0 = params.stages.first().expect("split-root requires at least 1 2-tier stage");
    let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage_half(st0, w_half);
    KestrelHalfState {
        root,
        stage0_t_hat_a,
        stage0_t_hat_b,
    }
}

/// Commit to a streaming `SparseOneHotWitness` under `params` without materializing a dense `i64` vector.
pub fn commit_one_hot_inner(
    params: &KestrelParams,
    witness: &SparseOneHotWitness,
) -> KestrelCommitState {
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage_one_hot(st0, witness);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let w = witness.to_dense_i64(params.m_len);
        commit_inner(params, &w)
    }
}

/// Open a `SparseOneHotWitness` at `r_query` with optional external Fiat-Shamir bridge seed,
/// streaming Stage 0 directly from the sparse one-hot indices.
pub fn open_one_hot_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    witness: &SparseOneHotWitness,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    if params.stages.is_empty() || params.stage1_kn_beta.is_some() {
        let w = witness.to_dense_i64(params.m_len);
        return open_inner_impl(params, state, None, Stage0Source::Dense(&w), r_query, claim, extra_seed);
    }
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::OneHot(witness),
        r_query,
        claim,
        extra_seed,
    )
}

/// Open `w~(r_query) = claim` for a Split-Root commitment `(left_state, right_state)` where
/// `left_state` independently binds `w[0..m_len/2]` and `right_state` independently binds `w[m_len/2..m_len]`.
pub fn open_split_inner(
    params: &KestrelParams,
    left: &KestrelHalfState,
    right: &KestrelHalfState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    let mut t_a = Vec::with_capacity(left.stage0_t_hat_a.len() + right.stage0_t_hat_a.len());
    t_a.extend_from_slice(&left.stage0_t_hat_a);
    t_a.extend_from_slice(&right.stage0_t_hat_a);
    let mut t_b = Vec::with_capacity(left.stage0_t_hat_b.len() + right.stage0_t_hat_b.len());
    t_b.extend_from_slice(&left.stage0_t_hat_b);
    t_b.extend_from_slice(&right.stage0_t_hat_b);
    let combined_state = KestrelCommitState {
        commitment: KestrelCommitment {
            root: left.root.clone(),
        },
        stage0_t_hat_a: t_a,
        stage0_t_hat_b: t_b,
    };
    open_inner_impl(
        params,
        &combined_state,
        Some(&right.root),
        Stage0Source::Dense(w),
        r_query,
        claim,
        None,
    )
}

/// Open `w~(r_query) = claim` (LSB-first `r_query in F_{q^2}^{mu}`) using Multi-Stage KN-Reset $\Kestrel$.
pub fn open_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_inner_impl(params, state, None, Stage0Source::Dense(w), r_query, claim, None)
}

/// Open `w~(r_query) = claim` with an external 32-byte Fiat-Shamir bridge seed absorbed into the transcript.
pub fn open_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: &[u8; 32],
) -> KestrelProof {
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::Dense(w),
        r_query,
        claim,
        Some(extra_seed),
    )
}

enum Stage0Source<'a> {
    Dense(&'a [i64]),
    OneHot(&'a SparseOneHotWitness),
}

fn open_inner_impl(
    params: &KestrelParams,
    state: &KestrelCommitState,
    split_right_root: Option<&Q64SisNode>,
    source: Stage0Source<'_>,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    if let Stage0Source::Dense(w) = source {
        assert_eq!(w.len(), params.m_len);
    }
    assert_eq!(r_query.len(), params.mu);

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    if let Some(seed) = extra_seed {
        tr.absorb_bytes(b"ext_seed", seed);
    }
    state.commitment.root.absorb_into(b"u1", &mut tr);
    if let Some(ur) = split_right_root {
        ur.absorb_into(b"u1_right", &mut tr);
    }
    for &ri in r_query {
        ri.absorb_into(b"rq", &mut tr);
    }
    claim.absorb_into(b"claim", &mut tr);

    let mut cur_r = r_query.to_vec();
    let mut cur_claim = claim;

    // Optional Stage-1 Deferred KN (`Pi_reset^{(1)}`)
    let (stage1_y, stage1_sc) = if let Some(_beta1) = params.stage1_kn_beta {
        let w = match source {
            Stage0Source::Dense(w) => w,
            Stage0Source::OneHot(_) => unreachable!("stage1_kn_beta falls back to dense"),
        };
        let kn1 = KnProjection::sample(&mut tr, b"kn1_pi", params.m_len, params.m_len);
        let y1 = kn1.apply_i64(w);
        absorb_kn_y(b"kn1_y", &y1, &mut tr);
        let eta1 = challenge_q64_ext_vec(&mut tr, b"kn1_eta", KN_OUT);
        let gamma1 = challenge_q64_ext(&mut tr, b"kn1_gamma");

        let mut b_vec = build_eq_table_q64_lsb(&cur_r);
        kn1.add_scaled_transpose_into(&mut b_vec, &eta1, gamma1);
        let (sc1, r_new) = prove_deg2_q64_small(w, b_vec, &mut tr, b"kn1_sc");
        cur_r = r_new;
        cur_claim = sc1.final_a;
        (Some(y1), Some(sc1))
    } else {
        (None, None)
    };

    let mut cur_w_owned: Option<Vec<i64>> = None;
    let mut cur_t_hat_a = state.stage0_t_hat_a.clone();
    let mut cur_t_hat_b = state.stage0_t_hat_b.clone();
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    let mut stage0_ct_pre: Option<(CompactPreCommit, Kn32x32)> = None;
    let mut stage0_ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)> = None;
    let mut stage0_ul_pre: Option<(UltraPreCommit, Bin1Proj256)> = None;

    if let Some(st0) = params.stages.first() {
        let lay = &st0.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        let zs = match &source {
            Stage0Source::Dense(w) => compute_stage_zs(w, lay.r_i, lay.m_i, r_poly),
            Stage0Source::OneHot(oh) => compute_stage_zs_one_hot(oh, lay.r_i, lay.m_i, r_poly),
        };
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let w_hat = match &source {
            Stage0Source::Dense(w) => {
                fold_and_decompose_w(w, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad, &st0.a_tree.ntt)
            }
            Stage0Source::OneHot(oh) => {
                fold_and_decompose_w_one_hot(oh, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad)
            }
        };
        let z_hat = decompose_zs(&zs);

        let mut w_next = vec![0i64; lay.out_polys * R128_D];
        let w_off = lay.w_block.offset * R128_D;
        let t_off = lay.t_block.offset * R128_D;
        let z_off = lay.z_block.offset * R128_D;
        w_next[w_off..w_off + w_hat.len()].copy_from_slice(&w_hat);
        w_next[t_off..t_off + cur_t_hat_a.len()].copy_from_slice(&cur_t_hat_a);
        if let Some(tb) = lay.tb_block {
            let tb_off = tb.offset * R128_D;
            w_next[tb_off..tb_off + cur_t_hat_b.len()].copy_from_slice(&cur_t_hat_b);
        }
        w_next[z_off..z_off + z_hat.len()].copy_from_slice(&z_hat);

        let is_compact_last = params.stages.len() == 1
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, l_vec) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
            } else if let Some(ct32_p) = &params.compact32_tail {
                stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
            } else if let Some(ul_p) = &params.ultra_tail {
                stage0_ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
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
            let l_vec = build_bridge_linear_vec_core(
                st0,
                &cs,
                &cur_r,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
        } else {
            let (u_next, next_t_hat_a, next_t_hat_b) = if params.stages.len() > 1 {
                commit_2tier_stage(&params.stages[1], &w_next)
            } else {
                (params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
            };
            u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                    &mut tr,
                    b"bin1_2l_pi",
                    &w_next,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    lay.beta_next,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &b2.nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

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

                let l_vec = build_bridge_linear_vec_bin1_2l(
                    st0,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
            } else {
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                let y_next = kn_next.apply_i64(&w_next);
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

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

                let l_vec = build_bridge_linear_vec(
                    st0,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
            }
        };
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w_owned = Some(w_next);
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_next,
            y_next,
            y_nonce,
            bridge_sc,
        });
    }

    let tail_w_init = match cur_w_owned {
        Some(v) => v,
        None => match source {
            Stage0Source::Dense(w) => w.to_vec(),
            Stage0Source::OneHot(oh) => oh.to_dense_i64(params.m_len),
        },
    };
    open_remaining_stages_and_tail(
        params,
        1,
        tail_w_init,
        cur_t_hat_a,
        cur_t_hat_b,
        cur_r,
        cur_claim,
        stage1_y,
        stage1_sc,
        stage_proofs,
        stage0_ct_pre,
        stage0_ct32_pre,
        stage0_ul_pre,
        tr,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn open_remaining_stages_and_tail(
    params: &KestrelParams,
    start_stage: usize,
    mut cur_w: Vec<i64>,
    mut cur_t_hat_a: Vec<i64>,
    mut cur_t_hat_b: Vec<i64>,
    mut cur_r: Vec<Q64Ext>,
    mut cur_claim: Q64Ext,
    stage1_y: Option<Vec<i64>>,
    stage1_sc: Option<SumcheckProofDeg2Q64>,
    mut stage_proofs: Vec<KestrelStageProof>,
    mut ct_pre: Option<(CompactPreCommit, Kn32x32)>,
    mut ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)>,
    mut ul_pre: Option<(UltraPreCommit, Bin1Proj256)>,
    mut tr: Transcript,
) -> KestrelProof {
    for (offset, st) in params.stages.iter().skip(start_stage).enumerate() {
        let st_idx = start_stage + offset;
        let lay = &st.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        let zs = compute_stage_zs(&cur_w, lay.r_i, lay.m_i, r_poly);
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let w_hat = fold_and_decompose_w(&cur_w, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad, &st.a_tree.ntt);
        let z_hat = decompose_zs(&zs);

        let mut w_next = vec![0i64; lay.out_polys * R128_D];
        let w_off = lay.w_block.offset * R128_D;
        let t_off = lay.t_block.offset * R128_D;
        let z_off = lay.z_block.offset * R128_D;
        w_next[w_off..w_off + w_hat.len()].copy_from_slice(&w_hat);
        w_next[t_off..t_off + cur_t_hat_a.len()].copy_from_slice(&cur_t_hat_a);
        if let Some(tb) = lay.tb_block {
            let tb_off = tb.offset * R128_D;
            w_next[tb_off..tb_off + cur_t_hat_b.len()].copy_from_slice(&cur_t_hat_b);
        }
        w_next[z_off..z_off + z_hat.len()].copy_from_slice(&z_hat);

        let is_compact_last = st_idx + 1 == params.stages.len()
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, l_vec) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
            } else if let Some(ct32_p) = &params.compact32_tail {
                ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
            } else if let Some(ul_p) = &params.ultra_tail {
                ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");
            let l_vec = build_bridge_linear_vec_core(
                st,
                &cs,
                &cur_r,
                &alpha_b,
                None,
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
        } else {
            let (u_next, next_t_hat_a, next_t_hat_b) = if st_idx + 1 < params.stages.len() {
                commit_2tier_stage(&params.stages[st_idx + 1], &w_next)
            } else {
                (params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
            };
            u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                    &mut tr,
                    b"bin1_2l_pi",
                    &w_next,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    lay.beta_next,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &b2.nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec_bin1_2l(
                    st,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
            } else {
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                let y_next = kn_next.apply_i64(&w_next);
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec(
                    st,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
            }
        };
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w = w_next;
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_next,
            y_next,
            y_nonce,
            bridge_sc,
        });
    }

    // Compact36 Pure-KN(32, 32) Tail path
    if let Some(ct_p) = &params.compact_tail {
        let (pre, kn_0) = ct_pre.expect("compact_tail precommit missing");
        let _ = cur_claim;
        let ct_proof = prove_compact_tail(ct_p, pre, &kn_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: Some(ct_proof),
            compact32_tail: None,
            ultra_tail: None,
        };
    }

    // Compact32 Hybrid KN/Bin1 32-bit Tail path
    if let Some(ct32_p) = &params.compact32_tail {
        let (pre, bin1_0) = ct32_pre.expect("compact32_tail precommit missing");
        let _ = cur_claim;
        let ct32_proof = prove_compact32_tail(ct32_p, pre, &bin1_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: None,
            compact32_tail: Some(ct32_proof),
            ultra_tail: None,
        };
    }

    // Ultra-compact 32-bit Ring-CRT / Flat-Ajtai Tail path
    if let Some(ul_p) = &params.ultra_tail {
        let (pre, bin1_0) = ul_pre.expect("ultra_tail precommit missing");
        let _ = cur_claim;
        let ul_proof = prove_ultra_tail(ul_p, pre, &bin1_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: None,
            compact32_tail: None,
            ultra_tail: Some(ul_proof),
        };
    }

    // 1-tier Tree-Ajtai KN-reset Tail (`cur_w -> leaf`)
    let mut tail_w: Vec<i64> = cur_w;
    let mut cur_polys = params.tail.tree.n_polys;
    let mut tail_rounds = Vec::with_capacity(params.tail.arities.len());

    for (rd_idx, &k) in params.tail.arities.iter().enumerate() {
        let log_k = k.trailing_zeros() as usize;
        let sub_polys = cur_polys / k;
        let sub_tree = params.tail.tree.subtree(sub_polys);
        let chunk_scalars = sub_polys * R128_D;

        // 1. Commit to first `k - 1` chunks (verifier derives chunk `k - 1` from `u_cur`!)
        let chunk_nodes: Vec<Q64SisNode> = (0..(k - 1))
            .map(|j| sub_tree.commit_i64(&tail_w[j * chunk_scalars..(j + 1) * chunk_scalars]))
            .collect();
        for u in &chunk_nodes {
            u.absorb_into(b"tail_u", &mut tr);
        }

        // 2. Compute chunk evaluation polys `Z_0 .. Z_{k-1}` at `r_poly_rest`
        let log_sub = sub_polys.trailing_zeros() as usize;
        let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
        debug_assert_eq!(cur_r.len(), R128_LOG_D + log_sub + log_k);
        let chunk_zs = compute_stage_zs(&tail_w, sub_polys, k, r_poly_rest);
        absorb_z_polys(b"tail_z", &chunk_zs, &mut tr);

        // 3. Sample `k - 1` challenges `c_1 .. c_{k-1} in C_128` (`c_0 = 1`) and fold!
        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        let mut next_w = tail_w[..chunk_scalars].to_vec();
        par_for_chunks_mut(&mut next_w, R128_D, |rho, dst_slice| {
            let mut dst = [0i64; R128_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R128_D;
            for j in 1..k {
                let src = &tail_w[j * chunk_scalars + row_off..j * chunk_scalars + row_off + R128_D];
                cs[j - 1].mac_i64(&mut dst, src);
            }
            dst_slice.copy_from_slice(&dst);
        });

        // 4. If NOT final round, run Tail KN-reset + tiny linking sumcheck to refresh pure MLE `(cur_r, cur_claim)`!
        let is_last = rd_idx + 1 == params.tail.arities.len();
        let kn_reset = if !is_last {
            let kn_t = Kn32x32::sample(&mut tr, b"tail_kn_pi", chunk_scalars);
            let y_t = kn_t.apply_i64(&next_w);
            absorb_kn_y(b"tail_kn_y", &y_t, &mut tr);
            let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", KN_OUT);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            // Linear vector `eq(r_poly_rest) (x) alpha_z + gamma_t * Pi_t^T eta_t`
            let eq_rest = build_eq_table_q64_lsb(r_poly_rest);
            let mut b_vec = vec![Q64Ext::ZERO; chunk_scalars];
            par_for_chunks_mut(&mut b_vec, R128_D, |rho, row| {
                let e = eq_rest[rho];
                for coeff in 0..R128_D {
                    row[coeff] = e.mul(alpha_z[coeff]);
                }
            });
            kn_t.add_scaled_transpose_into(&mut b_vec, &eta_t, gamma_t);
            let (sc_t, r_new) = prove_deg2_q64_small(&next_w, b_vec, &mut tr, b"tail_sc");
            cur_r = r_new;
            cur_claim = sc_t.final_a;
            Some(KestrelTailKnReset { y: y_t, sc: sc_t })
        } else {
            // Keep `cur_r` truncated to `(r_coeff, r_poly_rest)` for leaf check!
            cur_r.truncate(R128_LOG_D + log_sub);
            None
        };

        tail_w = next_w;
        cur_polys = sub_polys;
        tail_rounds.push(KestrelTailRoundProof {
            chunk_nodes,
            chunk_zs,
            kn_reset,
        });
    }

    let _ = cur_claim;
    KestrelProof {
        stage1_y,
        stage1_sc,
        stages: stage_proofs,
        tail_rounds,
        leaf: tail_w,
        compact_tail: None,
        compact32_tail: None,
        ultra_tail: None,
    }
}

/// Verify a Multi-Stage KN-Reset $\Kestrel$ opening proof.
/// Verify a Split-Root `KestrelResetPcs` proof binding `u_left` to `w[0..m_len/2]` and `u_right` to `w[m_len/2..m_len]`.
pub fn verify_split_inner(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    if u_right.kappa() != params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: right root commitment rank mismatch"));
    }
    let comm = KestrelCommitment {
        root: u_left.clone(),
    };
    verify_inner_impl(params, &comm, Some(u_right), r_query, claim, proof, None)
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
    if params.tail_mode == TailMode::Q64 {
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
            let expected_next_kappa = if params.stages.len() > 1 {
                params.stages[1].layout.kappa
            } else {
                params.profile.kappa()
            };
            if st0_proof.u_next.kappa() != expected_next_kappa {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
            }
            st0_proof.u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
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
pub(super) fn verify_remaining_stages_and_tail(
    params: &KestrelParams,
    start_stage: usize,
    mut cur_u: Q64SisNode,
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
        .zip(proof.stages.iter())
        .skip(start_stage)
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
            let expected_next_kappa = if st_idx + 1 < params.stages.len() {
                params.stages[st_idx + 1].layout.kappa
            } else {
                params.profile.kappa()
            };
            if st_proof.u_next.kappa() != expected_next_kappa {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
            }
            st_proof.u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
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

    // Verify 1-tier Tree-Ajtai KN-reset Tail
    let mut cur_polys = params.tail.tree.n_polys;
    let mut cur_depth = params.tail.tree.depth;
    let mut last_folded_z: Option<[Q64Ext; R128_D]> = None;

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
        if trd.chunk_nodes.len() != k - 1 {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_nodes count mismatch"));
        }
        if trd.chunk_zs.len() != k {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_zs count mismatch"));
        }
        for u in &trd.chunk_nodes {
            if u.kappa() != params.profile.kappa() {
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

        // Derive last chunk node `u_{k-1}` from `cur_u` and fold!
        let last_u = derive_last_tail_node(&params.tail.tree, cur_depth, &cur_u, &trd.chunk_nodes, k);
        let mut all_nodes = trd.chunk_nodes.clone();
        all_nodes.push(last_u);

        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        cur_u = fold_tail_nodes(&all_nodes, &cs);
        let folded_z = fold_tail_zs(&trd.chunk_zs, &cs);

        let is_last = rd_idx + 1 == params.tail.arities.len();
        if !is_last {
            let kn = trd
                .kn_reset
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing tail KN reset"))?;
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
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            let mut z_dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                z_dot.add_mul(alpha_z[i], folded_z[i]);
            }
            let rhs = z_dot
                .finalize()
                .add(gamma_t.mul(dot_eta_y(&eta_t, &kn.y)));
            let mu_sub = chunk_scalars.trailing_zeros() as usize;
            let (r_new, final_a, final_b) =
                verify_deg2_q64(rhs, mu_sub, &kn.sc, &mut tr, b"tail_sc")
                    .map_err(VerifyError::SumcheckFailed)?;

            // Expected `final_b = eq(r_poly_rest, r_new_poly) * <eq(r_new_coeff), alpha_z> + gamma_t * (Pi_t^T eta_t)~(r_new)`
            let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
            let eq_new_coeff = build_eq_table_q64_lsb(&r_new[..R128_LOG_D]);
            let mut az_new = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                az_new.add_mul(eq_new_coeff[i], alpha_z[i]);
            }
            let expected_b = eval_eq_q64_lsb(r_poly_rest, &r_new[R128_LOG_D..])
                .mul(az_new.finalize())
                .add(gamma_t.mul(kn_t.eval_transpose_at_q64(&eta_t, &r_new)));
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
        cur_depth -= log_k;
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
    let leaf_tree = params.tail.tree.subtree(params.tail.leaf_polys);
    let leaf_comm = leaf_tree.commit_i64(&proof.leaf);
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

// =============================================================================
// 8. Comprehensive Unit & Forgery Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gadget::*;
    use crate::params::*;
    use crate::tree_ajtai::*;
    use std::sync::Arc;
    use talon_math::field::q64::{eval_mle_i64_q64_lsb, q_add, q_canon, DualNegacyclicNtt128};
    use talon_math::kn::flat::Kn2Level;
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
        // across BOTH TailMode::Q64 and TailMode::Ultra!
        for &tail_mode in &[TailMode::Q64, TailMode::Ultra] {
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
