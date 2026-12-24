//! Kestrel PCS multi-stage opening prover (`open_inner`, `open_with_seed_inner`, `open_split_inner`, `open_one_hot_with_seed_inner`).

use super::commit::KestrelHalfState;
use talon_math::config::par_for_chunks_mut;
use talon_math::field::q64::{
    Challenge128, Q64Ext, R128_D, R128_LOG_D, SumcheckProofDeg2Q64, build_eq_table_q64_lsb,
    challenge_q64_ext, challenge_q64_ext_vec, prove_deg2_q64_small,
};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level, Bin1Proj256};
use talon_math::projections::kane_nelson::{KN_OUT, Kn32x32, KnProjection, absorb_kn_y};
use talon_math::transcript::Transcript;

use crate::bridge::{
    SparseOneHotWitness, absorb_z_polys, build_bridge_linear_vec, build_bridge_linear_vec_bin1_2l,
    build_bridge_linear_vec_core, commit_2tier_stage, compute_stage_zs, compute_stage_zs_one_hot,
    compute_stage_zs_view, decompose_zs, fold_and_decompose_w, fold_and_decompose_w_one_hot,
    fold_and_decompose_w_view, hash_q64_nodes, hash_z_polys_q64, prove_stage_y_w,
};
use crate::flat_ajtai::FlatWitness;
use crate::gadget::{KR_ELL_G, decompose_i32_poly_b16};
use crate::params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof,
    KestrelTailKnReset, KestrelTailRoundProof,
};
use crate::tail::compact32::{Compact32PreCommit, precommit_compact32_tail, prove_compact32_tail};
use crate::tail::compact36::{CompactPreCommit, precommit_compact_tail, prove_compact_tail};
use crate::tail::ultra::{UltraPreCommit, precommit_ultra_tail, prove_ultra_tail};
use crate::tree_ajtai::Q64SisNode;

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
        return open_inner_impl(
            params,
            state,
            None,
            Stage0Source::Dense(&w),
            r_query,
            claim,
            extra_seed,
        );
    }
    witness.validate(params.m_len);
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
    open_split_with_seed_inner(params, left, right, w, r_query, claim, None)
}

pub fn open_split_with_seed_inner(
    params: &KestrelParams,
    left: &KestrelHalfState,
    right: &KestrelHalfState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    assert!(
        !params.stages.is_empty(),
        "open_split requires at least one 2-tier outer stage"
    );
    let lay0 = &params.stages[0].layout;
    let half_m = lay0.m_i / 2;
    assert!(
        lay0.active_m >= half_m,
        "open_split requires Stage-0 active_m ({}) >= m_i / 2 ({half_m})",
        lay0.active_m
    );
    let right_active_m = lay0.active_m - half_m;
    let right_ta_len = right_active_m * lay0.kappa_a * KR_ELL_G * R128_D;
    let right_tb_len = right_active_m * lay0.kappa_b_pad * KR_ELL_G * R128_D;
    assert!(
        right.stage0_t_hat_a[right_ta_len..].iter().all(|&x| x == 0)
            && right.stage0_t_hat_b[right_tb_len..].iter().all(|&x| x == 0),
        "open_split: right half has non-zero entries beyond Stage-0 active_m ({})",
        lay0.active_m
    );
    let mut t_a = Vec::with_capacity(left.stage0_t_hat_a.len() + right_ta_len);
    t_a.extend_from_slice(&left.stage0_t_hat_a);
    t_a.extend_from_slice(&right.stage0_t_hat_a[..right_ta_len]);
    let mut t_b = Vec::with_capacity(left.stage0_t_hat_b.len() + right_tb_len);
    t_b.extend_from_slice(&left.stage0_t_hat_b);
    t_b.extend_from_slice(&right.stage0_t_hat_b[..right_tb_len]);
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
        extra_seed,
    )
}

/// Open `w~(r_query) = claim` (LSB-first `r_query in F_{q^2}^{mu}`) using Multi-Stage KN-Reset Kestrel.
pub fn open_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::Dense(w),
        r_query,
        claim,
        None,
    )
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

/// Open a signed 32-bit witness `w_i32` (`w_i32.len() == params.m_len / 2`) under balanced
/// 2x16-bit limb-major decomposition without materializing a `Vec<i64>` buffer.
pub fn open_i32_b16_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i32: &[i32],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_i32_b16_with_seed_inner(params, state, w_i32, r_query, claim, None)
}

/// Open a signed 32-bit witness `w_i32` under balanced 2x16-bit decomposition with an optional
/// 32-byte external Fiat-Shamir seed.
pub fn open_i32_b16_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i32: &[i32],
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    assert_eq!(w_i32.len() * 2, params.m_len);
    if params.stages.is_empty() || params.stage1_kn_beta.is_some() {
        let w = decompose_i32_poly_b16(w_i32);
        return open_inner_impl(
            params,
            state,
            None,
            Stage0Source::Dense(&w),
            r_query,
            claim,
            extra_seed,
        );
    }
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::DenseI32B16(w_i32),
        r_query,
        claim,
        extra_seed,
    )
}

/// Open a signed 8-bit witness `w_i8` (`w_i8.len() == params.m_len`) without widening into `Vec<i64>`.
pub fn open_i8_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i8: &[i8],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_i8_with_seed_inner(params, state, w_i8, r_query, claim, None)
}

/// Open a signed 8-bit witness `w_i8` with an optional 32-byte external Fiat-Shamir seed.
pub fn open_i8_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i8: &[i8],
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    assert_eq!(w_i8.len(), params.m_len);
    if params.stages.is_empty() || params.stage1_kn_beta.is_some() {
        let w: Vec<i64> = w_i8.iter().map(|&x| x as i64).collect();
        return open_inner_impl(
            params,
            state,
            None,
            Stage0Source::Dense(&w),
            r_query,
            claim,
            extra_seed,
        );
    }
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::DenseI8(w_i8),
        r_query,
        claim,
        extra_seed,
    )
}

enum Stage0Source<'a> {
    Dense(&'a [i64]),
    DenseI8(&'a [i8]),
    DenseI32B16(&'a [i32]),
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
    match source {
        Stage0Source::Dense(w) => assert_eq!(w.len(), params.m_len),
        Stage0Source::DenseI8(w) => assert_eq!(w.len(), params.m_len),
        Stage0Source::DenseI32B16(w) => assert_eq!(w.len() * 2, params.m_len),
        Stage0Source::OneHot(_) => {}
    }
    assert_eq!(r_query.len(), params.mu);

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    tr.absorb_bytes(b"params_digest", &params.params_digest());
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
            Stage0Source::DenseI8(_) | Stage0Source::DenseI32B16(_) | Stage0Source::OneHot(_) => {
                unreachable!("stage1_kn_beta falls back to dense")
            }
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
    let mut stage0_tail_nodes: Option<Vec<Q64SisNode>> = None;

    if let Some(st0) = params.stages.first() {
        let lay = &st0.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        // CRIT-1: commit & absorb `u_z = B_z * z_hat` STRICTLY BEFORE sampling `fold_c`!
        let act_sc = lay.active_m * lay.r_i * R128_D;
        let zs = match &source {
            Stage0Source::Dense(w) => {
                if lay.active_m < lay.m_i {
                    assert!(
                        w[act_sc..].iter().all(|&x| x == 0),
                        "open: dense witness has non-zero entry beyond Stage-0 active_m ({})",
                        lay.active_m
                    );
                }
                compute_stage_zs(&w[..act_sc], lay.r_i, lay.active_m, r_poly)
            }
            Stage0Source::DenseI8(w) => {
                if lay.active_m < lay.m_i {
                    assert!(
                        w[act_sc..].iter().all(|&x| x == 0),
                        "open: i8 witness has non-zero entry beyond Stage-0 active_m ({})",
                        lay.active_m
                    );
                }
                compute_stage_zs_view(FlatWitness::I8(&w[..act_sc]), lay.r_i, lay.active_m, r_poly)
            }
            Stage0Source::DenseI32B16(w) => {
                assert_eq!(lay.active_m, lay.m_i, "I32B16 requires active_m == m_i");
                compute_stage_zs_view(FlatWitness::I32B16(w), lay.r_i, lay.m_i, r_poly)
            }
            Stage0Source::OneHot(oh) => {
                compute_stage_zs_one_hot(oh, lay.r_i, lay.m_i, lay.active_m, r_poly)
            }
        };
        let z_hat = decompose_zs(&zs);
        let u_z = st0.b_z_tree.commit_i64(&z_hat);
        u_z.absorb_into(b"u_z", &mut tr);

        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.active_m);

        let w_hat = match &source {
            Stage0Source::Dense(w) => fold_and_decompose_w(
                &w[..act_sc],
                lay.r_i,
                lay.active_m,
                &cs,
                lay.ell_w,
                lay.ell_w_pad,
                &st0.a_tree.ntt,
            ),
            Stage0Source::DenseI8(w) => fold_and_decompose_w_view(
                FlatWitness::I8(&w[..act_sc]),
                lay.r_i,
                lay.active_m,
                &cs,
                lay.ell_w,
                lay.ell_w_pad,
                &st0.a_tree.ntt,
            ),
            Stage0Source::DenseI32B16(w) => fold_and_decompose_w_view(
                FlatWitness::I32B16(w),
                lay.r_i,
                lay.m_i,
                &cs,
                lay.ell_w,
                lay.ell_w_pad,
                &st0.a_tree.ntt,
            ),
            Stage0Source::OneHot(oh) => {
                fold_and_decompose_w_one_hot(oh, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad)
            }
        };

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

        // Commit `W_{i+1}` and sample `y_{i+1}` (if non-compact-last)
        enum NextProj {
            None,
            Kn(KnProjection, Vec<Q64Ext>),
            Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
        }
        let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b, y_next, y_nonce, next_proj) =
            if is_compact_last {
                if let Some(ct_p) = &params.compact_tail {
                    stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
                } else if let Some(ct32_p) = &params.compact32_tail {
                    stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
                } else if let Some(ul_p) = &params.ultra_tail {
                    stage0_ul_pre = Some(precommit_ultra_tail(
                        ul_p,
                        &w_next[..ul_p.n_scalars],
                        &mut tr,
                    ));
                }
                (
                    Q64SisNode::zero(0),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    0u16,
                    NextProj::None,
                )
            } else {
                let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b) = if params.stages.len() > 1 {
                    let (u, ta, tb) = commit_2tier_stage(&params.stages[1], &w_next);
                    u.absorb_into(b"u_next", &mut tr);
                    (u, None, ta, tb)
                } else if !params.tail.arities.is_empty() {
                    let k0 = params.tail.arities[0];
                    let mat0 = &params.tail.flat_round_mats[0];
                    let chunk_sc = mat0.n_polys * R128_D;
                    let nodes: Vec<Q64SisNode> = (0..k0)
                        .map(|j| mat0.commit_i64(&w_next[j * chunk_sc..(j + 1) * chunk_sc]))
                        .collect();
                    let h = hash_q64_nodes(b"flat_tail_u", &nodes);
                    tr.absorb_bytes(b"u_next_hash", &h);
                    stage0_tail_nodes = Some(nodes);
                    (Q64SisNode::zero(0), Some(h), Vec::new(), Vec::new())
                } else {
                    let u = params.tail.tree.commit_i64(&w_next);
                    u.absorb_into(b"u_next", &mut tr);
                    (u, None, Vec::new(), Vec::new())
                };

                if params.stage_uses_bin1_2l(0) {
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
                    let nonce = b2.nonce;
                    (
                        u_next,
                        u_next_hash,
                        next_t_hat_a,
                        next_t_hat_b,
                        y_next,
                        nonce,
                        NextProj::Bin1_2L(b2, eta_next),
                    )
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
                    (
                        u_next,
                        u_next_hash,
                        next_t_hat_a,
                        next_t_hat_b,
                        y_next,
                        0u16,
                        NextProj::Kn(kn_next, eta_next),
                    )
                }
            };

        // CRIT-5: direct linear `Bin1` projection on `G_w(w_hat)` AFTER committing `W_{i+1}`
        let (bin1_w_state, y_w, y_w_nonce) = prove_stage_y_w(lay, &w_hat, &mut tr, false);
        let bin1_w_pair = bin1_w_state.as_ref().map(|s| s.as_proj());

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

        let l_vec = match &next_proj {
            NextProj::None => build_bridge_linear_vec_core(
                st0,
                &cs,
                &cur_r,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                gamma,
            ),
            NextProj::Kn(kn_next, eta_next) => build_bridge_linear_vec(
                st0,
                &cs,
                &cur_r,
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
            NextProj::Bin1_2L(b2, eta_next) => build_bridge_linear_vec_bin1_2l(
                st0,
                &cs,
                &cur_r,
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
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w_owned = Some(w_next);
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_z,
            aux_u_z: Vec::new(),
            u_next,
            u_next_hash,
            y_next,
            y_nonce,
            y_w,
            y_w_nonce,
            aux_y_w: Vec::new(),
            bridge_sc,
        });
    }

    let tail_w_init = match cur_w_owned {
        Some(v) => v,
        None => match source {
            Stage0Source::Dense(w) => w.to_vec(),
            Stage0Source::DenseI8(w) => w.iter().map(|&x| x as i64).collect(),
            Stage0Source::DenseI32B16(w) => decompose_i32_poly_b16(w),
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
        stage0_tail_nodes,
        tr,
    )
}

pub(crate) fn open_remaining_stages_and_tail(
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
    mut pending_tail_nodes: Option<Vec<Q64SisNode>>,
    mut tr: Transcript,
) -> KestrelProof {
    for (offset, st) in params.stages.iter().skip(start_stage).enumerate() {
        let st_idx = start_stage + offset;
        let lay = &st.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        // CRIT-1: commit & absorb `u_z = B_z * z_hat` STRICTLY BEFORE sampling `fold_c`!
        let zs = compute_stage_zs(&cur_w, lay.r_i, lay.m_i, r_poly);
        let z_hat = decompose_zs(&zs);
        let u_z = st.b_z_tree.commit_i64(&z_hat);
        u_z.absorb_into(b"u_z", &mut tr);

        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let w_hat = fold_and_decompose_w(
            &cur_w,
            lay.r_i,
            lay.m_i,
            &cs,
            lay.ell_w,
            lay.ell_w_pad,
            &st.a_tree.ntt,
        );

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

        enum NextProj {
            None,
            Kn(KnProjection, Vec<Q64Ext>),
            Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
        }
        let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b, y_next, y_nonce, next_proj) =
            if is_compact_last {
                if let Some(ct_p) = &params.compact_tail {
                    ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
                } else if let Some(ct32_p) = &params.compact32_tail {
                    ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
                } else if let Some(ul_p) = &params.ultra_tail {
                    ul_pre = Some(precommit_ultra_tail(
                        ul_p,
                        &w_next[..ul_p.n_scalars],
                        &mut tr,
                    ));
                }
                (
                    Q64SisNode::zero(0),
                    None,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    0u16,
                    NextProj::None,
                )
            } else {
                let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b) =
                    if st_idx + 1 < params.stages.len() {
                        let (u, ta, tb) = commit_2tier_stage(&params.stages[st_idx + 1], &w_next);
                        u.absorb_into(b"u_next", &mut tr);
                        (u, None, ta, tb)
                    } else if !params.tail.arities.is_empty() {
                        let k0 = params.tail.arities[0];
                        let mat0 = &params.tail.flat_round_mats[0];
                        let chunk_sc = mat0.n_polys * R128_D;
                        let nodes: Vec<Q64SisNode> = (0..k0)
                            .map(|j| mat0.commit_i64(&w_next[j * chunk_sc..(j + 1) * chunk_sc]))
                            .collect();
                        let h = hash_q64_nodes(b"flat_tail_u", &nodes);
                        tr.absorb_bytes(b"u_next_hash", &h);
                        pending_tail_nodes = Some(nodes);
                        (Q64SisNode::zero(0), Some(h), Vec::new(), Vec::new())
                    } else {
                        let u = params.tail.tree.commit_i64(&w_next);
                        u.absorb_into(b"u_next", &mut tr);
                        (u, None, Vec::new(), Vec::new())
                    };

                if params.stage_uses_bin1_2l(st_idx) {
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
                    let nonce = b2.nonce;
                    (
                        u_next,
                        u_next_hash,
                        next_t_hat_a,
                        next_t_hat_b,
                        y_next,
                        nonce,
                        NextProj::Bin1_2L(b2, eta_next),
                    )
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
                    (
                        u_next,
                        u_next_hash,
                        next_t_hat_a,
                        next_t_hat_b,
                        y_next,
                        0u16,
                        NextProj::Kn(kn_next, eta_next),
                    )
                }
            };

        // CRIT-5: direct linear `Bin1` projection on `G_w(w_hat)` when `ell_w > 1`
        let (bin1_w_state, y_w, y_w_nonce) = prove_stage_y_w(lay, &w_hat, &mut tr, false);
        let bin1_w_pair = bin1_w_state.as_ref().map(|s| s.as_proj());

        let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
        let alpha_bz = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay.kappa_z * R128_D);
        let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa_a_mat * R128_D);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

        let l_vec = match &next_proj {
            NextProj::None => build_bridge_linear_vec_core(
                st,
                &cs,
                &cur_r,
                &alpha_b,
                None,
                &alpha_bz,
                &alpha_a,
                &alpha_z,
                bin1_w_pair,
                gamma,
            ),
            NextProj::Kn(kn_next, eta_next) => build_bridge_linear_vec(
                st,
                &cs,
                &cur_r,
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
            NextProj::Bin1_2L(b2, eta_next) => build_bridge_linear_vec_bin1_2l(
                st,
                &cs,
                &cur_r,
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
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w = w_next;
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_z,
            aux_u_z: Vec::new(),
            u_next,
            u_next_hash,
            y_next,
            y_nonce,
            y_w,
            y_w_nonce,
            aux_y_w: Vec::new(),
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
            flat_init_hash: None,
            flat_init_sc: None,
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
            flat_init_hash: None,
            flat_init_sc: None,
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
        let ul_proof = prove_ultra_tail(
            ul_p,
            pre,
            &bin1_0,
            &cur_w[..ul_p.n_scalars],
            &cur_r,
            &mut tr,
        );
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            flat_init_hash: None,
            flat_init_sc: None,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: None,
            compact32_tail: None,
            ultra_tail: Some(ul_proof),
        };
    }

    // 1-tier flat Ajtai KN-reset Tail (`cur_w -> leaf`)
    let mut tail_w: Vec<i64> = cur_w;
    let mut cur_polys = params.tail.tree.n_polys;
    let kappa = params.profile.kappa();

    // When `stages.is_empty()` with non-empty tail rounds (`M <= 2^{17}`),
    // bind `comm.root = tail.tree * w` to Round 0's `k_0` flat chunks via one linking sumcheck.
    let (flat_init_hash, flat_init_sc) =
        if stage_proofs.is_empty() && !params.tail.arities.is_empty() {
            let k0 = params.tail.arities[0];
            let mat0 = &params.tail.flat_round_mats[0];
            let chunk_sc = mat0.n_polys * R128_D;
            let nodes: Vec<Q64SisNode> = (0..k0)
                .map(|j| mat0.commit_i64(&tail_w[j * chunk_sc..(j + 1) * chunk_sc]))
                .collect();
            let h0 = hash_q64_nodes(b"flat_tail_u", &nodes);
            tr.absorb_bytes(b"flat_init_hash", &h0);
            let alpha_u = challenge_q64_ext_vec(&mut tr, b"flat_init_alpha", kappa * R128_D);
            let gamma_0 = challenge_q64_ext(&mut tr, b"flat_init_gamma");
            let mut b_vec = params.tail.tree.expand_transpose_q64(&alpha_u);
            let eq_cur = build_eq_table_q64_lsb(&cur_r);
            for i in 0..b_vec.len() {
                b_vec[i] = b_vec[i].add(gamma_0.mul(eq_cur[i]));
            }
            let (sc0, r_new) = prove_deg2_q64_small(&tail_w, b_vec, &mut tr, b"flat_init_sc");
            cur_r = r_new;
            cur_claim = sc0.final_a;
            pending_tail_nodes = Some(nodes);
            (Some(h0), Some(sc0))
        } else {
            (None, None)
        };

    let mut tail_rounds = Vec::with_capacity(params.tail.arities.len());

    for (rd_idx, &k) in params.tail.arities.iter().enumerate() {
        let is_last = rd_idx + 1 == params.tail.arities.len();
        let log_k = k.trailing_zeros() as usize;
        let sub_polys = cur_polys / k;
        let chunk_scalars = sub_polys * R128_D;

        // 1. All `k` flat chunk commitments
        let all_chunk_nodes: Vec<Q64SisNode> = pending_tail_nodes.take().unwrap_or_else(|| {
            let mat = &params.tail.flat_round_mats[rd_idx];
            (0..k)
                .map(|j| mat.commit_i64(&tail_w[j * chunk_scalars..(j + 1) * chunk_scalars]))
                .collect()
        });

        // 2. Compute chunk evaluation polys `Z_0 .. Z_{k-1}` at `r_poly_rest`
        let log_sub = sub_polys.trailing_zeros() as usize;
        let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
        debug_assert_eq!(cur_r.len(), R128_LOG_D + log_sub + log_k);
        let all_chunk_zs = compute_stage_zs(&tail_w, sub_polys, k, r_poly_rest);

        // On the final round, omit u_0 and Z_0; verifier reconstructs both from `leaf` and checks SHAKE256 digests!
        let (chunk_nodes, z_hash, chunk_zs) = if is_last {
            let zh = hash_z_polys_q64(b"flat_tail_z", &all_chunk_zs);
            tr.absorb_bytes(b"tail_z_hash", &zh);
            (
                all_chunk_nodes[1..].to_vec(),
                Some(zh),
                all_chunk_zs[1..].to_vec(),
            )
        } else {
            for u in &all_chunk_nodes {
                u.absorb_into(b"tail_u", &mut tr);
            }
            absorb_z_polys(b"tail_z", &all_chunk_zs, &mut tr);
            (all_chunk_nodes, None, all_chunk_zs)
        };

        // 3. Sample `k - 1` challenges `c_1 .. c_{k-1} in C_128` (`c_0 = 1`) and fold!
        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        let mut next_w = tail_w[..chunk_scalars].to_vec();
        par_for_chunks_mut(&mut next_w, R128_D, |rho, dst_slice| {
            let mut dst = [0i64; R128_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R128_D;
            for j in 1..k {
                let src =
                    &tail_w[j * chunk_scalars + row_off..j * chunk_scalars + row_off + R128_D];
                cs[j - 1].mac_i64(&mut dst, src);
            }
            dst_slice.copy_from_slice(&dst);
        });

        // 4. If NOT final round, run Tail Bin1-reset + tiny linking sumcheck to refresh pure MLE `(cur_r, cur_claim)`!
        let kn_reset = if !is_last {
            let rd_kappa = params.tail.round_kappas[rd_idx];
            let k_next = params.tail.arities[rd_idx + 1];
            let mat_next = &params.tail.flat_round_mats[rd_idx + 1];
            let next_chunk_sc = mat_next.n_polys * R128_D;
            let nodes: Vec<Q64SisNode> = (0..k_next)
                .map(|j| mat_next.commit_i64(&next_w[j * next_chunk_sc..(j + 1) * next_chunk_sc]))
                .collect();
            let h = hash_q64_nodes(b"flat_tail_u", &nodes);
            tr.absorb_bytes(b"tail_next_hash", &h);
            pending_tail_nodes = Some(nodes);
            let next_hash = Some(h);

            let (b_t, y_t) = Bin1Proj256::sample_and_apply_resampled(
                &mut tr,
                b"tail_bin1_pi",
                &next_w,
                chunk_scalars,
                params.tail.round_betas[rd_idx],
            );
            let y_nonce = b_t.nonce;
            tr.absorb_bytes(b"tail_bin1_nonce", &y_nonce.to_le_bytes());
            absorb_kn_y(b"tail_kn_y", &y_t, &mut tr);
            let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", BIN1_OUT);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
            let alpha_u = challenge_q64_ext_vec(&mut tr, b"tail_alpha_u", rd_kappa * R128_D);
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            // Linear vector `eq(r_poly_rest) (x) alpha_z + gamma_t * Pi_t^T eta_t + gamma_t^2 * A_rd^T alpha_u`
            let eq_rest = build_eq_table_q64_lsb(r_poly_rest);
            let mut b_vec = vec![Q64Ext::ZERO; chunk_scalars];
            par_for_chunks_mut(&mut b_vec, R128_D, |rho, row| {
                let e = eq_rest[rho];
                for coeff in 0..R128_D {
                    row[coeff] = e.mul(alpha_z[coeff]);
                }
            });
            b_t.add_scaled_transpose_into_q64(&mut b_vec, &eta_t, gamma_t);
            let g2 = gamma_t.mul(gamma_t);
            let at_au = params.tail.flat_round_mats[rd_idx].expand_transpose_q64(&alpha_u);
            for i in 0..chunk_scalars {
                b_vec[i] = b_vec[i].add(g2.mul(at_au[i]));
            }
            let (sc_t, r_new) = prove_deg2_q64_small(&next_w, b_vec, &mut tr, b"tail_sc");
            cur_r = r_new;
            cur_claim = sc_t.final_a;
            Some(KestrelTailKnReset {
                next_hash,
                y_nonce,
                y: y_t,
                sc: sc_t,
            })
        } else {
            cur_r.truncate(R128_LOG_D + log_sub);
            None
        };

        tail_w = next_w;
        cur_polys = sub_polys;
        tail_rounds.push(KestrelTailRoundProof {
            chunk_nodes,
            z_hash,
            chunk_zs,
            kn_reset,
        });
    }

    let _ = cur_claim;
    KestrelProof {
        stage1_y,
        stage1_sc,
        stages: stage_proofs,
        flat_init_hash,
        flat_init_sc,
        tail_rounds,
        leaf: tail_w,
        compact_tail: None,
        compact32_tail: None,
        ultra_tail: None,
    }
}
