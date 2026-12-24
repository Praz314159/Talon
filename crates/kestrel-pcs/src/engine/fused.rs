//! Fused Stage-0 opening and verification packing auxiliary dense commitments into
//! the unused power-of-2 padding of a primary `SparseOneHotWitness` (used by Lattice Jolt).

use std::borrow::Cow;

use talon_math::config::par_join;
use talon_math::field::q64::{
    Challenge128, Q64Ext, R128_D, R128_LOG_D, build_eq_table_q64_lsb, challenge_q64_ext,
    challenge_q64_ext_vec, eval_eq_q64_lsb, prove_deg2_q64_small, verify_deg2_q64,
};
use talon_math::projections::bin1::{
    BIN1_2L_NORM_SQ_NUM, BIN1_NORM_SQ_NUM, BIN1_OUT, Bin1Proj2Level, Bin1Proj256,
};
use talon_math::projections::kane_nelson::{KN_OUT, Kn32x32, KnProjection, absorb_kn_y, dot_eta_y};
use talon_math::transcript::Transcript;

use crate::bridge::{
    SparseOneHotWitness, build_bridge_linear_vec_core, commit_2tier_stage, compute_stage_zs,
    compute_stage_zs_one_hot, decompose_zs, eval_bridge_linear_at_core, fold_and_decompose_w,
    fold_and_decompose_w_one_hot, hash_q64_nodes,
};
use crate::engine::{open_remaining_stages_and_tail, verify_remaining_stages_and_tail};
use crate::error::VerifyError;
use crate::gadget::{
    check_bin1_norm, check_l2_and_linf_bound, eval_eq_bits_q64, is_canon_q64_ext,
    reconstruct_w_folded_b8,
};
use crate::params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof, TailMode,
};
use crate::tail::compact32::{
    Compact32PreCommit, precommit_compact32_tail, verify_precommit_compact32_tail,
};
use crate::tail::compact36::{
    CompactPreCommit, precommit_compact_tail, verify_precommit_compact_tail,
};
use crate::tail::ultra::{UltraPreCommit, precommit_ultra_tail, verify_precommit_ultra_tail};
use crate::tree_ajtai::Q64SisNode;

/// Planned aligned slot for one auxiliary commitment inside Stage 0's `W_1^{joint}` zero-padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedAuxSlot {
    pub offset_polys: usize,
    pub size_polys: usize,
    pub log_size: usize,
    pub is_two_tier: bool,
}

/// Auxiliary dense commitment opened jointly inside a fused Stage-0 Kestrel proof.
pub struct FusedAuxOpenItem<'a> {
    pub params: &'a KestrelParams,
    pub state: &'a KestrelCommitState,
    pub witness: &'a [i64],
    pub r_query: &'a [Q64Ext],
    pub claim: Q64Ext,
}

/// Auxiliary commitment verified jointly inside a fused Stage-0 Kestrel proof.
pub struct FusedAuxVerifyItem<'a> {
    pub params: &'a KestrelParams,
    pub commitment: &'a KestrelCommitment,
    pub r_query: &'a [Q64Ext],
    pub claim: Q64Ext,
}

/// Complete Stage-0 fused layout packing auxiliary commitments alongside `main_params.stages[0]`.
///
/// When `joint_out_polys == main_params.stages[0].layout.out_polys`, auxiliaries fit inside
/// Stage 0's existing power-of-2 padding with zero widening (`overflow_next = None`).
/// When `joint_out_polys > main_params.stages[0].layout.out_polys`, Stage 0 widens `W_1^{joint}`
/// to `joint_out_polys` polynomials and continues with `overflow_next` (a standard
/// [`KestrelParams`] for `joint_out_polys * 128` scalars with `stage1_ell_w = 2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FusedStage0Plan {
    pub joint_out_polys: usize,
    pub slots: Vec<FusedAuxSlot>,
    /// Pre-challenge `u_z` ranks (`kappa_z`) for each two-tier auxiliary item, in `aux_items` order.
    pub aux_u_z_kappas: Vec<usize>,
    /// Number of two-tier auxiliary items with `ell_w > 1` carrying a direct `Bin1Proj256` `y_w`.
    pub aux_y_w_count: usize,
}

/// Deterministically plan aligned non-overlapping slots for auxiliary commitments alongside
/// `main_params.stages[0]`, widening `joint_out_polys` by powers of two if Stage 0's free
/// zero-padding is insufficient.
pub fn plan_fused_stage0(
    main_params: &KestrelParams,
    aux_params: &[&KestrelParams],
) -> Option<FusedStage0Plan> {
    if aux_params.is_empty()
        || main_params.stages.is_empty()
        || main_params.stage1_kn_beta.is_some()
    {
        return None;
    }
    let st0 = &main_params.stages[0].layout;
    let floor = st0.active_polys;

    let mut specs = Vec::with_capacity(aux_params.len());
    let mut aux_u_z_kappas = Vec::new();
    let mut aux_y_w_count = 0usize;
    for (idx, &ap) in aux_params.iter().enumerate() {
        if ap.profile != main_params.profile || ap.stage1_kn_beta.is_some() {
            return None;
        }
        let (size_polys, is_two_tier) = if let Some(st_a) = ap.stages.first() {
            aux_u_z_kappas.push(st_a.layout.kappa_z);
            if st_a.layout.ell_w > 1 {
                aux_y_w_count += 1;
            }
            (st_a.layout.out_polys, true)
        } else {
            (ap.tail.tree.n_polys, false)
        };
        if !size_polys.is_power_of_two() || size_polys == 0 {
            return None;
        }
        specs.push((idx, size_polys, is_two_tier));
    }

    // Place largest aligned power-of-2 blocks first from the top downward to eliminate gaps.
    specs.sort_by_key(|&(idx, sz, _)| (std::cmp::Reverse(sz), idx));

    let mut joint_out_polys = st0.out_polys;
    loop {
        let mut free_end = joint_out_polys;
        let mut slots = vec![
            FusedAuxSlot {
                offset_polys: 0,
                size_polys: 0,
                log_size: 0,
                is_two_tier: false,
            };
            aux_params.len()
        ];
        let mut fits = true;
        for &(idx, size_polys, is_two_tier) in &specs {
            let units = free_end / size_polys;
            if units == 0 {
                fits = false;
                break;
            }
            let off = (units - 1) * size_polys;
            if off < floor {
                fits = false;
                break;
            }
            free_end = off;
            slots[idx] = FusedAuxSlot {
                offset_polys: off,
                size_polys,
                log_size: size_polys.trailing_zeros() as usize,
                is_two_tier,
            };
        }
        if fits {
            if joint_out_polys > st0.out_polys
                && main_params.tail_mode != TailMode::Fanned
                && joint_out_polys < 2048
            {
                joint_out_polys = 2048;
                continue;
            }
            return Some(FusedStage0Plan {
                joint_out_polys,
                slots,
                aux_u_z_kappas,
                aux_y_w_count,
            });
        }
        joint_out_polys = joint_out_polys.checked_mul(2)?;
    }
}

/// Build the effective [`KestrelParams`] describing Stage-1..Tail continuation for a [`FusedStage0Plan`].
///
/// Borrows `main_params` with zero overhead when `plan.joint_out_polys == main_params.stages[0].layout.out_polys`.
pub fn fused_effective_params<'a>(
    main_params: &'a KestrelParams,
    plan: &FusedStage0Plan,
    overflow_next: Option<&KestrelParams>,
) -> Option<Cow<'a, KestrelParams>> {
    let orig_out = main_params.stages.first()?.layout.out_polys;
    if plan.joint_out_polys == orig_out {
        return Some(Cow::Borrowed(main_params));
    }
    let next = overflow_next?;
    if next.m_len != plan.joint_out_polys * R128_D
        || next.profile != main_params.profile
        || next.tail_mode != main_params.tail_mode
        || next.stage1_kn_beta.is_some()
    {
        return None;
    }
    if main_params.tail_mode != TailMode::Fanned && next.stages.is_empty() {
        return None;
    }
    let mut st0 = main_params.stages[0].clone();
    st0.layout.out_polys = plan.joint_out_polys;
    let mut stages = Vec::with_capacity(1 + next.stages.len());
    stages.push(st0);
    stages.extend(next.stages.iter().cloned());
    Some(Cow::Owned(KestrelParams {
        profile: main_params.profile,
        tail_mode: main_params.tail_mode,
        kn2_threshold: main_params.kn2_threshold,
        m_len: main_params.m_len,
        mu: main_params.mu,
        ntt: main_params.ntt.clone(),
        stages,
        tail: next.tail.clone(),
        compact_tail: next.compact_tail.clone(),
        compact32_tail: next.compact32_tail.clone(),
        ultra_tail: next.ultra_tail.clone(),
        stage1_kn_beta: None,
    }))
}

/// Deterministically plan aligned non-overlapping slots for auxiliary commitments inside the
/// unused power-of-2 tail `[active_polys .. out_polys)` of `main_params.stages[0]`.
///
/// Returns `None` if auxiliaries do not fit without widening Stage 0; use [`plan_fused_stage0`]
/// to also allow widening Stage 0 via `overflow_next`.
pub fn plan_fused_aux_slots(
    main_params: &KestrelParams,
    aux_params: &[&KestrelParams],
) -> Option<Vec<FusedAuxSlot>> {
    let plan = plan_fused_stage0(main_params, aux_params)?;
    if plan.joint_out_polys == main_params.stages[0].layout.out_polys {
        Some(plan.slots)
    } else {
        None
    }
}

/// Open a primary `SparseOneHotWitness` together with one or more auxiliary dense commitments
/// in **one single shared Kestrel opening proof** (`FusedStage0` packing all auxiliary witnesses
/// into `W_1^{joint}`, sharing Stage 1..Tail and norm reset).
pub fn open_fused_one_hot_with_seed_inner(
    main_params: &KestrelParams,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    extra_seed: &[u8; 32],
) -> KestrelProof {
    open_fused_one_hot_with_seed_ext_inner(
        main_params,
        None,
        main_state,
        main_witness,
        main_r,
        main_claim,
        aux_items,
        extra_seed,
    )
}

/// Validate and resolve `(cont_params, cont_start_stage)` for a [`FusedStage0Plan`] with zero
/// matrix cloning.
fn resolve_fused_continuation<'a>(
    main_params: &'a KestrelParams,
    plan: &FusedStage0Plan,
    overflow_next: Option<&'a KestrelParams>,
) -> Option<(&'a KestrelParams, usize)> {
    let orig_out = main_params.stages.first()?.layout.out_polys;
    if plan.joint_out_polys == orig_out {
        return Some((main_params, 1));
    }
    let next = overflow_next?;
    if next.m_len != plan.joint_out_polys * R128_D
        || next.profile != main_params.profile
        || next.tail_mode != main_params.tail_mode
        || next.stage1_kn_beta.is_some()
    {
        return None;
    }
    if main_params.tail_mode != TailMode::Fanned && next.stages.is_empty() {
        return None;
    }
    Some((next, 0))
}

/// Open a primary `SparseOneHotWitness` together with auxiliary dense commitments in one shared
/// Kestrel opening proof, optionally widening Stage 0 via `overflow_next` when auxiliaries exceed
/// Stage 0's free zero-padding.
pub fn open_fused_one_hot_with_seed_ext_inner(
    main_params: &KestrelParams,
    overflow_next: Option<&KestrelParams>,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    extra_seed: &[u8; 32],
) -> KestrelProof {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let plan = plan_fused_stage0(main_params, &aux_param_refs)
        .expect("plan_fused_stage0 must succeed before calling open_fused_one_hot_with_seed");
    let (cont_params, cont_start) = resolve_fused_continuation(main_params, &plan, overflow_next)
        .expect("overflow_next params required when Stage 0 widens for fused auxiliaries");
    let slots = &plan.slots;
    assert_eq!(main_r.len(), main_params.mu);

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"main_params_digest", &main_params.params_digest());
    tr.absorb_bytes(b"cont_params_digest", &cont_params.params_digest());
    tr.absorb_bytes(
        b"joint_out_polys",
        &(plan.joint_out_polys as u64).to_le_bytes(),
    );
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_state.commitment.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        assert_eq!(a.witness.len(), a.params.m_len);
        assert_eq!(a.r_query.len(), a.params.mu);
        tr.absorb_bytes(b"aux_params_digest", &a.params.params_digest());
        a.state.commitment.root.absorb_into(b"u_aux", &mut tr);
        for &ri in a.r_query {
            ri.absorb_into(b"rq_aux", &mut tr);
        }
        a.claim.absorb_into(b"claim_aux", &mut tr);
    }

    let st0 = &main_params.stages[0];
    let lay0 = &st0.layout;
    let log_r0 = lay0.r_i.trailing_zeros() as usize;
    let r0_poly = &main_r[R128_LOG_D..R128_LOG_D + log_r0];

    // 1. Primary Stage-0 pre-challenge `u_z` (CRIT-1) + fold into `[0 .. lay0.active_polys * 128)`
    main_witness.validate(lay0.in_polys * R128_D);
    let zs_main = compute_stage_zs_one_hot(main_witness, lay0.r_i, lay0.m_i, r0_poly);
    let z_hat_main = decompose_zs(&zs_main);
    let u_z_main = st0.b_z_tree.commit_i64(&z_hat_main);
    u_z_main.absorb_into(b"u_z_main", &mut tr);

    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);
    let w_hat_main = fold_and_decompose_w_one_hot(
        main_witness,
        lay0.r_i,
        lay0.m_i,
        &cs_main,
        lay0.ell_w,
        lay0.ell_w_pad,
    );

    let mut w_next = vec![0i64; plan.joint_out_polys * R128_D];
    let w_off = lay0.w_block.offset * R128_D;
    let t_off = lay0.t_block.offset * R128_D;
    let z_off = lay0.z_block.offset * R128_D;
    w_next[w_off..w_off + w_hat_main.len()].copy_from_slice(&w_hat_main);
    w_next[t_off..t_off + main_state.stage0_t_hat_a.len()]
        .copy_from_slice(&main_state.stage0_t_hat_a);
    if let Some(tb) = lay0.tb_block {
        let tb_off = tb.offset * R128_D;
        w_next[tb_off..tb_off + main_state.stage0_t_hat_b.len()]
            .copy_from_slice(&main_state.stage0_t_hat_b);
    }
    w_next[z_off..z_off + z_hat_main.len()].copy_from_slice(&z_hat_main);

    // 2. Fold/pack each auxiliary commitment into its aligned slot `[off .. off + size)`
    let mut aux_u_z: Vec<Q64SisNode> = Vec::with_capacity(plan.aux_u_z_kappas.len());
    let mut aux_cs: Vec<Option<Vec<Challenge128>>> = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        let base_s = slot.offset_polys * R128_D;
        let len_s = slot.size_polys * R128_D;
        if slot.is_two_tier {
            let st_a = &a.params.stages[0];
            let lay_a = &st_a.layout;
            let log_ra = lay_a.r_i.trailing_zeros() as usize;
            let ra_poly = &a.r_query[R128_LOG_D..R128_LOG_D + log_ra];
            let zs_a = compute_stage_zs(a.witness, lay_a.r_i, lay_a.m_i, ra_poly);
            let z_hat_a = decompose_zs(&zs_a);
            let u_z_a = st_a.b_z_tree.commit_i64(&z_hat_a);
            u_z_a.absorb_into(b"u_z_aux", &mut tr);
            aux_u_z.push(u_z_a);

            let cs_a = Challenge128::sample_vec(&mut tr, b"fold_c_aux", lay_a.m_i);
            let w_hat_a = fold_and_decompose_w(
                a.witness,
                lay_a.r_i,
                lay_a.m_i,
                &cs_a,
                lay_a.ell_w,
                lay_a.ell_w_pad,
                &st_a.a_tree.ntt,
            );
            let dst = &mut w_next[base_s..base_s + len_s];
            let aw_off = lay_a.w_block.offset * R128_D;
            let at_off = lay_a.t_block.offset * R128_D;
            let az_off = lay_a.z_block.offset * R128_D;
            dst[aw_off..aw_off + w_hat_a.len()].copy_from_slice(&w_hat_a);
            dst[at_off..at_off + a.state.stage0_t_hat_a.len()]
                .copy_from_slice(&a.state.stage0_t_hat_a);
            if let Some(tb) = lay_a.tb_block {
                let tb_off = tb.offset * R128_D;
                dst[tb_off..tb_off + a.state.stage0_t_hat_b.len()]
                    .copy_from_slice(&a.state.stage0_t_hat_b);
            }
            dst[az_off..az_off + z_hat_a.len()].copy_from_slice(&z_hat_a);
            aux_cs.push(Some(cs_a));
        } else {
            w_next[base_s..base_s + len_s].copy_from_slice(a.witness);
            aux_cs.push(None);
        }
    }

    // 3. One shared Stage-1 commitment `u_next` (or compact tail precommit when no further stages)
    let kn_n = plan.joint_out_polys * R128_D;
    let joint_rms_cap = if plan.joint_out_polys >= 512 {
        92.0
    } else {
        108.0
    };
    let beta_joint = ((kn_n as f64).sqrt() * joint_rms_cap).ceil() as u128;
    let is_compact_last = cont_start == cont_params.stages.len()
        && (cont_params.compact_tail.is_some()
            || cont_params.compact32_tail.is_some()
            || cont_params.ultra_tail.is_some());

    let mut stage0_ct_pre: Option<(CompactPreCommit, Kn32x32)> = None;
    let mut stage0_ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)> = None;
    let mut stage0_ul_pre: Option<(UltraPreCommit, Bin1Proj256)> = None;
    let mut stage0_tail_nodes: Option<Vec<Q64SisNode>> = None;

    enum FusedNextProj {
        None,
        Kn(KnProjection, Vec<Q64Ext>),
        Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
    }

    let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b, y_next, y_nonce, next_proj) =
        if is_compact_last {
            if let Some(ct_p) = &cont_params.compact_tail {
                stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
            } else if let Some(ct32_p) = &cont_params.compact32_tail {
                stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
            } else if let Some(ul_p) = &cont_params.ultra_tail {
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
                FusedNextProj::None,
            )
        } else {
            let (u_next, u_next_hash, next_t_hat_a, next_t_hat_b) =
                if cont_start < cont_params.stages.len() {
                    let (u, ta, tb) = commit_2tier_stage(&cont_params.stages[cont_start], &w_next);
                    u.absorb_into(b"u_next", &mut tr);
                    (u, None, ta, tb)
                } else if !cont_params.tail.arities.is_empty() {
                    let k0 = cont_params.tail.arities[0];
                    let mat0 = &cont_params.tail.flat_round_mats[0];
                    let chunk_sc = mat0.n_polys * R128_D;
                    let nodes: Vec<Q64SisNode> = (0..k0)
                        .map(|j| mat0.commit_i64(&w_next[j * chunk_sc..(j + 1) * chunk_sc]))
                        .collect();
                    let h = hash_q64_nodes(b"flat_tail_u", &nodes);
                    tr.absorb_bytes(b"u_next_hash", &h);
                    stage0_tail_nodes = Some(nodes);
                    (Q64SisNode::zero(0), Some(h), Vec::new(), Vec::new())
                } else {
                    let u = cont_params.tail.tree.commit_i64(&w_next);
                    u.absorb_into(b"u_next", &mut tr);
                    (u, None, Vec::new(), Vec::new())
                };

            if cont_start < cont_params.stages.len()
                && matches!(cont_params.tail_mode, TailMode::Fanned | TailMode::Tucked)
            {
                let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                    &mut tr,
                    b"bin1_2l_pi",
                    &w_next,
                    kn_n,
                    kn_n,
                    beta_joint,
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
                    FusedNextProj::Bin1_2L(b2, eta_next),
                )
            } else {
                let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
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
                    FusedNextProj::Kn(kn_next, eta_next),
                )
            }
        };

    // 4. Direct `Bin1Proj256` on primary `G_w(w_hat_main)` if `lay0.ell_w > 1` (CRIT-5)
    let (bin1_w_m_state, y_w_m, y_w_m_nonce) = if lay0.ell_w > 1 {
        let w_folded_m = reconstruct_w_folded_b8(&w_hat_main, lay0.r_i, lay0.ell_w);
        let (bw, yw) = Bin1Proj256::sample_and_apply_resampled(
            &mut tr,
            b"bin1_w_pi",
            &w_folded_m,
            lay0.r_i * R128_D,
            lay0.beta_w,
        );
        tr.absorb_bytes(b"bin1_w_nonce", &bw.nonce.to_le_bytes());
        absorb_kn_y(b"bin1_w_y", &yw, &mut tr);
        let eta_w = challenge_q64_ext_vec(&mut tr, b"bin1_w_eta", BIN1_OUT);
        let nonce = bw.nonce;
        (Some((bw, eta_w)), yw, nonce)
    } else {
        (None, Vec::new(), 0u16)
    };
    let bin1_w_m_pair = bin1_w_m_state
        .as_ref()
        .map(|(bw, eta)| (bw, eta.as_slice()));

    let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
    let alpha_bz_m = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay0.kappa_z * R128_D);
    let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa_a_mat * R128_D);
    let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
    let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

    let mut l_vec = build_bridge_linear_vec_core(
        st0,
        &cs_main,
        main_r,
        &alpha_b_m,
        None,
        &alpha_bz_m,
        &alpha_a_m,
        &alpha_z_m,
        bin1_w_m_pair,
        gamma_m,
    );
    if l_vec.len() < kn_n {
        l_vec.resize(kn_n, Q64Ext::ZERO);
    }
    let gm2 = gamma_m.mul(gamma_m);
    let gm3 = gm2.mul(gamma_m);
    let gm6 = gm3.mul(gm3);
    match &next_proj {
        FusedNextProj::None => {}
        FusedNextProj::Kn(kn_next, eta_next) => {
            kn_next.add_scaled_transpose_into(&mut l_vec, eta_next, gm6);
        }
        FusedNextProj::Bin1_2L(b2, eta_next) => {
            b2.add_scaled_transpose_into_q64(&mut l_vec, eta_next, gm6);
        }
    }

    let mut aux_y_w: Vec<(u16, Vec<i64>)> = Vec::with_capacity(plan.aux_y_w_count);
    for ((a, slot), cs_opt) in aux_items.iter().zip(slots.iter()).zip(aux_cs.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        let base_s = slot.offset_polys * R128_D;
        let len_s = slot.size_polys * R128_D;
        if slot.is_two_tier {
            let st_a = &a.params.stages[0];
            let lay_a = &st_a.layout;
            let bin1_w_a_state = if lay_a.ell_w > 1 {
                let aw_off = base_s + lay_a.w_block.offset * R128_D;
                let w_folded_a = reconstruct_w_folded_b8(
                    &w_next[aw_off..aw_off + lay_a.w_block.size * R128_D],
                    lay_a.r_i,
                    lay_a.ell_w,
                );
                let (bw, yw) = Bin1Proj256::sample_and_apply_resampled(
                    &mut tr,
                    b"aux_bin1_w_pi",
                    &w_folded_a,
                    lay_a.r_i * R128_D,
                    lay_a.beta_w,
                );
                tr.absorb_bytes(b"aux_bin1_w_nonce", &bw.nonce.to_le_bytes());
                absorb_kn_y(b"aux_bin1_w_y", &yw, &mut tr);
                let eta_w = challenge_q64_ext_vec(&mut tr, b"aux_bin1_w_eta", BIN1_OUT);
                aux_y_w.push((bw.nonce, yw));
                Some((bw, eta_w))
            } else {
                None
            };
            let bin1_w_a_pair = bin1_w_a_state
                .as_ref()
                .map(|(bw, eta)| (bw, eta.as_slice()));

            let alpha_b_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_bz_a =
                challenge_q64_ext_vec(&mut tr, b"aux_alpha_bz", lay_a.kappa_z * R128_D);
            let alpha_a_a =
                challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa_a_mat * R128_D);
            let alpha_z_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma_a = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let l_aux = build_bridge_linear_vec_core(
                st_a,
                cs_opt.as_ref().unwrap(),
                a.r_query,
                &alpha_b_a,
                None,
                &alpha_bz_a,
                &alpha_a_a,
                &alpha_z_a,
                bin1_w_a_pair,
                gamma_a,
            );
            let dst = &mut l_vec[base_s..base_s + len_s];
            for i in 0..len_s {
                dst[i] = dst[i].add(delta.mul(l_aux[i]));
            }
        } else {
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
            let gamma_a = challenge_q64_ext(&mut tr, b"aux_direct_gamma");
            let t_vec = a.params.tail.tree.expand_transpose_q64(&alpha_a);
            let eq_vec = build_eq_table_q64_lsb(a.r_query);
            let dg = delta.mul(gamma_a);
            let dst = &mut l_vec[base_s..base_s + len_s];
            for i in 0..len_s {
                dst[i] = dst[i].add(delta.mul(t_vec[i])).add(dg.mul(eq_vec[i]));
            }
        }
    }

    let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");
    let cur_claim = bridge_sc.final_a;
    let total_stages = 1 + (cont_params.stages.len() - cont_start);
    let mut stage_proofs = Vec::with_capacity(total_stages);
    stage_proofs.push(KestrelStageProof {
        u_z: u_z_main,
        aux_u_z,
        u_next,
        u_next_hash,
        y_next,
        y_nonce,
        y_w: y_w_m,
        y_w_nonce: y_w_m_nonce,
        aux_y_w,
        bridge_sc,
    });

    open_remaining_stages_and_tail(
        cont_params,
        cont_start,
        w_next,
        next_t_hat_a,
        next_t_hat_b,
        r_next,
        cur_claim,
        None,
        None,
        stage_proofs,
        stage0_ct_pre,
        stage0_ct32_pre,
        stage0_ul_pre,
        stage0_tail_nodes,
        tr,
    )
}

/// Verify a fused Stage-0 Kestrel proof binding `main_comm` and all `aux_items` simultaneously.
pub fn verify_fused_with_seed_inner(
    main_params: &KestrelParams,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    verify_fused_with_seed_ext_inner(
        main_params,
        None,
        main_comm,
        main_r,
        main_claim,
        aux_items,
        proof,
        extra_seed,
    )
}

/// Verify a fused Stage-0 Kestrel proof with optional Stage-0 widening via `overflow_next`.
pub fn verify_fused_with_seed_ext_inner(
    main_params: &KestrelParams,
    overflow_next: Option<&KestrelParams>,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let plan = plan_fused_stage0(main_params, &aux_param_refs)
        .ok_or(VerifyError::InvalidDimension("fused aux slots invalid"))?;
    let (cont_params, cont_start) = resolve_fused_continuation(main_params, &plan, overflow_next)
        .ok_or(VerifyError::InvalidDimension(
        "fused overflow continuation params invalid",
    ))?;
    let slots = &plan.slots;
    if main_r.len() != main_params.mu
        || main_comm.root.kappa() != main_params.profile.kappa()
        || !main_comm.root.is_canonical()
        || !main_r.iter().all(|&ri| is_canon_q64_ext(ri))
        || !is_canon_q64_ext(main_claim)
    {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: main dimension, rank, or canonicality mismatch",
        ));
    }
    if proof.stage1_y.is_some() || proof.stage1_sc.is_some() {
        return Err(VerifyError::InvalidDimension(
            "kestrel_fused: unexpected stage1 KN proof",
        ));
    }
    let expected_stages = 1 + (cont_params.stages.len() - cont_start);
    if proof.stages.len() != expected_stages {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: proof stage count mismatch",
        ));
    }
    match cont_params.tail_mode {
        TailMode::Fanned => {
            if proof.tail_rounds.len() != cont_params.tail.arities.len()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Q64 tail mismatch",
                ));
            }
        }
        TailMode::Compact36 => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_none()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Compact36 tail mismatch",
                ));
            }
        }
        TailMode::Compact32 => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_none()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Compact32 tail mismatch",
                ));
            }
        }
        TailMode::Tucked => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_none()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Ultra tail mismatch",
                ));
            }
        }
    }
    for a in aux_items {
        if a.r_query.len() != a.params.mu
            || a.commitment.root.kappa() != a.params.profile.kappa()
            || !a.commitment.root.is_canonical()
            || !a.r_query.iter().all(|&ri| is_canon_q64_ext(ri))
            || !is_canon_q64_ext(a.claim)
        {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: aux dimension, rank, or canonicality mismatch",
            ));
        }
    }

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"main_params_digest", &main_params.params_digest());
    tr.absorb_bytes(b"cont_params_digest", &cont_params.params_digest());
    tr.absorb_bytes(
        b"joint_out_polys",
        &(plan.joint_out_polys as u64).to_le_bytes(),
    );
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_comm.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        tr.absorb_bytes(b"aux_params_digest", &a.params.params_digest());
        a.commitment.root.absorb_into(b"u_aux", &mut tr);
        for &ri in a.r_query {
            ri.absorb_into(b"rq_aux", &mut tr);
        }
        a.claim.absorb_into(b"claim_aux", &mut tr);
    }

    let st0 = &main_params.stages[0];
    let lay0 = &st0.layout;
    let st0_proof = &proof.stages[0];
    let is_compact_last = cont_start == cont_params.stages.len()
        && (cont_params.compact_tail.is_some()
            || cont_params.compact32_tail.is_some()
            || cont_params.ultra_tail.is_some());

    // CRIT-1: validate & absorb main `u_z` strictly before `fold_c_main`
    if st0_proof.u_z.kappa() != lay0.kappa_z || !st0_proof.u_z.is_canonical() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: main u_z rank or canonicality mismatch",
        ));
    }
    st0_proof.u_z.absorb_into(b"u_z_main", &mut tr);
    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);

    if st0_proof.aux_u_z.len() != plan.aux_u_z_kappas.len() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: aux_u_z count mismatch",
        ));
    }
    if st0_proof.aux_y_w.len() != plan.aux_y_w_count {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: aux_y_w count mismatch",
        ));
    }

    let mut aux_cs: Vec<Option<Vec<Challenge128>>> = Vec::with_capacity(aux_items.len());
    let mut aux_uz_idx = 0usize;
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            let u_z_a = &st0_proof.aux_u_z[aux_uz_idx];
            if u_z_a.kappa() != lay_a.kappa_z || !u_z_a.is_canonical() {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: aux u_z rank or canonicality mismatch",
                ));
            }
            u_z_a.absorb_into(b"u_z_aux", &mut tr);
            aux_uz_idx += 1;
            aux_cs.push(Some(Challenge128::sample_vec(
                &mut tr,
                b"fold_c_aux",
                lay_a.m_i,
            )));
        } else {
            aux_cs.push(None);
        }
    }

    let kn_n = plan.joint_out_polys * R128_D;
    let joint_rms_cap = if plan.joint_out_polys >= 512 {
        92.0
    } else {
        108.0
    };
    let beta_joint = ((kn_n as f64).sqrt() * joint_rms_cap).ceil() as u128;

    enum FusedStage0Proj {
        None,
        Kn(KnProjection, Vec<Q64Ext>),
        Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
    }

    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;
    let mut cur_u_hash: Option<[u8; 32]> = None;

    let proj0 = if is_compact_last {
        if st0_proof.u_next.kappa() != 0
            || st0_proof.u_next_hash.is_some()
            || !st0_proof.y_next.is_empty()
            || st0_proof.y_nonce != 0
        {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: unexpected stage0 u_next/y_next with compact tail",
            ));
        }
        if let Some(ct_p) = &cont_params.compact_tail {
            let ct_proof = proof
                .compact_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
            stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
        } else if let Some(ct32_p) = &cont_params.compact32_tail {
            let ct32_proof = proof
                .compact32_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension(
                    "missing compact32 tail proof",
                ))?;
            stage0_ct32_b0 = Some(verify_precommit_compact32_tail(
                ct32_p, ct32_proof, &mut tr,
            )?);
        } else if let Some(ul_p) = &cont_params.ultra_tail {
            let ul_proof = proof
                .ultra_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
            stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
        }
        FusedStage0Proj::None
    } else {
        let is_flat_hash_last =
            cont_start == cont_params.stages.len() && !cont_params.tail.arities.is_empty();
        if is_flat_hash_last {
            let h = st0_proof
                .u_next_hash
                .ok_or(VerifyError::CommitmentMismatch(
                    "kestrel_fused: missing flat tail hash",
                ))?;
            if st0_proof.u_next.kappa() != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: unexpected u_next node with flat tail hash",
                ));
            }
            tr.absorb_bytes(b"u_next_hash", &h);
            cur_u_hash = Some(h);
        } else {
            let expected_next_kappa = if cont_start < cont_params.stages.len() {
                cont_params.stages[cont_start].layout.kappa
            } else {
                cont_params.profile.kappa()
            };
            if st0_proof.u_next_hash.is_some()
                || st0_proof.u_next.kappa() != expected_next_kappa
                || !st0_proof.u_next.is_canonical()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 u_next rank or canonicality mismatch",
                ));
            }
            st0_proof.u_next.absorb_into(b"u_next", &mut tr);
        }

        if cont_start < cont_params.stages.len()
            && matches!(cont_params.tail_mode, TailMode::Fanned | TailMode::Tucked)
        {
            if st0_proof.y_next.len() != BIN1_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 Bin1_2L y_next length mismatch",
                ));
            }
            let seed1 = tr.challenge_seed(b"bin1_2l_pi");
            let seed2 = tr.challenge_seed(b"bin1_2l_pi");
            let b2 = Bin1Proj2Level::try_from_seed_and_nonce(
                seed1,
                seed2,
                st0_proof.y_nonce,
                kn_n,
                kn_n,
            )
            .ok_or(VerifyError::NormBoundExceeded(
                "kestrel_fused: stage0 Bin1_2L nonce exceeds BIN1_MAX_NONCE",
            ))?;
            tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);
            check_bin1_norm(
                &st0_proof.y_next,
                beta_joint,
                BIN1_2L_NORM_SQ_NUM,
                "kestrel_fused: stage0 Bin1_2L norm bound exceeded",
            )?;
            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
            FusedStage0Proj::Bin1_2L(b2, eta_next)
        } else {
            if st0_proof.y_next.len() != KN_OUT || st0_proof.y_nonce != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 y_next length or nonce mismatch",
                ));
            }
            let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);
            let cfac = KnProjection::completeness_factor(kn_n);
            let max_l2 = cfac
                .checked_mul(beta_joint)
                .ok_or(VerifyError::NormBoundExceeded(
                    "kestrel_fused: stage0 KN norm bound overflow",
                ))?;
            check_l2_and_linf_bound(
                &st0_proof.y_next,
                max_l2,
                "kestrel_fused: stage0 KN projection norm bound exceeded",
            )?;
            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
            FusedStage0Proj::Kn(kn_next, eta_next)
        }
    };

    // CRIT-5: verify direct `Bin1Proj256` on primary `G_w(w_hat_main)` if `lay0.ell_w > 1`
    let bin1_w_m_state = if lay0.ell_w > 1 {
        if st0_proof.y_w.len() != BIN1_OUT {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: main y_w length mismatch",
            ));
        }
        let seed_w = tr.challenge_seed(b"bin1_w_pi");
        let bw =
            Bin1Proj256::try_from_seed_and_nonce(seed_w, st0_proof.y_w_nonce, lay0.r_i * R128_D)
                .ok_or(VerifyError::NormBoundExceeded(
                    "kestrel_fused: main y_w nonce exceeds BIN1_MAX_NONCE",
                ))?;
        tr.absorb_bytes(b"bin1_w_nonce", &st0_proof.y_w_nonce.to_le_bytes());
        absorb_kn_y(b"bin1_w_y", &st0_proof.y_w, &mut tr);
        check_bin1_norm(
            &st0_proof.y_w,
            lay0.beta_w,
            BIN1_NORM_SQ_NUM,
            "kestrel_fused: main Bin1_w norm bound exceeded",
        )?;
        let eta_w = challenge_q64_ext_vec(&mut tr, b"bin1_w_eta", BIN1_OUT);
        Some((bw, eta_w))
    } else {
        if !st0_proof.y_w.is_empty() || st0_proof.y_w_nonce != 0 {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: unexpected main y_w for ell_w == 1",
            ));
        }
        None
    };

    let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
    let alpha_bz_m = challenge_q64_ext_vec(&mut tr, b"alpha_bz", lay0.kappa_z * R128_D);
    let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa_a_mat * R128_D);
    let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
    let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

    let gm2 = gamma_m.mul(gamma_m);
    let gm3 = gm2.mul(gamma_m);
    let gm4 = gm3.mul(gamma_m);
    let gm5 = gm4.mul(gamma_m);
    let gm6 = gm3.mul(gm3);

    let mut rhs = main_comm
        .root
        .dot_q64_ext(&alpha_b_m)
        .add(gm3.mul(main_claim))
        .add(gm4.mul(st0_proof.u_z.dot_q64_ext(&alpha_bz_m)));
    if let Some((_, eta_w)) = &bin1_w_m_state {
        rhs = rhs.add(gm5.mul(dot_eta_y(eta_w, &st0_proof.y_w)));
    }
    match &proj0 {
        FusedStage0Proj::None => {}
        FusedStage0Proj::Kn(_, eta_next) | FusedStage0Proj::Bin1_2L(_, eta_next) => {
            rhs = rhs.add(gm6.mul(dot_eta_y(eta_next, &st0_proof.y_next)));
        }
    }

    enum AuxVerifyChallenge {
        TwoTier {
            delta: Q64Ext,
            alpha_b: Vec<Q64Ext>,
            alpha_bz: Vec<Q64Ext>,
            alpha_a: Vec<Q64Ext>,
            alpha_z: Vec<Q64Ext>,
            bin1_w: Option<(Bin1Proj256, Vec<Q64Ext>)>,
            gamma: Q64Ext,
        },
        Direct {
            delta: Q64Ext,
            alpha: Vec<Q64Ext>,
            gamma: Q64Ext,
        },
    }
    let mut aux_chals = Vec::with_capacity(aux_items.len());
    let mut aux_uz_idx = 0usize;
    let mut aux_yw_idx = 0usize;
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            let bin1_w = if lay_a.ell_w > 1 {
                let (yw_nonce, ref yw) = st0_proof.aux_y_w[aux_yw_idx];
                aux_yw_idx += 1;
                if yw.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch(
                        "kestrel_fused: aux y_w length mismatch",
                    ));
                }
                let seed_w = tr.challenge_seed(b"aux_bin1_w_pi");
                let bw = Bin1Proj256::try_from_seed_and_nonce(seed_w, yw_nonce, lay_a.r_i * R128_D)
                    .ok_or(VerifyError::NormBoundExceeded(
                        "kestrel_fused: aux y_w nonce exceeds BIN1_MAX_NONCE",
                    ))?;
                tr.absorb_bytes(b"aux_bin1_w_nonce", &yw_nonce.to_le_bytes());
                absorb_kn_y(b"aux_bin1_w_y", yw, &mut tr);
                check_bin1_norm(
                    yw,
                    lay_a.beta_w,
                    BIN1_NORM_SQ_NUM,
                    "kestrel_fused: aux Bin1_w norm bound exceeded",
                )?;
                let eta_w = challenge_q64_ext_vec(&mut tr, b"aux_bin1_w_eta", BIN1_OUT);
                Some((bw, eta_w))
            } else {
                None
            };

            let alpha_b = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_bz = challenge_q64_ext_vec(&mut tr, b"aux_alpha_bz", lay_a.kappa_z * R128_D);
            let alpha_a =
                challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa_a_mat * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let g2 = gamma.mul(gamma);
            let g3 = g2.mul(gamma);
            let g4 = g3.mul(gamma);
            let g5 = g4.mul(gamma);
            let mut term = a
                .commitment
                .root
                .dot_q64_ext(&alpha_b)
                .add(g3.mul(a.claim))
                .add(g4.mul(st0_proof.aux_u_z[aux_uz_idx].dot_q64_ext(&alpha_bz)));
            aux_uz_idx += 1;
            if let Some((_, eta_w)) = &bin1_w {
                let yw = &st0_proof.aux_y_w[aux_yw_idx - 1].1;
                term = term.add(g5.mul(dot_eta_y(eta_w, yw)));
            }
            rhs = rhs.add(delta.mul(term));
            aux_chals.push(AuxVerifyChallenge::TwoTier {
                delta,
                alpha_b,
                alpha_bz,
                alpha_a,
                alpha_z,
                bin1_w,
                gamma,
            });
        } else {
            let alpha = challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_direct_gamma");
            let term = a
                .commitment
                .root
                .dot_q64_ext(&alpha)
                .add(gamma.mul(a.claim));
            rhs = rhs.add(delta.mul(term));
            aux_chals.push(AuxVerifyChallenge::Direct {
                delta,
                alpha,
                gamma,
            });
        }
    }

    let mu_next = kn_n.trailing_zeros() as usize;
    let (r_next, final_a, final_b) =
        verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
            .map_err(VerifyError::SumcheckFailed)?;

    let r_next_coeff = &r_next[..R128_LOG_D];
    let r_next_poly = &r_next[R128_LOG_D..];
    let log_main_out = lay0.out_polys.trailing_zeros() as usize;
    let main_blk_eq = eval_eq_bits_q64(&r_next_poly[log_main_out..], 0);
    let mut r_main = Vec::with_capacity(R128_LOG_D + log_main_out);
    r_main.extend_from_slice(r_next_coeff);
    r_main.extend_from_slice(&r_next_poly[..log_main_out]);
    let bin1_w_m_pair = bin1_w_m_state
        .as_ref()
        .map(|(bw, eta)| (bw, eta.as_slice()));

    let (main_b, aux_b) = par_join(
        || match &proj0 {
            FusedStage0Proj::None => main_blk_eq.mul(eval_bridge_linear_at_core(
                st0,
                &cs_main,
                main_r,
                &r_main,
                &alpha_b_m,
                None,
                &alpha_bz_m,
                &alpha_a_m,
                &alpha_z_m,
                bin1_w_m_pair,
                gamma_m,
            )),
            FusedStage0Proj::Kn(kn_next, eta_next) => {
                let (core, kn_eval) = par_join(
                    || {
                        main_blk_eq.mul(eval_bridge_linear_at_core(
                            st0,
                            &cs_main,
                            main_r,
                            &r_main,
                            &alpha_b_m,
                            None,
                            &alpha_bz_m,
                            &alpha_a_m,
                            &alpha_z_m,
                            bin1_w_m_pair,
                            gamma_m,
                        ))
                    },
                    || kn_next.eval_transpose_at_q64(eta_next, &r_next),
                );
                core.add(gm6.mul(kn_eval))
            }
            FusedStage0Proj::Bin1_2L(b2, eta_next) => {
                let (core, b_eval) = par_join(
                    || {
                        main_blk_eq.mul(eval_bridge_linear_at_core(
                            st0,
                            &cs_main,
                            main_r,
                            &r_main,
                            &alpha_b_m,
                            None,
                            &alpha_bz_m,
                            &alpha_a_m,
                            &alpha_z_m,
                            bin1_w_m_pair,
                            gamma_m,
                        ))
                    },
                    || b2.eval_transpose_at_q64(eta_next, &r_next),
                );
                core.add(gm6.mul(b_eval))
            }
        },
        || {
            let mut acc = Q64Ext::ZERO;
            for (((a, slot), cs_opt), chal) in aux_items
                .iter()
                .zip(slots.iter())
                .zip(aux_cs.iter())
                .zip(aux_chals.iter())
            {
                let blk_eq = eval_eq_bits_q64(
                    &r_next_poly[slot.log_size..],
                    slot.offset_polys >> slot.log_size,
                );
                let mut r_sub = Vec::with_capacity(R128_LOG_D + slot.log_size);
                r_sub.extend_from_slice(r_next_coeff);
                r_sub.extend_from_slice(&r_next_poly[..slot.log_size]);
                match chal {
                    AuxVerifyChallenge::TwoTier {
                        delta,
                        alpha_b,
                        alpha_bz,
                        alpha_a,
                        alpha_z,
                        bin1_w,
                        gamma,
                    } => {
                        let bw_pair = bin1_w.as_ref().map(|(bw, eta)| (bw, eta.as_slice()));
                        let eval_aux = eval_bridge_linear_at_core(
                            &a.params.stages[0],
                            cs_opt.as_ref().unwrap(),
                            a.r_query,
                            &r_sub,
                            alpha_b,
                            None,
                            alpha_bz,
                            alpha_a,
                            alpha_z,
                            bw_pair,
                            *gamma,
                        );
                        acc = acc.add(delta.mul(blk_eq).mul(eval_aux));
                    }
                    AuxVerifyChallenge::Direct {
                        delta,
                        alpha,
                        gamma,
                    } => {
                        let t_eval = a.params.tail.tree.eval_transpose_at_q64(alpha, &r_sub);
                        let eq_eval = eval_eq_q64_lsb(a.r_query, &r_sub);
                        let eval_aux = t_eval.add(gamma.mul(eq_eval));
                        acc = acc.add(delta.mul(blk_eq).mul(eval_aux));
                    }
                }
            }
            acc
        },
    );
    let expected_b = main_b.add(aux_b);

    if final_b != expected_b {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: bridge sumcheck final_b mismatch",
        ));
    }

    verify_remaining_stages_and_tail(
        cont_params,
        cont_start,
        st0_proof.u_next.clone(),
        cur_u_hash,
        r_next,
        final_a,
        proof,
        stage0_ct_kn0,
        stage0_ct32_b0,
        stage0_ul_b0,
        tr,
    )
}
