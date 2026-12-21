//! Fused Stage-0 opening and verification packing auxiliary dense commitments into
//! the unused power-of-2 padding of a primary `SparseOneHotWitness` (used by Lattice Jolt).

use talon_math::config::par_join;
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, eval_eq_q64_lsb,
    prove_deg2_q64_small, verify_deg2_q64, Challenge128, Q64Ext, R128_D, R128_LOG_D,
};
use talon_math::projections::bin1::{
    Bin1Proj256, Bin1Proj2Level, BIN1_2L_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::projections::kane_nelson::{absorb_kn_y, dot_eta_y, l2_norm_sq_i64, Kn32x32, KnProjection, KN_OUT};
use talon_math::transcript::Transcript;

use crate::bridge::{
    build_bridge_linear_vec, build_bridge_linear_vec_bin1_2l, build_bridge_linear_vec_core,
    commit_2tier_stage, compute_stage_zs, compute_stage_zs_one_hot, decompose_zs,
    eval_bridge_linear_at, eval_bridge_linear_at_bin1_2l, eval_bridge_linear_at_core,
    fold_and_decompose_w, fold_and_decompose_w_one_hot, SparseOneHotWitness,
};
use crate::engine::{open_remaining_stages_and_tail, verify_remaining_stages_and_tail};
use crate::error::VerifyError;
use crate::gadget::eval_eq_bits_q64;
use crate::params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof, TailMode,
};
use crate::tail::compact32::{
    precommit_compact32_tail, verify_precommit_compact32_tail, Compact32PreCommit,
};
use crate::tail::compact36::{
    precommit_compact_tail, verify_precommit_compact_tail, CompactPreCommit,
};
use crate::tail::ultra::{precommit_ultra_tail, verify_precommit_ultra_tail, UltraPreCommit};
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

/// Deterministically plan aligned non-overlapping slots for auxiliary commitments inside the
/// unused power-of-2 tail `[active_polys .. out_polys)` of `main_params.stages[0]`.
///
/// Returns `None` if fusion is inapplicable (e.g., no aux items, mismatched profile, or
/// insufficient padding), in which case callers fall back cleanly to independent proofs.
pub fn plan_fused_aux_slots(
    main_params: &KestrelParams,
    aux_params: &[&KestrelParams],
) -> Option<Vec<FusedAuxSlot>> {
    if aux_params.is_empty() || main_params.stages.is_empty() || main_params.stage1_kn_beta.is_some()
    {
        return None;
    }
    let st0 = &main_params.stages[0].layout;
    let floor = st0.active_polys;
    let mut free_end = st0.out_polys;
    let mut slots = Vec::with_capacity(aux_params.len());

    for &ap in aux_params {
        if ap.profile != main_params.profile || ap.stage1_kn_beta.is_some() {
            return None;
        }
        let (size_polys, is_two_tier) = if let Some(st_a) = ap.stages.first() {
            (st_a.layout.out_polys, true)
        } else {
            (ap.tail.tree.n_polys, false)
        };
        if !size_polys.is_power_of_two() || size_polys == 0 {
            return None;
        }
        let units = free_end / size_polys;
        if units == 0 {
            return None;
        }
        let off = (units - 1) * size_polys;
        if off < floor {
            return None;
        }
        free_end = off;
        slots.push(FusedAuxSlot {
            offset_polys: off,
            size_polys,
            log_size: size_polys.trailing_zeros() as usize,
            is_two_tier,
        });
    }
    Some(slots)
}

/// Open a primary `SparseOneHotWitness` together with one or more auxiliary dense commitments
/// in **one single shared Kestrel opening proof** (`FusedStage0` packing all auxiliary witnesses
/// into the free zero-padding of `W_1^{main}`, sharing Stage 1..Tail and KN reset).
#[allow(clippy::too_many_arguments)]
pub fn open_fused_one_hot_with_seed_inner(
    main_params: &KestrelParams,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    extra_seed: &[u8; 32],
) -> KestrelProof {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let slots = plan_fused_aux_slots(main_params, &aux_param_refs)
        .expect("plan_fused_aux_slots must succeed before calling open_fused_one_hot_with_seed");
    assert_eq!(main_r.len(), main_params.mu);

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_state.commitment.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        assert_eq!(a.witness.len(), a.params.m_len);
        assert_eq!(a.r_query.len(), a.params.mu);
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

    // 1. Primary Stage-0 fold into `[0 .. lay0.active_polys * 128)`
    let zs_main = compute_stage_zs_one_hot(main_witness, lay0.r_i, lay0.m_i, r0_poly);
    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);
    let w_hat_main = fold_and_decompose_w_one_hot(
        main_witness,
        lay0.r_i,
        lay0.m_i,
        &cs_main,
        lay0.ell_w,
        lay0.ell_w_pad,
    );
    let z_hat_main = decompose_zs(&zs_main);

    let mut w_next = vec![0i64; lay0.out_polys * R128_D];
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
            let z_hat_a = decompose_zs(&zs_a);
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

    // 3. One shared Stage-1 commitment `u_next` (or compact tail precommit when stages.len() == 1)
    let kn_n = lay0.out_polys * R128_D;
    let beta_joint = ((kn_n as f64).sqrt() * 128.0).ceil() as u128;
    let is_compact_last = main_params.stages.len() == 1
        && (main_params.compact_tail.is_some()
            || main_params.compact32_tail.is_some()
            || main_params.ultra_tail.is_some());

    let mut stage0_ct_pre: Option<(CompactPreCommit, Kn32x32)> = None;
    let mut stage0_ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)> = None;
    let mut stage0_ul_pre: Option<(UltraPreCommit, Bin1Proj256)> = None;

    let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, mut l_vec) = if is_compact_last {
        if let Some(ct_p) = &main_params.compact_tail {
            stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
        } else if let Some(ct32_p) = &main_params.compact32_tail {
            stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
        } else if let Some(ul_p) = &main_params.ultra_tail {
            stage0_ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
        }
        let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
        let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
        let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");
        let l_vec = build_bridge_linear_vec_core(
            st0,
            &cs_main,
            main_r,
            &alpha_b_m,
            None,
            &alpha_a_m,
            &alpha_z_m,
            gamma_m,
        );
        (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
    } else {
        let (u_next, next_t_hat_a, next_t_hat_b) = if main_params.stages.len() > 1 {
            commit_2tier_stage(&main_params.stages[1], &w_next)
        } else {
            (main_params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
        };
        u_next.absorb_into(b"u_next", &mut tr);

        if main_params.tail_mode == TailMode::Ultra {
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
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let l_vec = build_bridge_linear_vec_bin1_2l(
                st0,
                &cs_main,
                main_r,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                &b2,
                &eta_next,
                gamma_m,
            );
            (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
        } else {
            // 4. One shared KN denominator reset over the full `out_polys * 128` joint vector
            let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
            let y_next = kn_next.apply_i64(&w_next);
            absorb_kn_y(b"kn_y", &y_next, &mut tr);

            // 5. One shared Bridge-0 linear vector & degree-2 sumcheck
            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let l_vec = build_bridge_linear_vec(
                st0,
                &cs_main,
                main_r,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                &kn_next,
                &eta_next,
                gamma_m,
            );
            (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
        }
    };

    for ((a, slot), cs_opt) in aux_items.iter().zip(slots.iter()).zip(aux_cs.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        let base_s = slot.offset_polys * R128_D;
        let len_s = slot.size_polys * R128_D;
        if slot.is_two_tier {
            let st_a = &a.params.stages[0];
            let lay_a = &st_a.layout;
            let alpha_b_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_a_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa * R128_D);
            let alpha_z_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma_a = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let l_aux = build_bridge_linear_vec_core(
                st_a,
                cs_opt.as_ref().unwrap(),
                a.r_query,
                &alpha_b_a,
                None,
                &alpha_a_a,
                &alpha_z_a,
                gamma_a,
            );
            let dst = &mut l_vec[base_s..base_s + len_s];
            for i in 0..len_s {
                dst[i] = dst[i].add(delta.mul(l_aux[i]));
            }
        } else {
            let alpha_a =
                challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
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
    let mut stage_proofs = Vec::with_capacity(main_params.stages.len());
    stage_proofs.push(KestrelStageProof {
        u_next,
        y_next,
        y_nonce,
        bridge_sc,
    });

    open_remaining_stages_and_tail(
        main_params,
        1,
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
        tr,
    )
}

/// Verify a fused Stage-0 Kestrel proof binding `main_comm` and all `aux_items` simultaneously.
#[allow(clippy::too_many_arguments)]
pub fn verify_fused_with_seed_inner(
    main_params: &KestrelParams,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let slots = plan_fused_aux_slots(main_params, &aux_param_refs)
        .ok_or(VerifyError::InvalidDimension("fused aux slots invalid"))?;
    if main_r.len() != main_params.mu || main_comm.root.kappa() != main_params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: main dimension or rank mismatch",
        ));
    }
    if proof.stages.len() != main_params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: proof stage count mismatch",
        ));
    }
    match main_params.tail_mode {
        TailMode::Q64 => {
            if proof.tail_rounds.len() != main_params.tail.arities.len()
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
        TailMode::Ultra => {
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
        if a.r_query.len() != a.params.mu || a.commitment.root.kappa() != a.params.profile.kappa() {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: aux dimension or rank mismatch",
            ));
        }
    }

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_comm.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        a.commitment.root.absorb_into(b"u_aux", &mut tr);
        for &ri in a.r_query {
            ri.absorb_into(b"rq_aux", &mut tr);
        }
        a.claim.absorb_into(b"claim_aux", &mut tr);
    }

    let st0 = &main_params.stages[0];
    let lay0 = &st0.layout;
    let st0_proof = &proof.stages[0];
    let is_compact_last = main_params.stages.len() == 1
        && (main_params.compact_tail.is_some()
            || main_params.compact32_tail.is_some()
            || main_params.ultra_tail.is_some());

    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);
    let mut aux_cs: Vec<Option<Vec<Challenge128>>> = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            aux_cs.push(Some(Challenge128::sample_vec(&mut tr, b"fold_c_aux", lay_a.m_i)));
        } else {
            aux_cs.push(None);
        }
    }

    let kn_n = lay0.out_polys * R128_D;
    let beta_joint = ((kn_n as f64).sqrt() * 128.0).ceil() as u128;

    enum FusedStage0Proj {
        None,
        Kn(KnProjection, Vec<Q64Ext>),
        Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
    }

    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;

    let (proj0, alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, mut rhs) = if is_compact_last {
        if let Some(ct_p) = &main_params.compact_tail {
            let ct_proof = proof
                .compact_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
            stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
        } else if let Some(ct32_p) = &main_params.compact32_tail {
            let ct32_proof = proof
                .compact32_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
            stage0_ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
        } else if let Some(ul_p) = &main_params.ultra_tail {
            let ul_proof = proof
                .ultra_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
            stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
        }
        let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
        let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
        let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");
        let gm3 = gamma_m.mul(gamma_m).mul(gamma_m);
        let rhs = main_comm.root.dot_q64_ext(&alpha_b_m).add(gm3.mul(main_claim));
        (FusedStage0Proj::None, alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
    } else {
        let expected_next_kappa = if main_params.stages.len() > 1 {
            main_params.stages[1].layout.kappa
        } else {
            main_params.profile.kappa()
        };
        if st0_proof.u_next.kappa() != expected_next_kappa {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: stage0 u_next rank mismatch",
            ));
        }
        st0_proof.u_next.absorb_into(b"u_next", &mut tr);

        if main_params.tail_mode == TailMode::Ultra {
            if st0_proof.y_next.len() != BIN1_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 Bin1_2L y_next length mismatch",
                ));
            }
            let seed1 = tr.challenge_seed(b"bin1_2l_pi");
            let seed2 = tr.challenge_seed(b"bin1_2l_pi");
            let b2 = Bin1Proj2Level::from_seed_and_nonce(seed1, seed2, st0_proof.y_nonce, kn_n, kn_n);
            tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

            let max_sq = BIN1_2L_NORM_SQ_NUM.saturating_mul(beta_joint.saturating_mul(beta_joint));
            if l2_norm_sq_i64(&st0_proof.y_next) > max_sq {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 Bin1_2L norm bound exceeded",
                ));
            }

            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let gm2 = gamma_m.mul(gamma_m);
            let gm3 = gm2.mul(gamma_m);
            let gm4 = gm3.mul(gamma_m);
            let rhs = main_comm
                .root
                .dot_q64_ext(&alpha_b_m)
                .add(gm3.mul(main_claim))
                .add(gm4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));
            (FusedStage0Proj::Bin1_2L(b2, eta_next), alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
        } else {
            if st0_proof.y_next.len() != KN_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 y_next length mismatch",
                ));
            }
            let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

            let cfac = KnProjection::completeness_factor(kn_n);
            let max_l2 = cfac * beta_joint;
            if l2_norm_sq_i64(&st0_proof.y_next) > max_l2.saturating_mul(max_l2) {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 KN projection norm bound exceeded",
                ));
            }

            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let gm2 = gamma_m.mul(gamma_m);
            let gm3 = gm2.mul(gamma_m);
            let gm4 = gm3.mul(gamma_m);
            let rhs = main_comm
                .root
                .dot_q64_ext(&alpha_b_m)
                .add(gm3.mul(main_claim))
                .add(gm4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));
            (FusedStage0Proj::Kn(kn_next, eta_next), alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
        }
    };

    enum AuxVerifyChallenge {
        TwoTier {
            delta: Q64Ext,
            alpha_b: Vec<Q64Ext>,
            alpha_a: Vec<Q64Ext>,
            alpha_z: Vec<Q64Ext>,
            gamma: Q64Ext,
        },
        Direct {
            delta: Q64Ext,
            alpha: Vec<Q64Ext>,
            gamma: Q64Ext,
        },
    }
    let mut aux_chals = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let g3 = gamma.mul(gamma).mul(gamma);
            let term = a.commitment.root.dot_q64_ext(&alpha_b).add(g3.mul(a.claim));
            rhs = rhs.add(delta.mul(term));
            aux_chals.push(AuxVerifyChallenge::TwoTier {
                delta,
                alpha_b,
                alpha_a,
                alpha_z,
                gamma,
            });
        } else {
            let alpha = challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_direct_gamma");
            let term = a.commitment.root.dot_q64_ext(&alpha).add(gamma.mul(a.claim));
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
    let (main_b, aux_b) = par_join(
        || match &proj0 {
            FusedStage0Proj::None => eval_bridge_linear_at_core(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                gamma_m,
            ),
            FusedStage0Proj::Kn(kn_next, eta_next) => eval_bridge_linear_at(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                kn_next,
                eta_next,
                gamma_m,
            ),
            FusedStage0Proj::Bin1_2L(b2, eta_next) => eval_bridge_linear_at_bin1_2l(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                b2,
                eta_next,
                gamma_m,
            ),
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
                        alpha_a,
                        alpha_z,
                        gamma,
                    } => {
                        let eval_aux = eval_bridge_linear_at_core(
                            &a.params.stages[0],
                            cs_opt.as_ref().unwrap(),
                            a.r_query,
                            &r_sub,
                            alpha_b,
                            None,
                            alpha_a,
                            alpha_z,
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
        main_params,
        1,
        st0_proof.u_next.clone(),
        r_next,
        final_a,
        proof,
        stage0_ct_kn0,
        stage0_ct32_b0,
        stage0_ul_b0,
        tr,
    )
}
