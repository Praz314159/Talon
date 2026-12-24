//! Top-level `TailMode::Tucked` precommit, prove, and verify protocol entry points.

use super::params::*;
use super::stage::*;
use super::tree::{hash_q32_nodes, hash_r64_polys};
use super::wire::*;
use super::{ULTRA_LIFT_HI_LEN, ULTRA_LIFTS};

use talon_math::config::{num_threads, par_for_chunks_mut, par_join};
use talon_math::field::q64::Q64Ext;
use talon_math::projections::bin1::{BIN1_NORM_SQ_NUM, BIN1_OUT, Bin1Proj256};
use talon_math::projections::kane_nelson::{absorb_kn_y, checked_l2_norm_sq_i64};
use talon_math::ring::r64_q32::{
    Q32_P, Q32Ext8, build_eq_table_q32_ext8_lsb, challenge_q32_ext8, challenge_q32_ext8_vec,
    challenge64_mac_q32, prove_deg2_k0, q32_add, q32_from_i64, q32_mul, q32_sub, verify_deg2_k0,
};
use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_SLOT_DEG, R64_SLOTS};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::gadget::linf_norm_i64;
use crate::tail::{
    MAX_TOTAL_LIMBS, Q32SisNode, compute_limb_dots, decompose_q64_limbs,
    verify_limb_recombination_q64,
};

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
fn check_lifts_canonical(
    lifts: &[[u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS],
    err: &'static str,
) -> Result<(), VerifyError> {
    if lifts.iter().all(|p| p.iter().all(|&c| c < Q32_P)) {
        Ok(())
    } else {
        Err(VerifyError::CommitmentMismatch(err))
    }
}

// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

pub fn precommit_ultra_tail(
    params: &UltraTailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (UltraPreCommit, Bin1Proj256) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = commit_ultra_stage_t(&params.stages[0], w0);
    u_init.absorb_into(b"u32_u_init", tr);

    let (bin1_0, y_0) =
        Bin1Proj256::sample_and_apply_resampled(tr, b"u32_b0", w0, params.n_scalars, params.beta_0);
    tr.absorb_bytes(b"u32_n0", &bin1_0.nonce.to_le_bytes());
    absorb_kn_y(b"u32_y0", &y_0, tr);

    (
        UltraPreCommit {
            u_init,
            stage0_t_hat,
            y0_nonce: bin1_0.nonce,
            y_0,
        },
        bin1_0,
    )
}

pub fn verify_precommit_ultra_tail(
    params: &UltraTailParams,
    proof: &UltraTailProof,
    tr: &mut Transcript,
) -> Result<Bin1Proj256, VerifyError> {
    if proof.u_init.kappa() != params.stages[0].k2 || !proof.u_init.is_canonical() {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: u_init rank or canonicality mismatch",
        ));
    }
    if proof.y_0.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: y_0 length mismatch",
        ));
    }
    proof.u_init.absorb_into(b"u32_u_init", tr);
    let seed0 = tr.challenge_seed(b"u32_b0");
    let bin1_0 = Bin1Proj256::try_from_seed_and_nonce(seed0, proof.y0_nonce, params.n_scalars)
        .ok_or(VerifyError::NormBoundExceeded(
            "ultra: y0 nonce exceeds BIN1_MAX_NONCE",
        ))?;
    tr.absorb_bytes(b"u32_n0", &proof.y0_nonce.to_le_bytes());
    absorb_kn_y(b"u32_y0", &proof.y_0, tr);
    check_bin1_y_norm(
        &proof.y_0,
        params.beta_0,
        "ultra: y_0 Bin1 norm bound exceeded",
    )?;
    Ok(bin1_0)
}

pub fn prove_ultra_tail(
    params: &UltraTailParams,
    pre: UltraPreCommit,
    bin1_0: &Bin1Proj256,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> UltraTailProof {
    let ntt = &params.ntt;
    let total_limbs = 2 * params.limbs_per_coord;
    let (eq_q64, limb_dots) =
        compute_limb_dots(r_q64, w0, params.limb_bits, params.limbs_per_coord);
    absorb_kn_y(b"u32_limbs", &limb_dots, tr);

    let rho4 = challenge_base_u32_matrix(tr, b"u32_rho4", total_limbs);
    let eta4_vec = challenge_base_u32_matrix(tr, b"u32_eta4_0", BIN1_OUT);
    let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
        std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));

    // Build combined base-field `v4[x][b] = sum_k rho4[b][k] * limb_k(phi[x]) + (J_0^T eta4_0[b])[x]`
    let mut v4_0 = bin1_0.transpose_4base_q32(&eta4_0);
    let mut rho_i64 = [[0i64; MAX_TOTAL_LIMBS]; ULTRA_LIFTS];
    for b in 0..ULTRA_LIFTS {
        for k in 0..total_limbs {
            rho_i64[b][k] = rho4[b][k] as i64;
        }
    }
    let limb_bits = params.limb_bits;
    let lpc = params.limbs_per_coord;
    let add_limb_chunk = |base: usize, slice: &mut [[u32; ULTRA_LIFTS]]| {
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for (j, slot) in slice.iter_mut().enumerate() {
            let phi = eq_q64[base + j];
            decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
            decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
            for b in 0..ULTRA_LIFTS {
                let mut sum_v = 0i64;
                let rb = &rho_i64[b];
                for a in 0..lpc {
                    sum_v += rb[a] * d0[a] + rb[lpc + a] * d1[a];
                }
                slot[b] = q32_add(slot[b], q32_from_i64(sum_v));
            }
        }
    };
    if params.n_scalars >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = params.n_scalars.div_ceil(nt);
        par_for_chunks_mut(&mut v4_0, blk, |tid, sl| add_limb_chunk(tid * blk, sl));
    } else {
        add_limb_chunk(0, &mut v4_0);
    }

    let st0 = &params.stages[0];
    let (w0_grid, limb_lifts_hi, v0_slots) = compute_w_grid_and_4base_lifts(
        ntt,
        &v4_0,
        w0,
        params.in_polys_r64,
        st0.n_i,
        st0.in_n_stride,
        st0.in_r_stride,
    );
    absorb_lifts_hi(b"u32_pl0", &limb_lifts_hi, tr);
    let betas0_v = challenge_q32_ext8_vec(tr, b"u32_bet0", ULTRA_LIFTS);
    let betas0: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);

    let mut l0_grid = vec![Q32Ext8::ZERO; st0.in_r_stride * st0.in_n_stride * R64_SLOTS];
    add_cached_v_slots_into_grid_k0(&v0_slots, &betas0, st0.n_i, st0.in_n_stride, &mut l0_grid);
    let (limb_sc, mut cur_r) = prove_deg2_k0(w0_grid, l0_grid, tr, b"u32_lsc");

    // 2. Ultra 8-slot Ring-CRT stages
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());
    let mut cached_leaf_nodes: Option<Vec<Q32SisNode>> = None;

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.in_n_stride.trailing_zeros() as usize;
        let r_col = &cur_r[3..3 + log_n];
        // CRIT-1: compute and absorb `zs` in the clear STRICTLY BEFORE sampling `fold_c`!
        let zs = compute_stage_zs_r64(ntt, &cur_w, st.n_i, st.r_i, r_col);
        absorb_r64_polys(b"u32_zs", &zs, tr);

        let cs = Challenge64::sample_vec(tr, b"u32_fc", st.r_i.saturating_sub(1));
        let (w_hat, w_folded) =
            fold_and_decompose_w_ultra(&cur_w, st.n_i, st.r_i, st.ell_w, st.b_w, &cs);

        let mut s_next = vec![0i64; st.active_next * R64_D];
        s_next[..st.n_i * st.ell_w * R64_D].copy_from_slice(&w_hat);
        for p in 0..st.t_polys {
            let dst = (st.t_off + p) * R64_D;
            s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[p]);
        }

        let (u_next, u_next_hash, next_t_hat) = if idx + 1 < params.stages.len() {
            let (u, t_hat) = commit_ultra_stage_t(&params.stages[idx + 1], &s_next);
            u.absorb_into(b"u32_un", tr);
            (u, None, t_hat)
        } else {
            let row_sc = params.leaf_polys * R64_D;
            let row_nodes: Vec<Q32SisNode> = (0..params.leaf_arity)
                .map(|j| {
                    let lo = j * row_sc;
                    let hi = (lo + row_sc).min(s_next.len());
                    if lo >= s_next.len() {
                        Q32SisNode::zero(params.leaf_kappa)
                    } else {
                        params.leaf_a.commit_i64(&s_next[lo..hi])
                    }
                })
                .collect();
            let h = hash_q32_nodes(b"u32_leaf_root", &row_nodes);
            tr.absorb_bytes(b"u32_un_hash", &h);
            cached_leaf_nodes = Some(row_nodes);
            (Q32SisNode::zero(0), Some(h), Vec::new())
        };

        let bin1_len = st.active_next * R64_D;
        let (bin1_next, y_next) =
            Bin1Proj256::sample_and_apply_resampled(tr, b"u32_bn", &s_next, bin1_len, st.beta_next);
        tr.absorb_bytes(b"u32_nn", &bin1_next.nonce.to_le_bytes());
        absorb_kn_y(b"u32_yn", &y_next, tr);

        // CRIT-5: Direct linear Bin1 projection on reconstructed `w_folded = G_w(w_hat)` when `ell_w > 1`.
        let (bin1_w_opt, y_w_nonce, y_w) = if st.ell_w > 1 {
            let (bw, yw) = Bin1Proj256::sample_and_apply_resampled(
                tr,
                b"u32_bw",
                &w_folded,
                st.n_i * R64_D,
                st.beta_w,
            );
            tr.absorb_bytes(b"u32_nw", &bw.nonce.to_le_bytes());
            absorb_kn_y(b"u32_yw", &yw, tr);
            let n = bw.nonce;
            (Some(bw), n, yw)
        } else {
            (None, 0u16, Vec::new())
        };

        let eta4_v = challenge_base_u32_matrix(tr, b"u32_eta4_n", BIN1_OUT);
        let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));

        // Batch `Bin1_next * S_next` and optional `Bin1_w * G_w(w_hat)` into ONE shared 4-base lift!
        let mut v4_comb = bin1_next.transpose_4base_q32(&eta4_next);
        if let Some(bin1_w) = &bin1_w_opt {
            let eta4_wv = challenge_base_u32_matrix(tr, b"u32_eta4_w", BIN1_OUT);
            let eta4_w: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
                std::array::from_fn(|b| std::array::from_fn(|i| eta4_wv[b][i]));
            let v4_w = bin1_w.transpose_4base_q32(&eta4_w);
            let bw_u32 = st.b_w as u32;
            for j in 0..st.n_i {
                let src_base = j * R64_D;
                let dst0 = (2 * j) * R64_D;
                let dst1 = (2 * j + 1) * R64_D;
                for c in 0..R64_D {
                    let vw = v4_w[src_base + c];
                    for b in 0..ULTRA_LIFTS {
                        v4_comb[dst0 + c][b] = q32_add(v4_comb[dst0 + c][b], vw[b]);
                        v4_comb[dst1 + c][b] =
                            q32_add(v4_comb[dst1 + c][b], q32_mul(vw[b], bw_u32));
                    }
                }
            }
        }
        let (w_grid, lifts_hi, v_slots_comb) = compute_w_grid_and_4base_lifts(
            ntt,
            &v4_comb,
            &s_next,
            st.active_next,
            st.next_n,
            st.next_n_stride,
            st.next_r_stride,
        );
        absorb_lifts_hi(b"u32_pln", &lifts_hi, tr);

        let betas_v = challenge_q32_ext8_vec(tr, b"u32_betn", ULTRA_LIFTS);
        let betas_next: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
        let alpha_b = challenge_k0_polys(tr, b"u32_ab", st.k2);
        let alpha_a = challenge_k0_polys(tr, b"u32_aa", st.k1);
        let alpha_z = challenge_k0_polys(tr, b"u32_az", 1)[0];
        let gamma = challenge_q32_ext8(tr, b"u32_gam");

        let l_grid = build_ultra_bridge_linear_grid(
            ntt,
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &v_slots_comb,
            &betas_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_k0(w_grid, l_grid, tr, b"u32_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(UltraStageProof {
            zs,
            u_next,
            u_next_hash,
            y_nonce: bin1_next.nonce,
            y_next,
            y_w_nonce,
            y_w,
            lifts_hi,
            bridge_sc,
        });
    }

    // 3. Final Arbitrary-Arity 1-Tier Flat Leaf (omit u_0 and z_0; verifier reconstructs from leaf and checks digests!)
    let ar = params.leaf_arity;
    let lp = params.leaf_polys;
    let row_sc = lp * R64_D;
    let all_leaf_nodes = cached_leaf_nodes.expect("ultra stages non-empty");
    let leaf_chunk_nodes = all_leaf_nodes[1..].to_vec();

    let log_lp = params.leaf_n_stride.trailing_zeros() as usize;
    let r_col = &cur_r[3..3 + log_lp];
    let all_leaf_zs = compute_stage_zs_r64(ntt, &cur_w, lp, ar, r_col);
    let leaf_z_hash = hash_r64_polys(b"u32_leaf_z", &all_leaf_zs);
    tr.absorb_bytes(b"u32_lz_hash", &leaf_z_hash);
    let leaf_chunk_zs = all_leaf_zs[1..].to_vec();

    let cs_leaf = Challenge64::sample_vec(tr, b"u32_lc", ar.saturating_sub(1));
    let mut leaf = vec![0i64; row_sc];
    let first_hi = row_sc.min(cur_w.len());
    leaf[..first_hi].copy_from_slice(&cur_w[..first_hi]);
    if ar > 1 {
        par_for_chunks_mut(&mut leaf, R64_D, |rho, dst_slice| {
            let mut dst = [0i64; R64_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R64_D;
            for j in 1..ar {
                let lo = j * row_sc + row_off;
                if lo < cur_w.len() {
                    let mut tmp = [0i64; R64_D];
                    let hi = (lo + R64_D).min(cur_w.len());
                    tmp[..hi - lo].copy_from_slice(&cur_w[lo..hi]);
                    cs_leaf[j - 1].mac_i64(&mut dst, &tmp);
                }
            }
            dst_slice.copy_from_slice(&dst);
        });
    }

    UltraTailProof {
        u_init: pre.u_init,
        y0_nonce: pre.y0_nonce,
        y_0: pre.y_0,
        limb_dots,
        limb_lifts_hi,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_z_hash,
        leaf_chunk_zs,
        leaf,
    }
}

pub fn verify_ultra_tail(
    params: &UltraTailParams,
    bin1_0: &Bin1Proj256,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &UltraTailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    let ntt = &params.ntt;
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: stage count mismatch",
        ));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity.saturating_sub(1)
    {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: leaf chunk count mismatch",
        ));
    }
    if proof.leaf.len() != params.leaf_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: leaf length mismatch",
        ));
    }
    check_lifts_canonical(&proof.limb_lifts_hi, "ultra: non-canonical limb_lifts_hi")?;

    // 1. Verify Exact Limb Bridge + 4-Base Lifts + K_0 Sumcheck
    let total_limbs = 2 * params.limbs_per_coord;
    if proof.limb_dots.len() != total_limbs {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: limb dot count mismatch",
        ));
    }
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::NormBoundExceeded(
                "ultra: limb dot exceeds no-wrap bound",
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
            "ultra: limb recombination mod q64 failed",
        ));
    }
    absorb_kn_y(b"u32_limbs", &proof.limb_dots, tr);

    let rho4 = challenge_base_u32_matrix(tr, b"u32_rho4", total_limbs);
    let eta4_vec = challenge_base_u32_matrix(tr, b"u32_eta4_0", BIN1_OUT);
    let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
        std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));

    absorb_lifts_hi(b"u32_pl0", &proof.limb_lifts_hi, tr);
    let betas0_v = challenge_q32_ext8_vec(tr, b"u32_bet0", ULTRA_LIFTS);
    let betas0: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);

    let mut rhs0 = Q32Ext8::ZERO;
    for b in 0..ULTRA_LIFTS {
        let ct = q32_add(
            dot_u32_i64_mod_q32(&rho4[b], &proof.limb_dots),
            dot_u32_i64_mod_q32(&eta4_0[b], &proof.y_0),
        );
        let mut p_c = [0u32; R64_SLOT_DEG];
        p_c[0] = ct;
        p_c[1..R64_SLOT_DEG].copy_from_slice(&proof.limb_lifts_hi[b]);
        rhs0 = rhs0.add(betas0[b].mul(Q32Ext8 { c: p_c }));
    }

    let st0 = &params.stages[0];
    let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
    let (mut cur_r, mut cur_claim, final_claim0) =
        verify_deg2_k0(rhs0, mu0, &proof.limb_sc, tr, b"u32_lsc")
            .map_err(VerifyError::SumcheckFailed)?;

    let eq_slot0_v = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
    let eq_slot0: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot0_v[s]);
    let eq_act0 = build_eq_active_k0(&cur_r[3..], st0.n_i, st0.in_n_stride, params.in_polys_r64);
    let expected_b0 = eval_limb_and_bin1_4base_lifts_at_k0(
        r_q64,
        &rho4,
        bin1_0,
        &eta4_0,
        &betas0,
        &eq_slot0,
        &eq_act0,
        params.limb_bits,
        params.limbs_per_coord,
        ntt,
    );
    if expected_b0 == Q32Ext8::ZERO || cur_claim.mul(expected_b0) != final_claim0 {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: limb sumcheck final_b mismatch",
        ));
    }

    // 2. Verify Ultra 8-Slot Ring-CRT Stages
    let mut cur_u = proof.u_init.clone();
    let mut leaf_root_hash: Option<[u8; 32]> = None;
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let is_last_stage = idx + 1 == params.stages.len();
        if is_last_stage {
            if st_proof.u_next_hash.is_none() || st_proof.u_next.kappa() != 0 {
                return Err(VerifyError::CommitmentMismatch(
                    "ultra: missing flat leaf hash",
                ));
            }
        } else {
            let next_kappa = params.stages[idx + 1].k2;
            if st_proof.u_next_hash.is_some()
                || st_proof.u_next.kappa() != next_kappa
                || !st_proof.u_next.is_canonical()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "ultra: u_next rank or canonicality mismatch",
                ));
            }
        }
        if st_proof.zs.len() != st.r_i || !st_proof.zs.iter().all(|p| p.iter().all(|&c| c < Q32_P))
        {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: stage zs count or canonicality mismatch",
            ));
        }
        let expected_yw_len = if st.ell_w > 1 { BIN1_OUT } else { 0 };
        if st_proof.y_next.len() != BIN1_OUT || st_proof.y_w.len() != expected_yw_len {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: stage y length mismatch",
            ));
        }
        if st.ell_w == 1 && st_proof.y_w_nonce != 0 {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: unexpected y_w_nonce when ell_w == 1",
            ));
        }
        check_lifts_canonical(&st_proof.lifts_hi, "ultra: non-canonical stage lifts_hi")?;

        // CRIT-1: Absorb `zs` strictly BEFORE `fold_c` and check `sum eq_row * eq_slot * Psi(Z_row) == cur_claim`!
        absorb_r64_polys(b"u32_zs", &st_proof.zs, tr);
        let log_n = st.in_n_stride.trailing_zeros() as usize;
        let log_r = st.in_r_stride.trailing_zeros() as usize;
        let eq_slot_cur = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
        let eq_row_cur = build_eq_table_q32_ext8_lsb(&cur_r[3 + log_n..3 + log_n + log_r]);
        let mut z_eval_check = Q32Ext8::ZERO;
        for row in 0..st.r_i {
            let z_slots = ntt.r64_to_k0_slots(&st_proof.zs[row]);
            let mut z_at_slot = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                z_at_slot = z_at_slot.add(eq_slot_cur[s].mul(z_slots[s]));
            }
            z_eval_check = z_eval_check.add(eq_row_cur[row].mul(z_at_slot));
        }
        if z_eval_check != cur_claim {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: stage zs evaluation mismatch",
            ));
        }

        let cs = Challenge64::sample_vec(tr, b"u32_fc", st.r_i.saturating_sub(1));
        let mut z_folded = st_proof.zs[0];
        for row in 1..st.r_i {
            challenge64_mac_q32(&cs[row - 1], &mut z_folded, &st_proof.zs[row]);
        }
        let z_folded_slots = ntt.r64_to_k0_slots(&z_folded);

        if let Some(h) = st_proof.u_next_hash {
            tr.absorb_bytes(b"u32_un_hash", &h);
            leaf_root_hash = Some(h);
        } else {
            st_proof.u_next.absorb_into(b"u32_un", tr);
        }

        let bin1_len = st.active_next * R64_D;
        let seed_n = tr.challenge_seed(b"u32_bn");
        let bin1_next = Bin1Proj256::try_from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len)
            .ok_or(VerifyError::NormBoundExceeded(
                "ultra: y_next nonce exceeds BIN1_MAX_NONCE",
            ))?;
        tr.absorb_bytes(b"u32_nn", &st_proof.y_nonce.to_le_bytes());
        absorb_kn_y(b"u32_yn", &st_proof.y_next, tr);
        check_bin1_y_norm(
            &st_proof.y_next,
            st.beta_next,
            "ultra: stage Bin1 norm bound exceeded",
        )?;

        // CRIT-5: Verify direct linear Bin1 projection on reconstructed `w_folded = G_w(w_hat)` when `ell_w > 1`.
        let bin1_w_opt = if st.ell_w > 1 {
            let seed_w = tr.challenge_seed(b"u32_bw");
            let bw =
                Bin1Proj256::try_from_seed_and_nonce(seed_w, st_proof.y_w_nonce, st.n_i * R64_D)
                    .ok_or(VerifyError::NormBoundExceeded(
                        "ultra: y_w nonce exceeds BIN1_MAX_NONCE",
                    ))?;
            tr.absorb_bytes(b"u32_nw", &st_proof.y_w_nonce.to_le_bytes());
            absorb_kn_y(b"u32_yw", &st_proof.y_w, tr);
            check_bin1_y_norm(
                &st_proof.y_w,
                st.beta_w,
                "ultra: stage y_w Bin1 norm bound exceeded",
            )?;
            Some(bw)
        } else {
            None
        };

        let eta4_v = challenge_base_u32_matrix(tr, b"u32_eta4_n", BIN1_OUT);
        let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));
        let eta4_w_opt: Option<[[u32; BIN1_OUT]; ULTRA_LIFTS]> = if st.ell_w > 1 {
            let eta4_wv = challenge_base_u32_matrix(tr, b"u32_eta4_w", BIN1_OUT);
            Some(std::array::from_fn(|b| {
                std::array::from_fn(|i| eta4_wv[b][i])
            }))
        } else {
            None
        };
        absorb_lifts_hi(b"u32_pln", &st_proof.lifts_hi, tr);

        let betas_v = challenge_q32_ext8_vec(tr, b"u32_betn", ULTRA_LIFTS);
        let betas_next: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
        let alpha_b = challenge_k0_polys(tr, b"u32_ab", st.k2);
        let alpha_a = challenge_k0_polys(tr, b"u32_aa", st.k1);
        let alpha_z = challenge_k0_polys(tr, b"u32_az", 1)[0];
        let gamma = challenge_q32_ext8(tr, b"u32_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);

        // Compute `rhs = <alpha_b, Psi(cur_u)> + g2 * <alpha_z, Psi(z_folded)> + g3 * sum_b <betas_next[b], Psi(P_b)>`
        let mut rhs = Q32Ext8::ZERO;
        for row in 0..st.k2 {
            let u_slots = ntt.r64_to_k0_slots(&cur_u.polys[row]);
            for s in 0..R64_SLOTS {
                rhs = rhs.add(alpha_b[row][s].mul(u_slots[s]));
            }
        }
        let mut z_rhs = Q32Ext8::ZERO;
        for s in 0..R64_SLOTS {
            z_rhs = z_rhs.add(alpha_z[s].mul(z_folded_slots[s]));
        }
        rhs = rhs.add(g2.mul(z_rhs));
        let mut lift_sum = Q32Ext8::ZERO;
        for b in 0..ULTRA_LIFTS {
            let ct_n = dot_u32_i64_mod_q32(&eta4_next[b], &st_proof.y_next);
            let ct = if let Some(ew) = &eta4_w_opt {
                q32_add(ct_n, dot_u32_i64_mod_q32(&ew[b], &st_proof.y_w))
            } else {
                ct_n
            };
            let mut p_c = [0u32; R64_SLOT_DEG];
            p_c[0] = ct;
            p_c[1..R64_SLOT_DEG].copy_from_slice(&st_proof.lifts_hi[b]);
            lift_sum = lift_sum.add(betas_next[b].mul(Q32Ext8 { c: p_c }));
        }
        rhs = rhs.add(g3.mul(lift_sum));

        let mu_next = 3 + ((st.next_r_stride * st.next_n_stride).trailing_zeros() as usize);
        let (r_next, final_a, final_claim) =
            verify_deg2_k0(rhs, mu_next, &st_proof.bridge_sc, tr, b"u32_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let bw_pair = bin1_w_opt.as_ref().zip(eta4_w_opt.as_ref());
        let exp_b = eval_ultra_bridge_linear_at(
            ntt,
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta4_next,
            bw_pair,
            &betas_next,
            gamma,
        );
        if exp_b == Q32Ext8::ZERO || final_a.mul(exp_b) != final_claim {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: bridge sumcheck final_b mismatch",
            ));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Final Arbitrary-Arity 1-Tier Flat Leaf (reconstruct u_0, z_0 and verify pre-challenge digests!)
    let ar = params.leaf_arity;
    let lp = params.leaf_polys;
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa || !u.is_canonical() {
            return Err(VerifyError::CommitmentMismatch(
                "ultra: leaf chunk rank or canonicality mismatch",
            ));
        }
    }
    if !proof
        .leaf_chunk_zs
        .iter()
        .all(|p| p.iter().all(|&c| c < Q32_P))
    {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: non-canonical leaf_chunk_zs",
        ));
    }
    let exp_hash =
        leaf_root_hash.ok_or(VerifyError::CommitmentMismatch("ultra: missing leaf hash"))?;
    tr.absorb_bytes(b"u32_lz_hash", &proof.leaf_z_hash);

    let cs_leaf = Challenge64::sample_vec(tr, b"u32_lc", ar.saturating_sub(1));
    // CRIT-3: Strict checked L_inf + L_2 norm bound on `proof.leaf`!
    let leaf_linf = linf_norm_i64(&proof.leaf) as u128;
    if leaf_linf > params.leaf_beta {
        return Err(VerifyError::NormBoundExceeded(
            "ultra: leaf L_inf norm exceeded",
        ));
    }
    let leaf_max_sq =
        params
            .leaf_beta
            .checked_mul(params.leaf_beta)
            .ok_or(VerifyError::NormBoundExceeded(
                "ultra: leaf_beta^2 overflow",
            ))?;
    let leaf_norm_sq = checked_l2_norm_sq_i64(&proof.leaf).ok_or(
        VerifyError::NormBoundExceeded("ultra: leaf L2 norm overflow"),
    )?;
    if leaf_norm_sq > leaf_max_sq {
        return Err(VerifyError::NormBoundExceeded(
            "ultra: leaf L2 norm exceeded",
        ));
    }

    let log_lp = params.leaf_n_stride.trailing_zeros() as usize;
    let log_ar = params.leaf_r_stride.trailing_zeros() as usize;
    let r_col = &cur_r[3..3 + log_lp];
    let (got_u, got_zs) = par_join(
        || params.leaf_a.commit_i64(&proof.leaf),
        || compute_stage_zs_r64(ntt, &proof.leaf, lp, 1, r_col),
    );

    // Reconstruct u_0 = leaf_a * leaf - sum_{j=1}^{ar-1} c_j u_j and verify pre-challenge SHAKE256 digest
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
    if hash_q32_nodes(b"u32_leaf_root", &full_nodes) != exp_hash {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: leaf Ajtai opening / hash mismatch",
        ));
    }

    // Reconstruct z_0 = z_folded - sum_{j=1}^{ar-1} c_j z_j, verify pre-challenge digest & scalar claim
    let mut sum_z = [0u32; R64_D];
    for j in 1..ar {
        challenge64_mac_q32(&cs_leaf[j - 1], &mut sum_z, &proof.leaf_chunk_zs[j - 1]);
    }
    let mut z0 = [0u32; R64_D];
    for c in 0..R64_D {
        z0[c] = q32_sub(got_zs[0][c], sum_z[c]);
    }
    let mut full_zs = Vec::with_capacity(ar);
    full_zs.push(z0);
    full_zs.extend_from_slice(&proof.leaf_chunk_zs);
    if hash_r64_polys(b"u32_leaf_z", &full_zs) != proof.leaf_z_hash {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: leaf Z_j hash / opening mismatch",
        ));
    }

    let eq_slot = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
    let eq_row = build_eq_table_q32_ext8_lsb(&cur_r[3 + log_lp..3 + log_lp + log_ar]);
    let mut z_claim = Q32Ext8::ZERO;
    for j in 0..ar {
        let z_slots = ntt.r64_to_k0_slots(&full_zs[j]);
        let mut z_at_slot = Q32Ext8::ZERO;
        for s in 0..R64_SLOTS {
            z_at_slot = z_at_slot.add(eq_slot[s].mul(z_slots[s]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_slot));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch(
            "ultra: leaf Z_j evaluation mismatch",
        ));
    }

    Ok(())
}
