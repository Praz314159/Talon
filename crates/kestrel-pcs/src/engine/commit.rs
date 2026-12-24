//! Kestrel PCS commitment routines (`commit_inner`, `commit_half_inner`, `commit_one_hot_inner`).

use crate::bridge::{
    SparseOneHotWitness, commit_2tier_stage, commit_2tier_stage_half, commit_2tier_stage_one_hot,
    commit_2tier_stage_view,
};
use crate::flat_ajtai::FlatWitness;
use crate::gadget::{KR_ELL_G, decompose_i32_poly_b16};
use crate::params::{KestrelCommitState, KestrelCommitment, KestrelParams};
use crate::tree_ajtai::Q64SisNode;
use talon_math::field::q64::R128_D;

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
    let st0 = params
        .stages
        .first()
        .expect("split-root requires at least 1 2-tier stage");
    let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage_half(st0, w_half);
    KestrelHalfState {
        root,
        stage0_t_hat_a,
        stage0_t_hat_b,
    }
}

/// Merge two independently computed half-commitments (`left` for `w[..m_len/2]`, `right` for
/// `w[m_len/2..]`) into the exact single [`KestrelCommitState`] identical to `commit(params, w)`.
pub fn combine_half_states_inner(
    params: &KestrelParams,
    left: KestrelHalfState,
    right: KestrelHalfState,
) -> KestrelCommitState {
    let st0 = params
        .stages
        .first()
        .expect("combine_half_states requires at least 1 2-tier stage");
    let lay0 = &st0.layout;
    let half_m = lay0.m_i / 2;
    assert!(
        lay0.active_m >= half_m,
        "combine_half_states requires Stage-0 active_m >= m_i / 2"
    );
    let right_active_m = lay0.active_m - half_m;
    let right_ta_len = right_active_m * lay0.kappa_a * KR_ELL_G * R128_D;
    let right_tb_len = right_active_m * lay0.kappa_b_pad * KR_ELL_G * R128_D;
    assert!(
        right.stage0_t_hat_a[right_ta_len..].iter().all(|&x| x == 0)
            && right.stage0_t_hat_b[right_tb_len..].iter().all(|&x| x == 0),
        "combine_half_states: right half has non-zero entries beyond active_m"
    );
    let mut stage0_t_hat_a = left.stage0_t_hat_a;
    stage0_t_hat_a.extend_from_slice(&right.stage0_t_hat_a[..right_ta_len]);
    let mut stage0_t_hat_b = left.stage0_t_hat_b;
    stage0_t_hat_b.extend_from_slice(&right.stage0_t_hat_b[..right_tb_len]);
    let mut root = st0.b_tree.commit_i64(&stage0_t_hat_a);
    if let Some(bb) = &st0.b_tree_b {
        root = root.add(&bb.commit_i64(&stage0_t_hat_b));
    }
    KestrelCommitState {
        commitment: KestrelCommitment { root },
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

/// Commit directly to a signed 32-bit witness `w_i32` (`w_i32.len() == params.m_len / 2`) under
/// balanced 2x16-bit limb-major decomposition without materializing a `Vec<i64>` buffer.
/// Bit-exact with `commit_inner(params, &decompose_i32_poly_b16(w_i32))`.
pub fn commit_i32_b16_inner(params: &KestrelParams, w_i32: &[i32]) -> KestrelCommitState {
    assert_eq!(w_i32.len() * 2, params.m_len);
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) =
            commit_2tier_stage_view(st0, FlatWitness::I32B16(w_i32));
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let w = decompose_i32_poly_b16(w_i32);
        commit_inner(params, &w)
    }
}

/// Commit directly to a signed 8-bit witness `w_i8` (`w_i8.len() == params.m_len`) without
/// widening into a `Vec<i64>` buffer. Bit-exact with `commit_inner` on widened `i64`.
pub fn commit_i8_inner(params: &KestrelParams, w_i8: &[i8]) -> KestrelCommitState {
    assert_eq!(w_i8.len(), params.m_len);
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) =
            commit_2tier_stage_view(st0, FlatWitness::I8(w_i8));
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let w: Vec<i64> = w_i8.iter().map(|&x| x as i64).collect();
        commit_inner(params, &w)
    }
}
