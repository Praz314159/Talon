//! Kestrel PCS commitment routines (`commit_inner`, `commit_half_inner`, `commit_one_hot_inner`).

use crate::bridge::{
    SparseOneHotWitness, commit_2tier_stage, commit_2tier_stage_half, commit_2tier_stage_one_hot,
};
use crate::params::{KestrelCommitState, KestrelCommitment, KestrelParams};
use crate::tree_ajtai::Q64SisNode;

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
    let mut stage0_t_hat_a = left.stage0_t_hat_a;
    stage0_t_hat_a.extend_from_slice(&right.stage0_t_hat_a);
    let mut stage0_t_hat_b = left.stage0_t_hat_b;
    stage0_t_hat_b.extend_from_slice(&right.stage0_t_hat_b);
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
