//! Kestrel PCS commitment routines (`commit_inner`, `commit_half_inner`, `commit_one_hot_inner`).

use crate::bridge::{
    SparseOneHotWitness, commit_2tier_stage, commit_2tier_stage_active_i16,
    commit_2tier_stage_half, commit_2tier_stage_one_hot, commit_2tier_stage_prefix_view,
    commit_2tier_stage_view, commit_t_hat_from_col_nodes,
};
use crate::flat_ajtai::FlatWitness;
use crate::gadget::{KR_ELL_G, decompose_i32_poly_b16};
use crate::params::{KestrelCommitState, KestrelCommitment, KestrelParams};
use crate::tree_ajtai::Q64SisNode;

/// Commit to a witness `w in Z^{m_len}` under `params`.
pub fn commit_inner(params: &KestrelParams, w: &[i64]) -> KestrelCommitState {
    assert_eq!(w.len(), params.m_len);
    if let Some(st0) = params.stages.first() {
        let (root, stage0_col_nodes) = commit_2tier_stage(st0, w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
        }
    } else {
        let root = params.tail.tree.commit_i64(w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes: Vec::new(),
        }
    }
}

/// Half-commitment state for Split-Root `KestrelResetPcs` (left half committed before challenge,
/// right half committed after challenge, opened together in one single shared Kestrel proof!).
pub struct KestrelHalfState {
    pub root: Q64SisNode,
    pub stage0_col_nodes: Vec<Q64SisNode>,
}

/// Commit to a prefix of `n_cols` Stage-0 columns (`n_cols <= active_m`) directly from a compact
/// [`FlatWitness`] view (`I8`/`I16`/`I64`, zero widening) for symmetric or asymmetric Split-Root.
pub fn commit_split_part_view_inner(
    params: &KestrelParams,
    w_part: FlatWitness<'_>,
    n_cols: usize,
) -> KestrelHalfState {
    let st0 = params
        .stages
        .first()
        .expect("split-root requires at least 1 2-tier stage");
    let (root, stage0_col_nodes) = commit_2tier_stage_prefix_view(st0, w_part, n_cols);
    KestrelHalfState {
        root,
        stage0_col_nodes,
    }
}

/// Commit to the left half (`m_len / 2` scalars) of a Split-Root `KestrelResetPcs` witness.
pub fn commit_half_inner(params: &KestrelParams, w_half: &[i64]) -> KestrelHalfState {
    let st0 = params
        .stages
        .first()
        .expect("split-root requires at least 1 2-tier stage");
    let (root, stage0_col_nodes) = commit_2tier_stage_half(st0, w_half);
    KestrelHalfState {
        root,
        stage0_col_nodes,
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
    assert!(
        right.stage0_col_nodes[right_active_m..]
            .iter()
            .all(Q64SisNode::is_zero),
        "combine_half_states: right half has non-zero entries beyond active_m"
    );
    let mut stage0_col_nodes = left.stage0_col_nodes;
    stage0_col_nodes.extend(right.stage0_col_nodes.into_iter().take(right_active_m));
    let root = commit_t_hat_from_col_nodes(st0, &stage0_col_nodes);
    KestrelCommitState {
        commitment: KestrelCommitment { root },
        stage0_col_nodes,
    }
}

/// Commit to a streaming `SparseOneHotWitness` under `params` without materializing a dense `i64` vector.
pub fn commit_one_hot_inner(
    params: &KestrelParams,
    witness: &SparseOneHotWitness,
) -> KestrelCommitState {
    if let Some(st0) = params.stages.first() {
        let (root, stage0_col_nodes) = commit_2tier_stage_one_hot(st0, witness);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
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
        let (root, stage0_col_nodes) = commit_2tier_stage_view(st0, FlatWitness::I32B16(w_i32));
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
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
        let (root, stage0_col_nodes) = commit_2tier_stage_view(st0, FlatWitness::I8(w_i8));
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
        }
    } else {
        let w: Vec<i64> = w_i8.iter().map(|&x| x as i64).collect();
        commit_inner(params, &w)
    }
}

/// Commit directly to a compact active-prefix signed 16-bit witness `w_i16`
/// (`w_i16.len() <= params.m_len`, trailing entries implicitly zero) without widening to `i64`.
pub fn commit_i16_inner(params: &KestrelParams, w_i16: &[i16]) -> KestrelCommitState {
    assert!(
        w_i16.len() <= params.m_len,
        "commit_i16: witness length ({}) exceeds m_len ({})",
        w_i16.len(),
        params.m_len
    );
    if let Some(st0) = params.stages.first() {
        let (root, stage0_col_nodes) = commit_2tier_stage_active_i16(st0, w_i16);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
        }
    } else {
        let mut w = vec![0i64; params.m_len];
        for (dst, &s) in w.iter_mut().zip(w_i16.iter()) {
            *dst = s as i64;
        }
        commit_inner(params, &w)
    }
}

/// Commit directly to a base-field `F_q` witness prefix `vals` (`vals.len() <= domain_len`,
/// `8 * domain_len == params.m_len`) under balanced base-`2^8` limb-major decomposition without
/// materializing a `Vec<i64>` buffer. Bit-exact with `commit_inner` on `decompose_q64_poly_b8`.
pub fn commit_q64_b8_inner(
    params: &KestrelParams,
    vals: &[u64],
    domain_len: usize,
) -> KestrelCommitState {
    assert!(
        vals.len() <= domain_len && KR_ELL_G * domain_len == params.m_len,
        "commit_q64_b8: invalid shape vals.len()={}, domain_len={}, m_len={}",
        vals.len(),
        domain_len,
        params.m_len
    );
    let view = FlatWitness::Q64B8 { vals, domain_len };
    if let Some(st0) = params.stages.first() {
        let (root, stage0_col_nodes) = commit_2tier_stage_view(st0, view);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_col_nodes,
        }
    } else {
        let mut w = vec![0i64; params.m_len];
        view.write_dense_i64_into(&mut w);
        commit_inner(params, &w)
    }
}
