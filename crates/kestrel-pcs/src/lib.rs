//! # `kestrel-pcs`
//!
//! **Kestrel**: Multi-stage linear-time post-quantum lattice polynomial commitment scheme
//! with non-circular modular Kane–Nelson denominator reset over $q = 2^{64} - 59$
//! and $R_q = \Z_q[Y]/(Y^{128} + 1)$.
//!
//! - **Zero FFTs, zero LaBRADOR recursion, zero Gaussian JL heuristics.**
//! - **Linear homomorphism:** [`KestrelCommitment::combine_add`] adds commitments over $R_q^\kappa$.
//! - **Split-root mode:** [`commit_half`] / [`open_split`] / [`verify_split`] bind left and right
//!   witness halves independently under one shared opening proof (used by `kestrel-bin`).
//! - **Canonical wire codecs:** [`KestrelCommitment::to_bytes`] and [`KestrelProof::to_bytes`]
//!   serialize tightly packed, strictly validated proofs.

pub(crate) mod bridge;
mod engine;
pub mod error;
pub(crate) mod gadget;
pub(crate) mod params;
pub(crate) mod tail;
pub(crate) mod tree_ajtai;
pub mod wire;

pub use bridge::SparseOneHotWitness;
pub use engine::{
    plan_fused_aux_slots, FusedAuxOpenItem, FusedAuxSlot, FusedAuxVerifyItem, KestrelHalfState,
};
pub use error::VerifyError;
pub use gadget::{
    decompose_i64_b8, decompose_q64_ext_poly_b8, decompose_q64_poly_b8, gadget_b8_point_ext2,
    gadget_b8_point_q64, gadget_decompose_q64_b8, linf_norm_i64, KR_ELL_G, KR_GADGET_BASE,
    KR_GADGET_BITS, KR_GADGET_HALF,
};
pub use params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProfile, KestrelProof,
    KestrelStageLayout, KestrelStageParams, KestrelStageProof, KestrelTailKnReset,
    KestrelTailParams, KestrelTailRoundProof, KestrelWireBreakdown, PolyBlock, TailMode,
};
pub use tail::{
    Compact32TailParams, Compact32TailProof, Compact32WireBreakdown, CompactTailParams,
    CompactTailProof, CompactTailWireBreakdown, UltraTailParams, UltraTailProof,
    UltraWireBreakdown,
};
pub use tree_ajtai::{Q64SisNode, Q64TreeAjtai};

use talon_math::config::{with_threads, ProverConfig};
use talon_math::field::q64::Q64Ext;

/// Commit to a signed integer witness `w` of length `params.m_len`.
pub fn commit(params: &KestrelParams, w: &[i64], cfg: &ProverConfig) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_inner(params, w))
}

/// Commit to a streaming [`SparseOneHotWitness`] without materializing a dense `i64` buffer.
pub fn commit_one_hot(
    params: &KestrelParams,
    witness: &SparseOneHotWitness,
    cfg: &ProverConfig,
) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_one_hot_inner(params, witness))
}

/// Open a committed witness `w` at multilinear point `r` with claimed value `claim`.
pub fn open(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r: &[Q64Ext],
    claim: Q64Ext,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || engine::open_inner(params, state, w, r, claim))
}

/// Open a committed witness `w` with an external 32-byte Fiat-Shamir bridge seed.
pub fn open_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_with_seed_inner(params, state, w, r, claim, seed)
    })
}

/// Open a streaming [`SparseOneHotWitness`] with an optional 32-byte Fiat-Shamir bridge seed.
pub fn open_one_hot_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    witness: &SparseOneHotWitness,
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: Option<&[u8; 32]>,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_one_hot_with_seed_inner(params, state, witness, r, claim, seed)
    })
}

/// Verify an opening proof against `commitment`, `r`, and `claim`.
pub fn verify(
    params: &KestrelParams,
    commitment: &KestrelCommitment,
    r: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_inner(params, commitment, r, claim, proof)
    })
}

/// Verify an opening proof bound to an external 32-byte Fiat-Shamir bridge seed.
pub fn verify_with_seed(
    params: &KestrelParams,
    commitment: &KestrelCommitment,
    r: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_with_seed_inner(params, commitment, r, claim, proof, seed)
    })
}

/// Commit to one half (`params.m_len / 2` scalars) for Split-Root composition.
pub fn commit_half(
    params: &KestrelParams,
    w_half: &[i64],
    cfg: &ProverConfig,
) -> KestrelHalfState {
    with_threads(cfg.threads, || engine::commit_half_inner(params, w_half))
}

/// Open a Split-Root witness `w = [left || right]` bound by independent roots `(left_state, right_state)`.
pub fn open_split(
    params: &KestrelParams,
    left_state: &KestrelHalfState,
    right_state: &KestrelHalfState,
    w_full: &[i64],
    r: &[Q64Ext],
    claim: Q64Ext,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_split_inner(params, left_state, right_state, w_full, r, claim)
    })
}

/// Verify a Split-Root opening proof against independent roots `(u_left, u_right)`.
pub fn verify_split(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_split_inner(params, u_left, u_right, r, claim, proof)
    })
}

/// Open a primary [`SparseOneHotWitness`] together with auxiliary dense commitments in ONE single
/// shared Kestrel opening proof (packing auxiliaries into Stage 0's unused power-of-2 tail).
#[allow(clippy::too_many_arguments)]
pub fn open_fused_one_hot_with_seed(
    main_params: &KestrelParams,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_fused_one_hot_with_seed_inner(
            main_params,
            main_state,
            main_witness,
            main_r,
            main_claim,
            aux_items,
            seed,
        )
    })
}

/// Verify a fused Stage-0 Kestrel proof binding `main_comm` and all `aux_items` simultaneously.
#[allow(clippy::too_many_arguments)]
pub fn verify_fused_with_seed(
    main_params: &KestrelParams,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_fused_with_seed_inner(
            main_params,
            main_comm,
            main_r,
            main_claim,
            aux_items,
            proof,
            seed,
        )
    })
}
