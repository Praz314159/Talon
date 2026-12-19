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

mod engine;
pub mod error;
pub mod wire;

pub use engine::{
    decompose_i64_b8, gadget_decompose_q64_b8, linf_norm_i64, KestrelCommitState,
    KestrelCommitment, KestrelHalfState, KestrelParams, KestrelProfile, KestrelProof,
    KestrelStageLayout, KestrelStageParams, KestrelStageProof, KestrelTailKnReset,
    KestrelTailParams, KestrelTailRoundProof, KestrelWireBreakdown, PolyBlock, Q64SisNode,
    Q64TreeAjtai, KR_ELL_G, KR_GADGET_BASE, KR_GADGET_BITS, KR_GADGET_HALF,
};
pub use error::VerifyError;

use talon_math::config::{with_threads, ProverConfig};
use talon_math::field::q64::Q64Ext;

/// Commit to a signed integer witness `w` of length `params.m_len`.
pub fn commit(params: &KestrelParams, w: &[i64], cfg: &ProverConfig) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_inner(params, w))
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
