//! # `kestrel-pcs`
//!
//! **Kestrel**: Multi-stage linear-time post-quantum lattice polynomial commitment scheme
//! with non-circular modular Kane–Nelson denominator reset over $q = 2^{64} - 59$
//! and $R_q = \Z_q\[Y\]/(Y^{128} + 1)$.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tail::Q32SisNode;
    use talon_math::error::WireError;
    use talon_math::field::q64::eval_mle_i64_q64_lsb;
    use talon_math::ring::r64_q32::Q32_P;
    use talon_math::wire::{ByteReader, ByteWriter};

    #[test]
    fn all_tail_modes_share_identical_commitment_and_verify() {
        let seed = [0x42u8; 32];
        let m_len = 1usize << 18;
        let w: Vec<i64> = (0..m_len).map(|i| ((i * 17 + 3) % 3) as i64 - 1).collect();
        let r: Vec<Q64Ext> = (0..18)
            .map(|i| Q64Ext {
                c0: (i as u64 + 11) * 1_000_003,
                c1: (i as u64 + 29) * 999_983,
            })
            .collect();
        let claim = eval_mle_i64_q64_lsb(&w, &r);
        let cfg = ProverConfig::default();

        let modes = [
            TailMode::Q64,
            TailMode::Compact36,
            TailMode::Compact32,
            TailMode::Ultra,
        ];
        let mut expected_comm_bytes: Option<Vec<u8>> = None;
        for mode in modes {
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m_len,
                KestrelProfile::Profile160,
                1,
                None,
                mode,
            );
            let state = commit(&params, &w, &cfg);
            let comm_bytes = state.commitment.to_bytes();
            match &expected_comm_bytes {
                None => expected_comm_bytes = Some(comm_bytes),
                Some(prev) => assert_eq!(
                    prev, &comm_bytes,
                    "commitment must be byte-identical across all TailModes (mismatch on {mode:?})"
                ),
            }
            let proof = open(&params, &state, &w, &r, claim, &cfg);
            verify(&params, &state.commitment, &r, claim, &proof, &cfg)
                .unwrap_or_else(|e| panic!("verify failed for {mode:?}: {e:?}"));
        }
    }

    #[test]
    fn q32_sis_node_rejects_non_canonical_and_truncated_wire() {
        let mut node = Q32SisNode::zero(1);
        node.polys[0][0] = Q32_P;
        let mut w = ByteWriter::new();
        node.write_to(&mut w);
        let bytes = w.into_bytes();
        let mut r = ByteReader::new(&bytes);
        assert!(matches!(
            Q32SisNode::read_from(&mut r, 1),
            Err(WireError::NonCanonicalFieldElement)
        ));

        let valid = Q32SisNode::zero(1);
        let mut w_valid = ByteWriter::new();
        valid.write_to(&mut w_valid);
        let valid_bytes = w_valid.into_bytes();
        let mut short_r = ByteReader::new(&valid_bytes[..valid_bytes.len() - 1]);
        assert!(matches!(
            Q32SisNode::read_from(&mut short_r, 1),
            Err(WireError::UnexpectedEof)
        ));
    }
}
