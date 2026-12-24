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

#![forbid(unsafe_code)]

pub(crate) mod bridge;
mod engine;
pub mod error;
pub(crate) mod flat_ajtai;
pub(crate) mod gadget;
pub(crate) mod params;
pub(crate) mod tail;
pub(crate) mod tree_ajtai;
pub mod wire;

pub use bridge::{ONE_HOT_ABSENT, ONE_HOT_ABSENT_U8, OneHotIndices, SparseOneHotWitness};
pub use engine::{
    FusedAuxOpenItem, FusedAuxSlot, FusedAuxVerifyItem, FusedStage0Plan, KestrelHalfState,
    fused_effective_params, plan_fused_aux_slots, plan_fused_stage0,
};
pub use error::VerifyError;
pub use flat_ajtai::FlatWitness;
pub use gadget::{
    KR_ELL_G, KR_GADGET_BASE, KR_GADGET_BITS, KR_GADGET_HALF, decompose_i32_poly_b8,
    decompose_i32_poly_b16, decompose_i64_b8, decompose_q64_ext_poly_b8, decompose_q64_poly_b8,
    gadget_b8_point_ext2, gadget_b8_point_i32, gadget_b8_point_q64, gadget_b16_point_i32,
    gadget_decompose_q64_b8, linf_norm_i64,
};
pub use params::{
    KestrelCommitState, KestrelCommitment, KestrelParams, KestrelProfile, KestrelProof,
    KestrelStageLayout, KestrelStageParams, KestrelStageProof, KestrelTailKnReset,
    KestrelTailParams, KestrelTailRoundProof, KestrelWireBreakdown, PolyBlock, TailMode,
    min_kappa_q64,
};
pub use tail::{
    Compact32TailParams, Compact32TailProof, Compact32WireBreakdown, CompactTailParams,
    CompactTailProof, CompactTailWireBreakdown, UltraTailParams, UltraTailProof,
    UltraWireBreakdown, core_svp_bits_generic,
};
pub use tree_ajtai::{Q64SisNode, Q64TreeAjtai};

use talon_math::config::{ProverConfig, with_threads};
use talon_math::field::q64::Q64Ext;

/// Commit to a signed integer witness `w` of length `params.m_len`.
pub fn commit(params: &KestrelParams, w: &[i64], cfg: &ProverConfig) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_inner(params, w))
}

/// Commit directly to a signed 32-bit witness `w_i32` (`w_i32.len() == params.m_len / 2`)
/// under balanced 2x16-bit limb-major decomposition without materializing a `Vec<i64>` buffer.
/// Bit-exact with `commit(params, &decompose_i32_poly_b16(w_i32), cfg)`.
pub fn commit_i32_b16(
    params: &KestrelParams,
    w_i32: &[i32],
    cfg: &ProverConfig,
) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_i32_b16_inner(params, w_i32))
}

/// Commit directly to a signed 8-bit witness `w_i8` (`w_i8.len() == params.m_len`) without
/// widening into a `Vec<i64>` buffer. Bit-exact with `commit` on widened `i64`.
pub fn commit_i8(params: &KestrelParams, w_i8: &[i8], cfg: &ProverConfig) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_i8_inner(params, w_i8))
}

/// Commit directly to a compact active-prefix signed 16-bit witness `w_i16`
/// (`w_i16.len() <= params.m_len`, trailing entries implicitly zero) without widening to `i64`.
pub fn commit_i16(params: &KestrelParams, w_i16: &[i16], cfg: &ProverConfig) -> KestrelCommitState {
    with_threads(cfg.threads, || engine::commit_i16_inner(params, w_i16))
}

/// Commit directly to a base-field `F_q` witness prefix `vals` (`vals.len() <= domain_len`,
/// `8 * domain_len == params.m_len`) under balanced base-`2^8` limb-major decomposition without
/// materializing a `Vec<i64>` buffer.
pub fn commit_q64_b8(
    params: &KestrelParams,
    vals: &[u64],
    domain_len: usize,
    cfg: &ProverConfig,
) -> KestrelCommitState {
    with_threads(cfg.threads, || {
        engine::commit_q64_b8_inner(params, vals, domain_len)
    })
}

/// Merge two independently computed half-commitments into the exact single [`KestrelCommitState`]
/// identical to [`commit`] on `[w_left || w_right]`.
pub fn combine_half_states(
    params: &KestrelParams,
    left: KestrelHalfState,
    right: KestrelHalfState,
    cfg: &ProverConfig,
) -> KestrelCommitState {
    with_threads(cfg.threads, || {
        engine::combine_half_states_inner(params, left, right)
    })
}

/// Commit to a streaming [`SparseOneHotWitness`] without materializing a dense `i64` buffer.
pub fn commit_one_hot(
    params: &KestrelParams,
    witness: &SparseOneHotWitness,
    cfg: &ProverConfig,
) -> KestrelCommitState {
    with_threads(cfg.threads, || {
        engine::commit_one_hot_inner(params, witness)
    })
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
    with_threads(cfg.threads, || {
        engine::open_inner(params, state, w, r, claim)
    })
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

/// Open a signed 32-bit witness `w_i32` (`w_i32.len() == params.m_len / 2`) under balanced
/// 2x16-bit limb-major decomposition without materializing a `Vec<i64>` buffer.
pub fn open_i32_b16(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i32: &[i32],
    r: &[Q64Ext],
    claim: Q64Ext,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i32_b16_inner(params, state, w_i32, r, claim)
    })
}

/// Open a signed 32-bit witness `w_i32` under balanced 2x16-bit decomposition with an external
/// 32-byte Fiat-Shamir bridge seed.
pub fn open_i32_b16_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i32: &[i32],
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i32_b16_with_seed_inner(params, state, w_i32, r, claim, Some(seed))
    })
}

/// Open a signed 8-bit witness `w_i8` (`w_i8.len() == params.m_len`) without widening into `Vec<i64>`.
pub fn open_i8(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i8: &[i8],
    r: &[Q64Ext],
    claim: Q64Ext,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i8_inner(params, state, w_i8, r, claim)
    })
}

/// Open a signed 8-bit witness `w_i8` with an external 32-byte Fiat-Shamir bridge seed.
pub fn open_i8_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i8: &[i8],
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i8_with_seed_inner(params, state, w_i8, r, claim, Some(seed))
    })
}

/// Open a compact active-prefix signed 16-bit witness `w_i16` (`w_i16.len() <= params.m_len`)
/// without widening into `Vec<i64>`.
pub fn open_i16(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i16: &[i16],
    r: &[Q64Ext],
    claim: Q64Ext,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i16_inner(params, state, w_i16, r, claim)
    })
}

/// Open a compact active-prefix signed 16-bit witness `w_i16` with an external 32-byte Fiat-Shamir bridge seed.
pub fn open_i16_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w_i16: &[i16],
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_i16_with_seed_inner(params, state, w_i16, r, claim, Some(seed))
    })
}

/// Open a base-field `F_q` witness prefix `vals` (`vals.len() <= domain_len`,
/// `8 * domain_len == params.m_len`) under balanced base-`2^8` limb-major decomposition with an
/// optional 32-byte Fiat-Shamir bridge seed.
pub fn open_q64_b8_with_seed(
    params: &KestrelParams,
    state: &KestrelCommitState,
    vals: &[u64],
    domain_len: usize,
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: Option<&[u8; 32]>,
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_q64_b8_with_seed_inner(params, state, vals, domain_len, r, claim, seed)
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

/// Commit to a prefix of `n_cols` Stage-0 columns directly from a compact [`FlatWitness`] view
/// (`I8`/`I16`/`I64`, zero widening) for symmetric or asymmetric Split-Root composition.
pub fn commit_split_part(
    params: &KestrelParams,
    w_part: FlatWitness<'_>,
    n_cols: usize,
    cfg: &ProverConfig,
) -> KestrelHalfState {
    with_threads(cfg.threads, || {
        engine::commit_split_part_view_inner(params, w_part, n_cols)
    })
}

/// Commit to one half (`params.m_len / 2` scalars) for Split-Root composition.
pub fn commit_half(params: &KestrelParams, w_half: &[i64], cfg: &ProverConfig) -> KestrelHalfState {
    with_threads(cfg.threads, || engine::commit_half_inner(params, w_half))
}

/// Zero-copy Split-Root opener for compact `(left_w, right_w)` views spanning `(0..left_cols)` and
/// `(left_cols..active_m)` with an external 32-byte Fiat-Shamir bridge seed.
#[allow(clippy::too_many_arguments)]
pub fn open_split_view_with_seed(
    params: &KestrelParams,
    left_state: &KestrelHalfState,
    right_state: &KestrelHalfState,
    left_w: FlatWitness<'_>,
    right_w: FlatWitness<'_>,
    left_cols: usize,
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_split_view_with_seed_inner(
            params,
            left_state,
            right_state,
            left_w,
            right_w,
            left_cols,
            r,
            claim,
            Some(seed),
        )
    })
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

/// Open a Split-Root witness `w = [left || right]` with an external 32-byte Fiat-Shamir bridge seed.
pub fn open_split_with_seed(
    params: &KestrelParams,
    left_state: &KestrelHalfState,
    right_state: &KestrelHalfState,
    w_full: &[i64],
    r: &[Q64Ext],
    claim: Q64Ext,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_split_with_seed_inner(
            params,
            left_state,
            right_state,
            w_full,
            r,
            claim,
            Some(seed),
        )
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

/// Verify a symmetric or asymmetric Split-Root opening proof binding `u_left` to `0..left_cols`
/// and `u_right` to `left_cols..active_m`, with an external 32-byte Fiat-Shamir bridge seed.
#[allow(clippy::too_many_arguments)]
pub fn verify_split_prefix_with_seed(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    left_cols: usize,
    r: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_split_prefix_with_seed_inner(
            params,
            u_left,
            u_right,
            left_cols,
            r,
            claim,
            proof,
            Some(seed),
        )
    })
}

/// Verify a Split-Root opening proof bound to an external 32-byte Fiat-Shamir bridge seed.
pub fn verify_split_with_seed(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_split_with_seed_inner(params, u_left, u_right, r, claim, proof, Some(seed))
    })
}

/// Open a primary [`SparseOneHotWitness`] together with auxiliary dense commitments in ONE single
/// shared Kestrel opening proof (packing auxiliaries into Stage 0's unused power-of-2 tail).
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

/// Open a primary [`SparseOneHotWitness`] together with auxiliary dense commitments in one shared
/// Kestrel opening proof, optionally widening Stage 0 via `overflow_next` when auxiliaries exceed
/// Stage 0's free zero-padding.
pub fn open_fused_one_hot_with_seed_ext(
    main_params: &KestrelParams,
    overflow_next: Option<&KestrelParams>,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> KestrelProof {
    with_threads(cfg.threads, || {
        engine::open_fused_one_hot_with_seed_ext_inner(
            main_params,
            overflow_next,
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

/// Verify a fused Stage-0 Kestrel proof with optional Stage-0 widening via `overflow_next`.
pub fn verify_fused_with_seed_ext(
    main_params: &KestrelParams,
    overflow_next: Option<&KestrelParams>,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    seed: &[u8; 32],
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        engine::verify_fused_with_seed_ext_inner(
            main_params,
            overflow_next,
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
            TailMode::Fanned,
            TailMode::Compact36,
            TailMode::Compact32,
            TailMode::Tucked,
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

    #[test]
    fn fused_stage0_overflow_roundtrip_and_forgeries() {
        let seed = [0x77u8; 32];
        let ext_seed = [0x33u8; 32];
        let cfg = ProverConfig::default();

        // Main one-hot witness: 2 columns x 1024 cycles x K=16 -> 2^15 scalars -> m_len = 2^18
        // (padded to exercise Stage-0 overflow when paired with two 2^18 dense aux witnesses).
        let t_len = 1024usize;
        let k_len = 16usize;
        let num_cols = 8usize;
        let main_m_len = 1usize << 18;
        let aux_m_len = 1usize << 18;

        let hot_indices: Vec<Vec<u16>> = (0..num_cols)
            .map(|c| {
                (0..t_len)
                    .map(|t| ((c * 5 + t * 3) % k_len) as u16)
                    .collect()
            })
            .collect();
        let main_witness = SparseOneHotWitness::from_u16(num_cols, t_len, k_len, hot_indices);
        let main_dense = main_witness.to_dense_i64(main_m_len);
        let aux1_w: Vec<i64> = (0..aux_m_len)
            .map(|i| ((i * 7 + 3) % 19) as i64 - 9)
            .collect();
        let aux2_w: Vec<i64> = (0..aux_m_len)
            .map(|i| ((i * 11 + 5) % 23) as i64 - 11)
            .collect();

        let r_main: Vec<Q64Ext> = (0..18)
            .map(|i| Q64Ext {
                c0: (i as u64 + 13) * 1_000_003,
                c1: (i as u64 + 29) * 999_983,
            })
            .collect();
        let r_aux1: Vec<Q64Ext> = (0..18)
            .map(|i| Q64Ext {
                c0: (i as u64 + 37) * 777_773,
                c1: (i as u64 + 41) * 555_557,
            })
            .collect();
        let r_aux2: Vec<Q64Ext> = (0..18)
            .map(|i| Q64Ext {
                c0: (i as u64 + 53) * 333_331,
                c1: (i as u64 + 61) * 111_119,
            })
            .collect();

        let claim_main = eval_mle_i64_q64_lsb(&main_dense, &r_main);
        let claim_aux1 = eval_mle_i64_q64_lsb(&aux1_w, &r_aux1);
        let claim_aux2 = eval_mle_i64_q64_lsb(&aux2_w, &r_aux2);

        for mode in [TailMode::Fanned, TailMode::Tucked] {
            let main_params = KestrelParams::setup_with_tail_mode(
                &seed,
                main_m_len,
                KestrelProfile::Profile160,
                1,
                None,
                mode,
            );
            let aux_params = KestrelParams::setup_with_tail_mode(
                &seed,
                aux_m_len,
                KestrelProfile::Profile160,
                2,
                None,
                mode,
            );
            let plan = plan_fused_stage0(&main_params, &[&aux_params, &aux_params])
                .expect("plan_fused_stage0 must succeed");
            assert!(
                plan.joint_out_polys > main_params.stages[0].layout.out_polys,
                "test must exercise Stage-0 overflow widening (got joint={} vs orig={})",
                plan.joint_out_polys,
                main_params.stages[0].layout.out_polys
            );

            let overflow_next = KestrelParams::setup_with_tail_mode(
                &seed,
                plan.joint_out_polys * 128,
                KestrelProfile::Profile160,
                2,
                None,
                mode,
            );
            let eff_params = fused_effective_params(&main_params, &plan, Some(&overflow_next))
                .expect("fused_effective_params");

            let main_state = commit_one_hot(&main_params, &main_witness, &cfg);
            let aux1_state = commit(&aux_params, &aux1_w, &cfg);
            let aux2_state = commit(&aux_params, &aux2_w, &cfg);

            let proof = open_fused_one_hot_with_seed_ext(
                &main_params,
                Some(&overflow_next),
                &main_state,
                &main_witness,
                &r_main,
                claim_main,
                &[
                    FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux1_state,
                        witness: FlatWitness::I64(&aux1_w),
                        r_query: &r_aux1,
                        claim: claim_aux1,
                    },
                    FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux2_state,
                        witness: FlatWitness::I64(&aux2_w),
                        r_query: &r_aux2,
                        claim: claim_aux2,
                    },
                ],
                &ext_seed,
                &cfg,
            );

            let wire = proof.to_bytes();
            let decoded =
                KestrelProof::from_bytes_fused(&wire, &main_params, &plan, Some(&overflow_next))
                    .unwrap_or_else(|e| panic!("from_bytes_fused failed for {mode:?}: {e:?}"));
            let _ = &eff_params;

            let aux_v = [
                FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux1_state.commitment,
                    r_query: &r_aux1,
                    claim: claim_aux1,
                },
                FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux2_state.commitment,
                    r_query: &r_aux2,
                    claim: claim_aux2,
                },
            ];
            verify_fused_with_seed_ext(
                &main_params,
                Some(&overflow_next),
                &main_state.commitment,
                &r_main,
                claim_main,
                &aux_v,
                &decoded,
                &ext_seed,
                &cfg,
            )
            .unwrap_or_else(|e| panic!("overflow fused verify failed for {mode:?}: {e:?}"));

            // Forgery 1: tampered main claim
            assert!(
                verify_fused_with_seed_ext(
                    &main_params,
                    Some(&overflow_next),
                    &main_state.commitment,
                    &r_main,
                    claim_main.add(Q64Ext::ONE),
                    &aux_v,
                    &decoded,
                    &ext_seed,
                    &cfg,
                )
                .is_err()
            );

            // Forgery 2: tampered aux claim
            let mut bad_aux = aux_v;
            bad_aux[1].claim = claim_aux2.add(Q64Ext::ONE);
            assert!(
                verify_fused_with_seed_ext(
                    &main_params,
                    Some(&overflow_next),
                    &main_state.commitment,
                    &r_main,
                    claim_main,
                    &bad_aux,
                    &decoded,
                    &ext_seed,
                    &cfg,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn compact_stage1_active_and_i16_commit_open_bit_exact() {
        let seed = [0x5Au8; 32];
        let ext_seed = [0xA5u8; 32];
        let m_len = 1usize << 22; // 2^22 -> 2 outer stages in Fanned, 1-2 in Tucked
        let active_sc = 5 * (1usize << 19); // 5/8 active prefix (like Peregrine K-split!)
        let mut w_i16 = vec![0i16; active_sc];
        let mut w_i64 = vec![0i64; m_len];
        for i in 0..active_sc {
            let v = (((i * 37 + 13) % 257) as i64 - 128) as i16;
            w_i16[i] = v;
            w_i64[i] = v as i64;
        }
        let r: Vec<Q64Ext> = (0..22)
            .map(|i| Q64Ext {
                c0: (i as u64 + 19) * 1_000_003,
                c1: (i as u64 + 43) * 999_983,
            })
            .collect();
        let claim = eval_mle_i64_q64_lsb(&w_i64, &r);
        let cfg = ProverConfig::default();

        for mode in [TailMode::Fanned, TailMode::Tucked] {
            let params = KestrelParams::setup_compact_with_active(
                &seed,
                m_len,
                KestrelProfile::Profile160,
                2,
                None,
                mode,
                None,
                Some(active_sc),
            );
            if mode == TailMode::Fanned {
                assert!(params.stages.len() >= 2);
                assert!(
                    params.stages[1].layout.active_m < params.stages[1].layout.m_i,
                    "Stage 1 must propagate active_in_polys shrink!"
                );
            }
            let st_i16 = commit_i16(&params, &w_i16, &cfg);
            let st_i64 = commit(&params, &w_i64, &cfg);
            assert_eq!(
                st_i16.commitment.to_bytes(),
                st_i64.commitment.to_bytes(),
                "commit_i16 must be bit-exact with commit on zero-padded i64 ({mode:?})"
            );
            let proof = open_i16_with_seed(&params, &st_i16, &w_i16, &r, claim, &ext_seed, &cfg);
            let wire = proof.to_bytes();
            let dec = KestrelProof::from_bytes(&wire, &params).expect("wire decode");
            verify_with_seed(
                &params,
                &st_i16.commitment,
                &r,
                claim,
                &dec,
                &ext_seed,
                &cfg,
            )
            .unwrap_or_else(|e| panic!("compact_stage1 verify failed ({mode:?}): {e:?}"));
        }
    }
}
