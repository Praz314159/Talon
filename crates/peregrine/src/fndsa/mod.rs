//! Canonical FN-DSA-512 (Falcon v1.2, `fn-dsa 0.3.0`) aggregation layer:
//! - [`codec`]: 897-byte public-key & 666-byte padded-signature parsing, compressed-`s2` decoding,
//!   balanced compressed-encoding digit decomposition, and fused IFMA-512 `s1` + quotient recovery.
//! - [`hash_stream`]: Batched `hpk` / `HashToPoint`, zero-allocation fused verifier `HashToPoint` +
//!   public-key streaming contraction, and parallel statement binding.
//! - [`algebraic`]: End-to-end algebraic Falcon-512 aggregation (`Peregrine::prove_fndsa_alg_bytes`
//!   / `verify_fndsa_alg_bytes`, [`FndsaAlgProof`]).
//! - [`full`]: End-to-end exact compressed-encoding FN-DSA-512 aggregation ([`PeregrineFndsa`],
//!   [`FndsaFullProof`]) proving ring congruence, Euclidean norm, and exact Golomb–Rice
//!   encodability (`|s2_j| <= 2047` and `sum_j floor(|s2_j| / 128) <= 392`) via:
//!   - [`digit_split_sc`]: degree-3 upper-digit factorization sumcheck ([`DigitSplitProof`]),
//!   - [`quartic_range_sc`]: degree-5 quartic digit-range sumcheck ([`QuarticRangeProof`]),
//!   - [`relation_sc`]: degree-3 unified 7-block relation + deferred $\mathrm{Bin}_1^{(2)}$ sumcheck
//!     ([`UnifiedRelationProof`]).

pub mod algebraic;
pub mod codec;
pub mod corpus;
pub mod digit_split_sc;
pub mod full;
pub mod hash_stream;
pub mod quartic_range_sc;
mod range_poly;
pub mod relation_sc;
mod relation_sc_r01;

/// Canonical FN-DSA-512 public-key byte length (`1` header + `896` payload bytes).
pub const FNDSA_PK_BYTES: usize = 897;
/// Canonical FN-DSA-512 public-key header byte (`0x09`).
pub const FNDSA_PK_HEADER: u8 = 0x09;
/// Canonical FN-DSA-512 padded-signature byte length (`1` header + `40` salt + `625` body).
pub const FNDSA_SIG_BYTES: usize = 666;
/// Canonical FN-DSA-512 padded-signature header byte (`0x39`).
pub const FNDSA_SIG_HEADER: u8 = 0x39;
/// Canonical FN-DSA-512 salt length in bytes.
pub const FNDSA_SALT_BYTES: usize = 40;
/// Length of `hpk = SHAKE256(pk_bytes, 64)`.
pub const FNDSA_HPK_BYTES: usize = 64;
/// Canonical compressed `s2` payload byte length (`666 - 1 - 40 = 625`).
pub const FNDSA_SIG_BODY_BYTES: usize = FNDSA_SIG_BYTES - 1 - FNDSA_SALT_BYTES;
/// Largest coefficient magnitude admitted by Falcon-512 compressed encoding.
pub const FNDSA_COMPRESSED_LIMIT: i16 = 2_047;
/// Exact Falcon-512 unary compressed-body bit budget: `8 * 666 - 328 - 9 * 512 = 392`.
pub const FNDSA_UNARY_BUDGET: u64 = 392;

pub use algebraic::{FndsaAlgProof, FndsaProveProfile, FndsaVerifyProfile};
#[cfg(test)]
pub(crate) use codec::recover_s1_and_quotient_i16_gl;
pub use codec::{
    FndsaPublicKeyBytes, FndsaSaltFrame, FndsaSaltMode, FndsaSignatureBytes, center_u16,
    decode_compressed_s2, decompose_s2_fndsa_digits, recover_s1_and_quotient_i16_ifma,
};
pub use corpus::FndsaCorpus;
#[cfg(any(test, feature = "fndsa-corpus"))]
pub use corpus::generate_honest_fndsa512_corpus;
pub use digit_split_sc::DigitSplitProof;
pub use full::{FndsaFullProof, PeregrineFndsa};
pub use hash_stream::{
    absorb_fndsa_statement, hash_to_point_fndsa_batch, hash_to_point_fndsa_one,
    hash_verifying_keys_batch, stream_fndsa_verifier_h2p_and_pk_dot,
};
#[cfg(test)]
pub(crate) use hash_stream::{fast_streaming_fndsa_pk_dot_masked, stream_hash_to_point_fndsa_dot};
pub use quartic_range_sc::QuarticRangeProof;
pub use relation_sc::UnifiedRelationProof;
