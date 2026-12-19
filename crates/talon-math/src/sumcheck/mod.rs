//! Multilinear sumcheck provers and verifiers:
//! - [`q64`]: Degree-2 sumcheck over Crandall $\F_{q^2}$ (AVX-512 vectorized, re-exported from [`crate::field::q64`]).
//! - [`generic`]: Degree-2 and unified degree-3 sumcheck over small-prime extensions (for Peregrine).

pub mod generic;

/// Degree-2 sumcheck over Crandall $\F_{q^2}$ (`q = 2^{64} - 59`).
pub mod q64 {
    pub use crate::field::q64::{
        build_eq_table_q64_lsb, eval_eq_q64_lsb, prove_deg2_q64_small, verify_deg2_q64,
        SumcheckProofDeg2Q64,
    };
}
