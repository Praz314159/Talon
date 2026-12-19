//! Structured verification errors for `kestrel-pcs`.

use core::fmt;
use talon_math::error::WireError;

/// Errors returned by [`crate::verify`] and [`crate::verify_split`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// Wire encoding or deserialization error.
    Wire(WireError),
    /// Proof structure or query length does not match parameters.
    InvalidDimension(&'static str),
    /// A Kane–Nelson projection or final leaf exceeded its strict Euclidean norm bound.
    NormBoundExceeded(&'static str),
    /// A Fiat–Shamir sumcheck round or consistency equation failed.
    SumcheckFailed(&'static str),
    /// Recomputed commitment root or opening evaluation did not match.
    CommitmentMismatch(&'static str),
}

impl From<WireError> for VerifyError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => write!(f, "wire error: {e}"),
            Self::InvalidDimension(msg) => write!(f, "invalid dimension: {msg}"),
            Self::NormBoundExceeded(msg) => write!(f, "norm bound exceeded: {msg}"),
            Self::SumcheckFailed(msg) => write!(f, "sumcheck verification failed: {msg}"),
            Self::CommitmentMismatch(msg) => write!(f, "commitment/evaluation mismatch: {msg}"),
        }
    }
}

impl std::error::Error for VerifyError {}
