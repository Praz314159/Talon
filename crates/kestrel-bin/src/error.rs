//! Structured verification errors for `kestrel-bin`.

use core::fmt;
use kestrel_pcs::VerifyError as Stage2Error;
use talon_math::error::WireError;

/// Errors returned by [`crate::verify`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// Wire encoding or deserialization error.
    Wire(WireError),
    /// Stage-2 Kestrel PCS verification error.
    Stage2(Stage2Error),
    /// Witness, query, or proof dimension mismatch.
    InvalidDimension(&'static str),
    /// Binary partial evaluation `z_1` did not match the claimed MLE value.
    BinaryEvalMismatch,
    /// Kane–Nelson projection exceeded its Euclidean norm bound.
    NormBoundExceeded(&'static str),
    /// Bridge-1 sumcheck failed.
    Bridge1SumcheckFailed(&'static str),
    /// Bridge-1 final linear-form evaluation `final_b` did not match the verifier's recomputed value.
    Bridge1FinalEvalMismatch,
}

impl From<WireError> for VerifyError {
    fn from(err: WireError) -> Self {
        Self::Wire(err)
    }
}

impl From<Stage2Error> for VerifyError {
    fn from(err: Stage2Error) -> Self {
        Self::Stage2(err)
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Wire(e) => write!(f, "wire error: {e}"),
            Self::Stage2(e) => write!(f, "stage-2 kestrel verify error: {e}"),
            Self::InvalidDimension(msg) => write!(f, "invalid dimension: {msg}"),
            Self::BinaryEvalMismatch => write!(f, "binary partial evaluation z1 != claim"),
            Self::NormBoundExceeded(msg) => write!(f, "KN norm bound exceeded: {msg}"),
            Self::Bridge1SumcheckFailed(msg) => write!(f, "bridge-1 sumcheck failed: {msg}"),
            Self::Bridge1FinalEvalMismatch => write!(f, "bridge-1 final linear form mismatch"),
        }
    }
}

impl std::error::Error for VerifyError {}
