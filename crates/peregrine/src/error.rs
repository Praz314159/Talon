//! Structured verification errors for `peregrine`.

use core::fmt;
use talon_math::error::WireError;

/// Errors returned by Peregrine proof verification and decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    /// Canonical wire encoding or deserialization error.
    Wire(WireError),
    /// Aggregate proof verification failed.
    VerificationFailed(&'static str),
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
            Self::VerificationFailed(msg) => write!(f, "peregrine verification failed: {msg}"),
        }
    }
}

impl std::error::Error for VerifyError {}
