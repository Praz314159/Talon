//! Structured error types for wire codecs and algebraic operations.

use core::fmt;

/// Errors returned while decoding canonical binary wire representations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WireError {
    /// Input buffer ended before the expected field could be read.
    UnexpectedEof,
    /// Unconsumed trailing bytes remained after decoding a complete message.
    TrailingBytes(usize),
    /// Invalid or unsupported format tag / version byte.
    InvalidTag(u8),
    /// Decoded vector length did not match the expected protocol dimension.
    LengthMismatch { expected: usize, got: usize },
    /// A packed integer bit-width was outside `1..=64`.
    InvalidBitWidth(u8),
    /// A decoded field element was not canonical (`>= p`).
    NonCanonicalFieldElement,
    /// Padding bits in a bit-packed stream were non-zero.
    NonZeroPadding,
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnexpectedEof => write!(f, "unexpected end of wire buffer"),
            Self::TrailingBytes(n) => write!(f, "unexpected {n} trailing byte(s) in wire buffer"),
            Self::InvalidTag(t) => write!(f, "invalid wire format tag 0x{t:02x}"),
            Self::LengthMismatch { expected, got } => {
                write!(f, "wire length mismatch: expected {expected}, got {got}")
            }
            Self::InvalidBitWidth(b) => write!(f, "invalid packed integer bit-width {b}"),
            Self::NonCanonicalFieldElement => {
                write!(f, "non-canonical field element in wire encoding")
            }
            Self::NonZeroPadding => write!(f, "non-zero padding bits in packed wire encoding"),
        }
    }
}

impl std::error::Error for WireError {}
