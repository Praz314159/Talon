//! Architecture-specific SIMD backends (isolated behind runtime feature detection).

#[cfg(target_arch = "aarch64")]
pub mod aarch64_aes;
pub mod avx512;
