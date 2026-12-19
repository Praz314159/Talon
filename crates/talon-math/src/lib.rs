//! # `talon-math`
//!
//! SIMD-accelerated lattice-ZK math engine in pure zero-dependency Rust:
//! - **Fields ([`field`]):** Crandall $q = 2^{64} - 59$ (`Q64`, $\F_{q^2}$), Goldilocks, $\F_{12289^{10}}$, and binary $\F_{2^{162}}$.
//! - **Rings & NTTs ([`ring`]):** 14/15-bit binary-LUT $S_{648}$ cyclotomic NTT (AVX-512BW + NEON),
//!   exact dual-prime negacyclic $R_{128}$ convolution (`Goldilocks × Solinas-2`), and Falcon-512 NTTs.
//! - **Kane–Nelson JL Projections ([`kn`]):** 1-level flat & 2-level composed `KN(32, 32)` (AVX-512 `vpgatherqq`) and SKN.
//! - **Sumcheck ([`sumcheck`]):** Vectorized degree-2 $\F_{q^2}$ sumcheck and unified degree-3 sumcheck.
//! - **Wire & Transcript ([`wire`], [`transcript`]):** Canonical bit-packed binary codecs and FIPS-202 SHAKE256 Fiat–Shamir.

pub mod arch;
pub mod config;
pub mod error;
pub mod field;
pub mod kn;
pub mod ring;
pub mod sumcheck;
pub mod transcript;
pub mod wire;
