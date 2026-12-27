//! # `talon-math`
//!
//! SIMD-accelerated lattice-ZK math engine in pure zero-dependency Rust:
//! - **Fields ([`field`]):** Crandall $q = 2^{64} - 59$ (`Q64`, $\F_{q^2}$), Goldilocks, $\F_{12289^{10}}$, and binary $\F_{2^{162}}$.
//! - **Rings & NTTs ([`ring`]):** 14/15-bit binary-LUT $S_{648}$ cyclotomic NTT (AVX-512BW + NEON),
//!   exact dual-prime negacyclic $R_{128}$ convolution (`Goldilocks × Solinas-2`), and Falcon-512 NTTs.
//! - **Random Projections ([`projections`]):** CLT-free block-sparse Kane–Nelson (`kane_nelson`), dense 256-row & 2-level $\mathrm{Bin}_1$ JL (`bin1`), and hierarchical SKN (`structured`).
//! - **Sumcheck ([`sumcheck`]):** Vectorized degree-2 $\F_{q^2}$ sumcheck and unified degree-3 sumcheck.
//! - **Wire & Transcript ([`wire`], [`transcript`]):** Canonical bit-packed binary codecs and FIPS-202 SHAKE256 Fiat–Shamir.

pub mod aes128;
pub mod aes256;
pub mod arch;
pub mod config;
pub mod error;
pub mod field;
pub mod projections;
pub mod ring;
pub mod sumcheck;
pub mod transcript;
pub mod wire;
