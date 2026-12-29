//! Cyclotomic rings and NTT engines:
//! - [`ifma_ntt`]: 50-bit AVX-512IFMA (`vpmadd52`) 128-point negacyclic NTT & deferred MAC.
//! - [`ifma_ntt512`]: 50-bit single-prime AVX-512IFMA 512-point negacyclic NTT (Falcon-512 / FN-DSA-512).
//! - [`ntt`]: Generic small-prime NTT (Falcon-512 / Peregrine).
//! - [`s648`]: 14/15-bit cyclotomic superring $S_{648} = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ binary-LUT + lazy AVX-512/NEON NTT engine.
//! - [`r128`]: Exact dual-prime negacyclic convolution over $R_{128} = \Z\[Y\]/(Y^{128} + 1)$ (re-exported from [`crate::field::q64`]).

pub mod ifma_ntt;
pub mod ifma_ntt512;
pub mod ntt;
pub mod r64_q32;
pub mod r64_q36;
pub mod s648;

/// Exact dual-prime negacyclic $R_{128}$ convolution (`Goldilocks × Solinas-2 ≈ 2^{128}`).
pub mod r128 {
    pub use crate::field::q64::{DualNegacyclicNtt128, R128_D};
}
