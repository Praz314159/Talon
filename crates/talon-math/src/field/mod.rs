//! Finite fields used across Talon:
//! - [`q64`]: 64-bit Crandall prime $q = 2^{64} - 59$, quadratic extension $\F_{q^2}$, and Solinas-2 $P_2 = 2^{64} - 2^{34} + 1$.
//! - [`goldilocks`]: Goldilocks prime $p_{\mathrm{GL}} = 2^{64} - 2^{32} + 1$, $\F_{p_{\mathrm{GL}}^2}$, and 2048-point Goldilocks NTT.
//! - [`ext_field`]: Small-prime degree-10 extension $\F_{12289^{10}}$ (for Falcon-512 / Peregrine).
//! - [`f2_162`]: Binary extension field $\F_{2^{162}} = \F_2\[X\]/(X^{162} + X^{81} + 1)$ (for Kestrel-Bin).

pub mod ext_field;
pub mod f2_162;
pub mod goldilocks;
pub mod q64;
