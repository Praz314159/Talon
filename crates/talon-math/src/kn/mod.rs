//! Sparse Kane–Nelson Johnson–Lindenstrauss projections:
//! - [`flat`]: Unstructured 1-level `KN(32, 32)` and 2-level composed `O(sqrt(N))`-verifiable projections over $\Z$ and $\F_{q^2}$ (AVX-512 accelerated).
//! - [`structured`]: Structured Kane–Nelson (SKN) projections over Goldilocks and $\F_{12289^{10}}$ (for Peregrine).

pub mod bin1;
pub mod flat;
pub mod structured;
