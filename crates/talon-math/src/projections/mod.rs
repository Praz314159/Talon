//! Unconditional, CLT-free modular Johnson–Lindenstrauss and Kane–Nelson projections.
//!
//! Talon exploits the exact Pareto tradeoff between dense and block-sparse projections:
//! - [`kane_nelson`]: Block-sparse 1-level `KN(32, 32)` and 2-level composed `KN^(2)` projections
//!   (linear-time streaming projection for large witnesses in `Q64`, `Compact36`, and `KestrelBin`).
//! - [`bin1`]: Dense 256-row $\mathrm{Bin}_1$ (`Bin1Proj256`, $S_{\mathrm{proj}} = 2.25\times$) and
//!   2-level composed $\mathrm{Bin}_1^{(2)}$ (`Bin1Proj2Level`, $S_{\mathrm{proj}} = 6\times$)
//!   projections ($4\times$ fewer rows and tighter extraction slack for L1-resident `Compact32` and `Ultra` tails).
//! - [`structured`]: Hierarchical 4-step Structured Kane–Nelson (`StructuredKaneNelson`) and
//!   MSB-first deferred sumcheck state (`DeferredSknState`) for Peregrine.

pub mod bin1;
pub mod kane_nelson;
pub mod structured;
