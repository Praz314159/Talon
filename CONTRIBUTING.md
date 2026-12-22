# Contributing to Talon

Thank you for your interest in contributing to **Talon**.

## Workspace Layout
- `crates/talon-math`: Pure-Rust + SIMD lattice arithmetic (`q_64`, `q_32`, `q_36`, Goldilocks, `S_648`, `F_{2^162}`), projections (`KN`, `Bin1`, `StructuredKn`), SHAKE256 transcripts, generic sumchecks, and canonical wire codecs.
- `crates/kestrel-pcs`: Multi-stage linear-time prime-field Module-SIS PCS (`TailMode::Fanned` for sub-3 ms verification, `TailMode::Tucked` for `42–49 KiB` Module-SIS-floor proofs, plus ablation tails `Compact36`/`Compact32`).
- `crates/kestrel-bin`: $O(\log M)$-RAM streaming binary-field PCS over $\mathbb{F}_{2^{162}}$ and split-root $S_{648}$.
- `crates/peregrine`: Single-field $\mathbb{F}_{q_{64}^2}$ Falcon-512 signature aggregation (Streaming-PK and Epoch-Registry modes) built directly on `kestrel-pcs`.
- `crates/talon-bench`: Unified CLI reproducing all PCS, binary PCS, and Peregrine benchmarks.

## Standards & Local Checks
See [`AGENTS.md`](AGENTS.md) for the full cryptographic and architectural invariants. Every PR must pass:

1. **Zero compiler, Clippy, and rustdoc warnings:**
   ```bash
   RUSTFLAGS="-D warnings" cargo check --workspace --all-targets
   cargo clippy --workspace --all-targets -- -D warnings
   RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
   ```
2. **Full release test suite (including canonical wire roundtrips, forgery rejection, and SIMD bit-exactness):**
   ```bash
   cargo test --workspace --release
   ```
3. **CLI smoke tests:**
   ```bash
   cargo run --release -p talon-bench -- --suite rokoko --max-mu 20
   cargo run --release -p talon-bench -- --suite bin --tail tucked --max-mu 20 --packed
   cargo run --release -p talon-bench -- --suite peregrine --max-mu 20
   ```
4. **Zero new third-party dependencies** in library crates (`talon-math`, `kestrel-pcs`, `kestrel-bin`, `peregrine`).

## License
All contributions are dual-licensed under MIT or Apache-2.0, at the user's option.
