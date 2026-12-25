# Contributing to Talon

Thank you for your interest in contributing to **Talon**, the pure-Rust reference implementation accompanying *Birds of a Feather Fold Together*.

Our core engineering philosophy is **extreme efficiency, never at the cost of security**. Performance PRs that relax a soundness bound, weaken transcript entropy, skip a canonicality check, or introduce non-standard assumptions will not be merged.

---

## Workspace Layout

- `crates/talon-math`: Pure-Rust + SIMD lattice arithmetic (`q_64`, `q_32`, `q_36`, Goldilocks, `S_648`, `F_{2^162}`), CLT-free projections (`KN`, `Bin1`, `StructuredKn`), SHAKE256 transcripts, sumchecks, and canonical wire codecs.
- `crates/kestrel-pcs`: Multi-stage linear-time prime-field $\mathsf{MSIS}$ PCS with byte-identical shared commitments and selectable `Fanned` / `Tucked` opening tails.
- `crates/kestrel-bin`: Streaming binary-field PCS over $`\mathbb{F}_{2^{162}}`$ and split-root $`S_{648}`$.
- `crates/peregrine`: Single-field $`\mathbb{F}_{q_{64}^2}`$ Falcon-512 post-quantum consensus signature aggregation built on `kestrel-pcs`.
- `crates/talon-bench`: Unified CLI reproducing all standalone PCS, binary PCS, and Peregrine benchmarks.

---

## Pull Request & Security Review Requirements

Before opening a PR, please read [`AGENTS.md`](AGENTS.md), [`SECURITY.md`](SECURITY.md), and [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md).

### 1. Cryptographic & Protocol Changes
- **Zero new third-party dependencies** in library crates (`talon-math`, `kestrel-pcs`, `kestrel-bin`, `peregrine`).
- **Standard assumptions only:** Pure flat unstructured $\mathsf{MSIS}$ + ROM (`SHAKE256`); zero CLT/Gaussian JL heuristics.
- **Adversarial tests required:** Any change touching a verifier, transcript, norm check, parameter estimator, or wire codec MUST include targeted adversarial unit tests demonstrating rejection of forged/malformed inputs.
- **Keep `talon-lean` in sync:** Any change to projection constants, extraction factors, or norm-reset bounds must cite the corresponding machine-checked theorem in `talon-lean`.

### 2. SIMD & Kernel Changes
- **Bit-exactness:** Every AVX-512 or NEON kernel MUST include a differential test proving bit-for-bit equality against the portable scalar reference across random inputs, chunk boundaries, and extreme corner cases (`0`, `q - 1`, `i64::MIN`).
- **Worst-case headroom comment:** Document the exact maximum bit width of every deferred or 52-bit IFMA accumulator under worst-case adversarial inputs.
- **No cross-ISA divergence:** Verifiers must produce identical accept/reject decisions across x86\_64 AVX-512, aarch64 NEON, and portable scalar builds.

### 3. Benchmark Reproducibility
- Report exact CPU model, thread count, compiler version, commit SHA, exact serialized wire size (`proof.to_bytes().len()`), and pre-compiled Peak RSS (`/usr/bin/time -v` on the compiled binary, excluding `rustc` memory).

### 4. Local Pre-PR Gate
All commands below MUST pass with zero warnings:

```bash
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace
cargo test --workspace --release
cargo run --release -p talon-bench -- --suite rokoko --max-mu 20
cargo run --release -p talon-bench -- --suite bin --tail tucked --max-mu 20 --packed
cargo run --release -p talon-bench -- --suite peregrine --max-mu 20
```

---

## License

All contributions are dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
