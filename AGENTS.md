# Talon Engineering & Cryptographic Guardrails (`AGENTS.md`)

This repository is the reference Rust implementation accompanying *Birds of a Feather Fold Together*. Every change must preserve its cryptographic soundness, zero-dependency auditability, and production-grade Rust engineering standards.

## 1. Non-Negotiable Cryptographic Invariants
- **Zero third-party dependencies in library crates:** `talon-math`, `kestrel-pcs`, `kestrel-bin`, and `peregrine` MUST depend only on Rust `std` and workspace crates. No external C/asm or crates.io dependencies.
- **Zero CLT / Gaussian JL heuristics:** Every norm-extraction bound (`KnProjection`, `Kn2Level`, `Bin1Proj256`, `Bin1Proj2Level`, `StructuredKn`) MUST use exact non-asymptotic extraction constants matching `talon-lean` and the manuscript. Never relax resampling or Core-SVP security floors (`P160` $\ge 128\text{b}$ PQ for tucked/headline profiles, `P192` $\ge 145\text{b}$ PQ).
- **Exact canonical wire codecs:** Every commitment and proof type MUST implement `to_bytes()` and `from_bytes()` enforcing canonical `< p` field checks, exact length checks, zero-padding checks, and trailing-byte rejection (`ByteReader::finish()`). All reported proof sizes are exact `to_bytes().len()`.
- **Byte-identical commitments across tails:** All `TailMode` variants (`Fanned`, `Tucked`, and ablation tails `Compact36`, `Compact32`) MUST produce byte-identical `KestrelCommitment` roots for the same `(seed, profile, m_len, witness)`.

## 2. SIMD & Cross-Architecture Correctness
- **Mandatory scalar-vs-SIMD bit-exactness tests:** Every AVX-512 (`talon-math/src/arch/avx512/`) or NEON kernel MUST have an automated unit test asserting bit-for-bit equality against the portable scalar reference across random and edge-case inputs.
- **Runtime feature detection:** Never emit unconditional AVX-512 instructions outside `#[cfg(target_arch = "x86_64")]` gated by runtime feature checks (`has_avx512_q64()`, `has_avx512_ifma()`, `has_avx512bw()`).
- **Test both architectures:** When editing `#[cfg(target_arch = "x86_64")]` code on macOS/ARM, ensure Rust 2024 `unsafe` rules and Clippy lints (`collapsible_if`, `manual_div_ceil`, `#[inline]` on `#[target_feature]`) pass under x86_64 CI (`-C target-feature=+avx512f,+avx512dq,+avx512ifma,+avx512vl,+avx512bw -D warnings`).

## 3. Code Organization & Hygiene
- **Acyclic 5-crate workspace:** `talon-math` → `kestrel-pcs` → `{kestrel-bin, peregrine}` → `talon-bench`. Never invert crate dependencies or duplicate PCS/math code across crates.
- **Keep modules focused and decomposed:** Avoid monolithic 1,500+ line files. Split distinct protocol roles cleanly (`params`, `commit`, `open`, `verify`, `wire`, `piop`, `statement`, `tests`).
- **Pure library APIs:** No hidden environment variables or `stderr`/`stdout` prints inside library crates. Thread counts flow explicitly via `ProverConfig`, errors via structured `VerifyError` / `WireError`, and profiling via structured `*Profile` structs.
- **No dead/legacy versions:** Promote winning architectures directly and delete superseded protocol versions instead of keeping parallel v4/v5 implementations.

## 4. Pre-Commit Verification Gate
Before committing or pushing, ALL of the following MUST pass with zero warnings:
```bash
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace --release
cargo run --release -p talon-bench -- --suite rokoko --max-mu 20
cargo run --release -p talon-bench -- --suite peregrine --max-mu 20
```
