# Talon Engineering & Adversarial Security Guardrails (`AGENTS.md`)

This repository is the reference Rust implementation accompanying *Birds of a Feather Fold Together*. Our goal is **extreme efficiency, never at the cost of cryptographic security**. Every optimization, refactor, and protocol change—whether authored by a human or an AI agent—must uphold every invariant below without exception.

---

## 1. Non-Negotiable Cryptographic & Soundness Invariants

Never relax or defer any of these invariants to chase benchmark speed:

1. **Pure standard assumptions only (zero Tree-vSIS, zero heuristics):**
   - All commitment matrices across `kestrel-pcs` (all outer stages and all tails), `kestrel-bin`, and `peregrine` MUST use flat unstructured $\mathsf{MSIS}$ + ROM (`SHAKE256`). Do not introduce or re-introduce Tree-Ajtai / Matrix-vSIS assumptions.
   - Zero CLT or Gaussian Johnson–Lindenstrauss heuristics: every norm projection (`Kn32x32`, `Kn2Level`, `Bin1Proj256`, `Bin1Proj2Level`, `StructuredKn`) MUST use exact non-asymptotic bounds matching `talon-lean` and the manuscript.
2. **Full 256-bit Fiat–Shamir challenge entropy:**
   - Every verifier challenge (field elements, challenge vectors, folding polynomials, batching weights, lift matrices, and projection seeds) MUST be squeezed from a 256-bit cryptographic XOF (`Shake256`, e.g., `Transcript::fork_squeeze`).
   - **FORBIDDEN:** Deriving any cryptographic challenge or projection matrix from a 64-bit PRNG (`FastPrng` / SplitMix64).
3. **Strict commit-before-challenge ordering & complete transcript binding:**
   - Every prover object referenced in a folding, sumcheck, or algebraic identity—including commitments $`\mathbf{u}_i`$, column-evaluation commitments $`\mathbf{u}_{z,i}`$ (or clear $`Z_i`$), projections $`\mathbf{y}_i`$, nonces, lift hints, query points, and claims—MUST be absorbed into the transcript **strictly before** sampling any challenge that depends on or folds it.
   - Transcript initialization MUST absorb a canonical 32-byte `params_digest` binding CRS seed, security profile, tail mode, and dimensions, plus any external bridge seed.
4. **Overflow-proof & wraparound-proof norm checks:**
   - Every $\ell_2$ norm accumulation MUST use checked arithmetic (`checked_add`, `checked_mul`) returning `Option<u128>` and rejecting on `None`—**NEVER** wrapping `+=` on `u128` or `.saturating_mul` on a verifier threshold `max_sq`.
   - Every wire-supplied integer vector (`y`, `leaf`, quotients `q_quot`, parity lifts `s_lift`) MUST pass an explicit $\ell_\infty$ bound check before arithmetic or modular checks.
   - Every integer identity checked modulo $q$ (quotients, parity lifts, four-squares norm sums, limb bridges) MUST enforce an unconditional `assert!` (never `debug_assert!`) guaranteeing strictly zero wraparound over $\mathbb{Z}$.
5. **Honest, complete extracted-norm Core-SVP accounting:**
   - Every `core_svp_bits()` estimator MUST account for **every** extraction factor: rewinding challenge-difference factors ($2T$ / $8T$), projection extraction slack (including any union-bound penalty for bounded resampling nonces `<= BIN1_MAX_NONCE`), and gadget reconstruction factors ($\sqrt{\sum_\ell b^{2\ell}}$) unless a direct linear projection bounds the reconstructed vector itself.
   - Never size an Ajtai rank $\kappa$ using an *honest* sub-vector norm (`beta_t`) when the verifier only enforces a larger *packed* norm (`beta_next`).
   - `core_svp_bits_generic` MUST return `(0.0, 0.0)` whenever `log2_beta >= log2_q` (trivial MSIS vector $`(q, 0, \dots, 0)`$).
6. **Zero-malleability canonical wire codecs:**
   - Every commitment and proof type MUST implement strict `to_bytes()` / `from_bytes()` checking `< q` canonical limbs, exact lengths, minimal bit widths / optimal Golomb–Rice parameters, bounded unary runs (DoS protection), zero padding bits, and `ByteReader::finish()` trailing-byte rejection.
   - All reported proof sizes MUST be exact `to_bytes().len()`.
7. **Zero third-party dependencies in library crates & shared commitments:**
   - `talon-math`, `kestrel-pcs`, `kestrel-bin`, and `peregrine` MUST depend only on Rust `std` and workspace crates (zero external C/asm or crates.io dependencies).
   - All `TailMode` variants MUST share byte-identical `KestrelCommitment` roots for identical `(seed, profile, m_len, witness)`.

---

## 2. Mandatory Adversarial Self-Audit (Every Protocol / Verifier / Optimization PR)

Before considering any protocol, verifier, codec, or SIMD optimization change complete, **actively try to break your own verifier**:

1. **Zero-commitment forgery test:** Given `comm = commit(0)`, can an adversary choose fake witness/evaluations/quotients/lifts after seeing a challenge to pass `verify` for an arbitrary fake claim?
2. **Integer overflow & wraparound test:** What happens if a wire proof feeds `i64::MIN`, `i64::MAX`, `1i64 << 62`, `u64::MAX`, `q`, or `q - 1` into every norm check, sumcheck, quotient, lift, and SIMD accumulator?
3. **Challenge & nonce grinding test:** How many bits of entropy seed every challenge? Can a prover grind a nonce, padding byte, or free field to bias a challenge or projection beyond the union-bound budget?
4. **Extraction-vs-verifier gap check:** Does the verifier actually enforce EVERY bound assumed by the security proof and `core_svp_bits()` (including gadget reconstruction, sub-vector norms, split-root right halves, and edge sizes like `stages.is_empty()` or `num_vars <= 8`)?
5. **Cross-ISA consensus check:** Could valid or malformed inputs produce different verifier accept/reject outcomes on x86\_64 AVX-512 vs. aarch64 NEON vs. portable scalar?
6. **Mandatory forgery regression tests:** Every soundness fix and every new verifier check MUST ship with a unit test that constructs an adversarial forgery (not just a random 1-bit flip) and asserts `Err(VerifyError::...)`.

See [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) for the live tracker of audited findings and required regression tests.

---

## 3. SIMD & Cross-Architecture Engineering Rules

- **Mandatory scalar-vs-SIMD bit-exactness tests:** Every AVX-512 (`talon-math/src/arch/avx512/`) or NEON kernel MUST have an automated unit test asserting bit-for-bit equality against the scalar reference across random inputs, chunk boundaries, `0`, `q - 1`, `i64::MIN`, and rejection-sampling hits.
- **Explicit worst-case headroom proofs:** Every deferred, lazy-Barrett, or 52-bit IFMA accumulator MUST carry an inline comment proving the exact worst-case bit width under maximum adversarial inputs (not just honest inputs).
- **Runtime feature detection & zero `unsafe` in protocol crates:** Isolate all `unsafe` AVX-512/NEON intrinsics inside `talon-math` behind zero-cost runtime capability tokens (`Avx512Q64Token`, `Avx512IfmaToken`, `Avx512BwToken`), and enforce `#![forbid(unsafe_code)]` across `kestrel-pcs`, `kestrel-bin`, `peregrine`, and `talon-bench`.
- **Dual-ISA CI discipline:** When editing `#[cfg(target_arch = "x86_64")]` code on ARM/macOS, verify Rust 2024 `unsafe` rules and strict Clippy lints under x86\_64 AVX-512 flags (`-C target-feature=+avx512f,+avx512dq,+avx512ifma,+avx512vl,+avx512bw -D warnings`).

---

## 4. Code Organization & Hygiene

- **Acyclic 5-crate workspace:** `talon-math` $\to$ `kestrel-pcs` $\to$ `{kestrel-bin, peregrine}` $\to$ `talon-bench`. Never invert dependencies or duplicate math/PCS primitives.
- **Modular decomposition:** Keep files focused by role (`params`, `commit`, `open`, `verify`, `wire`, `piop`, `statement`, `tests`); avoid monolithic 1,500+ line files.
- **Pure library APIs:** No hidden environment variables or `stderr`/`stdout` prints inside library crates. Thread counts flow via `ProverConfig`, errors via structured `VerifyError`/`WireError`, and profiling via structured `*Profile` structs.
- **No dead/superseded protocol versions:** Delete retired designs cleanly (git history preserves them) rather than carrying parallel legacy branches.

---

## 5. Pre-Commit Verification Gate

Every commit or PR MUST pass ALL of the following with zero warnings:

```bash
cargo fmt --all -- --check
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo test --workspace                 # debug mode: catches integer overflow panics!
cargo test --workspace --release       # release mode: full e2e + forgery + SIMD suite
cargo run --release -p talon-bench -- --suite rokoko --max-mu 20
cargo run --release -p talon-bench -- --suite bin --tail tucked --max-mu 20 --packed
cargo run --release -p talon-bench -- --suite peregrine --max-mu 20
```
