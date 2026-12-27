# Security Policy & Audit Log

## Research Software Status

**Talon** is open-source cryptographic research software accompanying *Birds of a Feather Fold Together*. It has **not** yet undergone an independent third-party security audit and **must not be used in production** to protect real funds or consensus-critical systems.

Because Talon is open-source research software, we handle security and soundness findings **transparently in the open**. This document covers how to report a finding, our cryptographic assumptions and formal-verification boundary, our standardized audit logging lifecycle, and the full ledger of all internal audit findings (23/23 `Verified` in Audit v1; 5/5 `Fixed` in Audit v2).

---

## Reporting a Security or Soundness Finding

If you discover a cryptographic soundness bug, forgery vector, parameter-sizing error, cross-ISA consensus split, arithmetic overflow, or canonical wire-parsing vulnerability:

1. **Open a public GitHub Issue** using the **[Security / Soundness Finding](.github/ISSUE_TEMPLATE/security_finding.yml)** form (`[Security]: <short title>`, label `security`).
2. Fill out the structured fields so the finding can be reproduced and logged cleanly:
   - **Proposed Severity:** `Critical`, `High`, `Medium`, or `Low` (see [Severity Scale](#severity-scale)).
   - **Affected Component(s):** crate(s), adapter(s), `talon-lean` module, or paper section.
   - **Commit SHA & Location:** exact commit hash, file path(s), and line numbers.
   - **Vulnerability & Exploit Vector:** root cause and concrete attack or invariant bypass.
   - **Minimal Proof of Concept / Reproduction:** failing unit test, minimal Rust snippet, forged payload, or exact commands (note CPU architecture if SIMD-specific).
   - **Expected vs. Observed Behavior:** what the verifier or estimator should reject vs. what it currently accepts.
   - **Suggested Remediation *(optional)*:** proposed fix or Lean/paper adjustment.

---

## Cryptographic Assumptions & Verification Boundary

- **Assumptions:** Standard flat unstructured Module-SIS ($`\mathsf{MSIS}`$) in the Random Oracle Model (`SHAKE256`, with outer flat $`R_q`$ matrix tiles expanded via `SHAKE256`-keyed FIPS-197 `AES-128-CTR` and `Bin1Proj256` / `Kn32x32` projection masks expanded via `SHAKE256`-keyed FIPS-197 `AES-256-CTR`), with zero central-limit / Gaussian Johnson–Lindenstrauss heuristics and zero proximity-gap conjectures.
- **Concrete security & Fiat–Shamir boundary:** `Profile128` targets $`\ge 128\text{b}`$ classical / $`\ge 116\text{b}`$ PQ Core-SVP Module-SIS security, while `Profile160` targets $`\ge 141\text{b}`$ classical / $`\ge 128\text{b}`$ PQ Core-SVP (recommended for full 128-bit PQ lattice security). Sumcheck challenges in `kestrel-pcs` are drawn from the quadratic extension $`\mathbb{F}_{q_{64}^2}`$ ($`|\mathbb{F}_{q_{64}^2}| \approx 2^{128}`$), giving interactive soundness error $`\approx d\mu / 2^{128}`$ ($`\approx 2^{-122}`$ at $`\mu = 28`$, before $`Q`$-query Fiat–Shamir loss). All projection masks (`Bin1Proj256`, `Bin1Proj2Level`, `Kn32x32`, `Kn2Level`) expand full 256-bit `SHAKE256` seeds via hardware-accelerated FIPS-197 `AES-256-CTR` (`MED-8 Fixed`).
- **Formal verification:** The modular projection foundation (dense $`\mathrm{Bin}_1`$, composed $`\mathrm{Bin}_1^{(2)}`$, flat and Kronecker-composed Kane–Nelson, 128-nonce resampling union bounds, dense $`\ell_\infty`$ impossibility, RoKoko Conjecture 1) and the Double AM–GM linear-$`\mathsf{MSIS}`$ proof-size floor are mechanized in Lean 4 with zero `sorry`s and zero custom axioms in [`talon-lean`](https://github.com/Praz314159/talon-lean) (`Talon/`).
- **Testing boundary:** Interactive reductions, ring/SIMD arithmetic, and canonical wire codecs are covered by differential scalar-vs-SIMD tests, NIST FIPS-197/202 vectors, and adversarial tamper/forgery tests across all crates (`#![forbid(unsafe_code)]` enforced in all protocol and CLI crates). Mechanizing the complete interactive Kestrel reduction and Rust equivalence remains ongoing work.

---

## Audit Logging Standard & Lifecycle

All internal audit findings and confirmed external GitHub Issues are logged below under a uniform schema so anyone inspecting the repository can verify what was found, how it was fixed, and which test prevents regression.

### Finding IDs
- **Internal audit campaigns:** `CRIT-N`, `HIGH-N`, `MED-N`, `LOW-N` (sequential within severity).
- **External reports:** `EXT-YYYY-NNN` (assigned upon confirmation of a GitHub Issue filed via [`.github/ISSUE_TEMPLATE/security_finding.yml`](.github/ISSUE_TEMPLATE/security_finding.yml), linking the issue and crediting the reporter).

### Severity Scale
| Severity | Definition |
| :--- | :--- |
| **Critical** | Direct soundness break, practical or sub-claimed-security proof forgery, or arithmetic wraparound bypassing verification. |
| **High** | Material erosion of concrete Core-SVP / extraction security below target bits, non-standard assumption leakage, cross-ISA consensus split, or verifier skip on valid-shape inputs. |
| **Medium** | Defense-in-depth weakness, non-canonical wire malleability / DoS vector, missing transcript domain separation, or unchecked panic/truncation boundary. |
| **Low** | Edge-case arithmetic bug, negligible entropy bias, incomplete in-memory defensive validation, or documentation/adapter hygiene issue. |

### Status Lifecycle
Every finding carries an explicit status tag and advances only when its exit criteria are satisfied:

| Status | Meaning & Exit Criteria |
| :--- | :--- |
| **`Open`** | Confirmed issue logged with affected components and impact; no patch merged yet. |
| **`In Progress`** | Remediation PR under active implementation and review (referencing the finding ID). |
| **`Fixed`** | Patch merged to `main`; awaiting cross-ISA verification, adversarial regression test confirmation, or formal/spec sync. |
| **`Verified`** | Patch merged (commit SHA cited), adversarial regression test passing in debug & release on ARM64 NEON and x86\_64 AVX-512, and any affected Lean theorems (`talon-lean`) or manuscript statements updated. |

### Standardized Entry Fields
Each detailed Critical/High entry records: **Status**, **Affected Components**, **Vulnerability / Issue**, **Resolution**, **Fix Commit(s)**, and **Verification**. Medium and Low findings record the same fields in the structured table below.

---

## Internal Security Audit v2 (5 / 5 Fixed)

| Field | Value |
| :--- | :--- |
| **Audit Campaign** | Internal Adversarial Audit v2 (determinism, parameter sizing, and transcript-binding review) |
| **Audit & Remediation Window** | 2026-12-26 – 2026-12-27 |
| **Branch / Verification** | `audit-v2-kestrel-fixes` + `feat/aes256-ctr-prg` — workspace tests green in debug & release on ARM64 NEON (`fmt`, `check -D warnings`, `clippy -D warnings`); awaiting x86\_64 AVX-512 CI verification before promoting `Fixed` $`\to`$ `Verified` |
| **Scope** | `talon-math`, `kestrel-pcs` |
| **Status** | **5 / 5 `Fixed` (`HIGH-7`, `HIGH-8`, `MED-7`, `MED-8`, `LOW-7`) — 0 Open** |

### Summary Ledger

| ID | Severity | Status | Component(s) | Summary |
| :--- | :---: | :---: | :--- | :--- |
| [`HIGH-7`](#high-7-silent-minkappa-rank-clamp-on-outer-commitments) | High | `Fixed` | `kestrel-pcs` (`params.rs`) | Remove silent `.min(kappa)` clamp on outer commitments $`\mathbf{B}_0`$ / $`\mathbf{B}_i`$ |
| [`HIGH-8`](#high-8-floating-point-libm-challenge-filters-53-bit-cdf-and-uncapped-draws) | High | `Fixed` | `talon-math` (`q64/challenge.rs`, `r64_q36/challenge.rs`, `arch/avx512/q64.rs`) | Certified fixed-point integer trig tables + `u64` norm enclosures, exact `U192` $`B_{72}`$ sampling, and `MAX_DRAWS = 2048` cap |
| `MED-7` | Medium | `Fixed` | `kestrel-pcs` (`params.rs`) | Bind all per-stage parameters of `compact32_tail` and `compact_tail` in `KestrelParams::params_digest()` |
| `MED-8` | Medium | `Fixed` | `talon-math` (`aes256.rs`, `projections/{bin1,kane_nelson}.rs`, `arch/{aarch64_aes,avx512/}`) | Replace non-cryptographic `SplitMix64` PRG inside `Bin1Proj256` and `Kn32x32` mask expansion with zero-dependency hardware-accelerated FIPS-197 `AES-256-CTR` (VAES-512 / AES-NI / ARMv8 Crypto / scalar) |
| `LOW-7` | Low | `Fixed` | `talon-math` (`projections/bin1/two_level.rs`) | Fix stale `extraction_factor = 12` module doc comment to `extraction_factor = 6` matching `talon-lean` |

### Detailed Audit v2 Findings

#### HIGH-7: Silent `.min(kappa)` Rank Clamp on Outer Commitments
- **Status:** `Fixed` *(ARM64 debug & release verified; pending x86\_64 AVX-512 CI & merge to `main`)*
- **Affected Components:** `crates/kestrel-pcs/src/params.rs` (`KestrelParams::setup_inner`).
- **Issue:** When auto-sizing the outer commitment matrix rank $`\kappa`$ for $`\mathbf{B}_0`$ and $`\mathbf{B}_i`$ (`i >= 1`), `setup_inner` clamped `layout.kappa` with `.min(profile.kappa())`. At large witness sizes ($`M \ge 2^{30}`$) or large `stage1_kn_beta` overrides, `min_kappa_q64_from` or `layout.kappa_z` could legitimately require $`\kappa \gt \text{profile.kappa()}`$, and the silent clamp pushed `core_svp_bits()` below the target Core-SVP floor.
- **Resolution:** Removed `.min(kappa)` on both Stage-0 and Stage-`i >= 1` rank assignments so `layout.kappa` matches the exact Core-SVP auto-sized rank; verified all prover, verifier, fused-Stage-0, and wire codecs already size dynamically via `layout.kappa` / `params.commit_kappa()`.
- **Verification:** `test_audit_v2_high7_rank_and_med7_params_digest` (exercises `commit_kappa() > profile.kappa()` end-to-end through commit, open, wire roundtrip, and verify at $`M = 2^{18}`$ with large `stage1_kn_beta`, plus $`M = 2^{30}`$ Core-SVP checks).

#### HIGH-8: Floating-Point `libm` Challenge Filters, 53-Bit CDF, and Uncapped Draws
- **Status:** `Fixed` *(ARM64 debug & release verified; AVX-512F kernel statically audited + differential test added, pending x86\_64 CI & merge to `main`)*
- **Affected Components:** `crates/talon-math/src/field/q64/challenge.rs`, `crates/talon-math/src/ring/r64_q36/challenge.rs`, `crates/talon-math/src/arch/avx512/q64.rs`.
- **Issue:** Three cross-platform determinism and precision issues affected `Challenge128` and `Challenge64`:
  1. Both samplers built DFT tables at runtime via host `libm` `f64::cos` / `f64::sin` and compared `re*re + im*im <= T^2` in round-to-nearest `f64` with zero outward rounding margin, risking cross-OS consensus splits (1-ULP `libm` discrepancy on boundary candidates) and tiny upward norm slip.
  2. `Challenge64`'s `challenge64_ball72_cdf()` computed exact $`B_{72} \setminus \{0\}`$ counts ($`|B_{72} \setminus \{0\}| \approx 2^{131.60}`$) in 53-bit `f64` and sampled a 53-bit float `u`, losing precision on low-weight classes and making challenge sampling float-dependent.
  3. Neither rejection loop enforced a deterministic upper bound on draws per challenge.
- **Resolution:**
  1. Replaced both runtime `libm` tables with a compile-time hardcoded 65-entry quarter-wave integer table `COS_Q1_256_SCALE24` ($`\Delta = 2^{24}`$, max rounding error $`0.4989 \lt 1/2`$, zero `libm`) and conservative exact `u64` enclosures: $`(|R_k| + 32)^2 + (|I_k| + 32)^2 \le 144 \cdot 2^{48}`$ for `Challenge128` ($`T = 12`$) and $`(|R_j| + \|c\|_1)^2 + (|I_j| + \|c\|_1)^2 \le 841 \cdot 2^{46}`$ for `Challenge64` ($`T = 14.5`$), mathematically guaranteeing strict real operator-norm bounds with 100% cross-CPU/OS determinism.
  2. Upgraded `c128_op_norm_le_12_avx512` from 16 `f64` ZMM registers to 8 `i32` ZMM registers using pure AVX-512F integer instructions matching `operator_norm_le_12_scalar` bit-for-bit, with bounds-checked table indexing.
  3. Replaced `challenge64_ball72_cdf()` with exact `U192` integer Pascal-triangle summation and unbiased 132-bit integer rejection sampling.
  4. Added deterministic `CHALLENGE128_MAX_DRAWS = 2048` and `CHALLENGE64_MAX_DRAWS = 2048` draw caps and fallible `try_sample_vec` APIs.
- **Verification:** `test_high8_certified_integer_challenge_tables_and_u192_ball` (ARM64 debug & release) and `test_avx512_c128_op_norm_le_12_bit_exact` (x86\_64 AVX-512 differential test).

#### MED-7 / MED-8 / LOW-7 Summary
- **`MED-7` (`Fixed`):** `KestrelParams::compute_params_digest()` previously omitted per-stage geometry and norm bounds for `compact32_tail` and `compact_tail` (unlike `ultra_tail`). Bound all per-stage dimensions, ranks (`k1`, `k2`, `k_z`), `limb_bits` / `limbs_per_coord`, `max_row_fill`, `leaf_stride_polys`, and `beta_in` / `beta_w` / `beta_next` fields. Covered by `test_audit_v2_high7_rank_and_med7_params_digest`.
- **`MED-8` (`Fixed`):** Replaced the non-cryptographic `SplitMix64` mask expansion in `Bin1Proj256`, `Bin1Proj2Level`, `Kn32x32`, and `Kn2Level` with zero-dependency, hardware-accelerated FIPS-197 **`AES-256-CTR`** (`talon_math::aes256::Aes256Key`: 14 rounds, full 256-bit `SHAKE256` seed directly as key, domain-separated `BIN1` / `KN32` counters, 4-ZMM VAES-512 / 4-way AES-NI / 4-way ARMv8 Crypto / scalar FIPS-197 fallback). Verified against NIST FIPS-197 Appendix C.3, NIST SP 800-38A Appendix F.5.5, and bit-exact hardware-vs-scalar parity (`test_aes256_nist_fips197_c3_and_sp800_38a_f55`, `test_aes256_hw_vs_scalar_stream_and_bin1_parity`).
- **`LOW-7` (`Fixed`):** Updated stale `extraction_factor = 12` comment in `crates/talon-math/src/projections/bin1/two_level.rs` to `extraction_factor = 6`, citing `Talon.ComposedBin1Modular.bin1_2level_modq_soundness_128nonce`.

---

## Internal Security Audit v1 (23 / 23 Verified)

| Field | Value |
| :--- | :--- |
| **Audit Campaign** | Internal Adversarial Audit v1 (line-by-line review + forgery PoCs) |
| **Audit & Remediation Window** | 2026-12-22 – 2026-12-24 |
| **Verified Baseline Commits** | `Talon`: `f302fc5` · `talon-lean`: `fc80563` · `jolt-kestrel`: `d536556` |
| **Scope** | `talon-math`, `kestrel-pcs`, `kestrel-bin`, `peregrine`, `talon-bench`, `jolt-kestrel*`, `aerie-kestrel` |
| **Status** | **23 / 23 Findings `Verified` — 0 Open** |

> **Architectural Note:** None of the findings below stem from theoretical flaws in Kestrel's design (CLT-free modular Kane–Nelson / $`\mathrm{Bin}_1`$ projections, non-circular $`\Pi_{\mathrm{reset}}`$ denominator resets, flat unstructured $`\mathsf{MSIS}`$ + ROM commitments, decoupled `Fanned` / `Tucked` tails, or the `Peregrine` / `KestrelBin` algebraic reductions). Every finding was a concrete implementation bug, missing verifier check, or protocol-specification omission, and every one has been patched and covered by regression tests.

### Summary Ledger

| ID | Severity | Status | Component(s) | Summary | Fix Commit(s) |
| :--- | :---: | :---: | :--- | :--- | :--- |
| [`CRIT-1`](#crit-1-post-challenge-z-forgery-o1-soundness-break) | Critical | `Verified` | `kestrel-pcs`, paper | Pre-challenge commitment $`\mathbf{u}_{z,i}`$ for column evaluations $`Z_i`$ | `1e7bdf2` |
| [`CRIT-2`](#crit-2-64-bit-fastprng-truncates-fiatshamir-challenges) | Critical | `Verified` | `talon-math`, `kestrel-pcs`, `kestrel-bin` | Replace 64-bit `FastPrng` with 256-bit `Shake256` XOF everywhere | `7327cd3` |
| [`CRIT-3`](#crit-3-u128-wraparound-in-l2_norm_sq_i64-and-saturating-max_sq) | Critical | `Verified` | `talon-math`, all protocol crates | Checked `u128` norm accumulation, checked `max_sq`, and `linf` guards | `7327cd3`, `1e7bdf2`, `080548a` |
| [`CRIT-4`](#crit-4-kestrel-bin-unbounded-proofq_quot-and-proofs_lift) | Critical | `Verified` | `kestrel-bin` | Bounded `q_quot` / `s_lift` packed in `w_half` with mod-$`Q_{64}`$ guards | `080548a`, `38780a7` |
| [`CRIT-5`](#crit-5-omitted-gadget-reconstruction-factors-and-msis-under-sizing) | Critical | `Verified` | `kestrel-pcs`, `peregrine`, `talon-bench` | Direct linear `Bin1` check `y_w` on $`G_w(W_{i+1})`$, Core-SVP sizing, $`2{\times}16`$-bit limb split | `1e7bdf2`, `080548a`, `8b7c18b` |
| [`HIGH-1`](#high-1-kestrel-bin-stage-1-msis-slack) | High | `Verified` | `kestrel-bin` | Switch Stage-1 to `Bin1Proj2Level` ($`\mathrm{ef}=6`$) + `KestrelBinV2StrictParams` | `080548a` |
| [`HIGH-2`](#high-2-bin1-unbounded-u16-nonce-grinding) | High | `Verified` | `talon-math`, all verifiers, `talon-lean` | Enforce `BIN1_MAX_NONCE = 127` + 128-nonce union bounds in Lean 4 | `7327cd3`, `080548a`, `05b5e4c` |
| [`HIGH-3`](#high-3-remove-all-tree-vsis-and-flatten-compact32--compact36) | High | `Verified` | `kestrel-pcs`, `talon-bench` | Remove all Tree-vSIS / `MatrixMode` code; pure flat unstructured $`\mathsf{MSIS}`$ | `1e7bdf2` |
| [`HIGH-4`](#high-4-empty-paramsstages-bypass-in-verify_split_with_seed_inner) | High | `Verified` | `kestrel-pcs` | Reject empty `params.stages` with `VerifyError::InvalidDimension` | `1e7bdf2` |
| [`HIGH-5`](#high-5-unvalidated-input-range-in-peregrineverify_streaming_i16) | High | `Verified` | `peregrine` | Validate `[-6144, 6144]` input range before AVX-512IFMA dispatch | `080548a` |
| [`HIGH-6`](#high-6-one-hot-k--256-sentinel-collision-and-ext2b8-tag-misclassification) | High | `Verified` | `kestrel-pcs`, `jolt-kestrel` | Switch `SparseOneHotWitness` to `u16` (`ONE_HOT_ABSENT = u16::MAX`) + explicit `encoding_kind` | `1e7bdf2`, `6dd5ec7` |
| `MED-1` | Medium | `Verified` | `kestrel-pcs`, `peregrine`, `kestrel-bin` | Absorb 32-byte `params_digest` at transcript init + pass Stage-2 bridge seed | `1e7bdf2`, `080548a` |
| `MED-2` | Medium | `Verified` | `talon-math` (`wire.rs`) | Enforce canonical bit-width, optimal Golomb-Rice `k`, unary-run cap, and overflow guard | `7327cd3` |
| `MED-3` | Medium | `Verified` | `kestrel-pcs` (`tail/*/params.rs`) | Upgrade limb-bridge no-wrap `debug_assert!` to unconditional `assert!` | `1e7bdf2` |
| `MED-4` | Medium | `Verified` | `talon-math` (`sumcheck/generic.rs`) | Enforce `expected_rounds: usize` in `verify_deg2`, `verify_deg3`, `verify_unified_rounds` | `7327cd3` |
| `MED-5` | Medium | `Verified` | `talon-math` (`projections/`) | Fold `seed[24..32]` into keys; `assert!` length checks; checked `i128` accumulation | `7327cd3` |
| `MED-6` | Medium | `Verified` | `talon-math` (`sumcheck/`) | Absorb `final_a` and reject degenerate `final_b == 0` in `verify_deg2_*` | `7327cd3` |
| `LOW-1` | Low | `Verified` | `talon-math` (`r64_q36/field.rs`) | Fix high-bit truncation in `q36_reduce128` | `7327cd3` |
| `LOW-2` | Low | `Verified` | `talon-math` (`r64_q36/challenge.rs`) | Exclude `(w1 = 0, w2 = 0)` from `challenge64_ball72_cdf` | `7327cd3` |
| `LOW-3` | Low | `Verified` | `talon-math` (`transcript.rs`) | Add 1-byte op-tag and absorb `label` in `Transcript::fork_squeeze` | `7327cd3` |
| `LOW-4` | Low | `Verified` | `peregrine` | Add `n_sigs <= (1 << 25)` guard, `i128` squaring, and preserve inner `WireError` | `080548a` |
| `LOW-5` | Low | `Verified` | `kestrel-pcs` | Re-check canonical `< q` on verifier inputs, enforce `stage1_ell_w`, remove silent `48` cap, fix round byte | `1e7bdf2` |
| `LOW-6` | Low | `Verified` | `jolt-kestrel`, `aerie-kestrel` | Defensive `num_vars` / `!is_one_hot` / `tail_mode` header checks & self-contained transcript absorption | `6dd5ec7` |

---

## Detailed Critical Findings

### CRIT-1: Post-Challenge `Z` Forgery ($O(1)$ Soundness Break)
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-pcs/src/engine/{open,verify,fused}.rs`, `crates/kestrel-pcs/src/tail/{ultra,compact32,compact36}/protocol.rs`, manuscript `sec-kestrel.tex` (`lem:single-stage-extract`, `alg:kestrel-open`, `alg:kestrel-verify`).
- **Vulnerability & Exploit Vector:** Each folding stage previously sampled folding challenges `fold_c` before the column evaluation polynomials $`Z_i`$ were committed or absorbed into the transcript (`Z_hat` was only bound inside `u_next` afterward). A forger committing to $`\mathbf{W}_0 = \mathbf{0}`$ could read `cs = (c_0, c_1, ...)`, set $`Z_{0,0} = \lambda c_1`$, $`Z_{0,1} = -\lambda c_0`$, and solve for $`\lambda`$ matching any fake evaluation claim while keeping $`\sum_j c_j Z_{0,j} = 0`$ identically by ring commutativity.
- **Resolution:** Added a pre-challenge flat unstructured Ajtai commitment $`\mathbf{u}_{z,i} = \mathbf{B}_{z,i}\widehat{\mathbf{Z}}_i \bmod q`$ ($`\kappa_z = 3`$, yielding $`\gt 218\text{b}`$ PQ without rewinding slack) absorbed into the transcript strictly before sampling `fold_c`, bound in Bridge-$`i`$ (and batched into a single joint flat node in `FusedStage0` in `dc4fc82`). Where $`r_i \le \kappa_z`$ in inner `Tucked` stages, $`Z_i`$ is sent directly in the clear before `fold_c`. Updated `sec-kestrel.tex` accordingly.
- **Fix Commit(s):** `1e7bdf2` (joint-node optimization in `dc4fc82`).
- **Verification:** Adversarial forgery tests constructing the $`Z_{0,0} = \lambda c_1, Z_{0,1} = -\lambda c_0`$ payload and asserting rejection across `Kestrel`, `Peregrine`, and `KestrelBin` (`test_kestrel_pcs_security_audit_regressions`, `test_peregrine_security_audit_regressions`, `test_kestrel_bin_security_audit_regressions`).

### CRIT-2: 64-Bit `FastPrng` Truncates Fiat–Shamir Challenges
- **Status:** `Verified`
- **Affected Components:** `crates/talon-math/src/transcript.rs`, `field/{q64,goldilocks}/`, `ring/{r64_q32,r64_q36,s648}/`, `projections/structured/`, `crates/kestrel-pcs/src/tail/ultra/stage.rs`.
- **Vulnerability & Exploit Vector:** `FastPrng` folded a 32-byte `SHAKE256` seed into a single `u64` SplitMix64 state (mapping `0` to `0x9e3779b97f4a7c15`, giving probability $`2^{-63}`$). Every challenge vector and projection matrix lay in a $`2^{64}`$-sized image, enabling $`2^{63}`$ classical / $`2^{32}`$ Grover grinding against sumcheck or projection soundness.
- **Resolution:** Removed `FastPrng` from all cryptographic challenge and matrix derivation paths. All challenges, lift matrices, and projection seeds now squeeze directly from 256-bit `Shake256` XOF via `Transcript::fork_squeeze`.
- **Fix Commit(s):** `7327cd3`.
- **Verification:** NIST FIPS-202 `SHAKE256` test vectors (`test_shake256_nist_empty`), codebase-wide grep confirming zero `FastPrng` usage in cryptographic paths, and full workspace tests across ARM64 and AVX-512.

### CRIT-3: `u128` Wraparound in `l2_norm_sq_i64` and Saturating `max_sq`
- **Status:** `Verified`
- **Affected Components:** `crates/talon-math/src/projections/kane_nelson.rs` and verifier norm checks across `kestrel-pcs`, `peregrine`, and `kestrel-bin`.
- **Vulnerability & Exploit Vector:** `l2_norm_sq_i64` used wrapping `u128` addition in release builds, allowing four `i64::MIN` entries ($`4 \cdot 2^{126} = 2^{128}`$) or sixteen $`2^{62}`$ entries to wrap to `0 <= max_sq`. In `Tucked`, `Compact32`, and `Compact36`, `proof.leaf` also lacked a per-entry `linf` check, enabling sub-second forgeries, and `.saturating_mul` on `max_sq` silently saturated to `u128::MAX` if `max_l2 >= 2^64`.
- **Resolution:** Replaced `l2_norm_sq_i64` with `checked_l2_norm_sq_i64(v: &[i64]) -> Option<u128>` using `checked_add`, replaced `.saturating_mul` with `checked_mul` on every threshold, and enforced explicit `linf_norm_i64` bounds on all projection outputs `y` and `proof.leaf`.
- **Fix Commit(s):** `7327cd3`, `1e7bdf2`, `080548a`.
- **Verification:** `test_crit3_u128_wraparound_rejected` (rejecting `[i64::MIN; 4]` and `[1i64 << 62; 16]` in release mode) plus leaf `linf` tamper checks in `test_kestrel_pcs_security_audit_regressions`, `test_peregrine_security_audit_regressions`, and `test_kestrel_bin_security_audit_regressions`.

### CRIT-4: `kestrel-bin` Unbounded `proof.q_quot` and `proof.s_lift`
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-bin/src/protocol.rs`, `crates/kestrel-bin/src/wire.rs`.
- **Vulnerability & Exploit Vector:** `q_quot` and `s_lift` previously lacked verifier coefficient bounds. Because each RNS modulus $`p_u \in \{9721, 17497, 19441\}`$ is invertible mod $`Q_{64}`$, a forger committing to zero could solve for `q_quot` mod $`Q_{64}`$ to satisfy Stage-1 folding for any fake claim; unbounded `s_lift` also overflowed `i64` in `bit + 2 * s_lift` and bypassed mod-$`Q_{64}`$ parity checks.
- **Resolution:** First bounded `q_quot` and `s_lift` explicitly in `080548a`, then packed balanced base-128 gadget digits of `(q_quot, s_lift, s_z1)` directly into `w_half` behind a pre-challenge flat Ajtai commitment in `38780a7`, guarded by unconditional `assert!` mod-$`Q_{64}`$ no-wraparound inequalities ($`\ge 6.17`$ bits headroom on `q_quot`, $`\ge 19.4`$ bits on `s_lift`).
- **Fix Commit(s):** `080548a`, `38780a7`.
- **Verification:** `test_kestrel_bin_security_audit_regressions` and `test_kestrel_bin_all_three_presets_wire_packed_and_forgery`.

### CRIT-5: Omitted Gadget-Reconstruction Factors and MSIS Under-Sizing
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-pcs/src/params.rs`, `crates/kestrel-pcs/src/tail/{mod,ultra,compact32,compact36}/params.rs`, `crates/peregrine/src/lib.rs`, `crates/talon-bench/src/main.rs`.
- **Vulnerability & Exploit Vector:** Packing $`\ell_w`$ base-$`b`$ gadget digits of `w_folded` into `W_{i+1}` with an $`\ell_2`$ check only on `W_{i+1}` amplifies the extracted norm of $`G_w(W_{i+1})`$ by $`\sqrt{\sum_\ell b^{2\ell}} \approx b^{\ell_w-1}`$, which had been omitted from `extracted_msis_norm()` / `core_svp_bits()`. In addition, undecomposed 32-bit witnesses exceeded 128b PQ $`\mathsf{MSIS}`$ headroom at $`\kappa \in \{5, 6\}`$, `Tucked`/`Compact32` sized `k2` on honest `beta_t` and `leaf_a` on $`2 \cdot \mathrm{op} \cdot \beta_{\mathrm{leaf}}`$ instead of $`8 \cdot \mathrm{op} \cdot \beta_{\mathrm{leaf}}`$, and `core_svp_bits_generic` failed to return `(0.0, 0.0)` when $`\log_2 \beta \ge \log_2 q`$.
- **Resolution:** Added a direct linear `Bin1` norm check `y_w = Pi_w * G_w(W_{i+1})` (folded into the same Bridge-$`i`$ sumcheck with unconditional mod-$`q`$ no-wrap checks), eliminating the $`b^{\ell_w-1}`$ blowup; decomposed standalone 32-bit prime-field witnesses into two balanced signed 16-bit limbs (`decompose_i32_poly_b16`); enforced tight `stage0_beta_w` for `Peregrine`; sized `kappa_a_mat`, `k2`, and `leaf_kappa` against worst-case extracted norms (`2 * ef * beta_next`, `8 * op * leaf_beta`); removed unsafe rank downgrades; and returned `(0.0, 0.0)` whenever $`\log_2 \beta \ge \log_2 q`$.
- **Fix Commit(s):** `1e7bdf2`, `080548a`, `8b7c18b` (adaptive 2-level `y_w` in `4691593`).
- **Verification:** `test_kestrel_pcs_security_audit_regressions`, `test_streaming_i32_b16_and_i8_bit_exact`, `test_peregrine_security_audit_regressions`, plus Core-SVP cross-verification against `scripts/verify_msis.py`.

---

## Detailed High Findings

### HIGH-1: `kestrel-bin` Stage-1 MSIS Slack
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-bin/src/protocol.rs`, `crates/kestrel-bin/src/lib.rs`.
- **Issue:** Using `Kn2Level` ($`\mathrm{ef}_w = 25`$) in Stage-1 pushed the strict extracted Stage-1 norm above $`P = 3.40 \times 10^8`$ for `NP = 2` at $`\mu \ge 24`$.
- **Resolution:** Switched Stage-1 to `Bin1Proj2Level` ($`\mathrm{ef}_w = 6`$), added `KestrelBinV2StrictParams = KestrelBinParams<2, 3>` for universal 129b PQ extraction, and enforced `stage1_core_svp_bits()` asserting $`\beta_{\mathrm{ext}} \lt P`$.
- **Fix Commit(s):** `080548a`.
- **Verification:** `test_kestrel_bin_all_three_presets_wire_packed_and_forgery`, `test_kestrel_bin_security_audit_regressions`.

### HIGH-2: `Bin1` Unbounded `u16` Nonce Grinding
- **Status:** `Verified`
- **Affected Components:** `crates/talon-math/src/projections/bin1/`, all verifier call sites, `talon-lean`.
- **Issue:** Verifiers accepted arbitrary `nonce: u16` ($`2^{16}`$ resampling trials), eroding a single-trial $`2^{-128}`$ projection bound to $`2^{-112}`$.
- **Resolution:** Enforced `nonce <= BIN1_MAX_NONCE` (`127`, 128 trials max) across all verifiers with `BIN1_EXTRACTION_FACTOR = 2.50` and `BIN1_2L_EXTRACTION_FACTOR = 6`, and mechanized both 128-nonce union-bound theorems with zero custom axioms in `talon-lean` (`Talon.Bin1CramerChernoff.bin1_256_modq_soundness_128nonce` and `Talon.ComposedBin1Modular.bin1_2level_modq_soundness_128nonce`).
- **Fix Commit(s):** `7327cd3`, `080548a` (`Talon`); `05b5e4c`, `fc80563` (`talon-lean`).
- **Verification:** `test_high2_bin1_nonce_cap_enforced`, plus nonce `BIN1_MAX_NONCE + 1` rejection assertions in `test_kestrel_pcs_security_audit_regressions`, `test_peregrine_security_audit_regressions`, and `test_kestrel_bin_security_audit_regressions`.

### HIGH-3: Remove All Tree-vSIS and Flatten `Compact32` / `Compact36`
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-pcs/src/`, `crates/talon-bench/src/main.rs`.
- **Issue:** Legacy `MatrixMode::TreeVsis` and tree-Ajtai paths remained in the codebase and `Compact32` / `Compact36` tails, conflicting with the pure unstructured $`\mathsf{MSIS}`$ claim.
- **Resolution:** Deleted `MatrixMode::TreeVsis`, `Q64TreeAjtai` tree levels, `Q32ArityRoot`, and `Q32TreeAjtai`/`Q36TreeAjtai` tree paths; converted `Compact32` and `Compact36` to pure flat unstructured $`\mathsf{MSIS}`$ + `SHAKE256` leaf digests.
- **Fix Commit(s):** `1e7bdf2`.
- **Verification:** `test_flat_msis_all_tail_modes_e2e_and_tamper`, `test_compact32_tail_full_e2e_wire_and_tamper`, `test_compact_tail_full_e2e_wire_and_tamper`.

### HIGH-4: Empty `params.stages` Bypass in `verify_split_with_seed_inner`
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-pcs/src/engine/verify.rs`.
- **Issue:** When `params.stages` was empty, `verify_split_with_seed_inner` exited without verifying `u_right`.
- **Resolution:** Rejected empty `params.stages` upfront with `VerifyError::InvalidDimension`.
- **Fix Commit(s):** `1e7bdf2`.
- **Verification:** `test_kestrel_pcs_security_audit_regressions`.

### HIGH-5: Unvalidated Input Range in `peregrine::verify_streaming_i16`
- **Status:** `Verified`
- **Affected Components:** `crates/peregrine/src/streaming.rs`.
- **Issue:** AVX-512IFMA `dot_i16_avx512_ifma` relies on centered Falcon-512 coefficients in `[-6144, 6144]`; out-of-range inputs could overflow 52-bit IFMA lanes on x86\_64 while passing on ARM64 (consensus split).
- **Resolution:** Added explicit `-6144..=6144` input validation on entry to `verify_streaming_i16` and `aggregate_streaming_i16`.
- **Fix Commit(s):** `080548a`.
- **Verification:** `test_peregrine_security_audit_regressions` (out-of-range input rejected identically on ARM64 and x86\_64 AVX-512).

### HIGH-6: One-Hot `K = 256` Sentinel Collision and `Ext2B8` Tag Misclassification
- **Status:** `Verified`
- **Affected Components:** `crates/kestrel-pcs/src/bridge.rs`, `jolt-kestrel/crates/jolt-kestrel/src/lib.rs`.
- **Issue:** Using `u8::MAX` (`255`) as the absent sentinel silently dropped row `k = 255` when `one_hot_k == 256`, lacked `k < k_len` / `num_cols <= 64` guards, and misclassified small `Ext2B8` polynomials (`num_vars <= 8`) as `BaseFieldB8`.
- **Resolution:** Switched `SparseOneHotWitness` to `u16` (`ONE_HOT_ABSENT = u16::MAX`) with explicit bounds checks (reserving `ONE_HOT_ABSENT_U8` strictly for `K < 256` compact paths), and stored `encoding_kind` explicitly in `KestrelOpeningPayload::Dense`.
- **Fix Commit(s):** `1e7bdf2` (`Talon`), `6dd5ec7` (`jolt-kestrel`).
- **Verification:** `test_kestrel_pcs_security_audit_regressions`, `test_sparse_one_hot_bit_exact_and_gadget_b8_points`, `test_compact_u8_onehot_nz_rows_and_streaming_q64_b8_bit_exact`, and `jolt-kestrel` integration tests.

---

## Medium & Low Findings Detail

| ID | Status | Component | Issue & Resolution | Fix Commit(s) |
| :--- | :---: | :--- | :--- | :--- |
| `MED-1` | `Verified` | `kestrel-pcs`, `peregrine`, `kestrel-bin` | Transcript init lacked full parameter binding and Stage-2 bridge seed propagation. Absorbed canonical 32-byte `params_digest` at transcript init across all crates and wired `open_split_with_seed` / `verify_split_with_seed` in `kestrel-bin`. | `1e7bdf2`, `080548a` |
| `MED-2` | `Verified` | `talon-math/src/wire.rs` | Wire decoder accepted non-minimal bit widths, non-optimal Golomb-Rice `k`, and unbounded unary runs. Enforced `bits == min_signed_bit_width`, `k == optimal_golomb_rice_k`, unary-run DoS cap, and `q > (u64::MAX >> k)` check (`test_canonical_bit_width_and_rice_k_rejected`). | `7327cd3` |
| `MED-3` | `Verified` | `kestrel-pcs/src/tail/*/params.rs` | Limb-bridge no-wrap checks used `debug_assert!` only. Upgraded to unconditional `assert!`. | `1e7bdf2` |
| `MED-4` | `Verified` | `talon-math/src/sumcheck/generic.rs` | Generic sumcheck verifiers did not validate round count against caller expectation. Added `expected_rounds: usize` enforcement to `verify_deg2`, `verify_deg3`, and `verify_unified_rounds`. | `7327cd3` |
| `MED-5` | `Verified` | `talon-math/src/projections/` | `Kn32x32` / `Bin1Proj256` key derivation omitted `seed[24..32]`, `Bin1Proj2Level` silently clamped output slice lengths, and `Kn32x32::apply_i64` lacked `i128`/checked accumulation. Folded full 256-bit seed material, replaced `.min(dst.len())` with `assert!`, switched to checked `i128` accumulation, and enforced `assert!(n_out <= 65536)`. | `7327cd3` |
| `MED-6` | `Verified` | `talon-math/src/sumcheck/` | Degree-2 sumcheck verifiers did not absorb `final_a` or reject degenerate `final_b == 0`. Added both checks in `verify_deg2_*`. | `7327cd3` |
| `LOW-1` | `Verified` | `talon-math/src/ring/r64_q36/field.rs` | High-bit truncation in `q36_reduce128`. Fixed full-range reduction (`test_q36_reduce128_full_range`). | `7327cd3` |
| `LOW-2` | `Verified` | `talon-math/src/ring/r64_q36/challenge.rs` | `challenge64_ball72_cdf` allowed `(w1 = 0, w2 = 0)`. Excluded the zero challenge pair. | `7327cd3` |
| `LOW-3` | `Verified` | `talon-math/src/transcript.rs` | `Transcript::fork_squeeze` lacked op-tag and label absorption. Added 1-byte op-tag and domain label absorption. | `7327cd3` |
| `LOW-4` | `Verified` | `peregrine` | Missing upper bound on `n_sigs`, `i64` squaring risk in native verifier/witness builder, and swallowed inner `WireError`. Added `n_sigs <= (1 << 25)`, `i128` squaring, and error preservation. | `080548a` |
| `LOW-5` | `Verified` | `kestrel-pcs` | In-memory verifier inputs skipped `< q` canonical check, `min_kappa_q32`/`q36` silently capped at `48`, `stage1_ell_w` unchecked, and `SumcheckProofDeg2Q64::wire_bytes()` missed `+1` round byte. Fixed all four checks. | `1e7bdf2` |
| `LOW-6` | `Verified` | `jolt-kestrel`, `aerie-kestrel` | Added defensive `num_vars <= setup.max_num_vars`, `!commitment.is_one_hot`, explicit `tail_mode` header/setup binding, and self-contained `final_group.evaluations` transcript absorption in `jolt-kestrel-verifier`; fixed stale `w = 7` comment in `aerie-kestrel`. | `6dd5ec7` |

---

## Verified-Clean Component Inventory

The internal audit independently verified the following components clean (modulo the remediated findings above):

1. **Primes, irreducibility, roots of unity, and CRT constants:** `Q64_P`, `GOLDILOCKS_P`, `P2`, `Q32_P`, `Q36_P`, `IFMA_P0..P2`, non-residues, and all CRT inverses/products.
2. **Deterministic challenge-difference invertibility:** All nonzero $`c - c'`$ in $`\mathcal{C}_{128}`$ (mod $`q_{64}`$) and $`\mathcal{C}_{64}`$ (all 8 CRT slots $`K_0`$ mod $`q_{32}`$, resultant bound $`2^{28} \lt q_{32}`$).
3. **AVX-512IFMA / AVX-512BW / 50-bit Crandall RNS overflow margins:** Including `q64_flat_stream_comb_ifma_avx512` (52+12 IFMA contraction, `CHUNK = 1024`), 2-prime/3-prime switchover thresholds, and $`S_{648}`$ MACs.
4. **Projection transpose & verifier-eval exactness:** `Kn32x32`, `Kn2Level`, `Bin1Proj256`, `Bin1Proj2Level`, `StructuredKaneNelson`, and `DeferredSknState` across power-of-two and non-power-of-two lengths.
5. **`Peregrine` Falcon-512 algebra & mod-$`q_{64}`$ non-wraparound** (for $`N \le 2^{25}`$), 3-limb Goldilocks negacyclic convolution (`ntt_ring.rs`), unified degree-3 sumcheck, and Epoch offload batching.
6. **`KestrelBin` $`S_{648} \leftrightarrow \mathbb{F}_{2^{162}}^4`$ embedding**, exact-64 CRT, and `Challenge162Signed` mod-2 injectivity.
7. **`Jolt-Kestrel` & `Aerie-Kestrel` commitment/transcript binding**, `FusedStage0` slot layout, and zero `TreeVsis` usage in downstream adapters.

---

## Completed Remediation History

All four remediation and verification passes from the December 2026 audit campaign are complete:

| Pass | Scope | Status | Key Commits | Verification Outcome |
| :--- | :--- | :---: | :--- | :--- |
| **Pass 1** | `talon-math` (`CRIT-2/3`, `HIGH-2`, `MED-2/4/5/6`, `LOW-1/2/3`) | `Completed` | `7327cd3` | All `talon-math` unit, NIST vector, canonical-wire, and wraparound tests passing on ARM64 + AVX-512. |
| **Pass 2** | `kestrel-pcs` (`CRIT-1/5`, `HIGH-3/4/6`, `MED-1/3`, `LOW-5`) | `Completed` | `1e7bdf2`, `8b7c18b` | Pre-challenge `u_z`, linear `y_w`, Core-SVP sizing, $`2{\times}16`$-bit witness split, and Tree-vSIS removal verified across all tail modes. |
| **Pass 3** | `peregrine`, `kestrel-bin`, adapters, `talon-lean` (`CRIT-4/5`, `HIGH-1/2/5/6`, `LOW-4/6`) | `Completed` | `080548a`, `38780a7`, `6dd5ec7`, `05b5e4c` | Adversarial forgery regression suites passing across all protocol crates; 128-nonce union bounds mechanized in `talon-lean` with zero axioms. |
| **Pass 4** | Cross-ISA CI, `unsafe` isolation, lints, benchmarks, & manuscript sync | `Completed` | `acea123`, `b2b5bfb`, `f302fc5`, `fc80563` | 78 workspace tests green on ARM64 NEON and AWS Zen 5 AVX-512IFMA (`fmt`, `clippy -D warnings`, `rustdoc -D warnings`, `#![forbid(unsafe_code)]` in protocol/CLI crates); `talon-lean` `lake build` green (3,668 jobs, 0 `sorry`, 0 custom axioms); paper & READMEs synced. |
