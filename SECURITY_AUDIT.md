# Talon Cryptographic & Implementation Security Audit Tracker

**Audit Date:** 2026-12-22 (remediation & Zen 5 verification completed 2026-12-23)  
**Scope:** Full adversarial line-by-line audit of `talon` (`talon-math`, `kestrel-pcs`, `kestrel-bin`, `peregrine`) and downstream adapters (`lattice-jolt/crates/jolt-kestrel*`, `aerie-kestrel/crates/aerie-prover`, `aerie-falcon/src/kestrel.rs`).  
**Status:** Passes 1–4 complete & verified across ARM64 (58/58 tests) and AWS EPYC 9R45 Zen 5 AVX-512IFMA (63/63 tests, zero warnings under `fmt`, `clippy -D warnings`, and `rustdoc -D warnings`, `#![forbid(unsafe_code)]` enforced in all protocol/CLI crates), plus `talon-lean` zero-axiom proofs, `lattice-jolt`, `aerie-kestrel`, and adversarial forgery regression tests for every Critical/High finding.

> **Architectural Note:** None of the findings below reflect fundamental theoretical flaws in Kestrel's design (CLT-free modular Kane–Nelson / $\mathrm{Bin}_1$ projections, non-circular $\Pi_{\mathrm{reset}}$ denominator reset, pure flat unstructured $\mathsf{MSIS}$ + ROM commitments, shared-commitment `Fanned`/`Tucked` tails, or `Peregrine`/`KestrelBin` algebraic reductions). Every finding is a concrete implementation bug, missing verifier check, or protocol-specification omission with an explicit, clean fix.

---

## Summary Checklist

### Critical (5)
- [x] **CRIT-1:** Pre-challenge commitment $\mathbf{u}_{z,i}$ for column evaluations $Z_i$ (`kestrel-pcs` code + explicit $Z_{0,0}=\lambda c_1, Z_{0,1}=-\lambda c_0$ forgery tests verified; `sec-kestrel.tex` updated)
- [x] **CRIT-2:** Replace 64-bit `FastPrng` with 256-bit `Shake256` XOF in all Fiat–Shamir challenge & matrix samplers (`talon-math`, `kestrel-pcs`, `kestrel-bin`)
- [x] **CRIT-3:** Eliminate `u128` wraparound in `l2_norm_sq_i64`, `.saturating_mul` on `max_sq`, and add `linf` guards on all `y` and `proof.leaf` (`talon-math`, `kestrel-pcs`, `peregrine`, `kestrel-bin`; release-mode wrapping regression tests verified)
- [x] **CRIT-4:** Enforce strict verifier bounds on `proof.q_quot` (`Q_QUOT_MAX = 2^{42}`) and `proof.s_lift` (`S_LIFT_MAX = 2^{48}`) with unconditional mod-$Q_{64}$ no-wrap assertions (`kestrel-bin`)
- [x] **CRIT-5:** Eliminate omitted gadget-reconstruction blowup ($256^{\ell_w-1}$ / $b_w$) via direct linear `Bin1` norm check `y_w` on $G_w(W_{i+1})$, auto-size independent column rank `kappa_a_mat` alongside `k2`/`leaf_kappa`/`core_svp_bits_generic` sizing, decompose 32-bit standalone witnesses into two signed 16-bit limbs (`decompose_i32_poly_b16`), and enforce tight `stage0_beta_w` for `Peregrine` (`kestrel-pcs`, `peregrine`, `talon-bench`)

### High (6)
- [x] **HIGH-1:** Replace `Kn2Level` (`ext_w = 25`) with `Bin1Proj2Level` (`ext_w = 6`) in `kestrel-bin` Stage-1, add `KestrelBinV2StrictParams = KestrelBinParams<2, 3>`, and enforce exact `stage1_core_svp_bits()` with $\beta_{\mathrm{ext}} < P$ (`kestrel-bin`)
- [x] **HIGH-2:** Cap `Bin1Proj256` / `Bin1Proj2Level` resampling `nonce` (`BIN1_MAX_NONCE = 127`) in all verifiers and tighten `BIN1_EXTRACTION_FACTOR = 2.50` / `BIN1_2L_EXTRACTION_FACTOR = 6`, verified with zero custom axioms in `talon-lean` (`bin1_256_modq_soundness_128nonce`, `bin1_2level_modq_soundness_128nonce`)
- [x] **HIGH-3:** Remove all Tree-vSIS / Tree-Ajtai / `MatrixMode` code and flatten `Compact32` / `Compact36` to pure unstructured $\mathsf{MSIS}$ + SHAKE256 leaf digests (`kestrel-pcs`, `talon-bench`)
- [x] **HIGH-4:** Reject empty `params.stages` in `verify_split_with_seed_inner` (`kestrel-pcs`)
- [x] **HIGH-5:** Validate `[-6144, 6144]` input range in `peregrine::verify_streaming_i16` / `aggregate_streaming_i16` (`peregrine`)
- [x] **HIGH-6:** Fix `SparseOneHotWitness` `u8::MAX` (`255`) sentinel collision at `K = 256` via `u16` (`ONE_HOT_ABSENT = u16::MAX`) + bounds guards, and store `encoding_kind` explicitly in `KestrelOpeningPayload::Dense` (`kestrel-pcs`, `jolt-kestrel`)

### Medium / Low (12)
- [x] **MED-1:** Absorb 32-byte `params_digest` at transcript init across `kestrel-pcs`, `peregrine`, `kestrel-bin`; pass Stage-2 bridge seed via `open_split_with_seed` / `verify_split_with_seed` in `kestrel-bin`
- [x] **MED-2:** Enforce canonical wire parameters (`bits == min_signed_bit_width`, `k == optimal_golomb_rice_k`, unary-run DoS cap, `q > (u64::MAX >> k)`) in `talon-math/src/wire.rs`
- [x] **MED-3:** Upgrade limb-bridge no-wrap `debug_assert!` to unconditional `assert!` in `tail/{ultra,compact32,compact36}/params.rs`
- [x] **MED-4:** Add `expected_rounds: usize` enforcement to `talon-math/src/sumcheck/generic.rs` (`verify_deg2`, `verify_deg3`, `verify_unified_rounds`)
- [x] **MED-5:** Fold `seed[24..32]` into `Kn32x32::keys` and `Bin1Proj256::keys` (full 128+ bit key material); use `assert!` instead of `.min(dst.len())` in `Bin1Proj2Level`; checked/i128 accumulation in `Kn32x32::apply_i64`; `assert!(n_out <= 65536)` in `KaneNelsonMatrix`
- [x] **MED-6:** Absorb `final_a` / reject degenerate `final_b == 0` in `verify_deg2_*`
- [x] **LOW-1:** Fix high-bit truncation in `q36_reduce128` (`talon-math/src/ring/r64_q36/field.rs:58-74`)
- [x] **LOW-2:** Exclude `(w1 = 0, w2 = 0)` from `challenge64_ball72_cdf` (`talon-math/src/ring/r64_q36/challenge.rs:58-92`)
- [x] **LOW-3:** Add 1-byte op-tag + absorb `label` in `Transcript::fork_squeeze` (`talon-math/src/transcript.rs:152-163`)
- [x] **LOW-4:** Add `n_sigs <= (1 << 25)` guard, `i128` squaring in `FalconSignature::verify_native` / `build_witness_vec`, and preserve inner PCS `WireError` in `peregrine`
- [x] **LOW-5:** Re-check canonical `< q` on in-memory verifier inputs, assert `1 <= stage1_ell_w <= KR_ELL_G`, reject silent `min_kappa_q32`/`q36` cap at `48`, fix `+1` round-count byte in `SumcheckProofDeg2Q64::wire_bytes()`
- [x] **LOW-6:** Add defensive `num_vars <= setup.max_num_vars`, `!commitment.is_one_hot`, explicit `tail_mode` header/setup binding, and self-contained `final_group.evaluations` transcript absorption in `jolt-kestrel-verifier`; fix stale `w = 7` comment in `aerie-prover/src/kestrel.rs`

---

## Detailed Critical Findings

### CRIT-1: Post-Challenge `Z` Forgery ($O(1)$ Soundness Break)
- **Locations:**
  - `crates/kestrel-pcs/src/engine/open.rs:217, 436` & `verify.rs:199, 458`
  - `crates/kestrel-pcs/src/engine/fused.rs` (Stage 0)
  - `crates/kestrel-pcs/src/tail/ultra/protocol.rs:454`
  - `crates/kestrel-pcs/src/tail/compact32/protocol.rs` & `tail/compact36/protocol.rs`
  - Manuscript: `birds-of-a-feather/sec-kestrel.tex` (`lem:single-stage-extract`, `alg:kestrel-open`, `alg:kestrel-verify`)
- **Vulnerability:** Every folding stage samples folding challenges `cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i)` (or `Challenge64::sample_vec`) **before** the column evaluation polynomials $Z_i$ are committed or absorbed into `tr`. `Z_hat` is only committed inside `u_next` *after* `cs` is known.
- **Exploit:** Commit to $\mathbf{W}_0 = \mathbf{0}$ (`u_1 = 0`, `T_hat = 0`). After reading `cs = (c_0, c_1, ...)`, set `w_hat = 0`, `T_hat = 0`, $Z_{0,j} = 0$ for $j \ge 2$, and $Z_{0,0} = \lambda c_1,\; Z_{0,1} = -\lambda c_0$ where $\lambda$ is solved so $\sum_j \widetilde{\mathrm{eq}}(r_{\mathrm{col}}, j)\langle \widetilde{\mathrm{eq}}(r_{\mathrm{coeff}}), Z_{0,j}\rangle = \text{claim}_{\text{fake}}$. Then $\sum_j c_j Z_{0,j} = 0$ identically by ring commutativity, all Bridge-0 equations hold, and all remaining stages run honestly. Breaks standalone `Kestrel`, `Peregrine` (0 valid signatures), `KestrelBin`, and `Jolt+Kestrel` in milliseconds.
- **Fix:**
  - Commit $\widehat{\mathbf{Z}}_i$ via a flat unstructured Ajtai commitment $\mathbf{u}_{z,i} = \mathbf{B}_{z,i}\widehat{\mathbf{Z}}_i \bmod q$ and absorb $\mathbf{u}_{z,i}$ into `tr` **strictly before** sampling `fold_c`, binding $\mathbf{B}_{z,i}\widehat{\mathbf{Z}}_i = \mathbf{u}_{z,i}$ in Bridge-$i$. Because $\mathbf{B}_{z,i}$ has no $2T$ rewinding factor, $\kappa_z = 3$ ($3\text{ KiB}$) yields $>218\text{b}$ PQ over $q_{64}$.
  - In inner `Tucked` stages where $r_i \le \kappa_z$, optionally send $Z_i$ directly in the clear before `fold_c` (avoiding packing `z_polys` into `s_next` altogether).
  - Update `lem:single-stage-extract` and `alg:kestrel-open`/`alg:kestrel-verify` in `sec-kestrel.tex` so $\widehat{\mathbf{Z}}_i$ is bound prior to $\mathbf{c}_i$.
- **Required Regression Test:** Adversarial forgery test constructing the $Z_{0,0} = \lambda c_1,\; Z_{0,1} = -\lambda c_0$ payload and asserting verifier rejection on `Kestrel`, `Peregrine`, and `KestrelBin`.

### CRIT-2: 64-Bit `FastPrng` Truncates All Fiat–Shamir Challenges ($2^{63}$ cl / $2^{32}$ PQ)
- **Locations:**
  - `crates/talon-math/src/transcript.rs:277-307` (`FastPrng { state: u64 }`)
  - `crates/talon-math/src/field/q64/arith.rs:283-325` (`challenge_q64_ext[_vec]`)
  - `crates/talon-math/src/field/q64/challenge.rs:115-145` (`Challenge128::sample_vec`)
  - `crates/talon-math/src/ring/r64_q32/field.rs:395-444` (`challenge_q32_ext4[_vec]`)
  - `crates/talon-math/src/ring/r64_q32/k0.rs:226-291` (`challenge_q32_ext8[_vec]`)
  - `crates/talon-math/src/ring/r64_q36/field.rs:424-468` (`challenge_q36_ext4[_vec]`)
  - `crates/talon-math/src/ring/r64_q36/challenge.rs:129-180` (`Challenge64::sample_vec`)
  - `crates/talon-math/src/ring/s648/embed.rs:479-490` (`Challenge162Signed::sample`)
  - `crates/talon-math/src/projections/structured/{matrix,bilinear}.rs`
  - `crates/kestrel-pcs/src/tail/ultra/stage.rs:28-45` (`challenge_base_u32_matrix`)
- **Vulnerability:** `FastPrng` folds a 32-byte SHAKE256 seed into a single `u64` SplitMix64 state (forcing `0 -> 0x9e3779b97f4a7c15`, giving probability $2^{-63}$ for that state). Every 128-bit, 144-bit, and 256-bit challenge (and entire challenge vectors and JL matrices) lies in a $2^{64}$-sized image.
- **Exploit:** Precompute the challenge $r^*$ (or kernel vector $w \in \ker(\Psi^*)$) for `state = 0x9e3779b97f4a7c15`, grind free transcript bytes in $2^{63}$ classical hashes ($2^{32}$ Grover queries) to forge any sumcheck round or bypass any structured JL norm check.
- **Fix:** Delete `FastPrng` from all cryptographic challenge and matrix derivation paths. Squeeze directly from 256-bit `Shake256` XOF (`tr.fork_squeeze(label)` or a `Shake256` XOF initialized from the full 32-byte seed).

### CRIT-3: `u128` Wraparound in `l2_norm_sq_i64` & `.saturating_mul` on `max_sq` ($<1\text{s}$ Forgery)
- **Locations:**
  - `crates/talon-math/src/projections/kane_nelson.rs:34-41` (`l2_norm_sq_i64`)
  - Unchecked callers across `engine/verify.rs`, `engine/fused.rs`, `tail/{ultra,compact32,compact36}/protocol.rs`, `peregrine/src/{streaming,epoch}.rs`, `kestrel-bin/src/protocol.rs`
- **Vulnerability:** `l2_norm_sq_i64` computes `s += a * a` using wrapping `u128` addition in release builds (and panics in debug). Four entries of `i64::MIN` ($4 \cdot 2^{126} = 2^{128}$) or 16 entries of $2^{62}$ wrap to `0 <= max_sq`. In `Tucked`, `Compact32`, and `Compact36`, `proof.leaf` also lacks any `linf` pre-check—enabling an experimentally verified `< 0.3s` meet-in-the-middle forgery over arbitrary `leaf mod q_32`. Additionally, `.saturating_mul` on `max_sq` silently saturates to `u128::MAX` if `max_l2 >= 2^64`.
- **Fix:** Replace `l2_norm_sq_i64` with `checked_l2_norm_sq_i64(v: &[i64]) -> Option<u128>` (`s = s.checked_add(a * a)?`), compute every `max_sq` via `checked_mul`, and enforce an explicit `linf_norm_i64` cap on every `y` vector and `proof.leaf`.
- **Required Regression Test:** Verify rejection of `[i64::MIN, i64::MIN, i64::MIN, i64::MIN, 0..]` and `[1i64 << 62; 16]` in every norm check and leaf verifier.

### CRIT-4: `kestrel-bin` Unbounded `proof.q_quot` ($O(1)$ Forgery) & Unbounded `proof.s_lift`
- **Locations:** `crates/kestrel-bin/src/protocol.rs:850-910`, `crates/kestrel-bin/src/wire.rs:106-116`
- **Vulnerability:**
  1. `q_quot[ps][k][c]` has no verifier range bound. Because $p_u \in \{9721, 17497, 19441\}$ is invertible mod $Q_{64}$, a forger commits to `0`, chooses any fake witness matching any fake claim, and sets `q_quot = centered(diff * p_u^{-1} mod Q64_P)`, satisfying the Stage-1 Ajtai folding check identically.
  2. `s_lift[i]` has no verifier range bound; `bit + 2 * proof.s_lift[i]` overflows `i64` for `|s_lift| >= 2^62` and lacks a mod-$Q_{64}$ parity-wraparound guard.
- **Fix:** Enforce explicit verifier coefficient bounds on `proof.q_quot` (asserting `max_lhs_bound + p_u * q_max < Q64_P`) and `proof.s_lift` (e.g. `|s_lift[i]| <= 1 << 54`, guaranteeing `|1 + 2 * s_lift| + max_ew < Q64_P` with zero overflow).
- **Required Regression Test:** Forgery test solving `q_quot` mod $Q_{64}$ on a zero commitment and asserting `Err(...)`, plus boundary overflow test on `s_lift = i64::MAX / 2`.

### CRIT-5: Omitted Gadget-Reconstruction Factors ($256^{\ell_w-1}$ / $b_w$) & MSIS Under-Sizing
- **Locations:**
  - `crates/kestrel-pcs/src/params.rs:315-345, 675-775`
  - `crates/kestrel-pcs/src/tail/ultra/params.rs:194-242, 307, 420-455`
  - `crates/kestrel-pcs/src/tail/compact32/params.rs` & `compact36/params.rs`
  - `crates/kestrel-pcs/src/tail/mod.rs:30` (`core_svp_bits_generic`)
  - `crates/peregrine/src/lib.rs:226-260`
- **Vulnerability:**
  1. Packing $\ell_w$ base-$b$ digits of `w_folded` into `W_{i+1}` with only an $\ell_2$ check on `W_{i+1}` amplifies the extracted norm of `G_w(W_{i+1})` by $\sqrt{\sum_\ell b^{2\ell}} \approx b^{\ell_w-1}$ ($65{,}536\times$ for `Peregrine`'s $\ell_w=3$; $2^{40}\times$ for standalone 32-bit `ell_w=6`; $b_w \approx 151\times$ for `Tucked`). This factor was omitted from `extracted_msis_norm()` / `core_svp_bits()` and caused unsafe `stage_profile` rank auto-downgrades.
  2. Raw undecomposed 32-bit witnesses already have honest column $\ell_2$ norm $\approx 2^{39.2}$—too large for 128b PQ $\mathsf{MSIS}$ over $q_{64}$ at $\kappa \in \{5, 6\}$.
  3. In `Tucked` (`Ultra`) and `Compact32`, `b_mat` (`k2`) was sized on honest `beta_t` instead of verifier-enforced `beta_next`, and `leaf_a` used $2 \cdot \mathrm{op} \cdot \beta_{\mathrm{leaf}}$ instead of $8 \cdot \mathrm{op} \cdot \beta_{\mathrm{leaf}}$.
  4. `core_svp_bits_generic` did not return `(0.0, 0.0)` when `log2_beta >= log2_q`.
- **Fix:**
  1. Add a direct linear `Bin1Proj256` projection `y_w = Pi_w * G_w(W_{i+1})` (~0.6 KiB, folded into the exact same Bridge-$i$ sumcheck) certifying $\|G_w(W_{i+1}^*)\|_2 \le \mathrm{ef}\cdot\beta_{w,i}$ directly (checking no-wraparound $\sqrt{\sum b^{2\ell}} \cdot \mathrm{ef} \cdot \beta_{i+1} < q / 2$), completely eliminating the $b^{\ell_w-1}$ / $b_w$ blowup.
  2. Decompose standalone 32-bit input witnesses into 4 signed 8-bit bytes before Stage-0 `A_0` (matching `Akita dense_fp32` and `jolt-kestrel` `BaseFieldB8`), and split `Peregrine`'s 22-bit quotient $K$ into two small limbs (`K_lo`, `K_hi`).
  3. Size `k2` using `2 * ef * beta_next`, size `leaf_kappa` using `8 * op * leaf_beta`, remove unsafe `stage_profile` downgrades, and return `(0.0, 0.0)` from `core_svp_bits_generic` whenever `log2_beta >= log2_q`.

---

## Detailed High Findings

- **HIGH-1 (`kestrel-bin` Stage-1 MSIS slack):** `crates/kestrel-bin/src/protocol.rs:190` uses `Kn2Level` (`ext_w = 25`), pushing strict extracted Stage-1 norm above $P = 3.40 \times 10^8$ for `NP = 2` at $\mu \ge 24$. Fix: switch Stage-1 to `Bin1Proj2Level` (`ext_w = 6`), add `stage1_core_svp_bits()` asserting $\beta_{\mathrm{ext}} < P$, and use `NP = 3` where required for strict 128b PQ.
- **HIGH-2 (`Bin1` unbounded `u16` nonce grinding):** `talon-math/src/projections/bin1/{mod,single,two_level}.rs` and all verifier call sites accept any `nonce: u16` ($2^{16}$ trials), eroding a single-trial $2^{-128}$ bound to $2^{-112}$. Fix: enforce `nonce <= BIN1_MAX_NONCE` (`63` or `127`) in all verifiers and raise `BIN1_EXTRACTION_FACTOR` (e.g., `2.25 -> 2.50`, giving $128 \cdot 2^{-154.5} < 2^{-147} \ll 2^{-128}$; sync with `talon-lean`).
- **HIGH-3 (Remove all Tree-vSIS & flatten `Compact32`/`Compact36`):** Delete `MatrixMode::TreeVsis`, `Q64TreeAjtai` tree levels, `Q32ArityRoot`, and `Q32TreeAjtai`/`Q36TreeAjtai` tree levels; convert `Compact32` and `Compact36` to pure unstructured flat $\mathsf{MSIS}$ + SHAKE256 leaf digests.
- **HIGH-4 (`verify_split_with_seed_inner` empty stages):** `crates/kestrel-pcs/src/engine/verify.rs:46` never verifies `u_right` when `params.stages.is_empty()`. Fix: reject empty `params.stages` with `VerifyError::InvalidDimension`.
- **HIGH-5 (`peregrine::verify_streaming_i16` unvalidated range):** `crates/peregrine/src/streaming.rs:598` dispatches to AVX-512IFMA `dot_i16_avx512_ifma` assuming `[-6144, 6144]`; uncentered inputs silently overflow 52-bit IFMA lanes on x86\_64 while passing on ARM64 (consensus split). Fix: validate `-6144..=6144` on entry.
- **HIGH-6 (`jolt-kestrel` one-hot `K = 256` sentinel & `Ext2B8` tag):** `bridge.rs` / `jolt-kestrel/src/lib.rs:724-736` use `u8::MAX` (`255`) as absent sentinel, silently dropping hot row `k = 255` when `one_hot_k == 256`, and lack `k < k_len` / `num_cols <= 64` guards. Also `jolt-kestrel/src/lib.rs:319-330` misclassifies small `Ext2B8` polynomials (`num_vars <= 8`) as `BaseFieldB8`. Fix: switch `hot_indices` to `Vec<Vec<u16>>` (`u16::MAX` sentinel) with explicit bounds checks, and store `encoding_kind` directly in `KestrelOpeningPayload::Dense`.

---

## Verified Clean Inventory

The three adversarial auditors independently verified the following components clean (modulo the fixes above):
1. **Primes, irreducibility, roots of unity, and CRT constants:** `Q64_P`, `GOLDILOCKS_P`, `P2`, `Q32_P`, `Q36_P`, `IFMA_P0..P2`, non-residues, and all CRT inverses/products.
2. **Deterministic challenge-difference invertibility:** All nonzero $c - c'$ in $\mathcal{C}_{128}$ (mod $q_{64}$) and $\mathcal{C}_{64}$ (all 8 CRT slots $K_0$ mod $q_{32}$, resultant bound $2^{28} < q_{32}$).
3. **AVX-512IFMA / AVX-512BW / 50-bit Crandall RNS overflow margins:** Including `q64_flat_stream_comb_ifma_avx512` (52+12 IFMA contraction, `CHUNK = 1024`), 2-prime/3-prime switchover thresholds, and $S_{648}$ MACs.
4. **Projection transpose & verifier-eval exactness:** `Kn32x32`, `Kn2Level`, `Bin1Proj256`, `Bin1Proj2Level`, `StructuredKaneNelson`, `DeferredSknState` across power-of-two and non-power-of-two lengths.
5. **`Peregrine` Falcon-512 algebra & mod-$q_{64}$ non-wraparound** (for $N \le 2^{25}$), 3-limb Goldilocks negacyclic convolution (`ntt_ring.rs`), unified degree-3 sumcheck, and Epoch offload batching.
6. **`KestrelBin` $S_{648} \leftrightarrow \mathbb{F}_{2^{162}}^4$ embedding**, exact-64 CRT, and `Challenge162Signed` mod-2 injectivity.
7. **`Jolt-Kestrel` & `Aerie-Kestrel` commitment/transcript binding**, `FusedStage0` slot layout, and zero `TreeVsis` usage in downstream adapters.

---

## Phased Remediation Plan

- **Pass 1 (`talon-math`):** CRIT-2 (`Shake256` XOF), CRIT-3 (`checked_l2_norm_sq_i64`), HIGH-2 (`BIN1_MAX_NONCE` + factor), MED-2/4/5/6, LOW-1/2/3.
- **Pass 2 (`kestrel-pcs`):** HIGH-3 (remove all Tree-vSIS + flatten `C32`/`C36`), CRIT-1 (`u_z` pre-challenge commit), CRIT-5 (`y_w` on $G_w(W_{i+1})$ + Core-SVP sizing + 4-byte standalone helper), HIGH-4 (`verify_split`), HIGH-6 (`SparseOneHotWitness` `u16`), MED-1/3, LOW-5.
- **Pass 3 (`peregrine`, `kestrel-bin`, `jolt-kestrel`, `aerie-kestrel`, `talon-lean`):** CRIT-4 (`q_quot`/`s_lift`), CRIT-5 (`Peregrine` split $K$), HIGH-1 (`Bin1Proj2Level` Stage-1), HIGH-5 (`verify_streaming_i16`), HIGH-6 (`jolt-kestrel` `K=256` & `Ext2B8`), LOW-4/6, adversarial forgery regression tests for every Critical/High bug.
- **Pass 4 (Verification & Re-benchmark — Complete):** Full ARM64 + Zen 5 AVX-512IFMA debug/release CI (`fmt`, `clippy -D warnings`, `rustdoc -D warnings`, `#![forbid(unsafe_code)]` across protocol/CLI crates), fresh Zen 5 benchmark refresh across `talon-bench`, `aerie-kestrel`, and `lattice-jolt`, plus `birds-of-a-feather/` manuscript and `README.md` sync.
