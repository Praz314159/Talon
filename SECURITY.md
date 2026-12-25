# Security Policy

## Research Software Status

**Talon** is open-source cryptographic research software accompanying *Birds of a Feather Fold Together*. It has **not** yet undergone an independent third-party security audit and **must not be used in production** to protect real funds or consensus-critical systems.

Because Talon is open-source research software, we handle security and soundness findings **transparently in the open**. All internal findings (23/23 verified fixed) and future external findings are tracked in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md).

---

## Reporting a Security or Soundness Finding

If you find a cryptographic soundness bug, forgery vector, parameter-sizing error, cross-ISA consensus split, arithmetic overflow, or canonical wire-parsing bug:

1. **Open a public GitHub Issue** using the **[Security / Soundness Finding](.github/ISSUE_TEMPLATE/security_finding.yml)** template (`[Security]: <short title>`, label `security`).
2. Include the following structured fields so the issue can be reproduced and logged cleanly:
   - **Proposed Severity:** `Critical`, `High`, `Medium`, or `Low` (see [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md#severity-scale)).
   - **Affected Component(s):** crate(s), adapter(s), `talon-lean` module, or paper section.
   - **Commit SHA & Location:** exact commit hash, file path(s), and line numbers.
   - **Vulnerability & Exploit Vector:** root cause and concrete attack or invariant bypass.
   - **Minimal Reproduction / PoC:** failing unit test, minimal Rust snippet, forged payload, or exact commands (note CPU architecture if SIMD-specific).
   - **Expected vs. Observed Behavior:** what the verifier or estimator should reject vs. what it currently accepts.
   - **Suggested Remediation *(optional)*:** proposed fix or Lean/paper adjustment.

---

## Triage & Audit Lifecycle

Once an issue is opened, it follows the standardized lifecycle documented in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md#audit-logging-standard--lifecycle):

1. **Confirmation & Logging (`Open`):** Confirmed findings are assigned the next external canonical ID (`EXT-YYYY-NNN`) and added to [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) linking back to the GitHub issue (with reporter attribution).
2. **Remediation (`In Progress` → `Fixed`):** The fix PR references the finding ID and includes a targeted adversarial regression test demonstrating rejection of the concrete exploit (not just random bit-flips).
3. **Closure (`Verified`):** A finding is marked **`Verified`** and its GitHub issue closed only after the fix commit is merged, the adversarial regression test passes in debug and release builds across ARM64 NEON and x86\_64 AVX-512, and any affected bounds in [`talon-lean`](https://github.com/Praz314159/talon-lean) or the paper are synced.

---

## Cryptographic Assumptions & Verification Boundary

- **Assumptions:** Standard flat unstructured Module-SIS ($`\mathsf{MSIS}`$) in the Random Oracle Model (`SHAKE256`, with outer flat $`R_q`$ matrix tiles expanded via `SHAKE256`-keyed FIPS-197 `AES-128-CTR`), with zero central-limit / Gaussian Johnson–Lindenstrauss heuristics and zero proximity-gap conjectures.
- **Formal verification:** The modular projection foundation (dense $`\mathrm{Bin}_1`$, composed $`\mathrm{Bin}_1^{(2)}`$, flat and Kronecker-composed Kane–Nelson, 128-nonce resampling union bounds, dense $`\ell_\infty`$ impossibility, RoKoko Conjecture 1) and the Double AM–GM linear-$`\mathsf{MSIS}`$ proof-size floor are mechanized in Lean 4 with zero `sorry`s and zero custom axioms in [`talon-lean`](https://github.com/Praz314159/talon-lean) (`Talon/`).
- **Testing boundary:** Interactive reductions, ring/SIMD arithmetic, and canonical wire codecs are covered by differential scalar-vs-SIMD tests, NIST FIPS-197/202 vectors, and adversarial tamper/forgery tests across all crates (`#![forbid(unsafe_code)]` enforced in all protocol and CLI crates). Mechanizing the complete interactive Kestrel reduction and Rust equivalence remains ongoing work.
