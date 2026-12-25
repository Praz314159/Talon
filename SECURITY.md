# Security Policy

## Research Software Status

**Talon** is open-source cryptographic research software accompanying *Birds of a Feather Fold Together*. It has **not** yet undergone an independent third-party security audit and **must not be used in production** to protect real funds or consensus-critical systems.

We maintain a transparent, standardized internal audit log in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) recording every confirmed finding (23/23 verified fixed), its exploit vector, remediation commit(s), and adversarial regression tests.

---

## Reporting a Vulnerability

If you discover a cryptographic soundness bug, forgery vector, parameter-sizing error, consensus split, arithmetic overflow, or canonical wire-parsing vulnerability in Talon or its adapters:

1. **Do not open a public GitHub issue or pull request** for an unpatched vulnerability.
2. Report it privately using either:
   - **GitHub Private Vulnerability Reporting** via the repository's **Security → Advisories → Report a vulnerability** flow, or
   - Direct email to **Prashanth Ramakrishna** at [`Prashanth@strobe.org`](mailto:Prashanth@strobe.org).
3. Include enough detail to reproduce the issue quickly:
   - Affected repository, crate, file path, line numbers, and commit SHA.
   - A minimal proof-of-concept, forged payload, or concrete attack description.
   - Expected vs. observed prover/verifier behavior (and CPU architecture if SIMD-specific).

### Response & Coordinated Disclosure

- **Acknowledgement:** within **48 hours** of receipt.
- **Initial triage & severity assessment:** within **7 days**.
- **Remediation & disclosure:** once a fix and an adversarial regression test are merged and verified across scalar, ARM64 NEON, and x86\_64 AVX-512 builds, we will coordinate public disclosure and log the finding in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) under an external ID (`EXT-YYYY-NNN`), with reporter attribution if desired.

---

## How Findings Are Tracked

Every confirmed security finding—whether found internally or reported externally—is logged in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) following the standardized schema and status lifecycle defined there:

- **Lifecycle:** `Open` → `In Progress` → `Fixed` → `Verified`.
- **Closure bar:** No finding is marked **`Verified`** until (1) the patch commit is merged, (2) a targeted adversarial regression test rejects the exploit in both debug and release modes across supported architectures, and (3) any affected formal bounds in [`talon-lean`](https://github.com/Praz314159/talon-lean) or the paper are brought into sync.

---

## Cryptographic Assumptions & Verification Boundary

- **Assumptions:** Standard flat unstructured Module-SIS ($`\mathsf{MSIS}`$) in the Random Oracle Model (`SHAKE256`, with outer flat $`R_q`$ matrix tiles expanded via `SHAKE256`-keyed FIPS-197 `AES-128-CTR`), with zero central-limit / Gaussian Johnson–Lindenstrauss heuristics and zero proximity-gap conjectures.
- **Formal verification:** The modular projection foundation (dense $`\mathrm{Bin}_1`$, composed $`\mathrm{Bin}_1^{(2)}`$, flat and Kronecker-composed Kane–Nelson, 128-nonce resampling union bounds, dense $`\ell_\infty`$ impossibility, RoKoko Conjecture 1) and the Double AM–GM linear-$`\mathsf{MSIS}`$ proof-size floor are mechanized in Lean 4 with zero `sorry`s and zero custom axioms in [`talon-lean`](https://github.com/Praz314159/talon-lean) (`Talon/`).
- **Testing boundary:** Interactive reductions, ring/SIMD arithmetic, and canonical wire codecs are covered by differential scalar-vs-SIMD tests, NIST FIPS-197/202 vectors, and adversarial tamper/forgery tests across all crates (`#![forbid(unsafe_code)]` enforced in all protocol and CLI crates). Mechanizing the complete interactive Kestrel reduction and Rust equivalence remains ongoing work.
