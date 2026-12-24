# Security Policy

## Research Software Status

**Talon** is open-source cryptographic research software accompanying *Birds of a Feather Fold Together*. It has **not** yet completed an external third-party security audit and **must not be used in production** to protect real funds or consensus-critical systems.

We maintain a transparent internal adversarial audit log in [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) documenting all 23 internal findings, their remediations, and their adversarial forgery regression tests alongside verified-clean components.

## Cryptographic Assumptions & Verification Boundary

- **Target assumptions:** Pure standard unstructured Module-SIS ($\mathsf{MSIS}$) in the Random Oracle Model (`SHAKE256`), with zero CLT / Gaussian Johnson–Lindenstrauss heuristics and zero proximity-gap conjectures.
- **Formal verification:** The core non-asymptotic projection bounds (Kane–Nelson and $\mathrm{Bin}_1$), dense JL impossibility, linear-$\mathsf{MSIS}$ proof-size floor, and concrete Core-SVP parameter certifications are mechanically verified with zero `sorry`s and zero custom axioms in Lean 4 (`talon-lean`).
- **Ongoing work:** We are actively working toward formally verifying the complete interactive and non-interactive Kestrel protocol, its Fiat–Shamir compilation, and functional equivalence with our Rust prover and verifier.

## Reporting a Vulnerability

If you discover a cryptographic soundness bug, forgery vector, consensus split, arithmetic overflow, or wire-parsing vulnerability in Talon:

1. **Please do not open a public GitHub issue** for unpatched vulnerabilities.
2. Email **Prashanth Ramakrishna** at [`Prashanth@strobe.org`](mailto:Prashanth@strobe.org) with:
   - Affected crate, file path, and line numbers (plus commit SHA).
   - A minimal proof-of-concept or concrete attack description.
   - Expected vs. observed verifier behavior.
3. We aim to acknowledge reports within 48 hours and will coordinate disclosure once a fix and adversarial regression test are merged.
