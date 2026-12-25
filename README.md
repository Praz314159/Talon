<p align="center">
  <img src="assets/talon-plate.png" alt="Talon — Birds of a Feather Fold Together" width="840">
</p>

Pure-Rust, zero-dependency implementations of **Kestrel** (transparent prime-field lattice polynomial commitments), **Kestrel-Bin** (streaming binary-field commitments over $\mathbb{F}_{2^{162}}$), and **Peregrine** (single-field Falcon-512 signature aggregation), accompanying [*Birds of a Feather Fold Together*](https://eprint.iacr.org/2026/3585) (IACR ePrint 2026/3585).

---

## Workspace Architecture

```text
talon/
├── crates/
│   ├── talon-math/    # SIMD arithmetic core: DualNegacyclicNtt128, Crandall 2^64-59 sumcheck,
│   │                  # S_648 15-bit RNS NTT, VAES-512 / SHAKE256-x8 matrix expansion,
│   │                  # CLT-free KN(32,32) & Bin_1(256) projections, canonical wire codecs
│   ├── kestrel-pcs/   # Kestrel: flat unstructured MSIS PCS with O(1)-memory streaming commits
│   │                  # and selectable Fanned (fast verify) / Tucked (compact) opening tails
│   ├── kestrel-bin/   # Kestrel-Bin: split-root S_648 binary-field PCS over F_{2^162}
│   ├── peregrine/     # Peregrine: single-field Falcon-512 aggregation (Stream-C/P and Epoch)
│   └── talon-bench/   # Unified benchmark CLI reproducing standalone, binary, and Falcon sweeps
```

### Companion Repositories

| Repository | Role |
| :--- | :--- |
| [**Talon**](https://github.com/Praz314159/Talon) *(this repo)* | Core pure-Rust workspace (`talon-math`, `kestrel-pcs`, `kestrel-bin`, `peregrine`, `talon-bench`) |
| [**talon-lean**](https://github.com/Praz314159/talon-lean) | Zero-axiom Lean 4 + Mathlib mechanization of all modular projection theorems and the linear-MSIS floor |
| [**jolt-kestrel**](https://github.com/Praz314159/jolt-kestrel) | Drop-in Kestrel PCS adapter for Modular Lattice Jolt (14 RISC-V workloads) |
| [**aerie-kestrel**](https://github.com/Praz314159/aerie-kestrel) | Drop-in Kestrel PCS adapter for Aerie Falcon-512 signature aggregation |

---

## Design Guarantees

- **Zero third-party dependencies:** All library crates depend solely on Rust `std` and runtime-dispatched hardware intrinsics (`AVX-512F/DQ/BW/VL/IFMA/VAES` on `x86_64`, `NEON` on `aarch64`, with portable scalar fallbacks). All `unsafe` SIMD kernels are isolated inside `talon-math` behind zero-cost runtime capability tokens; every protocol and CLI crate enforces `#![forbid(unsafe_code)]`.
- **Standard unstructured assumptions only:** Commitments use flat unstructured Module-SIS over $R_q = \mathbb{Z}_q[Y]/(Y^{128}+1)$ ($q = 2^{64}-59$) and `SHAKE256` XOF transcripts (with an opt-in `BLAKE3` prehash path in `peregrine` for hash-parity ablations). Zero Tree-vSIS assumptions, zero offline witness-dependent schedule planners, and zero central-limit projection heuristics.
- **Decoupled opening tails:** `TailMode::Fanned` (direct $R_q$ opening for speed) and `TailMode::Tucked` (limb-bridged $32$-bit $\bar{R}_{\bar{q}}$ tail with $256$-row $\mathrm{Bin}_1$ resets for minimum wire size) open **byte-identical `KestrelCommitment` roots** without re-committing (`Compact36` and `Compact32` are retained for ablation studies).
- **Streaming narrow-value memory discipline:** Outer committing runs in $O(1)$ working memory with zero stored commitment key, streaming balanced $2{\times}16$-bit prime limbs, single-pass sparse one-hot lookup tables (`plan_fused_stage0` / `open_fused_one_hot_with_seed_ext`), and native `PackedS648` binary witnesses.
- **Canonical wire serialization:** Every commitment and proof type implements strict `to_bytes()` / `from_bytes()` checking canonical `< q` limbs, minimal bit widths, optimal Golomb-Rice parameters, bounded unary runs, and zero padding bits. Every proof size reported below is an exact `to_bytes().len()` measurement.

---

## Quick Start

Requires a current stable Rust toolchain (Edition 2024).

```bash
# Run the full test suite (all crates, SIMD-vs-scalar parity, canonical codecs, forgery tests)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release

# Standalone prime-field Kestrel (32-bit signed polynomials, Fanned / C36 / C32 / Tucked)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite rokoko --max-mu 28

# Streaming binary-field Kestrel-Bin (PackedS648, 2.72B bits at mu=24)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin --tail tucked --packed --max-mu 24
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin-r1 --tail tucked --packed --max-mu 24

# Single-field Falcon-512 aggregation in Peregrine (N = 256 .. 32,768)
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite peregrine
```

### Benchmark CLI Options

| Flag | Description |
| :--- | :--- |
| `--suite <name>` | `pcs`, `pcs-ab`, `rokoko`, `bin`, `bin-r1`, `peregrine`, or `all` |
| `--tail <mode>` | `fanned` (default), `tucked`, `compact36`, or `compact32` |
| `--threads <N>` | Pin worker count (e.g., `--threads 1` or `--threads 16`) |
| `--packed` | Benchmark native `BinaryWitness::PackedS648` streaming layout |
| `--profile` | Print per-phase timing breakdowns |
| `--max-mu <N>` | Cap $\log_2$ witness size for quick local smoke runs |

---

## Reference Benchmarks

Measured at commit `f302fc5` on a dedicated AWS `m8a.4xlarge` host (AMD EPYC 9R45 Zen 5, 16 vCPUs, AVX-512IFMA/BW/VAES, `RUSTFLAGS="-C target-cpu=native"`). Security columns report $\mathsf{MSIS}$ Core-SVP bits (classical / post-quantum; interactive soundness $\le 128\text{b}$). Peak RSS is measured externally via `/usr/bin/time -v`, and proof sizes are exact canonical wire bytes.

### Standalone Prime-Field Kestrel (32-bit Signed Polynomials)

| Variant | Size $M$ | Core-SVP (cl / PQ) | Proof | Setup | Commit (16t) | Total Prove (16t) | Verify (16t / 1t) | Peak RAM |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Kestrel-Fanned** ($\kappa=5$) | $2^{26}$ | `143.7 / 130.4b` | `89.58 KiB` | `0.1 ms` | `48.6 ms` | `165.6 ms` | `6.58 / 39.09 ms` | `0.43 GiB` |
| **Kestrel-Tucked** ($\kappa=5$) | $2^{26}$ | `142.5 / 129.3b` | `58.01 KiB` | `6.0 ms` | `47.3 ms` | `176.3 ms` | `9.24 / 50.76 ms` | `0.43 GiB` |
| **Kestrel-Fanned** ($\kappa=6$) | $2^{26}$ | `165.6 / 150.3b` | `94.95 KiB` | `0.1 ms` | `55.4 ms` | `176.1 ms` | `6.48 / 34.98 ms` | `0.43 GiB` |
| **Kestrel-Tucked** ($\kappa=6$) | $2^{26}$ | `161.2 / 146.3b` | `63.70 KiB` | `5.5 ms` | `51.9 ms` | `188.3 ms` | `8.40 / 47.60 ms` | `0.43 GiB` |
| **Kestrel-Fanned** ($\kappa=5$) | $2^{28}$ | `141.9 / 128.8b` | `90.18 KiB` | `0.1 ms` | `193.8 ms` | `401.2 ms` | `5.94 / 33.24 ms` | `1.30 GiB` |
| **Kestrel-Tucked** ($\kappa=5$) | $2^{28}$ | `141.6 / 128.5b` | `59.13 KiB` | `2.7 ms` | `178.1 ms` | `403.8 ms` | `8.68 / 46.95 ms` | `1.30 GiB` |
| **Kestrel-Fanned** ($\kappa=6$) | $2^{28}$ | `162.1 / 147.1b` | `95.18 KiB` | `0.1 ms` | `192.2 ms` | `400.3 ms` | `6.49 / 42.90 ms` | `1.30 GiB` |
| **Kestrel-Tucked** ($\kappa=6$) | $2^{28}$ | `161.2 / 146.3b` | `64.88 KiB` | `6.3 ms` | `183.6 ms` | `418.3 ms` | `10.14 / 56.85 ms` | `1.30 GiB` |

### Streaming Binary-Field Kestrel-Bin ($2^{24}$ Elements = 2.72B Bits / 340 MB, `PackedS648`)

| Preset | Extraction Model | Proof | Commit (16t) | Commit Rate | Total Prove (16t) | Verify (16t) | Peak RAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(2,3)}$ **Tucked** | `184 / 129b PQ` (universal) | `59.8 KiB` | `82.3 ms` | `4.13 GB/s` | `297.1 ms` | `7.51 ms` | `0.66 GiB` |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(2,2)}$ **Tucked** | `114b PQ` (random witness) | `58.7 KiB` | `60.6 ms` | `5.61 GB/s` | `245.6 ms` | `6.70 ms` | `0.66 GiB` |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(2,2)}$ **Fanned** | `114b PQ` (random witness) | `89.7 KiB` | `61.3 ms` | `5.54 GB/s` | `233.6 ms` | `4.81 ms` | `0.66 GiB` |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(1,3)}$ **Tucked** | `127b PQ` (rank-1 direct) | `59.7 KiB` | `69.6 ms` | `4.88 GB/s` | `241.7 ms` | `6.20 ms` | `0.57 GiB` |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(1,2)}$ **Tucked** | `100b PQ` (rank-1 direct) | `57.1 KiB` | `49.6 ms` | `6.85 GB/s` | `197.9 ms` | `7.05 ms` | `0.57 GiB` |
| $\mathbf{Kestrel}_{\mathbb{F}_2}^{(1,2)}$ **Fanned** | `100b PQ` (rank-1 direct) | `84.4 KiB` | `49.7 ms` | `6.84 GB/s` | `188.0 ms` | `3.86 ms` | `0.57 GiB` |

### Single-Field Falcon-512 Aggregation in Peregrine ($N = 32{,}768$ Signatures, `0.98 GiB` Peak RAM)

| Mode & Tail | Core-SVP (PQ) | Proof | Setup | Prove (16t) | Throughput | Verify (16t / 1t) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| **Peregrine-Tucked** (`Stream-C`, `SHAKE256`) | `129.8b` | `61.3 KiB` | `18.7 ms` | `466.2 ms` | `70.3K sig/s` | `11.0 / 74.8 ms` |
| **Peregrine-Tucked** (`Stream-C`, `BLAKE3`) | `129.8b` | `61.3 KiB` | `18.7 ms` | `464.6 ms` | `70.5K sig/s` | `11.2 / 76.8 ms` |
| **Peregrine-Tucked** (`Stream-P`) | `129.8b` | `61.4 KiB` | `18.7 ms` | `477.8 ms` | `68.6K sig/s` | `12.9 / 85.7 ms` |
| **Peregrine-Tucked** (`Epoch`) | `129.6b` | `61.9 KiB` | `18.7 ms` | `482.9 ms` | `67.9K sig/s` | `8.53 / 47.6 ms` |
| **Peregrine-Fanned** (`Stream-C`) | `130.6b` | `95.0 KiB` | `0.1 ms` | `458.2 ms` | `71.5K sig/s` | `8.70 / 52.5 ms` |
| **Peregrine-Fanned** (`Stream-P`) | `130.6b` | `95.1 KiB` | `0.1 ms` | `452.0 ms` | `72.5K sig/s` | `10.0 / 63.4 ms` |
| **Peregrine-Fanned** (`Epoch`) | `130.4b` | `95.5 KiB` | `0.1 ms` | `447.6 ms` | `73.2K sig/s` | `5.88 / 26.1 ms` |

---

## Security, Verification & Contributing

- **Formal verification:** Every modular projection theorem and concrete $2^{-128}$ parameter bound (`Bin_1`, `Bin_1^(2)`, `KN(32,32)`, `KN^(2)`, 128-nonce resampling union bounds, and the linear-MSIS AM-GM floor) is mechanized in Lean 4 with zero `sorry`s and zero custom axioms in [`talon-lean`](https://github.com/Praz314159/talon-lean).
- **Security policy & audit log:** See [`SECURITY.md`](SECURITY.md) for how to report findings (via our [Security Finding](.github/ISSUE_TEMPLATE/security_finding.yml) issue template) and the full internal audit ledger (23/23 findings verified fixed with adversarial forgery regression tests), plus [`CONTRIBUTING.md`](CONTRIBUTING.md) / [`AGENTS.md`](AGENTS.md) for engineering invariants and CI gates.

---

## Citation

If you use Talon or build on Kestrel, Kestrel-Bin, or Peregrine in your work, please cite [*Birds of a Feather Fold Together*](https://eprint.iacr.org/2026/3585):

```bibtex
@misc{cryptoeprint:2026/3585,
      author = {Prashanth Ramakrishna},
      title = {Birds of a Feather Fold Together},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/3585},
      year = {2026},
      url = {https://eprint.iacr.org/2026/3585}
}
```

---

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
