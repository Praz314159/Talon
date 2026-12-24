# Talon

**SIMD-accelerated post-quantum lattice polynomial commitments and Falcon-512 signature aggregation in pure, zero-dependency Rust.**

Companion implementation for *Birds of a Feather Fold Together*.

## Workspace Architecture

```text
talon/
├── crates/
│   ├── talon-math/    # SIMD Lattice-ZK math engine (DualNegacyclicNtt128, Crandall 2^64-59
│   │                  # sumcheck, S648 binary-LUT NTT, AVX-512 KN(32,32) & Bin1(256) projections,
│   │                  # SHAKE256, Golomb–Rice & canonical bit-packed wire codecs)
│   ├── kestrel-pcs/   # Kestrel: transparent linear-time prime-field PCS with shared commitments
│   │                  # and selectable Fanned (fast verify) / Tucked (minimum-size) opening tails
│   ├── kestrel-bin/   # Kestrel-Bin: O(log M)-RAM streaming binary-field PCS over F_{2^162} & S_648
│   ├── peregrine/     # Peregrine: single-field Falcon-512 post-quantum consensus signature aggregation
│   └── talon-bench/   # Unified CLI reproducing all Kestrel, Kestrel-Bin, and Peregrine benchmarks
```

### Design Principles
- **Zero third-party dependencies:** Pure Rust `std` plus runtime-dispatched hardware intrinsics (`AVX-512F/DQ/BW/VL/IFMA`, `NEON`). All `unsafe` SIMD kernels are isolated inside `talon-math` behind zero-cost runtime capability tokens; every protocol and CLI crate (`kestrel-pcs`, `kestrel-bin`, `peregrine`, `talon-bench`) enforces `#![forbid(unsafe_code)]`.
- **One commitment, two Pareto-optimal tails:** `TailMode::Fanned` (direct single-modulus $q_{64}$ tail — fastest prove and millisecond verification) and `TailMode::Tucked` (32-bit `Bin1` + short-inverse + Golomb–Rice tail — minimum linear Module-SIS proof footprint) share **byte-identical `KestrelCommitment`s** (with `Compact36`/`Compact32` retained for ablation studies).
- **Canonical binary wire codecs:** Every commitment and proof (`KestrelCommitment`, `KestrelProof`, `KestrelBinCommitment`, `KestrelBinProof`, `StreamingProof`, `EpochProof`) implements strict `to_bytes()` / `from_bytes()` with canonical `< p` checks, exact bit-packing, and zero-padding enforcement. Reported proof sizes are exact serialized byte lengths.
- **Pure library APIs:** Explicit `ProverConfig` thread control, structured `VerifyError` enums, and structured profiling outputs—no hidden environment-variable or `stderr` side effects.
- **First-class linear homomorphism, fused Stage-0 packing & streaming:** `KestrelCommitment::combine_add` supports homomorphic batching/folding, `plan_fused_stage0` / `open_fused_one_hot_with_seed_ext` packs sparse one-hot + dense auxiliary polynomials into a single proof, and `BinaryWitness::PackedS648` enables zero-transpose streaming over compact `162`-bit binary witnesses.

## Quick Start

```bash
# Run the full test suite (all crates + canonical wire roundtrips + forgery tests)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release

# Run unified benchmarks
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite rokoko --max-mu 28
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin --tail tucked --packed --max-mu 24
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin-r1 --tail tucked --packed --max-mu 24
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite peregrine
```

### Benchmark Options
- `--suite pcs|pcs-ab|rokoko|bin|bin-r1|peregrine|all` — select benchmark suite
- `--tail fanned|tucked|compact36|compact32` — select opening tail mode (defaults to `fanned`; `rokoko` and `peregrine` sweep modes)
- `--threads N` — pin worker thread count (e.g., `--threads 1` or `--threads 16`)
- `--packed` — also benchmark native `S648`-packed binary witnesses (`BinaryWitness::PackedS648`)
- `--profile` — print structured per-phase timing breakdowns
- `--max-mu N` — cap log witness size for quick local smoke runs

## Headline Benchmarks (AMD EPYC 9R45 Zen 5 AVX-512, 16 vCPUs, Exact `to_bytes()` Sizes)

All rows below are measured on the post-audit flat-$\mathsf{MSIS}$ implementation (`SHAKE256` XOF, pre-challenge $\bm u_{z,i}$, direct $\bm y_w$, checked norms, bounded resampling nonces). Security cells report $\mathsf{MSIS}$ Core-SVP bits (classical / PQ; interactive soundness $\le 128\text{b}$).

| System | Workload | Security (cl / PQ) | Proof (wire) | Setup | Commit | Total Prove | Verify (16t / 1t) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Kestrel-Tucked`** (`P160`) | $2^{26}$ (32-bit signed, $2{\times}16\text{b}$) | `141.3 / 128.3b` | **`58.34 KiB`** | `11.2 ms` | `105.2 ms` | `404.2 ms` | `11.5 / 92.0 ms` |
| **`Kestrel-Fanned`** (`P160`) | $2^{26}$ (32-bit signed, $2{\times}16\text{b}$) | `143.1 / 129.8b` | `96.74 KiB` | **`<0.1 ms`** | `106.4 ms` | **`368.7 ms`** | **`7.89 / 42.4 ms`** |
| **`Kestrel-Tucked`** (`P160`) | $2^{28}$ (32-bit signed, $2{\times}16\text{b}$) | `142.5 / 129.3b` | **`60.01 KiB`** | `5.7 ms` | `512.3 ms` | `1068.0 ms` | `14.7 / 138.7 ms` |
| **`Kestrel-Tucked`** (`P192`) | $2^{28}$ (32-bit signed, $2{\times}16\text{b}$) | `160.6 / 145.8b` | `63.04 KiB` | `15.8 ms` | `541.9 ms` | `1116.5 ms` | `15.4 / 131.7 ms` |
| **`Kestrel-Fanned`** (`P160`) | $2^{28}$ (32-bit signed, $2{\times}16\text{b}$) | `148.3 / 134.6b` | `96.88 KiB` | **`<0.1 ms`** | `508.4 ms` | **`1017.9 ms`** | **`9.24 / 65.7 ms`** |
| **`Kestrel-Tucked`** (`P160`) | $2^{26}$ (8-bit small-norm) | `142.8 / 129.6b` | **`52.35 KiB`** | `5.5 ms` | `36.3 ms` | `144.0 ms` | `8.13 / 55.4 ms` |
| **`Kestrel-Fanned`** (`P160`) | $2^{26}$ (8-bit small-norm) | `149.5 / 135.7b` | `95.92 KiB` | **`<0.1 ms`** | `36.7 ms` | **`122.6 ms`** | **`6.16 / 28.9 ms`** |
| **`Kestrel-Tucked`** (`P160`) | $2^{28}$ (8-bit small-norm) | `141.3 / 128.3b` | **`58.12 KiB`** | `11.0 ms` | `134.0 ms` | `465.0 ms` | `15.5 / 104.0 ms` |
| **`Kestrel-Fanned`** (`P192`) | $2^{28}$ (8-bit small-norm) | `161.2 / 146.3b` | `103.60 KiB` | **`<0.1 ms`** | `131.7 ms` | **`392.2 ms`** | **`7.21 / 61.2 ms`** |
| **`Kestrel-Bin` v2 3p Tucked** (`PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | `183.6b` Stg-1 / `129.3b` PQ | `89.2 KiB` | — | `112.9 ms` (`3.01 GB/s`) | `617.7 ms` | `30.2 ms` |
| **`Kestrel-Bin` v2 2p Tucked** (`PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | `114.2b` Stg-1 / `129.3b` PQ | **`86.2 KiB`** | — | `80.6 ms` (`4.21 GB/s`) | `591.0 ms` | `26.5 ms` |
| **`Kestrel-Bin` R1-2p Tucked** (`PackedS648`, direct) | $2^{24}$ (`2.72B` bits / 340 MB) | `116.3b` Stg-2 PQ (direct Stg-1) | `78.9 KiB` | — | `60.2 ms` (`5.64 GB/s`) | `404.4 ms` | `24.0 ms` |
| **`Kestrel-Bin` R1-2p Fanned** (`PackedS648`, direct) | $2^{24}$ (`2.72B` bits / 340 MB) | `117.1b` Stg-2 PQ (direct Stg-1) | `111.9 KiB` | — | **`54.0 ms` (`6.29 GB/s`)** | **`335.3 ms`** | `17.5 ms` |
| **`Peregrine-Tucked`** (`Stream-C`) | `32,768` Falcon-512 sigs | `142.2 / 129.1b` | **`62.72 KiB`** | `17.4 ms` | — | `650.3 ms` (`50.4K/s`) | `12.8 / 92.0 ms` |
| **`Peregrine-Tucked`** (`Stream-P`) | `32,768` Falcon-512 sigs | `142.2 / 129.1b` | `62.76 KiB` | `17.4 ms` | — | `623.0 ms` (`52.6K/s`) | `15.9 / 111.4 ms` |
| **`Peregrine-Tucked`** (`Epoch`, 0 raw PKs) | `32,768` Falcon-512 sigs | `141.3 / 128.3b` | `65.60 KiB` | `17.4 ms` | — | `981.9 ms` (`33.4K/s`) | `11.9 / 91.2 ms` |
| **`Peregrine-Fanned`** (`Stream-C`) | `32,768` Falcon-512 sigs | `142.2 / 129.1b` | `103.00 KiB` | **`0.1 ms`** | — | `624.9 ms` (`52.4K/s`) | `9.16 / 58.3 ms` |
| **`Peregrine-Fanned`** (`Stream-P`) | `32,768` Falcon-512 sigs | `142.2 / 129.1b` | `102.95 KiB` | **`0.1 ms`** | — | **`608.3 ms` (`53.9K/s`)** | `11.7 / 73.3 ms` |
| **`Peregrine-Fanned`** (`Epoch`, 0 raw PKs) | `32,768` Falcon-512 sigs | `157.4 / 142.8b` | `103.93 KiB` | **`0.1 ms`** | — | `986.8 ms` (`33.2K/s`) | **`8.65 / 42.4 ms`** |

*All proof sizes above are exact canonical wire byte lengths (`proof.to_bytes().len()`), verified via strict round-trip deserialization.*

## Contributing, Security & CI

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), [SECURITY.md](SECURITY.md), and the completed internal adversarial audit report in [SECURITY_AUDIT.md](SECURITY_AUDIT.md) (23/23 findings remediated with adversarial regression tests).

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
