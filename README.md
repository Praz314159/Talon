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
- **Zero third-party dependencies:** Pure Rust `std` plus runtime-dispatched hardware intrinsics (`AVX-512F/DQ/BW/VL/IFMA`, `NEON`). Fast builds, clean auditability.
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
- `--suite pcs|rokoko|bin|bin-r1|peregrine|all` — select benchmark suite
- `--tail fanned|tucked|compact36|compact32` — select opening tail mode (defaults to `fanned`; `rokoko` and `peregrine` sweep modes)
- `--threads N` — pin worker thread count (e.g., `--threads 1` or `--threads 16`)
- `--packed` — also benchmark native `S648`-packed binary witnesses (`BinaryWitness::PackedS648`)
- `--profile` — print structured per-phase timing breakdowns
- `--max-mu N` — cap log witness size for quick local smoke runs

## Headline Benchmarks (AMD EPYC 9R45 Zen 5 AVX-512, 16 vCPUs, Exact `to_bytes()` Sizes)

| System | Workload | Security (cl / PQ) | Proof (wire) | Setup | Commit | Total Prove | Verify (16t / 1t) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Kestrel-Tucked`** (`P160`) | $2^{26}$ (32-bit dense) | `144.5 / 131.2b` | **`42.23 KiB`** | `9.0 ms` | `31.0 ms` | `212.1 ms` | `8.44 / 48.9 ms` |
| **`Kestrel-Fanned`** (`P160`) | $2^{26}$ (32-bit dense) | `134.6 / 122.2b` | `95.39 KiB` | `12.2 ms` | `33.7 ms` | **`182.5 ms`** | **`2.92 / 7.58 ms`** |
| **`Kestrel-Tucked`** (`P160`) | $2^{28}$ (32-bit dense) | `141.6 / 128.5b` | **`46.91 KiB`** | `10.9 ms` | `124.0 ms` | `477.9 ms` | `6.78 / 36.9 ms` |
| **`Kestrel-Tucked`** (`P192`) | $2^{28}$ (32-bit dense) | `160.9 / 146.0b` | `48.58 KiB` | `12.9 ms` | `144.0 ms` | `513.5 ms` | `7.69 / 41.7 ms` |
| **`Kestrel-Fanned`** (`P160`) | $2^{28}$ (32-bit dense) | `128.2 / 116.3b` | `96.70 KiB` | `11.6 ms` | `122.1 ms` | **`422.6 ms`** | **`3.13 / 8.98 ms`** |
| **`Kestrel-Bin` v2 Tucked** (`PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | `120b+` Stg-1 / `128.5b` PQ | **`79.1 KiB`** | — | `80.4 ms` (`4.23 GB/s`) | `539.6 ms` | `18.5 ms` |
| **`Kestrel-Bin` R1-2p Tucked** (`PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | `100b` Stg-1 / `128.5b` PQ | **`76.0 KiB`** | — | **`53.7 ms` (`6.32 GB/s`)** | **`370.5 ms`** | `17.1–18.7 ms` |
| **`Peregrine-Tucked`** (`Stream-C`) | `32,768` Falcon-512 sigs | `144.5 / 131.2b` | **`49.29 KiB`** | **`18.0 ms`** | — | `741.4 ms` (`44.2K/s`) | `11.8 / 73.1 ms` |
| **`Peregrine-Tucked`** (`Epoch`, 0 raw PKs) | `32,768` Falcon-512 sigs | `144.5 / 131.2b` | `49.52 KiB` | **`18.0 ms`** | — | `996.0 ms` (`32.9K/s`) | `9.89 / 55.9 ms` |
| **`Peregrine-Fanned`** (`Stream-C`) | `32,768` Falcon-512 sigs | `176.4 / 160.1b` | `114.27 KiB` | `64.6 ms` | — | **`703.8 ms` (`46.6K/s`)** | `8.05 / 33.0 ms` |
| **`Peregrine-Fanned`** (`Epoch`, 0 raw PKs) | `32,768` Falcon-512 sigs | `176.4 / 160.1b` | `114.85 KiB` | `64.6 ms` | — | `953.0 ms` (`34.4K/s`) | **`5.60 / 16.6 ms`** |

*All proof sizes above are exact canonical wire byte lengths (`proof.to_bytes().len()`), verified via strict round-trip deserialization.*

## Contributing, Security & CI

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), [SECURITY.md](SECURITY.md), and the live adversarial audit tracker in [SECURITY_AUDIT.md](SECURITY_AUDIT.md) for code quality standards, formatting, cryptographic invariants, and known findings queued for remediation.

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
