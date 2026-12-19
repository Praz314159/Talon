# Talon

**SIMD-accelerated post-quantum lattice polynomial commitments and Falcon-512 signature aggregation in pure, zero-dependency Rust.**

Companion implementation for *Birds of a Feather Fold Together*.

## Workspace Architecture

```text
talon/
├── crates/
│   ├── talon-math/    # SIMD Lattice-ZK math engine (S648 binary-LUT NTT, DualNegacyclicNtt128,
│   │                  # Crandall 2^64-59 sumcheck, AVX-512 KN(32,32) sparse JL, SHAKE256, wire codecs)
│   ├── kestrel-pcs/   # Kestrel: k-stage linear-time prime-field PCS with KN denominator reset
│   ├── kestrel-bin/   # Kestrel-Bin: O(log M)-RAM streaming binary-field PCS over F_{2^162} & S_648
│   ├── peregrine/     # Peregrine: Falcon-512 post-quantum consensus signature aggregation
│   └── talon-bench/   # Unified CLI reproducing all PCS, binary PCS, and Peregrine benchmarks
```

### Design Principles
- **Zero third-party dependencies:** Pure Rust `std` (plus hardware intrinsics gated behind runtime feature detection). Fast builds, trivial cryptographic auditability.
- **Canonical binary wire codecs:** Every commitment and proof (`KestrelCommitment`, `KestrelProof`, `KestrelBinCommitment`, `KestrelBinProof`, `PeregrineProof`, `EpochPeregrineProof`) implements strict `to_bytes()` / `from_bytes()` with canonical `< p` checks, exact bit-packing, and zero-padding enforcement. Reported proof sizes are exact serialized byte lengths.
- **Pure library APIs:** Explicit `ProverConfig` thread control, structured `VerifyError` enums, and structured `CommitProfile` / `OpenProfile` structs—no hidden environment-variable or `stderr` side effects.
- **First-class linear homomorphism & streaming:** `KestrelCommitment::combine_add` supports homomorphic batching/folding, and `BinaryWitness::PackedS648` enables zero-transpose streaming over compact `162`-bit binary witnesses.

## Quick Start

```bash
# Run the full test suite (all crates + canonical wire roundtrips + forgery tests)
RUSTFLAGS="-C target-cpu=native" cargo test --workspace --release

# Run unified benchmarks
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite pcs
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin --profile
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite bin-r1 --packed --profile
RUSTFLAGS="-C target-cpu=native" cargo run --release -p talon-bench -- --suite peregrine
```

### Benchmark Options
- `--suite pcs|bin|bin-r1|peregrine|all` — select benchmark suite
- `--threads N` — pin worker thread count (e.g., `--threads 1` or `--threads 16`)
- `--packed` — also benchmark native `S648`-packed binary witnesses (`BinaryWitness::PackedS648`)
- `--profile` — print structured per-phase timing breakdowns
- `--max-mu N` — cap log witness size for quick local smoke runs

## Headline Benchmarks (AMD EPYC 9R45 Zen 5 AVX-512, Exact `to_bytes()` Sizes)

| System | Workload | Security | Proof (wire) | Commit | Open | Total Prove | Verify |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`Kestrel`** (`16c`) | $2^{24}$ (`P160`, 16.8M scalars) | 138b PQ | `88.0 KiB` | `46.7 ms` | `85.7 ms` | `132.4 ms` | `12.40 ms` |
| **`Kestrel`** (`16c`) | $2^{26}$ (`P160`, 67.1M scalars) | 158b PQ | `96.0 KiB` | `164.3 ms` | `154.8 ms` | `319.2 ms` | `14.07 ms` |
| **`Kestrel-Bin` v2** (`16c`, `PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | 120b PQ | `116.4 KiB` | `93.9 ms` (`3.62 GB/s`) | `506.1 ms` | `600.0 ms` | `22.93 ms` |
| **`Kestrel-Bin` R1-3p*** (`16c`, `PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | 101b strict / 127b direct PQ | `115.1 KiB` | `104.5 ms` (`3.25 GB/s`) | `359.3 ms` | `463.8 ms` | `22.31 ms` |
| **`Kestrel-Bin` R1-2p*** (`16c`, `PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | 100b PQ direct | `113.5 KiB` | **`76.6 ms` (`4.44 GB/s`)** | `337.4 ms` | **`414.0 ms`** | `22.14 ms` |
| **`Kestrel-Bin` R1-2p*** (`1c`, `PackedS648`) | $2^{24}$ (`2.72B` bits / 340 MB) | 100b PQ direct | `113.5 KiB` | `825.0 ms` (`412 MB/s`) | `1.94 s` | `2.76 s` | `37.70 ms` |
| **`Peregrine`** (`16c` Zen 5, Epoch mode) | 32,768 Falcon-512 sigs | 132b PQ | `62.8 KiB` | — | — | `1013.9 ms` (`32.3K/s`) | `18.97 ms` |
| **`Peregrine`** (`M3 Pro`, Epoch mode) | 32,768 Falcon-512 sigs | 132b PQ | `62.8 KiB` | — | — | `909.1 ms` (`36.0K/s`) | `10.92 ms` |

*All proof sizes above are exact canonical wire byte lengths (`proof.to_bytes().len()`), verified via round-trip deserialization.*

## License

Dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
