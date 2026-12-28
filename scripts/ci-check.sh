#!/usr/bin/env bash
# Local mirror of `.github/workflows/ci.yml` using the exact toolchain pinned in
# `rust-toolchain.toml`. Run before pushing any PR so local green == CI green.
#
# Usage:
#   ./scripts/ci-check.sh          # Full CI parity (lints + x86_64 AVX-512 + docs + tests + CLI smoke)
#   ./scripts/ci-check.sh --lint   # Fast pre-commit check (skip debug/release test execution)
set -euo pipefail

cd "$(dirname "$0")/.."

LINT_ONLY=0
if [[ "${1:-}" == "--lint" ]]; then
  LINT_ONLY=1
fi

echo "==> Toolchain: $(rustc --version)"
echo "==> [1/6] Formatting check"
cargo fmt --all -- --check

echo "==> [2/6] Workspace check & Clippy (native)"
RUSTFLAGS="-D warnings" cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings

echo "==> [3/6] x86_64 AVX-512 cross-check & Clippy"
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512ifma,+avx512vl,+avx512bw -D warnings" \
  cargo check --target x86_64-unknown-linux-gnu --workspace --all-targets
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+avx512f,+avx512dq,+avx512ifma,+avx512vl,+avx512bw -D warnings" \
  cargo clippy --target x86_64-unknown-linux-gnu --workspace --all-targets -- -D warnings

echo "==> [4/6] Rustdoc check (zero warnings)"
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

if [[ "${LINT_ONLY}" -eq 1 ]]; then
  echo "OK: all lint/check gates passed (--lint mode)."
  exit 0
fi

echo "==> [5/6] Release workspace tests"
cargo test --workspace --release

echo "==> [6/6] talon-bench CLI smoke tests"
cargo run --release -p talon-bench -- --suite rokoko --max-mu 20
cargo run --release -p talon-bench -- --suite pcs-ab --max-mu 20
cargo run --release -p talon-bench -- --suite bin --tail tucked --max-mu 20 --packed
cargo run --release -p talon-bench -- --suite peregrine --max-mu 20
echo "OK: full local CI parity passed."
