//! Scientific-hygiene CSV benchmarking subcommands for `talon-bench`
//! (`Kestrel` 8-bit/32-bit/threads, `Kestrel-Bin`, and `Peregrine + Kestrel` on honest `fn-dsa 0.3.0`).
//!
//! Enforces strict, reproducible scientific-hygiene measurement discipline:
//! - FIPS-197 AES-256-CTR PRG (`talon` `main`)
//! - Warmup + median of `reps` / `ver_reps`
//! - `to_bytes()` included in `open_ms`/`prove_16t_s`; `from_bytes()` included in every verify
//! - Hard 1-thread OS isolation (`run_strict_1t`) for all `ver_1t` timings
//! - Safe Linux `VmHWM` / macOS `ps` peak RSS + multi-scale isolation warnings
//! - Distinct honest `fn-dsa 0.3.0` signatures (`--corpus-size 0` default)

mod bin;
mod common;
mod pcs;
mod peregrine;

fn print_csv_usage() {
    eprintln!(
        "\
talon-bench csv-* — Scientific-hygiene CSV benchmark subcommands

SUBCOMMANDS:
  csv-pcs-8bit       8-bit Kestrel PCS sweep & --commit-only RSS (pcs_8bit_sweep.csv schema)
  csv-pcs-32bit      32-bit Kestrel PCS sweep & --commit-only RSS (pcs_32bit_sweep.csv schema)
  csv-threads        Multi-thread scaling sweep at log_m (pcs_thread_scaling.csv schema)
  csv-kestrel-bin    Multi-billion-bit Kestrel-Bin sweep (bin_pcs_sweep.csv schema)
  csv-peregrine-32k  Honest fn-dsa 0.3.0 Peregrine+Kestrel (peregrine_32k.csv schema)

COMMON OPTIONS:
  --scales <csv>       Comma-separated log_m values
  --log-m <n>          Single witness scale log2(M)
  --tails <csv>        Subset of tucked,fanned (default tucked,fanned)
  --reps <n>           Measured prover repetitions (median reported; default 3)
  --ver-reps <n>       Measured verifier repetitions (median reported; default 7)
  --warmup <n>         Unmeasured warmup runs (default 1)
  --commit-only        Measure streaming commit throughput + peak RSS only
  --threads <csv>      Thread counts for csv-threads (default 1,2,4,8,16)
  --n-sigs <n>         Signature count for csv-peregrine-32k (default 32768)
  --corpus-size <n>    Distinct honest fn-dsa 0.3.0 keys (0 = full N, default 0)
  --modes <csv>        Peregrine modes: subset of fndsa,alg,legacy (default fndsa,alg,legacy)
  --salt-modes <csv>   FN-DSA salt modes: subset of common,per-record (default common,per-record)
  --prehash <mode>     Statement prehash: shake256|blake3 (default shake256)
  --mu-list <csv>      Binary-field mu scales for csv-kestrel-bin (default 23,24,25,26)
  --no-header          Suppress CSV header line"
    );
}

pub fn run_csv_subcommand(subcmd: &str, raw_tail: &[String]) {
    if subcmd == "csv-help" || raw_tail.iter().any(|a| a == "-h" || a == "--help") {
        print_csv_usage();
        return;
    }
    let args = common::CliArgs::parse(raw_tail);
    let rayon_override = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1);
    talon_math::config::with_threads(rayon_override, || match subcmd {
        "csv-pcs-8bit" => pcs::cmd_pcs_8bit(&args),
        "csv-pcs-32bit" => pcs::cmd_pcs_32bit(&args),
        "csv-threads" => pcs::cmd_threads(&args),
        "csv-kestrel-bin" => bin::cmd_kestrel_bin(&args),
        "csv-peregrine-32k" => peregrine::cmd_peregrine_32k(&args),
        other => {
            eprintln!("error: unknown csv subcommand `{other}`");
            print_csv_usage();
            std::process::exit(2);
        }
    });
}
