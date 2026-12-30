//! Shared CLI parsing, timing statistics, strict 1-thread isolation, safe RSS sampling,
//! canonical SHAKE256 digests, and parallel witness generators for CSV parity benchmarks.

use std::collections::HashMap;
use std::process::Command;
use std::sync::OnceLock;

use kestrel_pcs::{KestrelProfile, TailMode};
use rayon::prelude::*;
use talon_math::config::ProverConfig;
use talon_math::transcript::{FastPrng, Shake256};

/// Minimal zero-dependency CLI argument map.
pub struct CliArgs {
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

impl CliArgs {
    pub fn parse(raw: &[String]) -> Self {
        let mut kv = HashMap::new();
        let mut flags = Vec::new();
        let mut i = 0usize;
        while i < raw.len() {
            let tok = &raw[i];
            if let Some(rest) = tok.strip_prefix("--") {
                if let Some((k, v)) = rest.split_once('=') {
                    kv.insert(k.to_string(), v.to_string());
                    i += 1;
                } else if i + 1 < raw.len() && !raw[i + 1].starts_with("--") {
                    kv.insert(rest.to_string(), raw[i + 1].clone());
                    i += 2;
                } else {
                    flags.push(rest.to_string());
                    i += 1;
                }
            } else {
                i += 1;
            }
        }
        Self { kv, flags }
    }

    pub fn has_flag(&self, name: &str) -> bool {
        self.flags.iter().any(|f| f == name) || self.kv.get(name).is_some_and(|v| v == "true")
    }

    pub fn get_str(&self, name: &str) -> Option<&str> {
        self.kv.get(name).map(String::as_str)
    }

    pub fn get_usize(&self, name: &str, default: usize) -> usize {
        self.kv
            .get(name)
            .map(|v| {
                v.parse::<usize>()
                    .unwrap_or_else(|e| panic!("invalid --{name} `{v}`: {e}"))
            })
            .unwrap_or(default)
    }

    pub fn get_usize_list(&self, name: &str, default: &[usize]) -> Vec<usize> {
        match self.kv.get(name) {
            Some(s) => s
                .split(',')
                .filter(|p| !p.is_empty())
                .map(|p| {
                    p.trim()
                        .parse::<usize>()
                        .unwrap_or_else(|e| panic!("invalid list entry `{p}` in --{name}: {e}"))
                })
                .collect(),
            None => default.to_vec(),
        }
    }
}

/// Parse `--tails tucked,fanned` into `(label, TailMode)` pairs.
pub fn parse_tails(args: &CliArgs) -> Vec<(&'static str, TailMode)> {
    let raw = args.get_str("tails").unwrap_or("tucked,fanned");
    let mut out = Vec::new();
    for tok in raw.split(',').filter(|s| !s.is_empty()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "tucked" => out.push(("Tucked", TailMode::Tucked)),
            "fanned" => out.push(("Fanned", TailMode::Fanned)),
            "compact36" => out.push(("Compact36", TailMode::Compact36)),
            "compact32" => out.push(("Compact32", TailMode::Compact32)),
            other => panic!("unknown tail `{other}` (expected tucked|fanned|compact36|compact32)"),
        }
    }
    assert!(!out.is_empty(), "--tails must name at least one tail mode");
    out
}

/// Parse `--profile p128|p160|p192|nist3` into `(scheme_label, KestrelProfile)`.
/// Defaults to `("Kestrel", KestrelProfile::Profile160)` for backwards compatibility.
pub fn parse_profile(args: &CliArgs) -> (&'static str, KestrelProfile) {
    match args
        .get_str("profile")
        .unwrap_or("p160")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "p128" | "128" => ("Kestrel-P128", KestrelProfile::Profile128),
        "p160" | "160" | "l1" | "nist1" => ("Kestrel", KestrelProfile::Profile160),
        "p192" | "192" => ("Kestrel-P192", KestrelProfile::Profile192),
        "nist3" | "l3" | "cat3" => ("Kestrel-L3", KestrelProfile::Nist3),
        other => panic!("unknown --profile `{other}` (expected p128|p160|p192|nist3)"),
    }
}

/// Active multi-thread [`ProverConfig`] honoring `RAYON_NUM_THREADS`.
pub fn active_prover_config() -> ProverConfig {
    ProverConfig::with_threads(talon_math::config::num_threads())
}

/// Execute `f` pinned to a dedicated 1-thread Rayon pool AND `talon_math::config::with_threads(Some(1))`.
pub fn run_strict_1t<R: Send>(f: impl FnOnce(ProverConfig) -> R + Send) -> R {
    static POOL_1T: OnceLock<rayon::ThreadPool> = OnceLock::new();
    let pool = POOL_1T.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .thread_name(|_| "talon-bench-1t".to_string())
            .build()
            .expect("1t rayon thread pool build")
    });
    let cfg_1t = ProverConfig::with_threads(1);
    pool.install(|| talon_math::config::with_threads(Some(1), || f(cfg_1t)))
}

/// Warn on `stderr` when multiple scales run inside one process (Linux `VmHWM` is lifetime max).
pub fn warn_if_multi_scale_rss(subcmd: &str, n_scales: usize) {
    if n_scales > 1 {
        eprintln!(
            "# note({subcmd}): {n_scales} scales in one process; Linux VmHWM is process-lifetime max RSS. Invoke one fresh process per scale for isolated RSS."
        );
    }
}

/// Median of a non-empty slice (sorts in place).
pub fn median(vals: &mut [f64]) -> f64 {
    assert!(!vals.is_empty());
    vals.sort_by(|a, b| a.total_cmp(b));
    vals[vals.len() / 2]
}

/// First 8 bytes of `SHAKE256(bytes)` formatted as 16 lowercase hex chars.
pub fn shake256_hex16(bytes: &[u8]) -> String {
    let mut xof = Shake256::new();
    xof.absorb(bytes);
    let mut out = [0u8; 8];
    xof.squeeze(&mut out);
    let mut hex = String::with_capacity(16);
    for b in out {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Process peak resident set size in MiB (100% safe Rust; Linux `/proc/self/status` `VmHWM:` or macOS `ps`).
pub fn peak_rss_mb() -> f64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:")
                && let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<f64>()
            {
                return kb / 1024.0;
            }
        }
    }
    let pid = std::process::id().to_string();
    if let Ok(out) = Command::new("ps").args(["-o", "rss=", "-p", &pid]).output()
        && out.status.success()
        && let Ok(s) = std::str::from_utf8(&out.stdout)
        && let Ok(kb) = s.trim().parse::<f64>()
    {
        return kb / 1024.0;
    }
    0.0
}

/// Deterministic benchmark seed from a single tag byte.
pub fn bench_seed(tag: u8) -> [u8; 32] {
    let mut s = [0u8; 32];
    s[0] = tag;
    s[1] = 0xA1;
    s[31] = 0x5E;
    s
}

/// Generate `m` uniform balanced 8-bit signed scalars in `[-128, 127]` in parallel.
pub fn gen_i8_b8_witness(m: usize, tag: u8) -> Vec<i8> {
    const CHUNK: usize = 65_536;
    let seed = bench_seed(tag);
    let mut out = vec![0i8; m];
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut prng = FastPrng::from_seed(&seed, ci as u64);
            let mut i = 0usize;
            while i + 8 <= chunk.len() {
                let r = prng.next_u64();
                for lane in 0..8 {
                    chunk[i + lane] = ((r >> (lane * 8)) & 0xFF) as u8 as i8;
                }
                i += 8;
            }
            while i < chunk.len() {
                chunk[i] = (prng.next_u64() & 0xFF) as u8 as i8;
                i += 1;
            }
        });
    out
}

/// Generate `m_i32` uniform signed 32-bit scalars in parallel.
pub fn gen_i32_witness(m_i32: usize, tag: u8) -> Vec<i32> {
    const CHUNK: usize = 65_536;
    let seed = bench_seed(tag);
    let mut out = vec![0i32; m_i32];
    out.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut prng = FastPrng::from_seed(&seed, (ci as u64) ^ 0x3232_0000);
            let mut i = 0usize;
            while i + 2 <= chunk.len() {
                let r = prng.next_u64();
                chunk[i] = (r & 0xFFFF_FFFF) as u32 as i32;
                chunk[i + 1] = (r >> 32) as u32 as i32;
                i += 2;
            }
            if i < chunk.len() {
                chunk[i] = (prng.next_u64() & 0xFFFF_FFFF) as u32 as i32;
            }
        });
    out
}
