//! CSV benchmark for `Peregrine + Kestrel` (`csv-peregrine-32k`, `peregrine_32k.csv` schema)
//! using distinct honest `fn-dsa 0.3.0` signatures and strict wire-to-wire timer boundaries.
//!
//! Supports three modes via `--modes fndsa,alg,legacy`:
//! - `fndsa`: Full exact compressed-encoding FN-DSA-512 aggregation (`Peregrine-FNDSA+Kestrel`,
//!   proving ring congruence, Euclidean norm, `|s2_j| <= 2047`, and unary bit budget `<= 392`)
//!   directly from canonical raw bytes (`897`-byte PKs, `666`-byte padded signatures, messages).
//! - `alg`: End-to-end algebraic Falcon-512 aggregation (`Peregrine-Alg+Kestrel`) from canonical
//!   raw bytes (`HashToPoint`, native verify, `to_bytes()` / `from_bytes()` inside timers).
//! - `legacy`: Pre-parsed `Streaming-PK-Common`, `Streaming-PK-PerRecord`, and `Epoch-Registry`
//!   aggregation (`Peregrine+Kestrel`) derived from the same honest `fn-dsa 0.3.0` signatures.

use std::time::Instant;

use peregrine::fndsa::{
    FndsaCorpus, FndsaSaltFrame, FndsaSaltMode, generate_honest_fndsa512_corpus,
    hash_to_point_fndsa_batch, hash_verifying_keys_batch, recover_s1_and_quotient_i16_ifma,
};
use peregrine::{
    EpochProof, FALCON_N, FALCON_Q, FalconSignatureI16, Peregrine, PeregrineFndsa, PrehashMode,
    StreamingProof, StreamingTargets,
};
use rayon::prelude::*;
use talon_math::config::ProverConfig;
use talon_math::field::ext_field::mod_inv_const;
use talon_math::ring::ifma_ntt512::IfmaNttPlan512;
use talon_math::ring::ntt::NttPlan;

use super::common::{
    CliArgs, active_prover_config, bench_seed, median, parse_tails, peak_rss_mb, run_strict_1t,
    shake256_hex16, warn_if_multi_scale_rss,
};

/// Canonical corpus seed matching the FN-DSA parity harness (`0xA3E1_5120`).
const FNDSA_CORPUS_SEED: u64 = 0xA3E1_5120;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BenchMode {
    Fndsa,
    Alg,
    Legacy,
}

#[inline]
fn center_mod_q(v: i64) -> i16 {
    let m = v.rem_euclid(FALCON_Q);
    (if m > 6144 { m - FALCON_Q } else { m }) as i16
}

fn parse_modes(args: &CliArgs) -> Vec<BenchMode> {
    let raw = args.get_str("modes").unwrap_or("fndsa,alg,legacy");
    let mut out = Vec::new();
    for tok in raw.split(',').filter(|s| !s.is_empty()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "fndsa" | "full" => out.push(BenchMode::Fndsa),
            "alg" => out.push(BenchMode::Alg),
            "legacy" => out.push(BenchMode::Legacy),
            other => panic!("unknown --modes entry `{other}` (expected fndsa|alg|legacy)"),
        }
    }
    assert!(!out.is_empty(), "--modes must name at least one mode");
    out
}

fn parse_salt_modes(args: &CliArgs) -> Vec<FndsaSaltMode> {
    let raw = args.get_str("salt-modes").unwrap_or("common,per-record");
    let mut out = Vec::new();
    for tok in raw.split(',').filter(|s| !s.is_empty()) {
        match tok.trim().to_ascii_lowercase().as_str() {
            "common" => out.push(FndsaSaltMode::Common),
            "per-record" | "per_record" | "perrecord" => out.push(FndsaSaltMode::PerRecord),
            other => {
                panic!("unknown --salt-modes entry `{other}` (expected common|per-record)")
            }
        }
    }
    assert!(
        !out.is_empty(),
        "--salt-modes must name at least one salt mode"
    );
    out
}

fn parse_prehash(args: &CliArgs) -> PrehashMode {
    match args
        .get_str("prehash")
        .unwrap_or("shake256")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "shake256" | "shake" => PrehashMode::Shake256,
        "blake3" | "b3" => PrehashMode::Blake3,
        other => panic!("unknown --prehash `{other}` (expected shake256|blake3)"),
    }
}

fn format_system_label(prefix: &str, tail_lbl: &str, prehash: PrehashMode) -> String {
    match prehash {
        PrehashMode::Shake256 => format!("{prefix}+Kestrel({tail_lbl})"),
        PrehashMode::Blake3 => format!("{prefix}+Kestrel({tail_lbl},BLAKE3)"),
    }
}

fn salt_model_label(salt_mode: FndsaSaltMode) -> &'static str {
    match salt_mode {
        FndsaSaltMode::Common => "Raw-Bytes-Common",
        FndsaSaltMode::PerRecord => "Raw-Bytes-PerRecord",
    }
}

/// Expand a base honest corpus to `n_sigs` (zero-copy move when `base.pks.len() == n_sigs`).
fn expand_corpus(base: FndsaCorpus, n_sigs: usize) -> FndsaCorpus {
    let base_n = base.pks.len();
    if base_n == n_sigs {
        return base;
    }
    FndsaCorpus {
        pks: (0..n_sigs).map(|i| base.pks[i % base_n].clone()).collect(),
        messages: (0..n_sigs)
            .map(|i| base.messages[i % base_n].clone())
            .collect(),
        sigs: (0..n_sigs).map(|i| base.sigs[i % base_n].clone()).collect(),
        salt_mode: base.salt_mode,
    }
}

struct HonestRecord {
    pk_h: [i16; FALCON_N],
    target_c: [i16; FALCON_N],
    sig: FalconSignatureI16,
}

/// Decode pre-parsed `(pk_h, target_c, (s1, s2))` records from a canonical [`FndsaCorpus`]
/// using `peregrine::fndsa` decoders and IFMA-512 recovery (zero duplicated codec/H2P logic).
fn decode_honest_records(corpus: &FndsaCorpus) -> Vec<HonestRecord> {
    let hpks = hash_verifying_keys_batch(&corpus.pks);
    let salts = match corpus.salt_mode {
        FndsaSaltMode::Common => FndsaSaltFrame::Common(*corpus.sigs[0].salt()),
        FndsaSaltMode::PerRecord => {
            FndsaSaltFrame::PerRecord(corpus.sigs.iter().map(|s| *s.salt()).collect())
        }
    };
    let targets = hash_to_point_fndsa_batch(&hpks, &salts, &corpus.messages);
    let ifma = IfmaNttPlan512::new();

    (0..corpus.pks.len())
        .into_par_iter()
        .map(|i| {
            let pk_h = corpus.pks[i]
                .try_decode_centered()
                .expect("honest FN-DSA pk decode");
            let s2 = corpus.sigs[i]
                .try_decode_s2()
                .expect("honest FN-DSA sig decode");
            let h_ntt = ifma.forward_i16_scaled(&pk_h);
            let mut s1 = [0i16; FALCON_N];
            let mut k = [0i16; FALCON_N];
            recover_s1_and_quotient_i16_ifma(&ifma, &h_ntt, &s2, &targets[i], &mut s1, &mut k)
                .expect("honest FN-DSA native s1 recovery");
            HonestRecord {
                pk_h,
                target_c: targets[i],
                sig: FalconSignatureI16 { s1, s2 },
            }
        })
        .collect()
}

/// Derive valid common-target `(pk_h, sig)` pairs from honest `fn-dsa 0.3.0` `(s1, s2)` pairs.
fn derive_common_target_records(
    honest: &[HonestRecord],
    target_c: &[i16; FALCON_N],
    ntt: &NttPlan,
) -> (Vec<[i16; FALCON_N]>, Vec<Option<FalconSignatureI16>>) {
    let mut c_hat: [i32; FALCON_N] = std::array::from_fn(|j| target_c[j] as i32);
    ntt.forward(&mut c_hat);
    let pairs: Vec<([i16; FALCON_N], Option<FalconSignatureI16>)> = honest
        .par_iter()
        .map(|rec| {
            let mut sig = rec.sig.clone();
            let mut s2_hat: [i32; FALCON_N] = std::array::from_fn(|j| sig.s2[j] as i32);
            ntt.forward(&mut s2_hat);
            while s2_hat.iter().any(|&v| (v as i64).rem_euclid(FALCON_Q) == 0) {
                sig.s2[0] = if sig.s2[0] < 100 {
                    sig.s2[0] + 1
                } else {
                    sig.s2[0] - 1
                };
                s2_hat = std::array::from_fn(|j| sig.s2[j] as i32);
                ntt.forward(&mut s2_hat);
            }
            let mut s1_hat: [i32; FALCON_N] = std::array::from_fn(|j| sig.s1[j] as i32);
            ntt.forward(&mut s1_hat);
            let mut h_hat = [0i32; FALCON_N];
            for j in 0..FALCON_N {
                let s2v = (s2_hat[j] as i64).rem_euclid(FALCON_Q) as u64;
                let num = ((c_hat[j] as i64) - (s1_hat[j] as i64)).rem_euclid(FALCON_Q);
                let inv = mod_inv_const(s2v, FALCON_Q as u64) as i64;
                h_hat[j] = ((num * inv) % FALCON_Q) as i32;
            }
            ntt.inverse(&mut h_hat);
            let pk_h: [i16; FALCON_N] = std::array::from_fn(|j| center_mod_q(h_hat[j] as i64));
            (pk_h, Some(sig))
        })
        .collect();
    pairs.into_iter().unzip()
}

/// Measure full wire-to-wire `Peregrine-FNDSA` (`prove_bytes` / `verify_bytes`).
#[allow(clippy::too_many_arguments)]
fn bench_fndsa_full_mode(
    full: &PeregrineFndsa,
    sys_label: &str,
    corpus: &FndsaCorpus,
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = corpus.pks.len();
    let model_label = salt_model_label(corpus.salt_mode);
    for _ in 0..warmup {
        let _ = full
            .prove_bytes(
                &corpus.pks,
                &corpus.messages,
                &corpus.sigs,
                corpus.salt_mode,
                cfg,
            )
            .expect("peregrine-fndsa warmup");
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (b, _) = full
            .prove_bytes(
                &corpus.pks,
                &corpus.messages,
                &corpus.sigs,
                corpus.salt_mode,
                cfg,
            )
            .expect("peregrine-fndsa prove");
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        full.verify_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg_1t)
            .expect("peregrine-fndsa 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            full.verify_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg_1t)
                .expect("peregrine-fndsa 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    full.verify_bytes(&corpus.pks, &corpus.messages, &bytes, cfg)
        .expect("peregrine-fndsa MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        full.verify_bytes(&corpus.pks, &corpus.messages, &bytes, cfg)
            .expect("peregrine-fndsa MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},{model_label},{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

/// Measure full wire-to-wire `Peregrine-Alg` (`prove_fndsa_alg_bytes` / `verify_fndsa_alg_bytes`).
#[allow(clippy::too_many_arguments)]
fn bench_fndsa_alg_mode(
    agg: &Peregrine,
    sys_label: &str,
    corpus: &FndsaCorpus,
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = corpus.pks.len();
    let model_label = salt_model_label(corpus.salt_mode);
    for _ in 0..warmup {
        let _ = agg
            .prove_fndsa_alg_bytes(
                &corpus.pks,
                &corpus.messages,
                &corpus.sigs,
                corpus.salt_mode,
                cfg,
            )
            .expect("peregrine-alg warmup");
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (b, _) = agg
            .prove_fndsa_alg_bytes(
                &corpus.pks,
                &corpus.messages,
                &corpus.sigs,
                corpus.salt_mode,
                cfg,
            )
            .expect("peregrine-alg prove");
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        agg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg_1t)
            .expect("peregrine-alg 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            agg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg_1t)
                .expect("peregrine-alg 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    agg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes, cfg)
        .expect("peregrine-alg MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        agg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes, cfg)
            .expect("peregrine-alg MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},{model_label},{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_streaming_mode(
    agg: &Peregrine,
    sys_label: &str,
    model_label: &str,
    pks: &[[i16; FALCON_N]],
    targets: StreamingTargets<'_>,
    sigs: &[Option<FalconSignatureI16>],
    active: &[bool],
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = pks.len();
    for _ in 0..warmup {
        let (pf, _) = agg
            .aggregate_streaming_i16_compact(pks, targets, active, sigs, cfg)
            .expect("peregrine-kestrel warmup");
        let _ = pf.to_bytes();
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (pf, _) = agg
            .aggregate_streaming_i16_compact(pks, targets, active, sigs, cfg)
            .expect("peregrine-kestrel prove");
        let b = pf.to_bytes();
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        let dec_w = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
            .expect("kestrel stream decode (1t)");
        agg.verify_streaming_i16(pks, targets, active, &dec_w, &cfg_1t)
            .expect("kestrel stream 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            let dec = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
                .expect("kestrel stream decode");
            agg.verify_streaming_i16(pks, targets, active, &dec, &cfg_1t)
                .expect("kestrel stream 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    let dec_mw = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
        .expect("kestrel stream decode (MT)");
    agg.verify_streaming_i16(pks, targets, active, &dec_mw, cfg)
        .expect("kestrel stream MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        let dec = StreamingProof::from_bytes(&bytes, n_sigs, &agg.pcs_streaming)
            .expect("kestrel stream decode (MT)");
        agg.verify_streaming_i16(pks, targets, active, &dec, cfg)
            .expect("kestrel stream MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},{model_label},{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

#[allow(clippy::too_many_arguments)]
fn bench_epoch_mode(
    agg: &Peregrine,
    sys_label: &str,
    pks: &[[i16; FALCON_N]],
    target: &[i16; FALCON_N],
    sigs: &[Option<FalconSignatureI16>],
    active: &[bool],
    cfg: &ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let n_sigs = pks.len();
    let reg = agg.build_epoch_registry_i16(pks, cfg);
    let vk = Peregrine::epoch_verifier_key(&reg);
    for _ in 0..warmup {
        let (pf, _) = agg
            .aggregate_epoch_i16(&reg, target, active, sigs, cfg)
            .expect("kestrel epoch warmup");
        let _ = pf.to_bytes();
    }
    let mut pt = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let t0 = Instant::now();
        let (pf, _) = agg
            .aggregate_epoch_i16(&reg, target, active, sigs, cfg)
            .expect("kestrel epoch prove");
        let b = pf.to_bytes();
        pt.push(t0.elapsed().as_secs_f64());
        bytes = b;
    }
    let prove_s = median(&mut pt);
    let rss = peak_rss_mb();
    let hash = shake256_hex16(&bytes);

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        let dec_w = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
            .expect("kestrel epoch decode (1t)");
        agg.verify_epoch_i16(&vk, target, active, &dec_w, &cfg_1t)
            .expect("kestrel epoch 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            let dec = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
                .expect("kestrel epoch decode");
            agg.verify_epoch_i16(&vk, target, active, &dec, &cfg_1t)
                .expect("kestrel epoch 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    let dec_mw =
        EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch).expect("kestrel epoch decode (MT)");
    agg.verify_epoch_i16(&vk, target, active, &dec_mw, cfg)
        .expect("kestrel epoch MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        let dec = EpochProof::from_bytes(&bytes, n_sigs, &agg.pcs_epoch)
            .expect("kestrel epoch decode (MT)");
        agg.verify_epoch_i16(&vk, target, active, &dec, cfg)
            .expect("kestrel epoch MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "{n_sigs},{sys_label},Epoch-Registry,{prove_s:.4},{:.3},{ver_1t_ms:.3},{},{rss:.1},{hash}",
        median(&mut vm),
        bytes.len(),
    );
}

/// Tier 3A parity (`csv-peregrine-32k`): `Peregrine-FNDSA`, `Peregrine-Alg`, and legacy
/// `Peregrine+Kestrel` on honest `fn-dsa 0.3.0`.
pub fn cmd_peregrine_32k(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!(
            "n_sigs,system,verifier_model,prove_16t_s,ver_16t_ms,ver_1t_ms,proof_bytes,prove_rss_mb,proof_shake256_16"
        );
    }
    let n_sigs = args.get_usize("n-sigs", 32_768);
    let reps = args.get_usize("reps", 3).max(1);
    let ver_reps = args.get_usize("ver-reps", 5).max(1);
    let warmup = args.get_usize("warmup", 1);
    let corpus_opt = args.get_usize("corpus-size", 0);
    let tails = parse_tails(args);
    let modes = parse_modes(args);
    let salt_modes = parse_salt_modes(args);
    let prehash = parse_prehash(args);
    let cfg = active_prover_config();

    let total_configs = modes.len() * tails.len() * salt_modes.len();
    warn_if_multi_scale_rss("csv-peregrine-32k", total_configs);

    let base_n = if corpus_opt == 0 {
        n_sigs
    } else {
        corpus_opt.min(n_sigs).max(1)
    };
    if base_n < n_sigs {
        eprintln!(
            "# note(csv-peregrine-32k): --corpus-size {base_n} < N={n_sigs} (cycling honest records; pass --corpus-size 0 for full distinct honest corpus)"
        );
    }

    let seed = bench_seed(0xF1);
    let run_fndsa = modes.contains(&BenchMode::Fndsa);
    let run_alg = modes.contains(&BenchMode::Alg);
    let run_legacy = modes.contains(&BenchMode::Legacy);

    // 1. Raw-byte FN-DSA modes (`Peregrine-FNDSA+Kestrel` and `Peregrine-Alg+Kestrel`).
    if run_fndsa || run_alg {
        for &salt_mode in &salt_modes {
            let corpus = expand_corpus(
                generate_honest_fndsa512_corpus(base_n, FNDSA_CORPUS_SEED, salt_mode),
                n_sigs,
            );
            for &(t_lbl, tail) in &tails {
                if run_fndsa {
                    let sys_label = format_system_label("Peregrine-FNDSA", t_lbl, prehash);
                    let full = PeregrineFndsa::setup_128bit_pq(&seed, n_sigs, tail)
                        .with_prehash_mode(prehash);
                    bench_fndsa_full_mode(&full, &sys_label, &corpus, &cfg, reps, ver_reps, warmup);
                }
                if run_alg {
                    let sys_label = format_system_label("Peregrine-Alg", t_lbl, prehash);
                    let agg =
                        Peregrine::setup_128bit_pq(&seed, n_sigs, tail).with_prehash_mode(prehash);
                    bench_fndsa_alg_mode(&agg, &sys_label, &corpus, &cfg, reps, ver_reps, warmup);
                }
            }
        }
    }

    // 2. Legacy pre-parsed Streaming-PK & Epoch-Registry rows (`Peregrine+Kestrel`).
    if run_legacy {
        let base_corpus =
            generate_honest_fndsa512_corpus(base_n, FNDSA_CORPUS_SEED, FndsaSaltMode::PerRecord);
        let honest = decode_honest_records(&base_corpus);
        drop(base_corpus);
        let ntt = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let target_common = honest[0].target_c;
        let (base_pks_c, base_sigs_c) = derive_common_target_records(&honest, &target_common, &ntt);

        let pks_per_rec: Vec<[i16; FALCON_N]> =
            (0..n_sigs).map(|i| honest[i % base_n].pk_h).collect();
        let targets_per_rec: Vec<[i16; FALCON_N]> =
            (0..n_sigs).map(|i| honest[i % base_n].target_c).collect();
        let sigs_per_rec: Vec<Option<FalconSignatureI16>> = (0..n_sigs)
            .map(|i| Some(honest[i % base_n].sig.clone()))
            .collect();
        let pks_common: Vec<[i16; FALCON_N]> =
            (0..n_sigs).map(|i| base_pks_c[i % base_n]).collect();
        let sigs_common: Vec<Option<FalconSignatureI16>> = (0..n_sigs)
            .map(|i| base_sigs_c[i % base_n].clone())
            .collect();
        let all_active = vec![true; n_sigs];

        for &(t_lbl, tail) in &tails {
            let sys_label = format_system_label("Peregrine", t_lbl, prehash);
            let agg = Peregrine::setup_128bit_pq(&seed, n_sigs, tail).with_prehash_mode(prehash);
            bench_streaming_mode(
                &agg,
                &sys_label,
                "Streaming-PK-Common",
                &pks_common,
                StreamingTargets::Common(&target_common),
                &sigs_common,
                &all_active,
                &cfg,
                reps,
                ver_reps,
                warmup,
            );
            bench_streaming_mode(
                &agg,
                &sys_label,
                "Streaming-PK-PerRecord",
                &pks_per_rec,
                StreamingTargets::PerRecord(&targets_per_rec),
                &sigs_per_rec,
                &all_active,
                &cfg,
                reps,
                ver_reps,
                warmup,
            );
            if agg.pcs_epoch.stages.is_empty() {
                eprintln!(
                    "# note(csv-peregrine-32k): skipping Epoch-Registry for {sys_label} at N={n_sigs} (requires N >= 256 for >= 1 outer Kestrel stage)"
                );
            } else {
                bench_epoch_mode(
                    &agg,
                    &sys_label,
                    &pks_common,
                    &target_common,
                    &sigs_common,
                    &all_active,
                    &cfg,
                    reps,
                    ver_reps,
                    warmup,
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use peregrine::{FalconRecord, FalconSignature};

    #[test]
    fn honest_fndsa512_corpus_and_common_target_verify_natively() {
        let ntt = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let raw_corpus =
            generate_honest_fndsa512_corpus(4, FNDSA_CORPUS_SEED, FndsaSaltMode::PerRecord);
        let corpus = decode_honest_records(&raw_corpus);
        for (i, rec) in corpus.iter().enumerate() {
            let f_rec = FalconRecord {
                pk_h: std::array::from_fn(|j| rec.pk_h[j] as i64),
                target_c: std::array::from_fn(|j| rec.target_c[j] as i64),
            };
            let f_sig = FalconSignature {
                s1: std::array::from_fn(|j| rec.sig.s1[j] as i64),
                s2: std::array::from_fn(|j| rec.sig.s2[j] as i64),
            };
            assert!(
                f_sig.verify_native(&f_rec, &ntt),
                "per-record honest FN-DSA-512 verification failed at {i}"
            );
        }

        let target_c = corpus[0].target_c;
        let (pks_c, sigs_c) = derive_common_target_records(&corpus, &target_c, &ntt);
        for i in 0..corpus.len() {
            let sig_i16 = sigs_c[i].as_ref().expect("present common-target sig");
            let f_rec = FalconRecord {
                pk_h: std::array::from_fn(|j| pks_c[i][j] as i64),
                target_c: std::array::from_fn(|j| target_c[j] as i64),
            };
            let f_sig = FalconSignature {
                s1: std::array::from_fn(|j| sig_i16.s1[j] as i64),
                s2: std::array::from_fn(|j| sig_i16.s2[j] as i64),
            };
            assert!(
                f_sig.verify_native(&f_rec, &ntt),
                "common-target honest FN-DSA-512 verification failed at {i}"
            );
        }
    }
}
