//! CSV parity benchmarks for `Kestrel` PCS (`csv-pcs-8bit`, `csv-pcs-32bit`, `csv-threads`).

use std::time::Instant;

use kestrel_pcs::{
    KestrelCommitState, KestrelParams, KestrelProfile, KestrelProof, commit_i8, commit_i32_b16,
    gadget_b16_point_i32, open_i8, open_i32_b16, verify,
};
use talon_math::config::ProverConfig;
use talon_math::field::q64::{Q64_P, Q64Ext, eval_mle_i8_q64_lsb, eval_mle_i32_q64_lsb};
use talon_math::transcript::FastPrng;

use super::common::{
    CliArgs, active_prover_config, bench_seed, gen_i8_b8_witness, gen_i32_witness, median,
    parse_tails, peak_rss_mb, run_strict_1t, shake256_hex16, warn_if_multi_scale_rss,
};

const PCS_CSV_HEADER: &str = "log_m,scheme,policy,threads_prover,setup_ms,commit_ms,commit_gb_s,commit_rss_mb,open_ms,prove_rss_mb,ver_16t_ms,ver_1t_cold_ms,ver_1t_med_ms,proof_bytes,root_bytes,key_bytes,oom_flag,proof_shake256_16";

#[derive(Clone, Copy)]
struct SweepOpts {
    reps: usize,
    ver_reps: usize,
    warmup: usize,
    commit_only: bool,
    cfg: ProverConfig,
}

impl SweepOpts {
    fn from_args(args: &CliArgs) -> Self {
        Self {
            reps: args.get_usize("reps", 3).max(1),
            ver_reps: args.get_usize("ver-reps", 7).max(1),
            warmup: args.get_usize("warmup", 1),
            commit_only: args.has_flag("commit-only"),
            cfg: active_prover_config(),
        }
    }
}

struct CommitMetrics {
    commit_ms: f64,
    commit_gb_s: f64,
    commit_rss_mb: f64,
    state: KestrelCommitState,
    root_bytes: usize,
}

struct OpenVerifyMetrics {
    open_ms: f64,
    prove_rss_mb: f64,
    ver_16t_ms: f64,
    ver_1t_cold_ms: f64,
    ver_1t_med_ms: f64,
    proof_bytes: usize,
    proof_hash: String,
}

fn measure_kestrel_commit<F>(witness_bytes: f64, opts: SweepOpts, mut do_commit: F) -> CommitMetrics
where
    F: FnMut() -> KestrelCommitState,
{
    for _ in 0..opts.warmup {
        let _ = do_commit();
    }
    let mut c_times = Vec::with_capacity(opts.reps);
    let mut last_st = None;
    for _ in 0..opts.reps {
        let t0 = Instant::now();
        let st = do_commit();
        c_times.push(t0.elapsed().as_secs_f64() * 1e3);
        last_st = Some(st);
    }
    let commit_ms = median(&mut c_times);
    let commit_gb_s = witness_bytes / (commit_ms * 1e6);
    let commit_rss_mb = peak_rss_mb();
    let state = last_st.expect("reps >= 1");
    let root_bytes = state.commitment.to_bytes().len();
    CommitMetrics {
        commit_ms,
        commit_gb_s,
        commit_rss_mb,
        state,
        root_bytes,
    }
}

fn measure_kestrel_open_verify<FO>(
    params: &KestrelParams,
    state: &KestrelCommitState,
    r: &[Q64Ext],
    claim: Q64Ext,
    opts: SweepOpts,
    mut do_open: FO,
) -> OpenVerifyMetrics
where
    FO: FnMut() -> KestrelProof,
{
    for _ in 0..opts.warmup {
        let _ = do_open().to_bytes();
    }
    let mut o_times = Vec::with_capacity(opts.reps);
    let mut last_bytes = Vec::new();
    for _ in 0..opts.reps {
        let t0 = Instant::now();
        let pf = do_open();
        let bytes = pf.to_bytes();
        o_times.push(t0.elapsed().as_secs_f64() * 1e3);
        last_bytes = bytes;
    }
    let open_ms = median(&mut o_times);
    let prove_rss_mb = peak_rss_mb();
    let proof_hash = shake256_hex16(&last_bytes);

    let (ver_1t_cold_ms, ver_1t_med_ms) = run_strict_1t(|cfg_1t| {
        let t_cold = Instant::now();
        let dec0 = KestrelProof::from_bytes(&last_bytes, params).expect("kestrel decode (cold)");
        verify(params, &state.commitment, r, claim, &dec0, &cfg_1t).expect("kestrel 1t cold");
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1e3;

        let mut v1 = Vec::with_capacity(opts.ver_reps);
        for _ in 0..opts.ver_reps {
            let tv = Instant::now();
            let dec = KestrelProof::from_bytes(&last_bytes, params).expect("kestrel decode (1t)");
            verify(params, &state.commitment, r, claim, &dec, &cfg_1t).expect("kestrel 1t verify");
            v1.push(tv.elapsed().as_secs_f64() * 1e3);
        }
        (cold_ms, median(&mut v1))
    });

    let dec_w = KestrelProof::from_bytes(&last_bytes, params).expect("kestrel decode (MT warmup)");
    verify(params, &state.commitment, r, claim, &dec_w, &opts.cfg).expect("kestrel MT warmup");
    let mut vm = Vec::with_capacity(opts.ver_reps);
    for _ in 0..opts.ver_reps {
        let tv = Instant::now();
        let dec = KestrelProof::from_bytes(&last_bytes, params).expect("kestrel decode (MT)");
        verify(params, &state.commitment, r, claim, &dec, &opts.cfg).expect("kestrel MT verify");
        vm.push(tv.elapsed().as_secs_f64() * 1e3);
    }

    OpenVerifyMetrics {
        open_ms,
        prove_rss_mb,
        ver_16t_ms: median(&mut vm),
        ver_1t_cold_ms,
        ver_1t_med_ms,
        proof_bytes: last_bytes.len(),
        proof_hash,
    }
}

fn sample_q64_query(seed: &[u8; 32], domain: u64, mu: usize) -> Vec<Q64Ext> {
    let mut prng = FastPrng::from_seed(seed, domain);
    (0..mu)
        .map(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        })
        .collect()
}

/// Tier 1A parity (`csv-pcs-8bit`): 8-bit `Kestrel` PCS sweep & streaming `--commit-only` RSS.
pub fn cmd_pcs_8bit(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!("{PCS_CSV_HEADER}");
    }
    let scales = args.get_usize_list("scales", &[20, 22, 24, 26, 28]);
    warn_if_multi_scale_rss("csv-pcs-8bit", scales.len());
    let opts = SweepOpts::from_args(args);
    let tails = parse_tails(args);
    let threads = opts.cfg.resolved_threads();

    for log_m in scales {
        let m = 1usize << log_m;
        let seed = bench_seed(log_m as u8);
        let w = gen_i8_b8_witness(m, log_m as u8);

        if opts.commit_only {
            let (t_lbl, tail) = tails[0];
            let ts = Instant::now();
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m,
                KestrelProfile::Profile160,
                2,
                None,
                tail,
            );
            let setup_ms = ts.elapsed().as_secs_f64() * 1e3;
            let cm = measure_kestrel_commit(m as f64, opts, || commit_i8(&params, &w, &opts.cfg));
            println!(
                "{log_m},Kestrel,{t_lbl},{threads},{setup_ms:.3},{:.3},{:.4},{:.1},0.000,0.0,0.000,0.000,0.000,0,{},0,0,commit_only",
                cm.commit_ms, cm.commit_gb_s, cm.commit_rss_mb, cm.root_bytes,
            );
            continue;
        }

        let r = sample_q64_query(&seed, 100 + log_m as u64, log_m);
        let claim = eval_mle_i8_q64_lsb(&w, &r);

        for &(t_lbl, tail) in &tails {
            let ts = Instant::now();
            let params = KestrelParams::setup_with_tail_mode(
                &seed,
                m,
                KestrelProfile::Profile160,
                2,
                None,
                tail,
            );
            let setup_ms = ts.elapsed().as_secs_f64() * 1e3;
            let cm = measure_kestrel_commit(m as f64, opts, || commit_i8(&params, &w, &opts.cfg));
            let ov = measure_kestrel_open_verify(&params, &cm.state, &r, claim, opts, || {
                open_i8(&params, &cm.state, &w, &r, claim, &opts.cfg)
            });
            println!(
                "{log_m},Kestrel,{t_lbl},{threads},{setup_ms:.3},{:.3},{:.4},{:.1},{:.3},{:.1},{:.3},{:.3},{:.3},{},{},0,0,{}",
                cm.commit_ms,
                cm.commit_gb_s,
                cm.commit_rss_mb,
                ov.open_ms,
                ov.prove_rss_mb,
                ov.ver_16t_ms,
                ov.ver_1t_cold_ms,
                ov.ver_1t_med_ms,
                ov.proof_bytes,
                cm.root_bytes,
                ov.proof_hash,
            );
        }
    }
}

/// Tier 1B parity (`csv-pcs-32bit`): 32-bit zero-materialization `Kestrel` PCS sweep.
pub fn cmd_pcs_32bit(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!("{PCS_CSV_HEADER}");
    }
    let scales = args.get_usize_list("scales", &[22, 24, 26, 28]);
    warn_if_multi_scale_rss("csv-pcs-32bit", scales.len());
    let opts = SweepOpts::from_args(args);
    let tails = parse_tails(args);
    let threads = opts.cfg.resolved_threads();
    let (r_gad, c_16) = gadget_b16_point_i32();
    let rms16 = 32_768.0f64 / 3.0f64.sqrt();

    for log_m in scales {
        let m_i32 = 1usize << log_m;
        let seed = bench_seed((log_m as u8).wrapping_add(0x40));
        let w_i32 = gen_i32_witness(m_i32, log_m as u8);
        let n_sc = 2 * m_i32;
        let stage0_beta_w = ((32.0 * (n_sc as f64)).sqrt() * rms16 * 1.10).ceil() as u128;

        if opts.commit_only {
            let (t_lbl, tail) = tails[0];
            let ts = Instant::now();
            let params = KestrelParams::setup_with_tail_mode_and_beta_w(
                &seed,
                n_sc,
                KestrelProfile::Profile160,
                4,
                None,
                tail,
                Some(stage0_beta_w),
            );
            let setup_ms = ts.elapsed().as_secs_f64() * 1e3;
            let cm = measure_kestrel_commit((m_i32 * 4) as f64, opts, || {
                commit_i32_b16(&params, &w_i32, &opts.cfg)
            });
            println!(
                "{log_m},Kestrel,{t_lbl},{threads},{setup_ms:.3},{:.3},{:.4},{:.1},0.000,0.0,0.000,0.000,0.000,0,{},0,0,commit_only",
                cm.commit_ms, cm.commit_gb_s, cm.commit_rss_mb, cm.root_bytes,
            );
            continue;
        }

        let r = sample_q64_query(&seed, 200 + log_m as u64, log_m);
        let claim = eval_mle_i32_q64_lsb(&w_i32, &r);
        let mut r_full = r;
        r_full.push(r_gad);
        let claim_scaled = claim.mul(c_16);

        for &(t_lbl, tail) in &tails {
            let ts = Instant::now();
            let params = KestrelParams::setup_with_tail_mode_and_beta_w(
                &seed,
                n_sc,
                KestrelProfile::Profile160,
                4,
                None,
                tail,
                Some(stage0_beta_w),
            );
            let setup_ms = ts.elapsed().as_secs_f64() * 1e3;
            let cm = measure_kestrel_commit((m_i32 * 4) as f64, opts, || {
                commit_i32_b16(&params, &w_i32, &opts.cfg)
            });
            let ov = measure_kestrel_open_verify(
                &params,
                &cm.state,
                &r_full,
                claim_scaled,
                opts,
                || open_i32_b16(&params, &cm.state, &w_i32, &r_full, claim_scaled, &opts.cfg),
            );
            println!(
                "{log_m},Kestrel,{t_lbl},{threads},{setup_ms:.3},{:.3},{:.4},{:.1},{:.3},{:.1},{:.3},{:.3},{:.3},{},{},0,0,{}",
                cm.commit_ms,
                cm.commit_gb_s,
                cm.commit_rss_mb,
                ov.open_ms,
                ov.prove_rss_mb,
                ov.ver_16t_ms,
                ov.ver_1t_cold_ms,
                ov.ver_1t_med_ms,
                ov.proof_bytes,
                cm.root_bytes,
                ov.proof_hash,
            );
        }
    }
}

/// Tier 1E parity (`csv-threads`): Multi-thread scaling sweep for `Kestrel` (`Tucked` default).
pub fn cmd_threads(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!("log_m,scheme,threads,commit_ms,open_ms,ver_ms,commit_speedup,open_speedup");
    }
    let log_m = args.get_usize("log-m", 28);
    let reps = args.get_usize("reps", 3).max(1);
    let ver_reps = args.get_usize("ver-reps", 5).max(1);
    let thread_list = args.get_usize_list("threads", &[1, 2, 4, 8, 16]);
    let (t_lbl, tail) = parse_tails(args)[0];
    let m = 1usize << log_m;
    let seed = bench_seed(0xE1);
    let w = gen_i8_b8_witness(m, 0xE1);
    let r = sample_q64_query(&seed, 300 + log_m as u64, log_m);
    let claim = eval_mle_i8_q64_lsb(&w, &r);
    let params =
        KestrelParams::setup_with_tail_mode(&seed, m, KestrelProfile::Profile160, 2, None, tail);

    let mut base_cm = 0.0f64;
    let mut base_op = 0.0f64;
    for (i, &nt) in thread_list.iter().enumerate() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(nt)
            .build()
            .expect("rayon thread pool build");
        let cfg = ProverConfig::with_threads(nt);
        let (cm_ms, op_ms, vf_ms) = pool.install(|| {
            talon_math::config::with_threads(Some(nt), || {
                let _ = commit_i8(&params, &w, &cfg);
                let mut ct = Vec::with_capacity(reps);
                let mut last_st = None;
                for _ in 0..reps {
                    let t0 = Instant::now();
                    let st = commit_i8(&params, &w, &cfg);
                    ct.push(t0.elapsed().as_secs_f64() * 1e3);
                    last_st = Some(st);
                }
                let st = last_st.expect("reps >= 1");

                let _ = open_i8(&params, &st, &w, &r, claim, &cfg).to_bytes();
                let mut ot = Vec::with_capacity(reps);
                let mut bytes = Vec::new();
                for _ in 0..reps {
                    let t0 = Instant::now();
                    let pf = open_i8(&params, &st, &w, &r, claim, &cfg);
                    let b = pf.to_bytes();
                    ot.push(t0.elapsed().as_secs_f64() * 1e3);
                    bytes = b;
                }

                let dec_w = KestrelProof::from_bytes(&bytes, &params).expect("threads decode");
                verify(&params, &st.commitment, &r, claim, &dec_w, &cfg).expect("threads warmup");
                let mut vt = Vec::with_capacity(ver_reps);
                for _ in 0..ver_reps {
                    let t0 = Instant::now();
                    let dec = KestrelProof::from_bytes(&bytes, &params).expect("threads decode");
                    verify(&params, &st.commitment, &r, claim, &dec, &cfg).expect("threads verify");
                    vt.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                (median(&mut ct), median(&mut ot), median(&mut vt))
            })
        });
        if i == 0 {
            base_cm = cm_ms;
            base_op = op_ms;
        }
        println!(
            "{log_m},Kestrel-{t_lbl},{nt},{cm_ms:.3},{op_ms:.3},{vf_ms:.3},{:.3},{:.3}",
            base_cm / cm_ms,
            base_op / op_ms,
        );
    }
}
