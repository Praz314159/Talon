//! Unified benchmark CLI for the Talon lattice-ZK suite:
//! - `pcs`:       Kestrel prime-field KN-reset PCS ($q = 2^{64} - 59$)
//! - `rokoko`:    Kestrel RoKoko/Akita 32-bit parity sweep (`Fanned`, ablation `Compact36`/`Compact32`, `Tucked`)
//! - `bin`:       Kestrel-Bin v2 (`120b` PQ, $\kappa_S = 2$, 2p)
//! - `bin-r1`:    Kestrel-Bin Rank-1 (`R1Strict` 3p & `R1Fast` 2p)
//! - `peregrine`: Peregrine single-field Falcon-512 aggregation (`Stream` Common/PerRecord + `Epoch`)
//!
//! Usage:
//!   talon-bench [--suite pcs|pcs-ab|rokoko|bin|bin-r1|peregrine|all] [--tail fanned|tucked|compact36|compact32] [--threads N] [--packed] [--profile] [--max-mu N]

#![forbid(unsafe_code)]

mod csv;

use std::time::Instant;

use kestrel_bin::{
    BinaryWitness, KestrelBinParams, commit_with_profile as bin_commit_prof,
    open_with_profile as bin_open_prof, verify as bin_verify,
};
use kestrel_pcs::{
    KestrelParams, KestrelProfile, TailMode, commit as pcs_commit, commit_i8 as pcs_commit_i8,
    commit_i32_b16 as pcs_commit_i32_b16, gadget_b16_point_i32, open as pcs_open,
    open_i8 as pcs_open_i8, open_i32_b16 as pcs_open_i32_b16, verify as pcs_verify,
};
use peregrine::{
    EpochProof, FALCON_N, FALCON_Q, FalconSignatureI16, Peregrine, PrehashMode, StreamingProof,
    StreamingTargets,
    fndsa::{FndsaSaltMode, generate_honest_fndsa512_corpus},
    fndsa_full::PeregrineFndsa,
};
use talon_math::config::ProverConfig;
use talon_math::field::ext_field::mod_inv_const;
use talon_math::field::f2_162::{F2_162, build_eq_table_f2_162_lsb, eval_mle_f2_162_lsb};
use talon_math::field::q64::{
    Q64_P, Q64Ext, eval_mle_i8_q64_lsb, eval_mle_i32_q64_lsb, eval_mle_i64_q64_lsb,
};
use talon_math::ring::s648::{
    has_avx512bw, pack_4_f2_162_to_s648_bytes, unpack_s648_bytes_to_4_f2_162,
};
use talon_math::transcript::FastPrng;

struct Cli {
    suite: String,
    threads: Option<usize>,
    packed: bool,
    profile: bool,
    max_mu: usize,
    tail: TailMode,
}

fn parse_cli() -> Cli {
    let mut cli = Cli {
        suite: "bin-r1".to_string(),
        threads: None,
        packed: false,
        profile: false,
        max_mu: 26,
        tail: TailMode::Fanned,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--suite" if i + 1 < args.len() => {
                cli.suite = args[i + 1].clone();
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                cli.threads = Some(args[i + 1].parse().expect("--threads expects an integer"));
                i += 2;
            }
            "--max-mu" if i + 1 < args.len() => {
                cli.max_mu = args[i + 1].parse().expect("--max-mu expects an integer");
                i += 2;
            }
            "--tail" if i + 1 < args.len() => {
                cli.tail = match args[i + 1].to_ascii_lowercase().as_str() {
                    "fanned" | "q64" => TailMode::Fanned,
                    "compact36" => TailMode::Compact36,
                    "compact32" => TailMode::Compact32,
                    "tucked" | "ultra" => TailMode::Tucked,
                    other => {
                        eprintln!(
                            "Unknown --tail '{other}' (expected fanned|tucked|compact36|compact32)"
                        );
                        std::process::exit(2);
                    }
                };
                i += 2;
            }
            "--packed" => {
                cli.packed = true;
                i += 1;
            }
            "--profile" => {
                cli.profile = true;
                i += 1;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: talon-bench [--suite pcs|pcs-ab|rokoko|bin|bin-r1|peregrine|all] [--tail fanned|tucked|compact36|compact32] [--threads N] [--packed] [--profile] [--max-mu N]"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    cli
}

fn bench_rokoko(cfg: &ProverConfig, max_mu: usize) {
    println!(
        "\n=== Kestrel RoKoko/Akita Parity (32-bit signed witness, 2x16-bit base-2^16 decomp, ell_w=4, threads={}, AVX-512={}) ===",
        cfg.resolved_threads(),
        talon_math::arch::avx512::has_avx512_q64(),
    );
    let seed = [0x42u8; 32];
    let (r_gad, c_16) = gadget_b16_point_i32();
    for &(label, mu, profile) in &[
        ("2^20 P160", 20usize, KestrelProfile::Profile160),
        ("2^26 P160", 26, KestrelProfile::Profile160),
        ("2^26 P192", 26, KestrelProfile::Profile192),
        ("2^28 P160", 28, KestrelProfile::Profile160),
        ("2^28 P192", 28, KestrelProfile::Profile192),
    ] {
        if mu > max_mu {
            continue;
        }
        let m_len = 1usize << mu;
        let mut prng = FastPrng::from_seed(&seed, 200 + mu as u64);
        let w_i32: Vec<i32> = (0..m_len).map(|_| prng.next_u64() as i32).collect();
        let r: Vec<Q64Ext> = (0..mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let claim = eval_mle_i32_q64_lsb(&w_i32, &r);
        let mut r_full = r.clone();
        r_full.push(r_gad);
        let claim_scaled = claim.mul(c_16);
        let n_sc = 2 * m_len;
        let rms16 = 32768.0f64 / 3.0f64.sqrt();
        let stage0_beta_w = ((32.0 * (n_sc as f64)).sqrt() * rms16 * 1.10).ceil() as u128;

        for mode in [
            TailMode::Fanned,
            TailMode::Compact36,
            TailMode::Compact32,
            TailMode::Tucked,
        ] {
            let tag = match mode {
                TailMode::Fanned => "Fanned   ",
                TailMode::Compact36 => "Compact36",
                TailMode::Compact32 => "Compact32",
                TailMode::Tucked => "Tucked   ",
            };
            let t_su = Instant::now();
            let params = KestrelParams::setup_with_tail_mode_and_beta_w(
                &seed,
                n_sc,
                profile,
                4,
                None,
                mode,
                Some(stage0_beta_w),
            );
            let su_ms = t_su.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let st = pcs_commit_i32_b16(&params, &w_i32, cfg);
            let cm_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let proof = pcs_open_i32_b16(&params, &st, &w_i32, &r_full, claim_scaled, cfg);
            let op_ms = t1.elapsed().as_secs_f64() * 1e3;

            let bytes = proof.to_bytes();
            let t_dec = Instant::now();
            let dec = kestrel_pcs::KestrelProof::from_bytes(&bytes, &params)
                .expect("canonical decode failed");
            let t2 = Instant::now();
            pcs_verify(&params, &st.commitment, &r_full, claim_scaled, &dec, cfg)
                .expect("verify failed");
            let vf_ms = t2.elapsed().as_secs_f64() * 1e3;
            let vf_dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            let (pq_bits, cl_bits) = params.core_svp_bits();
            println!(
                "{label:10} {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms cm={:6.1}ms open={:6.1}ms tot={:6.1}ms ver={:5.2}ms ({:5.2}ms dec)",
                cl_bits,
                pq_bits,
                (bytes.len() as f64) / 1024.0,
                su_ms,
                cm_ms,
                op_ms,
                cm_ms + op_ms,
                vf_ms,
                vf_dec_ms,
            );
        }
    }
}

fn bench_pcs_ab(cfg: &ProverConfig, max_mu: usize) {
    println!(
        "\n=== Kestrel Tail-Compression Ladder: Fanned vs Compact36 vs Compact32 vs Tucked (threads={}) ===",
        cfg.resolved_threads(),
    );
    let seed = [0x42u8; 32];
    for &(label, mu, profile, ell_w) in &[
        ("2^20 P160", 20usize, KestrelProfile::Profile160, 2usize),
        ("2^24 P160", 24, KestrelProfile::Profile160, 2),
        ("2^26 P160", 26, KestrelProfile::Profile160, 2),
        ("2^26 F32K", 26, KestrelProfile::Profile160, 3),
        ("2^26 P192", 26, KestrelProfile::Profile192, 2),
        ("2^28 P160", 28, KestrelProfile::Profile160, 2),
        ("2^28 P192", 28, KestrelProfile::Profile192, 2),
    ] {
        if mu > max_mu {
            continue;
        }
        let m_len = 1usize << mu;
        let mut prng = FastPrng::from_seed(&seed, 100 + mu as u64);
        let is_f32k = label.contains("F32K");
        let (w_i64, w_i8): (Vec<i64>, Vec<i8>) = if is_f32k {
            (
                (0..m_len)
                    .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
                    .collect(),
                Vec::new(),
            )
        } else {
            (
                Vec::new(),
                (0..m_len)
                    .map(|_| (((prng.next_u64() % 256) as i64) - 128) as i8)
                    .collect(),
            )
        };
        let r: Vec<Q64Ext> = (0..mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let claim = if is_f32k {
            eval_mle_i64_q64_lsb(&w_i64, &r)
        } else {
            eval_mle_i8_q64_lsb(&w_i8, &r)
        };

        for mode in [
            TailMode::Fanned,
            TailMode::Compact36,
            TailMode::Compact32,
            TailMode::Tucked,
        ] {
            let tag = match mode {
                TailMode::Fanned => "Fanned   ",
                TailMode::Compact36 => "Compact36",
                TailMode::Compact32 => "Compact32",
                TailMode::Tucked => "Tucked   ",
            };
            let t_su = Instant::now();
            let params =
                KestrelParams::setup_with_tail_mode(&seed, m_len, profile, ell_w, None, mode);
            let su_ms = t_su.elapsed().as_secs_f64() * 1e3;

            let t0 = Instant::now();
            let st = if is_f32k {
                pcs_commit(&params, &w_i64, cfg)
            } else {
                pcs_commit_i8(&params, &w_i8, cfg)
            };
            let cm_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            let proof = if is_f32k {
                pcs_open(&params, &st, &w_i64, &r, claim, cfg)
            } else {
                pcs_open_i8(&params, &st, &w_i8, &r, claim, cfg)
            };
            let op_ms = t1.elapsed().as_secs_f64() * 1e3;

            let bytes = proof.to_bytes();
            let t_dec = Instant::now();
            let dec = kestrel_pcs::KestrelProof::from_bytes(&bytes, &params)
                .expect("canonical decode failed");
            let t2 = Instant::now();
            pcs_verify(&params, &st.commitment, &r, claim, &dec, cfg).expect("verify failed");
            let vf_ms = t2.elapsed().as_secs_f64() * 1e3;
            let vf_dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            let (pq_bits, cl_bits) = params.core_svp_bits();
            let bd = proof.wire_breakdown(&params);
            println!(
                "{label:10} {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB (out={:4.1}K tail={:4.1}K) | su={:5.1}ms cm={:6.1}ms open={:6.1}ms tot={:6.1}ms ver={:5.2}ms ({:5.2}ms dec)",
                cl_bits,
                pq_bits,
                (bytes.len() as f64) / 1024.0,
                (bd.stage_nodes_bytes + bd.stage_kn_bytes + bd.stage_sc_bytes) as f64 / 1024.0,
                (bd.tail_nodes_bytes
                    + bd.tail_z_bytes
                    + bd.tail_kn_bytes
                    + bd.tail_sc_bytes
                    + bd.leaf_bytes) as f64
                    / 1024.0,
                su_ms,
                cm_ms,
                op_ms,
                cm_ms + op_ms,
                vf_ms,
                vf_dec_ms,
            );
        }
    }
}

fn bench_pcs(cfg: &ProverConfig, max_mu: usize) {
    println!(
        "\n=== Kestrel Prime-Field KN-Reset PCS (threads={}, AVX-512={}) ===",
        cfg.resolved_threads(),
        talon_math::arch::avx512::has_avx512_q64()
    );
    let seed = [0x42u8; 32];
    for &(label, mu, profile, ell_w) in &[
        ("2^20 P128", 20usize, KestrelProfile::Profile128, 2usize),
        ("2^20 P160", 20, KestrelProfile::Profile160, 2),
        ("2^22 P160", 22, KestrelProfile::Profile160, 2),
        ("2^24 P160", 24, KestrelProfile::Profile160, 2),
        ("2^26 P160", 26, KestrelProfile::Profile160, 2),
        ("2^26 F32K", 26, KestrelProfile::Profile160, 3),
    ] {
        if mu > max_mu {
            continue;
        }
        let m_len = 1usize << mu;
        let params = KestrelParams::setup(&seed, m_len, profile, ell_w, None);
        let mut prng = FastPrng::from_seed(&seed, 100 + mu as u64);
        let is_f32k = label.contains("F32K");
        let (w_i64, w_i8): (Vec<i64>, Vec<i8>) = if is_f32k {
            (
                (0..m_len)
                    .map(|_| ((prng.next_u64() % 12289) as i64) - 6144)
                    .collect(),
                Vec::new(),
            )
        } else {
            (
                Vec::new(),
                (0..m_len)
                    .map(|_| (((prng.next_u64() % 256) as i64) - 128) as i8)
                    .collect(),
            )
        };
        let r: Vec<Q64Ext> = (0..mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let claim = if is_f32k {
            eval_mle_i64_q64_lsb(&w_i64, &r)
        } else {
            eval_mle_i8_q64_lsb(&w_i8, &r)
        };

        let t0 = Instant::now();
        let st = if is_f32k {
            pcs_commit(&params, &w_i64, cfg)
        } else {
            pcs_commit_i8(&params, &w_i8, cfg)
        };
        let cm_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        let proof = if is_f32k {
            pcs_open(&params, &st, &w_i64, &r, claim, cfg)
        } else {
            pcs_open_i8(&params, &st, &w_i8, &r, claim, cfg)
        };
        let op_ms = t1.elapsed().as_secs_f64() * 1e3;

        let bytes = proof.to_bytes();
        let dec = kestrel_pcs::KestrelProof::from_bytes(&bytes, &params)
            .expect("canonical decode failed");
        let t2 = Instant::now();
        pcs_verify(&params, &st.commitment, &r, claim, &dec, cfg).expect("verify failed");
        let vf_ms = t2.elapsed().as_secs_f64() * 1e3;

        let (pq_bits, cl_bits) = params.core_svp_bits();
        println!(
            "{label:12} | {:5.1}b cl/{:5.1}b PQ | proof={:6.1} KiB (wire) | cm={:6.1}ms | open={:6.1}ms | tot={:6.1}ms | ver={:5.2}ms",
            cl_bits,
            pq_bits,
            (bytes.len() as f64) / 1024.0,
            cm_ms,
            op_ms,
            cm_ms + op_ms,
            vf_ms,
        );
    }
}

fn run_bin_case<const KAPPA_S: usize, const NP: usize>(
    tag: &str,
    mu: usize,
    profile: KestrelProfile,
    tail: TailMode,
    cfg: &ProverConfig,
    packed: bool,
    show_prof: bool,
) {
    let seed = [0x42u8; 32];
    let params = KestrelBinParams::<KAPPA_S, NP>::setup_with_tail_mode(mu, profile, &seed, tail);
    let mut prng = FastPrng::from_seed(&seed, 1777 + mu as u64);
    let r_query: Vec<F2_162> = (0..mu)
        .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
        .collect();
    let (w1_opt, w1_pk_opt, claim) = if packed {
        let mut prng_w = FastPrng::from_seed(&seed, 777 + mu as u64);
        let n_s = params.layout.n_s;
        let m_s = params.layout.m_s;
        let r_s = params.layout.r_s;
        let mut pk = Vec::with_capacity(n_s);
        for _ in 0..n_s {
            let quad = [
                F2_162::from_limbs(prng_w.next_u64(), prng_w.next_u64(), prng_w.next_u64()),
                F2_162::from_limbs(prng_w.next_u64(), prng_w.next_u64(), prng_w.next_u64()),
                F2_162::from_limbs(prng_w.next_u64(), prng_w.next_u64(), prng_w.next_u64()),
                F2_162::from_limbs(prng_w.next_u64(), prng_w.next_u64(), prng_w.next_u64()),
            ];
            pk.push(pack_4_f2_162_to_s648_bytes(&quad));
        }
        let eq_row = build_eq_table_f2_162_lsb(&r_query[..2 + params.layout.log_r_s]);
        let eq_col = build_eq_table_f2_162_lsb(&r_query[2 + params.layout.log_r_s..]);
        let mut cl = F2_162::ZERO;
        for (j, &ec) in eq_col.iter().enumerate().take(m_s) {
            let col = &pk[j * r_s..(j + 1) * r_s];
            let mut acc = F2_162::ZERO;
            for (rho, bytes) in col.iter().enumerate() {
                let q = unpack_s648_bytes_to_4_f2_162(bytes);
                let base = rho * 4;
                for u in 0..4 {
                    if !q[u].is_zero() {
                        acc = acc.add(q[u].mul(eq_row[base + u]));
                    }
                }
            }
            cl = cl.add(acc.mul(ec));
        }
        (None, Some(pk), cl)
    } else {
        let mut prng_w = FastPrng::from_seed(&seed, 777 + mu as u64);
        let w1: Vec<F2_162> = (0..params.layout.n_elems)
            .map(|_| F2_162::from_limbs(prng_w.next_u64(), prng_w.next_u64(), prng_w.next_u64()))
            .collect();
        let cl = eval_mle_f2_162_lsb(&w1, &r_query);
        (Some(w1), None, cl)
    };

    let bits = params.total_bits();
    let mb = (bits as f64) / (8.0 * 1e6);

    let run_one = |label: &str, wit: BinaryWitness<'_>| {
        let (st, cprof) = bin_commit_prof(&params, wit, cfg);
        let (proof, oprof) = bin_open_prof(&params, &st, wit, &r_query, claim, cfg);
        let bytes = proof.to_bytes();
        let dec = kestrel_bin::KestrelBinProof::<KAPPA_S, NP>::from_bytes(&bytes, &params)
            .expect("canonical decode failed");
        let tv = Instant::now();
        bin_verify(&params, &st.commitment, &r_query, claim, &dec, cfg).expect("verify failed");
        let vf_ms = tv.elapsed().as_secs_f64() * 1e3;

        if show_prof {
            println!(
                "  [{label} cm] a1={:.1}ms pack_t={:.1}ms s2_left={:.1}ms",
                cprof.stage1_ajtai_ms, cprof.pack_t_ms, cprof.stage2_left_ms
            );
            println!(
                "  [{label} op] z1={:.1} fold={:.1} quot={:.1} slift={:.1} s2_r+kn={:.1} buildL={:.1} (adjT={:.1} w_row={:.1} kn={:.1}) b1_sc={:.1} s2_op={:.1}",
                oprof.z1_ms,
                oprof.fold_ms,
                oprof.quot_ms,
                oprof.s_lift_ms,
                oprof.stage2_right_kn_ms,
                oprof.build_l_adj_t_ms + oprof.build_l_w_row_ms + oprof.build_l_kn_ms,
                oprof.build_l_adj_t_ms,
                oprof.build_l_w_row_ms,
                oprof.build_l_kn_ms,
                oprof.bridge1_sc_ms,
                oprof.stage2_open_ms,
            );
        }
        let cm_mbs = mb / (cprof.total_ms * 1e-3);
        let (s1_pq, _s1_cl) = params.stage1_core_svp_bits();
        let (s2_pq, s2_cl) = params.stage2.core_svp_bits();
        println!(
            "2^{mu:<2} {label:12} | {:6.1}M b ({:5.1} MB) | s1={:5.1}pq s2={:5.1}cl/{:5.1}pq | proof={:6.1} KiB | cm={:6.1}ms ({:6.1} MB/s) | open={:6.1}ms | tot={:6.1}ms | ver={:5.2}ms",
            (bits as f64) / 1e6,
            mb,
            s1_pq,
            s2_cl,
            s2_pq,
            (bytes.len() as f64) / 1024.0,
            cprof.total_ms,
            cm_mbs,
            oprof.total_ms,
            cprof.total_ms + oprof.total_ms,
            vf_ms,
        );
    };

    if let Some(w1_pk) = w1_pk_opt {
        run_one(&format!("{tag}*"), BinaryWitness::PackedS648(&w1_pk));
    } else if let Some(w1) = w1_opt {
        run_one(tag, BinaryWitness::F2Slice(&w1));
    }
}

fn bench_bin_v2(cfg: &ProverConfig, max_mu: usize, packed: bool, prof: bool, tail: TailMode) {
    println!(
        "\n=== Kestrel-Bin v2 (kappa_S=2, NP=3 universal & NP=2 fast, tail={tail:?}, threads={}, AVX-512BW={}) ===",
        cfg.resolved_threads(),
        has_avx512bw()
    );
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<2, 3>(
                "V2-3p-P160",
                mu,
                KestrelProfile::Profile160,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
    println!("---");
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<2, 2>(
                "V2-P160",
                mu,
                KestrelProfile::Profile160,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
    println!("---");
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<2, 2>(
                "V2-P128",
                mu,
                KestrelProfile::Profile128,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
}

fn bench_bin_r1(cfg: &ProverConfig, max_mu: usize, packed: bool, prof: bool, tail: TailMode) {
    println!(
        "\n=== Kestrel-Bin Rank-1 (100b+ PQ Stage-1, kappa_S=1, tail={tail:?}, threads={}, AVX-512BW={}) ===",
        cfg.resolved_threads(),
        has_avx512bw()
    );
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<1, 3>(
                "R1-3p-P160",
                mu,
                KestrelProfile::Profile160,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
    println!("---");
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<1, 2>(
                "R1-2p-P160",
                mu,
                KestrelProfile::Profile160,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
    println!("---");
    for &mu in &[20usize, 22, 23, 24] {
        if mu <= max_mu {
            run_bin_case::<1, 2>(
                "R1-2p-P128",
                mu,
                KestrelProfile::Profile128,
                tail,
                cfg,
                packed,
                prof,
            );
        }
    }
}

fn bench_peregrine(
    cfg: &ProverConfig,
    max_mu: usize,
    show_prof: bool,
    tail_filter: Option<TailMode>,
) {
    println!(
        "\n=== Peregrine (Single-Field Q64Ext + Kestrel PCS, threads={}, AVX-512={}) ===",
        cfg.resolved_threads(),
        talon_math::arch::avx512::has_avx512_q64(),
    );
    let seed = [0x99u8; 32];
    let ntt12289 = talon_math::ring::ntt::NttPlan::new(FALCON_Q as u32, FALCON_N);
    let modes: Vec<TailMode> = match tail_filter {
        Some(m) => vec![m],
        None => vec![TailMode::Fanned, TailMode::Tucked],
    };

    talon_math::config::with_threads(cfg.threads, || {
        for &n_sigs in &[256usize, 1024, 4096, 32768] {
            let log_n = n_sigs.trailing_zeros() as usize;
            if log_n + 9 > max_mu {
                continue;
            }
            let mut prng = FastPrng::from_seed(&[0x77u8; 32], n_sigs as u64);
            let mut target = [0i64; FALCON_N];
            for c in &mut target {
                *c = (prng.next_u64() % (FALCON_Q as u64)) as i64;
            }
            let mut target_ntt = [0i32; FALCON_N];
            for j in 0..FALCON_N {
                target_ntt[j] = target[j] as i32;
            }
            ntt12289.forward(&mut target_ntt);

            let mut pks_i16 = vec![[0i16; FALCON_N]; n_sigs];
            let bitmask = vec![true; n_sigs];
            let mut sigs_i16 = Vec::with_capacity(n_sigs);
            for i in 0..n_sigs {
                let mut s1 = [0i16; FALCON_N];
                let mut s2 = [0i16; FALCON_N];
                for j in 0..FALCON_N {
                    s1[j] = ((prng.next_u64() % 201) as i16) - 100;
                    s2[j] = ((prng.next_u64() % 201) as i16) - 100;
                }
                let mut s1_ntt = [0i32; FALCON_N];
                let mut s2_ntt = [0i32; FALCON_N];
                for j in 0..FALCON_N {
                    s1_ntt[j] = s1[j] as i32;
                    s2_ntt[j] = s2[j] as i32;
                }
                ntt12289.forward(&mut s1_ntt);
                ntt12289.forward(&mut s2_ntt);
                while s2_ntt.iter().any(|&v| (v as i64).rem_euclid(FALCON_Q) == 0) {
                    s2[0] += 1;
                    for j in 0..FALCON_N {
                        s2_ntt[j] = s2[j] as i32;
                    }
                    ntt12289.forward(&mut s2_ntt);
                }
                let mut h_ntt = [0i32; FALCON_N];
                for j in 0..FALCON_N {
                    let s2v = (s2_ntt[j] as i64).rem_euclid(FALCON_Q);
                    let num = (target_ntt[j] as i64 - s1_ntt[j] as i64).rem_euclid(FALCON_Q);
                    let inv = mod_inv_const(s2v as u64, FALCON_Q as u64) as i64;
                    h_ntt[j] = ((num * inv) % FALCON_Q) as i32;
                }
                ntt12289.inverse(&mut h_ntt);
                for j in 0..FALCON_N {
                    let m = (h_ntt[j] as i64).rem_euclid(FALCON_Q);
                    pks_i16[i][j] = (if m > 6144 { m - FALCON_Q } else { m }) as i16;
                }
                sigs_i16.push(Some(FalconSignatureI16 { s1, s2 }));
            }
            let target_i16: [i16; FALCON_N] = std::array::from_fn(|j| {
                let m = target[j].rem_euclid(FALCON_Q);
                (if m > 6144 { m - FALCON_Q } else { m }) as i16
            });

            for &tail in &modes {
                let tag = match tail {
                    TailMode::Fanned => "Fanned   ",
                    TailMode::Compact36 => "Compact36",
                    TailMode::Compact32 => "Compact32",
                    TailMode::Tucked => "Tucked   ",
                };
                let t_su = Instant::now();
                let agg = Peregrine::setup_128bit_pq(&seed, n_sigs, tail);
                let su_ms = t_su.elapsed().as_secs_f64() * 1e3;
                let (pq_s, cl_s) = agg.pcs_streaming.core_svp_bits();

                // 1. Streaming-PK mode (Common target, pure FIPS-202 SHAKE256 default)
                let t0 = Instant::now();
                let (proof_s, sprof) = agg
                    .aggregate_streaming_i16_compact(
                        &pks_i16,
                        StreamingTargets::Common(&target_i16),
                        &bitmask,
                        &sigs_i16,
                        cfg,
                    )
                    .expect("aggregate_streaming_i16_compact failed");
                let pr_s_ms = t0.elapsed().as_secs_f64() * 1e3;
                if show_prof {
                    println!(
                        "  [Stream prof] h_ntt={:.1}ms wit={:.1}ms cm={:.1}ms stmt={:.1}ms bin1={:.1}ms h_tilde={:.1}ms piop_sc={:.1}ms pcs_op={:.1}ms",
                        sprof.h_ntt_ms,
                        sprof.witness_ms,
                        sprof.commit_ms,
                        sprof.stmt_hash_ms,
                        sprof.bin1_ms,
                        sprof.h_tilde_ms,
                        sprof.piop_sc_ms,
                        sprof.pcs_open_ms,
                    );
                }
                let bytes_s = proof_s.to_bytes();
                let t_dec_s = Instant::now();
                let dec_s = StreamingProof::from_bytes(&bytes_s, n_sigs, &agg.pcs_streaming)
                    .expect("StreamingProof decode failed");
                let t_v_s = Instant::now();
                agg.verify_streaming_i16(
                    &pks_i16,
                    StreamingTargets::Common(&target_i16),
                    &bitmask,
                    &dec_s,
                    cfg,
                )
                .expect("verify_streaming_i16 failed");
                let vf_s_ms = t_v_s.elapsed().as_secs_f64() * 1e3;
                let vf_s_dec_ms = t_dec_s.elapsed().as_secs_f64() * 1e3;

                println!(
                    "N={n_sigs:<5} Stream-C {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms dec)",
                    cl_s,
                    pq_s,
                    (bytes_s.len() as f64) / 1024.0,
                    su_ms,
                    pr_s_ms,
                    (n_sigs as f64) / (pr_s_ms * 1e-3),
                    vf_s_ms,
                    vf_s_dec_ms,
                );

                // 2. Streaming-PK PerRecord (genuinely distinct per-record targets & matching PKs)
                //    + optional BLAKE3 parity route at N = 32,768.
                //    NOTE: For real `fn-dsa 0.3.0` end-to-end parity (canonical bytes, HashToPoint,
                //    native verification, wire serialization), use `--suite peregrine-fndsa`.
                if n_sigs == 32768 {
                    let mut pks_p_i16 = vec![[0i16; FALCON_N]; n_sigs];
                    let mut targets_per_rec_i16 = vec![[0i16; FALCON_N]; n_sigs];
                    let mut prng_p = FastPrng::from_seed(&[0x55u8; 32], n_sigs as u64);
                    for i in 0..n_sigs {
                        let mut t_ntt = [0i32; FALCON_N];
                        for j in 0..FALCON_N {
                            let r = (prng_p.next_u64() % (FALCON_Q as u64)) as i64;
                            t_ntt[j] = r as i32;
                            targets_per_rec_i16[i][j] =
                                (if r > 6144 { r - FALCON_Q } else { r }) as i16;
                        }
                        ntt12289.forward(&mut t_ntt);
                        let sig = sigs_i16[i].as_ref().unwrap();
                        let mut s1_ntt = [0i32; FALCON_N];
                        let mut s2_ntt = [0i32; FALCON_N];
                        for j in 0..FALCON_N {
                            s1_ntt[j] = (sig.s1[j] as i64).rem_euclid(FALCON_Q) as i32;
                            s2_ntt[j] = (sig.s2[j] as i64).rem_euclid(FALCON_Q) as i32;
                        }
                        ntt12289.forward(&mut s1_ntt);
                        ntt12289.forward(&mut s2_ntt);
                        let mut h_ntt = [0i32; FALCON_N];
                        for j in 0..FALCON_N {
                            let s2v = (s2_ntt[j] as i64).rem_euclid(FALCON_Q);
                            let num = (t_ntt[j] as i64 - s1_ntt[j] as i64).rem_euclid(FALCON_Q);
                            let inv = mod_inv_const(s2v as u64, FALCON_Q as u64) as i64;
                            h_ntt[j] = ((num * inv) % FALCON_Q) as i32;
                        }
                        ntt12289.inverse(&mut h_ntt);
                        for j in 0..FALCON_N {
                            let m = (h_ntt[j] as i64).rem_euclid(FALCON_Q);
                            pks_p_i16[i][j] = (if m > 6144 { m - FALCON_Q } else { m }) as i16;
                        }
                    }
                    let t_p = Instant::now();
                    let (proof_p, _) = agg
                        .aggregate_streaming_i16_compact(
                            &pks_p_i16,
                            StreamingTargets::PerRecord(&targets_per_rec_i16),
                            &bitmask,
                            &sigs_i16,
                            cfg,
                        )
                        .expect("aggregate_streaming_i16_compact per-record failed");
                    let bytes_p = proof_p.to_bytes();
                    let pr_p_ms = t_p.elapsed().as_secs_f64() * 1e3;
                    let t_dec_p = Instant::now();
                    let dec_p = StreamingProof::from_bytes(&bytes_p, n_sigs, &agg.pcs_streaming)
                        .expect("StreamingProof per-record decode failed");
                    let t_v_p = Instant::now();
                    agg.verify_streaming_i16(
                        &pks_p_i16,
                        StreamingTargets::PerRecord(&targets_per_rec_i16),
                        &bitmask,
                        &dec_p,
                        cfg,
                    )
                    .expect("verify_streaming_i16 per-record failed");
                    let vf_p_ms = t_v_p.elapsed().as_secs_f64() * 1e3;
                    let vf_p_dec_ms = t_dec_p.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "N={n_sigs:<5} Stream-P {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms dec)",
                        cl_s,
                        pq_s,
                        (bytes_p.len() as f64) / 1024.0,
                        su_ms,
                        pr_p_ms,
                        (n_sigs as f64) / (pr_p_ms * 1e-3),
                        vf_p_ms,
                        vf_p_dec_ms,
                    );

                    // BLAKE3 statement-prehash parity route (Common + PerRecord)
                    let agg_b3 = Peregrine::setup_128bit_pq(&seed, n_sigs, tail)
                        .with_prehash_mode(PrehashMode::Blake3);
                    let t_bc = Instant::now();
                    let (proof_bc, b3prof) = agg_b3
                        .aggregate_streaming_i16_compact(
                            &pks_i16,
                            StreamingTargets::Common(&target_i16),
                            &bitmask,
                            &sigs_i16,
                            cfg,
                        )
                        .expect("aggregate_streaming_i16_compact blake3 common failed");
                    let bytes_bc = proof_bc.to_bytes();
                    let pr_bc_ms = t_bc.elapsed().as_secs_f64() * 1e3;
                    if show_prof {
                        println!(
                            "  [B3-C   prof] stmt={:.1}ms h_ntt={:.1}ms wit={:.1}ms cm={:.1}ms bin1={:.1}ms h_tilde={:.1}ms piop_sc={:.1}ms pcs_op={:.1}ms",
                            b3prof.stmt_hash_ms,
                            b3prof.h_ntt_ms,
                            b3prof.witness_ms,
                            b3prof.commit_ms,
                            b3prof.bin1_ms,
                            b3prof.h_tilde_ms,
                            b3prof.piop_sc_ms,
                            b3prof.pcs_open_ms,
                        );
                    }
                    let t_dec_bc = Instant::now();
                    let dec_bc =
                        StreamingProof::from_bytes(&bytes_bc, n_sigs, &agg_b3.pcs_streaming)
                            .expect("StreamingProof blake3 common decode failed");
                    let t_v_bc = Instant::now();
                    agg_b3
                        .verify_streaming_i16(
                            &pks_i16,
                            StreamingTargets::Common(&target_i16),
                            &bitmask,
                            &dec_bc,
                            cfg,
                        )
                        .expect("verify_streaming_i16 blake3 common failed");
                    let vf_bc_ms = t_v_bc.elapsed().as_secs_f64() * 1e3;
                    let vf_bc_dec_ms = t_dec_bc.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "N={n_sigs:<5} Strm-CB3 {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms dec)",
                        cl_s,
                        pq_s,
                        (bytes_bc.len() as f64) / 1024.0,
                        su_ms,
                        pr_bc_ms,
                        (n_sigs as f64) / (pr_bc_ms * 1e-3),
                        vf_bc_ms,
                        vf_bc_dec_ms,
                    );

                    let t_bp = Instant::now();
                    let (proof_bp, _) = agg_b3
                        .aggregate_streaming_i16_compact(
                            &pks_p_i16,
                            StreamingTargets::PerRecord(&targets_per_rec_i16),
                            &bitmask,
                            &sigs_i16,
                            cfg,
                        )
                        .expect("aggregate_streaming_i16_compact blake3 per-record failed");
                    let bytes_bp = proof_bp.to_bytes();
                    let pr_bp_ms = t_bp.elapsed().as_secs_f64() * 1e3;
                    let t_dec_bp = Instant::now();
                    let dec_bp =
                        StreamingProof::from_bytes(&bytes_bp, n_sigs, &agg_b3.pcs_streaming)
                            .expect("StreamingProof blake3 per-record decode failed");
                    let t_v_bp = Instant::now();
                    agg_b3
                        .verify_streaming_i16(
                            &pks_p_i16,
                            StreamingTargets::PerRecord(&targets_per_rec_i16),
                            &bitmask,
                            &dec_bp,
                            cfg,
                        )
                        .expect("verify_streaming_i16 blake3 per-record failed");
                    let vf_bp_ms = t_v_bp.elapsed().as_secs_f64() * 1e3;
                    let vf_bp_dec_ms = t_dec_bp.elapsed().as_secs_f64() * 1e3;
                    println!(
                        "N={n_sigs:<5} Strm-PB3 {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms dec)",
                        cl_s,
                        pq_s,
                        (bytes_bp.len() as f64) / 1024.0,
                        su_ms,
                        pr_bp_ms,
                        (n_sigs as f64) / (pr_bp_ms * 1e-3),
                        vf_bp_ms,
                        vf_bp_dec_ms,
                    );
                }

                // 3. Epoch-registry mode (0 raw PKs on verifier, zero-copy H-split Split-Root!)
                let reg = agg.build_epoch_registry_i16(&pks_i16, cfg);
                let vk = Peregrine::epoch_verifier_key(&reg);
                let (pq_e, cl_e) = agg.pcs_epoch.core_svp_bits();
                let t1 = Instant::now();
                let (proof_e, eprof) = agg
                    .aggregate_epoch_i16(&reg, &target_i16, &bitmask, &sigs_i16, cfg)
                    .expect("aggregate_epoch_i16 failed");
                let pr_e_ms = t1.elapsed().as_secs_f64() * 1e3;
                if show_prof {
                    println!(
                        "  [Epoch  prof] wit={:.1}ms cm={:.1}ms stmt={:.1}ms bin1={:.1}ms h_tilde={:.1}ms piop_sc={:.1}ms off={:.1}ms pcs_op={:.1}ms",
                        eprof.witness_ms,
                        eprof.commit_ms,
                        eprof.stmt_hash_ms,
                        eprof.bin1_ms,
                        eprof.h_tilde_ms,
                        eprof.piop_sc_ms,
                        eprof.offload_ms,
                        eprof.pcs_open_ms,
                    );
                }
                let bytes_e = proof_e.to_bytes();
                let t_dec_e = Instant::now();
                let dec_e = EpochProof::from_bytes(&bytes_e, n_sigs, &agg.pcs_epoch)
                    .expect("EpochProof decode failed");
                let t_v_e = Instant::now();
                agg.verify_epoch_i16(&vk, &target_i16, &bitmask, &dec_e, cfg)
                    .expect("verify_epoch_i16 failed");
                let vf_e_ms = t_v_e.elapsed().as_secs_f64() * 1e3;
                let vf_e_dec_ms = t_dec_e.elapsed().as_secs_f64() * 1e3;

                println!(
                    "N={n_sigs:<5} Epoch    {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms dec)",
                    cl_e,
                    pq_e,
                    (bytes_e.len() as f64) / 1024.0,
                    su_ms,
                    pr_e_ms,
                    (n_sigs as f64) / (pr_e_ms * 1e-3),
                    vf_e_ms,
                    vf_e_dec_ms,
                );
            }
        }
    });
}

/// Real `fn-dsa 0.3.0` end-to-end parity benchmark comparing `Peregrine-Alg` (algebraic
/// Falcon-512) and `Peregrine-FNDSA` (exact Aerie compressed-encoding statement) on identical
/// raw canonical inputs, timers (including `HashToPoint`, native verify, `to_bytes()` / `from_bytes()`),
/// and seed (`0xA3E1_5120`) as Aerie's `falcon` / `falcon_kestrel` harnesses.
fn bench_peregrine_fndsa(
    cfg: &ProverConfig,
    max_mu: usize,
    show_prof: bool,
    only_tail: Option<TailMode>,
) {
    let seed = [0x42u8; 32];
    let cfg_1t = ProverConfig::with_threads(1);
    let max_n = if max_mu < 15 { 1usize << max_mu } else { 32768 };

    talon_math::config::with_threads(cfg.threads, || {
        println!(
            "\n=== Peregrine Real FN-DSA v1.2 End-to-End Parity (fn-dsa 0.3.0, seed=0xA3E15120, threads={}, AVX-512={}) ===",
            talon_math::config::num_threads(),
            has_avx512bw()
        );
        let tails: Vec<TailMode> = match only_tail {
            Some(t) => vec![t],
            None => vec![TailMode::Fanned, TailMode::Tucked],
        };

        for &n_sigs in &[256usize, 1024, 4096, 32768] {
            if n_sigs > max_n {
                continue;
            }
            let t_gen = Instant::now();
            let corpus =
                generate_honest_fndsa512_corpus(n_sigs, 0xA3E1_5120, FndsaSaltMode::Common);
            eprintln!(
                "# generated honest fn-dsa 0.3.0 Falcon-512 corpus: N={n_sigs} salt_mode=common ({:.1}s)",
                t_gen.elapsed().as_secs_f64()
            );

            for &tail in &tails {
                let tag = match tail {
                    TailMode::Fanned => "Fanned",
                    TailMode::Compact36 => "Comp36",
                    TailMode::Compact32 => "Comp32",
                    TailMode::Tucked => "Tucked",
                };

                // 1. Peregrine-Alg (end-to-end from raw bytes, algebraic Falcon-512 relation)
                let t_su_a = Instant::now();
                let alg = Peregrine::setup_128bit_pq(&seed, n_sigs, tail);
                let su_a_ms = t_su_a.elapsed().as_secs_f64() * 1e3;
                let (pq_a, cl_a) = alg.pcs_streaming.core_svp_bits();

                let (bytes_a, pa) = alg
                    .prove_fndsa_alg_bytes(
                        &corpus.pks,
                        &corpus.messages,
                        &corpus.sigs,
                        FndsaSaltMode::Common,
                        cfg,
                    )
                    .expect("peregrine-alg prove_fndsa_alg_bytes failed");
                let va_par = alg
                    .verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes_a, cfg)
                    .expect("peregrine-alg verify (par) failed");
                let va_1t = alg
                    .verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes_a, &cfg_1t)
                    .expect("peregrine-alg verify (1t) failed");

                println!(
                    "N={n_sigs:<5} P-Alg   {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB ({} B) | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms 1t)",
                    cl_a,
                    pq_a,
                    (bytes_a.len() as f64) / 1024.0,
                    bytes_a.len(),
                    su_a_ms,
                    pa.total_ms,
                    (n_sigs as f64) / (pa.total_ms * 1e-3),
                    va_par.total_ms,
                    va_1t.total_ms,
                );
                if show_prof {
                    println!(
                        "  [Alg  prove] dec={:.1} h2p={:.1} stmt={:.1} hntt={:.1} wit={:.1} cm={:.1} b1={:.1} ht={:.1} sc={:.1} pcs={:.1} enc={:.2} | [ver par] dec={:.2} h2p={:.2} stmt={:.2} pk={:.2} piop={:.2} pcs={:.2}",
                        pa.prep_decode_ms,
                        pa.prep_h2p_ms,
                        pa.stmt_hash_ms,
                        pa.h_ntt_ms,
                        pa.witness_ms,
                        pa.commit_ms,
                        pa.bin1_ms,
                        pa.h_tilde_ms,
                        pa.piop_sc_ms,
                        pa.pcs_open_ms,
                        pa.encode_ms,
                        va_par.decode_ms,
                        va_par.h2p_ms,
                        va_par.stmt_hash_ms,
                        va_par.pk_dot_ms,
                        va_par.piop_ver_ms,
                        va_par.pcs_ver_ms,
                    );
                }

                // 2. Peregrine-FNDSA (end-to-end from raw bytes, EXACT Aerie compressed-encoding statement)
                let t_su_f = Instant::now();
                let full = PeregrineFndsa::setup_128bit_pq(&seed, n_sigs, tail);
                let su_f_ms = t_su_f.elapsed().as_secs_f64() * 1e3;
                let (pq_f, cl_f) = full.pcs.core_svp_bits();

                let (bytes_f, pf) = full
                    .prove_bytes(
                        &corpus.pks,
                        &corpus.messages,
                        &corpus.sigs,
                        FndsaSaltMode::Common,
                        cfg,
                    )
                    .expect("peregrine-fndsa prove_bytes failed");
                let vf_par = full
                    .verify_bytes(&corpus.pks, &corpus.messages, &bytes_f, cfg)
                    .expect("peregrine-fndsa verify (par) failed");
                let vf_1t = full
                    .verify_bytes(&corpus.pks, &corpus.messages, &bytes_f, &cfg_1t)
                    .expect("peregrine-fndsa verify (1t) failed");

                println!(
                    "N={n_sigs:<5} P-FNDSA {tag} | {:5.1}b/{:5.1}b PQ | proof={:6.2} KiB ({} B) | su={:5.1}ms | prove={:6.1}ms ({:7.0} sigs/s) | ver={:5.2}ms ({:5.2}ms 1t)",
                    cl_f,
                    pq_f,
                    (bytes_f.len() as f64) / 1024.0,
                    bytes_f.len(),
                    su_f_ms,
                    pf.total_ms,
                    (n_sigs as f64) / (pf.total_ms * 1e-3),
                    vf_par.total_ms,
                    vf_1t.total_ms,
                );
                if show_prof {
                    println!(
                        "  [Full prove] dec={:.1} h2p={:.1} stmt={:.1} hntt={:.1} wit={:.1} cm={:.1} b1={:.1} s1={:.1} s2={:.1} ht={:.1} s3={:.1} pcs={:.1} enc={:.2} | [ver par] dec={:.2} h2p={:.2} stmt={:.2} pk={:.2} piop={:.2} pcs={:.2}",
                        pf.prep_decode_ms,
                        pf.prep_h2p_ms,
                        pf.stmt_hash_ms,
                        pf.h_ntt_ms,
                        pf.witness_ms,
                        pf.commit_ms,
                        pf.bin1_ms,
                        pf.stage1_ms,
                        pf.stage2_ms,
                        pf.h_tilde_ms,
                        pf.piop_sc_ms,
                        pf.pcs_open_ms,
                        pf.encode_ms,
                        vf_par.decode_ms,
                        vf_par.h2p_ms,
                        vf_par.stmt_hash_ms,
                        vf_par.pk_dot_ms,
                        vf_par.piop_ver_ms,
                        vf_par.pcs_ver_ms,
                    );
                }
            }
        }
    });
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(first) = raw_args.first()
        && (first.starts_with("csv-") || first == "csv-help")
    {
        csv::run_csv_subcommand(first, &raw_args[1..]);
        return;
    }

    let cli = parse_cli();
    let cfg = match cli.threads {
        Some(n) => ProverConfig::with_threads(n),
        None => ProverConfig::auto(),
    };
    match cli.suite.as_str() {
        "pcs" => bench_pcs(&cfg, cli.max_mu),
        "pcs-ab" => bench_pcs_ab(&cfg, cli.max_mu),
        "rokoko" => bench_rokoko(&cfg, cli.max_mu),
        "bin" => bench_bin_v2(&cfg, cli.max_mu, cli.packed, cli.profile, cli.tail),
        "bin-r1" => bench_bin_r1(&cfg, cli.max_mu, cli.packed, cli.profile, cli.tail),
        "peregrine" | "peregrine-v5" => bench_peregrine(
            &cfg,
            cli.max_mu,
            cli.profile,
            if cli.profile { Some(cli.tail) } else { None },
        ),
        "peregrine-fndsa" => bench_peregrine_fndsa(&cfg, cli.max_mu, cli.profile, None),
        "peregrine-fndsa-alg-rss" => {
            let corpus = generate_honest_fndsa512_corpus(32768, 0xA3E1_5120, FndsaSaltMode::Common);
            let alg = Peregrine::setup_128bit_pq(&[0x42u8; 32], 32768, cli.tail);
            let (bytes, p) = alg
                .prove_fndsa_alg_bytes(
                    &corpus.pks,
                    &corpus.messages,
                    &corpus.sigs,
                    FndsaSaltMode::Common,
                    &cfg,
                )
                .expect("peregrine-alg rss prove failed");
            let v = alg
                .verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg)
                .expect("peregrine-alg rss verify failed");
            println!(
                "RSS-Alg N=32768 | proof={:.2} KiB | prove={:.1}ms | ver={:.2}ms",
                (bytes.len() as f64) / 1024.0,
                p.total_ms,
                v.total_ms
            );
        }
        "peregrine-fndsa-full-rss" => {
            let corpus = generate_honest_fndsa512_corpus(32768, 0xA3E1_5120, FndsaSaltMode::Common);
            let full = PeregrineFndsa::setup_128bit_pq(&[0x42u8; 32], 32768, cli.tail);
            let (bytes, p) = full
                .prove_bytes(
                    &corpus.pks,
                    &corpus.messages,
                    &corpus.sigs,
                    FndsaSaltMode::Common,
                    &cfg,
                )
                .expect("peregrine-fndsa rss prove failed");
            let v = full
                .verify_bytes(&corpus.pks, &corpus.messages, &bytes, &cfg)
                .expect("peregrine-fndsa rss verify failed");
            println!(
                "RSS-Full N=32768 | proof={:.2} KiB | prove={:.1}ms | ver={:.2}ms",
                (bytes.len() as f64) / 1024.0,
                p.total_ms,
                v.total_ms
            );
        }
        "all" => {
            bench_pcs(&cfg, cli.max_mu);
            bench_bin_v2(&cfg, cli.max_mu, cli.packed, cli.profile, cli.tail);
            bench_bin_r1(&cfg, cli.max_mu, cli.packed, cli.profile, cli.tail);
            bench_peregrine(&cfg, cli.max_mu, cli.profile, Some(cli.tail));
            bench_peregrine_fndsa(&cfg, cli.max_mu, cli.profile, Some(cli.tail));
        }
        other => {
            eprintln!(
                "Unknown --suite '{other}' (expected pcs|pcs-ab|rokoko|bin|bin-r1|peregrine|peregrine-fndsa|all)"
            );
            std::process::exit(2);
        }
    }
}
