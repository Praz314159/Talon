//! CSV benchmark for `Kestrel-Bin` (`csv-kestrel-bin`, multi-billion-bit binary-field PCS).

use std::time::Instant;

use kestrel_bin::{
    BinaryWitness, KestrelBinParams, KestrelBinProof, commit_with_profile, open_with_profile,
    verify,
};
use kestrel_pcs::KestrelProfile;
use rayon::prelude::*;
use talon_math::field::f2_162::{F2_162, build_eq_table_f2_162_lsb};
use talon_math::ring::s648::{S648_N81, pack_4_f2_162_to_s648_bytes};
use talon_math::transcript::FastPrng;

use super::common::{
    CliArgs, active_prover_config, bench_seed, median, parse_tails, peak_rss_mb, run_strict_1t,
    warn_if_multi_scale_rss,
};

/// Directly synthesize `n_elems / 4` packed `S_{648}` witness blocks (zero `Vec<F2_162>` allocation).
fn gen_packed_s648_witness(n_elems: usize, seed: &[u8; 32]) -> Vec<[u8; S648_N81]> {
    assert_eq!(
        n_elems % 4,
        0,
        "Kestrel-Bin requires n_elems divisible by 4"
    );
    let mut out = vec![[0u8; S648_N81]; n_elems / 4];
    out.par_chunks_mut(16_384)
        .enumerate()
        .for_each(|(ci, chunk)| {
            let mut prng = FastPrng::from_seed(seed, ci as u64);
            for blk in chunk.iter_mut() {
                let mut i = 0usize;
                while i + 8 <= S648_N81 {
                    blk[i..i + 8].copy_from_slice(&prng.next_u64().to_le_bytes());
                    i += 8;
                }
                if i < S648_N81 {
                    let tail = prng.next_u64().to_le_bytes();
                    blk[i..S648_N81].copy_from_slice(&tail[..(S648_N81 - i)]);
                }
            }
        });
    out
}

/// Streamingly synthesize packed `S_{648}` witness blocks AND compute exact MLE claim in L2 chunks
/// (zero full-size `Vec<F2_162>` allocation so peak RSS reflects only the packed witness).
fn gen_packed_s648_and_claim(
    mu: usize,
    seed: &[u8; 32],
) -> (Vec<[u8; S648_N81]>, Vec<F2_162>, F2_162) {
    let mut q_prng = FastPrng::from_seed(seed, 0xFFFF_0000 + mu as u64);
    let r_query: Vec<F2_162> = (0..mu)
        .map(|_| F2_162::from_limbs(q_prng.next_u64(), q_prng.next_u64(), q_prng.next_u64()))
        .collect();

    let n_elems = 1usize << mu;
    let lo_bits = mu.min(16);
    let chunk_blks = (1usize << lo_bits) / 4;
    let eq_lo = build_eq_table_f2_162_lsb(&r_query[..lo_bits]);
    let eq_hi = build_eq_table_f2_162_lsb(&r_query[lo_bits..]);

    let mut w_pk = vec![[0u8; S648_N81]; n_elems / 4];
    let claim = w_pk
        .par_chunks_mut(chunk_blks)
        .enumerate()
        .map(|(ci, dst_blks)| {
            let mut prng = FastPrng::from_seed(seed, ci as u64);
            let mut acc = F2_162::ZERO;
            for (b_idx, dst) in dst_blks.iter_mut().enumerate() {
                let quad = [
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()),
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()),
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()),
                    F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()),
                ];
                *dst = pack_4_f2_162_to_s648_bytes(&quad);
                let base = b_idx * 4;
                for lane in 0..4 {
                    acc = acc.add(quad[lane].mul(eq_lo[base + lane]));
                }
            }
            acc.mul(eq_hi[ci])
        })
        .reduce(|| F2_162::ZERO, F2_162::add);

    (w_pk, r_query, claim)
}

/// Commit, open (`+ to_bytes`), and verify (`1t` strictly isolated + `MT`) one `Kestrel-Bin` tail.
fn measure_kestrel_bin_tail(
    mu: usize,
    t_lbl: &str,
    tail: kestrel_pcs::TailMode,
    seed: &[u8; 32],
    w_pk: &[[u8; S648_N81]],
    r_query: &[F2_162],
    claim: F2_162,
    cfg: &talon_math::config::ProverConfig,
    reps: usize,
    ver_reps: usize,
    warmup: usize,
) {
    let params =
        KestrelBinParams::<2, 3>::setup_with_tail_mode(mu, KestrelProfile::Profile160, seed, tail);
    let (s1_pq, _) = params.stage1_core_svp_bits();
    let (s2_pq, _) = params.stage2.core_svp_bits();
    let min_pq = s1_pq.min(s2_pq);
    let total_bits = params.total_bits();
    let total_gb_bits = (total_bits as f64) / 1e9;
    let total_bytes = (total_bits as f64) / 8.0;

    for _ in 0..warmup {
        let _ = commit_with_profile(&params, BinaryWitness::PackedS648(w_pk), cfg);
    }
    let mut ct = Vec::with_capacity(reps);
    let mut last_st = None;
    for _ in 0..reps {
        let tc = Instant::now();
        let (st, _) = commit_with_profile(&params, BinaryWitness::PackedS648(w_pk), cfg);
        ct.push(tc.elapsed().as_secs_f64() * 1e3);
        last_st = Some(st);
    }
    let st = last_st.expect("reps >= 1");
    let cm_ms = median(&mut ct);
    let cm_gbs = total_bytes / (cm_ms * 1e6);
    let cm_rss = peak_rss_mb();

    for _ in 0..warmup {
        let (pf, _) = open_with_profile(
            &params,
            &st,
            BinaryWitness::PackedS648(w_pk),
            r_query,
            claim,
            cfg,
        );
        let _ = pf.to_bytes();
    }
    let mut ot = Vec::with_capacity(reps);
    let mut bytes = Vec::new();
    for _ in 0..reps {
        let to = Instant::now();
        let (pf, _) = open_with_profile(
            &params,
            &st,
            BinaryWitness::PackedS648(w_pk),
            r_query,
            claim,
            cfg,
        );
        let b = pf.to_bytes();
        ot.push(to.elapsed().as_secs_f64() * 1e3);
        bytes = b;
    }
    let op_ms = median(&mut ot);
    let pr_rss = peak_rss_mb();

    let ver_1t_ms = run_strict_1t(|cfg_1t| {
        let dec_w =
            KestrelBinProof::<2, 3>::from_bytes(&bytes, &params).expect("kestrel-bin decode (1t)");
        verify(&params, &st.commitment, r_query, claim, &dec_w, &cfg_1t)
            .expect("kestrel-bin 1t warmup");
        let mut v1 = Vec::with_capacity(ver_reps);
        for _ in 0..ver_reps {
            let t0 = Instant::now();
            let dec = KestrelBinProof::<2, 3>::from_bytes(&bytes, &params)
                .expect("kestrel-bin decode (1t)");
            verify(&params, &st.commitment, r_query, claim, &dec, &cfg_1t)
                .expect("kestrel-bin 1t verify");
            v1.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(&mut v1)
    });

    let dec_mw =
        KestrelBinProof::<2, 3>::from_bytes(&bytes, &params).expect("kestrel-bin decode (MT)");
    verify(&params, &st.commitment, r_query, claim, &dec_mw, cfg).expect("kestrel-bin MT warmup");
    let mut vm = Vec::with_capacity(ver_reps);
    for _ in 0..ver_reps {
        let t0 = Instant::now();
        let dec =
            KestrelBinProof::<2, 3>::from_bytes(&bytes, &params).expect("kestrel-bin decode (MT)");
        verify(&params, &st.commitment, r_query, claim, &dec, cfg).expect("kestrel-bin MT verify");
        vm.push(t0.elapsed().as_secs_f64() * 1e3);
    }

    println!(
        "{mu},{total_gb_bits:.4},Kestrel-Bin({t_lbl}),{min_pq:.2},{cm_ms:.3},{cm_gbs:.4},{cm_rss:.1},{op_ms:.3},{pr_rss:.1},{:.3},{ver_1t_ms:.3},{},0",
        median(&mut vm),
        bytes.len(),
    );
}

/// Tier 4B parity (`csv-kestrel-bin`): `Kestrel-Bin^{(2,3)}` (`Profile160`, >= 128b PQ) sweep.
pub fn cmd_kestrel_bin(args: &CliArgs) {
    if !args.has_flag("no-header") {
        println!(
            "log_n,total_gb_bits,scheme,pq_bits,commit_ms,commit_gb_s,commit_rss_mb,open_ms,prove_rss_mb,ver_16t_ms,ver_1t_ms,proof_bytes,oom_flag"
        );
    }
    let mu_list = args.get_usize_list("mu-list", &[23, 24, 25, 26]);
    warn_if_multi_scale_rss("csv-kestrel-bin", mu_list.len());
    let reps = args.get_usize("reps", 3).max(1);
    let ver_reps = args.get_usize("ver-reps", 5).max(1);
    let warmup = args.get_usize("warmup", 1);
    let commit_only = args.has_flag("commit-only");
    let tails = parse_tails(args);
    let cfg = active_prover_config();

    for mu in mu_list {
        let seed = bench_seed((mu as u8).wrapping_add(0xD0));
        if commit_only {
            let (t_lbl, tail) = tails[0];
            let params = KestrelBinParams::<2, 3>::setup_with_tail_mode(
                mu,
                KestrelProfile::Profile160,
                &seed,
                tail,
            );
            let (s1_pq, _) = params.stage1_core_svp_bits();
            let (s2_pq, _) = params.stage2.core_svp_bits();
            let min_pq = s1_pq.min(s2_pq);
            let total_bits = params.total_bits();
            let total_gb_bits = (total_bits as f64) / 1e9;
            let total_bytes = (total_bits as f64) / 8.0;
            let w_pk = gen_packed_s648_witness(1usize << mu, &seed);

            for _ in 0..warmup {
                let _ = commit_with_profile(&params, BinaryWitness::PackedS648(&w_pk), &cfg);
            }
            let mut ct = Vec::with_capacity(reps);
            for _ in 0..reps {
                let tc = Instant::now();
                let _ = commit_with_profile(&params, BinaryWitness::PackedS648(&w_pk), &cfg);
                ct.push(tc.elapsed().as_secs_f64() * 1e3);
            }
            let cm_ms = median(&mut ct);
            let cm_gbs = total_bytes / (cm_ms * 1e6);
            let cm_rss = peak_rss_mb();
            println!(
                "{mu},{total_gb_bits:.4},Kestrel-Bin({t_lbl}),{min_pq:.2},{cm_ms:.3},{cm_gbs:.4},{cm_rss:.1},0.000,0.0,0.000,0.000,0,0"
            );
            continue;
        }

        let (w_pk, r_query, claim) = gen_packed_s648_and_claim(mu, &seed);
        for &(t_lbl, tail) in &tails {
            measure_kestrel_bin_tail(
                mu, t_lbl, tail, &seed, &w_pk, &r_query, claim, &cfg, reps, ver_reps, warmup,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::f2_162::eval_mle_f2_162_lsb;
    use talon_math::ring::s648::unpack_s648_bytes_to_4_f2_162;

    #[test]
    fn packed_s648_streaming_claim_matches_unpacked_mle() {
        let seed = bench_seed(0xDA);
        for mu in [10usize, 12] {
            let (w_pk, r_query, claim) = gen_packed_s648_and_claim(mu, &seed);
            let mut unpacked = Vec::with_capacity(1usize << mu);
            for blk in &w_pk {
                unpacked.extend_from_slice(&unpack_s648_bytes_to_4_f2_162(blk));
            }
            let expected = eval_mle_f2_162_lsb(&unpacked, &r_query);
            assert_eq!(claim, expected, "MLE claim mismatch at mu={mu}");
        }
    }
}
