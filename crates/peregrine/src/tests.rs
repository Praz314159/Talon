//! End-to-end Streaming, Epoch, canonical wire, and adversarial forgery tests for `peregrine`.

use kestrel_pcs::{KestrelProfile, TailMode};
use talon_math::config::ProverConfig;

use crate::{
    EpochProof, FALCON_BETA_SQ, FALCON_N, FALCON_Q, FalconRecord, FalconSignature, Peregrine,
    StreamingProof, StreamingTargets, lagrange_four_squares,
};

#[test]
fn test_lagrange_four_squares() {
    for &n in &[0u64, 1, 7, 15, 1024, 123_456, 7_654_321, FALCON_BETA_SQ] {
        let [a, b, c, d] = lagrange_four_squares(n);
        assert_eq!((a * a + b * b + c * c + d * d) as u64, n);
    }
}

use talon_math::field::ext_field::mod_inv_const;
use talon_math::ring::ntt::NttPlan;
use talon_math::transcript::FastPrng;

fn make_valid_falcon_batch(
    n_sigs: usize,
    seed_idx: u64,
) -> (
    Vec<[i64; FALCON_N]>,
    [i64; FALCON_N],
    Vec<Option<FalconSignature>>,
) {
    let ntt12289 = NttPlan::new(FALCON_Q as u32, FALCON_N);
    let mut prng = FastPrng::from_seed(&[0x33u8; 32], seed_idx);
    let mut target = [0i64; FALCON_N];
    for c in &mut target {
        *c = (prng.next_u64() % (FALCON_Q as u64)) as i64;
    }
    let mut target_ntt = [0i32; FALCON_N];
    for j in 0..FALCON_N {
        target_ntt[j] = target[j] as i32;
    }
    ntt12289.forward(&mut target_ntt);

    let mut pks = vec![[0i64; FALCON_N]; n_sigs];
    let mut sigs = Vec::with_capacity(n_sigs);
    for i in 0..n_sigs {
        let mut s1 = [0i64; FALCON_N];
        let mut s2 = [0i64; FALCON_N];
        for j in 0..FALCON_N {
            s1[j] = ((prng.next_u64() % 201) as i64) - 100;
            s2[j] = ((prng.next_u64() % 201) as i64) - 100;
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
            pks[i][j] = (h_ntt[j] as i64).rem_euclid(FALCON_Q);
        }
        let sig = FalconSignature { s1, s2 };
        assert!(sig.verify_native(
            &FalconRecord {
                pk_h: pks[i],
                target_c: target,
            },
            &ntt12289
        ));
        sigs.push(Some(sig));
    }
    (pks, target, sigs)
}

#[test]
fn test_peregrine_streaming_and_epoch_both_modes_and_tamper() {
    let cfg = ProverConfig::auto();
    let seed = [0x99u8; 32];
    let n_sigs = 256;
    let (pks, target, sigs) = make_valid_falcon_batch(n_sigs, 42);
    let bitmask = vec![true; n_sigs];
    let targets = vec![target; n_sigs];

    for tail in [TailMode::Fanned, TailMode::Tucked] {
        let agg = Peregrine::setup(&seed, n_sigs, KestrelProfile::Profile160, tail);

        // 1. Streaming-PK mode (Aerie verifier model) + canonical wire roundtrip + tamper
        let proof_s = agg
            .aggregate_streaming(&pks, &targets, &bitmask, &sigs, &cfg)
            .expect("streaming aggregate failed");
        let bytes_s = proof_s.to_bytes();
        let dec_s = StreamingProof::from_bytes(&bytes_s, n_sigs, &agg.pcs_streaming)
            .expect("streaming decode failed");
        agg.verify_streaming(&pks, &targets, &bitmask, &dec_s, &cfg)
            .expect("streaming verify failed");

        // Tamper target
        let mut bad_targets = targets.clone();
        bad_targets[0][0] = (bad_targets[0][0] + 1) % FALCON_Q;
        assert!(
            agg.verify_streaming(&pks, &bad_targets, &bitmask, &dec_s, &cfg)
                .is_err(),
            "tampered target must fail"
        );

        // 2. Epoch-registry mode (0 raw PKs on verifier) + canonical wire roundtrip + tamper
        let reg = agg.build_epoch_registry(&pks, &cfg);
        let vk = Peregrine::epoch_verifier_key(&reg);
        let proof_e = agg
            .aggregate_epoch(&reg, &target, &bitmask, &sigs, &cfg)
            .expect("epoch aggregate failed");
        let bytes_e = proof_e.to_bytes();
        let dec_e =
            EpochProof::from_bytes(&bytes_e, n_sigs, &agg.pcs_epoch).expect("epoch decode failed");
        agg.verify_epoch(&vk, &target, &bitmask, &dec_e, &cfg)
            .expect("epoch verify failed");

        let mut bad_target = target;
        bad_target[7] = (bad_target[7] + 1) % FALCON_Q;
        assert!(
            agg.verify_epoch(&vk, &bad_target, &bitmask, &dec_e, &cfg)
                .is_err(),
            "tampered epoch target must fail"
        );

        // 3. Compact i16 Streaming mode (Common + PerRecord) + tamper
        let pks_i16: Vec<[i16; FALCON_N]> = pks
            .iter()
            .map(|pk| {
                std::array::from_fn(|j| {
                    let m = pk[j].rem_euclid(FALCON_Q);
                    (if m > 6144 { m - FALCON_Q } else { m }) as i16
                })
            })
            .collect();
        let tc_i16: [i16; FALCON_N] = std::array::from_fn(|j| {
            let m = target[j].rem_euclid(FALCON_Q);
            (if m > 6144 { m - FALCON_Q } else { m }) as i16
        });
        let (p_i16_c, _) = agg
            .aggregate_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &sigs,
                &cfg,
            )
            .expect("streaming_i16 common failed");
        agg.verify_streaming_i16(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &p_i16_c,
            &cfg,
        )
        .expect("verify_streaming_i16 common failed");
        let tcs_i16 = vec![tc_i16; n_sigs];
        let (p_i16_p, _) = agg
            .aggregate_streaming_i16(
                &pks_i16,
                StreamingTargets::PerRecord(&tcs_i16),
                &bitmask,
                &sigs,
                &cfg,
            )
            .expect("streaming_i16 per_record failed");
        agg.verify_streaming_i16(
            &pks_i16,
            StreamingTargets::PerRecord(&tcs_i16),
            &bitmask,
            &p_i16_p,
            &cfg,
        )
        .expect("verify_streaming_i16 per_record failed");
        let mut bad_tc_i16 = tc_i16;
        bad_tc_i16[0] = if bad_tc_i16[0] == 6144 {
            -6144
        } else {
            bad_tc_i16[0] + 1
        };
        assert!(
            agg.verify_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&bad_tc_i16),
                &bitmask,
                &p_i16_c,
                &cfg
            )
            .is_err(),
            "tampered i16 target must fail"
        );
    }
}

#[test]
fn test_peregrine_security_audit_regressions() {
    use talon_math::field::q64::Q64_P;
    use talon_math::projections::bin1::BIN1_MAX_NONCE;

    let cfg = ProverConfig::auto();
    let seed = [0xABu8; 32];

    // CRIT-5: setup_128bit_pq must achieve >= 128b PQ Core-SVP for both Streaming and Epoch
    for &n_check in &[256usize, 4096usize, 32_768usize] {
        for tail in [TailMode::Fanned, TailMode::Tucked] {
            let agg_pq = Peregrine::setup_128bit_pq(&seed, n_check, tail);
            let (pq_s, _) = agg_pq.pcs_streaming.core_svp_bits();
            let (pq_e, _) = agg_pq.pcs_epoch.core_svp_bits();
            assert!(
                pq_s >= 128.0 && pq_e >= 128.0,
                "CRIT-5: N={n_check} tail={tail:?} must hit >=128b PQ (got streaming={pq_s:.1}, epoch={pq_e:.1})"
            );
        }
    }

    let n_sigs = 256;
    let (pks, target, sigs) = make_valid_falcon_batch(n_sigs, 77);
    let bitmask = vec![true; n_sigs];
    let targets = vec![target; n_sigs];
    let pks_i16: Vec<[i16; FALCON_N]> = pks
        .iter()
        .map(|pk| {
            std::array::from_fn(|j| {
                let m = pk[j].rem_euclid(FALCON_Q);
                (if m > 6144 { m - FALCON_Q } else { m }) as i16
            })
        })
        .collect();
    let tc_i16: [i16; FALCON_N] = std::array::from_fn(|j| {
        let m = target[j].rem_euclid(FALCON_Q);
        (if m > 6144 { m - FALCON_Q } else { m }) as i16
    });

    let agg = Peregrine::setup_128bit_pq(&seed, n_sigs, TailMode::Tucked);
    let proof_s = agg
        .aggregate_streaming(&pks, &targets, &bitmask, &sigs, &cfg)
        .expect("streaming aggregate");
    let (proof_i16, _) = agg
        .aggregate_streaming_i16(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &sigs,
            &cfg,
        )
        .expect("streaming_i16 aggregate");
    let reg = agg.build_epoch_registry(&pks, &cfg);
    let vk = Peregrine::epoch_verifier_key(&reg);
    let proof_e = agg
        .aggregate_epoch(&reg, &target, &bitmask, &sigs, &cfg)
        .expect("epoch aggregate");

    // CRIT-3: wrapping u128 sum-of-squares vectors in y0 rejected in all 3 verifiers
    let wrap_min: Vec<i64> = (0..proof_s.y0.len())
        .map(|i| if i < 4 { i64::MIN } else { 0 })
        .collect();
    let wrap_2p62: Vec<i64> = (0..proof_s.y0.len())
        .map(|i| if i < 16 { 1i64 << 62 } else { 0 })
        .collect();
    for bad_y in [&wrap_min, &wrap_2p62] {
        let mut ps = proof_s.clone();
        ps.y0 = bad_y.clone();
        assert!(
            agg.verify_streaming(&pks, &targets, &bitmask, &ps, &cfg)
                .is_err()
        );

        let mut pi = proof_i16.clone();
        pi.y0 = bad_y.clone();
        assert!(
            agg.verify_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &pi,
                &cfg
            )
            .is_err()
        );

        let mut pe = proof_e.clone();
        pe.y0 = bad_y.clone();
        assert!(agg.verify_epoch(&vk, &target, &bitmask, &pe, &cfg).is_err());
    }

    // HIGH-2: bin1_nonce = 128 rejected cleanly without panic across all 3 verifiers
    let mut ps_n = proof_s.clone();
    ps_n.bin1_nonce = BIN1_MAX_NONCE + 1;
    assert!(
        agg.verify_streaming(&pks, &targets, &bitmask, &ps_n, &cfg)
            .is_err()
    );

    let mut pi_n = proof_i16.clone();
    pi_n.bin1_nonce = BIN1_MAX_NONCE + 1;
    assert!(
        agg.verify_streaming_i16(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &pi_n,
            &cfg
        )
        .is_err()
    );

    let mut pe_n = proof_e.clone();
    pe_n.bin1_nonce = BIN1_MAX_NONCE + 1;
    assert!(
        agg.verify_epoch(&vk, &target, &bitmask, &pe_n, &cfg)
            .is_err()
    );

    // CRIT-1: tampered u_z in Stage 0 fails in both Streaming and Epoch modes
    let mut ps_uz = proof_s.clone();
    ps_uz.pcs_proof.stages[0].u_z.polys[0][0] =
        (ps_uz.pcs_proof.stages[0].u_z.polys[0][0] + 1) % Q64_P;
    assert!(
        agg.verify_streaming(&pks, &targets, &bitmask, &ps_uz, &cfg)
            .is_err()
    );

    let mut pe_uz = proof_e.clone();
    pe_uz.pcs_proof.stages[0].u_z.polys[0][0] =
        (pe_uz.pcs_proof.stages[0].u_z.polys[0][0] + 1) % Q64_P;
    assert!(
        agg.verify_epoch(&vk, &target, &bitmask, &pe_uz, &cfg)
            .is_err()
    );

    // HIGH-5: uncentered i16 public keys or targets outside [-6144, 6144] rejected at entry
    for &bad_val in &[6145i16, -6145i16, i16::MAX, i16::MIN] {
        let mut bad_pks = pks_i16.clone();
        bad_pks[0][0] = bad_val;
        assert!(
            agg.aggregate_streaming_i16(
                &bad_pks,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &sigs,
                &cfg
            )
            .is_err(),
            "HIGH-5: aggregate_streaming_i16 must reject uncentered pk={bad_val}"
        );
        assert!(
            agg.verify_streaming_i16(
                &bad_pks,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &proof_i16,
                &cfg
            )
            .is_err(),
            "HIGH-5: verify_streaming_i16 must reject uncentered pk={bad_val}"
        );

        let mut bad_tc = tc_i16;
        bad_tc[0] = bad_val;
        assert!(
            agg.aggregate_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&bad_tc),
                &bitmask,
                &sigs,
                &cfg
            )
            .is_err(),
            "HIGH-5: aggregate_streaming_i16 must reject uncentered common target={bad_val}"
        );
        assert!(
            agg.verify_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&bad_tc),
                &bitmask,
                &proof_i16,
                &cfg
            )
            .is_err(),
            "HIGH-5: verify_streaming_i16 must reject uncentered common target={bad_val}"
        );

        let mut bad_tcs = vec![tc_i16; n_sigs];
        bad_tcs[n_sigs - 1][FALCON_N - 1] = bad_val;
        assert!(
            agg.verify_streaming_i16(
                &pks_i16,
                StreamingTargets::PerRecord(&bad_tcs),
                &bitmask,
                &proof_i16,
                &cfg
            )
            .is_err(),
            "HIGH-5: verify_streaming_i16 must reject uncentered per-record target={bad_val}"
        );
    }
}
