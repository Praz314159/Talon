//! End-to-end Streaming, Epoch, canonical wire, and adversarial forgery tests for `peregrine`.

use kestrel_pcs::{KestrelProfile, TailMode};
use talon_math::config::ProverConfig;

use crate::{
    EpochProof, FALCON_BETA_SQ, FALCON_N, FALCON_Q, FalconRecord, FalconSignature,
    FalconSignatureI16, Peregrine, PrehashMode, StreamingProof, StreamingTargets,
    lagrange_four_squares,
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

#[test]
fn test_peregrine_compact_i16_blake3_and_partial_bitmask() {
    let cfg = ProverConfig::auto();
    let seed = [0x5Cu8; 32];
    let n_sigs = 256;
    let (pks, target, sigs) = make_valid_falcon_batch(n_sigs, 123);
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
    let sigs_i16: Vec<Option<FalconSignatureI16>> = sigs
        .iter()
        .map(|s| {
            s.as_ref().map(|sig| FalconSignatureI16 {
                s1: std::array::from_fn(|j| sig.s1[j] as i16),
                s2: std::array::from_fn(|j| sig.s2[j] as i16),
            })
        })
        .collect();

    // Partial bitmask (75% active) with None on inactive slots
    let bitmask: Vec<bool> = (0..n_sigs).map(|i| i % 4 != 3).collect();
    let mut partial_sigs_i16 = sigs_i16.clone();
    for i in 0..n_sigs {
        if !bitmask[i] {
            partial_sigs_i16[i] = None;
        }
    }

    let agg_shake = Peregrine::setup_128bit_pq(&seed, n_sigs, TailMode::Tucked);
    let agg_b3 = Peregrine::setup_128bit_pq(&seed, n_sigs, TailMode::Tucked)
        .with_prehash_mode(PrehashMode::Blake3);

    // 1. Compact i16 Streaming (Common & PerRecord) under BOTH Shake256 and Blake3
    let (p_shake, _) = agg_shake
        .aggregate_streaming_i16_compact(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &partial_sigs_i16,
            &cfg,
        )
        .expect("compact shake streaming failed");
    let b_shake = p_shake.to_bytes();
    let d_shake = StreamingProof::from_bytes(&b_shake, n_sigs, &agg_shake.pcs_streaming)
        .expect("compact shake decode failed");
    agg_shake
        .verify_streaming_i16(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &d_shake,
            &cfg,
        )
        .expect("compact shake verify failed");

    let tcs_i16 = vec![tc_i16; n_sigs];
    let (p_b3_c, _) = agg_b3
        .aggregate_streaming_i16_compact(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &partial_sigs_i16,
            &cfg,
        )
        .expect("compact blake3 common streaming failed");
    let b_b3_c = p_b3_c.to_bytes();
    let d_b3_c = StreamingProof::from_bytes(&b_b3_c, n_sigs, &agg_b3.pcs_streaming)
        .expect("compact blake3 common decode failed");
    agg_b3
        .verify_streaming_i16(
            &pks_i16,
            StreamingTargets::Common(&tc_i16),
            &bitmask,
            &d_b3_c,
            &cfg,
        )
        .expect("compact blake3 common verify failed");

    let (p_b3_p, _) = agg_b3
        .aggregate_streaming_i16_compact(
            &pks_i16,
            StreamingTargets::PerRecord(&tcs_i16),
            &bitmask,
            &partial_sigs_i16,
            &cfg,
        )
        .expect("compact blake3 per_record streaming failed");
    agg_b3
        .verify_streaming_i16(
            &pks_i16,
            StreamingTargets::PerRecord(&tcs_i16),
            &bitmask,
            &p_b3_p,
            &cfg,
        )
        .expect("compact blake3 per_record verify failed");

    // Cross-mode rejection: Blake3 proof MUST NOT verify under Shake256 and vice versa!
    assert!(
        agg_shake
            .verify_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &d_b3_c,
                &cfg
            )
            .is_err(),
        "Blake3 proof must fail Shake256 verifier"
    );
    assert!(
        agg_b3
            .verify_streaming_i16(
                &pks_i16,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &d_shake,
                &cfg
            )
            .is_err(),
        "Shake256 proof must fail Blake3 verifier"
    );

    // Tampered Blake3 input must fail
    let mut bad_pks = pks_i16.clone();
    bad_pks[0][0] = if bad_pks[0][0] == 6144 {
        -6144
    } else {
        bad_pks[0][0] + 1
    };
    assert!(
        agg_b3
            .verify_streaming_i16(
                &bad_pks,
                StreamingTargets::Common(&tc_i16),
                &bitmask,
                &d_b3_c,
                &cfg
            )
            .is_err(),
        "tampered pk must fail Blake3 verifier"
    );

    // 2. Compact i16 Epoch mode with partial bitmask + wire roundtrip + tamper
    let reg = agg_shake.build_epoch_registry_i16(&pks_i16, &cfg);
    let vk = Peregrine::epoch_verifier_key(&reg);
    let (p_ep, _) = agg_shake
        .aggregate_epoch_i16(&reg, &tc_i16, &bitmask, &partial_sigs_i16, &cfg)
        .expect("compact epoch aggregate failed");
    let b_ep = p_ep.to_bytes();
    let d_ep =
        EpochProof::from_bytes(&b_ep, n_sigs, &agg_shake.pcs_epoch).expect("epoch decode failed");
    agg_shake
        .verify_epoch_i16(&vk, &tc_i16, &bitmask, &d_ep, &cfg)
        .expect("compact epoch verify failed");

    let mut bad_bm = bitmask.clone();
    bad_bm[0] = !bad_bm[0];
    assert!(
        agg_shake
            .verify_epoch_i16(&vk, &tc_i16, &bad_bm, &d_ep, &cfg)
            .is_err(),
        "tampered bitmask must fail epoch verifier"
    );
}

#[test]
fn test_fndsa_codec_and_h2p_differential_against_fn_dsa_crate() {
    use crate::fndsa::{
        FNDSA_PK_BYTES, FNDSA_SIG_BYTES, FNDSA_UNARY_BUDGET, FndsaPublicKeyBytes, FndsaSaltFrame,
        FndsaSaltMode, FndsaSignatureBytes, absorb_fndsa_statement, decode_compressed_s2,
        decompose_s2_fndsa_digits, fast_streaming_fndsa_pk_dot_masked,
        generate_honest_fndsa512_corpus, hash_to_point_fndsa_batch, hash_verifying_keys_batch,
        recover_s1_and_quotient_i16_gl, recover_s1_and_quotient_i16_ifma,
        stream_fndsa_verifier_h2p_and_pk_dot, stream_hash_to_point_fndsa_dot,
    };
    use crate::ntt_ring::forward_i16_gl512_scaled;
    use fn_dsa::{DomainContext, HASH_ID_RAW, VerifyingKey, VerifyingKey512};
    use std::collections::HashSet;
    use talon_math::field::goldilocks::GlNttPlan;
    use talon_math::field::q64::{Q64_P, Q64Ext};
    use talon_math::ring::ifma_ntt512::IfmaNttPlan512;

    let ntt = GlNttPlan::new(FALCON_N);
    let ifma = IfmaNttPlan512::new();
    let mut prng = FastPrng::from_seed(&[0x7Eu8; 32], 99);
    for salt_mode in [FndsaSaltMode::Common, FndsaSaltMode::PerRecord] {
        let corpus = generate_honest_fndsa512_corpus(16, 0xA3E1_5120, salt_mode);
        let hpks = hash_verifying_keys_batch(&corpus.pks);
        let salts = match salt_mode {
            FndsaSaltMode::Common => FndsaSaltFrame::Common(*corpus.sigs[0].salt()),
            FndsaSaltMode::PerRecord => {
                FndsaSaltFrame::PerRecord(corpus.sigs.iter().map(|s| *s.salt()).collect())
            }
        };
        let targets = hash_to_point_fndsa_batch(&hpks, &salts, &corpus.messages);

        // Verify fused single-pass verifier `stream_fndsa_verifier_h2p_and_pk_dot` matches
        // separate `stream_hash_to_point_fndsa_dot` + `fast_streaming_fndsa_pk_dot_masked`!
        let eq_rcoef: [Q64Ext; FALCON_N] = std::array::from_fn(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        });
        let u_ring: [Q64Ext; FALCON_N] = std::array::from_fn(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        });
        let eq_c: Vec<Q64Ext> = (0..16)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq_pk: Vec<Q64Ext> = (0..16)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq_prod: Vec<Q64Ext> = eq_c
            .iter()
            .zip(eq_pk.iter())
            .map(|(a, b)| a.mul(*b))
            .collect();
        let ref_c =
            stream_hash_to_point_fndsa_dot(&hpks, &salts, &corpus.messages, &eq_rcoef, &eq_c);
        let ref_pk_plain =
            fast_streaming_fndsa_pk_dot_masked(&corpus.pks, &u_ring, &eq_pk, None).unwrap();
        let ref_pk_prod =
            fast_streaming_fndsa_pk_dot_masked(&corpus.pks, &u_ring, &eq_prod, None).unwrap();
        let (got_c0, got_pk0) = stream_fndsa_verifier_h2p_and_pk_dot(
            &corpus.pks,
            &hpks,
            &salts,
            &corpus.messages,
            &eq_rcoef,
            &eq_c,
            &u_ring,
            &eq_pk,
            false,
        )
        .unwrap();
        assert_eq!((got_c0, got_pk0), (ref_c, ref_pk_plain));
        let (got_c1, got_pk1) = stream_fndsa_verifier_h2p_and_pk_dot(
            &corpus.pks,
            &hpks,
            &salts,
            &corpus.messages,
            &eq_rcoef,
            &eq_c,
            &u_ring,
            &eq_pk,
            true,
        )
        .unwrap();
        assert_eq!((got_c1, got_pk1), (ref_c, ref_pk_prod));

        // Even under Common salt, FN-DSA v1.2 hashes PK into HashToPoint -> all targets distinct!
        let unique_targets: HashSet<[i16; FALCON_N]> = targets.iter().copied().collect();
        assert_eq!(
            unique_targets.len(),
            16,
            "FN-DSA HashToPoint targets must be distinct even in common-salt mode"
        );

        for i in 0..16 {
            let vk = VerifyingKey512::decode(corpus.pks[i].as_bytes())
                .expect("fn-dsa VerifyingKey512 decode failed");
            assert!(
                vk.verify(
                    corpus.sigs[i].as_bytes(),
                    &DomainContext(b""),
                    &HASH_ID_RAW,
                    &corpus.messages[i],
                ),
                "fn-dsa reference verify failed at {i}"
            );

            let h = corpus.pks[i].try_decode_centered().unwrap();
            let s2 = corpus.sigs[i].try_decode_s2().unwrap();
            let h_ntt = forward_i16_gl512_scaled(&ntt, &h);
            let mut s1 = [0i16; FALCON_N];
            let mut k = [0i16; FALCON_N];
            let rem_sq =
                recover_s1_and_quotient_i16_gl(&ntt, &h_ntt, &s2, &targets[i], &mut s1, &mut k)
                    .expect("fused native verify + quotient recovery failed on valid fn-dsa sig");
            assert!(rem_sq <= FALCON_BETA_SQ);

            // Differential bit-exactness check: IfmaNttPlan512 recovery vs Goldilocks recovery!
            let h_ifma = ifma.forward_i16_scaled(&h);
            let mut s1_ifma = [0i16; FALCON_N];
            let mut k_ifma = [0i16; FALCON_N];
            let rem_sq_ifma = recover_s1_and_quotient_i16_ifma(
                &ifma,
                &h_ifma,
                &s2,
                &targets[i],
                &mut s1_ifma,
                &mut k_ifma,
            )
            .expect("IFMA recovery failed on valid fn-dsa sig");
            assert_eq!(rem_sq_ifma, rem_sq);
            assert_eq!(s1_ifma, s1);
            assert_eq!(k_ifma, k);

            // Check exact encodability digit reconstruction
            let mut sg = [0i16; FALCON_N];
            let mut a0 = [0i16; FALCON_N];
            let mut a1 = [0i16; FALCON_N];
            let mut a2 = [0i16; FALCON_N];
            let mut bud_slack = [0i16; 4];
            assert!(decompose_s2_fndsa_digits(
                &s2,
                &mut sg,
                &mut a0,
                &mut a1,
                &mut a2,
                &mut bud_slack
            ));
            let mut unary_sum = 0i64;
            for j in 0..FALCON_N {
                assert!(sg[j] == -1 || sg[j] == 1);
                assert!((-4..=3).contains(&a0[j]));
                assert!((-8..=7).contains(&a1[j]));
                assert!((-8..=7).contains(&a2[j]));
                let m = (a0[j] as i64) + 8 * (a1[j] as i64) + 128 * (a2[j] as i64) + 1092;
                assert_eq!((sg[j] as i64) * m, s2[j] as i64);
                unary_sum += (a2[j] as i64) + 8;
            }
            let slack_sq: i64 = bud_slack.iter().map(|&x| (x as i64) * (x as i64)).sum();
            assert_eq!(unary_sum + slack_sq, FNDSA_UNARY_BUDGET as i64);
        }

        // Strict codec rejections
        let mut bad_pk = *corpus.pks[0].as_bytes();
        bad_pk[0] = 0x0A;
        assert!(FndsaPublicKeyBytes::parse(&bad_pk).is_err());
        let mut bad_pk2 = [0u8; FNDSA_PK_BYTES];
        bad_pk2[0] = 0x09;
        bad_pk2[1] = 0xFF;
        bad_pk2[2] = 0xFF; // 14-bit residue 0x3FFF = 16383 >= 12289
        assert!(FndsaPublicKeyBytes::parse(&bad_pk2).is_err());

        let mut bad_sig = *corpus.sigs[0].as_bytes();
        bad_sig[0] = 0x3A;
        assert!(FndsaSignatureBytes::parse(&bad_sig).is_err());
        let mut bad_sig_pad = *corpus.sigs[0].as_bytes();
        bad_sig_pad[FNDSA_SIG_BYTES - 1] ^= 0x01; // nonzero trailing padding
        assert!(FndsaSignatureBytes::parse(&bad_sig_pad).is_err());

        // Strict compressed-body length & salt-frame bounds (zero panics on malformed inputs)
        let mut s2_scratch = [0i16; FALCON_N];
        assert!(decode_compressed_s2(&[0u8; 624], &mut s2_scratch).is_err());
        assert!(decode_compressed_s2(&[0u8; 626], &mut s2_scratch).is_err());
        let mut tr = talon_math::transcript::Transcript::new(b"test_bad_salt_len");
        let short_salts = FndsaSaltFrame::PerRecord(vec![[0u8; 40]; 15]);
        let bm = vec![true; 16];
        assert!(
            absorb_fndsa_statement(
                &mut tr,
                &hpks,
                &short_salts,
                &corpus.messages,
                &bm,
                PrehashMode::Shake256
            )
            .is_err(),
            "absorb_fndsa_statement must reject mismatched PerRecord salt len"
        );
        let trunc_bytes = [1u8, 0u8, 0u8]; // PerRecord tag + 2 bytes, far short of 16*40
        let mut br = talon_math::wire::ByteReader::new(&trunc_bytes);
        assert!(FndsaSaltFrame::read_from(&mut br, 16).is_err());

        // Encodability rejection on >2047 or >392 unary budget
        let mut over_mag = [0i16; FALCON_N];
        over_mag[0] = 2048;
        let mut sg = [0i16; FALCON_N];
        let mut a0 = [0i16; FALCON_N];
        let mut a1 = [0i16; FALCON_N];
        let mut a2 = [0i16; FALCON_N];
        let mut bud_slack = [0i16; 4];
        assert!(!decompose_s2_fndsa_digits(
            &over_mag,
            &mut sg,
            &mut a0,
            &mut a1,
            &mut a2,
            &mut bud_slack
        ));
        let over_bud = [128i16; FALCON_N]; // unary sum = 512 > 392, even though ||s2||^2 = 8.4M << beta_F^2!
        assert!(!decompose_s2_fndsa_digits(
            &over_bud,
            &mut sg,
            &mut a0,
            &mut a1,
            &mut a2,
            &mut bud_slack
        ));
    }
}

#[test]
fn test_eval_deg5_lagrange_exact() {
    use crate::piop::eval_deg5_from_012345;
    use talon_math::field::q64::Q64Ext;

    // Random degree-5 polynomial: c0 + c1*x + ... + c5*x^5
    let coeffs = [
        Q64Ext {
            c0: 123456789,
            c1: 987654321,
        },
        Q64Ext {
            c0: 42,
            c1: 77777777,
        },
        Q64Ext {
            c0: 1_000_000_007,
            c1: 55555,
        },
        Q64Ext {
            c0: 999_999_937,
            c1: 111111,
        },
        Q64Ext {
            c0: 314159265,
            c1: 271828182,
        },
        Q64Ext {
            c0: 88888888,
            c1: 12121212,
        },
    ];
    let eval_direct = |x: Q64Ext| -> Q64Ext {
        let mut acc = Q64Ext::ZERO;
        for &c in coeffs.iter().rev() {
            acc = acc.mul(x).add(c);
        }
        acc
    };
    let g: [Q64Ext; 6] = std::array::from_fn(|k| eval_direct(Q64Ext::from_base(k as u64)));
    for &pt in &[
        Q64Ext { c0: 0, c1: 0 },
        Q64Ext { c0: 5, c1: 0 },
        Q64Ext { c0: 7, c1: 13 },
        Q64Ext {
            c0: 0xDEAD_BEEF_CAFE_0001,
            c1: 0x1234_5678_9ABC_DEF0,
        },
    ] {
        let interp = eval_deg5_from_012345(g[0], g[1], g[2], g[3], g[4], g[5], pt);
        assert_eq!(interp, eval_direct(pt), "deg-5 Lagrange mismatch");
    }
}

#[test]
fn test_peregrine_fndsa_alg_and_full_end_to_end_and_tamper() {
    use crate::fndsa::{
        FndsaFullProof, FndsaSaltMode, PeregrineFndsa, generate_honest_fndsa512_corpus,
    };

    let cfg = ProverConfig::auto();
    let seed = [0xA5u8; 32];

    // Test minimum N=8 (log_n=3 boundary), N=16 (dense Bin1), and N=256 (deferred Bin1^(2) fast path!)
    for &(n_sigs, salt_mode) in &[
        (8usize, FndsaSaltMode::Common),
        (16usize, FndsaSaltMode::Common),
        (16usize, FndsaSaltMode::PerRecord),
        (256usize, FndsaSaltMode::Common),
    ] {
        let corpus = generate_honest_fndsa512_corpus(n_sigs, 0xA3E1_5120, salt_mode);

        for tail in [TailMode::Fanned, TailMode::Tucked] {
            // 1. Peregrine-Alg end-to-end on real fn-dsa bytes
            let alg = Peregrine::setup(&seed, n_sigs, KestrelProfile::Profile160, tail);
            let (alg_bytes, alg_p) = alg
                .prove_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &corpus.sigs, salt_mode, &cfg)
                .expect("peregrine-alg prove failed");
            let alg_v = alg
                .verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &alg_bytes, &cfg)
                .expect("peregrine-alg verify failed");
            assert!(alg_p.total_ms > 0.0 && alg_v.total_ms > 0.0);

            // Tamper message -> must fail
            let mut bad_msgs = corpus.messages.clone();
            bad_msgs[0][0] ^= 0x01;
            assert!(
                alg.verify_fndsa_alg_bytes(&corpus.pks, &bad_msgs, &alg_bytes, &cfg)
                    .is_err(),
                "tampered message must fail peregrine-alg"
            );

            // Tamper proof salt -> must fail
            let mut bad_alg_bytes = alg_bytes.clone();
            bad_alg_bytes[6] ^= 0x01;
            assert!(
                alg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &bad_alg_bytes, &cfg)
                    .is_err(),
                "tampered salt must fail peregrine-alg"
            );

            // Trailing byte -> must fail
            let mut trailing = alg_bytes.clone();
            trailing.push(0);
            assert!(
                alg.verify_fndsa_alg_bytes(&corpus.pks, &corpus.messages, &trailing, &cfg)
                    .is_err(),
                "trailing byte must fail peregrine-alg"
            );

            // 2. Peregrine-FNDSA full exact compressed-encoding end-to-end on real fn-dsa bytes
            let full = PeregrineFndsa::setup(&seed, n_sigs, KestrelProfile::Profile160, tail);
            let (full_bytes, full_p) = full
                .prove_bytes(&corpus.pks, &corpus.messages, &corpus.sigs, salt_mode, &cfg)
                .expect("peregrine-fndsa prove failed");
            let full_v = full
                .verify_bytes(&corpus.pks, &corpus.messages, &full_bytes, &cfg)
                .expect("peregrine-fndsa verify failed");
            assert!(full_p.total_ms > 0.0 && full_v.total_ms > 0.0);

            // Tamper message -> must fail
            assert!(
                full.verify_bytes(&corpus.pks, &bad_msgs, &full_bytes, &cfg)
                    .is_err(),
                "tampered message must fail peregrine-fndsa"
            );

            // Tamper digit-split, quartic-range, and unified-relation proof claims -> all must fail!
            let decoded = FndsaFullProof::from_bytes(&full_bytes, n_sigs, &full.pcs)
                .expect("FndsaFullProof decode failed");
            let mut t1 = decoded.clone();
            t1.digit_split.v_a1_lo.c0 ^= 1;
            assert!(
                full.verify_bytes(&corpus.pks, &corpus.messages, &t1.to_bytes(), &cfg)
                    .is_err(),
                "tampered digit-split claim must fail"
            );
            let mut t2 = decoded.clone();
            t2.quartic_range.v_p0.c0 ^= 1;
            assert!(
                full.verify_bytes(&corpus.pks, &corpus.messages, &t2.to_bytes(), &cfg)
                    .is_err(),
                "tampered quartic-range claim must fail"
            );
            let mut t3 = decoded.clone();
            t3.unified_relation.finals[6].c0 ^= 1; // a2 final claim
            assert!(
                full.verify_bytes(&corpus.pks, &corpus.messages, &t3.to_bytes(), &cfg)
                    .is_err(),
                "tampered unified-relation claim must fail"
            );

            // Tamper public key byte -> must fail
            let mut bad_pks = corpus.pks.clone();
            bad_pks[0].0[10] ^= 0x01;
            assert!(
                full.verify_bytes(&bad_pks, &corpus.messages, &full_bytes, &cfg)
                    .is_err(),
                "tampered PK must fail peregrine-fndsa"
            );
        }
    }
}

#[test]
fn test_stream_hash_to_point_fndsa_dot_exact() {
    use crate::fndsa::{
        FndsaSaltFrame, FndsaSaltMode, generate_honest_fndsa512_corpus, hash_to_point_fndsa_batch,
        hash_verifying_keys_batch, stream_hash_to_point_fndsa_dot,
    };
    use crate::statement::fast_streaming_i16_dot_masked;
    use talon_math::field::q64::{Q64Ext, build_eq_table_q64_lsb};

    // Exercise uniform-length x8 groups, mixed-length messages, and long (>150 B) heap fallback.
    for salt_mode in [FndsaSaltMode::Common, FndsaSaltMode::PerRecord] {
        let mut corpus = generate_honest_fndsa512_corpus(32, 0xA3E1_5120, salt_mode);
        corpus.messages[11].extend_from_slice(&[0x42u8; 200]); // > STACK_IN_CAP fallback
        corpus.messages[19].push(0x99); // non-uniform length inside an 8-lane group

        let hpks = hash_verifying_keys_batch(&corpus.pks);
        let salts = match salt_mode {
            FndsaSaltMode::Common => FndsaSaltFrame::Common(*corpus.sigs[0].salt()),
            FndsaSaltMode::PerRecord => {
                FndsaSaltFrame::PerRecord(corpus.sigs.iter().map(|s| *s.salt()).collect())
            }
        };
        let r_sig: Vec<Q64Ext> = (0..5)
            .map(|i| Q64Ext {
                c0: 0x1000_0001 + i * 7919,
                c1: 0x2000_0003 + i * 104729,
            })
            .collect();
        let r_coef: Vec<Q64Ext> = (0..9)
            .map(|i| Q64Ext {
                c0: 0x3000_0007 + i * 4999,
                c1: 0x4000_0009 + i * 65537,
            })
            .collect();
        let eq_rsig = build_eq_table_q64_lsb(&r_sig);
        let eq_rcoef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(&r_coef).try_into().unwrap();

        let targets = hash_to_point_fndsa_batch(&hpks, &salts, &corpus.messages);
        let expected = fast_streaming_i16_dot_masked(&targets, &eq_rcoef, &eq_rsig, None);
        let streamed =
            stream_hash_to_point_fndsa_dot(&hpks, &salts, &corpus.messages, &eq_rcoef, &eq_rsig);
        assert_eq!(
            streamed, expected,
            "stream_hash_to_point_fndsa_dot mismatch for {salt_mode:?}"
        );
    }
}
