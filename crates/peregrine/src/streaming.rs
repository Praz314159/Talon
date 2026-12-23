//! Streaming-PK aggregation and verification (`i64` and compact `i16` with `Common` / `PerRecord` targets).

use kestrel_pcs::{commit, open_with_seed, verify_with_seed};
use talon_math::config::{num_threads, par_map_range, par_scope, ProverConfig};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, eval_eq_q64_lsb, Q64Ext,
    Q64ExtAcc,
};
use talon_math::projections::bin1::{Bin1Proj2Level, BIN1_OUT};
use talon_math::projections::kane_nelson::absorb_kn_y;
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::ntt_ring::{compute_u_ring_q64, forward_i64_gl512};
use crate::piop::{eval_masked_eq_q64, prove_unified_piop_q64, verify_deg3_rounds_q64};
use crate::statement::{
    absorb_quad_finals, absorb_streaming_statement, absorb_streaming_statement_i16,
    compute_unified_final_rhs, fast_streaming_i16_dot_masked,
};
use crate::{
    check_bin1_2l_norm, check_unified_sc_canonical, FalconSignature, Peregrine, PeregrineProfile,
    StreamingProof, StreamingTargets, FALCON_BETA_SQ, FALCON_N, FALCON_Q,
};

fn validate_centered_i16_row(row: &[i16; FALCON_N]) -> Result<(), VerifyError> {
    for &v in row {
        if !(-6144..=6144).contains(&v) {
            return Err(VerifyError::VerificationFailed(
                "peregrine: i16 input out of centered [-6144, 6144] range",
            ));
        }
    }
    Ok(())
}

fn validate_centered_i16_rows(rows: &[[i16; FALCON_N]]) -> Result<(), VerifyError> {
    let n = rows.len();
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut bad = vec![false; nt];
    par_scope(|scope| {
        for (tid, slot) in bad.iter_mut().enumerate() {
            let start = tid * ch;
            let end = (start + ch).min(n);
            scope.spawn(move || {
                for row in &rows[start..end] {
                    for &v in row {
                        if !(-6144..=6144).contains(&v) {
                            *slot = true;
                            return;
                        }
                    }
                }
            });
        }
    });
    if bad.into_iter().any(|b| b) {
        return Err(VerifyError::VerificationFailed(
            "peregrine: i16 input out of centered [-6144, 6144] range",
        ));
    }
    Ok(())
}

impl Peregrine {
    // =========================================================================
    // A. Streaming-PK Mode (Aerie-parity verifier: distinct PKs & targets, 0 epoch registry)
    // =========================================================================

    /// Aggregate `n_sigs` Falcon-512 signatures with per-record distinct public keys and targets.
    pub fn aggregate_streaming(
        &self,
        pks: &[[i64; FALCON_N]],
        targets: &[[i64; FALCON_N]],
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
        cfg: &ProverConfig,
    ) -> Result<StreamingProof, VerifyError> {
        self.aggregate_streaming_profiled(pks, targets, bitmask, sigs, cfg)
            .map(|(p, _)| p)
    }

    /// Profiled variant of [`Self::aggregate_streaming`] returning per-phase wall-clock timings.
    pub fn aggregate_streaming_profiled(
        &self,
        pks: &[[i64; FALCON_N]],
        targets: &[[i64; FALCON_N]],
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
        cfg: &ProverConfig,
    ) -> Result<(StreamingProof, PeregrineProfile), VerifyError> {
        assert_eq!(pks.len(), self.n_sigs);
        assert_eq!(targets.len(), self.n_sigs);
        assert_eq!(bitmask.len(), self.n_sigs);
        assert_eq!(sigs.len(), self.n_sigs);

        talon_math::config::with_threads(cfg.threads, || {
            let mut prof = PeregrineProfile::default();
            let t0 = std::time::Instant::now();
            let h_ntt_gl: Vec<[u64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                let mut hc = [0i64; FALCON_N];
                for j in 0..FALCON_N {
                    let m = pks[i][j].rem_euclid(FALCON_Q);
                    hc[j] = if m > 6144 { m - FALCON_Q } else { m };
                }
                forward_i64_gl512(&self.ntt_gl512, &hc)
            });
            let targets_c: Vec<[i64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                let mut out = [0i64; FALCON_N];
                for j in 0..FALCON_N {
                    let m = targets[i][j].rem_euclid(FALCON_Q);
                    out[j] = if m > 6144 { m - FALCON_Q } else { m };
                }
                out
            });
            prof.h_ntt_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let w = self.build_witness_vec(&h_ntt_gl, &targets_c, bitmask, sigs)?;
            prof.witness_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let st_w = commit(&self.pcs_streaming, &w, cfg);
            prof.commit_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = std::time::Instant::now();
            let mut tr = Transcript::new(b"peregrine_v5_streaming");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_streaming_statement(&mut tr, pks, &targets_c, bitmask);
            st_w.commitment.root.absorb_into(b"comm_w", &mut tr);
            prof.stmt_hash_ms = t3.elapsed().as_secs_f64() * 1e3;

            let t4 = std::time::Instant::now();
            let m_w = w.len();
            let (proj, y0, z_blocks) = Bin1Proj2Level::sample_and_apply_resampled_with_z(
                &mut tr,
                b"p5_bin1",
                &w,
                m_w,
                m_w,
                self.beta_0,
            );
            tr.absorb_bytes(b"p5_b1_nonce", &proj.nonce.to_le_bytes());
            absorb_kn_y(b"p5_b1_y0", &y0, &mut tr);
            prof.bin1_ms = t4.elapsed().as_secs_f64() * 1e3;

            let alpha_norm = challenge_q64_ext_vec(&mut tr, b"p5_anorm", self.log_n);
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"p5_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"p5_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"p5_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let gamma_ring = challenge_q64_ext(&mut tr, b"p5_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"p5_gbin1");

            let t5 = std::time::Instant::now();
            let mut eq_norm = build_eq_table_q64_lsb(&alpha_norm);
            let mut eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            for i in 0..self.n_sigs {
                if !bitmask[i] {
                    eq_norm[i] = Q64Ext::ZERO;
                    eq_rsig[i] = Q64Ext::ZERO;
                }
            }
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            let h_tilde = self.build_h_tilde(&h_ntt_gl, &eq_rcoef);
            prof.h_tilde_ms = t5.elapsed().as_secs_f64() * 1e3;

            let t6 = std::time::Instant::now();
            let m_sig = self.n_sigs * FALCON_N;
            let piop = prove_unified_piop_q64(
                self.n_sigs,
                &w[0..m_sig],
                &w[m_sig..2 * m_sig],
                &w[2 * m_sig..3 * m_sig],
                &w[3 * m_sig..4 * m_sig],
                h_tilde,
                eq_norm,
                eq_rsig,
                &eq_rcoef,
                gamma_ring,
                &proj,
                &z_blocks,
                &eta_bin1,
                gamma_bin1,
                &mut tr,
                b"p5_sc",
            );
            prof.piop_sc_ms = t6.elapsed().as_secs_f64() * 1e3;

            let t7 = std::time::Instant::now();
            absorb_quad_finals(&mut tr, &piop.proof);
            let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
            let eq_q = build_eq_table_q64_lsb(&r_quad);
            let claim_w = eq_q[0]
                .mul(piop.proof.final_s1)
                .add(eq_q[1].mul(piop.proof.final_s2))
                .add(eq_q[2].mul(piop.proof.final_k))
                .add(eq_q[3].mul(piop.proof.final_e));
            let mut r_full = piop.r_lsb;
            r_full.extend_from_slice(&r_quad);
            let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");

            let pcs_proof = open_with_seed(
                &self.pcs_streaming,
                &st_w,
                &w,
                &r_full,
                claim_w,
                &bridge_seed,
                cfg,
            );
            prof.pcs_open_ms = t7.elapsed().as_secs_f64() * 1e3;

            Ok((
                StreamingProof {
                    comm_w: st_w.commitment,
                    bin1_nonce: proj.nonce,
                    y0,
                    sc_unified: piop.proof,
                    pcs_proof,
                },
                prof,
            ))
        })
    }

    /// Verify a Streaming-PK Peregrine v5 proof directly against raw public keys and targets.
    pub fn verify_streaming(
        &self,
        pks: &[[i64; FALCON_N]],
        targets: &[[i64; FALCON_N]],
        bitmask: &[bool],
        proof: &StreamingProof,
        cfg: &ProverConfig,
    ) -> Result<(), VerifyError> {
        if pks.len() != self.n_sigs || targets.len() != self.n_sigs || bitmask.len() != self.n_sigs
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming input length mismatch",
            ));
        }
        if proof.y0.len() != BIN1_OUT {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming y0 length mismatch",
            ));
        }
        if proof.sc_unified.rounds.len() != self.log_n + 9
            || !check_unified_sc_canonical(&proof.sc_unified)
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming sumcheck shape or canonicality mismatch",
            ));
        }
        if proof.comm_w.root.kappa() != self.pcs_streaming.profile.kappa()
            || !proof.comm_w.root.is_canonical()
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming commitment rank or canonicality mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            let targets_c: Vec<[i64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                let mut out = [0i64; FALCON_N];
                for j in 0..FALCON_N {
                    let m = targets[i][j].rem_euclid(FALCON_Q);
                    out[j] = if m > 6144 { m - FALCON_Q } else { m };
                }
                out
            });

            let mut tr = Transcript::new(b"peregrine_v5_streaming");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_streaming_statement(&mut tr, pks, &targets_c, bitmask);
            proof.comm_w.root.absorb_into(b"comm_w", &mut tr);

            let m_w = 4 * self.n_sigs * FALCON_N;
            let seed1 = tr.challenge_seed(b"p5_bin1");
            let seed2 = tr.challenge_seed(b"p5_bin1");
            let proj = Bin1Proj2Level::try_from_seed_and_nonce(
                seed1,
                seed2,
                proof.bin1_nonce,
                m_w,
                m_w,
            )
            .ok_or(VerifyError::VerificationFailed(
                "peregrine: Bin1^(2) nonce exceeds BIN1_MAX_NONCE",
            ))?;
            tr.absorb_bytes(b"p5_b1_nonce", &proof.bin1_nonce.to_le_bytes());
            absorb_kn_y(b"p5_b1_y0", &proof.y0, &mut tr);
            check_bin1_2l_norm(&proof.y0, self.beta_0)?;

            let alpha_norm = challenge_q64_ext_vec(&mut tr, b"p5_anorm", self.log_n);
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"p5_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"p5_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"p5_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let gamma_ring = challenge_q64_ext(&mut tr, b"p5_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"p5_gbin1");

            let eq_norm = build_eq_table_q64_lsb(&alpha_norm);
            let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();

            // Compute initial sumcheck target T in parallel (1 reduction per signature row!)
            let eq_rcoef_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|j| eq_rcoef[j].neg());
            let nt_t = num_threads().min(self.n_sigs).max(1);
            let ch_t = self.n_sigs.div_ceil(nt_t);
            let mut tgt_parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt_t];
            par_scope(|scope| {
                for (tid, slot) in tgt_parts.iter_mut().enumerate() {
                    let s_start = tid * ch_t;
                    let s_end = (s_start + ch_t).min(self.n_sigs);
                    let en_r = eq_norm.as_slice();
                    let es_r = eq_rsig.as_slice();
                    let ec_p = &eq_rcoef;
                    let ec_n = &eq_rcoef_neg;
                    let tc_r = targets_c.as_slice();
                    scope.spawn(move || {
                        let mut an = Q64ExtAcc::ZERO;
                        let mut rr = Q64ExtAcc::ZERO;
                        for i in s_start..s_end {
                            if !bitmask[i] {
                                continue;
                            }
                            an.add_assign(en_r[i]);
                            let mut c0: u128 = 0;
                            let mut c1: u128 = 0;
                            let row = &tc_r[i];
                            for j in 0..FALCON_N {
                                let v = row[j];
                                if v >= 0 {
                                    let w = v as u128;
                                    c0 += (ec_p[j].c0 as u128) * w;
                                    c1 += (ec_p[j].c1 as u128) * w;
                                } else {
                                    let w = (-v) as u128;
                                    c0 += (ec_n[j].c0 as u128) * w;
                                    c1 += (ec_n[j].c1 as u128) * w;
                                }
                            }
                            let c_val = Q64Ext {
                                c0: talon_math::field::q64::q_reduce128(c0),
                                c1: talon_math::field::q64::q_reduce128(c1),
                            };
                            rr.add_mul(es_r[i], c_val);
                        }
                        *slot = (an, rr);
                    });
                }
            });
            let mut active_norm_w = Q64ExtAcc::ZERO;
            let mut ring_rhs = Q64ExtAcc::ZERO;
            for (an, rr) in tgt_parts {
                active_norm_w.add_assign(an.finalize());
                ring_rhs.add_assign(rr.finalize());
            }
            let norm_rhs = active_norm_w.finalize().scale_base(FALCON_BETA_SQ);
            let mut bin1_rhs = Q64ExtAcc::ZERO;
            for k in 0..BIN1_OUT {
                bin1_rhs.add_scaled_i64(eta_bin1[k], proof.y0[k]);
            }
            let init_claim = norm_rhs
                .add(gamma_ring.mul(ring_rhs.finalize()))
                .add(gamma_bin1.mul(bin1_rhs.finalize()));

            let (ch_msb, final_claim) = verify_deg3_rounds_q64(
                &proof.sc_unified.rounds,
                init_claim,
                &mut tr,
                b"p5_sc",
            );
            let mut r_lsb = ch_msb;
            r_lsb.reverse();
            let r_coef = &r_lsb[..9];
            let r_sig = &r_lsb[9..];

            let eq_r_coef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(r_coef).try_into().unwrap();
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r_coef);
            let eq_r_sig = build_eq_table_q64_lsb(r_sig);

            // Streaming public-key evaluation `<eq(r_sig) ⊗ u_ring, H>` (parallel, division-free,
            // 1 modular reduction per 512-element row via u128 accumulation!).
            let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| u_ring[b].neg());
            let nt = num_threads().min(self.n_sigs).max(1);
            let ch = self.n_sigs.div_ceil(nt);
            let mut pk_parts = vec![Q64ExtAcc::ZERO; nt];
            par_scope(|scope| {
                for (tid, slot) in pk_parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(self.n_sigs);
                    let u_pos_ref = &u_ring;
                    let u_neg_ref = &u_neg;
                    let es_ref = &eq_r_sig;
                    scope.spawn(move || {
                        let mut acc = Q64ExtAcc::ZERO;
                        for i in s_start..s_end {
                            let mut c0: u128 = 0;
                            let mut c1: u128 = 0;
                            let pk = &pks[i];
                            for b in 0..FALCON_N {
                                let raw = pk[b];
                                let m = if (0..FALCON_Q).contains(&raw) {
                                    raw
                                } else {
                                    raw.rem_euclid(FALCON_Q)
                                };
                                if m <= 6144 {
                                    let w = m as u128;
                                    c0 += (u_pos_ref[b].c0 as u128) * w;
                                    c1 += (u_pos_ref[b].c1 as u128) * w;
                                } else {
                                    let w = (FALCON_Q - m) as u128;
                                    c0 += (u_neg_ref[b].c0 as u128) * w;
                                    c1 += (u_neg_ref[b].c1 as u128) * w;
                                }
                            }
                            let row_val = Q64Ext {
                                c0: talon_math::field::q64::q_reduce128(c0),
                                c1: talon_math::field::q64::q_reduce128(c1),
                            };
                            acc.add_mul(es_ref[i], row_val);
                        }
                        *slot = acc;
                    });
                }
            });
            let mut v_htilde_acc = Q64ExtAcc::ZERO;
            for p in pk_parts {
                v_htilde_acc.add_assign(p.finalize());
            }
            let v_htilde = v_htilde_acc.finalize();

            // Verify final unified sumcheck identity
            let sc = &proof.sc_unified;
            let en_at_r = eval_masked_eq_q64(&alpha_norm, bitmask, r_sig);
            let es_at_r = eval_masked_eq_q64(&alpha_rsig, bitmask, r_sig);
            let ec_at_r = eval_eq_q64_lsb(&alpha_rcoef, r_coef);
            let bin1_inner = proj.eval_transpose_weighted_4quads_q64(
                &eta_bin1,
                &r_lsb,
                &[sc.final_s1, sc.final_s2, sc.final_k, sc.final_e],
            );

            let expected_final = compute_unified_final_rhs(
                en_at_r,
                es_at_r,
                ec_at_r,
                v_htilde,
                gamma_ring,
                gamma_bin1,
                bin1_inner,
                sc,
            );
            if expected_final != final_claim {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: unified streaming sumcheck final mismatch",
                ));
            }

            absorb_quad_finals(&mut tr, sc);
            let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
            let eq_q = build_eq_table_q64_lsb(&r_quad);
            let claim_w = eq_q[0]
                .mul(sc.final_s1)
                .add(eq_q[1].mul(sc.final_s2))
                .add(eq_q[2].mul(sc.final_k))
                .add(eq_q[3].mul(sc.final_e));
            let mut r_full = r_lsb;
            r_full.extend_from_slice(&r_quad);
            let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");

            verify_with_seed(
                &self.pcs_streaming,
                &proof.comm_w,
                &r_full,
                claim_w,
                &proof.pcs_proof,
                &bridge_seed,
                cfg,
            )
            .map_err(|_| {
                VerifyError::VerificationFailed("peregrine: Kestrel PCS verify failed")
            })
        })
    }

    // =========================================================================
    // A2. Compact `i16` Streaming-PK Mode (4× smaller DRAM + AVX-512IFMA PK dot + 8-way SHAKE256)
    // =========================================================================

    /// Fast compact-`i16` Streaming-PK aggregation (centered `pks` in `[-6144, 6144]` and
    /// `Common` or `PerRecord` centered targets). Uses AVX-512 8-way SHAKE256 statement binding
    /// and AVX-512IFMA streaming PK/target contraction on x86_64 Zen 5!
    pub fn aggregate_streaming_i16(
        &self,
        pks: &[[i16; FALCON_N]],
        targets: StreamingTargets<'_>,
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
        cfg: &ProverConfig,
    ) -> Result<(StreamingProof, PeregrineProfile), VerifyError> {
        assert_eq!(pks.len(), self.n_sigs);
        assert_eq!(bitmask.len(), self.n_sigs);
        assert_eq!(sigs.len(), self.n_sigs);
        if let StreamingTargets::PerRecord(ts) = targets {
            assert_eq!(ts.len(), self.n_sigs);
        }

        talon_math::config::with_threads(cfg.threads, || {
            validate_centered_i16_rows(pks)?;
            match targets {
                StreamingTargets::Common(tc) => validate_centered_i16_row(tc)?,
                StreamingTargets::PerRecord(tcs) => validate_centered_i16_rows(tcs)?,
            }
            let mut prof = PeregrineProfile::default();
            let t0 = std::time::Instant::now();
            let h_ntt_gl: Vec<[u64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                let mut hc = [0i64; FALCON_N];
                for j in 0..FALCON_N {
                    hc[j] = pks[i][j] as i64;
                }
                forward_i64_gl512(&self.ntt_gl512, &hc)
            });
            let targets_c: Vec<[i64; FALCON_N]> = match targets {
                StreamingTargets::Common(tc) => {
                    let mut one = [0i64; FALCON_N];
                    for j in 0..FALCON_N {
                        one[j] = tc[j] as i64;
                    }
                    vec![one; self.n_sigs]
                }
                StreamingTargets::PerRecord(tcs) => par_map_range(self.n_sigs, |i| {
                    let mut out = [0i64; FALCON_N];
                    for j in 0..FALCON_N {
                        out[j] = tcs[i][j] as i64;
                    }
                    out
                }),
            };
            prof.h_ntt_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            let w = self.build_witness_vec(&h_ntt_gl, &targets_c, bitmask, sigs)?;
            prof.witness_ms = t1.elapsed().as_secs_f64() * 1e3;

            let t2 = std::time::Instant::now();
            let st_w = commit(&self.pcs_streaming, &w, cfg);
            prof.commit_ms = t2.elapsed().as_secs_f64() * 1e3;

            let t3 = std::time::Instant::now();
            let mut tr = Transcript::new(b"peregrine_v5_streaming_i16");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_streaming_statement_i16(&mut tr, pks, targets, bitmask);
            st_w.commitment.root.absorb_into(b"comm_w", &mut tr);
            prof.stmt_hash_ms = t3.elapsed().as_secs_f64() * 1e3;

            let t4 = std::time::Instant::now();
            let m_w = w.len();
            let (proj, y0, z_blocks) = Bin1Proj2Level::sample_and_apply_resampled_with_z(
                &mut tr,
                b"p5_bin1",
                &w,
                m_w,
                m_w,
                self.beta_0,
            );
            tr.absorb_bytes(b"p5_b1_nonce", &proj.nonce.to_le_bytes());
            absorb_kn_y(b"p5_b1_y0", &y0, &mut tr);
            prof.bin1_ms = t4.elapsed().as_secs_f64() * 1e3;

            let alpha_norm = challenge_q64_ext_vec(&mut tr, b"p5_anorm", self.log_n);
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"p5_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"p5_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"p5_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let gamma_ring = challenge_q64_ext(&mut tr, b"p5_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"p5_gbin1");

            let t5 = std::time::Instant::now();
            let mut eq_norm = build_eq_table_q64_lsb(&alpha_norm);
            let mut eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            for i in 0..self.n_sigs {
                if !bitmask[i] {
                    eq_norm[i] = Q64Ext::ZERO;
                    eq_rsig[i] = Q64Ext::ZERO;
                }
            }
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            let h_tilde = self.build_h_tilde(&h_ntt_gl, &eq_rcoef);
            prof.h_tilde_ms = t5.elapsed().as_secs_f64() * 1e3;

            let t6 = std::time::Instant::now();
            let m_sig = self.n_sigs * FALCON_N;
            let piop = prove_unified_piop_q64(
                self.n_sigs,
                &w[0..m_sig],
                &w[m_sig..2 * m_sig],
                &w[2 * m_sig..3 * m_sig],
                &w[3 * m_sig..4 * m_sig],
                h_tilde,
                eq_norm,
                eq_rsig,
                &eq_rcoef,
                gamma_ring,
                &proj,
                &z_blocks,
                &eta_bin1,
                gamma_bin1,
                &mut tr,
                b"p5_sc",
            );
            prof.piop_sc_ms = t6.elapsed().as_secs_f64() * 1e3;

            let t7 = std::time::Instant::now();
            absorb_quad_finals(&mut tr, &piop.proof);
            let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
            let eq_q = build_eq_table_q64_lsb(&r_quad);
            let claim_w = eq_q[0]
                .mul(piop.proof.final_s1)
                .add(eq_q[1].mul(piop.proof.final_s2))
                .add(eq_q[2].mul(piop.proof.final_k))
                .add(eq_q[3].mul(piop.proof.final_e));
            let mut r_full = piop.r_lsb;
            r_full.extend_from_slice(&r_quad);
            let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");

            let pcs_proof = open_with_seed(
                &self.pcs_streaming,
                &st_w,
                &w,
                &r_full,
                claim_w,
                &bridge_seed,
                cfg,
            );
            prof.pcs_open_ms = t7.elapsed().as_secs_f64() * 1e3;

            Ok((
                StreamingProof {
                    comm_w: st_w.commitment,
                    bin1_nonce: proj.nonce,
                    y0,
                    sc_unified: piop.proof,
                    pcs_proof,
                },
                prof,
            ))
        })
    }

    /// Fast compact-`i16` Streaming-PK verifier (AVX-512 8-way SHAKE256 + AVX-512IFMA PK/target dot!).
    pub fn verify_streaming_i16(
        &self,
        pks: &[[i16; FALCON_N]],
        targets: StreamingTargets<'_>,
        bitmask: &[bool],
        proof: &StreamingProof,
        cfg: &ProverConfig,
    ) -> Result<(), VerifyError> {
        if pks.len() != self.n_sigs || bitmask.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming_i16 input length mismatch",
            ));
        }
        if let StreamingTargets::PerRecord(ts) = targets
            && ts.len() != self.n_sigs
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming_i16 targets length mismatch",
            ));
        }
        if proof.y0.len() != BIN1_OUT
            || proof.sc_unified.rounds.len() != self.log_n + 9
            || !check_unified_sc_canonical(&proof.sc_unified)
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming_i16 proof shape or canonicality mismatch",
            ));
        }
        if proof.comm_w.root.kappa() != self.pcs_streaming.profile.kappa()
            || !proof.comm_w.root.is_canonical()
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: streaming_i16 commitment rank or canonicality mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            validate_centered_i16_rows(pks)?;
            match targets {
                StreamingTargets::Common(tc) => validate_centered_i16_row(tc)?,
                StreamingTargets::PerRecord(tcs) => validate_centered_i16_rows(tcs)?,
            }

            let mut tr = Transcript::new(b"peregrine_v5_streaming_i16");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_streaming_statement_i16(&mut tr, pks, targets, bitmask);
            proof.comm_w.root.absorb_into(b"comm_w", &mut tr);

            let m_w = 4 * self.n_sigs * FALCON_N;
            let seed1 = tr.challenge_seed(b"p5_bin1");
            let seed2 = tr.challenge_seed(b"p5_bin1");
            let proj = Bin1Proj2Level::try_from_seed_and_nonce(
                seed1,
                seed2,
                proof.bin1_nonce,
                m_w,
                m_w,
            )
            .ok_or(VerifyError::VerificationFailed(
                "peregrine: Bin1^(2) nonce exceeds BIN1_MAX_NONCE",
            ))?;
            tr.absorb_bytes(b"p5_b1_nonce", &proof.bin1_nonce.to_le_bytes());
            absorb_kn_y(b"p5_b1_y0", &proof.y0, &mut tr);
            check_bin1_2l_norm(&proof.y0, self.beta_0)?;

            let alpha_norm = challenge_q64_ext_vec(&mut tr, b"p5_anorm", self.log_n);
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"p5_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"p5_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"p5_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let gamma_ring = challenge_q64_ext(&mut tr, b"p5_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"p5_gbin1");

            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();

            let (active_norm_w, ring_rhs_val) = match targets {
                StreamingTargets::Common(tc) => {
                    let mut c_dot = Q64ExtAcc::ZERO;
                    for j in 0..FALCON_N {
                        c_dot.add_scaled_i64(eq_rcoef[j], tc[j] as i64);
                    }
                    let c_val = c_dot.finalize();
                    if bitmask.iter().all(|&b| b) {
                        (Q64Ext::ONE, c_val)
                    } else {
                        let eq_norm = build_eq_table_q64_lsb(&alpha_norm);
                        let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
                        let mut an = Q64ExtAcc::ZERO;
                        let mut ar = Q64ExtAcc::ZERO;
                        for i in 0..self.n_sigs {
                            if bitmask[i] {
                                an.add_assign(eq_norm[i]);
                                ar.add_assign(eq_rsig[i]);
                            }
                        }
                        (an.finalize(), ar.finalize().mul(c_val))
                    }
                }
                StreamingTargets::PerRecord(tcs) => {
                    let eq_norm = build_eq_table_q64_lsb(&alpha_norm);
                    let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
                    let an = if bitmask.iter().all(|&b| b) {
                        Q64Ext::ONE
                    } else {
                        let mut a = Q64ExtAcc::ZERO;
                        for i in 0..self.n_sigs {
                            if bitmask[i] {
                                a.add_assign(eq_norm[i]);
                            }
                        }
                        a.finalize()
                    };
                    let rr = fast_streaming_i16_dot_masked(tcs, &eq_rcoef, &eq_rsig, Some(bitmask));
                    (an, rr)
                }
            };

            let norm_rhs = active_norm_w.scale_base(FALCON_BETA_SQ);
            let mut bin1_rhs = Q64ExtAcc::ZERO;
            for k in 0..BIN1_OUT {
                bin1_rhs.add_scaled_i64(eta_bin1[k], proof.y0[k]);
            }
            let init_claim = norm_rhs
                .add(gamma_ring.mul(ring_rhs_val))
                .add(gamma_bin1.mul(bin1_rhs.finalize()));

            let (ch_msb, final_claim) = verify_deg3_rounds_q64(
                &proof.sc_unified.rounds,
                init_claim,
                &mut tr,
                b"p5_sc",
            );
            let mut r_lsb = ch_msb;
            r_lsb.reverse();
            let r_coef = &r_lsb[..9];
            let r_sig = &r_lsb[9..];

            let eq_r_coef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(r_coef).try_into().unwrap();
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r_coef);
            let eq_r_sig = build_eq_table_q64_lsb(r_sig);

            let v_htilde = fast_streaming_i16_dot_masked(pks, &u_ring, &eq_r_sig, None);

            let sc = &proof.sc_unified;
            let en_at_r = eval_masked_eq_q64(&alpha_norm, bitmask, r_sig);
            let es_at_r = eval_masked_eq_q64(&alpha_rsig, bitmask, r_sig);
            let ec_at_r = eval_eq_q64_lsb(&alpha_rcoef, r_coef);
            let bin1_inner = proj.eval_transpose_weighted_4quads_q64(
                &eta_bin1,
                &r_lsb,
                &[sc.final_s1, sc.final_s2, sc.final_k, sc.final_e],
            );

            let expected_final = compute_unified_final_rhs(
                en_at_r,
                es_at_r,
                ec_at_r,
                v_htilde,
                gamma_ring,
                gamma_bin1,
                bin1_inner,
                sc,
            );
            if expected_final != final_claim {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: unified streaming_i16 sumcheck final mismatch",
                ));
            }

            absorb_quad_finals(&mut tr, sc);
            let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
            let eq_q = build_eq_table_q64_lsb(&r_quad);
            let claim_w = eq_q[0]
                .mul(sc.final_s1)
                .add(eq_q[1].mul(sc.final_s2))
                .add(eq_q[2].mul(sc.final_k))
                .add(eq_q[3].mul(sc.final_e));
            let mut r_full = r_lsb;
            r_full.extend_from_slice(&r_quad);
            let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");

            verify_with_seed(
                &self.pcs_streaming,
                &proof.comm_w,
                &r_full,
                claim_w,
                &proof.pcs_proof,
                &bridge_seed,
                cfg,
            )
            .map_err(|_| {
                VerifyError::VerificationFailed("peregrine: Kestrel PCS verify failed")
            })
        })
    }

}
