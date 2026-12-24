//! Epoch-registry mode (zero raw public keys on verifier, zero-copy symmetric Split-Root
//! Kestrel PCS opening over `[S1 | S2 | K | E || H]` with 9-round offload).

use kestrel_pcs::{
    FlatWitness, commit_split_part, open_split_view_with_seed, verify_split_prefix_with_seed,
};
use talon_math::config::{ProverConfig, num_threads, par_map_range, par_scope};
use talon_math::field::q64::{
    Q64Ext, Q64ExtAcc, SumcheckRoundDeg2Q64, build_eq_table_q64_lsb, challenge_q64_ext,
    challenge_q64_ext_vec, eval_eq_q64_lsb, q_reduce128,
};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level};
use talon_math::projections::kane_nelson::absorb_kn_y;
use talon_math::transcript::{Shake256, Transcript};

use crate::error::VerifyError;
use crate::ntt_ring::{compute_u_ring_q64, forward_i16_gl512_scaled};
use crate::piop::{
    absorb_u64s, eval_masked_eq_q64, prove_unified_piop_q64_i16, verify_deg3_rounds_q64,
};
use crate::statement::{absorb_epoch_statement, absorb_quad_finals, compute_unified_final_rhs};
use crate::{
    EpochProof, EpochRegistry, EpochVerifierKey, FALCON_BETA_SQ, FALCON_N, FALCON_Q,
    FalconSignature, FalconSignatureI16, OffloadBatchProofQ64, Peregrine, PeregrineProfile,
    StreamingTargets, check_bin1_2l_norm, check_unified_sc_canonical, is_canon_q64_ext,
};

impl Peregrine {
    #[inline]
    fn epoch_split_cols(&self) -> (usize, usize) {
        let lay0 = &self
            .pcs_epoch
            .stages
            .first()
            .expect("peregrine epoch mode requires at least 1 outer Kestrel stage (n_sigs >= 64)")
            .layout;
        assert!(
            lay0.m_i >= 8 && lay0.m_i.is_multiple_of(8),
            "peregrine epoch mode requires Stage-0 m_i ({}) divisible by 8",
            lay0.m_i
        );
        let left_cols = lay0.m_i / 2;
        let right_cols = lay0.m_i / 8;
        debug_assert_eq!(left_cols + right_cols, lay0.active_m);
        (left_cols, right_cols)
    }

    /// Build a once-per-epoch validator public-key registry directly from compact centered `i16`
    /// public keys (`[-6144, 6144]`): stores centered `H` in `32 MiB` `Vec<i16>`, precommits
    /// zero-copy into the right `1/8` slice of `pcs_epoch`, and caches pre-scaled `GlNttPlan(512)`
    /// public-key NTTs.
    pub fn build_epoch_registry_i16(
        &self,
        pks: &[[i16; FALCON_N]],
        cfg: &ProverConfig,
    ) -> EpochRegistry {
        assert_eq!(pks.len(), self.n_sigs);
        let (_, right_cols) = self.epoch_split_cols();
        let m_sig = self.n_sigs * FALCON_N;

        talon_math::config::with_threads(cfg.threads, || {
            let mut h_centered_i16 = vec![0i16; m_sig];
            {
                let nt = num_threads().min(self.n_sigs).max(1);
                let ch = self.n_sigs.div_ceil(nt);
                par_scope(|scope| {
                    for (tid, dst_ch) in h_centered_i16.chunks_mut(ch * FALCON_N).enumerate() {
                        let start = tid * ch;
                        let cnt = dst_ch.len() / FALCON_N;
                        scope.spawn(move || {
                            for loc in 0..cnt {
                                let pk = &pks[start + loc];
                                assert!(
                                    pk.iter().all(|&v| (-6144..=6144).contains(&v)),
                                    "build_epoch_registry_i16: pk out of centered [-6144, 6144] range"
                                );
                                let off = loc * FALCON_N;
                                dst_ch[off..off + FALCON_N].copy_from_slice(pk);
                            }
                        });
                    }
                });
            }

            let h_ntt_gl: Vec<[u64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                forward_i16_gl512_scaled(&self.ntt_gl512, &pks[i])
            });

            let right_state = commit_split_part(
                &self.pcs_epoch,
                FlatWitness::I16(&h_centered_i16),
                right_cols,
                cfg,
            );

            // Parallel chunked FIPS-202 SHAKE256 digest over centered `H` + `u_h`.
            const CHUNK_I16S: usize = 32_768;
            let n_chunks = h_centered_i16.len().div_ceil(CHUNK_I16S);
            let leaf_digs: Vec<[u8; 32]> = par_map_range(n_chunks, |c| {
                let lo = c * CHUNK_I16S;
                let hi = (lo + CHUNK_I16S).min(h_centered_i16.len());
                let mut sh = Shake256::new();
                sh.absorb(b"PEREGRINE_V5_EPK_LEAF:");
                sh.absorb(&(c as u32).to_le_bytes());
                let mut bytes = vec![0u8; (hi - lo) * 2];
                for (k, &v) in h_centered_i16[lo..hi].iter().enumerate() {
                    let b = v.to_le_bytes();
                    bytes[2 * k] = b[0];
                    bytes[2 * k + 1] = b[1];
                }
                sh.absorb(&bytes);
                let mut out = [0u8; 32];
                sh.squeeze(&mut out);
                out
            });
            let mut flat = Vec::with_capacity(n_chunks * 32);
            for d in &leaf_digs {
                flat.extend_from_slice(d);
            }
            let mut tr = Transcript::new(b"peregrine_v5_epoch_registry_v2");
            right_state.root.absorb_into(b"u_h", &mut tr);
            tr.absorb_bytes(b"h_i16_leaves", &flat);
            let epoch_pk_digest = tr.challenge_seed(b"epoch_pk_digest");

            EpochRegistry {
                n_validators: self.n_sigs,
                epoch_pk_digest,
                right_state,
                h_centered_i16,
                h_ntt_gl,
            }
        })
    }

    /// Build a once-per-epoch validator public-key registry from legacy `i64` public keys.
    pub fn build_epoch_registry(
        &self,
        pks: &[[i64; FALCON_N]],
        cfg: &ProverConfig,
    ) -> EpochRegistry {
        assert_eq!(pks.len(), self.n_sigs);
        let pks_i16: Vec<[i16; FALCON_N]> = par_map_range(self.n_sigs, |i| {
            let mut row = [0i16; FALCON_N];
            for j in 0..FALCON_N {
                let m = pks[i][j].rem_euclid(FALCON_Q);
                row[j] = (if m > 6144 { m - FALCON_Q } else { m }) as i16;
            }
            row
        });
        self.build_epoch_registry_i16(&pks_i16, cfg)
    }

    /// Extract the compact verifier key from an [`EpochRegistry`].
    pub fn epoch_verifier_key(reg: &EpochRegistry) -> EpochVerifierKey {
        EpochVerifierKey {
            n_validators: reg.n_validators,
            epoch_pk_digest: reg.epoch_pk_digest,
            u_h: reg.right_state.root.clone(),
        }
    }

    // =========================================================================
    // B. Epoch-Registry Mode (0 raw public keys on verifier, Split-Root Kestrel PCS)
    // =========================================================================

    /// Zero-bloat compact `i16` Epoch aggregation against a precommitted [`EpochRegistry`]
    /// (centered `target_c` in `[-6144, 6144]`, verifier holds ONLY `EpochVerifierKey`).
    pub fn aggregate_epoch_i16(
        &self,
        reg: &EpochRegistry,
        target_c: &[i16; FALCON_N],
        bitmask: &[bool],
        sigs: &[Option<FalconSignatureI16>],
        cfg: &ProverConfig,
    ) -> Result<(EpochProof, PeregrineProfile), VerifyError> {
        assert_eq!(reg.n_validators, self.n_sigs);
        assert_eq!(bitmask.len(), self.n_sigs);
        assert_eq!(sigs.len(), self.n_sigs);
        if target_c.iter().any(|&v| !(-6144..=6144).contains(&v)) {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch i16 target out of centered [-6144, 6144] range",
            ));
        }
        talon_math::config::with_threads(cfg.threads, || {
            let mut prof = PeregrineProfile::default();
            let t1 = std::time::Instant::now();
            let w_left = self.build_witness_vec_i16(
                &reg.h_ntt_gl,
                StreamingTargets::Common(target_c),
                bitmask,
                sigs,
            )?;
            prof.witness_ms = t1.elapsed().as_secs_f64() * 1e3;
            self.finish_epoch_proof(reg, target_c, bitmask, w_left, cfg, &mut prof)
                .map(|proof| (proof, prof))
        })
    }

    /// Aggregate `n_sigs` Falcon-512 signatures against a precommitted [`EpochRegistry`]
    /// (legacy `i64` API; verifier holds ONLY `EpochVerifierKey`).
    pub fn aggregate_epoch(
        &self,
        reg: &EpochRegistry,
        target_c: &[i64; FALCON_N],
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
        cfg: &ProverConfig,
    ) -> Result<EpochProof, VerifyError> {
        assert_eq!(reg.n_validators, self.n_sigs);
        assert_eq!(bitmask.len(), self.n_sigs);
        assert_eq!(sigs.len(), self.n_sigs);
        let mut tc_centered = [0i16; FALCON_N];
        for j in 0..FALCON_N {
            let m = target_c[j].rem_euclid(FALCON_Q);
            tc_centered[j] = (if m > 6144 { m - FALCON_Q } else { m }) as i16;
        }
        talon_math::config::with_threads(cfg.threads, || {
            let mut prof = PeregrineProfile::default();
            let t1 = std::time::Instant::now();
            let w_left = self.build_witness_vec_from_i64(
                &reg.h_ntt_gl,
                StreamingTargets::Common(&tc_centered),
                bitmask,
                sigs,
            )?;
            prof.witness_ms = t1.elapsed().as_secs_f64() * 1e3;
            self.finish_epoch_proof(reg, &tc_centered, bitmask, w_left, cfg, &mut prof)
        })
    }

    fn finish_epoch_proof(
        &self,
        reg: &EpochRegistry,
        tc_centered: &[i16; FALCON_N],
        bitmask: &[bool],
        w_left: Vec<i16>,
        cfg: &ProverConfig,
        prof: &mut PeregrineProfile,
    ) -> Result<EpochProof, VerifyError> {
        let (left_cols, _) = self.epoch_split_cols();
        let m_sig = self.n_sigs * FALCON_N;
        let m_w = 4 * m_sig;

        let t2 = std::time::Instant::now();
        let left_state =
            commit_split_part(&self.pcs_epoch, FlatWitness::I16(&w_left), left_cols, cfg);
        prof.commit_ms = t2.elapsed().as_secs_f64() * 1e3;

        let t3 = std::time::Instant::now();
        let mut tr = Transcript::new(b"peregrine_v5_epoch");
        tr.absorb_bytes(b"p5_params_digest", &self.params_digest(true));
        absorb_epoch_statement(
            &mut tr,
            &reg.epoch_pk_digest,
            &reg.right_state.root,
            tc_centered,
            bitmask,
        );
        left_state.root.absorb_into(b"u_w", &mut tr);
        prof.stmt_hash_ms = t3.elapsed().as_secs_f64() * 1e3;

        let t4 = std::time::Instant::now();
        let (proj, y0, z_blocks) = Bin1Proj2Level::sample_and_apply_resampled_i16_with_z(
            &mut tr,
            b"p5_bin1",
            &w_left,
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
        let eq_rcoef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
        let h_tilde = self.build_h_tilde(&reg.h_ntt_gl, &eq_rcoef);
        prof.h_tilde_ms = t5.elapsed().as_secs_f64() * 1e3;

        let t6 = std::time::Instant::now();
        let piop = prove_unified_piop_q64_i16(
            self.n_sigs,
            &w_left[0..m_sig],
            &w_left[m_sig..2 * m_sig],
            &w_left[2 * m_sig..3 * m_sig],
            &w_left[3 * m_sig..4 * m_sig],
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

        let t_off = std::time::Instant::now();
        absorb_quad_finals(&mut tr, &piop.proof);
        absorb_u64s(&mut tr, b"p5_vht", &[piop.v_htilde.c0, piop.v_htilde.c1]);
        let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
        let batch_h = challenge_q64_ext(&mut tr, b"p5_batch_h");
        let eq_q = build_eq_table_q64_lsb(&r_quad);

        let r_coef = &piop.r_lsb[..9];
        let r_sig = &piop.r_lsb[9..];
        let eq_r_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(r_coef).try_into().unwrap();
        let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r_coef);

        // Fold `w_at_r_sig` across the 4 quadrants into one 512-element vector `w_quad_512`
        let mut w_quad_512 = vec![Q64Ext::ZERO; FALCON_N];
        for b in 0..FALCON_N {
            w_quad_512[b] = eq_q[0]
                .mul(piop.w_at_r_sig[0][b])
                .add(eq_q[1].mul(piop.w_at_r_sig[1][b]))
                .add(eq_q[2].mul(piop.w_at_r_sig[2][b]))
                .add(eq_q[3].mul(piop.w_at_r_sig[3][b]));
        }

        // Fold compact `i16` `H` across `r_sig` in parallel (raw `u128` -> 1 `q_reduce128`
        // per coeff per thread: `<= 32768 * 6144 * 2^64 < 2^92 << 2^128`!).
        let eq_r_sig = build_eq_table_q64_lsb(r_sig);
        let eq_r_sig_neg: Vec<Q64Ext> = eq_r_sig.iter().map(|&e| e.neg()).collect();
        let h_slice = reg.h_centered_i16.as_slice();
        let nt = num_threads().min(self.n_sigs).max(1);
        let ch = self.n_sigs.div_ceil(nt);
        let mut h_parts = vec![vec![Q64Ext::ZERO; FALCON_N]; nt];
        par_scope(|scope| {
            for (tid, slot) in h_parts.iter_mut().enumerate() {
                let s_start = tid * ch;
                let s_end = (s_start + ch).min(self.n_sigs);
                let es_p = eq_r_sig.as_slice();
                let es_n = eq_r_sig_neg.as_slice();
                scope.spawn(move || {
                    let mut c0 = [0u128; FALCON_N];
                    let mut c1 = [0u128; FALCON_N];
                    for i in s_start..s_end {
                        let ep = es_p[i];
                        let en = es_n[i];
                        let row = &h_slice[i * FALCON_N..(i + 1) * FALCON_N];
                        for b in 0..FALCON_N {
                            let v = row[b] as i64;
                            if v > 0 {
                                let w = v as u128;
                                c0[b] += (ep.c0 as u128) * w;
                                c1[b] += (ep.c1 as u128) * w;
                            } else if v < 0 {
                                let w = (-v) as u128;
                                c0[b] += (en.c0 as u128) * w;
                                c1[b] += (en.c1 as u128) * w;
                            }
                        }
                    }
                    for b in 0..FALCON_N {
                        slot[b] = Q64Ext {
                            c0: q_reduce128(c0[b]),
                            c1: q_reduce128(c1[b]),
                        };
                    }
                });
            }
        });
        let mut h_at_r_sig = vec![Q64Ext::ZERO; FALCON_N];
        for b in 0..FALCON_N {
            let mut acc = Q64ExtAcc::ZERO;
            for part in &h_parts {
                acc.add_assign(part[b]);
            }
            h_at_r_sig[b] = acc.finalize();
        }

        // 9-round degree-2 offload batching sumcheck on `eq(r_coef) * w_quad + batch_h * u_ring * h`
        let u_scaled: Vec<Q64Ext> = u_ring.iter().map(|&u| u.mul(batch_h)).collect();
        let (sc_offload, r_b_lsb) = prove_offload_batch_9(
            &eq_r_coef,
            &w_quad_512,
            &u_scaled,
            &h_at_r_sig,
            &mut tr,
            b"p5_off",
        );

        absorb_u64s(
            &mut tr,
            b"p5_off_fin",
            &[
                sc_offload.final_w.c0,
                sc_offload.final_w.c1,
                sc_offload.final_h.c0,
                sc_offload.final_h.c1,
            ],
        );
        let r_half = challenge_q64_ext(&mut tr, b"p5_rhalf");
        let claim_left = sc_offload.final_w;
        let claim_right = eq_q[0].mul(sc_offload.final_h);
        let claim_full = Q64Ext::ONE
            .sub(r_half)
            .mul(claim_left)
            .add(r_half.mul(claim_right));

        let mut r_full = Vec::with_capacity(self.log_n + 12);
        r_full.extend_from_slice(&r_b_lsb);
        r_full.extend_from_slice(r_sig);
        r_full.extend_from_slice(&r_quad);
        r_full.push(r_half);
        let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");
        prof.offload_ms = t_off.elapsed().as_secs_f64() * 1e3;

        // Zero-copy symmetric Split-Root opening: `w_left` (`4 * m_sig`, `i16`) + `reg.h_centered_i16` (`1 * m_sig`, `i16`)!
        let t7 = std::time::Instant::now();
        let pcs_proof = open_split_view_with_seed(
            &self.pcs_epoch,
            &left_state,
            &reg.right_state,
            FlatWitness::I16(&w_left),
            FlatWitness::I16(&reg.h_centered_i16),
            left_cols,
            &r_full,
            claim_full,
            &bridge_seed,
            cfg,
        );
        prof.pcs_open_ms = t7.elapsed().as_secs_f64() * 1e3;

        Ok(EpochProof {
            u_w: left_state.root,
            bin1_nonce: proj.nonce,
            y0,
            sc_unified: piop.proof,
            v_htilde: piop.v_htilde,
            sc_offload,
            pcs_proof,
        })
    }

    /// Verify an Epoch-mode Peregrine v5 proof directly against a centered `i16` target
    /// (`[-6144, 6144]`) with ZERO raw public keys (`EpochVerifierKey` only!).
    pub fn verify_epoch_i16(
        &self,
        vk: &EpochVerifierKey,
        target_c: &[i16; FALCON_N],
        bitmask: &[bool],
        proof: &EpochProof,
        cfg: &ProverConfig,
    ) -> Result<(), VerifyError> {
        if vk.n_validators != self.n_sigs || bitmask.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch input length mismatch",
            ));
        }
        if target_c.iter().any(|&v| !(-6144..=6144).contains(&v)) {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch i16 target out of centered [-6144, 6144] range",
            ));
        }
        if proof.y0.len() != BIN1_OUT {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch y0 length mismatch",
            ));
        }
        if proof.sc_unified.rounds.len() != self.log_n + 9
            || proof.sc_offload.rounds.len() != 9
            || !check_unified_sc_canonical(&proof.sc_unified)
            || !is_canon_q64_ext(proof.v_htilde)
            || !is_canon_q64_ext(proof.sc_offload.final_w)
            || !is_canon_q64_ext(proof.sc_offload.final_h)
            || !proof
                .sc_offload
                .rounds
                .iter()
                .all(|rd| is_canon_q64_ext(rd.g0) && is_canon_q64_ext(rd.g2))
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch sumcheck shape or canonicality mismatch",
            ));
        }
        if vk.u_h.kappa() != self.pcs_epoch.commit_kappa()
            || !vk.u_h.is_canonical()
            || proof.u_w.kappa() != self.pcs_epoch.commit_kappa()
            || !proof.u_w.is_canonical()
        {
            return Err(VerifyError::VerificationFailed(
                "peregrine: epoch commitment rank or canonicality mismatch",
            ));
        }

        let (left_cols, _) = self.epoch_split_cols();
        let m_w = 4 * self.n_sigs * FALCON_N;

        talon_math::config::with_threads(cfg.threads, || {
            let mut tr = Transcript::new(b"peregrine_v5_epoch");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(true));
            absorb_epoch_statement(&mut tr, &vk.epoch_pk_digest, &vk.u_h, target_c, bitmask);
            proof.u_w.absorb_into(b"u_w", &mut tr);

            let seed1 = tr.challenge_seed(b"p5_bin1");
            let seed2 = tr.challenge_seed(b"p5_bin1");
            let proj =
                Bin1Proj2Level::try_from_seed_and_nonce(seed1, seed2, proof.bin1_nonce, m_w, m_w)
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
            let mut c_dot = Q64ExtAcc::ZERO;
            for j in 0..FALCON_N {
                c_dot.add_scaled_i64(eq_rcoef[j], target_c[j] as i64);
            }
            let c_dot_val = c_dot.finalize();

            let (active_norm_w, active_rsig_w) = if bitmask.iter().all(|&b| b) {
                (Q64Ext::ONE, Q64Ext::ONE)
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
                (an.finalize(), ar.finalize())
            };

            let norm_rhs = active_norm_w.scale_base(FALCON_BETA_SQ);
            let ring_rhs = active_rsig_w.mul(c_dot_val);
            let mut bin1_rhs = Q64ExtAcc::ZERO;
            for k in 0..BIN1_OUT {
                bin1_rhs.add_scaled_i64(eta_bin1[k], proof.y0[k]);
            }
            let init_claim = norm_rhs
                .add(gamma_ring.mul(ring_rhs))
                .add(gamma_bin1.mul(bin1_rhs.finalize()));

            let (ch_msb, final_claim) =
                verify_deg3_rounds_q64(&proof.sc_unified.rounds, init_claim, &mut tr, b"p5_sc");
            let mut r_lsb = ch_msb;
            r_lsb.reverse();
            let r_coef = &r_lsb[..9];
            let r_sig = &r_lsb[9..];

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
                proof.v_htilde,
                gamma_ring,
                gamma_bin1,
                bin1_inner,
                sc,
            );
            if expected_final != final_claim {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: unified epoch sumcheck final mismatch",
                ));
            }

            absorb_quad_finals(&mut tr, sc);
            absorb_u64s(&mut tr, b"p5_vht", &[proof.v_htilde.c0, proof.v_htilde.c1]);
            let r_quad = challenge_q64_ext_vec(&mut tr, b"p5_rquad", 2);
            let batch_h = challenge_q64_ext(&mut tr, b"p5_batch_h");
            let eq_q = build_eq_table_q64_lsb(&r_quad);
            let v_w = eq_q[0]
                .mul(sc.final_s1)
                .add(eq_q[1].mul(sc.final_s2))
                .add(eq_q[2].mul(sc.final_k))
                .add(eq_q[3].mul(sc.final_e));
            let offload_init = v_w.add(batch_h.mul(proof.v_htilde));

            let (r_b_lsb, offload_final) =
                verify_offload_batch_9(&proof.sc_offload.rounds, offload_init, &mut tr, b"p5_off");
            let eq_r_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(r_coef).try_into().unwrap();
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r_coef);
            let eq_rb = build_eq_table_q64_lsb(&r_b_lsb);
            let mut u_at_rb = Q64ExtAcc::ZERO;
            for b in 0..FALCON_N {
                u_at_rb.add_mul(eq_rb[b], u_ring[b]);
            }
            let eq_rcoef_at_rb = eval_eq_q64_lsb(r_coef, &r_b_lsb);
            let expected_offload = eq_rcoef_at_rb.mul(proof.sc_offload.final_w).add(
                batch_h
                    .mul(u_at_rb.finalize())
                    .mul(proof.sc_offload.final_h),
            );
            if expected_offload != offload_final {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: offload batch sumcheck final mismatch",
                ));
            }

            absorb_u64s(
                &mut tr,
                b"p5_off_fin",
                &[
                    proof.sc_offload.final_w.c0,
                    proof.sc_offload.final_w.c1,
                    proof.sc_offload.final_h.c0,
                    proof.sc_offload.final_h.c1,
                ],
            );
            let r_half = challenge_q64_ext(&mut tr, b"p5_rhalf");
            let claim_left = proof.sc_offload.final_w;
            let claim_right = eq_q[0].mul(proof.sc_offload.final_h);
            let claim_full = Q64Ext::ONE
                .sub(r_half)
                .mul(claim_left)
                .add(r_half.mul(claim_right));

            let mut r_full = Vec::with_capacity(self.log_n + 12);
            r_full.extend_from_slice(&r_b_lsb);
            r_full.extend_from_slice(r_sig);
            r_full.extend_from_slice(&r_quad);
            r_full.push(r_half);
            let bridge_seed = tr.challenge_seed(b"p5_pcs_seed");

            verify_split_prefix_with_seed(
                &self.pcs_epoch,
                &proof.u_w,
                &vk.u_h,
                left_cols,
                &r_full,
                claim_full,
                &proof.pcs_proof,
                &bridge_seed,
                cfg,
            )
            .map_err(|_| VerifyError::VerificationFailed("peregrine: Kestrel split verify failed"))
        })
    }

    /// Verify an Epoch-mode Peregrine v5 proof with ZERO raw public keys (legacy `i64` target API).
    pub fn verify_epoch(
        &self,
        vk: &EpochVerifierKey,
        target_c: &[i64; FALCON_N],
        bitmask: &[bool],
        proof: &EpochProof,
        cfg: &ProverConfig,
    ) -> Result<(), VerifyError> {
        let mut tc_centered = [0i16; FALCON_N];
        for j in 0..FALCON_N {
            let m = target_c[j].rem_euclid(FALCON_Q);
            tc_centered[j] = (if m > 6144 { m - FALCON_Q } else { m }) as i16;
        }
        self.verify_epoch_i16(vk, &tc_centered, bitmask, proof, cfg)
    }
}

/// 9-round LSB-first degree-2 sumcheck proving `<a0, b0> + <a1, b1> = claim` over `512` elements.
fn prove_offload_batch_9(
    a0_in: &[Q64Ext],
    b0_in: &[Q64Ext],
    a1_in: &[Q64Ext],
    b1_in: &[Q64Ext],
    tr: &mut Transcript,
    label: &[u8],
) -> (OffloadBatchProofQ64, Vec<Q64Ext>) {
    let mut a0 = a0_in.to_vec();
    let mut b0 = b0_in.to_vec();
    let mut a1 = a1_in.to_vec();
    let mut b1 = b1_in.to_vec();
    let mut rounds = Vec::with_capacity(9);
    let mut ch = Vec::with_capacity(9);

    for _ in 0..9 {
        let half = a0.len() / 2;
        let mut g0 = Q64ExtAcc::ZERO;
        let mut g2 = Q64ExtAcc::ZERO;
        for i in 0..half {
            let p0 = 2 * i;
            let p1 = 2 * i + 1;
            g0.add_mul(a0[p0], b0[p0]);
            g0.add_mul(a1[p0], b1[p0]);
            let a0_2 = a0[p1].add(a0[p1]).sub(a0[p0]);
            let b0_2 = b0[p1].add(b0[p1]).sub(b0[p0]);
            let a1_2 = a1[p1].add(a1[p1]).sub(a1[p0]);
            let b1_2 = b1[p1].add(b1[p1]).sub(b1[p0]);
            g2.add_mul(a0_2, b0_2);
            g2.add_mul(a1_2, b1_2);
        }
        let g0 = g0.finalize();
        let g2 = g2.finalize();
        absorb_u64s(tr, label, &[g0.c0, g0.c1, g2.c0, g2.c1]);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        ch.push(r);

        let fold_lsb = |v: &[Q64Ext]| -> Vec<Q64Ext> {
            (0..half)
                .map(|i| v[2 * i].add(r.mul(v[2 * i + 1].sub(v[2 * i]))))
                .collect()
        };
        a0 = fold_lsb(&a0);
        b0 = fold_lsb(&b0);
        a1 = fold_lsb(&a1);
        b1 = fold_lsb(&b1);
    }

    (
        OffloadBatchProofQ64 {
            rounds,
            final_w: b0[0],
            final_h: b1[0],
        },
        ch,
    )
}

fn verify_offload_batch_9(
    rounds: &[SumcheckRoundDeg2Q64],
    initial_claim: Q64Ext,
    tr: &mut Transcript,
    label: &[u8],
) -> (Vec<Q64Ext>, Q64Ext) {
    const INV2: u64 = talon_math::field::q64::Q64_P.div_ceil(2);
    let mut claim = initial_claim;
    let mut ch = Vec::with_capacity(rounds.len());
    for rd in rounds {
        let g1 = claim.sub(rd.g0);
        absorb_u64s(tr, label, &[rd.g0.c0, rd.g0.c1, rd.g2.c0, rd.g2.c1]);
        let r = challenge_q64_ext(tr, label);
        let r_m1 = r.sub(Q64Ext::ONE);
        let r_m2 = r.sub(Q64Ext::from_base(2));
        let l0 = r_m1.mul(r_m2).scale_base(INV2);
        let l1 = r.mul(r_m2).neg();
        let l2 = r.mul(r_m1).scale_base(INV2);
        claim = rd.g0.mul(l0).add(g1.mul(l1)).add(rd.g2.mul(l2));
        ch.push(r);
    }
    (ch, claim)
}
