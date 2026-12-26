//! End-to-end FN-DSA v1.2 **algebraic** Falcon-512 aggregation (`Peregrine-Alg`).
//!
//! Starts from canonical raw bytes (`897`-byte verifying keys, `666`-byte padded signatures,
//! arbitrary messages) and enforces full timer parity with Aerie:
//! - Prover times: canonical byte decoding, `hpk = SHAKE256(pk, 64)`, `HashToPoint` (producing
//!   distinct per-record targets even in common-salt mode), native Falcon-512 norm + congruence
//!   verification, `s1` recovery, quotient `k_i` + Lagrange slack `e_i`, Kestrel commit,
//!   `Bin1^(2)` projection, unified sumcheck, Kestrel PCS open, and canonical wire serialization.
//! - Verifier times: canonical wire deserialization, `hpk` + `HashToPoint` target derivation,
//!   statement binding, canonical public-key decoding + streaming contraction, sumcheck + `Bin1^(2)`
//!   verification, and Kestrel PCS verification.
//!
//! Proves the algebraic Falcon-512 relation (`s1 + h * s2 = c mod 12289`, `||s1||^2 + ||s2||^2 <= beta_F^2`)
//! without the `fn-dsa` compressed-encoding budget check (see [`crate::fndsa_full`] for full
//! `Peregrine-FNDSA` proving the exact Aerie compressed-encoding statement).

use std::time::Instant;

use kestrel_pcs::{
    KestrelCommitment, KestrelParams, KestrelProof, Q64SisNode, commit_i16, open_i16_with_seed,
    verify_with_seed,
};
use talon_math::arch::avx512::Avx512Q64Token;
use talon_math::config::{ProverConfig, num_threads, par_map_range, par_scope};
use talon_math::error::WireError;
use talon_math::field::q64::{
    Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec,
    eval_eq_q64_lsb,
};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level};
use talon_math::projections::kane_nelson::absorb_kn_y;
use talon_math::transcript::Transcript;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::fndsa::{
    FndsaPublicKeyBytes, FndsaSaltFrame, FndsaSaltMode, FndsaSignatureBytes,
    absorb_fndsa_statement, hash_to_point_fndsa_batch, hash_verifying_keys_batch,
    recover_s1_and_quotient_i16_ifma, stream_fndsa_verifier_h2p_and_pk_dot,
};
use crate::ntt_ring::compute_u_ring_q64;
use crate::piop::{
    UnifiedSumcheckProofQ64, derive_deg3_challenges_q64, eval_deg3_rounds_claim_q64,
    eval_masked_eq_q64, prove_unified_piop_q64_i16,
};
use crate::statement::{absorb_quad_finals, compute_unified_final_rhs};
use crate::wire::{read_unified_sc, write_unified_sc};
use crate::{
    FALCON_BETA_SQ, FALCON_N, Peregrine, check_bin1_2l_norm, check_unified_sc_canonical,
    lagrange_four_squares,
};

const MAGIC_FNDSA_ALG: [u8; 4] = *b"PGFA";
const WIRE_VERSION_FNDSA_ALG: u8 = 1;

/// End-to-end prover timing breakdown for FN-DSA parity modes (`Peregrine-Alg` and `Peregrine-FNDSA`).
#[derive(Clone, Debug, Default)]
pub struct FndsaProveProfile {
    pub prep_decode_ms: f64,
    pub prep_h2p_ms: f64,
    pub stmt_hash_ms: f64,
    pub h_ntt_ms: f64,
    pub witness_ms: f64,
    pub commit_ms: f64,
    pub bin1_ms: f64,
    pub h_tilde_ms: f64,
    pub stage1_ms: f64,
    pub stage2_ms: f64,
    pub piop_sc_ms: f64,
    pub pcs_open_ms: f64,
    pub encode_ms: f64,
    pub total_ms: f64,
}

/// End-to-end verifier timing breakdown for FN-DSA parity modes (`Peregrine-Alg` and `Peregrine-FNDSA`).
#[derive(Clone, Debug, Default)]
pub struct FndsaVerifyProfile {
    pub decode_ms: f64,
    pub h2p_ms: f64,
    pub stmt_hash_ms: f64,
    pub pk_dot_ms: f64,
    pub piop_ver_ms: f64,
    pub pcs_ver_ms: f64,
    pub total_ms: f64,
}

/// Complete canonical wire proof for `Peregrine-Alg` on real FN-DSA v1.2 records.
#[derive(Clone, Debug)]
pub struct FndsaAlgProof {
    pub salts: FndsaSaltFrame,
    pub comm_w: KestrelCommitment,
    pub bin1_nonce: u16,
    pub y0: Vec<i64>,
    pub sc_unified: UnifiedSumcheckProofQ64,
    pub pcs_proof: KestrelProof,
}

impl FndsaAlgProof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(64 * 1024);
        w.write_bytes(&MAGIC_FNDSA_ALG);
        w.write_u8(WIRE_VERSION_FNDSA_ALG);
        self.salts.write_to(&mut w);
        self.comm_w.root.write_to(&mut w);
        w.write_bytes(&self.bin1_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y0);
        write_unified_sc(&self.sc_unified, &mut w);
        self.pcs_proof.write_body(&mut w);
        w.into_bytes()
    }

    pub fn from_bytes(
        bytes: &[u8],
        n_sigs: usize,
        pcs_params: &KestrelParams,
    ) -> Result<Self, WireError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(4)? != MAGIC_FNDSA_ALG {
            return Err(WireError::InvalidTag(0));
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION_FNDSA_ALG {
            return Err(WireError::InvalidTag(ver));
        }
        let salts = FndsaSaltFrame::read_from(&mut r, n_sigs)?;
        let root = Q64SisNode::read_from(&mut r, pcs_params.commit_kappa())?;
        let comm_w = KestrelCommitment { root };
        let nb = r.read_bytes(2)?;
        let bin1_nonce = u16::from_le_bytes([nb[0], nb[1]]);
        let y0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let log_n = n_sigs.trailing_zeros() as usize;
        let sc_unified = read_unified_sc(&mut r, log_n + 9)?;
        let pcs_proof = KestrelProof::read_body(&mut r, pcs_params).map_err(|e| match e {
            kestrel_pcs::VerifyError::Wire(w) => w,
            _ => WireError::InvalidTag(0xFE),
        })?;
        r.finish()?;
        Ok(Self {
            salts,
            comm_w,
            bin1_nonce,
            y0,
            sc_unified,
            pcs_proof,
        })
    }
}

/// Single-pass zero-allocation canonical PK decoding + streaming contraction
/// `sum_i eq_sig[i] * <u, decode(pks[i])>` over raw 897-byte FN-DSA verifying keys.
///
/// Validates EVERY public-key header and all 512 14-bit residues `< 12289` while keeping
/// decoded 4-row batches L1-resident (`4 KiB` stack scratch, zero `32 MiB` heap buffer).
#[cfg(test)]
pub(crate) fn fast_streaming_fndsa_pk_dot_masked(
    pks: &[FndsaPublicKeyBytes],
    u: &[Q64Ext; FALCON_N],
    eq_sig: &[Q64Ext],
    bitmask: Option<&[bool]>,
) -> Result<Q64Ext, VerifyError> {
    let n = pks.len();
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut parts = vec![Q64ExtAcc::ZERO; nt];
    let mut errs = vec![false; nt];

    #[cfg(target_arch = "x86_64")]
    if let Some(avx) = talon_math::arch::avx512::Avx512IfmaToken::try_new() {
        let avx_q64 = Avx512Q64Token::try_new();
        let plan = talon_math::arch::avx512::x86::Avx512FalconDotPlan::new(u);
        let plan_ref = &plan;
        let all_active = bitmask.is_none_or(|bm| bm.iter().all(|&b| b));
        par_scope(|scope| {
            for (tid, (slot, err_slot)) in parts.iter_mut().zip(errs.iter_mut()).enumerate() {
                let s_start = tid * ch;
                let s_end = (s_start + ch).min(n);
                scope.spawn(move || {
                    let mut acc = Q64ExtAcc::ZERO;
                    if all_active {
                        let mut batch = [[0i16; FALCON_N]; 4];
                        let mut i = s_start;
                        while i + 4 <= s_end {
                            for k in 0..4 {
                                if pks[i + k]
                                    .try_decode_centered_into(avx_q64, &mut batch[k])
                                    .is_err()
                                {
                                    *err_slot = true;
                                    return;
                                }
                            }
                            let vals = plan_ref.dot_i16_x4(avx, &batch);
                            acc.add_mul(eq_sig[i], vals[0]);
                            acc.add_mul(eq_sig[i + 1], vals[1]);
                            acc.add_mul(eq_sig[i + 2], vals[2]);
                            acc.add_mul(eq_sig[i + 3], vals[3]);
                            i += 4;
                        }
                        while i < s_end {
                            if pks[i]
                                .try_decode_centered_into(avx_q64, &mut batch[0])
                                .is_err()
                            {
                                *err_slot = true;
                                return;
                            }
                            let rv = plan_ref.dot_i16(avx, &batch[0]);
                            acc.add_mul(eq_sig[i], rv);
                            i += 1;
                        }
                    } else {
                        let mut h = [0i16; FALCON_N];
                        for i in s_start..s_end {
                            if pks[i].try_decode_centered_into(avx_q64, &mut h).is_err() {
                                *err_slot = true;
                                return;
                            }
                            if bitmask.is_some_and(|bm| !bm[i]) {
                                continue;
                            }
                            let rv = plan_ref.dot_i16(avx, &h);
                            acc.add_mul(eq_sig[i], rv);
                        }
                    }
                    *slot = acc;
                });
            }
        });
        if errs.into_iter().any(|e| e) {
            return Err(VerifyError::VerificationFailed(
                "fndsa: invalid canonical public key in verifier batch",
            ));
        }
        let mut tot = Q64ExtAcc::ZERO;
        for p in parts {
            tot.add_assign(p.finalize());
        }
        return Ok(tot.finalize());
    }

    let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| u[b].neg());
    par_scope(|scope| {
        for (tid, (slot, err_slot)) in parts.iter_mut().zip(errs.iter_mut()).enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(n);
            let up = u;
            let un = &u_neg;
            scope.spawn(move || {
                let mut acc = Q64ExtAcc::ZERO;
                for i in s_start..s_end {
                    let Ok(row) = pks[i].try_decode_centered() else {
                        *err_slot = true;
                        return;
                    };
                    if bitmask.is_some_and(|bm| !bm[i]) {
                        continue;
                    }
                    let mut c0: u128 = 0;
                    let mut c1: u128 = 0;
                    for b in 0..FALCON_N {
                        let v = row[b] as i64;
                        if v >= 0 {
                            let w = v as u128;
                            c0 += (up[b].c0 as u128) * w;
                            c1 += (up[b].c1 as u128) * w;
                        } else {
                            let w = (-v) as u128;
                            c0 += (un[b].c0 as u128) * w;
                            c1 += (un[b].c1 as u128) * w;
                        }
                    }
                    let rv = Q64Ext {
                        c0: talon_math::field::q64::q_reduce128(c0),
                        c1: talon_math::field::q64::q_reduce128(c1),
                    };
                    acc.add_mul(eq_sig[i], rv);
                }
                *slot = acc;
            });
        }
    });
    if errs.into_iter().any(|e| e) {
        return Err(VerifyError::VerificationFailed(
            "fndsa: invalid canonical public key in verifier batch",
        ));
    }
    let mut tot = Q64ExtAcc::ZERO;
    for p in parts {
        tot.add_assign(p.finalize());
    }
    Ok(tot.finalize())
}

/// Extract and validate the salt frame from raw canonical signatures according to `salt_mode`.
pub(crate) fn extract_salt_frame(
    sigs: &[FndsaSignatureBytes],
    salt_mode: FndsaSaltMode,
) -> Result<FndsaSaltFrame, VerifyError> {
    if sigs.is_empty() {
        return Err(VerifyError::VerificationFailed(
            "fndsa: empty signature batch",
        ));
    }
    match salt_mode {
        FndsaSaltMode::Common => {
            let first = *sigs[0].salt();
            if sigs.iter().any(|s| s.salt() != &first) {
                return Err(VerifyError::VerificationFailed(
                    "fndsa: common-salt mode received mismatched signature salts",
                ));
            }
            Ok(FndsaSaltFrame::Common(first))
        }
        FndsaSaltMode::PerRecord => Ok(FndsaSaltFrame::PerRecord(
            sigs.iter().map(|s| *s.salt()).collect(),
        )),
    }
}

impl Peregrine {
    /// End-to-end `Peregrine-Alg` prover on raw canonical FN-DSA-512 inputs, returning serialized
    /// canonical proof bytes (including salt frame) and full phase-level timing breakdown.
    pub fn prove_fndsa_alg_bytes<M: AsRef<[u8]> + Sync>(
        &self,
        pks: &[FndsaPublicKeyBytes],
        messages: &[M],
        sigs: &[FndsaSignatureBytes],
        salt_mode: FndsaSaltMode,
        cfg: &ProverConfig,
    ) -> Result<(Vec<u8>, FndsaProveProfile), VerifyError> {
        if pks.len() != self.n_sigs || messages.len() != self.n_sigs || sigs.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine-alg: input batch length mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            let t_all = Instant::now();
            let mut prof = FndsaProveProfile::default();
            let bitmask = vec![true; self.n_sigs];

            // 1. Decode canonical PKs & signatures + validate salt frame.
            let t_dec = Instant::now();
            let salts = extract_salt_frame(sigs, salt_mode)?;
            let mut h_polys = vec![[0i16; FALCON_N]; self.n_sigs];
            let mut s2_polys = vec![[0i16; FALCON_N]; self.n_sigs];
            {
                let nt = num_threads().min(self.n_sigs).max(1);
                let ch = self.n_sigs.div_ceil(nt);
                let mut errs = vec![false; nt];
                let avx = Avx512Q64Token::try_new();
                par_scope(|scope| {
                    for (tid, ((h_ch, s2_ch), err_slot)) in h_polys
                        .chunks_mut(ch)
                        .zip(s2_polys.chunks_mut(ch))
                        .zip(errs.iter_mut())
                        .enumerate()
                    {
                        let start = tid * ch;
                        scope.spawn(move || {
                            for loc in 0..h_ch.len() {
                                let idx = start + loc;
                                if pks[idx]
                                    .try_decode_centered_into(avx, &mut h_ch[loc])
                                    .is_err()
                                {
                                    *err_slot = true;
                                    return;
                                }
                                let Ok(s2) = sigs[idx].try_decode_s2() else {
                                    *err_slot = true;
                                    return;
                                };
                                s2_ch[loc] = s2;
                            }
                        });
                    }
                });
                if errs.into_iter().any(|e| e) {
                    return Err(VerifyError::VerificationFailed(
                        "peregrine-alg: malformed canonical PK or signature bytes",
                    ));
                }
            }
            prof.prep_decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            // 2. Hash verifying keys (`hpk = SHAKE256(pk, 64)`) and derive distinct FN-DSA targets.
            let t_h2p = Instant::now();
            let hpks = hash_verifying_keys_batch(pks);
            let targets = hash_to_point_fndsa_batch(&hpks, &salts, messages);
            prof.prep_h2p_ms = t_h2p.elapsed().as_secs_f64() * 1e3;

            // 3. Bind full FN-DSA public statement into transcript (reusing `hpks`).
            let t_stmt = Instant::now();
            let mut tr = Transcript::new(b"peregrine_v5_fndsa_alg");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_fndsa_statement(
                &mut tr,
                &hpks,
                &salts,
                messages,
                &bitmask,
                self.prehash_mode,
            );
            drop(hpks);
            prof.stmt_hash_ms = t_stmt.elapsed().as_secs_f64() * 1e3;

            // 4. Pre-scaled 50-bit IFMA NTTs of `h_i`.
            let t_hntt = Instant::now();
            let h_ntt_ifma: Vec<[u64; FALCON_N]> = par_map_range(self.n_sigs, |i| {
                self.ntt_ifma512.forward_i16_scaled(&h_polys[i])
            });
            drop(h_polys);
            prof.h_ntt_ms = t_hntt.elapsed().as_secs_f64() * 1e3;

            // 5. Fused native verify + `s1` recovery + exact quotient `k_i` + 4-squares slack `e_i`.
            let t_wit = Instant::now();
            let m_sig = self.n_sigs * FALCON_N;
            let mut w = vec![0i16; 4 * m_sig];
            {
                let (s1_all, rest) = w.split_at_mut(m_sig);
                let (s2_all, rest) = rest.split_at_mut(m_sig);
                let (k_all, e_all) = rest.split_at_mut(m_sig);
                let nt = num_threads().min(self.n_sigs).max(1);
                let ch = self.n_sigs.div_ceil(nt);
                let mut errs = vec![false; nt];
                let ntt = &self.ntt_ifma512;
                let h_ref = &h_ntt_ifma;
                let s2_ref = &s2_polys;
                let tgt_ref = &targets;

                par_scope(|scope| {
                    for (tid, ((((s1_ch, s2_ch), k_ch), e_ch), err_slot)) in s1_all
                        .chunks_mut(ch * FALCON_N)
                        .zip(s2_all.chunks_mut(ch * FALCON_N))
                        .zip(k_all.chunks_mut(ch * FALCON_N))
                        .zip(e_all.chunks_mut(ch * FALCON_N))
                        .zip(errs.iter_mut())
                        .enumerate()
                    {
                        let start = tid * ch;
                        let cnt = s1_ch.len() / FALCON_N;
                        scope.spawn(move || {
                            for loc in 0..cnt {
                                let i = start + loc;
                                let off = loc * FALCON_N;
                                let Some(rem_sq) = recover_s1_and_quotient_i16_ifma(
                                    ntt,
                                    &h_ref[i],
                                    &s2_ref[i],
                                    &tgt_ref[i],
                                    &mut s1_ch[off..off + FALCON_N],
                                    &mut k_ch[off..off + FALCON_N],
                                ) else {
                                    *err_slot = true;
                                    return;
                                };
                                s2_ch[off..off + FALCON_N].copy_from_slice(&s2_ref[i]);
                                let slack = lagrange_four_squares(rem_sq);
                                for c in 0..4 {
                                    e_ch[off + c] = slack[c] as i16;
                                }
                            }
                        });
                    }
                });
                if errs.into_iter().any(|e| e) {
                    return Err(VerifyError::VerificationFailed(
                        "peregrine-alg: native Falcon-512 verification failed on input batch",
                    ));
                }
            }
            drop(s2_polys);
            drop(targets);
            prof.witness_ms = t_wit.elapsed().as_secs_f64() * 1e3;

            // 6. Commit to compact `i16` 4-block witness.
            let t_cm = Instant::now();
            let st_w = commit_i16(&self.pcs_streaming, &w, cfg);
            prof.commit_ms = t_cm.elapsed().as_secs_f64() * 1e3;
            st_w.commitment.root.absorb_into(b"comm_w", &mut tr);

            // 7. Bin1^(2) integer norm reset.
            let m_w = 4 * m_sig;
            let t_b1 = Instant::now();
            let (proj, y0, z_blocks) = Bin1Proj2Level::sample_and_apply_resampled_i16_with_z(
                &mut tr,
                b"p5_bin1",
                &w,
                m_w,
                m_w,
                self.beta_0,
            );
            tr.absorb_bytes(b"p5_b1_nonce", &proj.nonce.to_le_bytes());
            absorb_kn_y(b"p5_b1_y0", &y0, &mut tr);
            prof.bin1_ms = t_b1.elapsed().as_secs_f64() * 1e3;

            // 8. Adjoint public-key rotation `H_alpha` via 50-bit IFMA NTT.
            let alpha_norm = challenge_q64_ext_vec(&mut tr, b"p5_anorm", self.log_n);
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"p5_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"p5_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"p5_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let gamma_ring = challenge_q64_ext(&mut tr, b"p5_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"p5_gbin1");

            let t_ht = Instant::now();
            let eq_norm = build_eq_table_q64_lsb(&alpha_norm);
            let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            let h_tilde = self.build_h_tilde_ifma(&h_ntt_ifma, &eq_rcoef);
            drop(h_ntt_ifma);
            prof.h_tilde_ms = t_ht.elapsed().as_secs_f64() * 1e3;

            // 9. Unified degree-3 PIOP sumcheck.
            let t_sc = Instant::now();
            let piop = prove_unified_piop_q64_i16(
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
            prof.piop_sc_ms = t_sc.elapsed().as_secs_f64() * 1e3;

            // 10. Kestrel PCS open.
            let t_op = Instant::now();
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
            let pcs_proof = open_i16_with_seed(
                &self.pcs_streaming,
                &st_w,
                &w,
                &r_full,
                claim_w,
                &bridge_seed,
                cfg,
            );
            prof.pcs_open_ms = t_op.elapsed().as_secs_f64() * 1e3;

            // 11. Canonical proof wire serialization (INCLUDED in total prover time!).
            let t_enc = Instant::now();
            let proof = FndsaAlgProof {
                salts,
                comm_w: st_w.commitment,
                bin1_nonce: proj.nonce,
                y0,
                sc_unified: piop.proof,
                pcs_proof,
            };
            let bytes = proof.to_bytes();
            prof.encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
            prof.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

            Ok((bytes, prof))
        })
    }

    /// End-to-end `Peregrine-Alg` verifier on raw canonical FN-DSA-512 inputs + serialized wire
    /// proof bytes (timing deserialization, `hpk`, `HashToPoint`, canonical PK decoding, PIOP, and PCS).
    pub fn verify_fndsa_alg_bytes<M: AsRef<[u8]> + Sync>(
        &self,
        pks: &[FndsaPublicKeyBytes],
        messages: &[M],
        proof_bytes: &[u8],
        cfg: &ProverConfig,
    ) -> Result<FndsaVerifyProfile, VerifyError> {
        if pks.len() != self.n_sigs || messages.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine-alg: verifier input length mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            let t_all = Instant::now();
            let mut prof = FndsaVerifyProfile::default();
            let bitmask = vec![true; self.n_sigs];

            // 1. Canonical wire deserialization (INCLUDED in total verifier time!).
            let t_dec = Instant::now();
            let proof = FndsaAlgProof::from_bytes(proof_bytes, self.n_sigs, &self.pcs_streaming)
                .map_err(|_| {
                    VerifyError::VerificationFailed("peregrine-alg: proof wire decode failed")
                })?;
            if proof.y0.len() != BIN1_OUT
                || proof.sc_unified.rounds.len() != self.log_n + 9
                || !check_unified_sc_canonical(&proof.sc_unified)
            {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-alg: proof shape or canonicality mismatch",
                ));
            }
            if proof.comm_w.root.kappa() != self.pcs_streaming.commit_kappa()
                || !proof.comm_w.root.is_canonical()
            {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-alg: commitment rank or canonicality mismatch",
                ));
            }
            prof.decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            // 2. Hash verifying keys (`hpk = SHAKE256(pk, 64)`).
            let t_hpk = Instant::now();
            let hpks = hash_verifying_keys_batch(pks);
            prof.h2p_ms = t_hpk.elapsed().as_secs_f64() * 1e3;

            // 3. Reconstruct transcript & statement binding.
            let t_stmt = Instant::now();
            let mut tr = Transcript::new(b"peregrine_v5_fndsa_alg");
            tr.absorb_bytes(b"p5_params_digest", &self.params_digest(false));
            absorb_fndsa_statement(
                &mut tr,
                &hpks,
                &proof.salts,
                messages,
                &bitmask,
                self.prehash_mode,
            );
            proof.comm_w.root.absorb_into(b"comm_w", &mut tr);
            prof.stmt_hash_ms = t_stmt.elapsed().as_secs_f64() * 1e3;

            // 4. Bin1^(2) norm check + zero-alloc streamed `HashToPoint` + PIOP sumcheck.
            let t_piop = Instant::now();
            let m_w = 4 * self.n_sigs * FALCON_N;
            let seed1 = tr.challenge_seed(b"p5_bin1");
            let seed2 = tr.challenge_seed(b"p5_bin1");
            let proj =
                Bin1Proj2Level::try_from_seed_and_nonce(seed1, seed2, proof.bin1_nonce, m_w, m_w)
                    .ok_or(VerifyError::VerificationFailed(
                    "peregrine-alg: Bin1^(2) nonce exceeds BIN1_MAX_NONCE",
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

            let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            let ch_msb = derive_deg3_challenges_q64(&proof.sc_unified.rounds, &mut tr, b"p5_sc");
            let mut r_lsb = ch_msb.clone();
            r_lsb.reverse();
            let r_coef = &r_lsb[..9];
            let r_sig = &r_lsb[9..];
            let eq_r_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(r_coef).try_into().unwrap();
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r_coef);
            let eq_r_sig = build_eq_table_q64_lsb(r_sig);
            prof.piop_ver_ms = t_piop.elapsed().as_secs_f64() * 1e3;

            // 5. Single-pass fused `HashToPoint` + canonical PK unpack & contraction!
            let t_fused = Instant::now();
            let (ring_rhs_val, v_htilde) = stream_fndsa_verifier_h2p_and_pk_dot(
                pks,
                &hpks,
                &proof.salts,
                messages,
                &eq_rcoef,
                &eq_rsig,
                &u_ring,
                &eq_r_sig,
                false,
            )?;
            drop(hpks);
            prof.h2p_ms += t_fused.elapsed().as_secs_f64() * 1e3;

            // 6. Final sumcheck & Bin1^(2) check.
            let t_fin = Instant::now();
            let norm_rhs = Q64Ext::from_base(FALCON_BETA_SQ);
            let mut bin1_rhs = Q64ExtAcc::ZERO;
            for k in 0..BIN1_OUT {
                bin1_rhs.add_scaled_i64(eta_bin1[k], proof.y0[k]);
            }
            let init_claim = norm_rhs
                .add(gamma_ring.mul(ring_rhs_val))
                .add(gamma_bin1.mul(bin1_rhs.finalize()));
            let final_claim =
                eval_deg3_rounds_claim_q64(&proof.sc_unified.rounds, &ch_msb, init_claim);
            let sc = &proof.sc_unified;
            let en_at_r = eval_masked_eq_q64(&alpha_norm, &bitmask, r_sig);
            let es_at_r = eval_masked_eq_q64(&alpha_rsig, &bitmask, r_sig);
            let ec_at_r = eval_eq_q64_lsb(&alpha_rcoef, r_coef);
            let bin1_inner = proj.eval_transpose_weighted_4quads_q64(
                &eta_bin1,
                &r_lsb,
                &[sc.final_s1, sc.final_s2, sc.final_k, sc.final_e],
            );
            let expected_final = compute_unified_final_rhs(
                en_at_r, es_at_r, ec_at_r, v_htilde, gamma_ring, gamma_bin1, bin1_inner, sc,
            );
            if expected_final != final_claim {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-alg: unified sumcheck final mismatch",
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
            prof.piop_ver_ms += t_fin.elapsed().as_secs_f64() * 1e3;

            // 7. Kestrel PCS verification.
            let t_pcs = Instant::now();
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
                VerifyError::VerificationFailed("peregrine-alg: Kestrel PCS verify failed")
            })?;
            prof.pcs_ver_ms = t_pcs.elapsed().as_secs_f64() * 1e3;
            prof.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

            Ok(prof)
        })
    }
}
