//! End-to-end FN-DSA v1.2 **exact compressed-encoding** signature aggregation
//! (`Peregrine-FNDSA`).
//!
//! Proves the exact canonical FN-DSA-512 statement from raw bytes (`897`-byte verifying keys,
//! `666`-byte padded signatures, arbitrary messages, salts):
//! 1. Ring congruence: `s1_i + h_i * s2_i == c_i (mod 12289)` with
//!    `c_i = HashToPoint(salt_i || SHAKE256(pk_i, 64) || 0x00 || 0x00 || msg_i)`.
//! 2. Euclidean norm bound: `||s1_i||_2^2 + ||s2_i||_2^2 <= 34_034_726`.
//! 3. Exact compressed-signature encodability: `|s2_{i,j}| <= 2047` for all `j` and
//!    `sum_{j=0..511} floor(|s2_{i,j}| / 128) <= 392`.
//!
//! Architecture over $\F_{q_{64}^2}$ (`q = 2^64 - 59`) backed by `kestrel-pcs` + Lean-verified
//! $\mathrm{Bin}_1^{(2)}$:
//! - 7 active compact `i16` witness blocks `[S1 | K | E | sigma | a0 | a1 | a2]` inside an
//!   `8 * 512 * N` Kestrel hypercube (`setup_compact_with_active(..., Some(7 * 512 * N))`),
//!   where `E[i, 0..4]` holds the 4-squares norm slack and `E[i, 4..8]` holds the 4-squares
//!   unary-budget slack.
//! - [`super::digit_split_sc`]: degree-3 upper-digit factorization (`DigitSplitProof`).
//! - [`super::quartic_range_sc`]: degree-5 quartic digit-range check (`QuarticRangeProof`).
//! - [`super::relation_sc`]: degree-3 unified 7-block relation + deferred $\mathrm{Bin}_1^{(2)}$
//!   (`UnifiedRelationProof`), batched into a single `kestrel-pcs` opening.

use std::time::Instant;

use kestrel_pcs::{
    KestrelCommitment, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode, TailMode,
    commit_i16, open_i16_with_seed, verify_with_seed,
};
use talon_math::config::{ProverConfig, num_threads, par_scope};
use talon_math::error::WireError;
use talon_math::field::goldilocks::GlNttPlan;
use talon_math::field::q64::{
    Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec,
    eval_eq_q64_lsb, q_from_i64,
};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level};
use talon_math::projections::kane_nelson::absorb_kn_y;
use talon_math::ring::ifma_ntt512::IfmaNttPlan512;
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};

use super::FNDSA_UNARY_BUDGET;
use super::algebraic::{FndsaProveProfile, FndsaVerifyProfile};
use super::codec::{
    FndsaPublicKeyBytes, FndsaSaltFrame, FndsaSaltMode, FndsaSignatureBytes, build_eq_table_512,
    challenge_q64_ext_array, decompose_s2_fndsa_digits, prepare_fndsa_prover_inputs,
    recover_s1_and_quotient_i16_ifma,
};
use super::digit_split_sc::{DigitSplitProof, digit_split_canonical, prove_digit_split_sumcheck};
use super::hash_stream::{
    absorb_fndsa_statement, hash_verifying_keys_batch, stream_fndsa_verifier_h2p_and_pk_dot,
};
use super::quartic_range_sc::{
    QuarticRangeProof, prove_quartic_range_sumcheck, quartic_range_canonical,
};
use super::range_poly::{
    BUDGET_SHIFTED_RHS, M_CONST_SHIFT, NUM_WIT_BLOCKS, eval_mu_e_at_r_coef, eval_q8_q64,
    eval_q16_hi_q64,
};
use super::relation_sc::{
    UnifiedRelationProof, prove_unified_relation_sumcheck, unified_relation_canonical,
};
use crate::error::VerifyError;
use crate::ntt_ring::compute_u_ring_q64;
use crate::piop::{
    absorb_u64s, derive_deg3_challenges_q64, eval_deg3_rounds_claim_q64, verify_deg3_rounds_q64,
    verify_deg5_rounds_q64,
};
use crate::wire::{read_deg3_rounds, read_deg5_rounds, write_deg3_rounds, write_deg5_rounds};
use crate::{
    FALCON_BETA_SQ, FALCON_N, FALCON_Q, PrehashMode, check_bin1_2l_norm, lagrange_four_squares,
};

const MAGIC_FNDSA_FULL: [u8; 4] = *b"PGFF";
const WIRE_VERSION_FNDSA_FULL: u8 = 2;

/// Complete canonical wire proof for full `Peregrine-FNDSA` (exact compressed-encoding statement).
#[derive(Clone, Debug)]
pub struct FndsaFullProof {
    pub salts: FndsaSaltFrame,
    pub comm_w: KestrelCommitment,
    pub bin1_nonce: u16,
    pub y0: Vec<i64>,
    pub digit_split: DigitSplitProof,
    pub quartic_range: QuarticRangeProof,
    pub unified_relation: UnifiedRelationProof,
    pub pcs_proof: KestrelProof,
}

impl FndsaFullProof {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(72 * 1024);
        w.write_bytes(&MAGIC_FNDSA_FULL);
        w.write_u8(WIRE_VERSION_FNDSA_FULL);
        self.salts.write_to(&mut w);
        self.comm_w.root.write_to(&mut w);
        w.write_bytes(&self.bin1_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y0);

        write_deg3_rounds(&self.digit_split.rounds, &mut w);
        self.digit_split.v_a1_lo.write_to(&mut w);
        self.digit_split.v_a1_hi.write_to(&mut w);
        self.digit_split.v_a2_lo.write_to(&mut w);
        self.digit_split.v_a2_hi.write_to(&mut w);

        write_deg5_rounds(&self.quartic_range.rounds, &mut w);
        self.quartic_range.v_p0.write_to(&mut w);
        self.quartic_range.v_p1.write_to(&mut w);
        self.quartic_range.v_p2.write_to(&mut w);

        write_deg3_rounds(&self.unified_relation.rounds, &mut w);
        for f in &self.unified_relation.finals {
            f.write_to(&mut w);
        }

        self.pcs_proof.write_body(&mut w);
        w.into_bytes()
    }

    pub fn from_bytes(
        bytes: &[u8],
        n_sigs: usize,
        pcs_params: &KestrelParams,
    ) -> Result<Self, WireError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(4)? != MAGIC_FNDSA_FULL {
            return Err(WireError::InvalidTag(0));
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION_FNDSA_FULL {
            return Err(WireError::InvalidTag(ver));
        }
        let salts = FndsaSaltFrame::read_from(&mut r, n_sigs)?;
        let root = Q64SisNode::read_from(&mut r, pcs_params.commit_kappa())?;
        let comm_w = KestrelCommitment { root };
        let nb = r.read_bytes(2)?;
        let bin1_nonce = u16::from_le_bytes([nb[0], nb[1]]);
        let y0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let expected_rounds = n_sigs.trailing_zeros() as usize + 9;

        let digit_split = DigitSplitProof {
            rounds: read_deg3_rounds(&mut r, expected_rounds)?,
            v_a1_lo: Q64Ext::read_from(&mut r)?,
            v_a1_hi: Q64Ext::read_from(&mut r)?,
            v_a2_lo: Q64Ext::read_from(&mut r)?,
            v_a2_hi: Q64Ext::read_from(&mut r)?,
        };
        let quartic_range = QuarticRangeProof {
            rounds: read_deg5_rounds(&mut r, expected_rounds)?,
            v_p0: Q64Ext::read_from(&mut r)?,
            v_p1: Q64Ext::read_from(&mut r)?,
            v_p2: Q64Ext::read_from(&mut r)?,
        };
        let rel_rounds = read_deg3_rounds(&mut r, expected_rounds)?;
        let mut finals = [Q64Ext::ZERO; NUM_WIT_BLOCKS];
        for f in &mut finals {
            *f = Q64Ext::read_from(&mut r)?;
        }
        let unified_relation = UnifiedRelationProof {
            rounds: rel_rounds,
            finals,
        };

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
            digit_split,
            quartic_range,
            unified_relation,
            pcs_proof,
        })
    }
}

/// Build the 7-block compact `i16` witness `[S1 | K | E | sigma | a0 | a1 | a2]` in parallel,
/// performing fused native Falcon-512 verification + exact compressed-encoding digit decomposition.
fn build_fndsa_full_witness(
    n_sigs: usize,
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: &[[u64; FALCON_N]],
    s2_polys: &[[i16; FALCON_N]],
    targets: &[[i16; FALCON_N]],
) -> Result<Vec<i16>, VerifyError> {
    let m_sig = n_sigs * FALCON_N;
    let mut w = vec![0i16; NUM_WIT_BLOCKS * m_sig];
    let (s1_all, rest) = w.split_at_mut(m_sig);
    let (k_all, rest) = rest.split_at_mut(m_sig);
    let (e_all, rest) = rest.split_at_mut(m_sig);
    let (sg_all, rest) = rest.split_at_mut(m_sig);
    let (a0_all, rest) = rest.split_at_mut(m_sig);
    let (a1_all, a2_all) = rest.split_at_mut(m_sig);

    let nt = num_threads().min(n_sigs).max(1);
    let ch = n_sigs.div_ceil(nt);
    let mut errs = vec![false; nt];

    par_scope(|scope| {
        for (tid, (((((((s1_c, k_c), e_c), sg_c), a0_c), a1_c), a2_c), err_slot)) in s1_all
            .chunks_mut(ch * FALCON_N)
            .zip(k_all.chunks_mut(ch * FALCON_N))
            .zip(e_all.chunks_mut(ch * FALCON_N))
            .zip(sg_all.chunks_mut(ch * FALCON_N))
            .zip(a0_all.chunks_mut(ch * FALCON_N))
            .zip(a1_all.chunks_mut(ch * FALCON_N))
            .zip(a2_all.chunks_mut(ch * FALCON_N))
            .zip(errs.iter_mut())
            .enumerate()
        {
            let start = tid * ch;
            let cnt = s1_c.len() / FALCON_N;
            scope.spawn(move || {
                for loc in 0..cnt {
                    let i = start + loc;
                    let off = loc * FALCON_N;
                    let Some(rem_sq) = recover_s1_and_quotient_i16_ifma(
                        ntt_ifma,
                        &h_ntt_ifma[i],
                        &s2_polys[i],
                        &targets[i],
                        &mut s1_c[off..off + FALCON_N],
                        &mut k_c[off..off + FALCON_N],
                    ) else {
                        *err_slot = true;
                        return;
                    };
                    let norm_slack = lagrange_four_squares(rem_sq);
                    for c in 0..4 {
                        e_c[off + c] = norm_slack[c] as i16;
                    }
                    let mut bud_slack = [0i16; 4];
                    if !decompose_s2_fndsa_digits(
                        &s2_polys[i],
                        &mut sg_c[off..off + FALCON_N],
                        &mut a0_c[off..off + FALCON_N],
                        &mut a1_c[off..off + FALCON_N],
                        &mut a2_c[off..off + FALCON_N],
                        &mut bud_slack,
                    ) {
                        *err_slot = true;
                        return;
                    }
                    for c in 0..4 {
                        e_c[off + 4 + c] = bud_slack[c];
                    }
                }
            });
        }
    });

    if errs.into_iter().any(|e| e) {
        return Err(VerifyError::VerificationFailed(
            "peregrine-fndsa: native verification or encodability check failed",
        ));
    }
    Ok(w)
}

/// Full `Peregrine-FNDSA` aggregator proving the exact FN-DSA v1.2 compressed-encoding statement
/// over $\F_{q_{64}^2}$ + `kestrel-pcs`.
pub struct PeregrineFndsa {
    pub n_sigs: usize,
    pub log_n: usize,
    pub beta_0: u128,
    pub prehash_mode: PrehashMode,
    pub ntt_gl512: GlNttPlan,
    pub ntt_ifma512: IfmaNttPlan512,
    pub pcs: KestrelParams,
}

impl PeregrineFndsa {
    /// Setup choosing the smallest [`KestrelProfile`] meeting `>= 128`-bit PQ Core-SVP.
    pub fn setup_128bit_pq(seed: &[u8; 32], n_sigs: usize, tail_mode: TailMode) -> Self {
        for profile in [KestrelProfile::Profile160, KestrelProfile::Profile192] {
            let agg = Self::setup(seed, n_sigs, profile, tail_mode);
            let (pq, _) = agg.pcs.core_svp_bits();
            if pq >= 128.0 {
                return agg;
            }
        }
        Self::setup(seed, n_sigs, KestrelProfile::Profile192, tail_mode)
    }

    #[inline]
    pub fn with_prehash_mode(mut self, mode: PrehashMode) -> Self {
        self.prehash_mode = mode;
        self
    }

    /// Setup `PeregrineFndsa` for `n_sigs` canonical FN-DSA-512 signatures (power of 2 in `8..=2^25`).
    pub fn setup(
        seed: &[u8; 32],
        n_sigs: usize,
        profile: KestrelProfile,
        tail_mode: TailMode,
    ) -> Self {
        assert!(
            n_sigs.is_power_of_two() && (8..=(1usize << 25)).contains(&n_sigs),
            "PeregrineFndsa requires power-of-two n_sigs in 8..=2^25"
        );
        let log_n = n_sigs.trailing_zeros() as usize;
        let m_sig = n_sigs * FALCON_N;
        let m_active = NUM_WIT_BLOCKS * m_sig;
        let m_padded = 8 * m_sig;

        let per_sig_sq: f64 = (FALCON_BETA_SQ as f64)
            + (FNDSA_UNARY_BUDGET as f64)
            + (FALCON_N as f64) * (2_000.0 * 2_000.0 + 145.0);
        let beta_0 = ((n_sigs as f64) * per_sig_sq).sqrt().ceil() as u128;
        let beta_w = (32.0f64.sqrt() * (beta_0 as f64) * 1.25).ceil() as u128;

        let pcs = KestrelParams::setup_compact_with_active(
            seed,
            m_padded,
            profile,
            3,
            None,
            tail_mode,
            Some(beta_w),
            Some(m_active),
        );

        Self {
            n_sigs,
            log_n,
            beta_0,
            prehash_mode: PrehashMode::Shake256,
            ntt_gl512: GlNttPlan::new(FALCON_N),
            ntt_ifma512: IfmaNttPlan512::new(),
            pcs,
        }
    }

    pub fn params_digest(&self) -> [u8; 32] {
        let mut sh = Shake256::new();
        sh.absorb(b"PEREGRINE_FNDSA_FULL_V2:");
        sh.absorb(&[self.prehash_mode.tag()]);
        sh.absorb(&(self.n_sigs as u64).to_le_bytes());
        sh.absorb(&self.beta_0.to_le_bytes());
        sh.absorb(&FALCON_Q.to_le_bytes());
        sh.absorb(&FALCON_BETA_SQ.to_le_bytes());
        sh.absorb(&FNDSA_UNARY_BUDGET.to_le_bytes());
        sh.absorb(&self.pcs.params_digest());
        let mut out = [0u8; 32];
        sh.squeeze(&mut out);
        out
    }

    /// End-to-end `Peregrine-FNDSA` prover from raw canonical FN-DSA-512 bytes to serialized
    /// canonical wire proof bytes.
    pub fn prove_bytes<M: AsRef<[u8]> + Sync>(
        &self,
        pks: &[FndsaPublicKeyBytes],
        messages: &[M],
        sigs: &[FndsaSignatureBytes],
        salt_mode: FndsaSaltMode,
        cfg: &ProverConfig,
    ) -> Result<(Vec<u8>, FndsaProveProfile), VerifyError> {
        if pks.len() != self.n_sigs || messages.len() != self.n_sigs || sigs.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine-fndsa: input batch length mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            let t_all = Instant::now();
            let mut prof = FndsaProveProfile::default();
            let m_sig = self.n_sigs * FALCON_N;
            let m_active = NUM_WIT_BLOCKS * m_sig;
            let m_padded = 8 * m_sig;

            // 1–4. Bind domain + params, decode PKs/sigs, compute H2P + statement hash + IFMA NTTs.
            let mut tr = Transcript::new(b"peregrine_fndsa_full_v2");
            tr.absorb_bytes(b"pf_params_digest", &self.params_digest());
            let prep = prepare_fndsa_prover_inputs(
                pks,
                messages,
                sigs,
                salt_mode,
                self.prehash_mode,
                &self.ntt_ifma512,
                &mut tr,
                &mut prof,
            )?;

            // 5. Fused native verify + 7-block compact `i16` witness build.
            let t_wit = Instant::now();
            let w = build_fndsa_full_witness(
                self.n_sigs,
                &self.ntt_ifma512,
                &prep.h_ntt_ifma,
                &prep.s2_polys,
                &prep.targets,
            )?;
            drop(prep.s2_polys);
            prof.witness_ms = t_wit.elapsed().as_secs_f64() * 1e3;

            // 6. Kestrel commit on `7 * m_sig` active scalars inside `8 * m_sig` hypercube.
            let t_cm = Instant::now();
            let st_w = commit_i16(&self.pcs, &w, cfg);
            prof.commit_ms = t_cm.elapsed().as_secs_f64() * 1e3;
            st_w.commitment.root.absorb_into(b"comm_w", &mut tr);

            // 7. Bin1^(2) 7-block integer norm reset.
            let t_b1 = Instant::now();
            let (proj, y0, z_blocks) = Bin1Proj2Level::sample_and_apply_resampled_i16_with_z(
                &mut tr,
                b"pf_bin1",
                &w,
                m_active,
                m_padded,
                self.beta_0,
            );
            tr.absorb_bytes(b"pf_b1_nonce", &proj.nonce.to_le_bytes());
            absorb_kn_y(b"pf_b1_y0", &y0, &mut tr);
            prof.bin1_ms = t_b1.elapsed().as_secs_f64() * 1e3;

            // 8. Upper-digit factorization sumcheck (`Q16_lo(P_Z) * Q16_hi(P_Z) = 0`).
            let tau = challenge_q64_ext_vec(&mut tr, b"pf_tau", self.log_n + 9);
            let gamma_s1 = challenge_q64_ext(&mut tr, b"pf_gs1");
            let t_ds = Instant::now();
            let (digit_split, r1_lsb) = prove_digit_split_sumcheck(
                self.n_sigs,
                &w[5 * m_sig..6 * m_sig],
                &w[6 * m_sig..7 * m_sig],
                &tau,
                gamma_s1,
                &mut tr,
            );
            prof.digit_split_ms = t_ds.elapsed().as_secs_f64() * 1e3;
            absorb_u64s(
                &mut tr,
                b"pf_s1_fin",
                &[
                    digit_split.v_a1_lo.c0,
                    digit_split.v_a1_lo.c1,
                    digit_split.v_a1_hi.c0,
                    digit_split.v_a1_hi.c1,
                    digit_split.v_a2_lo.c0,
                    digit_split.v_a2_lo.c1,
                    digit_split.v_a2_hi.c0,
                    digit_split.v_a2_hi.c1,
                ],
            );

            // 9. Quartic digit-range sumcheck (`Q8(P_{a0}) = 0` + `Q16_{lo,hi}(P_{a1,a2})` links).
            let g2 = challenge_q64_ext_array::<5>(&mut tr, b"pf_gs2");
            let init_s2 = g2[1]
                .mul(digit_split.v_a1_lo)
                .add(g2[2].mul(digit_split.v_a1_hi))
                .add(g2[3].mul(digit_split.v_a2_lo))
                .add(g2[4].mul(digit_split.v_a2_hi));
            let t_qr = Instant::now();
            let (quartic_range, r2_lsb) = prove_quartic_range_sumcheck(
                self.n_sigs,
                &w[4 * m_sig..5 * m_sig],
                &w[5 * m_sig..6 * m_sig],
                &w[6 * m_sig..7 * m_sig],
                &r1_lsb,
                &g2,
                init_s2,
                &mut tr,
            );
            prof.quartic_range_ms = t_qr.elapsed().as_secs_f64() * 1e3;
            absorb_u64s(
                &mut tr,
                b"pf_s2_fin",
                &[
                    quartic_range.v_p0.c0,
                    quartic_range.v_p0.c1,
                    quartic_range.v_p1.c0,
                    quartic_range.v_p1.c1,
                    quartic_range.v_p2.c0,
                    quartic_range.v_p2.c1,
                ],
            );

            // 10. Unified 7-block relation + deferred `Bin1^(2)` sumcheck.
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"pf_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"pf_arcoef", 9);
            let eta_bin1 = challenge_q64_ext_array::<BIN1_OUT>(&mut tr, b"pf_eta");
            let deltas = challenge_q64_ext_array::<4>(&mut tr, b"pf_deltas");
            let gamma_bud = challenge_q64_ext(&mut tr, b"pf_gbud");
            let gamma_ring = challenge_q64_ext(&mut tr, b"pf_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"pf_gbin1");

            let eq_rcoef = build_eq_table_512(&alpha_rcoef);
            prof.h_tilde_ms = 0.0;

            let t_rel = Instant::now();
            let (unified_relation, r3_lsb) = prove_unified_relation_sumcheck(
                self.n_sigs,
                &w,
                &self.ntt_ifma512,
                prep.h_ntt_ifma,
                prep.targets,
                &r2_lsb,
                &alpha_rsig,
                gamma_ring,
                &eq_rcoef,
                &deltas,
                gamma_bud,
                &proj,
                &z_blocks,
                &eta_bin1,
                gamma_bin1,
                &mut tr,
            );
            prof.relation_sc_ms = t_rel.elapsed().as_secs_f64() * 1e3;

            // 11. Fold 7 block evaluations into ONE Kestrel PCS opening (`8 * m_sig`, block 7 = 0).
            let t_op = Instant::now();
            let mut fin_u64 = [0u64; NUM_WIT_BLOCKS * 2];
            for q in 0..NUM_WIT_BLOCKS {
                fin_u64[2 * q] = unified_relation.finals[q].c0;
                fin_u64[2 * q + 1] = unified_relation.finals[q].c1;
            }
            absorb_u64s(&mut tr, b"pf_s3_fin", &fin_u64);
            let r_oct = challenge_q64_ext_vec(&mut tr, b"pf_roct", 3);
            let eq_oct = build_eq_table_q64_lsb(&r_oct);
            let mut claim_w = Q64ExtAcc::ZERO;
            for q in 0..NUM_WIT_BLOCKS {
                claim_w.add_mul(eq_oct[q], unified_relation.finals[q]);
            }
            let mut r_full = r3_lsb;
            r_full.extend_from_slice(&r_oct);
            let bridge_seed = tr.challenge_seed(b"pf_pcs_seed");
            let pcs_proof = open_i16_with_seed(
                &self.pcs,
                &st_w,
                &w,
                &r_full,
                claim_w.finalize(),
                &bridge_seed,
                cfg,
            );
            prof.pcs_open_ms = t_op.elapsed().as_secs_f64() * 1e3;

            // 12. Canonical wire serialization (INCLUDED in total prover time).
            let t_enc = Instant::now();
            let proof = FndsaFullProof {
                salts: prep.salts,
                comm_w: st_w.commitment,
                bin1_nonce: proj.nonce,
                y0,
                digit_split,
                quartic_range,
                unified_relation,
                pcs_proof,
            };
            let bytes = proof.to_bytes();
            prof.encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
            prof.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

            Ok((bytes, prof))
        })
    }

    /// End-to-end `Peregrine-FNDSA` verifier from raw canonical FN-DSA-512 bytes + serialized
    /// proof bytes (using zero-allocation fused `HashToPoint` + public-key contraction).
    pub fn verify_bytes<M: AsRef<[u8]> + Sync>(
        &self,
        pks: &[FndsaPublicKeyBytes],
        messages: &[M],
        proof_bytes: &[u8],
        cfg: &ProverConfig,
    ) -> Result<FndsaVerifyProfile, VerifyError> {
        if pks.len() != self.n_sigs || messages.len() != self.n_sigs {
            return Err(VerifyError::VerificationFailed(
                "peregrine-fndsa: verifier input length mismatch",
            ));
        }

        talon_math::config::with_threads(cfg.threads, || {
            let t_all = Instant::now();
            let mut prof = FndsaVerifyProfile::default();
            let bitmask = vec![true; self.n_sigs];
            let m_sig = self.n_sigs * FALCON_N;
            let m_active = NUM_WIT_BLOCKS * m_sig;
            let m_padded = 8 * m_sig;

            // 1. Canonical wire deserialization (INCLUDED in total verifier time).
            let t_dec = Instant::now();
            let proof = FndsaFullProof::from_bytes(proof_bytes, self.n_sigs, &self.pcs)?;
            if proof.y0.len() != BIN1_OUT
                || proof.digit_split.rounds.len() != self.log_n + 9
                || proof.quartic_range.rounds.len() != self.log_n + 9
                || proof.unified_relation.rounds.len() != self.log_n + 9
                || !digit_split_canonical(&proof.digit_split)
                || !quartic_range_canonical(&proof.quartic_range)
                || !unified_relation_canonical(&proof.unified_relation)
            {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: proof shape or canonicality mismatch",
                ));
            }
            if proof.comm_w.root.kappa() != self.pcs.commit_kappa()
                || !proof.comm_w.root.is_canonical()
            {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: commitment rank or canonicality mismatch",
                ));
            }
            prof.decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            // 2. Hash verifying keys (`hpk = SHAKE256(pk, 64)`).
            let t_hpk = Instant::now();
            let hpks = hash_verifying_keys_batch(pks);
            prof.h2p_and_pk_ms = t_hpk.elapsed().as_secs_f64() * 1e3;

            // 3. Reconstruct statement transcript.
            let t_stmt = Instant::now();
            let mut tr = Transcript::new(b"peregrine_fndsa_full_v2");
            tr.absorb_bytes(b"pf_params_digest", &self.params_digest());
            absorb_fndsa_statement(
                &mut tr,
                &hpks,
                &proof.salts,
                messages,
                &bitmask,
                self.prehash_mode,
            )?;
            proof.comm_w.root.absorb_into(b"comm_w", &mut tr);
            prof.stmt_hash_ms = t_stmt.elapsed().as_secs_f64() * 1e3;

            // 4. Bin1^(2) + digit-split + quartic-range sumcheck verification.
            let t_piop = Instant::now();
            let seed1 = tr.challenge_seed(b"pf_bin1");
            let seed2 = tr.challenge_seed(b"pf_bin1");
            let proj = Bin1Proj2Level::try_from_seed_and_nonce(
                seed1,
                seed2,
                proof.bin1_nonce,
                m_active,
                m_padded,
            )
            .ok_or(VerifyError::VerificationFailed(
                "peregrine-fndsa: Bin1^(2) nonce exceeds BIN1_MAX_NONCE",
            ))?;
            tr.absorb_bytes(b"pf_b1_nonce", &proof.bin1_nonce.to_le_bytes());
            absorb_kn_y(b"pf_b1_y0", &proof.y0, &mut tr);
            check_bin1_2l_norm(&proof.y0, self.beta_0)?;

            // Upper-digit factorization verify.
            let tau = challenge_q64_ext_vec(&mut tr, b"pf_tau", self.log_n + 9);
            let gamma_s1 = challenge_q64_ext(&mut tr, b"pf_gs1");
            let (mut r1_lsb, fin_s1) =
                verify_deg3_rounds_q64(&proof.digit_split.rounds, Q64Ext::ZERO, &mut tr, b"pf_s1");
            r1_lsb.reverse();
            let eq_tau_r1 = eval_eq_q64_lsb(&tau, &r1_lsb);
            let exp_s1 = eq_tau_r1.mul(
                proof
                    .digit_split
                    .v_a1_lo
                    .mul(proof.digit_split.v_a1_hi)
                    .add(gamma_s1.mul(proof.digit_split.v_a2_lo.mul(proof.digit_split.v_a2_hi))),
            );
            if exp_s1 != fin_s1 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: digit-split sumcheck final mismatch",
                ));
            }
            absorb_u64s(
                &mut tr,
                b"pf_s1_fin",
                &[
                    proof.digit_split.v_a1_lo.c0,
                    proof.digit_split.v_a1_lo.c1,
                    proof.digit_split.v_a1_hi.c0,
                    proof.digit_split.v_a1_hi.c1,
                    proof.digit_split.v_a2_lo.c0,
                    proof.digit_split.v_a2_lo.c1,
                    proof.digit_split.v_a2_hi.c0,
                    proof.digit_split.v_a2_hi.c1,
                ],
            );

            // Quartic digit-range verify.
            let g2 = challenge_q64_ext_array::<5>(&mut tr, b"pf_gs2");
            let init_s2 = g2[1]
                .mul(proof.digit_split.v_a1_lo)
                .add(g2[2].mul(proof.digit_split.v_a1_hi))
                .add(g2[3].mul(proof.digit_split.v_a2_lo))
                .add(g2[4].mul(proof.digit_split.v_a2_hi));
            let (mut r2_lsb, fin_s2) =
                verify_deg5_rounds_q64(&proof.quartic_range.rounds, init_s2, &mut tr, b"pf_s2");
            r2_lsb.reverse();
            let eq_r1_r2 = eval_eq_q64_lsb(&r1_lsb, &r2_lsb);
            let exp_s2 = eq_r1_r2.mul(
                g2[0]
                    .mul(eval_q8_q64(proof.quartic_range.v_p0))
                    .add(g2[1].mul(eval_q8_q64(proof.quartic_range.v_p1)))
                    .add(g2[2].mul(eval_q16_hi_q64(proof.quartic_range.v_p1)))
                    .add(g2[3].mul(eval_q8_q64(proof.quartic_range.v_p2)))
                    .add(g2[4].mul(eval_q16_hi_q64(proof.quartic_range.v_p2))),
            );
            if exp_s2 != fin_s2 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: quartic-range sumcheck final mismatch",
                ));
            }
            absorb_u64s(
                &mut tr,
                b"pf_s2_fin",
                &[
                    proof.quartic_range.v_p0.c0,
                    proof.quartic_range.v_p0.c1,
                    proof.quartic_range.v_p1.c0,
                    proof.quartic_range.v_p1.c1,
                    proof.quartic_range.v_p2.c0,
                    proof.quartic_range.v_p2.c1,
                ],
            );

            // Unified relation challenges + deferred round-challenge extraction.
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"pf_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"pf_arcoef", 9);
            let eta_bin1 = challenge_q64_ext_array::<BIN1_OUT>(&mut tr, b"pf_eta");
            let deltas = challenge_q64_ext_array::<4>(&mut tr, b"pf_deltas");
            let gamma_bud = challenge_q64_ext(&mut tr, b"pf_gbud");
            let gamma_ring = challenge_q64_ext(&mut tr, b"pf_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"pf_gbin1");

            let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            let eq_rcoef = build_eq_table_512(&alpha_rcoef);
            let ch3_msb =
                derive_deg3_challenges_q64(&proof.unified_relation.rounds, &mut tr, b"pf_s3");
            let mut r3_lsb = ch3_msb.clone();
            r3_lsb.reverse();
            let r3_coef = &r3_lsb[..9];
            let r3_sig = &r3_lsb[9..];
            let eq_r3_coef = build_eq_table_512(r3_coef);
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r3_coef);
            let eq_r3_sig = build_eq_table_q64_lsb(r3_sig);
            prof.piop_ver_ms = t_piop.elapsed().as_secs_f64() * 1e3;

            // 5. Single-pass fused `HashToPoint` + canonical PK unpack & contraction.
            let t_fused = Instant::now();
            let (ring_rhs_val, v_wring) = stream_fndsa_verifier_h2p_and_pk_dot(
                pks,
                &hpks,
                &proof.salts,
                messages,
                &eq_rcoef,
                &eq_rsig,
                &u_ring,
                &eq_r3_sig,
                true,
            )?;
            drop(hpks);
            prof.h2p_and_pk_ms += t_fused.elapsed().as_secs_f64() * 1e3;

            // 6. Final unified-relation & 7-block Bin1^(2) check.
            let t_fin = Instant::now();
            let range_rhs = deltas[0]
                .mul(proof.quartic_range.v_p0)
                .add(deltas[1].mul(proof.quartic_range.v_p1))
                .add(deltas[2].mul(proof.quartic_range.v_p2))
                .add(deltas[3]);
            let norm_bud_rhs = Q64Ext::from_base(FALCON_BETA_SQ)
                .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(BUDGET_SHIFTED_RHS))));
            let mut bin1_rhs = Q64ExtAcc::ZERO;
            for k in 0..BIN1_OUT {
                bin1_rhs.add_scaled_i64(eta_bin1[k], proof.y0[k]);
            }
            let init_s3 = range_rhs
                .add(norm_bud_rhs)
                .add(gamma_ring.mul(ring_rhs_val))
                .add(gamma_bin1.mul(bin1_rhs.finalize()));
            let fin_s3 =
                eval_deg3_rounds_claim_q64(&proof.unified_relation.rounds, &ch3_msb, init_s3);
            let [fs1, fk, fe, fsg, fa0, fa1, fa2] = proof.unified_relation.finals;
            let eq_r2_r3 = eval_eq_q64_lsb(&r2_lsb, &r3_lsb);
            let en_at_r3 = eval_eq_q64_lsb(&r2_lsb[9..], r3_sig);
            let es_at_r3 = eval_eq_q64_lsb(&alpha_rsig, r3_sig);
            let ec_at_r3 = eval_eq_q64_lsb(&alpha_rcoef, r3_coef);
            let mu_e_at_r3 = eval_mu_e_at_r_coef(r3_coef, gamma_bud);

            let m_fin = fa0
                .add(fa1.scale_base(8))
                .add(fa2.scale_base(128))
                .add(Q64Ext::from_base(M_CONST_SHIFT));

            let term_range = eq_r2_r3.mul(
                deltas[0]
                    .mul(fa0.mul(fa0.add(Q64Ext::ONE)))
                    .add(deltas[1].mul(fa1.mul(fa1.add(Q64Ext::ONE))))
                    .add(deltas[2].mul(fa2.mul(fa2.add(Q64Ext::ONE))))
                    .add(deltas[3].mul(fsg.mul(fsg))),
            );
            let term_nb = en_at_r3.mul(
                fs1.mul(fs1)
                    .add(m_fin.mul(m_fin))
                    .add(gamma_bud.mul(fa2))
                    .add(mu_e_at_r3.mul(fe.mul(fe))),
            );
            let term_ring = gamma_ring.mul(
                es_at_r3
                    .mul(ec_at_r3)
                    .mul(fs1.sub(fk.scale_base(FALCON_Q as u64)))
                    .add(v_wring.mul(fsg.mul(m_fin))),
            );
            let bin1_inner = proj.eval_transpose_weighted_k_blocks_q64(
                &eta_bin1,
                &r3_lsb,
                &proof.unified_relation.finals,
            );
            let term_bin1 = gamma_bin1.mul(bin1_inner);

            let exp_s3 = term_range.add(term_nb).add(term_ring).add(term_bin1);
            if exp_s3 != fin_s3 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: unified-relation sumcheck final mismatch",
                ));
            }

            let mut fin_u64 = [0u64; NUM_WIT_BLOCKS * 2];
            for q in 0..NUM_WIT_BLOCKS {
                fin_u64[2 * q] = proof.unified_relation.finals[q].c0;
                fin_u64[2 * q + 1] = proof.unified_relation.finals[q].c1;
            }
            absorb_u64s(&mut tr, b"pf_s3_fin", &fin_u64);
            let r_oct = challenge_q64_ext_vec(&mut tr, b"pf_roct", 3);
            let eq_oct = build_eq_table_q64_lsb(&r_oct);
            let mut claim_w = Q64ExtAcc::ZERO;
            for q in 0..NUM_WIT_BLOCKS {
                claim_w.add_mul(eq_oct[q], proof.unified_relation.finals[q]);
            }
            let mut r_full = r3_lsb;
            r_full.extend_from_slice(&r_oct);
            let bridge_seed = tr.challenge_seed(b"pf_pcs_seed");
            prof.piop_ver_ms += t_fin.elapsed().as_secs_f64() * 1e3;

            // 7. Kestrel PCS verification.
            let t_pcs = Instant::now();
            verify_with_seed(
                &self.pcs,
                &proof.comm_w,
                &r_full,
                claim_w.finalize(),
                &proof.pcs_proof,
                &bridge_seed,
                cfg,
            )
            .map_err(|_| {
                VerifyError::VerificationFailed("peregrine-fndsa: Kestrel PCS verify failed")
            })?;
            prof.pcs_ver_ms = t_pcs.elapsed().as_secs_f64() * 1e3;
            prof.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

            Ok(prof)
        })
    }
}
