//! # `peregrine`
//!
//! **Peregrine**: Single-field $\F_{q_{64}^2}$ Falcon-512 post-quantum signature aggregation
//! backed directly by formally extracted [`kestrel_pcs`].
//!
//! Eliminates both $\F_{12289^{10}}$ and 2-prime CRT via exact integer Falcon quotients
//! $k_i = (s_{1,i} + h_i \star_{512} s_{2,i} - c_i) / 12289 \in \Z\[X\]/(X^{512}+1)$ and
//! Lean-verified 2-level $\mathrm{Bin}_1^{(2)}$ norm extraction (`< 6×` slack, zero wrap-around mod $q_{64}$).
//!
//! Supports two verifier models sharing byte-identical `kestrel-pcs` commitments:
//! - **Streaming-PK mode** ([`Peregrine::aggregate_streaming`] / [`Peregrine::verify_streaming`]
//!   and compact `i16` [`Peregrine::aggregate_streaming_i16`] / [`Peregrine::verify_streaming_i16`]):
//!   per-record distinct public keys & common or per-record targets, zero epoch registry.
//! - **Epoch-registry mode** ([`EpochRegistry`] + [`Peregrine::aggregate_epoch`] / [`Peregrine::verify_epoch`]):
//!   precommitted validator set via `kestrel-pcs` Split-Root opening (zero raw public keys on verifier).

#![forbid(unsafe_code)]

mod epoch;
pub mod error;
pub mod ntt_ring;
pub mod piop;
mod statement;
mod streaming;
#[cfg(test)]
mod tests;
pub mod wire;

use kestrel_pcs::{
    KestrelCommitment, KestrelHalfState, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode,
    TailMode, linf_norm_i64,
};
use talon_math::config::{num_threads, par_scope};
use talon_math::field::goldilocks::GlNttPlan;
use talon_math::field::q64::{Q64_P, Q64Ext, SumcheckRoundDeg2Q64};
use talon_math::projections::bin1::BIN1_2L_NORM_SQ_NUM;
use talon_math::projections::kane_nelson::checked_l2_norm_sq_i64;
use talon_math::ring::ntt::NttPlan;
use talon_math::transcript::Shake256;

pub use error::VerifyError;
use ntt_ring::{
    compute_falcon_quotient_gl, compute_h_tilde_from_hat, precompute_eq_coef_limbs_hat,
};
use piop::UnifiedSumcheckProofQ64;

pub const FALCON_N: usize = 512;
pub const FALCON_Q: i64 = 12289;
pub const FALCON_BETA_SQ: u64 = 34_034_726;

/// Exact deterministic Lagrange four-squares decomposition: `a^2 + b^2 + c^2 + d^2 == n`.
pub fn lagrange_four_squares(n: u64) -> [i64; 4] {
    if n == 0 {
        return [0, 0, 0, 0];
    }
    let isqrt = |x: u64| -> u64 {
        let mut r = (x as f64).sqrt() as u64;
        while (r + 1) * (r + 1) <= x {
            r += 1;
        }
        while r * r > x {
            r -= 1;
        }
        r
    };
    fn sum_of_two_squares(m: u64) -> Option<(u64, u64)> {
        if m == 0 {
            return Some((0, 0));
        }
        let mut t = m;
        while t & 3 == 0 {
            t >>= 2;
        }
        if t & 3 == 3 {
            return None;
        }
        let mut lo = 0u64;
        let mut hi = (m as f64).sqrt() as u64;
        while (hi + 1) * (hi + 1) <= m {
            hi += 1;
        }
        while lo <= hi {
            let s = lo * lo + hi * hi;
            if s == m {
                return Some((hi, lo));
            } else if s < m {
                lo += 1;
            } else {
                hi -= 1;
            }
        }
        None
    }

    let max_a = isqrt(n);
    for a in (0..=max_a).rev() {
        let rem1 = n - a * a;
        if let Some((c, d)) = sum_of_two_squares(rem1) {
            return [a as i64, 0, c as i64, d as i64];
        }
        let max_b = isqrt(rem1).min(a);
        for b in (0..=max_b).rev() {
            let rem2 = rem1 - b * b;
            if let Some((c, d)) = sum_of_two_squares(rem2) {
                return [a as i64, b as i64, c as i64, d as i64];
            }
        }
    }
    unreachable!("Lagrange's four-square theorem holds for all n >= 0")
}

#[derive(Clone, Debug)]
pub struct FalconRecord {
    pub pk_h: [i64; FALCON_N],
    pub target_c: [i64; FALCON_N],
}

#[derive(Clone, Debug)]
pub struct FalconSignature {
    pub s1: [i64; FALCON_N],
    pub s2: [i64; FALCON_N],
}

impl FalconSignature {
    pub fn verify_native(&self, rec: &FalconRecord, ntt12289: &NttPlan) -> bool {
        let mut sq = 0i128;
        for j in 0..FALCON_N {
            let a = self.s1[j] as i128;
            let b = self.s2[j] as i128;
            sq += a * a + b * b;
            if sq > FALCON_BETA_SQ as i128 {
                return false;
            }
        }
        let h_i32: Vec<i32> = rec.pk_h.iter().map(|&x| x as i32).collect();
        let s2_i32: Vec<i32> = self.s2.iter().map(|&x| x as i32).collect();
        let prod = ntt12289.negacyclic_mul(&h_i32, &s2_i32);
        for j in 0..FALCON_N {
            let lhs = (self.s1[j] + prod[j] as i64 - rec.target_c[j]).rem_euclid(FALCON_Q);
            if lhs != 0 {
                return false;
            }
        }
        true
    }
}

#[inline]
pub(crate) fn is_canon_q64_ext(x: Q64Ext) -> bool {
    x.c0 < Q64_P && x.c1 < Q64_P
}

pub(crate) fn check_unified_sc_canonical(sc: &UnifiedSumcheckProofQ64) -> bool {
    is_canon_q64_ext(sc.final_s1)
        && is_canon_q64_ext(sc.final_s2)
        && is_canon_q64_ext(sc.final_k)
        && is_canon_q64_ext(sc.final_e)
        && sc
            .rounds
            .iter()
            .all(|rd| is_canon_q64_ext(rd.g0) && is_canon_q64_ext(rd.g2) && is_canon_q64_ext(rd.g3))
}

pub(crate) fn check_bin1_2l_norm(y: &[i64], beta: u128) -> Result<(), VerifyError> {
    let max_sq = beta
        .checked_mul(beta)
        .and_then(|b2| b2.checked_mul(BIN1_2L_NORM_SQ_NUM))
        .ok_or(VerifyError::VerificationFailed(
            "peregrine: Bin1^(2) norm bound overflow",
        ))?;
    let linf = linf_norm_i64(y) as u128;
    if linf.checked_mul(linf).is_none_or(|l2| l2 > max_sq) {
        return Err(VerifyError::VerificationFailed(
            "peregrine: Bin1^(2) L_inf norm bound exceeded",
        ));
    }
    let norm_sq = checked_l2_norm_sq_i64(y).ok_or(VerifyError::VerificationFailed(
        "peregrine: Bin1^(2) norm sum overflow",
    ))?;
    if norm_sq > max_sq {
        return Err(VerifyError::VerificationFailed(
            "peregrine: Bin1^(2) norm bound exceeded",
        ));
    }
    Ok(())
}

/// 9-round degree-2 offload batching proof aligning `W_sig(r_sig, ·)` and `H(r_sig, ·)`
/// at a single shared 9-bit point `r_b` (`288 + 32 = 320` wire bytes).
#[derive(Clone, Debug)]
pub struct OffloadBatchProofQ64 {
    pub rounds: Vec<SumcheckRoundDeg2Q64>,
    pub final_w: Q64Ext,
    pub final_h: Q64Ext,
}

/// Streaming targets for [`Peregrine::aggregate_streaming_i16`] / [`Peregrine::verify_streaming_i16`]:
/// either one shared target polynomial (`Common`, parity with Aerie `--common-salt`) or one distinct
/// target polynomial per record (`PerRecord`). All entries are centered in `[-6144, 6144]`.
#[derive(Clone, Copy)]
pub enum StreamingTargets<'a> {
    Common(&'a [i16; FALCON_N]),
    PerRecord(&'a [[i16; FALCON_N]]),
}

/// Complete Streaming-PK Peregrine v5 proof (exact Aerie verifier model: distinct PKs & targets,
/// zero epoch registry, formally extracted `kestrel-pcs` opening).
#[derive(Clone, Debug)]
pub struct StreamingProof {
    pub comm_w: KestrelCommitment,
    pub bin1_nonce: u16,
    pub y0: Vec<i64>,
    pub sc_unified: UnifiedSumcheckProofQ64,
    pub pcs_proof: KestrelProof,
}

/// Complete Epoch-mode Peregrine v5 proof (zero raw PKs on verifier, `O(log N)` split-root opening).
#[derive(Clone, Debug)]
pub struct EpochProof {
    pub u_w: Q64SisNode,
    pub bin1_nonce: u16,
    pub y0: Vec<i64>,
    pub sc_unified: UnifiedSumcheckProofQ64,
    pub v_htilde: Q64Ext,
    pub sc_offload: OffloadBatchProofQ64,
    pub pcs_proof: KestrelProof,
}

/// Precomputed once-per-epoch validator public-key registry for `Peregrine`.
pub struct EpochRegistry {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub right_state: KestrelHalfState,
    pub h_centered: Vec<i64>,
    pub h_ntt_gl: Vec<[u64; FALCON_N]>,
}

/// Compact verifier-only epoch view (`epoch_pk_digest` + `Q64SisNode` `u_h` — ZERO raw public keys!).
#[derive(Clone, Debug)]
pub struct EpochVerifierKey {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub u_h: Q64SisNode,
}

/// Per-phase wall-clock breakdown for `Peregrine` proving (`--profile`).
#[derive(Clone, Debug, Default)]
pub struct PeregrineProfile {
    pub h_ntt_ms: f64,
    pub witness_ms: f64,
    pub commit_ms: f64,
    pub stmt_hash_ms: f64,
    pub bin1_ms: f64,
    pub h_tilde_ms: f64,
    pub piop_sc_ms: f64,
    pub offload_ms: f64,
    pub pcs_open_ms: f64,
}
pub struct Peregrine {
    pub n_sigs: usize,
    pub log_n: usize,
    pub beta_0: u128,
    pub ntt_gl512: GlNttPlan,
    pub pcs_streaming: KestrelParams,
    pub pcs_epoch: KestrelParams,
}

impl Peregrine {
    /// Setup `Peregrine` choosing the smallest [`KestrelProfile`] meeting `>= 128`-bit PQ Core-SVP
    /// for BOTH Streaming and Epoch modes.
    pub fn setup_128bit_pq(seed: &[u8; 32], n_sigs: usize, tail_mode: TailMode) -> Self {
        for profile in [KestrelProfile::Profile160, KestrelProfile::Profile192] {
            let agg = Self::setup(seed, n_sigs, profile, tail_mode);
            let (pq_s, _) = agg.pcs_streaming.core_svp_bits();
            let (pq_e, _) = agg.pcs_epoch.core_svp_bits();
            if pq_s >= 128.0 && pq_e >= 128.0 {
                return agg;
            }
        }
        Self::setup(seed, n_sigs, KestrelProfile::Profile192, tail_mode)
    }

    /// Setup `Peregrine` for `n_sigs` Falcon-512 signatures (power of 2, `>= 4`)
    /// with chosen [`KestrelProfile`] and [`TailMode`] (`Ultra`, `Compact32`, `Compact36`, `Q64`).
    pub fn setup(
        seed: &[u8; 32],
        n_sigs: usize,
        profile: KestrelProfile,
        tail_mode: TailMode,
    ) -> Self {
        assert!(
            n_sigs.is_power_of_two() && (4..=(1usize << 25)).contains(&n_sigs),
            "Peregrine requires power-of-two n_sigs in 4..=2^25 (zero mod-Q64 wraparound)"
        );
        let log_n = n_sigs.trailing_zeros() as usize;
        let m_w = 4 * n_sigs * FALCON_N;
        let m_epoch = 2 * m_w;
        // Honest L2 norm headroom for `[S1 | S2 | K | E]`:
        // `||S1||^2 + ||S2||^2 + ||E||^2 = N * 34_034_726`, `||K||^2 <= N * 512 * 1800^2`.
        // Even with `< 6x` Bin1^(2) slack, `(6 * beta_0)^2 < q_64 / 2` for all `N <= 2^25`.
        let per_sig_sq: f64 = (FALCON_BETA_SQ as f64) + (FALCON_N as f64) * 2_000.0 * 2_000.0;
        let beta_0 = ((n_sigs as f64) * per_sig_sq).sqrt().ceil() as u128;

        // Exact Stage-0 folded-witness bounds `beta_w` for Streaming (`[S1|S2|K|E]`) and Epoch (`[W | H]`),
        // letting Stage-0 `A_0` auto-size `kappa_a_mat` cleanly for >= 128b PQ without 2x witness bloat!
        let beta_w_streaming = (32.0f64.sqrt() * (beta_0 as f64) * 1.25).ceil() as u128;
        let h_norm_sq = (n_sigs * FALCON_N) as f64 * (12_289.0 * 12_289.0 / 12.0) * 1.15;
        let epoch_w_norm = ((beta_0 as f64) * (beta_0 as f64) + h_norm_sq).sqrt();
        let beta_w_epoch = (32.0f64.sqrt() * epoch_w_norm * 1.25).ceil() as u128;

        // Stage-0 `ell_w = 3` covers folded Falcon quotients `|k_i[j]| <= 12000` (`|z_0| < 2^23`),
        // with direct linear `Bin1Proj256` `y_w` on `G_w(w_hat)` preventing gadget-reconstruction blowup.
        let pcs_streaming = KestrelParams::setup_with_tail_mode_and_beta_w(
            seed,
            m_w,
            profile,
            3,
            None,
            tail_mode,
            Some(beta_w_streaming),
        );
        let pcs_epoch = KestrelParams::setup_with_tail_mode_and_active(
            seed,
            m_epoch,
            profile,
            3,
            None,
            tail_mode,
            Some(beta_w_epoch),
            Some(5 * n_sigs * FALCON_N),
        );

        Self {
            n_sigs,
            log_n,
            beta_0,
            ntt_gl512: GlNttPlan::new(FALCON_N),
            pcs_streaming,
            pcs_epoch,
        }
    }

    /// Deterministic 32-byte SHAKE256 digest binding all Peregrine + Kestrel public parameters (MED-1).
    pub fn params_digest(&self, is_epoch: bool) -> [u8; 32] {
        let mut sh = Shake256::new();
        sh.absorb(b"PEREGRINE_V5_PARAMS_V2:");
        sh.absorb(&[u8::from(is_epoch)]);
        sh.absorb(&(self.n_sigs as u64).to_le_bytes());
        sh.absorb(&self.beta_0.to_le_bytes());
        sh.absorb(&FALCON_Q.to_le_bytes());
        sh.absorb(&FALCON_BETA_SQ.to_le_bytes());
        let pcs = if is_epoch {
            &self.pcs_epoch
        } else {
            &self.pcs_streaming
        };
        sh.absorb(&pcs.params_digest());
        let mut out = [0u8; 32];
        sh.squeeze(&mut out);
        out
    }

    /// Build witness `[S1 | S2 | K | E]` (`4 * n_sigs * 512` ints) in parallel.
    fn build_witness_vec(
        &self,
        h_ntt_gl: &[[u64; FALCON_N]],
        targets_centered: &[[i64; FALCON_N]],
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
    ) -> Result<Vec<i64>, VerifyError> {
        let m_sig = self.n_sigs * FALCON_N;
        let mut w = vec![0i64; 4 * m_sig];
        let (s1_all, rest) = w.split_at_mut(m_sig);
        let (s2_all, rest) = rest.split_at_mut(m_sig);
        let (k_all, e_all) = rest.split_at_mut(m_sig);

        let nt = num_threads().min(self.n_sigs).max(1);
        let ch = self.n_sigs.div_ceil(nt);
        let mut errs = vec![false; nt];
        let ntt = &self.ntt_gl512;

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
                        if !bitmask[i] {
                            continue;
                        }
                        let Some(sig) = &sigs[i] else {
                            *err_slot = true;
                            return;
                        };
                        let mut sq = 0i128;
                        for j in 0..FALCON_N {
                            let a = sig.s1[j] as i128;
                            let b = sig.s2[j] as i128;
                            sq += a * a + b * b;
                            if sq > FALCON_BETA_SQ as i128 {
                                *err_slot = true;
                                return;
                            }
                        }
                        let slack = lagrange_four_squares(FALCON_BETA_SQ - (sq as u64));
                        let Some(k_poly) = compute_falcon_quotient_gl(
                            ntt,
                            &h_ntt_gl[i],
                            &sig.s1,
                            &sig.s2,
                            &targets_centered[i],
                        ) else {
                            *err_slot = true;
                            return;
                        };
                        let off = loc * FALCON_N;
                        s1_ch[off..off + FALCON_N].copy_from_slice(&sig.s1);
                        s2_ch[off..off + FALCON_N].copy_from_slice(&sig.s2);
                        k_ch[off..off + FALCON_N].copy_from_slice(&k_poly);
                        e_ch[off..off + 4].copy_from_slice(&slack);
                    }
                });
            }
        });

        if errs.iter().any(|&e| e) {
            return Err(VerifyError::VerificationFailed(
                "peregrine: invalid Falcon signature in batch",
            ));
        }
        Ok(w)
    }

    /// Compute `h_tilde[0..n_sigs * 512]` in parallel using precomputed `h_ntt_gl` and `eq_coef`.
    fn build_h_tilde(
        &self,
        h_ntt_gl: &[[u64; FALCON_N]],
        eq_rcoef: &[Q64Ext; FALCON_N],
    ) -> Vec<Q64Ext> {
        let eq_hat = precompute_eq_coef_limbs_hat(&self.ntt_gl512, eq_rcoef);
        let m_sig = self.n_sigs * FALCON_N;
        let mut h_tilde = vec![Q64Ext::ZERO; m_sig];
        let nt = num_threads().min(self.n_sigs).max(1);
        let ch = self.n_sigs.div_ceil(nt);
        let ntt = &self.ntt_gl512;
        par_scope(|scope| {
            for (tid, dst_ch) in h_tilde.chunks_mut(ch * FALCON_N).enumerate() {
                let start = tid * ch;
                let cnt = dst_ch.len() / FALCON_N;
                scope.spawn(move || {
                    for loc in 0..cnt {
                        let i = start + loc;
                        let dst: &mut [Q64Ext; FALCON_N] = (&mut dst_ch
                            [loc * FALCON_N..(loc + 1) * FALCON_N])
                            .try_into()
                            .unwrap();
                        compute_h_tilde_from_hat(ntt, &h_ntt_gl[i], &eq_hat, dst);
                    }
                });
            }
        });
        h_tilde
    }
}
