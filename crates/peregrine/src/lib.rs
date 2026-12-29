//! # `peregrine`
//!
//! **Peregrine**: Single-field $\F_{q_{64}^2}$ Falcon-512 post-quantum signature aggregation
//! backed directly by formally extracted [`kestrel_pcs`].
//!
//! Eliminates both $\F_{12289^{10}}$ and 2-prime CRT via exact compact `i16` integer Falcon
//! quotients $k_i = (s_{1,i} + h_i \star_{512} s_{2,i} - c_i) / 12289 \in \Z\[X\]/(X^{512}+1)$ and
//! Lean-verified 2-level $\mathrm{Bin}_1^{(2)}$ norm extraction (`< 6×` slack, zero wrap-around mod $q_{64}$).
//!
//! Supports two verifier models sharing byte-identical `kestrel-pcs` commitments:
//! - **Streaming-PK mode** ([`Peregrine::aggregate_streaming_i16_compact`] /
//!   [`Peregrine::aggregate_streaming_i16`] / [`Peregrine::verify_streaming_i16`] and legacy `i64`
//!   [`Peregrine::aggregate_streaming`] / [`Peregrine::verify_streaming`]):
//!   per-record distinct public keys & common or per-record targets, zero epoch registry,
//!   configurable [`PrehashMode`] (pure FIPS-202 [`PrehashMode::Shake256`] default + optional
//!   [`PrehashMode::Blake3`] parity route).
//! - **Epoch-registry mode** ([`EpochRegistry`] + [`Peregrine::aggregate_epoch_i16`] /
//!   [`Peregrine::aggregate_epoch`] / [`Peregrine::verify_epoch`]):
//!   precommitted validator set via zero-copy symmetric `kestrel-pcs` Split-Root opening (zero raw PKs on verifier).

#![forbid(unsafe_code)]

mod epoch;
pub mod error;
pub mod fndsa;
pub mod ntt_ring;
pub mod piop;
mod statement;
mod streaming;
#[cfg(test)]
mod tests;
pub mod wire;

pub use fndsa::{
    DigitSplitProof, FndsaAlgProof, FndsaCorpus, FndsaFullProof, FndsaProveProfile,
    FndsaPublicKeyBytes, FndsaSaltFrame, FndsaSaltMode, FndsaSignatureBytes, FndsaVerifyProfile,
    PeregrineFndsa, QuarticRangeProof, UnifiedRelationProof,
};

use kestrel_pcs::{
    KestrelCommitment, KestrelHalfState, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode,
    TailMode, linf_norm_i64,
};
use talon_math::config::{num_threads, par_scope};
use talon_math::field::goldilocks::GlNttPlan;
use talon_math::field::q64::{Q64_P, Q64Ext, SumcheckRoundDeg2Q64};
use talon_math::projections::bin1::BIN1_2L_NORM_SQ_NUM;
use talon_math::projections::kane_nelson::checked_l2_norm_sq_i64;
use talon_math::ring::ifma_ntt512::IfmaNttPlan512;
use talon_math::ring::ntt::NttPlan;
use talon_math::transcript::Shake256;

pub use error::VerifyError;
use ntt_ring::{
    EqKernelIfma512, compute_falcon_quotient_from_i64_gl, compute_falcon_quotient_i16_gl,
    compute_h_tilde_from_hat, compute_h_tilde_ifma512, precompute_eq_coef_limbs_hat,
};
use piop::UnifiedSumcheckProofQ64;

pub const FALCON_N: usize = 512;
pub const FALCON_Q: i64 = 12289;
pub const FALCON_BETA_SQ: u64 = 34_034_726;

/// Cryptographic hash family used for streaming statement binding (`pks`, `targets`, `bitmask`).
///
/// - [`PrehashMode::Shake256`] (default): pure FIPS-202 SHAKE256 (parallel 8-way AVX-512 Keccak
///   on Zen 5), keeping the entire protocol 100% FIPS-standardized.
/// - [`PrehashMode::Blake3`]: optional SIMD-parallel BLAKE3 statement prehash for apples-to-apples
///   statement-hashing parity with BLAKE3-based aggregators (`Aerie`/`WHIR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrehashMode {
    #[default]
    Shake256,
    Blake3,
}

impl PrehashMode {
    #[inline]
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Shake256 => 0,
            Self::Blake3 => 1,
        }
    }
}

/// Exact deterministic Lagrange four-squares decomposition: `a^2 + b^2 + c^2 + d^2 == n`.
///
/// Uses Legendre's three-square theorem (`r != 4^k(8m + 7)`) to skip impossible branches in O(1),
/// paired with Cornacchia's algorithm (deterministic Miller-Rabin + Tonelli-Shanks) for large
/// two-square remainders and an O(1)-guarded scan for tiny remainders (`< 1 µs` worst case).
pub fn lagrange_four_squares(mut n: u64) -> [i64; 4] {
    if n == 0 {
        return [0, 0, 0, 0];
    }
    let mut shift = 0u32;
    while (n & 3) == 0 {
        n >>= 2;
        shift += 1;
    }

    #[inline(always)]
    fn is_three_square(mut v: u64) -> bool {
        while v != 0 && (v & 3) == 0 {
            v >>= 2;
        }
        (v & 7) != 7
    }

    #[inline(always)]
    fn mod_pow(base: u64, mut exp: u64, m: u64) -> u64 {
        let mut res = 1u128;
        let mut b = (base as u128) % (m as u128);
        let mm = m as u128;
        while exp > 0 {
            if (exp & 1) != 0 {
                res = (res * b) % mm;
            }
            b = (b * b) % mm;
            exp >>= 1;
        }
        res as u64
    }

    /// Deterministic Miller-Rabin primality test exact for all `m < 4_759_123_141` (`> 2^32`).
    fn is_prime_u32_range(m: u64) -> bool {
        if m < 2 {
            return false;
        }
        for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31] {
            if m == p {
                return true;
            }
            if m.is_multiple_of(p) {
                return false;
            }
        }
        let d_tz = (m - 1).trailing_zeros();
        let d = (m - 1) >> d_tz;
        'witness: for a in [2u64, 7, 61] {
            if a >= m {
                continue;
            }
            let mut x = mod_pow(a, d, m);
            if x == 1 || x == m - 1 {
                continue;
            }
            for _ in 1..d_tz {
                x = ((x as u128 * x as u128) % (m as u128)) as u64;
                if x == m - 1 {
                    continue 'witness;
                }
            }
            return false;
        }
        true
    }

    /// Cornacchia's algorithm for prime `p == 1 (mod 4)`: finds `(c, d)` with `c^2 + d^2 == p`.
    fn cornacchia_prime_1mod4(p: u64) -> (u64, u64) {
        let q_exp = (p - 1) >> 2;
        let mut r = 0u64;
        for g in 2u64..p {
            let cand = mod_pow(g, q_exp, p);
            if ((cand as u128 * cand as u128) % (p as u128)) == (p - 1) as u128 {
                r = cand;
                break;
            }
        }
        if r > p / 2 {
            r = p - r;
        }
        let limit = p.isqrt();
        let mut a = p;
        let mut b = r;
        while b > limit {
            let rem = a % b;
            a = b;
            b = rem;
        }
        let c = (p - b * b).isqrt();
        debug_assert_eq!(b * b + c * c, p);
        (b, c)
    }

    fn sum_of_two_squares(m: u64) -> Option<(u64, u64)> {
        if m == 0 {
            return Some((0, 0));
        }
        // Check perfect square first
        let s = m.isqrt();
        if s * s == m {
            return Some((s, 0));
        }
        // Quick Legendre filter
        let mut t = m;
        while (t & 3) == 0 {
            t >>= 2;
        }
        if (t & 3) == 3 {
            return None;
        }
        // Fast prime / 2*prime Cornacchia path (covers large remainders in < 1 us!)
        if m > 4_096 {
            let tz = m.trailing_zeros();
            let odd = m >> tz;
            if (odd & 3) == 1 && is_prime_u32_range(odd) {
                let (mut c, mut d) = cornacchia_prime_1mod4(odd);
                if (tz & 1) == 1 {
                    // Multiply by (1 + i): (c + d)^2 + (c - d)^2 = 2 * odd
                    let nc = c + d;
                    let nd = c.abs_diff(d);
                    c = nc;
                    d = nd;
                }
                let k = tz >> 1;
                return Some((c << k, d << k));
            }
        }
        // Fast bounded scan for small `m` (when `a = isqrt(n)` and `b = isqrt(r1)`, `r2 <= 220`!)
        let mut lo = 0u64;
        let mut hi = s;
        while lo <= hi {
            let sum = lo * lo + hi * hi;
            if sum == m {
                return Some((hi, lo));
            } else if sum < m {
                lo += 1;
            } else {
                hi -= 1;
            }
        }
        None
    }

    let finish = |a: u64, b: u64, c: u64, d: u64| -> [i64; 4] {
        [
            (a << shift) as i64,
            (b << shift) as i64,
            (c << shift) as i64,
            (d << shift) as i64,
        ]
    };

    let max_a = n.isqrt();
    if max_a * max_a == n {
        return finish(max_a, 0, 0, 0);
    }
    for a in (0..=max_a).rev() {
        let rem1 = n - a * a;
        if !is_three_square(rem1) {
            continue;
        }
        let max_b = rem1.isqrt().min(a);
        if max_b * max_b == rem1 {
            return finish(a, max_b, 0, 0);
        }
        for b in (0..=max_b).rev() {
            let rem2 = rem1 - b * b;
            if let Some((c, d)) = sum_of_two_squares(rem2) {
                return finish(a, b, c, d);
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

/// Compact 16-bit Falcon-512 signature (`2 KiB` vs `8 KiB` for `FalconSignature` — `4×` smaller
/// input footprint since every valid Falcon-512 entry satisfies `|s1[j]|, |s2[j]| <= 5834`).
#[derive(Clone, Debug)]
pub struct FalconSignatureI16 {
    pub s1: [i16; FALCON_N],
    pub s2: [i16; FALCON_N],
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

/// 9-round degree-2 offload batching proof aligning `W_quad(r_sig)` and `H(r_sig)`
/// at a single shared `r_b` point (`320` wire bytes).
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
/// Stores centered `H` in `[-6144, 6144]` as compact `Vec<i16>` (`32 MiB` at `N = 32,768`).
pub struct EpochRegistry {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub right_state: KestrelHalfState,
    pub h_centered_i16: Vec<i16>,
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
    pub prehash_mode: PrehashMode,
    pub ntt_gl512: GlNttPlan,
    pub ntt_ifma512: IfmaNttPlan512,
    pub pcs_streaming: KestrelParams,
    pub pcs_epoch: KestrelParams,
}

impl Peregrine {
    /// Setup `Peregrine` choosing the smallest [`KestrelProfile`] meeting `>= 128`-bit PQ Core-SVP
    /// for BOTH Streaming and Epoch modes (default pure FIPS-202 [`PrehashMode::Shake256`]).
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

    /// Select the streaming statement prehash mode ([`PrehashMode::Shake256`] default vs
    /// [`PrehashMode::Blake3`] parity route). Bound into [`Self::params_digest`].
    #[inline]
    pub fn with_prehash_mode(mut self, mode: PrehashMode) -> Self {
        self.prehash_mode = mode;
        self
    }

    /// Setup `Peregrine` for `n_sigs` Falcon-512 signatures (power of 2, `>= 4`)
    /// with chosen [`KestrelProfile`] and [`TailMode`] (`Tucked`, `Compact32`, `Compact36`, `Fanned`).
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
        let m_sig = n_sigs * FALCON_N;
        let m_w = 4 * m_sig;
        let m_epoch = 8 * m_sig;

        // Honest L2 norm headroom for 4-block compact `i16` witness `[S1 | S2 | K | E]`:
        // `||S1||^2 + ||S2||^2 + ||E||^2 = N * 34_034_726`, `||K||^2 <= N * 512 * 1800^2`
        // (even with `< 6x` Bin1^(2) slack, `(6 * beta_0)^2 < q_64 / 2` for all `N <= 2^25`).
        let per_sig_sq: f64 = (FALCON_BETA_SQ as f64) + (FALCON_N as f64) * 2_000.0 * 2_000.0;
        let beta_0 = ((n_sigs as f64) * per_sig_sq).sqrt().ceil() as u128;

        // Exact Stage-0 folded-witness bounds `beta_w` for Streaming (`[S1|S2|K|E]`) and Epoch (`[W|H]`):
        let beta_w_streaming = (32.0f64.sqrt() * (beta_0 as f64) * 1.25).ceil() as u128;
        let h_norm_sq = (n_sigs * FALCON_N) as f64 * (12_289.0 * 12_289.0 / 12.0) * 1.15;
        let epoch_w_norm = ((beta_0 as f64) * (beta_0 as f64) + h_norm_sq).sqrt();
        let beta_w_epoch = (32.0f64.sqrt() * epoch_w_norm * 1.25).ceil() as u128;

        // Stage-0 `ell_w = 3` covers folded Falcon quotients `|k_i[j]| <= 12000` (`|z_0| < 2^23`),
        // with Stage-1 active-prefix propagation (`setup_compact_with_active`) shrinking UltraTail!
        let pcs_streaming = KestrelParams::setup_compact_with_active(
            seed,
            m_w,
            profile,
            3,
            None,
            tail_mode,
            Some(beta_w_streaming),
            None,
        );
        let pcs_epoch = KestrelParams::setup_compact_with_active(
            seed,
            m_epoch,
            profile,
            3,
            None,
            tail_mode,
            Some(beta_w_epoch),
            Some(5 * m_sig),
        );

        Self {
            n_sigs,
            log_n,
            beta_0,
            prehash_mode: PrehashMode::Shake256,
            ntt_gl512: GlNttPlan::new(FALCON_N),
            ntt_ifma512: IfmaNttPlan512::new(),
            pcs_streaming,
            pcs_epoch,
        }
    }

    /// Deterministic 32-byte SHAKE256 digest binding all Peregrine + Kestrel public parameters (MED-1).
    pub fn params_digest(&self, is_epoch: bool) -> [u8; 32] {
        let mut sh = Shake256::new();
        sh.absorb(b"PEREGRINE_V5_PARAMS_V3:");
        sh.absorb(&[u8::from(is_epoch), self.prehash_mode.tag()]);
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

    /// Build compact `i16` witness `[S1 | S2 | K | E]` (`4 * n_sigs * 512` `i16`s =
    /// `128 MiB` at `N = 32,768`) directly from compact `FalconSignatureI16` and `StreamingTargets`
    /// with ZERO `targets_c` materialization!
    pub(crate) fn build_witness_vec_i16(
        &self,
        h_ntt_scaled: &[[u64; FALCON_N]],
        targets: StreamingTargets<'_>,
        bitmask: &[bool],
        sigs: &[Option<FalconSignatureI16>],
    ) -> Result<Vec<i16>, VerifyError> {
        let m_sig = self.n_sigs * FALCON_N;
        let mut w = vec![0i16; 4 * m_sig];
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
                        let target_row: &[i16; FALCON_N] = match targets {
                            StreamingTargets::Common(tc) => tc,
                            StreamingTargets::PerRecord(tcs) => &tcs[i],
                        };
                        let off = loc * FALCON_N;
                        if !compute_falcon_quotient_i16_gl(
                            ntt,
                            &h_ntt_scaled[i],
                            &sig.s1,
                            &sig.s2,
                            target_row,
                            &mut k_ch[off..off + FALCON_N],
                        ) {
                            *err_slot = true;
                            return;
                        }
                        s1_ch[off..off + FALCON_N].copy_from_slice(&sig.s1);
                        s2_ch[off..off + FALCON_N].copy_from_slice(&sig.s2);
                        for c in 0..4 {
                            e_ch[off + c] = slack[c] as i16;
                        }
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

    /// Build compact `i16` witness `[S1 | S2 | K | E]` from legacy `i64` [`FalconSignature`]s
    /// and [`StreamingTargets`] (zero `targets_c` copy and compact `128 MiB` witness!).
    pub(crate) fn build_witness_vec_from_i64(
        &self,
        h_ntt_scaled: &[[u64; FALCON_N]],
        targets: StreamingTargets<'_>,
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
    ) -> Result<Vec<i16>, VerifyError> {
        let m_sig = self.n_sigs * FALCON_N;
        let mut w = vec![0i16; 4 * m_sig];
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
                        let target_row: &[i16; FALCON_N] = match targets {
                            StreamingTargets::Common(tc) => tc,
                            StreamingTargets::PerRecord(tcs) => &tcs[i],
                        };
                        let off = loc * FALCON_N;
                        if !compute_falcon_quotient_from_i64_gl(
                            ntt,
                            &h_ntt_scaled[i],
                            &sig.s1,
                            &sig.s2,
                            target_row,
                            &mut k_ch[off..off + FALCON_N],
                        ) {
                            *err_slot = true;
                            return;
                        }
                        for j in 0..FALCON_N {
                            s1_ch[off + j] = sig.s1[j] as i16;
                            s2_ch[off + j] = sig.s2[j] as i16;
                        }
                        for c in 0..4 {
                            e_ch[off + c] = slack[c] as i16;
                        }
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

    /// Compute `h_tilde[0..n_sigs * 512]` in parallel using pre-scaled `h_ntt_scaled` and `eq_coef`.
    pub(crate) fn build_h_tilde(
        &self,
        h_ntt_scaled: &[[u64; FALCON_N]],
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
                        compute_h_tilde_from_hat(ntt, &h_ntt_scaled[i], &eq_hat, dst);
                    }
                });
            }
        });
        h_tilde
    }

    /// Compute `h_tilde[0..n_sigs * 512]` in parallel using 50-bit AVX-512IFMA `IfmaNttPlan512`.
    pub(crate) fn build_h_tilde_ifma(
        &self,
        h_ntt_ifma: &[[u64; FALCON_N]],
        eq_rcoef: &[Q64Ext; FALCON_N],
    ) -> Vec<Q64Ext> {
        let kernel = EqKernelIfma512::new(&self.ntt_ifma512, eq_rcoef, Q64Ext::ONE);
        let m_sig = self.n_sigs * FALCON_N;
        let mut h_tilde = vec![Q64Ext::ZERO; m_sig];
        let nt = num_threads().min(self.n_sigs).max(1);
        let ch = self.n_sigs.div_ceil(nt);
        let ntt = &self.ntt_ifma512;
        par_scope(|scope| {
            let k_ref = &kernel;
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
                        compute_h_tilde_ifma512(ntt, &h_ntt_ifma[i], k_ref, dst);
                    }
                });
            }
        });
        h_tilde
    }
}
