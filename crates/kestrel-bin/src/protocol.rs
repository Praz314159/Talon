//! Unified Split-Root `KestrelBin<KAPPA_S, NP>` protocol: commit, open, and verify.
//!
//! Packs Stage-1 partial evaluations `z1_bits`, RNS quotients `q_quot`, and binary parity lifts
//! `(s_lift, s_z1)` directly into `w_half`'s free padding behind a pre-challenge flat Ajtai
//! commitment `u_z = B_z * z1_bits`, shrinking `2^24` proofs by `~25-27 KiB` while preserving
//! strict non-heuristic Module-SIS soundness.

use std::sync::Arc;
use std::time::Instant;

use kestrel_pcs::{
    FlatWitness, KestrelHalfState, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode,
    Q64TreeAjtai, commit_split_part, core_svp_bits_generic, decompose_i64_b8, linf_norm_i64,
    min_kappa_q64, open_split_view_with_seed, verify_split_prefix_with_seed,
};
use talon_math::arch::avx512::{Avx512BwToken, Avx512IfmaToken, Avx512Q64Token};
use talon_math::config::{ProverConfig, num_threads, par_for_chunks_mut, par_join, par_map_range};
use talon_math::field::f2_162::{F2_162, R162_D, build_eq_table_f2_162_lsb};
use talon_math::field::q64::{
    Q64_P, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D, SmallSumcheckSlice, SumcheckProofDeg2Q64,
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, prove_deg2_q64_small_active,
    verify_deg2_q64,
};
use talon_math::projections::bin1::{
    BIN1_2L_EXTRACTION_FACTOR, BIN1_2L_NORM_SQ_NUM, BIN1_OUT, Bin1Proj2Level,
};
use talon_math::projections::kane_nelson::{absorb_kn_y, checked_l2_norm_sq_i64, dot_eta_y};
use talon_math::ring::s648::{
    Challenge162Signed, S648_D, S648_PRIMES, S648RnsNtt, unpack_s648_bytes_to_4_f2_162,
    unpack_s648_to_4_r162_i64,
};
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::golomb_rice_i64_bytes;

use crate::error::VerifyError;
use crate::exact64::ExactS648Mul64;
use crate::stage1::{
    BinaryWitness, S648Ajtai, fold_w1_streaming_1prime, fold_w1_streaming_2prime_exact,
    prime_indices,
};

pub const ELL_T: usize = 2;
pub const ELL_W: usize = 1;
const B8_BASE: u64 = 256;
/// Balanced base-128 gadget parameters for packing `(q_quot, s_lift, s_z1)` into `w_half`:
/// 4 digits in `[-64, 63]` cover `[-1.35e8, +1.33e8]` with `||G_{4,128}||_op = 2^{21.00}`
/// (`>= 6.17` bits unconditional mod-`Q64_P` no-wraparound headroom on `q_quot` and `>= 19.4` bits on lifts!).
pub const PACK_BASE: i64 = 128;
const PACK_HALF: i64 = 64;
pub const PACK_DIGITS: usize = 4;
const PACK_POWS: [u64; PACK_DIGITS] = [1, 128, 16_384, 2_097_152];
/// Operator norm `||G_{4,128}||_op = sqrt(1 + 128^2 + 128^4 + 128^6)`.
const PACK_GADGET_OP: f64 = 2_097_152.004;
/// Operator norm bound $T_3 = 20$ for weight-40 `Challenge162Signed` (Lemma 5.6).
const STAGE1_T3_OP: u128 = 20;

#[inline]
fn is_canon_f2_162(x: F2_162) -> bool {
    x.w[2] < (1u64 << 34)
}

#[inline]
fn decompose_i64_b7(mut v: i64) -> [i16; PACK_DIGITS] {
    let mut out = [0i16; PACK_DIGITS];
    for slot in &mut out {
        let mut r = v.rem_euclid(PACK_BASE);
        if r >= PACK_HALF {
            r -= PACK_BASE;
        }
        *slot = r as i16;
        v = (v - r) / PACK_BASE;
    }
    assert_eq!(
        v, 0,
        "KestrelBin packed witness value exceeded 4-digit balanced base-128 capacity"
    );
    out
}

#[inline]
fn check_bin1_2l_norm(y: &[i64], beta: u128, err: &'static str) -> Result<(), VerifyError> {
    let max_sq = beta
        .checked_mul(beta)
        .and_then(|b2| b2.checked_mul(BIN1_2L_NORM_SQ_NUM))
        .ok_or(VerifyError::NormBoundExceeded(err))?;
    let linf = linf_norm_i64(y) as u128;
    if linf.checked_mul(linf).is_none_or(|l2| l2 > max_sq) {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    let norm_sq = checked_l2_norm_sq_i64(y).ok_or(VerifyError::NormBoundExceeded(err))?;
    if norm_sq > max_sq {
        return Err(VerifyError::NormBoundExceeded(err));
    }
    Ok(())
}

#[inline]
fn extend_alpha_for_s648_adjoint(alpha: &[Q64Ext; S648_D]) -> Vec<Q64Ext> {
    let mut ext = vec![Q64Ext::ZERO; 2 * S648_D];
    ext[..S648_D].copy_from_slice(alpha);
    for m in S648_D..(S648_D + 324) {
        ext[m] = alpha[m - 324].sub(alpha[m - S648_D]);
    }
    for m in (S648_D + 324)..(2 * S648_D) {
        ext[m] = alpha[m - (S648_D + 324)].neg();
    }
    ext
}

#[inline]
fn extend_alpha_r162_q64(alpha: &[Q64Ext; R162_D]) -> Vec<Q64Ext> {
    let mut ext = vec![Q64Ext::ZERO; 2 * R162_D];
    ext[..R162_D].copy_from_slice(alpha);
    for m in R162_D..(R162_D + 81) {
        ext[m] = alpha[m - 81].add(alpha[m - R162_D]).neg();
    }
    ext[(R162_D + 81)..(2 * R162_D)].copy_from_slice(&alpha[..(2 * R162_D - 243)]);
    ext
}

#[inline]
fn mul_base_u64(a: Q64Ext, s: u64) -> Q64Ext {
    a.mul(Q64Ext::from_base(s))
}

/// Evaluate `eq(r, start + t)` for `t in 0..len` in `O(sqrt(2^r.len()) + len)` time & memory.
fn eval_eq_range_q64_lsb(r: &[Q64Ext], start: usize, len: usize) -> Vec<Q64Ext> {
    if len == 0 {
        return Vec::new();
    }
    let lo_bits = r.len() / 2;
    let lo_mask = (1usize << lo_bits) - 1;
    let eq_lo = build_eq_table_q64_lsb(&r[..lo_bits]);
    let eq_hi = build_eq_table_q64_lsb(&r[lo_bits..]);
    let mut out = Vec::with_capacity(len);
    for idx in start..start + len {
        out.push(eq_hi[idx >> lo_bits].mul(eq_lo[idx & lo_mask]));
    }
    out
}

/// Compact representation of the Stage-2 right witness (`i16` whenever `|w_1| <= 32767`, `4x`
/// smaller RAM & bandwidth, with automatic exact `i64` fallback for pathological witnesses).
enum CompactWHalf {
    I16(Vec<i16>),
    I64(Vec<i64>),
}

impl CompactWHalf {
    #[inline]
    fn as_flat_witness(&self) -> FlatWitness<'_> {
        match self {
            Self::I16(v) => FlatWitness::I16(v),
            Self::I64(v) => FlatWitness::I64(v),
        }
    }

    #[inline]
    fn as_split_sumcheck<'a>(
        &'a self,
        left: &'a [i8],
        right_offset: usize,
    ) -> SmallSumcheckSlice<'a> {
        match self {
            Self::I16(v) => SmallSumcheckSlice::SplitI8I16 {
                left,
                right: v,
                right_offset,
            },
            Self::I64(v) => SmallSumcheckSlice::SplitI8I64 {
                left,
                right: v,
                right_offset,
            },
        }
    }
}

/// Geometry and Asymmetric Split-Root Stage-2 dimensions for `KestrelBin<KAPPA_S, NP>`.
#[derive(Clone, Debug)]
pub struct KestrelBinLayout {
    pub n_elems: usize,
    pub mu_elems: usize,
    pub n_s: usize,
    pub r_s: usize,
    pub m_s: usize,
    pub log_r_s: usize,
    pub log_m_s: usize,
    pub t_len: usize,
    pub w_offset: usize,
    pub w_base_slot: usize,
    pub w_len: usize,
    pub z1_offset: usize,
    pub z1_polys: usize,
    pub z1_len: usize,
    pub q_offset: usize,
    pub q_len: usize,
    pub s_offset: usize,
    pub s_len: usize,
    pub sz1_offset: usize,
    pub sz1_len: usize,
    pub w_packed_len: usize,
    pub left_cols: usize,
    pub right_cols: usize,
    pub n2_scalars: usize,
    pub log_n2: usize,
}

struct BaseDims {
    n_elems: usize,
    n_s: usize,
    r_s: usize,
    m_s: usize,
    log_r_s: usize,
    log_m_s: usize,
    t_len: usize,
    w_len: usize,
    z1_offset: usize,
    z1_polys: usize,
    z1_len: usize,
    q_offset: usize,
    q_len: usize,
    s_offset: usize,
    s_len: usize,
    sz1_offset: usize,
    sz1_len: usize,
    w_packed_len: usize,
}

impl KestrelBinLayout {
    fn base_dims<const KAPPA_S: usize, const NP: usize>(mu_elems: usize) -> BaseDims {
        assert!(
            mu_elems >= 10,
            "mu_elems >= 10 required for S648 superring packing"
        );
        let n_elems = 1usize << mu_elems;
        let n_s = n_elems >> 2;
        let log_n_s = mu_elems - 2;
        let log_m_s = (log_n_s - 1) / 2;
        let log_r_s = log_n_s - log_m_s;
        let r_s = 1usize << log_r_s;
        let m_s = 1usize << log_m_s;
        assert!(r_s >= 8 && m_s >= 16);

        let n_ch = KAPPA_S * NP;
        let t_len = n_ch * S648_D * ELL_T * m_s;
        let w_len = S648_D * ELL_W * r_s;
        let z1_align = m_s.max(R128_D);
        let z1_offset = w_len.next_multiple_of(z1_align);
        let z1_polys = (R162_D * m_s).div_ceil(R128_D);
        let z1_len = z1_polys * R128_D;
        let q_offset = z1_offset + z1_len;
        let q_len = n_ch * S648_D * PACK_DIGITS;
        let s_offset = q_offset + q_len;
        let s_len = R162_D * PACK_DIGITS;
        let sz1_offset = s_offset + s_len;
        let sz1_len = R162_D * PACK_DIGITS;
        let w_packed_len = sz1_offset + sz1_len;

        BaseDims {
            n_elems,
            n_s,
            r_s,
            m_s,
            log_r_s,
            log_m_s,
            t_len,
            w_len,
            z1_offset,
            z1_polys,
            z1_len,
            q_offset,
            q_len,
            s_offset,
            s_len,
            sz1_offset,
            sz1_len,
            w_packed_len,
        }
    }

    pub fn new<const KAPPA_S: usize, const NP: usize>(
        mu_elems: usize,
        left_cols: usize,
        right_cols: usize,
        col_scalars: usize,
        n2_scalars: usize,
    ) -> Self {
        let b = Self::base_dims::<KAPPA_S, NP>(mu_elems);
        let log_n2 = n2_scalars.trailing_zeros() as usize;
        let w_offset = left_cols * col_scalars;
        let w_base_slot = w_offset >> b.log_r_s;

        Self {
            n_elems: b.n_elems,
            mu_elems,
            n_s: b.n_s,
            r_s: b.r_s,
            m_s: b.m_s,
            log_r_s: b.log_r_s,
            log_m_s: b.log_m_s,
            t_len: b.t_len,
            w_offset,
            w_base_slot,
            w_len: b.w_len,
            z1_offset: b.z1_offset,
            z1_polys: b.z1_polys,
            z1_len: b.z1_len,
            q_offset: b.q_offset,
            q_len: b.q_len,
            s_offset: b.s_offset,
            s_len: b.s_len,
            sz1_offset: b.sz1_offset,
            sz1_len: b.sz1_len,
            w_packed_len: b.w_packed_len,
            left_cols,
            right_cols,
            n2_scalars,
            log_n2,
        }
    }
}

/// Public parameters for `KestrelBin<KAPPA_S, NP>`.
pub struct KestrelBinParams<const KAPPA_S: usize, const NP: usize> {
    pub layout: KestrelBinLayout,
    pub rns: Arc<S648RnsNtt>,
    pub exact64: Arc<ExactS648Mul64>,
    pub a1: S648Ajtai<KAPPA_S, NP>,
    /// Zero-key pre-challenge flat Ajtai commitment matrix binding `z1_bits` before `cs`.
    pub b_z: Q64TreeAjtai,
    pub stage2: KestrelParams,
    pub beta_t: u128,
    pub beta_w: u128,
}

impl<const KAPPA_S: usize, const NP: usize> KestrelBinParams<KAPPA_S, NP> {
    pub fn setup(mu_elems: usize, profile: KestrelProfile, seed: &[u8; 32]) -> Self {
        Self::setup_with_tail_mode(mu_elems, profile, seed, kestrel_pcs::TailMode::Fanned)
    }

    /// Setup `KestrelBin` with the tucked `TailMode::Tucked` Stage 2–4 backend (`~56-61 KiB` total proofs!).
    pub fn setup_tucked(mu_elems: usize, profile: KestrelProfile, seed: &[u8; 32]) -> Self {
        Self::setup_with_tail_mode(mu_elems, profile, seed, kestrel_pcs::TailMode::Tucked)
    }

    /// Setup `KestrelBin` with an explicit Stage 2–4 [`kestrel_pcs::TailMode`].
    pub fn setup_with_tail_mode(
        mu_elems: usize,
        profile: KestrelProfile,
        seed: &[u8; 32],
        tail_mode: kestrel_pcs::TailMode,
    ) -> Self {
        let bd = KestrelBinLayout::base_dims::<KAPPA_S, NP>(mu_elems);
        let (r_s, m_s, t_len, z1_polys, w_packed_len) =
            (bd.r_s, bd.m_s, bd.t_len, bd.z1_polys, bd.w_packed_len);

        // Choose minimal power-of-2 `n2_scalars >= 2^19` and asymmetric Stage-0 `(left_cols, right_cols)`
        // split aligned to `r_s`, `m_s`, `R128_D`, and both `Bin1Proj2Level` block sizes `n_in`!
        let min_align = r_s.max(m_s).max(R128_D);
        let mut cand_n2 = (t_len + w_packed_len).next_power_of_two().max(1usize << 19);
        let (stage2, left_cols, right_cols, col_scalars) = loop {
            let probe = KestrelParams::setup_with_tail_mode(
                seed,
                cand_n2,
                profile,
                2,
                None,
                kestrel_pcs::TailMode::Fanned,
            );
            let lay0 = &probe.stages[0].layout;
            let col_sc = lay0.r_i * R128_D;
            let m0 = lay0.m_i;
            let lc = t_len.div_ceil(col_sc);
            let rc = w_packed_len.div_ceil(col_sc);
            let pi_t_n_in = ((16.0 * (t_len as f64).sqrt()).ceil() as usize)
                .next_power_of_two()
                .max(256)
                .min(cand_n2);
            let pi_w_n_in = ((16.0 * (w_packed_len as f64).sqrt()).ceil() as usize)
                .next_power_of_two()
                .max(256)
                .min(cand_n2);
            let req_align = min_align.max(pi_t_n_in).max(pi_w_n_in);
            if lc >= 1 && rc >= 1 && lc + rc <= m0 && col_sc.is_multiple_of(req_align) {
                let active_sc = if lc + rc < m0 {
                    Some((lc + rc) * col_sc)
                } else {
                    None
                };
                let s2 = KestrelParams::setup_with_tail_mode_and_active(
                    seed, cand_n2, profile, 2, None, tail_mode, None, active_sc,
                );
                let act_lay0 = &s2.stages[0].layout;
                let act_col_sc = act_lay0.r_i * R128_D;
                let act_lc = t_len.div_ceil(act_col_sc);
                let act_rc = w_packed_len.div_ceil(act_col_sc);
                if act_col_sc == col_sc && act_lc + act_rc <= act_lay0.active_m {
                    break (s2, act_lc, act_rc, act_col_sc);
                }
                // If passing `active_sc` caused Stage 0 to pick a different `r_0`, use unshrunk `m0`
                let s2_full =
                    KestrelParams::setup_with_tail_mode(seed, cand_n2, profile, 2, None, tail_mode);
                break (s2_full, lc, rc, col_sc);
            }
            cand_n2 *= 2;
        };

        let layout = KestrelBinLayout::new::<KAPPA_S, NP>(
            mu_elems,
            left_cols,
            right_cols,
            col_scalars,
            cand_n2,
        );
        let rns = Arc::new(S648RnsNtt::new());
        let exact64 = Arc::new(ExactS648Mul64::new());
        let domain = 0xB000 + ((KAPPA_S as u64) << 8) + (NP as u64);
        let a1 = S648Ajtai::<KAPPA_S, NP>::setup(rns.clone(), seed, domain, layout.r_s);

        let beta_t = (128.0 * (layout.t_len as f64).sqrt()).ceil() as u128;
        // NP == 3 gives >12 bits of headroom for universal worst-case binary witnesses (`10.0 * sqrt(m_s)`);
        // NP == 2 targets uniform random binary witnesses (`6.6 * sqrt(m_s)`) keeping `960 * beta_w < q_1`.
        let w_scale = if NP >= 3 {
            (10.0 * (layout.m_s as f64).sqrt()).max(40.0)
        } else {
            (6.6 * (layout.m_s as f64).sqrt()).max(40.0)
        };
        // Packed `(z1_bits, q_hat, s_hat, s_z1_hat)` add `< 0.02%` in quadrature to `||w_half||_2`,
        // well inside `w_scale`'s honest headroom (`6.6 * sqrt(m_s)` / `10.0 * sqrt(m_s)`).
        let beta_w = (w_scale * (layout.w_len as f64).sqrt()).ceil() as u128;

        // Pre-challenge `B_z` binding `z1_bits` at collision norm `2 * S_{2L} * beta_w = 12 * beta_w`.
        let ef = BIN1_2L_EXTRACTION_FACTOR as f64;
        let ext_bz = 2.0 * ef * (beta_w as f64);
        let kappa_z = min_kappa_q64(ext_bz.max(2.0).log2(), profile);
        let bz_domain = 0xB100_0000 + ((KAPPA_S as u64) << 8) + (NP as u64);
        let b_z = Q64TreeAjtai::setup_flat_stream(
            Arc::clone(&stage2.ntt),
            seed,
            bz_domain,
            kappa_z,
            z1_polys,
        );

        // CRIT-4: unconditional no-wraparound guards for packed `(q_quot, s_lift, s_z1)` mod `Q64_P`!
        let p_idx = prime_indices::<NP>();
        let max_packed_val = PACK_GADGET_OP * ef * (beta_w as f64);
        for ps in 0..NP {
            let p_u = S648_PRIMES[p_idx[ps]] as f64;
            let max_aw =
                2.0 * ((layout.r_s * S648_D) as f64).sqrt() * (p_u / 2.0) * ef * (beta_w as f64);
            let max_tc = 2.0 * ((40 * layout.m_s) as f64).sqrt() * 257.0 * ef * (beta_t as f64);
            assert!(
                max_aw + max_tc + p_u * max_packed_val < (Q64_P as f64) / 2.0,
                "KestrelBin: packed q_quot mod-Q64 wraparound guard failed"
            );
        }
        let max_ew = 2.0 * (layout.w_len as f64).sqrt() * ef * (beta_w as f64);
        let max_cz = 2.0 * ((40 * layout.m_s) as f64).sqrt() * ef * (beta_w as f64);
        assert!(
            max_ew + max_cz + 2.0 * max_packed_val < (Q64_P as f64) / 2.0,
            "KestrelBin: packed s_lift mod-Q64 parity wraparound guard failed"
        );
        let max_eqz = 2.0 * ((layout.m_s * R162_D) as f64).sqrt() * ef * (beta_w as f64);
        assert!(
            max_eqz + 1.0 + 2.0 * max_packed_val < (Q64_P as f64) / 2.0,
            "KestrelBin: packed s_z1 mod-Q64 parity wraparound guard failed"
        );

        Self {
            layout,
            rns,
            exact64,
            a1,
            b_z,
            stage2,
            beta_t,
            beta_w,
        }
    }

    /// Deterministic 32-byte SHAKE256 digest binding the full public parameter set (MED-1).
    pub fn params_digest(&self) -> [u8; 32] {
        let mut sh = Shake256::new();
        sh.absorb(b"KESTREL_BIN_PARAMS_V3:");
        sh.absorb(&(KAPPA_S as u64).to_le_bytes());
        sh.absorb(&(NP as u64).to_le_bytes());
        sh.absorb(&(self.layout.mu_elems as u64).to_le_bytes());
        sh.absorb(&(self.layout.r_s as u64).to_le_bytes());
        sh.absorb(&(self.layout.m_s as u64).to_le_bytes());
        sh.absorb(&(self.layout.left_cols as u64).to_le_bytes());
        sh.absorb(&(self.layout.right_cols as u64).to_le_bytes());
        sh.absorb(&(self.layout.w_offset as u64).to_le_bytes());
        sh.absorb(&(self.b_z.kappa as u64).to_le_bytes());
        sh.absorb(&(PACK_BASE as u64).to_le_bytes());
        sh.absorb(&(PACK_DIGITS as u64).to_le_bytes());
        sh.absorb(&self.beta_t.to_le_bytes());
        sh.absorb(&self.beta_w.to_le_bytes());
        sh.absorb(&self.a1.seed_digest);
        sh.absorb(&self.stage2.params_digest());
        let mut out = [0u8; 32];
        sh.squeeze(&mut out);
        out
    }

    /// Stage-1 CRT modulus $q_1 = \prod_{u=1}^{\mathrm{NP}} p_u$.
    #[inline]
    pub fn stage1_modulus(&self) -> u128 {
        let p_idx = prime_indices::<NP>();
        let mut q = 1u128;
        for ps in 0..NP {
            q *= S648_PRIMES[p_idx[ps]] as u128;
        }
        q
    }

    /// Strictly extracted Stage-1 MSIS collision norm $8 T_3 S_{\mathrm{proj}} \beta_w = 960 \beta_w$.
    #[inline]
    pub fn stage1_extracted_msis_norm(&self) -> u128 {
        8u128 * STAGE1_T3_OP * BIN1_2L_EXTRACTION_FACTOR * self.beta_w
    }

    /// Exact Stage-1 BKZ Core-SVP `(pq_bits, classical_bits)` under strict extraction (`(0.0, 0.0)` if $\beta_{\mathrm{ext}} \ge q_1$).
    pub fn stage1_core_svp_bits(&self) -> (f64, f64) {
        let q1 = self.stage1_modulus();
        let beta_ext = self.stage1_extracted_msis_norm();
        if beta_ext >= q1 {
            return (0.0, 0.0);
        }
        core_svp_bits_generic(
            KAPPA_S * S648_D,
            (beta_ext.max(2) as f64).log2(),
            (q1 as f64).log2(),
        )
    }

    /// Exact BKZ Core-SVP `(pq_bits, classical_bits)` of the pre-challenge `B_z` commitment over $R_{128, q_{64}}$.
    pub fn bz_core_svp_bits(&self) -> (f64, f64) {
        let ext = 2.0 * (BIN1_2L_EXTRACTION_FACTOR as f64) * (self.beta_w as f64);
        core_svp_bits_generic(self.b_z.kappa * R128_D, ext.max(2.0).log2(), 64.0)
    }

    /// Total binary witness size in bits (`2^{mu_elems} * 162`).
    #[inline]
    pub fn total_bits(&self) -> usize {
        self.layout.n_elems * R162_D
    }
}

/// Public commitment `u_left` binding Stage-1 commitment matrix `T_1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KestrelBinCommitment {
    pub u_left: Q64SisNode,
}

/// Prover commitment state (holds `T_1`, compact `i8` `t_half`, and Split-Root Stage-2 left state).
pub struct KestrelBinCommitState<const KAPPA_S: usize, const NP: usize> {
    pub commitment: KestrelBinCommitment,
    pub t_cols: Vec<[[[i16; S648_D]; KAPPA_S]; NP]>,
    pub t_half: Vec<i8>,
    pub left_stage2: KestrelHalfState,
}

/// Complete opening proof of `KestrelBin<KAPPA_S, NP>`.
#[derive(Clone, Debug)]
pub struct KestrelBinProof<const KAPPA_S: usize, const NP: usize> {
    pub u_z: Q64SisNode,
    pub u_right: Q64SisNode,
    pub y_t_nonce: u16,
    pub y_t_bin1: Vec<i64>,
    pub y_w_nonce: u16,
    pub y_w_bin1: Vec<i64>,
    pub bridge1_sc: SumcheckProofDeg2Q64,
    pub stage2_eval: Q64Ext,
    pub stage2_proof: KestrelProof,
}

impl<const KAPPA_S: usize, const NP: usize> KestrelBinProof<KAPPA_S, NP> {
    /// Analytical wire-size estimate in bytes (compare directly against `self.to_bytes().len()`).
    pub fn estimated_wire_bytes(&self, params: &KestrelBinParams<KAPPA_S, NP>) -> usize {
        let mut total = 4 + self.u_z.wire_bytes() + self.u_right.wire_bytes();
        total += 2 + golomb_rice_i64_bytes(&self.y_t_bin1);
        total += 2 + golomb_rice_i64_bytes(&self.y_w_bin1);
        total += self.bridge1_sc.wire_bytes();
        total += Q64Ext::WIRE_BYTES;
        total += self.stage2_proof.wire_bytes(&params.stage2);
        total
    }
}

/// Optional structured timing breakdown for [`crate::commit_with_profile`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CommitProfile {
    pub stage1_ajtai_ms: f64,
    pub pack_t_ms: f64,
    pub stage2_left_ms: f64,
    pub total_ms: f64,
}

/// Optional structured timing breakdown for [`crate::open_with_profile`].
#[derive(Clone, Copy, Debug, Default)]
pub struct OpenProfile {
    pub z1_ms: f64,
    pub fold_ms: f64,
    pub quot_ms: f64,
    pub s_lift_ms: f64,
    pub stage2_right_kn_ms: f64,
    pub build_l_adj_t_ms: f64,
    pub build_l_w_row_ms: f64,
    pub build_l_kn_ms: f64,
    pub bridge1_sc_ms: f64,
    pub stage2_open_ms: f64,
    pub total_ms: f64,
}

pub(crate) fn commit_inner<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
) -> (KestrelBinCommitState<KAPPA_S, NP>, CommitProfile) {
    let lay = &params.layout;
    assert_eq!(witness.n_elems(), lay.n_elems);
    let t0 = Instant::now();

    let col_blk = if Avx512BwToken::try_new().is_some() {
        let target = (lay.m_s / num_threads().max(1)).clamp(4, 32) & !3;
        target.max(4)
    } else {
        8
    };
    let n_col_blks = lay.m_s.div_ceil(col_blk);
    let blk_results: Vec<Vec<[[[i16; S648_D]; KAPPA_S]; NP]>> = par_map_range(n_col_blks, |b| {
        let j_start = b * col_blk;
        let n_cols = (lay.m_s - j_start).min(col_blk);
        params
            .a1
            .commit_col_block(witness, lay.r_s, j_start, n_cols)
    });
    let t1 = Instant::now();

    let mut t_cols = Vec::with_capacity(lay.m_s);
    for mut blk in blk_results {
        t_cols.append(&mut blk);
    }

    // Compact `Vec<i8>` (`8x` smaller RAM than `Vec<i64>`) + parallel pack across channels & coeffs!
    let mut t_half = vec![0i8; lay.t_len];
    let log_m = lay.log_m_s;
    let ms = lay.m_s;
    let slot_pair_len = 2usize << log_m;
    let total_pairs = KAPPA_S * NP * S648_D;
    let nt = num_threads().max(1);
    let pairs_per_chunk = total_pairs.div_ceil(nt * 2).max(8);
    par_for_chunks_mut(
        &mut t_half,
        pairs_per_chunk * slot_pair_len,
        |cid, chunk| {
            let p0 = cid * pairs_per_chunk;
            let n_p = chunk.len() / slot_pair_len;
            let mut ds = [0i64; 2];
            for dp in 0..n_p {
                let pair_idx = p0 + dp;
                let ch = pair_idx / S648_D;
                let c = pair_idx - ch * S648_D;
                let ps = ch / KAPPA_S;
                let k = ch % KAPPA_S;
                let off0 = dp * slot_pair_len;
                let off1 = off0 + ms;
                for (j, col) in t_cols.iter().enumerate() {
                    decompose_i64_b8(col[ps][k][c] as i64, 2, &mut ds);
                    debug_assert!((-128..=127).contains(&ds[0]) && (-128..=127).contains(&ds[1]));
                    chunk[off0 + j] = ds[0] as i8;
                    chunk[off1 + j] = ds[1] as i8;
                }
            }
        },
    );
    let t2 = Instant::now();

    let cfg = ProverConfig::with_threads(num_threads());
    let left_stage2 = commit_split_part(
        &params.stage2,
        FlatWitness::I8(&t_half),
        lay.left_cols,
        &cfg,
    );
    let t3 = Instant::now();

    let prof = CommitProfile {
        stage1_ajtai_ms: (t1 - t0).as_secs_f64() * 1e3,
        pack_t_ms: (t2 - t1).as_secs_f64() * 1e3,
        stage2_left_ms: (t3 - t2).as_secs_f64() * 1e3,
        total_ms: (t3 - t0).as_secs_f64() * 1e3,
    };
    let state = KestrelBinCommitState {
        commitment: KestrelBinCommitment {
            u_left: left_stage2.root.clone(),
        },
        t_cols,
        t_half,
        left_stage2,
    };
    (state, prof)
}

pub(crate) fn open_inner<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    state: &KestrelBinCommitState<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
    r_query: &[F2_162],
    claim: F2_162,
) -> (KestrelBinProof<KAPPA_S, NP>, OpenProfile) {
    let lay = &params.layout;
    let p_idx = prime_indices::<NP>();
    assert_eq!(witness.n_elems(), lay.n_elems);
    assert_eq!(r_query.len(), lay.mu_elems);

    let to0 = Instant::now();
    let mut tr = Transcript::new(b"talon_kestrel_bin_split_v3");
    tr.absorb_bytes(b"kb_params_digest", &params.params_digest());
    state.commitment.u_left.absorb_into(b"kb_ul", &mut tr);
    for &ri in r_query {
        ri.absorb_into(b"kb_rq", &mut tr);
    }
    claim.absorb_into(b"kb_claim", &mut tr);

    let eq_row_sub = build_eq_table_f2_162_lsb(&r_query[..2 + lay.log_r_s]);
    let eq_col = build_eq_table_f2_162_lsb(&r_query[2 + lay.log_r_s..]);
    let z1: Vec<F2_162> = match witness {
        BinaryWitness::F2Slice(w1) => {
            let col_elems = lay.r_s * 4;
            par_map_range(lay.m_s, |j| {
                let col = &w1[j * col_elems..(j + 1) * col_elems];
                let mut acc = F2_162::ZERO;
                for idx in 0..col_elems {
                    if !col[idx].is_zero() {
                        acc = acc.add(col[idx].mul(eq_row_sub[idx]));
                    }
                }
                acc
            })
        }
        BinaryWitness::PackedS648(pk) => {
            let avx_bw = Avx512BwToken::try_new();
            par_map_range(lay.m_s, |j| {
                let col = &pk[j * lay.r_s..(j + 1) * lay.r_s];
                if let Some(avx) = avx_bw {
                    return avx.s648_z1_col_packed(col, &eq_row_sub);
                }
                let mut acc = F2_162::ZERO;
                for (rho, bytes) in col.iter().enumerate() {
                    let q = unpack_s648_bytes_to_4_f2_162(bytes);
                    let base = rho * 4;
                    for u in 0..4 {
                        if !q[u].is_zero() {
                            acc = acc.add(q[u].mul(eq_row_sub[base + u]));
                        }
                    }
                }
                acc
            })
        }
    };

    // Pack `z1_bits` coefficient-major (`c * m_s + j`) and commit `u_z = B_z * z1_bits` STRICTLY
    // BEFORE sampling `cs` (CRIT-1 pre-challenge binding!).
    let mut z1_bits = vec![0i16; lay.z1_len];
    for c in 0..R162_D {
        let word_idx = c >> 6;
        let bit_idx = c & 63;
        let off = c * lay.m_s;
        for (j, zj) in z1.iter().enumerate() {
            z1_bits[off + j] = ((zj.w[word_idx] >> bit_idx) & 1) as i16;
        }
    }
    let u_z = params.b_z.commit_i16(&z1_bits);
    u_z.absorb_into(b"kb_uz", &mut tr);
    let to1 = Instant::now();

    let cs = Challenge162Signed::sample_vec(&mut tr, b"kb_c1", lay.m_s);
    let mut w1_folded = fold_w1_streaming_1prime(&params.rns, lay.r_s, lay.m_s, witness, &cs);
    let to2 = Instant::now();

    let tc_exact = params
        .exact64
        .dot_t_challenges_kp::<KAPPA_S, NP>(&state.t_cols, &cs);
    let compute_q_quot = |w_fold: &[[i64; S648_D]]| -> Option<[[[i64; S648_D]; KAPPA_S]; NP]> {
        let aw_all =
            params
                .exact64
                .dot_ajtai_all_primes::<KAPPA_S, NP>(&params.a1.coeffs, w_fold, lay.r_s);
        let mut q_quot = [[[0i64; S648_D]; KAPPA_S]; NP];
        for ps in 0..NP {
            let p_i = S648_PRIMES[p_idx[ps]] as i64;
            for k in 0..KAPPA_S {
                for c in 0..S648_D {
                    let diff = aw_all[ps][k][c] - tc_exact[ps][k][c];
                    if diff % p_i != 0 {
                        return None;
                    }
                    q_quot[ps][k][c] = diff / p_i;
                }
            }
        }
        Some(q_quot)
    };
    let q_quot = match compute_q_quot(&w1_folded) {
        Some(q) => q,
        None => {
            w1_folded = fold_w1_streaming_2prime_exact(&params.rns, lay.r_s, lay.m_s, witness, &cs);
            compute_q_quot(&w1_folded).expect("exact 2-prime RNS quotient must divide cleanly")
        }
    };
    let to3 = Instant::now();

    // Compute exact parity lifts over `R^{(3)} = Z[X]/(X^162 + X^81 + 1)`:
    // 1. `s_lift = (E(w_1) - sum_j c_1[j] * z_1[j]) / 2`
    // 2. `s_z1   = (sum_j eq_col[j] * z_1[j] - claim_{0,1}) / 2`
    // Use all `num_threads()` workers + doubled `cyc[0..486]` (zero wrap branches!).
    let n_s_chunks = num_threads().min(lay.r_s).max(1);
    let s_chunk_sz = lay.r_s.div_ceil(n_s_chunks);
    let s_partials: Vec<[i64; 243]> = par_map_range(n_s_chunks, |ci| {
        let start = ci * s_chunk_sz;
        let end = (start + s_chunk_sz).min(lay.r_s);
        let mut cyc2 = [0i64; 486];
        for (rho, w_row) in w1_folded[start..end].iter().enumerate() {
            let lanes = unpack_s648_to_4_r162_i64(w_row);
            let row_base = (start + rho) * 4;
            for (u, w_lane) in lanes.iter().enumerate() {
                let er = eq_row_sub[row_base + u];
                if er.is_zero() {
                    continue;
                }
                for wi in 0..3 {
                    let mut word = er.w[wi];
                    let base_b = wi * 64;
                    while word != 0 {
                        let b = base_b + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let dst = &mut cyc2[b..b + R162_D];
                        for c in 0..R162_D {
                            dst[c] += w_lane[c];
                        }
                    }
                }
            }
        }
        let mut cyc = [0i64; 243];
        for i in 0..243 {
            cyc[i] = cyc2[i] + cyc2[i + 243];
        }
        cyc
    });
    let mut cyc_tot = [0i64; 243];
    for p in s_partials {
        for i in 0..243 {
            cyc_tot[i] += p[i];
        }
    }
    // Subtract `sum_j c_1[j] * z_1[j]` over `R^{(3)}` directly from `cyc_tot`!
    let mut cz_cyc2 = [0i64; 486];
    for (j, (cj, zj)) in cs.iter().zip(z1.iter()).enumerate() {
        let _ = j;
        if zj.is_zero() {
            continue;
        }
        for wi in 0..3 {
            let mut word = zj.w[wi];
            let base_c = wi * 64;
            while word != 0 {
                let c = base_c + word.trailing_zeros() as usize;
                word &= word - 1;
                for t in 0..cj.pos.len() {
                    let k = cj.pos[t] as usize;
                    cz_cyc2[k + c] += cj.sgn[t] as i64;
                }
            }
        }
    }
    for i in 0..243 {
        cyc_tot[i] -= cz_cyc2[i] + cz_cyc2[i + 243];
    }
    let mut s_lift = [0i64; R162_D];
    for r in 0..81 {
        let top = cyc_tot[162 + r];
        let v0 = cyc_tot[r] - top;
        let v1 = cyc_tot[81 + r] - top;
        debug_assert_eq!(v0 & 1, 0, "s_lift parity mismatch at {r}");
        debug_assert_eq!(v1 & 1, 0, "s_lift parity mismatch at {}", 81 + r);
        s_lift[r] = v0 >> 1;
        s_lift[81 + r] = v1 >> 1;
    }

    // Compute `s_z1 = (sum_j eq_col[j] * z_1[j] - claim) / 2` over `R^{(3)}`
    let mut eqz_cyc2 = [0i64; 486];
    for (ec, zj) in eq_col.iter().zip(z1.iter()) {
        if ec.is_zero() || zj.is_zero() {
            continue;
        }
        for wi_z in 0..3 {
            let mut wz = zj.w[wi_z];
            let base_c = wi_z * 64;
            while wz != 0 {
                let c = base_c + wz.trailing_zeros() as usize;
                wz &= wz - 1;
                for wi_e in 0..3 {
                    let mut we = ec.w[wi_e];
                    let base_b = wi_e * 64;
                    while we != 0 {
                        let b = base_b + we.trailing_zeros() as usize;
                        we &= we - 1;
                        eqz_cyc2[b + c] += 1;
                    }
                }
            }
        }
    }
    let mut eqz_cyc = [0i64; 243];
    for i in 0..243 {
        eqz_cyc[i] = eqz_cyc2[i] + eqz_cyc2[i + 243];
    }
    let mut s_z1 = [0i64; R162_D];
    for r in 0..81 {
        let top = eqz_cyc[162 + r];
        let v0 = eqz_cyc[r] - top;
        let v1 = eqz_cyc[81 + r] - top;
        let b0 = ((claim.w[r >> 6] >> (r & 63)) & 1) as i64;
        let r1 = 81 + r;
        let b1 = ((claim.w[r1 >> 6] >> (r1 & 63)) & 1) as i64;
        debug_assert_eq!((v0 - b0) & 1, 0, "s_z1 parity mismatch at {r}");
        debug_assert_eq!((v1 - b1) & 1, 0, "s_z1 parity mismatch at {r1}");
        s_z1[r] = (v0 - b0) >> 1;
        s_z1[r1] = (v1 - b1) >> 1;
    }
    drop(z1);
    let to4 = Instant::now();

    // Pack `[w_1 | z1_bits | q_hat | s_hat | s_z1_hat]` into compact `w_half` in parallel, then drop `w1_folded`!
    let fits_i16 = w1_folded.iter().all(|row| {
        row.iter()
            .all(|&v| (i16::MIN as i64..=i16::MAX as i64).contains(&v))
    });
    let log_r = lay.log_r_s;
    let rs = lay.r_s;
    let nt = num_threads().max(1);
    let c_chunk = S648_D.div_ceil(nt).max(8);
    let w_half = if fits_i16 {
        let mut buf = vec![0i16; lay.w_packed_len];
        par_for_chunks_mut(&mut buf[..lay.w_len], c_chunk << log_r, |cid, chunk| {
            let c0 = cid * c_chunk;
            let nc = chunk.len() >> log_r;
            for dc in 0..nc {
                let c = c0 + dc;
                let off = dc << log_r;
                for rho in 0..rs {
                    chunk[off + rho] = w1_folded[rho][c] as i16;
                }
            }
        });
        buf[lay.z1_offset..lay.z1_offset + lay.z1_len].copy_from_slice(&z1_bits);
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                let ch = ps * KAPPA_S + k;
                for c in 0..S648_D {
                    let ds = decompose_i64_b7(q_quot[ps][k][c]);
                    let off = lay.q_offset + (ch * S648_D + c) * PACK_DIGITS;
                    buf[off..off + PACK_DIGITS].copy_from_slice(&ds);
                }
            }
        }
        for (c, &sv) in s_lift.iter().enumerate() {
            let ds = decompose_i64_b7(sv);
            let off = lay.s_offset + c * PACK_DIGITS;
            buf[off..off + PACK_DIGITS].copy_from_slice(&ds);
        }
        for (c, &sv) in s_z1.iter().enumerate() {
            let ds = decompose_i64_b7(sv);
            let off = lay.sz1_offset + c * PACK_DIGITS;
            buf[off..off + PACK_DIGITS].copy_from_slice(&ds);
        }
        CompactWHalf::I16(buf)
    } else {
        let mut buf = vec![0i64; lay.w_packed_len];
        par_for_chunks_mut(&mut buf[..lay.w_len], c_chunk << log_r, |cid, chunk| {
            let c0 = cid * c_chunk;
            let nc = chunk.len() >> log_r;
            for dc in 0..nc {
                let c = c0 + dc;
                let off = dc << log_r;
                for rho in 0..rs {
                    chunk[off + rho] = w1_folded[rho][c];
                }
            }
        });
        for (dst, &b) in buf[lay.z1_offset..lay.z1_offset + lay.z1_len]
            .iter_mut()
            .zip(z1_bits.iter())
        {
            *dst = b as i64;
        }
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                let ch = ps * KAPPA_S + k;
                for c in 0..S648_D {
                    let ds = decompose_i64_b7(q_quot[ps][k][c]);
                    let off = lay.q_offset + (ch * S648_D + c) * PACK_DIGITS;
                    for l in 0..PACK_DIGITS {
                        buf[off + l] = ds[l] as i64;
                    }
                }
            }
        }
        for (c, &sv) in s_lift.iter().enumerate() {
            let ds = decompose_i64_b7(sv);
            let off = lay.s_offset + c * PACK_DIGITS;
            for l in 0..PACK_DIGITS {
                buf[off + l] = ds[l] as i64;
            }
        }
        for (c, &sv) in s_z1.iter().enumerate() {
            let ds = decompose_i64_b7(sv);
            let off = lay.sz1_offset + c * PACK_DIGITS;
            for l in 0..PACK_DIGITS {
                buf[off + l] = ds[l] as i64;
            }
        }
        CompactWHalf::I64(buf)
    };
    drop(w1_folded);
    drop(z1_bits);

    let cfg = ProverConfig::with_threads(num_threads());
    let right_stage2 = commit_split_part(
        &params.stage2,
        w_half.as_flat_witness(),
        lay.right_cols,
        &cfg,
    );
    let u_right = right_stage2.root.clone();
    u_right.absorb_into(b"kb_ur", &mut tr);

    let (pi_t, y_t_bin1) = Bin1Proj2Level::sample_and_apply_resampled_i8(
        &mut tr,
        b"kb_pit",
        &state.t_half,
        lay.t_len,
        lay.n2_scalars,
        params.beta_t,
    );
    tr.absorb_bytes(b"kb_pit_nonce", &pi_t.nonce.to_le_bytes());
    absorb_kn_y(b"kb_yt", &y_t_bin1, &mut tr);

    let (pi_w, y_w_bin1) = match &w_half {
        CompactWHalf::I16(v) => Bin1Proj2Level::sample_and_apply_resampled_i16(
            &mut tr,
            b"kb_piw",
            v,
            lay.w_packed_len,
            lay.n2_scalars,
            params.beta_w,
        ),
        CompactWHalf::I64(v) => Bin1Proj2Level::sample_and_apply_resampled(
            &mut tr,
            b"kb_piw",
            v,
            lay.w_packed_len,
            lay.n2_scalars,
            params.beta_w,
        ),
    };
    tr.absorb_bytes(b"kb_piw_nonce", &pi_w.nonce.to_le_bytes());
    absorb_kn_y(b"kb_yw", &y_w_bin1, &mut tr);
    let to5 = Instant::now();

    let n_ch = KAPPA_S * NP;
    let mut alpha_a = vec![[Q64Ext::ZERO; S648_D]; n_ch];
    for ch in 0..n_ch {
        let v = challenge_q64_ext_vec(&mut tr, b"kb_aa", S648_D);
        alpha_a[ch].copy_from_slice(&v);
    }
    let alpha_e_vec = challenge_q64_ext_vec(&mut tr, b"kb_ae", R162_D);
    let mut alpha_e = [Q64Ext::ZERO; R162_D];
    alpha_e.copy_from_slice(&alpha_e_vec);
    let alpha_z1_vec = challenge_q64_ext_vec(&mut tr, b"kb_az1", R162_D);
    let mut alpha_z1 = [Q64Ext::ZERO; R162_D];
    alpha_z1.copy_from_slice(&alpha_z1_vec);
    let alpha_bz = challenge_q64_ext_vec(&mut tr, b"kb_abz", params.b_z.kappa * R128_D);
    let eta_t = challenge_q64_ext_vec(&mut tr, b"kb_etat", BIN1_OUT);
    let eta_w = challenge_q64_ext_vec(&mut tr, b"kb_etaw", BIN1_OUT);

    let gamma_e = challenge_q64_ext(&mut tr, b"kb_ge");
    let gamma_z1 = challenge_q64_ext(&mut tr, b"kb_gz1");
    let gamma_bz = challenge_q64_ext(&mut tr, b"kb_gbz");
    let gamma_knt = challenge_q64_ext(&mut tr, b"kb_gknt");
    let gamma_knw = challenge_q64_ext(&mut tr, b"kb_gknw");

    let tb0 = Instant::now();
    // Active prefix of `l_vec` covers `[0..w_offset + pi_w.m_blks * pi_w.n_in)` (`<= n2_scalars`)!
    let l_vec_len = (lay.w_offset + pi_w.m_blks * pi_w.n_in).min(lay.n2_scalars);
    debug_assert!(l_vec_len >= lay.w_offset + lay.w_packed_len);
    let mut l_vec = vec![Q64Ext::ZERO; l_vec_len];

    // 1. Left part (`T_1`): `-T_1 * c_1`
    let log_m = lay.log_m_s;
    let alpha_a_neg_ext: Vec<Vec<Q64Ext>> = (0..n_ch)
        .map(|ch| {
            let neg: [Q64Ext; S648_D] = std::array::from_fn(|i| alpha_a[ch][i].neg());
            extend_alpha_for_s648_adjoint(&neg)
        })
        .collect();
    let total_t_slots = n_ch * S648_D;
    let slot_stride = 2usize << log_m;
    let nt_l = num_threads().min(16);
    let slots_per_t = (total_t_slots.div_ceil(nt_l) + 7) & !7;
    let avx_q64 = Avx512Q64Token::try_new();
    let cs_pos_arr: Vec<[u8; 40]> = cs.iter().map(|c| c.pos).collect();
    let cs_sgn_arr: Vec<[i8; 40]> = cs.iter().map(|c| c.sgn).collect();
    talon_math::config::par_scope(|s| {
        let l_t_slice = &mut l_vec[..total_t_slots * slot_stride];
        let aext_ref = &alpha_a_neg_ext;
        let cs_ref = &cs;
        let pos_ref = &cs_pos_arr;
        let sgn_ref = &cs_sgn_arr;
        let ms = lay.m_s;
        for (ti, chunk) in l_t_slice.chunks_mut(slots_per_t * slot_stride).enumerate() {
            let slot0 = ti * slots_per_t;
            s.spawn(move || {
                let n_sl = chunk.len() / slot_stride;
                let mut ds = 0usize;
                if let Some(avx) = avx_q64 {
                    while ds + 8 <= n_sl {
                        let g_slot = slot0 + ds;
                        let ch = g_slot / S648_D;
                        let c = g_slot - ch * S648_D;
                        if c + 8 <= S648_D {
                            avx.adj_t_8cols(
                                &aext_ref[ch],
                                c,
                                pos_ref,
                                sgn_ref,
                                &mut chunk[ds * slot_stride..(ds + 8) * slot_stride],
                                ms,
                            );
                            ds += 8;
                            continue;
                        }
                        break;
                    }
                }
                while ds < n_sl {
                    let g_slot = slot0 + ds;
                    let ch = g_slot / S648_D;
                    let c = g_slot - ch * S648_D;
                    let aext = &aext_ref[ch];
                    let off0 = ds * slot_stride;
                    let off1 = off0 + ms;
                    for j in 0..ms {
                        let cj = &cs_ref[j];
                        let mut acc = Q64ExtAcc::ZERO;
                        for t in 0..cj.pos.len() {
                            let k = cj.pos[t] as usize;
                            let sg = cj.sgn[t] as i64;
                            let signed_s = if (k & 1) == 0 { sg } else { -sg };
                            let v = aext[(k << 2) + c];
                            if signed_s > 0 {
                                acc.add_assign(v);
                            } else {
                                acc.add_assign(v.neg());
                            }
                        }
                        let val = acc.finalize();
                        chunk[off0 + j] = val;
                        chunk[off1 + j] = mul_base_u64(val, B8_BASE);
                    }
                    ds += 1;
                }
            });
        }
    });
    let tb1 = Instant::now();

    // 2. Right part (`w_1`): `A_1 * w_1` + `gamma_e * E * w_1`
    //    Uses 50-bit Crandall IFMA 648-pt exact $S_{648}$ trace-adjoint (replaces 2048-pt Goldilocks!)
    //    tiled in `R_TILE = 128` rows (`1.3 MiB` L3-resident temp instead of `40.5 MiB`!)
    let u_ntts: Vec<_> = (0..n_ch)
        .map(|ch| {
            params
                .exact64
                .p0
                .transform_alpha_adjoint_6limbs(&alpha_a[ch])
        })
        .collect();
    let alpha_e_scaled: [Q64Ext; R162_D] = std::array::from_fn(|i| alpha_e[i].mul(gamma_e));
    let alpha_e_ext = extend_alpha_r162_q64(&alpha_e_scaled);
    let mut ae_c0 = [0u64; 2 * R162_D];
    let mut ae_c1 = [0u64; 2 * R162_D];
    for i in 0..(2 * R162_D) {
        ae_c0[i] = alpha_e_ext[i].c0;
        ae_c1[i] = alpha_e_ext[i].c1;
    }

    const R_TILE: usize = 128;
    let w_sc_len = S648_D << log_r;
    let c_per_t = S648_D.div_ceil(nt_l);
    let mut rho_tile_base = 0usize;
    while rho_tile_base < rs {
        let tile_len = R_TILE.min(rs - rho_tile_base);
        let tile_rows: Vec<[Q64Ext; S648_D]> = par_map_range(tile_len, |dr| {
            let rho = rho_tile_base + dr;
            let mut a_refs: [&[i16; S648_D]; 6] = [&params.a1.coeffs[0][0]; 6];
            for ps in 0..NP {
                for k in 0..KAPPA_S {
                    a_refs[ps * KAPPA_S + k] = &params.a1.coeffs[ps][rho * KAPPA_S + k];
                }
            }
            let mut row_w = params
                .exact64
                .p0
                .eval_adjoint_row_q64(&u_ntts, &a_refs[..n_ch]);
            for u in 0..4 {
                let er = eq_row_sub[rho * 4 + u];
                if er.is_zero() {
                    continue;
                }
                let mut bits = [0usize; R162_D];
                let mut nb = 0usize;
                for wi in 0..3 {
                    let mut word = er.w[wi];
                    let base_b = wi * 64;
                    while word != 0 {
                        bits[nb] = base_b + word.trailing_zeros() as usize;
                        nb += 1;
                        word &= word - 1;
                    }
                }
                if let Some(avx) = avx_q64 {
                    avx.add_alpha_e_row_weights(&ae_c0, &ae_c1, &bits[..nb], &mut row_w, u);
                    continue;
                }
                for c in 0..R162_D {
                    let mut acc = Q64ExtAcc::ZERO;
                    for &bit in &bits[..nb] {
                        acc.add_assign(alpha_e_ext[bit + c]);
                    }
                    let v = acc.finalize();
                    let signed_v = if (c & 1) == 0 { v } else { v.neg() };
                    row_w[(c << 2) + u] = row_w[(c << 2) + u].add(signed_v);
                }
            }
            row_w
        });
        talon_math::config::par_scope(|s| {
            let l_w_slice = &mut l_vec[lay.w_offset..lay.w_offset + w_sc_len];
            let tr_ref = &tile_rows;
            for (ti, chunk) in l_w_slice.chunks_mut(c_per_t << log_r).enumerate() {
                let c0 = ti * c_per_t;
                s.spawn(move || {
                    let n_c = chunk.len() >> log_r;
                    for dc in 0..n_c {
                        let c = c0 + dc;
                        let off = (dc << log_r) + rho_tile_base;
                        for dr in 0..tile_len {
                            chunk[off + dr] = tr_ref[dr][c];
                        }
                    }
                });
            }
        });
        rho_tile_base += tile_len;
    }

    // 3. Packed `z1_bits` region (`[w_offset + z1_offset .. + z1_len)`):
    //    `gamma_bz * B_z^T alpha_bz - gamma_e * c_1^T alpha_e + gamma_z1 * eq_col^T alpha_z1`
    let z1_abs = lay.w_offset + lay.z1_offset;
    let alpha_bz_scaled: Vec<Q64Ext> = alpha_bz.iter().map(|&x| x.mul(gamma_bz)).collect();
    params
        .b_z
        .expand_transpose_into_q64(&alpha_bz_scaled, &mut l_vec[z1_abs..z1_abs + lay.z1_len]);
    let alpha_z1_scaled: [Q64Ext; R162_D] = std::array::from_fn(|i| alpha_z1[i].mul(gamma_z1));
    let alpha_z1_ext = extend_alpha_r162_q64(&alpha_z1_scaled);
    let ms = lay.m_s;
    let eq_col_bits: Vec<(Vec<usize>, usize)> = eq_col
        .iter()
        .map(|ec| {
            let mut bits = Vec::with_capacity(90);
            for wi in 0..3 {
                let mut w = ec.w[wi];
                let base_b = wi * 64;
                while w != 0 {
                    bits.push(base_b + w.trailing_zeros() as usize);
                    w &= w - 1;
                }
            }
            let n = bits.len();
            (bits, n)
        })
        .collect();
    par_for_chunks_mut(&mut l_vec[z1_abs..z1_abs + R162_D * ms], ms, |c, row| {
        for j in 0..ms {
            let cj = &cs[j];
            let mut acc_cz = Q64ExtAcc::ZERO;
            for t in 0..cj.pos.len() {
                let v = alpha_e_ext[cj.pos[t] as usize + c];
                // `-gamma_e * c_1[j] * z_1[j]`
                if cj.sgn[t] > 0 {
                    acc_cz.add_assign(v.neg());
                } else {
                    acc_cz.add_assign(v);
                }
            }
            let mut acc_ez = Q64ExtAcc::ZERO;
            let (bits, _) = &eq_col_bits[j];
            for &b in bits {
                acc_ez.add_assign(alpha_z1_ext[b + c]);
            }
            row[j] = row[j].add(acc_cz.finalize()).add(acc_ez.finalize());
        }
    });

    // 4. Packed `q_hat`, `s_hat`, `s_z1_hat` regions (`<= 17K` scalars -> `< 0.05 ms`!)
    let q_abs = lay.w_offset + lay.q_offset;
    for ps in 0..NP {
        let p_u = S648_PRIMES[p_idx[ps]] as u64;
        for k in 0..KAPPA_S {
            let ch = ps * KAPPA_S + k;
            for c in 0..S648_D {
                let base = q_abs + (ch * S648_D + c) * PACK_DIGITS;
                let neg_a_p = mul_base_u64(alpha_a[ch][c].neg(), p_u);
                for (l, &pw) in PACK_POWS.iter().enumerate() {
                    l_vec[base + l] = mul_base_u64(neg_a_p, pw);
                }
            }
        }
    }
    let s_abs = lay.w_offset + lay.s_offset;
    for (c, &ae_s) in alpha_e_scaled.iter().enumerate() {
        let base = s_abs + c * PACK_DIGITS;
        let neg_2a = ae_s.add(ae_s).neg();
        for (l, &pw) in PACK_POWS.iter().enumerate() {
            l_vec[base + l] = mul_base_u64(neg_2a, pw);
        }
    }
    let sz1_abs = lay.w_offset + lay.sz1_offset;
    for (c, &az_s) in alpha_z1_scaled.iter().enumerate() {
        let base = sz1_abs + c * PACK_DIGITS;
        let neg_2a = az_s.add(az_s).neg();
        for (l, &pw) in PACK_POWS.iter().enumerate() {
            l_vec[base + l] = mul_base_u64(neg_2a, pw);
        }
    }
    let tb2 = Instant::now();

    // 5. `Bin1_2L` linear terms on left & right partitions
    pi_t.add_scaled_transpose_into_q64(&mut l_vec[..lay.w_offset], &eta_t, gamma_knt);
    pi_w.add_scaled_transpose_into_q64(&mut l_vec[lay.w_offset..], &eta_w, gamma_knw);
    let to6 = Instant::now();

    let (bridge1_sc, r_b1) = prove_deg2_q64_small_active(
        w_half.as_split_sumcheck(&state.t_half, lay.w_offset),
        l_vec,
        lay.log_n2,
        &mut tr,
        b"kb_b1",
    );
    let stage2_eval = bridge1_sc.final_a;
    let stage2_seed = tr.challenge_seed(b"kb_s2_seed");
    let to7 = Instant::now();

    let stage2_proof = open_split_view_with_seed(
        &params.stage2,
        &state.left_stage2,
        &right_stage2,
        FlatWitness::I8(&state.t_half),
        w_half.as_flat_witness(),
        lay.left_cols,
        &r_b1,
        stage2_eval,
        &stage2_seed,
        &cfg,
    );
    let to8 = Instant::now();

    let prof = OpenProfile {
        z1_ms: (to1 - to0).as_secs_f64() * 1e3,
        fold_ms: (to2 - to1).as_secs_f64() * 1e3,
        quot_ms: (to3 - to2).as_secs_f64() * 1e3,
        s_lift_ms: (to4 - to3).as_secs_f64() * 1e3,
        stage2_right_kn_ms: (to5 - to4).as_secs_f64() * 1e3,
        build_l_adj_t_ms: (tb1 - tb0).as_secs_f64() * 1e3,
        build_l_w_row_ms: (tb2 - tb1).as_secs_f64() * 1e3,
        build_l_kn_ms: (to6 - tb2).as_secs_f64() * 1e3,
        bridge1_sc_ms: (to7 - to6).as_secs_f64() * 1e3,
        stage2_open_ms: (to8 - to7).as_secs_f64() * 1e3,
        total_ms: (to8 - to0).as_secs_f64() * 1e3,
    };

    let proof = KestrelBinProof {
        u_z,
        u_right,
        y_t_nonce: pi_t.nonce,
        y_t_bin1,
        y_w_nonce: pi_w.nonce,
        y_w_bin1,
        bridge1_sc,
        stage2_eval,
        stage2_proof,
    };
    (proof, prof)
}

pub(crate) fn verify_inner<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    commitment: &KestrelBinCommitment,
    r_query: &[F2_162],
    claim: F2_162,
    proof: &KestrelBinProof<KAPPA_S, NP>,
) -> Result<(), VerifyError> {
    let lay = &params.layout;
    let p_idx = prime_indices::<NP>();
    if r_query.len() != lay.mu_elems {
        return Err(VerifyError::InvalidDimension("r_query length mismatch"));
    }
    if !r_query.iter().all(|&ri| is_canon_f2_162(ri)) || !is_canon_f2_162(claim) {
        return Err(VerifyError::InvalidDimension(
            "non-canonical F2_162 query or claim",
        ));
    }
    if proof.u_z.kappa() != params.b_z.kappa || !proof.u_z.is_canonical() {
        return Err(VerifyError::InvalidDimension(
            "u_z rank or canonicality mismatch",
        ));
    }
    if commitment.u_left.kappa() != params.stage2.commit_kappa()
        || !commitment.u_left.is_canonical()
        || proof.u_right.kappa() != params.stage2.commit_kappa()
        || !proof.u_right.is_canonical()
    {
        return Err(VerifyError::InvalidDimension(
            "commitment or u_right rank/canonicality mismatch",
        ));
    }
    if proof.stage2_eval.c0 >= Q64_P || proof.stage2_eval.c1 >= Q64_P {
        return Err(VerifyError::InvalidDimension("non-canonical stage2_eval"));
    }
    if proof.y_t_bin1.len() != BIN1_OUT || proof.y_w_bin1.len() != BIN1_OUT {
        return Err(VerifyError::InvalidDimension(
            "Bin1_2L projection length mismatch",
        ));
    }

    let mut tr = Transcript::new(b"talon_kestrel_bin_split_v3");
    tr.absorb_bytes(b"kb_params_digest", &params.params_digest());
    commitment.u_left.absorb_into(b"kb_ul", &mut tr);
    for &ri in r_query {
        ri.absorb_into(b"kb_rq", &mut tr);
    }
    claim.absorb_into(b"kb_claim", &mut tr);

    // CRIT-1: absorb pre-challenge `u_z` strictly before sampling `cs`!
    proof.u_z.absorb_into(b"kb_uz", &mut tr);
    let cs = Challenge162Signed::sample_vec(&mut tr, b"kb_c1", lay.m_s);

    proof.u_right.absorb_into(b"kb_ur", &mut tr);
    let t_s1 = tr.challenge_seed(b"kb_pit");
    let t_s2 = tr.challenge_seed(b"kb_pit");
    let pi_t = Bin1Proj2Level::try_from_seed_and_nonce(
        t_s1,
        t_s2,
        proof.y_t_nonce,
        lay.t_len,
        lay.n2_scalars,
    )
    .ok_or(VerifyError::NormBoundExceeded(
        "y_t_bin1 nonce exceeds BIN1_MAX_NONCE",
    ))?;
    tr.absorb_bytes(b"kb_pit_nonce", &proof.y_t_nonce.to_le_bytes());
    check_bin1_2l_norm(&proof.y_t_bin1, params.beta_t, "y_t_bin1 L2 norm exceeded")?;
    absorb_kn_y(b"kb_yt", &proof.y_t_bin1, &mut tr);

    let w_s1 = tr.challenge_seed(b"kb_piw");
    let w_s2 = tr.challenge_seed(b"kb_piw");
    let pi_w = Bin1Proj2Level::try_from_seed_and_nonce(
        w_s1,
        w_s2,
        proof.y_w_nonce,
        lay.w_packed_len,
        lay.n2_scalars,
    )
    .ok_or(VerifyError::NormBoundExceeded(
        "y_w_bin1 nonce exceeds BIN1_MAX_NONCE",
    ))?;
    tr.absorb_bytes(b"kb_piw_nonce", &proof.y_w_nonce.to_le_bytes());
    check_bin1_2l_norm(&proof.y_w_bin1, params.beta_w, "y_w_bin1 L2 norm exceeded")?;
    absorb_kn_y(b"kb_yw", &proof.y_w_bin1, &mut tr);

    let n_ch = KAPPA_S * NP;
    let mut alpha_a = vec![[Q64Ext::ZERO; S648_D]; n_ch];
    for ch in 0..n_ch {
        let v = challenge_q64_ext_vec(&mut tr, b"kb_aa", S648_D);
        alpha_a[ch].copy_from_slice(&v);
    }
    let alpha_e_vec = challenge_q64_ext_vec(&mut tr, b"kb_ae", R162_D);
    let mut alpha_e = [Q64Ext::ZERO; R162_D];
    alpha_e.copy_from_slice(&alpha_e_vec);
    let alpha_z1_vec = challenge_q64_ext_vec(&mut tr, b"kb_az1", R162_D);
    let mut alpha_z1 = [Q64Ext::ZERO; R162_D];
    alpha_z1.copy_from_slice(&alpha_z1_vec);
    let alpha_bz = challenge_q64_ext_vec(&mut tr, b"kb_abz", params.b_z.kappa * R128_D);
    let eta_t = challenge_q64_ext_vec(&mut tr, b"kb_etat", BIN1_OUT);
    let eta_w = challenge_q64_ext_vec(&mut tr, b"kb_etaw", BIN1_OUT);

    let gamma_e = challenge_q64_ext(&mut tr, b"kb_ge");
    let gamma_z1 = challenge_q64_ext(&mut tr, b"kb_gz1");
    let gamma_bz = challenge_q64_ext(&mut tr, b"kb_gbz");
    let gamma_knt = challenge_q64_ext(&mut tr, b"kb_gknt");
    let gamma_knw = challenge_q64_ext(&mut tr, b"kb_gknw");

    let mut claim_dot = Q64ExtAcc::ZERO;
    for (i, &az) in alpha_z1.iter().enumerate() {
        if ((claim.w[i >> 6] >> (i & 63)) & 1) != 0 {
            claim_dot.add_assign(az);
        }
    }
    let rhs = gamma_z1
        .mul(claim_dot.finalize())
        .add(gamma_bz.mul(proof.u_z.dot_q64_ext(&alpha_bz)))
        .add(gamma_knt.mul(dot_eta_y(&eta_t, &proof.y_t_bin1)))
        .add(gamma_knw.mul(dot_eta_y(&eta_w, &proof.y_w_bin1)));

    let (r_b1, final_a, final_claim) =
        verify_deg2_q64(rhs, lay.log_n2, &proof.bridge1_sc, &mut tr, b"kb_b1")
            .map_err(VerifyError::Bridge1SumcheckFailed)?;
    if final_a != proof.stage2_eval {
        return Err(VerifyError::Bridge1FinalEvalMismatch);
    }
    let stage2_seed = tr.challenge_seed(b"kb_s2_seed");

    let cfg = ProverConfig::with_threads(num_threads());

    // Overlap Stage-1 linear form evaluation `L~(r_b1)` with Stage-2 Kestrel PCS verification!
    let (s2_res, expected_b) = par_join(
        || {
            verify_split_prefix_with_seed(
                &params.stage2,
                &commitment.u_left,
                &proof.u_right,
                lay.left_cols,
                &r_b1,
                proof.stage2_eval,
                &proof.stage2_proof,
                &stage2_seed,
                &cfg,
            )
        },
        || {
            let log_m = lay.log_m_s;
            let eq_m = build_eq_table_q64_lsb(&r_b1[..log_m]);
            let eq_t_slot = build_eq_table_q64_lsb(&r_b1[log_m..]);

            let mut c_bar = [Q64ExtAcc::ZERO; R162_D];
            for (j, cj) in cs.iter().enumerate() {
                let eq_j = eq_m[j];
                for t in 0..cj.pos.len() {
                    let k = cj.pos[t] as usize;
                    let s = cj.sgn[t] as i64;
                    let signed_s = if (k & 1) == 0 { s } else { -s };
                    if signed_s > 0 {
                        c_bar[k].add_assign(eq_j);
                    } else {
                        c_bar[k].add_assign(eq_j.neg());
                    }
                }
            }
            let c_bar_fin: [Q64Ext; R162_D] = std::array::from_fn(|k| c_bar[k].finalize());

            // 1. `-T_1 * c_1` contribution (parallelized across channels & coefficient chunks!)
            let tc_chunks_per_ch = (num_threads() / n_ch).clamp(1, 4);
            let tc_c_step = S648_D.div_ceil(tc_chunks_per_ch);
            let tc_parts: Vec<Q64Ext> = par_map_range(n_ch * tc_chunks_per_ch, |tid| {
                let ch = tid / tc_chunks_per_ch;
                let sub = tid % tc_chunks_per_ch;
                let c_lo = sub * tc_c_step;
                let c_hi = (c_lo + tc_c_step).min(S648_D);
                if c_lo >= c_hi {
                    return Q64Ext::ZERO;
                }
                let neg_a: [Q64Ext; S648_D] = std::array::from_fn(|i| alpha_a[ch][i].neg());
                let aext = extend_alpha_for_s648_adjoint(&neg_a);
                let mut s_ch = Q64ExtAcc::ZERO;
                for c in c_lo..c_hi {
                    let slot0 = (ch * S648_D + c) * 2;
                    let wt = eq_t_slot[slot0].add(mul_base_u64(eq_t_slot[slot0 + 1], B8_BASE));
                    if wt.is_zero() {
                        continue;
                    }
                    let mut inner = Q64ExtAcc::ZERO;
                    for (k, &cb) in c_bar_fin.iter().enumerate() {
                        if !cb.is_zero() {
                            inner.add_mul(cb, aext[(k << 2) + c]);
                        }
                    }
                    s_ch.add_mul(wt, inner.finalize());
                }
                s_ch.finalize()
            });
            let mut eval_tc = Q64Ext::ZERO;
            for v in tc_parts {
                eval_tc = eval_tc.add(v);
            }

            // 2. `A_1 * w_1` contribution (parallelized across ALL cores for `a_bar` AND `conv`!)
            let log_r = lay.log_r_s;
            let eq_r = build_eq_table_q64_lsb(&r_b1[..log_r]);
            let eq_w_slot = build_eq_table_q64_lsb(&r_b1[log_r..]);
            let e_slot_w: [Q64Ext; S648_D] =
                std::array::from_fn(|c| eq_w_slot[lay.w_base_slot + c]);

            let r_splits = (num_threads() * 2 / n_ch).clamp(1, 8).min(lay.r_s);
            let r_step = lay.r_s.div_ceil(r_splits);
            let ifma_tok = Avx512IfmaToken::try_new();
            let a_bar_parts: Vec<[Q64Ext; S648_D]> = par_map_range(n_ch * r_splits, |tid| {
                let ch = tid / r_splits;
                let sub = tid % r_splits;
                let r_lo = sub * r_step;
                let r_hi = (r_lo + r_step).min(lay.r_s);
                let ps = ch / KAPPA_S;
                let k = ch % KAPPA_S;
                if let Some(tok) = ifma_tok {
                    let mut out = [Q64Ext::ZERO; S648_D];
                    tok.s648_a_bar_chunk(
                        &params.a1.coeffs[ps],
                        &eq_r,
                        r_lo,
                        r_hi,
                        KAPPA_S,
                        k,
                        &mut out,
                    );
                    return out;
                }
                let mut accs = [Q64ExtAcc::ZERO; S648_D];
                for rho in r_lo..r_hi {
                    let er = eq_r[rho];
                    let a_poly = &params.a1.coeffs[ps][rho * KAPPA_S + k];
                    for c in 0..S648_D {
                        let av = a_poly[c] as i64;
                        if av != 0 {
                            accs[c].add_scaled_i64(er, av);
                        }
                    }
                }
                std::array::from_fn(|i| accs[i].finalize())
            });
            let a_bars: Vec<[Q64Ext; S648_D]> = (0..n_ch)
                .map(|ch| {
                    let mut out = a_bar_parts[ch * r_splits];
                    for sub in 1..r_splits {
                        let p = &a_bar_parts[ch * r_splits + sub];
                        for c in 0..S648_D {
                            out[c] = out[c].add(p[c]);
                        }
                    }
                    out
                })
                .collect();

            let conv_splits = (num_threads() / n_ch).clamp(1, 4);
            let conv_step = S648_D.div_ceil(conv_splits);
            let aw_parts: Vec<Q64Ext> = par_map_range(n_ch * conv_splits, |tid| {
                let ch = tid / conv_splits;
                let sub = tid % conv_splits;
                let a_lo = sub * conv_step;
                let a_hi = (a_lo + conv_step).min(S648_D);
                if a_lo >= a_hi {
                    return Q64Ext::ZERO;
                }
                let aext = extend_alpha_for_s648_adjoint(&alpha_a[ch]);
                let a_bar = &a_bars[ch];
                let mut conv = [Q64ExtAcc::ZERO; 2 * S648_D];
                for (a, &ab) in a_bar[a_lo..a_hi].iter().enumerate() {
                    if ab.is_zero() {
                        continue;
                    }
                    let a_abs = a_lo + a;
                    for c in 0..S648_D {
                        conv[a_abs + c].add_mul(ab, e_slot_w[c]);
                    }
                }
                let mut dot = Q64ExtAcc::ZERO;
                for m in a_lo..(a_hi + S648_D - 1) {
                    dot.add_mul(aext[m], conv[m].finalize());
                }
                dot.finalize()
            });
            let mut eval_aw = Q64Ext::ZERO;
            for v in aw_parts {
                eval_aw = eval_aw.add(v);
            }

            // 3. Binary-eval `gamma_e * E * w_1` (parallelized across `rho` chunks!)
            let eq_row_sub = build_eq_table_f2_162_lsb(&r_query[..2 + lay.log_r_s]);
            let alpha_e_ext = extend_alpha_r162_q64(&alpha_e);
            let ew_chunks = num_threads().min(lay.r_s).max(1);
            let ew_step = lay.r_s.div_ceil(ew_chunks);
            let e_bar_parts: Vec<[[Q64Ext; R162_D]; 4]> = par_map_range(ew_chunks, |ci| {
                let r_lo = ci * ew_step;
                let r_hi = (r_lo + ew_step).min(lay.r_s);
                let mut acc = [[Q64ExtAcc::ZERO; R162_D]; 4];
                for rho in r_lo..r_hi {
                    let er_q = eq_r[rho];
                    for u in 0..4 {
                        let er = eq_row_sub[rho * 4 + u];
                        if er.is_zero() {
                            continue;
                        }
                        for wi in 0..3 {
                            let mut word = er.w[wi];
                            let base_b = wi * 64;
                            while word != 0 {
                                let b = base_b + word.trailing_zeros() as usize;
                                word &= word - 1;
                                acc[u][b].add_assign(er_q);
                            }
                        }
                    }
                }
                std::array::from_fn(|u| std::array::from_fn(|b| acc[u][b].finalize()))
            });
            let mut e_bar_u = [[Q64Ext::ZERO; R162_D]; 4];
            for p in e_bar_parts {
                for u in 0..4 {
                    for b in 0..R162_D {
                        e_bar_u[u][b] = e_bar_u[u][b].add(p[u][b]);
                    }
                }
            }
            let mut eval_ew = Q64ExtAcc::ZERO;
            for (u, eb) in e_bar_u.iter().enumerate() {
                let mut w_c = [Q64Ext::ZERO; R162_D];
                for (c, wc) in w_c.iter_mut().enumerate() {
                    let v = e_slot_w[(c << 2) + u];
                    *wc = if (c & 1) == 0 { v } else { v.neg() };
                }
                let mut conv = [Q64ExtAcc::ZERO; 2 * R162_D];
                for (b, &e) in eb.iter().enumerate() {
                    if e.is_zero() {
                        continue;
                    }
                    for (c, &wcv) in w_c.iter().enumerate() {
                        conv[b + c].add_mul(e, wcv);
                    }
                }
                for m in 0..(2 * R162_D) {
                    eval_ew.add_mul(alpha_e_ext[m], conv[m].finalize());
                }
            }
            let eval_ew_scaled = gamma_e.mul(eval_ew.finalize());

            // 4. Packed `z1_bits`: `gamma_bz * B_z^T alpha_bz - gamma_e * c_1 * z_1 + gamma_z1 * eq_col * z_1`
            let z1_abs = lay.w_offset + lay.z1_offset;
            let eq_coeff_b1 = build_eq_table_q64_lsb(&r_b1[..R128_LOG_D]);
            let eq_z1_poly =
                eval_eq_range_q64_lsb(&r_b1[R128_LOG_D..], z1_abs / R128_D, lay.z1_polys);
            let eval_bz = gamma_bz.mul(params.b_z.eval_transpose_with_eq_q64(
                &alpha_bz,
                &eq_z1_poly,
                &eq_coeff_b1,
                None,
            ));

            let z1_base_slot = z1_abs >> log_m;
            let e_slot_z1 = &eq_t_slot[z1_base_slot..z1_base_slot + R162_D];
            let c_bar_r162: [Q64Ext; R162_D] = std::array::from_fn(|k| {
                if (k & 1) == 0 {
                    c_bar_fin[k]
                } else {
                    c_bar_fin[k].neg()
                }
            });
            let mut conv_cz = [Q64ExtAcc::ZERO; 2 * R162_D];
            for (k, &cb) in c_bar_r162.iter().enumerate() {
                if cb.is_zero() {
                    continue;
                }
                for (c, &es) in e_slot_z1.iter().enumerate() {
                    conv_cz[k + c].add_mul(cb, es);
                }
            }
            let mut dot_cz = Q64ExtAcc::ZERO;
            for m in 0..(2 * R162_D) {
                dot_cz.add_mul(alpha_e_ext[m], conv_cz[m].finalize());
            }
            let eval_cz = gamma_e.mul(dot_cz.finalize()).neg();

            let eq_col = build_eq_table_f2_162_lsb(&r_query[2 + lay.log_r_s..]);
            let mut eq_col_bar = [Q64ExtAcc::ZERO; R162_D];
            for (j, ec) in eq_col.iter().enumerate() {
                if ec.is_zero() {
                    continue;
                }
                let ej = eq_m[j];
                for wi in 0..3 {
                    let mut word = ec.w[wi];
                    let base_b = wi * 64;
                    while word != 0 {
                        let b = base_b + word.trailing_zeros() as usize;
                        word &= word - 1;
                        eq_col_bar[b].add_assign(ej);
                    }
                }
            }
            let alpha_z1_ext = extend_alpha_r162_q64(&alpha_z1);
            let mut conv_eqz = [Q64ExtAcc::ZERO; 2 * R162_D];
            for (b, ecb) in eq_col_bar.iter().enumerate() {
                let eb = ecb.finalize();
                if eb.is_zero() {
                    continue;
                }
                for (c, &es) in e_slot_z1.iter().enumerate() {
                    conv_eqz[b + c].add_mul(eb, es);
                }
            }
            let mut dot_eqz = Q64ExtAcc::ZERO;
            for m in 0..(2 * R162_D) {
                dot_eqz.add_mul(alpha_z1_ext[m], conv_eqz[m].finalize());
            }
            let eval_eqz = gamma_z1.mul(dot_eqz.finalize());

            // 5. Packed `q_hat`, `s_hat`, `s_z1_hat` evaluations
            let pack_start = lay.w_offset + lay.q_offset;
            let pack_len = lay.w_packed_len - lay.q_offset;
            let eq_pack = eval_eq_range_q64_lsb(&r_b1, pack_start, pack_len);
            let mut eval_pack = Q64ExtAcc::ZERO;
            for ps in 0..NP {
                let p_u = S648_PRIMES[p_idx[ps]] as u64;
                for k in 0..KAPPA_S {
                    let ch = ps * KAPPA_S + k;
                    for c in 0..S648_D {
                        let off = (ch * S648_D + c) * PACK_DIGITS;
                        let mut g_eq = Q64Ext::ZERO;
                        for (l, &pw) in PACK_POWS.iter().enumerate() {
                            g_eq = g_eq.add(mul_base_u64(eq_pack[off + l], pw));
                        }
                        eval_pack.add_mul(mul_base_u64(alpha_a[ch][c].neg(), p_u), g_eq);
                    }
                }
            }
            let s_rel = lay.s_offset - lay.q_offset;
            for (c, &ae) in alpha_e.iter().enumerate() {
                let off = s_rel + c * PACK_DIGITS;
                let mut g_eq = Q64Ext::ZERO;
                for (l, &pw) in PACK_POWS.iter().enumerate() {
                    g_eq = g_eq.add(mul_base_u64(eq_pack[off + l], pw));
                }
                let neg_2a = ae.mul(gamma_e);
                eval_pack.add_mul(neg_2a.add(neg_2a).neg(), g_eq);
            }
            let sz1_rel = lay.sz1_offset - lay.q_offset;
            for (c, &az) in alpha_z1.iter().enumerate() {
                let off = sz1_rel + c * PACK_DIGITS;
                let mut g_eq = Q64Ext::ZERO;
                for (l, &pw) in PACK_POWS.iter().enumerate() {
                    g_eq = g_eq.add(mul_base_u64(eq_pack[off + l], pw));
                }
                let neg_2a = az.mul(gamma_z1);
                eval_pack.add_mul(neg_2a.add(neg_2a).neg(), g_eq);
            }

            // 6. `Bin1_2L` evaluations in parallel
            let w_blk_off = lay.w_offset / pi_w.n_in;
            let (eval_knt, eval_knw) = par_join(
                || gamma_knt.mul(pi_t.eval_transpose_at_q64_offset(&eta_t, &r_b1, 0)),
                || gamma_knw.mul(pi_w.eval_transpose_at_q64_offset(&eta_w, &r_b1, w_blk_off)),
            );

            eval_tc
                .add(eval_aw)
                .add(eval_ew_scaled)
                .add(eval_bz)
                .add(eval_cz)
                .add(eval_eqz)
                .add(eval_pack.finalize())
                .add(eval_knt)
                .add(eval_knw)
        },
    );

    if expected_b == Q64Ext::ZERO || final_a.mul(expected_b) != final_claim {
        return Err(VerifyError::Bridge1FinalEvalMismatch);
    }
    s2_res?;
    Ok(())
}
