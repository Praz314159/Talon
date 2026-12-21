//! Unified Split-Root `KestrelBin<KAPPA_S, NP>` protocol: commit, open, and verify.

use std::sync::Arc;
use std::time::Instant;

use kestrel_pcs::{
    commit_half, decompose_i64_b8, open_split, verify_split, KestrelHalfState, KestrelParams,
    KestrelProfile, KestrelProof, Q64SisNode,
};
use talon_math::config::{num_threads, par_map_range, ProverConfig};
use talon_math::field::f2_162::{
    build_eq_table_f2_162_lsb, eval_mle_f2_162_lsb, F2_162, F2_162_WIRE_BYTES, R162_D,
};
use talon_math::field::goldilocks::{gl_add_nc, gl_mul_nc, GlNtt2048, GL_N2048};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, prove_deg2_q64_small,
    verify_deg2_q64, Q64Ext, Q64ExtAcc, SumcheckProofDeg2Q64,
};
use talon_math::kn::flat::{
    absorb_kn_y, dot_eta_y, kn_y_wire_bytes, l2_norm_sq_i64, KnProjection, KN_OUT,
};
#[cfg(target_arch = "x86_64")]
use talon_math::ring::s648::{has_avx512bw, unpack_s648_bytes_to_4_f2_162_avx512};
use talon_math::ring::s648::{
    unpack_s648_bytes_to_4_f2_162, unpack_s648_to_4_r162_i64, Challenge162Signed, S648RnsNtt,
    S648_D, S648_PRIMES,
};
use talon_math::transcript::Transcript;
use talon_math::wire::packed_signed_bytes;

use crate::error::VerifyError;
use crate::exact64::ExactS648Mul64;
use crate::stage1::{
    fold_w1_streaming_1prime, fold_w1_streaming_2prime_exact, prime_indices, BinaryWitness,
    S648Ajtai,
};

pub const ELL_T: usize = 2;
pub const ELL_W: usize = 1;
const B8_BASE: u64 = 256;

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
    for m in (R162_D + 81)..(2 * R162_D) {
        ext[m] = alpha[m - 243];
    }
    ext
}

#[inline]
fn dot_alpha_s648_i64(alpha: &[Q64Ext; S648_D], poly: &[i64; S648_D]) -> Q64Ext {
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..S648_D {
        if poly[i] != 0 {
            acc.add_scaled_i64(alpha[i], poly[i]);
        }
    }
    acc.finalize()
}

#[inline]
fn mul_base_u64(a: Q64Ext, s: u64) -> Q64Ext {
    a.mul(Q64Ext::from_base(s))
}

#[inline]
fn packed_slice_est_bytes(vals: &[i64]) -> usize {
    let mx = vals.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let bits = if mx == 0 {
        2
    } else {
        (64 - mx.leading_zeros()) + 1
    };
    packed_signed_bytes(vals.len(), bits)
}

/// Geometry and Split-Root Stage-2 dimensions for `KestrelBin<KAPPA_S, NP>`.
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
    pub half_n2: usize,
    pub n2_scalars: usize,
    pub log_n2: usize,
}

impl KestrelBinLayout {
    pub fn new<const KAPPA_S: usize, const NP: usize>(mu_elems: usize) -> Self {
        assert!(mu_elems >= 10, "mu_elems >= 10 required for S648 superring packing");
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
        let half_n2 = t_len.max(w_len).next_power_of_two().max(1usize << 18);
        let n2_scalars = half_n2 * 2;
        let log_n2 = n2_scalars.trailing_zeros() as usize;
        let w_offset = half_n2;
        let w_base_slot = w_offset >> log_r_s;

        Self {
            n_elems,
            mu_elems,
            n_s,
            r_s,
            m_s,
            log_r_s,
            log_m_s,
            t_len,
            w_offset,
            w_base_slot,
            w_len,
            half_n2,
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
    pub gl2048: Arc<GlNtt2048>,
    pub a1: S648Ajtai<KAPPA_S, NP>,
    pub stage2: KestrelParams,
    pub beta_t: u128,
    pub beta_w: u128,
}

impl<const KAPPA_S: usize, const NP: usize> KestrelBinParams<KAPPA_S, NP> {
    pub fn setup(mu_elems: usize, profile: KestrelProfile, seed: &[u8; 32]) -> Self {
        Self::setup_with_tail_mode(mu_elems, profile, seed, kestrel_pcs::TailMode::Q64)
    }

    /// Setup `KestrelBin` with the `~47 KiB` `TailMode::Ultra` Stage 2–4 backend (`~66–77 KiB` total proofs!).
    pub fn setup_ultra(mu_elems: usize, profile: KestrelProfile, seed: &[u8; 32]) -> Self {
        Self::setup_with_tail_mode(mu_elems, profile, seed, kestrel_pcs::TailMode::Ultra)
    }

    /// Setup `KestrelBin` with an explicit Stage 2–4 [`kestrel_pcs::TailMode`].
    pub fn setup_with_tail_mode(
        mu_elems: usize,
        profile: KestrelProfile,
        seed: &[u8; 32],
        tail_mode: kestrel_pcs::TailMode,
    ) -> Self {
        let layout = KestrelBinLayout::new::<KAPPA_S, NP>(mu_elems);
        let rns = Arc::new(S648RnsNtt::new());
        let exact64 = Arc::new(ExactS648Mul64::new());
        let gl2048 = Arc::new(GlNtt2048::new());
        let domain = 0xB000 + ((KAPPA_S as u64) << 8) + (NP as u64);
        let a1 = S648Ajtai::<KAPPA_S, NP>::setup(rns.clone(), seed, domain, layout.r_s);
        let stage2 =
            KestrelParams::setup_with_tail_mode(seed, layout.n2_scalars, profile, 2, None, tail_mode);
        let beta_t = (128.0 * (layout.t_len as f64).sqrt()).ceil() as u128;
        let w_scale = (4.5 * (layout.m_s as f64).sqrt()).max(40.0);
        let beta_w = (w_scale * (layout.w_len as f64).sqrt()).ceil() as u128;
        Self {
            layout,
            rns,
            exact64,
            gl2048,
            a1,
            stage2,
            beta_t,
            beta_w,
        }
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

/// Prover commitment state (holds `T_1` and the precomputed Split-Root Stage-2 left half).
pub struct KestrelBinCommitState<const KAPPA_S: usize, const NP: usize> {
    pub commitment: KestrelBinCommitment,
    pub t_cols: Vec<[[[i16; S648_D]; KAPPA_S]; NP]>,
    pub t_half: Vec<i64>,
    pub left_stage2: KestrelHalfState,
}

/// Complete opening proof of `KestrelBin<KAPPA_S, NP>`.
#[derive(Clone, Debug)]
pub struct KestrelBinProof<const KAPPA_S: usize, const NP: usize> {
    pub z1: Vec<F2_162>,
    pub q_quot: [[[i64; S648_D]; KAPPA_S]; NP],
    pub s_lift: [i64; R162_D],
    pub u_right: Q64SisNode,
    pub y_t_kn: Vec<i64>,
    pub y_w_kn: Vec<i64>,
    pub bridge1_sc: SumcheckProofDeg2Q64,
    pub stage2_eval: Q64Ext,
    pub stage2_proof: KestrelProof,
}

impl<const KAPPA_S: usize, const NP: usize> KestrelBinProof<KAPPA_S, NP> {
    /// Analytical wire-size estimate in bytes (compare directly against `self.to_bytes().len()`).
    pub fn estimated_wire_bytes(&self, params: &KestrelBinParams<KAPPA_S, NP>) -> usize {
        let mut total = self.z1.len() * F2_162_WIRE_BYTES;
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                total += packed_slice_est_bytes(&self.q_quot[ps][k]);
            }
        }
        total += packed_slice_est_bytes(&self.s_lift);
        total += self.u_right.wire_bytes();
        total += kn_y_wire_bytes(
            KnProjection::completeness_factor(params.layout.t_len) * params.beta_t,
        );
        total += kn_y_wire_bytes(
            KnProjection::completeness_factor(params.layout.w_len) * params.beta_w,
        );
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

    let n_col_blks = (lay.m_s + 7) / 8;
    let blk_results: Vec<Vec<[[[i16; S648_D]; KAPPA_S]; NP]>> = par_map_range(n_col_blks, |b| {
        let j_start = b * 8;
        let n_cols = (lay.m_s - j_start).min(8);
        params.a1.commit_col_block(witness, lay.r_s, j_start, n_cols)
    });
    let t1 = Instant::now();

    let mut t_cols = Vec::with_capacity(lay.m_s);
    for mut blk in blk_results {
        t_cols.append(&mut blk);
    }

    let mut t_half = vec![0i64; lay.half_n2];
    let log_m = lay.log_m_s;
    let mut ds = [0i64; 2];
    for ps in 0..NP {
        for k in 0..KAPPA_S {
            let ch = ps * KAPPA_S + k;
            for c in 0..S648_D {
                let slot0 = (ch * S648_D + c) * 2;
                let off0 = slot0 << log_m;
                let off1 = (slot0 + 1) << log_m;
                for j in 0..lay.m_s {
                    decompose_i64_b8(t_cols[j][ps][k][c] as i64, 2, &mut ds);
                    t_half[off0 + j] = ds[0];
                    t_half[off1 + j] = ds[1];
                }
            }
        }
    }
    let t2 = Instant::now();
    // Respect current scoped thread count from outer `with_threads`
    let cfg = ProverConfig::with_threads(num_threads());
    let left_stage2 = commit_half(&params.stage2, &t_half, &cfg);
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
    let mut tr = Transcript::new(b"talon_kestrel_bin_split");
    state.commitment.u_left.absorb_into(b"kb_ul", &mut tr);
    for &ri in r_query {
        ri.absorb_into(b"kb_rq", &mut tr);
    }
    claim.absorb_into(b"kb_claim", &mut tr);

    let eq_row_sub = build_eq_table_f2_162_lsb(&r_query[..2 + lay.log_r_s]);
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
        BinaryWitness::PackedS648(pk) => par_map_range(lay.m_s, |j| {
            let col = &pk[j * lay.r_s..(j + 1) * lay.r_s];
            #[cfg(target_arch = "x86_64")]
            if has_avx512bw() {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
                unsafe fn z1_col_avx(col: &[[u8; 81]], eq: &[F2_162]) -> F2_162 {
                    let mut acc = F2_162::ZERO;
                    for (rho, bytes) in col.iter().enumerate() {
                        let q = unsafe { unpack_s648_bytes_to_4_f2_162_avx512(bytes) };
                        let base = rho * 4;
                        for u in 0..4 {
                            if !q[u].is_zero() {
                                acc = acc.add(q[u].mul(eq[base + u]));
                            }
                        }
                    }
                    acc
                }
                return unsafe { z1_col_avx(col, &eq_row_sub) };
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
        }),
    };
    for &zj in &z1 {
        zj.absorb_into(b"kb_z1", &mut tr);
    }
    let to1 = Instant::now();

    let cs = Challenge162Signed::sample_vec(&mut tr, b"kb_c1", lay.m_s);
    let mut w1_folded = fold_w1_streaming_1prime(&params.rns, lay.r_s, lay.m_s, witness, &cs);
    let to2 = Instant::now();

    let tc_exact = params
        .exact64
        .dot_t_challenges_kp::<KAPPA_S, NP>(&state.t_cols, &cs);
    let compute_q_quot = |w_fold: &[[i64; S648_D]]| -> Option<[[[i64; S648_D]; KAPPA_S]; NP]> {
        let mut q_quot = [[[0i64; S648_D]; KAPPA_S]; NP];
        for ps in 0..NP {
            let p_i = S648_PRIMES[p_idx[ps]] as i64;
            if KAPPA_S == 1 {
                let aw = params
                    .exact64
                    .dot_ajtai_rows_rank1(&params.a1.coeffs[ps], w_fold, lay.r_s);
                for c in 0..S648_D {
                    let diff = aw[c] - tc_exact[ps][0][c];
                    if diff % p_i != 0 {
                        return None;
                    }
                    q_quot[ps][0][c] = diff / p_i;
                }
            } else {
                let aw = params
                    .exact64
                    .dot_ajtai_rows(&params.a1.coeffs[ps], w_fold, lay.r_s);
                for k in 0..2 {
                    for c in 0..S648_D {
                        let diff = aw[k][c] - tc_exact[ps][k][c];
                        if diff % p_i != 0 {
                            return None;
                        }
                        q_quot[ps][k][c] = diff / p_i;
                    }
                }
            }
        }
        Some(q_quot)
    };
    let q_quot = match compute_q_quot(&w1_folded) {
        Some(q) => q,
        None => {
            // Pathological witness wrapped 17497/2 -> exact 2-prime CRT fallback!
            w1_folded =
                fold_w1_streaming_2prime_exact(&params.rns, lay.r_s, lay.m_s, witness, &cs);
            compute_q_quot(&w1_folded).expect("exact 2-prime RNS quotient must divide cleanly")
        }
    };
    for ps in 0..NP {
        for k in 0..KAPPA_S {
            tr.absorb_i64_slice(b"kb_q", &q_quot[ps][k]);
        }
    }
    let to3 = Instant::now();

    let mut v_fold = F2_162::ZERO;
    for j in 0..lay.m_s {
        v_fold = v_fold.add(z1[j].mul(cs[j].to_f2_162()));
    }
    let n_s_chunks = 8.min(lay.r_s).max(1);
    let s_chunk_sz = (lay.r_s + n_s_chunks - 1) / n_s_chunks;
    let s_partials: Vec<[i64; 243]> = par_map_range(n_s_chunks, |ci| {
        let start = ci * s_chunk_sz;
        let end = (start + s_chunk_sz).min(lay.r_s);
        let mut cyc = [0i64; 243];
        for rho in start..end {
            let lanes = unpack_s648_to_4_r162_i64(&w1_folded[rho]);
            for u in 0..4 {
                let er = eq_row_sub[rho * 4 + u];
                if er.is_zero() {
                    continue;
                }
                let w_lane = &lanes[u];
                for wi in 0..3 {
                    let mut word = er.w[wi];
                    let base_b = wi * 64;
                    while word != 0 {
                        let b = base_b + word.trailing_zeros() as usize;
                        word &= word - 1;
                        for c in 0..R162_D {
                            let mut pos = b + c;
                            if pos >= 243 {
                                pos -= 243;
                            }
                            cyc[pos] += w_lane[c];
                        }
                    }
                }
            }
        }
        cyc
    });
    let mut cyc_tot = [0i64; 243];
    for p in s_partials {
        for i in 0..243 {
            cyc_tot[i] += p[i];
        }
    }
    let mut s_lift = [0i64; R162_D];
    for r in 0..81 {
        let top = cyc_tot[162 + r];
        let v0 = cyc_tot[r] - top;
        let v1 = cyc_tot[81 + r] - top;
        let b0 = ((v_fold.w[r >> 6] >> (r & 63)) & 1) as i64;
        let r1_idx = 81 + r;
        let b1 = ((v_fold.w[r1_idx >> 6] >> (r1_idx & 63)) & 1) as i64;
        s_lift[r] = (v0 - b0) >> 1;
        s_lift[r1_idx] = (v1 - b1) >> 1;
    }
    tr.absorb_i64_slice(b"kb_s_lift", &s_lift);
    let to4 = Instant::now();

    let mut w_half = vec![0i64; lay.half_n2];
    let log_r = lay.log_r_s;
    for c in 0..S648_D {
        let off = c << log_r;
        for rho in 0..lay.r_s {
            w_half[off + rho] = w1_folded[rho][c];
        }
    }
    let cfg = ProverConfig::with_threads(num_threads());
    let right_stage2 = commit_half(&params.stage2, &w_half, &cfg);
    let u_right = right_stage2.root.clone();
    u_right.absorb_into(b"kb_ur", &mut tr);

    let pi_t = KnProjection::sample(&mut tr, b"kb_pit", lay.t_len, lay.half_n2);
    let y_t_kn = pi_t.apply_i64(&state.t_half);
    absorb_kn_y(b"kb_yt", &y_t_kn, &mut tr);

    let pi_w = KnProjection::sample(&mut tr, b"kb_piw", lay.w_len, lay.half_n2);
    let y_w_kn = pi_w.apply_i64(&w_half);
    absorb_kn_y(b"kb_yw", &y_w_kn, &mut tr);

    let mut w2 = Vec::with_capacity(lay.n2_scalars);
    w2.extend_from_slice(&state.t_half);
    w2.extend_from_slice(&w_half);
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
    let eta_t = challenge_q64_ext_vec(&mut tr, b"kb_etat", KN_OUT);
    let eta_w = challenge_q64_ext_vec(&mut tr, b"kb_etaw", KN_OUT);

    let gamma_e = challenge_q64_ext(&mut tr, b"kb_ge");
    let gamma_knt = challenge_q64_ext(&mut tr, b"kb_gknt");
    let gamma_knw = challenge_q64_ext(&mut tr, b"kb_gknw");

    let tb0 = Instant::now();
    let mut l_vec = vec![Q64Ext::ZERO; lay.n2_scalars];

    // Left half (`T_1`): `-T_1 * c_1`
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
    let slots_per_t = (((total_t_slots + nt_l - 1) / nt_l) + 7) & !7;
    let use_avx = talon_math::arch::avx512::has_avx512_q64();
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
                #[cfg(target_arch = "x86_64")]
                if use_avx {
                    while ds + 8 <= n_sl {
                        let g_slot = slot0 + ds;
                        let ch = g_slot / S648_D;
                        let c = g_slot - ch * S648_D;
                        if c + 8 <= S648_D {
                            unsafe {
                                talon_math::arch::avx512::x86::adj_t_8cols_avx512(
                                    &aext_ref[ch],
                                    c,
                                    pos_ref,
                                    sgn_ref,
                                    &mut chunk[ds * slot_stride..(ds + 8) * slot_stride],
                                    ms,
                                );
                            }
                            ds += 8;
                            continue;
                        }
                        break;
                    }
                }
                let _ = (use_avx, pos_ref, sgn_ref);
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

    // Right half (`w_1`): `A_1 * w_1` + `gamma_e * E * w_1`
    let aext_gl: Vec<[[u64; GL_N2048]; 4]> = (0..n_ch)
        .map(|ch| {
            let ext = extend_alpha_for_s648_adjoint(&alpha_a[ch]);
            params.gl2048.transform_aext(&ext)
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

    let w_row_weights: Vec<[Q64Ext; S648_D]> = par_map_range(lay.r_s, |rho| {
        let mut gl_acc = [[0u64; GL_N2048]; 4];
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                let ch = ps * KAPPA_S + k;
                let a_poly = &params.a1.coeffs[ps][rho * KAPPA_S + k];
                let a_ntt = params.gl2048.transform_rev_i16(a_poly);
                let ext_ntt = &aext_gl[ch];
                for limb in 0..4 {
                    let dst = &mut gl_acc[limb];
                    let src = &ext_ntt[limb];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx {
                        unsafe {
                            talon_math::arch::avx512::x86::gl_mac_slice_avx512(dst, &a_ntt, src);
                        }
                        continue;
                    }
                    for idx in 0..GL_N2048 {
                        dst[idx] = gl_add_nc(dst[idx], gl_mul_nc(a_ntt[idx], src[idx]));
                    }
                }
            }
        }
        let mut row_w = params.gl2048.finish_q64_ext(&mut gl_acc);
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
            #[cfg(target_arch = "x86_64")]
            if use_avx {
                unsafe {
                    talon_math::arch::avx512::x86::add_alpha_e_row_weights_avx512(
                        &ae_c0,
                        &ae_c1,
                        &bits[..nb],
                        &mut row_w,
                        u,
                    );
                }
                continue;
            }
            let _ = (&ae_c0, &ae_c1);
            for c in 0..R162_D {
                let mut acc = Q64ExtAcc::ZERO;
                for bi in 0..nb {
                    acc.add_assign(alpha_e_ext[bits[bi] + c]);
                }
                let v = acc.finalize();
                let signed_v = if (c & 1) == 0 { v } else { v.neg() };
                row_w[(c << 2) + u] = row_w[(c << 2) + u].add(signed_v);
            }
        }
        row_w
    });
    let w_sc_len = S648_D << log_r;
    let c_per_t = (S648_D + nt_l - 1) / nt_l;
    talon_math::config::par_scope(|s| {
        let l_w_slice = &mut l_vec[lay.w_offset..lay.w_offset + w_sc_len];
        let wr = &w_row_weights;
        let rs = lay.r_s;
        for (ti, chunk) in l_w_slice.chunks_mut(c_per_t << log_r).enumerate() {
            let c0 = ti * c_per_t;
            s.spawn(move || {
                let n_c = chunk.len() >> log_r;
                for dc in 0..n_c {
                    let c = c0 + dc;
                    let off = dc << log_r;
                    for rho in 0..rs {
                        chunk[off + rho] = wr[rho][c];
                    }
                }
            });
        }
    });
    let tb2 = Instant::now();

    pi_t.add_scaled_transpose_into(&mut l_vec[..lay.half_n2], &eta_t, gamma_knt);
    pi_w.add_scaled_transpose_into(&mut l_vec[lay.w_offset..], &eta_w, gamma_knw);
    let to6 = Instant::now();

    let (bridge1_sc, r_b1) = prove_deg2_q64_small(&w2, l_vec, &mut tr, b"kb_b1");
    let stage2_eval = bridge1_sc.final_a;
    let to7 = Instant::now();

    let stage2_proof = open_split(
        &params.stage2,
        &state.left_stage2,
        &right_stage2,
        &w2,
        &r_b1,
        stage2_eval,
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
        z1,
        q_quot,
        s_lift,
        u_right,
        y_t_kn,
        y_w_kn,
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
    if proof.z1.len() != lay.m_s {
        return Err(VerifyError::InvalidDimension("z1 length mismatch"));
    }
    if proof.y_t_kn.len() != KN_OUT || proof.y_w_kn.len() != KN_OUT {
        return Err(VerifyError::InvalidDimension("KN projection length mismatch"));
    }

    let mut tr = Transcript::new(b"talon_kestrel_bin_split");
    commitment.u_left.absorb_into(b"kb_ul", &mut tr);
    for &ri in r_query {
        ri.absorb_into(b"kb_rq", &mut tr);
    }
    claim.absorb_into(b"kb_claim", &mut tr);

    let got_claim = eval_mle_f2_162_lsb(&proof.z1, &r_query[2 + lay.log_r_s..]);
    if got_claim != claim {
        return Err(VerifyError::BinaryEvalMismatch);
    }
    for &zj in &proof.z1 {
        zj.absorb_into(b"kb_z1", &mut tr);
    }

    let cs = Challenge162Signed::sample_vec(&mut tr, b"kb_c1", lay.m_s);
    for ps in 0..NP {
        for k in 0..KAPPA_S {
            tr.absorb_i64_slice(b"kb_q", &proof.q_quot[ps][k]);
        }
    }
    tr.absorb_i64_slice(b"kb_s_lift", &proof.s_lift);

    proof.u_right.absorb_into(b"kb_ur", &mut tr);
    let pi_t = KnProjection::sample(&mut tr, b"kb_pit", lay.t_len, lay.half_n2);
    let cfac_t = KnProjection::completeness_factor(lay.t_len);
    let bound_t = cfac_t * params.beta_t;
    if l2_norm_sq_i64(&proof.y_t_kn) > bound_t * bound_t {
        return Err(VerifyError::NormBoundExceeded("y_t_kn L2 norm exceeded"));
    }
    absorb_kn_y(b"kb_yt", &proof.y_t_kn, &mut tr);

    let pi_w = KnProjection::sample(&mut tr, b"kb_piw", lay.w_len, lay.half_n2);
    let cfac_w = KnProjection::completeness_factor(lay.w_len);
    let bound_w = cfac_w * params.beta_w;
    if l2_norm_sq_i64(&proof.y_w_kn) > bound_w * bound_w {
        return Err(VerifyError::NormBoundExceeded("y_w_kn L2 norm exceeded"));
    }
    absorb_kn_y(b"kb_yw", &proof.y_w_kn, &mut tr);

    let n_ch = KAPPA_S * NP;
    let mut alpha_a = vec![[Q64Ext::ZERO; S648_D]; n_ch];
    for ch in 0..n_ch {
        let v = challenge_q64_ext_vec(&mut tr, b"kb_aa", S648_D);
        alpha_a[ch].copy_from_slice(&v);
    }
    let alpha_e_vec = challenge_q64_ext_vec(&mut tr, b"kb_ae", R162_D);
    let mut alpha_e = [Q64Ext::ZERO; R162_D];
    alpha_e.copy_from_slice(&alpha_e_vec);
    let eta_t = challenge_q64_ext_vec(&mut tr, b"kb_etat", KN_OUT);
    let eta_w = challenge_q64_ext_vec(&mut tr, b"kb_etaw", KN_OUT);

    let gamma_e = challenge_q64_ext(&mut tr, b"kb_ge");
    let gamma_knt = challenge_q64_ext(&mut tr, b"kb_gknt");
    let gamma_knw = challenge_q64_ext(&mut tr, b"kb_gknw");

    let mut rhs = Q64Ext::ZERO;
    for ps in 0..NP {
        let p_u = S648_PRIMES[p_idx[ps]] as u64;
        for k in 0..KAPPA_S {
            let ch = ps * KAPPA_S + k;
            let q_dot = dot_alpha_s648_i64(&alpha_a[ch], &proof.q_quot[ps][k]);
            rhs = rhs.add(mul_base_u64(q_dot, p_u));
        }
    }
    let mut v_fold = F2_162::ZERO;
    for j in 0..lay.m_s {
        v_fold = v_fold.add(proof.z1[j].mul(cs[j].to_f2_162()));
    }
    let mut eval_rhs_acc = Q64ExtAcc::ZERO;
    for i in 0..R162_D {
        let bit = ((v_fold.w[i >> 6] >> (i & 63)) & 1) as i64;
        let coeff = bit + 2 * proof.s_lift[i];
        if coeff != 0 {
            eval_rhs_acc.add_scaled_i64(alpha_e[i], coeff);
        }
    }
    rhs = rhs.add(gamma_e.mul(eval_rhs_acc.finalize()));
    rhs = rhs.add(gamma_knt.mul(dot_eta_y(&eta_t, &proof.y_t_kn)));
    rhs = rhs.add(gamma_knw.mul(dot_eta_y(&eta_w, &proof.y_w_kn)));

    let (r_b1, final_a, final_b) =
        verify_deg2_q64(rhs, lay.log_n2, &proof.bridge1_sc, &mut tr, b"kb_b1")
            .map_err(VerifyError::Bridge1SumcheckFailed)?;
    if final_a != proof.stage2_eval {
        return Err(VerifyError::Bridge1FinalEvalMismatch);
    }

    // Sublinear verifier evaluation of `L~(r_b1)`!
    let log_m = lay.log_m_s;
    let eq_m = build_eq_table_q64_lsb(&r_b1[..log_m]);
    let eq_t_slot = build_eq_table_q64_lsb(&r_b1[log_m..]);
    let mut c_bar = [Q64ExtAcc::ZERO; R162_D];
    for j in 0..lay.m_s {
        let eq_j = eq_m[j];
        let cj = &cs[j];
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

    let mut eval_tc = Q64Ext::ZERO;
    for ch in 0..n_ch {
        let neg_a: [Q64Ext; S648_D] = std::array::from_fn(|i| alpha_a[ch][i].neg());
        let aext = extend_alpha_for_s648_adjoint(&neg_a);
        let mut s_ch = Q64ExtAcc::ZERO;
        for c in 0..S648_D {
            let slot0 = (ch * S648_D + c) * 2;
            let wt = eq_t_slot[slot0].add(mul_base_u64(eq_t_slot[slot0 + 1], B8_BASE));
            if wt.is_zero() {
                continue;
            }
            let mut inner = Q64ExtAcc::ZERO;
            for k in 0..R162_D {
                if !c_bar_fin[k].is_zero() {
                    inner.add_mul(c_bar_fin[k], aext[(k << 2) + c]);
                }
            }
            s_ch.add_mul(wt, inner.finalize());
        }
        eval_tc = eval_tc.add(s_ch.finalize());
    }

    // 2. `A_1 * w_1` contribution (parallelized across channels; O(r_s * 648 + 648^2)!)
    let log_r = lay.log_r_s;
    let eq_r = build_eq_table_q64_lsb(&r_b1[..log_r]);
    let eq_w_slot = build_eq_table_q64_lsb(&r_b1[log_r..]);
    let e_slot_w: [Q64Ext; S648_D] = std::array::from_fn(|c| eq_w_slot[lay.w_base_slot + c]);

    let ch_evals: Vec<Q64Ext> = par_map_range(n_ch, |ch| {
        let ps = ch / KAPPA_S;
        let k = ch % KAPPA_S;
        let aext = extend_alpha_for_s648_adjoint(&alpha_a[ch]);
        let mut accs = [Q64ExtAcc::ZERO; S648_D];
        for rho in 0..lay.r_s {
            let er = eq_r[rho];
            let a_poly = &params.a1.coeffs[ps][rho * KAPPA_S + k];
            for c in 0..S648_D {
                let av = a_poly[c] as i64;
                if av != 0 {
                    accs[c].add_scaled_i64(er, av);
                }
            }
        }
        let a_bar: [Q64Ext; S648_D] = std::array::from_fn(|i| accs[i].finalize());
        let mut conv = [Q64ExtAcc::ZERO; 2 * S648_D];
        for a in 0..S648_D {
            let ab = a_bar[a];
            if ab.is_zero() {
                continue;
            }
            for c in 0..S648_D {
                conv[a + c].add_mul(ab, e_slot_w[c]);
            }
        }
        let mut dot = Q64ExtAcc::ZERO;
        for m in 0..(2 * S648_D) {
            dot.add_mul(aext[m], conv[m].finalize());
        }
        dot.finalize()
    });
    let mut eval_aw = Q64Ext::ZERO;
    for v in ch_evals {
        eval_aw = eval_aw.add(v);
    }

    // Binary-eval contribution `gamma_e * E * w_1`
    let eq_row_sub = build_eq_table_f2_162_lsb(&r_query[..2 + lay.log_r_s]);
    let alpha_e_ext = extend_alpha_r162_q64(&alpha_e);
    let mut e_bar_u = [[Q64ExtAcc::ZERO; R162_D]; 4];
    for rho in 0..lay.r_s {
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
                    e_bar_u[u][b].add_assign(er_q);
                }
            }
        }
    }
    let mut eval_ew = Q64ExtAcc::ZERO;
    for u in 0..4 {
        let eb: [Q64Ext; R162_D] = std::array::from_fn(|b| e_bar_u[u][b].finalize());
        let mut w_c = [Q64Ext::ZERO; R162_D];
        for c in 0..R162_D {
            let v = e_slot_w[(c << 2) + u];
            w_c[c] = if (c & 1) == 0 { v } else { v.neg() };
        }
        let mut conv = [Q64ExtAcc::ZERO; 2 * R162_D];
        for b in 0..R162_D {
            let e = eb[b];
            if e.is_zero() {
                continue;
            }
            for c in 0..R162_D {
                conv[b + c].add_mul(e, w_c[c]);
            }
        }
        for m in 0..(2 * R162_D) {
            eval_ew.add_mul(alpha_e_ext[m], conv[m].finalize());
        }
    }
    let eval_ew_scaled = gamma_e.mul(eval_ew.finalize());

    let r_top = r_b1[lay.log_n2 - 1];
    let r_half = &r_b1[..lay.log_n2 - 1];
    let eval_knt = Q64Ext::ONE
        .sub(r_top)
        .mul(gamma_knt)
        .mul(pi_t.eval_transpose_at_q64(&eta_t, r_half));
    let eval_knw = r_top
        .mul(gamma_knw)
        .mul(pi_w.eval_transpose_at_q64(&eta_w, r_half));

    let expected_b = eval_tc
        .add(eval_aw)
        .add(eval_ew_scaled)
        .add(eval_knt)
        .add(eval_knw);
    if final_b != expected_b {
        return Err(VerifyError::Bridge1FinalEvalMismatch);
    }

    let cfg = ProverConfig::with_threads(num_threads());
    verify_split(
        &params.stage2,
        &commitment.u_left,
        &proof.u_right,
        &r_b1,
        proof.stage2_eval,
        &proof.stage2_proof,
        &cfg,
    )?;
    Ok(())
}
