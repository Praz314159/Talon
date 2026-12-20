//! Peregrine v4 (Full 2-Stage Kestrel Pure-Linear Compression + 77.59-Bit 2-Prime CRT + Joint 128-Bit SKN):
//! Ultra-Compact, O(log N)-Verifiable Post-Quantum Falcon-512 Signature Aggregator.
//!
//! Architecture:
//! - **2-Prime 77.59-Bit Native Falcon-Goldilocks CRT:**
//!   `Q_FG = 12289 * (2^64 - 2^32 + 1) ~ 2^77.59` (`35.98` bits of headroom above 32K Falcon norm sum).
//!   ONLY 2 MSB-first deferred-projection unified sumchecks (`sc_p0` over `F_{12289^{10}}` and
//!   `sc_p1` over Goldilocks `Gl2`).
//! - **Single Joint 128-Bit `(32x32)` Structured Kane-Nelson Projection (`4.00 KiB`):**
//!   Compresses `[SKN(S1) || SKN(S2) || SKN(E)]` via a top-level `(32x32)` Kane-Nelson matrix `M_top`
//!   into ONE `1024`-entry `p_w` vector (`4.00 KiB`, saving `8.00 KiB` with `0.05 ms` overhead!).
//! - **Full 2-Stage Kestrel Pure-Linear Ring Module-SIS PCS (`KestrelPcs`):**
//!   Zero LaBRADOR, zero `O(r^2)` quadratic garbage polynomials, zero inner JL projections!
//!   Commits column-stacked `[S1 | S2 | E]` into ONE `3.00 KiB` Goldilocks-only root (`comm_w`) over
//!   the jointly irreducible rings `R_64 = Z_{p_GL}[Y]/(Y^64 + Y^11 + Y^9 - Y^2 + 1)` (`kappa = 6`)
//!   and `R_32 = Z_{p_GL}[Y]/(Y^32 + Y^13 - Y^11 + Y + 1)` (`kappa = 12`) — both `n_SIS = 384`,
//!   giving **145.6 bits classical / 132.1 bits Post-Quantum** Core-SVP security at the verifier-enforced
//!   `||leaf||_2 <= 2^22` (`21-bit` packed leaf) — compressing to **~60 KiB at Ethereum 32K scale**!

mod deferred_sc;
pub mod error;
mod pcs_2stage;
pub mod wire;

pub use error::VerifyError;

use talon_math::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    build_eq_table_gl2_lsb, eval_eq_gl2_lsb, kn_apply_transpose_gl2, skn_dot_basis_gl2,
    skn_eval_basis_gl2, verify_unified_rounds_gl2, Gl2, Gl2Acc, UnifiedSumcheckProofGl2,
};
use crate::pcs_2stage::{
    GlSisNode, KestrelCommit, KestrelCommitState, KestrelOpening, KestrelPcs, EXT_ELEM_WIRE_BYTES,
    KESTREL_KL_STRIDE, KESTREL_MAX_LEAF_L2_SQ,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::kn::structured::{KaneNelsonMatrix, StructuredKaneNelson};
use talon_math::sumcheck::generic::{
    build_eq_table_lsb, eval_eq_lsb, eval_mle_lsb, prove_deg2, verify_deg2, verify_unified_rounds,
    SumcheckProofDeg2, UnifiedSumcheckProof,
};
use talon_math::transcript::Transcript;
use deferred_sc::{
    prove_peregrine_msb_deferred, prove_peregrine_msb_deferred_gl2, FalconRingMsbCtx,
};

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
        let mut sq = 0u64;
        for j in 0..FALCON_N {
            sq = sq.saturating_add((self.s1[j] * self.s1[j]) as u64);
            sq = sq.saturating_add((self.s2[j] * self.s2[j]) as u64);
        }
        if sq > FALCON_BETA_SQ {
            return false;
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

#[derive(Clone, Debug)]
pub struct PeregrineParams {
    pub fp0: ExtFieldParams,
    pub n_sigs: usize,
    pub jl_rows: usize,
    pub seed: [u8; 32],
}

impl PeregrineParams {
    pub fn new(n_sigs: usize, jl_rows: usize) -> Self {
        assert!(
            n_sigs.is_power_of_two() && n_sigs >= 8,
            "Peregrine v4 KestrelPcs requires power-of-2 n_sigs >= 8 (s_len >= 4096)"
        );
        Self {
            fp0: ExtFieldParams::F_12289,
            n_sigs,
            jl_rows,
            seed: [0xFA; 32],
        }
    }

    /// Standard hardened 128-bit PQ parameters (`jl_rows = 1024`, `(32x32)` joint SKN,
    /// 77.59-bit 2-prime CRT, Full 2-Stage Kestrel `n_SIS = 384` `132.1b PQ` Goldilocks Ring Module-SIS PCS).
    pub fn new_128bit(n_sigs: usize) -> Self {
        Self::new(n_sigs, 1024)
    }
}

/// Precomputed once-per-epoch validator public-key registry (100% transparent & deterministic).
#[derive(Clone, Debug)]
pub struct EpochRegistry {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub comm_h: KestrelCommit,
    /// Prover-side cached Stage-1 column commitments for `H` (`h_centered` in `[-6144, 6144]`).
    pub st_h: KestrelCommitState,
    /// Prover-side flattened public keys in `[0, 12289)` for Falcon NTT / offload sumcheck.
    pub h_flat: Vec<i64>,
    /// Prover-side compact `u16` public keys in `[0, 12289)` (`4x` less DRAM bandwidth for rank-1 offload!).
    pub h_u16: Vec<u16>,
    /// Prover-side cached negacyclic NTT of each validator public key `h_i` in `[0, 12289)` (`32 MiB` at 32K!).
    pub h_ntt: Vec<u16>,
    /// Prover-side centered public keys in `[-6144, 6144]` (congruent to `h_flat` mod `12289`!) for Kestrel PCS.
    pub h_centered: Vec<i64>,
}

/// Compact verifier-only epoch view (`epoch_pk_digest` + `3.00 KiB` `comm_h` — ZERO raw public keys!).
#[derive(Clone, Debug)]
pub struct EpochVerifierKey {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub comm_h: KestrelCommit,
}

impl EpochRegistry {
    pub fn build(pcs: &KestrelPcs, pks: &[[i64; FALCON_N]]) -> Self {
        let n_validators = pks.len();
        assert_eq!(n_validators * FALCON_N, pcs.s_len);
        let mut h_flat = Vec::with_capacity(n_validators * FALCON_N);
        let mut h_u16 = Vec::with_capacity(n_validators * FALCON_N);
        let mut h_centered = Vec::with_capacity(n_validators * FALCON_N);
        for pk in pks {
            for &v in pk {
                let m = v.rem_euclid(FALCON_Q);
                h_flat.push(m);
                h_u16.push(m as u16);
                h_centered.push(if m > 6144 { m - FALCON_Q } else { m });
            }
        }
        let ntt12289 = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let mut h_ntt = vec![0u16; n_validators * FALCON_N];
        let nt = talon_math::config::num_threads()
            .min(n_validators)
            .max(1);
        let ch = (n_validators + nt - 1) / nt;
        talon_math::config::par_scope(|s| {
            for (tid, dst_ch) in h_ntt.chunks_mut(ch * FALCON_N).enumerate() {
                let start = tid * ch;
                let cnt = dst_ch.len() / FALCON_N;
                let hu = &h_u16;
                let ntt_ref = &ntt12289;
                s.spawn(move || {
                    let mut buf = [0i32; FALCON_N];
                    for li in 0..cnt {
                        let i = start + li;
                        let dst = &mut dst_ch[li * FALCON_N..(li + 1) * FALCON_N];
                        let src = &hu[i * FALCON_N..(i + 1) * FALCON_N];
                        for j in 0..FALCON_N {
                            buf[j] = src[j] as i32;
                        }
                        ntt_ref.forward(&mut buf);
                        for j in 0..FALCON_N {
                            dst[j] = (buf[j] as i64).rem_euclid(FALCON_Q) as u16;
                        }
                    }
                });
            }
        });
        let st_h = pcs.commit_h(&h_centered);
        let comm_h = st_h.comm.clone();
        let mut tr = Transcript::new(b"peregrine_epoch_registry_v4");
        tr.absorb_bytes(b"comm_h", &comm_h.digest);
        tr.absorb_i64_slice(b"h_flat", &h_flat);
        let epoch_pk_digest = tr.challenge_seed(b"epoch_pk_digest");
        Self {
            n_validators,
            epoch_pk_digest,
            comm_h,
            st_h,
            h_flat,
            h_u16,
            h_ntt,
            h_centered,
        }
    }

    pub fn verifier_key(&self) -> EpochVerifierKey {
        EpochVerifierKey {
            n_validators: self.n_validators,
            epoch_pk_digest: self.epoch_pk_digest,
            comm_h: self.comm_h.clone(),
        }
    }
}

/// Succinct O(log N)-verifiable epoch-mode aggregate proof (Full 2-Stage Kestrel + Joint SKN!).
#[derive(Clone, Debug)]
pub struct EpochPeregrineProof {
    /// ONE `3.00 KiB` Goldilocks-only Ring Module-SIS commitment to column-stacked `[S1 | S2 | E]`!
    pub comm_w: KestrelCommit,
    /// ONE `4.00 KiB` joint 128-bit `(32x32)` Structured Kane-Nelson norm projection `M_top([SKN(S1), SKN(S2), SKN(E)])`!
    pub p_w: Vec<i64>,
    /// Prime 0 (`12289`, `F_{12289^{10}}`) unified degree-3 sumcheck (Falcon ring + norm + SKN)
    pub sc_p0: UnifiedSumcheckProof,
    /// Prime 1 (`Goldilocks`, `F_{p^2}`) unified degree-3 sumcheck (norm + SKN, ZERO ring weights!)
    pub sc_p1: UnifiedSumcheckProofGl2,
    /// Offloaded public-key ring-weight check: proves `w_ring_eval == <weight, H>` in Prime 0 (`mod 12289`)
    pub w_ring_eval: ExtElem,
    pub sc_pk_offload: SumcheckProofDeg2,
    /// Full 2-Stage Kestrel pure-linear opening settling `(S1, S2, E, H)` across `(ch0, ch_h, ch1)`!
    pub kestrel_open: KestrelOpening,
}

impl EpochPeregrineProof {
    /// Exact honest wire size in bytes (including `comm_w`, `p_w`, all 3 sumchecks, and `kestrel_open`!).
    pub fn approx_wire_bytes(&self, _params: &PeregrineParams) -> usize {
        let sz_comm = GlSisNode::wire_bytes(); // 3.00 KiB
        let sz_jl = self.p_w.len() * 4;        // 4.00 KiB (i32 enforced by verifier!)
        let bpe0 = EXT_ELEM_WIRE_BYTES;        // 17 B exact base-12289 packing (12289^10 < 2^136)
        let sz_sc0 = self.sc_p0.rounds.len() * 3 * bpe0 + 3 * bpe0;
        let sz_sc1 = self.sc_p1.rounds.len() * 3 * 16 + 3 * 16;
        let sz_offload = bpe0 + self.sc_pk_offload.rounds.len() * 2 * bpe0 + 2 * bpe0;
        let sz_open = self.kestrel_open.wire_bytes();
        sz_comm + sz_jl + sz_sc0 + sz_sc1 + sz_offload + sz_open
    }
}

/// Apply `M_top` (`3 * jl_rows -> jl_rows`, `(s = 32, B = 32)`) to `[p1 || p2 || pe]`.
fn apply_m_top_i64(m_top: &KaneNelsonMatrix, p1: &[i64], p2: &[i64], pe: &[i64]) -> Vec<i64> {
    let mut cat = Vec::with_capacity(p1.len() + p2.len() + pe.len());
    cat.extend_from_slice(p1);
    cat.extend_from_slice(p2);
    cat.extend_from_slice(pe);
    let mut out = vec![0i64; m_top.n_out];
    m_top.apply_i64(&cat, &mut out);
    out
}

/// Compute `[lam1, lam2, lame] = M_top^T * lam` in `F_{12289^{10}}` (< 0.05 ms!).
fn split_m_top_transpose_ext(
    m_top: &KaneNelsonMatrix,
    lam: &[ExtElem],
    fp: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>, Vec<ExtElem>) {
    let n_out = lam.len();
    let lam_neg: Vec<ExtElem> = lam.iter().map(|&v| v.neg(fp)).collect();
    let mut full = vec![ExtElem::ZERO; 3 * n_out];
    m_top.apply_transpose_ext(lam, &lam_neg, fp, &mut full);
    let l1 = full[0..n_out].to_vec();
    let l2 = full[n_out..2 * n_out].to_vec();
    let le = full[2 * n_out..3 * n_out].to_vec();
    (l1, l2, le)
}

/// Compute `[lam1, lam2, lame] = M_top^T * lam` in `Gl2` (< 0.03 ms!).
fn split_m_top_transpose_gl2(
    m_top: &KaneNelsonMatrix,
    lam: &[Gl2],
) -> (Vec<Gl2>, Vec<Gl2>, Vec<Gl2>) {
    let n_out = lam.len();
    let lam_neg: Vec<Gl2> = lam.iter().map(|&v| v.neg()).collect();
    let mut full = vec![Gl2::ZERO; 3 * n_out];
    kn_apply_transpose_gl2(m_top, lam, &lam_neg, &mut full);
    let l1 = full[0..n_out].to_vec();
    let l2 = full[n_out..2 * n_out].to_vec();
    let le = full[2 * n_out..3 * n_out].to_vec();
    (l1, l2, le)
}

fn compute_u_ring_512(
    eq_coef: &[ExtElem],
    eq_r_coef: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> Vec<ExtElem> {
    let n = FALCON_N;
    let p = fp.p as i64;
    let mut gt_slots = vec![ExtElem::ZERO; n];
    let mut rc_slots = vec![ExtElem::ZERO; n];
    let mut buf = vec![0i32; n];
    for d in 0..fp.deg {
        buf[0] = eq_coef[0].c[d] as i32;
        for k in 1..n {
            let v = eq_coef[k].c[d] as i64;
            buf[n - k] = if v == 0 { 0 } else { (p - v) as i32 };
        }
        ntt.forward(&mut buf);
        for s in 0..n {
            gt_slots[s].c[d] = fp.reduce_i64(buf[s] as i64);
        }

        for j in 0..n {
            buf[j] = eq_r_coef[j].c[d] as i32;
        }
        ntt.forward(&mut buf);
        for s in 0..n {
            rc_slots[s].c[d] = fp.reduce_i64(buf[s] as i64);
        }
    }

    let prod_slots: Vec<ExtElem> = (0..n).map(|s| gt_slots[s].mul(rc_slots[s], fp)).collect();
    let mut prod_poly = vec![ExtElem::ZERO; n];
    for d in 0..fp.deg {
        for s in 0..n {
            buf[s] = prod_slots[s].c[d] as i32;
        }
        ntt.inverse(&mut buf);
        for j in 0..n {
            prod_poly[j].c[d] = fp.reduce_i64(buf[j] as i64);
        }
    }

    let mut u_ring = vec![ExtElem::ZERO; n];
    u_ring[0] = prod_poly[0];
    for j in 1..n {
        u_ring[j] = prod_poly[n - j].neg(fp);
    }
    u_ring
}

pub struct PeregrineAggregator {
    pub params: PeregrineParams,
    pub ntt12289: NttPlan,
    pub pcs: KestrelPcs,
    /// Precomputed zero-vector `H` commitment state (for standard non-epoch mode).
    zero_h_state: KestrelCommitState,
    zero_h_vec: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct PeregrineProof {
    pub comm_w: KestrelCommit,
    pub p_w: Vec<i64>,
    pub sc_p0: UnifiedSumcheckProof,
    pub sc_p1: UnifiedSumcheckProofGl2,
    pub kestrel_open: KestrelOpening,
}

impl PeregrineProof {
    pub fn approx_wire_bytes(&self, _params: &PeregrineParams) -> usize {
        let sz_comm = GlSisNode::wire_bytes();
        let sz_jl = self.p_w.len() * 4;
        let bpe0 = EXT_ELEM_WIRE_BYTES;
        let sz_sc0 = self.sc_p0.rounds.len() * 3 * bpe0 + 3 * bpe0;
        let sz_sc1 = self.sc_p1.rounds.len() * 3 * 16 + 3 * 16;
        let sz_open = self.kestrel_open.wire_bytes();
        sz_comm + sz_jl + sz_sc0 + sz_sc1 + sz_open
    }
}

fn build_records_h_ntt_par(records: &[FalconRecord], ntt: &NttPlan) -> Vec<u16> {
    let n_sigs = records.len();
    let mut h_ntt = vec![0u16; n_sigs * FALCON_N];
    let nt = talon_math::config::num_threads()
        .min(n_sigs)
        .max(1);
    let ch = (n_sigs + nt - 1) / nt;
    talon_math::config::par_scope(|s| {
        for (tid, dst_ch) in h_ntt.chunks_mut(ch * FALCON_N).enumerate() {
            let start = tid * ch;
            let cnt = dst_ch.len() / FALCON_N;
            s.spawn(move || {
                let mut buf = [0i32; FALCON_N];
                for li in 0..cnt {
                    let i = start + li;
                    let pk_h = &records[i].pk_h;
                    for j in 0..FALCON_N {
                        buf[j] = pk_h[j] as i32;
                    }
                    ntt.forward(&mut buf);
                    let dst = &mut dst_ch[li * FALCON_N..(li + 1) * FALCON_N];
                    for j in 0..FALCON_N {
                        dst[j] = (buf[j] as i64).rem_euclid(FALCON_Q) as u16;
                    }
                }
            });
        }
    });
    h_ntt
}

fn eval_falcon_ring_weight_fast(
    records: &[FalconRecord],
    eq_sig: &[ExtElem],
    eq_coef: &[ExtElem],
    r_coef: &[ExtElem],
    r_sig: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> ExtElem {
    let n_sigs = records.len();
    let n = FALCON_N;
    let eq_r_sig = build_eq_table_lsb(r_sig, fp);
    let eq_r_coef = build_eq_table_lsb(r_coef, fp);

    let mut h_acc = vec![ExtAcc::ZERO; n];
    for i in 0..n_sigs {
        let weight_i = eq_sig[i].mul(eq_r_sig[i], fp);
        let h_i = &records[i].pk_h;
        for j in 0..n {
            let hj = h_i[j] as u32;
            if hj != 0 {
                h_acc[j].add_scaled_u32(weight_i, hj, fp.deg);
            }
        }
    }
    let h_comb: Vec<ExtElem> = h_acc.into_iter().map(|a| a.finalize(fp)).collect();

    let ntt_ext = |poly: &[ExtElem]| -> Vec<ExtElem> {
        let mut slots = vec![ExtElem::ZERO; n];
        let mut buf = vec![0i32; n];
        for d in 0..fp.deg {
            for j in 0..n {
                buf[j] = poly[j].c[d] as i32;
            }
            ntt.forward(&mut buf);
            for slot in 0..n {
                slots[slot].c[d] = fp.reduce_i64(buf[slot] as i64);
            }
        }
        slots
    };
    let intt_ext = |slots: &[ExtElem]| -> Vec<ExtElem> {
        let mut poly = vec![ExtElem::ZERO; n];
        let mut buf = vec![0i32; n];
        for d in 0..fp.deg {
            for slot in 0..n {
                buf[slot] = slots[slot].c[d] as i32;
            }
            ntt.inverse(&mut buf);
            for j in 0..n {
                poly[j].c[d] = fp.reduce_i64(buf[j] as i64);
            }
        }
        poly
    };

    let h_slots = ntt_ext(&h_comb);
    let r_slots = ntt_ext(&eq_r_coef);
    let prod_slots: Vec<ExtElem> = (0..n).map(|s| h_slots[s].mul(r_slots[s], fp)).collect();
    let prod_poly = intt_ext(&prod_slots);

    let mut acc = ExtElem::ZERO;
    for k in 0..n {
        acc = acc.add(eq_coef[k].mul(prod_poly[k], fp), fp);
    }
    acc
}

impl PeregrineAggregator {
    pub fn setup(params: PeregrineParams) -> Self {
        let ntt12289 = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let s_len = params.n_sigs * FALCON_N;
        let pcs = KestrelPcs::setup(params.seed, s_len);
        // Zero `H` commitment is trivially all-zero (linear map on zero vector -> zero node, zero t_hat!)
        let zero_root = GlSisNode::zero();
        let zero_digest = zero_root.digest(b"kestrel_comm_h");
        let zero_h_state = KestrelCommitState {
            comm: KestrelCommit {
                root: zero_root,
                digest: zero_digest,
            },
            t_hat_slice: vec![0i64; pcs.m_per * KESTREL_KL_STRIDE * crate::pcs_2stage::KESTREL_D],
        };
        let zero_h_vec = vec![0i64; s_len];
        Self {
            params,
            ntt12289,
            pcs,
            zero_h_state,
            zero_h_vec,
        }
    }

    pub fn aggregate(
        &self,
        records: &[FalconRecord],
        sigs: &[FalconSignature],
    ) -> Result<PeregrineProof, &'static str> {
        let p = &self.params;
        let n_sigs = p.n_sigs;
        assert_eq!(records.len(), n_sigs);
        assert_eq!(sigs.len(), n_sigs);

        let s_len = n_sigs * FALCON_N;
        let mut s1_flat = vec![0i64; s_len];
        let mut s2_flat = vec![0i64; s_len];
        let mut e_pad = vec![0i64; s_len];
        let mut e_compact = vec![0i64; n_sigs * 4];

        for i in 0..n_sigs {
            let mut sq = 0u64;
            for j in 0..FALCON_N {
                s1_flat[i * FALCON_N + j] = sigs[i].s1[j];
                s2_flat[i * FALCON_N + j] = sigs[i].s2[j];
                sq += (sigs[i].s1[j] * sigs[i].s1[j]) as u64;
                sq += (sigs[i].s2[j] * sigs[i].s2[j]) as u64;
            }
            if sq > FALCON_BETA_SQ {
                return Err("input Falcon signature exceeds beta^2 norm bound");
            }
            let e4 = lagrange_four_squares(FALCON_BETA_SQ - sq);
            e_pad[i * FALCON_N..i * FALCON_N + 4].copy_from_slice(&e4);
            e_compact[i * 4..i * 4 + 4].copy_from_slice(&e4);
        }

        let mut tr = Transcript::new(b"peregrine_falcon512_v4");
        for rec in records {
            tr.absorb_i64_slice(b"pk_h", &rec.pk_h);
            tr.absorb_i64_slice(b"target_c", &rec.target_c);
        }

        // 1. ONE Goldilocks-only Kestrel commitment to `[S1 | S2 | E]` (`3.00 KiB`)!
        let st_w = self.pcs.commit_witness_compact(&s1_flat, &s2_flat, &e_compact);
        let comm_w = st_w.comm.clone();
        tr.absorb_bytes(b"comm_w", &comm_w.digest);

        // 2. Single Joint 128-bit `(32x32)` Structured Kane-Nelson norm projection (`4.00 KiB`)!
        let jl_seed = tr.challenge_seed(b"skn_seed");
        let mtop_seed = tr.challenge_seed(b"skn_mtop_seed");
        let (jl, m_top) = talon_math::config::par_join(
            || StructuredKaneNelson::from_seed(jl_seed, s_len, p.jl_rows),
            || KaneNelsonMatrix::from_seed(&mtop_seed, 0x7090, 3 * p.jl_rows, p.jl_rows, 32),
        );

        let (proj_s1, proj_s2) = jl.project_pair_with_intermediates(&s1_flat, &s2_flat);
        let proj_e = jl.project_sparse_blocks_with_intermediates(&e_compact, 4, FALCON_N);
        let p_w = apply_m_top_i64(&m_top, &proj_s1.output, &proj_s2.output, &proj_e.output);
        tr.absorb_i64_slice(b"p_w", &p_w);

        let d_sig = n_sigs.trailing_zeros() as usize;

        // 3a. Prime 0 (`12289`) MSB-First Deferred-Projection Unified Sumcheck (ZERO `w2_ring`!)
        let fp0 = p.fp0;
        let tau_norm0 = tr.challenge_ext_vec(b"tau_norm0", d_sig, fp0);
        let eq_norm_sig0 = build_eq_table_lsb(&tau_norm0, fp0);
        let lam_w0 = tr.challenge_ext_vec(b"lam_jl0", p.jl_rows, fp0);
        let b_jl0 = tr.challenge_ext(b"b_jl0", fp0);
        let lam_w0_s: Vec<ExtElem> = lam_w0.iter().map(|&l| l.mul(b_jl0, fp0)).collect();
        let (lam1_0s, lam2_0s, lame_0s) = split_m_top_transpose_ext(&m_top, &lam_w0_s, fp0);

        let tau_coef = tr.challenge_ext_vec(b"tau_ring_coef", 9, fp0);
        let tau_sig_ring = tr.challenge_ext_vec(b"tau_ring_sig", d_sig, fp0);
        let b_ring = tr.challenge_ext(b"b_ring", fp0);
        let eq_coef = build_eq_table_lsb(&tau_coef, fp0);
        let eq_sig_ring = build_eq_table_lsb(&tau_sig_ring, fp0);
        let eq_sig_scaled: Vec<ExtElem> = eq_sig_ring.iter().map(|&e| e.mul(b_ring, fp0)).collect();
        let h_ntt_local = build_records_h_ntt_par(records, &self.ntt12289);
        let ring_ctx = Some(FalconRingMsbCtx {
            eq_sig_scaled,
            eq_coef,
            h_ntt: &h_ntt_local,
            ntt: &self.ntt12289,
        });

        let (sc_p0, pt0) = prove_peregrine_msb_deferred(
            eq_norm_sig0,
            &s1_flat,
            &s2_flat,
            &e_compact,
            &jl,
            [&proj_s1, &proj_s2, &proj_e],
            [&lam1_0s, &lam2_0s, &lame_0s],
            ring_ctx,
            fp0,
            &mut tr,
            b"sc_uni0",
        );

        // 3b. Prime 1 (`Goldilocks`) MSB-First Deferred-Projection Unified Sumcheck
        let tau_norm1 = tr.challenge_gl2_vec(b"tau_norm1", d_sig);
        let eq_norm_sig1 = build_eq_table_gl2_lsb(&tau_norm1);
        let lam_w1 = tr.challenge_gl2_vec(b"lam_jl1", p.jl_rows);
        let b_jl1 = tr.challenge_gl2(b"b_jl1");
        let lam_w1_s: Vec<Gl2> = lam_w1.iter().map(|&l| l.mul(b_jl1)).collect();
        let (lam1_1s, lam2_1s, lame_1s) = split_m_top_transpose_gl2(&m_top, &lam_w1_s);

        let (sc_p1, pt1) = prove_peregrine_msb_deferred_gl2(
            eq_norm_sig1,
            &s1_flat,
            &s2_flat,
            &e_compact,
            &jl,
            [&proj_s1, &proj_s2, &proj_e],
            [&lam1_1s, &lam2_1s, &lame_1s],
            &mut tr,
            b"sc_uni1",
        );
        drop((proj_s1, proj_s2, proj_e));

        // 4. Full 2-Stage Kestrel Opening for `(S1, S2, E)`!
        let kestrel_open = self.pcs.open_epoch(
            &s1_flat,
            &s2_flat,
            &e_pad,
            &self.zero_h_vec,
            &st_w,
            &self.zero_h_state,
            &pt0,
            &pt0,
            &pt1,
            &mut tr,
        );

        Ok(PeregrineProof {
            comm_w,
            p_w,
            sc_p0,
            sc_p1,
            kestrel_open,
        })
    }

    pub fn verify(
        &self,
        records: &[FalconRecord],
        proof: &PeregrineProof,
    ) -> Result<(), &'static str> {
        let p = &self.params;
        let n_sigs = p.n_sigs;
        let s_len = n_sigs * FALCON_N;
        if records.len() != n_sigs || proof.p_w.len() != p.jl_rows {
            return Err("Peregrine proof dimension mismatch");
        }

        let mut tr = Transcript::new(b"peregrine_falcon512_v4");
        for rec in records {
            tr.absorb_i64_slice(b"pk_h", &rec.pk_h);
            tr.absorb_i64_slice(b"target_c", &rec.target_c);
        }
        tr.absorb_bytes(b"comm_w", &proof.comm_w.digest);

        let jl_seed = tr.challenge_seed(b"skn_seed");
        let mtop_seed = tr.challenge_seed(b"skn_mtop_seed");
        let (jl, m_top) = talon_math::config::par_join(
            || StructuredKaneNelson::from_seed(jl_seed, s_len, p.jl_rows),
            || KaneNelsonMatrix::from_seed(&mtop_seed, 0x7090, 3 * p.jl_rows, p.jl_rows, 32),
        );

        tr.absorb_i64_slice(b"p_w", &proof.p_w);

        let thr_joint =
            (m_top.s as u128) * jl.expected_sq_multiplier() * 3 * (n_sigs as u128) * (FALCON_BETA_SQ as u128) * 4;
        if !StructuredKaneNelson::verify_norm_bound(&proof.p_w, thr_joint) {
            return Err("Peregrine joint Structured Kane-Nelson norm bound exceeded");
        }
        if !proof.p_w.iter().all(|&x| x >= i32::MIN as i64 && x <= i32::MAX as i64) {
            return Err("Peregrine projection entry exceeds i32 wire range");
        }

        let d_sig = n_sigs.trailing_zeros() as usize;

        // Prime 0 (`12289`) sumcheck replay
        let fp0 = p.fp0;
        let tau_norm0 = tr.challenge_ext_vec(b"tau_norm0", d_sig, fp0);
        let lam_w0 = tr.challenge_ext_vec(b"lam_jl0", p.jl_rows, fp0);
        let b_jl0 = tr.challenge_ext(b"b_jl0", fp0);

        let mut jl_dot0 = ExtElem::ZERO;
        for i in 0..p.jl_rows {
            jl_dot0 = jl_dot0.add(lam_w0[i].scale_i64(proof.p_w[i], fp0), fp0);
        }
        let mut claim0 = ExtElem::from_i64(FALCON_BETA_SQ as i64, fp0).add(b_jl0.mul(jl_dot0, fp0), fp0);

        let tau_coef = tr.challenge_ext_vec(b"tau_ring_coef", 9, fp0);
        let tau_sig_ring = tr.challenge_ext_vec(b"tau_ring_sig", d_sig, fp0);
        let b_ring = tr.challenge_ext(b"b_ring", fp0);
        let eq_coef = build_eq_table_lsb(&tau_coef, fp0);
        let eq_sig_ring = build_eq_table_lsb(&tau_sig_ring, fp0);
        let mut c_eval = ExtElem::ZERO;
        for i in 0..n_sigs {
            let mut row_c = ExtAcc::ZERO;
            for j in 0..FALCON_N {
                let cj = records[i].target_c[j] as u32;
                if cj != 0 {
                    row_c.add_scaled_u32(eq_coef[j], cj, fp0.deg);
                }
            }
            c_eval = c_eval.add(row_c.finalize(fp0).mul(eq_sig_ring[i], fp0), fp0);
        }
        claim0 = claim0.add(b_ring.mul(c_eval, fp0), fp0);

        let (mut ch0, expected_term0) =
            verify_unified_rounds(claim0, &proof.sc_p0, fp0, &mut tr, b"sc_uni0")?;
        if proof.sc_p0.final_v.len() != 3 {
            return Err("Peregrine Prime-0 sumcheck final_v len mismatch");
        }
        ch0.reverse();

        // Prime 1 (`Goldilocks`) sumcheck replay
        let tau_norm1 = tr.challenge_gl2_vec(b"tau_norm1", d_sig);
        let lam_w1 = tr.challenge_gl2_vec(b"lam_jl1", p.jl_rows);
        let b_jl1 = tr.challenge_gl2(b"b_jl1");

        let mut jl_dot1 = Gl2Acc::ZERO;
        for i in 0..p.jl_rows {
            jl_dot1.add_scaled_i64(lam_w1[i], proof.p_w[i]);
        }
        let claim1 = Gl2::from_i64(FALCON_BETA_SQ as i64).add(b_jl1.mul(jl_dot1.finalize()));

        let (mut ch1, expected_term1) =
            verify_unified_rounds_gl2(claim1, &proof.sc_p1, &mut tr, b"sc_uni1")?;
        if proof.sc_p1.final_v.len() != 3 {
            return Err("Peregrine Prime-1 sumcheck final_v len mismatch");
        }
        ch1.reverse();

        // Parallelize BOTH SKN basis contractions across 2 threads!
        let (jl_basis0, jl_basis1) = talon_math::config::par_join(
            || jl.eval_basis_at(&ch0, fp0),
            || skn_eval_basis_gl2(&jl, &ch1),
        );

        let lam_w0_s: Vec<ExtElem> = lam_w0.iter().map(|&l| l.mul(b_jl0, fp0)).collect();
        let (lam1_0s, lam2_0s, lame_0s) = split_m_top_transpose_ext(&m_top, &lam_w0_s, fp0);
        let e_ev0 = eval_eq_lsb(&tau_norm0, &ch0[9..], fp0);
        let mut w1_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lam1_0s, fp0);
        let mut w2_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lam2_0s, fp0);
        let we_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lame_0s, fp0);

        let eq_ring_ev = eval_eq_lsb(&tau_coef, &ch0[..9], fp0)
            .mul(eval_eq_lsb(&tau_sig_ring, &ch0[9..], fp0), fp0);
        let w_ring_ev = eval_falcon_ring_weight_fast(
            records,
            &eq_sig_ring,
            &eq_coef,
            &ch0[..9],
            &ch0[9..],
            &self.ntt12289,
            fp0,
        );
        w1_ev0 = w1_ev0.add(b_ring.mul(eq_ring_ev, fp0), fp0);
        w2_ev0 = w2_ev0.add(b_ring.mul(w_ring_ev, fp0), fp0);

        let v1_0 = proof.sc_p0.final_v[0];
        let v2_0 = proof.sc_p0.final_v[1];
        let ve_0 = proof.sc_p0.final_v[2];
        let got_term0 = e_ev0
            .mul(v1_0.square(fp0).add(v2_0.square(fp0), fp0).add(ve_0.square(fp0), fp0), fp0)
            .add(w1_ev0.mul(v1_0, fp0), fp0)
            .add(w2_ev0.mul(v2_0, fp0), fp0)
            .add(we_ev0.mul(ve_0, fp0), fp0);
        if got_term0 != expected_term0 {
            return Err("Peregrine Prime-0 sumcheck terminal check failed");
        }

        let lam_w1_s: Vec<Gl2> = lam_w1.iter().map(|&l| l.mul(b_jl1)).collect();
        let (lam1_1s, lam2_1s, lame_1s) = split_m_top_transpose_gl2(&m_top, &lam_w1_s);
        let e_ev1 = eval_eq_gl2_lsb(&tau_norm1, &ch1[9..]);
        let w1_ev1 = skn_dot_basis_gl2(&jl_basis1, &lam1_1s);
        let w2_ev1 = skn_dot_basis_gl2(&jl_basis1, &lam2_1s);
        let we_ev1 = skn_dot_basis_gl2(&jl_basis1, &lame_1s);
        let v1_1 = proof.sc_p1.final_v[0];
        let v2_1 = proof.sc_p1.final_v[1];
        let ve_1 = proof.sc_p1.final_v[2];
        let got_term1 = e_ev1
            .mul(v1_1.square().add(v2_1.square()).add(ve_1.square()))
            .add(w1_ev1.mul(v1_1))
            .add(w2_ev1.mul(v2_1))
            .add(we_ev1.mul(ve_1));
        if got_term1 != expected_term1 {
            return Err("Peregrine Prime-1 sumcheck terminal check failed");
        }

        self.pcs.verify_epoch(
            &proof.comm_w,
            &self.zero_h_state.comm,
            &ch0,
            &ch0,
            &ch1,
            [v1_0, v2_0, ve_0],
            ExtElem::ZERO,
            [v1_1, v2_1, ve_1],
            &proof.kestrel_open,
            &mut tr,
            KESTREL_MAX_LEAF_L2_SQ,
        )
    }

    /// **Epoch-Registry Consensus Mode Prover** (Full 2-Stage Kestrel + Joint SKN!).
    pub fn aggregate_epoch(
        &self,
        registry: &EpochRegistry,
        common_target: &[i64; FALCON_N],
        bitmask: &[bool],
        sigs: &[Option<FalconSignature>],
    ) -> Result<EpochPeregrineProof, &'static str> {
        let p = &self.params;
        let n_sigs = p.n_sigs;
        assert_eq!(registry.n_validators, n_sigs);
        assert_eq!(bitmask.len(), n_sigs);
        assert_eq!(sigs.len(), n_sigs);

        let prof = std::env::var_os("PEREGRINE_PROFILE").is_some();
        let t_prep = std::time::Instant::now();
        let s_len = n_sigs * FALCON_N;
        let mut s1_flat = vec![0i64; s_len];
        let mut s2_flat = vec![0i64; s_len];
        let mut e_compact = vec![0i64; n_sigs * 4];

        let err_missing = std::sync::atomic::AtomicBool::new(false);
        let err_norm = std::sync::atomic::AtomicBool::new(false);
        let nt_prep = talon_math::config::num_threads()
            .min(n_sigs)
            .max(1);
        let sig_ch_p = (n_sigs + nt_prep - 1) / nt_prep;
        talon_math::config::par_scope(|s| {
            for (tid, ((s1_ch, s2_ch), ec_ch)) in s1_flat
                .chunks_mut(sig_ch_p * FALCON_N)
                .zip(s2_flat.chunks_mut(sig_ch_p * FALCON_N))
                .zip(e_compact.chunks_mut(sig_ch_p * 4))
                .enumerate()
            {
                let start = tid * sig_ch_p;
                let cnt = ec_ch.len() / 4;
                let missing_ref = &err_missing;
                let norm_ref = &err_norm;
                s.spawn(move || {
                    for li in 0..cnt {
                        let i = start + li;
                        let mut sq = 0u64;
                        if bitmask[i] {
                            let Some(sig) = sigs[i].as_ref() else {
                                missing_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            let d1 = &mut s1_ch[li * FALCON_N..(li + 1) * FALCON_N];
                            let d2 = &mut s2_ch[li * FALCON_N..(li + 1) * FALCON_N];
                            d1.copy_from_slice(&sig.s1);
                            d2.copy_from_slice(&sig.s2);
                            for j in 0..FALCON_N {
                                let a = sig.s1[j];
                                let b = sig.s2[j];
                                sq += (a * a + b * b) as u64;
                            }
                            if sq > FALCON_BETA_SQ {
                                norm_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                        let e4 = lagrange_four_squares(FALCON_BETA_SQ - sq);
                        ec_ch[li * 4..li * 4 + 4].copy_from_slice(&e4);
                    }
                });
            }
        });
        if err_missing.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("missing signature for participating validator");
        }
        if err_norm.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("input Falcon signature exceeds beta^2 norm bound");
        }

        let mut mask_bytes = vec![0u8; (n_sigs + 7) / 8];
        for (i, &b) in bitmask.iter().enumerate() {
            if b {
                mask_bytes[i / 8] |= 1u8 << (i % 8);
            }
        }

        let mut tr = Transcript::new(b"peregrine_epoch_v4");
        tr.absorb_bytes(b"epoch_pk_digest", &registry.epoch_pk_digest);
        tr.absorb_bytes(b"bitmask", &mask_bytes);
        tr.absorb_i64_slice(b"common_target", common_target);
        let ms_prep = if prof { t_prep.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        // 1. ONE Goldilocks-only Kestrel commitment to `[S1 | S2 | E]` (`3.00 KiB`, ZERO `e_pad` alloc!)
        let st_w = self.pcs.commit_witness_compact(&s1_flat, &s2_flat, &e_compact);
        let comm_w = st_w.comm.clone();
        tr.absorb_bytes(b"comm_w", &comm_w.digest);
        let ms_commit = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        // 2. Single Joint 128-bit `(32x32)` Structured Kane-Nelson norm projection (`4.00 KiB`)!
        let jl_seed = tr.challenge_seed(b"skn_seed");
        let mtop_seed = tr.challenge_seed(b"skn_mtop_seed");
        let (jl, m_top) = talon_math::config::par_join(
            || StructuredKaneNelson::from_seed(jl_seed, s_len, p.jl_rows),
            || KaneNelsonMatrix::from_seed(&mtop_seed, 0x7090, 3 * p.jl_rows, p.jl_rows, 32),
        );

        let (proj_s1, proj_s2) = jl.project_pair_with_intermediates(&s1_flat, &s2_flat);
        let proj_e = jl.project_sparse_blocks_with_intermediates(&e_compact, 4, FALCON_N);
        let p_w = apply_m_top_i64(&m_top, &proj_s1.output, &proj_s2.output, &proj_e.output);
        tr.absorb_i64_slice(b"p_w", &p_w);
        let ms_skn = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        let d_sig = n_sigs.trailing_zeros() as usize;

        // 3a. Prime 0 (`12289`) MSB-First Deferred-Projection Unified Sumcheck
        let fp0 = p.fp0;
        let tau_norm0 = tr.challenge_ext_vec(b"tau_norm0", d_sig, fp0);
        let eq_norm_sig0 = build_eq_table_lsb(&tau_norm0, fp0);
        let lam_w0 = tr.challenge_ext_vec(b"lam_jl0", p.jl_rows, fp0);
        let b_jl0 = tr.challenge_ext(b"b_jl0", fp0);
        let lam_w0_s: Vec<ExtElem> = lam_w0.iter().map(|&l| l.mul(b_jl0, fp0)).collect();
        let (lam1_0s, lam2_0s, lame_0s) = split_m_top_transpose_ext(&m_top, &lam_w0_s, fp0);

        let tau_coef = tr.challenge_ext_vec(b"tau_ring_coef", 9, fp0);
        let tau_sig_ring = tr.challenge_ext_vec(b"tau_ring_sig", d_sig, fp0);
        let b_ring = tr.challenge_ext(b"b_ring", fp0);
        let eq_coef = build_eq_table_lsb(&tau_coef, fp0);
        let eq_sig_ring = build_eq_table_lsb(&tau_sig_ring, fp0);
        let eq_sig_scaled: Vec<ExtElem> = eq_sig_ring.iter().map(|&e| e.mul(b_ring, fp0)).collect();
        let ms_w2ring = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();
        let ring_ctx = Some(FalconRingMsbCtx {
            eq_sig_scaled,
            eq_coef: eq_coef.clone(),
            h_ntt: &registry.h_ntt,
            ntt: &self.ntt12289,
        });

        let (sc_p0, pt0) = prove_peregrine_msb_deferred(
            eq_norm_sig0,
            &s1_flat,
            &s2_flat,
            &e_compact,
            &jl,
            [&proj_s1, &proj_s2, &proj_e],
            [&lam1_0s, &lam2_0s, &lame_0s],
            ring_ctx,
            fp0,
            &mut tr,
            b"sc_uni0",
        );
        let ms_sc0 = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        // 3b. Prime 1 (`Goldilocks`) MSB-First Deferred-Projection Unified Sumcheck
        let tau_norm1 = tr.challenge_gl2_vec(b"tau_norm1", d_sig);
        let eq_norm_sig1 = build_eq_table_gl2_lsb(&tau_norm1);
        let lam_w1 = tr.challenge_gl2_vec(b"lam_jl1", p.jl_rows);
        let b_jl1 = tr.challenge_gl2(b"b_jl1");
        let lam_w1_s: Vec<Gl2> = lam_w1.iter().map(|&l| l.mul(b_jl1)).collect();
        let (lam1_1s, lam2_1s, lame_1s) = split_m_top_transpose_gl2(&m_top, &lam_w1_s);

        let (sc_p1, pt1) = prove_peregrine_msb_deferred_gl2(
            eq_norm_sig1,
            &s1_flat,
            &s2_flat,
            &e_compact,
            &jl,
            [&proj_s1, &proj_s2, &proj_e],
            [&lam1_1s, &lam2_1s, &lame_1s],
            &mut tr,
            b"sc_uni1",
        );
        drop((proj_s1, proj_s2, proj_e));
        let ms_sc1 = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        // 4. O(log N) Public-Key Ring-Weight Offloading via EXACT Rank-1 Tensor Sumcheck!
        // `pk_weight(j, i) = u_ring[j] * sig_w[i]` (ZERO 805 MiB allocation, ZERO ExtElem::mul on N!):
        //   - Pass 1: `h_col[j] = sum_i sig_w[i] * H[i, j]` (`512` elems) -> `w_ring_eval = <u_ring, h_col>`
        //   - Rounds 0..9 (LSB `j`): `prove_deg2(u_ring, h_col)` on `512` elems (< 0.05 ms!)
        //   - Pass 2: `h_sig[i] = sum_j eq(ch_low)[j] * H[i, j]` (`n_sigs` elems)
        //   - Rounds 9..9+d_sig (MSB `i`): `prove_deg2(sig_w * u_final, h_sig)` on `n_sigs` elems (~1 ms!)
        let eq_r_coef = build_eq_table_lsb(&pt0[..9], fp0);
        let eq_r_sig = build_eq_table_lsb(&pt0[9..], fp0);
        let u_ring = compute_u_ring_512(&eq_coef, &eq_r_coef, &self.ntt12289, fp0);
        let sig_w: Vec<ExtElem> = (0..n_sigs)
            .map(|i| eq_sig_ring[i].mul(eq_r_sig[i], fp0))
            .collect();

        let nt = talon_math::config::num_threads()
            .min(n_sigs)
            .max(1);
        let sig_ch = (n_sigs + nt - 1) / nt;

        // Pass 1: `h_col[0..512] = sum_i sig_w[i] * H[i, j]` (thread-local 48 KiB L1-resident ExtAcc[512]!)
        let mut partial_cols: Vec<Vec<ExtAcc>> = (0..nt).map(|_| vec![ExtAcc::ZERO; FALCON_N]).collect();
        talon_math::config::par_scope(|s| {
            let sw_ref = &sig_w;
            let hu_ref = &registry.h_u16;
            for (t, col_slot) in partial_cols.iter_mut().enumerate() {
                let s_start = t * sig_ch;
                let s_end = (s_start + sig_ch).min(n_sigs);
                if s_start >= s_end {
                    continue;
                }
                s.spawn(move || {
                    for i in s_start..s_end {
                        let sw = sw_ref[i];
                        let h_row = &hu_ref[i * FALCON_N..(i + 1) * FALCON_N];
                        for j in 0..FALCON_N {
                            let hij = h_row[j] as u32;
                            if hij != 0 {
                                col_slot[j].add_scaled_u32(sw, hij, fp0.deg);
                            }
                        }
                    }
                });
            }
        });
        let mut h_col = vec![ExtElem::ZERO; FALCON_N];
        let mut w_ring_acc = ExtAcc::ZERO;
        for j in 0..FALCON_N {
            let mut acc = ExtAcc::ZERO;
            for pc in &partial_cols {
                acc.add_acc(&pc[j], fp0.deg);
            }
            let hj = acc.finalize(fp0);
            h_col[j] = hj;
            w_ring_acc.add_assign(u_ring[j].mul(hj, fp0), fp0.deg);
        }
        let w_ring_eval = w_ring_acc.finalize(fp0);
        tr.absorb_ext(b"w_ring_eval", &w_ring_eval, fp0);

        // Rounds 0..9 on 512 elements!
        let (pf_low, ch_low) = prove_deg2(u_ring, h_col, fp0, &mut tr, b"sc_pk_off");
        let u_final = pf_low.final_a;
        let eq_low = build_eq_table_lsb(&ch_low, fp0);

        // Pass 2: `h_sig[i] = sum_j eq_low[j] * H[i, j]` AND `w_high_scaled[i] = sig_w[i] * u_final`!
        let mut h_sig = vec![ExtElem::ZERO; n_sigs];
        let mut w_high_scaled = vec![ExtElem::ZERO; n_sigs];
        talon_math::config::par_scope(|s| {
            let sw_ref = &sig_w;
            let eq_ref = &eq_low;
            let hu_ref = &registry.h_u16;
            for (t, (hs_ch, ws_ch)) in h_sig
                .chunks_mut(sig_ch)
                .zip(w_high_scaled.chunks_mut(sig_ch))
                .enumerate()
            {
                let s_start = t * sig_ch;
                let s_cnt = hs_ch.len();
                s.spawn(move || {
                    for li in 0..s_cnt {
                        let i = s_start + li;
                        ws_ch[li] = sw_ref[i].mul(u_final, fp0);
                        let h_row = &hu_ref[i * FALCON_N..(i + 1) * FALCON_N];
                        let mut acc = ExtAcc::ZERO;
                        for j in 0..FALCON_N {
                            let hij = h_row[j] as u32;
                            if hij != 0 {
                                acc.add_scaled_u32(eq_ref[j], hij, fp0.deg);
                            }
                        }
                        hs_ch[li] = acc.finalize(fp0);
                    }
                });
            }
        });

        // Rounds 9..9+d_sig on `n_sigs` elements!
        let (pf_high, ch_high) = prove_deg2(w_high_scaled, h_sig, fp0, &mut tr, b"sc_pk_off");
        let mut offload_rounds = pf_low.rounds;
        offload_rounds.extend(pf_high.rounds);
        let sc_pk_offload = SumcheckProofDeg2 {
            rounds: offload_rounds,
            final_a: pf_high.final_a,
            final_b: pf_high.final_b,
        };
        let mut ch_h = ch_low;
        ch_h.extend(ch_high);
        let ms_offload = if prof { t_phase.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_phase = std::time::Instant::now();

        // 5. Full 2-Stage Kestrel Opening settling `(S1, S2, E, H)` across `(pt0, ch_h, pt1)`!
        // Note: `registry.h_centered[i] == registry.h_flat[i] (mod 12289)` identically!
        let kestrel_open = self.pcs.open_epoch_compact(
            &s1_flat,
            &s2_flat,
            &e_compact,
            &registry.h_centered,
            &st_w,
            &registry.st_h,
            &pt0,
            &ch_h,
            &pt1,
            &mut tr,
        );
        drop((s1_flat, s2_flat, e_compact));
        if prof {
            let ms_kestrel = t_phase.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  [PROFILE N={}] prep={:.1}ms | commit_w={:.1}ms | skn={:.1}ms | w2_ring={:.1}ms | sc_p0={:.1}ms | sc_p1={:.1}ms | pk_offload={:.1}ms | kestrel_open={:.1}ms",
                n_sigs, ms_prep, ms_commit, ms_skn, ms_w2ring, ms_sc0, ms_sc1, ms_offload, ms_kestrel
            );
        }

        Ok(EpochPeregrineProof {
            comm_w,
            p_w,
            sc_p0,
            sc_p1,
            w_ring_eval,
            sc_pk_offload,
            kestrel_open,
        })
    }

    /// **True O(log N) Epoch-Mode Verifier** (Full 2-Stage Kestrel + Joint SKN — ZERO raw PKs!).
    pub fn verify_epoch(
        &self,
        vk: &EpochVerifierKey,
        common_target: &[i64; FALCON_N],
        bitmask: &[bool],
        proof: &EpochPeregrineProof,
    ) -> Result<(), &'static str> {
        let prof = std::env::var_os("PEREGRINE_PROFILE").is_some();
        let t_ver0 = std::time::Instant::now();
        let p = &self.params;
        let n_sigs = p.n_sigs;
        let s_len = n_sigs * FALCON_N;
        if vk.n_validators != n_sigs
            || bitmask.len() != n_sigs
            || proof.p_w.len() != p.jl_rows
        {
            return Err("EpochPeregrine proof dimension mismatch");
        }

        let mut mask_bytes = vec![0u8; (n_sigs + 7) / 8];
        for (i, &b) in bitmask.iter().enumerate() {
            if b {
                mask_bytes[i / 8] |= 1u8 << (i % 8);
            }
        }

        let mut tr = Transcript::new(b"peregrine_epoch_v4");
        tr.absorb_bytes(b"epoch_pk_digest", &vk.epoch_pk_digest);
        tr.absorb_bytes(b"bitmask", &mask_bytes);
        tr.absorb_i64_slice(b"common_target", common_target);
        tr.absorb_bytes(b"comm_w", &proof.comm_w.digest);

        let jl_seed = tr.challenge_seed(b"skn_seed");
        let mtop_seed = tr.challenge_seed(b"skn_mtop_seed");
        tr.absorb_i64_slice(b"p_w", &proof.p_w);
        if !proof.p_w.iter().all(|&x| x >= i32::MIN as i64 && x <= i32::MAX as i64) {
            return Err("EpochPeregrine projection entry exceeds i32 wire range");
        }

        let d_sig = n_sigs.trailing_zeros() as usize;

        // Prime 0 (`12289`) challenge replay (exact transcript order preserved!)
        let fp0 = p.fp0;
        let tau_norm0 = tr.challenge_ext_vec(b"tau_norm0", d_sig, fp0);
        let lam_w0 = tr.challenge_ext_vec(b"lam_jl0", p.jl_rows, fp0);
        let b_jl0 = tr.challenge_ext(b"b_jl0", fp0);
        let tau_coef = tr.challenge_ext_vec(b"tau_ring_coef", 9, fp0);
        let tau_sig_ring = tr.challenge_ext_vec(b"tau_ring_sig", d_sig, fp0);
        let b_ring = tr.challenge_ext(b"b_ring", fp0);

        // Compute `mask_sum = sum_{i: bitmask[i]} eq(tau_sig_ring, i)` in parallel with `(jl, m_top)`!
        // Uses exact identity `sum_{i in [N]} eq(tau, i) = 1` so sparse-absent bitmasks take O(k log N)!
        let n_absent = bitmask.iter().filter(|&&b| !b).count();
        let compute_mask_sum = || -> ExtElem {
            if n_absent == 0 {
                return ExtElem::one();
            }
            if n_absent == n_sigs {
                return ExtElem::ZERO;
            }
            let sparse_thr = n_sigs / (d_sig.max(1) * 2);
            if n_absent <= sparse_thr {
                let one_m: Vec<ExtElem> = tau_sig_ring
                    .iter()
                    .map(|&t| ExtElem::one().sub(t, fp0))
                    .collect();
                let mut absent_acc = ExtAcc::ZERO;
                for (i, &b) in bitmask.iter().enumerate() {
                    if !b {
                        let mut prod = ExtElem::one();
                        for bit in 0..d_sig {
                            let f = if ((i >> bit) & 1) == 0 {
                                one_m[bit]
                            } else {
                                tau_sig_ring[bit]
                            };
                            prod = prod.mul(f, fp0);
                        }
                        absent_acc.add_assign(prod, fp0.deg);
                    }
                }
                return ExtElem::one().sub(absent_acc.finalize(fp0), fp0);
            }
            let eq_sig_ring = build_eq_table_lsb(&tau_sig_ring, fp0);
            let mut mask_sum = ExtAcc::ZERO;
            for i in 0..n_sigs {
                if bitmask[i] {
                    mask_sum.add_assign(eq_sig_ring[i], fp0.deg);
                }
            }
            mask_sum.finalize(fp0)
        };

        let (jl, m_top, mask_sum_val) = talon_math::config::par_join3(
            || StructuredKaneNelson::from_seed(jl_seed, s_len, p.jl_rows),
            || KaneNelsonMatrix::from_seed(&mtop_seed, 0x7090, 3 * p.jl_rows, p.jl_rows, 32),
            compute_mask_sum,
        );

        let thr_joint =
            (m_top.s as u128) * jl.expected_sq_multiplier() * 3 * (n_sigs as u128) * (FALCON_BETA_SQ as u128) * 4;
        if !StructuredKaneNelson::verify_norm_bound(&proof.p_w, thr_joint) {
            return Err("EpochPeregrine joint Structured Kane-Nelson norm bound exceeded");
        }

        let mut jl_dot0 = ExtElem::ZERO;
        for i in 0..p.jl_rows {
            jl_dot0 = jl_dot0.add(lam_w0[i].scale_i64(proof.p_w[i], fp0), fp0);
        }
        let mut claim0 = ExtElem::from_i64(FALCON_BETA_SQ as i64, fp0).add(b_jl0.mul(jl_dot0, fp0), fp0);

        let eq_coef = build_eq_table_lsb(&tau_coef, fp0);
        let mut tgt_sum = ExtAcc::ZERO;
        for j in 0..FALCON_N {
            let cj = common_target[j] as u32;
            if cj != 0 {
                tgt_sum.add_scaled_u32(eq_coef[j], cj, fp0.deg);
            }
        }
        let c_eval = mask_sum_val.mul(tgt_sum.finalize(fp0), fp0);
        claim0 = claim0.add(b_ring.mul(c_eval, fp0), fp0);

        let (mut ch0, expected_term0) =
            verify_unified_rounds(claim0, &proof.sc_p0, fp0, &mut tr, b"sc_uni0")?;
        if proof.sc_p0.final_v.len() != 3 {
            return Err("EpochPeregrine Prime-0 sumcheck final_v len mismatch");
        }
        ch0.reverse();

        // Prime 1 (`Goldilocks`) sumcheck replay
        let tau_norm1 = tr.challenge_gl2_vec(b"tau_norm1", d_sig);
        let lam_w1 = tr.challenge_gl2_vec(b"lam_jl1", p.jl_rows);
        let b_jl1 = tr.challenge_gl2(b"b_jl1");

        let mut jl_dot1 = Gl2Acc::ZERO;
        for i in 0..p.jl_rows {
            jl_dot1.add_scaled_i64(lam_w1[i], proof.p_w[i]);
        }
        let claim1 = Gl2::from_i64(FALCON_BETA_SQ as i64).add(b_jl1.mul(jl_dot1.finalize()));

        let (mut ch1, expected_term1) =
            verify_unified_rounds_gl2(claim1, &proof.sc_p1, &mut tr, b"sc_uni1")?;
        if proof.sc_p1.final_v.len() != 3 {
            return Err("EpochPeregrine Prime-1 sumcheck final_v len mismatch");
        }
        ch1.reverse();

        let t_skn0 = std::time::Instant::now();
        // Parallelize BOTH SKN basis contractions across persistent rayon pool!
        let (jl_basis0, jl_basis1) = talon_math::config::par_join(
            || jl.eval_basis_at(&ch0, fp0),
            || skn_eval_basis_gl2(&jl, &ch1),
        );
        let ms_v_skn = if prof { t_skn0.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };

        let lam_w0_s: Vec<ExtElem> = lam_w0.iter().map(|&l| l.mul(b_jl0, fp0)).collect();
        let (lam1_0s, lam2_0s, lame_0s) = split_m_top_transpose_ext(&m_top, &lam_w0_s, fp0);
        let e_ev0 = eval_eq_lsb(&tau_norm0, &ch0[9..], fp0);
        let mut w1_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lam1_0s, fp0);
        let mut w2_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lam2_0s, fp0);
        let we_ev0 = StructuredKaneNelson::dot_basis(&jl_basis0, &lame_0s, fp0);

        let eq_ring_ev = eval_eq_lsb(&tau_coef, &ch0[..9], fp0)
            .mul(eval_eq_lsb(&tau_sig_ring, &ch0[9..], fp0), fp0);
        w1_ev0 = w1_ev0.add(b_ring.mul(eq_ring_ev, fp0), fp0);
        w2_ev0 = w2_ev0.add(b_ring.mul(proof.w_ring_eval, fp0), fp0);

        let v1_0 = proof.sc_p0.final_v[0];
        let v2_0 = proof.sc_p0.final_v[1];
        let ve_0 = proof.sc_p0.final_v[2];
        let got_term0 = e_ev0
            .mul(v1_0.square(fp0).add(v2_0.square(fp0), fp0).add(ve_0.square(fp0), fp0), fp0)
            .add(w1_ev0.mul(v1_0, fp0), fp0)
            .add(w2_ev0.mul(v2_0, fp0), fp0)
            .add(we_ev0.mul(ve_0, fp0), fp0);
        if got_term0 != expected_term0 {
            return Err("EpochPeregrine Prime-0 sumcheck terminal check failed");
        }

        let lam_w1_s: Vec<Gl2> = lam_w1.iter().map(|&l| l.mul(b_jl1)).collect();
        let (lam1_1s, lam2_1s, lame_1s) = split_m_top_transpose_gl2(&m_top, &lam_w1_s);
        let e_ev1 = eval_eq_gl2_lsb(&tau_norm1, &ch1[9..]);
        let w1_ev1 = skn_dot_basis_gl2(&jl_basis1, &lam1_1s);
        let w2_ev1 = skn_dot_basis_gl2(&jl_basis1, &lam2_1s);
        let we_ev1 = skn_dot_basis_gl2(&jl_basis1, &lame_1s);
        let v1_1 = proof.sc_p1.final_v[0];
        let v2_1 = proof.sc_p1.final_v[1];
        let ve_1 = proof.sc_p1.final_v[2];
        let got_term1 = e_ev1
            .mul(v1_1.square().add(v2_1.square()).add(ve_1.square()))
            .add(w1_ev1.mul(v1_1))
            .add(w2_ev1.mul(v2_1))
            .add(we_ev1.mul(ve_1));
        if got_term1 != expected_term1 {
            return Err("EpochPeregrine Prime-1 sumcheck terminal check failed");
        }

        // Verify O(log N) Public-Key Ring-Weight Offload sumcheck BEFORE Kestrel opening!
        tr.absorb_ext(b"w_ring_eval", &proof.w_ring_eval, fp0);
        let ch_h = verify_deg2(proof.w_ring_eval, &proof.sc_pk_offload, fp0, &mut tr, b"sc_pk_off")?;

        let eq_r_coef = build_eq_table_lsb(&ch0[..9], fp0);
        let u_ring = compute_u_ring_512(&eq_coef, &eq_r_coef, &self.ntt12289, fp0);
        let u_ring_ev = eval_mle_lsb(u_ring, &ch_h[..9], fp0);
        let one = ExtElem::one();
        let mut sig_w_ev = one;
        for k in 0..d_sig {
            let tk = tau_sig_ring[k];
            let rk = ch0[9 + k];
            let xk = ch_h[9 + k];
            let term0 = one.sub(xk, fp0).mul(one.sub(tk, fp0), fp0).mul(one.sub(rk, fp0), fp0);
            let term1 = xk.mul(tk, fp0).mul(rk, fp0);
            sig_w_ev = sig_w_ev.mul(term0.add(term1, fp0), fp0);
        }
        if proof.sc_pk_offload.final_a != sig_w_ev.mul(u_ring_ev, fp0) {
            return Err("EpochPeregrine pk offload weight mismatch");
        }

        // Verify Full 2-Stage Kestrel Opening settling `(S1, S2, E, H)` across `(ch0, ch_h, ch1)`!
        let t_kpcs = std::time::Instant::now();
        let res = self.pcs.verify_epoch(
            &proof.comm_w,
            &vk.comm_h,
            &ch0,
            &ch_h,
            &ch1,
            [v1_0, v2_0, ve_0],
            proof.sc_pk_offload.final_b,
            [v1_1, v2_1, ve_1],
            &proof.kestrel_open,
            &mut tr,
            KESTREL_MAX_LEAF_L2_SQ,
        );
        if prof {
            let ms_v_kpcs = t_kpcs.elapsed().as_secs_f64() * 1000.0;
            let ms_v_tot = t_ver0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "  [VPROF N={}] tot={:.2}ms | skn_basis={:.2}ms | pcs_verify={:.2}ms | other={:.2}ms",
                n_sigs,
                ms_v_tot,
                ms_v_skn,
                ms_v_kpcs,
                ms_v_tot - ms_v_skn - ms_v_kpcs
            );
        }
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::transcript::FastPrng;

    fn make_valid_falcon_batch(n_sigs: usize, ntt: &NttPlan) -> (Vec<FalconRecord>, Vec<FalconSignature>) {
        let mut prng = FastPrng::from_seed(&[0x42; 32], 1);
        let mut records = Vec::with_capacity(n_sigs);
        let mut sigs = Vec::with_capacity(n_sigs);
        for _ in 0..n_sigs {
            let mut pk_h = [0i64; FALCON_N];
            let mut s1 = [0i64; FALCON_N];
            let mut s2 = [0i64; FALCON_N];
            for j in 0..FALCON_N {
                pk_h[j] = (prng.next_u64() % FALCON_Q as u64) as i64;
                s1[j] = ((prng.next_u64() % 301) as i64) - 150;
                s2[j] = ((prng.next_u64() % 301) as i64) - 150;
            }
            let h_i32: Vec<i32> = pk_h.iter().map(|&x| x as i32).collect();
            let s2_i32: Vec<i32> = s2.iter().map(|&x| x as i32).collect();
            let prod = ntt.negacyclic_mul(&h_i32, &s2_i32);
            let mut target_c = [0i64; FALCON_N];
            for j in 0..FALCON_N {
                target_c[j] = (s1[j] + prod[j] as i64).rem_euclid(FALCON_Q);
            }
            let rec = FalconRecord { pk_h, target_c };
            let sig = FalconSignature { s1, s2 };
            assert!(sig.verify_native(&rec, ntt));
            records.push(rec);
            sigs.push(sig);
        }
        (records, sigs)
    }

    #[test]
    fn test_lagrange_four_squares() {
        for &n in &[0u64, 1, 7, 15, 1024, 123_456, 7_654_321, FALCON_BETA_SQ] {
            let [a, b, c, d] = lagrange_four_squares(n);
            assert_eq!((a * a + b * b + c * c + d * d) as u64, n);
        }
    }

    #[test]
    fn test_peregrine_v4_kestrel_end_to_end_honest_and_forgeries() {
        let params = PeregrineParams::new_128bit(8);
        let agg = PeregrineAggregator::setup(params);
        let (records, sigs) = make_valid_falcon_batch(8, &agg.ntt12289);

        let proof = agg.aggregate(&records, &sigs).expect("honest aggregate");
        agg.verify(&records, &proof)
            .expect("honest Peregrine v4 (Full 2-Stage Kestrel + Joint SKN) proof MUST verify!");

        // Forgery 1: wrong target c_0
        let mut bad_rec = records.clone();
        bad_rec[0].target_c[0] = (bad_rec[0].target_c[0] + 1) % FALCON_Q;
        assert!(agg.verify(&bad_rec, &proof).is_err());

        // Forgery 2: wrong public key h_3
        let mut bad_rec2 = records.clone();
        bad_rec2[3].pk_h[7] = (bad_rec2[3].pk_h[7] + 1) % FALCON_Q;
        assert!(agg.verify(&bad_rec2, &proof).is_err());

        // Forgery 3: tampered joint SKN projection
        let mut bad_pf = proof.clone();
        bad_pf.p_w[0] += 1;
        assert!(agg.verify(&records, &bad_pf).is_err());

        // Forgery 4: oversized signature
        let mut bad_sigs = sigs.clone();
        bad_sigs[0].s1[0] = 6000;
        assert!(agg.aggregate(&records, &bad_sigs).is_err());

        // Forgery 5: oversized Kestrel tail leaf entry (breaks 21-bit wire bound!)
        let mut bad_leaf = proof.clone();
        bad_leaf.kestrel_open.tail.leaf[0] += 1i64 << 21;
        assert_eq!(
            agg.verify(&records, &bad_leaf),
            Err("kt32 leaf exceeds 21-bit wire bound")
        );
    }

    #[test]
    fn test_peregrine_v4_epoch_registry_kestrel_ologn_verify() {
        let n_sigs = 16;
        let params = PeregrineParams::new_128bit(n_sigs);
        let agg = PeregrineAggregator::setup(params);

        let mut prng = FastPrng::from_seed(&[0x99; 32], 1);
        let mut common_target = [0i64; FALCON_N];
        for j in 0..FALCON_N {
            common_target[j] = (prng.next_u64() % FALCON_Q as u64) as i64;
        }
        let mut pks = Vec::with_capacity(n_sigs);
        let mut bitmask = vec![true; n_sigs];
        bitmask[3] = false;
        bitmask[11] = false;
        let mut sigs = Vec::with_capacity(n_sigs);

        for i in 0..n_sigs {
            let mut pk_h = [0i64; FALCON_N];
            for j in 0..FALCON_N {
                pk_h[j] = (prng.next_u64() % FALCON_Q as u64) as i64;
            }
            pks.push(pk_h);
            if bitmask[i] {
                let mut s1 = [0i64; FALCON_N];
                let mut s2 = [0i64; FALCON_N];
                for j in 0..FALCON_N {
                    s1[j] = ((prng.next_u64() % 201) as i64) - 100;
                    s2[j] = ((prng.next_u64() % 201) as i64) - 100;
                }
                let mut s2_ntt: Vec<i32> = s2.iter().map(|&x| x as i32).collect();
                agg.ntt12289.forward(&mut s2_ntt);
                while s2_ntt.iter().any(|&v| v % 12289 == 0) {
                    s2[0] += 1;
                    s2_ntt = s2.iter().map(|&x| x as i32).collect();
                    agg.ntt12289.forward(&mut s2_ntt);
                }
                let mut rhs_ntt: Vec<i32> = (0..FALCON_N)
                    .map(|j| (common_target[j] - s1[j]).rem_euclid(FALCON_Q) as i32)
                    .collect();
                agg.ntt12289.forward(&mut rhs_ntt);
                let mut h_ntt = vec![0i32; FALCON_N];
                for slot in 0..FALCON_N {
                    let inv = talon_math::field::ext_field::mod_inv_const(
                        (s2_ntt[slot] as i64).rem_euclid(FALCON_Q) as u64,
                        FALCON_Q as u64,
                    );
                    h_ntt[slot] =
                        (((rhs_ntt[slot] as i64).rem_euclid(FALCON_Q) as u64 * inv) % FALCON_Q as u64)
                            as i32;
                }
                agg.ntt12289.inverse(&mut h_ntt);
                for j in 0..FALCON_N {
                    pks[i][j] = (h_ntt[j] as i64).rem_euclid(FALCON_Q);
                }
                let sig = FalconSignature { s1, s2 };
                assert!(sig.verify_native(
                    &FalconRecord { pk_h: pks[i], target_c: common_target },
                    &agg.ntt12289
                ));
                sigs.push(Some(sig));
            } else {
                sigs.push(None);
            }
        }

        let registry = EpochRegistry::build(&agg.pcs, &pks);
        let vk = registry.verifier_key();

        let proof = agg.aggregate_epoch(&registry, &common_target, &bitmask, &sigs).unwrap();
        agg.verify_epoch(&vk, &common_target, &bitmask, &proof)
            .expect("honest EpochPeregrine v4 Kestrel proof MUST verify!");
        // Canonical wire roundtrip + truncation rejection on EpochPeregrineProof!
        let ebytes = proof.to_bytes();
        let edec = EpochPeregrineProof::from_bytes(&ebytes).unwrap();
        agg.verify_epoch(&vk, &common_target, &bitmask, &edec)
            .expect("wire-decoded EpochPeregrineProof MUST verify!");
        assert!(EpochPeregrineProof::from_bytes(&ebytes[..ebytes.len() - 1]).is_err());

        // Adversarial 1: flipping a bitmask bit (claiming validator 3 signed!) MUST fail!
        let mut bad_mask = bitmask.clone();
        bad_mask[3] = true;
        assert!(agg.verify_epoch(&vk, &common_target, &bad_mask, &proof).is_err());

        // Adversarial 2: changing block message/target MUST fail!
        let mut bad_target = common_target;
        bad_target[0] = (bad_target[0] + 1) % FALCON_Q;
        assert!(agg.verify_epoch(&vk, &bad_target, &bitmask, &proof).is_err());

        // Adversarial 3: tampering with w_ring_eval MUST fail!
        let mut bad_pf = proof.clone();
        bad_pf.w_ring_eval = bad_pf.w_ring_eval.add(ExtElem::one(), agg.params.fp0);
        assert!(agg.verify_epoch(&vk, &common_target, &bitmask, &bad_pf).is_err());

        // Adversarial 4: tampering with kestrel tail leaf MUST fail!
        let mut bad_leaf = proof.clone();
        bad_leaf.kestrel_open.tail.leaf[0] += 1;
        assert!(agg.verify_epoch(&vk, &common_target, &bitmask, &bad_leaf).is_err());

        // Adversarial 5: tampering with sc_pk_offload.final_b (H eval at ch_h) MUST fail!
        let mut bad_hb = proof.clone();
        bad_hb.sc_pk_offload.final_b = bad_hb.sc_pk_offload.final_b.add(ExtElem::one(), agg.params.fp0);
        assert!(agg.verify_epoch(&vk, &common_target, &bitmask, &bad_hb).is_err());
    }
}
