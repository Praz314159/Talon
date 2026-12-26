//! Full FN-DSA v1.2 **exact compressed-encoding** signature aggregation (`Peregrine-FNDSA`).
//!
//! Proves the **exact same statement** as Aerie (`specs/falcon.md` §2.2 & §4.1) from identical
//! canonical raw bytes (`897`-byte verifying keys, `666`-byte padded signatures, messages, salts):
//! 1. Ring congruence: `s1_i + h_i * s2_i == c_i (mod 12289)` with
//!    `c_i = HashToPoint(salt_i || SHAKE256(pk_i, 64) || 0x00 || 0x00 || msg_i)`.
//! 2. Euclidean norm bound: `||s1_i||_2^2 + ||s2_i||_2^2 <= 34_034_726`.
//! 3. Exact compressed-signature encodability: `|s2_{i,j}| <= 2047` for all `j` and
//!    `sum_{j=0..511} floor(|s2_{i,j}| / 128) <= 392`.
//!
//! Architecture over `F_{q^2}` (`q = 2^64 - 59`) backed by `kestrel-pcs` + Lean-verified `Bin1^(2)`:
//! - 7 active compact `i16` witness blocks `[S1 | K | E | sigma | a0 | a1 | a2]` inside an
//!   `8 * 512 * N` Kestrel hypercube (`setup_compact_with_active(..., Some(7 * 512 * N))`),
//!   where `E[i, 0..4]` holds the 4-squares norm slack and `E[i, 4..8]` holds the 4-squares
//!   unary-budget slack (zero extra budget-digit polynomials!).
//! - **Stage 1 (deg-3 `basis16_product`):** proves `Q16_lo(P_Z) * Q16_hi(P_Z) = 0` for `Z in {a1, a2}`
//!   using 64-pair Round-0 histogram bucketing, Gruen `eq`-factoring, and direct-from-`i16`
//!   64-entry LUTs through Round 1 (quarter-size `Q64Ext` materialization).
//! - **Stage 2 (deg-5 `range_leaf`):** proves `Q8(P_{a0}) = 0` and links `Q16_{lo,hi}(P_{a1,a2})`
//!   to Stage-1 claims using 16/64-pair Round-0 histograms, Gruen `eq`-factoring, combined Horner
//!   quartics, and direct-from-`i16` LUTs through Round 1 (`0` muls for `a0` in Round 1!).
//! - **Stage 3 (unified deg-3):** shares Stage-2 `r2_sig` for norm + budget equality, pre-scales
//!   `ec2_d[0..4]`, keeps `(sigma, a0, a1, a2)` in compact `i16` + L1 LUTs through Round 1 (saving
//!   `512 MiB` DRAM!), and batches all 7 witness blocks + deferred `Bin1^(2)` into ONE Kestrel PCS open.

use std::time::Instant;

use kestrel_pcs::{
    KestrelCommitment, KestrelParams, KestrelProfile, KestrelProof, Q64SisNode, TailMode,
    commit_i16, open_i16_with_seed, verify_with_seed,
};
use talon_math::arch::avx512::Avx512Q64Token;
use talon_math::config::{ProverConfig, num_threads, par_map_range, par_scope};
use talon_math::error::WireError;
use talon_math::field::goldilocks::GlNttPlan;
use talon_math::field::q64::{
    Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec,
    eval_eq_q64_lsb, q_from_i64, q_inv,
};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level};
use talon_math::projections::kane_nelson::absorb_kn_y;
use talon_math::ring::ifma_ntt512::{
    IfmaNttPlan512, ifma512_from_small_i64, ifma512_to_centered_i64,
};
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::fndsa::{
    FNDSA_UNARY_BUDGET, FndsaPublicKeyBytes, FndsaSaltFrame, FndsaSaltMode, FndsaSignatureBytes,
    absorb_fndsa_statement, decompose_s2_fndsa_digits, hash_to_point_fndsa_batch,
    hash_verifying_keys_batch, recover_s1_and_quotient_i16_ifma,
    stream_fndsa_verifier_h2p_and_pk_dot,
};
use crate::fndsa_alg::{FndsaProveProfile, FndsaVerifyProfile, extract_salt_frame};
use crate::ntt_ring::{
    EqKernelIfma512, compute_u_ring_q64, compute_w_ring_pair_ifma512, compute_w_ring_quad_ifma512,
};
use crate::piop::{
    SumcheckRoundDeg3Q64, absorb_u64s, derive_deg3_challenges_q64, eval_deg3_from_0123,
    eval_deg3_rounds_claim_q64, verify_deg3_rounds_q64,
};
use crate::{
    FALCON_BETA_SQ, FALCON_N, FALCON_Q, PrehashMode, check_bin1_2l_norm, is_canon_q64_ext,
    lagrange_four_squares,
};

const MAGIC_FNDSA_FULL: [u8; 4] = *b"PGFF";
const WIRE_VERSION_FNDSA_FULL: u8 = 2;
const NUM_WIT_BLOCKS: usize = 7;
/// Constant shift in `M = a0 + 8*a1 + 128*a2 + 1092`.
const M_CONST_SHIFT: u64 = 1_092;
/// `392 - 512 * 8 = -3704` (budget RHS after moving `+8` per coefficient out of `a2 + 8`).
const BUDGET_SHIFTED_RHS: i64 = (FNDSA_UNARY_BUDGET as i64) - (FALCON_N as i64) * 8;

/// The 8 distinct values of `P(a) = a*(a+1)` for `a in [-8, 7]`.
const P_VALS: [i64; 8] = [0, 2, 6, 12, 20, 30, 42, 56];

/// Map `(a + 8) as usize` (for `a in [-8, 7]`) to `p_idx in 0..8` so `P_VALS[p_idx] == a*(a+1)`.
/// Note: for `a0 in [-4, 3]`, `(a0 + 8) in 4..=11` always maps into `0..4`.
const P_IDX_LUT: [usize; 16] = [7, 6, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4, 5, 6, 7];

/// `Q16_lo(P_VALS[k]) = P*(P-2)*(P-6)*(P-12)` for `k in 0..8`.
const Q16_LO_BY_P: [i64; 8] = {
    let mut lut = [0i64; 8];
    let mut k = 0usize;
    while k < 8 {
        let p = P_VALS[k];
        lut[k] = p * (p - 2) * (p - 6) * (p - 12);
        k += 1;
    }
    lut
};

/// `Q16_hi(P_VALS[k]) = (P-20)*(P-30)*(P-42)*(P-56)` for `k in 0..8`.
const Q16_HI_BY_P: [i64; 8] = {
    let mut lut = [0i64; 8];
    let mut k = 0usize;
    while k < 8 {
        let p = P_VALS[k];
        lut[k] = (p - 20) * (p - 30) * (p - 42) * (p - 56);
        k += 1;
    }
    lut
};

#[inline(always)]
fn eval_q8_i64(p: i64) -> i64 {
    p * (p - 2) * (p - 6) * (p - 12)
}

#[inline(always)]
fn eval_q16_hi_i64(p: i64) -> i64 {
    (p - 20) * (p - 30) * (p - 42) * (p - 56)
}

#[inline(always)]
fn eval_q8_q64(p: Q64Ext) -> Q64Ext {
    let p2 = p.sub(Q64Ext::from_base(2));
    let p6 = p.sub(Q64Ext::from_base(6));
    let p12 = p.sub(Q64Ext::from_base(12));
    p.mul(p2).mul(p6.mul(p12))
}

#[inline(always)]
fn eval_q16_hi_q64(p: Q64Ext) -> Q64Ext {
    let p20 = p.sub(Q64Ext::from_base(20));
    let p30 = p.sub(Q64Ext::from_base(30));
    let p42 = p.sub(Q64Ext::from_base(42));
    let p56 = p.sub(Q64Ext::from_base(56));
    p20.mul(p30).mul(p42.mul(p56))
}

/// Pre-combined degree-4 polynomial `g_lo * Q16_lo(P) + g_hi * Q16_hi(P)` in Horner form:
/// `(((c4 * P + c3) * P + c2) * P + c1) * P + c0` (`4` `Q64Ext` muls instead of `8`!).
#[derive(Clone, Copy)]
struct CombinedDeg4Q64 {
    c0: Q64Ext,
    c1: Q64Ext,
    c2: Q64Ext,
    c3: Q64Ext,
    c4: Q64Ext,
}

impl CombinedDeg4Q64 {
    /// Exact coefficients:
    /// - `Q16_lo(P) = P^4 - 20 P^3 + 108 P^2 - 144 P`
    /// - `Q16_hi(P) = P^4 - 148 P^3 + 7852 P^2 - 176400 P + 1411200`
    #[inline]
    fn new(g_lo: Q64Ext, g_hi: Q64Ext) -> Self {
        Self {
            c4: g_lo.add(g_hi),
            c3: g_lo.scale_base(20).add(g_hi.scale_base(148)).neg(),
            c2: g_lo.scale_base(108).add(g_hi.scale_base(7_852)),
            c1: g_lo.scale_base(144).add(g_hi.scale_base(176_400)).neg(),
            c0: g_hi.scale_base(1_411_200),
        }
    }

    #[inline(always)]
    fn eval(&self, p: Q64Ext) -> Q64Ext {
        self.c4
            .mul(p)
            .add(self.c3)
            .mul(p)
            .add(self.c2)
            .mul(p)
            .add(self.c1)
            .mul(p)
            .add(self.c0)
    }

    /// Factor out `c4 != 0` into a monic quartic (`3` `Q64Ext` muls per eval instead of `4`!).
    #[inline]
    fn try_monic(&self) -> Option<(Q64Ext, MonicDeg4Q64)> {
        if self.c4 == Q64Ext::ZERO {
            return None;
        }
        let inv = self.c4.inv();
        Some((
            self.c4,
            MonicDeg4Q64 {
                a3: self.c3.mul(inv),
                a2: self.c2.mul(inv),
                a1: self.c1.mul(inv),
                a0: self.c0.mul(inv),
            },
        ))
    }
}

/// Depressed monic degree-4 polynomial `y^4 + b2*y^2 + b1*y + b0` (where `y = u + shift`),
/// enabling `(A0, A2, A3, A4)` Taylor evaluation of `f(y0 + t*d)` in only `8` `Q64Ext` muls
/// (`7` for `Q8` whose `b1 = -64` is a small integer!), saving 30–50% of Stage-2 multiplies!
#[derive(Clone, Copy)]
struct DepressedDeg4Q64 {
    shift: Q64Ext,
    b0: Q64Ext,
    b1: Q64Ext,
    b2: Q64Ext,
}

impl DepressedDeg4Q64 {
    #[inline]
    fn from_monic(m: MonicDeg4Q64) -> Self {
        let inv4 = q_inv(4);
        let s = m.a3.scale_base(inv4);
        let s2 = s.mul(s);
        let s3 = s2.mul(s);
        let s4 = s2.mul(s2);
        let b2 = m.a2.sub(s2.scale_base(6));
        let b1 = s3.scale_base(8).sub(m.a2.mul(s).scale_base(2)).add(m.a1);
        let b0 =
            m.a2.mul(s2)
                .sub(s4.scale_base(3))
                .sub(m.a1.mul(s))
                .add(m.a0);
        Self {
            shift: s,
            b0,
            b1,
            b2,
        }
    }

    /// Evaluate `(A0, A2, A3, A4)` of `f(y0 + t*d)` using 2-mul `Q64Ext::square()`.
    #[inline(always)]
    fn taylor_0234(&self, y0: Q64Ext, d: Q64Ext) -> [Q64Ext; 4] {
        let y2 = y0.square();
        let d2 = d.square();
        let a0 = y2.mul(y2.add(self.b2)).add(self.b1.mul(y0)).add(self.b0);
        let a2 = y2.scale_base(6).add(self.b2).mul(d2);
        let a3 = y0.scale_base(4).mul(d).mul(d2);
        let a4 = d2.square();
        [a0, a2, a3, a4]
    }

    /// Evaluate `(A2, A3, A4)` of `f(y0 + t*d)` given precomputed `c2 = 6*y0^2 + b2`.
    #[inline(always)]
    fn taylor_234_from_c2(y0: Q64Ext, c2: Q64Ext, d: Q64Ext) -> [Q64Ext; 3] {
        let d2 = d.square();
        let a2 = c2.mul(d2);
        let a3 = y0.scale_base(4).mul(d).mul(d2);
        let a4 = d2.square();
        [a2, a3, a4]
    }
}

/// Exact depressed `Q8(y + 5) = y^4 - 42*y^2 - 64*y + 105` using 2-mul `Q64Ext::square()`.
#[inline(always)]
fn taylor_q8_depressed_0234(y0: Q64Ext, d: Q64Ext) -> [Q64Ext; 4] {
    let y2 = y0.square();
    let d2 = d.square();
    let a0 = y2
        .mul(y2.sub(Q64Ext::from_base(42)))
        .sub(y0.scale_base(64))
        .add(Q64Ext::from_base(105));
    let a2 = y2.scale_base(6).sub(Q64Ext::from_base(42)).mul(d2);
    let a3 = y0.scale_base(4).mul(d).mul(d2);
    let a4 = d2.square();
    [a0, a2, a3, a4]
}

/// Evaluate `(A2, A3, A4)` of depressed `Q8(y0 + t*d)` given precomputed `c2 = 6*y0^2 - 42`.
#[inline(always)]
fn taylor_q8_depressed_234(y0: Q64Ext, c2: Q64Ext, d: Q64Ext) -> [Q64Ext; 3] {
    let d2 = d.square();
    let a2 = c2.mul(d2);
    let a3 = y0.scale_base(4).mul(d).mul(d2);
    let a4 = d2.square();
    [a2, a3, a4]
}

/// Monic degree-4 polynomial `p^4 + a3*p^3 + a2*p^2 + a1*p + a0`.
#[derive(Clone, Copy)]
struct MonicDeg4Q64 {
    a0: Q64Ext,
    a1: Q64Ext,
    a2: Q64Ext,
    a3: Q64Ext,
}

#[inline(always)]
fn eq_bit_at(z: Q64Ext, t: u64) -> Q64Ext {
    let one_m_z = Q64Ext::ONE.sub(z);
    let slope = z.add(z).sub(Q64Ext::ONE);
    one_m_z.add(slope.scale_base(t))
}

#[inline(always)]
fn eq_bit_at_ext(z: Q64Ext, r: Q64Ext) -> Q64Ext {
    let one_m_z = Q64Ext::ONE.sub(z);
    let slope = z.add(z).sub(Q64Ext::ONE);
    one_m_z.add(slope.mul(r))
}

#[inline(always)]
fn scale_q64_i64(x: Q64Ext, v: i64) -> Q64Ext {
    if v >= 0 {
        x.scale_base(v as u64)
    } else {
        x.scale_base((-v) as u64).neg()
    }
}

/// One round of a degree-5 sumcheck over `Q64Ext`: sends `(g(0), g(2), g(3), g(4), g(5))` (`80 B`).
#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg5Q64 {
    pub g0: Q64Ext,
    pub g2: Q64Ext,
    pub g3: Q64Ext,
    pub g4: Q64Ext,
    pub g5: Q64Ext,
}

/// Evaluate a degree-5 univariate polynomial at `r` from `(g(0), g(1), g(2), g(3), g(4), g(5))`.
#[inline]
pub fn eval_deg5_from_012345(
    g0: Q64Ext,
    g1: Q64Ext,
    g2: Q64Ext,
    g3: Q64Ext,
    g4: Q64Ext,
    g5: Q64Ext,
    r: Q64Ext,
) -> Q64Ext {
    let inv120 = q_inv(120);
    let inv24 = q_inv(24);
    let inv12 = q_inv(12);

    let r0 = r;
    let r1 = r.sub(Q64Ext::ONE);
    let r2 = r.sub(Q64Ext::from_base(2));
    let r3 = r.sub(Q64Ext::from_base(3));
    let r4 = r.sub(Q64Ext::from_base(4));
    let r5 = r.sub(Q64Ext::from_base(5));

    let l0 = r1.mul(r2).mul(r3).mul(r4).mul(r5).scale_base(inv120).neg();
    let l1 = r0.mul(r2).mul(r3).mul(r4).mul(r5).scale_base(inv24);
    let l2 = r0.mul(r1).mul(r3).mul(r4).mul(r5).scale_base(inv12).neg();
    let l3 = r0.mul(r1).mul(r2).mul(r4).mul(r5).scale_base(inv12);
    let l4 = r0.mul(r1).mul(r2).mul(r3).mul(r5).scale_base(inv24).neg();
    let l5 = r0.mul(r1).mul(r2).mul(r3).mul(r4).scale_base(inv120);

    g0.mul(l0)
        .add(g1.mul(l1))
        .add(g2.mul(l2))
        .add(g3.mul(l3))
        .add(g4.mul(l4))
        .add(g5.mul(l5))
}

fn verify_deg5_rounds_q64(
    rounds: &[SumcheckRoundDeg5Q64],
    initial_claim: Q64Ext,
    tr: &mut Transcript,
    label: &[u8],
) -> (Vec<Q64Ext>, Q64Ext) {
    let mut claim = initial_claim;
    let mut ch = Vec::with_capacity(rounds.len());
    for rd in rounds {
        let g1 = claim.sub(rd.g0);
        absorb_u64s(
            tr,
            label,
            &[
                rd.g0.c0, rd.g0.c1, rd.g2.c0, rd.g2.c1, rd.g3.c0, rd.g3.c1, rd.g4.c0, rd.g4.c1,
                rd.g5.c0, rd.g5.c1,
            ],
        );
        let r = challenge_q64_ext(tr, label);
        claim = eval_deg5_from_012345(rd.g0, g1, rd.g2, rd.g3, rd.g4, rd.g5, r);
        ch.push(r);
    }
    (ch, claim)
}

#[inline]
fn fold_q64_in_place(v: &mut Vec<Q64Ext>, r: Q64Ext) {
    let half = v.len() / 2;
    let (lo, hi) = v.split_at_mut(half);
    let avx = talon_math::arch::avx512::Avx512Q64Token::try_new();
    if half >= 8_192 {
        let nt = num_threads().min(half / 4_096).max(1);
        let ch = half.div_ceil(nt);
        par_scope(|scope| {
            for (l_ch, h_ch) in lo.chunks_mut(ch).zip(hi.chunks(ch)) {
                scope.spawn(move || {
                    if let Some(avx_tok) = avx {
                        avx_tok.q64ext_msb_fold_in_place(l_ch, h_ch, r);
                    } else {
                        for (a, &b) in l_ch.iter_mut().zip(h_ch.iter()) {
                            *a = a.add(r.mul(b.sub(*a)));
                        }
                    }
                });
            }
        });
    } else if let Some(avx_tok) = avx {
        avx_tok.q64ext_msb_fold_in_place(lo, hi, r);
    } else {
        for (a, &b) in lo.iter_mut().zip(hi.iter()) {
            *a = a.add(r.mul(b.sub(*a)));
        }
    }
    v.truncate(half);
}

/// Fold `N` equal-length `Vec<Q64Ext>` arrays in-place inside ONE parallel thread-pool barrier,
/// using AVX-512 `q64ext_msb_fold_in_place` when available.
fn fold_multi_q64_in_place<const K: usize>(vecs: &mut [&mut Vec<Q64Ext>; K], r: Q64Ext) {
    let half = vecs[0].len() / 2;
    let avx = talon_math::arch::avx512::Avx512Q64Token::try_new();
    if half < 8_192 {
        for v in vecs.iter_mut() {
            let (lo, hi) = v.split_at_mut(half);
            if let Some(avx_tok) = avx {
                avx_tok.q64ext_msb_fold_in_place(lo, hi, r);
            } else {
                for (a, &b) in lo.iter_mut().zip(hi.iter()) {
                    *a = a.add(r.mul(b.sub(*a)));
                }
            }
            v.truncate(half);
        }
        return;
    }
    let nt = num_threads().min(half / 4_096).max(1);
    let ch = half.div_ceil(nt);
    let n_chunks = half.div_ceil(ch);
    let mut tasks: Vec<Vec<(&mut [Q64Ext], &[Q64Ext])>> =
        (0..n_chunks).map(|_| Vec::with_capacity(K)).collect();
    for v in vecs.iter_mut() {
        let (lo, hi) = v.split_at_mut(half);
        for (tid, (l_sl, h_sl)) in lo.chunks_mut(ch).zip(hi.chunks(ch)).enumerate() {
            tasks[tid].push((l_sl, h_sl));
        }
    }
    par_scope(|scope| {
        for mut task in tasks {
            scope.spawn(move || {
                for (l_ch, h_ch) in &mut task {
                    if let Some(avx_tok) = avx {
                        avx_tok.q64ext_msb_fold_in_place(l_ch, h_ch, r);
                    } else {
                        for (a, &b) in l_ch.iter_mut().zip(h_ch.iter()) {
                            *a = a.add(r.mul(b.sub(*a)));
                        }
                    }
                }
            });
        }
    });
    for v in vecs.iter_mut() {
        v.truncate(half);
    }
}

#[inline]
fn eval_mu_e_at_r_coef(r_coef: &[Q64Ext], gamma_bud: Q64Ext) -> Q64Ext {
    debug_assert_eq!(r_coef.len(), 9);
    let one = Q64Ext::ONE;
    let mut acc = one.sub(r_coef[2]).add(gamma_bud.mul(r_coef[2]));
    for t in 3..9 {
        acc = acc.mul(one.sub(r_coef[t]));
    }
    acc
}

/// Complete Stage-1 (`basis16_product`) proof.
#[derive(Clone, Debug)]
pub struct FndsaStage1Proof {
    pub rounds: Vec<SumcheckRoundDeg3Q64>,
    pub v_a1_lo: Q64Ext,
    pub v_a1_hi: Q64Ext,
    pub v_a2_lo: Q64Ext,
    pub v_a2_hi: Q64Ext,
}

/// Complete Stage-2 (`range_leaf`) proof.
#[derive(Clone, Debug)]
pub struct FndsaStage2Proof {
    pub rounds: Vec<SumcheckRoundDeg5Q64>,
    pub v_p0: Q64Ext,
    pub v_p1: Q64Ext,
    pub v_p2: Q64Ext,
}

/// Complete Stage-3 (unified 7-block relation + `Bin1^(2)`) proof.
#[derive(Clone, Debug)]
pub struct FndsaStage3Proof {
    pub rounds: Vec<SumcheckRoundDeg3Q64>,
    pub finals: [Q64Ext; NUM_WIT_BLOCKS],
}

/// Complete canonical wire proof for full `Peregrine-FNDSA` (exact Aerie statement).
#[derive(Clone, Debug)]
pub struct FndsaFullProof {
    pub salts: FndsaSaltFrame,
    pub comm_w: KestrelCommitment,
    pub bin1_nonce: u16,
    pub y0: Vec<i64>,
    pub stage1: FndsaStage1Proof,
    pub stage2: FndsaStage2Proof,
    pub stage3: FndsaStage3Proof,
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

        w.write_u8(self.stage1.rounds.len() as u8);
        for rd in &self.stage1.rounds {
            rd.g0.write_to(&mut w);
            rd.g2.write_to(&mut w);
            rd.g3.write_to(&mut w);
        }
        self.stage1.v_a1_lo.write_to(&mut w);
        self.stage1.v_a1_hi.write_to(&mut w);
        self.stage1.v_a2_lo.write_to(&mut w);
        self.stage1.v_a2_hi.write_to(&mut w);

        w.write_u8(self.stage2.rounds.len() as u8);
        for rd in &self.stage2.rounds {
            rd.g0.write_to(&mut w);
            rd.g2.write_to(&mut w);
            rd.g3.write_to(&mut w);
            rd.g4.write_to(&mut w);
            rd.g5.write_to(&mut w);
        }
        self.stage2.v_p0.write_to(&mut w);
        self.stage2.v_p1.write_to(&mut w);
        self.stage2.v_p2.write_to(&mut w);

        w.write_u8(self.stage3.rounds.len() as u8);
        for rd in &self.stage3.rounds {
            rd.g0.write_to(&mut w);
            rd.g2.write_to(&mut w);
            rd.g3.write_to(&mut w);
        }
        for f in &self.stage3.finals {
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

        let n1 = r.read_u8()? as usize;
        if n1 != expected_rounds {
            return Err(WireError::LengthMismatch {
                expected: expected_rounds,
                got: n1,
            });
        }
        let mut s1_rounds = Vec::with_capacity(n1);
        for _ in 0..n1 {
            s1_rounds.push(SumcheckRoundDeg3Q64 {
                g0: Q64Ext::read_from(&mut r)?,
                g2: Q64Ext::read_from(&mut r)?,
                g3: Q64Ext::read_from(&mut r)?,
            });
        }
        let stage1 = FndsaStage1Proof {
            rounds: s1_rounds,
            v_a1_lo: Q64Ext::read_from(&mut r)?,
            v_a1_hi: Q64Ext::read_from(&mut r)?,
            v_a2_lo: Q64Ext::read_from(&mut r)?,
            v_a2_hi: Q64Ext::read_from(&mut r)?,
        };

        let n2 = r.read_u8()? as usize;
        if n2 != expected_rounds {
            return Err(WireError::LengthMismatch {
                expected: expected_rounds,
                got: n2,
            });
        }
        let mut s2_rounds = Vec::with_capacity(n2);
        for _ in 0..n2 {
            s2_rounds.push(SumcheckRoundDeg5Q64 {
                g0: Q64Ext::read_from(&mut r)?,
                g2: Q64Ext::read_from(&mut r)?,
                g3: Q64Ext::read_from(&mut r)?,
                g4: Q64Ext::read_from(&mut r)?,
                g5: Q64Ext::read_from(&mut r)?,
            });
        }
        let stage2 = FndsaStage2Proof {
            rounds: s2_rounds,
            v_p0: Q64Ext::read_from(&mut r)?,
            v_p1: Q64Ext::read_from(&mut r)?,
            v_p2: Q64Ext::read_from(&mut r)?,
        };

        let n3 = r.read_u8()? as usize;
        if n3 != expected_rounds {
            return Err(WireError::LengthMismatch {
                expected: expected_rounds,
                got: n3,
            });
        }
        let mut s3_rounds = Vec::with_capacity(n3);
        for _ in 0..n3 {
            s3_rounds.push(SumcheckRoundDeg3Q64 {
                g0: Q64Ext::read_from(&mut r)?,
                g2: Q64Ext::read_from(&mut r)?,
                g3: Q64Ext::read_from(&mut r)?,
            });
        }
        let mut finals = [Q64Ext::ZERO; NUM_WIT_BLOCKS];
        for f in &mut finals {
            *f = Q64Ext::read_from(&mut r)?;
        }
        let stage3 = FndsaStage3Proof {
            rounds: s3_rounds,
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
            stage1,
            stage2,
            stage3,
            pcs_proof,
        })
    }
}

fn check_stage1_canon(s: &FndsaStage1Proof) -> bool {
    s.rounds
        .iter()
        .all(|r| is_canon_q64_ext(r.g0) && is_canon_q64_ext(r.g2) && is_canon_q64_ext(r.g3))
        && is_canon_q64_ext(s.v_a1_lo)
        && is_canon_q64_ext(s.v_a1_hi)
        && is_canon_q64_ext(s.v_a2_lo)
        && is_canon_q64_ext(s.v_a2_hi)
}

fn check_stage2_canon(s: &FndsaStage2Proof) -> bool {
    s.rounds.iter().all(|r| {
        is_canon_q64_ext(r.g0)
            && is_canon_q64_ext(r.g2)
            && is_canon_q64_ext(r.g3)
            && is_canon_q64_ext(r.g4)
            && is_canon_q64_ext(r.g5)
    }) && is_canon_q64_ext(s.v_p0)
        && is_canon_q64_ext(s.v_p1)
        && is_canon_q64_ext(s.v_p2)
}

fn check_stage3_canon(s: &FndsaStage3Proof) -> bool {
    s.rounds
        .iter()
        .all(|r| is_canon_q64_ext(r.g0) && is_canon_q64_ext(r.g2) && is_canon_q64_ext(r.g3))
        && s.finals.iter().all(|&f| is_canon_q64_ext(f))
}

/// Deferred 2-level `Bin1^(2)` state across `7` active witness blocks `[S1, K, E, sigma, a0, a1, a2]`.
struct DeferredBin1K7 {
    n_in: usize,
    blks_per_quad: usize,
    alpha: [Vec<Q64Ext>; NUM_WIT_BLOCKS],
    z: [Vec<Q64Ext>; NUM_WIT_BLOCKS],
    dense: Option<[Vec<Q64Ext>; NUM_WIT_BLOCKS]>,
}

impl DeferredBin1K7 {
    fn new(
        proj: &Bin1Proj2Level,
        m_sig: usize,
        z_blocks: &[[i64; BIN1_OUT]],
        eta: &[Q64Ext; BIN1_OUT],
        gamma_bin1: Q64Ext,
    ) -> Self {
        let n_in = proj.n_in;
        let mut alpha_all = vec![Q64Ext::ZERO; proj.m_blks * BIN1_OUT];
        proj.p2
            .add_scaled_transpose_into_q64(&mut alpha_all, eta, gamma_bin1);

        if m_sig <= n_in {
            let mut full_pt = vec![Q64Ext::ZERO; (proj.m_blks * n_in).max(NUM_WIT_BLOCKS * m_sig)];
            proj.add_scaled_transpose_into_q64(&mut full_pt, eta, gamma_bin1);
            let dense: [Vec<Q64Ext>; NUM_WIT_BLOCKS] =
                std::array::from_fn(|q| full_pt[q * m_sig..(q + 1) * m_sig].to_vec());
            return Self {
                n_in,
                blks_per_quad: 1,
                alpha: std::array::from_fn(|_| Vec::new()),
                z: std::array::from_fn(|_| Vec::new()),
                dense: Some(dense),
            };
        }

        let blks_per_quad = m_sig / n_in;
        debug_assert_eq!(proj.m_blks, NUM_WIT_BLOCKS * blks_per_quad);
        debug_assert_eq!(z_blocks.len(), NUM_WIT_BLOCKS * blks_per_quad);

        let alpha: [Vec<Q64Ext>; NUM_WIT_BLOCKS] = std::array::from_fn(|q| {
            let lo = q * blks_per_quad * BIN1_OUT;
            let hi = (q + 1) * blks_per_quad * BIN1_OUT;
            alpha_all[lo..hi].to_vec()
        });
        let z: [Vec<Q64Ext>; NUM_WIT_BLOCKS] = std::array::from_fn(|q| {
            let mut v = Vec::with_capacity(blks_per_quad * BIN1_OUT);
            for b in 0..blks_per_quad {
                let zb = &z_blocks[q * blks_per_quad + b];
                for &val in zb {
                    v.push(Q64Ext::from_base(q_from_i64(val)));
                }
            }
            v
        });
        Self {
            n_in,
            blks_per_quad,
            alpha,
            z,
            dense: None,
        }
    }

    fn deferred_round_evals(&self) -> (Q64Ext, Q64Ext, Q64Ext) {
        let half_b = self.blks_per_quad / 2;
        let stride = half_b * BIN1_OUT;
        let mut a0 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        let mut a3 = Q64ExtAcc::ZERO;
        for q in 0..NUM_WIT_BLOCKS {
            let al = &self.alpha[q];
            let zv = &self.z[q];
            for idx in 0..stride {
                let al0 = al[idx];
                let al1 = al[idx + stride];
                let z0 = zv[idx];
                let z1 = zv[idx + stride];
                let dal = al1.sub(al0);
                let dz = z1.sub(z0);
                let al2 = al1.add(dal);
                let z2 = z1.add(dz);
                let al3 = al2.add(dal);
                let z3 = z2.add(dz);
                a0.add_mul(al0, z0);
                a2.add_mul(al2, z2);
                a3.add_mul(al3, z3);
            }
        }
        (a0.finalize(), a2.finalize(), a3.finalize())
    }

    fn fold_deferred(&mut self, r: Q64Ext, proj: &Bin1Proj2Level) {
        let half_b = self.blks_per_quad / 2;
        let stride = half_b * BIN1_OUT;
        for q in 0..NUM_WIT_BLOCKS {
            let mut new_a = vec![Q64Ext::ZERO; stride];
            let mut new_z = vec![Q64Ext::ZERO; stride];
            let old_a = &self.alpha[q];
            let old_z = &self.z[q];
            for idx in 0..stride {
                new_a[idx] = old_a[idx].add(r.mul(old_a[idx + stride].sub(old_a[idx])));
                new_z[idx] = old_z[idx].add(r.mul(old_z[idx + stride].sub(old_z[idx])));
            }
            self.alpha[q] = new_a;
            self.z[q] = new_z;
        }
        self.blks_per_quad = half_b;

        if self.blks_per_quad == 1 {
            let n_in = self.n_in;
            let dense_vecs: Vec<Vec<Q64Ext>> = par_map_range(NUM_WIT_BLOCKS, |q| {
                let mut dst = vec![Q64Ext::ZERO; n_in];
                proj.p1
                    .add_scaled_transpose_into_q64_serial(&mut dst, &self.alpha[q], Q64Ext::ONE);
                dst
            });
            let arr: [Vec<Q64Ext>; NUM_WIT_BLOCKS] = dense_vecs.try_into().unwrap();
            self.dense = Some(arr);
            self.alpha = std::array::from_fn(|_| Vec::new());
            self.z = std::array::from_fn(|_| Vec::new());
        }
    }
}

/// Prove Stage 1 (`basis16_product` on `a1, a2`) over `log_n + 9` MSB-first rounds with:
/// - **Round 0:** bitmask-accelerated 64-pair L1 histogram bucketing (evaluates `Q16` 64 times total!).
/// - **Round 1:** direct-from-`i16` 64-entry LUT evaluation (ZERO `512 MiB` Round-0 allocation!),
///   skipping `t = 0` and identical-pair `t = 2` multiplies, then materializing quarter-size tables.
/// - **All signature rounds:** Gruen `eq`-factoring (`t = 0, 2` only!) + fused multi-array folding.
fn prove_stage1_basis16(
    n_sigs: usize,
    a1_i16: &[i16],
    a2_i16: &[i16],
    tau_lsb: &[Q64Ext],
    gamma_s1: Q64Ext,
    tr: &mut Transcript,
) -> (FndsaStage1Proof, Vec<Q64Ext>) {
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 3);
    let n_vars = log_n + 9;
    let eq_tau_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(&tau_lsb[..9]).try_into().unwrap();
    let tau_sig = &tau_lsb[9..];

    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);
    let mut claim_cur = Q64Ext::ZERO;
    let mut eq_prefix = Q64Ext::ONE;

    let finish_deg3_gruen = |s0_raw: Q64Ext,
                             s2_raw: Q64Ext,
                             zk: Q64Ext,
                             eq_pref: Q64Ext,
                             claim: Q64Ext|
     -> (Q64Ext, Q64Ext, Q64Ext, Q64Ext) {
        let eq0 = Q64Ext::ONE.sub(zk);
        let eq2 = eq_bit_at(zk, 2);
        let eq3 = eq_bit_at(zk, 3);
        let s0 = eq_pref.mul(s0_raw);
        let s2 = eq_pref.mul(s2_raw);
        let g0 = eq0.mul(s0);
        let g1 = claim.sub(g0);
        let s1 = g1.mul(zk.inv());
        let s3 = s2.scale_base(3).sub(s1.scale_base(3)).add(s0);
        (g0, g1, eq2.mul(s2), eq3.mul(s3))
    };

    // =========================================================================
    // ROUNDS 0 & 1 (Fused Split-Eq Bivariate Quartet Histogram: 0 muls in BOTH!)
    // =========================================================================
    let q_sigs = n_sigs / 4;
    let log_q = log_n - 2;
    let lo_bits = (log_q / 2).min(5);
    let lo_sigs = 1usize << lo_bits;
    let hi_sigs = q_sigs >> lo_bits;
    let tau_rem1 = &tau_sig[..log_q];
    let eq_lo = build_eq_table_q64_lsb(&tau_rem1[..lo_bits]);
    let eq_hi = build_eq_table_q64_lsb(&tau_rem1[lo_bits..]);
    let mut w_lo = vec![Q64Ext::ZERO; lo_sigs * FALCON_N];
    for lo in 0..lo_sigs {
        let el = eq_lo[lo];
        let base = lo * FALCON_N;
        for j in 0..FALCON_N {
            w_lo[base + j] = el.mul(eq_tau_coef[j]);
        }
    }

    let nt01 = num_threads().min(hi_sigs).max(1);
    let ch01 = hi_sigs.div_ceil(nt01);
    let mut thread_qhists: Vec<(Vec<Q64ExtAcc>, Vec<Q64ExtAcc>)> = (0..nt01)
        .map(|_| (vec![Q64ExtAcc::ZERO; 4096], vec![Q64ExtAcc::ZERO; 4096]))
        .collect();

    par_scope(|scope| {
        let eq_hi_s = eq_hi.as_slice();
        let w_lo_s = w_lo.as_slice();
        for (tid, slot) in thread_qhists.iter_mut().enumerate() {
            let h_start = tid * ch01;
            let h_end = (h_start + ch01).min(hi_sigs);
            if h_start >= h_end {
                continue;
            }
            scope.spawn(move || {
                let (h1, h2) = slot;
                // `16 B` `Q64Ext` scratch halves L2 cache footprint (`64 KiB` vs `128 KiB` each!)
                let mut r1 = vec![Q64Ext::ZERO; 4096];
                let mut r2 = vec![Q64Ext::ZERO; 4096];
                let mut m1 = [0u64; 64];
                let mut m2 = [0u64; 64];
                for hi in h_start..h_end {
                    let eh = eq_hi_s[hi];
                    let i_base = hi << lo_bits;
                    for lo in 0..lo_sigs {
                        let i = i_base | lo;
                        let b00 = i * FALCON_N;
                        let b01 = (i + q_sigs) * FALCON_N;
                        let b10 = (i + 2 * q_sigs) * FALCON_N;
                        let b11 = (i + 3 * q_sigs) * FALCON_N;
                        let w_off = lo * FALCON_N;
                        for j in 0..FALCON_N {
                            let w = w_lo_s[w_off + j];
                            let q1 = (P_IDX_LUT[(a1_i16[b00 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b01 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b10 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b11 + j] + 8) as usize];
                            r1[q1] = r1[q1].add(w);
                            m1[q1 >> 6] |= 1u64 << (q1 & 63);

                            let q2 = (P_IDX_LUT[(a2_i16[b00 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b01 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b10 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b11 + j] + 8) as usize];
                            r2[q2] = r2[q2].add(w);
                            m2[q2 >> 6] |= 1u64 << (q2 & 63);
                        }
                    }
                    for word in 0..64 {
                        let mut bits = m1[word];
                        if bits != 0 {
                            m1[word] = 0;
                            let base = word << 6;
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let q = base | bit;
                                h1[q].add_mul(eh, r1[q]);
                                r1[q] = Q64Ext::ZERO;
                            }
                        }
                        let mut bits2 = m2[word];
                        if bits2 != 0 {
                            m2[word] = 0;
                            let base = word << 6;
                            while bits2 != 0 {
                                let bit = bits2.trailing_zeros() as usize;
                                bits2 &= bits2 - 1;
                                let q = base | bit;
                                h2[q].add_mul(eh, r2[q]);
                                r2[q] = Q64Ext::ZERO;
                            }
                        }
                    }
                }
            });
        }
    });

    // Reduce 4,096-entry quartet masses across threads (`~0.03 ms`)
    let mut q_mass = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let mut a1 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        for (h1, h2) in &thread_qhists {
            a1.add_assign(h1[q].finalize());
            a2.add_assign(h2[q].finalize());
        }
        q_mass[q] = a1.finalize().add(gamma_s1.mul(a2.finalize()));
    }
    drop(thread_qhists);

    // Finish Round 0 in `4,096` ops (`~0.02 ms`!) by marginalizing `b1` with `z1`.
    let z0 = tau_sig[log_n - 1];
    let z1 = tau_sig[log_n - 2];
    let one_m_z1 = Q64Ext::ONE.sub(z1);
    let mut pair_mass = [Q64ExtAcc::ZERO; 64];
    for q in 0..4096 {
        let m = q_mass[q];
        if m == Q64Ext::ZERO {
            continue;
        }
        let p00 = (q >> 9) & 7;
        let p01 = (q >> 6) & 7;
        let p10 = (q >> 3) & 7;
        let p11 = q & 7;
        pair_mass[(p00 << 3) | p10].add_mul(one_m_z1, m);
        pair_mass[(p01 << 3) | p11].add_mul(z1, m);
    }
    let mut s0_t = Q64ExtAcc::ZERO;
    let mut s2_t = Q64ExtAcc::ZERO;
    for p0 in 0..8 {
        let lo0 = Q16_LO_BY_P[p0];
        let hi0 = Q16_HI_BY_P[p0];
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let lo2 = 2 * Q16_LO_BY_P[p1] - lo0;
            let hi2 = 2 * Q16_HI_BY_P[p1] - hi0;
            let prod0 = lo0 * hi0;
            let prod2 = lo2 * hi2;
            if prod0 == 0 && prod2 == 0 {
                continue;
            }
            let wk = pair_mass[k].finalize();
            if prod0 != 0 {
                s0_t.add_scaled_i64(wk, prod0);
            }
            if prod2 != 0 {
                s2_t.add_scaled_i64(wk, prod2);
            }
        }
    }
    let (g0, g1, g2, g3) =
        finish_deg3_gruen(s0_t.finalize(), s2_t.finalize(), z0, eq_prefix, claim_cur);
    absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r0 = challenge_q64_ext(tr, b"pf_s1");
    claim_cur = eval_deg3_from_0123(g0, g1, g2, g3, r0);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z0, r0));
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r0);

    // Finish Round 1 in `4,096` ops (`~0.03 ms`!) directly from `q_mass` — ZERO second pass!
    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let mut lo_lut = [Q64Ext::ZERO; 64];
    let mut hi_lut = [Q64Ext::ZERO; 64];
    let mut prod0_lut = [Q64Ext::ZERO; 64];
    for p0 in 0..8 {
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let lo = one_m_r0
                .scale_base(Q16_LO_BY_P[p0] as u64)
                .add(r0.scale_base(Q16_LO_BY_P[p1] as u64));
            let hi = one_m_r0
                .scale_base(Q16_HI_BY_P[p0] as u64)
                .add(r0.scale_base(Q16_HI_BY_P[p1] as u64));
            lo_lut[k] = lo;
            hi_lut[k] = hi;
            prod0_lut[k] = lo.mul(hi);
        }
    }
    let mut s0_r1 = Q64ExtAcc::ZERO;
    let mut s2_r1 = Q64ExtAcc::ZERO;
    for q in 0..4096 {
        let m = q_mass[q];
        if m == Q64Ext::ZERO {
            continue;
        }
        let p00 = (q >> 9) & 7;
        let p01 = (q >> 6) & 7;
        let p10 = (q >> 3) & 7;
        let p11 = q & 7;
        let k0 = (p00 << 3) | p10;
        let k1 = (p01 << 3) | p11;
        s0_r1.add_mul(m, prod0_lut[k0]);
        let l2 = lo_lut[k1].add(lo_lut[k1].sub(lo_lut[k0]));
        let h2 = hi_lut[k1].add(hi_lut[k1].sub(hi_lut[k0]));
        s2_r1.add_mul(m, l2.mul(h2));
    }
    let (g0, g1, g2, g3) =
        finish_deg3_gruen(s0_r1.finalize(), s2_r1.finalize(), z1, eq_prefix, claim_cur);
    absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r1 = challenge_q64_ext(tr, b"pf_s1");
    claim_cur = eval_deg3_from_0123(g0, g1, g2, g3, r1);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z1, r1));
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r1);

    // =========================================================================
    // ROUND 2: Compact octet sweep via 4,096-entry LUTs (`0` muls at `t = 0`!)
    // =========================================================================
    let scale_a2 = gamma_s1 != Q64Ext::ZERO;
    let one_m_r1 = Q64Ext::ONE.sub(r1);
    let mut lo_r01 = vec![Q64Ext::ZERO; 4096];
    let mut hi_r01 = vec![Q64Ext::ZERO; 4096];
    let mut lo2_r01 = vec![Q64Ext::ZERO; 4096];
    let mut prod_r01 = vec![Q64Ext::ZERO; 4096];
    let mut prod_g_r01 = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let p00 = (q >> 9) & 7;
        let p01 = (q >> 6) & 7;
        let p10 = (q >> 3) & 7;
        let p11 = q & 7;
        let k0 = (p00 << 3) | p10;
        let k1 = (p01 << 3) | p11;
        let lo = one_m_r1.mul(lo_lut[k0]).add(r1.mul(lo_lut[k1]));
        let hi = one_m_r1.mul(hi_lut[k0]).add(r1.mul(hi_lut[k1]));
        let pr = lo.mul(hi);
        lo_r01[q] = lo;
        hi_r01[q] = hi;
        lo2_r01[q] = if scale_a2 { gamma_s1.mul(lo) } else { lo };
        prod_r01[q] = pr;
        prod_g_r01[q] = gamma_s1.mul(pr);
    }

    let o_sigs = n_sigs / 8;
    let eq_rem2 = build_eq_table_q64_lsb(&tau_sig[..log_n - 3]);
    let nt2 = num_threads().min(o_sigs).max(1);
    let ch2 = o_sigs.div_ceil(nt2);
    let mut r2_parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt2];
    par_scope(|scope| {
        let eq_s = eq_rem2.as_slice();
        let eq_c = &eq_tau_coef;
        let lo_s = lo_r01.as_slice();
        let hi_s = hi_r01.as_slice();
        let lo2_s = lo2_r01.as_slice();
        let pr_s = prod_r01.as_slice();
        let prg_s = prod_g_r01.as_slice();
        for (tid, slot) in r2_parts.iter_mut().enumerate() {
            let s_start = tid * ch2;
            let s_end = (s_start + ch2).min(o_sigs);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut s0_acc = Q64ExtAcc::ZERO;
                let mut s2_acc = Q64ExtAcc::ZERO;
                for i in s_start..s_end {
                    let es = eq_s[i];
                    let b0 = i * FALCON_N;
                    let b1 = (i + o_sigs) * FALCON_N;
                    let b2 = (i + 2 * o_sigs) * FALCON_N;
                    let b3 = (i + 3 * o_sigs) * FALCON_N;
                    let b4 = (i + 4 * o_sigs) * FALCON_N;
                    let b5 = (i + 5 * o_sigs) * FALCON_N;
                    let b6 = (i + 6 * o_sigs) * FALCON_N;
                    let b7 = (i + 7 * o_sigs) * FALCON_N;
                    let mut r0_acc = Q64ExtAcc::ZERO;
                    let mut r2_acc = Q64ExtAcc::ZERO;
                    for j in 0..FALCON_N {
                        let ec = eq_c[j];
                        let q1_lo = (P_IDX_LUT[(a1_i16[b0 + j] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[b2 + j] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[b4 + j] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[b6 + j] + 8) as usize];
                        let q1_hi = (P_IDX_LUT[(a1_i16[b1 + j] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[b3 + j] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[b5 + j] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[b7 + j] + 8) as usize];

                        let q2_lo = (P_IDX_LUT[(a2_i16[b0 + j] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[b2 + j] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[b4 + j] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[b6 + j] + 8) as usize];
                        let q2_hi = (P_IDX_LUT[(a2_i16[b1 + j] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[b3 + j] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[b5 + j] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[b7 + j] + 8) as usize];

                        r0_acc.add_mul(ec, pr_s[q1_lo].add(prg_s[q2_lo]));
                        let l2 = lo_s[q1_hi].add(lo_s[q1_hi].sub(lo_s[q1_lo]));
                        let h2 = hi_s[q1_hi].add(hi_s[q1_hi].sub(hi_s[q1_lo]));
                        let mut comb2 = l2.mul(h2);
                        if scale_a2 {
                            let m2 = lo2_s[q2_hi].add(lo2_s[q2_hi].sub(lo2_s[q2_lo]));
                            let n2 = hi_s[q2_hi].add(hi_s[q2_hi].sub(hi_s[q2_lo]));
                            comb2 = comb2.add(m2.mul(n2));
                        }
                        r2_acc.add_mul(ec, comb2);
                    }
                    s0_acc.add_mul(es, r0_acc.finalize());
                    s2_acc.add_mul(es, r2_acc.finalize());
                }
                *slot = (s0_acc, s2_acc);
            });
        }
    });
    let mut s0_r2 = Q64ExtAcc::ZERO;
    let mut s2_r2 = Q64ExtAcc::ZERO;
    for (a0, a2) in r2_parts {
        s0_r2.add_assign(a0.finalize());
        s2_r2.add_assign(a2.finalize());
    }
    let z2 = tau_sig[log_n - 3];
    let (g0, g1, g2, g3) =
        finish_deg3_gruen(s0_r2.finalize(), s2_r2.finalize(), z2, eq_prefix, claim_cur);
    absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r2 = challenge_q64_ext(tr, b"pf_s1");
    claim_cur = eval_deg3_from_0123(g0, g1, g2, g3, r2);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z2, r2));
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r2);

    // Zero-mul EIGHTH-SIZE materialization (`o_m = n_sigs/8 * 512`, half the RAM & bandwidth!)
    let one_m_r2 = Q64Ext::ONE.sub(r2);
    let lo_a: Vec<Q64Ext> = lo_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let lo_b: Vec<Q64Ext> = lo_r01.iter().map(|&v| r2.mul(v)).collect();
    let hi_a: Vec<Q64Ext> = hi_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let hi_b: Vec<Q64Ext> = hi_r01.iter().map(|&v| r2.mul(v)).collect();
    let lo2_a: Vec<Q64Ext> = lo2_r01.iter().map(|&v| one_m_r2.mul(v)).collect();
    let lo2_b: Vec<Q64Ext> = lo2_r01.iter().map(|&v| r2.mul(v)).collect();

    let o_m = o_sigs * FALCON_N;
    let mut a1_lo = vec![Q64Ext::ZERO; o_m];
    let mut a1_hi = vec![Q64Ext::ZERO; o_m];
    let mut a2_lo = vec![Q64Ext::ZERO; o_m];
    let mut a2_hi = vec![Q64Ext::ZERO; o_m];
    {
        let nt = num_threads().min(o_sigs).max(1);
        let ch = o_sigs.div_ceil(nt) * FALCON_N;
        let la = lo_a.as_slice();
        let lb = lo_b.as_slice();
        let ha = hi_a.as_slice();
        let hb = hi_b.as_slice();
        let l2a = lo2_a.as_slice();
        let l2b = lo2_b.as_slice();
        par_scope(|scope| {
            for (tid, (((d1l, d1h), d2l), d2h)) in a1_lo
                .chunks_mut(ch)
                .zip(a1_hi.chunks_mut(ch))
                .zip(a2_lo.chunks_mut(ch))
                .zip(a2_hi.chunks_mut(ch))
                .enumerate()
            {
                let off = tid * ch;
                scope.spawn(move || {
                    for loc in 0..d1l.len() {
                        let i0 = off + loc;
                        let i1 = i0 + o_m;
                        let i2 = i0 + 2 * o_m;
                        let i3 = i0 + 3 * o_m;
                        let i4 = i0 + 4 * o_m;
                        let i5 = i0 + 5 * o_m;
                        let i6 = i0 + 6 * o_m;
                        let i7 = i0 + 7 * o_m;
                        let q1_lo = (P_IDX_LUT[(a1_i16[i0] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[i2] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[i4] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[i6] + 8) as usize];
                        let q1_hi = (P_IDX_LUT[(a1_i16[i1] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[i3] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[i5] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[i7] + 8) as usize];
                        d1l[loc] = la[q1_lo].add(lb[q1_hi]);
                        d1h[loc] = ha[q1_lo].add(hb[q1_hi]);

                        let q2_lo = (P_IDX_LUT[(a2_i16[i0] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[i2] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[i4] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[i6] + 8) as usize];
                        let q2_hi = (P_IDX_LUT[(a2_i16[i1] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[i3] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[i5] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[i7] + 8) as usize];
                        d2l[loc] = l2a[q2_lo].add(l2b[q2_hi]);
                        d2h[loc] = ha[q2_lo].add(hb[q2_hi]);
                    }
                });
            }
        });
    }

    // Rounds 3 .. log_n - 1 (eighth-size and shrinking, Gruen `t = 0, 2` + AVX-512 folds!)
    let mut cur_sigs = o_sigs;
    for round in 3..log_n {
        let bit_idx = log_n - 1 - round;
        let zk = tau_sig[bit_idx];
        let hs = cur_sigs / 2;
        let eq_rem = build_eq_table_q64_lsb(&tau_sig[..bit_idx]);
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
        par_scope(|scope| {
            let eq_s = eq_rem.as_slice();
            let eq_c = &eq_tau_coef;
            let s1l = a1_lo.as_slice();
            let s1h = a1_hi.as_slice();
            let s2l = a2_lo.as_slice();
            let s2h = a2_hi.as_slice();
            for (tid, slot) in parts.iter_mut().enumerate() {
                let s_start = tid * ch;
                let s_end = (s_start + ch).min(hs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut s0_acc = Q64ExtAcc::ZERO;
                    let mut s2_acc = Q64ExtAcc::ZERO;
                    for i in s_start..s_end {
                        let es = eq_s[i];
                        let b0 = i * FALCON_N;
                        let b1 = (i + hs) * FALCON_N;
                        if scale_a2 {
                            let mut r0_acc = Q64ExtAcc::ZERO;
                            let mut r2_acc = Q64ExtAcc::ZERO;
                            for j in 0..FALCON_N {
                                let ec = eq_c[j];
                                let l0 = s1l[b0 + j];
                                let l1 = s1l[b1 + j];
                                let l2 = l1.add(l1.sub(l0));
                                let h0 = s1h[b0 + j];
                                let h1 = s1h[b1 + j];
                                let h2 = h1.add(h1.sub(h0));

                                let m0 = s2l[b0 + j];
                                let m1 = s2l[b1 + j];
                                let m2 = m1.add(m1.sub(m0));
                                let n0 = s2h[b0 + j];
                                let n1 = s2h[b1 + j];
                                let n2 = n1.add(n1.sub(n0));

                                r0_acc.add_mul(ec, l0.mul(h0).add(m0.mul(n0)));
                                r2_acc.add_mul(ec, l2.mul(h2).add(m2.mul(n2)));
                            }
                            s0_acc.add_mul(es, r0_acc.finalize());
                            s2_acc.add_mul(es, r2_acc.finalize());
                        } else {
                            let mut p1_0 = Q64ExtAcc::ZERO;
                            let mut p1_2 = Q64ExtAcc::ZERO;
                            for j in 0..FALCON_N {
                                let ec = eq_c[j];
                                let l0 = s1l[b0 + j];
                                let l1 = s1l[b1 + j];
                                let l2 = l1.add(l1.sub(l0));
                                let h0 = s1h[b0 + j];
                                let h1 = s1h[b1 + j];
                                let h2 = h1.add(h1.sub(h0));
                                p1_0.add_mul(ec, l0.mul(h0));
                                p1_2.add_mul(ec, l2.mul(h2));
                            }
                            s0_acc.add_mul(es, p1_0.finalize());
                            s2_acc.add_mul(es, p1_2.finalize());
                        }
                    }
                    *slot = (s0_acc, s2_acc);
                });
            }
        });
        let mut s0_t = Q64ExtAcc::ZERO;
        let mut s2_t = Q64ExtAcc::ZERO;
        for (a0, a2) in parts {
            s0_t.add_assign(a0.finalize());
            s2_t.add_assign(a2.finalize());
        }
        let (g0, g1, g2, g3) =
            finish_deg3_gruen(s0_t.finalize(), s2_t.finalize(), zk, eq_prefix, claim_cur);
        absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s1");
        claim_cur = eval_deg3_from_0123(g0, g1, g2, g3, r);
        eq_prefix = eq_prefix.mul(eq_bit_at_ext(zk, r));
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        fold_multi_q64_in_place(&mut [&mut a1_lo, &mut a1_hi, &mut a2_lo, &mut a2_hi], r);
        cur_sigs = hs;
    }

    // Last 9 rounds (coefficient variables: 512 -> 1)
    let es_final = eq_prefix;
    let mut ec_cur: Vec<Q64Ext> = eq_tau_coef.to_vec();
    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut p1_0 = Q64ExtAcc::ZERO;
        let mut p1_2 = Q64ExtAcc::ZERO;
        let mut p1_3 = Q64ExtAcc::ZERO;
        let mut p2_0 = Q64ExtAcc::ZERO;
        let mut p2_2 = Q64ExtAcc::ZERO;
        let mut p2_3 = Q64ExtAcc::ZERO;
        for j in 0..half {
            let j2 = j + half;
            let ec0 = ec_cur[j];
            let ec1 = ec_cur[j2];
            let dec = ec1.sub(ec0);
            let ec2 = ec1.add(dec);
            let ec3 = ec2.add(dec);

            let l0 = a1_lo[j];
            let l1 = a1_lo[j2];
            let dl = l1.sub(l0);
            let l2 = l1.add(dl);
            let l3 = l2.add(dl);
            let h0 = a1_hi[j];
            let h1 = a1_hi[j2];
            let dh = h1.sub(h0);
            let h2 = h1.add(dh);
            let h3 = h2.add(dh);
            p1_0.add_mul(ec0, l0.mul(h0));
            p1_2.add_mul(ec2, l2.mul(h2));
            p1_3.add_mul(ec3, l3.mul(h3));

            let l0 = a2_lo[j];
            let l1 = a2_lo[j2];
            let dl = l1.sub(l0);
            let l2 = l1.add(dl);
            let l3 = l2.add(dl);
            let h0 = a2_hi[j];
            let h1 = a2_hi[j2];
            let dh = h1.sub(h0);
            let h2 = h1.add(dh);
            let h3 = h2.add(dh);
            p2_0.add_mul(ec0, l0.mul(h0));
            p2_2.add_mul(ec2, l2.mul(h2));
            p2_3.add_mul(ec3, l3.mul(h3));
        }
        let g0 = if scale_a2 {
            es_final.mul(p1_0.finalize().add(p2_0.finalize()))
        } else {
            es_final.mul(p1_0.finalize())
        };
        let g2 = if scale_a2 {
            es_final.mul(p1_2.finalize().add(p2_2.finalize()))
        } else {
            es_final.mul(p1_2.finalize())
        };
        let g3 = if scale_a2 {
            es_final.mul(p1_3.finalize().add(p2_3.finalize()))
        } else {
            es_final.mul(p1_3.finalize())
        };
        absorb_u64s(tr, b"pf_s1", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s1");
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        fold_q64_in_place(&mut a1_lo, r);
        fold_q64_in_place(&mut a1_hi, r);
        fold_q64_in_place(&mut a2_lo, r);
        fold_q64_in_place(&mut a2_hi, r);
        fold_q64_in_place(&mut ec_cur, r);
        cur_len = half;
    }

    let mut r1_lsb = ch_msb;
    r1_lsb.reverse();
    let v_a2_lo = if scale_a2 {
        a2_lo[0].mul(gamma_s1.inv())
    } else {
        a2_lo[0]
    };
    let proof = FndsaStage1Proof {
        rounds,
        v_a1_lo: a1_lo[0],
        v_a1_hi: a1_hi[0],
        v_a2_lo,
        v_a2_hi: a2_hi[0],
    };
    (proof, r1_lsb)
}

/// Prove Stage 2 (`range_leaf` deg-5 on `P_{a0}, P_{a1}, P_{a2}`) over `log_n + 9` MSB-first
/// rounds with:
/// - **Round 0:** 16/64-pair bitmask L1 histograms (evaluates `Q8/Q16` 144 times total!).
/// - **Round 1:** direct-from-`i16` LUTs (ZERO `384 MiB` alloc; `0` muls for ALL of `a0`, `0` muls
///   for `t = 0` of `a1/a2`, and `0` muls for identical `a1/a2` pairs!), then quarter-size tables.
/// - **All signature rounds:** Gruen `eq`-factoring (`t = 0, 2, 3, 4` only!) + combined Horner.
#[allow(clippy::too_many_arguments)]
fn prove_stage2_range_leaf(
    n_sigs: usize,
    a0_i16: &[i16],
    a1_i16: &[i16],
    a2_i16: &[i16],
    r1_lsb: &[Q64Ext],
    g2: &[Q64Ext; 5],
    init_claim: Q64Ext,
    tr: &mut Transcript,
) -> (FndsaStage2Proof, Vec<Q64Ext>) {
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 3);
    let n_vars = log_n + 9;
    let eq_r1_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(&r1_lsb[..9]).try_into().unwrap();
    let r1_sig = &r1_lsb[9..];
    let f1 = CombinedDeg4Q64::new(g2[1], g2[2]);
    let f2 = CombinedDeg4Q64::new(g2[3], g2[4]);
    let f1_monic = f1.try_monic();
    let f2_monic = f2.try_monic();

    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);
    let mut claim_cur = init_claim;
    let mut eq_prefix = Q64Ext::ONE;

    let finish_deg5_gruen = |s_raw: [Q64Ext; 4], // t = 0, 2, 3, 4
                             zk: Q64Ext,
                             eq_pref: Q64Ext,
                             claim: Q64Ext|
     -> [Q64Ext; 6] {
        let eq0 = Q64Ext::ONE.sub(zk);
        let s0 = eq_pref.mul(s_raw[0]);
        let s2 = eq_pref.mul(s_raw[1]);
        let s3 = eq_pref.mul(s_raw[2]);
        let s4 = eq_pref.mul(s_raw[3]);
        let g0 = eq0.mul(s0);
        let g1 = claim.sub(g0);
        let s1 = g1.mul(zk.inv());
        let s5 = s4
            .scale_base(5)
            .sub(s3.scale_base(10))
            .add(s2.scale_base(10))
            .sub(s1.scale_base(5))
            .add(s0);
        [
            g0,
            g1,
            eq_bit_at(zk, 2).mul(s2),
            eq_bit_at(zk, 3).mul(s3),
            eq_bit_at(zk, 4).mul(s4),
            eq_bit_at(zk, 5).mul(s5),
        ]
    };

    // =========================================================================
    // ROUNDS 0 & 1 (Fused Split-Eq Bivariate Quartet Histogram: 0 muls in BOTH!)
    // =========================================================================
    let q_sigs = n_sigs / 4;
    let log_q = log_n - 2;
    let lo_bits = (log_q / 2).min(5);
    let lo_sigs = 1usize << lo_bits;
    let hi_sigs = q_sigs >> lo_bits;
    let r1_rem1 = &r1_sig[..log_q];
    let eq_lo = build_eq_table_q64_lsb(&r1_rem1[..lo_bits]);
    let eq_hi = build_eq_table_q64_lsb(&r1_rem1[lo_bits..]);
    let mut w_lo = vec![Q64Ext::ZERO; lo_sigs * FALCON_N];
    for lo in 0..lo_sigs {
        let el = eq_lo[lo];
        let base = lo * FALCON_N;
        for j in 0..FALCON_N {
            w_lo[base + j] = el.mul(eq_r1_coef[j]);
        }
    }

    let nt01 = num_threads().min(hi_sigs).max(1);
    let ch01 = hi_sigs.div_ceil(nt01);
    let mut thread_qhists: Vec<(Vec<Q64ExtAcc>, Vec<Q64ExtAcc>, Vec<Q64ExtAcc>)> = (0..nt01)
        .map(|_| {
            (
                vec![Q64ExtAcc::ZERO; 256],
                vec![Q64ExtAcc::ZERO; 4096],
                vec![Q64ExtAcc::ZERO; 4096],
            )
        })
        .collect();

    par_scope(|scope| {
        let eq_hi_s = eq_hi.as_slice();
        let w_lo_s = w_lo.as_slice();
        for (tid, slot) in thread_qhists.iter_mut().enumerate() {
            let h_start = tid * ch01;
            let h_end = (h_start + ch01).min(hi_sigs);
            if h_start >= h_end {
                continue;
            }
            scope.spawn(move || {
                let (h0, h1, h2) = slot;
                // `16 B` `Q64Ext` scratch halves L2 cache footprint (`64 KiB` vs `128 KiB` each!)
                let mut r0 = [Q64Ext::ZERO; 256];
                let mut r1 = vec![Q64Ext::ZERO; 4096];
                let mut r2 = vec![Q64Ext::ZERO; 4096];
                let mut m0 = [0u64; 4];
                let mut m1 = [0u64; 64];
                let mut m2 = [0u64; 64];
                for hi in h_start..h_end {
                    let eh = eq_hi_s[hi];
                    let i_base = hi << lo_bits;
                    for lo in 0..lo_sigs {
                        let i = i_base | lo;
                        let b00 = i * FALCON_N;
                        let b01 = (i + q_sigs) * FALCON_N;
                        let b10 = (i + 2 * q_sigs) * FALCON_N;
                        let b11 = (i + 3 * q_sigs) * FALCON_N;
                        let w_off = lo * FALCON_N;
                        for j in 0..FALCON_N {
                            let w = w_lo_s[w_off + j];
                            let q0 = (P_IDX_LUT[(a0_i16[b00 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a0_i16[b01 + j] + 8) as usize] << 4)
                                | (P_IDX_LUT[(a0_i16[b10 + j] + 8) as usize] << 2)
                                | P_IDX_LUT[(a0_i16[b11 + j] + 8) as usize];
                            r0[q0] = r0[q0].add(w);
                            m0[q0 >> 6] |= 1u64 << (q0 & 63);

                            let q1 = (P_IDX_LUT[(a1_i16[b00 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b01 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b10 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b11 + j] + 8) as usize];
                            r1[q1] = r1[q1].add(w);
                            m1[q1 >> 6] |= 1u64 << (q1 & 63);

                            let q2 = (P_IDX_LUT[(a2_i16[b00 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b01 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b10 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b11 + j] + 8) as usize];
                            r2[q2] = r2[q2].add(w);
                            m2[q2 >> 6] |= 1u64 << (q2 & 63);
                        }
                    }
                    for word in 0..4 {
                        let mut bits = m0[word];
                        if bits != 0 {
                            m0[word] = 0;
                            let base = word << 6;
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let q = base | bit;
                                h0[q].add_mul(eh, r0[q]);
                                r0[q] = Q64Ext::ZERO;
                            }
                        }
                    }
                    for word in 0..64 {
                        let mut bits = m1[word];
                        if bits != 0 {
                            m1[word] = 0;
                            let base = word << 6;
                            while bits != 0 {
                                let bit = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let q = base | bit;
                                h1[q].add_mul(eh, r1[q]);
                                r1[q] = Q64Ext::ZERO;
                            }
                        }
                        let mut bits2 = m2[word];
                        if bits2 != 0 {
                            m2[word] = 0;
                            let base = word << 6;
                            while bits2 != 0 {
                                let bit = bits2.trailing_zeros() as usize;
                                bits2 &= bits2 - 1;
                                let q = base | bit;
                                h2[q].add_mul(eh, r2[q]);
                                r2[q] = Q64Ext::ZERO;
                            }
                        }
                    }
                }
            });
        }
    });

    let mut q0_mass = [Q64Ext::ZERO; 256];
    for q in 0..256 {
        let mut acc = Q64ExtAcc::ZERO;
        for (h0, _, _) in &thread_qhists {
            acc.add_assign(h0[q].finalize());
        }
        q0_mass[q] = acc.finalize();
    }
    let mut q1_mass = vec![Q64Ext::ZERO; 4096];
    let mut q2_mass = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let mut a1 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        for (_, h1, h2) in &thread_qhists {
            a1.add_assign(h1[q].finalize());
            a2.add_assign(h2[q].finalize());
        }
        q1_mass[q] = a1.finalize();
        q2_mass[q] = a2.finalize();
    }
    drop(thread_qhists);

    // Finish Round 0 in `4,096` ops (`~0.02 ms`!) by marginalizing `b1` with `z1`.
    let z0 = r1_sig[log_n - 1];
    let z1 = r1_sig[log_n - 2];
    let one_m_z1 = Q64Ext::ONE.sub(z1);
    let mut pair0_m = [Q64ExtAcc::ZERO; 16];
    for q in 0..256 {
        let m = q0_mass[q];
        if m == Q64Ext::ZERO {
            continue;
        }
        let p00 = (q >> 6) & 3;
        let p01 = (q >> 4) & 3;
        let p10 = (q >> 2) & 3;
        let p11 = q & 3;
        pair0_m[(p00 << 2) | p10].add_mul(one_m_z1, m);
        pair0_m[(p01 << 2) | p11].add_mul(z1, m);
    }
    let mut pair1_m = [Q64ExtAcc::ZERO; 64];
    let mut pair2_m = [Q64ExtAcc::ZERO; 64];
    for q in 0..4096 {
        let m1 = q1_mass[q];
        let m2 = q2_mass[q];
        let p00 = (q >> 9) & 7;
        let p01 = (q >> 6) & 7;
        let p10 = (q >> 3) & 7;
        let p11 = q & 7;
        let k0 = (p00 << 3) | p10;
        let k1 = (p01 << 3) | p11;
        if m1 != Q64Ext::ZERO {
            pair1_m[k0].add_mul(one_m_z1, m1);
            pair1_m[k1].add_mul(z1, m1);
        }
        if m2 != Q64Ext::ZERO {
            pair2_m[k0].add_mul(one_m_z1, m2);
            pair2_m[k1].add_mul(z1, m2);
        }
    }
    let mut s_tot = [Q64ExtAcc::ZERO; 4]; // t = 0, 2, 3, 4
    for p0 in 0..4 {
        let v0 = P_VALS[p0];
        for p1 in 0..4 {
            let k = (p0 << 2) | p1;
            let w = g2[0].mul(pair0_m[k].finalize());
            let dv = P_VALS[p1] - v0;
            let pts = [
                v0,
                P_VALS[p1] + dv,
                P_VALS[p1] + 2 * dv,
                P_VALS[p1] + 3 * dv,
            ];
            for e in 0..4 {
                let q = eval_q8_i64(pts[e]);
                if q != 0 {
                    s_tot[e].add_scaled_i64(w, q);
                }
            }
        }
    }
    for p0 in 0..8 {
        let v0 = P_VALS[p0];
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let w1 = pair1_m[k].finalize();
            let w2 = pair2_m[k].finalize();
            let dv = P_VALS[p1] - v0;
            let pts = [
                v0,
                P_VALS[p1] + dv,
                P_VALS[p1] + 2 * dv,
                P_VALS[p1] + 3 * dv,
            ];
            let w1_lo = g2[1].mul(w1);
            let w1_hi = g2[2].mul(w1);
            let w2_lo = g2[3].mul(w2);
            let w2_hi = g2[4].mul(w2);
            for e in 0..4 {
                let ql = eval_q8_i64(pts[e]);
                let qh = eval_q16_hi_i64(pts[e]);
                if ql != 0 {
                    s_tot[e].add_scaled_i64(w1_lo.add(w2_lo), ql);
                }
                if qh != 0 {
                    s_tot[e].add_scaled_i64(w1_hi.add(w2_hi), qh);
                }
            }
        }
    }
    let s_raw: [Q64Ext; 4] = std::array::from_fn(|e| s_tot[e].finalize());
    let gv = finish_deg5_gruen(s_raw, z0, eq_prefix, claim_cur);
    absorb_u64s(
        tr,
        b"pf_s2",
        &[
            gv[0].c0, gv[0].c1, gv[2].c0, gv[2].c1, gv[3].c0, gv[3].c1, gv[4].c0, gv[4].c1,
            gv[5].c0, gv[5].c1,
        ],
    );
    let r0 = challenge_q64_ext(tr, b"pf_s2");
    claim_cur = eval_deg5_from_012345(gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], r0);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z0, r0));
    rounds.push(SumcheckRoundDeg5Q64 {
        g0: gv[0],
        g2: gv[2],
        g3: gv[3],
        g4: gv[4],
        g5: gv[5],
    });
    ch_msb.push(r0);

    // Finish Round 1 in `4,096` ops (`~0.08 ms`!) directly from `q0/q1/q2_mass` — ZERO second pass!
    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let mut p_lut = [Q64Ext::ZERO; 64];
    let mut f1_0_lut = [Q64Ext::ZERO; 64];
    let mut f2_0_lut = [Q64Ext::ZERO; 64];
    for p0 in 0..8 {
        for p1 in 0..8 {
            let k = (p0 << 3) | p1;
            let pv = one_m_r0
                .scale_base(P_VALS[p0] as u64)
                .add(r0.scale_base(P_VALS[p1] as u64));
            p_lut[k] = pv;
            f1_0_lut[k] = f1.eval(pv);
            f2_0_lut[k] = f2.eval(pv);
        }
    }
    let mut p_a0_16 = [Q64Ext::ZERO; 16];
    let mut a0_q8_0 = [Q64Ext::ZERO; 16];
    for p0 in 0..4 {
        for p1 in 0..4 {
            let k = (p0 << 2) | p1;
            let pv = p_lut[(p0 << 3) | p1];
            p_a0_16[k] = pv;
            a0_q8_0[k] = g2[0].mul(eval_q8_q64(pv));
        }
    }
    let mut s_r1 = [Q64ExtAcc::ZERO; 4]; // t = 0, 2, 3, 4
    for q in 0..256 {
        let m = q0_mass[q];
        if m == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 6) & 3) << 2) | ((q >> 2) & 3);
        let k1 = (((q >> 4) & 3) << 2) | (q & 3);
        let u0 = p_a0_16[k0];
        let u1 = p_a0_16[k1];
        let du = u1.sub(u0);
        let u2 = u1.add(du);
        let u3 = u2.add(du);
        let u4 = u3.add(du);
        s_r1[0].add_mul(m, a0_q8_0[k0]);
        s_r1[1].add_mul(m, g2[0].mul(eval_q8_q64(u2)));
        s_r1[2].add_mul(m, g2[0].mul(eval_q8_q64(u3)));
        s_r1[3].add_mul(m, g2[0].mul(eval_q8_q64(u4)));
    }
    for q in 0..4096 {
        let m1 = q1_mass[q];
        let m2 = q2_mass[q];
        if m1 == Q64Ext::ZERO && m2 == Q64Ext::ZERO {
            continue;
        }
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        let u0 = p_lut[k0];
        let u1 = p_lut[k1];
        let du = u1.sub(u0);
        let u2 = u1.add(du);
        let u3 = u2.add(du);
        let u4 = u3.add(du);
        if m1 != Q64Ext::ZERO {
            s_r1[0].add_mul(m1, f1_0_lut[k0]);
            s_r1[1].add_mul(m1, f1.eval(u2));
            s_r1[2].add_mul(m1, f1.eval(u3));
            s_r1[3].add_mul(m1, f1.eval(u4));
        }
        if m2 != Q64Ext::ZERO {
            s_r1[0].add_mul(m2, f2_0_lut[k0]);
            s_r1[1].add_mul(m2, f2.eval(u2));
            s_r1[2].add_mul(m2, f2.eval(u3));
            s_r1[3].add_mul(m2, f2.eval(u4));
        }
    }
    let s_raw: [Q64Ext; 4] = std::array::from_fn(|e| s_r1[e].finalize());
    let gv = finish_deg5_gruen(s_raw, z1, eq_prefix, claim_cur);
    absorb_u64s(
        tr,
        b"pf_s2",
        &[
            gv[0].c0, gv[0].c1, gv[2].c0, gv[2].c1, gv[3].c0, gv[3].c1, gv[4].c0, gv[4].c1,
            gv[5].c0, gv[5].c1,
        ],
    );
    let r1 = challenge_q64_ext(tr, b"pf_s2");
    claim_cur = eval_deg5_from_012345(gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], r1);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z1, r1));
    rounds.push(SumcheckRoundDeg5Q64 {
        g0: gv[0],
        g2: gv[2],
        g3: gv[3],
        g4: gv[4],
        g5: gv[5],
    });
    ch_msb.push(r1);

    // =========================================================================
    // ROUND 2: Compact octet sweep via Depressed Taylor Quartics (`22` muls vs `48`!)
    // =========================================================================
    let finish_deg5_gruen_taylor = |m_raw: [Q64Ext; 4], // monomial coeffs of t^0, t^2, t^3, t^4
                                    zk: Q64Ext,
                                    eq_pref: Q64Ext,
                                    claim: Q64Ext|
     -> [Q64Ext; 6] {
        let eq0 = Q64Ext::ONE.sub(zk);
        let c0 = eq_pref.mul(m_raw[0]);
        let c2 = eq_pref.mul(m_raw[1]);
        let c3 = eq_pref.mul(m_raw[2]);
        let c4 = eq_pref.mul(m_raw[3]);
        let g0 = eq0.mul(c0);
        let g1 = claim.sub(g0);
        let s1 = g1.mul(zk.inv());
        let c1 = s1.sub(c0).sub(c2).sub(c3).sub(c4);
        let eval_s = |t: u64| -> Q64Ext {
            c4.scale_base(t)
                .add(c3)
                .scale_base(t)
                .add(c2)
                .scale_base(t)
                .add(c1)
                .scale_base(t)
                .add(c0)
        };
        [
            g0,
            g1,
            eq_bit_at(zk, 2).mul(eval_s(2)),
            eq_bit_at(zk, 3).mul(eval_s(3)),
            eq_bit_at(zk, 4).mul(eval_s(4)),
            eq_bit_at(zk, 5).mul(eval_s(5)),
        ]
    };

    let depressed = match (f1_monic, f2_monic) {
        (Some((c4_1, m1)), Some((c4_2, m2))) => Some((
            c4_1,
            DepressedDeg4Q64::from_monic(m1),
            c4_2,
            DepressedDeg4Q64::from_monic(m2),
        )),
        _ => None,
    };
    let s0_q8 = Q64Ext::from_base(5).neg();

    let one_m_r1 = Q64Ext::ONE.sub(r1);
    let mut p0_r01 = [Q64Ext::ZERO; 256];
    let mut a0_r01_0 = [Q64Ext::ZERO; 256];
    let mut c2_0_r01 = [Q64Ext::ZERO; 256];
    for q in 0..256 {
        let k0 = (((q >> 6) & 3) << 2) | ((q >> 2) & 3);
        let k1 = (((q >> 4) & 3) << 2) | (q & 3);
        let pv = one_m_r1.mul(p_a0_16[k0]).add(r1.mul(p_a0_16[k1]));
        p0_r01[q] = pv;
        a0_r01_0[q] = g2[0].mul(eval_q8_q64(pv));
        let y0 = pv.add(s0_q8);
        c2_0_r01[q] = y0.mul(y0).scale_base(6).sub(Q64Ext::from_base(42));
    }
    let mut p_r01 = vec![Q64Ext::ZERO; 4096];
    let mut f1_r01_0 = vec![Q64Ext::ZERO; 4096];
    let mut f2_r01_0 = vec![Q64Ext::ZERO; 4096];
    for q in 0..4096 {
        let k0 = (((q >> 9) & 7) << 3) | ((q >> 3) & 7);
        let k1 = (((q >> 6) & 7) << 3) | (q & 7);
        let pv = one_m_r1.mul(p_lut[k0]).add(r1.mul(p_lut[k1]));
        p_r01[q] = pv;
        f1_r01_0[q] = f1.eval(pv);
        f2_r01_0[q] = f2.eval(pv);
    }

    let o_sigs = n_sigs / 8;
    let eq_rem2 = build_eq_table_q64_lsb(&r1_sig[..log_n - 3]);
    let nt2 = num_threads().min(o_sigs).max(1);
    let ch2 = o_sigs.div_ceil(nt2);
    let mut r2_parts = vec![[Q64ExtAcc::ZERO; 4]; nt2];
    let gv = if let Some((c4_1, d1, c4_2, d2)) = depressed {
        let y0_r01: [Q64Ext; 256] = std::array::from_fn(|q| p0_r01[q].add(s0_q8));
        let mut y1_r01 = vec![Q64Ext::ZERO; 4096];
        let mut c2_1_r01 = vec![Q64Ext::ZERO; 4096];
        let mut y2_r01 = vec![Q64Ext::ZERO; 4096];
        let mut c2_2_r01 = vec![Q64Ext::ZERO; 4096];
        for q in 0..4096 {
            let y1 = p_r01[q].add(d1.shift);
            y1_r01[q] = y1;
            c2_1_r01[q] = y1.mul(y1).scale_base(6).add(d1.b2);
            let y2 = p_r01[q].add(d2.shift);
            y2_r01[q] = y2;
            c2_2_r01[q] = y2.mul(y2).scale_base(6).add(d2.b2);
        }
        par_scope(|scope| {
            let eq_s = eq_rem2.as_slice();
            let eq_c = &eq_r1_coef;
            let y0_s = &y0_r01;
            let c20_s = &c2_0_r01;
            let a0_0 = &a0_r01_0;
            let y1_s = y1_r01.as_slice();
            let c21_s = c2_1_r01.as_slice();
            let f1_0 = f1_r01_0.as_slice();
            let y2_s = y2_r01.as_slice();
            let c22_s = c2_2_r01.as_slice();
            let f2_0 = f2_r01_0.as_slice();
            for (tid, slot) in r2_parts.iter_mut().enumerate() {
                let s_start = tid * ch2;
                let s_end = (s_start + ch2).min(o_sigs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut m_acc = [Q64ExtAcc::ZERO; 4]; // A0, A2, A3, A4
                    for i in s_start..s_end {
                        let es = eq_s[i];
                        let b0 = i * FALCON_N;
                        let b1 = (i + o_sigs) * FALCON_N;
                        let b2 = (i + 2 * o_sigs) * FALCON_N;
                        let b3 = (i + 3 * o_sigs) * FALCON_N;
                        let b4 = (i + 4 * o_sigs) * FALCON_N;
                        let b5 = (i + 5 * o_sigs) * FALCON_N;
                        let b6 = (i + 6 * o_sigs) * FALCON_N;
                        let b7 = (i + 7 * o_sigs) * FALCON_N;
                        let mut r0_acc = Q64ExtAcc::ZERO;
                        let mut q0_t = [Q64ExtAcc::ZERO; 3]; // A2, A3, A4
                        let mut q1_t = [Q64ExtAcc::ZERO; 3];
                        let mut q2_t = [Q64ExtAcc::ZERO; 3];

                        for j in 0..FALCON_N {
                            let ec = eq_c[j];
                            let q0_lo = (P_IDX_LUT[(a0_i16[b0 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a0_i16[b2 + j] + 8) as usize] << 4)
                                | (P_IDX_LUT[(a0_i16[b4 + j] + 8) as usize] << 2)
                                | P_IDX_LUT[(a0_i16[b6 + j] + 8) as usize];
                            let q0_hi = (P_IDX_LUT[(a0_i16[b1 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a0_i16[b3 + j] + 8) as usize] << 4)
                                | (P_IDX_LUT[(a0_i16[b5 + j] + 8) as usize] << 2)
                                | P_IDX_LUT[(a0_i16[b7 + j] + 8) as usize];

                            let q1_lo = (P_IDX_LUT[(a1_i16[b0 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b2 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b4 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b6 + j] + 8) as usize];
                            let q1_hi = (P_IDX_LUT[(a1_i16[b1 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b3 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b5 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b7 + j] + 8) as usize];

                            let q2_lo = (P_IDX_LUT[(a2_i16[b0 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b2 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b4 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b6 + j] + 8) as usize];
                            let q2_hi = (P_IDX_LUT[(a2_i16[b1 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b3 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b5 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b7 + j] + 8) as usize];

                            // A0: 0 quartics!
                            r0_acc.add_mul(ec, a0_0[q0_lo].add(f1_0[q1_lo]).add(f2_0[q2_lo]));

                            // A2, A3, A4: 4 muls per variable via precomputed `c2`!
                            let u0 = y0_s[q0_lo];
                            let t0 = taylor_q8_depressed_234(u0, c20_s[q0_lo], y0_s[q0_hi].sub(u0));
                            let v0 = y1_s[q1_lo];
                            let t1 = DepressedDeg4Q64::taylor_234_from_c2(
                                v0,
                                c21_s[q1_lo],
                                y1_s[q1_hi].sub(v0),
                            );
                            let w0 = y2_s[q2_lo];
                            let t2 = DepressedDeg4Q64::taylor_234_from_c2(
                                w0,
                                c22_s[q2_lo],
                                y2_s[q2_hi].sub(w0),
                            );
                            for e in 0..3 {
                                q0_t[e].add_mul(ec, t0[e]);
                                q1_t[e].add_mul(ec, t1[e]);
                                q2_t[e].add_mul(ec, t2[e]);
                            }
                        }
                        m_acc[0].add_mul(es, r0_acc.finalize());
                        for e in 0..3 {
                            let row = g2[0]
                                .mul(q0_t[e].finalize())
                                .add(c4_1.mul(q1_t[e].finalize()))
                                .add(c4_2.mul(q2_t[e].finalize()));
                            m_acc[e + 1].add_mul(es, row);
                        }
                    }
                    *slot = m_acc;
                });
            }
        });
        let mut m_r2 = [Q64ExtAcc::ZERO; 4];
        for p in r2_parts {
            for e in 0..4 {
                m_r2[e].add_assign(p[e].finalize());
            }
        }
        let m_raw: [Q64Ext; 4] = std::array::from_fn(|e| m_r2[e].finalize());
        finish_deg5_gruen_taylor(m_raw, r1_sig[log_n - 3], eq_prefix, claim_cur)
    } else {
        par_scope(|scope| {
            let eq_s = eq_rem2.as_slice();
            let eq_c = &eq_r1_coef;
            let p0_s = &p0_r01;
            let a0_0 = &a0_r01_0;
            let p_s = p_r01.as_slice();
            let f1_0 = f1_r01_0.as_slice();
            let f2_0 = f2_r01_0.as_slice();
            for (tid, slot) in r2_parts.iter_mut().enumerate() {
                let s_start = tid * ch2;
                let s_end = (s_start + ch2).min(o_sigs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut s_acc = [Q64ExtAcc::ZERO; 4];
                    for i in s_start..s_end {
                        let es = eq_s[i];
                        let b0 = i * FALCON_N;
                        let b1 = (i + o_sigs) * FALCON_N;
                        let b2 = (i + 2 * o_sigs) * FALCON_N;
                        let b3 = (i + 3 * o_sigs) * FALCON_N;
                        let b4 = (i + 4 * o_sigs) * FALCON_N;
                        let b5 = (i + 5 * o_sigs) * FALCON_N;
                        let b6 = (i + 6 * o_sigs) * FALCON_N;
                        let b7 = (i + 7 * o_sigs) * FALCON_N;
                        let mut r0_acc = Q64ExtAcc::ZERO;
                        let mut q0_t = [Q64ExtAcc::ZERO; 3];
                        let mut f12_t = [Q64ExtAcc::ZERO; 3];

                        for j in 0..FALCON_N {
                            let ec = eq_c[j];
                            let q0_lo = (P_IDX_LUT[(a0_i16[b0 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a0_i16[b2 + j] + 8) as usize] << 4)
                                | (P_IDX_LUT[(a0_i16[b4 + j] + 8) as usize] << 2)
                                | P_IDX_LUT[(a0_i16[b6 + j] + 8) as usize];
                            let q0_hi = (P_IDX_LUT[(a0_i16[b1 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a0_i16[b3 + j] + 8) as usize] << 4)
                                | (P_IDX_LUT[(a0_i16[b5 + j] + 8) as usize] << 2)
                                | P_IDX_LUT[(a0_i16[b7 + j] + 8) as usize];
                            let q1_lo = (P_IDX_LUT[(a1_i16[b0 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b2 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b4 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b6 + j] + 8) as usize];
                            let q1_hi = (P_IDX_LUT[(a1_i16[b1 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a1_i16[b3 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a1_i16[b5 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a1_i16[b7 + j] + 8) as usize];
                            let q2_lo = (P_IDX_LUT[(a2_i16[b0 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b2 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b4 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b6 + j] + 8) as usize];
                            let q2_hi = (P_IDX_LUT[(a2_i16[b1 + j] + 8) as usize] << 9)
                                | (P_IDX_LUT[(a2_i16[b3 + j] + 8) as usize] << 6)
                                | (P_IDX_LUT[(a2_i16[b5 + j] + 8) as usize] << 3)
                                | P_IDX_LUT[(a2_i16[b7 + j] + 8) as usize];

                            r0_acc.add_mul(ec, a0_0[q0_lo].add(f1_0[q1_lo]).add(f2_0[q2_lo]));
                            let u0 = p0_s[q0_lo];
                            let u1 = p0_s[q0_hi];
                            let du = u1.sub(u0);
                            let us = [u1.add(du), u1.add(du).add(du), u1.add(du).add(du).add(du)];
                            let v0 = p_s[q1_lo];
                            let v1 = p_s[q1_hi];
                            let dv = v1.sub(v0);
                            let vs = [v1.add(dv), v1.add(dv).add(dv), v1.add(dv).add(dv).add(dv)];
                            let w0 = p_s[q2_lo];
                            let w1 = p_s[q2_hi];
                            let dw = w1.sub(w0);
                            let ws = [w1.add(dw), w1.add(dw).add(dw), w1.add(dw).add(dw).add(dw)];
                            for e in 0..3 {
                                q0_t[e].add_mul(ec, eval_q8_q64(us[e]));
                                f12_t[e].add_mul(ec, f1.eval(vs[e]).add(f2.eval(ws[e])));
                            }
                        }
                        s_acc[0].add_mul(es, r0_acc.finalize());
                        for e in 0..3 {
                            s_acc[e + 1].add_mul(
                                es,
                                g2[0].mul(q0_t[e].finalize()).add(f12_t[e].finalize()),
                            );
                        }
                    }
                    *slot = s_acc;
                });
            }
        });
        let mut s_r2 = [Q64ExtAcc::ZERO; 4];
        for p in r2_parts {
            for e in 0..4 {
                s_r2[e].add_assign(p[e].finalize());
            }
        }
        let s_raw: [Q64Ext; 4] = std::array::from_fn(|e| s_r2[e].finalize());
        finish_deg5_gruen(s_raw, r1_sig[log_n - 3], eq_prefix, claim_cur)
    };
    let z2 = r1_sig[log_n - 3];
    absorb_u64s(
        tr,
        b"pf_s2",
        &[
            gv[0].c0, gv[0].c1, gv[2].c0, gv[2].c1, gv[3].c0, gv[3].c1, gv[4].c0, gv[4].c1,
            gv[5].c0, gv[5].c1,
        ],
    );
    let r2 = challenge_q64_ext(tr, b"pf_s2");
    claim_cur = eval_deg5_from_012345(gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], r2);
    eq_prefix = eq_prefix.mul(eq_bit_at_ext(z2, r2));
    rounds.push(SumcheckRoundDeg5Q64 {
        g0: gv[0],
        g2: gv[2],
        g3: gv[3],
        g4: gv[4],
        g5: gv[5],
    });
    ch_msb.push(r2);

    // Zero-mul EIGHTH-SIZE materialization (already shifted into depressed coords when active!)
    let one_m_r2 = Q64Ext::ONE.sub(r2);
    let (sh0, sh1, sh2) = if let Some((_, d1, _, d2)) = depressed {
        (s0_q8, d1.shift, d2.shift)
    } else {
        (Q64Ext::ZERO, Q64Ext::ZERO, Q64Ext::ZERO)
    };
    let p0_a: [Q64Ext; 256] = std::array::from_fn(|q| one_m_r2.mul(p0_r01[q].add(sh0)));
    let p0_b: [Q64Ext; 256] = std::array::from_fn(|q| r2.mul(p0_r01[q].add(sh0)));
    let p1_a: Vec<Q64Ext> = p_r01.iter().map(|&v| one_m_r2.mul(v.add(sh1))).collect();
    let p1_b: Vec<Q64Ext> = p_r01.iter().map(|&v| r2.mul(v.add(sh1))).collect();
    let p2_a: Vec<Q64Ext> = p_r01.iter().map(|&v| one_m_r2.mul(v.add(sh2))).collect();
    let p2_b: Vec<Q64Ext> = p_r01.iter().map(|&v| r2.mul(v.add(sh2))).collect();

    let o_m = o_sigs * FALCON_N;
    let mut p0_v = vec![Q64Ext::ZERO; o_m];
    let mut p1_v = vec![Q64Ext::ZERO; o_m];
    let mut p2_v = vec![Q64Ext::ZERO; o_m];
    {
        let nt = num_threads().min(o_sigs).max(1);
        let ch = o_sigs.div_ceil(nt) * FALCON_N;
        let p0a = &p0_a;
        let p0b = &p0_b;
        let p1a = p1_a.as_slice();
        let p1b = p1_b.as_slice();
        let p2a = p2_a.as_slice();
        let p2b = p2_b.as_slice();
        par_scope(|scope| {
            for (tid, ((d0, d1), d2)) in p0_v
                .chunks_mut(ch)
                .zip(p1_v.chunks_mut(ch))
                .zip(p2_v.chunks_mut(ch))
                .enumerate()
            {
                let off = tid * ch;
                scope.spawn(move || {
                    for loc in 0..d0.len() {
                        let i0 = off + loc;
                        let i1 = i0 + o_m;
                        let i2 = i0 + 2 * o_m;
                        let i3 = i0 + 3 * o_m;
                        let i4 = i0 + 4 * o_m;
                        let i5 = i0 + 5 * o_m;
                        let i6 = i0 + 6 * o_m;
                        let i7 = i0 + 7 * o_m;

                        let q0_lo = (P_IDX_LUT[(a0_i16[i0] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a0_i16[i2] + 8) as usize] << 4)
                            | (P_IDX_LUT[(a0_i16[i4] + 8) as usize] << 2)
                            | P_IDX_LUT[(a0_i16[i6] + 8) as usize];
                        let q0_hi = (P_IDX_LUT[(a0_i16[i1] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a0_i16[i3] + 8) as usize] << 4)
                            | (P_IDX_LUT[(a0_i16[i5] + 8) as usize] << 2)
                            | P_IDX_LUT[(a0_i16[i7] + 8) as usize];
                        d0[loc] = p0a[q0_lo].add(p0b[q0_hi]);

                        let q1_lo = (P_IDX_LUT[(a1_i16[i0] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[i2] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[i4] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[i6] + 8) as usize];
                        let q1_hi = (P_IDX_LUT[(a1_i16[i1] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a1_i16[i3] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a1_i16[i5] + 8) as usize] << 3)
                            | P_IDX_LUT[(a1_i16[i7] + 8) as usize];
                        d1[loc] = p1a[q1_lo].add(p1b[q1_hi]);

                        let q2_lo = (P_IDX_LUT[(a2_i16[i0] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[i2] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[i4] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[i6] + 8) as usize];
                        let q2_hi = (P_IDX_LUT[(a2_i16[i1] + 8) as usize] << 9)
                            | (P_IDX_LUT[(a2_i16[i3] + 8) as usize] << 6)
                            | (P_IDX_LUT[(a2_i16[i5] + 8) as usize] << 3)
                            | P_IDX_LUT[(a2_i16[i7] + 8) as usize];
                        d2[loc] = p2a[q2_lo].add(p2b[q2_hi]);
                    }
                });
            }
        });
    }

    // Rounds 3 .. log_n - 1 (eighth-size, Depressed Taylor Quartics `35` muls vs `48`!)
    let mut cur_sigs = o_sigs;
    for round in 3..log_n {
        let bit_idx = log_n - 1 - round;
        let zk = r1_sig[bit_idx];
        let hs = cur_sigs / 2;
        let eq_rem = build_eq_table_q64_lsb(&r1_sig[..bit_idx]);
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![[Q64ExtAcc::ZERO; 4]; nt];
        let gv = if let Some((c4_1, d1, c4_2, d2)) = depressed {
            par_scope(|scope| {
                let eq_s = eq_rem.as_slice();
                let eq_c = &eq_r1_coef;
                let p0_s = p0_v.as_slice();
                let p1_s = p1_v.as_slice();
                let p2_s = p2_v.as_slice();
                for (tid, slot) in parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(hs);
                    if s_start >= s_end {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut m_acc = [Q64ExtAcc::ZERO; 4];
                        for i in s_start..s_end {
                            let es = eq_s[i];
                            let b0 = i * FALCON_N;
                            let b1 = (i + hs) * FALCON_N;
                            let mut q0_acc = [Q64ExtAcc::ZERO; 4];
                            let mut q1_acc = [Q64ExtAcc::ZERO; 4];
                            let mut q2_acc = [Q64ExtAcc::ZERO; 4];

                            for j in 0..FALCON_N {
                                let ec = eq_c[j];
                                let u0 = p0_s[b0 + j];
                                let t0 = taylor_q8_depressed_0234(u0, p0_s[b1 + j].sub(u0));
                                let v0 = p1_s[b0 + j];
                                let t1 = d1.taylor_0234(v0, p1_s[b1 + j].sub(v0));
                                let w0 = p2_s[b0 + j];
                                let t2 = d2.taylor_0234(w0, p2_s[b1 + j].sub(w0));
                                for e in 0..4 {
                                    q0_acc[e].add_mul(ec, t0[e]);
                                    q1_acc[e].add_mul(ec, t1[e]);
                                    q2_acc[e].add_mul(ec, t2[e]);
                                }
                            }
                            for e in 0..4 {
                                let row = g2[0]
                                    .mul(q0_acc[e].finalize())
                                    .add(c4_1.mul(q1_acc[e].finalize()))
                                    .add(c4_2.mul(q2_acc[e].finalize()));
                                m_acc[e].add_mul(es, row);
                            }
                        }
                        *slot = m_acc;
                    });
                }
            });
            let mut m_tot = [Q64ExtAcc::ZERO; 4];
            for p in parts {
                for e in 0..4 {
                    m_tot[e].add_assign(p[e].finalize());
                }
            }
            let m_raw: [Q64Ext; 4] = std::array::from_fn(|e| m_tot[e].finalize());
            finish_deg5_gruen_taylor(m_raw, zk, eq_prefix, claim_cur)
        } else {
            par_scope(|scope| {
                let eq_s = eq_rem.as_slice();
                let eq_c = &eq_r1_coef;
                let p0_s = p0_v.as_slice();
                let p1_s = p1_v.as_slice();
                let p2_s = p2_v.as_slice();
                for (tid, slot) in parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(hs);
                    if s_start >= s_end {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut s_acc = [Q64ExtAcc::ZERO; 4];
                        for i in s_start..s_end {
                            let es = eq_s[i];
                            let b0 = i * FALCON_N;
                            let b1 = (i + hs) * FALCON_N;
                            let mut q0_acc = [Q64ExtAcc::ZERO; 4];
                            let mut f12_acc = [Q64ExtAcc::ZERO; 4];

                            for j in 0..FALCON_N {
                                let ec = eq_c[j];
                                let u0 = p0_s[b0 + j];
                                let u1 = p0_s[b1 + j];
                                let du = u1.sub(u0);
                                let us = [
                                    u0,
                                    u1.add(du),
                                    u1.add(du).add(du),
                                    u1.add(du).add(du).add(du),
                                ];
                                let v0 = p1_s[b0 + j];
                                let v1 = p1_s[b1 + j];
                                let dv = v1.sub(v0);
                                let vs = [
                                    v0,
                                    v1.add(dv),
                                    v1.add(dv).add(dv),
                                    v1.add(dv).add(dv).add(dv),
                                ];
                                let w0 = p2_s[b0 + j];
                                let w1 = p2_s[b1 + j];
                                let dw = w1.sub(w0);
                                let ws = [
                                    w0,
                                    w1.add(dw),
                                    w1.add(dw).add(dw),
                                    w1.add(dw).add(dw).add(dw),
                                ];
                                for e in 0..4 {
                                    q0_acc[e].add_mul(ec, eval_q8_q64(us[e]));
                                    f12_acc[e].add_mul(ec, f1.eval(vs[e]).add(f2.eval(ws[e])));
                                }
                            }
                            for e in 0..4 {
                                let row =
                                    g2[0].mul(q0_acc[e].finalize()).add(f12_acc[e].finalize());
                                s_acc[e].add_mul(es, row);
                            }
                        }
                        *slot = s_acc;
                    });
                }
            });
            let mut s_tot = [Q64ExtAcc::ZERO; 4];
            for p in parts {
                for e in 0..4 {
                    s_tot[e].add_assign(p[e].finalize());
                }
            }
            let s_raw: [Q64Ext; 4] = std::array::from_fn(|e| s_tot[e].finalize());
            finish_deg5_gruen(s_raw, zk, eq_prefix, claim_cur)
        };
        absorb_u64s(
            tr,
            b"pf_s2",
            &[
                gv[0].c0, gv[0].c1, gv[2].c0, gv[2].c1, gv[3].c0, gv[3].c1, gv[4].c0, gv[4].c1,
                gv[5].c0, gv[5].c1,
            ],
        );
        let r = challenge_q64_ext(tr, b"pf_s2");
        claim_cur = eval_deg5_from_012345(gv[0], gv[1], gv[2], gv[3], gv[4], gv[5], r);
        eq_prefix = eq_prefix.mul(eq_bit_at_ext(zk, r));
        rounds.push(SumcheckRoundDeg5Q64 {
            g0: gv[0],
            g2: gv[2],
            g3: gv[3],
            g4: gv[4],
            g5: gv[5],
        });
        ch_msb.push(r);

        fold_multi_q64_in_place(&mut [&mut p0_v, &mut p1_v, &mut p2_v], r);
        cur_sigs = hs;
    }

    // Restore unshifted `P0, P1, P2` on the final 512 coefficients before the 9 coef rounds (`0.0005 ms`).
    if depressed.is_some() {
        for j in 0..FALCON_N {
            p0_v[j] = p0_v[j].sub(sh0);
            p1_v[j] = p1_v[j].sub(sh1);
            p2_v[j] = p2_v[j].sub(sh2);
        }
    }

    // Last 9 rounds (coefficient variables: 512 -> 1)
    let es_final = eq_prefix;
    let mut ec_cur: Vec<Q64Ext> = eq_r1_coef.to_vec();
    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut row_acc = [Q64ExtAcc::ZERO; 5];
        for j in 0..half {
            let j2 = j + half;
            let ec0 = ec_cur[j];
            let ec1 = ec_cur[j2];
            let dec = ec1.sub(ec0);
            let ec2 = ec1.add(dec);
            let ec3 = ec2.add(dec);
            let ec4 = ec3.add(dec);
            let ec5 = ec4.add(dec);
            let ecs = [ec0, ec2, ec3, ec4, ec5];

            let u0 = p0_v[j];
            let u1 = p0_v[j2];
            let du = u1.sub(u0);
            let u2 = u1.add(du);
            let u3 = u2.add(du);
            let u4 = u3.add(du);
            let u5 = u4.add(du);
            let us = [u0, u2, u3, u4, u5];

            let v0 = p1_v[j];
            let v1 = p1_v[j2];
            let dv = v1.sub(v0);
            let v2 = v1.add(dv);
            let v3 = v2.add(dv);
            let v4 = v3.add(dv);
            let v5 = v4.add(dv);
            let vs = [v0, v2, v3, v4, v5];

            let w0 = p2_v[j];
            let w1 = p2_v[j2];
            let dw = w1.sub(w0);
            let w2 = w1.add(dw);
            let w3 = w2.add(dw);
            let w4 = w3.add(dw);
            let w5 = w4.add(dw);
            let ws = [w0, w2, w3, w4, w5];

            for e in 0..5 {
                let comb = g2[0]
                    .mul(eval_q8_q64(us[e]))
                    .add(f1.eval(vs[e]))
                    .add(f2.eval(ws[e]));
                row_acc[e].add_mul(ecs[e], comb);
            }
        }
        let g_vals: [Q64Ext; 5] = std::array::from_fn(|e| es_final.mul(row_acc[e].finalize()));
        absorb_u64s(
            tr,
            b"pf_s2",
            &[
                g_vals[0].c0,
                g_vals[0].c1,
                g_vals[1].c0,
                g_vals[1].c1,
                g_vals[2].c0,
                g_vals[2].c1,
                g_vals[3].c0,
                g_vals[3].c1,
                g_vals[4].c0,
                g_vals[4].c1,
            ],
        );
        let r = challenge_q64_ext(tr, b"pf_s2");
        rounds.push(SumcheckRoundDeg5Q64 {
            g0: g_vals[0],
            g2: g_vals[1],
            g3: g_vals[2],
            g4: g_vals[3],
            g5: g_vals[4],
        });
        ch_msb.push(r);

        fold_q64_in_place(&mut p0_v, r);
        fold_q64_in_place(&mut p1_v, r);
        fold_q64_in_place(&mut p2_v, r);
        fold_q64_in_place(&mut ec_cur, r);
        cur_len = half;
    }

    let mut r2_lsb = ch_msb;
    r2_lsb.reverse();
    let proof = FndsaStage2Proof {
        rounds,
        v_p0: p0_v[0],
        v_p1: p1_v[0],
        v_p2: p2_v[0],
    };
    (proof, r2_lsb)
}

/// Prove Stage 3 (unified 7-block deg-3 relation + deferred 7-block `Bin1^(2)`) over `log_n + 9`
/// MSB-first rounds with:
/// - Zero full-size `w_ring` materialization (`0 B` in Round 0, L1-resident `16 KiB` IFMA pairs
///   in Round 1, quarter-size `w_ring^(2)` in Round 2 via 4-way 50-bit IFMA Shoup MAC!),
/// - Zero-NTT Round-0 `rb0` via exact Falcon identity `s1 + h*s2 - q*k == target_c`,
/// - Shared `r2_sig` for `range + sign + norm + budget` (eliminating `eq_norm`!),
/// - Pre-scaled `ec2_d[0..4]` L1 tables (`0` `deltas` multiplies inside the `j` loop!),
/// - Direct-from-`i16` LUTs for `(sigma, a0, a1, a2)` through Round 1 (saving `512 MiB` DRAM),
/// - 8-wide AVX-512 Round-2+ inner kernel (`fndsa_s3_round2p_pair`) + fused multi-array folds!
#[allow(clippy::too_many_arguments)]
fn prove_stage3_unified_k7(
    n_sigs: usize,
    w_i16: &[i16],
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: Vec<[u64; FALCON_N]>,
    targets: Vec<[i16; FALCON_N]>,
    r2_lsb: &[Q64Ext],
    alpha_rsig: &[Q64Ext],
    gamma_ring: Q64Ext,
    eq_rcoef: &[Q64Ext; FALCON_N],
    deltas: &[Q64Ext; 4], // [delta_0, delta_1, delta_2, delta_sig]
    gamma_bud: Q64Ext,
    proj: &Bin1Proj2Level,
    z_blocks: &[[i64; BIN1_OUT]],
    eta_bin1: &[Q64Ext; BIN1_OUT],
    gamma_bin1: Q64Ext,
    tr: &mut Transcript,
) -> (FndsaStage3Proof, Vec<Q64Ext>) {
    let m_sig = n_sigs * FALCON_N;
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 2);
    let n_vars = log_n + 9;
    let s1_i16 = &w_i16[0..m_sig];
    let k_i16 = &w_i16[m_sig..2 * m_sig];
    let e_i16 = &w_i16[2 * m_sig..3 * m_sig];
    let sig_i16 = &w_i16[3 * m_sig..4 * m_sig];
    let a0_i16 = &w_i16[4 * m_sig..5 * m_sig];
    let a1_i16 = &w_i16[5 * m_sig..6 * m_sig];
    let a2_i16 = &w_i16[6 * m_sig..7 * m_sig];

    let eq_r2_coef: [Q64Ext; FALCON_N] = build_eq_table_q64_lsb(&r2_lsb[..9]).try_into().unwrap();
    let mut eq_r2_sig = build_eq_table_q64_lsb(&r2_lsb[9..]);
    let mut eq_rsig_g = build_eq_table_q64_lsb(alpha_rsig);
    for v in &mut eq_rsig_g {
        *v = v.mul(gamma_ring);
    }

    // Pre-scaled `ec2_d[t][j] = deltas[t] * eq_r2_coef[j]` (`32 KiB` L1D -> 0 `deltas` muls in inner loop!)
    let ec2_d: [[Q64Ext; FALCON_N]; 4] =
        std::array::from_fn(|t| std::array::from_fn(|j| deltas[t].mul(eq_r2_coef[j])));
    // Precompute tiny L1 LUTs for Round-0 register-resident branchless 3-mul `rg` (`< 1 KiB`!)
    let d0_p: [Q64Ext; 4] = std::array::from_fn(|k| deltas[0].scale_base(P_VALS[k] as u64));
    let d1_p: [Q64Ext; 8] = std::array::from_fn(|k| deltas[1].scale_base(P_VALS[k] as u64));
    let d2_p: [Q64Ext; 8] = std::array::from_fn(|k| deltas[2].scale_base(P_VALS[k] as u64));
    let d0_c2: [Q64Ext; 8] = std::array::from_fn(|d| deltas[0].scale_base((d * d) as u64));
    let d1_c2: [Q64Ext; 16] = std::array::from_fn(|d| deltas[1].scale_base((d * d) as u64));
    let d2_c2: [Q64Ext; 16] = std::array::from_fn(|d| deltas[2].scale_base((d * d) as u64));
    let d3_c2: [Q64Ext; 2] = [Q64Ext::ZERO, deltas[3].scale_base(4)];
    let sum_ec2_d3 = deltas[3];

    let mut bin1 = DeferredBin1K7::new(proj, m_sig, z_blocks, eta_bin1, gamma_bin1);
    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);
    let m_shift_q = Q64Ext::from_base(M_CONST_SHIFT);

    // =========================================================================
    // ROUND 0 (Zero `w_ring` table: exact `target_c` for `t=0`, 6 L1 IFMA NTTs for `t=2,3`!)
    // =========================================================================
    let half_sigs = n_sigs / 2;
    let nt0 = num_threads().min(half_sigs).max(1);
    let ch0 = half_sigs.div_ceil(nt0);
    let mut partials = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt0];

    {
        let eq_r2_s = eq_r2_sig.as_slice();
        let eq_rs_s = eq_rsig_g.as_slice();
        let h_ntt_s = h_ntt_ifma.as_slice();
        let tgt_s = targets.as_slice();
        let dense_ref = bin1.dense.as_ref();
        let ec2_ref = &eq_r2_coef;
        let d0p = &d0_p;
        let d1p = &d1_p;
        let d2p = &d2_p;
        let d0c = &d0_c2;
        let d1c = &d1_c2;
        let d2c = &d2_c2;
        let d3c = &d3_c2;

        par_scope(|scope| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let s_start = tid * ch0;
                let s_end = (s_start + ch0).min(half_sigs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut g0_acc = Q64ExtAcc::ZERO;
                    let mut g2_acc = Q64ExtAcc::ZERO;
                    let mut g3_acc = Q64ExtAcc::ZERO;
                    let mut p2_hat = [0u64; FALCON_N];
                    let mut p3_hat = [0u64; FALCON_N];
                    let mut prod = [0u64; FALCON_N];

                    let conv_dot = |h_hat: &[u64; FALCON_N],
                                    p_hat: &[u64; FALCON_N],
                                    prod: &mut [u64; FALCON_N]|
                     -> Q64Ext {
                        ntt_ifma.pointwise_mul_general(h_hat, p_hat, prod);
                        ntt_ifma.inverse_unscaled(prod);
                        let mut acc = Q64ExtAcc::ZERO;
                        for j in 0..FALCON_N {
                            acc.add_scaled_i64(eq_rcoef[j], ifma512_to_centered_i64(prod[j]));
                        }
                        acc.finalize()
                    };

                    for i in s_start..s_end {
                        let i2 = i + half_sigs;
                        let er0 = eq_r2_s[i];
                        let er1 = eq_r2_s[i2];
                        let der = er1.sub(er0);
                        let er2 = er1.add(der);
                        let er3 = er2.add(der);

                        let es0 = eq_rs_s[i];
                        let es1 = eq_rs_s[i2];
                        let des = es1.sub(es0);
                        let es2 = es1.add(des);
                        let es3 = es2.add(des);

                        let b0 = i * FALCON_N;
                        let b1 = i2 * FALCON_N;

                        let mut n0_i: i64 = 0;
                        let mut n2_i: i64 = 0;
                        let mut n3_i: i64 = 0;
                        let mut bud0_i: i64 = 0;
                        let mut bud1_i: i64 = 0;

                        let mut rg_p0 = Q64ExtAcc::ZERO;
                        let mut rg_p1 = Q64ExtAcc::ZERO;
                        let mut rg_c2 = Q64ExtAcc::ZERO;

                        let mut rl0 = Q64ExtAcc::ZERO;
                        let mut rl1 = Q64ExtAcc::ZERO;
                        let mut c0_dot = Q64ExtAcc::ZERO;
                        let tgt_i = &tgt_s[i];

                        for j in 0..FALCON_N {
                            let s1_0 = s1_i16[b0 + j] as i64;
                            let s1_1 = s1_i16[b1 + j] as i64;
                            let ds1 = s1_1 - s1_0;
                            let s1_2 = s1_1 + ds1;
                            let s1_3 = s1_2 + ds1;

                            let k0 = k_i16[b0 + j] as i64;
                            let k1 = k_i16[b1 + j] as i64;

                            let sg0 = sig_i16[b0 + j] as i64;
                            let sg1 = sig_i16[b1 + j] as i64;
                            let dsg = sg1 - sg0;
                            let sg2 = sg1 + dsg;
                            let sg3 = sg2 + dsg;

                            let x0 = a0_i16[b0 + j] as i64;
                            let x1 = a0_i16[b1 + j] as i64;
                            let dx = x1 - x0;

                            let y0 = a1_i16[b0 + j] as i64;
                            let y1 = a1_i16[b1 + j] as i64;
                            let dy = y1 - y0;

                            let z0 = a2_i16[b0 + j] as i64;
                            let z1 = a2_i16[b1 + j] as i64;
                            let dz = z1 - z0;

                            let m0 = x0 + 8 * y0 + 128 * z0 + (M_CONST_SHIFT as i64);
                            let m1 = x1 + 8 * y1 + 128 * z1 + (M_CONST_SHIFT as i64);
                            let dm = m1 - m0;
                            let m2 = m1 + dm;
                            let m3 = m2 + dm;

                            n0_i += s1_0 * s1_0 + m0 * m0;
                            n2_i += s1_2 * s1_2 + m2 * m2;
                            n3_i += s1_3 * s1_3 + m3 * m3;

                            bud0_i += z0;
                            bud1_i += z1;

                            let ec2 = ec2_ref[j];
                            let comb_p0 = d0p[P_IDX_LUT[(x0 + 8) as usize]]
                                .add(d1p[P_IDX_LUT[(y0 + 8) as usize]])
                                .add(d2p[P_IDX_LUT[(z0 + 8) as usize]]);
                            let comb_p1 = d0p[P_IDX_LUT[(x1 + 8) as usize]]
                                .add(d1p[P_IDX_LUT[(y1 + 8) as usize]])
                                .add(d2p[P_IDX_LUT[(z1 + 8) as usize]]);
                            let comb_c2 = d0c[dx.unsigned_abs() as usize]
                                .add(d1c[dy.unsigned_abs() as usize])
                                .add(d2c[dz.unsigned_abs() as usize])
                                .add(d3c[(sg0 != sg1) as usize]);
                            rg_p0.add_mul(ec2, comb_p0);
                            rg_p1.add_mul(ec2, comb_p1);
                            rg_c2.add_mul(ec2, comb_c2);

                            let ecr = eq_rcoef[j];
                            rl0.add_scaled_i64(ecr, s1_0 - FALCON_Q * k0);
                            rl1.add_scaled_i64(ecr, s1_1 - FALCON_Q * k1);
                            c0_dot.add_scaled_i64(ecr, tgt_i[j] as i64);

                            p2_hat[j] = ifma512_from_small_i64(sg2 * m2);
                            p3_hat[j] = ifma512_from_small_i64(sg3 * m3);
                        }

                        let dbud = bud1_i - bud0_i;
                        let mut bud2_i = bud1_i + dbud;
                        let mut bud3_i = bud2_i + dbud;
                        for j in 0..4 {
                            let e0 = e_i16[b0 + j] as i64;
                            let e1 = e_i16[b1 + j] as i64;
                            let de = e1 - e0;
                            let e2 = e1 + de;
                            let e3 = e2 + de;
                            n0_i += e0 * e0;
                            n2_i += e2 * e2;
                            n3_i += e3 * e3;
                        }
                        for j in 4..8 {
                            let e0 = e_i16[b0 + j] as i64;
                            let e1 = e_i16[b1 + j] as i64;
                            let de = e1 - e0;
                            let e2 = e1 + de;
                            let e3 = e2 + de;
                            bud0_i += e0 * e0;
                            bud2_i += e2 * e2;
                            bud3_i += e3 * e3;
                        }

                        let rp0 = rg_p0.finalize().add(sum_ec2_d3);
                        let rp1 = rg_p1.finalize().add(sum_ec2_d3);
                        let rc2 = rg_c2.finalize();
                        let two_c2 = rc2.add(rc2);
                        let rg0 = rp0;
                        let rg2 = rp1.add(rp1).sub(rp0).add(two_c2);
                        let rg3 = rp1
                            .scale_base(3)
                            .sub(rp0.add(rp0))
                            .add(two_c2.scale_base(3));

                        let comb0 = Q64Ext::from_base(q_from_i64(n0_i))
                            .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud0_i))))
                            .add(rg0);
                        let comb2 = Q64Ext::from_base(q_from_i64(n2_i))
                            .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud2_i))))
                            .add(rg2);
                        let comb3 = Q64Ext::from_base(q_from_i64(n3_i))
                            .add(gamma_bud.mul(Q64Ext::from_base(q_from_i64(bud3_i))))
                            .add(rg3);
                        g0_acc.add_mul(er0, comb0);
                        g2_acc.add_mul(er2, comb2);
                        g3_acc.add_mul(er3, comb3);

                        // Exact `t=0` ring identity: `es0 * rl0 + rb0 == es0 * <eq_rcoef, c_i>` (0 NTTs!)
                        g0_acc.add_mul(es0, c0_dot.finalize());

                        let rl0_v = rl0.finalize();
                        let rl1_v = rl1.finalize();
                        let drl = rl1_v.sub(rl0_v);
                        let rl2_v = rl1_v.add(drl);
                        let rl3_v = rl2_v.add(drl);
                        g2_acc.add_mul(es2, rl2_v);
                        g3_acc.add_mul(es3, rl3_v);

                        // Exact L1-resident IFMA NTT `rb2`, `rb3` (`0` full-size `w_ring` DRAM!)
                        ntt_ifma.forward(&mut p2_hat);
                        ntt_ifma.forward(&mut p3_hat);
                        let d_i_p2 = conv_dot(&h_ntt_s[i], &p2_hat, &mut prod);
                        let d_i2_p2 = conv_dot(&h_ntt_s[i2], &p2_hat, &mut prod);
                        let d_i_p3 = conv_dot(&h_ntt_s[i], &p3_hat, &mut prod);
                        let d_i2_p3 = conv_dot(&h_ntt_s[i2], &p3_hat, &mut prod);
                        let two_es1 = es1.add(es1);
                        let rb2 = two_es1.mul(d_i2_p2).sub(es0.mul(d_i_p2));
                        let rb3 = es1.scale_base(3).mul(d_i2_p3).sub(es0.add(es0).mul(d_i_p3));
                        g2_acc.add_assign(rb2);
                        g3_acc.add_assign(rb3);

                        if let Some(d_arr) = dense_ref {
                            let blks: [&[i16]; NUM_WIT_BLOCKS] =
                                [s1_i16, k_i16, e_i16, sig_i16, a0_i16, a1_i16, a2_i16];
                            for q in 0..NUM_WIT_BLOCKS {
                                let pq = &d_arr[q];
                                let wq = blks[q];
                                for j in 0..FALCON_N {
                                    let w0 = wq[b0 + j] as i64;
                                    let w1 = wq[b1 + j] as i64;
                                    let dw = w1 - w0;
                                    let w2 = w1 + dw;
                                    let w3 = w2 + dw;
                                    let p0 = pq[b0 + j];
                                    let p1 = pq[b1 + j];
                                    let dp = p1.sub(p0);
                                    let p2 = p1.add(dp);
                                    let p3 = p2.add(dp);
                                    g0_acc.add_scaled_i64(p0, w0);
                                    g2_acc.add_scaled_i64(p2, w2);
                                    g3_acc.add_scaled_i64(p3, w3);
                                }
                            }
                        }
                    }
                    *slot = (g0_acc, g2_acc, g3_acc);
                });
            }
        });
    }
    drop(targets);

    let mut g0_t = Q64ExtAcc::ZERO;
    let mut g2_t = Q64ExtAcc::ZERO;
    let mut g3_t = Q64ExtAcc::ZERO;
    for (a0, a2, a3) in partials {
        g0_t.add_assign(a0.finalize());
        g2_t.add_assign(a2.finalize());
        g3_t.add_assign(a3.finalize());
    }
    if bin1.dense.is_none() {
        let (b0, b2, b3) = bin1.deferred_round_evals();
        g0_t.add_assign(b0);
        g2_t.add_assign(b2);
        g3_t.add_assign(b3);
    }
    let g0 = g0_t.finalize();
    let g2 = g2_t.finalize();
    let g3 = g3_t.finalize();
    absorb_u64s(tr, b"pf_s3", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r0 = challenge_q64_ext(tr, b"pf_s3");
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r0);

    // Fold Round 0: ONLY fold tiny `eq_r2_sig`, `eq_rsig_g`, and `bin1` (ZERO `w_ring` fold!).
    fold_q64_in_place(&mut eq_r2_sig, r0);
    fold_q64_in_place(&mut eq_rsig_g, r0);
    if bin1.dense.is_none() {
        bin1.fold_deferred(r0, proj);
    } else if let Some(d_arr) = bin1.dense.as_mut() {
        for q in 0..NUM_WIT_BLOCKS {
            fold_q64_in_place(&mut d_arr[q], r0);
        }
    }

    // =========================================================================
    // ROUND 1: ALL 7 blocks directly from compact `i16` + L1-resident `wr0, wr1`!
    // =========================================================================
    let one_m_r0 = Q64Ext::ONE.sub(r0);
    let rho0 = alpha_rsig[log_n - 1];
    let c0_r0 = one_m_r0.mul(Q64Ext::ONE.sub(rho0));
    let c1_r0 = r0.mul(rho0);
    let k0_r1 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0);
    let k1_r1 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0);
    let mut e_rest1 = build_eq_table_q64_lsb(&alpha_rsig[..log_n - 1]);
    for v in &mut e_rest1 {
        *v = v.mul(gamma_ring);
    }

    let c_aa = one_m_r0.square();
    let c_ab_half = r0.mul(one_m_r0);
    let c_ab = c_ab_half.add(c_ab_half);
    let c_bb = r0.square();

    let mut sig_lut = [Q64Ext::ZERO; 4];
    let mut sg_dp = [Q64Ext::ZERO; 4];
    for s0 in 0..2 {
        let v0 = if s0 == 0 { -1i64 } else { 1i64 };
        for s1b in 0..2 {
            let v1 = if s1b == 0 { -1i64 } else { 1i64 };
            let k = (s0 << 1) | s1b;
            let sv = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
            sig_lut[k] = sv;
            sg_dp[k] = deltas[3].mul(sv.mul(sv));
        }
    }
    let mut a0_lut = [Q64Ext::ZERO; 64];
    let mut a0_dp = [Q64Ext::ZERO; 64];
    for d0 in 0..8 {
        let v0 = (d0 as i64) - 4;
        for d1 in 0..8 {
            let v1 = (d1 as i64) - 4;
            let k = (d0 << 3) | d1;
            let av = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
            a0_lut[k] = av;
            a0_dp[k] = deltas[0].mul(av.mul(av.add(Q64Ext::ONE)));
        }
    }
    let mut a16_lut = [Q64Ext::ZERO; 256];
    let mut a1_dp = [Q64Ext::ZERO; 256];
    let mut a2_dp = [Q64Ext::ZERO; 256];
    for d0 in 0..16 {
        let v0 = (d0 as i64) - 8;
        for d1 in 0..16 {
            let v1 = (d1 as i64) - 8;
            let k = (d0 << 4) | d1;
            let av = scale_q64_i64(one_m_r0, v0).add(scale_q64_i64(r0, v1));
            let pv = av.mul(av.add(Q64Ext::ONE));
            a16_lut[k] = av;
            a1_dp[k] = deltas[1].mul(pv);
            a2_dp[k] = deltas[2].mul(pv);
        }
    }
    let mut sg_dc2 = [Q64Ext::ZERO; 9];
    for iu in 0..3 {
        let du = (iu as i64 - 1) * 2;
        for iv in 0..3 {
            let dv = (iv as i64 - 1) * 2;
            let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
            sg_dc2[iu * 3 + iv] = deltas[3].mul(d.mul(d));
        }
    }
    let mut a0_dc2 = [Q64Ext::ZERO; 225];
    for iu in 0..15 {
        let du = (iu as i64) - 7;
        for iv in 0..15 {
            let dv = (iv as i64) - 7;
            let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
            a0_dc2[iu * 15 + iv] = deltas[0].mul(d.mul(d));
        }
    }
    let mut a1_dc2 = vec![Q64Ext::ZERO; 961];
    let mut a2_dc2 = vec![Q64Ext::ZERO; 961];
    for iu in 0..31 {
        let du = (iu as i64) - 15;
        for iv in 0..31 {
            let dv = (iv as i64) - 15;
            let d = scale_q64_i64(one_m_r0, du).add(scale_q64_i64(r0, dv));
            let d2 = d.mul(d);
            let idx = iu * 31 + iv;
            a1_dc2[idx] = deltas[1].mul(d2);
            a2_dc2[idx] = deltas[2].mul(d2);
        }
    }

    let q_sigs = n_sigs / 4;
    let nt1 = num_threads().min(q_sigs).max(1);
    let ch1 = q_sigs.div_ceil(nt1);
    let mut r1_parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt1];
    {
        let eq_r2_s = eq_r2_sig.as_slice();
        let eq_rs_s = eq_rsig_g.as_slice();
        let h_ntt_s = h_ntt_ifma.as_slice();
        let er1_s = e_rest1.as_slice();
        let k0_ref = &k0_r1;
        let k1_ref = &k1_r1;
        let dense_ref = bin1.dense.as_ref();
        let ec2_ref = &eq_r2_coef;
        let sg_dp_r = &sg_dp;
        let a0_dp_r = &a0_dp;
        let a1_dp_r = &a1_dp;
        let a2_dp_r = &a2_dp;
        let sg_c2_r = &sg_dc2;
        let a0_c2_r = &a0_dc2;
        let a1_c2_r = a1_dc2.as_slice();
        let a2_c2_r = a2_dc2.as_slice();
        let sg_l = &sig_lut;
        let a0_l = &a0_lut;
        let a16_l = &a16_lut;

        par_scope(|scope| {
            for (tid, slot) in r1_parts.iter_mut().enumerate() {
                let s_start = tid * ch1;
                let s_end = (s_start + ch1).min(q_sigs);
                if s_start >= s_end {
                    continue;
                }
                scope.spawn(move || {
                    let mut g0_acc = Q64ExtAcc::ZERO;
                    let mut g2_acc = Q64ExtAcc::ZERO;
                    let mut g3_acc = Q64ExtAcc::ZERO;
                    let mut wr0_buf = [Q64Ext::ZERO; FALCON_N];
                    let mut wr1_buf = [Q64Ext::ZERO; FALCON_N];

                    for i in s_start..s_end {
                        let i2 = i + q_sigs;
                        let er0 = eq_r2_s[i];
                        let er1 = eq_r2_s[i2];
                        let der = er1.sub(er0);
                        let er2 = er1.add(der);
                        let er3 = er2.add(der);

                        let es0 = eq_rs_s[i];
                        let es1 = eq_rs_s[i2];
                        let des = es1.sub(es0);
                        let es2 = es1.add(des);
                        let es3 = es2.add(des);

                        let b00 = i * FALCON_N;
                        let b01 = i2 * FALCON_N;
                        let b10 = (i + 2 * q_sigs) * FALCON_N;
                        let b11 = (i + 3 * q_sigs) * FALCON_N;

                        // Compute L1-resident `wr0, wr1` (`16 KiB`) on the fly via 50-bit IFMA!
                        compute_w_ring_pair_ifma512(
                            ntt_ifma,
                            &h_ntt_s[i],
                            &h_ntt_s[i + 2 * q_sigs],
                            k0_ref,
                            k1_ref,
                            er1_s[i],
                            &mut wr0_buf,
                        );
                        compute_w_ring_pair_ifma512(
                            ntt_ifma,
                            &h_ntt_s[i2],
                            &h_ntt_s[i + 3 * q_sigs],
                            k0_ref,
                            k1_ref,
                            er1_s[i2],
                            &mut wr1_buf,
                        );

                        // Pure `i64` accumulators for norm & budget (`0` `Q64Ext` muls in `j` loop!)
                        let mut naa = [0i64; 3]; // t = 0, 2, 3
                        let mut nab = [0i64; 3];
                        let mut nbb = [0i64; 3];
                        let mut ba0: i64 = 0;
                        let mut ba1: i64 = 0;
                        let mut bb0: i64 = 0;
                        let mut bb1: i64 = 0;

                        let mut rg_p0 = Q64ExtAcc::ZERO;
                        let mut rg_p1 = Q64ExtAcc::ZERO;
                        let mut rg_c2 = Q64ExtAcc::ZERO;

                        let mut rl_a0 = Q64ExtAcc::ZERO;
                        let mut rl_b0 = Q64ExtAcc::ZERO;
                        let mut rl_a1 = Q64ExtAcc::ZERO;
                        let mut rl_b1 = Q64ExtAcc::ZERO;

                        let mut rb_aa = [Q64ExtAcc::ZERO; 3]; // t = 0, 2, 3
                        let mut rb_ab = [Q64ExtAcc::ZERO; 3];
                        let mut rb_bb = [Q64ExtAcc::ZERO; 3];

                        for j in 0..FALCON_N {
                            let s00 = s1_i16[b00 + j] as i64;
                            let s01 = s1_i16[b01 + j] as i64;
                            let s10 = s1_i16[b10 + j] as i64;
                            let s11 = s1_i16[b11 + j] as i64;
                            let dsa = s01 - s00;
                            let sa2 = s01 + dsa;
                            let sa3 = sa2 + dsa;
                            let dsb = s11 - s10;
                            let sb2 = s11 + dsb;
                            let sb3 = sb2 + dsb;

                            let k00 = k_i16[b00 + j] as i64;
                            let k01 = k_i16[b01 + j] as i64;
                            let k10 = k_i16[b10 + j] as i64;
                            let k11 = k_i16[b11 + j] as i64;

                            let sg00 = sig_i16[b00 + j] as i64;
                            let sg01 = sig_i16[b01 + j] as i64;
                            let sg10 = sig_i16[b10 + j] as i64;
                            let sg11 = sig_i16[b11 + j] as i64;
                            let dsga = sg01 - sg00;
                            let sga2 = sg01 + dsga;
                            let sga3 = sga2 + dsga;
                            let dsgb = sg11 - sg10;
                            let sgb2 = sg11 + dsgb;
                            let sgb3 = sgb2 + dsgb;

                            let x00 = a0_i16[b00 + j] as i64;
                            let x01 = a0_i16[b01 + j] as i64;
                            let x10 = a0_i16[b10 + j] as i64;
                            let x11 = a0_i16[b11 + j] as i64;

                            let y00 = a1_i16[b00 + j] as i64;
                            let y01 = a1_i16[b01 + j] as i64;
                            let y10 = a1_i16[b10 + j] as i64;
                            let y11 = a1_i16[b11 + j] as i64;

                            let z00 = a2_i16[b00 + j] as i64;
                            let z01 = a2_i16[b01 + j] as i64;
                            let z10 = a2_i16[b10 + j] as i64;
                            let z11 = a2_i16[b11 + j] as i64;

                            let ma0 = x00 + 8 * y00 + 128 * z00 + (M_CONST_SHIFT as i64);
                            let ma1 = x01 + 8 * y01 + 128 * z01 + (M_CONST_SHIFT as i64);
                            let dma = ma1 - ma0;
                            let ma2 = ma1 + dma;
                            let ma3 = ma2 + dma;

                            let mb0 = x10 + 8 * y10 + 128 * z10 + (M_CONST_SHIFT as i64);
                            let mb1 = x11 + 8 * y11 + 128 * z11 + (M_CONST_SHIFT as i64);
                            let dmb = mb1 - mb0;
                            let mb2 = mb1 + dmb;
                            let mb3 = mb2 + dmb;

                            naa[0] += s00 * s00 + ma0 * ma0;
                            nab[0] += s00 * s10 + ma0 * mb0;
                            nbb[0] += s10 * s10 + mb0 * mb0;
                            naa[1] += sa2 * sa2 + ma2 * ma2;
                            nab[1] += sa2 * sb2 + ma2 * mb2;
                            nbb[1] += sb2 * sb2 + mb2 * mb2;
                            naa[2] += sa3 * sa3 + ma3 * ma3;
                            nab[2] += sa3 * sb3 + ma3 * mb3;
                            nbb[2] += sb3 * sb3 + mb3 * mb3;

                            ba0 += z00;
                            ba1 += z01;
                            bb0 += z10;
                            bb1 += z11;

                            // Branchless 3-mul `(p0, p1, c2)` range+sign via L1/L2 LUTs!
                            let ks0 = (((sg00 > 0) as usize) << 1) | ((sg10 > 0) as usize);
                            let ks1 = (((sg01 > 0) as usize) << 1) | ((sg11 > 0) as usize);
                            let kx0 = (((x00 + 4) as usize) << 3) | ((x10 + 4) as usize);
                            let kx1 = (((x01 + 4) as usize) << 3) | ((x11 + 4) as usize);
                            let ky0 = (((y00 + 8) as usize) << 4) | ((y10 + 8) as usize);
                            let ky1 = (((y01 + 8) as usize) << 4) | ((y11 + 8) as usize);
                            let kz0 = (((z00 + 8) as usize) << 4) | ((z10 + 8) as usize);
                            let kz1 = (((z01 + 8) as usize) << 4) | ((z11 + 8) as usize);

                            let ec2 = ec2_ref[j];
                            let comb_p0 = a0_dp_r[kx0]
                                .add(a1_dp_r[ky0])
                                .add(a2_dp_r[kz0])
                                .add(sg_dp_r[ks0]);
                            let comb_p1 = a0_dp_r[kx1]
                                .add(a1_dp_r[ky1])
                                .add(a2_dp_r[kz1])
                                .add(sg_dp_r[ks1]);
                            let comb_c2 = a0_c2_r
                                [((x01 - x00 + 7) * 15 + (x11 - x10 + 7)) as usize]
                                .add(a1_c2_r[((y01 - y00 + 15) * 31 + (y11 - y10 + 15)) as usize])
                                .add(a2_c2_r[((z01 - z00 + 15) * 31 + (z11 - z10 + 15)) as usize])
                                .add(
                                    sg_c2_r[((((sg01 - sg00) >> 1) + 1) * 3
                                        + (((sg11 - sg10) >> 1) + 1))
                                        as usize],
                                );
                            rg_p0.add_mul(ec2, comb_p0);
                            rg_p1.add_mul(ec2, comb_p1);
                            rg_c2.add_mul(ec2, comb_c2);

                            // Linear `rl` -> `t = 0, 1` with integer scaling!
                            let ecr = eq_rcoef[j];
                            rl_a0.add_scaled_i64(ecr, s00 - FALCON_Q * k00);
                            rl_b0.add_scaled_i64(ecr, s10 - FALCON_Q * k10);
                            rl_a1.add_scaled_i64(ecr, s01 - FALCON_Q * k01);
                            rl_b1.add_scaled_i64(ecr, s11 - FALCON_Q * k11);

                            // `rb`: `wr * ((1-r0)^2 sg_a*M_a + r0(1-r0)(sg_a*M_b + sg_b*M_a) + r0^2 sg_b*M_b)`
                            let wr0 = wr0_buf[j];
                            let wr1 = wr1_buf[j];
                            let dwr = wr1.sub(wr0);
                            let wr2 = wr1.add(dwr);
                            let wr3 = wr2.add(dwr);

                            rb_aa[0].add_scaled_i64(wr0, sg00 * ma0);
                            rb_ab[0].add_scaled_i64(wr0, sg00 * mb0 + sg10 * ma0);
                            rb_bb[0].add_scaled_i64(wr0, sg10 * mb0);

                            rb_aa[1].add_scaled_i64(wr2, sga2 * ma2);
                            rb_ab[1].add_scaled_i64(wr2, sga2 * mb2 + sgb2 * ma2);
                            rb_bb[1].add_scaled_i64(wr2, sgb2 * mb2);

                            rb_aa[2].add_scaled_i64(wr3, sga3 * ma3);
                            rb_ab[2].add_scaled_i64(wr3, sga3 * mb3 + sgb3 * ma3);
                            rb_bb[2].add_scaled_i64(wr3, sgb3 * mb3);
                        }

                        // Norm slack `e[0..4]` into `naa/nab/nbb`, budget slack `e[4..8]` into `eaa/eab/ebb`.
                        for j in 0..4 {
                            let e00 = e_i16[b00 + j] as i64;
                            let e01 = e_i16[b01 + j] as i64;
                            let e10 = e_i16[b10 + j] as i64;
                            let e11 = e_i16[b11 + j] as i64;
                            let dea = e01 - e00;
                            let ea2 = e01 + dea;
                            let ea3 = ea2 + dea;
                            let deb = e11 - e10;
                            let eb2 = e11 + deb;
                            let eb3 = eb2 + deb;
                            naa[0] += e00 * e00;
                            nab[0] += e00 * e10;
                            nbb[0] += e10 * e10;
                            naa[1] += ea2 * ea2;
                            nab[1] += ea2 * eb2;
                            nbb[1] += eb2 * eb2;
                            naa[2] += ea3 * ea3;
                            nab[2] += ea3 * eb3;
                            nbb[2] += eb3 * eb3;
                        }
                        let mut eaa = [0i64; 3];
                        let mut eab = [0i64; 3];
                        let mut ebb = [0i64; 3];
                        for j in 4..8 {
                            let e00 = e_i16[b00 + j] as i64;
                            let e01 = e_i16[b01 + j] as i64;
                            let e10 = e_i16[b10 + j] as i64;
                            let e11 = e_i16[b11 + j] as i64;
                            let dea = e01 - e00;
                            let ea2 = e01 + dea;
                            let ea3 = ea2 + dea;
                            let deb = e11 - e10;
                            let eb2 = e11 + deb;
                            let eb3 = eb2 + deb;
                            eaa[0] += e00 * e00;
                            eab[0] += e00 * e10;
                            ebb[0] += e10 * e10;
                            eaa[1] += ea2 * ea2;
                            eab[1] += ea2 * eb2;
                            ebb[1] += eb2 * eb2;
                            eaa[2] += ea3 * ea3;
                            eab[2] += ea3 * eb3;
                            ebb[2] += eb3 * eb3;
                        }

                        let dba = ba1 - ba0;
                        let ba_t = [ba0, ba1 + dba, ba1 + 2 * dba];
                        let dbb = bb1 - bb0;
                        let bb_t = [bb0, bb1 + dbb, bb1 + 2 * dbb];

                        let rp0 = rg_p0.finalize();
                        let rp1 = rg_p1.finalize();
                        let rc2 = rg_c2.finalize();
                        let two_c2 = rc2.add(rc2);
                        let rg_t = [
                            rp0,
                            rp1.add(rp1).sub(rp0).add(two_c2),
                            rp1.scale_base(3)
                                .sub(rp0.add(rp0))
                                .add(two_c2.scale_base(3)),
                        ];
                        let er_t = [er0, er2, er3];
                        let mut n_bud_rg = [Q64Ext::ZERO; 3];
                        for t in 0..3 {
                            let nv = scale_q64_i64(c_aa, naa[t])
                                .add(scale_q64_i64(c_ab, nab[t]))
                                .add(scale_q64_i64(c_bb, nbb[t]));
                            let bv = scale_q64_i64(one_m_r0, ba_t[t])
                                .add(scale_q64_i64(r0, bb_t[t]))
                                .add(scale_q64_i64(c_aa, eaa[t]))
                                .add(scale_q64_i64(c_ab, eab[t]))
                                .add(scale_q64_i64(c_bb, ebb[t]));
                            n_bud_rg[t] = nv.add(gamma_bud.mul(bv)).add(rg_t[t]);
                        }
                        g0_acc.add_mul(er_t[0], n_bud_rg[0]);
                        g2_acc.add_mul(er_t[1], n_bud_rg[1]);
                        g3_acc.add_mul(er_t[2], n_bud_rg[2]);

                        let rl0_v = one_m_r0.mul(rl_a0.finalize()).add(r0.mul(rl_b0.finalize()));
                        let rl1_v = one_m_r0.mul(rl_a1.finalize()).add(r0.mul(rl_b1.finalize()));
                        let drl = rl1_v.sub(rl0_v);
                        let rl2_v = rl1_v.add(drl);
                        let rl3_v = rl2_v.add(drl);
                        g0_acc.add_mul(es0, rl0_v);
                        g2_acc.add_mul(es2, rl2_v);
                        g3_acc.add_mul(es3, rl3_v);

                        g0_acc.add_assign(
                            c_aa.mul(rb_aa[0].finalize())
                                .add(c_ab_half.mul(rb_ab[0].finalize()))
                                .add(c_bb.mul(rb_bb[0].finalize())),
                        );
                        g2_acc.add_assign(
                            c_aa.mul(rb_aa[1].finalize())
                                .add(c_ab_half.mul(rb_ab[1].finalize()))
                                .add(c_bb.mul(rb_bb[1].finalize())),
                        );
                        g3_acc.add_assign(
                            c_aa.mul(rb_aa[2].finalize())
                                .add(c_ab_half.mul(rb_ab[2].finalize()))
                                .add(c_bb.mul(rb_bb[2].finalize())),
                        );

                        if let Some(d_arr) = dense_ref {
                            for j in 0..FALCON_N {
                                let idx0 = b00 + j;
                                let idx1 = b01 + j;
                                let ks0 = (((sig_i16[b00 + j] > 0) as usize) << 1)
                                    | ((sig_i16[b10 + j] > 0) as usize);
                                let ks1 = (((sig_i16[b01 + j] > 0) as usize) << 1)
                                    | ((sig_i16[b11 + j] > 0) as usize);
                                let kx0 = (((a0_i16[b00 + j] + 4) as usize) << 3)
                                    | ((a0_i16[b10 + j] + 4) as usize);
                                let kx1 = (((a0_i16[b01 + j] + 4) as usize) << 3)
                                    | ((a0_i16[b11 + j] + 4) as usize);
                                let ky0 = (((a1_i16[b00 + j] + 8) as usize) << 4)
                                    | ((a1_i16[b10 + j] + 8) as usize);
                                let ky1 = (((a1_i16[b01 + j] + 8) as usize) << 4)
                                    | ((a1_i16[b11 + j] + 8) as usize);
                                let kz0 = (((a2_i16[b00 + j] + 8) as usize) << 4)
                                    | ((a2_i16[b10 + j] + 8) as usize);
                                let kz1 = (((a2_i16[b01 + j] + 8) as usize) << 4)
                                    | ((a2_i16[b11 + j] + 8) as usize);
                                let fold0 = |arr: &[i16]| -> Q64Ext {
                                    scale_q64_i64(one_m_r0, arr[b00 + j] as i64)
                                        .add(scale_q64_i64(r0, arr[b10 + j] as i64))
                                };
                                let fold1 = |arr: &[i16]| -> Q64Ext {
                                    scale_q64_i64(one_m_r0, arr[b01 + j] as i64)
                                        .add(scale_q64_i64(r0, arr[b11 + j] as i64))
                                };
                                let ws0 = [
                                    fold0(s1_i16),
                                    fold0(k_i16),
                                    if j < 8 { fold0(e_i16) } else { Q64Ext::ZERO },
                                    sg_l[ks0],
                                    a0_l[kx0],
                                    a16_l[ky0],
                                    a16_l[kz0],
                                ];
                                let ws1 = [
                                    fold1(s1_i16),
                                    fold1(k_i16),
                                    if j < 8 { fold1(e_i16) } else { Q64Ext::ZERO },
                                    sg_l[ks1],
                                    a0_l[kx1],
                                    a16_l[ky1],
                                    a16_l[kz1],
                                ];
                                for q in 0..NUM_WIT_BLOCKS {
                                    let w0 = ws0[q];
                                    let w1 = ws1[q];
                                    let dw = w1.sub(w0);
                                    let w2 = w1.add(dw);
                                    let w3 = w2.add(dw);
                                    let p0 = d_arr[q][idx0];
                                    let p1 = d_arr[q][idx1];
                                    let dp = p1.sub(p0);
                                    let p2 = p1.add(dp);
                                    let p3 = p2.add(dp);
                                    g0_acc.add_mul(p0, w0);
                                    g2_acc.add_mul(p2, w2);
                                    g3_acc.add_mul(p3, w3);
                                }
                            }
                        }
                    }
                    *slot = (g0_acc, g2_acc, g3_acc);
                });
            }
        });
    }
    let mut g0_t = Q64ExtAcc::ZERO;
    let mut g2_t = Q64ExtAcc::ZERO;
    let mut g3_t = Q64ExtAcc::ZERO;
    for (a0, a2, a3) in r1_parts {
        g0_t.add_assign(a0.finalize());
        g2_t.add_assign(a2.finalize());
        g3_t.add_assign(a3.finalize());
    }
    if bin1.dense.is_none() {
        let (b0, b2, b3) = bin1.deferred_round_evals();
        g0_t.add_assign(b0);
        g2_t.add_assign(b2);
        g3_t.add_assign(b3);
    }
    let g0 = g0_t.finalize();
    let g2 = g2_t.finalize();
    let g3 = g3_t.finalize();
    absorb_u64s(tr, b"pf_s3", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r1 = challenge_q64_ext(tr, b"pf_s3");
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r1);

    // Fold `eq_r2_sig`, `eq_rsig_g`, and `bin1`, then build ONLY QUARTER-SIZE `w_ring^(2)` (`67 MB`!)
    // via 4-way 50-bit IFMA Shoup MAC and immediately `drop(h_ntt_ifma)` (`-134 MiB`) BEFORE
    // materializing the 6 quarter-size witness blocks!
    fold_q64_in_place(&mut eq_r2_sig, r1);
    fold_q64_in_place(&mut eq_rsig_g, r1);
    if bin1.dense.is_none() {
        bin1.fold_deferred(r1, proj);
    } else if let Some(d_arr) = bin1.dense.as_mut() {
        for q in 0..NUM_WIT_BLOCKS {
            fold_q64_in_place(&mut d_arr[q], r1);
        }
    }

    let one_m_r1 = Q64Ext::ONE.sub(r1);
    let q_m = q_sigs * FALCON_N;
    let mut w_ring = vec![Q64Ext::ZERO; q_m];
    {
        let rho1 = alpha_rsig[log_n - 2];
        let d0_r1 = one_m_r1.mul(Q64Ext::ONE.sub(rho1));
        let d1_r1 = r1.mul(rho1);
        let k00 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0.mul(d0_r1));
        let k01 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c0_r0.mul(d1_r1));
        let k10 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0.mul(d0_r1));
        let k11 = EqKernelIfma512::new(ntt_ifma, eq_rcoef, c1_r0.mul(d1_r1));
        let mut e_rest2 = build_eq_table_q64_lsb(&alpha_rsig[..log_n - 2]);
        for v in &mut e_rest2 {
            *v = v.mul(gamma_ring);
        }
        let nt = num_threads().min(q_sigs).max(1);
        let ch = q_sigs.div_ceil(nt);
        let h_ntt_s = h_ntt_ifma.as_slice();
        let er2_s = e_rest2.as_slice();
        let ks = [&k00, &k01, &k10, &k11];
        par_scope(|scope| {
            for (tid, dst_ch) in w_ring.chunks_mut(ch * FALCON_N).enumerate() {
                let start = tid * ch;
                let cnt = dst_ch.len() / FALCON_N;
                scope.spawn(move || {
                    for loc in 0..cnt {
                        let i = start + loc;
                        let dst: &mut [Q64Ext; FALCON_N] = (&mut dst_ch
                            [loc * FALCON_N..(loc + 1) * FALCON_N])
                            .try_into()
                            .unwrap();
                        compute_w_ring_quad_ifma512(
                            ntt_ifma,
                            [
                                &h_ntt_s[i],
                                &h_ntt_s[i + q_sigs],
                                &h_ntt_s[i + 2 * q_sigs],
                                &h_ntt_s[i + 3 * q_sigs],
                            ],
                            ks,
                            er2_s[i],
                            dst,
                        );
                    }
                });
            }
        });
    }
    drop(h_ntt_ifma);

    // Quarter-size materialization of ALL 7 blocks directly from `i16` (`0` muls for `sig,a0,a1,a2`!)
    let w00 = one_m_r0.mul(one_m_r1);
    let w01 = one_m_r0.mul(r1);
    let w10 = r0.mul(one_m_r1);
    let w11 = r0.mul(r1);

    let sg_a: [Q64Ext; 4] = std::array::from_fn(|k| one_m_r1.mul(sig_lut[k]));
    let sg_b: [Q64Ext; 4] = std::array::from_fn(|k| r1.mul(sig_lut[k]));
    let a0_a: [Q64Ext; 64] = std::array::from_fn(|k| one_m_r1.mul(a0_lut[k]));
    let a0_b: [Q64Ext; 64] = std::array::from_fn(|k| r1.mul(a0_lut[k]));
    let a16_a: [Q64Ext; 256] = std::array::from_fn(|k| one_m_r1.mul(a16_lut[k]));
    let a16_b: [Q64Ext; 256] = std::array::from_fn(|k| r1.mul(a16_lut[k]));

    let mut s1 = vec![Q64Ext::ZERO; q_m];
    let mut kv = vec![Q64Ext::ZERO; q_m];
    let mut sigv = vec![Q64Ext::ZERO; q_m];
    let mut a0v = vec![Q64Ext::ZERO; q_m];
    let mut a1v = vec![Q64Ext::ZERO; q_m];
    let mut a2v = vec![Q64Ext::ZERO; q_m];
    {
        let nt = num_threads().min(q_sigs).max(1);
        let ch = q_sigs.div_ceil(nt) * FALCON_N;
        let sga = &sg_a;
        let sgb = &sg_b;
        let a0a = &a0_a;
        let a0b = &a0_b;
        let a16a = &a16_a;
        let a16b = &a16_b;
        par_scope(|scope| {
            for (tid, (((((ds1, dk), dsg), da0), da1), da2)) in s1
                .chunks_mut(ch)
                .zip(kv.chunks_mut(ch))
                .zip(sigv.chunks_mut(ch))
                .zip(a0v.chunks_mut(ch))
                .zip(a1v.chunks_mut(ch))
                .zip(a2v.chunks_mut(ch))
                .enumerate()
            {
                let off = tid * ch;
                scope.spawn(move || {
                    // Split into 3 separate 10-stream passes so HW prefetchers & L1 dTLB don't thrash!
                    for loc in 0..ds1.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let mut a_s1 = Q64ExtAcc::ZERO;
                        a_s1.add_scaled_i64(w00, s1_i16[i00] as i64);
                        a_s1.add_scaled_i64(w01, s1_i16[i01] as i64);
                        a_s1.add_scaled_i64(w10, s1_i16[i10] as i64);
                        a_s1.add_scaled_i64(w11, s1_i16[i11] as i64);
                        ds1[loc] = a_s1.finalize();

                        let mut a_k = Q64ExtAcc::ZERO;
                        a_k.add_scaled_i64(w00, k_i16[i00] as i64);
                        a_k.add_scaled_i64(w01, k_i16[i01] as i64);
                        a_k.add_scaled_i64(w10, k_i16[i10] as i64);
                        a_k.add_scaled_i64(w11, k_i16[i11] as i64);
                        dk[loc] = a_k.finalize();
                    }
                    for loc in 0..dsg.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let ks0 =
                            (((sig_i16[i00] > 0) as usize) << 1) | ((sig_i16[i10] > 0) as usize);
                        let ks1 =
                            (((sig_i16[i01] > 0) as usize) << 1) | ((sig_i16[i11] > 0) as usize);
                        dsg[loc] = sga[ks0].add(sgb[ks1]);

                        let kx0 =
                            (((a0_i16[i00] + 4) as usize) << 3) | ((a0_i16[i10] + 4) as usize);
                        let kx1 =
                            (((a0_i16[i01] + 4) as usize) << 3) | ((a0_i16[i11] + 4) as usize);
                        da0[loc] = a0a[kx0].add(a0b[kx1]);
                    }
                    for loc in 0..da1.len() {
                        let i00 = off + loc;
                        let i01 = i00 + q_m;
                        let i10 = i00 + 2 * q_m;
                        let i11 = i00 + 3 * q_m;
                        let ky0 =
                            (((a1_i16[i00] + 8) as usize) << 4) | ((a1_i16[i10] + 8) as usize);
                        let ky1 =
                            (((a1_i16[i01] + 8) as usize) << 4) | ((a1_i16[i11] + 8) as usize);
                        da1[loc] = a16a[ky0].add(a16b[ky1]);

                        let kz0 =
                            (((a2_i16[i00] + 8) as usize) << 4) | ((a2_i16[i10] + 8) as usize);
                        let kz1 =
                            (((a2_i16[i01] + 8) as usize) << 4) | ((a2_i16[i11] + 8) as usize);
                        da2[loc] = a16a[kz0].add(a16b[kz1]);
                    }
                });
            }
        });
    }
    let mut ev_compact = vec![Q64Ext::ZERO; q_sigs * 8];
    for i in 0..q_sigs {
        let b00 = i * FALCON_N;
        let b01 = (i + q_sigs) * FALCON_N;
        let b10 = (i + 2 * q_sigs) * FALCON_N;
        let b11 = (i + 3 * q_sigs) * FALCON_N;
        for j in 0..8 {
            let mut ae = Q64ExtAcc::ZERO;
            ae.add_scaled_i64(w00, e_i16[b00 + j] as i64);
            ae.add_scaled_i64(w01, e_i16[b01 + j] as i64);
            ae.add_scaled_i64(w10, e_i16[b10 + j] as i64);
            ae.add_scaled_i64(w11, e_i16[b11 + j] as i64);
            ev_compact[i * 8 + j] = ae.finalize();
        }
    }

    // =========================================================================
    // ROUNDS 2 .. log_n - 1 (quarter-size and shrinking, linear `rl`/`bud` + fused AVX-512 folds!)
    // =========================================================================
    let mut cur_sigs = q_sigs;
    for _ in 2..log_n {
        let hs = cur_sigs / 2;
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
        {
            let eq_r2_s = eq_r2_sig.as_slice();
            let eq_rs_s = eq_rsig_g.as_slice();
            let wr_s = w_ring.as_slice();
            let s1_s = s1.as_slice();
            let k_s = kv.as_slice();
            let e_s = ev_compact.as_slice();
            let sg_s = sigv.as_slice();
            let a0_s = a0v.as_slice();
            let a1_s = a1v.as_slice();
            let a2_s = a2v.as_slice();
            let dense_ref = bin1.dense.as_ref();
            let ec2_d0 = &ec2_d[0];
            let ec2_d1 = &ec2_d[1];
            let ec2_d2 = &ec2_d[2];
            let ec2_d3 = &ec2_d[3];
            let avx_q64 = Avx512Q64Token::try_new();

            par_scope(|scope| {
                for (tid, slot) in parts.iter_mut().enumerate() {
                    let s_start = tid * ch;
                    let s_end = (s_start + ch).min(hs);
                    if s_start >= s_end {
                        continue;
                    }
                    scope.spawn(move || {
                        let mut g0_acc = Q64ExtAcc::ZERO;
                        let mut g2_acc = Q64ExtAcc::ZERO;
                        let mut g3_acc = Q64ExtAcc::ZERO;
                        for i in s_start..s_end {
                            let i2 = i + hs;
                            let er0 = eq_r2_s[i];
                            let er1 = eq_r2_s[i2];
                            let der = er1.sub(er0);
                            let er2 = er1.add(der);
                            let er3 = er2.add(der);

                            let es0 = eq_rs_s[i];
                            let es1 = eq_rs_s[i2];
                            let des = es1.sub(es0);
                            let es2 = es1.add(des);
                            let es3 = es2.add(des);

                            let b0 = i * FALCON_N;
                            let b1 = i2 * FALCON_N;
                            let (
                                mut n0_v,
                                mut n2_v,
                                mut n3_v,
                                b0_v,
                                b1_v,
                                rg0_v,
                                rg2_v,
                                rg3_v,
                                rl0_v,
                                rl1_v,
                                rb0_v,
                                rb2_v,
                                rb3_v,
                            ) = if let Some(avx_tok) = avx_q64 {
                                let p = avx_tok.fndsa_s3_round2p_pair(
                                    s1_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    s1_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    k_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    k_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    sg_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    sg_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    a0_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    a0_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    a1_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    a1_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    a2_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    a2_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    wr_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                    wr_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                    ec2_d0,
                                    ec2_d1,
                                    ec2_d2,
                                    ec2_d3,
                                    eq_rcoef,
                                );
                                (
                                    p.n0, p.n2, p.n3, p.bud0, p.bud1, p.rg0, p.rg2, p.rg3, p.rl0,
                                    p.rl1, p.rb0, p.rb2, p.rb3,
                                )
                            } else {
                                let mut n0 = Q64ExtAcc::ZERO;
                                let mut n2 = Q64ExtAcc::ZERO;
                                let mut n3 = Q64ExtAcc::ZERO;
                                let mut bud0 = Q64ExtAcc::ZERO;
                                let mut bud1 = Q64ExtAcc::ZERO;
                                let mut rg0 = Q64ExtAcc::ZERO;
                                let mut rg2 = Q64ExtAcc::ZERO;
                                let mut rg3 = Q64ExtAcc::ZERO;
                                let mut rl0 = Q64ExtAcc::ZERO;
                                let mut rl1 = Q64ExtAcc::ZERO;
                                let mut rb0 = Q64ExtAcc::ZERO;
                                let mut rb2 = Q64ExtAcc::ZERO;
                                let mut rb3 = Q64ExtAcc::ZERO;

                                for j in 0..FALCON_N {
                                    let u0 = s1_s[b0 + j];
                                    let u1 = s1_s[b1 + j];
                                    let du = u1.sub(u0);
                                    let u2 = u1.add(du);
                                    let u3 = u2.add(du);

                                    let k0 = k_s[b0 + j];
                                    let k1 = k_s[b1 + j];

                                    let sg0 = sg_s[b0 + j];
                                    let sg1 = sg_s[b1 + j];
                                    let dsg = sg1.sub(sg0);
                                    let sg2 = sg1.add(dsg);
                                    let sg3 = sg2.add(dsg);

                                    let x0 = a0_s[b0 + j];
                                    let x1 = a0_s[b1 + j];
                                    let dx = x1.sub(x0);
                                    let x2 = x1.add(dx);
                                    let x3 = x2.add(dx);

                                    let y0 = a1_s[b0 + j];
                                    let y1 = a1_s[b1 + j];
                                    let dy = y1.sub(y0);
                                    let y2 = y1.add(dy);
                                    let y3 = y2.add(dy);

                                    let z0 = a2_s[b0 + j];
                                    let z1 = a2_s[b1 + j];
                                    let dz = z1.sub(z0);
                                    let z2 = z1.add(dz);
                                    let z3 = z2.add(dz);

                                    let m0 = x0
                                        .add(y0.scale_base(8))
                                        .add(z0.scale_base(128))
                                        .add(m_shift_q);
                                    let m1 = x1
                                        .add(y1.scale_base(8))
                                        .add(z1.scale_base(128))
                                        .add(m_shift_q);
                                    let dm = m1.sub(m0);
                                    let m2 = m1.add(dm);
                                    let m3 = m2.add(dm);

                                    n0.add_assign(u0.square());
                                    n0.add_assign(m0.square());
                                    n2.add_assign(u2.square());
                                    n2.add_assign(m2.square());
                                    n3.add_assign(u3.square());
                                    n3.add_assign(m3.square());

                                    bud0.add_assign(z0);
                                    bud1.add_assign(z1);

                                    let d0 = ec2_d0[j];
                                    let d1 = ec2_d1[j];
                                    let d2 = ec2_d2[j];
                                    let d3 = ec2_d3[j];
                                    rg0.add_mul(d0, x0.square().add(x0));
                                    rg0.add_mul(d1, y0.square().add(y0));
                                    rg0.add_mul(d2, z0.square().add(z0));
                                    rg0.add_mul(d3, sg0.square());

                                    rg2.add_mul(d0, x2.square().add(x2));
                                    rg2.add_mul(d1, y2.square().add(y2));
                                    rg2.add_mul(d2, z2.square().add(z2));
                                    rg2.add_mul(d3, sg2.square());

                                    rg3.add_mul(d0, x3.square().add(x3));
                                    rg3.add_mul(d1, y3.square().add(y3));
                                    rg3.add_mul(d2, z3.square().add(z3));
                                    rg3.add_mul(d3, sg3.square());

                                    let ecr = eq_rcoef[j];
                                    rl0.add_mul(ecr, u0.sub(k0.scale_base(FALCON_Q as u64)));
                                    rl1.add_mul(ecr, u1.sub(k1.scale_base(FALCON_Q as u64)));

                                    let wr0 = wr_s[b0 + j];
                                    let wr1 = wr_s[b1 + j];
                                    let dwr = wr1.sub(wr0);
                                    let wr2 = wr1.add(dwr);
                                    let wr3 = wr2.add(dwr);
                                    rb0.add_mul(wr0, sg0.mul(m0));
                                    rb2.add_mul(wr2, sg2.mul(m2));
                                    rb3.add_mul(wr3, sg3.mul(m3));
                                }
                                (
                                    n0.finalize(),
                                    n2.finalize(),
                                    n3.finalize(),
                                    bud0.finalize(),
                                    bud1.finalize(),
                                    rg0.finalize(),
                                    rg2.finalize(),
                                    rg3.finalize(),
                                    rl0.finalize(),
                                    rl1.finalize(),
                                    rb0.finalize(),
                                    rb2.finalize(),
                                    rb3.finalize(),
                                )
                            };

                            let db = b1_v.sub(b0_v);
                            let mut bud0_f = b0_v;
                            let mut bud2_f = b1_v.add(db);
                            let mut bud3_f = bud2_f.add(db);

                            let eb0 = i * 8;
                            let eb1 = i2 * 8;
                            for j in 0..4 {
                                let e0 = e_s[eb0 + j];
                                let e1 = e_s[eb1 + j];
                                let de = e1.sub(e0);
                                let e2 = e1.add(de);
                                let e3 = e2.add(de);
                                n0_v = n0_v.add(e0.square());
                                n2_v = n2_v.add(e2.square());
                                n3_v = n3_v.add(e3.square());
                            }
                            for j in 4..8 {
                                let e0 = e_s[eb0 + j];
                                let e1 = e_s[eb1 + j];
                                let de = e1.sub(e0);
                                let e2 = e1.add(de);
                                let e3 = e2.add(de);
                                bud0_f = bud0_f.add(e0.square());
                                bud2_f = bud2_f.add(e2.square());
                                bud3_f = bud3_f.add(e3.square());
                            }

                            g0_acc.add_mul(er0, n0_v.add(gamma_bud.mul(bud0_f)).add(rg0_v));
                            g2_acc.add_mul(er2, n2_v.add(gamma_bud.mul(bud2_f)).add(rg2_v));
                            g3_acc.add_mul(er3, n3_v.add(gamma_bud.mul(bud3_f)).add(rg3_v));

                            let drl = rl1_v.sub(rl0_v);
                            let rl2_v = rl1_v.add(drl);
                            let rl3_v = rl2_v.add(drl);
                            g0_acc.add_mul(es0, rl0_v);
                            g2_acc.add_mul(es2, rl2_v);
                            g3_acc.add_mul(es3, rl3_v);

                            g0_acc.add_assign(rb0_v);
                            g2_acc.add_assign(rb2_v);
                            g3_acc.add_assign(rb3_v);

                            if let Some(d_arr) = dense_ref {
                                for j in 0..FALCON_N {
                                    let idx0 = b0 + j;
                                    let idx1 = b1 + j;
                                    let ws0 = [
                                        s1_s[idx0],
                                        k_s[idx0],
                                        if j < 8 { e_s[eb0 + j] } else { Q64Ext::ZERO },
                                        sg_s[idx0],
                                        a0_s[idx0],
                                        a1_s[idx0],
                                        a2_s[idx0],
                                    ];
                                    let ws1 = [
                                        s1_s[idx1],
                                        k_s[idx1],
                                        if j < 8 { e_s[eb1 + j] } else { Q64Ext::ZERO },
                                        sg_s[idx1],
                                        a0_s[idx1],
                                        a1_s[idx1],
                                        a2_s[idx1],
                                    ];
                                    for q in 0..NUM_WIT_BLOCKS {
                                        let w0 = ws0[q];
                                        let w1 = ws1[q];
                                        let dw = w1.sub(w0);
                                        let w2 = w1.add(dw);
                                        let w3 = w2.add(dw);
                                        let p0 = d_arr[q][idx0];
                                        let p1 = d_arr[q][idx1];
                                        let dp = p1.sub(p0);
                                        let p2 = p1.add(dp);
                                        let p3 = p2.add(dp);
                                        g0_acc.add_mul(p0, w0);
                                        g2_acc.add_mul(p2, w2);
                                        g3_acc.add_mul(p3, w3);
                                    }
                                }
                            }
                        }
                        *slot = (g0_acc, g2_acc, g3_acc);
                    });
                }
            });
        }
        let mut g0_t = Q64ExtAcc::ZERO;
        let mut g2_t = Q64ExtAcc::ZERO;
        let mut g3_t = Q64ExtAcc::ZERO;
        for (a0, a2, a3) in parts {
            g0_t.add_assign(a0.finalize());
            g2_t.add_assign(a2.finalize());
            g3_t.add_assign(a3.finalize());
        }
        if bin1.dense.is_none() {
            let (b0, b2, b3) = bin1.deferred_round_evals();
            g0_t.add_assign(b0);
            g2_t.add_assign(b2);
            g3_t.add_assign(b3);
        }
        let g0 = g0_t.finalize();
        let g2 = g2_t.finalize();
        let g3 = g3_t.finalize();
        absorb_u64s(tr, b"pf_s3", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s3");
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        fold_multi_q64_in_place(
            &mut [
                &mut s1,
                &mut kv,
                &mut sigv,
                &mut a0v,
                &mut a1v,
                &mut a2v,
                &mut w_ring,
            ],
            r,
        );
        fold_q64_in_place(&mut ev_compact, r);
        fold_q64_in_place(&mut eq_r2_sig, r);
        fold_q64_in_place(&mut eq_rsig_g, r);
        if bin1.dense.is_none() {
            bin1.fold_deferred(r, proj);
        } else if let Some(d_arr) = bin1.dense.as_mut() {
            for q in 0..NUM_WIT_BLOCKS {
                fold_q64_in_place(&mut d_arr[q], r);
            }
        }
        cur_sigs = hs;
    }

    // =========================================================================
    // LAST 9 ROUNDS (Coefficient folding: 512 -> 1, L1-resident)
    // =========================================================================
    debug_assert_eq!(cur_sigs, 1);
    debug_assert_eq!(ev_compact.len(), 8);
    let mut ev = vec![Q64Ext::ZERO; FALCON_N];
    ev[..8].copy_from_slice(&ev_compact);

    let er_final = eq_r2_sig[0];
    let es_final = eq_rsig_g[0];
    let mut ec_r2: Vec<Q64Ext> = eq_r2_coef.to_vec();
    let mut ec_ring: Vec<Q64Ext> = eq_rcoef.to_vec();
    let mut mu_e: Vec<Q64Ext> = vec![Q64Ext::ZERO; FALCON_N];
    for j in 0..4 {
        mu_e[j] = Q64Ext::ONE;
    }
    for j in 4..8 {
        mu_e[j] = gamma_bud;
    }
    let mut pt_cur = bin1
        .dense
        .expect("DeferredBin1K7 must materialize dense tables before 512-elem rounds");

    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut n0 = Q64ExtAcc::ZERO;
        let mut n2 = Q64ExtAcc::ZERO;
        let mut n3 = Q64ExtAcc::ZERO;
        let mut rg0 = Q64ExtAcc::ZERO;
        let mut rg2 = Q64ExtAcc::ZERO;
        let mut rg3 = Q64ExtAcc::ZERO;
        let mut rl0 = Q64ExtAcc::ZERO;
        let mut rl2 = Q64ExtAcc::ZERO;
        let mut rl3 = Q64ExtAcc::ZERO;
        let mut rb0 = Q64ExtAcc::ZERO;
        let mut rb2 = Q64ExtAcc::ZERO;
        let mut rb3 = Q64ExtAcc::ZERO;
        let mut b0_acc = Q64ExtAcc::ZERO;
        let mut b2_acc = Q64ExtAcc::ZERO;
        let mut b3_acc = Q64ExtAcc::ZERO;

        for j in 0..half {
            let j2 = j + half;
            let u0 = s1[j];
            let u1 = s1[j2];
            let du = u1.sub(u0);
            let u2 = u1.add(du);
            let u3 = u2.add(du);

            let k0 = kv[j];
            let k1 = kv[j2];
            let dk = k1.sub(k0);
            let k2 = k1.add(dk);
            let k3 = k2.add(dk);

            let e0 = ev[j];
            let e1 = ev[j2];
            let de = e1.sub(e0);
            let e2 = e1.add(de);
            let e3 = e2.add(de);

            let sg0 = sigv[j];
            let sg1 = sigv[j2];
            let dsg = sg1.sub(sg0);
            let sg2 = sg1.add(dsg);
            let sg3 = sg2.add(dsg);

            let x0 = a0v[j];
            let x1 = a0v[j2];
            let dx = x1.sub(x0);
            let x2 = x1.add(dx);
            let x3 = x2.add(dx);

            let y0 = a1v[j];
            let y1 = a1v[j2];
            let dy = y1.sub(y0);
            let y2 = y1.add(dy);
            let y3 = y2.add(dy);

            let z0 = a2v[j];
            let z1 = a2v[j2];
            let dz = z1.sub(z0);
            let z2 = z1.add(dz);
            let z3 = z2.add(dz);

            let m0 = x0
                .add(y0.scale_base(8))
                .add(z0.scale_base(128))
                .add(m_shift_q);
            let m1 = x1
                .add(y1.scale_base(8))
                .add(z1.scale_base(128))
                .add(m_shift_q);
            let dm = m1.sub(m0);
            let m2 = m1.add(dm);
            let m3 = m2.add(dm);

            let mu0 = mu_e[j];
            let mu1 = mu_e[j2];
            let dmu = mu1.sub(mu0);
            let mu2 = mu1.add(dmu);
            let mu3 = mu2.add(dmu);

            n0.add_mul(u0, u0);
            n0.add_mul(m0, m0);
            n0.add_mul(gamma_bud, z0);
            n0.add_mul(mu0, e0.mul(e0));

            n2.add_mul(u2, u2);
            n2.add_mul(m2, m2);
            n2.add_mul(gamma_bud, z2);
            n2.add_mul(mu2, e2.mul(e2));

            n3.add_mul(u3, u3);
            n3.add_mul(m3, m3);
            n3.add_mul(gamma_bud, z3);
            n3.add_mul(mu3, e3.mul(e3));

            let ec0 = ec_r2[j];
            let ec1 = ec_r2[j2];
            let dec = ec1.sub(ec0);
            let ec2 = ec1.add(dec);
            let ec3 = ec2.add(dec);
            let p_t0 = deltas[0]
                .mul(x0.mul(x0.add(Q64Ext::ONE)))
                .add(deltas[1].mul(y0.mul(y0.add(Q64Ext::ONE))))
                .add(deltas[2].mul(z0.mul(z0.add(Q64Ext::ONE))))
                .add(deltas[3].mul(sg0.mul(sg0)));
            let p_t2 = deltas[0]
                .mul(x2.mul(x2.add(Q64Ext::ONE)))
                .add(deltas[1].mul(y2.mul(y2.add(Q64Ext::ONE))))
                .add(deltas[2].mul(z2.mul(z2.add(Q64Ext::ONE))))
                .add(deltas[3].mul(sg2.mul(sg2)));
            let p_t3 = deltas[0]
                .mul(x3.mul(x3.add(Q64Ext::ONE)))
                .add(deltas[1].mul(y3.mul(y3.add(Q64Ext::ONE))))
                .add(deltas[2].mul(z3.mul(z3.add(Q64Ext::ONE))))
                .add(deltas[3].mul(sg3.mul(sg3)));
            rg0.add_mul(ec0, p_t0);
            rg2.add_mul(ec2, p_t2);
            rg3.add_mul(ec3, p_t3);

            let cr0 = ec_ring[j];
            let cr1 = ec_ring[j2];
            let dcr = cr1.sub(cr0);
            let cr2 = cr1.add(dcr);
            let cr3 = cr2.add(dcr);
            rl0.add_mul(cr0, u0.sub(k0.scale_base(FALCON_Q as u64)));
            rl2.add_mul(cr2, u2.sub(k2.scale_base(FALCON_Q as u64)));
            rl3.add_mul(cr3, u3.sub(k3.scale_base(FALCON_Q as u64)));

            let wr0 = w_ring[j];
            let wr1 = w_ring[j2];
            let dwr = wr1.sub(wr0);
            let wr2 = wr1.add(dwr);
            let wr3 = wr2.add(dwr);
            rb0.add_mul(wr0, sg0.mul(m0));
            rb2.add_mul(wr2, sg2.mul(m2));
            rb3.add_mul(wr3, sg3.mul(m3));

            let w0s = [u0, k0, e0, sg0, x0, y0, z0];
            let w2s = [u2, k2, e2, sg2, x2, y2, z2];
            let w3s = [u3, k3, e3, sg3, x3, y3, z3];
            for q in 0..NUM_WIT_BLOCKS {
                let p0 = pt_cur[q][j];
                let p1 = pt_cur[q][j2];
                let dp = p1.sub(p0);
                let p2 = p1.add(dp);
                let p3 = p2.add(dp);
                b0_acc.add_mul(p0, w0s[q]);
                b2_acc.add_mul(p2, w2s[q]);
                b3_acc.add_mul(p3, w3s[q]);
            }
        }

        let g0 = er_final
            .mul(n0.finalize().add(rg0.finalize()))
            .add(es_final.mul(rl0.finalize()))
            .add(rb0.finalize())
            .add(b0_acc.finalize());
        let g2 = er_final
            .mul(n2.finalize().add(rg2.finalize()))
            .add(es_final.mul(rl2.finalize()))
            .add(rb2.finalize())
            .add(b2_acc.finalize());
        let g3 = er_final
            .mul(n3.finalize().add(rg3.finalize()))
            .add(es_final.mul(rl3.finalize()))
            .add(rb3.finalize())
            .add(b3_acc.finalize());

        absorb_u64s(tr, b"pf_s3", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, b"pf_s3");
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        fold_q64_in_place(&mut s1, r);
        fold_q64_in_place(&mut kv, r);
        fold_q64_in_place(&mut ev, r);
        fold_q64_in_place(&mut sigv, r);
        fold_q64_in_place(&mut a0v, r);
        fold_q64_in_place(&mut a1v, r);
        fold_q64_in_place(&mut a2v, r);
        fold_q64_in_place(&mut w_ring, r);
        fold_q64_in_place(&mut ec_r2, r);
        fold_q64_in_place(&mut ec_ring, r);
        fold_q64_in_place(&mut mu_e, r);
        for q in 0..NUM_WIT_BLOCKS {
            fold_q64_in_place(&mut pt_cur[q], r);
        }
        cur_len = half;
    }

    let mut r3_lsb = ch_msb;
    r3_lsb.reverse();
    let proof = FndsaStage3Proof {
        rounds,
        finals: [s1[0], kv[0], ev[0], sigv[0], a0v[0], a1v[0], a2v[0]],
    };
    (proof, r3_lsb)
}

/// Full `Peregrine-FNDSA` aggregator proving the exact FN-DSA v1.2 compressed-encoding statement
/// (Aerie parity) over `F_{q^2}` + `kestrel-pcs`.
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

    pub fn setup(
        seed: &[u8; 32],
        n_sigs: usize,
        profile: KestrelProfile,
        tail_mode: TailMode,
    ) -> Self {
        assert!(
            n_sigs.is_power_of_two() && (4..=(1usize << 25)).contains(&n_sigs),
            "PeregrineFndsa requires power-of-two n_sigs in 4..=2^25"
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
            let bitmask = vec![true; self.n_sigs];
            let m_sig = self.n_sigs * FALCON_N;
            let m_active = NUM_WIT_BLOCKS * m_sig;
            let m_padded = 8 * m_sig;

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
                        "peregrine-fndsa: malformed canonical PK or signature bytes",
                    ));
                }
            }
            prof.prep_decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

            // 2. Hash verifying keys (`hpk = SHAKE256(pk, 64)`) + derive distinct FN-DSA targets.
            let t_h2p = Instant::now();
            let hpks = hash_verifying_keys_batch(pks);
            let targets = hash_to_point_fndsa_batch(&hpks, &salts, messages);
            prof.prep_h2p_ms = t_h2p.elapsed().as_secs_f64() * 1e3;

            // 3. Bind full FN-DSA public statement into transcript (reusing `hpks`).
            let t_stmt = Instant::now();
            let mut tr = Transcript::new(b"peregrine_fndsa_full_v2");
            tr.absorb_bytes(b"pf_params_digest", &self.params_digest());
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

            // 5. Fused native verify + `s1` + `k` + 4-sq norm/budget slacks + `(sigma, a0, a1, a2)`.
            let t_wit = Instant::now();
            let mut w = vec![0i16; m_active];
            {
                let (s1_all, rest) = w.split_at_mut(m_sig);
                let (k_all, rest) = rest.split_at_mut(m_sig);
                let (e_all, rest) = rest.split_at_mut(m_sig);
                let (sg_all, rest) = rest.split_at_mut(m_sig);
                let (a0_all, rest) = rest.split_at_mut(m_sig);
                let (a1_all, a2_all) = rest.split_at_mut(m_sig);

                let nt = num_threads().min(self.n_sigs).max(1);
                let ch = self.n_sigs.div_ceil(nt);
                let mut errs = vec![false; nt];
                let ntt = &self.ntt_ifma512;
                let h_ref = &h_ntt_ifma;
                let s2_ref = &s2_polys;
                let tgt_ref = &targets;

                par_scope(|scope| {
                    for (tid, (((((((s1_c, k_c), e_c), sg_c), a0_c), a1_c), a2_c), err_slot)) in
                        s1_all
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
                                    ntt,
                                    &h_ref[i],
                                    &s2_ref[i],
                                    &tgt_ref[i],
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
                                    &s2_ref[i],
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
            }
            drop(s2_polys);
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

            // 8. Stage 1 (`basis16_product` on `a1, a2`).
            let tau = challenge_q64_ext_vec(&mut tr, b"pf_tau", self.log_n + 9);
            let gamma_s1 = challenge_q64_ext(&mut tr, b"pf_gs1");
            let t_s1 = Instant::now();
            let (stage1, r1_lsb) = prove_stage1_basis16(
                self.n_sigs,
                &w[5 * m_sig..6 * m_sig],
                &w[6 * m_sig..7 * m_sig],
                &tau,
                gamma_s1,
                &mut tr,
            );
            prof.stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;
            absorb_u64s(
                &mut tr,
                b"pf_s1_fin",
                &[
                    stage1.v_a1_lo.c0,
                    stage1.v_a1_lo.c1,
                    stage1.v_a1_hi.c0,
                    stage1.v_a1_hi.c1,
                    stage1.v_a2_lo.c0,
                    stage1.v_a2_lo.c1,
                    stage1.v_a2_hi.c0,
                    stage1.v_a2_hi.c1,
                ],
            );

            // 9. Stage 2 (`range_leaf` deg-5 on `P_{a0}, P_{a1}, P_{a2}`).
            let g2_vec = challenge_q64_ext_vec(&mut tr, b"pf_gs2", 5);
            let g2: [Q64Ext; 5] = g2_vec.try_into().unwrap();
            let init_s2 = g2[1]
                .mul(stage1.v_a1_lo)
                .add(g2[2].mul(stage1.v_a1_hi))
                .add(g2[3].mul(stage1.v_a2_lo))
                .add(g2[4].mul(stage1.v_a2_hi));
            let t_s2 = Instant::now();
            let (stage2, r2_lsb) = prove_stage2_range_leaf(
                self.n_sigs,
                &w[4 * m_sig..5 * m_sig],
                &w[5 * m_sig..6 * m_sig],
                &w[6 * m_sig..7 * m_sig],
                &r1_lsb,
                &g2,
                init_s2,
                &mut tr,
            );
            prof.stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
            absorb_u64s(
                &mut tr,
                b"pf_s2_fin",
                &[
                    stage2.v_p0.c0,
                    stage2.v_p0.c1,
                    stage2.v_p1.c0,
                    stage2.v_p1.c1,
                    stage2.v_p2.c0,
                    stage2.v_p2.c1,
                ],
            );

            // 10. Stage 3 challenges + unified deg-3 with ZERO full-size `w_ring` materialization!
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"pf_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"pf_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"pf_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let d_vec = challenge_q64_ext_vec(&mut tr, b"pf_deltas", 4);
            let deltas: [Q64Ext; 4] = d_vec.try_into().unwrap();
            let gamma_bud = challenge_q64_ext(&mut tr, b"pf_gbud");
            let gamma_ring = challenge_q64_ext(&mut tr, b"pf_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"pf_gbin1");

            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            prof.h_tilde_ms = 0.0;

            let t_s3 = Instant::now();
            let (stage3, r3_lsb) = prove_stage3_unified_k7(
                self.n_sigs,
                &w,
                &self.ntt_ifma512,
                h_ntt_ifma,
                targets,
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
            prof.piop_sc_ms = t_s3.elapsed().as_secs_f64() * 1e3;

            // 11. Fold 7 block evaluations into ONE Kestrel PCS opening (`8 * m_sig`, block 7 = 0).
            let t_op = Instant::now();
            let mut fin_u64 = [0u64; NUM_WIT_BLOCKS * 2];
            for q in 0..NUM_WIT_BLOCKS {
                fin_u64[2 * q] = stage3.finals[q].c0;
                fin_u64[2 * q + 1] = stage3.finals[q].c1;
            }
            absorb_u64s(&mut tr, b"pf_s3_fin", &fin_u64);
            let r_oct = challenge_q64_ext_vec(&mut tr, b"pf_roct", 3);
            let eq_oct = build_eq_table_q64_lsb(&r_oct);
            let mut claim_w = Q64ExtAcc::ZERO;
            for q in 0..NUM_WIT_BLOCKS {
                claim_w.add_mul(eq_oct[q], stage3.finals[q]);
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

            // 12. Canonical wire serialization (INCLUDED in total prover time!).
            let t_enc = Instant::now();
            let proof = FndsaFullProof {
                salts,
                comm_w: st_w.commitment,
                bin1_nonce: proj.nonce,
                y0,
                stage1,
                stage2,
                stage3,
                pcs_proof,
            };
            let bytes = proof.to_bytes();
            prof.encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
            prof.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

            Ok((bytes, prof))
        })
    }

    /// End-to-end `Peregrine-FNDSA` verifier from raw canonical FN-DSA-512 bytes + serialized
    /// proof bytes (using zero-allocation streamed `HashToPoint` contraction).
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

            // 1. Canonical wire deserialization (INCLUDED in total verifier time!).
            let t_dec = Instant::now();
            let proof =
                FndsaFullProof::from_bytes(proof_bytes, self.n_sigs, &self.pcs).map_err(|_| {
                    VerifyError::VerificationFailed("peregrine-fndsa: proof wire decode failed")
                })?;
            if proof.y0.len() != BIN1_OUT
                || proof.stage1.rounds.len() != self.log_n + 9
                || proof.stage2.rounds.len() != self.log_n + 9
                || proof.stage3.rounds.len() != self.log_n + 9
                || !check_stage1_canon(&proof.stage1)
                || !check_stage2_canon(&proof.stage2)
                || !check_stage3_canon(&proof.stage3)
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
            prof.h2p_ms = t_hpk.elapsed().as_secs_f64() * 1e3;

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
            );
            proof.comm_w.root.absorb_into(b"comm_w", &mut tr);
            prof.stmt_hash_ms = t_stmt.elapsed().as_secs_f64() * 1e3;

            // 4. Bin1^(2) + Stages 1, 2 round verification.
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

            // Stage 1 verify
            let tau = challenge_q64_ext_vec(&mut tr, b"pf_tau", self.log_n + 9);
            let gamma_s1 = challenge_q64_ext(&mut tr, b"pf_gs1");
            let (mut r1_lsb, fin_s1) =
                verify_deg3_rounds_q64(&proof.stage1.rounds, Q64Ext::ZERO, &mut tr, b"pf_s1");
            r1_lsb.reverse();
            let eq_tau_r1 = eval_eq_q64_lsb(&tau, &r1_lsb);
            let exp_s1 = eq_tau_r1.mul(
                proof
                    .stage1
                    .v_a1_lo
                    .mul(proof.stage1.v_a1_hi)
                    .add(gamma_s1.mul(proof.stage1.v_a2_lo.mul(proof.stage1.v_a2_hi))),
            );
            if exp_s1 != fin_s1 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: Stage-1 basis16_product final mismatch",
                ));
            }
            absorb_u64s(
                &mut tr,
                b"pf_s1_fin",
                &[
                    proof.stage1.v_a1_lo.c0,
                    proof.stage1.v_a1_lo.c1,
                    proof.stage1.v_a1_hi.c0,
                    proof.stage1.v_a1_hi.c1,
                    proof.stage1.v_a2_lo.c0,
                    proof.stage1.v_a2_lo.c1,
                    proof.stage1.v_a2_hi.c0,
                    proof.stage1.v_a2_hi.c1,
                ],
            );

            // Stage 2 verify
            let g2_vec = challenge_q64_ext_vec(&mut tr, b"pf_gs2", 5);
            let g2: [Q64Ext; 5] = g2_vec.try_into().unwrap();
            let init_s2 = g2[1]
                .mul(proof.stage1.v_a1_lo)
                .add(g2[2].mul(proof.stage1.v_a1_hi))
                .add(g2[3].mul(proof.stage1.v_a2_lo))
                .add(g2[4].mul(proof.stage1.v_a2_hi));
            let (mut r2_lsb, fin_s2) =
                verify_deg5_rounds_q64(&proof.stage2.rounds, init_s2, &mut tr, b"pf_s2");
            r2_lsb.reverse();
            let eq_r1_r2 = eval_eq_q64_lsb(&r1_lsb, &r2_lsb);
            let exp_s2 = eq_r1_r2.mul(
                g2[0]
                    .mul(eval_q8_q64(proof.stage2.v_p0))
                    .add(g2[1].mul(eval_q8_q64(proof.stage2.v_p1)))
                    .add(g2[2].mul(eval_q16_hi_q64(proof.stage2.v_p1)))
                    .add(g2[3].mul(eval_q8_q64(proof.stage2.v_p2)))
                    .add(g2[4].mul(eval_q16_hi_q64(proof.stage2.v_p2))),
            );
            if exp_s2 != fin_s2 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: Stage-2 range_leaf final mismatch",
                ));
            }
            absorb_u64s(
                &mut tr,
                b"pf_s2_fin",
                &[
                    proof.stage2.v_p0.c0,
                    proof.stage2.v_p0.c1,
                    proof.stage2.v_p1.c0,
                    proof.stage2.v_p1.c1,
                    proof.stage2.v_p2.c0,
                    proof.stage2.v_p2.c1,
                ],
            );

            // Stage 3 challenges + ZERO-ALLOC streamed `HashToPoint` contraction!
            let alpha_rsig = challenge_q64_ext_vec(&mut tr, b"pf_arsig", self.log_n);
            let alpha_rcoef = challenge_q64_ext_vec(&mut tr, b"pf_arcoef", 9);
            let eta_vec = challenge_q64_ext_vec(&mut tr, b"pf_eta", BIN1_OUT);
            let eta_bin1: [Q64Ext; BIN1_OUT] = eta_vec.try_into().unwrap();
            let d_vec = challenge_q64_ext_vec(&mut tr, b"pf_deltas", 4);
            let deltas: [Q64Ext; 4] = d_vec.try_into().unwrap();
            let gamma_bud = challenge_q64_ext(&mut tr, b"pf_gbud");
            let gamma_ring = challenge_q64_ext(&mut tr, b"pf_gring");
            let gamma_bin1 = challenge_q64_ext(&mut tr, b"pf_gbin1");

            let eq_rsig = build_eq_table_q64_lsb(&alpha_rsig);
            let eq_rcoef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(&alpha_rcoef).try_into().unwrap();
            let ch3_msb = derive_deg3_challenges_q64(&proof.stage3.rounds, &mut tr, b"pf_s3");
            let mut r3_lsb = ch3_msb.clone();
            r3_lsb.reverse();
            let r3_coef = &r3_lsb[..9];
            let r3_sig = &r3_lsb[9..];
            let eq_r3_coef: [Q64Ext; FALCON_N] =
                build_eq_table_q64_lsb(r3_coef).try_into().unwrap();
            let u_ring = compute_u_ring_q64(&self.ntt_gl512, &eq_rcoef, &eq_r3_coef);
            let eq_r3_sig = build_eq_table_q64_lsb(r3_sig);
            prof.piop_ver_ms = t_piop.elapsed().as_secs_f64() * 1e3;

            // 5. Single-pass fused `HashToPoint` + canonical PK unpack & contraction!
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
            prof.h2p_ms += t_fused.elapsed().as_secs_f64() * 1e3;

            // 6. Final Stage-3 & 7-block Bin1^(2) check.
            let t_fin = Instant::now();
            let range_rhs = deltas[0]
                .mul(proof.stage2.v_p0)
                .add(deltas[1].mul(proof.stage2.v_p1))
                .add(deltas[2].mul(proof.stage2.v_p2))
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
            let fin_s3 = eval_deg3_rounds_claim_q64(&proof.stage3.rounds, &ch3_msb, init_s3);
            let [fs1, fk, fe, fsg, fa0, fa1, fa2] = proof.stage3.finals;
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
            let bin1_inner =
                proj.eval_transpose_weighted_k_blocks_q64(&eta_bin1, &r3_lsb, &proof.stage3.finals);
            let term_bin1 = gamma_bin1.mul(bin1_inner);

            let exp_s3 = term_range.add(term_nb).add(term_ring).add(term_bin1);
            if exp_s3 != fin_s3 {
                return Err(VerifyError::VerificationFailed(
                    "peregrine-fndsa: Stage-3 unified sumcheck final mismatch",
                ));
            }

            let mut fin_u64 = [0u64; NUM_WIT_BLOCKS * 2];
            for q in 0..NUM_WIT_BLOCKS {
                fin_u64[2 * q] = proof.stage3.finals[q].c0;
                fin_u64[2 * q + 1] = proof.stage3.finals[q].c1;
            }
            absorb_u64s(&mut tr, b"pf_s3_fin", &fin_u64);
            let r_oct = challenge_q64_ext_vec(&mut tr, b"pf_roct", 3);
            let eq_oct = build_eq_table_q64_lsb(&r_oct);
            let mut claim_w = Q64ExtAcc::ZERO;
            for q in 0..NUM_WIT_BLOCKS {
                claim_w.add_mul(eq_oct[q], proof.stage3.finals[q]);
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
