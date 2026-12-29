//! Degree-3 unified 7-block relation + deferred $\mathrm{Bin}_1^{(2)}$ sumcheck
//! (`UnifiedRelationProof`) for exact compressed-encoding FN-DSA-512 aggregation.
//!
//! Batches all four verifier relations over the 7 active witness blocks
//! `[S1 | K | E | sigma | a0 | a1 | a2]` into a single `log_n + 9`-round MSB-first degree-3
//! sumcheck:
//! 1. Digit quadratic-image linkage (`P(a_t) = a_t*(a_t + 1)`) and sign-bit check (`sigma^2 = 1`).
//! 2. Euclidean norm bound + unary compressed-encoding bit budget (`E[0..4]` and `E[4..8]` slacks).
//! 3. Falcon-512 negacyclic ring congruence (`s1 + h * (sigma * M) - 12289 * k == c`).
//! 4. Deferred 2-level $\mathrm{Bin}_1^{(2)}$ norm-reset consistency (`DeferredBin1Q64`).
//!
//! Rounds 0 & 1 and quarter-size witness/`w_ring` materialization live in `relation_sc_r01`;
//! Rounds `2..log_n` dispatch to the 8-wide AVX-512 kernel
//! [`Avx512Q64Token::peregrine_fndsa_unified_round2plus_pair`] when available.

use talon_math::arch::avx512::{
    Avx512Q64Token, FndsaUnifiedRound2PairIn, FndsaUnifiedRound2PairOut,
};
use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, challenge_q64_ext};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj2Level};
use talon_math::ring::ifma_ntt512::IfmaNttPlan512;
use talon_math::transcript::Transcript;

use super::codec::build_eq_table_512;
use super::range_poly::{M_CONST_SHIFT, NUM_WIT_BLOCKS};
use super::relation_sc_r01::{
    QuarterRelationState, Round1Luts, WitBlocksI16, materialize_quarter_state, run_relation_round0,
    run_relation_round1,
};
use crate::piop::{
    DeferredBin1Q64, SumcheckRoundDeg3Q64, absorb_u64s, fold_multi_q64_in_place, fold_q64_in_place,
};
use crate::wire::deg3_rounds_canonical;
use crate::{FALCON_N, FALCON_Q, is_canon_q64_ext};

/// Complete degree-3 unified 7-block relation + deferred $\mathrm{Bin}_1^{(2)}$ sumcheck proof.
#[derive(Clone, Debug)]
pub struct UnifiedRelationProof {
    pub rounds: Vec<SumcheckRoundDeg3Q64>,
    pub finals: [Q64Ext; NUM_WIT_BLOCKS],
}

/// Verify canonicality of every `Q64Ext` element inside [`UnifiedRelationProof`].
pub(crate) fn unified_relation_canonical(p: &UnifiedRelationProof) -> bool {
    deg3_rounds_canonical(&p.rounds) && p.finals.iter().all(|&f| is_canon_q64_ext(f))
}

/// Scalar fallback for one 512-coefficient pair in Rounds `2..log_n` (bit-exact mirror of
/// [`Avx512Q64Token::peregrine_fndsa_unified_round2plus_pair`]).
fn eval_relation_round2plus_pair_scalar(
    inp: &FndsaUnifiedRound2PairIn<'_>,
) -> FndsaUnifiedRound2PairOut {
    let m_shift_q = Q64Ext::from_base(M_CONST_SHIFT);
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
        let u0 = inp.s1_0[j];
        let u1 = inp.s1_1[j];
        let du = u1.sub(u0);
        let u2 = u1.add(du);
        let u3 = u2.add(du);

        let k0 = inp.k_0[j];
        let k1 = inp.k_1[j];

        let sg0 = inp.sg_0[j];
        let sg1 = inp.sg_1[j];
        let dsg = sg1.sub(sg0);
        let sg2 = sg1.add(dsg);
        let sg3 = sg2.add(dsg);

        let x0 = inp.a0_0[j];
        let x1 = inp.a0_1[j];
        let dx = x1.sub(x0);
        let x2 = x1.add(dx);
        let x3 = x2.add(dx);

        let y0 = inp.a1_0[j];
        let y1 = inp.a1_1[j];
        let dy = y1.sub(y0);
        let y2 = y1.add(dy);
        let y3 = y2.add(dy);

        let z0 = inp.a2_0[j];
        let z1 = inp.a2_1[j];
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

        let d0 = inp.ec2_d0[j];
        let d1 = inp.ec2_d1[j];
        let d2 = inp.ec2_d2[j];
        let d3 = inp.ec2_d3[j];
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

        let ecr = inp.eq_rcoef[j];
        rl0.add_mul(ecr, u0.sub(k0.scale_base(FALCON_Q as u64)));
        rl1.add_mul(ecr, u1.sub(k1.scale_base(FALCON_Q as u64)));

        let wr0 = inp.wr_0[j];
        let wr1 = inp.wr_1[j];
        let dwr = wr1.sub(wr0);
        let wr2 = wr1.add(dwr);
        let wr3 = wr2.add(dwr);
        rb0.add_mul(wr0, sg0.mul(m0));
        rb2.add_mul(wr2, sg2.mul(m2));
        rb3.add_mul(wr3, sg3.mul(m3));
    }

    FndsaUnifiedRound2PairOut {
        n0: n0.finalize(),
        n2: n2.finalize(),
        n3: n3.finalize(),
        bud0: bud0.finalize(),
        bud1: bud1.finalize(),
        rg0: rg0.finalize(),
        rg2: rg2.finalize(),
        rg3: rg3.finalize(),
        rl0: rl0.finalize(),
        rl1: rl1.finalize(),
        rb0: rb0.finalize(),
        rb2: rb2.finalize(),
        rb3: rb3.finalize(),
    }
}

/// Absorb `(g0, g2, g3)` with label `b"pf_s3"`, sample challenge `r`, and append round & challenge.
#[inline]
fn record_relation_round(
    g0: Q64Ext,
    g2: Q64Ext,
    g3: Q64Ext,
    rounds: &mut Vec<SumcheckRoundDeg3Q64>,
    ch_msb: &mut Vec<Q64Ext>,
    tr: &mut Transcript,
) -> Q64Ext {
    absorb_u64s(tr, b"pf_s3", &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r = challenge_q64_ext(tr, b"pf_s3");
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r);
    r
}

/// Fold `eq_r2_sig`, `eq_rsig_g`, and the deferred (or materialized) 7-block `Bin1^(2)` state.
#[inline]
fn fold_aux_and_bin1(
    eq_r2_sig: &mut Vec<Q64Ext>,
    eq_rsig_g: &mut Vec<Q64Ext>,
    bin1: &mut DeferredBin1Q64<NUM_WIT_BLOCKS>,
    proj: &Bin1Proj2Level,
    r: Q64Ext,
    avx: Option<Avx512Q64Token>,
) {
    fold_q64_in_place(eq_r2_sig, r, avx);
    fold_q64_in_place(eq_rsig_g, r, avx);
    if bin1.dense.is_none() {
        bin1.fold_deferred(r, proj);
    } else if let Some(d_arr) = bin1.dense.as_mut() {
        for q in 0..NUM_WIT_BLOCKS {
            fold_q64_in_place(&mut d_arr[q], r, avx);
        }
    }
}

/// Run signature rounds `2..log_n` on quarter-size tables with AVX-512 pair evaluation and
/// fused multi-array folding.
#[allow(clippy::too_many_arguments)]
fn run_relation_sig_rounds_2plus(
    log_n: usize,
    qs: &mut QuarterRelationState,
    eq_r2_sig: &mut Vec<Q64Ext>,
    eq_rsig_g: &mut Vec<Q64Ext>,
    ec2_d: &[[Q64Ext; FALCON_N]; 4],
    eq_rcoef: &[Q64Ext; FALCON_N],
    gamma_bud: Q64Ext,
    bin1: &mut DeferredBin1Q64<NUM_WIT_BLOCKS>,
    proj: &Bin1Proj2Level,
    avx: Option<Avx512Q64Token>,
    rounds: &mut Vec<SumcheckRoundDeg3Q64>,
    ch_msb: &mut Vec<Q64Ext>,
    tr: &mut Transcript,
) {
    let mut cur_sigs = 1usize << (log_n - 2);
    for _ in 2..log_n {
        let hs = cur_sigs / 2;
        let nt = num_threads().min(hs).max(1);
        let ch = hs.div_ceil(nt);
        let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
        {
            let eq_r2_s = eq_r2_sig.as_slice();
            let eq_rs_s = eq_rsig_g.as_slice();
            let wr_s = qs.w_ring.as_slice();
            let s1_s = qs.s1.as_slice();
            let k_s = qs.kv.as_slice();
            let e_s = qs.ev_compact.as_slice();
            let sg_s = qs.sigv.as_slice();
            let a0_s = qs.a0v.as_slice();
            let a1_s = qs.a1v.as_slice();
            let a2_s = qs.a2v.as_slice();
            let dense_ref = bin1.dense.as_ref();
            let ec2_d0 = &ec2_d[0];
            let ec2_d1 = &ec2_d[1];
            let ec2_d2 = &ec2_d[2];
            let ec2_d3 = &ec2_d[3];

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
                            let pair_in = FndsaUnifiedRound2PairIn {
                                s1_0: s1_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                s1_1: s1_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                k_0: k_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                k_1: k_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                sg_0: sg_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                sg_1: sg_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                a0_0: a0_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                a0_1: a0_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                a1_0: a1_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                a1_1: a1_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                a2_0: a2_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                a2_1: a2_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                wr_0: wr_s[b0..b0 + FALCON_N].try_into().unwrap(),
                                wr_1: wr_s[b1..b1 + FALCON_N].try_into().unwrap(),
                                ec2_d0,
                                ec2_d1,
                                ec2_d2,
                                ec2_d3,
                                eq_rcoef,
                            };
                            let p = if let Some(avx_tok) = avx {
                                avx_tok.peregrine_fndsa_unified_round2plus_pair(&pair_in)
                            } else {
                                eval_relation_round2plus_pair_scalar(&pair_in)
                            };

                            let mut n0_v = p.n0;
                            let mut n2_v = p.n2;
                            let mut n3_v = p.n3;
                            let db = p.bud1.sub(p.bud0);
                            let mut bud0_f = p.bud0;
                            let mut bud2_f = p.bud1.add(db);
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

                            g0_acc.add_mul(er0, n0_v.add(gamma_bud.mul(bud0_f)).add(p.rg0));
                            g2_acc.add_mul(er2, n2_v.add(gamma_bud.mul(bud2_f)).add(p.rg2));
                            g3_acc.add_mul(er3, n3_v.add(gamma_bud.mul(bud3_f)).add(p.rg3));

                            let drl = p.rl1.sub(p.rl0);
                            let rl2_v = p.rl1.add(drl);
                            let rl3_v = rl2_v.add(drl);
                            g0_acc.add_mul(es0, p.rl0);
                            g2_acc.add_mul(es2, rl2_v);
                            g3_acc.add_mul(es3, rl3_v);

                            g0_acc.add_assign(p.rb0);
                            g2_acc.add_assign(p.rb2);
                            g3_acc.add_assign(p.rb3);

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
        let r = record_relation_round(
            g0_t.finalize(),
            g2_t.finalize(),
            g3_t.finalize(),
            rounds,
            ch_msb,
            tr,
        );

        fold_multi_q64_in_place(
            &mut [
                &mut qs.s1,
                &mut qs.kv,
                &mut qs.sigv,
                &mut qs.a0v,
                &mut qs.a1v,
                &mut qs.a2v,
                &mut qs.w_ring,
            ],
            r,
            avx,
        );
        fold_q64_in_place(&mut qs.ev_compact, r, avx);
        fold_aux_and_bin1(eq_r2_sig, eq_rsig_g, bin1, proj, r, avx);
        cur_sigs = hs;
    }
    debug_assert_eq!(cur_sigs, 1);
}

/// Run the final 9 L1-resident coefficient rounds (`512 -> 1`), returning the 7 final evaluations.
#[allow(clippy::too_many_arguments)]
fn run_relation_coef_rounds(
    mut qs: QuarterRelationState,
    er_final: Q64Ext,
    es_final: Q64Ext,
    eq_r2_coef: &[Q64Ext; FALCON_N],
    eq_rcoef: &[Q64Ext; FALCON_N],
    deltas: &[Q64Ext; 4],
    gamma_bud: Q64Ext,
    mut pt_cur: [Vec<Q64Ext>; NUM_WIT_BLOCKS],
    avx: Option<Avx512Q64Token>,
    rounds: &mut Vec<SumcheckRoundDeg3Q64>,
    ch_msb: &mut Vec<Q64Ext>,
    tr: &mut Transcript,
) -> [Q64Ext; NUM_WIT_BLOCKS] {
    debug_assert_eq!(qs.ev_compact.len(), 8);
    let mut ev = vec![Q64Ext::ZERO; FALCON_N];
    ev[..8].copy_from_slice(&qs.ev_compact);

    let m_shift_q = Q64Ext::from_base(M_CONST_SHIFT);
    let mut ec_r2: Vec<Q64Ext> = eq_r2_coef.to_vec();
    let mut ec_ring: Vec<Q64Ext> = eq_rcoef.to_vec();
    let mut mu_e: Vec<Q64Ext> = vec![Q64Ext::ZERO; FALCON_N];
    for item in &mut mu_e[..4] {
        *item = Q64Ext::ONE;
    }
    for item in &mut mu_e[4..8] {
        *item = gamma_bud;
    }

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
            let extrap3 = |arr: &[Q64Ext]| -> (Q64Ext, Q64Ext, Q64Ext, Q64Ext) {
                let v0 = arr[j];
                let v1 = arr[j2];
                let dv = v1.sub(v0);
                let v2 = v1.add(dv);
                let v3 = v2.add(dv);
                (v0, v1, v2, v3)
            };

            let (u0, _, u2, u3) = extrap3(&qs.s1);
            let (k0, _, k2, k3) = extrap3(&qs.kv);
            let (e0, _, e2, e3) = extrap3(&ev);
            let (sg0, _, sg2, sg3) = extrap3(&qs.sigv);
            let (x0, x1, x2, x3) = extrap3(&qs.a0v);
            let (y0, y1, y2, y3) = extrap3(&qs.a1v);
            let (z0, z1, z2, z3) = extrap3(&qs.a2v);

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

            let (mu0, _, mu2, mu3) = extrap3(&mu_e);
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

            let (ec0, _, ec2, ec3) = extrap3(&ec_r2);
            let eval_rg = |x: Q64Ext, y: Q64Ext, z: Q64Ext, sg: Q64Ext| -> Q64Ext {
                deltas[0]
                    .mul(x.mul(x.add(Q64Ext::ONE)))
                    .add(deltas[1].mul(y.mul(y.add(Q64Ext::ONE))))
                    .add(deltas[2].mul(z.mul(z.add(Q64Ext::ONE))))
                    .add(deltas[3].mul(sg.mul(sg)))
            };
            rg0.add_mul(ec0, eval_rg(x0, y0, z0, sg0));
            rg2.add_mul(ec2, eval_rg(x2, y2, z2, sg2));
            rg3.add_mul(ec3, eval_rg(x3, y3, z3, sg3));

            let (cr0, _, cr2, cr3) = extrap3(&ec_ring);
            rl0.add_mul(cr0, u0.sub(k0.scale_base(FALCON_Q as u64)));
            rl2.add_mul(cr2, u2.sub(k2.scale_base(FALCON_Q as u64)));
            rl3.add_mul(cr3, u3.sub(k3.scale_base(FALCON_Q as u64)));

            let (wr0, _, wr2, wr3) = extrap3(&qs.w_ring);
            rb0.add_mul(wr0, sg0.mul(m0));
            rb2.add_mul(wr2, sg2.mul(m2));
            rb3.add_mul(wr3, sg3.mul(m3));

            let w0s = [u0, k0, e0, sg0, x0, y0, z0];
            let w2s = [u2, k2, e2, sg2, x2, y2, z2];
            let w3s = [u3, k3, e3, sg3, x3, y3, z3];
            for q in 0..NUM_WIT_BLOCKS {
                let (p0, _, p2, p3) = extrap3(&pt_cur[q]);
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

        let r = record_relation_round(g0, g2, g3, rounds, ch_msb, tr);

        fold_q64_in_place(&mut qs.s1, r, avx);
        fold_q64_in_place(&mut qs.kv, r, avx);
        fold_q64_in_place(&mut ev, r, avx);
        fold_q64_in_place(&mut qs.sigv, r, avx);
        fold_q64_in_place(&mut qs.a0v, r, avx);
        fold_q64_in_place(&mut qs.a1v, r, avx);
        fold_q64_in_place(&mut qs.a2v, r, avx);
        fold_q64_in_place(&mut qs.w_ring, r, avx);
        fold_q64_in_place(&mut ec_r2, r, avx);
        fold_q64_in_place(&mut ec_ring, r, avx);
        fold_q64_in_place(&mut mu_e, r, avx);
        for pt in &mut pt_cur {
            fold_q64_in_place(pt, r, avx);
        }
        cur_len = half;
    }

    [
        qs.s1[0], qs.kv[0], ev[0], qs.sigv[0], qs.a0v[0], qs.a1v[0], qs.a2v[0],
    ]
}

/// Prove the degree-3 unified 7-block relation + deferred $\mathrm{Bin}_1^{(2)}$ sumcheck,
/// returning `(proof, r_rel_lsb)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prove_unified_relation_sumcheck(
    n_sigs: usize,
    w_i16: &[i16],
    ntt_ifma: &IfmaNttPlan512,
    h_ntt_ifma: Vec<[u64; FALCON_N]>,
    targets: Vec<[i16; FALCON_N]>,
    r2_lsb: &[Q64Ext],
    alpha_rsig: &[Q64Ext],
    gamma_ring: Q64Ext,
    eq_rcoef: &[Q64Ext; FALCON_N],
    deltas: &[Q64Ext; 4],
    gamma_bud: Q64Ext,
    proj: &Bin1Proj2Level,
    z_blocks: &[[i64; BIN1_OUT]],
    eta_bin1: &[Q64Ext; BIN1_OUT],
    gamma_bin1: Q64Ext,
    tr: &mut Transcript,
) -> (UnifiedRelationProof, Vec<Q64Ext>) {
    let m_sig = n_sigs * FALCON_N;
    let log_n = n_sigs.trailing_zeros() as usize;
    debug_assert!(log_n >= 2);
    let n_vars = log_n + 9;
    let wit = WitBlocksI16::from_flat(w_i16, m_sig);
    let avx = Avx512Q64Token::try_new();

    let eq_r2_coef = build_eq_table_512(&r2_lsb[..9]);
    let mut eq_r2_sig = build_eq_table_q64_lsb(&r2_lsb[9..]);
    let mut eq_rsig_g = build_eq_table_q64_lsb(alpha_rsig);
    for v in &mut eq_rsig_g {
        *v = v.mul(gamma_ring);
    }
    let ec2_d: [[Q64Ext; FALCON_N]; 4] =
        std::array::from_fn(|t| std::array::from_fn(|j| deltas[t].mul(eq_r2_coef[j])));

    let mut bin1 =
        DeferredBin1Q64::<NUM_WIT_BLOCKS>::new(proj, m_sig, z_blocks, eta_bin1, gamma_bin1);
    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);

    // Round 0 (consumes & immediately drops `targets`).
    let (mut g0, mut g2, mut g3) = run_relation_round0(
        n_sigs,
        wit,
        ntt_ifma,
        &h_ntt_ifma,
        targets,
        &eq_r2_sig,
        &eq_rsig_g,
        &eq_r2_coef,
        eq_rcoef,
        deltas,
        gamma_bud,
        bin1.dense.as_ref(),
    );
    if bin1.dense.is_none() {
        let (b0, b2, b3) = bin1.deferred_round_evals();
        g0 = g0.add(b0);
        g2 = g2.add(b2);
        g3 = g3.add(b3);
    }
    let r0 = record_relation_round(g0, g2, g3, &mut rounds, &mut ch_msb, tr);
    fold_aux_and_bin1(&mut eq_r2_sig, &mut eq_rsig_g, &mut bin1, proj, r0, avx);

    // Round 1 (compact `i16` + L1 LUTs + on-the-fly L1 `w_ring` pairs).
    let luts = Round1Luts::new(r0, deltas);
    let (mut g0, mut g2, mut g3) = run_relation_round1(
        n_sigs,
        wit,
        ntt_ifma,
        &h_ntt_ifma,
        r0,
        alpha_rsig,
        gamma_ring,
        &eq_r2_sig,
        &eq_rsig_g,
        &eq_r2_coef,
        eq_rcoef,
        gamma_bud,
        &luts,
        bin1.dense.as_ref(),
    );
    if bin1.dense.is_none() {
        let (b0, b2, b3) = bin1.deferred_round_evals();
        g0 = g0.add(b0);
        g2 = g2.add(b2);
        g3 = g3.add(b3);
    }
    let r1 = record_relation_round(g0, g2, g3, &mut rounds, &mut ch_msb, tr);
    fold_aux_and_bin1(&mut eq_r2_sig, &mut eq_rsig_g, &mut bin1, proj, r1, avx);

    // Quarter-size `w_ring^(2)` + witness materialization (drops `h_ntt_ifma` before witness allocs).
    let mut qs = materialize_quarter_state(
        n_sigs, wit, ntt_ifma, h_ntt_ifma, alpha_rsig, gamma_ring, eq_rcoef, r0, r1, &luts,
    );
    drop(luts);

    // Rounds 2 .. log_n - 1.
    run_relation_sig_rounds_2plus(
        log_n,
        &mut qs,
        &mut eq_r2_sig,
        &mut eq_rsig_g,
        &ec2_d,
        eq_rcoef,
        gamma_bud,
        &mut bin1,
        proj,
        avx,
        &mut rounds,
        &mut ch_msb,
        tr,
    );

    // Final 9 coefficient rounds (512 -> 1).
    let pt_cur = bin1
        .dense
        .expect("DeferredBin1Q64 must materialize dense tables before 512-elem rounds");
    let finals = run_relation_coef_rounds(
        qs,
        eq_r2_sig[0],
        eq_rsig_g[0],
        &eq_r2_coef,
        eq_rcoef,
        deltas,
        gamma_bud,
        pt_cur,
        avx,
        &mut rounds,
        &mut ch_msb,
        tr,
    );

    let mut r3_lsb = ch_msb;
    r3_lsb.reverse();
    (UnifiedRelationProof { rounds, finals }, r3_lsb)
}
