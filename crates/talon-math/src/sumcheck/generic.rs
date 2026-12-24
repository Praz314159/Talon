//! Multi-Threaded SIMD Small-Value Multilinear Sum-Check over F_{p^e} (Prover + Verifier).
//!
//! Includes:
//! 1. `prove_deg2` / `prove_deg2_small` / `verify_deg2`: parallel fused-fold degree-2 sumcheck
//! 2. `prove_deg3` / `verify_deg3`: parallel degree-3 sumcheck
//! 3. `prove_unified_small` / `prove_unified_small_blocked` / `verify_unified_rounds`:
//!    **Single-Stage Unified Batched Degree-3 Sumcheck** for BOTH Peregrine & Cerberus!
//!    - Supports implicit block-constant `E` (`e_block_shift = 9` in Peregrine: 512x less RAM
//!      and ZERO `E` folding across the first 9 rounds!).
//!    - Round 0 operates directly on `&[i64]` using lazy SIMD `ExtAcc::add_scaled_i64`
//!      (ZERO `ExtElem::mul` in Round 0 when `quad_scale[k] == 1`!).
//!    - Rounds `1..v-1` **fuse Round `rd-1`'s fold directly into Round `rd`'s sumcheck pass**
//!      (1 single `crate::config::par_scope` per round, 40% less DRAM traffic, plus zero-skip for
//!      sparse polynomials like Peregrine's 99.2%-zero `E_pad`!).

use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::transcript::Transcript;

const PARALLEL_THRESHOLD: usize = 2048;

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg2 {
    pub g0: ExtElem,
    pub g2: ExtElem,
}

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg3 {
    pub g0: ExtElem,
    pub g2: ExtElem,
    pub g3: ExtElem,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg2 {
    pub rounds: Vec<SumcheckRoundDeg2>,
    pub final_a: ExtElem,
    pub final_b: ExtElem,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg3 {
    pub rounds: Vec<SumcheckRoundDeg3>,
    pub final_e: ExtElem,
    pub final_a: ExtElem,
    pub final_b: ExtElem,
}

/// Proof for the unified batched degree-3 sumcheck over `K` witness polynomials `V_0 .. V_{K-1}`:
///   `sum_x [ E(x) * sum_k (quad_scale[k] * V_k(x) * (V_k(x) - quad_off[k])) + sum_k W_k(x) * V_k(x) ] = claim`.
#[derive(Clone, Debug)]
pub struct UnifiedSumcheckProof {
    pub rounds: Vec<SumcheckRoundDeg3>,
    pub final_v: Vec<ExtElem>,
}

#[inline]
pub fn eval_deg2(y0: ExtElem, y1: ExtElem, y2: ExtElem, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    let one = ExtElem::one();
    let two = ExtElem::from_base(2, fp);
    let inv2 = two.inv(fp).unwrap();
    let r_m1 = r.sub(one, fp);
    let r_m2 = r.sub(two, fp);
    let l0 = r_m1.mul(r_m2, fp).mul(inv2, fp);
    let l1 = r.mul(r_m2, fp).neg(fp);
    let l2 = r.mul(r_m1, fp).mul(inv2, fp);
    y0.mul(l0, fp)
        .add(y1.mul(l1, fp), fp)
        .add(y2.mul(l2, fp), fp)
}

#[inline]
pub fn eval_deg3(
    y0: ExtElem,
    y1: ExtElem,
    y2: ExtElem,
    y3: ExtElem,
    r: ExtElem,
    fp: ExtFieldParams,
) -> ExtElem {
    let one = ExtElem::one();
    let two = ExtElem::from_base(2, fp);
    let three = ExtElem::from_base(3, fp);
    let inv2 = two.inv(fp).unwrap();
    let inv6 = ExtElem::from_base(6, fp).inv(fp).unwrap();

    let r0 = r;
    let r1 = r.sub(one, fp);
    let r2 = r.sub(two, fp);
    let r3 = r.sub(three, fp);

    let l0 = r1.mul(r2, fp).mul(r3, fp).mul(inv6, fp).neg(fp);
    let l1 = r0.mul(r2, fp).mul(r3, fp).mul(inv2, fp);
    let l2 = r0.mul(r1, fp).mul(r3, fp).mul(inv2, fp).neg(fp);
    let l3 = r0.mul(r1, fp).mul(r2, fp).mul(inv6, fp);

    y0.mul(l0, fp)
        .add(y1.mul(l1, fp), fp)
        .add(y2.mul(l2, fp), fp)
        .add(y3.mul(l3, fp), fp)
}

fn num_threads_for(work: usize) -> usize {
    if work < PARALLEL_THRESHOLD {
        1
    } else {
        crate::config::num_threads().min(work / 1024).max(1)
    }
}

#[inline(always)]
fn fold_pair_ext(v0: ExtElem, v1: ExtElem, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == v1 {
        v0
    } else {
        v0.add(r.mul(v1.sub(v0, fp), fp), fp)
    }
}

#[inline(always)]
fn fold_pair_i64(v0: i64, v1: i64, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == 0 && v1 == 0 {
        return ExtElem::ZERO;
    }
    let diff = v1 - v0;
    let mut res = if diff == 0 {
        ExtElem::ZERO
    } else {
        r.scale_i64(diff, fp)
    };
    if v0 != 0 {
        let v0_m = fp.reduce_i64(v0);
        let c0 = res.c[0] + v0_m;
        res.c[0] = if c0 >= fp.p { c0 - fp.p } else { c0 };
    }
    res
}

#[inline(always)]
fn fold_slice_ext(
    src: &[ExtElem],
    dst: &mut [ExtElem],
    start: usize,
    r: ExtElem,
    fp: ExtFieldParams,
) {
    for (loc, slot) in dst.iter_mut().enumerate() {
        let i = start + loc;
        *slot = fold_pair_ext(src[2 * i], src[2 * i + 1], r, fp);
    }
}

/// Parallel fold of a single `ExtElem` table: `out[i] = f[2i] + r * (f[2i+1] - f[2i])`.
fn fold_table_par(src: &[ExtElem], r: ExtElem, fp: ExtFieldParams) -> Vec<ExtElem> {
    let half = src.len() / 2;
    let nt = num_threads_for(half);
    let mut out = vec![ExtElem::ZERO; half];
    if nt == 1 {
        fold_slice_ext(src, &mut out, 0, r, fp);
        return out;
    }
    let chunk = half.div_ceil(nt);
    crate::config::par_scope(|s| {
        for (t, dst_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = t * chunk;
            s.spawn(move || fold_slice_ext(src, dst_chunk, start, r, fp));
        }
    });
    out
}

/// Fused parallel fold of multiple `ExtElem` tables in ONE thread scope.
fn fold_many_ext_par(srcs: &[&[ExtElem]], r: ExtElem, fp: ExtFieldParams) -> Vec<Vec<ExtElem>> {
    let half = srcs[0].len() / 2;
    let nt = num_threads_for(half);
    let mut outs: Vec<Vec<ExtElem>> = srcs.iter().map(|_| vec![ExtElem::ZERO; half]).collect();
    if nt == 1 {
        for (src, dst) in srcs.iter().zip(outs.iter_mut()) {
            fold_slice_ext(src, dst, 0, r, fp);
        }
        return outs;
    }
    let chunk = half.div_ceil(nt);
    let mut iters: Vec<_> = outs.iter_mut().map(|v| v.chunks_mut(chunk)).collect();
    crate::config::par_scope(|s| {
        for t in 0..nt {
            let start = t * chunk;
            let mut thread_dsts: Vec<&mut [ExtElem]> = Vec::with_capacity(srcs.len());
            for it in &mut iters {
                if let Some(c) = it.next() {
                    thread_dsts.push(c);
                }
            }
            if thread_dsts.is_empty() {
                break;
            }
            s.spawn(move || {
                for (src, dst) in srcs.iter().zip(thread_dsts) {
                    fold_slice_ext(src, dst, start, r, fp);
                }
            });
        }
    });
    outs
}

/// Standard unified small-value degree-3 sumcheck (full-length `e_tbl`, `e_block_shift = 0`).
pub fn prove_unified_small(
    e_tbl: Vec<ExtElem>,
    v_small: &[&[i64]],
    w_tbls: Vec<Vec<ExtElem>>,
    quad_scale: &[ExtElem],
    quad_off: &[i64],
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (UnifiedSumcheckProof, Vec<ExtElem>) {
    prove_unified_small_blocked(
        e_tbl, 0, v_small, w_tbls, quad_scale, quad_off, fp, tr, label,
    )
}

/// **Block-Constant + Fused-Fold Unified Small-Value Degree-3 Sumcheck!**
///
/// Here `E(x) = e_small[x >> e_block_shift]` (`e_small.len() == n >> e_block_shift`).
/// - For Peregrine (`e_block_shift = 9`), `e_small` has length `n_sigs` (512x smaller — fits in L2 cache!)
///   and requires ZERO folding for the first 9 sumcheck rounds.
/// - Rounds `1..n_vars-1` fuse the previous round's fold directly into the current round's
///   accumulation loop (1 `crate::config::par_scope` per round, 40% less DRAM traffic) and skip
///   all quadratic/linear `ExtElem::mul`s when `v0 == 0 && v1 == 0` (99%+ of Peregrine's `E_pad`!).
pub fn prove_unified_small_blocked(
    mut e_small: Vec<ExtElem>,
    e_block_shift: usize,
    v_small: &[&[i64]],
    mut w_tbls: Vec<Vec<ExtElem>>,
    quad_scale: &[ExtElem],
    quad_off: &[i64],
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (UnifiedSumcheckProof, Vec<ExtElem>) {
    let k_cnt = v_small.len();
    assert_eq!(w_tbls.len(), k_cnt);
    assert_eq!(quad_scale.len(), k_cnt);
    assert_eq!(quad_off.len(), k_cnt);
    let n = v_small[0].len();
    assert!(n.is_power_of_two() && n >= 2);
    let n_vars = n.trailing_zeros() as usize;
    assert!(e_block_shift <= n_vars);
    assert_eq!(e_small.len(), n >> e_block_shift);
    for k in 0..k_cnt {
        assert_eq!(v_small[k].len(), n);
        assert_eq!(w_tbls[k].len(), n);
    }

    let mut rounds = Vec::with_capacity(n_vars);
    let mut challenges = Vec::with_capacity(n_vars);

    let one = ExtElem::one();
    let has_quad: Vec<bool> = quad_scale.iter().map(|q| !q.is_zero(fp)).collect();
    let is_one_quad: Vec<bool> = quad_scale.iter().map(|&q| q == one).collect();
    let all_quad_unit = (0..k_cnt).all(|k| !has_quad[k] || is_one_quad[k]);

    // --- ROUND 0 (SMALL-VALUE SIMD FAST PATH: V_k are plain i64!) ---
    let half0 = n / 2;
    let nt0 = num_threads_for(half0);
    let chunk0 = half0.div_ceil(nt0);
    let mut partial0 = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt0];

    crate::config::par_scope(|s| {
        for (t, slot) in partial0.iter_mut().enumerate() {
            let start = t * chunk0;
            let end = (start + chunk0).min(half0);
            let e_ref = &e_small;
            let w_ref = &w_tbls;
            let hq = &has_quad;
            s.spawn(move || {
                let mut a0 = ExtAcc::ZERO;
                let mut a2 = ExtAcc::ZERO;
                let mut a3 = ExtAcc::ZERO;
                if all_quad_unit {
                    // ZERO ExtElem::mul in the entire Round 0! (Peregrine fast path!)
                    for i in start..end {
                        let i0 = 2 * i;
                        let i1 = i0 + 1;
                        let (e0, e2, e3) = if e_block_shift > 0 {
                            let ev = e_ref[i >> (e_block_shift - 1)];
                            (ev, ev, ev)
                        } else {
                            let e0 = e_ref[i0];
                            let e1 = e_ref[i1];
                            let de = e1.sub(e0, fp);
                            let e2 = e1.add(de, fp);
                            let e3 = e2.add(de, fp);
                            (e0, e2, e3)
                        };

                        let mut q0_int = 0i64;
                        let mut q2_int = 0i64;
                        let mut q3_int = 0i64;
                        for k in 0..k_cnt {
                            let v0 = v_small[k][i0];
                            let v1 = v_small[k][i1];
                            if v0 == 0 && v1 == 0 {
                                continue;
                            }
                            let dv = v1 - v0;
                            let v2 = v1 + dv;
                            let v3 = v2 + dv;

                            if hq[k] {
                                let off = quad_off[k];
                                q0_int += v0 * (v0 - off);
                                q2_int += v2 * (v2 - off);
                                q3_int += v3 * (v3 - off);
                            }

                            let w0 = w_ref[k][i0];
                            let w1 = w_ref[k][i1];
                            let dw = w1.sub(w0, fp);
                            let w2 = w1.add(dw, fp);
                            let w3 = w2.add(dw, fp);
                            if v0 != 0 {
                                a0.add_scaled_i64(w0, v0, fp);
                            }
                            if v2 != 0 {
                                a2.add_scaled_i64(w2, v2, fp);
                            }
                            if v3 != 0 {
                                a3.add_scaled_i64(w3, v3, fp);
                            }
                        }
                        if q0_int != 0 {
                            a0.add_scaled_i64(e0, q0_int, fp);
                        }
                        if q2_int != 0 {
                            a2.add_scaled_i64(e2, q2_int, fp);
                        }
                        if q3_int != 0 {
                            a3.add_scaled_i64(e3, q3_int, fp);
                        }
                    }
                } else {
                    for i in start..end {
                        let i0 = 2 * i;
                        let i1 = i0 + 1;
                        let (e0, e2, e3) = if e_block_shift > 0 {
                            let ev = e_ref[i >> (e_block_shift - 1)];
                            (ev, ev, ev)
                        } else {
                            let e0 = e_ref[i0];
                            let e1 = e_ref[i1];
                            let de = e1.sub(e0, fp);
                            let e2 = e1.add(de, fp);
                            let e3 = e2.add(de, fp);
                            (e0, e2, e3)
                        };

                        let mut q0 = ExtElem::ZERO;
                        let mut q2 = ExtElem::ZERO;
                        let mut q3 = ExtElem::ZERO;
                        let mut any_q0 = false;
                        let mut any_q2 = false;
                        let mut any_q3 = false;
                        for k in 0..k_cnt {
                            let v0 = v_small[k][i0];
                            let v1 = v_small[k][i1];
                            if v0 == 0 && v1 == 0 {
                                continue;
                            }
                            let dv = v1 - v0;
                            let v2 = v1 + dv;
                            let v3 = v2 + dv;

                            if hq[k] {
                                let off = quad_off[k];
                                let p0 = v0 * (v0 - off);
                                let p2 = v2 * (v2 - off);
                                let p3 = v3 * (v3 - off);
                                let qs = quad_scale[k];
                                if p0 != 0 {
                                    q0 = q0.add(qs.scale_i64(p0, fp), fp);
                                    any_q0 = true;
                                }
                                if p2 != 0 {
                                    q2 = q2.add(qs.scale_i64(p2, fp), fp);
                                    any_q2 = true;
                                }
                                if p3 != 0 {
                                    q3 = q3.add(qs.scale_i64(p3, fp), fp);
                                    any_q3 = true;
                                }
                            }

                            let w0 = w_ref[k][i0];
                            let w1 = w_ref[k][i1];
                            let dw = w1.sub(w0, fp);
                            let w2 = w1.add(dw, fp);
                            let w3 = w2.add(dw, fp);
                            if v0 != 0 {
                                a0.add_scaled_i64(w0, v0, fp);
                            }
                            if v2 != 0 {
                                a2.add_scaled_i64(w2, v2, fp);
                            }
                            if v3 != 0 {
                                a3.add_scaled_i64(w3, v3, fp);
                            }
                        }
                        if any_q0 {
                            a0.add_assign(e0.mul(q0, fp), fp.deg);
                        }
                        if any_q2 {
                            a2.add_assign(e2.mul(q2, fp), fp.deg);
                        }
                        if any_q3 {
                            a3.add_assign(e3.mul(q3, fp), fp.deg);
                        }
                    }
                }
                *slot = (a0, a2, a3);
            });
        }
    });

    let mut tot0 = ExtAcc::ZERO;
    let mut tot2 = ExtAcc::ZERO;
    let mut tot3 = ExtAcc::ZERO;
    for (a0, a2, a3) in &partial0 {
        tot0.add_acc(a0, fp.deg);
        tot2.add_acc(a2, fp.deg);
        tot3.add_acc(a3, fp.deg);
    }
    let g0 = tot0.finalize(fp);
    let g2 = tot2.finalize(fp);
    let g3 = tot3.finalize(fp);
    tr.absorb_ext(label, &g0, fp);
    tr.absorb_ext(label, &g2, fp);
    tr.absorb_ext(label, &g3, fp);
    let mut r_prev = tr.challenge_ext(label, fp);
    rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
    challenges.push(r_prev);

    if n_vars == 1 {
        let final_v: Vec<ExtElem> = (0..k_cnt)
            .map(|k| fold_pair_i64(v_small[k][0], v_small[k][1], r_prev, fp))
            .collect();
        return (UnifiedSumcheckProof { rounds, final_v }, challenges);
    }

    let quad_off_ext: Vec<ExtElem> = quad_off.iter().map(|&o| ExtElem::from_i64(o, fp)).collect();

    // --- ROUND 1 (FUSED: folds Round 0's `v_small` & `w_tbls` directly while accumulating Round 1!) ---
    let half1 = half0 / 2; // == n / 4
    let nt1 = num_threads_for(half1);
    let chunk1 = half1.div_ceil(nt1);
    let mut partials1 = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt1];

    let fold_e_rd1 = e_block_shift == 0;
    let mut next_e1 = if fold_e_rd1 {
        vec![ExtElem::ZERO; half0]
    } else {
        Vec::new()
    };
    let mut v_tbls: Vec<Vec<ExtElem>> = (0..k_cnt).map(|_| vec![ExtElem::ZERO; half0]).collect();
    let mut next_w1: Vec<Vec<ExtElem>> = (0..k_cnt).map(|_| vec![ExtElem::ZERO; half0]).collect();

    {
        let mut e_it = if fold_e_rd1 {
            Some(next_e1.chunks_mut(chunk1 * 2))
        } else {
            None
        };
        let mut v_its: Vec<_> = v_tbls
            .iter_mut()
            .map(|v| v.chunks_mut(chunk1 * 2))
            .collect();
        let mut w_its: Vec<_> = next_w1
            .iter_mut()
            .map(|w| w.chunks_mut(chunk1 * 2))
            .collect();
        crate::config::par_scope(|s| {
            for (t, slot) in partials1.iter_mut().enumerate() {
                let start = t * chunk1;
                let end = (start + chunk1).min(half1);
                if start >= end {
                    break;
                }
                let e_dst = e_it.as_mut().map(|it| it.next().unwrap());
                let mut v_dsts: Vec<&mut [ExtElem]> = Vec::with_capacity(k_cnt);
                let mut w_dsts: Vec<&mut [ExtElem]> = Vec::with_capacity(k_cnt);
                for k in 0..k_cnt {
                    v_dsts.push(v_its[k].next().unwrap());
                    w_dsts.push(w_its[k].next().unwrap());
                }
                let e_ref = &e_small;
                let w_ref = &w_tbls;
                let hq = &has_quad;
                let ioq = &is_one_quad;
                let qoe = &quad_off_ext;
                s.spawn(move || {
                    let mut a0 = ExtAcc::ZERO;
                    let mut a2 = ExtAcc::ZERO;
                    let mut a3 = ExtAcc::ZERO;
                    let mut e_dst_opt = e_dst;
                    for loc in 0..(end - start) {
                        let i = start + loc;
                        let i4 = 4 * i;
                        let (e0, e2, e3) = if fold_e_rd1 {
                            let e0 = fold_pair_ext(e_ref[i4], e_ref[i4 + 1], r_prev, fp);
                            let e1 = fold_pair_ext(e_ref[i4 + 2], e_ref[i4 + 3], r_prev, fp);
                            let ed = e_dst_opt.as_deref_mut().unwrap();
                            ed[2 * loc] = e0;
                            ed[2 * loc + 1] = e1;
                            let de = e1.sub(e0, fp);
                            let e2 = e1.add(de, fp);
                            let e3 = e2.add(de, fp);
                            (e0, e2, e3)
                        } else if 1 < e_block_shift {
                            let ev = e_ref[i >> (e_block_shift - 2)];
                            (ev, ev, ev)
                        } else {
                            // 1 == e_block_shift
                            let e0 = e_ref[2 * i];
                            let e1 = e_ref[2 * i + 1];
                            let de = e1.sub(e0, fp);
                            let e2 = e1.add(de, fp);
                            let e3 = e2.add(de, fp);
                            (e0, e2, e3)
                        };

                        let mut q0 = ExtElem::ZERO;
                        let mut q2 = ExtElem::ZERO;
                        let mut q3 = ExtElem::ZERO;
                        let mut any_q = false;
                        for k in 0..k_cnt {
                            let v0 = fold_pair_i64(v_small[k][i4], v_small[k][i4 + 1], r_prev, fp);
                            let v1 =
                                fold_pair_i64(v_small[k][i4 + 2], v_small[k][i4 + 3], r_prev, fp);
                            v_dsts[k][2 * loc] = v0;
                            v_dsts[k][2 * loc + 1] = v1;

                            let w0 = fold_pair_ext(w_ref[k][i4], w_ref[k][i4 + 1], r_prev, fp);
                            let w1 = fold_pair_ext(w_ref[k][i4 + 2], w_ref[k][i4 + 3], r_prev, fp);
                            w_dsts[k][2 * loc] = w0;
                            w_dsts[k][2 * loc + 1] = w1;

                            if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                continue;
                            }
                            let dv = v1.sub(v0, fp);
                            let v2 = v1.add(dv, fp);
                            let v3 = v2.add(dv, fp);

                            if hq[k] {
                                any_q = true;
                                let off = qoe[k];
                                let p0 = if quad_off[k] == 0 {
                                    v0.square(fp)
                                } else {
                                    v0.mul(v0.sub(off, fp), fp)
                                };
                                let p2 = if quad_off[k] == 0 {
                                    v2.square(fp)
                                } else {
                                    v2.mul(v2.sub(off, fp), fp)
                                };
                                let p3 = if quad_off[k] == 0 {
                                    v3.square(fp)
                                } else {
                                    v3.mul(v3.sub(off, fp), fp)
                                };
                                if ioq[k] {
                                    q0 = q0.add(p0, fp);
                                    q2 = q2.add(p2, fp);
                                    q3 = q3.add(p3, fp);
                                } else {
                                    let qs = quad_scale[k];
                                    q0 = q0.add(qs.mul(p0, fp), fp);
                                    q2 = q2.add(qs.mul(p2, fp), fp);
                                    q3 = q3.add(qs.mul(p3, fp), fp);
                                }
                            }

                            let dw = w1.sub(w0, fp);
                            let w2 = w1.add(dw, fp);
                            let w3 = w2.add(dw, fp);
                            a0.add_assign(w0.mul(v0, fp), fp.deg);
                            a2.add_assign(w2.mul(v2, fp), fp.deg);
                            a3.add_assign(w3.mul(v3, fp), fp.deg);
                        }
                        if any_q {
                            a0.add_assign(e0.mul(q0, fp), fp.deg);
                            a2.add_assign(e2.mul(q2, fp), fp.deg);
                            a3.add_assign(e3.mul(q3, fp), fp.deg);
                        }
                    }
                    *slot = (a0, a2, a3);
                });
            }
        });
    }
    if fold_e_rd1 {
        e_small = next_e1;
    }
    // Immediately release full-size `w_tbls` (cuts peak RAM in half!)
    w_tbls = next_w1;

    let mut t0 = ExtAcc::ZERO;
    let mut t2 = ExtAcc::ZERO;
    let mut t3 = ExtAcc::ZERO;
    for (a0, a2, a3) in &partials1 {
        t0.add_acc(a0, fp.deg);
        t2.add_acc(a2, fp.deg);
        t3.add_acc(a3, fp.deg);
    }
    let g0 = t0.finalize(fp);
    let g2 = t2.finalize(fp);
    let g3 = t3.finalize(fp);
    tr.absorb_ext(label, &g0, fp);
    tr.absorb_ext(label, &g2, fp);
    tr.absorb_ext(label, &g3, fp);
    r_prev = tr.challenge_ext(label, fp);
    rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
    challenges.push(r_prev);

    // --- ROUNDS 2 .. n_vars - 1 (FUSED: folds Round `rd-1` directly while accumulating Round `rd`!) ---
    for rd in 2..n_vars {
        let cur_len = v_tbls[0].len() / 2; // length after folding rd-1
        let half = cur_len / 2; // pairs in round `rd`
        let nt = num_threads_for(half);
        let chunk = half.div_ceil(nt);
        let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt];

        let fold_e = rd > e_block_shift;
        let mut next_e = if fold_e {
            vec![ExtElem::ZERO; cur_len]
        } else {
            Vec::new()
        };
        let mut next_v: Vec<Vec<ExtElem>> =
            (0..k_cnt).map(|_| vec![ExtElem::ZERO; cur_len]).collect();
        let mut next_w: Vec<Vec<ExtElem>> =
            (0..k_cnt).map(|_| vec![ExtElem::ZERO; cur_len]).collect();

        {
            let mut e_it = if fold_e {
                Some(next_e.chunks_mut(chunk * 2))
            } else {
                None
            };
            let mut v_its: Vec<_> = next_v.iter_mut().map(|v| v.chunks_mut(chunk * 2)).collect();
            let mut w_its: Vec<_> = next_w.iter_mut().map(|w| w.chunks_mut(chunk * 2)).collect();
            crate::config::par_scope(|s| {
                for (t, slot) in partials.iter_mut().enumerate() {
                    let start = t * chunk;
                    let end = (start + chunk).min(half);
                    if start >= end {
                        break;
                    }
                    let e_dst = e_it.as_mut().map(|it| it.next().unwrap());
                    let mut v_dsts: Vec<&mut [ExtElem]> = Vec::with_capacity(k_cnt);
                    let mut w_dsts: Vec<&mut [ExtElem]> = Vec::with_capacity(k_cnt);
                    for k in 0..k_cnt {
                        v_dsts.push(v_its[k].next().unwrap());
                        w_dsts.push(w_its[k].next().unwrap());
                    }
                    let e_ref = &e_small;
                    let v_ref = &v_tbls;
                    let w_ref = &w_tbls;
                    let hq = &has_quad;
                    let ioq = &is_one_quad;
                    let qoe = &quad_off_ext;
                    s.spawn(move || {
                        let mut a0 = ExtAcc::ZERO;
                        let mut a2 = ExtAcc::ZERO;
                        let mut a3 = ExtAcc::ZERO;
                        let mut e_dst_opt = e_dst;
                        for loc in 0..(end - start) {
                            let i = start + loc;
                            let i4 = 4 * i;
                            let (e0, e2, e3) = if fold_e {
                                let e0 = fold_pair_ext(e_ref[i4], e_ref[i4 + 1], r_prev, fp);
                                let e1 = fold_pair_ext(e_ref[i4 + 2], e_ref[i4 + 3], r_prev, fp);
                                let ed = e_dst_opt.as_deref_mut().unwrap();
                                ed[2 * loc] = e0;
                                ed[2 * loc + 1] = e1;
                                let de = e1.sub(e0, fp);
                                let e2 = e1.add(de, fp);
                                let e3 = e2.add(de, fp);
                                (e0, e2, e3)
                            } else if rd < e_block_shift {
                                let ev = e_ref[i >> (e_block_shift - 1 - rd)];
                                (ev, ev, ev)
                            } else {
                                // rd == e_block_shift
                                let e0 = e_ref[2 * i];
                                let e1 = e_ref[2 * i + 1];
                                let de = e1.sub(e0, fp);
                                let e2 = e1.add(de, fp);
                                let e3 = e2.add(de, fp);
                                (e0, e2, e3)
                            };

                            let mut q0 = ExtElem::ZERO;
                            let mut q2 = ExtElem::ZERO;
                            let mut q3 = ExtElem::ZERO;
                            let mut any_q = false;
                            for k in 0..k_cnt {
                                let v0 = fold_pair_ext(v_ref[k][i4], v_ref[k][i4 + 1], r_prev, fp);
                                let v1 =
                                    fold_pair_ext(v_ref[k][i4 + 2], v_ref[k][i4 + 3], r_prev, fp);
                                v_dsts[k][2 * loc] = v0;
                                v_dsts[k][2 * loc + 1] = v1;

                                let w0 = fold_pair_ext(w_ref[k][i4], w_ref[k][i4 + 1], r_prev, fp);
                                let w1 =
                                    fold_pair_ext(w_ref[k][i4 + 2], w_ref[k][i4 + 3], r_prev, fp);
                                w_dsts[k][2 * loc] = w0;
                                w_dsts[k][2 * loc + 1] = w1;

                                if v0 == ExtElem::ZERO && v1 == ExtElem::ZERO {
                                    continue;
                                }
                                let dv = v1.sub(v0, fp);
                                let v2 = v1.add(dv, fp);
                                let v3 = v2.add(dv, fp);

                                if hq[k] {
                                    any_q = true;
                                    let off = qoe[k];
                                    let p0 = if quad_off[k] == 0 {
                                        v0.square(fp)
                                    } else {
                                        v0.mul(v0.sub(off, fp), fp)
                                    };
                                    let p2 = if quad_off[k] == 0 {
                                        v2.square(fp)
                                    } else {
                                        v2.mul(v2.sub(off, fp), fp)
                                    };
                                    let p3 = if quad_off[k] == 0 {
                                        v3.square(fp)
                                    } else {
                                        v3.mul(v3.sub(off, fp), fp)
                                    };
                                    if ioq[k] {
                                        q0 = q0.add(p0, fp);
                                        q2 = q2.add(p2, fp);
                                        q3 = q3.add(p3, fp);
                                    } else {
                                        let qs = quad_scale[k];
                                        q0 = q0.add(qs.mul(p0, fp), fp);
                                        q2 = q2.add(qs.mul(p2, fp), fp);
                                        q3 = q3.add(qs.mul(p3, fp), fp);
                                    }
                                }

                                let dw = w1.sub(w0, fp);
                                let w2 = w1.add(dw, fp);
                                let w3 = w2.add(dw, fp);
                                a0.add_assign(w0.mul(v0, fp), fp.deg);
                                a2.add_assign(w2.mul(v2, fp), fp.deg);
                                a3.add_assign(w3.mul(v3, fp), fp.deg);
                            }
                            if any_q {
                                a0.add_assign(e0.mul(q0, fp), fp.deg);
                                a2.add_assign(e2.mul(q2, fp), fp.deg);
                                a3.add_assign(e3.mul(q3, fp), fp.deg);
                            }
                        }
                        *slot = (a0, a2, a3);
                    });
                }
            });
        }
        if fold_e {
            e_small = next_e;
        }
        v_tbls = next_v;
        w_tbls = next_w;

        let mut t0 = ExtAcc::ZERO;
        let mut t2 = ExtAcc::ZERO;
        let mut t3 = ExtAcc::ZERO;
        for (a0, a2, a3) in &partials {
            t0.add_acc(a0, fp.deg);
            t2.add_acc(a2, fp.deg);
            t3.add_acc(a3, fp.deg);
        }
        let g0 = t0.finalize(fp);
        let g2 = t2.finalize(fp);
        let g3 = t3.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        tr.absorb_ext(label, &g3, fp);
        r_prev = tr.challenge_ext(label, fp);
        rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
        challenges.push(r_prev);
    }

    // Final 2-element fold of each `v_tbls[k]` with the last round's challenge `r_prev`!
    let final_v: Vec<ExtElem> = v_tbls
        .into_iter()
        .map(|vt| fold_pair_ext(vt[0], vt[1], r_prev, fp))
        .collect();
    (UnifiedSumcheckProof { rounds, final_v }, challenges)
}

/// Verify the unified single-stage batched degree-3 sumcheck.
pub fn verify_unified_rounds(
    claim: ExtElem,
    expected_rounds: usize,
    proof: &UnifiedSumcheckProof,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<ExtElem>, ExtElem), &'static str> {
    if proof.rounds.len() != expected_rounds {
        return Err("unified sumcheck round count mismatch");
    }
    let mut cur = claim;
    let mut challenges = Vec::with_capacity(expected_rounds);
    for rd in &proof.rounds {
        tr.absorb_ext(label, &rd.g0, fp);
        tr.absorb_ext(label, &rd.g2, fp);
        tr.absorb_ext(label, &rd.g3, fp);
        let r = tr.challenge_ext(label, fp);
        let g1 = cur.sub(rd.g0, fp);
        cur = eval_deg3(rd.g0, g1, rd.g2, rd.g3, r, fp);
        challenges.push(r);
    }
    Ok((challenges, cur))
}

/// Parallel fused-fold small-value degree-2 sumcheck: `sum_x a[x] * b_small[x] = claim`.
pub fn prove_deg2_small(
    mut a: Vec<ExtElem>,
    b_small: &[i64],
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2, Vec<ExtElem>) {
    assert_eq!(a.len(), b_small.len());
    assert!(a.len().is_power_of_two() && a.len() >= 2);
    let n_vars = a.len().trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(n_vars);
    let mut challenges = Vec::with_capacity(n_vars);

    // Round 0: small-value fast path!
    let half0 = a.len() / 2;
    let nt0 = num_threads_for(half0);
    let chunk0 = half0.div_ceil(nt0);
    let mut partial0 = vec![(ExtAcc::ZERO, ExtAcc::ZERO); nt0];
    crate::config::par_scope(|s| {
        for (t, slot) in partial0.iter_mut().enumerate() {
            let start = t * chunk0;
            let end = (start + chunk0).min(half0);
            let ar = &a;
            s.spawn(move || {
                let mut a0 = ExtAcc::ZERO;
                let mut a2 = ExtAcc::ZERO;
                for i in start..end {
                    let x0 = ar[2 * i];
                    let x1 = ar[2 * i + 1];
                    if x0 == ExtElem::ZERO && x1 == ExtElem::ZERO {
                        continue;
                    }
                    let y0 = b_small[2 * i];
                    let y1 = b_small[2 * i + 1];
                    if y0 != 0 && x0 != ExtElem::ZERO {
                        a0.add_scaled_i64(x0, y0, fp);
                    }
                    let y2 = y1 + (y1 - y0);
                    if y2 != 0 {
                        let x2 = x1.add(x1, fp).sub(x0, fp);
                        a2.add_scaled_i64(x2, y2, fp);
                    }
                }
                *slot = (a0, a2);
            });
        }
    });
    let mut t0 = ExtAcc::ZERO;
    let mut t2 = ExtAcc::ZERO;
    for (a0, a2) in &partial0 {
        t0.add_acc(a0, fp.deg);
        t2.add_acc(a2, fp.deg);
    }
    let g0 = t0.finalize(fp);
    let g2 = t2.finalize(fp);
    tr.absorb_ext(label, &g0, fp);
    tr.absorb_ext(label, &g2, fp);
    let mut r_prev = tr.challenge_ext(label, fp);
    rounds.push(SumcheckRoundDeg2 { g0, g2 });
    challenges.push(r_prev);

    if n_vars == 1 {
        let fa = fold_pair_ext(a[0], a[1], r_prev, fp);
        let fb = fold_pair_i64(b_small[0], b_small[1], r_prev, fp);
        tr.absorb_ext(label, &fa, fp);
        return (
            SumcheckProofDeg2 {
                rounds,
                final_a: fa,
                final_b: fb,
            },
            challenges,
        );
    }

    // Round 1 (fused with Round 0's fold!)
    let half1 = half0 / 2;
    let nt1 = num_threads_for(half1);
    let chunk1 = half1.div_ceil(nt1);
    let mut partials1 = vec![(ExtAcc::ZERO, ExtAcc::ZERO); nt1];
    let mut next_a = vec![ExtElem::ZERO; half0];
    let mut b = vec![ExtElem::ZERO; half0];
    crate::config::par_scope(|s| {
        for (t, ((a_dst, b_dst), slot)) in next_a
            .chunks_mut(chunk1 * 2)
            .zip(b.chunks_mut(chunk1 * 2))
            .zip(partials1.iter_mut())
            .enumerate()
        {
            let start = t * chunk1;
            let cnt = a_dst.len() / 2;
            let ar = &a;
            s.spawn(move || {
                let mut a0 = ExtAcc::ZERO;
                let mut a2 = ExtAcc::ZERO;
                for loc in 0..cnt {
                    let i4 = 4 * (start + loc);
                    let x0 = fold_pair_ext(ar[i4], ar[i4 + 1], r_prev, fp);
                    let x1 = fold_pair_ext(ar[i4 + 2], ar[i4 + 3], r_prev, fp);
                    let y0 = fold_pair_i64(b_small[i4], b_small[i4 + 1], r_prev, fp);
                    let y1 = fold_pair_i64(b_small[i4 + 2], b_small[i4 + 3], r_prev, fp);
                    a_dst[2 * loc] = x0;
                    a_dst[2 * loc + 1] = x1;
                    b_dst[2 * loc] = y0;
                    b_dst[2 * loc + 1] = y1;
                    if x0 != ExtElem::ZERO || x1 != ExtElem::ZERO {
                        if x0 != ExtElem::ZERO && y0 != ExtElem::ZERO {
                            a0.add_assign(x0.mul(y0, fp), fp.deg);
                        }
                        let x2 = x1.add(x1, fp).sub(x0, fp);
                        let y2 = y1.add(y1, fp).sub(y0, fp);
                        a2.add_assign(x2.mul(y2, fp), fp.deg);
                    }
                }
                *slot = (a0, a2);
            });
        }
    });
    a = next_a;
    let mut t0 = ExtAcc::ZERO;
    let mut t2 = ExtAcc::ZERO;
    for (a0, a2) in &partials1 {
        t0.add_acc(a0, fp.deg);
        t2.add_acc(a2, fp.deg);
    }
    let g0 = t0.finalize(fp);
    let g2 = t2.finalize(fp);
    tr.absorb_ext(label, &g0, fp);
    tr.absorb_ext(label, &g2, fp);
    r_prev = tr.challenge_ext(label, fp);
    rounds.push(SumcheckRoundDeg2 { g0, g2 });
    challenges.push(r_prev);

    // Rounds 2 .. n_vars - 1 (fused!)
    for _ in 2..n_vars {
        let cur_len = a.len() / 2;
        let half = cur_len / 2;
        let nt = num_threads_for(half);
        let chunk = half.div_ceil(nt);
        let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO); nt];
        let mut na = vec![ExtElem::ZERO; cur_len];
        let mut nb = vec![ExtElem::ZERO; cur_len];
        crate::config::par_scope(|s| {
            for (t, ((a_dst, b_dst), slot)) in na
                .chunks_mut(chunk * 2)
                .zip(nb.chunks_mut(chunk * 2))
                .zip(partials.iter_mut())
                .enumerate()
            {
                let start = t * chunk;
                let cnt = a_dst.len() / 2;
                let ar = &a;
                let br = &b;
                s.spawn(move || {
                    let mut a0 = ExtAcc::ZERO;
                    let mut a2 = ExtAcc::ZERO;
                    for loc in 0..cnt {
                        let i4 = 4 * (start + loc);
                        let x0 = fold_pair_ext(ar[i4], ar[i4 + 1], r_prev, fp);
                        let x1 = fold_pair_ext(ar[i4 + 2], ar[i4 + 3], r_prev, fp);
                        let y0 = fold_pair_ext(br[i4], br[i4 + 1], r_prev, fp);
                        let y1 = fold_pair_ext(br[i4 + 2], br[i4 + 3], r_prev, fp);
                        a_dst[2 * loc] = x0;
                        a_dst[2 * loc + 1] = x1;
                        b_dst[2 * loc] = y0;
                        b_dst[2 * loc + 1] = y1;
                        a0.add_assign(x0.mul(y0, fp), fp.deg);
                        let x2 = x1.add(x1, fp).sub(x0, fp);
                        let y2 = y1.add(y1, fp).sub(y0, fp);
                        a2.add_assign(x2.mul(y2, fp), fp.deg);
                    }
                    *slot = (a0, a2);
                });
            }
        });
        a = na;
        b = nb;
        let mut t0 = ExtAcc::ZERO;
        let mut t2 = ExtAcc::ZERO;
        for (a0, a2) in &partials {
            t0.add_acc(a0, fp.deg);
            t2.add_acc(a2, fp.deg);
        }
        let g0 = t0.finalize(fp);
        let g2 = t2.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        r_prev = tr.challenge_ext(label, fp);
        rounds.push(SumcheckRoundDeg2 { g0, g2 });
        challenges.push(r_prev);
    }

    let fa = fold_pair_ext(a[0], a[1], r_prev, fp);
    let fb = fold_pair_ext(b[0], b[1], r_prev, fp);
    tr.absorb_ext(label, &fa, fp);
    (
        SumcheckProofDeg2 {
            rounds,
            final_a: fa,
            final_b: fb,
        },
        challenges,
    )
}

/// Parallel degree-2 sumcheck: `sum_x a[x] * b[x] = claim`.
pub fn prove_deg2(
    mut a: Vec<ExtElem>,
    mut b: Vec<ExtElem>,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2, Vec<ExtElem>) {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_power_of_two());
    let n_vars = a.len().trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(n_vars);
    let mut challenges = Vec::with_capacity(n_vars);

    for _ in 0..n_vars {
        let half = a.len() / 2;
        let nt = num_threads_for(half);
        let chunk = half.div_ceil(nt);
        let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO); nt];
        crate::config::par_scope(|s| {
            for (t, slot) in partials.iter_mut().enumerate() {
                let start = t * chunk;
                let end = (start + chunk).min(half);
                let ar = &a;
                let br = &b;
                s.spawn(move || {
                    let mut a0 = ExtAcc::ZERO;
                    let mut a2 = ExtAcc::ZERO;
                    for i in start..end {
                        let x0 = ar[2 * i];
                        let x1 = ar[2 * i + 1];
                        let y0 = br[2 * i];
                        let y1 = br[2 * i + 1];
                        a0.add_assign(x0.mul(y0, fp), fp.deg);
                        let x2 = x1.add(x1, fp).sub(x0, fp);
                        let y2 = y1.add(y1, fp).sub(y0, fp);
                        a2.add_assign(x2.mul(y2, fp), fp.deg);
                    }
                    *slot = (a0, a2);
                });
            }
        });
        let mut t0 = ExtAcc::ZERO;
        let mut t2 = ExtAcc::ZERO;
        for (a0, a2) in &partials {
            t0.add_acc(a0, fp.deg);
            t2.add_acc(a2, fp.deg);
        }
        let g0 = t0.finalize(fp);
        let g2 = t2.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        let r = tr.challenge_ext(label, fp);
        rounds.push(SumcheckRoundDeg2 { g0, g2 });
        challenges.push(r);
        let mut folded = fold_many_ext_par(&[&a, &b], r, fp).into_iter();
        a = folded.next().unwrap();
        b = folded.next().unwrap();
    }
    tr.absorb_ext(label, &a[0], fp);
    (
        SumcheckProofDeg2 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        challenges,
    )
}

pub fn verify_deg2(
    claim: ExtElem,
    expected_rounds: usize,
    proof: &SumcheckProofDeg2,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<Vec<ExtElem>, &'static str> {
    if proof.rounds.len() != expected_rounds {
        return Err("sumcheck deg-2 round count mismatch");
    }
    let mut cur = claim;
    let mut challenges = Vec::with_capacity(expected_rounds);
    for rd in &proof.rounds {
        tr.absorb_ext(label, &rd.g0, fp);
        tr.absorb_ext(label, &rd.g2, fp);
        let r = tr.challenge_ext(label, fp);
        let g1 = cur.sub(rd.g0, fp);
        cur = eval_deg2(rd.g0, g1, rd.g2, r, fp);
        challenges.push(r);
    }
    if proof.final_b.is_zero(fp) {
        return Err("sumcheck deg-2 degenerate zero final_b");
    }
    if proof.final_a.mul(proof.final_b, fp) != cur {
        return Err("sumcheck deg-2 terminal check failed");
    }
    tr.absorb_ext(label, &proof.final_a, fp);
    Ok(challenges)
}

pub fn prove_deg3(
    mut e: Vec<ExtElem>,
    mut a: Vec<ExtElem>,
    mut b: Vec<ExtElem>,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg3, Vec<ExtElem>) {
    assert_eq!(e.len(), a.len());
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_power_of_two());
    let n_vars = a.len().trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(n_vars);
    let mut challenges = Vec::with_capacity(n_vars);

    for _ in 0..n_vars {
        let half = a.len() / 2;
        let nt = num_threads_for(half);
        let chunk = half.div_ceil(nt);
        let mut partials = vec![(ExtAcc::ZERO, ExtAcc::ZERO, ExtAcc::ZERO); nt];
        crate::config::par_scope(|s| {
            for (t, slot) in partials.iter_mut().enumerate() {
                let start = t * chunk;
                let end = (start + chunk).min(half);
                let er = &e;
                let ar = &a;
                let br = &b;
                s.spawn(move || {
                    let mut a0 = ExtAcc::ZERO;
                    let mut a2 = ExtAcc::ZERO;
                    let mut a3 = ExtAcc::ZERO;
                    for i in start..end {
                        let e0 = er[2 * i];
                        let e1 = er[2 * i + 1];
                        let x0 = ar[2 * i];
                        let x1 = ar[2 * i + 1];
                        let y0 = br[2 * i];
                        let y1 = br[2 * i + 1];
                        a0.add_assign(e0.mul(x0, fp).mul(y0, fp), fp.deg);
                        let de = e1.sub(e0, fp);
                        let dx = x1.sub(x0, fp);
                        let dy = y1.sub(y0, fp);
                        let e2 = e1.add(de, fp);
                        let x2 = x1.add(dx, fp);
                        let y2 = y1.add(dy, fp);
                        a2.add_assign(e2.mul(x2, fp).mul(y2, fp), fp.deg);
                        let e3 = e2.add(de, fp);
                        let x3 = x2.add(dx, fp);
                        let y3 = y2.add(dy, fp);
                        a3.add_assign(e3.mul(x3, fp).mul(y3, fp), fp.deg);
                    }
                    *slot = (a0, a2, a3);
                });
            }
        });
        let mut t0 = ExtAcc::ZERO;
        let mut t2 = ExtAcc::ZERO;
        let mut t3 = ExtAcc::ZERO;
        for (a0, a2, a3) in &partials {
            t0.add_acc(a0, fp.deg);
            t2.add_acc(a2, fp.deg);
            t3.add_acc(a3, fp.deg);
        }
        let g0 = t0.finalize(fp);
        let g2 = t2.finalize(fp);
        let g3 = t3.finalize(fp);
        tr.absorb_ext(label, &g0, fp);
        tr.absorb_ext(label, &g2, fp);
        tr.absorb_ext(label, &g3, fp);
        let r = tr.challenge_ext(label, fp);
        rounds.push(SumcheckRoundDeg3 { g0, g2, g3 });
        challenges.push(r);
        let mut folded = fold_many_ext_par(&[&e, &a, &b], r, fp).into_iter();
        e = folded.next().unwrap();
        a = folded.next().unwrap();
        b = folded.next().unwrap();
    }
    (
        SumcheckProofDeg3 {
            rounds,
            final_e: e[0],
            final_a: a[0],
            final_b: b[0],
        },
        challenges,
    )
}

pub fn verify_deg3(
    claim: ExtElem,
    expected_rounds: usize,
    proof: &SumcheckProofDeg3,
    fp: ExtFieldParams,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<Vec<ExtElem>, &'static str> {
    if proof.rounds.len() != expected_rounds {
        return Err("sumcheck deg-3 round count mismatch");
    }
    let mut cur = claim;
    let mut challenges = Vec::with_capacity(expected_rounds);
    for rd in &proof.rounds {
        tr.absorb_ext(label, &rd.g0, fp);
        tr.absorb_ext(label, &rd.g2, fp);
        tr.absorb_ext(label, &rd.g3, fp);
        let r = tr.challenge_ext(label, fp);
        let g1 = cur.sub(rd.g0, fp);
        cur = eval_deg3(rd.g0, g1, rd.g2, rd.g3, r, fp);
        challenges.push(r);
    }
    if proof.final_e.mul(proof.final_a, fp).mul(proof.final_b, fp) != cur {
        return Err("sumcheck deg-3 terminal check failed");
    }
    Ok(challenges)
}

pub fn eval_mle_lsb(mut f: Vec<ExtElem>, r: &[ExtElem], fp: ExtFieldParams) -> ExtElem {
    for &ri in r {
        f = fold_table_par(&f, ri, fp);
    }
    f[0]
}

pub fn eval_eq_lsb(tau: &[ExtElem], r: &[ExtElem], fp: ExtFieldParams) -> ExtElem {
    assert_eq!(tau.len(), r.len());
    let one = ExtElem::one();
    let mut acc = one;
    for i in 0..tau.len() {
        let t = tau[i];
        let ri = r[i];
        let term = t
            .mul(ri, fp)
            .add(one.sub(t, fp).mul(one.sub(ri, fp), fp), fp);
        acc = acc.mul(term, fp);
    }
    acc
}

/// Parallel LSB-first equality table `eq(tau, x)` for all `x in {0,1}^{tau.len()}`.
pub fn build_eq_table_lsb(tau: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
    let mut exact = vec![ExtElem::one()];
    for &ti in tau.iter().rev() {
        let cur_len = exact.len();
        if cur_len < 2048 || crate::config::num_threads() <= 1 {
            let mut next = Vec::with_capacity(cur_len * 2);
            for &v in &exact {
                let vt = v.mul(ti, fp);
                next.push(v.sub(vt, fp));
                next.push(vt);
            }
            exact = next;
        } else {
            let nt = crate::config::num_threads().min(cur_len / 512).max(1);
            let chunk = cur_len.div_ceil(nt);
            let mut next = vec![ExtElem::ZERO; cur_len * 2];
            crate::config::par_scope(|s| {
                for (t, dst) in next.chunks_mut(chunk * 2).enumerate() {
                    let start = t * chunk;
                    let src = &exact;
                    s.spawn(move || {
                        let cnt = dst.len() / 2;
                        for loc in 0..cnt {
                            let v = src[start + loc];
                            let vt = v.mul(ti, fp);
                            dst[2 * loc] = v.sub(vt, fp);
                            dst[2 * loc + 1] = vt;
                        }
                    });
                }
            });
            exact = next;
        }
    }
    exact
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unified_small_sumcheck() {
        let fp = ExtFieldParams::F_12289;
        let n = 128;
        let v0: Vec<i64> = (0..n).map(|i| (i & 1) as i64).collect();
        let v1: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 41) - 20).collect();
        let mut tp = Transcript::new(b"test_uni");
        let tau = tp.challenge_ext_vec(b"tau", 7, fp);
        let e_tbl = build_eq_table_lsb(&tau, fp);
        let w0: Vec<ExtElem> = (0..n)
            .map(|i| ExtElem::from_base((i * 11 + 3) as u32, fp))
            .collect();
        let w1: Vec<ExtElem> = (0..n)
            .map(|i| ExtElem::from_base((i * 23 + 5) as u32, fp))
            .collect();
        let qs = [ExtElem::from_base(7, fp), ExtElem::from_base(13, fp)];
        let qoff = [1i64, 0i64]; // v0*(v0-1) + v1^2

        let mut claim = ExtElem::ZERO;
        for i in 0..n {
            let q = qs[0]
                .scale_i64(v0[i] * (v0[i] - 1), fp)
                .add(qs[1].scale_i64(v1[i] * v1[i], fp), fp);
            claim = claim
                .add(e_tbl[i].mul(q, fp), fp)
                .add(w0[i].scale_i64(v0[i], fp), fp)
                .add(w1[i].scale_i64(v1[i], fp), fp);
        }

        let (pf, ch_p) = prove_unified_small(
            e_tbl,
            &[&v0, &v1],
            vec![w0.clone(), w1.clone()],
            &qs,
            &qoff,
            fp,
            &mut tp,
            b"uni",
        );

        let mut tv = Transcript::new(b"test_uni");
        let tau_v = tv.challenge_ext_vec(b"tau", 7, fp);
        let (ch_v, expected_term) =
            verify_unified_rounds(claim, 7, &pf, fp, &mut tv, b"uni").unwrap();
        assert_eq!(ch_p, ch_v);
        let e_ev = eval_eq_lsb(&tau_v, &ch_v, fp);
        let w0_ev = eval_mle_lsb(w0.clone(), &ch_v, fp);
        let w1_ev = eval_mle_lsb(w1.clone(), &ch_v, fp);
        let v0_ev = pf.final_v[0];
        let v1_ev = pf.final_v[1];
        let got_term = e_ev
            .mul(
                qs[0]
                    .mul(v0_ev.mul(v0_ev.sub(ExtElem::one(), fp), fp), fp)
                    .add(qs[1].mul(v1_ev.square(fp), fp), fp),
                fp,
            )
            .add(w0_ev.mul(v0_ev, fp), fp)
            .add(w1_ev.mul(v1_ev, fp), fp);
        assert_eq!(got_term, expected_term);

        // Also test block-constant `e_block_shift = 3` (blocks of 8) matches full expanded `e_tbl` bit-for-bit!
        let mut tp_b1 = Transcript::new(b"test_uni_blk");
        let tau_blk = tp_b1.challenge_ext_vec(b"tau", 4, fp);
        let e_blk = build_eq_table_lsb(&tau_blk, fp);
        let mut e_full = vec![ExtElem::ZERO; n];
        for i in 0..16 {
            e_full[i * 8..(i + 1) * 8].fill(e_blk[i]);
        }
        let one = ExtElem::one();
        let (pf_full, ch_full) = prove_unified_small(
            e_full,
            &[&v0, &v1],
            vec![w0.clone(), w1.clone()],
            &[one, one],
            &[0, 0],
            fp,
            &mut tp_b1,
            b"blk",
        );
        let mut tp_b2 = Transcript::new(b"test_uni_blk");
        let _ = tp_b2.challenge_ext_vec(b"tau", 4, fp);
        let (pf_blk, ch_blk) = prove_unified_small_blocked(
            e_blk,
            3,
            &[&v0, &v1],
            vec![w0, w1],
            &[one, one],
            &[0, 0],
            fp,
            &mut tp_b2,
            b"blk",
        );
        assert_eq!(ch_full, ch_blk);
        assert_eq!(pf_full.final_v, pf_blk.final_v);
    }

    #[test]
    fn test_sumcheck_deg2_and_deg3_honest_and_sound() {
        let fp = ExtFieldParams::F_12289;
        let n = 64;
        let a: Vec<ExtElem> = (0..n)
            .map(|i| ExtElem::from_base((i * 13 + 7) as u32, fp))
            .collect();
        let b_i64: Vec<i64> = (0..n).map(|i| ((i as i64 * 29) % 500) - 250).collect();
        let b: Vec<ExtElem> = b_i64.iter().map(|&v| ExtElem::from_i64(v, fp)).collect();

        let mut claim2 = ExtElem::ZERO;
        for i in 0..n {
            claim2 = claim2.add(a[i].mul(b[i], fp), fp);
        }
        let mut tp = Transcript::new(b"sc2");
        let (proof2, chal_p) = prove_deg2(a.clone(), b.clone(), fp, &mut tp, b"r2");
        let mut tv = Transcript::new(b"sc2");
        let chal_v = verify_deg2(claim2, 6, &proof2, fp, &mut tv, b"r2").unwrap();
        assert_eq!(chal_p, chal_v);
        assert_eq!(proof2.final_a, eval_mle_lsb(a.clone(), &chal_v, fp));
        assert_eq!(proof2.final_b, eval_mle_lsb(b.clone(), &chal_v, fp));

        // Verify fused prove_deg2_small matches prove_deg2 bit-for-bit!
        let mut tps = Transcript::new(b"sc2");
        let (proof2s, chal_ps) = prove_deg2_small(a.clone(), &b_i64, fp, &mut tps, b"r2");
        assert_eq!(chal_ps, chal_p);
        assert_eq!(proof2s.final_a, proof2.final_a);
        assert_eq!(proof2s.final_b, proof2.final_b);

        let mut tv_bad = Transcript::new(b"sc2");
        assert!(
            verify_deg2(
                claim2.add(ExtElem::one(), fp),
                6,
                &proof2,
                fp,
                &mut tv_bad,
                b"r2"
            )
            .is_err()
        );

        let mut t3p = Transcript::new(b"sc3");
        let tau = t3p.challenge_ext_vec(b"tau", 6, fp);
        let eq_tbl = build_eq_table_lsb(&tau, fp);
        let mut claim3 = ExtElem::ZERO;
        for i in 0..n {
            claim3 = claim3.add(eq_tbl[i].mul(a[i], fp).mul(b[i], fp), fp);
        }
        let (proof3, c3p) = prove_deg3(eq_tbl, a.clone(), b.clone(), fp, &mut t3p, b"r3");
        let mut t3v = Transcript::new(b"sc3");
        let tau_v = t3v.challenge_ext_vec(b"tau", 6, fp);
        let c3v = verify_deg3(claim3, 6, &proof3, fp, &mut t3v, b"r3").unwrap();
        assert_eq!(c3p, c3v);
        assert_eq!(proof3.final_e, eval_eq_lsb(&tau_v, &c3v, fp));
    }
}
