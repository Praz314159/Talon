//! Structured Kane–Nelson projection kernels and deferred sumcheck over `Gl2`.

use super::arith::*;
use super::sumcheck::build_eq_table_gl2_lsb;
use crate::projections::structured::{KaneNelsonMatrix, SknProjection, StructuredKaneNelson};

// =============================================================================
// Goldilocks F_{p^2} Structured Kane-Nelson Verifier & Deferred Prover Helpers
// =============================================================================

pub fn kn_apply_gl2(mat: &KaneNelsonMatrix, inp: &[Gl2]) -> Vec<Gl2> {
    debug_assert_eq!(inp.len(), mat.n_in);
    let s = mat.s;
    let nt = crate::config::num_threads();
    if mat.n_in >= 2048 && nt > 1 {
        let n_chunks = nt.min(6).min(mat.n_in / 1024).max(1);
        let chunk = mat.n_in.div_ceil(n_chunks);
        let partials: Vec<Vec<Gl2Acc>> = crate::config::par_map_range(n_chunks, |t| {
            let c0 = t * chunk;
            let c1 = (c0 + chunk).min(mat.n_in);
            let mut acc = vec![Gl2Acc::ZERO; mat.n_out];
            for col in c0..c1 {
                let v = inp[col];
                if v.is_zero() {
                    continue;
                }
                let neg_v = v.neg();
                let base = col * s;
                for b in 0..s {
                    let r = mat.row_idx[base + b] as usize;
                    if mat.signs[base + b] > 0 {
                        acc[r].add_assign(v);
                    } else {
                        acc[r].add_assign(neg_v);
                    }
                }
            }
            acc
        });
        let mut tot = vec![Gl2Acc::ZERO; mat.n_out];
        for p in &partials {
            for r in 0..mat.n_out {
                tot[r].add_acc(&p[r]);
            }
        }
        return tot.into_iter().map(|a| a.finalize()).collect();
    }
    let mut acc = vec![Gl2Acc::ZERO; mat.n_out];
    for col in 0..mat.n_in {
        let v = inp[col];
        if v.is_zero() {
            continue;
        }
        let neg_v = v.neg();
        let base = col * s;
        for b in 0..s {
            let r = mat.row_idx[base + b] as usize;
            if mat.signs[base + b] > 0 {
                acc[r].add_assign(v);
            } else {
                acc[r].add_assign(neg_v);
            }
        }
    }
    acc.into_iter().map(|a| a.finalize()).collect()
}

pub fn kn_apply_transpose_gl2(mat: &KaneNelsonMatrix, y: &[Gl2], y_neg: &[Gl2], out: &mut [Gl2]) {
    debug_assert_eq!(y.len(), mat.n_out);
    debug_assert_eq!(out.len(), mat.n_in);
    let s = mat.s;
    for col in 0..mat.n_in {
        let mut acc = Gl2Acc::ZERO;
        let base = col * s;
        for b in 0..s {
            let r = mat.row_idx[base + b] as usize;
            if mat.signs[base + b] > 0 {
                acc.add_assign(y[r]);
            } else {
                acc.add_assign(y_neg[r]);
            }
        }
        out[col] = acc.finalize();
    }
}

pub fn skn_eval_basis_gl2(skn: &StructuredKaneNelson, ch: &[Gl2]) -> Vec<Gl2> {
    assert_eq!(ch.len(), skn.total_len.trailing_zeros() as usize);
    let mut bit_off = 0usize;
    let log_j0 = skn.stage_j[0].trailing_zeros() as usize;
    let eq0 = build_eq_table_gl2_lsb(&ch[bit_off..bit_off + log_j0]);
    bit_off += log_j0;
    let mut cur = kn_apply_gl2(&skn.stages[0], &eq0);

    for t in 1..skn.stages.len() {
        let jt = skn.stage_j[t];
        let log_jt = jt.trailing_zeros() as usize;
        let eq_t = build_eq_table_gl2_lsb(&ch[bit_off..bit_off + log_jt]);
        bit_off += log_jt;
        let c_in = cur.len();
        let mut tensored = vec![Gl2::ZERO; jt * c_in];
        if jt * c_in >= 2048 && crate::config::num_threads() > 1 {
            crate::config::par_for_chunks_mut(&mut tensored, c_in, |j, dst| {
                let ej = eq_t[j];
                for c in 0..c_in {
                    dst[c] = ej.mul(cur[c]);
                }
            });
        } else {
            for j in 0..jt {
                let ej = eq_t[j];
                let off = j * c_in;
                for c in 0..c_in {
                    tensored[off + c] = ej.mul(cur[c]);
                }
            }
        }
        cur = kn_apply_gl2(&skn.stages[t], &tensored);
    }
    cur
}

#[inline]
pub fn skn_dot_basis_gl2(basis: &[Gl2], lambda: &[Gl2]) -> Gl2 {
    debug_assert_eq!(basis.len(), lambda.len());
    let mut acc = Gl2Acc::ZERO;
    for i in 0..basis.len() {
        acc.add_assign(basis[i].mul(lambda[i]));
    }
    acc.finalize()
}

/// MSB-first deferred Structured Kane-Nelson tracker over Goldilocks `F_{p^2}`!
pub struct DeferredSknStateGl2<'a> {
    skn: &'a StructuredKaneNelson,
    proj: &'a SknProjection,
    cur_stage: usize,
    stage_rem_rounds: usize,
    a_tbl: Vec<Gl2>,
    w_tbl: Vec<Gl2>,
    cur_j: usize,
    c_in: usize,
    outer_challenges: Vec<Gl2>,
    stage0_lam: Vec<Gl2>,
}

impl<'a> DeferredSknStateGl2<'a> {
    pub fn new(skn: &'a StructuredKaneNelson, proj: &'a SknProjection, lam: &[Gl2]) -> Self {
        assert_eq!(lam.len(), skn.n_out);
        let l = skn.stages.len();
        if l == 1 {
            return Self {
                skn,
                proj,
                cur_stage: 0,
                stage_rem_rounds: skn.stage_j[0].trailing_zeros() as usize,
                a_tbl: Vec::new(),
                w_tbl: Vec::new(),
                cur_j: skn.stage_j[0],
                c_in: 1,
                outer_challenges: Vec::new(),
                stage0_lam: lam.to_vec(),
            };
        }
        let top = l - 1;
        let j_top = skn.stage_j[top];
        let mat = &skn.stages[top];
        let c_in = mat.n_in / j_top;
        let y_neg: Vec<Gl2> = lam.iter().map(|&v| v.neg()).collect();
        let mut w_tbl = vec![Gl2::ZERO; mat.n_in];
        kn_apply_transpose_gl2(mat, lam, &y_neg, &mut w_tbl);

        let raw_a = &proj.tables[top - 1];
        debug_assert_eq!(raw_a.len(), mat.n_in);
        let a_tbl: Vec<Gl2> = raw_a.iter().map(|&x| Gl2::from_i64(x)).collect();
        Self {
            skn,
            proj,
            cur_stage: top,
            stage_rem_rounds: j_top.trailing_zeros() as usize,
            a_tbl,
            w_tbl,
            cur_j: j_top,
            c_in,
            outer_challenges: Vec::new(),
            stage0_lam: Vec::new(),
        }
    }

    #[inline]
    pub fn in_stage0(&self) -> bool {
        self.cur_stage == 0
    }

    pub fn round_evals(&self) -> (Gl2, Gl2, Gl2) {
        debug_assert!(self.cur_stage >= 1 && self.cur_j >= 2);
        let half = (self.cur_j / 2) * self.c_in;
        let mut a0_acc = Gl2Acc::ZERO;
        let mut a2_acc = Gl2Acc::ZERO;
        let mut a3_acc = Gl2Acc::ZERO;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            a0_acc.add_assign(av0.mul(wv0));
            let da = av1.sub(av0);
            let av2 = av1.add(da);
            let av3 = av2.add(da);
            let dw = wv1.sub(wv0);
            let wv2 = wv1.add(dw);
            let wv3 = wv2.add(dw);
            a2_acc.add_assign(av2.mul(wv2));
            a3_acc.add_assign(av3.mul(wv3));
        }
        (a0_acc.finalize(), a2_acc.finalize(), a3_acc.finalize())
    }

    pub fn fold_round(&mut self, r: Gl2) {
        debug_assert!(self.cur_stage >= 1 && self.stage_rem_rounds >= 1);
        let half_j = self.cur_j / 2;
        let half = half_j * self.c_in;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            self.a_tbl[i] = if av0 == av1 {
                av0
            } else {
                av0.add(r.mul(av1.sub(av0)))
            };
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            self.w_tbl[i] = if wv0 == wv1 {
                wv0
            } else {
                wv0.add(r.mul(wv1.sub(wv0)))
            };
        }
        self.a_tbl.truncate(half);
        self.w_tbl.truncate(half);
        self.cur_j = half_j;
        self.stage_rem_rounds -= 1;
        self.outer_challenges.push(r);

        if self.stage_rem_rounds == 0 {
            let next_stage = self.cur_stage - 1;
            self.cur_stage = next_stage;
            if next_stage == 0 {
                self.stage0_lam = std::mem::take(&mut self.w_tbl);
                self.a_tbl.clear();
                self.cur_j = self.skn.stage_j[0];
                self.c_in = 1;
                self.stage_rem_rounds = self.cur_j.trailing_zeros() as usize;
            } else {
                let cur_lam = std::mem::take(&mut self.w_tbl);
                let mat = &self.skn.stages[next_stage];
                let j_next = self.skn.stage_j[next_stage];
                let c_in_next = mat.n_in / j_next;
                let y_neg: Vec<Gl2> = cur_lam.iter().map(|&v| v.neg()).collect();
                let mut next_w = vec![Gl2::ZERO; mat.n_in];
                kn_apply_transpose_gl2(mat, &cur_lam, &y_neg, &mut next_w);

                let mut ch_rev = self.outer_challenges.clone();
                ch_rev.reverse();
                let eq_outer = build_eq_table_gl2_lsb(&ch_rev);
                let raw_tbl = &self.proj.tables[next_stage - 1];
                let m_outer = eq_outer.len();
                let row_len = mat.n_in;
                debug_assert_eq!(raw_tbl.len(), m_outer * row_len);

                let mut next_a = vec![Gl2::ZERO; row_len];
                if raw_tbl.len() >= 65536 {
                    let nt = crate::config::num_threads().min(row_len / 256).max(1);
                    let ch = row_len.div_ceil(nt);
                    let eq_ref = &eq_outer;
                    crate::config::par_scope(|s| {
                        for (tid, dst_ch) in next_a.chunks_mut(ch).enumerate() {
                            let col_start = tid * ch;
                            s.spawn(move || {
                                // L1-cache-tiled contraction (`64` Gl2Accs = 2 KiB in L1!)
                                const TILE: usize = 64;
                                let mut accs = [Gl2Acc::ZERO; TILE];
                                let mut off = 0usize;
                                while off < dst_ch.len() {
                                    let tlen = TILE.min(dst_ch.len() - off);
                                    for a in &mut accs[..tlen] {
                                        *a = Gl2Acc::ZERO;
                                    }
                                    let c0 = col_start + off;
                                    for o in 0..m_outer {
                                        let eq_o = eq_ref[o];
                                        let src_row =
                                            &raw_tbl[o * row_len + c0..o * row_len + c0 + tlen];
                                        for loc in 0..tlen {
                                            let val = src_row[loc];
                                            if val != 0 {
                                                accs[loc].add_scaled_i64(eq_o, val);
                                            }
                                        }
                                    }
                                    for loc in 0..tlen {
                                        dst_ch[off + loc] = accs[loc].finalize();
                                    }
                                    off += tlen;
                                }
                            });
                        }
                    });
                } else {
                    let mut accs = vec![Gl2Acc::ZERO; row_len];
                    for o in 0..m_outer {
                        let eq_o = eq_outer[o];
                        let src_row = &raw_tbl[o * row_len..(o + 1) * row_len];
                        for loc in 0..row_len {
                            let val = src_row[loc];
                            if val != 0 {
                                accs[loc].add_scaled_i64(eq_o, val);
                            }
                        }
                    }
                    for loc in 0..row_len {
                        next_a[loc] = accs[loc].finalize();
                    }
                }
                self.a_tbl = next_a;
                self.w_tbl = next_w;
                self.cur_j = j_next;
                self.c_in = c_in_next;
                self.stage_rem_rounds = j_next.trailing_zeros() as usize;
            }
        }
    }

    pub fn materialize_stage0_weights(&self) -> Vec<Gl2> {
        debug_assert!(self.in_stage0());
        let mat0 = &self.skn.stages[0];
        let y_neg: Vec<Gl2> = self.stage0_lam.iter().map(|&v| v.neg()).collect();
        let mut w0 = vec![Gl2::ZERO; mat0.n_in];
        kn_apply_transpose_gl2(mat0, &self.stage0_lam, &y_neg, &mut w0);
        w0
    }
}
