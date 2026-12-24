//! Zero-expansion MSB-first deferred projection state (`SknProjection`, `DeferredSknState`).

use super::chain::StructuredKaneNelson;
use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::sumcheck::generic::build_eq_table_lsb;

/// Forward projection result together with all intermediate stage outputs `tables[0..L-1]`,
/// enabling **zero-expansion MSB-first deferred sumcheck** (eliminates `O(s_0 * N)` `ExtElem` weight expansion
/// and `3 * N * 48 B` RAM allocation per prime!).
#[derive(Clone, Debug)]
pub struct SknProjection {
    /// Final projected vector `y = Pi(v)` of length `n_out`
    pub output: Vec<i64>,
    /// Intermediate integer tables `tables[t]` (`t = 0..L-1`, output of stage `t`, length `m_t * c_t`).
    /// For `L == 1`, `tables` is empty.
    pub tables: Vec<Vec<i64>>,
}

/// MSB-first stage-by-stage deferred projection tracker for one witness vector inside sumcheck.
///
/// Tracks the exact linear contribution `sum_x s(x) * (Pi^T lam)(x)` across all rounds `rd = 0..log2(N)`:
/// - During upper stages `t = L-1` down to `1`, operates ONLY on tiny `[J_t][c_{t-1}]` tables (`<= 16,384` elems)!
/// - Upon entering Stage `0` (`rd == log2(N) - log2(J_0)`), materializes the tiny Stage-0 weight vector
///   `w0 = Psi_0^T cur_lam` of length `J_0` (`<= 4096` elems, `< 0.1 ms`!) to hand off to the final rounds!
pub struct DeferredSknState<'a> {
    skn: &'a StructuredKaneNelson,
    proj: &'a SknProjection,
    fp: ExtFieldParams,
    /// Current stage index (`L-1` down to `0`)
    cur_stage: usize,
    /// Remaining MSB-first rounds in `cur_stage`
    stage_rem_rounds: usize,
    /// Current active `A_t` (folded intermediate witness) of shape `[cur_j][c_in]` (only for `cur_stage >= 1`)
    a_tbl: Vec<ExtElem>,
    /// Current active `W_t` (folded stage transpose weight) of shape `[cur_j][c_in]` (only for `cur_stage >= 1`)
    w_tbl: Vec<ExtElem>,
    /// Current `cur_j` in `cur_stage`
    cur_j: usize,
    /// Current `c_in` in `cur_stage` (`c_{t-1}`)
    c_in: usize,
    /// Challenges bound in all COMPLETED stages above `cur_stage` (MSB-first order)
    outer_challenges: Vec<ExtElem>,
    /// Target vector `lam_t` for Stage `0` once upper stages finish (or if `L == 1`)
    stage0_lam: Vec<ExtElem>,
}

impl<'a> DeferredSknState<'a> {
    /// Initialize MSB-first deferred tracker for `lam` (length `skn.n_out`).
    pub fn new(
        skn: &'a StructuredKaneNelson,
        proj: &'a SknProjection,
        lam: &[ExtElem],
        fp: ExtFieldParams,
    ) -> Self {
        assert_eq!(lam.len(), skn.n_out);
        let l = skn.stages.len();
        if l == 1 {
            return Self {
                skn,
                proj,
                fp,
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
        let y_neg: Vec<ExtElem> = lam.iter().map(|&v| v.neg(fp)).collect();
        let mut w_tbl = vec![ExtElem::ZERO; mat.n_in];
        mat.apply_transpose_ext(lam, &y_neg, fp, &mut w_tbl);

        // `proj.tables[top - 1]` has exact length `j_top * c_in`
        let raw_a = &proj.tables[top - 1];
        debug_assert_eq!(raw_a.len(), mat.n_in);
        let a_tbl: Vec<ExtElem> = raw_a.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();

        Self {
            skn,
            proj,
            fp,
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

    /// Compute the exact linear-term contribution `(g0, g2, g3)` for the current upper-stage round (`cur_stage >= 1`).
    pub fn round_evals(&self) -> (ExtElem, ExtElem, ExtElem) {
        debug_assert!(self.cur_stage >= 1 && self.cur_j >= 2);
        let fp = self.fp;
        let half = (self.cur_j / 2) * self.c_in;
        let mut a0_acc = ExtAcc::ZERO;
        let mut a2_acc = ExtAcc::ZERO;
        let mut a3_acc = ExtAcc::ZERO;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            a0_acc.add_assign(av0.mul(wv0, fp), fp.deg);
            let da = av1.sub(av0, fp);
            let av2 = av1.add(da, fp);
            let av3 = av2.add(da, fp);
            let dw = wv1.sub(wv0, fp);
            let wv2 = wv1.add(dw, fp);
            let wv3 = wv2.add(dw, fp);
            a2_acc.add_assign(av2.mul(wv2, fp), fp.deg);
            a3_acc.add_assign(av3.mul(wv3, fp), fp.deg);
        }
        (
            a0_acc.finalize(fp),
            a2_acc.finalize(fp),
            a3_acc.finalize(fp),
        )
    }

    /// Fold the current upper-stage round with challenge `r`, transitioning cleanly to Stage `t - 1`
    /// when `cur_stage` completes!
    pub fn fold_round(&mut self, r: ExtElem) {
        debug_assert!(self.cur_stage >= 1 && self.stage_rem_rounds >= 1);
        let fp = self.fp;
        let half_j = self.cur_j / 2;
        let half = half_j * self.c_in;
        for i in 0..half {
            let av0 = self.a_tbl[i];
            let av1 = self.a_tbl[i + half];
            self.a_tbl[i] = if av0 == av1 {
                av0
            } else {
                av0.add(r.mul(av1.sub(av0, fp), fp), fp)
            };
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            self.w_tbl[i] = if wv0 == wv1 {
                wv0
            } else {
                wv0.add(r.mul(wv1.sub(wv0, fp), fp), fp)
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
                // Hand off `self.w_tbl` (length c_0) as `stage0_lam`!
                self.stage0_lam = std::mem::take(&mut self.w_tbl);
                self.a_tbl.clear();
                self.cur_j = self.skn.stage_j[0];
                self.c_in = 1;
                self.stage_rem_rounds = self.cur_j.trailing_zeros() as usize;
            } else {
                // Transition to Stage `next_stage >= 1`:
                // 1. W_{next_stage} = Psi_{next_stage}^T * cur_lam (where cur_lam == self.w_tbl)
                let cur_lam = std::mem::take(&mut self.w_tbl);
                let mat = &self.skn.stages[next_stage];
                let j_next = self.skn.stage_j[next_stage];
                let c_in_next = mat.n_in / j_next;
                let y_neg: Vec<ExtElem> = cur_lam.iter().map(|&v| v.neg(fp)).collect();
                let mut next_w = vec![ExtElem::ZERO; mat.n_in];
                mat.apply_transpose_ext(&cur_lam, &y_neg, fp, &mut next_w);

                // 2. Contract `proj.tables[next_stage - 1]` (shape `[m_outer][mat.n_in]`) with `eq_msb(outer_challenges)`!
                let mut ch_rev = self.outer_challenges.clone();
                ch_rev.reverse();
                let eq_outer = build_eq_table_lsb(&ch_rev, fp);
                let raw_tbl = &self.proj.tables[next_stage - 1];
                let m_outer = eq_outer.len();
                let row_len = mat.n_in;
                debug_assert_eq!(raw_tbl.len(), m_outer * row_len);

                let mut next_a = vec![ExtElem::ZERO; row_len];
                if raw_tbl.len() >= 65536 {
                    let nt = crate::config::num_threads().min(row_len / 256).max(1);
                    let ch = row_len.div_ceil(nt);
                    let eq_ref = &eq_outer;
                    crate::config::par_scope(|s| {
                        for (tid, dst_ch) in next_a.chunks_mut(ch).enumerate() {
                            let col_start = tid * ch;
                            s.spawn(move || {
                                // L1-cache-tiled contraction (`64` ExtAccs = 6 KiB in L1!)
                                const TILE: usize = 64;
                                let mut accs = [ExtAcc::ZERO; TILE];
                                let mut off = 0usize;
                                while off < dst_ch.len() {
                                    let tlen = TILE.min(dst_ch.len() - off);
                                    for a in &mut accs[..tlen] {
                                        *a = ExtAcc::ZERO;
                                    }
                                    let c0 = col_start + off;
                                    for o in 0..m_outer {
                                        let eq_o = eq_ref[o];
                                        let src_row =
                                            &raw_tbl[o * row_len + c0..o * row_len + c0 + tlen];
                                        for loc in 0..tlen {
                                            let val = src_row[loc];
                                            if val != 0 {
                                                accs[loc].add_scaled_i64(eq_o, val, fp);
                                            }
                                        }
                                    }
                                    for loc in 0..tlen {
                                        dst_ch[off + loc] = accs[loc].finalize(fp);
                                    }
                                    off += tlen;
                                }
                            });
                        }
                    });
                } else {
                    let mut accs = vec![ExtAcc::ZERO; row_len];
                    for o in 0..m_outer {
                        let eq_o = eq_outer[o];
                        let src_row = &raw_tbl[o * row_len..(o + 1) * row_len];
                        for loc in 0..row_len {
                            let val = src_row[loc];
                            if val != 0 {
                                accs[loc].add_scaled_i64(eq_o, val, fp);
                            }
                        }
                    }
                    for loc in 0..row_len {
                        next_a[loc] = accs[loc].finalize(fp);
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

    /// Once `in_stage0()` is true, materialize the tiny Stage-0 weight vector `W_0 = Psi_0^T * stage0_lam`
    /// of length `J_0` (`<= 4096` elements, `< 0.1 ms`!).
    pub fn materialize_stage0_weights(&self) -> Vec<ExtElem> {
        debug_assert!(self.in_stage0());
        let fp = self.fp;
        let mat0 = &self.skn.stages[0];
        let y_neg: Vec<ExtElem> = self.stage0_lam.iter().map(|&v| v.neg(fp)).collect();
        let mut w0 = vec![ExtElem::ZERO; mat0.n_in];
        mat0.apply_transpose_ext(&self.stage0_lam, &y_neg, fp, &mut w0);
        w0
    }
}
