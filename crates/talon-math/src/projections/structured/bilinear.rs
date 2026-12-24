//! 2-step Bilinear Tensor JL reference (`BilinearTensorJl`) and `eval_eq_table`.

use super::chain::StructuredKaneNelson;
use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::transcript::Shake256;

/// 2-Step Bilinear Tensor JL (`p_i = r1_i^T V r2_i`, retained for reference/comparison).
#[derive(Clone, Debug)]
pub struct BilinearTensorJl {
    pub seed: [u8; 32],
    pub n_rows: usize,
    pub rows: usize,
    pub cols: usize,
    pub r1: Vec<i8>,
    pub r2: Vec<i8>,
}

impl BilinearTensorJl {
    pub fn from_seed(seed: [u8; 32], n_rows: usize, rows: usize, cols: usize) -> Self {
        let mut xof1 = Shake256::from_seed_domain(&seed, 0xB111_0001);
        let mut xof2 = Shake256::from_seed_domain(&seed, 0xB111_0002);
        let mut r1 = vec![0i8; n_rows * rows];
        let mut r2 = vec![0i8; n_rows * cols];
        for v in &mut r1 {
            *v = xof1.squeeze_rademacher() as i8;
        }
        for v in &mut r2 {
            *v = xof2.squeeze_rademacher() as i8;
        }
        Self {
            seed,
            n_rows,
            rows,
            cols,
            r1,
            r2,
        }
    }

    pub fn project(&self, v: &[i64]) -> Vec<i64> {
        assert!(v.len() <= self.rows * self.cols);
        let n_threads = crate::config::num_threads().min(self.n_rows).max(1);
        let mut out = vec![0i64; self.n_rows];
        let chunk = self.n_rows.div_ceil(n_threads);

        crate::config::par_scope(|s| {
            for (t, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let i_start = t * chunk;
                let r1 = &self.r1;
                let r2 = &self.r2;
                let rows = self.rows;
                let cols = self.cols;
                s.spawn(move || {
                    for (local_i, slot) in out_chunk.iter_mut().enumerate() {
                        let i = i_start + local_i;
                        let r1_row = &r1[i * rows..(i + 1) * rows];
                        let r2_row = &r2[i * cols..(i + 1) * cols];
                        let mut acc = 0i64;
                        for a in 0..rows {
                            let base = a * cols;
                            if base >= v.len() {
                                break;
                            }
                            let end = (base + cols).min(v.len());
                            let mut row_dot = 0i64;
                            for b in 0..(end - base) {
                                row_dot += v[base + b] * (r2_row[b] as i64);
                            }
                            acc += (r1_row[a] as i64) * row_dot;
                        }
                        *slot = acc;
                    }
                });
            }
        });
        out
    }

    pub fn expand_batched_weights(&self, lambda: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
        assert_eq!(lambda.len(), self.n_rows);
        let total = self.rows * self.cols;
        let mut w = vec![ExtElem::ZERO; total];
        let n_threads = crate::config::num_threads().min(self.rows).max(1);
        let row_chunk = self.rows.div_ceil(n_threads);
        let neg_lambda: Vec<ExtElem> = lambda.iter().map(|&l| l.neg(fp)).collect();

        crate::config::par_scope(|s| {
            for (t, w_chunk) in w.chunks_mut(row_chunk * self.cols).enumerate() {
                let a_start = t * row_chunk;
                let a_cnt = w_chunk.len() / self.cols;
                let r1 = &self.r1;
                let r2 = &self.r2;
                let rows = self.rows;
                let cols = self.cols;
                let n_rows = self.n_rows;
                let neg_lam = &neg_lambda;
                s.spawn(move || {
                    let mut row_acc = vec![ExtAcc::ZERO; cols];
                    for la in 0..a_cnt {
                        let a = a_start + la;
                        row_acc.fill(ExtAcc::ZERO);
                        for i in 0..n_rows {
                            let r1a = r1[i * rows + a];
                            let pos = if r1a > 0 { lambda[i] } else { neg_lam[i] };
                            let neg = if r1a > 0 { neg_lam[i] } else { lambda[i] };
                            let r2_row = &r2[i * cols..(i + 1) * cols];
                            for b in 0..cols {
                                let v = if r2_row[b] > 0 { pos } else { neg };
                                row_acc[b].add_assign(v, fp.deg);
                            }
                        }
                        let dst = &mut w_chunk[la * cols..(la + 1) * cols];
                        for b in 0..cols {
                            dst[b] = row_acc[b].finalize(fp);
                        }
                    }
                });
            }
        });
        w
    }

    pub fn eval_batched_weight_at(
        &self,
        lambda: &[ExtElem],
        eq_row: &[ExtElem],
        eq_col: &[ExtElem],
        fp: ExtFieldParams,
    ) -> ExtElem {
        let mut total = ExtElem::ZERO;
        for i in 0..self.n_rows {
            let r1_row = &self.r1[i * self.rows..(i + 1) * self.rows];
            let r2_row = &self.r2[i * self.cols..(i + 1) * self.cols];
            let mut sum_a = ExtElem::ZERO;
            for a in 0..self.rows {
                if r1_row[a] > 0 {
                    sum_a = sum_a.add(eq_row[a], fp);
                } else {
                    sum_a = sum_a.sub(eq_row[a], fp);
                }
            }
            let mut sum_b = ExtElem::ZERO;
            for b in 0..self.cols {
                if r2_row[b] > 0 {
                    sum_b = sum_b.add(eq_col[b], fp);
                } else {
                    sum_b = sum_b.sub(eq_col[b], fp);
                }
            }
            total = total.add(lambda[i].mul(sum_a.mul(sum_b, fp), fp), fp);
        }
        total
    }

    pub fn verify_norm_bound(p: &[i64], threshold_sq: u128) -> bool {
        StructuredKaneNelson::verify_norm_bound(p, threshold_sq)
    }
}

pub fn eval_eq_table(r: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
    let mut tbl = vec![ExtElem::one()];
    for &ri in r {
        let one_minus_ri = ExtElem::one().sub(ri, fp);
        let mut next = Vec::with_capacity(tbl.len() * 2);
        for &v in &tbl {
            next.push(v.mul(one_minus_ri, fp));
            next.push(v.mul(ri, fp));
        }
        tbl = next;
    }
    tbl
}
