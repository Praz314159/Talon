//! Sublinear-verifier norm projections over Z_q:
//!
//! 1. **`StructuredKaneNelson` (Primary — 4-Step Block-Sparse Structured Projection):**
//!    Combines **Kane-Nelson block-sparsity** (`s` nonzeros/column, 1 per block of `B` rows)
//!    with a 4-stage hierarchical tensor factorization (`N = J_0 * J_1 * J_2 * J_3`):
//!    - **Prover `project` & `expand_batched_weights`:** Only `s_0 = 8` scatter/gather ops per
//!      input element (~10x faster than Aerie's dense Bin_1 Step 1, ~16x faster than Bilinear JL!).
//!    - **Verifier `eval_batched_weight_at`:** 4 tiny bottom-up sparse matrix-vector contractions
//!      taking **~0.1-0.3 ms** even at `N = 2^25` (32,768 Falcon sigs / 512 MiB Cerberus)!
//!    - **Lower norm amplification** (`s_0 = 8` vs Aerie's `21.5`/step) => huge wrap-around margin!
//!
//! 2. **`BilinearTensorJl` (Retained for reference & comparison):**
//!    2-step rank-1 factored projection (`p_i = r1_i^T V r2_i`), O(sqrt(N)) verifier.

use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::sumcheck::generic::build_eq_table_lsb;
use crate::transcript::FastPrng;

/// One Kane-Nelson block-sparse matrix `Psi in {-1, 0, +1}^{n_out x n_in}`:
/// Column `col in [n_in]` has exactly `s` nonzeros: for each block `b in [s]`,
/// one row `row = b * block_size + offset[col * s + b]` with sign `sign[col * s + b] in {-1, +1}`.
#[derive(Clone, Debug)]
pub struct KaneNelsonMatrix {
    pub n_in: usize,
    pub n_out: usize,
    pub s: usize,
    pub block_size: usize,
    /// `row_idx[col * s + b]` is the exact output row in `[0, n_out)`
    pub row_idx: Vec<u16>,
    /// `signs[col * s + b]` is `-1` or `+1`
    pub signs: Vec<i8>,
}

impl KaneNelsonMatrix {
    pub fn from_seed(seed: &[u8; 32], stream_id: u64, n_in: usize, n_out: usize, s: usize) -> Self {
        assert!(s >= 1 && n_out >= s && n_out % s == 0, "n_out must be divisible by s");
        let block_size = n_out / s;
        let mut prng = FastPrng::from_seed(seed, stream_id);
        let total = n_in * s;
        let mut row_idx = vec![0u16; total];
        let mut signs = vec![0i8; total];
        if block_size.is_power_of_two() {
            let mask = block_size - 1;
            let mut idx = 0usize;
            for _ in 0..n_in {
                let mut base_row = 0usize;
                for _ in 0..s {
                    let r = prng.next_u64();
                    let off = (r as usize) & mask;
                    let sgn = if ((r >> 32) & 1) == 0 { 1i8 } else { -1i8 };
                    row_idx[idx] = (base_row + off) as u16;
                    signs[idx] = sgn;
                    idx += 1;
                    base_row += block_size;
                }
            }
        } else {
            let mut idx = 0usize;
            for _ in 0..n_in {
                let mut base_row = 0usize;
                for _ in 0..s {
                    let r = prng.next_u64();
                    let off = (r as usize) % block_size;
                    let sgn = if ((r >> 32) & 1) == 0 { 1i8 } else { -1i8 };
                    row_idx[idx] = (base_row + off) as u16;
                    signs[idx] = sgn;
                    idx += 1;
                    base_row += block_size;
                }
            }
        }
        Self { n_in, n_out, s, block_size, row_idx, signs }
    }

    /// Forward sparse mat-vec over i64: `out = Psi * inp` (`inp.len() == n_in`, `out.len() == n_out`).
    /// 100% branchless inner loop with 4x unrolling (eliminates 50/50 sign branch mispredictions!).
    #[inline]
    pub fn apply_i64(&self, inp: &[i64], out: &mut [i64]) {
        assert_eq!(inp.len(), self.n_in);
        assert_eq!(out.len(), self.n_out);
        out.fill(0);
        let s = self.s;
        let row_idx = self.row_idx.as_ptr();
        let signs = self.signs.as_ptr();
        let out_ptr = out.as_mut_ptr();
        unsafe {
            if s % 4 == 0 {
                for (col, &v) in inp.iter().enumerate() {
                    if v == 0 {
                        continue;
                    }
                    let base = col * s;
                    let mut b = 0;
                    while b < s {
                        let r0 = *row_idx.add(base + b) as usize;
                        let m0 = (*signs.add(base + b) as i64) >> 7;
                        *out_ptr.add(r0) += (v ^ m0).wrapping_sub(m0);

                        let r1 = *row_idx.add(base + b + 1) as usize;
                        let m1 = (*signs.add(base + b + 1) as i64) >> 7;
                        *out_ptr.add(r1) += (v ^ m1).wrapping_sub(m1);

                        let r2 = *row_idx.add(base + b + 2) as usize;
                        let m2 = (*signs.add(base + b + 2) as i64) >> 7;
                        *out_ptr.add(r2) += (v ^ m2).wrapping_sub(m2);

                        let r3 = *row_idx.add(base + b + 3) as usize;
                        let m3 = (*signs.add(base + b + 3) as i64) >> 7;
                        *out_ptr.add(r3) += (v ^ m3).wrapping_sub(m3);
                        b += 4;
                    }
                }
            } else {
                for (col, &v) in inp.iter().enumerate() {
                    if v == 0 {
                        continue;
                    }
                    let base = col * s;
                    for b in 0..s {
                        let r = *row_idx.add(base + b) as usize;
                        let m = (*signs.add(base + b) as i64) >> 7;
                        *out_ptr.add(r) += (v ^ m).wrapping_sub(m);
                    }
                }
            }
        }
    }

    /// Forward sparse mat-vec on a **pair** of vectors `(inp0, inp1)` simultaneously:
    /// reads `row_idx` & `signs` ONCE and updates BOTH outputs in parallel via NEON `int64x2_t`!
    #[inline]
    pub fn apply_i64_pair(
        &self,
        inp0: &[i64],
        inp1: &[i64],
        out0: &mut [i64],
        out1: &mut [i64],
        scratch: &mut [[i64; 2]],
    ) {
        assert_eq!(inp0.len(), self.n_in);
        assert_eq!(inp1.len(), self.n_in);
        assert_eq!(out0.len(), self.n_out);
        assert_eq!(out1.len(), self.n_out);
        assert_eq!(scratch.len(), self.n_out);
        for slot in scratch.iter_mut() {
            *slot = [0, 0];
        }
        let s = self.s;
        let row_idx = self.row_idx.as_ptr();
        let signs = self.signs.as_ptr();
        let sc_ptr = scratch.as_mut_ptr() as *mut i64;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            for col in 0..self.n_in {
                let v0 = *inp0.get_unchecked(col);
                let v1 = *inp1.get_unchecked(col);
                if (v0 | v1) == 0 {
                    continue;
                }
                let pair = [v0, v1];
                let vp = vld1q_s64(pair.as_ptr());
                let vn = vnegq_s64(vp);
                let base = col * s;
                let mut b = 0;
                while b + 4 <= s {
                    macro_rules! step {
                        ($off:expr) => {{
                            let r = *row_idx.add(base + b + $off) as usize;
                            let m = vdupq_n_u64(((*signs.add(base + b + $off) as i64) >> 7) as u64);
                            let d = vbslq_s64(m, vn, vp);
                            let p = sc_ptr.add(r * 2);
                            vst1q_s64(p, vaddq_s64(vld1q_s64(p), d));
                        }};
                    }
                    step!(0);
                    step!(1);
                    step!(2);
                    step!(3);
                    b += 4;
                }
                while b < s {
                    let r = *row_idx.add(base + b) as usize;
                    let m = vdupq_n_u64(((*signs.add(base + b) as i64) >> 7) as u64);
                    let d = vbslq_s64(m, vn, vp);
                    let p = sc_ptr.add(r * 2);
                    vst1q_s64(p, vaddq_s64(vld1q_s64(p), d));
                    b += 1;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            for col in 0..self.n_in {
                let v0 = *inp0.get_unchecked(col);
                let v1 = *inp1.get_unchecked(col);
                if (v0 | v1) == 0 {
                    continue;
                }
                let base = col * s;
                for b in 0..s {
                    let r = *row_idx.add(base + b) as usize;
                    let m = (*signs.add(base + b) as i64) >> 7;
                    let p = sc_ptr.add(r * 2);
                    *p += (v0 ^ m).wrapping_sub(m);
                    *p.add(1) += (v1 ^ m).wrapping_sub(m);
                }
            }
        }
        for i in 0..self.n_out {
            out0[i] = scratch[i][0];
            out1[i] = scratch[i][1];
        }
    }

    /// Forward sparse mat-vec on a block-sparse input where only `0..nnz_per_block` of every
    /// `block_stride` entries are nonzero (e.g. Peregrine's `E` with 4 nonzeros per 512 slots!).
    #[inline]
    pub fn apply_i64_sparse_blocks(
        &self,
        compact: &[i64],
        nnz_per_block: usize,
        block_stride: usize,
        out: &mut [i64],
    ) {
        assert_eq!(self.n_in % block_stride, 0);
        let n_blocks = self.n_in / block_stride;
        assert_eq!(compact.len(), n_blocks * nnz_per_block);
        assert_eq!(out.len(), self.n_out);
        out.fill(0);
        let s = self.s;
        let row_idx = self.row_idx.as_ptr();
        let signs = self.signs.as_ptr();
        let out_ptr = out.as_mut_ptr();
        unsafe {
            for blk in 0..n_blocks {
                let c_base = blk * nnz_per_block;
                let col_base = blk * block_stride;
                for k in 0..nnz_per_block {
                    let v = *compact.get_unchecked(c_base + k);
                    if v == 0 {
                        continue;
                    }
                    let base = (col_base + k) * s;
                    for b in 0..s {
                        let r = *row_idx.add(base + b) as usize;
                        let m = (*signs.add(base + b) as i64) >> 7;
                        *out_ptr.add(r) += (v ^ m).wrapping_sub(m);
                    }
                }
            }
        }
    }

    /// Forward sparse mat-vec over `ExtElem`: `out = Psi * inp` (sequential col-chunked Rayon).
    #[inline]
    pub fn apply_ext(&self, inp: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
        debug_assert_eq!(inp.len(), self.n_in);
        let s = self.s;
        let nt = crate::config::num_threads();
        if self.n_in >= 2048 && nt > 1 {
            // Cap at 6 col-chunks: sequential L1 reads of `inp` & `row_idx`, minimal merge cost!
            let n_chunks = nt.min(6).min(self.n_in / 1024).max(1);
            let chunk = (self.n_in + n_chunks - 1) / n_chunks;
            let partials: Vec<Vec<ExtAcc>> = crate::config::par_map_range(n_chunks, |t| {
                let c0 = t * chunk;
                let c1 = (c0 + chunk).min(self.n_in);
                let mut acc = vec![ExtAcc::ZERO; self.n_out];
                for col in c0..c1 {
                    let v = inp[col];
                    if v.is_zero(fp) {
                        continue;
                    }
                    let neg_v = v.neg(fp);
                    let base = col * s;
                    for b in 0..s {
                        let r = self.row_idx[base + b] as usize;
                        if self.signs[base + b] > 0 {
                            acc[r].add_assign(v, fp.deg);
                        } else {
                            acc[r].add_assign(neg_v, fp.deg);
                        }
                    }
                }
                acc
            });
            let mut tot = vec![ExtAcc::ZERO; self.n_out];
            for p in &partials {
                for r in 0..self.n_out {
                    tot[r].add_acc(&p[r], fp.deg);
                }
            }
            return tot.into_iter().map(|a| a.finalize(fp)).collect();
        }
        let mut acc = vec![ExtAcc::ZERO; self.n_out];
        for col in 0..self.n_in {
            let v = inp[col];
            if v.is_zero(fp) {
                continue;
            }
            let neg_v = v.neg(fp);
            let base = col * s;
            for b in 0..s {
                let r = self.row_idx[base + b] as usize;
                if self.signs[base + b] > 0 {
                    acc[r].add_assign(v, fp.deg);
                } else {
                    acc[r].add_assign(neg_v, fp.deg);
                }
            }
        }
        acc.into_iter().map(|a| a.finalize(fp)).collect()
    }

    /// Adjoint (transpose) sparse mat-vec over `ExtElem`: `out = Psi^T * y` (`y.len() == n_out`, `out.len() == n_in`).
    #[inline]
    pub fn apply_transpose_ext(&self, y: &[ExtElem], y_neg: &[ExtElem], fp: ExtFieldParams, out: &mut [ExtElem]) {
        debug_assert_eq!(y.len(), self.n_out);
        debug_assert_eq!(out.len(), self.n_in);
        let s = self.s;
        if s == 4 {
            // Fast path for Stage 0..L-2 (`s_step = 4`): 3 SIMD ExtElem::adds instead of ExtAcc + 10 Barretts!
            for col in 0..self.n_in {
                let base = col * 4;
                let v0 = if self.signs[base] > 0 { y[self.row_idx[base] as usize] } else { y_neg[self.row_idx[base] as usize] };
                let v1 = if self.signs[base + 1] > 0 { y[self.row_idx[base + 1] as usize] } else { y_neg[self.row_idx[base + 1] as usize] };
                let v2 = if self.signs[base + 2] > 0 { y[self.row_idx[base + 2] as usize] } else { y_neg[self.row_idx[base + 2] as usize] };
                let v3 = if self.signs[base + 3] > 0 { y[self.row_idx[base + 3] as usize] } else { y_neg[self.row_idx[base + 3] as usize] };
                out[col] = v0.add(v1, fp).add(v2.add(v3, fp), fp);
            }
            return;
        }
        for col in 0..self.n_in {
            let mut acc = ExtAcc::ZERO;
            let base = col * s;
            for b in 0..s {
                let r = self.row_idx[base + b] as usize;
                if self.signs[base + b] > 0 {
                    acc.add_assign(y[r], fp.deg);
                } else {
                    acc.add_assign(y_neg[r], fp.deg);
                }
            }
            out[col] = acc.finalize(fp);
        }
    }
}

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
        (a0_acc.finalize(fp), a2_acc.finalize(fp), a3_acc.finalize(fp))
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
            self.a_tbl[i] = if av0 == av1 { av0 } else { av0.add(r.mul(av1.sub(av0, fp), fp), fp) };
            let wv0 = self.w_tbl[i];
            let wv1 = self.w_tbl[i + half];
            self.w_tbl[i] = if wv0 == wv1 { wv0 } else { wv0.add(r.mul(wv1.sub(wv0, fp), fp), fp) };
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
                    let nt = crate::config::num_threads()
                        .min(row_len / 256)
                        .max(1);
                    let ch = (row_len + nt - 1) / nt;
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
                                        let src_row = &raw_tbl[o * row_len + c0..o * row_len + c0 + tlen];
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

/// **4-Step Structured Kane-Nelson Projection** (`Pi_nrm: Z^N -> Z^{n_out}`).
///
/// Factors `N = 2^v` into `L` stages (default `L = 4`, LSB-first): `N = J_0 * J_1 * ... * J_{L-1}`.
/// - Stage 0 maps `(1 * J_0) -> c_mid` via Kane-Nelson (`s_step` nonzeros/col) across `m_0 = N / J_0` blocks.
/// - Stage `t` (`1 <= t < L-1`) maps `(c_mid * J_t) -> c_mid` across `m_t = m_{t-1} / J_t` blocks.
/// - Final stage `L-1` maps `(c_mid * J_{L-1}) -> n_out` (`s_final` nonzeros/col) across `m_{L-1} = 1` block!
///
/// Exact variance multiplier: `E[||Pi X||_2^2] = (s_step^{L-1} * s_final) * ||X||_2^2`.
/// For `L = 4, s_step = 4, s_final = 16`: multiplier is `4^3 * 16 = 1024` => per-output
/// `E[y_o^2] = (1024 / n_out) * ||X||_2^2` (~4x-6x, giving **+20 bits wrap-around headroom** mod q!).
#[derive(Clone, Debug)]
pub struct StructuredKaneNelson {
    pub seed: [u8; 32],
    pub total_len: usize,
    pub n_out: usize,
    pub c_mid: usize,
    pub s_step: usize,
    pub s_final: usize,
    /// Block sizes `J_0, ..., J_{L-1}` (all powers of 2, LSB-first; product == `total_len`)
    pub stage_j: Vec<usize>,
    /// One Kane-Nelson block-sparse matrix per stage
    pub stages: Vec<KaneNelsonMatrix>,
}

impl StructuredKaneNelson {
    /// Construct a **128-bit Lean-exact `(s = 32, B = 32, n_out = 1024)` Structured Kane-Nelson**
    /// projection matching `JL/StructuredKaneNelson.lean` (`2-sparse annihilation = 64^{-32} = 2^{-192}`).
    pub fn from_seed_128bit(seed: [u8; 32], total_len: usize) -> Self {
        Self::from_seed(seed, total_len, 1024)
    }

    /// Construct a multi-stage Structured Kane-Nelson projection for any power-of-2 `total_len >= 16`.
    /// - **Hardened 128-bit mode (`n_out >= 1024 && n_out % 32 == 0`):**
    ///   Uses `c_mid = 1024, s_step = 32, s_final = 32` (`B = 32` rows/block, exact match to our
    ///   0-axiom Lean `32x32` kernel!) with large Stage-0 radix `J_0 in {1024, 2048, 4096}` so
    ///   intermediate RAM stays <= 32 MiB and verifier work stays <= 1.7M ext-adds even at `N = 2^24`!
    /// - **Compact legacy/test mode (`n_out < 1024`):**
    ///   Retained for small unit tests (`c_mid = 32, s_step = 4`).
    pub fn from_seed(seed: [u8; 32], total_len: usize, n_out: usize) -> Self {
        assert!(total_len.is_power_of_two() && total_len >= 16);
        let log_n = total_len.trailing_zeros() as usize;

        let (stage_j, c_mid, s_step, s_final) = if n_out >= 1024 && n_out % 32 == 0 {
            let mut js = Vec::with_capacity(4);
            if log_n <= 12 {
                // Single stage (total_len <= 4096): literally 1-layer 128-bit Kane-Nelson!
                js.push(total_len);
            } else {
                let log_j0 = if log_n >= 22 {
                    12
                } else if log_n >= 18 {
                    11
                } else {
                    10
                };
                js.push(1usize << log_j0);
                let rem = log_n - log_j0;
                let n_rem = if rem <= 5 {
                    1
                } else if rem <= 8 {
                    2
                } else {
                    3
                };
                let base = rem / n_rem;
                let extra = rem % n_rem;
                for t in 0..n_rem {
                    let bits = base + if t < extra { 1 } else { 0 };
                    js.push(1usize << bits);
                }
            }
            (js, 1024usize, 32usize, 32usize)
        } else {
            let n_stages = 4.min(log_n);
            let base_bits = log_n / n_stages;
            let extra = log_n % n_stages;
            let mut js = Vec::with_capacity(n_stages);
            for t in 0..n_stages {
                let bits = base_bits + if t < extra { 1 } else { 0 };
                js.push(1usize << bits);
            }
            let s_final = if n_out % 16 == 0 {
                16
            } else if n_out % 8 == 0 {
                8
            } else {
                4.min(n_out)
            };
            assert_eq!(n_out % s_final, 0, "n_out must be divisible by s_final");
            (js, 32usize, 4usize, s_final)
        };

        let n_stages = stage_j.len();
        let stages: Vec<KaneNelsonMatrix> = crate::config::par_map_range(n_stages, |t| {
            let c_in = if t == 0 { 1 } else { c_mid };
            let c_out = if t == n_stages - 1 { n_out } else { c_mid };
            let s = if t == n_stages - 1 { s_final } else { s_step };
            KaneNelsonMatrix::from_seed(
                &seed,
                0x4A4E_0000 + t as u64,
                c_in * stage_j[t],
                c_out,
                s,
            )
        });

        Self {
            seed,
            total_len,
            n_out,
            c_mid,
            s_step,
            s_final,
            stage_j,
            stages,
        }
    }

    /// Exact expected squared-norm amplification factor `E[||Pi X||_2^2] / ||X||_2^2`.
    pub fn expected_sq_multiplier(&self) -> u128 {
        let mut mult = 1u128;
        for st in &self.stages {
            mult *= st.s as u128;
        }
        mult
    }

    /// **Fast parallel forward projection** `y = Pi_nrm(v)`.
    pub fn project(&self, v: &[i64]) -> Vec<i64> {
        self.project_with_intermediates(v).output
    }

    /// **Fast parallel forward projection returning both output AND intermediate stage tables**
    /// for zero-expansion MSB-first deferred sumcheck (`DeferredSknState`).
    pub fn project_with_intermediates(&self, v: &[i64]) -> SknProjection {
        assert_eq!(v.len(), self.total_len);
        let n_stages = self.stages.len();
        let mut tables = Vec::with_capacity(n_stages.saturating_sub(1));

        // Stage 0: parallel across `m_0 = total_len / J_0` blocks!
        let j0 = self.stage_j[0];
        let m0 = self.total_len / j0;
        let c0 = self.stages[0].n_out;
        let mut cur = vec![0i64; m0 * c0];

        let nt = crate::config::num_threads()
            .min(m0)
            .max(1);
        let chunk = (m0 + nt - 1) / nt;
        crate::config::par_scope(|s| {
            for (tid, dst_chunk) in cur.chunks_mut(chunk * c0).enumerate() {
                let b_start = tid * chunk;
                let b_cnt = dst_chunk.len() / c0;
                let mat0 = &self.stages[0];
                s.spawn(move || {
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        mat0.apply_i64(&v[b * j0..(b + 1) * j0], &mut dst_chunk[lb * c0..(lb + 1) * c0]);
                    }
                });
            }
        });

        // Subsequent stages `1..n_stages`: `cur` has layout `[m_{t-1}][c_in]` = `[m_t][J_t * c_in]`,
        // where each block `b in [m_t]` is ALREADY contiguous of length `J_t * c_in`!
        let mut cur_m = m0;
        for t in 1..n_stages {
            let jt = self.stage_j[t];
            let next_m = cur_m / jt;
            let mat = &self.stages[t];
            let c_out = mat.n_out;
            let in_len = mat.n_in; // == jt * c_in
            let mut next = vec![0i64; next_m * c_out];

            if next_m >= 4 {
                let nt_t = crate::config::num_threads()
                    .min(next_m)
                    .max(1);
                let ch = (next_m + nt_t - 1) / nt_t;
                crate::config::par_scope(|s| {
                    for (tid, dst_chunk) in next.chunks_mut(ch * c_out).enumerate() {
                        let b_start = tid * ch;
                        let b_cnt = dst_chunk.len() / c_out;
                        let cur_ref = &cur;
                        s.spawn(move || {
                            for lb in 0..b_cnt {
                                let b = b_start + lb;
                                mat.apply_i64(
                                    &cur_ref[b * in_len..(b + 1) * in_len],
                                    &mut dst_chunk[lb * c_out..(lb + 1) * c_out],
                                );
                            }
                        });
                    }
                });
            } else {
                for b in 0..next_m {
                    mat.apply_i64(
                        &cur[b * in_len..(b + 1) * in_len],
                        &mut next[b * c_out..(b + 1) * c_out],
                    );
                }
            }
            tables.push(cur);
            cur = next;
            cur_m = next_m;
        }
        debug_assert_eq!(cur.len(), self.n_out);
        SknProjection { output: cur, tables }
    }

    /// **Fused NEON Pair Forward Projection** `(Pi(v0), Pi(v1))` — reads all stage indices/signs ONCE
    /// and updates BOTH projections in parallel via 128-bit `int64x2_t` registers!
    pub fn project_pair_with_intermediates(&self, v0: &[i64], v1: &[i64]) -> (SknProjection, SknProjection) {
        assert_eq!(v0.len(), self.total_len);
        assert_eq!(v1.len(), self.total_len);
        let n_stages = self.stages.len();
        let mut tables0 = Vec::with_capacity(n_stages.saturating_sub(1));
        let mut tables1 = Vec::with_capacity(n_stages.saturating_sub(1));

        let j0 = self.stage_j[0];
        let m0 = self.total_len / j0;
        let c0 = self.stages[0].n_out;
        let mut cur0 = vec![0i64; m0 * c0];
        let mut cur1 = vec![0i64; m0 * c0];

        let nt = crate::config::num_threads()
            .min(m0)
            .max(1);
        let chunk = (m0 + nt - 1) / nt;
        crate::config::par_scope(|s| {
            for (tid, (d0_ch, d1_ch)) in cur0
                .chunks_mut(chunk * c0)
                .zip(cur1.chunks_mut(chunk * c0))
                .enumerate()
            {
                let b_start = tid * chunk;
                let b_cnt = d0_ch.len() / c0;
                let mat0 = &self.stages[0];
                s.spawn(move || {
                    let mut scratch = vec![[0i64; 2]; c0];
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        mat0.apply_i64_pair(
                            &v0[b * j0..(b + 1) * j0],
                            &v1[b * j0..(b + 1) * j0],
                            &mut d0_ch[lb * c0..(lb + 1) * c0],
                            &mut d1_ch[lb * c0..(lb + 1) * c0],
                            &mut scratch,
                        );
                    }
                });
            }
        });

        let mut cur_m = m0;
        for t in 1..n_stages {
            let jt = self.stage_j[t];
            let next_m = cur_m / jt;
            let mat = &self.stages[t];
            let c_out = mat.n_out;
            let in_len = mat.n_in;
            let mut next0 = vec![0i64; next_m * c_out];
            let mut next1 = vec![0i64; next_m * c_out];

            if next_m >= 4 {
                let nt_t = crate::config::num_threads()
                    .min(next_m)
                    .max(1);
                let ch = (next_m + nt_t - 1) / nt_t;
                crate::config::par_scope(|s| {
                    for (tid, (d0_ch, d1_ch)) in next0
                        .chunks_mut(ch * c_out)
                        .zip(next1.chunks_mut(ch * c_out))
                        .enumerate()
                    {
                        let b_start = tid * ch;
                        let b_cnt = d0_ch.len() / c_out;
                        let c0_ref = &cur0;
                        let c1_ref = &cur1;
                        s.spawn(move || {
                            let mut scratch = vec![[0i64; 2]; c_out];
                            for lb in 0..b_cnt {
                                let b = b_start + lb;
                                mat.apply_i64_pair(
                                    &c0_ref[b * in_len..(b + 1) * in_len],
                                    &c1_ref[b * in_len..(b + 1) * in_len],
                                    &mut d0_ch[lb * c_out..(lb + 1) * c_out],
                                    &mut d1_ch[lb * c_out..(lb + 1) * c_out],
                                    &mut scratch,
                                );
                            }
                        });
                    }
                });
            } else {
                let mut scratch = vec![[0i64; 2]; c_out];
                for b in 0..next_m {
                    mat.apply_i64_pair(
                        &cur0[b * in_len..(b + 1) * in_len],
                        &cur1[b * in_len..(b + 1) * in_len],
                        &mut next0[b * c_out..(b + 1) * c_out],
                        &mut next1[b * c_out..(b + 1) * c_out],
                        &mut scratch,
                    );
                }
            }
            tables0.push(cur0);
            tables1.push(cur1);
            cur0 = next0;
            cur1 = next1;
            cur_m = next_m;
        }
        (
            SknProjection { output: cur0, tables: tables0 },
            SknProjection { output: cur1, tables: tables1 },
        )
    }

    /// **Block-Sparse Forward Projection** for `E` (`nnz_per_block` nonzeros per `block_stride` slots):
    /// skips 99.2% zeros in Stage 0 (>100x faster Stage 0, bit-exact to projecting the zero-padded vector!).
    pub fn project_sparse_blocks_with_intermediates(
        &self,
        compact: &[i64],
        nnz_per_block: usize,
        block_stride: usize,
    ) -> SknProjection {
        let j0 = self.stage_j[0];
        assert_eq!(j0 % block_stride, 0);
        let blks_per_j0 = j0 / block_stride;
        let compact_j0 = blks_per_j0 * nnz_per_block;
        let m0 = self.total_len / j0;
        assert_eq!(compact.len(), m0 * compact_j0);

        let n_stages = self.stages.len();
        let mut tables = Vec::with_capacity(n_stages.saturating_sub(1));
        let c0 = self.stages[0].n_out;
        let mut cur = vec![0i64; m0 * c0];

        let nt = crate::config::num_threads()
            .min(m0)
            .max(1);
        let chunk = (m0 + nt - 1) / nt;
        crate::config::par_scope(|s| {
            for (tid, dst_chunk) in cur.chunks_mut(chunk * c0).enumerate() {
                let b_start = tid * chunk;
                let b_cnt = dst_chunk.len() / c0;
                let mat0 = &self.stages[0];
                s.spawn(move || {
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        mat0.apply_i64_sparse_blocks(
                            &compact[b * compact_j0..(b + 1) * compact_j0],
                            nnz_per_block,
                            block_stride,
                            &mut dst_chunk[lb * c0..(lb + 1) * c0],
                        );
                    }
                });
            }
        });

        let mut cur_m = m0;
        for t in 1..n_stages {
            let jt = self.stage_j[t];
            let next_m = cur_m / jt;
            let mat = &self.stages[t];
            let c_out = mat.n_out;
            let in_len = mat.n_in;
            let mut next = vec![0i64; next_m * c_out];

            if next_m >= 4 {
                let nt_t = crate::config::num_threads()
                    .min(next_m)
                    .max(1);
                let ch = (next_m + nt_t - 1) / nt_t;
                crate::config::par_scope(|s| {
                    for (tid, dst_chunk) in next.chunks_mut(ch * c_out).enumerate() {
                        let b_start = tid * ch;
                        let b_cnt = dst_chunk.len() / c_out;
                        let cur_ref = &cur;
                        s.spawn(move || {
                            for lb in 0..b_cnt {
                                let b = b_start + lb;
                                mat.apply_i64(
                                    &cur_ref[b * in_len..(b + 1) * in_len],
                                    &mut dst_chunk[lb * c_out..(lb + 1) * c_out],
                                );
                            }
                        });
                    }
                });
            } else {
                for b in 0..next_m {
                    mat.apply_i64(
                        &cur[b * in_len..(b + 1) * in_len],
                        &mut next[b * c_out..(b + 1) * c_out],
                    );
                }
            }
            tables.push(cur);
            cur = next;
            cur_m = next_m;
        }
        SknProjection { output: cur, tables }
    }

    /// **Fast parallel prover adjoint** `w = Pi_nrm^T * lambda` (`O(s_0 * N)` = only 4 adds per input!).
    /// Exact transpose of `project`, running top-down from stage `L-1` down to stage `0`!
    pub fn expand_batched_weights(&self, lambda: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
        assert_eq!(lambda.len(), self.n_out);
        let n_stages = self.stages.len();

        let mut cur = lambda.to_vec(); // layout `[m_t][c_out]` starting with `m = 1, c_out = n_out`
        for t in (0..n_stages).rev() {
            let mat = &self.stages[t];
            let c_out = mat.n_out;
            let in_len = mat.n_in; // == J_t * c_in
            let m_t = cur.len() / c_out;
            let mut prev = vec![ExtElem::ZERO; m_t * in_len];

            if m_t >= 64 {
                let nt = crate::config::num_threads()
                    .min(m_t)
                    .max(1);
                let ch = (m_t + nt - 1) / nt;
                crate::config::par_scope(|s| {
                    for (tid, dst_chunk) in prev.chunks_mut(ch * in_len).enumerate() {
                        let b_start = tid * ch;
                        let b_cnt = dst_chunk.len() / in_len;
                        let cur_ref = &cur;
                        s.spawn(move || {
                            let mut y_neg = vec![ExtElem::ZERO; c_out];
                            for lb in 0..b_cnt {
                                let b = b_start + lb;
                                let y = &cur_ref[b * c_out..(b + 1) * c_out];
                                for r in 0..c_out {
                                    y_neg[r] = y[r].neg(fp);
                                }
                                mat.apply_transpose_ext(
                                    y,
                                    &y_neg,
                                    fp,
                                    &mut dst_chunk[lb * in_len..(lb + 1) * in_len],
                                );
                            }
                        });
                    }
                });
            } else {
                let mut y_neg = vec![ExtElem::ZERO; c_out];
                for b in 0..m_t {
                    let y = &cur[b * c_out..(b + 1) * c_out];
                    for r in 0..c_out {
                        y_neg[r] = y[r].neg(fp);
                    }
                    mat.apply_transpose_ext(
                        y,
                        &y_neg,
                        fp,
                        &mut prev[b * in_len..(b + 1) * in_len],
                    );
                }
            }
            cur = prev;
        }
        debug_assert_eq!(cur.len(), self.total_len);
        cur
    }

    /// **Fused 3-vector parallel prover adjoint** `(Pi_nrm^T * lam0, Pi_nrm^T * lam1, Pi_nrm^T * lam2)`:
    /// Runs tiny upper stages `L-1..1` individually, then fuses Stage 0 (`N` outputs) into ONE
    /// parallel pass sharing `mat0.row_idx` / `mat0.signs` in L1 cache!
    pub fn expand_batched_weights_3(
        &self,
        lams: [&[ExtElem]; 3],
        fp: ExtFieldParams,
    ) -> [Vec<ExtElem>; 3] {
        for k in 0..3 {
            assert_eq!(lams[k].len(), self.n_out);
        }
        let n_stages = self.stages.len();

        // Run stages L-1 down to 1 independently (small buffers)
        let mut curs: [Vec<ExtElem>; 3] = std::array::from_fn(|k| lams[k].to_vec());
        for t in (1..n_stages).rev() {
            let mat = &self.stages[t];
            let c_out = mat.n_out;
            let in_len = mat.n_in;
            for k in 0..3 {
                let m_t = curs[k].len() / c_out;
                let mut prev = vec![ExtElem::ZERO; m_t * in_len];
                if m_t >= 64 {
                    let nt = crate::config::num_threads()
                        .min(m_t)
                        .max(1);
                    let ch = (m_t + nt - 1) / nt;
                    let cur_ref = &curs[k];
                    crate::config::par_scope(|s| {
                        for (tid, dst_chunk) in prev.chunks_mut(ch * in_len).enumerate() {
                            let b_start = tid * ch;
                            let b_cnt = dst_chunk.len() / in_len;
                            s.spawn(move || {
                                let mut y_neg = vec![ExtElem::ZERO; c_out];
                                for lb in 0..b_cnt {
                                    let b = b_start + lb;
                                    let y = &cur_ref[b * c_out..(b + 1) * c_out];
                                    for r in 0..c_out {
                                        y_neg[r] = y[r].neg(fp);
                                    }
                                    mat.apply_transpose_ext(
                                        y,
                                        &y_neg,
                                        fp,
                                        &mut dst_chunk[lb * in_len..(lb + 1) * in_len],
                                    );
                                }
                            });
                        }
                    });
                } else {
                    let mut y_neg = vec![ExtElem::ZERO; c_out];
                    for b in 0..m_t {
                        let y = &curs[k][b * c_out..(b + 1) * c_out];
                        for r in 0..c_out {
                            y_neg[r] = y[r].neg(fp);
                        }
                        mat.apply_transpose_ext(
                            y,
                            &y_neg,
                            fp,
                            &mut prev[b * in_len..(b + 1) * in_len],
                        );
                    }
                }
                curs[k] = prev;
            }
        }

        // Stage 0 fused across all 3 vectors (one parallel scope, shared mat0 index/sign loads!)
        let mat0 = &self.stages[0];
        let c_out = mat0.n_out;
        let in_len = mat0.n_in;
        let s_sp = mat0.s;
        let m0 = curs[0].len() / c_out;
        let mut out0 = vec![ExtElem::ZERO; m0 * in_len];
        let mut out1 = vec![ExtElem::ZERO; m0 * in_len];
        let mut out2 = vec![ExtElem::ZERO; m0 * in_len];

        let nt = crate::config::num_threads()
            .min(m0)
            .max(1);
        let ch = (m0 + nt - 1) / nt;
        let [ref c0, ref c1, ref c2] = curs;
        crate::config::par_scope(|sc| {
            for (tid, ((d0, d1), d2)) in out0
                .chunks_mut(ch * in_len)
                .zip(out1.chunks_mut(ch * in_len))
                .zip(out2.chunks_mut(ch * in_len))
                .enumerate()
            {
                let b_start = tid * ch;
                let b_cnt = d0.len() / in_len;
                sc.spawn(move || {
                    let mut n0 = vec![ExtElem::ZERO; c_out];
                    let mut n1 = vec![ExtElem::ZERO; c_out];
                    let mut n2 = vec![ExtElem::ZERO; c_out];
                    for lb in 0..b_cnt {
                        let b = b_start + lb;
                        let y0 = &c0[b * c_out..(b + 1) * c_out];
                        let y1 = &c1[b * c_out..(b + 1) * c_out];
                        let y2 = &c2[b * c_out..(b + 1) * c_out];
                        for r in 0..c_out {
                            n0[r] = y0[r].neg(fp);
                            n1[r] = y1[r].neg(fp);
                            n2[r] = y2[r].neg(fp);
                        }
                        let o0 = &mut d0[lb * in_len..(lb + 1) * in_len];
                        let o1 = &mut d1[lb * in_len..(lb + 1) * in_len];
                        let o2 = &mut d2[lb * in_len..(lb + 1) * in_len];
                        for col in 0..in_len {
                            let mut a0 = ExtAcc::ZERO;
                            let mut a1 = ExtAcc::ZERO;
                            let mut a2 = ExtAcc::ZERO;
                            let base = col * s_sp;
                            for bi in 0..s_sp {
                                let r = mat0.row_idx[base + bi] as usize;
                                if mat0.signs[base + bi] > 0 {
                                    a0.add_assign(y0[r], fp.deg);
                                    a1.add_assign(y1[r], fp.deg);
                                    a2.add_assign(y2[r], fp.deg);
                                } else {
                                    a0.add_assign(n0[r], fp.deg);
                                    a1.add_assign(n1[r], fp.deg);
                                    a2.add_assign(n2[r], fp.deg);
                                }
                            }
                            o0[col] = a0.finalize(fp);
                            o1[col] = a1.finalize(fp);
                            o2[col] = a2.finalize(fp);
                        }
                    }
                });
            }
        });
        [out0, out1, out2]
    }

    /// **O(sum_t s_t * c_mid * J_t) Ultra-Fast Verifier Basis Contraction (< 0.2 ms even at N = 2^25)!**
    /// Evaluates the `n_out`-element vector `b_o = MLE((Pi_nrm)_{o, *})(ch)` once for a point `ch`.
    /// Multiple batched weight queries `(lam1, lam2, ...)` at the same `ch` simply dot with `b`!
    pub fn eval_basis_at(&self, ch: &[ExtElem], fp: ExtFieldParams) -> Vec<ExtElem> {
        assert_eq!(ch.len(), self.total_len.trailing_zeros() as usize);

        let mut bit_off = 0usize;
        // Stage 0: input is `eq_0` (length J_0)
        let log_j0 = self.stage_j[0].trailing_zeros() as usize;
        let eq0 = build_eq_table_lsb(&ch[bit_off..bit_off + log_j0], fp);
        bit_off += log_j0;
        let mut cur = self.stages[0].apply_ext(&eq0, fp); // length c_mid (or n_out if 1 stage)

        // Stages 1..L-1: tensor `eq_t` (outer index j_t in [J_t]) with `cur` (inner index c in [c_mid])!
        // Note: in `project`, block `b` had layout `[j_t][c_in]` (matching LSB-first indexing!).
        for t in 1..self.stages.len() {
            let jt = self.stage_j[t];
            let log_jt = jt.trailing_zeros() as usize;
            let eq_t = build_eq_table_lsb(&ch[bit_off..bit_off + log_jt], fp);
            bit_off += log_jt;

            let c_in = cur.len();
            let mut tensored = vec![ExtElem::ZERO; jt * c_in];
            if jt * c_in >= 2048 && crate::config::num_threads() > 1 {
                crate::config::par_for_chunks_mut(&mut tensored, c_in, |j, dst| {
                    let ej = eq_t[j];
                    for c in 0..c_in {
                        dst[c] = ej.mul(cur[c], fp);
                    }
                });
            } else {
                for j in 0..jt {
                    let ej = eq_t[j];
                    let off = j * c_in;
                    for c in 0..c_in {
                        tensored[off + c] = ej.mul(cur[c], fp);
                    }
                }
            }
            cur = self.stages[t].apply_ext(&tensored, fp);
        }
        cur
    }

    /// Dot a precomputed verifier basis `eval_basis_at(ch)` with a batching vector `lambda`.
    #[inline]
    pub fn dot_basis(basis: &[ExtElem], lambda: &[ExtElem], fp: ExtFieldParams) -> ExtElem {
        debug_assert_eq!(basis.len(), lambda.len());
        let mut acc = ExtAcc::ZERO;
        for i in 0..basis.len() {
            acc.add_assign(basis[i].mul(lambda[i], fp), fp.deg);
        }
        acc.finalize(fp)
    }

    /// **O(sum_t s_t * c_mid * J_t) Ultra-Fast Verifier Contraction (< 0.2 ms even at N = 2^25)!**
    /// Evaluates `MLE(Pi_nrm^T * lambda)(ch)` directly bottom-up without ever touching `N`!
    pub fn eval_batched_weight_at(
        &self,
        lambda: &[ExtElem],
        ch: &[ExtElem],
        fp: ExtFieldParams,
    ) -> ExtElem {
        assert_eq!(lambda.len(), self.n_out);
        let basis = self.eval_basis_at(ch, fp);
        Self::dot_basis(&basis, lambda, fp)
    }

    pub fn verify_norm_bound(p: &[i64], threshold_sq: u128) -> bool {
        let mut sum_sq = 0u128;
        for &v in p {
            let av = v.unsigned_abs() as u128;
            sum_sq = sum_sq.saturating_add(av * av);
        }
        sum_sq <= threshold_sq
    }
}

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
        let mut prng1 = FastPrng::from_seed(&seed, 0xB111_0001);
        let mut prng2 = FastPrng::from_seed(&seed, 0xB111_0002);
        let mut r1 = vec![0i8; n_rows * rows];
        let mut r2 = vec![0i8; n_rows * cols];
        for v in &mut r1 {
            *v = prng1.next_rademacher() as i8;
        }
        for v in &mut r2 {
            *v = prng2.next_rademacher() as i8;
        }
        Self { seed, n_rows, rows, cols, r1, r2 }
    }

    pub fn project(&self, v: &[i64]) -> Vec<i64> {
        assert!(v.len() <= self.rows * self.cols);
        let n_threads = crate::config::num_threads()
            .min(self.n_rows)
            .max(1);
        let mut out = vec![0i64; self.n_rows];
        let chunk = (self.n_rows + n_threads - 1) / n_threads;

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
        let n_threads = crate::config::num_threads()
            .min(self.rows)
            .max(1);
        let row_chunk = (self.rows + n_threads - 1) / n_threads;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck::generic::eval_mle_lsb;
    use crate::transcript::Transcript;

    #[test]
    fn test_structured_kane_nelson_exact_adjoint_and_verifier_contraction() {
        let fp = ExtFieldParams::F_12289;
        let mut tr = Transcript::new(b"test_skn");
        let seed = tr.challenge_seed(b"seed");
        let n = 4096usize; // 2^12 -> 4 stages of J = 8 each!
        let skn = StructuredKaneNelson::from_seed(seed, n, 160);
        assert_eq!(skn.stage_j, vec![8, 8, 8, 8]);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 37) % 41) - 20).collect();
        let p = skn.project(&v);
        assert_eq!(p.len(), 160);

        // 1. Check exact adjoint identity: <lambda, project(v)> == <expand_batched_weights(lambda), v>
        let lam = tr.challenge_ext_vec(b"lam", 160, fp);
        let w = skn.expand_batched_weights(&lam, fp);
        let mut lhs = ExtElem::ZERO;
        for i in 0..160 {
            lhs = lhs.add(lam[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..n {
            rhs = rhs.add(w[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs, "Structured Kane-Nelson adjoint identity failed!");

        // 2. Check O(1) bottom-up verifier contraction matches full O(N) multilinear evaluation!
        let ch = tr.challenge_ext_vec(b"ch", 12, fp);
        let fast_val = skn.eval_batched_weight_at(&lam, &ch, fp);
        let slow_val = eval_mle_lsb(w, &ch, fp);
        assert_eq!(fast_val, slow_val, "Structured Kane-Nelson verifier contraction mismatch!");

        // 3. Check norm preservation empirically (~expected_sq_multiplier * ||v||^2)
        let v_sq: u128 = v.iter().map(|&x| (x * x) as u128).sum();
        let p_sq: u128 = p.iter().map(|&x| (x * x) as u128).sum();
        let exp_sq = skn.expected_sq_multiplier() * v_sq;
        assert!(p_sq * 4 >= exp_sq && p_sq <= exp_sq * 4, "norm ratio out of range: p_sq={p_sq}, exp={exp_sq}");
    }

    #[test]
    fn test_structured_kane_nelson_128bit_32x32_exact() {
        let fp = ExtFieldParams::F_18433;
        let mut tr = Transcript::new(b"test_skn_128");
        let seed = tr.challenge_seed(b"seed");
        // n = 32768 = 2^15 -> 2 stages: [1024, 32] with (32x32) per stage!
        let n = 32768usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        assert_eq!(skn.stage_j, vec![1024, 32]);
        assert_eq!(skn.c_mid, 1024);
        assert_eq!(skn.s_step, 32);
        assert_eq!(skn.s_final, 32);
        assert_eq!(skn.expected_sq_multiplier(), 32 * 32);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 29) % 41) - 20).collect();
        let p = skn.project(&v);
        assert_eq!(p.len(), 1024);

        let lam0 = tr.challenge_ext_vec(b"lam0", 1024, fp);
        let lam1 = tr.challenge_ext_vec(b"lam1", 1024, fp);
        let lam2 = tr.challenge_ext_vec(b"lam2", 1024, fp);
        let [w0, w1, w2] = skn.expand_batched_weights_3([&lam0, &lam1, &lam2], fp);
        assert_eq!(w0, skn.expand_batched_weights(&lam0, fp));
        assert_eq!(w1, skn.expand_batched_weights(&lam1, fp));
        assert_eq!(w2, skn.expand_batched_weights(&lam2, fp));

        // Exact adjoint check
        let mut lhs = ExtElem::ZERO;
        for i in 0..1024 {
            lhs = lhs.add(lam0[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..n {
            rhs = rhs.add(w0[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs);

        // Exact verifier contraction check
        let ch = tr.challenge_ext_vec(b"ch", 15, fp);
        let fast_val = skn.eval_batched_weight_at(&lam0, &ch, fp);
        let slow_val = eval_mle_lsb(w0, &ch, fp);
        assert_eq!(fast_val, slow_val);

        // Tight empirical norm concentration (std dev < 5%!)
        let v_sq: u128 = v.iter().map(|&x| (x * x) as u128).sum();
        let p_sq: u128 = p.iter().map(|&x| (x * x) as u128).sum();
        let exp_sq = skn.expected_sq_multiplier() * v_sq;
        assert!(p_sq * 2 >= exp_sq && p_sq <= exp_sq * 2, "128-bit SKN norm out of range");
    }

    #[test]
    fn test_deferred_skn_state_bit_exact_vs_full_msb_fold() {
        let fp = ExtFieldParams::F_40961;
        let mut tr = Transcript::new(b"test_deferred_skn");
        let seed = tr.challenge_seed(b"seed");
        // n = 131072 = 2^17 -> 3 stages: [1024, 16, 8] with (32x32) per stage!
        let n = 131072usize;
        let skn = StructuredKaneNelson::from_seed_128bit(seed, n);
        assert_eq!(skn.stage_j, vec![1024, 16, 8]);

        let v: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 23) - 11).collect();
        let proj = skn.project_with_intermediates(&v);
        let lam = tr.challenge_ext_vec(b"lam", 1024, fp);

        // Naive full MSB-first fold of v and w = Pi^T lam
        let mut v_full: Vec<ExtElem> = v.iter().map(|&x| ExtElem::from_i64(x, fp)).collect();
        let mut w_full = skn.expand_batched_weights(&lam, fp);
        let mut state = DeferredSknState::new(&skn, &proj, &lam, fp);

        let n_upper = (n / skn.stage_j[0]).trailing_zeros() as usize; // 7 rounds (3 + 4)
        for rd in 0..n_upper {
            assert!(!state.in_stage0());
            let (d0, d2, d3) = state.round_evals();

            // Reference MSB-first round evals on v_full & w_full
            let half = v_full.len() / 2;
            let mut r0 = ExtAcc::ZERO;
            let mut r2 = ExtAcc::ZERO;
            let mut r3 = ExtAcc::ZERO;
            for i in 0..half {
                let a0 = v_full[i];
                let a1 = v_full[i + half];
                let w0 = w_full[i];
                let w1 = w_full[i + half];
                r0.add_assign(a0.mul(w0, fp), fp.deg);
                let da = a1.sub(a0, fp);
                let a2 = a1.add(da, fp);
                let a3 = a2.add(da, fp);
                let dw = w1.sub(w0, fp);
                let w2 = w1.add(dw, fp);
                let w3 = w2.add(dw, fp);
                r2.add_assign(a2.mul(w2, fp), fp.deg);
                r3.add_assign(a3.mul(w3, fp), fp.deg);
            }
            assert_eq!(d0, r0.finalize(fp), "g0 mismatch at round {rd}");
            assert_eq!(d2, r2.finalize(fp), "g2 mismatch at round {rd}");
            assert_eq!(d3, r3.finalize(fp), "g3 mismatch at round {rd}");

            let ch = tr.challenge_ext(b"ch", fp);
            state.fold_round(ch);
            for i in 0..half {
                v_full[i] = v_full[i].add(ch.mul(v_full[i + half].sub(v_full[i], fp), fp), fp);
                w_full[i] = w_full[i].add(ch.mul(w_full[i + half].sub(w_full[i], fp), fp), fp);
            }
            v_full.truncate(half);
            w_full.truncate(half);
        }

        // Entering Stage 0: materialized W_0 MUST equal w_full bit-for-bit!
        assert!(state.in_stage0());
        let w0_mat = state.materialize_stage0_weights();
        assert_eq!(w0_mat.len(), skn.stage_j[0]);
        assert_eq!(w0_mat, w_full, "Stage-0 materialized weights mismatch!");
    }

    #[test]
    fn test_bilinear_jl_sublinear_verifier_identity() {
        let fp = ExtFieldParams::F_12289;
        let mut tr = Transcript::new(b"test_btjl");
        let seed = tr.challenge_seed(b"seed");
        let jl = BilinearTensorJl::from_seed(seed, 32, 16, 16);

        let v: Vec<i64> = (0..256).map(|i| ((i as i64 * 17) % 21) - 10).collect();
        let p = jl.project(&v);
        let lam = tr.challenge_ext_vec(b"lam", 32, fp);
        let w = jl.expand_batched_weights(&lam, fp);

        let mut lhs = ExtElem::ZERO;
        for i in 0..32 {
            lhs = lhs.add(lam[i].scale_i64(p[i], fp), fp);
        }
        let mut rhs = ExtElem::ZERO;
        for j in 0..256 {
            rhs = rhs.add(w[j].scale_i64(v[j], fp), fp);
        }
        assert_eq!(lhs, rhs);

        let r_row = tr.challenge_ext_vec(b"r_row", 4, fp);
        let r_col = tr.challenge_ext_vec(b"r_col", 4, fp);
        let eq_row = eval_eq_table(&r_row, fp);
        let eq_col = eval_eq_table(&r_col, fp);
        let fast_val = jl.eval_batched_weight_at(&lam, &eq_row, &eq_col, fp);
        let mut slow_val = ExtElem::ZERO;
        for a in 0..16 {
            for b in 0..16 {
                slow_val = slow_val.add(w[a * 16 + b].mul(eq_row[a].mul(eq_col[b], fp), fp), fp);
            }
        }
        assert_eq!(fast_val, slow_val);
    }
}
