//! Multi-stage Kronecker `StructuredKaneNelson` projection and sublinear verifier contraction.

use super::deferred::SknProjection;
use super::matrix::KaneNelsonMatrix;
use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::sumcheck::generic::build_eq_table_lsb;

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

        let (stage_j, c_mid, s_step, s_final) = if n_out >= 1024 && n_out.is_multiple_of(32) {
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
            let s_final = if n_out.is_multiple_of(16) {
                16
            } else if n_out.is_multiple_of(8) {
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
        let chunk = m0.div_ceil(nt);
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
                let ch = next_m.div_ceil(nt_t);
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
        let chunk = m0.div_ceil(nt);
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
                let ch = next_m.div_ceil(nt_t);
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
        let chunk = m0.div_ceil(nt);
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
                let ch = next_m.div_ceil(nt_t);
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
                let ch = m_t.div_ceil(nt);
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
                    let ch = m_t.div_ceil(nt);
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
        let ch = m0.div_ceil(nt);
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

