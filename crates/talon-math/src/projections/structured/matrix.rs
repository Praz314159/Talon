//! Block-sparse Kane–Nelson matrix primitive (`KaneNelsonMatrix`).

use crate::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use crate::transcript::Shake256;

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
        assert!(
            s >= 1 && n_out >= s && n_out.is_multiple_of(s),
            "n_out must be divisible by s"
        );
        assert!(
            n_out <= 65536,
            "KaneNelsonMatrix: n_out ({n_out}) exceeds u16 row_idx limit 65536"
        );
        let block_size = n_out / s;
        let mut xof = Shake256::from_seed_domain(seed, stream_id);
        let total = n_in * s;
        let mut row_idx = vec![0u16; total];
        let mut signs = vec![0i8; total];
        if block_size.is_power_of_two() {
            let mask = block_size - 1;
            let mut idx = 0usize;
            for _ in 0..n_in {
                let mut base_row = 0usize;
                for _ in 0..s {
                    let r = xof.squeeze_u64();
                    let off = (r as usize) & mask;
                    let sgn = if ((r >> 32) & 1) == 0 { 1i8 } else { -1i8 };
                    row_idx[idx] = (base_row + off) as u16;
                    signs[idx] = sgn;
                    idx += 1;
                    base_row += block_size;
                }
            }
        } else {
            let b_u64 = block_size as u64;
            let lim = (u64::MAX / b_u64) * b_u64;
            let mut idx = 0usize;
            for _ in 0..n_in {
                let mut base_row = 0usize;
                for _ in 0..s {
                    let off = loop {
                        let r = xof.squeeze_u64();
                        if r < lim {
                            break (r % b_u64) as usize;
                        }
                    };
                    let sgn = if (xof.squeeze_u64() & 1) == 0 {
                        1i8
                    } else {
                        -1i8
                    };
                    row_idx[idx] = (base_row + off) as u16;
                    signs[idx] = sgn;
                    idx += 1;
                    base_row += block_size;
                }
            }
        }
        Self {
            n_in,
            n_out,
            s,
            block_size,
            row_idx,
            signs,
        }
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
            if s.is_multiple_of(4) {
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
            let chunk = self.n_in.div_ceil(n_chunks);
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
    pub fn apply_transpose_ext(
        &self,
        y: &[ExtElem],
        y_neg: &[ExtElem],
        fp: ExtFieldParams,
        out: &mut [ExtElem],
    ) {
        debug_assert_eq!(y.len(), self.n_out);
        debug_assert_eq!(out.len(), self.n_in);
        let s = self.s;
        if s == 4 {
            // Fast path for Stage 0..L-2 (`s_step = 4`): 3 SIMD ExtElem::adds instead of ExtAcc + 10 Barretts!
            for col in 0..self.n_in {
                let base = col * 4;
                let v0 = if self.signs[base] > 0 {
                    y[self.row_idx[base] as usize]
                } else {
                    y_neg[self.row_idx[base] as usize]
                };
                let v1 = if self.signs[base + 1] > 0 {
                    y[self.row_idx[base + 1] as usize]
                } else {
                    y_neg[self.row_idx[base + 1] as usize]
                };
                let v2 = if self.signs[base + 2] > 0 {
                    y[self.row_idx[base + 2] as usize]
                } else {
                    y_neg[self.row_idx[base + 2] as usize]
                };
                let v3 = if self.signs[base + 3] > 0 {
                    y[self.row_idx[base + 3] as usize]
                } else {
                    y_neg[self.row_idx[base + 3] as usize]
                };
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
