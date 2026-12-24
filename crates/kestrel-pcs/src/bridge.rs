//! Core helpers for 2-tier Kestrel stage commits, folding, bridge sumchecks, and sparse one-hot witnesses.

use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_map_range};
use talon_math::field::goldilocks::{gl_add_nc, gl_canon, gl_from_i64, gl_mul_nc, GOLDILOCKS_P};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, eval_eq_q64_lsb, q_add, q_reduce128, Challenge128,
    DualNegacyclicNtt128, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D,
};
use talon_math::projections::bin1::{Bin1Proj256, Bin1Proj2Level};
use talon_math::projections::kane_nelson::KnProjection;
use talon_math::transcript::{Shake256, Transcript};

use crate::gadget::{
    build_doubled_q64ext, decompose_i64_b8, eval_eq_bits_q64, eval_gadget_weight_q64,
    gadget_decompose_q64_b8, negacyclic_conv_dot_q64ext, B8_POWS_U64, KR_ELL_G, KR_LOG_ELL_G,
};
use crate::params::KestrelStageParams;
#[cfg(target_arch = "x86_64")]
use crate::tree_ajtai::shared_ifma_ntt;
use crate::tree_ajtai::Q64SisNode;
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::{ifma_p_to_centered_i64, reduce_ifma_acc};

/// Sentinel value in [`SparseOneHotWitness::hot_indices`] denoting an all-zero `(c, t)` row.
pub const ONE_HOT_ABSENT: u16 = u16::MAX;

/// Compact streaming representation of `num_cols` one-hot binary polynomials of arity
/// `log2(t_len) + log2(k_len)` (flat index `(c << (log_t + log_k)) | (t << log_k) | k`),
/// implicitly zero-padded to `m_len >= num_cols * t_len * k_len`.
///
/// For each column `c in 0..num_cols` and cycle `t in 0..t_len`, `hot_indices[c][t]` holds
/// the hot address `k < k_len`, or [`ONE_HOT_ABSENT`] (`u16::MAX`) if that `(c, t)` row is all-zero.
#[derive(Clone, Debug)]
pub struct SparseOneHotWitness {
    pub num_cols: usize,
    pub t_len: usize,
    pub k_len: usize,
    pub hot_indices: Vec<Vec<u16>>,
}

impl SparseOneHotWitness {
    /// Validate O(1) structural shape invariants without scanning every hot index.
    pub(crate) fn validate_shape(&self, m_len: usize) {
        assert!(
            self.t_len.is_power_of_two() && self.k_len.is_power_of_two(),
            "SparseOneHotWitness: t_len and k_len must be powers of two"
        );
        assert!(
            self.k_len <= (ONE_HOT_ABSENT as usize),
            "SparseOneHotWitness: k_len ({}) exceeds u16::MAX sentinel capacity",
            self.k_len
        );
        assert_eq!(
            self.hot_indices.len(),
            self.num_cols,
            "SparseOneHotWitness: hot_indices.len() != num_cols"
        );
        let poly_len = self
            .t_len
            .checked_mul(self.k_len)
            .expect("SparseOneHotWitness: t_len * k_len overflow");
        let total = self
            .num_cols
            .checked_mul(poly_len)
            .expect("SparseOneHotWitness: num_cols * t_len * k_len overflow");
        assert!(
            total <= m_len,
            "SparseOneHotWitness: witness size ({total}) exceeds m_len ({m_len})"
        );
        for (c, row) in self.hot_indices.iter().enumerate() {
            assert_eq!(
                row.len(),
                self.t_len,
                "SparseOneHotWitness: hot_indices[{c}].len() != t_len"
            );
        }
    }

    /// Validate shape invariants and bounds on every hot index (`hk == ONE_HOT_ABSENT || hk < k_len`)
    /// in parallel across columns.
    pub fn validate(&self, m_len: usize) {
        self.validate_shape(m_len);
        let k_len = self.k_len;
        let bad: Vec<Option<(usize, usize, u16)>> = par_map_range(self.num_cols, |c| {
            let row = &self.hot_indices[c];
            for (t, &hk) in row.iter().enumerate() {
                if hk != ONE_HOT_ABSENT && (hk as usize) >= k_len {
                    return Some((c, t, hk));
                }
            }
            None
        });
        if let Some((c, t, hk)) = bad.into_iter().flatten().next() {
            panic!(
                "SparseOneHotWitness: hot_indices[{c}][{t}] = {hk} >= k_len ({k_len})"
            );
        }
    }

    /// Materialize the dense `i64` witness of length `m_len` (used only for small `m_len` or tests).
    pub fn to_dense_i64(&self, m_len: usize) -> Vec<i64> {
        self.validate(m_len);
        let poly_len = self.t_len * self.k_len;
        let mut w = vec![0i64; m_len];
        for c in 0..self.num_cols {
            let base = c * poly_len;
            let row = &self.hot_indices[c];
            for (t, &hk) in row.iter().enumerate() {
                if hk != ONE_HOT_ABSENT {
                    w[base + t * self.k_len + (hk as usize)] = 1;
                }
            }
        }
        w
    }
}

/// Commit a 2-tier Stage-0 `SparseOneHotWitness` directly in zero-NTT coefficient domain,
/// bit-exact with `commit_2tier_stage(st, &witness.to_dense_i64(m_len))`.
pub(crate) fn commit_2tier_stage_one_hot(
    st: &KestrelStageParams,
    witness: &SparseOneHotWitness,
) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    witness.validate(lay.in_polys * R128_D);
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let log_poly = poly_scalars.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;

    let kappa = st.a_tree.kappa;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(lay.m_i);

    let key = st.a_tree.flat_stream_key();
    // 64 polys x kappa <= 6 x 256 u64 = 768 KiB (stays inside Zen 5's 1 MiB per-core L2 cache)
    // and reuse one pre-allocated tile buffer across all tiles to avoid repeated page faults.
    const ONE_HOT_TILE: usize = 64;
    let tile_polys = ONE_HOT_TILE.min(lay.r_i);
    let tile_len = tile_polys * R128_D;
    let n_tiles = lay.r_i / tile_polys;
    let mut a_tile_ext = vec![[0u64; 2 * R128_D]; kappa * tile_polys];
    let mut col_nodes = vec![Q64SisNode::zero(kappa); active_m];
    let gen_chunk = ((kappa * tile_polys) / (num_threads().max(1) * 2)).max(1);
    for ti in 0..n_tiles {
        let rho_base = ti * tile_polys;
        par_for_chunks_mut(&mut a_tile_ext, gen_chunk, |ci, dst| {
            let base_idx = ci * gen_chunk;
            for (off, slot) in dst.iter_mut().enumerate() {
                let idx = base_idx + off;
                let k = idx / tile_polys;
                let dj = idx % tile_polys;
                *slot = key.gen_poly_ext(k, rho_base + dj);
            }
        });
        let tile_ref = &a_tile_ext;
        let chunk_cols = (active_m / (num_threads().max(1) * 2)).clamp(1, 8);
        par_for_chunks_mut(&mut col_nodes, chunk_cols, |ci, dst_nodes| {
            let mut ops: Vec<(u16, u8)> = Vec::with_capacity((tile_len >> log_k).max(1));
            #[cfg(target_arch = "x86_64")]
            let mut tmp = [0u64; R128_D];
            for (dj_col, dst_node) in dst_nodes.iter_mut().enumerate() {
                let j = ci * chunk_cols + dj_col;
                let leaf_start = j * col_scalars + rho_base * R128_D;
                let leaf_end = leaf_start + tile_len;
                if (leaf_start >> log_poly) >= witness.num_cols {
                    continue;
                }
                ops.clear();
                let cyc_start = leaf_start >> log_k;
                let cyc_end = (leaf_end - 1) >> log_k;
                for cyc_abs in cyc_start..=cyc_end {
                    let c = cyc_abs >> log_t;
                    if c >= witness.num_cols {
                        break;
                    }
                    let t = cyc_abs & t_mask;
                    let hk = witness.hot_indices[c][t];
                    if hk != ONE_HOT_ABSENT {
                        let pos_abs = (cyc_abs << log_k) | (hk as usize);
                        if pos_abs >= leaf_start && pos_abs < leaf_end {
                            let local = pos_abs - leaf_start;
                            let poly_idx = (local >> R128_LOG_D) as u16;
                            let pos = local & (R128_D - 1);
                            ops.push((poly_idx, (R128_D - pos) as u8));
                        }
                    }
                }
                if ops.is_empty() {
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    for k in 0..kappa {
                        let row_table = &tile_ref[k * tile_polys..(k + 1) * tile_polys];
                        unsafe {
                            talon_math::arch::avx512::x86::q64_sparse_leaf_acc_avx512(
                                row_table, &ops, &mut tmp,
                            );
                        }
                        let dst = &mut dst_node.polys[k];
                        for i in 0..R128_D {
                            dst[i] = q_add(dst[i], tmp[i]);
                        }
                    }
                    continue;
                }
                for k in 0..kappa {
                    let row_table = &tile_ref[k * tile_polys..(k + 1) * tile_polys];
                    let mut acc = [0u128; R128_D];
                    for &(poly_idx, off) in &ops {
                        let src =
                            &row_table[poly_idx as usize][off as usize..off as usize + R128_D];
                        for i in 0..R128_D {
                            acc[i] += src[i] as u128;
                        }
                    }
                    let dst = &mut dst_node.polys[k];
                    for i in 0..R128_D {
                        dst[i] = q_add(dst[i], q_reduce128(acc[i]));
                    }
                }
            }
        });
    }

    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(active_m, |j| {
        let node = &col_nodes[j];
        let mut da = vec![0i64; col_ta_scalars];
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        let mut db = vec![0i64; col_tb_scalars];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        (da, db)
    });

    let mut t_hat_a = vec![0i64; lay.t_block.size * R128_D];
    let mut t_hat_b = vec![0i64; lay.tb_block.map(|b| b.size * R128_D).unwrap_or(0)];
    for (j, (da, db)) in col_pairs.into_iter().enumerate() {
        t_hat_a[j * col_ta_scalars..(j + 1) * col_ta_scalars].copy_from_slice(&da);
        if col_tb_scalars > 0 {
            t_hat_b[j * col_tb_scalars..(j + 1) * col_tb_scalars].copy_from_slice(&db);
        }
    }
    debug_assert_eq!(t_hat_a.len(), lay.t_block.size * R128_D);

    let mut u = st.b_tree.commit_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Sparse one-hot Stage-0 evaluation `Z_{0,j}(Y)`, bit-exact with `compute_stage_zs`.
pub(crate) fn compute_stage_zs_one_hot(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    r_poly: &[Q64Ext],
) -> Vec<[Q64Ext; R128_D]> {
    witness.validate_shape(r_i * m_i * R128_D);
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    debug_assert_eq!(eq_poly.len(), r_i);
    let col_scalars = r_i * R128_D;
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(m_i);

    let mut out = par_map_range(active_m, |j| {
        let start_idx = j * col_scalars;
        let end_idx = start_idx + col_scalars;
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        let cyc_start = start_idx >> log_k;
        let cyc_end = (end_idx - 1) >> log_k;
        for cyc_abs in cyc_start..=cyc_end {
            let c = cyc_abs >> log_t;
            if c >= witness.num_cols {
                break;
            }
            let t = cyc_abs & t_mask;
            let hk = witness.hot_indices[c][t];
            if hk != ONE_HOT_ABSENT {
                let pos_abs = (cyc_abs << log_k) | (hk as usize);
                if pos_abs >= start_idx && pos_abs < end_idx {
                    let local = pos_abs - start_idx;
                    let rho = local >> R128_LOG_D;
                    let coeff = local & (R128_D - 1);
                    acc[coeff].add_assign(eq_poly[rho]);
                }
            }
        }
        let mut res = [Q64Ext::ZERO; R128_D];
        for k in 0..R128_D {
            res[k] = acc[k].finalize();
        }
        res
    });
    out.resize(m_i, [Q64Ext::ZERO; R128_D]);
    out
}

/// Sparse one-hot Stage-0 folding `w_0 = sum_j c_j * W_{0,:,j}` and base-2^8 decomposition,
/// using row-tiled sequential reads and AVX-512 `i32` register-resident folding,
/// bit-exact with `fold_and_decompose_w`.
pub(crate) fn fold_and_decompose_w_one_hot(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ell_w: usize,
    ell_w_pad: usize,
) -> Vec<i64> {
    witness.validate_shape(r_i * m_i * R128_D);
    let col_scalars = r_i * R128_D;
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(m_i);
    assert!(
        active_m <= (u16::MAX as usize),
        "fold_and_decompose_w_one_hot: active_m exceeds u16 column index capacity"
    );

    // Prebuild doubled `[-c_j || +c_j]` `i32` tables (`active_m * 1 KiB`, L2-resident!)
    let mut cs_ext = vec![[0i32; 2 * R128_D]; active_m];
    for j in 0..active_m {
        let cj = &cs[j];
        for t in 0..32 {
            let idx = cj.nz_idx[t] as usize;
            let sgn = cj.nz_sgn[t] as i32;
            cs_ext[j][idx] = -sgn;
            cs_ext[j][R128_D + idx] = sgn;
        }
    }

    const TILE: usize = 64;
    let tile_rows = TILE.min(r_i);
    let n_tiles = r_i / tile_rows;
    let tile_results: Vec<Vec<[i64; R128_D]>> = par_map_range(n_tiles, |ti| {
        let rho_base = ti * tile_rows;
        let tile_off = rho_base * R128_D;
        let tile_scalars = tile_rows * R128_D;
        let mut ops_per_row: Vec<Vec<(u16, u8)>> = (0..tile_rows)
            .map(|_| Vec::with_capacity(active_m * (R128_D >> log_k).max(1) / 2))
            .collect();

        for j in 0..active_m {
            let block_start = j * col_scalars + tile_off;
            let block_end = block_start + tile_scalars;
            let cyc_start = block_start >> log_k;
            let cyc_end = (block_end - 1) >> log_k;
            for cyc_abs in cyc_start..=cyc_end {
                let c = cyc_abs >> log_t;
                if c >= witness.num_cols {
                    break;
                }
                let t = cyc_abs & t_mask;
                let hk = witness.hot_indices[c][t];
                if hk != ONE_HOT_ABSENT {
                    let pos_abs = (cyc_abs << log_k) | (hk as usize);
                    if pos_abs >= block_start && pos_abs < block_end {
                        let local = pos_abs - block_start;
                        let local_rho = local >> R128_LOG_D;
                        let pos = local & (R128_D - 1);
                        ops_per_row[local_rho].push((j as u16, (R128_D - pos) as u8));
                    }
                }
            }
        }

        let mut rows = vec![[0i64; R128_D]; tile_rows];
        for r in 0..tile_rows {
            let ops = &ops_per_row[r];
            if ops.is_empty() {
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if talon_math::arch::avx512::has_avx512_q64() {
                unsafe {
                    talon_math::arch::avx512::x86::fold_one_hot_i32_avx512(
                        &cs_ext,
                        ops,
                        &mut rows[r],
                    );
                }
                continue;
            }
            for &(col_j, off) in ops {
                let src = &cs_ext[col_j as usize][off as usize..off as usize + R128_D];
                for i in 0..R128_D {
                    rows[r][i] += src[i] as i64;
                }
            }
        }
        rows
    });

    let mut w_hat = vec![0i64; ell_w_pad * r_i * R128_D];
    if ell_w == 1 {
        par_for_chunks_mut(&mut w_hat[..r_i * R128_D], tile_rows * R128_D, |ti, dst| {
            for (r, row) in tile_results[ti].iter().enumerate() {
                dst[r * R128_D..(r + 1) * R128_D].copy_from_slice(row);
            }
        });
    } else {
        let mut digits = [0i64; 8];
        for (ti, tile) in tile_results.iter().enumerate() {
            for (r, row) in tile.iter().enumerate() {
                let rho = ti * tile_rows + r;
                for coeff in 0..R128_D {
                    decompose_i64_b8(row[coeff], ell_w, &mut digits[..ell_w]);
                    for l in 0..ell_w {
                        w_hat[(l * r_i + rho) * R128_D + coeff] = digits[l];
                    }
                }
            }
        }
    }
    w_hat
}

/// Commit a 2-tier stage matrix `W_i` (`m_i` contiguous columns of `r_i * 128` scalars)
/// returning `(u_i, T_hat_a, T_hat_b)` where `u_i = B_a(T_hat_a) + B_b(T_hat_b) (mod q)`.
pub(crate) fn commit_2tier_stage(st: &KestrelStageParams, w: &[i64]) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(w.len(), lay.in_polys * R128_D);

    let col_nodes = st.a_tree.commit_many_cols_i64(w, lay.m_i);
    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(lay.m_i, |j| {
        let node = &col_nodes[j];
        if node.polys.iter().all(|p| p.iter().all(|&c| c == 0)) {
            return (vec![0i64; col_ta_scalars], vec![0i64; col_tb_scalars]);
        }
        let mut da = vec![0i64; col_ta_scalars];
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        let mut db = vec![0i64; col_tb_scalars];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        (da, db)
    });
    let mut t_hat_a = Vec::with_capacity(lay.t_block.size * R128_D);
    let mut t_hat_b = Vec::with_capacity(lay.tb_block.map(|b| b.size * R128_D).unwrap_or(0));
    for (mut da, mut db) in col_pairs {
        t_hat_a.append(&mut da);
        t_hat_b.append(&mut db);
    }
    debug_assert_eq!(t_hat_a.len(), lay.t_block.size * R128_D);

    let mut u = st.b_tree.commit_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Commit half (`m_i / 2` columns) of a 2-tier stage matrix `W_i` (skipping all-zero columns!),
/// returning `(u_half, t_hat_a_half, t_hat_b_half)` for Split-Root binding!
pub(crate) fn commit_2tier_stage_half(st: &KestrelStageParams, w_half: &[i64]) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let half_m = lay.m_i / 2;
    let col_scalars = lay.r_i * R128_D;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(w_half.len(), half_m * col_scalars);

    let col_nodes = st.a_tree.commit_many_cols_i64(w_half, half_m);
    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(half_m, |j| {
        let node = &col_nodes[j];
        if node.polys.iter().all(|p| p.iter().all(|&c| c == 0)) {
            return (vec![0i64; col_ta_scalars], vec![0i64; col_tb_scalars]);
        }
        let mut da = vec![0i64; col_ta_scalars];
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        let mut db = vec![0i64; col_tb_scalars];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        (da, db)
    });
    let mut t_hat_a = Vec::with_capacity((lay.t_block.size / 2) * R128_D);
    let mut t_hat_b = Vec::with_capacity(lay.tb_block.map(|b| (b.size / 2) * R128_D).unwrap_or(0));
    for (mut da, mut db) in col_pairs {
        t_hat_a.append(&mut da);
        t_hat_b.append(&mut db);
    }

    let mut u = st.b_tree.commit_half_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_half_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Compute per-column evaluation polynomials `Z_{i,j}(Y) = sum_rho eq(r_poly, rho) * W_{i,rho,j}(Y)`
/// in parallel across columns `j = 0..m_i`.
pub(crate) fn compute_stage_zs(w: &[i64], r_i: usize, m_i: usize, r_poly: &[Q64Ext]) -> Vec<[Q64Ext; R128_D]> {
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    debug_assert_eq!(eq_poly.len(), r_i);
    let col_scalars = r_i * R128_D;
    par_map_range(m_i, |j| {
        let col = &w[j * col_scalars..(j + 1) * col_scalars];
        #[cfg(target_arch = "x86_64")]
        if talon_math::arch::avx512::has_avx512_ifma() && r_i >= 4 {
            let mut out = [Q64Ext::ZERO; R128_D];
            let ok = unsafe {
                talon_math::arch::avx512::x86::ifma_stage_zs_col_32b_avx512(
                    col, &eq_poly, r_i, &mut out,
                )
            };
            if ok {
                return out;
            }
        }
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        for rho in 0..r_i {
            let sl = &col[rho * R128_D..(rho + 1) * R128_D];
            let e = eq_poly[rho];
            for k in 0..R128_D {
                let v = sl[k];
                if v != 0 {
                    acc[k].add_scaled_i64(e, v);
                }
            }
        }
        let mut out = [Q64Ext::ZERO; R128_D];
        for k in 0..R128_D {
            out[k] = acc[k].finalize();
        }
        out
    })
}

/// Fold `w_i = sum_{j=0}^{m_i-1} c_{i,j} * W_{i,:,j}` in L2-hot `rho` bands with `j`-outer streaming
/// and 1-prime negacyclic NTT (50-bit AVX-512IFMA on Zen 4/5, 64-bit Goldilocks otherwise),
/// then base-$2^8$ decompose into `ell_w_pad` contiguous blocks of `r_i` polynomials!
/// Automatically falls back to exact integer `mac_i64` if any witness entry exceeds the 1-prime bound.
pub(crate) fn fold_and_decompose_w(
    w: &[i64],
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ell_w: usize,
    ell_w_pad: usize,
    ntt: &DualNegacyclicNtt128,
) -> Vec<i64> {
    let col_scalars = r_i * R128_D;
    let nt = num_threads().max(1);
    let band_rows = (r_i / nt).clamp(16, 256).min(r_i).next_power_of_two().min(r_i);
    let n_bands = r_i.div_ceil(band_rows);

    let fold_band_scalar = |rho_start: usize, b_len: usize| -> Vec<[i64; R128_D]> {
        let mut accs = vec![[0i64; R128_D]; b_len];
        for j in 0..m_i {
            let col_base = j * col_scalars + rho_start * R128_D;
            let cj = &cs[j];
            for lr in 0..b_len {
                let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                cj.mac_i64(&mut accs[lr], src);
            }
        }
        accs
    };

    // Fast Path 1: 50-bit AVX-512IFMA 1-prime NTT fold (exact for `|w| < 2^32`, `m_i <= 2048`)
    #[cfg(target_arch = "x86_64")]
    let bands: Vec<Vec<[i64; R128_D]>> = if talon_math::arch::avx512::has_avx512_ifma()
        && m_i <= 2048
        && m_i >= 4
    {
        let ifma = shared_ifma_ntt();
        let plan0 = &ifma.plans[0];
        let p0 = plan0.p;
        let c0 = plan0.c;
        let c_hat: Vec<[u64; R128_D]> = (0..m_i)
            .map(|j| {
                let mut cp = [0u64; R128_D];
                for t in 0..32 {
                    let idx = cs[j].nz_idx[t] as usize;
                    cp[idx] = if cs[j].nz_sgn[t] > 0 { 1 } else { p0 - 1 };
                }
                plan0.forward_canonical(&mut cp);
                cp
            })
            .collect();

        par_map_range(n_bands, |bi| {
            let rho_start = bi * band_rows;
            let b_len = (r_i - rho_start).min(band_rows);
            let mut acc_lo = vec![[0u64; R128_D]; b_len];
            let mut acc_hi = vec![[0u64; R128_D]; b_len];
            let mut acc_mod = vec![[0u64; R128_D]; b_len];
            let mut x = [0u64; R128_D];
            let mut ov = false;

            // Process `j` in chunks of at most 512 so deferred IFMA `acc_lo < 512 * 2^52 < 2^64` never overflows
            let mut j_start = 0usize;
            while j_start < m_i && !ov {
                let j_end = (j_start + 512).min(m_i);
                for lr in 0..b_len {
                    acc_lo[lr] = [0u64; R128_D];
                    acc_hi[lr] = [0u64; R128_D];
                }
                for j in j_start..j_end {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        unsafe {
                            let or_mag =
                                talon_math::arch::avx512::x86::ifma_i64_small_to_p_128_avx512(
                                    src, &mut x, p0,
                                );
                            if or_mag == 0 {
                                continue;
                            }
                            if or_mag >= (1u64 << 32) {
                                ov = true;
                                break;
                            }
                            talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut x, plan0);
                            talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                &mut acc_lo[lr],
                                &mut acc_hi[lr],
                                ch,
                                &x,
                            );
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if !ov {
                    for lr in 0..b_len {
                        for k in 0..R128_D {
                            let r = reduce_ifma_acc(acc_lo[lr][k], acc_hi[lr][k], p0, c0);
                            let s = acc_mod[lr][k] + r;
                            acc_mod[lr][k] = if s >= p0 { s - p0 } else { s };
                        }
                    }
                }
                j_start = j_end;
            }

            if ov {
                return fold_band_scalar(rho_start, b_len);
            }
            let mut out = vec![[0i64; R128_D]; b_len];
            for lr in 0..b_len {
                let mut poly = acc_mod[lr];
                unsafe {
                    talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(&mut poly, plan0);
                }
                for k in 0..R128_D {
                    out[lr][k] = ifma_p_to_centered_i64(poly[k], p0);
                }
            }
            out
        })
    } else {
        // Portable Fast Path: 64-bit Goldilocks 1-prime NTT fold (exact for `|w| < 2^44`, `m_i <= 4096`)
        let use_gl = m_i >= 8 && m_i <= 4096;
        if use_gl {
            let c_hat: Vec<[u64; R128_D]> = (0..m_i)
                .map(|j| {
                    let mut cp = [0u64; R128_D];
                    for t in 0..32 {
                        let idx = cs[j].nz_idx[t] as usize;
                        cp[idx] = if cs[j].nz_sgn[t] > 0 {
                            1
                        } else {
                            GOLDILOCKS_P - 1
                        };
                    }
                    ntt.forward_p1(&mut cp);
                    cp
                })
                .collect();
            let half_gl = GOLDILOCKS_P >> 1;
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                let mut accs = vec![[0u64; R128_D]; b_len];
                let mut x = [0u64; R128_D];
                let mut ov = false;
                for j in 0..m_i {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        let mut or_mag = 0u64;
                        for &v in src {
                            or_mag |= v.unsigned_abs();
                        }
                        if or_mag == 0 {
                            continue;
                        }
                        if or_mag >= (1u64 << 44) {
                            ov = true;
                            break;
                        }
                        for k in 0..R128_D {
                            x[k] = gl_from_i64(src[k]);
                        }
                        ntt.forward_p1(&mut x);
                        for k in 0..R128_D {
                            accs[lr][k] = gl_add_nc(accs[lr][k], gl_mul_nc(ch[k], x[k]));
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if ov {
                    return fold_band_scalar(rho_start, b_len);
                }
                let mut out = vec![[0i64; R128_D]; b_len];
                for lr in 0..b_len {
                    ntt.inverse_p1(&mut accs[lr]);
                    for k in 0..R128_D {
                        let v = gl_canon(accs[lr][k]);
                        out[lr][k] = if v <= half_gl {
                            v as i64
                        } else {
                            (v as i128 - GOLDILOCKS_P as i128) as i64
                        };
                    }
                }
                out
            })
        } else {
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                fold_band_scalar(rho_start, b_len)
            })
        }
    };

    #[cfg(not(target_arch = "x86_64"))]
    let bands: Vec<Vec<[i64; R128_D]>> = {
        let use_gl = (8..=4096).contains(&m_i);
        if use_gl {
            let c_hat: Vec<[u64; R128_D]> = (0..m_i)
                .map(|j| {
                    let mut cp = [0u64; R128_D];
                    for t in 0..32 {
                        let idx = cs[j].nz_idx[t] as usize;
                        cp[idx] = if cs[j].nz_sgn[t] > 0 {
                            1
                        } else {
                            GOLDILOCKS_P - 1
                        };
                    }
                    ntt.forward_p1(&mut cp);
                    cp
                })
                .collect();
            let half_gl = GOLDILOCKS_P >> 1;
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                let mut accs = vec![[0u64; R128_D]; b_len];
                let mut x = [0u64; R128_D];
                let mut ov = false;
                for j in 0..m_i {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        let mut or_mag = 0u64;
                        for &v in src {
                            or_mag |= v.unsigned_abs();
                        }
                        if or_mag == 0 {
                            continue;
                        }
                        if or_mag >= (1u64 << 44) {
                            ov = true;
                            break;
                        }
                        for k in 0..R128_D {
                            x[k] = gl_from_i64(src[k]);
                        }
                        ntt.forward_p1(&mut x);
                        for k in 0..R128_D {
                            accs[lr][k] = gl_add_nc(accs[lr][k], gl_mul_nc(ch[k], x[k]));
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if ov {
                    return fold_band_scalar(rho_start, b_len);
                }
                let mut out = vec![[0i64; R128_D]; b_len];
                for lr in 0..b_len {
                    ntt.inverse_p1(&mut accs[lr]);
                    for k in 0..R128_D {
                        let v = gl_canon(accs[lr][k]);
                        out[lr][k] = if v <= half_gl {
                            v as i64
                        } else {
                            (v as i128 - GOLDILOCKS_P as i128) as i64
                        };
                    }
                }
                out
            })
        } else {
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                fold_band_scalar(rho_start, b_len)
            })
        }
    };

    // Layout: limb `l` at `[l * r_i .. (l + 1) * r_i)`!
    let mut w_hat = vec![0i64; ell_w_pad * r_i * R128_D];
    let mut digits = [0i64; 8];
    let mut rho = 0usize;
    for band in &bands {
        for row in band {
            for coeff in 0..R128_D {
                decompose_i64_b8(row[coeff], ell_w, &mut digits[..ell_w]);
                for l in 0..ell_w {
                    w_hat[(l * r_i + rho) * R128_D + coeff] = digits[l];
                }
            }
            rho += 1;
        }
    }
    w_hat
}

/// Decompose `Z_{i,j} in F_{q^2}[Y]/(Y^128 + 1)` into `m_i * 2 * 8` balanced base-$2^8$ digit polynomials.
pub(crate) fn decompose_zs(zs: &[[Q64Ext; R128_D]]) -> Vec<i64> {
    let m_i = zs.len();
    let mut z_hat = vec![0i64; m_i * 2 * KR_ELL_G * R128_D];
    for j in 0..m_i {
        let base_poly = j * 2 * KR_ELL_G;
        for coeff in 0..R128_D {
            let d0 = gadget_decompose_q64_b8(zs[j][coeff].c0);
            let d1 = gadget_decompose_q64_b8(zs[j][coeff].c1);
            for l in 0..KR_ELL_G {
                z_hat[(base_poly + l) * R128_D + coeff] = d0[l];
                z_hat[(base_poly + KR_ELL_G + l) * R128_D + coeff] = d1[l];
            }
        }
    }
    z_hat
}

/// Build the Stage `i` Bridge linear vector (Terms 0–5: `B`, `A`, `Z`, `claim`, `B_z` at `g4`,
/// and optional direct `Bin1_w * G_w(w_hat)` at `g5`, excluding `W_{i+1}` Term 6 at `g6`)
/// over `F_{q^2}^{out_polys * 128}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let lay = &st.layout;
    let total_scalars = lay.out_polys * R128_D;
    let mut l_vec = vec![Q64Ext::ZERO; total_scalars];

    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);
    let g5 = g4.mul(gamma);

    let log_r = lay.r_i.trailing_zeros() as usize;
    let r_coeff = &r_cur[..R128_LOG_D];
    let r_poly = &r_cur[R128_LOG_D..R128_LOG_D + log_r];
    let r_col = &r_cur[R128_LOG_D + log_r..];
    let eq_coeff = build_eq_table_q64_lsb(r_coeff);
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    let eq_col = build_eq_table_q64_lsb(r_col);

    // ---- 1. `w_block`: Term 1 (`g1 * A_i^T alpha_a`) + Term 2 (`g2 * eq(r_poly) (x) alpha_z`) + Term 5 (`g5 * Pi_w^T eta_w`) ----
    let a_t_alpha = st.a_tree.expand_transpose_q64(alpha_a);
    let r_scalars = lay.r_i * R128_D;
    let pi_w_t: Option<Vec<Q64Ext>> = bin1_w.map(|(bw, eta_w)| {
        let mut buf = vec![Q64Ext::ZERO; r_scalars];
        bw.add_scaled_transpose_into_q64(&mut buf, eta_w, g5);
        buf
    });
    let w_off = lay.w_block.offset * R128_D;
    for l in 0..lay.ell_w {
        let pow_l = B8_POWS_U64[l];
        let g1_pow = g1.scale_base(pow_l);
        let g2_pow = g2.scale_base(pow_l);
        let dst = &mut l_vec[w_off + l * r_scalars..w_off + (l + 1) * r_scalars];
        let pi_ref = pi_w_t.as_deref();
        par_for_chunks_mut(dst, R128_D, |rho, row| {
            let e_rho = eq_poly[rho].mul(g2_pow);
            let a_row = &a_t_alpha[rho * R128_D..(rho + 1) * R128_D];
            let pw_row = pi_ref.map(|v| &v[rho * R128_D..(rho + 1) * R128_D]);
            for coeff in 0..R128_D {
                let mut acc = row[coeff]
                    .add(a_row[coeff].mul(g1_pow))
                    .add(e_rho.mul(alpha_z[coeff]));
                if let Some(pr) = pw_row {
                    acc = acc.add(pr[coeff].scale_base(pow_l));
                }
                row[coeff] = acc;
            }
        });
    }

    // ---- 2a. `t_block` (`k = 0..kappa_a`): Term 0 (`B_a^T alpha_b`) + Term 1 (`-g1 * G * c_i^adj alpha_a`) ----
    let b_t_alpha = match alpha_b_right {
        Some(abr) => st.b_tree.expand_transpose_split_q64(alpha_b, abr),
        None => st.b_tree.expand_transpose_q64(alpha_b),
    };
    let t_off = lay.t_block.offset * R128_D;
    let t_scalars = lay.t_block.size * R128_D;
    l_vec[t_off..t_off + t_scalars].copy_from_slice(&b_t_alpha);

    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let neg_g1 = g1.neg();
    par_for_chunks_mut(&mut l_vec[t_off..t_off + t_scalars], col_ta_scalars, |j, col_dst| {
        let cj = &cs[j];
        for k in 0..lay.kappa_a {
            let adj = cj.mul_adjoint_q64_ext(&alpha_a[k * R128_D..(k + 1) * R128_D]);
            for l in 0..KR_ELL_G {
                let sc = neg_g1.scale_base(B8_POWS_U64[l]);
                let p_off = (k * KR_ELL_G + l) * R128_D;
                for coeff in 0..R128_D {
                    col_dst[p_off + coeff] = col_dst[p_off + coeff].add(adj[coeff].mul(sc));
                }
            }
        }
    });

    // ---- 2b. Optional `tb_block` (`k = kappa_a..kappa`) ----
    if let (Some(tb), Some(bb)) = (lay.tb_block, &st.b_tree_b) {
        let bb_t_alpha = match alpha_b_right {
            Some(abr) => bb.expand_transpose_split_q64(alpha_b, abr),
            None => bb.expand_transpose_q64(alpha_b),
        };
        let tb_off = tb.offset * R128_D;
        let tb_scalars = tb.size * R128_D;
        l_vec[tb_off..tb_off + tb_scalars].copy_from_slice(&bb_t_alpha);

        let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
        par_for_chunks_mut(&mut l_vec[tb_off..tb_off + tb_scalars], col_tb_scalars, |j, col_dst| {
            let cj = &cs[j];
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                let adj = cj.mul_adjoint_q64_ext(&alpha_a[k * R128_D..(k + 1) * R128_D]);
                for l in 0..KR_ELL_G {
                    let sc = neg_g1.scale_base(B8_POWS_U64[l]);
                    let p_off = (kb * KR_ELL_G + l) * R128_D;
                    for coeff in 0..R128_D {
                        col_dst[p_off + coeff] = col_dst[p_off + coeff].add(adj[coeff].mul(sc));
                    }
                }
            }
        });
    }

    // ---- 3. `z_block`: Term 2 (`-g2 * c_i^adj alpha_z`) + Term 3 (`g3 * eq(r_col) (x) eq(r_coeff)`) + Term 4 (`g4 * B_z^T alpha_bz`) ----
    let bz_t_alpha = st.b_z_tree.expand_transpose_q64(alpha_bz);
    let z_off = lay.z_block.offset * R128_D;
    let z_scalars = lay.z_block.size * R128_D;
    for i in 0..z_scalars {
        l_vec[z_off + i] = l_vec[z_off + i].add(g4.mul(bz_t_alpha[i]));
    }
    let col_z_scalars = 2 * KR_ELL_G * R128_D;
    let neg_g2 = g2.neg();
    let u_ext = Q64Ext { c0: 0, c1: 1 };
    par_for_chunks_mut(&mut l_vec[z_off..z_off + z_scalars], col_z_scalars, |j, col_dst| {
        let adj_z = cs[j].mul_adjoint_q64_ext(alpha_z);
        let e_col = eq_col[j].mul(g3);
        for s in 0..2 {
            let basis = if s == 0 { Q64Ext::ONE } else { u_ext };
            for l in 0..KR_ELL_G {
                let w_s_l = basis.scale_base(B8_POWS_U64[l]);
                let sc3 = neg_g2.mul(w_s_l);
                let sc4 = e_col.mul(w_s_l);
                let p_off = (s * KR_ELL_G + l) * R128_D;
                for coeff in 0..R128_D {
                    col_dst[p_off + coeff] = col_dst[p_off + coeff]
                        .add(adj_z[coeff].mul(sc3))
                        .add(eq_coeff[coeff].mul(sc4));
                }
            }
        }
    });

    l_vec
}

/// Build the full Bridge `i` linear vector `L_i in F_{q^2}^{out_polys * 128}` on the prover side!
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    kn: &KnProjection,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let mut l_vec = build_bridge_linear_vec_core(
        st,
        cs,
        r_cur,
        alpha_b,
        alpha_b_right,
        alpha_bz,
        alpha_a,
        alpha_z,
        bin1_w,
        gamma,
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    // ---- 4. Term 6: `g6 * Pi_{i+1}^T eta_{i+1}` across active prefix ----
    kn.add_scaled_transpose_into(&mut l_vec, eta_next, g6);
    l_vec
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    bin1: &Bin1Proj2Level,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let mut l_vec = build_bridge_linear_vec_core(
        st,
        cs,
        r_cur,
        alpha_b,
        alpha_b_right,
        alpha_bz,
        alpha_a,
        alpha_z,
        bin1_w,
        gamma,
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    bin1.add_scaled_transpose_into_q64(&mut l_vec, eta_next, g6);
    l_vec
}

/// Verifier-side evaluation of Bridge `i` Terms 0–5 (excluding `W_{i+1}` projection Term 6 at `g6`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bridge_linear_at_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    gamma: Q64Ext,
) -> Q64Ext {
    let lay = &st.layout;
    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);
    let g5 = g4.mul(gamma);

    let r_next_coeff = &r_next[..R128_LOG_D];
    let r_next_poly = &r_next[R128_LOG_D..];
    let eq_next_coeff = build_eq_table_q64_lsb(r_next_coeff);
    let (eq_nc_c0, eq_nc_c1) = build_doubled_q64ext(&eq_next_coeff);

    let log_r = lay.r_i.trailing_zeros() as usize;
    let log_m = lay.m_i.trailing_zeros() as usize;
    let r_cur_coeff = &r_cur[..R128_LOG_D];
    let r_cur_poly = &r_cur[R128_LOG_D..R128_LOG_D + log_r];
    let r_cur_col = &r_cur[R128_LOG_D + log_r..];

    let eval_combined_c_adj = |r_j: &[Q64Ext], target: &[Q64Ext]| -> Q64Ext {
        let eq_j = build_eq_table_q64_lsb(r_j);
        let mut c_comb = [Q64Ext::ZERO; R128_D];
        for j in 0..lay.m_i {
            let ej = eq_j[j];
            let cj = &cs[j];
            for t in 0..32 {
                let idx = cj.nz_idx[t] as usize;
                if cj.nz_sgn[t] > 0 {
                    c_comb[idx] = c_comb[idx].add(ej);
                } else {
                    c_comb[idx] = c_comb[idx].sub(ej);
                }
            }
        }
        let target_arr: &[Q64Ext; R128_D] = target.try_into().unwrap();
        negacyclic_conv_dot_q64ext(&c_comb, &eq_next_coeff, &eq_nc_c0, &eq_nc_c1, target_arr)
    };

    let eval_w_block = || -> Q64Ext {
        let b = lay.w_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.w_block.offset >> b);
        let r_rho = &r_next_poly[..log_r];
        let r_limb = &r_next_poly[log_r..b];
        let limb_w = eval_gadget_weight_q64(r_limb, lay.ell_w);

        let mut r_a = Vec::with_capacity(R128_LOG_D + log_r);
        r_a.extend_from_slice(r_next_coeff);
        r_a.extend_from_slice(r_rho);
        let a_eval = st.a_tree.eval_transpose_at_q64(alpha_a, &r_a);

        let eq_rho = eval_eq_q64_lsb(r_cur_poly, r_rho);
        let mut az_dot = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            az_dot.add_mul(eq_next_coeff[i], alpha_z[i]);
        }
        let z_eval = eq_rho.mul(az_dot.finalize());

        let mut inner = g1.mul(a_eval).add(g2.mul(z_eval));
        if let Some((bw, eta_w)) = bin1_w {
            let pw_eval = bw.eval_transpose_at_q64(eta_w, &r_a);
            inner = inner.add(g5.mul(pw_eval));
        }
        blk_eq.mul(limb_w).mul(inner)
    };

    let eval_t_block = || -> Q64Ext {
        let b = lay.t_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.t_block.offset >> b);
        let r_l = &r_next_poly[..KR_LOG_ELL_G];
        let log_ka = lay.kappa_a.trailing_zeros() as usize;
        let r_k = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_ka];
        let r_j = &r_next_poly[KR_LOG_ELL_G + log_ka..b];
        debug_assert_eq!(r_j.len(), log_m);

        let mut r_b = Vec::with_capacity(R128_LOG_D + b);
        r_b.extend_from_slice(r_next_coeff);
        r_b.extend_from_slice(&r_next_poly[..b]);
        let b_eval = match alpha_b_right {
            Some(abr) => st.b_tree.eval_transpose_split_at_q64(alpha_b, abr, &r_b),
            None => st.b_tree.eval_transpose_at_q64(alpha_b, &r_b),
        };

        let eq_k = build_eq_table_q64_lsb(r_k);
        let mut alpha_a_comb = [Q64Ext::ZERO; R128_D];
        for k in 0..lay.kappa_a {
            let ek = eq_k[k];
            for i in 0..R128_D {
                alpha_a_comb[i] = alpha_a_comb[i].add(alpha_a[k * R128_D + i].mul(ek));
            }
        }
        let c_a_eval = eval_combined_c_adj(r_j, &alpha_a_comb);
        let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);

        blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval)))
    };

    let eval_tb_and_z = || -> Q64Ext {
        let mut sub_tot = Q64Ext::ZERO;
        if let (Some(tb), Some(bb)) = (lay.tb_block, &st.b_tree_b) {
            let b = tb.log_size;
            let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], tb.offset >> b);
            let r_l = &r_next_poly[..KR_LOG_ELL_G];
            let log_kb = lay.kappa_b_pad.trailing_zeros() as usize;
            let r_k = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_kb];
            let r_j = &r_next_poly[KR_LOG_ELL_G + log_kb..b];
            debug_assert_eq!(r_j.len(), log_m);

            let mut r_b = Vec::with_capacity(R128_LOG_D + b);
            r_b.extend_from_slice(r_next_coeff);
            r_b.extend_from_slice(&r_next_poly[..b]);
            let b_eval = match alpha_b_right {
                Some(abr) => bb.eval_transpose_split_at_q64(alpha_b, abr, &r_b),
                None => bb.eval_transpose_at_q64(alpha_b, &r_b),
            };

            let eq_k = build_eq_table_q64_lsb(r_k);
            let mut alpha_a_comb = [Q64Ext::ZERO; R128_D];
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                let ek = eq_k[kb];
                for i in 0..R128_D {
                    alpha_a_comb[i] = alpha_a_comb[i].add(alpha_a[k * R128_D + i].mul(ek));
                }
            }
            let c_a_eval = eval_combined_c_adj(r_j, &alpha_a_comb);
            let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);

            sub_tot = sub_tot.add(blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval))));
        }

        {
            let b = lay.z_block.log_size;
            let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.z_block.offset >> b);
            let r_l = &r_next_poly[..KR_LOG_ELL_G];
            let r_s = r_next_poly[KR_LOG_ELL_G];
            let r_j = &r_next_poly[KR_LOG_ELL_G + 1..b];
            debug_assert_eq!(r_j.len(), log_m);

            let mut r_bz = Vec::with_capacity(R128_LOG_D + b);
            r_bz.extend_from_slice(r_next_coeff);
            r_bz.extend_from_slice(&r_next_poly[..b]);
            let bz_eval = st.b_z_tree.eval_transpose_at_q64(alpha_bz, &r_bz);

            let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);
            let u_ext = Q64Ext { c0: 0, c1: 1 };
            let s_weight = Q64Ext::ONE.sub(r_s).add(r_s.mul(u_ext));

            let c_z_eval = eval_combined_c_adj(r_j, alpha_z);
            let t4_eval =
                eval_eq_q64_lsb(r_cur_col, r_j).mul(eval_eq_q64_lsb(r_cur_coeff, r_next_coeff));

            let z_contrib = blk_eq.mul(
                g4.mul(bz_eval)
                    .add(gad_l.mul(s_weight).mul(g3.mul(t4_eval).sub(g2.mul(c_z_eval)))),
            );
            sub_tot = sub_tot.add(z_contrib);
        }
        sub_tot
    };

    let (w_c, (t_c, tbz_c)) = par_join(eval_w_block, || par_join(eval_t_block, eval_tb_and_z));
    w_c.add(t_c).add(tbz_c)
}

/// Verifier-side evaluation of `L_i~(r_next)` for Bridge `i` sumcheck (KN)!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bridge_linear_at(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    kn: &KnProjection,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Q64Ext {
    let (core, kn_eval) = par_join(
        || {
            eval_bridge_linear_at_core(
                st,
                cs,
                r_cur,
                r_next,
                alpha_b,
                alpha_b_right,
                alpha_bz,
                alpha_a,
                alpha_z,
                bin1_w,
                gamma,
            )
        },
        || kn.eval_transpose_at_q64(eta_next, r_next),
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    core.add(g6.mul(kn_eval))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bridge_linear_at_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<(&Bin1Proj256, &[Q64Ext])>,
    bin1: &Bin1Proj2Level,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Q64Ext {
    let (core, b_eval) = par_join(
        || {
            eval_bridge_linear_at_core(
                st,
                cs,
                r_cur,
                r_next,
                alpha_b,
                alpha_b_right,
                alpha_bz,
                alpha_a,
                alpha_z,
                bin1_w,
                gamma,
            )
        },
        || bin1.eval_transpose_at_q64(eta_next, r_next),
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    core.add(g6.mul(b_eval))
}

/// Fold `k` nodes `u_0 + sum_{j=1}^{k-1} c_j * u_j (mod q)`.
pub(crate) fn fold_tail_nodes(nodes: &[Q64SisNode], cs: &[Challenge128]) -> Q64SisNode {
    let kappa = nodes[0].kappa();
    let mut out = nodes[0].clone();
    for j in 1..nodes.len() {
        for r in 0..kappa {
            cs[j - 1].mac_q64(&mut out.polys[r], &nodes[j].polys[r]);
        }
    }
    out
}

/// Fold `k` evaluation polynomials `Z_0 + sum_{j=1}^{k-1} c_j * Z_j mod (Y^128 + 1)` over `F_{q^2}`.
pub(crate) fn fold_tail_zs(zs: &[[Q64Ext; R128_D]], cs: &[Challenge128]) -> [Q64Ext; R128_D] {
    let mut out = zs[0];
    for j in 1..zs.len() {
        let prod = cs[j - 1].mul_q64_ext(&zs[j]);
        for i in 0..R128_D {
            out[i] = out[i].add(prod[i]);
        }
    }
    out
}

/// Domain-separated SHAKE256 digest binding a sequence of `Q64SisNode` chunk commitments (ROM).
pub(crate) fn hash_q64_nodes(label: &[u8], nodes: &[Q64SisNode]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q64_NODES_V1:");
    sh.absorb(&(label.len() as u64).to_le_bytes());
    sh.absorb(label);
    sh.absorb(&(nodes.len() as u64).to_le_bytes());
    for node in nodes {
        sh.absorb(&(node.kappa() as u64).to_le_bytes());
        for poly in &node.polys {
            for &c in poly {
                sh.absorb(&c.to_le_bytes());
            }
        }
    }
    let mut out = [0u8; 32];
    sh.squeeze(&mut out);
    out
}

/// Domain-separated SHAKE256 digest binding a sequence of `[Q64Ext; 128]` evaluation polynomials (ROM).
pub(crate) fn hash_z_polys_q64(label: &[u8], zs: &[[Q64Ext; R128_D]]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q64_Z_POLYS_V1:");
    sh.absorb(&(label.len() as u64).to_le_bytes());
    sh.absorb(label);
    sh.absorb(&(zs.len() as u64).to_le_bytes());
    for z in zs {
        for &e in z {
            sh.absorb(&e.to_bytes());
        }
    }
    let mut out = [0u8; 32];
    sh.squeeze(&mut out);
    out
}

/// Absorb a slice of `[Q64Ext; 128]` evaluation polynomials into the transcript.
pub(crate) fn absorb_z_polys(label: &[u8], zs: &[[Q64Ext; R128_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(zs.len() * R128_D * 16);
    for z in zs {
        for &e in z {
            buf.extend_from_slice(&e.to_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}
