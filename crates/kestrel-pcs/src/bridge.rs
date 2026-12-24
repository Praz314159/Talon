//! Core helpers for 2-tier Kestrel stage commits, folding, bridge sumchecks, and sparse one-hot witnesses.

use talon_math::arch::avx512::{Avx512IfmaToken, Avx512Q64Token};
use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_map_range, par_scope};
use talon_math::field::goldilocks::{GOLDILOCKS_P, gl_add_nc, gl_canon, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{
    Challenge128, DualNegacyclicNtt128, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D,
    build_eq_table_q64_lsb, challenge_q64_ext_vec, eval_eq_q64_lsb, q_add, q_reduce128,
};
use talon_math::projections::bin1::{
    BIN1_2L_NORM_SQ_NUM, BIN1_NORM_SQ_NUM, BIN1_OUT, Bin1Proj2Level, Bin1Proj256,
};
use talon_math::projections::kane_nelson::{KnProjection, absorb_kn_y};
use talon_math::transcript::{Shake256, Transcript};

use crate::error::VerifyError;
#[cfg(target_arch = "x86_64")]
use crate::flat_ajtai::flat_commit_one_hot_ifma;
use crate::flat_ajtai::{
    FlatContractJob, FlatWitness, flat_contract_batch_q64, unpack_q64_b8_8limbs_128,
};
use crate::gadget::{
    B8_POWS_U64, KR_ELL_G, KR_LOG_ELL_G, build_doubled_q64ext, check_bin1_norm, decompose_i64_b8,
    eval_eq_bits_q64, eval_gadget_weight_q64, gadget_decompose_q64_b8, negacyclic_conv_dot_q64ext,
};
use crate::params::{KestrelStageLayout, KestrelStageParams};
use crate::tree_ajtai::Q64SisNode;
#[cfg(target_arch = "x86_64")]
use crate::tree_ajtai::shared_ifma_ntt;
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::ifma_p_to_centered_i64;

/// Sentinel value in [`OneHotIndices::U16`] denoting an all-zero `(c, t)` row.
pub const ONE_HOT_ABSENT: u16 = u16::MAX;

/// Sentinel value in [`OneHotIndices::U8`] denoting an all-zero `(c, t)` row (for `k_len <= 255`).
pub const ONE_HOT_ABSENT_U8: u8 = u8::MAX;

/// Compact storage for per-column one-hot indices (`U8` for `k_len <= 255`, `U16` for `k_len = 256..=65535`).
#[derive(Clone, Debug)]
pub enum OneHotIndices {
    U8(Vec<Vec<u8>>),
    U16(Vec<Vec<u16>>),
}

/// Compact streaming representation of `num_cols` one-hot binary polynomials of arity
/// `log2(t_len) + log2(k_len)` (flat index `(c << (log_t + log_k)) | (t << log_k) | k`),
/// implicitly zero-padded to `m_len >= num_cols * t_len * k_len`.
///
/// For each column `c in 0..num_cols` and cycle `t in 0..nz_rows`, [`Self::get_hot`] returns
/// `Some(k)` (`k < k_len`) or `None` if absent; all trailing cycles `t in nz_rows..t_len` are
/// implicitly absent (`0`) without occupying DRAM!
#[derive(Clone, Debug)]
pub struct SparseOneHotWitness {
    pub num_cols: usize,
    pub t_len: usize,
    pub k_len: usize,
    /// Active prefix cycle count (`<= t_len`); all cycles `t >= nz_rows` are implicitly absent.
    pub nz_rows: usize,
    pub indices: OneHotIndices,
}

impl SparseOneHotWitness {
    /// Construct a compact 1-byte-per-cycle witness for `k_len <= 255` with active prefix `nz_rows <= t_len`.
    pub fn from_u8(
        num_cols: usize,
        t_len: usize,
        k_len: usize,
        nz_rows: usize,
        cols: Vec<Vec<u8>>,
    ) -> Self {
        assert!(
            k_len <= (ONE_HOT_ABSENT_U8 as usize),
            "SparseOneHotWitness::from_u8: k_len ({k_len}) exceeds u8::MAX sentinel capacity"
        );
        assert!(
            nz_rows <= t_len,
            "SparseOneHotWitness::from_u8: nz_rows ({nz_rows}) > t_len ({t_len})"
        );
        Self {
            num_cols,
            t_len,
            k_len,
            nz_rows,
            indices: OneHotIndices::U8(cols),
        }
    }

    /// Construct a 2-byte-per-cycle witness (supporting `k_len <= 65535`, including `K = 256`).
    pub fn from_u16(num_cols: usize, t_len: usize, k_len: usize, cols: Vec<Vec<u16>>) -> Self {
        let nz_rows = cols.first().map_or(0, Vec::len).min(t_len);
        Self::from_u16_prefix(num_cols, t_len, k_len, nz_rows, cols)
    }

    /// Construct a 2-byte-per-cycle witness with explicit active prefix `nz_rows <= t_len`.
    pub fn from_u16_prefix(
        num_cols: usize,
        t_len: usize,
        k_len: usize,
        nz_rows: usize,
        cols: Vec<Vec<u16>>,
    ) -> Self {
        assert!(
            nz_rows <= t_len,
            "SparseOneHotWitness::from_u16_prefix: nz_rows ({nz_rows}) > t_len ({t_len})"
        );
        Self {
            num_cols,
            t_len,
            k_len,
            nz_rows,
            indices: OneHotIndices::U16(cols),
        }
    }

    /// Lookup the hot index `k < k_len` for `(c, t)`, or `None` if absent (or `t >= nz_rows`).
    #[inline(always)]
    pub fn get_hot(&self, c: usize, t: usize) -> Option<usize> {
        if t >= self.nz_rows {
            return None;
        }
        match &self.indices {
            OneHotIndices::U8(cols) => {
                let hk = cols[c][t];
                if hk == ONE_HOT_ABSENT_U8 {
                    None
                } else {
                    Some(hk as usize)
                }
            }
            OneHotIndices::U16(cols) => {
                let hk = cols[c][t];
                if hk == ONE_HOT_ABSENT {
                    None
                } else {
                    Some(hk as usize)
                }
            }
        }
    }

    /// Validate O(1) structural shape invariants without scanning every hot index.
    pub(crate) fn validate_shape(&self, m_len: usize) {
        assert!(
            self.t_len.is_power_of_two() && self.k_len.is_power_of_two(),
            "SparseOneHotWitness: t_len and k_len must be powers of two"
        );
        assert!(
            self.nz_rows <= self.t_len,
            "SparseOneHotWitness: nz_rows ({}) > t_len ({})",
            self.nz_rows,
            self.t_len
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
        match &self.indices {
            OneHotIndices::U8(cols) => {
                assert!(
                    self.k_len <= (ONE_HOT_ABSENT_U8 as usize),
                    "SparseOneHotWitness: U8 k_len ({}) exceeds u8::MAX sentinel capacity",
                    self.k_len
                );
                assert_eq!(
                    cols.len(),
                    self.num_cols,
                    "SparseOneHotWitness: indices.len() != num_cols"
                );
                for (c, row) in cols.iter().enumerate() {
                    assert!(
                        row.len() >= self.nz_rows && row.len() <= self.t_len,
                        "SparseOneHotWitness: U8 col {c} len ({}) out of nz_rows..=t_len ({}..={})",
                        row.len(),
                        self.nz_rows,
                        self.t_len
                    );
                }
            }
            OneHotIndices::U16(cols) => {
                assert!(
                    self.k_len <= (ONE_HOT_ABSENT as usize),
                    "SparseOneHotWitness: U16 k_len ({}) exceeds u16::MAX sentinel capacity",
                    self.k_len
                );
                assert_eq!(
                    cols.len(),
                    self.num_cols,
                    "SparseOneHotWitness: indices.len() != num_cols"
                );
                for (c, row) in cols.iter().enumerate() {
                    assert!(
                        row.len() >= self.nz_rows && row.len() <= self.t_len,
                        "SparseOneHotWitness: U16 col {c} len ({}) out of nz_rows..=t_len ({}..={})",
                        row.len(),
                        self.nz_rows,
                        self.t_len
                    );
                }
            }
        }
    }

    /// Validate shape invariants and bounds on every active hot index (`hk < k_len`) in parallel.
    pub fn validate(&self, m_len: usize) {
        self.validate_shape(m_len);
        let k_len = self.k_len;
        let nz_rows = self.nz_rows;
        let bad: Vec<Option<(usize, usize, usize)>> = par_map_range(self.num_cols, |c| {
            for t in 0..nz_rows {
                if let Some(hk) = self.get_hot(c, t)
                    && hk >= k_len
                {
                    return Some((c, t, hk));
                }
            }
            None
        });
        if let Some((c, t, hk)) = bad.into_iter().flatten().next() {
            panic!("SparseOneHotWitness: hot_indices[{c}][{t}] = {hk} >= k_len ({k_len})");
        }
    }

    /// Materialize the dense `i64` witness of length `m_len` (used only for small `m_len` or tests).
    pub fn to_dense_i64(&self, m_len: usize) -> Vec<i64> {
        self.validate(m_len);
        let poly_len = self.t_len * self.k_len;
        let mut w = vec![0i64; m_len];
        for c in 0..self.num_cols {
            let base = c * poly_len;
            for t in 0..self.nz_rows {
                if let Some(hk) = self.get_hot(c, t) {
                    w[base + t * self.k_len + hk] = 1;
                }
            }
        }
        w
    }
}

/// Decompose stage column commitments `col_nodes` directly into balanced base-$2^8$ `i16`
/// slices `dst_a` (`t_block`) and optional `dst_b` (`tb_block`) in parallel.
pub(crate) fn write_col_nodes_t_hat_into_i16(
    lay: &KestrelStageLayout,
    col_nodes: &[Q64SisNode],
    dst_a: &mut [i16],
    dst_b: Option<&mut [i16]>,
) {
    let n_cols = col_nodes.len();
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(dst_a.len(), n_cols * col_ta_scalars);
    let fill_a = |j: usize, da: &mut [i16]| {
        let node = &col_nodes[j];
        if node.is_zero() {
            return;
        }
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l] as i16;
                }
            }
        }
    };
    if let Some(db_all) = dst_b
        && col_tb_scalars > 0
    {
        debug_assert_eq!(db_all.len(), n_cols * col_tb_scalars);
        let fill_b = |j: usize, db: &mut [i16]| {
            let node = &col_nodes[j];
            if node.is_zero() {
                return;
            }
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                for coeff in 0..R128_D {
                    let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                    for l in 0..KR_ELL_G {
                        db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l] as i16;
                    }
                }
            }
        };
        par_join(
            || par_for_chunks_mut(dst_a, col_ta_scalars, fill_a),
            || par_for_chunks_mut(db_all, col_tb_scalars, fill_b),
        );
    } else {
        par_for_chunks_mut(dst_a, col_ta_scalars, fill_a);
    }
}

/// Decompose stage column commitments `col_nodes` directly into balanced base-$2^8$ `i64`
/// slices `dst_a` (`t_block`) and optional `dst_b` (`tb_block`) in parallel.
pub(crate) fn write_col_nodes_t_hat_into_i64(
    lay: &KestrelStageLayout,
    col_nodes: &[Q64SisNode],
    dst_a: &mut [i64],
    dst_b: Option<&mut [i64]>,
) {
    let n_cols = col_nodes.len();
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(dst_a.len(), n_cols * col_ta_scalars);
    let fill_a = |j: usize, da: &mut [i64]| {
        let node = &col_nodes[j];
        if node.is_zero() {
            return;
        }
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
    };
    if let Some(db_all) = dst_b
        && col_tb_scalars > 0
    {
        debug_assert_eq!(db_all.len(), n_cols * col_tb_scalars);
        let fill_b = |j: usize, db: &mut [i64]| {
            let node = &col_nodes[j];
            if node.is_zero() {
                return;
            }
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                for coeff in 0..R128_D {
                    let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                    for l in 0..KR_ELL_G {
                        db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                    }
                }
            }
        };
        par_join(
            || par_for_chunks_mut(dst_a, col_ta_scalars, fill_a),
            || par_for_chunks_mut(db_all, col_tb_scalars, fill_b),
        );
    } else {
        par_for_chunks_mut(dst_a, col_ta_scalars, fill_a);
    }
}

/// Commit a prefix of `col_nodes` (`n_cols <= lay.active_m`) through `B_a` and optional `B_b`
/// in parallel using compact `i16` digit scratch (`4x` smaller heap than `i64`!).
pub(crate) fn commit_t_hat_prefix_from_col_nodes(
    st: &KestrelStageParams,
    col_nodes: &[Q64SisNode],
) -> Q64SisNode {
    let lay = &st.layout;
    let n_cols = col_nodes.len();
    let ta_polys = n_cols * lay.kappa_a * KR_ELL_G;
    let tb_polys = n_cols * lay.kappa_b_pad * KR_ELL_G;
    let mut t_hat_a = vec![0i16; ta_polys * R128_D];
    let mut t_hat_b = vec![0i16; tb_polys * R128_D];
    write_col_nodes_t_hat_into_i16(
        lay,
        col_nodes,
        &mut t_hat_a,
        if tb_polys > 0 {
            Some(&mut t_hat_b)
        } else {
            None
        },
    );
    if let Some(bb) = &st.b_tree_b {
        let (ua, ub) = par_join(
            || st.b_tree.commit_prefix_i16(&t_hat_a, ta_polys),
            || bb.commit_prefix_i16(&t_hat_b, tb_polys),
        );
        ua.add(&ub)
    } else {
        st.b_tree.commit_prefix_i16(&t_hat_a, ta_polys)
    }
}

/// Commit all `lay.active_m` stage column commitments through `B_a` and optional `B_b`.
pub(crate) fn commit_t_hat_from_col_nodes(
    st: &KestrelStageParams,
    col_nodes: &[Q64SisNode],
) -> Q64SisNode {
    debug_assert_eq!(col_nodes.len(), st.layout.active_m);
    commit_t_hat_prefix_from_col_nodes(st, col_nodes)
}

/// Commit a 2-tier Stage-0 `SparseOneHotWitness` using hybrid 2-prime AVX-512IFMA NTT
/// (for dense `k_len <= 32`, e.g., Jolt `K = 16`) or zero-NTT coefficient domain (`k_len >= 64`
/// / portable), returning `(u_0, col_nodes)` bit-exact with `commit_2tier_stage`.
pub(crate) fn commit_2tier_stage_one_hot(
    st: &KestrelStageParams,
    witness: &SparseOneHotWitness,
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    witness.validate_shape(lay.in_polys * R128_D);
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let log_poly = poly_scalars.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;

    let kappa = st.a_tree.kappa;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(lay.m_i);
    assert!(
        active_m <= lay.active_m,
        "commit_2tier_stage_one_hot: witness active_m ({active_m}) exceeds layout.active_m ({})",
        lay.active_m
    );

    let key = st.a_tree.flat_stream_key();

    // Hybrid AVX-512IFMA 2-prime NTT path for dense one-hot witnesses (`k_len <= 32`):
    // `3.5x` fewer SIMD ops than coeff-domain accumulation at Jolt `K = 16` + zero NTT on all-`k=0` polys!
    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) = Avx512IfmaToken::try_new()
        .filter(|_| witness.k_len <= 32 && active_m >= 4 && lay.r_i <= (1 << 24) && kappa <= 12)
    {
        let mut col_nodes = flat_commit_one_hot_ifma(
            key,
            &st.a_tree.ifma_ntt,
            kappa,
            lay.r_i,
            active_m,
            witness,
            ifma,
        );
        col_nodes.resize_with(lay.active_m, || Q64SisNode::zero(kappa));
        let u = commit_t_hat_from_col_nodes(st, &col_nodes);
        return (u, col_nodes);
    }

    // Zero-NTT coefficient-domain path (`k_len >= 64` or portable):
    // `32`-poly tiles keep `a_row_ext` at `32 * 256 * 8 B = 64 KiB` (private L2/L1-resident!).
    const ONE_HOT_TILE: usize = 32;
    let nt = num_threads().max(1);
    let n_chunks = nt.min(lay.r_i / ONE_HOT_TILE).max(1);
    let chunk_polys = lay.r_i.div_ceil(n_chunks);

    let run_chunk = |ci: usize| -> Vec<Q64SisNode> {
        let r_lo = ci * chunk_polys;
        if r_lo >= lay.r_i {
            return vec![Q64SisNode::zero(kappa); active_m];
        }
        let r_hi = (r_lo + chunk_polys).min(lay.r_i);
        let max_tile = ONE_HOT_TILE.min(r_hi - r_lo);
        let mut local_nodes = vec![Q64SisNode::zero(kappa); active_m];
        let mut a_row_ext = vec![[0u64; 2 * R128_D]; max_tile];
        let mut ops_per_col: Vec<Vec<(u16, u8)>> = (0..active_m)
            .map(|_| Vec::with_capacity(((max_tile * R128_D) >> log_k).max(1)))
            .collect();
        let avx = Avx512Q64Token::try_new();
        let mut tmp = [0u64; R128_D];

        let mut rho_base = r_lo;
        while rho_base < r_hi {
            let cur_tile = max_tile.min(r_hi - rho_base);
            let tile_len = cur_tile * R128_D;

            // Scan active hot indices ONCE per tile across all `k in 0..kappa`, skipping `t >= nz_rows` in O(1).
            let mut any_ops = false;
            for (j, ops) in ops_per_col.iter_mut().enumerate() {
                ops.clear();
                let leaf_start = j * col_scalars + rho_base * R128_D;
                let leaf_end = leaf_start + tile_len;
                if (leaf_start >> log_poly) >= witness.num_cols {
                    continue;
                }
                let cyc_start = leaf_start >> log_k;
                let cyc_end = (leaf_end - 1) >> log_k;
                let mut cyc_abs = cyc_start;
                while cyc_abs <= cyc_end {
                    let c = cyc_abs >> log_t;
                    if c >= witness.num_cols {
                        break;
                    }
                    let t = cyc_abs & t_mask;
                    if t >= witness.nz_rows {
                        cyc_abs = (c + 1) << log_t;
                        continue;
                    }
                    if let Some(hk) = witness.get_hot(c, t) {
                        debug_assert!(hk < witness.k_len);
                        let pos_abs = (cyc_abs << log_k) | hk;
                        if pos_abs >= leaf_start && pos_abs < leaf_end {
                            let local = pos_abs - leaf_start;
                            let poly_idx = (local >> R128_LOG_D) as u16;
                            let pos = local & (R128_D - 1);
                            ops.push((poly_idx, (R128_D - pos) as u8));
                        }
                    }
                    cyc_abs += 1;
                }
                if !ops.is_empty() {
                    any_ops = true;
                }
            }

            if any_ops {
                let row_table = &mut a_row_ext[..cur_tile];
                for k in 0..kappa {
                    for (dj, slot) in row_table.iter_mut().enumerate() {
                        *slot = key.gen_poly_ext(k, rho_base + dj);
                    }
                    if let Some(avx_tok) = avx {
                        for (j, ops) in ops_per_col.iter().enumerate() {
                            if ops.is_empty() {
                                continue;
                            }
                            avx_tok.q64_sparse_leaf_acc(row_table, ops, &mut tmp);
                            let dst = &mut local_nodes[j].polys[k];
                            for i in 0..R128_D {
                                dst[i] = q_add(dst[i], tmp[i]);
                            }
                        }
                    } else {
                        for (j, ops) in ops_per_col.iter().enumerate() {
                            if ops.is_empty() {
                                continue;
                            }
                            let mut acc = [0u128; R128_D];
                            for &(poly_idx, off) in ops {
                                let src = &row_table[poly_idx as usize]
                                    [off as usize..off as usize + R128_D];
                                for i in 0..R128_D {
                                    acc[i] += src[i] as u128;
                                }
                            }
                            let dst = &mut local_nodes[j].polys[k];
                            for i in 0..R128_D {
                                dst[i] = q_add(dst[i], q_reduce128(acc[i]));
                            }
                        }
                    }
                }
            }
            rho_base += cur_tile;
        }
        local_nodes
    };

    let partials: Vec<Vec<Q64SisNode>> = if n_chunks > 1 {
        par_map_range(n_chunks, run_chunk)
    } else {
        vec![run_chunk(0)]
    };

    let partials_ref = &partials;
    let mut col_nodes: Vec<Q64SisNode> = par_map_range(active_m, |j| {
        let mut node = partials_ref[0][j].clone();
        for p in &partials_ref[1..] {
            for k in 0..kappa {
                for i in 0..R128_D {
                    node.polys[k][i] = q_add(node.polys[k][i], p[j].polys[k][i]);
                }
            }
        }
        node
    });
    col_nodes.resize_with(lay.active_m, || Q64SisNode::zero(kappa));
    let u = commit_t_hat_from_col_nodes(st, &col_nodes);
    (u, col_nodes)
}

/// Sparse one-hot Stage-0 evaluation `Z_{0,j}(Y)`, bit-exact with `compute_stage_zs`.
pub(crate) fn compute_stage_zs_one_hot(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    out_active_m: usize,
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
    assert!(
        active_m <= out_active_m && out_active_m <= m_i,
        "compute_stage_zs_one_hot: active_m ({active_m}) > out_active_m ({out_active_m})"
    );

    let fast_u8: Option<&[Vec<u8>]> = match &witness.indices {
        OneHotIndices::U8(cols) if witness.k_len <= R128_D => Some(cols.as_slice()),
        _ => None,
    };

    let mut out = par_map_range(active_m, |j| {
        let start_idx = j * col_scalars;
        let end_idx = start_idx + col_scalars;
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        let cyc_start = start_idx >> log_k;
        let cyc_end = (end_idx - 1) >> log_k;
        if let Some(u8_cols) = fast_u8
            && (cyc_start >> log_t) == (cyc_end >> log_t)
        {
            let c = cyc_start >> log_t;
            let t_start = cyc_start & t_mask;
            if c < witness.num_cols && t_start < witness.nz_rows {
                let t_end = ((cyc_end & t_mask) + 1).min(witness.nz_rows);
                for (dt, &hk_u8) in u8_cols[c][t_start..t_end].iter().enumerate() {
                    if hk_u8 != ONE_HOT_ABSENT_U8 {
                        let local = (dt << log_k) | (hk_u8 as usize);
                        let rho = local >> R128_LOG_D;
                        let coeff = local & (R128_D - 1);
                        acc[coeff].add_assign(eq_poly[rho]);
                    }
                }
            }
        } else {
            let mut cyc_abs = cyc_start;
            while cyc_abs <= cyc_end {
                let c = cyc_abs >> log_t;
                if c >= witness.num_cols {
                    break;
                }
                let t = cyc_abs & t_mask;
                if t >= witness.nz_rows {
                    cyc_abs = (c + 1) << log_t;
                    continue;
                }
                if let Some(hk) = witness.get_hot(c, t) {
                    let pos_abs = (cyc_abs << log_k) | hk;
                    if pos_abs >= start_idx && pos_abs < end_idx {
                        let local = pos_abs - start_idx;
                        let rho = local >> R128_LOG_D;
                        let coeff = local & (R128_D - 1);
                        acc[coeff].add_assign(eq_poly[rho]);
                    }
                }
                cyc_abs += 1;
            }
        }
        let mut res = [Q64Ext::ZERO; R128_D];
        for k in 0..R128_D {
            res[k] = acc[k].finalize();
        }
        res
    });
    out.resize(out_active_m, [Q64Ext::ZERO; R128_D]);
    out
}

/// Sparse one-hot Stage-0 folding `w_0 = sum_j c_j * W_{0,:,j}` returning flat `r_i * 128` rows.
pub(crate) fn fold_w_one_hot_to_rows(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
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
        active_m <= cs.len(),
        "fold_w_one_hot_to_rows: witness active_m ({active_m}) exceeds cs.len() ({})",
        cs.len()
    );
    assert!(
        active_m <= (u16::MAX as usize),
        "fold_w_one_hot_to_rows: active_m exceeds u16 column index capacity"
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
    let n_tiles = r_i.div_ceil(tile_rows);
    let nt = num_threads().max(1);
    let n_workers = (nt * 2).min(n_tiles).max(1);
    let tiles_per_worker = n_tiles.div_ceil(n_workers);
    let worker_rows = tiles_per_worker * tile_rows;
    let fast_u8: Option<&[Vec<u8>]> = match &witness.indices {
        OneHotIndices::U8(cols) if witness.k_len <= R128_D => Some(cols.as_slice()),
        _ => None,
    };
    let avx = Avx512Q64Token::try_new();
    let mut w_folded = vec![0i64; r_i * R128_D];
    par_for_chunks_mut(&mut w_folded, worker_rows * R128_D, |wi, dst_worker| {
        // Allocate `ops_per_row` ONCE per coarse worker instead of once per 64-row tile!
        let mut ops_per_row: Vec<Vec<(u16, u8)>> = (0..tile_rows)
            .map(|_| Vec::with_capacity(active_m * (R128_D >> log_k).max(1) / 2))
            .collect();

        for (lti, dst_tile) in dst_worker.chunks_mut(tile_rows * R128_D).enumerate() {
            let cur_rows = dst_tile.len() / R128_D;
            let rho_base = wi * worker_rows + lti * tile_rows;
            let tile_off = rho_base * R128_D;
            let tile_scalars = cur_rows * R128_D;
            for ops in &mut ops_per_row[..cur_rows] {
                ops.clear();
            }

            for j in 0..active_m {
                let block_start = j * col_scalars + tile_off;
                let block_end = block_start + tile_scalars;
                let cyc_start = block_start >> log_k;
                let cyc_end = (block_end - 1) >> log_k;
                if let Some(u8_cols) = fast_u8
                    && (cyc_start >> log_t) == (cyc_end >> log_t)
                {
                    let c = cyc_start >> log_t;
                    let t_start = cyc_start & t_mask;
                    if c < witness.num_cols && t_start < witness.nz_rows {
                        let t_end = ((cyc_end & t_mask) + 1).min(witness.nz_rows);
                        for (dt, &hk_u8) in u8_cols[c][t_start..t_end].iter().enumerate() {
                            if hk_u8 != ONE_HOT_ABSENT_U8 {
                                let local = (dt << log_k) | (hk_u8 as usize);
                                let local_rho = local >> R128_LOG_D;
                                let pos = local & (R128_D - 1);
                                ops_per_row[local_rho].push((j as u16, (R128_D - pos) as u8));
                            }
                        }
                    }
                } else {
                    let mut cyc_abs = cyc_start;
                    while cyc_abs <= cyc_end {
                        let c = cyc_abs >> log_t;
                        if c >= witness.num_cols {
                            break;
                        }
                        let t = cyc_abs & t_mask;
                        if t >= witness.nz_rows {
                            cyc_abs = (c + 1) << log_t;
                            continue;
                        }
                        if let Some(hk) = witness.get_hot(c, t) {
                            let pos_abs = (cyc_abs << log_k) | hk;
                            if pos_abs >= block_start && pos_abs < block_end {
                                let local = pos_abs - block_start;
                                let local_rho = local >> R128_LOG_D;
                                let pos = local & (R128_D - 1);
                                ops_per_row[local_rho].push((j as u16, (R128_D - pos) as u8));
                            }
                        }
                        cyc_abs += 1;
                    }
                }
            }

            for r in 0..cur_rows {
                let ops = &ops_per_row[r];
                if ops.is_empty() {
                    continue;
                }
                let row: &mut [i64; R128_D] = (&mut dst_tile[r * R128_D..(r + 1) * R128_D])
                    .try_into()
                    .unwrap();
                if let Some(avx_tok) = avx {
                    avx_tok.fold_one_hot_i32(&cs_ext, ops, row);
                    continue;
                }
                for &(col_j, off) in ops {
                    let src = &cs_ext[col_j as usize][off as usize..off as usize + R128_D];
                    for i in 0..R128_D {
                        row[i] += src[i] as i64;
                    }
                }
            }
        }
    });
    w_folded
}

/// Commit a 2-tier stage matrix `W_i` (`m_i` contiguous columns of `r_i * 128` scalars)
/// returning `(u_i, col_nodes)` where `u_i = B_a(T_hat_a) + B_b(T_hat_b) (mod q)`.
pub(crate) fn commit_2tier_stage(
    st: &KestrelStageParams,
    w: &[i64],
) -> (Q64SisNode, Vec<Q64SisNode>) {
    commit_2tier_stage_view(st, FlatWitness::I64(w))
}

/// Zero-copy 2-tier stage commit from a [`FlatWitness`] view (`I64`, `I16`, `I8`, or streaming `I32B16`).
pub(crate) fn commit_2tier_stage_view(
    st: &KestrelStageParams,
    w: FlatWitness<'_>,
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    debug_assert_eq!(w.logical_len(), lay.in_polys * R128_D);

    let active_w = if lay.active_m < lay.m_i {
        let act_sc = lay.active_m * col_scalars;
        match w {
            FlatWitness::I64(ws) => {
                assert!(
                    ws[act_sc..].iter().all(|&x| x == 0),
                    "commit_2tier_stage: non-zero entry beyond Stage-0 active_m ({})",
                    lay.active_m
                );
                FlatWitness::I64(&ws[..act_sc])
            }
            FlatWitness::I16(ws) => {
                assert!(
                    ws[act_sc..].iter().all(|&x| x == 0),
                    "commit_2tier_stage: non-zero i16 entry beyond Stage-0 active_m ({})",
                    lay.active_m
                );
                FlatWitness::I16(&ws[..act_sc])
            }
            FlatWitness::I8(ws) => {
                assert!(
                    ws[act_sc..].iter().all(|&x| x == 0),
                    "commit_2tier_stage: non-zero i8 entry beyond Stage-0 active_m ({})",
                    lay.active_m
                );
                FlatWitness::I8(&ws[..act_sc])
            }
            FlatWitness::I32B16(_) => {
                panic!("commit_2tier_stage: streaming I32B16 requires active_m == m_i");
            }
            FlatWitness::Q64B8 { .. } => {
                panic!("commit_2tier_stage: streaming Q64B8 requires active_m == m_i");
            }
        }
    } else {
        w
    };

    let col_nodes = st.a_tree.commit_many_cols_view(active_w, lay.active_m);
    let u = commit_t_hat_from_col_nodes(st, &col_nodes);
    (u, col_nodes)
}

/// Zero-copy 2-tier stage commit for an active-prefix compact `i16` witness `w_act`
/// (`w_act.len() <= lay.active_m * r_i * 128`, trailing columns implicitly zero).
pub(crate) fn commit_2tier_stage_active_i16(
    st: &KestrelStageParams,
    w_act: &[i16],
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    let max_sc = lay.active_m * col_scalars;
    assert!(
        w_act.len() <= max_sc || w_act[max_sc..].iter().all(|&x| x == 0),
        "commit_2tier_stage_active_i16: non-zero entry beyond active_m ({})",
        lay.active_m
    );
    let eff_len = w_act.len().min(max_sc);
    let n_full = eff_len / col_scalars;
    let rem = eff_len - n_full * col_scalars;
    let mut col_nodes = if n_full > 0 {
        st.a_tree
            .commit_many_cols_view(FlatWitness::I16(&w_act[..n_full * col_scalars]), n_full)
    } else {
        Vec::with_capacity(lay.active_m)
    };
    if rem > 0 {
        let mut partial_col = vec![0i16; col_scalars];
        partial_col[..rem].copy_from_slice(&w_act[n_full * col_scalars..eff_len]);
        col_nodes.push(st.a_tree.commit_i16(&partial_col));
    }
    col_nodes.resize_with(lay.active_m, || Q64SisNode::zero(st.a_tree.kappa));
    let u = commit_t_hat_from_col_nodes(st, &col_nodes);
    (u, col_nodes)
}

/// Zero-copy 2-tier stage commit for an active-prefix `i64` witness `w_act`
/// (`w_act.len() <= lay.active_m * r_i * 128`, trailing columns implicitly zero).
pub(crate) fn commit_2tier_stage_active_i64(
    st: &KestrelStageParams,
    w_act: &[i64],
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    let max_sc = lay.active_m * col_scalars;
    assert!(
        w_act.len() <= max_sc || w_act[max_sc..].iter().all(|&x| x == 0),
        "commit_2tier_stage_active_i64: non-zero entry beyond active_m ({})",
        lay.active_m
    );
    let eff_len = w_act.len().min(max_sc);
    let n_full = eff_len / col_scalars;
    let rem = eff_len - n_full * col_scalars;
    let mut col_nodes = if n_full > 0 {
        st.a_tree
            .commit_many_cols_view(FlatWitness::I64(&w_act[..n_full * col_scalars]), n_full)
    } else {
        Vec::with_capacity(lay.active_m)
    };
    if rem > 0 {
        let mut partial_col = vec![0i64; col_scalars];
        partial_col[..rem].copy_from_slice(&w_act[n_full * col_scalars..eff_len]);
        col_nodes.push(st.a_tree.commit_i64(&partial_col));
    }
    col_nodes.resize_with(lay.active_m, || Q64SisNode::zero(st.a_tree.kappa));
    let u = commit_t_hat_from_col_nodes(st, &col_nodes);
    (u, col_nodes)
}

/// Commit a prefix of `n_cols` columns (`n_cols <= lay.active_m`) of a 2-tier stage matrix `W_i`
/// directly from a [`FlatWitness`] view (`I8`/`I16`/`I64`, zero widening, trailing entries beyond
/// `w.logical_len()` implicitly zero), returning `(u_part, col_nodes_part)` for Split-Root binding!
pub(crate) fn commit_2tier_stage_prefix_view(
    st: &KestrelStageParams,
    w: FlatWitness<'_>,
    n_cols: usize,
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let lay = &st.layout;
    assert!(
        n_cols >= 1 && n_cols <= lay.active_m,
        "commit_2tier_stage_prefix_view: n_cols ({n_cols}) out of range 1..={}",
        lay.active_m
    );
    let col_scalars = lay.r_i * R128_D;
    let max_sc = n_cols * col_scalars;
    let eff_len = w.logical_len().min(max_sc);
    let n_full = eff_len / col_scalars;
    let rem = eff_len - n_full * col_scalars;

    let mut col_nodes = match w {
        FlatWitness::I8(ws) => {
            assert!(
                ws.len() <= max_sc || ws[max_sc..].iter().all(|&x| x == 0),
                "commit_2tier_stage_prefix_view: non-zero i8 entry beyond {n_cols} cols"
            );
            let mut nodes = if n_full > 0 {
                st.a_tree
                    .commit_many_cols_view(FlatWitness::I8(&ws[..n_full * col_scalars]), n_full)
            } else {
                Vec::with_capacity(n_cols)
            };
            if rem > 0 {
                let mut partial = vec![0i8; col_scalars];
                partial[..rem].copy_from_slice(&ws[n_full * col_scalars..eff_len]);
                let mut one = st
                    .a_tree
                    .commit_many_cols_view(FlatWitness::I8(&partial), 1);
                nodes.push(one.pop().unwrap());
            }
            nodes
        }
        FlatWitness::I16(ws) => {
            assert!(
                ws.len() <= max_sc || ws[max_sc..].iter().all(|&x| x == 0),
                "commit_2tier_stage_prefix_view: non-zero i16 entry beyond {n_cols} cols"
            );
            let mut nodes = if n_full > 0 {
                st.a_tree
                    .commit_many_cols_view(FlatWitness::I16(&ws[..n_full * col_scalars]), n_full)
            } else {
                Vec::with_capacity(n_cols)
            };
            if rem > 0 {
                let mut partial = vec![0i16; col_scalars];
                partial[..rem].copy_from_slice(&ws[n_full * col_scalars..eff_len]);
                nodes.push(st.a_tree.commit_i16(&partial));
            }
            nodes
        }
        FlatWitness::I64(ws) => {
            assert!(
                ws.len() <= max_sc || ws[max_sc..].iter().all(|&x| x == 0),
                "commit_2tier_stage_prefix_view: non-zero i64 entry beyond {n_cols} cols"
            );
            let mut nodes = if n_full > 0 {
                st.a_tree
                    .commit_many_cols_i64(&ws[..n_full * col_scalars], n_full)
            } else {
                Vec::with_capacity(n_cols)
            };
            if rem > 0 {
                let mut partial = vec![0i64; col_scalars];
                partial[..rem].copy_from_slice(&ws[n_full * col_scalars..eff_len]);
                nodes.push(st.a_tree.commit_i64(&partial));
            }
            nodes
        }
        FlatWitness::I32B16(_) | FlatWitness::Q64B8 { .. } => {
            panic!("commit_2tier_stage_prefix_view does not support streaming I32B16/Q64B8");
        }
    };
    col_nodes.resize_with(n_cols, || Q64SisNode::zero(st.a_tree.kappa));
    let u = commit_t_hat_prefix_from_col_nodes(st, &col_nodes);
    (u, col_nodes)
}

/// Commit half (`m_i / 2` columns) of a 2-tier stage matrix `W_i` (skipping all-zero columns!),
/// returning `(u_half, col_nodes_half)` for Split-Root binding!
pub(crate) fn commit_2tier_stage_half(
    st: &KestrelStageParams,
    w_half: &[i64],
) -> (Q64SisNode, Vec<Q64SisNode>) {
    let half_m = st.layout.m_i / 2;
    assert!(
        st.layout.active_m >= half_m,
        "commit_2tier_stage_half: split-root requires active_m ({}) >= m_i / 2 ({half_m})",
        st.layout.active_m
    );
    commit_2tier_stage_prefix_view(st, FlatWitness::I64(w_half), half_m)
}

/// Compute per-column evaluation polynomials `Z_{i,j}(Y) = sum_rho eq(r_poly, rho) * W_{i,rho,j}(Y)`
/// in parallel across columns `j = 0..m_i`.
pub(crate) fn compute_stage_zs(
    w: &[i64],
    r_i: usize,
    m_i: usize,
    r_poly: &[Q64Ext],
) -> Vec<[Q64Ext; R128_D]> {
    compute_stage_zs_view(FlatWitness::I64(w), r_i, m_i, r_poly)
}

/// Zero-copy per-column evaluation `Z_{i,j}(Y)` from a [`FlatWitness`] view (`I64`/`I16`/`I8`/`I32B16`),
/// streaming `I32B16` limb pairs `(j, j + m_i/2)` from a single DRAM pass and hitting AVX-512IFMA!
pub(crate) fn compute_stage_zs_view(
    w: FlatWitness<'_>,
    r_i: usize,
    m_i: usize,
    r_poly: &[Q64Ext],
) -> Vec<[Q64Ext; R128_D]> {
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    debug_assert_eq!(eq_poly.len(), r_i);
    let col_scalars = r_i * R128_D;

    match w {
        FlatWitness::I64(ws) => par_map_range(m_i, |j| {
            let col_lo = j * col_scalars;
            if col_lo >= ws.len() {
                return [Q64Ext::ZERO; R128_D];
            }
            let col_hi = (col_lo + col_scalars).min(ws.len());
            let col = &ws[col_lo..col_hi];
            let eff_r = col.len() / R128_D;
            if let Some(ifma) = Avx512IfmaToken::try_new()
                && eff_r >= 4
                && col.len() == eff_r * R128_D
            {
                let mut out = [Q64Ext::ZERO; R128_D];
                if ifma.ifma_stage_zs_col_32b(col, &eq_poly[..eff_r], eff_r, &mut out) {
                    return out;
                }
            }
            let mut acc = [Q64ExtAcc::ZERO; R128_D];
            for rho in 0..eff_r {
                let sl = &col[rho * R128_D..(rho + 1) * R128_D];
                let e = eq_poly[rho];
                for k in 0..R128_D {
                    let v = sl[k];
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            if eff_r * R128_D < col.len() {
                let e = eq_poly[eff_r];
                for (k, &v) in col[eff_r * R128_D..].iter().enumerate() {
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            std::array::from_fn(|k| acc[k].finalize())
        }),
        FlatWitness::I16(ws) => par_map_range(m_i, |j| {
            let col_lo = j * col_scalars;
            if col_lo >= ws.len() {
                return [Q64Ext::ZERO; R128_D];
            }
            let col_hi = (col_lo + col_scalars).min(ws.len());
            let col = &ws[col_lo..col_hi];
            let eff_r = col.len() / R128_D;
            if let Some(ifma) = Avx512IfmaToken::try_new()
                && eff_r >= 4
                && col.len() == eff_r * R128_D
            {
                let mut out = [Q64Ext::ZERO; R128_D];
                ifma.ifma_stage_zs_col_i16(col, &eq_poly[..eff_r], eff_r, &mut out);
                return out;
            }
            let mut acc = [Q64ExtAcc::ZERO; R128_D];
            for rho in 0..eff_r {
                let sl = &col[rho * R128_D..(rho + 1) * R128_D];
                let e = eq_poly[rho];
                for k in 0..R128_D {
                    let v = sl[k] as i64;
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            if eff_r * R128_D < col.len() {
                let e = eq_poly[eff_r];
                for (k, &s) in col[eff_r * R128_D..].iter().enumerate() {
                    let v = s as i64;
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            std::array::from_fn(|k| acc[k].finalize())
        }),
        FlatWitness::I8(ws) => par_map_range(m_i, |j| {
            let col_lo = j * col_scalars;
            if col_lo >= ws.len() {
                return [Q64Ext::ZERO; R128_D];
            }
            let col_hi = (col_lo + col_scalars).min(ws.len());
            let col = &ws[col_lo..col_hi];
            let eff_r = col.len() / R128_D;
            if let Some(ifma) = Avx512IfmaToken::try_new()
                && eff_r >= 4
                && col.len() == eff_r * R128_D
            {
                let mut out = [Q64Ext::ZERO; R128_D];
                ifma.ifma_stage_zs_col_i8(col, &eq_poly[..eff_r], eff_r, &mut out);
                return out;
            }
            let mut acc = [Q64ExtAcc::ZERO; R128_D];
            for rho in 0..eff_r {
                let sl = &col[rho * R128_D..(rho + 1) * R128_D];
                let e = eq_poly[rho];
                for k in 0..R128_D {
                    let v = sl[k] as i64;
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            if eff_r * R128_D < col.len() {
                let e = eq_poly[eff_r];
                for (k, &s) in col[eff_r * R128_D..].iter().enumerate() {
                    let v = s as i64;
                    if v != 0 {
                        acc[k].add_scaled_i64(e, v);
                    }
                }
            }
            std::array::from_fn(|k| acc[k].finalize())
        }),
        FlatWitness::I32B16(ws) => {
            debug_assert!(m_i.is_multiple_of(2));
            let half_m = m_i >> 1;
            let pairs: Vec<([Q64Ext; R128_D], [Q64Ext; R128_D])> = par_map_range(half_m, |j| {
                let col = &ws[j * col_scalars..(j + 1) * col_scalars];
                if let Some(ifma) = Avx512IfmaToken::try_new()
                    && r_i >= 4
                {
                    let mut out0 = [Q64Ext::ZERO; R128_D];
                    let mut out1 = [Q64Ext::ZERO; R128_D];
                    ifma.ifma_stage_zs_col_i32_b16(col, &eq_poly, r_i, &mut out0, &mut out1);
                    return (out0, out1);
                }
                let mut acc0 = [Q64ExtAcc::ZERO; R128_D];
                let mut acc1 = [Q64ExtAcc::ZERO; R128_D];
                for rho in 0..r_i {
                    let sl = &col[rho * R128_D..(rho + 1) * R128_D];
                    let e = eq_poly[rho];
                    for k in 0..R128_D {
                        let rem = sl[k] as i64;
                        let d0 = (rem as u16) as i16 as i64;
                        let d1 = (rem - d0) >> 16;
                        if d0 != 0 {
                            acc0[k].add_scaled_i64(e, d0);
                        }
                        if d1 != 0 {
                            acc1[k].add_scaled_i64(e, d1);
                        }
                    }
                }
                (
                    std::array::from_fn(|k| acc0[k].finalize()),
                    std::array::from_fn(|k| acc1[k].finalize()),
                )
            });
            let mut out = vec![[Q64Ext::ZERO; R128_D]; m_i];
            for (j, (z0, z1)) in pairs.into_iter().enumerate() {
                out[j] = z0;
                out[half_m + j] = z1;
            }
            out
        }
        FlatWitness::Q64B8 { vals, domain_len } => {
            if m_i >= KR_ELL_G
                && m_i.is_multiple_of(KR_ELL_G)
                && domain_len >= R128_D
                && domain_len == (m_i / KR_ELL_G) * col_scalars
            {
                let cols_per_limb = m_i / KR_ELL_G;
                let groups: Vec<[[Q64Ext; R128_D]; KR_ELL_G]> =
                    par_map_range(cols_per_limb, |j_sub| {
                        let col_base = j_sub * col_scalars;
                        if col_base >= vals.len() {
                            return [[Q64Ext::ZERO; R128_D]; KR_ELL_G];
                        }
                        let active_elems = (vals.len() - col_base).min(col_scalars);
                        let eff_r = active_elems.div_ceil(R128_D);
                        let mut acc = [[Q64ExtAcc::ZERO; R128_D]; KR_ELL_G];
                        for rho in 0..eff_r {
                            let elem_off = col_base + rho * R128_D;
                            let avail = (vals.len() - elem_off).min(R128_D);
                            let sl = &vals[elem_off..elem_off + avail];
                            let e = eq_poly[rho];
                            for (k, &v) in sl.iter().enumerate() {
                                if v != 0 {
                                    let ds = gadget_decompose_q64_b8(v);
                                    for l in 0..KR_ELL_G {
                                        let d = ds[l];
                                        if d != 0 {
                                            acc[l][k].add_scaled_i64(e, d);
                                        }
                                    }
                                }
                            }
                        }
                        std::array::from_fn(|l| std::array::from_fn(|k| acc[l][k].finalize()))
                    });
                let mut out = vec![[Q64Ext::ZERO; R128_D]; m_i];
                for (j_sub, grp) in groups.into_iter().enumerate() {
                    for l in 0..KR_ELL_G {
                        out[l * cols_per_limb + j_sub] = grp[l];
                    }
                }
                out
            } else {
                par_map_range(m_i, |j| {
                    let mut acc = [Q64ExtAcc::ZERO; R128_D];
                    let mut scratch = [0i64; R128_D];
                    for rho in 0..r_i {
                        let sl = w.poly_slice(j, col_scalars, m_i, rho * R128_D, &mut scratch);
                        let e = eq_poly[rho];
                        for k in 0..R128_D {
                            let v = sl[k];
                            if v != 0 {
                                acc[k].add_scaled_i64(e, v);
                            }
                        }
                    }
                    std::array::from_fn(|k| acc[k].finalize())
                })
            }
        }
    }
}

/// Check whether all base-$2^8$ digits of `w_folded` (under `ell_w` limbs) fit cleanly in `i16`.
pub(crate) fn folded_w_fits_i16(w_folded: &[i64], ell_w: usize) -> bool {
    if ell_w == 1 {
        return w_folded
            .iter()
            .all(|&v| v >= i16::MIN as i64 && v <= i16::MAX as i64);
    }
    let shift = (8 * (ell_w - 1)).min(56);
    let safe_cap: u64 = 32_766u64 << shift;
    w_folded.iter().all(|&v| v.unsigned_abs() <= safe_cap)
}

/// Decompose flat folded rows `w_folded` (`r_i * 128` scalars) directly into limb-major `dst`
/// (`ell_w * r_i * 128` `i16` elements) in parallel!
pub(crate) fn write_folded_w_into_i16(w_folded: &[i64], r_i: usize, ell_w: usize, dst: &mut [i16]) {
    let r_scalars = r_i * R128_D;
    debug_assert_eq!(w_folded.len(), r_scalars);
    debug_assert_eq!(dst.len(), ell_w * r_scalars);
    if ell_w == 1 {
        par_for_chunks_mut(dst, R128_D, |rho, row| {
            let src = &w_folded[rho * R128_D..(rho + 1) * R128_D];
            for i in 0..R128_D {
                row[i] = src[i] as i16;
            }
        });
        return;
    }
    let nt = num_threads().max(1);
    let ch = if r_scalars >= 8192 && nt > 1 {
        r_scalars.div_ceil(nt)
    } else {
        r_scalars
    };
    let mut it = dst.chunks_mut(r_scalars);
    let mut limb_iters: Vec<std::slice::ChunksMut<'_, i16>> = (0..ell_w)
        .map(|_| it.next().unwrap().chunks_mut(ch))
        .collect();
    par_scope(|s| {
        for v_ch in w_folded.chunks(ch) {
            let mut dsts: Vec<&mut [i16]> =
                limb_iters.iter_mut().map(|li| li.next().unwrap()).collect();
            s.spawn(move || {
                let mut digits = [0i64; 8];
                for (i, &v) in v_ch.iter().enumerate() {
                    decompose_i64_b8(v, ell_w, &mut digits[..ell_w]);
                    for l in 0..ell_w {
                        debug_assert!(
                            (i16::MIN as i64..=i16::MAX as i64).contains(&digits[l]),
                            "write_folded_w_into_i16: digit out of i16 range"
                        );
                        dsts[l][i] = digits[l] as i16;
                    }
                }
            });
        }
    });
}

/// Decompose flat folded rows `w_folded` (`r_i * 128` scalars) directly into limb-major `dst`
/// (`ell_w * r_i * 128` `i64` elements) in parallel!
pub(crate) fn write_folded_w_into_i64(w_folded: &[i64], r_i: usize, ell_w: usize, dst: &mut [i64]) {
    let r_scalars = r_i * R128_D;
    debug_assert_eq!(w_folded.len(), r_scalars);
    debug_assert_eq!(dst.len(), ell_w * r_scalars);
    if ell_w == 1 {
        dst.copy_from_slice(w_folded);
        return;
    }
    let nt = num_threads().max(1);
    let ch = if r_scalars >= 8192 && nt > 1 {
        r_scalars.div_ceil(nt)
    } else {
        r_scalars
    };
    let mut it = dst.chunks_mut(r_scalars);
    let mut limb_iters: Vec<std::slice::ChunksMut<'_, i64>> = (0..ell_w)
        .map(|_| it.next().unwrap().chunks_mut(ch))
        .collect();
    par_scope(|s| {
        for v_ch in w_folded.chunks(ch) {
            let mut dsts: Vec<&mut [i64]> =
                limb_iters.iter_mut().map(|li| li.next().unwrap()).collect();
            s.spawn(move || {
                let mut digits = [0i64; 8];
                for (i, &v) in v_ch.iter().enumerate() {
                    decompose_i64_b8(v, ell_w, &mut digits[..ell_w]);
                    for l in 0..ell_w {
                        dsts[l][i] = digits[l];
                    }
                }
            });
        }
    });
}

#[inline]
fn poly_slice_clamped<'a>(
    w: &'a FlatWitness<'_>,
    col_j: usize,
    col_scalars: usize,
    m_i: usize,
    rho_off: usize,
    scratch: &'a mut [i64; R128_D],
) -> Option<&'a [i64]> {
    match *w {
        FlatWitness::I64(ws) => {
            let lo = col_j * col_scalars + rho_off;
            if lo >= ws.len() {
                return None;
            }
            if lo + R128_D <= ws.len() {
                Some(&ws[lo..lo + R128_D])
            } else {
                let avail = ws.len() - lo;
                scratch[..avail].copy_from_slice(&ws[lo..]);
                scratch[avail..].fill(0);
                Some(&scratch[..])
            }
        }
        FlatWitness::I16(ws) => {
            let lo = col_j * col_scalars + rho_off;
            if lo >= ws.len() {
                return None;
            }
            let avail = (ws.len() - lo).min(R128_D);
            for i in 0..avail {
                scratch[i] = ws[lo + i] as i64;
            }
            if avail < R128_D {
                scratch[avail..].fill(0);
            }
            Some(&scratch[..])
        }
        FlatWitness::I8(ws) => {
            let lo = col_j * col_scalars + rho_off;
            if lo >= ws.len() {
                return None;
            }
            let avail = (ws.len() - lo).min(R128_D);
            for i in 0..avail {
                scratch[i] = ws[lo + i] as i64;
            }
            if avail < R128_D {
                scratch[avail..].fill(0);
            }
            Some(&scratch[..])
        }
        _ => Some(w.poly_slice(col_j, col_scalars, m_i, rho_off, scratch)),
    }
}

/// Fold `w_i = sum_{j=0}^{m_i-1} c_{i,j} * W_{i,:,j}` into flat row-major `Vec<i64>` (`r_i * 128`
/// scalars) from a [`FlatWitness`] view (supports truncated active-prefix `I64`/`I16` slices where
/// trailing columns/entries beyond `w.logical_len()` are implicitly zero!).
pub(crate) fn fold_w_view_to_rows(
    w: FlatWitness<'_>,
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ntt: &DualNegacyclicNtt128,
) -> Vec<i64> {
    let col_scalars = r_i * R128_D;
    let logical_len = w.logical_len();
    let eff_m = match w {
        FlatWitness::I32B16(_) | FlatWitness::Q64B8 { .. } => m_i,
        _ => logical_len.div_ceil(col_scalars).min(m_i),
    };
    if eff_m == 0 {
        return vec![0i64; r_i * R128_D];
    }
    let grouped_q64_b8 = matches!(
        w,
        FlatWitness::Q64B8 { domain_len, .. }
            if m_i >= KR_ELL_G
                && m_i.is_multiple_of(KR_ELL_G)
                && domain_len >= R128_D
                && domain_len == (m_i / KR_ELL_G) * col_scalars
    );

    let nt = num_threads().max(1);
    let band_rows = (r_i / nt)
        .clamp(16, 256)
        .min(r_i)
        .next_power_of_two()
        .min(r_i);
    let col_order: Vec<usize> = match w {
        FlatWitness::I32B16(_) => {
            let half_m = m_i >> 1;
            let mut v = Vec::with_capacity(m_i);
            for j in 0..half_m {
                v.push(j);
                v.push(half_m + j);
            }
            v
        }
        _ => (0..eff_m).collect(),
    };
    let col_order_ref = &col_order;

    let fold_band_scalar = |rho_start: usize, b_len: usize, dst: &mut [i64]| {
        dst.fill(0);
        let mut w_scratch = [0i64; R128_D];
        for &j in col_order_ref {
            let cj = &cs[j];
            for lr in 0..b_len {
                let rho_off = (rho_start + lr) * R128_D;
                let Some(src) =
                    poly_slice_clamped(&w, j, col_scalars, m_i, rho_off, &mut w_scratch)
                else {
                    continue;
                };
                let row: &mut [i64; R128_D] = (&mut dst[lr * R128_D..(lr + 1) * R128_D])
                    .try_into()
                    .unwrap();
                cj.mac_i64(row, src);
            }
        }
    };

    let mut w_folded = vec![0i64; r_i * R128_D];

    // Fast Path 1: 50-bit AVX-512IFMA 1-prime NTT fold (L1D-hot `16`-row bands, single-pass ZMM
    // `I32B16`/`I16`/`I8` unpack, vectorized Crandall-50 reduction; exact for `|w| < 2^32`, `eff_m <= 2048`)
    #[cfg(target_arch = "x86_64")]
    if let Some(ifma_tok) = Avx512IfmaToken::try_new().filter(|_| (4..=2048).contains(&eff_m)) {
        let ifma = shared_ifma_ntt();
        let plan0 = &ifma.plans[0];
        let p0 = plan0.p;
        let c0 = plan0.c;
        let c_hat: Vec<[u64; R128_D]> = (0..eff_m)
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
        let ifma_band = 16usize.min(r_i);
        par_for_chunks_mut(&mut w_folded, ifma_band * R128_D, |bi, dst_band| {
            let rho_start = bi * ifma_band;
            let b_len = dst_band.len() / R128_D;
            let mut acc_lo = [[0u64; R128_D]; 16];
            let mut acc_hi = [[0u64; R128_D]; 16];
            let mut acc_mod = [[0u64; R128_D]; 16];
            let mut x0 = [0u64; R128_D];
            let mut x1 = [0u64; R128_D];
            let mut w_scratch = [0i64; R128_D];
            let mut ov = false;

            if let FlatWitness::I32B16(ws) = w {
                let half_m = eff_m >> 1;
                let mut j_start = 0usize;
                while j_start < half_m {
                    // Each `j` step accumulates 2 products -> cap at 256 pairs (512 products)!
                    let j_end = (j_start + 256).min(half_m);
                    for lr in 0..b_len {
                        acc_lo[lr] = [0u64; R128_D];
                        acc_hi[lr] = [0u64; R128_D];
                    }
                    for j in j_start..j_end {
                        let ch0 = &c_hat[j];
                        let ch1 = &c_hat[half_m + j];
                        let col_base = j * col_scalars;
                        for lr in 0..b_len {
                            let rho_off = (rho_start + lr) * R128_D;
                            let src = &ws[col_base + rho_off..col_base + rho_off + R128_D];
                            let (o0, o1) =
                                ifma_tok.ifma_i32_b16_to_p_128(src, &mut x0, &mut x1, p0);
                            if o0 != 0 {
                                ifma_tok.ifma_ntt128_fwd(&mut x0, plan0);
                                ifma_tok.ifma_deferred_mac_128(
                                    &mut acc_lo[lr],
                                    &mut acc_hi[lr],
                                    ch0,
                                    &x0,
                                );
                            }
                            if o1 != 0 {
                                ifma_tok.ifma_ntt128_fwd(&mut x1, plan0);
                                ifma_tok.ifma_deferred_mac_128(
                                    &mut acc_lo[lr],
                                    &mut acc_hi[lr],
                                    ch1,
                                    &x1,
                                );
                            }
                        }
                    }
                    for lr in 0..b_len {
                        ifma_tok.ifma_reduce_acc_add_128(
                            &acc_lo[lr],
                            &acc_hi[lr],
                            &mut acc_mod[lr],
                            p0,
                            c0,
                        );
                    }
                    j_start = j_end;
                }
            } else if let FlatWitness::Q64B8 { vals, .. } = w
                && grouped_q64_b8
            {
                let cols_per_limb = eff_m / KR_ELL_G;
                let mut limbs = [[0i16; R128_D]; KR_ELL_G];
                let mut j_start = 0usize;
                while j_start < cols_per_limb {
                    // Each `j_sub` step accumulates up to 8 products -> cap at 64 groups (512 products)!
                    let j_end = (j_start + 64).min(cols_per_limb);
                    for lr in 0..b_len {
                        acc_lo[lr] = [0u64; R128_D];
                        acc_hi[lr] = [0u64; R128_D];
                    }
                    let mut any_grp = false;
                    for j_sub in j_start..j_end {
                        let col_base = j_sub * col_scalars;
                        if col_base >= vals.len() {
                            continue;
                        }
                        for lr in 0..b_len {
                            let elem_off = col_base + (rho_start + lr) * R128_D;
                            let nz_mask = unpack_q64_b8_8limbs_128(vals, elem_off, &mut limbs);
                            if nz_mask == 0 {
                                continue;
                            }
                            any_grp = true;
                            for l in 0..KR_ELL_G {
                                if ((nz_mask >> l) & 1) == 0 {
                                    continue;
                                }
                                let _ = ifma_tok.ifma_i16_to_p_128(&limbs[l], &mut x0, p0);
                                ifma_tok.ifma_ntt128_fwd(&mut x0, plan0);
                                ifma_tok.ifma_deferred_mac_128(
                                    &mut acc_lo[lr],
                                    &mut acc_hi[lr],
                                    &c_hat[l * cols_per_limb + j_sub],
                                    &x0,
                                );
                            }
                        }
                    }
                    if any_grp {
                        for lr in 0..b_len {
                            ifma_tok.ifma_reduce_acc_add_128(
                                &acc_lo[lr],
                                &acc_hi[lr],
                                &mut acc_mod[lr],
                                p0,
                                c0,
                            );
                        }
                    }
                    j_start = j_end;
                }
            } else {
                let mut j_start = 0usize;
                while j_start < eff_m && !ov {
                    let j_end = (j_start + 512).min(eff_m);
                    for lr in 0..b_len {
                        acc_lo[lr] = [0u64; R128_D];
                        acc_hi[lr] = [0u64; R128_D];
                    }
                    for j in j_start..j_end {
                        let ch = &c_hat[j];
                        for lr in 0..b_len {
                            let rho_off = (rho_start + lr) * R128_D;
                            let or_mag = match w {
                                FlatWitness::I16(ws) => {
                                    let lo = j * col_scalars + rho_off;
                                    if lo >= ws.len() {
                                        continue;
                                    }
                                    if lo + R128_D <= ws.len() {
                                        ifma_tok.ifma_i16_to_p_128(
                                            &ws[lo..lo + R128_D],
                                            &mut x0,
                                            p0,
                                        )
                                    } else {
                                        let Some(src) = poly_slice_clamped(
                                            &w,
                                            j,
                                            col_scalars,
                                            m_i,
                                            rho_off,
                                            &mut w_scratch,
                                        ) else {
                                            continue;
                                        };
                                        ifma_tok.ifma_i64_small_to_p_128(src, &mut x0, p0)
                                    }
                                }
                                FlatWitness::I8(ws) => {
                                    let lo = j * col_scalars + rho_off;
                                    if lo >= ws.len() {
                                        continue;
                                    }
                                    if lo + R128_D <= ws.len() {
                                        ifma_tok.ifma_i8_to_p_128(&ws[lo..lo + R128_D], &mut x0, p0)
                                    } else {
                                        let Some(src) = poly_slice_clamped(
                                            &w,
                                            j,
                                            col_scalars,
                                            m_i,
                                            rho_off,
                                            &mut w_scratch,
                                        ) else {
                                            continue;
                                        };
                                        ifma_tok.ifma_i64_small_to_p_128(src, &mut x0, p0)
                                    }
                                }
                                _ => {
                                    let Some(src) = poly_slice_clamped(
                                        &w,
                                        j,
                                        col_scalars,
                                        m_i,
                                        rho_off,
                                        &mut w_scratch,
                                    ) else {
                                        continue;
                                    };
                                    ifma_tok.ifma_i64_small_to_p_128(src, &mut x0, p0)
                                }
                            };
                            if or_mag == 0 {
                                continue;
                            }
                            if or_mag >= (1u64 << 32) {
                                ov = true;
                                break;
                            }
                            ifma_tok.ifma_ntt128_fwd(&mut x0, plan0);
                            ifma_tok.ifma_deferred_mac_128(
                                &mut acc_lo[lr],
                                &mut acc_hi[lr],
                                ch,
                                &x0,
                            );
                        }
                        if ov {
                            break;
                        }
                    }
                    if !ov {
                        for lr in 0..b_len {
                            ifma_tok.ifma_reduce_acc_add_128(
                                &acc_lo[lr],
                                &acc_hi[lr],
                                &mut acc_mod[lr],
                                p0,
                                c0,
                            );
                        }
                    }
                    j_start = j_end;
                }
            }

            if ov {
                fold_band_scalar(rho_start, b_len, dst_band);
                return;
            }
            for lr in 0..b_len {
                let mut poly = acc_mod[lr];
                ifma_tok.ifma_ntt128_inv(&mut poly, plan0);
                let out = &mut dst_band[lr * R128_D..(lr + 1) * R128_D];
                for k in 0..R128_D {
                    out[k] = ifma_p_to_centered_i64(poly[k], p0);
                }
            }
        });
        return w_folded;
    }

    // Portable Fast Path: 64-bit Goldilocks 1-prime NTT fold (exact for `|w| < 2^44`, `eff_m <= 4096`)
    if (8..=4096).contains(&eff_m) {
        let c_hat: Vec<[u64; R128_D]> = (0..eff_m)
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
        par_for_chunks_mut(&mut w_folded, band_rows * R128_D, |bi, dst_band| {
            let rho_start = bi * band_rows;
            let b_len = dst_band.len() / R128_D;
            let mut accs = vec![[0u64; R128_D]; b_len];
            let mut x = [0u64; R128_D];
            let mut w_scratch = [0i64; R128_D];
            let mut ov = false;
            if let FlatWitness::Q64B8 { vals, .. } = w
                && grouped_q64_b8
            {
                let cols_per_limb = eff_m / KR_ELL_G;
                let mut limbs = [[0i16; R128_D]; KR_ELL_G];
                for j_sub in 0..cols_per_limb {
                    let col_base = j_sub * col_scalars;
                    if col_base >= vals.len() {
                        continue;
                    }
                    for lr in 0..b_len {
                        let elem_off = col_base + (rho_start + lr) * R128_D;
                        let nz_mask = unpack_q64_b8_8limbs_128(vals, elem_off, &mut limbs);
                        if nz_mask == 0 {
                            continue;
                        }
                        for l in 0..KR_ELL_G {
                            if ((nz_mask >> l) & 1) == 0 {
                                continue;
                            }
                            let ch = &c_hat[l * cols_per_limb + j_sub];
                            let sl = &limbs[l];
                            for k in 0..R128_D {
                                x[k] = gl_from_i64(sl[k] as i64);
                            }
                            ntt.forward_p1(&mut x);
                            for k in 0..R128_D {
                                accs[lr][k] = gl_add_nc(accs[lr][k], gl_mul_nc(ch[k], x[k]));
                            }
                        }
                    }
                }
            } else {
                for &j in col_order_ref {
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let rho_off = (rho_start + lr) * R128_D;
                        let Some(src) =
                            poly_slice_clamped(&w, j, col_scalars, m_i, rho_off, &mut w_scratch)
                        else {
                            continue;
                        };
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
            }
            if ov {
                fold_band_scalar(rho_start, b_len, dst_band);
                return;
            }
            for lr in 0..b_len {
                ntt.inverse_p1(&mut accs[lr]);
                let out = &mut dst_band[lr * R128_D..(lr + 1) * R128_D];
                for k in 0..R128_D {
                    let v = gl_canon(accs[lr][k]);
                    out[k] = if v <= half_gl {
                        v as i64
                    } else {
                        (v as i128 - GOLDILOCKS_P as i128) as i64
                    };
                }
            }
        });
    } else {
        par_for_chunks_mut(&mut w_folded, band_rows * R128_D, |bi, dst_band| {
            let rho_start = bi * band_rows;
            let b_len = dst_band.len() / R128_D;
            fold_band_scalar(rho_start, b_len, dst_band);
        });
    }
    w_folded
}

/// Decompose `Z_{i,j} in F_{q^2}[Y]/(Y^128 + 1)` into `m_i * 2 * 8` balanced base-$2^8$ `i16`
/// digit polynomials in parallel (`4x` smaller heap than `i64`!).
pub(crate) fn decompose_zs_i16(zs: &[[Q64Ext; R128_D]]) -> Vec<i16> {
    let m_i = zs.len();
    let col_sc = 2 * KR_ELL_G * R128_D;
    let mut z_hat = vec![0i16; m_i * col_sc];
    par_for_chunks_mut(&mut z_hat, col_sc, |j, col_dst| {
        for coeff in 0..R128_D {
            let d0 = gadget_decompose_q64_b8(zs[j][coeff].c0);
            let d1 = gadget_decompose_q64_b8(zs[j][coeff].c1);
            for l in 0..KR_ELL_G {
                col_dst[l * R128_D + coeff] = d0[l] as i16;
                col_dst[(KR_ELL_G + l) * R128_D + coeff] = d1[l] as i16;
            }
        }
    });
    z_hat
}

/// Decompose `Z_{i,j} in F_{q^2}[Y]/(Y^128 + 1)` into `m_i * 2 * 8` balanced base-$2^8$ `i64`
/// digit polynomials in parallel.
#[cfg(test)]
pub(crate) fn decompose_zs(zs: &[[Q64Ext; R128_D]]) -> Vec<i64> {
    let m_i = zs.len();
    let col_sc = 2 * KR_ELL_G * R128_D;
    let mut z_hat = vec![0i64; m_i * col_sc];
    par_for_chunks_mut(&mut z_hat, col_sc, |j, col_dst| {
        for coeff in 0..R128_D {
            let d0 = gadget_decompose_q64_b8(zs[j][coeff].c0);
            let d1 = gadget_decompose_q64_b8(zs[j][coeff].c1);
            for l in 0..KR_ELL_G {
                col_dst[l * R128_D + coeff] = d0[l];
                col_dst[(KR_ELL_G + l) * R128_D + coeff] = d1[l];
            }
        }
    });
    z_hat
}

/// Direct linear `Bin1` projection certifying `||G_w(w_hat)||_2 <= S_w * beta_w` (CRIT-5),
/// choosing 1-level `Bin1Proj256` (`S_w = 2.5`) or sublinear 2-level `Bin1Proj2Level` (`S_w = 6`).
pub(crate) enum Bin1WState {
    Single(Bin1Proj256, Vec<Q64Ext>),
    TwoLevel(Box<Bin1Proj2Level>, Vec<Q64Ext>),
}

/// Borrowed view of [`Bin1WState`] passed into bridge linear builders and verifiers.
#[derive(Clone, Copy)]
pub(crate) enum Bin1WProj<'a> {
    Single(&'a Bin1Proj256, &'a [Q64Ext]),
    TwoLevel(&'a Bin1Proj2Level, &'a [Q64Ext]),
}

impl Bin1WState {
    #[inline]
    pub(crate) fn as_proj(&self) -> Bin1WProj<'_> {
        match self {
            Self::Single(bw, eta) => Bin1WProj::Single(bw, eta),
            Self::TwoLevel(b2, eta) => Bin1WProj::TwoLevel(b2, eta),
        }
    }

    #[inline]
    pub(crate) fn eta(&self) -> &[Q64Ext] {
        match self {
            Self::Single(_, eta) | Self::TwoLevel(_, eta) => eta,
        }
    }
}

/// Prover helper: sample & apply `y_w = Pi_w * w_folded` directly from folded rows (`ell_w > 1`),
/// eliminating `reconstruct_w_folded_b8`!
pub(crate) fn prove_stage_y_w_folded(
    lay: &KestrelStageLayout,
    w_folded: &[i64],
    tr: &mut Transcript,
    is_aux: bool,
) -> (Option<Bin1WState>, Vec<i64>, u16) {
    if lay.ell_w <= 1 {
        return (None, Vec::new(), 0u16);
    }
    let len = lay.r_i * R128_D;
    debug_assert_eq!(w_folded.len(), len);
    let (lbl_y, lbl_eta) = if is_aux {
        (b"aux_bin1_w_y".as_slice(), b"aux_bin1_w_eta".as_slice())
    } else {
        (b"bin1_w_y".as_slice(), b"bin1_w_eta".as_slice())
    };
    if lay.y_w_use_2level {
        let (lbl_pi, lbl_nonce) = if is_aux {
            (
                b"aux_bin1_w_2l_pi".as_slice(),
                b"aux_bin1_w_2l_nonce".as_slice(),
            )
        } else {
            (b"bin1_w_2l_pi".as_slice(), b"bin1_w_2l_nonce".as_slice())
        };
        let (b2, yw) =
            Bin1Proj2Level::sample_and_apply_resampled(tr, lbl_pi, w_folded, len, len, lay.beta_w);
        let nonce = b2.nonce;
        tr.absorb_bytes(lbl_nonce, &nonce.to_le_bytes());
        absorb_kn_y(lbl_y, &yw, tr);
        let eta_w = challenge_q64_ext_vec(tr, lbl_eta, BIN1_OUT);
        (Some(Bin1WState::TwoLevel(Box::new(b2), eta_w)), yw, nonce)
    } else {
        let (lbl_pi, lbl_nonce) = if is_aux {
            (b"aux_bin1_w_pi".as_slice(), b"aux_bin1_w_nonce".as_slice())
        } else {
            (b"bin1_w_pi".as_slice(), b"bin1_w_nonce".as_slice())
        };
        let (bw, yw) =
            Bin1Proj256::sample_and_apply_resampled(tr, lbl_pi, w_folded, len, lay.beta_w);
        let nonce = bw.nonce;
        tr.absorb_bytes(lbl_nonce, &nonce.to_le_bytes());
        absorb_kn_y(lbl_y, &yw, tr);
        let eta_w = challenge_q64_ext_vec(tr, lbl_eta, BIN1_OUT);
        (Some(Bin1WState::Single(bw, eta_w)), yw, nonce)
    }
}

/// Verifier helper: validate & reconstruct `Pi_w` for `y_w = Pi_w * G_w(w_hat)` when `lay.ell_w > 1`.
pub(crate) fn verify_stage_y_w(
    lay: &KestrelStageLayout,
    y_w: &[i64],
    y_w_nonce: u16,
    tr: &mut Transcript,
    is_aux: bool,
) -> Result<Option<Bin1WState>, VerifyError> {
    if lay.ell_w <= 1 {
        if !y_w.is_empty() || y_w_nonce != 0 {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_reset: unexpected stage y_w for ell_w == 1",
            ));
        }
        return Ok(None);
    }
    if y_w.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_reset: stage y_w length mismatch",
        ));
    }
    let len = lay.r_i * R128_D;
    let (lbl_y, lbl_eta) = if is_aux {
        (b"aux_bin1_w_y".as_slice(), b"aux_bin1_w_eta".as_slice())
    } else {
        (b"bin1_w_y".as_slice(), b"bin1_w_eta".as_slice())
    };
    if lay.y_w_use_2level {
        let (lbl_pi, lbl_nonce) = if is_aux {
            (
                b"aux_bin1_w_2l_pi".as_slice(),
                b"aux_bin1_w_2l_nonce".as_slice(),
            )
        } else {
            (b"bin1_w_2l_pi".as_slice(), b"bin1_w_2l_nonce".as_slice())
        };
        let seed1 = tr.challenge_seed(lbl_pi);
        let seed2 = tr.challenge_seed(lbl_pi);
        let b2 = Bin1Proj2Level::try_from_seed_and_nonce(seed1, seed2, y_w_nonce, len, len).ok_or(
            VerifyError::NormBoundExceeded("kestrel_reset: stage y_w nonce exceeds BIN1_MAX_NONCE"),
        )?;
        tr.absorb_bytes(lbl_nonce, &y_w_nonce.to_le_bytes());
        absorb_kn_y(lbl_y, y_w, tr);
        check_bin1_norm(
            y_w,
            lay.beta_w,
            BIN1_2L_NORM_SQ_NUM,
            "kestrel_reset: stage Bin1_w_2L norm bound exceeded",
        )?;
        let eta_w = challenge_q64_ext_vec(tr, lbl_eta, BIN1_OUT);
        Ok(Some(Bin1WState::TwoLevel(Box::new(b2), eta_w)))
    } else {
        let (lbl_pi, lbl_nonce) = if is_aux {
            (b"aux_bin1_w_pi".as_slice(), b"aux_bin1_w_nonce".as_slice())
        } else {
            (b"bin1_w_pi".as_slice(), b"bin1_w_nonce".as_slice())
        };
        let seed_w = tr.challenge_seed(lbl_pi);
        let bw = Bin1Proj256::try_from_seed_and_nonce(seed_w, y_w_nonce, len).ok_or(
            VerifyError::NormBoundExceeded("kestrel_reset: stage y_w nonce exceeds BIN1_MAX_NONCE"),
        )?;
        tr.absorb_bytes(lbl_nonce, &y_w_nonce.to_le_bytes());
        absorb_kn_y(lbl_y, y_w, tr);
        check_bin1_norm(
            y_w,
            lay.beta_w,
            BIN1_NORM_SQ_NUM,
            "kestrel_reset: stage Bin1_w norm bound exceeded",
        )?;
        let eta_w = challenge_q64_ext_vec(tr, lbl_eta, BIN1_OUT);
        Ok(Some(Bin1WState::Single(bw, eta_w)))
    }
}

/// Populate the Stage `i` Bridge linear vector Terms 0–5 directly in-place into a zero-initialized
/// `l_vec` (`l_vec.len() >= lay.active_polys * 128`), eliminating all temporary `A^T`/`B^T`/`B_z^T`
/// expansion allocations!
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_core_into(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
    gamma: Q64Ext,
    l_vec: &mut [Q64Ext],
) {
    let lay = &st.layout;
    debug_assert!(l_vec.len() >= lay.active_polys * R128_D);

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
    // Write `A_i^T alpha_a` directly into limb 0 of `w_block` (zero temp `a_t_alpha` allocation!).
    let r_scalars = lay.r_i * R128_D;
    let w_off = lay.w_block.offset * R128_D;
    let w_slice = &mut l_vec[w_off..w_off + lay.ell_w * r_scalars];
    if lay.ell_w == 1 {
        let alpha_a_g1: Vec<Q64Ext> = alpha_a.iter().map(|&x| g1.mul(x)).collect();
        st.a_tree.expand_transpose_into_q64(&alpha_a_g1, w_slice);
        par_for_chunks_mut(w_slice, R128_D, |rho, row| {
            let e_rho = eq_poly[rho].mul(g2);
            for coeff in 0..R128_D {
                row[coeff] = row[coeff].add(e_rho.mul(alpha_z[coeff]));
            }
        });
    } else {
        let (limb0, rest_limbs) = w_slice.split_at_mut(r_scalars);
        st.a_tree.expand_transpose_into_q64(alpha_a, limb0);
        let pi_w_t: Option<Vec<Q64Ext>> = bin1_w.map(|proj| {
            let mut buf = vec![Q64Ext::ZERO; r_scalars];
            match proj {
                Bin1WProj::Single(bw, eta_w) => {
                    bw.add_scaled_transpose_into_q64(&mut buf, eta_w, g5)
                }
                Bin1WProj::TwoLevel(b2, eta_w) => {
                    b2.add_scaled_transpose_into_q64(&mut buf, eta_w, g5);
                }
            }
            buf
        });
        let pi_ref = pi_w_t.as_deref();
        let a_ref: &[Q64Ext] = limb0;
        for (l_off, dst) in rest_limbs.chunks_mut(r_scalars).enumerate() {
            let l = l_off + 1;
            let pow_l = B8_POWS_U64[l];
            let g1_pow = g1.scale_base(pow_l);
            let g2_pow = g2.scale_base(pow_l);
            par_for_chunks_mut(dst, R128_D, |rho, row| {
                let e_rho = eq_poly[rho].mul(g2_pow);
                let a_row = &a_ref[rho * R128_D..(rho + 1) * R128_D];
                let pw_row = pi_ref.map(|v| &v[rho * R128_D..(rho + 1) * R128_D]);
                for coeff in 0..R128_D {
                    let mut acc = a_row[coeff].mul(g1_pow).add(e_rho.mul(alpha_z[coeff]));
                    if let Some(pr) = pw_row {
                        acc = acc.add(pr[coeff].scale_base(pow_l));
                    }
                    row[coeff] = acc;
                }
            });
        }
        // Finally scale & finalize limb 0 in-place (`pow_0 = 1`).
        par_for_chunks_mut(limb0, R128_D, |rho, row| {
            let e_rho = eq_poly[rho].mul(g2);
            let pw_row = pi_ref.map(|v| &v[rho * R128_D..(rho + 1) * R128_D]);
            for coeff in 0..R128_D {
                let mut acc = row[coeff].mul(g1).add(e_rho.mul(alpha_z[coeff]));
                if let Some(pr) = pw_row {
                    acc = acc.add(pr[coeff]);
                }
                row[coeff] = acc;
            }
        });
    }

    // ---- 2a. `t_block` (`k = 0..kappa_a`): Term 0 (`B_a^T alpha_b`) + Term 1 (`-g1 * G * c_i^adj alpha_a`) ----
    let t_off = lay.t_block.offset * R128_D;
    let t_scalars = lay.t_block.size * R128_D;
    let t_dst = &mut l_vec[t_off..t_off + t_scalars];
    match alpha_b_right {
        Some((abr, left_cols)) if lay.active_m < lay.m_i || left_cols != lay.m_i / 2 => {
            let unit_a = lay.kappa_a * KR_ELL_G;
            let left_polys = left_cols * unit_a;
            let right_polys = (lay.active_m - left_cols) * unit_a;
            st.b_tree.expand_transpose_split_prefix_into_q64(
                alpha_b,
                abr,
                left_polys,
                right_polys,
                t_dst,
            );
        }
        Some((abr, _)) => st
            .b_tree
            .expand_transpose_split_into_q64(alpha_b, abr, t_dst),
        None => st.b_tree.expand_transpose_into_q64(alpha_b, t_dst),
    }

    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let neg_g1 = g1.neg();
    par_for_chunks_mut(t_dst, col_ta_scalars, |j, col_dst| {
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

    // ---- 2b. Optional `tb_block` (`k = kappa_a..kappa`, skipping zero-padded `kb >= kappa_b` rows!) ----
    if let (Some(tb), Some(bb)) = (lay.tb_block, &st.b_tree_b) {
        let act_b = lay.kappa_b * KR_ELL_G;
        let stride_b = lay.kappa_b_pad * KR_ELL_G;
        let tb_off = tb.offset * R128_D;
        let tb_scalars = tb.size * R128_D;
        let tb_dst = &mut l_vec[tb_off..tb_off + tb_scalars];
        match alpha_b_right {
            Some((abr, left_cols)) if lay.active_m < lay.m_i || left_cols != lay.m_i / 2 => {
                let left_polys = left_cols * stride_b;
                let right_polys = (lay.active_m - left_cols) * stride_b;
                bb.expand_transpose_split_prefix_masked_into_q64(
                    alpha_b,
                    abr,
                    left_polys,
                    right_polys,
                    act_b,
                    stride_b,
                    tb_dst,
                );
            }
            Some((abr, _)) => {
                bb.expand_transpose_split_masked_into_q64(alpha_b, abr, act_b, stride_b, tb_dst);
            }
            None => bb.expand_transpose_masked_into_q64(alpha_b, act_b, stride_b, tb_dst),
        }

        let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
        par_for_chunks_mut(tb_dst, col_tb_scalars, |j, col_dst| {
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

    // ---- 3. `z_block`: Term 2 (`-g2 * c_i^adj alpha_z`) + Term 3 (`g3 * eq(r_col) (x) eq(r_coeff)`) + optional Term 4 (`B_z^T (g4 * alpha_bz)`) ----
    let z_off = lay.z_block.offset * R128_D;
    let z_scalars = lay.z_block.size * R128_D;
    let z_dst = &mut l_vec[z_off..z_off + z_scalars];
    if !alpha_bz.is_empty() {
        let alpha_bz_g4: Vec<Q64Ext> = alpha_bz.iter().map(|&x| g4.mul(x)).collect();
        st.b_z_tree.expand_transpose_into_q64(&alpha_bz_g4, z_dst);
    }
    let col_z_scalars = 2 * KR_ELL_G * R128_D;
    let neg_g2 = g2.neg();
    let u_ext = Q64Ext { c0: 0, c1: 1 };
    par_for_chunks_mut(z_dst, col_z_scalars, |j, col_dst| {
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
}

/// Build the Stage `i` Bridge linear vector (Terms 0–5) over full `out_polys * 128` elements.
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn build_bridge_linear_vec_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let mut l_vec = vec![Q64Ext::ZERO; st.layout.out_polys * R128_D];
    build_bridge_linear_vec_core_into(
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
        &mut l_vec,
    );
    l_vec
}

/// Build an active-prefix Stage `i` Bridge linear vector (Terms 0–5, `active_polys * 128` elements).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_active_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let mut l_vec = vec![Q64Ext::ZERO; st.layout.active_polys * R128_D];
    build_bridge_linear_vec_core_into(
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
        &mut l_vec,
    );
    l_vec
}

/// Build the full Bridge `i` linear vector `L_i in F_{q^2}^{out_polys * 128}` on the prover side!
#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn build_bridge_linear_vec(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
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
    kn.add_scaled_transpose_into(&mut l_vec, eta_next, g6);
    l_vec
}

/// Build an active-prefix Bridge `i` linear vector with Term 6 `KnProjection`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_active_kn(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
    kn: &KnProjection,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let len = (st.layout.active_polys * R128_D).max(kn.domain_len());
    let mut l_vec = vec![Q64Ext::ZERO; len];
    build_bridge_linear_vec_core_into(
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
        &mut l_vec,
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    kn.add_scaled_transpose_into(&mut l_vec, eta_next, g6);
    l_vec
}

/// Build an active-prefix Bridge `i` linear vector with Term 6 `Bin1Proj2Level`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_bridge_linear_vec_active_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
    bin1: &Bin1Proj2Level,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let len = (st.layout.active_polys * R128_D).max(bin1.m_blks * bin1.n_in);
    let mut l_vec = vec![Q64Ext::ZERO; len];
    build_bridge_linear_vec_core_into(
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
        &mut l_vec,
    );
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g6 = g3.mul(g3);
    bin1.add_scaled_transpose_into_q64(&mut l_vec, eta_next, g6);
    l_vec
}

/// Build column weights `col_eq` (`active_m` elements) and polynomial weights `poly_eq`
/// (`active_m * unit` elements) for a contiguous block at `block_offset` (multiple of power-of-2
/// `unit`) inside `r_poly`.
pub(crate) fn build_block_col_eq(
    r_poly: &[Q64Ext],
    block_offset: usize,
    unit: usize,
    active_m: usize,
) -> (Vec<Q64Ext>, Vec<Q64Ext>) {
    debug_assert!(unit.is_power_of_two() && block_offset.is_multiple_of(unit));
    let log_u = unit.trailing_zeros() as usize;
    let eq_lo = build_eq_table_q64_lsb(&r_poly[..log_u]);
    let eq_hi = build_eq_table_q64_lsb(&r_poly[log_u..]);
    let base_col = block_offset >> log_u;
    let col_eq = eq_hi[base_col..base_col + active_m].to_vec();
    let mut poly_eq = Vec::with_capacity(active_m * unit);
    for &ce in &col_eq {
        for &le in &eq_lo {
            poly_eq.push(ce.mul(le));
        }
    }
    (col_eq, poly_eq)
}

/// Verifier-side evaluation of Bridge `i` Terms 0–5 (excluding `W_{i+1}` projection Term 6 at `g6`).
pub(crate) fn eval_bridge_linear_at_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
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

    let eval_combined_c_adj_weights = |col_w: &[Q64Ext], target: &[Q64Ext]| -> Q64Ext {
        debug_assert_eq!(col_w.len(), lay.active_m);
        let mut c_comb = [Q64Ext::ZERO; R128_D];
        for j in 0..lay.active_m {
            let ej = col_w[j];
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
    let eval_combined_c_adj = |r_j: &[Q64Ext], target: &[Q64Ext]| -> Q64Ext {
        let eq_j = build_eq_table_q64_lsb(r_j);
        eval_combined_c_adj_weights(&eq_j[..lay.active_m], target)
    };

    // Prepare all Stage-i flat Ajtai contraction eq_poly tables & alpha cur vectors up front,
    // then dispatch ALL 4 matrices (`a_tree`, `b_tree`, `b_tree_b`, `b_z_tree`) inside ONE
    // unified work-balanced Rayon batch alongside `bin1_w` (eliminating nested par_join stalls!).
    let split_alpha_rows = |kappa: usize, alpha_flat: &[Q64Ext]| -> Vec<[Q64Ext; R128_D]> {
        let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for k in 0..kappa {
            cur[k].copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
        }
        cur
    };
    let split_alpha_lr =
        |kappa: usize, al: &[Q64Ext], ar: &[Q64Ext], top_bit: Q64Ext| -> Vec<[Q64Ext; R128_D]> {
            let one_minus = Q64Ext::ONE.sub(top_bit);
            let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
            for k in 0..kappa {
                let base = k * R128_D;
                for i in 0..R128_D {
                    cur[k][i] = al[base + i].mul(one_minus).add(ar[base + i].mul(top_bit));
                }
            }
            cur
        };

    // 1. W-block prep
    let b_w = lay.w_block.log_size;
    let blk_eq_w = eval_eq_bits_q64(&r_next_poly[b_w..], lay.w_block.offset >> b_w);
    let r_rho = &r_next_poly[..log_r];
    let r_limb = &r_next_poly[log_r..b_w];
    let limb_w = eval_gadget_weight_q64(r_limb, lay.ell_w);
    let eq_poly_a = build_eq_table_q64_lsb(r_rho);
    let cur_a = split_alpha_rows(st.a_tree.kappa, alpha_a);

    // 2. T-block prep
    let r_l_t = &r_next_poly[..KR_LOG_ELL_G];
    let log_ka = lay.kappa_a.trailing_zeros() as usize;
    let r_k_t = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_ka];
    let eq_k_t = build_eq_table_q64_lsb(r_k_t);
    let mut alpha_a_comb_t = [Q64Ext::ZERO; R128_D];
    for k in 0..lay.kappa_a {
        let ek = eq_k_t[k];
        for i in 0..R128_D {
            alpha_a_comb_t[i] = alpha_a_comb_t[i].add(alpha_a[k * R128_D + i].mul(ek));
        }
    }
    let gad_l_t = eval_gadget_weight_q64(r_l_t, KR_ELL_G);
    let asym_split = alpha_b_right.is_some_and(|(_, lc)| lc != lay.m_i / 2);
    let (t_col_eq, t_eq_poly, t_split_half, t_blk_eq, t_cur_l, t_cur_r) =
        if lay.active_m < lay.m_i || asym_split {
            let unit = lay.kappa_a * KR_ELL_G;
            let (col_eq, poly_eq) =
                build_block_col_eq(r_next_poly, lay.t_block.offset, unit, lay.active_m);
            match alpha_b_right {
                Some((abr, left_cols)) => {
                    let half_p = left_cols * unit;
                    (
                        Some(col_eq),
                        poly_eq,
                        Some(half_p),
                        Q64Ext::ONE,
                        split_alpha_rows(st.b_tree.kappa, alpha_b),
                        Some(split_alpha_rows(st.b_tree.kappa, abr)),
                    )
                }
                None => (
                    Some(col_eq),
                    poly_eq,
                    None,
                    Q64Ext::ONE,
                    split_alpha_rows(st.b_tree.kappa, alpha_b),
                    None,
                ),
            }
        } else {
            let b = lay.t_block.log_size;
            let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.t_block.offset >> b);
            match alpha_b_right {
                Some((abr, _)) => (
                    None,
                    build_eq_table_q64_lsb(&r_next_poly[..b - 1]),
                    None,
                    blk_eq,
                    split_alpha_lr(st.b_tree.kappa, alpha_b, abr, r_next_poly[b - 1]),
                    None,
                ),
                None => (
                    None,
                    build_eq_table_q64_lsb(&r_next_poly[..b]),
                    None,
                    blk_eq,
                    split_alpha_rows(st.b_tree.kappa, alpha_b),
                    None,
                ),
            }
        };

    // 3. TB-block prep
    let mut alpha_a_comb_tb = [Q64Ext::ZERO; R128_D];
    let (tb_info, tb_eq_poly, tb_cur_l, tb_cur_r) =
        if let Some((tb, bb)) = lay.tb_block.zip(st.b_tree_b.as_ref()) {
            let log_kb = lay.kappa_b_pad.trailing_zeros() as usize;
            let r_k_tb = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_kb];
            let eq_k_tb = build_eq_table_q64_lsb(r_k_tb);
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                let ek = eq_k_tb[kb];
                for i in 0..R128_D {
                    alpha_a_comb_tb[i] = alpha_a_comb_tb[i].add(alpha_a[k * R128_D + i].mul(ek));
                }
            }
            let act_b = lay.kappa_b * KR_ELL_G;
            let stride_b = lay.kappa_b_pad * KR_ELL_G;
            let mask = Some((act_b, stride_b));
            if lay.active_m < lay.m_i || asym_split {
                let (col_eq, poly_eq) =
                    build_block_col_eq(r_next_poly, tb.offset, stride_b, lay.active_m);
                match alpha_b_right {
                    Some((abr, left_cols)) => {
                        let half_p = left_cols * stride_b;
                        (
                            Some((
                                bb,
                                Some(col_eq),
                                Some(half_p),
                                Q64Ext::ONE,
                                mask,
                                tb.log_size,
                            )),
                            poly_eq,
                            split_alpha_rows(bb.kappa, alpha_b),
                            Some(split_alpha_rows(bb.kappa, abr)),
                        )
                    }
                    None => (
                        Some((bb, Some(col_eq), None, Q64Ext::ONE, mask, tb.log_size)),
                        poly_eq,
                        split_alpha_rows(bb.kappa, alpha_b),
                        None,
                    ),
                }
            } else {
                let b = tb.log_size;
                let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], tb.offset >> b);
                match alpha_b_right {
                    Some((abr, _)) => (
                        Some((bb, None, None, blk_eq, mask, b)),
                        build_eq_table_q64_lsb(&r_next_poly[..b - 1]),
                        split_alpha_lr(bb.kappa, alpha_b, abr, r_next_poly[b - 1]),
                        None,
                    ),
                    None => (
                        Some((bb, None, None, blk_eq, mask, b)),
                        build_eq_table_q64_lsb(&r_next_poly[..b]),
                        split_alpha_rows(bb.kappa, alpha_b),
                        None,
                    ),
                }
            }
        } else {
            (None, Vec::new(), Vec::new(), None)
        };

    // 4. Z-block prep
    let (z_col_eq, z_eq_poly, z_blk_eq, z_cur) = if lay.active_m < lay.m_i {
        let unit = 2 * KR_ELL_G;
        let (col_eq, poly_eq) =
            build_block_col_eq(r_next_poly, lay.z_block.offset, unit, lay.active_m);
        let cur = if !alpha_bz.is_empty() {
            Some(split_alpha_rows(st.b_z_tree.kappa, alpha_bz))
        } else {
            None
        };
        (Some(col_eq), poly_eq, Q64Ext::ONE, cur)
    } else {
        let b = lay.z_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.z_block.offset >> b);
        let (poly_eq, cur) = if !alpha_bz.is_empty() {
            (
                build_eq_table_q64_lsb(&r_next_poly[..b]),
                Some(split_alpha_rows(st.b_z_tree.kappa, alpha_bz)),
            )
        } else {
            (Vec::new(), None)
        };
        (None, poly_eq, blk_eq, cur)
    };

    // Build ONE unified flat contraction job list covering all active Stage-i matrices!
    let mut jobs: Vec<FlatContractJob<'_>> = Vec::with_capacity(6);
    let idx_a = jobs.len();
    jobs.push(FlatContractJob {
        key: st.a_tree.flat_stream_key(),
        kappa: st.a_tree.kappa,
        eq_poly: &eq_poly_a,
        mask: None,
    });
    let (idx_tl, idx_tr) = match t_split_half {
        Some(hp) => {
            let il = jobs.len();
            jobs.push(FlatContractJob {
                key: st.b_tree.flat_stream_key(),
                kappa: st.b_tree.kappa,
                eq_poly: &t_eq_poly[..hp],
                mask: None,
            });
            let ir = jobs.len();
            jobs.push(FlatContractJob {
                key: st.b_tree.flat_stream_key(),
                kappa: st.b_tree.kappa,
                eq_poly: &t_eq_poly[hp..],
                mask: None,
            });
            (il, Some(ir))
        }
        None => {
            let il = jobs.len();
            jobs.push(FlatContractJob {
                key: st.b_tree.flat_stream_key(),
                kappa: st.b_tree.kappa,
                eq_poly: &t_eq_poly,
                mask: None,
            });
            (il, None)
        }
    };
    let (idx_tbl, idx_tbr) = if let Some((bb, _, split_hp, _, mask, _)) = &tb_info {
        match *split_hp {
            Some(hp) => {
                let il = jobs.len();
                jobs.push(FlatContractJob {
                    key: bb.flat_stream_key(),
                    kappa: bb.kappa,
                    eq_poly: &tb_eq_poly[..hp],
                    mask: *mask,
                });
                let ir = jobs.len();
                jobs.push(FlatContractJob {
                    key: bb.flat_stream_key(),
                    kappa: bb.kappa,
                    eq_poly: &tb_eq_poly[hp..],
                    mask: *mask,
                });
                (Some(il), Some(ir))
            }
            None => {
                let il = jobs.len();
                jobs.push(FlatContractJob {
                    key: bb.flat_stream_key(),
                    kappa: bb.kappa,
                    eq_poly: &tb_eq_poly,
                    mask: *mask,
                });
                (Some(il), None)
            }
        }
    } else {
        (None, None)
    };
    let idx_bz = if z_cur.is_some() {
        let iz = jobs.len();
        jobs.push(FlatContractJob {
            key: st.b_z_tree.flat_stream_key(),
            kappa: st.b_z_tree.kappa,
            eq_poly: &z_eq_poly,
            mask: None,
        });
        Some(iz)
    } else {
        None
    };

    let mut r_a_full = Vec::with_capacity(R128_LOG_D + log_r);
    r_a_full.extend_from_slice(r_next_coeff);
    r_a_full.extend_from_slice(r_rho);

    let (batch_aks, pw_eval_opt) = par_join(
        || flat_contract_batch_q64(&jobs),
        || {
            bin1_w.map(|proj| match proj {
                Bin1WProj::Single(bw, eta_w) => bw.eval_transpose_at_q64(eta_w, &r_a_full),
                Bin1WProj::TwoLevel(b2, eta_w) => b2.eval_transpose_at_q64(eta_w, &r_a_full),
            })
        },
    );

    // Combine leaf NTT dots & algebraic corrections for W, T, TB, Z blocks in parallel!
    let finish_w = || -> Q64Ext {
        let a_eval = st
            .a_tree
            .eval_leaf_ntt_dot(&batch_aks[idx_a], &cur_a, &eq_next_coeff);
        let eq_rho = eval_eq_q64_lsb(r_cur_poly, r_rho);
        let mut az_dot = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            az_dot.add_mul(eq_next_coeff[i], alpha_z[i]);
        }
        let z_eval_w = eq_rho.mul(az_dot.finalize());
        let mut inner_w = g1.mul(a_eval).add(g2.mul(z_eval_w));
        if let Some(pw_eval) = pw_eval_opt {
            inner_w = inner_w.add(g5.mul(pw_eval));
        }
        blk_eq_w.mul(limb_w).mul(inner_w)
    };
    let finish_t = || -> Q64Ext {
        let mut b_eval_t =
            st.b_tree
                .eval_leaf_ntt_dot(&batch_aks[idx_tl], &t_cur_l, &eq_next_coeff);
        if let (Some(ir), Some(cur_r)) = (idx_tr, t_cur_r.as_ref()) {
            b_eval_t = b_eval_t.add(st.b_tree.eval_leaf_ntt_dot(
                &batch_aks[ir],
                cur_r,
                &eq_next_coeff,
            ));
        }
        let c_a_eval_t = match t_col_eq.as_ref() {
            Some(ce) => eval_combined_c_adj_weights(ce, &alpha_a_comb_t),
            None => {
                let b = lay.t_block.log_size;
                let r_j = &r_next_poly[KR_LOG_ELL_G + log_ka..b];
                debug_assert_eq!(r_j.len(), log_m);
                eval_combined_c_adj(r_j, &alpha_a_comb_t)
            }
        };
        t_blk_eq.mul(b_eval_t.sub(g1.mul(gad_l_t).mul(c_a_eval_t)))
    };
    let finish_tb = || -> Q64Ext {
        if let Some((bb, col_eq_opt, _, blk_eq, _, b_tb)) = &tb_info {
            let mut b_eval_tb =
                bb.eval_leaf_ntt_dot(&batch_aks[idx_tbl.unwrap()], &tb_cur_l, &eq_next_coeff);
            if let (Some(ir), Some(cur_r)) = (idx_tbr, tb_cur_r.as_ref()) {
                b_eval_tb =
                    b_eval_tb.add(bb.eval_leaf_ntt_dot(&batch_aks[ir], cur_r, &eq_next_coeff));
            }
            let c_a_eval_tb = match col_eq_opt.as_ref() {
                Some(ce) => eval_combined_c_adj_weights(ce, &alpha_a_comb_tb),
                None => {
                    let log_kb = lay.kappa_b_pad.trailing_zeros() as usize;
                    let r_j = &r_next_poly[KR_LOG_ELL_G + log_kb..*b_tb];
                    debug_assert_eq!(r_j.len(), log_m);
                    eval_combined_c_adj(r_j, &alpha_a_comb_tb)
                }
            };
            blk_eq.mul(b_eval_tb.sub(g1.mul(gad_l_t).mul(c_a_eval_tb)))
        } else {
            Q64Ext::ZERO
        }
    };
    let finish_z = || -> Q64Ext {
        let r_s = r_next_poly[KR_LOG_ELL_G];
        let u_ext = Q64Ext { c0: 0, c1: 1 };
        let s_weight = Q64Ext::ONE.sub(r_s).add(r_s.mul(u_ext));
        let bz_eval = match (idx_bz, z_cur.as_ref()) {
            (Some(iz), Some(cz)) => {
                st.b_z_tree
                    .eval_leaf_ntt_dot(&batch_aks[iz], cz, &eq_next_coeff)
            }
            _ => Q64Ext::ZERO,
        };
        let (c_z_eval, t4_eval) = match z_col_eq.as_ref() {
            Some(ce) => {
                let cz = eval_combined_c_adj_weights(ce, alpha_z);
                let eq_cur_col = build_eq_table_q64_lsb(r_cur_col);
                let mut col_dot = Q64ExtAcc::ZERO;
                for j in 0..lay.active_m {
                    col_dot.add_mul(eq_cur_col[j], ce[j]);
                }
                let t4 = col_dot
                    .finalize()
                    .mul(eval_eq_q64_lsb(r_cur_coeff, r_next_coeff));
                (cz, t4)
            }
            None => {
                let b = lay.z_block.log_size;
                let r_j = &r_next_poly[KR_LOG_ELL_G + 1..b];
                debug_assert_eq!(r_j.len(), log_m);
                let cz = eval_combined_c_adj(r_j, alpha_z);
                let t4 =
                    eval_eq_q64_lsb(r_cur_col, r_j).mul(eval_eq_q64_lsb(r_cur_coeff, r_next_coeff));
                (cz, t4)
            }
        };
        z_blk_eq.mul(
            g4.mul(bz_eval).add(
                gad_l_t
                    .mul(s_weight)
                    .mul(g3.mul(t4_eval).sub(g2.mul(c_z_eval))),
            ),
        )
    };
    let ((w_c, t_c), (tb_c, z_c)) = par_join(
        || par_join(finish_w, finish_t),
        || par_join(finish_tb, finish_z),
    );

    w_c.add(t_c).add(tb_c).add(z_c)
}

/// Verifier-side evaluation of `L_i~(r_next)` for Bridge `i` sumcheck (KN)!
pub(crate) fn eval_bridge_linear_at(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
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

pub(crate) fn eval_bridge_linear_at_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<(&[Q64Ext], usize)>,
    alpha_bz: &[Q64Ext],
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1_w: Option<Bin1WProj<'_>>,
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
