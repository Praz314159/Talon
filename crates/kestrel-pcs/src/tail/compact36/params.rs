//! `CompactTailParams`, `CompactStageParams`, `CompactPolyBlock`, and Core-SVP sizing.

use super::tree::*;
use super::{CT_ELL_TH, CT_ELL_W};
use std::sync::Arc;

use talon_math::projections::kane_nelson::KN_SOUNDNESS_FACTOR;
use talon_math::ring::r64_q36::{
    Challenge64,
    PartialNtt64Q36, CHALLENGE64_OP_BOUND,
    Q36_BITS, Q36_P, R64_D,
};

use crate::params::KestrelProfile;
use crate::tail::core_svp_bits_generic;


// =============================================================================
// 2. Core-SVP Security Calculator & Compact Tail Layout
// =============================================================================

/// Exact BKZ Core-SVP `(pq_bits, classical_bits)` for MSIS dimension `n_sis`, `log2_beta`, `log2_q`.
pub(crate) fn min_kappa_q36(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    for k in 4..=48 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q36_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            return k;
        }
    }
    48
}

/// Power-of-2 aligned block descriptor inside `S_next` (`offset` is a multiple of `size`).
#[derive(Clone, Copy, Debug)]
pub struct CompactPolyBlock {
    pub offset: usize,
    pub size: usize,
    pub log_size: usize,
}

impl CompactPolyBlock {
    fn new(offset: usize, size: usize) -> Self {
        debug_assert!(size.is_power_of_two() && offset.is_multiple_of(size));
        Self {
            offset,
            size,
            log_size: size.trailing_zeros() as usize,
        }
    }
}

/// Parameters for one compact 2-tier Kestrel stage over $(R_{64}, q_{36}, \F_{q_{36}^4})$.
///
/// Reshapes `in_polys` (power of 2, of which only the first `r_active` rows of `n_i` polys are active)
/// into `r_i × n_i`, commits rows with `a_tree` (rank `k1`), folds into `w_hat` (`n_i * 2` base-$2^8$
/// polys), decomposes `t_0..t_{r_active-1}` (base-$2^9$, `4` digits) and `Z_0..Z_{r_active-1}`
/// (`4 * 4 = 16` base-$2^9$ polys/row), and packs all blocks cleanly into power-of-2-aligned slots of
/// `S_next` (`out_polys`).
#[derive(Clone)]
pub struct CompactStageParams {
    pub in_polys: usize,
    pub r_i: usize,
    pub r_active: usize,
    pub n_i: usize,
    pub k1: usize,
    pub k2: usize,
    /// Power-of-2 row count chunks partitioning `0..r_active` (e.g. `[8]` for 8, `[4, 1]` for 5).
    pub row_chunks: Vec<(usize, usize)>, // (row_start, chunk_len = power of 2)
    /// Power-of-2 `k1` row chunks partitioning `0..k1` (e.g. `[16, 1]` for 17, `[16]` for 16).
    pub k1_chunks: Vec<(usize, usize)>, // (k_start, k_len = power of 2)
    pub w_block: CompactPolyBlock,
    /// One power-of-2 aligned block per `(row_chunk_idx, k1_chunk_idx)` storing `t_hat`.
    pub t_blocks: Vec<(usize, usize, CompactPolyBlock)>,
    /// One power-of-2 aligned block per `row_chunk_idx` storing `z_hat`.
    pub z_blocks: Vec<(usize, CompactPolyBlock)>,
    pub active_polys: usize,
    pub out_polys: usize,
    pub beta_in: u128,
    pub beta_next: u128,
    pub a_tree: Q36TreeAjtai,
    /// Commits `t_hat` packed tightly into `t_tree_polys` (rank `k2`), ordered by `(row_chunk, k1_chunk)`.
    pub b_tree: Q36TreeAjtai,
    pub t_tree_offsets: Vec<usize>,
}

/// Complete parameters for the Pure-$\KN(32, 32)$ 36-bit Compact Tail.
#[derive(Clone)]
pub struct CompactTailParams {
    pub ntt: Arc<PartialNtt64Q36>,
    /// Initial scalar length $N_0 = \texttt{in\_polys\_r64} \cdot 64$ (power of 2).
    pub n_scalars: usize,
    pub in_polys_r64: usize,
    /// Maximum allowed $|S_{b,a}|$ for each limb-bridge dot product (`< Q36_P / 2`).
    pub max_limb_dot: u128,
    /// Enforced $\ell_2$ norm bound $\beta_0$ on `W_0`.
    pub beta_0: u128,
    /// Two compact 2-tier stages (`R0`, `R1`) when `in_polys_r64 >= 2048` (or fewer for smaller `M`).
    pub stages: Vec<CompactStageParams>,
    /// Final 1-tier Tree-Ajtai leaf (`leaf_tree` commits `S_last` of length `leaf_in_polys`, folded `leaf_arity`-way).
    pub leaf_tree: Q36TreeAjtai,
    pub leaf_arity: usize,
    pub leaf_polys: usize,
    pub leaf_kappa: usize,
    pub leaf_beta: u128,
}

pub(crate) fn decompose_pow2_chunks(n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut rem = n;
    for bit in (0..16).rev() {
        let sz = 1usize << bit;
        if rem >= sz {
            out.push((start, sz));
            start += sz;
            rem -= sz;
        }
    }
    out
}

impl CompactTailParams {
    /// Setup the Pure-$\KN(32, 32)$ 36-bit Compact Tail for `n_scalars` (power of 2, `>= 4096`)
    /// with security matching `profile`.
    pub fn setup(
        seed: &[u8; 32],
        n_scalars: usize,
        profile: KestrelProfile,
        init_rms: f64,
    ) -> Self {
        assert!(n_scalars.is_power_of_two() && n_scalars >= 4096);
        let ntt = Arc::new(PartialNtt64Q36::new());
        let in_polys_r64 = n_scalars / R64_D;

        let (min_cl, min_pq) = match profile {
            KestrelProfile::Profile128 => (128.0, 116.0),
            KestrelProfile::Profile160 => (141.0, 128.0),
            KestrelProfile::Profile192 => (160.0, 145.0),
        };

        let beta_0 = ((n_scalars as f64).sqrt() * init_rms * 1.35).ceil() as u128;
        // Limb bridge bound: |S_{b,a}| <= 128 * sqrt(N_0) * beta_0 (plus generous slack for honest, still << Q36_P/2)
        let max_limb_dot = (128.0 * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        debug_assert!(
            max_limb_dot * KN_SOUNDNESS_FACTOR < (Q36_P as u128) / 2,
            "limb bridge would wrap mod Q36_P!"
        );

        let mut stages = Vec::new();
        let mut cur_in_polys = in_polys_r64;
        let mut cur_active_polys = in_polys_r64;
        let mut cur_rms = init_rms;
        let mut st_idx = 0usize;

        // Add compact 2-tier stages while `cur_active_polys > 1024` (for N_0 = 131,072 -> 2048p: runs R0 and R1!)
        while cur_active_polys > 1024 && st_idx < 3 {
            let r_i = 8usize.min(cur_in_polys / 16).max(4);
            let n_i = cur_in_polys / r_i;
            let r_active = cur_active_polys.div_ceil(n_i);
            let beta_in = (((cur_active_polys * R64_D) as f64).sqrt() * cur_rms * 1.35).ceil() as u128;

            // Folded witness RMS: W_0 + sum_{j=1}^{r_active-1} c_j * W_j, ||c_j||_2^2 = 72
            let rms_z = cur_rms * (1.0 + ((r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.35;
            let ext_a = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (KN_SOUNDNESS_FACTOR as f64) * beta_z;
            let k1 = min_kappa_q36(ext_a.log2(), min_cl, min_pq);

            let row_chunks = decompose_pow2_chunks(r_active);
            let k1_chunks = decompose_pow2_chunks(k1);

            // Collect all power-of-2 blocks and sort descending by size so every offset is naturally aligned!
            #[derive(Clone, Copy)]
            enum BlkKind {
                W,
                T(usize, usize),
                Z(usize),
            }
            let mut items: Vec<(usize, BlkKind)> = Vec::new();
            items.push((n_i * CT_ELL_W, BlkKind::W));
            for (rc_idx, &(_, r_len)) in row_chunks.iter().enumerate() {
                for (kc_idx, &(_, k_len)) in k1_chunks.iter().enumerate() {
                    items.push((r_len * k_len * CT_ELL_TH, BlkKind::T(rc_idx, kc_idx)));
                }
                items.push((r_len * 4 * CT_ELL_TH, BlkKind::Z(rc_idx)));
            }
            items.sort_by_key(|b| std::cmp::Reverse(b.0));

            let mut cursor = 0usize;
            let mut w_block = CompactPolyBlock::new(0, 1);
            let mut t_blocks = Vec::new();
            let mut z_blocks = Vec::new();
            for (sz, kind) in items {
                let blk = CompactPolyBlock::new(cursor, sz);
                cursor += sz;
                match kind {
                    BlkKind::W => w_block = blk,
                    BlkKind::T(rc, kc) => t_blocks.push((rc, kc, blk)),
                    BlkKind::Z(rc) => z_blocks.push((rc, blk)),
                }
            }
            let active_next = cursor;
            let out_polys = active_next.next_power_of_two();
            if active_next >= cur_active_polys {
                break;
            }

            // Compute exact RMS of S_next: w_hat in [-128,128] (rms 74), t_hat & z_hat in [-256,256] (rms 148)
            let nw = (n_i * CT_ELL_W) as f64;
            let ntz = (active_next - n_i * CT_ELL_W) as f64;
            let rms_w = 128.0 / 3.0f64.sqrt();
            let rms_tz = 256.0 / 3.0f64.sqrt();
            let rms_next = ((nw * rms_w * rms_w + ntz * rms_tz * rms_tz) / (active_next as f64)).sqrt();
            let beta_next = (((active_next * R64_D) as f64).sqrt() * rms_next * 1.35).ceil() as u128;

            // Size B_tree (`k2`) to bind `t_hat` (norm <= 2 * 5 * beta_t_hat)
            let t_total_polys: usize = t_blocks.iter().map(|(_, _, b)| b.size).sum();
            let beta_t_hat = ((t_total_polys * R64_D) as f64).sqrt() * rms_tz * 1.35;
            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * beta_t_hat;
            let k2 = min_kappa_q36(ext_b.log2(), min_cl, min_pq);

            // Pack t_blocks contiguously inside B_tree (`t_tree_polys = t_total_polys.next_power_of_two()`)
            let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
            let mut t_cur = 0usize;
            for (_, _, blk) in &t_blocks {
                debug_assert_eq!(t_cur % blk.size, 0);
                t_tree_offsets.push(t_cur);
                t_cur += blk.size;
            }
            let t_tree_polys = t_cur.next_power_of_two();

            let a_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 2,
                k1,
                n_i,
                32usize.min(n_i),
            );
            let b_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 2 + 1,
                k2,
                t_tree_polys,
                32usize.min(t_tree_polys),
            );

            stages.push(CompactStageParams {
                in_polys: cur_in_polys,
                r_i,
                r_active,
                n_i,
                k1,
                k2,
                row_chunks,
                k1_chunks,
                w_block,
                t_blocks,
                z_blocks,
                active_polys: active_next,
                out_polys,
                beta_in,
                beta_next,
                a_tree,
                b_tree,
                t_tree_offsets,
            });

            cur_in_polys = out_polys;
            cur_active_polys = active_next;
            cur_rms = rms_next;
            st_idx += 1;
        }

        // Final 1-tier Tree-Ajtai leaf on `cur_in_polys` (typically 1024 -> 4 × 256!)
        let leaf_arity = if cur_in_polys >= 512 { 4 } else if cur_in_polys >= 128 { 2 } else { 1 };
        let leaf_polys = cur_in_polys / leaf_arity;
        let rms_leaf = cur_rms * (1.0 + ((leaf_arity - 1) * Challenge64::L2_SQ) as f64).sqrt();
        let leaf_beta = (((leaf_polys * R64_D) as f64).sqrt() * rms_leaf * 1.45).ceil() as u128;
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (leaf_beta as f64);
        let leaf_kappa = min_kappa_q36(ext_leaf.log2(), min_cl, min_pq);
        let leaf_tree = Q36TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC36F_0000,
            leaf_kappa,
            cur_in_polys,
            32usize.min(leaf_polys),
        );

        Self {
            ntt,
            n_scalars,
            in_polys_r64,
            max_limb_dot,
            beta_0,
            stages,
            leaf_tree,
            leaf_arity,
            leaf_polys,
            leaf_kappa,
            leaf_beta,
        }
    }

    /// Minimum `(pq_bits, classical_bits)` Core-SVP security across ALL MSIS instances in the compact tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for st in &self.stages {
            let rms_in = (st.beta_in as f64) / (((st.in_polys.min(self.in_polys_r64) * R64_D) as f64).sqrt() * 1.35);
            let rms_z = rms_in * (1.0 + ((st.r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((st.n_i * R64_D) as f64).sqrt() * rms_z * 1.35;
            let ext_a = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (KN_SOUNDNESS_FACTOR as f64) * beta_z;
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * (st.beta_next as f64);
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (self.leaf_beta as f64);
        let (pq_l, cl_l) = core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q36_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}

