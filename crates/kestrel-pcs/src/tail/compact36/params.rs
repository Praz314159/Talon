//! `CompactTailParams`, `CompactStageParams`, `CompactPolyBlock`, and strict Core-SVP sizing.

use super::tree::*;
use super::{CT_ELL_TH, CT_ELL_W};
use std::sync::Arc;

use talon_math::projections::kane_nelson::KN_SOUNDNESS_FACTOR;
use talon_math::ring::r64_q36::{
    Challenge64, PartialNtt64Q36, CHALLENGE64_OP_BOUND, Q36_BITS, Q36_P, R64_D,
};

use crate::params::KestrelProfile;
use crate::tail::core_svp_bits_generic;

// =============================================================================
// 2. Core-SVP Security Calculator & Compact36 Tail Layout
// =============================================================================

pub(crate) fn min_kappa_q36(log2_beta: f64, min_cl: f64, min_pq: f64) -> Option<usize> {
    if !log2_beta.is_finite() || log2_beta >= Q36_BITS as f64 {
        return None;
    }
    for k in 4..=64 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q36_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            return Some(k);
        }
    }
    None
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
#[derive(Clone)]
pub struct CompactStageParams {
    pub in_polys: usize,
    pub r_i: usize,
    pub r_active: usize,
    pub n_i: usize,
    pub k1: usize,
    pub k2: usize,
    pub k_z: usize,
    pub row_chunks: Vec<(usize, usize)>,
    pub k1_chunks: Vec<(usize, usize)>,
    pub w_block: CompactPolyBlock,
    pub t_blocks: Vec<(usize, usize, CompactPolyBlock)>,
    pub z_blocks: Vec<(usize, CompactPolyBlock)>,
    pub active_polys: usize,
    pub out_polys: usize,
    pub beta_in: u128,
    /// Enforced $\ell_2$ bound on reconstructed `w_folded = G_w(w_hat)` certified via `Kn32x32` `y_w`.
    pub beta_w: u128,
    pub beta_next: u128,
    pub a_tree: Q36TreeAjtai,
    pub b_tree: Q36TreeAjtai,
    /// Pre-challenge commitment matrix binding `z_hat` strictly before `fold_c` (CRIT-1).
    pub b_z_tree: Q36TreeAjtai,
    pub t_tree_offsets: Vec<usize>,
    pub z_tree_offsets: Vec<usize>,
}

/// Complete parameters for the Pure-$\KN(32, 32)$ 36-bit Flat Compact Tail.
#[derive(Clone)]
pub struct CompactTailParams {
    pub ntt: Arc<PartialNtt64Q36>,
    pub n_scalars: usize,
    pub in_polys_r64: usize,
    pub max_limb_dot: u128,
    pub beta_0: u128,
    pub stages: Vec<CompactStageParams>,
    /// Flat unstructured Ajtai matrix committing each of the `leaf_arity` chunks (`leaf_polys` width).
    pub leaf_mat: Q36TreeAjtai,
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
        let max_limb_dot = (128.0 * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        assert!(
            max_limb_dot.checked_mul(KN_SOUNDNESS_FACTOR).is_some_and(|v| v < (Q36_P as u128) / 2),
            "compact36 limb bridge would wrap mod Q36_P!"
        );

        let mut stages = Vec::new();
        let mut cur_in_polys = in_polys_r64;
        let mut cur_active_polys = in_polys_r64;
        let mut cur_rms = init_rms;
        let mut st_idx = 0usize;

        while cur_active_polys > 1024 && st_idx < 3 {
            let r_i = 8usize.min(cur_in_polys / 16).max(4);
            let n_i = cur_in_polys / r_i;
            let r_active = cur_active_polys.div_ceil(n_i);
            let beta_in =
                (((cur_active_polys * R64_D) as f64).sqrt() * cur_rms * 1.35).ceil() as u128;

            let rms_z = cur_rms * (1.0 + ((r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_w = (((n_i * R64_D) as f64).sqrt() * rms_z * 1.35).ceil() as u128;
            let ext_a = 8.0
                * (CHALLENGE64_OP_BOUND as f64)
                * (KN_SOUNDNESS_FACTOR as f64)
                * (beta_w as f64);
            let k1 = min_kappa_q36(ext_a.log2(), min_cl, min_pq)
                .expect("compact36: infeasible k1 for profile Core-SVP");

            let row_chunks = decompose_pow2_chunks(r_active);
            let k1_chunks = decompose_pow2_chunks(k1);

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

            let nw = (n_i * CT_ELL_W) as f64;
            let ntz = (active_next - n_i * CT_ELL_W) as f64;
            let rms_w = 128.0 / 3.0f64.sqrt();
            let rms_tz = 256.0 / 3.0f64.sqrt();
            let rms_next =
                ((nw * rms_w * rms_w + ntz * rms_tz * rms_tz) / (active_next as f64)).sqrt();
            let beta_next =
                (((active_next * R64_D) as f64).sqrt() * rms_next * 1.35).ceil() as u128;

            // Unconditional Lemma 4.4 no-wrap check on G_w(w_hat) mod Q36_P!
            let gw_op = (1.0 + 256.0 * 256.0f64).sqrt();
            assert!(
                gw_op * (KN_SOUNDNESS_FACTOR as f64) * (beta_next as f64) < (Q36_P as f64) / 2.0,
                "compact36 stage {st_idx}: G_w(w_hat) could wrap mod Q36_P!"
            );

            // Strictly size b_tree (k2) and b_z_tree (k_z) on verifier-enforced `2 * KN_SOUNDNESS_FACTOR * beta_next`!
            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * (beta_next as f64);
            let k2 = min_kappa_q36(ext_b.log2(), min_cl, min_pq)
                .expect("compact36: infeasible k2 for profile Core-SVP");
            let k_z = k2;

            t_blocks.sort_by_key(|b| std::cmp::Reverse(b.2.size));
            let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
            let mut t_cur = 0usize;
            for (_, _, blk) in &t_blocks {
                debug_assert_eq!(t_cur % blk.size, 0);
                t_tree_offsets.push(t_cur);
                t_cur += blk.size;
            }
            let t_tree_polys = t_cur.next_power_of_two();

            z_blocks.sort_by_key(|b| std::cmp::Reverse(b.1.size));
            let mut z_tree_offsets = Vec::with_capacity(z_blocks.len());
            let mut z_cur = 0usize;
            for (_, blk) in &z_blocks {
                debug_assert_eq!(z_cur % blk.size, 0);
                z_tree_offsets.push(z_cur);
                z_cur += blk.size;
            }
            let z_tree_polys = z_cur.next_power_of_two();

            let a_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 3,
                k1,
                n_i,
            );
            let b_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 3 + 1,
                k2,
                t_tree_polys,
            );
            let b_z_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 3 + 2,
                k_z,
                z_tree_polys,
            );

            stages.push(CompactStageParams {
                in_polys: cur_in_polys,
                r_i,
                r_active,
                n_i,
                k1,
                k2,
                k_z,
                row_chunks,
                k1_chunks,
                w_block,
                t_blocks,
                z_blocks,
                active_polys: active_next,
                out_polys,
                beta_in,
                beta_w,
                beta_next,
                a_tree,
                b_tree,
                b_z_tree,
                t_tree_offsets,
                z_tree_offsets,
            });

            cur_in_polys = out_polys;
            cur_active_polys = active_next;
            cur_rms = rms_next;
            st_idx += 1;
        }

        let leaf_arity = if cur_in_polys >= 512 {
            4
        } else if cur_in_polys >= 128 {
            2
        } else {
            1
        };
        let leaf_polys = cur_in_polys / leaf_arity;
        let rms_leaf = cur_rms * (1.0 + ((leaf_arity - 1) * Challenge64::L2_SQ) as f64).sqrt();
        let leaf_beta = (((leaf_polys * R64_D) as f64).sqrt() * rms_leaf * 1.45).ceil() as u128;
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (leaf_beta as f64);
        let leaf_kappa = min_kappa_q36(ext_leaf.log2(), min_cl, min_pq)
            .expect("compact36: infeasible leaf_kappa for profile Core-SVP");
        let leaf_mat = Q36TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC36F_0000,
            leaf_kappa,
            leaf_polys,
        );

        Self {
            ntt,
            n_scalars,
            in_polys_r64,
            max_limb_dot,
            beta_0,
            stages,
            leaf_mat,
            leaf_arity,
            leaf_polys,
            leaf_kappa,
            leaf_beta,
        }
    }

    /// Minimum `(pq_bits, classical_bits)` Core-SVP security across ALL flat MSIS instances in the compact36 tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for st in &self.stages {
            let ext_a = 8.0
                * (CHALLENGE64_OP_BOUND as f64)
                * (KN_SOUNDNESS_FACTOR as f64)
                * (st.beta_w as f64);
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * (st.beta_next as f64);
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);

            let (pq_z, cl_z) = core_svp_bits_generic(st.k_z * R64_D, ext_b.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_z);
            min_cl = min_cl.min(cl_z);
        }
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (self.leaf_beta as f64);
        let (pq_l, cl_l) =
            core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q36_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}
