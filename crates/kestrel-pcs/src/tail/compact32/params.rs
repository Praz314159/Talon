//! `Compact32TailParams`, `Compact32StageParams`, `WSubBlock`, and strict Core-SVP sizing.

use super::tree::*;
use super::{C32_ELL_TH, C32_ELL_W};
use std::sync::Arc;

use talon_math::projections::bin1::BIN1_EXTRACTION_FACTOR;
use talon_math::ring::r64_q32::{PartialNtt64Q32, Q32_BITS, Q32_P};
use talon_math::ring::r64_q36::{CHALLENGE64_OP_BOUND_F64, Challenge64, R64_D};

use crate::params::KestrelProfile;
use crate::tail::compact36::CompactPolyBlock;
use crate::tail::core_svp_bits_generic;

// =============================================================================
// 2. Layout & Parameters for Compact32 (Flat MSIS + Bin1_256 + Balanced 4-Row Leaf)
// =============================================================================

pub(crate) fn min_kappa_q32(log2_beta: f64, min_cl: f64, min_pq: f64) -> Option<usize> {
    if !log2_beta.is_finite() || log2_beta >= Q32_BITS as f64 {
        return None;
    }
    for k in 4..=64 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q32_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            return Some(k);
        }
    }
    None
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

/// One power-of-2 sub-block inside `S_next` belonging to `w_hat` (`col_start..col_start+col_len`),
/// so even on the balanced 4-row final stage `w_hat` can split cleanly across rows!
#[derive(Clone, Copy, Debug)]
pub struct WSubBlock {
    pub col_start: usize,
    pub col_len: usize,        // power of 2
    pub blk: CompactPolyBlock, // size = col_len * C32_ELL_W
}

#[derive(Clone)]
pub struct Compact32StageParams {
    pub in_polys: usize,
    pub r_i: usize,
    pub r_active: usize,
    pub n_i: usize,
    pub k1: usize,
    pub k2: usize,
    pub k_z: usize,
    pub row_chunks: Vec<(usize, usize)>,
    pub k1_chunks: Vec<(usize, usize)>,
    pub w_blocks: Vec<WSubBlock>,
    pub t_blocks: Vec<(usize, usize, CompactPolyBlock)>,
    pub z_blocks: Vec<(usize, CompactPolyBlock)>,
    pub active_polys: usize,
    pub out_polys: usize,
    /// When this stage feeds `1T-LEAF`, its blocks are balanced across `leaf_arity` rows
    /// of stride `out_polys / leaf_arity`, so only `max_row_fill` columns per row are nonzero!
    pub max_row_fill: usize,
    pub beta_in: u128,
    /// Enforced $\ell_2$ bound on reconstructed `w_folded = G_w(w_hat)` certified via `y_w`.
    pub beta_w: u128,
    pub beta_next: u128,
    pub a_tree: Q32TreeAjtai,
    pub b_tree: Q32TreeAjtai,
    /// Pre-challenge commitment matrix binding `z_hat` strictly before `fold_c` (CRIT-1).
    pub b_z_tree: Q32TreeAjtai,
    pub t_tree_offsets: Vec<usize>,
    pub z_tree_offsets: Vec<usize>,
}

#[derive(Clone)]
pub struct Compact32TailParams {
    pub ntt: Arc<PartialNtt64Q32>,
    pub n_scalars: usize,
    pub in_polys_r64: usize,
    /// Limb bit-width (`4` for `n_scalars > 262_144` -> 32 limbs in `[-8, 8]`; `5` for `<= 262_144` -> 26 limbs in `[-16, 16]`).
    pub limb_bits: u32,
    pub limbs_per_coord: usize,
    pub max_limb_dot: u128,
    pub beta_0: u128,
    pub stages: Vec<Compact32StageParams>,
    /// Flat unstructured Ajtai matrix committing each of the `leaf_arity` chunks (`leaf_stride_polys` width).
    pub leaf_mat: Q32TreeAjtai,
    pub leaf_arity: usize,
    /// Power-of-2 chunk stride (`cur_in_polys / leaf_arity`, e.g. `256`).
    pub leaf_stride_polys: usize,
    /// Active nonzero polynomials per chunk (`<= leaf_stride_polys`), serialized in proof.
    pub leaf_active_polys: usize,
    pub leaf_kappa: usize,
    pub leaf_beta: u128,
}

impl Compact32TailParams {
    pub fn setup(
        seed: &[u8; 32],
        n_scalars: usize,
        profile: KestrelProfile,
        init_rms: f64,
    ) -> Self {
        assert!(n_scalars.is_power_of_two() && n_scalars >= 4096);
        let ntt = Arc::new(PartialNtt64Q32::new());
        let in_polys_r64 = n_scalars / R64_D;

        let (min_cl, min_pq) = match profile {
            KestrelProfile::Profile128 => (128.0, 116.0),
            KestrelProfile::Profile160 => (141.0, 128.0),
            KestrelProfile::Profile192 => (160.0, 145.0),
        };

        let beta_0 = ((n_scalars as f64).sqrt() * init_rms * 1.25).ceil() as u128;
        let (limb_bits, limbs_per_coord, max_limb_dig) = if n_scalars > 262_144 {
            (4u32, 16usize, 8.0f64)
        } else {
            (5u32, 13usize, 16.0f64)
        };
        let max_limb_dot =
            (max_limb_dig * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        assert!(
            ((max_limb_dot as f64) * BIN1_EXTRACTION_FACTOR) < (Q32_P as f64) / 2.0,
            "compact32 limb bridge would wrap mod Q32_P!"
        );

        let mut stages = Vec::new();
        let mut cur_in_polys = in_polys_r64;
        let mut cur_active_polys = in_polys_r64;
        let mut cur_rms = init_rms;
        let mut st_idx = 0usize;

        while cur_active_polys > 832 && st_idx < 3 {
            let r_i = if cur_in_polys >= 4096 {
                16usize
            } else {
                8usize.min(cur_in_polys / 16).max(4)
            };
            let n_i = cur_in_polys / r_i;
            let r_active = cur_active_polys.div_ceil(n_i);
            let beta_in =
                (((cur_active_polys * R64_D) as f64).sqrt() * cur_rms * 1.25).ceil() as u128;

            let rms_z = cur_rms * (1.0 + ((r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_w_f = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.25;
            let beta_w = beta_w_f.ceil() as u128;
            // Strict MSIS extraction on A_i: 8 * op * ef_w * beta_w (certified directly via y_w!)
            let ext_a = 8.0 * CHALLENGE64_OP_BOUND_F64 * BIN1_EXTRACTION_FACTOR * (beta_w as f64);
            let k1 = min_kappa_q32(ext_a.log2(), min_cl, min_pq)
                .expect("compact32: infeasible k1 for profile Core-SVP");

            let row_chunks = decompose_pow2_chunks(r_active);
            let k1_chunks = decompose_pow2_chunks(k1);

            let t_total_polys: usize = r_active * k1 * C32_ELL_TH;
            let z_total_polys: usize = r_active * 4 * C32_ELL_TH;
            let w_total_polys: usize = n_i * C32_ELL_W;
            let active_next = t_total_polys + z_total_polys + w_total_polys;
            if active_next >= cur_active_polys {
                break;
            }
            let out_polys = active_next.next_power_of_two();
            let feeds_leaf = active_next <= 832 || st_idx + 1 == 3;

            #[derive(Clone, Copy)]
            enum BlkItem {
                W(usize, usize),
                T(usize, usize),
                Z(usize),
            }

            let mut w_blocks = Vec::new();
            let mut t_blocks = Vec::new();
            let mut z_blocks = Vec::new();
            let max_row_fill: usize;

            let (final_row_chunks, did_break) = if feeds_leaf && out_polys >= 512 {
                let n_rows = 4usize;
                let row_stride = out_polys / n_rows;
                let max_blk = row_stride / 2;
                let mut items: Vec<(usize, BlkItem)> = Vec::new();
                let piece_w_sz = w_total_polys.min(max_blk);
                let piece_cols = piece_w_sz / C32_ELL_W;
                let mut col_c = 0usize;
                while col_c < n_i {
                    items.push((piece_w_sz, BlkItem::W(col_c, piece_cols)));
                    col_c += piece_cols;
                }
                let max_k_len = k1_chunks.iter().map(|&(_, kl)| kl).max().unwrap_or(1);
                let max_rl_cap = (row_stride / (max_k_len * C32_ELL_TH)).max(1);
                let mut split_row_chunks = Vec::new();
                for &(rs, rl) in &row_chunks {
                    let step = rl.min(max_rl_cap);
                    let mut c = rs;
                    while c < rs + rl {
                        split_row_chunks.push((c, step));
                        c += step;
                    }
                }
                for (rc_idx, &(_, r_len)) in split_row_chunks.iter().enumerate() {
                    for (kc_idx, &(_, k_len)) in k1_chunks.iter().enumerate() {
                        items.push((r_len * k_len * C32_ELL_TH, BlkItem::T(rc_idx, kc_idx)));
                    }
                    items.push((r_len * 4 * C32_ELL_TH, BlkItem::Z(rc_idx)));
                }
                items.sort_by_key(|b| std::cmp::Reverse(b.0));

                let mut row_fills = [0usize; 4];
                for (sz, kind) in items {
                    let best_r = (0..n_rows).min_by_key(|&r| row_fills[r]).unwrap();
                    debug_assert_eq!(row_fills[best_r] % sz, 0);
                    let off = best_r * row_stride + row_fills[best_r];
                    row_fills[best_r] += sz;
                    let blk = CompactPolyBlock {
                        offset: off,
                        size: sz,
                        log_size: sz.trailing_zeros() as usize,
                    };
                    match kind {
                        BlkItem::W(cs, cl) => w_blocks.push(WSubBlock {
                            col_start: cs,
                            col_len: cl,
                            blk,
                        }),
                        BlkItem::T(rc, kc) => t_blocks.push((rc, kc, blk)),
                        BlkItem::Z(rc) => z_blocks.push((rc, blk)),
                    }
                }
                max_row_fill = *row_fills.iter().max().unwrap();
                assert!(
                    max_row_fill <= row_stride,
                    "compact32: balanced 4-row packing overflowed row_stride"
                );
                (split_row_chunks, true)
            } else {
                let mut items: Vec<(usize, BlkItem)> = Vec::new();
                items.push((w_total_polys, BlkItem::W(0, n_i)));
                for (rc_idx, &(_, r_len)) in row_chunks.iter().enumerate() {
                    for (kc_idx, &(_, k_len)) in k1_chunks.iter().enumerate() {
                        items.push((r_len * k_len * C32_ELL_TH, BlkItem::T(rc_idx, kc_idx)));
                    }
                    items.push((r_len * 4 * C32_ELL_TH, BlkItem::Z(rc_idx)));
                }
                items.sort_by_key(|b| std::cmp::Reverse(b.0));

                let mut cursor = 0usize;
                for (sz, kind) in items {
                    debug_assert_eq!(cursor % sz, 0);
                    let blk = CompactPolyBlock {
                        offset: cursor,
                        size: sz,
                        log_size: sz.trailing_zeros() as usize,
                    };
                    cursor += sz;
                    match kind {
                        BlkItem::W(cs, cl) => w_blocks.push(WSubBlock {
                            col_start: cs,
                            col_len: cl,
                            blk,
                        }),
                        BlkItem::T(rc, kc) => t_blocks.push((rc, kc, blk)),
                        BlkItem::Z(rc) => z_blocks.push((rc, blk)),
                    }
                }
                max_row_fill = cursor;
                (row_chunks, false)
            };

            // Pack t_blocks contiguously inside b_tree (sorted descending by block size)
            t_blocks.sort_by_key(|b| std::cmp::Reverse(b.2.size));
            let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
            let mut t_cur = 0usize;
            for (_, _, blk) in &t_blocks {
                debug_assert_eq!(t_cur % blk.size, 0);
                t_tree_offsets.push(t_cur);
                t_cur += blk.size;
            }
            let t_tree_polys = t_cur.next_power_of_two();

            // Pack z_blocks contiguously inside b_z_tree (sorted descending by block size)
            z_blocks.sort_by_key(|b| std::cmp::Reverse(b.1.size));
            let mut z_tree_offsets = Vec::with_capacity(z_blocks.len());
            let mut z_cur = 0usize;
            for (_, blk) in &z_blocks {
                debug_assert_eq!(z_cur % blk.size, 0);
                z_tree_offsets.push(z_cur);
                z_cur += blk.size;
            }
            let z_tree_polys = z_cur.next_power_of_two();

            let rms_next = 128.0 / 3.0f64.sqrt();
            let beta_next =
                (((active_next * R64_D) as f64).sqrt() * rms_next * 1.25).ceil() as u128;
            // Unconditional Lemma 4.4 no-wrap check on G_w(w_hat) mod Q32_P!
            let gw_op = (1.0 + 256.0 * 256.0f64).sqrt();
            assert!(
                gw_op * BIN1_EXTRACTION_FACTOR * (beta_next as f64) < (Q32_P as f64) / 2.0,
                "compact32 stage {st_idx}: G_w(w_hat) could wrap mod Q32_P!"
            );
            // Strictly size b_tree (k2) and b_z_tree (k_z) on verifier-enforced `2 * ef * beta_next`!
            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * (beta_next as f64);
            let k2 = min_kappa_q32(ext_b.log2(), min_cl, min_pq)
                .expect("compact32: infeasible k2 for profile Core-SVP");
            let k_z = k2;

            let a_tree = Q32TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC32A_0000 + (st_idx as u64) * 3,
                k1,
                n_i,
            );
            let b_tree = Q32TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC32A_0000 + (st_idx as u64) * 3 + 1,
                k2,
                t_tree_polys,
            );
            let b_z_tree = Q32TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC32A_0000 + (st_idx as u64) * 3 + 2,
                k_z,
                z_tree_polys,
            );

            stages.push(Compact32StageParams {
                in_polys: cur_in_polys,
                r_i,
                r_active,
                n_i,
                k1,
                k2,
                k_z,
                row_chunks: final_row_chunks,
                k1_chunks,
                w_blocks,
                t_blocks,
                z_blocks,
                active_polys: active_next,
                out_polys,
                max_row_fill,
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
            if did_break {
                break;
            }
        }

        // Final 1-tier Flat Unstructured Leaf (`leaf_arity` chunks committed under flat `leaf_mat`)
        let leaf_arity = if cur_in_polys >= 512 {
            4
        } else if cur_in_polys >= 128 {
            2
        } else {
            1
        };
        let leaf_stride_polys = cur_in_polys / leaf_arity;
        let leaf_active_polys = stages
            .last()
            .map(|s| s.max_row_fill.min(leaf_stride_polys))
            .unwrap_or(leaf_stride_polys);
        let rms_leaf = cur_rms * (1.0 + ((leaf_arity - 1) * Challenge64::L2_SQ) as f64).sqrt();
        let leaf_beta =
            (((leaf_active_polys * R64_D) as f64).sqrt() * rms_leaf * 1.35).ceil() as u128;
        let ext_leaf = 8.0 * CHALLENGE64_OP_BOUND_F64 * (leaf_beta as f64);
        let leaf_kappa = min_kappa_q32(ext_leaf.log2(), min_cl, min_pq)
            .expect("compact32: infeasible leaf_kappa for profile Core-SVP");
        let leaf_mat = Q32TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC32F_0000,
            leaf_kappa,
            leaf_stride_polys,
        );

        Self {
            ntt,
            n_scalars,
            in_polys_r64,
            limb_bits,
            limbs_per_coord,
            max_limb_dot,
            beta_0,
            stages,
            leaf_mat,
            leaf_arity,
            leaf_stride_polys,
            leaf_active_polys,
            leaf_kappa,
            leaf_beta,
        }
    }

    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for st in &self.stages {
            let ext_a =
                8.0 * CHALLENGE64_OP_BOUND_F64 * BIN1_EXTRACTION_FACTOR * (st.beta_w as f64);
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * (st.beta_next as f64);
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);

            let (pq_z, cl_z) = core_svp_bits_generic(st.k_z * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_z);
            min_cl = min_cl.min(cl_z);
        }
        let ext_leaf = 8.0 * CHALLENGE64_OP_BOUND_F64 * (self.leaf_beta as f64);
        let (pq_l, cl_l) =
            core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q32_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}
