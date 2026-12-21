//! Per-stage prover & verifier helpers for `TailMode::Compact36`.

use super::params::*;
use super::tree::*;
use super::{CT_ELL_TH, CT_ELL_W, CT_LOG_ELL_TH, CT_LOG_ELL_W};

use talon_math::config::{num_threads, par_for_chunks_mut, par_map_range};
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64_P};
use talon_math::projections::kane_nelson::Kn32x32;
use talon_math::ring::r64_q36::{
    build_eq_table_q36_lsb, eval_eq_q36_lsb,
    gadget_decompose_q36_b9, mul_poly_q36_ext4_by_coeff, negacyclic_adjoint_poly_q36, q36_mul, Challenge64, Q36Ext4, Q36Ext4Acc, R64_D, R64_LOG_D,
};
use talon_math::transcript::Transcript;

use crate::gadget::gadget_decompose_q64_b8;


// =============================================================================
// 4. Stage Helpers (Commit, Fold, Decompose, Bridge Linear Vector & Verifier MLE)
// =============================================================================

/// Commit all `r_active` rows of `w` under `st.a_tree`, decompose `t_0..t_{r_active-1}` into
/// base-$2^9$ digits (`t_hat` packed by `(row_chunk, k1_chunk)`), and commit `t_hat` under `st.b_tree`.
pub(crate) fn commit_compact_stage_t(st: &CompactStageParams, w: &[i64]) -> (Q36SisNode, Vec<[i64; R64_D]>) {
    let row_scalars = st.n_i * R64_D;
    let t_nodes: Vec<Q36SisNode> = if st.r_active >= 4 && num_threads() > 1 {
        par_map_range(st.r_active, |row| {
            let lo = row * row_scalars;
            let hi = (lo + row_scalars).min(w.len());
            if lo >= w.len() {
                Q36SisNode::zero(st.k1)
            } else {
                st.a_tree.commit_i64(&w[lo..hi])
            }
        })
    } else {
        (0..st.r_active)
            .map(|row| {
                let lo = row * row_scalars;
                let hi = (lo + row_scalars).min(w.len());
                if lo >= w.len() {
                    Q36SisNode::zero(st.k1)
                } else {
                    st.a_tree.commit_i64(&w[lo..hi])
                }
            })
            .collect()
    };

    // Pack decomposed base-2^9 digits in the EXACT order of `st.t_blocks` so both `S_next` and `b_tree`
    // share the identical layout!
    let t_total_polys: usize = st.t_blocks.iter().map(|(_, _, b)| b.size).sum();
    let mut t_hat = vec![[0i64; R64_D]; t_total_polys];
    let mut b_buf = vec![0i64; st.b_tree.n_polys * R64_D];

    for (blk_idx, &(rc_idx, kc_idx, blk)) in st.t_blocks.iter().enumerate() {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let (k_start, k_len) = st.k1_chunks[kc_idx];
        let tree_off = st.t_tree_offsets[blk_idx];
        // Layout inside block (LSB -> MSB): [coef: 6b | dig: 2b | k_rel: log(k_len) | r_rel: log(r_len)]
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for k_rel in 0..k_len {
                let k_row = k_start + k_rel;
                let poly = &t_nodes[row].polys[k_row];
                let mut d_polys = [[0i64; R64_D]; CT_ELL_TH];
                for c in 0..R64_D {
                    let mut digs = [0i64; CT_ELL_TH];
                    gadget_decompose_q36_b9(poly[c], &mut digs);
                    for d in 0..CT_ELL_TH {
                        d_polys[d][c] = digs[d];
                    }
                }
                for d in 0..CT_ELL_TH {
                    let p_rel = ((r_rel * k_len + k_rel) * CT_ELL_TH) + d;
                    let p_tree = tree_off + p_rel;
                    t_hat[p_tree] = d_polys[d];
                    b_buf[p_tree * R64_D..(p_tree + 1) * R64_D].copy_from_slice(&d_polys[d]);
                }
            }
        }
        debug_assert_eq!(blk.size, r_len * k_len * CT_ELL_TH);
    }

    let u_t = st.b_tree.commit_i64(&b_buf);
    (u_t, t_hat)
}

/// Compute `Z_i(X) = sum_{j=0}^{n_i-1} eq(r_col)_j * s_{i,j}(X)` in $\F_{q_{36}^4}[X]/(X^{64}+1)$
/// for `i in 0..r_active`.
pub(crate) fn compute_stage_zs_q36(
    w: &[i64],
    n_i: usize,
    r_active: usize,
    r_col: &[Q36Ext4],
) -> Vec<[Q36Ext4; R64_D]> {
    let eq_col = build_eq_table_q36_lsb(r_col);
    debug_assert_eq!(eq_col.len(), n_i);
    let row_scalars = n_i * R64_D;
    let calc_row = |row: usize| -> [Q36Ext4; R64_D] {
        let mut acc = [Q36Ext4Acc::default(); R64_D];
        let r_base = row * row_scalars;
        if r_base < w.len() {
            let max_j = ((w.len() - r_base) / R64_D).min(n_i);
            for j in 0..max_j {
                let eqv = eq_col[j];
                let p_off = r_base + j * R64_D;
                for c in 0..R64_D {
                    acc[c].add_scaled_i64(eqv, w[p_off + c]);
                }
            }
        }
        std::array::from_fn(|c| acc[c].finish())
    };
    if r_active >= 4 && num_threads() > 1 {
        par_map_range(r_active, calc_row)
    } else {
        (0..r_active).map(calc_row).collect()
    }
}

/// Fold `w_fold = s_0 + sum_{j=1}^{r_active-1} c_{j-1} * s_j` over $\Z$ and decompose into `CT_ELL_W = 2`
/// base-$2^8$ digits (`layout: [coef: 6b | dig: 1b | col: log(n_i)]`).
pub(crate) fn fold_and_decompose_w_q36(
    w: &[i64],
    n_i: usize,
    r_active: usize,
    cs: &[Challenge64],
) -> Vec<i64> {
    debug_assert_eq!(cs.len(), r_active.saturating_sub(1));
    let row_scalars = n_i * R64_D;
    let mut out = vec![0i64; n_i * CT_ELL_W * R64_D];

    let process_col = |j: usize, dst: &mut [i64]| {
        let mut folded = [0i64; R64_D];
        if j * R64_D + R64_D <= w.len() {
            folded.copy_from_slice(&w[j * R64_D..(j + 1) * R64_D]);
        }
        for row in 1..r_active {
            let off = row * row_scalars + j * R64_D;
            if off + R64_D <= w.len() {
                cs[row - 1].mac_i64(&mut folded, &w[off..off + R64_D]);
            }
        }
        // Decompose into 2 balanced base-2^8 digits in [-128, 128] (covers |v| <= 32768)
        for c in 0..R64_D {
            let mut rem = folded[c];
            let mut d0 = rem & 255;
            if d0 >= 128 {
                d0 -= 256;
            }
            rem = (rem - d0) >> 8;
            dst[c] = d0;
            dst[R64_D + c] = rem;
        }
    };

    if n_i >= 32 && num_threads() > 1 {
        par_for_chunks_mut(&mut out, CT_ELL_W * R64_D, process_col);
    } else {
        for j in 0..n_i {
            process_col(j, &mut out[j * CT_ELL_W * R64_D..(j + 1) * CT_ELL_W * R64_D]);
        }
    }
    out
}

/// Evaluate base-$2^9$ gadget point $\sum_{d=0}^3 512^d \cdot \eq(\bm r_{\mathrm{dig}})_d$ in $\F_{q_{36}^4}$.
#[inline]
pub(crate) fn gadget_b9_point_q36(r_dig: &[Q36Ext4]) -> Q36Ext4 {
    debug_assert_eq!(r_dig.len(), CT_LOG_ELL_TH);
    let eq = build_eq_table_q36_lsb(r_dig);
    let mut acc = Q36Ext4::ZERO;
    let mut pw = 1u64;
    for d in 0..CT_ELL_TH {
        acc = acc.add(eq[d].scale(pw));
        pw = q36_mul(pw, 512);
    }
    acc
}

/// Evaluate base-$2^8$ gadget point $(1 - r_d) + 256 \cdot r_d$ in $\F_{q_{36}^4}$.
#[inline]
pub(crate) fn gadget_b8_point_q36(r_dig: Q36Ext4) -> Q36Ext4 {
    Q36Ext4::ONE.sub(r_dig).add(r_dig.scale(256))
}

/// Evaluate $\eq(\bm r_{\mathrm{hi}}, \text{block\_idx})$ for a power-of-2 aligned `CompactPolyBlock`.
#[inline]
pub(crate) fn block_prefix_eq(blk: CompactPolyBlock, r_poly: &[Q36Ext4]) -> Q36Ext4 {
    let shift = blk.log_size;
    let prefix = blk.offset >> shift;
    let mut acc = Q36Ext4::ONE;
    for bit in 0..(r_poly.len() - shift) {
        let ri = r_poly[shift + bit];
        if ((prefix >> bit) & 1) == 1 {
            acc = acc.mul(ri);
        } else {
            acc = acc.mul(Q36Ext4::ONE.sub(ri));
        }
    }
    acc
}

/// Build the full bridge linear vector `L` of length `st.out_polys * 64` in $\F_{q_{36}^4}$ combining:
/// 1. `B(t_hat) == u_t` (`alpha_b`),
/// 2. `gamma * (A(w_fold) - sum c_i t_i == 0)` (`alpha_a`),
/// 3. `gamma^2 * (sum eq(r_col) w_fold - sum c_i Z_i == 0)` (`alpha_z`),
/// 4. `gamma^3 * (sum eq(r_row) Z_i(r_coef) == v_cur)`,
/// 5. `gamma^4 * (Pi_next(S_next) == y_next)` (`eta_next`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_compact_bridge_linear_vec(
    st: &CompactStageParams,
    cs: &[Challenge64],
    cur_r: &[Q36Ext4],
    alpha_b: &[Q36Ext4],
    alpha_a: &[Q36Ext4],
    alpha_z: &[Q36Ext4],
    kn_next: &Kn32x32,
    eta_next: &[Q36Ext4],
    gamma: Q36Ext4,
) -> Vec<Q36Ext4> {
    let n_scalars = st.out_polys * R64_D;
    let mut l_vec = vec![Q36Ext4::ZERO; n_scalars];
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let log_n = st.n_i.trailing_zeros() as usize;
    let log_r = st.r_i.trailing_zeros() as usize;
    let r_coef = &cur_r[..R64_LOG_D];
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
    let r_row = &cur_r[R64_LOG_D + log_n..R64_LOG_D + log_n + log_r];
    let eq_coef = build_eq_table_q36_lsb(r_coef);
    let eq_col = build_eq_table_q36_lsb(r_col);
    let eq_row = build_eq_table_q36_lsb(r_row);

    // 1. Term B(t_hat) == u_t
    let b_trans = st.b_tree.expand_transpose_q36(alpha_b);
    for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
        let src_off = st.t_tree_offsets[blk_idx] * R64_D;
        let dst_off = blk.offset * R64_D;
        let len = blk.size * R64_D;
        for i in 0..len {
            l_vec[dst_off + i] = l_vec[dst_off + i].add(b_trans[src_off + i]);
        }
    }

    // 2. Term gamma * (A(w_fold) - sum_i c_i t_i == 0)
    // 2a. w_block contribution: gamma * 256^d * (A^T alpha_a)[j, coef]
    let a_trans = st.a_tree.expand_transpose_q36(alpha_a);
    let w_off = st.w_block.offset * R64_D;
    for j in 0..st.n_i {
        for d in 0..CT_ELL_W {
            let pw = if d == 0 { 1u64 } else { 256u64 };
            let scale = gamma.scale(pw);
            let dst = w_off + (j * CT_ELL_W + d) * R64_D;
            let src = j * R64_D;
            for c in 0..R64_D {
                l_vec[dst + c] = l_vec[dst + c].add(a_trans[src + c].mul(scale));
            }
        }
    }

    // 2b. t_blocks contribution: -gamma * 512^d * (c_i^* * alpha_a[k_row])[coef]
    // Precompute c_row^* * alpha_a[k_row] for each active row and k_row
    let mut c_adj_polys = Vec::with_capacity(st.r_active);
    let mut one_poly = [0u64; R64_D];
    one_poly[0] = 1;
    c_adj_polys.push(one_poly);
    for c in cs {
        c_adj_polys.push(negacyclic_adjoint_poly_q36(&c.to_q36_poly()));
    }
    let alpha_a_polys: Vec<[Q36Ext4; R64_D]> = (0..st.k1)
        .map(|k| std::array::from_fn(|j| alpha_a[k * R64_D + j]))
        .collect();

    for &(rc_idx, kc_idx, blk) in &st.t_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let (k_start, k_len) = st.k1_chunks[kc_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for k_rel in 0..k_len {
                let k_row = k_start + k_rel;
                let adj_prod = if row == 0 {
                    alpha_a_polys[k_row]
                } else {
                    mul_poly_q36_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_a_polys[k_row])
                };
                let mut pw = 1u64;
                for d in 0..CT_ELL_TH {
                    let scale = gamma.neg().scale(pw);
                    let p_rel = (r_rel * k_len + k_rel) * CT_ELL_TH + d;
                    let dst = (blk.offset + p_rel) * R64_D;
                    for c in 0..R64_D {
                        l_vec[dst + c] = l_vec[dst + c].add(adj_prod[c].mul(scale));
                    }
                    pw = q36_mul(pw, 512);
                }
            }
        }
    }

    // 3. Term gamma^2 * (sum_j eq(r_col)_j w_fold_j - sum_i c_i Z_i == 0)
    // 3a. w_block contribution: gamma^2 * 256^d * eq(r_col)_j * alpha_z[coef]
    for j in 0..st.n_i {
        let g2_eq = g2.mul(eq_col[j]);
        for d in 0..CT_ELL_W {
            let pw = if d == 0 { 1u64 } else { 256u64 };
            let scale = g2_eq.scale(pw);
            let dst = w_off + (j * CT_ELL_W + d) * R64_D;
            for c in 0..R64_D {
                l_vec[dst + c] = l_vec[dst + c].add(alpha_z[c].mul(scale));
            }
        }
    }

    // 3b & 4. z_blocks contribution:
    //   Z_i has 4 base-field components Z_i^{(lane)} (u^0..u^3), so:
    //   - From term 3: -gamma^2 * <alpha_z, c_i * (sum_{lane} u^{lane} Z_i^{(lane)})>
    //                  = -gamma^2 * sum_{lane} u^{lane} * <(c_i^* * alpha_z), Z_i^{(lane)}>
    //   - From term 4: +gamma^3 * eq(r_row)_i * sum_{lane} u^{lane} * <eq(r_coef), Z_i^{(lane)}>
    let alpha_z_poly: [Q36Ext4; R64_D] = std::array::from_fn(|c| alpha_z[c]);
    let u_pows = [
        Q36Ext4 { c: [1, 0, 0, 0] },
        Q36Ext4 { c: [0, 1, 0, 0] },
        Q36Ext4 { c: [0, 0, 1, 0] },
        Q36Ext4 { c: [0, 0, 0, 1] },
    ];
    for &(rc_idx, blk) in &st.z_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        // Layout inside z_block (LSB->MSB): [coef: 6b | dig: 2b | lane: 2b | r_rel: log(r_len)]
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            let cz_adj = if row == 0 {
                alpha_z_poly
            } else {
                mul_poly_q36_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_z_poly)
            };
            let g3_eq_row = g3.mul(eq_row[row]);
            for lane in 0..4 {
                let u_l = u_pows[lane];
                let t3_base = g2.neg().mul(u_l);
                let t4_base = g3_eq_row.mul(u_l);
                let mut pw = 1u64;
                for d in 0..CT_ELL_TH {
                    let s3 = t3_base.scale(pw);
                    let s4 = t4_base.scale(pw);
                    let p_rel = (r_rel * 4 + lane) * CT_ELL_TH + d;
                    let dst = (blk.offset + p_rel) * R64_D;
                    for c in 0..R64_D {
                        let v = cz_adj[c].mul(s3).add(eq_coef[c].mul(s4));
                        l_vec[dst + c] = l_vec[dst + c].add(v);
                    }
                    pw = q36_mul(pw, 512);
                }
            }
        }
    }

    // 5. Term gamma^4 * (Pi_next^T eta_next)
    kn_next.add_scaled_transpose_into_q36(&mut l_vec, eta_next, g4);
    l_vec
}

/// Verifier: evaluate $\tilde{L}(\bm r_{\mathrm{next}})$ in $O(\log N)$ + tiny `Kn32x32` eval!
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_compact_bridge_linear_at(
    st: &CompactStageParams,
    cs: &[Challenge64],
    cur_r: &[Q36Ext4],
    r_next: &[Q36Ext4],
    alpha_b: &[Q36Ext4],
    alpha_a: &[Q36Ext4],
    alpha_z: &[Q36Ext4],
    kn_next: &Kn32x32,
    eta_next: &[Q36Ext4],
    gamma: Q36Ext4,
) -> Q36Ext4 {
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let r_next_coef = &r_next[..R64_LOG_D];
    let r_next_poly = &r_next[R64_LOG_D..];
    let eq_next_coef = build_eq_table_q36_lsb(r_next_coef);

    let log_n = st.n_i.trailing_zeros() as usize;
    let log_r = st.r_i.trailing_zeros() as usize;
    let r_coef = &cur_r[..R64_LOG_D];
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
    let r_row = &cur_r[R64_LOG_D + log_n..R64_LOG_D + log_n + log_r];
    let eq_row = build_eq_table_q36_lsb(r_row);

    let mut total = Q36Ext4::ZERO;

    // 1. Term B(t_hat): evaluate each t_block's slice of b_tree^T alpha_b at r_next!
    // Since each t_block in S_next maps to a power-of-2-aligned slice of b_tree (of the same size),
    // we build the b_tree query point by replacing the top bits with `tree_off >> blk.log_size`!
    let log_b_tree = st.b_tree.n_polys.trailing_zeros() as usize;
    for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
        let pref = block_prefix_eq(blk, r_next_poly);
        let tree_off = st.t_tree_offsets[blk_idx];
        let mut r_b = Vec::with_capacity(R64_LOG_D + log_b_tree);
        r_b.extend_from_slice(r_next_coef);
        r_b.extend_from_slice(&r_next_poly[..blk.log_size]);
        let tree_pref = tree_off >> blk.log_size;
        for bit in 0..(log_b_tree - blk.log_size) {
            r_b.push(if ((tree_pref >> bit) & 1) == 1 { Q36Ext4::ONE } else { Q36Ext4::ZERO });
        }
        let val = st.b_tree.eval_transpose_at_q36(alpha_b, &r_b);
        total = total.add(pref.mul(val));
    }

    // 2a & 3a. w_block terms:
    //   layout: [coef: 6b | dig: 1b | col: log_n]
    let w_pref = block_prefix_eq(st.w_block, r_next_poly);
    let r_w_dig = r_next_poly[0];
    let r_w_col = &r_next_poly[CT_LOG_ELL_W..CT_LOG_ELL_W + log_n];
    let g_b8 = gadget_b8_point_q36(r_w_dig);

    // 2a: gamma * w_pref * g_b8 * A_tree.eval_transpose_at(alpha_a, [r_next_coef || r_w_col])
    let mut r_a = Vec::with_capacity(R64_LOG_D + log_n);
    r_a.extend_from_slice(r_next_coef);
    r_a.extend_from_slice(r_w_col);
    let a_val = st.a_tree.eval_transpose_at_q36(alpha_a, &r_a);
    total = total.add(gamma.mul(w_pref).mul(g_b8).mul(a_val));

    // 3a: gamma^2 * w_pref * g_b8 * eq(r_col, r_w_col) * <alpha_z, eq(r_next_coef)>
    let mut az_dot = Q36Ext4::ZERO;
    for c in 0..R64_D {
        az_dot = az_dot.add(alpha_z[c].mul(eq_next_coef[c]));
    }
    let eq_col_val = eval_eq_q36_lsb(r_col, r_w_col);
    total = total.add(g2.mul(w_pref).mul(g_b8).mul(eq_col_val).mul(az_dot));

    // Precompute c_row^* for all active rows
    let mut c_adj_polys = Vec::with_capacity(st.r_active);
    let mut one_poly = [0u64; R64_D];
    one_poly[0] = 1;
    c_adj_polys.push(one_poly);
    for c in cs {
        c_adj_polys.push(negacyclic_adjoint_poly_q36(&c.to_q36_poly()));
    }
    let alpha_a_polys: Vec<[Q36Ext4; R64_D]> = (0..st.k1)
        .map(|k| std::array::from_fn(|j| alpha_a[k * R64_D + j]))
        .collect();

    // 2b. t_blocks contribution: -gamma * block_pref * g_b9 * sum_{r_rel, k_rel} eq_r * eq_k * <c_row^* * alpha_a[k], eq_next_coef>
    let g_b9 = gadget_b9_point_q36(&r_next_poly[..CT_LOG_ELL_TH]);
    for &(rc_idx, kc_idx, blk) in &st.t_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let (k_start, k_len) = st.k1_chunks[kc_idx];
        let log_k = k_len.trailing_zeros() as usize;
        let log_r_c = r_len.trailing_zeros() as usize;
        let pref = block_prefix_eq(blk, r_next_poly);
        let eq_k = build_eq_table_q36_lsb(&r_next_poly[CT_LOG_ELL_TH..CT_LOG_ELL_TH + log_k]);
        let eq_rc = build_eq_table_q36_lsb(
            &r_next_poly[CT_LOG_ELL_TH + log_k..CT_LOG_ELL_TH + log_k + log_r_c],
        );

        let mut blk_sum = Q36Ext4::ZERO;
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            // Combine sum_{k_rel} eq_k[k_rel] * alpha_a_polys[k_start + k_rel] BEFORE one single poly mul!
            let mut comb_a = [Q36Ext4::ZERO; R64_D];
            for k_rel in 0..k_len {
                let w_k = eq_k[k_rel];
                let pa = &alpha_a_polys[k_start + k_rel];
                for c in 0..R64_D {
                    comb_a[c] = comb_a[c].add(pa[c].mul(w_k));
                }
            }
            let adj_prod = if row == 0 {
                comb_a
            } else {
                mul_poly_q36_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &comb_a)
            };
            let mut dot = Q36Ext4::ZERO;
            for c in 0..R64_D {
                dot = dot.add(adj_prod[c].mul(eq_next_coef[c]));
            }
            blk_sum = blk_sum.add(eq_rc[r_rel].mul(dot));
        }
        total = total.add(gamma.neg().mul(pref).mul(g_b9).mul(blk_sum));
    }

    // 3b & 4. z_blocks contribution:
    let alpha_z_poly: [Q36Ext4; R64_D] = std::array::from_fn(|c| alpha_z[c]);
    let eq_lane = build_eq_table_q36_lsb(&r_next_poly[CT_LOG_ELL_TH..CT_LOG_ELL_TH + 2]);
    // u_eval = sum_{lane=0}^3 u^{lane} * eq_lane[lane]
    let u_pows = [
        Q36Ext4 { c: [1, 0, 0, 0] },
        Q36Ext4 { c: [0, 1, 0, 0] },
        Q36Ext4 { c: [0, 0, 1, 0] },
        Q36Ext4 { c: [0, 0, 0, 1] },
    ];
    let mut u_eval = Q36Ext4::ZERO;
    for lane in 0..4 {
        u_eval = u_eval.add(u_pows[lane].mul(eq_lane[lane]));
    }
    let eq_coef_dot = eval_eq_q36_lsb(r_coef, r_next_coef);

    for &(rc_idx, blk) in &st.z_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let log_r_c = r_len.trailing_zeros() as usize;
        let pref = block_prefix_eq(blk, r_next_poly);
        let eq_rc = build_eq_table_q36_lsb(
            &r_next_poly[CT_LOG_ELL_TH + 2..CT_LOG_ELL_TH + 2 + log_r_c],
        );

        let mut blk_sum = Q36Ext4::ZERO;
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            let cz_adj = if row == 0 {
                alpha_z_poly
            } else {
                mul_poly_q36_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_z_poly)
            };
            let mut dot3 = Q36Ext4::ZERO;
            for c in 0..R64_D {
                dot3 = dot3.add(cz_adj[c].mul(eq_next_coef[c]));
            }
            let term3 = g2.neg().mul(dot3);
            let term4 = g3.mul(eq_row[row]).mul(eq_coef_dot);
            blk_sum = blk_sum.add(eq_rc[r_rel].mul(term3.add(term4)));
        }
        total = total.add(pref.mul(g_b9).mul(u_eval).mul(blk_sum));
    }

    // 5. Term gamma^4 * KN(32, 32)
    total = total.add(g4.mul(kn_next.eval_transpose_at_q36(eta_next, r_next)));
    total
}

/// Decompose `zs` (`r_active` polys in $\F_{q_{36}^4}[X]/(X^{64}+1)$) into base-$2^9$ digits
/// directly into `s_next` at `st.z_blocks`.
pub(crate) fn write_decomposed_zs_into(st: &CompactStageParams, zs: &[[Q36Ext4; R64_D]], s_next: &mut [i64]) {
    for &(rc_idx, blk) in &st.z_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for lane in 0..4 {
                for c in 0..R64_D {
                    let mut digs = [0i64; CT_ELL_TH];
                    gadget_decompose_q36_b9(zs[row][c].c[lane], &mut digs);
                    for d in 0..CT_ELL_TH {
                        let p_rel = (r_rel * 4 + lane) * CT_ELL_TH + d;
                        let dst = (blk.offset + p_rel) * R64_D + c;
                        s_next[dst] = digs[d];
                    }
                }
            }
        }
    }
}

/// Compute `16` signed 8-bit limb vectors from $\bm \phi = \eq(\bm r_{\mathrm{q64}}) \in \F_{q_{64}^2}^{N_0}$
/// and evaluate either:
/// - prover: `limb_dots[16]` = exact integer inner products `<phi_{b,a}, w>` AND combined `L_limb` in $\F_{q_{36}^4}^{N_0}$,
/// - verifier: combined scalar `<L_limb, eq(r_0)>` in $\F_{q_{36}^4}$.
pub(crate) fn compute_limb_dots(r_q64: &[Q64Ext], w: &[i64]) -> (Vec<Q64Ext>, [i64; 16]) {
    let eq_q64 = build_eq_table_q64_lsb(r_q64);
    debug_assert_eq!(eq_q64.len(), w.len());
    let n = w.len();
    let dots = if n >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = n.div_ceil(nt);
        let parts: Vec<[i128; 16]> = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(n);
            let mut acc = [0i128; 16];
            for i in lo..hi {
                let wi = w[i] as i128;
                if wi == 0 {
                    continue;
                }
                let d0 = gadget_decompose_q64_b8(eq_q64[i].c0);
                let d1 = gadget_decompose_q64_b8(eq_q64[i].c1);
                for a in 0..8 {
                    acc[a] += (d0[a] as i128) * wi;
                    acc[8 + a] += (d1[a] as i128) * wi;
                }
            }
            acc
        });
        let mut tot = [0i128; 16];
        for p in parts {
            for k in 0..16 {
                tot[k] += p[k];
            }
        }
        std::array::from_fn(|k| tot[k] as i64)
    } else {
        let mut acc = [0i128; 16];
        for i in 0..n {
            let wi = w[i] as i128;
            if wi == 0 {
                continue;
            }
            let d0 = gadget_decompose_q64_b8(eq_q64[i].c0);
            let d1 = gadget_decompose_q64_b8(eq_q64[i].c1);
            for a in 0..8 {
                acc[a] += (d0[a] as i128) * wi;
                acc[8 + a] += (d1[a] as i128) * wi;
            }
        }
        std::array::from_fn(|k| acc[k] as i64)
    };
    (eq_q64, dots)
}

pub(crate) fn build_limb_linear_vec(eq_q64: &[Q64Ext], rhos: &[Q36Ext4]) -> Vec<Q36Ext4> {
    debug_assert_eq!(rhos.len(), 16);
    let n = eq_q64.len();
    let mut out = vec![Q36Ext4::ZERO; n];
    let fill = |lo: usize, dst: &mut [Q36Ext4]| {
        for (j, slot) in dst.iter_mut().enumerate() {
            let phi = eq_q64[lo + j];
            let d0 = gadget_decompose_q64_b8(phi.c0);
            let d1 = gadget_decompose_q64_b8(phi.c1);
            let mut acc = Q36Ext4Acc::default();
            for a in 0..8 {
                acc.add_scaled_i64(rhos[a], d0[a]);
                acc.add_scaled_i64(rhos[8 + a], d1[a]);
            }
            *slot = acc.finish();
        }
    };
    if n >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = n.div_ceil(nt);
        par_for_chunks_mut(&mut out, blk, |tid, slice| fill(tid * blk, slice));
    } else {
        fill(0, &mut out);
    }
    out
}

pub(crate) fn eval_limb_linear_at(r_q64: &[Q64Ext], rhos: &[Q36Ext4], r0: &[Q36Ext4]) -> Q36Ext4 {
    let mu = r_q64.len();
    let lo_bits = (mu / 2).min(9); // L1-resident low tables (<= 512 elems!)
    let eq64_lo = build_eq_table_q64_lsb(&r_q64[..lo_bits]);
    let eq64_hi = build_eq_table_q64_lsb(&r_q64[lo_bits..]);
    let eq36_lo = build_eq_table_q36_lsb(&r0[..lo_bits]);
    let eq36_hi = build_eq_table_q36_lsb(&r0[lo_bits..]);
    let lo_len = 1usize << lo_bits;
    let hi_len = 1usize << (mu - lo_bits);

    // Pre-unpack eq36_lo as i64 lanes for fast native i64 MACs (512 * 128 * 2^36 = 2^52 << 2^63!)
    let eq36_lo_i64: Vec<[i64; 4]> = eq36_lo
        .iter()
        .map(|e| [e.c[0] as i64, e.c[1] as i64, e.c[2] as i64, e.c[3] as i64])
        .collect();

    let eval_hi_block = |hi: usize| -> Q36Ext4 {
        let q64_h = eq64_hi[hi];
        let mut limb_i64 = [[0i64; 4]; 16];
        for lo in 0..lo_len {
            let phi = q64_h.mul(eq64_lo[lo]);
            let ev = eq36_lo_i64[lo];
            let d0 = gadget_decompose_q64_b8(phi.c0);
            let d1 = gadget_decompose_q64_b8(phi.c1);
            for a in 0..8 {
                let da0 = d0[a];
                let da1 = d1[a];
                let dst0 = &mut limb_i64[a];
                dst0[0] += ev[0] * da0;
                dst0[1] += ev[1] * da0;
                dst0[2] += ev[2] * da0;
                dst0[3] += ev[3] * da0;
                let dst1 = &mut limb_i64[8 + a];
                dst1[0] += ev[0] * da1;
                dst1[1] += ev[1] * da1;
                dst1[2] += ev[2] * da1;
                dst1[3] += ev[3] * da1;
            }
        }
        let mut tot = Q36Ext4::ZERO;
        for k in 0..16 {
            let mut acc = Q36Ext4Acc::default();
            for lane in 0..4 {
                acc.c[lane] = limb_i64[k][lane] as i128;
            }
            tot = tot.add(rhos[k].mul(acc.finish()));
        }
        tot.mul(eq36_hi[hi])
    };
    if hi_len >= 8 && num_threads() > 1 {
        let parts = par_map_range(hi_len, eval_hi_block);
        let mut tot = Q36Ext4::ZERO;
        for p in parts {
            tot = tot.add(p);
        }
        tot
    } else {
        let mut tot = Q36Ext4::ZERO;
        for hi in 0..hi_len {
            tot = tot.add(eval_hi_block(hi));
        }
        tot
    }
}

/// Check $\sum_{a=0}^7 2^{8a} S_{b,a} \equiv v_b \pmod{q_{64}}$ for $b \in \{0, 1\}$.
pub(crate) fn verify_limb_recombination_q64(limb_dots: &[i64; 16], claim_q64: Q64Ext) -> bool {
    let recombine = |slice: &[i64]| -> u64 {
        let mut acc: i128 = 0;
        let mut pw: i128 = 1;
        let q = Q64_P as i128;
        for &s in slice {
            let term = ((s as i128).rem_euclid(q) * pw).rem_euclid(q);
            acc = (acc + term).rem_euclid(q);
            pw = (pw * 256).rem_euclid(q);
        }
        acc as u64
    };
    recombine(&limb_dots[..8]) == claim_q64.c0 && recombine(&limb_dots[8..16]) == claim_q64.c1
}

pub(crate) fn absorb_z_polys_q36(label: &[u8], zs: &[[Q36Ext4; R64_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(zs.len() * R64_D * 32);
    for poly in zs {
        for elem in poly {
            for &c in &elem.c {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    tr.absorb_bytes(label, &buf);
}

