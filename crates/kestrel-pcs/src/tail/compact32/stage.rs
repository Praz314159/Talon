//! Per-stage prover & verifier helpers for `TailMode::Compact32`.

use super::params::*;
use super::{C32_ELL_TH, C32_ELL_W, C32_LOG_ELL_TH, C32_LOG_ELL_W};

use talon_math::config::{num_threads, par_for_chunks_mut, par_join3, par_map_range};
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext};
use talon_math::projections::bin1::Bin1Proj256;
use talon_math::ring::r64_q32::{
    build_eq_table_q32_lsb,
    challenge64_to_q32_poly, eval_eq_q32_lsb,
    gadget_decompose_q32_b8, mul_poly_q32_ext4_by_coeff, negacyclic_adjoint_poly_q32, q32_from_i64, q32_mul, Q32Ext4, Q32_P64,
};
use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_LOG_D};
use talon_math::transcript::Transcript;

use crate::tail::compact36::CompactPolyBlock;
use crate::tail::{
    decompose_q64_limbs,
    Q32SisNode, MAX_TOTAL_LIMBS,
};


// =============================================================================
// 4. Core Stage, Bridge & Limb-Bridge Helpers
// =============================================================================

pub(crate) fn commit_c32_stage_t(st: &Compact32StageParams, w: &[i64]) -> (Q32SisNode, Vec<[i64; R64_D]>) {
    let row_scalars = st.n_i * R64_D;
    let t_nodes: Vec<Q32SisNode> = if st.r_active >= 4 && num_threads() > 1 {
        par_map_range(st.r_active, |row| {
            let lo = row * row_scalars;
            let hi = (lo + row_scalars).min(w.len());
            if lo >= w.len() {
                Q32SisNode::zero(st.k1)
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
                    Q32SisNode::zero(st.k1)
                } else {
                    st.a_tree.commit_i64(&w[lo..hi])
                }
            })
            .collect()
    };

    let t_total_polys: usize = st.t_blocks.iter().map(|(_, _, b)| b.size).sum();
    let mut t_hat = vec![[0i64; R64_D]; t_total_polys];
    let mut b_buf = vec![0i64; st.b_tree.n_polys * R64_D];

    for (blk_idx, &(rc_idx, kc_idx, blk)) in st.t_blocks.iter().enumerate() {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let (k_start, k_len) = st.k1_chunks[kc_idx];
        let tree_off = st.t_tree_offsets[blk_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for k_rel in 0..k_len {
                let k_row = k_start + k_rel;
                let poly = &t_nodes[row].polys[k_row];
                let mut d_polys = [[0i64; R64_D]; C32_ELL_TH];
                for c in 0..R64_D {
                    let mut digs = [0i64; C32_ELL_TH];
                    gadget_decompose_q32_b8(poly[c], &mut digs);
                    for d in 0..C32_ELL_TH {
                        d_polys[d][c] = digs[d];
                    }
                }
                for d in 0..C32_ELL_TH {
                    let p_rel = ((r_rel * k_len + k_rel) * C32_ELL_TH) + d;
                    let p_tree = tree_off + p_rel;
                    t_hat[p_tree] = d_polys[d];
                    b_buf[p_tree * R64_D..(p_tree + 1) * R64_D].copy_from_slice(&d_polys[d]);
                }
            }
        }
        debug_assert_eq!(blk.size, r_len * k_len * C32_ELL_TH);
    }

    let u_t = st.b_tree.commit_i64(&b_buf);
    (u_t, t_hat)
}

pub(crate) fn compute_stage_zs_q32(
    w: &[i64],
    n_i: usize,
    r_active: usize,
    r_col: &[Q32Ext4],
) -> Vec<[Q32Ext4; R64_D]> {
    let eq_col = build_eq_table_q32_lsb(r_col);
    debug_assert_eq!(eq_col.len(), n_i);
    let row_scalars = n_i * R64_D;
    let q = Q32_P64 as i128;
    let calc_row = |row: usize| -> [Q32Ext4; R64_D] {
        let mut acc = [[0i128; 4]; R64_D];
        let r_base = row * row_scalars;
        if r_base < w.len() {
            let max_j = ((w.len() - r_base) / R64_D).min(n_i);
            for j in 0..max_j {
                let eqv = eq_col[j];
                let p_off = r_base + j * R64_D;
                for c in 0..R64_D {
                    let wv = w[p_off + c] as i128;
                    if wv == 0 {
                        continue;
                    }
                    acc[c][0] += (eqv.c[0] as i128) * wv;
                    acc[c][1] += (eqv.c[1] as i128) * wv;
                    acc[c][2] += (eqv.c[2] as i128) * wv;
                    acc[c][3] += (eqv.c[3] as i128) * wv;
                }
            }
        }
        std::array::from_fn(|c| Q32Ext4 {
            c: std::array::from_fn(|l| acc[c][l].rem_euclid(q) as u32),
        })
    };
    if r_active >= 4 && num_threads() > 1 {
        par_map_range(r_active, calc_row)
    } else {
        (0..r_active).map(calc_row).collect()
    }
}

pub(crate) fn fold_and_decompose_w_q32(
    w: &[i64],
    n_i: usize,
    r_active: usize,
    cs: &[Challenge64],
) -> (Vec<i64>, Vec<i64>) {
    debug_assert_eq!(cs.len(), r_active.saturating_sub(1));
    let row_scalars = n_i * R64_D;
    let mut w_folded = vec![0i64; row_scalars];
    let mut out = vec![0i64; n_i * C32_ELL_W * R64_D];

    let fold_col = |j: usize, dst: &mut [i64]| {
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
        dst.copy_from_slice(&folded);
    };

    if n_i >= 32 && num_threads() > 1 {
        par_for_chunks_mut(&mut w_folded, R64_D, fold_col);
    } else {
        for j in 0..n_i {
            fold_col(j, &mut w_folded[j * R64_D..(j + 1) * R64_D]);
        }
    }

    for j in 0..n_i {
        let src = &w_folded[j * R64_D..(j + 1) * R64_D];
        let dst = &mut out[j * C32_ELL_W * R64_D..(j + 1) * C32_ELL_W * R64_D];
        for c in 0..R64_D {
            let mut rem = src[c];
            let mut d0 = rem & 255;
            if d0 >= 128 {
                d0 -= 256;
            }
            rem = (rem - d0) >> 8;
            dst[c] = d0;
            dst[R64_D + c] = rem;
        }
    }
    (out, w_folded)
}

/// Pack decomposed `zs` into `b_z_tree` order and compute pre-challenge commitment `u_z = B_z * z_hat`.
pub(crate) fn commit_c32_stage_z(
    st: &Compact32StageParams,
    zs: &[[Q32Ext4; R64_D]],
) -> (Q32SisNode, Vec<i64>) {
    let mut z_buf = vec![0i64; st.b_z_tree.n_polys * R64_D];
    for (blk_idx, &(rc_idx, _blk)) in st.z_blocks.iter().enumerate() {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        let tree_off = st.z_tree_offsets[blk_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for lane in 0..4 {
                for c in 0..R64_D {
                    let mut digs = [0i64; C32_ELL_TH];
                    gadget_decompose_q32_b8(zs[row][c].c[lane], &mut digs);
                    for d in 0..C32_ELL_TH {
                        let p_rel = (r_rel * 4 + lane) * C32_ELL_TH + d;
                        let dst = (tree_off + p_rel) * R64_D + c;
                        z_buf[dst] = digs[d];
                    }
                }
            }
        }
    }
    let u_z = st.b_z_tree.commit_i64(&z_buf);
    (u_z, z_buf)
}

#[inline]
pub(crate) fn gadget_b8_4_point_q32(r_dig: &[Q32Ext4]) -> Q32Ext4 {
    let eq = build_eq_table_q32_lsb(r_dig);
    let mut acc = Q32Ext4::ZERO;
    let mut pw = 1u32;
    for d in 0..C32_ELL_TH {
        acc = acc.add(eq[d].scale(pw));
        pw = q32_mul(pw, 256);
    }
    acc
}

#[inline]
pub(crate) fn gadget_b8_2_point_q32(r_dig: Q32Ext4) -> Q32Ext4 {
    Q32Ext4::ONE.sub(r_dig).add(r_dig.scale(256))
}

#[inline]
pub(crate) fn block_prefix_eq_q32(blk: CompactPolyBlock, r_poly: &[Q32Ext4]) -> Q32Ext4 {
    let shift = blk.log_size;
    let prefix = blk.offset >> shift;
    let mut acc = Q32Ext4::ONE;
    for bit in 0..(r_poly.len() - shift) {
        let ri = r_poly[shift + bit];
        if ((prefix >> bit) & 1) == 1 {
            acc = acc.mul(ri);
        } else {
            acc = acc.mul(Q32Ext4::ONE.sub(ri));
        }
    }
    acc
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_c32_bridge_linear_vec(
    st: &Compact32StageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext4],
    alpha_b: &[Q32Ext4],
    alpha_bz: &[Q32Ext4],
    alpha_a: &[Q32Ext4],
    alpha_z: &[Q32Ext4],
    bin1_next: &Bin1Proj256,
    eta_next: &[Q32Ext4],
    bin1_w: &Bin1Proj256,
    eta_w: &[Q32Ext4],
    gamma: Q32Ext4,
) -> Vec<Q32Ext4> {
    let n_scalars = st.out_polys * R64_D;
    let mut l_vec = vec![Q32Ext4::ZERO; n_scalars];
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);
    let g5 = g4.mul(gamma);
    let g6 = g5.mul(gamma);

    let log_n = st.n_i.trailing_zeros() as usize;
    let log_r = st.r_i.trailing_zeros() as usize;
    let r_coef = &cur_r[..R64_LOG_D];
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
    let r_row = &cur_r[R64_LOG_D + log_n..R64_LOG_D + log_n + log_r];
    let eq_coef = build_eq_table_q32_lsb(r_coef);
    let eq_col = build_eq_table_q32_lsb(r_col);
    let eq_row = build_eq_table_q32_lsb(r_row);

    // 1. Term B(t_hat) == u_t
    let b_trans = st.b_tree.expand_transpose_q32(alpha_b);
    for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
        let src_off = st.t_tree_offsets[blk_idx] * R64_D;
        let dst_off = blk.offset * R64_D;
        let len = blk.size * R64_D;
        for i in 0..len {
            l_vec[dst_off + i] = l_vec[dst_off + i].add(b_trans[src_off + i]);
        }
    }

    // 2a, 3a & 6. w_blocks contribution (A_i, Z_i, and direct Bin1_w on G_w(w_hat) at g6)
    let a_trans = st.a_tree.expand_transpose_q32(alpha_a);
    let mut pi_w_trans = vec![Q32Ext4::ZERO; st.n_i * R64_D];
    bin1_w.add_scaled_transpose_into_q32(&mut pi_w_trans, eta_w, g6);
    for wb in &st.w_blocks {
        let w_off = wb.blk.offset * R64_D;
        for j_rel in 0..wb.col_len {
            let j = wb.col_start + j_rel;
            let g2_eq = g2.mul(eq_col[j]);
            let src = j * R64_D;
            for d in 0..C32_ELL_W {
                let pw = if d == 0 { 1u32 } else { 256u32 };
                let s_a = gamma.scale(pw);
                let s_z = g2_eq.scale(pw);
                let dst = w_off + (j_rel * C32_ELL_W + d) * R64_D;
                for c in 0..R64_D {
                    let v = a_trans[src + c]
                        .mul(s_a)
                        .add(alpha_z[c].mul(s_z))
                        .add(pi_w_trans[src + c].scale(pw));
                    l_vec[dst + c] = l_vec[dst + c].add(v);
                }
            }
        }
    }

    let mut c_adj_polys = Vec::with_capacity(st.r_active);
    let mut one_poly = [0u32; R64_D];
    one_poly[0] = 1;
    c_adj_polys.push(one_poly);
    for c in cs {
        c_adj_polys.push(negacyclic_adjoint_poly_q32(&challenge64_to_q32_poly(c)));
    }
    let alpha_a_polys: Vec<[Q32Ext4; R64_D]> = (0..st.k1)
        .map(|k| std::array::from_fn(|j| alpha_a[k * R64_D + j]))
        .collect();

    // 2b. t_blocks contribution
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
                    mul_poly_q32_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_a_polys[k_row])
                };
                let mut pw = 1u32;
                for d in 0..C32_ELL_TH {
                    let scale = gamma.neg().scale(pw);
                    let p_rel = (r_rel * k_len + k_rel) * C32_ELL_TH + d;
                    let dst = (blk.offset + p_rel) * R64_D;
                    for c in 0..R64_D {
                        l_vec[dst + c] = l_vec[dst + c].add(adj_prod[c].mul(scale));
                    }
                    pw = q32_mul(pw, 256);
                }
            }
        }
    }

    // 3b, 4 & 5 (B_z * z_hat == u_z at g5). z_blocks contribution
    let bz_trans = st.b_z_tree.expand_transpose_q32(alpha_bz);
    for (blk_idx, &(_, blk)) in st.z_blocks.iter().enumerate() {
        let src_off = st.z_tree_offsets[blk_idx] * R64_D;
        let dst_off = blk.offset * R64_D;
        let len = blk.size * R64_D;
        for i in 0..len {
            l_vec[dst_off + i] = l_vec[dst_off + i].add(g5.mul(bz_trans[src_off + i]));
        }
    }

    let alpha_z_poly: [Q32Ext4; R64_D] = std::array::from_fn(|c| alpha_z[c]);
    let u_pows = [
        Q32Ext4 { c: [1, 0, 0, 0] },
        Q32Ext4 { c: [0, 1, 0, 0] },
        Q32Ext4 { c: [0, 0, 1, 0] },
        Q32Ext4 { c: [0, 0, 0, 1] },
    ];
    for &(rc_idx, blk) in &st.z_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            let cz_adj = if row == 0 {
                alpha_z_poly
            } else {
                mul_poly_q32_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_z_poly)
            };
            let g3_eq_row = g3.mul(eq_row[row]);
            for lane in 0..4 {
                let u_l = u_pows[lane];
                let t3_base = g2.neg().mul(u_l);
                let t4_base = g3_eq_row.mul(u_l);
                let mut pw = 1u32;
                for d in 0..C32_ELL_TH {
                    let s3 = t3_base.scale(pw);
                    let s4 = t4_base.scale(pw);
                    let p_rel = (r_rel * 4 + lane) * C32_ELL_TH + d;
                    let dst = (blk.offset + p_rel) * R64_D;
                    for c in 0..R64_D {
                        let v = cz_adj[c].mul(s3).add(eq_coef[c].mul(s4));
                        l_vec[dst + c] = l_vec[dst + c].add(v);
                    }
                    pw = q32_mul(pw, 256);
                }
            }
        }
    }

    // 4b. Term gamma^4 * (J_next^T eta_next)
    bin1_next.add_scaled_transpose_into_q32(&mut l_vec, eta_next, g4);
    l_vec
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_c32_bridge_linear_at(
    st: &Compact32StageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext4],
    r_next: &[Q32Ext4],
    alpha_b: &[Q32Ext4],
    alpha_bz: &[Q32Ext4],
    alpha_a: &[Q32Ext4],
    alpha_z: &[Q32Ext4],
    bin1_next: &Bin1Proj256,
    eta_next: &[Q32Ext4],
    bin1_w: &Bin1Proj256,
    eta_w: &[Q32Ext4],
    gamma: Q32Ext4,
) -> Q32Ext4 {
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);
    let g5 = g4.mul(gamma);
    let g6 = g5.mul(gamma);

    let r_next_coef = &r_next[..R64_LOG_D];
    let r_next_poly = &r_next[R64_LOG_D..];
    let eq_next_coef_vec = build_eq_table_q32_lsb(r_next_coef);
    let eq_next_coef: [Q32Ext4; R64_D] = std::array::from_fn(|i| eq_next_coef_vec[i]);

    let log_n = st.n_i.trailing_zeros() as usize;
    let log_r = st.r_i.trailing_zeros() as usize;
    let r_coef = &cur_r[..R64_LOG_D];
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
    let r_row = &cur_r[R64_LOG_D + log_n..R64_LOG_D + log_n + log_r];
    let eq_row = build_eq_table_q32_lsb(r_row);

    let (term_b, term_rest, term_bin1) = par_join3(
        || {
            let b_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .t_blocks
                .iter()
                .enumerate()
                .map(|(blk_idx, &(_, _, blk))| {
                    let pref = block_prefix_eq_q32(blk, r_next_poly);
                    (st.t_tree_offsets[blk_idx], blk.size, pref)
                })
                .collect();
            let b_val = st
                .b_tree
                .eval_transpose_blocks_q32(alpha_b, &eq_next_coef, r_next_poly, &b_blocks);
            let bz_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .z_blocks
                .iter()
                .enumerate()
                .map(|(blk_idx, &(_, blk))| {
                    let pref = block_prefix_eq_q32(blk, r_next_poly);
                    (st.z_tree_offsets[blk_idx], blk.size, pref)
                })
                .collect();
            let bz_val = st
                .b_z_tree
                .eval_transpose_blocks_q32(alpha_bz, &eq_next_coef, r_next_poly, &bz_blocks);
            b_val.add(g5.mul(bz_val))
        },
        || {
            let mut sub_tot = Q32Ext4::ZERO;
            let mut az_dot = Q32Ext4::ZERO;
            for c in 0..R64_D {
                az_dot = az_dot.add(alpha_z[c].mul(eq_next_coef[c]));
            }
            let g_b8_2 = gadget_b8_2_point_q32(r_next_poly[0]);
            let mut a_blocks: Vec<(usize, usize, Q32Ext4)> = Vec::with_capacity(st.w_blocks.len());
            for wb in &st.w_blocks {
                let pref = block_prefix_eq_q32(wb.blk, r_next_poly);
                let log_cl = wb.col_len.trailing_zeros() as usize;
                let r_w_sub = &r_next_poly[C32_LOG_ELL_W..C32_LOG_ELL_W + log_cl];
                let mut r_col_pt = Vec::with_capacity(log_n);
                r_col_pt.extend_from_slice(r_w_sub);
                let col_pref = wb.col_start >> log_cl;
                for bit in 0..(log_n - log_cl) {
                    r_col_pt.push(if ((col_pref >> bit) & 1) == 1 {
                        Q32Ext4::ONE
                    } else {
                        Q32Ext4::ZERO
                    });
                }
                let eq_c = eval_eq_q32_lsb(r_col, &r_col_pt);
                let w_pref = pref.mul(g_b8_2);
                a_blocks.push((wb.col_start, wb.col_len, w_pref.mul(gamma)));
                sub_tot = sub_tot.add(w_pref.mul(g2).mul(eq_c).mul(az_dot));

                let mut r_w = Vec::with_capacity(R64_LOG_D + log_n);
                r_w.extend_from_slice(r_next_coef);
                r_w.extend_from_slice(&r_col_pt);
                let bw_val = bin1_w.eval_transpose_at_q32(eta_w, &r_w);
                sub_tot = sub_tot.add(w_pref.mul(g6).mul(bw_val));
            }
            sub_tot = sub_tot.add(st.a_tree.eval_transpose_blocks_q32(
                alpha_a,
                &eq_next_coef,
                &r_next_poly[C32_LOG_ELL_W..],
                &a_blocks,
            ));

            let mut c_adj_polys = Vec::with_capacity(st.r_active);
            let mut one_poly = [0u32; R64_D];
            one_poly[0] = 1;
            c_adj_polys.push(one_poly);
            for c in cs {
                c_adj_polys.push(negacyclic_adjoint_poly_q32(&challenge64_to_q32_poly(c)));
            }
            let alpha_a_polys: Vec<[Q32Ext4; R64_D]> = (0..st.k1)
                .map(|k| std::array::from_fn(|j| alpha_a[k * R64_D + j]))
                .collect();

            let g_b8_4 = gadget_b8_4_point_q32(&r_next_poly[..C32_LOG_ELL_TH]);
            for &(rc_idx, kc_idx, blk) in &st.t_blocks {
                let (r_start, r_len) = st.row_chunks[rc_idx];
                let (k_start, k_len) = st.k1_chunks[kc_idx];
                let log_k = k_len.trailing_zeros() as usize;
                let log_r_c = r_len.trailing_zeros() as usize;
                let pref = block_prefix_eq_q32(blk, r_next_poly);
                let eq_k = build_eq_table_q32_lsb(&r_next_poly[C32_LOG_ELL_TH..C32_LOG_ELL_TH + log_k]);
                let eq_rc = build_eq_table_q32_lsb(
                    &r_next_poly[C32_LOG_ELL_TH + log_k..C32_LOG_ELL_TH + log_k + log_r_c],
                );
                let mut comb_a = [Q32Ext4::ZERO; R64_D];
                for k_rel in 0..k_len {
                    let w_k = eq_k[k_rel];
                    let pa = &alpha_a_polys[k_start + k_rel];
                    for c in 0..R64_D {
                        comb_a[c] = comb_a[c].add(pa[c].mul(w_k));
                    }
                }
                let mut blk_sum = Q32Ext4::ZERO;
                for r_rel in 0..r_len {
                    let row = r_start + r_rel;
                    let adj_prod = if row == 0 {
                        comb_a
                    } else {
                        mul_poly_q32_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &comb_a)
                    };
                    let mut dot = Q32Ext4::ZERO;
                    for c in 0..R64_D {
                        dot = dot.add(adj_prod[c].mul(eq_next_coef[c]));
                    }
                    blk_sum = blk_sum.add(eq_rc[r_rel].mul(dot));
                }
                sub_tot = sub_tot.add(gamma.neg().mul(pref).mul(g_b8_4).mul(blk_sum));
            }

            let alpha_z_poly: [Q32Ext4; R64_D] = std::array::from_fn(|c| alpha_z[c]);
            let eq_lane = build_eq_table_q32_lsb(&r_next_poly[C32_LOG_ELL_TH..C32_LOG_ELL_TH + 2]);
            let u_pows = [
                Q32Ext4 { c: [1, 0, 0, 0] },
                Q32Ext4 { c: [0, 1, 0, 0] },
                Q32Ext4 { c: [0, 0, 1, 0] },
                Q32Ext4 { c: [0, 0, 0, 1] },
            ];
            let mut u_eval = Q32Ext4::ZERO;
            for lane in 0..4 {
                u_eval = u_eval.add(u_pows[lane].mul(eq_lane[lane]));
            }
            let eq_coef_dot = eval_eq_q32_lsb(r_coef, r_next_coef);
            for &(rc_idx, blk) in &st.z_blocks {
                let (r_start, r_len) = st.row_chunks[rc_idx];
                let log_r_c = r_len.trailing_zeros() as usize;
                let pref = block_prefix_eq_q32(blk, r_next_poly);
                let eq_rc = build_eq_table_q32_lsb(
                    &r_next_poly[C32_LOG_ELL_TH + 2..C32_LOG_ELL_TH + 2 + log_r_c],
                );
                let mut blk_sum = Q32Ext4::ZERO;
                for r_rel in 0..r_len {
                    let row = r_start + r_rel;
                    let cz_adj = if row == 0 {
                        alpha_z_poly
                    } else {
                        mul_poly_q32_ext4_by_coeff(&st.a_tree.ntt, &c_adj_polys[row], &alpha_z_poly)
                    };
                    let mut dot3 = Q32Ext4::ZERO;
                    for c in 0..R64_D {
                        dot3 = dot3.add(cz_adj[c].mul(eq_next_coef[c]));
                    }
                    let term3 = g2.neg().mul(dot3);
                    let term4 = g3.mul(eq_row[row]).mul(eq_coef_dot);
                    blk_sum = blk_sum.add(eq_rc[r_rel].mul(term3.add(term4)));
                }
                sub_tot = sub_tot.add(pref.mul(g_b8_4).mul(u_eval).mul(blk_sum));
            }
            sub_tot
        },
        || g4.mul(bin1_next.eval_transpose_at_q32(eta_next, r_next)),
    );

    term_b.add(term_rest).add(term_bin1)
}

pub(crate) fn build_limb_linear_vec(
    eq_q64: &[Q64Ext],
    rhos: &[Q32Ext4],
    limb_bits: u32,
    limbs_per_coord: usize,
) -> Vec<Q32Ext4> {
    let total_limbs = 2 * limbs_per_coord;
    debug_assert_eq!(rhos.len(), total_limbs);
    let n = eq_q64.len();
    let mut rhos_i64 = [[0i64; 4]; MAX_TOTAL_LIMBS];
    for k in 0..total_limbs {
        rhos_i64[k] = [
            rhos[k].c[0] as i64,
            rhos[k].c[1] as i64,
            rhos[k].c[2] as i64,
            rhos[k].c[3] as i64,
        ];
    }
    let mut out = vec![Q32Ext4::ZERO; n];
    let fill = |lo: usize, dst: &mut [Q32Ext4]| {
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for (j, slot) in dst.iter_mut().enumerate() {
            let phi = eq_q64[lo + j];
            decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
            decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
            let mut s0 = 0i64;
            let mut s1 = 0i64;
            let mut s2 = 0i64;
            let mut s3 = 0i64;
            for a in 0..limbs_per_coord {
                let da0 = d0[a];
                let r0 = rhos_i64[a];
                s0 += r0[0] * da0;
                s1 += r0[1] * da0;
                s2 += r0[2] * da0;
                s3 += r0[3] * da0;
                let da1 = d1[a];
                let r1 = rhos_i64[limbs_per_coord + a];
                s0 += r1[0] * da1;
                s1 += r1[1] * da1;
                s2 += r1[2] * da1;
                s3 += r1[3] * da1;
            }
            *slot = Q32Ext4 {
                c: [
                    q32_from_i64(s0),
                    q32_from_i64(s1),
                    q32_from_i64(s2),
                    q32_from_i64(s3),
                ],
            };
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

pub(crate) fn eval_limb_linear_at(
    r_q64: &[Q64Ext],
    rhos: &[Q32Ext4],
    r0: &[Q32Ext4],
    limb_bits: u32,
    limbs_per_coord: usize,
) -> Q32Ext4 {
    let total_limbs = 2 * limbs_per_coord;
    let mu = r_q64.len();
    let lo_bits = (mu / 2).min(9);
    let eq64_lo = build_eq_table_q64_lsb(&r_q64[..lo_bits]);
    let eq64_hi = build_eq_table_q64_lsb(&r_q64[lo_bits..]);
    let eq32_lo = build_eq_table_q32_lsb(&r0[..lo_bits]);
    let eq32_hi = build_eq_table_q32_lsb(&r0[lo_bits..]);
    let lo_len = 1usize << lo_bits;
    let hi_len = 1usize << (mu - lo_bits);

    let eq32_lo_i64: Vec<[i64; 4]> = eq32_lo
        .iter()
        .map(|e| [e.c[0] as i64, e.c[1] as i64, e.c[2] as i64, e.c[3] as i64])
        .collect();

    let eval_hi_block = |hi: usize| -> Q32Ext4 {
        let q64_h = eq64_hi[hi];
        let mut limb_i64 = [[0i64; 4]; MAX_TOTAL_LIMBS];
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for lo in 0..lo_len {
            let phi = q64_h.mul(eq64_lo[lo]);
            let ev = eq32_lo_i64[lo];
            decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
            decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
            for a in 0..limbs_per_coord {
                let da0 = d0[a];
                let dst0 = &mut limb_i64[a];
                dst0[0] += ev[0] * da0;
                dst0[1] += ev[1] * da0;
                dst0[2] += ev[2] * da0;
                dst0[3] += ev[3] * da0;
                let da1 = d1[a];
                let dst1 = &mut limb_i64[limbs_per_coord + a];
                dst1[0] += ev[0] * da1;
                dst1[1] += ev[1] * da1;
                dst1[2] += ev[2] * da1;
                dst1[3] += ev[3] * da1;
            }
        }
        let mut tot = Q32Ext4::ZERO;
        for k in 0..total_limbs {
            let lv = Q32Ext4 {
                c: [
                    q32_from_i64(limb_i64[k][0]),
                    q32_from_i64(limb_i64[k][1]),
                    q32_from_i64(limb_i64[k][2]),
                    q32_from_i64(limb_i64[k][3]),
                ],
            };
            tot = tot.add(rhos[k].mul(lv));
        }
        tot.mul(eq32_hi[hi])
    };
    if hi_len >= 8 && num_threads() > 1 {
        let nt = num_threads().min(hi_len);
        let blk = hi_len.div_ceil(nt);
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(hi_len);
            let mut loc = Q32Ext4::ZERO;
            for h in lo..hi {
                loc = loc.add(eval_hi_block(h));
            }
            loc
        });
        let mut tot = Q32Ext4::ZERO;
        for p in parts {
            tot = tot.add(p);
        }
        tot
    } else {
        let mut tot = Q32Ext4::ZERO;
        for hi in 0..hi_len {
            tot = tot.add(eval_hi_block(hi));
        }
        tot
    }
}

pub(crate) fn absorb_z_polys_q32(label: &[u8], zs: &[[Q32Ext4; R64_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(zs.len() * R64_D * 16);
    for poly in zs {
        for elem in poly {
            for &c in &elem.c {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    tr.absorb_bytes(label, &buf);
}

