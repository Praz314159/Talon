//! Native `u64` Tree-Ajtai commitment (`Q32TreeAjtai`) over $R_{64, q_{32}}$.

use std::sync::Arc;

use talon_math::config::{num_threads, par_for_chunks_mut, par_map_range};
use talon_math::ring::r64_q32::{
    build_eq_table_q32_lsb, negacyclic_adjoint_poly_q32, q32_from_i64, q32_mul, q32_reduce128,
    PartialNtt64Q32, Q32Ext4, SlotAcc64Q32, Q32_P,
};
use talon_math::ring::r64_q36::{R64_D, R64_LOG_D};
use talon_math::transcript::FastPrng;

use crate::tail::Q32SisNode;


// =============================================================================
// 1. Q32TreeAjtai (Native u64, ZERO u128!)
// =============================================================================

#[derive(Clone)]
pub struct Q32TreeAjtai {
    pub ntt: Arc<PartialNtt64Q32>,
    pub kappa: usize,
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub tree_depth: usize,
    pub leaf_a_ntt: Vec<[u32; R64_D]>,
    pub leaf_a_adj_ntt: Vec<[u32; R64_D]>,
    pub m0_ntt: Vec<Vec<[u32; R64_D]>>,
    pub m0_adj_ntt: Vec<Vec<[u32; R64_D]>>,
}

impl Q32TreeAjtai {
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
        max_leaf_polys: usize,
    ) -> Self {
        assert!(n_polys.is_power_of_two() && n_polys >= 1);
        let leaf_polys = max_leaf_polys.min(n_polys).next_power_of_two().min(n_polys);
        let n_leaves = n_polys / leaf_polys;
        let tree_depth = n_leaves.trailing_zeros() as usize;

        let mut prng = FastPrng::from_seed(seed, domain_id);
        let sample_poly = |prng: &mut FastPrng| -> [u32; R64_D] {
            let mut p = [0u32; R64_D];
            for c in &mut p {
                loop {
                    let v = prng.next_u64() as u32;
                    if v < Q32_P {
                        *c = v;
                        break;
                    }
                }
            }
            p
        };

        let mut leaf_a_ntt = Vec::with_capacity(kappa * leaf_polys);
        let mut leaf_a_adj_ntt = Vec::with_capacity(kappa * leaf_polys);
        for _ in 0..(kappa * leaf_polys) {
            let coeff = sample_poly(&mut prng);
            let mut fwd = coeff;
            ntt.forward(&mut fwd);
            let mut adj = negacyclic_adjoint_poly_q32(&coeff);
            ntt.forward(&mut adj);
            leaf_a_ntt.push(fwd);
            leaf_a_adj_ntt.push(adj);
        }

        let mut m0_ntt = Vec::with_capacity(tree_depth);
        let mut m0_adj_ntt = Vec::with_capacity(tree_depth);
        for _ in 0..tree_depth {
            let mut m = Vec::with_capacity(kappa * kappa);
            let mut ma = Vec::with_capacity(kappa * kappa);
            for _ in 0..(kappa * kappa) {
                let coeff = sample_poly(&mut prng);
                let mut fwd = coeff;
                ntt.forward(&mut fwd);
                let mut adj = negacyclic_adjoint_poly_q32(&coeff);
                ntt.forward(&mut adj);
                m.push(fwd);
                ma.push(adj);
            }
            m0_ntt.push(m);
            m0_adj_ntt.push(ma);
        }

        Self {
            ntt,
            kappa,
            n_polys,
            leaf_polys,
            tree_depth,
            leaf_a_ntt,
            leaf_a_adj_ntt,
            m0_ntt,
            m0_adj_ntt,
        }
    }

    pub fn subtree(&self, sub_n_polys: usize) -> Self {
        assert!(sub_n_polys.is_power_of_two() && sub_n_polys >= self.leaf_polys && sub_n_polys <= self.n_polys);
        let sub_depth = (sub_n_polys / self.leaf_polys).trailing_zeros() as usize;
        Self {
            ntt: Arc::clone(&self.ntt),
            kappa: self.kappa,
            n_polys: sub_n_polys,
            leaf_polys: self.leaf_polys,
            tree_depth: sub_depth,
            leaf_a_ntt: self.leaf_a_ntt.clone(),
            leaf_a_adj_ntt: self.leaf_a_adj_ntt.clone(),
            m0_ntt: self.m0_ntt[..sub_depth].to_vec(),
            m0_adj_ntt: self.m0_adj_ntt[..sub_depth].to_vec(),
        }
    }

    #[inline]
    pub fn apply_m0_node(&self, lvl: usize, x: &Q32SisNode) -> Q32SisNode {
        let k = self.kappa;
        let m = &self.m0_ntt[lvl];
        let mut x_ntt = x.polys.clone();
        for p in &mut x_ntt {
            self.ntt.forward(p);
        }
        let mut out = vec![[0u32; R64_D]; k];
        for r in 0..k {
            let mut acc = SlotAcc64Q32::default();
            let base = r * k;
            for c in 0..k {
                acc.mac(&m[base + c], &x_ntt[c]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            out[r] = poly;
        }
        Q32SisNode { polys: out }
    }

    #[inline]
    pub fn combine_nodes(&self, lvl: usize, left: &Q32SisNode, right: &Q32SisNode) -> Q32SisNode {
        self.apply_m0_node(lvl, left).add(right)
    }

    pub fn commit_leaf_i64(&self, leaf: &[i64]) -> Q32SisNode {
        let lp = self.leaf_polys;
        let k = self.kappa;
        let active_p = leaf.len().div_ceil(R64_D).min(lp);
        if active_p == 0 || leaf.iter().all(|&v| v == 0) {
            return Q32SisNode::zero(k);
        }
        let mut w_ntt = Vec::with_capacity(active_p);
        for j in 0..active_p {
            let mut poly = [0u32; R64_D];
            let lo = j * R64_D;
            let hi = (lo + R64_D).min(leaf.len());
            for t in lo..hi {
                poly[t - lo] = q32_from_i64(leaf[t]);
            }
            self.ntt.forward(&mut poly);
            w_ntt.push(poly);
        }
        let mut out = vec![[0u32; R64_D]; k];
        for r in 0..k {
            let mut acc = SlotAcc64Q32::default();
            let base = r * lp;
            for j in 0..active_p {
                acc.mac(&self.leaf_a_ntt[base + j], &w_ntt[j]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            out[r] = poly;
        }
        Q32SisNode { polys: out }
    }

    pub fn commit_i64(&self, w: &[i64]) -> Q32SisNode {
        let leaf_scalars = self.leaf_polys * R64_D;
        let n_leaves = self.n_polys / self.leaf_polys;
        let mut cur: Vec<Q32SisNode> = if n_leaves >= 4 && num_threads() > 1 {
            par_map_range(n_leaves, |l| {
                let lo = l * leaf_scalars;
                if lo >= w.len() {
                    Q32SisNode::zero(self.kappa)
                } else {
                    let hi = (lo + leaf_scalars).min(w.len());
                    self.commit_leaf_i64(&w[lo..hi])
                }
            })
        } else {
            (0..n_leaves)
                .map(|l| {
                    let lo = l * leaf_scalars;
                    if lo >= w.len() {
                        Q32SisNode::zero(self.kappa)
                    } else {
                        let hi = (lo + leaf_scalars).min(w.len());
                        self.commit_leaf_i64(&w[lo..hi])
                    }
                })
                .collect()
        };
        for lvl in 0..self.tree_depth {
            let next_len = cur.len() / 2;
            cur = if next_len >= 4 && num_threads() > 1 {
                par_map_range(next_len, |i| {
                    self.combine_nodes(lvl, &cur[2 * i], &cur[2 * i + 1])
                })
            } else {
                (0..next_len)
                    .map(|i| self.combine_nodes(lvl, &cur[2 * i], &cur[2 * i + 1]))
                    .collect()
            };
        }
        cur.into_iter().next().unwrap()
    }

    fn apply_m0_adj_ext4(&self, lvl: usize, v: &[[Q32Ext4; R64_D]]) -> Vec<[Q32Ext4; R64_D]> {
        let k = self.kappa;
        let ma = &self.m0_adj_ntt[lvl];
        let mut v_ntt = vec![[[0u32; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = v[row][j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let compute_col = |col: usize| -> [Q32Ext4; R64_D] {
            let mut acc0 = SlotAcc64Q32::default();
            let mut acc1 = SlotAcc64Q32::default();
            let mut acc2 = SlotAcc64Q32::default();
            let mut acc3 = SlotAcc64Q32::default();
            for row in 0..k {
                let m = &ma[row * k + col];
                acc0.mac(m, &v_ntt[row][0]);
                acc1.mac(m, &v_ntt[row][1]);
                acc2.mac(m, &v_ntt[row][2]);
                acc3.mac(m, &v_ntt[row][3]);
            }
            let mut p0 = acc0.finish(&self.ntt);
            let mut p1 = acc1.finish(&self.ntt);
            let mut p2 = acc2.finish(&self.ntt);
            let mut p3 = acc3.finish(&self.ntt);
            self.ntt.inverse(&mut p0);
            self.ntt.inverse(&mut p1);
            self.ntt.inverse(&mut p2);
            self.ntt.inverse(&mut p3);
            std::array::from_fn(|j| Q32Ext4 {
                c: [p0[j], p1[j], p2[j], p3[j]],
            })
        };
        if k >= 4 && num_threads() > 1 {
            par_map_range(k, compute_col)
        } else {
            (0..k).map(compute_col).collect()
        }
    }

    /// Fast factored leaf evaluation:
    /// Computes `sum_{j=0}^{lp-1} eq_col[j] * <sum_{row=0}^{k-1} A_{row,j}^adj * v[row], eq_coef>`
    /// by linearly combining `B_row = sum_j eq_col[j] * A_{row,j}^adj` in NTT domain FIRST,
    /// cutting `k * lp * 4` ring MACs + `4 * lp` inverse NTTs down to `16 * k` MACs + `4` inverse NTTs!
    fn eval_leaf_adj_dot_q32(
        &self,
        v: &[[Q32Ext4; R64_D]],
        eq_col: &[Q32Ext4],
        eq_coef: &[Q32Ext4; R64_D],
    ) -> Q32Ext4 {
        let k = self.kappa;
        let lp = self.leaf_polys;
        debug_assert_eq!(eq_col.len(), lp);

        // Precompute active (nonzero) columns in `eq_col` (huge win for sub-leaf blocks!).
        let mut active_cols = Vec::with_capacity(lp);
        for j in 0..lp {
            if eq_col[j] != Q32Ext4::ZERO {
                active_cols.push((j, eq_col[j]));
            }
        }
        if active_cols.is_empty() {
            return Q32Ext4::ZERO;
        }

        let mut acc0 = SlotAcc64Q32::default();
        let mut acc1 = SlotAcc64Q32::default();
        let mut acc2 = SlotAcc64Q32::default();
        let mut acc3 = SlotAcc64Q32::default();

        for row in 0..k {
            // 1. Forward NTT of v[row] (4 lanes) + 3 * v[row] for u^4 = 3 wraparound
            let mut v_ntt = [[0u32; R64_D]; 4];
            let mut v3_ntt = [[0u32; R64_D]; 4];
            for lane in 0..4 {
                for t in 0..R64_D {
                    v_ntt[lane][t] = v[row][t].c[lane];
                }
                self.ntt.forward(&mut v_ntt[lane]);
                if lane > 0 {
                    for t in 0..R64_D {
                        v3_ntt[lane][t] = q32_mul(v_ntt[lane][t], 3);
                    }
                }
            }

            // 2. Linearly combine B_row = sum_j eq_col[j] * leaf_a_adj_ntt[row, j] directly in NTT domain
            let mut b_acc = [[[0u128; R64_D]; 4]; 1];
            let base = row * lp;
            for &(j, ec) in &active_cols {
                let a_poly = &self.leaf_a_adj_ntt[base + j];
                let e0 = ec.c[0] as u64;
                let e1 = ec.c[1] as u64;
                let e2 = ec.c[2] as u64;
                let e3 = ec.c[3] as u64;
                for t in 0..R64_D {
                    let av = a_poly[t] as u64;
                    b_acc[0][0][t] += (av * e0) as u128;
                    b_acc[0][1][t] += (av * e1) as u128;
                    b_acc[0][2][t] += (av * e2) as u128;
                    b_acc[0][3][t] += (av * e3) as u128;
                }
            }
            let mut b_ntt = [[0u32; R64_D]; 4];
            for lane in 0..4 {
                for t in 0..R64_D {
                    b_ntt[lane][t] = q32_reduce128(b_acc[0][lane][t]);
                }
            }

            // 3. Accumulate B_row * v[row] over F_{q_{32}}[u]/(u^4 - 3)
            acc0.mac(&b_ntt[0], &v_ntt[0]);
            acc0.mac(&b_ntt[1], &v3_ntt[3]);
            acc0.mac(&b_ntt[2], &v3_ntt[2]);
            acc0.mac(&b_ntt[3], &v3_ntt[1]);

            acc1.mac(&b_ntt[0], &v_ntt[1]);
            acc1.mac(&b_ntt[1], &v_ntt[0]);
            acc1.mac(&b_ntt[2], &v3_ntt[3]);
            acc1.mac(&b_ntt[3], &v3_ntt[2]);

            acc2.mac(&b_ntt[0], &v_ntt[2]);
            acc2.mac(&b_ntt[1], &v_ntt[1]);
            acc2.mac(&b_ntt[2], &v_ntt[0]);
            acc2.mac(&b_ntt[3], &v3_ntt[3]);

            acc3.mac(&b_ntt[0], &v_ntt[3]);
            acc3.mac(&b_ntt[1], &v_ntt[2]);
            acc3.mac(&b_ntt[2], &v_ntt[1]);
            acc3.mac(&b_ntt[3], &v_ntt[0]);
        }

        let mut p0 = acc0.finish(&self.ntt);
        let mut p1 = acc1.finish(&self.ntt);
        let mut p2 = acc2.finish(&self.ntt);
        let mut p3 = acc3.finish(&self.ntt);
        self.ntt.inverse(&mut p0);
        self.ntt.inverse(&mut p1);
        self.ntt.inverse(&mut p2);
        self.ntt.inverse(&mut p3);

        let mut tot = Q32Ext4::ZERO;
        for c in 0..R64_D {
            let s = Q32Ext4 {
                c: [p0[c], p1[c], p2[c], p3[c]],
            };
            tot = tot.add(s.mul(eq_coef[c]));
        }
        tot
    }

    fn apply_leaf_adj_ext4(&self, v: &[[Q32Ext4; R64_D]]) -> Vec<[Q32Ext4; R64_D]> {
        let k = self.kappa;
        let lp = self.leaf_polys;
        let mut v_ntt = vec![[[0u32; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = v[row][j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let mut out = vec![[Q32Ext4::ZERO; R64_D]; lp];
        for col in 0..lp {
            let mut acc0 = SlotAcc64Q32::default();
            let mut acc1 = SlotAcc64Q32::default();
            let mut acc2 = SlotAcc64Q32::default();
            let mut acc3 = SlotAcc64Q32::default();
            for row in 0..k {
                let m = &self.leaf_a_adj_ntt[row * lp + col];
                acc0.mac(m, &v_ntt[row][0]);
                acc1.mac(m, &v_ntt[row][1]);
                acc2.mac(m, &v_ntt[row][2]);
                acc3.mac(m, &v_ntt[row][3]);
            }
            let mut p0 = acc0.finish(&self.ntt);
            let mut p1 = acc1.finish(&self.ntt);
            let mut p2 = acc2.finish(&self.ntt);
            let mut p3 = acc3.finish(&self.ntt);
            self.ntt.inverse(&mut p0);
            self.ntt.inverse(&mut p1);
            self.ntt.inverse(&mut p2);
            self.ntt.inverse(&mut p3);
            for j in 0..R64_D {
                out[col][j] = Q32Ext4 {
                    c: [p0[j], p1[j], p2[j], p3[j]],
                };
            }
        }
        out
    }

    pub fn expand_transpose_q32(&self, alpha_flat: &[Q32Ext4]) -> Vec<Q32Ext4> {
        let k = self.kappa;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut root = vec![[Q32Ext4::ZERO; R64_D]; k];
        for r in 0..k {
            root[r].copy_from_slice(&alpha_flat[r * R64_D..(r + 1) * R64_D]);
        }
        let mut nodes = vec![root];
        for lvl in (0..self.tree_depth).rev() {
            let mut next = Vec::with_capacity(nodes.len() * 2);
            for v in nodes {
                let left = self.apply_m0_adj_ext4(lvl, &v);
                next.push(left);
                next.push(v);
            }
            nodes = next;
        }
        let n_leaves = nodes.len();
        let leaf_scalars = self.leaf_polys * R64_D;
        let mut out = vec![Q32Ext4::ZERO; self.n_polys * R64_D];
        if n_leaves >= 4 && num_threads() > 1 {
            par_for_chunks_mut(&mut out, leaf_scalars, |l, dst| {
                let lp_polys = self.apply_leaf_adj_ext4(&nodes[l]);
                for (j, poly) in lp_polys.iter().enumerate() {
                    dst[j * R64_D..(j + 1) * R64_D].copy_from_slice(poly);
                }
            });
        } else {
            for (l, node) in nodes.iter().enumerate() {
                let lp_polys = self.apply_leaf_adj_ext4(node);
                let base = l * leaf_scalars;
                for (j, poly) in lp_polys.iter().enumerate() {
                    out[base + j * R64_D..base + (j + 1) * R64_D].copy_from_slice(poly);
                }
            }
        }
        out
    }

    /// Batched multi-block evaluation of `sum_i weight_i * (Tree^T alpha_flat)~(r_coef, r_poly_base[..log_size_i], fixed(off_i))`
    /// in a single shared top-down tree walk (skipping empty subtrees, skipping identity right edges,
    /// combining all `size >= leaf_polys` blocks into ONE factored leaf evaluation!).
    pub fn eval_transpose_blocks_q32(
        &self,
        alpha_flat: &[Q32Ext4],
        eq_coef: &[Q32Ext4; R64_D],
        r_poly_base: &[Q32Ext4],
        blocks: &[(usize, usize, Q32Ext4)],
    ) -> Q32Ext4 {
        if blocks.is_empty() {
            return Q32Ext4::ZERO;
        }
        let k = self.kappa;
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);

        let mut root = vec![[Q32Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            root[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }

        let mut v_at_lvl: Vec<Option<Vec<[Q32Ext4; R64_D]>>> = vec![None; self.tree_depth + 1];
        let mut small_leaf_sum = Q32Ext4::ZERO;

        #[allow(clippy::too_many_arguments)]
        fn walk(
            tree: &Q32TreeAjtai,
            lvl: usize,
            node_off: usize,
            node_size: usize,
            v: &[[Q32Ext4; R64_D]],
            r_poly_base: &[Q32Ext4],
            eq_coef: &[Q32Ext4; R64_D],
            active: &[(usize, usize, Q32Ext4)],
            v_at_lvl: &mut [Option<Vec<[Q32Ext4; R64_D]>>],
            small_leaf_sum: &mut Q32Ext4,
        ) {
            if active.is_empty() {
                return;
            }
            // Exact subtree match (block covers the entire current node): accumulate at `lvl`
            // so ALL matched blocks fold down together in ONE shared pass (`O(depth)` instead of `O(blocks * depth)`!).
            if active.len() == 1 && active[0].0 == node_off && active[0].1 == node_size {
                let w = active[0].2;
                let slot = v_at_lvl[lvl]
                    .get_or_insert_with(|| vec![[Q32Ext4::ZERO; R64_D]; tree.kappa]);
                for row in 0..tree.kappa {
                    for j in 0..R64_D {
                        slot[row][j] = slot[row][j].add(w.mul(v[row][j]));
                    }
                }
                return;
            }
            if lvl == 0 {
                // One or more sub-leaf blocks inside this leaf (`size < leaf_polys`)
                let mut eq_col = vec![Q32Ext4::ZERO; tree.leaf_polys];
                for &(off, sz, w) in active {
                    let sub_off = off - node_off;
                    let log_sz = sz.trailing_zeros() as usize;
                    let sub_eq = build_eq_table_q32_lsb(&r_poly_base[..log_sz]);
                    for j in 0..sz {
                        eq_col[sub_off + j] = eq_col[sub_off + j].add(w.mul(sub_eq[j]));
                    }
                }
                *small_leaf_sum = small_leaf_sum.add(tree.eval_leaf_adj_dot_q32(v, &eq_col, eq_coef));
                return;
            }
            let half = node_size / 2;
            let mid = node_off + half;
            let mut left_blks = Vec::new();
            let mut right_blks = Vec::new();
            for &b in active {
                if b.0 < mid {
                    left_blks.push(b);
                } else {
                    right_blks.push(b);
                }
            }
            if !left_blks.is_empty() {
                let v_left = tree.apply_m0_adj_ext4(lvl - 1, v);
                walk(
                    tree,
                    lvl - 1,
                    node_off,
                    half,
                    &v_left,
                    r_poly_base,
                    eq_coef,
                    &left_blks,
                    v_at_lvl,
                    small_leaf_sum,
                );
            }
            if !right_blks.is_empty() {
                walk(
                    tree,
                    lvl - 1,
                    mid,
                    half,
                    v,
                    r_poly_base,
                    eq_coef,
                    &right_blks,
                    v_at_lvl,
                    small_leaf_sum,
                );
            }
        }

        walk(
            self,
            self.tree_depth,
            0,
            self.n_polys,
            &root,
            r_poly_base,
            eq_coef,
            blocks,
            &mut v_at_lvl,
            &mut small_leaf_sum,
        );

        // Single shared top-down fold across all levels `self.tree_depth ..= 0`
        let mut cur_v: Option<Vec<[Q32Ext4; R64_D]>> = None;
        for lvl in (0..=self.tree_depth).rev() {
            if let Some(add_v) = v_at_lvl[lvl].take() {
                match &mut cur_v {
                    None => cur_v = Some(add_v),
                    Some(cv) => {
                        for row in 0..k {
                            for j in 0..R64_D {
                                cv[row][j] = cv[row][j].add(add_v[row][j]);
                            }
                        }
                    }
                }
            }
            if lvl > 0
                && let Some(cv) = cur_v.take() {
                    let sub_lvl = lvl - 1;
                    let rb = r_poly_base[log_leaf + sub_lvl];
                    if rb == Q32Ext4::ONE {
                        cur_v = Some(cv);
                    } else {
                        let left = self.apply_m0_adj_ext4(sub_lvl, &cv);
                        if rb == Q32Ext4::ZERO {
                            cur_v = Some(left);
                        } else {
                            let one_m = Q32Ext4::ONE.sub(rb);
                            let mut next = vec![[Q32Ext4::ZERO; R64_D]; k];
                            for row in 0..k {
                                for j in 0..R64_D {
                                    next[row][j] = one_m.mul(left[row][j]).add(rb.mul(cv[row][j]));
                                }
                            }
                            cur_v = Some(next);
                        }
                    }
                }
        }

        let mut total = small_leaf_sum;
        if let Some(v_leaf) = cur_v {
            let eq_full = build_eq_table_q32_lsb(&r_poly_base[..log_leaf]);
            total = total.add(self.eval_leaf_adj_dot_q32(&v_leaf, &eq_full, eq_coef));
        }
        total
    }

    pub fn eval_transpose_at_q32(&self, alpha_flat: &[Q32Ext4], r: &[Q32Ext4]) -> Q32Ext4 {
        let k = self.kappa;
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        debug_assert_eq!(r.len(), R64_LOG_D + log_leaf + self.tree_depth);

        let mut v = vec![[Q32Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            v[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        for lvl in (0..self.tree_depth).rev() {
            let rb = r[R64_LOG_D + log_leaf + lvl];
            if rb == Q32Ext4::ONE {
                continue;
            }
            let left = self.apply_m0_adj_ext4(lvl, &v);
            if rb == Q32Ext4::ZERO {
                v = left;
            } else {
                let one_m = Q32Ext4::ONE.sub(rb);
                for row in 0..k {
                    for j in 0..R64_D {
                        v[row][j] = one_m.mul(left[row][j]).add(rb.mul(v[row][j]));
                    }
                }
            }
        }
        let eq_coef_vec = build_eq_table_q32_lsb(&r[..R64_LOG_D]);
        let eq_coef: [Q32Ext4; R64_D] = std::array::from_fn(|i| eq_coef_vec[i]);
        let eq_col = build_eq_table_q32_lsb(&r[R64_LOG_D..R64_LOG_D + log_leaf]);
        self.eval_leaf_adj_dot_q32(&v, &eq_col, &eq_coef)
    }
}

