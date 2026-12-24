//! Native `u64` Flat Unstructured Ajtai commitment (`Q32TreeAjtai`) over $R_{64, q_{32}}$.

use std::sync::Arc;

use talon_math::config::{num_threads, par_map_range};
use talon_math::ring::r64_q32::{
    PartialNtt64Q32, Q32_P, Q32Ext4, SlotAcc64Q32, build_eq_table_q32_lsb,
    negacyclic_adjoint_poly_q32, q32_from_i64, q32_mul, q32_reduce128,
};
use talon_math::ring::r64_q36::{R64_D, R64_LOG_D};
use talon_math::transcript::Shake256;

use crate::tail::Q32SisNode;

/// Domain-separated SHAKE256 digest binding a sequence of `[Q32Ext4; R64_D]` evaluation polynomials (ROM).
pub fn hash_z_polys_q32(label: &[u8], zs: &[[Q32Ext4; R64_D]]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q32_Z_POLYS_V1:");
    sh.absorb(&(label.len() as u64).to_le_bytes());
    sh.absorb(label);
    sh.absorb(&(zs.len() as u64).to_le_bytes());
    for z in zs {
        for e in z {
            for &c in &e.c {
                sh.absorb(&c.to_le_bytes());
            }
        }
    }
    let mut out = [0u8; 32];
    sh.squeeze(&mut out);
    out
}

// =============================================================================
// 1. Flat Unstructured Q32TreeAjtai (Pure MSIS, Zero Tree-vSIS, Native u64)
// =============================================================================

#[derive(Clone)]
pub struct Q32TreeAjtai {
    pub ntt: Arc<PartialNtt64Q32>,
    pub kappa: usize,
    pub n_polys: usize,
    pub a_ntt: Vec<[u32; R64_D]>,
    pub a_adj_ntt: Vec<[u32; R64_D]>,
}

impl Q32TreeAjtai {
    /// Setup a flat unstructured uniform Module-SIS matrix sampled in parallel from 256-bit SHAKE256 XOF.
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys >= 1 && kappa >= 1);

        let gen_row = |k: usize| -> (Vec<[u32; R64_D]>, Vec<[u32; R64_D]>) {
            let mut xof = Shake256::new();
            xof.absorb(b"KESTREL_Q32_TREE_ROW_V1:");
            xof.absorb(seed);
            xof.absorb(&domain_id.to_le_bytes());
            xof.absorb(&(k as u64).to_le_bytes());
            let mut row_fwd = Vec::with_capacity(n_polys);
            let mut row_adj = Vec::with_capacity(n_polys);
            let mut buf = [0u8; R64_D * 4];
            for _ in 0..n_polys {
                xof.squeeze(&mut buf);
                let mut fwd = [0u32; R64_D];
                for c in 0..R64_D {
                    let mut v = u32::from_le_bytes([
                        buf[4 * c],
                        buf[4 * c + 1],
                        buf[4 * c + 2],
                        buf[4 * c + 3],
                    ]);
                    while v >= Q32_P {
                        v = xof.squeeze_u32();
                    }
                    fwd[c] = v;
                }
                let mut adj = negacyclic_adjoint_poly_q32(&fwd);
                ntt.forward(&mut fwd);
                ntt.forward(&mut adj);
                row_fwd.push(fwd);
                row_adj.push(adj);
            }
            (row_fwd, row_adj)
        };

        let rows: Vec<_> = if kappa * n_polys >= 64 && num_threads() > 1 {
            par_map_range(kappa, gen_row)
        } else {
            (0..kappa).map(gen_row).collect()
        };

        let total = kappa * n_polys;
        let mut a_ntt = Vec::with_capacity(total);
        let mut a_adj_ntt = Vec::with_capacity(total);
        for (mut rf, mut ra) in rows {
            a_ntt.append(&mut rf);
            a_adj_ntt.append(&mut ra);
        }

        Self {
            ntt,
            kappa,
            n_polys,
            a_ntt,
            a_adj_ntt,
        }
    }

    pub fn commit_i64(&self, w: &[i64]) -> Q32SisNode {
        let np = self.n_polys;
        let k = self.kappa;
        let active_p = w.len().div_ceil(R64_D).min(np);
        if active_p == 0 || w.iter().all(|&v| v == 0) {
            return Q32SisNode::zero(k);
        }
        let w_ntt: Vec<[u32; R64_D]> = if active_p >= 64 && num_threads() > 1 {
            par_map_range(active_p, |j| {
                let mut poly = [0u32; R64_D];
                let lo = j * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    poly[t - lo] = q32_from_i64(w[t]);
                }
                self.ntt.forward(&mut poly);
                poly
            })
        } else {
            (0..active_p)
                .map(|j| {
                    let mut poly = [0u32; R64_D];
                    let lo = j * R64_D;
                    let hi = (lo + R64_D).min(w.len());
                    for t in lo..hi {
                        poly[t - lo] = q32_from_i64(w[t]);
                    }
                    self.ntt.forward(&mut poly);
                    poly
                })
                .collect()
        };

        let commit_row = |r: usize| -> [u32; R64_D] {
            let mut acc = SlotAcc64Q32::default();
            let base = r * np;
            for j in 0..active_p {
                acc.mac(&self.a_ntt[base + j], &w_ntt[j]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            poly
        };
        let polys: Vec<[u32; R64_D]> = if k >= 4 && active_p >= 64 && num_threads() > 1 {
            par_map_range(k, commit_row)
        } else {
            (0..k).map(commit_row).collect()
        };
        Q32SisNode { polys }
    }

    /// Fast factored evaluation:
    /// Computes `sum_{j=0}^{n_polys-1} eq_col[j] * <sum_{row=0}^{k-1} A_{row,j}^adj * v[row], eq_coef>`
    /// by linearly combining `B_row = sum_j eq_col[j] * A_{row,j}^adj` in NTT domain FIRST!
    fn eval_adj_dot_q32(
        &self,
        v: &[[Q32Ext4; R64_D]],
        eq_col: &[Q32Ext4],
        eq_coef: &[Q32Ext4; R64_D],
    ) -> Q32Ext4 {
        let k = self.kappa;
        let np = self.n_polys;
        debug_assert_eq!(eq_col.len(), np);

        let mut active_cols = Vec::with_capacity(np);
        for (j, &ec) in eq_col.iter().enumerate() {
            if ec != Q32Ext4::ZERO {
                active_cols.push((j, ec));
            }
        }
        if active_cols.is_empty() {
            return Q32Ext4::ZERO;
        }

        let eval_row = |row: usize| -> [Q32Ext4; R64_D] {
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

            let mut b_acc = [[0u128; R64_D]; 4];
            let base = row * np;
            for &(j, ec) in &active_cols {
                let a_poly = &self.a_adj_ntt[base + j];
                let e0 = ec.c[0] as u64;
                let e1 = ec.c[1] as u64;
                let e2 = ec.c[2] as u64;
                let e3 = ec.c[3] as u64;
                for t in 0..R64_D {
                    let av = a_poly[t] as u64;
                    b_acc[0][t] += (av * e0) as u128;
                    b_acc[1][t] += (av * e1) as u128;
                    b_acc[2][t] += (av * e2) as u128;
                    b_acc[3][t] += (av * e3) as u128;
                }
            }
            let mut b_ntt = [[0u32; R64_D]; 4];
            for lane in 0..4 {
                for t in 0..R64_D {
                    b_ntt[lane][t] = q32_reduce128(b_acc[lane][t]);
                }
            }

            let mut acc0 = SlotAcc64Q32::default();
            let mut acc1 = SlotAcc64Q32::default();
            let mut acc2 = SlotAcc64Q32::default();
            let mut acc3 = SlotAcc64Q32::default();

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

            let mut p0 = acc0.finish(&self.ntt);
            let mut p1 = acc1.finish(&self.ntt);
            let mut p2 = acc2.finish(&self.ntt);
            let mut p3 = acc3.finish(&self.ntt);
            self.ntt.inverse(&mut p0);
            self.ntt.inverse(&mut p1);
            self.ntt.inverse(&mut p2);
            self.ntt.inverse(&mut p3);
            std::array::from_fn(|c| Q32Ext4 {
                c: [p0[c], p1[c], p2[c], p3[c]],
            })
        };

        let row_polys: Vec<[Q32Ext4; R64_D]> =
            if k >= 4 && active_cols.len() >= 64 && num_threads() > 1 {
                par_map_range(k, eval_row)
            } else {
                (0..k).map(eval_row).collect()
            };

        let mut tot = Q32Ext4::ZERO;
        for poly in &row_polys {
            for c in 0..R64_D {
                tot = tot.add(poly[c].mul(eq_coef[c]));
            }
        }
        tot
    }

    pub fn expand_transpose_q32(&self, alpha_flat: &[Q32Ext4]) -> Vec<Q32Ext4> {
        let k = self.kappa;
        let np = self.n_polys;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut v_ntt = vec![[[0u32; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = alpha_flat[row * R64_D + j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let expand_col = |col: usize| -> [Q32Ext4; R64_D] {
            let mut acc0 = SlotAcc64Q32::default();
            let mut acc1 = SlotAcc64Q32::default();
            let mut acc2 = SlotAcc64Q32::default();
            let mut acc3 = SlotAcc64Q32::default();
            for row in 0..k {
                let m = &self.a_adj_ntt[row * np + col];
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
        let polys: Vec<[Q32Ext4; R64_D]> = if np >= 64 && num_threads() > 1 {
            par_map_range(np, expand_col)
        } else {
            (0..np).map(expand_col).collect()
        };
        let mut out = Vec::with_capacity(np * R64_D);
        for p in polys {
            out.extend_from_slice(&p);
        }
        out
    }

    /// Flat batched multi-block evaluation of
    /// `sum_i weight_i * (A^T alpha_flat)~(r_coef, r_poly_base[..log_size_i], fixed(off_i))`!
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
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut root = vec![[Q32Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            root[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        let mut eq_col = vec![Q32Ext4::ZERO; self.n_polys];
        for &(off, sz, w) in blocks {
            debug_assert!(sz.is_power_of_two() && off + sz <= self.n_polys);
            let log_sz = sz.trailing_zeros() as usize;
            let sub_eq = build_eq_table_q32_lsb(&r_poly_base[..log_sz]);
            for j in 0..sz {
                eq_col[off + j] = eq_col[off + j].add(w.mul(sub_eq[j]));
            }
        }
        self.eval_adj_dot_q32(&root, &eq_col, eq_coef)
    }

    pub fn eval_transpose_at_q32(&self, alpha_flat: &[Q32Ext4], r: &[Q32Ext4]) -> Q32Ext4 {
        let k = self.kappa;
        let log_np = self.n_polys.trailing_zeros() as usize;
        debug_assert!(self.n_polys.is_power_of_two());
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        debug_assert_eq!(r.len(), R64_LOG_D + log_np);

        let mut root = vec![[Q32Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            root[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        let eq_coef_vec = build_eq_table_q32_lsb(&r[..R64_LOG_D]);
        let eq_coef: [Q32Ext4; R64_D] = std::array::from_fn(|i| eq_coef_vec[i]);
        let eq_col = build_eq_table_q32_lsb(&r[R64_LOG_D..]);
        self.eval_adj_dot_q32(&root, &eq_col, &eq_coef)
    }
}
