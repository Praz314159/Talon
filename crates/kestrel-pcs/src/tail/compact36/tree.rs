//! `Q36SisNode`, flat unstructured `Q36TreeAjtai` over $R_{64, q_{36}} = \Z_{q_{36}}[X]/(X^{64} + 1)$,
//! and SHAKE256 leaf commitment digests.

use std::sync::Arc;

use talon_math::config::{num_threads, par_map_range};
use talon_math::error::WireError;
use talon_math::ring::r64_q36::{
    PartialNtt64Q36, Q36_BITS, Q36_P, Q36Ext4, R64_D, R64_LOG_D, SlotAcc64, build_eq_table_q36_lsb,
    negacyclic_adjoint_poly_q36, q36_add, q36_from_i64, q36_mul, q36_reduce128, q36_sub,
};
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};

/// Commitment node in $R_{64}^\kappa$ (`kappa * 64` canonical residues mod $q_{36}$).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q36SisNode {
    pub polys: Vec<[u64; R64_D]>,
}

impl Q36SisNode {
    pub fn zero(kappa: usize) -> Self {
        Self {
            polys: vec![[0u64; R64_D]; kappa],
        }
    }

    #[inline]
    pub fn kappa(&self) -> usize {
        self.polys.len()
    }

    /// Return `true` iff every coefficient is strictly canonical (`< Q36_P`).
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.polys.iter().all(|p| p.iter().all(|&c| c < Q36_P))
    }

    /// Exact canonical packed byte size: `kappa * 64 * 36 / 8 = kappa * 288` bytes.
    #[inline]
    pub fn wire_bytes(&self) -> usize {
        self.polys.len() * (R64_D * Q36_BITS as usize / 8)
    }

    pub fn add(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q36_add(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q36_sub(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(self.polys.len() * R64_D * 8);
        for p in &self.polys {
            for &c in p {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        tr.absorb_bytes(label, &buf);
    }

    pub fn dot_q36_ext4(&self, alpha: &[Q36Ext4]) -> Q36Ext4 {
        debug_assert_eq!(alpha.len(), self.kappa() * R64_D);
        let mut acc = Q36Ext4::ZERO;
        for (row, poly) in self.polys.iter().enumerate() {
            let base = row * R64_D;
            for k in 0..R64_D {
                acc = acc.add(alpha[base + k].scale(poly[k]));
            }
        }
        acc
    }

    /// Pack `kappa * 64` 36-bit canonical residues tightly into `kappa * 288` bytes.
    pub fn write_to(&self, w: &mut ByteWriter) {
        let mut flat = Vec::with_capacity(self.kappa() * R64_D);
        for p in &self.polys {
            flat.extend_from_slice(p);
        }
        w.write_packed_u64_fixed(&flat, Q36_BITS as u8);
    }

    /// Strictly decode `kappa * 64` 36-bit canonical residues (`< Q36_P`).
    pub fn read_from(r: &mut ByteReader<'_>, kappa: usize) -> Result<Self, WireError> {
        let flat = r.read_packed_u64_fixed(kappa * R64_D, Q36_BITS as u8)?;
        let mut polys = vec![[0u64; R64_D]; kappa];
        for row in 0..kappa {
            for k in 0..R64_D {
                let v = flat[row * R64_D + k];
                if v >= Q36_P {
                    return Err(WireError::NonCanonicalFieldElement);
                }
                polys[row][k] = v;
            }
        }
        Ok(Self { polys })
    }
}

/// Domain-separated SHAKE256 digest binding a sequence of `Q36SisNode` leaf chunk commitments (ROM).
pub fn hash_q36_nodes(label: &[u8], nodes: &[Q36SisNode]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q36_NODES_V1:");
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

/// Domain-separated SHAKE256 digest binding a sequence of `[Q36Ext4; R64_D]` evaluation polynomials (ROM).
pub fn hash_z_polys_q36(label: &[u8], zs: &[[Q36Ext4; R64_D]]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q36_Z_POLYS_V1:");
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

/// Flat unstructured Module-SIS commitment map over $R_{64} = \Z_{q_{36}}[X]/(X^{64}+1)$
/// (pure flat $\mathsf{MSIS}$, zero Tree-vSIS levels).
#[derive(Clone)]
pub struct Q36TreeAjtai {
    pub ntt: Arc<PartialNtt64Q36>,
    pub kappa: usize,
    pub n_polys: usize,
    /// `a_ntt[row * n_polys + col]` in 8-slot NTT domain.
    pub a_ntt: Vec<[u64; R64_D]>,
    /// `a_adj_ntt[row * n_polys + col]` = adjoint `A^*` in 8-slot NTT domain.
    pub a_adj_ntt: Vec<[u64; R64_D]>,
}

impl Q36TreeAjtai {
    /// Setup a flat unstructured uniform Module-SIS matrix sampled in parallel from 256-bit SHAKE256 XOF.
    pub fn setup(
        ntt: Arc<PartialNtt64Q36>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys >= 1 && kappa >= 1);

        let mask36 = (1u64 << 36) - 1;
        let gen_row = |k: usize| -> (Vec<[u64; R64_D]>, Vec<[u64; R64_D]>) {
            let mut xof = Shake256::new();
            xof.absorb(b"KESTREL_Q36_TREE_ROW_V1:");
            xof.absorb(seed);
            xof.absorb(&domain_id.to_le_bytes());
            xof.absorb(&(k as u64).to_le_bytes());
            let mut row_fwd = Vec::with_capacity(n_polys);
            let mut row_adj = Vec::with_capacity(n_polys);
            let mut buf = [0u8; R64_D * 8];
            for _ in 0..n_polys {
                xof.squeeze(&mut buf);
                let mut fwd = [0u64; R64_D];
                for c in 0..R64_D {
                    let mut v = u64::from_le_bytes([
                        buf[8 * c],
                        buf[8 * c + 1],
                        buf[8 * c + 2],
                        buf[8 * c + 3],
                        buf[8 * c + 4],
                        buf[8 * c + 5],
                        buf[8 * c + 6],
                        buf[8 * c + 7],
                    ]) & mask36;
                    while v >= Q36_P {
                        v = xof.squeeze_u64() & mask36;
                    }
                    fwd[c] = v;
                }
                let mut adj = negacyclic_adjoint_poly_q36(&fwd);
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

    /// Commit `w` (up to `n_polys * 64` signed integers, zero-padded to `n_polys * 64`).
    pub fn commit_i64(&self, w: &[i64]) -> Q36SisNode {
        let np = self.n_polys;
        let k = self.kappa;
        let active_p = w.len().div_ceil(R64_D).min(np);
        if active_p == 0 || w.iter().all(|&v| v == 0) {
            return Q36SisNode::zero(k);
        }
        let w_ntt: Vec<[u64; R64_D]> = if active_p >= 64 && num_threads() > 1 {
            par_map_range(active_p, |j| {
                let mut poly = [0u64; R64_D];
                let lo = j * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    poly[t - lo] = q36_from_i64(w[t]);
                }
                self.ntt.forward(&mut poly);
                poly
            })
        } else {
            (0..active_p)
                .map(|j| {
                    let mut poly = [0u64; R64_D];
                    let lo = j * R64_D;
                    let hi = (lo + R64_D).min(w.len());
                    for t in lo..hi {
                        poly[t - lo] = q36_from_i64(w[t]);
                    }
                    self.ntt.forward(&mut poly);
                    poly
                })
                .collect()
        };

        let commit_row = |r: usize| -> [u64; R64_D] {
            let mut acc = SlotAcc64::default();
            let base = r * np;
            for j in 0..active_p {
                acc.mac(&self.a_ntt[base + j], &w_ntt[j]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            poly
        };
        let polys: Vec<[u64; R64_D]> = if k >= 4 && active_p >= 64 && num_threads() > 1 {
            par_map_range(k, commit_row)
        } else {
            (0..k).map(commit_row).collect()
        };
        Q36SisNode { polys }
    }

    /// Prover: expand full transpose vector $\bm A^\top \bm \alpha \in \F_{q_{36}^4}^{n_{\mathrm{polys}} \cdot 64}$.
    pub fn expand_transpose_q36(&self, alpha_flat: &[Q36Ext4]) -> Vec<Q36Ext4> {
        let k = self.kappa;
        let np = self.n_polys;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut v_ntt = vec![[[0u64; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = alpha_flat[row * R64_D + j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let expand_col = |col: usize| -> [Q36Ext4; R64_D] {
            let mut out = [Q36Ext4::ZERO; R64_D];
            for lane in 0..4 {
                let mut acc = SlotAcc64::default();
                for row in 0..k {
                    acc.mac(&self.a_adj_ntt[row * np + col], &v_ntt[row][lane]);
                }
                let mut poly = acc.finish(&self.ntt);
                self.ntt.inverse(&mut poly);
                for j in 0..R64_D {
                    out[j].c[lane] = poly[j];
                }
            }
            out
        };
        let polys: Vec<[Q36Ext4; R64_D]> = if np >= 64 && num_threads() > 1 {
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

    /// Fast factored evaluation over $\F_{q_{36}}[u]/(u^4 - 5)$:
    /// combines `B_row = sum_j eq_col[j] * A_{row,j}^adj` in NTT domain FIRST!
    fn eval_adj_dot_q36(
        &self,
        v: &[[Q36Ext4; R64_D]],
        eq_col: &[Q36Ext4],
        eq_coef: &[Q36Ext4; R64_D],
    ) -> Q36Ext4 {
        let k = self.kappa;
        let np = self.n_polys;
        debug_assert_eq!(eq_col.len(), np);

        let mut active_cols = Vec::with_capacity(np);
        for (j, &ec) in eq_col.iter().enumerate() {
            if ec != Q36Ext4::ZERO {
                active_cols.push((j, ec));
            }
        }
        if active_cols.is_empty() {
            return Q36Ext4::ZERO;
        }

        let eval_row = |row: usize| -> [Q36Ext4; R64_D] {
            let mut v_ntt = [[0u64; R64_D]; 4];
            let mut v5_ntt = [[0u64; R64_D]; 4];
            for lane in 0..4 {
                for t in 0..R64_D {
                    v_ntt[lane][t] = v[row][t].c[lane];
                }
                self.ntt.forward(&mut v_ntt[lane]);
                if lane > 0 {
                    for t in 0..R64_D {
                        v5_ntt[lane][t] = q36_mul(v_ntt[lane][t], 5);
                    }
                }
            }

            let mut b_acc = [[0u128; R64_D]; 4];
            let base = row * np;
            for &(j, ec) in &active_cols {
                let a_poly = &self.a_adj_ntt[base + j];
                let e0 = ec.c[0] as u128;
                let e1 = ec.c[1] as u128;
                let e2 = ec.c[2] as u128;
                let e3 = ec.c[3] as u128;
                for t in 0..R64_D {
                    let av = a_poly[t] as u128;
                    b_acc[0][t] += av * e0;
                    b_acc[1][t] += av * e1;
                    b_acc[2][t] += av * e2;
                    b_acc[3][t] += av * e3;
                }
            }
            let mut b_ntt = [[0u64; R64_D]; 4];
            for lane in 0..4 {
                for t in 0..R64_D {
                    b_ntt[lane][t] = q36_reduce128(b_acc[lane][t]);
                }
            }

            // Multiply B_row * v[row] over F_{q_{36}}[u]/(u^4 - 5)
            let mut acc0 = SlotAcc64::default();
            let mut acc1 = SlotAcc64::default();
            let mut acc2 = SlotAcc64::default();
            let mut acc3 = SlotAcc64::default();

            acc0.mac(&b_ntt[0], &v_ntt[0]);
            acc0.mac(&b_ntt[1], &v5_ntt[3]);
            acc0.mac(&b_ntt[2], &v5_ntt[2]);
            acc0.mac(&b_ntt[3], &v5_ntt[1]);

            acc1.mac(&b_ntt[0], &v_ntt[1]);
            acc1.mac(&b_ntt[1], &v_ntt[0]);
            acc1.mac(&b_ntt[2], &v5_ntt[3]);
            acc1.mac(&b_ntt[3], &v5_ntt[2]);

            acc2.mac(&b_ntt[0], &v_ntt[2]);
            acc2.mac(&b_ntt[1], &v_ntt[1]);
            acc2.mac(&b_ntt[2], &v_ntt[0]);
            acc2.mac(&b_ntt[3], &v5_ntt[3]);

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
            std::array::from_fn(|c| Q36Ext4 {
                c: [p0[c], p1[c], p2[c], p3[c]],
            })
        };

        let row_polys: Vec<[Q36Ext4; R64_D]> =
            if k >= 4 && active_cols.len() >= 64 && num_threads() > 1 {
                par_map_range(k, eval_row)
            } else {
                (0..k).map(eval_row).collect()
            };

        let mut tot = Q36Ext4::ZERO;
        for poly in &row_polys {
            for c in 0..R64_D {
                tot = tot.add(poly[c].mul(eq_coef[c]));
            }
        }
        tot
    }

    /// Flat batched multi-block evaluation.
    pub fn eval_transpose_blocks_q36(
        &self,
        alpha_flat: &[Q36Ext4],
        eq_coef: &[Q36Ext4; R64_D],
        r_poly_base: &[Q36Ext4],
        blocks: &[(usize, usize, Q36Ext4)],
    ) -> Q36Ext4 {
        if blocks.is_empty() {
            return Q36Ext4::ZERO;
        }
        let k = self.kappa;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut root = vec![[Q36Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            root[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        let mut eq_col = vec![Q36Ext4::ZERO; self.n_polys];
        for &(off, sz, w) in blocks {
            debug_assert!(sz.is_power_of_two() && off + sz <= self.n_polys);
            let log_sz = sz.trailing_zeros() as usize;
            let sub_eq = build_eq_table_q36_lsb(&r_poly_base[..log_sz]);
            for j in 0..sz {
                eq_col[off + j] = eq_col[off + j].add(w.mul(sub_eq[j]));
            }
        }
        self.eval_adj_dot_q36(&root, &eq_col, eq_coef)
    }

    /// Verifier: evaluate $\widetilde{\bm A^\top \bm \alpha}(\bm r)$ in flat factored form.
    pub fn eval_transpose_at_q36(&self, alpha_flat: &[Q36Ext4], r: &[Q36Ext4]) -> Q36Ext4 {
        let k = self.kappa;
        let log_np = self.n_polys.trailing_zeros() as usize;
        debug_assert!(self.n_polys.is_power_of_two());
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        debug_assert_eq!(r.len(), R64_LOG_D + log_np);

        let mut root = vec![[Q36Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            root[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        let eq_coef_vec = build_eq_table_q36_lsb(&r[..R64_LOG_D]);
        let eq_coef: [Q36Ext4; R64_D] = std::array::from_fn(|i| eq_coef_vec[i]);
        let eq_col = build_eq_table_q36_lsb(&r[R64_LOG_D..]);
        self.eval_adj_dot_q36(&root, &eq_col, &eq_coef)
    }
}
