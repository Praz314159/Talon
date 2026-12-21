//! `Q36SisNode` and `Q36TreeAjtai` over $R_{64, q_{36}} = \Z_{q_{36}}[X]/(X^{64} + 1)$.

use std::sync::Arc;

use talon_math::config::{num_threads, par_for_chunks_mut, par_map_range};
use talon_math::error::WireError;
use talon_math::ring::r64_q36::{
    build_eq_table_q36_lsb, negacyclic_adjoint_poly_q36, q36_add, q36_from_i64, q36_sub,
    PartialNtt64Q36, Q36Ext4, SlotAcc64,
    Q36_BITS, Q36_P, R64_D, R64_LOG_D,
};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};



// =============================================================================
// 1. Q36SisNode & Q36TreeAjtai over R_64 = Z_{q_{36}}[X]/(X^64 + 1)
// =============================================================================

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

/// Binary Tree-Ajtai commitment map over $R_{64} = \Z_{q_{36}}[X]/(X^{64}+1)$
/// (`combine(left, right) = M_{lvl, 0} * left + right`).
#[derive(Clone)]
pub struct Q36TreeAjtai {
    pub ntt: Arc<PartialNtt64Q36>,
    pub kappa: usize,
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub tree_depth: usize,
    /// `leaf_a[row * leaf_polys + col]` in 8-slot NTT domain.
    pub leaf_a_ntt: Vec<[u64; R64_D]>,
    /// `leaf_a_adj[row * leaf_polys + col]` = adjoint `M_leaf^*` in 8-slot NTT domain.
    pub leaf_a_adj_ntt: Vec<[u64; R64_D]>,
    /// `m0[lvl][row * kappa + col]` in 8-slot NTT domain.
    pub m0_ntt: Vec<Vec<[u64; R64_D]>>,
    /// `m0_adj[lvl][row * kappa + col]` = adjoint `M_{lvl,0}^*` in 8-slot NTT domain.
    pub m0_adj_ntt: Vec<Vec<[u64; R64_D]>>,
}

impl Q36TreeAjtai {
    pub fn setup(
        ntt: Arc<PartialNtt64Q36>,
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
        let sample_poly = |prng: &mut FastPrng| -> [u64; R64_D] {
            let mut p = [0u64; R64_D];
            for c in &mut p {
                loop {
                    let v = prng.next_u64() & ((1u64 << 36) - 1);
                    if v < Q36_P {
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
            let mut adj = negacyclic_adjoint_poly_q36(&coeff);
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
                let mut adj = negacyclic_adjoint_poly_q36(&coeff);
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

    /// Return the subtree committing `sub_n_polys` polynomials (sharing the same leaf and lower levels).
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
    pub fn apply_m0_node(&self, lvl: usize, x: &Q36SisNode) -> Q36SisNode {
        let k = self.kappa;
        let m = &self.m0_ntt[lvl];
        let mut x_ntt = x.polys.clone();
        for p in &mut x_ntt {
            self.ntt.forward(p);
        }
        let mut out = vec![[0u64; R64_D]; k];
        for r in 0..k {
            let mut acc = SlotAcc64::default();
            let base = r * k;
            for c in 0..k {
                acc.mac(&m[base + c], &x_ntt[c]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            out[r] = poly;
        }
        Q36SisNode { polys: out }
    }

    #[inline]
    pub fn combine_nodes(&self, lvl: usize, left: &Q36SisNode, right: &Q36SisNode) -> Q36SisNode {
        self.apply_m0_node(lvl, left).add(right)
    }

    /// Commit one leaf slice of `<= leaf_polys * 64` signed integers (zero-padded if shorter).
    pub fn commit_leaf_i64(&self, leaf: &[i64]) -> Q36SisNode {
        let lp = self.leaf_polys;
        let k = self.kappa;
        let active_p = leaf.len().div_ceil(R64_D);
        let active_p = active_p.min(lp);
        if active_p == 0 || leaf.iter().all(|&v| v == 0) {
            return Q36SisNode::zero(k);
        }
        let mut w_ntt = Vec::with_capacity(active_p);
        for j in 0..active_p {
            let mut poly = [0u64; R64_D];
            let lo = j * R64_D;
            let hi = (lo + R64_D).min(leaf.len());
            for t in lo..hi {
                poly[t - lo] = q36_from_i64(leaf[t]);
            }
            self.ntt.forward(&mut poly);
            w_ntt.push(poly);
        }
        let mut out = vec![[0u64; R64_D]; k];
        for r in 0..k {
            let mut acc = SlotAcc64::default();
            let base = r * lp;
            for j in 0..active_p {
                acc.mac(&self.leaf_a_ntt[base + j], &w_ntt[j]);
            }
            let mut poly = acc.finish(&self.ntt);
            self.ntt.inverse(&mut poly);
            out[r] = poly;
        }
        Q36SisNode { polys: out }
    }

    /// Commit `w` (up to `n_polys * 64` signed integers, zero-padded to `n_polys * 64`).
    pub fn commit_i64(&self, w: &[i64]) -> Q36SisNode {
        let leaf_scalars = self.leaf_polys * R64_D;
        let n_leaves = self.n_polys / self.leaf_polys;
        let mut cur: Vec<Q36SisNode> = if n_leaves >= 4 && num_threads() > 1 {
            par_map_range(n_leaves, |l| {
                let lo = l * leaf_scalars;
                if lo >= w.len() {
                    Q36SisNode::zero(self.kappa)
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
                        Q36SisNode::zero(self.kappa)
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

    /// Apply `M_{lvl, 0}^*` to a vector of `kappa` polynomials in $\F_{q_{36}^4}[X]/(X^{64}+1)$.
    fn apply_m0_adj_ext4(&self, lvl: usize, v: &[[Q36Ext4; R64_D]]) -> Vec<[Q36Ext4; R64_D]> {
        let k = self.kappa;
        let ma = &self.m0_adj_ntt[lvl];
        // Pre-transform all 4 lanes of v[0..k] into 8-slot NTT domain
        let mut v_ntt = vec![[[0u64; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = v[row][j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let mut out = vec![[Q36Ext4::ZERO; R64_D]; k];
        for col in 0..k {
            for lane in 0..4 {
                let mut acc = SlotAcc64::default();
                for row in 0..k {
                    acc.mac(&ma[row * k + col], &v_ntt[row][lane]);
                }
                let mut poly = acc.finish(&self.ntt);
                self.ntt.inverse(&mut poly);
                for j in 0..R64_D {
                    out[col][j].c[lane] = poly[j];
                }
            }
        }
        out
    }

    /// Apply `M_leaf^*` to `v` (`kappa` polys in $\F_{q_{36}^4}[X]/(X^{64}+1)$), returning `leaf_polys` polys.
    fn apply_leaf_adj_ext4(&self, v: &[[Q36Ext4; R64_D]]) -> Vec<[Q36Ext4; R64_D]> {
        let k = self.kappa;
        let lp = self.leaf_polys;
        let mut v_ntt = vec![[[0u64; R64_D]; 4]; k];
        for row in 0..k {
            for lane in 0..4 {
                for j in 0..R64_D {
                    v_ntt[row][lane][j] = v[row][j].c[lane];
                }
                self.ntt.forward(&mut v_ntt[row][lane]);
            }
        }
        let mut out = vec![[Q36Ext4::ZERO; R64_D]; lp];
        for col in 0..lp {
            for lane in 0..4 {
                let mut acc = SlotAcc64::default();
                for row in 0..k {
                    acc.mac(&self.leaf_a_adj_ntt[row * lp + col], &v_ntt[row][lane]);
                }
                let mut poly = acc.finish(&self.ntt);
                self.ntt.inverse(&mut poly);
                for j in 0..R64_D {
                    out[col][j].c[lane] = poly[j];
                }
            }
        }
        out
    }

    /// Prover: expand full transpose vector $\bm B^\top \bm \alpha \in \F_{q_{36}^4}^{n_{\mathrm{polys}} \cdot 64}$.
    pub fn expand_transpose_q36(&self, alpha_flat: &[Q36Ext4]) -> Vec<Q36Ext4> {
        let k = self.kappa;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        let mut root = vec![[Q36Ext4::ZERO; R64_D]; k];
        for r in 0..k {
            root[r].copy_from_slice(&alpha_flat[r * R64_D..(r + 1) * R64_D]);
        }
        let mut nodes = vec![root];
        for lvl in (0..self.tree_depth).rev() {
            let mut next = Vec::with_capacity(nodes.len() * 2);
            for v in nodes {
                let left = self.apply_m0_adj_ext4(lvl, &v);
                next.push(left);
                next.push(v); // right branch is identity!
            }
            nodes = next;
        }
        let n_leaves = nodes.len();
        let leaf_scalars = self.leaf_polys * R64_D;
        let mut out = vec![Q36Ext4::ZERO; self.n_polys * R64_D];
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

    /// Verifier: evaluate $\widetilde{\bm B^\top \bm \alpha}(\bm r)$ in $O(\kappa^2 \log n_{\mathrm{polys}})$ operations!
    pub fn eval_transpose_at_q36(&self, alpha_flat: &[Q36Ext4], r: &[Q36Ext4]) -> Q36Ext4 {
        let k = self.kappa;
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        debug_assert_eq!(alpha_flat.len(), k * R64_D);
        debug_assert_eq!(r.len(), R64_LOG_D + log_leaf + self.tree_depth);

        let mut v = vec![[Q36Ext4::ZERO; R64_D]; k];
        for row in 0..k {
            v[row].copy_from_slice(&alpha_flat[row * R64_D..(row + 1) * R64_D]);
        }
        for lvl in (0..self.tree_depth).rev() {
            let rb = r[R64_LOG_D + log_leaf + lvl];
            let one_m = Q36Ext4::ONE.sub(rb);
            let left = self.apply_m0_adj_ext4(lvl, &v);
            for row in 0..k {
                for j in 0..R64_D {
                    v[row][j] = one_m.mul(left[row][j]).add(rb.mul(v[row][j]));
                }
            }
        }
        let lp_polys = self.apply_leaf_adj_ext4(&v);
        let eq_leaf = build_eq_table_q36_lsb(&r[..R64_LOG_D + log_leaf]);
        let mut acc = Q36Ext4::ZERO;
        for (j, poly) in lp_polys.iter().enumerate() {
            let base = j * R64_D;
            for c in 0..R64_D {
                acc = acc.add(poly[c].mul(eq_leaf[base + c]));
            }
        }
        acc
    }
}

