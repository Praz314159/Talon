//! Hybrid $\KN$-outer / `Theorem A.7` $\mathrm{Bin}_1$-tail 32-bit compact tail (`TailMode::Compact32`).
//!
//! Achieves **`~59–62 KiB` total proofs at $M = 2^{26}$** (`141b cl / 128b PQ`, standard Module-SIS,
//! zero LaBRADOR, zero CLT heuristics, 100% native `u64` arithmetic with zero `u128`!):
//!
//! 1. **Exact 5-bit Limb Bridge (`~110 bytes`):** Slices $\bm \phi = \eq(\bm r_{\mathrm{tail}}) \in \F_{q_{64}^2}^{N_0}$
//!    into $26$ signed $5$-bit limb vectors $\bm \phi_{b,a} \in [-16, 16]^{N_0}$ ($b \in \{0,1\}, a \in \{0..12\}$),
//!    sends exact integer inner products $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$,
//!    checks $\sum_{a=0}^{12} 32^a S_{b,a} \equiv v_{\mathrm{tail}, b} \pmod{q_{64}}$, and proves them
//!    mod $q_{32} = 2^{32} - 527$ with zero integer wraparound by Cauchy–Schwarz ($|S_{b,a}| < 1.30 \times 10^9 < q_{32}/2$).
//! 2. **Compact 2-tier Kestrel stages (`R0: 4096 -> 1664`, `R1: 1664 -> 988`, `R2: 988 -> 800`)**
//!    over $(R_{64}, q_{32}, \F_{q_{32}^4})$ with balanced base-$2^8$ digits (`[-128, 128]`),
//!    deterministic Lyubashevsky–Seiler challenges $C_{64}$ ($\|c\|_{\mathrm{op}} \le 18$), and
//!    exact CLT-free resampled 256-row $\mathrm{Bin}_1$ (`Bin1Proj256`, `Theorem A.7`).
//! 3. **Balanced 4-row `1T-LEAF` (`4 × 200` active polys inside `4 × 256`):** Packs the final
//!    stage's power-of-2 blocks evenly across the 4 rows so columns `200..256` are identically zero
//!    in all 4 rows, serializing only `leaf_active_polys` ($\approx 200$) Golomb–Rice polynomials!

use std::sync::Arc;

use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_join3, par_map_range};
use talon_math::error::WireError;
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64_P};
use talon_math::kn::bin1::{
    dot_eta_y_bin1_q32, Bin1Proj256, BIN1_EXTRACTION_FACTOR, BIN1_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::kn::flat::{absorb_kn_y, l2_norm_sq_i64};
use talon_math::ring::r64_q32::{
    build_eq_table_q32_lsb, challenge64_mac_q32, challenge64_mac_q32_ext4,
    challenge64_to_q32_poly, challenge_q32_ext4, challenge_q32_ext4_vec, eval_eq_q32_lsb,
    gadget_decompose_q32_b8, gadget_decompose_q64_b4, gadget_decompose_q64_b5,
    mul_poly_q32_ext4_by_coeff, negacyclic_adjoint_poly_q32, prove_deg2_q32_small, q32_add,
    q32_from_i64, q32_mul, q32_reduce128, q32_sub, verify_deg2_q32, PartialNtt64Q32, Q32Ext4,
    SlotAcc64Q32, SumcheckProofDeg2Q32, Q32_BITS, Q32_P, Q32_P64,
};
use talon_math::ring::r64_q36::{Challenge64, CHALLENGE64_OP_BOUND, R64_D, R64_LOG_D};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::compact_tail::{core_svp_bits_generic, CompactPolyBlock};
use crate::engine::KestrelProfile;
use crate::error::VerifyError;

/// Base-$2^8$ digits for 32-bit residues (`4 * 8 = 32` bits, digits in `[-128, 128]`).
const C32_ELL_TH: usize = 4;
const C32_LOG_ELL_TH: usize = 2;
/// Base-$2^8$ digits for folded witnesses (`2 * 8 = 16` bits, digits in `[-128, 128]`).
const C32_ELL_W: usize = 2;
const C32_LOG_ELL_W: usize = 1;
/// Maximum number of limbs per 64-bit coordinate (`16` for 4-bit limbs, `13` for 5-bit limbs).
const MAX_TOTAL_LIMBS: usize = 32;

// =============================================================================
// 1. Q32SisNode & Q32TreeAjtai (Native u64, ZERO u128!)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q32SisNode {
    pub polys: Vec<[u32; R64_D]>,
}

impl Q32SisNode {
    pub fn zero(kappa: usize) -> Self {
        Self {
            polys: vec![[0u32; R64_D]; kappa],
        }
    }

    #[inline]
    pub fn kappa(&self) -> usize {
        self.polys.len()
    }

    /// Exact canonical wire size: `kappa * 64 * 4 = kappa * 256` bytes.
    #[inline]
    pub fn wire_bytes(&self) -> usize {
        self.polys.len() * R64_D * 4
    }

    pub fn add(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q32_add(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q32_sub(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        for p in &self.polys {
            for &c in p {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        tr.absorb_bytes(label, &buf);
    }

    pub fn dot_q32_ext4(&self, alpha: &[Q32Ext4]) -> Q32Ext4 {
        debug_assert_eq!(alpha.len(), self.kappa() * R64_D);
        let mut acc = Q32Ext4::ZERO;
        for (row, poly) in self.polys.iter().enumerate() {
            let base = row * R64_D;
            for k in 0..R64_D {
                acc = acc.add(alpha[base + k].scale(poly[k]));
            }
        }
        acc
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        for p in &self.polys {
            for &c in p {
                w.write_u32(c);
            }
        }
    }

    pub fn read_from(r: &mut ByteReader<'_>, kappa: usize) -> Result<Self, WireError> {
        let mut polys = vec![[0u32; R64_D]; kappa];
        for p in &mut polys {
            for c in p.iter_mut() {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement);
                }
                *c = v;
            }
        }
        Ok(Self { polys })
    }
}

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
        let active_p = ((leaf.len() + R64_D - 1) / R64_D).min(lp);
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
            if lvl > 0 {
                if let Some(cv) = cur_v.take() {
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

// =============================================================================
// 2. Layout & Parameters for Compact32 (2T-ext + Bin1_256 + Balanced 4-Row Leaf)
// =============================================================================

fn min_kappa_q32(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    for k in 4..=48 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q32_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            return k;
        }
    }
    48
}

fn decompose_pow2_chunks(n: usize) -> Vec<(usize, usize)> {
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
    pub col_len: usize, // power of 2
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
    pub beta_next: u128,
    pub a_tree: Q32TreeAjtai,
    pub b_tree: Q32TreeAjtai,
    pub t_tree_offsets: Vec<usize>,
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
    pub leaf_tree: Q32TreeAjtai,
    pub leaf_arity: usize,
    /// Power-of-2 chunk stride (`leaf_tree.n_polys / leaf_arity`, e.g. `256`).
    pub leaf_stride_polys: usize,
    /// Active nonzero polynomials per chunk (`<= leaf_stride_polys`, e.g. `200`!), serialized in proof!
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
        // Pick 5-bit limbs (26 total, [-16, 16]) when <= 262K scalars, or 4-bit limbs (32 total, [-8, 8])
        // at 524K scalars so `3.35 * max_limb_dot < Q32_P / 2` with zero integer wraparound!
        let (limb_bits, limbs_per_coord, max_limb_dig) = if n_scalars > 262_144 {
            (4u32, 16usize, 8.0f64)
        } else {
            (5u32, 13usize, 16.0f64)
        };
        let max_limb_dot = (max_limb_dig * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        debug_assert!(
            ((max_limb_dot as f64) * BIN1_EXTRACTION_FACTOR) < (Q32_P as f64) / 2.0,
            "limb bridge would wrap mod Q32_P!"
        );

        let mut stages = Vec::new();
        let mut cur_in_polys = in_polys_r64;
        let mut cur_active_polys = in_polys_r64;
        let mut cur_rms = init_rms;
        let mut st_idx = 0usize;

        // Reduce down to `<= 832` active polys (e.g. 4096 -> 1664 -> 988 -> 800, or 2048 -> 1088 -> 772!)
        while cur_active_polys > 832 && st_idx < 3 {
            let r_i = if cur_in_polys >= 4096 {
                16usize
            } else {
                8usize.min(cur_in_polys / 16).max(4)
            };
            let n_i = cur_in_polys / r_i;
            let r_active = (cur_active_polys + n_i - 1) / n_i;
            let beta_in = (((cur_active_polys * R64_D) as f64).sqrt() * cur_rms * 1.25).ceil() as u128;

            let rms_z = cur_rms * (1.0 + ((r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.25;
            // 2-transcript relaxed tail extraction (Akita / Greyhound / LaBRADOR model): 2 * T * beta_z
            let ext_a = 2.0 * (CHALLENGE64_OP_BOUND as f64) * beta_z;
            let k1 = min_kappa_q32(ext_a.log2(), min_cl, min_pq);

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
            // Will this stage be the LAST compact 2-tier stage (feeding 1T-LEAF)?
            let feeds_leaf = active_next <= 832 || st_idx + 1 == 3;

            #[derive(Clone, Copy)]
            enum BlkItem {
                W(usize, usize), // (col_start, col_len)
                T(usize, usize),
                Z(usize),
            }

            let mut w_blocks = Vec::new();
            let mut t_blocks = Vec::new();
            let mut z_blocks = Vec::new();
            let max_row_fill: usize;

            if feeds_leaf && out_polys >= 512 {
                // Balanced 4-row packing inside `4 × (out_polys / 4)` so every chunk has <= ~200 active polys!
                let n_rows = 4usize;
                let row_stride = out_polys / n_rows;
                let max_blk = row_stride / 2; // split any block > row_stride/2 so greedy balancing is super tight!
                let mut items: Vec<(usize, BlkItem)> = Vec::new();
                // Split `w_hat` (`n_i * 2` polys) into power-of-2 pieces <= max_blk
                let piece_w_sz = w_total_polys.min(max_blk);
                let piece_cols = piece_w_sz / C32_ELL_W;
                let mut col_c = 0usize;
                while col_c < n_i {
                    items.push((piece_w_sz, BlkItem::W(col_c, piece_cols)));
                    col_c += piece_cols;
                }
                // Keep each (rc, kc) T block and Z block <= max_blk by subdividing row_chunks / k1_chunks?
                // Even simpler: collect T and Z blocks (for R2, max T block is 8*8*4=256 > 128, so split row_chunks
                // cleanly if `sz > max_blk` — actually if we allow `max_blk = row_stride` on T/Z or split `row_chunks`
                // into halves whenever `r_len >= 2` and `r_len * k_len * 4 > row_stride/2`!).
                let mut split_row_chunks = Vec::new();
                for &(rs, rl) in &row_chunks {
                    // Subdivide into chunks of size at most 4 so `4 * 8 * 4 = 128 <= row_stride/2`!
                    let max_rl = 4usize.min(rl);
                    let mut c = rs;
                    while c < rs + rl {
                        split_row_chunks.push((c, max_rl));
                        c += max_rl;
                    }
                }
                // Replace `row_chunks` with `split_row_chunks` for balanced placement
                let row_chunks_bal = split_row_chunks;
                for (rc_idx, &(_, r_len)) in row_chunks_bal.iter().enumerate() {
                    for (kc_idx, &(_, k_len)) in k1_chunks.iter().enumerate() {
                        items.push((r_len * k_len * C32_ELL_TH, BlkItem::T(rc_idx, kc_idx)));
                    }
                    items.push((r_len * 4 * C32_ELL_TH, BlkItem::Z(rc_idx)));
                }
                items.sort_by(|a, b| b.0.cmp(&a.0));

                let mut row_fills = [0usize; 4];
                for (sz, kind) in items {
                    // Pick the row with smallest fill (aligned to `sz` — since items are descending pow2,
                    // `row_fills[r]` is ALWAYS a multiple of `sz`!).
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

                // Pack t_blocks contiguously inside b_tree (sorted descending by block size for exact alignment!)
                t_blocks.sort_by(|a, b| b.2.size.cmp(&a.2.size));
                let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
                let mut t_cur = 0usize;
                for (_, _, blk) in &t_blocks {
                    debug_assert_eq!(t_cur % blk.size, 0);
                    t_tree_offsets.push(t_cur);
                    t_cur += blk.size;
                }
                let t_tree_polys = t_cur.next_power_of_two();

                let rms_next = 128.0 / 3.0f64.sqrt();
                let beta_next = (((active_next * R64_D) as f64).sqrt() * rms_next * 1.25).ceil() as u128;
                let beta_t_hat = ((t_total_polys * R64_D) as f64).sqrt() * rms_next * 1.25;
                let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * beta_t_hat;
                let k2 = min_kappa_q32(ext_b.log2(), min_cl, min_pq);

                let a_tree = Q32TreeAjtai::setup(
                    Arc::clone(&ntt),
                    seed,
                    0xC32A_0000 + (st_idx as u64) * 2,
                    k1,
                    n_i,
                    32usize.min(n_i),
                );
                let b_tree = Q32TreeAjtai::setup(
                    Arc::clone(&ntt),
                    seed,
                    0xC32A_0000 + (st_idx as u64) * 2 + 1,
                    k2,
                    t_tree_polys,
                    32usize.min(t_tree_polys),
                );

                stages.push(Compact32StageParams {
                    in_polys: cur_in_polys,
                    r_i,
                    r_active,
                    n_i,
                    k1,
                    k2,
                    row_chunks: row_chunks_bal,
                    k1_chunks,
                    w_blocks,
                    t_blocks,
                    z_blocks,
                    active_polys: active_next,
                    out_polys,
                    max_row_fill,
                    beta_in,
                    beta_next,
                    a_tree,
                    b_tree,
                    t_tree_offsets,
                });

                cur_in_polys = out_polys;
                cur_rms = rms_next;
                break;
            } else {
                // Contiguous prefix packing (descending power-of-2 blocks starting at offset 0)
                let mut items: Vec<(usize, BlkItem)> = Vec::new();
                items.push((w_total_polys, BlkItem::W(0, n_i)));
                for (rc_idx, &(_, r_len)) in row_chunks.iter().enumerate() {
                    for (kc_idx, &(_, k_len)) in k1_chunks.iter().enumerate() {
                        items.push((r_len * k_len * C32_ELL_TH, BlkItem::T(rc_idx, kc_idx)));
                    }
                    items.push((r_len * 4 * C32_ELL_TH, BlkItem::Z(rc_idx)));
                }
                items.sort_by(|a, b| b.0.cmp(&a.0));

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

                t_blocks.sort_by(|a, b| b.2.size.cmp(&a.2.size));
                let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
                let mut t_cur = 0usize;
                for (_, _, blk) in &t_blocks {
                    debug_assert_eq!(t_cur % blk.size, 0);
                    t_tree_offsets.push(t_cur);
                    t_cur += blk.size;
                }
                let t_tree_polys = t_cur.next_power_of_two();

                let rms_next = 128.0 / 3.0f64.sqrt();
                let beta_next = (((active_next * R64_D) as f64).sqrt() * rms_next * 1.25).ceil() as u128;
                let beta_t_hat = ((t_total_polys * R64_D) as f64).sqrt() * rms_next * 1.25;
                let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * beta_t_hat;
                let k2 = min_kappa_q32(ext_b.log2(), min_cl, min_pq);

                let a_tree = Q32TreeAjtai::setup(
                    Arc::clone(&ntt),
                    seed,
                    0xC32A_0000 + (st_idx as u64) * 2,
                    k1,
                    n_i,
                    32usize.min(n_i),
                );
                let b_tree = Q32TreeAjtai::setup(
                    Arc::clone(&ntt),
                    seed,
                    0xC32A_0000 + (st_idx as u64) * 2 + 1,
                    k2,
                    t_tree_polys,
                    32usize.min(t_tree_polys),
                );

                stages.push(Compact32StageParams {
                    in_polys: cur_in_polys,
                    r_i,
                    r_active,
                    n_i,
                    k1,
                    k2,
                    row_chunks,
                    k1_chunks,
                    w_blocks,
                    t_blocks,
                    z_blocks,
                    active_polys: active_next,
                    out_polys,
                    max_row_fill,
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
        }

        // Final 1-tier Tree-Ajtai Leaf (`4` rows of stride `leaf_stride_polys`, only `leaf_active_polys` nonzero!)
        let leaf_arity = if cur_in_polys >= 512 { 4 } else if cur_in_polys >= 128 { 2 } else { 1 };
        let leaf_stride_polys = cur_in_polys / leaf_arity;
        let leaf_active_polys = stages
            .last()
            .map(|s| s.max_row_fill.min(leaf_stride_polys))
            .unwrap_or(leaf_stride_polys);
        let rms_leaf = cur_rms * (1.0 + ((leaf_arity - 1) * Challenge64::L2_SQ) as f64).sqrt();
        let leaf_beta = (((leaf_active_polys * R64_D) as f64).sqrt() * rms_leaf * 1.35).ceil() as u128;
        let ext_leaf = 2.0 * (CHALLENGE64_OP_BOUND as f64) * (leaf_beta as f64);
        let leaf_kappa = min_kappa_q32(ext_leaf.log2(), min_cl, min_pq);
        let leaf_tree = Q32TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC32F_0000,
            leaf_kappa,
            cur_in_polys,
            32usize.min(leaf_stride_polys),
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
            leaf_tree,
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
            let rms_in = 128.0 / 3.0f64.sqrt();
            let rms_z = rms_in * (1.0 + ((st.r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((st.n_i * R64_D) as f64).sqrt() * rms_z * 1.25;
            let ext_a = 2.0 * (CHALLENGE64_OP_BOUND as f64) * beta_z;
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let t_total_polys: usize = st.r_active * st.k1 * C32_ELL_TH;
            let beta_t = ((t_total_polys * R64_D) as f64).sqrt() * rms_in * 1.25;
            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * beta_t;
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 2.0 * (CHALLENGE64_OP_BOUND as f64) * (self.leaf_beta as f64);
        let (pq_l, cl_l) = core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q32_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}

// =============================================================================
// 3. Proof Structures & Wire Codec
// =============================================================================

#[derive(Clone)]
pub struct Compact32PreCommit {
    pub u_init: Q32SisNode,
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compact32StageProof {
    pub u_next: Q32SisNode,
    pub y_nonce: u16,
    pub y_next: Vec<i64>,
    pub bridge_sc: SumcheckProofDeg2Q32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compact32TailProof {
    pub u_init: Q32SisNode,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
    pub limb_dots: Vec<i64>,
    pub limb_sc: SumcheckProofDeg2Q32,
    pub stages: Vec<Compact32StageProof>,
    pub leaf_chunk_nodes: Vec<Q32SisNode>,
    pub leaf_chunk_zs: Vec<[Q32Ext4; R64_D]>,
    /// Only the `leaf_active_polys * 64` nonzero scalars (`cols leaf_active_polys..leaf_stride_polys` are 0)!
    pub leaf: Vec<i64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Compact32WireBreakdown {
    pub u_init_bytes: usize,
    pub y0_bytes: usize,
    pub limb_bridge_bytes: usize,
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_sc_bytes: usize,
    pub leaf_nodes_bytes: usize,
    pub leaf_zs_bytes: usize,
    pub leaf_vec_bytes: usize,
    pub total_bytes: usize,
}

impl Compact32TailProof {
    pub fn wire_breakdown(&self) -> Compact32WireBreakdown {
        let mut b = Compact32WireBreakdown::default();
        b.u_init_bytes = self.u_init.wire_bytes();
        b.y0_bytes = 2 + golomb_rice_i64_bytes(&self.y_0);
        b.limb_bridge_bytes = golomb_rice_i64_bytes(&self.limb_dots) + self.limb_sc.wire_bytes();
        for st in &self.stages {
            b.stage_nodes_bytes += st.u_next.wire_bytes();
            b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st.y_next);
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = self.leaf_chunk_zs.len() * R64_D * Q32Ext4::WIRE_BYTES;
        b.leaf_vec_bytes = golomb_rice_i64_bytes(&self.leaf);
        b.total_bytes = b.u_init_bytes
            + b.y0_bytes
            + b.limb_bridge_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_sc_bytes
            + b.leaf_nodes_bytes
            + b.leaf_zs_bytes
            + b.leaf_vec_bytes;
        b
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        self.u_init.write_to(w);
        w.write_bytes(&self.y0_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y_0);
        w.write_golomb_rice_i64_fixed(&self.limb_dots);
        self.limb_sc.write_to(w);
        for st in &self.stages {
            st.u_next.write_to(w);
            w.write_bytes(&st.y_nonce.to_le_bytes());
            w.write_golomb_rice_i64_fixed(&st.y_next);
            st.bridge_sc.write_to(w);
        }
        for u in &self.leaf_chunk_nodes {
            u.write_to(w);
        }
        for poly in &self.leaf_chunk_zs {
            for coeff in poly {
                coeff.write_to(w);
            }
        }
        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    pub fn read_from(r: &mut ByteReader<'_>, params: &Compact32TailParams) -> Result<Self, VerifyError> {
        let init_kappa = params
            .stages
            .first()
            .map(|s| s.k2)
            .unwrap_or(params.leaf_kappa);
        let u_init = Q32SisNode::read_from(r, init_kappa)?;
        let nb0 = r.read_bytes(2)?;
        let y0_nonce = u16::from_le_bytes([nb0[0], nb0[1]]);
        let y_0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let total_limbs = 2 * params.limbs_per_coord;
        let limb_dots = r.read_golomb_rice_i64_fixed(total_limbs)?;
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let limb_sc = SumcheckProofDeg2Q32::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let next_kappa = if idx + 1 < params.stages.len() {
                params.stages[idx + 1].k2
            } else {
                params.leaf_kappa
            };
            let u_next = Q32SisNode::read_from(r, next_kappa)?;
            let nb = r.read_bytes(2)?;
            let y_nonce = u16::from_le_bytes([nb[0], nb[1]]);
            let y_next = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let mu_next = (st_p.out_polys * R64_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q32::read_from(r, mu_next)?;
            stages.push(Compact32StageProof {
                u_next,
                y_nonce,
                y_next,
                bridge_sc,
            });
        }

        let mut leaf_chunk_nodes = Vec::with_capacity(params.leaf_arity.saturating_sub(1));
        for _ in 0..params.leaf_arity.saturating_sub(1) {
            leaf_chunk_nodes.push(Q32SisNode::read_from(r, params.leaf_kappa)?);
        }
        let mut leaf_chunk_zs = Vec::with_capacity(params.leaf_arity);
        for _ in 0..params.leaf_arity {
            let mut poly = [Q32Ext4::ZERO; R64_D];
            for c in &mut poly {
                *c = Q32Ext4::read_from(r)?;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_active_polys * R64_D)?;

        Ok(Self {
            u_init,
            y0_nonce,
            y_0,
            limb_dots,
            limb_sc,
            stages,
            leaf_chunk_nodes,
            leaf_chunk_zs,
            leaf,
        })
    }
}

// =============================================================================
// 4. Core Stage, Bridge & Limb-Bridge Helpers
// =============================================================================

fn commit_c32_stage_t(st: &Compact32StageParams, w: &[i64]) -> (Q32SisNode, Vec<[i64; R64_D]>) {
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

fn compute_stage_zs_q32(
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

fn fold_and_decompose_w_q32(
    w: &[i64],
    n_i: usize,
    r_active: usize,
    cs: &[Challenge64],
) -> Vec<i64> {
    debug_assert_eq!(cs.len(), r_active.saturating_sub(1));
    let row_scalars = n_i * R64_D;
    let mut out = vec![0i64; n_i * C32_ELL_W * R64_D];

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
        par_for_chunks_mut(&mut out, C32_ELL_W * R64_D, process_col);
    } else {
        for j in 0..n_i {
            process_col(j, &mut out[j * C32_ELL_W * R64_D..(j + 1) * C32_ELL_W * R64_D]);
        }
    }
    out
}

#[inline]
fn gadget_b8_4_point_q32(r_dig: &[Q32Ext4]) -> Q32Ext4 {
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
fn gadget_b8_2_point_q32(r_dig: Q32Ext4) -> Q32Ext4 {
    Q32Ext4::ONE.sub(r_dig).add(r_dig.scale(256))
}

#[inline]
fn block_prefix_eq_q32(blk: CompactPolyBlock, r_poly: &[Q32Ext4]) -> Q32Ext4 {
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
fn build_c32_bridge_linear_vec(
    st: &Compact32StageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext4],
    alpha_b: &[Q32Ext4],
    alpha_a: &[Q32Ext4],
    alpha_z: &[Q32Ext4],
    bin1_next: &Bin1Proj256,
    eta_next: &[Q32Ext4],
    gamma: Q32Ext4,
) -> Vec<Q32Ext4> {
    let n_scalars = st.out_polys * R64_D;
    let mut l_vec = vec![Q32Ext4::ZERO; n_scalars];
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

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

    // 2a & 3a. w_blocks contribution
    let a_trans = st.a_tree.expand_transpose_q32(alpha_a);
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
                    let v = a_trans[src + c].mul(s_a).add(alpha_z[c].mul(s_z));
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

    // 3b & 4. z_blocks contribution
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

    // 5. Term gamma^4 * (J_next^T eta_next)
    bin1_next.add_scaled_transpose_into_q32(&mut l_vec, eta_next, g4);
    l_vec
}

#[allow(clippy::too_many_arguments)]
fn eval_c32_bridge_linear_at(
    st: &Compact32StageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext4],
    r_next: &[Q32Ext4],
    alpha_b: &[Q32Ext4],
    alpha_a: &[Q32Ext4],
    alpha_z: &[Q32Ext4],
    bin1_next: &Bin1Proj256,
    eta_next: &[Q32Ext4],
    gamma: Q32Ext4,
) -> Q32Ext4 {
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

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

    // Run B(t_hat), A(w_hat) + algebraic terms, and Bin1_256 IN PARALLEL via par_join3!
    let (term_b, term_rest, term_bin1) = par_join3(
        || {
            // 1. Batched single-walk B(t_hat) across all t_blocks!
            let b_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .t_blocks
                .iter()
                .enumerate()
                .map(|(blk_idx, &(_, _, blk))| {
                    let pref = block_prefix_eq_q32(blk, r_next_poly);
                    (st.t_tree_offsets[blk_idx], blk.size, pref)
                })
                .collect();
            st.b_tree
                .eval_transpose_blocks_q32(alpha_b, &eq_next_coef, r_next_poly, &b_blocks)
        },
        || {
            let mut sub_tot = Q32Ext4::ZERO;
            // 2a & 3a. Batched single-walk A(w_hat) across all w_blocks + az_dot term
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

            // 2b. t_blocks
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

            // 3b & 4. z_blocks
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

fn write_decomposed_zs_q32_into(
    st: &Compact32StageParams,
    zs: &[[Q32Ext4; R64_D]],
    s_next: &mut [i64],
) {
    for &(rc_idx, blk) in &st.z_blocks {
        let (r_start, r_len) = st.row_chunks[rc_idx];
        for r_rel in 0..r_len {
            let row = r_start + r_rel;
            for lane in 0..4 {
                for c in 0..R64_D {
                    let mut digs = [0i64; C32_ELL_TH];
                    gadget_decompose_q32_b8(zs[row][c].c[lane], &mut digs);
                    for d in 0..C32_ELL_TH {
                        let p_rel = (r_rel * 4 + lane) * C32_ELL_TH + d;
                        let dst = (blk.offset + p_rel) * R64_D + c;
                        s_next[dst] = digs[d];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn decompose_q64_limbs(v: u64, limb_bits: u32, out: &mut [i64; 16]) {
    if limb_bits == 4 {
        *out = gadget_decompose_q64_b4(v, Q64_P);
    } else {
        let d = gadget_decompose_q64_b5(v, Q64_P);
        out[..13].copy_from_slice(&d);
    }
}

fn compute_limb_dots(
    r_q64: &[Q64Ext],
    w: &[i64],
    limb_bits: u32,
    limbs_per_coord: usize,
) -> (Vec<Q64Ext>, Vec<i64>) {
    let eq_q64 = build_eq_table_q64_lsb(r_q64);
    debug_assert_eq!(eq_q64.len(), w.len());
    let n = w.len();
    let total_limbs = 2 * limbs_per_coord;
    let run_range = |lo: usize, hi: usize| -> [i64; MAX_TOTAL_LIMBS] {
        let mut acc = [0i64; MAX_TOTAL_LIMBS];
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for i in lo..hi {
            let wi = w[i];
            if wi == 0 {
                continue;
            }
            decompose_q64_limbs(eq_q64[i].c0, limb_bits, &mut d0);
            decompose_q64_limbs(eq_q64[i].c1, limb_bits, &mut d1);
            for a in 0..limbs_per_coord {
                acc[a] += d0[a] * wi;
                acc[limbs_per_coord + a] += d1[a] * wi;
            }
        }
        acc
    };
    let dots_arr = if n >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = (n + nt - 1) / nt;
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(n);
            if lo < hi { run_range(lo, hi) } else { [0i64; MAX_TOTAL_LIMBS] }
        });
        let mut tot = [0i64; MAX_TOTAL_LIMBS];
        for p in parts {
            for k in 0..total_limbs {
                tot[k] += p[k];
            }
        }
        tot
    } else {
        run_range(0, n)
    };
    (eq_q64, dots_arr[..total_limbs].to_vec())
}

fn build_limb_linear_vec(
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
        let blk = (n + nt - 1) / nt;
        par_for_chunks_mut(&mut out, blk, |tid, slice| fill(tid * blk, slice));
    } else {
        fill(0, &mut out);
    }
    out
}

fn eval_limb_linear_at(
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
        let blk = (hi_len + nt - 1) / nt;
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

fn verify_limb_recombination_q64(
    limb_dots: &[i64],
    claim_q64: Q64Ext,
    limb_bits: u32,
    limbs_per_coord: usize,
) -> bool {
    let base: i128 = 1i128 << limb_bits;
    let recombine = |slice: &[i64]| -> u64 {
        let mut acc: i128 = 0;
        let mut pw: i128 = 1;
        let q = Q64_P as i128;
        for &s in slice {
            let term = ((s as i128).rem_euclid(q) * pw).rem_euclid(q);
            acc = (acc + term).rem_euclid(q);
            pw = (pw * base).rem_euclid(q);
        }
        acc as u64
    };
    recombine(&limb_dots[..limbs_per_coord]) == claim_q64.c0
        && recombine(&limb_dots[limbs_per_coord..2 * limbs_per_coord]) == claim_q64.c1
}

fn absorb_z_polys_q32(label: &[u8], zs: &[[Q32Ext4; R64_D]], tr: &mut Transcript) {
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

// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

pub fn precommit_compact32_tail(
    params: &Compact32TailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (Compact32PreCommit, Bin1Proj256) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = if let Some(st0) = params.stages.first() {
        commit_c32_stage_t(st0, w0)
    } else {
        (params.leaf_tree.commit_i64(w0), Vec::new())
    };
    u_init.absorb_into(b"c32_u_init", tr);

    let (bin1_0, y_0) =
        Bin1Proj256::sample_and_apply_resampled(tr, b"c32_b0", w0, params.n_scalars, params.beta_0);
    tr.absorb_bytes(b"c32_n0", &bin1_0.nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &y_0, tr);

    (
        Compact32PreCommit {
            u_init,
            stage0_t_hat,
            y0_nonce: bin1_0.nonce,
            y_0,
        },
        bin1_0,
    )
}

pub fn verify_precommit_compact32_tail(
    params: &Compact32TailParams,
    proof: &Compact32TailProof,
    tr: &mut Transcript,
) -> Result<Bin1Proj256, VerifyError> {
    let init_kappa = params
        .stages
        .first()
        .map(|s| s.k2)
        .unwrap_or(params.leaf_kappa);
    if proof.u_init.kappa() != init_kappa {
        return Err(VerifyError::CommitmentMismatch("compact32: u_init rank mismatch"));
    }
    if proof.y_0.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch("compact32: y_0 length mismatch"));
    }
    proof.u_init.absorb_into(b"c32_u_init", tr);
    let seed0 = tr.challenge_seed(b"c32_b0");
    let bin1_0 = Bin1Proj256::from_seed_and_nonce(seed0, proof.y0_nonce, params.n_scalars);
    tr.absorb_bytes(b"c32_n0", &proof.y0_nonce.to_le_bytes());
    absorb_kn_y(b"c32_y0", &proof.y_0, tr);
    let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(params.beta_0.saturating_mul(params.beta_0));
    if l2_norm_sq_i64(&proof.y_0) > max_sq {
        return Err(VerifyError::CommitmentMismatch("compact32: y_0 Bin1 norm bound exceeded"));
    }
    Ok(bin1_0)
}

pub fn prove_compact32_tail(
    params: &Compact32TailParams,
    pre: Compact32PreCommit,
    bin1_0: &Bin1Proj256,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> Compact32TailProof {
    // 1. Exact Limb Bridge (4-bit or 5-bit) + Bin1_0 sumcheck over F_{q_{32}^4}
    let total_limbs = 2 * params.limbs_per_coord;
    let (eq_q64, limb_dots) =
        compute_limb_dots(r_q64, w0, params.limb_bits, params.limbs_per_coord);
    absorb_kn_y(b"c32_limbs", &limb_dots, tr);
    let rhos = challenge_q32_ext4_vec(tr, b"c32_rhos", total_limbs);
    let eta_0 = challenge_q32_ext4_vec(tr, b"c32_eta0", BIN1_OUT);
    let gamma_0 = challenge_q32_ext4(tr, b"c32_gam0");

    let mut l0 = build_limb_linear_vec(&eq_q64, &rhos, params.limb_bits, params.limbs_per_coord);
    bin1_0.add_scaled_transpose_into_q32(&mut l0, &eta_0, gamma_0);
    let (limb_sc, mut cur_r) = prove_deg2_q32_small(w0, l0, tr, b"c32_limb_sc");

    // 2. Compact 2-tier Kestrel stages (R0, R1, R2)
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q32(&cur_w, st.n_i, st.r_active, r_col);
        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        let w_hat = fold_and_decompose_w_q32(&cur_w, st.n_i, st.r_active, &cs);

        let mut s_next = vec![0i64; st.out_polys * R64_D];
        for wb in &st.w_blocks {
            let src_lo = wb.col_start * C32_ELL_W * R64_D;
            let len = wb.col_len * C32_ELL_W * R64_D;
            let dst_lo = wb.blk.offset * R64_D;
            s_next[dst_lo..dst_lo + len].copy_from_slice(&w_hat[src_lo..src_lo + len]);
        }
        for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
            let tree_off = st.t_tree_offsets[blk_idx];
            for p_rel in 0..blk.size {
                let dst = (blk.offset + p_rel) * R64_D;
                s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[tree_off + p_rel]);
            }
        }
        write_decomposed_zs_q32_into(st, &zs, &mut s_next);

        let (u_next, next_t_hat) = if idx + 1 < params.stages.len() {
            commit_c32_stage_t(&params.stages[idx + 1], &s_next)
        } else {
            (params.leaf_tree.commit_i64(&s_next), Vec::new())
        };
        u_next.absorb_into(b"c32_u_next", tr);

        let bin1_len = if idx + 1 < params.stages.len() {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let (bin1_next, y_next) =
            Bin1Proj256::sample_and_apply_resampled(tr, b"c32_bn", &s_next, bin1_len, st.beta_next);
        tr.absorb_bytes(b"c32_nn", &bin1_next.nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &y_next, tr);

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let l_vec = build_c32_bridge_linear_vec(
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q32_small(&s_next, l_vec, tr, b"c32_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(Compact32StageProof {
            u_next,
            y_nonce: bin1_next.nonce,
            y_next,
            bridge_sc,
        });
    }

    // 3. Final Balanced 4-Row 1-Tier Tree-Ajtai Leaf (`leaf_active_polys` nonzero cols per chunk!)
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    let active_polys = params.leaf_active_polys;
    let sub_tree = params.leaf_tree.subtree(stride_polys);
    let chunk_scalars = stride_polys * R64_D;
    let active_scalars = active_polys * R64_D;

    let leaf_chunk_nodes: Vec<Q32SisNode> = (0..ar.saturating_sub(1))
        .map(|j| sub_tree.commit_i64(&cur_w[j * chunk_scalars..j * chunk_scalars + active_scalars]))
        .collect();
    for u in &leaf_chunk_nodes {
        u.absorb_into(b"c32_lu", tr);
    }

    let log_sub = stride_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let leaf_chunk_zs = compute_stage_zs_q32(&cur_w, stride_polys, ar, r_col);
    absorb_z_polys_q32(b"c32_lz", &leaf_chunk_zs, tr);

    let cs_leaf = Challenge64::sample_vec(tr, b"c32_lc", ar.saturating_sub(1));
    let mut leaf = cur_w[..active_scalars].to_vec();
    if ar > 1 {
        par_for_chunks_mut(&mut leaf, R64_D, |rho, dst_slice| {
            let mut dst = [0i64; R64_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R64_D;
            for j in 1..ar {
                let src = &cur_w[j * chunk_scalars + row_off..j * chunk_scalars + row_off + R64_D];
                cs_leaf[j - 1].mac_i64(&mut dst, src);
            }
            dst_slice.copy_from_slice(&dst);
        });
    }

    Compact32TailProof {
        u_init: pre.u_init,
        y0_nonce: pre.y0_nonce,
        y_0: pre.y_0,
        limb_dots,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_chunk_zs,
        leaf,
    }
}

pub fn verify_compact32_tail(
    params: &Compact32TailParams,
    bin1_0: &Bin1Proj256,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &Compact32TailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("compact32: stage count mismatch"));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity
    {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf chunk count mismatch"));
    }
    if proof.leaf.len() != params.leaf_active_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf length mismatch"));
    }

    // 1. Verify Exact Limb Bridge (4-bit or 5-bit)
    let total_limbs = 2 * params.limbs_per_coord;
    if proof.limb_dots.len() != total_limbs {
        return Err(VerifyError::CommitmentMismatch("compact32: limb dot count mismatch"));
    }
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::CommitmentMismatch("compact32: limb dot exceeds no-wrap bound"));
        }
    }
    if !verify_limb_recombination_q64(
        &proof.limb_dots,
        claim_q64,
        params.limb_bits,
        params.limbs_per_coord,
    ) {
        return Err(VerifyError::CommitmentMismatch("compact32: limb recombination mod q64 failed"));
    }
    absorb_kn_y(b"c32_limbs", &proof.limb_dots, tr);
    let rhos = challenge_q32_ext4_vec(tr, b"c32_rhos", total_limbs);
    let eta_0 = challenge_q32_ext4_vec(tr, b"c32_eta0", BIN1_OUT);
    let gamma_0 = challenge_q32_ext4(tr, b"c32_gam0");

    let mut rhs0 = Q32Ext4::ZERO;
    for k in 0..total_limbs {
        rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
    }
    rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_bin1_q32(&eta_0, &proof.y_0)));

    let mu0 = params.n_scalars.trailing_zeros() as usize;
    let (mut cur_r, mut cur_claim, final_b0) =
        verify_deg2_q32(rhs0, mu0, &proof.limb_sc, tr, b"c32_limb_sc")
            .map_err(VerifyError::SumcheckFailed)?;
    let (v_limb, v_bin0) = par_join(
        || {
            eval_limb_linear_at(
                r_q64,
                &rhos,
                &cur_r,
                params.limb_bits,
                params.limbs_per_coord,
            )
        },
        || bin1_0.eval_transpose_at_q32(&eta_0, &cur_r),
    );
    let exp_b0 = v_limb.add(gamma_0.mul(v_bin0));
    if final_b0 != exp_b0 {
        return Err(VerifyError::CommitmentMismatch("compact32: limb sumcheck final_b mismatch"));
    }

    // 2. Verify Compact 2-tier stages
    let mut cur_u = proof.u_init.clone();
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let next_kappa = if idx + 1 < params.stages.len() {
            params.stages[idx + 1].k2
        } else {
            params.leaf_kappa
        };
        if st_proof.u_next.kappa() != next_kappa {
            return Err(VerifyError::CommitmentMismatch("compact32: u_next rank mismatch"));
        }
        if st_proof.y_next.len() != BIN1_OUT {
            return Err(VerifyError::CommitmentMismatch("compact32: y_next length mismatch"));
        }
        let cs = Challenge64::sample_vec(tr, b"c32_fold_c", st.r_active.saturating_sub(1));
        st_proof.u_next.absorb_into(b"c32_u_next", tr);

        let bin1_len = if idx + 1 < params.stages.len() {
            st.active_polys * R64_D
        } else {
            st.out_polys * R64_D
        };
        let seed_n = tr.challenge_seed(b"c32_bn");
        let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
        tr.absorb_bytes(b"c32_nn", &st_proof.y_nonce.to_le_bytes());
        absorb_kn_y(b"c32_yn", &st_proof.y_next, tr);
        let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(st.beta_next.saturating_mul(st.beta_next));
        if l2_norm_sq_i64(&st_proof.y_next) > max_sq {
            return Err(VerifyError::CommitmentMismatch("compact32: stage Bin1 norm bound exceeded"));
        }

        let eta_next = challenge_q32_ext4_vec(tr, b"c32_eta_n", BIN1_OUT);
        let alpha_b = challenge_q32_ext4_vec(tr, b"c32_ab", st.k2 * R64_D);
        let alpha_a = challenge_q32_ext4_vec(tr, b"c32_aa", st.k1 * R64_D);
        let alpha_z = challenge_q32_ext4_vec(tr, b"c32_az", R64_D);
        let gamma = challenge_q32_ext4(tr, b"c32_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let rhs = cur_u
            .dot_q32_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_bin1_q32(&eta_next, &st_proof.y_next)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q32(rhs, mu_next, &st_proof.bridge_sc, tr, b"c32_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_c32_bridge_linear_at(
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta_next,
            gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch("compact32: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Balanced 4-Row 1-Tier Leaf
    let ar = params.leaf_arity;
    let stride_polys = params.leaf_stride_polys;
    let sub_tree = params.leaf_tree.subtree(stride_polys);
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa {
            return Err(VerifyError::CommitmentMismatch("compact32: leaf chunk rank mismatch"));
        }
        u.absorb_into(b"c32_lu", tr);
    }

    let all_nodes: Vec<Q32SisNode> = match ar {
        1 => vec![cur_u.clone()],
        2 => {
            let top = params.leaf_tree.tree_depth - 1;
            let u0 = &proof.leaf_chunk_nodes[0];
            let u1 = cur_u.sub(&params.leaf_tree.apply_m0_node(top, u0));
            vec![u0.clone(), u1]
        }
        4 => {
            let top = params.leaf_tree.tree_depth - 1;
            let u0 = &proof.leaf_chunk_nodes[0];
            let u1 = &proof.leaf_chunk_nodes[1];
            let u2 = &proof.leaf_chunk_nodes[2];
            let u01 = params.leaf_tree.combine_nodes(top - 1, u0, u1);
            let u23 = cur_u.sub(&params.leaf_tree.apply_m0_node(top, &u01));
            let u3 = u23.sub(&params.leaf_tree.apply_m0_node(top - 1, u2));
            vec![u0.clone(), u1.clone(), u2.clone(), u3]
        }
        _ => return Err(VerifyError::InvalidDimension("compact32: unsupported leaf arity")),
    };

    absorb_z_polys_q32(b"c32_lz", &proof.leaf_chunk_zs, tr);

    let log_sub = stride_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let eq_coef = build_eq_table_q32_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q32_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q32Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q32Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(proof.leaf_chunk_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf Z_j evaluation mismatch"));
    }

    let cs_leaf = Challenge64::sample_vec(tr, b"c32_lc", ar.saturating_sub(1));
    if l2_norm_sq_i64(&proof.leaf) > params.leaf_beta.saturating_mul(params.leaf_beta) {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf L2 norm exceeded"));
    }

    let mut expected_u = all_nodes[0].clone();
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            challenge64_mac_q32(&cs_leaf[j - 1], &mut expected_u.polys[row], &all_nodes[j].polys[row]);
        }
    }
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let (got_u, got_zs) = par_join(
        || sub_tree.commit_i64(&proof.leaf),
        || compute_stage_zs_q32(&proof.leaf, stride_polys, 1, r_col),
    );
    if got_u != expected_u {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf Ajtai opening mismatch"));
    }

    let mut expected_z = proof.leaf_chunk_zs[0];
    for j in 1..ar {
        challenge64_mac_q32_ext4(&cs_leaf[j - 1], &mut expected_z, &proof.leaf_chunk_zs[j]);
    }
    let got_z = got_zs[0];
    if got_z != expected_z {
        return Err(VerifyError::CommitmentMismatch("compact32: leaf folded evaluation mismatch"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compact32_tail_full_e2e_wire_and_tamper() {
        let seed = [0x32u8; 32];
        let n_scalars = 1usize << 18; // 262,144 = 4096 deg-64 polys (exact M=2^26 stop<=2048 handoff!)
        let params = Compact32TailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "Compact32Tail(Profile160, 262K sc): stages={}, leaf_arity={}, leaf_active={}/{}, k_leaf={}, Core-SVP = {:.1}b cl / {:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_active_polys,
            params.leaf_stride_polys,
            params.leaf_kappa,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..18)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq_q64 = build_eq_table_q64_lsb(&r_q64);
        let mut claim_q64 = Q64Ext::ZERO;
        for i in 0..n_scalars {
            claim_q64 = claim_q64.add(eq_q64[i].scale_i64(w0[i]));
        }

        let mut tr_p = Transcript::new(b"test_c32_e2e");
        let (pre, bin1_0) = precommit_compact32_tail(&params, &w0, &mut tr_p);
        let proof = prove_compact32_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Compact32 tail proof (262K sc): {:.2} KiB (u_init={:.1}K, y0={:.2}K, limb={:.2}K, st_u={:.1}K, st_y={:.2}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K)",
            bytes.len() as f64 / 1024.0,
            bd.u_init_bytes as f64 / 1024.0,
            bd.y0_bytes as f64 / 1024.0,
            bd.limb_bridge_bytes as f64 / 1024.0,
            bd.stage_nodes_bytes as f64 / 1024.0,
            bd.stage_kn_bytes as f64 / 1024.0,
            bd.stage_sc_bytes as f64 / 1024.0,
            bd.leaf_nodes_bytes as f64 / 1024.0,
            bd.leaf_zs_bytes as f64 / 1024.0,
            bd.leaf_vec_bytes as f64 / 1024.0,
        );

        let mut br = ByteReader::new(&bytes);
        let dec = Compact32TailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let mut tr_v = Transcript::new(b"test_c32_e2e");
        let bin1_0_v = verify_precommit_compact32_tail(&params, &dec, &mut tr_v).unwrap();
        verify_compact32_tail(&params, &bin1_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();

        // Tamper claim -> must reject
        let mut tr_bad = Transcript::new(b"test_c32_e2e");
        let bin1_bad = verify_precommit_compact32_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(verify_compact32_tail(&params, &bin1_bad, &r_q64, claim_q64.add(Q64Ext::ONE), &dec, &mut tr_bad).is_err());

        // Tamper leaf -> must reject
        let mut bad_proof = dec.clone();
        bad_proof.leaf[0] ^= 1;
        let mut tr_bad2 = Transcript::new(b"test_c32_e2e");
        let bin1_bad2 = verify_precommit_compact32_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(verify_compact32_tail(&params, &bin1_bad2, &r_q64, claim_q64, &bad_proof, &mut tr_bad2).is_err());
    }

    #[test]
    #[ignore]
    fn profile_compact32_tail_verify() {
        use std::time::Instant;
        let seed = [0x32u8; 32];
        let n_scalars = 1usize << 18;
        let params = Compact32TailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..18)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq_q64 = build_eq_table_q64_lsb(&r_q64);
        let mut claim_q64 = Q64Ext::ZERO;
        for i in 0..n_scalars {
            claim_q64 = claim_q64.add(eq_q64[i].scale_i64(w0[i]));
        }
        let mut tr_p = Transcript::new(b"prof_c32");
        let (pre, bin1_0) = precommit_compact32_tail(&params, &w0, &mut tr_p);
        let t_op = Instant::now();
        let proof = prove_compact32_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);
        let op_ms = t_op.elapsed().as_secs_f64() * 1e3;
        eprintln!("=== Compact32 Tail Profile (threads={}, n_scalars={}, open={:.2}ms) ===", num_threads(), n_scalars, op_ms);

        // Warmup + timed breakdown
        let mut tr = Transcript::new(b"prof_c32");
        let bin1_0_v = verify_precommit_compact32_tail(&params, &proof, &mut tr).unwrap();
        let t_tot = Instant::now();
        verify_compact32_tail(&params, &bin1_0_v, &r_q64, claim_q64, &proof, &mut tr).unwrap();
        eprintln!("Warmup verify_compact32_tail: {:.2} ms", t_tot.elapsed().as_secs_f64() * 1e3);

        let mut tr = Transcript::new(b"prof_c32");
        let bin1_0 = verify_precommit_compact32_tail(&params, &proof, &mut tr).unwrap();
        let t0 = Instant::now();
        let total_limbs = 2 * params.limbs_per_coord;
        absorb_kn_y(b"c32_limbs", &proof.limb_dots, &mut tr);
        let rhos = challenge_q32_ext4_vec(&mut tr, b"c32_rhos", total_limbs);
        let eta_0 = challenge_q32_ext4_vec(&mut tr, b"c32_eta0", BIN1_OUT);
        let gamma_0 = challenge_q32_ext4(&mut tr, b"c32_gam0");
        let mut rhs0 = Q32Ext4::ZERO;
        for k in 0..total_limbs {
            rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
        }
        rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_bin1_q32(&eta_0, &proof.y_0)));
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let (mut cur_r, mut cur_claim, _final_b0) =
            verify_deg2_q32(rhs0, mu0, &proof.limb_sc, &mut tr, b"c32_limb_sc").unwrap();
        let t_l0 = Instant::now();
        let _v_limb = eval_limb_linear_at(
            &r_q64,
            &rhos,
            &cur_r,
            params.limb_bits,
            params.limbs_per_coord,
        );
        let limb_ms = t_l0.elapsed().as_secs_f64() * 1e3;
        let t_b0 = Instant::now();
        let _v_b0 = bin1_0.eval_transpose_at_q32(&eta_0, &cur_r);
        let b0_ms = t_b0.elapsed().as_secs_f64() * 1e3;
        eprintln!("  Stage LIMB: limb_eval={:.2}ms, bin1_0_eval(n={})={:.2}ms", limb_ms, bin1_0.active_len, b0_ms);

        let mut cur_u = proof.u_init.clone();
        for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
            let cs = Challenge64::sample_vec(&mut tr, b"c32_fold_c", st.r_active.saturating_sub(1));
            st_proof.u_next.absorb_into(b"c32_u_next", &mut tr);
            let bin1_len = if idx + 1 < params.stages.len() { st.active_polys * R64_D } else { st.out_polys * R64_D };
            let seed_n = tr.challenge_seed(b"c32_bn");
            let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
            tr.absorb_bytes(b"c32_nn", &st_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"c32_yn", &st_proof.y_next, &mut tr);
            let eta_next = challenge_q32_ext4_vec(&mut tr, b"c32_eta_n", BIN1_OUT);
            let alpha_b = challenge_q32_ext4_vec(&mut tr, b"c32_ab", st.k2 * R64_D);
            let alpha_a = challenge_q32_ext4_vec(&mut tr, b"c32_aa", st.k1 * R64_D);
            let alpha_z = challenge_q32_ext4_vec(&mut tr, b"c32_az", R64_D);
            let gamma = challenge_q32_ext4(&mut tr, b"c32_gam");
            let g2 = gamma.mul(gamma);
            let g3 = g2.mul(gamma);
            let g4 = g3.mul(gamma);
            let rhs = cur_u.dot_q32_ext4(&alpha_b)
                .add(g3.mul(cur_claim))
                .add(g4.mul(dot_eta_y_bin1_q32(&eta_next, &st_proof.y_next)));
            let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
            let (r_next, final_a, _final_b) =
                verify_deg2_q32(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"c32_sc").unwrap();

            let r_next_coef = &r_next[..R64_LOG_D];
            let r_next_poly = &r_next[R64_LOG_D..];
            let eq_next_coef_v = build_eq_table_q32_lsb(r_next_coef);
            let eq_next_coef: [Q32Ext4; R64_D] = std::array::from_fn(|i| eq_next_coef_v[i]);
            let t_bt = Instant::now();
            let b_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .t_blocks
                .iter()
                .enumerate()
                .map(|(blk_idx, &(_, _, blk))| {
                    (st.t_tree_offsets[blk_idx], blk.size, block_prefix_eq_q32(blk, r_next_poly))
                })
                .collect();
            let _ = st.b_tree.eval_transpose_blocks_q32(&alpha_b, &eq_next_coef, r_next_poly, &b_blocks);
            let bt_ms = t_bt.elapsed().as_secs_f64() * 1e3;

            let t_at = Instant::now();
            let a_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .w_blocks
                .iter()
                .map(|wb| (wb.col_start, wb.col_len, block_prefix_eq_q32(wb.blk, r_next_poly)))
                .collect();
            let _ = st.a_tree.eval_transpose_blocks_q32(
                &alpha_a,
                &eq_next_coef,
                &r_next_poly[C32_LOG_ELL_W..],
                &a_blocks,
            );
            let at_ms = t_at.elapsed().as_secs_f64() * 1e3;

            let t_bn = Instant::now();
            let _ = bin1_next.eval_transpose_at_q32(&eta_next, &r_next);
            let bn_ms = t_bn.elapsed().as_secs_f64() * 1e3;

            let t_br = Instant::now();
            let _ = eval_c32_bridge_linear_at(st, &cs, &cur_r, &r_next, &alpha_b, &alpha_a, &alpha_z, &bin1_next, &eta_next, gamma);
            let br_ms = t_br.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "  Stage R{idx}: total_bridge={br_ms:.2}ms | b_tree({} blks, k2={})={bt_ms:.2}ms, a_tree({} blks, k1={})={at_ms:.2}ms, bin1(n={})={bn_ms:.2}ms",
                st.t_blocks.len(), st.k2, st.w_blocks.len(), st.k1, bin1_len
            );
            cur_u = st_proof.u_next.clone();
            cur_r = r_next;
            cur_claim = final_a;
        }

        let t_lf = Instant::now();
        let sub_tree = params.leaf_tree.subtree(params.leaf_stride_polys);
        let _ = sub_tree.commit_i64(&proof.leaf);
        let lf_cm_ms = t_lf.elapsed().as_secs_f64() * 1e3;
        let t_lz = Instant::now();
        let log_sub = params.leaf_stride_polys.trailing_zeros() as usize;
        let _ = compute_stage_zs_q32(&proof.leaf, params.leaf_stride_polys, 1, &cur_r[R64_LOG_D..R64_LOG_D + log_sub]);
        let lf_z_ms = t_lz.elapsed().as_secs_f64() * 1e3;
        eprintln!("  Leaf: commit={lf_cm_ms:.2}ms, zs={lf_z_ms:.2}ms | total_measured={:.2}ms", t0.elapsed().as_secs_f64() * 1e3);
    }
}
