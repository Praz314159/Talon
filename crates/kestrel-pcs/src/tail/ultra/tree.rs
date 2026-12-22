//! Arbitrary-width truncated `Q32TruncatedTreeAjtai` and `Q32ArityRoot` combiner.

use std::sync::Arc;

use talon_math::config::{num_threads, par_map_range};
use talon_math::ring::r64_q32::{
    q32_add, q32_from_i64, PartialNtt64Q32,
    Q32Ext8, SlotAcc64Q32, Q32_P,
};
use talon_math::ring::r64_q36::{
    R64_D, R64_SLOTS,
};
use talon_math::transcript::{FastPrng, Shake256};

use crate::tail::Q32SisNode;



// =============================================================================
// 1. Arbitrary-Width Truncated Q32TreeAjtai & ar-ary Root Combiner
// =============================================================================

/// Arbitrary-width binary Tree-Ajtai commitment over $R_{64} = \Z_{q_{32}}[X]/(X^{64} + 1)$
/// (`leaf_polys = min(64, n_polys)`).
///
/// - **Tiny setup & RAM:** stores only `kappa * leaf_polys + depth * kappa^2` polynomials
///   (`~7.5×` fewer than flat Ajtai, cutting `Ultra` setup from `~50 ms` to `~7 ms`!).
/// - **Zero extra proof bytes:** supports arbitrary integer `n_polys` directly via truncated leaves.
/// - **All-NTT internal commit:** leaves and internal merges stay in 8-slot NTT domain, running
///   `ntt.inverse` only once at the root.
#[derive(Clone)]
pub struct Q32TruncatedTreeAjtai {
    pub ntt: Arc<PartialNtt64Q32>,
    pub kappa: usize,
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub n_leaves: usize,
    pub depth: usize,
    /// Leaf matrix `kappa * leaf_polys` in 8-slot NTT domain (row-major).
    pub leaf_ntt: Vec<[u32; R64_D]>,
    /// Leaf matrix `kappa * leaf_polys` in $\K_0^8$ CRT domain (row-major, L1-resident!).
    pub leaf_k0: Vec<[Q32Ext8; R64_SLOTS]>,
    /// Internal level matrices `m0[lvl][row * kappa + col]` (`depth` levels of `kappa x kappa`).
    pub m0_ntt: Vec<Vec<[u32; R64_D]>>,
    pub m0_k0: Vec<Vec<[Q32Ext8; R64_SLOTS]>>,
}

/// Domain-separated SHAKE256 digest binding a sequence of `Q32SisNode` leaf chunk commitments (ROM).
pub fn hash_q32_nodes(label: &[u8], nodes: &[Q32SisNode]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q32_NODES_V1:");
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

impl Q32TruncatedTreeAjtai {
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        Self::setup_with_flat(ntt, seed, domain_id, kappa, n_polys, false)
    }

    /// Setup arbitrary-width `Q32TruncatedTreeAjtai`; when `flat == true` (`MatrixMode::FlatMsIs`),
    /// constructs a single unstructured flat uniform Ajtai matrix (`depth == 0`, `leaf_polys == n_polys`).
    pub fn setup_with_flat(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
        flat: bool,
    ) -> Self {
        assert!(n_polys >= 1 && kappa >= 1);
        let leaf_polys = if flat { n_polys } else { 64usize.min(n_polys) };
        let n_leaves = n_polys.div_ceil(leaf_polys);
        let depth = n_leaves.next_power_of_two().trailing_zeros() as usize;

        let mut prng = FastPrng::from_seed(seed, domain_id);
        let n_leaf_p = kappa * leaf_polys;
        let n_m0_p = depth * kappa * kappa;
        let total = n_leaf_p + n_m0_p;
        let mut raw = Vec::with_capacity(total);
        for _ in 0..total {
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
            raw.push(p);
        }
        let pairs: Vec<([u32; R64_D], [Q32Ext8; R64_SLOTS])> = if total >= 128 && num_threads() > 1 {
            par_map_range(total, |idx| {
                let mut p = raw[idx];
                ntt.forward(&mut p);
                let k0 = ntt.r64_ntt_to_k0_slots(&p);
                (p, k0)
            })
        } else {
            raw.into_iter()
                .map(|mut p| {
                    ntt.forward(&mut p);
                    let k0 = ntt.r64_ntt_to_k0_slots(&p);
                    (p, k0)
                })
                .collect()
        };

        let mut leaf_ntt = Vec::with_capacity(n_leaf_p);
        let mut leaf_k0 = Vec::with_capacity(n_leaf_p);
        for (p, k0) in pairs.iter().take(n_leaf_p) {
            leaf_ntt.push(*p);
            leaf_k0.push(*k0);
        }
        let mut m0_ntt = Vec::with_capacity(depth);
        let mut m0_k0 = Vec::with_capacity(depth);
        let kk = kappa * kappa;
        for lvl in 0..depth {
            let base = n_leaf_p + lvl * kk;
            let mut mn = Vec::with_capacity(kk);
            let mut mk = Vec::with_capacity(kk);
            for idx in 0..kk {
                mn.push(pairs[base + idx].0);
                mk.push(pairs[base + idx].1);
            }
            m0_ntt.push(mn);
            m0_k0.push(mk);
        }

        Self {
            ntt,
            kappa,
            n_polys,
            leaf_polys,
            n_leaves,
            depth,
            leaf_ntt,
            leaf_k0,
            m0_ntt,
            m0_k0,
        }
    }

    #[inline]
    fn apply_m0_ntt(&self, lvl: usize, x_ntt: &[[u32; R64_D]]) -> Vec<[u32; R64_D]> {
        let k = self.kappa;
        let m = &self.m0_ntt[lvl];
        let mut out = vec![[0u32; R64_D]; k];
        for r in 0..k {
            let mut acc = SlotAcc64Q32::default();
            let base = r * k;
            for c in 0..k {
                acc.mac(&m[base + c], &x_ntt[c]);
            }
            out[r] = acc.finish(&self.ntt);
        }
        out
    }

    /// Commit to `w` (up to `n_polys * 64` signed scalars; shorter slices are zero-padded).
    pub fn commit_i64(&self, w: &[i64]) -> Q32SisNode {
        let active_p = w.len().div_ceil(R64_D).min(self.n_polys);
        if active_p == 0 {
            return Q32SisNode::zero(self.kappa);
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

        let lp = self.leaf_polys;
        let k = self.kappa;
        let active_leaves = active_p.div_ceil(lp);
        let commit_leaf = |l: usize| -> Vec<[u32; R64_D]> {
            let p_lo = l * lp;
            let cnt = lp.min(active_p - p_lo);
            let mut node = vec![[0u32; R64_D]; k];
            for row in 0..k {
                let mut acc = SlotAcc64Q32::default();
                let base = row * lp;
                for j in 0..cnt {
                    acc.mac(&self.leaf_ntt[base + j], &w_ntt[p_lo + j]);
                }
                node[row] = acc.finish(&self.ntt);
            }
            node
        };
        let mut nodes: Vec<Vec<[u32; R64_D]>> = if active_leaves >= 4 && num_threads() > 1 {
            par_map_range(active_leaves, commit_leaf)
        } else {
            (0..active_leaves).map(commit_leaf).collect()
        };

        for lvl in 0..self.depth {
            let mut next = Vec::with_capacity(nodes.len().div_ceil(2));
            let mut i = 0;
            while i < nodes.len() {
                let mut m_left = self.apply_m0_ntt(lvl, &nodes[i]);
                if i + 1 < nodes.len() {
                    let right = &nodes[i + 1];
                    for r in 0..k {
                        for c in 0..R64_D {
                            m_left[r][c] = q32_add(m_left[r][c], right[r][c]);
                        }
                    }
                }
                next.push(m_left);
                i += 2;
            }
            nodes = next;
        }

        let mut polys = nodes.pop().unwrap();
        for p in &mut polys {
            self.ntt.inverse(p);
        }
        Q32SisNode { polys }
    }

    /// Top-down propagation of `alpha` through the internal tree levels in $\K_0^8$,
    /// returning `active_leaves` leaf weight vectors `alpha_leaf[l][row][s]`.
    fn leaf_alphas_k0(
        &self,
        alpha: &[[Q32Ext8; R64_SLOTS]],
        active_leaves: usize,
    ) -> Vec<Vec<[Q32Ext8; R64_SLOTS]>> {
        let k = self.kappa;
        let mut cur: Vec<Vec<[Q32Ext8; R64_SLOTS]>> = vec![alpha.to_vec()];
        for lvl in (0..self.depth).rev() {
            let need = (active_leaves + (1usize << lvl) - 1) >> lvl;
            let m = &self.m0_k0[lvl];
            let mut next = Vec::with_capacity(need);
            for v in cur {
                // Left child: `m0[lvl]^T * v` (`out[c][s] = sum_r v[r][s] * m0[r*k + c][s]`)
                let mut left = vec![[Q32Ext8::ZERO; R64_SLOTS]; k];
                for c in 0..k {
                    for s in 0..R64_SLOTS {
                        let mut acc = [0u128; 15];
                        for r in 0..k {
                            let vr = v[r][s];
                            let mc = m[r * k + c][s];
                            let b0 = mc.c[0] as u64;
                            let b1 = mc.c[1] as u64;
                            let b2 = mc.c[2] as u64;
                            let b3 = mc.c[3] as u64;
                            let b4 = mc.c[4] as u64;
                            let b5 = mc.c[5] as u64;
                            let b6 = mc.c[6] as u64;
                            let b7 = mc.c[7] as u64;
                            for i in 0..8 {
                                let ai = vr.c[i] as u64;
                                acc[i] += (ai * b0) as u128;
                                acc[i + 1] += (ai * b1) as u128;
                                acc[i + 2] += (ai * b2) as u128;
                                acc[i + 3] += (ai * b3) as u128;
                                acc[i + 4] += (ai * b4) as u128;
                                acc[i + 5] += (ai * b5) as u128;
                                acc[i + 6] += (ai * b6) as u128;
                                acc[i + 7] += (ai * b7) as u128;
                            }
                        }
                        left[c][s] = Q32Ext8::reduce_conv15(&acc);
                    }
                }
                next.push(left);
                if next.len() < need {
                    next.push(v);
                }
            }
            cur = next;
        }
        cur
    }

    /// Prover: expand `(alpha^T A)` in $\K_0^8$ domain (`n_polys` entries of `[Q32Ext8; 8]`).
    pub fn expand_transpose_k0(&self, alpha: &[[Q32Ext8; R64_SLOTS]]) -> Vec<[Q32Ext8; R64_SLOTS]> {
        debug_assert_eq!(alpha.len(), self.kappa);
        let k = self.kappa;
        let np = self.n_polys;
        let lp = self.leaf_polys;
        let alphas = self.leaf_alphas_k0(alpha, self.n_leaves);
        let calc_col = |p: usize| -> [Q32Ext8; R64_SLOTS] {
            let l = p / lp;
            let j = p % lp;
            let al = &alphas[l];
            let mut out = [Q32Ext8::ZERO; R64_SLOTS];
            for row in 0..k {
                let a = &self.leaf_k0[row * lp + j];
                for s in 0..R64_SLOTS {
                    out[s] = out[s].add(al[row][s].mul(a[s]));
                }
            }
            out
        };
        if np >= 64 && num_threads() > 1 {
            par_map_range(np, calc_col)
        } else {
            (0..np).map(calc_col).collect()
        }
    }

    /// Verifier: evaluate `sum_{j=0}^{len-1} weights[j] * sum_{s=0}^7 eq_slot[s] * (alpha^T A)_{j, s}` in $\K_0$!
    /// Uses L1-resident `leaf_k0[row][0..64]` with deferred `[u128; 15]` convolution accumulation!
    pub fn eval_transpose_weights_k0(
        &self,
        alpha: &[[Q32Ext8; R64_SLOTS]],
        eq_slot: &[Q32Ext8; R64_SLOTS],
        weights: &[Q32Ext8],
    ) -> Q32Ext8 {
        debug_assert_eq!(alpha.len(), self.kappa);
        let len = weights.len().min(self.n_polys);
        if len == 0 {
            return Q32Ext8::ZERO;
        }
        let k = self.kappa;
        let lp = self.leaf_polys;
        let active_leaves = len.div_ceil(lp);
        let alphas = self.leaf_alphas_k0(alpha, active_leaves);

        let eval_row = |row: usize| -> Q32Ext8 {
            let base = row * lp;
            let mut row_tot = Q32Ext8::ZERO;
            for l in 0..active_leaves {
                let p_lo = l * lp;
                let cnt = lp.min(len - p_lo);
                let mut acc = [[0u128; 15]; R64_SLOTS];
                for j in 0..cnt {
                    let w = weights[p_lo + j];
                    let a_slots = &self.leaf_k0[base + j];
                    for s in 0..R64_SLOTS {
                        let b = a_slots[s];
                        let b0 = b.c[0] as u64;
                        let b1 = b.c[1] as u64;
                        let b2 = b.c[2] as u64;
                        let b3 = b.c[3] as u64;
                        let b4 = b.c[4] as u64;
                        let b5 = b.c[5] as u64;
                        let b6 = b.c[6] as u64;
                        let b7 = b.c[7] as u64;
                        let dst = &mut acc[s];
                        for i in 0..8 {
                            let ai = w.c[i] as u64;
                            dst[i] += (ai * b0) as u128;
                            dst[i + 1] += (ai * b1) as u128;
                            dst[i + 2] += (ai * b2) as u128;
                            dst[i + 3] += (ai * b3) as u128;
                            dst[i + 4] += (ai * b4) as u128;
                            dst[i + 5] += (ai * b5) as u128;
                            dst[i + 6] += (ai * b6) as u128;
                            dst[i + 7] += (ai * b7) as u128;
                        }
                    }
                }
                let al_r = &alphas[l][row];
                for s in 0..R64_SLOTS {
                    let dot = Q32Ext8::reduce_conv15(&acc[s]);
                    row_tot = row_tot.add(eq_slot[s].mul(al_r[s]).mul(dot));
                }
            }
            row_tot
        };

        if k >= 4 && num_threads() > 1 {
            let parts = par_map_range(k, eval_row);
            let mut tot = Q32Ext8::ZERO;
            for p in parts {
                tot = tot.add(p);
            }
            tot
        } else {
            let mut tot = Q32Ext8::ZERO;
            for row in 0..k {
                tot = tot.add(eval_row(row));
            }
            tot
        }
    }
}

/// 1-level `ar`-ary Ajtai root combiner: `u_root = u_{ar-1} + sum_{j=0}^{ar-2} M_j * u_j`
/// for arbitrary integer leaf arity `ar >= 1`.
#[derive(Clone)]
pub struct Q32ArityRoot {
    pub ntt: Arc<PartialNtt64Q32>,
    pub kappa: usize,
    pub arity: usize,
    /// `arity - 1` square `kappa * kappa` matrices in NTT domain.
    pub m_ntt: Vec<Vec<[u32; R64_D]>>,
}

impl Q32ArityRoot {
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        arity: usize,
    ) -> Self {
        let mut prng = FastPrng::from_seed(seed, domain_id);
        let mut m_ntt = Vec::with_capacity(arity.saturating_sub(1));
        for _ in 0..arity.saturating_sub(1) {
            let mut mat = Vec::with_capacity(kappa * kappa);
            for _ in 0..(kappa * kappa) {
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
                ntt.forward(&mut p);
                mat.push(p);
            }
            m_ntt.push(mat);
        }
        Self {
            ntt,
            kappa,
            arity,
            m_ntt,
        }
    }

    pub fn apply_m(&self, idx: usize, x: &Q32SisNode) -> Q32SisNode {
        let k = self.kappa;
        let m = &self.m_ntt[idx];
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

    pub fn combine(&self, children: &[Q32SisNode]) -> Q32SisNode {
        debug_assert_eq!(children.len(), self.arity);
        let mut acc = children[self.arity - 1].clone();
        for j in 0..(self.arity - 1) {
            acc = acc.add(&self.apply_m(j, &children[j]));
        }
        acc
    }

    pub fn recover_last(&self, root: &Q32SisNode, prefix: &[Q32SisNode]) -> Q32SisNode {
        debug_assert_eq!(prefix.len() + 1, self.arity);
        let mut rem = root.clone();
        for (j, u) in prefix.iter().enumerate() {
            rem = rem.sub(&self.apply_m(j, u));
        }
        rem
    }
}

