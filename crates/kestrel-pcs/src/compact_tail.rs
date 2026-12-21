//! Pure-$\KN(32, 32)$ small-modulus ($q_{36} = 2^{36} - 303$) compact tail for $\Kestrel$.
//!
//! Replaces Kestrel's bulky 64-bit 1-tier tail (`~55 KiB`) with a pure-Kestrel, zero-LaBRADOR,
//! zero-resampling, 100% Lean-verified $\KN(32, 32)$ tail over $R_{64} = \Z_{q_{36}}[X]/(X^{64}+1)$:
//!
//! 1. **Exact Limb Bridge (`~80 bytes`):** Slices the incoming 64-bit evaluation vector
//!    $\bm \phi = \eq(\bm r_{\mathrm{tail}}) \in \F_{q_{64}^2}^{N_0}$ into $16$ signed $8$-bit
//!    limb vectors $\bm \phi_{b,a} \in [-128, 128]^{N_0}$, sends the exact integer inner products
//!    $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$, checks
//!    $\sum_{a=0}^7 2^{8a} S_{b,a} \equiv v_{\mathrm{tail}, b} \pmod{q_{64}}$, and proves them
//!    mod $q_{36}$ (with zero integer wraparound by Cauchy–Schwarz: $|S_{b,a}| < 2^{33} < q_{36}/2$).
//! 2. **Two compact 2-tier Kestrel stages (`R0: 2048 -> 1184`, `R1: 1184 -> 932`)** over
//!    $(R_{64}, q_{36}, \F_{q_{36}^4})$ using Tree-Ajtai, deterministic Lyubashevsky–Seiler
//!    challenges $C_{64}$ ($\|c\|_{\mathrm{op}} \le 18$), and 1-shot $\KN(32, 32)$ (`Kn32x32`).
//! 3. **Final 1-tier Tree-Ajtai leaf (`1T-LEAF: 1024 -> 256` polys)** sending 3 chunk nodes
//!    (4th derived from `u_leaf`), 4 evaluation polynomials in $\F_{q_{36}^4}[X]/(X^{64}+1)$, and
//!    a Golomb–Rice-coded folded leaf vector checked directly by the verifier.

use std::sync::Arc;

use talon_math::config::{num_threads, par_for_chunks_mut, par_map_range};
use talon_math::error::WireError;
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64_P};
use talon_math::kn::flat::{
    absorb_kn_y, dot_eta_y_q36, l2_norm_sq_i64, Kn32x32, KN_COMPLETENESS_FACTOR, KN_OUT,
    KN_SOUNDNESS_FACTOR,
};
use talon_math::ring::r64_q36::{
    build_eq_table_q36_lsb, challenge_q36_ext4, challenge_q36_ext4_vec, eval_eq_q36_lsb,
    gadget_decompose_q36_b9, mul_poly_q36_ext4_by_coeff, negacyclic_adjoint_poly_q36,
    prove_deg2_q36_small, q36_add, q36_from_i64, q36_mul, q36_sub, verify_deg2_q36, Challenge64,
    PartialNtt64Q36, Q36Ext4, Q36Ext4Acc, SlotAcc64, SumcheckProofDeg2Q36, CHALLENGE64_OP_BOUND,
    Q36_BITS, Q36_P, R64_D, R64_LOG_D,
};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::engine::{gadget_decompose_q64_b8, KestrelProfile};
use crate::error::VerifyError;

/// Base-$2^9$ digit count for 36-bit residues (`4 * 9 = 36` bits, digits in `[-256, 256]`).
const CT_ELL_TH: usize = 4;
const CT_LOG_ELL_TH: usize = 2;
/// Base-$2^8$ digit count for folded witnesses (`2 * 8 = 16` bits, digits in `[-128, 128]`).
const CT_ELL_W: usize = 2;
const CT_LOG_ELL_W: usize = 1;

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
        let active_p = (leaf.len() + R64_D - 1) / R64_D;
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

// =============================================================================
// 2. Core-SVP Security Calculator & Compact Tail Layout
// =============================================================================

/// Exact BKZ Core-SVP `(pq_bits, classical_bits)` for MSIS dimension `n_sis`, `log2_beta`, `log2_q`.
pub fn core_svp_bits_generic(n_sis: usize, log2_beta: f64, log2_q: f64) -> (f64, f64) {
    let target = (log2_beta * log2_beta) / (4.0 * (n_sis as f64) * log2_q);
    let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
    let log2_delta = |b: usize| -> f64 {
        let bf = b as f64;
        (((std::f64::consts::PI * bf).powf(1.0 / bf) * bf / two_pi_e)
            .powf(1.0 / (2.0 * (bf - 1.0))))
        .log2()
    };
    if log2_delta(50) <= target {
        return (0.265 * 50.0, 0.292 * 50.0);
    }
    if log2_delta(2500) > target {
        return (662.5, 730.0);
    }
    // `log2_delta(b)` is strictly decreasing for `b >= 50` -> exact 12-step binary search!
    let mut lo = 50usize;
    let mut hi = 2500usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if log2_delta(mid) <= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let bf = lo as f64;
    (0.265 * bf, 0.292 * bf)
}

fn min_kappa_q36(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    for k in 4..=48 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q36_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            return k;
        }
    }
    48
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
        debug_assert!(size.is_power_of_two() && offset % size == 0);
        Self {
            offset,
            size,
            log_size: size.trailing_zeros() as usize,
        }
    }
}

/// Parameters for one compact 2-tier Kestrel stage over $(R_{64}, q_{36}, \F_{q_{36}^4})$.
///
/// Reshapes `in_polys` (power of 2, of which only the first `r_active` rows of `n_i` polys are active)
/// into `r_i × n_i`, commits rows with `a_tree` (rank `k1`), folds into `w_hat` (`n_i * 2` base-$2^8$
/// polys), decomposes `t_0..t_{r_active-1}` (base-$2^9$, `4` digits) and `Z_0..Z_{r_active-1}`
/// (`4 * 4 = 16` base-$2^9$ polys/row), and packs all blocks cleanly into power-of-2-aligned slots of
/// `S_next` (`out_polys`).
#[derive(Clone)]
pub struct CompactStageParams {
    pub in_polys: usize,
    pub r_i: usize,
    pub r_active: usize,
    pub n_i: usize,
    pub k1: usize,
    pub k2: usize,
    /// Power-of-2 row count chunks partitioning `0..r_active` (e.g. `[8]` for 8, `[4, 1]` for 5).
    pub row_chunks: Vec<(usize, usize)>, // (row_start, chunk_len = power of 2)
    /// Power-of-2 `k1` row chunks partitioning `0..k1` (e.g. `[16, 1]` for 17, `[16]` for 16).
    pub k1_chunks: Vec<(usize, usize)>, // (k_start, k_len = power of 2)
    pub w_block: CompactPolyBlock,
    /// One power-of-2 aligned block per `(row_chunk_idx, k1_chunk_idx)` storing `t_hat`.
    pub t_blocks: Vec<(usize, usize, CompactPolyBlock)>,
    /// One power-of-2 aligned block per `row_chunk_idx` storing `z_hat`.
    pub z_blocks: Vec<(usize, CompactPolyBlock)>,
    pub active_polys: usize,
    pub out_polys: usize,
    pub beta_in: u128,
    pub beta_next: u128,
    pub a_tree: Q36TreeAjtai,
    /// Commits `t_hat` packed tightly into `t_tree_polys` (rank `k2`), ordered by `(row_chunk, k1_chunk)`.
    pub b_tree: Q36TreeAjtai,
    pub t_tree_offsets: Vec<usize>,
}

/// Complete parameters for the Pure-$\KN(32, 32)$ 36-bit Compact Tail.
#[derive(Clone)]
pub struct CompactTailParams {
    pub ntt: Arc<PartialNtt64Q36>,
    /// Initial scalar length $N_0 = \texttt{in\_polys\_r64} \cdot 64$ (power of 2).
    pub n_scalars: usize,
    pub in_polys_r64: usize,
    /// Maximum allowed $|S_{b,a}|$ for each limb-bridge dot product (`< Q36_P / 2`).
    pub max_limb_dot: u128,
    /// Enforced $\ell_2$ norm bound $\beta_0$ on `W_0`.
    pub beta_0: u128,
    /// Two compact 2-tier stages (`R0`, `R1`) when `in_polys_r64 >= 2048` (or fewer for smaller `M`).
    pub stages: Vec<CompactStageParams>,
    /// Final 1-tier Tree-Ajtai leaf (`leaf_tree` commits `S_last` of length `leaf_in_polys`, folded `leaf_arity`-way).
    pub leaf_tree: Q36TreeAjtai,
    pub leaf_arity: usize,
    pub leaf_polys: usize,
    pub leaf_kappa: usize,
    pub leaf_beta: u128,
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

impl CompactTailParams {
    /// Setup the Pure-$\KN(32, 32)$ 36-bit Compact Tail for `n_scalars` (power of 2, `>= 4096`)
    /// with security matching `profile`.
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
        // Limb bridge bound: |S_{b,a}| <= 128 * sqrt(N_0) * beta_0 (plus generous slack for honest, still << Q36_P/2)
        let max_limb_dot = (128.0 * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        debug_assert!(
            max_limb_dot * KN_SOUNDNESS_FACTOR < (Q36_P as u128) / 2,
            "limb bridge would wrap mod Q36_P!"
        );

        let mut stages = Vec::new();
        let mut cur_in_polys = in_polys_r64;
        let mut cur_active_polys = in_polys_r64;
        let mut cur_rms = init_rms;
        let mut st_idx = 0usize;

        // Add compact 2-tier stages while `cur_active_polys > 1024` (for N_0 = 131,072 -> 2048p: runs R0 and R1!)
        while cur_active_polys > 1024 && st_idx < 3 {
            let r_i = 8usize.min(cur_in_polys / 16).max(4);
            let n_i = cur_in_polys / r_i;
            let r_active = (cur_active_polys + n_i - 1) / n_i;
            let beta_in = (((cur_active_polys * R64_D) as f64).sqrt() * cur_rms * 1.35).ceil() as u128;

            // Folded witness RMS: W_0 + sum_{j=1}^{r_active-1} c_j * W_j, ||c_j||_2^2 = 72
            let rms_z = cur_rms * (1.0 + ((r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.35;
            let ext_a = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (KN_SOUNDNESS_FACTOR as f64) * beta_z;
            let k1 = min_kappa_q36(ext_a.log2(), min_cl, min_pq);

            let row_chunks = decompose_pow2_chunks(r_active);
            let k1_chunks = decompose_pow2_chunks(k1);

            // Collect all power-of-2 blocks and sort descending by size so every offset is naturally aligned!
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
            items.sort_by(|a, b| b.0.cmp(&a.0));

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

            // Compute exact RMS of S_next: w_hat in [-128,128] (rms 74), t_hat & z_hat in [-256,256] (rms 148)
            let nw = (n_i * CT_ELL_W) as f64;
            let ntz = (active_next - n_i * CT_ELL_W) as f64;
            let rms_w = 128.0 / 3.0f64.sqrt();
            let rms_tz = 256.0 / 3.0f64.sqrt();
            let rms_next = ((nw * rms_w * rms_w + ntz * rms_tz * rms_tz) / (active_next as f64)).sqrt();
            let beta_next = (((active_next * R64_D) as f64).sqrt() * rms_next * 1.35).ceil() as u128;

            // Size B_tree (`k2`) to bind `t_hat` (norm <= 2 * 5 * beta_t_hat)
            let t_total_polys: usize = t_blocks.iter().map(|(_, _, b)| b.size).sum();
            let beta_t_hat = ((t_total_polys * R64_D) as f64).sqrt() * rms_tz * 1.35;
            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * beta_t_hat;
            let k2 = min_kappa_q36(ext_b.log2(), min_cl, min_pq);

            // Pack t_blocks contiguously inside B_tree (`t_tree_polys = t_total_polys.next_power_of_two()`)
            let mut t_tree_offsets = Vec::with_capacity(t_blocks.len());
            let mut t_cur = 0usize;
            for (_, _, blk) in &t_blocks {
                debug_assert_eq!(t_cur % blk.size, 0);
                t_tree_offsets.push(t_cur);
                t_cur += blk.size;
            }
            let t_tree_polys = t_cur.next_power_of_two();

            let a_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 2,
                k1,
                n_i,
                32usize.min(n_i),
            );
            let b_tree = Q36TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC36A_0000 + (st_idx as u64) * 2 + 1,
                k2,
                t_tree_polys,
                32usize.min(t_tree_polys),
            );

            stages.push(CompactStageParams {
                in_polys: cur_in_polys,
                r_i,
                r_active,
                n_i,
                k1,
                k2,
                row_chunks,
                k1_chunks,
                w_block,
                t_blocks,
                z_blocks,
                active_polys: active_next,
                out_polys,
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

        // Final 1-tier Tree-Ajtai leaf on `cur_in_polys` (typically 1024 -> 4 × 256!)
        let leaf_arity = if cur_in_polys >= 512 { 4 } else if cur_in_polys >= 128 { 2 } else { 1 };
        let leaf_polys = cur_in_polys / leaf_arity;
        let rms_leaf = cur_rms * (1.0 + ((leaf_arity - 1) * Challenge64::L2_SQ) as f64).sqrt();
        let leaf_beta = (((leaf_polys * R64_D) as f64).sqrt() * rms_leaf * 1.45).ceil() as u128;
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (leaf_beta as f64);
        let leaf_kappa = min_kappa_q36(ext_leaf.log2(), min_cl, min_pq);
        let leaf_tree = Q36TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC36F_0000,
            leaf_kappa,
            cur_in_polys,
            32usize.min(leaf_polys),
        );

        Self {
            ntt,
            n_scalars,
            in_polys_r64,
            max_limb_dot,
            beta_0,
            stages,
            leaf_tree,
            leaf_arity,
            leaf_polys,
            leaf_kappa,
            leaf_beta,
        }
    }

    /// Minimum `(pq_bits, classical_bits)` Core-SVP security across ALL MSIS instances in the compact tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for st in &self.stages {
            let rms_in = (st.beta_in as f64) / (((st.in_polys.min(self.in_polys_r64) * R64_D) as f64).sqrt() * 1.35);
            let rms_z = rms_in * (1.0 + ((st.r_active - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((st.n_i * R64_D) as f64).sqrt() * rms_z * 1.35;
            let ext_a = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (KN_SOUNDNESS_FACTOR as f64) * beta_z;
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * (KN_SOUNDNESS_FACTOR as f64) * (st.beta_next as f64);
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q36_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 8.0 * (CHALLENGE64_OP_BOUND as f64) * (self.leaf_beta as f64);
        let (pq_l, cl_l) = core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q36_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}

// =============================================================================
// 3. Proof Structures & Canonical Wire Serialization
// =============================================================================

/// Commitment `u_t0` to Stage-0 `t_hat` (or `u_leaf` if 0 compact stages), produced BEFORE
/// the final outer 64-bit Kestrel bridge sumcheck runs so `W_0` is strictly bound beforehand!
#[derive(Clone)]
pub struct CompactPreCommit {
    pub u_init: Q36SisNode,
    /// Precomputed `t_hat` polynomials for Stage 0 (empty if `stages.is_empty()`).
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub y_0: Vec<i64>,
}

/// Proof for one compact 2-tier Kestrel stage over $(R_{64}, q_{36}, \F_{q_{36}^4})$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactStageProof {
    /// Commitment to the NEXT stage (`u_t_{i+1}` for next 2-tier stage, or `u_leaf` for `1T-LEAF`).
    pub u_next: Q36SisNode,
    /// Exact 1-shot $\KN(32, 32)$ projection `y_next = Pi_{i+1} * S_{i+1}` (`1024` integers, Golomb–Rice).
    pub y_next: Vec<i64>,
    /// Bridge degree-2 sumcheck over $\F_{q_{36}^4}$ on `S_{i+1}`.
    pub bridge_sc: SumcheckProofDeg2Q36,
}

/// Complete proof for the Pure-$\KN(32, 32)$ 36-bit Compact Tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactTailProof {
    /// Initial binding commitment `u_init` (`u_t0` or `u_leaf`), absorbed BEFORE outer bridge sumcheck!
    pub u_init: Q36SisNode,
    /// Exact 1-shot $\KN(32, 32)$ projection `y_0 = Pi_0 * W_0` (`1024` integers, Golomb–Rice).
    pub y_0: Vec<i64>,
    /// Exact Limb Bridge: 16 signed integer dot products $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$.
    pub limb_dots: [i64; 16],
    /// Limb-bridge + `y_0` linking sumcheck over $\F_{q_{36}^4}$ on `W_0`.
    pub limb_sc: SumcheckProofDeg2Q36,
    /// Proofs for each compact 2-tier stage (`R0`, `R1`).
    pub stages: Vec<CompactStageProof>,
    /// `leaf_arity - 1` chunk commitments `u_0 .. u_{arity-2}` (last derived from `u_leaf`).
    pub leaf_chunk_nodes: Vec<Q36SisNode>,
    /// `leaf_arity` chunk evaluation polynomials $Z_0 \dots Z_{\mathrm{arity}-1} \in \F_{q_{36}^4}[X]/(X^{64}+1)$.
    pub leaf_chunk_zs: Vec<[Q36Ext4; R64_D]>,
    /// Final folded leaf vector `z_leaf` (`leaf_polys * 64` signed integers, Golomb–Rice).
    pub leaf: Vec<i64>,
}

/// Exact byte breakdown of a [`CompactTailProof`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CompactTailWireBreakdown {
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

impl CompactTailProof {
    pub fn wire_breakdown(&self) -> CompactTailWireBreakdown {
        let mut b = CompactTailWireBreakdown::default();
        b.u_init_bytes = self.u_init.wire_bytes();
        b.y0_bytes = golomb_rice_i64_bytes(&self.y_0);
        b.limb_bridge_bytes = golomb_rice_i64_bytes(&self.limb_dots) + self.limb_sc.wire_bytes();
        for st in &self.stages {
            b.stage_nodes_bytes += st.u_next.wire_bytes();
            b.stage_kn_bytes += golomb_rice_i64_bytes(&st.y_next);
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = self.leaf_chunk_zs.len() * R64_D * Q36Ext4::WIRE_BYTES;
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
        w.write_golomb_rice_i64_fixed(&self.y_0);
        w.write_golomb_rice_i64_fixed(&self.limb_dots);
        self.limb_sc.write_to(w);
        for st in &self.stages {
            st.u_next.write_to(w);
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

    pub fn read_from(r: &mut ByteReader<'_>, params: &CompactTailParams) -> Result<Self, VerifyError> {
        let init_kappa = params
            .stages
            .first()
            .map(|s| s.k2)
            .unwrap_or(params.leaf_kappa);
        let u_init = Q36SisNode::read_from(r, init_kappa)?;
        let y_0 = r.read_golomb_rice_i64_fixed(KN_OUT)?;
        let limb_vec = r.read_golomb_rice_i64_fixed(16)?;
        let mut limb_dots = [0i64; 16];
        limb_dots.copy_from_slice(&limb_vec);
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let limb_sc = SumcheckProofDeg2Q36::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let next_kappa = if idx + 1 < params.stages.len() {
                params.stages[idx + 1].k2
            } else {
                params.leaf_kappa
            };
            let u_next = Q36SisNode::read_from(r, next_kappa)?;
            let y_next = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let mu_next = (st_p.out_polys * R64_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q36::read_from(r, mu_next)?;
            stages.push(CompactStageProof {
                u_next,
                y_next,
                bridge_sc,
            });
        }

        let mut leaf_chunk_nodes = Vec::with_capacity(params.leaf_arity.saturating_sub(1));
        for _ in 0..params.leaf_arity.saturating_sub(1) {
            leaf_chunk_nodes.push(Q36SisNode::read_from(r, params.leaf_kappa)?);
        }
        let mut leaf_chunk_zs = Vec::with_capacity(params.leaf_arity);
        for _ in 0..params.leaf_arity {
            let mut poly = [Q36Ext4::ZERO; R64_D];
            for c in &mut poly {
                *c = Q36Ext4::read_from(r)?;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_polys * R64_D)?;

        Ok(Self {
            u_init,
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
// 4. Stage Helpers (Commit, Fold, Decompose, Bridge Linear Vector & Verifier MLE)
// =============================================================================

/// Commit all `r_active` rows of `w` under `st.a_tree`, decompose `t_0..t_{r_active-1}` into
/// base-$2^9$ digits (`t_hat` packed by `(row_chunk, k1_chunk)`), and commit `t_hat` under `st.b_tree`.
fn commit_compact_stage_t(st: &CompactStageParams, w: &[i64]) -> (Q36SisNode, Vec<[i64; R64_D]>) {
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
fn compute_stage_zs_q36(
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
fn fold_and_decompose_w_q36(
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
fn gadget_b9_point_q36(r_dig: &[Q36Ext4]) -> Q36Ext4 {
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
fn gadget_b8_point_q36(r_dig: Q36Ext4) -> Q36Ext4 {
    Q36Ext4::ONE.sub(r_dig).add(r_dig.scale(256))
}

/// Evaluate $\eq(\bm r_{\mathrm{hi}}, \text{block\_idx})$ for a power-of-2 aligned `CompactPolyBlock`.
#[inline]
fn block_prefix_eq(blk: CompactPolyBlock, r_poly: &[Q36Ext4]) -> Q36Ext4 {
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
fn build_compact_bridge_linear_vec(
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
fn eval_compact_bridge_linear_at(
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
fn write_decomposed_zs_into(st: &CompactStageParams, zs: &[[Q36Ext4; R64_D]], s_next: &mut [i64]) {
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
fn compute_limb_dots(r_q64: &[Q64Ext], w: &[i64]) -> (Vec<Q64Ext>, [i64; 16]) {
    let eq_q64 = build_eq_table_q64_lsb(r_q64);
    debug_assert_eq!(eq_q64.len(), w.len());
    let n = w.len();
    let dots = if n >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = (n + nt - 1) / nt;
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

fn build_limb_linear_vec(eq_q64: &[Q64Ext], rhos: &[Q36Ext4]) -> Vec<Q36Ext4> {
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
        let blk = (n + nt - 1) / nt;
        par_for_chunks_mut(&mut out, blk, |tid, slice| fill(tid * blk, slice));
    } else {
        fill(0, &mut out);
    }
    out
}

fn eval_limb_linear_at(r_q64: &[Q64Ext], rhos: &[Q36Ext4], r0: &[Q36Ext4]) -> Q36Ext4 {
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
fn verify_limb_recombination_q64(limb_dots: &[i64; 16], claim_q64: Q64Ext) -> bool {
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

fn absorb_z_polys_q36(label: &[u8], zs: &[[Q36Ext4; R64_D]], tr: &mut Transcript) {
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

// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

/// Step A (called BEFORE the final outer 64-bit Kestrel bridge sumcheck):
/// Pre-commit `w0` (`N_0` signed integers) into the 36-bit tail (`u_init`), absorb `u_init`,
/// compute 1-shot `KN(32, 32)` projection `y_0`, and absorb `y_0` into `tr`.
pub fn precommit_compact_tail(
    params: &CompactTailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (CompactPreCommit, Kn32x32) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = if let Some(st0) = params.stages.first() {
        commit_compact_stage_t(st0, w0)
    } else {
        (params.leaf_tree.commit_i64(w0), Vec::new())
    };
    u_init.absorb_into(b"ct_u_init", tr);

    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    let y_0 = kn_0.apply_i64(w0);
    absorb_kn_y(b"ct_y0", &y_0, tr);

    (
        CompactPreCommit {
            u_init,
            stage0_t_hat,
            y_0,
        },
        kn_0,
    )
}

/// Verifier counterpart of [`precommit_compact_tail`]: absorb `u_init`, sample `kn_0`,
/// absorb `y_0`, and check `||y_0||_2 <= 10 * beta_0` (1-shot Lean `Theorem 3.4` bound!).
pub fn verify_precommit_compact_tail(
    params: &CompactTailParams,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<Kn32x32, VerifyError> {
    let init_kappa = params
        .stages
        .first()
        .map(|s| s.k2)
        .unwrap_or(params.leaf_kappa);
    if proof.u_init.kappa() != init_kappa {
        return Err(VerifyError::CommitmentMismatch("compact_tail: u_init rank mismatch"));
    }
    if proof.y_0.len() != KN_OUT {
        return Err(VerifyError::CommitmentMismatch("compact_tail: y_0 length mismatch"));
    }
    proof.u_init.absorb_into(b"ct_u_init", tr);
    let kn_0 = Kn32x32::sample(tr, b"ct_kn0", params.n_scalars);
    absorb_kn_y(b"ct_y0", &proof.y_0, tr);
    let max_l2 = KN_COMPLETENESS_FACTOR * params.beta_0;
    if l2_norm_sq_i64(&proof.y_0) > max_l2.saturating_mul(max_l2) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: y_0 KN norm bound exceeded"));
    }
    Ok(kn_0)
}

/// Step B (Prover): Given `w0` bound by `pre`, `kn_0`, and the 64-bit MLE claim
/// `(r_q64, claim_q64)`, run the Exact Limb Bridge + `R0` + `R1` + `1T-LEAF`!
pub fn prove_compact_tail(
    params: &CompactTailParams,
    pre: CompactPreCommit,
    kn_0: &Kn32x32,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> CompactTailProof {
    // 1. Exact Limb Bridge (`16` integer dot products + batched F_{q36^4} sumcheck with `kn_0`)
    let (eq_q64, limb_dots) = compute_limb_dots(r_q64, w0);
    absorb_kn_y(b"ct_limbs", &limb_dots, tr);
    let rhos = challenge_q36_ext4_vec(tr, b"ct_rhos", 16);
    let eta_0 = challenge_q36_ext4_vec(tr, b"ct_eta0", KN_OUT);
    let gamma_0 = challenge_q36_ext4(tr, b"ct_gam0");

    let mut l0 = build_limb_linear_vec(&eq_q64, &rhos);
    kn_0.add_scaled_transpose_into_q36(&mut l0, &eta_0, gamma_0);
    let (limb_sc, mut cur_r) = prove_deg2_q36_small(w0, l0, tr, b"ct_limb_sc");

    // 2. Compact 2-tier Kestrel stages (R0, R1)
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.n_i.trailing_zeros() as usize;
        let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_n];
        let zs = compute_stage_zs_q36(&cur_w, st.n_i, st.r_active, r_col);
        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        let w_hat = fold_and_decompose_w_q36(&cur_w, st.n_i, st.r_active, &cs);

        // Assemble S_next (`out_polys * 64` scalars)
        let mut s_next = vec![0i64; st.out_polys * R64_D];
        let w_off = st.w_block.offset * R64_D;
        s_next[w_off..w_off + w_hat.len()].copy_from_slice(&w_hat);
        for (blk_idx, &(_, _, blk)) in st.t_blocks.iter().enumerate() {
            let tree_off = st.t_tree_offsets[blk_idx];
            for p_rel in 0..blk.size {
                let dst = (blk.offset + p_rel) * R64_D;
                s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[tree_off + p_rel]);
            }
        }
        write_decomposed_zs_into(st, &zs, &mut s_next);

        let (u_next, next_t_hat) = if idx + 1 < params.stages.len() {
            commit_compact_stage_t(&params.stages[idx + 1], &s_next)
        } else {
            (params.leaf_tree.commit_i64(&s_next), Vec::new())
        };
        u_next.absorb_into(b"ct_u_next", tr);

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        let y_next = kn_next.apply_i64(&s_next);
        absorb_kn_y(b"ct_y_next", &y_next, tr);

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let l_vec = build_compact_bridge_linear_vec(
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q36_small(&s_next, l_vec, tr, b"ct_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(CompactStageProof {
            u_next,
            y_next,
            bridge_sc,
        });
    }

    // 3. Final 1-tier Tree-Ajtai Leaf (`leaf_arity`-way fold)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    let sub_tree = params.leaf_tree.subtree(sub_polys);
    let chunk_scalars = sub_polys * R64_D;

    let leaf_chunk_nodes: Vec<Q36SisNode> = (0..ar.saturating_sub(1))
        .map(|j| sub_tree.commit_i64(&cur_w[j * chunk_scalars..(j + 1) * chunk_scalars]))
        .collect();
    for u in &leaf_chunk_nodes {
        u.absorb_into(b"ct_lu", tr);
    }

    let log_sub = sub_polys.trailing_zeros() as usize;
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let leaf_chunk_zs = compute_stage_zs_q36(&cur_w, sub_polys, ar, r_col);
    absorb_z_polys_q36(b"ct_lz", &leaf_chunk_zs, tr);

    let cs_leaf = Challenge64::sample_vec(tr, b"ct_lc", ar.saturating_sub(1));
    let mut leaf = cur_w[..chunk_scalars].to_vec();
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

    CompactTailProof {
        u_init: pre.u_init,
        y_0: pre.y_0,
        limb_dots,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_chunk_zs,
        leaf,
    }
}

/// Step B (Verifier): Verify the Exact Limb Bridge + `R0` + `R1` + `1T-LEAF`.
pub fn verify_compact_tail(
    params: &CompactTailParams,
    kn_0: &Kn32x32,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &CompactTailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("compact_tail: stage count mismatch"));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity
    {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf chunk count mismatch"));
    }
    if proof.leaf.len() != params.leaf_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf length mismatch"));
    }

    // 1. Verify Exact Limb Bridge
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::CommitmentMismatch("compact_tail: limb dot exceeds no-wrap bound"));
        }
    }
    if !verify_limb_recombination_q64(&proof.limb_dots, claim_q64) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: limb recombination mod q64 failed"));
    }
    absorb_kn_y(b"ct_limbs", &proof.limb_dots, tr);
    let rhos = challenge_q36_ext4_vec(tr, b"ct_rhos", 16);
    let eta_0 = challenge_q36_ext4_vec(tr, b"ct_eta0", KN_OUT);
    let gamma_0 = challenge_q36_ext4(tr, b"ct_gam0");

    let mut rhs0 = Q36Ext4::ZERO;
    for k in 0..16 {
        rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
    }
    rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_q36(&eta_0, &proof.y_0)));

    let mu0 = params.n_scalars.trailing_zeros() as usize;
    let (mut cur_r, mut cur_claim, final_b0) =
        verify_deg2_q36(rhs0, mu0, &proof.limb_sc, tr, b"ct_limb_sc")
            .map_err(VerifyError::SumcheckFailed)?;
    let exp_b0 = eval_limb_linear_at(r_q64, &rhos, &cur_r)
        .add(gamma_0.mul(kn_0.eval_transpose_at_q36(&eta_0, &cur_r)));
    if final_b0 != exp_b0 {
        return Err(VerifyError::CommitmentMismatch("compact_tail: limb sumcheck final_b mismatch"));
    }

    // 2. Verify Compact 2-tier Kestrel stages
    let mut cur_u = proof.u_init.clone();
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let next_kappa = if idx + 1 < params.stages.len() {
            params.stages[idx + 1].k2
        } else {
            params.leaf_kappa
        };
        if st_proof.u_next.kappa() != next_kappa {
            return Err(VerifyError::CommitmentMismatch("compact_tail: u_next rank mismatch"));
        }
        if st_proof.y_next.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch("compact_tail: y_next length mismatch"));
        }
        let cs = Challenge64::sample_vec(tr, b"ct_fold_c", st.r_active.saturating_sub(1));
        st_proof.u_next.absorb_into(b"ct_u_next", tr);

        let kn_next = Kn32x32::sample(tr, b"ct_kn_next", st.active_polys * R64_D);
        absorb_kn_y(b"ct_y_next", &st_proof.y_next, tr);
        let max_l2 = KN_COMPLETENESS_FACTOR * st.beta_next;
        if l2_norm_sq_i64(&st_proof.y_next) > max_l2.saturating_mul(max_l2) {
            return Err(VerifyError::CommitmentMismatch("compact_tail: stage KN norm bound exceeded"));
        }

        let eta_next = challenge_q36_ext4_vec(tr, b"ct_eta_n", KN_OUT);
        let alpha_b = challenge_q36_ext4_vec(tr, b"ct_ab", st.k2 * R64_D);
        let alpha_a = challenge_q36_ext4_vec(tr, b"ct_aa", st.k1 * R64_D);
        let alpha_z = challenge_q36_ext4_vec(tr, b"ct_az", R64_D);
        let gamma = challenge_q36_ext4(tr, b"ct_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let rhs = cur_u
            .dot_q36_ext4(&alpha_b)
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y_q36(&eta_next, &st_proof.y_next)));

        let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q36(rhs, mu_next, &st_proof.bridge_sc, tr, b"ct_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_compact_bridge_linear_at(
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch("compact_tail: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify 1-tier Tree-Ajtai Leaf (`leaf_arity`-way fold)
    let ar = params.leaf_arity;
    let sub_polys = params.leaf_polys;
    let sub_tree = params.leaf_tree.subtree(sub_polys);
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa {
            return Err(VerifyError::CommitmentMismatch("compact_tail: leaf chunk rank mismatch"));
        }
        u.absorb_into(b"ct_lu", tr);
    }

    // Derive final chunk commitment `u_{ar-1}` from `cur_u` using `combine = M_{lvl,0} * left + right`!
    let all_nodes: Vec<Q36SisNode> = match ar {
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
        _ => return Err(VerifyError::InvalidDimension("compact_tail: unsupported leaf arity")),
    };

    absorb_z_polys_q36(b"ct_lz", &proof.leaf_chunk_zs, tr);

    // Check sum_j eq(r_row)_j * <Z_j, eq(r_coef)> == cur_claim
    let log_sub = sub_polys.trailing_zeros() as usize;
    let log_ar = ar.trailing_zeros() as usize;
    let eq_coef = build_eq_table_q36_lsb(&cur_r[..R64_LOG_D]);
    let eq_row = build_eq_table_q36_lsb(&cur_r[R64_LOG_D + log_sub..R64_LOG_D + log_sub + log_ar]);
    let mut z_claim = Q36Ext4::ZERO;
    for j in 0..ar {
        let mut z_at_coef = Q36Ext4::ZERO;
        for c in 0..R64_D {
            z_at_coef = z_at_coef.add(proof.leaf_chunk_zs[j][c].mul(eq_coef[c]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_coef));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf Z_j evaluation mismatch"));
    }

    let cs_leaf = Challenge64::sample_vec(tr, b"ct_lc", ar.saturating_sub(1));

    // Check L2 norm of leaf
    if l2_norm_sq_i64(&proof.leaf) > params.leaf_beta.saturating_mul(params.leaf_beta) {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf L2 norm exceeded"));
    }

    // Check sub_tree.commit_i64(&proof.leaf) == u_0 + sum_{j=1}^{ar-1} c_{j-1} * u_j
    let mut expected_u = all_nodes[0].clone();
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            cs_leaf[j - 1].mac_q36(&mut expected_u.polys[row], &all_nodes[j].polys[row]);
        }
    }
    let got_u = sub_tree.commit_i64(&proof.leaf);
    if got_u != expected_u {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf Ajtai opening mismatch"));
    }

    // Check sum_k eq(r_col)_k * leaf[k](X) == Z_0(X) + sum_{j=1}^{ar-1} c_{j-1}(X) * Z_j(X)
    let mut expected_z = proof.leaf_chunk_zs[0];
    for j in 1..ar {
        cs_leaf[j - 1].mac_q36_ext4(&mut expected_z, &proof.leaf_chunk_zs[j]);
    }
    let r_col = &cur_r[R64_LOG_D..R64_LOG_D + log_sub];
    let got_z = compute_stage_zs_q36(&proof.leaf, sub_polys, 1, r_col)[0];
    if got_z != expected_z {
        return Err(VerifyError::CommitmentMismatch("compact_tail: leaf folded evaluation mismatch"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::q64::Q64_P;

    #[test]
    fn test_q36_tree_ajtai_transpose_and_mle_exact() {
        let ntt = Arc::new(PartialNtt64Q36::new());
        let seed = [0x42u8; 32];
        let tree = Q36TreeAjtai::setup(ntt, &seed, 7, 6, 128, 16);
        let mut prng = FastPrng::from_seed(&seed, 99);
        let w: Vec<i64> = (0..128 * R64_D)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let u = tree.commit_i64(&w);

        let mut tr = Transcript::new(b"test_tree_q36");
        let alpha = challenge_q36_ext4_vec(&mut tr, b"alpha", 6 * R64_D);
        let lhs = u.dot_q36_ext4(&alpha);
        let bt_alpha = tree.expand_transpose_q36(&alpha);
        let mut rhs = Q36Ext4::ZERO;
        for i in 0..w.len() {
            rhs = rhs.add(bt_alpha[i].scale_i64(w[i]));
        }
        assert_eq!(lhs, rhs);

        // Verify verifier MLE evaluation matches direct eq dot product!
        let r = challenge_q36_ext4_vec(&mut tr, b"r", (128 * R64_D).trailing_zeros() as usize);
        let eq = build_eq_table_q36_lsb(&r);
        let mut direct = Q36Ext4::ZERO;
        for i in 0..bt_alpha.len() {
            direct = direct.add(bt_alpha[i].mul(eq[i]));
        }
        let fast = tree.eval_transpose_at_q36(&alpha, &r);
        assert_eq!(fast, direct);
    }

    #[test]
    fn test_compact_tail_full_e2e_wire_and_tamper() {
        let seed = [0x5Au8; 32];
        let n_scalars = 1usize << 17; // 131,072 = 2048 deg-64 polys (exact M=2^26/2^28 handoff!)
        let params = CompactTailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "CompactTail(Profile160): stages={}, leaf_arity={}, leaf_polys={}, Core-SVP = {:.1}b cl / {:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_polys,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 123);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..17)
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

        let mut tr_p = Transcript::new(b"test_ct_e2e");
        let t0 = std::time::Instant::now();
        let (pre, kn_0) = precommit_compact_tail(&params, &w0, &mut tr_p);
        let proof = prove_compact_tail(&params, pre, &kn_0, &w0, &r_q64, &mut tr_p);
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Compact36 tail proof: {:.2} KiB (u_init={:.1}K, y0={:.1}K, limb={:.2}K, st_u={:.1}K, st_y={:.1}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K) | prove={:.1} ms",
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
            prove_ms
        );

        let mut br = ByteReader::new(&bytes);
        let dec = CompactTailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let t1 = std::time::Instant::now();
        let mut tr_v = Transcript::new(b"test_ct_e2e");
        let kn_0_v = verify_precommit_compact_tail(&params, &dec, &mut tr_v).unwrap();
        let tv_pre = t1.elapsed().as_secs_f64() * 1000.0;
        verify_compact_tail(&params, &kn_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();
        let ver_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Micro-profile individual verifier hot spots!
        let mut tr_m = Transcript::new(b"micro");
        let rhos = challenge_q36_ext4_vec(&mut tr_m, b"r", 16);
        let r0 = challenge_q36_ext4_vec(&mut tr_m, b"r0", 17);
        let eta = challenge_q36_ext4_vec(&mut tr_m, b"e", KN_OUT);
        let tm0 = std::time::Instant::now();
        let _ = eval_limb_linear_at(&r_q64, &rhos, &r0);
        let t_limb = tm0.elapsed().as_secs_f64() * 1000.0;
        let tm1 = std::time::Instant::now();
        let _ = kn_0_v.eval_transpose_at_q36(&eta, &r0);
        let t_kn = tm1.elapsed().as_secs_f64() * 1000.0;
        let tm2 = std::time::Instant::now();
        let sub_tree = params.leaf_tree.subtree(params.leaf_polys);
        let _ = sub_tree.commit_i64(&dec.leaf);
        let t_leaf_cm = tm2.elapsed().as_secs_f64() * 1000.0;
        let tm3 = std::time::Instant::now();
        let st0 = &params.stages[0];
        let alpha_a = challenge_q36_ext4_vec(&mut tr_m, b"aa", st0.k1 * R64_D);
        let r_a = challenge_q36_ext4_vec(&mut tr_m, b"ra", R64_LOG_D + st0.n_i.trailing_zeros() as usize);
        let _ = st0.a_tree.eval_transpose_at_q36(&alpha_a, &r_a);
        let t_atree = tm3.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Compact36 tail verify: {:.2} ms (pre={:.2}, limb_eval={:.2}, kn0_eval={:.2}, leaf_cm={:.2}, a_tree_eval={:.2})",
            ver_ms, tv_pre, t_limb, t_kn, t_leaf_cm, t_atree
        );

        // Adversarial tamper test: corrupt claim_q64 -> must reject!
        let bad_claim = claim_q64.add(Q64Ext::ONE);
        let mut tr_bad = Transcript::new(b"test_ct_e2e");
        let kn_bad = verify_precommit_compact_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(verify_compact_tail(&params, &kn_bad, &r_q64, bad_claim, &dec, &mut tr_bad).is_err());

        // Adversarial tamper test: corrupt leaf -> must reject!
        let mut bad_proof = dec.clone();
        bad_proof.leaf[0] ^= 1;
        let mut tr_bad2 = Transcript::new(b"test_ct_e2e");
        let kn_bad2 = verify_precommit_compact_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(verify_compact_tail(&params, &kn_bad2, &r_q64, claim_q64, &bad_proof, &mut tr_bad2).is_err());
    }
}
