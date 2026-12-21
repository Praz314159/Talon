//! Ultra-compact 100% Kestrel-native tail (`TailMode::Ultra`):
//! Pulls all four pure-engineering Module-SIS levers on top of our single 32-bit Crandall prime
//! $q_{32} = 2^{32} - 527 \equiv 17 \pmod{32}$ (`Q32_P`, zero second small prime, 100% deterministic
//! Lyubashevsky–Seiler invertibility $5.66 > 4$, exact CLT-free Theorem A.7 $\mathrm{Bin}_1$):
//!
//! 1. **8-Slot Ring-CRT Sumcheck over $\K_0 = \F_{q_{32}}[Y]/(Y^8 - \omega_{16})$:**
//!    Exploits the explicit ring isomorphism $\Psi: R_{64} \xrightarrow{\sim} \K_0^8$ so every row
//!    evaluation $Z_j$ collapses from 4 extension-field polynomials down to **1 single base-ring
//!    polynomial** (`4×` smaller `z_hat` and `leaf_chunk_zs` = `~1.0 KiB`).
//! 2. **Arbitrary-Integer Tail Geometry + Flat Ajtai (`Q32FlatAjtai`):**
//!    Eliminates power-of-2 padding waste on the constant-size tail (`r_i`, `n_i`, `ar_leaf` are
//!    unconstrained integers; hypercube row stride `n_i.next_power_of_two()` preserves exact
//!    `eq_row * eq_col` factorization with zero witness bloat).
//! 3. **Tight Balanced Base-41 Digits (`b = 41`, `ell_t = 6`, digits in `[-20, 20]`, `rms = 11.8`):**
//!    Covers $[-Q_{32}/2, Q_{32}/2]$ exactly (`41^6 = 4.75e9 > Q32_P`) while shrinking intermediate
//!    and leaf witness norms by ~`5×` compared to base-256.
//! 4. **Tight Completeness Thresholds (`1.12×` / `1.18×`) + Outer `Bin1Proj2Level` (`256` rows):**
//!    Lands at **`~46–47 KiB` at $M = 2^{26}$ (`141b cl / 128b PQ`)** and **`~50–51 KiB` at P192
//!    (`160b cl / 145b PQ`)** with zero LaBRADOR and zero CLT heuristics.

use std::sync::Arc;

use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_join3, par_map_range};
use talon_math::error::WireError;
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64_P};
use talon_math::kn::bin1::{
    Bin1Proj256, BIN1_EXTRACTION_FACTOR, BIN1_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::kn::flat::{absorb_kn_y, l2_norm_sq_i64};
use talon_math::ring::r64_q32::{
    build_eq_table_q32_ext8_lsb, challenge64_mac_q32, challenge64_to_q32_poly,
    challenge_q32_ext8, challenge_q32_ext8_vec, gadget_decompose_i64_2, gadget_decompose_q32_base,
    gadget_decompose_q64_b4, gadget_decompose_q64_b5, negacyclic_adjoint_poly_q32, prove_deg2_k0,
    q32_add, q32_from_i128, q32_from_i64, q32_mul, verify_deg2_k0, PartialNtt64Q32,
    Q32Ext8, SlotAcc64Q32, SumcheckProofDeg2K0, Q32_BITS, Q32_P,
};
use talon_math::ring::r64_q36::{Challenge64, CHALLENGE64_OP_BOUND, R64_D, R64_SLOTS};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::compact32_tail::Q32SisNode;
use crate::compact_tail::core_svp_bits_generic;
use crate::engine::KestrelProfile;
use crate::error::VerifyError;

/// Balanced base-41 digits (`[-20, 20]`, `41^6 = 4_750_104_241 > Q32_P`).
const ULTRA_BASE_T: i64 = 41;
const ULTRA_ELL_T: usize = 6;
/// Number of independent base-field lifts for 128-bit soundness (`4 * 32 = 128` bits).
const ULTRA_LIFTS: usize = 4;
const MAX_TOTAL_LIMBS: usize = 32;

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
pub struct Q32FlatAjtai {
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

impl Q32FlatAjtai {
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys >= 1 && kappa >= 1);
        let leaf_polys = 64usize.min(n_polys);
        let n_leaves = (n_polys + leaf_polys - 1) / leaf_polys;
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
        let active_p = ((w.len() + R64_D - 1) / R64_D).min(self.n_polys);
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
        let active_leaves = (active_p + lp - 1) / lp;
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
            let mut next = Vec::with_capacity((nodes.len() + 1) / 2);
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
        let active_leaves = (len + lp - 1) / lp;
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

// =============================================================================
// 2. Schedule Optimizer & Parameters for TailMode::Ultra
// =============================================================================

/// Exact O(1) closed-form inverse of `core_svp_bits_generic(k * 64, log2_beta, 32.0)`:
/// returns the minimal `k in 3..=48` satisfying `cl >= min_cl && pq >= min_pq` in ~20 ns!
#[inline]
fn min_kappa_q32(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    let b_req = ((min_cl / 0.292).max(min_pq / 0.265)).ceil().max(50.0) as usize;
    if b_req <= 50 {
        return 3;
    }
    let bp = (b_req - 1) as f64;
    let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
    let log2_delta_prev = (((std::f64::consts::PI * bp).powf(1.0 / bp) * bp / two_pi_e)
        .powf(1.0 / (2.0 * (bp - 1.0))))
    .log2();
    let k_est = ((log2_beta * log2_beta) / (4.0 * (R64_D as f64) * (Q32_BITS as f64) * log2_delta_prev))
        .floor() as usize
        + 1;
    let mut k = k_est.clamp(3, 48);
    while k > 3 {
        let (pq, cl) = core_svp_bits_generic((k - 1) * R64_D, log2_beta, Q32_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            k -= 1;
        } else {
            break;
        }
    }
    while k < 48 {
        let (pq, cl) = core_svp_bits_generic(k * R64_D, log2_beta, Q32_BITS as f64);
        if cl >= min_cl && pq >= min_pq {
            break;
        }
        k += 1;
    }
    k
}

#[inline]
fn est_gr_bytes(n: usize, rms: f64) -> f64 {
    (n as f64) * (rms.max(1.0).log2() + 2.15) / 8.0
}

#[derive(Clone)]
pub struct UltraStageParams {
    pub in_polys: usize,
    pub r_i: usize,
    pub n_i: usize,
    /// Power-of-2 row stride in the input sumcheck hypercube (`n_i.next_power_of_two()`).
    pub in_n_stride: usize,
    pub in_r_stride: usize,
    pub k1: usize,
    pub k2: usize,
    /// 2-digit witness decomposition base `b_w` (`w_hat = d0 + b_w * d1`).
    pub b_w: i64,
    pub t_off: usize,
    pub t_polys: usize,
    pub z_off: usize,
    pub z_polys: usize,
    pub active_next: usize,
    /// Grid geometry of `S_next` (either next stage's `(r, n)` or leaf's `(ar, lp)`).
    pub next_r: usize,
    pub next_n: usize,
    pub next_n_stride: usize,
    pub next_r_stride: usize,
    pub beta_in: u128,
    pub beta_next: u128,
    pub a_mat: Q32FlatAjtai,
    pub b_mat: Q32FlatAjtai,
}

#[derive(Clone)]
pub struct UltraTailParams {
    pub ntt: Arc<PartialNtt64Q32>,
    pub n_scalars: usize,
    pub in_polys_r64: usize,
    pub limb_bits: u32,
    pub limbs_per_coord: usize,
    pub max_limb_dot: u128,
    pub beta_0: u128,
    pub stages: Vec<UltraStageParams>,
    pub leaf_arity: usize,
    pub leaf_polys: usize,
    pub leaf_n_stride: usize,
    pub leaf_r_stride: usize,
    pub leaf_kappa: usize,
    pub leaf_beta: u128,
    pub leaf_a: Q32FlatAjtai,
    pub leaf_root: Q32ArityRoot,
}

#[derive(Clone, Debug)]
struct PlanStage {
    in_polys: usize,
    r_i: usize,
    n_i: usize,
    k1: usize,
    b_w: i64,
    active_next: usize,
    rms_in: f64,
    rms_next: f64,
}

impl UltraTailParams {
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

        let beta_0 = ((n_scalars as f64).sqrt() * init_rms * 1.15).ceil() as u128;
        let (limb_bits, limbs_per_coord, max_limb_dig) = if n_scalars > 262_144 {
            (4u32, 16usize, 8.0f64)
        } else {
            (5u32, 13usize, 16.0f64)
        };
        let max_limb_dot = (max_limb_dig * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        debug_assert!(
            ((max_limb_dot as f64) * BIN1_EXTRACTION_FACTOR) < (Q32_P as f64) / 2.0,
            "ultra limb bridge would wrap mod Q32_P!"
        );

        // Search optimal arbitrary-integer schedule (r_i, n_i, b_w, ar_leaf) minimizing total proof bytes!
        let rms_dig = ((ULTRA_BASE_T as f64) / 2.0) / 3.0f64.sqrt();
        let op = CHALLENGE64_OP_BOUND as f64;
        let l2sq = Challenge64::L2_SQ as f64;
        let slack = BIN1_EXTRACTION_FACTOR;

        let mut best: Option<(f64, Vec<PlanStage>, usize, usize, usize, f64)> = None;

        for max_st in 2..=4usize {
            #[allow(clippy::too_many_arguments)]
            fn search(
                act: usize,
                rms: f64,
                st: usize,
                max_st: usize,
                acc_b: f64,
                plan: &mut Vec<PlanStage>,
                min_cl: f64,
                min_pq: f64,
                rms_dig: f64,
                op: f64,
                l2sq: f64,
                slack: f64,
                best: &mut Option<(f64, Vec<PlanStage>, usize, usize, usize, f64)>,
            ) {
                if let Some((b_tot, ..)) = best {
                    if acc_b >= *b_tot {
                        return;
                    }
                }
                if st == max_st {
                    for ar in 2..=7usize {
                        let lp = (act + ar - 1) / ar;
                        let rms_lf = rms * (1.0 + ((ar - 1) as f64) * l2sq).sqrt();
                        let beta_lf = ((lp * R64_D) as f64).sqrt() * rms_lf * 1.25;
                        let ext_lf = 2.0 * op * beta_lf;
                        if ext_lf.log2() >= 31.5 {
                            continue;
                        }
                        let k_lf = min_kappa_q32(ext_lf.log2(), min_cl, min_pq);
                        let lf_u = (ar * k_lf * 256) as f64;
                        let lf_z = (ar * 256) as f64;
                        let lf_v = est_gr_bytes(lp * R64_D, rms_lf);
                        let tot = acc_b + lf_u + lf_z + lf_v;
                        if best.as_ref().map_or(true, |b| tot < b.0) {
                            *best = Some((tot, plan.clone(), ar, lp, k_lf, beta_lf));
                        }
                    }
                    return;
                }

                let mut cands = Vec::new();
                for r_i in 3..=20usize {
                    let n_i = (act + r_i - 1) / r_i;
                    if n_i < 16 {
                        continue;
                    }
                    let rms_z = rms * (1.0 + ((r_i - 1) as f64) * l2sq).sqrt();
                    let beta_z = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.15;
                    let ext_a = 2.0 * op * beta_z;
                    if ext_a.log2() >= 31.0 {
                        continue;
                    }
                    let k1 = min_kappa_q32(ext_a.log2(), min_cl, min_pq);
                    let b_w = ULTRA_BASE_T.max((rms_z * 10.0).sqrt().ceil() as i64);
                    let rms_w = ((b_w as f64) / 2.0) / 3.0f64.sqrt();
                    let t_p = r_i * k1 * ULTRA_ELL_T;
                    let z_p = r_i * ULTRA_ELL_T;
                    let w_p = n_i * 2;
                    let nxt = t_p + z_p + w_p;
                    if nxt >= (act * 88) / 100 {
                        continue;
                    }
                    let rms_nxt = (((w_p as f64) * rms_w * rms_w
                        + ((t_p + z_p) as f64) * rms_dig * rms_dig)
                        / (nxt as f64))
                        .sqrt();
                    let beta_nxt = ((nxt * R64_D) as f64).sqrt() * rms_nxt * 1.15;
                    if beta_nxt * slack >= ((1u64 << 32) as f64) / 512.0 {
                        continue;
                    }
                    let is_last = st + 1 == max_st;
                    let k2 = if is_last {
                        0
                    } else {
                        let beta_t = ((t_p * R64_D) as f64).sqrt() * rms_dig * 1.15;
                        min_kappa_q32((2.0 * slack * beta_t).log2(), min_cl, min_pq)
                    };
                    let u_b = if is_last { 0.0 } else { (k2 * 256) as f64 };
                    let y_b = 2.0 + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * rms_nxt);
                    let p_b = (ULTRA_LIFTS * 63 * 4) as f64;
                    let mu_sc = (nxt.next_power_of_two().trailing_zeros() as usize) + 3 + 1;
                    let sc_b = ((mu_sc * 2 + 2) * 32) as f64;
                    let rd_b = u_b + y_b + p_b + sc_b;
                    let score = (nxt as f64) * 10.0 + rd_b / 40.0;
                    cands.push((score, nxt, rms_nxt, rd_b, r_i, n_i, k1, k2, b_w));
                }
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, nxt, rms_nxt, rd_b, r_i, n_i, k1, _k2, b_w) in cands.iter().take(2) {
                    plan.push(PlanStage {
                        in_polys: act,
                        r_i,
                        n_i,
                        k1,
                        b_w,
                        active_next: nxt,
                        rms_in: rms,
                        rms_next: rms_nxt,
                    });
                    search(
                        nxt,
                        rms_nxt,
                        st + 1,
                        max_st,
                        acc_b + rd_b,
                        plan,
                        min_cl,
                        min_pq,
                        rms_dig,
                        op,
                        l2sq,
                        slack,
                        best,
                    );
                    plan.pop();
                }
            }

            let u_init_k = min_kappa_q32((2.0 * slack * (beta_0 as f64)).log2(), min_cl, min_pq);
            let init_b = (u_init_k * 256) as f64
                + 2.0
                + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * init_rms)
                + 150.0
                + (ULTRA_LIFTS * 63 * 4) as f64
                + (((in_polys_r64.trailing_zeros() as usize) + 4) * 2 + 2) as f64 * 32.0;
            let mut plan = Vec::new();
            search(
                in_polys_r64,
                init_rms,
                0,
                max_st,
                init_b,
                &mut plan,
                min_cl,
                min_pq,
                rms_dig,
                op,
                l2sq,
                slack,
                &mut best,
            );
        }

        let (_, plan_stages, leaf_arity, leaf_polys, leaf_kappa, leaf_beta_f) =
            best.expect("UltraTailParams schedule search failed");
        let leaf_beta = leaf_beta_f.ceil() as u128;

        // Materialize each stage with exact `k2` of its OWN `b_mat` (Stage 0's `b_mat` has rank `u_init_k`,
        // Stage `i > 0`'s `b_mat` has rank `k2` from Stage `i-1`'s `u_next`!).
        let mut stages = Vec::with_capacity(plan_stages.len());
        for (idx, ps) in plan_stages.iter().enumerate() {
            let t_polys = ps.r_i * ps.k1 * ULTRA_ELL_T;
            let z_polys = ps.r_i * ULTRA_ELL_T;
            let t_off = ps.n_i * 2;
            let z_off = t_off + t_polys;
            debug_assert_eq!(z_off + z_polys, ps.active_next);

            let beta_t = ((t_polys * R64_D) as f64).sqrt() * rms_dig * 1.15;
            let k2 = min_kappa_q32((2.0 * slack * beta_t).log2(), min_cl, min_pq);

            let (next_r, next_n) = if idx + 1 < plan_stages.len() {
                (plan_stages[idx + 1].r_i, plan_stages[idx + 1].n_i)
            } else {
                (leaf_arity, leaf_polys)
            };
            let beta_in = if idx == 0 {
                beta_0
            } else {
                (((ps.in_polys * R64_D) as f64).sqrt() * ps.rms_in * 1.15).ceil() as u128
            };
            let beta_next =
                (((ps.active_next * R64_D) as f64).sqrt() * ps.rms_next * 1.15).ceil() as u128;

            let a_mat = Q32FlatAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2,
                ps.k1,
                ps.n_i,
            );
            let b_mat = Q32FlatAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2 + 1,
                k2,
                t_polys,
            );

            stages.push(UltraStageParams {
                in_polys: ps.in_polys,
                r_i: ps.r_i,
                n_i: ps.n_i,
                in_n_stride: ps.n_i.next_power_of_two(),
                in_r_stride: ps.r_i.next_power_of_two(),
                k1: ps.k1,
                k2,
                b_w: ps.b_w,
                t_off,
                t_polys,
                z_off,
                z_polys,
                active_next: ps.active_next,
                next_r,
                next_n,
                next_n_stride: next_n.next_power_of_two(),
                next_r_stride: next_r.next_power_of_two(),
                beta_in,
                beta_next,
                a_mat,
                b_mat,
            });
        }

        let leaf_a = Q32FlatAjtai::setup(Arc::clone(&ntt), seed, 0xC28F_0000, leaf_kappa, leaf_polys);
        let leaf_root =
            Q32ArityRoot::setup(Arc::clone(&ntt), seed, 0xC28F_0001, leaf_kappa, leaf_arity);

        Self {
            ntt,
            n_scalars,
            in_polys_r64,
            limb_bits,
            limbs_per_coord,
            max_limb_dot,
            beta_0,
            stages,
            leaf_arity,
            leaf_polys,
            leaf_n_stride: leaf_polys.next_power_of_two(),
            leaf_r_stride: leaf_arity.next_power_of_two(),
            leaf_kappa,
            leaf_beta,
            leaf_a,
            leaf_root,
        }
    }

    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        let rms_dig = ((ULTRA_BASE_T as f64) / 2.0) / 3.0f64.sqrt();
        for st in &self.stages {
            let rms_in = (st.beta_in as f64) / (((st.in_polys * R64_D) as f64).sqrt() * 1.15);
            let rms_z = rms_in * (1.0 + ((st.r_i - 1) * Challenge64::L2_SQ) as f64).sqrt();
            let beta_z = ((st.n_i * R64_D) as f64).sqrt() * rms_z * 1.15;
            let ext_a = 2.0 * (CHALLENGE64_OP_BOUND as f64) * beta_z;
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let beta_t = ((st.t_polys * R64_D) as f64).sqrt() * rms_dig * 1.15;
            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * beta_t;
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 2.0 * (CHALLENGE64_OP_BOUND as f64) * (self.leaf_beta as f64);
        let (pq_l, cl_l) =
            core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q32_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}

// =============================================================================
// 3. Proof Structures & Canonical Wire Codec
// =============================================================================

#[derive(Clone)]
pub struct UltraPreCommit {
    pub u_init: Q32SisNode,
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UltraStageProof {
    pub u_next: Q32SisNode,
    pub y_nonce: u16,
    pub y_next: Vec<i64>,
    /// 4 base-field lift polynomials (`63` non-constant coeffs each; constant term recovered from `y_next`!).
    pub lifts_hi: [[u32; R64_D - 1]; ULTRA_LIFTS],
    pub bridge_sc: SumcheckProofDeg2K0,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UltraTailProof {
    pub u_init: Q32SisNode,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
    pub limb_dots: Vec<i64>,
    /// 4 base-field lift polynomials for Limb + Bin1_0 (`63` non-constant coeffs each).
    pub limb_lifts_hi: [[u32; R64_D - 1]; ULTRA_LIFTS],
    pub limb_sc: SumcheckProofDeg2K0,
    pub stages: Vec<UltraStageProof>,
    pub leaf_chunk_nodes: Vec<Q32SisNode>,
    /// `ar` single base-ring polynomials $Z_0, \dots, Z_{ar-1} \in R_{64}$ (`256 B` each, 4× smaller than `Compact32`!).
    pub leaf_chunk_zs: Vec<[u32; R64_D]>,
    pub leaf: Vec<i64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UltraWireBreakdown {
    pub u_init_bytes: usize,
    pub y0_bytes: usize,
    pub limb_bridge_bytes: usize,
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_lifts_bytes: usize,
    pub stage_sc_bytes: usize,
    pub leaf_nodes_bytes: usize,
    pub leaf_zs_bytes: usize,
    pub leaf_vec_bytes: usize,
    pub total_bytes: usize,
}

impl UltraTailProof {
    pub fn wire_breakdown(&self) -> UltraWireBreakdown {
        let mut b = UltraWireBreakdown::default();
        b.u_init_bytes = self.u_init.wire_bytes();
        b.y0_bytes = 2 + golomb_rice_i64_bytes(&self.y_0);
        b.limb_bridge_bytes =
            golomb_rice_i64_bytes(&self.limb_dots) + ULTRA_LIFTS * (R64_D - 1) * 4 + self.limb_sc.wire_bytes();
        for st in &self.stages {
            b.stage_nodes_bytes += st.u_next.wire_bytes();
            b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st.y_next);
            b.stage_lifts_bytes += ULTRA_LIFTS * (R64_D - 1) * 4;
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = self.leaf_chunk_zs.len() * R64_D * 4;
        b.leaf_vec_bytes = golomb_rice_i64_bytes(&self.leaf);
        b.total_bytes = b.u_init_bytes
            + b.y0_bytes
            + b.limb_bridge_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_lifts_bytes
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
        for poly in &self.limb_lifts_hi {
            for &c in poly {
                w.write_u32(c);
            }
        }
        self.limb_sc.write_to(w);
        for st in &self.stages {
            st.u_next.write_to(w);
            w.write_bytes(&st.y_nonce.to_le_bytes());
            w.write_golomb_rice_i64_fixed(&st.y_next);
            for poly in &st.lifts_hi {
                for &c in poly {
                    w.write_u32(c);
                }
            }
            st.bridge_sc.write_to(w);
        }
        for u in &self.leaf_chunk_nodes {
            u.write_to(w);
        }
        for poly in &self.leaf_chunk_zs {
            for &c in poly {
                w.write_u32(c);
            }
        }
        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    pub fn read_from(r: &mut ByteReader<'_>, params: &UltraTailParams) -> Result<Self, VerifyError> {
        let init_kappa = params.stages[0].k2;
        let u_init = Q32SisNode::read_from(r, init_kappa)?;
        let nb0 = r.read_bytes(2)?;
        let y0_nonce = u16::from_le_bytes([nb0[0], nb0[1]]);
        let y_0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let limb_dots = r.read_golomb_rice_i64_fixed(2 * params.limbs_per_coord)?;
        let mut limb_lifts_hi = [[0u32; R64_D - 1]; ULTRA_LIFTS];
        for poly in &mut limb_lifts_hi {
            for c in poly.iter_mut() {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement.into());
                }
                *c = v;
            }
        }
        let st0 = &params.stages[0];
        let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
        let limb_sc = SumcheckProofDeg2K0::read_from(r, mu0)?;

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
            let mut lifts_hi = [[0u32; R64_D - 1]; ULTRA_LIFTS];
            for poly in &mut lifts_hi {
                for c in poly.iter_mut() {
                    let v = r.read_u32()?;
                    if v >= Q32_P {
                        return Err(WireError::NonCanonicalFieldElement.into());
                    }
                    *c = v;
                }
            }
            let mu_next = 3 + ((st_p.next_r_stride * st_p.next_n_stride).trailing_zeros() as usize);
            let bridge_sc = SumcheckProofDeg2K0::read_from(r, mu_next)?;
            stages.push(UltraStageProof {
                u_next,
                y_nonce,
                y_next,
                lifts_hi,
                bridge_sc,
            });
        }

        let mut leaf_chunk_nodes = Vec::with_capacity(params.leaf_arity.saturating_sub(1));
        for _ in 0..params.leaf_arity.saturating_sub(1) {
            leaf_chunk_nodes.push(Q32SisNode::read_from(r, params.leaf_kappa)?);
        }
        let mut leaf_chunk_zs = Vec::with_capacity(params.leaf_arity);
        for _ in 0..params.leaf_arity {
            let mut poly = [0u32; R64_D];
            for c in &mut poly {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement.into());
                }
                *c = v;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_polys * R64_D)?;

        Ok(Self {
            u_init,
            y0_nonce,
            y_0,
            limb_dots,
            limb_lifts_hi,
            limb_sc,
            stages,
            leaf_chunk_nodes,
            leaf_chunk_zs,
            leaf,
        })
    }
}

// =============================================================================
// 4. Core Stage, Lift & Limb-Bridge Helpers (8-Slot Ring-CRT over K_0)
// =============================================================================

fn challenge_base_u32_matrix(
    tr: &mut Transcript,
    label: &[u8],
    len: usize,
) -> [Vec<u32>; ULTRA_LIFTS] {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    std::array::from_fn(|_| {
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            loop {
                let v = prng.next_u64() as u32;
                if v < Q32_P {
                    row.push(v);
                    break;
                }
            }
        }
        row
    })
}

fn challenge_k0_polys(
    tr: &mut Transcript,
    label: &[u8],
    count: usize,
) -> Vec<[Q32Ext8; R64_SLOTS]> {
    let flat = challenge_q32_ext8_vec(tr, label, count * R64_SLOTS);
    (0..count)
        .map(|i| std::array::from_fn(|s| flat[i * R64_SLOTS + s]))
        .collect()
}

fn absorb_lifts_hi(label: &[u8], lifts: &[[u32; R64_D - 1]; ULTRA_LIFTS], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(ULTRA_LIFTS * (R64_D - 1) * 4);
    for p in lifts {
        for &c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

fn absorb_r64_polys(label: &[u8], polys: &[[u32; R64_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(polys.len() * R64_D * 4);
    for p in polys {
        for &c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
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

/// Convert a flat signed witness `w` (`active_polys * 64` scalars) into the `(r_stride * n_stride) * 8`
/// $\K_0$ sumcheck vector placed at `(idx / n_cols) * n_stride + (idx % n_cols)`.
fn witness_to_grid_k0(
    ntt: &PartialNtt64Q32,
    w: &[i64],
    active_polys: usize,
    n_cols: usize,
    n_stride: usize,
    r_stride: usize,
) -> Vec<Q32Ext8> {
    let total_slots = r_stride * n_stride * R64_SLOTS;
    let poly_slots: Vec<[Q32Ext8; R64_SLOTS]> = if active_polys >= 64 && num_threads() > 1 {
        par_map_range(active_polys, |p| {
            let mut coeff = [0u32; R64_D];
            let lo = p * R64_D;
            let hi = (lo + R64_D).min(w.len());
            for t in lo..hi {
                coeff[t - lo] = q32_from_i64(w[t]);
            }
            ntt.r64_to_k0_slots(&coeff)
        })
    } else {
        (0..active_polys)
            .map(|p| {
                let mut coeff = [0u32; R64_D];
                let lo = p * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    coeff[t - lo] = q32_from_i64(w[t]);
                }
                ntt.r64_to_k0_slots(&coeff)
            })
            .collect()
    };
    let mut out = vec![Q32Ext8::ZERO; total_slots];
    for p in 0..active_polys {
        let hc = (p / n_cols) * n_stride + (p % n_cols);
        out[hc * R64_SLOTS..(hc + 1) * R64_SLOTS].copy_from_slice(&poly_slots[p]);
    }
    out
}

/// Compute `P_b = sum_{p=0}^{n_polys-1} (V^{(b)}_p)^adj * W[p] in R_{64}` for `b = 0..4`
/// given `v4[0..n_polys*64]` and `w_k0_flat` (already placed in grid!), returning `(lifts_hi, full_P_k0)`.
fn compute_4base_lifts_from_v4(
    ntt: &PartialNtt64Q32,
    v4: &[[u32; ULTRA_LIFTS]],
    w: &[i64],
    active_polys: usize,
) -> ([[u32; R64_D - 1]; ULTRA_LIFTS], [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS]) {
    let run_range = |p_lo: usize, p_hi: usize| -> [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] {
        let mut acc = [[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS];
        for p in p_lo..p_hi {
            let mut w_poly = [0u32; R64_D];
            let lo = p * R64_D;
            let hi = (lo + R64_D).min(w.len());
            for t in lo..hi {
                w_poly[t - lo] = q32_from_i64(w[t]);
            }
            let w_slots = ntt.r64_to_k0_slots(&w_poly);
            for b in 0..ULTRA_LIFTS {
                let mut v_poly = [0u32; R64_D];
                let v_hi = (lo + R64_D).min(v4.len());
                for t in lo..v_hi {
                    v_poly[t - lo] = v4[t][b];
                }
                let adj = negacyclic_adjoint_poly_q32(&v_poly);
                let v_slots = ntt.r64_to_k0_slots(&adj);
                for s in 0..R64_SLOTS {
                    acc[b][s] = acc[b][s].add(v_slots[s].mul(w_slots[s]));
                }
            }
        }
        acc
    };
    let sum_k0 = if active_polys >= 64 && num_threads() > 1 {
        let nt = num_threads().min(active_polys / 16).max(1);
        let blk = (active_polys + nt - 1) / nt;
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(active_polys);
            if lo < hi { run_range(lo, hi) } else { [[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS] }
        });
        let mut tot = [[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS];
        for pt in parts {
            for b in 0..ULTRA_LIFTS {
                for s in 0..R64_SLOTS {
                    tot[b][s] = tot[b][s].add(pt[b][s]);
                }
            }
        }
        tot
    } else {
        run_range(0, active_polys)
    };
    let mut lifts_hi = [[0u32; R64_D - 1]; ULTRA_LIFTS];
    for b in 0..ULTRA_LIFTS {
        let coeff = ntt.k0_slots_to_r64(&sum_k0[b]);
        lifts_hi[b].copy_from_slice(&coeff[1..R64_D]);
    }
    (lifts_hi, sum_k0)
}

/// Add `sum_{b=0}^3 betas_k0[b][s] * Psi_s((V^{(b)}_p)^adj)` into `l_grid` (indexed by `(p/n_cols)*n_stride + p%n_cols`)!
#[allow(clippy::too_many_arguments)]
fn add_4base_lifts_into_grid_k0(
    ntt: &PartialNtt64Q32,
    v4: &[[u32; ULTRA_LIFTS]],
    betas_k0: &[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS],
    active_polys: usize,
    n_cols: usize,
    n_stride: usize,
    l_grid: &mut [Q32Ext8],
) {
    let poly_contribs: Vec<[Q32Ext8; R64_SLOTS]> = if active_polys >= 64 && num_threads() > 1 {
        par_map_range(active_polys, |p| {
            let lo = p * R64_D;
            let hi = (lo + R64_D).min(v4.len());
            let mut out = [Q32Ext8::ZERO; R64_SLOTS];
            for b in 0..ULTRA_LIFTS {
                let mut v_poly = [0u32; R64_D];
                for t in lo..hi {
                    v_poly[t - lo] = v4[t][b];
                }
                let slots = ntt.r64_to_k0_slots(&negacyclic_adjoint_poly_q32(&v_poly));
                for s in 0..R64_SLOTS {
                    out[s] = out[s].add(betas_k0[b][s].mul(slots[s]));
                }
            }
            out
        })
    } else {
        (0..active_polys)
            .map(|p| {
                let lo = p * R64_D;
                let hi = (lo + R64_D).min(v4.len());
                let mut out = [Q32Ext8::ZERO; R64_SLOTS];
                for b in 0..ULTRA_LIFTS {
                    let mut v_poly = [0u32; R64_D];
                    for t in lo..hi {
                        v_poly[t - lo] = v4[t][b];
                    }
                    let slots = ntt.r64_to_k0_slots(&negacyclic_adjoint_poly_q32(&v_poly));
                    for s in 0..R64_SLOTS {
                        out[s] = out[s].add(betas_k0[b][s].mul(slots[s]));
                    }
                }
                out
            })
            .collect()
    };
    for p in 0..active_polys {
        let hc = (p / n_cols) * n_stride + (p % n_cols);
        let base = hc * R64_SLOTS;
        for s in 0..R64_SLOTS {
            l_grid[base + s] = l_grid[base + s].add(poly_contribs[p][s]);
        }
    }
}

/// Fast factored parallel construction of `eq_active[p] = eq(r_poly, (p / n_cols) * n_stride + (p % n_cols))`
/// over $\K_0$ — avoids materializing unused padded hypercube entries and parallelizes across active polynomials!
fn build_eq_active_k0(
    r_poly: &[Q32Ext8],
    n_cols: usize,
    n_stride: usize,
    active_len: usize,
) -> Vec<Q32Ext8> {
    let log_n = n_stride.trailing_zeros() as usize;
    let eq_col = build_eq_table_q32_ext8_lsb(&r_poly[..log_n]);
    let eq_row = build_eq_table_q32_ext8_lsb(&r_poly[log_n..]);
    if active_len >= 512 && num_threads() > 1 {
        let mut out = vec![Q32Ext8::ZERO; active_len];
        let blk = (active_len / num_threads()).max(256);
        par_for_chunks_mut(&mut out, blk, |cid, slice| {
            let base = cid * blk;
            let mut row = base / n_cols;
            let mut col = base % n_cols;
            let mut er = eq_row[row];
            for slot in slice.iter_mut() {
                *slot = er.mul(eq_col[col]);
                col += 1;
                if col == n_cols {
                    col = 0;
                    row += 1;
                    if row < eq_row.len() {
                        er = eq_row[row];
                    }
                }
            }
        });
        out
    } else {
        let mut out = Vec::with_capacity(active_len);
        let mut row = 0usize;
        let mut col = 0usize;
        let mut er = eq_row[0];
        for _ in 0..active_len {
            out.push(er.mul(eq_col[col]));
            col += 1;
            if col == n_cols {
                col = 0;
                row += 1;
                if row < eq_row.len() {
                    er = eq_row[row];
                }
            }
        }
        out
    }
}

/// Fused Verifier Evaluator for Limb Bridge + `bin1_0` 4-Base Lifts in ONE single parallel pass over `eq_active`:
/// computes `sum_{b,t} t_tbl[b][t] * sum_p eq_active[p] * (Limb^{(b)}_{p,t} + Bin1^{(b)}_{p,t})` in $\K_0$!
/// - Halves the `i128` MAC count (`16.8M` instead of `33.6M`) and eliminates `par_join` thread-pool contention.
/// - Uses an exact 2-limb byte LUT (`16` table lookups instead of `128` multiplies) for `limb_bits == 4`.
/// - Zero `q32_from_i64` inside the inner loop (exact signed `i128` accumulation reduced once per `(t, b)`!).
#[allow(clippy::too_many_arguments)]
fn eval_limb_and_bin1_4base_lifts_at_k0(
    r_q64: &[Q64Ext],
    rho4: &[Vec<u32>; ULTRA_LIFTS],
    bin1_0: &Bin1Proj256,
    eta4_0: &[[u32; BIN1_OUT]; ULTRA_LIFTS],
    betas_k0: &[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS],
    eq_slot: &[Q32Ext8; R64_SLOTS],
    eq_active: &[Q32Ext8],
    limb_bits: u32,
    limbs_per_coord: usize,
    ntt: &PartialNtt64Q32,
) -> Q32Ext8 {
    let n_polys = eq_active.len();
    let n_scalars = bin1_0.active_len;
    let lo_bits = 6usize; // 64 scalars = exactly 1 R_64 polynomial!!
    let eq64_lo = build_eq_table_q64_lsb(&r_q64[..lo_bits]);
    let eq64_hi = build_eq_table_q64_lsb(&r_q64[lo_bits..]);
    debug_assert_eq!(eq64_hi.len(), n_polys);

    // Precompute `t_tbl[b][t] = sum_s eq_slot[s] * betas_k0[b][s] * Psi_s((X^t)^adj)` ONCE!
    let mut t_tbl = [[Q32Ext8::ZERO; R64_D]; ULTRA_LIFTS];
    for t in 0..R64_D {
        let mut unit = [0u32; R64_D];
        if t == 0 {
            unit[0] = 1;
        } else {
            unit[R64_D - t] = Q32_P - 1;
        }
        let slots = ntt.r64_to_k0_slots(&unit);
        for b in 0..ULTRA_LIFTS {
            let mut acc = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                acc = acc.add(eq_slot[s].mul(betas_k0[b][s]).mul(slots[s]));
            }
            t_tbl[b][t] = acc;
        }
    }

    // Build Bin1 LUTs (`64 KiB` nibble LUT for <= 262K scalars, `512 KiB` byte LUT for 524K+)
    let (k0, k1) = bin1_0.stream_keys();
    let mut eta_t = [[0i64; 4]; BIN1_OUT];
    for i in 0..BIN1_OUT {
        eta_t[i] = [
            eta4_0[0][i] as i64,
            eta4_0[1][i] as i64,
            eta4_0[2][i] as i64,
            eta4_0[3][i] as i64,
        ];
    }
    let use_nibble = n_scalars <= 262_144;
    let nib_luts = if use_nibble {
        Bin1Proj256::build_eta_nibble_luts(&eta_t)
    } else {
        Vec::new()
    };
    let byte_luts = if !use_nibble {
        Bin1Proj256::build_eta_byte_luts_pub(&eta_t)
    } else {
        Vec::new()
    };

    // Transposed `rho_t[k][b]` for `limb_bits == 5`, and exact 2-limb byte LUTs for `limb_bits == 4`!
    let total_limbs = 2 * limbs_per_coord;
    let mut rho_t = [[0i64; ULTRA_LIFTS]; MAX_TOTAL_LIMBS];
    for k in 0..total_limbs {
        for b in 0..ULTRA_LIFTS {
            rho_t[k][b] = rho4[b][k] as i64;
        }
    }

    let mut carry_out = [0usize; 512];
    let (limb_lut_c0, limb_lut_c1) = if limb_bits == 4 {
        let mut c0_luts = vec![[[0i64; ULTRA_LIFTS]; 512]; 8];
        let mut c1_luts = vec![[[0i64; ULTRA_LIFTS]; 512]; 8];
        // Bytes 0..7 (unsigned byte + carry_in -> d_lo in [-8,7], d_hi in [-8,7], carry_out in {0,1})
        for idx in 0..512usize {
            let cin = (idx >> 8) as i64;
            let byte = (idx & 0xFF) as i64;
            let v = byte + cin;
            let d_lo = (v << 60) >> 60;
            let v1 = (v - d_lo) >> 4;
            let d_hi = (v1 << 60) >> 60;
            carry_out[idx] = ((v1 - d_hi) >> 4) as usize;
            for k in 0..7 {
                let r0_lo = rho_t[2 * k];
                let r0_hi = rho_t[2 * k + 1];
                let r1_lo = rho_t[16 + 2 * k];
                let r1_hi = rho_t[16 + 2 * k + 1];
                for b in 0..ULTRA_LIFTS {
                    c0_luts[k][idx][b] = r0_lo[b] * d_lo + r0_hi[b] * d_hi;
                    c1_luts[k][idx][b] = r1_lo[b] * d_lo + r1_hi[b] * d_hi;
                }
            }
            // Byte 7: signed top byte `((byte as u8) as i8 as i64) + cin` -> `d14 in [-8,7], d15 in [-8,8]`!
            let v_top = ((byte as u8) as i8 as i64) + cin;
            let d14 = (v_top << 60) >> 60;
            let d15 = (v_top - d14) >> 4;
            let r0_14 = rho_t[14];
            let r0_15 = rho_t[15];
            let r1_14 = rho_t[30];
            let r1_15 = rho_t[31];
            for b in 0..ULTRA_LIFTS {
                c0_luts[7][idx][b] = r0_14[b] * d14 + r0_15[b] * d15;
                c1_luts[7][idx][b] = r1_14[b] * d14 + r1_15[b] * d15;
            }
        }
        (c0_luts, c1_luts)
    } else {
        (Vec::new(), Vec::new())
    };

    #[inline(always)]
    fn eval_b4_lut(
        val_q64: u64,
        luts: &[[[i64; 4]; 512]],
        carry_out: &[usize; 512],
    ) -> [i64; 4] {
        let rem: i64 = if val_q64 <= Q64_P / 2 {
            val_q64 as i64
        } else {
            -((Q64_P - val_q64) as i64)
        };
        let u = rem as u64;
        let i0 = (u & 0xFF) as usize;
        let a0 = luts[0][i0];
        let c1 = carry_out[i0];
        let i1 = (c1 << 8) | (((u >> 8) & 0xFF) as usize);
        let a1 = luts[1][i1];
        let c2 = carry_out[i1];
        let i2 = (c2 << 8) | (((u >> 16) & 0xFF) as usize);
        let a2 = luts[2][i2];
        let c3 = carry_out[i2];
        let i3 = (c3 << 8) | (((u >> 24) & 0xFF) as usize);
        let a3 = luts[3][i3];
        let c4 = carry_out[i3];
        let i4 = (c4 << 8) | (((u >> 32) & 0xFF) as usize);
        let a4 = luts[4][i4];
        let c5 = carry_out[i4];
        let i5 = (c5 << 8) | (((u >> 40) & 0xFF) as usize);
        let a5 = luts[5][i5];
        let c6 = carry_out[i5];
        let i6 = (c6 << 8) | (((u >> 48) & 0xFF) as usize);
        let a6 = luts[6][i6];
        let c7 = carry_out[i6];
        let i7 = (c7 << 8) | ((u >> 56) as usize);
        let a7 = luts[7][i7];
        [
            (a0[0] + a1[0] + a2[0] + a3[0]) + (a4[0] + a5[0] + a6[0] + a7[0]),
            (a0[1] + a1[1] + a2[1] + a3[1]) + (a4[1] + a5[1] + a6[1] + a7[1]),
            (a0[2] + a1[2] + a2[2] + a3[2]) + (a4[2] + a5[2] + a6[2] + a7[2]),
            (a0[3] + a1[3] + a2[3] + a3[3]) + (a4[3] + a5[3] + a6[3] + a7[3]),
        ]
    }

    let eval_range = |p_lo: usize, p_hi: usize| -> Q32Ext8 {
        let mut poly_acc = [[[0i128; 8]; ULTRA_LIFTS]; R64_D];
        let mut dot_buf = [[0i64; 4]; 1024];
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        let mut p = p_lo;
        while p < p_hi {
            let batch_p = 16usize.min(p_hi - p);
            let start_sc = p * R64_D;
            let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
            if use_nibble {
                Bin1Proj256::eval_block_dots_nibble_l1(k0, k1, start_sc, len_sc, &nib_luts, &mut dot_buf);
            } else {
                Bin1Proj256::eval_block_dots_l1_pub(k0, k1, start_sc, len_sc, &byte_luts, &mut dot_buf);
            }
            for bp in 0..batch_p {
                let q64_h = eq64_hi[p + bp];
                let eqp = eq_active[p + bp];
                let e0 = eqp.c[0] as i128;
                let e1 = eqp.c[1] as i128;
                let e2 = eqp.c[2] as i128;
                let e3 = eqp.c[3] as i128;
                let e4 = eqp.c[4] as i128;
                let e5 = eqp.c[5] as i128;
                let e6 = eqp.c[6] as i128;
                let e7 = eqp.c[7] as i128;
                let off = bp * R64_D;
                for t in 0..R64_D {
                    let phi = q64_h.mul(eq64_lo[t]);
                    let b_dot = dot_buf[off + t];
                    let tot_v = if limb_bits == 4 {
                        let l0 = eval_b4_lut(phi.c0, &limb_lut_c0, &carry_out);
                        let l1 = eval_b4_lut(phi.c1, &limb_lut_c1, &carry_out);
                        [
                            b_dot[0] + l0[0] + l1[0],
                            b_dot[1] + l0[1] + l1[1],
                            b_dot[2] + l0[2] + l1[2],
                            b_dot[3] + l0[3] + l1[3],
                        ]
                    } else {
                        decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
                        decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
                        let mut acc_l = b_dot;
                        for a in 0..limbs_per_coord {
                            let v0 = d0[a];
                            let v1 = d1[a];
                            let r0 = rho_t[a];
                            let r1 = rho_t[limbs_per_coord + a];
                            acc_l[0] += r0[0] * v0 + r1[0] * v1;
                            acc_l[1] += r0[1] * v0 + r1[1] * v1;
                            acc_l[2] += r0[2] * v0 + r1[2] * v1;
                            acc_l[3] += r0[3] * v0 + r1[3] * v1;
                        }
                        acc_l
                    };
                    let acc_t = &mut poly_acc[t];
                    for b in 0..ULTRA_LIFTS {
                        let vb = tot_v[b] as i128;
                        let dst = &mut acc_t[b];
                        dst[0] += vb * e0;
                        dst[1] += vb * e1;
                        dst[2] += vb * e2;
                        dst[3] += vb * e3;
                        dst[4] += vb * e4;
                        dst[5] += vb * e5;
                        dst[6] += vb * e6;
                        dst[7] += vb * e7;
                    }
                }
            }
            p += batch_p;
        }
        let mut tot = Q32Ext8::ZERO;
        for t in 0..R64_D {
            for b in 0..ULTRA_LIFTS {
                let src = &poly_acc[t][b];
                let elem = Q32Ext8 {
                    c: std::array::from_fn(|l| q32_from_i128(src[l])),
                };
                tot = tot.add(t_tbl[b][t].mul(elem));
            }
        }
        tot
    };

    if n_polys >= 64 && num_threads() > 1 {
        let nt = num_threads().min(n_polys / 16).max(1);
        let blk = (n_polys + nt - 1) / nt;
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(n_polys);
            if lo < hi { eval_range(lo, hi) } else { Q32Ext8::ZERO }
        });
        let mut tot = Q32Ext8::ZERO;
        for p in parts {
            tot = tot.add(p);
        }
        tot
    } else {
        eval_range(0, n_polys)
    }
}

fn commit_ultra_stage_t(st: &UltraStageParams, w: &[i64]) -> (Q32SisNode, Vec<[i64; R64_D]>) {
    let row_scalars = st.n_i * R64_D;
    let t_nodes: Vec<Q32SisNode> = if st.r_i >= 4 && num_threads() > 1 {
        par_map_range(st.r_i, |row| {
            let lo = row * row_scalars;
            if lo >= w.len() {
                Q32SisNode::zero(st.k1)
            } else {
                let hi = (lo + row_scalars).min(w.len());
                st.a_mat.commit_i64(&w[lo..hi])
            }
        })
    } else {
        (0..st.r_i)
            .map(|row| {
                let lo = row * row_scalars;
                if lo >= w.len() {
                    Q32SisNode::zero(st.k1)
                } else {
                    let hi = (lo + row_scalars).min(w.len());
                    st.a_mat.commit_i64(&w[lo..hi])
                }
            })
            .collect()
    };

    let mut t_hat = vec![[0i64; R64_D]; st.t_polys];
    let mut b_buf = vec![0i64; st.t_polys * R64_D];
    let mut digs = [0i64; ULTRA_ELL_T];
    for row in 0..st.r_i {
        for k_row in 0..st.k1 {
            let poly = &t_nodes[row].polys[k_row];
            let mut d_polys = [[0i64; R64_D]; ULTRA_ELL_T];
            for c in 0..R64_D {
                gadget_decompose_q32_base(poly[c], ULTRA_BASE_T, ULTRA_ELL_T, &mut digs);
                for d in 0..ULTRA_ELL_T {
                    d_polys[d][c] = digs[d];
                }
            }
            for d in 0..ULTRA_ELL_T {
                let p_idx = (row * st.k1 + k_row) * ULTRA_ELL_T + d;
                t_hat[p_idx] = d_polys[d];
                b_buf[p_idx * R64_D..(p_idx + 1) * R64_D].copy_from_slice(&d_polys[d]);
            }
        }
    }
    let u_t = st.b_mat.commit_i64(&b_buf);
    (u_t, t_hat)
}

/// Compute `r_i` single base-ring polynomials $Z_j \in R_{64}$ (`Z_{j, s} = sum_{col=0}^{n_i-1} eq_col[col] * Psi_s(W[j, col])`)!
fn compute_stage_zs_r64(
    ntt: &PartialNtt64Q32,
    w: &[i64],
    n_i: usize,
    r_i: usize,
    r_col: &[Q32Ext8],
) -> Vec<[u32; R64_D]> {
    let eq_col = build_eq_table_q32_ext8_lsb(r_col);
    debug_assert!(eq_col.len() >= n_i);
    let row_scalars = n_i * R64_D;
    let calc_row = |row: usize| -> [u32; R64_D] {
        let mut acc = [Q32Ext8::ZERO; R64_SLOTS];
        let r_base = row * row_scalars;
        if r_base < w.len() {
            let max_j = ((w.len() - r_base + R64_D - 1) / R64_D).min(n_i);
            for j in 0..max_j {
                let mut coeff = [0u32; R64_D];
                let lo = r_base + j * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    coeff[t - lo] = q32_from_i64(w[t]);
                }
                let slots = ntt.r64_to_k0_slots(&coeff);
                let eqv = eq_col[j];
                for s in 0..R64_SLOTS {
                    acc[s] = acc[s].add(eqv.mul(slots[s]));
                }
            }
        }
        ntt.k0_slots_to_r64(&acc)
    };
    if r_i >= 4 && num_threads() > 1 {
        par_map_range(r_i, calc_row)
    } else {
        (0..r_i).map(calc_row).collect()
    }
}

fn fold_and_decompose_w_ultra(
    w: &[i64],
    n_i: usize,
    r_i: usize,
    b_w: i64,
    cs: &[Challenge64],
) -> Vec<i64> {
    debug_assert_eq!(cs.len(), r_i.saturating_sub(1));
    let row_scalars = n_i * R64_D;
    let mut out = vec![0i64; n_i * 2 * R64_D];
    let process_col = |j: usize, dst: &mut [i64]| {
        let mut folded = [0i64; R64_D];
        let lo0 = j * R64_D;
        if lo0 < w.len() {
            let hi0 = (lo0 + R64_D).min(w.len());
            folded[..hi0 - lo0].copy_from_slice(&w[lo0..hi0]);
        }
        for row in 1..r_i {
            let off = row * row_scalars + j * R64_D;
            if off < w.len() {
                let mut tmp = [0i64; R64_D];
                let hi = (off + R64_D).min(w.len());
                tmp[..hi - off].copy_from_slice(&w[off..hi]);
                cs[row - 1].mac_i64(&mut folded, &tmp);
            }
        }
        for c in 0..R64_D {
            let (d0, d1) = gadget_decompose_i64_2(folded[c], b_w);
            dst[c] = d0;
            dst[R64_D + c] = d1;
        }
    };
    if n_i >= 32 && num_threads() > 1 {
        par_for_chunks_mut(&mut out, 2 * R64_D, process_col);
    } else {
        for j in 0..n_i {
            process_col(j, &mut out[j * 2 * R64_D..(j + 1) * 2 * R64_D]);
        }
    }
    out
}

fn dot_u32_i64_mod_q32(eta: &[u32], y: &[i64]) -> u32 {
    let mut acc = 0i128;
    for (&e, &yi) in eta.iter().zip(y.iter()) {
        acc += (e as i128) * (yi as i128);
    }
    acc.rem_euclid(Q32_P as i128) as u32
}

#[allow(clippy::too_many_arguments)]
fn build_ultra_bridge_linear_grid(
    ntt: &PartialNtt64Q32,
    st: &UltraStageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext8],
    alpha_b: &[[Q32Ext8; R64_SLOTS]],
    alpha_a: &[[Q32Ext8; R64_SLOTS]],
    alpha_z: &[Q32Ext8; R64_SLOTS],
    v4_next: &[[u32; ULTRA_LIFTS]],
    betas_next: &[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS],
    gamma: Q32Ext8,
) -> Vec<Q32Ext8> {
    let total_slots = st.next_r_stride * st.next_n_stride * R64_SLOTS;
    let mut l_grid = vec![Q32Ext8::ZERO; total_slots];
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let log_n = st.in_n_stride.trailing_zeros() as usize;
    let log_r = st.in_r_stride.trailing_zeros() as usize;
    let r_slot_cur = &cur_r[..3];
    let r_col_cur = &cur_r[3..3 + log_n];
    let r_row_cur = &cur_r[3 + log_n..3 + log_n + log_r];
    let eq_slot_cur = build_eq_table_q32_ext8_lsb(r_slot_cur);
    let eq_col_cur = build_eq_table_q32_ext8_lsb(r_col_cur);
    let eq_row_cur = build_eq_table_q32_ext8_lsb(r_row_cur);

    let mut c_k0 = Vec::with_capacity(st.r_i);
    c_k0.push([Q32Ext8::ONE; R64_SLOTS]);
    for c in cs {
        c_k0.push(ntt.r64_to_k0_slots(&challenge64_to_q32_poly(c)));
    }

    let put = |l_grid: &mut [Q32Ext8], idx: usize, val: &[Q32Ext8; R64_SLOTS]| {
        let hc = (idx / st.next_n) * st.next_n_stride + (idx % st.next_n);
        let base = hc * R64_SLOTS;
        for s in 0..R64_SLOTS {
            l_grid[base + s] = l_grid[base + s].add(val[s]);
        }
    };

    // 1. Term B(t_hat) == u_cur (`idx in t_off .. t_off + t_polys`)
    let b_trans = st.b_mat.expand_transpose_k0(alpha_b);
    for (i, slot) in b_trans.iter().enumerate() {
        put(&mut l_grid, st.t_off + i, slot);
    }

    // 2a & 3a. w_hat (`idx in 0 .. 2*n_i`)
    let a_trans = st.a_mat.expand_transpose_k0(alpha_a);
    let bw_u32 = st.b_w as u32;
    for j in 0..st.n_i {
        let g2_eq = g2.mul(eq_col_cur[j]);
        for d in 0..2usize {
            let pw = if d == 0 { 1u32 } else { bw_u32 };
            let s_a = gamma.scale(pw);
            let s_z = g2_eq.scale(pw);
            let mut v = [Q32Ext8::ZERO; R64_SLOTS];
            for s in 0..R64_SLOTS {
                v[s] = a_trans[j][s].mul(s_a).add(alpha_z[s].mul(s_z));
            }
            put(&mut l_grid, j * 2 + d, &v);
        }
    }

    // 2b. -gamma * sum c_row * t_row (`idx in t_off .. t_off + t_polys`)
    let bt_u32 = ULTRA_BASE_T as u32;
    let mut bt_pows = [1u32; ULTRA_ELL_T];
    for d in 1..ULTRA_ELL_T {
        bt_pows[d] = q32_mul(bt_pows[d - 1], bt_u32);
    }
    let neg_g = gamma.neg();
    for row in 0..st.r_i {
        for k_row in 0..st.k1 {
            let mut prod = [Q32Ext8::ZERO; R64_SLOTS];
            for s in 0..R64_SLOTS {
                prod[s] = neg_g.mul(c_k0[row][s]).mul(alpha_a[k_row][s]);
            }
            for d in 0..ULTRA_ELL_T {
                let mut v = [Q32Ext8::ZERO; R64_SLOTS];
                for s in 0..R64_SLOTS {
                    v[s] = prod[s].scale(bt_pows[d]);
                }
                let p_idx = (row * st.k1 + k_row) * ULTRA_ELL_T + d;
                put(&mut l_grid, st.t_off + p_idx, &v);
            }
        }
    }

    // 3b & 4. z_hat (`idx in z_off .. z_off + z_polys`)
    let neg_g2 = g2.neg();
    for row in 0..st.r_i {
        let g3_er = g3.mul(eq_row_cur[row]);
        let mut base_z = [Q32Ext8::ZERO; R64_SLOTS];
        for s in 0..R64_SLOTS {
            let t3 = neg_g2.mul(c_k0[row][s]).mul(alpha_z[s]);
            let t4 = g3_er.mul(eq_slot_cur[s]);
            base_z[s] = t3.add(t4);
        }
        for d in 0..ULTRA_ELL_T {
            let mut v = [Q32Ext8::ZERO; R64_SLOTS];
            for s in 0..R64_SLOTS {
                v[s] = base_z[s].scale(bt_pows[d]);
            }
            put(&mut l_grid, st.z_off + row * ULTRA_ELL_T + d, &v);
        }
    }

    // 5. g4 * Bin1_next 4-base lifts
    let mut g4_betas = [[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS];
    for b in 0..ULTRA_LIFTS {
        for s in 0..R64_SLOTS {
            g4_betas[b][s] = g4.mul(betas_next[b][s]);
        }
    }
    add_4base_lifts_into_grid_k0(
        ntt,
        v4_next,
        &g4_betas,
        st.active_next,
        st.next_n,
        st.next_n_stride,
        &mut l_grid,
    );

    l_grid
}

#[allow(clippy::too_many_arguments)]
fn eval_ultra_bridge_linear_at(
    ntt: &PartialNtt64Q32,
    st: &UltraStageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext8],
    r_next: &[Q32Ext8],
    alpha_b: &[[Q32Ext8; R64_SLOTS]],
    alpha_a: &[[Q32Ext8; R64_SLOTS]],
    alpha_z: &[Q32Ext8; R64_SLOTS],
    bin1_next: &Bin1Proj256,
    eta4_next: &[[u32; BIN1_OUT]; ULTRA_LIFTS],
    betas_next: &[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS],
    gamma: Q32Ext8,
) -> Q32Ext8 {
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let r_slot_next = &r_next[..3];
    let r_poly_next = &r_next[3..];
    let eq_slot_v = build_eq_table_q32_ext8_lsb(r_slot_next);
    let eq_slot: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot_v[s]);
    let eq_active = build_eq_active_k0(r_poly_next, st.next_n, st.next_n_stride, st.active_next);

    let log_n = st.in_n_stride.trailing_zeros() as usize;
    let log_r = st.in_r_stride.trailing_zeros() as usize;
    let eq_slot_cur = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
    let eq_col_cur = build_eq_table_q32_ext8_lsb(&cur_r[3..3 + log_n]);
    let eq_row_cur = build_eq_table_q32_ext8_lsb(&cur_r[3 + log_n..3 + log_n + log_r]);

    let (term_b, term_rest, term_bin1) = par_join3(
        || {
            st.b_mat.eval_transpose_weights_k0(
                alpha_b,
                &eq_slot,
                &eq_active[st.t_off..st.t_off + st.t_polys],
            )
        },
        || {
            let mut sub = Q32Ext8::ZERO;
            // 2a & 3a. w_hat combined weights `w_eq[j] = eq_active[2*j] + b_w * eq_active[2*j + 1]`
            let bw_u32 = st.b_w as u32;
            let mut w_eq = Vec::with_capacity(st.n_i);
            let mut w_col_dot = Q32Ext8::ZERO;
            for j in 0..st.n_i {
                let wj = eq_active[2 * j].add(eq_active[2 * j + 1].scale(bw_u32));
                w_col_dot = w_col_dot.add(wj.mul(eq_col_cur[j]));
                w_eq.push(wj);
            }
            let a_val = st.a_mat.eval_transpose_weights_k0(alpha_a, &eq_slot, &w_eq);
            sub = sub.add(gamma.mul(a_val));

            let mut az_slot_dot = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                az_slot_dot = az_slot_dot.add(eq_slot[s].mul(alpha_z[s]));
            }
            sub = sub.add(g2.mul(w_col_dot).mul(az_slot_dot));

            let mut c_k0 = Vec::with_capacity(st.r_i);
            c_k0.push([Q32Ext8::ONE; R64_SLOTS]);
            for c in cs {
                c_k0.push(ntt.r64_to_k0_slots(&challenge64_to_q32_poly(c)));
            }
            let bt_u32 = ULTRA_BASE_T as u32;
            let mut bt_pows = [1u32; ULTRA_ELL_T];
            for d in 1..ULTRA_ELL_T {
                bt_pows[d] = q32_mul(bt_pows[d - 1], bt_u32);
            }

            // 2b. -gamma * sum c_row * t_row
            let mut t_sum = Q32Ext8::ZERO;
            for row in 0..st.r_i {
                for k_row in 0..st.k1 {
                    let base = st.t_off + (row * st.k1 + k_row) * ULTRA_ELL_T;
                    let mut wt = Q32Ext8::ZERO;
                    for d in 0..ULTRA_ELL_T {
                        wt = wt.add(eq_active[base + d].scale(bt_pows[d]));
                    }
                    let mut s_dot = Q32Ext8::ZERO;
                    for s in 0..R64_SLOTS {
                        s_dot = s_dot.add(eq_slot[s].mul(c_k0[row][s]).mul(alpha_a[k_row][s]));
                    }
                    t_sum = t_sum.add(wt.mul(s_dot));
                }
            }
            sub = sub.add(gamma.neg().mul(t_sum));

            // 3b & 4. z_hat
            let mut eq_slot_dot = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                eq_slot_dot = eq_slot_dot.add(eq_slot_cur[s].mul(eq_slot[s]));
            }
            let neg_g2 = g2.neg();
            for row in 0..st.r_i {
                let base = st.z_off + row * ULTRA_ELL_T;
                let mut wt = Q32Ext8::ZERO;
                for d in 0..ULTRA_ELL_T {
                    wt = wt.add(eq_active[base + d].scale(bt_pows[d]));
                }
                let mut s3 = Q32Ext8::ZERO;
                for s in 0..R64_SLOTS {
                    s3 = s3.add(eq_slot[s].mul(c_k0[row][s]).mul(alpha_z[s]));
                }
                let t3 = neg_g2.mul(s3);
                let t4 = g3.mul(eq_row_cur[row]).mul(eq_slot_dot);
                sub = sub.add(wt.mul(t3.add(t4)));
            }
            sub
        },
        || {
            let mut g4_betas = [[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS];
            for b in 0..ULTRA_LIFTS {
                for s in 0..R64_SLOTS {
                    g4_betas[b][s] = g4.mul(betas_next[b][s]);
                }
            }
            bin1_next.eval_4base_lifts_at_k0(eta4_next, &g4_betas, &eq_slot, &eq_active, ntt)
        },
    );

    term_b.add(term_rest).add(term_bin1)
}

// =============================================================================
// 5. Prover & Verifier Entry Points
// =============================================================================

pub fn precommit_ultra_tail(
    params: &UltraTailParams,
    w0: &[i64],
    tr: &mut Transcript,
) -> (UltraPreCommit, Bin1Proj256) {
    debug_assert_eq!(w0.len(), params.n_scalars);
    let (u_init, stage0_t_hat) = commit_ultra_stage_t(&params.stages[0], w0);
    u_init.absorb_into(b"u32_u_init", tr);

    let (bin1_0, y_0) =
        Bin1Proj256::sample_and_apply_resampled(tr, b"u32_b0", w0, params.n_scalars, params.beta_0);
    tr.absorb_bytes(b"u32_n0", &bin1_0.nonce.to_le_bytes());
    absorb_kn_y(b"u32_y0", &y_0, tr);

    (
        UltraPreCommit {
            u_init,
            stage0_t_hat,
            y0_nonce: bin1_0.nonce,
            y_0,
        },
        bin1_0,
    )
}

pub fn verify_precommit_ultra_tail(
    params: &UltraTailParams,
    proof: &UltraTailProof,
    tr: &mut Transcript,
) -> Result<Bin1Proj256, VerifyError> {
    if proof.u_init.kappa() != params.stages[0].k2 {
        return Err(VerifyError::CommitmentMismatch("ultra: u_init rank mismatch"));
    }
    if proof.y_0.len() != BIN1_OUT {
        return Err(VerifyError::CommitmentMismatch("ultra: y_0 length mismatch"));
    }
    proof.u_init.absorb_into(b"u32_u_init", tr);
    let seed0 = tr.challenge_seed(b"u32_b0");
    let bin1_0 = Bin1Proj256::from_seed_and_nonce(seed0, proof.y0_nonce, params.n_scalars);
    tr.absorb_bytes(b"u32_n0", &proof.y0_nonce.to_le_bytes());
    absorb_kn_y(b"u32_y0", &proof.y_0, tr);
    let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(params.beta_0.saturating_mul(params.beta_0));
    if l2_norm_sq_i64(&proof.y_0) > max_sq {
        return Err(VerifyError::CommitmentMismatch("ultra: y_0 Bin1 norm bound exceeded"));
    }
    Ok(bin1_0)
}

pub fn prove_ultra_tail(
    params: &UltraTailParams,
    pre: UltraPreCommit,
    bin1_0: &Bin1Proj256,
    w0: &[i64],
    r_q64: &[Q64Ext],
    tr: &mut Transcript,
) -> UltraTailProof {
    let ntt = &params.ntt;
    let total_limbs = 2 * params.limbs_per_coord;
    let (eq_q64, limb_dots) =
        compute_limb_dots(r_q64, w0, params.limb_bits, params.limbs_per_coord);
    absorb_kn_y(b"u32_limbs", &limb_dots, tr);

    let rho4 = challenge_base_u32_matrix(tr, b"u32_rho4", total_limbs);
    let eta4_vec = challenge_base_u32_matrix(tr, b"u32_eta4_0", BIN1_OUT);
    let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
        std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));

    // Build combined base-field `v4[x][b] = sum_k rho4[b][k] * limb_k(phi[x]) + (J_0^T eta4_0[b])[x]`
    let mut v4_0 = bin1_0.transpose_4base_q32(&eta4_0);
    let mut rho_i64 = [[0i64; MAX_TOTAL_LIMBS]; ULTRA_LIFTS];
    for b in 0..ULTRA_LIFTS {
        for k in 0..total_limbs {
            rho_i64[b][k] = rho4[b][k] as i64;
        }
    }
    let limb_bits = params.limb_bits;
    let lpc = params.limbs_per_coord;
    let add_limb_chunk = |base: usize, slice: &mut [[u32; ULTRA_LIFTS]]| {
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for (j, slot) in slice.iter_mut().enumerate() {
            let phi = eq_q64[base + j];
            decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
            decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
            for b in 0..ULTRA_LIFTS {
                let mut sum_v = 0i64;
                let rb = &rho_i64[b];
                for a in 0..lpc {
                    sum_v += rb[a] * d0[a] + rb[lpc + a] * d1[a];
                }
                slot[b] = q32_add(slot[b], q32_from_i64(sum_v));
            }
        }
    };
    if params.n_scalars >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = (params.n_scalars + nt - 1) / nt;
        par_for_chunks_mut(&mut v4_0, blk, |tid, sl| add_limb_chunk(tid * blk, sl));
    } else {
        add_limb_chunk(0, &mut v4_0);
    }

    let (limb_lifts_hi, _) = compute_4base_lifts_from_v4(ntt, &v4_0, w0, params.in_polys_r64);
    absorb_lifts_hi(b"u32_pl0", &limb_lifts_hi, tr);
    let betas0_v = challenge_k0_polys(tr, b"u32_bet0", ULTRA_LIFTS);
    let betas0: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);

    let st0 = &params.stages[0];
    let w0_grid = witness_to_grid_k0(
        ntt,
        w0,
        params.in_polys_r64,
        st0.n_i,
        st0.in_n_stride,
        st0.in_r_stride,
    );
    let mut l0_grid = vec![Q32Ext8::ZERO; st0.in_r_stride * st0.in_n_stride * R64_SLOTS];
    add_4base_lifts_into_grid_k0(
        ntt,
        &v4_0,
        &betas0,
        params.in_polys_r64,
        st0.n_i,
        st0.in_n_stride,
        &mut l0_grid,
    );
    let (limb_sc, mut cur_r) = prove_deg2_k0(w0_grid, l0_grid, tr, b"u32_lsc");

    // 2. Ultra 8-slot Ring-CRT stages
    let mut cur_w = w0.to_vec();
    let mut cur_t_hat = pre.stage0_t_hat;
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (idx, st) in params.stages.iter().enumerate() {
        let log_n = st.in_n_stride.trailing_zeros() as usize;
        let r_col = &cur_r[3..3 + log_n];
        let zs = compute_stage_zs_r64(ntt, &cur_w, st.n_i, st.r_i, r_col);
        let cs = Challenge64::sample_vec(tr, b"u32_fc", st.r_i.saturating_sub(1));
        let w_hat = fold_and_decompose_w_ultra(&cur_w, st.n_i, st.r_i, st.b_w, &cs);

        let mut s_next = vec![0i64; st.active_next * R64_D];
        s_next[..st.n_i * 2 * R64_D].copy_from_slice(&w_hat);
        for p in 0..st.t_polys {
            let dst = (st.t_off + p) * R64_D;
            s_next[dst..dst + R64_D].copy_from_slice(&cur_t_hat[p]);
        }
        let mut digs = [0i64; ULTRA_ELL_T];
        for row in 0..st.r_i {
            for c in 0..R64_D {
                gadget_decompose_q32_base(zs[row][c], ULTRA_BASE_T, ULTRA_ELL_T, &mut digs);
                for d in 0..ULTRA_ELL_T {
                    let dst = (st.z_off + row * ULTRA_ELL_T + d) * R64_D + c;
                    s_next[dst] = digs[d];
                }
            }
        }

        let (u_next, next_t_hat) = if idx + 1 < params.stages.len() {
            commit_ultra_stage_t(&params.stages[idx + 1], &s_next)
        } else {
            // Commit to `leaf_arity` rows of `leaf_polys` each via `leaf_a` and combine into `leaf_root`!
            let row_sc = params.leaf_polys * R64_D;
            let row_nodes: Vec<Q32SisNode> = (0..params.leaf_arity)
                .map(|j| {
                    let lo = j * row_sc;
                    let hi = (lo + row_sc).min(s_next.len());
                    if lo >= s_next.len() {
                        Q32SisNode::zero(params.leaf_kappa)
                    } else {
                        params.leaf_a.commit_i64(&s_next[lo..hi])
                    }
                })
                .collect();
            (params.leaf_root.combine(&row_nodes), Vec::new())
        };
        u_next.absorb_into(b"u32_un", tr);

        let bin1_len = st.active_next * R64_D;
        let (bin1_next, y_next) =
            Bin1Proj256::sample_and_apply_resampled(tr, b"u32_bn", &s_next, bin1_len, st.beta_next);
        tr.absorb_bytes(b"u32_nn", &bin1_next.nonce.to_le_bytes());
        absorb_kn_y(b"u32_yn", &y_next, tr);

        let eta4_v = challenge_base_u32_matrix(tr, b"u32_eta4_n", BIN1_OUT);
        let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));
        let v4_next = bin1_next.transpose_4base_q32(&eta4_next);
        let (lifts_hi, _) = compute_4base_lifts_from_v4(ntt, &v4_next, &s_next, st.active_next);
        absorb_lifts_hi(b"u32_pln", &lifts_hi, tr);

        let betas_v = challenge_k0_polys(tr, b"u32_betn", ULTRA_LIFTS);
        let betas_next: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
        let alpha_b = challenge_k0_polys(tr, b"u32_ab", st.k2);
        let alpha_a = challenge_k0_polys(tr, b"u32_aa", st.k1);
        let alpha_z = challenge_k0_polys(tr, b"u32_az", 1)[0];
        let gamma = challenge_q32_ext8(tr, b"u32_gam");

        let w_grid = witness_to_grid_k0(
            ntt,
            &s_next,
            st.active_next,
            st.next_n,
            st.next_n_stride,
            st.next_r_stride,
        );
        let l_grid = build_ultra_bridge_linear_grid(
            ntt,
            st,
            &cs,
            &cur_r,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &v4_next,
            &betas_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_k0(w_grid, l_grid, tr, b"u32_sc");

        cur_r = r_next;
        cur_w = s_next;
        cur_t_hat = next_t_hat;
        stage_proofs.push(UltraStageProof {
            u_next,
            y_nonce: bin1_next.nonce,
            y_next,
            lifts_hi,
            bridge_sc,
        });
    }

    // 3. Final Arbitrary-Arity 1-Tier Leaf (`leaf_arity` rows × `leaf_polys` polys, 1 poly/row for Z_j!)
    let ar = params.leaf_arity;
    let lp = params.leaf_polys;
    let row_sc = lp * R64_D;
    let leaf_chunk_nodes: Vec<Q32SisNode> = (0..ar.saturating_sub(1))
        .map(|j| {
            let lo = j * row_sc;
            let hi = (lo + row_sc).min(cur_w.len());
            if lo >= cur_w.len() {
                Q32SisNode::zero(params.leaf_kappa)
            } else {
                params.leaf_a.commit_i64(&cur_w[lo..hi])
            }
        })
        .collect();
    for u in &leaf_chunk_nodes {
        u.absorb_into(b"u32_lu", tr);
    }

    let log_lp = params.leaf_n_stride.trailing_zeros() as usize;
    let r_col = &cur_r[3..3 + log_lp];
    let leaf_chunk_zs = compute_stage_zs_r64(ntt, &cur_w, lp, ar, r_col);
    absorb_r64_polys(b"u32_lz", &leaf_chunk_zs, tr);

    let cs_leaf = Challenge64::sample_vec(tr, b"u32_lc", ar.saturating_sub(1));
    let mut leaf = vec![0i64; row_sc];
    let first_hi = row_sc.min(cur_w.len());
    leaf[..first_hi].copy_from_slice(&cur_w[..first_hi]);
    if ar > 1 {
        par_for_chunks_mut(&mut leaf, R64_D, |rho, dst_slice| {
            let mut dst = [0i64; R64_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R64_D;
            for j in 1..ar {
                let lo = j * row_sc + row_off;
                if lo < cur_w.len() {
                    let mut tmp = [0i64; R64_D];
                    let hi = (lo + R64_D).min(cur_w.len());
                    tmp[..hi - lo].copy_from_slice(&cur_w[lo..hi]);
                    cs_leaf[j - 1].mac_i64(&mut dst, &tmp);
                }
            }
            dst_slice.copy_from_slice(&dst);
        });
    }

    UltraTailProof {
        u_init: pre.u_init,
        y0_nonce: pre.y0_nonce,
        y_0: pre.y_0,
        limb_dots,
        limb_lifts_hi,
        limb_sc,
        stages: stage_proofs,
        leaf_chunk_nodes,
        leaf_chunk_zs,
        leaf,
    }
}

pub fn verify_ultra_tail(
    params: &UltraTailParams,
    bin1_0: &Bin1Proj256,
    r_q64: &[Q64Ext],
    claim_q64: Q64Ext,
    proof: &UltraTailProof,
    tr: &mut Transcript,
) -> Result<(), VerifyError> {
    let ntt = &params.ntt;
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("ultra: stage count mismatch"));
    }
    if proof.leaf_chunk_nodes.len() != params.leaf_arity.saturating_sub(1)
        || proof.leaf_chunk_zs.len() != params.leaf_arity
    {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf chunk count mismatch"));
    }
    if proof.leaf.len() != params.leaf_polys * R64_D {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf length mismatch"));
    }

    // 1. Verify Exact Limb Bridge + 4-Base Lifts + K_0 Sumcheck
    let total_limbs = 2 * params.limbs_per_coord;
    if proof.limb_dots.len() != total_limbs {
        return Err(VerifyError::CommitmentMismatch("ultra: limb dot count mismatch"));
    }
    for &s in &proof.limb_dots {
        if (s.unsigned_abs() as u128) > params.max_limb_dot {
            return Err(VerifyError::CommitmentMismatch("ultra: limb dot exceeds no-wrap bound"));
        }
    }
    if !verify_limb_recombination_q64(
        &proof.limb_dots,
        claim_q64,
        params.limb_bits,
        params.limbs_per_coord,
    ) {
        return Err(VerifyError::CommitmentMismatch("ultra: limb recombination mod q64 failed"));
    }
    absorb_kn_y(b"u32_limbs", &proof.limb_dots, tr);

    let rho4 = challenge_base_u32_matrix(tr, b"u32_rho4", total_limbs);
    let eta4_vec = challenge_base_u32_matrix(tr, b"u32_eta4_0", BIN1_OUT);
    let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
        std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));

    absorb_lifts_hi(b"u32_pl0", &proof.limb_lifts_hi, tr);
    let betas0_v = challenge_k0_polys(tr, b"u32_bet0", ULTRA_LIFTS);
    let betas0: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);

    let mut rhs0 = Q32Ext8::ZERO;
    for b in 0..ULTRA_LIFTS {
        let ct = q32_add(
            dot_u32_i64_mod_q32(&rho4[b], &proof.limb_dots),
            dot_u32_i64_mod_q32(&eta4_0[b], &proof.y_0),
        );
        let mut p_poly = [0u32; R64_D];
        p_poly[0] = ct;
        p_poly[1..R64_D].copy_from_slice(&proof.limb_lifts_hi[b]);
        let p_slots = ntt.r64_to_k0_slots(&p_poly);
        for s in 0..R64_SLOTS {
            rhs0 = rhs0.add(betas0[b][s].mul(p_slots[s]));
        }
    }

    let st0 = &params.stages[0];
    let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
    let (mut cur_r, mut cur_claim, final_b0) =
        verify_deg2_k0(rhs0, mu0, &proof.limb_sc, tr, b"u32_lsc")
            .map_err(VerifyError::SumcheckFailed)?;

    let eq_slot0_v = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
    let eq_slot0: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot0_v[s]);
    let eq_act0 = build_eq_active_k0(&cur_r[3..], st0.n_i, st0.in_n_stride, params.in_polys_r64);
    let expected_b0 = eval_limb_and_bin1_4base_lifts_at_k0(
        r_q64,
        &rho4,
        bin1_0,
        &eta4_0,
        &betas0,
        &eq_slot0,
        &eq_act0,
        params.limb_bits,
        params.limbs_per_coord,
        ntt,
    );
    if final_b0 != expected_b0 {
        return Err(VerifyError::CommitmentMismatch("ultra: limb sumcheck final_b mismatch"));
    }

    // 2. Verify Ultra 8-Slot Ring-CRT Stages
    let mut cur_u = proof.u_init.clone();
    for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let next_kappa = if idx + 1 < params.stages.len() {
            params.stages[idx + 1].k2
        } else {
            params.leaf_kappa
        };
        if st_proof.u_next.kappa() != next_kappa {
            return Err(VerifyError::CommitmentMismatch("ultra: u_next rank mismatch"));
        }
        if st_proof.y_next.len() != BIN1_OUT {
            return Err(VerifyError::CommitmentMismatch("ultra: y_next length mismatch"));
        }
        let cs = Challenge64::sample_vec(tr, b"u32_fc", st.r_i.saturating_sub(1));
        st_proof.u_next.absorb_into(b"u32_un", tr);

        let bin1_len = st.active_next * R64_D;
        let seed_n = tr.challenge_seed(b"u32_bn");
        let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
        tr.absorb_bytes(b"u32_nn", &st_proof.y_nonce.to_le_bytes());
        absorb_kn_y(b"u32_yn", &st_proof.y_next, tr);
        let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(st.beta_next.saturating_mul(st.beta_next));
        if l2_norm_sq_i64(&st_proof.y_next) > max_sq {
            return Err(VerifyError::CommitmentMismatch("ultra: stage Bin1 norm bound exceeded"));
        }

        let eta4_v = challenge_base_u32_matrix(tr, b"u32_eta4_n", BIN1_OUT);
        let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));
        absorb_lifts_hi(b"u32_pln", &st_proof.lifts_hi, tr);

        let betas_v = challenge_k0_polys(tr, b"u32_betn", ULTRA_LIFTS);
        let betas_next: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
        let alpha_b = challenge_k0_polys(tr, b"u32_ab", st.k2);
        let alpha_a = challenge_k0_polys(tr, b"u32_aa", st.k1);
        let alpha_z = challenge_k0_polys(tr, b"u32_az", 1)[0];
        let gamma = challenge_q32_ext8(tr, b"u32_gam");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);

        // Compute `rhs = <alpha_b, Psi(cur_u)> + g3 * cur_claim + g4 * sum_b <betas_next[b], Psi(P_b)>`
        let mut rhs = g3.mul(cur_claim);
        for row in 0..st.k2 {
            let u_slots = ntt.r64_to_k0_slots(&cur_u.polys[row]);
            for s in 0..R64_SLOTS {
                rhs = rhs.add(alpha_b[row][s].mul(u_slots[s]));
            }
        }
        let mut lift_sum = Q32Ext8::ZERO;
        for b in 0..ULTRA_LIFTS {
            let ct = dot_u32_i64_mod_q32(&eta4_next[b], &st_proof.y_next);
            let mut p_poly = [0u32; R64_D];
            p_poly[0] = ct;
            p_poly[1..R64_D].copy_from_slice(&st_proof.lifts_hi[b]);
            let p_slots = ntt.r64_to_k0_slots(&p_poly);
            for s in 0..R64_SLOTS {
                lift_sum = lift_sum.add(betas_next[b][s].mul(p_slots[s]));
            }
        }
        rhs = rhs.add(g4.mul(lift_sum));

        let mu_next = 3 + ((st.next_r_stride * st.next_n_stride).trailing_zeros() as usize);
        let (r_next, final_a, final_b) =
            verify_deg2_k0(rhs, mu_next, &st_proof.bridge_sc, tr, b"u32_sc")
                .map_err(VerifyError::SumcheckFailed)?;
        let exp_b = eval_ultra_bridge_linear_at(
            ntt,
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            &alpha_a,
            &alpha_z,
            &bin1_next,
            &eta4_next,
            &betas_next,
            gamma,
        );
        if final_b != exp_b {
            return Err(VerifyError::CommitmentMismatch("ultra: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // 3. Verify Final Arbitrary-Arity 1-Tier Leaf
    let ar = params.leaf_arity;
    let lp = params.leaf_polys;
    for u in &proof.leaf_chunk_nodes {
        if u.kappa() != params.leaf_kappa {
            return Err(VerifyError::CommitmentMismatch("ultra: leaf chunk rank mismatch"));
        }
        u.absorb_into(b"u32_lu", tr);
    }
    let mut all_nodes = proof.leaf_chunk_nodes.clone();
    if ar == 1 {
        all_nodes.push(cur_u.clone());
    } else {
        all_nodes.push(params.leaf_root.recover_last(&cur_u, &proof.leaf_chunk_nodes));
    }

    absorb_r64_polys(b"u32_lz", &proof.leaf_chunk_zs, tr);

    let log_lp = params.leaf_n_stride.trailing_zeros() as usize;
    let log_ar = params.leaf_r_stride.trailing_zeros() as usize;
    let eq_slot = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
    let eq_row = build_eq_table_q32_ext8_lsb(&cur_r[3 + log_lp..3 + log_lp + log_ar]);
    let mut z_claim = Q32Ext8::ZERO;
    for j in 0..ar {
        let z_slots = ntt.r64_to_k0_slots(&proof.leaf_chunk_zs[j]);
        let mut z_at_slot = Q32Ext8::ZERO;
        for s in 0..R64_SLOTS {
            z_at_slot = z_at_slot.add(eq_slot[s].mul(z_slots[s]));
        }
        z_claim = z_claim.add(eq_row[j].mul(z_at_slot));
    }
    if z_claim != cur_claim {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf Z_j evaluation mismatch"));
    }

    let cs_leaf = Challenge64::sample_vec(tr, b"u32_lc", ar.saturating_sub(1));
    if l2_norm_sq_i64(&proof.leaf) > params.leaf_beta.saturating_mul(params.leaf_beta) {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf L2 norm exceeded"));
    }

    let mut expected_u = all_nodes[0].clone();
    for j in 1..ar {
        for row in 0..params.leaf_kappa {
            challenge64_mac_q32(&cs_leaf[j - 1], &mut expected_u.polys[row], &all_nodes[j].polys[row]);
        }
    }
    let mut expected_z = proof.leaf_chunk_zs[0];
    for j in 1..ar {
        challenge64_mac_q32(&cs_leaf[j - 1], &mut expected_z, &proof.leaf_chunk_zs[j]);
    }
    let r_col = &cur_r[3..3 + log_lp];
    let (got_u, got_zs) = par_join(
        || params.leaf_a.commit_i64(&proof.leaf),
        || compute_stage_zs_r64(ntt, &proof.leaf, lp, 1, r_col),
    );
    if got_u != expected_u {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf Ajtai opening mismatch"));
    }
    if got_zs[0] != expected_z {
        return Err(VerifyError::CommitmentMismatch("ultra: leaf folded evaluation mismatch"));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_ultra_tail_full_e2e_wire_and_tamper() {
        let seed = [0x28u8; 32];
        // Test 524,288 scalars = 8,192 deg-64 polys (exact M=2^26 2-stage handoff!)
        let n_scalars = 1usize << 19;
        let params = UltraTailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "UltraTail(Profile160, 524K sc): stages={}, leaf_ar={}, leaf_p={}, k_leaf={}, Core-SVP={:.1}b cl/{:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_polys,
            params.leaf_kappa,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..19)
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

        let mut tr_p = Transcript::new(b"test_ultra_e2e");
        let (pre, bin1_0) = precommit_ultra_tail(&params, &w0, &mut tr_p);
        let t_op = Instant::now();
        let proof = prove_ultra_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);
        let op_ms = t_op.elapsed().as_secs_f64() * 1e3;

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Ultra tail proof (524K sc): {:.2} KiB (u_init={:.1}K, y0={:.2}K, limb={:.2}K, st_u={:.1}K, st_y={:.2}K, st_l={:.1}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K) | op={:.1}ms",
            bytes.len() as f64 / 1024.0,
            bd.u_init_bytes as f64 / 1024.0,
            bd.y0_bytes as f64 / 1024.0,
            bd.limb_bridge_bytes as f64 / 1024.0,
            bd.stage_nodes_bytes as f64 / 1024.0,
            bd.stage_kn_bytes as f64 / 1024.0,
            bd.stage_lifts_bytes as f64 / 1024.0,
            bd.stage_sc_bytes as f64 / 1024.0,
            bd.leaf_nodes_bytes as f64 / 1024.0,
            bd.leaf_zs_bytes as f64 / 1024.0,
            bd.leaf_vec_bytes as f64 / 1024.0,
            op_ms,
        );

        let mut br = ByteReader::new(&bytes);
        let dec = UltraTailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let mut tr_v = Transcript::new(b"test_ultra_e2e");
        let bin1_0_v = verify_precommit_ultra_tail(&params, &dec, &mut tr_v).unwrap();
        let t_v = Instant::now();
        verify_ultra_tail(&params, &bin1_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();
        eprintln!("Ultra tail verify: {:.2} ms", t_v.elapsed().as_secs_f64() * 1e3);

        // Tamper claim -> must reject
        let mut tr_bad = Transcript::new(b"test_ultra_e2e");
        let bin1_bad = verify_precommit_ultra_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(
            verify_ultra_tail(&params, &bin1_bad, &r_q64, claim_q64.add(Q64Ext::ONE), &dec, &mut tr_bad)
                .is_err()
        );

        // Tamper leaf -> must reject
        let mut bad_proof = dec.clone();
        bad_proof.leaf[0] ^= 1;
        let mut tr_bad2 = Transcript::new(b"test_ultra_e2e");
        let bin1_bad2 = verify_precommit_ultra_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(verify_ultra_tail(&params, &bin1_bad2, &r_q64, claim_q64, &bad_proof, &mut tr_bad2).is_err());
    }

    #[test]
    #[ignore]
    fn profile_ultra_tail_verify() {
        let seed = [0x42u8; 32];
        let n_scalars = 524_288usize;
        let mu = 19usize;
        let params = UltraTailParams::setup(&seed, n_scalars, KestrelProfile::Profile160, 74.0);
        let mut prng = FastPrng::from_seed(&seed, 999);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 256) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq64 = build_eq_table_q64_lsb(&r_q64);
        let mut claim_q64 = Q64Ext::ZERO;
        for i in 0..n_scalars {
            claim_q64 = claim_q64.add(eq64[i].scale_i64(w0[i]));
        }
        let mut tr_p = Transcript::new(b"prof_ultra");
        let (pre, bin1_0) = precommit_ultra_tail(&params, &w0, &mut tr_p);
        let proof = prove_ultra_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);

        // Warmup
        let mut tr = Transcript::new(b"prof_ultra");
        let b0 = verify_precommit_ultra_tail(&params, &proof, &mut tr).unwrap();
        verify_ultra_tail(&params, &b0, &r_q64, claim_q64, &proof, &mut tr).unwrap();

        // Detailed timing
        let mut tr = Transcript::new(b"prof_ultra");
        let t0 = Instant::now();
        let bin1_0 = verify_precommit_ultra_tail(&params, &proof, &mut tr).unwrap();
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;

        let ntt = &params.ntt;
        let total_limbs = 2 * params.limbs_per_coord;
        absorb_kn_y(b"u32_limbs", &proof.limb_dots, &mut tr);
        let rho4 = challenge_base_u32_matrix(&mut tr, b"u32_rho4", total_limbs);
        let eta4_vec = challenge_base_u32_matrix(&mut tr, b"u32_eta4_0", BIN1_OUT);
        let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));
        absorb_lifts_hi(b"u32_pl0", &proof.limb_lifts_hi, &mut tr);
        let betas0_v = challenge_k0_polys(&mut tr, b"u32_bet0", ULTRA_LIFTS);
        let betas0: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);
        let mut rhs0 = Q32Ext8::ZERO;
        for b in 0..ULTRA_LIFTS {
            let ct = q32_add(
                dot_u32_i64_mod_q32(&rho4[b], &proof.limb_dots),
                dot_u32_i64_mod_q32(&eta4_0[b], &proof.y_0),
            );
            let mut p_poly = [0u32; R64_D];
            p_poly[0] = ct;
            p_poly[1..R64_D].copy_from_slice(&proof.limb_lifts_hi[b]);
            let p_slots = ntt.r64_to_k0_slots(&p_poly);
            for s in 0..R64_SLOTS {
                rhs0 = rhs0.add(betas0[b][s].mul(p_slots[s]));
            }
        }
        let st0 = &params.stages[0];
        let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
        let t_lsc = Instant::now();
        let (mut cur_r, mut cur_claim, _) =
            verify_deg2_k0(rhs0, mu0, &proof.limb_sc, &mut tr, b"u32_lsc").unwrap();
        let lsc_ms = t_lsc.elapsed().as_secs_f64() * 1e3;

        let t_eq0 = Instant::now();
        let eq_slot0_v = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
        let eq_slot0: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot0_v[s]);
        let eq_act0 = build_eq_active_k0(&cur_r[3..], st0.n_i, st0.in_n_stride, params.in_polys_r64);
        let eq0_ms = t_eq0.elapsed().as_secs_f64() * 1e3;

        let t_fused = Instant::now();
        let _vf = eval_limb_and_bin1_4base_lifts_at_k0(
            &r_q64,
            &rho4,
            &bin1_0,
            &eta4_0,
            &betas0,
            &eq_slot0,
            &eq_act0,
            params.limb_bits,
            params.limbs_per_coord,
            ntt,
        );
        let fused_ms = t_fused.elapsed().as_secs_f64() * 1e3;

        eprintln!(
            "pre={pre_ms:.2}ms lsc={lsc_ms:.2}ms eq0={eq0_ms:.2}ms fused(limb+bin1_0)={fused_ms:.2}ms"
        );

        let mut cur_u = proof.u_init.clone();
        for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
            let _cs = Challenge64::sample_vec(&mut tr, b"u32_fc", st.r_i.saturating_sub(1));
            st_proof.u_next.absorb_into(b"u32_un", &mut tr);
            let bin1_len = st.active_next * R64_D;
            let seed_n = tr.challenge_seed(b"u32_bn");
            let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
            tr.absorb_bytes(b"u32_nn", &st_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"u32_yn", &st_proof.y_next, &mut tr);
            let eta4_v = challenge_base_u32_matrix(&mut tr, b"u32_eta4_n", BIN1_OUT);
            let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
                std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));
            absorb_lifts_hi(b"u32_pln", &st_proof.lifts_hi, &mut tr);
            let betas_v = challenge_k0_polys(&mut tr, b"u32_betn", ULTRA_LIFTS);
            let betas_next: [[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
            let alpha_b = challenge_k0_polys(&mut tr, b"u32_ab", st.k2);
            let alpha_a = challenge_k0_polys(&mut tr, b"u32_aa", st.k1);
            let _alpha_z = challenge_k0_polys(&mut tr, b"u32_az", 1)[0];
            let gamma = challenge_q32_ext8(&mut tr, b"u32_gam");
            let g2 = gamma.mul(gamma);
            let g3 = g2.mul(gamma);
            let g4 = g3.mul(gamma);
            let mut rhs = g3.mul(cur_claim);
            for row in 0..st.k2 {
                let u_slots = ntt.r64_to_k0_slots(&cur_u.polys[row]);
                for s in 0..R64_SLOTS {
                    rhs = rhs.add(alpha_b[row][s].mul(u_slots[s]));
                }
            }
            let mut lift_sum = Q32Ext8::ZERO;
            for b in 0..ULTRA_LIFTS {
                let ct = dot_u32_i64_mod_q32(&eta4_next[b], &st_proof.y_next);
                let mut p_poly = [0u32; R64_D];
                p_poly[0] = ct;
                p_poly[1..R64_D].copy_from_slice(&st_proof.lifts_hi[b]);
                let p_slots = ntt.r64_to_k0_slots(&p_poly);
                for s in 0..R64_SLOTS {
                    lift_sum = lift_sum.add(betas_next[b][s].mul(p_slots[s]));
                }
            }
            rhs = rhs.add(g4.mul(lift_sum));
            let mu_next = 3 + ((st.next_r_stride * st.next_n_stride).trailing_zeros() as usize);
            let (r_next, final_a, _) =
                verify_deg2_k0(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"u32_sc").unwrap();

            let eq_slot_v = build_eq_table_q32_ext8_lsb(&r_next[..3]);
            let eq_slot: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot_v[s]);
            let eq_active = build_eq_active_k0(&r_next[3..], st.next_n, st.next_n_stride, st.active_next);

            let tb = Instant::now();
            let _ = st.b_mat.eval_transpose_weights_k0(
                &alpha_b,
                &eq_slot,
                &eq_active[st.t_off..st.t_off + st.t_polys],
            );
            let b_ms = tb.elapsed().as_secs_f64() * 1e3;

            let ta = Instant::now();
            let w_eq: Vec<Q32Ext8> = (0..st.n_i)
                .map(|j| eq_active[2 * j].add(eq_active[2 * j + 1].scale(st.b_w as u32)))
                .collect();
            let _ = st.a_mat.eval_transpose_weights_k0(&alpha_a, &eq_slot, &w_eq);
            let a_ms = ta.elapsed().as_secs_f64() * 1e3;

            let tbn = Instant::now();
            let _ = bin1_next.eval_4base_lifts_at_k0(&eta4_next, &betas_next, &eq_slot, &eq_active, ntt);
            let bn_ms = tbn.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "stage {idx} (r={} n={} t_p={} act_next={}): b_mat={b_ms:.2}ms a_mat={a_ms:.2}ms bin1={bn_ms:.2}ms",
                st.r_i, st.n_i, st.t_polys, st.active_next
            );
            cur_u = st_proof.u_next.clone();
            let _ = cur_r;
            cur_r = r_next;
            cur_claim = final_a;
        }
        let t_lf = Instant::now();
        let _ = params.leaf_a.commit_i64(&proof.leaf);
        eprintln!("leaf_commit={:.2}ms", t_lf.elapsed().as_secs_f64() * 1e3);
    }
}
