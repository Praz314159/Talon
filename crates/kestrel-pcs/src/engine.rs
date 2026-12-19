//! Core multi-stage KN-reset Kestrel PCS engine over $q = 2^{64} - 59$ and $R_q = \Z_q[Y]/(Y^{128} + 1)$.

use std::sync::Arc;

use talon_math::config::{par_for_chunks_mut, par_map_range};
use talon_math::field::goldilocks::{gl_add_nc, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, crt_p1_p2_to_q,
    eval_eq_q64_lsb, negacyclic_adjoint_poly_q, p2_add_nc, p2_from_i64, p2_mul_nc,
    prove_deg2_q64_small, q_add, q_canon, q_mul, q_sub, q_to_centered_i64,
    verify_deg2_q64, Challenge128, DualNegacyclicNtt128, Q64Ext, Q64ExtAcc, SumcheckProofDeg2Q64,
    Q64_P, R128_D, R128_LOG_D,
};
use talon_math::kn::flat::{
    absorb_kn_y, dot_eta_y, kn_y_wire_bytes, l2_norm_sq_i64, Kn32x32, KnProjection, KN_OUT,
};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::packed_signed_bytes;

use crate::error::VerifyError;

/// Balanced base-$2^8$ gadget decomposition parameters ($\ell_{\mathrm{g}} = 8$ digits cover all centered mod-$q$ values).
pub const KR_GADGET_BITS: u32 = 8;
pub const KR_GADGET_BASE: i64 = 1i64 << KR_GADGET_BITS; // 256
pub const KR_GADGET_HALF: i64 = 1i64 << (KR_GADGET_BITS - 1); // 128
pub const KR_ELL_G: usize = 8;
pub const KR_LOG_ELL_G: usize = 3;

/// Number of degree-128 polynomials per Tree-Ajtai leaf.
pub const KR_TREE_LEAF_POLYS: usize = 16;


/// Target leaf polynomial count for the 1-tier Tree-Ajtai tail.
pub const KR_TAIL_TARGET_LEAF_POLYS: usize = 64;

/// Security profile selecting the Module-SIS rank $\kappa \in \{4, 5, 6\}$ over $R_q = \Z_q[Y]/(Y^{128} + 1)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KestrelProfile {
    /// $\kappa = 4$ ($n_{\mathrm{SIS}} = 512$, `4.0 KiB`/node): ~122–138b PQ Core-SVP, ~80–86 KiB proofs.
    Profile128,
    /// $\kappa = 5$ ($n_{\mathrm{SIS}} = 640$, `5.0 KiB`/node): ~158–166b PQ Core-SVP, ~89–98 KiB proofs.
    Profile160,
    /// $\kappa = 6$ ($n_{\mathrm{SIS}} = 768$, `6.0 KiB`/node): ~200–211b PQ Core-SVP, ~98–116 KiB proofs.
    Profile192,
}

impl KestrelProfile {
    #[inline]
    pub const fn kappa(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 => 5,
            Self::Profile192 => 6,
        }
    }

    #[inline]
    pub const fn kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 | Self::Profile192 => 8,
        }
    }

    #[inline]
    pub const fn log_kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 2,
            Self::Profile160 | Self::Profile192 => 3,
        }
    }

    #[inline]
    pub const fn node_bytes(self) -> usize {
        self.kappa() * R128_D * 8
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Profile128 => "Profile128 (k=4, n_SIS=512)",
            Self::Profile160 => "Profile160 (k=5, n_SIS=640)",
            Self::Profile192 => "Profile192 (k=6, n_SIS=768)",
        }
    }
}

// =============================================================================
// 1. Gadget Decomposition & Helpers
// =============================================================================

/// Exact balanced base-$2^8$ decomposition of a residue `v in [0, q)`:
/// returns `d[0..8]` with `d[l] in [-128, 128]` such that `sum_{l=0}^7 256^l * d[l] == v (mod q)`.
#[inline(always)]
pub fn gadget_decompose_q64_b8(v: u64) -> [i64; KR_ELL_G] {
    let mut rem: i128 = q_to_centered_i64(v) as i128;
    let mut d = [0i64; KR_ELL_G];
    for l in 0..(KR_ELL_G - 1) {
        let q_div = (rem + KR_GADGET_HALF as i128).div_euclid(KR_GADGET_BASE as i128);
        let r = rem - q_div * (KR_GADGET_BASE as i128);
        d[l] = r as i64;
        rem = q_div;
    }
    d[KR_ELL_G - 1] = rem as i64;
    d
}

/// Balanced base-$2^8$ decomposition of a signed integer `v` into `ell` limbs (`1 <= ell <= 4`).
/// Guarantees `sum_{l=0}^{ell-1} 256^l * out[l] == v` over `Z`!
#[inline(always)]
pub fn decompose_i64_b8(v: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(ell >= 1 && out.len() >= ell);
    if ell == 1 {
        out[0] = v;
        return;
    }
    let mut rem = v as i128;
    for l in 0..(ell - 1) {
        let q_div = (rem + KR_GADGET_HALF as i128).div_euclid(KR_GADGET_BASE as i128);
        let r = rem - q_div * (KR_GADGET_BASE as i128);
        out[l] = r as i64;
        rem = q_div;
    }
    out[ell - 1] = rem as i64;
}

/// Powers `256^l` for `l = 0..8`.
const B8_POWS_U64: [u64; KR_ELL_G] = [
    1,
    1u64 << 8,
    1u64 << 16,
    1u64 << 24,
    1u64 << 32,
    1u64 << 40,
    1u64 << 48,
    1u64 << 56,
];

/// Evaluate `sum_{l=0}^{ell-1} eq(r_l, l) * 256^l` over `F_{q^2}`.
#[inline]
pub(crate) fn eval_gadget_weight_q64(r_l: &[Q64Ext], ell: usize) -> Q64Ext {
    if r_l.is_empty() {
        return Q64Ext::ONE;
    }
    let eq_l = build_eq_table_q64_lsb(r_l);
    let mut acc = Q64ExtAcc::ZERO;
    for l in 0..ell {
        acc.add_scaled_u64(eq_l[l], B8_POWS_U64[l]);
    }
    acc.finalize()
}

/// Evaluate `eq(r_high, idx)` where `r_high` is LSB-first bits of the block index `idx`.
#[inline]
pub(crate) fn eval_eq_bits_q64(r_high: &[Q64Ext], mut idx: usize) -> Q64Ext {
    let mut acc = Q64Ext::ONE;
    for &ri in r_high {
        let bit = idx & 1;
        idx >>= 1;
        acc = acc.mul(if bit == 1 { ri } else { Q64Ext::ONE.sub(ri) });
    }
    acc
}

/// Compute exact max absolute value `max_i |v[i]|`.
#[inline]
pub fn linf_norm_i64(v: &[i64]) -> u64 {
    let mut mx = 0u64;
    for &x in v {
        let a = x.unsigned_abs();
        if a > mx {
            mx = a;
        }
    }
    mx
}


// =============================================================================
// 2. Module-SIS Node & Tree-Ajtai Engine over `R_q = Z_q[Y]/(Y^128 + 1)`
// =============================================================================

/// Commitment node in `R_q^kappa` (`kappa * 128` elements of `F_q`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q64SisNode {
    pub polys: Vec<[u64; R128_D]>,
}

impl Q64SisNode {
    pub fn zero(kappa: usize) -> Self {
        Self {
            polys: vec![[0u64; R128_D]; kappa],
        }
    }

    pub fn kappa(&self) -> usize {
        self.polys.len()
    }

    pub fn wire_bytes(&self) -> usize {
        self.polys.len() * R128_D * 8
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let kappa = self.polys.len();
        debug_assert_eq!(kappa, rhs.polys.len());
        let mut out = Self::zero(kappa);
        for k in 0..kappa {
            for i in 0..R128_D {
                out.polys[k][i] = q_add(self.polys[k][i], rhs.polys[k][i]);
            }
        }
        out
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        let kappa = self.polys.len();
        debug_assert_eq!(kappa, rhs.polys.len());
        let mut out = Self::zero(kappa);
        for k in 0..kappa {
            for i in 0..R128_D {
                out.polys[k][i] = q_sub(self.polys[k][i], rhs.polys[k][i]);
            }
        }
        out
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        for poly in &self.polys {
            for &c in poly {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        tr.absorb_bytes(label, &buf);
    }

    /// Inner product `<alpha, self>` over `F_{q^2}` where `alpha` has length `kappa * 128`.
    pub fn dot_q64_ext(&self, alpha: &[Q64Ext]) -> Q64Ext {
        debug_assert_eq!(alpha.len(), self.polys.len() * R128_D);
        let mut acc = Q64ExtAcc::ZERO;
        for (k, poly) in self.polys.iter().enumerate() {
            let base = k * R128_D;
            for i in 0..R128_D {
                acc.add_scaled_u64(alpha[base + i], poly[i]);
            }
        }
        acc.finalize()
    }
}

/// Precomputed polynomial in `R_q` storing raw `F_q` coeffs plus forward and adjoint dual-prime NTTs.
#[derive(Clone)]
struct PrecompPolyQ64 {
    raw_q: [u64; R128_D],
    p1: [u64; R128_D],
    p2: [u64; R128_D],
    adj_p1: [u64; R128_D],
    adj_p2: [u64; R128_D],
}

impl PrecompPolyQ64 {
    fn from_poly(ntt: &DualNegacyclicNtt128, poly: &[u64; R128_D]) -> Self {
        let (p1, p2) = ntt.precompute_q(poly);
        let adj = negacyclic_adjoint_poly_q(poly);
        let (adj_p1, adj_p2) = ntt.precompute_q(&adj);
        Self {
            raw_q: *poly,
            p1,
            p2,
            adj_p1,
            adj_p2,
        }
    }
}

/// Tree-Ajtai linear commitment matrix over `R_q = Z_q[Y]/(Y^128 + 1)` with Lemma 2.5 $O(\log N)$ verifier MLE.
///
/// - Leaves hash `KR_TREE_LEAF_POLYS = 16` polynomials via `leaf_a[kappa][16]`.
/// - Internal level `lvl` (`0..depth`, bottom-up) combines `(left, right)` as:
///   `parent = m0[lvl] * left + right (mod q)` (right child has identity multiplier `I`, enabling
///   zero-cost right-child derivation in the 1-tier Tree-Ajtai tail!).
#[derive(Clone)]
pub struct Q64TreeAjtai {
    pub kappa: usize,
    pub n_polys: usize,
    pub depth: usize, // number of binary levels above leaves (`n_polys = KR_TREE_LEAF_POLYS * 2^depth` when n_polys >= 16)
    pub leaf_polys: usize, // min(n_polys, KR_TREE_LEAF_POLYS)
    pub ntt: Arc<DualNegacyclicNtt128>,
    /// Leaf matrix `leaf_a[k * leaf_polys + j]` (`kappa x leaf_polys`).
    leaf_a: Vec<PrecompPolyQ64>,
    /// Internal level matrices `m0[lvl][r * kappa + c]` (`depth` levels of `kappa x kappa`).
    m0: Vec<Vec<PrecompPolyQ64>>,
}

impl Q64TreeAjtai {
    pub fn setup(
        ntt: Arc<DualNegacyclicNtt128>,
        seed: &[u8; 32],
        domain: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys.is_power_of_two() && n_polys >= 1);
        let leaf_polys = n_polys.min(KR_TREE_LEAF_POLYS);
        let n_leaves = n_polys / leaf_polys;
        let depth = n_leaves.trailing_zeros() as usize;

        let mut prng = FastPrng::from_seed(seed, domain);
        let lim = u64::MAX - (u64::MAX % Q64_P);
        let mut sample_poly = || -> [u64; R128_D] {
            let mut p = [0u64; R128_D];
            for i in 0..R128_D {
                p[i] = loop {
                    let r = prng.next_u64();
                    if r < lim {
                        break r % Q64_P;
                    }
                };
            }
            p
        };

        let mut leaf_a = Vec::with_capacity(kappa * leaf_polys);
        for _ in 0..(kappa * leaf_polys) {
            let poly = sample_poly();
            leaf_a.push(PrecompPolyQ64::from_poly(&ntt, &poly));
        }

        let mut m0 = Vec::with_capacity(depth);
        for _ in 0..depth {
            let mut mat = Vec::with_capacity(kappa * kappa);
            for _ in 0..(kappa * kappa) {
                let poly = sample_poly();
                mat.push(PrecompPolyQ64::from_poly(&ntt, &poly));
            }
            m0.push(mat);
        }

        Self {
            kappa,
            n_polys,
            depth,
            leaf_polys,
            ntt,
            leaf_a,
            m0,
        }
    }

    /// Return a sub-tree handle sharing the exact bottom `sub_depth` levels of `self`!
    /// Used in the 1-tier Tree-Ajtai tail where every chunk at level `sub_depth` uses the same sub-matrix.
    pub fn subtree(&self, sub_n_polys: usize) -> Self {
        assert!(sub_n_polys.is_power_of_two() && sub_n_polys <= self.n_polys && sub_n_polys >= self.leaf_polys);
        let sub_depth = (sub_n_polys / self.leaf_polys).trailing_zeros() as usize;
        Self {
            kappa: self.kappa,
            n_polys: sub_n_polys,
            depth: sub_depth,
            leaf_polys: self.leaf_polys,
            ntt: Arc::clone(&self.ntt),
            leaf_a: self.leaf_a.clone(),
            m0: self.m0[..sub_depth].to_vec(),
        }
    }

    /// Apply `m0[lvl] * x (mod q)` on a `Q64SisNode`.
    pub fn apply_m0_node(&self, lvl: usize, x: &Q64SisNode) -> Q64SisNode {
        let kappa = self.kappa;
        let mat = &self.m0[lvl];
        let mut out = Q64SisNode::zero(kappa);
        // Pre-split `x` once into 32-bit limbs' NTTs so each input poly is NTT'd once instead of `kappa` times!
        let mut xl1 = vec![[0u64; R128_D]; kappa];
        let mut xl2 = vec![[0u64; R128_D]; kappa];
        let mut xh1 = vec![[0u64; R128_D]; kappa];
        let mut xh2 = vec![[0u64; R128_D]; kappa];
        for c in 0..kappa {
            for i in 0..R128_D {
                let v = q_canon(x.polys[c][i]);
                let lo = v & 0xFFFF_FFFF;
                let hi = v >> 32;
                xl1[c][i] = lo;
                xl2[c][i] = lo;
                xh1[c][i] = hi;
                xh2[c][i] = hi;
            }
            self.ntt.forward_p1(&mut xl1[c]);
            self.ntt.forward_p2(&mut xl2[c]);
            self.ntt.forward_p1(&mut xh1[c]);
            self.ntt.forward_p2(&mut xh2[c]);
        }
        let shift32 = 1u64 << 32;
        for r in 0..kappa {
            let mut al1 = [0u64; R128_D];
            let mut al2 = [0u64; R128_D];
            let mut ah1 = [0u64; R128_D];
            let mut ah2 = [0u64; R128_D];
            for c in 0..kappa {
                let m = &mat[r * kappa + c];
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut al1, &m.p1, &xl1[c]);
                        talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut al2, &m.p2, &xl2[c]);
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut ah1, &m.p1, &xh1[c]);
                        talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut ah2, &m.p2, &xh2[c]);
                    }
                    continue;
                }
                for s in 0..R128_D {
                    al1[s] = gl_add_nc(al1[s], gl_mul_nc(m.p1[s], xl1[c][s]));
                    al2[s] = p2_add_nc(al2[s], p2_mul_nc(m.p2[s], xl2[c][s]));
                    ah1[s] = gl_add_nc(ah1[s], gl_mul_nc(m.p1[s], xh1[c][s]));
                    ah2[s] = p2_add_nc(ah2[s], p2_mul_nc(m.p2[s], xh2[c][s]));
                }
            }
            self.ntt.inverse_p1(&mut al1);
            self.ntt.inverse_p2(&mut al2);
            self.ntt.inverse_p1(&mut ah1);
            self.ntt.inverse_p2(&mut ah2);
            for i in 0..R128_D {
                let lo_q = crt_p1_p2_to_q(al1[i], al2[i]);
                let hi_q = crt_p1_p2_to_q(ah1[i], ah2[i]);
                out.polys[r][i] = q_add(lo_q, q_mul(hi_q, shift32));
            }
        }
        out
    }

    /// Combine two child nodes at internal level `lvl`: `m0[lvl] * left + right (mod q)`.
    #[inline]
    pub fn combine_nodes(&self, lvl: usize, left: &Q64SisNode, right: &Q64SisNode) -> Q64SisNode {
        self.apply_m0_node(lvl, left).add(right)
    }

    /// Commit a single leaf chunk (`leaf_polys * 128` small `i64` scalars with `|x| < 2^45`).
    pub fn commit_leaf_i64(&self, leaf: &[i64]) -> Q64SisNode {
        let lp = self.leaf_polys;
        let kappa = self.kappa;
        debug_assert_eq!(leaf.len(), lp * R128_D);
        // Fast zero-check + NTT of nonzero polynomials only
        let mut active = [false; KR_TREE_LEAF_POLYS];
        let mut x1 = [[0u64; R128_D]; KR_TREE_LEAF_POLYS];
        let mut x2 = [[0u64; R128_D]; KR_TREE_LEAF_POLYS];
        let mut any = false;
        for j in 0..lp {
            let sl = &leaf[j * R128_D..(j + 1) * R128_D];
            let mut or_bits = 0i64;
            for &v in sl {
                or_bits |= v;
            }
            if or_bits == 0 {
                continue;
            }
            active[j] = true;
            any = true;
            for i in 0..R128_D {
                let v = sl[i];
                x1[j][i] = gl_from_i64(v);
                x2[j][i] = p2_from_i64(v);
            }
            self.ntt.forward_p1(&mut x1[j]);
            self.ntt.forward_p2(&mut x2[j]);
        }
        if !any {
            return Q64SisNode::zero(kappa);
        }
        let mut out = Q64SisNode::zero(kappa);
        for k in 0..kappa {
            let mut a1 = [0u64; R128_D];
            let mut a2 = [0u64; R128_D];
            let row_off = k * lp;
            for j in 0..lp {
                if !active[j] {
                    continue;
                }
                let a = &self.leaf_a[row_off + j];
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut a1, &a.p1, &x1[j]);
                        talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut a2, &a.p2, &x2[j]);
                    }
                    continue;
                }
                for s in 0..R128_D {
                    a1[s] = gl_add_nc(a1[s], gl_mul_nc(a.p1[s], x1[j][s]));
                    a2[s] = p2_add_nc(a2[s], p2_mul_nc(a.p2[s], x2[j][s]));
                }
            }
            self.ntt.inverse_p1(&mut a1);
            self.ntt.inverse_p2(&mut a2);
            for i in 0..R128_D {
                out.polys[k][i] = crt_p1_p2_to_q(a1[i], a2[i]);
            }
        }
        out
    }

    /// Serial commit of `n_polys * 128` small `i64` scalars (used inside parallel column loops to avoid thread oversubscription!).
    pub fn commit_i64_serial(&self, w: &[i64]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        let leaf_len = self.leaf_polys * R128_D;
        let n_leaves = self.n_polys / self.leaf_polys;
        let mut level: Vec<Q64SisNode> = (0..n_leaves)
            .map(|li| self.commit_leaf_i64(&w[li * leaf_len..(li + 1) * leaf_len]))
            .collect();
        for lvl in 0..self.depth {
            let half = level.len() / 2;
            let mut next = Vec::with_capacity(half);
            for i in 0..half {
                next.push(self.combine_nodes(lvl, &level[2 * i], &level[2 * i + 1]));
            }
            level = next;
        }
        level.into_iter().next().unwrap()
    }

    /// Commit a full vector of `n_polys * 128` small `i64` scalars (parallelized across leaves).
    pub fn commit_i64(&self, w: &[i64]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        let leaf_len = self.leaf_polys * R128_D;
        let n_leaves = self.n_polys / self.leaf_polys;
        let mut level: Vec<Q64SisNode> = if n_leaves >= 8 {
            par_map_range(n_leaves, |li| {
                self.commit_leaf_i64(&w[li * leaf_len..(li + 1) * leaf_len])
            })
        } else {
            (0..n_leaves)
                .map(|li| self.commit_leaf_i64(&w[li * leaf_len..(li + 1) * leaf_len]))
                .collect()
        };
        for lvl in 0..self.depth {
            let half = level.len() / 2;
            let prev = &level;
            level = if half >= 8 {
                par_map_range(half, |i| self.combine_nodes(lvl, &prev[2 * i], &prev[2 * i + 1]))
            } else {
                (0..half)
                    .map(|i| self.combine_nodes(lvl, &prev[2 * i], &prev[2 * i + 1]))
                    .collect()
            };
        }
        level.into_iter().next().unwrap()
    }

    /// Commit half a tree (`n_polys / 2` polynomials = left or right child of the root),
    /// skipping all-zero leaves for zero-cost padding!
    pub fn commit_half_i64(&self, w_half: &[i64]) -> Q64SisNode {
        assert!(self.depth >= 1, "split-root requires depth >= 1");
        let half_polys = self.n_polys / 2;
        debug_assert_eq!(w_half.len(), half_polys * R128_D);
        let leaf_len = self.leaf_polys * R128_D;
        let n_leaves = half_polys / self.leaf_polys;
        let kappa = self.kappa;
        let commit_or_zero = |slice: &[i64]| -> Q64SisNode {
            if slice.iter().all(|&x| x == 0) {
                Q64SisNode::zero(kappa)
            } else {
                self.commit_leaf_i64(slice)
            }
        };
        let mut level: Vec<Q64SisNode> = if n_leaves >= 8 {
            par_map_range(n_leaves, |li| {
                commit_or_zero(&w_half[li * leaf_len..(li + 1) * leaf_len])
            })
        } else {
            (0..n_leaves)
                .map(|li| commit_or_zero(&w_half[li * leaf_len..(li + 1) * leaf_len]))
                .collect()
        };
        for lvl in 0..(self.depth - 1) {
            let half = level.len() / 2;
            let prev = &level;
            level = if half >= 8 {
                par_map_range(half, |i| self.combine_nodes(lvl, &prev[2 * i], &prev[2 * i + 1]))
            } else {
                (0..half)
                    .map(|i| self.combine_nodes(lvl, &prev[2 * i], &prev[2 * i + 1]))
                    .collect()
            };
        }
        level.into_iter().next().unwrap()
    }

    /// Pre-NTT a `[Q64Ext; 128]` polynomial into its 8 dual-prime 32-bit limb NTT arrays:
    /// `(c0_lo_p1, c0_lo_p2, c0_hi_p1, c0_hi_p2, c1_lo_p1, c1_lo_p2, c1_hi_p1, c1_hi_p2)`.
    #[inline]
    fn ntt_ext_poly(&self, x: &[Q64Ext; R128_D]) -> [[u64; R128_D]; 8] {
        let mut a = [[0u64; R128_D]; 8];
        for i in 0..R128_D {
            let v0 = q_canon(x[i].c0);
            let lo0 = v0 & 0xFFFF_FFFF;
            let hi0 = v0 >> 32;
            a[0][i] = lo0;
            a[1][i] = lo0;
            a[2][i] = hi0;
            a[3][i] = hi0;

            let v1 = q_canon(x[i].c1);
            let lo1 = v1 & 0xFFFF_FFFF;
            let hi1 = v1 >> 32;
            a[4][i] = lo1;
            a[5][i] = lo1;
            a[6][i] = hi1;
            a[7][i] = hi1;
        }
        self.ntt.forward_p1(&mut a[0]);
        self.ntt.forward_p2(&mut a[1]);
        self.ntt.forward_p1(&mut a[2]);
        self.ntt.forward_p2(&mut a[3]);
        self.ntt.forward_p1(&mut a[4]);
        self.ntt.forward_p2(&mut a[5]);
        self.ntt.forward_p1(&mut a[6]);
        self.ntt.forward_p2(&mut a[7]);
        a
    }

    /// Inverse-NTT 8 accumulated dual-prime 32-bit limb NTT arrays back into `[Q64Ext; 128]`.
    #[inline]
    fn intt_ext_poly(&self, a: &mut [[u64; R128_D]; 8]) -> [Q64Ext; R128_D] {
        self.ntt.inverse_p1(&mut a[0]);
        self.ntt.inverse_p2(&mut a[1]);
        self.ntt.inverse_p1(&mut a[2]);
        self.ntt.inverse_p2(&mut a[3]);
        self.ntt.inverse_p1(&mut a[4]);
        self.ntt.inverse_p2(&mut a[5]);
        self.ntt.inverse_p1(&mut a[6]);
        self.ntt.inverse_p2(&mut a[7]);
        let shift32 = 1u64 << 32;
        let mut out = [Q64Ext::ZERO; R128_D];
        for i in 0..R128_D {
            let c0 = q_add(
                crt_p1_p2_to_q(a[0][i], a[1][i]),
                q_mul(crt_p1_p2_to_q(a[2][i], a[3][i]), shift32),
            );
            let c1 = q_add(
                crt_p1_p2_to_q(a[4][i], a[5][i]),
                q_mul(crt_p1_p2_to_q(a[6][i], a[7][i]), shift32),
            );
            out[i] = Q64Ext { c0, c1 };
        }
        out
    }

    /// Multiply-accumulate `acc += m_adj * x_ntt` in NTT domain (zero NTT calls, AVX-512 8-wide!).
    #[inline(always)]
    fn ntt_ext_mac(acc: &mut [[u64; R128_D]; 8], m_p1: &[u64; R128_D], m_p2: &[u64; R128_D], x: &[[u64; R128_D]; 8]) {
        #[cfg(target_arch = "x86_64")]
        if talon_math::arch::avx512::has_avx512_q64() {
            unsafe {
                talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut acc[0], m_p1, &x[0]);
                talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut acc[1], m_p2, &x[1]);
                talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut acc[2], m_p1, &x[2]);
                talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut acc[3], m_p2, &x[3]);
                talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut acc[4], m_p1, &x[4]);
                talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut acc[5], m_p2, &x[5]);
                talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut acc[6], m_p1, &x[6]);
                talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut acc[7], m_p2, &x[7]);
            }
            return;
        }
        for s in 0..R128_D {
            let mp1 = m_p1[s];
            let mp2 = m_p2[s];
            acc[0][s] = gl_add_nc(acc[0][s], gl_mul_nc(mp1, x[0][s]));
            acc[1][s] = p2_add_nc(acc[1][s], p2_mul_nc(mp2, x[1][s]));
            acc[2][s] = gl_add_nc(acc[2][s], gl_mul_nc(mp1, x[2][s]));
            acc[3][s] = p2_add_nc(acc[3][s], p2_mul_nc(mp2, x[3][s]));
            acc[4][s] = gl_add_nc(acc[4][s], gl_mul_nc(mp1, x[4][s]));
            acc[5][s] = p2_add_nc(acc[5][s], p2_mul_nc(mp2, x[5][s]));
            acc[6][s] = gl_add_nc(acc[6][s], gl_mul_nc(mp1, x[6][s]));
            acc[7][s] = p2_add_nc(acc[7][s], p2_mul_nc(mp2, x[7][s]));
        }
    }

    /// Apply adjoint `m0[lvl]^adj * alpha` over `F_{q^2}` with NTT-domain accumulation (`kappa`x fewer NTTs!).
    fn apply_m0_adj_ext(&self, lvl: usize, alpha: &[[Q64Ext; R128_D]]) -> Vec<[Q64Ext; R128_D]> {
        let kappa = self.kappa;
        let mat = &self.m0[lvl];
        let alpha_ntt: Vec<[[u64; R128_D]; 8]> = (0..kappa).map(|r| self.ntt_ext_poly(&alpha[r])).collect();
        let mut out = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for c in 0..kappa {
            let mut acc = [[0u64; R128_D]; 8];
            for r in 0..kappa {
                let m = &mat[r * kappa + c];
                Self::ntt_ext_mac(&mut acc, &m.adj_p1, &m.adj_p2, &alpha_ntt[r]);
            }
            out[c] = self.intt_ext_poly(&mut acc);
        }
        out
    }

    /// Expand the full transpose vector `A^T alpha in F_{q^2}^{n_polys * 128}` (prover-side for Bridge sumcheck).
    /// Satisfies `<A^T alpha, w> == <alpha, A w>` for every `w in Z^{n_polys * 128}`!
    pub fn expand_transpose_q64(&self, alpha_flat: &[Q64Ext]) -> Vec<Q64Ext> {
        let kappa = self.kappa;
        debug_assert_eq!(alpha_flat.len(), kappa * R128_D);
        let mut cur: Vec<Vec<[Q64Ext; R128_D]>> = vec![{
            let mut root = vec![[Q64Ext::ZERO; R128_D]; kappa];
            for k in 0..kappa {
                root[k].copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
            }
            root
        }];
        for lvl in (0..self.depth).rev() {
            let prev = &cur;
            let pairs: Vec<(Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>)> = if prev.len() >= 8 {
                par_map_range(prev.len(), |i| {
                    let left = self.apply_m0_adj_ext(lvl, &prev[i]);
                    (left, prev[i].clone())
                })
            } else {
                prev.iter()
                    .map(|node| (self.apply_m0_adj_ext(lvl, node), node.clone()))
                    .collect()
            };
            let mut next = Vec::with_capacity(pairs.len() * 2);
            for (l, r) in pairs {
                next.push(l);
                next.push(r);
            }
            cur = next;
        }
        // Now `cur` has `n_leaves` nodes; expand each leaf via NTT-domain accumulation (`leaf_polys`x fewer forward NTTs!).
        let lp = self.leaf_polys;
        let leaf_scalars = lp * R128_D;
        let expand_leaf = |node: &[[Q64Ext; R128_D]]| -> Vec<Q64Ext> {
            let node_ntt: Vec<[[u64; R128_D]; 8]> = (0..kappa).map(|k| self.ntt_ext_poly(&node[k])).collect();
            let mut chunk = vec![Q64Ext::ZERO; leaf_scalars];
            for j in 0..lp {
                let mut acc = [[0u64; R128_D]; 8];
                for k in 0..kappa {
                    let a = &self.leaf_a[k * lp + j];
                    Self::ntt_ext_mac(&mut acc, &a.adj_p1, &a.adj_p2, &node_ntt[k]);
                }
                let poly = self.intt_ext_poly(&mut acc);
                chunk[j * R128_D..(j + 1) * R128_D].copy_from_slice(&poly);
            }
            chunk
        };
        let chunks: Vec<Vec<Q64Ext>> = if cur.len() >= 8 {
            par_map_range(cur.len(), |i| expand_leaf(&cur[i]))
        } else {
            cur.iter().map(|n| expand_leaf(n)).collect()
        };
        let mut flat = Vec::with_capacity(cur.len() * leaf_scalars);
        for mut c in chunks {
            flat.append(&mut c);
        }
        flat
    }

    /// Split-root transpose expansion: returns `[B_left^T alpha_left, B_right^T alpha_right]`
    /// satisfying `<out, [w_L, w_R]> == <alpha_left, commit_half(w_L)> + <alpha_right, commit_half(w_R)>`!
    pub fn expand_transpose_split_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
    ) -> Vec<Q64Ext> {
        assert!(self.depth >= 1, "split-root requires depth >= 1");
        let kappa = self.kappa;
        debug_assert_eq!(alpha_left.len(), kappa * R128_D);
        debug_assert_eq!(alpha_right.len(), kappa * R128_D);
        let mk = |alpha: &[Q64Ext]| -> Vec<[Q64Ext; R128_D]> {
            let mut node = vec![[Q64Ext::ZERO; R128_D]; kappa];
            for k in 0..kappa {
                node[k].copy_from_slice(&alpha[k * R128_D..(k + 1) * R128_D]);
            }
            node
        };
        let mut cur: Vec<Vec<[Q64Ext; R128_D]>> = vec![mk(alpha_left), mk(alpha_right)];
        for lvl in (0..(self.depth - 1)).rev() {
            let prev = &cur;
            let pairs: Vec<(Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>)> = if prev.len() >= 8 {
                par_map_range(prev.len(), |i| {
                    let left = self.apply_m0_adj_ext(lvl, &prev[i]);
                    (left, prev[i].clone())
                })
            } else {
                prev.iter()
                    .map(|node| (self.apply_m0_adj_ext(lvl, node), node.clone()))
                    .collect()
            };
            let mut next = Vec::with_capacity(pairs.len() * 2);
            for (l, r) in pairs {
                next.push(l);
                next.push(r);
            }
            cur = next;
        }
        let lp = self.leaf_polys;
        let leaf_scalars = lp * R128_D;
        let expand_leaf = |node: &[[Q64Ext; R128_D]]| -> Vec<Q64Ext> {
            let node_ntt: Vec<[[u64; R128_D]; 8]> =
                (0..kappa).map(|k| self.ntt_ext_poly(&node[k])).collect();
            let mut chunk = vec![Q64Ext::ZERO; leaf_scalars];
            for j in 0..lp {
                let mut acc = [[0u64; R128_D]; 8];
                for k in 0..kappa {
                    let a = &self.leaf_a[k * lp + j];
                    Self::ntt_ext_mac(&mut acc, &a.adj_p1, &a.adj_p2, &node_ntt[k]);
                }
                let poly = self.intt_ext_poly(&mut acc);
                chunk[j * R128_D..(j + 1) * R128_D].copy_from_slice(&poly);
            }
            chunk
        };
        let chunks: Vec<Vec<Q64Ext>> = if cur.len() >= 8 {
            par_map_range(cur.len(), |i| expand_leaf(&cur[i]))
        } else {
            cur.iter().map(|n| expand_leaf(n)).collect()
        };
        let mut flat = Vec::with_capacity(cur.len() * leaf_scalars);
        for mut c in chunks {
            flat.append(&mut c);
        }
        flat
    }

    /// **Lemma 2.5 Logarithmic Verifier MLE:** Evaluate `(A^T alpha)~(r)` in $O(\log N)$ ring ops!
    pub fn eval_transpose_at_q64(&self, alpha_flat: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let kappa = self.kappa;
        let log_lp = self.leaf_polys.trailing_zeros() as usize;
        debug_assert_eq!(alpha_flat.len(), kappa * R128_D);
        debug_assert_eq!(r.len(), R128_LOG_D + log_lp + self.depth);

        let r_coeff = &r[..R128_LOG_D];
        let r_leaf = &r[R128_LOG_D..R128_LOG_D + log_lp];
        let r_tree = &r[R128_LOG_D + log_lp..];

        let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for k in 0..kappa {
            cur[k].copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
        }
        for lvl in (0..self.depth).rev() {
            let bit = r_tree[lvl];
            let one_minus = Q64Ext::ONE.sub(bit);
            let left = self.apply_m0_adj_ext(lvl, &cur);
            for k in 0..kappa {
                for i in 0..R128_D {
                    cur[k][i] = left[k][i].mul(one_minus).add(cur[k][i].mul(bit));
                }
            }
        }
        // Zero-NTT leaf contraction using exact adjoint `<eq_coeff, (sum_j ej * a[k][j]^adj) * cur[k]> == <A_k * eq_coeff, cur[k]>`!
        let eq_leaf = build_eq_table_q64_lsb(r_leaf);
        let eq_coeff = build_eq_table_q64_lsb(r_coeff);
        let mut final_acc = Q64ExtAcc::ZERO;
        for k in 0..kappa {
            let mut a_comb = [Q64ExtAcc::ZERO; R128_D];
            let row_off = k * self.leaf_polys;
            for j in 0..self.leaf_polys {
                let ej = eq_leaf[j];
                let raw = &self.leaf_a[row_off + j].raw_q;
                for i in 0..R128_D {
                    a_comb[i].add_scaled_u64(ej, raw[i]);
                }
            }
            let mut ak = [Q64Ext::ZERO; R128_D];
            for i in 0..R128_D {
                ak[i] = a_comb[i].finalize();
            }
            // Negacyclic product `ak * eq_coeff mod (Y^128 + 1)` dotted against `cur[k]`!
            let mut conv = [Q64ExtAcc::ZERO; R128_D];
            for shift in 0..R128_D {
                let av = ak[shift];
                if av.is_zero() {
                    continue;
                }
                let split = R128_D - shift;
                for c in 0..split {
                    conv[c + shift].add_mul(av, eq_coeff[c]);
                }
                let neg_av = av.neg();
                for c in split..R128_D {
                    conv[c - split].add_mul(neg_av, eq_coeff[c]);
                }
            }
            for i in 0..R128_D {
                final_acc.add_mul(conv[i].finalize(), cur[k][i]);
            }
        }
        final_acc.finalize()
    }

    /// Split-root $O(\log N)$ verifier MLE for `[B_left^T alpha_left, B_right^T alpha_right]`!
    pub fn eval_transpose_split_at_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        r: &[Q64Ext],
    ) -> Q64Ext {
        assert!(self.depth >= 1, "split-root requires depth >= 1");
        let kappa = self.kappa;
        let log_lp = self.leaf_polys.trailing_zeros() as usize;
        debug_assert_eq!(alpha_left.len(), kappa * R128_D);
        debug_assert_eq!(alpha_right.len(), kappa * R128_D);
        debug_assert_eq!(r.len(), R128_LOG_D + log_lp + self.depth);

        let r_coeff = &r[..R128_LOG_D];
        let r_leaf = &r[R128_LOG_D..R128_LOG_D + log_lp];
        let r_tree = &r[R128_LOG_D + log_lp..];

        // Top bit selects between `alpha_left` (bit=0) and `alpha_right` (bit=1)!
        let top_bit = r_tree[self.depth - 1];
        let one_minus_top = Q64Ext::ONE.sub(top_bit);
        let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for k in 0..kappa {
            let base = k * R128_D;
            for i in 0..R128_D {
                cur[k][i] = alpha_left[base + i]
                    .mul(one_minus_top)
                    .add(alpha_right[base + i].mul(top_bit));
            }
        }
        for lvl in (0..(self.depth - 1)).rev() {
            let bit = r_tree[lvl];
            let one_minus = Q64Ext::ONE.sub(bit);
            let left = self.apply_m0_adj_ext(lvl, &cur);
            for k in 0..kappa {
                for i in 0..R128_D {
                    cur[k][i] = left[k][i].mul(one_minus).add(cur[k][i].mul(bit));
                }
            }
        }
        let eq_leaf = build_eq_table_q64_lsb(r_leaf);
        let eq_coeff = build_eq_table_q64_lsb(r_coeff);
        let mut final_acc = Q64ExtAcc::ZERO;
        for k in 0..kappa {
            let mut a_comb = [Q64ExtAcc::ZERO; R128_D];
            let row_off = k * self.leaf_polys;
            for j in 0..self.leaf_polys {
                let ej = eq_leaf[j];
                let raw = &self.leaf_a[row_off + j].raw_q;
                for i in 0..R128_D {
                    a_comb[i].add_scaled_u64(ej, raw[i]);
                }
            }
            let mut ak = [Q64Ext::ZERO; R128_D];
            for i in 0..R128_D {
                ak[i] = a_comb[i].finalize();
            }
            let mut conv = [Q64ExtAcc::ZERO; R128_D];
            for shift in 0..R128_D {
                let av = ak[shift];
                if av.is_zero() {
                    continue;
                }
                let split = R128_D - shift;
                for c in 0..split {
                    conv[c + shift].add_mul(av, eq_coeff[c]);
                }
                let neg_av = av.neg();
                for c in split..R128_D {
                    conv[c - split].add_mul(neg_av, eq_coeff[c]);
                }
            }
            for i in 0..R128_D {
                final_acc.add_mul(conv[i].finalize(), cur[k][i]);
            }
        }
        final_acc.finalize()
    }
}


// =============================================================================
// 4. Layout & Geometry of Each 2-Tier Kestrel Folding Stage
// =============================================================================

/// Block offset & power-of-2 size (in degree-128 polynomials) inside `W_{i+1}`.
#[derive(Clone, Copy, Debug)]
pub struct PolyBlock {
    pub offset: usize,
    pub size: usize, // power of 2
    pub log_size: usize,
}

/// Complete geometry of one 2-tier Kestrel folding stage `W_i -> W_{i+1}`.
///
/// For `kappa > 4`, `T_hat` is split into two exact power-of-2 blocks:
/// - `t_block` (`k = 0..4`: `m_i * 32` polys)
/// - `tb_block` (`k = 4..kappa`: `m_i * (kappa - 4).next_power_of_two() * 8` polys)
/// eliminating all `kappa_pad = 8` waste so `kappa = 5` and `kappa = 6` both fold all the way down to `1024` polys!
#[derive(Clone, Debug)]
pub struct KestrelStageLayout {
    pub in_polys: usize,
    pub r_i: usize,
    pub m_i: usize,
    pub ell_w: usize,
    pub ell_w_pad: usize,
    pub kappa: usize,
    pub kappa_a: usize,      // min(kappa, 4) = 4
    pub kappa_b: usize,      // kappa.saturating_sub(4) (0, 1, or 2)
    pub kappa_b_pad: usize,  // 0 if kappa_b == 0 else kappa_b.next_power_of_two() (1 or 2)
    pub w_block: PolyBlock,
    pub t_block: PolyBlock,
    pub tb_block: Option<PolyBlock>,
    pub z_block: PolyBlock,
    pub active_polys: usize,
    pub out_polys: usize,
    /// Enforced L2 norm bound `beta_{i+1}` on `W_{i+1}` (`||y_{i+1}||_2 <= 11 * beta_{i+1}`).
    pub beta_next: u128,
}

impl KestrelStageLayout {
    /// Choose optimal power-of-2 `(r_i, m_i)` minimizing `out_polys` (with ties broken by smaller `active_polys`).
    pub fn choose(in_polys: usize, profile: KestrelProfile, ell_w: usize) -> Self {
        assert!(in_polys.is_power_of_two() && in_polys >= 4);
        let kappa = profile.kappa();
        let kappa_a = kappa.min(4);
        let kappa_b = kappa.saturating_sub(4);
        let kappa_b_pad = if kappa_b == 0 { 0 } else { kappa_b.next_power_of_two() };
        let ell_w_pad = ell_w.next_power_of_two();
        let log_in = in_polys.trailing_zeros() as usize;

        let mut best: Option<(usize, usize, usize, usize)> = None;
        for log_m in 1..log_in {
            let m_i = 1usize << log_m;
            let r_i = in_polys / m_i;
            let w_sz = r_i * ell_w_pad;
            let ta_sz = m_i * kappa_a * KR_ELL_G;
            let tb_sz = m_i * kappa_b_pad * KR_ELL_G;
            let z_sz = m_i * 2 * KR_ELL_G;
            let active = w_sz + ta_sz + tb_sz + z_sz;
            let out = active.next_power_of_two();
            let better = match best {
                None => true,
                Some((b_out, b_act, _, _)) => out < b_out || (out == b_out && active < b_act),
            };
            if better {
                best = Some((out, active, r_i, m_i));
            }
        }
        let (out_polys, active_polys, r_i, m_i) = best.unwrap();
        let w_sz = r_i * ell_w_pad;
        let ta_sz = m_i * kappa_a * KR_ELL_G;
        let tb_sz = m_i * kappa_b_pad * KR_ELL_G;
        let z_sz = m_i * 2 * KR_ELL_G;

        // Sort the active power-of-2 block sizes descending so every block is naturally aligned with zero gaps!
        let mut order: Vec<(u8, usize)> = vec![(0, w_sz), (1, ta_sz), (2, z_sz)];
        if tb_sz > 0 {
            order.push((3, tb_sz));
        }
        order.sort_by(|a, b| b.1.cmp(&a.1));
        let mut cursor = 0usize;
        let mut w_block = PolyBlock { offset: 0, size: w_sz, log_size: w_sz.trailing_zeros() as usize };
        let mut t_block = PolyBlock { offset: 0, size: ta_sz, log_size: ta_sz.trailing_zeros() as usize };
        let mut z_block = PolyBlock { offset: 0, size: z_sz, log_size: z_sz.trailing_zeros() as usize };
        let mut tb_block = if tb_sz > 0 {
            Some(PolyBlock { offset: 0, size: tb_sz, log_size: tb_sz.trailing_zeros() as usize })
        } else {
            None
        };
        for (id, sz) in order {
            debug_assert_eq!(cursor % sz, 0);
            match id {
                0 => w_block.offset = cursor,
                1 => t_block.offset = cursor,
                2 => z_block.offset = cursor,
                3 => tb_block.as_mut().unwrap().offset = cursor,
                _ => unreachable!(),
            }
            cursor += sz;
        }
        debug_assert_eq!(cursor, active_polys);

        let active_scalars = (active_polys * R128_D) as f64;
        let beta_next = (active_scalars.sqrt() * 128.0).ceil() as u128;

        Self {
            in_polys,
            r_i,
            m_i,
            ell_w,
            ell_w_pad,
            kappa,
            kappa_a,
            kappa_b,
            kappa_b_pad,
            w_block,
            t_block,
            tb_block,
            z_block,
            active_polys,
            out_polys,
            beta_next,
        }
    }
}

/// Parameters for one 2-tier Kestrel stage (`A_i` for columns, `B_{i,a}` + optional `B_{i,b}` for `T_hat_i`).
#[derive(Clone)]
pub struct KestrelStageParams {
    pub layout: KestrelStageLayout,
    pub a_tree: Q64TreeAjtai,
    pub b_tree: Q64TreeAjtai,
    pub b_tree_b: Option<Q64TreeAjtai>,
}

/// Parameters for the 1-tier Tree-Ajtai KN-reset tail (`W_tail -> leaf`).
#[derive(Clone)]
pub struct KestrelTailParams {
    pub tree: Q64TreeAjtai,
    /// Folding arities per round (each `4` or `2`), reducing `tree.n_polys -> leaf_polys`.
    pub arities: Vec<usize>,
    pub leaf_polys: usize,
    /// Enforced KN L2 norm bound `beta_t` after each non-final tail round `t`.
    pub round_betas: Vec<u128>,
    /// Enforced L2 norm bound `beta_leaf` on the final leaf.
    pub leaf_beta: u128,
    /// Enforced signed bit-width for packing the final leaf (`|v| < 2^{leaf_bits - 1}`).
    pub leaf_bits: u32,
}

/// Public parameters of Multi-Stage KN-Reset $\Kestrel$ PCS.
#[derive(Clone)]
pub struct KestrelParams {
    pub profile: KestrelProfile,
    pub m_len: usize,
    pub mu: usize,
    pub ntt: Arc<DualNegacyclicNtt128>,
    pub stages: Vec<KestrelStageParams>,
    pub tail: KestrelTailParams,
    /// Optional Stage-1 Deferred KN bound (`Some(beta_1)` enables $\Pi_{\mathrm{reset}}^{(1)}$).
    pub stage1_kn_beta: Option<u128>,
}

impl KestrelParams {
    /// Setup multi-stage KN-reset $\Kestrel$ for witness length `m_len` (power of 2, `>= 2^12`).
    ///
    /// - `stage1_ell_w`: number of base-$2^8$ limbs for `w_1 = W_1 * c_1`:
    ///   - `1` for binary/ternary witnesses (`|W_1| <= 1`, `|w_1| <= 128`),
    ///   - `2` for general small witnesses (`|W_1| <= 128`, `|w_1| < 2^{15}`),
    ///   - `3` for large witnesses like Falcon-512 (`|W_1| <= 12288`, `|w_1| < 2^{23}`).
    pub fn setup(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        assert!(m_len.is_power_of_two() && m_len >= 4096);
        let mu = m_len.trailing_zeros() as usize;
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let kappa = profile.kappa();

        let mut cur_polys = m_len / R128_D;
        let mut stages = Vec::new();
        let mut st_idx = 0usize;

        // Keep adding 2-tier Kestrel stages while doing so shrinks `cur_polys` and `cur_polys > 1024`.
        while cur_polys > 1024 {
            let ell_w = if st_idx == 0 { stage1_ell_w } else { 2 };
            let layout = KestrelStageLayout::choose(cur_polys, profile, ell_w);
            if layout.out_polys >= cur_polys {
                break;
            }
            let a_tree = Q64TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xA100_0000 + (st_idx as u64) * 3,
                kappa,
                layout.r_i,
            );
            let b_tree = Q64TreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xA100_0000 + (st_idx as u64) * 3 + 1,
                kappa,
                layout.t_block.size,
            );
            let b_tree_b = layout.tb_block.map(|tb| {
                Q64TreeAjtai::setup(
                    Arc::clone(&ntt),
                    seed,
                    0xA100_0000 + (st_idx as u64) * 3 + 2,
                    kappa,
                    tb.size,
                )
            });
            cur_polys = layout.out_polys;
            stages.push(KestrelStageParams {
                layout,
                a_tree,
                b_tree,
                b_tree_b,
            });
            st_idx += 1;
        }
        // Always have at least 1 two-tier stage if `m_len >= 2^{14}`? Wait: for small `m_len` (e.g. `2^{16}` = 512p),
        // `cur_polys = 512 <= 1024`, so going straight to the 1-tier Tree-Ajtai tail works cleanly too!
        // For `m_len >= 2^{18}` (2048p+), `stages` has >= 1 stage (`2^{24}` has 3 stages, `2^{26}` has 4 stages!).

        // Build 1-tier Tree-Ajtai tail reducing `cur_polys` -> `<= KR_TAIL_TARGET_LEAF_POLYS` via 4-way / 2-way folds.
        let tail_tree = Q64TreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0x7A11_0000,
            kappa,
            cur_polys,
        );
        let mut arities = Vec::new();
        let mut rem = cur_polys;
        while rem > KR_TAIL_TARGET_LEAF_POLYS {
            if rem >= 4 * KR_TAIL_TARGET_LEAF_POLYS {
                arities.push(4);
                rem /= 4;
            } else if rem >= 2 * KR_TAIL_TARGET_LEAF_POLYS {
                arities.push(2);
                rem /= 2;
            } else {
                break;
            }
        }
        // Compute tight, honest, high-probability (>> 1 - 2^{-128}) norm bounds for each tail round!
        // Starting vector has balanced base-2^8 digits (`|x| <= 128`, RMS <= 74.0; or stage1 input if 0 stages).
        let init_rms = if stages.is_empty() && stage1_ell_w >= 3 {
            4096.0f64
        } else {
            128.0f64 / 3.0f64.sqrt()
        };
        let mut cur_n = cur_polys;
        let mut rms = init_rms;
        let mut round_betas = Vec::new();
        for (idx, &k) in arities.iter().enumerate() {
            cur_n /= k;
            // `W_new = W_0 + sum_{j=1}^{k-1} c_j * W_j` where `||c_j||_2 = sqrt(32)`.
            // Random-challenge RMS scales by `sqrt(1 + 32*(k-1))`; multiply by 1.35 safety margin for L2 bound.
            rms *= (1.0 + 32.0 * (k - 1) as f64).sqrt();
            let beta = ((cur_n * R128_D) as f64).sqrt() * rms * 1.35;
            if idx + 1 < arities.len() {
                round_betas.push(beta.ceil() as u128);
            }
        }
        let leaf_beta = (((cur_n * R128_D) as f64).sqrt() * rms * 1.50).ceil() as u128;
        // Signed bit-width covering `|v| < 2^{leaf_bits - 1}` with >10-sigma margin (`10 * rms`):
        let max_abs_est = (rms * 10.0).ceil().max(128.0) as u64;
        let leaf_bits = (64 - max_abs_est.leading_zeros()) + 1;

        let tail = KestrelTailParams {
            tree: tail_tree,
            arities,
            leaf_polys: cur_n,
            round_betas,
            leaf_beta,
            leaf_bits,
        };

        Self {
            profile,
            m_len,
            mu,
            ntt,
            stages,
            tail,
            stage1_kn_beta,
        }
    }

    /// Formally extracted MSIS norm bound `beta_ext = max(8*T*ext_fac*beta_i, 8*T*beta_leaf)` (`T = 12`).
    pub fn extracted_msis_norm(&self) -> u128 {
        let mut mx = 8u128 * 12 * self.tail.leaf_beta;
        for st in &self.stages {
            let ext_fac = KnProjection::extraction_factor(st.layout.active_polys * R128_D);
            let v = 8u128 * 12 * ext_fac * st.layout.beta_next;
            if v > mx {
                mx = v;
            }
        }
        for &rb in &self.tail.round_betas {
            let v = 40u128 * 12 * rb;
            if v > mx {
                mx = v;
            }
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ext_fac = KnProjection::extraction_factor(self.m_len);
            let v = 2u128 * ext_fac * b1;
            if v > mx {
                mx = v;
            }
        }
        mx
    }
}

// =============================================================================
// 5. Commitment State & Proof Structures
// =============================================================================

/// Commitment `u_1 in R_q^kappa`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KestrelCommitment {
    pub root: Q64SisNode,
}

/// Prover commitment state (caches Stage-1 `T_hat_1` so `open` never re-commits `W_1`!).
#[derive(Clone)]
pub struct KestrelCommitState {
    pub commitment: KestrelCommitment,
    /// Stage-1 decomposed column commitments `T_hat_1a` (`k = 0..4`).
    pub stage0_t_hat_a: Vec<i64>,
    /// Stage-1 decomposed column commitments `T_hat_1b` (`k = 4..kappa`, empty if `kappa <= 4`).
    pub stage0_t_hat_b: Vec<i64>,
}

/// Proof data for one 2-tier Kestrel folding + KN-reset stage.
#[derive(Clone, Debug)]
pub struct KestrelStageProof {
    /// Commitment `u_{i+1}` to `W_{i+1}` (`node_bytes`).
    pub u_next: Q64SisNode,
    /// Exact `KN(32, 32)` projection `y_{i+1} = Pi_{i+1} W_{i+1} in Z^{1024}`.
    pub y_next: Vec<i64>,
    /// Bridge `i` degree-2 sumcheck proof over `F_{q^2}` on `W_{i+1}`.
    pub bridge_sc: SumcheckProofDeg2Q64,
}

/// Proof data for one 4-way or 2-way fold round inside the 1-tier Tree-Ajtai tail.
#[derive(Clone, Debug)]
pub struct KestrelTailRoundProof {
    /// `k - 1` chunk commitments `u_0 .. u_{k-2}` (`u_{k-1}` is derived by verifier from `u_cur`).
    pub chunk_nodes: Vec<Q64SisNode>,
    /// `k` chunk evaluation polynomials `Z_0 .. Z_{k-1}` in `F_{q^2}[Y]/(Y^128 + 1)`
    /// (for round 0 or after a KN-reset sumcheck, all `k` are sent and checked against scalar `v_cur`;
    /// wait: sending `k - 1` + deriving the last from `Z_cur` saves 1 poly whenever `Z_cur` is known,
    /// and at round 0 or post-reset we send `Z_0..Z_{k-1}` — actually we ALWAYS send `k` polys at
    /// `round 0` / post-reset and `k-1` otherwise; since every non-final round does KN-reset,
    /// every round receives a scalar `v_cur`, so sending `Z_0..Z_{k-1}`? WAIT: check wire size!
    /// If we send `Z_cur` (`1` poly) + `Z_0..Z_{k-2}` (`k-1` polys), that's STILL `k` polys!
    /// Sending `Z_0..Z_{k-1}` directly is BOTH identical in wire bytes (`k` polys) AND simpler!).
    pub chunk_zs: Vec<[Q64Ext; R128_D]>,
    /// Present on every non-final round: KN-reset projection `y_t` + linking sumcheck!
    pub kn_reset: Option<KestrelTailKnReset>,
}

#[derive(Clone, Debug)]
pub struct KestrelTailKnReset {
    pub y: Vec<i64>,
    pub sc: SumcheckProofDeg2Q64,
}

/// Complete opening proof of Multi-Stage KN-Reset $\Kestrel$ PCS.
#[derive(Clone, Debug)]
pub struct KestrelProof {
    /// Optional Stage-1 Deferred KN projection `y_1 = Pi_1 W_1`.
    pub stage1_y: Option<Vec<i64>>,
    /// Optional Stage-1 Deferred KN batching sumcheck (only if `stage1_y.is_some()`).
    pub stage1_sc: Option<SumcheckProofDeg2Q64>,
    /// Proofs for each 2-tier Kestrel stage.
    pub stages: Vec<KestrelStageProof>,
    /// Proofs for each 4-way / 2-way fold round in the 1-tier Tree-Ajtai tail.
    pub tail_rounds: Vec<KestrelTailRoundProof>,
    /// Final leaf vector `W_leaf` (`leaf_polys * 128` signed integers).
    pub leaf: Vec<i64>,
}

/// Detailed byte breakdown of a `KestrelProof`.
#[derive(Clone, Copy, Debug, Default)]
pub struct KestrelWireBreakdown {
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_sc_bytes: usize,
    pub tail_nodes_bytes: usize,
    pub tail_z_bytes: usize,
    pub tail_kn_bytes: usize,
    pub tail_sc_bytes: usize,
    pub leaf_bytes: usize,
    pub stage1_kn_bytes: usize,
    pub total_opening_bytes: usize,
}

impl KestrelProof {
    pub fn wire_breakdown(&self, params: &KestrelParams) -> KestrelWireBreakdown {
        let mut b = KestrelWireBreakdown::default();
        if let (Some(_y1), Some(sc1), Some(beta1)) = (&self.stage1_y, &self.stage1_sc, params.stage1_kn_beta) {
            let cfac = KnProjection::completeness_factor(params.m_len);
            b.stage1_kn_bytes = kn_y_wire_bytes(cfac * beta1) + sc1.wire_bytes();
        }
        for (st_p, st_proof) in params.stages.iter().zip(self.stages.iter()) {
            let cfac = KnProjection::completeness_factor(st_p.layout.active_polys * R128_D);
            b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
            b.stage_kn_bytes += kn_y_wire_bytes(cfac * st_p.layout.beta_next);
            b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
        }
        for (idx, trd) in self.tail_rounds.iter().enumerate() {
            for u in &trd.chunk_nodes {
                b.tail_nodes_bytes += u.wire_bytes();
            }
            b.tail_z_bytes += trd.chunk_zs.len() * R128_D * Q64Ext::WIRE_BYTES;
            if let Some(kn) = &trd.kn_reset {
                b.tail_kn_bytes += kn_y_wire_bytes(11 * params.tail.round_betas[idx]);
                b.tail_sc_bytes += kn.sc.wire_bytes();
            }
        }
        b.leaf_bytes = packed_signed_bytes(self.leaf.len(), params.tail.leaf_bits);
        b.total_opening_bytes = b.stage1_kn_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_sc_bytes
            + b.tail_nodes_bytes
            + b.tail_z_bytes
            + b.tail_kn_bytes
            + b.tail_sc_bytes
            + b.leaf_bytes;
        b
    }

    pub fn wire_bytes(&self, params: &KestrelParams) -> usize {
        self.wire_breakdown(params).total_opening_bytes
    }
}

// =============================================================================
// 6. Core Helpers for 2-Tier Stage Commit, Fold, Bridge Sumcheck, and Tail
// =============================================================================

/// Commit a 2-tier stage matrix `W_i` (`m_i` contiguous columns of `r_i * 128` scalars)
/// returning `(u_i, T_hat_a, T_hat_b)` where `u_i = B_a(T_hat_a) + B_b(T_hat_b) (mod q)`.
fn commit_2tier_stage(st: &KestrelStageParams, w: &[i64]) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(w.len(), lay.in_polys * R128_D);

    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(lay.m_i, |j| {
        let col = &w[j * col_scalars..(j + 1) * col_scalars];
        let node = st.a_tree.commit_i64_serial(col);
        let mut da = vec![0i64; col_ta_scalars];
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        let mut db = vec![0i64; col_tb_scalars];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        (da, db)
    });
    let mut t_hat_a = Vec::with_capacity(lay.t_block.size * R128_D);
    let mut t_hat_b = Vec::with_capacity(lay.tb_block.map(|b| b.size * R128_D).unwrap_or(0));
    for (mut da, mut db) in col_pairs {
        t_hat_a.append(&mut da);
        t_hat_b.append(&mut db);
    }
    debug_assert_eq!(t_hat_a.len(), lay.t_block.size * R128_D);

    let mut u = st.b_tree.commit_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Commit half (`m_i / 2` columns) of a 2-tier stage matrix `W_i` (skipping all-zero columns!),
/// returning `(u_half, t_hat_a_half, t_hat_b_half)` for Split-Root binding!
fn commit_2tier_stage_half(st: &KestrelStageParams, w_half: &[i64]) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let half_m = lay.m_i / 2;
    let col_scalars = lay.r_i * R128_D;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    debug_assert_eq!(w_half.len(), half_m * col_scalars);

    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(half_m, |j| {
        let col = &w_half[j * col_scalars..(j + 1) * col_scalars];
        if col.iter().all(|&x| x == 0) {
            return (vec![0i64; col_ta_scalars], vec![0i64; col_tb_scalars]);
        }
        let node = st.a_tree.commit_i64_serial(col);
        let mut da = vec![0i64; col_ta_scalars];
        for k in 0..lay.kappa_a {
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    da[(k * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        let mut db = vec![0i64; col_tb_scalars];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            for coeff in 0..R128_D {
                let ds = gadget_decompose_q64_b8(node.polys[k][coeff]);
                for l in 0..KR_ELL_G {
                    db[(kb * KR_ELL_G + l) * R128_D + coeff] = ds[l];
                }
            }
        }
        (da, db)
    });
    let mut t_hat_a = Vec::with_capacity((lay.t_block.size / 2) * R128_D);
    let mut t_hat_b = Vec::with_capacity(lay.tb_block.map(|b| (b.size / 2) * R128_D).unwrap_or(0));
    for (mut da, mut db) in col_pairs {
        t_hat_a.append(&mut da);
        t_hat_b.append(&mut db);
    }

    let mut u = st.b_tree.commit_half_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_half_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Compute per-column evaluation polynomials `Z_{i,j}(Y) = sum_rho eq(r_poly, rho) * W_{i,rho,j}(Y)`
/// in parallel across columns `j = 0..m_i`.
fn compute_stage_zs(w: &[i64], r_i: usize, m_i: usize, r_poly: &[Q64Ext]) -> Vec<[Q64Ext; R128_D]> {
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    debug_assert_eq!(eq_poly.len(), r_i);
    let col_scalars = r_i * R128_D;
    par_map_range(m_i, |j| {
        let col = &w[j * col_scalars..(j + 1) * col_scalars];
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        for rho in 0..r_i {
            let sl = &col[rho * R128_D..(rho + 1) * R128_D];
            let e = eq_poly[rho];
            for k in 0..R128_D {
                let v = sl[k];
                if v != 0 {
                    acc[k].add_scaled_i64(e, v);
                }
            }
        }
        let mut out = [Q64Ext::ZERO; R128_D];
        for k in 0..R128_D {
            out[k] = acc[k].finalize();
        }
        out
    })
}

/// Fold `w_i = sum_{j=0}^{m_i-1} c_{i,j} * W_{i,:,j}` in parallel across rows `rho = 0..r_i`,
/// and base-$2^8$ decompose into `ell_w_pad` contiguous blocks of `r_i` polynomials!
fn fold_and_decompose_w(
    w: &[i64],
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ell_w: usize,
    ell_w_pad: usize,
) -> Vec<i64> {
    let col_scalars = r_i * R128_D;
    // Compute folded rows `rho = 0..r_i` in parallel
    let folded_rows: Vec<[i64; R128_D]> = par_map_range(r_i, |rho| {
        let mut acc = [0i64; R128_D];
        let row_off = rho * R128_D;
        for j in 0..m_i {
            let src = &w[j * col_scalars + row_off..j * col_scalars + row_off + R128_D];
            cs[j].mac_i64(&mut acc, src);
        }
        acc
    });

    // Layout: limb `l` at `[l * r_i .. (l + 1) * r_i)`!
    let mut w_hat = vec![0i64; ell_w_pad * r_i * R128_D];
    let mut digits = [0i64; 8];
    for rho in 0..r_i {
        for coeff in 0..R128_D {
            decompose_i64_b8(folded_rows[rho][coeff], ell_w, &mut digits[..ell_w]);
            for l in 0..ell_w {
                w_hat[(l * r_i + rho) * R128_D + coeff] = digits[l];
            }
        }
    }
    w_hat
}

/// Decompose `Z_{i,j} in F_{q^2}[Y]/(Y^128 + 1)` into `m_i * 2 * 8` balanced base-$2^8$ digit polynomials.
fn decompose_zs(zs: &[[Q64Ext; R128_D]]) -> Vec<i64> {
    let m_i = zs.len();
    let mut z_hat = vec![0i64; m_i * 2 * KR_ELL_G * R128_D];
    for j in 0..m_i {
        let base_poly = j * 2 * KR_ELL_G;
        for coeff in 0..R128_D {
            let d0 = gadget_decompose_q64_b8(zs[j][coeff].c0);
            let d1 = gadget_decompose_q64_b8(zs[j][coeff].c1);
            for l in 0..KR_ELL_G {
                z_hat[(base_poly + l) * R128_D + coeff] = d0[l];
                z_hat[(base_poly + KR_ELL_G + l) * R128_D + coeff] = d1[l];
            }
        }
    }
    z_hat
}

/// Build the full Bridge `i` linear vector `L_i in F_{q^2}^{out_polys * 128}` on the prover side!
#[allow(clippy::too_many_arguments)]
fn build_bridge_linear_vec(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    kn: &KnProjection,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let lay = &st.layout;
    let total_scalars = lay.out_polys * R128_D;
    let mut l_vec = vec![Q64Ext::ZERO; total_scalars];

    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let log_r = lay.r_i.trailing_zeros() as usize;
    let r_coeff = &r_cur[..R128_LOG_D];
    let r_poly = &r_cur[R128_LOG_D..R128_LOG_D + log_r];
    let r_col = &r_cur[R128_LOG_D + log_r..];
    let eq_coeff = build_eq_table_q64_lsb(r_coeff);
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    let eq_col = build_eq_table_q64_lsb(r_col);

    // ---- 1. `w_block`: Term 2 (`g1 * A_i^T alpha_a`) + Term 3 (`g2 * eq(r_poly) (x) alpha_z`) ----
    let a_t_alpha = st.a_tree.expand_transpose_q64(alpha_a);
    let w_off = lay.w_block.offset * R128_D;
    let r_scalars = lay.r_i * R128_D;
    for l in 0..lay.ell_w {
        let pow_l = B8_POWS_U64[l];
        let g1_pow = g1.scale_base(pow_l);
        let g2_pow = g2.scale_base(pow_l);
        let dst = &mut l_vec[w_off + l * r_scalars..w_off + (l + 1) * r_scalars];
        par_for_chunks_mut(dst, R128_D, |rho, row| {
            let e_rho = eq_poly[rho].mul(g2_pow);
            let a_row = &a_t_alpha[rho * R128_D..(rho + 1) * R128_D];
            for coeff in 0..R128_D {
                row[coeff] = row[coeff]
                    .add(a_row[coeff].mul(g1_pow))
                    .add(e_rho.mul(alpha_z[coeff]));
            }
        });
    }

    // ---- 2a. `t_block` (`k = 0..kappa_a`): Term 1 (`B_a^T alpha_b`) + Term 2 (`-g1 * G * c_i^adj alpha_a`) ----
    let b_t_alpha = match alpha_b_right {
        Some(abr) => st.b_tree.expand_transpose_split_q64(alpha_b, abr),
        None => st.b_tree.expand_transpose_q64(alpha_b),
    };
    let t_off = lay.t_block.offset * R128_D;
    let t_scalars = lay.t_block.size * R128_D;
    l_vec[t_off..t_off + t_scalars].copy_from_slice(&b_t_alpha);

    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let neg_g1 = g1.neg();
    par_for_chunks_mut(&mut l_vec[t_off..t_off + t_scalars], col_ta_scalars, |j, col_dst| {
        let cj = &cs[j];
        for k in 0..lay.kappa_a {
            let adj = cj.mul_adjoint_q64_ext(&alpha_a[k * R128_D..(k + 1) * R128_D]);
            for l in 0..KR_ELL_G {
                let sc = neg_g1.scale_base(B8_POWS_U64[l]);
                let p_off = (k * KR_ELL_G + l) * R128_D;
                for coeff in 0..R128_D {
                    col_dst[p_off + coeff] = col_dst[p_off + coeff].add(adj[coeff].mul(sc));
                }
            }
        }
    });

    // ---- 2b. Optional `tb_block` (`k = kappa_a..kappa`) ----
    if let (Some(tb), Some(bb)) = (lay.tb_block, &st.b_tree_b) {
        let bb_t_alpha = match alpha_b_right {
            Some(abr) => bb.expand_transpose_split_q64(alpha_b, abr),
            None => bb.expand_transpose_q64(alpha_b),
        };
        let tb_off = tb.offset * R128_D;
        let tb_scalars = tb.size * R128_D;
        l_vec[tb_off..tb_off + tb_scalars].copy_from_slice(&bb_t_alpha);

        let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
        par_for_chunks_mut(&mut l_vec[tb_off..tb_off + tb_scalars], col_tb_scalars, |j, col_dst| {
            let cj = &cs[j];
            for kb in 0..lay.kappa_b {
                let k = lay.kappa_a + kb;
                let adj = cj.mul_adjoint_q64_ext(&alpha_a[k * R128_D..(k + 1) * R128_D]);
                for l in 0..KR_ELL_G {
                    let sc = neg_g1.scale_base(B8_POWS_U64[l]);
                    let p_off = (kb * KR_ELL_G + l) * R128_D;
                    for coeff in 0..R128_D {
                        col_dst[p_off + coeff] = col_dst[p_off + coeff].add(adj[coeff].mul(sc));
                    }
                }
            }
        });
    }

    // ---- 3. `z_block`: Term 3 (`-g2 * c_i^adj alpha_z`) + Term 4 (`g3 * eq(r_col) (x) eq(r_coeff)`) ----
    let z_off = lay.z_block.offset * R128_D;
    let z_scalars = lay.z_block.size * R128_D;
    let col_z_scalars = 2 * KR_ELL_G * R128_D;
    let neg_g2 = g2.neg();
    let u_ext = Q64Ext { c0: 0, c1: 1 };
    par_for_chunks_mut(&mut l_vec[z_off..z_off + z_scalars], col_z_scalars, |j, col_dst| {
        let adj_z = cs[j].mul_adjoint_q64_ext(alpha_z);
        let e_col = eq_col[j].mul(g3);
        for s in 0..2 {
            let basis = if s == 0 { Q64Ext::ONE } else { u_ext };
            for l in 0..KR_ELL_G {
                let w_s_l = basis.scale_base(B8_POWS_U64[l]);
                let sc3 = neg_g2.mul(w_s_l);
                let sc4 = e_col.mul(w_s_l);
                let p_off = (s * KR_ELL_G + l) * R128_D;
                for coeff in 0..R128_D {
                    col_dst[p_off + coeff] = col_dst[p_off + coeff]
                        .add(adj_z[coeff].mul(sc3))
                        .add(eq_coeff[coeff].mul(sc4));
                }
            }
        }
    });

    // ---- 4. Term 5: `g4 * Pi_{i+1}^T eta_{i+1}` across active prefix ----
    kn.add_scaled_transpose_into(&mut l_vec, eta_next, g4);

    l_vec
}

/// Verifier-side $O(\log N)$ + KN evaluation of `L_i~(r_next)` for Bridge `i` sumcheck!
#[allow(clippy::too_many_arguments)]
fn eval_bridge_linear_at(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    kn: &KnProjection,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Q64Ext {
    let lay = &st.layout;
    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);
    let g4 = g3.mul(gamma);

    let r_next_coeff = &r_next[..R128_LOG_D];
    let r_next_poly = &r_next[R128_LOG_D..];
    let eq_next_coeff = build_eq_table_q64_lsb(r_next_coeff);

    let log_r = lay.r_i.trailing_zeros() as usize;
    let log_m = lay.m_i.trailing_zeros() as usize;
    let r_cur_coeff = &r_cur[..R128_LOG_D];
    let r_cur_poly = &r_cur[R128_LOG_D..R128_LOG_D + log_r];
    let r_cur_col = &r_cur[R128_LOG_D + log_r..];

    let mut total = Q64Ext::ZERO;

    // ---- 1. `w_block` contribution ----
    {
        let b = lay.w_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.w_block.offset >> b);
        let r_rho = &r_next_poly[..log_r];
        let r_limb = &r_next_poly[log_r..b];
        let limb_w = eval_gadget_weight_q64(r_limb, lay.ell_w);

        // Term 2: `A_i^T alpha_a` at `(r_next_coeff, r_rho)`
        let mut r_a = Vec::with_capacity(R128_LOG_D + log_r);
        r_a.extend_from_slice(r_next_coeff);
        r_a.extend_from_slice(r_rho);
        let a_eval = st.a_tree.eval_transpose_at_q64(alpha_a, &r_a);

        // Term 3: `eq(r_cur_poly, r_rho) * <eq(r_next_coeff), alpha_z>`
        let eq_rho = eval_eq_q64_lsb(r_cur_poly, r_rho);
        let mut az_dot = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            az_dot.add_mul(eq_next_coeff[i], alpha_z[i]);
        }
        let z_eval = eq_rho.mul(az_dot.finalize());

        let w_contrib = blk_eq
            .mul(limb_w)
            .mul(g1.mul(a_eval).add(g2.mul(z_eval)));
        total = total.add(w_contrib);
    }

    // Helper: compute `sum_{j=0}^{m_i-1} eq(r_j, j) * c_{i,j}` as a dense `[Q64Ext; 128]` polynomial!
    let eval_combined_c_adj = |r_j: &[Q64Ext], target: &[Q64Ext]| -> Q64Ext {
        let eq_j = build_eq_table_q64_lsb(r_j);
        // Combine `c_comb[idx] = sum_{j, t: nz_idx[j][t]==idx} sgn * eq_j[j]` in `32 * m_i` pure adds!
        let mut c_comb = [Q64Ext::ZERO; R128_D];
        for j in 0..lay.m_i {
            let ej = eq_j[j];
            let cj = &cs[j];
            for t in 0..32 {
                let idx = cj.nz_idx[t] as usize;
                if cj.nz_sgn[t] > 0 {
                    c_comb[idx] = c_comb[idx].add(ej);
                } else {
                    c_comb[idx] = c_comb[idx].sub(ej);
                }
            }
        }
        // Compute `<eq(r_next_coeff), c_comb^adj * target>` = `<c_comb * eq(r_next_coeff), target>`!
        // Negacyclic convolution of `c_comb` and `eq_next_coeff` against `target` in `O(128^2)` (or direct):
        // Wait: `c_comb` has 128 entries, `target` has 128 entries -> let's compute `(c_comb * eq_next_coeff)`!
        let mut conv = [Q64ExtAcc::ZERO; R128_D];
        for shift in 0..R128_D {
            let cs_v = c_comb[shift];
            if cs_v.is_zero() {
                continue;
            }
            let split = R128_D - shift;
            for k in 0..split {
                conv[k + shift].add_mul(cs_v, eq_next_coeff[k]);
            }
            let neg_cs = cs_v.neg();
            for k in split..R128_D {
                conv[k - split].add_mul(neg_cs, eq_next_coeff[k]);
            }
        }
        let mut acc = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            acc.add_mul(conv[i].finalize(), target[i]);
        }
        acc.finalize()
    };

    // ---- 2a. `t_block` contribution (`k = 0..kappa_a`) ----
    {
        let b = lay.t_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.t_block.offset >> b);
        let r_l = &r_next_poly[..KR_LOG_ELL_G];
        let log_ka = lay.kappa_a.trailing_zeros() as usize;
        let r_k = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_ka];
        let r_j = &r_next_poly[KR_LOG_ELL_G + log_ka..b];
        debug_assert_eq!(r_j.len(), log_m);

        let mut r_b = Vec::with_capacity(R128_LOG_D + b);
        r_b.extend_from_slice(r_next_coeff);
        r_b.extend_from_slice(&r_next_poly[..b]);
        let b_eval = match alpha_b_right {
            Some(abr) => st.b_tree.eval_transpose_split_at_q64(alpha_b, abr, &r_b),
            None => st.b_tree.eval_transpose_at_q64(alpha_b, &r_b),
        };

        let eq_k = build_eq_table_q64_lsb(r_k);
        let mut alpha_a_comb = [Q64Ext::ZERO; R128_D];
        for k in 0..lay.kappa_a {
            let ek = eq_k[k];
            for i in 0..R128_D {
                alpha_a_comb[i] = alpha_a_comb[i].add(alpha_a[k * R128_D + i].mul(ek));
            }
        }
        let c_a_eval = eval_combined_c_adj(r_j, &alpha_a_comb);
        let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);

        let t_contrib = blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval)));
        total = total.add(t_contrib);
    }

    // ---- 2b. Optional `tb_block` contribution (`k = kappa_a..kappa`) ----
    if let (Some(tb), Some(bb)) = (lay.tb_block, &st.b_tree_b) {
        let b = tb.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], tb.offset >> b);
        let r_l = &r_next_poly[..KR_LOG_ELL_G];
        let log_kb = lay.kappa_b_pad.trailing_zeros() as usize;
        let r_k = &r_next_poly[KR_LOG_ELL_G..KR_LOG_ELL_G + log_kb];
        let r_j = &r_next_poly[KR_LOG_ELL_G + log_kb..b];
        debug_assert_eq!(r_j.len(), log_m);

        let mut r_b = Vec::with_capacity(R128_LOG_D + b);
        r_b.extend_from_slice(r_next_coeff);
        r_b.extend_from_slice(&r_next_poly[..b]);
        let b_eval = match alpha_b_right {
            Some(abr) => bb.eval_transpose_split_at_q64(alpha_b, abr, &r_b),
            None => bb.eval_transpose_at_q64(alpha_b, &r_b),
        };

        let eq_k = build_eq_table_q64_lsb(r_k);
        let mut alpha_a_comb = [Q64Ext::ZERO; R128_D];
        for kb in 0..lay.kappa_b {
            let k = lay.kappa_a + kb;
            let ek = eq_k[kb];
            for i in 0..R128_D {
                alpha_a_comb[i] = alpha_a_comb[i].add(alpha_a[k * R128_D + i].mul(ek));
            }
        }
        let c_a_eval = eval_combined_c_adj(r_j, &alpha_a_comb);
        let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);

        let tb_contrib = blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval)));
        total = total.add(tb_contrib);
    }

    // ---- 3. `z_block` contribution ----
    {
        let b = lay.z_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.z_block.offset >> b);
        let r_l = &r_next_poly[..KR_LOG_ELL_G];
        let r_s = r_next_poly[KR_LOG_ELL_G];
        let r_j = &r_next_poly[KR_LOG_ELL_G + 1..b];
        debug_assert_eq!(r_j.len(), log_m);

        let gad_l = eval_gadget_weight_q64(r_l, KR_ELL_G);
        let u_ext = Q64Ext { c0: 0, c1: 1 };
        let s_weight = Q64Ext::ONE.sub(r_s).add(r_s.mul(u_ext));

        // Term 3: `-g2 * <c_comb * eq_next_coeff, alpha_z>`
        let c_z_eval = eval_combined_c_adj(r_j, alpha_z);
        // Term 4: `g3 * eq(r_cur_col, r_j) * eq(r_cur_coeff, r_next_coeff)`
        let t4_eval = eval_eq_q64_lsb(r_cur_col, r_j).mul(eval_eq_q64_lsb(r_cur_coeff, r_next_coeff));

        let z_contrib = blk_eq
            .mul(gad_l)
            .mul(s_weight)
            .mul(g3.mul(t4_eval).sub(g2.mul(c_z_eval)));
        total = total.add(z_contrib);
    }

    // ---- 4. Term 5: `g4 * (Pi_{i+1}^T eta_{i+1})~(r_next)` ----
    let kn_eval = kn.eval_transpose_at_q64(eta_next, r_next);
    total = total.add(g4.mul(kn_eval));

    total
}

/// Derive the last chunk node `u_{k-1}` from parent `u_cur` and `u_0..u_{k-2}` in a `k`-way (`k in {2, 4}`) Tree-Ajtai fold!
fn derive_last_tail_node(
    tree: &Q64TreeAjtai,
    cur_depth: usize,
    u_cur: &Q64SisNode,
    chunk_nodes: &[Q64SisNode],
    k: usize,
) -> Q64SisNode {
    match k {
        2 => {
            debug_assert_eq!(chunk_nodes.len(), 1);
            let m0_u0 = tree.apply_m0_node(cur_depth - 1, &chunk_nodes[0]);
            u_cur.sub(&m0_u0)
        }
        4 => {
            debug_assert_eq!(chunk_nodes.len(), 3);
            let u_left = tree.combine_nodes(cur_depth - 2, &chunk_nodes[0], &chunk_nodes[1]);
            let m0_left = tree.apply_m0_node(cur_depth - 1, &u_left);
            let m0_u2 = tree.apply_m0_node(cur_depth - 2, &chunk_nodes[2]);
            u_cur.sub(&m0_left).sub(&m0_u2)
        }
        _ => panic!("unsupported tail arity {}", k),
    }
}

/// Fold `k` nodes `u_0 + sum_{j=1}^{k-1} c_j * u_j (mod q)`.
fn fold_tail_nodes(nodes: &[Q64SisNode], cs: &[Challenge128]) -> Q64SisNode {
    let kappa = nodes[0].kappa();
    let mut out = nodes[0].clone();
    for j in 1..nodes.len() {
        for r in 0..kappa {
            cs[j - 1].mac_q64(&mut out.polys[r], &nodes[j].polys[r]);
        }
    }
    out
}

/// Fold `k` evaluation polynomials `Z_0 + sum_{j=1}^{k-1} c_j * Z_j mod (Y^128 + 1)` over `F_{q^2}`.
fn fold_tail_zs(zs: &[[Q64Ext; R128_D]], cs: &[Challenge128]) -> [Q64Ext; R128_D] {
    let mut out = zs[0];
    for j in 1..zs.len() {
        let prod = cs[j - 1].mul_q64_ext(&zs[j]);
        for i in 0..R128_D {
            out[i] = out[i].add(prod[i]);
        }
    }
    out
}

/// Absorb a slice of `[Q64Ext; 128]` evaluation polynomials into the transcript.
fn absorb_z_polys(label: &[u8], zs: &[[Q64Ext; R128_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(zs.len() * R128_D * 16);
    for z in zs {
        for &e in z {
            buf.extend_from_slice(&e.to_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

// =============================================================================
// 7. Public Commit / Open / Verify API
// =============================================================================

/// Commit to a witness `w in Z^{m_len}` under `params`.
pub fn commit_inner(params: &KestrelParams, w: &[i64]) -> KestrelCommitState {
    assert_eq!(w.len(), params.m_len);
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage(st0, w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let root = params.tail.tree.commit_i64(w);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a: Vec::new(),
            stage0_t_hat_b: Vec::new(),
        }
    }
}

/// Half-commitment state for Split-Root `KestrelResetPcs` (left half committed before challenge,
/// right half committed after challenge, opened together in one single shared Kestrel proof!).
pub struct KestrelHalfState {
    pub root: Q64SisNode,
    pub stage0_t_hat_a: Vec<i64>,
    pub stage0_t_hat_b: Vec<i64>,
}

/// Commit to the left half (`m_len / 2` scalars) of a Split-Root `KestrelResetPcs` witness.
pub fn commit_half_inner(params: &KestrelParams, w_half: &[i64]) -> KestrelHalfState {
    let st0 = params.stages.first().expect("split-root requires at least 1 2-tier stage");
    let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage_half(st0, w_half);
    KestrelHalfState {
        root,
        stage0_t_hat_a,
        stage0_t_hat_b,
    }
}

/// Open `w~(r_query) = claim` for a Split-Root commitment `(left_state, right_state)` where
/// `left_state` independently binds `w[0..m_len/2]` and `right_state` independently binds `w[m_len/2..m_len]`.
pub fn open_split_inner(
    params: &KestrelParams,
    left: &KestrelHalfState,
    right: &KestrelHalfState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    let mut t_a = Vec::with_capacity(left.stage0_t_hat_a.len() + right.stage0_t_hat_a.len());
    t_a.extend_from_slice(&left.stage0_t_hat_a);
    t_a.extend_from_slice(&right.stage0_t_hat_a);
    let mut t_b = Vec::with_capacity(left.stage0_t_hat_b.len() + right.stage0_t_hat_b.len());
    t_b.extend_from_slice(&left.stage0_t_hat_b);
    t_b.extend_from_slice(&right.stage0_t_hat_b);
    let combined_state = KestrelCommitState {
        commitment: KestrelCommitment {
            root: left.root.clone(),
        },
        stage0_t_hat_a: t_a,
        stage0_t_hat_b: t_b,
    };
    open_inner_impl(params, &combined_state, Some(&right.root), w, r_query, claim)
}

/// Open `w~(r_query) = claim` (LSB-first `r_query in F_{q^2}^{mu}`) using Multi-Stage KN-Reset $\Kestrel$.
pub fn open_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_inner_impl(params, state, None, w, r_query, claim)
}

fn open_inner_impl(
    params: &KestrelParams,
    state: &KestrelCommitState,
    split_right_root: Option<&Q64SisNode>,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    assert_eq!(w.len(), params.m_len);
    assert_eq!(r_query.len(), params.mu);

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    state.commitment.root.absorb_into(b"u1", &mut tr);
    if let Some(ur) = split_right_root {
        ur.absorb_into(b"u1_right", &mut tr);
    }
    for &ri in r_query {
        ri.absorb_into(b"rq", &mut tr);
    }
    claim.absorb_into(b"claim", &mut tr);

    let mut cur_r = r_query.to_vec();
    let mut cur_claim = claim;

    // Optional Stage-1 Deferred KN (`Pi_reset^{(1)}`)
    let (stage1_y, stage1_sc) = if let Some(_beta1) = params.stage1_kn_beta {
        let kn1 = KnProjection::sample(&mut tr, b"kn1_pi", params.m_len, params.m_len);
        let y1 = kn1.apply_i64(w);
        absorb_kn_y(b"kn1_y", &y1, &mut tr);
        let eta1 = challenge_q64_ext_vec(&mut tr, b"kn1_eta", KN_OUT);
        let gamma1 = challenge_q64_ext(&mut tr, b"kn1_gamma");

        let mut b_vec = build_eq_table_q64_lsb(&cur_r);
        kn1.add_scaled_transpose_into(&mut b_vec, &eta1, gamma1);
        let (sc1, r_new) = prove_deg2_q64_small(w, b_vec, &mut tr, b"kn1_sc");
        cur_r = r_new;
        cur_claim = sc1.final_a;
        (Some(y1), Some(sc1))
    } else {
        (None, None)
    };

    // Run all 2-tier Kestrel stages (`i = 0 .. stages.len()`)
    let mut cur_w_owned: Option<Vec<i64>> = None;
    let mut cur_t_hat_a = state.stage0_t_hat_a.clone();
    let mut cur_t_hat_b = state.stage0_t_hat_b.clone();
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    for (st_idx, st) in params.stages.iter().enumerate() {
        let cur_w: &[i64] = match &cur_w_owned {
            Some(v) => v.as_slice(),
            None => w,
        };
        let lay = &st.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        // 1. Compute Z_{i,j} and sample folding challenges `c_i in C_128^{m_i}`
        let zs = compute_stage_zs(cur_w, lay.r_i, lay.m_i, r_poly);
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        // 2. Fold `w_i`, decompose `w_hat` & `Z_hat`, pack into `W_{i+1}`
        let w_hat = fold_and_decompose_w(cur_w, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad);
        let z_hat = decompose_zs(&zs);

        let mut w_next = vec![0i64; lay.out_polys * R128_D];
        let w_off = lay.w_block.offset * R128_D;
        let t_off = lay.t_block.offset * R128_D;
        let z_off = lay.z_block.offset * R128_D;
        w_next[w_off..w_off + w_hat.len()].copy_from_slice(&w_hat);
        w_next[t_off..t_off + cur_t_hat_a.len()].copy_from_slice(&cur_t_hat_a);
        if let Some(tb) = lay.tb_block {
            let tb_off = tb.offset * R128_D;
            w_next[tb_off..tb_off + cur_t_hat_b.len()].copy_from_slice(&cur_t_hat_b);
        }
        w_next[z_off..z_off + z_hat.len()].copy_from_slice(&z_hat);

        // 3. Commit to `W_{i+1}`: next 2-tier stage OR 1-tier Tree-Ajtai tail!
        let (u_next, next_t_hat_a, next_t_hat_b) = if st_idx + 1 < params.stages.len() {
            commit_2tier_stage(&params.stages[st_idx + 1], &w_next)
        } else {
            (params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
        };
        u_next.absorb_into(b"u_next", &mut tr);

        // 4. Non-circular KN denominator reset on active prefix of `W_{i+1}` (2-level composed for large `W_{i+1}`)!
        let kn_next = KnProjection::sample(
            &mut tr,
            b"kn_pi",
            lay.active_polys * R128_D,
            lay.out_polys * R128_D,
        );
        let y_next = kn_next.apply_i64(&w_next);
        absorb_kn_y(b"kn_y", &y_next, &mut tr);

        // 5. Bridge `i` batched linear sumcheck over `F_{q^2}`
        let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
        let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
        let alpha_b_right = if st_idx == 0 && split_right_root.is_some() {
            Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
        } else {
            None
        };
        let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

        let l_vec = build_bridge_linear_vec(
            st,
            &cs,
            &cur_r,
            &alpha_b,
            alpha_b_right.as_deref(),
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w_owned = Some(w_next);
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_next,
            y_next,
            bridge_sc,
        });
    }

    // 1-tier Tree-Ajtai KN-reset Tail (`cur_w -> leaf`)
    let mut tail_w: Vec<i64> = match cur_w_owned {
        Some(v) => v,
        None => w.to_vec(),
    };
    let mut cur_polys = params.tail.tree.n_polys;
    let mut tail_rounds = Vec::with_capacity(params.tail.arities.len());

    for (rd_idx, &k) in params.tail.arities.iter().enumerate() {
        let log_k = k.trailing_zeros() as usize;
        let sub_polys = cur_polys / k;
        let sub_tree = params.tail.tree.subtree(sub_polys);
        let chunk_scalars = sub_polys * R128_D;

        // 1. Commit to first `k - 1` chunks (verifier derives chunk `k - 1` from `u_cur`!)
        let chunk_nodes: Vec<Q64SisNode> = (0..(k - 1))
            .map(|j| sub_tree.commit_i64(&tail_w[j * chunk_scalars..(j + 1) * chunk_scalars]))
            .collect();
        for u in &chunk_nodes {
            u.absorb_into(b"tail_u", &mut tr);
        }

        // 2. Compute chunk evaluation polys `Z_0 .. Z_{k-1}` at `r_poly_rest`
        let log_sub = sub_polys.trailing_zeros() as usize;
        let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
        debug_assert_eq!(cur_r.len(), R128_LOG_D + log_sub + log_k);
        let chunk_zs = compute_stage_zs(&tail_w, sub_polys, k, r_poly_rest);
        absorb_z_polys(b"tail_z", &chunk_zs, &mut tr);

        // 3. Sample `k - 1` challenges `c_1 .. c_{k-1} in C_128` (`c_0 = 1`) and fold!
        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        let mut next_w = tail_w[..chunk_scalars].to_vec();
        par_for_chunks_mut(&mut next_w, R128_D, |rho, dst_slice| {
            let mut dst = [0i64; R128_D];
            dst.copy_from_slice(dst_slice);
            let row_off = rho * R128_D;
            for j in 1..k {
                let src = &tail_w[j * chunk_scalars + row_off..j * chunk_scalars + row_off + R128_D];
                cs[j - 1].mac_i64(&mut dst, src);
            }
            dst_slice.copy_from_slice(&dst);
        });

        // 4. If NOT final round, run Tail KN-reset + tiny linking sumcheck to refresh pure MLE `(cur_r, cur_claim)`!
        let is_last = rd_idx + 1 == params.tail.arities.len();
        let kn_reset = if !is_last {
            let kn_t = Kn32x32::sample(&mut tr, b"tail_kn_pi", chunk_scalars);
            let y_t = kn_t.apply_i64(&next_w);
            absorb_kn_y(b"tail_kn_y", &y_t, &mut tr);
            let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", KN_OUT);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            // Linear vector `eq(r_poly_rest) (x) alpha_z + gamma_t * Pi_t^T eta_t`
            let eq_rest = build_eq_table_q64_lsb(r_poly_rest);
            let mut b_vec = vec![Q64Ext::ZERO; chunk_scalars];
            par_for_chunks_mut(&mut b_vec, R128_D, |rho, row| {
                let e = eq_rest[rho];
                for coeff in 0..R128_D {
                    row[coeff] = e.mul(alpha_z[coeff]);
                }
            });
            kn_t.add_scaled_transpose_into(&mut b_vec, &eta_t, gamma_t);
            let (sc_t, r_new) = prove_deg2_q64_small(&next_w, b_vec, &mut tr, b"tail_sc");
            cur_r = r_new;
            cur_claim = sc_t.final_a;
            Some(KestrelTailKnReset { y: y_t, sc: sc_t })
        } else {
            // Keep `cur_r` truncated to `(r_coeff, r_poly_rest)` for leaf check!
            cur_r.truncate(R128_LOG_D + log_sub);
            None
        };

        tail_w = next_w;
        cur_polys = sub_polys;
        tail_rounds.push(KestrelTailRoundProof {
            chunk_nodes,
            chunk_zs,
            kn_reset,
        });
    }

    let _ = cur_claim;
    KestrelProof {
        stage1_y,
        stage1_sc,
        stages: stage_proofs,
        tail_rounds,
        leaf: tail_w,
    }
}

/// Verify a Multi-Stage KN-Reset $\Kestrel$ opening proof.
/// Verify a Split-Root `KestrelResetPcs` proof binding `u_left` to `w[0..m_len/2]` and `u_right` to `w[m_len/2..m_len]`.
pub fn verify_split_inner(
    params: &KestrelParams,
    u_left: &Q64SisNode,
    u_right: &Q64SisNode,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    if u_right.kappa() != params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: right root commitment rank mismatch"));
    }
    let comm = KestrelCommitment {
        root: u_left.clone(),
    };
    verify_inner_impl(params, &comm, Some(u_right), r_query, claim, proof)
}

pub fn verify_inner(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    verify_inner_impl(params, comm, None, r_query, claim, proof)
}

fn verify_inner_impl(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    split_right_root: Option<&Q64SisNode>,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    if r_query.len() != params.mu {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: query dimension mismatch"));
    }
    if comm.root.kappa() != params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: root commitment rank mismatch"));
    }
    if proof.stages.len() != params.stages.len() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage proof count mismatch"));
    }
    if proof.tail_rounds.len() != params.tail.arities.len() {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail round count mismatch"));
    }

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    comm.root.absorb_into(b"u1", &mut tr);
    if let Some(ur) = split_right_root {
        ur.absorb_into(b"u1_right", &mut tr);
    }
    for &ri in r_query {
        ri.absorb_into(b"rq", &mut tr);
    }
    claim.absorb_into(b"claim", &mut tr);

    let mut cur_r = r_query.to_vec();
    let mut cur_claim = claim;
    let mut cur_u = comm.root.clone();

    // Optional Stage-1 Deferred KN verification
    if let Some(beta1) = params.stage1_kn_beta {
        let y1 = proof
            .stage1_y
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing stage1 KN projection"))?;
        let sc1 = proof
            .stage1_sc
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing stage1 KN sumcheck"))?;
        if y1.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 y length mismatch"));
        }
        let kn1 = KnProjection::sample(&mut tr, b"kn1_pi", params.m_len, params.m_len);
        absorb_kn_y(b"kn1_y", y1, &mut tr);
        let cfac1 = KnProjection::completeness_factor(params.m_len);
        let max_l2_sq = (cfac1 * beta1).saturating_mul(cfac1 * beta1);
        if l2_norm_sq_i64(y1) > max_l2_sq {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 KN norm bound exceeded"));
        }
        let eta1 = challenge_q64_ext_vec(&mut tr, b"kn1_eta", KN_OUT);
        let gamma1 = challenge_q64_ext(&mut tr, b"kn1_gamma");

        let rhs = cur_claim.add(gamma1.mul(dot_eta_y(&eta1, y1)));
        let (r_new, final_a, final_b) = verify_deg2_q64(rhs, params.mu, sc1, &mut tr, b"kn1_sc")
            .map_err(VerifyError::SumcheckFailed)?;
        let expected_b = eval_eq_q64_lsb(&cur_r, &r_new)
            .add(gamma1.mul(kn1.eval_transpose_at_q64(&eta1, &r_new)));
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage1 KN sumcheck final_b mismatch"));
        }
        cur_r = r_new;
        cur_claim = final_a;
    }

    // Verify all 2-tier Kestrel stages
    for (st_idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
        let lay = &st.layout;
        if st_proof.u_next.kappa() != lay.kappa {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
        }
        if st_proof.y_next.len() != KN_OUT {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage y_next length mismatch"));
        }
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);
        st_proof.u_next.absorb_into(b"u_next", &mut tr);

        let kn_next = KnProjection::sample(
            &mut tr,
            b"kn_pi",
            lay.active_polys * R128_D,
            lay.out_polys * R128_D,
        );
        absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);

        // Strict modular KN norm check (`11 * beta` flat, `121 * beta` 2-level composed)
        let cfac = KnProjection::completeness_factor(lay.active_polys * R128_D);
        let max_l2 = cfac * lay.beta_next;
        if l2_norm_sq_i64(&st_proof.y_next) > max_l2.saturating_mul(max_l2) {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage KN projection norm bound exceeded"));
        }

        let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
        let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
        let alpha_b_right = if st_idx == 0 && split_right_root.is_some() {
            Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
        } else {
            None
        };
        let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
        let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

        let g2 = gamma.mul(gamma);
        let g3 = g2.mul(gamma);
        let g4 = g3.mul(gamma);
        let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
        if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
            if st_idx == 0 {
                b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
            }
        }
        let rhs = b_rhs
            .add(g3.mul(cur_claim))
            .add(g4.mul(dot_eta_y(&eta_next, &st_proof.y_next)));

        let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
        let (r_next, final_a, final_b) =
            verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                .map_err(VerifyError::SumcheckFailed)?;

        let expected_b = eval_bridge_linear_at(
            st,
            &cs,
            &cur_r,
            &r_next,
            &alpha_b,
            alpha_b_right.as_deref(),
            &alpha_a,
            &alpha_z,
            &kn_next,
            &eta_next,
            gamma,
        );
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    // Verify 1-tier Tree-Ajtai KN-reset Tail
    let mut cur_polys = params.tail.tree.n_polys;
    let mut cur_depth = params.tail.tree.depth;
    let mut last_folded_z: Option<[Q64Ext; R128_D]> = None;

    for (rd_idx, (&k, trd)) in params
        .tail
        .arities
        .iter()
        .zip(proof.tail_rounds.iter())
        .enumerate()
    {
        let log_k = k.trailing_zeros() as usize;
        let sub_polys = cur_polys / k;
        let log_sub = sub_polys.trailing_zeros() as usize;
        if trd.chunk_nodes.len() != k - 1 {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_nodes count mismatch"));
        }
        if trd.chunk_zs.len() != k {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_zs count mismatch"));
        }
        for u in &trd.chunk_nodes {
            if u.kappa() != params.profile.kappa() {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail node rank mismatch"));
            }
            u.absorb_into(b"tail_u", &mut tr);
        }
        absorb_z_polys(b"tail_z", &trd.chunk_zs, &mut tr);

        // Verify scalar consistency: `sum_{j=0}^{k-1} eq(r_top, j) * <eq(r_coeff), Z_j> == cur_claim`
        let eq_coeff = build_eq_table_q64_lsb(&cur_r[..R128_LOG_D]);
        let eq_top = build_eq_table_q64_lsb(&cur_r[R128_LOG_D + log_sub..]);
        let mut z_scalar_acc = Q64Ext::ZERO;
        for j in 0..k {
            let mut dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                dot.add_mul(eq_coeff[i], trd.chunk_zs[j][i]);
            }
            z_scalar_acc = z_scalar_acc.add(eq_top[j].mul(dot.finalize()));
        }
        if z_scalar_acc != cur_claim {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail chunk_zs scalar consistency failed"));
        }

        // Derive last chunk node `u_{k-1}` from `cur_u` and fold!
        let last_u = derive_last_tail_node(&params.tail.tree, cur_depth, &cur_u, &trd.chunk_nodes, k);
        let mut all_nodes = trd.chunk_nodes.clone();
        all_nodes.push(last_u);

        let cs = Challenge128::sample_vec(&mut tr, b"tail_c", k - 1);
        cur_u = fold_tail_nodes(&all_nodes, &cs);
        let folded_z = fold_tail_zs(&trd.chunk_zs, &cs);

        let is_last = rd_idx + 1 == params.tail.arities.len();
        if !is_last {
            let kn = trd
                .kn_reset
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing tail KN reset"))?;
            if kn.y.len() != KN_OUT {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN y length mismatch"));
            }
            let chunk_scalars = sub_polys * R128_D;
            let kn_t = Kn32x32::sample(&mut tr, b"tail_kn_pi", chunk_scalars);
            absorb_kn_y(b"tail_kn_y", &kn.y, &mut tr);

            let max_l2 = 11u128 * params.tail.round_betas[rd_idx];
            if l2_norm_sq_i64(&kn.y) > max_l2.saturating_mul(max_l2) {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN norm bound exceeded"));
            }
            let eta_t = challenge_q64_ext_vec(&mut tr, b"tail_kn_eta", KN_OUT);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"tail_alpha_z", R128_D);
            let gamma_t = challenge_q64_ext(&mut tr, b"tail_gamma");

            let mut z_dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                z_dot.add_mul(alpha_z[i], folded_z[i]);
            }
            let rhs = z_dot
                .finalize()
                .add(gamma_t.mul(dot_eta_y(&eta_t, &kn.y)));
            let mu_sub = chunk_scalars.trailing_zeros() as usize;
            let (r_new, final_a, final_b) =
                verify_deg2_q64(rhs, mu_sub, &kn.sc, &mut tr, b"tail_sc")
                    .map_err(VerifyError::SumcheckFailed)?;

            // Expected `final_b = eq(r_poly_rest, r_new_poly) * <eq(r_new_coeff), alpha_z> + gamma_t * (Pi_t^T eta_t)~(r_new)`
            let r_poly_rest = &cur_r[R128_LOG_D..R128_LOG_D + log_sub];
            let eq_new_coeff = build_eq_table_q64_lsb(&r_new[..R128_LOG_D]);
            let mut az_new = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                az_new.add_mul(eq_new_coeff[i], alpha_z[i]);
            }
            let expected_b = eval_eq_q64_lsb(r_poly_rest, &r_new[R128_LOG_D..])
                .mul(az_new.finalize())
                .add(gamma_t.mul(kn_t.eval_transpose_at_q64(&eta_t, &r_new)));
            if final_b != expected_b {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail KN sumcheck final_b mismatch"));
            }
            cur_r = r_new;
            cur_claim = final_a;
        } else {
            cur_r.truncate(R128_LOG_D + log_sub);
            last_folded_z = Some(folded_z);
        }

        cur_polys = sub_polys;
        cur_depth -= log_k;
    }

    // Final leaf checks!
    let expected_leaf_len = params.tail.leaf_polys * R128_D;
    if proof.leaf.len() != expected_leaf_len {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf length mismatch"));
    }
    // 1. Strict L_inf wire-packing bound & strict L2 norm bound
    let max_abs = 1u64 << (params.tail.leaf_bits - 1);
    if linf_norm_i64(&proof.leaf) >= max_abs {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf L_inf packing bound exceeded"));
    }
    if l2_norm_sq_i64(&proof.leaf)
        > params
            .tail
            .leaf_beta
            .saturating_mul(params.tail.leaf_beta)
    {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf L2 norm bound exceeded"));
    }
    // 2. Leaf commitment check: `A_leaf * leaf == cur_u (mod q)`
    let leaf_tree = params.tail.tree.subtree(params.tail.leaf_polys);
    let leaf_comm = leaf_tree.commit_i64(&proof.leaf);
    if leaf_comm != cur_u {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf commitment mismatch"));
    }
    // 3. Leaf evaluation check
    if let Some(expected_z) = last_folded_z {
        let eq_poly = build_eq_table_q64_lsb(&cur_r[R128_LOG_D..]);
        let mut got_z = [Q64ExtAcc::ZERO; R128_D];
        for rho in 0..params.tail.leaf_polys {
            let e = eq_poly[rho];
            let sl = &proof.leaf[rho * R128_D..(rho + 1) * R128_D];
            for i in 0..R128_D {
                if sl[i] != 0 {
                    got_z[i].add_scaled_i64(e, sl[i]);
                }
            }
        }
        for i in 0..R128_D {
            if got_z[i].finalize() != expected_z[i] {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: leaf evaluation polynomial mismatch"));
            }
        }
    } else {
        // Zero tail rounds (tiny `m_len` where `cur_polys <= leaf_polys`): direct scalar MLE check!
        let eq = build_eq_table_q64_lsb(&cur_r);
        let mut acc = Q64ExtAcc::ZERO;
        for i in 0..proof.leaf.len() {
            if proof.leaf[i] != 0 {
                acc.add_scaled_i64(eq[i], proof.leaf[i]);
            }
        }
        if acc.finalize() != cur_claim {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: direct leaf scalar MLE mismatch"));
        }
    }

    Ok(())
}

// =============================================================================
// 8. Comprehensive Unit & Forgery Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::q64::eval_mle_i64_q64_lsb;
    use talon_math::kn::flat::Kn2Level;

    #[test]
    fn test_q64_tree_ajtai_transpose_and_mle() {
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let seed = [0x33u8; 32];
        let tree = Q64TreeAjtai::setup(ntt, &seed, 1, 5, 64);
        let mut prng = FastPrng::from_seed(&seed, 99);
        let w: Vec<i64> = (0..64 * R128_D)
            .map(|_| (prng.next_u64() % 255) as i64 - 127)
            .collect();
        let mut tr = Transcript::new(b"test_tree");
        let alpha = challenge_q64_ext_vec(&mut tr, b"alpha", 5 * R128_D);
        let r = challenge_q64_ext_vec(&mut tr, b"r", (64 * R128_D).trailing_zeros() as usize);

        // 1. Verify `<alpha, A w> == <A^T alpha, w>`
        let u = tree.commit_i64(&w);
        let lhs = u.dot_q64_ext(&alpha);
        let at_alpha = tree.expand_transpose_q64(&alpha);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..w.len() {
            rhs.add_scaled_i64(at_alpha[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "Tree-Ajtai adjoint identity failed");

        // 2. Verify Lemma 2.5 logarithmic verifier MLE `(A^T alpha)~(r)` == direct MLE
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..at_alpha.len() {
            direct.add_mul(at_alpha[i], eq[i]);
        }
        let fast = tree.eval_transpose_at_q64(&alpha, &r);
        assert_eq!(fast, direct.finalize(), "Lemma 2.5 Tree-Ajtai MLE mismatch");
    }

    #[test]
    fn test_kn32x32_adjoint_and_mle() {
        let mut tr = Transcript::new(b"test_kn");
        let n = 10_000usize;
        let n_pad = n.next_power_of_two();
        let kn = Kn32x32::sample(&mut tr, b"pi", n);
        let eta = challenge_q64_ext_vec(&mut tr, b"eta", KN_OUT);
        let gamma = challenge_q64_ext(&mut tr, b"gamma");
        let r = challenge_q64_ext_vec(&mut tr, b"r", n_pad.trailing_zeros() as usize);

        let mut prng = FastPrng::from_seed(&[0x55; 32], 7);
        let w: Vec<i64> = (0..n)
            .map(|_| (prng.next_u64() % 255) as i64 - 127)
            .collect();

        // 1. `<gamma * eta, Pi w> == <gamma * Pi^T eta, w>`
        let y = kn.apply_i64(&w);
        let lhs = gamma.mul(dot_eta_y(&eta, &y));
        let mut pt_eta = vec![Q64Ext::ZERO; n_pad];
        kn.add_scaled_transpose_into(&mut pt_eta, &eta, gamma);
        let mut rhs = Q64ExtAcc::ZERO;
        for i in 0..n {
            rhs.add_scaled_i64(pt_eta[i], w[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "KN32x32 adjoint failed");

        // 2. Verifier `eval_transpose_at_q64` matches direct MLE of `Pi^T eta`
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64ExtAcc::ZERO;
        for i in 0..n_pad {
            direct.add_mul(pt_eta[i], eq[i]);
        }
        let fast = gamma.mul(kn.eval_transpose_at_q64(&eta, &r));
        assert_eq!(fast, direct.finalize(), "KN32x32 verifier MLE mismatch");

        // 3. Bit-exact 2-level Composed KN (`Kn2Level`) adjoint AND sublinear verifier MLE!
        let n2 = 200_000usize;
        let n2_pad = n2.next_power_of_two(); // 262,144
        let kn2 = Kn2Level::sample(&mut tr, b"pi2", n2, n2_pad);
        let r2 = challenge_q64_ext_vec(&mut tr, b"r2", n2_pad.trailing_zeros() as usize);
        let mut w2 = vec![0i64; n2_pad];
        for i in 0..n2 {
            w2[i] = (prng.next_u64() % 255) as i64 - 127;
        }
        let y2 = kn2.apply_i64(&w2);
        let lhs2 = gamma.mul(dot_eta_y(&eta, &y2));
        let mut pt2 = vec![Q64Ext::ZERO; n2_pad];
        kn2.add_scaled_transpose_into(&mut pt2, &eta, gamma);
        let mut rhs2 = Q64ExtAcc::ZERO;
        for i in 0..n2_pad {
            rhs2.add_scaled_i64(pt2[i], w2[i]);
        }
        assert_eq!(lhs2, rhs2.finalize(), "Kn2Level adjoint failed");

        let eq2 = build_eq_table_q64_lsb(&r2);
        let mut direct2 = Q64ExtAcc::ZERO;
        for i in 0..n2_pad {
            direct2.add_mul(pt2[i], eq2[i]);
        }
        let fast2 = gamma.mul(kn2.eval_transpose_at_q64(&eta, &r2));
        assert_eq!(fast2, direct2.finalize(), "Kn2Level sublinear verifier MLE mismatch");
    }

    fn run_end_to_end_and_forgeries(
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) {
        let seed = [0xA5u8; 32];
        let params = KestrelParams::setup(&seed, m_len, profile, stage1_ell_w, stage1_kn_beta);
        let mut prng = FastPrng::from_seed(&seed, 12345);
        let max_val: i64 = if stage1_ell_w == 1 { 1 } else if stage1_ell_w == 2 { 100 } else { 4000 };
        let w: Vec<i64> = (0..m_len)
            .map(|_| (prng.next_u64() % (2 * max_val as u64 + 1)) as i64 - max_val)
            .collect();

        let state = commit_inner(&params, &w);
        let mut tr = Transcript::new(b"query");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        let proof = open_inner(&params, &state, &w, &r_q, claim);
        verify_inner(&params, &state.commitment, &r_q, claim, &proof)
            .expect("honest KN-reset Kestrel proof MUST verify");

        let wb = proof.wire_breakdown(&params);
        println!(
            "[{}] M=2^{} stages={} tail={:?}->{:2}p({}b) | total={:.2} KiB (stg_u={:.1}, stg_y={:.1}, tail_u={:.1}, tail_Z={:.1}, tail_y={:.1}, leaf={:.1}) | log2(beta_ext)={:.2}",
            profile.name(),
            params.mu,
            params.stages.len(),
            params.tail.arities,
            params.tail.leaf_polys,
            params.tail.leaf_bits,
            wb.total_opening_bytes as f64 / 1024.0,
            wb.stage_nodes_bytes as f64 / 1024.0,
            wb.stage_kn_bytes as f64 / 1024.0,
            wb.tail_nodes_bytes as f64 / 1024.0,
            wb.tail_z_bytes as f64 / 1024.0,
            wb.tail_kn_bytes as f64 / 1024.0,
            wb.leaf_bytes as f64 / 1024.0,
            (params.extracted_msis_norm() as f64).log2(),
        );

        // Forgery 1: Wrong evaluation claim
        let bad_claim = claim.add(Q64Ext::ONE);
        assert!(verify_inner(&params, &state.commitment, &r_q, bad_claim, &proof).is_err());

        // Forgery 2: Tampered root commitment
        let mut bad_comm = state.commitment.clone();
        bad_comm.root.polys[0][0] = q_add(bad_comm.root.polys[0][0], 1);
        assert!(verify_inner(&params, &bad_comm, &r_q, claim, &proof).is_err());

        // Forgery 3: Tampered leaf entry
        let mut p_bad_leaf = proof.clone();
        p_bad_leaf.leaf[0] += 1;
        assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_leaf).is_err());

        // Forgery 4: Tampered stage KN projection `y`
        if !proof.stages.is_empty() {
            let mut p_bad_y = proof.clone();
            p_bad_y.stages[0].y_next[0] += 1;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_y).is_err());

            // Forgery 5: Exceeded KN norm bound
            let mut p_big_y = proof.clone();
            let cfac = KnProjection::completeness_factor(params.stages[0].layout.active_polys * R128_D);
            p_big_y.stages[0].y_next[0] = ((cfac + 1) * params.stages[0].layout.beta_next) as i64;
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_big_y).is_err());
        }

        // Forgery 6: Tampered tail node
        if !proof.tail_rounds.is_empty() {
            let mut p_bad_t = proof.clone();
            p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0] =
                q_add(p_bad_t.tail_rounds[0].chunk_nodes[0].polys[0][0], 1);
            assert!(verify_inner(&params, &state.commitment, &r_q, claim, &p_bad_t).is_err());
        }
    }

    #[test]
    fn test_kestrel_reset_m18_and_m20_profiles() {
        // M = 2^18 (1 stage + tail), Profile160
        run_end_to_end_and_forgeries(1 << 18, KestrelProfile::Profile160, 1, None);
        // M = 2^20 (2 stages + tail), Profile128 & Profile160 & Stage-1 Deferred KN
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile128, 1, None);
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 2, Some(1 << 18));
        // M = 2^20 Falcon-scale Stage-1 (`ell_w = 3`, |W_1| <= 4000)
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile160, 3, Some(1 << 22));
        // M = 2^20 Profile192 (kappa = 6)
        run_end_to_end_and_forgeries(1 << 20, KestrelProfile::Profile192, 1, None);
    }

    #[test]
    fn test_kestrel_reset_split_root_honest_and_forgery() {
        let seed = [0x33u8; 32];
        let m_len = 1usize << 19; // 1 stage + tail (depth >= 1 on b_tree & b_tree_b)
        let params = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile160, 2, None);
        let mut prng = FastPrng::from_seed(&seed, 88);
        let mut w = vec![0i64; m_len];
        for x in w.iter_mut() {
            *x = ((prng.next_u64() % 255) as i64) - 127;
        }
        let half = m_len / 2;
        let left_st = commit_half_inner(&params, &w[..half]);
        let right_st = commit_half_inner(&params, &w[half..]);

        let mut tr = Transcript::new(b"test_split_q");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&w, &r_q);

        let proof = open_split_inner(&params, &left_st, &right_st, &w, &r_q, claim);
        assert!(
            verify_split_inner(&params, &left_st.root, &right_st.root, &r_q, claim, &proof).is_ok(),
            "honest split-root proof must verify!"
        );

        // Forgery: tamper u_left or u_right
        let mut bad_left = left_st.root.clone();
        bad_left.polys[0][0] = q_add(bad_left.polys[0][0], 1);
        assert!(verify_split_inner(&params, &bad_left, &right_st.root, &r_q, claim, &proof).is_err());

        let mut bad_right = right_st.root.clone();
        bad_right.polys[0][0] = q_add(bad_right.polys[0][0], 1);
        assert!(verify_split_inner(&params, &left_st.root, &bad_right, &r_q, claim, &proof).is_err());
    }
}
