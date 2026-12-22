//! Module-SIS commitment node (`Q64SisNode`) and linear binary Tree-Ajtai engine (`Q64TreeAjtai`)
//! over `R_q = Z_q[Y]/(Y^128 + 1)` for `q = 2^64 - 59`.

use std::sync::{Arc, OnceLock};

use crate::flat_ajtai::{
    flat_commit_many_cols_i64, flat_commit_single_i64, flat_eval_transpose_parts,
    flat_eval_transpose_split_parts, flat_expand_transpose_q64, flat_expand_transpose_split_q64,
    FlatStreamKey,
};
use talon_math::config::par_map_range;
use talon_math::field::goldilocks::{gl_add_nc, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, crt_p1_p2_to_q, negacyclic_adjoint_poly_q, p2_add_nc, p2_from_i64,
    p2_mul_nc, q_add, q_canon, q_mul, q_neg, q_reduce128, q_sub, DualNegacyclicNtt128, Q64Ext,
    Q64ExtAcc, Q64_P, R128_D, R128_LOG_D,
};
use talon_math::ring::ifma_ntt::{centered_q64_to_ifma_p, IfmaCrtNtt128};
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::{crt_ifma2_to_q, crt_ifma3_to_q, reduce_ifma_acc};
use talon_math::transcript::{FastPrng, Transcript};

/// Number of degree-128 polynomials per Tree-Ajtai leaf.
pub const KR_TREE_LEAF_POLYS: usize = 16;

pub(crate) fn shared_ifma_ntt() -> Arc<IfmaCrtNtt128> {
    static CELL: OnceLock<Arc<IfmaCrtNtt128>> = OnceLock::new();
    Arc::clone(CELL.get_or_init(|| Arc::new(IfmaCrtNtt128::new())))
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
    pub depth: usize, // number of binary levels above leaves (`n_polys = leaf_polys * 2^depth`)
    pub leaf_polys: usize,
    pub ntt: Arc<DualNegacyclicNtt128>,
    /// Shared 50-bit 3-prime AVX-512IFMA CRT NTT engine.
    pub ifma_ntt: Arc<IfmaCrtNtt128>,
    /// Leaf matrix `leaf_a[k * leaf_polys + j]` (`kappa x leaf_polys`).
    leaf_a: Vec<PrecompPolyQ64>,
    /// Optional 3-prime 50-bit IFMA-NTT precomputed leaf matrix (populated when AVX-512IFMA is present),
    /// stored `j`-major (`leaf_a_ifma[r][j * kappa + k]`) for L1-hot multi-leaf batching.
    leaf_a_ifma: Option<Arc<[Vec<[u64; R128_D]>; 3]>>,
    /// Doubled coefficient-domain leaf tables `[-raw_q || +raw_q]` for zero-NTT sparse one-hot Ajtai.
    leaf_a_ext: Vec<[u64; 2 * R128_D]>,
    /// Internal level matrices `m0[lvl][r * kappa + c]` (`depth` levels of `kappa x kappa`).
    m0: Vec<Vec<PrecompPolyQ64>>,
    /// Optional 3-prime 50-bit IFMA-NTT internal matrices `m0_ifma_fwd[lvl][r * kappa + c][prime]`
    /// and `m0_ifma_adj[lvl][r * kappa + c][prime]` (populated when AVX-512IFMA is available).
    m0_ifma_fwd: Option<Vec<Vec<[[u64; R128_D]; 3]>>>,
    m0_ifma_adj: Option<Vec<Vec<[[u64; R128_D]; 3]>>>,
    /// When `Some`, this matrix is a 0-byte seed-streamed flat uniform Module-SIS matrix
    /// (`depth == 0`, `leaf_polys == n_polys`, all `leaf_a*` and `m0*` vectors empty).
    flat_stream: Option<FlatStreamKey>,
}

impl Q64TreeAjtai {
    /// Zero-byte, zero-setup flat uniform Module-SIS matrix (`MatrixMode::FlatMsIs`).
    pub fn setup_flat_stream(
        ntt: Arc<DualNegacyclicNtt128>,
        seed: &[u8; 32],
        domain: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys.is_power_of_two() && n_polys >= 1);
        Self {
            kappa,
            n_polys,
            depth: 0,
            leaf_polys: n_polys,
            ntt,
            ifma_ntt: shared_ifma_ntt(),
            leaf_a: Vec::new(),
            leaf_a_ifma: None,
            leaf_a_ext: Vec::new(),
            m0: Vec::new(),
            m0_ifma_fwd: None,
            m0_ifma_adj: None,
            flat_stream: Some(FlatStreamKey::from_seed(seed, domain)),
        }
    }

    #[inline]
    pub fn is_flat_stream(&self) -> bool {
        self.flat_stream.is_some()
    }

    #[inline]
    pub(crate) fn flat_stream_key(&self) -> Option<FlatStreamKey> {
        self.flat_stream
    }

    /// L2-hot `rho`-tiled batch commit of `n_cols` columns (fast path for `FlatStream` `a_tree`).
    pub fn commit_many_cols_i64(&self, w: &[i64], n_cols: usize) -> Vec<Q64SisNode> {
        if let Some(key) = self.flat_stream {
            return flat_commit_many_cols_i64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                self.n_polys,
                w,
                n_cols,
            );
        }
        let col_scalars = self.n_polys * R128_D;
        par_map_range(n_cols, |j| {
            let col = &w[j * col_scalars..(j + 1) * col_scalars];
            if col.iter().all(|&x| x == 0) {
                Q64SisNode::zero(self.kappa)
            } else {
                self.commit_i64_serial(col)
            }
        })
    }

    pub fn setup(
        ntt: Arc<DualNegacyclicNtt128>,
        seed: &[u8; 32],
        domain: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        Self::setup_with_leaf_polys(ntt, seed, domain, kappa, n_polys, KR_TREE_LEAF_POLYS)
    }

    pub fn setup_with_leaf_polys(
        ntt: Arc<DualNegacyclicNtt128>,
        seed: &[u8; 32],
        domain: u64,
        kappa: usize,
        n_polys: usize,
        max_leaf_polys: usize,
    ) -> Self {
        assert!(n_polys.is_power_of_two() && n_polys >= 1);
        assert!(max_leaf_polys.is_power_of_two() && max_leaf_polys >= 1);
        let leaf_polys = n_polys.min(max_leaf_polys);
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

        let n_leaf_a = kappa * leaf_polys;
        let mut raw_leaf_a = Vec::with_capacity(n_leaf_a);
        for _ in 0..n_leaf_a {
            raw_leaf_a.push(sample_poly());
        }
        let leaf_a: Vec<PrecompPolyQ64> = if n_leaf_a >= 64 {
            par_map_range(n_leaf_a, |idx| PrecompPolyQ64::from_poly(&ntt, &raw_leaf_a[idx]))
        } else {
            raw_leaf_a
                .iter()
                .map(|p| PrecompPolyQ64::from_poly(&ntt, p))
                .collect()
        };
        let leaf_a_ext: Vec<[u64; 2 * R128_D]> = raw_leaf_a
            .iter()
            .map(|p| {
                let mut ext = [0u64; 2 * R128_D];
                for i in 0..R128_D {
                    ext[i] = q_neg(p[i]);
                    ext[R128_D + i] = p[i];
                }
                ext
            })
            .collect();

        let mut raw_m0 = Vec::with_capacity(depth * kappa * kappa);
        for _ in 0..(depth * kappa * kappa) {
            raw_m0.push(sample_poly());
        }
        let flat_m0: Vec<PrecompPolyQ64> = if raw_m0.len() >= 64 {
            par_map_range(raw_m0.len(), |idx| PrecompPolyQ64::from_poly(&ntt, &raw_m0[idx]))
        } else {
            raw_m0
                .iter()
                .map(|p| PrecompPolyQ64::from_poly(&ntt, p))
                .collect()
        };
        let m0: Vec<Vec<PrecompPolyQ64>> = flat_m0
            .chunks_exact(kappa * kappa)
            .map(|c| c.to_vec())
            .collect();

        let ifma_ntt = shared_ifma_ntt();
        let leaf_a_ifma = if talon_math::arch::avx512::has_avx512_ifma() {
            let build_prime = |r: usize| -> Vec<[u64; R128_D]> {
                let plan = &ifma_ntt.plans[r];
                let raw_ref = &raw_leaf_a;
                let make_one = |idx: usize| -> [u64; R128_D] {
                    let j = idx / kappa;
                    let k = idx % kappa;
                    let src = &raw_ref[k * leaf_polys + j];
                    let mut poly = [0u64; R128_D];
                    for i in 0..R128_D {
                        poly[i] = centered_q64_to_ifma_p(src[i], plan.p);
                    }
                    plan.forward_canonical(&mut poly);
                    poly
                };
                if n_leaf_a >= 64 {
                    par_map_range(n_leaf_a, make_one)
                } else {
                    (0..n_leaf_a).map(make_one).collect()
                }
            };
            Some(Arc::new([build_prime(0), build_prime(1), build_prime(2)]))
        } else {
            None
        };

        let (m0_ifma_fwd, m0_ifma_adj) = if talon_math::arch::avx512::has_avx512_ifma() && depth > 0 {
            let mut fwd_lvls = Vec::with_capacity(depth);
            let mut adj_lvls = Vec::with_capacity(depth);
            for lvl in 0..depth {
                let base = lvl * kappa * kappa;
                let mut fmat = Vec::with_capacity(kappa * kappa);
                let mut amat = Vec::with_capacity(kappa * kappa);
                for idx in 0..(kappa * kappa) {
                    let src = &raw_m0[base + idx];
                    let adj = negacyclic_adjoint_poly_q(src);
                    let mut fp = [[0u64; R128_D]; 3];
                    let mut ap = [[0u64; R128_D]; 3];
                    for r in 0..3 {
                        let plan = &ifma_ntt.plans[r];
                        for i in 0..R128_D {
                            fp[r][i] = centered_q64_to_ifma_p(src[i], plan.p);
                            ap[r][i] = centered_q64_to_ifma_p(adj[i], plan.p);
                        }
                        plan.forward_canonical(&mut fp[r]);
                        plan.forward_canonical(&mut ap[r]);
                    }
                    fmat.push(fp);
                    amat.push(ap);
                }
                fwd_lvls.push(fmat);
                adj_lvls.push(amat);
            }
            (Some(fwd_lvls), Some(adj_lvls))
        } else {
            (None, None)
        };

        Self {
            kappa,
            n_polys,
            depth,
            leaf_polys,
            ntt,
            ifma_ntt,
            leaf_a,
            leaf_a_ifma,
            leaf_a_ext,
            m0,
            m0_ifma_fwd,
            m0_ifma_adj,
            flat_stream: None,
        }
    }

    /// Return a sub-tree handle sharing the exact bottom `sub_depth` levels of `self`!
    /// Used in the 1-tier Tree-Ajtai tail where every chunk at level `sub_depth` uses the same sub-matrix.
    pub fn subtree(&self, sub_n_polys: usize) -> Self {
        assert!(self.flat_stream.is_none(), "subtree() is only valid for TreeVsis");
        assert!(sub_n_polys.is_power_of_two() && sub_n_polys <= self.n_polys && sub_n_polys >= self.leaf_polys);
        let sub_depth = (sub_n_polys / self.leaf_polys).trailing_zeros() as usize;
        Self {
            kappa: self.kappa,
            n_polys: sub_n_polys,
            depth: sub_depth,
            leaf_polys: self.leaf_polys,
            ntt: Arc::clone(&self.ntt),
            ifma_ntt: Arc::clone(&self.ifma_ntt),
            leaf_a: self.leaf_a.clone(),
            leaf_a_ifma: self.leaf_a_ifma.as_ref().map(Arc::clone),
            leaf_a_ext: self.leaf_a_ext.clone(),
            m0: self.m0[..sub_depth].to_vec(),
            m0_ifma_fwd: self.m0_ifma_fwd.as_ref().map(|v| v[..sub_depth].to_vec()),
            m0_ifma_adj: self.m0_ifma_adj.as_ref().map(|v| v[..sub_depth].to_vec()),
            flat_stream: None,
        }
    }

    /// Apply `m0[lvl] * x (mod q)` on a `Q64SisNode`.
    pub fn apply_m0_node(&self, lvl: usize, x: &Q64SisNode) -> Q64SisNode {
        let kappa = self.kappa;
        if x.polys.iter().all(|p| p.iter().all(|&c| c == 0)) {
            return Q64SisNode::zero(kappa);
        }
        #[cfg(target_arch = "x86_64")]
        if let Some(m0_fwd) = &self.m0_ifma_fwd {
            if talon_math::arch::avx512::has_avx512_ifma() {
                let mat = &m0_fwd[lvl];
                let mut res_r = vec![[[0u64; R128_D]; 3]; kappa];
                let mut x_ntt = vec![[0u64; R128_D]; kappa];
                for r in 0..3 {
                    let plan = &self.ifma_ntt.plans[r];
                    for c in 0..kappa {
                        for i in 0..R128_D {
                            x_ntt[c][i] = centered_q64_to_ifma_p(q_canon(x.polys[c][i]), plan.p);
                        }
                        unsafe {
                            talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(
                                &mut x_ntt[c],
                                plan,
                            );
                        }
                    }
                    for row in 0..kappa {
                        let mut acc_lo = [0u64; R128_D];
                        let mut acc_hi = [0u64; R128_D];
                        for col in 0..kappa {
                            unsafe {
                                talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                    &mut acc_lo,
                                    &mut acc_hi,
                                    &mat[row * kappa + col][r],
                                    &x_ntt[col],
                                );
                            }
                        }
                        let dst = &mut res_r[row][r];
                        for i in 0..R128_D {
                            dst[i] = reduce_ifma_acc(acc_lo[i], acc_hi[i], plan.p, plan.c);
                        }
                        unsafe {
                            talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(dst, plan);
                        }
                    }
                }
                let mut out = Q64SisNode::zero(kappa);
                for row in 0..kappa {
                    for i in 0..R128_D {
                        out.polys[row][i] =
                            crt_ifma3_to_q(res_r[row][0][i], res_r[row][1][i], res_r[row][2][i]);
                    }
                }
                return out;
            }
        }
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

    /// Commit a batch of up to 4 leaves simultaneously using 50-bit AVX-512IFMA Multi-Prime CRT
    /// with zero-reduction deferred `vpmadd52` leaf MACs and L1-hot `leaf_a_ifma` reuse.
    /// Automatically uses 2 primes (`p0*p1 ~ 2^100`) for small witnesses (`|w| <= 2^20` at L=128)
    /// and 3 primes (`p0*p1*p2 ~ 2^150`) for 32-bit/large witnesses — bit-exact with `DualNegacyclicNtt128`.
    #[cfg(target_arch = "x86_64")]
    fn commit_leaves_batch_ifma(&self, leaves: &[&[i64]]) -> Option<Vec<Q64SisNode>> {
        let a_ifma = self.leaf_a_ifma.as_ref()?;
        let lp = self.leaf_polys;
        if lp > 512 || !talon_math::arch::avx512::has_avx512_ifma() {
            return None;
        }
        let nb = leaves.len();
        debug_assert!(nb >= 1 && nb <= 4);
        let kappa = self.kappa;

        let mut is_zero = [false; 4];
        let mut max_or = 0u64;
        let mut any_active = false;
        for b in 0..nb {
            let mut or_mag = 0u64;
            for &v in leaves[b] {
                or_mag |= v.unsigned_abs();
            }
            if or_mag == 0 {
                is_zero[b] = true;
            } else {
                any_active = true;
                max_or |= or_mag;
            }
        }
        if !any_active {
            return Some((0..nb).map(|_| Q64SisNode::zero(kappa)).collect());
        }
        if max_or >= (1u64 << 48) {
            return None;
        }
        let n_primes = if (max_or <= (1u64 << 20) && lp <= 128)
            || (max_or <= (1u64 << 18) && lp <= 512)
        {
            2usize
        } else {
            3usize
        };

        let mut res_r: Vec<Vec<Vec<[u64; R128_D]>>> = (0..nb)
            .map(|b| {
                if is_zero[b] {
                    Vec::new()
                } else {
                    vec![vec![[0u64; R128_D]; kappa]; n_primes]
                }
            })
            .collect();

        let mut acc_lo = vec![vec![[0u64; R128_D]; kappa]; nb];
        let mut acc_hi = vec![vec![[0u64; R128_D]; kappa]; nb];
        let mut x = [0u64; R128_D];

        for r in 0..n_primes {
            let plan = &self.ifma_ntt.plans[r];
            let a_r = &a_ifma[r];
            for b in 0..nb {
                if !is_zero[b] {
                    for k in 0..kappa {
                        acc_lo[b][k] = [0u64; R128_D];
                        acc_hi[b][k] = [0u64; R128_D];
                    }
                }
            }
            for j in 0..lp {
                let a_j = &a_r[j * kappa..(j + 1) * kappa];
                let off = j * R128_D;
                for b in 0..nb {
                    if is_zero[b] {
                        continue;
                    }
                    let sl = &leaves[b][off..off + R128_D];
                    unsafe {
                        let or_mag = talon_math::arch::avx512::x86::ifma_i64_small_to_p_128_avx512(
                            sl,
                            &mut x,
                            plan.p,
                        );
                        if or_mag == 0 {
                            continue;
                        }
                        talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut x, plan);
                        for k in 0..kappa {
                            talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                &mut acc_lo[b][k],
                                &mut acc_hi[b][k],
                                &a_j[k],
                                &x,
                            );
                        }
                    }
                }
            }
            for b in 0..nb {
                if is_zero[b] {
                    continue;
                }
                for k in 0..kappa {
                    let dst = &mut res_r[b][r][k];
                    for i in 0..R128_D {
                        dst[i] = reduce_ifma_acc(acc_lo[b][k][i], acc_hi[b][k][i], plan.p, plan.c);
                    }
                    unsafe {
                        talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(dst, plan);
                    }
                }
            }
        }

        let mut outs = Vec::with_capacity(nb);
        for b in 0..nb {
            if is_zero[b] {
                outs.push(Q64SisNode::zero(kappa));
                continue;
            }
            let mut out = Q64SisNode::zero(kappa);
            if n_primes == 2 {
                for k in 0..kappa {
                    for i in 0..R128_D {
                        out.polys[k][i] = crt_ifma2_to_q(res_r[b][0][k][i], res_r[b][1][k][i]);
                    }
                }
            } else {
                for k in 0..kappa {
                    for i in 0..R128_D {
                        out.polys[k][i] = crt_ifma3_to_q(
                            res_r[b][0][k][i],
                            res_r[b][1][k][i],
                            res_r[b][2][k][i],
                        );
                    }
                }
            }
            outs.push(out);
        }
        Some(outs)
    }

    /// Commit a single leaf chunk (`leaf_polys * 128` small `i64` scalars with `|x| < 2^45`).
    pub fn commit_leaf_i64(&self, leaf: &[i64]) -> Q64SisNode {
        #[cfg(target_arch = "x86_64")]
        if let Some(mut v) = self.commit_leaves_batch_ifma(&[leaf]) {
            return v.pop().unwrap();
        }
        let lp = self.leaf_polys;
        let kappa = self.kappa;
        debug_assert_eq!(leaf.len(), lp * R128_D);
        let mut a1 = vec![[0u64; R128_D]; kappa];
        let mut a2 = vec![[0u64; R128_D]; kappa];
        let mut x1 = [0u64; R128_D];
        let mut x2 = [0u64; R128_D];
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
            any = true;
            for i in 0..R128_D {
                let v = sl[i];
                x1[i] = gl_from_i64(v);
                x2[i] = p2_from_i64(v);
            }
            self.ntt.forward_p1(&mut x1);
            self.ntt.forward_p2(&mut x2);
            for k in 0..kappa {
                let a = &self.leaf_a[k * lp + j];
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut a1[k], &a.p1, &x1);
                        talon_math::arch::avx512::x86::p2_mac_slice_avx512(&mut a2[k], &a.p2, &x2);
                    }
                    continue;
                }
                for s in 0..R128_D {
                    a1[k][s] = gl_add_nc(a1[k][s], gl_mul_nc(a.p1[s], x1[s]));
                    a2[k][s] = p2_add_nc(a2[k][s], p2_mul_nc(a.p2[s], x2[s]));
                }
            }
        }
        if !any {
            return Q64SisNode::zero(kappa);
        }
        let mut out = Q64SisNode::zero(kappa);
        for k in 0..kappa {
            self.ntt.inverse_p1(&mut a1[k]);
            self.ntt.inverse_p2(&mut a2[k]);
            for i in 0..R128_D {
                out.polys[k][i] = crt_p1_p2_to_q(a1[k][i], a2[k][i]);
            }
        }
        out
    }

    /// Zero-NTT, zero-multiply sparse `{0, 1}` leaf commit directly in coefficient domain!
    ///
    /// Each `(poly_idx, off)` in `ops` represents a `+1` at coefficient `pos = 128 - off`
    /// inside polynomial `poly_idx < leaf_polys` (`off in 1..=128`), bit-exact with `commit_leaf_i64`.
    pub fn commit_leaf_one_hot_ops(&self, ops: &[(u16, u8)]) -> Q64SisNode {
        let lp = self.leaf_polys;
        let kappa = self.kappa;
        if ops.is_empty() {
            return Q64SisNode::zero(kappa);
        }
        let mut out = Q64SisNode::zero(kappa);
        #[cfg(target_arch = "x86_64")]
        if talon_math::arch::avx512::has_avx512_q64() {
            for k in 0..kappa {
                let row_table = &self.leaf_a_ext[k * lp..(k + 1) * lp];
                unsafe {
                    talon_math::arch::avx512::x86::q64_sparse_leaf_acc_avx512(
                        row_table,
                        ops,
                        &mut out.polys[k],
                    );
                }
            }
            return out;
        }
        for k in 0..kappa {
            let row_table = &self.leaf_a_ext[k * lp..(k + 1) * lp];
            let mut acc = [0u128; R128_D];
            for &(poly_idx, off) in ops {
                let src = &row_table[poly_idx as usize][off as usize..off as usize + R128_D];
                for i in 0..R128_D {
                    acc[i] += src[i] as u128;
                }
            }
            for i in 0..R128_D {
                out.polys[k][i] = q_reduce128(acc[i]);
            }
        }
        out
    }

    /// Serial commit of `n_polys * 128` small `i64` scalars (used inside parallel column loops to avoid thread oversubscription!).
    pub fn commit_i64_serial(&self, w: &[i64]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        if let Some(key) = self.flat_stream {
            return flat_commit_single_i64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                self.n_polys,
                w,
                false,
            );
        }
        let leaf_len = self.leaf_polys * R128_D;
        let n_leaves = self.n_polys / self.leaf_polys;
        let mut level: Vec<Q64SisNode> = Vec::with_capacity(n_leaves);
        #[cfg(target_arch = "x86_64")]
        let used_ifma_batch = if self.leaf_a_ifma.is_some() && n_leaves >= 2 {
            let mut li = 0usize;
            let mut ok = true;
            while li < n_leaves {
                let batch = (n_leaves - li).min(4);
                let mut slices = [&w[0..0]; 4];
                for b in 0..batch {
                    slices[b] = &w[(li + b) * leaf_len..(li + b + 1) * leaf_len];
                }
                if let Some(nodes) = self.commit_leaves_batch_ifma(&slices[..batch]) {
                    level.extend(nodes);
                } else {
                    ok = false;
                    break;
                }
                li += batch;
            }
            if !ok {
                level.clear();
            }
            ok
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_ifma_batch = false;

        if !used_ifma_batch {
            for li in 0..n_leaves {
                level.push(self.commit_leaf_i64(&w[li * leaf_len..(li + 1) * leaf_len]));
            }
        }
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
        if let Some(key) = self.flat_stream {
            return flat_commit_single_i64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                self.n_polys,
                w,
                true,
            );
        }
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
        if let Some(key) = self.flat_stream {
            assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
            let half_polys = self.n_polys / 2;
            debug_assert_eq!(w_half.len(), half_polys * R128_D);
            return flat_commit_single_i64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                half_polys,
                w_half,
                true,
            );
        }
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
    /// Uses 3-prime 50-bit AVX-512IFMA NTT with zero 32-bit limb splitting when IFMA is available.
    fn apply_m0_adj_ext(&self, lvl: usize, alpha: &[[Q64Ext; R128_D]]) -> Vec<[Q64Ext; R128_D]> {
        let kappa = self.kappa;
        #[cfg(target_arch = "x86_64")]
        if let Some(m0_adj) = &self.m0_ifma_adj {
            if talon_math::arch::avx512::has_avx512_ifma() {
                let mat = &m0_adj[lvl];
                let mut res_c0 = vec![[[0u64; R128_D]; 3]; kappa];
                let mut res_c1 = vec![[[0u64; R128_D]; 3]; kappa];
                let mut a0_ntt = vec![[0u64; R128_D]; kappa];
                let mut a1_ntt = vec![[0u64; R128_D]; kappa];
                for r in 0..3 {
                    let plan = &self.ifma_ntt.plans[r];
                    for row in 0..kappa {
                        for i in 0..R128_D {
                            a0_ntt[row][i] = centered_q64_to_ifma_p(alpha[row][i].c0, plan.p);
                            a1_ntt[row][i] = centered_q64_to_ifma_p(alpha[row][i].c1, plan.p);
                        }
                        unsafe {
                            talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(
                                &mut a0_ntt[row],
                                plan,
                            );
                            talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(
                                &mut a1_ntt[row],
                                plan,
                            );
                        }
                    }
                    for col in 0..kappa {
                        let mut c0_lo = [0u64; R128_D];
                        let mut c0_hi = [0u64; R128_D];
                        let mut c1_lo = [0u64; R128_D];
                        let mut c1_hi = [0u64; R128_D];
                        for row in 0..kappa {
                            let m_adj = &mat[row * kappa + col][r];
                            unsafe {
                                talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                    &mut c0_lo,
                                    &mut c0_hi,
                                    m_adj,
                                    &a0_ntt[row],
                                );
                                talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                    &mut c1_lo,
                                    &mut c1_hi,
                                    m_adj,
                                    &a1_ntt[row],
                                );
                            }
                        }
                        let d0 = &mut res_c0[col][r];
                        let d1 = &mut res_c1[col][r];
                        for i in 0..R128_D {
                            d0[i] = reduce_ifma_acc(c0_lo[i], c0_hi[i], plan.p, plan.c);
                            d1[i] = reduce_ifma_acc(c1_lo[i], c1_hi[i], plan.p, plan.c);
                        }
                        unsafe {
                            talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(d0, plan);
                            talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(d1, plan);
                        }
                    }
                }
                let mut out = vec![[Q64Ext::ZERO; R128_D]; kappa];
                for col in 0..kappa {
                    for i in 0..R128_D {
                        out[col][i] = Q64Ext {
                            c0: crt_ifma3_to_q(
                                res_c0[col][0][i],
                                res_c0[col][1][i],
                                res_c0[col][2][i],
                            ),
                            c1: crt_ifma3_to_q(
                                res_c1[col][0][i],
                                res_c1[col][1][i],
                                res_c1[col][2][i],
                            ),
                        };
                    }
                }
                return out;
            }
        }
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
        if let Some(key) = self.flat_stream {
            return flat_expand_transpose_q64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                self.n_polys,
                alpha_flat,
            );
        }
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
            let pairs: Vec<_> = if prev.len() >= 8 {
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
        if let Some(key) = self.flat_stream {
            assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
            return flat_expand_transpose_split_q64(
                key,
                &self.ntt,
                &self.ifma_ntt,
                self.kappa,
                self.n_polys / 2,
                alpha_left,
                alpha_right,
            );
        }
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
            let pairs: Vec<_> = if prev.len() >= 8 {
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

    /// Fused Dual-NTT leaf contraction across all `kappa` rows:
    /// computes `sum_{k=0}^{kappa-1} <aks[k] * eq_coeff mod (Y^128+1), cur[k]>`
    /// as `<eq_coeff, sum_k aks[k]^adj * cur[k]>` with only 6 inverse NTT pairs total!
    fn eval_leaf_ntt_dot(
        &self,
        aks: &[[Q64Ext; R128_D]],
        cur: &[[Q64Ext; R128_D]],
        eq_coeff: &[Q64Ext],
    ) -> Q64Ext {
        #[cfg(target_arch = "x86_64")]
        if talon_math::arch::avx512::has_avx512_ifma() && aks.len() <= 16 {
            let mut c0_r = [[0u64; R128_D]; 3];
            let mut c1_r = [[0u64; R128_D]; 3];
            let mut a0 = [0u64; R128_D];
            let mut a1 = [0u64; R128_D];
            let mut b0 = [0u64; R128_D];
            let mut b1 = [0u64; R128_D];
            for r in 0..3 {
                let plan = &self.ifma_ntt.plans[r];
                let mut c0_lo = [0u64; R128_D];
                let mut c0_hi = [0u64; R128_D];
                let mut c1_lo = [0u64; R128_D];
                let mut c1_hi = [0u64; R128_D];
                for k in 0..aks.len() {
                    a0[0] = centered_q64_to_ifma_p(aks[k][0].c0, plan.p);
                    a1[0] = centered_q64_to_ifma_p(aks[k][0].c1, plan.p);
                    for t in 1..R128_D {
                        let neg = aks[k][R128_D - t].neg();
                        a0[t] = centered_q64_to_ifma_p(neg.c0, plan.p);
                        a1[t] = centered_q64_to_ifma_p(neg.c1, plan.p);
                    }
                    for t in 0..R128_D {
                        b0[t] = centered_q64_to_ifma_p(cur[k][t].c0, plan.p);
                        b1[t] = centered_q64_to_ifma_p(cur[k][t].c1, plan.p);
                    }
                    unsafe {
                        talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut a0, plan);
                        talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut a1, plan);
                        talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut b0, plan);
                        talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut b1, plan);
                        // c0 += a0*b0 + 2*a1*b1, c1 += a0*b1 + a1*b0
                        talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                            &mut c0_lo, &mut c0_hi, &a0, &b0,
                        );
                        talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                            &mut c0_lo, &mut c0_hi, &a1, &b1,
                        );
                        talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                            &mut c0_lo, &mut c0_hi, &a1, &b1,
                        );
                        talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                            &mut c1_lo, &mut c1_hi, &a0, &b1,
                        );
                        talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                            &mut c1_lo, &mut c1_hi, &a1, &b0,
                        );
                    }
                }
                for i in 0..R128_D {
                    c0_r[r][i] = reduce_ifma_acc(c0_lo[i], c0_hi[i], plan.p, plan.c);
                    c1_r[r][i] = reduce_ifma_acc(c1_lo[i], c1_hi[i], plan.p, plan.c);
                }
                unsafe {
                    talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(&mut c0_r[r], plan);
                    talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(&mut c1_r[r], plan);
                }
            }
            let mut dot = Q64ExtAcc::ZERO;
            for i in 0..R128_D {
                let prod = Q64Ext {
                    c0: crt_ifma3_to_q(c0_r[0][i], c0_r[1][i], c0_r[2][i]),
                    c1: crt_ifma3_to_q(c1_r[0][i], c1_r[1][i], c1_r[2][i]),
                };
                dot.add_mul(eq_coeff[i], prod);
            }
            return dot.finalize();
        }
        let mut c0_ll_1 = [0u64; R128_D];
        let mut c0_ll_2 = [0u64; R128_D];
        let mut c0_md_1 = [0u64; R128_D];
        let mut c0_md_2 = [0u64; R128_D];
        let mut c0_hh_1 = [0u64; R128_D];
        let mut c0_hh_2 = [0u64; R128_D];
        let mut c1_ll_1 = [0u64; R128_D];
        let mut c1_ll_2 = [0u64; R128_D];
        let mut c1_md_1 = [0u64; R128_D];
        let mut c1_md_2 = [0u64; R128_D];
        let mut c1_hh_1 = [0u64; R128_D];
        let mut c1_hh_2 = [0u64; R128_D];

        for k in 0..aks.len() {
            let mut ak_adj = [Q64Ext::ZERO; R128_D];
            ak_adj[0] = aks[k][0];
            for t in 1..R128_D {
                ak_adj[t] = aks[k][R128_D - t].neg();
            }
            let a = self.ntt_ext_poly(&ak_adj);
            let b = self.ntt_ext_poly(&cur[k]);

            for s in 0..R128_D {
                // p1 (Goldilocks)
                let (a0l, a0h, a1l, a1h) = (a[0][s], a[2][s], a[4][s], a[6][s]);
                let (b0l, b0h, b1l, b1h) = (b[0][s], b[2][s], b[4][s], b[6][s]);
                let t_ll = gl_mul_nc(a1l, b1l);
                c0_ll_1[s] = gl_add_nc(
                    c0_ll_1[s],
                    gl_add_nc(gl_mul_nc(a0l, b0l), gl_add_nc(t_ll, t_ll)),
                );
                let t_md = gl_add_nc(gl_mul_nc(a1l, b1h), gl_mul_nc(a1h, b1l));
                c0_md_1[s] = gl_add_nc(
                    c0_md_1[s],
                    gl_add_nc(
                        gl_add_nc(gl_mul_nc(a0l, b0h), gl_mul_nc(a0h, b0l)),
                        gl_add_nc(t_md, t_md),
                    ),
                );
                let t_hh = gl_mul_nc(a1h, b1h);
                c0_hh_1[s] = gl_add_nc(
                    c0_hh_1[s],
                    gl_add_nc(gl_mul_nc(a0h, b0h), gl_add_nc(t_hh, t_hh)),
                );
                c1_ll_1[s] = gl_add_nc(
                    c1_ll_1[s],
                    gl_add_nc(gl_mul_nc(a0l, b1l), gl_mul_nc(a1l, b0l)),
                );
                c1_md_1[s] = gl_add_nc(
                    c1_md_1[s],
                    gl_add_nc(
                        gl_add_nc(gl_mul_nc(a0l, b1h), gl_mul_nc(a0h, b1l)),
                        gl_add_nc(gl_mul_nc(a1l, b0h), gl_mul_nc(a1h, b0l)),
                    ),
                );
                c1_hh_1[s] = gl_add_nc(
                    c1_hh_1[s],
                    gl_add_nc(gl_mul_nc(a0h, b1h), gl_mul_nc(a1h, b0h)),
                );

                // p2 (Solinas-2)
                let (a0l, a0h, a1l, a1h) = (a[1][s], a[3][s], a[5][s], a[7][s]);
                let (b0l, b0h, b1l, b1h) = (b[1][s], b[3][s], b[5][s], b[7][s]);
                let t_ll = p2_mul_nc(a1l, b1l);
                c0_ll_2[s] = p2_add_nc(
                    c0_ll_2[s],
                    p2_add_nc(p2_mul_nc(a0l, b0l), p2_add_nc(t_ll, t_ll)),
                );
                let t_md = p2_add_nc(p2_mul_nc(a1l, b1h), p2_mul_nc(a1h, b1l));
                c0_md_2[s] = p2_add_nc(
                    c0_md_2[s],
                    p2_add_nc(
                        p2_add_nc(p2_mul_nc(a0l, b0h), p2_mul_nc(a0h, b0l)),
                        p2_add_nc(t_md, t_md),
                    ),
                );
                let t_hh = p2_mul_nc(a1h, b1h);
                c0_hh_2[s] = p2_add_nc(
                    c0_hh_2[s],
                    p2_add_nc(p2_mul_nc(a0h, b0h), p2_add_nc(t_hh, t_hh)),
                );
                c1_ll_2[s] = p2_add_nc(
                    c1_ll_2[s],
                    p2_add_nc(p2_mul_nc(a0l, b1l), p2_mul_nc(a1l, b0l)),
                );
                c1_md_2[s] = p2_add_nc(
                    c1_md_2[s],
                    p2_add_nc(
                        p2_add_nc(p2_mul_nc(a0l, b1h), p2_mul_nc(a0h, b1l)),
                        p2_add_nc(p2_mul_nc(a1l, b0h), p2_mul_nc(a1h, b0l)),
                    ),
                );
                c1_hh_2[s] = p2_add_nc(
                    c1_hh_2[s],
                    p2_add_nc(p2_mul_nc(a0h, b1h), p2_mul_nc(a1h, b0h)),
                );
            }
        }

        self.ntt.inverse_p1(&mut c0_ll_1);
        self.ntt.inverse_p2(&mut c0_ll_2);
        self.ntt.inverse_p1(&mut c0_md_1);
        self.ntt.inverse_p2(&mut c0_md_2);
        self.ntt.inverse_p1(&mut c0_hh_1);
        self.ntt.inverse_p2(&mut c0_hh_2);
        self.ntt.inverse_p1(&mut c1_ll_1);
        self.ntt.inverse_p2(&mut c1_ll_2);
        self.ntt.inverse_p1(&mut c1_md_1);
        self.ntt.inverse_p2(&mut c1_md_2);
        self.ntt.inverse_p1(&mut c1_hh_1);
        self.ntt.inverse_p2(&mut c1_hh_2);

        let shift32 = 1u64 << 32;
        let shift64 = 59u64; // 2^64 == 59 (mod q)
        let mut acc = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            let c0 = q_add(
                q_add(
                    crt_p1_p2_to_q(c0_ll_1[i], c0_ll_2[i]),
                    q_mul(crt_p1_p2_to_q(c0_md_1[i], c0_md_2[i]), shift32),
                ),
                q_mul(crt_p1_p2_to_q(c0_hh_1[i], c0_hh_2[i]), shift64),
            );
            let c1 = q_add(
                q_add(
                    crt_p1_p2_to_q(c1_ll_1[i], c1_ll_2[i]),
                    q_mul(crt_p1_p2_to_q(c1_md_1[i], c1_md_2[i]), shift32),
                ),
                q_mul(crt_p1_p2_to_q(c1_hh_1[i], c1_hh_2[i]), shift64),
            );
            acc.add_mul(eq_coeff[i], Q64Ext { c0, c1 });
        }
        acc.finalize()
    }

    /// Verifier MLE `(A^T alpha)~(r)` (zero-NTT flat contraction in `FlatMsIs`, Lemma 2.5 $O(\log N)$ in `TreeVsis`).
    pub fn eval_transpose_at_q64(&self, alpha_flat: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        if let Some(key) = self.flat_stream {
            let (aks, cur, eq_coeff) =
                flat_eval_transpose_parts(key, self.kappa, self.n_polys, alpha_flat, r);
            return self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff);
        }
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
        let eq_leaf = build_eq_table_q64_lsb(r_leaf);
        let eq_coeff = build_eq_table_q64_lsb(r_coeff);
        let comb_row = |k: usize| -> [Q64Ext; R128_D] {
            let mut ak = [Q64Ext::ZERO; R128_D];
            let row_off = k * self.leaf_polys;
            #[cfg(target_arch = "x86_64")]
            let done_avx = if talon_math::arch::avx512::has_avx512_q64() {
                unsafe {
                    talon_math::arch::avx512::x86::q64_leaf_comb_avx512(
                        &self.leaf_a_ext[row_off..row_off + self.leaf_polys],
                        &eq_leaf,
                        &mut ak,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx = false;
            if !done_avx {
                let mut a_comb = [Q64ExtAcc::ZERO; R128_D];
                for j in 0..self.leaf_polys {
                    let ej = eq_leaf[j];
                    let raw = &self.leaf_a[row_off + j].raw_q;
                    for i in 0..R128_D {
                        a_comb[i].add_scaled_u64(ej, raw[i]);
                    }
                }
                for i in 0..R128_D {
                    ak[i] = a_comb[i].finalize();
                }
            }
            ak
        };
        let aks: Vec<[Q64Ext; R128_D]> = if self.leaf_polys >= 512 {
            par_map_range(kappa, comb_row)
        } else {
            (0..kappa).map(comb_row).collect()
        };
        self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff)
    }

    /// Split-root verifier MLE for `[B_left^T alpha_left, B_right^T alpha_right]`!
    pub fn eval_transpose_split_at_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        r: &[Q64Ext],
    ) -> Q64Ext {
        if let Some(key) = self.flat_stream {
            assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
            let (aks, cur, eq_coeff) = flat_eval_transpose_split_parts(
                key,
                self.kappa,
                self.n_polys,
                alpha_left,
                alpha_right,
                r,
            );
            return self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff);
        }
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
        let comb_row = |k: usize| -> [Q64Ext; R128_D] {
            let mut ak = [Q64Ext::ZERO; R128_D];
            let row_off = k * self.leaf_polys;
            #[cfg(target_arch = "x86_64")]
            let done_avx = if talon_math::arch::avx512::has_avx512_q64() {
                unsafe {
                    talon_math::arch::avx512::x86::q64_leaf_comb_avx512(
                        &self.leaf_a_ext[row_off..row_off + self.leaf_polys],
                        &eq_leaf,
                        &mut ak,
                    );
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx = false;
            if !done_avx {
                let mut a_comb = [Q64ExtAcc::ZERO; R128_D];
                for j in 0..self.leaf_polys {
                    let ej = eq_leaf[j];
                    let raw = &self.leaf_a[row_off + j].raw_q;
                    for i in 0..R128_D {
                        a_comb[i].add_scaled_u64(ej, raw[i]);
                    }
                }
                for i in 0..R128_D {
                    ak[i] = a_comb[i].finalize();
                }
            }
            ak
        };
        let aks: Vec<[Q64Ext; R128_D]> = if self.leaf_polys >= 512 {
            par_map_range(kappa, comb_row)
        } else {
            (0..kappa).map(comb_row).collect()
        };
        self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff)
    }
}

