//! Core multi-stage KN-reset Kestrel PCS engine over $q = 2^{64} - 59$ and $R_q = \Z_q[Y]/(Y^{128} + 1)$.

use std::sync::{Arc, OnceLock};

use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_map_range};
use talon_math::field::goldilocks::{gl_add_nc, gl_canon, gl_from_i64, gl_mul_nc, GOLDILOCKS_P};
use talon_math::field::q64::{
    build_eq_table_q64_lsb, challenge_q64_ext, challenge_q64_ext_vec, crt_p1_p2_to_q,
    eval_eq_q64_lsb, negacyclic_adjoint_poly_q, p2_add_nc, p2_from_i64, p2_mul_nc,
    prove_deg2_q64_small, q_add, q_canon, q_inv, q_mul, q_neg, q_reduce128, q_sub,
    q_to_centered_i64, verify_deg2_q64, Challenge128, DualNegacyclicNtt128, Q64Ext, Q64ExtAcc,
    SumcheckProofDeg2Q64, Q64_P, R128_D, R128_LOG_D,
};
use talon_math::kn::bin1::{
    Bin1Proj256, Bin1Proj2Level, BIN1_2L_EXTRACTION_FACTOR, BIN1_2L_NORM_SQ_NUM, BIN1_OUT,
};
use talon_math::kn::flat::{
    absorb_kn_y, dot_eta_y, kn_y_wire_bytes, l2_norm_sq_i64, Kn32x32, KnProjection,
    KN_2LEVEL_THRESHOLD, KN_OUT,
};
use talon_math::ring::ifma_ntt::{centered_q64_to_ifma_p, IfmaCrtNtt128};
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::{
    crt_ifma2_to_q, crt_ifma3_to_q, ifma_p_to_centered_i64, reduce_ifma_acc,
};
use talon_math::transcript::{FastPrng, Transcript};
use talon_math::wire::{golomb_rice_i64_bytes, packed_signed_bytes};

use crate::compact32_tail::{
    precommit_compact32_tail, prove_compact32_tail, verify_compact32_tail,
    verify_precommit_compact32_tail, Compact32PreCommit, Compact32TailParams, Compact32TailProof,
};
use crate::compact_tail::{
    core_svp_bits_generic, precommit_compact_tail, prove_compact_tail, verify_compact_tail,
    verify_precommit_compact_tail, CompactPreCommit, CompactTailParams, CompactTailProof,
};
use crate::error::VerifyError;
use crate::ultra_tail::{
    precommit_ultra_tail, prove_ultra_tail, verify_precommit_ultra_tail, verify_ultra_tail,
    UltraPreCommit, UltraTailParams, UltraTailProof,
};

fn shared_ifma_ntt() -> Arc<IfmaCrtNtt128> {
    static CELL: OnceLock<Arc<IfmaCrtNtt128>> = OnceLock::new();
    Arc::clone(CELL.get_or_init(|| Arc::new(IfmaCrtNtt128::new())))
}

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
///
/// Exact BKZ Core-SVP security depends on the extracted norm $\beta_{\mathrm{ext}}$
/// (see [`KestrelParams::core_svp_bits`] and [`KestrelParams::recommended_profile`]):
/// - Under flat $d=1$ KN ($\log_2 \beta_{\mathrm{ext}} \approx 26.5$):
///   `Profile128` ($\kappa=4$) $\approx$ 129b cl / 117b PQ;
///   `Profile160` ($\kappa=5$) $\approx$ 177b cl / 160b PQ;
///   `Profile192` ($\kappa=6$) $\approx$ 226b cl / 205b PQ.
/// - Under 2-level composed KN (`Kn2Level`, $\log_2 \beta_{\mathrm{ext}} \approx 29.1\text{--}29.7$ at $M = 2^{24}\text{--}2^{28}$):
///   `Profile128` ($\kappa=4$) $\approx$ 93–98b cl / 84–89b PQ;
///   `Profile160` ($\kappa=5$) $\approx$ **128–135b cl / 116–123b PQ**;
///   `Profile192` ($\kappa=6$) $\approx$ **166–175b cl / 151–159b PQ**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KestrelProfile {
    /// $\kappa = 4$ ($n_{\mathrm{SIS}} = 512$, `4.0 KiB`/node).
    Profile128,
    /// $\kappa = 5$ ($n_{\mathrm{SIS}} = 640$, `5.0 KiB`/node).
    Profile160,
    /// $\kappa = 6$ ($n_{\mathrm{SIS}} = 768$, `6.0 KiB`/node).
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
        let r = (rem as u8) as i8 as i64;
        d[l] = r;
        rem = (rem - r as i128) >> 8;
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
        let r = (rem as u8) as i8 as i64;
        out[l] = r;
        rem = (rem - r as i128) >> 8;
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

/// Constant 3-coordinate LSB gadget evaluation point `(r_0, r_1, r_2)` and scale factor `C`
/// such that for any base-`2^8` decomposed `F_q` polynomial `w[l * L + i] = d_l(f[i])` (`l = 0..8`):
/// `w~(r_poly || [r_0, r_1, r_2]) == C * f~(r_poly)`.
pub const fn gadget_b8_point_q64() -> ([Q64Ext; 3], Q64Ext) {
    let inv0 = q_inv((1u64 << 8) + 1);
    let inv1 = q_inv((1u64 << 16) + 1);
    let inv2 = q_inv((1u64 << 32) + 1);
    let r0 = Q64Ext::from_base(q_mul(1u64 << 8, inv0));
    let r1 = Q64Ext::from_base(q_mul(1u64 << 16, inv1));
    let r2 = Q64Ext::from_base(q_mul(1u64 << 32, inv2));
    let c = Q64Ext::from_base(q_mul(q_mul(inv0, inv1), inv2));
    ([r0, r1, r2], c)
}

/// Constant 4-coordinate LSB gadget evaluation point `(r_0, r_1, r_2, r_3)` and scale factor `C_ext`
/// such that for any base-`2^8` decomposed `F_{q^2}` polynomial `w[l * L + i]` (`l = 0..8` for `c0`,
/// `l = 8..16` for `c1`): `w~(r_poly || [r_0, r_1, r_2, r_3]) == C_ext * f~(r_poly)`.
pub const fn gadget_b8_point_ext2() -> ([Q64Ext; 4], Q64Ext) {
    let ([r0, r1, r2], c_base) = gadget_b8_point_q64();
    let r3 = Q64Ext { c0: 2, c1: q_neg(1) };
    let u_minus_1 = Q64Ext { c0: q_neg(1), c1: 1 };
    let c_ext = c_base.mul(u_minus_1);
    ([r0, r1, r2, r3], c_ext)
}

/// Decompose a base-field `F_q` polynomial of length `L` into `8 * L` signed bytes in `[-128, 128]`
/// laid out as limb-major `w[l * L + i] = d_l(f[i])` for `l = 0..8`.
pub fn decompose_q64_poly_b8(vals: &[u64]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; KR_ELL_G * len];
    if len >= 16_384 {
        let n_chunks = 64usize.min(len / 4096).max(1);
        let chunk_sz = len.div_ceil(n_chunks);
        let chunks: Vec<[Vec<i64>; KR_ELL_G]> = par_map_range(n_chunks, |ci| {
            let start = ci * chunk_sz;
            let end = (start + chunk_sz).min(len);
            let cnt = end.saturating_sub(start);
            let mut limbs: [Vec<i64>; KR_ELL_G] = std::array::from_fn(|_| vec![0i64; cnt]);
            for i in 0..cnt {
                let ds = gadget_decompose_q64_b8(vals[start + i]);
                for l in 0..KR_ELL_G {
                    limbs[l][i] = ds[l];
                }
            }
            limbs
        });
        par_for_chunks_mut(&mut w, len, |l, dst| {
            let mut off = 0usize;
            for ch in &chunks {
                let sl = &ch[l];
                dst[off..off + sl.len()].copy_from_slice(sl);
                off += sl.len();
            }
        });
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let ds = gadget_decompose_q64_b8(v);
            for l in 0..KR_ELL_G {
                w[l * len + i] = ds[l];
            }
        }
    }
    w
}

/// Decompose an `F_{q^2}` polynomial of length `L` into `16 * L` signed bytes in `[-128, 128]`
/// laid out as `w[l * L + i] = d_l(c0)` (`l = 0..8`) and `w[(8 + l) * L + i] = d_l(c1)`.
pub fn decompose_q64_ext_poly_b8(vals: &[Q64Ext]) -> Vec<i64> {
    let len = vals.len();
    let mut w = vec![0i64; 2 * KR_ELL_G * len];
    for (i, &v) in vals.iter().enumerate() {
        let d0 = gadget_decompose_q64_b8(v.c0);
        let d1 = gadget_decompose_q64_b8(v.c1);
        for l in 0..KR_ELL_G {
            w[l * len + i] = d0[l];
            w[(KR_ELL_G + l) * len + i] = d1[l];
        }
    }
    w
}

/// Prebuild doubled `[-b || +b]` arrays for zero-branch AVX-512 negacyclic `Q64Ext` convolution.
#[inline]
fn build_doubled_q64ext(b: &[Q64Ext]) -> ([u64; 2 * R128_D], [u64; 2 * R128_D]) {
    debug_assert_eq!(b.len(), R128_D);
    let mut c0 = [0u64; 2 * R128_D];
    let mut c1 = [0u64; 2 * R128_D];
    for i in 0..R128_D {
        let nb = b[i].neg();
        c0[i] = nb.c0;
        c1[i] = nb.c1;
        c0[R128_D + i] = b[i].c0;
        c1[R128_D + i] = b[i].c1;
    }
    (c0, c1)
}

/// Compute `<a * b mod (Y^128 + 1), target>` over `Q64Ext` using 8-wide AVX-512 when available.
#[inline]
fn negacyclic_conv_dot_q64ext(
    a: &[Q64Ext; R128_D],
    b: &[Q64Ext],
    b_ext_c0: &[u64; 2 * R128_D],
    b_ext_c1: &[u64; 2 * R128_D],
    target: &[Q64Ext; R128_D],
) -> Q64Ext {
    #[cfg(target_arch = "x86_64")]
    if talon_math::arch::avx512::has_avx512_q64() {
        return unsafe {
            talon_math::arch::avx512::x86::q64ext_negacyclic_conv_dot_avx512(
                a, b_ext_c0, b_ext_c1, target,
            )
        };
    }
    let _ = (b_ext_c0, b_ext_c1);
    let mut conv = [Q64ExtAcc::ZERO; R128_D];
    for shift in 0..R128_D {
        let av = a[shift];
        if av.is_zero() {
            continue;
        }
        let split = R128_D - shift;
        for c in 0..split {
            conv[c + shift].add_mul(av, b[c]);
        }
        let neg_av = av.neg();
        for c in split..R128_D {
            conv[c - split].add_mul(neg_av, b[c]);
        }
    }
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..R128_D {
        acc.add_mul(conv[i].finalize(), target[i]);
    }
    acc.finalize()
}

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
}

impl Q64TreeAjtai {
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
            ifma_ntt: Arc::clone(&self.ifma_ntt),
            leaf_a: self.leaf_a.clone(),
            leaf_a_ifma: self.leaf_a_ifma.as_ref().map(Arc::clone),
            leaf_a_ext: self.leaf_a_ext.clone(),
            m0: self.m0[..sub_depth].to_vec(),
            m0_ifma_fwd: self.m0_ifma_fwd.as_ref().map(|v| v[..sub_depth].to_vec()),
            m0_ifma_adj: self.m0_ifma_adj.as_ref().map(|v| v[..sub_depth].to_vec()),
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

/// Tail compression backend for $\Kestrel$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailMode {
    /// Original single-modulus $q_{64} = 2^{64} - 59$ 1-tier Tree-Ajtai tail (`~96 KiB`).
    Q64,
    /// Pure-$\KN(32, 32)$ 1-shot strict 36-bit limb-bridge tail (`~75–81 KiB`, zero resampling).
    Compact36,
    /// Hybrid $\KN$-outer / `Theorem A.7` `Bin_1`-tail 32-bit limb-bridge tail (`~57–60 KiB`, native `u64`).
    Compact32,
    /// Ultra-compact pure-Module-SIS 32-bit tail: 8-slot Ring-CRT sumcheck, arbitrary-integer
    /// flat Ajtai geometry, balanced base-41 digits, and 2-level outer $\mathrm{Bin}_1^{(2)}$ (`~46–47 KiB`).
    Ultra,
}

/// Public parameters of Multi-Stage KN-Reset $\Kestrel$ PCS.
#[derive(Clone)]
pub struct KestrelParams {
    pub profile: KestrelProfile,
    pub tail_mode: TailMode,
    pub kn2_threshold: usize,
    pub m_len: usize,
    pub mu: usize,
    pub ntt: Arc<DualNegacyclicNtt128>,
    pub stages: Vec<KestrelStageParams>,
    pub tail: KestrelTailParams,
    /// Present when `tail_mode == TailMode::Compact36` and `!stages.is_empty()`.
    pub compact_tail: Option<CompactTailParams>,
    /// Present when `tail_mode == TailMode::Compact32` and `!stages.is_empty()`.
    pub compact32_tail: Option<Compact32TailParams>,
    /// Present when `tail_mode == TailMode::Ultra` and `!stages.is_empty()`.
    pub ultra_tail: Option<UltraTailParams>,
    /// Optional Stage-1 Deferred KN bound (`Some(beta_1)` enables $\Pi_{\mathrm{reset}}^{(1)}$).
    pub stage1_kn_beta: Option<u128>,
}

impl KestrelParams {
    /// Setup multi-stage KN-reset $\Kestrel$ with the original single-modulus $q_{64}$ tail.
    pub fn setup(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(seed, m_len, profile, stage1_ell_w, stage1_kn_beta, TailMode::Q64)
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with the 1-shot strict pure-$\KN(32, 32)$ 36-bit tail.
    pub fn setup_compact(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Compact36,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with the `~58 KiB` 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail.
    pub fn setup_compact32(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Compact32,
        )
    }

    /// Setup multi-stage $\Kestrel$ with the `~47 KiB` ultra-compact pure-Module-SIS tail (`TailMode::Ultra`).
    pub fn setup_ultra(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Ultra,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ for witness length `m_len` (power of 2, `>= 2^12`)
    /// with an explicit [`TailMode`].
    pub fn setup_with_tail_mode(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
    ) -> Self {
        assert!(m_len.is_power_of_two() && m_len >= 4096);
        let mu = m_len.trailing_zeros() as usize;
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let kn2_threshold = KN_2LEVEL_THRESHOLD;
        let stop_polys = if matches!(requested_tail_mode, TailMode::Compact32 | TailMode::Ultra) {
            if m_len / R128_D <= 4096 {
                1024usize
            } else {
                4096usize
            }
        } else {
            1024usize
        };
        let (min_cl, min_pq) = match profile {
            KestrelProfile::Profile128 => (128.0, 116.0),
            KestrelProfile::Profile160 => (141.0, 128.0),
            KestrelProfile::Profile192 => (160.0, 145.0),
        };

        let mut cur_polys = m_len / R128_D;
        let mut stages = Vec::new();
        let mut st_idx = 0usize;

        while cur_polys > stop_polys {
            let ell_w = if st_idx == 0 { stage1_ell_w } else { 2 };
            // In Compact32 / Ultra mode, pick per-stage minimal kappa_i for st_idx > 0 while maintaining full profile security!
            let stage_profile = if matches!(requested_tail_mode, TailMode::Compact32 | TailMode::Ultra) && st_idx > 0 {
                let mut chosen = profile;
                for cand in [
                    KestrelProfile::Profile128,
                    KestrelProfile::Profile160,
                    KestrelProfile::Profile192,
                ] {
                    if cand.kappa() > profile.kappa() {
                        continue;
                    }
                    let lay_c = KestrelStageLayout::choose(cur_polys, cand, ell_w);
                    let ef = if lay_c.out_polys <= stop_polys {
                        4u128 // Handoff directly to Bin1Proj256 (3.35x extraction!)
                    } else if requested_tail_mode == TailMode::Ultra {
                        BIN1_2L_EXTRACTION_FACTOR
                    } else {
                        KnProjection::extraction_factor_with_threshold(
                            lay_c.active_polys * R128_D,
                            kn2_threshold,
                        )
                    };
                    let ext = 8u128 * 12 * ef * lay_c.beta_next;
                    let (pq, cl) =
                        core_svp_bits_generic(cand.kappa() * R128_D, (ext as f64).log2(), 64.0);
                    if cl >= min_cl && pq >= min_pq {
                        chosen = cand;
                        break;
                    }
                }
                chosen
            } else {
                profile
            };
            let stage_kappa = stage_profile.kappa();
            let layout = KestrelStageLayout::choose(cur_polys, stage_profile, ell_w);
            if layout.out_polys >= cur_polys {
                break;
            }
            let a_max_leaf = if st_idx == 0 && stage1_ell_w == 1 {
                512usize.min(layout.r_i)
            } else {
                128usize.min(layout.r_i)
            };
            let b_max_leaf = 128usize.min((layout.t_block.size / 2).max(1));
            let a_tree = Q64TreeAjtai::setup_with_leaf_polys(
                Arc::clone(&ntt),
                seed,
                0xA100_0000 + (st_idx as u64) * 3,
                stage_kappa,
                layout.r_i,
                a_max_leaf,
            );
            let b_tree = Q64TreeAjtai::setup_with_leaf_polys(
                Arc::clone(&ntt),
                seed,
                0xA100_0000 + (st_idx as u64) * 3 + 1,
                stage_kappa,
                layout.t_block.size,
                b_max_leaf,
            );
            let b_tree_b = layout.tb_block.map(|tb| {
                let bb_max_leaf = 128usize.min((tb.size / 2).max(1));
                Q64TreeAjtai::setup_with_leaf_polys(
                    Arc::clone(&ntt),
                    seed,
                    0xA100_0000 + (st_idx as u64) * 3 + 2,
                    stage_kappa,
                    tb.size,
                    bb_max_leaf,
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
        let kappa = profile.kappa();
        // Always have at least 1 two-tier stage if `m_len >= 2^{14}`? Wait: for small `m_len` (e.g. `2^{16}` = 512p),
        // `cur_polys = 512 <= 1024`, so going straight to the 1-tier Tree-Ajtai tail works cleanly too!
        // For `m_len >= 2^{18}` (2048p+), `stages` has >= 1 stage (`2^{24}` has 3 stages, `2^{26}` has 4 stages!).

        // Build 1-tier Tree-Ajtai tail reducing `cur_polys` -> `<= KR_TAIL_TARGET_LEAF_POLYS` via 4-way / 2-way folds.
        let tail_tree = Q64TreeAjtai::setup_with_leaf_polys(
            Arc::clone(&ntt),
            seed,
            0x7A11_0000,
            kappa,
            cur_polys,
            KR_TAIL_TARGET_LEAF_POLYS.min(cur_polys),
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

        let tail_mode = if stages.is_empty() {
            TailMode::Q64
        } else {
            requested_tail_mode
        };

        let compact_tail = if tail_mode == TailMode::Compact36 {
            Some(CompactTailParams::setup(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
            ))
        } else {
            None
        };
        let compact32_tail = if tail_mode == TailMode::Compact32 {
            Some(Compact32TailParams::setup(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
            ))
        } else {
            None
        };
        let ultra_tail = if tail_mode == TailMode::Ultra {
            Some(UltraTailParams::setup(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
            ))
        } else {
            None
        };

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
            tail_mode,
            kn2_threshold,
            m_len,
            mu,
            ntt,
            stages,
            tail,
            compact_tail,
            compact32_tail,
            ultra_tail,
            stage1_kn_beta,
        }
    }

    /// Formally extracted MSIS norm bound over $q_{64}$ (`beta_ext = max(8*T*ext_fac*beta_i, ...)`).
    pub fn extracted_msis_norm(&self) -> u128 {
        let mut mx = if self.tail_mode == TailMode::Q64 {
            8u128 * 12 * self.tail.leaf_beta
        } else {
            0u128
        };
        for (idx, st) in self.stages.iter().enumerate() {
            let ext_fac = if matches!(self.tail_mode, TailMode::Compact32 | TailMode::Ultra)
                && idx + 1 == self.stages.len()
            {
                4u128
            } else if self.tail_mode == TailMode::Ultra {
                BIN1_2L_EXTRACTION_FACTOR
            } else {
                KnProjection::extraction_factor_with_threshold(
                    st.layout.active_polys * R128_D,
                    self.kn2_threshold,
                )
            };
            let v = 8u128 * 12 * ext_fac * st.layout.beta_next;
            if v > mx {
                mx = v;
            }
        }
        if self.tail_mode == TailMode::Q64 {
            for &rb in &self.tail.round_betas {
                let v = 40u128 * 12 * rb;
                if v > mx {
                    mx = v;
                }
            }
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ext_fac = KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let v = 2u128 * ext_fac * b1;
            if v > mx {
                mx = v;
            }
        }
        mx
    }

    /// Estimate exact BKZ Core-SVP `(pq_bits, classical_bits)` security across every outer $q_{64}$
    /// stage (using each stage's own rank $\kappa_i$) and any compact small-modulus tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for (idx, st) in self.stages.iter().enumerate() {
            let ef = if matches!(self.tail_mode, TailMode::Compact32 | TailMode::Ultra)
                && idx + 1 == self.stages.len()
            {
                4u128
            } else if self.tail_mode == TailMode::Ultra {
                BIN1_2L_EXTRACTION_FACTOR
            } else {
                KnProjection::extraction_factor_with_threshold(
                    st.layout.active_polys * R128_D,
                    self.kn2_threshold,
                )
            };
            let ext = 8u128 * 12 * ef * st.layout.beta_next;
            let (pq, cl) =
                core_svp_bits_generic(st.layout.kappa * R128_D, (ext.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if self.tail_mode == TailMode::Q64 {
            let mut mx = 8u128 * 12 * self.tail.leaf_beta;
            for &rb in &self.tail.round_betas {
                mx = mx.max(40u128 * 12 * rb);
            }
            let (pq, cl) =
                core_svp_bits_generic(self.profile.kappa() * R128_D, (mx.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ef = KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let ext = 2u128 * ef * b1;
            let (pq, cl) =
                core_svp_bits_generic(self.profile.kappa() * R128_D, (ext.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ct) = &self.compact_tail {
            let (pq, cl) = ct.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ct32) = &self.compact32_tail {
            let (pq, cl) = ct32.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ut) = &self.ultra_tail {
            let (pq, cl) = ut.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if min_pq.is_infinite() { (530.0, 584.0) } else { (min_pq, min_cl) }
    }

    /// Pick the smallest [`KestrelProfile`] ($\kappa \in \{4, 5, 6\}$) whose exact Core-SVP security
    /// (including `Kn2Level`'s `+2.32`-bit extraction factor whenever active) meets both
    /// `min_classical_bits` and `min_pq_bits`.
    pub fn recommended_profile(
        m_len: usize,
        stage1_ell_w: usize,
        min_classical_bits: f64,
        min_pq_bits: f64,
    ) -> KestrelProfile {
        let dummy_seed = [0u8; 32];
        for prof in [
            KestrelProfile::Profile128,
            KestrelProfile::Profile160,
            KestrelProfile::Profile192,
        ] {
            let p = Self::setup(&dummy_seed, m_len, prof, stage1_ell_w, None);
            let (pq, cl) = p.core_svp_bits();
            if cl >= min_classical_bits && pq >= min_pq_bits {
                return prof;
            }
        }
        KestrelProfile::Profile192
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
    /// Exact projection `y_{i+1} = Pi_{i+1} W_{i+1}` (`1024` for KN, `256` for `Bin1Proj2Level` in `Ultra`).
    pub y_next: Vec<i64>,
    /// Resampling nonce for outer 2-level $\mathrm{Bin}_1^{(2)}$ projection (`0` for non-`Ultra` modes).
    pub y_nonce: u16,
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
    /// Proofs for each 4-way / 2-way fold round in the 1-tier Tree-Ajtai tail (`TailMode::Q64`).
    pub tail_rounds: Vec<KestrelTailRoundProof>,
    /// Final leaf vector `W_leaf` (`TailMode::Q64`).
    pub leaf: Vec<i64>,
    /// Compact 36-bit pure-$\KN(32, 32)$ tail proof (`TailMode::Compact36`).
    pub compact_tail: Option<CompactTailProof>,
    /// Compact 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail proof (`TailMode::Compact32`).
    pub compact32_tail: Option<Compact32TailProof>,
    /// Ultra-compact pure-Module-SIS 32-bit tail proof (`TailMode::Ultra`).
    pub ultra_tail: Option<UltraTailProof>,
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
        if let Some(ct) = &self.compact_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let cbd = ct.wire_breakdown();
            b.tail_nodes_bytes = cbd.u_init_bytes + cbd.stage_nodes_bytes + cbd.leaf_nodes_bytes;
            b.tail_z_bytes = cbd.leaf_zs_bytes;
            b.tail_kn_bytes = cbd.y0_bytes + cbd.stage_kn_bytes;
            b.tail_sc_bytes = cbd.limb_bridge_bytes + cbd.stage_sc_bytes;
            b.leaf_bytes = cbd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + cbd.total_bytes;
            return b;
        }
        if let Some(ct32) = &self.compact32_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let cbd = ct32.wire_breakdown();
            b.tail_nodes_bytes = cbd.u_init_bytes + cbd.stage_nodes_bytes + cbd.leaf_nodes_bytes;
            b.tail_z_bytes = cbd.leaf_zs_bytes;
            b.tail_kn_bytes = cbd.y0_bytes + cbd.stage_kn_bytes;
            b.tail_sc_bytes = cbd.limb_bridge_bytes + cbd.stage_sc_bytes;
            b.leaf_bytes = cbd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + cbd.total_bytes;
            return b;
        }
        if let Some(ut) = &self.ultra_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let ubd = ut.wire_breakdown();
            b.tail_nodes_bytes = ubd.u_init_bytes + ubd.stage_nodes_bytes + ubd.leaf_nodes_bytes;
            b.tail_z_bytes = ubd.leaf_zs_bytes;
            b.tail_kn_bytes = ubd.y0_bytes + ubd.stage_kn_bytes;
            b.tail_sc_bytes = ubd.limb_bridge_bytes + ubd.stage_lifts_bytes + ubd.stage_sc_bytes;
            b.leaf_bytes = ubd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + ubd.total_bytes;
            return b;
        }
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

/// Compact streaming representation of `num_cols` one-hot binary polynomials of arity
/// `log2(t_len) + log2(k_len)` (flat index `(c << (log_t + log_k)) | (t << log_k) | k`),
/// implicitly zero-padded to `m_len >= num_cols * t_len * k_len`.
///
/// For each column `c in 0..num_cols` and cycle `t in 0..t_len`, `hot_indices[c][t]` holds
/// the hot address `k < k_len`, or `u8::MAX` if that `(c, t)` row is all-zero.
#[derive(Clone, Debug)]
pub struct SparseOneHotWitness {
    pub num_cols: usize,
    pub t_len: usize,
    pub k_len: usize,
    pub hot_indices: Vec<Vec<u8>>,
}

impl SparseOneHotWitness {
    /// Materialize the dense `i64` witness of length `m_len` (used only for small `m_len` or tests).
    pub fn to_dense_i64(&self, m_len: usize) -> Vec<i64> {
        let poly_len = self.t_len * self.k_len;
        assert!(self.num_cols * poly_len <= m_len);
        let mut w = vec![0i64; m_len];
        for c in 0..self.num_cols {
            let base = c * poly_len;
            let row = &self.hot_indices[c];
            for (t, &hk) in row.iter().enumerate() {
                if hk != u8::MAX {
                    w[base + t * self.k_len + (hk as usize)] = 1;
                }
            }
        }
        w
    }
}

/// Commit a 2-tier Stage-0 `SparseOneHotWitness` directly in zero-NTT coefficient domain,
/// bit-exact with `commit_2tier_stage(st, &witness.to_dense_i64(m_len))`.
fn commit_2tier_stage_one_hot(
    st: &KestrelStageParams,
    witness: &SparseOneHotWitness,
) -> (Q64SisNode, Vec<i64>, Vec<i64>) {
    let lay = &st.layout;
    let col_scalars = lay.r_i * R128_D;
    let col_ta_scalars = lay.kappa_a * KR_ELL_G * R128_D;
    let col_tb_scalars = lay.kappa_b_pad * KR_ELL_G * R128_D;
    let poly_scalars = witness.t_len * witness.k_len;
    assert!(witness.t_len.is_power_of_two() && witness.k_len.is_power_of_two());
    assert!(witness.k_len <= 256);
    assert!(witness.num_cols * poly_scalars <= lay.in_polys * R128_D);
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let log_poly = poly_scalars.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;

    let leaf_len = st.a_tree.leaf_polys * R128_D;
    let n_leaves = st.a_tree.n_polys / st.a_tree.leaf_polys;
    let kappa = st.a_tree.kappa;

    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(lay.m_i);

    let col_pairs: Vec<(Vec<i64>, Vec<i64>)> = par_map_range(active_m, |j| {
        let start_idx = j * col_scalars;
        let mut ops: Vec<(u16, u8)> = Vec::with_capacity((leaf_len >> log_k).max(1));
        let mut level: Vec<Q64SisNode> = Vec::with_capacity(n_leaves);

        for li in 0..n_leaves {
            let leaf_start = start_idx + li * leaf_len;
            let leaf_end = leaf_start + leaf_len;
            if (leaf_start >> log_poly) >= witness.num_cols {
                level.push(Q64SisNode::zero(kappa));
                continue;
            }
            ops.clear();
            let cyc_start = leaf_start >> log_k;
            let cyc_end = (leaf_end - 1) >> log_k;
            for cyc_abs in cyc_start..=cyc_end {
                let c = cyc_abs >> log_t;
                if c >= witness.num_cols {
                    break;
                }
                let t = cyc_abs & t_mask;
                let hk = witness.hot_indices[c][t];
                if hk != u8::MAX {
                    let pos_abs = (cyc_abs << log_k) | (hk as usize);
                    if pos_abs >= leaf_start && pos_abs < leaf_end {
                        let local = pos_abs - leaf_start;
                        let poly_idx = (local >> R128_LOG_D) as u16;
                        let pos = local & (R128_D - 1);
                        ops.push((poly_idx, (R128_D - pos) as u8));
                    }
                }
            }
            level.push(st.a_tree.commit_leaf_one_hot_ops(&ops));
        }
        for lvl in 0..st.a_tree.depth {
            let half = level.len() / 2;
            let mut next = Vec::with_capacity(half);
            for i in 0..half {
                next.push(st.a_tree.combine_nodes(lvl, &level[2 * i], &level[2 * i + 1]));
            }
            level = next;
        }
        let node = level.into_iter().next().unwrap();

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

    let mut t_hat_a = vec![0i64; lay.t_block.size * R128_D];
    let mut t_hat_b = vec![0i64; lay.tb_block.map(|b| b.size * R128_D).unwrap_or(0)];
    for (j, (da, db)) in col_pairs.into_iter().enumerate() {
        t_hat_a[j * col_ta_scalars..(j + 1) * col_ta_scalars].copy_from_slice(&da);
        if col_tb_scalars > 0 {
            t_hat_b[j * col_tb_scalars..(j + 1) * col_tb_scalars].copy_from_slice(&db);
        }
    }
    debug_assert_eq!(t_hat_a.len(), lay.t_block.size * R128_D);

    let mut u = st.b_tree.commit_i64(&t_hat_a);
    if let Some(bb) = &st.b_tree_b {
        u = u.add(&bb.commit_i64(&t_hat_b));
    }
    (u, t_hat_a, t_hat_b)
}

/// Sparse one-hot Stage-0 evaluation `Z_{0,j}(Y)`, bit-exact with `compute_stage_zs`.
fn compute_stage_zs_one_hot(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    r_poly: &[Q64Ext],
) -> Vec<[Q64Ext; R128_D]> {
    let eq_poly = build_eq_table_q64_lsb(r_poly);
    debug_assert_eq!(eq_poly.len(), r_i);
    let col_scalars = r_i * R128_D;
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(m_i);

    let mut out = par_map_range(active_m, |j| {
        let start_idx = j * col_scalars;
        let end_idx = start_idx + col_scalars;
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        let cyc_start = start_idx >> log_k;
        let cyc_end = (end_idx - 1) >> log_k;
        for cyc_abs in cyc_start..=cyc_end {
            let c = cyc_abs >> log_t;
            if c >= witness.num_cols {
                break;
            }
            let t = cyc_abs & t_mask;
            let hk = witness.hot_indices[c][t];
            if hk != u8::MAX {
                let pos_abs = (cyc_abs << log_k) | (hk as usize);
                if pos_abs >= start_idx && pos_abs < end_idx {
                    let local = pos_abs - start_idx;
                    let rho = local >> R128_LOG_D;
                    let coeff = local & (R128_D - 1);
                    acc[coeff].add_assign(eq_poly[rho]);
                }
            }
        }
        let mut res = [Q64Ext::ZERO; R128_D];
        for k in 0..R128_D {
            res[k] = acc[k].finalize();
        }
        res
    });
    out.resize(m_i, [Q64Ext::ZERO; R128_D]);
    out
}

/// Sparse one-hot Stage-0 folding `w_0 = sum_j c_j * W_{0,:,j}` and base-2^8 decomposition,
/// using row-tiled sequential reads and AVX-512 `i32` register-resident folding,
/// bit-exact with `fold_and_decompose_w`.
fn fold_and_decompose_w_one_hot(
    witness: &SparseOneHotWitness,
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ell_w: usize,
    ell_w_pad: usize,
) -> Vec<i64> {
    let col_scalars = r_i * R128_D;
    let poly_scalars = witness.t_len * witness.k_len;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;
    let active_m = ((witness.num_cols * poly_scalars) + col_scalars - 1)
        .div_euclid(col_scalars)
        .min(m_i);

    // Prebuild doubled `[-c_j || +c_j]` `i32` tables (`active_m * 1 KiB`, L2-resident!)
    let mut cs_ext = vec![[0i32; 2 * R128_D]; active_m];
    for j in 0..active_m {
        let cj = &cs[j];
        for t in 0..32 {
            let idx = cj.nz_idx[t] as usize;
            let sgn = cj.nz_sgn[t] as i32;
            cs_ext[j][idx] = -sgn;
            cs_ext[j][R128_D + idx] = sgn;
        }
    }

    // Tile rows in blocks of `TILE = 64` so each column read streams 512 contiguous bytes from `hot_indices`!
    const TILE: usize = 64;
    let tile_rows = TILE.min(r_i);
    let n_tiles = r_i / tile_rows;
    let tile_results: Vec<Vec<[i64; R128_D]>> = par_map_range(n_tiles, |ti| {
        let rho_base = ti * tile_rows;
        let tile_off = rho_base * R128_D;
        let tile_scalars = tile_rows * R128_D;
        let mut ops_per_row: Vec<Vec<(u16, u8)>> = (0..tile_rows)
            .map(|_| Vec::with_capacity(active_m * (R128_D >> log_k).max(1) / 2))
            .collect();

        for j in 0..active_m {
            let block_start = j * col_scalars + tile_off;
            let block_end = block_start + tile_scalars;
            let cyc_start = block_start >> log_k;
            let cyc_end = (block_end - 1) >> log_k;
            for cyc_abs in cyc_start..=cyc_end {
                let c = cyc_abs >> log_t;
                if c >= witness.num_cols {
                    break;
                }
                let t = cyc_abs & t_mask;
                let hk = witness.hot_indices[c][t];
                if hk != u8::MAX {
                    let pos_abs = (cyc_abs << log_k) | (hk as usize);
                    if pos_abs >= block_start && pos_abs < block_end {
                        let local = pos_abs - block_start;
                        let local_rho = local >> R128_LOG_D;
                        let pos = local & (R128_D - 1);
                        ops_per_row[local_rho].push((j as u16, (R128_D - pos) as u8));
                    }
                }
            }
        }

        let mut rows = vec![[0i64; R128_D]; tile_rows];
        for r in 0..tile_rows {
            let ops = &ops_per_row[r];
            if ops.is_empty() {
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if talon_math::arch::avx512::has_avx512_q64() {
                unsafe {
                    talon_math::arch::avx512::x86::fold_one_hot_i32_avx512(
                        &cs_ext,
                        ops,
                        &mut rows[r],
                    );
                }
                continue;
            }
            for &(col_j, off) in ops {
                let src = &cs_ext[col_j as usize][off as usize..off as usize + R128_D];
                for i in 0..R128_D {
                    rows[r][i] += src[i] as i64;
                }
            }
        }
        rows
    });

    let mut w_hat = vec![0i64; ell_w_pad * r_i * R128_D];
    if ell_w == 1 {
        par_for_chunks_mut(&mut w_hat[..r_i * R128_D], tile_rows * R128_D, |ti, dst| {
            for (r, row) in tile_results[ti].iter().enumerate() {
                dst[r * R128_D..(r + 1) * R128_D].copy_from_slice(row);
            }
        });
    } else {
        let mut digits = [0i64; 8];
        for (ti, tile) in tile_results.iter().enumerate() {
            for (r, row) in tile.iter().enumerate() {
                let rho = ti * tile_rows + r;
                for coeff in 0..R128_D {
                    decompose_i64_b8(row[coeff], ell_w, &mut digits[..ell_w]);
                    for l in 0..ell_w {
                        w_hat[(l * r_i + rho) * R128_D + coeff] = digits[l];
                    }
                }
            }
        }
    }
    w_hat
}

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
        #[cfg(target_arch = "x86_64")]
        if talon_math::arch::avx512::has_avx512_ifma() && r_i >= 4 {
            let mut out = [Q64Ext::ZERO; R128_D];
            let ok = unsafe {
                talon_math::arch::avx512::x86::ifma_stage_zs_col_32b_avx512(
                    col, &eq_poly, r_i, &mut out,
                )
            };
            if ok {
                return out;
            }
        }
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

/// Fold `w_i = sum_{j=0}^{m_i-1} c_{i,j} * W_{i,:,j}` in L2-hot `rho` bands with `j`-outer streaming
/// and 1-prime negacyclic NTT (50-bit AVX-512IFMA on Zen 4/5, 64-bit Goldilocks otherwise),
/// then base-$2^8$ decompose into `ell_w_pad` contiguous blocks of `r_i` polynomials!
/// Automatically falls back to exact integer `mac_i64` if any witness entry exceeds the 1-prime bound.
fn fold_and_decompose_w(
    w: &[i64],
    r_i: usize,
    m_i: usize,
    cs: &[Challenge128],
    ell_w: usize,
    ell_w_pad: usize,
    ntt: &DualNegacyclicNtt128,
) -> Vec<i64> {
    let col_scalars = r_i * R128_D;
    let nt = num_threads().max(1);
    let band_rows = (r_i / nt).clamp(16, 256).min(r_i).next_power_of_two().min(r_i);
    let n_bands = (r_i + band_rows - 1) / band_rows;

    let fold_band_scalar = |rho_start: usize, b_len: usize| -> Vec<[i64; R128_D]> {
        let mut accs = vec![[0i64; R128_D]; b_len];
        for j in 0..m_i {
            let col_base = j * col_scalars + rho_start * R128_D;
            let cj = &cs[j];
            for lr in 0..b_len {
                let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                cj.mac_i64(&mut accs[lr], src);
            }
        }
        accs
    };

    // Fast Path 1: 50-bit AVX-512IFMA 1-prime NTT fold (exact for `|w| < 2^32`, `m_i <= 2048`)
    #[cfg(target_arch = "x86_64")]
    let bands: Vec<Vec<[i64; R128_D]>> = if talon_math::arch::avx512::has_avx512_ifma()
        && m_i <= 2048
        && m_i >= 4
    {
        let ifma = shared_ifma_ntt();
        let plan0 = &ifma.plans[0];
        let p0 = plan0.p;
        let c0 = plan0.c;
        let c_hat: Vec<[u64; R128_D]> = (0..m_i)
            .map(|j| {
                let mut cp = [0u64; R128_D];
                for t in 0..32 {
                    let idx = cs[j].nz_idx[t] as usize;
                    cp[idx] = if cs[j].nz_sgn[t] > 0 { 1 } else { p0 - 1 };
                }
                plan0.forward_canonical(&mut cp);
                cp
            })
            .collect();

        par_map_range(n_bands, |bi| {
            let rho_start = bi * band_rows;
            let b_len = (r_i - rho_start).min(band_rows);
            let mut acc_lo = vec![[0u64; R128_D]; b_len];
            let mut acc_hi = vec![[0u64; R128_D]; b_len];
            let mut acc_mod = vec![[0u64; R128_D]; b_len];
            let mut x = [0u64; R128_D];
            let mut ov = false;

            // Process `j` in chunks of at most 512 so deferred IFMA `acc_lo < 512 * 2^52 < 2^64` never overflows
            let mut j_start = 0usize;
            while j_start < m_i && !ov {
                let j_end = (j_start + 512).min(m_i);
                for lr in 0..b_len {
                    acc_lo[lr] = [0u64; R128_D];
                    acc_hi[lr] = [0u64; R128_D];
                }
                for j in j_start..j_end {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        unsafe {
                            let or_mag =
                                talon_math::arch::avx512::x86::ifma_i64_small_to_p_128_avx512(
                                    src, &mut x, p0,
                                );
                            if or_mag == 0 {
                                continue;
                            }
                            if or_mag >= (1u64 << 32) {
                                ov = true;
                                break;
                            }
                            talon_math::arch::avx512::x86::ifma_ntt128_fwd_avx512(&mut x, plan0);
                            talon_math::arch::avx512::x86::ifma_deferred_mac_128_avx512(
                                &mut acc_lo[lr],
                                &mut acc_hi[lr],
                                ch,
                                &x,
                            );
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if !ov {
                    for lr in 0..b_len {
                        for k in 0..R128_D {
                            let r = reduce_ifma_acc(acc_lo[lr][k], acc_hi[lr][k], p0, c0);
                            let s = acc_mod[lr][k] + r;
                            acc_mod[lr][k] = if s >= p0 { s - p0 } else { s };
                        }
                    }
                }
                j_start = j_end;
            }

            if ov {
                return fold_band_scalar(rho_start, b_len);
            }
            let mut out = vec![[0i64; R128_D]; b_len];
            for lr in 0..b_len {
                let mut poly = acc_mod[lr];
                unsafe {
                    talon_math::arch::avx512::x86::ifma_ntt128_inv_avx512(&mut poly, plan0);
                }
                for k in 0..R128_D {
                    out[lr][k] = ifma_p_to_centered_i64(poly[k], p0);
                }
            }
            out
        })
    } else {
        // Portable Fast Path: 64-bit Goldilocks 1-prime NTT fold (exact for `|w| < 2^44`, `m_i <= 4096`)
        let use_gl = m_i >= 8 && m_i <= 4096;
        if use_gl {
            let c_hat: Vec<[u64; R128_D]> = (0..m_i)
                .map(|j| {
                    let mut cp = [0u64; R128_D];
                    for t in 0..32 {
                        let idx = cs[j].nz_idx[t] as usize;
                        cp[idx] = if cs[j].nz_sgn[t] > 0 {
                            1
                        } else {
                            GOLDILOCKS_P - 1
                        };
                    }
                    ntt.forward_p1(&mut cp);
                    cp
                })
                .collect();
            let half_gl = GOLDILOCKS_P >> 1;
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                let mut accs = vec![[0u64; R128_D]; b_len];
                let mut x = [0u64; R128_D];
                let mut ov = false;
                for j in 0..m_i {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        let mut or_mag = 0u64;
                        for &v in src {
                            or_mag |= v.unsigned_abs();
                        }
                        if or_mag == 0 {
                            continue;
                        }
                        if or_mag >= (1u64 << 44) {
                            ov = true;
                            break;
                        }
                        for k in 0..R128_D {
                            x[k] = gl_from_i64(src[k]);
                        }
                        ntt.forward_p1(&mut x);
                        for k in 0..R128_D {
                            accs[lr][k] = gl_add_nc(accs[lr][k], gl_mul_nc(ch[k], x[k]));
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if ov {
                    return fold_band_scalar(rho_start, b_len);
                }
                let mut out = vec![[0i64; R128_D]; b_len];
                for lr in 0..b_len {
                    ntt.inverse_p1(&mut accs[lr]);
                    for k in 0..R128_D {
                        let v = gl_canon(accs[lr][k]);
                        out[lr][k] = if v <= half_gl {
                            v as i64
                        } else {
                            (v as i128 - GOLDILOCKS_P as i128) as i64
                        };
                    }
                }
                out
            })
        } else {
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                fold_band_scalar(rho_start, b_len)
            })
        }
    };

    #[cfg(not(target_arch = "x86_64"))]
    let bands: Vec<Vec<[i64; R128_D]>> = {
        let use_gl = m_i >= 8 && m_i <= 4096;
        if use_gl {
            let c_hat: Vec<[u64; R128_D]> = (0..m_i)
                .map(|j| {
                    let mut cp = [0u64; R128_D];
                    for t in 0..32 {
                        let idx = cs[j].nz_idx[t] as usize;
                        cp[idx] = if cs[j].nz_sgn[t] > 0 {
                            1
                        } else {
                            GOLDILOCKS_P - 1
                        };
                    }
                    ntt.forward_p1(&mut cp);
                    cp
                })
                .collect();
            let half_gl = GOLDILOCKS_P >> 1;
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                let mut accs = vec![[0u64; R128_D]; b_len];
                let mut x = [0u64; R128_D];
                let mut ov = false;
                for j in 0..m_i {
                    let col_base = j * col_scalars + rho_start * R128_D;
                    let ch = &c_hat[j];
                    for lr in 0..b_len {
                        let src = &w[col_base + lr * R128_D..col_base + (lr + 1) * R128_D];
                        let mut or_mag = 0u64;
                        for &v in src {
                            or_mag |= v.unsigned_abs();
                        }
                        if or_mag == 0 {
                            continue;
                        }
                        if or_mag >= (1u64 << 44) {
                            ov = true;
                            break;
                        }
                        for k in 0..R128_D {
                            x[k] = gl_from_i64(src[k]);
                        }
                        ntt.forward_p1(&mut x);
                        for k in 0..R128_D {
                            accs[lr][k] = gl_add_nc(accs[lr][k], gl_mul_nc(ch[k], x[k]));
                        }
                    }
                    if ov {
                        break;
                    }
                }
                if ov {
                    return fold_band_scalar(rho_start, b_len);
                }
                let mut out = vec![[0i64; R128_D]; b_len];
                for lr in 0..b_len {
                    ntt.inverse_p1(&mut accs[lr]);
                    for k in 0..R128_D {
                        let v = gl_canon(accs[lr][k]);
                        out[lr][k] = if v <= half_gl {
                            v as i64
                        } else {
                            (v as i128 - GOLDILOCKS_P as i128) as i64
                        };
                    }
                }
                out
            })
        } else {
            par_map_range(n_bands, |bi| {
                let rho_start = bi * band_rows;
                let b_len = (r_i - rho_start).min(band_rows);
                fold_band_scalar(rho_start, b_len)
            })
        }
    };

    // Layout: limb `l` at `[l * r_i .. (l + 1) * r_i)`!
    let mut w_hat = vec![0i64; ell_w_pad * r_i * R128_D];
    let mut digits = [0i64; 8];
    let mut rho = 0usize;
    for band in &bands {
        for row in band {
            for coeff in 0..R128_D {
                decompose_i64_b8(row[coeff], ell_w, &mut digits[..ell_w]);
                for l in 0..ell_w {
                    w_hat[(l * r_i + rho) * R128_D + coeff] = digits[l];
                }
            }
            rho += 1;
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

/// Build the Stage `i` Bridge linear vector (Terms 1–4, excluding KN Term 5) over `F_{q^2}^{out_polys * 128}`.
#[allow(clippy::too_many_arguments)]
fn build_bridge_linear_vec_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let lay = &st.layout;
    let total_scalars = lay.out_polys * R128_D;
    let mut l_vec = vec![Q64Ext::ZERO; total_scalars];

    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);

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

    l_vec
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
    let mut l_vec = build_bridge_linear_vec_core(
        st,
        cs,
        r_cur,
        alpha_b,
        alpha_b_right,
        alpha_a,
        alpha_z,
        gamma,
    );
    let g2 = gamma.mul(gamma);
    let g4 = g2.mul(g2);
    // ---- 4. Term 5: `g4 * Pi_{i+1}^T eta_{i+1}` across active prefix ----
    kn.add_scaled_transpose_into(&mut l_vec, eta_next, g4);
    l_vec
}

#[allow(clippy::too_many_arguments)]
fn build_bridge_linear_vec_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1: &Bin1Proj2Level,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Vec<Q64Ext> {
    let mut l_vec = build_bridge_linear_vec_core(
        st,
        cs,
        r_cur,
        alpha_b,
        alpha_b_right,
        alpha_a,
        alpha_z,
        gamma,
    );
    let g2 = gamma.mul(gamma);
    let g4 = g2.mul(g2);
    bin1.add_scaled_transpose_into_q64(&mut l_vec, eta_next, g4);
    l_vec
}

/// Verifier-side $O(\log N)$ evaluation of Bridge `i` Terms 1–4 (excluding KN Term 5).
#[allow(clippy::too_many_arguments)]
fn eval_bridge_linear_at_core(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    gamma: Q64Ext,
) -> Q64Ext {
    let lay = &st.layout;
    let g1 = gamma;
    let g2 = g1.mul(gamma);
    let g3 = g2.mul(gamma);

    let r_next_coeff = &r_next[..R128_LOG_D];
    let r_next_poly = &r_next[R128_LOG_D..];
    let eq_next_coeff = build_eq_table_q64_lsb(r_next_coeff);
    let (eq_nc_c0, eq_nc_c1) = build_doubled_q64ext(&eq_next_coeff);

    let log_r = lay.r_i.trailing_zeros() as usize;
    let log_m = lay.m_i.trailing_zeros() as usize;
    let r_cur_coeff = &r_cur[..R128_LOG_D];
    let r_cur_poly = &r_cur[R128_LOG_D..R128_LOG_D + log_r];
    let r_cur_col = &r_cur[R128_LOG_D + log_r..];

    // Helper: compute `<c_comb * eq(r_next_coeff), target>` using AVX-512 negacyclic conv-dot!
    let eval_combined_c_adj = |r_j: &[Q64Ext], target: &[Q64Ext]| -> Q64Ext {
        let eq_j = build_eq_table_q64_lsb(r_j);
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
        let target_arr: &[Q64Ext; R128_D] = target.try_into().unwrap();
        negacyclic_conv_dot_q64ext(&c_comb, &eq_next_coeff, &eq_nc_c0, &eq_nc_c1, target_arr)
    };

    // Run independent `w_block` (`a_tree`), `t_block` (`b_tree`), and `tb_block + z_block` in parallel!
    let eval_w_block = || -> Q64Ext {
        let b = lay.w_block.log_size;
        let blk_eq = eval_eq_bits_q64(&r_next_poly[b..], lay.w_block.offset >> b);
        let r_rho = &r_next_poly[..log_r];
        let r_limb = &r_next_poly[log_r..b];
        let limb_w = eval_gadget_weight_q64(r_limb, lay.ell_w);

        let mut r_a = Vec::with_capacity(R128_LOG_D + log_r);
        r_a.extend_from_slice(r_next_coeff);
        r_a.extend_from_slice(r_rho);
        let a_eval = st.a_tree.eval_transpose_at_q64(alpha_a, &r_a);

        let eq_rho = eval_eq_q64_lsb(r_cur_poly, r_rho);
        let mut az_dot = Q64ExtAcc::ZERO;
        for i in 0..R128_D {
            az_dot.add_mul(eq_next_coeff[i], alpha_z[i]);
        }
        let z_eval = eq_rho.mul(az_dot.finalize());

        blk_eq
            .mul(limb_w)
            .mul(g1.mul(a_eval).add(g2.mul(z_eval)))
    };

    let eval_t_block = || -> Q64Ext {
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

        blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval)))
    };

    let eval_tb_and_z = || -> Q64Ext {
        let mut sub_tot = Q64Ext::ZERO;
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

            sub_tot = sub_tot.add(blk_eq.mul(b_eval.sub(g1.mul(gad_l).mul(c_a_eval))));
        }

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

            let c_z_eval = eval_combined_c_adj(r_j, alpha_z);
            let t4_eval =
                eval_eq_q64_lsb(r_cur_col, r_j).mul(eval_eq_q64_lsb(r_cur_coeff, r_next_coeff));

            let z_contrib = blk_eq
                .mul(gad_l)
                .mul(s_weight)
                .mul(g3.mul(t4_eval).sub(g2.mul(c_z_eval)));
            sub_tot = sub_tot.add(z_contrib);
        }
        sub_tot
    };

    let (w_c, (t_c, tbz_c)) = par_join(eval_w_block, || par_join(eval_t_block, eval_tb_and_z));
    w_c.add(t_c).add(tbz_c)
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
    let (core, kn_eval) = par_join(
        || {
            eval_bridge_linear_at_core(
                st,
                cs,
                r_cur,
                r_next,
                alpha_b,
                alpha_b_right,
                alpha_a,
                alpha_z,
                gamma,
            )
        },
        || kn.eval_transpose_at_q64(eta_next, r_next),
    );
    let g2 = gamma.mul(gamma);
    let g4 = g2.mul(g2);
    core.add(g4.mul(kn_eval))
}

#[allow(clippy::too_many_arguments)]
fn eval_bridge_linear_at_bin1_2l(
    st: &KestrelStageParams,
    cs: &[Challenge128],
    r_cur: &[Q64Ext],
    r_next: &[Q64Ext],
    alpha_b: &[Q64Ext],
    alpha_b_right: Option<&[Q64Ext]>,
    alpha_a: &[Q64Ext],
    alpha_z: &[Q64Ext],
    bin1: &Bin1Proj2Level,
    eta_next: &[Q64Ext],
    gamma: Q64Ext,
) -> Q64Ext {
    let (core, b_eval) = par_join(
        || {
            eval_bridge_linear_at_core(
                st,
                cs,
                r_cur,
                r_next,
                alpha_b,
                alpha_b_right,
                alpha_a,
                alpha_z,
                gamma,
            )
        },
        || bin1.eval_transpose_at_q64(eta_next, r_next),
    );
    let g2 = gamma.mul(gamma);
    let g4 = g2.mul(g2);
    core.add(g4.mul(b_eval))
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

/// Commit to a streaming `SparseOneHotWitness` under `params` without materializing a dense `i64` vector.
pub fn commit_one_hot_inner(
    params: &KestrelParams,
    witness: &SparseOneHotWitness,
) -> KestrelCommitState {
    if let Some(st0) = params.stages.first() {
        let (root, stage0_t_hat_a, stage0_t_hat_b) = commit_2tier_stage_one_hot(st0, witness);
        KestrelCommitState {
            commitment: KestrelCommitment { root },
            stage0_t_hat_a,
            stage0_t_hat_b,
        }
    } else {
        let w = witness.to_dense_i64(params.m_len);
        commit_inner(params, &w)
    }
}

/// Open a `SparseOneHotWitness` at `r_query` with optional external Fiat-Shamir bridge seed,
/// streaming Stage 0 directly from the sparse one-hot indices.
pub fn open_one_hot_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    witness: &SparseOneHotWitness,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    if params.stages.is_empty() || params.stage1_kn_beta.is_some() {
        let w = witness.to_dense_i64(params.m_len);
        return open_inner_impl(params, state, None, Stage0Source::Dense(&w), r_query, claim, extra_seed);
    }
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::OneHot(witness),
        r_query,
        claim,
        extra_seed,
    )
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
    open_inner_impl(
        params,
        &combined_state,
        Some(&right.root),
        Stage0Source::Dense(w),
        r_query,
        claim,
        None,
    )
}

/// Open `w~(r_query) = claim` (LSB-first `r_query in F_{q^2}^{mu}`) using Multi-Stage KN-Reset $\Kestrel$.
pub fn open_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
) -> KestrelProof {
    open_inner_impl(params, state, None, Stage0Source::Dense(w), r_query, claim, None)
}

/// Open `w~(r_query) = claim` with an external 32-byte Fiat-Shamir bridge seed absorbed into the transcript.
pub fn open_with_seed_inner(
    params: &KestrelParams,
    state: &KestrelCommitState,
    w: &[i64],
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: &[u8; 32],
) -> KestrelProof {
    open_inner_impl(
        params,
        state,
        None,
        Stage0Source::Dense(w),
        r_query,
        claim,
        Some(extra_seed),
    )
}

enum Stage0Source<'a> {
    Dense(&'a [i64]),
    OneHot(&'a SparseOneHotWitness),
}

fn open_inner_impl(
    params: &KestrelParams,
    state: &KestrelCommitState,
    split_right_root: Option<&Q64SisNode>,
    source: Stage0Source<'_>,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    extra_seed: Option<&[u8; 32]>,
) -> KestrelProof {
    if let Stage0Source::Dense(w) = source {
        assert_eq!(w.len(), params.m_len);
    }
    assert_eq!(r_query.len(), params.mu);

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    if let Some(seed) = extra_seed {
        tr.absorb_bytes(b"ext_seed", seed);
    }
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
        let w = match source {
            Stage0Source::Dense(w) => w,
            Stage0Source::OneHot(_) => unreachable!("stage1_kn_beta falls back to dense"),
        };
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

    let mut cur_w_owned: Option<Vec<i64>> = None;
    let mut cur_t_hat_a = state.stage0_t_hat_a.clone();
    let mut cur_t_hat_b = state.stage0_t_hat_b.clone();
    let mut stage_proofs = Vec::with_capacity(params.stages.len());

    let mut stage0_ct_pre: Option<(CompactPreCommit, Kn32x32)> = None;
    let mut stage0_ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)> = None;
    let mut stage0_ul_pre: Option<(UltraPreCommit, Bin1Proj256)> = None;

    if let Some(st0) = params.stages.first() {
        let lay = &st0.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        let zs = match &source {
            Stage0Source::Dense(w) => compute_stage_zs(w, lay.r_i, lay.m_i, r_poly),
            Stage0Source::OneHot(oh) => compute_stage_zs_one_hot(oh, lay.r_i, lay.m_i, r_poly),
        };
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let w_hat = match &source {
            Stage0Source::Dense(w) => {
                fold_and_decompose_w(w, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad, &st0.a_tree.ntt)
            }
            Stage0Source::OneHot(oh) => {
                fold_and_decompose_w_one_hot(oh, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad)
            }
        };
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

        let is_compact_last = params.stages.len() == 1
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, l_vec) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
            } else if let Some(ct32_p) = &params.compact32_tail {
                stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
            } else if let Some(ul_p) = &params.ultra_tail {
                stage0_ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_b_right = if split_right_root.is_some() {
                Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
            } else {
                None
            };
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");
            let l_vec = build_bridge_linear_vec_core(
                st0,
                &cs,
                &cur_r,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
        } else {
            let (u_next, next_t_hat_a, next_t_hat_b) = if params.stages.len() > 1 {
                commit_2tier_stage(&params.stages[1], &w_next)
            } else {
                (params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
            };
            u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                    &mut tr,
                    b"bin1_2l_pi",
                    &w_next,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    lay.beta_next,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &b2.nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
                    Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
                } else {
                    None
                };
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec_bin1_2l(
                    st0,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
            } else {
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                let y_next = kn_next.apply_i64(&w_next);
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
                    Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
                } else {
                    None
                };
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec(
                    st0,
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
                (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
            }
        };
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w_owned = Some(w_next);
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_next,
            y_next,
            y_nonce,
            bridge_sc,
        });
    }

    let tail_w_init = match cur_w_owned {
        Some(v) => v,
        None => match source {
            Stage0Source::Dense(w) => w.to_vec(),
            Stage0Source::OneHot(oh) => oh.to_dense_i64(params.m_len),
        },
    };
    open_remaining_stages_and_tail(
        params,
        1,
        tail_w_init,
        cur_t_hat_a,
        cur_t_hat_b,
        cur_r,
        cur_claim,
        stage1_y,
        stage1_sc,
        stage_proofs,
        stage0_ct_pre,
        stage0_ct32_pre,
        stage0_ul_pre,
        tr,
    )
}

#[allow(clippy::too_many_arguments)]
fn open_remaining_stages_and_tail(
    params: &KestrelParams,
    start_stage: usize,
    mut cur_w: Vec<i64>,
    mut cur_t_hat_a: Vec<i64>,
    mut cur_t_hat_b: Vec<i64>,
    mut cur_r: Vec<Q64Ext>,
    mut cur_claim: Q64Ext,
    stage1_y: Option<Vec<i64>>,
    stage1_sc: Option<SumcheckProofDeg2Q64>,
    mut stage_proofs: Vec<KestrelStageProof>,
    mut ct_pre: Option<(CompactPreCommit, Kn32x32)>,
    mut ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)>,
    mut ul_pre: Option<(UltraPreCommit, Bin1Proj256)>,
    mut tr: Transcript,
) -> KestrelProof {
    for (offset, st) in params.stages.iter().skip(start_stage).enumerate() {
        let st_idx = start_stage + offset;
        let lay = &st.layout;
        let log_r = lay.r_i.trailing_zeros() as usize;
        let r_poly = &cur_r[R128_LOG_D..R128_LOG_D + log_r];

        let zs = compute_stage_zs(&cur_w, lay.r_i, lay.m_i, r_poly);
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let w_hat = fold_and_decompose_w(&cur_w, lay.r_i, lay.m_i, &cs, lay.ell_w, lay.ell_w_pad, &st.a_tree.ntt);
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

        let is_compact_last = st_idx + 1 == params.stages.len()
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, l_vec) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
            } else if let Some(ct32_p) = &params.compact32_tail {
                ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
            } else if let Some(ul_p) = &params.ultra_tail {
                ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");
            let l_vec = build_bridge_linear_vec_core(
                st,
                &cs,
                &cur_r,
                &alpha_b,
                None,
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
        } else {
            let (u_next, next_t_hat_a, next_t_hat_b) = if st_idx + 1 < params.stages.len() {
                commit_2tier_stage(&params.stages[st_idx + 1], &w_next)
            } else {
                (params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
            };
            u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                    &mut tr,
                    b"bin1_2l_pi",
                    &w_next,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    lay.beta_next,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &b2.nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec_bin1_2l(
                    st,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
            } else {
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                let y_next = kn_next.apply_i64(&w_next);
                absorb_kn_y(b"kn_y", &y_next, &mut tr);

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let l_vec = build_bridge_linear_vec(
                    st,
                    &cs,
                    &cur_r,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
            }
        };
        let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");

        cur_r = r_next;
        cur_claim = bridge_sc.final_a;
        cur_w = w_next;
        cur_t_hat_a = next_t_hat_a;
        cur_t_hat_b = next_t_hat_b;

        stage_proofs.push(KestrelStageProof {
            u_next,
            y_next,
            y_nonce,
            bridge_sc,
        });
    }

    // Compact36 Pure-KN(32, 32) Tail path
    if let Some(ct_p) = &params.compact_tail {
        let (pre, kn_0) = ct_pre.expect("compact_tail precommit missing");
        let _ = cur_claim;
        let ct_proof = prove_compact_tail(ct_p, pre, &kn_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: Some(ct_proof),
            compact32_tail: None,
            ultra_tail: None,
        };
    }

    // Compact32 Hybrid KN/Bin1 32-bit Tail path
    if let Some(ct32_p) = &params.compact32_tail {
        let (pre, bin1_0) = ct32_pre.expect("compact32_tail precommit missing");
        let _ = cur_claim;
        let ct32_proof = prove_compact32_tail(ct32_p, pre, &bin1_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: None,
            compact32_tail: Some(ct32_proof),
            ultra_tail: None,
        };
    }

    // Ultra-compact 32-bit Ring-CRT / Flat-Ajtai Tail path
    if let Some(ul_p) = &params.ultra_tail {
        let (pre, bin1_0) = ul_pre.expect("ultra_tail precommit missing");
        let _ = cur_claim;
        let ul_proof = prove_ultra_tail(ul_p, pre, &bin1_0, &cur_w, &cur_r, &mut tr);
        return KestrelProof {
            stage1_y,
            stage1_sc,
            stages: stage_proofs,
            tail_rounds: Vec::new(),
            leaf: Vec::new(),
            compact_tail: None,
            compact32_tail: None,
            ultra_tail: Some(ul_proof),
        };
    }

    // 1-tier Tree-Ajtai KN-reset Tail (`cur_w -> leaf`)
    let mut tail_w: Vec<i64> = cur_w;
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
        compact_tail: None,
        compact32_tail: None,
        ultra_tail: None,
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
    verify_inner_impl(params, &comm, Some(u_right), r_query, claim, proof, None)
}

pub fn verify_inner(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
) -> Result<(), VerifyError> {
    verify_inner_impl(params, comm, None, r_query, claim, proof, None)
}

pub fn verify_with_seed_inner(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    verify_inner_impl(params, comm, None, r_query, claim, proof, Some(extra_seed))
}

fn verify_inner_impl(
    params: &KestrelParams,
    comm: &KestrelCommitment,
    split_right_root: Option<&Q64SisNode>,
    r_query: &[Q64Ext],
    claim: Q64Ext,
    proof: &KestrelProof,
    extra_seed: Option<&[u8; 32]>,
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
    if params.tail_mode == TailMode::Q64 {
        if proof.tail_rounds.len() != params.tail.arities.len()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: tail round count mismatch"));
        }
    } else if params.tail_mode == TailMode::Compact36 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_none()
            || proof.compact32_tail.is_some()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: compact tail presence mismatch"));
        }
    } else if params.tail_mode == TailMode::Compact32 {
        if !proof.tail_rounds.is_empty()
            || proof.compact_tail.is_some()
            || proof.compact32_tail.is_none()
            || proof.ultra_tail.is_some()
        {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: compact32 tail presence mismatch"));
        }
    } else if !proof.tail_rounds.is_empty()
        || proof.compact_tail.is_some()
        || proof.compact32_tail.is_some()
        || proof.ultra_tail.is_none()
    {
        return Err(VerifyError::CommitmentMismatch("kestrel_reset: ultra tail presence mismatch"));
    }

    let mut tr = Transcript::new(b"kestrel_reset_q64_v1");
    if let Some(seed) = extra_seed {
        tr.absorb_bytes(b"ext_seed", seed);
    }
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

    // Verify Stage 0 (if present), then hand off to shared remaining stages + tail verifier
    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;
    if let Some((st0, st0_proof)) = params.stages.first().zip(proof.stages.first()) {
        let lay = &st0.layout;
        let is_compact_last = params.stages.len() == 1
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let (r_next, final_a, final_b, expected_b) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof = proof
                    .compact32_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
                stage0_ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_b_right = if split_right_root.is_some() {
                Some(challenge_q64_ext_vec(&mut tr, b"alpha_b_r", lay.kappa * R128_D))
            } else {
                None
            };
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let g3 = gamma.mul(gamma).mul(gamma);
            let mut b_rhs = cur_u.dot_q64_ext(&alpha_b);
            if let (Some(ur), Some(abr)) = (split_right_root, alpha_b_right.as_ref()) {
                b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
            }
            let rhs = b_rhs.add(g3.mul(cur_claim));

            let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
            let (r_next, final_a, final_b) =
                verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                    .map_err(VerifyError::SumcheckFailed)?;
            let expected_b = eval_bridge_linear_at_core(
                st0,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                alpha_b_right.as_deref(),
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (r_next, final_a, final_b, expected_b)
        } else {
            let expected_next_kappa = if params.stages.len() > 1 {
                params.stages[1].layout.kappa
            } else {
                params.profile.kappa()
            };
            if st0_proof.u_next.kappa() != expected_next_kappa {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
            }
            st0_proof.u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                if st0_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L y_next length mismatch"));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::from_seed_and_nonce(
                    seed1,
                    seed2,
                    st0_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

                let max_sq = BIN1_2L_NORM_SQ_NUM
                    .saturating_mul(lay.beta_next.saturating_mul(lay.beta_next));
                if l2_norm_sq_i64(&st0_proof.y_next) > max_sq {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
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
                    b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
                }
                let rhs = b_rhs
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;
                let expected_b = eval_bridge_linear_at_bin1_2l(
                    st0,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    alpha_b_right.as_deref(),
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            } else {
                if st0_proof.y_next.len() != KN_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage y_next length mismatch"));
                }
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

                let cfac = KnProjection::completeness_factor_with_threshold(
                    lay.active_polys * R128_D,
                    params.kn2_threshold,
                );
                let max_l2 = cfac * lay.beta_next;
                if l2_norm_sq_i64(&st0_proof.y_next) > max_l2.saturating_mul(max_l2) {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage KN projection norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_b_right = if split_right_root.is_some() {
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
                    b_rhs = b_rhs.add(ur.dot_q64_ext(abr));
                }
                let rhs = b_rhs
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;
                let expected_b = eval_bridge_linear_at(
                    st0,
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
                (r_next, final_a, final_b, expected_b)
            }
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: bridge sumcheck final_b mismatch"));
        }

        cur_u = st0_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    verify_remaining_stages_and_tail(
        params,
        1,
        cur_u,
        cur_r,
        cur_claim,
        proof,
        stage0_ct_kn0,
        stage0_ct32_b0,
        stage0_ul_b0,
        tr,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_remaining_stages_and_tail(
    params: &KestrelParams,
    start_stage: usize,
    mut cur_u: Q64SisNode,
    mut cur_r: Vec<Q64Ext>,
    mut cur_claim: Q64Ext,
    proof: &KestrelProof,
    mut ct_kn0: Option<Kn32x32>,
    mut ct32_b0: Option<Bin1Proj256>,
    mut ul_b0: Option<Bin1Proj256>,
    mut tr: Transcript,
) -> Result<(), VerifyError> {
    for (offset, (st, st_proof)) in params
        .stages
        .iter()
        .zip(proof.stages.iter())
        .skip(start_stage)
        .enumerate()
    {
        let st_idx = start_stage + offset;
        let lay = &st.layout;
        let is_compact_last = st_idx + 1 == params.stages.len()
            && (params.compact_tail.is_some()
                || params.compact32_tail.is_some()
                || params.ultra_tail.is_some());
        let cs = Challenge128::sample_vec(&mut tr, b"fold_c", lay.m_i);

        let (r_next, final_a, final_b, expected_b) = if is_compact_last {
            if let Some(ct_p) = &params.compact_tail {
                let ct_proof = proof
                    .compact_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
                ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
            } else if let Some(ct32_p) = &params.compact32_tail {
                let ct32_proof = proof
                    .compact32_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
                ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
            } else if let Some(ul_p) = &params.ultra_tail {
                let ul_proof = proof
                    .ultra_tail
                    .as_ref()
                    .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
                ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
            }
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let g3 = gamma.mul(gamma).mul(gamma);
            let rhs = cur_u.dot_q64_ext(&alpha_b).add(g3.mul(cur_claim));

            let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
            let (r_next, final_a, final_b) =
                verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                    .map_err(VerifyError::SumcheckFailed)?;
            let expected_b = eval_bridge_linear_at_core(
                st,
                &cs,
                &cur_r,
                &r_next,
                &alpha_b,
                None,
                &alpha_a,
                &alpha_z,
                gamma,
            );
            (r_next, final_a, final_b, expected_b)
        } else {
            let expected_next_kappa = if st_idx + 1 < params.stages.len() {
                params.stages[st_idx + 1].layout.kappa
            } else {
                params.profile.kappa()
            };
            if st_proof.u_next.kappa() != expected_next_kappa {
                return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage u_next rank mismatch"));
            }
            st_proof.u_next.absorb_into(b"u_next", &mut tr);

            if params.tail_mode == TailMode::Ultra {
                if st_proof.y_next.len() != BIN1_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L y_next length mismatch"));
                }
                let seed1 = tr.challenge_seed(b"bin1_2l_pi");
                let seed2 = tr.challenge_seed(b"bin1_2l_pi");
                let b2 = Bin1Proj2Level::from_seed_and_nonce(
                    seed1,
                    seed2,
                    st_proof.y_nonce,
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                );
                tr.absorb_bytes(b"bin1_2l_nonce", &st_proof.y_nonce.to_le_bytes());
                absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);

                let max_sq = BIN1_2L_NORM_SQ_NUM
                    .saturating_mul(lay.beta_next.saturating_mul(lay.beta_next));
                if l2_norm_sq_i64(&st_proof.y_next) > max_sq {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage Bin1_2L norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let rhs = cur_u
                    .dot_q64_ext(&alpha_b)
                    .add(g3.mul(cur_claim))
                    .add(g4.mul(dot_eta_y(&eta_next, &st_proof.y_next)));

                let mu_next = (lay.out_polys * R128_D).trailing_zeros() as usize;
                let (r_next, final_a, final_b) =
                    verify_deg2_q64(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"bridge_sc")
                        .map_err(VerifyError::SumcheckFailed)?;

                let expected_b = eval_bridge_linear_at_bin1_2l(
                    st,
                    &cs,
                    &cur_r,
                    &r_next,
                    &alpha_b,
                    None,
                    &alpha_a,
                    &alpha_z,
                    &b2,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            } else {
                if st_proof.y_next.len() != KN_OUT {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage y_next length mismatch"));
                }
                let kn_next = KnProjection::sample_with_threshold(
                    &mut tr,
                    b"kn_pi",
                    lay.active_polys * R128_D,
                    lay.out_polys * R128_D,
                    params.kn2_threshold,
                );
                absorb_kn_y(b"kn_y", &st_proof.y_next, &mut tr);

                let cfac = KnProjection::completeness_factor_with_threshold(
                    lay.active_polys * R128_D,
                    params.kn2_threshold,
                );
                let max_l2 = cfac * lay.beta_next;
                if l2_norm_sq_i64(&st_proof.y_next) > max_l2.saturating_mul(max_l2) {
                    return Err(VerifyError::CommitmentMismatch("kestrel_reset: stage KN projection norm bound exceeded"));
                }

                let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
                let alpha_b = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay.kappa * R128_D);
                let alpha_a = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay.kappa * R128_D);
                let alpha_z = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
                let gamma = challenge_q64_ext(&mut tr, b"bridge_gamma");

                let g2 = gamma.mul(gamma);
                let g3 = g2.mul(gamma);
                let g4 = g3.mul(gamma);
                let rhs = cur_u
                    .dot_q64_ext(&alpha_b)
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
                    None,
                    &alpha_a,
                    &alpha_z,
                    &kn_next,
                    &eta_next,
                    gamma,
                );
                (r_next, final_a, final_b, expected_b)
            }
        };
        if final_b != expected_b {
            return Err(VerifyError::CommitmentMismatch("kestrel_reset: bridge sumcheck final_b mismatch"));
        }

        cur_u = st_proof.u_next.clone();
        cur_r = r_next;
        cur_claim = final_a;
    }

    if let Some(ct_p) = &params.compact_tail {
        let ct_proof = proof
            .compact_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
        let kn_0 = ct_kn0.ok_or(VerifyError::InvalidDimension("missing compact tail kn0"))?;
        return verify_compact_tail(ct_p, &kn_0, &cur_r, cur_claim, ct_proof, &mut tr);
    }

    if let Some(ct32_p) = &params.compact32_tail {
        let ct32_proof = proof
            .compact32_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
        let b0 = ct32_b0.ok_or(VerifyError::InvalidDimension("missing compact32 tail bin1_0"))?;
        return verify_compact32_tail(ct32_p, &b0, &cur_r, cur_claim, ct32_proof, &mut tr);
    }

    if let Some(ul_p) = &params.ultra_tail {
        let ul_proof = proof
            .ultra_tail
            .as_ref()
            .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
        let b0 = ul_b0.ok_or(VerifyError::InvalidDimension("missing ultra tail bin1_0"))?;
        return verify_ultra_tail(ul_p, &b0, &cur_r, cur_claim, ul_proof, &mut tr);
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

/// Planned aligned slot for one auxiliary commitment inside Stage 0's `W_1^{joint}` zero-padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedAuxSlot {
    pub offset_polys: usize,
    pub size_polys: usize,
    pub log_size: usize,
    pub is_two_tier: bool,
}

/// Auxiliary dense commitment opened jointly inside a fused Stage-0 Kestrel proof.
pub struct FusedAuxOpenItem<'a> {
    pub params: &'a KestrelParams,
    pub state: &'a KestrelCommitState,
    pub witness: &'a [i64],
    pub r_query: &'a [Q64Ext],
    pub claim: Q64Ext,
}

/// Auxiliary commitment verified jointly inside a fused Stage-0 Kestrel proof.
pub struct FusedAuxVerifyItem<'a> {
    pub params: &'a KestrelParams,
    pub commitment: &'a KestrelCommitment,
    pub r_query: &'a [Q64Ext],
    pub claim: Q64Ext,
}

/// Deterministically plan aligned non-overlapping slots for auxiliary commitments inside the
/// unused power-of-2 tail `[active_polys .. out_polys)` of `main_params.stages[0]`.
///
/// Returns `None` if fusion is inapplicable (e.g., no aux items, mismatched profile, or
/// insufficient padding), in which case callers fall back cleanly to independent proofs.
pub fn plan_fused_aux_slots(
    main_params: &KestrelParams,
    aux_params: &[&KestrelParams],
) -> Option<Vec<FusedAuxSlot>> {
    if aux_params.is_empty() || main_params.stages.is_empty() || main_params.stage1_kn_beta.is_some()
    {
        return None;
    }
    let st0 = &main_params.stages[0].layout;
    let floor = st0.active_polys;
    let mut free_end = st0.out_polys;
    let mut slots = Vec::with_capacity(aux_params.len());

    for &ap in aux_params {
        if ap.profile != main_params.profile || ap.stage1_kn_beta.is_some() {
            return None;
        }
        let (size_polys, is_two_tier) = if let Some(st_a) = ap.stages.first() {
            (st_a.layout.out_polys, true)
        } else {
            (ap.tail.tree.n_polys, false)
        };
        if !size_polys.is_power_of_two() || size_polys == 0 {
            return None;
        }
        let units = free_end / size_polys;
        if units == 0 {
            return None;
        }
        let off = (units - 1) * size_polys;
        if off < floor {
            return None;
        }
        free_end = off;
        slots.push(FusedAuxSlot {
            offset_polys: off,
            size_polys,
            log_size: size_polys.trailing_zeros() as usize,
            is_two_tier,
        });
    }
    Some(slots)
}

/// Open a primary `SparseOneHotWitness` together with one or more auxiliary dense commitments
/// in **one single shared Kestrel opening proof** (`FusedStage0` packing all auxiliary witnesses
/// into the free zero-padding of `W_1^{main}`, sharing Stage 1..Tail and KN reset).
#[allow(clippy::too_many_arguments)]
pub fn open_fused_one_hot_with_seed_inner(
    main_params: &KestrelParams,
    main_state: &KestrelCommitState,
    main_witness: &SparseOneHotWitness,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxOpenItem<'_>],
    extra_seed: &[u8; 32],
) -> KestrelProof {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let slots = plan_fused_aux_slots(main_params, &aux_param_refs)
        .expect("plan_fused_aux_slots must succeed before calling open_fused_one_hot_with_seed");
    assert_eq!(main_r.len(), main_params.mu);

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_state.commitment.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        assert_eq!(a.witness.len(), a.params.m_len);
        assert_eq!(a.r_query.len(), a.params.mu);
        a.state.commitment.root.absorb_into(b"u_aux", &mut tr);
        for &ri in a.r_query {
            ri.absorb_into(b"rq_aux", &mut tr);
        }
        a.claim.absorb_into(b"claim_aux", &mut tr);
    }

    let st0 = &main_params.stages[0];
    let lay0 = &st0.layout;
    let log_r0 = lay0.r_i.trailing_zeros() as usize;
    let r0_poly = &main_r[R128_LOG_D..R128_LOG_D + log_r0];

    // 1. Primary Stage-0 fold into `[0 .. lay0.active_polys * 128)`
    let zs_main = compute_stage_zs_one_hot(main_witness, lay0.r_i, lay0.m_i, r0_poly);
    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);
    let w_hat_main = fold_and_decompose_w_one_hot(
        main_witness,
        lay0.r_i,
        lay0.m_i,
        &cs_main,
        lay0.ell_w,
        lay0.ell_w_pad,
    );
    let z_hat_main = decompose_zs(&zs_main);

    let mut w_next = vec![0i64; lay0.out_polys * R128_D];
    let w_off = lay0.w_block.offset * R128_D;
    let t_off = lay0.t_block.offset * R128_D;
    let z_off = lay0.z_block.offset * R128_D;
    w_next[w_off..w_off + w_hat_main.len()].copy_from_slice(&w_hat_main);
    w_next[t_off..t_off + main_state.stage0_t_hat_a.len()]
        .copy_from_slice(&main_state.stage0_t_hat_a);
    if let Some(tb) = lay0.tb_block {
        let tb_off = tb.offset * R128_D;
        w_next[tb_off..tb_off + main_state.stage0_t_hat_b.len()]
            .copy_from_slice(&main_state.stage0_t_hat_b);
    }
    w_next[z_off..z_off + z_hat_main.len()].copy_from_slice(&z_hat_main);

    // 2. Fold/pack each auxiliary commitment into its aligned slot `[off .. off + size)`
    let mut aux_cs: Vec<Option<Vec<Challenge128>>> = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        let base_s = slot.offset_polys * R128_D;
        let len_s = slot.size_polys * R128_D;
        if slot.is_two_tier {
            let st_a = &a.params.stages[0];
            let lay_a = &st_a.layout;
            let log_ra = lay_a.r_i.trailing_zeros() as usize;
            let ra_poly = &a.r_query[R128_LOG_D..R128_LOG_D + log_ra];
            let zs_a = compute_stage_zs(a.witness, lay_a.r_i, lay_a.m_i, ra_poly);
            let cs_a = Challenge128::sample_vec(&mut tr, b"fold_c_aux", lay_a.m_i);
            let w_hat_a = fold_and_decompose_w(
                a.witness,
                lay_a.r_i,
                lay_a.m_i,
                &cs_a,
                lay_a.ell_w,
                lay_a.ell_w_pad,
                &st_a.a_tree.ntt,
            );
            let z_hat_a = decompose_zs(&zs_a);
            let dst = &mut w_next[base_s..base_s + len_s];
            let aw_off = lay_a.w_block.offset * R128_D;
            let at_off = lay_a.t_block.offset * R128_D;
            let az_off = lay_a.z_block.offset * R128_D;
            dst[aw_off..aw_off + w_hat_a.len()].copy_from_slice(&w_hat_a);
            dst[at_off..at_off + a.state.stage0_t_hat_a.len()]
                .copy_from_slice(&a.state.stage0_t_hat_a);
            if let Some(tb) = lay_a.tb_block {
                let tb_off = tb.offset * R128_D;
                dst[tb_off..tb_off + a.state.stage0_t_hat_b.len()]
                    .copy_from_slice(&a.state.stage0_t_hat_b);
            }
            dst[az_off..az_off + z_hat_a.len()].copy_from_slice(&z_hat_a);
            aux_cs.push(Some(cs_a));
        } else {
            w_next[base_s..base_s + len_s].copy_from_slice(a.witness);
            aux_cs.push(None);
        }
    }

    // 3. One shared Stage-1 commitment `u_next` (or compact tail precommit when stages.len() == 1)
    let kn_n = lay0.out_polys * R128_D;
    let beta_joint = ((kn_n as f64).sqrt() * 128.0).ceil() as u128;
    let is_compact_last = main_params.stages.len() == 1
        && (main_params.compact_tail.is_some()
            || main_params.compact32_tail.is_some()
            || main_params.ultra_tail.is_some());

    let mut stage0_ct_pre: Option<(CompactPreCommit, Kn32x32)> = None;
    let mut stage0_ct32_pre: Option<(Compact32PreCommit, Bin1Proj256)> = None;
    let mut stage0_ul_pre: Option<(UltraPreCommit, Bin1Proj256)> = None;

    let (u_next, next_t_hat_a, next_t_hat_b, y_next, y_nonce, mut l_vec) = if is_compact_last {
        if let Some(ct_p) = &main_params.compact_tail {
            stage0_ct_pre = Some(precommit_compact_tail(ct_p, &w_next, &mut tr));
        } else if let Some(ct32_p) = &main_params.compact32_tail {
            stage0_ct32_pre = Some(precommit_compact32_tail(ct32_p, &w_next, &mut tr));
        } else if let Some(ul_p) = &main_params.ultra_tail {
            stage0_ul_pre = Some(precommit_ultra_tail(ul_p, &w_next, &mut tr));
        }
        let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
        let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
        let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");
        let l_vec = build_bridge_linear_vec_core(
            st0,
            &cs_main,
            main_r,
            &alpha_b_m,
            None,
            &alpha_a_m,
            &alpha_z_m,
            gamma_m,
        );
        (Q64SisNode::zero(0), Vec::new(), Vec::new(), Vec::new(), 0u16, l_vec)
    } else {
        let (u_next, next_t_hat_a, next_t_hat_b) = if main_params.stages.len() > 1 {
            commit_2tier_stage(&main_params.stages[1], &w_next)
        } else {
            (main_params.tail.tree.commit_i64(&w_next), Vec::new(), Vec::new())
        };
        u_next.absorb_into(b"u_next", &mut tr);

        if main_params.tail_mode == TailMode::Ultra {
            let (b2, y_next) = Bin1Proj2Level::sample_and_apply_resampled(
                &mut tr,
                b"bin1_2l_pi",
                &w_next,
                kn_n,
                kn_n,
                beta_joint,
            );
            tr.absorb_bytes(b"bin1_2l_nonce", &b2.nonce.to_le_bytes());
            absorb_kn_y(b"kn_y", &y_next, &mut tr);

            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let l_vec = build_bridge_linear_vec_bin1_2l(
                st0,
                &cs_main,
                main_r,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                &b2,
                &eta_next,
                gamma_m,
            );
            (u_next, next_t_hat_a, next_t_hat_b, y_next, b2.nonce, l_vec)
        } else {
            // 4. One shared KN denominator reset over the full `out_polys * 128` joint vector
            let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
            let y_next = kn_next.apply_i64(&w_next);
            absorb_kn_y(b"kn_y", &y_next, &mut tr);

            // 5. One shared Bridge-0 linear vector & degree-2 sumcheck
            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let l_vec = build_bridge_linear_vec(
                st0,
                &cs_main,
                main_r,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                &kn_next,
                &eta_next,
                gamma_m,
            );
            (u_next, next_t_hat_a, next_t_hat_b, y_next, 0u16, l_vec)
        }
    };

    for ((a, slot), cs_opt) in aux_items.iter().zip(slots.iter()).zip(aux_cs.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        let base_s = slot.offset_polys * R128_D;
        let len_s = slot.size_polys * R128_D;
        if slot.is_two_tier {
            let st_a = &a.params.stages[0];
            let lay_a = &st_a.layout;
            let alpha_b_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_a_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa * R128_D);
            let alpha_z_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma_a = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let l_aux = build_bridge_linear_vec_core(
                st_a,
                cs_opt.as_ref().unwrap(),
                a.r_query,
                &alpha_b_a,
                None,
                &alpha_a_a,
                &alpha_z_a,
                gamma_a,
            );
            let dst = &mut l_vec[base_s..base_s + len_s];
            for i in 0..len_s {
                dst[i] = dst[i].add(delta.mul(l_aux[i]));
            }
        } else {
            let alpha_a =
                challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
            let gamma_a = challenge_q64_ext(&mut tr, b"aux_direct_gamma");
            let t_vec = a.params.tail.tree.expand_transpose_q64(&alpha_a);
            let eq_vec = build_eq_table_q64_lsb(a.r_query);
            let dg = delta.mul(gamma_a);
            let dst = &mut l_vec[base_s..base_s + len_s];
            for i in 0..len_s {
                dst[i] = dst[i].add(delta.mul(t_vec[i])).add(dg.mul(eq_vec[i]));
            }
        }
    }

    let (bridge_sc, r_next) = prove_deg2_q64_small(&w_next, l_vec, &mut tr, b"bridge_sc");
    let cur_claim = bridge_sc.final_a;
    let mut stage_proofs = Vec::with_capacity(main_params.stages.len());
    stage_proofs.push(KestrelStageProof {
        u_next,
        y_next,
        y_nonce,
        bridge_sc,
    });

    open_remaining_stages_and_tail(
        main_params,
        1,
        w_next,
        next_t_hat_a,
        next_t_hat_b,
        r_next,
        cur_claim,
        None,
        None,
        stage_proofs,
        stage0_ct_pre,
        stage0_ct32_pre,
        stage0_ul_pre,
        tr,
    )
}

/// Verify a fused Stage-0 Kestrel proof binding `main_comm` and all `aux_items` simultaneously.
#[allow(clippy::too_many_arguments)]
pub fn verify_fused_with_seed_inner(
    main_params: &KestrelParams,
    main_comm: &KestrelCommitment,
    main_r: &[Q64Ext],
    main_claim: Q64Ext,
    aux_items: &[FusedAuxVerifyItem<'_>],
    proof: &KestrelProof,
    extra_seed: &[u8; 32],
) -> Result<(), VerifyError> {
    let aux_param_refs: Vec<&KestrelParams> = aux_items.iter().map(|a| a.params).collect();
    let slots = plan_fused_aux_slots(main_params, &aux_param_refs)
        .ok_or(VerifyError::InvalidDimension("fused aux slots invalid"))?;
    if main_r.len() != main_params.mu || main_comm.root.kappa() != main_params.profile.kappa() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: main dimension or rank mismatch",
        ));
    }
    if proof.stages.len() != main_params.stages.len() {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: proof stage count mismatch",
        ));
    }
    match main_params.tail_mode {
        TailMode::Q64 => {
            if proof.tail_rounds.len() != main_params.tail.arities.len()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Q64 tail mismatch",
                ));
            }
        }
        TailMode::Compact36 => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_none()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Compact36 tail mismatch",
                ));
            }
        }
        TailMode::Compact32 => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_none()
                || proof.ultra_tail.is_some()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Compact32 tail mismatch",
                ));
            }
        }
        TailMode::Ultra => {
            if !proof.tail_rounds.is_empty()
                || proof.compact_tail.is_some()
                || proof.compact32_tail.is_some()
                || proof.ultra_tail.is_none()
            {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: Ultra tail mismatch",
                ));
            }
        }
    }
    for a in aux_items {
        if a.r_query.len() != a.params.mu || a.commitment.root.kappa() != a.params.profile.kappa() {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: aux dimension or rank mismatch",
            ));
        }
    }

    let mut tr = Transcript::new(b"kestrel_fused_q64_v1");
    tr.absorb_bytes(b"ext_seed", extra_seed);
    main_comm.root.absorb_into(b"u_main", &mut tr);
    for &ri in main_r {
        ri.absorb_into(b"rq_main", &mut tr);
    }
    main_claim.absorb_into(b"claim_main", &mut tr);
    for a in aux_items {
        a.commitment.root.absorb_into(b"u_aux", &mut tr);
        for &ri in a.r_query {
            ri.absorb_into(b"rq_aux", &mut tr);
        }
        a.claim.absorb_into(b"claim_aux", &mut tr);
    }

    let st0 = &main_params.stages[0];
    let lay0 = &st0.layout;
    let st0_proof = &proof.stages[0];
    let is_compact_last = main_params.stages.len() == 1
        && (main_params.compact_tail.is_some()
            || main_params.compact32_tail.is_some()
            || main_params.ultra_tail.is_some());

    let cs_main = Challenge128::sample_vec(&mut tr, b"fold_c_main", lay0.m_i);
    let mut aux_cs: Vec<Option<Vec<Challenge128>>> = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            aux_cs.push(Some(Challenge128::sample_vec(&mut tr, b"fold_c_aux", lay_a.m_i)));
        } else {
            aux_cs.push(None);
        }
    }

    let kn_n = lay0.out_polys * R128_D;
    let beta_joint = ((kn_n as f64).sqrt() * 128.0).ceil() as u128;

    enum FusedStage0Proj {
        None,
        Kn(KnProjection, Vec<Q64Ext>),
        Bin1_2L(Bin1Proj2Level, Vec<Q64Ext>),
    }

    let mut stage0_ct_kn0: Option<Kn32x32> = None;
    let mut stage0_ct32_b0: Option<Bin1Proj256> = None;
    let mut stage0_ul_b0: Option<Bin1Proj256> = None;

    let (proj0, alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, mut rhs) = if is_compact_last {
        if let Some(ct_p) = &main_params.compact_tail {
            let ct_proof = proof
                .compact_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing compact tail proof"))?;
            stage0_ct_kn0 = Some(verify_precommit_compact_tail(ct_p, ct_proof, &mut tr)?);
        } else if let Some(ct32_p) = &main_params.compact32_tail {
            let ct32_proof = proof
                .compact32_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing compact32 tail proof"))?;
            stage0_ct32_b0 = Some(verify_precommit_compact32_tail(ct32_p, ct32_proof, &mut tr)?);
        } else if let Some(ul_p) = &main_params.ultra_tail {
            let ul_proof = proof
                .ultra_tail
                .as_ref()
                .ok_or(VerifyError::InvalidDimension("missing ultra tail proof"))?;
            stage0_ul_b0 = Some(verify_precommit_ultra_tail(ul_p, ul_proof, &mut tr)?);
        }
        let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
        let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
        let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
        let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");
        let gm3 = gamma_m.mul(gamma_m).mul(gamma_m);
        let rhs = main_comm.root.dot_q64_ext(&alpha_b_m).add(gm3.mul(main_claim));
        (FusedStage0Proj::None, alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
    } else {
        let expected_next_kappa = if main_params.stages.len() > 1 {
            main_params.stages[1].layout.kappa
        } else {
            main_params.profile.kappa()
        };
        if st0_proof.u_next.kappa() != expected_next_kappa {
            return Err(VerifyError::CommitmentMismatch(
                "kestrel_fused: stage0 u_next rank mismatch",
            ));
        }
        st0_proof.u_next.absorb_into(b"u_next", &mut tr);

        if main_params.tail_mode == TailMode::Ultra {
            if st0_proof.y_next.len() != BIN1_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 Bin1_2L y_next length mismatch",
                ));
            }
            let seed1 = tr.challenge_seed(b"bin1_2l_pi");
            let seed2 = tr.challenge_seed(b"bin1_2l_pi");
            let b2 = Bin1Proj2Level::from_seed_and_nonce(seed1, seed2, st0_proof.y_nonce, kn_n, kn_n);
            tr.absorb_bytes(b"bin1_2l_nonce", &st0_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

            let max_sq = BIN1_2L_NORM_SQ_NUM.saturating_mul(beta_joint.saturating_mul(beta_joint));
            if l2_norm_sq_i64(&st0_proof.y_next) > max_sq {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 Bin1_2L norm bound exceeded",
                ));
            }

            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", BIN1_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let gm2 = gamma_m.mul(gamma_m);
            let gm3 = gm2.mul(gamma_m);
            let gm4 = gm3.mul(gamma_m);
            let rhs = main_comm
                .root
                .dot_q64_ext(&alpha_b_m)
                .add(gm3.mul(main_claim))
                .add(gm4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));
            (FusedStage0Proj::Bin1_2L(b2, eta_next), alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
        } else {
            if st0_proof.y_next.len() != KN_OUT {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 y_next length mismatch",
                ));
            }
            let kn_next = KnProjection::sample(&mut tr, b"kn_pi", kn_n, kn_n);
            absorb_kn_y(b"kn_y", &st0_proof.y_next, &mut tr);

            let cfac = KnProjection::completeness_factor(kn_n);
            let max_l2 = cfac * beta_joint;
            if l2_norm_sq_i64(&st0_proof.y_next) > max_l2.saturating_mul(max_l2) {
                return Err(VerifyError::CommitmentMismatch(
                    "kestrel_fused: stage0 KN projection norm bound exceeded",
                ));
            }

            let eta_next = challenge_q64_ext_vec(&mut tr, b"kn_eta", KN_OUT);
            let alpha_b_m = challenge_q64_ext_vec(&mut tr, b"alpha_b", lay0.kappa * R128_D);
            let alpha_a_m = challenge_q64_ext_vec(&mut tr, b"alpha_a", lay0.kappa * R128_D);
            let alpha_z_m = challenge_q64_ext_vec(&mut tr, b"alpha_z", R128_D);
            let gamma_m = challenge_q64_ext(&mut tr, b"bridge_gamma");

            let gm2 = gamma_m.mul(gamma_m);
            let gm3 = gm2.mul(gamma_m);
            let gm4 = gm3.mul(gamma_m);
            let rhs = main_comm
                .root
                .dot_q64_ext(&alpha_b_m)
                .add(gm3.mul(main_claim))
                .add(gm4.mul(dot_eta_y(&eta_next, &st0_proof.y_next)));
            (FusedStage0Proj::Kn(kn_next, eta_next), alpha_b_m, alpha_a_m, alpha_z_m, gamma_m, rhs)
        }
    };

    enum AuxVerifyChallenge {
        TwoTier {
            delta: Q64Ext,
            alpha_b: Vec<Q64Ext>,
            alpha_a: Vec<Q64Ext>,
            alpha_z: Vec<Q64Ext>,
            gamma: Q64Ext,
        },
        Direct {
            delta: Q64Ext,
            alpha: Vec<Q64Ext>,
            gamma: Q64Ext,
        },
    }
    let mut aux_chals = Vec::with_capacity(aux_items.len());
    for (a, slot) in aux_items.iter().zip(slots.iter()) {
        let delta = challenge_q64_ext(&mut tr, b"aux_delta");
        if slot.is_two_tier {
            let lay_a = &a.params.stages[0].layout;
            let alpha_b = challenge_q64_ext_vec(&mut tr, b"aux_alpha_b", lay_a.kappa * R128_D);
            let alpha_a = challenge_q64_ext_vec(&mut tr, b"aux_alpha_a", lay_a.kappa * R128_D);
            let alpha_z = challenge_q64_ext_vec(&mut tr, b"aux_alpha_z", R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_bridge_gamma");
            let g3 = gamma.mul(gamma).mul(gamma);
            let term = a.commitment.root.dot_q64_ext(&alpha_b).add(g3.mul(a.claim));
            rhs = rhs.add(delta.mul(term));
            aux_chals.push(AuxVerifyChallenge::TwoTier {
                delta,
                alpha_b,
                alpha_a,
                alpha_z,
                gamma,
            });
        } else {
            let alpha = challenge_q64_ext_vec(&mut tr, b"aux_direct_alpha", lay0.kappa * R128_D);
            let gamma = challenge_q64_ext(&mut tr, b"aux_direct_gamma");
            let term = a.commitment.root.dot_q64_ext(&alpha).add(gamma.mul(a.claim));
            rhs = rhs.add(delta.mul(term));
            aux_chals.push(AuxVerifyChallenge::Direct {
                delta,
                alpha,
                gamma,
            });
        }
    }

    let mu_next = kn_n.trailing_zeros() as usize;
    let (r_next, final_a, final_b) =
        verify_deg2_q64(rhs, mu_next, &st0_proof.bridge_sc, &mut tr, b"bridge_sc")
            .map_err(VerifyError::SumcheckFailed)?;

    let r_next_coeff = &r_next[..R128_LOG_D];
    let r_next_poly = &r_next[R128_LOG_D..];
    let (main_b, aux_b) = par_join(
        || match &proj0 {
            FusedStage0Proj::None => eval_bridge_linear_at_core(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                gamma_m,
            ),
            FusedStage0Proj::Kn(kn_next, eta_next) => eval_bridge_linear_at(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                kn_next,
                eta_next,
                gamma_m,
            ),
            FusedStage0Proj::Bin1_2L(b2, eta_next) => eval_bridge_linear_at_bin1_2l(
                st0,
                &cs_main,
                main_r,
                &r_next,
                &alpha_b_m,
                None,
                &alpha_a_m,
                &alpha_z_m,
                b2,
                eta_next,
                gamma_m,
            ),
        },
        || {
            let mut acc = Q64Ext::ZERO;
            for (((a, slot), cs_opt), chal) in aux_items
                .iter()
                .zip(slots.iter())
                .zip(aux_cs.iter())
                .zip(aux_chals.iter())
            {
                let blk_eq = eval_eq_bits_q64(
                    &r_next_poly[slot.log_size..],
                    slot.offset_polys >> slot.log_size,
                );
                let mut r_sub = Vec::with_capacity(R128_LOG_D + slot.log_size);
                r_sub.extend_from_slice(r_next_coeff);
                r_sub.extend_from_slice(&r_next_poly[..slot.log_size]);
                match chal {
                    AuxVerifyChallenge::TwoTier {
                        delta,
                        alpha_b,
                        alpha_a,
                        alpha_z,
                        gamma,
                    } => {
                        let eval_aux = eval_bridge_linear_at_core(
                            &a.params.stages[0],
                            cs_opt.as_ref().unwrap(),
                            a.r_query,
                            &r_sub,
                            alpha_b,
                            None,
                            alpha_a,
                            alpha_z,
                            *gamma,
                        );
                        acc = acc.add(delta.mul(blk_eq).mul(eval_aux));
                    }
                    AuxVerifyChallenge::Direct {
                        delta,
                        alpha,
                        gamma,
                    } => {
                        let t_eval = a.params.tail.tree.eval_transpose_at_q64(alpha, &r_sub);
                        let eq_eval = eval_eq_q64_lsb(a.r_query, &r_sub);
                        let eval_aux = t_eval.add(gamma.mul(eq_eval));
                        acc = acc.add(delta.mul(blk_eq).mul(eval_aux));
                    }
                }
            }
            acc
        },
    );
    let expected_b = main_b.add(aux_b);

    if final_b != expected_b {
        return Err(VerifyError::CommitmentMismatch(
            "kestrel_fused: bridge sumcheck final_b mismatch",
        ));
    }

    verify_remaining_stages_and_tail(
        main_params,
        1,
        st0_proof.u_next.clone(),
        r_next,
        final_a,
        proof,
        stage0_ct_kn0,
        stage0_ct32_b0,
        stage0_ul_b0,
        tr,
    )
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

    #[test]
    fn test_sparse_one_hot_bit_exact_and_gadget_b8_points() {
        let seed = [0x5Au8; 32];
        let ext_seed = [0xA5u8; 32];
        let num_cols = 5usize; // padded to 8
        let t_len = 1usize << 11; // 2048 cycles
        let k_len = 16usize; // K = 16 -> poly_len = 2^15 -> m_len = 8 * 2^15 = 2^18
        let m_len = num_cols.next_power_of_two() * t_len * k_len;
        let params = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile128, 1, None);

        let mut prng = FastPrng::from_seed(&seed, 777);
        let mut hot_indices = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            let mut col = vec![u8::MAX; t_len];
            for item in col.iter_mut() {
                let r = prng.next_u64();
                if r & 7 != 0 {
                    *item = (r % (k_len as u64)) as u8;
                }
            }
            hot_indices.push(col);
        }
        let oh = SparseOneHotWitness {
            num_cols,
            t_len,
            k_len,
            hot_indices,
        };
        let dense = oh.to_dense_i64(m_len);

        let st_oh = commit_one_hot_inner(&params, &oh);
        let st_dn = commit_inner(&params, &dense);
        assert_eq!(st_oh.commitment, st_dn.commitment, "one-hot root must match dense bit-exactly");
        assert_eq!(st_oh.stage0_t_hat_a, st_dn.stage0_t_hat_a);
        assert_eq!(st_oh.stage0_t_hat_b, st_dn.stage0_t_hat_b);

        let mut tr = Transcript::new(b"test_oh_q");
        let r_q = challenge_q64_ext_vec(&mut tr, b"rq", params.mu);
        let claim = eval_mle_i64_q64_lsb(&dense, &r_q);

        let pf_oh = open_one_hot_with_seed_inner(&params, &st_oh, &oh, &r_q, claim, Some(&ext_seed));
        let pf_dn = open_with_seed_inner(&params, &st_dn, &dense, &r_q, claim, &ext_seed);
        assert_eq!(pf_oh.to_bytes(), pf_dn.to_bytes(), "one-hot proof must match dense bit-exactly");
        assert!(verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &ext_seed).is_ok());
        let bad_seed = [0xA4u8; 32];
        assert!(verify_with_seed_inner(&params, &st_oh.commitment, &r_q, claim, &pf_oh, &bad_seed).is_err());

        // Gadget base-2^8 point for F_q and Q64Ext polynomials
        let len = 1usize << 12;
        let f_base: Vec<u64> = (0..len).map(|_| q_canon(prng.next_u64())).collect();
        let w_base = decompose_q64_poly_b8(&f_base);
        let r_poly = challenge_q64_ext_vec(&mut tr, b"r_poly", 12);
        let eq_poly = build_eq_table_q64_lsb(&r_poly);
        let mut expected_base = Q64Ext::ZERO;
        for i in 0..len {
            expected_base = expected_base.add(eq_poly[i].scale_base(f_base[i]));
        }
        let (r_gad, c_base) = gadget_b8_point_q64();
        let mut r_full = r_poly.clone();
        r_full.extend_from_slice(&r_gad);
        assert_eq!(eval_mle_i64_q64_lsb(&w_base, &r_full), expected_base.mul(c_base));

        let f_ext: Vec<Q64Ext> = (0..len)
            .map(|_| Q64Ext { c0: q_canon(prng.next_u64()), c1: q_canon(prng.next_u64()) })
            .collect();
        let w_ext = decompose_q64_ext_poly_b8(&f_ext);
        let mut expected_ext = Q64Ext::ZERO;
        for i in 0..len {
            expected_ext = expected_ext.add(eq_poly[i].mul(f_ext[i]));
        }
        let (r_gad_ext, c_ext) = gadget_b8_point_ext2();
        let mut r_full_ext = r_poly;
        r_full_ext.extend_from_slice(&r_gad_ext);
        assert_eq!(eval_mle_i64_q64_lsb(&w_ext, &r_full_ext), expected_ext.mul(c_ext));
    }

    #[test]
    fn test_fused_one_hot_and_aux_both_modes_and_tamper() {
        let seed = [0x61u8; 32];
        let ext_seed = [0x99u8; 32];
        let mut prng = FastPrng::from_seed(&seed, 777);

        // Test BOTH DirectTailTree (aux m_len = 2^14 -> 128p) AND TwoTierStage0 (Jolt 40-col ratio: main 2^24, aux 2^19)
        // across BOTH TailMode::Q64 and TailMode::Ultra!
        for &tail_mode in &[TailMode::Q64, TailMode::Ultra] {
            for &(t_len, num_cols, aux_m_len) in &[
                (1usize << 11, 10usize, 1usize << 14),
                (1usize << 14, 40usize, 1usize << 19),
            ] {
                let k_len = 16usize;
                let main_m_len = (num_cols.next_power_of_two()) * t_len * k_len;
                let main_params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    main_m_len,
                    KestrelProfile::Profile128,
                    1,
                    None,
                    tail_mode,
                );
                let aux_params = KestrelParams::setup_with_tail_mode(
                    &seed,
                    aux_m_len,
                    KestrelProfile::Profile128,
                    2,
                    None,
                    tail_mode,
                );
                let slots = plan_fused_aux_slots(&main_params, &[&aux_params]).expect("must fit in padding");
                assert_eq!(slots[0].is_two_tier, !aux_params.stages.is_empty());

                let mut hot_indices = vec![vec![u8::MAX; t_len]; num_cols];
                for c in 0..num_cols {
                    for t in 0..t_len {
                        if (prng.next_u64() & 3) != 0 {
                            hot_indices[c][t] = (prng.next_u64() % k_len as u64) as u8;
                        }
                    }
                }
                let oh = SparseOneHotWitness { num_cols, t_len, k_len, hot_indices };
                let main_state = commit_one_hot_inner(&main_params, &oh);
                let main_dense = oh.to_dense_i64(main_m_len);

                let aux_w: Vec<i64> = (0..aux_m_len)
                    .map(|_| ((prng.next_u64() % 255) as i64) - 127)
                    .collect();
                let aux_state = commit_inner(&aux_params, &aux_w);

                let mut tr = Transcript::new(b"fused_test");
                let r_main = challenge_q64_ext_vec(&mut tr, b"rm", main_params.mu);
                let claim_main = eval_mle_i64_q64_lsb(&main_dense, &r_main);
                let r_aux = challenge_q64_ext_vec(&mut tr, b"ra", aux_params.mu);
                let claim_aux = eval_mle_i64_q64_lsb(&aux_w, &r_aux);

                let proof = open_fused_one_hot_with_seed_inner(
                    &main_params,
                    &main_state,
                    &oh,
                    &r_main,
                    claim_main,
                    &[FusedAuxOpenItem {
                        params: &aux_params,
                        state: &aux_state,
                        witness: &aux_w,
                        r_query: &r_aux,
                        claim: claim_aux,
                    }],
                    &ext_seed,
                );
                let bytes = proof.to_bytes();
                let dec = KestrelProof::from_bytes(&bytes, &main_params).expect("wire decode");

                let verify_items = [FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_state.commitment,
                    r_query: &r_aux,
                    claim: claim_aux,
                }];
                verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main,
                    &verify_items,
                    &dec,
                    &ext_seed,
                )
                .expect("honest fused proof must verify");

                // Tamper 1: wrong aux claim must fail
                let bad_aux_items = [FusedAuxVerifyItem {
                    params: &aux_params,
                    commitment: &aux_state.commitment,
                    r_query: &r_aux,
                    claim: claim_aux.add(Q64Ext::ONE),
                }];
                assert!(verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main,
                    &bad_aux_items,
                    &dec,
                    &ext_seed,
                )
                .is_err());

                // Tamper 2: wrong main claim must fail
                assert!(verify_fused_with_seed_inner(
                    &main_params,
                    &main_state.commitment,
                    &r_main,
                    claim_main.add(Q64Ext::ONE),
                    &verify_items,
                    &dec,
                    &ext_seed,
                )
                .is_err());
            }
        }
    }
}
