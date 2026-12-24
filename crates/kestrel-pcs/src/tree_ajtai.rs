//! Module-SIS commitment node (`Q64SisNode`) and pure flat unstructured Ajtai engine (`Q64TreeAjtai`)
//! over `R_q = Z_q[Y]/(Y^128 + 1)` for `q = 2^64 - 59`.

use std::sync::{Arc, OnceLock};

use crate::flat_ajtai::{
    FlatStreamKey, FlatWitness, flat_commit_many_cols_i64, flat_commit_many_cols_view,
    flat_commit_single_i16, flat_commit_single_i64, flat_contract_rows_masked_q64,
    flat_contract_rows_q64, flat_eval_transpose_parts, flat_eval_transpose_split_parts,
    flat_expand_transpose_masked_into_q64, flat_expand_transpose_q64,
    flat_expand_transpose_split_prefix_masked_into_q64, flat_expand_transpose_split_q64,
};
#[cfg(test)]
use crate::flat_ajtai::{flat_eval_transpose_masked_parts, flat_expand_transpose_masked_q64};
#[cfg(target_arch = "x86_64")]
use talon_math::arch::avx512::Avx512IfmaToken;
use talon_math::field::goldilocks::{gl_add_nc, gl_mul_nc};
use talon_math::field::q64::{
    DualNegacyclicNtt128, Q64_P, Q64Ext, Q64ExtAcc, R128_D, crt_p1_p2_to_q, p2_add_nc, p2_mul_nc,
    q_add, q_canon, q_mul, q_sub,
};
use talon_math::ring::ifma_ntt::IfmaCrtNtt128;
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::{centered_q64_to_ifma_p, crt_ifma3_to_q, reduce_ifma_acc};
use talon_math::transcript::Transcript;

pub(crate) fn shared_ifma_ntt() -> Arc<IfmaCrtNtt128> {
    static CELL: OnceLock<Arc<IfmaCrtNtt128>> = OnceLock::new();
    Arc::clone(CELL.get_or_init(|| Arc::new(IfmaCrtNtt128::new())))
}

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

    /// Return `true` iff every coefficient of every polynomial is zero.
    #[inline]
    pub fn is_zero(&self) -> bool {
        self.polys.iter().all(|p| p.iter().all(|&c| c == 0))
    }

    /// Return `true` iff every coefficient is strictly canonical (`< Q64_P`).
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.polys.iter().all(|p| p.iter().all(|&c| c < Q64_P))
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

/// Zero-byte seed-streamed flat uniform Module-SIS commitment matrix over `R_q = Z_q[Y]/(Y^128 + 1)`.
///
/// Every entry is streamed deterministically on the fly from a 16-byte SHAKE256-derived
/// `FlatStreamKey` (pure standard unstructured $\mathsf{MSIS}$, zero stored matrix RAM).
#[derive(Clone)]
pub struct Q64TreeAjtai {
    pub kappa: usize,
    pub n_polys: usize,
    pub ntt: Arc<DualNegacyclicNtt128>,
    pub ifma_ntt: Arc<IfmaCrtNtt128>,
    flat_stream: FlatStreamKey,
}

impl Q64TreeAjtai {
    /// Zero-byte, zero-setup flat uniform Module-SIS matrix.
    pub fn setup_flat_stream(
        ntt: Arc<DualNegacyclicNtt128>,
        seed: &[u8; 32],
        domain: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        assert!(n_polys >= 1);
        Self {
            kappa,
            n_polys,
            ntt,
            ifma_ntt: shared_ifma_ntt(),
            flat_stream: FlatStreamKey::from_seed(seed, domain),
        }
    }

    #[inline]
    pub(crate) fn flat_stream_key(&self) -> FlatStreamKey {
        self.flat_stream
    }

    /// L2-hot `rho`-tiled batch commit of `n_cols` columns.
    pub fn commit_many_cols_i64(&self, w: &[i64], n_cols: usize) -> Vec<Q64SisNode> {
        flat_commit_many_cols_i64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            w,
            n_cols,
        )
    }

    /// Zero-copy L2-hot `rho`-tiled batch commit from a [`FlatWitness`] view (`I64`/`I8`/`I32B16`).
    pub(crate) fn commit_many_cols_view(
        &self,
        w: FlatWitness<'_>,
        n_cols: usize,
    ) -> Vec<Q64SisNode> {
        flat_commit_many_cols_view(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            w,
            n_cols,
        )
    }

    /// Serial commit of `n_polys * 128` small `i64` scalars.
    pub fn commit_i64_serial(&self, w: &[i64]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        flat_commit_single_i64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            w,
            false,
        )
    }

    /// Commit a full vector of `n_polys * 128` small `i64` scalars (parallelized across tiles).
    pub fn commit_i64(&self, w: &[i64]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        flat_commit_single_i64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            w,
            true,
        )
    }

    /// Commit half (`n_polys / 2` polynomials) for Split-Root binding.
    pub fn commit_half_i64(&self, w_half: &[i64]) -> Q64SisNode {
        assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
        let half_polys = self.n_polys / 2;
        self.commit_prefix_i64(w_half, half_polys)
    }

    /// Commit a prefix of `prefix_polys` polynomials under columns `0 .. prefix_polys`.
    pub(crate) fn commit_prefix_i64(&self, w_prefix: &[i64], prefix_polys: usize) -> Q64SisNode {
        debug_assert_eq!(w_prefix.len(), prefix_polys * R128_D);
        flat_commit_single_i64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            prefix_polys,
            w_prefix,
            true,
        )
    }

    /// Commit a full vector of `n_polys * 128` compact `i16` scalars (parallelized across tiles).
    pub(crate) fn commit_i16(&self, w: &[i16]) -> Q64SisNode {
        debug_assert_eq!(w.len(), self.n_polys * R128_D);
        flat_commit_single_i16(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            w,
            true,
        )
    }

    /// Commit a prefix of `prefix_polys` compact `i16` polynomials under columns `0 .. prefix_polys`.
    pub(crate) fn commit_prefix_i16(&self, w_prefix: &[i16], prefix_polys: usize) -> Q64SisNode {
        debug_assert_eq!(w_prefix.len(), prefix_polys * R128_D);
        flat_commit_single_i16(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            prefix_polys,
            w_prefix,
            true,
        )
    }

    /// Pre-NTT a `[Q64Ext; 128]` polynomial into its 8 dual-prime 32-bit limb NTT arrays.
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

    /// Expand the full transpose vector `A^T alpha in F_{q^2}^{n_polys * 128}` (prover-side).
    pub fn expand_transpose_q64(&self, alpha_flat: &[Q64Ext]) -> Vec<Q64Ext> {
        flat_expand_transpose_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            alpha_flat,
        )
    }

    /// Split-root transpose expansion: returns `[B_left^T alpha_left, B_right^T alpha_right]`.
    pub fn expand_transpose_split_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
    ) -> Vec<Q64Ext> {
        assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
        flat_expand_transpose_split_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys / 2,
            alpha_left,
            alpha_right,
        )
    }

    /// Masked transpose expansion skipping periodic zero-padding columns `j % stride >= active`.
    #[cfg(test)]
    pub(crate) fn expand_transpose_masked_q64(
        &self,
        alpha_flat: &[Q64Ext],
        active_in_stride: usize,
        stride: usize,
    ) -> Vec<Q64Ext> {
        flat_expand_transpose_masked_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            alpha_flat,
            Some((active_in_stride, stride)),
        )
    }

    /// Direct in-place `A^T alpha` expansion into `dst` (`n_polys * 128` elements, zero temp Vec).
    pub(crate) fn expand_transpose_into_q64(&self, alpha_flat: &[Q64Ext], dst: &mut [Q64Ext]) {
        flat_expand_transpose_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            alpha_flat,
            None,
            dst,
        );
    }

    /// Direct in-place masked `A^T alpha` expansion into `dst` (`n_polys * 128` elements).
    pub(crate) fn expand_transpose_masked_into_q64(
        &self,
        alpha_flat: &[Q64Ext],
        active_in_stride: usize,
        stride: usize,
        dst: &mut [Q64Ext],
    ) {
        flat_expand_transpose_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            self.n_polys,
            alpha_flat,
            Some((active_in_stride, stride)),
            dst,
        );
    }

    /// Direct in-place split-root transpose expansion into `dst` (`n_polys * 128` elements).
    pub(crate) fn expand_transpose_split_into_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        dst: &mut [Q64Ext],
    ) {
        assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
        let half = self.n_polys / 2;
        flat_expand_transpose_split_prefix_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            half,
            half,
            alpha_left,
            alpha_right,
            None,
            dst,
        );
    }

    /// Direct in-place masked split-root transpose expansion into `dst`.
    pub(crate) fn expand_transpose_split_masked_into_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        active_in_stride: usize,
        stride: usize,
        dst: &mut [Q64Ext],
    ) {
        assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
        let half = self.n_polys / 2;
        flat_expand_transpose_split_prefix_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            half,
            half,
            alpha_left,
            alpha_right,
            Some((active_in_stride, stride)),
            dst,
        );
    }

    /// Direct in-place split-root prefix transpose expansion into `dst` (`(left+right) * 128`).
    pub(crate) fn expand_transpose_split_prefix_into_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        left_polys: usize,
        right_polys: usize,
        dst: &mut [Q64Ext],
    ) {
        flat_expand_transpose_split_prefix_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            left_polys,
            right_polys,
            alpha_left,
            alpha_right,
            None,
            dst,
        );
    }

    /// Direct in-place masked split-root prefix transpose expansion into `dst`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_transpose_split_prefix_masked_into_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        left_polys: usize,
        right_polys: usize,
        active_in_stride: usize,
        stride: usize,
        dst: &mut [Q64Ext],
    ) {
        flat_expand_transpose_split_prefix_masked_into_q64(
            self.flat_stream,
            &self.ntt,
            &self.ifma_ntt,
            self.kappa,
            left_polys,
            right_polys,
            alpha_left,
            alpha_right,
            Some((active_in_stride, stride)),
            dst,
        );
    }

    /// Fused Dual-NTT leaf contraction across all `kappa` rows:
    /// computes `sum_{k=0}^{kappa-1} <aks[k] * eq_coeff mod (Y^128+1), cur[k]>`.
    pub(crate) fn eval_leaf_ntt_dot(
        &self,
        aks: &[[Q64Ext; R128_D]],
        cur: &[[Q64Ext; R128_D]],
        eq_coeff: &[Q64Ext],
    ) -> Q64Ext {
        #[cfg(target_arch = "x86_64")]
        if let Some(ifma) = Avx512IfmaToken::try_new().filter(|_| aks.len() <= 16) {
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
                    ifma.ifma_ntt128_fwd(&mut a0, plan);
                    ifma.ifma_ntt128_fwd(&mut a1, plan);
                    ifma.ifma_ntt128_fwd(&mut b0, plan);
                    ifma.ifma_ntt128_fwd(&mut b1, plan);
                    ifma.ifma_deferred_mac_128(&mut c0_lo, &mut c0_hi, &a0, &b0);
                    ifma.ifma_deferred_mac_128(&mut c0_lo, &mut c0_hi, &a1, &b1);
                    ifma.ifma_deferred_mac_128(&mut c0_lo, &mut c0_hi, &a1, &b1);
                    ifma.ifma_deferred_mac_128(&mut c1_lo, &mut c1_hi, &a0, &b1);
                    ifma.ifma_deferred_mac_128(&mut c1_lo, &mut c1_hi, &a1, &b0);
                }
                for i in 0..R128_D {
                    c0_r[r][i] = reduce_ifma_acc(c0_lo[i], c0_hi[i], plan.p, plan.c);
                    c1_r[r][i] = reduce_ifma_acc(c1_lo[i], c1_hi[i], plan.p, plan.c);
                }
                ifma.ifma_ntt128_inv(&mut c0_r[r], plan);
                ifma.ifma_ntt128_inv(&mut c1_r[r], plan);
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
        let shift64 = 59u64;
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

    /// Verifier MLE `(A^T alpha)~(r)` via zero-NTT flat contraction.
    pub fn eval_transpose_at_q64(&self, alpha_flat: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let (aks, cur, eq_coeff) =
            flat_eval_transpose_parts(self.flat_stream, self.kappa, self.n_polys, alpha_flat, r);
        self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff)
    }

    /// Split-root verifier MLE for `[B_left^T alpha_left, B_right^T alpha_right]`.
    pub fn eval_transpose_split_at_q64(
        &self,
        alpha_left: &[Q64Ext],
        alpha_right: &[Q64Ext],
        r: &[Q64Ext],
    ) -> Q64Ext {
        assert!(self.n_polys >= 2, "split-root requires n_polys >= 2");
        let (aks, cur, eq_coeff) = flat_eval_transpose_split_parts(
            self.flat_stream,
            self.kappa,
            self.n_polys,
            alpha_left,
            alpha_right,
            r,
        );
        self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff)
    }

    /// Masked verifier MLE skipping periodic zero-padding columns `j % stride >= active`.
    #[cfg(test)]
    pub(crate) fn eval_transpose_masked_at_q64(
        &self,
        alpha_flat: &[Q64Ext],
        r: &[Q64Ext],
        active_in_stride: usize,
        stride: usize,
    ) -> Q64Ext {
        let (aks, cur, eq_coeff) = flat_eval_transpose_masked_parts(
            self.flat_stream,
            self.kappa,
            self.n_polys,
            alpha_flat,
            r,
            Some((active_in_stride, stride)),
        );
        self.eval_leaf_ntt_dot(&aks, &cur, &eq_coeff)
    }

    /// Verifier MLE contraction for an explicit polynomial weight vector `eq_poly` (supporting
    /// non-power-of-2 active column prefixes and arbitrary offsets), with optional periodic mask.
    pub(crate) fn eval_transpose_with_eq_q64(
        &self,
        alpha_flat: &[Q64Ext],
        eq_poly: &[Q64Ext],
        eq_coeff: &[Q64Ext],
        mask: Option<(usize, usize)>,
    ) -> Q64Ext {
        debug_assert_eq!(alpha_flat.len(), self.kappa * R128_D);
        debug_assert_eq!(eq_coeff.len(), R128_D);
        if eq_poly.is_empty() {
            return Q64Ext::ZERO;
        }
        let mut cur = vec![[Q64Ext::ZERO; R128_D]; self.kappa];
        for k in 0..self.kappa {
            cur[k].copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
        }
        let aks = match mask {
            Some((act, st)) if act < st => {
                flat_contract_rows_masked_q64(self.flat_stream, self.kappa, eq_poly, act, st)
            }
            _ => flat_contract_rows_q64(self.flat_stream, self.kappa, eq_poly),
        };
        self.eval_leaf_ntt_dot(&aks, &cur, eq_coeff)
    }
}
