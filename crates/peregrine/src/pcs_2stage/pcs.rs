#![allow(dead_code)]
//! Full 2-Stage `KestrelPcs` commit, open, and verify over Goldilocks rings.

use super::challenge::*;
use super::sumcheck::*;
use super::tail32::*;
use super::tree::*;
use super::{
    EXT_ELEM_WIRE_BYTES, KESTREL_D, KESTREL_ELL,
    KESTREL_KAPPA, KESTREL_KL_STRIDE, KESTREL_LOG_D, KESTREL_MAX_LEAF_L2_SQ, KESTREL_N_SIS, NTT_64, TAIL_D, TAIL_KAPPA,
    TAIL_LEAF_POLYS_32, TREE_LEAF_POLYS,
};
use talon_math::field::ext_field::{ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    build_eq_table_gl2_lsb, eval_eq_gl2_lsb, Gl2,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::sumcheck::generic::{build_eq_table_lsb, eval_eq_lsb, prove_deg2_small, verify_deg2, SumcheckProofDeg2};
use talon_math::transcript::Transcript;


// =============================================================================
// Full 2-Stage Kestrel PCS (`KestrelPcs`, `KestrelCommit`, `KestrelOpening`)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KestrelCommit {
    pub root: GlSisNode,
    pub digest: [u8; 32],
}

#[derive(Clone, Debug)]
pub struct KestrelCommitState {
    pub comm: KestrelCommit,
    pub t_hat_slice: Vec<i64>,
}

/// Complete Full 2-Stage Kestrel Opening Proof (~55–58 KiB opening + ~7.3 KiB outer = **< 65 KiB at 32K!**).
#[derive(Clone, Debug)]
pub struct KestrelOpening {
    /// Stage 1: commitment to base-digit column evaluations `Z_1` (`3.00 KiB`)
    pub u_z1: GlSisNode,
    /// Stage 1->2 binding: level-2 `a3` commitment to `T_hat_2` (`3.00 KiB`)
    pub u_t2: GlSisNode,
    /// Bridge 1 linear sumchecks on `W_2`
    pub sc_b1_p0: SumcheckProofDeg2,
    pub sc_b1_p1: SumcheckProofDeg2Gl2,
    /// Stage 2: level-2 `a3` commitment to `Z_2` (`3.00 KiB`)
    pub u_z2: GlSisNode,
    /// Stage 2->3 binding: level-1 `a3` commitment to `w_2` (`3.00 KiB`; replaces `u_w3` AND tail lvl-0 `c_left`!)
    pub u_w2: GlSisNode,
    /// Bridge 2 linear sumchecks on `W_3`
    pub sc_b2_p0: SumcheckProofDeg2,
    pub sc_b2_p1: SumcheckProofDeg2Gl2,
    /// Tiny `d = 32` Goldilocks-only binary tail settling `W_3` (`<= 4,096` deg-32 polys) at `(r3_p0, r3_p1)`!
    pub tail: GlTail32Opening,
}

impl KestrelOpening {
    pub fn wire_bytes(&self) -> usize {
        let sz_nodes = 4 * GlSisNode::wire_bytes(); // u_z1, u_t2, u_z2, u_w2 (4 * 3.00 = 12.00 KiB)
        let sz_b1 = self.sc_b1_p0.rounds.len() * 2 * EXT_ELEM_WIRE_BYTES
            + 2 * EXT_ELEM_WIRE_BYTES
            + self.sc_b1_p1.wire_bytes();
        let sz_b2 = self.sc_b2_p0.rounds.len() * 2 * EXT_ELEM_WIRE_BYTES
            + 2 * EXT_ELEM_WIRE_BYTES
            + self.sc_b2_p1.wire_bytes();
        let sz_tail = self.tail.wire_bytes();
        sz_nodes + sz_b1 + sz_b2 + sz_tail
    }
}

pub struct KestrelPcs {
    pub s_len: usize,
    pub s_polys: usize,
    pub fp0: ExtFieldParams,
    pub ntt0_64: NttPlan,

    // Stage 1 shape (`d = 64`)
    pub r1: usize,
    pub m_per: usize,
    pub m1: usize,
    pub t1_polys: usize, // 32 * m1
    pub z1_polys: usize, // 32 * m1
    pub s1_half: usize,  // max(r1, 64 * m1)
    pub n_w2: usize,     // 2 * s1_half

    // Stage 2 shape (`d = 64` for `a2`, `d = 32` shared tree `a3` for `bt2, bz2, u_w2, tail`!)
    pub r2: usize,
    pub m2: usize,
    pub t2_polys: usize, // 32 * m2 (deg-64 polys)
    pub z2_polys: usize, // 32 * m2 (deg-64 polys)
    pub s2_half: usize,  // max(r2, 64 * m2) (deg-64 polys)
    pub n_w3: usize,     // 2 * s2_half (deg-64 polys -> 4 * s2_half deg-32 polys!)

    // Tree-Ajtai matrices (Goldilocks-only, `3.00 KiB/node`!)
    pub a1: GlTreeAjtai,    // n_polys = r1 (d = 64)
    pub b1: GlTreeAjtai,    // n_polys = t1_polys (d = 64)
    pub bz1: GlTreeAjtai,   // n_polys = z1_polys (d = 64)
    pub a2: GlTreeAjtai,    // n_polys = r2 (d = 64)
    /// Shared `d = 32` Tree-Ajtai (`n_polys_32 = 2 * n_w3`):
    /// - lvl 0: full `W_3`, lvl 1 left: `w_2` (`u_w2`), lvl 2: `T_hat_2` (`u_t2`) & `Z_2` (`u_z2`)!
    pub a3: GlTreeAjtai32,
}

impl KestrelPcs {
    pub fn setup(seed: [u8; 32], s_len: usize) -> Self {
        assert!(
            s_len.is_power_of_two() && s_len >= 4096,
            "KestrelPcs requires power-of-2 s_len >= 4096 (n_sigs >= 8)"
        );
        let s_polys = s_len / KESTREL_D;
        let mut m_per = 2usize;
        while m_per * 2 * 16 <= s_polys && (s_polys / (m_per * 2)) >= 64 * (4 * m_per) {
            m_per *= 2;
        }
        while s_polys / m_per < TREE_LEAF_POLYS && m_per > 1 {
            m_per /= 2;
        }
        let r1 = s_polys / m_per;
        let m1 = 4 * m_per;
        let t1_polys = KESTREL_KL_STRIDE * m1;
        let z1_polys = 32 * m1;
        let s1_half = r1.max(t1_polys + z1_polys).next_power_of_two();
        let n_w2 = 2 * s1_half;

        let mut m2 = 2usize;
        while m2 * 2 * TREE_LEAF_POLYS <= n_w2 && (n_w2 / (m2 * 2)) >= 64 * (m2 * 2) {
            m2 *= 2;
        }
        if m2 * 2 * TREE_LEAF_POLYS <= n_w2 {
            let cur_h = (n_w2 / m2).max(64 * m2);
            let nxt_h = (n_w2 / (m2 * 2)).max(64 * m2 * 2);
            if nxt_h <= cur_h {
                m2 *= 2;
            }
        }
        let r2 = n_w2 / m2;
        let t2_polys = KESTREL_KL_STRIDE * m2;
        let z2_polys = 32 * m2;
        let s2_half = r2.max(t2_polys + z2_polys).next_power_of_two();
        // Ensure `2 * n_w3 >= 4 * TAIL_LEAF_POLYS_32` so `a3.n_levels >= 2`!
        let n_w3 = (2 * s2_half).max(2 * TAIL_LEAF_POLYS_32);

        let a1 = GlTreeAjtai::setup(seed, 0xA100_0002, r1, TREE_LEAF_POLYS);
        let b1 = GlTreeAjtai::setup(seed, 0xB100_0002, t1_polys, TREE_LEAF_POLYS);
        let bz1 = GlTreeAjtai::setup(seed, 0xB101_0002, z1_polys, TREE_LEAF_POLYS);
        let a2 = GlTreeAjtai::setup(seed, 0xA200_0002, r2, TREE_LEAF_POLYS);
        let a3 = GlTreeAjtai32::setup(seed, 0xA300_0002, 2 * n_w3, TAIL_LEAF_POLYS_32);

        Self {
            s_len,
            s_polys,
            fp0: ExtFieldParams::F_12289,
            ntt0_64: NttPlan::new(12289, NTT_64),
            r1,
            m_per,
            m1,
            t1_polys,
            z1_polys,
            s1_half,
            n_w2,
            r2,
            m2,
            t2_polys,
            z2_polys,
            s2_half,
            n_w3,
            a1,
            b1,
            bz1,
            a2,
            a3,
        }
    }

    fn commit_stage1_cols(&self, cols: &[&[i64]]) -> Vec<i64> {
        let n_cols = cols.len();
        let col_stride = KESTREL_KL_STRIDE * KESTREL_D; // 32 * 64 = 2048
        let mut t_hat = vec![0i64; n_cols * col_stride];
        let nt = talon_math::config::num_threads()
            .min(n_cols)
            .max(1);
        let ch = n_cols.div_ceil(nt);
        talon_math::config::par_scope(|s| {
            for (tid, dst) in t_hat.chunks_mut(ch * col_stride).enumerate() {
                let start = tid * ch;
                let cnt = dst.len() / col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let col = cols[start + k];
                        let t_node = self.a1.commit_seq(col);
                        let out_col = &mut dst[k * col_stride..(k + 1) * col_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        t_hat
    }

    pub fn commit_witness(&self, s1: &[i64], s2: &[i64], e: &[i64]) -> KestrelCommitState {
        assert_eq!(s1.len(), self.s_len);
        assert_eq!(s2.len(), self.s_len);
        assert_eq!(e.len(), self.s_len);
        let col_len = self.r1 * KESTREL_D;
        let mut cols = Vec::with_capacity(3 * self.m_per);
        for vec in [s1, s2, e] {
            for j in 0..self.m_per {
                cols.push(&vec[j * col_len..(j + 1) * col_len]);
            }
        }
        let t_hat_w = self.commit_stage1_cols(&cols);
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        full_t[..t_hat_w.len()].copy_from_slice(&t_hat_w);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_w");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_w,
        }
    }

    /// Zero-padding compact witness commit taking `e_compact` (`4` ints per 512 scalars, ZERO `e_pad` allocation!).
    /// 100% bit-exact to `commit_witness(s1, s2, &e_pad)`!
    pub fn commit_witness_compact(&self, s1: &[i64], s2: &[i64], e_compact: &[i64]) -> KestrelCommitState {
        assert_eq!(s1.len(), self.s_len);
        assert_eq!(s2.len(), self.s_len);
        assert_eq!(e_compact.len(), (self.s_len / 512) * 4);
        let col_len = self.r1 * KESTREL_D;
        let e_col_len = (col_len / 512) * 4;
        let col_stride = KESTREL_KL_STRIDE * KESTREL_D;
        let n_cols = 3 * self.m_per;
        let mut t_hat_w = vec![0i64; n_cols * col_stride];
        let nt = talon_math::config::num_threads()
            .min(n_cols)
            .max(1);
        let ch = n_cols.div_ceil(nt);
        let m_per = self.m_per;
        talon_math::config::par_scope(|s| {
            for (tid, dst) in t_hat_w.chunks_mut(ch * col_stride).enumerate() {
                let start = tid * ch;
                let cnt = dst.len() / col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let c_idx = start + k;
                        let t_node = if c_idx < m_per {
                            self.a1.commit_seq(&s1[c_idx * col_len..(c_idx + 1) * col_len])
                        } else if c_idx < 2 * m_per {
                            let j = c_idx - m_per;
                            self.a1.commit_seq(&s2[j * col_len..(j + 1) * col_len])
                        } else {
                            let j = c_idx - 2 * m_per;
                            self.a1.commit_seq_sparse_e(&e_compact[j * e_col_len..(j + 1) * e_col_len])
                        };
                        let out_col = &mut dst[k * col_stride..(k + 1) * col_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        full_t[..t_hat_w.len()].copy_from_slice(&t_hat_w);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_w");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_w,
        }
    }

    pub fn commit_h(&self, h_centered: &[i64]) -> KestrelCommitState {
        assert_eq!(h_centered.len(), self.s_len);
        let col_len = self.r1 * KESTREL_D;
        let mut cols = Vec::with_capacity(self.m_per);
        for j in 0..self.m_per {
            cols.push(&h_centered[j * col_len..(j + 1) * col_len]);
        }
        let t_hat_h = self.commit_stage1_cols(&cols);
        let mut full_t = vec![0i64; self.t1_polys * KESTREL_D];
        let offset = 3 * self.m_per * KESTREL_KL_STRIDE * KESTREL_D;
        full_t[offset..offset + t_hat_h.len()].copy_from_slice(&t_hat_h);
        let root = self.b1.commit(&full_t);
        let digest = root.digest(b"kestrel_comm_h");
        KestrelCommitState {
            comm: KestrelCommit { root, digest },
            t_hat_slice: t_hat_h,
        }
    }

    /// High-speed compact epoch opening taking `e_compact` (`4` ints per 512 scalars, ZERO `e_pad` allocation!).
    /// Uses fused 3-point Stage-1 evaluation, NEON `i32` Stage-1 folding, stack-reduced `a2.commit_seq`,
    /// and parallel Stage-2 evaluation & folding. 100% bit-exact to `open_epoch`!
    #[allow(clippy::too_many_arguments)]
    pub fn open_epoch_compact(
        &self,
        s1: &[i64],
        s2: &[i64],
        e_compact: &[i64],
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        self.open_epoch_inner(s1, s2, None, Some(e_compact), h_centered, st_w, st_h, pt0, pt_h, pt1, tr)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_epoch(
        &self,
        s1: &[i64],
        s2: &[i64],
        e: &[i64],
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        self.open_epoch_inner(s1, s2, Some(e), None, h_centered, st_w, st_h, pt0, pt_h, pt1, tr)
    }

    #[allow(clippy::too_many_arguments)]
    fn open_epoch_inner(
        &self,
        s1: &[i64],
        s2: &[i64],
        e_full: Option<&[i64]>,
        e_compact: Option<&[i64]>,
        h_centered: &[i64],
        st_w: &KestrelCommitState,
        st_h: &KestrelCommitState,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        tr: &mut Transcript,
    ) -> KestrelOpening {
        let prof = std::env::var_os("PEREGRINE_PROFILE").is_some();
        let t_k = std::time::Instant::now();
        let fp0 = self.fp0;
        let col_len = self.r1 * KESTREL_D;
        let e_col_len = (col_len / 512) * 4;
        let log_r1 = self.r1.trailing_zeros() as usize;
        let m_per = self.m_per;

        // ---- STAGE 1: Fused 3-point base-digit column evaluations `Z_1` & commit `u_z1` ----
        let eq_row0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_rowh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_row1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1]);

        let z_col_stride = 32 * KESTREL_D;
        let mut z1 = vec![0i64; self.z1_polys * KESTREL_D];
        let nt = talon_math::config::num_threads()
            .min(self.m1)
            .max(1);
        let ch_m1 = self.m1.div_ceil(nt);
        talon_math::config::par_scope(|s| {
            let eq0_ref = &eq_row0;
            let eqh_ref = &eq_rowh;
            let eq1_ref = &eq_row1;
            for (tid, dst) in z1.chunks_mut(ch_m1 * z_col_stride).enumerate() {
                let start = tid * ch_m1;
                let cnt = dst.len() / z_col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let c_idx = start + k;
                        let out_col = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];
                        let (p0_poly, ph_poly, p1_poly) = if c_idx < m_per {
                            eval_col_p0_ph_p1_fused(
                                &s1[c_idx * col_len..(c_idx + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        } else if c_idx < 2 * m_per {
                            let j = c_idx - m_per;
                            eval_col_p0_ph_p1_fused(
                                &s2[j * col_len..(j + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        } else if c_idx < 3 * m_per {
                            let j = c_idx - 2 * m_per;
                            if let Some(ec) = e_compact {
                                eval_col_sparse_e_fused(
                                    &ec[j * e_col_len..(j + 1) * e_col_len],
                                    eq0_ref,
                                    eqh_ref,
                                    eq1_ref,
                                    fp0,
                                )
                            } else {
                                let ef = e_full.unwrap();
                                eval_col_p0_ph_p1_fused(
                                    &ef[j * col_len..(j + 1) * col_len],
                                    eq0_ref,
                                    eqh_ref,
                                    eq1_ref,
                                    fp0,
                                )
                            }
                        } else {
                            let j = c_idx - 3 * m_per;
                            eval_col_p0_ph_p1_fused(
                                &h_centered[j * col_len..(j + 1) * col_len],
                                eq0_ref,
                                eqh_ref,
                                eq1_ref,
                                fp0,
                            )
                        };
                        for coef in 0..KESTREL_D {
                            for d in 0..10 {
                                out_col[d * KESTREL_D + coef] = center_12289(p0_poly[coef].c[d]);
                                out_col[(10 + d) * KESTREL_D + coef] = center_12289(ph_poly[coef].c[d]);
                            }
                            let d0 = gadget_decompose_u64(p1_poly[coef].c0);
                            let d1 = gadget_decompose_u64(p1_poly[coef].c1);
                            for l in 0..KESTREL_ELL {
                                out_col[(20 + l) * KESTREL_D + coef] = d0[l];
                                out_col[(24 + l) * KESTREL_D + coef] = d1[l];
                            }
                        }
                    }
                });
            }
        });

        let u_z1 = self.bz1.commit(&z1);
        u_z1.absorb_into(b"kestrel_u_z1", tr);
        let ms_z1 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        let c1 = GlRingChallenge64::sample_vec(tr, b"kestrel_c1", self.m1);

        // NEON `i32` Stage-1 folding (accumulates unreduced across ALL `m1` cols, reduces mod `f_64` ONCE/row!)
        let mut w1 = vec![0i64; self.r1 * KESTREL_D];
        let nt_r = talon_math::config::num_threads()
            .min(self.r1 / 16)
            .max(1);
        let ch_r = self.r1.div_ceil(nt_r);
        talon_math::config::par_scope(|s| {
            let c1_ref = &c1;
            for (tid, dst) in w1.chunks_mut(ch_r * KESTREL_D).enumerate() {
                let row_start = tid * ch_r;
                let row_cnt = dst.len() / KESTREL_D;
                s.spawn(move || {
                    let mut w32 = [0i32; 128];
                    let mut w64 = [0i64; 128];
                    for lr in 0..row_cnt {
                        let row = row_start + lr;
                        let r_off = row * KESTREL_D;
                        w32.fill(0);
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &s1[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[j].coeffs,
                            );
                        }
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &s2[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[m_per + j].coeffs,
                            );
                        }
                        if let Some(ec) = e_compact {
                            if row.is_multiple_of(8) {
                                let sig_in_col = row / 8;
                                for j in 0..m_per {
                                    let off = j * e_col_len + sig_in_col * 4;
                                    ring_mac_unreduced_e4_i32_64(
                                        &mut w32,
                                        &ec[off..off + 4],
                                        &c1_ref[2 * m_per + j].coeffs,
                                    );
                                }
                            }
                        } else {
                            let ef = e_full.unwrap();
                            for j in 0..m_per {
                                ring_mac_unreduced_i32_64(
                                    &mut w32,
                                    &ef[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                    &c1_ref[2 * m_per + j].coeffs,
                                );
                            }
                        }
                        for j in 0..m_per {
                            ring_mac_unreduced_i32_64(
                                &mut w32,
                                &h_centered[j * col_len + r_off..j * col_len + r_off + KESTREL_D],
                                &c1_ref[3 * m_per + j].coeffs,
                            );
                        }
                        for t in 0..128 {
                            w64[t] = w32[t] as i64;
                        }
                        reduce_mod_f64_i64(&mut w64);
                        dst[lr * KESTREL_D..(lr + 1) * KESTREL_D].copy_from_slice(&w64[..KESTREL_D]);
                    }
                });
            }
        });

        let mut w2 = vec![0i64; self.n_w2 * KESTREL_D];
        w2[..self.r1 * KESTREL_D].copy_from_slice(&w1);
        let t1_off = self.s1_half * KESTREL_D;
        let t1_w_len = st_w.t_hat_slice.len();
        w2[t1_off..t1_off + t1_w_len].copy_from_slice(&st_w.t_hat_slice);
        w2[t1_off + t1_w_len..t1_off + t1_w_len + st_h.t_hat_slice.len()]
            .copy_from_slice(&st_h.t_hat_slice);
        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        w2[z1_off..z1_off + z1.len()].copy_from_slice(&z1);
        drop((w1, z1));

        // ---- BIND `W_2` BEFORE BRIDGE 1 via `a3` level-2 commitment `u_t2` (ZERO nested threads!) ----
        let col2_len = self.r2 * KESTREL_D;
        let col2_stride = KESTREL_KL_STRIDE * KESTREL_D;
        let qtr_w3_len = (self.n_w3 / 4) * KESTREL_D; // exact level-2 subtree length in scalars!
        let mut t_hat_2_pad = vec![0i64; qtr_w3_len];
        talon_math::config::par_scope(|s| {
            let w2_ref = &w2;
            let nt2 = talon_math::config::num_threads()
                .min(self.m2)
                .max(1);
            let ch2 = self.m2.div_ceil(nt2);
            let active_slice = &mut t_hat_2_pad[..self.t2_polys * KESTREL_D];
            for (tid, dst) in active_slice.chunks_mut(ch2 * col2_stride).enumerate() {
                let start = tid * ch2;
                let cnt = dst.len() / col2_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let col = &w2_ref[(start + k) * col2_len..(start + k + 1) * col2_len];
                        let t_node = self.a2.commit_seq(col);
                        let out_col = &mut dst[k * col2_stride..(k + 1) * col2_stride];
                        for kap in 0..KESTREL_KAPPA {
                            for j in 0..KESTREL_D {
                                let digits = gadget_decompose_u64(t_node.v[kap * KESTREL_D + j]);
                                for l in 0..KESTREL_ELL {
                                    out_col[(kap * KESTREL_ELL + l) * KESTREL_D + j] = digits[l];
                                }
                            }
                        }
                    }
                });
            }
        });
        let u_t2 = self.a3.commit_subtree(&t_hat_2_pad, 2);
        u_t2.absorb_into(b"kestrel_u_t2", tr);
        let ms_w1_t2 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        // ---- BRIDGE 1 ----
        let gamma_row0 = tr.challenge_ext_vec(b"kb1_gr0", KESTREL_D, fp0);
        let gamma_rowh = tr.challenge_ext_vec(b"kb1_grh", KESTREL_D, fp0);
        let eta_0 = tr.challenge_ext_vec(b"kb1_eta0", 4, fp0);
        let l1_p0 = self.build_bridge1_l_p0(pt0, pt_h, &c1, &gamma_row0, &gamma_rowh, &eta_0);
        let (sc_b1_p0, pt2_p0) = prove_deg2_small(l1_p0, &w2, fp0, tr, b"kb1_sc0");

        let alpha_b1 = sample_alpha_64(tr, b"kb1_ab1");
        let alpha_bz1 = sample_alpha_64(tr, b"kb1_abz1");
        let alpha_a1 = sample_alpha_64(tr, b"kb1_aa1");
        let gamma_row1 = tr.challenge_gl2_vec(b"kb1_gr1", KESTREL_D);
        let eta_1 = tr.challenge_gl2_vec(b"kb1_eta1", 3);
        let l1_p1 = self.build_bridge1_l_p1(
            pt1,
            &c1,
            &alpha_b1,
            &alpha_bz1,
            &alpha_a1,
            &gamma_row1,
            &eta_1,
        );
        let (sc_b1_p1, pt2_p1) = prove_deg2_gl2_small(l1_p1, &w2, tr, b"kb1_sc1");
        let ms_b1 = if prof { t_k.elapsed().as_secs_f64() * 1000.0 } else { 0.0 };
        let t_k = std::time::Instant::now();

        // ---- STAGE 2: Parallel `Z_2` -> `u_z2`, parallel fold `W_2 -> w_2` -> `u_w2`! ----
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq2_row0 = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2], fp0);
        let eq2_row1 = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2]);
        let mut z2_pad = vec![0i64; qtr_w3_len];
        {
            let nt2 = talon_math::config::num_threads()
                .min(self.m2)
                .max(1);
            let ch2 = self.m2.div_ceil(nt2);
            let active_z2 = &mut z2_pad[..self.m2 * z_col_stride];
            let w2_ref = &w2;
            let eq0_ref = &eq2_row0;
            let eq1_ref = &eq2_row1;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in active_z2.chunks_mut(ch2 * z_col_stride).enumerate() {
                    let start = tid * ch2;
                    let cnt = dst.len() / z_col_stride;
                    s.spawn(move || {
                        for k in 0..cnt {
                            let j = start + k;
                            let col = &w2_ref[j * col2_len..(j + 1) * col2_len];
                            let out_col = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];
                            let p0_poly = eval_ring_poly_p0_64(col, eq0_ref, fp0);
                            let p1_poly = eval_ring_poly_p1_64(col, eq1_ref);
                            for coef in 0..KESTREL_D {
                                for d in 0..10 {
                                    out_col[d * KESTREL_D + coef] = center_12289(p0_poly[coef].c[d]);
                                }
                                let d0 = gadget_decompose_u64(p1_poly[coef].c0);
                                let d1 = gadget_decompose_u64(p1_poly[coef].c1);
                                for l in 0..KESTREL_ELL {
                                    out_col[(10 + l) * KESTREL_D + coef] = d0[l];
                                    out_col[(14 + l) * KESTREL_D + coef] = d1[l];
                                }
                            }
                        }
                    });
                }
            });
        }
        let u_z2 = self.a3.commit_subtree(&z2_pad, 2);
        u_z2.absorb_into(b"kestrel_u_z2", tr);

        let c2 = GlRingChallenge64::sample_vec(tr, b"kestrel_c2", self.m2);
        let half_w3_len = (self.n_w3 / 2) * KESTREL_D;
        let mut w3 = vec![0i64; self.n_w3 * KESTREL_D];
        {
            let nt_r2 = talon_math::config::num_threads()
                .min(self.r2 / 8)
                .max(1);
            let ch_r2 = self.r2.div_ceil(nt_r2);
            let w2_ref = &w2;
            let c2_ref = &c2;
            let m2 = self.m2;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in w3[..self.r2 * KESTREL_D].chunks_mut(ch_r2 * KESTREL_D).enumerate() {
                    let r_start = tid * ch_r2;
                    let r_cnt = dst.len() / KESTREL_D;
                    s.spawn(move || {
                        for lr in 0..r_cnt {
                            let r_off = (r_start + lr) * KESTREL_D;
                            let dst_poly = &mut dst[lr * KESTREL_D..(lr + 1) * KESTREL_D];
                            for j in 0..m2 {
                                let src = &w2_ref[j * col2_len + r_off..j * col2_len + r_off + KESTREL_D];
                                ring_mac_z_64(dst_poly, src, &c2_ref[j].coeffs);
                            }
                        }
                    });
                }
            });
        }
        drop(w2);
        w3[half_w3_len..half_w3_len + qtr_w3_len].copy_from_slice(&t_hat_2_pad);
        w3[half_w3_len + qtr_w3_len..].copy_from_slice(&z2_pad);
        drop((t_hat_2_pad, z2_pad));

        // Commit ONLY the left half of `W_3` (`w_2` padded) at level 1 -> `u_w2`!
        // Verifier derives `u_w3 = M_0[0]*u_w2 + (M_0[1]*u_t2 + u_z2)` AND skips `c_left` at tail lvl 0!
        let u_w2 = self.a3.commit_subtree(&w3[..half_w3_len], 1);
        u_w2.absorb_into(b"kestrel_u_w2", tr);

        // ---- BRIDGE 2 ----
        let gamma2_row0 = tr.challenge_ext_vec(b"kb2_gr0", KESTREL_D, fp0);
        let eta2_0 = tr.challenge_ext(b"kb2_eta0", fp0);
        let l2_p0 = self.build_bridge2_l_p0(&pt2_p0, &c2, &gamma2_row0, eta2_0);
        let (sc_b2_p0, pt3_p0) = prove_deg2_small(l2_p0, &w3, fp0, tr, b"kb2_sc0");

        let alpha_bt2 = sample_alpha_32(tr, b"kb2_abt2");
        let alpha_bz2 = sample_alpha_32(tr, b"kb2_abz2");
        let alpha_a2 = sample_alpha_64(tr, b"kb2_aa2");
        let gamma2_row1 = tr.challenge_gl2_vec(b"kb2_gr1", KESTREL_D);
        let eta2_1 = tr.challenge_gl2(b"kb2_eta1");
        let l2_p1 = self.build_bridge2_l_p1(
            &pt2_p1,
            &c2,
            &alpha_bt2,
            &alpha_bz2,
            &alpha_a2,
            &gamma2_row1,
            eta2_1,
        );
        let (sc_b2_p1, pt3_p1) = prove_deg2_gl2_small(l2_p1, &w3, tr, b"kb2_sc1");

        // ---- TINY `d = 32` BINARY TAIL ON `W_3` (FREE LEVEL-0 COMMITMENT!) ----
        let tail = open_gl_tail_32(
            &self.a3,
            &self.ntt0_64,
            fp0,
            &w3,
            &pt3_p0,
            &pt3_p1,
            &u_w2,
            tr,
            KESTREL_MAX_LEAF_L2_SQ,
        );
        if prof && self.s_len >= 16_000_000 {
            let ms_s2_tail = t_k.elapsed().as_secs_f64() * 1000.0;
            eprintln!("    [kestrel breakdown] z1+u_z1={:.1}ms | w1+u_t2={:.1}ms | bridge1={:.1}ms | s2+b2+tail={:.1}ms", ms_z1, ms_w1_t2, ms_b1, ms_s2_tail);
        }

        KestrelOpening {
            u_z1,
            u_t2,
            sc_b1_p0,
            sc_b1_p1,
            u_z2,
            u_w2,
            sc_b2_p0,
            sc_b2_p1,
            tail,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn verify_epoch(
        &self,
        comm_w: &KestrelCommit,
        comm_h: &KestrelCommit,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        pt1: &[Gl2],
        claimed_p0: [ExtElem; 3],
        claimed_h: ExtElem,
        claimed_p1: [Gl2; 3],
        opening: &KestrelOpening,
        tr: &mut Transcript,
        max_leaf_l2_sq: u128,
    ) -> Result<(), &'static str> {
        let fp0 = self.fp0;
        let s_vars = self.s_len.trailing_zeros() as usize;
        if pt0.len() != s_vars
            || pt_h.len() != s_vars
            || pt1.len() != s_vars
            || opening.u_z1.v.len() != KESTREL_N_SIS
            || opening.u_t2.v.len() != KESTREL_N_SIS
            || opening.u_z2.v.len() != KESTREL_N_SIS
            || opening.u_w2.v.len() != KESTREL_N_SIS
        {
            return Err("kestrel dimension mismatch");
        }

        // ---- STAGE 1 Replay ----
        opening.u_z1.absorb_into(b"kestrel_u_z1", tr);
        let c1 = GlRingChallenge64::sample_vec(tr, b"kestrel_c1", self.m1);
        opening.u_t2.absorb_into(b"kestrel_u_t2", tr);

        // ---- BRIDGE 1 ----
        let gamma_row0 = tr.challenge_ext_vec(b"kb1_gr0", KESTREL_D, fp0);
        let gamma_rowh = tr.challenge_ext_vec(b"kb1_grh", KESTREL_D, fp0);
        let eta_0 = tr.challenge_ext_vec(b"kb1_eta0", 4, fp0);
        let claim_b1_p0 = eta_0[0]
            .mul(claimed_p0[0], fp0)
            .add(eta_0[1].mul(claimed_p0[1], fp0), fp0)
            .add(eta_0[2].mul(claimed_p0[2], fp0), fp0)
            .add(eta_0[3].mul(claimed_h, fp0), fp0);
        let pt2_p0 = verify_deg2(claim_b1_p0, &opening.sc_b1_p0, fp0, tr, b"kb1_sc0")?;
        let got_l1_p0 = self.eval_bridge1_l_p0(pt0, pt_h, &c1, &gamma_row0, &gamma_rowh, &eta_0, &pt2_p0);
        if opening.sc_b1_p0.final_a != got_l1_p0 {
            return Err("kestrel bridge1 p0 weight mismatch");
        }
        let v2_p0 = opening.sc_b1_p0.final_b;

        let alpha_b1 = sample_alpha_64(tr, b"kb1_ab1");
        let alpha_bz1 = sample_alpha_64(tr, b"kb1_abz1");
        let alpha_a1 = sample_alpha_64(tr, b"kb1_aa1");
        let gamma_row1 = tr.challenge_gl2_vec(b"kb1_gr1", KESTREL_D);
        let eta_1 = tr.challenge_gl2_vec(b"kb1_eta1", 3);
        let comm_sum = comm_w.root.add(&comm_h.root);
        let claim_b1_p1 = comm_sum
            .dot_alpha_64(&alpha_b1)
            .add(opening.u_z1.dot_alpha_64(&alpha_bz1))
            .add(eta_1[0].mul(claimed_p1[0]))
            .add(eta_1[1].mul(claimed_p1[1]))
            .add(eta_1[2].mul(claimed_p1[2]));
        let pt2_p1 = verify_deg2_gl2(claim_b1_p1, &opening.sc_b1_p1, tr, b"kb1_sc1")?;
        let got_l1_p1 = self.eval_bridge1_l_p1(
            pt1,
            &c1,
            &alpha_b1,
            &alpha_bz1,
            &alpha_a1,
            &gamma_row1,
            &eta_1,
            &pt2_p1,
        );
        if opening.sc_b1_p1.final_a != got_l1_p1 {
            return Err("kestrel bridge1 p1 weight mismatch");
        }
        let v2_p1 = opening.sc_b1_p1.final_b;

        // ---- STAGE 2 Replay ----
        opening.u_z2.absorb_into(b"kestrel_u_z2", tr);
        let c2 = GlRingChallenge64::sample_vec(tr, b"kestrel_c2", self.m2);
        opening.u_w2.absorb_into(b"kestrel_u_w2", tr);

        // ---- BRIDGE 2 ----
        let gamma2_row0 = tr.challenge_ext_vec(b"kb2_gr0", KESTREL_D, fp0);
        let eta2_0 = tr.challenge_ext(b"kb2_eta0", fp0);
        let claim_b2_p0 = eta2_0.mul(v2_p0, fp0);
        let pt3_p0 = verify_deg2(claim_b2_p0, &opening.sc_b2_p0, fp0, tr, b"kb2_sc0")?;
        let got_l2_p0 = self.eval_bridge2_l_p0(&pt2_p0, &c2, &gamma2_row0, eta2_0, &pt3_p0);
        if opening.sc_b2_p0.final_a != got_l2_p0 {
            return Err("kestrel bridge2 p0 weight mismatch");
        }
        let v3_p0 = opening.sc_b2_p0.final_b;

        let alpha_bt2 = sample_alpha_32(tr, b"kb2_abt2");
        let alpha_bz2 = sample_alpha_32(tr, b"kb2_abz2");
        let alpha_a2 = sample_alpha_64(tr, b"kb2_aa2");
        let gamma2_row1 = tr.challenge_gl2_vec(b"kb2_gr1", KESTREL_D);
        let eta2_1 = tr.challenge_gl2(b"kb2_eta1");
        let claim_b2_p1 = opening
            .u_t2
            .dot_alpha_32(&alpha_bt2)
            .add(opening.u_z2.dot_alpha_32(&alpha_bz2))
            .add(eta2_1.mul(v2_p1));
        let pt3_p1 = verify_deg2_gl2(claim_b2_p1, &opening.sc_b2_p1, tr, b"kb2_sc1")?;
        let got_l2_p1 = self.eval_bridge2_l_p1(
            &pt2_p1,
            &c2,
            &alpha_bt2,
            &alpha_bz2,
            &alpha_a2,
            &gamma2_row1,
            eta2_1,
            &pt3_p1,
        );
        if opening.sc_b2_p1.final_a != got_l2_p1 {
            return Err("kestrel bridge2 p1 weight mismatch");
        }
        let v3_p1 = opening.sc_b2_p1.final_b;

        // ---- TINY `d = 32` BINARY TAIL VERIFICATION (FREE `u_w3` & LVL-0 `c_left`!) ----
        let c_right_0 = self.a3.combine_binary(&opening.u_t2, &opening.u_z2, 1);
        verify_gl_tail_32(
            &self.a3,
            &self.ntt0_64,
            fp0,
            &opening.u_w2,
            &c_right_0,
            &pt3_p0,
            &pt3_p1,
            v3_p0,
            v3_p1,
            &opening.tail,
            tr,
            max_leaf_l2_sq,
        )
    }

    // -------------------------------------------------------------------------
    // Exact Bridge 1 & Bridge 2 Linear Weight Builders & O(log N) Evaluators
    // -------------------------------------------------------------------------

    fn build_bridge1_l_p0(
        &self,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        c1: &[GlRingChallenge64],
        gamma_row0: &[ExtElem],
        gamma_rowh: &[ExtElem],
        eta_0: &[ExtElem],
    ) -> Vec<ExtElem> {
        let fp0 = self.fp0;
        let log_r1 = self.r1.trailing_zeros() as usize;
        let eq_inner0 = build_eq_table_lsb(&pt0[..KESTREL_LOG_D], fp0);
        let eq_row0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_col0 = build_eq_table_lsb(&pt0[KESTREL_LOG_D + log_r1..], fp0);

        let eq_innerh = build_eq_table_lsb(&pt_h[..KESTREL_LOG_D], fp0);
        let eq_rowh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1], fp0);
        let eq_colh = build_eq_table_lsb(&pt_h[KESTREL_LOG_D + log_r1..], fp0);

        let mut l_vec = vec![ExtElem::ZERO; self.n_w2 * KESTREL_D];
        for i in 0..self.r1 {
            let e0 = eq_row0[i];
            let eh = eq_rowh[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = e0.mul(gamma_row0[coef], fp0).add(eh.mul(gamma_rowh[coef], fp0), fp0);
            }
        }
        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let z_col_stride = 32 * KESTREL_D;
        let nt = talon_math::config::num_threads()
            .min(self.m1)
            .max(1);
        let ch_m = self.m1.div_ceil(nt);
        let z1_slice = &mut l_vec[z1_off..z1_off + self.m1 * z_col_stride];
        let m_per = self.m_per;
        talon_math::config::par_scope(|s| {
            let eq_i0 = &eq_inner0;
            let eq_c0 = &eq_col0;
            let eq_ih = &eq_innerh;
            let eq_ch = &eq_colh;
            for (tid, dst) in z1_slice.chunks_mut(ch_m * z_col_stride).enumerate() {
                let start = tid * ch_m;
                let cnt = dst.len() / z_col_stride;
                s.spawn(move || {
                    for k in 0..cnt {
                        let j = start + k;
                        let adj0 = ring_mul_adjoint_small_ext_64(&c1[j].coeffs, gamma_row0, fp0);
                        let adjh = ring_mul_adjoint_small_ext_64(&c1[j].coeffs, gamma_rowh, fp0);
                        let slice_id = j / m_per;
                        let local_j = j % m_per;
                        let col_dst = &mut dst[k * z_col_stride..(k + 1) * z_col_stride];

                        let claim_s0 = if slice_id < 3 {
                            Some(eta_0[slice_id].mul(eq_c0[local_j], fp0))
                        } else {
                            None
                        };
                        let mut base_vec0 = [ExtElem::ZERO; KESTREL_D];
                        for coef in 0..KESTREL_D {
                            let mut v = adj0[coef].neg(fp0);
                            if let Some(cs) = claim_s0 {
                                v = v.add(cs.mul(eq_i0[coef], fp0), fp0);
                            }
                            base_vec0[coef] = v;
                        }
                        for d in 0..10 {
                            let bd = bases[d];
                            let slot_off = d * KESTREL_D;
                            for coef in 0..KESTREL_D {
                                col_dst[slot_off + coef] = base_vec0[coef].mul(bd, fp0);
                            }
                        }

                        let claim_sh = if slice_id == 3 {
                            Some(eta_0[3].mul(eq_ch[local_j], fp0))
                        } else {
                            None
                        };
                        let mut base_vech = [ExtElem::ZERO; KESTREL_D];
                        for coef in 0..KESTREL_D {
                            let mut v = adjh[coef].neg(fp0);
                            if let Some(cs) = claim_sh {
                                v = v.add(cs.mul(eq_ih[coef], fp0), fp0);
                            }
                            base_vech[coef] = v;
                        }
                        for d in 0..10 {
                            let bd = bases[d];
                            let slot_off = (10 + d) * KESTREL_D;
                            for coef in 0..KESTREL_D {
                                col_dst[slot_off + coef] = base_vech[coef].mul(bd, fp0);
                            }
                        }
                    }
                });
            }
        });
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge1_l_p0(
        &self,
        pt0: &[ExtElem],
        pt_h: &[ExtElem],
        c1: &[GlRingChallenge64],
        gamma_row0: &[ExtElem],
        gamma_rowh: &[ExtElem],
        eta_0: &[ExtElem],
        r: &[ExtElem],
    ) -> ExtElem {
        let fp0 = self.fp0;
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_lsb(r_inner, fp0);
        let log_r1 = self.r1.trailing_zeros() as usize;
        let log_m1 = self.m1.trailing_zeros() as usize;
        let log_mper = self.m_per.trailing_zeros() as usize;

        let w1_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + log_r1..total_vars - 1], fp0);
        let w1_sel = ExtElem::one().sub(b_top, fp0).mul(w1_pad, fp0);
        let mut g0_dot = ExtElem::ZERO;
        let mut gh_dot = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            g0_dot = g0_dot.add(eq_r_inner[coef].mul(gamma_row0[coef], fp0), fp0);
            gh_dot = gh_dot.add(eq_r_inner[coef].mul(gamma_rowh[coef], fp0), fp0);
        }
        let eq_r_w1_0 = eval_eq_lsb(
            &pt0[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            fp0,
        );
        let eq_r_w1_h = eval_eq_lsb(
            &pt_h[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            fp0,
        );
        let term_w1 = w1_sel.mul(eq_r_w1_0.mul(g0_dot, fp0).add(eq_r_w1_h.mul(gh_dot, fp0), fp0), fp0);

        let z1_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + 5 + log_m1..total_vars - 2], fp0);
        let z1_sel = b_top.mul(b_mid, fp0).mul(z1_pad, fp0);
        let eq_slot = build_eq_table_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5], fp0);
        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m1];
        let eq_j = build_eq_table_lsb(r_j, fp0);

        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let mut basis_sum0 = ExtElem::ZERO;
        let mut basis_sumh = ExtElem::ZERO;
        for d in 0..10 {
            basis_sum0 = basis_sum0.add(eq_slot[d].mul(bases[d], fp0), fp0);
            basis_sumh = basis_sumh.add(eq_slot[10 + d].mul(bases[d], fp0), fp0);
        }

        let mut c_bar = [ExtElem::ZERO; KESTREL_D];
        for j in 0..self.m1 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c1[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64, fp0), fp0);
                }
            }
        }
        let adj0_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma_row0, fp0);
        let adjh_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma_rowh, fp0);
        let mut dot_adj0 = ExtElem::ZERO;
        let mut dot_adjh = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj0 = dot_adj0.add(eq_r_inner[coef].mul(adj0_bar[coef], fp0), fp0);
            dot_adjh = dot_adjh.add(eq_r_inner[coef].mul(adjh_bar[coef], fp0), fp0);
        }
        let neg_row_terms = basis_sum0
            .mul(dot_adj0, fp0)
            .add(basis_sumh.mul(dot_adjh, fp0), fp0)
            .neg(fp0);

        let eq_slice = build_eq_table_lsb(&r_j[log_mper..log_mper + 2], fp0);
        let eta_012 = eq_slice[0]
            .mul(eta_0[0], fp0)
            .add(eq_slice[1].mul(eta_0[1], fp0), fp0)
            .add(eq_slice[2].mul(eta_0[2], fp0), fp0);
        let claim0_term = basis_sum0
            .mul(eta_012, fp0)
            .mul(eval_eq_lsb(&pt0[KESTREL_LOG_D + log_r1..], &r_j[..log_mper], fp0), fp0)
            .mul(eval_eq_lsb(&pt0[..KESTREL_LOG_D], r_inner, fp0), fp0);
        let claimh_term = basis_sumh
            .mul(eq_slice[3].mul(eta_0[3], fp0), fp0)
            .mul(eval_eq_lsb(&pt_h[KESTREL_LOG_D + log_r1..], &r_j[..log_mper], fp0), fp0)
            .mul(eval_eq_lsb(&pt_h[..KESTREL_LOG_D], r_inner, fp0), fp0);

        let term_z1 = z1_sel.mul(neg_row_terms.add(claim0_term, fp0).add(claimh_term, fp0), fp0);
        term_w1.add(term_z1, fp0)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bridge1_l_p1(
        &self,
        pt1: &[Gl2],
        c1: &[GlRingChallenge64],
        alpha_b1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_bz1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_a1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma_row1: &[Gl2],
        eta_1: &[Gl2],
    ) -> Vec<Gl2> {
        let log_r1 = self.r1.trailing_zeros() as usize;
        let eq_inner1 = build_eq_table_gl2_lsb(&pt1[..KESTREL_LOG_D]);
        let eq_row1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1]);
        let eq_col1 = build_eq_table_gl2_lsb(&pt1[KESTREL_LOG_D + log_r1..]);
        let u_gen = Gl2 { c0: 0, c1: 1 };

        let (l_a1, l_b1, l_bz1) = talon_math::config::par_join3(
            || self.a1.expand_transpose(alpha_a1),
            || self.b1.expand_transpose(alpha_b1),
            || self.bz1.expand_transpose(alpha_bz1),
        );

        let mut l_vec = vec![Gl2::ZERO; self.n_w2 * KESTREL_D];
        talon_math::config::par_for_chunks_mut(&mut l_vec[..self.r1 * KESTREL_D], KESTREL_D, |i, dst| {
            let e1 = eq_row1[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                dst[coef] = l_a1[off + coef].add(e1.mul(gamma_row1[coef]));
            }
        });

        let t1_off = self.s1_half * KESTREL_D;
        l_vec[t1_off..t1_off + l_b1.len()].copy_from_slice(&l_b1);
        let t_col_stride = KESTREL_KL_STRIDE * KESTREL_D;
        talon_math::config::par_for_chunks_mut(
            &mut l_vec[t1_off..t1_off + self.m1 * t_col_stride],
            t_col_stride,
            |j, col_dst| {
                for kap in 0..KESTREL_KAPPA {
                    let adj = ring_mul_adjoint_small_gl2_64(&c1[j].coeffs, &alpha_a1[kap]);
                    for l in 0..KESTREL_ELL {
                        let g_pow = GADGET_POWS[l];
                        let off = (kap * KESTREL_ELL + l) * KESTREL_D;
                        for coef in 0..KESTREL_D {
                            col_dst[off + coef] = col_dst[off + coef].sub(adj[coef].scale_base(g_pow));
                        }
                    }
                }
            },
        );

        let z1_off = (self.s1_half + self.s1_half / 2) * KESTREL_D;
        l_vec[z1_off..z1_off + l_bz1.len()].copy_from_slice(&l_bz1);
        let z_col_stride = 32 * KESTREL_D;
        let m_per = self.m_per;
        talon_math::config::par_for_chunks_mut(
            &mut l_vec[z1_off..z1_off + self.m1 * z_col_stride],
            z_col_stride,
            |j, col_dst| {
                let adj1 = ring_mul_adjoint_small_gl2_64(&c1[j].coeffs, gamma_row1);
                let slice_id = j / m_per;
                let local_j = j % m_per;
                let claim_s = if slice_id < 3 {
                    Some(eta_1[slice_id].mul(eq_col1[local_j]))
                } else {
                    None
                };
                for l in 0..KESTREL_ELL {
                    let g_pow = GADGET_POWS[l];
                    let off_c0 = (20 + l) * KESTREL_D;
                    let off_c1 = (24 + l) * KESTREL_D;
                    for coef in 0..KESTREL_D {
                        let mut delta = adj1[coef].neg();
                        if let Some(cs) = claim_s {
                            delta = delta.add(cs.mul(eq_inner1[coef]));
                        }
                        let d_scaled = delta.scale_base(g_pow);
                        col_dst[off_c0 + coef] = col_dst[off_c0 + coef].add(d_scaled);
                        col_dst[off_c1 + coef] = col_dst[off_c1 + coef].add(d_scaled.mul(u_gen));
                    }
                }
            },
        );
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge1_l_p1(
        &self,
        pt1: &[Gl2],
        c1: &[GlRingChallenge64],
        alpha_b1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_bz1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        alpha_a1: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma_row1: &[Gl2],
        eta_1: &[Gl2],
        r: &[Gl2],
    ) -> Gl2 {
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_gl2_lsb(r_inner);
        let u_gen = Gl2 { c0: 0, c1: 1 };
        let log_r1 = self.r1.trailing_zeros() as usize;
        let log_m1 = self.m1.trailing_zeros() as usize;
        let log_mper = self.m_per.trailing_zeros() as usize;

        let r_a1 = &r[..KESTREL_LOG_D + log_r1];
        let r_tz1 = &r[..KESTREL_LOG_D + 5 + log_m1];
        let (a1_ev, b1_ev, bz1_ev) = talon_math::config::par_join3(
            || self.a1.eval_transpose_at(alpha_a1, r_a1),
            || self.b1.eval_transpose_at(alpha_b1, r_tz1),
            || self.bz1.eval_transpose_at(alpha_bz1, r_tz1),
        );

        let w1_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + log_r1..total_vars - 1]);
        let w1_sel = Gl2::ONE.sub(b_top).mul(w1_pad);
        let mut g1_dot = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            g1_dot = g1_dot.add(eq_r_inner[coef].mul(gamma_row1[coef]));
        }
        let eq_r_w1_1 = eval_eq_gl2_lsb(
            &pt1[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r1],
        );
        let term_w1 = w1_sel.mul(a1_ev.add(eq_r_w1_1.mul(g1_dot)));

        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m1];
        let eq_j = build_eq_table_gl2_lsb(r_j);
        let mut c_bar = [Gl2::ZERO; KESTREL_D];
        for j in 0..self.m1 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c1[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64));
                }
            }
        }

        let t1_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + 5 + log_m1..total_vars - 2]);
        let t1_sel = b_top.mul(Gl2::ONE.sub(b_mid)).mul(t1_pad);
        let eq_l = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 2]);
        let g_ev = (0..KESTREL_ELL).fold(Gl2::ZERO, |acc, l| acc.add(eq_l[l].scale_base(GADGET_POWS[l])));
        let eq_kap = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D + 2..KESTREL_LOG_D + 5]);
        let mut alpha_bar = [Gl2::ZERO; KESTREL_D];
        for kap in 0..KESTREL_KAPPA {
            let ek = eq_kap[kap];
            for coef in 0..KESTREL_D {
                alpha_bar[coef] = alpha_bar[coef].add(ek.mul(alpha_a1[kap][coef]));
            }
        }
        let adj_a1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, &alpha_bar);
        let mut dot_a1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_a1 = dot_a1.add(eq_r_inner[coef].mul(adj_a1_bar[coef]));
        }
        let term_t1 = t1_sel.mul(b1_ev.sub(g_ev.mul(dot_a1)));

        let z1_sel = b_top.mul(b_mid).mul(t1_pad);
        let eq_slot = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5]);
        let mut gl_slot_w = Gl2::ZERO;
        for l in 0..KESTREL_ELL {
            let gp = GADGET_POWS[l];
            gl_slot_w = gl_slot_w
                .add(eq_slot[20 + l].scale_base(gp))
                .add(eq_slot[24 + l].scale_base(gp).mul(u_gen));
        }
        let adj1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, gamma_row1);
        let mut dot_adj1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj1 = dot_adj1.add(eq_r_inner[coef].mul(adj1_bar[coef]));
        }
        let eq_slice = build_eq_table_gl2_lsb(&r_j[log_mper..log_mper + 2]);
        let eta_012 = eq_slice[0]
            .mul(eta_1[0])
            .add(eq_slice[1].mul(eta_1[1]))
            .add(eq_slice[2].mul(eta_1[2]));
        let claim1_ev = eta_012
            .mul(eval_eq_gl2_lsb(&pt1[KESTREL_LOG_D + log_r1..], &r_j[..log_mper]))
            .mul(eval_eq_gl2_lsb(&pt1[..KESTREL_LOG_D], r_inner));
        let term_z1 = z1_sel.mul(bz1_ev.add(gl_slot_w.mul(claim1_ev.sub(dot_adj1))));
        term_w1.add(term_t1).add(term_z1)
    }

    fn build_bridge2_l_p0(
        &self,
        pt2_p0: &[ExtElem],
        c2: &[GlRingChallenge64],
        gamma2_row0: &[ExtElem],
        eta2_0: ExtElem,
    ) -> Vec<ExtElem> {
        let fp0 = self.fp0;
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq_inner = build_eq_table_lsb(&pt2_p0[..KESTREL_LOG_D], fp0);
        let eq_row = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2], fp0);
        let eq_col = build_eq_table_lsb(&pt2_p0[KESTREL_LOG_D + log_r2..], fp0);

        let mut l_vec = vec![ExtElem::ZERO; self.n_w3 * KESTREL_D];
        for i in 0..self.r2 {
            let e0 = eq_row[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = e0.mul(gamma2_row0[coef], fp0);
            }
        }
        let z2_off = (self.n_w3 / 2 + self.n_w3 / 4) * KESTREL_D;
        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        for j in 0..self.m2 {
            let adj0 = ring_mul_adjoint_small_ext_64(&c2[j].coeffs, gamma2_row0, fp0);
            let col_off = z2_off + j * 32 * KESTREL_D;
            let cs = eta2_0.mul(eq_col[j], fp0);
            for d in 0..10 {
                let bd = bases[d];
                let slot_off = col_off + d * KESTREL_D;
                for coef in 0..KESTREL_D {
                    l_vec[slot_off + coef] = cs
                        .mul(eq_inner[coef], fp0)
                        .sub(adj0[coef], fp0)
                        .mul(bd, fp0);
                }
            }
        }
        l_vec
    }

    fn eval_bridge2_l_p0(
        &self,
        pt2_p0: &[ExtElem],
        c2: &[GlRingChallenge64],
        gamma2_row0: &[ExtElem],
        eta2_0: ExtElem,
        r: &[ExtElem],
    ) -> ExtElem {
        let fp0 = self.fp0;
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_lsb(r_inner, fp0);
        let log_r2 = self.r2.trailing_zeros() as usize;
        let log_m2 = self.m2.trailing_zeros() as usize;

        let w2_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + log_r2..total_vars - 1], fp0);
        let w2_sel = ExtElem::one().sub(b_top, fp0).mul(w2_pad, fp0);
        let mut g0_dot = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            g0_dot = g0_dot.add(eq_r_inner[coef].mul(gamma2_row0[coef], fp0), fp0);
        }
        let eq_r_w2 = eval_eq_lsb(
            &pt2_p0[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            fp0,
        );
        let term_w2 = w2_sel.mul(eq_r_w2.mul(g0_dot, fp0), fp0);

        let z2_pad = zero_pad_factor_ext(&r[KESTREL_LOG_D + 5 + log_m2..total_vars - 2], fp0);
        let z2_sel = b_top.mul(b_mid, fp0).mul(z2_pad, fp0);
        let eq_slot = build_eq_table_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5], fp0);
        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m2];
        let eq_j = build_eq_table_lsb(r_j, fp0);

        let bases: [ExtElem; 10] = std::array::from_fn(ext_basis_elem);
        let mut basis_sum = ExtElem::ZERO;
        for d in 0..10 {
            basis_sum = basis_sum.add(eq_slot[d].mul(bases[d], fp0), fp0);
        }
        let mut c_bar = [ExtElem::ZERO; KESTREL_D];
        for j in 0..self.m2 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c2[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64, fp0), fp0);
                }
            }
        }
        let adj0_bar = ring_mul_adjoint_ext_poly_64(&c_bar, gamma2_row0, fp0);
        let mut dot_adj0 = ExtElem::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj0 = dot_adj0.add(eq_r_inner[coef].mul(adj0_bar[coef], fp0), fp0);
        }
        let claim_ev = eta2_0
            .mul(eval_eq_lsb(&pt2_p0[KESTREL_LOG_D + log_r2..], r_j, fp0), fp0)
            .mul(eval_eq_lsb(&pt2_p0[..KESTREL_LOG_D], r_inner, fp0), fp0);
        let term_z2 = z2_sel.mul(basis_sum.mul(claim_ev.sub(dot_adj0, fp0), fp0), fp0);
        term_w2.add(term_z2, fp0)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_bridge2_l_p1(
        &self,
        pt2_p1: &[Gl2],
        c2: &[GlRingChallenge64],
        alpha_bt2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_bz2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_a2: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma2_row1: &[Gl2],
        eta2_1: Gl2,
    ) -> Vec<Gl2> {
        let log_r2 = self.r2.trailing_zeros() as usize;
        let eq_inner = build_eq_table_gl2_lsb(&pt2_p1[..KESTREL_LOG_D]);
        let eq_row = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2]);
        let eq_col = build_eq_table_gl2_lsb(&pt2_p1[KESTREL_LOG_D + log_r2..]);
        let u_gen = Gl2 { c0: 0, c1: 1 };

        let (l_a2, l_bt2, l_bz2) = talon_math::config::par_join3(
            || self.a2.expand_transpose(alpha_a2),
            || self.a3.expand_transpose_from_lvl(alpha_bt2, 2),
            || self.a3.expand_transpose_from_lvl(alpha_bz2, 2),
        );

        let mut l_vec = vec![Gl2::ZERO; self.n_w3 * KESTREL_D];
        for i in 0..self.r2 {
            let e1 = eq_row[i];
            let off = i * KESTREL_D;
            for coef in 0..KESTREL_D {
                l_vec[off + coef] = l_a2[off + coef].add(e1.mul(gamma2_row1[coef]));
            }
        }

        let t2_off = (self.n_w3 / 2) * KESTREL_D;
        l_vec[t2_off..t2_off + l_bt2.len()].copy_from_slice(&l_bt2);
        for j in 0..self.m2 {
            for kap in 0..KESTREL_KAPPA {
                let adj = ring_mul_adjoint_small_gl2_64(&c2[j].coeffs, &alpha_a2[kap]);
                for l in 0..KESTREL_ELL {
                    let g_pow = GADGET_POWS[l];
                    let off = t2_off + (j * KESTREL_KL_STRIDE + kap * KESTREL_ELL + l) * KESTREL_D;
                    for coef in 0..KESTREL_D {
                        l_vec[off + coef] = l_vec[off + coef].sub(adj[coef].scale_base(g_pow));
                    }
                }
            }
        }

        let z2_off = (self.n_w3 / 2 + self.n_w3 / 4) * KESTREL_D;
        l_vec[z2_off..z2_off + l_bz2.len()].copy_from_slice(&l_bz2);
        for j in 0..self.m2 {
            let adj1 = ring_mul_adjoint_small_gl2_64(&c2[j].coeffs, gamma2_row1);
            let col_off = z2_off + j * 32 * KESTREL_D;
            let cs = eta2_1.mul(eq_col[j]);
            for l in 0..KESTREL_ELL {
                let g_pow = GADGET_POWS[l];
                let off_c0 = col_off + (10 + l) * KESTREL_D;
                let off_c1 = col_off + (14 + l) * KESTREL_D;
                for coef in 0..KESTREL_D {
                    let delta = cs.mul(eq_inner[coef]).sub(adj1[coef]);
                    let d_scaled = delta.scale_base(g_pow);
                    l_vec[off_c0 + coef] = l_vec[off_c0 + coef].add(d_scaled);
                    l_vec[off_c1 + coef] = l_vec[off_c1 + coef].add(d_scaled.mul(u_gen));
                }
            }
        }
        l_vec
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_bridge2_l_p1(
        &self,
        pt2_p1: &[Gl2],
        c2: &[GlRingChallenge64],
        alpha_bt2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_bz2: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        alpha_a2: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        gamma2_row1: &[Gl2],
        eta2_1: Gl2,
        r: &[Gl2],
    ) -> Gl2 {
        let total_vars = r.len();
        let b_top = r[total_vars - 1];
        let b_mid = r[total_vars - 2];
        let r_inner = &r[..KESTREL_LOG_D];
        let eq_r_inner = build_eq_table_gl2_lsb(r_inner);
        let u_gen = Gl2 { c0: 0, c1: 1 };
        let log_r2 = self.r2.trailing_zeros() as usize;
        let log_m2 = self.m2.trailing_zeros() as usize;

        let r_a2 = &r[..KESTREL_LOG_D + log_r2];
        let r_qtr = &r[..total_vars - 2]; // exact quarter-W3 variables (`a3` level-2 subtree!)
        let (a2_ev, bt2_ev, bz2_ev) = talon_math::config::par_join3(
            || self.a2.eval_transpose_at(alpha_a2, r_a2),
            || self.a3.eval_transpose_from_lvl(alpha_bt2, r_qtr, 2),
            || self.a3.eval_transpose_from_lvl(alpha_bz2, r_qtr, 2),
        );

        let w2_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + log_r2..total_vars - 1]);
        let w2_sel = Gl2::ONE.sub(b_top).mul(w2_pad);
        let mut g1_dot = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            g1_dot = g1_dot.add(eq_r_inner[coef].mul(gamma2_row1[coef]));
        }
        let eq_r_w2 = eval_eq_gl2_lsb(
            &pt2_p1[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
            &r[KESTREL_LOG_D..KESTREL_LOG_D + log_r2],
        );
        let term_w2 = w2_sel.mul(a2_ev.add(eq_r_w2.mul(g1_dot)));

        let r_j = &r[KESTREL_LOG_D + 5..KESTREL_LOG_D + 5 + log_m2];
        let eq_j = build_eq_table_gl2_lsb(r_j);
        let mut c_bar = [Gl2::ZERO; KESTREL_D];
        for j in 0..self.m2 {
            let ej = eq_j[j];
            for k in 0..KESTREL_D {
                let ck = c2[j].coeffs[k];
                if ck != 0 {
                    c_bar[k] = c_bar[k].add(ej.scale_i64(ck as i64));
                }
            }
        }

        // Note: `bt2_ev` and `bz2_ev` act on the ENTIRE quarter-W3 slice (`total_vars - 2` vars),
        // whereas the `c_2` and `Z_2` algebraic terms act on `t2_polys = 32 * m2` (weighted by `t2_pad`)!
        let t2_pad = zero_pad_factor_gl2(&r[KESTREL_LOG_D + 5 + log_m2..total_vars - 2]);
        let eq_l = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 2]);
        let g_ev = (0..KESTREL_ELL).fold(Gl2::ZERO, |acc, l| acc.add(eq_l[l].scale_base(GADGET_POWS[l])));
        let eq_kap = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D + 2..KESTREL_LOG_D + 5]);
        let mut alpha_bar = [Gl2::ZERO; KESTREL_D];
        for kap in 0..KESTREL_KAPPA {
            let ek = eq_kap[kap];
            for coef in 0..KESTREL_D {
                alpha_bar[coef] = alpha_bar[coef].add(ek.mul(alpha_a2[kap][coef]));
            }
        }
        let adj_a2_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, &alpha_bar);
        let mut dot_a2 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_a2 = dot_a2.add(eq_r_inner[coef].mul(adj_a2_bar[coef]));
        }
        let term_t2 = b_top
            .mul(Gl2::ONE.sub(b_mid))
            .mul(bt2_ev.sub(t2_pad.mul(g_ev.mul(dot_a2))));

        let eq_slot = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + 5]);
        let mut gl_slot_w = Gl2::ZERO;
        for l in 0..KESTREL_ELL {
            let gp = GADGET_POWS[l];
            gl_slot_w = gl_slot_w
                .add(eq_slot[10 + l].scale_base(gp))
                .add(eq_slot[14 + l].scale_base(gp).mul(u_gen));
        }
        let adj1_bar = ring_mul_adjoint_gl2_poly_64(&c_bar, gamma2_row1);
        let mut dot_adj1 = Gl2::ZERO;
        for coef in 0..KESTREL_D {
            dot_adj1 = dot_adj1.add(eq_r_inner[coef].mul(adj1_bar[coef]));
        }
        let claim1_ev = eta2_1
            .mul(eval_eq_gl2_lsb(&pt2_p1[KESTREL_LOG_D + log_r2..], r_j))
            .mul(eval_eq_gl2_lsb(&pt2_p1[..KESTREL_LOG_D], r_inner));
        let term_z2 = b_top
            .mul(b_mid)
            .mul(bz2_ev.add(t2_pad.mul(gl_slot_w.mul(claim1_ev.sub(dot_adj1)))));

        term_w2.add(term_t2).add(term_z2)
    }
}

