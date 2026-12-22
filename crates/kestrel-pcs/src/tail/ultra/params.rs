//! `UltraTailParams`, `UltraStageParams`, and Module-SIS Core-SVP sizing.

use super::tree::*;
use super::{ULTRA_BASE_T, ULTRA_ELL_T, ULTRA_LIFTS, ULTRA_LIFT_HI_LEN};
use std::sync::Arc;

use talon_math::projections::bin1::{
    BIN1_EXTRACTION_FACTOR, BIN1_OUT,
};
use talon_math::ring::r64_q32::{
    PartialNtt64Q32, Q32_BITS, Q32_P,
};
use talon_math::ring::r64_q36::{
    Challenge64, CHALLENGE64_OP_BOUND_F64, R64_D,
};

use crate::params::{KestrelProfile, MatrixMode};
use crate::tail::core_svp_bits_generic;



// =============================================================================
// 2. Schedule Optimizer & Parameters for TailMode::Tucked
// =============================================================================

/// Exact O(1) closed-form inverse of `core_svp_bits_generic(k * 64, log2_beta, 32.0)`:
/// returns the minimal `k in 3..=48` satisfying `cl >= min_cl && pq >= min_pq` in ~20 ns!
#[inline]
pub(crate) fn min_kappa_q32(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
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
pub(crate) fn est_gr_bytes(n: usize, rms: f64) -> f64 {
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
    pub a_mat: Q32TruncatedTreeAjtai,
    pub b_mat: Q32TruncatedTreeAjtai,
}

#[derive(Clone)]
pub struct UltraTailParams {
    pub matrix_mode: MatrixMode,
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
    pub leaf_a: Q32TruncatedTreeAjtai,
    pub leaf_root: Q32ArityRoot,
}

#[derive(Clone, Debug)]
pub(crate) struct PlanStage {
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
        Self::setup_with_matrix_mode(seed, n_scalars, profile, init_rms, MatrixMode::FlatMsIs)
    }

    pub fn setup_with_matrix_mode(
        seed: &[u8; 32],
        n_scalars: usize,
        profile: KestrelProfile,
        init_rms: f64,
        matrix_mode: MatrixMode,
    ) -> Self {
        let flat = matrix_mode == MatrixMode::FlatMsIs;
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
        let op = CHALLENGE64_OP_BOUND_F64;
        let l2sq = Challenge64::L2_SQ as f64;
        let slack = BIN1_EXTRACTION_FACTOR;

        type BestUltraPlan = (f64, Vec<PlanStage>, usize, usize, usize, f64);
        let mut best: Option<BestUltraPlan> = None;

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
                best: &mut Option<BestUltraPlan>,
            ) {
                if let Some((b_tot, ..)) = best
                    && acc_b >= *b_tot {
                        return;
                    }
                if st == max_st {
                    for ar in 2..=7usize {
                        let lp = act.div_ceil(ar);
                        let rms_lf = rms * (1.0 + ((ar - 1) as f64) * l2sq).sqrt();
                        let beta_lf = ((lp * R64_D) as f64).sqrt() * rms_lf * 1.15;
                        let ext_lf = 2.0 * op * beta_lf;
                        if ext_lf.log2() >= 31.5 {
                            continue;
                        }
                        let k_lf = min_kappa_q32(ext_lf.log2(), min_cl, min_pq);
                        let lf_u = (ar * k_lf * 256) as f64;
                        let lf_z = (ar * 256) as f64;
                        let lf_v = est_gr_bytes(lp * R64_D, rms_lf);
                        let tot = acc_b + lf_u + lf_z + lf_v;
                        if best.as_ref().is_none_or(|b| tot < b.0) {
                            *best = Some((tot, plan.clone(), ar, lp, k_lf, beta_lf));
                        }
                    }
                    return;
                }

                let mut cands = Vec::new();
                for r_i in 3..=20usize {
                    let n_i = act.div_ceil(r_i);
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
                    let p_b = (ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4) as f64;
                    let mu_sc = (nxt.next_power_of_two().trailing_zeros() as usize) + 3 + 1;
                    let sc_b = ((mu_sc * 2 + 2) * 32) as f64;
                    let rd_b = u_b + y_b + p_b + sc_b;
                    let score = (nxt as f64) * 10.0 + rd_b / 40.0;
                    cands.push((score, nxt, rms_nxt, rd_b, r_i, n_i, k1, k2, b_w));
                }
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(_, nxt, rms_nxt, rd_b, r_i, n_i, k1, _k2, b_w) in cands.iter().take(3) {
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
                + (ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4) as f64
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

            let a_mat = Q32TruncatedTreeAjtai::setup_with_flat(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2,
                ps.k1,
                ps.n_i,
                flat,
            );
            let b_mat = Q32TruncatedTreeAjtai::setup_with_flat(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2 + 1,
                k2,
                t_polys,
                flat,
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

        let leaf_a = Q32TruncatedTreeAjtai::setup_with_flat(
            Arc::clone(&ntt),
            seed,
            0xC28F_0000,
            leaf_kappa,
            leaf_polys,
            flat,
        );
        let leaf_root = if flat {
            Q32ArityRoot {
                ntt: Arc::clone(&ntt),
                kappa: leaf_kappa,
                arity: leaf_arity,
                m_ntt: Vec::new(),
            }
        } else {
            Q32ArityRoot::setup(Arc::clone(&ntt), seed, 0xC28F_0001, leaf_kappa, leaf_arity)
        };

        Self {
            matrix_mode,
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
            let ext_a = 2.0 * CHALLENGE64_OP_BOUND_F64 * beta_z;
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let beta_t = ((st.t_polys * R64_D) as f64).sqrt() * rms_dig * 1.15;
            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * beta_t;
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 2.0 * CHALLENGE64_OP_BOUND_F64 * (self.leaf_beta as f64);
        let (pq_l, cl_l) =
            core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q32_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}

