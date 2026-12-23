//! `UltraTailParams`, `UltraStageParams`, and strict Module-SIS Core-SVP sizing.

use super::tree::*;
use super::{ULTRA_BASE_T, ULTRA_ELL_T, ULTRA_LIFTS, ULTRA_LIFT_HI_LEN};
use std::sync::Arc;

use talon_math::projections::bin1::{BIN1_EXTRACTION_FACTOR, BIN1_OUT};
use talon_math::ring::r64_q32::{PartialNtt64Q32, Q32_BITS, Q32_P};
use talon_math::ring::r64_q36::{Challenge64, CHALLENGE64_OP_BOUND_F64, R64_D};

use crate::params::KestrelProfile;
use crate::tail::core_svp_bits_generic;

// =============================================================================
// 2. Schedule Optimizer & Parameters for TailMode::Tucked
// =============================================================================

/// Exact O(1) closed-form inverse of `core_svp_bits_generic(k * 64, log2_beta, 32.0)`:
/// precomputes `log2_delta(b_req - 1)` once for a target `(min_cl, min_pq)` profile.
#[inline]
fn log2_delta_threshold(min_cl: f64, min_pq: f64) -> f64 {
    let b_req = (50usize..=2500)
        .find(|&b| 0.292 * (b as f64) >= min_cl && 0.265 * (b as f64) >= min_pq)
        .expect("ultra: infeasible Core-SVP target");
    if b_req <= 50 {
        return f64::INFINITY;
    }
    let bp = (b_req - 1) as f64;
    let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
    (((std::f64::consts::PI * bp).powf(1.0 / bp) * bp / two_pi_e)
        .powf(1.0 / (2.0 * (bp - 1.0))))
    .log2()
}

/// Bit-exact O(1) lookup of minimal `k in 3..=64` meeting the precomputed `log2_delta_prev` threshold.
#[inline]
fn min_kappa_q32_fast(log2_beta: f64, log2_delta_prev: f64) -> Option<usize> {
    if !log2_beta.is_finite() || log2_beta >= Q32_BITS as f64 {
        return None;
    }
    if log2_beta <= 0.0 || log2_delta_prev.is_infinite() {
        return Some(3);
    }
    let l2_sq = log2_beta * log2_beta;
    let mut k = ((l2_sq / (4.0 * (R64_D as f64) * (Q32_BITS as f64) * log2_delta_prev)).floor()
        as usize)
        .max(3);
    while k <= 64 {
        let target = l2_sq / (4.0 * ((k * R64_D) as f64) * (Q32_BITS as f64));
        if log2_delta_prev > target {
            return Some(k);
        }
        k += 1;
    }
    None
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
    /// 2-digit witness decomposition base `b_w` (`w_folded = d0 + b_w * d1`).
    pub b_w: i64,
    pub t_off: usize,
    pub t_polys: usize,
    pub active_next: usize,
    /// Grid geometry of `S_next` (either next stage's `(r, n)` or leaf's `(ar, lp)`).
    pub next_r: usize,
    pub next_n: usize,
    pub next_n_stride: usize,
    pub next_r_stride: usize,
    pub beta_in: u128,
    /// Enforced $\ell_2$ bound on `w_folded = G_w(w_hat)` certified directly via `y_w = Bin1 * w_folded`.
    pub beta_w: u128,
    /// Enforced $\ell_2$ bound on `S_next` certified via `y_next = Bin1 * S_next`.
    pub beta_next: u128,
    pub a_mat: Q32TruncatedTreeAjtai,
    pub b_mat: Q32TruncatedTreeAjtai,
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
    pub leaf_a: Q32TruncatedTreeAjtai,
}

#[derive(Clone, Debug)]
pub(crate) struct PlanStage {
    in_polys: usize,
    r_i: usize,
    n_i: usize,
    k1: usize,
    k2: usize,
    b_w: i64,
    active_next: usize,
    rms_in: f64,
    beta_w: u128,
    beta_next: u128,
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
        let max_limb_dot =
            (max_limb_dig * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        assert!(
            ((max_limb_dot as f64) * BIN1_EXTRACTION_FACTOR) < (Q32_P as f64) / 2.0,
            "ultra limb bridge would wrap mod Q32_P!"
        );

        let rms_dig = ((ULTRA_BASE_T as f64) / 2.0) / 3.0f64.sqrt();
        let op = CHALLENGE64_OP_BOUND_F64;
        let l2sq = Challenge64::L2_SQ as f64;
        let slack = BIN1_EXTRACTION_FACTOR;

        let log2_delta_prev = log2_delta_threshold(min_cl, min_pq);
        type BestUltraPlan = (f64, Vec<PlanStage>, usize, usize, usize, f64);
        let mut best: Option<BestUltraPlan> = None;
        let min_st = if in_polys_r64 <= 256 { 1usize } else { 2usize };

        for max_st in min_st..=4usize {
            #[allow(clippy::too_many_arguments)]
            fn search(
                act: usize,
                rms: f64,
                st: usize,
                max_st: usize,
                acc_b: f64,
                plan: &mut Vec<PlanStage>,
                log2_delta_prev: f64,
                rms_dig: f64,
                op: f64,
                l2sq: f64,
                slack: f64,
                best: &mut Option<BestUltraPlan>,
            ) {
                if let Some((b_tot, ..)) = best
                    && acc_b >= *b_tot
                {
                    return;
                }
                if st == max_st {
                    for ar in 2..=8usize {
                        let lp = act.div_ceil(ar);
                        let rms_lf = rms * (1.0 + ((ar - 1) as f64) * l2sq).sqrt();
                        let beta_lf = ((lp * R64_D) as f64).sqrt() * rms_lf * 1.15;
                        let ext_lf = 8.0 * op * beta_lf;
                        let Some(k_lf) = min_kappa_q32_fast(ext_lf.log2(), log2_delta_prev) else {
                            continue;
                        };
                        let lf_u = ((ar - 1) * k_lf * 256) as f64;
                        let lf_z = ((ar - 1) * 256 + 32) as f64;
                        let lf_v = est_gr_bytes(lp * R64_D, rms_lf);
                        let tot = acc_b + lf_u + lf_z + lf_v;
                        if best.as_ref().is_none_or(|b| tot < b.0) {
                            *best = Some((tot, plan.clone(), ar, lp, k_lf, beta_lf));
                        }
                    }
                    return;
                }

                let mut cands = Vec::new();
                let min_n_i = if act <= 256 { 8usize } else { 16usize };
                for r_i in 3..=20usize {
                    let n_i = act.div_ceil(r_i);
                    if n_i < min_n_i {
                        continue;
                    }
                    let rms_z = rms * (1.0 + ((r_i - 1) as f64) * l2sq).sqrt();
                    let beta_w_f = ((n_i * R64_D) as f64).sqrt() * rms_z * 1.15;
                    if beta_w_f * slack >= (Q32_P as f64) / 512.0 {
                        continue;
                    }
                    let ext_a = 8.0 * op * slack * beta_w_f;
                    let Some(k1) = min_kappa_q32_fast(ext_a.log2(), log2_delta_prev) else {
                        continue;
                    };
                    let b_w = ULTRA_BASE_T.max((rms_z * 10.0).sqrt().ceil() as i64);
                    let rms_w = ((b_w as f64) / 2.0) / 3.0f64.sqrt();
                    let t_p = r_i * k1 * ULTRA_ELL_T;
                    let w_p = n_i * 2;
                    let nxt = t_p + w_p;
                    if nxt >= (act * 90) / 100 && act > 256 {
                        continue;
                    }
                    let rms_nxt = (((w_p as f64) * rms_w * rms_w
                        + (t_p as f64) * rms_dig * rms_dig)
                        / (nxt as f64))
                        .sqrt();
                    let beta_nxt_f = ((nxt * R64_D) as f64).sqrt() * rms_nxt * 1.15;
                    if beta_nxt_f * slack >= (Q32_P as f64) / 512.0 {
                        continue;
                    }
                    // Unconditional Lemma 4.4 no-wrap check: ||G_w||_op * slack * beta_next < Q32_P / 2
                    let gw_op = (1.0 + (b_w as f64) * (b_w as f64)).sqrt();
                    if gw_op * slack * beta_nxt_f >= (Q32_P as f64) / 2.0 {
                        continue;
                    }
                    // Strictly size b_mat (k2) on verifier-enforced `2 * slack * beta_next`!
                    let Some(k2) =
                        min_kappa_q32_fast((2.0 * slack * beta_nxt_f).log2(), log2_delta_prev)
                    else {
                        continue;
                    };
                    let is_last = st + 1 == max_st;
                    // Every stage pays its own `k2 * 256` commitment (`u_init` for st=0, `u_next` for st>0),
                    // plus 32B flat leaf hash on the final stage.
                    let u_b = (k2 * 256) as f64 + if is_last { 32.0 } else { 0.0 };
                    // Clear pre-challenge `Z_0..Z_{r_i-1}` (256B each; eliminates z_hat from S_next!).
                    let z_b = (r_i * 256) as f64;
                    let y_b = 2.0
                        + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * rms_nxt)
                        + 2.0
                        + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * rms_z);
                    let p_b = (ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4) as f64;
                    let mu_sc = (nxt.next_power_of_two().trailing_zeros() as usize) + 3 + 1;
                    let sc_b = ((mu_sc * 2 + 2) * 32) as f64;
                    let rd_b = u_b + z_b + y_b + p_b + sc_b;
                    let score = (nxt as f64) * 10.0 + rd_b / 40.0;
                    cands.push((
                        score,
                        nxt,
                        rms_nxt,
                        rd_b,
                        r_i,
                        n_i,
                        k1,
                        k2,
                        b_w,
                        beta_w_f.ceil() as u128,
                        beta_nxt_f.ceil() as u128,
                    ));
                }
                cands.sort_by(|a, b| a.0.total_cmp(&b.0));
                for &(
                    _,
                    nxt,
                    rms_nxt,
                    rd_b,
                    r_i,
                    n_i,
                    k1,
                    k2,
                    b_w,
                    beta_w,
                    beta_next,
                ) in cands.iter().take(8)
                {
                    plan.push(PlanStage {
                        in_polys: act,
                        r_i,
                        n_i,
                        k1,
                        k2,
                        b_w,
                        active_next: nxt,
                        rms_in: rms,
                        beta_w,
                        beta_next,
                    });
                    search(
                        nxt,
                        rms_nxt,
                        st + 1,
                        max_st,
                        acc_b + rd_b,
                        plan,
                        log2_delta_prev,
                        rms_dig,
                        op,
                        l2sq,
                        slack,
                        best,
                    );
                    plan.pop();
                }
            }

            let init_b = 2.0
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
                log2_delta_prev,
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

        let mut stages = Vec::with_capacity(plan_stages.len());
        for (idx, ps) in plan_stages.iter().enumerate() {
            let t_polys = ps.r_i * ps.k1 * ULTRA_ELL_T;
            let t_off = ps.n_i * 2;
            debug_assert_eq!(t_off + t_polys, ps.active_next);

            let gw_op = (1.0 + (ps.b_w as f64) * (ps.b_w as f64)).sqrt();
            assert!(
                gw_op * slack * (ps.beta_next as f64) < (Q32_P as f64) / 2.0,
                "ultra stage {idx}: G_w(w_hat) could wrap mod Q32_P!"
            );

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

            let a_mat = Q32TruncatedTreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2,
                ps.k1,
                ps.n_i,
            );
            let b_mat = Q32TruncatedTreeAjtai::setup(
                Arc::clone(&ntt),
                seed,
                0xC28A_0000 + (idx as u64) * 2 + 1,
                ps.k2,
                t_polys,
            );

            stages.push(UltraStageParams {
                in_polys: ps.in_polys,
                r_i: ps.r_i,
                n_i: ps.n_i,
                in_n_stride: ps.n_i.next_power_of_two(),
                in_r_stride: ps.r_i.next_power_of_two(),
                k1: ps.k1,
                k2: ps.k2,
                b_w: ps.b_w,
                t_off,
                t_polys,
                active_next: ps.active_next,
                next_r,
                next_n,
                next_n_stride: next_n.next_power_of_two(),
                next_r_stride: next_r.next_power_of_two(),
                beta_in,
                beta_w: ps.beta_w,
                beta_next: ps.beta_next,
                a_mat,
                b_mat,
            });
        }

        let leaf_a = Q32TruncatedTreeAjtai::setup(
            Arc::clone(&ntt),
            seed,
            0xC28F_0000,
            leaf_kappa,
            leaf_polys,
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
            leaf_arity,
            leaf_polys,
            leaf_n_stride: leaf_polys.next_power_of_two(),
            leaf_r_stride: leaf_arity.next_power_of_two(),
            leaf_kappa,
            leaf_beta,
            leaf_a,
        }
    }

    /// Exact minimum `(pq_bits, classical_bits)` BKZ Core-SVP security across every flat MSIS
    /// matrix in the Tucked tail, computed directly from verifier-enforced norm bounds.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for st in &self.stages {
            let ext_a = 8.0 * CHALLENGE64_OP_BOUND_F64 * BIN1_EXTRACTION_FACTOR * (st.beta_w as f64);
            let (pq_a, cl_a) = core_svp_bits_generic(st.k1 * R64_D, ext_a.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * BIN1_EXTRACTION_FACTOR * (st.beta_next as f64);
            let (pq_b, cl_b) = core_svp_bits_generic(st.k2 * R64_D, ext_b.log2(), Q32_BITS as f64);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);
        }
        let ext_leaf = 8.0 * CHALLENGE64_OP_BOUND_F64 * (self.leaf_beta as f64);
        let (pq_l, cl_l) =
            core_svp_bits_generic(self.leaf_kappa * R64_D, ext_leaf.log2(), Q32_BITS as f64);
        (min_pq.min(pq_l), min_cl.min(cl_l))
    }
}
