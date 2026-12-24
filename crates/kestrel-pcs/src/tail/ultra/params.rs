//! `UltraTailParams`, `UltraStageParams`, and strict Module-SIS Core-SVP sizing.

use super::tree::*;
use super::{ULTRA_BASE_CHOICES, ULTRA_LIFT_HI_LEN, ULTRA_LIFTS};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use talon_math::projections::bin1::{BIN1_EXTRACTION_FACTOR, BIN1_OUT};
use talon_math::ring::r64_q32::{PartialNtt64Q32, Q32_BITS, Q32_P};
use talon_math::ring::r64_q36::{CHALLENGE64_OP_BOUND_F64, Challenge64, R64_D};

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
    (((std::f64::consts::PI * bp).powf(1.0 / bp) * bp / two_pi_e).powf(1.0 / (2.0 * (bp - 1.0))))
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
    /// Per-stage balanced decomposition digit count `ell_t in {4, 5, 6, 7}` and base `base_t in {257, 85, 41, 25}`.
    pub ell_t: usize,
    pub base_t: i64,
    /// Number of witness limbs (`1`: pass `w_folded` directly without `y_w`; `2`: balanced base-`b_w` split + `y_w`).
    pub ell_w: usize,
    /// 2-digit witness decomposition base `b_w` (`0` when `ell_w == 1`; else `w_folded = d0 + b_w * d1`).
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

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlanStage {
    in_polys: usize,
    r_i: usize,
    n_i: usize,
    k1: usize,
    k2: usize,
    ell_t: usize,
    base_t: i64,
    ell_w: usize,
    b_w: i64,
    active_next: usize,
    rms_in: f64,
    beta_w: u128,
    beta_next: u128,
}

impl PlanStage {
    const EMPTY: Self = Self {
        in_polys: 0,
        r_i: 0,
        n_i: 0,
        k1: 0,
        k2: 0,
        ell_t: 0,
        base_t: 0,
        ell_w: 0,
        b_w: 0,
        active_next: 0,
        rms_in: 0.0,
        beta_w: 0,
        beta_next: 0,
    };
}

type CachedUltraPlan = (Vec<PlanStage>, usize, usize, usize, u128);
type UltraPlanCache = Mutex<HashMap<(usize, usize, u64), CachedUltraPlan>>;

/// Pure seed-independent 3D Pareto-frontier DP schedule solver, memoized by
/// `(in_polys_r64, profile.kappa(), init_rms.to_bits())`.
fn solve_ultra_plan(
    in_polys_r64: usize,
    profile: KestrelProfile,
    init_rms: f64,
) -> CachedUltraPlan {
    static PLAN_CACHE: OnceLock<UltraPlanCache> = OnceLock::new();
    let key = (in_polys_r64, profile.kappa(), init_rms.to_bits());
    let cache = PLAN_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(&key) {
        return hit.clone();
    }

    let (min_cl, min_pq) = match profile {
        KestrelProfile::Profile128 => (128.0, 116.0),
        KestrelProfile::Profile160 => (141.0, 128.0),
        KestrelProfile::Profile192 => (160.0, 145.0),
    };
    let op = CHALLENGE64_OP_BOUND_F64;
    let l2sq = Challenge64::L2_SQ as f64;
    let slack = BIN1_EXTRACTION_FACTOR;

    let log2_delta_prev = log2_delta_threshold(min_cl, min_pq);
    type BestUltraPlan = (f64, Vec<PlanStage>, usize, usize, usize, f64);
    let mut best: Option<BestUltraPlan> = None;
    let min_st = if in_polys_r64 <= 256 { 1usize } else { 2usize };
    const MAX_ST: usize = 5;
    // Strictly admissible wire-byte lower bounds per remaining internal stage & leaf:
    // stage: u_b>=768 + z_b>=768 + y_b>=365 + p_b=112 + sc_b>=320 = 2333; leaf: 32 + 768 + 288 = 1088.
    const MIN_STAGE_B: f64 = 2300.0;
    const MIN_LEAF_B: f64 = 1080.0;

    #[derive(Clone, Copy)]
    struct FrontierState {
        act: usize,
        rms: f64,
        acc_b: f64,
        len: usize,
        plan: [PlanStage; MAX_ST],
    }

    let init_b = 2.0
        + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * init_rms)
        + 150.0
        + (ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4) as f64
        + (((in_polys_r64.next_power_of_two().trailing_zeros() as usize) + 4) * 2 + 1) as f64
            * 32.0;

    let mut cur = vec![FrontierState {
        act: in_polys_r64,
        rms: init_rms,
        acc_b: init_b,
        len: 0,
        plan: [PlanStage::EMPTY; MAX_ST],
    }];
    let mut next_raw: Vec<FrontierState> = Vec::with_capacity(2048);

    for st in 0..=MAX_ST {
        // 1. Evaluate leaf closure for all states in the current layer when `st >= min_st`.
        if st >= min_st {
            for s in &cur {
                if best.as_ref().is_some_and(|b| s.acc_b + MIN_LEAF_B >= b.0) {
                    continue;
                }
                for ar in 2..=10usize {
                    let lp = s.act.div_ceil(ar);
                    let c_lf = if lp * R64_D >= 4096 { 1.12 } else { 1.18 };
                    let rms_lf = s.rms * (1.0 + ((ar - 1) as f64) * l2sq).sqrt();
                    let beta_lf = ((lp * R64_D) as f64).sqrt() * rms_lf * c_lf;
                    let ext_lf = 8.0 * op * beta_lf;
                    let Some(k_lf) = min_kappa_q32_fast(ext_lf.log2(), log2_delta_prev) else {
                        continue;
                    };
                    let lf_u = ((ar - 1) * k_lf * 256) as f64;
                    let lf_z = ((ar - 1) * 256 + 32) as f64;
                    let lf_v = est_gr_bytes(lp * R64_D, rms_lf);
                    // Include the final-stage 32-byte leaf commitment hash overhead.
                    let tot = s.acc_b + 32.0 + lf_u + lf_z + lf_v;
                    if best.as_ref().is_none_or(|b| tot < b.0) {
                        *best.get_or_insert_with(|| (f64::INFINITY, Vec::new(), 0, 0, 0, 0.0)) =
                            (tot, s.plan[..s.len].to_vec(), ar, lp, k_lf, beta_lf);
                    }
                }
            }
        }
        if st == MAX_ST {
            break;
        }

        // 2. Expand all surviving states across `(r_i in 3..=22, base in ULTRA_BASE_CHOICES)`.
        next_raw.clear();
        for s in &cur {
            if best
                .as_ref()
                .is_some_and(|b| s.acc_b + MIN_STAGE_B + MIN_LEAF_B >= b.0)
            {
                continue;
            }
            let act = s.act;
            let rms = s.rms;
            let min_n_i = if act <= 256 { 8usize } else { 16usize };
            for r_i in 3..=22usize {
                let n_i = act.div_ceil(r_i);
                if n_i < min_n_i {
                    continue;
                }
                let c_w = if n_i * R64_D >= 4096 { 1.12 } else { 1.18 };
                let rms_z = rms * (1.0 + ((r_i - 1) as f64) * l2sq).sqrt();
                let beta_w_f = ((n_i * R64_D) as f64).sqrt() * rms_z * c_w;
                if beta_w_f * slack >= (Q32_P as f64) / 512.0 {
                    continue;
                }
                let ext_a = 8.0 * op * slack * beta_w_f;
                let Some(k1_w2) = min_kappa_q32_fast(ext_a.log2(), log2_delta_prev) else {
                    continue;
                };
                // MSE-optimal 2-digit split balancing d0 (rms bw/sqrt(12)) and d1 (rms rms_z/bw).
                let b_w_2 = ((rms_z * 12.0f64.sqrt()).sqrt().round() as i64).max(4);
                let bw_f = b_w_2 as f64;
                let rms_w_2 = (((bw_f * bw_f) / 12.0 + (rms_z / bw_f).powi(2)) / 2.0).sqrt();
                let gw_op_2 = (1.0 + bw_f * bw_f).sqrt();
                let z_b = (r_i * 256) as f64;
                let y_w_b_2 = 2.0 + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * rms_z);
                let p_b = (ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4) as f64;

                for ell_w in [2usize, 1usize] {
                    let (b_w, rms_w, gw_op, y_w_b) = if ell_w == 2 {
                        (b_w_2, rms_w_2, gw_op_2, y_w_b_2)
                    } else {
                        (0i64, rms_z, 1.0f64, 0.0f64)
                    };
                    for &(ell_t, base_t) in &ULTRA_BASE_CHOICES {
                        let rms_dig = ((base_t as f64) / 2.0) / 3.0f64.sqrt();
                        // When `ell_w == 1`, `a_mat` is bounded by `8 * op * slack * beta_next` (Lemma 4.4)
                        // rather than `beta_w`; iterate once if `k1` grows so `t_p = r_i * k1 * ell_t` is exact.
                        let mut k1 = k1_w2;
                        let mut solved: Option<(usize, f64, f64, usize)> = None;
                        for _ in 0..3 {
                            let t_p = r_i * k1 * ell_t;
                            let w_p = n_i * ell_w;
                            let nxt = t_p + w_p;
                            if nxt >= (act * 92) / 100 && act > 256 {
                                solved = None;
                                break;
                            }
                            let c_nxt = if nxt * R64_D >= 4096 { 1.12 } else { 1.18 };
                            let rms_nxt = (((w_p as f64) * rms_w * rms_w
                                + (t_p as f64) * rms_dig * rms_dig)
                                / (nxt as f64))
                                .sqrt();
                            let beta_nxt_f = ((nxt * R64_D) as f64).sqrt() * rms_nxt * c_nxt;
                            if beta_nxt_f * slack >= (Q32_P as f64) / 512.0
                                || gw_op * slack * beta_nxt_f >= (Q32_P as f64) / 2.0
                            {
                                solved = None;
                                break;
                            }
                            if ell_w == 1 {
                                let Some(k1_req) = min_kappa_q32_fast(
                                    (8.0 * op * slack * beta_nxt_f).log2(),
                                    log2_delta_prev,
                                ) else {
                                    solved = None;
                                    break;
                                };
                                if k1_req != k1 {
                                    k1 = k1_req;
                                    continue;
                                }
                            }
                            let Some(k2) = min_kappa_q32_fast(
                                (2.0 * slack * beta_nxt_f).log2(),
                                log2_delta_prev,
                            ) else {
                                solved = None;
                                break;
                            };
                            solved = Some((nxt, rms_nxt, beta_nxt_f, k2));
                            break;
                        }
                        let Some((nxt, rms_nxt, beta_nxt_f, k2)) = solved else {
                            continue;
                        };
                        let u_b = (k2 * 256) as f64;
                        let y_b = 2.0 + est_gr_bytes(BIN1_OUT, 128.0f64.sqrt() * rms_nxt) + y_w_b;
                        let mu_sc = (nxt.next_power_of_two().trailing_zeros() as usize) + 3 + 1;
                        let sc_b = ((mu_sc * 2 + 1) * 32) as f64;
                        let new_acc = s.acc_b + u_b + z_b + y_b + p_b + sc_b;
                        if best.as_ref().is_some_and(|b| new_acc + MIN_LEAF_B >= b.0) {
                            continue;
                        }
                        let mut plan = s.plan;
                        plan[s.len] = PlanStage {
                            in_polys: act,
                            r_i,
                            n_i,
                            k1,
                            k2,
                            ell_t,
                            base_t,
                            ell_w,
                            b_w,
                            active_next: nxt,
                            rms_in: rms,
                            beta_w: if ell_w == 2 {
                                beta_w_f.ceil() as u128
                            } else {
                                0
                            },
                            beta_next: beta_nxt_f.ceil() as u128,
                        };
                        next_raw.push(FrontierState {
                            act: nxt,
                            rms: rms_nxt,
                            acc_b: new_acc,
                            len: s.len + 1,
                            plan,
                        });
                    }
                }
            }
        }

        // 3. O(N) power-of-2-aligned log-bucketed 3D Pareto-frontier memoization in `(acc_b, act, rms)`:
        // sorting by `acc_b` ascending guarantees every previously kept state `p` already
        // satisfies `p.acc_b <= state.acc_b`. Bucketing `(act - 1)` at 16 buckets/octave (~4.4%
        // width, strictly aligned with `act.next_power_of_two()` boundaries so `256` and `257`
        // never share a bucket) with a prefix-min `best_rms` table checks dominance in O(1)!
        next_raw.sort_unstable_by(|a, b| {
            a.acc_b
                .total_cmp(&b.acc_b)
                .then_with(|| a.act.cmp(&b.act))
                .then_with(|| a.rms.total_cmp(&b.rms))
        });
        const N_BUCKETS: usize = 288; // covers act up to 2^17 = 131_072 at 16 buckets/octave
        let mut best_rms = [f64::INFINITY; N_BUCKETS];
        cur.clear();
        for state in &next_raw {
            let a = state.act.saturating_sub(1).max(1);
            let msb = (usize::BITS - 1 - a.leading_zeros()) as usize;
            let frac = if msb >= 4 {
                (a >> (msb - 4)) & 15
            } else {
                (a << (4 - msb)) & 15
            };
            let b = ((msb << 4) | frac).min(N_BUCKETS - 1);
            if best_rms[b] <= state.rms * 1.035 {
                continue;
            }
            cur.push(*state);
            for slot in &mut best_rms[b..] {
                if *slot <= state.rms {
                    break;
                }
                *slot = state.rms;
            }
        }
        if cur.is_empty() {
            break;
        }
    }

    let (_, plan_stages, leaf_arity, leaf_polys, leaf_kappa, leaf_beta_f) =
        best.expect("UltraTailParams schedule search failed");
    let res = (
        plan_stages,
        leaf_arity,
        leaf_polys,
        leaf_kappa,
        leaf_beta_f.ceil() as u128,
    );
    cache.lock().unwrap().insert(key, res.clone());
    res
}

impl UltraTailParams {
    pub fn setup(
        seed: &[u8; 32],
        n_scalars: usize,
        profile: KestrelProfile,
        init_rms: f64,
    ) -> Self {
        assert!(n_scalars >= 4096 && n_scalars.is_multiple_of(R64_D));
        let ntt = Arc::new(PartialNtt64Q32::new());
        let in_polys_r64 = n_scalars / R64_D;

        let c_init = if n_scalars >= 32_768 { 1.12 } else { 1.18 };
        let beta_0 = ((n_scalars as f64).sqrt() * init_rms * c_init).ceil() as u128;
        let max_limb_dot_5 = (16.0f64 * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
        let (limb_bits, limbs_per_coord, max_limb_dot) =
            if (max_limb_dot_5 as f64) * BIN1_EXTRACTION_FACTOR < (Q32_P as f64) / 2.0 {
                (5u32, 13usize, max_limb_dot_5)
            } else {
                let md4 = (8.0f64 * (n_scalars as f64).sqrt() * (beta_0 as f64)).ceil() as u128;
                (4u32, 16usize, md4)
            };
        assert!(
            ((max_limb_dot as f64) * BIN1_EXTRACTION_FACTOR) < (Q32_P as f64) / 2.0,
            "ultra limb bridge would wrap mod Q32_P!"
        );

        let slack = BIN1_EXTRACTION_FACTOR;
        let (plan_stages, leaf_arity, leaf_polys, leaf_kappa, leaf_beta) =
            solve_ultra_plan(in_polys_r64, profile, init_rms);

        let mut mat_specs: Vec<(u64, usize, usize)> = Vec::with_capacity(plan_stages.len() * 2 + 1);
        for (idx, ps) in plan_stages.iter().enumerate() {
            let t_polys = ps.r_i * ps.k1 * ps.ell_t;
            mat_specs.push((0xC28A_0000 + (idx as u64) * 2, ps.k1, ps.n_i));
            mat_specs.push((0xC28A_0000 + (idx as u64) * 2 + 1, ps.k2, t_polys));
        }
        mat_specs.push((0xC28F_0000, leaf_kappa, leaf_polys));
        let mut mats = Q32TruncatedTreeAjtai::setup_batch(&ntt, seed, &mat_specs).into_iter();

        let mut stages = Vec::with_capacity(plan_stages.len());
        for (idx, ps) in plan_stages.iter().enumerate() {
            let t_polys = ps.r_i * ps.k1 * ps.ell_t;
            let t_off = ps.n_i * ps.ell_w;
            debug_assert_eq!(t_off + t_polys, ps.active_next);

            let gw_op = if ps.ell_w > 1 {
                (1.0 + (ps.b_w as f64) * (ps.b_w as f64)).sqrt()
            } else {
                1.0
            };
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

            let a_mat = mats.next().unwrap();
            let b_mat = mats.next().unwrap();

            stages.push(UltraStageParams {
                in_polys: ps.in_polys,
                r_i: ps.r_i,
                n_i: ps.n_i,
                in_n_stride: ps.n_i.next_power_of_two(),
                in_r_stride: ps.r_i.next_power_of_two(),
                k1: ps.k1,
                k2: ps.k2,
                ell_t: ps.ell_t,
                base_t: ps.base_t,
                ell_w: ps.ell_w,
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

        let leaf_a = mats.next().unwrap();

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
            let bw_eff = if st.ell_w > 1 {
                st.beta_w as f64
            } else {
                st.beta_next as f64
            };
            let ext_a = 8.0 * CHALLENGE64_OP_BOUND_F64 * BIN1_EXTRACTION_FACTOR * bw_eff;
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
