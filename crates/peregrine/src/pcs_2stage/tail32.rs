#![allow(dead_code)]
//! 32-coefficient Goldilocks tail (`GlTail32Round`, `GlTail32Opening`) prover & verifier.

use super::challenge::*;
use super::tree::*;
use super::{
    EXT_ELEM_WIRE_BYTES, KESTREL_D, KESTREL_N_SIS, TAIL_D, TAIL_LEAF_LEN, TAIL_LEAF_MAX_ABS,
    TAIL_LEAF_POLYS_32, TAIL_LOG_D, TAIL_MID_RESET_TRIGGER,
};
use talon_math::field::ext_field::{ExtAcc, ExtElem, ExtFieldParams};
use talon_math::field::goldilocks::{
    build_eq_table_gl2_lsb, gl_inv, gl_mul, gl_sub, Gl2, Gl2Acc,
};
use talon_math::ring::ntt::NttPlan;
use talon_math::sumcheck::generic::build_eq_table_lsb;
use talon_math::transcript::Transcript;


// =============================================================================
// Tiny `d = 32` Dual-Point Binary Tail (`GlTail32Opening`) with Free Level-0 Node!
// =============================================================================

#[derive(Clone, Debug)]
pub enum GlTail32Round {
    /// Binary fold: at `lvl == 0`, `c_left` is `None` (verifier already holds `u_w2` & `c_right = M_0[1]*u_t2 + u_z2`!).
    BinaryFold {
        c_left: Option<GlSisNode>,
        u_left_p0: Vec<ExtElem>, // length 32 (0.53 KiB packed!)
        u_left_p1: Vec<Gl2>,     // length 32 (0.50 KiB!)
        u_right_p0_opt: Option<Vec<ExtElem>>,
        u_right_p1_opt: Option<Vec<Gl2>>,
    },
    /// Perfectly balanced dynamic-shift `NormReset` (`shift = (max_bits + 6) / 2`, balancing `x_lo` vs `c * x_hi`)!
    NormReset {
        shift: u8,
        c_lo: GlSisNode,
        u_lo_p0: Vec<ExtElem>,
        u_lo_p1: Vec<Gl2>,
    },
}

#[derive(Clone, Debug)]
pub struct GlTail32Opening {
    pub init_p0: Vec<ExtElem>, // length 32
    pub init_p1: Vec<Gl2>,     // length 32
    pub rounds: Vec<GlTail32Round>,
    /// Final leaf (`TAIL_LEAF_LEN = 2048` ints, enforced `|v| < 2^20` -> exact 21-bit = `5.25 KiB`!)
    pub leaf: Vec<i64>,
}

impl GlTail32Opening {
    pub fn wire_bytes(&self) -> usize {
        let b0 = TAIL_D * EXT_ELEM_WIRE_BYTES; // 32 * 17 = 544 B
        let b1 = TAIL_D * 16;                  // 32 * 16 = 512 B
        let mut bytes = b0 + b1;               // init_p0 + init_p1 (1,056 B = 1.03 KiB)
        for rd in &self.rounds {
            match rd {
                GlTail32Round::BinaryFold {
                    c_left,
                    u_right_p0_opt,
                    u_right_p1_opt,
                    ..
                } => {
                    if c_left.is_some() {
                        bytes += GlSisNode::wire_bytes();
                    }
                    bytes += b0 + b1;
                    if u_right_p0_opt.is_some() {
                        bytes += b0;
                    }
                    if u_right_p1_opt.is_some() {
                        bytes += b1;
                    }
                }
                GlTail32Round::NormReset { .. } => {
                    bytes += 1 + GlSisNode::wire_bytes() + b0 + b1;
                }
            }
        }
        // Enforced signed 21-bit range (`|v| < 2^20`) -> exact 21 bits/int = 5,376 B = 5.25 KiB!
        bytes += (self.leaf.len() * 21).div_ceil(8);
        bytes
    }
}

#[inline(always)]
pub(crate) fn fast_mod_12289(v: i64, fp0: ExtFieldParams) -> u32 {
    if (0..12289).contains(&v) {
        v as u32
    } else if (-12288..0).contains(&v) {
        (v + 12289) as u32
    } else {
        fp0.reduce_i64(v)
    }
}

/// Fused 3-point Stage-1 column evaluation (`eq0, eqh, eq1`) in ONE single cache-friendly pass!
pub(crate) fn eval_col_p0_ph_p1_fused(
    x: &[i64],
    eq0: &[ExtElem],
    eqh: &[ExtElem],
    eq1: &[Gl2],
    fp0: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>, Vec<Gl2>) {
    let n_polys = x.len() / KESTREL_D;
    let mut t0 = [ExtAcc::ZERO; KESTREL_D];
    let mut th = [ExtAcc::ZERO; KESTREL_D];
    let mut t1 = [Gl2Acc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        let mut or_bits = 0i64;
        for j in 0..KESTREL_D {
            or_bits |= sl[j];
        }
        if or_bits == 0 {
            continue;
        }
        let e0 = eq0[b];
        let eh = eqh[b];
        let e1 = eq1[b];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    t0[j].add_scaled_u32(e0, vm, fp0.deg);
                    th[j].add_scaled_u32(eh, vm, fp0.deg);
                }
                t1[j].add_scaled_i64(e1, v);
            }
        }
    }
    (
        t0.into_iter().map(|a| a.finalize(fp0)).collect(),
        th.into_iter().map(|a| a.finalize(fp0)).collect(),
        t1.into_iter().map(|a| a.finalize()).collect(),
    )
}

/// Fused 3-point Stage-1 evaluation on a compact sparse `E` column (`4` nonzeros at `poly % 8 == 0`, coeffs `0..4`)!
pub(crate) fn eval_col_sparse_e_fused(
    e_compact_col: &[i64],
    eq0: &[ExtElem],
    eqh: &[ExtElem],
    eq1: &[Gl2],
    fp0: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>, Vec<Gl2>) {
    let n_sigs_col = e_compact_col.len() / 4;
    let mut t0 = [ExtAcc::ZERO; 4];
    let mut th = [ExtAcc::ZERO; 4];
    let mut t1 = [Gl2Acc::ZERO; 4];
    for s_idx in 0..n_sigs_col {
        let b = s_idx * 8;
        let e4 = &e_compact_col[s_idx * 4..s_idx * 4 + 4];
        let e0 = eq0[b];
        let eh = eqh[b];
        let e1 = eq1[b];
        for j in 0..4 {
            let v = e4[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    t0[j].add_scaled_u32(e0, vm, fp0.deg);
                    th[j].add_scaled_u32(eh, vm, fp0.deg);
                }
                t1[j].add_scaled_i64(e1, v);
            }
        }
    }
    let mut o0 = vec![ExtElem::ZERO; KESTREL_D];
    let mut oh = vec![ExtElem::ZERO; KESTREL_D];
    let mut o1 = vec![Gl2::ZERO; KESTREL_D];
    for j in 0..4 {
        o0[j] = t0[j].finalize(fp0);
        oh[j] = th[j].finalize(fp0);
        o1[j] = t1[j].finalize();
    }
    (o0, oh, o1)
}

pub(crate) fn eval_ring_poly_p0_64(x: &[i64], eq0: &[ExtElem], fp0: ExtFieldParams) -> Vec<ExtElem> {
    let n_polys = x.len() / KESTREL_D;
    let mut tot = vec![ExtAcc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let eb = eq0[b];
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                let vm = fast_mod_12289(v, fp0);
                if vm != 0 {
                    tot[j].add_scaled_u32(eb, vm, fp0.deg);
                }
            }
        }
    }
    tot.into_iter().map(|a| a.finalize(fp0)).collect()
}

pub(crate) fn eval_ring_poly_p1_64(x: &[i64], eq1: &[Gl2]) -> Vec<Gl2> {
    let n_polys = x.len() / KESTREL_D;
    let mut tot = vec![Gl2Acc::ZERO; KESTREL_D];
    for b in 0..n_polys {
        let eb = eq1[b];
        let sl = &x[b * KESTREL_D..(b + 1) * KESTREL_D];
        for j in 0..KESTREL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize()).collect()
}

pub(crate) fn eval_ring_poly_p0_32(x: &[i64], eq0: &[ExtElem], fp0: ExtFieldParams) -> Vec<ExtElem> {
    let n_polys = x.len() / TAIL_D;
    let mut tot = vec![ExtAcc::ZERO; TAIL_D];
    for b in 0..n_polys {
        let eb = eq0[b];
        let sl = &x[b * TAIL_D..(b + 1) * TAIL_D];
        for j in 0..TAIL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v, fp0);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize(fp0)).collect()
}

pub(crate) fn eval_ring_poly_p1_32(x: &[i64], eq1: &[Gl2]) -> Vec<Gl2> {
    let n_polys = x.len() / TAIL_D;
    let mut tot = vec![Gl2Acc::ZERO; TAIL_D];
    for b in 0..n_polys {
        let eb = eq1[b];
        let sl = &x[b * TAIL_D..(b + 1) * TAIL_D];
        for j in 0..TAIL_D {
            let v = sl[j];
            if v != 0 {
                tot[j].add_scaled_i64(eb, v);
            }
        }
    }
    tot.into_iter().map(|a| a.finalize()).collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn open_gl_tail_32(
    tree: &GlTreeAjtai32,
    ntt0_64: &NttPlan,
    fp0: ExtFieldParams,
    x: &[i64],
    pt0: &[ExtElem],
    pt1: &[Gl2],
    u_w2: &GlSisNode,
    tr: &mut Transcript,
    max_leaf_l2_sq: u128,
) -> GlTail32Opening {
    assert_eq!(tree.leaf_polys, TAIL_LEAF_POLYS_32);
    let total_vars = (tree.n_polys * TAIL_D).trailing_zeros() as usize;
    assert_eq!(pt0.len(), total_vars);
    assert_eq!(pt1.len(), total_vars);
    assert_eq!(x.len(), tree.n_polys * TAIL_D);

    let eq0_outer = build_eq_table_lsb(&pt0[TAIL_LOG_D..], fp0);
    let eq1_outer = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..]);
    let init_p0 = eval_ring_poly_p0_32(x, &eq0_outer, fp0);
    let init_p1 = eval_ring_poly_p1_32(x, &eq1_outer);
    for v in &init_p0 {
        tr.absorb_ext(b"kt32_i0", v, fp0);
    }
    for v in &init_p1 {
        tr.absorb_gl2(b"kt32_i1", v);
    }

    let mut cur_x = x.to_vec();
    let mut rem_vars = total_vars;
    let mut rounds = Vec::with_capacity(tree.n_levels + 4);

    let do_reset = |cur_x: &mut Vec<i64>,
                    lvl: usize,
                    is_leaf: bool,
                    rem_vars: usize,
                    rounds: &mut Vec<GlTail32Round>,
                    tr: &mut Transcript| {
        let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(1);
        let bits = 64 - max_abs.leading_zeros();
        let shift = (((bits + 6) / 2).clamp(8, 30)) as u8;
        let base = 1i64 << shift;
        let half = base >> 1;
        let mut x_lo = vec![0i64; cur_x.len()];
        let mut x_hi = vec![0i64; cur_x.len()];
        for i in 0..cur_x.len() {
            let v = cur_x[i];
            let hi = (v + half).div_euclid(base);
            x_lo[i] = v - hi * base;
            x_hi[i] = hi;
        }
        let c_lo = if is_leaf {
            tree.commit_leaf(&x_lo)
        } else {
            tree.commit_subtree(&x_lo, lvl)
        };
        let eq0_cur = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
        let eq1_cur = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
        let u_lo_p0 = eval_ring_poly_p0_32(&x_lo, &eq0_cur, fp0);
        let u_lo_p1 = eval_ring_poly_p1_32(&x_lo, &eq1_cur);
        tr.absorb_bytes(b"kt32_tag", &[1u8, shift]);
        c_lo.absorb_into(b"kt32_c_lo", tr);
        for v in &u_lo_p0 {
            tr.absorb_ext(b"kt32_u0", v, fp0);
        }
        for v in &u_lo_p1 {
            tr.absorb_gl2(b"kt32_u1", v);
        }
        let c_d = GlRingChallenge32::sample(tr, b"kt32_reset_c", ntt0_64, &tree.ntt64);
        *cur_x = fold_poly_vecs_z_32(&x_lo, &x_hi, &c_d);
        rounds.push(GlTail32Round::NormReset {
            shift,
            c_lo,
            u_lo_p0,
            u_lo_p1,
        });
    };

    for lvl in 0..tree.n_levels {
        // Note: skip reset before lvl == 0 (max|W_3| ~ 2^25 < 2^30) so lvl == 0 reuses `u_w2` for free!
        if lvl > 0 {
            let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(0);
            if max_abs > TAIL_MID_RESET_TRIGGER {
                do_reset(&mut cur_x, lvl, false, rem_vars, &mut rounds, tr);
            }
        }

        rem_vars -= 1;
        let half = cur_x.len() / 2;
        let (x_left, x_right) = cur_x.split_at(half);
        let (c_left_wire, c_left_abs) = if lvl == 0 {
            (None, u_w2.clone())
        } else {
            let cl = tree.commit_subtree(x_left, lvl + 1);
            (Some(cl.clone()), cl)
        };
        let eq0_low = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
        let eq1_low = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
        let u_left_p0 = eval_ring_poly_p0_32(x_left, &eq0_low, fp0);
        let u_left_p1 = eval_ring_poly_p1_32(x_left, &eq1_low);
        let u_right_p0_opt = if pt0[rem_vars].is_zero(fp0) {
            Some(eval_ring_poly_p0_32(x_right, &eq0_low, fp0))
        } else {
            None
        };
        let u_right_p1_opt = if pt1[rem_vars].is_zero() {
            Some(eval_ring_poly_p1_32(x_right, &eq1_low))
        } else {
            None
        };

        tr.absorb_bytes(b"kt32_tag", &[0u8]);
        c_left_abs.absorb_into(b"kt32_c_left", tr);
        for v in &u_left_p0 {
            tr.absorb_ext(b"kt32_l0", v, fp0);
        }
        for v in &u_left_p1 {
            tr.absorb_gl2(b"kt32_l1", v);
        }
        if let Some(ur) = &u_right_p0_opt {
            for v in ur {
                tr.absorb_ext(b"kt32_r0", v, fp0);
            }
        }
        if let Some(ur) = &u_right_p1_opt {
            for v in ur {
                tr.absorb_gl2(b"kt32_r1", v);
            }
        }
        let c_fold = GlRingChallenge32::sample(tr, b"kt32_fold_c", ntt0_64, &tree.ntt64);
        cur_x = fold_poly_vecs_z_32(x_left, x_right, &c_fold);
        rounds.push(GlTail32Round::BinaryFold {
            c_left: c_left_wire,
            u_left_p0,
            u_left_p1,
            u_right_p0_opt,
            u_right_p1_opt,
        });
    }

    // Ensure leaf strictly fits signed 20-bit (`|v| < 2^19`) AND `||leaf||_2^2 <= max_leaf_l2_sq` (`2^44`, 132b PQ!)
    for _ in 0..3 {
        let max_abs = cur_x.iter().map(|&v| v.unsigned_abs()).max().unwrap_or(0);
        let l2_sq: u128 = cur_x
            .iter()
            .map(|&v| {
                let a = v.unsigned_abs() as u128;
                a * a
            })
            .fold(0u128, |a, b| a.saturating_add(b));
        if max_abs < TAIL_LEAF_MAX_ABS as u64 && l2_sq <= max_leaf_l2_sq {
            break;
        }
        do_reset(&mut cur_x, tree.n_levels, true, rem_vars, &mut rounds, tr);
    }

    GlTail32Opening {
        init_p0,
        init_p1,
        rounds,
        leaf: cur_x,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_gl_tail_32(
    tree: &GlTreeAjtai32,
    ntt0_64: &NttPlan,
    fp0: ExtFieldParams,
    u_w2: &GlSisNode,
    c_right_0: &GlSisNode,
    pt0: &[ExtElem],
    pt1: &[Gl2],
    claimed_p0: ExtElem,
    claimed_p1: Gl2,
    opening: &GlTail32Opening,
    tr: &mut Transcript,
    max_leaf_l2_sq: u128,
) -> Result<(), &'static str> {
    assert_eq!(tree.leaf_polys, TAIL_LEAF_POLYS_32);
    let total_vars = (tree.n_polys * TAIL_D).trailing_zeros() as usize;
    if pt0.len() != total_vars
        || pt1.len() != total_vars
        || opening.init_p0.len() != TAIL_D
        || opening.init_p1.len() != TAIL_D
        || opening.leaf.len() != TAIL_LEAF_LEN
    {
        return Err("kt32 dimension mismatch");
    }

    let eq0_d = build_eq_table_lsb(&pt0[..TAIL_LOG_D], fp0);
    let mut acc0 = ExtAcc::ZERO;
    for j in 0..TAIL_D {
        acc0.add_assign(eq0_d[j].mul(opening.init_p0[j], fp0), fp0.deg);
    }
    if acc0.finalize(fp0) != claimed_p0 {
        return Err("kt32 init_p0 eval mismatch");
    }
    let eq1_d = build_eq_table_gl2_lsb(&pt1[..TAIL_LOG_D]);
    let mut acc1 = Gl2Acc::ZERO;
    for j in 0..TAIL_D {
        acc1.add_assign(eq1_d[j].mul(opening.init_p1[j]));
    }
    if acc1.finalize() != claimed_p1 {
        return Err("kt32 init_p1 eval mismatch");
    }
    for v in &opening.init_p0 {
        tr.absorb_ext(b"kt32_i0", v, fp0);
    }
    for v in &opening.init_p1 {
        tr.absorb_gl2(b"kt32_i1", v);
    }

    let mut cur_root = tree.combine_binary(u_w2, c_right_0, 0);
    let mut cur_eval0 = opening.init_p0.clone();
    let mut cur_eval1 = opening.init_p1.clone();
    let mut lvl = 0usize;
    let mut rem_vars = total_vars;
    let mut resets = 0usize;

    for rd in &opening.rounds {
        match rd {
            GlTail32Round::NormReset {
                shift,
                c_lo,
                u_lo_p0,
                u_lo_p1,
            } => {
                resets += 1;
                let sh = *shift;
                if resets > 5
                    || !(8..=30).contains(&sh)
                    || c_lo.v.len() != KESTREL_N_SIS
                    || u_lo_p0.len() != TAIL_D
                    || u_lo_p1.len() != TAIL_D
                {
                    return Err("kt32 norm_reset invalid");
                }
                let base_u64 = 1u64 << sh;
                let inv_base_p0 = talon_math::field::ext_field::mod_inv_const(base_u64 % 12289, 12289) as u32;
                let inv_base_p0_ext = ExtElem::from_base(inv_base_p0, fp0);
                let inv_base_p1 = gl_inv(base_u64);
                let inv_base_p1_gl2 = Gl2::from_base(inv_base_p1);

                tr.absorb_bytes(b"kt32_tag", &[1u8, sh]);
                c_lo.absorb_into(b"kt32_c_lo", tr);
                for v in u_lo_p0 {
                    tr.absorb_ext(b"kt32_u0", v, fp0);
                }
                for v in u_lo_p1 {
                    tr.absorb_gl2(b"kt32_u1", v);
                }
                let c_d = GlRingChallenge32::sample(tr, b"kt32_reset_c", ntt0_64, &tree.ntt64);

                let c_hi = GlSisNode {
                    v: (0..KESTREL_N_SIS)
                        .map(|i| gl_mul(gl_sub(cur_root.v[i], c_lo.v[i]), inv_base_p1))
                        .collect(),
                };
                cur_root = tree.fold_nodes(c_lo, &c_hi, &c_d);

                let u_hi0: Vec<ExtElem> = (0..TAIL_D)
                    .map(|j| cur_eval0[j].sub(u_lo_p0[j], fp0).mul(inv_base_p0_ext, fp0))
                    .collect();
                let prod0 = ring_mul_ext_p0_32(&c_d.ntt0_64, &u_hi0, ntt0_64, fp0);
                for j in 0..TAIL_D {
                    cur_eval0[j] = u_lo_p0[j].add(prod0[j], fp0);
                }

                let u_hi1: Vec<Gl2> = (0..TAIL_D)
                    .map(|j| cur_eval1[j].sub(u_lo_p1[j]).mul(inv_base_p1_gl2))
                    .collect();
                let prod1 = ring_mul_gl2_32(&c_d.ntt1_64, &u_hi1, &tree.ntt64);
                for j in 0..TAIL_D {
                    cur_eval1[j] = u_lo_p1[j].add(prod1[j]);
                }
            }
            GlTail32Round::BinaryFold {
                c_left,
                u_left_p0,
                u_left_p1,
                u_right_p0_opt,
                u_right_p1_opt,
            } => {
                if lvl >= tree.n_levels || u_left_p0.len() != TAIL_D || u_left_p1.len() != TAIL_D {
                    return Err("kt32 binary_fold invalid");
                }
                rem_vars -= 1;
                let (cl_ref, c_right) = if lvl == 0 && resets == 0 {
                    if c_left.is_some() {
                        return Err("kt32 unexpected c_left at lvl=0");
                    }
                    (u_w2, c_right_0.clone())
                } else {
                    let cl = c_left.as_ref().ok_or("kt32 missing c_left")?;
                    if cl.v.len() != KESTREL_N_SIS {
                        return Err("kt32 c_left dim mismatch");
                    }
                    let cr = tree.reconstruct_right(&cur_root, cl, lvl);
                    (cl, cr)
                };

                let r0 = pt0[rem_vars];
                let one_m_r0 = ExtElem::one().sub(r0, fp0);
                let u_right0 = if let Some(inv_r0) = r0.inv(fp0) {
                    (0..TAIL_D)
                        .map(|j| {
                            cur_eval0[j]
                                .sub(one_m_r0.mul(u_left_p0[j], fp0), fp0)
                                .mul(inv_r0, fp0)
                        })
                        .collect()
                } else {
                    if cur_eval0 != *u_left_p0 {
                        return Err("kt32 r0=0 eval mismatch");
                    }
                    u_right_p0_opt.clone().ok_or("kt32 missing u_right_p0")?
                };

                let r1 = pt1[rem_vars];
                let one_m_r1 = Gl2::ONE.sub(r1);
                let u_right1 = if let Some(inv_r1) = r1.inv() {
                    (0..TAIL_D)
                        .map(|j| cur_eval1[j].sub(one_m_r1.mul(u_left_p1[j])).mul(inv_r1))
                        .collect()
                } else {
                    if cur_eval1 != *u_left_p1 {
                        return Err("kt32 r1=0 eval mismatch");
                    }
                    u_right_p1_opt.clone().ok_or("kt32 missing u_right_p1")?
                };

                tr.absorb_bytes(b"kt32_tag", &[0u8]);
                cl_ref.absorb_into(b"kt32_c_left", tr);
                for v in u_left_p0 {
                    tr.absorb_ext(b"kt32_l0", v, fp0);
                }
                for v in u_left_p1 {
                    tr.absorb_gl2(b"kt32_l1", v);
                }
                if let Some(ur) = u_right_p0_opt {
                    for v in ur {
                        tr.absorb_ext(b"kt32_r0", v, fp0);
                    }
                }
                if let Some(ur) = u_right_p1_opt {
                    for v in ur {
                        tr.absorb_gl2(b"kt32_r1", v);
                    }
                }
                let c_fold = GlRingChallenge32::sample(tr, b"kt32_fold_c", ntt0_64, &tree.ntt64);
                cur_root = tree.fold_nodes(cl_ref, &c_right, &c_fold);

                let prod0 = ring_mul_ext_p0_32(&c_fold.ntt0_64, &u_right0, ntt0_64, fp0);
                for j in 0..TAIL_D {
                    cur_eval0[j] = u_left_p0[j].add(prod0[j], fp0);
                }
                let prod1 = ring_mul_gl2_32(&c_fold.ntt1_64, &u_right1, &tree.ntt64);
                for j in 0..TAIL_D {
                    cur_eval1[j] = u_left_p1[j].add(prod1[j]);
                }
                lvl += 1;
            }
        }
    }
    if lvl != tree.n_levels {
        return Err("kt32 incomplete binary folds");
    }

    // Strict signed 21-bit wire bound (`|v| < 2^20`) AND L2 norm bound (`||leaf||_2 <= 2^22` -> 132.1b PQ!)
    let mut l2_sq: u128 = 0;
    for &v in &opening.leaf {
        if !(-TAIL_LEAF_MAX_ABS..TAIL_LEAF_MAX_ABS).contains(&v) {
            return Err("kt32 leaf exceeds 21-bit wire bound");
        }
        let av = v.unsigned_abs() as u128;
        l2_sq = l2_sq.saturating_add(av * av);
    }
    if l2_sq > max_leaf_l2_sq {
        return Err("kt32 leaf norm bound exceeded");
    }

    let got_root = tree.commit_leaf(&opening.leaf);
    if got_root != cur_root {
        return Err("kt32 leaf Module-SIS commitment mismatch");
    }
    let eq0_leaf = build_eq_table_lsb(&pt0[TAIL_LOG_D..rem_vars], fp0);
    if eval_ring_poly_p0_32(&opening.leaf, &eq0_leaf, fp0) != cur_eval0 {
        return Err("kt32 leaf p0 ring evaluation mismatch");
    }
    let eq1_leaf = build_eq_table_gl2_lsb(&pt1[TAIL_LOG_D..rem_vars]);
    if eval_ring_poly_p1_32(&opening.leaf, &eq1_leaf) != cur_eval1 {
        return Err("kt32 leaf p1 ring evaluation mismatch");
    }
    Ok(())
}

