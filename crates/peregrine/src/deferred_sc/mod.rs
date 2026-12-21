//! Ultra-Fast MSB-First Deferred-Projection Unified Degree-3 Sumcheck for Peregrine.
//!
//! Zero-materialization architecture combining six exact algebraic optimizations:
//! 1. **MSB-first binding** matches `StructuredKaneNelson`'s outer-to-inner stage hierarchy (`J_{L-1} .. J_0`),
//!    running all upper-stage projection terms on tiny `<= 16,384`-element tables.
//! 2. **Exact Negacyclic Parseval NTT-Domain `s2` & `h_ntt` (ZERO `w2_ring` materialization!):**
//!    Eliminates the `805 MiB` `w2_ring` allocation and all `327,680` inverse NTTs by keeping `s2` and
//!    `h_w` in negacyclic NTT domain across all upper signature rounds (`0..n_upper`):
//!    - `sum_j w2_ring[j] * s2[j] == 512^{-1} * sum_s gt_ntt[s] * h_w[s] * s2_ntt[s]`
//!    - `sum_j s2[j]^2 == 256^{-1} * sum_{s=0}^{255} s2_ntt[s] * s2_ntt[511 ^ s]` (2x fewer muls!)
//!      Only `<= 8` inverse NTTs are run once at the Stage-0 handoff (`< 0.15 ms`)!
//! 3. **Pure-Integer Rounds 0, 1, AND 2 (`ZERO` `ExtElem`/`Gl2` allocation until `N/8`!):**
//!    Defers field-vector materialization all the way down to `N/8` (`4,096` sigs at 32K = 8x smaller
//!    than Round 0, cutting >2.6 GiB of DRAM allocation & page-fault traffic!), using pure 32-bit
//!    NEON `lincomb4_u32_12289` & `lincomb8_u32_12289` and ping-pong buffer reuse for `rd >= 4`!
//! 4. **Compact 4-element `e_compact`** (`128x` smaller than `e_pad`).
//! 5. **Rank-1 factored `w1_ring`** (`n_sigs`-element dot product instead of `N`).


mod ext_field;
mod gl2;

pub use ext_field::prove_peregrine_msb_deferred;
pub use gl2::prove_peregrine_msb_deferred_gl2;

use talon_math::field::ext_field::{ExtElem, ExtFieldParams};
use talon_math::ring::ntt::NttPlan;

use crate::FALCON_N;


pub(crate) const PAR_THRESH: usize = 2048;
/// `256^{-1} mod 12289 = 12241` (`256 * 12241 = 3,133,696 = 255 * 12289 + 1`).
pub(crate) const INV_256_MOD_12289: u32 = 12241;

pub(crate) fn nthreads(work: usize) -> usize {
    if work < PAR_THRESH {
        1
    } else {
        talon_math::config::num_threads()
            .min(work / 1024)
            .max(1)
    }
}

#[inline(always)]
pub(crate) fn fast_mod_12289(v: i64, fp: ExtFieldParams) -> u32 {
    if (0..12289).contains(&v) {
        v as u32
    } else if (-12288..0).contains(&v) {
        (v + 12289) as u32
    } else {
        fp.reduce_i64(v)
    }
}

#[inline(always)]
pub(crate) fn fold_ext(v0: ExtElem, v1: ExtElem, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == v1 {
        v0
    } else {
        v0.add(r.mul(v1.sub(v0, fp), fp), fp)
    }
}

#[inline(always)]
pub(crate) fn fold_i64(v0: i64, v1: i64, r: ExtElem, fp: ExtFieldParams) -> ExtElem {
    if v0 == 0 && v1 == 0 {
        return ExtElem::ZERO;
    }
    let diff = v1 - v0;
    let mut res = if diff == 0 {
        ExtElem::ZERO
    } else {
        r.scale_base(fast_mod_12289(diff, fp), fp)
    };
    if v0 != 0 {
        let v0_m = fast_mod_12289(v0, fp);
        let c0 = res.c[0] + v0_m;
        res.c[0] = if c0 >= fp.p { c0 - fp.p } else { c0 };
    }
    res
}

#[inline(always)]
pub(crate) fn fold4_i64_ext(x: [i64; 4], b: [ExtElem; 4], fp: ExtFieldParams) -> ExtElem {
    if (x[0] | x[1] | x[2] | x[3]) == 0 {
        return ExtElem::ZERO;
    }
    ExtElem::lincomb4_u32_12289(
        b,
        [
            fast_mod_12289(x[0], fp),
            fast_mod_12289(x[1], fp),
            fast_mod_12289(x[2], fp),
            fast_mod_12289(x[3], fp),
        ],
        fp,
    )
}

#[inline(always)]
pub(crate) fn fold8_i64_ext(x: [i64; 8], b: &[ExtElem; 8], fp: ExtFieldParams) -> ExtElem {
    if (x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7]) == 0 {
        return ExtElem::ZERO;
    }
    ExtElem::lincomb8_u32_12289(
        b,
        [
            fast_mod_12289(x[0], fp),
            fast_mod_12289(x[1], fp),
            fast_mod_12289(x[2], fp),
            fast_mod_12289(x[3], fp),
            fast_mod_12289(x[4], fp),
            fast_mod_12289(x[5], fp),
            fast_mod_12289(x[6], fp),
            fast_mod_12289(x[7], fp),
        ],
        fp,
    )
}

#[inline(always)]
pub(crate) fn fold8_u16_ext(x: [u16; 8], b: &[ExtElem; 8], fp: ExtFieldParams) -> ExtElem {
    ExtElem::lincomb8_u32_12289(
        b,
        [
            x[0] as u32,
            x[1] as u32,
            x[2] as u32,
            x[3] as u32,
            x[4] as u32,
            x[5] as u32,
            x[6] as u32,
            x[7] as u32,
        ],
        fp,
    )
}

pub(crate) fn intt_ext_512(slots: &[ExtElem], ntt: &NttPlan, fp: ExtFieldParams) -> Vec<ExtElem> {
    let mut poly = vec![ExtElem::ZERO; FALCON_N];
    let mut buf = [0i32; FALCON_N];
    for d in 0..fp.deg {
        for s in 0..FALCON_N {
            buf[s] = slots[s].c[d] as i32;
        }
        ntt.inverse(&mut buf);
        for j in 0..FALCON_N {
            poly[j].c[d] = fast_mod_12289(buf[j] as i64, fp);
        }
    }
    poly
}

pub(crate) fn hw_ntt_to_w2_ring_512(
    hw_slots: &[ExtElem],
    gt_ntt: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> Vec<ExtElem> {
    let prod_slots: Vec<ExtElem> = (0..FALCON_N)
        .map(|s| gt_ntt[s].mul(hw_slots[s], fp))
        .collect();
    let prod = intt_ext_512(&prod_slots, ntt, fp);
    let mut row = vec![ExtElem::ZERO; FALCON_N];
    row[0] = prod[0];
    for j in 1..FALCON_N {
        row[j] = prod[FALCON_N - j].neg(fp);
    }
    row
}

/// Zero-materialization Prime-0 Falcon ring context using exact negacyclic Parseval NTT domain!
pub struct FalconRingMsbCtx<'a> {
    pub eq_sig_scaled: Vec<ExtElem>,
    pub eq_coef: Vec<ExtElem>,
    pub h_ntt: &'a [u16],
    pub ntt: &'a NttPlan,
}

pub(crate) fn build_gt_ntt_and_alpha(
    eq_coef: &[ExtElem],
    ntt: &NttPlan,
    fp: ExtFieldParams,
) -> (Vec<ExtElem>, Vec<ExtElem>) {
    let p = fp.p as i64;
    let mut gt_ntt = vec![ExtElem::ZERO; FALCON_N];
    let mut buf = [0i32; FALCON_N];
    for d in 0..fp.deg {
        buf[0] = eq_coef[0].c[d] as i32;
        for k in 1..FALCON_N {
            let v = eq_coef[k].c[d] as i64;
            buf[FALCON_N - k] = if v == 0 { 0 } else { (p - v) as i32 };
        }
        ntt.forward(&mut buf);
        for s in 0..FALCON_N {
            gt_ntt[s].c[d] = fast_mod_12289(buf[s] as i64, fp);
        }
    }
    let inv_n = ntt.n_inv;
    let alpha: Vec<ExtElem> = gt_ntt.iter().map(|&g| g.scale_base(inv_n, fp)).collect();
    (gt_ntt, alpha)
}

pub(crate) fn compute_s2_ntt_par(s2_flat: &[i64], n_sigs: usize, ntt: &NttPlan, fp: ExtFieldParams) -> Vec<u16> {
    let mut s2_ntt = vec![0u16; n_sigs * FALCON_N];
    let nt = nthreads(n_sigs * 16).min(n_sigs).max(1);
    let ch = n_sigs.div_ceil(nt);
    talon_math::config::par_scope(|s| {
        for (tid, dst_ch) in s2_ntt.chunks_mut(ch * FALCON_N).enumerate() {
            let s_start = tid * ch;
            let s_cnt = dst_ch.len() / FALCON_N;
            s.spawn(move || {
                let mut buf = [0i32; FALCON_N];
                for li in 0..s_cnt {
                    let i = s_start + li;
                    let src = &s2_flat[i * FALCON_N..(i + 1) * FALCON_N];
                    for j in 0..FALCON_N {
                        buf[j] = src[j] as i32;
                    }
                    ntt.forward(&mut buf);
                    let dst = &mut dst_ch[li * FALCON_N..(li + 1) * FALCON_N];
                    for k in 0..FALCON_N {
                        dst[k] = fast_mod_12289(buf[k] as i64, fp) as u16;
                    }
                }
            });
        }
    });
    s2_ntt
}

