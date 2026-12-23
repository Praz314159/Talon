//! Multilinear `eq` tables and degree-3 sumcheck over `Gl2`.

use super::arith::*;
use crate::transcript::Transcript;

// =============================================================================
// Goldilocks F_{p^2} Multilinear & Degree-3 Sumcheck Primitives
// =============================================================================

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg3Gl2 {
    pub g0: Gl2,
    pub g2: Gl2,
    pub g3: Gl2,
}

#[derive(Clone, Debug)]
pub struct UnifiedSumcheckProofGl2 {
    pub rounds: Vec<SumcheckRoundDeg3Gl2>,
    pub final_v: Vec<Gl2>,
}

pub fn build_eq_table_gl2_lsb(r: &[Gl2]) -> Vec<Gl2> {
    let mut tbl = vec![Gl2::ONE];
    for &ri in r {
        let one_minus_ri = Gl2::ONE.sub(ri);
        let mut next = vec![Gl2::ZERO; tbl.len() * 2];
        for (i, &v) in tbl.iter().enumerate() {
            next[i] = v.mul(one_minus_ri);
            next[i + tbl.len()] = v.mul(ri);
        }
        tbl = next;
    }
    tbl
}

#[inline]
pub fn eval_eq_gl2_lsb(r: &[Gl2], x: &[Gl2]) -> Gl2 {
    assert_eq!(r.len(), x.len());
    let mut acc = Gl2::ONE;
    for (&ri, &xi) in r.iter().zip(x.iter()) {
        let t0 = Gl2::ONE.sub(ri).mul(Gl2::ONE.sub(xi));
        let t1 = ri.mul(xi);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

pub fn eval_mle_gl2_lsb(mut tbl: Vec<Gl2>, r: &[Gl2]) -> Gl2 {
    assert_eq!(tbl.len(), 1usize << r.len());
    for &ri in r {
        let half = tbl.len() / 2;
        for i in 0..half {
            let v0 = tbl[2 * i];
            let v1 = tbl[2 * i + 1];
            tbl[i] = v0.add(ri.mul(v1.sub(v0)));
        }
        tbl.truncate(half);
    }
    tbl[0]
}

#[inline]
pub fn eval_deg3_gl2(y0: Gl2, y1: Gl2, y2: Gl2, y3: Gl2, r: Gl2) -> Gl2 {
    let one = Gl2::ONE;
    let two = Gl2::from_base(2);
    let three = Gl2::from_base(3);
    let inv2 = Gl2::from_base(gl_inv(2));
    let inv6 = Gl2::from_base(gl_inv(6));

    let r0 = r;
    let r1 = r.sub(one);
    let r2 = r.sub(two);
    let r3 = r.sub(three);

    let l0 = r1.mul(r2).mul(r3).mul(inv6).neg();
    let l1 = r0.mul(r2).mul(r3).mul(inv2);
    let l2 = r0.mul(r1).mul(r3).mul(inv2).neg();
    let l3 = r0.mul(r1).mul(r2).mul(inv6);

    y0.mul(l0).add(y1.mul(l1)).add(y2.mul(l2)).add(y3.mul(l3))
}

pub fn verify_unified_rounds_gl2(
    claim: Gl2,
    expected_rounds: usize,
    proof: &UnifiedSumcheckProofGl2,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Gl2>, Gl2), &'static str> {
    if proof.rounds.len() != expected_rounds {
        return Err("gl2 unified sumcheck round count mismatch");
    }
    let mut cur = claim;
    let mut ch = Vec::with_capacity(expected_rounds);
    for rd in &proof.rounds {
        let g1 = cur.sub(rd.g0);
        tr.absorb_gl2(label, &rd.g0);
        tr.absorb_gl2(label, &rd.g2);
        tr.absorb_gl2(label, &rd.g3);
        let r = tr.challenge_gl2(label);
        cur = eval_deg3_gl2(rd.g0, g1, rd.g2, rd.g3, r);
        ch.push(r);
    }
    Ok((ch, cur))
}

