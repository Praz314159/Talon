//! Degree-2 sumcheck prover and verifier over $\F_{q_{32}^4}$.

use super::field::*;
use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::error::WireError;
use crate::transcript::Transcript;
use crate::wire::{ByteReader, ByteWriter};

// =============================================================================
// 3. Compressed Degree-2 Sumcheck over F_{q_{32}^4} (16 bytes/elem, omits g(1))
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckRoundDeg2Q32 {
    pub g0: Q32Ext4,
    pub g2: Q32Ext4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckProofDeg2Q32 {
    pub rounds: Vec<SumcheckRoundDeg2Q32>,
    pub final_a: Q32Ext4,
    pub final_b: Q32Ext4,
}

impl SumcheckProofDeg2Q32 {
    pub fn wire_bytes(&self) -> usize {
        1 + (self.rounds.len() * 2 + 2) * Q32Ext4::WIRE_BYTES
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        w.write_u8(self.rounds.len() as u8);
        for rd in &self.rounds {
            rd.g0.write_to(w);
            rd.g2.write_to(w);
        }
        self.final_a.write_to(w);
        self.final_b.write_to(w);
    }

    pub fn read_from(r: &mut ByteReader<'_>, expected_rounds: usize) -> Result<Self, WireError> {
        let n_rounds = r.read_u8()? as usize;
        if n_rounds != expected_rounds {
            return Err(WireError::LengthMismatch {
                expected: expected_rounds,
                got: n_rounds,
            });
        }
        let mut rounds = Vec::with_capacity(n_rounds);
        for _ in 0..n_rounds {
            let g0 = Q32Ext4::read_from(r)?;
            let g2 = Q32Ext4::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q32 { g0, g2 });
        }
        let final_a = Q32Ext4::read_from(r)?;
        let final_b = Q32Ext4::read_from(r)?;
        Ok(Self {
            rounds,
            final_a,
            final_b,
        })
    }
}

pub fn prove_deg2_q32_small(
    a_small: &[i64],
    mut b: Vec<Q32Ext4>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q32, Vec<Q32Ext4>) {
    let n = b.len();
    assert!(n.is_power_of_two() && n >= 2 && a_small.len() >= n);
    let mu = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(mu);
    let mut rs = Vec::with_capacity(mu);

    let half0 = n / 2;
    let eval_chunk_r0 = |lo: usize, hi: usize| -> (Q32Ext4, Q32Ext4) {
        let mut s0 = [0i128; 4];
        let mut s2 = [0i128; 4];
        for j in lo..hi {
            let a0 = a_small[2 * j] as i128;
            let a1 = a_small[2 * j + 1] as i128;
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            let a2 = 2 * a1 - a0;
            let b2 = b1.add(b1).sub(b0);
            for lane in 0..4 {
                s0[lane] += (b0.c[lane] as i128) * a0;
                s2[lane] += (b2.c[lane] as i128) * a2;
            }
        }
        let red = |arr: [i128; 4]| -> Q32Ext4 {
            Q32Ext4 {
                c: std::array::from_fn(|l| {
                    let v = arr[l];
                    
                    v.rem_euclid(Q32_P64 as i128) as u32
                }),
            }
        };
        (red(s0), red(s2))
    };
    let (g0_0, g2_0) = if half0 >= 4096 && num_threads() > 1 {
        let chunks = num_threads().min(half0 / 1024).max(1);
        let csz = half0.div_ceil(chunks);
        let partials = par_map_range(chunks, |cid| {
            let lo = cid * csz;
            let hi = (lo + csz).min(half0);
            eval_chunk_r0(lo, hi)
        });
        let mut s0 = Q32Ext4::ZERO;
        let mut s2 = Q32Ext4::ZERO;
        for (p0, p2) in partials {
            s0 = s0.add(p0);
            s2 = s2.add(p2);
        }
        (s0, s2)
    } else {
        eval_chunk_r0(0, half0)
    };
    g0_0.absorb_into(label, tr);
    g2_0.absorb_into(label, tr);
    let r0 = challenge_q32_ext4(tr, label);
    rounds.push(SumcheckRoundDeg2Q32 { g0: g0_0, g2: g2_0 });
    rs.push(r0);

    let mut a = vec![Q32Ext4::ZERO; half0];
    let mut b_next = vec![Q32Ext4::ZERO; half0];
    if half0 >= 4096 && num_threads() > 1 {
        let chunk = (half0 / num_threads()).max(1024);
        par_for_chunks_mut(&mut a, chunk, |cid, a_dst| {
            let base = cid * chunk;
            for (k, slot) in a_dst.iter_mut().enumerate() {
                let j = base + k;
                let a0 = a_small[2 * j];
                let a1 = a_small[2 * j + 1];
                *slot = Q32Ext4::from_i64(a0).add(r0.scale_i64(a1 - a0));
            }
        });
        par_for_chunks_mut(&mut b_next, chunk, |cid, b_dst| {
            let base = cid * chunk;
            for (k, slot) in b_dst.iter_mut().enumerate() {
                let j = base + k;
                let b0 = b[2 * j];
                let b1 = b[2 * j + 1];
                *slot = b0.add(r0.mul(b1.sub(b0)));
            }
        });
    } else {
        for j in 0..half0 {
            let a0 = a_small[2 * j];
            let a1 = a_small[2 * j + 1];
            a[j] = Q32Ext4::from_i64(a0).add(r0.scale_i64(a1 - a0));
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            b_next[j] = b0.add(r0.mul(b1.sub(b0)));
        }
    }
    b = b_next;

    let mut cur = half0;
    for _ in 1..mu {
        let half = cur / 2;
        let mut s0 = Q32Ext4::ZERO;
        let mut s2 = Q32Ext4::ZERO;
        if half >= 4096 && num_threads() > 1 {
            let chunks = num_threads().min(half / 1024).max(1);
            let csz = half.div_ceil(chunks);
            let partials: Vec<(Q32Ext4, Q32Ext4)> = par_map_range(chunks, |cid| {
                let lo = cid * csz;
                let hi = (lo + csz).min(half);
                let mut l0 = Q32Ext4::ZERO;
                let mut l2 = Q32Ext4::ZERO;
                for j in lo..hi {
                    let a0 = a[2 * j];
                    let a1 = a[2 * j + 1];
                    let b0 = b[2 * j];
                    let b1 = b[2 * j + 1];
                    l0 = l0.add(a0.mul(b0));
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    l2 = l2.add(a2.mul(b2));
                }
                (l0, l2)
            });
            for (p0, p2) in partials {
                s0 = s0.add(p0);
                s2 = s2.add(p2);
            }
        } else {
            for j in 0..half {
                let a0 = a[2 * j];
                let a1 = a[2 * j + 1];
                let b0 = b[2 * j];
                let b1 = b[2 * j + 1];
                s0 = s0.add(a0.mul(b0));
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                s2 = s2.add(a2.mul(b2));
            }
        }
        s0.absorb_into(label, tr);
        s2.absorb_into(label, tr);
        let ri = challenge_q32_ext4(tr, label);
        rounds.push(SumcheckRoundDeg2Q32 { g0: s0, g2: s2 });
        rs.push(ri);

        for j in 0..half {
            let a0 = a[2 * j];
            let a1 = a[2 * j + 1];
            a[j] = a0.add(ri.mul(a1.sub(a0)));
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            b[j] = b0.add(ri.mul(b1.sub(b0)));
        }
        cur = half;
    }

    a[0].absorb_into(label, tr);
    (
        SumcheckProofDeg2Q32 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        rs,
    )
}

pub fn verify_deg2_q32(
    claim: Q32Ext4,
    mu: usize,
    proof: &SumcheckProofDeg2Q32,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Q32Ext4>, Q32Ext4, Q32Ext4), &'static str> {
    if proof.rounds.len() != mu {
        return Err("q32 sumcheck: round count mismatch");
    }
    let is_canon = |e: Q32Ext4| e.c.iter().all(|&x| x < Q32_P);
    if !is_canon(proof.final_a) || !is_canon(proof.final_b) {
        return Err("q32 sumcheck: non-canonical final element");
    }
    let inv2 = q32_inv(2);
    let mut cur = claim;
    let mut rs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        let g0 = rd.g0;
        let g2 = rd.g2;
        if !is_canon(g0) || !is_canon(g2) {
            return Err("q32 sumcheck: non-canonical round element");
        }
        let g1 = cur.sub(g0);
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q32_ext4(tr, label);
        rs.push(r);

        let c2 = g0.add(g2).sub(g1.add(g1)).scale(inv2);
        let c1 = g1.sub(g0).sub(c2);
        cur = g0.add(r.mul(c1.add(r.mul(c2))));
    }
    if proof.final_b == Q32Ext4::ZERO {
        return Err("q32 sumcheck: degenerate zero final_b");
    }
    if proof.final_a.mul(proof.final_b) != cur {
        return Err("q32 sumcheck: final product mismatch");
    }
    proof.final_a.absorb_into(label, tr);
    Ok((rs, proof.final_a, proof.final_b))
}

