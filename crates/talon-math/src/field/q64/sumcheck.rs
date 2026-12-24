//! Multilinear `eq` tables and degree-2 sumcheck over $\F_{q^2}$.

use super::arith::*;
use crate::transcript::Transcript;

// =============================================================================
// 6. Multilinear `eq` & Degree-2 Sumcheck over `F_{q^2}`
// =============================================================================

pub fn build_eq_table_q64_lsb(r: &[Q64Ext]) -> Vec<Q64Ext> {
    let mut tbl = vec![Q64Ext::ONE];
    for &ri in r {
        let one_minus = Q64Ext::ONE.sub(ri);
        let prev_len = tbl.len();
        tbl.resize(prev_len * 2, Q64Ext::ZERO);
        for j in 0..prev_len {
            let v = tbl[j];
            tbl[j] = v.mul(one_minus);
            tbl[j + prev_len] = v.mul(ri);
        }
    }
    tbl
}

pub fn eval_eq_q64_lsb(r: &[Q64Ext], x: &[Q64Ext]) -> Q64Ext {
    assert_eq!(r.len(), x.len());
    let mut acc = Q64Ext::ONE;
    for i in 0..r.len() {
        let t1 = r[i].mul(x[i]);
        let t0 = Q64Ext::ONE.sub(r[i]).mul(Q64Ext::ONE.sub(x[i]));
        acc = acc.mul(t1.add(t0));
    }
    acc
}

fn eval_mle_small_q64_lsb<T: Copy + Sync>(
    w: &[T],
    r: &[Q64Ext],
    to_i64: impl Fn(T) -> i64 + Sync,
) -> Q64Ext {
    assert_eq!(w.len(), 1usize << r.len());
    if r.len() <= 14 {
        let eq = build_eq_table_q64_lsb(r);
        let mut acc = Q64ExtAcc::ZERO;
        for (i, &val) in w.iter().enumerate() {
            let v = to_i64(val);
            if v != 0 {
                acc.add_scaled_i64(eq[i], v);
            }
        }
        return acc.finalize();
    }
    let lo_vars = r.len() / 2;
    let lo_len = 1usize << lo_vars;
    let eq_lo = build_eq_table_q64_lsb(&r[..lo_vars]);
    let eq_hi = build_eq_table_q64_lsb(&r[lo_vars..]);
    let partials: Vec<Q64Ext> = crate::config::par_map_range(eq_hi.len(), |hi| {
        let row = &w[hi * lo_len..(hi + 1) * lo_len];
        let mut acc = Q64ExtAcc::ZERO;
        for (lo, &val) in row.iter().enumerate() {
            let v = to_i64(val);
            if v != 0 {
                acc.add_scaled_i64(eq_lo[lo], v);
            }
        }
        acc.finalize().mul(eq_hi[hi])
    });
    let mut tot = Q64Ext::ZERO;
    for p in partials {
        tot = tot.add(p);
    }
    tot
}

/// Evaluate the MLE of a small-integer vector `w` at LSB-first point `r` over `F_{q^2}`
/// using a factored `O(sqrt(N))`-memory split (`eq(r_lo) x eq(r_hi)`).
pub fn eval_mle_i64_q64_lsb(w: &[i64], r: &[Q64Ext]) -> Q64Ext {
    eval_mle_small_q64_lsb(w, r, |v| v)
}

/// Evaluate the MLE of a signed 32-bit vector `w` at LSB-first point `r` over `F_{q^2}`
/// using a factored `O(sqrt(N))`-memory split.
pub fn eval_mle_i32_q64_lsb(w: &[i32], r: &[Q64Ext]) -> Q64Ext {
    eval_mle_small_q64_lsb(w, r, |v| v as i64)
}

/// Evaluate the MLE of a signed 8-bit vector `w` at LSB-first point `r` over `F_{q^2}`
/// using a factored `O(sqrt(N))`-memory split.
pub fn eval_mle_i8_q64_lsb(w: &[i8], r: &[Q64Ext]) -> Q64Ext {
    eval_mle_small_q64_lsb(w, r, |v| v as i64)
}

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg2Q64 {
    pub g0: Q64Ext,
    pub g2: Q64Ext,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg2Q64 {
    pub rounds: Vec<SumcheckRoundDeg2Q64>,
    pub final_a: Q64Ext,
    pub final_b: Q64Ext,
}

impl SumcheckProofDeg2Q64 {
    pub fn wire_bytes(&self) -> usize {
        1 + (self.rounds.len() * 2 + 2) * Q64Ext::WIRE_BYTES
    }

    pub fn write_to(&self, w: &mut crate::wire::ByteWriter) {
        w.write_u8(self.rounds.len() as u8);
        for rd in &self.rounds {
            rd.g0.write_to(w);
            rd.g2.write_to(w);
        }
        self.final_a.write_to(w);
        self.final_b.write_to(w);
    }

    pub fn read_from(
        r: &mut crate::wire::ByteReader<'_>,
        expected_rounds: usize,
    ) -> Result<Self, crate::error::WireError> {
        let n_rounds = r.read_u8()? as usize;
        if n_rounds != expected_rounds {
            return Err(crate::error::WireError::LengthMismatch {
                expected: expected_rounds,
                got: n_rounds,
            });
        }
        let mut rounds = Vec::with_capacity(n_rounds);
        for _ in 0..n_rounds {
            let g0 = Q64Ext::read_from(r)?;
            let g2 = Q64Ext::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        }
        let final_a = Q64Ext::read_from(r)?;
        let final_b = Q64Ext::read_from(r)?;
        Ok(Self {
            rounds,
            final_a,
            final_b,
        })
    }
}

impl Q64Ext {
    #[inline]
    pub fn write_to(&self, w: &mut crate::wire::ByteWriter) {
        w.write_u64(self.c0);
        w.write_u64(self.c1);
    }

    #[inline]
    pub fn read_from(r: &mut crate::wire::ByteReader<'_>) -> Result<Self, crate::error::WireError> {
        let c0 = r.read_u64()?;
        let c1 = r.read_u64()?;
        if c0 >= Q64_P || c1 >= Q64_P {
            return Err(crate::error::WireError::NonCanonicalFieldElement);
        }
        Ok(Self { c0, c1 })
    }
}

#[inline]
fn q64_num_threads() -> usize {
    crate::config::num_threads()
}

/// Prove `sum_{x in {0,1}^mu} a(x) * b(x) = claim` in LSB-first order over `F_{q^2}`,
/// where `a` starts as small `i64` values (round 0 uses pure integer-scaled additions;
/// rounds with `half >= 16384` run in parallel across threads!).
pub fn prove_deg2_q64_small(
    a_small: &[i64],
    mut b: Vec<Q64Ext>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q64, Vec<Q64Ext>) {
    let n = a_small.len();
    assert!(n.is_power_of_two() && b.len() == n);
    let mu = n.trailing_zeros() as usize;
    let nt = q64_num_threads();
    let mut rounds = Vec::with_capacity(mu);
    let mut chs = Vec::with_capacity(mu);

    // Round 0: integer-scaled `a_small` (AVX-512 8-wide on Zen 4/5, scalar fallback otherwise!)
    let half0 = n / 2;
    let use_avx = crate::arch::avx512::has_avx512_q64();
    let eval_r0 = |start: usize, end: usize, b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            return unsafe {
                crate::arch::avx512::x86::sumcheck_round0_eval_avx512(a_small, b_ref, start, end)
            };
        }
        let _ = use_avx;
        let mut g0_acc = Q64ExtAcc::ZERO;
        let mut g2_acc = Q64ExtAcc::ZERO;
        for i in start..end {
            let a0 = a_small[2 * i];
            let a1 = a_small[2 * i + 1];
            let b0 = b_ref[2 * i];
            let b1 = b_ref[2 * i + 1];
            if a0 != 0 {
                g0_acc.add_scaled_i64(b0, a0);
            }
            let a2 = 2 * a1 - a0;
            if a2 != 0 {
                let b2 = b1.add(b1).sub(b0);
                g2_acc.add_scaled_i64(b2, a2);
            }
        }
        (g0_acc.finalize(), g2_acc.finalize())
    };
    let (g0, g2) = if nt > 1 && half0 >= 4096 {
        let n_chunks = (nt * 2).min(half0 / 1024).max(1);
        let chunk = half0.div_ceil(n_chunks);
        let b_ref = &b;
        let partials = crate::config::par_map_range(n_chunks, |t| {
            let start = t * chunk;
            if start >= half0 {
                return (Q64Ext::ZERO, Q64Ext::ZERO);
            }
            let end = (start + chunk).min(half0);
            eval_r0(start, end, b_ref)
        });
        let mut s0 = Q64Ext::ZERO;
        let mut s2 = Q64Ext::ZERO;
        for (p0, p2) in partials {
            s0 = s0.add(p0);
            s2 = s2.add(p2);
        }
        (s0, s2)
    } else {
        eval_r0(0, half0, &b)
    };
    g0.absorb_into(label, tr);
    g2.absorb_into(label, tr);
    let r0 = challenge_q64_ext(tr, label);
    rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
    chs.push(r0);

    let fold_r0 = |base: usize, a_ch: &mut [Q64Ext], b_ch: &mut [Q64Ext], b_ref: &[Q64Ext]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx {
            unsafe {
                crate::arch::avx512::x86::sumcheck_round0_fold_avx512(
                    a_small, b_ref, a_ch, b_ch, base, r0,
                );
            }
            return;
        }
        for off in 0..a_ch.len() {
            let i = base + off;
            let a0 = a_small[2 * i];
            let a1 = a_small[2 * i + 1];
            a_ch[off] = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            let b0 = b_ref[2 * i];
            let b1 = b_ref[2 * i + 1];
            b_ch[off] = b0.add(r0.mul(b1.sub(b0)));
        }
    };
    let mut a = vec![Q64Ext::ZERO; half0];
    let mut next_b = vec![Q64Ext::ZERO; half0];
    if nt > 1 && half0 >= 4096 {
        use rayon::prelude::*;
        let n_chunks = (nt * 2).min(half0 / 1024).max(1);
        let chunk = half0.div_ceil(n_chunks);
        let b_ref = &b;
        a.par_chunks_mut(chunk)
            .zip(next_b.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(t, (a_ch, b_ch))| fold_r0(t * chunk, a_ch, b_ch, b_ref));
    } else {
        fold_r0(0, &mut a, &mut next_b, &b);
    }
    b = next_b;

    let mut na_buf: Vec<Q64Ext> = Vec::new();
    let mut nb_buf: Vec<Q64Ext> = Vec::new();
    for _rd in 1..mu {
        let half = a.len() / 2;
        let eval_rk =
            |start: usize, end: usize, a_ref: &[Q64Ext], b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
                #[cfg(target_arch = "x86_64")]
                if use_avx {
                    return unsafe {
                        crate::arch::avx512::x86::sumcheck_roundk_eval_avx512(
                            a_ref, b_ref, start, end,
                        )
                    };
                }
                let mut g0_acc = Q64ExtAcc::ZERO;
                let mut g2_acc = Q64ExtAcc::ZERO;
                for i in start..end {
                    let a0 = a_ref[2 * i];
                    let a1 = a_ref[2 * i + 1];
                    let b0 = b_ref[2 * i];
                    let b1 = b_ref[2 * i + 1];
                    g0_acc.add_mul(a0, b0);
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    g2_acc.add_mul(a2, b2);
                }
                (g0_acc.finalize(), g2_acc.finalize())
            };
        let (g0, g2) = if nt > 1 && half >= 4096 {
            let n_chunks = (nt * 2).min(half / 1024).max(1);
            let chunk = half.div_ceil(n_chunks);
            let a_ref = &a;
            let b_ref = &b;
            let partials = crate::config::par_map_range(n_chunks, |t| {
                let start = t * chunk;
                if start >= half {
                    return (Q64Ext::ZERO, Q64Ext::ZERO);
                }
                let end = (start + chunk).min(half);
                eval_rk(start, end, a_ref, b_ref)
            });
            let mut s0 = Q64Ext::ZERO;
            let mut s2 = Q64Ext::ZERO;
            for (p0, p2) in partials {
                s0 = s0.add(p0);
                s2 = s2.add(p2);
            }
            (s0, s2)
        } else {
            eval_rk(0, half, &a, &b)
        };
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        chs.push(r);

        let fold_rk = |base: usize,
                       a_ch: &mut [Q64Ext],
                       b_ch: &mut [Q64Ext],
                       a_ref: &[Q64Ext],
                       b_ref: &[Q64Ext]| {
            #[cfg(target_arch = "x86_64")]
            if use_avx {
                unsafe {
                    crate::arch::avx512::x86::sumcheck_roundk_fold_avx512(
                        a_ref, b_ref, a_ch, b_ch, base, r,
                    );
                }
                return;
            }
            for off in 0..a_ch.len() {
                let i = base + off;
                let a0 = a_ref[2 * i];
                let a1 = a_ref[2 * i + 1];
                a_ch[off] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b_ref[2 * i];
                let b1 = b_ref[2 * i + 1];
                b_ch[off] = b0.add(r.mul(b1.sub(b0)));
            }
        };
        if nt > 1 && half >= 4096 {
            use rayon::prelude::*;
            let n_chunks = (nt * 2).min(half / 1024).max(1);
            let chunk = half.div_ceil(n_chunks);
            na_buf.resize(half, Q64Ext::ZERO);
            nb_buf.resize(half, Q64Ext::ZERO);
            let a_ref = &a;
            let b_ref = &b;
            na_buf
                .par_chunks_mut(chunk)
                .zip(nb_buf.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(t, (a_ch, b_ch))| fold_rk(t * chunk, a_ch, b_ch, a_ref, b_ref));
            std::mem::swap(&mut a, &mut na_buf);
            std::mem::swap(&mut b, &mut nb_buf);
        } else if use_avx && half >= 16 {
            na_buf.resize(half, Q64Ext::ZERO);
            nb_buf.resize(half, Q64Ext::ZERO);
            fold_rk(0, &mut na_buf, &mut nb_buf, &a, &b);
            std::mem::swap(&mut a, &mut na_buf);
            std::mem::swap(&mut b, &mut nb_buf);
        } else {
            for i in 0..half {
                let a0 = a[2 * i];
                let a1 = a[2 * i + 1];
                a[i] = a0.add(r.mul(a1.sub(a0)));
                let b0 = b[2 * i];
                let b1 = b[2 * i + 1];
                b[i] = b0.add(r.mul(b1.sub(b0)));
            }
            a.truncate(half);
            b.truncate(half);
        }
    }

    a[0].absorb_into(label, tr);
    (
        SumcheckProofDeg2Q64 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        chs,
    )
}

/// Verify a degree-2 sumcheck proof over `F_{q^2}`. Returns `(challenges, final_a, final_b)`.
pub fn verify_deg2_q64(
    claim: Q64Ext,
    mu: usize,
    proof: &SumcheckProofDeg2Q64,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Q64Ext>, Q64Ext, Q64Ext), &'static str> {
    if proof.rounds.len() != mu {
        return Err("q64 deg2 sumcheck round count mismatch");
    }
    let is_canon = |e: Q64Ext| e.c0 < Q64_P && e.c1 < Q64_P;
    if !is_canon(proof.final_a) || !is_canon(proof.final_b) {
        return Err("q64 deg2 sumcheck: non-canonical final element");
    }
    let inv2 = Q64Ext::from_base(q_inv(2));
    let mut cur = claim;
    let mut chs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        if !is_canon(rd.g0) || !is_canon(rd.g2) {
            return Err("q64 deg2 sumcheck: non-canonical round element");
        }
        rd.g0.absorb_into(label, tr);
        rd.g2.absorb_into(label, tr);
        let r = challenge_q64_ext(tr, label);
        chs.push(r);

        let g0 = rd.g0;
        let g1 = cur.sub(g0);
        let g2 = rd.g2;
        // Quadratic Lagrange interpolation at r from (0, g0), (1, g1), (2, g2):
        // g(r) = g0 + r * (g1 - g0) + r*(r - 1)/2 * (g2 - 2*g1 + g0)
        let d1 = g1.sub(g0);
        let d2 = g2.sub(g1.add(g1)).add(g0);
        let quad = r.mul(r.sub(Q64Ext::ONE)).mul(inv2).mul(d2);
        cur = g0.add(r.mul(d1)).add(quad);
    }
    if proof.final_b == Q64Ext::ZERO {
        return Err("q64 deg2 sumcheck: degenerate zero final_b");
    }
    if cur != proof.final_a.mul(proof.final_b) {
        return Err("q64 deg2 sumcheck terminal check failed");
    }
    proof.final_a.absorb_into(label, tr);
    Ok((chs, proof.final_a, proof.final_b))
}
