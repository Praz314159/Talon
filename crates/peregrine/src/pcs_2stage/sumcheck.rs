#![allow(dead_code)]
//! Degree-2 sumcheck prover and verifier over `Gl2`.

use talon_math::field::goldilocks::{
    gl_add, gl_from_i64, gl_inv, Gl2, Gl2Acc,
};
use talon_math::transcript::Transcript;


// =============================================================================
// Goldilocks `Gl2` Degree-2 Linear Sumcheck (Bridge Between Stages!)
// =============================================================================

#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg2Gl2 {
    pub g0: Gl2,
    pub g2: Gl2,
}

#[derive(Clone, Debug)]
pub struct SumcheckProofDeg2Gl2 {
    pub rounds: Vec<SumcheckRoundDeg2Gl2>,
    pub final_a: Gl2,
    pub final_b: Gl2,
}

impl SumcheckProofDeg2Gl2 {
    pub fn wire_bytes(&self) -> usize {
        self.rounds.len() * 32 + 32
    }
}

pub fn prove_deg2_gl2_small(
    mut a: Vec<Gl2>,
    b_i64: &[i64],
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Gl2, Vec<Gl2>) {
    let n = a.len();
    assert_eq!(n, b_i64.len());
    assert!(n.is_power_of_two());
    let n_vars = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch = Vec::with_capacity(n_vars);
    if n_vars == 0 {
        return (
            SumcheckProofDeg2Gl2 {
                rounds,
                final_a: a[0],
                final_b: Gl2::from_i64(b_i64[0]),
            },
            ch,
        );
    }

    let half0 = n / 2;
    let (g0, g2) = if half0 >= 4096 {
        let nt = talon_math::config::num_threads()
            .min(half0 / 2048)
            .max(1);
        let chunk = half0.div_ceil(nt);
        let mut partials = vec![(Gl2Acc::ZERO, Gl2Acc::ZERO); nt];
        let a_ref = &a;
        talon_math::config::par_scope(|s| {
            for (tid, slot) in partials.iter_mut().enumerate() {
                let start = tid * chunk;
                let end = (start + chunk).min(half0);
                if start >= end {
                    continue;
                }
                s.spawn(move || {
                    let mut p0 = Gl2Acc::ZERO;
                    let mut p2 = Gl2Acc::ZERO;
                    for i in start..end {
                        let a0 = a_ref[2 * i];
                        let a1 = a_ref[2 * i + 1];
                        let b0 = b_i64[2 * i];
                        let b1 = b_i64[2 * i + 1];
                        if b0 != 0 {
                            p0.add_scaled_i64(a0, b0);
                        }
                        let b2 = 2 * b1 - b0;
                        if b2 != 0 {
                            let a2 = a1.add(a1).sub(a0);
                            p2.add_scaled_i64(a2, b2);
                        }
                    }
                    *slot = (p0, p2);
                });
            }
        });
        let mut t0 = Gl2Acc::ZERO;
        let mut t2 = Gl2Acc::ZERO;
        for (p0, p2) in &partials {
            t0.add_acc(p0);
            t2.add_acc(p2);
        }
        (t0.finalize(), t2.finalize())
    } else {
        let mut p0 = Gl2Acc::ZERO;
        let mut p2 = Gl2Acc::ZERO;
        for i in 0..half0 {
            let a0 = a[2 * i];
            let a1 = a[2 * i + 1];
            let b0 = b_i64[2 * i];
            let b1 = b_i64[2 * i + 1];
            if b0 != 0 {
                p0.add_scaled_i64(a0, b0);
            }
            let b2 = 2 * b1 - b0;
            if b2 != 0 {
                let a2 = a1.add(a1).sub(a0);
                p2.add_scaled_i64(a2, b2);
            }
        }
        (p0.finalize(), p2.finalize())
    };
    tr.absorb_gl2(label, &g0);
    tr.absorb_gl2(label, &g2);
    let r0 = tr.challenge_gl2(label);
    rounds.push(SumcheckRoundDeg2Gl2 { g0, g2 });
    ch.push(r0);

    let mut a_next = vec![Gl2::ZERO; half0];
    let mut b = vec![Gl2::ZERO; half0];
    if half0 >= 2048 && talon_math::config::num_threads() > 1 {
        let nt = talon_math::config::num_threads().min(half0 / 1024).max(1);
        let chunk = half0.div_ceil(nt);
        let a_ref = &a;
        talon_math::config::par_scope(|s| {
            for (tid, (a_dst, b_dst)) in a_next
                .chunks_mut(chunk)
                .zip(b.chunks_mut(chunk))
                .enumerate()
            {
                let start = tid * chunk;
                s.spawn(move || {
                    #[cfg(target_arch = "x86_64")]
                    let folded_a = if talon_math::arch::avx512::has_avx512_q64() {
                        unsafe {
                            talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                a_ref, a_dst, start, r0,
                            );
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let folded_a = false;
                    for loc in 0..a_dst.len() {
                        let i = start + loc;
                        if !folded_a {
                            let a0 = a_ref[2 * i];
                            let a1 = a_ref[2 * i + 1];
                            a_dst[loc] = a0.add(r0.mul(a1.sub(a0)));
                        }
                        let b0 = b_i64[2 * i];
                        let b1 = b_i64[2 * i + 1];
                        let diff = b1 - b0;
                        let mut res = if diff == 0 { Gl2::ZERO } else { r0.scale_i64(diff) };
                        if b0 != 0 {
                            res.c0 = gl_add(res.c0, gl_from_i64(b0));
                        }
                        b_dst[loc] = res;
                    }
                });
            }
        });
    } else {
        for i in 0..half0 {
            let a0 = a[2 * i];
            let a1 = a[2 * i + 1];
            a_next[i] = a0.add(r0.mul(a1.sub(a0)));
            let b0 = b_i64[2 * i];
            let b1 = b_i64[2 * i + 1];
            let diff = b1 - b0;
            let mut res = if diff == 0 { Gl2::ZERO } else { r0.scale_i64(diff) };
            if b0 != 0 {
                res.c0 = gl_add(res.c0, gl_from_i64(b0));
            }
            b[i] = res;
        }
    }
    a = a_next;

    for _ in 1..n_vars {
        let half = a.len() / 2;
        let nt_rd = if half >= 2048 {
            talon_math::config::num_threads().min(half / 1024).max(1)
        } else {
            1
        };
        let (g0, g2) = if nt_rd > 1 {
            let chunk = half.div_ceil(nt_rd);
            let a_ref = &a;
            let b_ref = &b;
            let partials: Vec<(Gl2, Gl2)> = talon_math::config::par_map_range(nt_rd, |tid| {
                let start = tid * chunk;
                let end = (start + chunk).min(half);
                if start >= end {
                    return (Gl2::ZERO, Gl2::ZERO);
                }
                #[cfg(target_arch = "x86_64")]
                if talon_math::arch::avx512::has_avx512_q64() {
                    return unsafe {
                        talon_math::arch::avx512::x86::gl2_sc_roundk_eval_avx512(
                            a_ref, b_ref, start, end,
                        )
                    };
                }
                let mut p0 = Gl2Acc::ZERO;
                let mut p2 = Gl2Acc::ZERO;
                for i in start..end {
                    let a0 = a_ref[2 * i];
                    let a1 = a_ref[2 * i + 1];
                    let b0 = b_ref[2 * i];
                    let b1 = b_ref[2 * i + 1];
                    p0.add_assign(a0.mul(b0));
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    p2.add_assign(a2.mul(b2));
                }
                (p0.finalize(), p2.finalize())
            });
            let mut t0 = Gl2::ZERO;
            let mut t2 = Gl2::ZERO;
            for (p0, p2) in partials {
                t0 = t0.add(p0);
                t2 = t2.add(p2);
            }
            (t0, t2)
        } else {
            #[cfg(target_arch = "x86_64")]
            let res_avx = if half >= 16 && talon_math::arch::avx512::has_avx512_q64() {
                Some(unsafe {
                    talon_math::arch::avx512::x86::gl2_sc_roundk_eval_avx512(&a, &b, 0, half)
                })
            } else {
                None
            };
            #[cfg(not(target_arch = "x86_64"))]
            let res_avx: Option<(Gl2, Gl2)> = None;
            if let Some(res) = res_avx {
                res
            } else {
                let mut p0 = Gl2Acc::ZERO;
                let mut p2 = Gl2Acc::ZERO;
                for i in 0..half {
                    let a0 = a[2 * i];
                    let a1 = a[2 * i + 1];
                    let b0 = b[2 * i];
                    let b1 = b[2 * i + 1];
                    p0.add_assign(a0.mul(b0));
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    p2.add_assign(a2.mul(b2));
                }
                (p0.finalize(), p2.finalize())
            }
        };
        tr.absorb_gl2(label, &g0);
        tr.absorb_gl2(label, &g2);
        let r = tr.challenge_gl2(label);
        rounds.push(SumcheckRoundDeg2Gl2 { g0, g2 });
        ch.push(r);
        if nt_rd > 1 {
            let chunk = half.div_ceil(nt_rd);
            let mut a_new = vec![Gl2::ZERO; half];
            let mut b_new = vec![Gl2::ZERO; half];
            let a_ref = &a;
            let b_ref = &b;
            talon_math::config::par_scope(|s| {
                for (tid, (a_dst, b_dst)) in a_new
                    .chunks_mut(chunk)
                    .zip(b_new.chunks_mut(chunk))
                    .enumerate()
                {
                    let start = tid * chunk;
                    s.spawn(move || {
                        #[cfg(target_arch = "x86_64")]
                        if talon_math::arch::avx512::has_avx512_q64() {
                            unsafe {
                                talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                    a_ref, a_dst, start, r,
                                );
                                talon_math::arch::avx512::x86::gl2_sc_fold_slice_avx512(
                                    b_ref, b_dst, start, r,
                                );
                            }
                            return;
                        }
                        for loc in 0..a_dst.len() {
                            let i = start + loc;
                            let a0 = a_ref[2 * i];
                            let a1 = a_ref[2 * i + 1];
                            a_dst[loc] = a0.add(r.mul(a1.sub(a0)));
                            let b0 = b_ref[2 * i];
                            let b1 = b_ref[2 * i + 1];
                            b_dst[loc] = b0.add(r.mul(b1.sub(b0)));
                        }
                    });
                }
            });
            a = a_new;
            b = b_new;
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

    (
        SumcheckProofDeg2Gl2 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        ch,
    )
}

pub fn verify_deg2_gl2(
    claim: Gl2,
    proof: &SumcheckProofDeg2Gl2,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<Vec<Gl2>, &'static str> {
    let inv2 = Gl2::from_base(gl_inv(2));
    let two = Gl2::from_base(2);
    let mut cur = claim;
    let mut ch = Vec::with_capacity(proof.rounds.len());
    for rd in &proof.rounds {
        let g1 = cur.sub(rd.g0);
        tr.absorb_gl2(label, &rd.g0);
        tr.absorb_gl2(label, &rd.g2);
        let r = tr.challenge_gl2(label);
        let r0 = r;
        let r1 = r.sub(Gl2::ONE);
        let r2 = r.sub(two);
        let l0 = r1.mul(r2).mul(inv2);
        let l1 = r0.mul(r2).neg();
        let l2 = r0.mul(r1).mul(inv2);
        cur = rd.g0.mul(l0).add(g1.mul(l1)).add(rd.g2.mul(l2));
        ch.push(r);
    }
    if cur != proof.final_a.mul(proof.final_b) {
        return Err("kestrel bridge sumcheck terminal mismatch");
    }
    Ok(ch)
}

