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
}

impl SumcheckProofDeg2Q64 {
    pub fn wire_bytes(&self) -> usize {
        (self.rounds.len() * 2 + 1) * Q64Ext::WIRE_BYTES
    }

    pub fn write_to(&self, w: &mut crate::wire::ByteWriter) {
        for rd in &self.rounds {
            rd.g0.write_to(w);
            rd.g2.write_to(w);
        }
        self.final_a.write_to(w);
    }

    pub fn read_from(
        r: &mut crate::wire::ByteReader<'_>,
        expected_rounds: usize,
    ) -> Result<Self, crate::error::WireError> {
        let mut rounds = Vec::with_capacity(expected_rounds);
        for _ in 0..expected_rounds {
            let g0 = Q64Ext::read_from(r)?;
            let g2 = Q64Ext::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        }
        let final_a = Q64Ext::read_from(r)?;
        Ok(Self { rounds, final_a })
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

/// Borrowed small-integer witness slice for degree-2 sumcheck Round 0 (supports compact `i8`/`i16`,
/// general `i64`, and zero-copy two-segment split views without widening or copying!).
#[derive(Clone, Copy)]
pub enum SmallSumcheckSlice<'a> {
    I8(&'a [i8]),
    I16(&'a [i16]),
    I64(&'a [i64]),
    /// Disjoint two-segment view (`left` at `[0..left.len())`, `right` at
    /// `[right_offset..right_offset+right.len())`, with even `right_offset >= left.len()`;
    /// entries in the gap and tail are structurally zero!).
    SplitI8I16 {
        left: &'a [i8],
        right: &'a [i16],
        right_offset: usize,
    },
    SplitI8I64 {
        left: &'a [i8],
        right: &'a [i64],
        right_offset: usize,
    },
}

impl<'a> SmallSumcheckSlice<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        match *self {
            Self::I8(s) => s.len(),
            Self::I16(s) => s.len(),
            Self::I64(s) => s.len(),
            Self::SplitI8I16 {
                right,
                right_offset,
                ..
            } => right_offset + right.len(),
            Self::SplitI8I64 {
                right,
                right_offset,
                ..
            } => right_offset + right.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline(always)]
    fn get_i64(&self, idx: usize) -> i64 {
        match *self {
            Self::I8(s) => s.get(idx).copied().unwrap_or(0) as i64,
            Self::I16(s) => s.get(idx).copied().unwrap_or(0) as i64,
            Self::I64(s) => s.get(idx).copied().unwrap_or(0),
            Self::SplitI8I16 {
                left,
                right,
                right_offset,
            } => {
                if idx < left.len() {
                    left[idx] as i64
                } else if idx >= right_offset && idx - right_offset < right.len() {
                    right[idx - right_offset] as i64
                } else {
                    0
                }
            }
            Self::SplitI8I64 {
                left,
                right,
                right_offset,
            } => {
                if idx < left.len() {
                    left[idx] as i64
                } else if idx >= right_offset && idx - right_offset < right.len() {
                    right[idx - right_offset]
                } else {
                    0
                }
            }
        }
    }
}

/// Zero-extra-RAM parallel in-place fold of `v[0..len]` (`half = len.div_ceil(2)`):
/// `v[i] = v[2*i] + r * (v[2*i+1] - v[2*i])` (with implicit trailing zero when `len` is odd),
/// using a safe reverse-doubling wavefront via `split_at_mut` (zero heap allocation, >99.9% parallel!).
fn fold_q64_vec_in_place(v: &mut Vec<Q64Ext>, r: Q64Ext, nt: usize, use_avx: bool) {
    let len = v.len();
    if len == 0 {
        return;
    }
    let half = len.div_ceil(2);
    let fold_chunk = |src: &[Q64Ext], dst: &mut [Q64Ext]| {
        #[cfg(target_arch = "x86_64")]
        if use_avx && dst.len() >= 8 {
            unsafe {
                crate::arch::avx512::x86::sumcheck_fold_q64_slice_avx512(src, dst, r);
            }
            return;
        }
        let _ = use_avx;
        let full = (src.len() / 2).min(dst.len());
        for off in 0..full {
            let x0 = src[2 * off];
            let x1 = src[2 * off + 1];
            dst[off] = x0.add(r.mul(x1.sub(x0)));
        }
        for (off, slot) in dst.iter_mut().enumerate().skip(full) {
            let x0 = if 2 * off < src.len() {
                src[2 * off]
            } else {
                Q64Ext::ZERO
            };
            let x1 = if 2 * off + 1 < src.len() {
                src[2 * off + 1]
            } else {
                Q64Ext::ZERO
            };
            *slot = x0.add(r.mul(x1.sub(x0)));
        }
    };

    if nt <= 1 || half < 8192 {
        for i in 0..half {
            let x0 = v[2 * i];
            let x1 = if 2 * i + 1 < len {
                v[2 * i + 1]
            } else {
                Q64Ext::ZERO
            };
            v[i] = x0.add(r.mul(x1.sub(x0)));
        }
        v.truncate(half);
        return;
    }

    // Wavefront seed: fold [0..s0) serially so [s0..2*s0) is consumed and free.
    let s0 = 2048usize.min(half);
    for i in 0..s0 {
        let x0 = v[2 * i];
        let x1 = if 2 * i + 1 < len {
            v[2 * i + 1]
        } else {
            Q64Ext::ZERO
        };
        v[i] = x0.add(r.mul(x1.sub(x0)));
    }
    let mut lo = s0;
    while lo < half {
        let hi = (lo * 2).min(half);
        let band_len = hi - lo;
        let split_at = 2 * lo;
        let (left, right) = v.split_at_mut(split_at);
        let dst_band = &mut left[lo..hi];
        if band_len >= 4096 {
            let n_chunks = (nt * 2).min(band_len / 1024).max(1);
            let chunk = band_len.div_ceil(n_chunks);
            crate::config::par_for_chunks_mut(dst_band, chunk, |cid, d_ch| {
                let s_lo = cid * chunk * 2;
                let s_hi = (s_lo + d_ch.len() * 2).min(right.len());
                fold_chunk(&right[s_lo..s_hi], d_ch);
            });
        } else {
            fold_chunk(right, dst_band);
        }
        lo = hi;
    }
    v.truncate(half);
}

/// Active-prefix, zero-extra-RAM degree-2 sumcheck prover over `F_{q^2}` (`2^mu` hypercube):
/// - `a_small` has length `<= 2^mu` (entries `>= a_small.len()` are structurally zero);
/// - `b` has length `<= 2^mu` with `b.len() >= a_small.len()` (entries `>= b.len()` are zero);
/// - Skips all zero-tail pairs in every round, folds `b` in-place via reverse-doubling wavefront
///   before allocating `a`, and folds both `a` and `b` in-place on all subsequent rounds!
/// - Output `(proof, challenges)` is 100% bit-for-bit identical to running over full `2^mu` vectors!
pub fn prove_deg2_q64_small_active(
    a_small: SmallSumcheckSlice<'_>,
    mut b: Vec<Q64Ext>,
    mu: usize,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q64, Vec<Q64Ext>) {
    let full_n = 1usize << mu;
    assert!(mu >= 1 && a_small.len() <= full_n && b.len() <= full_n);
    let nt = q64_num_threads();
    let use_avx = crate::arch::avx512::has_avx512_q64();
    #[cfg(target_arch = "x86_64")]
    let use_ifma = crate::arch::avx512::has_avx512_ifma();
    let mut rounds = Vec::with_capacity(mu);
    let mut chs = Vec::with_capacity(mu);

    // Round 0: only active pairs where `a[2*i]` or `a[2*i+1]` can be non-zero!
    // For split views, skip BOTH the zero gap `[left.len()..right_offset)` AND the zero tail!
    let a_pairs0 = a_small.len().div_ceil(2);
    let eval_contiguous = |seg: SmallSumcheckSlice<'_>, b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
        let pairs = seg.len().div_ceil(2);
        if pairs == 0 || b_ref.is_empty() {
            return (Q64Ext::ZERO, Q64Ext::ZERO);
        }
        let eval_range = |start: usize, end: usize| -> (Q64Ext, Q64Ext) {
            #[cfg(target_arch = "x86_64")]
            match seg {
                SmallSumcheckSlice::I8(s8) if use_ifma => {
                    return unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_eval_i8_ifma_avx512(
                            s8, b_ref, start, end,
                        )
                    };
                }
                SmallSumcheckSlice::I16(s16) if use_ifma => {
                    return unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_eval_i16_ifma_avx512(
                            s16, b_ref, start, end,
                        )
                    };
                }
                SmallSumcheckSlice::I64(s64)
                    if use_avx && 2 * end <= s64.len().min(b_ref.len()) =>
                {
                    return unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_eval_avx512(
                            s64, b_ref, start, end,
                        )
                    };
                }
                _ => {}
            }
            let mut g0_acc = Q64ExtAcc::ZERO;
            let mut g2_acc = Q64ExtAcc::ZERO;
            for i in start..end {
                let a0 = seg.get_i64(2 * i);
                let a1 = seg.get_i64(2 * i + 1);
                let b0 = if 2 * i < b_ref.len() {
                    b_ref[2 * i]
                } else {
                    Q64Ext::ZERO
                };
                let b1 = if 2 * i + 1 < b_ref.len() {
                    b_ref[2 * i + 1]
                } else {
                    Q64Ext::ZERO
                };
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
        if nt > 1 && pairs >= 4096 {
            let n_chunks = (nt * 2).min(pairs / 1024).max(1);
            let chunk = pairs.div_ceil(n_chunks);
            let partials = crate::config::par_map_range(n_chunks, |t| {
                let start = t * chunk;
                if start >= pairs {
                    return (Q64Ext::ZERO, Q64Ext::ZERO);
                }
                let end = (start + chunk).min(pairs);
                eval_range(start, end)
            });
            let mut s0 = Q64Ext::ZERO;
            let mut s2 = Q64Ext::ZERO;
            for (p0, p2) in partials {
                s0 = s0.add(p0);
                s2 = s2.add(p2);
            }
            (s0, s2)
        } else {
            eval_range(0, pairs)
        }
    };

    let (g0, g2) = match a_small {
        SmallSumcheckSlice::SplitI8I16 {
            left,
            right,
            right_offset,
        } => {
            assert!(
                right_offset.is_multiple_of(2) && left.len() <= right_offset,
                "SplitI8I16 requires even right_offset >= left.len()"
            );
            let (l0, l2) = eval_contiguous(SmallSumcheckSlice::I8(left), &b);
            let b_r = if right_offset < b.len() {
                &b[right_offset..]
            } else {
                &[]
            };
            let (r0_v, r2_v) = eval_contiguous(SmallSumcheckSlice::I16(right), b_r);
            (l0.add(r0_v), l2.add(r2_v))
        }
        SmallSumcheckSlice::SplitI8I64 {
            left,
            right,
            right_offset,
        } => {
            assert!(
                right_offset.is_multiple_of(2) && left.len() <= right_offset,
                "SplitI8I64 requires even right_offset >= left.len()"
            );
            let (l0, l2) = eval_contiguous(SmallSumcheckSlice::I8(left), &b);
            let b_r = if right_offset < b.len() {
                &b[right_offset..]
            } else {
                &[]
            };
            let (r0_v, r2_v) = eval_contiguous(SmallSumcheckSlice::I64(right), b_r);
            (l0.add(r0_v), l2.add(r2_v))
        }
        other => eval_contiguous(other, &b),
    };
    g0.absorb_into(label, tr);
    g2.absorb_into(label, tr);
    let r0 = challenge_q64_ext(tr, label);
    rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
    chs.push(r0);

    // Fold `b` IN-PLACE and release the freed upper half back to the allocator BEFORE allocating `a`!
    fold_q64_vec_in_place(&mut b, r0, nt, use_avx);
    if b.capacity() > b.len() + 65_536 {
        b.shrink_to_fit();
    }

    // Allocate compact `a` (`a_pairs0` active elements only!) and fold active segments of `a_small` in parallel!
    let mut a = vec![Q64Ext::ZERO; a_pairs0.max(1)];
    let fold_a_contiguous = |seg: SmallSumcheckSlice<'_>, dst: &mut [Q64Ext]| {
        let pairs = seg.len().div_ceil(2);
        if pairs == 0 {
            return;
        }
        let fold_chunk = |base: usize, a_ch: &mut [Q64Ext]| {
            #[cfg(target_arch = "x86_64")]
            if use_avx {
                match seg {
                    SmallSumcheckSlice::I8(s8) => unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_fold_a_i8_avx512(
                            s8, a_ch, base, r0,
                        );
                        return;
                    },
                    SmallSumcheckSlice::I16(s16) => unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_fold_a_i16_avx512(
                            s16, a_ch, base, r0,
                        );
                        return;
                    },
                    SmallSumcheckSlice::I64(s64) => unsafe {
                        crate::arch::avx512::x86::sumcheck_round0_fold_a_i64_avx512(
                            s64, a_ch, base, r0,
                        );
                        return;
                    },
                    _ => {}
                }
            }
            for (off, slot) in a_ch.iter_mut().enumerate() {
                let i = base + off;
                let a0 = seg.get_i64(2 * i);
                let a1 = seg.get_i64(2 * i + 1);
                *slot = Q64Ext::from_i64(a0).add(r0.scale_i64(a1 - a0));
            }
        };
        if nt > 1 && pairs >= 4096 {
            let n_chunks = (nt * 2).min(pairs / 1024).max(1);
            let chunk = pairs.div_ceil(n_chunks);
            crate::config::par_for_chunks_mut(&mut dst[..pairs], chunk, |t, a_ch| {
                fold_chunk(t * chunk, a_ch);
            });
        } else {
            fold_chunk(0, &mut dst[..pairs]);
        }
    };
    if a_pairs0 > 0 {
        match a_small {
            SmallSumcheckSlice::SplitI8I16 {
                left,
                right,
                right_offset,
            } => {
                let l_pairs = left.len().div_ceil(2);
                let r_off = right_offset / 2;
                let r_pairs = right.len().div_ceil(2);
                fold_a_contiguous(SmallSumcheckSlice::I8(left), &mut a[..l_pairs]);
                fold_a_contiguous(
                    SmallSumcheckSlice::I16(right),
                    &mut a[r_off..r_off + r_pairs],
                );
            }
            SmallSumcheckSlice::SplitI8I64 {
                left,
                right,
                right_offset,
            } => {
                let l_pairs = left.len().div_ceil(2);
                let r_off = right_offset / 2;
                let r_pairs = right.len().div_ceil(2);
                fold_a_contiguous(SmallSumcheckSlice::I8(left), &mut a[..l_pairs]);
                fold_a_contiguous(
                    SmallSumcheckSlice::I64(right),
                    &mut a[r_off..r_off + r_pairs],
                );
            }
            other => fold_a_contiguous(other, &mut a[..a_pairs0]),
        }
    }

    for _rd in 1..mu {
        let a_pairs = a.len().div_ceil(2);
        let eval_rk =
            |start: usize, end: usize, a_ref: &[Q64Ext], b_ref: &[Q64Ext]| -> (Q64Ext, Q64Ext) {
                #[cfg(target_arch = "x86_64")]
                if use_avx && 2 * end <= a_ref.len().min(b_ref.len()) {
                    return unsafe {
                        crate::arch::avx512::x86::sumcheck_roundk_eval_avx512(
                            a_ref, b_ref, start, end,
                        )
                    };
                }
                let mut g0_acc = Q64ExtAcc::ZERO;
                let mut g2_acc = Q64ExtAcc::ZERO;
                let full_end = (a_ref.len().min(b_ref.len()) / 2).min(end);
                for i in start..full_end {
                    let a0 = a_ref[2 * i];
                    let a1 = a_ref[2 * i + 1];
                    let b0 = b_ref[2 * i];
                    let b1 = b_ref[2 * i + 1];
                    g0_acc.add_mul(a0, b0);
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    g2_acc.add_mul(a2, b2);
                }
                for i in full_end..end {
                    let a0 = if 2 * i < a_ref.len() {
                        a_ref[2 * i]
                    } else {
                        Q64Ext::ZERO
                    };
                    let a1 = if 2 * i + 1 < a_ref.len() {
                        a_ref[2 * i + 1]
                    } else {
                        Q64Ext::ZERO
                    };
                    let b0 = if 2 * i < b_ref.len() {
                        b_ref[2 * i]
                    } else {
                        Q64Ext::ZERO
                    };
                    let b1 = if 2 * i + 1 < b_ref.len() {
                        b_ref[2 * i + 1]
                    } else {
                        Q64Ext::ZERO
                    };
                    g0_acc.add_mul(a0, b0);
                    let a2 = a1.add(a1).sub(a0);
                    let b2 = b1.add(b1).sub(b0);
                    g2_acc.add_mul(a2, b2);
                }
                (g0_acc.finalize(), g2_acc.finalize())
            };
        let (g0, g2) = if nt > 1 && a_pairs >= 4096 {
            let n_chunks = (nt * 2).min(a_pairs / 1024).max(1);
            let chunk = a_pairs.div_ceil(n_chunks);
            let a_ref = &a;
            let b_ref = &b;
            let partials = crate::config::par_map_range(n_chunks, |t| {
                let start = t * chunk;
                if start >= a_pairs {
                    return (Q64Ext::ZERO, Q64Ext::ZERO);
                }
                let end = (start + chunk).min(a_pairs);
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
            eval_rk(0, a_pairs, &a, &b)
        };
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
        chs.push(r);

        // Zero-RAM in-place wavefront fold of BOTH `a` and `b`!
        fold_q64_vec_in_place(&mut a, r, nt, use_avx);
        fold_q64_vec_in_place(&mut b, r, nt, use_avx);
    }

    let final_a = a.first().copied().unwrap_or(Q64Ext::ZERO);
    final_a.absorb_into(label, tr);
    (SumcheckProofDeg2Q64 { rounds, final_a }, chs)
}

/// Prove `sum_{x in {0,1}^mu} a(x) * b(x) = claim` in LSB-first order over `F_{q^2}`,
/// where `a` starts as small `i64` values (delegates to the zero-RAM active-prefix engine).
pub fn prove_deg2_q64_small(
    a_small: &[i64],
    b: Vec<Q64Ext>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q64, Vec<Q64Ext>) {
    let n = a_small.len();
    assert!(n.is_power_of_two() && b.len() == n);
    let mu = n.trailing_zeros() as usize;
    prove_deg2_q64_small_active(SmallSumcheckSlice::I64(a_small), b, mu, tr, label)
}

/// Verify a degree-2 sumcheck proof over `F_{q^2}`.
/// Returns `(challenges, final_a, final_claim)`; the caller verifies
/// `expected_b != Q64Ext::ZERO && final_a.mul(expected_b) == final_claim`.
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
    if !is_canon(proof.final_a) {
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
    proof.final_a.absorb_into(label, tr);
    Ok((chs, proof.final_a, cur))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::FastPrng;

    #[test]
    fn test_active_inplace_sumcheck_bit_exact_odd_and_i16() {
        let mut prng = FastPrng::from_seed(&[0x9Au8; 32], 42);
        let mu = 15usize; // 32768 -> exercises multi-band wavefront (s0 = 2048 -> 4096 -> 8192 -> 16384)!
        let n = 1usize << mu;
        for &(a_len, b_len) in &[(22_528usize, 22_528usize), (21_333, 25_001), (n, n)] {
            let a_i16: Vec<i16> = (0..a_len)
                .map(|_| ((prng.next_u64() % 257) as i16) - 128)
                .collect();
            let mut a_full = vec![0i64; n];
            for i in 0..a_len {
                a_full[i] = a_i16[i] as i64;
            }
            let b_act: Vec<Q64Ext> = (0..b_len)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let mut b_full = vec![Q64Ext::ZERO; n];
            b_full[..b_len].copy_from_slice(&b_act);

            let mut claim = Q64Ext::ZERO;
            for i in 0..a_len {
                claim = claim.add(b_full[i].scale_i64(a_full[i]));
            }

            let mut tr_ref = Transcript::new(b"sc_act_test");
            let (p_ref, ch_ref) = prove_deg2_q64_small(&a_full, b_full.clone(), &mut tr_ref, b"sc");

            let mut tr_act = Transcript::new(b"sc_act_test");
            let (p_act, ch_act) = prove_deg2_q64_small_active(
                SmallSumcheckSlice::I16(&a_i16),
                b_act,
                mu,
                &mut tr_act,
                b"sc",
            );

            assert_eq!(ch_act, ch_ref, "challenges mismatch ({a_len}, {b_len})");
            assert_eq!(p_act.final_a, p_ref.final_a);
            for (r1, r2) in p_act.rounds.iter().zip(p_ref.rounds.iter()) {
                assert_eq!((r1.g0, r1.g2), (r2.g0, r2.g2));
            }
            let mut tr_v = Transcript::new(b"sc_act_test");
            let (ch_v, fa, fcl) = verify_deg2_q64(claim, mu, &p_act, &mut tr_v, b"sc").unwrap();
            assert_eq!(ch_v, ch_act);
            assert_eq!(fa, p_act.final_a);
            let eq_v = build_eq_table_q64_lsb(&ch_v);
            let mut eb = Q64Ext::ZERO;
            for i in 0..n {
                eb = eb.add(eq_v[i].mul(b_full[i]));
            }
            assert_eq!(fa.mul(eb), fcl);
        }
    }

    #[test]
    fn test_split_i8_i16_sumcheck_bit_exact() {
        let mut prng = FastPrng::from_seed(&[0x5Cu8; 32], 19);
        let mu = 15usize;
        let n = 1usize << mu;
        let left_len = 13_333usize;
        let right_offset = 18_432usize; // even, non-power-of-2 asymmetric split!
        let right_len = 9_777usize;
        let left_i8: Vec<i8> = (0..left_len)
            .map(|_| ((prng.next_u64() % 255) as i16 - 127) as i8)
            .collect();
        let right_i16: Vec<i16> = (0..right_len)
            .map(|_| ((prng.next_u64() % 16_001) as i32 - 8_000) as i16)
            .collect();
        let mut a_full = vec![0i64; n];
        for i in 0..left_len {
            a_full[i] = left_i8[i] as i64;
        }
        for i in 0..right_len {
            a_full[right_offset + i] = right_i16[i] as i64;
        }
        let b_act: Vec<Q64Ext> = (0..right_offset + right_len)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let mut b_full = vec![Q64Ext::ZERO; n];
        b_full[..b_act.len()].copy_from_slice(&b_act);
        let mut tr_ref = Transcript::new(b"split_sc");
        let (p_ref, ch_ref) = prove_deg2_q64_small(&a_full, b_full.clone(), &mut tr_ref, b"sc");

        let mut tr_sp = Transcript::new(b"split_sc");
        let (p_sp, ch_sp) = prove_deg2_q64_small_active(
            SmallSumcheckSlice::SplitI8I16 {
                left: &left_i8,
                right: &right_i16,
                right_offset,
            },
            b_act,
            mu,
            &mut tr_sp,
            b"sc",
        );
        assert_eq!(ch_sp, ch_ref);
        assert_eq!(p_sp.final_a, p_ref.final_a);
        for (r1, r2) in p_sp.rounds.iter().zip(p_ref.rounds.iter()) {
            assert_eq!((r1.g0, r1.g2), (r2.g0, r2.g2));
        }
    }
}
