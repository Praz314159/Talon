//! Uniform $\ell_2^2 \le 72$ ball-sampled 128-bit challenge set `Challenge64` ($\|c\|_{\mathrm{op}} \le 14.5$).

use super::field::*;
use crate::transcript::Transcript;

// =============================================================================
// 5. Short Ring Challenge Set C_{64} (>= 128.5 bits, ||c||_op <= 14.5, LS-invertible)
// =============================================================================

/// Short challenge polynomial in $R_{64}$ sampled uniformly from the exact $\ell_2^2 \le 72$
/// ball in $\{-2, -1, 0, 1, 2\}^{64}$ (`2^{131.60}` elements) with rejection on
/// $\|c\|_{\mathrm{op}} \le 14.5$ (`~12%` acceptance, $\ge 2^{128.5}$ uniform elements,
/// mean $\|c\|_2^2 \approx 69.1$).
///
/// Every nonzero difference $c - c'$ has $\|c - c'\|_\infty \le 4 < q_{32}^{1/8}/\sqrt{8} \approx 5.66$,
/// guaranteeing deterministic Lyubashevsky–Seiler invertibility in $R_{64}$ over both $q_{32}$ and $q_{36}$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Challenge64 {
    /// Nonzero positions and signed values `(pos in 0..64, val in {-2, -1, 1, 2})` in `terms[..n_terms]`.
    pub terms: [(u8, i8); R64_D],
    /// Number of active nonzero terms (`<= 64`).
    pub n_terms: usize,
}

fn challenge64_ball72_cdf() -> &'static [(f64, u8, u8)] {
    use std::sync::OnceLock;
    static CDF: OnceLock<Vec<(f64, u8, u8)>> = OnceLock::new();
    CDF.get_or_init(|| {
        // Precompute exact binomial coefficients C(64, k) in f64
        let mut comb = [[0.0f64; R64_D + 1]; R64_D + 1];
        for n in 0..=R64_D {
            comb[n][0] = 1.0;
            for k in 1..=n {
                comb[n][k] = comb[n - 1][k - 1] + comb[n - 1][k];
            }
        }
        let mut entries = Vec::new();
        let mut total = 0.0f64;
        for w2 in 0..=18usize {
            let max_w1 = (R64_D - w2).min(72 - 4 * w2);
            for w1 in 0..=max_w1 {
                if w1 == 0 && w2 == 0 {
                    continue;
                }
                let cnt = comb[R64_D][w1]
                    * comb[R64_D - w1][w2]
                    * 2.0f64.powi((w1 + w2) as i32);
                total += cnt;
                entries.push((total, w1 as u8, w2 as u8));
            }
        }
        for e in &mut entries {
            e.0 /= total;
        }
        if let Some(last) = entries.last_mut() {
            last.0 = 1.0;
        }
        entries
    })
}

type DftTable64 = ([[f64; R64_D]; 32], [[f64; R64_D]; 32]);

fn challenge64_dft_table() -> &'static DftTable64 {
    use std::sync::OnceLock;
    static TBL: OnceLock<DftTable64> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut cos_t = [[0.0f64; R64_D]; 32];
        let mut sin_t = [[0.0f64; R64_D]; 32];
        for j in 0..32 {
            let theta = std::f64::consts::PI * ((2 * j + 1) as f64) / 64.0;
            for pos in 0..R64_D {
                let ang = theta * (pos as f64);
                cos_t[j][pos] = ang.cos();
                sin_t[j][pos] = ang.sin();
            }
        }
        (cos_t, sin_t)
    })
}

impl Challenge64 {
    /// Worst-case $\ell_2^2$ norm of every challenge in $C_{64}$: $\|c\|_2^2 \le 72$ (mean $\approx 69.1$).
    pub const L2_SQ: usize = 72;

    /// Slice of active nonzero `(pos, val)` terms.
    #[inline(always)]
    pub fn active_terms(&self) -> &[(u8, i8)] {
        &self.terms[..self.n_terms]
    }

    /// Convert to dense coefficient array in `i8`.
    pub fn to_i8_poly(&self) -> [i8; R64_D] {
        let mut p = [0i8; R64_D];
        for &(pos, val) in self.active_terms() {
            p[pos as usize] = val;
        }
        p
    }

    /// Convert to canonical `u64` coefficients modulo `Q36_P`.
    pub fn to_q36_poly(&self) -> [u64; R64_D] {
        let mut p = [0u64; R64_D];
        for &(pos, val) in self.active_terms() {
            p[pos as usize] = q36_from_i64(val as i64);
        }
        p
    }

    /// Compute exact spectral operator norm $\|c\|_{\mathrm{op}} = \max_{j=0..31} |c(e^{i\pi(2j+1)/64})|$.
    pub fn operator_norm(&self) -> f64 {
        let (cos_t, sin_t) = challenge64_dft_table();
        let active = self.active_terms();
        let mut mx_sq = 0.0f64;
        for j in 0..32 {
            let ct = &cos_t[j];
            let st = &sin_t[j];
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for &(pos, val) in active {
                let p = pos as usize;
                let vf = val as f64;
                re += vf * ct[p];
                im += vf * st[p];
            }
            let mag_sq = re * re + im * im;
            if mag_sq > mx_sq {
                mx_sq = mag_sq;
            }
        }
        mx_sq.sqrt()
    }

    /// Sample `count` independent challenges in $C_{64}$ ($\|c\|_2^2 \le 72$, $\|c\|_{\mathrm{op}} \le 14.5$, $\ge 128.5$b).
    pub fn sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Self> {
        let mut xof = tr.fork_xof(label);
        let cdf = challenge64_ball72_cdf();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            loop {
                // Sample (w1, w2) proportional to exact nonzero type count in B_{72} \ {0}
                let u = ((xof.squeeze_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let pos_idx = cdf.partition_point(|&(c, _, _)| c < u).min(cdf.len() - 1);
                let (_, w1_u8, w2_u8) = cdf[pos_idx];
                let w1 = w1_u8 as usize;
                let w2 = w2_u8 as usize;
                let n_terms = w1 + w2;

                // Unbiased partial Fisher–Yates on 0..64 to pick `n_terms` distinct positions
                let mut idx = [0u8; R64_D];
                for i in 0..R64_D {
                    idx[i] = i as u8;
                }
                for i in 0..n_terms {
                    let rem = (R64_D - i) as u64;
                    let lim = (u64::MAX / rem) * rem;
                    let r = loop {
                        let v = xof.squeeze_u64();
                        if v < lim {
                            break (v % rem) as usize;
                        }
                    };
                    idx.swap(i, i + r);
                }
                let signs = xof.squeeze_u64();
                let mut terms = [(0u8, 0i8); R64_D];
                for k in 0..w1 {
                    let s = if ((signs >> k) & 1) == 0 { 1i8 } else { -1i8 };
                    terms[k] = (idx[k], s);
                }
                for k in w1..n_terms {
                    let s = if ((signs >> k) & 1) == 0 { 2i8 } else { -2i8 };
                    terms[k] = (idx[k], s);
                }
                let cand = Self { terms, n_terms };
                if cand.operator_norm() <= CHALLENGE64_OP_BOUND_F64 {
                    out.push(cand);
                    break;
                }
            }
        }
        out
    }

    /// Exact negacyclic sparse multiply-accumulate over $\Z$: `dst += c * src (mod X^64 + 1)`.
    #[inline]
    pub fn mac_i64(&self, dst: &mut [i64; R64_D], src: &[i64]) {
        debug_assert!(src.len() >= R64_D);
        for &(pos, val) in self.active_terms() {
            let p = pos as usize;
            let v = val as i64;
            for k in 0..(R64_D - p) {
                dst[k + p] += v * src[k];
            }
            for k in (R64_D - p)..R64_D {
                dst[k + p - R64_D] -= v * src[k];
            }
        }
    }

    /// Exact negacyclic sparse multiply-accumulate over $\F_{q_{36}}$: `dst += c * src (mod X^64 + 1, Q36_P)`.
    #[inline]
    pub fn mac_q36(&self, dst: &mut [u64; R64_D], src: &[u64; R64_D]) {
        let mut acc = [0i128; R64_D];
        for &(pos, val) in self.active_terms() {
            let p = pos as usize;
            let v = val as i128;
            for k in 0..(R64_D - p) {
                acc[k + p] += v * (src[k] as i128);
            }
            for k in (R64_D - p)..R64_D {
                acc[k + p - R64_D] -= v * (src[k] as i128);
            }
        }
        for i in 0..R64_D {
            let v = (dst[i] as i128) + acc[i];
            dst[i] = q36_from_i128(v);
        }
    }

    /// Exact negacyclic sparse multiply-accumulate on $\F_{q_{36}^4}\[X\]/(X^{64}+1)$:
    /// `dst += c * src`.
    #[inline]
    pub fn mac_q36_ext4(&self, dst: &mut [Q36Ext4; R64_D], src: &[Q36Ext4; R64_D]) {
        let mut acc = [Q36Ext4Acc::default(); R64_D];
        for &(pos, val) in self.active_terms() {
            let p = pos as usize;
            let v = val as i64;
            for k in 0..(R64_D - p) {
                acc[k + p].add_scaled_i64(src[k], v);
            }
            for k in (R64_D - p)..R64_D {
                acc[k + p - R64_D].add_scaled_i64(src[k], -v);
            }
        }
        for i in 0..R64_D {
            dst[i] = dst[i].add(acc[i].finish());
        }
    }
}

