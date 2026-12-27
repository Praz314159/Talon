//! Uniform $\ell_2^2 \le 72$ ball-sampled 128-bit challenge set `Challenge64` ($\|c\|_{\mathrm{op}} \le 14.5$).

use std::cmp::Ordering;

use super::field::*;
use crate::field::q64::challenge::{COS_SCALE_BITS, cos_256_scale24, sin_256_scale24};
use crate::transcript::Transcript;

// =============================================================================
// 5. Short Ring Challenge Set C_{64} (>= 128.5 bits, ||c||_op <= 14.5, LS-invertible)
// =============================================================================

/// Deterministic draw limit $L$ per challenge in `Challenge64::sample_vec`, ensuring strict
/// polynomial-time verification (acceptance rate $\approx 12\% \implies (1 - 0.12)^{2048} < 2^{-377}$).
pub const CHALLENGE64_MAX_DRAWS: usize = 2048;

/// Exact unsigned 192-bit integer `[lo, mid, hi]` for zero-bias `B_{72} \ {0}` ball sampling
/// (`|B_{72} \ {0}| = 4,124,938,065,216,009,498,578,452,537,466,031,841,024 < 2^{132}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct U192([u64; 3]);

impl U192 {
    const ZERO: Self = Self([0, 0, 0]);

    #[inline]
    const fn from_u128(v: u128) -> Self {
        Self([v as u64, (v >> 64) as u64, 0])
    }

    #[inline]
    const fn add(self, rhs: Self) -> Self {
        let (l0, c0) = self.0[0].overflowing_add(rhs.0[0]);
        let (l1a, c1a) = self.0[1].overflowing_add(rhs.0[1]);
        let (l1, c1b) = l1a.overflowing_add(c0 as u64);
        let l2 = self.0[2] + rhs.0[2] + (c1a as u64) + (c1b as u64);
        Self([l0, l1, l2])
    }

    #[inline]
    const fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 64 {
            let inv = 64 - shift;
            Self([
                self.0[0] << shift,
                (self.0[1] << shift) | (self.0[0] >> inv),
                (self.0[2] << shift) | (self.0[1] >> inv),
            ])
        } else if shift == 64 {
            Self([0, self.0[0], self.0[1]])
        } else {
            let s = shift - 64;
            let inv = 64 - s;
            Self([0, self.0[0] << s, (self.0[1] << s) | (self.0[0] >> inv)])
        }
    }
}

impl Ord for U192 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0[2]
            .cmp(&other.0[2])
            .then_with(|| self.0[1].cmp(&other.0[1]))
            .then_with(|| self.0[0].cmp(&other.0[0]))
    }
}

impl PartialOrd for U192 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Short challenge polynomial in $R_{64}$ sampled uniformly from the exact $\ell_2^2 \le 72$
/// ball in $\{-2, -1, 0, 1, 2\}^{64}$ (`2^{131.60}` elements) with certified integer-only
/// rejection on $\|c\|_{\mathrm{op}} \le 14.5$ (`~12%` acceptance, $\ge 2^{128.5}$ uniform elements,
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

type Ball72Cdf = (U192, Vec<(U192, u8, u8)>);

fn challenge64_ball72_cdf() -> &'static Ball72Cdf {
    use std::sync::OnceLock;
    static CDF: OnceLock<Ball72Cdf> = OnceLock::new();
    CDF.get_or_init(|| {
        // Exact integer Pascal triangle C(64, k) <= 1.83e18 < 2^61 (fits in u64 with zero rounding).
        let mut comb = [[0u64; R64_D + 1]; R64_D + 1];
        for n in 0..=R64_D {
            comb[n][0] = 1;
            for k in 1..=n {
                comb[n][k] = comb[n - 1][k - 1] + comb[n - 1][k];
            }
        }
        let mut entries = Vec::with_capacity(687);
        let mut total = U192::ZERO;
        for w2 in 0..=18usize {
            let max_w1 = (R64_D - w2).min(72 - 4 * w2);
            for w1 in 0..=max_w1 {
                if w1 == 0 && w2 == 0 {
                    continue;
                }
                let ways = (comb[R64_D][w1] as u128) * (comb[R64_D - w1][w2] as u128);
                let cnt = U192::from_u128(ways).shl((w1 + w2) as u32);
                total = total.add(cnt);
                entries.push((total, w1 as u8, w2 as u8));
            }
        }
        // Sanity check against 100-digit verified exact count of B_{72} \ {0}.
        debug_assert_eq!(
            total,
            U192([18_340_928_814_825_742_080, 2_252_411_699_252_924_017, 12])
        );
        (total, entries)
    })
}

type DftTable64 = ([[i32; R64_D]; 32], [[i32; R64_D]; 32]);

fn challenge64_dft_table() -> &'static DftTable64 {
    use std::sync::OnceLock;
    static TBL: OnceLock<DftTable64> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut cos_t = [[0i32; R64_D]; 32];
        let mut sin_t = [[0i32; R64_D]; 32];
        for j in 0..32usize {
            for pos in 0..R64_D {
                // pi * (2j+1) * pos / 64 == pi * (2 * (2j+1) * pos) / 128
                let m = (2 * (2 * j + 1) * pos) & 255;
                cos_t[j][pos] = cos_256_scale24(m);
                sin_t[j][pos] = sin_256_scale24(m);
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

    /// Spectral operator norm $\|c\|_{\mathrm{op}} = \max_{j=0..31} |c(e^{i\pi(2j+1)/64})|$
    /// evaluated from the deterministic fixed-point integer table (diagnostic helper; use
    /// `operator_norm_le_bound` for certified rejection checks).
    pub fn operator_norm(&self) -> f64 {
        let (cos_t, sin_t) = challenge64_dft_table();
        let active = self.active_terms();
        let mut mx_sq = 0u64;
        for j in 0..32 {
            let ct = &cos_t[j];
            let st = &sin_t[j];
            let mut re = 0i32;
            let mut im = 0i32;
            for &(pos, val) in active {
                let p = pos as usize;
                let v = val as i32;
                re += v * ct[p];
                im += v * st[p];
            }
            let r = re.unsigned_abs() as u64;
            let i = im.unsigned_abs() as u64;
            let mag_sq = r * r + i * i;
            if mag_sq > mx_sq {
                mx_sq = mag_sq;
            }
        }
        (mx_sq as f64).sqrt() / ((1u64 << COS_SCALE_BITS) as f64)
    }

    /// Certified integer-only $\|c\|_{\mathrm{op}} \le 14.5$ predicate (HIGH-8, zero `f64`/`libm`,
    /// 100% bit-exact across all CPUs/OSes).
    ///
    /// With $\Delta = 2^{24}$ and $|C_{j,p} - \Delta\cos\theta| \le 1$, each frequency has error at
    /// most $L_1 = \|c\|_1 \le 66$, so checking $(|R_j| + L_1)^2 + (|I_j| + L_1)^2 \le 841 \cdot 2^{46}$
    /// ($= 14.5^2 \cdot 2^{48}$, exact `u64`) mathematically guarantees true real $\|c\|_{\mathrm{op}} \le 14.5$.
    #[inline]
    pub fn operator_norm_le_bound(&self) -> bool {
        // 14.5^2 * 2^48 = (29/2)^2 * 2^48 = 841 * 2^46 (exact u64, < 2^56).
        const LIM_SQ: u64 = 841u64 << (2 * COS_SCALE_BITS - 2);
        let (cos_t, sin_t) = challenge64_dft_table();
        let active = self.active_terms();
        let l1: u64 = active.iter().map(|&(_, v)| v.unsigned_abs() as u64).sum();
        debug_assert!(l1 <= 66);
        for j in 0..32 {
            let ct = &cos_t[j];
            let st = &sin_t[j];
            let mut re = 0i32;
            let mut im = 0i32;
            for &(pos, val) in active {
                let p = pos as usize;
                let v = val as i32;
                re += v * ct[p];
                im += v * st[p];
            }
            let r_hi = (re.unsigned_abs() as u64) + l1;
            let i_hi = (im.unsigned_abs() as u64) + l1;
            if r_hi * r_hi + i_hi * i_hi > LIM_SQ {
                return false;
            }
        }
        true
    }

    /// Fallible variant of `sample_vec` enforcing the deterministic draw cap `CHALLENGE64_MAX_DRAWS`.
    pub fn try_sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Option<Vec<Self>> {
        let mut xof = tr.fork_xof(label);
        let &(total, ref entries) = challenge64_ball72_cdf();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let mut found = None;
            for _ in 0..CHALLENGE64_MAX_DRAWS {
                // Exact unbiased uniform draw in [0, |B_{72} \ {0}|) via 132-bit rejection (~75.8% accept).
                let u = loop {
                    let lo = xof.squeeze_u64();
                    let mid = xof.squeeze_u64();
                    let hi = xof.squeeze_u64() & 0xF;
                    let cand_u = U192([lo, mid, hi]);
                    if cand_u < total {
                        break cand_u;
                    }
                };
                let pos_idx = entries.partition_point(|&(cum, _, _)| cum <= u);
                let (_, w1_u8, w2_u8) = entries[pos_idx];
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
                if cand.operator_norm_le_bound() {
                    found = Some(cand);
                    break;
                }
            }
            out.push(found?);
        }
        Some(out)
    }

    /// Sample `count` independent challenges in $C_{64}$ ($\|c\|_2^2 \le 72$, $\|c\|_{\mathrm{op}} \le 14.5$, $\ge 128.5$b).
    pub fn sample_vec(tr: &mut Transcript, label: &[u8], count: usize) -> Vec<Self> {
        Self::try_sample_vec(tr, label, count)
            .expect("Challenge64 rejection sampling exceeded CHALLENGE64_MAX_DRAWS")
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
