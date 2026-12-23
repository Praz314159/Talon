//! Compact small-modulus tail backends (`Compact36`, `Compact32`, and `Ultra`) plus shared
//! BKZ Core-SVP estimator, 32-bit commitment node (`Q32SisNode`), and exact 64-bit limb-bridge helpers.

pub(crate) mod compact32;
pub(crate) mod compact36;
pub(crate) mod ultra;

pub use compact32::{Compact32TailParams, Compact32TailProof, Compact32WireBreakdown};
pub use compact36::{CompactTailParams, CompactTailProof, CompactTailWireBreakdown};
pub use ultra::{UltraTailParams, UltraTailProof, UltraWireBreakdown};

use talon_math::config::{num_threads, par_map_range};
use talon_math::error::WireError;
use talon_math::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64_P};
use talon_math::ring::r64_q32::{
    gadget_decompose_q64_b4, gadget_decompose_q64_b5, q32_add, q32_sub, Q32Ext4, Q32_P,
};
use talon_math::ring::r64_q36::R64_D;
use talon_math::transcript::Transcript;
use talon_math::wire::{ByteReader, ByteWriter};

/// Maximum number of limbs per `Q64Ext` coordinate pair (`2 * 16 = 32` for 4-bit limbs).
pub(crate) const MAX_TOTAL_LIMBS: usize = 32;

/// Estimate BKZ Core-SVP `(pq_bits, classical_bits)` for an MSIS instance of rank dimension
/// `n_sis = kappa * d`, extracted norm `2^{log2_beta}`, and modulus `2^{log2_q}`,
/// using an exact 12-step binary search over block size `b in [50, 2500]`.
pub fn core_svp_bits_generic(n_sis: usize, log2_beta: f64, log2_q: f64) -> (f64, f64) {
    if n_sis == 0
        || !log2_beta.is_finite()
        || !log2_q.is_finite()
        || log2_q <= 0.0
        || log2_beta >= log2_q
    {
        return (0.0, 0.0);
    }
    if log2_beta <= 0.0 {
        return (662.5, 730.0);
    }
    let target = (log2_beta * log2_beta) / (4.0 * (n_sis as f64) * log2_q);
    let two_pi_e = 2.0 * std::f64::consts::PI * std::f64::consts::E;
    let log2_delta = |b: usize| -> f64 {
        let bf = b as f64;
        (((std::f64::consts::PI * bf).powf(1.0 / bf) * bf / two_pi_e)
            .powf(1.0 / (2.0 * (bf - 1.0))))
        .log2()
    };
    if log2_delta(50) <= target {
        return (0.265 * 50.0, 0.292 * 50.0);
    }
    if log2_delta(2500) > target {
        return (662.5, 730.0);
    }
    let mut lo = 50usize;
    let mut hi = 2500usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if log2_delta(mid) <= target {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let bf = lo as f64;
    (0.265 * bf, 0.292 * bf)
}

/// Commitment node in `R_{64, q_{32}}^kappa` (`kappa * 64` canonical 32-bit coefficients).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Q32SisNode {
    pub polys: Vec<[u32; R64_D]>,
}

impl Q32SisNode {
    pub fn zero(kappa: usize) -> Self {
        Self {
            polys: vec![[0u32; R64_D]; kappa],
        }
    }

    #[inline]
    pub fn kappa(&self) -> usize {
        self.polys.len()
    }

    /// Return `true` iff every coefficient is strictly canonical (`< Q32_P`).
    #[inline]
    pub fn is_canonical(&self) -> bool {
        self.polys
            .iter()
            .all(|p| p.iter().all(|&c| c < Q32_P))
    }

    /// Exact canonical wire size: `kappa * 64 * 4 = kappa * 256` bytes.
    #[inline]
    pub fn wire_bytes(&self) -> usize {
        self.polys.len() * R64_D * 4
    }

    pub fn add(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q32_add(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.kappa(), rhs.kappa());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| std::array::from_fn(|i| q32_sub(a[i], b[i])))
            .collect();
        Self { polys }
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(self.wire_bytes());
        for p in &self.polys {
            for &c in p {
                buf.extend_from_slice(&c.to_le_bytes());
            }
        }
        tr.absorb_bytes(label, &buf);
    }

    pub fn dot_q32_ext4(&self, alpha: &[Q32Ext4]) -> Q32Ext4 {
        debug_assert_eq!(alpha.len(), self.kappa() * R64_D);
        let mut acc = Q32Ext4::ZERO;
        for (row, poly) in self.polys.iter().enumerate() {
            let base = row * R64_D;
            for (k, &pk) in poly.iter().enumerate() {
                acc = acc.add(alpha[base + k].scale(pk));
            }
        }
        acc
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        for p in &self.polys {
            for &c in p {
                w.write_u32(c);
            }
        }
    }

    pub fn read_from(r: &mut ByteReader<'_>, kappa: usize) -> Result<Self, WireError> {
        let mut polys = vec![[0u32; R64_D]; kappa];
        for p in &mut polys {
            for c in p.iter_mut() {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement);
                }
                *c = v;
            }
        }
        Ok(Self { polys })
    }
}

/// Decompose a canonical 64-bit residue `v < Q64_P` into balanced 4-bit (16 limbs) or 5-bit (13 limbs) digits.
#[inline(always)]
pub(crate) fn decompose_q64_limbs(v: u64, limb_bits: u32, out: &mut [i64; 16]) {
    if limb_bits == 4 {
        *out = gadget_decompose_q64_b4(v, Q64_P);
    } else {
        let d = gadget_decompose_q64_b5(v, Q64_P);
        out[..13].copy_from_slice(&d);
    }
}

/// Compute exact integer inner products `s_k = <limb_k(eq(r_q64)), w>` across all `2 * limbs_per_coord` limbs.
pub(crate) fn compute_limb_dots(
    r_q64: &[Q64Ext],
    w: &[i64],
    limb_bits: u32,
    limbs_per_coord: usize,
) -> (Vec<Q64Ext>, Vec<i64>) {
    let eq_q64 = build_eq_table_q64_lsb(r_q64);
    let n = w.len();
    let total_limbs = 2 * limbs_per_coord;
    let run_range = |lo: usize, hi: usize| -> [i64; MAX_TOTAL_LIMBS] {
        let mut acc = [0i64; MAX_TOTAL_LIMBS];
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        for i in lo..hi {
            let wi = w[i];
            if wi == 0 {
                continue;
            }
            decompose_q64_limbs(eq_q64[i].c0, limb_bits, &mut d0);
            decompose_q64_limbs(eq_q64[i].c1, limb_bits, &mut d1);
            for a in 0..limbs_per_coord {
                acc[a] += d0[a] * wi;
                acc[limbs_per_coord + a] += d1[a] * wi;
            }
        }
        acc
    };
    let dots_arr = if n >= 8192 && num_threads() > 1 {
        let nt = num_threads();
        let blk = n.div_ceil(nt);
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(n);
            if lo < hi {
                run_range(lo, hi)
            } else {
                [0i64; MAX_TOTAL_LIMBS]
            }
        });
        let mut tot = [0i64; MAX_TOTAL_LIMBS];
        for p in parts {
            for k in 0..total_limbs {
                tot[k] += p[k];
            }
        }
        tot
    } else {
        run_range(0, n)
    };
    (eq_q64, dots_arr[..total_limbs].to_vec())
}

/// Verify `sum_a 2^{limb_bits * a} * limb_dots[a] == claim_q64.c0 (mod Q64_P)` (and similarly for `c1`).
pub(crate) fn verify_limb_recombination_q64(
    limb_dots: &[i64],
    claim_q64: Q64Ext,
    limb_bits: u32,
    limbs_per_coord: usize,
) -> bool {
    let base: i128 = 1i128 << limb_bits;
    let recombine = |slice: &[i64]| -> u64 {
        let mut acc: i128 = 0;
        let mut pw: i128 = 1;
        let q = Q64_P as i128;
        for &s in slice {
            let term = ((s as i128).rem_euclid(q) * pw).rem_euclid(q);
            acc = (acc + term).rem_euclid(q);
            pw = (pw * base).rem_euclid(q);
        }
        acc as u64
    };
    recombine(&limb_dots[..limbs_per_coord]) == claim_q64.c0
        && recombine(&limb_dots[limbs_per_coord..2 * limbs_per_coord]) == claim_q64.c1
}
