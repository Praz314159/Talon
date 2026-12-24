//! 8-slot partial negacyclic NTT over $R_{64, q_{32}} = \Z_{q_{32}}\[Y\]/(Y^{64} + 1)$.

use super::field::*;
use super::k0::Q32Ext8;
use crate::ring::r64_q36::{Challenge64, R64_D, R64_SLOT_DEG, R64_SLOTS};

// =============================================================================
// 4. Native u64 Partial NTT & Carry-Free SlotAcc64Q32 over R_64 mod q_{32}
// =============================================================================

/// Fast flat-convolution 8-slot accumulator for $\sum_t a_t \cdot b_t$ in 8-slot NTT domain
/// over $q_{32} = 2^{32} - 527$: zero bit-splitting, zero branches, one Crandall reduction per slot!
#[derive(Clone, Copy)]
pub struct SlotAcc64Q32 {
    c: [[u128; 15]; R64_SLOTS],
}

impl Default for SlotAcc64Q32 {
    #[inline]
    fn default() -> Self {
        Self {
            c: [[0u128; 15]; R64_SLOTS],
        }
    }
}

impl SlotAcc64Q32 {
    #[inline]
    pub fn mac(&mut self, a: &[u32; R64_D], b: &[u32; R64_D]) {
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let dst = &mut self.c[s];
            let b0 = b[off] as u64;
            let b1 = b[off + 1] as u64;
            let b2 = b[off + 2] as u64;
            let b3 = b[off + 3] as u64;
            let b4 = b[off + 4] as u64;
            let b5 = b[off + 5] as u64;
            let b6 = b[off + 6] as u64;
            let b7 = b[off + 7] as u64;
            for i in 0..8 {
                let ai = a[off + i] as u64;
                dst[i] += (ai * b0) as u128;
                dst[i + 1] += (ai * b1) as u128;
                dst[i + 2] += (ai * b2) as u128;
                dst[i + 3] += (ai * b3) as u128;
                dst[i + 4] += (ai * b4) as u128;
                dst[i + 5] += (ai * b5) as u128;
                dst[i + 6] += (ai * b6) as u128;
                dst[i + 7] += (ai * b7) as u128;
            }
        }
    }

    #[inline]
    pub fn finish(&self, ntt: &PartialNtt64Q32) -> [u32; R64_D] {
        let mut out = [0u32; R64_D];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let w = ntt.slot_roots[s] as u64;
            let src = &self.c[s];
            for k in 0..7 {
                let lo_val = q32_reduce128(src[k]) as u64;
                let hi_val = q32_reduce128(src[k + 8]) as u64;
                out[off + k] = q32_reduce64(lo_val + hi_val * w);
            }
            out[off + 7] = q32_reduce128(src[7]);
        }
        out
    }
}

#[derive(Clone, Debug)]
pub struct PartialNtt64Q32 {
    pub slot_roots: [u32; R64_SLOTS],
    /// Monomial twist tables for the exact CRT ring isomorphism $\Psi: R_{64} \xrightarrow{\sim} \K_0^8$
    /// where $\K_0 = \F_{q_{32}}\[Y\]/(Y^8 - \omega_{16})$: slot $s$ maps $X^j \mapsto \text{mul} \cdot Y^{\text{idx}}$.
    pub slot_twist_idx: [[usize; R64_SLOT_DEG]; R64_SLOTS],
    pub slot_twist_mul: [[u32; R64_SLOT_DEG]; R64_SLOTS],
    pub slot_untwist_idx: [[usize; R64_SLOT_DEG]; R64_SLOTS],
    pub slot_untwist_mul: [[u32; R64_SLOT_DEG]; R64_SLOTS],
    z0: u32,
    z1: [u32; 2],
    z2: [u32; 4],
    z0_inv: u32,
    z1_inv: [u32; 2],
    z2_inv: [u32; 4],
    inv8: u32,
    w1_inv: u32,
}

impl Default for PartialNtt64Q32 {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialNtt64Q32 {
    pub fn new() -> Self {
        let w1 = Q32_OMEGA16;
        let w2 = q32_mul(w1, w1);
        let w3 = q32_mul(w2, w1);
        let w4 = q32_mul(w2, w2);
        let w5 = q32_mul(w4, w1);
        let w6 = q32_mul(w4, w2);
        let w7 = q32_mul(w6, w1);
        debug_assert_eq!(q32_mul(w4, w4), Q32_P - 1);

        let z0 = w4;
        let z1 = [w2, w6];
        let z2 = [w1, w5, w3, w7];
        let slot_roots = [
            w1,
            q32_neg(w1),
            w5,
            q32_neg(w5),
            w3,
            q32_neg(w3),
            w7,
            q32_neg(w7),
        ];
        // Exponents e_s such that w1^{e_s} == slot_roots[s]: Y^{e_s} is an exact 8th root of slot_roots[s] in K_0!
        let exps = [1usize, 9, 5, 13, 3, 11, 7, 15];
        let mut slot_twist_idx = [[0usize; R64_SLOT_DEG]; R64_SLOTS];
        let mut slot_twist_mul = [[0u32; R64_SLOT_DEG]; R64_SLOTS];
        let mut slot_untwist_idx = [[0usize; R64_SLOT_DEG]; R64_SLOTS];
        let mut slot_untwist_mul = [[0u32; R64_SLOT_DEG]; R64_SLOTS];
        for s in 0..R64_SLOTS {
            let e = exps[s];
            for j in 0..R64_SLOT_DEG {
                let prod = j * e;
                let deg = prod % R64_SLOT_DEG;
                let wraps = (prod / R64_SLOT_DEG) as u32;
                let sc = q32_pow(w1, wraps);
                slot_twist_idx[s][j] = deg;
                slot_twist_mul[s][j] = sc;
                slot_untwist_idx[s][deg] = j;
                slot_untwist_mul[s][deg] = q32_inv(sc);
            }
        }
        Self {
            slot_roots,
            slot_twist_idx,
            slot_twist_mul,
            slot_untwist_idx,
            slot_untwist_mul,
            z0,
            z1,
            z2,
            z0_inv: q32_inv(z0),
            z1_inv: [q32_inv(z1[0]), q32_inv(z1[1])],
            z2_inv: [
                q32_inv(z2[0]),
                q32_inv(z2[1]),
                q32_inv(z2[2]),
                q32_inv(z2[3]),
            ],
            inv8: q32_inv(8),
            w1_inv: q32_inv(w1),
        }
    }

    #[inline]
    pub fn forward(&self, a: &mut [u32; R64_D]) {
        let z0 = self.z0;
        for i in 0..32 {
            let u = a[i];
            let t = q32_mul(a[i + 32], z0);
            a[i] = q32_add(u, t);
            a[i + 32] = q32_sub(u, t);
        }
        for blk in 0..2 {
            let base = blk * 32;
            let z = self.z1[blk];
            for i in 0..16 {
                let u = a[base + i];
                let t = q32_mul(a[base + i + 16], z);
                a[base + i] = q32_add(u, t);
                a[base + i + 16] = q32_sub(u, t);
            }
        }
        for blk in 0..4 {
            let base = blk * 16;
            let z = self.z2[blk];
            for i in 0..8 {
                let u = a[base + i];
                let t = q32_mul(a[base + i + 8], z);
                a[base + i] = q32_add(u, t);
                a[base + i + 8] = q32_sub(u, t);
            }
        }
    }

    #[inline]
    pub fn inverse(&self, a: &mut [u32; R64_D]) {
        for blk in 0..4 {
            let base = blk * 16;
            let zi = self.z2_inv[blk];
            for i in 0..8 {
                let u = a[base + i];
                let v = a[base + i + 8];
                a[base + i] = q32_add(u, v);
                a[base + i + 8] = q32_mul(q32_sub(u, v), zi);
            }
        }
        for blk in 0..2 {
            let base = blk * 32;
            let zi = self.z1_inv[blk];
            for i in 0..16 {
                let u = a[base + i];
                let v = a[base + i + 16];
                a[base + i] = q32_add(u, v);
                a[base + i + 16] = q32_mul(q32_sub(u, v), zi);
            }
        }
        let z0i = self.z0_inv;
        let inv8 = self.inv8;
        for i in 0..32 {
            let u = a[i];
            let v = a[i + 32];
            a[i] = q32_mul(q32_add(u, v), inv8);
            a[i + 32] = q32_mul(q32_mul(q32_sub(u, v), z0i), inv8);
        }
    }

    pub fn mul_coeff(&self, a: &[u32; R64_D], b: &[u32; R64_D]) -> [u32; R64_D] {
        let mut fa = *a;
        let mut fb = *b;
        self.forward(&mut fa);
        self.forward(&mut fb);
        let mut acc = SlotAcc64Q32::default();
        acc.mac(&fa, &fb);
        let mut out = acc.finish(self);
        self.inverse(&mut out);
        out
    }

    /// Exact $\K_0$-slot constant-term lift: maps a base-field linear functional `a` in $\F_{q_{32}}^{64}$
    /// to 8 elements `L[0..8]` in $\K_0^8$ such that for EVERY `w` in $R_{64}$ with `W = r64_to_k0_slots(w)`,
    /// `(sum_{s=0}^7 L[s] * W[s]).c[0] == sum_{k=0}^{63} a[k] * w[k] (mod Q32_P)`!
    ///
    /// This shrinks each base-field lift proof from `63` non-constant `u32`s (`252 B` in $R_{64}$) down to
    /// `7` non-constant `u32`s (`28 B` in $\K_0$ — a **9×** wire reduction with identical 128-bit soundness!).
    #[inline]
    pub fn r64_base_to_k0_lift_slots(&self, a: &[u32; R64_D]) -> [Q32Ext8; R64_SLOTS] {
        // 1. Apply (forward^{-1})^T to `a`
        let inv8 = self.inv8;
        let mut b = [0u32; R64_D];
        for i in 0..R64_D {
            b[i] = q32_mul(a[i], inv8);
        }
        let z0i = self.z0_inv;
        for i in 0..32 {
            let u = b[i];
            let t = q32_mul(b[i + 32], z0i);
            b[i] = q32_add(u, t);
            b[i + 32] = q32_sub(u, t);
        }
        for blk in 0..2 {
            let base = blk * 32;
            let zi = self.z1_inv[blk];
            for i in 0..16 {
                let u = b[base + i];
                let t = q32_mul(b[base + i + 16], zi);
                b[base + i] = q32_add(u, t);
                b[base + i + 16] = q32_sub(u, t);
            }
        }
        for blk in 0..4 {
            let base = blk * 16;
            let zi = self.z2_inv[blk];
            for i in 0..8 {
                let u = b[base + i];
                let t = q32_mul(b[base + i + 8], zi);
                b[base + i] = q32_add(u, t);
                b[base + i + 8] = q32_sub(u, t);
            }
        }
        // 2. Apply (slot_twist^{-1})^T then K_0-adjoint on each of the 8 slots
        let w1_inv = self.w1_inv;
        let mut out = [Q32Ext8::ZERO; R64_SLOTS];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let mut cs = [0u32; R64_SLOT_DEG];
            for j in 0..R64_SLOT_DEG {
                let deg = self.slot_twist_idx[s][j];
                cs[deg] = q32_mul(b[off + j], self.slot_untwist_mul[s][deg]);
            }
            let mut adj = [0u32; R64_SLOT_DEG];
            adj[0] = cs[0];
            for k in 1..R64_SLOT_DEG {
                adj[k] = q32_mul(cs[R64_SLOT_DEG - k], w1_inv);
            }
            out[s] = Q32Ext8 { c: adj };
        }
        out
    }
}

#[inline]
pub fn negacyclic_adjoint_poly_q32(a: &[u32; R64_D]) -> [u32; R64_D] {
    let mut out = [0u32; R64_D];
    out[0] = a[0];
    for j in 1..R64_D {
        out[j] = q32_neg(a[R64_D - j]);
    }
    out
}

pub fn mul_poly_q32_ext4_by_coeff(
    ntt: &PartialNtt64Q32,
    c: &[u32; R64_D],
    z: &[Q32Ext4; R64_D],
) -> [Q32Ext4; R64_D] {
    let mut fc = *c;
    ntt.forward(&mut fc);
    let mut out = [Q32Ext4::ZERO; R64_D];
    for lane in 0..4 {
        let mut zl = [0u32; R64_D];
        for k in 0..R64_D {
            zl[k] = z[k].c[lane];
        }
        ntt.forward(&mut zl);
        let mut acc = SlotAcc64Q32::default();
        acc.mac(&fc, &zl);
        let mut prod = acc.finish(ntt);
        ntt.inverse(&mut prod);
        for k in 0..R64_D {
            out[k].c[lane] = prod[k];
        }
    }
    out
}

/// Convert [`Challenge64`] to canonical `u32` coefficients modulo `Q32_P`.
pub fn challenge64_to_q32_poly(c: &Challenge64) -> [u32; R64_D] {
    let mut p = [0u32; R64_D];
    for &(pos, val) in c.active_terms() {
        p[pos as usize] = q32_from_i64(val as i64);
    }
    p
}

/// Sparse negacyclic multiply-accumulate over $\F_{q_{32}}$: `dst += c * src (mod X^64 + 1, Q32_P)`.
#[inline]
pub fn challenge64_mac_q32(c: &Challenge64, dst: &mut [u32; R64_D], src: &[u32; R64_D]) {
    let mut acc = [0i64; R64_D];
    for &(pos, val) in c.active_terms() {
        let p = pos as usize;
        let v = val as i64;
        for k in 0..(R64_D - p) {
            acc[k + p] += v * (src[k] as i64);
        }
        for k in (R64_D - p)..R64_D {
            acc[k + p - R64_D] -= v * (src[k] as i64);
        }
    }
    for i in 0..R64_D {
        dst[i] = q32_from_i64((dst[i] as i64) + acc[i]);
    }
}

/// Sparse negacyclic multiply-accumulate over $\F_{q_{32}^4}\[X\]/(X^{64}+1)$: `dst += c * src`.
#[inline]
pub fn challenge64_mac_q32_ext4(
    c: &Challenge64,
    dst: &mut [Q32Ext4; R64_D],
    src: &[Q32Ext4; R64_D],
) {
    let mut acc = [Q32Ext4Acc::default(); R64_D];
    for &(pos, val) in c.active_terms() {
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
