//! 8-slot partial negacyclic NTT over $R_{64, q_{36}} = \Z_{q_{36}}\[Y\]/(Y^{64} + 1)$.

use super::field::*;

// =============================================================================
// 4. Cyclotomic Ring R_64 = Z_{q_{36}}[X]/(X^64 + 1) ~= (F_{q_{36}^8})^8
// =============================================================================

/// Precomputed 3-stage partial NTT engine for $R_{64} = \Z_{q_{36}}\[X\]/(X^{64} + 1)$.
///
/// Splits any degree-64 polynomial into 8 independent degree-8 slot polynomials
/// modulo $X^8 - \omega_j$ ($j = 0..8$), where $\omega_j = \omega^{2j+1}$ are the 8 roots of $T^8 + 1$.
#[derive(Clone, Debug)]
pub struct PartialNtt64Q36 {
    /// 8 primitive 16th roots of unity in bit-reversed butterfly order `slot_roots[0..8]`.
    pub slot_roots: [u64; R64_SLOTS],
    /// Stage twiddles:
    /// - stage 0 (split $X^{64} + 1 \to X^{32} \mp \zeta_0$): $\zeta_0 = \omega^4$ ($\zeta_0^2 = -1$)
    /// - stage 1 (split $X^{32} - \alpha \to X^{16} \mp \sqrt{\alpha}$): $\zeta_{1,0} = \omega^2$, $\zeta_{1,1} = \omega^6$
    /// - stage 2 (split $X^{16} - \beta \to X^8 \mp \sqrt{\beta}$): $\zeta_{2,0..4} = [\omega^1, \omega^5, \omega^3, \omega^7]$
    z0: u64,
    z1: [u64; 2],
    z2: [u64; 4],
    z0_inv: u64,
    z1_inv: [u64; 2],
    z2_inv: [u64; 4],
    inv8: u64,
}

impl Default for PartialNtt64Q36 {
    fn default() -> Self {
        Self::new()
    }
}

/// Unreduced 8-slot polynomial accumulator in `u128` for deferred-reduction inner products
/// $\sum_t a_t \cdot b_t$ in 8-slot NTT domain (supports up to 1024 accumulated terms with zero overflow!).
#[derive(Clone, Copy)]
pub struct SlotAcc64 {
    lo: [[u128; 8]; R64_SLOTS],
    hi: [[u128; 7]; R64_SLOTS],
}

impl Default for SlotAcc64 {
    #[inline]
    fn default() -> Self {
        Self {
            lo: [[0u128; 8]; R64_SLOTS],
            hi: [[0u128; 7]; R64_SLOTS],
        }
    }
}

impl SlotAcc64 {
    /// Branchless unreduced slot-wise multiply-accumulate: `self += a * b` (in 8-slot domain).
    #[inline]
    pub fn mac(&mut self, a: &[u64; R64_D], b: &[u64; R64_D]) {
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let alo = &mut self.lo[s];
            let ahi = &mut self.hi[s];
            for i in 0..8 {
                let ai = a[off + i] as u128;
                let split = 8 - i;
                for j in 0..split {
                    alo[i + j] += ai * (b[off + j] as u128);
                }
                for j in split..8 {
                    ahi[i + j - 8] += ai * (b[off + j] as u128);
                }
            }
        }
    }

    /// Reduce all 8 slots modulo $(X^8 - \omega_s, q_{36})$ in ONE final pass.
    #[inline]
    pub fn finish(&self, ntt: &PartialNtt64Q36) -> [u64; R64_D] {
        let mut out = [0u64; R64_D];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let w = ntt.slot_roots[s] as u128;
            for k in 0..7 {
                let hi_red = q36_reduce128(self.hi[s][k]) as u128;
                out[off + k] = q36_reduce128(self.lo[s][k] + hi_red * w);
            }
            out[off + 7] = q36_reduce128(self.lo[s][7]);
        }
        out
    }
}

impl PartialNtt64Q36 {
    pub fn new() -> Self {
        let w = Q36_OMEGA16;
        let w1 = w;
        let w2 = q36_mul(w1, w1);
        let w3 = q36_mul(w2, w1);
        let w4 = q36_mul(w2, w2);
        let w5 = q36_mul(w4, w1);
        let w6 = q36_mul(w4, w2);
        let w7 = q36_mul(w6, w1);
        // Verify w^8 == -1
        debug_assert_eq!(q36_mul(w4, w4), Q36_P - 1);

        // Butterfly order:
        // Stage 0 splits X^64 + 1 using z0 = w^4:
        //   slot group 0 (lo): X^32 - w^4
        //   slot group 1 (hi): X^32 + w^4 = X^32 - (-w^4) = X^32 - w^12
        // Stage 1 splits:
        //   group 0 (X^32 - w^4)  using z1[0] = w^2 -> (X^16 - w^2), (X^16 - w^10)
        //   group 1 (X^32 - w^12) using z1[1] = w^6 -> (X^16 - w^6), (X^16 - w^14)
        // Stage 2 splits:
        //   (X^16 - w^2)  using z2[0] = w^1 -> (X^8 - w^1), (X^8 - w^9)
        //   (X^16 - w^10) using z2[1] = w^5 -> (X^8 - w^5), (X^8 - w^13)
        //   (X^16 - w^6)  using z2[2] = w^3 -> (X^8 - w^3), (X^8 - w^11)
        //   (X^16 - w^14) using z2[3] = w^7 -> (X^8 - w^7), (X^8 - w^15)
        let z0 = w4;
        let z1 = [w2, w6];
        let z2 = [w1, w5, w3, w7];
        let slot_roots = [
            w1,
            q36_neg(w1),
            w5,
            q36_neg(w5),
            w3,
            q36_neg(w3),
            w7,
            q36_neg(w7),
        ];

        Self {
            slot_roots,
            z0,
            z1,
            z2,
            z0_inv: q36_inv(z0),
            z1_inv: [q36_inv(z1[0]), q36_inv(z1[1])],
            z2_inv: [
                q36_inv(z2[0]),
                q36_inv(z2[1]),
                q36_inv(z2[2]),
                q36_inv(z2[3]),
            ],
            inv8: q36_inv(8),
        }
    }

    /// Forward 3-stage Gentleman–Sande partial NTT: coefficient domain -> 8 degree-8 slots (`[u64; 64]`).
    #[inline]
    pub fn forward(&self, a: &mut [u64; R64_D]) {
        // Stage 0: len = 64 -> two halves of 32
        let z0 = self.z0;
        for i in 0..32 {
            let u = a[i];
            let t = q36_mul(a[i + 32], z0);
            a[i] = q36_add(u, t);
            a[i + 32] = q36_sub(u, t);
        }
        // Stage 1: two blocks of 32 -> four blocks of 16
        for blk in 0..2 {
            let base = blk * 32;
            let z = self.z1[blk];
            for i in 0..16 {
                let u = a[base + i];
                let t = q36_mul(a[base + i + 16], z);
                a[base + i] = q36_add(u, t);
                a[base + i + 16] = q36_sub(u, t);
            }
        }
        // Stage 2: four blocks of 16 -> eight degree-8 slots
        for blk in 0..4 {
            let base = blk * 16;
            let z = self.z2[blk];
            for i in 0..8 {
                let u = a[base + i];
                let t = q36_mul(a[base + i + 8], z);
                a[base + i] = q36_add(u, t);
                a[base + i + 8] = q36_sub(u, t);
            }
        }
    }

    /// Inverse 3-stage partial NTT: 8 degree-8 slots -> coefficient domain (`[u64; 64]`).
    #[inline]
    pub fn inverse(&self, a: &mut [u64; R64_D]) {
        // Stage 2 inverse
        for blk in 0..4 {
            let base = blk * 16;
            let zi = self.z2_inv[blk];
            for i in 0..8 {
                let u = a[base + i];
                let v = a[base + i + 8];
                a[base + i] = q36_add(u, v);
                a[base + i + 8] = q36_mul(q36_sub(u, v), zi);
            }
        }
        // Stage 1 inverse
        for blk in 0..2 {
            let base = blk * 32;
            let zi = self.z1_inv[blk];
            for i in 0..16 {
                let u = a[base + i];
                let v = a[base + i + 16];
                a[base + i] = q36_add(u, v);
                a[base + i + 16] = q36_mul(q36_sub(u, v), zi);
            }
        }
        // Stage 0 inverse + scale by 1/8
        let z0i = self.z0_inv;
        let inv8 = self.inv8;
        for i in 0..32 {
            let u = a[i];
            let v = a[i + 32];
            a[i] = q36_mul(q36_add(u, v), inv8);
            a[i + 32] = q36_mul(q36_mul(q36_sub(u, v), z0i), inv8);
        }
    }

    /// Slot-wise multiplication in 8-slot domain: `out[s] = a[s] * b[s] mod (X^8 - slot_roots[s])`.
    #[inline]
    pub fn mul_ntt(&self, a: &[u64; R64_D], b: &[u64; R64_D]) -> [u64; R64_D] {
        let mut out = [0u64; R64_D];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let w = self.slot_roots[s];
            let mut acc_lo = [0u128; 8];
            let mut acc_hi = [0u128; 7];
            for i in 0..8 {
                let ai = a[off + i] as u128;
                for j in 0..8 {
                    let prod = ai * (b[off + j] as u128);
                    let idx = i + j;
                    if idx < 8 {
                        acc_lo[idx] += prod;
                    } else {
                        acc_hi[idx - 8] += prod;
                    }
                }
            }
            for k in 0..7 {
                let hi_red = q36_reduce128(acc_hi[k]);
                let lo_tot = acc_lo[k] + (hi_red as u128) * (w as u128);
                out[off + k] = q36_reduce128(lo_tot);
            }
            out[off + 7] = q36_reduce128(acc_lo[7]);
        }
        out
    }

    /// Slot-wise fused multiply-accumulate in 8-slot domain: `acc += a * b` (elementwise mod $q_{36}$).
    #[inline]
    pub fn mac_ntt(&self, acc: &mut [u64; R64_D], a: &[u64; R64_D], b: &[u64; R64_D]) {
        let prod = self.mul_ntt(a, b);
        for i in 0..R64_D {
            acc[i] = q36_add(acc[i], prod[i]);
        }
    }

    /// Exact negacyclic product `a * b mod (X^64 + 1, Q36_P)` in coefficient domain.
    pub fn mul_coeff(&self, a: &[u64; R64_D], b: &[u64; R64_D]) -> [u64; R64_D] {
        let mut fa = *a;
        let mut fb = *b;
        self.forward(&mut fa);
        self.forward(&mut fb);
        let mut fc = self.mul_ntt(&fa, &fb);
        self.inverse(&mut fc);
        fc
    }
}

/// Negacyclic adjoint polynomial `a*(X) = a_0 - a_{63} X - ... - a_1 X^{63}` over $\F_{q_{36}}$.
#[inline]
pub fn negacyclic_adjoint_poly_q36(a: &[u64; R64_D]) -> [u64; R64_D] {
    let mut out = [0u64; R64_D];
    out[0] = a[0];
    for j in 1..R64_D {
        out[j] = q36_neg(a[R64_D - j]);
    }
    out
}

/// Negacyclic product of a small ring polynomial `c` with a polynomial `z` in $\F_{q_{36}^4}\[X\]/(X^{64}+1)$.
pub fn mul_poly_q36_ext4_by_coeff(
    ntt: &PartialNtt64Q36,
    c: &[u64; R64_D],
    z: &[Q36Ext4; R64_D],
) -> [Q36Ext4; R64_D] {
    let mut fc = *c;
    ntt.forward(&mut fc);
    let mut out = [Q36Ext4::ZERO; R64_D];
    for lane in 0..4 {
        let mut zl = [0u64; R64_D];
        for k in 0..R64_D {
            zl[k] = z[k].c[lane];
        }
        ntt.forward(&mut zl);
        let mut prod = ntt.mul_ntt(&fc, &zl);
        ntt.inverse(&mut prod);
        for k in 0..R64_D {
            out[k].c[lane] = prod[k];
        }
    }
    out
}

