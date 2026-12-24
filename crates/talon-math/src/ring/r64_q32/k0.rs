//! Degree-8 extension $\K_0 = \F_{q_{32}}\[X\]/(X^8 - \omega_{16})$ and $\K_0$ degree-2 sumcheck.

use super::field::*;
use super::ntt::PartialNtt64Q32;
use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::error::WireError;
use crate::ring::r64_q36::{R64_D, R64_SLOT_DEG, R64_SLOTS};
use crate::transcript::Transcript;
use crate::wire::{ByteReader, ByteWriter};

// =============================================================================
// 6. 8-Slot CRT Field K_0 = F_{q_{32}}[Y]/(Y^8 - omega_16) (256-bit, 32 B/elem)
// =============================================================================

/// Element $\sum_{j=0}^7 c_j Y^j \in \K_0 = \F_{q_{32}}\[Y\]/(Y^8 - \omega_{16})$ ($256$-bit field).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q32Ext8 {
    pub c: [u32; 8],
}

impl Q32Ext8 {
    pub const ZERO: Self = Self { c: [0; 8] };
    pub const ONE: Self = Self {
        c: [1, 0, 0, 0, 0, 0, 0, 0],
    };
    pub const WIRE_BYTES: usize = 32;

    #[inline(always)]
    pub const fn from_base(x: u32) -> Self {
        Self {
            c: [x, 0, 0, 0, 0, 0, 0, 0],
        }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c: [
                q32_add(self.c[0], rhs.c[0]),
                q32_add(self.c[1], rhs.c[1]),
                q32_add(self.c[2], rhs.c[2]),
                q32_add(self.c[3], rhs.c[3]),
                q32_add(self.c[4], rhs.c[4]),
                q32_add(self.c[5], rhs.c[5]),
                q32_add(self.c[6], rhs.c[6]),
                q32_add(self.c[7], rhs.c[7]),
            ],
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c: [
                q32_sub(self.c[0], rhs.c[0]),
                q32_sub(self.c[1], rhs.c[1]),
                q32_sub(self.c[2], rhs.c[2]),
                q32_sub(self.c[3], rhs.c[3]),
                q32_sub(self.c[4], rhs.c[4]),
                q32_sub(self.c[5], rhs.c[5]),
                q32_sub(self.c[6], rhs.c[6]),
                q32_sub(self.c[7], rhs.c[7]),
            ],
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c: [
                q32_neg(self.c[0]),
                q32_neg(self.c[1]),
                q32_neg(self.c[2]),
                q32_neg(self.c[3]),
                q32_neg(self.c[4]),
                q32_neg(self.c[5]),
                q32_neg(self.c[6]),
                q32_neg(self.c[7]),
            ],
        }
    }

    #[inline(always)]
    pub const fn scale(self, s: u32) -> Self {
        Self {
            c: [
                q32_mul(self.c[0], s),
                q32_mul(self.c[1], s),
                q32_mul(self.c[2], s),
                q32_mul(self.c[3], s),
                q32_mul(self.c[4], s),
                q32_mul(self.c[5], s),
                q32_mul(self.c[6], s),
                q32_mul(self.c[7], s),
            ],
        }
    }

    /// Reduce a 15-element `u128` schoolbook polynomial convolution modulo $Y^8 - \omega_{16}$ and $q_{32}$.
    #[inline(always)]
    pub const fn reduce_conv15(prod: &[u128; 15]) -> Self {
        let w = Q32_OMEGA16 as u64;
        let mut c = [0u32; 8];
        let mut k = 0;
        while k < 7 {
            let lo = q32_reduce128(prod[k]) as u64;
            let hi = q32_reduce128(prod[k + 8]) as u64;
            c[k] = q32_reduce64(lo + hi * w);
            k += 1;
        }
        c[7] = q32_reduce128(prod[7]);
        Self { c }
    }

    /// Fast multiplication in $\K_0 = \F_{q_{32}}\[Y\]/(Y^8 - \omega_{16})$ via flat `u128` convolution
    /// (specialised 67-bit Crandall reduction: zero `x3` term).
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        const C1: u64 = Q32_C;
        const C2: u64 = Q32_C * Q32_C;
        let mut prod = [0u128; 15];
        let b0 = rhs.c[0] as u64;
        let b1 = rhs.c[1] as u64;
        let b2 = rhs.c[2] as u64;
        let b3 = rhs.c[3] as u64;
        let b4 = rhs.c[4] as u64;
        let b5 = rhs.c[5] as u64;
        let b6 = rhs.c[6] as u64;
        let b7 = rhs.c[7] as u64;
        let mut i = 0;
        while i < 8 {
            let ai = self.c[i] as u64;
            prod[i] += (ai * b0) as u128;
            prod[i + 1] += (ai * b1) as u128;
            prod[i + 2] += (ai * b2) as u128;
            prod[i + 3] += (ai * b3) as u128;
            prod[i + 4] += (ai * b4) as u128;
            prod[i + 5] += (ai * b5) as u128;
            prod[i + 6] += (ai * b6) as u128;
            prod[i + 7] += (ai * b7) as u128;
            i += 1;
        }
        let w = Q32_OMEGA16 as u64;
        let mut c = [0u32; 8];
        let mut k = 0;
        while k < 7 {
            let p_lo = prod[k];
            let lo = q32_reduce64(
                ((p_lo as u64) & 0xFFFF_FFFF)
                    + (((p_lo >> 32) as u64) & 0xFFFF_FFFF) * C1
                    + ((p_lo >> 64) as u64) * C2,
            ) as u64;
            let p_hi = prod[k + 8];
            let hi = q32_reduce64(
                ((p_hi as u64) & 0xFFFF_FFFF)
                    + (((p_hi >> 32) as u64) & 0xFFFF_FFFF) * C1
                    + ((p_hi >> 64) as u64) * C2,
            ) as u64;
            c[k] = q32_reduce64(lo + hi * w);
            k += 1;
        }
        let p7 = prod[7];
        c[7] = q32_reduce64(
            ((p7 as u64) & 0xFFFF_FFFF)
                + (((p7 >> 32) as u64) & 0xFFFF_FFFF) * C1
                + ((p7 >> 64) as u64) * C2,
        );
        Self { c }
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        let mut buf = [0u8; 32];
        for i in 0..8 {
            buf[i * 4..(i + 1) * 4].copy_from_slice(&self.c[i].to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    #[inline]
    pub fn write_to(self, w: &mut ByteWriter) {
        for &limb in &self.c {
            w.write_u32(limb);
        }
    }

    #[inline]
    pub fn read_from(r: &mut ByteReader<'_>) -> Result<Self, WireError> {
        let mut c = [0u32; 8];
        for limb in &mut c {
            let v = r.read_u32()?;
            if v >= Q32_P {
                return Err(WireError::NonCanonicalFieldElement);
            }
            *limb = v;
        }
        Ok(Self { c })
    }
}

impl PartialNtt64Q32 {
    /// Convert an already-NTT-transformed `R_{64}` polynomial directly into its 8 $\K_0$ slots.
    #[inline]
    pub fn r64_ntt_to_k0_slots(&self, ntt_poly: &[u32; R64_D]) -> [Q32Ext8; R64_SLOTS] {
        let mut out = [Q32Ext8::ZERO; R64_SLOTS];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let idx = &self.slot_twist_idx[s];
            let mul = &self.slot_twist_mul[s];
            let mut c = [0u32; R64_SLOT_DEG];
            for j in 0..R64_SLOT_DEG {
                c[idx[j]] = q32_mul(ntt_poly[off + j], mul[j]);
            }
            out[s] = Q32Ext8 { c };
        }
        out
    }

    /// Exact CRT ring isomorphism $\Psi: R_{64} \xrightarrow{\sim} \K_0^8$.
    #[inline]
    pub fn r64_to_k0_slots(&self, coeff: &[u32; R64_D]) -> [Q32Ext8; R64_SLOTS] {
        let mut ntt_poly = *coeff;
        self.forward(&mut ntt_poly);
        self.r64_ntt_to_k0_slots(&ntt_poly)
    }

    /// Exact inverse CRT isomorphism $\Psi^{-1}: \K_0^8 \xrightarrow{\sim} R_{64}$ (coefficient domain).
    #[inline]
    pub fn k0_slots_to_r64(&self, slots: &[Q32Ext8; R64_SLOTS]) -> [u32; R64_D] {
        let mut ntt_poly = [0u32; R64_D];
        for s in 0..R64_SLOTS {
            let off = s * R64_SLOT_DEG;
            let uidx = &self.slot_untwist_idx[s];
            let umul = &self.slot_untwist_mul[s];
            for deg in 0..R64_SLOT_DEG {
                ntt_poly[off + uidx[deg]] = q32_mul(slots[s].c[deg], umul[deg]);
            }
        }
        self.inverse(&mut ntt_poly);
        ntt_poly
    }
}

pub fn challenge_q32_ext8(tr: &mut Transcript, label: &[u8]) -> Q32Ext8 {
    let mut xof = tr.fork_xof(label);
    let mut c = [0u32; 8];
    for limb in &mut c {
        loop {
            let v = xof.squeeze_u32();
            if v < Q32_P {
                *limb = v;
                break;
            }
        }
    }
    Q32Ext8 { c }
}

pub fn challenge_q32_ext8_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q32Ext8> {
    let mut xof = tr.fork_xof(label);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u32; 8];
        for limb in &mut c {
            loop {
                let v = xof.squeeze_u32();
                if v < Q32_P {
                    *limb = v;
                    break;
                }
            }
        }
        out.push(Q32Ext8 { c });
    }
    out
}

pub fn build_eq_table_q32_ext8_lsb(r: &[Q32Ext8]) -> Vec<Q32Ext8> {
    let mut eq = Vec::with_capacity(1usize << r.len());
    eq.push(Q32Ext8::ONE);
    for &ri in r {
        let one_m = Q32Ext8::ONE.sub(ri);
        let cur = eq.len();
        eq.resize(cur * 2, Q32Ext8::ZERO);
        for j in 0..cur {
            let v = eq[j];
            eq[j] = v.mul(one_m);
            eq[j + cur] = v.mul(ri);
        }
    }
    eq
}

#[inline]
pub fn eval_eq_q32_ext8_lsb(r: &[Q32Ext8], s: &[Q32Ext8]) -> Q32Ext8 {
    debug_assert_eq!(r.len(), s.len());
    let mut acc = Q32Ext8::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        let t0 = Q32Ext8::ONE.sub(ri).mul(Q32Ext8::ONE.sub(si));
        let t1 = ri.mul(si);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckRoundDeg2K0 {
    pub g0: Q32Ext8,
    pub g2: Q32Ext8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckProofDeg2K0 {
    pub rounds: Vec<SumcheckRoundDeg2K0>,
    pub final_a: Q32Ext8,
    pub final_b: Q32Ext8,
}

impl SumcheckProofDeg2K0 {
    pub fn wire_bytes(&self) -> usize {
        1 + (self.rounds.len() * 2 + 2) * Q32Ext8::WIRE_BYTES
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
            let g0 = Q32Ext8::read_from(r)?;
            let g2 = Q32Ext8::read_from(r)?;
            rounds.push(SumcheckRoundDeg2K0 { g0, g2 });
        }
        let final_a = Q32Ext8::read_from(r)?;
        let final_b = Q32Ext8::read_from(r)?;
        Ok(Self {
            rounds,
            final_a,
            final_b,
        })
    }
}

pub fn prove_deg2_k0(
    mut a: Vec<Q32Ext8>,
    mut b: Vec<Q32Ext8>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2K0, Vec<Q32Ext8>) {
    let n = a.len();
    assert!(n.is_power_of_two() && n >= 2 && b.len() == n);
    let mu = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(mu);
    let mut rs = Vec::with_capacity(mu);
    let mut a_buf = vec![Q32Ext8::ZERO; n / 2];
    let mut b_buf = vec![Q32Ext8::ZERO; n / 2];
    let mut cur = n;

    let eval_range =
        |a_sl: &[Q32Ext8], b_sl: &[Q32Ext8], lo: usize, hi: usize| -> (Q32Ext8, Q32Ext8) {
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() && hi.saturating_sub(lo) >= 16 {
                let mut t0 = Q32Ext8::ZERO;
                let mut t2 = Q32Ext8::ZERO;
                let mut p = lo;
                while p < hi {
                    let end = (p + 2_000_000).min(hi);
                    let (p0, p2) = unsafe {
                        crate::arch::avx512::x86::avx512_q32ext8_sc_eval(a_sl, b_sl, p, end)
                    };
                    t0 = t0.add(p0);
                    t2 = t2.add(p2);
                    p = end;
                }
                return (t0, t2);
            }
            let mut l0 = Q32Ext8::ZERO;
            let mut l2 = Q32Ext8::ZERO;
            for j in lo..hi {
                let a0 = a_sl[2 * j];
                let a1 = a_sl[2 * j + 1];
                let b0 = b_sl[2 * j];
                let b1 = b_sl[2 * j + 1];
                l0 = l0.add(a0.mul(b0));
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                l2 = l2.add(a2.mul(b2));
            }
            (l0, l2)
        };

    let fold_chunk = |src: &[Q32Ext8], dst: &mut [Q32Ext8], base: usize, ri: Q32Ext8| {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() && dst.len() >= 16 {
            unsafe {
                crate::arch::avx512::x86::avx512_q32ext8_sc_fold_slice(src, dst, base, ri);
            }
            return;
        }
        for (k, slot) in dst.iter_mut().enumerate() {
            let j = base + k;
            let x0 = src[2 * j];
            *slot = x0.add(ri.mul(src[2 * j + 1].sub(x0)));
        }
    };

    for _ in 0..mu {
        let half = cur / 2;
        let (s0, s2) = if half >= 2048 && num_threads() > 1 {
            let chunks = num_threads().min(half / 512).max(1);
            let csz = half.div_ceil(chunks);
            let parts: Vec<(Q32Ext8, Q32Ext8)> = par_map_range(chunks, |cid| {
                let lo = cid * csz;
                let hi = (lo + csz).min(half);
                eval_range(&a, &b, lo, hi)
            });
            let mut t0 = Q32Ext8::ZERO;
            let mut t2 = Q32Ext8::ZERO;
            for (p0, p2) in parts {
                t0 = t0.add(p0);
                t2 = t2.add(p2);
            }
            (t0, t2)
        } else {
            eval_range(&a, &b, 0, half)
        };
        s0.absorb_into(label, tr);
        s2.absorb_into(label, tr);
        let ri = challenge_q32_ext8(tr, label);
        rounds.push(SumcheckRoundDeg2K0 { g0: s0, g2: s2 });
        rs.push(ri);

        if half >= 2048 && num_threads() > 1 {
            let csz = (half / num_threads()).max(512);
            par_for_chunks_mut(&mut a_buf[..half], csz, |cid, dst| {
                fold_chunk(&a, dst, cid * csz, ri);
            });
            par_for_chunks_mut(&mut b_buf[..half], csz, |cid, dst| {
                fold_chunk(&b, dst, cid * csz, ri);
            });
        } else {
            fold_chunk(&a, &mut a_buf[..half], 0, ri);
            fold_chunk(&b, &mut b_buf[..half], 0, ri);
        }
        std::mem::swap(&mut a, &mut a_buf);
        std::mem::swap(&mut b, &mut b_buf);
        cur = half;
    }
    a[0].absorb_into(label, tr);
    (
        SumcheckProofDeg2K0 {
            rounds,
            final_a: a[0],
            final_b: b[0],
        },
        rs,
    )
}

pub fn verify_deg2_k0(
    claim: Q32Ext8,
    mu: usize,
    proof: &SumcheckProofDeg2K0,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Q32Ext8>, Q32Ext8, Q32Ext8), &'static str> {
    if proof.rounds.len() != mu {
        return Err("k0 sumcheck: round count mismatch");
    }
    let is_canon = |e: Q32Ext8| e.c.iter().all(|&x| x < Q32_P);
    if !is_canon(proof.final_a) || !is_canon(proof.final_b) {
        return Err("k0 sumcheck: non-canonical final element");
    }
    let inv2 = q32_inv(2);
    let mut cur = claim;
    let mut rs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        let g0 = rd.g0;
        let g2 = rd.g2;
        if !is_canon(g0) || !is_canon(g2) {
            return Err("k0 sumcheck: non-canonical round element");
        }
        let g1 = cur.sub(g0);
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q32_ext8(tr, label);
        rs.push(r);
        let c2 = g0.add(g2).sub(g1.add(g1)).scale(inv2);
        let c1 = g1.sub(g0).sub(c2);
        cur = g0.add(r.mul(c1.add(r.mul(c2))));
    }
    if proof.final_b == Q32Ext8::ZERO {
        return Err("k0 sumcheck: degenerate zero final_b");
    }
    if proof.final_a.mul(proof.final_b) != cur {
        return Err("k0 sumcheck: final product mismatch");
    }
    proof.final_a.absorb_into(label, tr);
    Ok((rs, proof.final_a, proof.final_b))
}
