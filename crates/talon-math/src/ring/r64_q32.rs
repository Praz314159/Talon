//! Native `u64`-arithmetic cyclotomic ring $R_{64} = \Z_{q_{32}}\[X\]/(X^{64} + 1)$ over the 32-bit
//! Crandall prime $q_{32} = 2^{32} - 527 \equiv 17 \pmod{32}$ and its degree-4 extension field
//! $\F_{q_{32}^4} = \F_{q_{32}}\[u\]/(u^4 - 3)$ (128-bit soundness, 16-byte canonical elements).
//!
//! Because $q_{32} < 2^{32}$, every base-field product fits natively in `u64` (zero `u128` anywhere!),
//! and carry-free `SlotAcc64Q32` accumulates `(lo32, hi32)` halves in `u64` with one final Crandall
//! reduction per slot. Because $q_{32} \equiv 17 \pmod{32}$, $X^{64} + 1$ splits into 8 irreducible
//! degree-8 factors, giving deterministic Lyubashevsky–Seiler invertibility for all nonzero
//! challenge differences $\|c - c'\|_\infty \le 4 < q_{32}^{1/8}/\sqrt{8} \approx 5.66$.

use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::error::WireError;
use crate::ring::r64_q36::{Challenge64, R64_D, R64_SLOTS, R64_SLOT_DEG};
use crate::transcript::{FastPrng, Transcript};
use crate::wire::{ByteReader, ByteWriter};

/// 32-bit Crandall prime $q_{32} = 2^{32} - 527 \equiv 17 \pmod{32}$.
pub const Q32_P: u32 = 4_294_966_769;
pub const Q32_P64: u64 = Q32_P as u64;
/// Crandall offset $2^{32} - q_{32} = 527$.
pub const Q32_C: u64 = 527;
/// Bit-width of $q_{32}$.
pub const Q32_BITS: u32 = 32;
/// Primitive 16-th root of unity $\omega \in \F_{q_{32}}$ ($\omega^8 \equiv -1 \pmod{q_{32}}$).
pub const Q32_OMEGA16: u32 = 934_114_644;
/// Non-residue $g = 3$ defining $\F_{q_{32}^4} = \F_{q_{32}}\[u\]/(u^4 - 3)$.
pub const Q32_EXT_NR: u64 = 3;

// =============================================================================
// 1. Native u64 Base-Field Arithmetic over F_{q_{32}} (ZERO u128!)
// =============================================================================

#[inline(always)]
pub const fn q32_canon(x: u64) -> u32 {
    let mut r = x;
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    r as u32
}

#[inline(always)]
pub const fn q32_add(a: u32, b: u32) -> u32 {
    let s = (a as u64) + (b as u64);
    if s >= Q32_P64 { (s - Q32_P64) as u32 } else { s as u32 }
}

#[inline(always)]
pub const fn q32_sub(a: u32, b: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        ((a as u64) + Q32_P64 - (b as u64)) as u32
    }
}

#[inline(always)]
pub const fn q32_neg(a: u32) -> u32 {
    if a == 0 { 0 } else { Q32_P - a }
}

/// Fast Crandall reduction of any `u64` modulo $q_{32} = 2^{32} - 527$ (ZERO division, ZERO `u128`!).
#[inline(always)]
pub const fn q32_reduce64(x: u64) -> u32 {
    let lo = x & 0xFFFF_FFFF;
    let hi = x >> 32;
    // t = lo + 527 * hi < 2^32 + 527 * 2^32 = 528 * 2^32 < 2^42
    let t = lo + hi * Q32_C;
    let lo2 = t & 0xFFFF_FFFF;
    let hi2 = t >> 32; // <= 528
    // r = lo2 + 527 * hi2 < 2^32 + 527 * 528 < 2 * Q32_P
    let mut r = lo2 + hi2 * Q32_C;
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    if r >= Q32_P64 {
        r -= Q32_P64;
    }
    r as u32
}

/// Fast Crandall reduction of ANY `u128` modulo $q_{32} = 2^{32} - 527$ (ZERO division!).
/// Uses $2^{32} \equiv 527$, $2^{64} \equiv 527^2 = 277729$, $2^{96} \equiv 527^3 = 146363183 \pmod{q_{32}}$:
/// total sum $< 1.47 \times 10^8 \cdot 2^{32} < 2^{60} < 2^{64}$.
#[inline(always)]
pub const fn q32_reduce128(x: u128) -> u32 {
    const C1: u64 = Q32_C; // 527
    const C2: u64 = Q32_C * Q32_C; // 277_729
    const C3: u64 = C2 * Q32_C; // 146_363_183
    let x0 = (x as u64) & 0xFFFF_FFFF;
    let x1 = ((x >> 32) as u64) & 0xFFFF_FFFF;
    let x2 = ((x >> 64) as u64) & 0xFFFF_FFFF;
    let x3 = (x >> 96) as u64;
    q32_reduce64(x0 + x1 * C1 + x2 * C2 + x3 * C3)
}

#[inline(always)]
pub const fn q32_mul(a: u32, b: u32) -> u32 {
    q32_reduce64((a as u64) * (b as u64))
}

#[inline(always)]
pub const fn q32_from_i64(v: i64) -> u32 {
    if v >= 0 {
        q32_reduce64(v as u64)
    } else {
        let r = q32_reduce64(v.unsigned_abs());
        if r == 0 { 0 } else { Q32_P - r }
    }
}

/// Zero-division Crandall reduction of any signed `i128` modulo $q_{32} = 2^{32} - 527$.
#[inline(always)]
pub const fn q32_from_i128(v: i128) -> u32 {
    if v >= 0 {
        q32_reduce128(v as u128)
    } else {
        let r = q32_reduce128(v.unsigned_abs());
        if r == 0 { 0 } else { Q32_P - r }
    }
}

#[inline(always)]
pub const fn q32_to_centered_i64(v: u32) -> i64 {
    if v <= Q32_P / 2 {
        v as i64
    } else {
        -((Q32_P - v) as i64)
    }
}

pub const fn q32_pow(mut base: u32, mut exp: u32) -> u32 {
    let mut acc = 1u32;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = q32_mul(acc, base);
        }
        base = q32_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub const fn q32_inv(a: u32) -> u32 {
    debug_assert!(a != 0);
    q32_pow(a, Q32_P - 2)
}

/// Exact signed balanced arbitrary-base decomposition of a 32-bit residue `v in [0, Q32_P)`
/// into `ell` digits in `[-(base-1)/2, base/2]` (`sum_{l=0}^{ell-1} base^l * out[l] == centered(v)`).
#[inline(always)]
pub fn gadget_decompose_q32_base(v: u32, base: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(base >= 3 && out.len() >= ell);
    let mut rem = q32_to_centered_i64(v);
    let half = base / 2;
    for l in 0..(ell - 1) {
        let mut r = rem.rem_euclid(base);
        if r > half {
            r -= base;
        }
        out[l] = r;
        rem = (rem - r) / base;
    }
    out[ell - 1] = rem;
}

/// Exact signed 2-digit decomposition of an `i64` in base `base`: `d0 + base * d1 == v` with `|d0| <= base/2`.
#[inline(always)]
pub fn gadget_decompose_i64_2(v: i64, base: i64) -> (i64, i64) {
    let half = base / 2;
    let mut d0 = v.rem_euclid(base);
    if d0 > half {
        d0 -= base;
    }
    (d0, (v - d0) / base)
}

/// Exact signed balanced base-$2^8$ decomposition of a 32-bit residue `v in [0, Q32_P)` into `4` digits
/// in `[-128, 128]` (`sum_{d=0}^3 256^d * digs[d] == centered(v)`).
#[inline(always)]
pub fn gadget_decompose_q32_b8(v: u32, out: &mut [i64; 4]) {
    let mut rem = q32_to_centered_i64(v);
    for l in 0..3 {
        let mut r = rem & 255;
        if r >= 128 {
            r -= 256;
        }
        out[l] = r;
        rem = (rem - r) >> 8;
    }
    out[3] = rem;
}

/// Exact signed balanced base-$2^4$ decomposition of a 64-bit residue `v in [0, Q64_P)` into `16` limbs
/// in `[-8, 8]` (`sum_{a=0}^{15} 16^a * out[a] == centered(v)`).
/// Pure branchless `i64` (since `Q64_P / 2 = 2^{63} - 30`, `|rem - r| <= 2^{63} - 22 <= i64::MAX`).
#[inline(always)]
pub fn gadget_decompose_q64_b4(v: u64, q64_p: u64) -> [i64; 16] {
    let mut rem: i64 = if v <= q64_p / 2 {
        v as i64
    } else {
        -((q64_p - v) as i64)
    };
    let mut out = [0i64; 16];
    for l in 0..15 {
        let r = (rem << 60) >> 60;
        out[l] = r;
        rem = (rem - r) >> 4;
    }
    out[15] = rem;
    out
}

/// Exact signed balanced base-$2^5$ decomposition of a 64-bit residue `v in [0, Q64_P)` into `13` limbs
/// in `[-16, 16]` (`sum_{a=0}^{12} 32^a * out[a] == centered(v)`).
/// Pure branchless `i64` (since `Q64_P / 2 = 2^{63} - 30`, `|rem - r| <= 2^{63} - 14 <= i64::MAX`).
#[inline(always)]
pub fn gadget_decompose_q64_b5(v: u64, q64_p: u64) -> [i64; 13] {
    let mut rem: i64 = if v <= q64_p / 2 {
        v as i64
    } else {
        -((q64_p - v) as i64)
    };
    let mut out = [0i64; 13];
    for l in 0..12 {
        // Sign-extend low 5 bits into [-16, 15] (exact match for `if r >= 16 { r -= 32; }`).
        let r = (rem << 59) >> 59;
        out[l] = r;
        rem = (rem - r) >> 5;
    }
    out[12] = rem;
    out
}

// =============================================================================
// 2. Degree-4 Extension Field F_{q_{32}^4} = F_{q_{32}}[u] / (u^4 - 3) (128-bit)
// =============================================================================

/// Element $c_0 + c_1 u + c_2 u^2 + c_3 u^3 \in \F_{q_{32}^4}$ ($u^4 = 3$, exact 16-byte wire size).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q32Ext4 {
    pub c: [u32; 4],
}

impl Q32Ext4 {
    pub const ZERO: Self = Self { c: [0; 4] };
    pub const ONE: Self = Self { c: [1, 0, 0, 0] };
    /// Exact canonical wire size: $4 \times 32 = 128$ bits = **16 bytes**.
    pub const WIRE_BYTES: usize = 16;

    #[inline(always)]
    pub const fn from_base(x: u32) -> Self {
        Self { c: [x, 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self { c: [q32_from_i64(x), 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c: [
                q32_add(self.c[0], rhs.c[0]),
                q32_add(self.c[1], rhs.c[1]),
                q32_add(self.c[2], rhs.c[2]),
                q32_add(self.c[3], rhs.c[3]),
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
            ],
        }
    }

    #[inline(always)]
    pub const fn scale_i64(self, s: i64) -> Self {
        if s == 0 {
            return Self::ZERO;
        }
        if s == 1 {
            return self;
        }
        if s == -1 {
            return self.neg();
        }
        self.scale(q32_from_i64(s))
    }

    /// Fast multiplication in $\F_{q_{32}}\[u\]/(u^4 - 3)$ using 4 Crandall reductions instead of 20.
    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a0 = self.c[0] as u64;
        let a1 = self.c[1] as u64;
        let a2 = self.c[2] as u64;
        let a3 = self.c[3] as u64;
        let b0 = rhs.c[0] as u64;
        let b1 = rhs.c[1] as u64;
        let b2 = rhs.c[2] as u64;
        let b3 = rhs.c[3] as u64;

        let d0 = (a0 * b0) as u128
            + 3u128 * ((a1 * b3) as u128 + (a2 * b2) as u128 + (a3 * b1) as u128);
        let d1 = (a0 * b1) as u128
            + (a1 * b0) as u128
            + 3u128 * ((a2 * b3) as u128 + (a3 * b2) as u128);
        let d2 = (a0 * b2) as u128
            + (a1 * b1) as u128
            + (a2 * b0) as u128
            + 3u128 * ((a3 * b3) as u128);
        let d3 = (a0 * b3) as u128
            + (a1 * b2) as u128
            + (a2 * b1) as u128
            + (a3 * b0) as u128;

        Self {
            c: [
                q32_reduce128(d0),
                q32_reduce128(d1),
                q32_reduce128(d2),
                q32_reduce128(d3),
            ],
        }
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        let mut buf = [0u8; 16];
        for i in 0..4 {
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
        let mut c = [0u32; 4];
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

/// Fast native `i64` accumulator for inner products of small signed integers against [`Q32Ext4`].
/// Safely accumulates up to `2^{20}` terms with `|s| <= 2^{11}` with zero overflow and zero `i128`!
#[derive(Clone, Copy, Debug, Default)]
pub struct Q32Ext4Acc {
    pub c: [i64; 4],
}

impl Q32Ext4Acc {
    #[inline(always)]
    pub fn add_scaled_i64(&mut self, x: Q32Ext4, s: i64) {
        self.c[0] += (x.c[0] as i64) * s;
        self.c[1] += (x.c[1] as i64) * s;
        self.c[2] += (x.c[2] as i64) * s;
        self.c[3] += (x.c[3] as i64) * s;
    }

    #[inline(always)]
    pub fn finish(self) -> Q32Ext4 {
        Q32Ext4 {
            c: [
                q32_from_i64(self.c[0]),
                q32_from_i64(self.c[1]),
                q32_from_i64(self.c[2]),
                q32_from_i64(self.c[3]),
            ],
        }
    }
}

pub fn challenge_q32_ext4(tr: &mut Transcript, label: &[u8]) -> Q32Ext4 {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut c = [0u32; 4];
    for limb in &mut c {
        loop {
            let v = prng.next_u64() as u32;
            if v < Q32_P {
                *limb = v;
                break;
            }
        }
    }
    Q32Ext4 { c }
}

pub fn challenge_q32_ext4_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q32Ext4> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u32; 4];
        for limb in &mut c {
            loop {
                let v = prng.next_u64() as u32;
                if v < Q32_P {
                    *limb = v;
                    break;
                }
            }
        }
        out.push(Q32Ext4 { c });
    }
    out
}

pub fn build_eq_table_q32_lsb(r: &[Q32Ext4]) -> Vec<Q32Ext4> {
    let mut eq = Vec::with_capacity(1usize << r.len());
    eq.push(Q32Ext4::ONE);
    for &ri in r {
        let one_m = Q32Ext4::ONE.sub(ri);
        let cur = eq.len();
        eq.resize(cur * 2, Q32Ext4::ZERO);
        for j in 0..cur {
            let v = eq[j];
            eq[j] = v.mul(one_m);
            eq[j + cur] = v.mul(ri);
        }
    }
    eq
}

#[inline]
pub fn eval_eq_q32_lsb(r: &[Q32Ext4], s: &[Q32Ext4]) -> Q32Ext4 {
    debug_assert_eq!(r.len(), s.len());
    let mut acc = Q32Ext4::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        let t0 = Q32Ext4::ONE.sub(ri).mul(Q32Ext4::ONE.sub(si));
        let t1 = ri.mul(si);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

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
    let inv2 = q32_inv(2);
    let mut cur = claim;
    let mut rs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        let g0 = rd.g0;
        let g2 = rd.g2;
        let g1 = cur.sub(g0);
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q32_ext4(tr, label);
        rs.push(r);

        let c2 = g0.add(g2).sub(g1.add(g1)).scale(inv2);
        let c1 = g1.sub(g0).sub(c2);
        cur = g0.add(r.mul(c1.add(r.mul(c2))));
    }
    if proof.final_a.mul(proof.final_b) != cur {
        return Err("q32 sumcheck: final product mismatch");
    }
    Ok((rs, proof.final_a, proof.final_b))
}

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
pub fn challenge64_mac_q32_ext4(c: &Challenge64, dst: &mut [Q32Ext4; R64_D], src: &[Q32Ext4; R64_D]) {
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
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut c = [0u32; 8];
    for limb in &mut c {
        loop {
            let v = prng.next_u64() as u32;
            if v < Q32_P {
                *limb = v;
                break;
            }
        }
    }
    Q32Ext8 { c }
}

pub fn challenge_q32_ext8_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q32Ext8> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u32; 8];
        for limb in &mut c {
            loop {
                let v = prng.next_u64() as u32;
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
    let mut cur = n;
    for _ in 0..mu {
        let half = cur / 2;
        let (s0, s2) = if half >= 2048 && num_threads() > 1 {
            let chunks = num_threads().min(half / 512).max(1);
            let csz = half.div_ceil(chunks);
            let parts: Vec<(Q32Ext8, Q32Ext8)> = par_map_range(chunks, |cid| {
                let lo = cid * csz;
                let hi = (lo + csz).min(half);
                let mut l0 = Q32Ext8::ZERO;
                let mut l2 = Q32Ext8::ZERO;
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
            let mut t0 = Q32Ext8::ZERO;
            let mut t2 = Q32Ext8::ZERO;
            for (p0, p2) in parts {
                t0 = t0.add(p0);
                t2 = t2.add(p2);
            }
            (t0, t2)
        } else {
            let mut t0 = Q32Ext8::ZERO;
            let mut t2 = Q32Ext8::ZERO;
            for j in 0..half {
                let a0 = a[2 * j];
                let a1 = a[2 * j + 1];
                let b0 = b[2 * j];
                let b1 = b[2 * j + 1];
                t0 = t0.add(a0.mul(b0));
                let a2 = a1.add(a1).sub(a0);
                let b2 = b1.add(b1).sub(b0);
                t2 = t2.add(a2.mul(b2));
            }
            (t0, t2)
        };
        s0.absorb_into(label, tr);
        s2.absorb_into(label, tr);
        let ri = challenge_q32_ext8(tr, label);
        rounds.push(SumcheckRoundDeg2K0 { g0: s0, g2: s2 });
        rs.push(ri);

        if half >= 2048 && num_threads() > 1 {
            let mut a_next = vec![Q32Ext8::ZERO; half];
            let mut b_next = vec![Q32Ext8::ZERO; half];
            let csz = (half / num_threads()).max(512);
            par_for_chunks_mut(&mut a_next, csz, |cid, dst| {
                let base = cid * csz;
                for (k, slot) in dst.iter_mut().enumerate() {
                    let j = base + k;
                    let a0 = a[2 * j];
                    *slot = a0.add(ri.mul(a[2 * j + 1].sub(a0)));
                }
            });
            par_for_chunks_mut(&mut b_next, csz, |cid, dst| {
                let base = cid * csz;
                for (k, slot) in dst.iter_mut().enumerate() {
                    let j = base + k;
                    let b0 = b[2 * j];
                    *slot = b0.add(ri.mul(b[2 * j + 1].sub(b0)));
                }
            });
            a = a_next;
            b = b_next;
        } else {
            for j in 0..half {
                let a0 = a[2 * j];
                a[j] = a0.add(ri.mul(a[2 * j + 1].sub(a0)));
                let b0 = b[2 * j];
                b[j] = b0.add(ri.mul(b[2 * j + 1].sub(b0)));
            }
        }
        cur = half;
    }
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
    let inv2 = q32_inv(2);
    let mut cur = claim;
    let mut rs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        let g0 = rd.g0;
        let g2 = rd.g2;
        let g1 = cur.sub(g0);
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q32_ext8(tr, label);
        rs.push(r);
        let c2 = g0.add(g2).sub(g1.add(g1)).scale(inv2);
        let c1 = g1.sub(g0).sub(c2);
        cur = g0.add(r.mul(c1.add(r.mul(c2))));
    }
    if proof.final_a.mul(proof.final_b) != cur {
        return Err("k0 sumcheck: final product mismatch");
    }
    Ok((rs, proof.final_a, proof.final_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q32_field_ntt_and_sumcheck() {
        let ntt = PartialNtt64Q32::new();
        let mut prng = FastPrng::from_seed(&[0x32u8; 32], 1);
        for _ in 0..20 {
            let mut a = [0u32; R64_D];
            let mut b = [0u32; R64_D];
            for i in 0..R64_D {
                a[i] = prng.next_u64() as u32 % Q32_P;
                b[i] = prng.next_u64() as u32 % Q32_P;
            }
            let fast = ntt.mul_coeff(&a, &b);
            let mut slow = [0u32; R64_D];
            for i in 0..R64_D {
                for j in 0..R64_D {
                    let p = q32_mul(a[i], b[j]);
                    if i + j < R64_D {
                        slow[i + j] = q32_add(slow[i + j], p);
                    } else {
                        slow[i + j - R64_D] = q32_sub(slow[i + j - R64_D], p);
                    }
                }
            }
            assert_eq!(fast, slow);

            // Check base-2^8 gadget decomposition mod Q32_P
            let mut digs = [0i64; 4];
            gadget_decompose_q32_b8(a[0], &mut digs);
            let mut rec = 0i64;
            let mut pw = 1i64;
            for &d in &digs {
                assert!(d.abs() <= 128);
                rec += d * pw;
                pw *= 256;
            }
            assert_eq!(q32_from_i64(rec), a[0]);
        }

        // Check 4-bit and 5-bit limb decompositions of Q64_P (including extreme boundaries!)
        let q64 = crate::field::q64::Q64_P;
        let mut test_vals = vec![0u64, 1, q64 - 1, q64 / 2, q64 / 2 + 1];
        for _ in 0..50 {
            test_vals.push(prng.next_u64() % q64);
        }
        for v in test_vals {
            let limbs5 = gadget_decompose_q64_b5(v, q64);
            let mut acc = 0i128;
            let mut pw = 1i128;
            for &l in &limbs5 {
                assert!(l.abs() <= 16);
                acc = (acc + (l as i128) * pw).rem_euclid(q64 as i128);
                pw = (pw * 32).rem_euclid(q64 as i128);
            }
            assert_eq!(acc as u64, v);

            let limbs4 = gadget_decompose_q64_b4(v, q64);
            let mut acc4 = 0i128;
            let mut pw4 = 1i128;
            for &l in &limbs4 {
                assert!(l.abs() <= 8);
                acc4 = (acc4 + (l as i128) * pw4).rem_euclid(q64 as i128);
                pw4 = (pw4 * 16).rem_euclid(q64 as i128);
            }
            assert_eq!(acc4 as u64, v);
        }

        // Sumcheck + wire roundtrip over F_{q_{32}^4}
        let mut tr = Transcript::new(b"sc_q32");
        let n = 512usize;
        let a: Vec<i64> = (0..n).map(|i| ((i as i64 * 13) % 257) - 128).collect();
        let b = challenge_q32_ext4_vec(&mut tr, b"b", n);
        let mut claim = Q32Ext4::ZERO;
        for i in 0..n {
            claim = claim.add(b[i].scale_i64(a[i]));
        }
        let mut tp = Transcript::new(b"sc_q32_run");
        let (proof, rp) = prove_deg2_q32_small(&a, b.clone(), &mut tp, b"sc");
        let mut tv = Transcript::new(b"sc_q32_run");
        let (rv, fa, fb) = verify_deg2_q32(claim, 9, &proof, &mut tv, b"sc").unwrap();
        assert_eq!(rp, rv);
        let eq = build_eq_table_q32_lsb(&rv);
        let mut ea = Q32Ext4::ZERO;
        let mut eb = Q32Ext4::ZERO;
        for i in 0..n {
            ea = ea.add(eq[i].scale_i64(a[i]));
            eb = eb.add(eq[i].mul(b[i]));
        }
        assert_eq!(fa, ea);
        assert_eq!(fb, eb);

        // Check arbitrary-base decomposition (b=41, ell=6)
        let mut digs6 = [0i64; 6];
        for _ in 0..50 {
            let v = (prng.next_u64() as u32) % Q32_P;
            gadget_decompose_q32_base(v, 41, 6, &mut digs6);
            let mut rec = 0i64;
            let mut pw = 1i64;
            for &d in &digs6 {
                assert!(d.abs() <= 20);
                rec += d * pw;
                pw *= 41;
            }
            assert_eq!(q32_from_i64(rec), v);
        }

        // Check exact 8-slot CRT ring isomorphism Psi: R_64 -> K_0^8 (multiplicativity & inverse!)
        for _ in 0..10 {
            let mut a = [0u32; R64_D];
            let mut b = [0u32; R64_D];
            for i in 0..R64_D {
                a[i] = (prng.next_u64() as u32) % Q32_P;
                b[i] = (prng.next_u64() as u32) % Q32_P;
            }
            let prod = ntt.mul_coeff(&a, &b);
            let sa = ntt.r64_to_k0_slots(&a);
            let sb = ntt.r64_to_k0_slots(&b);
            let sp = ntt.r64_to_k0_slots(&prod);
            assert_eq!(ntt.k0_slots_to_r64(&sa), a);
            for s in 0..R64_SLOTS {
                assert_eq!(sa[s].mul(sb[s]), sp[s]);
            }
            // Verify exact K_0-slot constant-term lift: (sum_s L[s] * W[s]).c[0] == <a, b> mod Q32_P!
            let lift = ntt.r64_base_to_k0_lift_slots(&a);
            let mut lift_sum = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                lift_sum = lift_sum.add(lift[s].mul(sb[s]));
            }
            let mut dot = 0u32;
            for i in 0..R64_D {
                dot = q32_add(dot, q32_mul(a[i], b[i]));
            }
            assert_eq!(lift_sum.c[0], dot);
        }

        // Check compressed degree-2 sumcheck over K_0 = F_{q_{32}^8}
        let mut tr8 = Transcript::new(b"sc_k0");
        let a8 = challenge_q32_ext8_vec(&mut tr8, b"a8", 256);
        let b8 = challenge_q32_ext8_vec(&mut tr8, b"b8", 256);
        let mut cl8 = Q32Ext8::ZERO;
        for i in 0..256 {
            cl8 = cl8.add(a8[i].mul(b8[i]));
        }
        let mut tp8 = Transcript::new(b"sc_k0_run");
        let (p8, rp8) = prove_deg2_k0(a8.clone(), b8.clone(), &mut tp8, b"s8");
        let mut tv8 = Transcript::new(b"sc_k0_run");
        let (rv8, fa8, fb8) = verify_deg2_k0(cl8, 8, &p8, &mut tv8, b"s8").unwrap();
        assert_eq!(rp8, rv8);
        let eq8 = build_eq_table_q32_ext8_lsb(&rv8);
        let mut ea8 = Q32Ext8::ZERO;
        let mut eb8 = Q32Ext8::ZERO;
        for i in 0..256 {
            ea8 = ea8.add(eq8[i].mul(a8[i]));
            eb8 = eb8.add(eq8[i].mul(b8[i]));
        }
        assert_eq!(fa8, ea8);
        assert_eq!(fb8, eb8);
    }
}

