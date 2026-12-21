//! Small-modulus cyclotomic ring $R_{64} = \Z_{q_{36}}\[X\]/(X^{64} + 1)$ over the 36-bit Crandall prime
//! $q_{36} = 2^{36} - 303 \equiv 17 \pmod{32}$ and its degree-4 extension field
//! $\F_{q_{36}^4} = \F_{q_{36}}\[u\]/(u^4 - 5)$ (144-bit soundness).
//!
//! Because $q_{36} \equiv 17 \pmod{32}$, $16 \mid (q_{36} - 1)$ and $32 \nmid (q_{36} - 1)$, so:
//! - $X^{64} + 1$ splits over $\F_{q_{36}}$ into 8 irreducible degree-8 factors
//!   $\prod_{j=0}^{7} (X^8 - \omega^{2j+1})$, giving $R_{64} \cong (\F_{q_{36}^8})^8$ via a 3-stage
//!   radix-2 partial NTT followed by independent degree-8 slot arithmetic.
//! - By Lyubashevsky–Seiler, every nonzero $a \in R_{64}$ with $\|a\|_\infty < q_{36}^{1/8}/\sqrt{8} \approx 8.0$
//!   is deterministically invertible in $R_{64}$. In particular, for short challenges
//!   $c \in C_{64} \subset \{-2,-1,0,1,2\}^{64}$ with $(w_1 = 32, w_2 = 10)$ and $\|c\|_{\mathrm{op}} \le 18$,
//!   every nonzero difference $c - c'$ has $\|c - c'\|_\infty \le 4 < 8.0$ and is deterministically invertible.
//! - Since $5$ is a non-square in $\F_{q_{36}}$ and $(q_{36} + 1)/2$ is odd, $u^4 - 5$ is irreducible
//!   over $\F_{q_{36}}$, providing a 144-bit sumcheck field with 18-byte canonical wire elements.

use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::error::WireError;
use crate::transcript::{FastPrng, Transcript};
use crate::wire::{ByteReader, ByteWriter};

/// 36-bit Crandall prime $q_{36} = 2^{36} - 303 \equiv 17 \pmod{32}$.
pub const Q36_P: u64 = (1u64 << 36) - 303;
/// Crandall offset $c = 2^{36} - q_{36} = 303$.
pub const Q36_C: u64 = 303;
/// Bit-width of $q_{36}$.
pub const Q36_BITS: u32 = 36;
/// Mask for the low 36 bits.
const Q36_MASK: u64 = (1u64 << 36) - 1;
/// Primitive 16-th root of unity $\omega \in \F_{q_{36}}$ ($\omega^8 \equiv -1 \pmod{q_{36}}$).
pub const Q36_OMEGA16: u64 = 56_092_626_265;
/// Non-residue $g = 5$ defining $\F_{q_{36}^4} = \F_{q_{36}}\[u\]/(u^4 - 5)$.
pub const Q36_EXT_NR: u64 = 5;

/// Ring degree $d = 64$ for $R_{64} = \Z_{q_{36}}\[X\]/(X^{64} + 1)$.
pub const R64_D: usize = 64;
/// $\log_2(64) = 6$.
pub const R64_LOG_D: usize = 6;
/// Number of degree-8 irreducible slots in $R_{64}$.
pub const R64_SLOTS: usize = 8;
/// Degree of each irreducible slot factor $X^8 - \omega_j$.
pub const R64_SLOT_DEG: usize = 8;

/// Integer ceiling of the operator norm bound enforced on [`Challenge64`].
pub const CHALLENGE64_OP_BOUND: u128 = 15;
/// Exact spectral operator norm bound $\|c\|_{\mathrm{op}} \le 14.5$ enforced on ball-sampled [`Challenge64`]
/// ($\mathcal{B}_{72} \subset \{-2,-1,0,1,2\}^{64}$, $|\mathcal{B}_{72}| = 2^{131.60}$, $p_{\mathrm{acc}} \approx 12\%$,
/// exact uniform min-entropy $\ge 128.5$ bits!).
pub const CHALLENGE64_OP_BOUND_F64: f64 = 14.5;

// =============================================================================
// 1. Base Field Arithmetic over F_{q_{36}}
// =============================================================================

#[inline(always)]
pub const fn q36_canon(x: u64) -> u64 {
    if x >= Q36_P { x - Q36_P } else { x }
}

#[inline(always)]
pub const fn q36_add(a: u64, b: u64) -> u64 {
    q36_canon(a + b)
}

#[inline(always)]
pub const fn q36_sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a + Q36_P - b }
}

#[inline(always)]
pub const fn q36_neg(a: u64) -> u64 {
    if a == 0 { 0 } else { Q36_P - a }
}

/// Fast Crandall reduction of `x < 2^{76}` modulo $q_{36} = 2^{36} - 303$.
#[inline(always)]
pub const fn q36_reduce128(x: u128) -> u64 {
    let lo = (x as u64) & Q36_MASK;
    let hi = (x >> 36) as u64;
    // t = lo + 303 * hi < 2^36 + 303 * 2^40 < 2^49
    let t = (lo as u128) + (hi as u128) * (Q36_C as u128);
    let lo2 = (t as u64) & Q36_MASK;
    let hi2 = (t >> 36) as u64; // < 2^13
    // t2 = lo2 + 303 * hi2 < 2^36 + 303 * 8192 < 2 * Q36_P
    let mut r = lo2 + hi2 * Q36_C;
    if r >= Q36_P {
        r -= Q36_P;
    }
    if r >= Q36_P {
        r -= Q36_P;
    }
    r
}

#[inline(always)]
pub const fn q36_mul(a: u64, b: u64) -> u64 {
    q36_reduce128((a as u128) * (b as u128))
}

#[inline(always)]
pub const fn q36_mul5(a: u64) -> u64 {
    // 5 * a < 5 * 2^36, reduce via Crandall fold
    let t = a * 5;
    let lo = t & Q36_MASK;
    let hi = t >> 36;
    let mut r = lo + hi * Q36_C;
    if r >= Q36_P {
        r -= Q36_P;
    }
    r
}

/// Fast Crandall reduction of a signed `i64` with `|v| < 2^{50}` modulo $q_{36} = 2^{36} - 303$.
#[inline(always)]
pub const fn q36_from_small_i64(v: i64) -> u64 {
    if v >= 0 {
        let u = v as u64;
        let lo = u & Q36_MASK;
        let hi = u >> 36;
        let t = lo + hi * Q36_C;
        let lo2 = t & Q36_MASK;
        let hi2 = t >> 36;
        let mut r = lo2 + hi2 * Q36_C;
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r >= Q36_P {
            r -= Q36_P;
        }
        r
    } else {
        let u = v.unsigned_abs();
        let lo = u & Q36_MASK;
        let hi = u >> 36;
        let t = lo + hi * Q36_C;
        let lo2 = t & Q36_MASK;
        let hi2 = t >> 36;
        let mut r = lo2 + hi2 * Q36_C;
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r >= Q36_P {
            r -= Q36_P;
        }
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_from_i64(v: i64) -> u64 {
    if v >= 0 {
        let u = v as u64;
        if u < Q36_P { u } else { u % Q36_P }
    } else {
        let u = v.unsigned_abs();
        let r = if u < Q36_P { u } else { u % Q36_P };
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_from_i128(v: i128) -> u64 {
    if v >= 0 {
        q36_reduce128(v as u128)
    } else {
        let r = q36_reduce128(v.unsigned_abs());
        if r == 0 { 0 } else { Q36_P - r }
    }
}

#[inline(always)]
pub const fn q36_to_centered_i64(v: u64) -> i64 {
    if v <= Q36_P / 2 {
        v as i64
    } else {
        -((Q36_P - v) as i64)
    }
}

pub const fn q36_pow(mut base: u64, mut exp: u64) -> u64 {
    let mut acc = 1u64;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = q36_mul(acc, base);
        }
        base = q36_mul(base, base);
        exp >>= 1;
    }
    acc
}

pub const fn q36_inv(a: u64) -> u64 {
    debug_assert!(a != 0);
    q36_pow(a, Q36_P - 2)
}

/// Signed balanced base-$2^9$ decomposition of `v in [0, Q36_P)` into `ell` digits
/// (`ell = 4` covers all 36-bit centered values with digits in `[-256, 256]`).
#[inline(always)]
pub fn gadget_decompose_q36_b9(v: u64, out: &mut [i64; 4]) {
    let mut rem = q36_to_centered_i64(v);
    for l in 0..3 {
        // Signed balanced remainder mod 512 in [-256, 255]
        let mut r = rem & 511;
        if r >= 256 {
            r -= 512;
        }
        out[l] = r;
        rem = (rem - r) >> 9;
    }
    out[3] = rem;
}

/// Signed balanced base-$2^9$ decomposition of a small integer `v` into `ell` digits (`ell in 1..=4`).
#[inline(always)]
pub fn decompose_i64_b9(v: i64, ell: usize, out: &mut [i64]) {
    debug_assert!(ell >= 1 && out.len() >= ell);
    let mut rem = v;
    for l in 0..(ell - 1) {
        let mut r = rem & 511;
        if r >= 256 {
            r -= 512;
        }
        out[l] = r;
        rem = (rem - r) >> 9;
    }
    out[ell - 1] = rem;
}

// =============================================================================
// 2. Degree-4 Extension Field F_{q_{36}^4} = F_{q_{36}}[u] / (u^4 - 5) (144-bit)
// =============================================================================

/// Element $c_0 + c_1 u + c_2 u^2 + c_3 u^3 \in \F_{q_{36}^4}$ ($u^4 = 5$).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Q36Ext4 {
    pub c: [u64; 4],
}

impl Q36Ext4 {
    pub const ZERO: Self = Self { c: [0; 4] };
    pub const ONE: Self = Self { c: [1, 0, 0, 0] };
    /// Exact canonical wire size: $4 \times 36 = 144$ bits = **18 bytes**.
    pub const WIRE_BYTES: usize = 18;

    #[inline(always)]
    pub const fn from_base(x: u64) -> Self {
        Self { c: [x, 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn from_i64(x: i64) -> Self {
        Self { c: [q36_from_i64(x), 0, 0, 0] }
    }

    #[inline(always)]
    pub const fn add(self, rhs: Self) -> Self {
        Self {
            c: [
                q36_add(self.c[0], rhs.c[0]),
                q36_add(self.c[1], rhs.c[1]),
                q36_add(self.c[2], rhs.c[2]),
                q36_add(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn sub(self, rhs: Self) -> Self {
        Self {
            c: [
                q36_sub(self.c[0], rhs.c[0]),
                q36_sub(self.c[1], rhs.c[1]),
                q36_sub(self.c[2], rhs.c[2]),
                q36_sub(self.c[3], rhs.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn neg(self) -> Self {
        Self {
            c: [
                q36_neg(self.c[0]),
                q36_neg(self.c[1]),
                q36_neg(self.c[2]),
                q36_neg(self.c[3]),
            ],
        }
    }

    #[inline(always)]
    pub const fn scale(self, s: u64) -> Self {
        Self {
            c: [
                q36_mul(self.c[0], s),
                q36_mul(self.c[1], s),
                q36_mul(self.c[2], s),
                q36_mul(self.c[3], s),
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
        self.scale(q36_from_i64(s))
    }

    #[inline(always)]
    pub const fn mul(self, rhs: Self) -> Self {
        let a = self.c;
        let b = rhs.c;
        // Products accumulated in u128 before a single Crandall reduction per lane!
        let p00 = (a[0] as u128) * (b[0] as u128);
        let p01 = (a[0] as u128) * (b[1] as u128);
        let p02 = (a[0] as u128) * (b[2] as u128);
        let p03 = (a[0] as u128) * (b[3] as u128);

        let p10 = (a[1] as u128) * (b[0] as u128);
        let p11 = (a[1] as u128) * (b[1] as u128);
        let p12 = (a[1] as u128) * (b[2] as u128);
        let p13 = (a[1] as u128) * (b[3] as u128);

        let p20 = (a[2] as u128) * (b[0] as u128);
        let p21 = (a[2] as u128) * (b[1] as u128);
        let p22 = (a[2] as u128) * (b[2] as u128);
        let p23 = (a[2] as u128) * (b[3] as u128);

        let p30 = (a[3] as u128) * (b[0] as u128);
        let p31 = (a[3] as u128) * (b[1] as u128);
        let p32 = (a[3] as u128) * (b[2] as u128);
        let p33 = (a[3] as u128) * (b[3] as u128);

        // u^4 = 5, max sum < 16 * 2^72 = 2^76, fits in q36_reduce128!
        let d0 = p00 + 5 * (p13 + p22 + p31);
        let d1 = p01 + p10 + 5 * (p23 + p32);
        let d2 = p02 + p11 + p20 + 5 * p33;
        let d3 = p03 + p12 + p21 + p30;
        Self {
            c: [
                q36_reduce128(d0),
                q36_reduce128(d1),
                q36_reduce128(d2),
                q36_reduce128(d3),
            ],
        }
    }

    pub fn absorb_into(self, label: &[u8], tr: &mut Transcript) {
        let mut buf = [0u8; 32];
        for i in 0..4 {
            buf[i * 8..(i + 1) * 8].copy_from_slice(&self.c[i].to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    /// Canonical 18-byte packing of four 36-bit limbs.
    pub fn write_to(self, w: &mut ByteWriter) {
        let b0 = self.c[0] | (self.c[1] << 36);
        let b1 = (self.c[1] >> 28) | (self.c[2] << 8) | (self.c[3] << 44);
        let b2 = (self.c[3] >> 20) as u16;
        w.write_u64(b0);
        w.write_u64(b1);
        w.write_bytes(&b2.to_le_bytes());
    }

    /// Strict canonical 18-byte reader verifying every limb `< Q36_P`.
    pub fn read_from(r: &mut ByteReader<'_>) -> Result<Self, WireError> {
        let b0 = r.read_u64()?;
        let b1 = r.read_u64()?;
        let tail = r.read_bytes(2)?;
        let b2 = u16::from_le_bytes([tail[0], tail[1]]) as u64;
        let c0 = b0 & Q36_MASK;
        let c1 = ((b0 >> 36) | (b1 << 28)) & Q36_MASK;
        let c2 = (b1 >> 8) & Q36_MASK;
        let c3 = ((b1 >> 44) | (b2 << 20)) & Q36_MASK;
        if (b2 >> 16) != 0 {
            return Err(WireError::NonZeroPadding);
        }
        if c0 >= Q36_P || c1 >= Q36_P || c2 >= Q36_P || c3 >= Q36_P {
            return Err(WireError::NonCanonicalFieldElement);
        }
        Ok(Self { c: [c0, c1, c2, c3] })
    }
}

/// Wide unreduced `i128` accumulator for inner products of small signed integers against [`Q36Ext4`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Q36Ext4Acc {
    pub c: [i128; 4],
}

impl Q36Ext4Acc {
    #[inline(always)]
    pub fn add_scaled_i64(&mut self, x: Q36Ext4, s: i64) {
        let s128 = s as i128;
        self.c[0] += (x.c[0] as i128) * s128;
        self.c[1] += (x.c[1] as i128) * s128;
        self.c[2] += (x.c[2] as i128) * s128;
        self.c[3] += (x.c[3] as i128) * s128;
    }

    #[inline(always)]
    pub fn add_ext(&mut self, x: Q36Ext4) {
        self.c[0] += x.c[0] as i128;
        self.c[1] += x.c[1] as i128;
        self.c[2] += x.c[2] as i128;
        self.c[3] += x.c[3] as i128;
    }

    #[inline(always)]
    pub fn sub_ext(&mut self, x: Q36Ext4) {
        self.c[0] -= x.c[0] as i128;
        self.c[1] -= x.c[1] as i128;
        self.c[2] -= x.c[2] as i128;
        self.c[3] -= x.c[3] as i128;
    }

    #[inline(always)]
    pub fn finish(self) -> Q36Ext4 {
        Q36Ext4 {
            c: [
                q36_from_i128(self.c[0]),
                q36_from_i128(self.c[1]),
                q36_from_i128(self.c[2]),
                q36_from_i128(self.c[3]),
            ],
        }
    }
}

/// Sample a uniform challenge in $\F_{q_{36}^4}$ from the Fiat–Shamir transcript.
pub fn challenge_q36_ext4(tr: &mut Transcript, label: &[u8]) -> Q36Ext4 {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut c = [0u64; 4];
    for limb in &mut c {
        loop {
            let v = prng.next_u64() & Q36_MASK;
            if v < Q36_P {
                *limb = v;
                break;
            }
        }
    }
    Q36Ext4 { c }
}

/// Sample a vector of `len` uniform challenges in $\F_{q_{36}^4}$.
pub fn challenge_q36_ext4_vec(tr: &mut Transcript, label: &[u8], len: usize) -> Vec<Q36Ext4> {
    let seed = tr.challenge_seed(label);
    let mut prng = FastPrng::from_seed(&seed, 0);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let mut c = [0u64; 4];
        for limb in &mut c {
            loop {
                let v = prng.next_u64() & Q36_MASK;
                if v < Q36_P {
                    *limb = v;
                    break;
                }
            }
        }
        out.push(Q36Ext4 { c });
    }
    out
}

/// Build multilinear Lagrange basis table `eq(r)` (LSB variable order: bit `i` = `r[i]`).
pub fn build_eq_table_q36_lsb(r: &[Q36Ext4]) -> Vec<Q36Ext4> {
    let mut eq = Vec::with_capacity(1usize << r.len());
    eq.push(Q36Ext4::ONE);
    for &ri in r {
        let one_m = Q36Ext4::ONE.sub(ri);
        let cur = eq.len();
        eq.resize(cur * 2, Q36Ext4::ZERO);
        for j in 0..cur {
            let v = eq[j];
            eq[j] = v.mul(one_m);
            eq[j + cur] = v.mul(ri);
        }
    }
    eq
}

/// Evaluate $\eq(\bm r, \bm s) = \prod_i ((1 - r_i)(1 - s_i) + r_i s_i)$ in $O(\ell)$ operations.
#[inline]
pub fn eval_eq_q36_lsb(r: &[Q36Ext4], s: &[Q36Ext4]) -> Q36Ext4 {
    debug_assert_eq!(r.len(), s.len());
    let mut acc = Q36Ext4::ONE;
    for (&ri, &si) in r.iter().zip(s.iter()) {
        let t0 = Q36Ext4::ONE.sub(ri).mul(Q36Ext4::ONE.sub(si));
        let t1 = ri.mul(si);
        acc = acc.mul(t0.add(t1));
    }
    acc
}

// =============================================================================
// 3. Compressed Degree-2 Sumcheck over F_{q_{36}^4} (omitting g(1))
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SumcheckRoundDeg2Q36 {
    pub g0: Q36Ext4,
    pub g2: Q36Ext4,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SumcheckProofDeg2Q36 {
    pub rounds: Vec<SumcheckRoundDeg2Q36>,
    pub final_a: Q36Ext4,
    pub final_b: Q36Ext4,
}

impl SumcheckProofDeg2Q36 {
    pub fn wire_bytes(&self) -> usize {
        1 + (self.rounds.len() * 2 + 2) * Q36Ext4::WIRE_BYTES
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
            let g0 = Q36Ext4::read_from(r)?;
            let g2 = Q36Ext4::read_from(r)?;
            rounds.push(SumcheckRoundDeg2Q36 { g0, g2 });
        }
        let final_a = Q36Ext4::read_from(r)?;
        let final_b = Q36Ext4::read_from(r)?;
        Ok(Self {
            rounds,
            final_a,
            final_b,
        })
    }
}

/// Degree-2 sumcheck prover for $\sum_{x \in \{0,1\}^\mu} a\[x\] \cdot b\[x\]$ where `a` starts as small signed integers
/// and `b` lives in $\F_{q_{36}^4}$ (LSB variable binding order: round 0 binds bit 0).
pub fn prove_deg2_q36_small(
    a_small: &[i64],
    mut b: Vec<Q36Ext4>,
    tr: &mut Transcript,
    label: &[u8],
) -> (SumcheckProofDeg2Q36, Vec<Q36Ext4>) {
    let n = b.len();
    assert!(n.is_power_of_two() && n >= 2 && a_small.len() >= n);
    let mu = n.trailing_zeros() as usize;
    let mut rounds = Vec::with_capacity(mu);
    let mut rs = Vec::with_capacity(mu);

    // Round 0: operate directly on `a_small: &[i64]` without allocating `Vec<Q36Ext4>` first!
    let half0 = n / 2;
    let (g0_0, g2_0) = if half0 >= 4096 && num_threads() > 1 {
        let chunks = num_threads().min(half0 / 1024).max(1);
        let csz = half0.div_ceil(chunks);
        let partials: Vec<(Q36Ext4, Q36Ext4)> = par_map_range(chunks, |cid| {
            let lo = cid * csz;
            let hi = (lo + csz).min(half0);
            let mut s0 = Q36Ext4Acc::default();
            let mut s2 = Q36Ext4Acc::default();
            for j in lo..hi {
                let a0 = a_small[2 * j];
                let a1 = a_small[2 * j + 1];
                let b0 = b[2 * j];
                let b1 = b[2 * j + 1];
                s0.add_scaled_i64(b0, a0);
                let a2 = 2 * a1 - a0;
                let b2 = b1.add(b1).sub(b0);
                s2.add_scaled_i64(b2, a2);
            }
            (s0.finish(), s2.finish())
        });
        let mut s0 = Q36Ext4::ZERO;
        let mut s2 = Q36Ext4::ZERO;
        for (p0, p2) in partials {
            s0 = s0.add(p0);
            s2 = s2.add(p2);
        }
        (s0, s2)
    } else {
        let mut s0 = Q36Ext4Acc::default();
        let mut s2 = Q36Ext4Acc::default();
        for j in 0..half0 {
            let a0 = a_small[2 * j];
            let a1 = a_small[2 * j + 1];
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            s0.add_scaled_i64(b0, a0);
            let a2 = 2 * a1 - a0;
            let b2 = b1.add(b1).sub(b0);
            s2.add_scaled_i64(b2, a2);
        }
        (s0.finish(), s2.finish())
    };
    g0_0.absorb_into(label, tr);
    g2_0.absorb_into(label, tr);
    let r0 = challenge_q36_ext4(tr, label);
    rounds.push(SumcheckRoundDeg2Q36 { g0: g0_0, g2: g2_0 });
    rs.push(r0);

    // Fold round 0 into `a: Vec<Q36Ext4>` and `b_next: Vec<Q36Ext4>`
    let mut a = vec![Q36Ext4::ZERO; half0];
    let mut b_next = vec![Q36Ext4::ZERO; half0];
    if half0 >= 4096 && num_threads() > 1 {
        let chunk = (half0 / num_threads()).max(1024);
        par_for_chunks_mut(&mut a, chunk, |cid, a_dst| {
            let base = cid * chunk;
            for (k, slot) in a_dst.iter_mut().enumerate() {
                let j = base + k;
                let a0 = a_small[2 * j];
                let a1 = a_small[2 * j + 1];
                *slot = Q36Ext4::from_i64(a0).add(r0.scale_i64(a1 - a0));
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
            a[j] = Q36Ext4::from_i64(a0).add(r0.scale_i64(a1 - a0));
            let b0 = b[2 * j];
            let b1 = b[2 * j + 1];
            b_next[j] = b0.add(r0.mul(b1.sub(b0)));
        }
    }
    b = b_next;

    // Rounds 1 .. mu-1
    let mut cur = half0;
    for _ in 1..mu {
        let half = cur / 2;
        let mut s0 = Q36Ext4::ZERO;
        let mut s2 = Q36Ext4::ZERO;
        if half >= 4096 && num_threads() > 1 {
            let chunks = num_threads().min(half / 1024).max(1);
            let csz = half.div_ceil(chunks);
            let partials: Vec<(Q36Ext4, Q36Ext4)> = par_map_range(chunks, |cid| {
                let lo = cid * csz;
                let hi = (lo + csz).min(half);
                let mut l0 = Q36Ext4::ZERO;
                let mut l2 = Q36Ext4::ZERO;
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
        let ri = challenge_q36_ext4(tr, label);
        rounds.push(SumcheckRoundDeg2Q36 { g0: s0, g2: s2 });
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

    let proof = SumcheckProofDeg2Q36 {
        rounds,
        final_a: a[0],
        final_b: b[0],
    };
    (proof, rs)
}

/// Degree-2 sumcheck verifier over $\F_{q_{36}^4}$ returning `(r, final_a, final_b)`.
pub fn verify_deg2_q36(
    claim: Q36Ext4,
    mu: usize,
    proof: &SumcheckProofDeg2Q36,
    tr: &mut Transcript,
    label: &[u8],
) -> Result<(Vec<Q36Ext4>, Q36Ext4, Q36Ext4), &'static str> {
    if proof.rounds.len() != mu {
        return Err("q36 sumcheck: round count mismatch");
    }
    let inv2 = q36_inv(2);
    let mut cur = claim;
    let mut rs = Vec::with_capacity(mu);
    for rd in &proof.rounds {
        let g0 = rd.g0;
        let g2 = rd.g2;
        let g1 = cur.sub(g0);
        g0.absorb_into(label, tr);
        g2.absorb_into(label, tr);
        let r = challenge_q36_ext4(tr, label);
        rs.push(r);

        // Quadratic interpolation through (0, g0), (1, g1), (2, g2):
        // g(r) = g0 + r * ( (4*g1 - 3*g0 - g2)/2 + r * (g0 - 2*g1 + g2)/2 )
        let c2 = g0.add(g2).sub(g1.add(g1)).scale(inv2);
        let c1 = g1.sub(g0).sub(c2);
        cur = g0.add(r.mul(c1.add(r.mul(c2))));
    }
    if proof.final_a.mul(proof.final_b) != cur {
        return Err("q36 sumcheck: final product mismatch");
    }
    Ok((rs, proof.final_a, proof.final_b))
}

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
        let seed = tr.challenge_seed(label);
        let mut prng = FastPrng::from_seed(&seed, 0);
        let cdf = challenge64_ball72_cdf();
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            loop {
                // Sample (w1, w2) proportional to exact type count in B_{72}
                let u = ((prng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                let pos_idx = cdf.partition_point(|&(c, _, _)| c < u).min(cdf.len() - 1);
                let (_, w1_u8, w2_u8) = cdf[pos_idx];
                let w1 = w1_u8 as usize;
                let w2 = w2_u8 as usize;
                let n_terms = w1 + w2;

                // Partial Fisher–Yates on 0..64 to pick `n_terms` distinct positions
                let mut idx = [0u8; R64_D];
                for i in 0..R64_D {
                    idx[i] = i as u8;
                }
                for i in 0..n_terms {
                    let rem = (R64_D - i) as u64;
                    let j = i + (prng.next_u64() % rem) as usize;
                    idx.swap(i, j);
                }
                let signs = prng.next_u64();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q36_field_and_ext4_wire() {
        let mut prng = FastPrng::from_seed(&[0x36u8; 32], 1);
        for _ in 0..200 {
            let a = prng.next_u64() % Q36_P;
            let b = prng.next_u64() % Q36_P;
            assert_eq!(q36_mul(a, b), (((a as u128) * (b as u128)) % (Q36_P as u128)) as u64);
            if a != 0 {
                assert_eq!(q36_mul(a, q36_inv(a)), 1);
            }
            let mut digs = [0i64; 4];
            gadget_decompose_q36_b9(a, &mut digs);
            let mut rec = 0i128;
            let mut pw = 1i128;
            for &d in &digs {
                assert!(d.abs() <= 256);
                rec += (d as i128) * pw;
                pw *= 512;
            }
            assert_eq!(q36_from_i128(rec), a);
        }

        // Q36Ext4 wire roundtrip and multiplication associativity
        let mut tr = Transcript::new(b"test_q36_ext4");
        let x = challenge_q36_ext4(&mut tr, b"x");
        let y = challenge_q36_ext4(&mut tr, b"y");
        let z = challenge_q36_ext4(&mut tr, b"z");
        assert_eq!(x.mul(y).mul(z), x.mul(y.mul(z)));
        assert_eq!(x.mul(y), y.mul(x));

        let mut w = ByteWriter::new();
        x.write_to(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), Q36Ext4::WIRE_BYTES);
        let mut r = ByteReader::new(&bytes);
        let x_dec = Q36Ext4::read_from(&mut r).unwrap();
        r.finish().unwrap();
        assert_eq!(x_dec, x);
    }

    #[test]
    fn test_partial_ntt_r64_exact_schoolbook() {
        let ntt = PartialNtt64Q36::new();
        let mut prng = FastPrng::from_seed(&[0x64u8; 32], 2);
        for _ in 0..20 {
            let mut a = [0u64; R64_D];
            let mut b = [0u64; R64_D];
            for i in 0..R64_D {
                a[i] = prng.next_u64() % Q36_P;
                b[i] = prng.next_u64() % Q36_P;
            }
            // Roundtrip forward -> inverse
            let mut rt = a;
            ntt.forward(&mut rt);
            ntt.inverse(&mut rt);
            assert_eq!(rt, a);

            // Exact negacyclic product vs schoolbook
            let fast = ntt.mul_coeff(&a, &b);
            let mut slow = [0u64; R64_D];
            for i in 0..R64_D {
                for j in 0..R64_D {
                    let p = q36_mul(a[i], b[j]);
                    if i + j < R64_D {
                        slow[i + j] = q36_add(slow[i + j], p);
                    } else {
                        slow[i + j - R64_D] = q36_sub(slow[i + j - R64_D], p);
                    }
                }
            }
            assert_eq!(fast, slow);
        }
    }

    #[test]
    fn test_challenge64_and_sumcheck_q36() {
        let mut tr = Transcript::new(b"test_c64");
        let cs = Challenge64::sample_vec(&mut tr, b"c", 8);
        let ntt = PartialNtt64Q36::new();
        let mut prng = FastPrng::from_seed(&[0x99u8; 32], 3);
        let mut src_i64 = [0i64; R64_D];
        let mut src_q36 = [0u64; R64_D];
        for i in 0..R64_D {
            src_i64[i] = ((prng.next_u64() % 257) as i64) - 128;
            src_q36[i] = q36_from_i64(src_i64[i]);
        }
        for c in &cs {
            assert!(c.operator_norm() <= CHALLENGE64_OP_BOUND_F64);
            let l2_sq: i32 = c.active_terms().iter().map(|&(_, v)| (v as i32) * (v as i32)).sum();
            assert!(l2_sq <= Challenge64::L2_SQ as i32);
            let mut dst_i64 = [0i64; R64_D];
            c.mac_i64(&mut dst_i64, &src_i64);
            let mut dst_q36 = [0u64; R64_D];
            c.mac_q36(&mut dst_q36, &src_q36);
            let prod_ntt = ntt.mul_coeff(&c.to_q36_poly(), &src_q36);
            for i in 0..R64_D {
                assert_eq!(q36_from_i64(dst_i64[i]), dst_q36[i]);
                assert_eq!(dst_q36[i], prod_ntt[i]);
            }
        }

        // Degree-2 sumcheck roundtrip over F_{q36^4}
        let n = 1024usize;
        let a: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 257) - 128).collect();
        let b: Vec<Q36Ext4> = challenge_q36_ext4_vec(&mut tr, b"b", n);
        let mut claim = Q36Ext4::ZERO;
        for i in 0..n {
            claim = claim.add(b[i].scale_i64(a[i]));
        }
        let mut tr_p = Transcript::new(b"sc_q36");
        let (proof, r_p) = prove_deg2_q36_small(&a, b.clone(), &mut tr_p, b"sc");
        let mut tr_v = Transcript::new(b"sc_q36");
        let (r_v, fa, fb) = verify_deg2_q36(claim, 10, &proof, &mut tr_v, b"sc").unwrap();
        assert_eq!(r_p, r_v);
        let eq = build_eq_table_q36_lsb(&r_v);
        let mut exp_a = Q36Ext4::ZERO;
        let mut exp_b = Q36Ext4::ZERO;
        for i in 0..n {
            exp_a = exp_a.add(eq[i].scale_i64(a[i]));
            exp_b = exp_b.add(eq[i].mul(b[i]));
        }
        assert_eq!(fa, exp_a);
        assert_eq!(fb, exp_b);

        // Wire roundtrip of sumcheck proof
        let mut w = ByteWriter::new();
        proof.write_to(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), proof.wire_bytes());
        let mut rdr = ByteReader::new(&bytes);
        let dec = SumcheckProofDeg2Q36::read_from(&mut rdr, 10).unwrap();
        rdr.finish().unwrap();
        assert_eq!(dec, proof);
    }
}
