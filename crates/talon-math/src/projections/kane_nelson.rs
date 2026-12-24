//! Hardware-accelerated unstructured Kane–Nelson `KN(32, 32)` sparse JL projections
//! (1-level flat and 2-level composed `O(sqrt(N))`-verifiable projections over `Z` and `F_{q^2}`).

use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
#[cfg(target_arch = "x86_64")]
use crate::field::q64::q_neg;
use crate::field::q64::{Q64_P, Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb, q_reduce128};
use crate::ring::r64_q36::{Q36Ext4, Q36Ext4Acc, build_eq_table_q36_lsb, q36_from_small_i64};
use crate::transcript::Transcript;
use crate::wire::packed_signed_bytes;

#[inline(always)]
fn q_reduce_i128(v: i128) -> u64 {
    if v >= 0 {
        q_reduce128(v as u128)
    } else {
        let r = q_reduce128(v.unsigned_abs());
        if r == 0 { 0 } else { Q64_P - r }
    }
}

/// Number of hash blocks `s = 32` in `KN(32, 32)`.
pub const KN_S: usize = 32;
/// Buckets per block `B = 32` in `KN(32, 32)`.
pub const KN_B: usize = 32;
/// Output dimension `n_out = s * B = 1024`.
pub const KN_OUT: usize = KN_S * KN_B;
/// Exact completeness factor `||Pi w||_2 <= 10 * ||w||_2` (Theorem 3.7).
pub const KN_COMPLETENESS_FACTOR: u128 = 10;
/// Exact soundness slack `||w*||_2 <= 5 * beta` for 1-level `KN(32, 32)`.
pub const KN_SOUNDNESS_FACTOR: u128 = 5;

/// Checked squared Euclidean norm `||v||_2^2` in `u128`, returning `None` on overflow
/// (automatically parallelized across chunks for large vectors `v.len() >= 65536`).
#[inline]
pub fn checked_l2_norm_sq_i64(v: &[i64]) -> Option<u128> {
    if v.len() >= 65_536 && num_threads() > 1 {
        let nt = num_threads();
        let blk = v.len().div_ceil(nt);
        let parts: Vec<Option<u128>> = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(v.len());
            if lo >= hi {
                return Some(0u128);
            }
            let mut s = 0u128;
            for &x in &v[lo..hi] {
                let a = x.unsigned_abs() as u128;
                s = s.checked_add(a * a)?;
            }
            Some(s)
        });
        let mut tot = 0u128;
        for p in parts {
            tot = tot.checked_add(p?)?;
        }
        return Some(tot);
    }
    let mut s = 0u128;
    for &x in v {
        let a = x.unsigned_abs() as u128;
        s = s.checked_add(a * a)?;
    }
    Some(s)
}

/// Checked squared Euclidean norm `||v||_2^2` for compact `i16` witnesses (`u64` inner loop, zero overflow).
#[inline]
pub fn checked_l2_norm_sq_i16(v: &[i16]) -> Option<u128> {
    if v.len() >= 65_536 && num_threads() > 1 {
        let nt = num_threads();
        let blk = v.len().div_ceil(nt);
        let parts: Vec<u128> = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(v.len());
            let mut s = 0u64;
            for &x in &v[lo..hi] {
                let a = x as i64;
                s = s.wrapping_add((a * a) as u64);
            }
            s as u128
        });
        let mut tot = 0u128;
        for p in parts {
            tot = tot.checked_add(p)?;
        }
        return Some(tot);
    }
    let mut s = 0u128;
    for &x in v {
        let a = x as i64;
        s += (a * a) as u128;
    }
    Some(s)
}

/// Checked squared Euclidean norm `||v||_2^2` for compact `i8` witnesses (`u64` inner loop, zero overflow).
#[inline]
pub fn checked_l2_norm_sq_i8(v: &[i8]) -> Option<u128> {
    if v.len() >= 65_536 && num_threads() > 1 {
        let nt = num_threads();
        let blk = v.len().div_ceil(nt);
        let parts: Vec<u128> = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(v.len());
            let mut s = 0u64;
            for &x in &v[lo..hi] {
                let a = x as i64;
                s = s.wrapping_add((a * a) as u64);
            }
            s as u128
        });
        let mut tot = 0u128;
        for p in parts {
            tot = tot.checked_add(p)?;
        }
        return Some(tot);
    }
    let mut s = 0u128;
    for &x in v {
        let a = x as i64;
        s += (a * a) as u128;
    }
    Some(s)
}

/// Infinity norm `max_i |v_i|` in `u64`.
#[inline]
pub fn linf_norm_i64(v: &[i64]) -> u64 {
    let mut m = 0u64;
    for &x in v {
        let a = x.unsigned_abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Squared Euclidean norm `||v||_2^2` in `u128` (panics on overflow; verifiers must use [`checked_l2_norm_sq_i64`]).
#[inline]
pub fn l2_norm_sq_i64(v: &[i64]) -> u128 {
    checked_l2_norm_sq_i64(v).expect("l2_norm_sq_i64: u128 overflow")
}

/// Exact unstructured `KN(32, 32)` matrix (`s = 32`, `B = 32`, `n_out = 1024`),
/// streamed deterministically from a 32-byte Fiat–Shamir seed with ZERO heap matrix storage!
#[derive(Clone, Debug)]
pub struct Kn32x32 {
    pub seed: [u8; 32],
    pub active_len: usize,
}

impl Kn32x32 {
    pub fn sample(tr: &mut Transcript, label: &[u8], active_len: usize) -> Self {
        let seed = tr.challenge_seed(label);
        Self { seed, active_len }
    }

    /// Generate 3 packed `u64` words (192 bits = 32 buckets x (5-bit slot + 1-bit sign))
    /// for coordinate `x`, using fast splitmix64 keyed by `(k0, k1, x)`.
    #[inline(always)]
    fn col_words(k0: u64, k1: u64, x: u64) -> (u64, u64, u64) {
        #[inline(always)]
        fn mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        let base = x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0;
        let w0 = mix(base);
        let w1 = mix(base.wrapping_add(k1 | 1));
        let w2 = mix(base.wrapping_add((k1 ^ 0xA076_1D64_78BD_642F) | 1));
        (w0, w1, w2)
    }

    #[inline(always)]
    fn keys(&self) -> (u64, u64) {
        let k0 = u64::from_le_bytes(self.seed[0..8].try_into().unwrap())
            ^ u64::from_le_bytes(self.seed[24..32].try_into().unwrap());
        let k1 = u64::from_le_bytes(self.seed[8..16].try_into().unwrap())
            ^ u64::from_le_bytes(self.seed[16..24].try_into().unwrap());
        (k0, k1)
    }

    /// Prover: compute exact `y = Pi * w in Z^{1024}` (parallelized across chunks of `w[..active_len]`,
    /// treating indices beyond `w.len()` as implicit zeros).
    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        let n = self.active_len.min(w.len());
        let (k0, k1) = self.keys();
        const CHUNK: usize = 8192;
        let n_chunks = n.div_ceil(CHUNK);

        let partials: Vec<[i128; KN_OUT]> = if n_chunks >= 2 {
            par_map_range(n_chunks, |ci| {
                let start = ci * CHUNK;
                let end = (start + CHUNK).min(n);
                let mut loc = [0i128; KN_OUT];
                for x in start..end {
                    let v = w[x];
                    if v == 0 {
                        continue;
                    }
                    let vi = v as i128;
                    let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x as u64);
                    for b in 0..10 {
                        let idx = (b << 5) | ((w0 & 31) as usize);
                        let m = -(((w0 >> 5) & 1) as i128);
                        loc[idx] += (vi ^ m).wrapping_sub(m);
                        w0 >>= 6;
                    }
                    for b in 10..20 {
                        let idx = (b << 5) | ((w1 & 31) as usize);
                        let m = -(((w1 >> 5) & 1) as i128);
                        loc[idx] += (vi ^ m).wrapping_sub(m);
                        w1 >>= 6;
                    }
                    for b in 20..30 {
                        let idx = (b << 5) | ((w2 & 31) as usize);
                        let m = -(((w2 >> 5) & 1) as i128);
                        loc[idx] += (vi ^ m).wrapping_sub(m);
                        w2 >>= 6;
                    }
                    let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
                    let i30 = (30 << 5) | ((rem & 31) as usize);
                    let m30 = -(((rem >> 5) & 1) as i128);
                    loc[i30] += (vi ^ m30).wrapping_sub(m30);
                    let rem2 = rem >> 6;
                    let i31 = (31 << 5) | ((rem2 & 31) as usize);
                    let m31 = -(((rem2 >> 5) & 1) as i128);
                    loc[i31] += (vi ^ m31).wrapping_sub(m31);
                }
                loc
            })
        } else {
            let mut loc = [0i128; KN_OUT];
            for x in 0..n {
                let v = w[x];
                if v == 0 {
                    continue;
                }
                let vi = v as i128;
                let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x as u64);
                for b in 0..10 {
                    let idx = (b << 5) | ((w0 & 31) as usize);
                    let m = -(((w0 >> 5) & 1) as i128);
                    loc[idx] += (vi ^ m).wrapping_sub(m);
                    w0 >>= 6;
                }
                for b in 10..20 {
                    let idx = (b << 5) | ((w1 & 31) as usize);
                    let m = -(((w1 >> 5) & 1) as i128);
                    loc[idx] += (vi ^ m).wrapping_sub(m);
                    w1 >>= 6;
                }
                for b in 20..30 {
                    let idx = (b << 5) | ((w2 & 31) as usize);
                    let m = -(((w2 >> 5) & 1) as i128);
                    loc[idx] += (vi ^ m).wrapping_sub(m);
                    w2 >>= 6;
                }
                let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
                let i30 = (30 << 5) | ((rem & 31) as usize);
                let m30 = -(((rem >> 5) & 1) as i128);
                loc[i30] += (vi ^ m30).wrapping_sub(m30);
                let rem2 = rem >> 6;
                let i31 = (31 << 5) | ((rem2 & 31) as usize);
                let m31 = -(((rem2 >> 5) & 1) as i128);
                loc[i31] += (vi ^ m31).wrapping_sub(m31);
            }
            vec![loc]
        };

        let mut tot = [0i128; KN_OUT];
        for p in partials {
            for i in 0..KN_OUT {
                tot[i] += p[i];
            }
        }
        let mut out = vec![0i64; KN_OUT];
        for i in 0..KN_OUT {
            out[i] = i64::try_from(tot[i]).expect("Kn32x32::apply_i64: accumulator overflowed i64");
        }
        out
    }

    #[inline(always)]
    fn col_dot_eta(
        k0: u64,
        k1: u64,
        x: u64,
        eta0: &[i128; KN_OUT],
        eta1: &[i128; KN_OUT],
    ) -> Q64Ext {
        let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x);
        let mut s0 = 0i128;
        let mut s1 = 0i128;
        for b in 0..10 {
            let idx = (b << 5) | ((w0 & 31) as usize);
            let m = -(((w0 >> 5) & 1) as i128);
            s0 += (eta0[idx] ^ m).wrapping_sub(m);
            s1 += (eta1[idx] ^ m).wrapping_sub(m);
            w0 >>= 6;
        }
        for b in 10..20 {
            let idx = (b << 5) | ((w1 & 31) as usize);
            let m = -(((w1 >> 5) & 1) as i128);
            s0 += (eta0[idx] ^ m).wrapping_sub(m);
            s1 += (eta1[idx] ^ m).wrapping_sub(m);
            w1 >>= 6;
        }
        for b in 20..30 {
            let idx = (b << 5) | ((w2 & 31) as usize);
            let m = -(((w2 >> 5) & 1) as i128);
            s0 += (eta0[idx] ^ m).wrapping_sub(m);
            s1 += (eta1[idx] ^ m).wrapping_sub(m);
            w2 >>= 6;
        }
        let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
        let i30 = (30 << 5) | ((rem & 31) as usize);
        let m30 = -(((rem >> 5) & 1) as i128);
        s0 += (eta0[i30] ^ m30).wrapping_sub(m30);
        s1 += (eta1[i30] ^ m30).wrapping_sub(m30);
        let rem2 = rem >> 6;
        let i31 = (31 << 5) | ((rem2 & 31) as usize);
        let m31 = -(((rem2 >> 5) & 1) as i128);
        s0 += (eta0[i31] ^ m31).wrapping_sub(m31);
        s1 += (eta1[i31] ^ m31).wrapping_sub(m31);
        Q64Ext {
            c0: q_reduce_i128(s0),
            c1: q_reduce_i128(s1),
        }
    }

    /// Branchless L1-cached serial `apply_i64` (used inside parallel outer-block loops of `Kn2Level`).
    pub fn apply_i64_serial(&self, w: &[i64]) -> Vec<i64> {
        let n = self.active_len.min(w.len());
        let (k0, k1) = self.keys();
        let mut loc = [0i128; KN_OUT];
        for x in 0..n {
            let v = w[x];
            if v == 0 {
                continue;
            }
            let vi = v as i128;
            let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x as u64);
            for b in 0..10 {
                let idx = (b << 5) | ((w0 & 31) as usize);
                let m = -(((w0 >> 5) & 1) as i128);
                loc[idx] += (vi ^ m).wrapping_sub(m);
                w0 >>= 6;
            }
            for b in 10..20 {
                let idx = (b << 5) | ((w1 & 31) as usize);
                let m = -(((w1 >> 5) & 1) as i128);
                loc[idx] += (vi ^ m).wrapping_sub(m);
                w1 >>= 6;
            }
            for b in 20..30 {
                let idx = (b << 5) | ((w2 & 31) as usize);
                let m = -(((w2 >> 5) & 1) as i128);
                loc[idx] += (vi ^ m).wrapping_sub(m);
                w2 >>= 6;
            }
            let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
            let i30 = (30 << 5) | ((rem & 31) as usize);
            let m30 = -(((rem >> 5) & 1) as i128);
            loc[i30] += (vi ^ m30).wrapping_sub(m30);
            let rem2 = rem >> 6;
            let i31 = (31 << 5) | ((rem2 & 31) as usize);
            let m31 = -(((rem2 >> 5) & 1) as i128);
            loc[i31] += (vi ^ m31).wrapping_sub(m31);
        }
        loc.iter()
            .map(|&v| {
                i64::try_from(v).expect("Kn32x32::apply_i64_serial: accumulator overflowed i64")
            })
            .collect()
    }

    /// Branchless L1-cached serial `apply_i16` on compact `i16` witness slices.
    pub fn apply_i16_serial(&self, w: &[i16]) -> Vec<i64> {
        let n = self.active_len.min(w.len());
        let (k0, k1) = self.keys();
        let mut loc = [0i64; KN_OUT];
        for x in 0..n {
            let v = w[x] as i64;
            if v == 0 {
                continue;
            }
            let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x as u64);
            for b in 0..10 {
                let idx = (b << 5) | ((w0 & 31) as usize);
                let m = -(((w0 >> 5) & 1) as i64);
                loc[idx] += (v ^ m).wrapping_sub(m);
                w0 >>= 6;
            }
            for b in 10..20 {
                let idx = (b << 5) | ((w1 & 31) as usize);
                let m = -(((w1 >> 5) & 1) as i64);
                loc[idx] += (v ^ m).wrapping_sub(m);
                w1 >>= 6;
            }
            for b in 20..30 {
                let idx = (b << 5) | ((w2 & 31) as usize);
                let m = -(((w2 >> 5) & 1) as i64);
                loc[idx] += (v ^ m).wrapping_sub(m);
                w2 >>= 6;
            }
            let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
            let i30 = (30 << 5) | ((rem & 31) as usize);
            let m30 = -(((rem >> 5) & 1) as i64);
            loc[i30] += (v ^ m30).wrapping_sub(m30);
            let rem2 = rem >> 6;
            let i31 = (31 << 5) | ((rem2 & 31) as usize);
            let m31 = -(((rem2 >> 5) & 1) as i64);
            loc[i31] += (v ^ m31).wrapping_sub(m31);
        }
        loc.to_vec()
    }

    /// Prover: compute exact `y = Pi * w in Z^{1024}` directly on compact `i16` witness slices.
    pub fn apply_i16(&self, w: &[i16]) -> Vec<i64> {
        let n = self.active_len.min(w.len());
        let (k0, k1) = self.keys();
        const CHUNK: usize = 8192;
        let n_chunks = n.div_ceil(CHUNK);
        if n_chunks < 2 {
            return self.apply_i16_serial(w);
        }
        let partials: Vec<[i64; KN_OUT]> = par_map_range(n_chunks, |ci| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(n);
            let mut loc = [0i64; KN_OUT];
            for x in start..end {
                let v = w[x] as i64;
                if v == 0 {
                    continue;
                }
                let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x as u64);
                for b in 0..10 {
                    let idx = (b << 5) | ((w0 & 31) as usize);
                    let m = -(((w0 >> 5) & 1) as i64);
                    loc[idx] += (v ^ m).wrapping_sub(m);
                    w0 >>= 6;
                }
                for b in 10..20 {
                    let idx = (b << 5) | ((w1 & 31) as usize);
                    let m = -(((w1 >> 5) & 1) as i64);
                    loc[idx] += (v ^ m).wrapping_sub(m);
                    w1 >>= 6;
                }
                for b in 20..30 {
                    let idx = (b << 5) | ((w2 & 31) as usize);
                    let m = -(((w2 >> 5) & 1) as i64);
                    loc[idx] += (v ^ m).wrapping_sub(m);
                    w2 >>= 6;
                }
                let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
                let i30 = (30 << 5) | ((rem & 31) as usize);
                let m30 = -(((rem >> 5) & 1) as i64);
                loc[i30] += (v ^ m30).wrapping_sub(m30);
                let rem2 = rem >> 6;
                let i31 = (31 << 5) | ((rem2 & 31) as usize);
                let m31 = -(((rem2 >> 5) & 1) as i64);
                loc[i31] += (v ^ m31).wrapping_sub(m31);
            }
            loc
        });
        let mut tot = vec![0i64; KN_OUT];
        for p in partials {
            for i in 0..KN_OUT {
                tot[i] += p[i];
            }
        }
        tot
    }

    /// Build L1-resident interleaved pre-signed `2048`-entry table `[[c0, c1]; 2048]`
    /// for zero-gather 128-bit load AVX-512 accumulation!
    #[cfg(target_arch = "x86_64")]
    fn build_signed_eta_pair_table(eta: &[Q64Ext], gamma: Q64Ext) -> [[u64; 2]; 2048] {
        let mut ep = [[0u64; 2]; 2048];
        for b in 0..32usize {
            let src_base = b << 5;
            let dst_base = b << 6;
            for bucket in 0..32usize {
                let g = eta[src_base + bucket].mul(gamma);
                ep[dst_base + bucket] = [g.c0, g.c1];
                ep[dst_base + 32 + bucket] = [q_neg(g.c0), q_neg(g.c1)];
            }
        }
        ep
    }

    /// Serial `add_scaled_transpose_into` (used inside parallel outer-block loops of `Kn2Level`).
    pub fn add_scaled_transpose_into_serial(
        &self,
        dst: &mut [Q64Ext],
        eta: &[Q64Ext],
        gamma: Q64Ext,
    ) {
        debug_assert_eq!(eta.len(), KN_OUT);
        let n = self.active_len;
        debug_assert!(dst.len() >= n);
        let (k0, k1) = self.keys();
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let ep = Self::build_signed_eta_pair_table(eta, gamma);
            unsafe {
                crate::arch::avx512::x86::kn_add_scaled_transpose_avx512(
                    k0,
                    k1,
                    0,
                    &ep,
                    &mut dst[..n],
                );
            }
            return;
        }
        let mut eta0 = [0i128; KN_OUT];
        let mut eta1 = [0i128; KN_OUT];
        for i in 0..KN_OUT {
            let g = eta[i].mul(gamma);
            eta0[i] = g.c0 as i128;
            eta1[i] = g.c1 as i128;
        }
        for x in 0..n {
            let v = Self::col_dot_eta(k0, k1, x as u64, &eta0, &eta1);
            dst[x] = dst[x].add(v);
        }
    }

    /// Prover: add `gamma * (Pi^T eta)[x]` into `dst[0..active_len]` (parallelized, L1-cached `eta`, AVX-512 8-wide!).
    pub fn add_scaled_transpose_into(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        debug_assert_eq!(eta.len(), KN_OUT);
        let n = self.active_len;
        debug_assert!(dst.len() >= n);
        let (k0, k1) = self.keys();
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let ep = Self::build_signed_eta_pair_table(eta, gamma);
            if n >= 4096 && num_threads() > 1 {
                let nt = num_threads();
                let blk = (n.div_ceil(nt) + 7) & !7;
                par_for_chunks_mut(&mut dst[..n], blk, |t, chunk| {
                    let base = t * blk;
                    unsafe {
                        crate::arch::avx512::x86::kn_add_scaled_transpose_avx512(
                            k0, k1, base, &ep, chunk,
                        );
                    }
                });
            } else {
                unsafe {
                    crate::arch::avx512::x86::kn_add_scaled_transpose_avx512(
                        k0,
                        k1,
                        0,
                        &ep,
                        &mut dst[..n],
                    );
                }
            }
            return;
        }
        // Pre-multiply `eta` by `gamma` ONCE (only 1024 muls!) so inner loop has ZERO field muls!
        let mut eta0 = [0i128; KN_OUT];
        let mut eta1 = [0i128; KN_OUT];
        for i in 0..KN_OUT {
            let g = eta[i].mul(gamma);
            eta0[i] = g.c0 as i128;
            eta1[i] = g.c1 as i128;
        }
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads();
            let blk = n.div_ceil(nt);
            par_for_chunks_mut(&mut dst[..n], blk, |t, chunk| {
                let base = t * blk;
                for (off, slot) in chunk.iter_mut().enumerate() {
                    let v = Self::col_dot_eta(k0, k1, (base + off) as u64, &eta0, &eta1);
                    *slot = slot.add(v);
                }
            });
        } else {
            for x in 0..n {
                let v = Self::col_dot_eta(k0, k1, x as u64, &eta0, &eta1);
                dst[x] = dst[x].add(v);
            }
        }
    }

    /// Verifier: evaluate `(Pi^T eta)~(r)` over `[0..active_len)` (parallelized + AVX-512 8-wide!).
    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        debug_assert_eq!(eta.len(), KN_OUT);
        let n = self.active_len;
        let (k0, k1) = self.keys();
        // Split `r` into `r_lo` (low half) and `r_hi` (high half) so `eq` tables stay tiny in L1/L2 cache
        // while keeping >= 16 outer blocks for rayon parallelism on 16-core CPUs!
        let mu = r.len();
        let lo_bits = if n >= 4096 {
            (mu.saturating_sub(4)).min(10)
        } else {
            (mu / 2).min(12)
        };
        let eq_lo = build_eq_table_q64_lsb(&r[..lo_bits]);
        let eq_hi = build_eq_table_q64_lsb(&r[lo_bits..]);
        let lo_len = 1usize << lo_bits;
        let n_hi = n.div_ceil(lo_len);

        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let ep = Self::build_signed_eta_pair_table(eta, Q64Ext::ONE);
            let eval_block_avx = |hi: usize| -> Q64Ext {
                let start = hi * lo_len;
                let len = (start + lo_len).min(n) - start;
                let s = unsafe {
                    crate::arch::avx512::x86::kn_eval_transpose_block_avx512(
                        k0, k1, start, len, &ep, &eq_lo,
                    )
                };
                s.mul(eq_hi[hi])
            };
            return if n >= 4096 && num_threads() > 1 {
                let sums = par_map_range(n_hi, eval_block_avx);
                let mut tot = Q64Ext::ZERO;
                for s in sums {
                    tot = tot.add(s);
                }
                tot
            } else {
                let mut tot = Q64Ext::ZERO;
                for hi in 0..n_hi {
                    tot = tot.add(eval_block_avx(hi));
                }
                tot
            };
        }

        let mut eta0 = [0i128; KN_OUT];
        let mut eta1 = [0i128; KN_OUT];
        for i in 0..KN_OUT {
            eta0[i] = eta[i].c0 as i128;
            eta1[i] = eta[i].c1 as i128;
        }
        let eval_block = |hi: usize| -> Q64Ext {
            let start = hi * lo_len;
            let end = (start + lo_len).min(n);
            let mut acc = Q64ExtAcc::ZERO;
            for x in start..end {
                let v = Self::col_dot_eta(k0, k1, x as u64, &eta0, &eta1);
                acc.add_mul(v, eq_lo[x - start]);
            }
            acc.finalize().mul(eq_hi[hi])
        };

        if n >= 4096 && num_threads() > 1 {
            let sums = par_map_range(n_hi, eval_block);
            let mut tot = Q64Ext::ZERO;
            for s in sums {
                tot = tot.add(s);
            }
            tot
        } else {
            let mut tot = Q64Ext::ZERO;
            for hi in 0..n_hi {
                tot = tot.add(eval_block(hi));
            }
            tot
        }
    }
}

/// **2-Level Composed Modular Kane–Nelson Projection** $\bm \Pi^{(2)} = \bm P_2 \cdot (\bm I_m \otimes \bm P_1)$:
/// - Exact 128-bit CLT-free completeness ($\|\bm y\|_2 \le 121\,\|\bm w\|_2$, error $< 2^{-128}$) via Jensen's inequality.
/// - Exact 128-bit CLT-free modular soundness ($\|\bm y \bmod q\|_2 \le 5\,\theta \implies \|\bm w\|_2 < \theta$, error $< 2^{-128}$).
/// - **Sublinear verifier MLE evaluation** in $O(n_{\mathrm{in}} + 1024 m) = O(\sqrt{N_{W_2}}) = O(M^{1/4})$ operations (`~0.3–1.1 ms`!).
#[derive(Clone, Debug)]
pub struct Kn2Level {
    pub p1: Kn32x32,
    pub p2: Kn32x32,
    pub n_in: usize, // power of 2
    pub log_n_in: usize,
    pub m_blks: usize, // ceil(active_len / n_in)
}

impl Kn2Level {
    /// Sample a balanced 2-level composed `KN(32, 32)` for `active_len <= padded_len` (power of 2).
    pub fn sample(tr: &mut Transcript, label: &[u8], active_len: usize, padded_len: usize) -> Self {
        debug_assert!(padded_len.is_power_of_two() && active_len <= padded_len);
        // Balance `n_in` against `1024 * m_blks`: target `n_in ~ 32 * sqrt(active_len)`.
        let target = (32.0 * (active_len as f64).sqrt()).ceil() as usize;
        let n_in = target.next_power_of_two().max(1024).min(padded_len);
        let log_n_in = n_in.trailing_zeros() as usize;
        let m_blks = active_len.div_ceil(n_in);
        let p1 = Kn32x32::sample(tr, label, n_in);
        let p2 = Kn32x32::sample(tr, label, m_blks * KN_OUT);
        Self {
            p1,
            p2,
            n_in,
            log_n_in,
            m_blks,
        }
    }

    /// Prover: compute exact `y = P_2 (I_m (x) P_1) w in Z^{1024}` (parallel across `m_blks`!,
    /// treating indices beyond `w.len()` as implicit zeros).
    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        let z_blocks: Vec<Vec<i64>> = par_map_range(self.m_blks, |j| {
            let lo = j * self.n_in;
            if lo >= w.len() {
                return vec![0i64; KN_OUT];
            }
            let hi = (lo + self.n_in).min(w.len());
            self.p1.apply_i64_serial(&w[lo..hi])
        });
        let mut z = Vec::with_capacity(self.m_blks * KN_OUT);
        for mut zb in z_blocks {
            z.append(&mut zb);
        }
        self.p2.apply_i64(&z)
    }

    /// Prover: compute exact `y = P_2 (I_m (x) P_1) w in Z^{1024}` directly on compact `i16` slices.
    pub fn apply_i16(&self, w: &[i16]) -> Vec<i64> {
        let z_blocks: Vec<Vec<i64>> = par_map_range(self.m_blks, |j| {
            let lo = j * self.n_in;
            if lo >= w.len() {
                return vec![0i64; KN_OUT];
            }
            let hi = (lo + self.n_in).min(w.len());
            self.p1.apply_i16_serial(&w[lo..hi])
        });
        let mut z = Vec::with_capacity(self.m_blks * KN_OUT);
        for mut zb in z_blocks {
            z.append(&mut zb);
        }
        self.p2.apply_i64(&z)
    }

    /// Prover: add `gamma * (Pi^{(2)T} eta)[x]` into `dst[0..m_blks * n_in]` in parallel across `m_blks`!
    pub fn add_scaled_transpose_into(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        let total = self.m_blks * self.n_in;
        debug_assert!(dst.len() >= total);
        let mut alpha_all = vec![Q64Ext::ZERO; self.m_blks * KN_OUT];
        self.p2
            .add_scaled_transpose_into(&mut alpha_all, eta, gamma);
        par_for_chunks_mut(&mut dst[..total], self.n_in, |j, blk_dst| {
            let alpha_j = &alpha_all[j * KN_OUT..(j + 1) * KN_OUT];
            self.p1
                .add_scaled_transpose_into_serial(blk_dst, alpha_j, Q64Ext::ONE);
        });
    }

    /// Verifier: exact sublinear $O(n_{\mathrm{in}} + 1024 m)$ evaluation of `(Pi^{(2)T} eta)~(r)`!
    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let r_in = &r[..self.log_n_in];
        let r_blk = &r[self.log_n_in..];
        let eq_blk = build_eq_table_q64_lsb(r_blk);

        // 1+2. Fused L1-resident evaluation & folding of `alpha_folded = sum_j eq_blk[j] * (P_2^T eta)[j*1024 .. (j+1)*1024]`!
        let mut alpha_folded = [Q64Ext::ZERO; KN_OUT];
        #[cfg(target_arch = "x86_64")]
        let done_fused = if crate::arch::avx512::has_avx512_q64() {
            let (k0, k1) = self.p2.keys();
            let ep = Kn32x32::build_signed_eta_pair_table(eta, Q64Ext::ONE);
            let nt = num_threads();
            if self.m_blks >= 8 && nt > 1 {
                let n_chunks = nt.min(self.m_blks);
                let blk_sz = self.m_blks.div_ceil(n_chunks);
                let partials: Vec<[Q64Ext; KN_OUT]> = par_map_range(n_chunks, |c| {
                    let j0 = c * blk_sz;
                    let j1 = (j0 + blk_sz).min(self.m_blks);
                    let mut out = [Q64Ext::ZERO; KN_OUT];
                    let mut tmp = [Q64Ext::ZERO; KN_OUT];
                    for j in j0..j1 {
                        tmp.fill(Q64Ext::ZERO);
                        unsafe {
                            crate::arch::avx512::x86::kn_add_scaled_transpose_avx512(
                                k0,
                                k1,
                                j * KN_OUT,
                                &ep,
                                &mut tmp,
                            );
                            crate::arch::avx512::x86::q64ext_axpy_slice_avx512(
                                &mut out, eq_blk[j], &tmp,
                            );
                        }
                    }
                    out
                });
                for p in partials {
                    for row in 0..KN_OUT {
                        alpha_folded[row] = alpha_folded[row].add(p[row]);
                    }
                }
            } else {
                let mut tmp = [Q64Ext::ZERO; KN_OUT];
                for j in 0..self.m_blks {
                    tmp.fill(Q64Ext::ZERO);
                    unsafe {
                        crate::arch::avx512::x86::kn_add_scaled_transpose_avx512(
                            k0,
                            k1,
                            j * KN_OUT,
                            &ep,
                            &mut tmp,
                        );
                        crate::arch::avx512::x86::q64ext_axpy_slice_avx512(
                            &mut alpha_folded,
                            eq_blk[j],
                            &tmp,
                        );
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done_fused = false;

        if !done_fused {
            let mut alpha_all = vec![Q64Ext::ZERO; self.m_blks * KN_OUT];
            self.p2
                .add_scaled_transpose_into(&mut alpha_all, eta, Q64Ext::ONE);
            let mut acc = [Q64ExtAcc::ZERO; KN_OUT];
            for j in 0..self.m_blks {
                let ej = eq_blk[j];
                let row_sl = &alpha_all[j * KN_OUT..(j + 1) * KN_OUT];
                for row in 0..KN_OUT {
                    acc[row].add_mul(ej, row_sl[row]);
                }
            }
            for row in 0..KN_OUT {
                alpha_folded[row] = acc[row].finalize();
            }
        }

        // 3. Evaluate `P_1^T alpha_folded` at `r_in` (`n_in` cols)!
        self.p1.eval_transpose_at_q64(&alpha_folded, r_in)
    }
}

/// Threshold above which `KnProjection` switches automatically from flat 1-level `KN(32, 32)` to
/// 2-level composed `Kn2Level` for sublinear $O(M^{1/4})$ verification!
pub const KN_2LEVEL_THRESHOLD: usize = 65_536;

/// Unified modular Kane–Nelson projection:
/// - `Flat(Kn32x32)` for small witnesses (`< 131,072` scalars): `||y||_2 <= 11 * beta`, extraction factor `5`.
/// - `Composed2(Kn2Level)` for large witnesses (`>= 131,072` scalars): `||y||_2 <= 121 * beta`, extraction factor `25` (`121/5 = 24.2`).
#[derive(Clone, Debug)]
pub enum KnProjection {
    Flat(Kn32x32),
    Composed2(Kn2Level),
}

impl KnProjection {
    pub fn sample(tr: &mut Transcript, label: &[u8], active_len: usize, padded_len: usize) -> Self {
        Self::sample_with_threshold(tr, label, active_len, padded_len, KN_2LEVEL_THRESHOLD)
    }

    pub fn sample_with_threshold(
        tr: &mut Transcript,
        label: &[u8],
        active_len: usize,
        padded_len: usize,
        threshold: usize,
    ) -> Self {
        if active_len >= threshold {
            Self::Composed2(Kn2Level::sample(tr, label, active_len, padded_len))
        } else {
            Self::Flat(Kn32x32::sample(tr, label, active_len))
        }
    }

    #[inline]
    pub fn completeness_factor(active_len: usize) -> u128 {
        Self::completeness_factor_with_threshold(active_len, KN_2LEVEL_THRESHOLD)
    }

    #[inline]
    pub fn completeness_factor_with_threshold(active_len: usize, threshold: usize) -> u128 {
        if active_len >= threshold { 121 } else { 11 }
    }

    #[inline]
    pub fn extraction_factor(active_len: usize) -> u128 {
        Self::extraction_factor_with_threshold(active_len, KN_2LEVEL_THRESHOLD)
    }

    #[inline]
    pub fn extraction_factor_with_threshold(active_len: usize, threshold: usize) -> u128 {
        if active_len >= threshold { 25 } else { 5 }
    }

    #[inline]
    pub fn domain_len(&self) -> usize {
        match self {
            Self::Flat(k) => k.active_len,
            Self::Composed2(k) => k.m_blks * k.n_in,
        }
    }

    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        match self {
            Self::Flat(k) => k.apply_i64(w),
            Self::Composed2(k) => k.apply_i64(w),
        }
    }

    pub fn apply_i16(&self, w: &[i16]) -> Vec<i64> {
        match self {
            Self::Flat(k) => k.apply_i16(w),
            Self::Composed2(k) => k.apply_i16(w),
        }
    }

    pub fn add_scaled_transpose_into(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        match self {
            Self::Flat(k) => k.add_scaled_transpose_into(dst, eta, gamma),
            Self::Composed2(k) => k.add_scaled_transpose_into(dst, eta, gamma),
        }
    }

    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        match self {
            Self::Flat(k) => k.eval_transpose_at_q64(eta, r),
            Self::Composed2(k) => k.eval_transpose_at_q64(eta, r),
        }
    }
}

/// Absorb `y in Z^{1024}` into Fiat–Shamir transcript and return its exact packed wire size.
pub fn absorb_kn_y(label: &[u8], y: &[i64], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(y.len() * 8);
    for &v in y {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    tr.absorb_bytes(label, &buf);
}

/// Exact packed wire bytes for `y in Z^{1024}` given verifier-enforced L2 norm bound `max_l2`:
/// Every coordinate satisfies `|y_i| <= max_l2`, so signed bit width is `ceil(log2(max_l2 + 1)) + 1`.
#[inline]
pub fn kn_y_wire_bytes(max_l2: u128) -> usize {
    let bits = if max_l2 == 0 {
        2
    } else {
        (128 - max_l2.leading_zeros()) + 1
    };
    packed_signed_bytes(KN_OUT, bits)
}

/// Dot product `<eta, y>` over `F_{q^2}`.
#[inline]
pub fn dot_eta_y(eta: &[Q64Ext], y: &[i64]) -> Q64Ext {
    debug_assert_eq!(eta.len(), y.len());
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..eta.len() {
        acc.add_scaled_i64(eta[i], y[i]);
    }
    acc.finalize()
}

/// Dot product `<eta, y>` over `F_{q_{36}^4}`.
#[inline]
pub fn dot_eta_y_q36(eta: &[Q36Ext4], y: &[i64]) -> Q36Ext4 {
    debug_assert_eq!(eta.len(), y.len());
    let mut acc = Q36Ext4Acc::default();
    for i in 0..eta.len() {
        acc.add_scaled_i64(eta[i], y[i]);
    }
    acc.finish()
}

impl Kn32x32 {
    #[inline(always)]
    fn col_dot_eta_q36(k0: u64, k1: u64, x: u64, eta: &[[i64; 4]; KN_OUT]) -> Q36Ext4 {
        let (mut w0, mut w1, mut w2) = Self::col_words(k0, k1, x);
        let mut s0 = 0i64;
        let mut s1 = 0i64;
        let mut s2 = 0i64;
        let mut s3 = 0i64;
        macro_rules! step {
            ($idx:expr, $m:expr) => {{
                let e = eta[$idx];
                s0 += (e[0] ^ $m).wrapping_sub($m);
                s1 += (e[1] ^ $m).wrapping_sub($m);
                s2 += (e[2] ^ $m).wrapping_sub($m);
                s3 += (e[3] ^ $m).wrapping_sub($m);
            }};
        }
        for b in 0..10 {
            let idx = (b << 5) | ((w0 & 31) as usize);
            let m = -(((w0 >> 5) & 1) as i64);
            step!(idx, m);
            w0 >>= 6;
        }
        for b in 10..20 {
            let idx = (b << 5) | ((w1 & 31) as usize);
            let m = -(((w1 >> 5) & 1) as i64);
            step!(idx, m);
            w1 >>= 6;
        }
        for b in 20..30 {
            let idx = (b << 5) | ((w2 & 31) as usize);
            let m = -(((w2 >> 5) & 1) as i64);
            step!(idx, m);
            w2 >>= 6;
        }
        let rem = (w0 & 15) | ((w1 & 15) << 4) | ((w2 & 15) << 8);
        step!(
            (30 << 5) | ((rem & 31) as usize),
            -(((rem >> 5) & 1) as i64)
        );
        let rem2 = rem >> 6;
        step!(
            (31 << 5) | ((rem2 & 31) as usize),
            -(((rem2 >> 5) & 1) as i64)
        );
        Q36Ext4 {
            c: [
                q36_from_small_i64(s0),
                q36_from_small_i64(s1),
                q36_from_small_i64(s2),
                q36_from_small_i64(s3),
            ],
        }
    }

    /// Prover: add `gamma * (Pi^T eta)[x]` into `dst[0..active_len]` over $\F_{q_{36}^4}$.
    pub fn add_scaled_transpose_into_q36(
        &self,
        dst: &mut [Q36Ext4],
        eta: &[Q36Ext4],
        gamma: Q36Ext4,
    ) {
        debug_assert_eq!(eta.len(), KN_OUT);
        let n = self.active_len;
        debug_assert!(dst.len() >= n);
        let (k0, k1) = self.keys();
        let mut eta_t = [[0i64; 4]; KN_OUT];
        for i in 0..KN_OUT {
            let g = eta[i].mul(gamma);
            eta_t[i] = [g.c[0] as i64, g.c[1] as i64, g.c[2] as i64, g.c[3] as i64];
        }
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads();
            let blk = n.div_ceil(nt);
            par_for_chunks_mut(&mut dst[..n], blk, |cid, slice| {
                let base = cid * blk;
                for (j, slot) in slice.iter_mut().enumerate() {
                    let v = Self::col_dot_eta_q36(k0, k1, (base + j) as u64, &eta_t);
                    *slot = slot.add(v);
                }
            });
        } else {
            for x in 0..n {
                let v = Self::col_dot_eta_q36(k0, k1, x as u64, &eta_t);
                dst[x] = dst[x].add(v);
            }
        }
    }

    /// Verifier: evaluate `(Pi^T eta)~(r)` over `[0..active_len)` in $\F_{q_{36}^4}$.
    pub fn eval_transpose_at_q36(&self, eta: &[Q36Ext4], r: &[Q36Ext4]) -> Q36Ext4 {
        debug_assert_eq!(eta.len(), KN_OUT);
        let n = self.active_len;
        let (k0, k1) = self.keys();
        let mu = r.len();
        let lo_bits = if n >= 4096 {
            (mu.saturating_sub(4)).min(10)
        } else {
            (mu / 2).min(12)
        };
        let eq_lo = build_eq_table_q36_lsb(&r[..lo_bits]);
        let eq_hi = build_eq_table_q36_lsb(&r[lo_bits..]);
        let lo_len = 1usize << lo_bits;
        let n_hi = n.div_ceil(lo_len);

        let mut eta_t = [[0i64; 4]; KN_OUT];
        for i in 0..KN_OUT {
            eta_t[i] = [
                eta[i].c[0] as i64,
                eta[i].c[1] as i64,
                eta[i].c[2] as i64,
                eta[i].c[3] as i64,
            ];
        }
        let eval_block = |hi: usize| -> Q36Ext4 {
            let start = hi * lo_len;
            let end = (start + lo_len).min(n);
            let mut acc = Q36Ext4::ZERO;
            for x in start..end {
                let v = Self::col_dot_eta_q36(k0, k1, x as u64, &eta_t);
                acc = acc.add(v.mul(eq_lo[x - start]));
            }
            acc.mul(eq_hi[hi])
        };
        if n >= 4096 && num_threads() > 1 {
            let sums = par_map_range(n_hi, eval_block);
            let mut tot = Q36Ext4::ZERO;
            for s in sums {
                tot = tot.add(s);
            }
            tot
        } else {
            let mut tot = Q36Ext4::ZERO;
            for hi in 0..n_hi {
                tot = tot.add(eval_block(hi));
            }
            tot
        }
    }
}

#[cfg(test)]
mod security_tests {
    use super::*;
    use crate::projections::bin1::{BIN1_MAX_NONCE, Bin1Proj2Level, Bin1Proj256};

    #[test]
    fn test_crit3_u128_wraparound_rejected() {
        let wrap4 = [i64::MIN, i64::MIN, i64::MIN, i64::MIN, 0, 0];
        assert_eq!(checked_l2_norm_sq_i64(&wrap4), None);

        let wrap16 = [1i64 << 62; 16];
        assert_eq!(checked_l2_norm_sq_i64(&wrap16), None);

        assert_eq!(checked_l2_norm_sq_i64(&[3, -4]), Some(25));
        assert_eq!(linf_norm_i64(&[i64::MIN, 5]), 1u64 << 63);
    }

    #[test]
    fn test_high2_bin1_nonce_cap_enforced() {
        let seed = [0x42u8; 32];
        assert!(Bin1Proj256::try_from_seed_and_nonce(seed, BIN1_MAX_NONCE, 256).is_some());
        assert!(Bin1Proj256::try_from_seed_and_nonce(seed, BIN1_MAX_NONCE + 1, 256).is_none());
        assert!(Bin1Proj256::try_from_seed_and_nonce(seed, u16::MAX, 256).is_none());
        assert!(
            Bin1Proj2Level::try_from_seed_and_nonce(seed, seed, BIN1_MAX_NONCE, 4096, 4096)
                .is_some()
        );
        assert!(
            Bin1Proj2Level::try_from_seed_and_nonce(seed, seed, BIN1_MAX_NONCE + 1, 4096, 4096)
                .is_none()
        );
    }
}
