//! Zero-byte seed-streamed flat uniform Ajtai engine (`FlatStreamKey`) over
//! $R_q = \Z_q\[Y\]/(Y^{128} + 1)$ for $q = 2^{64} - 59$.
//!
//! Used across every outer commitment matrix ($\bm A_i, \bm B_i, \bm B_{i,b}, \bm B_{z,i}$)
//! and `Fanned` tail matrix so every commitment reduces strictly to unstructured flat Module-SIS with:
//! - **0-byte parameter storage & 0 ms setup** (only a 16-byte SHAKE256-derived SplitMix64 key),
//! - **$O(1)$ (`~20 KiB`/thread) streaming commit RAM** for `commit_i64` / `commit_half_i64`,
//! - **L2-hot `rho`-tiled batch commit** (`flat_commit_many_cols_i64`) amortizing matrix NTTs
//!   across all $m_i$ columns with zero internal tree merges, and
//! - **Zero-NTT verifier contraction** (`flat_eval_transpose_at_q64`) using fused 8-wide
//!   AVX-512 SplitMix64 + lazy-carry accumulation.

use talon_math::arch::avx512::{Avx512IfmaToken, Avx512Q64Token};
#[cfg(target_arch = "x86_64")]
use talon_math::config::par_for_chunks_mut;
use talon_math::config::{num_threads, par_map_range};
use talon_math::field::goldilocks::{gl_add_nc, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{
    DualNegacyclicNtt128, Q64_P, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D, build_eq_table_q64_lsb,
    crt_p1_p2_to_q, negacyclic_adjoint_poly_q, p2_add_nc, p2_from_i64, p2_mul_nc, q_add, q_canon,
    q_neg,
};
use talon_math::ring::ifma_ntt::IfmaCrtNtt128;
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::{
    centered_q64_to_ifma_p, crt_ifma2_to_q, crt_ifma3_to_q, reduce_ifma_acc,
};
use talon_math::transcript::Shake256;

use crate::tree_ajtai::Q64SisNode;

const SM64_GAMMA: u64 = 0x9e3779b97f4a7c15;
const FLAT_TILE_POLYS: usize = 64;
#[cfg(target_arch = "x86_64")]
const FLAT_DENSE_TILE_POLYS: usize = 256;
#[cfg(target_arch = "x86_64")]
const FLAT_MAX_KAPPA: usize = 12;
#[cfg(target_arch = "x86_64")]
const FLAT_K_BLK: usize = 7;

/// Compact 16-byte deterministic key generating an unstructured flat uniform matrix
/// $\bm M \in R_q^{\kappa \times N}$ on the fly via SHAKE256-seeded SplitMix64 with exact
/// `< Q64_P` rejection sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatStreamKey {
    pub k0: u64,
    pub k1: u64,
}

impl FlatStreamKey {
    pub fn from_seed(seed: &[u8; 32], domain: u64) -> Self {
        let mut s = Shake256::new();
        s.absorb(b"KESTREL_FLAT_Q64_V1:");
        s.absorb(seed);
        s.absorb(&domain.to_le_bytes());
        let k0 = s.squeeze_u64();
        let k1 = s.squeeze_u64() | 1;
        Self { k0, k1 }
    }

    /// Generate canonical uniform polynomial `M[k, j] in R_q` (`< Q64_P`), bit-exact with
    /// `talon_math::arch::avx512::x86::q64_flat_stream_comb_avx512`.
    #[inline]
    pub fn gen_poly(&self, k: usize, j: usize) -> [u64; R128_D] {
        let mut out = [0u64; R128_D];
        if let Some(avx) = Avx512Q64Token::try_new() {
            avx.q64_flat_gen_poly(self.k0, self.k1, k, j, &mut out);
            return out;
        }
        let base_idx = ((k as u64) << 40) | ((j as u64) << 7);
        let mut st = self.k0.wrapping_add(base_idx.wrapping_mul(SM64_GAMMA));
        for c in &mut out {
            let mut cur = st;
            *c = loop {
                let mut z = cur;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                let r = z ^ (z >> 31);
                if r < Q64_P {
                    break r;
                }
                cur = cur.wrapping_add(self.k1);
            };
            st = st.wrapping_add(SM64_GAMMA);
        }
        out
    }

    /// Generate doubled `[-M[k, j] || +M[k, j]]` coefficient table for zero-NTT sparse one-hot Ajtai.
    #[inline]
    pub fn gen_poly_ext(&self, k: usize, j: usize) -> [u64; 2 * R128_D] {
        let mut ext = [0u64; 2 * R128_D];
        if let Some(avx) = Avx512Q64Token::try_new() {
            avx.q64_flat_gen_poly_ext(self.k0, self.k1, k, j, &mut ext);
            return ext;
        }
        let raw = self.gen_poly(k, j);
        for i in 0..R128_D {
            ext[i] = q_neg(raw[i]);
            ext[R128_D + i] = raw[i];
        }
        ext
    }
}

/// Zero-copy Stage-0 witness view supporting dense `i64`, compact `i16` / signed-byte `i8`,
/// and streaming 2x16-bit balanced limb-major `i32` without materializing a `4 GiB` `Vec<i64>`.
#[derive(Clone, Copy)]
pub(crate) enum FlatWitness<'a> {
    I64(&'a [i64]),
    I16(&'a [i16]),
    I8(&'a [i8]),
    /// `vals` has length `L = (n_cols / 2) * r_i * 128` (`n_cols` even); columns `0..n_cols/2`
    /// stream low balanced 16-bit limbs `d0 in [-32768, 32767]`, and columns `n_cols/2..n_cols`
    /// stream high limbs `d1 in [-32768, 32768]` with `d0 + 2^16 * d1 == v` exact over `Z`.
    I32B16(&'a [i32]),
}

impl<'a> FlatWitness<'a> {
    /// Total logical scalar count across all `n_cols` columns.
    #[inline]
    pub(crate) fn logical_len(&self) -> usize {
        match *self {
            Self::I64(w) => w.len(),
            Self::I16(w) => w.len(),
            Self::I8(w) => w.len(),
            Self::I32B16(w) => w.len() * 2,
        }
    }

    /// Borrow (for `I64`) or decode into an L1-hot stack buffer (for `I16`/`I8`/`I32B16`) one
    /// degree-128 polynomial at `(col_j, rho)` (`col_scalars = r_i * 128`).
    #[inline(always)]
    pub(crate) fn poly_slice<'b>(
        &'b self,
        col_j: usize,
        col_scalars: usize,
        n_cols: usize,
        rho_off: usize,
        scratch: &'b mut [i64; R128_D],
    ) -> &'b [i64] {
        match *self {
            Self::I64(w) => {
                let off = col_j * col_scalars + rho_off;
                &w[off..off + R128_D]
            }
            Self::I16(w) => {
                let off = col_j * col_scalars + rho_off;
                let src = &w[off..off + R128_D];
                for i in 0..R128_D {
                    scratch[i] = src[i] as i64;
                }
                scratch
            }
            Self::I8(w) => {
                let off = col_j * col_scalars + rho_off;
                let src = &w[off..off + R128_D];
                for i in 0..R128_D {
                    scratch[i] = src[i] as i64;
                }
                scratch
            }
            Self::I32B16(w) => {
                let half_cols = n_cols >> 1;
                if col_j < half_cols {
                    let off = col_j * col_scalars + rho_off;
                    let src = &w[off..off + R128_D];
                    for i in 0..R128_D {
                        scratch[i] = (src[i] as u16) as i16 as i64;
                    }
                } else {
                    let off = (col_j - half_cols) * col_scalars + rho_off;
                    let src = &w[off..off + R128_D];
                    for i in 0..R128_D {
                        let rem = src[i] as i64;
                        let d0 = (rem as u16) as i16 as i64;
                        scratch[i] = (rem - d0) >> 16;
                    }
                }
                scratch
            }
        }
    }

    /// Return exact per-column `max |v|` across `0..n_cols`.
    fn col_max_abs(&self, col_scalars: usize, n_cols: usize) -> Vec<u64> {
        match *self {
            Self::I64(w) => {
                let scan = |j: usize| {
                    let sl = &w[j * col_scalars..(j + 1) * col_scalars];
                    let mut m = 0u64;
                    for &v in sl {
                        let a = v.unsigned_abs();
                        if a > m {
                            m = a;
                        }
                    }
                    m
                };
                if n_cols >= 8 {
                    par_map_range(n_cols, scan)
                } else {
                    (0..n_cols).map(scan).collect()
                }
            }
            Self::I16(w) => {
                let scan = |j: usize| {
                    let sl = &w[j * col_scalars..(j + 1) * col_scalars];
                    let mut m = 0u64;
                    for &v in sl {
                        let a = (v as i64).unsigned_abs();
                        if a > m {
                            m = a;
                        }
                    }
                    m
                };
                if n_cols >= 8 {
                    par_map_range(n_cols, scan)
                } else {
                    (0..n_cols).map(scan).collect()
                }
            }
            Self::I8(w) => {
                let scan = |j: usize| {
                    let sl = &w[j * col_scalars..(j + 1) * col_scalars];
                    let mut m = 0u64;
                    for &v in sl {
                        let a = v.unsigned_abs() as u64;
                        if a > m {
                            m = a;
                        }
                    }
                    m
                };
                if n_cols >= 8 {
                    par_map_range(n_cols, scan)
                } else {
                    (0..n_cols).map(scan).collect()
                }
            }
            Self::I32B16(w) => {
                debug_assert!(n_cols.is_multiple_of(2));
                let half_cols = n_cols >> 1;
                let scan_pair = |j: usize| -> (u64, u64) {
                    let sl = &w[j * col_scalars..(j + 1) * col_scalars];
                    let mut m0 = 0u64;
                    let mut m1 = 0u64;
                    for &v in sl {
                        let rem = v as i64;
                        let d0 = (rem as u16) as i16 as i64;
                        let d1 = (rem - d0) >> 16;
                        let a0 = d0.unsigned_abs();
                        let a1 = d1.unsigned_abs();
                        if a0 > m0 {
                            m0 = a0;
                        }
                        if a1 > m1 {
                            m1 = a1;
                        }
                    }
                    (m0, m1)
                };
                let pairs: Vec<(u64, u64)> = if half_cols >= 4 {
                    par_map_range(half_cols, scan_pair)
                } else {
                    (0..half_cols).map(scan_pair).collect()
                };
                let mut out = vec![0u64; n_cols];
                for (j, (m0, m1)) in pairs.into_iter().enumerate() {
                    out[j] = m0;
                    out[half_cols + j] = m1;
                }
                out
            }
        }
    }

    /// Materialize a single column `col_j` as `Vec<i64>` (only used on rare `<= 2` active-column fallback).
    fn materialize_col(&self, col_j: usize, col_scalars: usize, n_cols: usize) -> Vec<i64> {
        let r_i = col_scalars / R128_D;
        let mut out = vec![0i64; col_scalars];
        let mut scratch = [0i64; R128_D];
        for rho in 0..r_i {
            let sl = self.poly_slice(col_j, col_scalars, n_cols, rho * R128_D, &mut scratch);
            out[rho * R128_D..(rho + 1) * R128_D].copy_from_slice(sl);
        }
        out
    }
}

/// Commit a contiguous sub-range of polynomials `[j_lo .. j_hi)` of a single witness slice `w`
/// (`(j_hi - j_lo) * 128` scalars) in $O(1)$ stack/L1 RAM (`~20 KiB`).
fn commit_single_range_i64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    j_lo: usize,
    j_hi: usize,
    w_range: &[i64],
) -> Q64SisNode {
    let n_range = j_hi - j_lo;
    debug_assert_eq!(w_range.len(), n_range * R128_D);
    let mut max_abs = 0u64;
    for &v in w_range {
        let a = v.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0 {
        return Q64SisNode::zero(kappa);
    }

    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) =
        Avx512IfmaToken::try_new().filter(|_| max_abs < (1u64 << 48) && kappa <= FLAT_MAX_KAPPA)
    {
        let n_primes = if (n_range as u128).saturating_mul(max_abs as u128) <= (1u128 << 28) {
            2usize
        } else {
            3usize
        };
        let mut acc_mod = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut acc_lo = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut acc_hi = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut x_p = [[0u64; R128_D]; 3];
        let mut a_p = [[0u64; R128_D]; 3];

        let mut off_j = 0usize;
        while off_j < n_range {
            let cnt = FLAT_TILE_POLYS.min(n_range - off_j);
            for r in 0..n_primes {
                for k in 0..kappa {
                    acc_lo[r][k] = [0u64; R128_D];
                    acc_hi[r][k] = [0u64; R128_D];
                }
            }
            let mut any_tile = false;
            for dj in 0..cnt {
                let sl = &w_range[(off_j + dj) * R128_D..(off_j + dj + 1) * R128_D];
                let or_mag = ifma.ifma_i64_small_to_p_128(sl, &mut x_p[0], ifma_ntt.plans[0].p);
                if or_mag == 0 {
                    continue;
                }
                any_tile = true;
                ifma.ifma_ntt128_fwd(&mut x_p[0], &ifma_ntt.plans[0]);
                for r in 1..n_primes {
                    let plan = &ifma_ntt.plans[r];
                    let _ = ifma.ifma_i64_small_to_p_128(sl, &mut x_p[r], plan.p);
                    ifma.ifma_ntt128_fwd(&mut x_p[r], plan);
                }
                let j_abs = j_lo + off_j + dj;
                for k in 0..kappa {
                    ifma.q64_flat_gen_poly_ifma(
                        key.k0,
                        key.k1,
                        k,
                        j_abs,
                        &ifma_ntt.plans,
                        n_primes,
                        &mut a_p,
                    );
                    for r in 0..n_primes {
                        ifma.ifma_deferred_mac_128(
                            &mut acc_lo[r][k],
                            &mut acc_hi[r][k],
                            &a_p[r],
                            &x_p[r],
                        );
                    }
                }
            }
            if any_tile {
                for r in 0..n_primes {
                    let plan = &ifma_ntt.plans[r];
                    for k in 0..kappa {
                        for i in 0..R128_D {
                            let red =
                                reduce_ifma_acc(acc_lo[r][k][i], acc_hi[r][k][i], plan.p, plan.c);
                            let s = acc_mod[r][k][i] + red;
                            acc_mod[r][k][i] = if s >= plan.p { s - plan.p } else { s };
                        }
                    }
                }
            }
            off_j += cnt;
        }
        for r in 0..n_primes {
            let plan = &ifma_ntt.plans[r];
            for k in 0..kappa {
                ifma.ifma_ntt128_inv(&mut acc_mod[r][k], plan);
            }
        }
        let mut out = Q64SisNode::zero(kappa);
        if n_primes == 2 {
            for k in 0..kappa {
                for i in 0..R128_D {
                    out.polys[k][i] = crt_ifma2_to_q(acc_mod[0][k][i], acc_mod[1][k][i]);
                }
            }
        } else {
            for k in 0..kappa {
                for i in 0..R128_D {
                    out.polys[k][i] =
                        crt_ifma3_to_q(acc_mod[0][k][i], acc_mod[1][k][i], acc_mod[2][k][i]);
                }
            }
        }
        return out;
    }

    let _ = ifma_ntt;
    let single_crt = (n_range as u128).saturating_mul(max_abs as u128) < (1u128 << 54);
    let mut out = Q64SisNode::zero(kappa);
    let mut a1 = vec![[0u64; R128_D]; kappa];
    let mut a2 = vec![[0u64; R128_D]; kappa];
    let mut x1 = [0u64; R128_D];
    let mut x2 = [0u64; R128_D];

    let mut off_j = 0usize;
    while off_j < n_range {
        let cnt = if single_crt {
            n_range - off_j
        } else {
            FLAT_TILE_POLYS.min(n_range - off_j)
        };
        for k in 0..kappa {
            a1[k] = [0u64; R128_D];
            a2[k] = [0u64; R128_D];
        }
        let mut any = false;
        for dj in 0..cnt {
            let sl = &w_range[(off_j + dj) * R128_D..(off_j + dj + 1) * R128_D];
            let mut or_bits = 0i64;
            for &v in sl {
                or_bits |= v;
            }
            if or_bits == 0 {
                continue;
            }
            any = true;
            for i in 0..R128_D {
                x1[i] = gl_from_i64(sl[i]);
                x2[i] = p2_from_i64(sl[i]);
            }
            ntt.forward_p1(&mut x1);
            ntt.forward_p2(&mut x2);
            let j_abs = j_lo + off_j + dj;
            for k in 0..kappa {
                let raw = key.gen_poly(k, j_abs);
                let (mp1, mp2) = ntt.precompute_q(&raw);
                if let Some(avx) = Avx512Q64Token::try_new() {
                    avx.gl_mac_slice(&mut a1[k], &mp1, &x1);
                    avx.p2_mac_slice(&mut a2[k], &mp2, &x2);
                    continue;
                }
                for s in 0..R128_D {
                    a1[k][s] = gl_add_nc(a1[k][s], gl_mul_nc(mp1[s], x1[s]));
                    a2[k][s] = p2_add_nc(a2[k][s], p2_mul_nc(mp2[s], x2[s]));
                }
            }
        }
        if any {
            for k in 0..kappa {
                ntt.inverse_p1(&mut a1[k]);
                ntt.inverse_p2(&mut a2[k]);
                for i in 0..R128_D {
                    out.polys[k][i] = q_add(out.polys[k][i], crt_p1_p2_to_q(a1[k][i], a2[k][i]));
                }
            }
        }
        off_j += cnt;
    }
    out
}

/// Commit a single witness vector `w` (`n_polys * 128` scalars) in $O(1)$ per-thread RAM,
/// parallelized deterministically across polynomial tiles when `parallel` is true.
pub(crate) fn flat_commit_single_i64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    n_polys: usize,
    w: &[i64],
    parallel: bool,
) -> Q64SisNode {
    debug_assert_eq!(w.len(), n_polys * R128_D);
    let nt = if parallel { num_threads().max(1) } else { 1 };
    let n_chunks = nt.min(n_polys / FLAT_TILE_POLYS).max(1);
    if n_chunks <= 1 {
        return commit_single_range_i64(key, ntt, ifma_ntt, kappa, 0, n_polys, w);
    }
    let chunk_p = n_polys.div_ceil(n_chunks);
    let partials: Vec<Q64SisNode> = par_map_range(n_chunks, |ci| {
        let j_lo = ci * chunk_p;
        if j_lo >= n_polys {
            return Q64SisNode::zero(kappa);
        }
        let j_hi = (j_lo + chunk_p).min(n_polys);
        commit_single_range_i64(
            key,
            ntt,
            ifma_ntt,
            kappa,
            j_lo,
            j_hi,
            &w[j_lo * R128_D..j_hi * R128_D],
        )
    });
    let mut acc = Q64SisNode::zero(kappa);
    for p in &partials {
        acc = acc.add(p);
    }
    acc
}

/// Commit a contiguous sub-range of polynomials `[j_lo .. j_hi)` of a compact `i16` slice
/// (`|v| <= 32768`, skipping the full pre-scan whenever `n_range * 32768 <= 2^28`).
fn commit_single_range_i16(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    j_lo: usize,
    j_hi: usize,
    w_range: &[i16],
) -> Q64SisNode {
    let n_range = j_hi - j_lo;
    debug_assert_eq!(w_range.len(), n_range * R128_D);
    if n_range == 0 {
        return Q64SisNode::zero(kappa);
    }
    let static_ok = (n_range as u128) * 32768u128 <= (1u128 << 28);
    let max_abs = if static_ok {
        32768u64
    } else {
        let mut m = 0u64;
        for &v in w_range {
            let a = (v as i64).unsigned_abs();
            if a > m {
                m = a;
            }
        }
        if m == 0 {
            return Q64SisNode::zero(kappa);
        }
        m
    };

    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) = Avx512IfmaToken::try_new().filter(|_| kappa <= FLAT_MAX_KAPPA) {
        let n_primes = if (n_range as u128).saturating_mul(max_abs as u128) <= (1u128 << 28) {
            2usize
        } else {
            3usize
        };
        let mut acc_mod = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut acc_lo = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut acc_hi = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
        let mut x_p = [[0u64; R128_D]; 3];
        let mut a_p = [[0u64; R128_D]; 3];
        let mut w_tmp = [0i64; R128_D];

        let mut off_j = 0usize;
        while off_j < n_range {
            let cnt = FLAT_TILE_POLYS.min(n_range - off_j);
            for r in 0..n_primes {
                for k in 0..kappa {
                    acc_lo[r][k] = [0u64; R128_D];
                    acc_hi[r][k] = [0u64; R128_D];
                }
            }
            let mut any = false;
            for dj in 0..cnt {
                let sl = &w_range[(off_j + dj) * R128_D..(off_j + dj + 1) * R128_D];
                let mut or_bits = 0i16;
                for i in 0..R128_D {
                    let v = sl[i];
                    or_bits |= v;
                    w_tmp[i] = v as i64;
                }
                if or_bits == 0 {
                    continue;
                }
                any = true;
                for r in 0..n_primes {
                    let plan = &ifma_ntt.plans[r];
                    ifma.ifma_i64_small_to_p_128(&w_tmp, &mut x_p[r], plan.p);
                    ifma.ifma_ntt128_fwd(&mut x_p[r], plan);
                }
                let j_abs = j_lo + off_j + dj;
                for k in 0..kappa {
                    ifma.q64_flat_gen_poly_ifma(
                        key.k0,
                        key.k1,
                        k,
                        j_abs,
                        &ifma_ntt.plans,
                        n_primes,
                        &mut a_p,
                    );
                    for r in 0..n_primes {
                        ifma.ifma_deferred_mac_128(
                            &mut acc_lo[r][k],
                            &mut acc_hi[r][k],
                            &a_p[r],
                            &x_p[r],
                        );
                    }
                }
            }
            if any {
                for r in 0..n_primes {
                    let plan = &ifma_ntt.plans[r];
                    for k in 0..kappa {
                        for i in 0..R128_D {
                            let red =
                                reduce_ifma_acc(acc_lo[r][k][i], acc_hi[r][k][i], plan.p, plan.c);
                            let s = acc_mod[r][k][i] + red;
                            acc_mod[r][k][i] = if s >= plan.p { s - plan.p } else { s };
                        }
                    }
                }
            }
            off_j += cnt;
        }
        for r in 0..n_primes {
            let plan = &ifma_ntt.plans[r];
            for k in 0..kappa {
                ifma.ifma_ntt128_inv(&mut acc_mod[r][k], plan);
            }
        }
        let mut out = Q64SisNode::zero(kappa);
        if n_primes == 2 {
            for k in 0..kappa {
                for i in 0..R128_D {
                    out.polys[k][i] = crt_ifma2_to_q(acc_mod[0][k][i], acc_mod[1][k][i]);
                }
            }
        } else {
            for k in 0..kappa {
                for i in 0..R128_D {
                    out.polys[k][i] =
                        crt_ifma3_to_q(acc_mod[0][k][i], acc_mod[1][k][i], acc_mod[2][k][i]);
                }
            }
        }
        return out;
    }

    let _ = (ifma_ntt, max_abs);
    let mut out = Q64SisNode::zero(kappa);
    let mut a1 = vec![[0u64; R128_D]; kappa];
    let mut a2 = vec![[0u64; R128_D]; kappa];
    let mut x1 = [0u64; R128_D];
    let mut x2 = [0u64; R128_D];
    let mut any = false;
    for dj in 0..n_range {
        let sl = &w_range[dj * R128_D..(dj + 1) * R128_D];
        let mut or_bits = 0i16;
        for &v in sl {
            or_bits |= v;
        }
        if or_bits == 0 {
            continue;
        }
        any = true;
        for i in 0..R128_D {
            let v = sl[i] as i64;
            x1[i] = gl_from_i64(v);
            x2[i] = p2_from_i64(v);
        }
        ntt.forward_p1(&mut x1);
        ntt.forward_p2(&mut x2);
        let j_abs = j_lo + dj;
        for k in 0..kappa {
            let raw = key.gen_poly(k, j_abs);
            let (mp1, mp2) = ntt.precompute_q(&raw);
            if let Some(avx) = Avx512Q64Token::try_new() {
                avx.gl_mac_slice(&mut a1[k], &mp1, &x1);
                avx.p2_mac_slice(&mut a2[k], &mp2, &x2);
                continue;
            }
            for s in 0..R128_D {
                a1[k][s] = gl_add_nc(a1[k][s], gl_mul_nc(mp1[s], x1[s]));
                a2[k][s] = p2_add_nc(a2[k][s], p2_mul_nc(mp2[s], x2[s]));
            }
        }
    }
    if any {
        for k in 0..kappa {
            ntt.inverse_p1(&mut a1[k]);
            ntt.inverse_p2(&mut a2[k]);
            for i in 0..R128_D {
                out.polys[k][i] = crt_p1_p2_to_q(a1[k][i], a2[k][i]);
            }
        }
    }
    out
}

/// Commit a compact `i16` witness vector (`n_polys * 128` scalars) in $O(1)$ per-thread RAM.
pub(crate) fn flat_commit_single_i16(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    n_polys: usize,
    w: &[i16],
    parallel: bool,
) -> Q64SisNode {
    debug_assert_eq!(w.len(), n_polys * R128_D);
    let nt = if parallel { num_threads().max(1) } else { 1 };
    let n_chunks = nt.min(n_polys / FLAT_TILE_POLYS).max(1);
    if n_chunks <= 1 {
        return commit_single_range_i16(key, ntt, ifma_ntt, kappa, 0, n_polys, w);
    }
    let chunk_p = n_polys.div_ceil(n_chunks);
    let partials: Vec<Q64SisNode> = par_map_range(n_chunks, |ci| {
        let j_lo = ci * chunk_p;
        if j_lo >= n_polys {
            return Q64SisNode::zero(kappa);
        }
        let j_hi = (j_lo + chunk_p).min(n_polys);
        commit_single_range_i16(
            key,
            ntt,
            ifma_ntt,
            kappa,
            j_lo,
            j_hi,
            &w[j_lo * R128_D..j_hi * R128_D],
        )
    });
    let mut acc = Q64SisNode::zero(kappa);
    for p in &partials {
        acc = acc.add(p);
    }
    acc
}

/// L2-hot `rho`-tiled batch commitment of `n_cols` columns (`w` has `n_cols * r_i * 128` scalars)
/// under one shared flat uniform matrix `A in R_q^{kappa x r_i}`.
///
/// Generates and forward-NTTs each `TILE = 64` polynomial tile of `A` **once** across all `n_cols`
/// columns (`320 KiB` L2-resident) with zero stored matrix RAM and zero internal tree merges.
pub(crate) fn flat_commit_many_cols_i64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    r_i: usize,
    w: &[i64],
    n_cols: usize,
) -> Vec<Q64SisNode> {
    flat_commit_many_cols_view(key, ntt, ifma_ntt, kappa, r_i, FlatWitness::I64(w), n_cols)
}

/// Zero-copy L2-hot `rho`-tiled batch commitment of `n_cols` columns from a [`FlatWitness`] view
/// (`I64`, `I8`, or streaming `I32B16`) under one shared flat uniform matrix `A in R_q^{kappa x r_i}`.
pub(crate) fn flat_commit_many_cols_view(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    r_i: usize,
    w: FlatWitness<'_>,
    n_cols: usize,
) -> Vec<Q64SisNode> {
    let col_scalars = r_i * R128_D;
    debug_assert_eq!(w.logical_len(), n_cols * col_scalars);
    if n_cols == 0 {
        return Vec::new();
    }

    // Statically skip the full-DRAM `col_max_abs` scan for narrow witnesses (`I8`, `I16`, `I32B16`)
    // whenever `r_i * type_bound <= 2^28` (guaranteed exact 2-prime IFMA CRT; zero polys are still
    // skipped in O(1) inside the tile loop via `or_mag == 0`).
    let mut active_cols = Vec::with_capacity(n_cols);
    let mut global_max_abs = 0u64;
    match w {
        FlatWitness::I32B16(_) if (r_i as u128) * 32768u128 <= (1u128 << 28) => {
            let half_cols = n_cols >> 1;
            for j in 0..half_cols {
                active_cols.push(j);
                active_cols.push(half_cols + j);
            }
            global_max_abs = 32768;
        }
        FlatWitness::I8(_) if (r_i as u128) * 128u128 <= (1u128 << 28) => {
            active_cols.extend(0..n_cols);
            global_max_abs = 128;
        }
        FlatWitness::I16(_) if (r_i as u128) * 32768u128 <= (1u128 << 28) => {
            active_cols.extend(0..n_cols);
            global_max_abs = 32768;
        }
        FlatWitness::I32B16(_) => {
            let col_max_abs = w.col_max_abs(col_scalars, n_cols);
            let half_cols = n_cols >> 1;
            for j in 0..half_cols {
                for c in [j, half_cols + j] {
                    let m = col_max_abs[c];
                    if m != 0 {
                        active_cols.push(c);
                        if m > global_max_abs {
                            global_max_abs = m;
                        }
                    }
                }
            }
        }
        _ => {
            let col_max_abs = w.col_max_abs(col_scalars, n_cols);
            for (j, &m) in col_max_abs.iter().enumerate() {
                if m != 0 {
                    active_cols.push(j);
                    if m > global_max_abs {
                        global_max_abs = m;
                    }
                }
            }
        }
    }
    let mut out = vec![Q64SisNode::zero(kappa); n_cols];
    if active_cols.is_empty() {
        return out;
    }
    if active_cols.len() <= 2 {
        for &j in &active_cols {
            let col = w.materialize_col(j, col_scalars, n_cols);
            out[j] = flat_commit_single_i64(key, ntt, ifma_ntt, kappa, r_i, &col, true);
        }
        return out;
    }

    let n_act = active_cols.len();

    // Fast Path: Single-DRAM-pass, zero-malloc, L2-blocked 50-bit AVX-512IFMA Multi-Prime CRT.
    // Loops `tile_lo` OUTSIDE `n_primes`, generates `a_tile` ONCE in 8-wide AVX-512 across all primes,
    // and keeps each 64-poly x 4-col working set (`256 KiB w + 320 KiB a_tile + 64 KiB acc`) hot in private L2!
    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) = Avx512IfmaToken::try_new()
        .filter(|_| global_max_abs < (1u64 << 48) && kappa <= FLAT_MAX_KAPPA)
    {
        // Exact signed 2-prime IFMA CRT bound: `r_i * max_abs * 128 * (q/2) <= 2^98 < 2^99 = P0*P1/2`
        // whenever `r_i * global_max_abs <= 2^28` (strict 2x margin; covers 2x16-bit at `r_i = 8192`).
        let n_primes = if (r_i as u128).saturating_mul(global_max_abs as u128) <= (1u128 << 28) {
            2usize
        } else {
            3usize
        };
        let col_stride = n_primes * kappa;
        let mut acc_mod = vec![[0u64; R128_D]; n_act * col_stride];
        let mut tile_lo = 0usize;
        while tile_lo < r_i {
            let cnt = FLAT_DENSE_TILE_POLYS.min(r_i - tile_lo);
            // Generate and forward-NTT all `n_primes` of `a_tile` in ONE parallel pass (1x AVX-512 gen_poly!)
            let a_tile_packed: Vec<[[u64; R128_D]; 3]> = par_map_range(cnt * kappa, |idx| {
                let dj = idx / kappa;
                let k = idx % kappa;
                let mut polys = [[0u64; R128_D]; 3];
                ifma.q64_flat_gen_poly_ifma(
                    key.k0,
                    key.k1,
                    k,
                    tile_lo + dj,
                    &ifma_ntt.plans,
                    n_primes,
                    &mut polys,
                );
                polys
            });
            // Repack by prime into contiguous `[r][dj * kappa + k]` so each 64-poly sub-tile is L2-contiguous!
            let mut a_by_prime: [Vec<[u64; R128_D]>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for r in 0..n_primes {
                let mut plane = Vec::with_capacity(cnt * kappa);
                for p in &a_tile_packed {
                    plane.push(p[r]);
                }
                a_by_prime[r] = plane;
            }
            drop(a_tile_packed);

            let active_ref = &active_cols;
            let a_ref = &a_by_prime;
            // Process `nb <= 2` columns per task (`16+` parallel tasks even at `m_i = 32`, and exact
            // `(low, high)` limb pairing for `FlatWitness::I32B16`) with L1D-hot `k`-blocking
            // (`acc_lo + acc_hi <= 28 KiB`, fitting cleanly inside Zen 5's `48 KiB` L1D cache!).
            par_for_chunks_mut(&mut acc_mod, 2 * col_stride, |chunk_idx, dst_chunk| {
                let nb = dst_chunk.len() / col_stride;
                let c_base = chunk_idx * 2;
                let mut acc_lo = [[[0u64; R128_D]; FLAT_K_BLK]; 2];
                let mut acc_hi = [[[0u64; R128_D]; FLAT_K_BLK]; 2];
                let mut x = [0u64; R128_D];
                let mut w_scratch = [0i64; R128_D];
                let mut x_buf: Vec<[[u64; R128_D]; 2]> = if kappa > FLAT_K_BLK {
                    vec![[[0u64; R128_D]; 2]; FLAT_TILE_POLYS]
                } else {
                    Vec::new()
                };
                let mut x_nz = [[false; 2]; FLAT_TILE_POLYS];

                let mut sub_lo = 0usize;
                while sub_lo < cnt {
                    let sub_cnt = FLAT_TILE_POLYS.min(cnt - sub_lo);
                    // Loop primes INSIDE the 64-poly x 2-col sub-tile so `w` (`<= 128 KiB`) is read from DRAM ONCE!
                    for r in 0..n_primes {
                        let plan = &ifma_ntt.plans[r];
                        let a_plane = &a_ref[r];
                        if kappa <= FLAT_K_BLK {
                            for b in 0..nb {
                                for k in 0..kappa {
                                    acc_lo[b][k] = [0u64; R128_D];
                                    acc_hi[b][k] = [0u64; R128_D];
                                }
                            }
                            let mut any_sub = false;
                            for sdj in 0..sub_cnt {
                                let dj = sub_lo + sdj;
                                let a_j = &a_plane[dj * kappa..(dj + 1) * kappa];
                                let rho_off = (tile_lo + dj) * R128_D;
                                for b in 0..nb {
                                    let col_j = active_ref[c_base + b];
                                    let sl = w.poly_slice(
                                        col_j,
                                        col_scalars,
                                        n_cols,
                                        rho_off,
                                        &mut w_scratch,
                                    );
                                    let or_mag = ifma.ifma_i64_small_to_p_128(sl, &mut x, plan.p);
                                    if or_mag == 0 {
                                        continue;
                                    }
                                    any_sub = true;
                                    ifma.ifma_ntt128_fwd(&mut x, plan);
                                    for k in 0..kappa {
                                        ifma.ifma_deferred_mac_128(
                                            &mut acc_lo[b][k],
                                            &mut acc_hi[b][k],
                                            &a_j[k],
                                            &x,
                                        );
                                    }
                                }
                            }
                            if any_sub {
                                for b in 0..nb {
                                    let dst_base = b * col_stride + r * kappa;
                                    for k in 0..kappa {
                                        let dst = &mut dst_chunk[dst_base + k];
                                        for i in 0..R128_D {
                                            let red = reduce_ifma_acc(
                                                acc_lo[b][k][i],
                                                acc_hi[b][k][i],
                                                plan.p,
                                                plan.c,
                                            );
                                            let s = dst[i] + red;
                                            dst[i] = if s >= plan.p { s - plan.p } else { s };
                                        }
                                    }
                                }
                            }
                        } else {
                            // `kappa in 8..=12`: forward-NTT once into L2-hot `x_buf`, then sweep
                            // two L1D-resident `k`-blocks (`<= 6` rows, `<= 24 KiB` accumulators!).
                            let mut any_sub = false;
                            for sdj in 0..sub_cnt {
                                let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                for b in 0..nb {
                                    let col_j = active_ref[c_base + b];
                                    let sl = w.poly_slice(
                                        col_j,
                                        col_scalars,
                                        n_cols,
                                        rho_off,
                                        &mut w_scratch,
                                    );
                                    let or_mag = ifma.ifma_i64_small_to_p_128(
                                        sl,
                                        &mut x_buf[sdj][b],
                                        plan.p,
                                    );
                                    if or_mag != 0 {
                                        any_sub = true;
                                        x_nz[sdj][b] = true;
                                        ifma.ifma_ntt128_fwd(&mut x_buf[sdj][b], plan);
                                    } else {
                                        x_nz[sdj][b] = false;
                                    }
                                }
                            }
                            if !any_sub {
                                continue;
                            }
                            let k_step = kappa.div_ceil(2);
                            let mut k_lo = 0usize;
                            while k_lo < kappa {
                                let k_cnt = (kappa - k_lo).min(k_step);
                                for b in 0..nb {
                                    for dk in 0..k_cnt {
                                        acc_lo[b][dk] = [0u64; R128_D];
                                        acc_hi[b][dk] = [0u64; R128_D];
                                    }
                                }
                                for sdj in 0..sub_cnt {
                                    let a_base = (sub_lo + sdj) * kappa + k_lo;
                                    let a_j = &a_plane[a_base..a_base + k_cnt];
                                    for b in 0..nb {
                                        if !x_nz[sdj][b] {
                                            continue;
                                        }
                                        let xb = &x_buf[sdj][b];
                                        for dk in 0..k_cnt {
                                            ifma.ifma_deferred_mac_128(
                                                &mut acc_lo[b][dk],
                                                &mut acc_hi[b][dk],
                                                &a_j[dk],
                                                xb,
                                            );
                                        }
                                    }
                                }
                                for b in 0..nb {
                                    let dst_base = b * col_stride + r * kappa + k_lo;
                                    for dk in 0..k_cnt {
                                        let dst = &mut dst_chunk[dst_base + dk];
                                        for i in 0..R128_D {
                                            let red = reduce_ifma_acc(
                                                acc_lo[b][dk][i],
                                                acc_hi[b][dk][i],
                                                plan.p,
                                                plan.c,
                                            );
                                            let s = dst[i] + red;
                                            dst[i] = if s >= plan.p { s - plan.p } else { s };
                                        }
                                    }
                                }
                                k_lo += k_cnt;
                            }
                        }
                    }
                    sub_lo += sub_cnt;
                }
            });
            tile_lo += cnt;
        }

        // Single parallel pass for inverse NTT + exact Garner CRT (zero extra barriers!)
        let acc_ref = &acc_mod;
        let nodes: Vec<Q64SisNode> = par_map_range(n_act, |ai| {
            let base = ai * col_stride;
            let mut inv_p = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 3];
            for r in 0..n_primes {
                let plan = &ifma_ntt.plans[r];
                for k in 0..kappa {
                    inv_p[r][k] = acc_ref[base + r * kappa + k];
                    ifma.ifma_ntt128_inv(&mut inv_p[r][k], plan);
                }
            }
            let mut node = Q64SisNode::zero(kappa);
            if n_primes == 2 {
                for k in 0..kappa {
                    for i in 0..R128_D {
                        node.polys[k][i] = crt_ifma2_to_q(inv_p[0][k][i], inv_p[1][k][i]);
                    }
                }
            } else {
                for k in 0..kappa {
                    for i in 0..R128_D {
                        node.polys[k][i] =
                            crt_ifma3_to_q(inv_p[0][k][i], inv_p[1][k][i], inv_p[2][k][i]);
                    }
                }
            }
            node
        });
        for (ai, node) in nodes.into_iter().enumerate() {
            out[active_cols[ai]] = node;
        }
        return out;
    }

    // Portable Dual-NTT (p1, p2) with L2-hot `rho` tiling
    let _ = ifma_ntt;
    let single_crt = (r_i as u128).saturating_mul(global_max_abs as u128) < (1u128 << 54);
    let mut acc_p1 = vec![[0u64; R128_D]; n_act * kappa];
    let mut acc_p2 = vec![[0u64; R128_D]; n_act * kappa];
    let mut tile_lo = 0usize;
    while tile_lo < r_i {
        let cnt = FLAT_TILE_POLYS.min(r_i - tile_lo);
        let a_tile: Vec<([u64; R128_D], [u64; R128_D])> = par_map_range(cnt * kappa, |idx| {
            let dj = idx / kappa;
            let k = idx % kappa;
            let raw = key.gen_poly(k, tile_lo + dj);
            ntt.precompute_q(&raw)
        });
        let a_tile_ref = &a_tile;
        let active_ref = &active_cols;
        if single_crt {
            type DualColPolys = (Vec<[u64; R128_D]>, Vec<[u64; R128_D]>);
            let parts: Vec<DualColPolys> = par_map_range(n_act, |ai| {
                let col_j = active_ref[ai];
                let mut lp1 = vec![[0u64; R128_D]; kappa];
                let mut lp2 = vec![[0u64; R128_D]; kappa];
                let mut x1 = [0u64; R128_D];
                let mut x2 = [0u64; R128_D];
                let mut w_scratch = [0i64; R128_D];
                for dj in 0..cnt {
                    let rho_off = (tile_lo + dj) * R128_D;
                    let sl = w.poly_slice(col_j, col_scalars, n_cols, rho_off, &mut w_scratch);
                    let mut or_bits = 0i64;
                    for &v in sl {
                        or_bits |= v;
                    }
                    if or_bits == 0 {
                        continue;
                    }
                    for i in 0..R128_D {
                        x1[i] = gl_from_i64(sl[i]);
                        x2[i] = p2_from_i64(sl[i]);
                    }
                    ntt.forward_p1(&mut x1);
                    ntt.forward_p2(&mut x2);
                    let a_j = &a_tile_ref[dj * kappa..(dj + 1) * kappa];
                    for k in 0..kappa {
                        let (mp1, mp2) = &a_j[k];
                        if let Some(avx) = Avx512Q64Token::try_new() {
                            avx.gl_mac_slice(&mut lp1[k], mp1, &x1);
                            avx.p2_mac_slice(&mut lp2[k], mp2, &x2);
                            continue;
                        }
                        for s in 0..R128_D {
                            lp1[k][s] = gl_add_nc(lp1[k][s], gl_mul_nc(mp1[s], x1[s]));
                            lp2[k][s] = p2_add_nc(lp2[k][s], p2_mul_nc(mp2[s], x2[s]));
                        }
                    }
                }
                (lp1, lp2)
            });
            for (ai, (lp1, lp2)) in parts.into_iter().enumerate() {
                for k in 0..kappa {
                    let dst1 = &mut acc_p1[ai * kappa + k];
                    let dst2 = &mut acc_p2[ai * kappa + k];
                    for s in 0..R128_D {
                        dst1[s] = gl_add_nc(dst1[s], lp1[k][s]);
                        dst2[s] = p2_add_nc(dst2[s], lp2[k][s]);
                    }
                }
            }
        } else {
            let tile_nodes: Vec<Q64SisNode> = par_map_range(n_act, |ai| {
                let col_j = active_ref[ai];
                let mut lp1 = vec![[0u64; R128_D]; kappa];
                let mut lp2 = vec![[0u64; R128_D]; kappa];
                let mut x1 = [0u64; R128_D];
                let mut x2 = [0u64; R128_D];
                let mut w_scratch = [0i64; R128_D];
                let mut any = false;
                for dj in 0..cnt {
                    let rho_off = (tile_lo + dj) * R128_D;
                    let sl = w.poly_slice(col_j, col_scalars, n_cols, rho_off, &mut w_scratch);
                    let mut or_bits = 0i64;
                    for &v in sl {
                        or_bits |= v;
                    }
                    if or_bits == 0 {
                        continue;
                    }
                    any = true;
                    for i in 0..R128_D {
                        x1[i] = gl_from_i64(sl[i]);
                        x2[i] = p2_from_i64(sl[i]);
                    }
                    ntt.forward_p1(&mut x1);
                    ntt.forward_p2(&mut x2);
                    let a_j = &a_tile_ref[dj * kappa..(dj + 1) * kappa];
                    for k in 0..kappa {
                        let (mp1, mp2) = &a_j[k];
                        for s in 0..R128_D {
                            lp1[k][s] = gl_add_nc(lp1[k][s], gl_mul_nc(mp1[s], x1[s]));
                            lp2[k][s] = p2_add_nc(lp2[k][s], p2_mul_nc(mp2[s], x2[s]));
                        }
                    }
                }
                if !any {
                    return Q64SisNode::zero(kappa);
                }
                let mut node = Q64SisNode::zero(kappa);
                for k in 0..kappa {
                    ntt.inverse_p1(&mut lp1[k]);
                    ntt.inverse_p2(&mut lp2[k]);
                    for i in 0..R128_D {
                        node.polys[k][i] = crt_p1_p2_to_q(lp1[k][i], lp2[k][i]);
                    }
                }
                node
            });
            for (ai, tn) in tile_nodes.into_iter().enumerate() {
                let j = active_cols[ai];
                out[j] = out[j].add(&tn);
            }
        }
        tile_lo += cnt;
    }

    if single_crt {
        let nodes: Vec<Q64SisNode> = par_map_range(n_act, |ai| {
            let mut node = Q64SisNode::zero(kappa);
            for k in 0..kappa {
                let mut p1 = acc_p1[ai * kappa + k];
                let mut p2 = acc_p2[ai * kappa + k];
                ntt.inverse_p1(&mut p1);
                ntt.inverse_p2(&mut p2);
                for i in 0..R128_D {
                    node.polys[k][i] = crt_p1_p2_to_q(p1[i], p2[i]);
                }
            }
            node
        });
        for (ai, node) in nodes.into_iter().enumerate() {
            out[active_cols[ai]] = node;
        }
    }
    out
}

#[inline]
fn ntt_ext_poly_dual(ntt: &DualNegacyclicNtt128, x: &[Q64Ext; R128_D]) -> [[u64; R128_D]; 8] {
    let mut a = [[0u64; R128_D]; 8];
    for i in 0..R128_D {
        let v0 = q_canon(x[i].c0);
        let lo0 = v0 & 0xFFFF_FFFF;
        let hi0 = v0 >> 32;
        a[0][i] = lo0;
        a[1][i] = lo0;
        a[2][i] = hi0;
        a[3][i] = hi0;

        let v1 = q_canon(x[i].c1);
        let lo1 = v1 & 0xFFFF_FFFF;
        let hi1 = v1 >> 32;
        a[4][i] = lo1;
        a[5][i] = lo1;
        a[6][i] = hi1;
        a[7][i] = hi1;
    }
    ntt.forward_p1(&mut a[0]);
    ntt.forward_p2(&mut a[1]);
    ntt.forward_p1(&mut a[2]);
    ntt.forward_p2(&mut a[3]);
    ntt.forward_p1(&mut a[4]);
    ntt.forward_p2(&mut a[5]);
    ntt.forward_p1(&mut a[6]);
    ntt.forward_p2(&mut a[7]);
    a
}

#[inline]
fn intt_ext_poly_dual(ntt: &DualNegacyclicNtt128, a: &mut [[u64; R128_D]; 8]) -> [Q64Ext; R128_D] {
    ntt.inverse_p1(&mut a[0]);
    ntt.inverse_p2(&mut a[1]);
    ntt.inverse_p1(&mut a[2]);
    ntt.inverse_p2(&mut a[3]);
    ntt.inverse_p1(&mut a[4]);
    ntt.inverse_p2(&mut a[5]);
    ntt.inverse_p1(&mut a[6]);
    ntt.inverse_p2(&mut a[7]);
    let shift32 = 1u64 << 32;
    let mut out = [Q64Ext::ZERO; R128_D];
    for i in 0..R128_D {
        let c0 = q_add(
            crt_p1_p2_to_q(a[0][i], a[1][i]),
            talon_math::field::q64::q_mul(crt_p1_p2_to_q(a[2][i], a[3][i]), shift32),
        );
        let c1 = q_add(
            crt_p1_p2_to_q(a[4][i], a[5][i]),
            talon_math::field::q64::q_mul(crt_p1_p2_to_q(a[6][i], a[7][i]), shift32),
        );
        out[i] = Q64Ext { c0, c1 };
    }
    out
}

#[inline(always)]
fn ntt_ext_mac_dual(
    acc: &mut [[u64; R128_D]; 8],
    m_p1: &[u64; R128_D],
    m_p2: &[u64; R128_D],
    x: &[[u64; R128_D]; 8],
) {
    if let Some(avx) = Avx512Q64Token::try_new() {
        avx.gl_mac_slice(&mut acc[0], m_p1, &x[0]);
        avx.p2_mac_slice(&mut acc[1], m_p2, &x[1]);
        avx.gl_mac_slice(&mut acc[2], m_p1, &x[2]);
        avx.p2_mac_slice(&mut acc[3], m_p2, &x[3]);
        avx.gl_mac_slice(&mut acc[4], m_p1, &x[4]);
        avx.p2_mac_slice(&mut acc[5], m_p2, &x[5]);
        avx.gl_mac_slice(&mut acc[6], m_p1, &x[6]);
        avx.p2_mac_slice(&mut acc[7], m_p2, &x[7]);
        return;
    }
    for s in 0..R128_D {
        let mp1 = m_p1[s];
        let mp2 = m_p2[s];
        acc[0][s] = gl_add_nc(acc[0][s], gl_mul_nc(mp1, x[0][s]));
        acc[1][s] = p2_add_nc(acc[1][s], p2_mul_nc(mp2, x[1][s]));
        acc[2][s] = gl_add_nc(acc[2][s], gl_mul_nc(mp1, x[2][s]));
        acc[3][s] = p2_add_nc(acc[3][s], p2_mul_nc(mp2, x[3][s]));
        acc[4][s] = gl_add_nc(acc[4][s], gl_mul_nc(mp1, x[4][s]));
        acc[5][s] = p2_add_nc(acc[5][s], p2_mul_nc(mp2, x[5][s]));
        acc[6][s] = gl_add_nc(acc[6][s], gl_mul_nc(mp1, x[6][s]));
        acc[7][s] = p2_add_nc(acc[7][s], p2_mul_nc(mp2, x[7][s]));
    }
}

/// Expand `A^T alpha in F_{q^2}^{n_polys * 128}` for flat uniform `A` (3-prime IFMA on Zen 5, Dual-NTT portable).
pub(crate) fn flat_expand_transpose_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    n_polys: usize,
    alpha_flat: &[Q64Ext],
) -> Vec<Q64Ext> {
    flat_expand_transpose_masked_q64(key, ntt, ifma_ntt, kappa, n_polys, alpha_flat, None)
}

/// Expand `A^T alpha` directly in-place into `dst` (`n_polys * 128` elements), skipping periodic
/// zero-padding columns where `j % stride >= active` (zero temp `polys`/`flat` allocation!).
#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_expand_transpose_masked_into_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    n_polys: usize,
    alpha_flat: &[Q64Ext],
    mask: Option<(usize, usize)>,
    dst: &mut [Q64Ext],
) {
    debug_assert_eq!(alpha_flat.len(), kappa * R128_D);
    debug_assert_eq!(dst.len(), n_polys * R128_D);
    let mask_active = mask.filter(|&(act, st)| act < st);
    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) = Avx512IfmaToken::try_new().filter(|_| kappa <= FLAT_MAX_KAPPA) {
        let mut a0_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        let mut a1_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        for r in 0..3 {
            let plan = &ifma_ntt.plans[r];
            for k in 0..kappa {
                let base = k * R128_D;
                for i in 0..R128_D {
                    a0_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_flat[base + i].c0, plan.p);
                    a1_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_flat[base + i].c1, plan.p);
                }
                ifma.ifma_ntt128_fwd(&mut a0_ntt[r][k], plan);
                ifma.ifma_ntt128_fwd(&mut a1_ntt[r][k], plan);
            }
        }
        let a0_ref = &a0_ntt;
        let a1_ref = &a1_ntt;
        let fill_col = |j: usize, out_col: &mut [Q64Ext]| {
            if let Some((act, st)) = mask_active
                && (j % st) >= act
            {
                out_col.fill(Q64Ext::ZERO);
                return;
            }
            let mut raws = [[0u64; R128_D]; FLAT_MAX_KAPPA];
            for k in 0..kappa {
                raws[k] = negacyclic_adjoint_poly_q(&key.gen_poly(k, j));
            }
            let mut res_c0 = [[0u64; R128_D]; 3];
            let mut res_c1 = [[0u64; R128_D]; 3];
            let mut m_adj = [0u64; R128_D];
            for r in 0..3 {
                let plan = &ifma_ntt.plans[r];
                let mut c0_lo = [0u64; R128_D];
                let mut c0_hi = [0u64; R128_D];
                let mut c1_lo = [0u64; R128_D];
                let mut c1_hi = [0u64; R128_D];
                for k in 0..kappa {
                    let adj = &raws[k];
                    for i in 0..R128_D {
                        m_adj[i] = centered_q64_to_ifma_p(adj[i], plan.p);
                    }
                    ifma.ifma_ntt128_fwd(&mut m_adj, plan);
                    ifma.ifma_deferred_mac_128(&mut c0_lo, &mut c0_hi, &m_adj, &a0_ref[r][k]);
                    ifma.ifma_deferred_mac_128(&mut c1_lo, &mut c1_hi, &m_adj, &a1_ref[r][k]);
                }
                for i in 0..R128_D {
                    res_c0[r][i] = reduce_ifma_acc(c0_lo[i], c0_hi[i], plan.p, plan.c);
                    res_c1[r][i] = reduce_ifma_acc(c1_lo[i], c1_hi[i], plan.p, plan.c);
                }
                ifma.ifma_ntt128_inv(&mut res_c0[r], plan);
                ifma.ifma_ntt128_inv(&mut res_c1[r], plan);
            }
            for i in 0..R128_D {
                out_col[i] = Q64Ext {
                    c0: crt_ifma3_to_q(res_c0[0][i], res_c0[1][i], res_c0[2][i]),
                    c1: crt_ifma3_to_q(res_c1[0][i], res_c1[1][i], res_c1[2][i]),
                };
            }
        };
        if n_polys >= 8 {
            talon_math::config::par_for_chunks_mut(dst, R128_D, fill_col);
        } else {
            for (j, ch) in dst.chunks_mut(R128_D).enumerate() {
                fill_col(j, ch);
            }
        }
        return;
    }

    let _ = ifma_ntt;
    let alpha_ntt: Vec<[[u64; R128_D]; 8]> = (0..kappa)
        .map(|k| {
            let mut arr = [Q64Ext::ZERO; R128_D];
            arr.copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
            ntt_ext_poly_dual(ntt, &arr)
        })
        .collect();
    let alpha_ref = &alpha_ntt;
    let fill_col = |j: usize, out_col: &mut [Q64Ext]| {
        if let Some((act, st)) = mask_active
            && (j % st) >= act
        {
            out_col.fill(Q64Ext::ZERO);
            return;
        }
        let mut acc = [[0u64; R128_D]; 8];
        for k in 0..kappa {
            let adj = negacyclic_adjoint_poly_q(&key.gen_poly(k, j));
            let (ap1, ap2) = ntt.precompute_q(&adj);
            ntt_ext_mac_dual(&mut acc, &ap1, &ap2, &alpha_ref[k]);
        }
        let poly = intt_ext_poly_dual(ntt, &mut acc);
        out_col.copy_from_slice(&poly);
    };
    if n_polys >= 8 {
        talon_math::config::par_for_chunks_mut(dst, R128_D, fill_col);
    } else {
        for (j, ch) in dst.chunks_mut(R128_D).enumerate() {
            fill_col(j, ch);
        }
    }
}

/// Expand `A^T alpha` skipping periodic zero-padding columns where `j % stride >= active`
/// (exact bit-for-bit match to setting those unused padding columns of `A` to zero).
pub(crate) fn flat_expand_transpose_masked_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    n_polys: usize,
    alpha_flat: &[Q64Ext],
    mask: Option<(usize, usize)>,
) -> Vec<Q64Ext> {
    let mut flat = vec![Q64Ext::ZERO; n_polys * R128_D];
    flat_expand_transpose_masked_into_q64(
        key, ntt, ifma_ntt, kappa, n_polys, alpha_flat, mask, &mut flat,
    );
    flat
}

/// Split-root transpose expansion `[B_half^T alpha_left || B_half^T alpha_right]` sharing one pass
/// over `B_half` (`0 .. half_polys`) so each matrix entry is generated & NTT'd only once!
pub(crate) fn flat_expand_transpose_split_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    half_polys: usize,
    alpha_left: &[Q64Ext],
    alpha_right: &[Q64Ext],
) -> Vec<Q64Ext> {
    flat_expand_transpose_split_prefix_masked_q64(
        key,
        ntt,
        ifma_ntt,
        kappa,
        half_polys,
        half_polys,
        alpha_left,
        alpha_right,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_expand_transpose_split_prefix_masked_into_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    half_polys: usize,
    right_polys: usize,
    alpha_left: &[Q64Ext],
    alpha_right: &[Q64Ext],
    mask: Option<(usize, usize)>,
    dst: &mut [Q64Ext],
) {
    debug_assert!(right_polys <= half_polys);
    debug_assert_eq!(alpha_left.len(), kappa * R128_D);
    debug_assert_eq!(alpha_right.len(), kappa * R128_D);
    debug_assert_eq!(dst.len(), (half_polys + right_polys) * R128_D);
    let mask_active = mask.filter(|&(act, st)| act < st);
    let (dst_left, dst_right) = dst.split_at_mut(half_polys * R128_D);
    let (dl_paired, dl_tail) = dst_left.split_at_mut(right_polys * R128_D);

    #[cfg(target_arch = "x86_64")]
    if let Some(ifma) = Avx512IfmaToken::try_new().filter(|_| kappa <= FLAT_MAX_KAPPA) {
        let mut l0_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        let mut l1_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        let mut r0_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        let mut r1_ntt = vec![vec![[0u64; R128_D]; kappa]; 3];
        for r in 0..3 {
            let plan = &ifma_ntt.plans[r];
            for k in 0..kappa {
                let base = k * R128_D;
                for i in 0..R128_D {
                    l0_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_left[base + i].c0, plan.p);
                    l1_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_left[base + i].c1, plan.p);
                    r0_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_right[base + i].c0, plan.p);
                    r1_ntt[r][k][i] = centered_q64_to_ifma_p(alpha_right[base + i].c1, plan.p);
                }
                ifma.ifma_ntt128_fwd(&mut l0_ntt[r][k], plan);
                ifma.ifma_ntt128_fwd(&mut l1_ntt[r][k], plan);
                ifma.ifma_ntt128_fwd(&mut r0_ntt[r][k], plan);
                ifma.ifma_ntt128_fwd(&mut r1_ntt[r][k], plan);
            }
        }
        let fill_pair = |j: usize, out_l: &mut [Q64Ext], out_r: Option<&mut [Q64Ext]>| {
            if let Some((act, st)) = mask_active
                && (j % st) >= act
            {
                out_l.fill(Q64Ext::ZERO);
                if let Some(or) = out_r {
                    or.fill(Q64Ext::ZERO);
                }
                return;
            }
            let do_right = out_r.is_some();
            let mut raws = [[0u64; R128_D]; FLAT_MAX_KAPPA];
            for k in 0..kappa {
                raws[k] = negacyclic_adjoint_poly_q(&key.gen_poly(k, j));
            }
            let mut lc0 = [[0u64; R128_D]; 3];
            let mut lc1 = [[0u64; R128_D]; 3];
            let mut rc0 = [[0u64; R128_D]; 3];
            let mut rc1 = [[0u64; R128_D]; 3];
            let mut m_adj = [0u64; R128_D];
            for r in 0..3 {
                let plan = &ifma_ntt.plans[r];
                let (mut l0_lo, mut l0_hi, mut l1_lo, mut l1_hi) = (
                    [0u64; R128_D],
                    [0u64; R128_D],
                    [0u64; R128_D],
                    [0u64; R128_D],
                );
                let (mut r0_lo, mut r0_hi, mut r1_lo, mut r1_hi) = (
                    [0u64; R128_D],
                    [0u64; R128_D],
                    [0u64; R128_D],
                    [0u64; R128_D],
                );
                for k in 0..kappa {
                    let adj = &raws[k];
                    for i in 0..R128_D {
                        m_adj[i] = centered_q64_to_ifma_p(adj[i], plan.p);
                    }
                    ifma.ifma_ntt128_fwd(&mut m_adj, plan);
                    ifma.ifma_deferred_mac_128(&mut l0_lo, &mut l0_hi, &m_adj, &l0_ntt[r][k]);
                    ifma.ifma_deferred_mac_128(&mut l1_lo, &mut l1_hi, &m_adj, &l1_ntt[r][k]);
                    if do_right {
                        ifma.ifma_deferred_mac_128(&mut r0_lo, &mut r0_hi, &m_adj, &r0_ntt[r][k]);
                        ifma.ifma_deferred_mac_128(&mut r1_lo, &mut r1_hi, &m_adj, &r1_ntt[r][k]);
                    }
                }
                for i in 0..R128_D {
                    lc0[r][i] = reduce_ifma_acc(l0_lo[i], l0_hi[i], plan.p, plan.c);
                    lc1[r][i] = reduce_ifma_acc(l1_lo[i], l1_hi[i], plan.p, plan.c);
                }
                ifma.ifma_ntt128_inv(&mut lc0[r], plan);
                ifma.ifma_ntt128_inv(&mut lc1[r], plan);
                if do_right {
                    for i in 0..R128_D {
                        rc0[r][i] = reduce_ifma_acc(r0_lo[i], r0_hi[i], plan.p, plan.c);
                        rc1[r][i] = reduce_ifma_acc(r1_lo[i], r1_hi[i], plan.p, plan.c);
                    }
                    ifma.ifma_ntt128_inv(&mut rc0[r], plan);
                    ifma.ifma_ntt128_inv(&mut rc1[r], plan);
                }
            }
            for i in 0..R128_D {
                out_l[i] = Q64Ext {
                    c0: crt_ifma3_to_q(lc0[0][i], lc0[1][i], lc0[2][i]),
                    c1: crt_ifma3_to_q(lc1[0][i], lc1[1][i], lc1[2][i]),
                };
            }
            if let Some(or) = out_r {
                for i in 0..R128_D {
                    or[i] = Q64Ext {
                        c0: crt_ifma3_to_q(rc0[0][i], rc0[1][i], rc0[2][i]),
                        c1: crt_ifma3_to_q(rc1[0][i], rc1[1][i], rc1[2][i]),
                    };
                }
            }
        };
        if right_polys > 0 {
            talon_math::config::par_for_2chunks_mut(dl_paired, dst_right, R128_D, |j, ol, or| {
                fill_pair(j, ol, Some(or))
            });
        }
        if !dl_tail.is_empty() {
            talon_math::config::par_for_chunks_mut(dl_tail, R128_D, |dj, ol| {
                fill_pair(right_polys + dj, ol, None);
            });
        }
        return;
    }

    let _ = ifma_ntt;
    let al_ntt: Vec<[[u64; R128_D]; 8]> = (0..kappa)
        .map(|k| {
            let mut arr = [Q64Ext::ZERO; R128_D];
            arr.copy_from_slice(&alpha_left[k * R128_D..(k + 1) * R128_D]);
            ntt_ext_poly_dual(ntt, &arr)
        })
        .collect();
    let ar_ntt: Vec<[[u64; R128_D]; 8]> = (0..kappa)
        .map(|k| {
            let mut arr = [Q64Ext::ZERO; R128_D];
            arr.copy_from_slice(&alpha_right[k * R128_D..(k + 1) * R128_D]);
            ntt_ext_poly_dual(ntt, &arr)
        })
        .collect();
    let fill_pair = |j: usize, out_l: &mut [Q64Ext], out_r: Option<&mut [Q64Ext]>| {
        if let Some((act, st)) = mask_active
            && (j % st) >= act
        {
            out_l.fill(Q64Ext::ZERO);
            if let Some(or) = out_r {
                or.fill(Q64Ext::ZERO);
            }
            return;
        }
        let do_right = out_r.is_some();
        let mut acc_l = [[0u64; R128_D]; 8];
        let mut acc_r = [[0u64; R128_D]; 8];
        for k in 0..kappa {
            let adj = negacyclic_adjoint_poly_q(&key.gen_poly(k, j));
            let (ap1, ap2) = ntt.precompute_q(&adj);
            ntt_ext_mac_dual(&mut acc_l, &ap1, &ap2, &al_ntt[k]);
            if do_right {
                ntt_ext_mac_dual(&mut acc_r, &ap1, &ap2, &ar_ntt[k]);
            }
        }
        let pl = intt_ext_poly_dual(ntt, &mut acc_l);
        out_l.copy_from_slice(&pl);
        if let Some(or) = out_r {
            let pr = intt_ext_poly_dual(ntt, &mut acc_r);
            or.copy_from_slice(&pr);
        }
    };
    if right_polys > 0 {
        talon_math::config::par_for_2chunks_mut(dl_paired, dst_right, R128_D, |j, ol, or| {
            fill_pair(j, ol, Some(or));
        });
    }
    if !dl_tail.is_empty() {
        talon_math::config::par_for_chunks_mut(dl_tail, R128_D, |dj, ol| {
            fill_pair(right_polys + dj, ol, None);
        });
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_expand_transpose_split_prefix_masked_q64(
    key: FlatStreamKey,
    ntt: &DualNegacyclicNtt128,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    half_polys: usize,
    right_polys: usize,
    alpha_left: &[Q64Ext],
    alpha_right: &[Q64Ext],
    mask: Option<(usize, usize)>,
) -> Vec<Q64Ext> {
    let mut flat = vec![Q64Ext::ZERO; (half_polys + right_polys) * R128_D];
    flat_expand_transpose_split_prefix_masked_into_q64(
        key,
        ntt,
        ifma_ntt,
        kappa,
        half_polys,
        right_polys,
        alpha_left,
        alpha_right,
        mask,
        &mut flat,
    );
    flat
}

/// Zero-NTT verifier contraction for flat uniform `A`: computes the `kappa` contracted polynomials
/// `aks[k][i] = sum_{j=0}^{n_cols-1} eq_poly[j] * A[k, j][i] (mod Q64_P)` in parallel across
/// `(k, j-chunk)` using fused 8-wide AVX-512 SplitMix64 + lazy-carry accumulation!
pub(crate) fn flat_contract_rows_q64(
    key: FlatStreamKey,
    kappa: usize,
    eq_poly: &[Q64Ext],
) -> Vec<[Q64Ext; R128_D]> {
    let n_cols = eq_poly.len();
    let contract_slice = |k: usize, j_lo: usize, j_hi: usize| -> [Q64Ext; R128_D] {
        let mut out = [Q64Ext::ZERO; R128_D];
        let sl = &eq_poly[j_lo..j_hi];
        if let Some(ifma) = Avx512IfmaToken::try_new() {
            ifma.q64_flat_stream_comb_ifma(key.k0, key.k1, k, j_lo, sl, &mut out);
            return out;
        }
        if let Some(avx) = Avx512Q64Token::try_new().filter(|_| sl.len() <= 65536) {
            avx.q64_flat_stream_comb(key.k0, key.k1, k, j_lo, sl, &mut out);
            return out;
        }
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        for (dj, &ej) in sl.iter().enumerate() {
            if ej.c0 == 0 && ej.c1 == 0 {
                continue;
            }
            let raw = key.gen_poly(k, j_lo + dj);
            for i in 0..R128_D {
                acc[i].add_scaled_u64(ej, raw[i]);
            }
        }
        for i in 0..R128_D {
            out[i] = acc[i].finalize();
        }
        out
    };

    // Keep each chunk <= 65536 (for AVX-512 lazy-carry bound) and saturate multi-core verifiers!
    let nt = num_threads().max(1);
    let min_chunks = n_cols.div_ceil(65536);
    let desired_chunks = if n_cols >= 512 && nt > 1 {
        ((nt * 4).div_ceil(kappa))
            .clamp(1, 32)
            .min(n_cols / 128)
            .max(min_chunks)
    } else {
        min_chunks
    };
    let n_chunks = desired_chunks.max(1);
    let total_tasks = kappa * n_chunks;
    let chunk_len = n_cols.div_ceil(n_chunks);

    if total_tasks >= 2 && n_cols >= 64 && nt > 1 {
        let partials: Vec<[Q64Ext; R128_D]> = par_map_range(total_tasks, |tid| {
            let k = tid / n_chunks;
            let ci = tid % n_chunks;
            let j_lo = ci * chunk_len;
            if j_lo >= n_cols {
                return [Q64Ext::ZERO; R128_D];
            }
            let j_hi = (j_lo + chunk_len).min(n_cols);
            contract_slice(k, j_lo, j_hi)
        });
        let mut aks = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for k in 0..kappa {
            for ci in 0..n_chunks {
                let pt = &partials[k * n_chunks + ci];
                for i in 0..R128_D {
                    aks[k][i] = aks[k][i].add(pt[i]);
                }
            }
        }
        aks
    } else {
        let mut aks = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for (k, ak) in aks.iter_mut().enumerate() {
            for ci in 0..n_chunks {
                let j_lo = ci * chunk_len;
                if j_lo >= n_cols {
                    break;
                }
                let j_hi = (j_lo + chunk_len).min(n_cols);
                let pt = contract_slice(k, j_lo, j_hi);
                for i in 0..R128_D {
                    ak[i] = ak[i].add(pt[i]);
                }
            }
        }
        aks
    }
}

/// Zero-NTT verifier contraction skipping periodic zero-padding columns where `j % stride >= active`.
pub(crate) fn flat_contract_rows_masked_q64(
    key: FlatStreamKey,
    kappa: usize,
    eq_poly: &[Q64Ext],
    active_in_stride: usize,
    stride: usize,
) -> Vec<[Q64Ext; R128_D]> {
    if active_in_stride >= stride {
        return flat_contract_rows_q64(key, kappa, eq_poly);
    }
    let n_cols = eq_poly.len();
    debug_assert_eq!(n_cols % stride, 0);
    let n_groups = n_cols / stride;
    let contract_groups = |k: usize, g_lo: usize, g_hi: usize| -> [Q64Ext; R128_D] {
        let mut out = [Q64Ext::ZERO; R128_D];
        if let Some(ifma) = Avx512IfmaToken::try_new() {
            ifma.q64_flat_stream_comb_ifma_masked(
                key.k0,
                key.k1,
                k,
                g_lo,
                g_hi - g_lo,
                active_in_stride,
                stride,
                eq_poly,
                &mut out,
            );
            return out;
        }
        if let Some(avx) = Avx512Q64Token::try_new().filter(|_| active_in_stride <= 65536) {
            let mut tmp = [Q64Ext::ZERO; R128_D];
            for g in g_lo..g_hi {
                let j_lo = g * stride;
                avx.q64_flat_stream_comb(
                    key.k0,
                    key.k1,
                    k,
                    j_lo,
                    &eq_poly[j_lo..j_lo + active_in_stride],
                    &mut tmp,
                );
                for i in 0..R128_D {
                    out[i] = out[i].add(tmp[i]);
                }
            }
            return out;
        }
        let mut acc = [Q64ExtAcc::ZERO; R128_D];
        for g in g_lo..g_hi {
            let j_lo = g * stride;
            for (dj, &ej) in eq_poly[j_lo..j_lo + active_in_stride].iter().enumerate() {
                if ej.c0 == 0 && ej.c1 == 0 {
                    continue;
                }
                let raw = key.gen_poly(k, j_lo + dj);
                for i in 0..R128_D {
                    acc[i].add_scaled_u64(ej, raw[i]);
                }
            }
        }
        for i in 0..R128_D {
            out[i] = acc[i].finalize();
        }
        out
    };

    let nt = num_threads().max(1);
    let n_chunks = if n_groups >= 8 && nt > 1 {
        ((nt * 4).div_ceil(kappa))
            .clamp(1, 32)
            .min(n_groups / 4)
            .max(1)
    } else {
        1
    };
    let total_tasks = kappa * n_chunks;
    let grp_chunk = n_groups.div_ceil(n_chunks);
    if total_tasks >= 2 && n_groups >= 4 && nt > 1 {
        let partials: Vec<[Q64Ext; R128_D]> = par_map_range(total_tasks, |tid| {
            let k = tid / n_chunks;
            let ci = tid % n_chunks;
            let g_lo = ci * grp_chunk;
            if g_lo >= n_groups {
                return [Q64Ext::ZERO; R128_D];
            }
            let g_hi = (g_lo + grp_chunk).min(n_groups);
            contract_groups(k, g_lo, g_hi)
        });
        let mut aks = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for k in 0..kappa {
            for ci in 0..n_chunks {
                let pt = &partials[k * n_chunks + ci];
                for i in 0..R128_D {
                    aks[k][i] = aks[k][i].add(pt[i]);
                }
            }
        }
        aks
    } else {
        (0..kappa)
            .map(|k| contract_groups(k, 0, n_groups))
            .collect()
    }
}

/// Prepare `(aks, cur, eq_coeff)` for flat verifier MLE `(A^T alpha)~(r)`.
pub(crate) fn flat_eval_transpose_parts(
    key: FlatStreamKey,
    kappa: usize,
    n_polys: usize,
    alpha_flat: &[Q64Ext],
    r: &[Q64Ext],
) -> (Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>, Vec<Q64Ext>) {
    flat_eval_transpose_masked_parts(key, kappa, n_polys, alpha_flat, r, None)
}

/// Prepare `(aks, cur, eq_coeff)` for flat verifier MLE skipping periodic zero-padding columns.
pub(crate) fn flat_eval_transpose_masked_parts(
    key: FlatStreamKey,
    kappa: usize,
    n_polys: usize,
    alpha_flat: &[Q64Ext],
    r: &[Q64Ext],
    mask: Option<(usize, usize)>,
) -> (Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>, Vec<Q64Ext>) {
    let log_n = n_polys.trailing_zeros() as usize;
    debug_assert_eq!(alpha_flat.len(), kappa * R128_D);
    debug_assert_eq!(r.len(), R128_LOG_D + log_n);

    let eq_coeff = build_eq_table_q64_lsb(&r[..R128_LOG_D]);
    let eq_poly = build_eq_table_q64_lsb(&r[R128_LOG_D..]);
    let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
    for k in 0..kappa {
        cur[k].copy_from_slice(&alpha_flat[k * R128_D..(k + 1) * R128_D]);
    }
    let aks = match mask {
        Some((act, st)) if act < st => flat_contract_rows_masked_q64(key, kappa, &eq_poly, act, st),
        _ => flat_contract_rows_q64(key, kappa, &eq_poly),
    };
    (aks, cur, eq_coeff)
}

/// Prepare `(aks, cur, eq_coeff)` for split-root flat verifier MLE over `B_half` (`n_polys / 2` cols).
pub(crate) fn flat_eval_transpose_split_parts(
    key: FlatStreamKey,
    kappa: usize,
    n_polys: usize,
    alpha_left: &[Q64Ext],
    alpha_right: &[Q64Ext],
    r: &[Q64Ext],
) -> (Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>, Vec<Q64Ext>) {
    flat_eval_transpose_split_masked_parts(key, kappa, n_polys, alpha_left, alpha_right, r, None)
}

pub(crate) fn flat_eval_transpose_split_masked_parts(
    key: FlatStreamKey,
    kappa: usize,
    n_polys: usize,
    alpha_left: &[Q64Ext],
    alpha_right: &[Q64Ext],
    r: &[Q64Ext],
    mask: Option<(usize, usize)>,
) -> (Vec<[Q64Ext; R128_D]>, Vec<[Q64Ext; R128_D]>, Vec<Q64Ext>) {
    let log_n = n_polys.trailing_zeros() as usize;
    debug_assert!(n_polys >= 2);
    debug_assert_eq!(alpha_left.len(), kappa * R128_D);
    debug_assert_eq!(alpha_right.len(), kappa * R128_D);
    debug_assert_eq!(r.len(), R128_LOG_D + log_n);

    let top_bit = r[r.len() - 1];
    let one_minus = Q64Ext::ONE.sub(top_bit);
    let mut cur = vec![[Q64Ext::ZERO; R128_D]; kappa];
    for k in 0..kappa {
        let base = k * R128_D;
        for i in 0..R128_D {
            cur[k][i] = alpha_left[base + i]
                .mul(one_minus)
                .add(alpha_right[base + i].mul(top_bit));
        }
    }
    let eq_coeff = build_eq_table_q64_lsb(&r[..R128_LOG_D]);
    let eq_poly = build_eq_table_q64_lsb(&r[R128_LOG_D..r.len() - 1]);
    let aks = match mask {
        Some((act, st)) if act < st => flat_contract_rows_masked_q64(key, kappa, &eq_poly, act, st),
        _ => flat_contract_rows_q64(key, kappa, &eq_poly),
    };
    (aks, cur, eq_coeff)
}

/// Descriptor for one flat Ajtai matrix contraction inside a unified multi-matrix Rayon batch.
pub(crate) struct FlatContractJob<'a> {
    pub key: FlatStreamKey,
    pub kappa: usize,
    pub eq_poly: &'a [Q64Ext],
    pub mask: Option<(usize, usize)>,
}

/// Execute multiple flat Ajtai verifier contractions (`a_tree`, `b_tree`, `b_tree_b`, `b_z_tree`)
/// inside ONE unified Rayon `par_map_range` of work-balanced slices (eliminates nested `par_join`
/// load imbalance across 16 cores!).
pub(crate) fn flat_contract_batch_q64(jobs: &[FlatContractJob<'_>]) -> Vec<Vec<[Q64Ext; R128_D]>> {
    let nt = num_threads().max(1);
    if nt <= 1 {
        return jobs
            .iter()
            .map(|j| match j.mask {
                Some((act, st)) if act < st => {
                    flat_contract_rows_masked_q64(j.key, j.kappa, j.eq_poly, act, st)
                }
                _ => flat_contract_rows_q64(j.key, j.kappa, j.eq_poly),
            })
            .collect();
    }

    let eff_cols: Vec<usize> = jobs
        .iter()
        .map(|j| match j.mask {
            Some((act, st)) if act < st => (j.eq_poly.len() / st) * act,
            _ => j.eq_poly.len(),
        })
        .collect();
    let total_work: usize = jobs
        .iter()
        .zip(&eff_cols)
        .map(|(j, &ec)| j.kappa * ec)
        .sum();
    if total_work == 0 {
        return jobs
            .iter()
            .map(|j| vec![[Q64Ext::ZERO; R128_D]; j.kappa])
            .collect();
    }

    // Target ~4 equal-work tasks per thread across all matrices combined.
    let target_tasks = (nt * 4).max(16);
    let target_slice_work = total_work.div_ceil(target_tasks).max(256);

    // (job_idx, row_k, start_idx, end_idx) where start/end are col indices (unmasked) or group indices (masked).
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(target_tasks * 2);
    for (ji, j) in jobs.iter().enumerate() {
        let ec = eff_cols[ji];
        if ec == 0 || j.kappa == 0 {
            continue;
        }
        match j.mask {
            Some((act, st)) if act < st => {
                let n_groups = j.eq_poly.len() / st;
                let n_chunks = ec.div_ceil(target_slice_work).min(n_groups).max(1);
                let grp_chunk = n_groups.div_ceil(n_chunks);
                for k in 0..j.kappa {
                    let mut g = 0usize;
                    while g < n_groups {
                        let g_hi = (g + grp_chunk).min(n_groups);
                        tasks.push((ji, k, g, g_hi));
                        g = g_hi;
                    }
                }
            }
            _ => {
                let n_cols = j.eq_poly.len();
                let min_chunks = n_cols.div_ceil(65536);
                let n_chunks = n_cols
                    .div_ceil(target_slice_work)
                    .max(min_chunks)
                    .min(n_cols)
                    .max(1);
                let col_chunk = n_cols.div_ceil(n_chunks);
                for k in 0..j.kappa {
                    let mut c = 0usize;
                    while c < n_cols {
                        let c_hi = (c + col_chunk).min(n_cols);
                        tasks.push((ji, k, c, c_hi));
                        c = c_hi;
                    }
                }
            }
        }
    }

    let ifma_tok = Avx512IfmaToken::try_new();
    let avx_tok = Avx512Q64Token::try_new();
    let partials: Vec<[Q64Ext; R128_D]> = par_map_range(tasks.len(), |tid| {
        let (ji, k, lo, hi) = tasks[tid];
        let j = &jobs[ji];
        let mut out = [Q64Ext::ZERO; R128_D];
        match j.mask {
            Some((act, st)) if act < st => {
                if let Some(ifma) = ifma_tok {
                    ifma.q64_flat_stream_comb_ifma_masked(
                        j.key.k0,
                        j.key.k1,
                        k,
                        lo,
                        hi - lo,
                        act,
                        st,
                        j.eq_poly,
                        &mut out,
                    );
                } else if let Some(avx) = avx_tok.filter(|_| act <= 65536) {
                    let mut tmp = [Q64Ext::ZERO; R128_D];
                    for g in lo..hi {
                        let j_lo = g * st;
                        avx.q64_flat_stream_comb(
                            j.key.k0,
                            j.key.k1,
                            k,
                            j_lo,
                            &j.eq_poly[j_lo..j_lo + act],
                            &mut tmp,
                        );
                        for i in 0..R128_D {
                            out[i] = out[i].add(tmp[i]);
                        }
                    }
                } else {
                    let mut acc = [Q64ExtAcc::ZERO; R128_D];
                    for g in lo..hi {
                        let j_lo = g * st;
                        for (dj, &ej) in j.eq_poly[j_lo..j_lo + act].iter().enumerate() {
                            if ej.c0 == 0 && ej.c1 == 0 {
                                continue;
                            }
                            let raw = j.key.gen_poly(k, j_lo + dj);
                            for i in 0..R128_D {
                                acc[i].add_scaled_u64(ej, raw[i]);
                            }
                        }
                    }
                    for i in 0..R128_D {
                        out[i] = acc[i].finalize();
                    }
                }
            }
            _ => {
                let sl = &j.eq_poly[lo..hi];
                if let Some(ifma) = ifma_tok {
                    ifma.q64_flat_stream_comb_ifma(j.key.k0, j.key.k1, k, lo, sl, &mut out);
                } else if let Some(avx) = avx_tok.filter(|_| sl.len() <= 65536) {
                    avx.q64_flat_stream_comb(j.key.k0, j.key.k1, k, lo, sl, &mut out);
                } else {
                    let mut acc = [Q64ExtAcc::ZERO; R128_D];
                    for (dj, &ej) in sl.iter().enumerate() {
                        if ej.c0 == 0 && ej.c1 == 0 {
                            continue;
                        }
                        let raw = j.key.gen_poly(k, lo + dj);
                        for i in 0..R128_D {
                            acc[i].add_scaled_u64(ej, raw[i]);
                        }
                    }
                    for i in 0..R128_D {
                        out[i] = acc[i].finalize();
                    }
                }
            }
        }
        out
    });

    let mut results: Vec<Vec<[Q64Ext; R128_D]>> = jobs
        .iter()
        .map(|j| vec![[Q64Ext::ZERO; R128_D]; j.kappa])
        .collect();
    for ((ji, k, _, _), pt) in tasks.into_iter().zip(partials) {
        let dst = &mut results[ji][k];
        for i in 0..R128_D {
            dst[i] = dst[i].add(pt[i]);
        }
    }
    results
}
