//! Zero-byte seed-streamed flat uniform Ajtai engine (`FlatStreamKey`) over
//! $R_q = \Z_q\[Y\]/(Y^{128} + 1)$ for $q = 2^{64} - 59$.
//!
//! Used across every outer commitment matrix ($\bm A_i, \bm B_i, \bm B_{i,b}, \bm B_{z,i}$)
//! and `Fanned` tail matrix so every commitment reduces strictly to unstructured flat Module-SIS with:
//! - **0-byte parameter storage & 0 ms setup** (16-byte SHAKE256-derived FIPS-197 AES-128-CTR key),
//! - **$O(1)$ (`~20 KiB`/thread) streaming commit RAM** for `commit_i64` / `commit_half_i64`,
//! - **L2-hot `rho`-tiled batch commit** (`flat_commit_many_cols_view`) amortizing matrix NTTs
//!   across all $m_i$ columns with register-tiled AVX-512IFMA MAC and zero internal tree merges, and
//! - **Zero-NTT verifier contraction** (`flat_eval_transpose_at_q64`) using fused VAES-512 + IFMA.

use talon_math::aes128::Aes128Key;
use talon_math::arch::avx512::{Avx512IfmaToken, Avx512Q64Token};
#[cfg(target_arch = "x86_64")]
use talon_math::config::par_scope;
use talon_math::config::{num_threads, par_map_range};
use talon_math::field::goldilocks::{gl_add_nc, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{
    DualNegacyclicNtt128, Q64Ext, Q64ExtAcc, R128_D, R128_LOG_D, build_eq_table_q64_lsb,
    crt_p1_p2_to_q, negacyclic_adjoint_poly_q, p2_add_nc, p2_from_i64, p2_mul_nc, q_add, q_canon,
};
use talon_math::ring::ifma_ntt::IfmaCrtNtt128;
#[cfg(target_arch = "x86_64")]
use talon_math::ring::ifma_ntt::centered_q64_to_ifma_p;
use talon_math::transcript::Shake256;

#[cfg(target_arch = "x86_64")]
use crate::bridge::{OneHotIndices, SparseOneHotWitness};
use crate::gadget::{KR_ELL_G, gadget_decompose_q64_b8};
use crate::tree_ajtai::Q64SisNode;

const FLAT_TILE_POLYS: usize = 64;
#[cfg(target_arch = "x86_64")]
const FLAT_IFMA_SUBTILE_POLYS: usize = 128;
#[cfg(target_arch = "x86_64")]
const FLAT_DENSE_TILE_POLYS: usize = 256;
#[cfg(target_arch = "x86_64")]
const FLAT_MAX_KAPPA: usize = 12;

/// Compact deterministic key generating an unstructured flat uniform matrix
/// $\bm M \in R_q^{\kappa \times N}$ on the fly via SHAKE256-seeded FIPS-197 AES-128-CTR
/// with exact `< Q64_P` rejection sampling (VAES-512 / AES-NI / ARMv8-AES / scalar bit-exact).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatStreamKey {
    pub aes: Aes128Key,
}

impl FlatStreamKey {
    pub fn from_seed(seed: &[u8; 32], domain: u64) -> Self {
        let mut s = Shake256::new();
        s.absorb(b"KESTREL_FLAT_Q64_AES128_V1:");
        s.absorb(seed);
        s.absorb(&domain.to_le_bytes());
        let mut key_bytes = [0u8; 16];
        s.squeeze(&mut key_bytes);
        Self {
            aes: Aes128Key::new(key_bytes),
        }
    }

    #[inline]
    pub fn key_bytes(&self) -> &[u8; 16] {
        self.aes.key_bytes()
    }

    #[inline]
    pub fn rk(&self) -> &[[u8; 16]; 11] {
        &self.aes.rk
    }

    /// Generate canonical uniform polynomial `M[k, j] in R_q` (`< Q64_P`), bit-exact across
    /// VAES-512, AES-NI, ARMv8-AES, and portable FIPS-197 scalar Rust.
    #[inline]
    pub fn gen_poly(&self, k: usize, j: usize) -> [u64; R128_D] {
        let mut out = [0u64; R128_D];
        self.aes.gen_poly_q64(k, j, &mut out);
        out
    }

    /// Generate doubled `[-M[k, j] || +M[k, j]]` coefficient table for zero-NTT sparse one-hot Ajtai.
    #[inline]
    pub fn gen_poly_ext(&self, k: usize, j: usize) -> [u64; 2 * R128_D] {
        let mut ext = [0u64; 2 * R128_D];
        self.aes.gen_poly_ext_q64(k, j, &mut ext);
        ext
    }
}

/// Zero-copy Stage-0 witness view supporting dense `i64`, compact `i16` / signed-byte `i8`,
/// streaming 2x16-bit balanced limb-major `i32`, and streaming base-`2^8` `F_q` (`Q64B8`)
/// without materializing `256 MiB–4 GiB` `Vec<i64>` buffers.
#[derive(Clone, Copy)]
pub enum FlatWitness<'a> {
    I64(&'a [i64]),
    I16(&'a [i16]),
    I8(&'a [i8]),
    /// `vals` has length `L = (n_cols / 2) * r_i * 128` (`n_cols` even); columns `0..n_cols/2`
    /// stream low balanced 16-bit limbs `d0 in [-32768, 32767]`, and columns `n_cols/2..n_cols`
    /// stream high limbs `d1 in [-32768, 32768]` with `d0 + 2^16 * d1 == v` exact over `Z`.
    I32B16(&'a [i32]),
    /// Streaming base-field `F_q` balanced base-`2^8` limb-major decomposition (`8 * domain_len`
    /// logical scalars; `vals.len() <= domain_len` with trailing entries implicitly zero).
    /// Bit-exact with `decompose_q64_poly_b8` padded to `8 * domain_len` with zero `Vec<i64>`!
    Q64B8 {
        vals: &'a [u64],
        domain_len: usize,
    },
}

/// Unpack up to 128 base-field `u64`s at `vals[elem_off..]` into all 8 balanced base-`2^8`
/// signed digit polynomials (`[-128, 128]` in `i16`), returning an 8-bit mask of non-zero limbs.
#[inline]
pub(crate) fn unpack_q64_b8_8limbs_128(
    vals: &[u64],
    elem_off: usize,
    dst: &mut [[i16; R128_D]; KR_ELL_G],
) -> u8 {
    if elem_off >= vals.len() {
        return 0;
    }
    let avail = (vals.len() - elem_off).min(R128_D);
    for limb in dst.iter_mut() {
        limb.fill(0);
    }
    let mut or_l = [0i16; KR_ELL_G];
    let sl = &vals[elem_off..elem_off + avail];
    for (i, &v) in sl.iter().enumerate() {
        if v != 0 {
            let ds = gadget_decompose_q64_b8(v);
            for l in 0..KR_ELL_G {
                let d = ds[l] as i16;
                dst[l][i] = d;
                or_l[l] |= d;
            }
        }
    }
    let mut nz_mask = 0u8;
    for (l, &om) in or_l.iter().enumerate() {
        if om != 0 {
            nz_mask |= 1u8 << l;
        }
    }
    nz_mask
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
            Self::Q64B8 { domain_len, .. } => KR_ELL_G * domain_len,
        }
    }

    /// Return `true` iff every logical scalar fits inside `i16` (`[-32768, 32767]`).
    #[inline]
    pub(crate) fn fits_i16(&self) -> bool {
        match *self {
            Self::I16(_) | Self::I8(_) | Self::Q64B8 { .. } => true,
            Self::I32B16(_) => false,
            Self::I64(w) => w
                .iter()
                .all(|&v| v >= i16::MIN as i64 && v <= i16::MAX as i64),
        }
    }

    /// Write the full logical `i16` representation into `dst` (caller must verify `fits_i16()`).
    pub(crate) fn write_dense_i16_into(&self, dst: &mut [i16]) {
        debug_assert_eq!(dst.len(), self.logical_len());
        match *self {
            Self::I64(w) => {
                for (d, &s) in dst.iter_mut().zip(w.iter()) {
                    *d = s as i16;
                }
            }
            Self::I16(w) => dst.copy_from_slice(w),
            Self::I8(w) => {
                for (d, &s) in dst.iter_mut().zip(w.iter()) {
                    *d = s as i16;
                }
            }
            Self::Q64B8 { vals, domain_len } => {
                dst.fill(0);
                for (i, &v) in vals.iter().enumerate() {
                    if v != 0 {
                        let ds = gadget_decompose_q64_b8(v);
                        for l in 0..KR_ELL_G {
                            dst[l * domain_len + i] = ds[l] as i16;
                        }
                    }
                }
            }
            Self::I32B16(_) => unreachable!("I32B16 high limb can reach +32768 > i16::MAX"),
        }
    }

    /// Write the full logical `i64` representation into `dst` (used only for small tail-only fallbacks).
    pub(crate) fn write_dense_i64_into(&self, dst: &mut [i64]) {
        debug_assert_eq!(dst.len(), self.logical_len());
        match *self {
            Self::I64(w) => dst.copy_from_slice(w),
            Self::I16(w) => {
                for (d, &s) in dst.iter_mut().zip(w.iter()) {
                    *d = s as i64;
                }
            }
            Self::I8(w) => {
                for (d, &s) in dst.iter_mut().zip(w.iter()) {
                    *d = s as i64;
                }
            }
            Self::I32B16(w) => {
                let len = w.len();
                for (i, &v) in w.iter().enumerate() {
                    let rem = v as i64;
                    let d0 = (rem as u16) as i16 as i64;
                    let d1 = (rem - d0) >> 16;
                    dst[i] = d0;
                    dst[len + i] = d1;
                }
            }
            Self::Q64B8 { vals, domain_len } => {
                dst.fill(0);
                for (i, &v) in vals.iter().enumerate() {
                    if v != 0 {
                        let ds = gadget_decompose_q64_b8(v);
                        for l in 0..KR_ELL_G {
                            dst[l * domain_len + i] = ds[l];
                        }
                    }
                }
            }
        }
    }

    /// Borrow (for `I64`) or decode into an L1-hot stack buffer (for `I16`/`I8`/`I32B16`/`Q64B8`)
    /// one degree-128 polynomial at `(col_j, rho)` (`col_scalars = r_i * 128`).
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
            Self::Q64B8 { vals, domain_len } => {
                let idx = col_j * col_scalars + rho_off;
                if domain_len >= R128_D {
                    let limb_l = idx / domain_len;
                    let elem_off = idx % domain_len;
                    if limb_l >= KR_ELL_G || elem_off >= vals.len() {
                        scratch.fill(0);
                        return scratch;
                    }
                    let avail = (vals.len() - elem_off).min(R128_D);
                    for i in 0..avail {
                        let v = vals[elem_off + i];
                        scratch[i] = if v == 0 {
                            0
                        } else {
                            gadget_decompose_q64_b8(v)[limb_l]
                        };
                    }
                    if avail < R128_D {
                        scratch[avail..].fill(0);
                    }
                } else {
                    for i in 0..R128_D {
                        let flat = idx + i;
                        let limb_l = flat / domain_len;
                        let elem_off = flat % domain_len;
                        scratch[i] = if limb_l < KR_ELL_G && elem_off < vals.len() {
                            let v = vals[elem_off];
                            if v == 0 {
                                0
                            } else {
                                gadget_decompose_q64_b8(v)[limb_l]
                            }
                        } else {
                            0
                        };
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
            Self::Q64B8 { vals, domain_len } => {
                if n_cols >= KR_ELL_G
                    && n_cols.is_multiple_of(KR_ELL_G)
                    && domain_len >= R128_D
                    && domain_len == (n_cols / KR_ELL_G) * col_scalars
                {
                    let cols_per_limb = n_cols / KR_ELL_G;
                    let mut out = vec![0u64; n_cols];
                    for j_sub in 0..cols_per_limb {
                        if j_sub * col_scalars < vals.len() {
                            for l in 0..KR_ELL_G {
                                out[l * cols_per_limb + j_sub] = 128;
                            }
                        }
                    }
                    out
                } else {
                    vec![128u64; n_cols]
                }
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
            let cnt = FLAT_IFMA_SUBTILE_POLYS.min(n_range - off_j);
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
                        key.rk(),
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
                        ifma.ifma_reduce_acc_add_128(
                            &acc_lo[r][k],
                            &acc_hi[r][k],
                            &mut acc_mod[r][k],
                            plan.p,
                            plan.c,
                        );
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
                ifma.ifma_crt2_to_q_128(&acc_mod[0][k], &acc_mod[1][k], &mut out.polys[k]);
            }
        } else {
            for k in 0..kappa {
                ifma.ifma_crt3_to_q_128(
                    &acc_mod[0][k],
                    &acc_mod[1][k],
                    &acc_mod[2][k],
                    &mut out.polys[k],
                );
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

        let mut off_j = 0usize;
        while off_j < n_range {
            let cnt = FLAT_IFMA_SUBTILE_POLYS.min(n_range - off_j);
            for r in 0..n_primes {
                for k in 0..kappa {
                    acc_lo[r][k] = [0u64; R128_D];
                    acc_hi[r][k] = [0u64; R128_D];
                }
            }
            let mut any = false;
            for dj in 0..cnt {
                let sl = &w_range[(off_j + dj) * R128_D..(off_j + dj + 1) * R128_D];
                let or_mag = ifma.ifma_i16_to_p_128(sl, &mut x_p[0], ifma_ntt.plans[0].p);
                if or_mag == 0 {
                    continue;
                }
                any = true;
                ifma.ifma_ntt128_fwd(&mut x_p[0], &ifma_ntt.plans[0]);
                for r in 1..n_primes {
                    let plan = &ifma_ntt.plans[r];
                    let _ = ifma.ifma_i16_to_p_128(sl, &mut x_p[r], plan.p);
                    ifma.ifma_ntt128_fwd(&mut x_p[r], plan);
                }
                let j_abs = j_lo + off_j + dj;
                for k in 0..kappa {
                    ifma.q64_flat_gen_poly_ifma(
                        key.rk(),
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
                        ifma.ifma_reduce_acc_add_128(
                            &acc_lo[r][k],
                            &acc_hi[r][k],
                            &mut acc_mod[r][k],
                            plan.p,
                            plan.c,
                        );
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
                ifma.ifma_crt2_to_q_128(&acc_mod[0][k], &acc_mod[1][k], &mut out.polys[k]);
            }
        } else {
            for k in 0..kappa {
                ifma.ifma_crt3_to_q_128(
                    &acc_mod[0][k],
                    &acc_mod[1][k],
                    &acc_mod[2][k],
                    &mut out.polys[k],
                );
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

    // Statically skip the full-DRAM `col_max_abs` scan for narrow witnesses (`I8`, `I16`, `I32B16`, `Q64B8`)
    // whenever `r_i * type_bound <= 2^28` (guaranteed exact 2-prime IFMA CRT; zero polys are still
    // skipped in O(1) inside the tile loop via `or_mag == 0`).
    let mut active_cols = Vec::with_capacity(n_cols);
    let mut global_max_abs = 0u64;
    let grouped_q64_b8 = matches!(
        w,
        FlatWitness::Q64B8 { domain_len, .. }
            if n_cols >= KR_ELL_G
                && n_cols.is_multiple_of(KR_ELL_G)
                && domain_len >= R128_D
                && domain_len == (n_cols / KR_ELL_G) * col_scalars
    );
    match w {
        FlatWitness::Q64B8 { vals, .. } if grouped_q64_b8 => {
            let cols_per_limb = n_cols / KR_ELL_G;
            for j_sub in 0..cols_per_limb {
                if j_sub * col_scalars < vals.len() {
                    for l in 0..KR_ELL_G {
                        active_cols.push(l * cols_per_limb + j_sub);
                    }
                }
            }
            global_max_abs = 128;
        }
        FlatWitness::Q64B8 { .. } => {
            active_cols.extend(0..n_cols);
            global_max_abs = 128;
        }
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
        // Pre-allocate `a_by_prime` and per-worker IFMA scratch buffers ONCE outside the tile
        // loop (eliminating thousands of per-tile 256 KiB `mmap`/`munmap` allocations!).
        let nt = num_threads().max(1);
        let sub_cap = FLAT_IFMA_SUBTILE_POLYS.min(r_i);
        let n_groups = if grouped_q64_b8 { n_act / KR_ELL_G } else { 0 };
        let n_pairs = n_act.div_ceil(2);
        let n_workers = if grouped_q64_b8 {
            (nt * 2).min(n_groups).max(1)
        } else {
            nt.min(n_pairs).max(1)
        };
        let mut x_scratches = vec![vec![[[0u64; R128_D]; 2]; sub_cap]; n_workers];
        let mut limbs_scratches = if grouped_q64_b8 {
            vec![vec![[[0i16; R128_D]; KR_ELL_G]; sub_cap]; n_workers]
        } else {
            Vec::new()
        };
        let mut a_p0 = vec![[0u64; R128_D]; FLAT_DENSE_TILE_POLYS.min(r_i) * kappa];
        let mut a_p1 = vec![[0u64; R128_D]; FLAT_DENSE_TILE_POLYS.min(r_i) * kappa];
        let mut a_p2 = if n_primes == 3 {
            vec![[0u64; R128_D]; FLAT_DENSE_TILE_POLYS.min(r_i) * kappa]
        } else {
            Vec::new()
        };
        let mut tile_lo = 0usize;
        while tile_lo < r_i {
            let cnt = FLAT_DENSE_TILE_POLYS.min(r_i - tile_lo);
            let total_entries = cnt * kappa;
            // Generate & forward-NTT all `n_primes` DIRECTLY into contiguous `a_p0/a_p1(/a_p2)` in ONE parallel pass!
            let ch = total_entries.div_ceil(nt * 2).max(1);
            if n_primes == 2 {
                talon_math::config::par_for_2chunks_mut(
                    &mut a_p0[..total_entries],
                    &mut a_p1[..total_entries],
                    ch,
                    |ci, s0, s1| {
                        let base = ci * ch;
                        let mut polys = [[0u64; R128_D]; 3];
                        for di in 0..s0.len() {
                            let idx = base + di;
                            let dj = idx / kappa;
                            let k = idx % kappa;
                            ifma.q64_flat_gen_poly_ifma(
                                key.rk(),
                                k,
                                tile_lo + dj,
                                &ifma_ntt.plans,
                                2,
                                &mut polys,
                            );
                            s0[di] = polys[0];
                            s1[di] = polys[1];
                        }
                    },
                );
            } else {
                let mut i0 = a_p0[..total_entries].chunks_mut(ch);
                let mut i1 = a_p1[..total_entries].chunks_mut(ch);
                let mut i2 = a_p2[..total_entries].chunks_mut(ch);
                par_scope(|s| {
                    let mut ci = 0usize;
                    while let (Some(s0), Some(s1), Some(s2)) = (i0.next(), i1.next(), i2.next()) {
                        let base = ci * ch;
                        ci += 1;
                        s.spawn(move || {
                            let mut polys = [[0u64; R128_D]; 3];
                            for di in 0..s0.len() {
                                let idx = base + di;
                                let dj = idx / kappa;
                                let k = idx % kappa;
                                ifma.q64_flat_gen_poly_ifma(
                                    key.rk(),
                                    k,
                                    tile_lo + dj,
                                    &ifma_ntt.plans,
                                    3,
                                    &mut polys,
                                );
                                s0[di] = polys[0];
                                s1[di] = polys[1];
                                s2[di] = polys[2];
                            }
                        });
                    }
                });
            }

            let active_ref = &active_cols;
            let a_planes: [&[[u64; R128_D]]; 3] =
                [&a_p0[..total_entries], &a_p1[..total_entries], &a_p2];
            let half_cols = n_cols >> 1;

            if grouped_q64_b8 {
                let FlatWitness::Q64B8 { vals, .. } = w else {
                    unreachable!()
                };
                // Single-DRAM-pass 8-limb streaming Q64B8 commit: unpacks `vals` ONCE per subtile
                // for all 8 limbs, skips every all-zero limb pair, and reuses pre-allocated scratch!
                let groups_per_worker = n_groups.div_ceil(n_workers);
                let worker_len = groups_per_worker * KR_ELL_G * col_stride;
                par_scope(|s| {
                    for (wi, (worker_dst, (x_buf, limbs_buf))) in acc_mod
                        .chunks_mut(worker_len)
                        .zip(x_scratches.iter_mut().zip(limbs_scratches.iter_mut()))
                        .enumerate()
                    {
                        let grp_start = wi * groups_per_worker;
                        s.spawn(move || {
                            let mut nz_masks = [0u8; FLAT_IFMA_SUBTILE_POLYS];
                            let mut x_nz = [[false; 2]; FLAT_IFMA_SUBTILE_POLYS];
                            for (local_g, dst_grp) in
                                worker_dst.chunks_mut(KR_ELL_G * col_stride).enumerate()
                            {
                                let grp_idx = grp_start + local_g;
                                let j_sub = active_ref[grp_idx * KR_ELL_G];
                                let col_base = j_sub * col_scalars;
                                let mut sub_lo = 0usize;
                                while sub_lo < cnt {
                                    let sub_cnt = FLAT_IFMA_SUBTILE_POLYS.min(cnt - sub_lo);
                                    let mut union_mask = 0u8;
                                    for sdj in 0..sub_cnt {
                                        let elem_off = col_base + (tile_lo + sub_lo + sdj) * R128_D;
                                        let m = unpack_q64_b8_8limbs_128(
                                            vals,
                                            elem_off,
                                            &mut limbs_buf[sdj],
                                        );
                                        nz_masks[sdj] = m;
                                        union_mask |= m;
                                    }
                                    if union_mask != 0 {
                                        for r in 0..n_primes {
                                            let plan = &ifma_ntt.plans[r];
                                            let a_plane = &a_planes[r][sub_lo * kappa..];
                                            for pair in 0..4usize {
                                                let l0 = pair * 2;
                                                let l1 = l0 + 1;
                                                if (union_mask & (3u8 << l0)) == 0 {
                                                    continue;
                                                }
                                                for sdj in 0..sub_cnt {
                                                    let m = nz_masks[sdj];
                                                    if ((m >> l0) & 1) != 0 {
                                                        let _ = ifma.ifma_i16_to_p_128(
                                                            &limbs_buf[sdj][l0],
                                                            &mut x_buf[sdj][0],
                                                            plan.p,
                                                        );
                                                        ifma.ifma_ntt128_fwd(
                                                            &mut x_buf[sdj][0],
                                                            plan,
                                                        );
                                                        x_nz[sdj][0] = true;
                                                    } else {
                                                        x_nz[sdj][0] = false;
                                                    }
                                                    if ((m >> l1) & 1) != 0 {
                                                        let _ = ifma.ifma_i16_to_p_128(
                                                            &limbs_buf[sdj][l1],
                                                            &mut x_buf[sdj][1],
                                                            plan.p,
                                                        );
                                                        ifma.ifma_ntt128_fwd(
                                                            &mut x_buf[sdj][1],
                                                            plan,
                                                        );
                                                        x_nz[sdj][1] = true;
                                                    } else {
                                                        x_nz[sdj][1] = false;
                                                    }
                                                }
                                                let pair_dst = &mut dst_grp
                                                    [l0 * col_stride..(l0 + 2) * col_stride];
                                                let (d0, d1) = pair_dst.split_at_mut(col_stride);
                                                ifma.ifma_accum_subtile(
                                                    a_plane,
                                                    x_buf.as_slice(),
                                                    &x_nz,
                                                    sub_cnt,
                                                    kappa,
                                                    plan,
                                                    &mut d0[r * kappa..(r + 1) * kappa],
                                                    Some(&mut d1[r * kappa..(r + 1) * kappa]),
                                                );
                                            }
                                        }
                                    }
                                    sub_lo += sub_cnt;
                                }
                            }
                        });
                    }
                });
                tile_lo += cnt;
                continue;
            }

            // Process coarse column-pair chunks reusing pre-allocated per-worker `x_buf` with
            // 128-poly L2-hot sub-tiles, fused ZMM unpacking, and register-tiled `ifma_accum_subtile`!
            let pairs_per_worker = n_pairs.div_ceil(n_workers);
            let worker_len = pairs_per_worker * 2 * col_stride;
            par_scope(|s| {
                for (wi, (worker_dst, x_buf)) in acc_mod
                    .chunks_mut(worker_len)
                    .zip(x_scratches.iter_mut())
                    .enumerate()
                {
                    let pair_start = wi * pairs_per_worker;
                    s.spawn(move || {
                        let mut x_nz = [[false; 2]; FLAT_IFMA_SUBTILE_POLYS];
                        let mut w_scratch = [0i64; R128_D];
                        for (local_p, dst_chunk) in
                            worker_dst.chunks_mut(2 * col_stride).enumerate()
                        {
                            let nb = dst_chunk.len() / col_stride;
                            let c_base = (pair_start + local_p) * 2;

                            let paired_i32 = matches!(w, FlatWitness::I32B16(_))
                                && nb == 2
                                && active_ref[c_base] < half_cols
                                && active_ref[c_base + 1] == active_ref[c_base] + half_cols;

                            let mut sub_lo = 0usize;
                            while sub_lo < cnt {
                                let sub_cnt = FLAT_IFMA_SUBTILE_POLYS.min(cnt - sub_lo);
                                for r in 0..n_primes {
                                    let plan = &ifma_ntt.plans[r];
                                    let a_plane = &a_planes[r][sub_lo * kappa..];
                                    let mut any_sub = false;
                                    if paired_i32 {
                                        let FlatWitness::I32B16(ws) = w else {
                                            unreachable!()
                                        };
                                        let col_base = active_ref[c_base] * col_scalars;
                                        for sdj in 0..sub_cnt {
                                            let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                            let src = &ws
                                                [col_base + rho_off..col_base + rho_off + R128_D];
                                            let [xb0, xb1] = &mut x_buf[sdj];
                                            let (o0, o1) =
                                                ifma.ifma_i32_b16_to_p_128(src, xb0, xb1, plan.p);
                                            if o0 != 0 {
                                                any_sub = true;
                                                x_nz[sdj][0] = true;
                                                ifma.ifma_ntt128_fwd(xb0, plan);
                                            } else {
                                                x_nz[sdj][0] = false;
                                            }
                                            if o1 != 0 {
                                                any_sub = true;
                                                x_nz[sdj][1] = true;
                                                ifma.ifma_ntt128_fwd(xb1, plan);
                                            } else {
                                                x_nz[sdj][1] = false;
                                            }
                                        }
                                    } else {
                                        for sdj in 0..sub_cnt {
                                            let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                            for b in 0..nb {
                                                let col_j = active_ref[c_base + b];
                                                let or_mag = match w {
                                                    FlatWitness::I64(ws) => {
                                                        let off = col_j * col_scalars + rho_off;
                                                        ifma.ifma_i64_small_to_p_128(
                                                            &ws[off..off + R128_D],
                                                            &mut x_buf[sdj][b],
                                                            plan.p,
                                                        )
                                                    }
                                                    FlatWitness::I16(ws) => {
                                                        let off = col_j * col_scalars + rho_off;
                                                        ifma.ifma_i16_to_p_128(
                                                            &ws[off..off + R128_D],
                                                            &mut x_buf[sdj][b],
                                                            plan.p,
                                                        )
                                                    }
                                                    FlatWitness::I8(ws) => {
                                                        let off = col_j * col_scalars + rho_off;
                                                        ifma.ifma_i8_to_p_128(
                                                            &ws[off..off + R128_D],
                                                            &mut x_buf[sdj][b],
                                                            plan.p,
                                                        )
                                                    }
                                                    FlatWitness::I32B16(_)
                                                    | FlatWitness::Q64B8 { .. } => {
                                                        let sl = w.poly_slice(
                                                            col_j,
                                                            col_scalars,
                                                            n_cols,
                                                            rho_off,
                                                            &mut w_scratch,
                                                        );
                                                        ifma.ifma_i64_small_to_p_128(
                                                            sl,
                                                            &mut x_buf[sdj][b],
                                                            plan.p,
                                                        )
                                                    }
                                                };
                                                if or_mag != 0 {
                                                    any_sub = true;
                                                    x_nz[sdj][b] = true;
                                                    ifma.ifma_ntt128_fwd(&mut x_buf[sdj][b], plan);
                                                } else {
                                                    x_nz[sdj][b] = false;
                                                }
                                            }
                                        }
                                    }
                                    if any_sub {
                                        if nb == 2 {
                                            let (d0, d1) = dst_chunk.split_at_mut(col_stride);
                                            ifma.ifma_accum_subtile(
                                                a_plane,
                                                x_buf.as_slice(),
                                                &x_nz,
                                                sub_cnt,
                                                kappa,
                                                plan,
                                                &mut d0[r * kappa..(r + 1) * kappa],
                                                Some(&mut d1[r * kappa..(r + 1) * kappa]),
                                            );
                                        } else {
                                            ifma.ifma_accum_subtile(
                                                a_plane,
                                                x_buf.as_slice(),
                                                &x_nz,
                                                sub_cnt,
                                                kappa,
                                                plan,
                                                &mut dst_chunk[r * kappa..(r + 1) * kappa],
                                                None,
                                            );
                                        }
                                    }
                                }
                                sub_lo += sub_cnt;
                            }
                        }
                    });
                }
            });
            tile_lo += cnt;
        }

        // Single parallel pass for inverse NTT + vectorized 8-wide Garner CRT!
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
                    ifma.ifma_crt2_to_q_128(&inv_p[0][k], &inv_p[1][k], &mut node.polys[k]);
                }
            } else {
                for k in 0..kappa {
                    ifma.ifma_crt3_to_q_128(
                        &inv_p[0][k],
                        &inv_p[1][k],
                        &inv_p[2][k],
                        &mut node.polys[k],
                    );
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
        if single_crt && grouped_q64_b8 {
            let FlatWitness::Q64B8 { vals, .. } = w else {
                unreachable!()
            };
            let n_groups = n_act / KR_ELL_G;
            type DualGroupPolys = (Vec<Vec<[u64; R128_D]>>, Vec<Vec<[u64; R128_D]>>);
            let grp_parts: Vec<DualGroupPolys> = par_map_range(n_groups, |gi| {
                let j_sub = active_ref[gi * KR_ELL_G];
                let col_base = j_sub * col_scalars;
                let mut lp1 = vec![vec![[0u64; R128_D]; kappa]; KR_ELL_G];
                let mut lp2 = vec![vec![[0u64; R128_D]; kappa]; KR_ELL_G];
                let mut limbs = [[0i16; R128_D]; KR_ELL_G];
                let mut x1 = [0u64; R128_D];
                let mut x2 = [0u64; R128_D];
                let avx_q64 = Avx512Q64Token::try_new();
                for dj in 0..cnt {
                    let elem_off = col_base + (tile_lo + dj) * R128_D;
                    let nz_mask = unpack_q64_b8_8limbs_128(vals, elem_off, &mut limbs);
                    if nz_mask == 0 {
                        continue;
                    }
                    let a_j = &a_tile_ref[dj * kappa..(dj + 1) * kappa];
                    for l in 0..KR_ELL_G {
                        if ((nz_mask >> l) & 1) == 0 {
                            continue;
                        }
                        let sl = &limbs[l];
                        for i in 0..R128_D {
                            let v = sl[i] as i64;
                            x1[i] = gl_from_i64(v);
                            x2[i] = p2_from_i64(v);
                        }
                        ntt.forward_p1(&mut x1);
                        ntt.forward_p2(&mut x2);
                        for k in 0..kappa {
                            let (mp1, mp2) = &a_j[k];
                            if let Some(avx) = avx_q64 {
                                avx.gl_mac_slice(&mut lp1[l][k], mp1, &x1);
                                avx.p2_mac_slice(&mut lp2[l][k], mp2, &x2);
                                continue;
                            }
                            for s in 0..R128_D {
                                lp1[l][k][s] = gl_add_nc(lp1[l][k][s], gl_mul_nc(mp1[s], x1[s]));
                                lp2[l][k][s] = p2_add_nc(lp2[l][k][s], p2_mul_nc(mp2[s], x2[s]));
                            }
                        }
                    }
                }
                (lp1, lp2)
            });
            for (gi, (lp1, lp2)) in grp_parts.into_iter().enumerate() {
                for l in 0..KR_ELL_G {
                    let ai = gi * KR_ELL_G + l;
                    for k in 0..kappa {
                        let dst1 = &mut acc_p1[ai * kappa + k];
                        let dst2 = &mut acc_p2[ai * kappa + k];
                        for s in 0..R128_D {
                            dst1[s] = gl_add_nc(dst1[s], lp1[l][k][s]);
                            dst2[s] = p2_add_nc(dst2[s], lp2[l][k][s]);
                        }
                    }
                }
            }
        } else if single_crt {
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

/// 2-prime AVX-512IFMA NTT batch commitment for dense one-hot witnesses (`k_len <= 32`, e.g.,
/// Jolt `K = 16` traces where each degree-128 polynomial carries `4–8` hot entries).
///
/// Shares every `A_hat` generation across all `active_m` columns in L2-hot 256-poly tiles,
/// skips cycles `t >= witness.nz_rows` in O(1), and precomputes the `all-k=0` forward NTT pattern
/// (`zero NTT` on all-`k=0` polynomials!). Bit-exact with zero-NTT coefficient-domain commit!
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn flat_commit_one_hot_ifma(
    key: FlatStreamKey,
    ifma_ntt: &IfmaCrtNtt128,
    kappa: usize,
    r_i: usize,
    active_m: usize,
    witness: &SparseOneHotWitness,
    ifma: Avx512IfmaToken,
) -> Vec<Q64SisNode> {
    debug_assert!(witness.k_len <= 32 && kappa <= FLAT_MAX_KAPPA);
    let col_scalars = r_i * R128_D;
    let log_t = witness.t_len.trailing_zeros() as usize;
    let log_k = witness.k_len.trailing_zeros() as usize;
    let t_mask = witness.t_len - 1;
    let cycles_per_poly = R128_D >> log_k;
    let single_col_poly = witness.t_len >= cycles_per_poly;

    // Precompute exact forward NTT of the all-`k=0` binary polynomial in both IFMA primes!
    let mut all_k0_hat = [[0u64; R128_D]; 2];
    for r in 0..2usize {
        for loc in 0..cycles_per_poly {
            all_k0_hat[r][loc << log_k] = 1;
        }
        ifma.ifma_ntt128_fwd(&mut all_k0_hat[r], &ifma_ntt.plans[r]);
    }

    const N_PRIMES: usize = 2;
    let col_stride = N_PRIMES * kappa;
    let mut acc_mod = vec![[0u64; R128_D]; active_m * col_stride];
    let tile_cap = FLAT_DENSE_TILE_POLYS.min(r_i);
    let mut a_p0 = vec![[0u64; R128_D]; tile_cap * kappa];
    let mut a_p1 = vec![[0u64; R128_D]; tile_cap * kappa];
    let nt = num_threads().max(1);
    let n_pairs = active_m.div_ceil(2);
    let n_workers = (nt * 2).min(n_pairs).max(1);
    let pairs_per_worker = n_pairs.div_ceil(n_workers);
    let worker_len = pairs_per_worker * 2 * col_stride;
    let sub_cap = FLAT_IFMA_SUBTILE_POLYS.min(r_i);
    let mut x_scratches = vec![vec![[[0u64; R128_D]; 2]; sub_cap]; n_workers];
    let fast_u8_k16: Option<&[Vec<u8>]> = match &witness.indices {
        OneHotIndices::U8(cols) if single_col_poly && witness.k_len == 16 => Some(cols.as_slice()),
        _ => None,
    };

    let mut tile_lo = 0usize;
    while tile_lo < r_i {
        let cnt = FLAT_DENSE_TILE_POLYS.min(r_i - tile_lo);
        let total_entries = cnt * kappa;
        let ch = total_entries.div_ceil(nt * 2).max(1);
        talon_math::config::par_for_2chunks_mut(
            &mut a_p0[..total_entries],
            &mut a_p1[..total_entries],
            ch,
            |ci, s0, s1| {
                let base = ci * ch;
                let mut polys = [[0u64; R128_D]; 3];
                for di in 0..s0.len() {
                    let idx = base + di;
                    let dj = idx / kappa;
                    let k = idx % kappa;
                    ifma.q64_flat_gen_poly_ifma(
                        key.rk(),
                        k,
                        tile_lo + dj,
                        &ifma_ntt.plans,
                        2,
                        &mut polys,
                    );
                    s0[di] = polys[0];
                    s1[di] = polys[1];
                }
            },
        );

        let a_planes: [&[[u64; R128_D]]; 2] = [&a_p0[..total_entries], &a_p1[..total_entries]];
        par_scope(|s| {
            for (wi, (worker_dst, x_buf)) in acc_mod
                .chunks_mut(worker_len)
                .zip(x_scratches.iter_mut())
                .enumerate()
            {
                let pair_start = wi * pairs_per_worker;
                s.spawn(move || {
                    let mut x_nz = [[false; 2]; FLAT_IFMA_SUBTILE_POLYS];
                    // Cache per-poly pattern across both primes (and packed 8-cycle u64 word for
                    // Jolt `K = 16` U8) so `witness` DRAM is read ONCE per tile!
                    // 0 = empty, 1 = all_k0, 2 = general fallback, 3 = packed 8-byte U8 (`K = 16`).
                    let mut pat_kind = [[0u8; 2]; FLAT_IFMA_SUBTILE_POLYS];
                    let mut pat_word = [[0u64; 2]; FLAT_IFMA_SUBTILE_POLYS];

                    for (local_p, dst_chunk) in worker_dst.chunks_mut(2 * col_stride).enumerate() {
                        let nb = dst_chunk.len() / col_stride;
                        let c_base = (pair_start + local_p) * 2;
                        let mut sub_lo = 0usize;
                        while sub_lo < cnt {
                            let sub_cnt = FLAT_IFMA_SUBTILE_POLYS.min(cnt - sub_lo);
                            let mut any_sub = false;
                            if let Some(u8_cols) = fast_u8_k16 {
                                for sdj in 0..sub_cnt {
                                    let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                    for b in 0..nb {
                                        let col_j = c_base + b;
                                        let cyc_start = (col_j * col_scalars + rho_off) >> 4;
                                        let c = cyc_start >> log_t;
                                        let t0 = cyc_start & t_mask;
                                        if c >= witness.num_cols || t0 >= witness.nz_rows {
                                            pat_kind[sdj][b] = 0;
                                            continue;
                                        }
                                        let w8 = if t0 + 8 <= witness.nz_rows {
                                            u64::from_le_bytes(
                                                u8_cols[c][t0..t0 + 8].try_into().unwrap(),
                                            )
                                        } else {
                                            let end_loc = witness.nz_rows - t0;
                                            let mut bytes = [0xFFu8; 8];
                                            bytes[..end_loc]
                                                .copy_from_slice(&u8_cols[c][t0..t0 + end_loc]);
                                            u64::from_le_bytes(bytes)
                                        };
                                        if w8 == u64::MAX {
                                            pat_kind[sdj][b] = 0;
                                        } else if w8 == 0 {
                                            pat_kind[sdj][b] = 1;
                                            any_sub = true;
                                        } else {
                                            pat_kind[sdj][b] = 3;
                                            pat_word[sdj][b] = w8;
                                            any_sub = true;
                                        }
                                    }
                                }
                            } else {
                                for sdj in 0..sub_cnt {
                                    let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                    for b in 0..nb {
                                        let col_j = c_base + b;
                                        let cyc_start = (col_j * col_scalars + rho_off) >> log_k;
                                        if single_col_poly {
                                            let c = cyc_start >> log_t;
                                            let t0 = cyc_start & t_mask;
                                            if c >= witness.num_cols || t0 >= witness.nz_rows {
                                                pat_kind[sdj][b] = 0;
                                                continue;
                                            }
                                            let end_loc =
                                                (witness.nz_rows - t0).min(cycles_per_poly);
                                            let mut nz_cnt = 0usize;
                                            let mut all_zero = end_loc == cycles_per_poly;
                                            for loc in 0..end_loc {
                                                if let Some(hk) = witness.get_hot(c, t0 + loc) {
                                                    nz_cnt += 1;
                                                    if hk != 0 {
                                                        all_zero = false;
                                                    }
                                                } else {
                                                    all_zero = false;
                                                }
                                            }
                                            if nz_cnt == 0 {
                                                pat_kind[sdj][b] = 0;
                                            } else if all_zero {
                                                pat_kind[sdj][b] = 1;
                                                any_sub = true;
                                            } else {
                                                pat_kind[sdj][b] = 2;
                                                any_sub = true;
                                            }
                                        } else {
                                            let mut nz_cnt = 0usize;
                                            for loc in 0..cycles_per_poly {
                                                let cyc_abs = cyc_start + loc;
                                                let c = cyc_abs >> log_t;
                                                let t = cyc_abs & t_mask;
                                                if c < witness.num_cols
                                                    && witness.get_hot(c, t).is_some()
                                                {
                                                    nz_cnt += 1;
                                                }
                                            }
                                            if nz_cnt == 0 {
                                                pat_kind[sdj][b] = 0;
                                            } else {
                                                pat_kind[sdj][b] = 2;
                                                any_sub = true;
                                            }
                                        }
                                    }
                                }
                            }
                            if !any_sub {
                                sub_lo += sub_cnt;
                                continue;
                            }

                            for r in 0..2usize {
                                let plan = &ifma_ntt.plans[r];
                                let a_plane = &a_planes[r][sub_lo * kappa..];
                                for sdj in 0..sub_cnt {
                                    let rho_off = (tile_lo + sub_lo + sdj) * R128_D;
                                    for b in 0..nb {
                                        match pat_kind[sdj][b] {
                                            0 => {
                                                x_nz[sdj][b] = false;
                                            }
                                            1 => {
                                                x_buf[sdj][b] = all_k0_hat[r];
                                                x_nz[sdj][b] = true;
                                            }
                                            3 => {
                                                let dst = &mut x_buf[sdj][b];
                                                dst.fill(0);
                                                let mut w = pat_word[sdj][b];
                                                for loc in 0..8usize {
                                                    let hk = (w & 0xFF) as usize;
                                                    w >>= 8;
                                                    if hk != 0xFF {
                                                        dst[(loc << 4) | hk] = 1;
                                                    }
                                                }
                                                ifma.ifma_ntt128_fwd(dst, plan);
                                                x_nz[sdj][b] = true;
                                            }
                                            _ => {
                                                let col_j = c_base + b;
                                                let cyc_start =
                                                    (col_j * col_scalars + rho_off) >> log_k;
                                                let dst = &mut x_buf[sdj][b];
                                                dst.fill(0);
                                                if single_col_poly {
                                                    let c = cyc_start >> log_t;
                                                    let t0 = cyc_start & t_mask;
                                                    let end_loc =
                                                        (witness.nz_rows - t0).min(cycles_per_poly);
                                                    for loc in 0..end_loc {
                                                        if let Some(hk) =
                                                            witness.get_hot(c, t0 + loc)
                                                        {
                                                            dst[(loc << log_k) | hk] = 1;
                                                        }
                                                    }
                                                } else {
                                                    for loc in 0..cycles_per_poly {
                                                        let cyc_abs = cyc_start + loc;
                                                        let c = cyc_abs >> log_t;
                                                        let t = cyc_abs & t_mask;
                                                        if c < witness.num_cols
                                                            && let Some(hk) = witness.get_hot(c, t)
                                                        {
                                                            dst[(loc << log_k) | hk] = 1;
                                                        }
                                                    }
                                                }
                                                ifma.ifma_ntt128_fwd(dst, plan);
                                                x_nz[sdj][b] = true;
                                            }
                                        }
                                    }
                                }
                                if nb == 2 {
                                    let (d0, d1) = dst_chunk.split_at_mut(col_stride);
                                    ifma.ifma_accum_subtile(
                                        a_plane,
                                        x_buf.as_slice(),
                                        &x_nz,
                                        sub_cnt,
                                        kappa,
                                        plan,
                                        &mut d0[r * kappa..(r + 1) * kappa],
                                        Some(&mut d1[r * kappa..(r + 1) * kappa]),
                                    );
                                } else {
                                    ifma.ifma_accum_subtile(
                                        a_plane,
                                        x_buf.as_slice(),
                                        &x_nz,
                                        sub_cnt,
                                        kappa,
                                        plan,
                                        &mut dst_chunk[r * kappa..(r + 1) * kappa],
                                        None,
                                    );
                                }
                            }
                            sub_lo += sub_cnt;
                        }
                    }
                });
            }
        });
        tile_lo += cnt;
    }

    let acc_ref = &acc_mod;
    par_map_range(active_m, |col_j| {
        let base = col_j * col_stride;
        let mut inv_p = [[[0u64; R128_D]; FLAT_MAX_KAPPA]; 2];
        for r in 0..2usize {
            let plan = &ifma_ntt.plans[r];
            for k in 0..kappa {
                inv_p[r][k] = acc_ref[base + r * kappa + k];
                ifma.ifma_ntt128_inv(&mut inv_p[r][k], plan);
            }
        }
        let mut node = Q64SisNode::zero(kappa);
        for k in 0..kappa {
            ifma.ifma_crt2_to_q_128(&inv_p[0][k], &inv_p[1][k], &mut node.polys[k]);
        }
        node
    })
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
            let mut c0_lo = [[0u64; R128_D]; 3];
            let mut c0_hi = [[0u64; R128_D]; 3];
            let mut c1_lo = [[0u64; R128_D]; 3];
            let mut c1_hi = [[0u64; R128_D]; 3];
            let mut adj_ntt = [[0u64; R128_D]; 3];
            for k in 0..kappa {
                ifma.q64_flat_gen_adj_ifma(key.rk(), k, j, &ifma_ntt.plans, &mut adj_ntt);
                for r in 0..3 {
                    ifma.ifma_deferred_mac_128(
                        &mut c0_lo[r],
                        &mut c0_hi[r],
                        &adj_ntt[r],
                        &a0_ref[r][k],
                    );
                    ifma.ifma_deferred_mac_128(
                        &mut c1_lo[r],
                        &mut c1_hi[r],
                        &adj_ntt[r],
                        &a1_ref[r][k],
                    );
                }
            }
            let mut res_c0 = [[0u64; R128_D]; 3];
            let mut res_c1 = [[0u64; R128_D]; 3];
            for r in 0..3 {
                let plan = &ifma_ntt.plans[r];
                ifma.ifma_reduce_acc_store_128(
                    &c0_lo[r],
                    &c0_hi[r],
                    &mut res_c0[r],
                    plan.p,
                    plan.c,
                );
                ifma.ifma_reduce_acc_store_128(
                    &c1_lo[r],
                    &c1_hi[r],
                    &mut res_c1[r],
                    plan.p,
                    plan.c,
                );
                ifma.ifma_ntt128_inv(&mut res_c0[r], plan);
                ifma.ifma_ntt128_inv(&mut res_c1[r], plan);
            }
            ifma.ifma_crt3_to_q64ext_128(&res_c0, &res_c1, out_col);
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
    debug_assert_eq!(alpha_left.len(), kappa * R128_D);
    debug_assert_eq!(alpha_right.len(), kappa * R128_D);
    debug_assert_eq!(dst.len(), (half_polys + right_polys) * R128_D);
    let mask_active = mask.filter(|&(act, st)| act < st);
    let paired = half_polys.min(right_polys);
    let (dst_left, dst_right) = dst.split_at_mut(half_polys * R128_D);
    let (dl_paired, dl_tail) = dst_left.split_at_mut(paired * R128_D);
    let (dr_paired, dr_tail) = dst_right.split_at_mut(paired * R128_D);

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
        let fill_pair = |j: usize, out_l: Option<&mut [Q64Ext]>, out_r: Option<&mut [Q64Ext]>| {
            if let Some((act, st)) = mask_active
                && (j % st) >= act
            {
                if let Some(ol) = out_l {
                    ol.fill(Q64Ext::ZERO);
                }
                if let Some(or) = out_r {
                    or.fill(Q64Ext::ZERO);
                }
                return;
            }
            let do_left = out_l.is_some();
            let do_right = out_r.is_some();
            let mut l0_lo = [[0u64; R128_D]; 3];
            let mut l0_hi = [[0u64; R128_D]; 3];
            let mut l1_lo = [[0u64; R128_D]; 3];
            let mut l1_hi = [[0u64; R128_D]; 3];
            let mut r0_lo = [[0u64; R128_D]; 3];
            let mut r0_hi = [[0u64; R128_D]; 3];
            let mut r1_lo = [[0u64; R128_D]; 3];
            let mut r1_hi = [[0u64; R128_D]; 3];
            let mut adj_ntt = [[0u64; R128_D]; 3];
            for k in 0..kappa {
                ifma.q64_flat_gen_adj_ifma(key.rk(), k, j, &ifma_ntt.plans, &mut adj_ntt);
                for r in 0..3 {
                    if do_left {
                        ifma.ifma_deferred_mac_128(
                            &mut l0_lo[r],
                            &mut l0_hi[r],
                            &adj_ntt[r],
                            &l0_ntt[r][k],
                        );
                        ifma.ifma_deferred_mac_128(
                            &mut l1_lo[r],
                            &mut l1_hi[r],
                            &adj_ntt[r],
                            &l1_ntt[r][k],
                        );
                    }
                    if do_right {
                        ifma.ifma_deferred_mac_128(
                            &mut r0_lo[r],
                            &mut r0_hi[r],
                            &adj_ntt[r],
                            &r0_ntt[r][k],
                        );
                        ifma.ifma_deferred_mac_128(
                            &mut r1_lo[r],
                            &mut r1_hi[r],
                            &adj_ntt[r],
                            &r1_ntt[r][k],
                        );
                    }
                }
            }
            let mut lc0 = [[0u64; R128_D]; 3];
            let mut lc1 = [[0u64; R128_D]; 3];
            let mut rc0 = [[0u64; R128_D]; 3];
            let mut rc1 = [[0u64; R128_D]; 3];
            for r in 0..3 {
                let plan = &ifma_ntt.plans[r];
                if do_left {
                    ifma.ifma_reduce_acc_store_128(
                        &l0_lo[r],
                        &l0_hi[r],
                        &mut lc0[r],
                        plan.p,
                        plan.c,
                    );
                    ifma.ifma_reduce_acc_store_128(
                        &l1_lo[r],
                        &l1_hi[r],
                        &mut lc1[r],
                        plan.p,
                        plan.c,
                    );
                    ifma.ifma_ntt128_inv(&mut lc0[r], plan);
                    ifma.ifma_ntt128_inv(&mut lc1[r], plan);
                }
                if do_right {
                    ifma.ifma_reduce_acc_store_128(
                        &r0_lo[r],
                        &r0_hi[r],
                        &mut rc0[r],
                        plan.p,
                        plan.c,
                    );
                    ifma.ifma_reduce_acc_store_128(
                        &r1_lo[r],
                        &r1_hi[r],
                        &mut rc1[r],
                        plan.p,
                        plan.c,
                    );
                    ifma.ifma_ntt128_inv(&mut rc0[r], plan);
                    ifma.ifma_ntt128_inv(&mut rc1[r], plan);
                }
            }
            if let Some(ol) = out_l {
                ifma.ifma_crt3_to_q64ext_128(&lc0, &lc1, ol);
            }
            if let Some(or) = out_r {
                ifma.ifma_crt3_to_q64ext_128(&rc0, &rc1, or);
            }
        };
        if paired > 0 {
            talon_math::config::par_for_2chunks_mut(dl_paired, dr_paired, R128_D, |j, ol, or| {
                fill_pair(j, Some(ol), Some(or))
            });
        }
        if !dl_tail.is_empty() {
            talon_math::config::par_for_chunks_mut(dl_tail, R128_D, |dj, ol| {
                fill_pair(paired + dj, Some(ol), None);
            });
        }
        if !dr_tail.is_empty() {
            talon_math::config::par_for_chunks_mut(dr_tail, R128_D, |dj, or| {
                fill_pair(paired + dj, None, Some(or));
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
    let fill_pair = |j: usize, out_l: Option<&mut [Q64Ext]>, out_r: Option<&mut [Q64Ext]>| {
        if let Some((act, st)) = mask_active
            && (j % st) >= act
        {
            if let Some(ol) = out_l {
                ol.fill(Q64Ext::ZERO);
            }
            if let Some(or) = out_r {
                or.fill(Q64Ext::ZERO);
            }
            return;
        }
        let do_left = out_l.is_some();
        let do_right = out_r.is_some();
        let mut acc_l = [[0u64; R128_D]; 8];
        let mut acc_r = [[0u64; R128_D]; 8];
        for k in 0..kappa {
            let adj = negacyclic_adjoint_poly_q(&key.gen_poly(k, j));
            let (ap1, ap2) = ntt.precompute_q(&adj);
            if do_left {
                ntt_ext_mac_dual(&mut acc_l, &ap1, &ap2, &al_ntt[k]);
            }
            if do_right {
                ntt_ext_mac_dual(&mut acc_r, &ap1, &ap2, &ar_ntt[k]);
            }
        }
        if let Some(ol) = out_l {
            let pl = intt_ext_poly_dual(ntt, &mut acc_l);
            ol.copy_from_slice(&pl);
        }
        if let Some(or) = out_r {
            let pr = intt_ext_poly_dual(ntt, &mut acc_r);
            or.copy_from_slice(&pr);
        }
    };
    if paired > 0 {
        talon_math::config::par_for_2chunks_mut(dl_paired, dr_paired, R128_D, |j, ol, or| {
            fill_pair(j, Some(ol), Some(or));
        });
    }
    if !dl_tail.is_empty() {
        talon_math::config::par_for_chunks_mut(dl_tail, R128_D, |dj, ol| {
            fill_pair(paired + dj, Some(ol), None);
        });
    }
    if !dr_tail.is_empty() {
        talon_math::config::par_for_chunks_mut(dr_tail, R128_D, |dj, or| {
            fill_pair(paired + dj, None, Some(or));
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
/// row pairs `(2p, 2p+1)` and `j`-chunks using 2-row batched VAES-512 + AVX-512IFMA accumulation
/// (saturating all 4 VAES-512 pipes while sharing `eq_poly` limb splits across paired rows!).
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
            ifma.q64_flat_stream_comb_ifma(key.rk(), k, j_lo, sl, &mut out);
            return out;
        }
        if let Some(avx) = Avx512Q64Token::try_new().filter(|_| sl.len() <= 65536) {
            avx.q64_flat_stream_comb(key.rk(), k, j_lo, sl, &mut out);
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
    let contract_pair = |k0: usize,
                         k1: usize,
                         j_lo: usize,
                         j_hi: usize|
     -> ([Q64Ext; R128_D], [Q64Ext; R128_D]) {
        let sl = &eq_poly[j_lo..j_hi];
        if let Some(ifma) = Avx512IfmaToken::try_new() {
            let mut out0 = [Q64Ext::ZERO; R128_D];
            let mut out1 = [Q64Ext::ZERO; R128_D];
            ifma.q64_flat_stream_comb_ifma_2rows(key.rk(), k0, k1, j_lo, sl, &mut out0, &mut out1);
            return (out0, out1);
        }
        (
            contract_slice(k0, j_lo, j_hi),
            contract_slice(k1, j_lo, j_hi),
        )
    };

    // Keep each chunk <= 65536 (for AVX-512 lazy-carry bound) and saturate multi-core verifiers!
    let nt = num_threads().max(1);
    let n_groups = kappa.div_ceil(2);
    let min_chunks = n_cols.div_ceil(65536);
    let desired_chunks = if n_cols >= 512 && nt > 1 {
        ((nt * 4).div_ceil(n_groups))
            .clamp(1, 32)
            .min(n_cols / 128)
            .max(min_chunks)
    } else {
        min_chunks
    };
    let n_chunks = desired_chunks.max(1);
    let total_tasks = n_groups * n_chunks;
    let chunk_len = n_cols.div_ceil(n_chunks);

    if total_tasks >= 2 && n_cols >= 64 && nt > 1 {
        let partials: Vec<([Q64Ext; R128_D], [Q64Ext; R128_D])> =
            par_map_range(total_tasks, |tid| {
                let g = tid / n_chunks;
                let ci = tid % n_chunks;
                let j_lo = ci * chunk_len;
                if j_lo >= n_cols {
                    return ([Q64Ext::ZERO; R128_D], [Q64Ext::ZERO; R128_D]);
                }
                let j_hi = (j_lo + chunk_len).min(n_cols);
                let k0 = 2 * g;
                let k1 = k0 + 1;
                if k1 < kappa {
                    contract_pair(k0, k1, j_lo, j_hi)
                } else {
                    (contract_slice(k0, j_lo, j_hi), [Q64Ext::ZERO; R128_D])
                }
            });
        let mut aks = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for g in 0..n_groups {
            let k0 = 2 * g;
            let k1 = k0 + 1;
            for ci in 0..n_chunks {
                let (p0, p1) = &partials[g * n_chunks + ci];
                for i in 0..R128_D {
                    aks[k0][i] = aks[k0][i].add(p0[i]);
                }
                if k1 < kappa {
                    for i in 0..R128_D {
                        aks[k1][i] = aks[k1][i].add(p1[i]);
                    }
                }
            }
        }
        aks
    } else {
        let mut aks = vec![[Q64Ext::ZERO; R128_D]; kappa];
        for g in 0..n_groups {
            let k0 = 2 * g;
            let k1 = k0 + 1;
            for ci in 0..n_chunks {
                let j_lo = ci * chunk_len;
                if j_lo >= n_cols {
                    break;
                }
                let j_hi = (j_lo + chunk_len).min(n_cols);
                if k1 < kappa {
                    let (p0, p1) = contract_pair(k0, k1, j_lo, j_hi);
                    for i in 0..R128_D {
                        aks[k0][i] = aks[k0][i].add(p0[i]);
                        aks[k1][i] = aks[k1][i].add(p1[i]);
                    }
                } else {
                    let p0 = contract_slice(k0, j_lo, j_hi);
                    for i in 0..R128_D {
                        aks[k0][i] = aks[k0][i].add(p0[i]);
                    }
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
                key.rk(),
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
                    key.rk(),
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
                        j.key.rk(),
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
                            j.key.rk(),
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
                    ifma.q64_flat_stream_comb_ifma(j.key.rk(), k, lo, sl, &mut out);
                } else if let Some(avx) = avx_tok.filter(|_| sl.len() <= 65536) {
                    avx.q64_flat_stream_comb(j.key.rk(), k, lo, sl, &mut out);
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
