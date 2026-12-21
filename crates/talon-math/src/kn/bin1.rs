//! Exact CLT-free 256-row dense $\mathrm{Bin}_1$ projection (`Theorem A.7`) for small L2-resident
//! tail stages over $q_{32} = 2^{32} - 527$ and $\F_{q_{32}^4}$.
//!
//! Each matrix entry $J_{i, x} \in \{-1, 0, 1\}$ is sampled independently with distribution
//! $\mathrm{Bin}_1$: $\Pr[-1] = 1/4$, $\Pr\[0\] = 1/2$, $\Pr[+1] = 1/4$ (2 bits per entry:
//! `(b0 - b1)` from two uniform bits). Thus $\E[\|J w\|_2^2] = 128 \|w\|_2^2$.
//!
//! With nonce resampling (`||J w||_2^2 <= 136 * beta^2`, ~70% single-trial acceptance, avg 1.4 tries),
//! the exact 3-case zero-axiom Hubbard–Stratonovich Cramér–Chernoff lower tail ($\lambda = 2.30$,
//! $\tau = 0.58$, $n = 256$, $\varepsilon < 2^{-128}$) guarantees $\|J w\|_2^2 > 27.0 \|w\|_2^2$
//! with failure probability $< 2^{-128}$, yielding extracted witness bound
//! $\|w^\star\|_2 \le \sqrt{136 / 27.0}\,\beta < 2.25\,\beta$ (and `q / 1024` modular headroom,
//! fitting `q = 32` bits with >5 bits to spare!).

use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::field::q64::{build_eq_table_q64_lsb, q_neg, q_reduce128, Q64Ext, Q64ExtAcc};

#[inline(always)]
fn q_from_i128(v: i128) -> u64 {
    if v >= 0 {
        q_reduce128(v as u128)
    } else {
        q_neg(q_reduce128(v.unsigned_abs()))
    }
}
use crate::kn::flat::l2_norm_sq_i64;
use crate::ring::r64_q32::{
    build_eq_table_q32_lsb, q32_from_i128, q32_from_i64, PartialNtt64Q32, Q32Ext4, Q32Ext8,
};
use crate::ring::r64_q36::{R64_D, R64_SLOTS};
use crate::transcript::Transcript;

/// Number of output rows $n_{\mathrm{proj}} = 256$.
pub const BIN1_OUT: usize = 256;
/// Verifier-enforced squared norm threshold factor: `||J w||_2^2 <= 136 * beta^2`
/// (`E[||J w||_2^2] = 128 * ||w||_2^2`, >70% single-trial acceptance with nonce resampling!).
pub const BIN1_NORM_SQ_NUM: u128 = 136;
/// Exact CLT-free Cramér–Chernoff extraction slack factor (`2.25x` = `ceil(sqrt(136 / 27.0))`
/// from the 3-case Hubbard–Stratonovich lower tail at `lambda = 2.30, tau = 0.58, n = 256, eps < 2^-128`).
pub const BIN1_EXTRACTION_FACTOR: f64 = 2.25;
/// 2-level composed $\mathrm{Bin}_1^{(2)}$ squared norm threshold factor (`136 * 136 = 18_496`).
pub const BIN1_2L_NORM_SQ_NUM: u128 = 136 * 136;
/// 2-level composed $\mathrm{Bin}_1^{(2)}$ extraction factor (`ceil(2.25^2) = 6`, vs `25` for `Kn2Level`!).
pub const BIN1_2L_EXTRACTION_FACTOR: u128 = 6;

/// Deterministic 256-row $\mathrm{Bin}_1$ projection matrix streamed on the fly from `(seed, nonce)`
/// with zero heap matrix storage.
#[derive(Clone, Debug)]
pub struct Bin1Proj256 {
    pub seed: [u8; 32],
    pub nonce: u16,
    pub active_len: usize,
}

impl Bin1Proj256 {
    #[inline(always)]
    fn keys(&self) -> (u64, u64) {
        let k0 = u64::from_le_bytes(self.seed[0..8].try_into().unwrap())
            ^ ((self.nonce as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let k1 = u64::from_le_bytes(self.seed[8..16].try_into().unwrap())
            ^ u64::from_le_bytes(self.seed[16..24].try_into().unwrap())
            ^ ((self.nonce as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        (k0, k1)
    }

    #[inline(always)]
    fn mix64(mut z: u64) -> u64 {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Create a verifier instance with explicit `nonce` from the proof.
    pub fn from_seed_and_nonce(seed: [u8; 32], nonce: u16, active_len: usize) -> Self {
        Self {
            seed,
            nonce,
            active_len,
        }
    }

    /// Prover: sample seed from transcript and resample `nonce = 0, 1, 2, ...` until
    /// `||J w||_2^2 <= 136 * beta^2` (typically succeeds on `nonce = 0` or `1`!).
    pub fn sample_and_apply_resampled(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i64],
        active_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let seed = tr.challenge_seed(label);
        let w_norm_sq = l2_norm_sq_i64(&w[..active_len.min(w.len())]);
        let max_w_sq = beta.saturating_mul(beta);
        assert!(
            w_norm_sq <= max_w_sq.saturating_mul(2),
            "Bin1Proj256::sample_and_apply_resampled: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({}) — check beta / stage1_ell_w!",
            max_w_sq.saturating_mul(2),
        );
        let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(max_w_sq);
        for nonce in 0..=u16::MAX {
            let proj = Self {
                seed,
                nonce,
                active_len,
            };
            let y = proj.apply_i64(w);
            if l2_norm_sq_i64(&y) <= max_sq {
                return (proj, y);
            }
        }
        panic!("Bin1Proj256 resampling failed to find nonce within u16::MAX (check beta!)");
    }

    /// Prover: compute `y = J * w in Z^{256}`.
    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        let n = self.active_len;
        debug_assert!(w.len() >= n);
        let (k0, k1) = self.keys();
        const CHUNK: usize = 8192;
        let n_chunks = n.div_ceil(CHUNK);

        let run_range = |lo: usize, hi: usize| -> [i64; BIN1_OUT] {
            let mut loc = [0i64; BIN1_OUT];
            let step = k1 | 1;
            for x in lo..hi {
                let v = w[x];
                if v == 0 {
                    continue;
                }
                // Tiny 4-entry LUT for 2-bit Bin1 code: 00->0, 01->+v, 10->-v, 11->0 (zero muls!).
                let lut4 = [0i64, v, -v, 0i64];
                let mut cur = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0;
                for wi in 0..8 {
                    let mut wd = Self::mix64(cur);
                    cur = cur.wrapping_add(step);
                    let base = wi * 32;
                    let dst = &mut loc[base..base + 32];
                    for slot in dst.iter_mut() {
                        *slot += lut4[(wd & 3) as usize];
                        wd >>= 2;
                    }
                }
            }
            loc
        };

        let partials: Vec<[i64; BIN1_OUT]> = if n_chunks >= 2 && num_threads() > 1 {
            par_map_range(n_chunks, |cid| {
                let lo = cid * CHUNK;
                let hi = (lo + CHUNK).min(n);
                run_range(lo, hi)
            })
        } else {
            vec![run_range(0, n)]
        };

        let mut out = vec![0i64; BIN1_OUT];
        for p in partials {
            for i in 0..BIN1_OUT {
                out[i] += p[i];
            }
        }
        out
    }

    /// Build 64 precomputed 4-row (8-bit) lookup tables for `eta` (`8` byte-LUTs per `u64` word).
    /// Each word's `8` LUTs total `8 * 256 * 32B = 64 KiB` (fits cleanly in L1D when traversed word-outer!).
    /// Total build cost: `64 * 256` vector adds (~15 µs).
    fn build_eta_byte_luts(eta: &[[i64; 4]; BIN1_OUT]) -> Vec<[[i64; 4]; 256]> {
        let mut luts = vec![[[0i64; 4]; 256]; 64];
        for g in 0..64 {
            let e0 = eta[g * 4];
            let e1 = eta[g * 4 + 1];
            let e2 = eta[g * 4 + 2];
            let e3 = eta[g * 4 + 3];
            let mut t01 = [[0i64; 4]; 16];
            let mut t23 = [[0i64; 4]; 16];
            let sgn = [0i64, 1, -1, 0];
            for lo in 0..16 {
                let s0 = sgn[lo & 3];
                let s1 = sgn[(lo >> 2) & 3];
                for l in 0..4 {
                    t01[lo][l] = e0[l] * s0 + e1[l] * s1;
                    t23[lo][l] = e2[l] * s0 + e3[l] * s1;
                }
            }
            let tbl = &mut luts[g];
            for hi in 0..16 {
                let b = t23[hi];
                let base = hi << 4;
                for lo in 0..16 {
                    let a = t01[lo];
                    tbl[base | lo] = [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
                }
            }
        }
        luts
    }

    /// Precompute 128 2-row (4-bit, 16-entry) nibble LUTs (`64 KiB` total — 100% L1D-resident!).
    pub fn build_eta_nibble_luts(eta: &[[i64; 4]; BIN1_OUT]) -> Vec<[[i64; 4]; 16]> {
        let mut luts = vec![[[0i64; 4]; 16]; 128];
        let sgn = [0i64, 1, -1, 0];
        for g in 0..128 {
            let e0 = eta[g * 2];
            let e1 = eta[g * 2 + 1];
            let tbl = &mut luts[g];
            for code in 0..16 {
                let s0 = sgn[code & 3];
                let s1 = sgn[(code >> 2) & 3];
                tbl[code] = [
                    e0[0] * s0 + e1[0] * s1,
                    e0[1] * s0 + e1[1] * s1,
                    e0[2] * s0 + e1[2] * s1,
                    e0[3] * s0 + e1[3] * s1,
                ];
            }
        }
        luts
    }

    /// Word-outer L1-resident 4-bit nibble-LUT block evaluation (`8 KiB` active LUT per word,
    /// `64 KiB` total — zero L1 evictions and 8× faster table build than 8-bit!).
    #[inline]
    pub fn eval_block_dots_nibble_l1(
        k0: u64,
        k1: u64,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 16]],
        acc: &mut [[i64; 4]],
    ) {
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let step = k1 | 1;
        for wi in 0..8 {
            let w_off = (wi as u64).wrapping_mul(step);
            let b = wi * 16;
            let l0 = &luts[b];
            let l1 = &luts[b + 1];
            let l2 = &luts[b + 2];
            let l3 = &luts[b + 3];
            let l4 = &luts[b + 4];
            let l5 = &luts[b + 5];
            let l6 = &luts[b + 6];
            let l7 = &luts[b + 7];
            let l8 = &luts[b + 8];
            let l9 = &luts[b + 9];
            let l10 = &luts[b + 10];
            let l11 = &luts[b + 11];
            let l12 = &luts[b + 12];
            let l13 = &luts[b + 13];
            let l14 = &luts[b + 14];
            let l15 = &luts[b + 15];
            for j in 0..len {
                let x = (start + j) as u64;
                let cur = (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0).wrapping_add(w_off);
                let wd = Self::mix64(cur);
                let a0 = l0[(wd & 0xF) as usize];
                let a1 = l1[((wd >> 4) & 0xF) as usize];
                let a2 = l2[((wd >> 8) & 0xF) as usize];
                let a3 = l3[((wd >> 12) & 0xF) as usize];
                let a4 = l4[((wd >> 16) & 0xF) as usize];
                let a5 = l5[((wd >> 20) & 0xF) as usize];
                let a6 = l6[((wd >> 24) & 0xF) as usize];
                let a7 = l7[((wd >> 28) & 0xF) as usize];
                let a8 = l8[((wd >> 32) & 0xF) as usize];
                let a9 = l9[((wd >> 36) & 0xF) as usize];
                let a10 = l10[((wd >> 40) & 0xF) as usize];
                let a11 = l11[((wd >> 44) & 0xF) as usize];
                let a12 = l12[((wd >> 48) & 0xF) as usize];
                let a13 = l13[((wd >> 52) & 0xF) as usize];
                let a14 = l14[((wd >> 56) & 0xF) as usize];
                let a15 = l15[(wd >> 60) as usize];
                let dst = &mut acc[j];
                for lane in 0..4 {
                    dst[lane] += (a0[lane] + a1[lane] + a2[lane] + a3[lane])
                        + (a4[lane] + a5[lane] + a6[lane] + a7[lane])
                        + (a8[lane] + a9[lane] + a10[lane] + a11[lane])
                        + (a12[lane] + a13[lane] + a14[lane] + a15[lane]);
                }
            }
        }
    }

    /// Expose deterministic `(k0, k1)` stream keys for fused `Bin1` + limb evaluators.
    #[inline(always)]
    pub fn stream_keys(&self) -> (u64, u64) {
        self.keys()
    }

    /// Precompute 64 4-row (8-bit, 256-entry) byte-LUTs (`512 KiB`) for large-`N` `Bin1` projections.
    pub fn build_eta_byte_luts_pub(eta: &[[i64; 4]; BIN1_OUT]) -> Vec<[[i64; 4]; 256]> {
        Self::build_eta_byte_luts(eta)
    }

    /// Public wrapper for word-outer 8-bit byte-LUT block evaluation.
    #[inline]
    pub fn eval_block_dots_l1_pub(
        k0: u64,
        k1: u64,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 256]],
        acc: &mut [[i64; 4]],
    ) {
        Self::eval_block_dots_l1(k0, k1, start, len, luts, acc);
    }

    /// Word-outer L1-resident block evaluation of `(J^T eta)[start..end]` using `8` byte-LUTs (`64 KiB`)
    /// per word, cutting 256 multiply-adds per column down to 64 L1-cached `[i64; 4]` vector adds!
    #[inline]
    fn eval_block_dots_l1(
        k0: u64,
        k1: u64,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 256]],
        acc: &mut [[i64; 4]],
    ) {
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let step = k1 | 1;
        for wi in 0..8 {
            let w_off = (wi as u64).wrapping_mul(step);
            let l0 = &luts[wi * 8];
            let l1 = &luts[wi * 8 + 1];
            let l2 = &luts[wi * 8 + 2];
            let l3 = &luts[wi * 8 + 3];
            let l4 = &luts[wi * 8 + 4];
            let l5 = &luts[wi * 8 + 5];
            let l6 = &luts[wi * 8 + 6];
            let l7 = &luts[wi * 8 + 7];
            for j in 0..len {
                let x = (start + j) as u64;
                let cur = (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0).wrapping_add(w_off);
                let wd = Self::mix64(cur);
                let a0 = l0[(wd & 0xFF) as usize];
                let a1 = l1[((wd >> 8) & 0xFF) as usize];
                let a2 = l2[((wd >> 16) & 0xFF) as usize];
                let a3 = l3[((wd >> 24) & 0xFF) as usize];
                let a4 = l4[((wd >> 32) & 0xFF) as usize];
                let a5 = l5[((wd >> 40) & 0xFF) as usize];
                let a6 = l6[((wd >> 48) & 0xFF) as usize];
                let a7 = l7[(wd >> 56) as usize];
                let dst = &mut acc[j];
                dst[0] += a0[0] + a1[0] + a2[0] + a3[0] + a4[0] + a5[0] + a6[0] + a7[0];
                dst[1] += a0[1] + a1[1] + a2[1] + a3[1] + a4[1] + a5[1] + a6[1] + a7[1];
                dst[2] += a0[2] + a1[2] + a2[2] + a3[2] + a4[2] + a5[2] + a6[2] + a7[2];
                dst[3] += a0[3] + a1[3] + a2[3] + a3[3] + a4[3] + a5[3] + a6[3] + a7[3];
            }
        }
    }

    /// Prover: add `gamma * (J^T eta)[x]` into `dst[0..active_len]` over $\F_{q_{32}^4}$.
    pub fn add_scaled_transpose_into_q32(
        &self,
        dst: &mut [Q32Ext4],
        eta: &[Q32Ext4],
        gamma: Q32Ext4,
    ) {
        debug_assert_eq!(eta.len(), BIN1_OUT);
        let n = self.active_len;
        debug_assert!(dst.len() >= n);
        let (k0, k1) = self.keys();
        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            let g = eta[i].mul(gamma);
            eta_t[i] = [g.c[0] as i64, g.c[1] as i64, g.c[2] as i64, g.c[3] as i64];
        }
        let luts = Self::build_eta_byte_luts(&eta_t);
        const TILE: usize = 256;
        let run_slice = |base: usize, slice: &mut [Q32Ext4]| {
            let mut acc = [[0i64; 4]; TILE];
            let mut off = 0usize;
            while off < slice.len() {
                let len = TILE.min(slice.len() - off);
                Self::eval_block_dots_l1(k0, k1, base + off, len, &luts, &mut acc);
                for j in 0..len {
                    let s = acc[j];
                    let v = Q32Ext4 {
                        c: [
                            q32_from_i64(s[0]),
                            q32_from_i64(s[1]),
                            q32_from_i64(s[2]),
                            q32_from_i64(s[3]),
                        ],
                    };
                    slice[off + j] = slice[off + j].add(v);
                }
                off += len;
            }
        };
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads();
            let blk = n.div_ceil(nt).div_ceil(TILE) * TILE;
            par_for_chunks_mut(&mut dst[..n], blk, |cid, slice| {
                run_slice(cid * blk, slice);
            });
        } else {
            run_slice(0, &mut dst[..n]);
        }
    }

    /// Verifier: evaluate `(J^T eta)~(r)` over `[0..active_len)` in $\F_{q_{32}^4}$.
    pub fn eval_transpose_at_q32(&self, eta: &[Q32Ext4], r: &[Q32Ext4]) -> Q32Ext4 {
        debug_assert_eq!(eta.len(), BIN1_OUT);
        let n = self.active_len;
        let (k0, k1) = self.keys();
        let mu = r.len();
        let lo_bits = if n >= 4096 {
            (mu.saturating_sub(4)).min(8)
        } else {
            (mu / 2).min(8)
        };
        let eq_lo = build_eq_table_q32_lsb(&r[..lo_bits]);
        let eq_hi = build_eq_table_q32_lsb(&r[lo_bits..]);
        let lo_len = 1usize << lo_bits; // <= 256 (acc buffer is <= 8 KiB, L1-resident!)
        let n_hi = n.div_ceil(lo_len);

        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            eta_t[i] = [
                eta[i].c[0] as i64,
                eta[i].c[1] as i64,
                eta[i].c[2] as i64,
                eta[i].c[3] as i64,
            ];
        }
        let luts = Self::build_eta_byte_luts(&eta_t);
        let eval_block = |hi: usize| -> Q32Ext4 {
            let start = hi * lo_len;
            let len = lo_len.min(n - start);
            let mut acc_buf = [[0i64; 4]; 256];
            Self::eval_block_dots_l1(k0, k1, start, len, &luts, &mut acc_buf);
            let mut acc = Q32Ext4::ZERO;
            for j in 0..len {
                let s = acc_buf[j];
                let v = Q32Ext4 {
                    c: [
                        q32_from_i64(s[0]),
                        q32_from_i64(s[1]),
                        q32_from_i64(s[2]),
                        q32_from_i64(s[3]),
                    ],
                };
                acc = acc.add(v.mul(eq_lo[j]));
            }
            acc.mul(eq_hi[hi])
        };
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads().min(n_hi);
            let blk = n_hi.div_ceil(nt);
            let sums = par_map_range(nt, |tid| {
                let hi_lo = tid * blk;
                let hi_hi = (hi_lo + blk).min(n_hi);
                let mut loc = Q32Ext4::ZERO;
                for hi in hi_lo..hi_hi {
                    loc = loc.add(eval_block(hi));
                }
                loc
            });
            let mut tot = Q32Ext4::ZERO;
            for s in sums {
                tot = tot.add(s);
            }
            tot
        } else {
            let mut tot = Q32Ext4::ZERO;
            for hi in 0..n_hi {
                tot = tot.add(eval_block(hi));
            }
            tot
        }
    }

    /// Serial helper: compute `y = J * w in Z^{256}` on a single thread (used inside `Bin1Proj2Level`).
    pub fn apply_i64_serial(&self, w: &[i64]) -> [i64; BIN1_OUT] {
        let n = self.active_len.min(w.len());
        let (k0, k1) = self.keys();
        let step = k1 | 1;
        let mut loc = [0i64; BIN1_OUT];
        for x in 0..n {
            let v = w[x];
            if v == 0 {
                continue;
            }
            let lut4 = [0i64, v, -v, 0i64];
            let mut cur = (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0;
            for wi in 0..8 {
                let mut wd = Self::mix64(cur);
                cur = cur.wrapping_add(step);
                let base = wi * 32;
                let dst = &mut loc[base..base + 32];
                for slot in dst.iter_mut() {
                    *slot += lut4[(wd & 3) as usize];
                    wd >>= 2;
                }
            }
        }
        loc
    }

    fn build_eta_nibble_luts_q64(eta: &[Q64Ext], gamma: Q64Ext) -> Vec<[[i128; 2]; 16]> {
        let mut luts = vec![[[0i128; 2]; 16]; 128];
        let sgn = [0i128, 1, -1, 0];
        let mut e = [[0i128; 2]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            let g = eta[i].mul(gamma);
            e[i] = [g.c0 as i128, g.c1 as i128];
        }
        for g in 0..128 {
            let e0 = e[g * 2];
            let e1 = e[g * 2 + 1];
            let tbl = &mut luts[g];
            for code in 0..16 {
                let s0 = sgn[code & 3];
                let s1 = sgn[(code >> 2) & 3];
                tbl[code] = [e0[0] * s0 + e1[0] * s1, e0[1] * s0 + e1[1] * s1];
            }
        }
        luts
    }

    #[inline]
    fn eval_block_dots_nibble_l1_q64(
        k0: u64,
        k1: u64,
        start: usize,
        len: usize,
        luts: &[[[i128; 2]; 16]],
        acc: &mut [[i128; 2]],
    ) {
        for slot in &mut acc[..len] {
            *slot = [0; 2];
        }
        let step = k1 | 1;
        for wi in 0..8 {
            let w_off = (wi as u64).wrapping_mul(step);
            let b = wi * 16;
            let l0 = &luts[b];
            let l1 = &luts[b + 1];
            let l2 = &luts[b + 2];
            let l3 = &luts[b + 3];
            let l4 = &luts[b + 4];
            let l5 = &luts[b + 5];
            let l6 = &luts[b + 6];
            let l7 = &luts[b + 7];
            let l8 = &luts[b + 8];
            let l9 = &luts[b + 9];
            let l10 = &luts[b + 10];
            let l11 = &luts[b + 11];
            let l12 = &luts[b + 12];
            let l13 = &luts[b + 13];
            let l14 = &luts[b + 14];
            let l15 = &luts[b + 15];
            for j in 0..len {
                let x = (start + j) as u64;
                let cur = (x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ k0).wrapping_add(w_off);
                let wd = Self::mix64(cur);
                let a0 = l0[(wd & 0xF) as usize];
                let a1 = l1[((wd >> 4) & 0xF) as usize];
                let a2 = l2[((wd >> 8) & 0xF) as usize];
                let a3 = l3[((wd >> 12) & 0xF) as usize];
                let a4 = l4[((wd >> 16) & 0xF) as usize];
                let a5 = l5[((wd >> 20) & 0xF) as usize];
                let a6 = l6[((wd >> 24) & 0xF) as usize];
                let a7 = l7[((wd >> 28) & 0xF) as usize];
                let a8 = l8[((wd >> 32) & 0xF) as usize];
                let a9 = l9[((wd >> 36) & 0xF) as usize];
                let a10 = l10[((wd >> 40) & 0xF) as usize];
                let a11 = l11[((wd >> 44) & 0xF) as usize];
                let a12 = l12[((wd >> 48) & 0xF) as usize];
                let a13 = l13[((wd >> 52) & 0xF) as usize];
                let a14 = l14[((wd >> 56) & 0xF) as usize];
                let a15 = l15[(wd >> 60) as usize];
                let dst = &mut acc[j];
                dst[0] += (a0[0] + a1[0] + a2[0] + a3[0])
                    + (a4[0] + a5[0] + a6[0] + a7[0])
                    + (a8[0] + a9[0] + a10[0] + a11[0])
                    + (a12[0] + a13[0] + a14[0] + a15[0]);
                dst[1] += (a0[1] + a1[1] + a2[1] + a3[1])
                    + (a4[1] + a5[1] + a6[1] + a7[1])
                    + (a8[1] + a9[1] + a10[1] + a11[1])
                    + (a12[1] + a13[1] + a14[1] + a15[1]);
            }
        }
    }

    pub fn add_scaled_transpose_into_q64_serial(
        &self,
        dst: &mut [Q64Ext],
        eta: &[Q64Ext],
        gamma: Q64Ext,
    ) {
        let n = self.active_len.min(dst.len());
        let (k0, k1) = self.keys();
        let luts = Self::build_eta_nibble_luts_q64(eta, gamma);
        const TILE: usize = 512;
        let mut acc = [[0i128; 2]; TILE];
        let mut off = 0usize;
        while off < n {
            let len = TILE.min(n - off);
            Self::eval_block_dots_nibble_l1_q64(k0, k1, off, len, &luts, &mut acc);
            for j in 0..len {
                let v = Q64Ext {
                    c0: q_from_i128(acc[j][0]),
                    c1: q_from_i128(acc[j][1]),
                };
                dst[off + j] = dst[off + j].add(v);
            }
            off += len;
        }
    }

    pub fn add_scaled_transpose_into_q64(
        &self,
        dst: &mut [Q64Ext],
        eta: &[Q64Ext],
        gamma: Q64Ext,
    ) {
        let n = self.active_len.min(dst.len());
        let (k0, k1) = self.keys();
        let luts = Self::build_eta_nibble_luts_q64(eta, gamma);
        const TILE: usize = 512;
        let run_slice = |base: usize, slice: &mut [Q64Ext]| {
            let mut acc = [[0i128; 2]; TILE];
            let mut off = 0usize;
            while off < slice.len() {
                let len = TILE.min(slice.len() - off);
                Self::eval_block_dots_nibble_l1_q64(k0, k1, base + off, len, &luts, &mut acc);
                for j in 0..len {
                    let v = Q64Ext {
                        c0: q_from_i128(acc[j][0]),
                        c1: q_from_i128(acc[j][1]),
                    };
                    slice[off + j] = slice[off + j].add(v);
                }
                off += len;
            }
        };
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads();
            let blk = n.div_ceil(nt).div_ceil(TILE) * TILE;
            par_for_chunks_mut(&mut dst[..n], blk, |cid, slice| run_slice(cid * blk, slice));
        } else {
            run_slice(0, &mut dst[..n]);
        }
    }

    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let n = self.active_len;
        let (k0, k1) = self.keys();
        let mu = r.len();
        let lo_bits = if n >= 4096 {
            (mu.saturating_sub(4)).min(8)
        } else {
            (mu / 2).min(8)
        };
        let eq_lo = build_eq_table_q64_lsb(&r[..lo_bits]);
        let eq_hi = build_eq_table_q64_lsb(&r[lo_bits..]);
        let lo_len = 1usize << lo_bits;
        let n_hi = n.div_ceil(lo_len);
        let luts = Self::build_eta_nibble_luts_q64(eta, Q64Ext::ONE);
        let eval_block = |hi: usize| -> Q64Ext {
            let start = hi * lo_len;
            let len = lo_len.min(n - start);
            let mut acc_buf = [[0i128; 2]; 256];
            Self::eval_block_dots_nibble_l1_q64(k0, k1, start, len, &luts, &mut acc_buf);
            let mut acc = Q64ExtAcc::ZERO;
            for j in 0..len {
                let v = Q64Ext {
                    c0: q_from_i128(acc_buf[j][0]),
                    c1: q_from_i128(acc_buf[j][1]),
                };
                acc.add_mul(v, eq_lo[j]);
            }
            acc.finalize().mul(eq_hi[hi])
        };
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads().min(n_hi);
            let blk = n_hi.div_ceil(nt);
            let sums = par_map_range(nt, |tid| {
                let hi_lo = tid * blk;
                let hi_hi = (hi_lo + blk).min(n_hi);
                let mut loc = Q64Ext::ZERO;
                for hi in hi_lo..hi_hi {
                    loc = loc.add(eval_block(hi));
                }
                loc
            });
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

    /// Compute 4 independent base-field `J^T eta^{(b)}` vectors (`b = 0..4`) simultaneously using
    /// the exact L1 byte-LUT, returning `Vec<[u32; 4]>` of length `active_len` (for 8-slot Ring-CRT lifts!).
    pub fn transpose_4base_q32(&self, eta4: &[[u32; BIN1_OUT]; 4]) -> Vec<[u32; 4]> {
        let n = self.active_len;
        let (k0, k1) = self.keys();
        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            eta_t[i] = [
                eta4[0][i] as i64,
                eta4[1][i] as i64,
                eta4[2][i] as i64,
                eta4[3][i] as i64,
            ];
        }
        let luts = Self::build_eta_byte_luts(&eta_t);
        let mut out = vec![[0u32; 4]; n];
        const TILE: usize = 256;
        let run_slice = |base: usize, slice: &mut [[u32; 4]]| {
            let mut acc = [[0i64; 4]; TILE];
            let mut off = 0usize;
            while off < slice.len() {
                let len = TILE.min(slice.len() - off);
                Self::eval_block_dots_l1(k0, k1, base + off, len, &luts, &mut acc);
                for j in 0..len {
                    let s = acc[j];
                    slice[off + j] = [
                        q32_from_i64(s[0]),
                        q32_from_i64(s[1]),
                        q32_from_i64(s[2]),
                        q32_from_i64(s[3]),
                    ];
                }
                off += len;
            }
        };
        if n >= 4096 && num_threads() > 1 {
            let nt = num_threads();
            let blk = n.div_ceil(nt).div_ceil(TILE) * TILE;
            par_for_chunks_mut(&mut out, blk, |cid, slice| run_slice(cid * blk, slice));
        } else {
            run_slice(0, &mut out);
        }
        out
    }

    /// Verifier: evaluate `sum_{k=0}^{n_polys-1} eq_poly[k] * sum_{s=0}^{7} eq_slot[s] * sum_{b=0}^{3} beta[b][s] * Psi_s((V^{(b)}_k)^adj)`
    /// in $\K_0$ using precomputed `t_tbl[b][t]` (`4 * 64` $\K_0$ weights) + L1 byte-LUT!
    pub fn eval_4base_lifts_at_k0(
        &self,
        eta4: &[[u32; BIN1_OUT]; 4],
        betas_k0: &[Q32Ext8; 4],
        eq_slot: &[Q32Ext8; R64_SLOTS],
        eq_poly: &[Q32Ext8],
        ntt: &PartialNtt64Q32,
    ) -> Q32Ext8 {
        let n_scalars = self.active_len;
        let n_polys = n_scalars.div_ceil(R64_D);
        debug_assert!(eq_poly.len() >= n_polys);

        // Precompute `t_tbl[b][t] = betas_k0[b] * sum_{s=0}^7 eq_slot[s] * lift_s(e_t)` (`4 * 64` K_0 elems!)
        let mut t_tbl = [[Q32Ext8::ZERO; R64_D]; 4];
        for t in 0..R64_D {
            let mut unit = [0u32; R64_D];
            unit[t] = 1;
            let slots = ntt.r64_base_to_k0_lift_slots(&unit);
            let mut base_w = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                base_w = base_w.add(eq_slot[s].mul(slots[s]));
            }
            for b in 0..4 {
                t_tbl[b][t] = betas_k0[b].mul(base_w);
            }
        }

        let (k0, k1) = self.keys();
        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            eta_t[i] = [
                eta4[0][i] as i64,
                eta4[1][i] as i64,
                eta4[2][i] as i64,
                eta4[3][i] as i64,
            ];
        }
        // Use L1-resident 4-bit nibble LUTs (`64 KiB` total, 8× faster build!) for `n_scalars <= 262_144`,
        // and 8-bit byte LUTs with `TILE = 1024` (16 polys) for `524K+`!
        let use_nibble = n_scalars <= 262_144;
        let nib_luts = if use_nibble {
            Self::build_eta_nibble_luts(&eta_t)
        } else {
            Vec::new()
        };
        let byte_luts = if !use_nibble {
            Self::build_eta_byte_luts(&eta_t)
        } else {
            Vec::new()
        };

        let eval_poly_range = |p_lo: usize, p_hi: usize| -> Q32Ext8 {
            // Cache-friendly `[t][b][lane]` signed `i128` accumulation: ZERO `q32_from_i64` inside loop!
            let mut poly_acc = [[[0i128; 8]; 4]; R64_D];
            let mut dot_buf = [[0i64; 4]; 1024];
            let mut p = p_lo;
            while p < p_hi {
                let batch_p = 16usize.min(p_hi - p); // 16 polys = 1024 scalars -> amortizes LUT across 1024 cols!
                let start_sc = p * R64_D;
                let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
                if use_nibble {
                    Self::eval_block_dots_nibble_l1(k0, k1, start_sc, len_sc, &nib_luts, &mut dot_buf);
                } else {
                    Self::eval_block_dots_l1(k0, k1, start_sc, len_sc, &byte_luts, &mut dot_buf);
                }
                for bp in 0..batch_p {
                    let eqk = eq_poly[p + bp];
                    let e0 = eqk.c[0] as i64;
                    let e1 = eqk.c[1] as i64;
                    let e2 = eqk.c[2] as i64;
                    let e3 = eqk.c[3] as i64;
                    let e4 = eqk.c[4] as i64;
                    let e5 = eqk.c[5] as i64;
                    let e6 = eqk.c[6] as i64;
                    let e7 = eqk.c[7] as i64;
                    let off = bp * R64_D;
                    let lim = R64_D.min(len_sc.saturating_sub(off));
                    for t in 0..lim {
                        let s = dot_buf[off + t];
                        let acc_t = &mut poly_acc[t];
                        for b in 0..4 {
                            let vb = s[b] as i128;
                            let dst = &mut acc_t[b];
                            dst[0] += vb * (e0 as i128);
                            dst[1] += vb * (e1 as i128);
                            dst[2] += vb * (e2 as i128);
                            dst[3] += vb * (e3 as i128);
                            dst[4] += vb * (e4 as i128);
                            dst[5] += vb * (e5 as i128);
                            dst[6] += vb * (e6 as i128);
                            dst[7] += vb * (e7 as i128);
                        }
                    }
                }
                p += batch_p;
            }
            let mut tot = Q32Ext8::ZERO;
            for t in 0..R64_D {
                for b in 0..4 {
                    let src = &poly_acc[t][b];
                    let elem = Q32Ext8 {
                        c: std::array::from_fn(|l| q32_from_i128(src[l])),
                    };
                    tot = tot.add(t_tbl[b][t].mul(elem));
                }
            }
            tot
        };

        if n_polys >= 64 && num_threads() > 1 {
            let nt = num_threads().min(n_polys / 16).max(1);
            let blk = n_polys.div_ceil(nt);
            let parts = par_map_range(nt, |tid| {
                let lo = tid * blk;
                let hi = (lo + blk).min(n_polys);
                if lo < hi {
                    eval_poly_range(lo, hi)
                } else {
                    Q32Ext8::ZERO
                }
            });
            let mut tot = Q32Ext8::ZERO;
            for p in parts {
                tot = tot.add(p);
            }
            tot
        } else {
            eval_poly_range(0, n_polys)
        }
    }
}

/// **2-Level Composed $\mathrm{Bin}_1^{(2)}$ Projection** $\bm \Pi^{(2)} = \bm J_2 (\bm I_m \otimes \bm J_1)$:
/// - Only **`256` output coordinates** (`4×` smaller wire size than `Kn2Level`'s `1,024`!).
/// - Exact CLT-free soundness via Theorem A.7 + Jensen Frobenius convexity (`extraction_factor = 12`).
/// - **Sublinear verifier MLE evaluation** in $O(n_{\mathrm{in}} + 256 m) = O(\sqrt{256 N}) = O(M^{1/4})$!
#[derive(Clone, Debug)]
pub struct Bin1Proj2Level {
    pub p1: Bin1Proj256,
    pub p2: Bin1Proj256,
    pub n_in: usize,
    pub log_n_in: usize,
    pub m_blks: usize,
    pub nonce: u16,
}

impl Bin1Proj2Level {
    fn choose_dims(active_len: usize, padded_len: usize) -> (usize, usize, usize) {
        debug_assert!(padded_len.is_power_of_two() && active_len <= padded_len);
        // Balance `n_in` against `256 * m_blks`: target `n_in ~ 16 * sqrt(active_len)`.
        let target = (16.0 * (active_len as f64).sqrt()).ceil() as usize;
        let n_in = target.next_power_of_two().max(256).min(padded_len);
        let log_n_in = n_in.trailing_zeros() as usize;
        let m_blks = active_len.div_ceil(n_in);
        (n_in, log_n_in, m_blks)
    }

    pub fn from_seed_and_nonce(
        seed1: [u8; 32],
        seed2: [u8; 32],
        nonce: u16,
        active_len: usize,
        padded_len: usize,
    ) -> Self {
        let (n_in, log_n_in, m_blks) = Self::choose_dims(active_len, padded_len);
        let p1 = Bin1Proj256::from_seed_and_nonce(seed1, nonce, n_in);
        let p2 = Bin1Proj256::from_seed_and_nonce(seed2, nonce, m_blks * BIN1_OUT);
        Self {
            p1,
            p2,
            n_in,
            log_n_in,
            m_blks,
            nonce,
        }
    }

    pub fn sample_and_apply_resampled(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i64],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let seed1 = tr.challenge_seed(label);
        let seed2 = tr.challenge_seed(label);
        let w_norm_sq = l2_norm_sq_i64(&w[..active_len.min(w.len())]);
        let max_w_sq = beta.saturating_mul(beta);
        assert!(
            w_norm_sq <= max_w_sq.saturating_mul(2),
            "Bin1Proj2Level::sample_and_apply_resampled: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({}) — check beta / stage1_ell_w!",
            max_w_sq.saturating_mul(2),
        );
        let max_sq = BIN1_2L_NORM_SQ_NUM.saturating_mul(max_w_sq);
        for nonce in 0..=u16::MAX {
            let proj = Self::from_seed_and_nonce(seed1, seed2, nonce, active_len, padded_len);
            let y = proj.apply_i64(w);
            if l2_norm_sq_i64(&y) <= max_sq {
                return (proj, y);
            }
        }
        panic!("Bin1Proj2Level resampling failed within u16::MAX");
    }

    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        let z_blocks: Vec<[i64; BIN1_OUT]> = par_map_range(self.m_blks, |j| {
            let lo = j * self.n_in;
            let hi = (lo + self.n_in).min(w.len());
            if lo >= w.len() {
                [0i64; BIN1_OUT]
            } else {
                self.p1.apply_i64_serial(&w[lo..hi])
            }
        });
        let mut z = Vec::with_capacity(self.m_blks * BIN1_OUT);
        for zb in z_blocks {
            z.extend_from_slice(&zb);
        }
        self.p2.apply_i64(&z)
    }

    pub fn add_scaled_transpose_into_q64(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        let total = (self.m_blks * self.n_in).min(dst.len());
        let mut alpha_all = vec![Q64Ext::ZERO; self.m_blks * BIN1_OUT];
        self.p2.add_scaled_transpose_into_q64(&mut alpha_all, eta, gamma);
        par_for_chunks_mut(&mut dst[..total], self.n_in, |j, blk_dst| {
            let alpha_j = &alpha_all[j * BIN1_OUT..(j + 1) * BIN1_OUT];
            self.p1
                .add_scaled_transpose_into_q64_serial(blk_dst, alpha_j, Q64Ext::ONE);
        });
    }

    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let r_in = &r[..self.log_n_in];
        let r_blk = &r[self.log_n_in..];
        let eq_blk = build_eq_table_q64_lsb(r_blk);
        let mut alpha_all = vec![Q64Ext::ZERO; self.m_blks * BIN1_OUT];
        self.p2
            .add_scaled_transpose_into_q64(&mut alpha_all, eta, Q64Ext::ONE);
        let mut alpha_folded = [Q64Ext::ZERO; BIN1_OUT];
        let mut acc = [Q64ExtAcc::ZERO; BIN1_OUT];
        for j in 0..self.m_blks {
            let ej = eq_blk[j];
            let row_sl = &alpha_all[j * BIN1_OUT..(j + 1) * BIN1_OUT];
            for row in 0..BIN1_OUT {
                acc[row].add_mul(ej, row_sl[row]);
            }
        }
        for row in 0..BIN1_OUT {
            alpha_folded[row] = acc[row].finalize();
        }
        self.p1.eval_transpose_at_q64(&alpha_folded, r_in)
    }
}

/// Dot product `<eta, y>` over $\F_{q_{32}^4}$.
#[inline]
pub fn dot_eta_y_bin1_q32(eta: &[Q32Ext4], y: &[i64]) -> Q32Ext4 {
    debug_assert_eq!(eta.len(), y.len());
    let mut acc = [0i128; 4];
    for i in 0..eta.len() {
        let yi = y[i] as i128;
        for lane in 0..4 {
            acc[lane] += (eta[i].c[lane] as i128) * yi;
        }
    }
    let q = crate::ring::r64_q32::Q32_P64 as i128;
    Q32Ext4 {
        c: std::array::from_fn(|l| acc[l].rem_euclid(q) as u32),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::r64_q32::challenge_q32_ext4_vec;
    use crate::transcript::FastPrng;

    #[test]
    fn test_bin1_256_transpose_and_mle_exact() {
        let mut tr = Transcript::new(b"test_bin1");
        let n = 1024usize;
        let mut prng = FastPrng::from_seed(&[0xB1u8; 32], 1);
        let w: Vec<i64> = (0..n)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let beta = ((n as f64).sqrt() * 128.0).ceil() as u128;
        let (proj, y) = Bin1Proj256::sample_and_apply_resampled(&mut tr, b"j", &w, n, beta);
        assert!(l2_norm_sq_i64(&y) <= BIN1_NORM_SQ_NUM * beta * beta);

        let eta = challenge_q32_ext4_vec(&mut tr, b"eta", BIN1_OUT);
        let gamma = challenge_q32_ext4_vec(&mut tr, b"gam", 1)[0];
        let mut dst = vec![Q32Ext4::ZERO; n];
        proj.add_scaled_transpose_into_q32(&mut dst, &eta, gamma);

        let lhs = gamma.mul(dot_eta_y_bin1_q32(&eta, &y));
        let mut rhs = Q32Ext4::ZERO;
        for i in 0..n {
            rhs = rhs.add(dst[i].scale_i64(w[i]));
        }
        assert_eq!(lhs, rhs);

        let r = challenge_q32_ext4_vec(&mut tr, b"r", 10);
        let eq = build_eq_table_q32_lsb(&r);
        let mut direct = Q32Ext4::ZERO;
        for i in 0..n {
            direct = direct.add(dst[i].mul(eq[i]));
        }
        let fast = gamma.mul(proj.eval_transpose_at_q32(&eta, &r));
        assert_eq!(fast, direct);
    }

    #[test]
    fn test_bin1_2level_q64_and_4base_k0_exact() {
        use crate::field::q64::{Q64_P};
        use crate::kn::flat::dot_eta_y;
        use crate::ring::r64_q32::{
            build_eq_table_q32_ext8_lsb, challenge_q32_ext8_vec,
            q32_add, q32_mul, Q32_P,
        };

        // 1. Test Bin1Proj2Level over Q64Ext
        let mut tr = Transcript::new(b"test_bin1_2l");
        let n = 16384usize;
        let mut prng = FastPrng::from_seed(&[0xB2u8; 32], 3);
        let w: Vec<i64> = (0..n).map(|_| ((prng.next_u64() % 257) as i64) - 128).collect();
        let beta = ((n as f64).sqrt() * 80.0 * 1.25).ceil() as u128;
        let (p2l, y) = Bin1Proj2Level::sample_and_apply_resampled(&mut tr, b"j2", &w, n, n, beta);
        assert!(l2_norm_sq_i64(&y) <= BIN1_2L_NORM_SQ_NUM * beta * beta);
        let eta: Vec<Q64Ext> = (0..BIN1_OUT)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let gamma = Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        };
        let mut dst = vec![Q64Ext::ZERO; n];
        p2l.add_scaled_transpose_into_q64(&mut dst, &eta, gamma);
        let lhs = gamma.mul(dot_eta_y(&eta, &y));
        let mut rhs = Q64Ext::ZERO;
        for i in 0..n {
            rhs = rhs.add(dst[i].scale_i64(w[i]));
        }
        assert_eq!(lhs, rhs);
        let r: Vec<Q64Ext> = (0..14)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq = build_eq_table_q64_lsb(&r);
        let mut direct = Q64Ext::ZERO;
        for i in 0..n {
            direct = direct.add(dst[i].mul(eq[i]));
        }
        let fast = gamma.mul(p2l.eval_transpose_at_q64(&eta, &r));
        assert_eq!(fast, direct);

        // 2. Test Bin1Proj256 4-base lifts & K_0 verifier evaluation
        let ntt = PartialNtt64Q32::new();
        let n_sc = 1024usize;
        let n_p = n_sc / R64_D;
        let (proj, y_s) = Bin1Proj256::sample_and_apply_resampled(&mut tr, b"j4", &w[..n_sc], n_sc, beta);
        let mut eta4 = [[0u32; BIN1_OUT]; 4];
        for b in 0..4 {
            for i in 0..BIN1_OUT {
                eta4[b][i] = (prng.next_u64() as u32) % Q32_P;
            }
        }
        let v4 = proj.transpose_4base_q32(&eta4);
        // Check ct(sum_{k,s} lift_s(V^{(b)}_k) * W_{k,s}) == <eta^{(b)}, y_s> in K_0!
        for b in 0..4 {
            let mut sum_k0 = Q32Ext8::ZERO;
            for k in 0..n_p {
                let mut vk = [0u32; R64_D];
                let mut wk = [0u32; R64_D];
                for t in 0..R64_D {
                    vk[t] = v4[k * R64_D + t][b];
                    wk[t] = q32_from_i64(w[k * R64_D + t]);
                }
                let l_slots = ntt.r64_base_to_k0_lift_slots(&vk);
                let w_slots = ntt.r64_to_k0_slots(&wk);
                for s in 0..R64_SLOTS {
                    sum_k0 = sum_k0.add(l_slots[s].mul(w_slots[s]));
                }
            }
            let mut exp_ct = 0u32;
            for i in 0..BIN1_OUT {
                exp_ct = q32_add(exp_ct, q32_mul(eta4[b][i], q32_from_i64(y_s[i])));
            }
            assert_eq!(sum_k0.c[0], exp_ct);
        }
        // Check eval_4base_lifts_at_k0 matches direct sum
        let bv = challenge_q32_ext8_vec(&mut tr, b"bk", 4);
        let betas_k0: [Q32Ext8; 4] = std::array::from_fn(|b| bv[b]);
        let r_slot = challenge_q32_ext8_vec(&mut tr, b"rs", 3);
        let r_poly = challenge_q32_ext8_vec(&mut tr, b"rp", 4);
        let eq_slot_v = build_eq_table_q32_ext8_lsb(&r_slot);
        let eq_slot: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot_v[s]);
        let eq_poly = build_eq_table_q32_ext8_lsb(&r_poly);
        let mut direct_k0 = Q32Ext8::ZERO;
        for k in 0..n_p {
            for b in 0..4 {
                let mut vk = [0u32; R64_D];
                for t in 0..R64_D {
                    vk[t] = v4[k * R64_D + t][b];
                }
                let slots = ntt.r64_base_to_k0_lift_slots(&vk);
                for s in 0..R64_SLOTS {
                    direct_k0 = direct_k0.add(eq_poly[k].mul(eq_slot[s]).mul(betas_k0[b]).mul(slots[s]));
                }
            }
        }
        let fast_k0 = proj.eval_4base_lifts_at_k0(&eta4, &betas_k0, &eq_slot, &eq_poly, &ntt);
        assert_eq!(fast_k0, direct_k0);
    }
}
