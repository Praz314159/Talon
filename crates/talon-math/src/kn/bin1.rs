//! Exact CLT-free 256-row dense $\mathrm{Bin}_1$ projection (`Theorem A.7`) for small L2-resident
//! tail stages over $q_{32} = 2^{32} - 527$ and $\F_{q_{32}^4}$.
//!
//! Each matrix entry $J_{i, x} \in \{-1, 0, 1\}$ is sampled independently with distribution
//! $\mathrm{Bin}_1$: $\Pr[-1] = 1/4$, $\Pr[0] = 1/2$, $\Pr[+1] = 1/4$ (2 bits per entry:
//! `(b0 - b1)` from two uniform bits). Thus $\E[\|J w\|_2^2] = 128 \|w\|_2^2$.
//!
//! With nonce resampling (`||J w||_2^2 <= 136 * beta^2`, ~70% single-trial acceptance, avg 1.4 tries),
//! the extracted witness satisfies $\|w^\star\|_2 \le 3.35 \beta$ with exact CLT-free soundness
//! (and `q / 1024` modular headroom, fitting `q = 32` bits with >4.5 bits to spare!).

use crate::config::{num_threads, par_for_chunks_mut, par_map_range};
use crate::kn::flat::l2_norm_sq_i64;
use crate::ring::r64_q32::{build_eq_table_q32_lsb, q32_from_i64, Q32Ext4};
use crate::transcript::Transcript;

/// Number of output rows $n_{\mathrm{proj}} = 256$.
pub const BIN1_OUT: usize = 256;
/// Verifier-enforced squared norm threshold factor: `||J w||_2^2 <= 136 * beta^2`
/// (`E[||J w||_2^2] = 128 * ||w||_2^2`, >70% single-trial acceptance with nonce resampling!).
pub const BIN1_NORM_SQ_NUM: u128 = 136;
/// Conservative extraction slack factor (`3.35x`, matching Theorem A.7 / Remark 3.8).
pub const BIN1_EXTRACTION_FACTOR: f64 = 3.35;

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
        let max_sq = BIN1_NORM_SQ_NUM.saturating_mul(beta.saturating_mul(beta));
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
        let n_chunks = (n + CHUNK - 1) / CHUNK;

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
            let blk = ((n + nt - 1) / nt + TILE - 1) / TILE * TILE;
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
        let n_hi = (n + lo_len - 1) / lo_len;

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
            let blk = (n_hi + nt - 1) / nt;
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
}
