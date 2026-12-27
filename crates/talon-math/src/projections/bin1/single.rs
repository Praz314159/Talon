//! Single-level 256-row dense $\mathrm{Bin}_1$ projection (`Bin1Proj256`) and L1-tiled transpose evaluators.

use crate::aes256::Aes256Key;
use crate::config::{num_threads, par_for_chunks_mut, par_map_range, par_scope};
use crate::field::q64::{Q64Ext, Q64ExtAcc, build_eq_table_q64_lsb};
use crate::projections::bin1::{BIN1_MAX_NONCE, BIN1_NORM_SQ_NUM, BIN1_OUT, q_from_i128};
use crate::projections::kane_nelson::checked_l2_norm_sq_i64;
use crate::ring::r64_q32::{
    PartialNtt64Q32, Q32Ext4, Q32Ext8, build_eq_table_q32_lsb, q32_from_i64, q32_from_i128,
};
use crate::ring::r64_q36::{R64_D, R64_SLOTS};
use crate::transcript::Transcript;

/// Pre-expanded AES-256-CTR stream key for `Bin1Proj256` mask expansion.
///
/// Each column `x` consumes 4 AES-256 blocks (`pair_idx in 0..4`, `lo = (x << 2) | pair_idx`,
/// `hi = (BIN1_AES_DOMAIN << 16) | nonce`), producing all `8` `u64` words (`512` bits = `256`
/// 2-bit $\mathrm{Bin}_1$ codes) with 100% bit utilization and $O(1)$ random access.
#[derive(Clone, Copy, Debug)]
pub struct Bin1StreamKey {
    pub aes: Aes256Key,
    pub nonce: u16,
}

impl Bin1StreamKey {
    /// Expand a 256-bit Fiat–Shamir seed and resampling nonce into an AES-256-CTR stream key.
    #[inline]
    pub fn new(seed: [u8; 32], nonce: u16) -> Self {
        Self {
            aes: Aes256Key::new(seed),
            nonce,
        }
    }

    /// Generate all 8 `u64` words (`512` bits) for column `x`.
    #[inline]
    pub fn col_words(&self, x: usize) -> [u64; 8] {
        self.aes.bin1_col_words(self.nonce, x)
    }

    /// Fill word pair `wi = 2 * pair_idx` (`wds0[0..len]`) and `wi = 2 * pair_idx + 1`
    /// (`wds1[0..len]`) for columns `start .. start + len` (`pair_idx in 0..4`).
    #[inline]
    pub fn fill_word_pair(
        &self,
        pair_idx: usize,
        start: usize,
        len: usize,
        wds0: &mut [u64],
        wds1: &mut [u64],
    ) {
        self.aes
            .fill_bin1_word_pair(self.nonce, pair_idx, start, len, wds0, wds1);
    }
}

#[inline(always)]
fn acc_bin1_word(loc_32: &mut [i64], mut wd: u64, v: i64) {
    // Tiny 4-entry LUT for 2-bit Bin1 code: 00->0, 01->+v, 10->-v, 11->0 (zero muls!).
    let lut4 = [0i64, v, -v, 0i64];
    for slot in loc_32.iter_mut() {
        *slot += lut4[(wd & 3) as usize];
        wd >>= 2;
    }
}

#[inline(always)]
fn eval_byte_word_l1(
    wi: usize,
    len: usize,
    wds: &[u64],
    luts: &[[[i64; 4]; 256]],
    acc: &mut [[i64; 4]],
) {
    // Half-pass A (32 KiB L1D)
    let l0 = &luts[wi * 8];
    let l1 = &luts[wi * 8 + 1];
    let l2 = &luts[wi * 8 + 2];
    let l3 = &luts[wi * 8 + 3];
    for j in 0..len {
        let wd = wds[j];
        let a0 = l0[(wd & 0xFF) as usize];
        let a1 = l1[((wd >> 8) & 0xFF) as usize];
        let a2 = l2[((wd >> 16) & 0xFF) as usize];
        let a3 = l3[((wd >> 24) & 0xFF) as usize];
        let dst = &mut acc[j];
        dst[0] += a0[0] + a1[0] + a2[0] + a3[0];
        dst[1] += a0[1] + a1[1] + a2[1] + a3[1];
        dst[2] += a0[2] + a1[2] + a2[2] + a3[2];
        dst[3] += a0[3] + a1[3] + a2[3] + a3[3];
    }
    // Half-pass B (32 KiB L1D)
    let l4 = &luts[wi * 8 + 4];
    let l5 = &luts[wi * 8 + 5];
    let l6 = &luts[wi * 8 + 6];
    let l7 = &luts[wi * 8 + 7];
    for j in 0..len {
        let wd = wds[j];
        let a4 = l4[((wd >> 32) & 0xFF) as usize];
        let a5 = l5[((wd >> 40) & 0xFF) as usize];
        let a6 = l6[((wd >> 48) & 0xFF) as usize];
        let a7 = l7[(wd >> 56) as usize];
        let dst = &mut acc[j];
        dst[0] += a4[0] + a5[0] + a6[0] + a7[0];
        dst[1] += a4[1] + a5[1] + a6[1] + a7[1];
        dst[2] += a4[2] + a5[2] + a6[2] + a7[2];
        dst[3] += a4[3] + a5[3] + a6[3] + a7[3];
    }
}

#[inline(always)]
fn eval_nibble_word_l1(
    wi: usize,
    len: usize,
    wds: &[u64],
    luts: &[[[i64; 4]; 16]],
    acc: &mut [[i64; 4]],
) {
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
        let wd = wds[j];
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

/// Deterministic 256-row $\mathrm{Bin}_1$ projection matrix streamed on the fly from `(seed, nonce)`
/// via FIPS-197 AES-256-CTR with zero heap matrix storage.
#[derive(Clone, Debug)]
pub struct Bin1Proj256 {
    pub seed: [u8; 32],
    pub nonce: u16,
    pub active_len: usize,
}

impl Bin1Proj256 {
    /// Expand `(self.seed, self.nonce)` into a reusable AES-256-CTR stream key.
    #[inline]
    pub fn stream_key(&self) -> Bin1StreamKey {
        Bin1StreamKey::new(self.seed, self.nonce)
    }

    /// Checked verifier constructor rejecting `nonce > BIN1_MAX_NONCE`.
    pub fn try_from_seed_and_nonce(seed: [u8; 32], nonce: u16, active_len: usize) -> Option<Self> {
        if nonce > BIN1_MAX_NONCE {
            return None;
        }
        Some(Self {
            seed,
            nonce,
            active_len,
        })
    }

    /// Create a verifier instance with explicit `nonce` from the proof (enforcing `nonce <= BIN1_MAX_NONCE`).
    pub fn from_seed_and_nonce(seed: [u8; 32], nonce: u16, active_len: usize) -> Self {
        Self::try_from_seed_and_nonce(seed, nonce, active_len)
            .expect("Bin1Proj256: nonce exceeds BIN1_MAX_NONCE")
    }

    /// Prover: sample seed from transcript and resample `nonce = 0..=BIN1_MAX_NONCE` until
    /// `||J w||_2^2 <= 136 * beta^2` (typically succeeds on `nonce = 0` or `1`!).
    pub fn sample_and_apply_resampled(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i64],
        active_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let seed = tr.challenge_seed(label);
        let w_norm_sq = checked_l2_norm_sq_i64(&w[..active_len.min(w.len())])
            .expect("Bin1Proj256::sample_and_apply_resampled: witness norm overflowed u128");
        let max_w_sq = beta
            .checked_mul(beta)
            .expect("Bin1Proj256::sample_and_apply_resampled: beta^2 overflowed u128");
        let two_max_w_sq = max_w_sq
            .checked_mul(2)
            .expect("Bin1Proj256::sample_and_apply_resampled: 2*beta^2 overflowed u128");
        assert!(
            w_norm_sq <= two_max_w_sq,
            "Bin1Proj256::sample_and_apply_resampled: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({two_max_w_sq}) — check beta / stage1_ell_w!",
        );
        let max_sq = BIN1_NORM_SQ_NUM
            .checked_mul(max_w_sq)
            .expect("Bin1Proj256::sample_and_apply_resampled: max_sq overflowed u128");
        for nonce in 0..=BIN1_MAX_NONCE {
            let proj = Self {
                seed,
                nonce,
                active_len,
            };
            let y = proj.apply_i64(w);
            if checked_l2_norm_sq_i64(&y).is_some_and(|s| s <= max_sq) {
                return (proj, y);
            }
        }
        panic!("Bin1Proj256 resampling failed to find nonce within BIN1_MAX_NONCE (check beta!)");
    }

    /// Prover: compute `y = J * w in Z^{256}`.
    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        let n = self.active_len;
        debug_assert!(w.len() >= n);
        let key = self.stream_key();
        const CHUNK: usize = 8192;
        let n_chunks = n.div_ceil(CHUNK);

        let run_range = |lo: usize, hi: usize| -> [i64; BIN1_OUT] {
            let mut loc = [0i64; BIN1_OUT];
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() {
                let mut out_arr = [loc];
                unsafe {
                    crate::arch::avx512::x86::avx512_bin1_apply_blocks(
                        &key,
                        lo,
                        &[&w[lo..hi]],
                        &mut out_arr,
                    );
                }
                return out_arr[0];
            }
            const TILE: usize = 256;
            let mut wds0 = [0u64; TILE];
            let mut wds1 = [0u64; TILE];
            let sl = &w[lo..hi];
            let mut off = 0usize;
            while off < sl.len() {
                let cur_len = TILE.min(sl.len() - off);
                let tile = &sl[off..off + cur_len];
                if tile.iter().all(|&v| v == 0) {
                    off += cur_len;
                    continue;
                }
                for pair in 0..4 {
                    key.fill_word_pair(
                        pair,
                        lo + off,
                        cur_len,
                        &mut wds0[..cur_len],
                        &mut wds1[..cur_len],
                    );
                    let r0 = pair * 64;
                    let r1 = r0 + 32;
                    for j in 0..cur_len {
                        let v = tile[j];
                        if v == 0 {
                            continue;
                        }
                        acc_bin1_word(&mut loc[r0..r0 + 32], wds0[j], v);
                        acc_bin1_word(&mut loc[r1..r1 + 32], wds1[j], v);
                    }
                }
                off += cur_len;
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

    /// Populate 64 precomputed 4-row (8-bit) lookup tables in-place (zero heap allocation).
    pub(crate) fn fill_eta_byte_luts(eta: &[[i64; 4]; BIN1_OUT], luts: &mut [[[i64; 4]; 256]]) {
        debug_assert_eq!(luts.len(), 64);
        let sgn = [0i64, 1, -1, 0];
        for g in 0..64 {
            let e0 = eta[g * 4];
            let e1 = eta[g * 4 + 1];
            let e2 = eta[g * 4 + 2];
            let e3 = eta[g * 4 + 3];
            let mut t01 = [[0i64; 4]; 16];
            let mut t23 = [[0i64; 4]; 16];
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
    }

    /// Build 64 precomputed 4-row (8-bit) lookup tables for `eta` (`8` byte-LUTs per `u64` word).
    /// Each word's `8` LUTs total `8 * 256 * 32B = 64 KiB` (fits cleanly in L1D when traversed word-outer!).
    /// Total build cost: `64 * 256` vector adds (~15 µs).
    fn build_eta_byte_luts(eta: &[[i64; 4]; BIN1_OUT]) -> Vec<[[i64; 4]; 256]> {
        let mut luts = vec![[[0i64; 4]; 256]; 64];
        Self::fill_eta_byte_luts(eta, &mut luts);
        luts
    }

    /// Precompute all `8 × n` AES-256-CTR words for `p1` once (amortized across all `m_blks` blocks
    /// in `Bin1Proj2Level::add_scaled_transpose_into_q64`).
    pub(crate) fn precompute_wds(&self, n: usize) -> [Vec<u64>; 8] {
        let key = self.stream_key();
        let mut wds: [Vec<u64>; 8] = std::array::from_fn(|_| vec![0u64; n]);
        if n >= 4096 && num_threads() > 1 {
            let [w0, w1, w2, w3, w4, w5, w6, w7] = &mut wds;
            let pairs: [(&mut [u64], &mut [u64]); 4] = [
                (w0.as_mut_slice(), w1.as_mut_slice()),
                (w2.as_mut_slice(), w3.as_mut_slice()),
                (w4.as_mut_slice(), w5.as_mut_slice()),
                (w6.as_mut_slice(), w7.as_mut_slice()),
            ];
            let blk = n.div_ceil((num_threads() / 4).max(1)).max(1024);
            par_scope(|s| {
                for (pair, (s0, s1)) in pairs.into_iter().enumerate() {
                    for (cid, (c0, c1)) in s0.chunks_mut(blk).zip(s1.chunks_mut(blk)).enumerate() {
                        let base = cid * blk;
                        s.spawn(move || {
                            key.fill_word_pair(pair, base, c0.len(), c0, c1);
                        });
                    }
                }
            });
        } else {
            for pair in 0..4 {
                let (left, right) = wds.split_at_mut(2 * pair + 1);
                key.fill_word_pair(pair, 0, n, &mut left[2 * pair], &mut right[0]);
            }
        }
        wds
    }

    /// Evaluate `(J^T eta)` block dots from precomputed `wds[8][len]` (`len <= 1024`) with zero hashing.
    #[inline]
    pub(crate) fn eval_block_dots_l1_from_wds(
        wds: &[&[u64]; 8],
        luts: &[[[i64; 4]; 256]],
        acc: &mut [[i64; 4]],
    ) {
        let len = wds[0].len();
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() && len <= 1024 {
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_eval_block_dots_l1_from_wds(wds, luts, acc);
            }
            return;
        }
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        for wi in 0..8 {
            let wd_sl = wds[wi];
            let l0 = &luts[wi * 8];
            let l1 = &luts[wi * 8 + 1];
            let l2 = &luts[wi * 8 + 2];
            let l3 = &luts[wi * 8 + 3];
            for j in 0..len {
                let wd = wd_sl[j];
                let a0 = l0[(wd & 0xFF) as usize];
                let a1 = l1[((wd >> 8) & 0xFF) as usize];
                let a2 = l2[((wd >> 16) & 0xFF) as usize];
                let a3 = l3[((wd >> 24) & 0xFF) as usize];
                let dst = &mut acc[j];
                dst[0] += a0[0] + a1[0] + a2[0] + a3[0];
                dst[1] += a0[1] + a1[1] + a2[1] + a3[1];
                dst[2] += a0[2] + a1[2] + a2[2] + a3[2];
                dst[3] += a0[3] + a1[3] + a2[3] + a3[3];
            }
            let l4 = &luts[wi * 8 + 4];
            let l5 = &luts[wi * 8 + 5];
            let l6 = &luts[wi * 8 + 6];
            let l7 = &luts[wi * 8 + 7];
            for j in 0..len {
                let wd = wd_sl[j];
                let a4 = l4[((wd >> 32) & 0xFF) as usize];
                let a5 = l5[((wd >> 40) & 0xFF) as usize];
                let a6 = l6[((wd >> 48) & 0xFF) as usize];
                let a7 = l7[(wd >> 56) as usize];
                let dst = &mut acc[j];
                dst[0] += a4[0] + a5[0] + a6[0] + a7[0];
                dst[1] += a4[1] + a5[1] + a6[1] + a7[1];
                dst[2] += a4[2] + a5[2] + a6[2] + a7[2];
                dst[3] += a4[3] + a5[3] + a6[3] + a7[3];
            }
        }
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
        key: &Bin1StreamKey,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 16]],
        acc: &mut [[i64; 4]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() && len <= 1024 {
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_eval_block_dots_nibble_l1(
                    key, start, len, luts, acc,
                );
            }
            return;
        }
        debug_assert!(len <= 1024 && acc.len() >= len);
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let mut wds0 = [0u64; 1024];
        let mut wds1 = [0u64; 1024];
        for pair in 0..4 {
            key.fill_word_pair(pair, start, len, &mut wds0[..len], &mut wds1[..len]);
            eval_nibble_word_l1(2 * pair, len, &wds0[..len], luts, acc);
            eval_nibble_word_l1(2 * pair + 1, len, &wds1[..len], luts, acc);
        }
    }

    /// Precompute 64 4-row (8-bit, 256-entry) byte-LUTs (`512 KiB`) for large-`N` `Bin1` projections.
    pub fn build_eta_byte_luts_pub(eta: &[[i64; 4]; BIN1_OUT]) -> Vec<[[i64; 4]; 256]> {
        Self::build_eta_byte_luts(eta)
    }

    /// Public wrapper for word-outer 8-bit byte-LUT block evaluation.
    #[inline]
    pub fn eval_block_dots_l1_pub(
        key: &Bin1StreamKey,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 256]],
        acc: &mut [[i64; 4]],
    ) {
        Self::eval_block_dots_l1(key, start, len, luts, acc);
    }

    /// Word-outer L1-resident block evaluation of `(J^T eta)[start..end]` using `4` byte-LUTs (`32 KiB`)
    /// per half-pass (100% L1D-resident on Zen 5 & Apple Silicon!), backed by hardware AES-256-CTR.
    #[inline]
    fn eval_block_dots_l1(
        key: &Bin1StreamKey,
        start: usize,
        len: usize,
        luts: &[[[i64; 4]; 256]],
        acc: &mut [[i64; 4]],
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() && len <= 1024 {
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_eval_block_dots_l1(
                    key, start, len, luts, acc,
                );
            }
            return;
        }
        debug_assert!(len <= 1024 && acc.len() >= len);
        for slot in &mut acc[..len] {
            *slot = [0; 4];
        }
        let mut wds0 = [0u64; 1024];
        let mut wds1 = [0u64; 1024];
        for pair in 0..4 {
            key.fill_word_pair(pair, start, len, &mut wds0[..len], &mut wds1[..len]);
            eval_byte_word_l1(2 * pair, len, &wds0[..len], luts, acc);
            eval_byte_word_l1(2 * pair + 1, len, &wds1[..len], luts, acc);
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
        let key = self.stream_key();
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
                Self::eval_block_dots_l1(&key, base + off, len, &luts, &mut acc);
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
        let key = self.stream_key();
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
            Self::eval_block_dots_l1(&key, start, len, &luts, &mut acc_buf);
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

    /// Serial helper: compute `y = J * w in Z^{256}` on a compact `i16` slice.
    pub fn apply_i16_serial(&self, w: &[i16]) -> [i64; BIN1_OUT] {
        let n = self.active_len.min(w.len());
        let key = self.stream_key();
        let mut loc = [0i64; BIN1_OUT];
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let mut out_arr = [loc];
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_apply_blocks_i16(
                    &key,
                    0,
                    &[&w[..n]],
                    &mut out_arr,
                );
            }
            return out_arr[0];
        }
        const TILE: usize = 256;
        let mut wds0 = [0u64; TILE];
        let mut wds1 = [0u64; TILE];
        let mut off = 0usize;
        while off < n {
            let cur_len = TILE.min(n - off);
            let tile = &w[off..off + cur_len];
            if tile.iter().all(|&v| v == 0) {
                off += cur_len;
                continue;
            }
            for pair in 0..4 {
                key.fill_word_pair(
                    pair,
                    off,
                    cur_len,
                    &mut wds0[..cur_len],
                    &mut wds1[..cur_len],
                );
                let r0 = pair * 64;
                let r1 = r0 + 32;
                for j in 0..cur_len {
                    let v = tile[j] as i64;
                    if v == 0 {
                        continue;
                    }
                    acc_bin1_word(&mut loc[r0..r0 + 32], wds0[j], v);
                    acc_bin1_word(&mut loc[r1..r1 + 32], wds1[j], v);
                }
            }
            off += cur_len;
        }
        loc
    }

    /// Serial helper: compute `y = J * w in Z^{256}` on a single thread (used inside `Bin1Proj2Level`).
    pub fn apply_i64_serial(&self, w: &[i64]) -> [i64; BIN1_OUT] {
        let n = self.active_len.min(w.len());
        let key = self.stream_key();
        let mut loc = [0i64; BIN1_OUT];
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let mut out_arr = [loc];
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_apply_blocks(
                    &key,
                    0,
                    &[&w[..n]],
                    &mut out_arr,
                );
            }
            return out_arr[0];
        }
        const TILE: usize = 256;
        let mut wds0 = [0u64; TILE];
        let mut wds1 = [0u64; TILE];
        let mut off = 0usize;
        while off < n {
            let cur_len = TILE.min(n - off);
            let tile = &w[off..off + cur_len];
            if tile.iter().all(|&v| v == 0) {
                off += cur_len;
                continue;
            }
            for pair in 0..4 {
                key.fill_word_pair(
                    pair,
                    off,
                    cur_len,
                    &mut wds0[..cur_len],
                    &mut wds1[..cur_len],
                );
                let r0 = pair * 64;
                let r1 = r0 + 32;
                for j in 0..cur_len {
                    let v = tile[j];
                    if v == 0 {
                        continue;
                    }
                    acc_bin1_word(&mut loc[r0..r0 + 32], wds0[j], v);
                    acc_bin1_word(&mut loc[r1..r1 + 32], wds1[j], v);
                }
            }
            off += cur_len;
        }
        loc
    }

    /// Serial helper: compute `y = J * w in Z^{256}` on a compact `i8` slice.
    pub fn apply_i8_serial(&self, w: &[i8]) -> [i64; BIN1_OUT] {
        let n = self.active_len.min(w.len());
        let key = self.stream_key();
        let mut loc = [0i64; BIN1_OUT];
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            let mut out_arr = [loc];
            unsafe {
                crate::arch::avx512::x86::avx512_bin1_apply_blocks_i8(
                    &key,
                    0,
                    &[&w[..n]],
                    &mut out_arr,
                );
            }
            return out_arr[0];
        }
        const TILE: usize = 256;
        let mut wds0 = [0u64; TILE];
        let mut wds1 = [0u64; TILE];
        let mut off = 0usize;
        while off < n {
            let cur_len = TILE.min(n - off);
            let tile = &w[off..off + cur_len];
            if tile.iter().all(|&v| v == 0) {
                off += cur_len;
                continue;
            }
            for pair in 0..4 {
                key.fill_word_pair(
                    pair,
                    off,
                    cur_len,
                    &mut wds0[..cur_len],
                    &mut wds1[..cur_len],
                );
                let r0 = pair * 64;
                let r1 = r0 + 32;
                for j in 0..cur_len {
                    let v = tile[j] as i64;
                    if v == 0 {
                        continue;
                    }
                    acc_bin1_word(&mut loc[r0..r0 + 32], wds0[j], v);
                    acc_bin1_word(&mut loc[r1..r1 + 32], wds1[j], v);
                }
            }
            off += cur_len;
        }
        loc
    }

    #[inline(always)]
    pub(crate) fn split_q64_eta_limbs(eta: &[Q64Ext], gamma: Q64Ext) -> [[i64; 4]; BIN1_OUT] {
        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            let g = eta[i].mul(gamma);
            eta_t[i] = [
                (g.c0 & 0xFFFF_FFFF) as i64,
                (g.c0 >> 32) as i64,
                (g.c1 & 0xFFFF_FFFF) as i64,
                (g.c1 >> 32) as i64,
            ];
        }
        eta_t
    }

    #[inline(always)]
    pub(crate) fn recombine_q64_from_limbs(s: [i64; 4]) -> Q64Ext {
        let c0_sum = (s[0] as i128) + ((s[1] as i128) << 32);
        let c1_sum = (s[2] as i128) + ((s[3] as i128) << 32);
        Q64Ext {
            c0: q_from_i128(c0_sum),
            c1: q_from_i128(c1_sum),
        }
    }

    pub fn add_scaled_transpose_into_q64_serial(
        &self,
        dst: &mut [Q64Ext],
        eta: &[Q64Ext],
        gamma: Q64Ext,
    ) {
        let n = self.active_len.min(dst.len());
        let key = self.stream_key();
        let eta_t = Self::split_q64_eta_limbs(eta, gamma);
        const TILE: usize = 256;
        let mut acc = [[0i64; 4]; TILE];
        if n >= 2048 {
            let luts = Self::build_eta_byte_luts(&eta_t);
            let mut off = 0usize;
            while off < n {
                let len = TILE.min(n - off);
                Self::eval_block_dots_l1(&key, off, len, &luts, &mut acc);
                for j in 0..len {
                    dst[off + j] = dst[off + j].add(Self::recombine_q64_from_limbs(acc[j]));
                }
                off += len;
            }
        } else {
            let luts = Self::build_eta_nibble_luts(&eta_t);
            let mut off = 0usize;
            while off < n {
                let len = TILE.min(n - off);
                Self::eval_block_dots_nibble_l1(&key, off, len, &luts, &mut acc);
                for j in 0..len {
                    dst[off + j] = dst[off + j].add(Self::recombine_q64_from_limbs(acc[j]));
                }
                off += len;
            }
        }
    }

    pub fn add_scaled_transpose_into_q64(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        let n = self.active_len.min(dst.len());
        let key = self.stream_key();
        let eta_t = Self::split_q64_eta_limbs(eta, gamma);
        const TILE: usize = 256;
        if n >= 2048 {
            let luts = Self::build_eta_byte_luts(&eta_t);
            let run_slice = |base: usize, slice: &mut [Q64Ext]| {
                let mut acc = [[0i64; 4]; TILE];
                let mut off = 0usize;
                while off < slice.len() {
                    let len = TILE.min(slice.len() - off);
                    Self::eval_block_dots_l1(&key, base + off, len, &luts, &mut acc);
                    for j in 0..len {
                        slice[off + j] = slice[off + j].add(Self::recombine_q64_from_limbs(acc[j]));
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
        } else {
            let luts = Self::build_eta_nibble_luts(&eta_t);
            let mut acc = [[0i64; 4]; TILE];
            let mut off = 0usize;
            while off < n {
                let len = TILE.min(n - off);
                Self::eval_block_dots_nibble_l1(&key, off, len, &luts, &mut acc);
                for j in 0..len {
                    dst[off + j] = dst[off + j].add(Self::recombine_q64_from_limbs(acc[j]));
                }
                off += len;
            }
        }
    }

    /// Fused L1-resident block fold: compute `alpha_folded[row] = sum_{j=0..eq_blk.len()-1} eq_blk[j] * (J^T eta)[j * 256 + row]`
    /// without materializing the full `m_blks * 256` transpose vector.
    pub fn fold_blocks_transpose_q64(
        &self,
        eta: &[Q64Ext],
        eq_blk: &[Q64Ext],
    ) -> [Q64Ext; BIN1_OUT] {
        let m_blks = eq_blk.len();
        let n = self.active_len.min(m_blks * BIN1_OUT);
        let key = self.stream_key();
        let eta_t = Self::split_q64_eta_limbs(eta, Q64Ext::ONE);
        let use_byte = n >= 2048;
        let byte_luts = if use_byte {
            Self::build_eta_byte_luts(&eta_t)
        } else {
            Vec::new()
        };
        let nibble_luts = if !use_byte {
            Self::build_eta_nibble_luts(&eta_t)
        } else {
            Vec::new()
        };

        let run_range = |j_lo: usize, j_hi: usize| -> [Q64Ext; BIN1_OUT] {
            let mut acc_buf = [[0i64; 4]; BIN1_OUT];
            let mut loc = [Q64ExtAcc::ZERO; BIN1_OUT];
            for j in j_lo..j_hi {
                let start = j * BIN1_OUT;
                if start >= n {
                    break;
                }
                let len = BIN1_OUT.min(n - start);
                if use_byte {
                    Self::eval_block_dots_l1(&key, start, len, &byte_luts, &mut acc_buf);
                } else {
                    Self::eval_block_dots_nibble_l1(&key, start, len, &nibble_luts, &mut acc_buf);
                }
                let ej = eq_blk[j];
                for row in 0..len {
                    loc[row].add_mul(ej, Self::recombine_q64_from_limbs(acc_buf[row]));
                }
            }
            let mut out = [Q64Ext::ZERO; BIN1_OUT];
            for row in 0..BIN1_OUT {
                out[row] = loc[row].finalize();
            }
            out
        };

        if m_blks >= 16 && num_threads() > 1 {
            let nt = num_threads().min(m_blks);
            let blk = m_blks.div_ceil(nt);
            let parts = par_map_range(nt, |tid| {
                let j_lo = tid * blk;
                let j_hi = (j_lo + blk).min(m_blks);
                run_range(j_lo, j_hi)
            });
            let mut out = [Q64Ext::ZERO; BIN1_OUT];
            for part in parts {
                for row in 0..BIN1_OUT {
                    out[row] = out[row].add(part[row]);
                }
            }
            out
        } else {
            run_range(0, m_blks)
        }
    }

    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        let n = self.active_len;
        let key = self.stream_key();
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
        let eta_t = Self::split_q64_eta_limbs(eta, Q64Ext::ONE);
        let use_byte = n >= 2048;
        let byte_luts = if use_byte {
            Self::build_eta_byte_luts(&eta_t)
        } else {
            Vec::new()
        };
        let nibble_luts = if !use_byte {
            Self::build_eta_nibble_luts(&eta_t)
        } else {
            Vec::new()
        };
        let eval_block = |hi: usize| -> Q64Ext {
            let start = hi * lo_len;
            let len = lo_len.min(n - start);
            let mut acc_buf = [[0i64; 4]; 256];
            if use_byte {
                Self::eval_block_dots_l1(&key, start, len, &byte_luts, &mut acc_buf);
            } else {
                Self::eval_block_dots_nibble_l1(&key, start, len, &nibble_luts, &mut acc_buf);
            }
            let mut acc = Q64ExtAcc::ZERO;
            for j in 0..len {
                acc.add_mul(Self::recombine_q64_from_limbs(acc_buf[j]), eq_lo[j]);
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
        let key = self.stream_key();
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
                Self::eval_block_dots_l1(&key, base + off, len, &luts, &mut acc);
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

        let key = self.stream_key();
        let mut eta_t = [[0i64; 4]; BIN1_OUT];
        for i in 0..BIN1_OUT {
            eta_t[i] = [
                eta4[0][i] as i64,
                eta4[1][i] as i64,
                eta4[2][i] as i64,
                eta4[3][i] as i64,
            ];
        }
        // Use 4-bit nibble LUTs only below 2048 scalars; 8-bit byte LUTs halve YMM loads for 2K+ scalars!
        let use_nibble = n_scalars < 2048;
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
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() {
                let mut poly_acc_u64 = [[[0u64; 8]; 4]; R64_D];
                let mut dot_buf = [[0i64; 4]; 1024];
                let mut p = p_lo;
                while p < p_hi {
                    let batch_p = 16usize.min(p_hi - p);
                    let start_sc = p * R64_D;
                    let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
                    if use_nibble {
                        Self::eval_block_dots_nibble_l1(
                            &key,
                            start_sc,
                            len_sc,
                            &nib_luts,
                            &mut dot_buf,
                        );
                    } else {
                        Self::eval_block_dots_l1(&key, start_sc, len_sc, &byte_luts, &mut dot_buf);
                    }
                    for bp in 0..batch_p {
                        let off = bp * R64_D;
                        let lim = R64_D.min(len_sc.saturating_sub(off));
                        unsafe {
                            crate::arch::avx512::x86::avx512_acc_q32_ext8_poly(
                                &dot_buf[off..off + lim],
                                lim,
                                eq_poly[p + bp].c,
                                &mut poly_acc_u64,
                            );
                        }
                    }
                    p += batch_p;
                }
                let mut tot = Q32Ext8::ZERO;
                for t in 0..R64_D {
                    for b in 0..4 {
                        let src = &poly_acc_u64[t][b];
                        let elem = Q32Ext8 {
                            c: std::array::from_fn(|l| {
                                (src[l] % crate::ring::r64_q32::Q32_P64) as u32
                            }),
                        };
                        tot = tot.add(t_tbl[b][t].mul(elem));
                    }
                }
                return tot;
            }

            // Cache-friendly `[t][b][lane]` signed `i128` accumulation: ZERO `q32_from_i64` inside loop!
            let mut poly_acc = [[[0i128; 8]; 4]; R64_D];
            let mut dot_buf = [[0i64; 4]; 1024];
            let mut p = p_lo;
            while p < p_hi {
                let batch_p = 16usize.min(p_hi - p); // 16 polys = 1024 scalars -> amortizes LUT across 1024 cols!
                let start_sc = p * R64_D;
                let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
                if use_nibble {
                    Self::eval_block_dots_nibble_l1(
                        &key,
                        start_sc,
                        len_sc,
                        &nib_luts,
                        &mut dot_buf,
                    );
                } else {
                    Self::eval_block_dots_l1(&key, start_sc, len_sc, &byte_luts, &mut dot_buf);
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
