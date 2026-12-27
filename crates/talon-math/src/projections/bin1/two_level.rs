//! 2-level composed $\mathrm{Bin}_1^{(2)} = J_2 (I_m \otimes J_1)$ projection (`Bin1Proj2Level`).

use crate::config::{num_threads, par_for_chunks_mut, par_map_range, par_scope};
use crate::field::q64::{Q64Ext, build_eq_table_q64_lsb};
use crate::projections::bin1::{BIN1_2L_NORM_SQ_NUM, BIN1_MAX_NONCE, BIN1_OUT, Bin1Proj256};
use crate::projections::kane_nelson::{
    checked_l2_norm_sq_i8, checked_l2_norm_sq_i16, checked_l2_norm_sq_i64,
};
use crate::transcript::Transcript;

/// **2-Level Composed $\mathrm{Bin}_1^{(2)}$ Projection** $\bm \Pi^{(2)} = \bm J_2 (\bm I_m \otimes \bm J_1)$:
/// - Only **`256` output coordinates** (`4×` smaller wire size than `Kn2Level`'s `1,024`!).
/// - Exact CLT-free soundness via `Talon.ComposedBin1Modular.bin1_2level_modq_soundness_128nonce`
///   (`extraction_factor = 6`, 128-nonce union bound, 0 custom axioms / 0 `sorry`).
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

    /// Checked verifier constructor rejecting `nonce > BIN1_MAX_NONCE`.
    pub fn try_from_seed_and_nonce(
        seed1: [u8; 32],
        seed2: [u8; 32],
        nonce: u16,
        active_len: usize,
        padded_len: usize,
    ) -> Option<Self> {
        if nonce > BIN1_MAX_NONCE {
            return None;
        }
        let (n_in, log_n_in, m_blks) = Self::choose_dims(active_len, padded_len);
        let p1 = Bin1Proj256::try_from_seed_and_nonce(seed1, nonce, n_in)?;
        let p2 = Bin1Proj256::try_from_seed_and_nonce(seed2, nonce, m_blks * BIN1_OUT)?;
        Some(Self {
            p1,
            p2,
            n_in,
            log_n_in,
            m_blks,
            nonce,
        })
    }

    pub fn from_seed_and_nonce(
        seed1: [u8; 32],
        seed2: [u8; 32],
        nonce: u16,
        active_len: usize,
        padded_len: usize,
    ) -> Self {
        Self::try_from_seed_and_nonce(seed1, seed2, nonce, active_len, padded_len)
            .expect("Bin1Proj2Level: nonce exceeds BIN1_MAX_NONCE")
    }

    pub fn sample_and_apply_resampled(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i64],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let (proj, y, _) =
            Self::sample_and_apply_resampled_with_z(tr, label, w, active_len, padded_len, beta);
        (proj, y)
    }

    /// Same as [`Self::sample_and_apply_resampled`], also returning the exact level-1 block
    /// projections `z_blocks[j] = J_1 * w_block_j` (`m_blks` vectors of length `256`) so callers
    /// using deferred sumcheck never recompute `J_1 * w`!
    pub fn sample_and_apply_resampled_with_z(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i64],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>, Vec<[i64; BIN1_OUT]>) {
        let seed1 = tr.challenge_seed(label);
        let seed2 = tr.challenge_seed(label);
        let w_norm_sq = checked_l2_norm_sq_i64(&w[..active_len.min(w.len())])
            .expect("Bin1Proj2Level::sample_and_apply_resampled: witness norm overflowed u128");
        let max_w_sq = beta
            .checked_mul(beta)
            .expect("Bin1Proj2Level::sample_and_apply_resampled: beta^2 overflowed u128");
        let two_max_w_sq = max_w_sq
            .checked_mul(2)
            .expect("Bin1Proj2Level::sample_and_apply_resampled: 2*beta^2 overflowed u128");
        assert!(
            w_norm_sq <= two_max_w_sq,
            "Bin1Proj2Level::sample_and_apply_resampled: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({two_max_w_sq}) — check beta / stage1_ell_w!",
        );
        let max_sq = BIN1_2L_NORM_SQ_NUM
            .checked_mul(max_w_sq)
            .expect("Bin1Proj2Level::sample_and_apply_resampled: max_sq overflowed u128");
        for nonce in 0..=BIN1_MAX_NONCE {
            let proj = Self::from_seed_and_nonce(seed1, seed2, nonce, active_len, padded_len);
            let (y, z_blocks) = proj.apply_i64_with_z(w);
            if checked_l2_norm_sq_i64(&y).is_some_and(|s| s <= max_sq) {
                return (proj, y, z_blocks);
            }
        }
        panic!("Bin1Proj2Level resampling failed within BIN1_MAX_NONCE");
    }

    pub fn apply_i64(&self, w: &[i64]) -> Vec<i64> {
        self.apply_i64_with_z(w).0
    }

    /// Sample and apply `Bin1Proj2Level` directly on a compact `i8` witness (zero widening to `i64`!).
    pub fn sample_and_apply_resampled_i8(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i8],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let seed1 = tr.challenge_seed(label);
        let seed2 = tr.challenge_seed(label);
        let w_norm_sq = checked_l2_norm_sq_i8(&w[..active_len.min(w.len())])
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i8: witness norm overflowed u128");
        let max_w_sq = beta
            .checked_mul(beta)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i8: beta^2 overflowed u128");
        let two_max_w_sq = max_w_sq
            .checked_mul(2)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i8: 2*beta^2 overflowed u128");
        assert!(
            w_norm_sq <= two_max_w_sq,
            "Bin1Proj2Level::sample_and_apply_resampled_i8: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({two_max_w_sq}) — check beta!",
        );
        let max_sq = BIN1_2L_NORM_SQ_NUM
            .checked_mul(max_w_sq)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i8: max_sq overflowed u128");
        for nonce in 0..=BIN1_MAX_NONCE {
            let proj = Self::from_seed_and_nonce(seed1, seed2, nonce, active_len, padded_len);
            let y = proj.apply_i8(w);
            if checked_l2_norm_sq_i64(&y).is_some_and(|s| s <= max_sq) {
                return (proj, y);
            }
        }
        panic!("Bin1Proj2Level i8 resampling failed within BIN1_MAX_NONCE");
    }

    /// Compute `y = J_2 (I_m \otimes J_1) w` directly on compact `i8` witness slices.
    pub fn apply_i8(&self, w: &[i8]) -> Vec<i64> {
        const B_FALLBACK: usize = 8;
        let b_grp = if self.m_blks < 8 * num_threads() {
            4usize
        } else {
            8usize
        };
        let key = self.p1.stream_key();
        let n_in = self.n_in;
        let n_groups = self.m_blks.div_ceil(b_grp);

        let group_results: Vec<Vec<[i64; BIN1_OUT]>> = par_map_range(n_groups, |gid| {
            let b_start = gid * b_grp;
            let b_cnt = (self.m_blks - b_start).min(b_grp);
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() {
                let mut full_slices: Vec<&[i8]> = Vec::with_capacity(b_cnt);
                let mut partial: Option<&[i8]> = None;
                let mut zero_tail = 0usize;
                for k in 0..b_cnt {
                    let lo = (b_start + k) * n_in;
                    if lo >= w.len() {
                        zero_tail += 1;
                    } else if lo + n_in <= w.len() {
                        full_slices.push(&w[lo..lo + n_in]);
                    } else {
                        partial = Some(&w[lo..w.len()]);
                    }
                }
                let mut out = Vec::with_capacity(b_cnt);
                if !full_slices.is_empty() {
                    let mut full_out = vec![[0i64; BIN1_OUT]; full_slices.len()];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks_i8(
                            &key,
                            0,
                            &full_slices,
                            &mut full_out,
                        );
                    }
                    out.extend(full_out);
                }
                if let Some(p_sl) = partial {
                    let mut p_out = [[0i64; BIN1_OUT]; 1];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks_i8(
                            &key,
                            0,
                            &[p_sl],
                            &mut p_out,
                        );
                    }
                    out.push(p_out[0]);
                }
                for _ in 0..zero_tail {
                    out.push([0i64; BIN1_OUT]);
                }
                return out;
            }
            if b_cnt == B_FALLBACK && (b_start + B_FALLBACK) * n_in <= w.len() {
                let ptrs: [&[i8]; B_FALLBACK] = std::array::from_fn(|k| {
                    let lo = (b_start + k) * n_in;
                    &w[lo..lo + n_in]
                });
                let mut acc = [[0i64; B_FALLBACK]; BIN1_OUT];
                let zero = [0i64; B_FALLBACK];
                const TILE: usize = 256;
                let mut wds0 = [0u64; TILE];
                let mut wds1 = [0u64; TILE];
                let mut off = 0usize;
                while off < n_in {
                    let cur_len = TILE.min(n_in - off);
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
                            let x = off + j;
                            let vs: [i64; B_FALLBACK] = std::array::from_fn(|k| ptrs[k][x] as i64);
                            if vs == zero {
                                continue;
                            }
                            let neg_vs: [i64; B_FALLBACK] = std::array::from_fn(|k| -vs[k]);
                            let lut: [[i64; B_FALLBACK]; 4] = [zero, vs, neg_vs, zero];
                            let mut wd = wds0[j];
                            for r in r0..r0 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B_FALLBACK {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                            let mut wd = wds1[j];
                            for r in r1..r1 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B_FALLBACK {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                        }
                    }
                    off += cur_len;
                }
                let mut out = vec![[0i64; BIN1_OUT]; B_FALLBACK];
                for r in 0..BIN1_OUT {
                    for k in 0..B_FALLBACK {
                        out[k][r] = acc[r][k];
                    }
                }
                out
            } else {
                (0..b_cnt)
                    .map(|k| {
                        let lo = (b_start + k) * n_in;
                        let hi = (lo + n_in).min(w.len());
                        if lo >= w.len() {
                            [0i64; BIN1_OUT]
                        } else {
                            self.p1.apply_i8_serial(&w[lo..hi])
                        }
                    })
                    .collect()
            }
        });

        let mut z = Vec::with_capacity(self.m_blks * BIN1_OUT);
        for grp in group_results {
            for zb in grp {
                z.extend_from_slice(&zb);
            }
        }
        self.p2.apply_i64(&z)
    }

    /// Sample and apply `Bin1Proj2Level` directly on a compact `i16` witness (zero widening to `i64`!).
    pub fn sample_and_apply_resampled_i16(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i16],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>) {
        let (proj, y, _) =
            Self::sample_and_apply_resampled_i16_with_z(tr, label, w, active_len, padded_len, beta);
        (proj, y)
    }

    /// Same as [`Self::sample_and_apply_resampled_i16`], also returning the exact level-1 block
    /// projections `z_blocks[j] = J_1 * w_block_j` (`m_blks` vectors of length `256`) so callers
    /// using deferred sumcheck (e.g. `Peregrine`) never widen `w` or recompute `J_1 * w`!
    pub fn sample_and_apply_resampled_i16_with_z(
        tr: &mut Transcript,
        label: &[u8],
        w: &[i16],
        active_len: usize,
        padded_len: usize,
        beta: u128,
    ) -> (Self, Vec<i64>, Vec<[i64; BIN1_OUT]>) {
        let seed1 = tr.challenge_seed(label);
        let seed2 = tr.challenge_seed(label);
        let w_norm_sq = checked_l2_norm_sq_i16(&w[..active_len.min(w.len())])
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i16: witness norm overflowed u128");
        let max_w_sq = beta
            .checked_mul(beta)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i16: beta^2 overflowed u128");
        let two_max_w_sq = max_w_sq
            .checked_mul(2)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i16: 2*beta^2 overflowed u128");
        assert!(
            w_norm_sq <= two_max_w_sq,
            "Bin1Proj2Level::sample_and_apply_resampled_i16: witness ||w||_2^2 ({w_norm_sq}) exceeds 2*beta^2 ({two_max_w_sq}) — check beta / stage1_ell_w!",
        );
        let max_sq = BIN1_2L_NORM_SQ_NUM
            .checked_mul(max_w_sq)
            .expect("Bin1Proj2Level::sample_and_apply_resampled_i16: max_sq overflowed u128");
        for nonce in 0..=BIN1_MAX_NONCE {
            let proj = Self::from_seed_and_nonce(seed1, seed2, nonce, active_len, padded_len);
            let (y, z_blocks) = proj.apply_i16_with_z(w);
            if checked_l2_norm_sq_i64(&y).is_some_and(|s| s <= max_sq) {
                return (proj, y, z_blocks);
            }
        }
        panic!("Bin1Proj2Level i16 resampling failed within BIN1_MAX_NONCE");
    }

    /// Compute `y = J_2 (I_m \otimes J_1) w` directly on compact `i16` witness slices.
    pub fn apply_i16(&self, w: &[i16]) -> Vec<i64> {
        self.apply_i16_with_z(w).0
    }

    /// Compute `y = J_2 (I_m \otimes J_1) w` directly on compact `i16` witness slices,
    /// returning `(y, z_blocks)` where `z_blocks[j] = J_1 w_j`.
    pub fn apply_i16_with_z(&self, w: &[i16]) -> (Vec<i64>, Vec<[i64; BIN1_OUT]>) {
        const B: usize = 8;
        let key = self.p1.stream_key();
        let n_in = self.n_in;
        let n_groups = self.m_blks.div_ceil(B);

        let group_results: Vec<Vec<[i64; BIN1_OUT]>> = par_map_range(n_groups, |gid| {
            let b_start = gid * B;
            let b_cnt = (self.m_blks - b_start).min(B);
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() {
                let mut full_slices: Vec<&[i16]> = Vec::with_capacity(b_cnt);
                let mut partial: Option<&[i16]> = None;
                let mut zero_tail = 0usize;
                for k in 0..b_cnt {
                    let lo = (b_start + k) * n_in;
                    if lo >= w.len() {
                        zero_tail += 1;
                    } else if lo + n_in <= w.len() {
                        full_slices.push(&w[lo..lo + n_in]);
                    } else {
                        partial = Some(&w[lo..w.len()]);
                    }
                }
                let mut out = Vec::with_capacity(b_cnt);
                if !full_slices.is_empty() {
                    let mut full_out = vec![[0i64; BIN1_OUT]; full_slices.len()];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks_i16(
                            &key,
                            0,
                            &full_slices,
                            &mut full_out,
                        );
                    }
                    out.extend(full_out);
                }
                if let Some(p_sl) = partial {
                    let mut p_out = [[0i64; BIN1_OUT]; 1];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks_i16(
                            &key,
                            0,
                            &[p_sl],
                            &mut p_out,
                        );
                    }
                    out.push(p_out[0]);
                }
                for _ in 0..zero_tail {
                    out.push([0i64; BIN1_OUT]);
                }
                return out;
            }
            if b_cnt == B && (b_start + B) * n_in <= w.len() {
                let ptrs: [&[i16]; B] = std::array::from_fn(|k| {
                    let lo = (b_start + k) * n_in;
                    &w[lo..lo + n_in]
                });
                let mut acc = [[0i64; B]; BIN1_OUT];
                let zero = [0i64; B];
                const TILE: usize = 256;
                let mut wds0 = [0u64; TILE];
                let mut wds1 = [0u64; TILE];
                let mut off = 0usize;
                while off < n_in {
                    let cur_len = TILE.min(n_in - off);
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
                            let x = off + j;
                            let vs: [i64; B] = std::array::from_fn(|k| ptrs[k][x] as i64);
                            if vs == zero {
                                continue;
                            }
                            let neg_vs: [i64; B] = std::array::from_fn(|k| -vs[k]);
                            let lut: [[i64; B]; 4] = [zero, vs, neg_vs, zero];
                            let mut wd = wds0[j];
                            for r in r0..r0 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                            let mut wd = wds1[j];
                            for r in r1..r1 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                        }
                    }
                    off += cur_len;
                }
                let mut out = vec![[0i64; BIN1_OUT]; B];
                for r in 0..BIN1_OUT {
                    for k in 0..B {
                        out[k][r] = acc[r][k];
                    }
                }
                out
            } else {
                (0..b_cnt)
                    .map(|k| {
                        let lo = (b_start + k) * n_in;
                        let hi = (lo + n_in).min(w.len());
                        if lo >= w.len() {
                            [0i64; BIN1_OUT]
                        } else {
                            self.p1.apply_i16_serial(&w[lo..hi])
                        }
                    })
                    .collect()
            }
        });

        let mut z_blocks = Vec::with_capacity(self.m_blks);
        let mut z = Vec::with_capacity(self.m_blks * BIN1_OUT);
        for grp in group_results {
            for zb in grp {
                z.extend_from_slice(&zb);
                z_blocks.push(zb);
            }
        }
        let y = self.p2.apply_i64(&z);
        (y, z_blocks)
    }

    /// Compute `y = J_2 (I_m \otimes J_1) w` and return `(y, z_blocks)` where `z_blocks[j] = J_1 w_j`.
    /// Batches `B = 8` blocks per shared AES-256-CTR mask for 8× fewer PRG calls and SIMD vectorization!
    pub fn apply_i64_with_z(&self, w: &[i64]) -> (Vec<i64>, Vec<[i64; BIN1_OUT]>) {
        const B: usize = 8;
        let key = self.p1.stream_key();
        let n_in = self.n_in;
        let n_groups = self.m_blks.div_ceil(B);

        let group_results: Vec<Vec<[i64; BIN1_OUT]>> = par_map_range(n_groups, |gid| {
            let b_start = gid * B;
            let b_cnt = (self.m_blks - b_start).min(B);
            #[cfg(target_arch = "x86_64")]
            if crate::arch::avx512::has_avx512_q64() {
                let mut full_slices: Vec<&[i64]> = Vec::with_capacity(b_cnt);
                let mut partial: Option<&[i64]> = None;
                let mut zero_tail = 0usize;
                for k in 0..b_cnt {
                    let lo = (b_start + k) * n_in;
                    if lo >= w.len() {
                        zero_tail += 1;
                    } else if lo + n_in <= w.len() {
                        full_slices.push(&w[lo..lo + n_in]);
                    } else {
                        partial = Some(&w[lo..w.len()]);
                    }
                }
                let mut out = Vec::with_capacity(b_cnt);
                if !full_slices.is_empty() {
                    let mut full_out = vec![[0i64; BIN1_OUT]; full_slices.len()];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks(
                            &key,
                            0,
                            &full_slices,
                            &mut full_out,
                        );
                    }
                    out.extend(full_out);
                }
                if let Some(p_sl) = partial {
                    let mut p_out = [[0i64; BIN1_OUT]; 1];
                    unsafe {
                        crate::arch::avx512::x86::avx512_bin1_apply_blocks(
                            &key,
                            0,
                            &[p_sl],
                            &mut p_out,
                        );
                    }
                    out.push(p_out[0]);
                }
                for _ in 0..zero_tail {
                    out.push([0i64; BIN1_OUT]);
                }
                return out;
            }
            if b_cnt == B && (b_start + B) * n_in <= w.len() {
                let ptrs: [&[i64]; B] = std::array::from_fn(|k| {
                    let lo = (b_start + k) * n_in;
                    &w[lo..lo + n_in]
                });
                let mut acc = [[0i64; B]; BIN1_OUT];
                let zero = [0i64; B];
                const TILE: usize = 256;
                let mut wds0 = [0u64; TILE];
                let mut wds1 = [0u64; TILE];
                let mut off = 0usize;
                while off < n_in {
                    let cur_len = TILE.min(n_in - off);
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
                            let x = off + j;
                            let vs: [i64; B] = std::array::from_fn(|k| ptrs[k][x]);
                            if vs == zero {
                                continue;
                            }
                            let neg_vs: [i64; B] = std::array::from_fn(|k| -vs[k]);
                            let lut: [[i64; B]; 4] = [zero, vs, neg_vs, zero];
                            let mut wd = wds0[j];
                            for r in r0..r0 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                            let mut wd = wds1[j];
                            for r in r1..r1 + 32 {
                                let add = &lut[(wd & 3) as usize];
                                let dst = &mut acc[r];
                                for k in 0..B {
                                    dst[k] += add[k];
                                }
                                wd >>= 2;
                            }
                        }
                    }
                    off += cur_len;
                }
                let mut out = vec![[0i64; BIN1_OUT]; B];
                for r in 0..BIN1_OUT {
                    for k in 0..B {
                        out[k][r] = acc[r][k];
                    }
                }
                out
            } else {
                (0..b_cnt)
                    .map(|k| {
                        let lo = (b_start + k) * n_in;
                        let hi = (lo + n_in).min(w.len());
                        if lo >= w.len() {
                            [0i64; BIN1_OUT]
                        } else {
                            self.p1.apply_i64_serial(&w[lo..hi])
                        }
                    })
                    .collect()
            }
        });

        let mut z_blocks = Vec::with_capacity(self.m_blks);
        let mut z = Vec::with_capacity(self.m_blks * BIN1_OUT);
        for grp in group_results {
            for zb in grp {
                z.extend_from_slice(&zb);
                z_blocks.push(zb);
            }
        }
        let y = self.p2.apply_i64(&z);
        (y, z_blocks)
    }

    pub fn add_scaled_transpose_into_q64(&self, dst: &mut [Q64Ext], eta: &[Q64Ext], gamma: Q64Ext) {
        let total = self.m_blks * self.n_in;
        assert!(
            dst.len() >= total,
            "Bin1Proj2Level::add_scaled_transpose_into_q64: dst.len() ({}) < m_blks*n_in ({total})",
            dst.len()
        );
        let mut alpha_all = vec![Q64Ext::ZERO; self.m_blks * BIN1_OUT];
        self.p2
            .add_scaled_transpose_into_q64(&mut alpha_all, eta, gamma);
        if self.n_in < 2048 || self.m_blks <= 1 {
            par_for_chunks_mut(&mut dst[..total], self.n_in, |j, blk_dst| {
                let alpha_j = &alpha_all[j * BIN1_OUT..(j + 1) * BIN1_OUT];
                self.p1
                    .add_scaled_transpose_into_q64_serial(blk_dst, alpha_j, Q64Ext::ONE);
            });
            return;
        }
        // Precompute `p1`'s `8 × n_in` AES-256-CTR words ONCE across all `m_blks` blocks (eliminates
        // `m_blks - 1` redundant passes of mask expansion!) and reuse one 512 KiB LUT buffer
        // per worker thread (eliminates `m_blks` × 512 KiB heap allocation churn!).
        let wds_p1 = self.p1.precompute_wds(self.n_in);
        let nt = num_threads().min(self.m_blks).max(1);
        let blks_per_t = self.m_blks.div_ceil(nt);
        let n_in = self.n_in;
        const TILE: usize = 256;

        let process_group = |j_base: usize, dst_grp: &mut [Q64Ext]| {
            let n_loc = dst_grp.len() / n_in;
            let mut luts = vec![[[0i64; 4]; 256]; 64];
            let mut acc = [[0i64; 4]; TILE];
            for dj in 0..n_loc {
                let j = j_base + dj;
                let alpha_j = &alpha_all[j * BIN1_OUT..(j + 1) * BIN1_OUT];
                let eta_t = Bin1Proj256::split_q64_eta_limbs(alpha_j, Q64Ext::ONE);
                Bin1Proj256::fill_eta_byte_luts(&eta_t, &mut luts);
                let blk_dst = &mut dst_grp[dj * n_in..(dj + 1) * n_in];
                let mut off = 0usize;
                while off < n_in {
                    let len = TILE.min(n_in - off);
                    let wd_slices: [&[u64]; 8] =
                        std::array::from_fn(|wi| &wds_p1[wi][off..off + len]);
                    Bin1Proj256::eval_block_dots_l1_from_wds(&wd_slices, &luts, &mut acc);
                    for x in 0..len {
                        blk_dst[off + x] =
                            blk_dst[off + x].add(Bin1Proj256::recombine_q64_from_limbs(acc[x]));
                    }
                    off += len;
                }
            }
        };

        if nt > 1 {
            par_scope(|s| {
                for (tid, grp_dst) in dst[..total].chunks_mut(blks_per_t * n_in).enumerate() {
                    let j_base = tid * blks_per_t;
                    let wds_ref = &wds_p1;
                    let alpha_ref = &alpha_all;
                    s.spawn(move || {
                        let n_loc = grp_dst.len() / n_in;
                        let mut luts = vec![[[0i64; 4]; 256]; 64];
                        let mut acc = [[0i64; 4]; TILE];
                        for dj in 0..n_loc {
                            let j = j_base + dj;
                            let alpha_j = &alpha_ref[j * BIN1_OUT..(j + 1) * BIN1_OUT];
                            let eta_t = Bin1Proj256::split_q64_eta_limbs(alpha_j, Q64Ext::ONE);
                            Bin1Proj256::fill_eta_byte_luts(&eta_t, &mut luts);
                            let blk_dst = &mut grp_dst[dj * n_in..(dj + 1) * n_in];
                            let mut off = 0usize;
                            while off < n_in {
                                let len = TILE.min(n_in - off);
                                let wd_slices: [&[u64]; 8] =
                                    std::array::from_fn(|wi| &wds_ref[wi][off..off + len]);
                                Bin1Proj256::eval_block_dots_l1_from_wds(
                                    &wd_slices, &luts, &mut acc,
                                );
                                for x in 0..len {
                                    blk_dst[off + x] = blk_dst[off + x]
                                        .add(Bin1Proj256::recombine_q64_from_limbs(acc[x]));
                                }
                                off += len;
                            }
                        }
                    });
                }
            });
        } else {
            process_group(0, &mut dst[..total]);
        }
    }

    pub fn eval_transpose_at_q64(&self, eta: &[Q64Ext], r: &[Q64Ext]) -> Q64Ext {
        self.eval_transpose_at_q64_offset(eta, r, 0)
    }

    /// Evaluate `(Pi^(2)^T eta)~(r)` when the projected slice starts at block offset `blk_off`
    /// (`scalar_offset = blk_off * n_in`) inside the `2^{r.len()}` ambient hypercube.
    pub fn eval_transpose_at_q64_offset(
        &self,
        eta: &[Q64Ext],
        r: &[Q64Ext],
        blk_off: usize,
    ) -> Q64Ext {
        let r_in = &r[..self.log_n_in];
        let r_blk = &r[self.log_n_in..];
        let eq_blk = build_eq_table_q64_lsb(r_blk);
        let alpha_folded = self
            .p2
            .fold_blocks_transpose_q64(eta, &eq_blk[blk_off..blk_off + self.m_blks]);
        self.p1.eval_transpose_at_q64(&alpha_folded, r_in)
    }

    /// Evaluate the `K`-block weighted combination
    /// `sum_{q=0..K-1} weights[q] * (Pi^(2)^T eta)~(r_lsb || bits(q))`
    /// in a SINGLE pass over `p2` and `p1` (`K`× faster than `K` separate calls!).
    pub fn eval_transpose_weighted_k_blocks_q64(
        &self,
        eta: &[Q64Ext],
        r_lsb: &[Q64Ext],
        weights: &[Q64Ext],
    ) -> Q64Ext {
        let k = weights.len();
        if k == 0 {
            return Q64Ext::ZERO;
        }
        if self.log_n_in <= r_lsb.len() {
            let q_blks = 1usize << (r_lsb.len() - self.log_n_in);
            if self.m_blks == k * q_blks {
                let r_in = &r_lsb[..self.log_n_in];
                let eq_sub = build_eq_table_q64_lsb(&r_lsb[self.log_n_in..]);
                let mut eq_weighted = vec![Q64Ext::ZERO; self.m_blks];
                for q in 0..k {
                    let wq = weights[q];
                    let base = q * q_blks;
                    for j_sub in 0..q_blks {
                        eq_weighted[base + j_sub] = wq.mul(eq_sub[j_sub]);
                    }
                }
                let alpha_folded = self.p2.fold_blocks_transpose_q64(eta, &eq_weighted);
                return self.p1.eval_transpose_at_q64(&alpha_folded, r_in);
            }
        }
        // Fallback for tiny sizes where `m_blks < k` (e.g. `N = 1, 2`).
        let pad_bits = k.next_power_of_two().trailing_zeros() as usize;
        let mut tot = Q64Ext::ZERO;
        for (q, &wq) in weights.iter().enumerate() {
            let mut r_full = Vec::with_capacity(r_lsb.len() + pad_bits);
            r_full.extend_from_slice(r_lsb);
            for b in 0..pad_bits {
                r_full.push(if ((q >> b) & 1) != 0 {
                    Q64Ext::ONE
                } else {
                    Q64Ext::ZERO
                });
            }
            tot = tot.add(wq.mul(self.eval_transpose_at_q64(eta, &r_full)));
        }
        tot
    }

    /// Evaluate the 4-quadrant weighted combination
    /// `sum_{q=0..3} weights[q] * (Pi^(2)^T eta)~(r_lsb || bits(q))`
    /// in a SINGLE pass over `p2` and `p1` (4× faster than 4 separate calls!).
    pub fn eval_transpose_weighted_4quads_q64(
        &self,
        eta: &[Q64Ext],
        r_lsb: &[Q64Ext],
        weights: &[Q64Ext; 4],
    ) -> Q64Ext {
        self.eval_transpose_weighted_k_blocks_q64(eta, r_lsb, weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::q64::Q64_P;
    use crate::transcript::FastPrng;

    #[test]
    fn test_bin1_2level_transpose_precomputed_wds_bit_exact() {
        let seed1 = [0x11u8; 32];
        let seed2 = [0x22u8; 32];
        let active_len = 1usize << 16; // n_in = 4096 (>= 2048), m_blks = 16
        let proj = Bin1Proj2Level::from_seed_and_nonce(seed1, seed2, 0, active_len, active_len);
        assert!(proj.n_in >= 2048 && proj.m_blks >= 2);
        let mut prng = FastPrng::from_seed(&[0x33u8; 32], 7);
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
        let mut got = vec![Q64Ext::ZERO; active_len];
        proj.add_scaled_transpose_into_q64(&mut got, &eta, gamma);

        let mut alpha_all = vec![Q64Ext::ZERO; proj.m_blks * BIN1_OUT];
        proj.p2
            .add_scaled_transpose_into_q64(&mut alpha_all, &eta, gamma);
        let mut exp = vec![Q64Ext::ZERO; active_len];
        for j in 0..proj.m_blks {
            let alpha_j = &alpha_all[j * BIN1_OUT..(j + 1) * BIN1_OUT];
            proj.p1.add_scaled_transpose_into_q64_serial(
                &mut exp[j * proj.n_in..(j + 1) * proj.n_in],
                alpha_j,
                Q64Ext::ONE,
            );
        }
        assert_eq!(got, exp, "Bin1Proj2Level fast transpose mismatch");

        // Also test 5-block weighted transpose & apply_i16_with_z bit-exactness!
        let m_blk_sc = 1usize << 14;
        let active5 = 5 * m_blk_sc;
        let padded5 = 8 * m_blk_sc;
        let proj5 = Bin1Proj2Level::from_seed_and_nonce(seed1, seed2, 0, active5, padded5);
        let w16: Vec<i16> = (0..active5)
            .map(|_| ((prng.next_u64() % 2001) as i16) - 1000)
            .collect();
        let w64: Vec<i64> = w16.iter().map(|&v| v as i64).collect();
        let (y16, z16) = proj5.apply_i16_with_z(&w16);
        let (y64, z64) = proj5.apply_i64_with_z(&w64);
        assert_eq!(y16, y64, "apply_i16_with_z y mismatch");
        assert_eq!(z16, z64, "apply_i16_with_z z_blocks mismatch");

        let r_lsb: Vec<Q64Ext> = (0..14)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let weights5: [Q64Ext; 5] = std::array::from_fn(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        });
        let fast5 = proj5.eval_transpose_weighted_k_blocks_q64(&eta, &r_lsb, &weights5);
        let mut slow5 = Q64Ext::ZERO;
        for q in 0..5 {
            let mut rf = r_lsb.clone();
            for b in 0..3 {
                rf.push(if ((q >> b) & 1) != 0 {
                    Q64Ext::ONE
                } else {
                    Q64Ext::ZERO
                });
            }
            slow5 = slow5.add(weights5[q].mul(proj5.eval_transpose_at_q64(&eta, &rf)));
        }
        assert_eq!(
            fast5, slow5,
            "eval_transpose_weighted_k_blocks_q64(5) mismatch"
        );
    }
}
