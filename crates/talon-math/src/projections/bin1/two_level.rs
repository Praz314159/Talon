//! 2-level composed $\mathrm{Bin}_1^{(2)} = J_2 (I_m \otimes J_1)$ projection (`Bin1Proj2Level`).

use crate::config::{par_for_chunks_mut, par_map_range};
use crate::field::q64::{build_eq_table_q64_lsb, Q64Ext, Q64ExtAcc};
use crate::projections::bin1::{Bin1Proj256, BIN1_2L_NORM_SQ_NUM, BIN1_OUT};
use crate::projections::kane_nelson::l2_norm_sq_i64;
use crate::transcript::Transcript;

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

