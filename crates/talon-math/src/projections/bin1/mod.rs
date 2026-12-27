//! Exact CLT-free 256-row dense $\mathrm{Bin}_1$ Johnson–Lindenstrauss projections
//! (`Bin1CramerChernoff.lean`, `ComposedBin1Modular.lean`) for L1/L2-resident tail stages
//! and compact sublinear 2-level norms:
//! - [`single`]: 1-level 256-row dense $\mathrm{Bin}_1$ (`Bin1Proj256`, $S_{\mathrm{proj}} = 2.50\times$, $q / 1024$ headroom).
//! - [`two_level`]: 2-level composed $\mathrm{Bin}_1^{(2)} = J_2 (I_m \otimes J_1)$ (`Bin1Proj2Level`, $S_{\mathrm{proj}} = 6\times$, $O(\sqrt{256 N})$ verifier).

pub mod single;
pub mod two_level;

pub use single::{Bin1Proj256, Bin1StreamKey};
pub use two_level::Bin1Proj2Level;

use crate::field::q64::{q_neg, q_reduce128};
use crate::ring::r64_q32::Q32Ext4;

#[inline(always)]
pub(crate) fn q_from_i128(v: i128) -> u64 {
    if v >= 0 {
        q_reduce128(v as u128)
    } else {
        q_neg(q_reduce128(v.unsigned_abs()))
    }
}

/// Number of output rows $n_{\mathrm{proj}} = 256$.
pub const BIN1_OUT: usize = 256;
/// Maximum permitted verifier resampling nonce (`0..=127`, 128 trials -> honest failure `< 2^{-220}`).
pub const BIN1_MAX_NONCE: u16 = 127;
/// Verifier-enforced squared norm threshold factor: `||J w||_2^2 <= 136 * beta^2`
/// (`E[||J w||_2^2] = 128 * ||w||_2^2`, >70% single-trial acceptance with nonce resampling!).
pub const BIN1_NORM_SQ_NUM: u128 = 136;
/// Exact CLT-free Cramér–Chernoff extraction slack factor (`2.50x`, compensating for the
/// `BIN1_MAX_NONCE + 1 = 128` union bound: `128 * 2^{-145.05} = 2^{-138.05} << 2^{-128}`).
pub const BIN1_EXTRACTION_FACTOR: f64 = 2.50;
/// 2-level composed $\mathrm{Bin}_1^{(2)}$ squared norm threshold factor (`136 * 136 = 18_496`).
pub const BIN1_2L_NORM_SQ_NUM: u128 = 136 * 136;
/// 2-level composed $\mathrm{Bin}_1^{(2)}$ extraction factor (`6`, with 128-nonce union bound
/// at `t = 22.7`: `136 / 22.7 = 5.991 < 6` and `256 * 2^{-141.93} = 2^{-133.93} << 2^{-128}`).
pub const BIN1_2L_EXTRACTION_FACTOR: u128 = 6;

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
    use crate::field::q64::{Q64Ext, build_eq_table_q64_lsb};
    use crate::projections::kane_nelson::l2_norm_sq_i64;
    use crate::ring::r64_q32::{
        PartialNtt64Q32, Q32Ext8, build_eq_table_q32_lsb, challenge_q32_ext4_vec, q32_from_i64,
    };
    use crate::ring::r64_q36::{R64_D, R64_SLOTS};
    use crate::transcript::{FastPrng, Transcript};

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
        use crate::field::q64::Q64_P;
        use crate::projections::kane_nelson::dot_eta_y;
        use crate::ring::r64_q32::{
            Q32_P, build_eq_table_q32_ext8_lsb, challenge_q32_ext8_vec, q32_add, q32_mul,
        };

        // 1. Test Bin1Proj2Level over Q64Ext
        let mut tr = Transcript::new(b"test_bin1_2l");
        let n = 16384usize;
        let mut prng = FastPrng::from_seed(&[0xB2u8; 32], 3);
        let w: Vec<i64> = (0..n)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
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

        // 1b. Test fused 4-quadrant weighted eval matches 4 separate calls bit-for-bit
        let r_lsb = &r[..12];
        let w4: [Q64Ext; 4] = std::array::from_fn(|_| Q64Ext {
            c0: prng.next_u64() % Q64_P,
            c1: prng.next_u64() % Q64_P,
        });
        let mut ref_4q = Q64Ext::ZERO;
        for q in 0..4 {
            let mut rf = r_lsb.to_vec();
            rf.push(if (q & 1) != 0 {
                Q64Ext::ONE
            } else {
                Q64Ext::ZERO
            });
            rf.push(if (q & 2) != 0 {
                Q64Ext::ONE
            } else {
                Q64Ext::ZERO
            });
            ref_4q = ref_4q.add(w4[q].mul(p2l.eval_transpose_at_q64(&eta, &rf)));
        }
        let fast_4q = p2l.eval_transpose_weighted_4quads_q64(&eta, r_lsb, &w4);
        assert_eq!(fast_4q, ref_4q);

        // 2. Test Bin1Proj256 4-base lifts & K_0 verifier evaluation
        let ntt = PartialNtt64Q32::new();
        let n_sc = 1024usize;
        let n_p = n_sc / R64_D;
        let (proj, y_s) =
            Bin1Proj256::sample_and_apply_resampled(&mut tr, b"j4", &w[..n_sc], n_sc, beta);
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
                    direct_k0 =
                        direct_k0.add(eq_poly[k].mul(eq_slot[s]).mul(betas_k0[b]).mul(slots[s]));
                }
            }
        }
        let fast_k0 = proj.eval_4base_lifts_at_k0(&eta4, &betas_k0, &eq_slot, &eq_poly, &ntt);
        assert_eq!(fast_k0, direct_k0);
    }
}
