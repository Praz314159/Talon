//! Ultra-compact 100% Kestrel-native tail (`TailMode::Tucked`):
//! Pulls all four pure-engineering Module-SIS levers on top of our single 32-bit Crandall prime
//! $q_{32} = 2^{32} - 527 \equiv 17 \pmod{32}$ (`Q32_P`, zero second small prime, 100% deterministic
//! Lyubashevsky–Seiler invertibility $5.66 > 4$, exact CLT-free Theorem A.7 $\mathrm{Bin}_1$):
//!
//! 1. **8-Slot Ring-CRT Sumcheck over $\K_0 = \F_{q_{32}}[Y]/(Y^8 - \omega_{16})$:**
//!    Exploits the explicit ring isomorphism $\Psi: R_{64} \xrightarrow{\sim} \K_0^8$ so every row
//!    evaluation $Z_j$ collapses from 4 extension-field polynomials down to **1 single base-ring
//!    polynomial** (`4×` smaller `z_hat` and `leaf_chunk_zs` = `~1.0 KiB`).
//! 2. **Arbitrary-Integer Tail Geometry + Flat Ajtai (`Q32TruncatedTreeAjtai`):**
//!    Eliminates power-of-2 padding waste on the constant-size tail (`r_i`, `n_i`, `ar_leaf` are
//!    unconstrained integers; hypercube row stride `n_i.next_power_of_two()` preserves exact
//!    `eq_row * eq_col` factorization with zero witness bloat).
//! 3. **Tight Balanced Base-41 Digits (`b = 41`, `ell_t = 6`, digits in `[-20, 20]`, `rms = 11.8`):**
//!    Covers $[-Q_{32}/2, Q_{32}/2]$ exactly (`41^6 = 4.75e9 > Q32_P`) while shrinking intermediate
//!    and leaf witness norms by ~`5×` compared to base-256.
//! 4. **Tight Completeness Thresholds (`1.12×` / `1.18×`) + Outer `Bin1Proj2Level` (`256` rows):**
//!    Lands at **`~46–47 KiB` at $M = 2^{26}$ (`141b cl / 128b PQ`)** and **`~50–51 KiB` at P192
//!    (`160b cl / 145b PQ`)** with zero LaBRADOR and zero CLT heuristics.

pub mod params;
pub mod protocol;
mod stage;
pub mod tree;
pub mod wire;

pub use params::UltraTailParams;
pub use protocol::{
    precommit_ultra_tail, prove_ultra_tail, verify_precommit_ultra_tail, verify_ultra_tail,
};
pub use wire::{UltraPreCommit, UltraTailProof, UltraWireBreakdown};

use talon_math::ring::r64_q36::R64_SLOT_DEG;

/// Candidate per-stage balanced decomposition bases `(ell_t, base_t)` covering `[-Q32_P/2, Q32_P/2]`
/// exactly (`base_t^ell_t > Q32_P`): `(4, 257)`, `(5, 85)`, `(6, 41)`, `(7, 25)`.
pub(crate) const ULTRA_MAX_ELL_T: usize = 7;
pub(crate) const ULTRA_BASE_CHOICES: [(usize, i64); 4] = [(4, 257), (5, 85), (6, 41), (7, 25)];
/// Number of independent base-field lifts for 128-bit soundness (`4 * 32 = 128` bits).
pub(crate) const ULTRA_LIFTS: usize = 4;
/// Number of non-constant base-field coefficients per $\K_0$ constant-term lift (`deg(K_0) - 1 = 7`).
pub(crate) const ULTRA_LIFT_HI_LEN: usize = R64_SLOT_DEG - 1;

#[cfg(test)]
mod tests {
    use super::stage::*;
    use super::*;
    use crate::params::KestrelProfile;

    use std::time::Instant;
    use talon_math::field::q64::{Q64_P, Q64Ext, build_eq_table_q64_lsb};
    use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj256};
    use talon_math::projections::kane_nelson::absorb_kn_y;
    use talon_math::ring::r64_q32::{
        Q32Ext8, build_eq_table_q32_ext8_lsb, challenge_q32_ext8, challenge_q32_ext8_vec, q32_add,
        verify_deg2_k0,
    };
    use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_SLOTS};
    use talon_math::transcript::{FastPrng, Transcript};
    use talon_math::wire::{ByteReader, ByteWriter};

    #[test]
    fn test_ultra_tail_full_e2e_wire_and_tamper() {
        let seed = [0x28u8; 32];
        // Test 524,288 scalars = 8,192 deg-64 polys (exact M=2^26 2-stage handoff!)
        let n_scalars = 1usize << 19;
        let params = UltraTailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "UltraTail(Profile160, 524K sc): stages={}, leaf_ar={}, leaf_p={}, k_leaf={}, Core-SVP={:.1}b cl/{:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_polys,
            params.leaf_kappa,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..19)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq_q64 = build_eq_table_q64_lsb(&r_q64);
        let mut claim_q64 = Q64Ext::ZERO;
        for i in 0..n_scalars {
            claim_q64 = claim_q64.add(eq_q64[i].scale_i64(w0[i]));
        }

        let mut tr_p = Transcript::new(b"test_ultra_e2e");
        let (pre, bin1_0) = precommit_ultra_tail(&params, &w0, &mut tr_p);
        let t_op = Instant::now();
        let proof = prove_ultra_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);
        let op_ms = t_op.elapsed().as_secs_f64() * 1e3;

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Ultra tail proof (524K sc): {:.2} KiB (u_init={:.1}K, y0={:.2}K, limb={:.2}K, st_u={:.1}K, st_z={:.1}K, st_y={:.2}K, st_l={:.1}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K) | op={:.1}ms",
            bytes.len() as f64 / 1024.0,
            bd.u_init_bytes as f64 / 1024.0,
            bd.y0_bytes as f64 / 1024.0,
            bd.limb_bridge_bytes as f64 / 1024.0,
            bd.stage_nodes_bytes as f64 / 1024.0,
            bd.stage_zs_bytes as f64 / 1024.0,
            bd.stage_kn_bytes as f64 / 1024.0,
            bd.stage_lifts_bytes as f64 / 1024.0,
            bd.stage_sc_bytes as f64 / 1024.0,
            bd.leaf_nodes_bytes as f64 / 1024.0,
            bd.leaf_zs_bytes as f64 / 1024.0,
            bd.leaf_vec_bytes as f64 / 1024.0,
            op_ms,
        );

        let mut br = ByteReader::new(&bytes);
        let dec = UltraTailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let mut tr_v = Transcript::new(b"test_ultra_e2e");
        let bin1_0_v = verify_precommit_ultra_tail(&params, &dec, &mut tr_v).unwrap();
        let t_v = Instant::now();
        verify_ultra_tail(&params, &bin1_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();
        eprintln!(
            "Ultra tail verify: {:.2} ms",
            t_v.elapsed().as_secs_f64() * 1e3
        );

        // Tamper claim -> must reject
        let mut tr_bad = Transcript::new(b"test_ultra_e2e");
        let bin1_bad = verify_precommit_ultra_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(
            verify_ultra_tail(
                &params,
                &bin1_bad,
                &r_q64,
                claim_q64.add(Q64Ext::ONE),
                &dec,
                &mut tr_bad
            )
            .is_err()
        );

        // Tamper leaf -> must reject
        let mut bad_proof = dec.clone();
        bad_proof.leaf[0] ^= 1;
        let mut tr_bad2 = Transcript::new(b"test_ultra_e2e");
        let bin1_bad2 = verify_precommit_ultra_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(
            verify_ultra_tail(
                &params,
                &bin1_bad2,
                &r_q64,
                claim_q64,
                &bad_proof,
                &mut tr_bad2
            )
            .is_err()
        );

        // Tamper leaf_z_hash -> must reject
        let mut bad_zh = dec.clone();
        bad_zh.leaf_z_hash[0] ^= 1;
        let mut tr_bad3 = Transcript::new(b"test_ultra_e2e");
        let bin1_bad3 = verify_precommit_ultra_tail(&params, &bad_zh, &mut tr_bad3).unwrap();
        assert!(
            verify_ultra_tail(
                &params,
                &bin1_bad3,
                &r_q64,
                claim_q64,
                &bad_zh,
                &mut tr_bad3
            )
            .is_err()
        );

        // Tamper leaf_chunk_zs[0] -> must reject
        let mut bad_lz = dec.clone();
        bad_lz.leaf_chunk_zs[0][0] = q32_add(bad_lz.leaf_chunk_zs[0][0], 1);
        let mut tr_bad4 = Transcript::new(b"test_ultra_e2e");
        let bin1_bad4 = verify_precommit_ultra_tail(&params, &bad_lz, &mut tr_bad4).unwrap();
        assert!(
            verify_ultra_tail(
                &params,
                &bin1_bad4,
                &r_q64,
                claim_q64,
                &bad_lz,
                &mut tr_bad4
            )
            .is_err()
        );
    }

    #[test]
    #[ignore]
    fn profile_ultra_tail_verify() {
        let seed = [0x42u8; 32];
        let n_scalars = 524_288usize;
        let mu = 19usize;
        let params = UltraTailParams::setup(&seed, n_scalars, KestrelProfile::Profile160, 74.0);
        let mut prng = FastPrng::from_seed(&seed, 999);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 256) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq64 = build_eq_table_q64_lsb(&r_q64);
        let mut claim_q64 = Q64Ext::ZERO;
        for i in 0..n_scalars {
            claim_q64 = claim_q64.add(eq64[i].scale_i64(w0[i]));
        }
        let mut tr_p = Transcript::new(b"prof_ultra");
        let (pre, bin1_0) = precommit_ultra_tail(&params, &w0, &mut tr_p);
        let proof = prove_ultra_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);

        // Warmup
        let mut tr = Transcript::new(b"prof_ultra");
        let b0 = verify_precommit_ultra_tail(&params, &proof, &mut tr).unwrap();
        verify_ultra_tail(&params, &b0, &r_q64, claim_q64, &proof, &mut tr).unwrap();

        // Detailed timing
        let mut tr = Transcript::new(b"prof_ultra");
        let t0 = Instant::now();
        let bin1_0 = verify_precommit_ultra_tail(&params, &proof, &mut tr).unwrap();
        let pre_ms = t0.elapsed().as_secs_f64() * 1e3;

        let ntt = &params.ntt;
        let total_limbs = 2 * params.limbs_per_coord;
        absorb_kn_y(b"u32_limbs", &proof.limb_dots, &mut tr);
        let rho4 = challenge_base_u32_matrix(&mut tr, b"u32_rho4", total_limbs);
        let eta4_vec = challenge_base_u32_matrix(&mut tr, b"u32_eta4_0", BIN1_OUT);
        let eta4_0: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
            std::array::from_fn(|b| std::array::from_fn(|i| eta4_vec[b][i]));
        absorb_lifts_hi(b"u32_pl0", &proof.limb_lifts_hi, &mut tr);
        let betas0_v = challenge_q32_ext8_vec(&mut tr, b"u32_bet0", ULTRA_LIFTS);
        let betas0: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas0_v[b]);
        let mut rhs0 = Q32Ext8::ZERO;
        for b in 0..ULTRA_LIFTS {
            let ct = q32_add(
                dot_u32_i64_mod_q32(&rho4[b], &proof.limb_dots),
                dot_u32_i64_mod_q32(&eta4_0[b], &proof.y_0),
            );
            let mut p_c = [0u32; R64_SLOT_DEG];
            p_c[0] = ct;
            p_c[1..R64_SLOT_DEG].copy_from_slice(&proof.limb_lifts_hi[b]);
            rhs0 = rhs0.add(betas0[b].mul(Q32Ext8 { c: p_c }));
        }
        let st0 = &params.stages[0];
        let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
        let t_lsc = Instant::now();
        let (mut cur_r, _cur_claim, _) =
            verify_deg2_k0(rhs0, mu0, &proof.limb_sc, &mut tr, b"u32_lsc").unwrap();
        let lsc_ms = t_lsc.elapsed().as_secs_f64() * 1e3;

        let t_eq0 = Instant::now();
        let eq_slot0_v = build_eq_table_q32_ext8_lsb(&cur_r[..3]);
        let eq_slot0: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot0_v[s]);
        let eq_act0 =
            build_eq_active_k0(&cur_r[3..], st0.n_i, st0.in_n_stride, params.in_polys_r64);
        let eq0_ms = t_eq0.elapsed().as_secs_f64() * 1e3;

        let t_fused = Instant::now();
        let _vf = eval_limb_and_bin1_4base_lifts_at_k0(
            &r_q64,
            &rho4,
            &bin1_0,
            &eta4_0,
            &betas0,
            &eq_slot0,
            &eq_act0,
            params.limb_bits,
            params.limbs_per_coord,
            ntt,
        );
        let fused_ms = t_fused.elapsed().as_secs_f64() * 1e3;

        eprintln!(
            "pre={pre_ms:.2}ms lsc={lsc_ms:.2}ms eq0={eq0_ms:.2}ms fused(limb+bin1_0)={fused_ms:.2}ms"
        );

        let mut cur_u = proof.u_init.clone();
        for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
            absorb_r64_polys(b"u32_zs", &st_proof.zs, &mut tr);
            let cs = Challenge64::sample_vec(&mut tr, b"u32_fc", st.r_i.saturating_sub(1));
            let mut z_folded = st_proof.zs[0];
            for row in 1..st.r_i {
                talon_math::ring::r64_q32::challenge64_mac_q32(
                    &cs[row - 1],
                    &mut z_folded,
                    &st_proof.zs[row],
                );
            }
            let z_folded_slots = ntt.r64_to_k0_slots(&z_folded);
            if let Some(h) = st_proof.u_next_hash {
                tr.absorb_bytes(b"u32_un_hash", &h);
            } else {
                st_proof.u_next.absorb_into(b"u32_un", &mut tr);
            }
            let bin1_len = st.active_next * R64_D;
            let seed_n = tr.challenge_seed(b"u32_bn");
            let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
            tr.absorb_bytes(b"u32_nn", &st_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"u32_yn", &st_proof.y_next, &mut tr);
            let eta4_w: [[u32; BIN1_OUT]; ULTRA_LIFTS] = if st.ell_w > 1 {
                let seed_w = tr.challenge_seed(b"u32_bw");
                let _bin1_w =
                    Bin1Proj256::from_seed_and_nonce(seed_w, st_proof.y_w_nonce, st.n_i * R64_D);
                tr.absorb_bytes(b"u32_nw", &st_proof.y_w_nonce.to_le_bytes());
                absorb_kn_y(b"u32_yw", &st_proof.y_w, &mut tr);
                let eta4_wv = challenge_base_u32_matrix(&mut tr, b"u32_eta4_w", BIN1_OUT);
                std::array::from_fn(|b| std::array::from_fn(|i| eta4_wv[b][i]))
            } else {
                [[0u32; BIN1_OUT]; ULTRA_LIFTS]
            };
            let eta4_v = challenge_base_u32_matrix(&mut tr, b"u32_eta4_n", BIN1_OUT);
            let eta4_next: [[u32; BIN1_OUT]; ULTRA_LIFTS] =
                std::array::from_fn(|b| std::array::from_fn(|i| eta4_v[b][i]));
            absorb_lifts_hi(b"u32_pln", &st_proof.lifts_hi, &mut tr);
            let betas_v = challenge_q32_ext8_vec(&mut tr, b"u32_betn", ULTRA_LIFTS);
            let betas_next: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| betas_v[b]);
            let alpha_b = challenge_k0_polys(&mut tr, b"u32_ab", st.k2);
            let alpha_a = challenge_k0_polys(&mut tr, b"u32_aa", st.k1);
            let alpha_z = challenge_k0_polys(&mut tr, b"u32_az", 1)[0];
            let gamma = challenge_q32_ext8(&mut tr, b"u32_gam");
            let g2 = gamma.mul(gamma);
            let g3 = g2.mul(gamma);
            let mut rhs = Q32Ext8::ZERO;
            for row in 0..st.k2 {
                let u_slots = ntt.r64_to_k0_slots(&cur_u.polys[row]);
                for s in 0..R64_SLOTS {
                    rhs = rhs.add(alpha_b[row][s].mul(u_slots[s]));
                }
            }
            let mut z_rhs = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                z_rhs = z_rhs.add(alpha_z[s].mul(z_folded_slots[s]));
            }
            rhs = rhs.add(g2.mul(z_rhs));
            let mut lift_sum = Q32Ext8::ZERO;
            for b in 0..ULTRA_LIFTS {
                let ct_n = dot_u32_i64_mod_q32(&eta4_next[b], &st_proof.y_next);
                let ct = if st.ell_w > 1 {
                    q32_add(ct_n, dot_u32_i64_mod_q32(&eta4_w[b], &st_proof.y_w))
                } else {
                    ct_n
                };
                let mut p_c = [0u32; R64_SLOT_DEG];
                p_c[0] = ct;
                p_c[1..R64_SLOT_DEG].copy_from_slice(&st_proof.lifts_hi[b]);
                lift_sum = lift_sum.add(betas_next[b].mul(Q32Ext8 { c: p_c }));
            }
            rhs = rhs.add(g3.mul(lift_sum));
            let mu_next = 3 + ((st.next_r_stride * st.next_n_stride).trailing_zeros() as usize);
            let (r_next, final_a, _) =
                verify_deg2_k0(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"u32_sc").unwrap();

            let eq_slot_v = build_eq_table_q32_ext8_lsb(&r_next[..3]);
            let eq_slot: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot_v[s]);
            let eq_active =
                build_eq_active_k0(&r_next[3..], st.next_n, st.next_n_stride, st.active_next);

            let tb = Instant::now();
            let _ = st.b_mat.eval_transpose_weights_k0(
                &alpha_b,
                &eq_slot,
                &eq_active[st.t_off..st.t_off + st.t_polys],
            );
            let b_ms = tb.elapsed().as_secs_f64() * 1e3;

            let ta = Instant::now();
            let w_eq: Vec<Q32Ext8> = if st.ell_w > 1 {
                (0..st.n_i)
                    .map(|j| eq_active[2 * j].add(eq_active[2 * j + 1].scale(st.b_w as u32)))
                    .collect()
            } else {
                eq_active[..st.n_i].to_vec()
            };
            let _ = st
                .a_mat
                .eval_transpose_weights_k0(&alpha_a, &eq_slot, &w_eq);
            let a_ms = ta.elapsed().as_secs_f64() * 1e3;

            let tbn = Instant::now();
            let _ = bin1_next.eval_4base_lifts_at_k0(
                &eta4_next,
                &betas_next,
                &eq_slot,
                &eq_active,
                ntt,
            );
            let bn_ms = tbn.elapsed().as_secs_f64() * 1e3;

            eprintln!(
                "stage {idx} (r={} n={} t_p={} act_next={}): b_mat={b_ms:.2}ms a_mat={a_ms:.2}ms bin1={bn_ms:.2}ms",
                st.r_i, st.n_i, st.t_polys, st.active_next
            );
            cur_u = st_proof.u_next.clone();
            let _ = (cur_r, final_a);
            cur_r = r_next;
        }
        let t_lf = Instant::now();
        let _ = params.leaf_a.commit_i64(&proof.leaf);
        eprintln!("leaf_commit={:.2}ms", t_lf.elapsed().as_secs_f64() * 1e3);
    }
}
