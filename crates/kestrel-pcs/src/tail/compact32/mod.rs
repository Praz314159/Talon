//! Hybrid $\KN$-outer / `Theorem A.7` $\mathrm{Bin}_1$-tail 32-bit compact tail (`TailMode::Compact32`).
//!
//! Achieves **`~59–62 KiB` total proofs at $M = 2^{26}$** (`141b cl / 128b PQ`, standard Module-SIS,
//! zero LaBRADOR, zero CLT heuristics, 100% native `u64` arithmetic with zero `u128`!):
//!
//! 1. **Exact 5-bit Limb Bridge (`~110 bytes`):** Slices $\bm \phi = \eq(\bm r_{\mathrm{tail}}) \in \F_{q_{64}^2}^{N_0}$
//!    into $26$ signed $5$-bit limb vectors $\bm \phi_{b,a} \in [-16, 16]^{N_0}$ ($b \in \{0,1\}, a \in \{0..12\}$),
//!    sends exact integer inner products $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$,
//!    checks $\sum_{a=0}^{12} 32^a S_{b,a} \equiv v_{\mathrm{tail}, b} \pmod{q_{64}}$, and proves them
//!    mod $q_{32} = 2^{32} - 527$ with zero integer wraparound by Cauchy–Schwarz ($|S_{b,a}| < 1.30 \times 10^9 < q_{32}/2$).
//! 2. **Compact 2-tier Kestrel stages (`R0: 4096 -> 1664`, `R1: 1664 -> 988`, `R2: 988 -> 800`)**
//!    over $(R_{64}, q_{32}, \F_{q_{32}^4})$ with balanced base-$2^8$ digits (`[-128, 128]`),
//!    deterministic Lyubashevsky–Seiler challenges $C_{64}$ ($\|c\|_{\mathrm{op}} \le 18$), and
//!    exact CLT-free resampled 256-row $\mathrm{Bin}_1$ (`Bin1Proj256`, `Theorem A.7`).
//! 3. **Balanced 4-row `1T-LEAF` (`4 × 200` active polys inside `4 × 256`):** Packs the final
//!    stage's power-of-2 blocks evenly across the 4 rows so columns `200..256` are identically zero
//!    in all 4 rows, serializing only `leaf_active_polys` ($\approx 200$) Golomb–Rice polynomials!

pub mod params;
pub mod protocol;
mod stage;
pub mod tree;
pub mod wire;

pub use params::Compact32TailParams;
pub use protocol::{
    precommit_compact32_tail, prove_compact32_tail, verify_compact32_tail,
    verify_precommit_compact32_tail,
};
pub use wire::{Compact32PreCommit, Compact32TailProof, Compact32WireBreakdown};

/// Base-2^8 digits for 32-bit residues (`4 * 8 = 32` bits, digits in `[-128, 128]`).
pub(crate) const C32_ELL_TH: usize = 4;
pub(crate) const C32_LOG_ELL_TH: usize = 2;
/// Base-2^8 digits for folded witnesses (`2 * 8 = 16` bits, digits in `[-128, 128]`).
pub(crate) const C32_ELL_W: usize = 2;
pub(crate) const C32_LOG_ELL_W: usize = 1;

#[cfg(test)]
mod tests {
    use super::stage::*;
    use super::*;
    use crate::params::KestrelProfile;
    use talon_math::config::num_threads;
    use talon_math::field::q64::Q64_P;
    use talon_math::field::q64::{Q64Ext, build_eq_table_q64_lsb};
    use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj256, dot_eta_y_bin1_q32};
    use talon_math::projections::kane_nelson::absorb_kn_y;
    use talon_math::ring::r64_q32::{
        Q32Ext4, build_eq_table_q32_lsb, challenge_q32_ext4, challenge_q32_ext4_vec,
        verify_deg2_q32,
    };
    use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_LOG_D};
    use talon_math::transcript::{FastPrng, Transcript};
    use talon_math::wire::{ByteReader, ByteWriter};

    #[test]
    fn test_compact32_tail_full_e2e_wire_and_tamper() {
        let seed = [0x32u8; 32];
        let n_scalars = 1usize << 18; // 262,144 = 4096 deg-64 polys (exact M=2^26 stop<=2048 handoff!)
        let params = Compact32TailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "Compact32Tail(Profile160, 262K sc): stages={}, leaf_arity={}, leaf_active={}/{}, k_leaf={}, Core-SVP = {:.1}b cl / {:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_active_polys,
            params.leaf_stride_polys,
            params.leaf_kappa,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..18)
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

        let mut tr_p = Transcript::new(b"test_c32_e2e");
        let (pre, bin1_0) = precommit_compact32_tail(&params, &w0, &mut tr_p);
        let proof = prove_compact32_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Compact32 tail proof (262K sc): {:.2} KiB (u_init={:.1}K, y0={:.2}K, limb={:.2}K, st_u={:.1}K, st_y={:.2}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K)",
            bytes.len() as f64 / 1024.0,
            bd.u_init_bytes as f64 / 1024.0,
            bd.y0_bytes as f64 / 1024.0,
            bd.limb_bridge_bytes as f64 / 1024.0,
            bd.stage_nodes_bytes as f64 / 1024.0,
            bd.stage_kn_bytes as f64 / 1024.0,
            bd.stage_sc_bytes as f64 / 1024.0,
            bd.leaf_nodes_bytes as f64 / 1024.0,
            bd.leaf_zs_bytes as f64 / 1024.0,
            bd.leaf_vec_bytes as f64 / 1024.0,
        );

        let mut br = ByteReader::new(&bytes);
        let dec = Compact32TailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let mut tr_v = Transcript::new(b"test_c32_e2e");
        let bin1_0_v = verify_precommit_compact32_tail(&params, &dec, &mut tr_v).unwrap();
        verify_compact32_tail(&params, &bin1_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();

        // Tamper claim -> must reject
        let mut tr_bad = Transcript::new(b"test_c32_e2e");
        let bin1_bad = verify_precommit_compact32_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(
            verify_compact32_tail(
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
        let mut tr_bad2 = Transcript::new(b"test_c32_e2e");
        let bin1_bad2 = verify_precommit_compact32_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(
            verify_compact32_tail(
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
        let mut tr_bad3 = Transcript::new(b"test_c32_e2e");
        let bin1_bad3 = verify_precommit_compact32_tail(&params, &bad_zh, &mut tr_bad3).unwrap();
        assert!(
            verify_compact32_tail(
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
        bad_lz.leaf_chunk_zs[0][0] = bad_lz.leaf_chunk_zs[0][0].add(Q32Ext4::ONE);
        let mut tr_bad4 = Transcript::new(b"test_c32_e2e");
        let bin1_bad4 = verify_precommit_compact32_tail(&params, &bad_lz, &mut tr_bad4).unwrap();
        assert!(
            verify_compact32_tail(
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
    fn profile_compact32_tail_verify() {
        use std::time::Instant;
        let seed = [0x32u8; 32];
        let n_scalars = 1usize << 18;
        let params = Compact32TailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let mut prng = FastPrng::from_seed(&seed, 77);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..18)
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
        let mut tr_p = Transcript::new(b"prof_c32");
        let (pre, bin1_0) = precommit_compact32_tail(&params, &w0, &mut tr_p);
        let t_op = Instant::now();
        let proof = prove_compact32_tail(&params, pre, &bin1_0, &w0, &r_q64, &mut tr_p);
        let op_ms = t_op.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "=== Compact32 Tail Profile (threads={}, n_scalars={}, open={:.2}ms) ===",
            num_threads(),
            n_scalars,
            op_ms
        );

        // Warmup + timed breakdown
        let mut tr = Transcript::new(b"prof_c32");
        let bin1_0_v = verify_precommit_compact32_tail(&params, &proof, &mut tr).unwrap();
        let t_tot = Instant::now();
        verify_compact32_tail(&params, &bin1_0_v, &r_q64, claim_q64, &proof, &mut tr).unwrap();
        eprintln!(
            "Warmup verify_compact32_tail: {:.2} ms",
            t_tot.elapsed().as_secs_f64() * 1e3
        );

        let mut tr = Transcript::new(b"prof_c32");
        let bin1_0 = verify_precommit_compact32_tail(&params, &proof, &mut tr).unwrap();
        let t0 = Instant::now();
        let total_limbs = 2 * params.limbs_per_coord;
        absorb_kn_y(b"c32_limbs", &proof.limb_dots, &mut tr);
        let rhos = challenge_q32_ext4_vec(&mut tr, b"c32_rhos", total_limbs);
        let eta_0 = challenge_q32_ext4_vec(&mut tr, b"c32_eta0", BIN1_OUT);
        let gamma_0 = challenge_q32_ext4(&mut tr, b"c32_gam0");
        let mut rhs0 = Q32Ext4::ZERO;
        for k in 0..total_limbs {
            rhs0 = rhs0.add(rhos[k].scale_i64(proof.limb_dots[k]));
        }
        rhs0 = rhs0.add(gamma_0.mul(dot_eta_y_bin1_q32(&eta_0, &proof.y_0)));
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let (mut cur_r, mut cur_claim, _final_b0) =
            verify_deg2_q32(rhs0, mu0, &proof.limb_sc, &mut tr, b"c32_limb_sc").unwrap();
        let t_l0 = Instant::now();
        let _v_limb = eval_limb_linear_at(
            &r_q64,
            &rhos,
            &cur_r,
            params.limb_bits,
            params.limbs_per_coord,
        );
        let limb_ms = t_l0.elapsed().as_secs_f64() * 1e3;
        let t_b0 = Instant::now();
        let _v_b0 = bin1_0.eval_transpose_at_q32(&eta_0, &cur_r);
        let b0_ms = t_b0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  Stage LIMB: limb_eval={:.2}ms, bin1_0_eval(n={})={:.2}ms",
            limb_ms, bin1_0.active_len, b0_ms
        );

        let mut cur_u = proof.u_init.clone();
        for (idx, (st, st_proof)) in params.stages.iter().zip(proof.stages.iter()).enumerate() {
            st_proof.u_z.absorb_into(b"c32_uz", &mut tr);
            let cs = Challenge64::sample_vec(&mut tr, b"c32_fold_c", st.r_active.saturating_sub(1));
            if let Some(h) = st_proof.u_next_hash {
                tr.absorb_bytes(b"c32_u_next_hash", &h);
            } else {
                st_proof.u_next.absorb_into(b"c32_u_next", &mut tr);
            }
            let bin1_len = if idx + 1 < params.stages.len() {
                st.active_polys * R64_D
            } else {
                st.out_polys * R64_D
            };
            let seed_n = tr.challenge_seed(b"c32_bn");
            let bin1_next = Bin1Proj256::from_seed_and_nonce(seed_n, st_proof.y_nonce, bin1_len);
            tr.absorb_bytes(b"c32_nn", &st_proof.y_nonce.to_le_bytes());
            absorb_kn_y(b"c32_yn", &st_proof.y_next, &mut tr);
            let seed_w = tr.challenge_seed(b"c32_bw");
            let bin1_w =
                Bin1Proj256::from_seed_and_nonce(seed_w, st_proof.y_w_nonce, st.n_i * R64_D);
            tr.absorb_bytes(b"c32_nw", &st_proof.y_w_nonce.to_le_bytes());
            absorb_kn_y(b"c32_yw", &st_proof.y_w, &mut tr);
            let eta_next = challenge_q32_ext4_vec(&mut tr, b"c32_eta_n", BIN1_OUT);
            let eta_w = challenge_q32_ext4_vec(&mut tr, b"c32_eta_w", BIN1_OUT);
            let alpha_b = challenge_q32_ext4_vec(&mut tr, b"c32_ab", st.k2 * R64_D);
            let alpha_bz = challenge_q32_ext4_vec(&mut tr, b"c32_abz", st.k_z * R64_D);
            let alpha_a = challenge_q32_ext4_vec(&mut tr, b"c32_aa", st.k1 * R64_D);
            let alpha_z = challenge_q32_ext4_vec(&mut tr, b"c32_az", R64_D);
            let gamma = challenge_q32_ext4(&mut tr, b"c32_gam");
            let g2 = gamma.mul(gamma);
            let g3 = g2.mul(gamma);
            let g4 = g3.mul(gamma);
            let g5 = g4.mul(gamma);
            let g6 = g5.mul(gamma);
            let rhs = cur_u
                .dot_q32_ext4(&alpha_b)
                .add(g3.mul(cur_claim))
                .add(g4.mul(dot_eta_y_bin1_q32(&eta_next, &st_proof.y_next)))
                .add(g5.mul(st_proof.u_z.dot_q32_ext4(&alpha_bz)))
                .add(g6.mul(dot_eta_y_bin1_q32(&eta_w, &st_proof.y_w)));
            let mu_next = (st.out_polys * R64_D).trailing_zeros() as usize;
            let (r_next, final_a, _final_b) =
                verify_deg2_q32(rhs, mu_next, &st_proof.bridge_sc, &mut tr, b"c32_sc").unwrap();

            let r_next_coef = &r_next[..R64_LOG_D];
            let r_next_poly = &r_next[R64_LOG_D..];
            let eq_next_coef_v = build_eq_table_q32_lsb(r_next_coef);
            let eq_next_coef: [Q32Ext4; R64_D] = std::array::from_fn(|i| eq_next_coef_v[i]);
            let t_bt = Instant::now();
            let b_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .t_blocks
                .iter()
                .enumerate()
                .map(|(blk_idx, &(_, _, blk))| {
                    (
                        st.t_tree_offsets[blk_idx],
                        blk.size,
                        block_prefix_eq_q32(blk, r_next_poly),
                    )
                })
                .collect();
            let _ = st.b_tree.eval_transpose_blocks_q32(
                &alpha_b,
                &eq_next_coef,
                r_next_poly,
                &b_blocks,
            );
            let bt_ms = t_bt.elapsed().as_secs_f64() * 1e3;

            let t_at = Instant::now();
            let a_blocks: Vec<(usize, usize, Q32Ext4)> = st
                .w_blocks
                .iter()
                .map(|wb| {
                    (
                        wb.col_start,
                        wb.col_len,
                        block_prefix_eq_q32(wb.blk, r_next_poly),
                    )
                })
                .collect();
            let _ = st.a_tree.eval_transpose_blocks_q32(
                &alpha_a,
                &eq_next_coef,
                &r_next_poly[C32_LOG_ELL_W..],
                &a_blocks,
            );
            let at_ms = t_at.elapsed().as_secs_f64() * 1e3;

            let t_bn = Instant::now();
            let _ = bin1_next.eval_transpose_at_q32(&eta_next, &r_next);
            let bn_ms = t_bn.elapsed().as_secs_f64() * 1e3;

            let t_br = Instant::now();
            let _ = eval_c32_bridge_linear_at(
                st, &cs, &cur_r, &r_next, &alpha_b, &alpha_bz, &alpha_a, &alpha_z, &bin1_next,
                &eta_next, &bin1_w, &eta_w, gamma,
            );
            let br_ms = t_br.elapsed().as_secs_f64() * 1e3;
            eprintln!(
                "  Stage R{idx}: total_bridge={br_ms:.2}ms | b_tree({} blks, k2={})={bt_ms:.2}ms, a_tree({} blks, k1={})={at_ms:.2}ms, bin1(n={})={bn_ms:.2}ms",
                st.t_blocks.len(),
                st.k2,
                st.w_blocks.len(),
                st.k1,
                bin1_len
            );
            cur_u = st_proof.u_next.clone();
            cur_r = r_next;
            cur_claim = final_a;
        }

        let t_lf = Instant::now();
        let _ = params.leaf_mat.commit_i64(&proof.leaf);
        let lf_cm_ms = t_lf.elapsed().as_secs_f64() * 1e3;
        let t_lz = Instant::now();
        let log_sub = params.leaf_stride_polys.trailing_zeros() as usize;
        let _ = compute_stage_zs_q32(
            &proof.leaf,
            params.leaf_stride_polys,
            1,
            &cur_r[R64_LOG_D..R64_LOG_D + log_sub],
        );
        let lf_z_ms = t_lz.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "  Leaf: commit={lf_cm_ms:.2}ms, zs={lf_z_ms:.2}ms | total_measured={:.2}ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }
}
