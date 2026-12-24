//! Pure-$\KN(32, 32)$ small-modulus ($q_{36} = 2^{36} - 303$) compact tail for $\Kestrel$.
//!
//! Replaces Kestrel's bulky 64-bit 1-tier tail (`~55 KiB`) with a pure-Kestrel, zero-LaBRADOR,
//! zero-resampling, 100% Lean-verified $\KN(32, 32)$ tail over $R_{64} = \Z_{q_{36}}[X]/(X^{64}+1)$:
//!
//! 1. **Exact Limb Bridge (`~80 bytes`):** Slices the incoming 64-bit evaluation vector
//!    $\bm \phi = \eq(\bm r_{\mathrm{tail}}) \in \F_{q_{64}^2}^{N_0}$ into $16$ signed $8$-bit
//!    limb vectors $\bm \phi_{b,a} \in [-128, 128]^{N_0}$, sends the exact integer inner products
//!    $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$, checks
//!    $\sum_{a=0}^7 2^{8a} S_{b,a} \equiv v_{\mathrm{tail}, b} \pmod{q_{64}}$, and proves them
//!    mod $q_{36}$ (with zero integer wraparound by Cauchy–Schwarz: $|S_{b,a}| < 2^{33} < q_{36}/2$).
//! 2. **Two compact 2-tier Kestrel stages (`R0: 2048 -> 1184`, `R1: 1184 -> 932`)** over
//!    $(R_{64}, q_{36}, \F_{q_{36}^4})$ using Tree-Ajtai, deterministic Lyubashevsky–Seiler
//!    challenges $C_{64}$ ($\|c\|_{\mathrm{op}} \le 18$), and 1-shot $\KN(32, 32)$ (`Kn32x32`).
//! 3. **Final 1-tier Tree-Ajtai leaf (`1T-LEAF: 1024 -> 256` polys)** sending 3 chunk nodes
//!    (4th derived from `u_leaf`), 4 evaluation polynomials in $\F_{q_{36}^4}[X]/(X^{64}+1)$, and
//!    a Golomb–Rice-coded folded leaf vector checked directly by the verifier.

pub mod params;
pub mod protocol;
mod stage;
pub mod tree;
pub mod wire;

pub use params::{CompactPolyBlock, CompactTailParams};
pub use protocol::{
    precommit_compact_tail, prove_compact_tail, verify_compact_tail, verify_precommit_compact_tail,
};
pub use wire::{CompactPreCommit, CompactTailProof, CompactTailWireBreakdown};

/// Base-$2^9$ digit count for 36-bit residues (`4 * 9 = 36` bits, digits in `[-256, 256]`).
pub(crate) const CT_ELL_TH: usize = 4;
pub(crate) const CT_LOG_ELL_TH: usize = 2;
/// Base-$2^8$ digit count for folded witnesses (`2 * 8 = 16` bits, digits in `[-128, 128]`).
pub(crate) const CT_ELL_W: usize = 2;
pub(crate) const CT_LOG_ELL_W: usize = 1;

#[cfg(test)]
mod tests {
    use super::stage::*;
    use super::tree::Q36TreeAjtai;
    use super::*;
    use crate::params::KestrelProfile;
    use std::sync::Arc;
    use talon_math::field::q64::Q64_P;
    use talon_math::field::q64::{Q64Ext, build_eq_table_q64_lsb};
    use talon_math::projections::kane_nelson::KN_OUT;
    use talon_math::ring::r64_q36::{
        PartialNtt64Q36, Q36Ext4, R64_D, R64_LOG_D, build_eq_table_q36_lsb, challenge_q36_ext4_vec,
    };
    use talon_math::transcript::{FastPrng, Transcript};
    use talon_math::wire::{ByteReader, ByteWriter};

    #[test]
    fn test_q36_tree_ajtai_transpose_and_mle_exact() {
        let ntt = Arc::new(PartialNtt64Q36::new());
        let seed = [0x42u8; 32];
        let tree = Q36TreeAjtai::setup(ntt, &seed, 7, 6, 128);
        let mut prng = FastPrng::from_seed(&seed, 99);
        let w: Vec<i64> = (0..128 * R64_D)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let u = tree.commit_i64(&w);

        let mut tr = Transcript::new(b"test_tree_q36");
        let alpha = challenge_q36_ext4_vec(&mut tr, b"alpha", 6 * R64_D);
        let lhs = u.dot_q36_ext4(&alpha);
        let bt_alpha = tree.expand_transpose_q36(&alpha);
        let mut rhs = Q36Ext4::ZERO;
        for i in 0..w.len() {
            rhs = rhs.add(bt_alpha[i].scale_i64(w[i]));
        }
        assert_eq!(lhs, rhs);

        // Verify verifier MLE evaluation matches direct eq dot product!
        let r = challenge_q36_ext4_vec(&mut tr, b"r", (128 * R64_D).trailing_zeros() as usize);
        let eq = build_eq_table_q36_lsb(&r);
        let mut direct = Q36Ext4::ZERO;
        for i in 0..bt_alpha.len() {
            direct = direct.add(bt_alpha[i].mul(eq[i]));
        }
        let fast = tree.eval_transpose_at_q36(&alpha, &r);
        assert_eq!(fast, direct);
    }

    #[test]
    fn test_compact_tail_full_e2e_wire_and_tamper() {
        let seed = [0x5Au8; 32];
        let n_scalars = 1usize << 17; // 131,072 = 2048 deg-64 polys (exact M=2^26/2^28 handoff!)
        let params = CompactTailParams::setup(
            &seed,
            n_scalars,
            KestrelProfile::Profile160,
            128.0 / 3.0f64.sqrt(),
        );
        let (pq, cl) = params.core_svp_bits();
        eprintln!(
            "CompactTail(Profile160): stages={}, leaf_arity={}, leaf_polys={}, Core-SVP = {:.1}b cl / {:.1}b PQ",
            params.stages.len(),
            params.leaf_arity,
            params.leaf_polys,
            cl,
            pq
        );
        assert!(cl >= 141.0 && pq >= 128.0);

        let mut prng = FastPrng::from_seed(&seed, 123);
        let w0: Vec<i64> = (0..n_scalars)
            .map(|_| ((prng.next_u64() % 257) as i64) - 128)
            .collect();
        let r_q64: Vec<Q64Ext> = (0..17)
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

        let mut tr_p = Transcript::new(b"test_ct_e2e");
        let t0 = std::time::Instant::now();
        let (pre, kn_0) = precommit_compact_tail(&params, &w0, &mut tr_p);
        let proof = prove_compact_tail(&params, pre, &kn_0, &w0, &r_q64, &mut tr_p);
        let prove_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let bd = proof.wire_breakdown();
        let mut bw = ByteWriter::new();
        proof.write_to(&mut bw);
        let bytes = bw.into_bytes();
        assert_eq!(bytes.len(), bd.total_bytes);

        eprintln!(
            "Compact36 tail proof: {:.2} KiB (u_init={:.1}K, y0={:.1}K, limb={:.2}K, st_u={:.1}K, st_y={:.1}K, st_sc={:.1}K, lf_u={:.1}K, lf_z={:.1}K, lf={:.1}K) | prove={:.1} ms",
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
            prove_ms
        );

        let mut br = ByteReader::new(&bytes);
        let dec = CompactTailProof::read_from(&mut br, &params).unwrap();
        br.finish().unwrap();
        assert_eq!(dec, proof);

        let t1 = std::time::Instant::now();
        let mut tr_v = Transcript::new(b"test_ct_e2e");
        let kn_0_v = verify_precommit_compact_tail(&params, &dec, &mut tr_v).unwrap();
        let tv_pre = t1.elapsed().as_secs_f64() * 1000.0;
        verify_compact_tail(&params, &kn_0_v, &r_q64, claim_q64, &dec, &mut tr_v).unwrap();
        let ver_ms = t1.elapsed().as_secs_f64() * 1000.0;

        // Micro-profile individual verifier hot spots!
        let mut tr_m = Transcript::new(b"micro");
        let rhos = challenge_q36_ext4_vec(&mut tr_m, b"r", 16);
        let r0 = challenge_q36_ext4_vec(&mut tr_m, b"r0", 17);
        let eta = challenge_q36_ext4_vec(&mut tr_m, b"e", KN_OUT);
        let tm0 = std::time::Instant::now();
        let _ = eval_limb_linear_at(&r_q64, &rhos, &r0);
        let t_limb = tm0.elapsed().as_secs_f64() * 1000.0;
        let tm1 = std::time::Instant::now();
        let _ = kn_0_v.eval_transpose_at_q36(&eta, &r0);
        let t_kn = tm1.elapsed().as_secs_f64() * 1000.0;
        let tm2 = std::time::Instant::now();
        let _ = params.leaf_mat.commit_i64(&dec.leaf);
        let t_leaf_cm = tm2.elapsed().as_secs_f64() * 1000.0;
        let tm3 = std::time::Instant::now();
        let st0 = &params.stages[0];
        let alpha_a = challenge_q36_ext4_vec(&mut tr_m, b"aa", st0.k1 * R64_D);
        let r_a = challenge_q36_ext4_vec(
            &mut tr_m,
            b"ra",
            R64_LOG_D + st0.n_i.trailing_zeros() as usize,
        );
        let _ = st0.a_tree.eval_transpose_at_q36(&alpha_a, &r_a);
        let t_atree = tm3.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "Compact36 tail verify: {:.2} ms (pre={:.2}, limb_eval={:.2}, kn0_eval={:.2}, leaf_cm={:.2}, a_tree_eval={:.2})",
            ver_ms, tv_pre, t_limb, t_kn, t_leaf_cm, t_atree
        );

        // Adversarial tamper test: corrupt claim_q64 -> must reject!
        let bad_claim = claim_q64.add(Q64Ext::ONE);
        let mut tr_bad = Transcript::new(b"test_ct_e2e");
        let kn_bad = verify_precommit_compact_tail(&params, &dec, &mut tr_bad).unwrap();
        assert!(
            verify_compact_tail(&params, &kn_bad, &r_q64, bad_claim, &dec, &mut tr_bad).is_err()
        );

        // Adversarial tamper test: corrupt leaf -> must reject!
        let mut bad_proof = dec.clone();
        bad_proof.leaf[0] ^= 1;
        let mut tr_bad2 = Transcript::new(b"test_ct_e2e");
        let kn_bad2 = verify_precommit_compact_tail(&params, &bad_proof, &mut tr_bad2).unwrap();
        assert!(
            verify_compact_tail(
                &params,
                &kn_bad2,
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
        let mut tr_bad3 = Transcript::new(b"test_ct_e2e");
        let kn_bad3 = verify_precommit_compact_tail(&params, &bad_zh, &mut tr_bad3).unwrap();
        assert!(
            verify_compact_tail(&params, &kn_bad3, &r_q64, claim_q64, &bad_zh, &mut tr_bad3)
                .is_err()
        );

        // Tamper leaf_chunk_zs[0] -> must reject
        let mut bad_lz = dec.clone();
        bad_lz.leaf_chunk_zs[0][0] = bad_lz.leaf_chunk_zs[0][0].add(Q36Ext4::ONE);
        let mut tr_bad4 = Transcript::new(b"test_ct_e2e");
        let kn_bad4 = verify_precommit_compact_tail(&params, &bad_lz, &mut tr_bad4).unwrap();
        assert!(
            verify_compact_tail(&params, &kn_bad4, &r_q64, claim_q64, &bad_lz, &mut tr_bad4)
                .is_err()
        );
    }
}
