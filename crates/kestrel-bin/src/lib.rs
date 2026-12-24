//! # `kestrel-bin`
//!
//! **Kestrel-Bin**: $O(\log M)$-RAM streaming post-quantum binary-field lattice polynomial
//! commitment scheme over $\F_{2^{162}}$ and the 14/15-bit cyclotomic superring
//! $S_{648} = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$, unified with Split-Root `kestrel-pcs`.
//!
//! Const-generic over `(KAPPA_S, NP)` with three standard security presets:
//! - [`KestrelBinV2Params`] (`KAPPA_S = 2, NP = 2`, $q_1 \approx 2^{28.34}$): `120b` PQ Core-SVP.
//! - [`KestrelBinR1StrictParams`] (`KAPPA_S = 1, NP = 3`, $q_1 \approx 2^{41.59}$): `101b` PQ strict / `127b` PQ direct.
//! - [`KestrelBinR1FastParams`] (`KAPPA_S = 1, NP = 2`, $q_1 \approx 2^{28.34}$): `100b` PQ direct, `5 GB/s` commit.

#![forbid(unsafe_code)]

pub mod error;
pub mod exact64;
pub mod protocol;
pub mod stage1;
pub mod wire;

pub use error::VerifyError;
pub use protocol::{
    CommitProfile, KestrelBinCommitState, KestrelBinCommitment, KestrelBinLayout, KestrelBinParams,
    KestrelBinProof, OpenProfile,
};
pub use stage1::BinaryWitness;

use talon_math::config::{ProverConfig, with_threads};
use talon_math::field::f2_162::F2_162;

/// Universal worst-case 180–197-bit PQ preset ($\kappa_S = 2$, $3$ primes `[9721, 17497, 19441]`).
pub type KestrelBinV2StrictParams = KestrelBinParams<2, 3>;
/// 115–140-bit PQ preset ($\kappa_S = 2$, $2$ primes `[17497, 19441]`).
pub type KestrelBinV2Params = KestrelBinParams<2, 2>;
/// 100-bit strict Rank-1 preset ($\kappa_S = 1$, $3$ primes `[9721, 17497, 19441]`).
pub type KestrelBinR1StrictParams = KestrelBinParams<1, 3>;
/// 100-bit fast Rank-1 preset ($\kappa_S = 1$, $2$ primes `[17497, 19441]`).
pub type KestrelBinR1FastParams = KestrelBinParams<1, 2>;

/// Commit to a binary witness (`F2Slice` or native zero-pack `PackedS648`).
pub fn commit<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
    cfg: &ProverConfig,
) -> KestrelBinCommitState<KAPPA_S, NP> {
    commit_with_profile(params, witness, cfg).0
}

/// Commit with structured timing breakdown.
pub fn commit_with_profile<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
    cfg: &ProverConfig,
) -> (KestrelBinCommitState<KAPPA_S, NP>, CommitProfile) {
    with_threads(cfg.threads, || protocol::commit_inner(params, witness))
}

/// Open a committed binary witness at multilinear query `r_query` with claimed value `claim`.
pub fn open<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    state: &KestrelBinCommitState<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
    r_query: &[F2_162],
    claim: F2_162,
    cfg: &ProverConfig,
) -> KestrelBinProof<KAPPA_S, NP> {
    open_with_profile(params, state, witness, r_query, claim, cfg).0
}

/// Open with structured timing breakdown.
pub fn open_with_profile<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    state: &KestrelBinCommitState<KAPPA_S, NP>,
    witness: BinaryWitness<'_>,
    r_query: &[F2_162],
    claim: F2_162,
    cfg: &ProverConfig,
) -> (KestrelBinProof<KAPPA_S, NP>, OpenProfile) {
    with_threads(cfg.threads, || {
        protocol::open_inner(params, state, witness, r_query, claim)
    })
}

/// Verify a `KestrelBin` opening proof.
pub fn verify<const KAPPA_S: usize, const NP: usize>(
    params: &KestrelBinParams<KAPPA_S, NP>,
    commitment: &KestrelBinCommitment,
    r_query: &[F2_162],
    claim: F2_162,
    proof: &KestrelBinProof<KAPPA_S, NP>,
    cfg: &ProverConfig,
) -> Result<(), VerifyError> {
    with_threads(cfg.threads, || {
        protocol::verify_inner(params, commitment, r_query, claim, proof)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_pcs::KestrelProfile;
    use talon_math::field::f2_162::eval_mle_f2_162_lsb;
    use talon_math::ring::s648::pack_witness_f2_to_s648;
    use talon_math::transcript::FastPrng;

    fn run_full_preset_test<const KAPPA_S: usize, const NP: usize>() {
        let seed = [0x61u8; 32];
        let params = KestrelBinParams::<KAPPA_S, NP>::setup(12, KestrelProfile::Profile128, &seed);
        let mut prng = FastPrng::from_seed(&seed, 91 + (KAPPA_S * 10 + NP) as u64);
        let w1: Vec<F2_162> = (0..params.layout.n_elems)
            .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
            .collect();
        let r_query: Vec<F2_162> = (0..params.layout.mu_elems)
            .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
            .collect();
        let claim = eval_mle_f2_162_lsb(&w1, &r_query);
        let cfg = ProverConfig::with_threads(2);

        // 1. Standard F2Slice witness + wire roundtrip + verification
        let st = commit(&params, BinaryWitness::F2Slice(&w1), &cfg);
        let proof = open(
            &params,
            &st,
            BinaryWitness::F2Slice(&w1),
            &r_query,
            claim,
            &cfg,
        );
        let cm_bytes = st.commitment.to_bytes();
        let cm_dec = KestrelBinCommitment::from_bytes(&cm_bytes, &params).unwrap();
        assert_eq!(cm_dec, st.commitment);
        let proof_bytes = proof.to_bytes();
        let proof_dec = KestrelBinProof::<KAPPA_S, NP>::from_bytes(&proof_bytes, &params).unwrap();
        verify(&params, &cm_dec, &r_query, claim, &proof_dec, &cfg).unwrap();

        // 2. Native S648-packed witness must match commitment & verify identically
        let w1_pk = pack_witness_f2_to_s648(&w1);
        let st_pk = commit(&params, BinaryWitness::PackedS648(&w1_pk), &cfg);
        assert_eq!(st_pk.commitment, st.commitment);
        let proof_pk = open(
            &params,
            &st_pk,
            BinaryWitness::PackedS648(&w1_pk),
            &r_query,
            claim,
            &cfg,
        );
        verify(&params, &st_pk.commitment, &r_query, claim, &proof_pk, &cfg).unwrap();

        // 3. Forgery & malformed wire checks
        assert!(
            verify(
                &params,
                &cm_dec,
                &r_query,
                claim.add(F2_162::ONE),
                &proof_dec,
                &cfg
            )
            .is_err()
        );
        let mut bad_p = proof_dec.clone();
        bad_p.q_quot[0][0][0] += 1;
        assert!(verify(&params, &cm_dec, &r_query, claim, &bad_p, &cfg).is_err());
        assert!(
            KestrelBinProof::<KAPPA_S, NP>::from_bytes(
                &proof_bytes[..proof_bytes.len() - 1],
                &params
            )
            .is_err()
        );
    }

    #[test]
    fn test_kestrel_bin_all_three_presets_wire_packed_and_forgery() {
        run_full_preset_test::<2, 3>(); // V2Strict (180b+ PQ universal)
        run_full_preset_test::<2, 2>(); // V2 (115b+ PQ)
        run_full_preset_test::<1, 3>(); // R1Strict
        run_full_preset_test::<1, 2>(); // R1Fast

        // Also verify KestrelBin with TailMode::Tucked Stage 2-4 end-to-end (wire + tamper)
        let seed = [0x71u8; 32];
        let p_q64 = KestrelBinParams::<2, 2>::setup(14, KestrelProfile::Profile160, &seed);
        let p_ul = KestrelBinParams::<2, 2>::setup_tucked(14, KestrelProfile::Profile160, &seed);
        let mut prng = FastPrng::from_seed(&seed, 314);
        let w1: Vec<F2_162> = (0..p_ul.layout.n_elems)
            .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
            .collect();
        let r_query: Vec<F2_162> = (0..p_ul.layout.mu_elems)
            .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
            .collect();
        let claim = eval_mle_f2_162_lsb(&w1, &r_query);
        let cfg = ProverConfig::with_threads(4);

        let st_q = commit(&p_q64, BinaryWitness::F2Slice(&w1), &cfg);
        let st_u = commit(&p_ul, BinaryWitness::F2Slice(&w1), &cfg);
        assert_eq!(st_q.commitment, st_u.commitment);
        let pr_q = open(
            &p_q64,
            &st_q,
            BinaryWitness::F2Slice(&w1),
            &r_query,
            claim,
            &cfg,
        );
        let pr_u = open(
            &p_ul,
            &st_u,
            BinaryWitness::F2Slice(&w1),
            &r_query,
            claim,
            &cfg,
        );
        let b_q = pr_q.to_bytes();
        let b_u = pr_u.to_bytes();
        assert!(b_u.len() < b_q.len());
        let dec_u = KestrelBinProof::<2, 2>::from_bytes(&b_u, &p_ul).unwrap();
        verify(&p_ul, &st_u.commitment, &r_query, claim, &dec_u, &cfg).unwrap();
        assert!(
            verify(
                &p_ul,
                &st_u.commitment,
                &r_query,
                claim.add(F2_162::ONE),
                &dec_u,
                &cfg
            )
            .is_err()
        );
    }

    #[test]
    fn test_kestrel_bin_security_audit_regressions() {
        use crate::protocol::{Q_QUOT_MAX, S_LIFT_MAX};
        use talon_math::field::ext_field::mod_inv_const;
        use talon_math::field::q64::Q64_P;
        use talon_math::projections::bin1::BIN1_MAX_NONCE;

        let seed = [0x88u8; 32];

        // HIGH-1: Stage-1 strict extracted Core-SVP security bounds
        let p_strict = KestrelBinV2StrictParams::setup(24, KestrelProfile::Profile160, &seed);
        assert!(p_strict.stage1_extracted_msis_norm() < p_strict.stage1_modulus());
        assert!(
            p_strict.stage1_core_svp_bits().0 >= 180.0,
            "V2Strict must achieve >= 180b PQ Stage-1 Core-SVP, got {:.1}",
            p_strict.stage1_core_svp_bits().0
        );
        let p_v2 = KestrelBinV2Params::setup(24, KestrelProfile::Profile160, &seed);
        assert!(p_v2.stage1_extracted_msis_norm() < p_v2.stage1_modulus());
        assert!(
            p_v2.stage1_core_svp_bits().0 >= 114.0,
            "V2 must achieve >= 114b PQ Stage-1 Core-SVP, got {:.1}",
            p_v2.stage1_core_svp_bits().0
        );

        // Setup small instance with all-zero witness for CRIT-3, CRIT-4, HIGH-2 forgery tests
        let params = KestrelBinV2StrictParams::setup(12, KestrelProfile::Profile128, &seed);
        let mut prng = FastPrng::from_seed(&seed, 2026);
        let w_zero = vec![F2_162::ZERO; params.layout.n_elems];
        let r_query: Vec<F2_162> = (0..params.layout.mu_elems)
            .map(|_| F2_162::from_limbs(prng.next_u64(), prng.next_u64(), prng.next_u64()))
            .collect();
        let cfg = ProverConfig::with_threads(2);
        let st = commit(&params, BinaryWitness::F2Slice(&w_zero), &cfg);
        let proof = open(
            &params,
            &st,
            BinaryWitness::F2Slice(&w_zero),
            &r_query,
            F2_162::ZERO,
            &cfg,
        );
        verify(
            &params,
            &st.commitment,
            &r_query,
            F2_162::ZERO,
            &proof,
            &cfg,
        )
        .unwrap();

        // CRIT-4a: q_quot bound enforcement (direct overflow + mod-Q64 inversion quotient forgery)
        let inv_p = mod_inv_const(17497, Q64_P);
        let centered_inv = if inv_p > Q64_P / 2 {
            (inv_p as i128 - Q64_P as i128) as i64
        } else {
            inv_p as i64
        };
        for &bad_q in &[
            (Q_QUOT_MAX + 1) as i64,
            -((Q_QUOT_MAX + 1) as i64),
            centered_inv,
            i64::MIN,
        ] {
            let mut p = proof.clone();
            p.q_quot[0][0][0] = bad_q;
            assert!(
                matches!(
                    verify(&params, &st.commitment, &r_query, F2_162::ZERO, &p, &cfg),
                    Err(VerifyError::NormBoundExceeded(_))
                ),
                "CRIT-4: q_quot = {bad_q} must fail with NormBoundExceeded"
            );
        }

        // CRIT-4b: s_lift bound enforcement (prevents 2*s_lift overflow & mod-Q64 parity wraparound)
        for &bad_s in &[
            (S_LIFT_MAX + 1) as i64,
            -((S_LIFT_MAX + 1) as i64),
            i64::MAX / 2,
            i64::MIN,
        ] {
            let mut p = proof.clone();
            p.s_lift[0] = bad_s;
            assert!(
                matches!(
                    verify(&params, &st.commitment, &r_query, F2_162::ZERO, &p, &cfg),
                    Err(VerifyError::NormBoundExceeded(_))
                ),
                "CRIT-4: s_lift = {bad_s} must fail with NormBoundExceeded"
            );
        }

        // CRIT-3: u128 wrapping sum-of-squares forgery vectors (`4 * (i64::MIN)^2 = 2^128 == 0 mod 2^128`,
        // `16 * (2^62)^2 = 2^128 == 0 mod 2^128`) in both y_t_bin1 and y_w_bin1
        let wrap_min: Vec<i64> = (0..proof.y_t_bin1.len())
            .map(|i| if i < 4 { i64::MIN } else { 0 })
            .collect();
        let wrap_2p62: Vec<i64> = (0..proof.y_t_bin1.len())
            .map(|i| if i < 16 { 1i64 << 62 } else { 0 })
            .collect();
        for bad_y in [&wrap_min, &wrap_2p62] {
            let mut pt = proof.clone();
            pt.y_t_bin1 = bad_y.clone();
            assert!(
                matches!(
                    verify(&params, &st.commitment, &r_query, F2_162::ZERO, &pt, &cfg),
                    Err(VerifyError::NormBoundExceeded(_))
                ),
                "CRIT-3: wrapping y_t_bin1 must fail with NormBoundExceeded"
            );
            let mut pw = proof.clone();
            pw.y_w_bin1 = bad_y.clone();
            assert!(
                matches!(
                    verify(&params, &st.commitment, &r_query, F2_162::ZERO, &pw, &cfg),
                    Err(VerifyError::NormBoundExceeded(_))
                ),
                "CRIT-3: wrapping y_w_bin1 must fail with NormBoundExceeded"
            );
        }

        // HIGH-2: nonce cap enforcement (`BIN1_MAX_NONCE = 127`; nonce 128 rejected cleanly without panic)
        let mut p_tn = proof.clone();
        p_tn.y_t_nonce = BIN1_MAX_NONCE + 1;
        assert!(matches!(
            verify(&params, &st.commitment, &r_query, F2_162::ZERO, &p_tn, &cfg),
            Err(VerifyError::NormBoundExceeded(_))
        ));
        let mut p_wn = proof.clone();
        p_wn.y_w_nonce = BIN1_MAX_NONCE + 1;
        assert!(matches!(
            verify(&params, &st.commitment, &r_query, F2_162::ZERO, &p_wn, &cfg),
            Err(VerifyError::NormBoundExceeded(_))
        ));
    }
}
