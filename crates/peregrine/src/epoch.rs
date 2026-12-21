//! Precomputed once-per-epoch Falcon validator public-key registry and epoch proof.

use crate::pcs_2stage::{
    GlSisNode, KestrelCommit, KestrelCommitState, KestrelOpening, KestrelPcs, EXT_ELEM_WIRE_BYTES,
};
use crate::{PeregrineParams, FALCON_N, FALCON_Q};
use talon_math::field::ext_field::ExtElem;
use talon_math::field::goldilocks::UnifiedSumcheckProofGl2;
use talon_math::ring::ntt::NttPlan;
use talon_math::sumcheck::generic::{SumcheckProofDeg2, UnifiedSumcheckProof};
use talon_math::transcript::Transcript;

/// Precomputed once-per-epoch validator public-key registry (100% transparent & deterministic).
#[derive(Clone, Debug)]
pub struct EpochRegistry {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub comm_h: KestrelCommit,
    /// Prover-side cached Stage-1 column commitments for `H` (`h_centered` in `[-6144, 6144]`).
    pub st_h: KestrelCommitState,
    /// Prover-side flattened public keys in `[0, 12289)` for Falcon NTT / offload sumcheck.
    pub h_flat: Vec<i64>,
    /// Prover-side compact `u16` public keys in `[0, 12289)` (`4x` less DRAM bandwidth for rank-1 offload!).
    pub h_u16: Vec<u16>,
    /// Prover-side cached negacyclic NTT of each validator public key `h_i` in `[0, 12289)` (`32 MiB` at 32K!).
    pub h_ntt: Vec<u16>,
    /// Prover-side centered public keys in `[-6144, 6144]` (congruent to `h_flat` mod `12289`!) for Kestrel PCS.
    pub h_centered: Vec<i64>,
}

/// Compact verifier-only epoch view (`epoch_pk_digest` + `3.00 KiB` `comm_h` — ZERO raw public keys!).
#[derive(Clone, Debug)]
pub struct EpochVerifierKey {
    pub n_validators: usize,
    pub epoch_pk_digest: [u8; 32],
    pub comm_h: KestrelCommit,
}

impl EpochRegistry {
    pub fn build(pcs: &KestrelPcs, pks: &[[i64; FALCON_N]]) -> Self {
        let n_validators = pks.len();
        assert_eq!(n_validators * FALCON_N, pcs.s_len);
        let mut h_flat = Vec::with_capacity(n_validators * FALCON_N);
        let mut h_u16 = Vec::with_capacity(n_validators * FALCON_N);
        let mut h_centered = Vec::with_capacity(n_validators * FALCON_N);
        for pk in pks {
            for &v in pk {
                let m = v.rem_euclid(FALCON_Q);
                h_flat.push(m);
                h_u16.push(m as u16);
                h_centered.push(if m > 6144 { m - FALCON_Q } else { m });
            }
        }
        let ntt12289 = NttPlan::new(FALCON_Q as u32, FALCON_N);
        let mut h_ntt = vec![0u16; n_validators * FALCON_N];
        let nt = talon_math::config::num_threads()
            .min(n_validators)
            .max(1);
        let ch = n_validators.div_ceil(nt);
        talon_math::config::par_scope(|s| {
            for (tid, dst_ch) in h_ntt.chunks_mut(ch * FALCON_N).enumerate() {
                let start = tid * ch;
                let cnt = dst_ch.len() / FALCON_N;
                let hu = &h_u16;
                let ntt_ref = &ntt12289;
                s.spawn(move || {
                    let mut buf = [0i32; FALCON_N];
                    for li in 0..cnt {
                        let i = start + li;
                        let dst = &mut dst_ch[li * FALCON_N..(li + 1) * FALCON_N];
                        let src = &hu[i * FALCON_N..(i + 1) * FALCON_N];
                        for j in 0..FALCON_N {
                            buf[j] = src[j] as i32;
                        }
                        ntt_ref.forward(&mut buf);
                        for j in 0..FALCON_N {
                            dst[j] = (buf[j] as i64).rem_euclid(FALCON_Q) as u16;
                        }
                    }
                });
            }
        });
        let st_h = pcs.commit_h(&h_centered);
        let comm_h = st_h.comm.clone();
        let mut tr = Transcript::new(b"peregrine_epoch_registry_v4");
        tr.absorb_bytes(b"comm_h", &comm_h.digest);
        tr.absorb_i64_slice(b"h_flat", &h_flat);
        let epoch_pk_digest = tr.challenge_seed(b"epoch_pk_digest");
        Self {
            n_validators,
            epoch_pk_digest,
            comm_h,
            st_h,
            h_flat,
            h_u16,
            h_ntt,
            h_centered,
        }
    }

    pub fn verifier_key(&self) -> EpochVerifierKey {
        EpochVerifierKey {
            n_validators: self.n_validators,
            epoch_pk_digest: self.epoch_pk_digest,
            comm_h: self.comm_h.clone(),
        }
    }
}

/// Succinct O(log N)-verifiable epoch-mode aggregate proof (Full 2-Stage Kestrel + Joint SKN!).
#[derive(Clone, Debug)]
pub struct EpochPeregrineProof {
    /// ONE `3.00 KiB` Goldilocks-only Ring Module-SIS commitment to column-stacked `[S1 | S2 | E]`!
    pub comm_w: KestrelCommit,
    /// ONE `4.00 KiB` joint 128-bit `(32x32)` Structured Kane-Nelson norm projection `M_top([SKN(S1), SKN(S2), SKN(E)])`!
    pub p_w: Vec<i64>,
    /// Prime 0 (`12289`, `F_{12289^{10}}`) unified degree-3 sumcheck (Falcon ring + norm + SKN)
    pub sc_p0: UnifiedSumcheckProof,
    /// Prime 1 (`Goldilocks`, `F_{p^2}`) unified degree-3 sumcheck (norm + SKN, ZERO ring weights!)
    pub sc_p1: UnifiedSumcheckProofGl2,
    /// Offloaded public-key ring-weight check: proves `w_ring_eval == <weight, H>` in Prime 0 (`mod 12289`)
    pub w_ring_eval: ExtElem,
    pub sc_pk_offload: SumcheckProofDeg2,
    /// Full 2-Stage Kestrel pure-linear opening settling `(S1, S2, E, H)` across `(ch0, ch_h, ch1)`!
    pub kestrel_open: KestrelOpening,
}

impl EpochPeregrineProof {
    /// Exact honest wire size in bytes (including `comm_w`, `p_w`, all 3 sumchecks, and `kestrel_open`!).
    pub fn approx_wire_bytes(&self, _params: &PeregrineParams) -> usize {
        let sz_comm = GlSisNode::wire_bytes(); // 3.00 KiB
        let sz_jl = self.p_w.len() * 4;        // 4.00 KiB (i32 enforced by verifier!)
        let bpe0 = EXT_ELEM_WIRE_BYTES;        // 17 B exact base-12289 packing (12289^10 < 2^136)
        let sz_sc0 = self.sc_p0.rounds.len() * 3 * bpe0 + 3 * bpe0;
        let sz_sc1 = self.sc_p1.rounds.len() * 3 * 16 + 3 * 16;
        let sz_offload = bpe0 + self.sc_pk_offload.rounds.len() * 2 * bpe0 + 2 * bpe0;
        let sz_open = self.kestrel_open.wire_bytes();
        sz_comm + sz_jl + sz_sc0 + sz_sc1 + sz_offload + sz_open
    }
}

