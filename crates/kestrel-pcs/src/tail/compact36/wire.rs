//! Wire structs, byte breakdown, and canonical serialization for `TailMode::Compact36`.

use super::params::*;
use super::tree::Q36SisNode;

use talon_math::projections::kane_nelson::KN_OUT;
use talon_math::ring::r64_q36::{
    Q36Ext4, SumcheckProofDeg2Q36, R64_D,
};
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::error::VerifyError;


// =============================================================================
// 3. Proof Structures & Canonical Wire Serialization
// =============================================================================

/// Commitment `u_t0` to Stage-0 `t_hat` (or `u_leaf` if 0 compact stages), produced BEFORE
/// the final outer 64-bit Kestrel bridge sumcheck runs so `W_0` is strictly bound beforehand!
#[derive(Clone)]
pub struct CompactPreCommit {
    pub u_init: Q36SisNode,
    /// Precomputed `t_hat` polynomials for Stage 0 (empty if `stages.is_empty()`).
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub y_0: Vec<i64>,
}

/// Proof for one compact 2-tier Kestrel stage over $(R_{64}, q_{36}, \F_{q_{36}^4})$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactStageProof {
    /// Commitment to the NEXT stage (`u_t_{i+1}` for next 2-tier stage, or `u_leaf` for `1T-LEAF`).
    pub u_next: Q36SisNode,
    /// Exact 1-shot $\KN(32, 32)$ projection `y_next = Pi_{i+1} * S_{i+1}` (`1024` integers, Golomb–Rice).
    pub y_next: Vec<i64>,
    /// Bridge degree-2 sumcheck over $\F_{q_{36}^4}$ on `S_{i+1}`.
    pub bridge_sc: SumcheckProofDeg2Q36,
}

/// Complete proof for the Pure-$\KN(32, 32)$ 36-bit Compact Tail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactTailProof {
    /// Initial binding commitment `u_init` (`u_t0` or `u_leaf`), absorbed BEFORE outer bridge sumcheck!
    pub u_init: Q36SisNode,
    /// Exact 1-shot $\KN(32, 32)$ projection `y_0 = Pi_0 * W_0` (`1024` integers, Golomb–Rice).
    pub y_0: Vec<i64>,
    /// Exact Limb Bridge: 16 signed integer dot products $S_{b,a} = \langle \bm \phi_{b,a}, \bm W_0 \rangle \in \Z$.
    pub limb_dots: [i64; 16],
    /// Limb-bridge + `y_0` linking sumcheck over $\F_{q_{36}^4}$ on `W_0`.
    pub limb_sc: SumcheckProofDeg2Q36,
    /// Proofs for each compact 2-tier stage (`R0`, `R1`).
    pub stages: Vec<CompactStageProof>,
    /// `leaf_arity - 1` chunk commitments `u_0 .. u_{arity-2}` (last derived from `u_leaf`).
    pub leaf_chunk_nodes: Vec<Q36SisNode>,
    /// `leaf_arity` chunk evaluation polynomials $Z_0 \dots Z_{\mathrm{arity}-1} \in \F_{q_{36}^4}\[X\]/(X^{64}+1)$.
    pub leaf_chunk_zs: Vec<[Q36Ext4; R64_D]>,
    /// Final folded leaf vector `z_leaf` (`leaf_polys * 64` signed integers, Golomb–Rice).
    pub leaf: Vec<i64>,
}

/// Exact byte breakdown of a [`CompactTailProof`].
#[derive(Clone, Copy, Debug, Default)]
pub struct CompactTailWireBreakdown {
    pub u_init_bytes: usize,
    pub y0_bytes: usize,
    pub limb_bridge_bytes: usize,
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_sc_bytes: usize,
    pub leaf_nodes_bytes: usize,
    pub leaf_zs_bytes: usize,
    pub leaf_vec_bytes: usize,
    pub total_bytes: usize,
}

impl CompactTailProof {
    pub fn wire_breakdown(&self) -> CompactTailWireBreakdown {
        let mut b = CompactTailWireBreakdown {
            u_init_bytes: self.u_init.wire_bytes(),
            y0_bytes: golomb_rice_i64_bytes(&self.y_0),
            limb_bridge_bytes: golomb_rice_i64_bytes(&self.limb_dots) + self.limb_sc.wire_bytes(),
            ..Default::default()
        };
        for st in &self.stages {
            b.stage_nodes_bytes += st.u_next.wire_bytes();
            b.stage_kn_bytes += golomb_rice_i64_bytes(&st.y_next);
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = self.leaf_chunk_zs.len() * R64_D * Q36Ext4::WIRE_BYTES;
        b.leaf_vec_bytes = golomb_rice_i64_bytes(&self.leaf);
        b.total_bytes = b.u_init_bytes
            + b.y0_bytes
            + b.limb_bridge_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_sc_bytes
            + b.leaf_nodes_bytes
            + b.leaf_zs_bytes
            + b.leaf_vec_bytes;
        b
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        self.u_init.write_to(w);
        w.write_golomb_rice_i64_fixed(&self.y_0);
        w.write_golomb_rice_i64_fixed(&self.limb_dots);
        self.limb_sc.write_to(w);
        for st in &self.stages {
            st.u_next.write_to(w);
            w.write_golomb_rice_i64_fixed(&st.y_next);
            st.bridge_sc.write_to(w);
        }
        for u in &self.leaf_chunk_nodes {
            u.write_to(w);
        }
        for poly in &self.leaf_chunk_zs {
            for coeff in poly {
                coeff.write_to(w);
            }
        }
        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    pub fn read_from(r: &mut ByteReader<'_>, params: &CompactTailParams) -> Result<Self, VerifyError> {
        let init_kappa = params
            .stages
            .first()
            .map(|s| s.k2)
            .unwrap_or(params.leaf_kappa);
        let u_init = Q36SisNode::read_from(r, init_kappa)?;
        let y_0 = r.read_golomb_rice_i64_fixed(KN_OUT)?;
        let limb_vec = r.read_golomb_rice_i64_fixed(16)?;
        let mut limb_dots = [0i64; 16];
        limb_dots.copy_from_slice(&limb_vec);
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let limb_sc = SumcheckProofDeg2Q36::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let next_kappa = if idx + 1 < params.stages.len() {
                params.stages[idx + 1].k2
            } else {
                params.leaf_kappa
            };
            let u_next = Q36SisNode::read_from(r, next_kappa)?;
            let y_next = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let mu_next = (st_p.out_polys * R64_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q36::read_from(r, mu_next)?;
            stages.push(CompactStageProof {
                u_next,
                y_next,
                bridge_sc,
            });
        }

        let mut leaf_chunk_nodes = Vec::with_capacity(params.leaf_arity.saturating_sub(1));
        for _ in 0..params.leaf_arity.saturating_sub(1) {
            leaf_chunk_nodes.push(Q36SisNode::read_from(r, params.leaf_kappa)?);
        }
        let mut leaf_chunk_zs = Vec::with_capacity(params.leaf_arity);
        for _ in 0..params.leaf_arity {
            let mut poly = [Q36Ext4::ZERO; R64_D];
            for c in &mut poly {
                *c = Q36Ext4::read_from(r)?;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_polys * R64_D)?;

        Ok(Self {
            u_init,
            y_0,
            limb_dots,
            limb_sc,
            stages,
            leaf_chunk_nodes,
            leaf_chunk_zs,
            leaf,
        })
    }
}

