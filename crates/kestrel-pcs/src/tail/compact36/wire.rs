//! Wire structs, byte breakdown, and canonical serialization for `TailMode::Compact36`.

use super::params::*;
use super::tree::Q36SisNode;

use talon_math::projections::kane_nelson::KN_OUT;
use talon_math::ring::r64_q36::{Q36Ext4, SumcheckProofDeg2Q36, R64_D};
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::error::VerifyError;

#[derive(Clone)]
pub struct CompactPreCommit {
    pub u_init: Q36SisNode,
    pub u_init_hash: Option<[u8; 32]>,
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub leaf_nodes: Option<Vec<Q36SisNode>>,
    pub y_0: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactStageProof {
    /// Pre-challenge commitment `u_z = B_z * z_hat` absorbed strictly before `fold_c` (CRIT-1).
    pub u_z: Q36SisNode,
    /// Next-stage commitment `u_next` (empty on final stage where `u_next_hash` binds flat leaves).
    pub u_next: Q36SisNode,
    /// 32-byte SHAKE256 digest binding all `leaf_arity` flat leaf chunk nodes on the final stage.
    pub u_next_hash: Option<[u8; 32]>,
    pub y_next: Vec<i64>,
    /// Direct linear `Kn32x32` norm proof on reconstructed `w_folded = G_w(w_hat)` (CRIT-5).
    pub y_w: Vec<i64>,
    pub bridge_sc: SumcheckProofDeg2Q36,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactTailProof {
    pub u_init: Q36SisNode,
    pub u_init_hash: Option<[u8; 32]>,
    pub y_0: Vec<i64>,
    pub limb_dots: [i64; 16],
    pub limb_sc: SumcheckProofDeg2Q36,
    pub stages: Vec<CompactStageProof>,
    /// Remaining `leaf_arity - 1` flat leaf chunk commitments `u_1..u_{ar-1}` (`u_0` reconstructed via `leaf`).
    pub leaf_chunk_nodes: Vec<Q36SisNode>,
    /// Pre-challenge SHAKE256 digest binding all `leaf_arity` leaf evaluation polynomials `z_0..z_{ar-1}`.
    pub leaf_z_hash: [u8; 32],
    /// Remaining `leaf_arity - 1` leaf evaluation polynomials `z_1..z_{ar-1}` (`z_0` reconstructed via `leaf`).
    pub leaf_chunk_zs: Vec<[Q36Ext4; R64_D]>,
    pub leaf: Vec<i64>,
}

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
            u_init_bytes: if self.u_init_hash.is_some() {
                32
            } else {
                self.u_init.wire_bytes()
            },
            y0_bytes: golomb_rice_i64_bytes(&self.y_0),
            limb_bridge_bytes: golomb_rice_i64_bytes(&self.limb_dots) + self.limb_sc.wire_bytes(),
            ..Default::default()
        };
        for st in &self.stages {
            b.stage_nodes_bytes += st.u_z.wire_bytes()
                + if st.u_next_hash.is_some() {
                    32
                } else {
                    st.u_next.wire_bytes()
                };
            b.stage_kn_bytes += golomb_rice_i64_bytes(&st.y_next) + golomb_rice_i64_bytes(&st.y_w);
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = 32 + self.leaf_chunk_zs.len() * R64_D * Q36Ext4::WIRE_BYTES;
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
        if let Some(h) = &self.u_init_hash {
            w.write_bytes(h);
        } else {
            self.u_init.write_to(w);
        }
        w.write_golomb_rice_i64_fixed(&self.y_0);
        w.write_golomb_rice_i64_fixed(&self.limb_dots);
        self.limb_sc.write_to(w);
        for st in &self.stages {
            st.u_z.write_to(w);
            if let Some(h) = &st.u_next_hash {
                w.write_bytes(h);
            } else {
                st.u_next.write_to(w);
            }
            w.write_golomb_rice_i64_fixed(&st.y_next);
            w.write_golomb_rice_i64_fixed(&st.y_w);
            st.bridge_sc.write_to(w);
        }
        for u in &self.leaf_chunk_nodes {
            u.write_to(w);
        }
        w.write_bytes(&self.leaf_z_hash);
        for poly in &self.leaf_chunk_zs {
            for coeff in poly {
                coeff.write_to(w);
            }
        }
        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    pub fn read_from(
        r: &mut ByteReader<'_>,
        params: &CompactTailParams,
    ) -> Result<Self, VerifyError> {
        let (u_init, u_init_hash) = if let Some(st0) = params.stages.first() {
            (Q36SisNode::read_from(r, st0.k2)?, None)
        } else {
            let hb = r.read_bytes(32)?;
            let mut h = [0u8; 32];
            h.copy_from_slice(hb);
            (Q36SisNode::zero(0), Some(h))
        };
        let y_0 = r.read_golomb_rice_i64_fixed(KN_OUT)?;
        let limb_vec = r.read_golomb_rice_i64_fixed(16)?;
        let mut limb_dots = [0i64; 16];
        limb_dots.copy_from_slice(&limb_vec);
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let limb_sc = SumcheckProofDeg2Q36::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let u_z = Q36SisNode::read_from(r, st_p.k_z)?;
            let is_last = idx + 1 == params.stages.len();
            let (u_next, u_next_hash) = if is_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q36SisNode::zero(0), Some(h))
            } else {
                (Q36SisNode::read_from(r, params.stages[idx + 1].k2)?, None)
            };
            let y_next = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let y_w = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let mu_next = (st_p.out_polys * R64_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q36::read_from(r, mu_next)?;
            stages.push(CompactStageProof {
                u_z,
                u_next,
                u_next_hash,
                y_next,
                y_w,
                bridge_sc,
            });
        }

        let n_tail_chunks = params.leaf_arity.saturating_sub(1);
        let mut leaf_chunk_nodes = Vec::with_capacity(n_tail_chunks);
        for _ in 0..n_tail_chunks {
            leaf_chunk_nodes.push(Q36SisNode::read_from(r, params.leaf_kappa)?);
        }
        let lzh_b = r.read_bytes(32)?;
        let mut leaf_z_hash = [0u8; 32];
        leaf_z_hash.copy_from_slice(lzh_b);
        let mut leaf_chunk_zs = Vec::with_capacity(n_tail_chunks);
        for _ in 0..n_tail_chunks {
            let mut poly = [Q36Ext4::ZERO; R64_D];
            for c in &mut poly {
                *c = Q36Ext4::read_from(r)?;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_polys * R64_D)?;

        Ok(Self {
            u_init,
            u_init_hash,
            y_0,
            limb_dots,
            limb_sc,
            stages,
            leaf_chunk_nodes,
            leaf_z_hash,
            leaf_chunk_zs,
            leaf,
        })
    }
}
