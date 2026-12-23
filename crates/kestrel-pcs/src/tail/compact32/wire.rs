//! Wire structs, byte breakdown, and canonical serialization for `TailMode::Compact32`.

use super::params::*;

use talon_math::projections::bin1::BIN1_OUT;
use talon_math::ring::r64_q32::{Q32Ext4, SumcheckProofDeg2Q32};
use talon_math::ring::r64_q36::R64_D;
use talon_math::wire::{golomb_rice_i64_bytes, ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::tail::Q32SisNode;

// =============================================================================
// 3. Proof Structures & Wire Codec
// =============================================================================

#[derive(Clone)]
pub struct Compact32PreCommit {
    pub u_init: Q32SisNode,
    pub u_init_hash: Option<[u8; 32]>,
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub leaf_nodes: Option<Vec<Q32SisNode>>,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compact32StageProof {
    /// Pre-challenge commitment `u_z = B_z * z_hat` absorbed strictly before `fold_c` (CRIT-1).
    pub u_z: Q32SisNode,
    /// Next-stage commitment `u_next` (empty on final stage where `u_next_hash` binds flat leaves).
    pub u_next: Q32SisNode,
    /// 32-byte SHAKE256 digest binding all `leaf_arity` flat leaf chunk nodes on the final stage.
    pub u_next_hash: Option<[u8; 32]>,
    pub y_nonce: u16,
    pub y_next: Vec<i64>,
    /// Direct linear `Bin1` norm proof on reconstructed `w_folded = G_w(w_hat)` (CRIT-5).
    pub y_w_nonce: u16,
    pub y_w: Vec<i64>,
    pub bridge_sc: SumcheckProofDeg2Q32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compact32TailProof {
    pub u_init: Q32SisNode,
    pub u_init_hash: Option<[u8; 32]>,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
    pub limb_dots: Vec<i64>,
    pub limb_sc: SumcheckProofDeg2Q32,
    pub stages: Vec<Compact32StageProof>,
    /// Remaining `leaf_arity - 1` flat leaf chunk commitments `u_1..u_{ar-1}` (`u_0` reconstructed via `leaf`).
    pub leaf_chunk_nodes: Vec<Q32SisNode>,
    /// Pre-challenge SHAKE256 digest binding all `leaf_arity` leaf evaluation polynomials `z_0..z_{ar-1}`.
    pub leaf_z_hash: [u8; 32],
    /// Remaining `leaf_arity - 1` leaf evaluation polynomials `z_1..z_{ar-1}` (`z_0` reconstructed via `leaf`).
    pub leaf_chunk_zs: Vec<[Q32Ext4; R64_D]>,
    /// Only the `leaf_active_polys * 64` nonzero scalars (`cols leaf_active_polys..leaf_stride_polys` are 0)!
    pub leaf: Vec<i64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Compact32WireBreakdown {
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

impl Compact32TailProof {
    pub fn wire_breakdown(&self) -> Compact32WireBreakdown {
        let mut b = Compact32WireBreakdown {
            u_init_bytes: if self.u_init_hash.is_some() {
                32
            } else {
                self.u_init.wire_bytes()
            },
            y0_bytes: 2 + golomb_rice_i64_bytes(&self.y_0),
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
            b.stage_kn_bytes += 2
                + golomb_rice_i64_bytes(&st.y_next)
                + 2
                + golomb_rice_i64_bytes(&st.y_w);
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = 32 + self.leaf_chunk_zs.len() * R64_D * Q32Ext4::WIRE_BYTES;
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
        w.write_bytes(&self.y0_nonce.to_le_bytes());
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
            w.write_bytes(&st.y_nonce.to_le_bytes());
            w.write_golomb_rice_i64_fixed(&st.y_next);
            w.write_bytes(&st.y_w_nonce.to_le_bytes());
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
        params: &Compact32TailParams,
    ) -> Result<Self, VerifyError> {
        let (u_init, u_init_hash) = if let Some(st0) = params.stages.first() {
            (Q32SisNode::read_from(r, st0.k2)?, None)
        } else {
            let hb = r.read_bytes(32)?;
            let mut h = [0u8; 32];
            h.copy_from_slice(hb);
            (Q32SisNode::zero(0), Some(h))
        };
        let nb0 = r.read_bytes(2)?;
        let y0_nonce = u16::from_le_bytes([nb0[0], nb0[1]]);
        let y_0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let total_limbs = 2 * params.limbs_per_coord;
        let limb_dots = r.read_golomb_rice_i64_fixed(total_limbs)?;
        let mu0 = params.n_scalars.trailing_zeros() as usize;
        let limb_sc = SumcheckProofDeg2Q32::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let u_z = Q32SisNode::read_from(r, st_p.k_z)?;
            let is_last = idx + 1 == params.stages.len();
            let (u_next, u_next_hash) = if is_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q32SisNode::zero(0), Some(h))
            } else {
                (Q32SisNode::read_from(r, params.stages[idx + 1].k2)?, None)
            };
            let nb = r.read_bytes(2)?;
            let y_nonce = u16::from_le_bytes([nb[0], nb[1]]);
            let y_next = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let nbw = r.read_bytes(2)?;
            let y_w_nonce = u16::from_le_bytes([nbw[0], nbw[1]]);
            let y_w = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let mu_next = (st_p.out_polys * R64_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q32::read_from(r, mu_next)?;
            stages.push(Compact32StageProof {
                u_z,
                u_next,
                u_next_hash,
                y_nonce,
                y_next,
                y_w_nonce,
                y_w,
                bridge_sc,
            });
        }

        let n_tail_chunks = params.leaf_arity.saturating_sub(1);
        let mut leaf_chunk_nodes = Vec::with_capacity(n_tail_chunks);
        for _ in 0..n_tail_chunks {
            leaf_chunk_nodes.push(Q32SisNode::read_from(r, params.leaf_kappa)?);
        }
        let lzh_b = r.read_bytes(32)?;
        let mut leaf_z_hash = [0u8; 32];
        leaf_z_hash.copy_from_slice(lzh_b);
        let mut leaf_chunk_zs = Vec::with_capacity(n_tail_chunks);
        for _ in 0..n_tail_chunks {
            let mut poly = [Q32Ext4::ZERO; R64_D];
            for c in &mut poly {
                *c = Q32Ext4::read_from(r)?;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_active_polys * R64_D)?;

        Ok(Self {
            u_init,
            u_init_hash,
            y0_nonce,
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
