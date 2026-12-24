//! Wire structs, byte breakdown, and canonical serialization for `TailMode::Tucked`.

use super::params::*;
use super::{ULTRA_LIFT_HI_LEN, ULTRA_LIFTS};

use talon_math::error::WireError;
use talon_math::projections::bin1::BIN1_OUT;
use talon_math::ring::r64_q32::{Q32_P, SumcheckProofDeg2K0};
use talon_math::ring::r64_q36::R64_D;
use talon_math::wire::{ByteReader, ByteWriter, golomb_rice_i64_bytes};

use crate::error::VerifyError;
use crate::tail::Q32SisNode;

// =============================================================================
// 3. Proof Structures & Canonical Wire Codec
// =============================================================================

#[derive(Clone)]
pub struct UltraPreCommit {
    pub u_init: Q32SisNode,
    pub stage0_t_hat: Vec<[i64; R64_D]>,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UltraStageProof {
    /// Pre-challenge per-row evaluation polynomials $Z_0, \dots, Z_{r_i-1} \in R_{64}$, sent in
    /// the clear strictly before sampling `fold_c` (CRIT-1 fix; eliminates `z_hat` from `S_next`).
    pub zs: Vec<[u32; R64_D]>,
    /// Next-stage flat commitment `u_next` (empty on final stage where `u_next_hash` binds leaves).
    pub u_next: Q32SisNode,
    /// 32-byte SHAKE256 digest binding the `leaf_arity` flat leaf chunk nodes on the final stage.
    pub u_next_hash: Option<[u8; 32]>,
    pub y_nonce: u16,
    pub y_next: Vec<i64>,
    /// Direct linear `Bin1` norm proof on reconstructed `w_folded = G_w(w_hat)` (CRIT-5 fix).
    pub y_w_nonce: u16,
    pub y_w: Vec<i64>,
    /// 4 $\K_0$ constant-term lift elements (`7` non-constant coeffs = `28 B` each; batched for `y_next` + `y_w`).
    pub lifts_hi: [[u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS],
    pub bridge_sc: SumcheckProofDeg2K0,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UltraTailProof {
    pub u_init: Q32SisNode,
    pub y0_nonce: u16,
    pub y_0: Vec<i64>,
    pub limb_dots: Vec<i64>,
    /// 4 $\K_0$ constant-term lift elements for Limb + Bin1_0 (`7` non-constant coeffs = `28 B` each).
    pub limb_lifts_hi: [[u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS],
    pub limb_sc: SumcheckProofDeg2K0,
    pub stages: Vec<UltraStageProof>,
    /// `ar - 1` flat leaf chunk nodes `u_1 .. u_{ar-1}` (`u_0` reconstructed from `leaf_a * leaf` and checked against `u_next_hash`).
    pub leaf_chunk_nodes: Vec<Q32SisNode>,
    /// 32-byte SHAKE256 digest binding `Z_0 .. Z_{ar-1}` strictly before `leaf_fold_c`.
    pub leaf_z_hash: [u8; 32],
    /// `ar - 1` base-ring polynomials `Z_1 .. Z_{ar-1} in R_64` (`Z_0` reconstructed from `leaf`).
    pub leaf_chunk_zs: Vec<[u32; R64_D]>,
    pub leaf: Vec<i64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UltraWireBreakdown {
    pub u_init_bytes: usize,
    pub y0_bytes: usize,
    pub limb_bridge_bytes: usize,
    pub stage_zs_bytes: usize,
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_lifts_bytes: usize,
    pub stage_sc_bytes: usize,
    pub leaf_nodes_bytes: usize,
    pub leaf_zs_bytes: usize,
    pub leaf_vec_bytes: usize,
    pub total_bytes: usize,
}

impl UltraTailProof {
    pub fn wire_breakdown(&self) -> UltraWireBreakdown {
        let mut b = UltraWireBreakdown {
            u_init_bytes: self.u_init.wire_bytes(),
            y0_bytes: 2 + golomb_rice_i64_bytes(&self.y_0),
            limb_bridge_bytes: golomb_rice_i64_bytes(&self.limb_dots)
                + ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4
                + self.limb_sc.wire_bytes(),
            ..Default::default()
        };
        for st in &self.stages {
            b.stage_zs_bytes += st.zs.len() * R64_D * 4;
            b.stage_nodes_bytes += if st.u_next_hash.is_some() {
                32
            } else {
                st.u_next.wire_bytes()
            };
            b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st.y_next);
            if !st.y_w.is_empty() {
                b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st.y_w);
            }
            b.stage_lifts_bytes += ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4;
            b.stage_sc_bytes += st.bridge_sc.wire_bytes();
        }
        for u in &self.leaf_chunk_nodes {
            b.leaf_nodes_bytes += u.wire_bytes();
        }
        b.leaf_zs_bytes = 32 + self.leaf_chunk_zs.len() * R64_D * 4;
        b.leaf_vec_bytes = golomb_rice_i64_bytes(&self.leaf);
        b.total_bytes = b.u_init_bytes
            + b.y0_bytes
            + b.limb_bridge_bytes
            + b.stage_zs_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_lifts_bytes
            + b.stage_sc_bytes
            + b.leaf_nodes_bytes
            + b.leaf_zs_bytes
            + b.leaf_vec_bytes;
        b
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        self.u_init.write_to(w);
        w.write_bytes(&self.y0_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y_0);
        w.write_golomb_rice_i64_fixed(&self.limb_dots);
        for poly in &self.limb_lifts_hi {
            for &c in poly {
                w.write_u32(c);
            }
        }
        self.limb_sc.write_to(w);
        for st in &self.stages {
            for poly in &st.zs {
                for &c in poly {
                    w.write_u32(c);
                }
            }
            if let Some(h) = &st.u_next_hash {
                w.write_bytes(h);
            } else {
                st.u_next.write_to(w);
            }
            w.write_bytes(&st.y_nonce.to_le_bytes());
            w.write_golomb_rice_i64_fixed(&st.y_next);
            if !st.y_w.is_empty() {
                w.write_bytes(&st.y_w_nonce.to_le_bytes());
                w.write_golomb_rice_i64_fixed(&st.y_w);
            }
            for poly in &st.lifts_hi {
                for &c in poly {
                    w.write_u32(c);
                }
            }
            st.bridge_sc.write_to(w);
        }
        for u in &self.leaf_chunk_nodes {
            u.write_to(w);
        }
        w.write_bytes(&self.leaf_z_hash);
        for poly in &self.leaf_chunk_zs {
            for &c in poly {
                w.write_u32(c);
            }
        }
        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    pub fn read_from(
        r: &mut ByteReader<'_>,
        params: &UltraTailParams,
    ) -> Result<Self, VerifyError> {
        let init_kappa = params.stages[0].k2;
        let u_init = Q32SisNode::read_from(r, init_kappa)?;
        let nb0 = r.read_bytes(2)?;
        let y0_nonce = u16::from_le_bytes([nb0[0], nb0[1]]);
        let y_0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let limb_dots = r.read_golomb_rice_i64_fixed(2 * params.limbs_per_coord)?;
        let mut limb_lifts_hi = [[0u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS];
        for poly in &mut limb_lifts_hi {
            for c in poly.iter_mut() {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement.into());
                }
                *c = v;
            }
        }
        let st0 = &params.stages[0];
        let mu0 = 3 + ((st0.in_r_stride * st0.in_n_stride).trailing_zeros() as usize);
        let limb_sc = SumcheckProofDeg2K0::read_from(r, mu0)?;

        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let mut zs = Vec::with_capacity(st_p.r_i);
            for _ in 0..st_p.r_i {
                let mut poly = [0u32; R64_D];
                for c in &mut poly {
                    let v = r.read_u32()?;
                    if v >= Q32_P {
                        return Err(WireError::NonCanonicalFieldElement.into());
                    }
                    *c = v;
                }
                zs.push(poly);
            }
            let is_last = idx + 1 == params.stages.len();
            let (u_next, u_next_hash) = if is_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q32SisNode::zero(0), Some(h))
            } else {
                let next_kappa = params.stages[idx + 1].k2;
                (Q32SisNode::read_from(r, next_kappa)?, None)
            };
            let nb = r.read_bytes(2)?;
            let y_nonce = u16::from_le_bytes([nb[0], nb[1]]);
            let y_next = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let (y_w_nonce, y_w) = if st_p.ell_w > 1 {
                let nbw = r.read_bytes(2)?;
                let n = u16::from_le_bytes([nbw[0], nbw[1]]);
                let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
                (n, y)
            } else {
                (0u16, Vec::new())
            };
            let mut lifts_hi = [[0u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS];
            for poly in &mut lifts_hi {
                for c in poly.iter_mut() {
                    let v = r.read_u32()?;
                    if v >= Q32_P {
                        return Err(WireError::NonCanonicalFieldElement.into());
                    }
                    *c = v;
                }
            }
            let mu_next = 3 + ((st_p.next_r_stride * st_p.next_n_stride).trailing_zeros() as usize);
            let bridge_sc = SumcheckProofDeg2K0::read_from(r, mu_next)?;
            stages.push(UltraStageProof {
                zs,
                u_next,
                u_next_hash,
                y_nonce,
                y_next,
                y_w_nonce,
                y_w,
                lifts_hi,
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
            let mut poly = [0u32; R64_D];
            for c in &mut poly {
                let v = r.read_u32()?;
                if v >= Q32_P {
                    return Err(WireError::NonCanonicalFieldElement.into());
                }
                *c = v;
            }
            leaf_chunk_zs.push(poly);
        }
        let leaf = r.read_golomb_rice_i64_fixed(params.leaf_polys * R64_D)?;

        Ok(Self {
            u_init,
            y0_nonce,
            y_0,
            limb_dots,
            limb_lifts_hi,
            limb_sc,
            stages,
            leaf_chunk_nodes,
            leaf_z_hash,
            leaf_chunk_zs,
            leaf,
        })
    }
}
