//! Canonical binary wire serialization (`to_bytes()` / `from_bytes()`) for
//! [`Q64SisNode`], [`KestrelCommitment`], and [`KestrelProof`].
//!
//! Every decoded field element is checked for `< Q64_P`, every length is verified against
//! [`KestrelParams`], and trailing/non-zero padding bits are rejected strictly.

use talon_math::error::WireError;
use talon_math::field::q64::{Q64Ext, SumcheckProofDeg2Q64, Q64_P, R128_D};
use talon_math::projections::kane_nelson::KN_OUT;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::engine::FusedStage0Plan;
use crate::params::{
    KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof, KestrelTailKnReset,
    KestrelTailRoundProof, MatrixMode, TailMode,
};
use crate::tail::{Compact32TailProof, CompactTailProof, UltraTailProof};
use crate::tree_ajtai::Q64SisNode;
use talon_math::projections::bin1::BIN1_OUT;

const WIRE_MAGIC_COMMIT: u8 = 0x4B; // 'K'
const WIRE_MAGIC_PROOF: u8 = 0x50; // 'P'
const WIRE_VERSION: u8 = 0x01;

impl Q64SisNode {
    /// Write `kappa * 128` canonical little-endian `u64` coefficients.
    pub fn write_to(&self, w: &mut ByteWriter) {
        for poly in &self.polys {
            for &c in poly {
                w.write_u64(c);
            }
        }
    }

    /// Read `kappa * 128` canonical `u64` coefficients (`< Q64_P`).
    pub fn read_from(r: &mut ByteReader<'_>, kappa: usize) -> Result<Self, WireError> {
        let mut polys = vec![[0u64; R128_D]; kappa];
        for poly in &mut polys {
            for coeff in poly.iter_mut() {
                let v = r.read_u64()?;
                if v >= Q64_P {
                    return Err(WireError::NonCanonicalFieldElement);
                }
                *coeff = v;
            }
        }
        Ok(Self { polys })
    }

    /// Encode this node into canonical bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(self.wire_bytes());
        self.write_to(&mut w);
        w.into_bytes()
    }

    /// Decode a node with expected rank `kappa`.
    pub fn from_bytes(bytes: &[u8], kappa: usize) -> Result<Self, WireError> {
        let mut r = ByteReader::new(bytes);
        let node = Self::read_from(&mut r, kappa)?;
        r.finish()?;
        Ok(node)
    }

    /// Homomorphic addition `self + rhs (mod q)`.
    pub fn add_node(&self, rhs: &Self) -> Self {
        assert_eq!(self.polys.len(), rhs.polys.len());
        let polys = self
            .polys
            .iter()
            .zip(rhs.polys.iter())
            .map(|(a, b)| {
                std::array::from_fn(|i| talon_math::field::q64::q_add(a[i], b[i]))
            })
            .collect();
        Self { polys }
    }
}

impl KestrelCommitment {
    /// Homomorphic addition of two commitments under the same parameters.
    pub fn combine_add(&self, rhs: &Self) -> Self {
        Self {
            root: self.root.add_node(&rhs.root),
        }
    }

    /// Canonical byte serialization.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(2 + self.root.wire_bytes());
        w.write_u8(WIRE_MAGIC_COMMIT);
        w.write_u8(WIRE_VERSION);
        self.root.write_to(&mut w);
        w.into_bytes()
    }

    /// Canonical byte deserialization against `params`.
    pub fn from_bytes(bytes: &[u8], params: &KestrelParams) -> Result<Self, VerifyError> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_COMMIT {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let root = Q64SisNode::read_from(&mut r, params.profile.kappa())?;
        r.finish()?;
        Ok(Self { root })
    }
}

impl KestrelProof {
    /// Write canonical proof body (without outer magic/version header, for embedding in composed proofs).
    pub fn write_body(&self, w: &mut ByteWriter) {
        let is_compact = self.compact_tail.is_some()
            || self.compact32_tail.is_some()
            || self.ultra_tail.is_some();
        match (&self.stage1_y, &self.stage1_sc) {
            (Some(y1), Some(sc1)) => {
                w.write_u8(1);
                if is_compact {
                    w.write_golomb_rice_i64_fixed(y1);
                } else {
                    w.write_packed_i64_fixed(y1);
                }
                sc1.write_to(w);
            }
            _ => w.write_u8(0),
        }

        if let Some(ct) = &self.compact_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                st.bridge_sc.write_to(w);
            }
            ct.write_to(w);
            return;
        }
        if let Some(ct32) = &self.compact32_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                st.bridge_sc.write_to(w);
            }
            ct32.write_to(w);
            return;
        }
        if let Some(ut) = &self.ultra_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_u8((st.y_nonce & 0xFF) as u8);
                    w.write_u8((st.y_nonce >> 8) as u8);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                st.bridge_sc.write_to(w);
            }
            ut.write_to(w);
            return;
        }

        for st in &self.stages {
            if let Some(h) = &st.u_next_hash {
                w.write_bytes(h);
            } else {
                st.u_next.write_to(w);
            }
            w.write_packed_i64_fixed(&st.y_next);
            st.bridge_sc.write_to(w);
        }

        if let (Some(h0), Some(sc0)) = (&self.flat_init_hash, &self.flat_init_sc) {
            w.write_bytes(h0);
            sc0.write_to(w);
        }

        for trd in &self.tail_rounds {
            for u in &trd.chunk_nodes {
                u.write_to(w);
            }
            for poly in &trd.chunk_zs {
                for coeff in poly {
                    coeff.write_to(w);
                }
            }
            match &trd.kn_reset {
                Some(kn) => {
                    w.write_u8(1);
                    if let Some(nh) = &kn.next_hash {
                        w.write_bytes(nh);
                    }
                    w.write_packed_i64_fixed(&kn.y);
                    kn.sc.write_to(w);
                }
                None => w.write_u8(0),
            }
        }

        w.write_packed_i64_fixed(&self.leaf);
    }

    /// Read canonical proof body against `params`.
    pub fn read_body(r: &mut ByteReader<'_>, params: &KestrelParams) -> Result<Self, VerifyError> {
        let kappa = params.profile.kappa();
        let is_compact = params.tail_mode != TailMode::Fanned;
        let has_s1 = r.read_u8()?;
        let (stage1_y, stage1_sc) = match (has_s1, params.stage1_kn_beta.is_some()) {
            (0, false) => (None, None),
            (1, true) => {
                let y = if is_compact {
                    r.read_golomb_rice_i64_fixed(KN_OUT)?
                } else {
                    r.read_packed_i64_fixed(KN_OUT)?
                };
                let sc = SumcheckProofDeg2Q64::read_from(r, params.mu)?;
                (Some(y), Some(sc))
            }
            (0 | 1, _) => return Err(VerifyError::InvalidDimension("stage1_kn presence mismatch")),
            (tag, _) => return Err(WireError::InvalidTag(tag).into()),
        };

        if let Some(ct_p) = &params.compact_tail {
            let mut stages = Vec::with_capacity(params.stages.len());
            for (idx, st_p) in params.stages.iter().enumerate() {
                let (u_next, y_next) = if idx + 1 < params.stages.len() {
                    let next_k = params.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(r, next_k)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let expected_rounds = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, expected_rounds)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    bridge_sc,
                });
            }
            let ct_proof = CompactTailProof::read_from(r, ct_p)?;
            return Ok(Self {
                stage1_y,
                stage1_sc,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: Some(ct_proof),
                compact32_tail: None,
                ultra_tail: None,
            });
        }
        if let Some(ct32_p) = &params.compact32_tail {
            let mut stages = Vec::with_capacity(params.stages.len());
            for (idx, st_p) in params.stages.iter().enumerate() {
                let (u_next, y_next) = if idx + 1 < params.stages.len() {
                    let next_k = params.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(r, next_k)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let expected_rounds = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, expected_rounds)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    bridge_sc,
                });
            }
            let ct32_proof = Compact32TailProof::read_from(r, ct32_p)?;
            return Ok(Self {
                stage1_y,
                stage1_sc,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: None,
                compact32_tail: Some(ct32_proof),
                ultra_tail: None,
            });
        }
        if let Some(ut_p) = &params.ultra_tail {
            let mut stages = Vec::with_capacity(params.stages.len());
            for (idx, st_p) in params.stages.iter().enumerate() {
                let (u_next, y_nonce, y_next) = if idx + 1 < params.stages.len() {
                    let next_k = params.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(r, next_k)?;
                    let lo = r.read_u8()?;
                    let hi = r.read_u8()?;
                    let nonce = u16::from_le_bytes([lo, hi]);
                    let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
                    (u, nonce, y)
                } else {
                    (Q64SisNode::zero(0), 0u16, Vec::new())
                };
                let expected_rounds = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, expected_rounds)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce,
                    bridge_sc,
                });
            }
            let ut_proof = UltraTailProof::read_from(r, ut_p)?;
            return Ok(Self {
                stage1_y,
                stage1_sc,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: None,
                compact32_tail: None,
                ultra_tail: Some(ut_proof),
            });
        }

        let is_flat = params.matrix_mode == MatrixMode::FlatMsIs;
        let mut stages = Vec::with_capacity(params.stages.len());
        for (idx, st_p) in params.stages.iter().enumerate() {
            let is_flat_hash_last =
                idx + 1 == params.stages.len() && is_flat && !params.tail.arities.is_empty();
            let (u_next, u_next_hash) = if is_flat_hash_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q64SisNode::zero(0), Some(h))
            } else {
                (Q64SisNode::read_from(r, kappa)?, None)
            };
            let y_next = r.read_packed_i64_fixed(KN_OUT)?;
            let expected_rounds = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q64::read_from(r, expected_rounds)?;
            stages.push(KestrelStageProof {
                u_next,
                u_next_hash,
                y_next,
                y_nonce: 0,
                bridge_sc,
            });
        }

        let (flat_init_hash, flat_init_sc) =
            if is_flat && params.stages.is_empty() && !params.tail.arities.is_empty() {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                let mu_tail = (params.tail.tree.n_polys * R128_D).trailing_zeros() as usize;
                let sc0 = SumcheckProofDeg2Q64::read_from(r, mu_tail)?;
                (Some(h), Some(sc0))
            } else {
                (None, None)
            };

        let n_tail = params.tail.arities.len();
        let mut tail_rounds = Vec::with_capacity(n_tail);
        let mut cur_polys = params.tail.tree.n_polys;
        for (idx, &k) in params.tail.arities.iter().enumerate() {
            let n_nodes = if is_flat { k } else { k - 1 };
            let mut chunk_nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                chunk_nodes.push(Q64SisNode::read_from(r, kappa)?);
            }
            let mut chunk_zs = Vec::with_capacity(k);
            for _ in 0..k {
                let mut poly = [Q64Ext::ZERO; R128_D];
                for coeff in &mut poly {
                    *coeff = Q64Ext::read_from(r)?;
                }
                chunk_zs.push(poly);
            }
            cur_polys /= k;
            let has_kn = r.read_u8()?;
            let expect_kn = idx + 1 < n_tail;
            let kn_reset = match (has_kn, expect_kn) {
                (0, false) => None,
                (1, true) => {
                    let next_hash = if is_flat {
                        let hb = r.read_bytes(32)?;
                        let mut h = [0u8; 32];
                        h.copy_from_slice(hb);
                        Some(h)
                    } else {
                        None
                    };
                    let y = r.read_packed_i64_fixed(KN_OUT)?;
                    let exp_rounds = (cur_polys * R128_D).trailing_zeros() as usize;
                    let sc = SumcheckProofDeg2Q64::read_from(r, exp_rounds)?;
                    Some(KestrelTailKnReset { next_hash, y, sc })
                }
                (0 | 1, _) => {
                    return Err(VerifyError::InvalidDimension("tail kn_reset presence mismatch"));
                }
                (tag, _) => return Err(WireError::InvalidTag(tag).into()),
            };
            tail_rounds.push(KestrelTailRoundProof {
                chunk_nodes,
                chunk_zs,
                kn_reset,
            });
        }

        let leaf = r.read_packed_i64_fixed(params.tail.leaf_polys * R128_D)?;
        Ok(Self {
            stage1_y,
            stage1_sc,
            stages,
            flat_init_hash,
            flat_init_sc,
            tail_rounds,
            leaf,
            compact_tail: None,
            compact32_tail: None,
            ultra_tail: None,
        })
    }

    /// Serialize this opening proof into canonical compact bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(128 * 1024);
        w.write_u8(WIRE_MAGIC_PROOF);
        w.write_u8(WIRE_VERSION);
        self.write_body(&mut w);
        w.into_bytes()
    }

    /// Deserialize an opening proof strictly validated against `params`.
    pub fn from_bytes(bytes: &[u8], params: &KestrelParams) -> Result<Self, VerifyError> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_PROOF {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let proof = Self::read_body(&mut r, params)?;
        r.finish()?;
        Ok(proof)
    }

    /// Deserialize a fused Stage-0 opening proof without cloning stage matrices.
    ///
    /// When `plan.joint_out_polys == main_params.stages[0].layout.out_polys`, delegates directly
    /// to [`Self::from_bytes`]. When Stage 0 widens via `overflow_next`, validates Stage 0 against
    /// `plan.joint_out_polys` and the remaining stages + tail against `overflow_next`.
    pub fn from_bytes_fused(
        bytes: &[u8],
        main_params: &KestrelParams,
        plan: &FusedStage0Plan,
        overflow_next: Option<&KestrelParams>,
    ) -> Result<Self, VerifyError> {
        let orig_out = main_params
            .stages
            .first()
            .ok_or(VerifyError::InvalidDimension("fused proof requires Stage 0"))?
            .layout
            .out_polys;
        if plan.joint_out_polys == orig_out {
            return Self::from_bytes(bytes, main_params);
        }
        let next = overflow_next.ok_or(VerifyError::InvalidDimension(
            "fused overflow continuation params missing",
        ))?;
        if next.m_len != plan.joint_out_polys * R128_D
            || next.profile != main_params.profile
            || next.tail_mode != main_params.tail_mode
            || next.matrix_mode != main_params.matrix_mode
            || next.stage1_kn_beta.is_some()
        {
            return Err(VerifyError::InvalidDimension(
                "fused overflow continuation params mismatch",
            ));
        }
        if main_params.tail_mode != TailMode::Fanned && next.stages.is_empty() {
            return Err(VerifyError::InvalidDimension(
                "fused overflow continuation requires at least one stage for compact tail",
            ));
        }

        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_PROOF {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let has_s1 = r.read_u8()?;
        if has_s1 != 0 {
            return Err(VerifyError::InvalidDimension("fused proof cannot have stage1_kn"));
        }

        let kappa = next.profile.kappa();
        let st0_rounds = (plan.joint_out_polys * R128_D).trailing_zeros() as usize;
        let next_k = next
            .stages
            .first()
            .map_or(kappa, |s| s.layout.kappa);

        if let Some(ct_p) = &next.compact_tail {
            let mut stages = Vec::with_capacity(1 + next.stages.len());
            let u0 = Q64SisNode::read_from(&mut r, next_k)?;
            let y0 = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let sc0 = SumcheckProofDeg2Q64::read_from(&mut r, st0_rounds)?;
            stages.push(KestrelStageProof {
                u_next: u0,
                u_next_hash: None,
                y_next: y0,
                y_nonce: 0,
                bridge_sc: sc0,
            });
            for (idx, st_p) in next.stages.iter().enumerate() {
                let (u_next, y_next) = if idx + 1 < next.stages.len() {
                    let nk = next.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(&mut r, nk)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let exp_r = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(&mut r, exp_r)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    bridge_sc,
                });
            }
            let ct_proof = CompactTailProof::read_from(&mut r, ct_p)?;
            r.finish()?;
            return Ok(Self {
                stage1_y: None,
                stage1_sc: None,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: Some(ct_proof),
                compact32_tail: None,
                ultra_tail: None,
            });
        }
        if let Some(ct32_p) = &next.compact32_tail {
            let mut stages = Vec::with_capacity(1 + next.stages.len());
            let u0 = Q64SisNode::read_from(&mut r, next_k)?;
            let y0 = r.read_golomb_rice_i64_fixed(KN_OUT)?;
            let sc0 = SumcheckProofDeg2Q64::read_from(&mut r, st0_rounds)?;
            stages.push(KestrelStageProof {
                u_next: u0,
                u_next_hash: None,
                y_next: y0,
                y_nonce: 0,
                bridge_sc: sc0,
            });
            for (idx, st_p) in next.stages.iter().enumerate() {
                let (u_next, y_next) = if idx + 1 < next.stages.len() {
                    let nk = next.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(&mut r, nk)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let exp_r = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(&mut r, exp_r)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    bridge_sc,
                });
            }
            let ct32_proof = Compact32TailProof::read_from(&mut r, ct32_p)?;
            r.finish()?;
            return Ok(Self {
                stage1_y: None,
                stage1_sc: None,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: None,
                compact32_tail: Some(ct32_proof),
                ultra_tail: None,
            });
        }
        if let Some(ut_p) = &next.ultra_tail {
            let mut stages = Vec::with_capacity(1 + next.stages.len());
            let u0 = Q64SisNode::read_from(&mut r, next_k)?;
            let lo = r.read_u8()?;
            let hi = r.read_u8()?;
            let nonce0 = u16::from_le_bytes([lo, hi]);
            let y0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let sc0 = SumcheckProofDeg2Q64::read_from(&mut r, st0_rounds)?;
            stages.push(KestrelStageProof {
                u_next: u0,
                u_next_hash: None,
                y_next: y0,
                y_nonce: nonce0,
                bridge_sc: sc0,
            });
            for (idx, st_p) in next.stages.iter().enumerate() {
                let (u_next, y_nonce, y_next) = if idx + 1 < next.stages.len() {
                    let nk = next.stages[idx + 1].layout.kappa;
                    let u = Q64SisNode::read_from(&mut r, nk)?;
                    let lo = r.read_u8()?;
                    let hi = r.read_u8()?;
                    let nonce = u16::from_le_bytes([lo, hi]);
                    let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
                    (u, nonce, y)
                } else {
                    (Q64SisNode::zero(0), 0u16, Vec::new())
                };
                let exp_r = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(&mut r, exp_r)?;
                stages.push(KestrelStageProof {
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce,
                    bridge_sc,
                });
            }
            let ut_proof = UltraTailProof::read_from(&mut r, ut_p)?;
            r.finish()?;
            return Ok(Self {
                stage1_y: None,
                stage1_sc: None,
                stages,
                flat_init_hash: None,
                flat_init_sc: None,
                tail_rounds: Vec::new(),
                leaf: Vec::new(),
                compact_tail: None,
                compact32_tail: None,
                ultra_tail: Some(ut_proof),
            });
        }

        // Fanned tail
        let is_flat = next.matrix_mode == MatrixMode::FlatMsIs;
        let mut stages = Vec::with_capacity(1 + next.stages.len());
        let (u0, u0_hash) = if next.stages.is_empty() && is_flat && !next.tail.arities.is_empty() {
            let hb = r.read_bytes(32)?;
            let mut h = [0u8; 32];
            h.copy_from_slice(hb);
            (Q64SisNode::zero(0), Some(h))
        } else {
            (Q64SisNode::read_from(&mut r, kappa)?, None)
        };
        let y0 = r.read_packed_i64_fixed(KN_OUT)?;
        let sc0 = SumcheckProofDeg2Q64::read_from(&mut r, st0_rounds)?;
        stages.push(KestrelStageProof {
            u_next: u0,
            u_next_hash: u0_hash,
            y_next: y0,
            y_nonce: 0,
            bridge_sc: sc0,
        });
        for (idx, st_p) in next.stages.iter().enumerate() {
            let is_flat_hash_last =
                idx + 1 == next.stages.len() && is_flat && !next.tail.arities.is_empty();
            let (u_next, u_next_hash) = if is_flat_hash_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q64SisNode::zero(0), Some(h))
            } else {
                (Q64SisNode::read_from(&mut r, kappa)?, None)
            };
            let y_next = r.read_packed_i64_fixed(KN_OUT)?;
            let exp_r = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q64::read_from(&mut r, exp_r)?;
            stages.push(KestrelStageProof {
                u_next,
                u_next_hash,
                y_next,
                y_nonce: 0,
                bridge_sc,
            });
        }

        let n_tail = next.tail.arities.len();
        let mut tail_rounds = Vec::with_capacity(n_tail);
        let mut cur_polys = next.tail.tree.n_polys;
        for (idx, &k) in next.tail.arities.iter().enumerate() {
            let n_nodes = if is_flat { k } else { k - 1 };
            let mut chunk_nodes = Vec::with_capacity(n_nodes);
            for _ in 0..n_nodes {
                chunk_nodes.push(Q64SisNode::read_from(&mut r, kappa)?);
            }
            let mut chunk_zs = Vec::with_capacity(k);
            for _ in 0..k {
                let mut poly = [Q64Ext::ZERO; R128_D];
                for coeff in &mut poly {
                    *coeff = Q64Ext::read_from(&mut r)?;
                }
                chunk_zs.push(poly);
            }
            cur_polys /= k;
            let has_kn = r.read_u8()?;
            let expect_kn = idx + 1 < n_tail;
            let kn_reset = match (has_kn, expect_kn) {
                (0, false) => None,
                (1, true) => {
                    let next_hash = if is_flat {
                        let hb = r.read_bytes(32)?;
                        let mut h = [0u8; 32];
                        h.copy_from_slice(hb);
                        Some(h)
                    } else {
                        None
                    };
                    let y = r.read_packed_i64_fixed(KN_OUT)?;
                    let exp_rounds = (cur_polys * R128_D).trailing_zeros() as usize;
                    let sc = SumcheckProofDeg2Q64::read_from(&mut r, exp_rounds)?;
                    Some(KestrelTailKnReset { next_hash, y, sc })
                }
                (0 | 1, _) => {
                    return Err(VerifyError::InvalidDimension(
                        "tail kn_reset presence mismatch",
                    ));
                }
                (tag, _) => return Err(WireError::InvalidTag(tag).into()),
            };
            tail_rounds.push(KestrelTailRoundProof {
                chunk_nodes,
                chunk_zs,
                kn_reset,
            });
        }
        let leaf = r.read_packed_i64_fixed(next.tail.leaf_polys * R128_D)?;
        r.finish()?;
        Ok(Self {
            stage1_y: None,
            stage1_sc: None,
            stages,
            flat_init_hash: None,
            flat_init_sc: None,
            tail_rounds,
            leaf,
            compact_tail: None,
            compact32_tail: None,
            ultra_tail: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{commit, open, verify, KestrelProfile};
    use talon_math::config::ProverConfig;
    use talon_math::field::q64::build_eq_table_q64_lsb;
    use talon_math::transcript::FastPrng;

    #[test]
    fn test_kestrel_wire_roundtrip_tamper_and_homomorphism() {
        let seed = [0xA5u8; 32];
        let params = KestrelParams::setup(&seed, 1 << 14, KestrelProfile::Profile128, 2, None);
        let mut prng = FastPrng::from_seed(&seed, 42);
        let w_a: Vec<i64> = (0..params.m_len)
            .map(|_| ((prng.next_u64() % 11) as i64) - 5)
            .collect();
        let w_b: Vec<i64> = (0..params.m_len)
            .map(|_| ((prng.next_u64() % 11) as i64) - 5)
            .collect();
        let w_sum: Vec<i64> = w_a.iter().zip(&w_b).map(|(a, b)| a + b).collect();

        let cfg = ProverConfig::with_threads(2);
        let st_a = commit(&params, &w_a, &cfg);
        let st_b = commit(&params, &w_b, &cfg);
        let st_sum = commit(&params, &w_sum, &cfg);
        // Verify exact additive homomorphism!
        assert_eq!(st_a.commitment.combine_add(&st_b.commitment), st_sum.commitment);

        // Commitment wire roundtrip
        let cm_bytes = st_a.commitment.to_bytes();
        let cm_dec = KestrelCommitment::from_bytes(&cm_bytes, &params).unwrap();
        assert_eq!(cm_dec, st_a.commitment);
        assert!(KestrelCommitment::from_bytes(&cm_bytes[..cm_bytes.len() - 1], &params).is_err());

        // Proof wire roundtrip + verification
        let r: Vec<Q64Ext> = (0..params.mu)
            .map(|_| Q64Ext {
                c0: prng.next_u64() % Q64_P,
                c1: prng.next_u64() % Q64_P,
            })
            .collect();
        let eq = build_eq_table_q64_lsb(&r);
        let mut val = Q64Ext::ZERO;
        for i in 0..params.m_len {
            val = val.add(eq[i].scale_i64(w_a[i]));
        }

        let proof = open(&params, &st_a, &w_a, &r, val, &cfg);
        let bytes = proof.to_bytes();
        let dec = KestrelProof::from_bytes(&bytes, &params).unwrap();
        verify(&params, &cm_dec, &r, val, &dec, &cfg).unwrap();

        // Truncated & trailing bytes must be rejected
        assert!(KestrelProof::from_bytes(&bytes[..bytes.len() - 1], &params).is_err());
        let mut with_extra = bytes.clone();
        with_extra.push(0);
        assert!(KestrelProof::from_bytes(&with_extra, &params).is_err());
    }

    #[test]
    fn test_kestrel_compact36_e2e_wire_and_tamper() {
        let seed = [0xC3u8; 32];
        // M = 2^18 (1 outer stage -> Compact36 tail) AND M = 2^20 (2 outer stages -> Compact36 tail)
        for &mu in &[18usize, 20usize] {
            let m_len = 1usize << mu;
            let p_q64 = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile160, 2, None);
            let p_c36 = KestrelParams::setup_compact(&seed, m_len, KestrelProfile::Profile160, 2, None);

            let mut prng = FastPrng::from_seed(&seed, 100 + mu as u64);
            let w: Vec<i64> = (0..m_len)
                .map(|_| ((prng.next_u64() % 256) as i64) - 128)
                .collect();
            let r: Vec<Q64Ext> = (0..mu)
                .map(|_| Q64Ext {
                    c0: prng.next_u64() % Q64_P,
                    c1: prng.next_u64() % Q64_P,
                })
                .collect();
            let eq = build_eq_table_q64_lsb(&r);
            let mut claim = Q64Ext::ZERO;
            for i in 0..m_len {
                claim = claim.add(eq[i].scale_i64(w[i]));
            }

            let cfg = ProverConfig::auto();
            let st_q64 = commit(&p_q64, &w, &cfg);
            let st_c36 = commit(&p_c36, &w, &cfg);
            // Outer commitment must be IDENTICAL (0% commit change)!
            assert_eq!(st_q64.commitment, st_c36.commitment);

            let pr_q64 = open(&p_q64, &st_q64, &w, &r, claim, &cfg);
            let pr_c36 = open(&p_c36, &st_c36, &w, &r, claim, &cfg);

            let b_q64 = pr_q64.to_bytes();
            let b_c36 = pr_c36.to_bytes();
            let dec_c36 = KestrelProof::from_bytes(&b_c36, &p_c36).unwrap();
            verify(&p_c36, &st_c36.commitment, &r, claim, &dec_c36, &cfg).unwrap();

            let (pq, cl) = p_c36.core_svp_bits();
            eprintln!(
                "M=2^{mu} (P160): Q64={:.2} KiB vs Compact36={:.2} KiB (Core-SVP {:.1}b cl / {:.1}b PQ)",
                b_q64.len() as f64 / 1024.0,
                b_c36.len() as f64 / 1024.0,
                cl,
                pq
            );
            assert!(b_c36.len() < b_q64.len());

            // Tampered claim must fail cleanly
            assert!(verify(&p_c36, &st_c36.commitment, &r, claim.add(Q64Ext::ONE), &dec_c36, &cfg).is_err());
            // Truncated wire must fail cleanly
            assert!(KestrelProof::from_bytes(&b_c36[..b_c36.len() - 1], &p_c36).is_err());

            // Also verify Compact32 end-to-end (for M >= 2^20 where stages is non-empty at stop<=2048!)
            if mu >= 20 {
                let p_c32 = KestrelParams::setup_compact32(&seed, m_len, KestrelProfile::Profile160, 2, None);
                let st_c32 = commit(&p_c32, &w, &cfg);
                assert_eq!(st_q64.commitment, st_c32.commitment);
                let pr_c32 = open(&p_c32, &st_c32, &w, &r, claim, &cfg);
                let b_c32 = pr_c32.to_bytes();
                let dec_c32 = KestrelProof::from_bytes(&b_c32, &p_c32).unwrap();
                verify(&p_c32, &st_c32.commitment, &r, claim, &dec_c32, &cfg).unwrap();
                let (pq32, cl32) = p_c32.core_svp_bits();
                eprintln!(
                    "M=2^{mu} (P160): Compact32={:.2} KiB (Core-SVP {:.1}b cl / {:.1}b PQ)",
                    b_c32.len() as f64 / 1024.0,
                    cl32,
                    pq32
                );
                assert!(b_c32.len() < b_c36.len());
                assert!(verify(&p_c32, &st_c32.commitment, &r, claim.add(Q64Ext::ONE), &dec_c32, &cfg).is_err());
                assert!(KestrelProof::from_bytes(&b_c32[..b_c32.len() - 1], &p_c32).is_err());

                // Also verify Ultra end-to-end!
                let p_ul = KestrelParams::setup_tucked(&seed, m_len, KestrelProfile::Profile160, 2, None);
                let st_ul = commit(&p_ul, &w, &cfg);
                assert_eq!(st_q64.commitment, st_ul.commitment);
                let pr_ul = open(&p_ul, &st_ul, &w, &r, claim, &cfg);
                let b_ul = pr_ul.to_bytes();
                let dec_ul = KestrelProof::from_bytes(&b_ul, &p_ul).unwrap();
                verify(&p_ul, &st_ul.commitment, &r, claim, &dec_ul, &cfg).unwrap();
                let (pq_u, cl_u) = p_ul.core_svp_bits();
                eprintln!(
                    "M=2^{mu} (P160): Ultra={:.2} KiB (Core-SVP {:.1}b cl / {:.1}b PQ)",
                    b_ul.len() as f64 / 1024.0,
                    cl_u,
                    pq_u
                );
                assert!(b_ul.len() < b_c32.len());
                assert!(verify(&p_ul, &st_ul.commitment, &r, claim.add(Q64Ext::ONE), &dec_ul, &cfg).is_err());
                assert!(KestrelProof::from_bytes(&b_ul[..b_ul.len() - 1], &p_ul).is_err());
            }
        }
    }
}
