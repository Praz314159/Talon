//! Canonical binary wire serialization (`to_bytes()` / `from_bytes()`) for
//! [`Q64SisNode`], [`KestrelCommitment`], and [`KestrelProof`].
//!
//! Every decoded field element is checked for `< Q64_P`, every length is verified against
//! [`KestrelParams`], and trailing/non-zero padding bits are rejected strictly.

use talon_math::error::WireError;
use talon_math::field::q64::{Q64_P, Q64Ext, R128_D, SumcheckProofDeg2Q64};
use talon_math::projections::bin1::BIN1_OUT;
use talon_math::projections::kane_nelson::KN_OUT;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::engine::FusedStage0Plan;
use crate::error::VerifyError;
use crate::params::{
    KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof, KestrelTailKnReset,
    KestrelTailRoundProof, TailMode,
};
use crate::tail::{Compact32TailProof, CompactTailProof, UltraTailProof};
use crate::tree_ajtai::Q64SisNode;

const WIRE_MAGIC_COMMIT: u8 = 0x4B; // 'K'
const WIRE_MAGIC_PROOF: u8 = 0x50; // 'P'
const WIRE_VERSION: u8 = 0x02;

struct StageWireSpec {
    kappa_z: usize,
    aux_u_z_kappas: Vec<usize>,
    next_kappa: usize,
    has_y_w: bool,
    aux_y_w_count: usize,
    out_rounds: usize,
}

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
            .map(|(a, b)| std::array::from_fn(|i| talon_math::field::q64::q_add(a[i], b[i])))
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
        let root = Q64SisNode::read_from(&mut r, params.commit_kappa())?;
        r.finish()?;
        Ok(Self { root })
    }
}

fn write_stage_yw_and_aux(w: &mut ByteWriter, st: &KestrelStageProof) {
    if !st.y_w.is_empty() {
        w.write_u8((st.y_w_nonce & 0xFF) as u8);
        w.write_u8((st.y_w_nonce >> 8) as u8);
        w.write_golomb_rice_i64_fixed(&st.y_w);
    }
    for (nonce, yw) in &st.aux_y_w {
        w.write_u8((*nonce & 0xFF) as u8);
        w.write_u8((*nonce >> 8) as u8);
        w.write_golomb_rice_i64_fixed(yw);
    }
}

type StageYwAndAux = (u16, Vec<i64>, Vec<(u16, Vec<i64>)>);

fn read_stage_yw_and_aux(
    r: &mut ByteReader<'_>,
    spec: &StageWireSpec,
) -> Result<StageYwAndAux, VerifyError> {
    let (y_w_nonce, y_w) = if spec.has_y_w {
        let lo = r.read_u8()?;
        let hi = r.read_u8()?;
        let nonce = u16::from_le_bytes([lo, hi]);
        let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        (nonce, y)
    } else {
        (0u16, Vec::new())
    };
    let mut aux_y_w = Vec::with_capacity(spec.aux_y_w_count);
    for _ in 0..spec.aux_y_w_count {
        let lo = r.read_u8()?;
        let hi = r.read_u8()?;
        let nonce = u16::from_le_bytes([lo, hi]);
        let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        aux_y_w.push((nonce, y));
    }
    Ok((y_w_nonce, y_w, aux_y_w))
}

impl KestrelProof {
    /// Write canonical proof body (without outer magic/version header, for embedding in composed proofs).
    pub fn write_body(&self, w: &mut ByteWriter) {
        match (&self.stage1_y, &self.stage1_sc) {
            (Some(y1), Some(sc1)) => {
                w.write_u8(1);
                w.write_golomb_rice_i64_fixed(y1);
                sc1.write_to(w);
            }
            _ => w.write_u8(0),
        }

        if let Some(ct) = &self.compact_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                st.u_z.write_to(w);
                for u in &st.aux_u_z {
                    u.write_to(w);
                }
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                write_stage_yw_and_aux(w, st);
                st.bridge_sc.write_to(w);
            }
            ct.write_to(w);
            return;
        }
        if let Some(ct32) = &self.compact32_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                st.u_z.write_to(w);
                for u in &st.aux_u_z {
                    u.write_to(w);
                }
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                write_stage_yw_and_aux(w, st);
                st.bridge_sc.write_to(w);
            }
            ct32.write_to(w);
            return;
        }
        if let Some(ut) = &self.ultra_tail {
            for (idx, st) in self.stages.iter().enumerate() {
                st.u_z.write_to(w);
                for u in &st.aux_u_z {
                    u.write_to(w);
                }
                if idx + 1 < self.stages.len() {
                    st.u_next.write_to(w);
                    w.write_u8((st.y_nonce & 0xFF) as u8);
                    w.write_u8((st.y_nonce >> 8) as u8);
                    w.write_golomb_rice_i64_fixed(&st.y_next);
                }
                write_stage_yw_and_aux(w, st);
                st.bridge_sc.write_to(w);
            }
            ut.write_to(w);
            return;
        }

        for st in &self.stages {
            st.u_z.write_to(w);
            for u in &st.aux_u_z {
                u.write_to(w);
            }
            if let Some(h) = &st.u_next_hash {
                w.write_bytes(h);
            } else {
                st.u_next.write_to(w);
            }
            w.write_u8((st.y_nonce & 0xFF) as u8);
            w.write_u8((st.y_nonce >> 8) as u8);
            w.write_golomb_rice_i64_fixed(&st.y_next);
            write_stage_yw_and_aux(w, st);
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
            if let Some(zh) = &trd.z_hash {
                w.write_bytes(zh);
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
                    w.write_u8((kn.y_nonce & 0xFF) as u8);
                    w.write_u8((kn.y_nonce >> 8) as u8);
                    w.write_golomb_rice_i64_fixed(&kn.y);
                    kn.sc.write_to(w);
                }
                None => w.write_u8(0),
            }
        }

        w.write_golomb_rice_i64_fixed(&self.leaf);
    }

    fn read_body_with_specs(
        r: &mut ByteReader<'_>,
        tail_params: &KestrelParams,
        stage_specs: &[StageWireSpec],
        expect_stage1_kn: bool,
        stage1_mu: usize,
    ) -> Result<Self, VerifyError> {
        let has_s1 = r.read_u8()?;
        let (stage1_y, stage1_sc) = match (has_s1, expect_stage1_kn) {
            (0, false) => (None, None),
            (1, true) => {
                let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                let sc = SumcheckProofDeg2Q64::read_from(r, stage1_mu)?;
                (Some(y), Some(sc))
            }
            (0 | 1, _) => return Err(VerifyError::InvalidDimension("stage1_kn presence mismatch")),
            (tag, _) => return Err(WireError::InvalidTag(tag).into()),
        };

        if let Some(ct_p) = &tail_params.compact_tail {
            let mut stages = Vec::with_capacity(stage_specs.len());
            for (idx, spec) in stage_specs.iter().enumerate() {
                let u_z = Q64SisNode::read_from(r, spec.kappa_z)?;
                let mut aux_u_z = Vec::with_capacity(spec.aux_u_z_kappas.len());
                for &ak in &spec.aux_u_z_kappas {
                    aux_u_z.push(Q64SisNode::read_from(r, ak)?);
                }
                let (u_next, y_next) = if idx + 1 < stage_specs.len() {
                    let u = Q64SisNode::read_from(r, spec.next_kappa)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let (y_w_nonce, y_w, aux_y_w) = read_stage_yw_and_aux(r, spec)?;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, spec.out_rounds)?;
                stages.push(KestrelStageProof {
                    u_z,
                    aux_u_z,
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    y_w,
                    y_w_nonce,
                    aux_y_w,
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

        if let Some(ct32_p) = &tail_params.compact32_tail {
            let mut stages = Vec::with_capacity(stage_specs.len());
            for (idx, spec) in stage_specs.iter().enumerate() {
                let u_z = Q64SisNode::read_from(r, spec.kappa_z)?;
                let mut aux_u_z = Vec::with_capacity(spec.aux_u_z_kappas.len());
                for &ak in &spec.aux_u_z_kappas {
                    aux_u_z.push(Q64SisNode::read_from(r, ak)?);
                }
                let (u_next, y_next) = if idx + 1 < stage_specs.len() {
                    let u = Q64SisNode::read_from(r, spec.next_kappa)?;
                    let y = r.read_golomb_rice_i64_fixed(KN_OUT)?;
                    (u, y)
                } else {
                    (Q64SisNode::zero(0), Vec::new())
                };
                let (y_w_nonce, y_w, aux_y_w) = read_stage_yw_and_aux(r, spec)?;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, spec.out_rounds)?;
                stages.push(KestrelStageProof {
                    u_z,
                    aux_u_z,
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce: 0,
                    y_w,
                    y_w_nonce,
                    aux_y_w,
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

        if let Some(ut_p) = &tail_params.ultra_tail {
            let mut stages = Vec::with_capacity(stage_specs.len());
            for (idx, spec) in stage_specs.iter().enumerate() {
                let u_z = Q64SisNode::read_from(r, spec.kappa_z)?;
                let mut aux_u_z = Vec::with_capacity(spec.aux_u_z_kappas.len());
                for &ak in &spec.aux_u_z_kappas {
                    aux_u_z.push(Q64SisNode::read_from(r, ak)?);
                }
                let (u_next, y_nonce, y_next) = if idx + 1 < stage_specs.len() {
                    let u = Q64SisNode::read_from(r, spec.next_kappa)?;
                    let lo = r.read_u8()?;
                    let hi = r.read_u8()?;
                    let nonce = u16::from_le_bytes([lo, hi]);
                    let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
                    (u, nonce, y)
                } else {
                    (Q64SisNode::zero(0), 0u16, Vec::new())
                };
                let (y_w_nonce, y_w, aux_y_w) = read_stage_yw_and_aux(r, spec)?;
                let bridge_sc = SumcheckProofDeg2Q64::read_from(r, spec.out_rounds)?;
                stages.push(KestrelStageProof {
                    u_z,
                    aux_u_z,
                    u_next,
                    u_next_hash: None,
                    y_next,
                    y_nonce,
                    y_w,
                    y_w_nonce,
                    aux_y_w,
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

        // Fanned flat-MSIS tail
        let mut stages = Vec::with_capacity(stage_specs.len());
        for (idx, spec) in stage_specs.iter().enumerate() {
            let u_z = Q64SisNode::read_from(r, spec.kappa_z)?;
            let mut aux_u_z = Vec::with_capacity(spec.aux_u_z_kappas.len());
            for &ak in &spec.aux_u_z_kappas {
                aux_u_z.push(Q64SisNode::read_from(r, ak)?);
            }
            let is_flat_hash_last =
                idx + 1 == stage_specs.len() && !tail_params.tail.arities.is_empty();
            let (u_next, u_next_hash) = if is_flat_hash_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                (Q64SisNode::zero(0), Some(h))
            } else {
                (Q64SisNode::read_from(r, spec.next_kappa)?, None)
            };
            let lo = r.read_u8()?;
            let hi = r.read_u8()?;
            let y_nonce = u16::from_le_bytes([lo, hi]);
            let y_next = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
            let (y_w_nonce, y_w, aux_y_w) = read_stage_yw_and_aux(r, spec)?;
            let bridge_sc = SumcheckProofDeg2Q64::read_from(r, spec.out_rounds)?;
            stages.push(KestrelStageProof {
                u_z,
                aux_u_z,
                u_next,
                u_next_hash,
                y_next,
                y_nonce,
                y_w,
                y_w_nonce,
                aux_y_w,
                bridge_sc,
            });
        }

        let (flat_init_hash, flat_init_sc) =
            if stage_specs.is_empty() && !tail_params.tail.arities.is_empty() {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                let mu_tail = (tail_params.tail.tree.n_polys * R128_D).trailing_zeros() as usize;
                let sc0 = SumcheckProofDeg2Q64::read_from(r, mu_tail)?;
                (Some(h), Some(sc0))
            } else {
                (None, None)
            };

        let n_tail = tail_params.tail.arities.len();
        let mut tail_rounds = Vec::with_capacity(n_tail);
        let mut cur_polys = tail_params.tail.tree.n_polys;
        for (idx, &k) in tail_params.tail.arities.iter().enumerate() {
            let is_last = idx + 1 == n_tail;
            let rd_kappa = tail_params.tail.round_kappas[idx];
            let n_chunks = if is_last { k.saturating_sub(1) } else { k };
            let mut chunk_nodes = Vec::with_capacity(n_chunks);
            for _ in 0..n_chunks {
                chunk_nodes.push(Q64SisNode::read_from(r, rd_kappa)?);
            }
            let z_hash = if is_last {
                let hb = r.read_bytes(32)?;
                let mut h = [0u8; 32];
                h.copy_from_slice(hb);
                Some(h)
            } else {
                None
            };
            let mut chunk_zs = Vec::with_capacity(n_chunks);
            for _ in 0..n_chunks {
                let mut poly = [Q64Ext::ZERO; R128_D];
                for coeff in &mut poly {
                    *coeff = Q64Ext::read_from(r)?;
                }
                chunk_zs.push(poly);
            }
            cur_polys /= k;
            let has_kn = r.read_u8()?;
            let expect_kn = !is_last;
            let kn_reset = match (has_kn, expect_kn) {
                (0, false) => None,
                (1, true) => {
                    let hb = r.read_bytes(32)?;
                    let mut h = [0u8; 32];
                    h.copy_from_slice(hb);
                    let lo = r.read_u8()?;
                    let hi = r.read_u8()?;
                    let y_nonce = u16::from_le_bytes([lo, hi]);
                    let y = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
                    let exp_rounds = (cur_polys * R128_D).trailing_zeros() as usize;
                    let sc = SumcheckProofDeg2Q64::read_from(r, exp_rounds)?;
                    Some(KestrelTailKnReset {
                        next_hash: Some(h),
                        y_nonce,
                        y,
                        sc,
                    })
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
                z_hash,
                chunk_zs,
                kn_reset,
            });
        }

        let leaf = r.read_golomb_rice_i64_fixed(tail_params.tail.leaf_polys * R128_D)?;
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

    /// Read canonical proof body against `params`.
    pub fn read_body(r: &mut ByteReader<'_>, params: &KestrelParams) -> Result<Self, VerifyError> {
        let tail_kappa = params.tail.tree.kappa;
        let stage_specs: Vec<StageWireSpec> = params
            .stages
            .iter()
            .enumerate()
            .map(|(idx, st_p)| StageWireSpec {
                kappa_z: st_p.layout.kappa_z,
                aux_u_z_kappas: Vec::new(),
                next_kappa: params
                    .stages
                    .get(idx + 1)
                    .map_or(tail_kappa, |s| s.layout.kappa),
                has_y_w: st_p.layout.ell_w > 1,
                aux_y_w_count: 0,
                out_rounds: (st_p.layout.out_polys * R128_D).trailing_zeros() as usize,
            })
            .collect();
        Self::read_body_with_specs(
            r,
            params,
            &stage_specs,
            params.stage1_kn_beta.is_some(),
            params.mu,
        )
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
    pub fn from_bytes_fused(
        bytes: &[u8],
        main_params: &KestrelParams,
        plan: &FusedStage0Plan,
        overflow_next: Option<&KestrelParams>,
    ) -> Result<Self, VerifyError> {
        let st0_lay = &main_params
            .stages
            .first()
            .ok_or(VerifyError::InvalidDimension(
                "fused proof requires Stage 0",
            ))?
            .layout;
        let orig_out = st0_lay.out_polys;

        let (tail_params, stage_specs): (&KestrelParams, Vec<StageWireSpec>) =
            if plan.joint_out_polys == orig_out {
                let tail_kappa = main_params.tail.tree.kappa;
                let specs = main_params
                    .stages
                    .iter()
                    .enumerate()
                    .map(|(idx, st_p)| StageWireSpec {
                        kappa_z: if idx == 0 {
                            plan.joint_u_z_kappa
                        } else {
                            st_p.layout.kappa_z
                        },
                        aux_u_z_kappas: Vec::new(),
                        next_kappa: main_params
                            .stages
                            .get(idx + 1)
                            .map_or(tail_kappa, |s| s.layout.kappa),
                        has_y_w: st_p.layout.ell_w > 1,
                        aux_y_w_count: if idx == 0 { plan.aux_y_w_count } else { 0 },
                        out_rounds: (st_p.layout.out_polys * R128_D).trailing_zeros() as usize,
                    })
                    .collect();
                (main_params, specs)
            } else {
                let next = overflow_next.ok_or(VerifyError::InvalidDimension(
                    "fused overflow continuation params missing",
                ))?;
                if next.m_len != plan.joint_out_polys * R128_D
                    || next.profile != main_params.profile
                    || next.tail_mode != main_params.tail_mode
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
                let tail_kappa = next.tail.tree.kappa;
                let mut specs = Vec::with_capacity(1 + next.stages.len());
                specs.push(StageWireSpec {
                    kappa_z: plan.joint_u_z_kappa,
                    aux_u_z_kappas: Vec::new(),
                    next_kappa: next.stages.first().map_or(tail_kappa, |s| s.layout.kappa),
                    has_y_w: st0_lay.ell_w > 1,
                    aux_y_w_count: plan.aux_y_w_count,
                    out_rounds: (plan.joint_out_polys * R128_D).trailing_zeros() as usize,
                });
                for (idx, st_p) in next.stages.iter().enumerate() {
                    specs.push(StageWireSpec {
                        kappa_z: st_p.layout.kappa_z,
                        aux_u_z_kappas: Vec::new(),
                        next_kappa: next
                            .stages
                            .get(idx + 1)
                            .map_or(tail_kappa, |s| s.layout.kappa),
                        has_y_w: st_p.layout.ell_w > 1,
                        aux_y_w_count: 0,
                        out_rounds: (st_p.layout.out_polys * R128_D).trailing_zeros() as usize,
                    });
                }
                (next, specs)
            };

        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_PROOF {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let proof =
            Self::read_body_with_specs(&mut r, tail_params, &stage_specs, false, main_params.mu)?;
        r.finish()?;
        Ok(proof)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{KestrelProfile, commit, open, verify};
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
        assert_eq!(
            st_a.commitment.combine_add(&st_b.commitment),
            st_sum.commitment
        );

        let cm_bytes = st_a.commitment.to_bytes();
        let cm_dec = KestrelCommitment::from_bytes(&cm_bytes, &params).unwrap();
        assert_eq!(cm_dec, st_a.commitment);
        assert!(KestrelCommitment::from_bytes(&cm_bytes[..cm_bytes.len() - 1], &params).is_err());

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

        assert!(KestrelProof::from_bytes(&bytes[..bytes.len() - 1], &params).is_err());
        let mut with_extra = bytes.clone();
        with_extra.push(0);
        assert!(KestrelProof::from_bytes(&with_extra, &params).is_err());
    }

    #[test]
    fn test_kestrel_compact36_e2e_wire_and_tamper() {
        let seed = [0xC3u8; 32];
        for &mu in &[18usize, 20usize] {
            let m_len = 1usize << mu;
            let p_q64 = KestrelParams::setup(&seed, m_len, KestrelProfile::Profile160, 2, None);
            let p_c36 =
                KestrelParams::setup_compact(&seed, m_len, KestrelProfile::Profile160, 2, None);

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
            assert_eq!(st_q64.commitment, st_c36.commitment);

            let pr_q64 = open(&p_q64, &st_q64, &w, &r, claim, &cfg);
            let pr_c36 = open(&p_c36, &st_c36, &w, &r, claim, &cfg);

            let b_q64 = pr_q64.to_bytes();
            let b_c36 = pr_c36.to_bytes();
            let dec_q64 = KestrelProof::from_bytes(&b_q64, &p_q64).unwrap();
            verify(&p_q64, &st_q64.commitment, &r, claim, &dec_q64, &cfg).unwrap();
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
            assert!(b_q64.len() < 85 * 1024 && b_c36.len() < 85 * 1024);

            assert!(
                verify(
                    &p_c36,
                    &st_c36.commitment,
                    &r,
                    claim.add(Q64Ext::ONE),
                    &dec_c36,
                    &cfg
                )
                .is_err()
            );
            assert!(KestrelProof::from_bytes(&b_c36[..b_c36.len() - 1], &p_c36).is_err());

            if mu >= 20 {
                let p_c32 = KestrelParams::setup_compact32(
                    &seed,
                    m_len,
                    KestrelProfile::Profile160,
                    2,
                    None,
                );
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
                assert!(b_c32.len() < b_c36.len() && b_c32.len() < b_q64.len());
                assert!(
                    verify(
                        &p_c32,
                        &st_c32.commitment,
                        &r,
                        claim.add(Q64Ext::ONE),
                        &dec_c32,
                        &cfg
                    )
                    .is_err()
                );
                assert!(KestrelProof::from_bytes(&b_c32[..b_c32.len() - 1], &p_c32).is_err());

                let p_ul =
                    KestrelParams::setup_tucked(&seed, m_len, KestrelProfile::Profile160, 2, None);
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
                assert!(
                    verify(
                        &p_ul,
                        &st_ul.commitment,
                        &r,
                        claim.add(Q64Ext::ONE),
                        &dec_ul,
                        &cfg
                    )
                    .is_err()
                );
                assert!(KestrelProof::from_bytes(&b_ul[..b_ul.len() - 1], &p_ul).is_err());
            }
        }
    }
}
