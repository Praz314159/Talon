//! Canonical binary wire serialization (`to_bytes()` / `from_bytes()`) for
//! [`KestrelBinCommitment`] and [`KestrelBinProof`].

use kestrel_pcs::{KestrelProof, Q64SisNode};
use talon_math::error::WireError;
use talon_math::field::f2_162::{F2_162, F2_162_WIRE_BYTES, R162_D};
use talon_math::field::q64::{Q64Ext, SumcheckProofDeg2Q64};
use talon_math::projections::bin1::BIN1_OUT;
use talon_math::ring::s648::S648_D;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::protocol::{KestrelBinCommitment, KestrelBinParams, KestrelBinProof};

const WIRE_MAGIC_BIN_COMMIT: u8 = 0x42; // 'B'
const WIRE_MAGIC_BIN_PROOF: u8 = 0x46; // 'F'
const WIRE_VERSION: u8 = 0x02;

impl KestrelBinCommitment {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(2 + self.u_left.wire_bytes());
        w.write_u8(WIRE_MAGIC_BIN_COMMIT);
        w.write_u8(WIRE_VERSION);
        self.u_left.write_to(&mut w);
        w.into_bytes()
    }

    pub fn from_bytes<const KAPPA_S: usize, const NP: usize>(
        bytes: &[u8],
        params: &KestrelBinParams<KAPPA_S, NP>,
    ) -> Result<Self, VerifyError> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_BIN_COMMIT {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let u_left = Q64SisNode::read_from(&mut r, params.stage2.profile.kappa())?;
        r.finish()?;
        Ok(Self { u_left })
    }
}

impl<const KAPPA_S: usize, const NP: usize> KestrelBinProof<KAPPA_S, NP> {
    /// Serialize this opening proof into canonical compact bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(140 * 1024);
        w.write_u8(WIRE_MAGIC_BIN_PROOF);
        w.write_u8(WIRE_VERSION);
        w.write_u8(KAPPA_S as u8);
        w.write_u8(NP as u8);

        for &zj in &self.z1 {
            w.write_bytes(&zj.to_wire_bytes());
        }
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                w.write_packed_i64_fixed(&self.q_quot[ps][k]);
            }
        }
        w.write_packed_i64_fixed(&self.s_lift);
        self.u_right.write_to(&mut w);
        w.write_bytes(&self.y_t_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y_t_bin1);
        w.write_bytes(&self.y_w_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y_w_bin1);
        self.bridge1_sc.write_to(&mut w);
        self.stage2_eval.write_to(&mut w);
        self.stage2_proof.write_body(&mut w);
        w.into_bytes()
    }

    /// Deserialize and structurally validate a proof against `params`.
    pub fn from_bytes(
        bytes: &[u8],
        params: &KestrelBinParams<KAPPA_S, NP>,
    ) -> Result<Self, VerifyError> {
        let lay = &params.layout;
        let kappa2 = params.stage2.profile.kappa();
        let mut r = ByteReader::new(bytes);

        let magic = r.read_u8()?;
        if magic != WIRE_MAGIC_BIN_PROOF {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let ks = r.read_u8()? as usize;
        let np = r.read_u8()? as usize;
        if ks != KAPPA_S || np != NP {
            return Err(VerifyError::InvalidDimension(
                "proof (KAPPA_S, NP) tag mismatch",
            ));
        }

        let mut z1 = Vec::with_capacity(lay.m_s);
        for _ in 0..lay.m_s {
            let raw = r.read_bytes(F2_162_WIRE_BYTES)?;
            let arr: [u8; F2_162_WIRE_BYTES] = raw.try_into().unwrap();
            z1.push(F2_162::from_wire_bytes(&arr)?);
        }

        let mut q_quot = [[[0i64; S648_D]; KAPPA_S]; NP];
        for ps in 0..NP {
            for k in 0..KAPPA_S {
                let v = r.read_packed_i64_fixed(S648_D)?;
                q_quot[ps][k].copy_from_slice(&v);
            }
        }

        let s_vec = r.read_packed_i64_fixed(R162_D)?;
        let mut s_lift = [0i64; R162_D];
        s_lift.copy_from_slice(&s_vec);

        let u_right = Q64SisNode::read_from(&mut r, kappa2)?;
        let tn = r.read_bytes(2)?;
        let y_t_nonce = u16::from_le_bytes([tn[0], tn[1]]);
        let y_t_bin1 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let wn = r.read_bytes(2)?;
        let y_w_nonce = u16::from_le_bytes([wn[0], wn[1]]);
        let y_w_bin1 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let bridge1_sc = SumcheckProofDeg2Q64::read_from(&mut r, lay.log_n2)?;
        let stage2_eval = Q64Ext::read_from(&mut r)?;
        let stage2_proof = KestrelProof::read_body(&mut r, &params.stage2)?;
        r.finish()?;

        Ok(Self {
            z1,
            q_quot,
            s_lift,
            u_right,
            y_t_nonce,
            y_t_bin1,
            y_w_nonce,
            y_w_bin1,
            bridge1_sc,
            stage2_eval,
            stage2_proof,
        })
    }
}
