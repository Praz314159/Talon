//! Canonical wire serialization and deserialization for `Peregrine` proofs
//! (`EpochProof` and `StreamingProof`).

use kestrel_pcs::{KestrelCommitment, KestrelParams, KestrelProof, Q64SisNode};
use talon_math::error::WireError;
use talon_math::field::q64::{Q64Ext, SumcheckRoundDeg2Q64};
use talon_math::projections::bin1::BIN1_OUT;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::piop::{SumcheckRoundDeg3Q64, SumcheckRoundDeg5Q64, UnifiedSumcheckProofQ64};
use crate::{EpochProof, OffloadBatchProofQ64, StreamingProof, is_canon_q64_ext};

const MAGIC_EPOCH_V5: [u8; 4] = *b"PG5E";
const MAGIC_STREAM_V5: [u8; 4] = *b"PG5S";
const WIRE_VERSION: u8 = 2;

pub(crate) fn write_deg3_rounds(rounds: &[SumcheckRoundDeg3Q64], w: &mut ByteWriter) {
    w.write_u8(rounds.len() as u8);
    for rd in rounds {
        rd.g0.write_to(w);
        rd.g2.write_to(w);
        rd.g3.write_to(w);
    }
}

pub(crate) fn read_deg3_rounds(
    r: &mut ByteReader<'_>,
    expected_rounds: usize,
) -> Result<Vec<SumcheckRoundDeg3Q64>, WireError> {
    let n = r.read_u8()? as usize;
    if n != expected_rounds {
        return Err(WireError::LengthMismatch {
            expected: expected_rounds,
            got: n,
        });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg3Q64 {
            g0: Q64Ext::read_from(r)?,
            g2: Q64Ext::read_from(r)?,
            g3: Q64Ext::read_from(r)?,
        });
    }
    Ok(rounds)
}

pub(crate) fn write_deg5_rounds(rounds: &[SumcheckRoundDeg5Q64], w: &mut ByteWriter) {
    w.write_u8(rounds.len() as u8);
    for rd in rounds {
        rd.g0.write_to(w);
        rd.g2.write_to(w);
        rd.g3.write_to(w);
        rd.g4.write_to(w);
        rd.g5.write_to(w);
    }
}

pub(crate) fn read_deg5_rounds(
    r: &mut ByteReader<'_>,
    expected_rounds: usize,
) -> Result<Vec<SumcheckRoundDeg5Q64>, WireError> {
    let n = r.read_u8()? as usize;
    if n != expected_rounds {
        return Err(WireError::LengthMismatch {
            expected: expected_rounds,
            got: n,
        });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg5Q64 {
            g0: Q64Ext::read_from(r)?,
            g2: Q64Ext::read_from(r)?,
            g3: Q64Ext::read_from(r)?,
            g4: Q64Ext::read_from(r)?,
            g5: Q64Ext::read_from(r)?,
        });
    }
    Ok(rounds)
}

pub(crate) fn deg3_rounds_canonical(rounds: &[SumcheckRoundDeg3Q64]) -> bool {
    rounds
        .iter()
        .all(|r| is_canon_q64_ext(r.g0) && is_canon_q64_ext(r.g2) && is_canon_q64_ext(r.g3))
}

pub(crate) fn deg5_rounds_canonical(rounds: &[SumcheckRoundDeg5Q64]) -> bool {
    rounds.iter().all(|r| {
        is_canon_q64_ext(r.g0)
            && is_canon_q64_ext(r.g2)
            && is_canon_q64_ext(r.g3)
            && is_canon_q64_ext(r.g4)
            && is_canon_q64_ext(r.g5)
    })
}

pub(crate) fn write_unified_sc(sc: &UnifiedSumcheckProofQ64, w: &mut ByteWriter) {
    write_deg3_rounds(&sc.rounds, w);
    sc.final_s1.write_to(w);
    sc.final_s2.write_to(w);
    sc.final_k.write_to(w);
    sc.final_e.write_to(w);
}

pub(crate) fn read_unified_sc(
    r: &mut ByteReader<'_>,
    expected_rounds: usize,
) -> Result<UnifiedSumcheckProofQ64, WireError> {
    let rounds = read_deg3_rounds(r, expected_rounds)?;
    let final_s1 = Q64Ext::read_from(r)?;
    let final_s2 = Q64Ext::read_from(r)?;
    let final_k = Q64Ext::read_from(r)?;
    let final_e = Q64Ext::read_from(r)?;
    Ok(UnifiedSumcheckProofQ64 {
        rounds,
        final_s1,
        final_s2,
        final_k,
        final_e,
    })
}

fn write_offload_sc(sc: &OffloadBatchProofQ64, w: &mut ByteWriter) {
    w.write_u8(sc.rounds.len() as u8);
    for rd in &sc.rounds {
        rd.g0.write_to(w);
        rd.g2.write_to(w);
    }
    sc.final_w.write_to(w);
    sc.final_h.write_to(w);
}

fn read_offload_sc(
    r: &mut ByteReader<'_>,
    expected_rounds: usize,
) -> Result<OffloadBatchProofQ64, WireError> {
    let n = r.read_u8()? as usize;
    if n != expected_rounds {
        return Err(WireError::LengthMismatch {
            expected: expected_rounds,
            got: n,
        });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        let g0 = Q64Ext::read_from(r)?;
        let g2 = Q64Ext::read_from(r)?;
        rounds.push(SumcheckRoundDeg2Q64 { g0, g2 });
    }
    let final_w = Q64Ext::read_from(r)?;
    let final_h = Q64Ext::read_from(r)?;
    Ok(OffloadBatchProofQ64 {
        rounds,
        final_w,
        final_h,
    })
}

impl StreamingProof {
    /// Canonical byte serialization.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(64 * 1024);
        w.write_bytes(&MAGIC_STREAM_V5);
        w.write_u8(WIRE_VERSION);
        self.comm_w.root.write_to(&mut w);
        w.write_bytes(&self.bin1_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y0);
        write_unified_sc(&self.sc_unified, &mut w);
        self.pcs_proof.write_body(&mut w);
        w.into_bytes()
    }

    /// Canonical byte deserialization with strict range and trailing-byte checks.
    pub fn from_bytes(
        bytes: &[u8],
        n_sigs: usize,
        pcs_params: &KestrelParams,
    ) -> Result<Self, WireError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(4)? != MAGIC_STREAM_V5 {
            return Err(WireError::InvalidTag(0));
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver));
        }
        let root = Q64SisNode::read_from(&mut r, pcs_params.commit_kappa())?;
        let comm_w = KestrelCommitment { root };
        let nb = r.read_bytes(2)?;
        let bin1_nonce = u16::from_le_bytes([nb[0], nb[1]]);
        let y0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let log_n = n_sigs.trailing_zeros() as usize;
        let sc_unified = read_unified_sc(&mut r, log_n + 9)?;
        let pcs_proof = KestrelProof::read_body(&mut r, pcs_params).map_err(|e| match e {
            kestrel_pcs::VerifyError::Wire(w) => w,
            _ => WireError::InvalidTag(0xFE),
        })?;
        r.finish()?;
        Ok(Self {
            comm_w,
            bin1_nonce,
            y0,
            sc_unified,
            pcs_proof,
        })
    }
}

impl EpochProof {
    /// Canonical byte serialization.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(64 * 1024);
        w.write_bytes(&MAGIC_EPOCH_V5);
        w.write_u8(WIRE_VERSION);
        self.u_w.write_to(&mut w);
        w.write_bytes(&self.bin1_nonce.to_le_bytes());
        w.write_golomb_rice_i64_fixed(&self.y0);
        write_unified_sc(&self.sc_unified, &mut w);
        self.v_htilde.write_to(&mut w);
        write_offload_sc(&self.sc_offload, &mut w);
        self.pcs_proof.write_body(&mut w);
        w.into_bytes()
    }

    /// Canonical byte deserialization with strict range and trailing-byte checks.
    pub fn from_bytes(
        bytes: &[u8],
        n_sigs: usize,
        pcs_params: &KestrelParams,
    ) -> Result<Self, WireError> {
        let mut r = ByteReader::new(bytes);
        if r.read_bytes(4)? != MAGIC_EPOCH_V5 {
            return Err(WireError::InvalidTag(0));
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver));
        }
        let u_w = Q64SisNode::read_from(&mut r, pcs_params.commit_kappa())?;
        let nb = r.read_bytes(2)?;
        let bin1_nonce = u16::from_le_bytes([nb[0], nb[1]]);
        let y0 = r.read_golomb_rice_i64_fixed(BIN1_OUT)?;
        let log_n = n_sigs.trailing_zeros() as usize;
        let sc_unified = read_unified_sc(&mut r, log_n + 9)?;
        let v_htilde = Q64Ext::read_from(&mut r)?;
        let sc_offload = read_offload_sc(&mut r, 9)?;
        let pcs_proof = KestrelProof::read_body(&mut r, pcs_params).map_err(|e| match e {
            kestrel_pcs::VerifyError::Wire(w) => w,
            _ => WireError::InvalidTag(0xFE),
        })?;
        r.finish()?;
        Ok(Self {
            u_w,
            bin1_nonce,
            y0,
            sc_unified,
            v_htilde,
            sc_offload,
            pcs_proof,
        })
    }
}
