//! Canonical binary wire serialization (`to_bytes()` / `from_bytes()`) for
//! [`PeregrineProof`] and [`EpochPeregrineProof`].
//!
//! Uses exact 17-byte base-`12289` packing for $\F_{12289^{10}}$ elements ($12289^{10} < 2^{136}$),
//! exact 16-byte encoding for Goldilocks $\F_{p^2}$ elements, and tight bit-packed signed integers
//! for Kane–Nelson projections and PCS leaves.

use talon_math::error::WireError;
use talon_math::field::ext_field::{ExtElem, MAX_EXT_DEG};
use talon_math::field::goldilocks::{
    Gl2, SumcheckRoundDeg3Gl2, UnifiedSumcheckProofGl2, GOLDILOCKS_P,
};
use talon_math::sumcheck::generic::{
    SumcheckProofDeg2, SumcheckRoundDeg2, SumcheckRoundDeg3, UnifiedSumcheckProof,
};
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::pcs_2stage::{
    GlSisNode, GlTail32Opening, GlTail32Round, KestrelCommit, KestrelOpening,
    SumcheckProofDeg2Gl2, SumcheckRoundDeg2Gl2, KESTREL_N_SIS, TAIL_D, TAIL_LEAF_LEN,
};
use crate::{EpochPeregrineProof, PeregrineProof, FALCON_Q};

const MAGIC_PEREGRINE: u8 = 0x52; // 'R'
const MAGIC_EPOCH: u8 = 0x45; // 'E'
const WIRE_VERSION: u8 = 0x01;
const EXT10_BYTES: usize = 17;

/// Encode an `F_{12289^10}` element into exact 17 bytes via base-12289 packing (`12289^10 < 2^136`).
fn write_ext10(w: &mut ByteWriter, e: &ExtElem) {
    // 12289^9 < 2^{122.3} fits in u128; split as acc_lo (u128) + top byte!
    let mut lo: u128 = 0;
    let mut hi: u8 = 0;
    let base: u128 = FALCON_Q as u128;
    for i in (0..10).rev() {
        let c = e.c[i] as u128;
        // (hi * 2^128 + lo) * base + c
        let hi_prod = (hi as u128) * base;
        let (lo_mul, carry_lo) = mul_u128_u16(lo, FALCON_Q as u16);
        let (lo_new, ov) = lo_mul.overflowing_add(c);
        lo = lo_new;
        hi = (hi_prod + (carry_lo as u128) + (ov as u128)) as u8;
    }
    w.write_bytes(&lo.to_le_bytes());
    w.write_u8(hi);
}

#[inline]
fn mul_u128_u16(a: u128, b: u16) -> (u128, u16) {
    let b64 = b as u128;
    let lo64 = (a & 0xFFFF_FFFF_FFFF_FFFF) * b64;
    let hi64 = (a >> 64) * b64 + (lo64 >> 64);
    let res = (lo64 & 0xFFFF_FFFF_FFFF_FFFF) | (hi64 << 64);
    let carry = (hi64 >> 64) as u16;
    (res, carry)
}

#[inline]
fn divmod_u136_u16(lo: u128, hi: u8, d: u16) -> (u128, u8, u16) {
    let d128 = d as u128;
    let q_hi = (hi as u128) / d128;
    let r_hi = (hi as u128) % d128;
    let top64 = (r_hi << 64) | (lo >> 64);
    let q_mid = top64 / d128;
    let r_mid = top64 % d128;
    let bot64 = (r_mid << 64) | (lo & 0xFFFF_FFFF_FFFF_FFFF);
    let q_bot = bot64 / d128;
    let rem = (bot64 % d128) as u16;
    ((q_mid << 64) | q_bot, q_hi as u8, rem)
}

fn read_ext10(r: &mut ByteReader<'_>) -> Result<ExtElem, WireError> {
    let raw = r.read_bytes(EXT10_BYTES)?;
    let mut lo = u128::from_le_bytes(raw[0..16].try_into().unwrap());
    let mut hi = raw[16];
    let mut c = [0u32; MAX_EXT_DEG];
    for slot in c.iter_mut().take(10) {
        let (nlo, nhi, rem) = divmod_u136_u16(lo, hi, FALCON_Q as u16);
        lo = nlo;
        hi = nhi;
        *slot = rem as u32;
    }
    if lo != 0 || hi != 0 {
        return Err(WireError::NonCanonicalFieldElement);
    }
    Ok(ExtElem { c })
}

fn write_gl2(w: &mut ByteWriter, e: &Gl2) {
    w.write_u64(e.c0);
    w.write_u64(e.c1);
}

fn read_gl2(r: &mut ByteReader<'_>) -> Result<Gl2, WireError> {
    let c0 = r.read_u64()?;
    let c1 = r.read_u64()?;
    if c0 >= GOLDILOCKS_P || c1 >= GOLDILOCKS_P {
        return Err(WireError::NonCanonicalFieldElement);
    }
    Ok(Gl2 { c0, c1 })
}

fn write_gl_node(w: &mut ByteWriter, node: &GlSisNode) {
    debug_assert_eq!(node.v.len(), KESTREL_N_SIS);
    for &x in &node.v {
        w.write_u64(x);
    }
}

fn read_gl_node(r: &mut ByteReader<'_>) -> Result<GlSisNode, WireError> {
    let mut v = Vec::with_capacity(KESTREL_N_SIS);
    for _ in 0..KESTREL_N_SIS {
        let x = r.read_u64()?;
        if x >= GOLDILOCKS_P {
            return Err(WireError::NonCanonicalFieldElement);
        }
        v.push(x);
    }
    Ok(GlSisNode { v })
}

fn write_sc_deg2_ext(w: &mut ByteWriter, sc: &SumcheckProofDeg2) {
    w.write_u8(sc.rounds.len() as u8);
    for rd in &sc.rounds {
        write_ext10(w, &rd.g0);
        write_ext10(w, &rd.g2);
    }
    write_ext10(w, &sc.final_a);
    write_ext10(w, &sc.final_b);
}

fn read_sc_deg2_ext(r: &mut ByteReader<'_>) -> Result<SumcheckProofDeg2, WireError> {
    let n = r.read_u8()? as usize;
    if n > 40 {
        return Err(WireError::LengthMismatch { expected: 40, got: n });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg2 {
            g0: read_ext10(r)?,
            g2: read_ext10(r)?,
        });
    }
    Ok(SumcheckProofDeg2 {
        rounds,
        final_a: read_ext10(r)?,
        final_b: read_ext10(r)?,
    })
}

fn write_sc_deg2_gl2(w: &mut ByteWriter, sc: &SumcheckProofDeg2Gl2) {
    w.write_u8(sc.rounds.len() as u8);
    for rd in &sc.rounds {
        write_gl2(w, &rd.g0);
        write_gl2(w, &rd.g2);
    }
    write_gl2(w, &sc.final_a);
    write_gl2(w, &sc.final_b);
}

fn read_sc_deg2_gl2(r: &mut ByteReader<'_>) -> Result<SumcheckProofDeg2Gl2, WireError> {
    let n = r.read_u8()? as usize;
    if n > 40 {
        return Err(WireError::LengthMismatch { expected: 40, got: n });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg2Gl2 {
            g0: read_gl2(r)?,
            g2: read_gl2(r)?,
        });
    }
    Ok(SumcheckProofDeg2Gl2 {
        rounds,
        final_a: read_gl2(r)?,
        final_b: read_gl2(r)?,
    })
}

fn write_unified_ext(w: &mut ByteWriter, sc: &UnifiedSumcheckProof) {
    w.write_u8(sc.rounds.len() as u8);
    for rd in &sc.rounds {
        write_ext10(w, &rd.g0);
        write_ext10(w, &rd.g2);
        write_ext10(w, &rd.g3);
    }
    w.write_u8(sc.final_v.len() as u8);
    for e in &sc.final_v {
        write_ext10(w, e);
    }
}

fn read_unified_ext(r: &mut ByteReader<'_>) -> Result<UnifiedSumcheckProof, WireError> {
    let n = r.read_u8()? as usize;
    if n > 40 {
        return Err(WireError::LengthMismatch { expected: 40, got: n });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg3 {
            g0: read_ext10(r)?,
            g2: read_ext10(r)?,
            g3: read_ext10(r)?,
        });
    }
    let nv = r.read_u8()? as usize;
    if nv > 16 {
        return Err(WireError::LengthMismatch {
            expected: 16,
            got: nv,
        });
    }
    let mut final_v = Vec::with_capacity(nv);
    for _ in 0..nv {
        final_v.push(read_ext10(r)?);
    }
    Ok(UnifiedSumcheckProof { rounds, final_v })
}

fn write_unified_gl2(w: &mut ByteWriter, sc: &UnifiedSumcheckProofGl2) {
    w.write_u8(sc.rounds.len() as u8);
    for rd in &sc.rounds {
        write_gl2(w, &rd.g0);
        write_gl2(w, &rd.g2);
        write_gl2(w, &rd.g3);
    }
    w.write_u8(sc.final_v.len() as u8);
    for e in &sc.final_v {
        write_gl2(w, e);
    }
}

fn read_unified_gl2(r: &mut ByteReader<'_>) -> Result<UnifiedSumcheckProofGl2, WireError> {
    let n = r.read_u8()? as usize;
    if n > 40 {
        return Err(WireError::LengthMismatch { expected: 40, got: n });
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        rounds.push(SumcheckRoundDeg3Gl2 {
            g0: read_gl2(r)?,
            g2: read_gl2(r)?,
            g3: read_gl2(r)?,
        });
    }
    let nv = r.read_u8()? as usize;
    if nv > 16 {
        return Err(WireError::LengthMismatch {
            expected: 16,
            got: nv,
        });
    }
    let mut final_v = Vec::with_capacity(nv);
    for _ in 0..nv {
        final_v.push(read_gl2(r)?);
    }
    Ok(UnifiedSumcheckProofGl2 { rounds, final_v })
}

fn write_kestrel_opening(w: &mut ByteWriter, op: &KestrelOpening) {
    write_gl_node(w, &op.u_z1);
    write_gl_node(w, &op.u_t2);
    write_sc_deg2_ext(w, &op.sc_b1_p0);
    write_sc_deg2_gl2(w, &op.sc_b1_p1);
    write_gl_node(w, &op.u_z2);
    write_gl_node(w, &op.u_w2);
    write_sc_deg2_ext(w, &op.sc_b2_p0);
    write_sc_deg2_gl2(w, &op.sc_b2_p1);

    for e in &op.tail.init_p0 {
        write_ext10(w, e);
    }
    for e in &op.tail.init_p1 {
        write_gl2(w, e);
    }
    w.write_u8(op.tail.rounds.len() as u8);
    for rd in &op.tail.rounds {
        match rd {
            GlTail32Round::BinaryFold {
                c_left,
                u_left_p0,
                u_left_p1,
                u_right_p0_opt,
                u_right_p1_opt,
            } => {
                w.write_u8(0);
                match c_left {
                    Some(n) => {
                        w.write_u8(1);
                        write_gl_node(w, n);
                    }
                    None => w.write_u8(0),
                }
                for e in u_left_p0 {
                    write_ext10(w, e);
                }
                for e in u_left_p1 {
                    write_gl2(w, e);
                }
                match (u_right_p0_opt, u_right_p1_opt) {
                    (Some(rp0), Some(rp1)) => {
                        w.write_u8(1);
                        for e in rp0 {
                            write_ext10(w, e);
                        }
                        for e in rp1 {
                            write_gl2(w, e);
                        }
                    }
                    _ => w.write_u8(0),
                }
            }
            GlTail32Round::NormReset {
                shift,
                c_lo,
                u_lo_p0,
                u_lo_p1,
            } => {
                w.write_u8(1);
                w.write_u8(*shift);
                write_gl_node(w, c_lo);
                for e in u_lo_p0 {
                    write_ext10(w, e);
                }
                for e in u_lo_p1 {
                    write_gl2(w, e);
                }
            }
        }
    }
    w.write_packed_i64_fixed(&op.tail.leaf);
}

fn read_kestrel_opening(r: &mut ByteReader<'_>) -> Result<KestrelOpening, WireError> {
    let u_z1 = read_gl_node(r)?;
    let u_t2 = read_gl_node(r)?;
    let sc_b1_p0 = read_sc_deg2_ext(r)?;
    let sc_b1_p1 = read_sc_deg2_gl2(r)?;
    let u_z2 = read_gl_node(r)?;
    let u_w2 = read_gl_node(r)?;
    let sc_b2_p0 = read_sc_deg2_ext(r)?;
    let sc_b2_p1 = read_sc_deg2_gl2(r)?;

    let mut init_p0 = Vec::with_capacity(TAIL_D);
    for _ in 0..TAIL_D {
        init_p0.push(read_ext10(r)?);
    }
    let mut init_p1 = Vec::with_capacity(TAIL_D);
    for _ in 0..TAIL_D {
        init_p1.push(read_gl2(r)?);
    }
    let n_rds = r.read_u8()? as usize;
    if n_rds > 32 {
        return Err(WireError::LengthMismatch {
            expected: 32,
            got: n_rds,
        });
    }
    let mut rounds = Vec::with_capacity(n_rds);
    for _ in 0..n_rds {
        match r.read_u8()? {
            0 => {
                let c_left = match r.read_u8()? {
                    0 => None,
                    1 => Some(read_gl_node(r)?),
                    t => return Err(WireError::InvalidTag(t)),
                };
                let mut u_left_p0 = Vec::with_capacity(TAIL_D);
                for _ in 0..TAIL_D {
                    u_left_p0.push(read_ext10(r)?);
                }
                let mut u_left_p1 = Vec::with_capacity(TAIL_D);
                for _ in 0..TAIL_D {
                    u_left_p1.push(read_gl2(r)?);
                }
                let (u_right_p0_opt, u_right_p1_opt) = match r.read_u8()? {
                    0 => (None, None),
                    1 => {
                        let mut rp0 = Vec::with_capacity(TAIL_D);
                        for _ in 0..TAIL_D {
                            rp0.push(read_ext10(r)?);
                        }
                        let mut rp1 = Vec::with_capacity(TAIL_D);
                        for _ in 0..TAIL_D {
                            rp1.push(read_gl2(r)?);
                        }
                        (Some(rp0), Some(rp1))
                    }
                    t => return Err(WireError::InvalidTag(t)),
                };
                rounds.push(GlTail32Round::BinaryFold {
                    c_left,
                    u_left_p0,
                    u_left_p1,
                    u_right_p0_opt,
                    u_right_p1_opt,
                });
            }
            1 => {
                let shift = r.read_u8()?;
                let c_lo = read_gl_node(r)?;
                let mut u_lo_p0 = Vec::with_capacity(TAIL_D);
                for _ in 0..TAIL_D {
                    u_lo_p0.push(read_ext10(r)?);
                }
                let mut u_lo_p1 = Vec::with_capacity(TAIL_D);
                for _ in 0..TAIL_D {
                    u_lo_p1.push(read_gl2(r)?);
                }
                rounds.push(GlTail32Round::NormReset {
                    shift,
                    c_lo,
                    u_lo_p0,
                    u_lo_p1,
                });
            }
            t => return Err(WireError::InvalidTag(t)),
        }
    }
    let leaf = r.read_packed_i64_fixed(TAIL_LEAF_LEN)?;
    Ok(KestrelOpening {
        u_z1,
        u_t2,
        sc_b1_p0,
        sc_b1_p1,
        u_z2,
        u_w2,
        sc_b2_p0,
        sc_b2_p1,
        tail: GlTail32Opening {
            init_p0,
            init_p1,
            rounds,
            leaf,
        },
    })
}

impl PeregrineProof {
    /// Canonical compact binary serialization.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(72 * 1024);
        w.write_u8(MAGIC_PEREGRINE);
        w.write_u8(WIRE_VERSION);
        write_gl_node(&mut w, &self.comm_w.root);
        w.write_packed_i64_vec(&self.p_w);
        write_unified_ext(&mut w, &self.sc_p0);
        write_unified_gl2(&mut w, &self.sc_p1);
        write_kestrel_opening(&mut w, &self.kestrel_open);
        w.into_bytes()
    }

    /// Canonical binary deserialization with strict validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VerifyError> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != MAGIC_PEREGRINE {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let root = read_gl_node(&mut r)?;
        let digest = root.digest(b"kestrel_comm_w");
        let comm_w = KestrelCommit { root, digest };
        let p_w = r.read_packed_i64_vec(4096)?;
        let sc_p0 = read_unified_ext(&mut r)?;
        let sc_p1 = read_unified_gl2(&mut r)?;
        let kestrel_open = read_kestrel_opening(&mut r)?;
        r.finish()?;
        Ok(Self {
            comm_w,
            p_w,
            sc_p0,
            sc_p1,
            kestrel_open,
        })
    }
}

impl EpochPeregrineProof {
    /// Canonical compact binary serialization.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_capacity(72 * 1024);
        w.write_u8(MAGIC_EPOCH);
        w.write_u8(WIRE_VERSION);
        write_gl_node(&mut w, &self.comm_w.root);
        w.write_packed_i64_vec(&self.p_w);
        write_unified_ext(&mut w, &self.sc_p0);
        write_unified_gl2(&mut w, &self.sc_p1);
        write_ext10(&mut w, &self.w_ring_eval);
        write_sc_deg2_ext(&mut w, &self.sc_pk_offload);
        write_kestrel_opening(&mut w, &self.kestrel_open);
        w.into_bytes()
    }

    /// Canonical binary deserialization with strict validation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VerifyError> {
        let mut r = ByteReader::new(bytes);
        let magic = r.read_u8()?;
        if magic != MAGIC_EPOCH {
            return Err(WireError::InvalidTag(magic).into());
        }
        let ver = r.read_u8()?;
        if ver != WIRE_VERSION {
            return Err(WireError::InvalidTag(ver).into());
        }
        let root = read_gl_node(&mut r)?;
        let digest = root.digest(b"kestrel_comm_w");
        let comm_w = KestrelCommit { root, digest };
        let p_w = r.read_packed_i64_vec(4096)?;
        let sc_p0 = read_unified_ext(&mut r)?;
        let sc_p1 = read_unified_gl2(&mut r)?;
        let w_ring_eval = read_ext10(&mut r)?;
        let sc_pk_offload = read_sc_deg2_ext(&mut r)?;
        let kestrel_open = read_kestrel_opening(&mut r)?;
        r.finish()?;
        Ok(Self {
            comm_w,
            p_w,
            sc_p0,
            sc_p1,
            w_ring_eval,
            sc_pk_offload,
            kestrel_open,
        })
    }
}
