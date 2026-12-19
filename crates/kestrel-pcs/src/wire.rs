//! Canonical binary wire serialization (`to_bytes()` / `from_bytes()`) for
//! [`Q64SisNode`], [`KestrelCommitment`], and [`KestrelProof`].
//!
//! Every decoded field element is checked for `< Q64_P`, every length is verified against
//! [`KestrelParams`], and trailing/non-zero padding bits are rejected strictly.

use talon_math::error::WireError;
use talon_math::field::q64::{Q64Ext, SumcheckProofDeg2Q64, Q64_P, R128_D};
use talon_math::kn::flat::KN_OUT;
use talon_math::wire::{ByteReader, ByteWriter};

use crate::engine::{
    KestrelCommitment, KestrelParams, KestrelProof, KestrelStageProof, KestrelTailKnReset,
    KestrelTailRoundProof, Q64SisNode,
};
use crate::error::VerifyError;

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
        match (&self.stage1_y, &self.stage1_sc) {
            (Some(y1), Some(sc1)) => {
                w.write_u8(1);
                w.write_packed_i64_fixed(y1);
                sc1.write_to(w);
            }
            _ => w.write_u8(0),
        }

        for st in &self.stages {
            st.u_next.write_to(w);
            w.write_packed_i64_fixed(&st.y_next);
            st.bridge_sc.write_to(w);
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
        let has_s1 = r.read_u8()?;
        let (stage1_y, stage1_sc) = match (has_s1, params.stage1_kn_beta.is_some()) {
            (0, false) => (None, None),
            (1, true) => {
                let y = r.read_packed_i64_fixed(KN_OUT)?;
                let sc = SumcheckProofDeg2Q64::read_from(r, params.mu)?;
                (Some(y), Some(sc))
            }
            (0 | 1, _) => return Err(VerifyError::InvalidDimension("stage1_kn presence mismatch")),
            (tag, _) => return Err(WireError::InvalidTag(tag).into()),
        };

        let mut stages = Vec::with_capacity(params.stages.len());
        for st_p in &params.stages {
            let u_next = Q64SisNode::read_from(r, kappa)?;
            let y_next = r.read_packed_i64_fixed(KN_OUT)?;
            let expected_rounds = (st_p.layout.out_polys * R128_D).trailing_zeros() as usize;
            let bridge_sc = SumcheckProofDeg2Q64::read_from(r, expected_rounds)?;
            stages.push(KestrelStageProof {
                u_next,
                y_next,
                bridge_sc,
            });
        }

        let n_tail = params.tail.arities.len();
        let mut tail_rounds = Vec::with_capacity(n_tail);
        let mut cur_polys = params.tail.tree.n_polys;
        for (idx, &k) in params.tail.arities.iter().enumerate() {
            let mut chunk_nodes = Vec::with_capacity(k - 1);
            for _ in 0..(k - 1) {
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
                    let y = r.read_packed_i64_fixed(KN_OUT)?;
                    let exp_rounds = (cur_polys * R128_D).trailing_zeros() as usize;
                    let sc = SumcheckProofDeg2Q64::read_from(r, exp_rounds)?;
                    Some(KestrelTailKnReset { y, sc })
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
            tail_rounds,
            leaf,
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
}
