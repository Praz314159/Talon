//! 36-bit partial-splitting negacyclic ring $R_{64, q_{36}} = \Z_{q_{36}}\[Y\]/(Y^{64} + 1)$ ($q_{36} = 2^{36} - 399$):
//! - [`field`]: Base field $\F_{q_{36}}$, gadget helpers, and quartic extension $\F_{q_{36}^4}$.
//! - [`sumcheck`]: Degree-2 sumcheck over $\F_{q_{36}^4}$.
//! - [`ntt`]: 8-slot partial NTT `PartialNtt64Q36` and `SlotAcc64`.
//! - [`challenge`]: Uniform $\ell_2^2 \le 72$ ball-sampled 128-bit `Challenge64`.

pub mod challenge;
pub mod field;
pub mod ntt;
pub mod sumcheck;

pub use challenge::*;
pub use field::*;
pub use ntt::*;
pub use sumcheck::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::{FastPrng, Transcript};
    use crate::wire::{ByteReader, ByteWriter};

    #[test]
    fn test_q36_field_and_ext4_wire() {
        let mut prng = FastPrng::from_seed(&[0x36u8; 32], 1);
        for _ in 0..200 {
            let a = prng.next_u64() % Q36_P;
            let b = prng.next_u64() % Q36_P;
            assert_eq!(
                q36_mul(a, b),
                (((a as u128) * (b as u128)) % (Q36_P as u128)) as u64
            );
            if a != 0 {
                assert_eq!(q36_mul(a, q36_inv(a)), 1);
            }
            let mut digs = [0i64; 4];
            gadget_decompose_q36_b9(a, &mut digs);
            let mut rec = 0i128;
            let mut pw = 1i128;
            for &d in &digs {
                assert!(d.abs() <= 256);
                rec += (d as i128) * pw;
                pw *= 512;
            }
            assert_eq!(q36_from_i128(rec), a);
        }

        // Q36Ext4 wire roundtrip and multiplication associativity
        let mut tr = Transcript::new(b"test_q36_ext4");
        let x = challenge_q36_ext4(&mut tr, b"x");
        let y = challenge_q36_ext4(&mut tr, b"y");
        let z = challenge_q36_ext4(&mut tr, b"z");
        assert_eq!(x.mul(y).mul(z), x.mul(y.mul(z)));
        assert_eq!(x.mul(y), y.mul(x));

        let mut w = ByteWriter::new();
        x.write_to(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), Q36Ext4::WIRE_BYTES);
        let mut r = ByteReader::new(&bytes);
        let x_dec = Q36Ext4::read_from(&mut r).unwrap();
        r.finish().unwrap();
        assert_eq!(x_dec, x);
    }

    #[test]
    fn test_partial_ntt_r64_exact_schoolbook() {
        let ntt = PartialNtt64Q36::new();
        let mut prng = FastPrng::from_seed(&[0x64u8; 32], 2);
        for _ in 0..20 {
            let mut a = [0u64; R64_D];
            let mut b = [0u64; R64_D];
            for i in 0..R64_D {
                a[i] = prng.next_u64() % Q36_P;
                b[i] = prng.next_u64() % Q36_P;
            }
            // Roundtrip forward -> inverse
            let mut rt = a;
            ntt.forward(&mut rt);
            ntt.inverse(&mut rt);
            assert_eq!(rt, a);

            // Exact negacyclic product vs schoolbook
            let fast = ntt.mul_coeff(&a, &b);
            let mut slow = [0u64; R64_D];
            for i in 0..R64_D {
                for j in 0..R64_D {
                    let p = q36_mul(a[i], b[j]);
                    if i + j < R64_D {
                        slow[i + j] = q36_add(slow[i + j], p);
                    } else {
                        slow[i + j - R64_D] = q36_sub(slow[i + j - R64_D], p);
                    }
                }
            }
            assert_eq!(fast, slow);
        }
    }

    #[test]
    fn test_challenge64_and_sumcheck_q36() {
        let mut tr = Transcript::new(b"test_c64");
        let cs = Challenge64::sample_vec(&mut tr, b"c", 8);
        let ntt = PartialNtt64Q36::new();
        let mut prng = FastPrng::from_seed(&[0x99u8; 32], 3);
        let mut src_i64 = [0i64; R64_D];
        let mut src_q36 = [0u64; R64_D];
        for i in 0..R64_D {
            src_i64[i] = ((prng.next_u64() % 257) as i64) - 128;
            src_q36[i] = q36_from_i64(src_i64[i]);
        }
        for c in &cs {
            assert!(c.operator_norm() <= CHALLENGE64_OP_BOUND_F64);
            let l2_sq: i32 = c
                .active_terms()
                .iter()
                .map(|&(_, v)| (v as i32) * (v as i32))
                .sum();
            assert!(l2_sq <= Challenge64::L2_SQ as i32);
            let mut dst_i64 = [0i64; R64_D];
            c.mac_i64(&mut dst_i64, &src_i64);
            let mut dst_q36 = [0u64; R64_D];
            c.mac_q36(&mut dst_q36, &src_q36);
            let prod_ntt = ntt.mul_coeff(&c.to_q36_poly(), &src_q36);
            for i in 0..R64_D {
                assert_eq!(q36_from_i64(dst_i64[i]), dst_q36[i]);
                assert_eq!(dst_q36[i], prod_ntt[i]);
            }
        }

        // Degree-2 sumcheck roundtrip over F_{q36^4}
        let n = 1024usize;
        let a: Vec<i64> = (0..n).map(|i| ((i as i64 * 17) % 257) - 128).collect();
        let b: Vec<Q36Ext4> = challenge_q36_ext4_vec(&mut tr, b"b", n);
        let mut claim = Q36Ext4::ZERO;
        for i in 0..n {
            claim = claim.add(b[i].scale_i64(a[i]));
        }
        let mut tr_p = Transcript::new(b"sc_q36");
        let (proof, r_p) = prove_deg2_q36_small(&a, b.clone(), &mut tr_p, b"sc");
        let mut tr_v = Transcript::new(b"sc_q36");
        let (r_v, fa, fb) = verify_deg2_q36(claim, 10, &proof, &mut tr_v, b"sc").unwrap();
        assert_eq!(r_p, r_v);
        let eq = build_eq_table_q36_lsb(&r_v);
        let mut exp_a = Q36Ext4::ZERO;
        let mut exp_b = Q36Ext4::ZERO;
        for i in 0..n {
            exp_a = exp_a.add(eq[i].scale_i64(a[i]));
            exp_b = exp_b.add(eq[i].mul(b[i]));
        }
        assert_eq!(fa, exp_a);
        assert_eq!(fb, exp_b);

        // Wire roundtrip of sumcheck proof
        let mut w = ByteWriter::new();
        proof.write_to(&mut w);
        let bytes = w.into_bytes();
        assert_eq!(bytes.len(), proof.wire_bytes());
        let mut rdr = ByteReader::new(&bytes);
        let dec = SumcheckProofDeg2Q36::read_from(&mut rdr, 10).unwrap();
        rdr.finish().unwrap();
        assert_eq!(dec, proof);
    }
}
