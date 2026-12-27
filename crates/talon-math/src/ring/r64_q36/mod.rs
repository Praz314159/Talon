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

    #[test]
    fn test_high8_certified_integer_challenge_tables_and_u192_ball() {
        use crate::field::q64::challenge::{
            COS_SCALE_BITS, Challenge128, cos_256_scale24, sin_256_scale24,
        };

        let scale = (1u64 << COS_SCALE_BITS) as f64;
        // 1. Verify exact quarter-wave integer trig table against high-precision f64 across all 256 angles
        assert_eq!(cos_256_scale24(0), 1 << COS_SCALE_BITS);
        assert_eq!(cos_256_scale24(64), 0);
        assert_eq!(cos_256_scale24(128), -(1 << COS_SCALE_BITS));
        assert_eq!(sin_256_scale24(0), 0);
        assert_eq!(sin_256_scale24(64), 1 << COS_SCALE_BITS);
        assert_eq!(sin_256_scale24(192), -(1 << COS_SCALE_BITS));
        for m in 0..256usize {
            let theta = std::f64::consts::PI * (m as f64) / 128.0;
            let c_err = (cos_256_scale24(m) as f64 - theta.cos() * scale).abs();
            let s_err = (sin_256_scale24(m) as f64 - theta.sin() * scale).abs();
            assert!(c_err < 0.501, "cos_256_scale24({m}) err={c_err}");
            assert!(s_err < 0.501, "sin_256_scale24({m}) err={s_err}");
            assert_eq!(cos_256_scale24((m + 128) & 255), -cos_256_scale24(m));
            assert_eq!(sin_256_scale24((m + 128) & 255), -sin_256_scale24(m));
        }

        // 2. Challenge128: certified integer predicate implies true real ||M_c||_op <= 12.0,
        //    deterministic try_sample_vec, and rejects high-norm candidates.
        let mut tr1 = Transcript::new(b"high8_c128");
        let mut tr2 = Transcript::new(b"high8_c128");
        let c128_a = Challenge128::try_sample_vec(&mut tr1, b"c", 64).expect("sample C128");
        let c128_b = Challenge128::try_sample_vec(&mut tr2, b"c", 64).expect("sample C128");
        for (a, b) in c128_a.iter().zip(c128_b.iter()) {
            assert_eq!(a.nz_idx, b.nz_idx);
            assert_eq!(a.nz_sgn, b.nz_sgn);
            assert!(a.operator_norm_le_12());
            // Independent f64 reference DFT check
            let mut max_norm = 0.0f64;
            for k in 0..64usize {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for t in 0..32 {
                    let theta = std::f64::consts::PI
                        * ((2 * k + 1) * (a.nz_idx[t] as usize)) as f64
                        / 128.0;
                    let s = a.nz_sgn[t] as f64;
                    re += s * theta.cos();
                    im += s * theta.sin();
                }
                max_norm = max_norm.max((re * re + im * im).sqrt());
            }
            assert!(
                max_norm <= 12.0,
                "Challenge128 certified predicate leaked norm={max_norm}"
            );
        }
        let bad_c128 = Challenge128 {
            nz_idx: std::array::from_fn(|i| i as u8),
            nz_sgn: [1i8; 32],
        };
        assert!(!bad_c128.operator_norm_le_12());

        // 3. Challenge64: exact U192 B_{72}\{0} sampling + certified integer ||c||_op <= 14.5 predicate.
        let mut tr3 = Transcript::new(b"high8_c64");
        let mut tr4 = Transcript::new(b"high8_c64");
        let c64_a = Challenge64::try_sample_vec(&mut tr3, b"c", 64).expect("sample C64");
        let c64_b = Challenge64::try_sample_vec(&mut tr4, b"c", 64).expect("sample C64");
        assert_eq!(c64_a, c64_b);
        for c in &c64_a {
            assert!(c.n_terms > 0 && c.n_terms <= R64_D);
            assert!(c.operator_norm_le_bound());
            let mut seen = [false; R64_D];
            let mut l1 = 0u32;
            let mut l2_sq = 0u32;
            for &(pos, val) in c.active_terms() {
                assert!((pos as usize) < R64_D && !seen[pos as usize]);
                seen[pos as usize] = true;
                assert!(matches!(val, -2 | -1 | 1 | 2));
                let av = val.unsigned_abs() as u32;
                l1 += av;
                l2_sq += av * av;
            }
            assert!(l2_sq > 0 && l2_sq <= Challenge64::L2_SQ as u32);
            assert!(l1 <= 66);
            // Independent f64 reference DFT check
            let mut max_norm = 0.0f64;
            for j in 0..32usize {
                let mut re = 0.0f64;
                let mut im = 0.0f64;
                for &(pos, val) in c.active_terms() {
                    let theta = std::f64::consts::PI * ((2 * j + 1) * (pos as usize)) as f64 / 64.0;
                    let v = val as f64;
                    re += v * theta.cos();
                    im += v * theta.sin();
                }
                max_norm = max_norm.max((re * re + im * im).sqrt());
            }
            assert!(
                max_norm <= CHALLENGE64_OP_BOUND_F64,
                "Challenge64 certified predicate leaked norm={max_norm}"
            );
        }
        let mut bad_terms = [(0u8, 0i8); R64_D];
        for i in 0..16 {
            bad_terms[i] = (i as u8, 2i8);
        }
        let bad_c64 = Challenge64 {
            terms: bad_terms,
            n_terms: 16,
        };
        assert!(!bad_c64.operator_norm_le_bound());
    }
}
