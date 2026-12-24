//! 32-bit partial-splitting negacyclic ring $R_{64, q_{32}} = \Z_{q_{32}}\[Y\]/(Y^{64} + 1)$ ($q_{32} = 2^{32} - 527$):
//! - [`field`]: Base field $\F_{q_{32}}$, gadget decomposition, and quartic extension $\F_{q_{32}^4}$.
//! - [`sumcheck`]: Degree-2 sumcheck over $\F_{q_{32}^4}$.
//! - [`ntt`]: 8-slot partial NTT `PartialNtt64Q32` and `SlotAcc64Q32`.
//! - [`k0`]: Degree-8 slot field $\K_0 = \F_{q_{32}^8}$ and $\K_0$ sumcheck.

pub mod field;
pub mod k0;
pub mod ntt;
pub mod sumcheck;

pub use field::*;
pub use k0::*;
pub use ntt::*;
pub use sumcheck::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ring::r64_q36::{R64_D, R64_SLOTS};
    use crate::transcript::{FastPrng, Transcript};

    #[test]
    fn test_q32_field_ntt_and_sumcheck() {
        let ntt = PartialNtt64Q32::new();
        let mut prng = FastPrng::from_seed(&[0x32u8; 32], 1);
        for _ in 0..20 {
            let mut a = [0u32; R64_D];
            let mut b = [0u32; R64_D];
            for i in 0..R64_D {
                a[i] = prng.next_u64() as u32 % Q32_P;
                b[i] = prng.next_u64() as u32 % Q32_P;
            }
            let fast = ntt.mul_coeff(&a, &b);
            let mut slow = [0u32; R64_D];
            for i in 0..R64_D {
                for j in 0..R64_D {
                    let p = q32_mul(a[i], b[j]);
                    if i + j < R64_D {
                        slow[i + j] = q32_add(slow[i + j], p);
                    } else {
                        slow[i + j - R64_D] = q32_sub(slow[i + j - R64_D], p);
                    }
                }
            }
            assert_eq!(fast, slow);

            // Check base-2^8 gadget decomposition mod Q32_P
            let mut digs = [0i64; 4];
            gadget_decompose_q32_b8(a[0], &mut digs);
            let mut rec = 0i64;
            let mut pw = 1i64;
            for &d in &digs {
                assert!(d.abs() <= 128);
                rec += d * pw;
                pw *= 256;
            }
            assert_eq!(q32_from_i64(rec), a[0]);
        }

        // Check 4-bit and 5-bit limb decompositions of Q64_P (including extreme boundaries!)
        let q64 = crate::field::q64::Q64_P;
        let mut test_vals = vec![0u64, 1, q64 - 1, q64 / 2, q64 / 2 + 1];
        for _ in 0..50 {
            test_vals.push(prng.next_u64() % q64);
        }
        for v in test_vals {
            let limbs5 = gadget_decompose_q64_b5(v, q64);
            let mut acc = 0i128;
            let mut pw = 1i128;
            for &l in &limbs5 {
                assert!(l.abs() <= 16);
                acc = (acc + (l as i128) * pw).rem_euclid(q64 as i128);
                pw = (pw * 32).rem_euclid(q64 as i128);
            }
            assert_eq!(acc as u64, v);

            let limbs4 = gadget_decompose_q64_b4(v, q64);
            let mut acc4 = 0i128;
            let mut pw4 = 1i128;
            for &l in &limbs4 {
                assert!(l.abs() <= 8);
                acc4 = (acc4 + (l as i128) * pw4).rem_euclid(q64 as i128);
                pw4 = (pw4 * 16).rem_euclid(q64 as i128);
            }
            assert_eq!(acc4 as u64, v);
        }

        // Sumcheck + wire roundtrip over F_{q_{32}^4}
        let mut tr = Transcript::new(b"sc_q32");
        let n = 512usize;
        let a: Vec<i64> = (0..n).map(|i| ((i as i64 * 13) % 257) - 128).collect();
        let b = challenge_q32_ext4_vec(&mut tr, b"b", n);
        let mut claim = Q32Ext4::ZERO;
        for i in 0..n {
            claim = claim.add(b[i].scale_i64(a[i]));
        }
        let mut tp = Transcript::new(b"sc_q32_run");
        let (proof, rp) = prove_deg2_q32_small(&a, b.clone(), &mut tp, b"sc");
        let mut tv = Transcript::new(b"sc_q32_run");
        let (rv, fa, fb) = verify_deg2_q32(claim, 9, &proof, &mut tv, b"sc").unwrap();
        assert_eq!(rp, rv);
        let eq = build_eq_table_q32_lsb(&rv);
        let mut ea = Q32Ext4::ZERO;
        let mut eb = Q32Ext4::ZERO;
        for i in 0..n {
            ea = ea.add(eq[i].scale_i64(a[i]));
            eb = eb.add(eq[i].mul(b[i]));
        }
        assert_eq!(fa, ea);
        assert_eq!(fb, eb);

        // Check arbitrary-base decomposition (b=41, ell=6)
        let mut digs6 = [0i64; 6];
        for _ in 0..50 {
            let v = (prng.next_u64() as u32) % Q32_P;
            gadget_decompose_q32_base(v, 41, 6, &mut digs6);
            let mut rec = 0i64;
            let mut pw = 1i64;
            for &d in &digs6 {
                assert!(d.abs() <= 20);
                rec += d * pw;
                pw *= 41;
            }
            assert_eq!(q32_from_i64(rec), v);
        }

        // Check exact 8-slot CRT ring isomorphism Psi: R_64 -> K_0^8 (multiplicativity & inverse!)
        for _ in 0..10 {
            let mut a = [0u32; R64_D];
            let mut b = [0u32; R64_D];
            for i in 0..R64_D {
                a[i] = (prng.next_u64() as u32) % Q32_P;
                b[i] = (prng.next_u64() as u32) % Q32_P;
            }
            let prod = ntt.mul_coeff(&a, &b);
            let sa = ntt.r64_to_k0_slots(&a);
            let sb = ntt.r64_to_k0_slots(&b);
            let sp = ntt.r64_to_k0_slots(&prod);
            assert_eq!(ntt.k0_slots_to_r64(&sa), a);
            for s in 0..R64_SLOTS {
                assert_eq!(sa[s].mul(sb[s]), sp[s]);
            }
            // Verify exact K_0-slot constant-term lift: (sum_s L[s] * W[s]).c[0] == <a, b> mod Q32_P!
            let lift = ntt.r64_base_to_k0_lift_slots(&a);
            let mut lift_sum = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                lift_sum = lift_sum.add(lift[s].mul(sb[s]));
            }
            let mut dot = 0u32;
            for i in 0..R64_D {
                dot = q32_add(dot, q32_mul(a[i], b[i]));
            }
            assert_eq!(lift_sum.c[0], dot);
        }

        // Check compressed degree-2 sumcheck over K_0 = F_{q_{32}^8}
        let mut tr8 = Transcript::new(b"sc_k0");
        let a8 = challenge_q32_ext8_vec(&mut tr8, b"a8", 256);
        let b8 = challenge_q32_ext8_vec(&mut tr8, b"b8", 256);
        let mut cl8 = Q32Ext8::ZERO;
        for i in 0..256 {
            cl8 = cl8.add(a8[i].mul(b8[i]));
        }
        let mut tp8 = Transcript::new(b"sc_k0_run");
        let (p8, rp8) = prove_deg2_k0(a8.clone(), b8.clone(), &mut tp8, b"s8");
        let mut tv8 = Transcript::new(b"sc_k0_run");
        let (rv8, fa8, fcl8) = verify_deg2_k0(cl8, 8, &p8, &mut tv8, b"s8").unwrap();
        assert_eq!(rp8, rv8);
        let eq8 = build_eq_table_q32_ext8_lsb(&rv8);
        let mut ea8 = Q32Ext8::ZERO;
        let mut eb8 = Q32Ext8::ZERO;
        for i in 0..256 {
            ea8 = ea8.add(eq8[i].mul(a8[i]));
            eb8 = eb8.add(eq8[i].mul(b8[i]));
        }
        assert_eq!(fa8, ea8);
        assert_eq!(fa8.mul(eb8), fcl8);
    }
}
