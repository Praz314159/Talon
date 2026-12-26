//! 64-bit Crandall prime field $q = 2^{64} - 59$, quadratic extension $\F_{q^2}$,
//! dual-prime negacyclic $R_{128}$ NTT, `Challenge128`, and degree-2 sumcheck:
//! - [`arith`]: Base field $\F_q$, $\F_{q^2}$ (`Q64Ext`, `Q64ExtAcc`), Solinas-2 `P2`, and 2-prime CRT.
//! - [`ntt`]: 128-point dual-prime negacyclic NTT (`R128NttPlan`).
//! - [`challenge`]: Admissible weight-32 ternary `Challenge128`.
//! - [`sumcheck`]: Vectorized degree-2 sumcheck over $\F_{q^2}$.

pub mod arith;
pub mod challenge;
pub mod ntt;
pub mod sumcheck;

pub use arith::*;
pub use challenge::*;
pub use ntt::*;
pub use sumcheck::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks::GOLDILOCKS_P;
    use crate::transcript::{FastPrng, Transcript};

    #[test]
    fn test_q64_field_and_ext_and_crt() {
        let mut prng = FastPrng::from_seed(&[0x42; 32], 1);
        for _ in 0..5000 {
            let a = prng.next_u64() % Q64_P;
            let b = prng.next_u64() % Q64_P;
            assert_eq!(
                q_add(a, b),
                (((a as u128) + (b as u128)) % (Q64_P as u128)) as u64
            );
            assert_eq!(
                q_mul(a, b),
                (((a as u128) * (b as u128)) % (Q64_P as u128)) as u64
            );
            if a != 0 {
                assert_eq!(q_mul(a, q_inv(a)), 1);
            }
            let x = Q64Ext { c0: a, c1: b };
            assert_eq!(x.square(), x.mul(x));
            if !x.is_zero() {
                assert_eq!(x.mul(x.inv()), Q64Ext::ONE);
            }
        }
        // Test exact 2-prime CRT for large positive and negative signed 120-bit integers
        for _ in 0..5000 {
            let lo = prng.next_u64() as i128;
            let hi = ((prng.next_u64() % (1u64 << 55)) as i128) - (1i128 << 54);
            let x: i128 = (hi << 64) + lo;
            let r1 = x.rem_euclid(GOLDILOCKS_P as i128) as u64;
            let r2 = x.rem_euclid(P2 as i128) as u64;
            let expected = x.rem_euclid(Q64_P as i128) as u64;
            assert_eq!(crt_p1_p2_to_q(r1, r2), expected);
        }
    }

    #[test]
    fn test_dual_ntt128_and_challenge128_adjoint() {
        let ntt = DualNegacyclicNtt128::new();
        let mut prng = FastPrng::from_seed(&[0x77; 32], 2);
        let mut a = [0u64; R128_D];
        let mut b = [0u64; R128_D];
        for i in 0..R128_D {
            a[i] = prng.next_u64() % Q64_P;
            b[i] = prng.next_u64() % Q64_P;
        }
        let (ap1, ap2) = ntt.precompute_q(&a);
        let got = ntt.mul_full_q(&ap1, &ap2, &b);
        // Schoolbook negacyclic reference
        let mut expected = [0u64; R128_D];
        for i in 0..R128_D {
            for j in 0..R128_D {
                let prod = q_mul(a[i], b[j]);
                if i + j < R128_D {
                    expected[i + j] = q_add(expected[i + j], prod);
                } else {
                    expected[i + j - R128_D] = q_sub(expected[i + j - R128_D], prod);
                }
            }
        }
        assert_eq!(got, expected);

        // Verify Challenge128 operator norm <= 12 and exact adjoint identity
        let mut tr = Transcript::new(b"test_c128");
        let cs = Challenge128::sample_vec(&mut tr, b"c", 4);
        let alpha = challenge_q64_ext_vec(&mut tr, b"alpha", R128_D);
        let x: Vec<i64> = (0..R128_D).map(|i| (i as i64 * 17) - 900).collect();
        for c in &cs {
            assert!(c.operator_norm() <= 12.0);
            let mut cx = [0i64; R128_D];
            c.mac_i64(&mut cx, &x);
            let mut lhs = Q64Ext::ZERO;
            for i in 0..R128_D {
                lhs = lhs.add(alpha[i].scale_i64(cx[i]));
            }
            let adj = c.mul_adjoint_q64_ext(&alpha);
            let mut rhs = Q64Ext::ZERO;
            for i in 0..R128_D {
                rhs = rhs.add(adj[i].scale_i64(x[i]));
            }
            assert_eq!(lhs, rhs);
        }
    }
}
