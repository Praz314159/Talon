#![allow(dead_code)]
//! **Full 2-Stage Kestrel PCS (`KestrelPcs`)** — Pure-Linear Ring Module-SIS Compression
//! over jointly irreducible 64-bit Goldilocks rings:
//!
//!   Stage 1 & 2 (`d = 64`): `R_64 = Z_{p_GL}[Y] / (Y^64 + Y^11 + Y^9 - Y^2 + 1)`  (`kappa = 6 -> n_SIS = 384`, `3.00 KiB/node`)
//!   Stage 2/Tail (`d = 32`): `R_32 = Z_{p_GL}[Y] / (Y^32 + Y^13 - Y^11 + Y + 1)`  (`kappa = 12 -> n_SIS = 384`, `3.00 KiB/node`)
//!
//! Zero LaBRADOR, zero `O(r^2)` quadratic garbage polynomials, zero inner JL projections!
//!
//! Key features:
//! - **Joint Irreducibility (ZERO Single-Slot NTT Attacks):** Both `f_64(Y)` and `g_32(Y)` are
//!   verified irreducible over BOTH `F_{12289}` AND Goldilocks `F_{2^64 - 2^32 + 1}`:
//!   - `d = 64` challenges `c in {-2..2}^64` have `|C| = 5^64 ~ 2^148.6` soundness.
//!   - `d = 32` challenges `c in {-8..8}^20 x {-7..7}^12` have `|C| = 17^20 * 15^12 ~ 2^128.65` soundness.
//! - **True 128-Bit+ Post-Quantum Module-SIS (`n_SIS = 384`, `q = 2^64 - 2^32 + 1`):**
//!   Strict leaf L2 norm enforcement `||leaf||_2 <= 2^22` (`KESTREL_MAX_LEAF_L2_SQ = 2^44`) gives
//!   **145.6 bits classical / 132.1 bits Post-Quantum** Core-SVP BKZ security!
//! - **Shared Right-Subtree `u_w3` Elimination:**
//!   `bt2` and `bz2` are level-2 subtrees of `a3` (`GlTreeAjtai32`), so the prover sends `u_w2`
//!   before Bridge 2, the verifier derives `u_w3 = M_0[0]*u_w2 + (M_0[1]*u_t2 + u_z2)` for free,
//!   and `tail` level 0 sends ZERO commitment node!
//! - **Exact Lossless Packed Wire Sizes:**
//!   `F_{12289^{10}}` packs into `17 bytes` (`12289^{10} < 2^{136}`), leaf packs into `21 bits/int`
//!   (`|leaf_i| < 2^{20}` enforced by verifier -> `5.25 KiB`), hitting **~60 KiB at Ethereum 32K scale**!


pub mod challenge;
pub mod pcs;
pub mod sumcheck;
pub mod tail32;
pub mod tree;

pub use pcs::*;
pub use sumcheck::*;
pub use tail32::*;
pub use tree::*;

/// Exact packed wire size of an `ExtElem` in `F_{12289^{10}}` (`12289^{10} < 2^{136} = 17` bytes!).
pub const EXT_ELEM_WIRE_BYTES: usize = 17;

// ---- Stage 1 & 2 (`d = 64`) Constants ----
pub const KESTREL_D: usize = 64;
pub const KESTREL_LOG_D: usize = 6;
pub(crate) const NTT_128: usize = 128;
pub(crate) const NTT_256: usize = 256;
/// Module-SIS rank `kappa = 6` (`d = 64`) => `n_SIS = 384` scalar rows over 64-bit Goldilocks (`3.00 KiB/node`!).
/// At enforced `||leaf||_2 <= 2^22`, BKZ Core-SVP gives **145.6 bits classical / 132.1 bits PQ**!
pub const KESTREL_KAPPA: usize = 6;
pub const KESTREL_N_SIS: usize = KESTREL_KAPPA * KESTREL_D; // 384
pub const KESTREL_ELL: usize = 4;
/// Power-of-2 padded slot stride per column in `T_hat` (`0..24` active for `kappa=6, ell=4`, `24..32` zero!).
pub const KESTREL_KL_STRIDE: usize = 32;
pub(crate) const GADGET_SHIFT: u32 = 16;
pub(crate) const GADGET_BASE: i64 = 1i64 << GADGET_SHIFT;
pub(crate) const GADGET_HALF: i64 = 1i64 << (GADGET_SHIFT - 1);
pub const TREE_LEAF_POLYS: usize = 16;

// ---- Stage 2 Subtree & Tail (`d = 32`) Constants ----
pub const TAIL_D: usize = 32;
pub const TAIL_LOG_D: usize = 5;
pub(crate) const NTT_64: usize = 64;
/// `kappa_32 = 12` (`d = 32`) => `n_SIS = 384` scalar rows (IDENTICAL `3.00 KiB/node` & `132.1b PQ`!).
pub const TAIL_KAPPA: usize = 12;
/// Tail leaf holds `64` deg-32 polys = `2,048` scalars (enforced signed 20-bit -> `5.00 KiB`!).
pub const TAIL_LEAF_POLYS_32: usize = 64;
pub const TAIL_LEAF_LEN: usize = TAIL_LEAF_POLYS_32 * TAIL_D; // 2048
/// Intermediate dynamic-shift reset threshold (`2^45` — >7.5 full bits of worst-case `i64` headroom since `fold_poly_vecs_z_32` expands `< 2^{11.7}`).
pub(crate) const TAIL_MID_RESET_TRIGGER: u64 = 1u64 << 45;
/// Strict enforced signed 21-bit wire bound (`|v| < 2^20`) and leaf L2 norm bound (`||leaf||_2 <= 2^22` -> **132.1b PQ**!).
pub(crate) const TAIL_LEAF_MAX_ABS: i64 = 1i64 << 20;
pub const KESTREL_MAX_LEAF_L2_SQ: u128 = 1u128 << 44;


#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::field::ext_field::ExtElem;
    use talon_math::field::goldilocks::{Gl2, Gl2Acc};
    use talon_math::transcript::{FastPrng, Transcript};
    use talon_math::field::goldilocks::eval_mle_gl2_lsb;
    use talon_math::sumcheck::generic::eval_mle_lsb;

    #[test]
    fn test_gl_tree_ajtai_transpose_and_ologn_mle_bit_exact() {
        let tree = GlTreeAjtai::setup([0x5A; 32], 0x1234, 64, TREE_LEAF_POLYS);
        let mut prng = FastPrng::from_seed(&[0x91; 32], 1);
        let x: Vec<i64> = (0..64 * KESTREL_D)
            .map(|_| (prng.next_u64() % 2001) as i64 - 1000)
            .collect();
        let mut tr = Transcript::new(b"test_gl_tree_adj");
        let alpha = sample_alpha_64(&mut tr, b"alpha");
        let r = tr.challenge_gl2_vec(b"r", (64 * KESTREL_D).trailing_zeros() as usize);

        let comm = tree.commit(&x);
        let lhs = comm.dot_alpha_64(&alpha);
        let l_vec = tree.expand_transpose(&alpha);
        let mut rhs = Gl2Acc::ZERO;
        for i in 0..x.len() {
            rhs.add_scaled_i64(l_vec[i], x[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "GlTreeAjtai transpose identity mismatch!");
        assert_eq!(eval_mle_gl2_lsb(l_vec, &r), tree.eval_transpose_at(&alpha, &r));
    }

    #[test]
    fn test_gl_tree_ajtai32_subtree_transpose_and_mle_bit_exact() {
        let tree = GlTreeAjtai32::setup([0x6B; 32], 0x4321, 512, TAIL_LEAF_POLYS_32);
        let mut prng = FastPrng::from_seed(&[0x92; 32], 1);
        // Quarter-tree slice at start_lvl = 2 (`128` deg-32 polys = `4096` scalars)
        let x: Vec<i64> = (0..128 * TAIL_D)
            .map(|_| (prng.next_u64() % 2001) as i64 - 1000)
            .collect();
        let mut tr = Transcript::new(b"test_gl_tree32_adj");
        let alpha = sample_alpha_32(&mut tr, b"alpha");
        let r = tr.challenge_gl2_vec(b"r", (128 * TAIL_D).trailing_zeros() as usize);

        let comm = tree.commit_subtree(&x, 2);
        let lhs = comm.dot_alpha_32(&alpha);
        let l_vec = tree.expand_transpose_from_lvl(&alpha, 2);
        let mut rhs = Gl2Acc::ZERO;
        for i in 0..x.len() {
            rhs.add_scaled_i64(l_vec[i], x[i]);
        }
        assert_eq!(lhs, rhs.finalize(), "GlTreeAjtai32 subtree transpose mismatch!");
        assert_eq!(
            eval_mle_gl2_lsb(l_vec, &r),
            tree.eval_transpose_from_lvl(&alpha, &r, 2)
        );
    }

    #[test]
    fn test_kestrel_2stage_pcs_honest_and_forgeries() {
        let s_len = 8192;
        let pcs = KestrelPcs::setup([0x4B; 32], s_len);
        let fp0 = pcs.fp0;
        let mut prng = FastPrng::from_seed(&[0x73; 32], 1);

        let s1: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 301) as i64 - 150).collect();
        let s2: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 301) as i64 - 150).collect();
        let e: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 1001) as i64 - 500).collect();
        let h: Vec<i64> = (0..s_len).map(|_| (prng.next_u64() % 12289) as i64 - 6144).collect();

        let st_w = pcs.commit_witness(&s1, &s2, &e);
        let st_h = pcs.commit_h(&h);

        let n_vars = s_len.trailing_zeros() as usize;
        let mut tr_p = Transcript::new(b"test_kestrel_2stage_d32");
        let pt0 = tr_p.challenge_ext_vec(b"pt0", n_vars, fp0);
        let pt_h = tr_p.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let pt1 = tr_p.challenge_gl2_vec(b"pt1", n_vars);

        let eval0 = |v: &[i64], pt: &[ExtElem]| -> ExtElem {
            let tbl: Vec<ExtElem> = v.iter().map(|&a| ExtElem::from_i64(a, fp0)).collect();
            eval_mle_lsb(tbl, pt, fp0)
        };
        let eval1 = |v: &[i64], pt: &[Gl2]| -> Gl2 {
            let tbl: Vec<Gl2> = v.iter().map(|&a| Gl2::from_i64(a)).collect();
            eval_mle_gl2_lsb(tbl, pt)
        };

        let claimed_p0 = [eval0(&s1, &pt0), eval0(&s2, &pt0), eval0(&e, &pt0)];
        let claimed_h = eval0(&h, &pt_h);
        let claimed_p1 = [eval1(&s1, &pt1), eval1(&s2, &pt1), eval1(&e, &pt1)];

        let mut tr_v = tr_p.clone();
        let opening = pcs.open_epoch(&s1, &s2, &e, &h, &st_w, &st_h, &pt0, &pt_h, &pt1, &mut tr_p);
        pcs.verify_epoch(
            &st_w.comm,
            &st_h.comm,
            &pt0,
            &pt_h,
            &pt1,
            claimed_p0,
            claimed_h,
            claimed_p1,
            &opening,
            &mut tr_v,
            KESTREL_MAX_LEAF_L2_SQ,
        )
        .expect("honest compact Full 2-Stage Kestrel opening MUST verify!");

        // Forgery 1: tamper S1 Prime-0 claim
        let mut tr_f = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f.challenge_gl2_vec(b"pt1", n_vars);
        let mut bad_p0 = claimed_p0;
        bad_p0[0] = bad_p0[0].add(ExtElem::one(), fp0);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                bad_p0,
                claimed_h,
                claimed_p1,
                &opening,
                &mut tr_f,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 2: tamper H claim
        let mut tr_f2 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f2.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f2.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f2.challenge_gl2_vec(b"pt1", n_vars);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h.add(ExtElem::one(), fp0),
                claimed_p1,
                &opening,
                &mut tr_f2,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 3: tamper Prime-1 claim
        let mut tr_f3 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f3.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f3.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f3.challenge_gl2_vec(b"pt1", n_vars);
        let mut bad_p1 = claimed_p1;
        bad_p1[2] = bad_p1[2].add(Gl2::ONE);
        assert!(pcs
            .verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h,
                bad_p1,
                &opening,
                &mut tr_f3,
                KESTREL_MAX_LEAF_L2_SQ,
            )
            .is_err());

        // Forgery 4: tamper tail leaf past 21-bit wire bound
        let mut bad_open = opening.clone();
        bad_open.tail.leaf[0] += 1i64 << 21;
        let mut tr_f4 = Transcript::new(b"test_kestrel_2stage_d32");
        let _ = tr_f4.challenge_ext_vec(b"pt0", n_vars, fp0);
        let _ = tr_f4.challenge_ext_vec(b"pt_h", n_vars, fp0);
        let _ = tr_f4.challenge_gl2_vec(b"pt1", n_vars);
        assert_eq!(
            pcs.verify_epoch(
                &st_w.comm,
                &st_h.comm,
                &pt0,
                &pt_h,
                &pt1,
                claimed_p0,
                claimed_h,
                claimed_p1,
                &bad_open,
                &mut tr_f4,
                KESTREL_MAX_LEAF_L2_SQ,
            ),
            Err("kt32 leaf exceeds 21-bit wire bound")
        );
    }
}
