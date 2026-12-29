//! Safe zero-cost capability tokens for runtime-dispatched AVX-512 kernels.
//!
//! Each token (`Avx512Q64Token`, `Avx512IfmaToken`, `Avx512BwToken`, `Avx512Vbmi2Token`) can only be constructed via
//! `try_new()` after verifying the required x86-64 CPUID feature flags at runtime. All protocol
//! crates (`kestrel-pcs`, `peregrine`, `kestrel-bin`) acquire a token once outside hot loops and
//! invoke SIMD kernels through safe methods, enabling `#![forbid(unsafe_code)]` across every
//! protocol crate with zero runtime overhead.

use crate::field::f2_162::F2_162;
use crate::field::q64::{Q64Ext, R128_D};
use crate::ring::ifma_ntt::IfmaNttPlan128;
use crate::ring::r64_q32::Q32Ext8;
use crate::ring::s648::{Challenge162Signed, I16x8, S648_D, S648_N81, S648PrimeNtt, S648RnsNtt};

#[cfg(target_arch = "x86_64")]
use super::{has_avx512_ifma, has_avx512_ifma_vaes, has_avx512_q64, has_avx512_vaes, x86};

/// Single-prime 648-point `u64` NTT buffer (`81 × 8` lanes).
pub type S648NttU64 = [[u64; 8]; S648_N81];

/// Dual-prime 31-bit Montgomery NTT accumulator pair across `NC` channels.
pub type S648NttPair<const NC: usize> = ([S648NttU64; NC], [S648NttU64; NC]);

/// Borrowed 31-bit Montgomery NTT parameters for exact `S648` convolution chunks.
#[derive(Clone, Copy)]
pub struct S648MontParamsRef<'a> {
    pub p: u64,
    pub pinv: u64,
    pub w6_m: u64,
    pub fwd_l1_m: [u64; 2],
    pub fwd_l2_m: [u64; 4],
    pub w3_m: u64,
    pub r3_fwd_a1_m: &'a [Vec<[u64; 8]>; 4],
    pub r3_fwd_a2_m: &'a [Vec<[u64; 8]>; 4],
}

/// Zero-sized capability token proving at runtime that AVX-512F/DQ/BW/VL + BMI2 are supported.
#[derive(Clone, Copy, Debug)]
pub struct Avx512Q64Token {
    #[cfg(target_arch = "x86_64")]
    _priv: (),
    #[cfg(not(target_arch = "x86_64"))]
    _never: core::convert::Infallible,
}

impl Avx512Q64Token {
    /// Acquire the capability token if the host CPU supports AVX-512F/DQ/BW/VL + BMI2.
    #[inline]
    pub fn try_new() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_q64() {
                return Some(Self { _priv: () });
            }
        }
        None
    }

    #[inline]
    pub fn q64_sparse_leaf_acc(
        self,
        table: &[[u64; 2 * R128_D]],
        ops: &[(u16, u8)],
        out: &mut [u64; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64_sparse_leaf_acc_avx512(table, ops, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (table, ops, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn fold_one_hot_i32(
        self,
        cs_ext: &[[i32; 2 * R128_D]],
        ops: &[(u16, u8)],
        out: &mut [i64; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::fold_one_hot_i32_avx512(cs_ext, ops, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (cs_ext, ops, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64_flat_stream_comb(
        self,
        rk: &[[u8; 16]; 11],
        row_k: usize,
        j_start: usize,
        eq_slice: &[Q64Ext],
        out: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_vaes() {
                unsafe {
                    x86::q64_flat_stream_comb_vaes512(rk, row_k, j_start, eq_slice, out);
                }
                return;
            }
            let aes = crate::aes128::Aes128Key { rk: *rk };
            let mut acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
            let mut poly = [0u64; R128_D];
            for (dj, &ej) in eq_slice.iter().enumerate() {
                if ej.c0 == 0 && ej.c1 == 0 {
                    continue;
                }
                aes.gen_poly_q64(row_k, j_start + dj, &mut poly);
                for i in 0..R128_D {
                    acc[i].add_scaled_u64(ej, poly[i]);
                }
            }
            for i in 0..R128_D {
                out[i] = acc[i].finalize();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rk, row_k, j_start, eq_slice, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn gl_mac_slice(self, acc: &mut [u64], a: &[u64], b: &[u64]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::gl_mac_slice_avx512(acc, a, b);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc, a, b);
            match self._never {}
        }
    }

    #[inline]
    pub fn p2_mac_slice(self, acc: &mut [u64], a: &[u64], b: &[u64]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::p2_mac_slice_avx512(acc, a, b);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc, a, b);
            match self._never {}
        }
    }

    #[inline]
    pub fn gl_mul4_slice(
        self,
        h: &[u64],
        e0: &[u64],
        e1: &[u64],
        e2: &[u64],
        e3: &[u64],
        o0: &mut [u64],
        o1: &mut [u64],
        o2: &mut [u64],
        o3: &mut [u64],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::gl_mul4_slice_avx512(h, e0, e1, e2, e3, o0, o1, o2, o3);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (h, e0, e1, e2, e3, o0, o1, o2, o3);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64ext_negacyclic_conv_dot(
        self,
        a: &[Q64Ext; R128_D],
        b_ext_c0: &[u64; 2 * R128_D],
        b_ext_c1: &[u64; 2 * R128_D],
        target: &[Q64Ext; R128_D],
    ) -> Q64Ext {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64ext_negacyclic_conv_dot_avx512(a, b_ext_c0, b_ext_c1, target)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, b_ext_c0, b_ext_c1, target);
            match self._never {}
        }
    }

    #[inline]
    pub fn shake256_x8_squeeze(self, inputs: [&[u8]; 8], outputs: &mut [&mut [u8]; 8]) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::shake256_x8_squeeze(inputs, outputs);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (inputs, outputs);
            match self._never {}
        }
    }

    #[inline]
    pub fn shake256_x8_32(self, inputs: [&[u8]; 8]) -> [[u8; 32]; 8] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::shake256_x8_32(inputs)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = inputs;
            match self._never {}
        }
    }

    #[inline]
    pub fn q32ext8_eval_row_slots_soa(
        self,
        weights: &[Q32Ext8],
        a_row_soa: &[Q32Ext8],
        row_stride: usize,
    ) -> [Q32Ext8; 8] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_q32ext8_eval_row_slots_soa(weights, a_row_soa, row_stride)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (weights, a_row_soa, row_stride);
            match self._never {}
        }
    }

    #[inline]
    pub fn q32_slot_dot_row(
        self,
        a_row: &[[u32; 64]],
        w_ntt: &[[u32; 64]],
        slot_roots: &[u32; 8],
    ) -> [u32; 64] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_q32_slot_dot_row(a_row, w_ntt, slot_roots)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a_row, w_ntt, slot_roots);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64ext_mul_scalar_64(
        self,
        s: Q64Ext,
        src_c0: &[u64; 64],
        src_c1: &[u64; 64],
        dst_c0: &mut [u64; 64],
        dst_c1: &mut [u64; 64],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64ext_mul_scalar_64_avx512(s, src_c0, src_c1, dst_c0, dst_c1);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (s, src_c0, src_c1, dst_c0, dst_c1);
            match self._never {}
        }
    }

    #[inline]
    pub fn acc_q32_ext8_poly(
        self,
        vals: &[[i64; 4]],
        lim: usize,
        eqp: [u32; 8],
        acc: &mut [[[u64; 8]; 4]; 64],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_acc_q32_ext8_poly(vals, lim, eqp, acc);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (vals, lim, eqp, acc);
            match self._never {}
        }
    }

    #[inline]
    pub fn peregrine_round0_sig_eval(
        self,
        s1_0: &[i64],
        s1_1: &[i64],
        s2_0: &[i64],
        s2_1: &[i64],
        k_0: &[i64],
        k_1: &[i64],
        ht_0: &[Q64Ext],
        ht_1: &[Q64Ext],
        eq_rcoef: &[Q64Ext],
        falcon_q: i64,
    ) -> (i128, i128, i128, Q64Ext, Q64Ext, Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::peregrine_round0_sig_eval_avx512(
                s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef, falcon_q,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef, falcon_q,
            );
            match self._never {}
        }
    }

    #[inline]
    pub fn peregrine_roundk_sig_eval(
        self,
        s1_0: &[Q64Ext],
        s1_1: &[Q64Ext],
        s2_0: &[Q64Ext],
        s2_1: &[Q64Ext],
        k_0: &[Q64Ext],
        k_1: &[Q64Ext],
        ht_0: &[Q64Ext],
        ht_1: &[Q64Ext],
        eq_rcoef: &[Q64Ext],
        falcon_q: u64,
    ) -> (Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::peregrine_roundk_sig_eval_avx512(
                s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef, falcon_q,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef, falcon_q,
            );
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn peregrine_round0_sig_eval_i16(
        self,
        s1_0: &[i16],
        s1_1: &[i16],
        s2_0: &[i16],
        s2_1: &[i16],
        k_0: &[i16],
        k_1: &[i16],
        ht_0: &[Q64Ext],
        ht_1: &[Q64Ext],
        eq_rcoef: &[Q64Ext],
    ) -> (i128, i128, i128, Q64Ext, Q64Ext, Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::peregrine_round0_sig_eval_i16_avx512(
                s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64ext_msb_fold_i16(self, lo: &[i16], hi: &[i16], dst: &mut [Q64Ext], r: Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64ext_msb_fold_i16_avx512(lo, hi, dst, r);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (lo, hi, dst, r);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64ext_msb_fold_i64(self, lo: &[i64], hi: &[i64], dst: &mut [Q64Ext], r: Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64ext_msb_fold_i64_avx512(lo, hi, dst, r);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (lo, hi, dst, r);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64ext_msb_fold_in_place(self, lo: &mut [Q64Ext], hi: &[Q64Ext], r: Q64Ext) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::q64ext_msb_fold_in_place_avx512(lo, hi, r);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (lo, hi, r);
            match self._never {}
        }
    }

    #[inline]
    pub fn adj_t_8cols(
        self,
        aext: &[Q64Ext],
        c0: usize,
        cs_pos: &[[u8; 40]],
        cs_sgn: &[[i8; 40]],
        out_chunk: &mut [Q64Ext],
        ms: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::adj_t_8cols_avx512(aext, c0, cs_pos, cs_sgn, out_chunk, ms);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (aext, c0, cs_pos, cs_sgn, out_chunk, ms);
            match self._never {}
        }
    }

    #[inline]
    pub fn add_alpha_e_row_weights(
        self,
        ae_c0: &[u64; 324],
        ae_c1: &[u64; 324],
        bits: &[usize],
        row_w: &mut [Q64Ext; S648_D],
        u: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::add_alpha_e_row_weights_avx512(ae_c0, ae_c1, bits, row_w, u);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ae_c0, ae_c1, bits, row_w, u);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_mont_dot_ajtai_chunk(
        self,
        n0: S648MontParamsRef<'_>,
        n1: S648MontParamsRef<'_>,
        a_coeffs: &[[i16; S648_D]],
        w1: &[[i64; S648_D]],
        start: usize,
        end: usize,
    ) -> S648NttPair<2> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::s648_mont_dot_ajtai_chunk_avx512(n0, n1, a_coeffs, w1, start, end)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (n0, n1, a_coeffs, w1, start, end);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_mont_dot_ajtai_rank1_chunk(
        self,
        n0: S648MontParamsRef<'_>,
        n1: S648MontParamsRef<'_>,
        a_coeffs: &[[i16; S648_D]],
        w1: &[[i64; S648_D]],
        start: usize,
        end: usize,
    ) -> (S648NttU64, S648NttU64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::s648_mont_dot_ajtai_rank1_chunk_avx512(n0, n1, a_coeffs, w1, start, end)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (n0, n1, a_coeffs, w1, start, end);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_mont_dot_t_chunk<const NC: usize>(
        self,
        n0: S648MontParamsRef<'_>,
        n1: S648MontParamsRef<'_>,
        t_cols: &[[[i16; S648_D]; NC]],
        cs: &[Challenge162Signed],
        start: usize,
        end: usize,
    ) -> S648NttPair<NC> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::s648_mont_dot_t_chunk_avx512(n0, n1, t_cols, cs, start, end)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (n0, n1, t_cols, cs, start, end);
            match self._never {}
        }
    }
    #[inline]
    pub fn unpack_fndsa512_pk(self, payload: &[u8; 896], out: &mut [i16; 512]) -> bool {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::unpack_fndsa512_pk_avx512(payload, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (payload, out);
            match self._never {}
        }
    }

    /// Evaluate one 512-coefficient pair for the compressed-encoding FN-DSA-512 unified-relation
    /// sumcheck (Rounds 2+).
    #[inline]
    pub fn peregrine_fndsa_unified_round2plus_pair(
        self,
        inp: &FndsaUnifiedRound2PairIn<'_>,
    ) -> FndsaUnifiedRound2PairOut {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::peregrine_fndsa_unified_round2plus_pair_avx512(inp)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = inp;
            match self._never {}
        }
    }
}

/// Borrowed 512-coefficient slice bundle for one pair in the compressed-encoding FN-DSA-512
/// unified-relation sumcheck (Rounds 2+).
#[derive(Clone, Copy)]
pub struct FndsaUnifiedRound2PairIn<'a> {
    /// Folded `s1` block halves `(even, odd)`.
    pub s1_0: &'a [Q64Ext; 512],
    pub s1_1: &'a [Q64Ext; 512],
    /// Folded integer quotient `k` block halves `(even, odd)`.
    pub k_0: &'a [Q64Ext; 512],
    pub k_1: &'a [Q64Ext; 512],
    /// Folded sign-bit `sigma` block halves `(even, odd)`.
    pub sg_0: &'a [Q64Ext; 512],
    pub sg_1: &'a [Q64Ext; 512],
    /// Folded compressed-digit `a0` block halves `(even, odd)`.
    pub a0_0: &'a [Q64Ext; 512],
    pub a0_1: &'a [Q64Ext; 512],
    /// Folded compressed-digit `a1` block halves `(even, odd)`.
    pub a1_0: &'a [Q64Ext; 512],
    pub a1_1: &'a [Q64Ext; 512],
    /// Folded compressed-digit `a2` block halves `(even, odd)`.
    pub a2_0: &'a [Q64Ext; 512],
    pub a2_1: &'a [Q64Ext; 512],
    /// Folded ring-adjoint `w_ring` block halves `(even, odd)`.
    pub wr_0: &'a [Q64Ext; 512],
    pub wr_1: &'a [Q64Ext; 512],
    /// Pre-scaled coefficient weights `eq(r_range_coef, j) * delta_t` for `t in 0..4` (`a0, a1, a2, sigma`).
    pub ec2_d0: &'a [Q64Ext; 512],
    pub ec2_d1: &'a [Q64Ext; 512],
    pub ec2_d2: &'a [Q64Ext; 512],
    pub ec2_d3: &'a [Q64Ext; 512],
    /// Coefficient equality table `eq(r_ring_coef, j)`.
    pub eq_rcoef: &'a [Q64Ext; 512],
}

/// Output accumulators for one 512-coefficient pair in the compressed-encoding FN-DSA-512
/// unified-relation sumcheck (Rounds 2+).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FndsaUnifiedRound2PairOut {
    /// Euclidean norm sum `sum_j (s1_j^2 + M_j^2)` evaluated at `X = 0`.
    pub n0: Q64Ext,
    /// Euclidean norm sum `sum_j (s1_j^2 + M_j^2)` evaluated at `X = 2`.
    pub n2: Q64Ext,
    /// Euclidean norm sum `sum_j (s1_j^2 + M_j^2)` evaluated at `X = 3`.
    pub n3: Q64Ext,
    /// Unary compressed-encoding budget sum `sum_j a2_j` evaluated at `X = 0`.
    pub bud0: Q64Ext,
    /// Unary compressed-encoding budget sum `sum_j a2_j` evaluated at `X = 1`.
    pub bud1: Q64Ext,
    /// Digit quadratic-image + sign-bit sumcheck contribution at `X = 0`.
    pub rg0: Q64Ext,
    /// Digit quadratic-image + sign-bit sumcheck contribution at `X = 2`.
    pub rg2: Q64Ext,
    /// Digit quadratic-image + sign-bit sumcheck contribution at `X = 3`.
    pub rg3: Q64Ext,
    /// Linear Falcon ring term `sum_j eq_rcoef[j] * (s1_j - 12289 * k_j)` at `X = 0`.
    pub rl0: Q64Ext,
    /// Linear Falcon ring term `sum_j eq_rcoef[j] * (s1_j - 12289 * k_j)` at `X = 1`.
    pub rl1: Q64Ext,
    /// Bilinear Falcon ring term `sum_j w_ring_j * sigma_j * M_j` at `X = 0`.
    pub rb0: Q64Ext,
    /// Bilinear Falcon ring term `sum_j w_ring_j * sigma_j * M_j` at `X = 2`.
    pub rb2: Q64Ext,
    /// Bilinear Falcon ring term `sum_j w_ring_j * sigma_j * M_j` at `X = 3`.
    pub rb3: Q64Ext,
}

/// Zero-sized capability token proving at runtime that AVX-512BW + VL + VBMI2 (`vpcompressw`) are supported.
#[derive(Clone, Copy, Debug)]
pub struct Avx512Vbmi2Token {
    #[cfg(target_arch = "x86_64")]
    _priv: (),
    #[cfg(not(target_arch = "x86_64"))]
    _never: core::convert::Infallible,
}

impl Avx512Vbmi2Token {
    /// Acquire the capability token if the host CPU supports AVX-512F/BW/VL + VBMI2.
    #[inline]
    pub fn try_new() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if super::has_avx512_vbmi2() {
                return Some(Self { _priv: () });
            }
        }
        None
    }

    /// Branchless `HashToPoint` candidate rejection compaction + centered `mod 12289` for Falcon-512.
    #[inline]
    pub fn compact_h2p_candidates_falcon512(self, xof_bytes: &[u8], out: &mut [i16; 512]) -> usize {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::compact_h2p_candidates_falcon512_avx512(xof_bytes, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (xof_bytes, out);
            match self._never {}
        }
    }
}

/// Zero-sized capability token proving at runtime that AVX-512F/DQ/IFMA/VL are supported.
#[derive(Clone, Copy, Debug)]
pub struct Avx512IfmaToken {
    #[cfg(target_arch = "x86_64")]
    _priv: (),
    #[cfg(not(target_arch = "x86_64"))]
    _never: core::convert::Infallible,
}

impl Avx512IfmaToken {
    /// Acquire the capability token if the host CPU supports AVX-512IFMA (`vpmadd52`).
    #[inline]
    pub fn try_new() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma() {
                return Some(Self { _priv: () });
            }
        }
        None
    }

    #[inline]
    pub fn ifma_stage_zs_col_32b(
        self,
        col: &[i64],
        eq_poly: &[Q64Ext],
        r_i: usize,
        out: &mut [Q64Ext; R128_D],
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_stage_zs_col_32b_avx512(col, eq_poly, r_i, out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (col, eq_poly, r_i, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_i64_small_to_p_128(self, src: &[i64], dst: &mut [u64; R128_D], p: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_i64_small_to_p_128_avx512(src, dst, p)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (src, dst, p);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_ntt128_fwd(self, a: &mut [u64; R128_D], plan: &IfmaNttPlan128) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_ntt128_fwd_avx512(a, plan);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, plan);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_ntt128_inv(self, a: &mut [u64; R128_D], plan: &IfmaNttPlan128) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_ntt128_inv_avx512(a, plan);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a, plan);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_deferred_mac_128(
        self,
        acc_lo: &mut [u64; R128_D],
        acc_hi: &mut [u64; R128_D],
        a: &[u64; R128_D],
        b: &[u64; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_deferred_mac_128_avx512(acc_lo, acc_hi, a, b);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc_lo, acc_hi, a, b);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_reduce_acc_store_128(
        self,
        acc_lo: &[u64; R128_D],
        acc_hi: &[u64; R128_D],
        dst: &mut [u64; R128_D],
        p: u64,
        c: u64,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_reduce_acc_store_128_avx512(acc_lo, acc_hi, dst, p, c);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc_lo, acc_hi, dst, p, c);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_reduce_acc_add_128(
        self,
        acc_lo: &[u64; R128_D],
        acc_hi: &[u64; R128_D],
        dst_mod: &mut [u64; R128_D],
        p: u64,
        c: u64,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_reduce_acc_add_128_avx512(acc_lo, acc_hi, dst_mod, p, c);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc_lo, acc_hi, dst_mod, p, c);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn ifma_accum_subtile(
        self,
        a_plane: &[[u64; R128_D]],
        x_buf: &[[[u64; R128_D]; 2]],
        x_nz: &[[bool; 2]],
        sub_cnt: usize,
        kappa: usize,
        plan: &IfmaNttPlan128,
        acc_mod0: &mut [[u64; R128_D]],
        acc_mod1: Option<&mut [[u64; R128_D]]>,
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_accum_subtile_avx512(
                a_plane, x_buf, x_nz, sub_cnt, kappa, plan, acc_mod0, acc_mod1,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                a_plane, x_buf, x_nz, sub_cnt, kappa, plan, acc_mod0, acc_mod1,
            );
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_i32_b16_to_p_128(
        self,
        src: &[i32],
        dst0: &mut [u64; R128_D],
        dst1: &mut [u64; R128_D],
        p: u64,
    ) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_i32_b16_to_p_128_avx512(src, dst0, dst1, p)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (src, dst0, dst1, p);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_i16_to_p_128(self, src: &[i16], dst: &mut [u64; R128_D], p: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_i16_to_p_128_avx512(src, dst, p)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (src, dst, p);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_i8_to_p_128(self, src: &[i8], dst: &mut [u64; R128_D], p: u64) -> u64 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_i8_to_p_128_avx512(src, dst, p)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (src, dst, p);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_stage_zs_col_i32_b16(
        self,
        col: &[i32],
        eq_poly: &[Q64Ext],
        r_i: usize,
        out0: &mut [Q64Ext; R128_D],
        out1: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_stage_zs_col_i32_b16_avx512(col, eq_poly, r_i, out0, out1);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (col, eq_poly, r_i, out0, out1);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_stage_zs_col_i16(
        self,
        col: &[i16],
        eq_poly: &[Q64Ext],
        r_i: usize,
        out: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_stage_zs_col_i16_avx512(col, eq_poly, r_i, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (col, eq_poly, r_i, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_stage_zs_col_i8(
        self,
        col: &[i8],
        eq_poly: &[Q64Ext],
        r_i: usize,
        out: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_stage_zs_col_i8_avx512(col, eq_poly, r_i, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (col, eq_poly, r_i, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_crt2_to_q_128(
        self,
        r0: &[u64; R128_D],
        r1: &[u64; R128_D],
        dst: &mut [u64; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_crt2_to_q_128_avx512(r0, r1, dst);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (r0, r1, dst);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_crt3_to_q_128(
        self,
        r0: &[u64; R128_D],
        r1: &[u64; R128_D],
        r2: &[u64; R128_D],
        dst: &mut [u64; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_crt3_to_q_128_avx512(r0, r1, r2, dst);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (r0, r1, r2, dst);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_crt3_to_q64ext_128(
        self,
        c0: &[[u64; R128_D]; 3],
        c1: &[[u64; R128_D]; 3],
        dst: &mut [Q64Ext],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_crt3_to_q64ext_128_avx512(c0, c1, dst);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (c0, c1, dst);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64_flat_gen_poly_ifma(
        self,
        rk: &[[u8; 16]; 11],
        row_k: usize,
        j: usize,
        plans: &[IfmaNttPlan128; 3],
        n_primes: usize,
        out: &mut [[u64; R128_D]; 3],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma_vaes() {
                unsafe {
                    x86::q64_flat_gen_poly_ifma_vaes512(rk, row_k, j, plans, n_primes, out);
                }
                return;
            }
            let mut raw = [0u64; R128_D];
            crate::aes128::Aes128Key { rk: *rk }.gen_poly_q64(row_k, j, &mut raw);
            unsafe {
                x86::q64_flat_poly_to_ifma_ntt_avx512(&raw, plans, n_primes, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rk, row_k, j, plans, n_primes, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64_flat_gen_adj_ifma(
        self,
        rk: &[[u8; 16]; 11],
        row_k: usize,
        j: usize,
        plans: &[IfmaNttPlan128; 3],
        out: &mut [[u64; R128_D]; 3],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma_vaes() {
                unsafe {
                    x86::q64_flat_gen_adj_ifma_vaes512(rk, row_k, j, plans, out);
                }
                return;
            }
            let mut raw = [0u64; R128_D];
            crate::aes128::Aes128Key { rk: *rk }.gen_poly_q64(row_k, j, &mut raw);
            let adj = crate::field::q64::negacyclic_adjoint_poly_q(&raw);
            unsafe {
                x86::q64_flat_poly_to_ifma_ntt_avx512(&adj, plans, 3, out);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rk, row_k, j, plans, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn q64_flat_stream_comb_ifma(
        self,
        rk: &[[u8; 16]; 11],
        row_k: usize,
        j_start: usize,
        eq_slice: &[Q64Ext],
        out: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma_vaes() {
                unsafe {
                    x86::q64_flat_stream_comb_ifma_vaes512(rk, row_k, j_start, eq_slice, out);
                }
                return;
            }
            let aes = crate::aes128::Aes128Key { rk: *rk };
            let mut acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
            let mut poly = [0u64; R128_D];
            for (dj, &ej) in eq_slice.iter().enumerate() {
                if ej.c0 == 0 && ej.c1 == 0 {
                    continue;
                }
                aes.gen_poly_q64(row_k, j_start + dj, &mut poly);
                for i in 0..R128_D {
                    acc[i].add_scaled_u64(ej, poly[i]);
                }
            }
            for i in 0..R128_D {
                out[i] = acc[i].finalize();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rk, row_k, j_start, eq_slice, out);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn q64_flat_stream_comb_ifma_2rows(
        self,
        rk: &[[u8; 16]; 11],
        row_k0: usize,
        row_k1: usize,
        j_start: usize,
        eq_slice: &[Q64Ext],
        out0: &mut [Q64Ext; R128_D],
        out1: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma_vaes() {
                unsafe {
                    x86::q64_flat_stream_comb_ifma_2rows_vaes512(
                        rk, row_k0, row_k1, j_start, eq_slice, out0, out1,
                    );
                }
                return;
            }
            self.q64_flat_stream_comb_ifma(rk, row_k0, j_start, eq_slice, out0);
            self.q64_flat_stream_comb_ifma(rk, row_k1, j_start, eq_slice, out1);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rk, row_k0, row_k1, j_start, eq_slice, out0, out1);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn q64_flat_stream_comb_ifma_masked(
        self,
        rk: &[[u8; 16]; 11],
        row_k: usize,
        g_start: usize,
        n_groups: usize,
        active_in_stride: usize,
        stride: usize,
        eq_poly: &[Q64Ext],
        out: &mut [Q64Ext; R128_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_ifma_vaes() {
                unsafe {
                    x86::q64_flat_stream_comb_ifma_masked_vaes512(
                        rk,
                        row_k,
                        g_start,
                        n_groups,
                        active_in_stride,
                        stride,
                        eq_poly,
                        out,
                    );
                }
                return;
            }
            let aes = crate::aes128::Aes128Key { rk: *rk };
            let mut acc = [crate::field::q64::Q64ExtAcc::ZERO; R128_D];
            let mut poly = [0u64; R128_D];
            for g in g_start..(g_start + n_groups) {
                let j_lo = g * stride;
                for d in 0..active_in_stride {
                    let ej = eq_poly[j_lo + d];
                    if ej.c0 == 0 && ej.c1 == 0 {
                        continue;
                    }
                    aes.gen_poly_q64(row_k, j_lo + d, &mut poly);
                    for i in 0..R128_D {
                        acc[i].add_scaled_u64(ej, poly[i]);
                    }
                }
            }
            for i in 0..R128_D {
                out[i] = acc[i].finalize();
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (
                rk,
                row_k,
                g_start,
                n_groups,
                active_in_stride,
                stride,
                eq_poly,
                out,
            );
            match self._never {}
        }
    }

    #[inline]
    pub fn q32ext8_eval_row_slots_soa(
        self,
        weights: &[Q32Ext8],
        a_row_soa: &[Q32Ext8],
        row_stride: usize,
    ) -> [Q32Ext8; 8] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_ifma_q32ext8_eval_row_slots_soa(weights, a_row_soa, row_stride)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (weights, a_row_soa, row_stride);
            match self._never {}
        }
    }

    #[inline]
    pub fn q32_slot_dot_row(
        self,
        a_row: &[[u32; 64]],
        w_ntt: &[[u32; 64]],
        slot_roots: &[u32; 8],
    ) -> [u32; 64] {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_ifma_q32_slot_dot_row(a_row, w_ntt, slot_roots)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a_row, w_ntt, slot_roots);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn s648_a_bar_chunk(
        self,
        a_polys: &[[i16; S648_D]],
        eq_r: &[Q64Ext],
        r_lo: usize,
        r_hi: usize,
        kappa_s: usize,
        k: usize,
        out: &mut [Q64Ext; S648_D],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::avx512_ifma_s648_a_bar_chunk(a_polys, eq_r, r_lo, r_hi, kappa_s, k, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (a_polys, eq_r, r_lo, r_hi, kappa_s, k, out);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_s648_mac_deferred(
        self,
        acc_lo: &mut [[u64; 8]; S648_N81],
        acc_hi: &mut [[u64; 8]; S648_N81],
        a: &[[u64; 8]; S648_N81],
        b: &[[u64; 8]; S648_N81],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_s648_mac_deferred_avx512(acc_lo, acc_hi, a, b);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc_lo, acc_hi, a, b);
            match self._never {}
        }
    }

    #[inline]
    pub fn ifma_s648_reduce_acc(
        self,
        acc_lo: &[[u64; 8]; S648_N81],
        acc_hi: &[[u64; 8]; S648_N81],
        plan: &crate::ring::s648::IfmaNttPlan648,
        out: &mut [[u64; 8]; S648_N81],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86::ifma_s648_reduce_acc_avx512(acc_lo, acc_hi, plan, out);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (acc_lo, acc_hi, plan, out);
            match self._never {}
        }
    }
}

/// Zero-sized capability token proving at runtime that AVX-512BW + VL + BMI2 are supported.
#[derive(Clone, Copy, Debug)]
pub struct Avx512BwToken {
    #[cfg(target_arch = "x86_64")]
    _priv: (),
    #[cfg(not(target_arch = "x86_64"))]
    _never: core::convert::Infallible,
}

impl Avx512BwToken {
    /// Acquire the capability token if the host CPU supports AVX-512BW + VL + BMI2.
    #[inline]
    pub fn try_new() -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            if crate::ring::s648::has_avx512bw() {
                return Some(Self { _priv: () });
            }
        }
        None
    }

    #[inline]
    pub fn s648_z1_col_packed(self, col: &[[u8; S648_N81]], eq: &[F2_162]) -> F2_162 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_z1_col_packed_avx512(col, eq)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (col, eq);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_commit_col_block_f2<const KAPPA_S: usize, const NP: usize>(
        self,
        rns: &S648RnsNtt,
        p_idx: [usize; NP],
        ntt_mont: &[Vec<[I16x8; S648_N81]>; NP],
        w1: &[F2_162],
        r_s: usize,
        j_start: usize,
        n_cols: usize,
    ) -> Vec<[[[i16; S648_D]; KAPPA_S]; NP]> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_commit_col_block_f2_avx512::<KAPPA_S, NP>(
                rns, p_idx, ntt_mont, w1, r_s, j_start, n_cols,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rns, p_idx, ntt_mont, w1, r_s, j_start, n_cols);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_commit_col_block_packed<const KAPPA_S: usize, const NP: usize>(
        self,
        rns: &S648RnsNtt,
        p_idx: [usize; NP],
        ntt_mont: &[Vec<[I16x8; S648_N81]>; NP],
        w1_packed: &[[u8; S648_N81]],
        r_s: usize,
        j_start: usize,
        n_cols: usize,
    ) -> Vec<[[[i16; S648_D]; KAPPA_S]; NP]> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_commit_col_block_packed_avx512::<KAPPA_S, NP>(
                rns, p_idx, ntt_mont, w1_packed, r_s, j_start, n_cols,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (rns, p_idx, ntt_mont, w1_packed, r_s, j_start, n_cols);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_fold_1prime_worker_f2(
        self,
        ntt1: &S648PrimeNtt,
        w1: &[F2_162],
        c_ntt1: &[[I16x8; S648_N81]],
        r_s: usize,
        j_begin: usize,
        j_end: usize,
    ) -> Vec<[I16x8; S648_N81]> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_fold_1prime_worker_f2_avx512(
                ntt1, w1, c_ntt1, r_s, j_begin, j_end,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ntt1, w1, c_ntt1, r_s, j_begin, j_end);
            match self._never {}
        }
    }

    #[inline]
    pub fn s648_fold_1prime_worker_packed(
        self,
        ntt1: &S648PrimeNtt,
        w1_packed: &[[u8; S648_N81]],
        c_ntt1: &[[I16x8; S648_N81]],
        r_s: usize,
        j_begin: usize,
        j_end: usize,
    ) -> Vec<[I16x8; S648_N81]> {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_fold_1prime_worker_packed_avx512(
                ntt1, w1_packed, c_ntt1, r_s, j_begin, j_end,
            )
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ntt1, w1_packed, c_ntt1, r_s, j_begin, j_end);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn s648_fold_1prime_rows_f2(
        self,
        ntt1: &S648PrimeNtt,
        w1: &[F2_162],
        c_ntt1: &[[I16x8; S648_N81]],
        r_s: usize,
        m_s: usize,
        rho_begin: usize,
        rho_end: usize,
        out: &mut [[i64; S648_D]],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_fold_1prime_rows_f2_avx512(
                ntt1, w1, c_ntt1, r_s, m_s, rho_begin, rho_end, out,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ntt1, w1, c_ntt1, r_s, m_s, rho_begin, rho_end, out);
            match self._never {}
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn s648_fold_1prime_rows_packed(
        self,
        ntt1: &S648PrimeNtt,
        w1_packed: &[[u8; S648_N81]],
        c_ntt1: &[[I16x8; S648_N81]],
        r_s: usize,
        m_s: usize,
        rho_begin: usize,
        rho_end: usize,
        out: &mut [[i64; S648_D]],
    ) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            crate::ring::s648::avx512::s648_fold_1prime_rows_packed_avx512(
                ntt1, w1_packed, c_ntt1, r_s, m_s, rho_begin, rho_end, out,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (ntt1, w1_packed, c_ntt1, r_s, m_s, rho_begin, rho_end, out);
            match self._never {}
        }
    }
}
