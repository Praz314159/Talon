//! Bit-exact negacyclic power-of-2 NTT (N = 512 and N = 1024) over 14-16-bit primes
//! with ARM64 NEON (`vqrdmulhq_s32`), x86-64 AVX-512F (16-lane Barrett), and portable fallback.

use crate::field::ext_field::{center_u32, mod_inv_const, mod_pow_const};

#[derive(Clone, Debug)]
pub struct NttPlan {
    pub q: u32,
    pub n: usize,
    pub log_n: usize,
    pub n_inv: u32,
    pub q_inv_31: i32,
    /// Bit-reversed forward twiddles w\[k\] in [0, q)
    pub fwd_w: Vec<i32>,
    /// Precomputed round(w\[k\] * 2^31 / q) for single-cycle NEON `vqrdmulhq_s32`
    pub fwd_w_bar: Vec<i32>,
    /// Gentleman-Sande inverse twiddles
    pub inv_w: Vec<i32>,
    pub inv_w_bar: Vec<i32>,
}

fn bitrev(mut x: usize, log_n: usize) -> usize {
    let mut r = 0;
    for _ in 0..log_n {
        r = (r << 1) | (x & 1);
        x >>= 1;
    }
    r
}

fn find_primitive_2n_root(q: u32, n: usize) -> u64 {
    let q64 = q as u64;
    let exp = (q64 - 1) / (2 * n as u64);
    for g in 2..q64 {
        let psi = mod_pow_const(g, exp, q64);
        if mod_pow_const(psi, n as u64, q64) == q64 - 1 {
            return psi;
        }
    }
    panic!("no primitive 2n-th root for q={q}, n={n}");
}

impl NttPlan {
    pub fn new(q: u32, n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 8);
        let log_n = n.trailing_zeros() as usize;
        let q64 = q as u64;
        let psi = find_primitive_2n_root(q, n);
        let psi_inv = mod_inv_const(psi, q64);

        let mut fwd_w = vec![0i32; n];
        let mut fwd_w_bar = vec![0i32; n];
        let mut inv_w = vec![0i32; n];
        let mut inv_w_bar = vec![0i32; n];

        let mut cur = 1u64;
        let mut cur_inv = 1u64;
        for i in 0..n {
            let r = bitrev(i, log_n);
            fwd_w[r] = cur as i32;
            fwd_w_bar[r] = ((((cur as u128) << 31) + (q64 as u128 / 2)) / (q64 as u128)) as i32;
            inv_w[r] = cur_inv as i32;
            inv_w_bar[r] = ((((cur_inv as u128) << 31) + (q64 as u128 / 2)) / (q64 as u128)) as i32;
            cur = (cur * psi) % q64;
            cur_inv = (cur_inv * psi_inv) % q64;
        }

        let n_inv = mod_inv_const(n as u64, q64) as u32;
        let q_inv_31 = (((1u64 << 31) + q64 / 2) / q64) as i32;

        Self {
            q,
            n,
            log_n,
            n_inv,
            q_inv_31,
            fwd_w,
            fwd_w_bar,
            inv_w,
            inv_w_bar,
        }
    }

    #[inline]
    fn barrett_scalar(&self, a: i32) -> i32 {
        let q = self.q as i64;
        let t = (((a as i64) * (self.q_inv_31 as i64)) + (1i64 << 30)) >> 31;
        (a as i64 - t * q) as i32
    }

    #[inline]
    fn mulmod_scalar(&self, a: i32, w: i32, w_bar: i32) -> i32 {
        let t = (((a as i64) * (w_bar as i64)) + (1i64 << 30)) >> 31;
        ((a as i64) * (w as i64) - t * (self.q as i64)) as i32
    }

    /// Forward Cooley-Tukey negacyclic NTT (output in bit-reversed slot order, centered/small mod q).
    pub fn forward(&self, a: &mut [i32]) {
        debug_assert_eq!(a.len(), self.n);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            self.forward_neon(a);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if self.n >= 32 && std::arch::is_x86_feature_detected!("avx512f") {
                unsafe {
                    self.forward_avx512(a);
                }
                return;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.forward_scalar(a);
    }

    #[allow(dead_code)]
    fn forward_scalar(&self, a: &mut [i32]) {
        let n = self.n;
        let mut k = 1usize;
        let mut len = n >> 1;
        while len >= 1 {
            let mut start = 0;
            while start < n {
                let w = self.fwd_w[k];
                let wb = self.fwd_w_bar[k];
                k += 1;
                for j in start..(start + len) {
                    let u = a[j];
                    let t = self.mulmod_scalar(a[j + len], w, wb);
                    a[j] = u + t;
                    a[j + len] = u - t;
                }
                start += 2 * len;
            }
            if len == 64 || len == 16 || len == 4 || len == 1 {
                for v in a.iter_mut() {
                    *v = self.barrett_scalar(*v);
                }
            }
            len >>= 1;
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn forward_neon(&self, a: &mut [i32]) {
        use std::arch::aarch64::*;
        unsafe {
            let n = self.n;
            let vq = vdupq_n_s32(self.q as i32);
            let vq_inv = vdupq_n_s32(self.q_inv_31);
            let ptr = a.as_mut_ptr();

            let mut k = 1usize;
            let mut len = n >> 1;
            while len >= 4 {
                let mut start = 0;
                while start < n {
                    let vw = vdupq_n_s32(self.fwd_w[k]);
                    let vwb = vdupq_n_s32(self.fwd_w_bar[k]);
                    k += 1;
                    let mut j = start;
                    while j < start + len {
                        let u = vld1q_s32(ptr.add(j));
                        let v = vld1q_s32(ptr.add(j + len));
                        let t_hi = vqrdmulhq_s32(v, vwb);
                        let t = vmlsq_s32(vmulq_s32(v, vw), t_hi, vq);
                        vst1q_s32(ptr.add(j), vaddq_s32(u, t));
                        vst1q_s32(ptr.add(j + len), vsubq_s32(u, t));
                        j += 4;
                    }
                    start += 2 * len;
                }
                if len == 64 || len == 16 || len == 4 {
                    let mut i = 0;
                    while i < n {
                        let x = vld1q_s32(ptr.add(i));
                        let t = vqrdmulhq_s32(x, vq_inv);
                        vst1q_s32(ptr.add(i), vmlsq_s32(x, t, vq));
                        i += 4;
                    }
                }
                len >>= 1;
            }
            // len = 2
            let mut start = 0;
            while start < n {
                let w0 = self.fwd_w[k];
                let wb0 = self.fwd_w_bar[k];
                let w1 = self.fwd_w[k + 1];
                let wb1 = self.fwd_w_bar[k + 1];
                k += 2;
                let u_arr = [
                    *ptr.add(start),
                    *ptr.add(start + 1),
                    *ptr.add(start + 4),
                    *ptr.add(start + 5),
                ];
                let v_arr = [
                    *ptr.add(start + 2),
                    *ptr.add(start + 3),
                    *ptr.add(start + 6),
                    *ptr.add(start + 7),
                ];
                let w_arr = [w0, w0, w1, w1];
                let wb_arr = [wb0, wb0, wb1, wb1];
                let u = vld1q_s32(u_arr.as_ptr());
                let v = vld1q_s32(v_arr.as_ptr());
                let vw = vld1q_s32(w_arr.as_ptr());
                let vwb = vld1q_s32(wb_arr.as_ptr());
                let t_hi = vqrdmulhq_s32(v, vwb);
                let t = vmlsq_s32(vmulq_s32(v, vw), t_hi, vq);
                let mut s_arr = [0i32; 4];
                let mut d_arr = [0i32; 4];
                vst1q_s32(s_arr.as_mut_ptr(), vaddq_s32(u, t));
                vst1q_s32(d_arr.as_mut_ptr(), vsubq_s32(u, t));
                *ptr.add(start) = s_arr[0];
                *ptr.add(start + 1) = s_arr[1];
                *ptr.add(start + 2) = d_arr[0];
                *ptr.add(start + 3) = d_arr[1];
                *ptr.add(start + 4) = s_arr[2];
                *ptr.add(start + 5) = s_arr[3];
                *ptr.add(start + 6) = d_arr[2];
                *ptr.add(start + 7) = d_arr[3];
                start += 8;
            }
            // len = 1
            start = 0;
            while start < n {
                let vw = vld1q_s32(self.fwd_w.as_ptr().add(k));
                let vwb = vld1q_s32(self.fwd_w_bar.as_ptr().add(k));
                k += 4;
                let pairs = vld2q_s32(ptr.add(start));
                let t_hi = vqrdmulhq_s32(pairs.1, vwb);
                let t = vmlsq_s32(vmulq_s32(pairs.1, vw), t_hi, vq);
                let s = vaddq_s32(pairs.0, t);
                let d = vsubq_s32(pairs.0, t);
                let s_red = vmlsq_s32(s, vqrdmulhq_s32(s, vq_inv), vq);
                let d_red = vmlsq_s32(d, vqrdmulhq_s32(d, vq_inv), vq);
                vst2q_s32(ptr.add(start), int32x4x2_t(s_red, d_red));
                start += 8;
            }
        }
    }

    /// 16-lane x86-64 AVX-512F forward negacyclic NTT (100% bit-exact to `forward_scalar`).
    /// Uses widening 64-bit `_mm512_mul_epi32` Barrett quotients across all 16 lanes and
    /// `_mm512_permutex2var_epi32` for full-width butterflies all the way down to `len = 1`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn forward_avx512(&self, a: &mut [i32]) {
        use std::arch::x86_64::*;

        macro_rules! mulhi31_avx512 {
            ($v:expr, $vwb:expr, $vhalf:expr) => {{
                let even = _mm512_mul_epi32($v, $vwb);
                let v_odd = _mm512_srli_epi64::<32>($v);
                let wb_odd = _mm512_srli_epi64::<32>($vwb);
                let odd = _mm512_mul_epi32(v_odd, wb_odd);
                let even_q = _mm512_srai_epi64::<31>(_mm512_add_epi64(even, $vhalf));
                let odd_q = _mm512_srai_epi64::<31>(_mm512_add_epi64(odd, $vhalf));
                _mm512_mask_mov_epi32(even_q, 0xAAAA, _mm512_slli_epi64::<32>(odd_q))
            }};
        }

        macro_rules! mulmod_avx512 {
            ($v:expr, $vw:expr, $vwb:expr, $vq:expr, $vhalf:expr) => {{
                let t_hi = mulhi31_avx512!($v, $vwb, $vhalf);
                _mm512_sub_epi32(_mm512_mullo_epi32($v, $vw), _mm512_mullo_epi32(t_hi, $vq))
            }};
        }

        macro_rules! barrett_avx512 {
            ($x:expr, $vq_inv:expr, $vq:expr, $vhalf:expr) => {{
                let t_hi = mulhi31_avx512!($x, $vq_inv, $vhalf);
                _mm512_sub_epi32($x, _mm512_mullo_epi32(t_hi, $vq))
            }};
        }

        unsafe {
            let n = self.n;
            let vq = _mm512_set1_epi32(self.q as i32);
            let vq_inv = _mm512_set1_epi32(self.q_inv_31);
            let vhalf = _mm512_set1_epi64(1i64 << 30);
            let ptr = a.as_mut_ptr();

            let mut k = 1usize;
            let mut len = n >> 1;
            while len >= 16 {
                let mut start = 0;
                while start < n {
                    let vw = _mm512_set1_epi32(self.fwd_w[k]);
                    let vwb = _mm512_set1_epi32(self.fwd_w_bar[k]);
                    k += 1;
                    let mut j = start;
                    while j < start + len {
                        let u = _mm512_loadu_epi32(ptr.add(j));
                        let v = _mm512_loadu_epi32(ptr.add(j + len));
                        let t = mulmod_avx512!(v, vw, vwb, vq, vhalf);
                        _mm512_storeu_epi32(ptr.add(j), _mm512_add_epi32(u, t));
                        _mm512_storeu_epi32(ptr.add(j + len), _mm512_sub_epi32(u, t));
                        j += 16;
                    }
                    start += 2 * len;
                }
                if len == 64 || len == 16 {
                    let mut i = 0;
                    while i < n {
                        let x = _mm512_loadu_epi32(ptr.add(i));
                        _mm512_storeu_epi32(ptr.add(i), barrett_avx512!(x, vq_inv, vq, vhalf));
                        i += 16;
                    }
                }
                len >>= 1;
            }

            // len = 8 (two 8-wide butterflies packed into one 16-lane AVX-512 register)
            let mut start = 0;
            while start < n {
                let w0 = self.fwd_w[k];
                let wb0 = self.fwd_w_bar[k];
                let w1 = self.fwd_w[k + 1];
                let wb1 = self.fwd_w_bar[k + 1];
                k += 2;
                let w_arr = [
                    w0, w0, w0, w0, w0, w0, w0, w0, w1, w1, w1, w1, w1, w1, w1, w1,
                ];
                let wb_arr = [
                    wb0, wb0, wb0, wb0, wb0, wb0, wb0, wb0, wb1, wb1, wb1, wb1, wb1, wb1, wb1, wb1,
                ];
                let vw = _mm512_loadu_epi32(w_arr.as_ptr());
                let vwb = _mm512_loadu_epi32(wb_arr.as_ptr());

                let u0 = _mm256_loadu_si256(ptr.add(start) as *const __m256i);
                let v0 = _mm256_loadu_si256(ptr.add(start + 8) as *const __m256i);
                let u1 = _mm256_loadu_si256(ptr.add(start + 16) as *const __m256i);
                let v1 = _mm256_loadu_si256(ptr.add(start + 24) as *const __m256i);
                let u = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u0), u1);
                let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(v0), v1);

                let t = mulmod_avx512!(v, vw, vwb, vq, vhalf);
                let s = _mm512_add_epi32(u, t);
                let d = _mm512_sub_epi32(u, t);

                _mm256_storeu_si256(
                    ptr.add(start) as *mut __m256i,
                    _mm512_extracti64x4_epi64::<0>(s),
                );
                _mm256_storeu_si256(
                    ptr.add(start + 8) as *mut __m256i,
                    _mm512_extracti64x4_epi64::<0>(d),
                );
                _mm256_storeu_si256(
                    ptr.add(start + 16) as *mut __m256i,
                    _mm512_extracti64x4_epi64::<1>(s),
                );
                _mm256_storeu_si256(
                    ptr.add(start + 24) as *mut __m256i,
                    _mm512_extracti64x4_epi64::<1>(d),
                );
                start += 32;
            }

            // len = 4 (four 4-wide butterflies per 32 elements + fused Barrett reduction)
            const IDX_U4: [i32; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
            const IDX_V4: [i32; 16] = [4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23, 28, 29, 30, 31];
            const SCAT_LO4: [i32; 16] = [0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23];
            const SCAT_HI4: [i32; 16] =
                [8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31];
            let iu4 = _mm512_loadu_epi32(IDX_U4.as_ptr());
            let iv4 = _mm512_loadu_epi32(IDX_V4.as_ptr());
            let slo4 = _mm512_loadu_epi32(SCAT_LO4.as_ptr());
            let shi4 = _mm512_loadu_epi32(SCAT_HI4.as_ptr());
            start = 0;
            while start < n {
                let (w0, w1, w2, w3) = (
                    self.fwd_w[k],
                    self.fwd_w[k + 1],
                    self.fwd_w[k + 2],
                    self.fwd_w[k + 3],
                );
                let (wb0, wb1, wb2, wb3) = (
                    self.fwd_w_bar[k],
                    self.fwd_w_bar[k + 1],
                    self.fwd_w_bar[k + 2],
                    self.fwd_w_bar[k + 3],
                );
                k += 4;
                let w_arr = [
                    w0, w0, w0, w0, w1, w1, w1, w1, w2, w2, w2, w2, w3, w3, w3, w3,
                ];
                let wb_arr = [
                    wb0, wb0, wb0, wb0, wb1, wb1, wb1, wb1, wb2, wb2, wb2, wb2, wb3, wb3, wb3, wb3,
                ];
                let vw = _mm512_loadu_epi32(w_arr.as_ptr());
                let vwb = _mm512_loadu_epi32(wb_arr.as_ptr());

                let lo = _mm512_loadu_epi32(ptr.add(start));
                let hi = _mm512_loadu_epi32(ptr.add(start + 16));
                let u = _mm512_permutex2var_epi32(lo, iu4, hi);
                let v = _mm512_permutex2var_epi32(lo, iv4, hi);
                let t = mulmod_avx512!(v, vw, vwb, vq, vhalf);
                let s = barrett_avx512!(_mm512_add_epi32(u, t), vq_inv, vq, vhalf);
                let d = barrett_avx512!(_mm512_sub_epi32(u, t), vq_inv, vq, vhalf);
                _mm512_storeu_epi32(ptr.add(start), _mm512_permutex2var_epi32(s, slo4, d));
                _mm512_storeu_epi32(ptr.add(start + 16), _mm512_permutex2var_epi32(s, shi4, d));
                start += 32;
            }

            // len = 2 (eight 2-wide butterflies per 32 elements)
            const IDX_U2: [i32; 16] = [0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 28, 29];
            const IDX_V2: [i32; 16] = [2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 26, 27, 30, 31];
            const SCAT_LO2: [i32; 16] = [0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23];
            const SCAT_HI2: [i32; 16] =
                [8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31];
            let iu2 = _mm512_loadu_epi32(IDX_U2.as_ptr());
            let iv2 = _mm512_loadu_epi32(IDX_V2.as_ptr());
            let slo2 = _mm512_loadu_epi32(SCAT_LO2.as_ptr());
            let shi2 = _mm512_loadu_epi32(SCAT_HI2.as_ptr());
            start = 0;
            while start < n {
                let mut w_arr = [0i32; 16];
                let mut wb_arr = [0i32; 16];
                for m in 0..8 {
                    w_arr[2 * m] = self.fwd_w[k + m];
                    w_arr[2 * m + 1] = self.fwd_w[k + m];
                    wb_arr[2 * m] = self.fwd_w_bar[k + m];
                    wb_arr[2 * m + 1] = self.fwd_w_bar[k + m];
                }
                k += 8;
                let vw = _mm512_loadu_epi32(w_arr.as_ptr());
                let vwb = _mm512_loadu_epi32(wb_arr.as_ptr());

                let lo = _mm512_loadu_epi32(ptr.add(start));
                let hi = _mm512_loadu_epi32(ptr.add(start + 16));
                let u = _mm512_permutex2var_epi32(lo, iu2, hi);
                let v = _mm512_permutex2var_epi32(lo, iv2, hi);
                let t = mulmod_avx512!(v, vw, vwb, vq, vhalf);
                let s = _mm512_add_epi32(u, t);
                let d = _mm512_sub_epi32(u, t);
                _mm512_storeu_epi32(ptr.add(start), _mm512_permutex2var_epi32(s, slo2, d));
                _mm512_storeu_epi32(ptr.add(start + 16), _mm512_permutex2var_epi32(s, shi2, d));
                start += 32;
            }

            // len = 1 (sixteen 1-wide butterflies per 32 elements + final Barrett reduction)
            const IDX_U1: [i32; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
            const IDX_V1: [i32; 16] = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31];
            const SCAT_LO1: [i32; 16] = [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23];
            const SCAT_HI1: [i32; 16] =
                [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31];
            let iu1 = _mm512_loadu_epi32(IDX_U1.as_ptr());
            let iv1 = _mm512_loadu_epi32(IDX_V1.as_ptr());
            let slo1 = _mm512_loadu_epi32(SCAT_LO1.as_ptr());
            let shi1 = _mm512_loadu_epi32(SCAT_HI1.as_ptr());
            start = 0;
            while start < n {
                let vw = _mm512_loadu_epi32(self.fwd_w.as_ptr().add(k));
                let vwb = _mm512_loadu_epi32(self.fwd_w_bar.as_ptr().add(k));
                k += 16;
                let lo = _mm512_loadu_epi32(ptr.add(start));
                let hi = _mm512_loadu_epi32(ptr.add(start + 16));
                let u = _mm512_permutex2var_epi32(lo, iu1, hi);
                let v = _mm512_permutex2var_epi32(lo, iv1, hi);
                let t = mulmod_avx512!(v, vw, vwb, vq, vhalf);
                let s_red = barrett_avx512!(_mm512_add_epi32(u, t), vq_inv, vq, vhalf);
                let d_red = barrett_avx512!(_mm512_sub_epi32(u, t), vq_inv, vq, vhalf);
                _mm512_storeu_epi32(
                    ptr.add(start),
                    _mm512_permutex2var_epi32(s_red, slo1, d_red),
                );
                _mm512_storeu_epi32(
                    ptr.add(start + 16),
                    _mm512_permutex2var_epi32(s_red, shi1, d_red),
                );
                start += 32;
            }
        }
    }

    /// Inverse Gentleman-Sande negacyclic NTT (exact inverse of bit-reversed Cooley-Tukey forward).
    pub fn inverse(&self, a: &mut [i32]) {
        let n = self.n;
        let q64 = self.q as i64;
        let mut len = 1usize;
        while len < n {
            // Layer `len` in forward used indices k in [n/(2*len) .. n/len) in ascending `start` order!
            let mut k = n / (2 * len);
            let mut start = 0;
            while start < n {
                let w = self.inv_w[k] as i64;
                k += 1;
                for j in start..(start + len) {
                    let u = a[j] as i64;
                    let v = a[j + len] as i64;
                    a[j] = ((u + v) % q64) as i32;
                    a[j + len] = (((u - v) * w) % q64) as i32;
                }
                start += 2 * len;
            }
            len <<= 1;
        }
        let n_inv = self.n_inv as i64;
        for v in a.iter_mut() {
            let r = ((*v as i64) * n_inv) % q64;
            let u = if r < 0 { (r + q64) as u32 } else { r as u32 };
            *v = center_u32(u, self.q);
        }
    }

    /// Exact negacyclic product mod `(q, X^n + 1)` via forward -> pointwise -> inverse.
    pub fn negacyclic_mul(&self, a: &[i32], b: &[i32]) -> Vec<i32> {
        let mut fa = a.to_vec();
        let mut fb = b.to_vec();
        self.forward(&mut fa);
        self.forward(&mut fb);
        let q64 = self.q as i64;
        for i in 0..self.n {
            fa[i] = (((fa[i] as i64) * (fb[i] as i64)) % q64) as i32;
        }
        self.inverse(&mut fa);
        fa
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn negacyclic_mul_512_mod(a: &[i64; 512], b: &[i64; 512], p: i64) -> [i64; 512] {
        let mut out = [0i64; 512];
        for i in 0..512 {
            if a[i] == 0 {
                continue;
            }
            for j in 0..512 {
                let s = i + j;
                if s < 512 {
                    out[s] += a[i] * b[j];
                } else {
                    out[s - 512] -= a[i] * b[j];
                }
            }
        }
        std::array::from_fn(|i| out[i].rem_euclid(p))
    }

    #[test]
    fn test_ntt_roundtrip_and_negacyclic_mul() {
        for &q in &[12289u32, 18433, 40961, 59393] {
            let plan = NttPlan::new(q, 512);
            let mut a = [0i32; 512];
            let mut b = [0i32; 512];
            let mut a64 = [0i64; 512];
            let mut b64 = [0i64; 512];
            for i in 0..512 {
                a[i] = ((i as i32 * 73) % 2048) - 1024;
                b[i] = ((i as i32 * 197) % 2048) - 1024;
                a64[i] = a[i] as i64;
                b64[i] = b[i] as i64;
            }
            let got = plan.negacyclic_mul(&a, &b);
            let ref_u = negacyclic_mul_512_mod(&a64, &b64, q as i64);
            for i in 0..512 {
                assert_eq!(
                    got[i],
                    center_u32(ref_u[i] as u32, q),
                    "mismatch at q={q} i={i}"
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_ntt_avx512_bit_exact_vs_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        for &n in &[512usize, 1024] {
            for &q in &[12289u32, 18433, 40961, 59393] {
                let plan = NttPlan::new(q, n);
                let mut a_scalar: Vec<i32> =
                    (0..n).map(|i| ((i as i32 * 73) % 4096) - 2048).collect();
                let mut a_avx512 = a_scalar.clone();
                plan.forward_scalar(&mut a_scalar);
                unsafe {
                    plan.forward_avx512(&mut a_avx512);
                }
                assert_eq!(
                    a_avx512, a_scalar,
                    "AVX-512 NTT mismatch vs scalar for q={q}, n={n}"
                );
            }
        }
    }
}
