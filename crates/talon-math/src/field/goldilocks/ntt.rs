//! Generic power-of-2 Harvey NTT (`GlNttPlan`) and negacyclic 2048-point NTT (`GlNtt2048`).

use super::arith::*;

/// Negacyclic power-of-2 NTT modulo `(GOLDILOCKS_P, X^n + 1)` for any `n = 2^k <= 65536`.
#[derive(Clone, Debug)]
pub struct GlNttPlan {
    pub n: usize,
    pub n_inv: u64,
    /// Bit-reversed twist powers `psi_br[k]` for Cooley-Tukey forward negacyclic NTT
    pub psi_fwd: Vec<u64>,
    /// Bit-reversed inverse twist powers `psi_inv_br[k]` for Gentleman-Sande inverse negacyclic NTT
    pub psi_inv: Vec<u64>,
}

impl GlNttPlan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && (2..=65536).contains(&n));
        let log_n = n.trailing_zeros() as usize;
        // Generator g = 7 of F_{GOLDILOCKS_P}^*
        let psi = gl_pow(7, (GOLDILOCKS_P - 1) / (2 * n as u64));
        debug_assert_eq!(gl_pow(psi, n as u64), GOLDILOCKS_P - 1);
        let psi_inv_root = gl_inv(psi);

        let mut pow_f = vec![1u64; n];
        let mut pow_i = vec![1u64; n];
        for k in 1..n {
            pow_f[k] = gl_mul(pow_f[k - 1], psi);
            pow_i[k] = gl_mul(pow_i[k - 1], psi_inv_root);
        }

        let bit_rev = |x: usize| -> usize { x.reverse_bits() >> (usize::BITS as usize - log_n) };
        let mut psi_fwd = vec![0u64; n];
        let mut psi_inv = vec![0u64; n];
        for k in 0..n {
            psi_fwd[bit_rev(k)] = pow_f[k];
            psi_inv[bit_rev(k)] = pow_i[k];
        }

        Self {
            n,
            n_inv: gl_inv(n as u64),
            psi_fwd,
            psi_inv,
        }
    }

    /// In-place forward negacyclic NTT (non-canonical `[0, 2^64)` intermediates, canonicalized at exit).
    #[inline]
    pub fn forward(&self, a: &mut [u64]) {
        self.forward_nc(a);
        for x in a.iter_mut() {
            *x = gl_canon(*x);
        }
    }

    /// In-place forward negacyclic NTT leaving outputs in fast non-canonical `[0, 2^64)` mod `p`!
    #[inline]
    pub fn forward_nc(&self, a: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt_ct_fwd_avx512(a, &self.psi_fwd, n >> 1, 1);
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        let mut len = n >> 1;
        let mut step = 1usize;
        unsafe {
            while len >= 4 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! bfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = gl_mul_nc(*p1, w);
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_sub_nc(u, v);
                            }};
                        }
                        bfly!(0);
                        bfly!(1);
                        bfly!(2);
                        bfly!(3);
                        j += 4;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = gl_mul_nc(*ptr.add(base + 2), w);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_sub_nc(u0, v0);
                    let u1 = *ptr.add(base + 1);
                    let v1 = gl_mul_nc(*ptr.add(base + 3), w);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_sub_nc(u1, v1);
                }
                len = 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = gl_mul_nc(*ptr.add(base + 1), w);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_sub_nc(u, v);
                }
            }
        }
    }

    /// Fast forward negacyclic NTT when `a[n/2..n] == 0` (leaves outputs in non-canonical `[0, 2^64)`!).
    #[inline]
    pub fn forward_zero_half_nc(&self, a: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        let half = n >> 1;
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                let ptr = a.as_mut_ptr();
                std::ptr::copy_nonoverlapping(ptr, ptr.add(half), half);
                crate::arch::avx512::x86::gl_ntt_ct_fwd_avx512(a, &self.psi_fwd, half >> 1, 2);
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(ptr, ptr.add(half), half);
            let mut len = half >> 1;
            let mut step = 2usize;
            while len >= 4 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! bfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = gl_mul_nc(*p1, w);
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_sub_nc(u, v);
                            }};
                        }
                        bfly!(0);
                        bfly!(1);
                        bfly!(2);
                        bfly!(3);
                        j += 4;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = gl_mul_nc(*ptr.add(base + 2), w);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_sub_nc(u0, v0);
                    let u1 = *ptr.add(base + 1);
                    let v1 = gl_mul_nc(*ptr.add(base + 3), w);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_sub_nc(u1, v1);
                }
                len = 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = gl_mul_nc(*ptr.add(base + 1), w);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_sub_nc(u, v);
                }
            }
        }
    }

    /// Fast forward negacyclic NTT when `a[n/2..n] == 0`, canonicalized to `[0, p)`.
    #[inline]
    pub fn forward_zero_half(&self, a: &mut [u64]) {
        self.forward_zero_half_nc(a);
        for x in a.iter_mut() {
            *x = gl_canon(*x);
        }
    }

    /// In-place inverse negacyclic NTT (accepts non-canonical `[0, 2^64)`, outputs canonical `[0, p)`!).
    #[inline]
    pub fn inverse(&self, a: &mut [u64]) {
        self.inverse_core(a, true);
    }

    /// In-place unscaled inverse negacyclic NTT (omits the final `* n_inv` pass, outputs canonical
    /// `[0, p)`!). Use when one operand in the frequency domain has already been pre-multiplied by
    /// `self.n_inv` once across many convolutions.
    #[inline]
    pub fn inverse_unscaled(&self, a: &mut [u64]) {
        self.inverse_core(a, false);
    }

    #[inline]
    fn inverse_core(&self, a: &mut [u64], apply_n_inv: bool) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            unsafe {
                if apply_n_inv {
                    crate::arch::avx512::x86::gl_ntt_gs_inv_avx512(a, &self.psi_inv, self.n_inv);
                } else {
                    crate::arch::avx512::x86::gl_ntt_gs_inv_unscaled_avx512(a, &self.psi_inv);
                }
            }
            return;
        }
        let ptr = a.as_mut_ptr();
        let tw = self.psi_inv.as_ptr();
        let mut len = 1usize;
        let mut step = n >> 1;
        unsafe {
            if len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let u = *ptr.add(base);
                    let v = *ptr.add(base + 1);
                    *ptr.add(base) = gl_add_nc(u, v);
                    *ptr.add(base + 1) = gl_mul_nc(gl_sub_nc(u, v), w);
                }
                len = 2;
                step >>= 1;
            }
            if len == 2 && len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 4 * s;
                    let u0 = *ptr.add(base);
                    let v0 = *ptr.add(base + 2);
                    *ptr.add(base) = gl_add_nc(u0, v0);
                    *ptr.add(base + 2) = gl_mul_nc(gl_sub_nc(u0, v0), w);
                    let u1 = *ptr.add(base + 1);
                    let v1 = *ptr.add(base + 3);
                    *ptr.add(base + 1) = gl_add_nc(u1, v1);
                    *ptr.add(base + 3) = gl_mul_nc(gl_sub_nc(u1, v1), w);
                }
                len = 4;
                step >>= 1;
            }
            while len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        macro_rules! ibfly {
                            ($off:expr) => {{
                                let p0 = ptr.add(base + j + $off);
                                let p1 = ptr.add(base + len + j + $off);
                                let u = *p0;
                                let v = *p1;
                                *p0 = gl_add_nc(u, v);
                                *p1 = gl_mul_nc(gl_sub_nc(u, v), w);
                            }};
                        }
                        ibfly!(0);
                        ibfly!(1);
                        ibfly!(2);
                        ibfly!(3);
                        j += 4;
                    }
                }
                len <<= 1;
                step >>= 1;
            }
            if apply_n_inv {
                let n_inv = self.n_inv;
                for i in 0..n {
                    *ptr.add(i) = gl_canon(gl_mul_nc(*ptr.add(i), n_inv));
                }
            } else {
                for i in 0..n {
                    *ptr.add(i) = gl_canon(*ptr.add(i));
                }
            }
        }
    }

    /// 2-way interleaved `forward_zero_half_nc` on `(a, b)` sharing twiddles for ~1.6x higher ARM64 ILP!
    #[inline]
    pub fn forward_zero_half_nc_x2(&self, a: &mut [u64], b: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            self.forward_zero_half_nc(a);
            self.forward_zero_half_nc(b);
            return;
        }
        let half = n >> 1;
        let pa = a.as_mut_ptr();
        let pb = b.as_mut_ptr();
        let tw = self.psi_fwd.as_ptr();
        unsafe {
            std::ptr::copy_nonoverlapping(pa, pa.add(half), half);
            std::ptr::copy_nonoverlapping(pb, pb.add(half), half);
            let mut len = half >> 1;
            let mut step = 2usize;
            while len >= 2 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        let a0 = pa.add(base + j);
                        let a1 = pa.add(base + len + j);
                        let b0 = pb.add(base + j);
                        let b1 = pb.add(base + len + j);
                        let ua = *a0;
                        let ub = *b0;
                        let va = gl_mul_nc(*a1, w);
                        let vb = gl_mul_nc(*b1, w);
                        *a0 = gl_add_nc(ua, va);
                        *a1 = gl_sub_nc(ua, va);
                        *b0 = gl_add_nc(ub, vb);
                        *b1 = gl_sub_nc(ub, vb);
                        j += 1;
                    }
                }
                len >>= 1;
                step <<= 1;
            }
            if len == 1 {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let ua = *pa.add(base);
                    let ub = *pb.add(base);
                    let va = gl_mul_nc(*pa.add(base + 1), w);
                    let vb = gl_mul_nc(*pb.add(base + 1), w);
                    *pa.add(base) = gl_add_nc(ua, va);
                    *pa.add(base + 1) = gl_sub_nc(ua, va);
                    *pb.add(base) = gl_add_nc(ub, vb);
                    *pb.add(base + 1) = gl_sub_nc(ub, vb);
                }
            }
        }
    }

    /// 2-way interleaved `inverse` on `(a, b)` sharing twiddles for ~1.6x higher ARM64 ILP!
    #[inline]
    pub fn inverse_x2(&self, a: &mut [u64], b: &mut [u64]) {
        let n = self.n;
        debug_assert_eq!(a.len(), n);
        debug_assert_eq!(b.len(), n);
        #[cfg(target_arch = "x86_64")]
        if n >= 16 && crate::arch::avx512::has_avx512_q64() {
            self.inverse(a);
            self.inverse(b);
            return;
        }
        let pa = a.as_mut_ptr();
        let pb = b.as_mut_ptr();
        let tw = self.psi_inv.as_ptr();
        let mut len = 1usize;
        let mut step = n >> 1;
        unsafe {
            if len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s;
                    let ua = *pa.add(base);
                    let va = *pa.add(base + 1);
                    let ub = *pb.add(base);
                    let vb = *pb.add(base + 1);
                    *pa.add(base) = gl_add_nc(ua, va);
                    *pa.add(base + 1) = gl_mul_nc(gl_sub_nc(ua, va), w);
                    *pb.add(base) = gl_add_nc(ub, vb);
                    *pb.add(base + 1) = gl_mul_nc(gl_sub_nc(ub, vb), w);
                }
                len = 2;
                step >>= 1;
            }
            while len < n {
                for s in 0..step {
                    let w = *tw.add(step + s);
                    let base = 2 * s * len;
                    let mut j = 0;
                    while j < len {
                        let a0 = pa.add(base + j);
                        let a1 = pa.add(base + len + j);
                        let b0 = pb.add(base + j);
                        let b1 = pb.add(base + len + j);
                        let ua = *a0;
                        let va = *a1;
                        let ub = *b0;
                        let vb = *b1;
                        *a0 = gl_add_nc(ua, va);
                        *a1 = gl_mul_nc(gl_sub_nc(ua, va), w);
                        *b0 = gl_add_nc(ub, vb);
                        *b1 = gl_mul_nc(gl_sub_nc(ub, vb), w);
                        j += 1;
                    }
                }
                len <<= 1;
                step >>= 1;
            }
            let n_inv = self.n_inv;
            for i in 0..n {
                *pa.add(i) = gl_canon(gl_mul_nc(*pa.add(i), n_inv));
                *pb.add(i) = gl_canon(gl_mul_nc(*pb.add(i), n_inv));
            }
        }
    }

    /// Exact negacyclic product `a * b mod (GOLDILOCKS_P, X^n + 1)`.
    pub fn negacyclic_mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut fa = a.to_vec();
        let mut fb = b.to_vec();
        self.forward(&mut fa);
        self.forward(&mut fb);
        for i in 0..self.n {
            fa[i] = gl_mul(fa[i], fb[i]);
        }
        self.inverse(&mut fa);
        fa
    }
}

// =============================================================================
// 3. Fast Branchless 2048-Point Goldilocks NTT for Exact `Q64Ext x i16` Adjoint
// =============================================================================

pub const GL_N2048: usize = 2048;

pub struct GlNtt2048 {
    fwd_roots: Vec<Vec<u64>>,
    inv_roots: Vec<Vec<u64>>,
    bit_rev: Vec<(usize, usize)>,
    inv_n: u64,
}

impl GlNtt2048 {
    pub fn new() -> Self {
        let omega = gl_pow(7, (GOLDILOCKS_P - 1) / (GL_N2048 as u64));
        let omega_inv = gl_pow(omega, GOLDILOCKS_P - 2);
        let mut fwd_roots = Vec::with_capacity(11);
        let mut inv_roots = Vec::with_capacity(11);
        let mut len = 2usize;
        while len <= GL_N2048 {
            let half = len >> 1;
            let step = GL_N2048 / len;
            let wlen = gl_pow(omega, step as u64);
            let iwlen = gl_pow(omega_inv, step as u64);
            let mut fr = Vec::with_capacity(half);
            let mut ir = Vec::with_capacity(half);
            let (mut fw, mut iw) = (1u64, 1u64);
            for _ in 0..half {
                fr.push(fw);
                ir.push(iw);
                fw = gl_mul(fw, wlen);
                iw = gl_mul(iw, iwlen);
            }
            fwd_roots.push(fr);
            inv_roots.push(ir);
            len <<= 1;
        }
        let inv_n = gl_pow(GL_N2048 as u64, GOLDILOCKS_P - 2);
        let mut bit_rev = Vec::with_capacity(GL_N2048 / 2);
        let mut j = 0usize;
        for i in 1..GL_N2048 {
            let mut bit = GL_N2048 >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bit_rev.push((i, j));
            }
        }
        Self {
            fwd_roots,
            inv_roots,
            bit_rev,
            inv_n,
        }
    }

    #[inline(always)]
    fn bit_reverse(&self, a: &mut [u64; GL_N2048]) {
        for &(i, j) in &self.bit_rev {
            a.swap(i, j);
        }
    }

    pub fn forward(&self, a: &mut [u64; GL_N2048]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt2048_avx512(
                    a,
                    &self.bit_rev,
                    &self.fwd_roots,
                    None,
                );
            }
            return;
        }
        self.bit_reverse(a);
        let mut len = 2usize;
        for stage in 0..11 {
            let half = len >> 1;
            let roots = &self.fwd_roots[stage];
            let mut i = 0;
            while i < GL_N2048 {
                for j in 0..half {
                    let u = a[i + j];
                    let v = gl_mul_nc(a[i + j + half], roots[j]);
                    a[i + j] = gl_add_nc(u, v);
                    a[i + j + half] = gl_sub_nc(u, v);
                }
                i += len;
            }
            len <<= 1;
        }
    }

    pub fn inverse(&self, a: &mut [u64; GL_N2048]) {
        #[cfg(target_arch = "x86_64")]
        if crate::arch::avx512::has_avx512_q64() {
            unsafe {
                crate::arch::avx512::x86::gl_ntt2048_avx512(
                    a,
                    &self.bit_rev,
                    &self.inv_roots,
                    Some(self.inv_n),
                );
            }
            return;
        }
        self.bit_reverse(a);
        let mut len = 2usize;
        for stage in 0..11 {
            let half = len >> 1;
            let roots = &self.inv_roots[stage];
            let mut i = 0;
            while i < GL_N2048 {
                for j in 0..half {
                    let u = a[i + j];
                    let v = gl_mul_nc(a[i + j + half], roots[j]);
                    a[i + j] = gl_add_nc(u, v);
                    a[i + j + half] = gl_sub_nc(u, v);
                }
                i += len;
            }
            len <<= 1;
        }
        let inv_n = self.inv_n;
        for x in a.iter_mut() {
            *x = gl_canon(gl_mul_nc(*x, inv_n));
        }
    }

    pub fn transform_aext(&self, aext: &[crate::field::q64::Q64Ext]) -> [[u64; GL_N2048]; 4] {
        let mut out = [[0u64; GL_N2048]; 4];
        for m in 0..aext.len() {
            out[0][m] = aext[m].c0 & 0xffff_ffff;
            out[1][m] = aext[m].c0 >> 32;
            out[2][m] = aext[m].c1 & 0xffff_ffff;
            out[3][m] = aext[m].c1 >> 32;
        }
        for k in 0..4 {
            self.forward(&mut out[k]);
        }
        out
    }

    pub fn transform_rev_i16(&self, a_poly: &[i16; crate::ring::s648::S648_D]) -> [u64; GL_N2048] {
        let mut buf = [0u64; GL_N2048];
        for a in 0..crate::ring::s648::S648_D {
            let v = a_poly[a] as i64;
            buf[crate::ring::s648::S648_D - 1 - a] = if v >= 0 {
                v as u64
            } else {
                GOLDILOCKS_P - ((-v) as u64)
            };
        }
        self.forward(&mut buf);
        buf
    }

    pub fn finish_q64_ext(
        &self,
        acc: &mut [[u64; GL_N2048]; 4],
    ) -> [crate::field::q64::Q64Ext; crate::ring::s648::S648_D] {
        for k in 0..4 {
            self.inverse(&mut acc[k]);
        }
        let half_gl = GOLDILOCKS_P >> 1;
        let p_gl = GOLDILOCKS_P as i128;
        #[inline(always)]
        fn gl_centered(v: u64, half_gl: u64, p_gl: i128) -> i128 {
            if v > half_gl {
                (v as i128) - p_gl
            } else {
                v as i128
            }
        }
        #[inline(always)]
        fn q_from_i128(v: i128) -> u64 {
            if v >= 0 {
                crate::field::q64::q_reduce128(v as u128)
            } else {
                let r = crate::field::q64::q_reduce128(v.unsigned_abs());
                if r == 0 {
                    0
                } else {
                    crate::field::q64::Q64_P - r
                }
            }
        }
        let mut out = [crate::field::q64::Q64Ext::ZERO; crate::ring::s648::S648_D];
        for c in 0..crate::ring::s648::S648_D {
            let idx = (crate::ring::s648::S648_D - 1) + c;
            let v0 = gl_centered(acc[0][idx], half_gl, p_gl)
                + (gl_centered(acc[1][idx], half_gl, p_gl) << 32);
            let v1 = gl_centered(acc[2][idx], half_gl, p_gl)
                + (gl_centered(acc[3][idx], half_gl, p_gl) << 32);
            out[c] = crate::field::q64::Q64Ext {
                c0: q_from_i128(v0),
                c1: q_from_i128(v1),
            };
        }
        out
    }
}

impl Default for GlNtt2048 {
    fn default() -> Self {
        Self::new()
    }
}
