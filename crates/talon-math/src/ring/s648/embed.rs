//! $\F_{2^{162}} \hookrightarrow S_{648}$ bit-packing, `Challenge162Signed`, and schoolbook checks.

#![allow(unused_unsafe)]

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
use super::has_avx512bw;
use super::{S648_CHALLENGE_WEIGHT, S648_D, S648_N81};
use crate::field::f2_162::{F2_162, R162_D};
use crate::transcript::Transcript;

// =============================================================================
// 4. Exact 4-way F_{2^162} <-> S_{648} Bit Packing & Signed Injective-Mod-2 Challenges
// =============================================================================

/// **Ultra-fast inlined AVX-512BW+BMI2 4×`F2_162` -> `[u8; 81]` bit packer** (ZERO `vzeroupper`,
/// ZERO feature checks, writes 64 bytes via 8× `vpmovb2m` + 4× 16B vector stores!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
#[inline]
pub unsafe fn pack_4_f2_162_to_s648_bytes_avx512(elems: &[F2_162; 4], out: &mut [u8; S648_N81]) {
    unsafe {
        const M0: u64 = 0x1111_1111_1111_1111;
        const M1: u64 = 0x2222_2222_2222_2222;
        const M2: u64 = 0x4444_4444_4444_4444;
        const M3: u64 = 0x8888_8888_8888_8888;
        #[inline(always)]
        unsafe fn il16(x0: u64, x1: u64, x2: u64, x3: u64) -> u64 {
            unsafe { _pdep_u64(x0, M0) | _pdep_u64(x1, M1) | _pdep_u64(x2, M2) | _pdep_u64(x3, M3) }
        }

        let (e0, e1, e2, e3) = (elems[0].w, elems[1].w, elems[2].w, elems[3].w);
        let s = [
            il16(e0[0], e1[0], e2[0], e3[0]),
            il16(e0[0] >> 16, e1[0] >> 16, e2[0] >> 16, e3[0] >> 16),
            il16(e0[0] >> 32, e1[0] >> 32, e2[0] >> 32, e3[0] >> 32),
            il16(e0[0] >> 48, e1[0] >> 48, e2[0] >> 48, e3[0] >> 48),
            il16(e0[1], e1[1], e2[1], e3[1]),
            il16(e0[1] >> 16, e1[1] >> 16, e2[1] >> 16, e3[1] >> 16),
            il16(e0[1] >> 32, e1[1] >> 32, e2[1] >> 32, e3[1] >> 32),
            il16(e0[1] >> 48, e1[1] >> 48, e2[1] >> 48, e3[1] >> 48),
            il16(e0[2], e1[2], e2[2], e3[2]),
            il16(e0[2] >> 16, e1[2] >> 16, e2[2] >> 16, e3[2] >> 16),
            il16(e0[2] >> 32, e1[2] >> 32, e2[2] >> 32, e3[2] >> 32),
        ];

        let r_lo = [
            s[0],
            (s[1] >> 17) | (s[2] << 47),
            (s[2] >> 34) | (s[3] << 30),
            (s[3] >> 51) | (s[4] << 13),
            (s[5] >> 4) | (s[6] << 60),
            (s[6] >> 21) | (s[7] << 43),
            (s[7] >> 38) | (s[8] << 26),
            (s[8] >> 55) | (s[9] << 9),
        ];
        let r_hi = [
            s[1],
            (s[2] >> 17) | (s[3] << 47),
            (s[3] >> 34) | (s[4] << 30),
            (s[4] >> 51) | (s[5] << 13),
            (s[6] >> 4) | (s[7] << 60),
            (s[7] >> 21) | (s[8] << 43),
            (s[8] >> 38) | (s[9] << 26),
            (s[9] >> 55) | (s[10] << 9),
        ];

        // 8x8 byte transpose of r_lo[0..8] -> pack into one __m512i
        let a0 = _mm_set_epi64x(r_lo[4] as i64, r_lo[0] as i64);
        let a1 = _mm_set_epi64x(r_lo[5] as i64, r_lo[1] as i64);
        let a2 = _mm_set_epi64x(r_lo[6] as i64, r_lo[2] as i64);
        let a3 = _mm_set_epi64x(r_lo[7] as i64, r_lo[3] as i64);

        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);
        let b2 = _mm_unpacklo_epi8(a2, a3);
        let b3 = _mm_unpackhi_epi8(a2, a3);

        let c0 = _mm_unpacklo_epi16(b0, b2);
        let c1 = _mm_unpackhi_epi16(b0, b2);
        let c2 = _mm_unpacklo_epi16(b1, b3);
        let c3 = _mm_unpackhi_epi16(b1, b3);

        let t0 = _mm_unpacklo_epi32(c0, c2);
        let t1 = _mm_unpackhi_epi32(c0, c2);
        let t2 = _mm_unpacklo_epi32(c1, c3);
        let t3 = _mm_unpackhi_epi32(c1, c3);

        let v_lo = _mm256_inserti128_si256(_mm256_castsi128_si256(t0), t1, 1);
        let v_hi = _mm256_inserti128_si256(_mm256_castsi128_si256(t2), t3, 1);
        let mut v = _mm512_inserti64x4(_mm512_castsi256_si512(v_lo), v_hi, 1);

        // 8x vpmovb2m extracts 64 transposed bytes in 16 instructions!
        let m7 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m6 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m5 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m4 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m3 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m2 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m1 = _mm512_movepi8_mask(v);
        v = _mm512_add_epi8(v, v);
        let m0 = _mm512_movepi8_mask(v);

        // 8x8 byte transpose of [m0..m7] -> 64 contiguous output bytes!
        let p0 = _mm_set_epi64x(m4 as i64, m0 as i64);
        let p1 = _mm_set_epi64x(m5 as i64, m1 as i64);
        let p2 = _mm_set_epi64x(m6 as i64, m2 as i64);
        let p3 = _mm_set_epi64x(m7 as i64, m3 as i64);

        let q0 = _mm_unpacklo_epi8(p0, p1);
        let q1 = _mm_unpackhi_epi8(p0, p1);
        let q2 = _mm_unpacklo_epi8(p2, p3);
        let q3 = _mm_unpackhi_epi8(p2, p3);

        let u0 = _mm_unpacklo_epi16(q0, q2);
        let u1 = _mm_unpackhi_epi16(q0, q2);
        let u2 = _mm_unpacklo_epi16(q1, q3);
        let u3 = _mm_unpackhi_epi16(q1, q3);

        let o0 = _mm_unpacklo_epi32(u0, u2);
        let o1 = _mm_unpackhi_epi32(u0, u2);
        let o2 = _mm_unpacklo_epi32(u1, u3);
        let o3 = _mm_unpackhi_epi32(u1, u3);

        let dst = out.as_mut_ptr();
        _mm_storeu_si128(dst as *mut __m128i, o0);
        _mm_storeu_si128(dst.add(16) as *mut __m128i, o1);
        _mm_storeu_si128(dst.add(32) as *mut __m128i, o2);
        _mm_storeu_si128(dst.add(48) as *mut __m128i, o3);

        // Remaining 16 bytes (`out[64..80]`) + byte 80
        let h_raw = _mm_set_epi16(
            r_hi[7] as i16,
            r_hi[6] as i16,
            r_hi[5] as i16,
            r_hi[4] as i16,
            r_hi[3] as i16,
            r_hi[2] as i16,
            r_hi[1] as i16,
            r_hi[0] as i16,
        );
        let shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        let mut t4 = _mm_shuffle_epi8(h_raw, shuf);
        for bit in (0..8).rev() {
            let m = _mm_movemask_epi8(t4) as u16;
            *out.get_unchecked_mut(64 + bit) = (m & 0xFF) as u8;
            *out.get_unchecked_mut(72 + bit) = (m >> 8) as u8;
            t4 = _mm_add_epi8(t4, t4);
        }
        *out.get_unchecked_mut(80) = (((r_hi[0] >> 16) & 1)
            | (((r_hi[1] >> 16) & 1) << 1)
            | (((r_hi[2] >> 16) & 1) << 2)
            | (((r_hi[3] >> 16) & 1) << 3)
            | (((r_hi[4] >> 16) & 1) << 4)
            | (((r_hi[5] >> 16) & 1) << 5)
            | (((r_hi[6] >> 16) & 1) << 6)
            | (((r_hi[7] >> 16) & 1) << 7)) as u8;
    }
}

/// **Ultra-fast AVX-512BW+BMI2 unpack `[u8; 81]` -> `[F2_162; 4]`** (ZERO byte transposes:
/// 1 load + 8× `vpmovb2m` + `_pext_u64`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
#[inline]
pub unsafe fn unpack_s648_bytes_to_4_f2_162_avx512(bytes: &[u8; S648_N81]) -> [F2_162; 4] {
    unsafe {
        const M0: u64 = 0x1111_1111_1111_1111;
        const M1: u64 = 0x2222_2222_2222_2222;
        const M2: u64 = 0x4444_4444_4444_4444;
        const M3: u64 = 0x8888_8888_8888_8888;

        let mut v = _mm512_loadu_si512(bytes.as_ptr() as *const __m512i);
        let mut r_lo = [0u64; 8];
        for k in (0..8).rev() {
            r_lo[k] = _mm512_movepi8_mask(v);
            v = _mm512_add_epi8(v, v);
        }

        let mut vh = _mm_loadu_si128(bytes.as_ptr().add(64) as *const __m128i);
        let b80 = *bytes.get_unchecked(80);
        let mut r_hi = [0u64; 8];
        for k in (0..8).rev() {
            let m = (_mm_movemask_epi8(vh) as u16) as u64;
            r_hi[k] = m | ((((b80 >> k) & 1) as u64) << 16);
            vh = _mm_add_epi8(vh, vh);
        }

        let s = [
            r_lo[0],
            r_hi[0] | (r_lo[1] << 17),
            (r_lo[1] >> 47) | (r_hi[1] << 17) | (r_lo[2] << 34),
            (r_lo[2] >> 30) | (r_hi[2] << 34) | (r_lo[3] << 51),
            (r_lo[3] >> 13) | (r_hi[3] << 51),
            (r_hi[3] >> 13) | (r_lo[4] << 4),
            (r_lo[4] >> 60) | (r_hi[4] << 4) | (r_lo[5] << 21),
            (r_lo[5] >> 43) | (r_hi[5] << 21) | (r_lo[6] << 38),
            (r_lo[6] >> 26) | (r_hi[6] << 38) | (r_lo[7] << 55),
            (r_lo[7] >> 9) | (r_hi[7] << 55),
            r_hi[7] >> 9,
        ];

        let masks = [M0, M1, M2, M3];
        std::array::from_fn(|u| {
            let m = masks[u];
            let w0 = _pext_u64(s[0], m)
                | (_pext_u64(s[1], m) << 16)
                | (_pext_u64(s[2], m) << 32)
                | (_pext_u64(s[3], m) << 48);
            let w1 = _pext_u64(s[4], m)
                | (_pext_u64(s[5], m) << 16)
                | (_pext_u64(s[6], m) << 32)
                | (_pext_u64(s[7], m) << 48);
            let w2 = _pext_u64(s[8], m) | (_pext_u64(s[9], m) << 16) | (_pext_u64(s[10], m) << 32);
            F2_162::from_limbs(w0, w1, w2)
        })
    }
}

/// Unpack 81 `S648`-packed bytes back into 4 elements `[a0, a1, a2, a3]` of $\F_{2^{162}}$.
#[inline]
pub fn unpack_s648_bytes_to_4_f2_162(bytes: &[u8; S648_N81]) -> [F2_162; 4] {
    #[cfg(target_arch = "x86_64")]
    if has_avx512bw() {
        return unsafe { unpack_s648_bytes_to_4_f2_162_avx512(bytes) };
    }
    let mut w = [[0u64; 3]; 4];
    for i in 0..S648_N81 {
        let b = bytes[i];
        if b == 0 {
            continue;
        }
        for k in 0..8 {
            if ((b >> k) & 1) != 0 {
                let idx = i + S648_N81 * k;
                let c = idx >> 2;
                let u = idx & 3;
                w[u][c >> 6] |= 1u64 << (c & 63);
            }
        }
    }
    [
        F2_162 { w: w[0] },
        F2_162 { w: w[1] },
        F2_162 { w: w[2] },
        F2_162 { w: w[3] },
    ]
}

/// Pack a witness `&[F2_162]` (length divisible by 4) into native compact `S648`-packed bytes
/// (`Vec<[u8; S648_N81]>`, exact `162` bits per element, ZERO padding waste!).
pub fn pack_witness_f2_to_s648(w1: &[F2_162]) -> Vec<[u8; S648_N81]> {
    assert_eq!(w1.len() % 4, 0);
    let n_s = w1.len() / 4;
    let mut out = vec![[0u8; S648_N81]; n_s];
    let n_threads = crate::config::num_threads().min(16).min(n_s.max(1));
    let chunk = n_s.div_ceil(n_threads);
    crate::config::par_scope(|s| {
        for (ti, dst_chunk) in out.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            let src = &w1[start * 4..(start + dst_chunk.len()) * 4];
            s.spawn(move || {
                #[cfg(target_arch = "x86_64")]
                if has_avx512bw() {
                    #[target_feature(enable = "avx512f,avx512bw,avx512vl,bmi2")]
                    unsafe fn run_avx(src: &[F2_162], dst: &mut [[u8; S648_N81]]) {
                        for (idx, slot) in dst.iter_mut().enumerate() {
                            let base = idx * 4;
                            let quad = [src[base], src[base + 1], src[base + 2], src[base + 3]];
                            unsafe { pack_4_f2_162_to_s648_bytes_avx512(&quad, slot) };
                        }
                    }
                    unsafe { run_avx(src, dst_chunk) };
                    return;
                }
                for (idx, slot) in dst_chunk.iter_mut().enumerate() {
                    let base = idx * 4;
                    let quad = [src[base], src[base + 1], src[base + 2], src[base + 3]];
                    *slot = pack_4_f2_162_to_s648_bytes(&quad);
                }
            });
        }
    });
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,ssse3,sse4.1")]
unsafe fn pack_4_f2_162_to_s648_bytes_bmi2(elems: &[F2_162; 4]) -> [u8; S648_N81] {
    unsafe {
        const M0: u64 = 0x1111_1111_1111_1111;
        const M1: u64 = 0x2222_2222_2222_2222;
        const M2: u64 = 0x4444_4444_4444_4444;
        const M3: u64 = 0x8888_8888_8888_8888;
        #[inline(always)]
        unsafe fn il16(x0: u64, x1: u64, x2: u64, x3: u64) -> u64 {
            unsafe { _pdep_u64(x0, M0) | _pdep_u64(x1, M1) | _pdep_u64(x2, M2) | _pdep_u64(x3, M3) }
        }

        let (e0, e1, e2, e3) = (elems[0].w, elems[1].w, elems[2].w, elems[3].w);
        let s = unsafe {
            [
                il16(e0[0], e1[0], e2[0], e3[0]),
                il16(e0[0] >> 16, e1[0] >> 16, e2[0] >> 16, e3[0] >> 16),
                il16(e0[0] >> 32, e1[0] >> 32, e2[0] >> 32, e3[0] >> 32),
                il16(e0[0] >> 48, e1[0] >> 48, e2[0] >> 48, e3[0] >> 48),
                il16(e0[1], e1[1], e2[1], e3[1]),
                il16(e0[1] >> 16, e1[1] >> 16, e2[1] >> 16, e3[1] >> 16),
                il16(e0[1] >> 32, e1[1] >> 32, e2[1] >> 32, e3[1] >> 32),
                il16(e0[1] >> 48, e1[1] >> 48, e2[1] >> 48, e3[1] >> 48),
                il16(e0[2], e1[2], e2[2], e3[2]),
                il16(e0[2] >> 16, e1[2] >> 16, e2[2] >> 16, e3[2] >> 16),
                il16(e0[2] >> 32, e1[2] >> 32, e2[2] >> 32, e3[2] >> 32),
                0u64,
            ]
        };

        // Extract 8 rows of 81 bits: r_lo[k] = bits [0..64), r_hi[k] = bits [64..81)
        let r_lo = [
            s[0],
            (s[1] >> 17) | (s[2] << 47),
            (s[2] >> 34) | (s[3] << 30),
            (s[3] >> 51) | (s[4] << 13),
            (s[5] >> 4) | (s[6] << 60),
            (s[6] >> 21) | (s[7] << 43),
            (s[7] >> 38) | (s[8] << 26),
            (s[8] >> 55) | (s[9] << 9),
        ];
        let r_hi = [
            s[1],
            (s[2] >> 17) | (s[3] << 47),
            (s[3] >> 34) | (s[4] << 30),
            (s[4] >> 51) | (s[5] << 13),
            (s[6] >> 4) | (s[7] << 60),
            (s[7] >> 21) | (s[8] << 43),
            (s[8] >> 38) | (s[9] << 26),
            (s[9] >> 55) | (s[10] << 9),
        ];

        // 3-step 8x8 byte transpose on r_lo[0..8] into 4 x __m128i (each holding 2 byte columns!)
        let a0 = _mm_set_epi64x(r_lo[4] as i64, r_lo[0] as i64);
        let a1 = _mm_set_epi64x(r_lo[5] as i64, r_lo[1] as i64);
        let a2 = _mm_set_epi64x(r_lo[6] as i64, r_lo[2] as i64);
        let a3 = _mm_set_epi64x(r_lo[7] as i64, r_lo[3] as i64);

        let b0 = _mm_unpacklo_epi8(a0, a1);
        let b1 = _mm_unpackhi_epi8(a0, a1);
        let b2 = _mm_unpacklo_epi8(a2, a3);
        let b3 = _mm_unpackhi_epi8(a2, a3);

        let c0 = _mm_unpacklo_epi16(b0, b2);
        let c1 = _mm_unpackhi_epi16(b0, b2);
        let c2 = _mm_unpacklo_epi16(b1, b3);
        let c3 = _mm_unpackhi_epi16(b1, b3);

        let mut t0 = _mm_unpacklo_epi32(c0, c2);
        let mut t1 = _mm_unpackhi_epi32(c0, c2);
        let mut t2 = _mm_unpacklo_epi32(c1, c3);
        let mut t3 = _mm_unpackhi_epi32(c1, c3);

        let h_raw = _mm_set_epi16(
            r_hi[7] as i16,
            r_hi[6] as i16,
            r_hi[5] as i16,
            r_hi[4] as i16,
            r_hi[3] as i16,
            r_hi[2] as i16,
            r_hi[1] as i16,
            r_hi[0] as i16,
        );
        let shuf = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
        let mut t4 = _mm_shuffle_epi8(h_raw, shuf);

        let mut bytes = [0u8; S648_N81];
        macro_rules! extract_16 {
            ($reg:ident, $base:expr) => {
                for bit in (0..8).rev() {
                    let m = _mm_movemask_epi8($reg) as u16;
                    bytes[$base + bit] = (m & 0xFF) as u8;
                    bytes[$base + 8 + bit] = (m >> 8) as u8;
                    $reg = _mm_add_epi8($reg, $reg);
                }
            };
        }
        extract_16!(t0, 0);
        extract_16!(t1, 16);
        extract_16!(t2, 32);
        extract_16!(t3, 48);
        extract_16!(t4, 64);

        bytes[80] = (((r_hi[0] >> 16) & 1)
            | (((r_hi[1] >> 16) & 1) << 1)
            | (((r_hi[2] >> 16) & 1) << 2)
            | (((r_hi[3] >> 16) & 1) << 3)
            | (((r_hi[4] >> 16) & 1) << 4)
            | (((r_hi[5] >> 16) & 1) << 5)
            | (((r_hi[6] >> 16) & 1) << 6)
            | (((r_hi[7] >> 16) & 1) << 7)) as u8;
        bytes
    }
}

/// Pack 4 elements `[a0, a1, a2, a3]` of $\F_{2^{162}}$ into 81 bytes for `forward_bin_bytes`:
/// Coefficient `idx = 4*c + u` (`c in 0..162`, `u in 0..4`) holds bit `c` of `a_u`.
/// Byte `i in 0..81` has bit `k in 0..8` equal to coefficient `i + 81 * k`.
#[inline(always)]
pub fn pack_4_f2_162_to_s648_bytes(elems: &[F2_162; 4]) -> [u8; S648_N81] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            return unsafe { pack_4_f2_162_to_s648_bytes_bmi2(elems) };
        }
    }
    #[inline(always)]
    fn bit_at(elems: &[F2_162; 4], idx: usize) -> u8 {
        let c = idx >> 2;
        let u = idx & 3;
        ((elems[u].w[c >> 6] >> (c & 63)) & 1) as u8
    }
    let mut bytes = [0u8; S648_N81];
    for i in 0..S648_N81 {
        bytes[i] = bit_at(elems, i)
            | (bit_at(elems, i + 81) << 1)
            | (bit_at(elems, i + 162) << 2)
            | (bit_at(elems, i + 243) << 3)
            | (bit_at(elems, i + 324) << 4)
            | (bit_at(elems, i + 405) << 5)
            | (bit_at(elems, i + 486) << 6)
            | (bit_at(elems, i + 567) << 7);
    }
    bytes
}

/// Extract the 4 $R^{(3)}$ integer polynomials $\pi_u(g)$ from $g \in S$:
/// $\pi_u(g)\[c\] = (-1)^c \cdot g[4c + u]$ for $c \in [0, 162)$, $u \in [0, 4)$.
/// Under $X \mapsto -Y^4$, $\pi_u(c(-Y^4) \cdot g(Y)) = c(X) \cdot \pi_u(g)(X)$ identically over $\Z$!
#[inline]
pub fn unpack_s648_to_4_r162_i64(g: &[i64; S648_D]) -> [[i64; R162_D]; 4] {
    let mut out = [[0i64; R162_D]; 4];
    for c in 0..R162_D {
        let base = c << 2;
        if (c & 1) == 0 {
            out[0][c] = g[base];
            out[1][c] = g[base + 1];
            out[2][c] = g[base + 2];
            out[3][c] = g[base + 3];
        } else {
            out[0][c] = -g[base];
            out[1][c] = -g[base + 1];
            out[2][c] = -g[base + 2];
            out[3][c] = -g[base + 3];
        }
    }
    out
}

/// Signed weight-40 challenge in $R^{(3)} = \Z\[X\]/(X^{162} + X^{81} + 1)$:
/// - Support has exact weight 40 ($\binom{162}{40} > 2^{130.9}$).
/// - Signs in $\{-1, +1\}$ are a deterministic function of the support (LaBinius §5.1.3),
///   guaranteeing **injectivity modulo 2**: distinct challenges always satisfy $c - c' \notin 2 R^{(3)}$!
/// - Embeds into $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ via $X \mapsto -Y^4$.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Challenge162Signed {
    /// Sorted support indices in `0..162`.
    pub pos: [u8; S648_CHALLENGE_WEIGHT],
    /// Deterministic signs `+1` or `-1` derived from `pos`.
    pub sgn: [i8; S648_CHALLENGE_WEIGHT],
}

impl Challenge162Signed {
    /// Deterministic half-balanced sign derivation in $S_{648}$ coordinates from sorted `pos`:
    /// assigns 10 `+1`s and 10 `-1`s in each half of `pos` in $S_{648}$ (converted back to $R^{(3)}$
    /// via $X \mapsto -Y^4$) to cancel $\{0,1\}$ DC amplification while preserving exact mod-2
    /// injectivity from `pos` (Lemma 5.6). Uses 16-bit rejection samples (1 SHAKE256 rate block!).
    fn derive_signs(pos: &[u8; S648_CHALLENGE_WEIGHT]) -> [i8; S648_CHALLENGE_WEIGHT] {
        let mut xof = crate::transcript::Shake256::new();
        xof.absorb(b"TALON_S648_SIGN_V3:");
        xof.absorb(pos);
        let mut buf = [0u8; 64];
        xof.squeeze(&mut buf);
        let mut bpos = 0usize;
        let mut next_u16 = || -> u16 {
            if bpos + 2 > buf.len() {
                xof.squeeze(&mut buf);
                bpos = 0;
            }
            let v = u16::from_le_bytes([buf[bpos], buf[bpos + 1]]);
            bpos += 2;
            v
        };
        const HALF: usize = S648_CHALLENGE_WEIGHT / 2;
        let mut s_s648 = [1i8; S648_CHALLENGE_WEIGHT];
        for half_idx in 0..2 {
            let base = half_idx * HALF;
            let mut deck = [0usize; HALF];
            for i in 0..HALF {
                deck[i] = i;
            }
            for i in 0..(HALF / 2) {
                let rem = (HALF - i) as u16;
                let lim = u16::MAX - (u16::MAX % rem);
                let r = loop {
                    let v = next_u16();
                    if v < lim {
                        break (v % rem) as usize;
                    }
                };
                deck.swap(i, i + r);
                s_s648[base + deck[i]] = -1;
            }
        }
        let mut sgn = [1i8; S648_CHALLENGE_WEIGHT];
        for i in 0..S648_CHALLENGE_WEIGHT {
            let k = pos[i] as usize;
            sgn[i] = if (k & 1) == 0 { s_s648[i] } else { -s_s648[i] };
        }
        sgn
    }

    #[inline]
    fn sample_from_xof(mut xof: crate::transcript::Shake256) -> Self {
        let mut deck = [0u8; R162_D];
        for (i, slot) in deck.iter_mut().enumerate() {
            *slot = i as u8;
        }
        let mut buf = [0u8; 96];
        xof.squeeze(&mut buf);
        let mut bpos = 0usize;
        let mut next_u16 = || -> u16 {
            if bpos + 2 > buf.len() {
                xof.squeeze(&mut buf);
                bpos = 0;
            }
            let v = u16::from_le_bytes([buf[bpos], buf[bpos + 1]]);
            bpos += 2;
            v
        };

        for i in 0..S648_CHALLENGE_WEIGHT {
            let rem = (R162_D - i) as u16;
            let lim = u16::MAX - (u16::MAX % rem);
            let r = loop {
                let v = next_u16();
                if v < lim {
                    break (v % rem) as usize;
                }
            };
            deck.swap(i, i + r);
        }
        let mut pos = [0u8; S648_CHALLENGE_WEIGHT];
        pos.copy_from_slice(&deck[..S648_CHALLENGE_WEIGHT]);
        pos.sort_unstable();
        let sgn = Self::derive_signs(&pos);
        Self { pos, sgn }
    }

    /// Sample one weight-40 signed challenge from transcript `tr` via partial Fisher–Yates.
    pub fn sample(tr: &mut Transcript, label: &[u8]) -> Self {
        Self::sample_from_xof(tr.fork_xof(label))
    }

    /// Sample `n` independent weight-40 signed challenges in parallel from a single Fiat–Shamir seed
    /// (domain-separated SHAKE256 PRF expansion, 1-block 16-bit rejection sampling).
    pub fn sample_vec(tr: &mut Transcript, label: &[u8], n: usize) -> Vec<Self> {
        let seed = tr.challenge_seed(label);
        if n >= 32 && crate::config::num_threads() > 1 {
            crate::config::par_map_range(n, |i| {
                Self::sample_from_xof(crate::transcript::Shake256::from_seed_domain(
                    &seed, i as u64,
                ))
            })
        } else {
            (0..n)
                .map(|i| {
                    Self::sample_from_xof(crate::transcript::Shake256::from_seed_domain(
                        &seed, i as u64,
                    ))
                })
                .collect()
        }
    }

    /// Reduction modulo 2 into $\F_{2^{162}}$ (since $\pm 1 \equiv 1 \pmod 2$).
    pub fn to_f2_162(&self) -> F2_162 {
        let mut w = [0u64; 3];
        for &p in &self.pos {
            let idx = p as usize;
            w[idx >> 6] |= 1u64 << (idx & 63);
        }
        F2_162 { w }
    }

    /// Embed $c(X) \in R^{(3)}$ into $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ via $X \mapsto -Y^4$:
    /// coefficient `4 * k` receives `(-1)^k * c[k]`.
    pub fn to_s648_i16(&self) -> [i16; S648_D] {
        let mut out = [0i16; S648_D];
        for i in 0..S648_CHALLENGE_WEIGHT {
            let k = self.pos[i] as usize;
            let s = self.sgn[i] as i16;
            out[k << 2] = if (k & 1) == 0 { s } else { -s };
        }
        out
    }

    /// Multiply `a(X) in R^{(3)}` by `self` over $\Z$ (used in tests and small ops).
    pub fn mul_r162_i64(&self, a: &[i64; R162_D]) -> [i64; R162_D] {
        let mut cyc = [0i64; 243];
        for t in 0..S648_CHALLENGE_WEIGHT {
            let k = self.pos[t] as usize;
            let s = self.sgn[t] as i64;
            for j in 0..R162_D {
                let mut idx = j + k;
                if idx >= 243 {
                    idx -= 243;
                }
                cyc[idx] += s * a[j];
            }
        }
        let mut out = [0i64; R162_D];
        for r in 0..81 {
            let top = cyc[162 + r];
            out[r] = cyc[r] - top;
            out[81 + r] = cyc[81 + r] - top;
        }
        out
    }
}

/// Exact schoolbook multiplication in $S = \Z\[Y\]/(Y^{648} - Y^{324} + 1)$ over $\Z$ (for tests!).
pub fn mul_s648_schoolbook_i64(a: &[i64; S648_D], b: &[i64; S648_D]) -> [i64; S648_D] {
    let mut raw = [0i64; 2 * S648_D];
    for i in 0..S648_D {
        if a[i] == 0 {
            continue;
        }
        let ai = a[i];
        for j in 0..S648_D {
            raw[i + j] += ai * b[j];
        }
    }
    // Reduce mod (Y^648 - Y^324 + 1): Y^648 = Y^324 - 1, Y^972 = -1
    let mut out = [0i64; S648_D];
    out.copy_from_slice(&raw[..S648_D]);
    for i in S648_D..(S648_D + 324) {
        let v = raw[i];
        let r = i - S648_D;
        out[r] -= v;
        out[r + 324] += v;
    }
    for i in (S648_D + 324)..(2 * S648_D) {
        let v = raw[i];
        let r = i - (S648_D + 324);
        out[r] -= v;
    }
    out
}
