//! Canonical FN-DSA-512 (Falcon v1.2, `fn-dsa 0.3.0`) byte layer, `HashToPoint`,
//! fused Goldilocks-NTT native verification + quotient recovery, and exact compressed-encoding
//! digit decomposition.
//!
//! Matches Aerie's exact FN-DSA v1.2 framing:
//! - Public key (`897` bytes): header `0x09` + 512 canonical big-endian 14-bit residues in `[0, 12288]`.
//! - Padded signature (`666` bytes): header `0x39` + 40-byte salt + 625-byte compressed `s2` body
//!   (rejecting `|s2_j| > 2047`, negative zero, truncated stream, or any nonzero trailing bit/byte).
//! - `HashToPoint`: `salt || SHAKE256(pk_bytes, 64) || 0x00 || 0x00 || message`, reading big-endian
//!   `u16` candidates `< 5 * 12289 = 61445`, reducing mod `12289` and centering to `[-6144, 6144]`.
//!   Note: because `SHAKE256(pk_bytes, 64)` enters `HashToPoint`, a common salt still produces
//!   distinct per-record targets across distinct public keys.

use talon_math::arch::avx512::{Avx512Q64Token, Avx512Vbmi2Token};
use talon_math::config::{num_threads, par_scope};
use talon_math::error::WireError;
use talon_math::field::goldilocks::{GOLDILOCKS_P, GlNttPlan, gl_from_i64, gl_mul_nc};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, q_reduce128};
use talon_math::ring::ifma_ntt512::{
    IfmaNttPlan512, ifma512_from_small_i64, ifma512_to_centered_i64,
};
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};

use crate::error::VerifyError;
use crate::{FALCON_BETA_SQ, FALCON_N, FALCON_Q, PrehashMode, lagrange_four_squares};

/// Canonical FN-DSA-512 public-key byte length (`1` header + `896` payload bytes).
pub const FNDSA_PK_BYTES: usize = 897;
/// Canonical FN-DSA-512 public-key header byte (`0x09`).
pub const FNDSA_PK_HEADER: u8 = 0x09;
/// Canonical FN-DSA-512 padded-signature byte length (`1` header + `40` salt + `625` body).
pub const FNDSA_SIG_BYTES: usize = 666;
/// Canonical FN-DSA-512 padded-signature header byte (`0x39`).
pub const FNDSA_SIG_HEADER: u8 = 0x39;
/// Canonical FN-DSA-512 salt length in bytes.
pub const FNDSA_SALT_BYTES: usize = 40;
/// Length of `hpk = SHAKE256(pk_bytes, 64)`.
pub const FNDSA_HPK_BYTES: usize = 64;
/// Largest coefficient magnitude admitted by Falcon-512 compressed encoding.
pub const FNDSA_COMPRESSED_LIMIT: i16 = 2_047;
/// Exact Falcon-512 unary compressed-body bit budget: `8 * 666 - 328 - 9 * 512 = 392`.
pub const FNDSA_UNARY_BUDGET: u64 = 392;
/// Acceptance threshold `5 * 12289 = 61445` for `HashToPoint`.
const H2P_ACCEPT_BOUND: u16 = 61_445;
const HALF_GL: u64 = GOLDILOCKS_P / 2;

/// Exact multiplicative inverse of `12289` modulo `2^64`.
const INV_12289_U64: u64 = {
    let q = FALCON_Q as u64;
    let mut x = 1u64;
    let mut i = 0;
    while i < 6 {
        x = x.wrapping_mul(2u64.wrapping_sub(q.wrapping_mul(x)));
        i += 1;
    }
    x
};
const _: () = assert!((FALCON_Q as u64).wrapping_mul(INV_12289_U64) == 1);

/// Salt transport mode matching Aerie (`Common`: 40 B in proof; `PerRecord`: `40 * N` B in proof).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FndsaSaltMode {
    Common,
    PerRecord,
}

impl FndsaSaltMode {
    #[inline]
    pub const fn tag(self) -> u8 {
        match self {
            Self::Common => 0,
            Self::PerRecord => 1,
        }
    }
}

/// Transported public salt frame inside an FN-DSA aggregate proof.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FndsaSaltFrame {
    Common([u8; FNDSA_SALT_BYTES]),
    PerRecord(Vec<[u8; FNDSA_SALT_BYTES]>),
}

impl FndsaSaltFrame {
    #[inline]
    pub fn mode(&self) -> FndsaSaltMode {
        match self {
            Self::Common(_) => FndsaSaltMode::Common,
            Self::PerRecord(_) => FndsaSaltMode::PerRecord,
        }
    }

    #[inline]
    pub fn salt_for(&self, index: usize) -> &[u8; FNDSA_SALT_BYTES] {
        match self {
            Self::Common(s) => s,
            Self::PerRecord(v) => &v[index],
        }
    }

    pub fn write_to(&self, w: &mut ByteWriter) {
        match self {
            Self::Common(s) => {
                w.write_u8(0);
                w.write_bytes(s);
            }
            Self::PerRecord(salts) => {
                w.write_u8(1);
                for s in salts {
                    w.write_bytes(s);
                }
            }
        }
    }

    pub fn read_from(r: &mut ByteReader<'_>, n_sigs: usize) -> Result<Self, WireError> {
        match r.read_u8()? {
            0 => {
                let b = r.read_bytes(FNDSA_SALT_BYTES)?;
                let mut salt = [0u8; FNDSA_SALT_BYTES];
                salt.copy_from_slice(b);
                Ok(Self::Common(salt))
            }
            1 => {
                let mut salts = Vec::with_capacity(n_sigs);
                for _ in 0..n_sigs {
                    let b = r.read_bytes(FNDSA_SALT_BYTES)?;
                    let mut salt = [0u8; FNDSA_SALT_BYTES];
                    salt.copy_from_slice(b);
                    salts.push(salt);
                }
                Ok(Self::PerRecord(salts))
            }
            other => Err(WireError::InvalidTag(other)),
        }
    }
}

/// Canonical 897-byte FN-DSA-512 verifying key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FndsaPublicKeyBytes(pub [u8; FNDSA_PK_BYTES]);

impl FndsaPublicKeyBytes {
    /// Validate header and all 512 canonical 14-bit residues `< 12289`.
    pub fn parse(bytes: &[u8]) -> Result<Self, VerifyError> {
        if bytes.len() != FNDSA_PK_BYTES {
            return Err(VerifyError::VerificationFailed(
                "fndsa: public key byte length mismatch (expected 897)",
            ));
        }
        if bytes[0] != FNDSA_PK_HEADER {
            return Err(VerifyError::VerificationFailed(
                "fndsa: public key header mismatch (expected 0x09)",
            ));
        }
        let mut out = [0u8; FNDSA_PK_BYTES];
        out.copy_from_slice(bytes);
        let pk = Self(out);
        let _ = pk.try_decode_centered()?;
        Ok(pk)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8; FNDSA_PK_BYTES] {
        &self.0
    }

    /// Validate and decode all 512 coefficients directly into `out` (centered in `[-6144, 6144]`),
    /// using AVX-512BW 14-bit SIMD unpacking when `avx` is `Some`.
    #[inline]
    pub fn try_decode_centered_into(
        &self,
        avx: Option<Avx512Q64Token>,
        out: &mut [i16; FALCON_N],
    ) -> Result<(), VerifyError> {
        if self.0[0] != FNDSA_PK_HEADER {
            return Err(VerifyError::VerificationFailed(
                "fndsa: public key header mismatch (expected 0x09)",
            ));
        }
        let payload: &[u8; 896] = self.0[1..].try_into().expect("896-byte pk payload");
        if let Some(tok) = avx {
            if tok.unpack_fndsa512_pk(payload, out) {
                return Ok(());
            }
            return Err(VerifyError::VerificationFailed(
                "fndsa: non-canonical public key coefficient >= 12289",
            ));
        }
        for blk in 0..(FALCON_N / 4) {
            let off = blk * 7;
            let w: u64 = ((payload[off] as u64) << 48)
                | ((payload[off + 1] as u64) << 40)
                | ((payload[off + 2] as u64) << 32)
                | ((payload[off + 3] as u64) << 24)
                | ((payload[off + 4] as u64) << 16)
                | ((payload[off + 5] as u64) << 8)
                | (payload[off + 6] as u64);
            let rs = [
                ((w >> 42) & 0x3fff) as u16,
                ((w >> 28) & 0x3fff) as u16,
                ((w >> 14) & 0x3fff) as u16,
                (w & 0x3fff) as u16,
            ];
            let base = blk * 4;
            for k in 0..4 {
                let r = rs[k];
                if r >= FALCON_Q as u16 {
                    return Err(VerifyError::VerificationFailed(
                        "fndsa: non-canonical public key coefficient >= 12289",
                    ));
                }
                out[base + k] = center_u16(r);
            }
        }
        Ok(())
    }

    /// Validate and decode all 512 coefficients into centered `[-6144, 6144]`.
    #[inline]
    pub fn try_decode_centered(&self) -> Result<[i16; FALCON_N], VerifyError> {
        let mut h = [0i16; FALCON_N];
        self.try_decode_centered_into(Avx512Q64Token::try_new(), &mut h)?;
        Ok(h)
    }

    /// Compute `hpk = SHAKE256(pk_bytes, 64)`.
    pub fn hpk(&self) -> [u8; FNDSA_HPK_BYTES] {
        let mut sh = Shake256::new();
        sh.absorb(&self.0);
        let mut out = [0u8; FNDSA_HPK_BYTES];
        sh.squeeze(&mut out);
        out
    }
}

/// Canonical 666-byte FN-DSA-512 padded signature.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FndsaSignatureBytes(pub [u8; FNDSA_SIG_BYTES]);

impl FndsaSignatureBytes {
    /// Validate header, salt slice, and canonical compressed `s2` body.
    pub fn parse(bytes: &[u8]) -> Result<Self, VerifyError> {
        if bytes.len() != FNDSA_SIG_BYTES {
            return Err(VerifyError::VerificationFailed(
                "fndsa: signature byte length mismatch (expected 666)",
            ));
        }
        if bytes[0] != FNDSA_SIG_HEADER {
            return Err(VerifyError::VerificationFailed(
                "fndsa: signature header mismatch (expected 0x39)",
            ));
        }
        let mut out = [0u8; FNDSA_SIG_BYTES];
        out.copy_from_slice(bytes);
        let sig = Self(out);
        let _ = sig.try_decode_s2()?;
        Ok(sig)
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8; FNDSA_SIG_BYTES] {
        &self.0
    }

    #[inline]
    pub fn salt(&self) -> &[u8; FNDSA_SALT_BYTES] {
        self.0[1..1 + FNDSA_SALT_BYTES]
            .try_into()
            .expect("fixed salt slice")
    }

    /// Validate header and strictly decode compressed `s2` coefficients in `[-2047, 2047]`.
    pub fn try_decode_s2(&self) -> Result<[i16; FALCON_N], VerifyError> {
        if self.0[0] != FNDSA_SIG_HEADER {
            return Err(VerifyError::VerificationFailed(
                "fndsa: signature header mismatch (expected 0x39)",
            ));
        }
        let payload = &self.0[1 + FNDSA_SALT_BYTES..];
        let mut s2 = [0i16; FALCON_N];
        decode_compressed_s2(payload, &mut s2)?;
        Ok(s2)
    }
}

/// Exact Falcon-512 compressed `s2` decoder matching `fn-dsa 0.3.0` and `aerie-falcon-native`.
pub fn decode_compressed_s2(payload: &[u8], out: &mut [i16; FALCON_N]) -> Result<(), VerifyError> {
    let mut next = 0usize;
    let mut acc = 0u32;
    let mut pending = 0u32;

    for coeff in out.iter_mut() {
        let Some(&byte) = payload.get(next) else {
            return Err(VerifyError::VerificationFailed(
                "fndsa: truncated signature coefficient stream",
            ));
        };
        next += 1;
        acc = (acc << 8) | u32::from(byte);
        let sign = (acc >> (pending + 7)) & 1;
        let mut mag = (acc >> pending) & 0x7f;

        loop {
            if pending == 0 {
                let Some(&b) = payload.get(next) else {
                    return Err(VerifyError::VerificationFailed(
                        "fndsa: truncated signature unary code",
                    ));
                };
                next += 1;
                acc = (acc << 8) | u32::from(b);
                pending = 8;
            }
            pending -= 1;
            if ((acc >> pending) & 1) != 0 {
                break;
            }
            mag += 128;
            if mag > FNDSA_COMPRESSED_LIMIT as u32 {
                return Err(VerifyError::VerificationFailed(
                    "fndsa: decoded |s2| exceeds 2047",
                ));
            }
        }

        if sign != 0 && mag == 0 {
            return Err(VerifyError::VerificationFailed(
                "fndsa: signature encodes negative zero",
            ));
        }
        let mask = sign.wrapping_neg();
        *coeff = ((mag ^ mask).wrapping_add(sign)) as i16;
    }

    if (acc & ((1u32 << pending) - 1)) != 0 || payload[next..].iter().any(|&b| b != 0) {
        return Err(VerifyError::VerificationFailed(
            "fndsa: nonzero trailing signature padding",
        ));
    }
    Ok(())
}

#[inline(always)]
pub const fn center_u16(r: u16) -> i16 {
    if r > 6_144 {
        (r as i16) - (FALCON_Q as i16)
    } else {
        r as i16
    }
}

#[inline(always)]
fn gl_to_centered_i64(v: u64) -> i64 {
    if v > HALF_GL {
        -((GOLDILOCKS_P - v) as i64)
    } else {
        v as i64
    }
}

/// Exact division-free `num / 12289`.
#[inline(always)]
fn exact_div_12289(num: i64) -> Option<i64> {
    let k = (num as u64).wrapping_mul(INV_12289_U64) as i64;
    if (k as i128) * (FALCON_Q as i128) == (num as i128) {
        Some(k)
    } else {
        None
    }
}

/// Fused Goldilocks-NTT native Falcon-512 verification + `s1` recovery + exact integer quotient `k`:
///
/// Given pre-scaled `h_ntt_scaled = n_inv * NTT_GL512(h)`, decoded `s2`, and `HashToPoint` target `c`:
/// 1. Computes `prod = h * s2` over `Z[X]/(X^512 + 1)` in ONE 512-point Goldilocks NTT.
/// 2. Recovers centered `s1[j] = centered_mod_12289(c[j] - prod[j]) in [-6144, 6144]`.
/// 3. Computes exact quotient `k[j] = (s1[j] + prod[j] - c[j]) / 12289` (`i16`).
/// 4. Checks `||s1||_2^2 + ||s2||_2^2 <= FALCON_BETA_SQ` and returns the remaining norm slack.
///
/// Returns `None` if the signature fails Falcon-512 norm verification or `k[j]` overflows `i16`.
#[inline]
pub fn recover_s1_and_quotient_i16_gl(
    ntt: &GlNttPlan,
    h_ntt_scaled: &[u64; FALCON_N],
    s2: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    s1_out: &mut [i16],
    k_out: &mut [i16],
) -> Option<u64> {
    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = gl_from_i64(s2[j] as i64);
    }
    ntt.forward_nc(&mut s2_hat);
    for j in 0..FALCON_N {
        s2_hat[j] = gl_mul_nc(h_ntt_scaled[j], s2_hat[j]);
    }
    ntt.inverse_unscaled(&mut s2_hat);

    let mut sq: u64 = 0;
    for j in 0..FALCON_N {
        let prod = gl_to_centered_i64(s2_hat[j]);
        let diff = (target_c[j] as i64) - prod;
        let rem = diff.rem_euclid(FALCON_Q);
        let s1_j = if rem > 6_144 { rem - FALCON_Q } else { rem };
        let num = s1_j + prod - (target_c[j] as i64);
        let k_j = exact_div_12289(num)?;
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&k_j) {
            return None;
        }
        s1_out[j] = s1_j as i16;
        k_out[j] = k_j as i16;
        let a = s1_j;
        let b = s2[j] as i64;
        sq += (a * a + b * b) as u64;
        if sq > FALCON_BETA_SQ {
            return None;
        }
    }
    Some(FALCON_BETA_SQ - sq)
}

/// Fused 50-bit AVX-512IFMA (`IfmaNttPlan512`) native Falcon-512 verification + `s1` recovery +
/// exact integer quotient `k` (bit-exact with [`recover_s1_and_quotient_i16_gl`]).
#[inline]
pub fn recover_s1_and_quotient_i16_ifma(
    ntt: &IfmaNttPlan512,
    h_ntt_scaled: &[u64; FALCON_N],
    s2: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    s1_out: &mut [i16],
    k_out: &mut [i16],
) -> Option<u64> {
    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = ifma512_from_small_i64(s2[j] as i64);
    }
    ntt.forward(&mut s2_hat);
    let mut prod_hat = [0u64; FALCON_N];
    ntt.pointwise_mul_general(h_ntt_scaled, &s2_hat, &mut prod_hat);
    ntt.inverse_unscaled(&mut prod_hat);

    let mut sq: u64 = 0;
    for j in 0..FALCON_N {
        let prod = ifma512_to_centered_i64(prod_hat[j]);
        let diff = (target_c[j] as i64) - prod;
        let rem = diff.rem_euclid(FALCON_Q);
        let s1_j = if rem > 6_144 { rem - FALCON_Q } else { rem };
        let num = s1_j + prod - (target_c[j] as i64);
        let k_j = exact_div_12289(num)?;
        if !(i16::MIN as i64..=i16::MAX as i64).contains(&k_j) {
            return None;
        }
        s1_out[j] = s1_j as i16;
        k_out[j] = k_j as i16;
        let a = s1_j;
        let b = s2[j] as i64;
        sq += (a * a + b * b) as u64;
        if sq > FALCON_BETA_SQ {
            return None;
        }
    }
    Some(FALCON_BETA_SQ - sq)
}

/// Decompose a valid compressed-encodable `s2` polynomial into Aerie/FN-DSA balanced digits:
/// - `sigma[j] in {-1, +1}` (using `+1` when `s2[j] == 0`)
/// - `a0[j] in [-4, 3]` (low 3 bits of `|s2[j]|`, shifted by `-4`)
/// - `a1[j] in [-8, 7]` (mid 4 bits of `|s2[j]|`, shifted by `-8`)
/// - `a2[j] in [-8, 7]` (unary high count `floor(|s2[j]| / 128) - 8`)
///
/// Reconstructs `M[j] = a0[j] + 8 * a1[j] + 128 * a2[j] + 1092 = |s2[j]|` and `s2[j] = sigma[j] * M[j]`.
///
/// Also verifies `sum_j (a2[j] + 8) <= 392` and writes the 4-squares budget slack into `bud_slack`.
/// Returns `false` if any `|s2[j]| > 2047` or the unary budget exceeds `392`.
#[inline]
pub fn decompose_s2_fndsa_digits(
    s2: &[i16; FALCON_N],
    sigma_out: &mut [i16],
    a0_out: &mut [i16],
    a1_out: &mut [i16],
    a2_out: &mut [i16],
    bud_slack_out: &mut [i16; 4],
) -> bool {
    let mut unary_sum: u64 = 0;
    for j in 0..FALCON_N {
        let v = s2[j];
        let mag = v.unsigned_abs();
        if mag > FNDSA_COMPRESSED_LIMIT as u16 {
            return false;
        }
        let d0 = (mag & 0x7) as i16;
        let d1 = ((mag >> 3) & 0xf) as i16;
        let d2 = (mag >> 7) as i16;
        debug_assert!((0..=15).contains(&d2));
        sigma_out[j] = if v < 0 { -1 } else { 1 };
        a0_out[j] = d0 - 4;
        a1_out[j] = d1 - 8;
        a2_out[j] = d2 - 8;
        unary_sum += d2 as u64;
    }
    if unary_sum > FNDSA_UNARY_BUDGET {
        return false;
    }
    let rem = FNDSA_UNARY_BUDGET - unary_sum;
    let slack = lagrange_four_squares(rem);
    for c in 0..4 {
        bud_slack_out[c] = slack[c] as i16;
    }
    true
}

/// Scalar `HashToPoint` for one FN-DSA-512 record:
/// `SHAKE256(salt || hpk || 0x00 || 0x00 || message)`.
pub fn hash_to_point_fndsa_one(
    hpk: &[u8; FNDSA_HPK_BYTES],
    salt: &[u8; FNDSA_SALT_BYTES],
    message: &[u8],
) -> [i16; FALCON_N] {
    let mut sh = Shake256::new();
    sh.absorb(salt);
    sh.absorb(hpk);
    sh.absorb(&[0u8, 0u8]);
    sh.absorb(message);

    let mut out = [0i16; FALCON_N];
    let mut filled = 0usize;
    let mut buf = [0u8; 136]; // 1 SHAKE256 rate block
    while filled < FALCON_N {
        sh.squeeze(&mut buf);
        for pair in buf.as_chunks::<2>().0 {
            let cand = u16::from_be_bytes(*pair);
            if cand < H2P_ACCEPT_BOUND {
                out[filled] = center_u16(cand % (FALCON_Q as u16));
                filled += 1;
                if filled == FALCON_N {
                    break;
                }
            }
        }
    }
    out
}

/// Parallel batch computation of `hpk_i = SHAKE256(pk_bytes_i, 64)` using 8-way AVX-512
/// `shake256_x8_squeeze` when available and portable multi-threaded SHAKE256 otherwise.
pub fn hash_verifying_keys_batch(pks: &[FndsaPublicKeyBytes]) -> Vec<[u8; FNDSA_HPK_BYTES]> {
    let n = pks.len();
    let mut hpks = vec![[0u8; FNDSA_HPK_BYTES]; n];
    if n == 0 {
        return hpks;
    }
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let avx = talon_math::arch::avx512::Avx512Q64Token::try_new();

    par_scope(|scope| {
        for (tid, dst_ch) in hpks.chunks_mut(ch).enumerate() {
            let start = tid * ch;
            scope.spawn(move || {
                let len = dst_ch.len();
                let mut i = 0usize;
                if let Some(avx_tok) = avx {
                    while i + 8 <= len {
                        let ins: [&[u8]; 8] =
                            std::array::from_fn(|k| pks[start + i + k].as_bytes().as_slice());
                        let mut o0 = [0u8; FNDSA_HPK_BYTES];
                        let mut o1 = [0u8; FNDSA_HPK_BYTES];
                        let mut o2 = [0u8; FNDSA_HPK_BYTES];
                        let mut o3 = [0u8; FNDSA_HPK_BYTES];
                        let mut o4 = [0u8; FNDSA_HPK_BYTES];
                        let mut o5 = [0u8; FNDSA_HPK_BYTES];
                        let mut o6 = [0u8; FNDSA_HPK_BYTES];
                        let mut o7 = [0u8; FNDSA_HPK_BYTES];
                        {
                            let mut outs: [&mut [u8]; 8] = [
                                &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5, &mut o6,
                                &mut o7,
                            ];
                            avx_tok.shake256_x8_squeeze(ins, &mut outs);
                        }
                        dst_ch[i] = o0;
                        dst_ch[i + 1] = o1;
                        dst_ch[i + 2] = o2;
                        dst_ch[i + 3] = o3;
                        dst_ch[i + 4] = o4;
                        dst_ch[i + 5] = o5;
                        dst_ch[i + 6] = o6;
                        dst_ch[i + 7] = o7;
                        i += 8;
                    }
                }
                while i < len {
                    dst_ch[i] = pks[start + i].hpk();
                    i += 1;
                }
            });
        }
    });
    hpks
}

/// Parallel batch computation of FN-DSA-512 `HashToPoint` targets:
/// `c_i = HashToPoint(salt_i || hpk_i || 0x00 || 0x00 || msg_i)`.
///
/// Uses 8-way AVX-512 `shake256_x8_squeeze` on uniform-length input groups (`1224 B` = 9 rate
/// blocks = 612 candidates, covering 512 acceptances with `>1 - 10^{-25}` probability and exact
/// scalar fallback if any rare lane needs more bytes).
pub fn hash_to_point_fndsa_batch<M: AsRef<[u8]> + Sync>(
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
) -> Vec<[i16; FALCON_N]> {
    let n = hpks.len();
    assert_eq!(messages.len(), n);
    if let FndsaSaltFrame::PerRecord(v) = salts {
        assert_eq!(v.len(), n);
    }
    let mut targets = vec![[0i16; FALCON_N]; n];
    if n == 0 {
        return targets;
    }

    const X8_SQUEEZE_BYTES: usize = 9 * 136; // 1224 B -> 612 big-endian u16 candidates (+11 sigma)
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let avx = Avx512Q64Token::try_new();
    let vbmi2 = Avx512Vbmi2Token::try_new();

    par_scope(|scope| {
        for (tid, dst_ch) in targets.chunks_mut(ch).enumerate() {
            let start = tid * ch;
            scope.spawn(move || {
                let len = dst_ch.len();
                let mut i = 0usize;
                if let Some(avx_tok) = avx {
                    let mut in_bufs: [Vec<u8>; 8] =
                        std::array::from_fn(|_| Vec::with_capacity(256));
                    let mut out_bufs = [[0u8; X8_SQUEEZE_BYTES]; 8];
                    while i + 8 <= len {
                        let mlen0 = messages[start + i].as_ref().len();
                        let uniform_len =
                            (1..8).all(|k| messages[start + i + k].as_ref().len() == mlen0);
                        if uniform_len {
                            for k in 0..8 {
                                let idx = start + i + k;
                                let b = &mut in_bufs[k];
                                b.clear();
                                b.extend_from_slice(salts.salt_for(idx));
                                b.extend_from_slice(&hpks[idx]);
                                b.extend_from_slice(&[0u8, 0u8]);
                                b.extend_from_slice(messages[idx].as_ref());
                            }
                            let ins: [&[u8]; 8] = std::array::from_fn(|k| in_bufs[k].as_slice());
                            {
                                let (b0, rest) = out_bufs.split_at_mut(1);
                                let (b1, rest) = rest.split_at_mut(1);
                                let (b2, rest) = rest.split_at_mut(1);
                                let (b3, rest) = rest.split_at_mut(1);
                                let (b4, rest) = rest.split_at_mut(1);
                                let (b5, rest) = rest.split_at_mut(1);
                                let (b6, b7) = rest.split_at_mut(1);
                                let mut outs: [&mut [u8]; 8] = [
                                    &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0],
                                    &mut b5[0], &mut b6[0], &mut b7[0],
                                ];
                                avx_tok.shake256_x8_squeeze(ins, &mut outs);
                            }
                            for k in 0..8 {
                                let idx = start + i + k;
                                parse_h2p_from_xof_bytes(
                                    &out_bufs[k],
                                    &hpks[idx],
                                    salts.salt_for(idx),
                                    messages[idx].as_ref(),
                                    vbmi2,
                                    &mut dst_ch[i + k],
                                );
                            }
                            i += 8;
                            continue;
                        }
                        let idx = start + i;
                        dst_ch[i] = hash_to_point_fndsa_one(
                            &hpks[idx],
                            salts.salt_for(idx),
                            messages[idx].as_ref(),
                        );
                        i += 1;
                    }
                }
                while i < len {
                    let idx = start + i;
                    dst_ch[i] = hash_to_point_fndsa_one(
                        &hpks[idx],
                        salts.salt_for(idx),
                        messages[idx].as_ref(),
                    );
                    i += 1;
                }
            });
        }
    });
    targets
}

#[inline]
fn dot_i16_q64_portable(
    row: &[i16; FALCON_N],
    up: &[Q64Ext; FALCON_N],
    un: &[Q64Ext; FALCON_N],
) -> Q64Ext {
    let mut c0: u128 = 0;
    let mut c1: u128 = 0;
    for b in 0..FALCON_N {
        let v = row[b] as i64;
        if v >= 0 {
            let w = v as u128;
            c0 += (up[b].c0 as u128) * w;
            c1 += (up[b].c1 as u128) * w;
        } else {
            let w = (-v) as u128;
            c0 += (un[b].c0 as u128) * w;
            c1 += (un[b].c1 as u128) * w;
        }
    }
    Q64Ext {
        c0: q_reduce128(c0),
        c1: q_reduce128(c1),
    }
}

#[inline]
fn parse_h2p_from_xof_bytes(
    buf: &[u8],
    hpk: &[u8; FNDSA_HPK_BYTES],
    salt: &[u8; FNDSA_SALT_BYTES],
    message: &[u8],
    vbmi2: Option<Avx512Vbmi2Token>,
    dst: &mut [i16; FALCON_N],
) {
    if let Some(tok) = vbmi2 {
        if tok.compact_h2p_candidates_falcon512(buf, dst) == FALCON_N {
            return;
        }
    } else {
        let mut filled = 0usize;
        for pair in buf.as_chunks::<2>().0 {
            let cand = u16::from_be_bytes(*pair);
            if cand < H2P_ACCEPT_BOUND {
                dst[filled] = center_u16(cand % (FALCON_Q as u16));
                filled += 1;
                if filled == FALCON_N {
                    return;
                }
            }
        }
    }
    *dst = hash_to_point_fndsa_one(hpk, salt, message);
}

/// Zero-allocation streamed verifier `HashToPoint` contraction:
/// computes `sum_{i=0..N-1} eq_rsig[i] * <eq_rcoef, HashToPoint(salt_i || hpk_i || 0x0000 || msg_i)>`
/// directly from L1-resident 8-row stack buffers (`8 KiB` per thread), eliminating the `32 MiB`
/// `targets` DRAM round-trip on the verifier.
///
/// Bit-exact with `fast_streaming_i16_dot_masked(&hash_to_point_fndsa_batch(...), eq_rcoef, eq_rsig, None)`.
pub fn stream_hash_to_point_fndsa_dot<M: AsRef<[u8]> + Sync>(
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
    eq_rcoef: &[Q64Ext; FALCON_N],
    eq_rsig: &[Q64Ext],
) -> Q64Ext {
    let n = hpks.len();
    assert_eq!(messages.len(), n);
    assert_eq!(eq_rsig.len(), n);
    if let FndsaSaltFrame::PerRecord(v) = salts {
        assert_eq!(v.len(), n);
    }
    if n == 0 {
        return Q64Ext::ZERO;
    }

    const X8_SQUEEZE_BYTES: usize = 9 * 136; // 1224 B -> 612 candidates (+11 sigma)
    const STACK_IN_CAP: usize = 256;
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut parts = vec![Q64ExtAcc::ZERO; nt];
    let avx_q64 = Avx512Q64Token::try_new();
    let vbmi2 = Avx512Vbmi2Token::try_new();

    #[cfg(target_arch = "x86_64")]
    let ifma_plan = talon_math::arch::avx512::Avx512IfmaToken::try_new().map(|tok| {
        (
            tok,
            talon_math::arch::avx512::x86::Avx512FalconDotPlan::new(eq_rcoef),
        )
    });
    let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| eq_rcoef[b].neg());

    par_scope(|scope| {
        let up = eq_rcoef;
        let un = &u_neg;
        #[cfg(target_arch = "x86_64")]
        let ifma_ref = ifma_plan.as_ref();

        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(n);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut acc = Q64ExtAcc::ZERO;
                let mut i = s_start;

                if let Some(avx_tok) = avx_q64 {
                    let mut stack_in = [[0u8; STACK_IN_CAP]; 8];
                    let mut heap_in: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                    let mut out_bufs = [[0u8; X8_SQUEEZE_BYTES]; 8];
                    let mut rows = [[0i16; FALCON_N]; 8];

                    while i + 8 <= s_end {
                        let mlen0 = messages[i].as_ref().len();
                        let uniform_len = (1..8).all(|k| messages[i + k].as_ref().len() == mlen0);
                        if uniform_len {
                            let total_in = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES + 2 + mlen0;
                            if total_in <= STACK_IN_CAP {
                                for k in 0..8 {
                                    let idx = i + k;
                                    let buf = &mut stack_in[k];
                                    buf[..FNDSA_SALT_BYTES].copy_from_slice(salts.salt_for(idx));
                                    buf[FNDSA_SALT_BYTES..FNDSA_SALT_BYTES + FNDSA_HPK_BYTES]
                                        .copy_from_slice(&hpks[idx]);
                                    let p = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES;
                                    buf[p] = 0;
                                    buf[p + 1] = 0;
                                    buf[p + 2..total_in].copy_from_slice(messages[idx].as_ref());
                                }
                                let ins: [&[u8]; 8] =
                                    std::array::from_fn(|k| &stack_in[k][..total_in]);
                                let (b0, rest) = out_bufs.split_at_mut(1);
                                let (b1, rest) = rest.split_at_mut(1);
                                let (b2, rest) = rest.split_at_mut(1);
                                let (b3, rest) = rest.split_at_mut(1);
                                let (b4, rest) = rest.split_at_mut(1);
                                let (b5, rest) = rest.split_at_mut(1);
                                let (b6, b7) = rest.split_at_mut(1);
                                let mut outs: [&mut [u8]; 8] = [
                                    &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0],
                                    &mut b5[0], &mut b6[0], &mut b7[0],
                                ];
                                avx_tok.shake256_x8_squeeze(ins, &mut outs);
                            } else {
                                for k in 0..8 {
                                    let idx = i + k;
                                    let b = &mut heap_in[k];
                                    b.clear();
                                    b.reserve(total_in);
                                    b.extend_from_slice(salts.salt_for(idx));
                                    b.extend_from_slice(&hpks[idx]);
                                    b.extend_from_slice(&[0u8, 0u8]);
                                    b.extend_from_slice(messages[idx].as_ref());
                                }
                                let ins: [&[u8]; 8] =
                                    std::array::from_fn(|k| heap_in[k].as_slice());
                                let (b0, rest) = out_bufs.split_at_mut(1);
                                let (b1, rest) = rest.split_at_mut(1);
                                let (b2, rest) = rest.split_at_mut(1);
                                let (b3, rest) = rest.split_at_mut(1);
                                let (b4, rest) = rest.split_at_mut(1);
                                let (b5, rest) = rest.split_at_mut(1);
                                let (b6, b7) = rest.split_at_mut(1);
                                let mut outs: [&mut [u8]; 8] = [
                                    &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0],
                                    &mut b5[0], &mut b6[0], &mut b7[0],
                                ];
                                avx_tok.shake256_x8_squeeze(ins, &mut outs);
                            }

                            for k in 0..8 {
                                let idx = i + k;
                                parse_h2p_from_xof_bytes(
                                    &out_bufs[k],
                                    &hpks[idx],
                                    salts.salt_for(idx),
                                    messages[idx].as_ref(),
                                    vbmi2,
                                    &mut rows[k],
                                );
                            }

                            #[cfg(target_arch = "x86_64")]
                            if let Some((ifma, plan)) = ifma_ref {
                                let (lo4, hi4) = rows.split_at(4);
                                let r0: &[[i16; FALCON_N]; 4] = lo4.try_into().unwrap();
                                let r1: &[[i16; FALCON_N]; 4] = hi4.try_into().unwrap();
                                let v0 = plan.dot_i16_x4(*ifma, r0);
                                let v1 = plan.dot_i16_x4(*ifma, r1);
                                for k in 0..4 {
                                    acc.add_mul(eq_rsig[i + k], v0[k]);
                                    acc.add_mul(eq_rsig[i + 4 + k], v1[k]);
                                }
                                i += 8;
                                continue;
                            }

                            for k in 0..8 {
                                let rv = dot_i16_q64_portable(&rows[k], up, un);
                                acc.add_mul(eq_rsig[i + k], rv);
                            }
                            i += 8;
                            continue;
                        }

                        let row = hash_to_point_fndsa_one(
                            &hpks[i],
                            salts.salt_for(i),
                            messages[i].as_ref(),
                        );
                        #[cfg(target_arch = "x86_64")]
                        let rv = if let Some((ifma, plan)) = ifma_ref {
                            plan.dot_i16(*ifma, &row)
                        } else {
                            dot_i16_q64_portable(&row, up, un)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let rv = dot_i16_q64_portable(&row, up, un);
                        acc.add_mul(eq_rsig[i], rv);
                        i += 1;
                    }
                }

                while i < s_end {
                    let row =
                        hash_to_point_fndsa_one(&hpks[i], salts.salt_for(i), messages[i].as_ref());
                    #[cfg(target_arch = "x86_64")]
                    let rv = if let Some((ifma, plan)) = ifma_ref {
                        plan.dot_i16(*ifma, &row)
                    } else {
                        dot_i16_q64_portable(&row, up, un)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let rv = dot_i16_q64_portable(&row, up, un);
                    acc.add_mul(eq_rsig[i], rv);
                    i += 1;
                }

                *slot = acc;
            });
        }
    });

    let mut tot = Q64ExtAcc::ZERO;
    for p in parts {
        tot.add_assign(p.finalize());
    }
    tot.finalize()
}

/// Single-pass zero-allocation fused verifier contraction computing BOTH:
/// 1. `c_dot = sum_i eq_c_sig[i] * <eq_rcoef, HashToPoint(salt_i || hpk_i || 0x0000 || msg_i)>`
/// 2. `pk_dot = sum_i w_pk[i] * <u_ring, decode_canonical(pks[i])>`
///    where `w_pk[i] = eq_pk_sig[i] * eq_c_sig[i]` if `multiply_pk_by_eq_c` else `eq_pk_sig[i]`,
///
/// inside ONE parallel barrier with AVX-512VBMI2 `HashToPoint` compaction, AVX-512BW 14-bit PK
/// unpacking, and AVX-512IFMA `dot_i16_x4`.
///
/// Validates EVERY public-key header and all 512 14-bit residues `< 12289` and returns
/// `(c_dot, pk_dot)` bit-exact with calling `stream_hash_to_point_fndsa_dot` +
/// `fast_streaming_fndsa_pk_dot_masked` separately.
#[allow(clippy::too_many_arguments)]
pub fn stream_fndsa_verifier_h2p_and_pk_dot<M: AsRef<[u8]> + Sync>(
    pks: &[FndsaPublicKeyBytes],
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
    eq_rcoef: &[Q64Ext; FALCON_N],
    eq_c_sig: &[Q64Ext],
    u_ring: &[Q64Ext; FALCON_N],
    eq_pk_sig: &[Q64Ext],
    multiply_pk_by_eq_c: bool,
) -> Result<(Q64Ext, Q64Ext), VerifyError> {
    let n = pks.len();
    assert_eq!(hpks.len(), n);
    assert_eq!(messages.len(), n);
    assert_eq!(eq_c_sig.len(), n);
    assert_eq!(eq_pk_sig.len(), n);
    if let FndsaSaltFrame::PerRecord(v) = salts {
        assert_eq!(v.len(), n);
    }
    if n == 0 {
        return Ok((Q64Ext::ZERO, Q64Ext::ZERO));
    }

    const X8_SQUEEZE_BYTES: usize = 9 * 136;
    const STACK_IN_CAP: usize = 256;
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
    let mut errs = vec![false; nt];
    let avx_q64 = Avx512Q64Token::try_new();
    let vbmi2 = Avx512Vbmi2Token::try_new();

    #[cfg(target_arch = "x86_64")]
    let ifma_plans = talon_math::arch::avx512::Avx512IfmaToken::try_new().map(|tok| {
        (
            tok,
            talon_math::arch::avx512::x86::Avx512FalconDotPlan::new(eq_rcoef),
            talon_math::arch::avx512::x86::Avx512FalconDotPlan::new(u_ring),
        )
    });
    let uc_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| eq_rcoef[b].neg());
    let upk_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| u_ring[b].neg());

    par_scope(|scope| {
        let uc_p = eq_rcoef;
        let uc_n = &uc_neg;
        let upk_p = u_ring;
        let upk_n = &upk_neg;
        #[cfg(target_arch = "x86_64")]
        let ifma_ref = ifma_plans.as_ref();

        for (tid, (slot, err_slot)) in parts.iter_mut().zip(errs.iter_mut()).enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(n);
            if s_start >= s_end {
                continue;
            }
            scope.spawn(move || {
                let mut acc_c = Q64ExtAcc::ZERO;
                let mut acc_pk = Q64ExtAcc::ZERO;
                let mut i = s_start;
                let pk_w = |idx: usize| -> Q64Ext {
                    if multiply_pk_by_eq_c {
                        eq_pk_sig[idx].mul(eq_c_sig[idx])
                    } else {
                        eq_pk_sig[idx]
                    }
                };

                if let Some(avx_tok) = avx_q64 {
                    let mut stack_in = [[0u8; STACK_IN_CAP]; 8];
                    let mut heap_in: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                    let mut out_bufs = [[0u8; X8_SQUEEZE_BYTES]; 8];
                    let mut rows = [[0i16; FALCON_N]; 8];

                    while i + 8 <= s_end {
                        let mlen0 = messages[i].as_ref().len();
                        let uniform_len = (1..8).all(|k| messages[i + k].as_ref().len() == mlen0);
                        if uniform_len {
                            let total_in = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES + 2 + mlen0;
                            if total_in <= STACK_IN_CAP {
                                for k in 0..8 {
                                    let idx = i + k;
                                    let buf = &mut stack_in[k];
                                    buf[..FNDSA_SALT_BYTES].copy_from_slice(salts.salt_for(idx));
                                    buf[FNDSA_SALT_BYTES..FNDSA_SALT_BYTES + FNDSA_HPK_BYTES]
                                        .copy_from_slice(&hpks[idx]);
                                    let p = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES;
                                    buf[p] = 0;
                                    buf[p + 1] = 0;
                                    buf[p + 2..total_in].copy_from_slice(messages[idx].as_ref());
                                }
                                let ins: [&[u8]; 8] =
                                    std::array::from_fn(|k| &stack_in[k][..total_in]);
                                let (b0, rest) = out_bufs.split_at_mut(1);
                                let (b1, rest) = rest.split_at_mut(1);
                                let (b2, rest) = rest.split_at_mut(1);
                                let (b3, rest) = rest.split_at_mut(1);
                                let (b4, rest) = rest.split_at_mut(1);
                                let (b5, rest) = rest.split_at_mut(1);
                                let (b6, b7) = rest.split_at_mut(1);
                                let mut outs: [&mut [u8]; 8] = [
                                    &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0],
                                    &mut b5[0], &mut b6[0], &mut b7[0],
                                ];
                                avx_tok.shake256_x8_squeeze(ins, &mut outs);
                            } else {
                                for k in 0..8 {
                                    let idx = i + k;
                                    let b = &mut heap_in[k];
                                    b.clear();
                                    b.reserve(total_in);
                                    b.extend_from_slice(salts.salt_for(idx));
                                    b.extend_from_slice(&hpks[idx]);
                                    b.extend_from_slice(&[0u8, 0u8]);
                                    b.extend_from_slice(messages[idx].as_ref());
                                }
                                let ins: [&[u8]; 8] =
                                    std::array::from_fn(|k| heap_in[k].as_slice());
                                let (b0, rest) = out_bufs.split_at_mut(1);
                                let (b1, rest) = rest.split_at_mut(1);
                                let (b2, rest) = rest.split_at_mut(1);
                                let (b3, rest) = rest.split_at_mut(1);
                                let (b4, rest) = rest.split_at_mut(1);
                                let (b5, rest) = rest.split_at_mut(1);
                                let (b6, b7) = rest.split_at_mut(1);
                                let mut outs: [&mut [u8]; 8] = [
                                    &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0],
                                    &mut b5[0], &mut b6[0], &mut b7[0],
                                ];
                                avx_tok.shake256_x8_squeeze(ins, &mut outs);
                            }

                            // 1) Compact 8 HashToPoint targets + contract against `eq_rcoef`
                            for k in 0..8 {
                                let idx = i + k;
                                parse_h2p_from_xof_bytes(
                                    &out_bufs[k],
                                    &hpks[idx],
                                    salts.salt_for(idx),
                                    messages[idx].as_ref(),
                                    vbmi2,
                                    &mut rows[k],
                                );
                            }
                            #[cfg(target_arch = "x86_64")]
                            if let Some((ifma, plan_c, plan_pk)) = ifma_ref {
                                let (lo4, hi4) = rows.split_at(4);
                                let r0: &[[i16; FALCON_N]; 4] = lo4.try_into().unwrap();
                                let r1: &[[i16; FALCON_N]; 4] = hi4.try_into().unwrap();
                                let c0 = plan_c.dot_i16_x4(*ifma, r0);
                                let c1 = plan_c.dot_i16_x4(*ifma, r1);
                                for k in 0..4 {
                                    acc_c.add_mul(eq_c_sig[i + k], c0[k]);
                                    acc_c.add_mul(eq_c_sig[i + 4 + k], c1[k]);
                                }
                                // 2) Reuse L1 `rows` to unpack 8 canonical PKs + contract against `u_ring`
                                for k in 0..8 {
                                    if pks[i + k]
                                        .try_decode_centered_into(Some(avx_tok), &mut rows[k])
                                        .is_err()
                                    {
                                        *err_slot = true;
                                        return;
                                    }
                                }
                                let (lo4, hi4) = rows.split_at(4);
                                let p0: &[[i16; FALCON_N]; 4] = lo4.try_into().unwrap();
                                let p1: &[[i16; FALCON_N]; 4] = hi4.try_into().unwrap();
                                let v0 = plan_pk.dot_i16_x4(*ifma, p0);
                                let v1 = plan_pk.dot_i16_x4(*ifma, p1);
                                for k in 0..4 {
                                    acc_pk.add_mul(pk_w(i + k), v0[k]);
                                    acc_pk.add_mul(pk_w(i + 4 + k), v1[k]);
                                }
                                i += 8;
                                continue;
                            }

                            for k in 0..8 {
                                let rv = dot_i16_q64_portable(&rows[k], uc_p, uc_n);
                                acc_c.add_mul(eq_c_sig[i + k], rv);
                                if pks[i + k]
                                    .try_decode_centered_into(Some(avx_tok), &mut rows[k])
                                    .is_err()
                                {
                                    *err_slot = true;
                                    return;
                                }
                                let pv = dot_i16_q64_portable(&rows[k], upk_p, upk_n);
                                acc_pk.add_mul(pk_w(i + k), pv);
                            }
                            i += 8;
                            continue;
                        }

                        let c_row = hash_to_point_fndsa_one(
                            &hpks[i],
                            salts.salt_for(i),
                            messages[i].as_ref(),
                        );
                        let mut h_row = [0i16; FALCON_N];
                        if pks[i]
                            .try_decode_centered_into(Some(avx_tok), &mut h_row)
                            .is_err()
                        {
                            *err_slot = true;
                            return;
                        }
                        #[cfg(target_arch = "x86_64")]
                        let (cv, pv) = if let Some((ifma, plan_c, plan_pk)) = ifma_ref {
                            (
                                plan_c.dot_i16(*ifma, &c_row),
                                plan_pk.dot_i16(*ifma, &h_row),
                            )
                        } else {
                            (
                                dot_i16_q64_portable(&c_row, uc_p, uc_n),
                                dot_i16_q64_portable(&h_row, upk_p, upk_n),
                            )
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let (cv, pv) = (
                            dot_i16_q64_portable(&c_row, uc_p, uc_n),
                            dot_i16_q64_portable(&h_row, upk_p, upk_n),
                        );
                        acc_c.add_mul(eq_c_sig[i], cv);
                        acc_pk.add_mul(pk_w(i), pv);
                        i += 1;
                    }
                }

                let mut h_row = [0i16; FALCON_N];
                while i < s_end {
                    let c_row =
                        hash_to_point_fndsa_one(&hpks[i], salts.salt_for(i), messages[i].as_ref());
                    if pks[i]
                        .try_decode_centered_into(avx_q64, &mut h_row)
                        .is_err()
                    {
                        *err_slot = true;
                        return;
                    }
                    #[cfg(target_arch = "x86_64")]
                    let (cv, pv) = if let Some((ifma, plan_c, plan_pk)) = ifma_ref {
                        (
                            plan_c.dot_i16(*ifma, &c_row),
                            plan_pk.dot_i16(*ifma, &h_row),
                        )
                    } else {
                        (
                            dot_i16_q64_portable(&c_row, uc_p, uc_n),
                            dot_i16_q64_portable(&h_row, upk_p, upk_n),
                        )
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let (cv, pv) = (
                        dot_i16_q64_portable(&c_row, uc_p, uc_n),
                        dot_i16_q64_portable(&h_row, upk_p, upk_n),
                    );
                    acc_c.add_mul(eq_c_sig[i], cv);
                    acc_pk.add_mul(pk_w(i), pv);
                    i += 1;
                }

                *slot = (acc_c, acc_pk);
            });
        }
    });

    if errs.into_iter().any(|e| e) {
        return Err(VerifyError::VerificationFailed(
            "fndsa: invalid canonical public key in verifier batch",
        ));
    }
    let mut tot_c = Q64ExtAcc::ZERO;
    let mut tot_pk = Q64ExtAcc::ZERO;
    for (ac, apk) in parts {
        tot_c.add_assign(ac.finalize());
        tot_pk.add_assign(apk.finalize());
    }
    Ok((tot_c.finalize(), tot_pk.finalize()))
}

/// Parallel binding of the full FN-DSA public statement `(N, salt_mode, bitmask, hpk_i, salt_i, msg_i)`
/// into the Fiat-Shamir transcript, reusing `hpks` already computed for `HashToPoint`.
pub fn absorb_fndsa_statement<M: AsRef<[u8]> + Sync>(
    tr: &mut Transcript,
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
    bitmask: &[bool],
    mode: PrehashMode,
) {
    let n = hpks.len();
    assert_eq!(messages.len(), n);
    assert_eq!(bitmask.len(), n);

    tr.absorb_bytes(b"fndsa_n", &(n as u64).to_le_bytes());
    tr.absorb_bytes(b"fndsa_smode", &[salts.mode().tag()]);
    let bm_bytes: Vec<u8> = bitmask.iter().map(|&b| b as u8).collect();
    tr.absorb_bytes(b"fndsa_bm", &bm_bytes);
    if let FndsaSaltFrame::Common(s) = salts {
        tr.absorb_bytes(b"fndsa_csalt", s);
    }

    const LEAF_RECS: usize = 64;
    let n_leaves = n.div_ceil(LEAF_RECS);
    let mut flat = vec![0u8; n_leaves * 32];

    let fill_leaf = |leaf_idx: usize, out: &mut Vec<u8>| {
        let lo = leaf_idx * LEAF_RECS;
        let hi = (lo + LEAF_RECS).min(n);
        out.clear();
        out.extend_from_slice(&(leaf_idx as u32).to_le_bytes());
        for i in lo..hi {
            out.extend_from_slice(&hpks[i]);
            if matches!(salts, FndsaSaltFrame::PerRecord(_)) {
                out.extend_from_slice(salts.salt_for(i));
            }
            let msg = messages[i].as_ref();
            out.extend_from_slice(&(msg.len() as u64).to_le_bytes());
            out.extend_from_slice(msg);
        }
    };

    match mode {
        PrehashMode::Shake256 => {
            let n_groups = n_leaves.div_ceil(8);
            let nt = num_threads().min(n_groups).max(1);
            let grp_ch = n_groups.div_ceil(nt);
            let avx = talon_math::arch::avx512::Avx512Q64Token::try_new();

            par_scope(|scope| {
                for (tid, dst_ch) in flat.chunks_mut(grp_ch * 8 * 32).enumerate() {
                    let g_start = tid * grp_ch;
                    let g_end = (g_start + grp_ch).min(n_groups);
                    scope.spawn(move || {
                        if let Some(avx_tok) = avx {
                            let mut bufs: [Vec<u8>; 8] =
                                std::array::from_fn(|_| Vec::with_capacity(8192));
                            for gid in g_start..g_end {
                                let base = gid * 8;
                                let cnt = (n_leaves - base).min(8);
                                let local_off = (gid - g_start) * 8 * 32;
                                for k in 0..cnt {
                                    fill_leaf(base + k, &mut bufs[k]);
                                }
                                let uniform =
                                    cnt == 8 && (1..8).all(|k| bufs[k].len() == bufs[0].len());
                                if uniform {
                                    let refs: [&[u8]; 8] =
                                        std::array::from_fn(|k| bufs[k].as_slice());
                                    let digs = avx_tok.shake256_x8_32(refs);
                                    for k in 0..8 {
                                        dst_ch[local_off + k * 32..local_off + (k + 1) * 32]
                                            .copy_from_slice(&digs[k]);
                                    }
                                } else {
                                    for k in 0..cnt {
                                        let mut h = Shake256::new();
                                        h.absorb(&bufs[k]);
                                        h.squeeze(
                                            &mut dst_ch
                                                [local_off + k * 32..local_off + (k + 1) * 32],
                                        );
                                    }
                                }
                            }
                        } else {
                            let mut buf = Vec::with_capacity(8192);
                            for gid in g_start..g_end {
                                let base = gid * 8;
                                let cnt = (n_leaves - base).min(8);
                                let local_off = (gid - g_start) * 8 * 32;
                                for k in 0..cnt {
                                    fill_leaf(base + k, &mut buf);
                                    let mut h = Shake256::new();
                                    h.absorb(&buf);
                                    h.squeeze(
                                        &mut dst_ch[local_off + k * 32..local_off + (k + 1) * 32],
                                    );
                                }
                            }
                        }
                    });
                }
            });
            tr.absorb_bytes(b"fndsa_stmt_shake", &flat);
        }
        PrehashMode::Blake3 => {
            let nt = num_threads().min(n_leaves).max(1);
            let lf_ch = n_leaves.div_ceil(nt);
            par_scope(|scope| {
                for (tid, dst_ch) in flat.chunks_mut(lf_ch * 32).enumerate() {
                    let l_start = tid * lf_ch;
                    let l_end = (l_start + lf_ch).min(n_leaves);
                    scope.spawn(move || {
                        let mut buf = Vec::with_capacity(8192);
                        for leaf_idx in l_start..l_end {
                            fill_leaf(leaf_idx, &mut buf);
                            let dig = blake3::hash(&buf);
                            let off = (leaf_idx - l_start) * 32;
                            dst_ch[off..off + 32].copy_from_slice(dig.as_bytes());
                        }
                    });
                }
            });
            tr.absorb_bytes(b"fndsa_stmt_b3", &flat);
        }
    }
}

/// Complete honest FN-DSA-512 benchmark/test corpus matching Aerie's exact `fn-dsa 0.3.0` fixture
/// generator (distinct keypairs, distinct messages, real `fn-dsa` signing in raw empty-context mode).
#[derive(Clone, Debug)]
pub struct FndsaCorpus {
    pub pks: Vec<FndsaPublicKeyBytes>,
    pub messages: Vec<Vec<u8>>,
    pub sigs: Vec<FndsaSignatureBytes>,
    pub salt_mode: FndsaSaltMode,
}

#[cfg(any(test, feature = "fndsa-corpus"))]
mod corpus_gen {
    use super::*;
    use fn_dsa::{
        CryptoRng, DomainContext, HASH_ID_RAW, KeyPairGenerator, KeyPairGenerator512, RngCore,
        SigningKey, SigningKey512, sign_key_size, signature_size, vrfy_key_size,
    };

    struct FixtureRng {
        xof: Shake256,
        supplied_salt: Option<[u8; FNDSA_SALT_BYTES]>,
    }

    impl FixtureRng {
        fn new(seed: u64, record_index: u64) -> Self {
            let mut xof = Shake256::new();
            xof.absorb(b"aerie-orthus/honest-fixture-rng/v1");
            xof.absorb(&seed.to_le_bytes());
            xof.absorb(&record_index.to_le_bytes());
            Self {
                xof,
                supplied_salt: None,
            }
        }
    }

    impl RngCore for FixtureRng {
        fn next_u32(&mut self) -> u32 {
            self.xof.squeeze_u32()
        }

        fn next_u64(&mut self) -> u64 {
            self.xof.squeeze_u64()
        }

        fn fill_bytes(&mut self, dest: &mut [u8]) {
            if let (Some(salt), FNDSA_SALT_BYTES) = (self.supplied_salt, dest.len()) {
                dest.copy_from_slice(&salt);
            } else {
                self.xof.squeeze(dest);
            }
        }

        fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), fn_dsa::RngError> {
            self.fill_bytes(dest);
            Ok(())
        }
    }

    impl CryptoRng for FixtureRng {}

    fn common_fixture_salt(seed: u64) -> [u8; FNDSA_SALT_BYTES] {
        let mut sh = Shake256::new();
        sh.absorb(b"aerie-orthus/honest-common-salt/v1");
        sh.absorb(&seed.to_le_bytes());
        sh.absorb(&(FALCON_N as u32).to_le_bytes());
        let mut salt = [0u8; FNDSA_SALT_BYTES];
        sh.squeeze(&mut salt);
        salt
    }

    /// Generate `n_sigs` real, distinct `fn-dsa 0.3.0` Falcon-512 keypairs, messages, and padded
    /// signatures in parallel using Aerie's exact seed/domain framing.
    pub fn generate_honest_fndsa512_corpus(
        n_sigs: usize,
        seed: u64,
        salt_mode: FndsaSaltMode,
    ) -> FndsaCorpus {
        let supplied_salt = match salt_mode {
            FndsaSaltMode::Common => Some(common_fixture_salt(seed)),
            FndsaSaltMode::PerRecord => None,
        };
        let mut records: Vec<(FndsaPublicKeyBytes, Vec<u8>, FndsaSignatureBytes)> = (0..n_sigs)
            .map(|_| {
                (
                    FndsaPublicKeyBytes([0u8; FNDSA_PK_BYTES]),
                    Vec::new(),
                    FndsaSignatureBytes([0u8; FNDSA_SIG_BYTES]),
                )
            })
            .collect();

        let nt = num_threads().min(n_sigs).max(1);
        let ch = n_sigs.div_ceil(nt);
        par_scope(|scope| {
            for (tid, slot_ch) in records.chunks_mut(ch).enumerate() {
                let start = tid * ch;
                scope.spawn(move || {
                    let mut sk = vec![0u8; sign_key_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut vk = vec![0u8; vrfy_key_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut sig = vec![0u8; signature_size(fn_dsa::FN_DSA_LOGN_512)];
                    let mut kgen = KeyPairGenerator512::default();
                    for (loc, slot) in slot_ch.iter_mut().enumerate() {
                        let idx = start + loc;
                        let mut rng = FixtureRng::new(seed, idx as u64);
                        kgen.keygen(fn_dsa::FN_DSA_LOGN_512, &mut rng, &mut sk, &mut vk);
                        let mut signer =
                            SigningKey512::decode(&sk).expect("fn-dsa SigningKey512 decode failed");
                        rng.supplied_salt = supplied_salt;
                        let msg = format!("Aerie-Orthus honest fixture record {idx}").into_bytes();
                        signer.sign(&mut rng, &DomainContext(b""), &HASH_ID_RAW, &msg, &mut sig);
                        let pk = FndsaPublicKeyBytes::parse(&vk)
                            .expect("generated fn-dsa PK failed canonical parse");
                        let sg = FndsaSignatureBytes::parse(&sig)
                            .expect("generated fn-dsa sig failed canonical parse");
                        *slot = (pk, msg, sg);
                    }
                });
            }
        });

        let mut pks = Vec::with_capacity(n_sigs);
        let mut messages = Vec::with_capacity(n_sigs);
        let mut sigs = Vec::with_capacity(n_sigs);
        for (pk, msg, sg) in records {
            pks.push(pk);
            messages.push(msg);
            sigs.push(sg);
        }
        FndsaCorpus {
            pks,
            messages,
            sigs,
            salt_mode,
        }
    }
}

#[cfg(any(test, feature = "fndsa-corpus"))]
pub use corpus_gen::generate_honest_fndsa512_corpus;
