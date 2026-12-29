//! Canonical FN-DSA-512 wire framing (`897`-byte PK, `666`-byte padded signature, salt frame),
//! compressed `s2` decoding, balanced digit decomposition, fused IFMA-512 `s1` + quotient recovery,
//! and shared prover input preparation.

use std::time::Instant;

use talon_math::arch::avx512::Avx512Q64Token;
use talon_math::config::{num_threads, par_map_range, par_scope};
use talon_math::error::WireError;
use talon_math::field::q64::{Q64Ext, build_eq_table_q64_lsb, challenge_q64_ext_vec};
use talon_math::ring::ifma_ntt512::{
    IfmaNttPlan512, ifma512_from_small_i64, ifma512_to_centered_i64,
};
use talon_math::transcript::{Shake256, Transcript};
use talon_math::wire::{ByteReader, ByteWriter};

use super::algebraic::FndsaProveProfile;
use super::hash_stream::{
    absorb_fndsa_statement, hash_to_point_fndsa_batch, hash_verifying_keys_batch,
};
use super::{
    FNDSA_COMPRESSED_LIMIT, FNDSA_HPK_BYTES, FNDSA_PK_BYTES, FNDSA_PK_HEADER, FNDSA_SALT_BYTES,
    FNDSA_SIG_BODY_BYTES, FNDSA_SIG_BYTES, FNDSA_SIG_HEADER, FNDSA_UNARY_BUDGET,
};
use crate::error::VerifyError;
use crate::ntt_ring::exact_div_falcon_q;
use crate::{FALCON_BETA_SQ, FALCON_N, FALCON_Q, PrehashMode, lagrange_four_squares};

/// Salt transport mode (`Common`: 40 B in proof; `PerRecord`: `40 * N` B in proof).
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

    /// Validate that this salt frame covers `n_sigs` records without panicking.
    #[inline]
    pub fn validate_len(&self, n_sigs: usize) -> Result<(), VerifyError> {
        if let Self::PerRecord(v) = self
            && v.len() != n_sigs
        {
            return Err(VerifyError::VerificationFailed(
                "fndsa: per-record salt frame length mismatch",
            ));
        }
        Ok(())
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
                let total = n_sigs
                    .checked_mul(FNDSA_SALT_BYTES)
                    .ok_or(WireError::UnexpectedEof)?;
                let raw = r.read_bytes(total)?;
                let mut salts = Vec::with_capacity(n_sigs);
                salts.extend_from_slice(raw.as_chunks::<FNDSA_SALT_BYTES>().0);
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
        let Ok(payload) = <&[u8; 896]>::try_from(&self.0[1..]) else {
            return Err(VerifyError::VerificationFailed(
                "fndsa: public key payload length mismatch",
            ));
        };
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
            .expect("fixed 40-byte salt slice")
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

/// Exact Falcon-512 compressed `s2` decoder matching `fn-dsa 0.3.0`.
///
/// Enforces exact 625-byte padded payload length (implicitly capping unary bits at `392`),
/// `|s2_j| <= 2047`, no negative-zero encodings, and all-zero trailing padding bits/bytes.
pub fn decode_compressed_s2(payload: &[u8], out: &mut [i16; FALCON_N]) -> Result<(), VerifyError> {
    if payload.len() != FNDSA_SIG_BODY_BYTES {
        return Err(VerifyError::VerificationFailed(
            "fndsa: signature body length mismatch (expected 625)",
        ));
    }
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

/// Center an unsigned residue `r in [0, 12288]` into `[-6144, 6144]`.
#[inline(always)]
pub const fn center_u16(r: u16) -> i16 {
    if r > 6_144 {
        (r as i16) - (FALCON_Q as i16)
    } else {
        r as i16
    }
}

/// Shared centering, division-free quotient extraction, and Falcon-512 norm check given
/// centered integer convolution products `prod[j] = (h * s2 mod X^512+1)[j]`.
#[inline]
fn recover_s1_and_quotient_from_prod(
    prod: &[i64; FALCON_N],
    s2: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    s1_out: &mut [i16],
    k_out: &mut [i16],
) -> Option<u64> {
    let mut sq: u64 = 0;
    for j in 0..FALCON_N {
        let p_j = prod[j];
        let diff = (target_c[j] as i64) - p_j;
        let rem = diff.rem_euclid(FALCON_Q);
        let s1_j = if rem > 6_144 { rem - FALCON_Q } else { rem };
        let num = s1_j + p_j - (target_c[j] as i64);
        let k_j = exact_div_falcon_q(num)?;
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

/// Differential-test Goldilocks-NTT reference for [`recover_s1_and_quotient_i16_ifma`].
#[cfg(test)]
#[inline]
pub(crate) fn recover_s1_and_quotient_i16_gl(
    ntt: &talon_math::field::goldilocks::GlNttPlan,
    h_ntt_scaled: &[u64; FALCON_N],
    s2: &[i16; FALCON_N],
    target_c: &[i16; FALCON_N],
    s1_out: &mut [i16],
    k_out: &mut [i16],
) -> Option<u64> {
    use talon_math::field::goldilocks::{gl_from_i64, gl_mul_nc};

    let mut s2_hat = [0u64; FALCON_N];
    for j in 0..FALCON_N {
        s2_hat[j] = gl_from_i64(s2[j] as i64);
    }
    ntt.forward_nc(&mut s2_hat);
    for j in 0..FALCON_N {
        s2_hat[j] = gl_mul_nc(h_ntt_scaled[j], s2_hat[j]);
    }
    ntt.inverse_unscaled(&mut s2_hat);
    let prod: [i64; FALCON_N] =
        std::array::from_fn(|j| crate::ntt_ring::gl_to_centered_i64(s2_hat[j]));
    recover_s1_and_quotient_from_prod(&prod, s2, target_c, s1_out, k_out)
}

/// Fused 50-bit AVX-512IFMA (`IfmaNttPlan512`) native Falcon-512 verification + `s1` recovery +
/// exact integer quotient `k`:
/// 1. Computes `prod = h * s2` over `Z[X]/(X^512 + 1)` via ONE 512-point IFMA NTT.
/// 2. Recovers centered `s1[j] = centered_mod_12289(c[j] - prod[j]) in [-6144, 6144]`.
/// 3. Computes exact quotient `k[j] = (s1[j] + prod[j] - c[j]) / 12289` (`i16`).
/// 4. Checks `||s1||_2^2 + ||s2||_2^2 <= FALCON_BETA_SQ` and returns remaining norm slack.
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
    let prod: [i64; FALCON_N] = std::array::from_fn(|j| ifma512_to_centered_i64(prod_hat[j]));
    recover_s1_and_quotient_from_prod(&prod, s2, target_c, s1_out, k_out)
}

/// Decompose a valid compressed-encodable `s2` polynomial into balanced compressed-encoding digits:
/// - `sigma[j] in {-1, +1}` (using `+1` when `s2[j] == 0`)
/// - `a0[j] in [-4, 3]` (low 3 bits of `|s2[j]|`, shifted by `-4`)
/// - `a1[j] in [-8, 7]` (mid 4 bits of `|s2[j]|`, shifted by `-8`)
/// - `a2[j] in [-8, 7]` (unary high count `floor(|s2[j]| / 128) - 8`)
///
/// Reconstructs `M[j] = a0[j] + 8 * a1[j] + 128 * a2[j] + 1092 = |s2[j]|` and `s2[j] = sigma[j] * M[j]`.
/// Also verifies `sum_j (a2[j] + 8) <= 392` and writes the 4-squares budget slack into `bud_slack`.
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

/// Extract and validate the salt frame from raw canonical signatures according to `salt_mode`.
pub(crate) fn extract_salt_frame(
    sigs: &[FndsaSignatureBytes],
    salt_mode: FndsaSaltMode,
) -> Result<FndsaSaltFrame, VerifyError> {
    if sigs.is_empty() {
        return Err(VerifyError::VerificationFailed(
            "fndsa: empty signature batch",
        ));
    }
    match salt_mode {
        FndsaSaltMode::Common => {
            let first = *sigs[0].salt();
            if sigs.iter().any(|s| s.salt() != &first) {
                return Err(VerifyError::VerificationFailed(
                    "fndsa: common-salt mode received mismatched signature salts",
                ));
            }
            Ok(FndsaSaltFrame::Common(first))
        }
        FndsaSaltMode::PerRecord => Ok(FndsaSaltFrame::PerRecord(
            sigs.iter().map(|s| *s.salt()).collect(),
        )),
    }
}

/// Pre-decoded canonical FN-DSA prover inputs shared by algebraic and full compressed-encoding modes.
pub(crate) struct PreparedFndsaInputs {
    pub salts: FndsaSaltFrame,
    pub s2_polys: Vec<[i16; FALCON_N]>,
    pub targets: Vec<[i16; FALCON_N]>,
    pub h_ntt_ifma: Vec<[u64; FALCON_N]>,
}

/// Decode canonical PKs & signatures, compute `hpk` + `HashToPoint`, bind the statement into `tr`,
/// and compute pre-scaled 50-bit IFMA NTTs of `h_i` (dropping raw `h_polys` immediately).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_fndsa_prover_inputs<M: AsRef<[u8]> + Sync>(
    pks: &[FndsaPublicKeyBytes],
    messages: &[M],
    sigs: &[FndsaSignatureBytes],
    salt_mode: FndsaSaltMode,
    prehash_mode: PrehashMode,
    ntt_ifma512: &IfmaNttPlan512,
    tr: &mut Transcript,
    prof: &mut FndsaProveProfile,
) -> Result<PreparedFndsaInputs, VerifyError> {
    let n_sigs = pks.len();
    let bitmask = vec![true; n_sigs];

    // 1. Decode canonical PKs & signatures + validate salt frame.
    let t_dec = Instant::now();
    let salts = extract_salt_frame(sigs, salt_mode)?;
    let mut h_polys = vec![[0i16; FALCON_N]; n_sigs];
    let mut s2_polys = vec![[0i16; FALCON_N]; n_sigs];
    {
        let nt = num_threads().min(n_sigs).max(1);
        let ch = n_sigs.div_ceil(nt);
        let mut errs = vec![false; nt];
        let avx = Avx512Q64Token::try_new();
        par_scope(|scope| {
            for (tid, ((h_ch, s2_ch), err_slot)) in h_polys
                .chunks_mut(ch)
                .zip(s2_polys.chunks_mut(ch))
                .zip(errs.iter_mut())
                .enumerate()
            {
                let start = tid * ch;
                scope.spawn(move || {
                    for loc in 0..h_ch.len() {
                        let idx = start + loc;
                        if pks[idx]
                            .try_decode_centered_into(avx, &mut h_ch[loc])
                            .is_err()
                        {
                            *err_slot = true;
                            return;
                        }
                        let Ok(s2) = sigs[idx].try_decode_s2() else {
                            *err_slot = true;
                            return;
                        };
                        s2_ch[loc] = s2;
                    }
                });
            }
        });
        if errs.into_iter().any(|e| e) {
            return Err(VerifyError::VerificationFailed(
                "fndsa: malformed canonical PK or signature bytes",
            ));
        }
    }
    prof.prep_decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;

    // 2. Hash verifying keys (`hpk = SHAKE256(pk, 64)`) and derive distinct FN-DSA targets.
    let t_h2p = Instant::now();
    let hpks = hash_verifying_keys_batch(pks);
    let targets = hash_to_point_fndsa_batch(&hpks, &salts, messages);
    prof.prep_h2p_ms = t_h2p.elapsed().as_secs_f64() * 1e3;

    // 3. Bind full FN-DSA public statement into transcript (reusing `hpks`), then drop `hpks`.
    let t_stmt = Instant::now();
    absorb_fndsa_statement(tr, &hpks, &salts, messages, &bitmask, prehash_mode)?;
    drop(hpks);
    prof.stmt_hash_ms = t_stmt.elapsed().as_secs_f64() * 1e3;

    // 4. Pre-scaled 50-bit IFMA NTTs of `h_i`, dropping `h_polys` immediately to minimize peak RSS.
    let t_hntt = Instant::now();
    let h_ntt_ifma: Vec<[u64; FALCON_N]> =
        par_map_range(n_sigs, |i| ntt_ifma512.forward_i16_scaled(&h_polys[i]));
    drop(h_polys);
    prof.h_ntt_ms = t_hntt.elapsed().as_secs_f64() * 1e3;

    Ok(PreparedFndsaInputs {
        salts,
        s2_polys,
        targets,
        h_ntt_ifma,
    })
}

/// Panic-free fixed-size challenge array extraction from the Fiat-Shamir transcript.
#[inline]
pub(crate) fn challenge_q64_ext_array<const K: usize>(
    tr: &mut Transcript,
    label: &[u8],
) -> [Q64Ext; K] {
    let v = challenge_q64_ext_vec(tr, label, K);
    std::array::from_fn(|i| v[i])
}

/// Panic-free 512-entry `eq` table builder for a 9-variable coefficient point.
#[inline]
pub(crate) fn build_eq_table_512(r_coef: &[Q64Ext]) -> [Q64Ext; FALCON_N] {
    debug_assert_eq!(r_coef.len(), 9);
    let v = build_eq_table_q64_lsb(r_coef);
    std::array::from_fn(|i| v[i])
}
