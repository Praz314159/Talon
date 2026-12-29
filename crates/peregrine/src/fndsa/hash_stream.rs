//! Batched `hpk` / `HashToPoint`, zero-allocation single-pass verifier `HashToPoint` + public-key
//! streaming contraction, and parallel statement binding for FN-DSA-512.

use talon_math::arch::avx512::{Avx512Q64Token, Avx512Vbmi2Token};
use talon_math::config::{num_threads, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc, q_reduce128};
use talon_math::transcript::{Shake256, Transcript};

use super::codec::{FndsaPublicKeyBytes, FndsaSaltFrame, center_u16};
use super::{FNDSA_HPK_BYTES, FNDSA_SALT_BYTES};
use crate::error::VerifyError;
use crate::{FALCON_N, FALCON_Q, PrehashMode};

/// Acceptance threshold `5 * 12289 = 61445` for `HashToPoint`.
const H2P_ACCEPT_BOUND: u16 = 61_445;
/// 9 SHAKE256 rate blocks (`1224 B` = 612 big-endian `u16` candidates, `+11 sigma` above 512).
const X8_SQUEEZE_BYTES: usize = 9 * 136;
const STACK_IN_CAP: usize = 256;

/// Invoke `avx_tok.shake256_x8_squeeze` over 8 input slices into `out_bufs` without repeating
/// `split_at_mut` boilerplate at every call site.
#[inline(always)]
fn squeeze_x8_into<const OUT_LEN: usize>(
    avx_tok: Avx512Q64Token,
    ins: [&[u8]; 8],
    out_bufs: &mut [[u8; OUT_LEN]; 8],
) {
    let (b0, rest) = out_bufs.split_at_mut(1);
    let (b1, rest) = rest.split_at_mut(1);
    let (b2, rest) = rest.split_at_mut(1);
    let (b3, rest) = rest.split_at_mut(1);
    let (b4, rest) = rest.split_at_mut(1);
    let (b5, rest) = rest.split_at_mut(1);
    let (b6, b7) = rest.split_at_mut(1);
    let mut outs: [&mut [u8]; 8] = [
        &mut b0[0], &mut b1[0], &mut b2[0], &mut b3[0], &mut b4[0], &mut b5[0], &mut b6[0],
        &mut b7[0],
    ];
    avx_tok.shake256_x8_squeeze(ins, &mut outs);
}

/// Pack 8 uniform-length `HashToPoint` preimages (`salt || hpk || 0x0000 || msg`) into stack
/// buffers (or heap fallback for messages `> 150 B`) and squeeze `1224 B` per lane via 8-way AVX-512.
#[inline]
#[allow(clippy::too_many_arguments)]
fn squeeze_h2p_x8<M: AsRef<[u8]>>(
    avx_tok: Avx512Q64Token,
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
    base_idx: usize,
    mlen: usize,
    stack_in: &mut [[u8; STACK_IN_CAP]; 8],
    heap_in: &mut [Vec<u8>; 8],
    out_bufs: &mut [[u8; X8_SQUEEZE_BYTES]; 8],
) {
    let total_in = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES + 2 + mlen;
    if total_in <= STACK_IN_CAP {
        for k in 0..8 {
            let idx = base_idx + k;
            let buf = &mut stack_in[k];
            buf[..FNDSA_SALT_BYTES].copy_from_slice(salts.salt_for(idx));
            buf[FNDSA_SALT_BYTES..FNDSA_SALT_BYTES + FNDSA_HPK_BYTES].copy_from_slice(&hpks[idx]);
            let p = FNDSA_SALT_BYTES + FNDSA_HPK_BYTES;
            buf[p] = 0;
            buf[p + 1] = 0;
            buf[p + 2..total_in].copy_from_slice(messages[idx].as_ref());
        }
        let ins: [&[u8]; 8] = std::array::from_fn(|k| &stack_in[k][..total_in]);
        squeeze_x8_into(avx_tok, ins, out_bufs);
    } else {
        for k in 0..8 {
            let idx = base_idx + k;
            let b = &mut heap_in[k];
            b.clear();
            b.reserve(total_in);
            b.extend_from_slice(salts.salt_for(idx));
            b.extend_from_slice(&hpks[idx]);
            b.extend_from_slice(&[0u8, 0u8]);
            b.extend_from_slice(messages[idx].as_ref());
        }
        let ins: [&[u8]; 8] = std::array::from_fn(|k| heap_in[k].as_slice());
        squeeze_x8_into(avx_tok, ins, out_bufs);
    }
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
    let avx = Avx512Q64Token::try_new();

    par_scope(|scope| {
        for (tid, dst_ch) in hpks.chunks_mut(ch).enumerate() {
            let start = tid * ch;
            scope.spawn(move || {
                let len = dst_ch.len();
                let mut i = 0usize;
                if let Some(avx_tok) = avx {
                    let mut out_bufs = [[0u8; FNDSA_HPK_BYTES]; 8];
                    while i + 8 <= len {
                        let ins: [&[u8]; 8] =
                            std::array::from_fn(|k| pks[start + i + k].as_bytes().as_slice());
                        squeeze_x8_into(avx_tok, ins, &mut out_bufs);
                        dst_ch[i..i + 8].copy_from_slice(&out_bufs);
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

/// Parallel batch computation of FN-DSA-512 `HashToPoint` targets:
/// `c_i = HashToPoint(salt_i || hpk_i || 0x00 || 0x00 || msg_i)`.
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
                    let mut stack_in = [[0u8; STACK_IN_CAP]; 8];
                    let mut heap_in: [Vec<u8>; 8] = std::array::from_fn(|_| Vec::new());
                    let mut out_bufs = [[0u8; X8_SQUEEZE_BYTES]; 8];
                    while i + 8 <= len {
                        let mlen0 = messages[start + i].as_ref().len();
                        let uniform_len =
                            (1..8).all(|k| messages[start + i + k].as_ref().len() == mlen0);
                        if uniform_len {
                            squeeze_h2p_x8(
                                avx_tok,
                                hpks,
                                salts,
                                messages,
                                start + i,
                                mlen0,
                                &mut stack_in,
                                &mut heap_in,
                                &mut out_bufs,
                            );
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

#[cfg(target_arch = "x86_64")]
#[inline]
fn split_rows_4_4(rows: &[[i16; FALCON_N]; 8]) -> (&[[i16; FALCON_N]; 4], &[[i16; FALCON_N]; 4]) {
    let (lo, hi) = rows.split_at(4);
    let r0 = <&[[i16; FALCON_N]; 4]>::try_from(lo).expect("first 4 rows");
    let r1 = <&[[i16; FALCON_N]; 4]>::try_from(hi).expect("last 4 rows");
    (r0, r1)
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
/// `Err(VerifyError::VerificationFailed(_))` on any length or canonicality violation.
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
    if hpks.len() != n || messages.len() != n || eq_c_sig.len() != n || eq_pk_sig.len() != n {
        return Err(VerifyError::VerificationFailed(
            "fndsa: verifier contraction slice length mismatch",
        ));
    }
    salts.validate_len(n)?;
    if n == 0 {
        return Ok((Q64Ext::ZERO, Q64Ext::ZERO));
    }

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
                let dot_single = |c_row: &[i16; FALCON_N], h_row: &[i16; FALCON_N]| {
                    #[cfg(target_arch = "x86_64")]
                    if let Some((ifma, plan_c, plan_pk)) = ifma_ref {
                        return (plan_c.dot_i16(*ifma, c_row), plan_pk.dot_i16(*ifma, h_row));
                    }
                    (
                        dot_i16_q64_portable(c_row, uc_p, uc_n),
                        dot_i16_q64_portable(h_row, upk_p, upk_n),
                    )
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
                            squeeze_h2p_x8(
                                avx_tok,
                                hpks,
                                salts,
                                messages,
                                i,
                                mlen0,
                                &mut stack_in,
                                &mut heap_in,
                                &mut out_bufs,
                            );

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
                                let (r0, r1) = split_rows_4_4(&rows);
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
                                let (p0, p1) = split_rows_4_4(&rows);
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
                        let (cv, pv) = dot_single(&c_row, &h_row);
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
                    let (cv, pv) = dot_single(&c_row, &h_row);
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
) -> Result<(), VerifyError> {
    let n = hpks.len();
    if messages.len() != n || bitmask.len() != n {
        return Err(VerifyError::VerificationFailed(
            "fndsa: statement input length mismatch",
        ));
    }
    salts.validate_len(n)?;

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
            let avx = Avx512Q64Token::try_new();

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
    Ok(())
}

/// Test-only differential oracle for standalone streamed `HashToPoint` contraction.
#[cfg(test)]
pub(crate) fn stream_hash_to_point_fndsa_dot<M: AsRef<[u8]> + Sync>(
    hpks: &[[u8; FNDSA_HPK_BYTES]],
    salts: &FndsaSaltFrame,
    messages: &[M],
    eq_rcoef: &[Q64Ext; FALCON_N],
    eq_rsig: &[Q64Ext],
) -> Q64Ext {
    let n = hpks.len();
    assert_eq!(messages.len(), n);
    assert_eq!(eq_rsig.len(), n);
    if n == 0 {
        return Q64Ext::ZERO;
    }
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut parts = vec![Q64ExtAcc::ZERO; nt];
    let avx_q64 = Avx512Q64Token::try_new();
    let vbmi2 = Avx512Vbmi2Token::try_new();
    let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| eq_rcoef[b].neg());

    par_scope(|scope| {
        let up = eq_rcoef;
        let un = &u_neg;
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
                        if (1..8).all(|k| messages[i + k].as_ref().len() == mlen0) {
                            squeeze_h2p_x8(
                                avx_tok,
                                hpks,
                                salts,
                                messages,
                                i,
                                mlen0,
                                &mut stack_in,
                                &mut heap_in,
                                &mut out_bufs,
                            );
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
                                acc.add_mul(eq_rsig[idx], dot_i16_q64_portable(&rows[k], up, un));
                            }
                            i += 8;
                            continue;
                        }
                        let row = hash_to_point_fndsa_one(
                            &hpks[i],
                            salts.salt_for(i),
                            messages[i].as_ref(),
                        );
                        acc.add_mul(eq_rsig[i], dot_i16_q64_portable(&row, up, un));
                        i += 1;
                    }
                }
                while i < s_end {
                    let row =
                        hash_to_point_fndsa_one(&hpks[i], salts.salt_for(i), messages[i].as_ref());
                    acc.add_mul(eq_rsig[i], dot_i16_q64_portable(&row, up, un));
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

/// Test-only differential oracle for standalone canonical PK decoding + streaming contraction.
#[cfg(test)]
pub(crate) fn fast_streaming_fndsa_pk_dot_masked(
    pks: &[FndsaPublicKeyBytes],
    u: &[Q64Ext; FALCON_N],
    eq_sig: &[Q64Ext],
    bitmask: Option<&[bool]>,
) -> Result<Q64Ext, VerifyError> {
    let n = pks.len();
    let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| u[b].neg());
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..n {
        let row = pks[i].try_decode_centered()?;
        if bitmask.is_some_and(|bm| !bm[i]) {
            continue;
        }
        acc.add_mul(eq_sig[i], dot_i16_q64_portable(&row, u, &u_neg));
    }
    Ok(acc.finalize())
}
