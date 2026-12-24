//! Statement hashing (pure FIPS-202 parallel 8-way AVX-512 SHAKE256 + optional BLAKE3 parity),
//! 4-row batched AVX-512IFMA Falcon dot products, and unified sumcheck final-claim helpers.

use kestrel_pcs::Q64SisNode;
use talon_math::config::{num_threads, par_map_range, par_scope};
use talon_math::field::q64::{Q64Ext, Q64ExtAcc};
use talon_math::transcript::Transcript;

use crate::error::VerifyError;
use crate::piop::{UnifiedSumcheckProofQ64, absorb_u64s};
use crate::{FALCON_N, FALCON_Q, PrehashMode, StreamingTargets};

/// Parallel 4-row batched AVX-512IFMA (Zen 5) / portable `u128` streaming contraction
/// `sum_i eq_sig[i] * <u, rows[i]>` for centered `i16` Falcon rows (`[-6144, 6144]`).
pub(crate) fn fast_streaming_i16_dot_masked(
    rows: &[[i16; FALCON_N]],
    u: &[Q64Ext; FALCON_N],
    eq_sig: &[Q64Ext],
    bitmask: Option<&[bool]>,
) -> Q64Ext {
    let n = rows.len();
    let nt = num_threads().min(n).max(1);
    let ch = n.div_ceil(nt);
    let mut parts = vec![Q64ExtAcc::ZERO; nt];

    #[cfg(target_arch = "x86_64")]
    if let Some(avx) = talon_math::arch::avx512::Avx512IfmaToken::try_new() {
        let plan = talon_math::arch::avx512::x86::Avx512FalconDotPlan::new(u);
        let plan_ref = &plan;
        let all_active = bitmask.is_none_or(|bm| bm.iter().all(|&b| b));
        par_scope(|scope| {
            for (tid, slot) in parts.iter_mut().enumerate() {
                let s_start = tid * ch;
                let s_end = (s_start + ch).min(n);
                scope.spawn(move || {
                    let mut acc = Q64ExtAcc::ZERO;
                    if all_active {
                        let mut i = s_start;
                        while i + 4 <= s_end {
                            let batch: &[[i16; FALCON_N]; 4] =
                                (&rows[i..i + 4]).try_into().unwrap();
                            let vals = plan_ref.dot_i16_x4(avx, batch);
                            acc.add_mul(eq_sig[i], vals[0]);
                            acc.add_mul(eq_sig[i + 1], vals[1]);
                            acc.add_mul(eq_sig[i + 2], vals[2]);
                            acc.add_mul(eq_sig[i + 3], vals[3]);
                            i += 4;
                        }
                        while i < s_end {
                            let row_val = plan_ref.dot_i16(avx, &rows[i]);
                            acc.add_mul(eq_sig[i], row_val);
                            i += 1;
                        }
                    } else {
                        for i in s_start..s_end {
                            if bitmask.is_some_and(|bm| !bm[i]) {
                                continue;
                            }
                            let row_val = plan_ref.dot_i16(avx, &rows[i]);
                            acc.add_mul(eq_sig[i], row_val);
                        }
                    }
                    *slot = acc;
                });
            }
        });
        let mut tot = Q64ExtAcc::ZERO;
        for p in parts {
            tot.add_assign(p.finalize());
        }
        return tot.finalize();
    }

    let u_neg: [Q64Ext; FALCON_N] = std::array::from_fn(|b| u[b].neg());
    par_scope(|scope| {
        for (tid, slot) in parts.iter_mut().enumerate() {
            let s_start = tid * ch;
            let s_end = (s_start + ch).min(n);
            let up = u;
            let un = &u_neg;
            scope.spawn(move || {
                let mut acc = Q64ExtAcc::ZERO;
                for i in s_start..s_end {
                    if bitmask.is_some_and(|bm| !bm[i]) {
                        continue;
                    }
                    let mut c0: u128 = 0;
                    let mut c1: u128 = 0;
                    let row = &rows[i];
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
                    let rv = Q64Ext {
                        c0: talon_math::field::q64::q_reduce128(c0),
                        c1: talon_math::field::q64::q_reduce128(c1),
                    };
                    acc.add_mul(eq_sig[i], rv);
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

/// Write a centered `i16` Falcon row into `dst` (little-endian bytes) while validating
/// every entry lies in `[-6144, 6144]` in a single pass (zero extra DRAM scan!).
#[inline]
fn validate_and_pack_i16_row(row: &[i16; FALCON_N], dst: &mut [u8]) -> bool {
    debug_assert_eq!(dst.len(), FALCON_N * 2);
    let mut min_v = 0i16;
    let mut max_v = 0i16;
    for (j, &v) in row.iter().enumerate() {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
        let b = v.to_le_bytes();
        let off = j * 2;
        dst[off] = b[0];
        dst[off + 1] = b[1];
    }
    min_v >= -6144 && max_v <= 6144
}

/// Deterministic parallel statement digest over compact `i16` PKs and targets with **fused**
/// `[-6144, 6144]` range validation (eliminating a separate `32–64 MiB` DRAM validation scan!)
/// and zero per-group heap allocations!
///
/// Supports both:
/// - [`PrehashMode::Shake256`] (default): pure FIPS-202 8-way AVX-512 SHAKE256 leaves.
/// - [`PrehashMode::Blake3`]: SIMD-parallel BLAKE3 leaves for parity with BLAKE3 aggregators.
pub(crate) fn validate_and_absorb_streaming_statement_i16(
    tr: &mut Transcript,
    pks: &[[i16; FALCON_N]],
    targets: StreamingTargets<'_>,
    bitmask: &[bool],
    mode: PrehashMode,
) -> Result<(), VerifyError> {
    let bm_bytes: Vec<u8> = bitmask.iter().map(|&b| b as u8).collect();
    tr.absorb_bytes(b"p5_bm", &bm_bytes);
    match targets {
        StreamingTargets::Common(tc) => {
            tr.absorb_bytes(b"p5_tmode", &[0u8]);
            let mut tbuf = [0u8; FALCON_N * 2];
            if !validate_and_pack_i16_row(tc, &mut tbuf) {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: i16 common target out of centered [-6144, 6144] range",
                ));
            }
            tr.absorb_bytes(b"p5_tc0", &tbuf);
        }
        StreamingTargets::PerRecord(_) => {
            tr.absorb_bytes(b"p5_tmode", &[1u8]);
        }
    }

    const LEAF_SIGS: usize = 32; // 32 * 1024 B = 32 KiB per leaf; 8 leaves = 256 KiB per x8 batch!
    let n_leaves = pks.len().div_ceil(LEAF_SIGS);
    let bytes_per_sig = FALCON_N
        * if matches!(targets, StreamingTargets::PerRecord(_)) {
            4
        } else {
            2
        };

    let fill_leaf = |leaf_idx: usize, out: &mut Vec<u8>| -> bool {
        let lo = leaf_idx * LEAF_SIGS;
        let hi = (lo + LEAF_SIGS).min(pks.len());
        let len = 4 + (hi - lo) * bytes_per_sig;
        out.resize(len, 0u8);
        out[..4].copy_from_slice(&(leaf_idx as u32).to_le_bytes());
        let mut pos = 4usize;
        let mut ok = true;
        for i in lo..hi {
            ok &= validate_and_pack_i16_row(&pks[i], &mut out[pos..pos + FALCON_N * 2]);
            pos += FALCON_N * 2;
            if let StreamingTargets::PerRecord(tcs) = targets {
                ok &= validate_and_pack_i16_row(&tcs[i], &mut out[pos..pos + FALCON_N * 2]);
                pos += FALCON_N * 2;
            }
        }
        ok
    };

    let mut flat = vec![0u8; n_leaves * 32];
    match mode {
        PrehashMode::Shake256 => {
            let n_groups = n_leaves.div_ceil(8);
            let nt = num_threads().min(n_groups).max(1);
            let grp_ch = n_groups.div_ceil(nt);
            let avx_q64 = talon_math::arch::avx512::Avx512Q64Token::try_new();
            let mut bad_flags = vec![false; nt];

            par_scope(|scope| {
                for (tid, (dst_ch, bad_slot)) in flat
                    .chunks_mut(grp_ch * 8 * 32)
                    .zip(bad_flags.iter_mut())
                    .enumerate()
                {
                    let g_start = tid * grp_ch;
                    let g_end = (g_start + grp_ch).min(n_groups);
                    scope.spawn(move || {
                        let cap = 4 + LEAF_SIGS * bytes_per_sig;
                        if let Some(avx) = avx_q64 {
                            let mut bufs: [Vec<u8>; 8] =
                                std::array::from_fn(|_| Vec::with_capacity(cap));
                            for gid in g_start..g_end {
                                let base = gid * 8;
                                let cnt = (n_leaves - base).min(8);
                                let full_uniform = cnt == 8 && (base + 8) * LEAF_SIGS <= pks.len();
                                let local_off = (gid - g_start) * 8 * 32;
                                if full_uniform {
                                    let mut ok = true;
                                    for k in 0..8 {
                                        ok &= fill_leaf(base + k, &mut bufs[k]);
                                    }
                                    if !ok {
                                        *bad_slot = true;
                                        return;
                                    }
                                    let refs: [&[u8]; 8] =
                                        std::array::from_fn(|k| bufs[k].as_slice());
                                    let digs = avx.shake256_x8_32(refs);
                                    for k in 0..8 {
                                        dst_ch[local_off + k * 32..local_off + (k + 1) * 32]
                                            .copy_from_slice(&digs[k]);
                                    }
                                } else {
                                    for k in 0..cnt {
                                        if !fill_leaf(base + k, &mut bufs[0]) {
                                            *bad_slot = true;
                                            return;
                                        }
                                        let mut h = talon_math::transcript::Shake256::new();
                                        h.absorb(&bufs[0]);
                                        h.squeeze(
                                            &mut dst_ch
                                                [local_off + k * 32..local_off + (k + 1) * 32],
                                        );
                                    }
                                }
                            }
                        } else {
                            let mut buf = Vec::with_capacity(cap);
                            for gid in g_start..g_end {
                                let base = gid * 8;
                                let cnt = (n_leaves - base).min(8);
                                let local_off = (gid - g_start) * 8 * 32;
                                for k in 0..cnt {
                                    if !fill_leaf(base + k, &mut buf) {
                                        *bad_slot = true;
                                        return;
                                    }
                                    let mut h = talon_math::transcript::Shake256::new();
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
            if bad_flags.into_iter().any(|b| b) {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: i16 input out of centered [-6144, 6144] range",
                ));
            }
            tr.absorb_bytes(b"p5_stmt_i16", &flat);
        }
        PrehashMode::Blake3 => {
            let nt = num_threads().min(n_leaves).max(1);
            let lf_ch = n_leaves.div_ceil(nt);
            let mut bad_flags = vec![false; nt];

            par_scope(|scope| {
                for (tid, (dst_ch, bad_slot)) in flat
                    .chunks_mut(lf_ch * 32)
                    .zip(bad_flags.iter_mut())
                    .enumerate()
                {
                    let l_start = tid * lf_ch;
                    let l_end = (l_start + lf_ch).min(n_leaves);
                    scope.spawn(move || {
                        let cap = 4 + LEAF_SIGS * bytes_per_sig;
                        let mut buf = Vec::with_capacity(cap);
                        for leaf_idx in l_start..l_end {
                            if !fill_leaf(leaf_idx, &mut buf) {
                                *bad_slot = true;
                                return;
                            }
                            let mut hasher = blake3::Hasher::new();
                            hasher.update(b"PEREGRINE_V5_B3_LEAF:");
                            hasher.update(&buf);
                            let dig = hasher.finalize();
                            let off = (leaf_idx - l_start) * 32;
                            dst_ch[off..off + 32].copy_from_slice(dig.as_bytes());
                        }
                    });
                }
            });
            if bad_flags.into_iter().any(|b| b) {
                return Err(VerifyError::VerificationFailed(
                    "peregrine: i16 input out of centered [-6144, 6144] range",
                ));
            }
            tr.absorb_bytes(b"p5_stmt_i16_b3", &flat);
        }
    }
    Ok(())
}

/// Deterministic parallel chunked digest over legacy `i64` `(bitmask, pks, targets_c)`.
pub(crate) fn absorb_streaming_statement(
    tr: &mut Transcript,
    pks: &[[i64; FALCON_N]],
    targets_c: &[[i16; FALCON_N]],
    bitmask: &[bool],
) {
    let bm_bytes: Vec<u8> = bitmask.iter().map(|&b| b as u8).collect();
    tr.absorb_bytes(b"p5_bm", &bm_bytes);
    const CHUNK_SIGS: usize = 256;
    let n_chunks = pks.len().div_ceil(CHUNK_SIGS);
    let leaf_digests: Vec<[u8; 32]> = par_map_range(n_chunks, |c| {
        let lo = c * CHUNK_SIGS;
        let hi = (lo + CHUNK_SIGS).min(pks.len());
        let mut h_tr = Transcript::new(b"p5_stmt_chunk");
        h_tr.absorb_bytes(b"cid", &(c as u32).to_le_bytes());
        let mut buf = vec![0u8; (hi - lo) * FALCON_N * 4];
        let mut pos = 0usize;
        for i in lo..hi {
            let pk = &pks[i];
            let tc = &targets_c[i];
            for j in 0..FALCON_N {
                let raw = pk[j];
                let pm = if (0..FALCON_Q).contains(&raw) {
                    raw
                } else {
                    raw.rem_euclid(FALCON_Q)
                };
                let p = (pm as u16).to_le_bytes();
                let t = tc[j].to_le_bytes();
                buf[pos] = p[0];
                buf[pos + 1] = p[1];
                buf[pos + 2] = t[0];
                buf[pos + 3] = t[1];
                pos += 4;
            }
        }
        h_tr.absorb_bytes(b"data", &buf);
        h_tr.challenge_seed(b"leaf")
    });
    let mut flat = Vec::with_capacity(n_chunks * 32);
    for d in &leaf_digests {
        flat.extend_from_slice(d);
    }
    tr.absorb_bytes(b"p5_stmt", &flat);
}

pub(crate) fn absorb_epoch_statement(
    tr: &mut Transcript,
    epoch_pk_digest: &[u8; 32],
    u_h: &Q64SisNode,
    target_c: &[i16; FALCON_N],
    bitmask: &[bool],
) {
    tr.absorb_bytes(b"p5_epk", epoch_pk_digest);
    u_h.absorb_into(b"p5_uh", tr);
    let mut tbuf = [0u8; FALCON_N * 2];
    for (j, &v) in target_c.iter().enumerate() {
        let b = v.to_le_bytes();
        tbuf[2 * j] = b[0];
        tbuf[2 * j + 1] = b[1];
    }
    tr.absorb_bytes(b"p5_tc", &tbuf);
    let bm_bytes: Vec<u8> = bitmask.iter().map(|&b| b as u8).collect();
    tr.absorb_bytes(b"p5_bm", &bm_bytes);
}

pub(crate) fn absorb_quad_finals(tr: &mut Transcript, sc: &UnifiedSumcheckProofQ64) {
    absorb_u64s(
        tr,
        b"p5_finals",
        &[
            sc.final_s1.c0,
            sc.final_s1.c1,
            sc.final_s2.c0,
            sc.final_s2.c1,
            sc.final_k.c0,
            sc.final_k.c1,
            sc.final_e.c0,
            sc.final_e.c1,
        ],
    );
}

pub(crate) fn compute_unified_final_rhs(
    en_at_r: Q64Ext,
    es_at_r: Q64Ext,
    ec_at_r: Q64Ext,
    v_htilde: Q64Ext,
    gamma_ring: Q64Ext,
    gamma_bin1: Q64Ext,
    bin1_inner: Q64Ext,
    sc: &UnifiedSumcheckProofQ64,
) -> Q64Ext {
    let norm_term = en_at_r.mul(
        sc.final_s1
            .mul(sc.final_s1)
            .add(sc.final_s2.mul(sc.final_s2))
            .add(sc.final_e.mul(sc.final_e)),
    );
    let ring_inner = ec_at_r
        .mul(sc.final_s1.sub(sc.final_k.scale_base(FALCON_Q as u64)))
        .add(v_htilde.mul(sc.final_s2));
    let ring_term = gamma_ring.mul(es_at_r).mul(ring_inner);
    norm_term.add(ring_term).add(gamma_bin1.mul(bin1_inner))
}
