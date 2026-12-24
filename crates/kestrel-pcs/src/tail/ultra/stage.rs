//! Per-stage $\K_0$ ring-CRT sumcheck prover & verifier helpers for `TailMode::Tucked`.

use super::params::*;
use super::{ULTRA_LIFT_HI_LEN, ULTRA_LIFTS, ULTRA_MAX_ELL_T};

use talon_math::config::{num_threads, par_for_chunks_mut, par_join, par_map_range, par_scope};
use talon_math::field::q64::{Q64_P, Q64Ext, build_eq_table_q64_lsb};
use talon_math::projections::bin1::{BIN1_OUT, Bin1Proj256};
use talon_math::ring::r64_q32::{
    PartialNtt64Q32, Q32_P, Q32Ext8, build_eq_table_q32_ext8_lsb, challenge_q32_ext8_vec,
    challenge64_to_q32_poly, gadget_decompose_i64_2, gadget_decompose_q32_base, q32_from_i64,
    q32_from_i128, q32_mul,
};
use talon_math::ring::r64_q36::{Challenge64, R64_D, R64_SLOT_DEG, R64_SLOTS};
use talon_math::transcript::Transcript;

use crate::tail::{MAX_TOTAL_LIMBS, Q32SisNode, decompose_q64_limbs};

// =============================================================================
// 4. Core Stage, Lift & Limb-Bridge Helpers (8-Slot Ring-CRT over K_0)
// =============================================================================

pub(crate) fn challenge_base_u32_matrix(
    tr: &mut Transcript,
    label: &[u8],
    len: usize,
) -> [Vec<u32>; ULTRA_LIFTS] {
    let mut xof = tr.fork_xof(label);
    std::array::from_fn(|_| {
        let mut row = Vec::with_capacity(len);
        for _ in 0..len {
            loop {
                let v = xof.squeeze_u32();
                if v < Q32_P {
                    row.push(v);
                    break;
                }
            }
        }
        row
    })
}

pub(crate) fn challenge_k0_polys(
    tr: &mut Transcript,
    label: &[u8],
    count: usize,
) -> Vec<[Q32Ext8; R64_SLOTS]> {
    let flat = challenge_q32_ext8_vec(tr, label, count * R64_SLOTS);
    (0..count)
        .map(|i| std::array::from_fn(|s| flat[i * R64_SLOTS + s]))
        .collect()
}

pub(crate) fn absorb_lifts_hi(
    label: &[u8],
    lifts: &[[u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS],
    tr: &mut Transcript,
) {
    let mut buf = Vec::with_capacity(ULTRA_LIFTS * ULTRA_LIFT_HI_LEN * 4);
    for p in lifts {
        for &c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

pub(crate) fn absorb_r64_polys(label: &[u8], polys: &[[u32; R64_D]], tr: &mut Transcript) {
    let mut buf = Vec::with_capacity(polys.len() * R64_D * 4);
    for p in polys {
        for &c in p {
            buf.extend_from_slice(&c.to_le_bytes());
        }
    }
    tr.absorb_bytes(label, &buf);
}

pub(crate) type WGridAnd4BaseLifts = (
    Vec<Q32Ext8>,
    [[u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS],
    Vec<[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS]>,
);

/// Compute `w_grid`, `lifts_hi`, AND cached `v_slots` (`active_polys × 4 × 8` $\K_0$ slots) in ONE
/// parallel pass over `(w, v4)`, halving `r64_to_k0_slots` and `r64_base_to_k0_lift_slots` NTT work!
pub(crate) fn compute_w_grid_and_4base_lifts(
    ntt: &PartialNtt64Q32,
    v4: &[[u32; ULTRA_LIFTS]],
    w: &[i64],
    active_polys: usize,
    n_cols: usize,
    n_stride: usize,
    r_stride: usize,
) -> WGridAnd4BaseLifts {
    let mut v_slots = vec![[[Q32Ext8::ZERO; R64_SLOTS]; ULTRA_LIFTS]; active_polys];
    let mut w_polys = vec![[Q32Ext8::ZERO; R64_SLOTS]; active_polys];
    let sum_k0 = if active_polys >= 64 && num_threads() > 1 {
        let nt = num_threads().min(active_polys / 16).max(1);
        let blk = active_polys.div_ceil(nt);
        let mut partials = vec![[Q32Ext8::ZERO; ULTRA_LIFTS]; nt];
        par_scope(|s| {
            for (tid, ((vs_ch, wp_ch), acc_slot)) in v_slots
                .chunks_mut(blk)
                .zip(w_polys.chunks_mut(blk))
                .zip(partials.iter_mut())
                .enumerate()
            {
                let p_base = tid * blk;
                s.spawn(move || {
                    let mut acc = [Q32Ext8::ZERO; ULTRA_LIFTS];
                    for (loc, (vs_out, wp_out)) in
                        vs_ch.iter_mut().zip(wp_ch.iter_mut()).enumerate()
                    {
                        let p = p_base + loc;
                        let lo = p * R64_D;
                        let mut w_poly = [0u32; R64_D];
                        let hi = (lo + R64_D).min(w.len());
                        for t in lo..hi {
                            w_poly[t - lo] = q32_from_i64(w[t]);
                        }
                        let ws = ntt.r64_to_k0_slots(&w_poly);
                        *wp_out = ws;
                        let v_hi = (lo + R64_D).min(v4.len());
                        for b in 0..ULTRA_LIFTS {
                            let mut v_poly = [0u32; R64_D];
                            for t in lo..v_hi {
                                v_poly[t - lo] = v4[t][b];
                            }
                            let vs = ntt.r64_base_to_k0_lift_slots(&v_poly);
                            vs_out[b] = vs;
                            for sl in 0..R64_SLOTS {
                                acc[b] = acc[b].add(vs[sl].mul(ws[sl]));
                            }
                        }
                    }
                    *acc_slot = acc;
                });
            }
        });
        let mut tot = [Q32Ext8::ZERO; ULTRA_LIFTS];
        for pt in partials {
            for b in 0..ULTRA_LIFTS {
                tot[b] = tot[b].add(pt[b]);
            }
        }
        tot
    } else {
        let mut acc = [Q32Ext8::ZERO; ULTRA_LIFTS];
        for p in 0..active_polys {
            let lo = p * R64_D;
            let mut w_poly = [0u32; R64_D];
            let hi = (lo + R64_D).min(w.len());
            for t in lo..hi {
                w_poly[t - lo] = q32_from_i64(w[t]);
            }
            let ws = ntt.r64_to_k0_slots(&w_poly);
            w_polys[p] = ws;
            let v_hi = (lo + R64_D).min(v4.len());
            for b in 0..ULTRA_LIFTS {
                let mut v_poly = [0u32; R64_D];
                for t in lo..v_hi {
                    v_poly[t - lo] = v4[t][b];
                }
                let vs = ntt.r64_base_to_k0_lift_slots(&v_poly);
                v_slots[p][b] = vs;
                for sl in 0..R64_SLOTS {
                    acc[b] = acc[b].add(vs[sl].mul(ws[sl]));
                }
            }
        }
        acc
    };

    let mut lifts_hi = [[0u32; ULTRA_LIFT_HI_LEN]; ULTRA_LIFTS];
    for b in 0..ULTRA_LIFTS {
        lifts_hi[b].copy_from_slice(&sum_k0[b].c[1..R64_SLOT_DEG]);
    }
    let total_slots = r_stride * n_stride * R64_SLOTS;
    let mut w_grid = vec![Q32Ext8::ZERO; total_slots];
    for p in 0..active_polys {
        let hc = (p / n_cols) * n_stride + (p % n_cols);
        w_grid[hc * R64_SLOTS..(hc + 1) * R64_SLOTS].copy_from_slice(&w_polys[p]);
    }
    (w_grid, lifts_hi, v_slots)
}

/// Add `sum_{b=0}^3 betas_k0[b] * v_slots[p][b][s]` into `l_grid` using cached lift slots (zero NTTs!).
pub(crate) fn add_cached_v_slots_into_grid_k0(
    v_slots: &[[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS]],
    betas_k0: &[Q32Ext8; ULTRA_LIFTS],
    n_cols: usize,
    n_stride: usize,
    l_grid: &mut [Q32Ext8],
) {
    let active_polys = v_slots.len();
    let poly_contribs: Vec<[Q32Ext8; R64_SLOTS]> = if active_polys >= 256 && num_threads() > 1 {
        par_map_range(active_polys, |p| {
            let mut out = [Q32Ext8::ZERO; R64_SLOTS];
            let vp = &v_slots[p];
            for b in 0..ULTRA_LIFTS {
                let bt = betas_k0[b];
                for s in 0..R64_SLOTS {
                    out[s] = out[s].add(bt.mul(vp[b][s]));
                }
            }
            out
        })
    } else {
        (0..active_polys)
            .map(|p| {
                let mut out = [Q32Ext8::ZERO; R64_SLOTS];
                let vp = &v_slots[p];
                for b in 0..ULTRA_LIFTS {
                    let bt = betas_k0[b];
                    for s in 0..R64_SLOTS {
                        out[s] = out[s].add(bt.mul(vp[b][s]));
                    }
                }
                out
            })
            .collect()
    };
    for p in 0..active_polys {
        let hc = (p / n_cols) * n_stride + (p % n_cols);
        let base = hc * R64_SLOTS;
        for s in 0..R64_SLOTS {
            l_grid[base + s] = l_grid[base + s].add(poly_contribs[p][s]);
        }
    }
}

/// Fast factored parallel construction of `eq_active[p] = eq(r_poly, (p / n_cols) * n_stride + (p % n_cols))`
/// over $\K_0$ — avoids materializing unused padded hypercube entries and parallelizes across active polynomials!
pub(crate) fn build_eq_active_k0(
    r_poly: &[Q32Ext8],
    n_cols: usize,
    n_stride: usize,
    active_len: usize,
) -> Vec<Q32Ext8> {
    let log_n = n_stride.trailing_zeros() as usize;
    let eq_col = build_eq_table_q32_ext8_lsb(&r_poly[..log_n]);
    let eq_row = build_eq_table_q32_ext8_lsb(&r_poly[log_n..]);
    if active_len >= 512 && num_threads() > 1 {
        let mut out = vec![Q32Ext8::ZERO; active_len];
        let blk = (active_len / num_threads()).max(256);
        par_for_chunks_mut(&mut out, blk, |cid, slice| {
            let base = cid * blk;
            let mut row = base / n_cols;
            let mut col = base % n_cols;
            let mut er = eq_row[row];
            for slot in slice.iter_mut() {
                *slot = er.mul(eq_col[col]);
                col += 1;
                if col == n_cols {
                    col = 0;
                    row += 1;
                    if row < eq_row.len() {
                        er = eq_row[row];
                    }
                }
            }
        });
        out
    } else {
        let mut out = Vec::with_capacity(active_len);
        let mut row = 0usize;
        let mut col = 0usize;
        let mut er = eq_row[0];
        for _ in 0..active_len {
            out.push(er.mul(eq_col[col]));
            col += 1;
            if col == n_cols {
                col = 0;
                row += 1;
                if row < eq_row.len() {
                    er = eq_row[row];
                }
            }
        }
        out
    }
}

/// Fused Verifier Evaluator for Limb Bridge + `bin1_0` 4-Base Lifts in ONE single parallel pass over `eq_active`:
/// computes `sum_{b,t} t_tbl[b][t] * sum_p eq_active[p] * (Limb^{(b)}_{p,t} + Bin1^{(b)}_{p,t})` in $\K_0$!
/// - Halves the `i128` MAC count (`16.8M` instead of `33.6M`) and eliminates `par_join` thread-pool contention.
/// - Uses an exact 2-limb byte LUT (`16` table lookups instead of `128` multiplies) for `limb_bits == 4`.
/// - Zero `q32_from_i64` inside the inner loop (exact signed `i128` accumulation reduced once per `(t, b)`!).
pub(crate) fn eval_limb_and_bin1_4base_lifts_at_k0(
    r_q64: &[Q64Ext],
    rho4: &[Vec<u32>; ULTRA_LIFTS],
    bin1_0: &Bin1Proj256,
    eta4_0: &[[u32; BIN1_OUT]; ULTRA_LIFTS],
    betas_k0: &[Q32Ext8; ULTRA_LIFTS],
    eq_slot: &[Q32Ext8; R64_SLOTS],
    eq_active: &[Q32Ext8],
    limb_bits: u32,
    limbs_per_coord: usize,
    ntt: &PartialNtt64Q32,
) -> Q32Ext8 {
    let n_polys = eq_active.len();
    let n_scalars = bin1_0.active_len;
    let lo_bits = 6usize; // 64 scalars = exactly 1 R_64 polynomial!!
    let eq64_lo = build_eq_table_q64_lsb(&r_q64[..lo_bits]);
    let eq64_hi = build_eq_table_q64_lsb(&r_q64[lo_bits..]);
    debug_assert!(eq64_hi.len() >= n_polys);

    // Precompute `t_tbl[b][t] = betas_k0[b] * sum_s eq_slot[s] * lift_s(e_t)` ONCE!
    let mut t_tbl = [[Q32Ext8::ZERO; R64_D]; ULTRA_LIFTS];
    for t in 0..R64_D {
        let mut unit = [0u32; R64_D];
        unit[t] = 1;
        let slots = ntt.r64_base_to_k0_lift_slots(&unit);
        let mut base_w = Q32Ext8::ZERO;
        for s in 0..R64_SLOTS {
            base_w = base_w.add(eq_slot[s].mul(slots[s]));
        }
        for b in 0..ULTRA_LIFTS {
            t_tbl[b][t] = betas_k0[b].mul(base_w);
        }
    }

    // Build Bin1 LUTs (`64 KiB` nibble LUT for <= 262K scalars, `512 KiB` byte LUT for 524K+)
    let (k0, k1) = bin1_0.stream_keys();
    let mut eta_t = [[0i64; 4]; BIN1_OUT];
    for i in 0..BIN1_OUT {
        eta_t[i] = [
            eta4_0[0][i] as i64,
            eta4_0[1][i] as i64,
            eta4_0[2][i] as i64,
            eta4_0[3][i] as i64,
        ];
    }
    let use_nibble = n_scalars < 2048;
    let nib_luts = if use_nibble {
        Bin1Proj256::build_eta_nibble_luts(&eta_t)
    } else {
        Vec::new()
    };
    let byte_luts = if !use_nibble {
        Bin1Proj256::build_eta_byte_luts_pub(&eta_t)
    } else {
        Vec::new()
    };

    // Transposed `rho_t[k][b]` for `limb_bits == 5`, and exact 2-limb byte LUTs for `limb_bits == 4`!
    let total_limbs = 2 * limbs_per_coord;
    let mut rho_t = [[0i64; ULTRA_LIFTS]; MAX_TOTAL_LIMBS];
    for k in 0..total_limbs {
        for b in 0..ULTRA_LIFTS {
            rho_t[k][b] = rho4[b][k] as i64;
        }
    }

    let mut carry_out = [0usize; 512];
    let (limb_lut_c0, limb_lut_c1) = if limb_bits == 4 {
        let mut c0_luts = vec![[[0i64; ULTRA_LIFTS]; 512]; 8];
        let mut c1_luts = vec![[[0i64; ULTRA_LIFTS]; 512]; 8];
        // Bytes 0..7 (unsigned byte + carry_in -> d_lo in [-8,7], d_hi in [-8,7], carry_out in {0,1})
        for idx in 0..512usize {
            let cin = (idx >> 8) as i64;
            let byte = (idx & 0xFF) as i64;
            let v = byte + cin;
            let d_lo = (v << 60) >> 60;
            let v1 = (v - d_lo) >> 4;
            let d_hi = (v1 << 60) >> 60;
            carry_out[idx] = ((v1 - d_hi) >> 4) as usize;
            for k in 0..7 {
                let r0_lo = rho_t[2 * k];
                let r0_hi = rho_t[2 * k + 1];
                let r1_lo = rho_t[16 + 2 * k];
                let r1_hi = rho_t[16 + 2 * k + 1];
                for b in 0..ULTRA_LIFTS {
                    c0_luts[k][idx][b] = r0_lo[b] * d_lo + r0_hi[b] * d_hi;
                    c1_luts[k][idx][b] = r1_lo[b] * d_lo + r1_hi[b] * d_hi;
                }
            }
            // Byte 7: signed top byte `((byte as u8) as i8 as i64) + cin` -> `d14 in [-8,7], d15 in [-8,8]`!
            let v_top = ((byte as u8) as i8 as i64) + cin;
            let d14 = (v_top << 60) >> 60;
            let d15 = (v_top - d14) >> 4;
            let r0_14 = rho_t[14];
            let r0_15 = rho_t[15];
            let r1_14 = rho_t[30];
            let r1_15 = rho_t[31];
            for b in 0..ULTRA_LIFTS {
                c0_luts[7][idx][b] = r0_14[b] * d14 + r0_15[b] * d15;
                c1_luts[7][idx][b] = r1_14[b] * d14 + r1_15[b] * d15;
            }
        }
        (c0_luts, c1_luts)
    } else {
        (Vec::new(), Vec::new())
    };

    #[inline(always)]
    fn eval_b4_lut(val_q64: u64, luts: &[[[i64; 4]; 512]], carry_out: &[usize; 512]) -> [i64; 4] {
        let rem: i64 = if val_q64 <= Q64_P / 2 {
            val_q64 as i64
        } else {
            -((Q64_P - val_q64) as i64)
        };
        let u = rem as u64;
        let i0 = (u & 0xFF) as usize;
        let a0 = luts[0][i0];
        let c1 = carry_out[i0];
        let i1 = (c1 << 8) | (((u >> 8) & 0xFF) as usize);
        let a1 = luts[1][i1];
        let c2 = carry_out[i1];
        let i2 = (c2 << 8) | (((u >> 16) & 0xFF) as usize);
        let a2 = luts[2][i2];
        let c3 = carry_out[i2];
        let i3 = (c3 << 8) | (((u >> 24) & 0xFF) as usize);
        let a3 = luts[3][i3];
        let c4 = carry_out[i3];
        let i4 = (c4 << 8) | (((u >> 32) & 0xFF) as usize);
        let a4 = luts[4][i4];
        let c5 = carry_out[i4];
        let i5 = (c5 << 8) | (((u >> 40) & 0xFF) as usize);
        let a5 = luts[5][i5];
        let c6 = carry_out[i5];
        let i6 = (c6 << 8) | (((u >> 48) & 0xFF) as usize);
        let a6 = luts[6][i6];
        let c7 = carry_out[i6];
        let i7 = (c7 << 8) | ((u >> 56) as usize);
        let a7 = luts[7][i7];
        [
            (a0[0] + a1[0] + a2[0] + a3[0]) + (a4[0] + a5[0] + a6[0] + a7[0]),
            (a0[1] + a1[1] + a2[1] + a3[1]) + (a4[1] + a5[1] + a6[1] + a7[1]),
            (a0[2] + a1[2] + a2[2] + a3[2]) + (a4[2] + a5[2] + a6[2] + a7[2]),
            (a0[3] + a1[3] + a2[3] + a3[3]) + (a4[3] + a5[3] + a6[3] + a7[3]),
        ]
    }

    let mut carry_out_b5 = vec![0usize; if limb_bits == 5 { 2048 } else { 0 }];
    let (limb_lut5_c0, limb_lut5_c1) = if limb_bits == 5 {
        let mut c0_luts = vec![[[0i64; ULTRA_LIFTS]; 2048]; 6];
        let mut c1_luts = vec![[[0i64; ULTRA_LIFTS]; 2048]; 6];
        for idx in 0..2048usize {
            let cin = (idx >> 10) as i64;
            let chunk10 = (idx & 0x3FF) as i64;
            let v = chunk10 + cin;
            let d_lo = (v << 59) >> 59;
            let v1 = (v - d_lo) >> 5;
            let d_hi = (v1 << 59) >> 59;
            carry_out_b5[idx] = ((v1 - d_hi) >> 5) as usize;
            for k in 0..6 {
                let r0_lo = rho_t[2 * k];
                let r0_hi = rho_t[2 * k + 1];
                let r1_lo = rho_t[limbs_per_coord + 2 * k];
                let r1_hi = rho_t[limbs_per_coord + 2 * k + 1];
                for b in 0..ULTRA_LIFTS {
                    c0_luts[k][idx][b] = r0_lo[b] * d_lo + r0_hi[b] * d_hi;
                    c1_luts[k][idx][b] = r1_lo[b] * d_lo + r1_hi[b] * d_hi;
                }
            }
        }
        (c0_luts, c1_luts)
    } else {
        (Vec::new(), Vec::new())
    };
    let rho_top_c0 = if limb_bits == 5 {
        rho_t[12]
    } else {
        [0; ULTRA_LIFTS]
    };
    let rho_top_c1 = if limb_bits == 5 {
        rho_t[limbs_per_coord + 12]
    } else {
        [0; ULTRA_LIFTS]
    };

    #[inline(always)]
    fn eval_b5_lut(
        val_q64: u64,
        luts: &[[[i64; 4]; 2048]],
        carry_out: &[usize],
        rho_top: [i64; 4],
    ) -> [i64; 4] {
        let rem: i64 = if val_q64 <= Q64_P / 2 {
            val_q64 as i64
        } else {
            -((Q64_P - val_q64) as i64)
        };
        let u = rem as u64;
        let i0 = (u & 0x3FF) as usize;
        let a0 = luts[0][i0];
        let c1 = carry_out[i0];
        let i1 = (c1 << 10) | (((u >> 10) & 0x3FF) as usize);
        let a1 = luts[1][i1];
        let c2 = carry_out[i1];
        let i2 = (c2 << 10) | (((u >> 20) & 0x3FF) as usize);
        let a2 = luts[2][i2];
        let c3 = carry_out[i2];
        let i3 = (c3 << 10) | (((u >> 30) & 0x3FF) as usize);
        let a3 = luts[3][i3];
        let c4 = carry_out[i3];
        let i4 = (c4 << 10) | (((u >> 40) & 0x3FF) as usize);
        let a4 = luts[4][i4];
        let c5 = carry_out[i4];
        let i5 = (c5 << 10) | (((u >> 50) & 0x3FF) as usize);
        let a5 = luts[5][i5];
        let c6 = carry_out[i5] as i64;
        let d12 = (rem >> 60) + c6;
        [
            (a0[0] + a1[0] + a2[0]) + (a3[0] + a4[0] + a5[0]) + rho_top[0] * d12,
            (a0[1] + a1[1] + a2[1]) + (a3[1] + a4[1] + a5[1]) + rho_top[1] * d12,
            (a0[2] + a1[2] + a2[2]) + (a3[2] + a4[2] + a5[2]) + rho_top[2] * d12,
            (a0[3] + a1[3] + a2[3]) + (a3[3] + a4[3] + a5[3]) + rho_top[3] * d12,
        ]
    }

    let eq64_lo_c0: [u64; R64_D] = std::array::from_fn(|t| eq64_lo[t].c0);
    let eq64_lo_c1: [u64; R64_D] = std::array::from_fn(|t| eq64_lo[t].c1);

    let eval_range = |p_lo: usize, p_hi: usize| -> Q32Ext8 {
        if let Some(avx) = talon_math::arch::avx512::Avx512Q64Token::try_new() {
            let mut poly_acc_u64 = [[[0u64; 8]; ULTRA_LIFTS]; R64_D];
            let mut dot_buf = [[0i64; 4]; 1024];
            let mut tot_buf = [[0i64; 4]; R64_D];
            let mut phi_c0 = [0u64; R64_D];
            let mut phi_c1 = [0u64; R64_D];
            let mut d0 = [0i64; 16];
            let mut d1 = [0i64; 16];
            let mut p = p_lo;
            while p < p_hi {
                let batch_p = 16usize.min(p_hi - p);
                let start_sc = p * R64_D;
                let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
                if use_nibble {
                    Bin1Proj256::eval_block_dots_nibble_l1(
                        k0,
                        k1,
                        start_sc,
                        len_sc,
                        &nib_luts,
                        &mut dot_buf,
                    );
                } else {
                    Bin1Proj256::eval_block_dots_l1_pub(
                        k0,
                        k1,
                        start_sc,
                        len_sc,
                        &byte_luts,
                        &mut dot_buf,
                    );
                }
                for bp in 0..batch_p {
                    let q64_h = eq64_hi[p + bp];
                    let eqp = eq_active[p + bp];
                    let off = bp * R64_D;
                    avx.q64ext_mul_scalar_64(
                        q64_h,
                        &eq64_lo_c0,
                        &eq64_lo_c1,
                        &mut phi_c0,
                        &mut phi_c1,
                    );
                    for t in 0..R64_D {
                        let b_dot = dot_buf[off + t];
                        tot_buf[t] = if limb_bits == 4 {
                            let l0 = eval_b4_lut(phi_c0[t], &limb_lut_c0, &carry_out);
                            let l1 = eval_b4_lut(phi_c1[t], &limb_lut_c1, &carry_out);
                            [
                                b_dot[0] + l0[0] + l1[0],
                                b_dot[1] + l0[1] + l1[1],
                                b_dot[2] + l0[2] + l1[2],
                                b_dot[3] + l0[3] + l1[3],
                            ]
                        } else if limb_bits == 5 {
                            let l0 =
                                eval_b5_lut(phi_c0[t], &limb_lut5_c0, &carry_out_b5, rho_top_c0);
                            let l1 =
                                eval_b5_lut(phi_c1[t], &limb_lut5_c1, &carry_out_b5, rho_top_c1);
                            [
                                b_dot[0] + l0[0] + l1[0],
                                b_dot[1] + l0[1] + l1[1],
                                b_dot[2] + l0[2] + l1[2],
                                b_dot[3] + l0[3] + l1[3],
                            ]
                        } else {
                            decompose_q64_limbs(phi_c0[t], limb_bits, &mut d0);
                            decompose_q64_limbs(phi_c1[t], limb_bits, &mut d1);
                            let mut acc_l = b_dot;
                            for a in 0..limbs_per_coord {
                                let v0 = d0[a];
                                let v1 = d1[a];
                                let r0 = rho_t[a];
                                let r1 = rho_t[limbs_per_coord + a];
                                acc_l[0] += r0[0] * v0 + r1[0] * v1;
                                acc_l[1] += r0[1] * v0 + r1[1] * v1;
                                acc_l[2] += r0[2] * v0 + r1[2] * v1;
                                acc_l[3] += r0[3] * v0 + r1[3] * v1;
                            }
                            acc_l
                        };
                    }
                    avx.acc_q32_ext8_poly(&tot_buf, R64_D, eqp.c, &mut poly_acc_u64);
                }
                p += batch_p;
            }
            let mut tot = Q32Ext8::ZERO;
            for t in 0..R64_D {
                for b in 0..ULTRA_LIFTS {
                    let src = &poly_acc_u64[t][b];
                    let elem = Q32Ext8 {
                        c: std::array::from_fn(|l| {
                            (src[l] % talon_math::ring::r64_q32::Q32_P64) as u32
                        }),
                    };
                    tot = tot.add(t_tbl[b][t].mul(elem));
                }
            }
            return tot;
        }

        let mut poly_acc = [[[0i128; 8]; ULTRA_LIFTS]; R64_D];
        let mut dot_buf = [[0i64; 4]; 1024];
        let mut d0 = [0i64; 16];
        let mut d1 = [0i64; 16];
        let mut p = p_lo;
        while p < p_hi {
            let batch_p = 16usize.min(p_hi - p);
            let start_sc = p * R64_D;
            let len_sc = (batch_p * R64_D).min(n_scalars - start_sc);
            if use_nibble {
                Bin1Proj256::eval_block_dots_nibble_l1(
                    k0,
                    k1,
                    start_sc,
                    len_sc,
                    &nib_luts,
                    &mut dot_buf,
                );
            } else {
                Bin1Proj256::eval_block_dots_l1_pub(
                    k0,
                    k1,
                    start_sc,
                    len_sc,
                    &byte_luts,
                    &mut dot_buf,
                );
            }
            for bp in 0..batch_p {
                let q64_h = eq64_hi[p + bp];
                let eqp = eq_active[p + bp];
                let e0 = eqp.c[0] as i128;
                let e1 = eqp.c[1] as i128;
                let e2 = eqp.c[2] as i128;
                let e3 = eqp.c[3] as i128;
                let e4 = eqp.c[4] as i128;
                let e5 = eqp.c[5] as i128;
                let e6 = eqp.c[6] as i128;
                let e7 = eqp.c[7] as i128;
                let off = bp * R64_D;
                for t in 0..R64_D {
                    let phi = q64_h.mul(eq64_lo[t]);
                    let b_dot = dot_buf[off + t];
                    let tot_v = if limb_bits == 4 {
                        let l0 = eval_b4_lut(phi.c0, &limb_lut_c0, &carry_out);
                        let l1 = eval_b4_lut(phi.c1, &limb_lut_c1, &carry_out);
                        [
                            b_dot[0] + l0[0] + l1[0],
                            b_dot[1] + l0[1] + l1[1],
                            b_dot[2] + l0[2] + l1[2],
                            b_dot[3] + l0[3] + l1[3],
                        ]
                    } else if limb_bits == 5 {
                        let l0 = eval_b5_lut(phi.c0, &limb_lut5_c0, &carry_out_b5, rho_top_c0);
                        let l1 = eval_b5_lut(phi.c1, &limb_lut5_c1, &carry_out_b5, rho_top_c1);
                        [
                            b_dot[0] + l0[0] + l1[0],
                            b_dot[1] + l0[1] + l1[1],
                            b_dot[2] + l0[2] + l1[2],
                            b_dot[3] + l0[3] + l1[3],
                        ]
                    } else {
                        decompose_q64_limbs(phi.c0, limb_bits, &mut d0);
                        decompose_q64_limbs(phi.c1, limb_bits, &mut d1);
                        let mut acc_l = b_dot;
                        for a in 0..limbs_per_coord {
                            let v0 = d0[a];
                            let v1 = d1[a];
                            let r0 = rho_t[a];
                            let r1 = rho_t[limbs_per_coord + a];
                            acc_l[0] += r0[0] * v0 + r1[0] * v1;
                            acc_l[1] += r0[1] * v0 + r1[1] * v1;
                            acc_l[2] += r0[2] * v0 + r1[2] * v1;
                            acc_l[3] += r0[3] * v0 + r1[3] * v1;
                        }
                        acc_l
                    };
                    let acc_t = &mut poly_acc[t];
                    for b in 0..ULTRA_LIFTS {
                        let vb = tot_v[b] as i128;
                        let dst = &mut acc_t[b];
                        dst[0] += vb * e0;
                        dst[1] += vb * e1;
                        dst[2] += vb * e2;
                        dst[3] += vb * e3;
                        dst[4] += vb * e4;
                        dst[5] += vb * e5;
                        dst[6] += vb * e6;
                        dst[7] += vb * e7;
                    }
                }
            }
            p += batch_p;
        }
        let mut tot = Q32Ext8::ZERO;
        for t in 0..R64_D {
            for b in 0..ULTRA_LIFTS {
                let src = &poly_acc[t][b];
                let elem = Q32Ext8 {
                    c: std::array::from_fn(|l| q32_from_i128(src[l])),
                };
                tot = tot.add(t_tbl[b][t].mul(elem));
            }
        }
        tot
    };

    if n_polys >= 64 && num_threads() > 1 {
        let nt = num_threads().min(n_polys / 16).max(1);
        let blk = n_polys.div_ceil(nt);
        let parts = par_map_range(nt, |tid| {
            let lo = tid * blk;
            let hi = (lo + blk).min(n_polys);
            if lo < hi {
                eval_range(lo, hi)
            } else {
                Q32Ext8::ZERO
            }
        });
        let mut tot = Q32Ext8::ZERO;
        for p in parts {
            tot = tot.add(p);
        }
        tot
    } else {
        eval_range(0, n_polys)
    }
}

pub(crate) fn commit_ultra_stage_t(
    st: &UltraStageParams,
    w: &[i64],
) -> (Q32SisNode, Vec<[i64; R64_D]>) {
    let row_scalars = st.n_i * R64_D;
    let t_nodes: Vec<Q32SisNode> = if st.r_i >= 4 && num_threads() > 1 {
        par_map_range(st.r_i, |row| {
            let lo = row * row_scalars;
            if lo >= w.len() {
                Q32SisNode::zero(st.k1)
            } else {
                let hi = (lo + row_scalars).min(w.len());
                st.a_mat.commit_i64(&w[lo..hi])
            }
        })
    } else {
        (0..st.r_i)
            .map(|row| {
                let lo = row * row_scalars;
                if lo >= w.len() {
                    Q32SisNode::zero(st.k1)
                } else {
                    let hi = (lo + row_scalars).min(w.len());
                    st.a_mat.commit_i64(&w[lo..hi])
                }
            })
            .collect()
    };

    let mut t_hat = vec![[0i64; R64_D]; st.t_polys];
    let mut b_buf = vec![0i64; st.t_polys * R64_D];
    let ell_t = st.ell_t;
    let mut digs = [0i64; ULTRA_MAX_ELL_T];
    for row in 0..st.r_i {
        for k_row in 0..st.k1 {
            let poly = &t_nodes[row].polys[k_row];
            let mut d_polys = [[0i64; R64_D]; ULTRA_MAX_ELL_T];
            for c in 0..R64_D {
                gadget_decompose_q32_base(poly[c], st.base_t, ell_t, &mut digs[..ell_t]);
                for d in 0..ell_t {
                    d_polys[d][c] = digs[d];
                }
            }
            for d in 0..ell_t {
                let p_idx = (row * st.k1 + k_row) * ell_t + d;
                t_hat[p_idx] = d_polys[d];
                b_buf[p_idx * R64_D..(p_idx + 1) * R64_D].copy_from_slice(&d_polys[d]);
            }
        }
    }
    let u_t = st.b_mat.commit_i64(&b_buf);
    (u_t, t_hat)
}

/// Compute `r_i` single base-ring polynomials $Z_j \in R_{64}$ (`Z_{j, s} = sum_{col=0}^{n_i-1} eq_col[col] * Psi_s(W[j, col])`)!
pub(crate) fn compute_stage_zs_r64(
    ntt: &PartialNtt64Q32,
    w: &[i64],
    n_i: usize,
    r_i: usize,
    r_col: &[Q32Ext8],
) -> Vec<[u32; R64_D]> {
    let eq_col = build_eq_table_q32_ext8_lsb(r_col);
    debug_assert!(eq_col.len() >= n_i);
    let row_scalars = n_i * R64_D;
    let calc_row = |row: usize| -> [u32; R64_D] {
        let mut acc = [Q32Ext8::ZERO; R64_SLOTS];
        let r_base = row * row_scalars;
        if r_base < w.len() {
            let max_j = (w.len() - r_base).div_ceil(R64_D).min(n_i);
            for j in 0..max_j {
                let mut coeff = [0u32; R64_D];
                let lo = r_base + j * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    coeff[t - lo] = q32_from_i64(w[t]);
                }
                let slots = ntt.r64_to_k0_slots(&coeff);
                let eqv = eq_col[j];
                for s in 0..R64_SLOTS {
                    acc[s] = acc[s].add(eqv.mul(slots[s]));
                }
            }
        }
        ntt.k0_slots_to_r64(&acc)
    };
    if r_i >= 4 && num_threads() > 1 {
        par_map_range(r_i, calc_row)
    } else {
        (0..r_i).map(calc_row).collect()
    }
}

pub(crate) fn fold_and_decompose_w_ultra(
    w: &[i64],
    n_i: usize,
    r_i: usize,
    ell_w: usize,
    b_w: i64,
    cs: &[Challenge64],
) -> (Vec<i64>, Vec<i64>) {
    debug_assert_eq!(cs.len(), r_i.saturating_sub(1));
    let row_scalars = n_i * R64_D;
    let mut w_folded = vec![0i64; row_scalars];
    let fold_col = |j: usize, dst: &mut [i64]| {
        let mut folded = [0i64; R64_D];
        let lo0 = j * R64_D;
        if lo0 < w.len() {
            let hi0 = (lo0 + R64_D).min(w.len());
            folded[..hi0 - lo0].copy_from_slice(&w[lo0..hi0]);
        }
        for row in 1..r_i {
            let off = row * row_scalars + j * R64_D;
            if off < w.len() {
                let mut tmp = [0i64; R64_D];
                let hi = (off + R64_D).min(w.len());
                tmp[..hi - off].copy_from_slice(&w[off..hi]);
                cs[row - 1].mac_i64(&mut folded, &tmp);
            }
        }
        dst.copy_from_slice(&folded);
    };
    if n_i >= 32 && num_threads() > 1 {
        par_for_chunks_mut(&mut w_folded, R64_D, fold_col);
    } else {
        for j in 0..n_i {
            fold_col(j, &mut w_folded[j * R64_D..(j + 1) * R64_D]);
        }
    }
    if ell_w == 1 {
        return (w_folded, Vec::new());
    }
    let mut out = vec![0i64; n_i * 2 * R64_D];
    for j in 0..n_i {
        let src = &w_folded[j * R64_D..(j + 1) * R64_D];
        let dst = &mut out[j * 2 * R64_D..(j + 1) * 2 * R64_D];
        for c in 0..R64_D {
            let (d0, d1) = gadget_decompose_i64_2(src[c], b_w);
            dst[c] = d0;
            dst[R64_D + c] = d1;
        }
    }
    (out, w_folded)
}

pub(crate) fn dot_u32_i64_mod_q32(eta: &[u32], y: &[i64]) -> u32 {
    let mut acc = 0i128;
    for (&e, &yi) in eta.iter().zip(y.iter()) {
        acc += (e as i128) * (yi as i128);
    }
    acc.rem_euclid(Q32_P as i128) as u32
}

pub(crate) fn build_ultra_bridge_linear_grid(
    ntt: &PartialNtt64Q32,
    st: &UltraStageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext8],
    alpha_b: &[[Q32Ext8; R64_SLOTS]],
    alpha_a: &[[Q32Ext8; R64_SLOTS]],
    alpha_z: &[Q32Ext8; R64_SLOTS],
    v_slots_comb: &[[[Q32Ext8; R64_SLOTS]; ULTRA_LIFTS]],
    betas_next: &[Q32Ext8; ULTRA_LIFTS],
    gamma: Q32Ext8,
) -> Vec<Q32Ext8> {
    let total_slots = st.next_r_stride * st.next_n_stride * R64_SLOTS;
    let mut l_grid = vec![Q32Ext8::ZERO; total_slots];
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);

    let log_n = st.in_n_stride.trailing_zeros() as usize;
    let r_col_cur = &cur_r[3..3 + log_n];
    let eq_col_cur = build_eq_table_q32_ext8_lsb(r_col_cur);

    let mut c_k0 = Vec::with_capacity(st.r_i);
    c_k0.push([Q32Ext8::ONE; R64_SLOTS]);
    for c in cs {
        c_k0.push(ntt.r64_to_k0_slots(&challenge64_to_q32_poly(c)));
    }

    let put = |l_grid: &mut [Q32Ext8], idx: usize, val: &[Q32Ext8; R64_SLOTS]| {
        let hc = (idx / st.next_n) * st.next_n_stride + (idx % st.next_n);
        let base = hc * R64_SLOTS;
        for s in 0..R64_SLOTS {
            l_grid[base + s] = l_grid[base + s].add(val[s]);
        }
    };

    // 1. Term B(t_hat) == u_cur (`idx in t_off .. t_off + t_polys`)
    let b_trans = st.b_mat.expand_transpose_k0(alpha_b);
    for (i, slot) in b_trans.iter().enumerate() {
        put(&mut l_grid, st.t_off + i, slot);
    }

    // 2a & 3a. w_hat (`idx in 0 .. ell_w * n_i`)
    let a_trans = st.a_mat.expand_transpose_k0(alpha_a);
    if st.ell_w == 1 {
        for j in 0..st.n_i {
            let g2_eq = g2.mul(eq_col_cur[j]);
            let mut v = [Q32Ext8::ZERO; R64_SLOTS];
            for s in 0..R64_SLOTS {
                v[s] = a_trans[j][s].mul(gamma).add(alpha_z[s].mul(g2_eq));
            }
            put(&mut l_grid, j, &v);
        }
    } else {
        let bw_u32 = st.b_w as u32;
        for j in 0..st.n_i {
            let g2_eq = g2.mul(eq_col_cur[j]);
            for d in 0..2usize {
                let pw = if d == 0 { 1u32 } else { bw_u32 };
                let s_a = gamma.scale(pw);
                let s_z = g2_eq.scale(pw);
                let mut v = [Q32Ext8::ZERO; R64_SLOTS];
                for s in 0..R64_SLOTS {
                    v[s] = a_trans[j][s].mul(s_a).add(alpha_z[s].mul(s_z));
                }
                put(&mut l_grid, j * 2 + d, &v);
            }
        }
    }

    // 2b. -gamma * sum c_row * t_row (`idx in t_off .. t_off + t_polys`)
    let ell_t = st.ell_t;
    let bt_u32 = st.base_t as u32;
    let mut bt_pows = [1u32; ULTRA_MAX_ELL_T];
    for d in 1..ell_t {
        bt_pows[d] = q32_mul(bt_pows[d - 1], bt_u32);
    }
    let neg_g = gamma.neg();
    for row in 0..st.r_i {
        for k_row in 0..st.k1 {
            let mut prod = [Q32Ext8::ZERO; R64_SLOTS];
            for s in 0..R64_SLOTS {
                prod[s] = neg_g.mul(c_k0[row][s]).mul(alpha_a[k_row][s]);
            }
            for d in 0..ell_t {
                let mut v = [Q32Ext8::ZERO; R64_SLOTS];
                for s in 0..R64_SLOTS {
                    v[s] = prod[s].scale(bt_pows[d]);
                }
                let p_idx = (row * st.k1 + k_row) * ell_t + d;
                put(&mut l_grid, st.t_off + p_idx, &v);
            }
        }
    }

    // 3. g3 * (Bin1_next + Bin1_w * G_w) combined 4-base lifts (reuses cached NTT slots!)
    let g3_betas: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| g3.mul(betas_next[b]));
    add_cached_v_slots_into_grid_k0(
        v_slots_comb,
        &g3_betas,
        st.next_n,
        st.next_n_stride,
        &mut l_grid,
    );

    l_grid
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_ultra_bridge_linear_at(
    ntt: &PartialNtt64Q32,
    st: &UltraStageParams,
    cs: &[Challenge64],
    cur_r: &[Q32Ext8],
    r_next: &[Q32Ext8],
    alpha_b: &[[Q32Ext8; R64_SLOTS]],
    alpha_a: &[[Q32Ext8; R64_SLOTS]],
    alpha_z: &[Q32Ext8; R64_SLOTS],
    bin1_next: &Bin1Proj256,
    eta4_next: &[[u32; BIN1_OUT]; ULTRA_LIFTS],
    bin1_w_opt: Option<(&Bin1Proj256, &[[u32; BIN1_OUT]; ULTRA_LIFTS])>,
    betas_next: &[Q32Ext8; ULTRA_LIFTS],
    gamma: Q32Ext8,
) -> Q32Ext8 {
    let g2 = gamma.mul(gamma);
    let g3 = g2.mul(gamma);

    let r_slot_next = &r_next[..3];
    let r_poly_next = &r_next[3..];
    let eq_slot_v = build_eq_table_q32_ext8_lsb(r_slot_next);
    let eq_slot: [Q32Ext8; R64_SLOTS] = std::array::from_fn(|s| eq_slot_v[s]);
    let eq_active = build_eq_active_k0(r_poly_next, st.next_n, st.next_n_stride, st.active_next);

    let log_n = st.in_n_stride.trailing_zeros() as usize;
    let eq_col_cur = build_eq_table_q32_ext8_lsb(&cur_r[3..3 + log_n]);
    let g3_betas: [Q32Ext8; ULTRA_LIFTS] = std::array::from_fn(|b| g3.mul(betas_next[b]));

    // Precompute `w_eq[j]` (`eq_active[j]` for `ell_w == 1`, or `eq_active[2*j] + b_w * eq_active[2*j+1]`
    // for `ell_w == 2`) once so `a_mat` and optional `bin1_w` execute concurrently alongside `b_mat`/`bin1_next`.
    let mut w_eq = Vec::with_capacity(st.n_i);
    let mut w_col_dot = Q32Ext8::ZERO;
    if st.ell_w == 1 {
        for j in 0..st.n_i {
            let wj = eq_active[j];
            w_col_dot = w_col_dot.add(wj.mul(eq_col_cur[j]));
            w_eq.push(wj);
        }
    } else {
        let bw_u32 = st.b_w as u32;
        for j in 0..st.n_i {
            let wj = eq_active[2 * j].add(eq_active[2 * j + 1].scale(bw_u32));
            w_col_dot = w_col_dot.add(wj.mul(eq_col_cur[j]));
            w_eq.push(wj);
        }
    }

    let ((term_b, term_bin1), (term_a_rest, term_bw)) = par_join(
        || {
            par_join(
                || {
                    st.b_mat.eval_transpose_weights_k0(
                        alpha_b,
                        &eq_slot,
                        &eq_active[st.t_off..st.t_off + st.t_polys],
                    )
                },
                || {
                    bin1_next
                        .eval_4base_lifts_at_k0(eta4_next, &g3_betas, &eq_slot, &eq_active, ntt)
                },
            )
        },
        || {
            par_join(
                || {
                    let a_val = st.a_mat.eval_transpose_weights_k0(alpha_a, &eq_slot, &w_eq);
                    let mut sub = gamma.mul(a_val);

                    let mut az_slot_dot = Q32Ext8::ZERO;
                    for s in 0..R64_SLOTS {
                        az_slot_dot = az_slot_dot.add(eq_slot[s].mul(alpha_z[s]));
                    }
                    sub = sub.add(g2.mul(w_col_dot).mul(az_slot_dot));

                    let mut c_k0 = Vec::with_capacity(st.r_i);
                    c_k0.push([Q32Ext8::ONE; R64_SLOTS]);
                    for c in cs {
                        c_k0.push(ntt.r64_to_k0_slots(&challenge64_to_q32_poly(c)));
                    }
                    let ell_t = st.ell_t;
                    let bt_u32 = st.base_t as u32;
                    let mut bt_pows = [1u32; ULTRA_MAX_ELL_T];
                    for d in 1..ell_t {
                        bt_pows[d] = q32_mul(bt_pows[d - 1], bt_u32);
                    }

                    // 2b. -gamma * sum c_row * t_row
                    let mut t_sum = Q32Ext8::ZERO;
                    for row in 0..st.r_i {
                        for k_row in 0..st.k1 {
                            let base = st.t_off + (row * st.k1 + k_row) * ell_t;
                            let mut wt = Q32Ext8::ZERO;
                            for d in 0..ell_t {
                                wt = wt.add(eq_active[base + d].scale(bt_pows[d]));
                            }
                            let mut s_dot = Q32Ext8::ZERO;
                            for s in 0..R64_SLOTS {
                                s_dot =
                                    s_dot.add(eq_slot[s].mul(c_k0[row][s]).mul(alpha_a[k_row][s]));
                            }
                            t_sum = t_sum.add(wt.mul(s_dot));
                        }
                    }
                    sub.add(gamma.neg().mul(t_sum))
                },
                || match bin1_w_opt {
                    Some((bin1_w, eta4_w)) => {
                        bin1_w.eval_4base_lifts_at_k0(eta4_w, &g3_betas, &eq_slot, &w_eq, ntt)
                    }
                    None => Q32Ext8::ZERO,
                },
            )
        },
    );

    term_b.add(term_bin1).add(term_a_rest).add(term_bw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use talon_math::ring::r64_q32::gadget_decompose_q64_b5;
    use talon_math::transcript::FastPrng;

    #[test]
    fn test_ultra_limb_bits_5_lut_bit_exact() {
        let mut prng = FastPrng::from_seed(&[0x55u8; 32], 19);
        let mut rho_t = [[0i64; ULTRA_LIFTS]; 13];
        for r in &mut rho_t {
            for b in r.iter_mut() {
                *b = (prng.next_u64() % (Q32_P as u64)) as i64;
            }
        }
        let mut carry_out_b5 = vec![0usize; 2048];
        let mut luts = vec![[[0i64; ULTRA_LIFTS]; 2048]; 6];
        for idx in 0..2048usize {
            let cin = (idx >> 10) as i64;
            let chunk10 = (idx & 0x3FF) as i64;
            let v = chunk10 + cin;
            let d_lo = (v << 59) >> 59;
            let v1 = (v - d_lo) >> 5;
            let d_hi = (v1 << 59) >> 59;
            carry_out_b5[idx] = ((v1 - d_hi) >> 5) as usize;
            for k in 0..6 {
                for b in 0..ULTRA_LIFTS {
                    luts[k][idx][b] = rho_t[2 * k][b] * d_lo + rho_t[2 * k + 1][b] * d_hi;
                }
            }
        }
        let edges = [
            0u64,
            1,
            15,
            16,
            31,
            32,
            1023,
            1024,
            Q64_P / 2,
            Q64_P / 2 + 1,
            Q64_P - 1,
            Q64_P - 16,
            Q64_P - 1024,
            (1u64 << 60) - 1,
            1u64 << 60,
            Q64_P - (1u64 << 60),
        ];
        for idx in 0..5000usize {
            let val = if idx < edges.len() {
                edges[idx]
            } else {
                prng.next_u64() % Q64_P
            };
            let rem: i64 = if val <= Q64_P / 2 {
                val as i64
            } else {
                -((Q64_P - val) as i64)
            };
            let u = rem as u64;
            let i0 = (u & 0x3FF) as usize;
            let a0 = luts[0][i0];
            let c1 = carry_out_b5[i0];
            let i1 = (c1 << 10) | (((u >> 10) & 0x3FF) as usize);
            let a1 = luts[1][i1];
            let c2 = carry_out_b5[i1];
            let i2 = (c2 << 10) | (((u >> 20) & 0x3FF) as usize);
            let a2 = luts[2][i2];
            let c3 = carry_out_b5[i2];
            let i3 = (c3 << 10) | (((u >> 30) & 0x3FF) as usize);
            let a3 = luts[3][i3];
            let c4 = carry_out_b5[i3];
            let i4 = (c4 << 10) | (((u >> 40) & 0x3FF) as usize);
            let a4 = luts[4][i4];
            let c5 = carry_out_b5[i4];
            let i5 = (c5 << 10) | (((u >> 50) & 0x3FF) as usize);
            let a5 = luts[5][i5];
            let c6 = carry_out_b5[i5] as i64;
            let d12 = (rem >> 60) + c6;
            let got: [i64; ULTRA_LIFTS] = std::array::from_fn(|b| {
                (a0[b] + a1[b] + a2[b]) + (a3[b] + a4[b] + a5[b]) + rho_t[12][b] * d12
            });
            let digs = gadget_decompose_q64_b5(val, Q64_P);
            let mut exp = [0i64; ULTRA_LIFTS];
            for a in 0..13 {
                for b in 0..ULTRA_LIFTS {
                    exp[b] += rho_t[a][b] * digs[a];
                }
            }
            assert_eq!(got, exp, "eval_b5_lut mismatch for val={val:#x}");
        }
    }
}
