//! Stage-1 14/15-bit cyclotomic superring $S_{648}$ Ajtai commitment and streaming fold
//! for unified `KestrelBin<KAPPA_S, NP>`.

use std::sync::Arc;

use talon_math::arch::avx512::Avx512BwToken;
use talon_math::config::{num_threads, par_map_range};
use talon_math::field::f2_162::F2_162;
use talon_math::ring::s648::{
    pack_4_f2_162_to_s648_bytes, Challenge162Signed, I16x8, I32x8, S648RnsNtt, S648_D, S648_N81,
    S648_PRIMES,
};
use talon_math::transcript::Shake256;

use crate::exact64::pow_mod_u64;

/// Binary witness input representation for Stage-1 commit and open.
#[derive(Clone, Copy)]
pub enum BinaryWitness<'a> {
    /// Standard slice of $\F_{2^{162}}$ field elements (`N_elems` elements, `24` bytes/elem).
    F2Slice(&'a [F2_162]),
    /// Compact native `S648`-packed witness (`N_elems / 4` blocks of 81 bytes, exact `162` bits/elem,
    /// zero bit-packing overhead during commit and fold!).
    PackedS648(&'a [[u8; S648_N81]]),
}

impl<'a> BinaryWitness<'a> {
    /// Number of $\F_{2^{162}}$ elements represented by this witness.
    #[inline]
    pub fn n_elems(&self) -> usize {
        match self {
            Self::F2Slice(w) => w.len(),
            Self::PackedS648(p) => p.len() * 4,
        }
    }
}

/// RNS prime index mapping into `S648_PRIMES = [9721, 17497, 19441]`.
#[inline(always)]
pub const fn prime_indices<const NP: usize>() -> [usize; NP] {
    match NP {
        2 => {
            let mut a = [0usize; NP];
            a[0] = 1; // 17497
            a[1] = 2; // 19441
            a
        }
        3 => {
            let mut a = [0usize; NP];
            a[0] = 0; // 9721
            a[1] = 1; // 17497
            a[2] = 2; // 19441
            a
        }
        _ => panic!("KestrelBin supports NP in {{2, 3}}"),
    }
}

/// Stage-1 flat Module-SIS Ajtai key over $S_{648}$ with rank `KAPPA_S in {1, 2}` and `NP in {2, 3}` primes.
pub struct S648Ajtai<const KAPPA_S: usize, const NP: usize> {
    pub r_s: usize,
    pub seed_digest: [u8; 32],
    pub rns: Arc<S648RnsNtt>,
    /// Public coefficients `[ps][rho * KAPPA_S + k]` in `[-p/2, p/2]`.
    pub coeffs: [Vec<[i16; S648_D]>; NP],
    /// Montgomery-scaled forward NTTs `[ps][rho * KAPPA_S + k]` for zero-division MACs.
    pub ntt_mont: [Vec<[I16x8; S648_N81]>; NP],
}

impl<const KAPPA_S: usize, const NP: usize> S648Ajtai<KAPPA_S, NP> {
    pub fn setup(rns: Arc<S648RnsNtt>, seed: &[u8; 32], domain: u64, r_s: usize) -> Self {
        assert!(KAPPA_S == 1 || KAPPA_S == 2, "KAPPA_S must be 1 or 2");
        assert!(NP == 2 || NP == 3, "NP must be 2 or 3");
        let p_idx = prime_indices::<NP>();
        let mut xof = Shake256::from_seed_domain(seed, domain);
        let mut seed_digest = [0u8; 32];
        xof.squeeze(&mut seed_digest);
        let mut coeffs: [Vec<[i16; S648_D]>; NP] =
            std::array::from_fn(|_| vec![[0i16; S648_D]; r_s * KAPPA_S]);
        for ps in 0..NP {
            let p = S648_PRIMES[p_idx[ps]] as u64;
            let half_p = (p / 2) as i64;
            let lim = u64::MAX - (u64::MAX % p);
            for poly in &mut coeffs[ps] {
                for c in poly.iter_mut() {
                    let v = loop {
                        let r = xof.squeeze_u64();
                        if r < lim {
                            break (r % p) as i64;
                        }
                    };
                    *c = if v > half_p {
                        (v - p as i64) as i16
                    } else {
                        v as i16
                    };
                }
            }
        }
        let ntt_mont: [Vec<[I16x8; S648_N81]>; NP] = std::array::from_fn(|ps| {
            let ntt_p = &rns.primes[p_idx[ps]];
            let cs = &coeffs[ps];
            par_map_range(r_s * KAPPA_S, |idx| ntt_p.forward_i16_mont_scaled(&cs[idx]))
        });
        Self {
            r_s,
            seed_digest,
            rns,
            coeffs,
            ntt_mont,
        }
    }

    pub fn commit_col_block(
        &self,
        witness: BinaryWitness<'_>,
        r_s: usize,
        j_start: usize,
        n_cols: usize,
    ) -> Vec<[[[i16; S648_D]; KAPPA_S]; NP]> {
        debug_assert!(n_cols <= 8 && r_s.is_multiple_of(8));
        let p_idx = prime_indices::<NP>();
        if n_cols.is_multiple_of(4)
            && let Some(avx) = Avx512BwToken::try_new()
        {
            return match witness {
                BinaryWitness::F2Slice(w1) => avx.s648_commit_col_block_f2::<KAPPA_S, NP>(
                    &self.rns,
                    p_idx,
                    &self.ntt_mont,
                    w1,
                    r_s,
                    j_start,
                    n_cols,
                ),
                BinaryWitness::PackedS648(pk) => avx.s648_commit_col_block_packed::<KAPPA_S, NP>(
                    &self.rns,
                    p_idx,
                    &self.ntt_mont,
                    pk,
                    r_s,
                    j_start,
                    n_cols,
                ),
            };
        }

        let mut col_ntt = vec![[[[I16x8::default(); S648_N81]; KAPPA_S]; NP]; n_cols];
        let mut packed_bytes = [[[0u8; S648_N81]; 8]; 8];
        for rho_blk in (0..r_s).step_by(8) {
            match witness {
                BinaryWitness::F2Slice(w1) => {
                    let col_elems = r_s * 4;
                    for c_idx in 0..n_cols {
                        let col_base = (j_start + c_idx) * col_elems;
                        for r in 0..8 {
                            let elem_base = col_base + (rho_blk + r) * 4;
                            let quad = [
                                w1[elem_base],
                                w1[elem_base + 1],
                                w1[elem_base + 2],
                                w1[elem_base + 3],
                            ];
                            packed_bytes[c_idx][r] = pack_4_f2_162_to_s648_bytes(&quad);
                        }
                    }
                }
                BinaryWitness::PackedS648(pk) => {
                    for c_idx in 0..n_cols {
                        let col_base = (j_start + c_idx) * r_s + rho_blk;
                        packed_bytes[c_idx].copy_from_slice(&pk[col_base..col_base + 8]);
                    }
                }
            }

            for ps in 0..NP {
                let ntt_p = &self.rns.primes[p_idx[ps]];
                let a_slice = &self.ntt_mont[ps];
                let mut w_ntts = [[[I16x8::default(); S648_N81]; 8]; 8];
                for c_idx in 0..n_cols {
                    for r in 0..8 {
                        w_ntts[c_idx][r] = ntt_p.forward_bin_bytes(&packed_bytes[c_idx][r]);
                    }
                }
                for c_idx in 0..n_cols {
                    for k in 0..KAPPA_S {
                        let mut acc = [I32x8::zero(); S648_N81];
                        for r in 0..8 {
                            let a_k = &a_slice[(rho_blk + r) * KAPPA_S + k];
                            let wn = &w_ntts[c_idx][r];
                            for i in 0..S648_N81 {
                                acc[i].mac_s16(a_k[i], wn[i]);
                            }
                        }
                        let dst = &mut col_ntt[c_idx][ps][k];
                        for i in 0..S648_N81 {
                            let red = acc[i]
                                .mont_reduce_to_i16(ntt_p.p_vec, ntt_p.pinv_vec)
                                .barrett(ntt_p.p_vec, ntt_p.vbar_vec);
                            dst[i] = dst[i].add(red).barrett(ntt_p.p_vec, ntt_p.vbar_vec);
                        }
                    }
                }
            }
        }

        let mut out = vec![[[[0i16; S648_D]; KAPPA_S]; NP]; n_cols];
        for c_idx in 0..n_cols {
            for ps in 0..NP {
                let ntt_p = &self.rns.primes[p_idx[ps]];
                for k in 0..KAPPA_S {
                    out[c_idx][ps][k] = ntt_p.inverse_i16(&col_ntt[c_idx][ps][k]);
                }
            }
        }
        out
    }
}

/// Fast 1-prime (`p = 17497`, 3-insn `vpmulhrsw` Barretts) streaming fold `w_1 = W_1 * c_1`.
pub fn fold_w1_streaming_1prime(
    rns: &S648RnsNtt,
    r_s: usize,
    m_s: usize,
    witness: BinaryWitness<'_>,
    cs: &[Challenge162Signed],
) -> Vec<[i64; S648_D]> {
    let ntt1 = &rns.primes[1]; // 17497
    let c_ntt1: Vec<[I16x8; S648_N81]> = cs
        .iter()
        .map(|c| ntt1.forward_i16_mont_scaled(&c.to_s648_i16()))
        .collect();

    let n_workers = num_threads().min(m_s / 4).max(1);
    let cols_per_worker = (m_s.div_ceil(n_workers) + 3) & !3;
    let actual_workers = m_s.div_ceil(cols_per_worker);
    let avx_bw = if r_s.is_multiple_of(4) {
        Avx512BwToken::try_new()
    } else {
        None
    };

    let partial_ntts: Vec<Vec<[I16x8; S648_N81]>> = par_map_range(actual_workers, |wi| {
        let j_begin = wi * cols_per_worker;
        let j_end = (j_begin + cols_per_worker).min(m_s);
        if let Some(avx) = avx_bw {
            return match witness {
                BinaryWitness::F2Slice(w1) => {
                    avx.s648_fold_1prime_worker_f2(ntt1, w1, &c_ntt1, r_s, j_begin, j_end)
                }
                BinaryWitness::PackedS648(pk) => {
                    avx.s648_fold_1prime_worker_packed(ntt1, pk, &c_ntt1, r_s, j_begin, j_end)
                }
            };
        }
        let mut acc1 = vec![[I16x8::default(); S648_N81]; r_s];
        for j_blk in (j_begin..j_end).step_by(8) {
            let n_c = (j_end - j_blk).min(8);
            for rho_blk in (0..r_s).step_by(8) {
                let mut tmp1 = [[I32x8::zero(); S648_N81]; 8];
                for o in 0..n_c {
                    let j = j_blk + o;
                    let cn1 = &c_ntt1[j];
                    for r in 0..8 {
                        let w_n1 = match witness {
                            BinaryWitness::F2Slice(w1) => {
                                let base = j * (r_s * 4) + (rho_blk + r) * 4;
                                let quad = [w1[base], w1[base + 1], w1[base + 2], w1[base + 3]];
                                if quad[0].is_zero()
                                    && quad[1].is_zero()
                                    && quad[2].is_zero()
                                    && quad[3].is_zero()
                                {
                                    continue;
                                }
                                let bytes = pack_4_f2_162_to_s648_bytes(&quad);
                                ntt1.forward_bin_bytes(&bytes)
                            }
                            BinaryWitness::PackedS648(pk) => {
                                ntt1.forward_bin_bytes(&pk[j * r_s + rho_blk + r])
                            }
                        };
                        let t1 = &mut tmp1[r];
                        for i in 0..S648_N81 {
                            t1[i].mac_s16(cn1[i], w_n1[i]);
                        }
                    }
                }
                for r in 0..8 {
                    let rho = rho_blk + r;
                    let a1 = &mut acc1[rho];
                    for i in 0..S648_N81 {
                        let r1 = tmp1[r][i]
                            .mont_reduce_to_i16(ntt1.p_vec, ntt1.pinv_vec)
                            .barrett(ntt1.p_vec, ntt1.vbar_vec);
                        a1[i] = a1[i].add(r1).barrett(ntt1.p_vec, ntt1.vbar_vec);
                    }
                }
            }
        }
        acc1
    });

    par_map_range(r_s, |rho| {
        let mut tot1 = [I16x8::default(); S648_N81];
        for p1a in &partial_ntts {
            let s1 = &p1a[rho];
            for i in 0..S648_N81 {
                tot1[i] = tot1[i].add(s1[i]).barrett(ntt1.p_vec, ntt1.vbar_vec);
            }
        }
        let c1_poly = ntt1.inverse_i16(&tot1);
        let mut out = [0i64; S648_D];
        for idx in 0..S648_D {
            out[idx] = c1_poly[idx] as i64;
        }
        out
    })
}

/// Exact 2-prime CRT fallback fold (`17497 * 19441 = 340.16M`) for pathological adversarial witnesses
/// where `|w_1[c]|` exceeds `17497 / 2 = 8748`.
pub fn fold_w1_streaming_2prime_exact(
    rns: &S648RnsNtt,
    r_s: usize,
    m_s: usize,
    witness: BinaryWitness<'_>,
    cs: &[Challenge162Signed],
) -> Vec<[i64; S648_D]> {
    let ntt0 = &rns.primes[1]; // 17497
    let ntt1 = &rns.primes[2]; // 19441
    let c_ntt0: Vec<[I16x8; S648_N81]> = cs
        .iter()
        .map(|c| ntt0.forward_i16_mont_scaled(&c.to_s648_i16()))
        .collect();
    let c_ntt1: Vec<[I16x8; S648_N81]> = cs
        .iter()
        .map(|c| ntt1.forward_i16_mont_scaled(&c.to_s648_i16()))
        .collect();

    let p0_i = S648_PRIMES[1] as i64;
    let p1_i = S648_PRIMES[2] as i64;
    let inv_p0_mod_p1 = pow_mod_u64((p0_i % p1_i) as u64, (p1_i - 2) as u64, p1_i as u64) as i64;
    let prod01 = p0_i * p1_i;

    let n_workers = num_threads().min(m_s / 8).max(1);
    let cols_per_worker = (m_s.div_ceil(n_workers) + 7) & !7;
    let actual_workers = m_s.div_ceil(cols_per_worker);
    let partial_ntts: Vec<_> =
        par_map_range(actual_workers, |wi| {
            let j_begin = wi * cols_per_worker;
            let j_end = (j_begin + cols_per_worker).min(m_s);
            let mut acc0 = vec![[I16x8::default(); S648_N81]; r_s];
            let mut acc1 = vec![[I16x8::default(); S648_N81]; r_s];
            for j_blk in (j_begin..j_end).step_by(8) {
                let n_c = (j_end - j_blk).min(8);
                for rho_blk in (0..r_s).step_by(8) {
                    let mut tmp0 = [[I32x8::zero(); S648_N81]; 8];
                    let mut tmp1 = [[I32x8::zero(); S648_N81]; 8];
                    for o in 0..n_c {
                        let j = j_blk + o;
                        let cn0 = &c_ntt0[j];
                        let cn1 = &c_ntt1[j];
                        for r in 0..8 {
                            let bytes = match witness {
                                BinaryWitness::F2Slice(w1) => {
                                    let base = j * (r_s * 4) + (rho_blk + r) * 4;
                                    let quad =
                                        [w1[base], w1[base + 1], w1[base + 2], w1[base + 3]];
                                    pack_4_f2_162_to_s648_bytes(&quad)
                                }
                                BinaryWitness::PackedS648(pk) => pk[j * r_s + rho_blk + r],
                            };
                            let w_n0 = ntt0.forward_bin_bytes(&bytes);
                            let w_n1 = ntt1.forward_bin_bytes(&bytes);
                            for i in 0..S648_N81 {
                                tmp0[r][i].mac_s16(cn0[i], w_n0[i]);
                                tmp1[r][i].mac_s16(cn1[i], w_n1[i]);
                            }
                        }
                    }
                    for r in 0..8 {
                        let rho = rho_blk + r;
                        for i in 0..S648_N81 {
                            let r0 = tmp0[r][i]
                                .mont_reduce_to_i16(ntt0.p_vec, ntt0.pinv_vec)
                                .barrett(ntt0.p_vec, ntt0.vbar_vec);
                            let r1 = tmp1[r][i]
                                .mont_reduce_to_i16(ntt1.p_vec, ntt1.pinv_vec)
                                .barrett(ntt1.p_vec, ntt1.vbar_vec);
                            acc0[rho][i] = acc0[rho][i].add(r0).barrett(ntt0.p_vec, ntt0.vbar_vec);
                            acc1[rho][i] = acc1[rho][i].add(r1).barrett(ntt1.p_vec, ntt1.vbar_vec);
                        }
                    }
                }
            }
            (acc0, acc1)
        });

    par_map_range(r_s, |rho| {
        let mut tot0 = [I16x8::default(); S648_N81];
        let mut tot1 = [I16x8::default(); S648_N81];
        for (p0a, p1a) in &partial_ntts {
            for i in 0..S648_N81 {
                tot0[i] = tot0[i].add(p0a[rho][i]).barrett(ntt0.p_vec, ntt0.vbar_vec);
                tot1[i] = tot1[i].add(p1a[rho][i]).barrett(ntt1.p_vec, ntt1.vbar_vec);
            }
        }
        let c0_poly = ntt0.inverse_i16(&tot0);
        let c1_poly = ntt1.inverse_i16(&tot1);
        let mut out = [0i64; S648_D];
        for idx in 0..S648_D {
            let r0 = (c0_poly[idx] as i64).rem_euclid(p0_i);
            let r1 = (c1_poly[idx] as i64).rem_euclid(p1_i);
            let diff = (r1 - r0).rem_euclid(p1_i);
            let t = (diff * inv_p0_mod_p1).rem_euclid(p1_i);
            let mut val = r0 + p0_i * t;
            if val > prod01 / 2 {
                val -= prod01;
            }
            out[idx] = val;
        }
        out
    })
}
