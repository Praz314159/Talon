//! Single-field MSB-first degree-3 unified Falcon-512 PIOP sumcheck over $\F_{q_{64}^2}$ (`Q64Ext`)
//! with zero-allocation deferred 2-level $\mathrm{Bin}_1^{(2)}$ Kronecker norm checking.

use talon_math::config::{num_threads, par_map_range, par_scope};
use talon_math::field::q64::{
    challenge_q64_ext, eval_eq_q64_lsb, q_from_i64, q_inv, Q64Ext, Q64ExtAcc, Q64_P,
};
use talon_math::projections::bin1::{Bin1Proj2Level, BIN1_OUT};
use talon_math::transcript::Transcript;

use crate::{FALCON_N, FALCON_Q};

/// One round of a degree-3 sumcheck over `Q64Ext`: sends `(g(0), g(2), g(3))` (`48` bytes).
#[derive(Clone, Debug)]
pub struct SumcheckRoundDeg3Q64 {
    pub g0: Q64Ext,
    pub g2: Q64Ext,
    pub g3: Q64Ext,
}

/// Complete MSB-first unified degree-3 sumcheck proof over `Q64Ext`.
#[derive(Clone, Debug)]
pub struct UnifiedSumcheckProofQ64 {
    pub rounds: Vec<SumcheckRoundDeg3Q64>,
    pub final_s1: Q64Ext,
    pub final_s2: Q64Ext,
    pub final_k: Q64Ext,
    pub final_e: Q64Ext,
}

impl UnifiedSumcheckProofQ64 {
    pub fn wire_bytes(&self) -> usize {
        (self.rounds.len() * 3 + 4) * Q64Ext::WIRE_BYTES
    }
}

/// Evaluate a degree-3 univariate polynomial `g` at `r` from `(g(0), g(1), g(2), g(3))`.
#[inline]
pub fn eval_deg3_from_0123(g0: Q64Ext, g1: Q64Ext, g2: Q64Ext, g3: Q64Ext, r: Q64Ext) -> Q64Ext {
    // Precomputed inverses of 2 and 6 mod Q64_P
    const INV2: u64 = Q64_P.div_ceil(2);
    let inv6 = q_inv(6);
    let r_m1 = r.sub(Q64Ext::ONE);
    let r_m2 = r.sub(Q64Ext::from_base(2));
    let r_m3 = r.sub(Q64Ext::from_base(3));

    // L0(r) = -(r-1)(r-2)(r-3)/6
    let l0 = r_m1.mul(r_m2).mul(r_m3).scale_base(inv6).neg();
    // L1(r) =  r(r-2)(r-3)/2
    let l1 = r.mul(r_m2).mul(r_m3).scale_base(INV2);
    // L2(r) = -r(r-1)(r-3)/2
    let l2 = r.mul(r_m1).mul(r_m3).scale_base(INV2).neg();
    // L3(r) =  r(r-1)(r-2)/6
    let l3 = r.mul(r_m1).mul(r_m2).scale_base(inv6);

    g0.mul(l0)
        .add(g1.mul(l1))
        .add(g2.mul(l2))
        .add(g3.mul(l3))
}

/// Absorb a small slice of `u64`s into the transcript as little-endian bytes.
#[inline]
pub(crate) fn absorb_u64s(tr: &mut Transcript, label: &[u8], vals: &[u64]) {
    let mut buf = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    tr.absorb_bytes(label, &buf);
}

/// Verify all rounds of a degree-3 sumcheck over `Q64Ext` (MSB-first challenge order!).
/// Returns `(challenges_msb, final_claim)`.
pub fn verify_deg3_rounds_q64(
    rounds: &[SumcheckRoundDeg3Q64],
    initial_claim: Q64Ext,
    tr: &mut Transcript,
    label: &[u8],
) -> (Vec<Q64Ext>, Q64Ext) {
    let mut claim = initial_claim;
    let mut ch = Vec::with_capacity(rounds.len());
    for rd in rounds {
        let g1 = claim.sub(rd.g0);
        absorb_u64s(
            tr,
            label,
            &[rd.g0.c0, rd.g0.c1, rd.g2.c0, rd.g2.c1, rd.g3.c0, rd.g3.c1],
        );
        let r = challenge_q64_ext(tr, label);
        claim = eval_deg3_from_0123(rd.g0, g1, rd.g2, rd.g3, r);
        ch.push(r);
    }
    (ch, claim)
}

/// Deferred 2-level $\mathrm{Bin}_1^{(2)} = J_2 (I_m \otimes J_1)$ state for MSB-first sumcheck
/// across the 4 quadrants `[S1 | S2 | K | E]` of length `4 * m_sig`.
///
/// While `cur_len > n_in` (i.e. multiple `n_in`-sized blocks per quadrant remain),
/// tracks only `m_blks_per_quad` block-level `256`-element vectors `(alpha_b, z_b)` (`< 2 MiB`!).
/// Once `cur_len == n_in` (1 block per quadrant remains), materializes `J_1^T alpha_q` (`4 * n_in`
/// elements = `8 MiB` at `N = 32K`) and folds densely for the remaining rounds!
struct DeferredBin1Q64 {
    n_in: usize,
    /// Per-quadrant block count (starts at `m_sig / n_in`, halves each round down to `1`).
    blks_per_quad: usize,
    /// Per-quadrant block weights `alpha[q][b * 256 + row]` (`Q64Ext`) while `blks_per_quad > 1`.
    alpha: [Vec<Q64Ext>; 4],
    /// Per-quadrant block projections `z[q][b * 256 + row]` (`Q64Ext`) while `blks_per_quad > 1`.
    z: [Vec<Q64Ext>; 4],
    /// Dense materialized `pt[q][0..cur_len]` once `blks_per_quad == 1` (or `m_sig <= n_in`).
    dense: Option<[Vec<Q64Ext>; 4]>,
}

impl DeferredBin1Q64 {
    fn new(
        proj: &Bin1Proj2Level,
        m_sig: usize,
        z_blocks: &[[i64; BIN1_OUT]],
        eta: &[Q64Ext; BIN1_OUT],
        gamma_bin1: Q64Ext,
    ) -> Self {
        let n_in = proj.n_in;
        let mut alpha_all = vec![Q64Ext::ZERO; proj.m_blks * BIN1_OUT];
        proj.p2
            .add_scaled_transpose_into_q64(&mut alpha_all, eta, gamma_bin1);

        if m_sig <= n_in {
            // Small witness (`m_sig <= n_in`): materialize directly per quadrant (<= 2 MiB total!)
            let mut full_pt = vec![Q64Ext::ZERO; 4 * m_sig];
            proj.add_scaled_transpose_into_q64(&mut full_pt, eta, gamma_bin1);
            let d0 = full_pt[0..m_sig].to_vec();
            let d1 = full_pt[m_sig..2 * m_sig].to_vec();
            let d2 = full_pt[2 * m_sig..3 * m_sig].to_vec();
            let d3 = full_pt[3 * m_sig..4 * m_sig].to_vec();
            return Self {
                n_in,
                blks_per_quad: 1,
                alpha: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                z: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
                dense: Some([d0, d1, d2, d3]),
            };
        }

        let blks_per_quad = m_sig / n_in;
        debug_assert_eq!(proj.m_blks, 4 * blks_per_quad);
        debug_assert_eq!(z_blocks.len(), 4 * blks_per_quad);

        let alpha: [Vec<Q64Ext>; 4] = std::array::from_fn(|q| {
            let lo = q * blks_per_quad * BIN1_OUT;
            let hi = (q + 1) * blks_per_quad * BIN1_OUT;
            alpha_all[lo..hi].to_vec()
        });

        let z: [Vec<Q64Ext>; 4] = std::array::from_fn(|q| {
            let mut v = Vec::with_capacity(blks_per_quad * BIN1_OUT);
            for b in 0..blks_per_quad {
                let zb = &z_blocks[q * blks_per_quad + b];
                for &val in zb {
                    v.push(Q64Ext::from_base(q_from_i64(val)));
                }
            }
            v
        });

        Self {
            n_in,
            blks_per_quad,
            alpha,
            z,
            dense: None,
        }
    }

    /// Degree-2 contribution `(g0, g2, g3)` from `sum_q <pt_q, w_q>` in the current MSB round
    /// while in deferred mode (`self.dense.is_none()`).
    fn deferred_round_evals(&self) -> (Q64Ext, Q64Ext, Q64Ext) {
        let half_b = self.blks_per_quad / 2;
        let stride = half_b * BIN1_OUT;
        let mut a0 = Q64ExtAcc::ZERO;
        let mut a2 = Q64ExtAcc::ZERO;
        let mut a3 = Q64ExtAcc::ZERO;
        for q in 0..4 {
            let al = &self.alpha[q];
            let zv = &self.z[q];
            for idx in 0..stride {
                let al0 = al[idx];
                let al1 = al[idx + stride];
                let z0 = zv[idx];
                let z1 = zv[idx + stride];
                let dal = al1.sub(al0);
                let dz = z1.sub(z0);
                let al2 = al1.add(dal);
                let z2 = z1.add(dz);
                let al3 = al2.add(dal);
                let z3 = z2.add(dz);
                a0.add_mul(al0, z0);
                a2.add_mul(al2, z2);
                a3.add_mul(al3, z3);
            }
        }
        (a0.finalize(), a2.finalize(), a3.finalize())
    }

    /// Fold deferred block state by challenge `r`; materialize `dense` if `blks_per_quad` hits `1`.
    fn fold_deferred(&mut self, r: Q64Ext, proj: &Bin1Proj2Level) {
        let half_b = self.blks_per_quad / 2;
        let stride = half_b * BIN1_OUT;
        for q in 0..4 {
            let mut new_a = vec![Q64Ext::ZERO; stride];
            let mut new_z = vec![Q64Ext::ZERO; stride];
            let old_a = &self.alpha[q];
            let old_z = &self.z[q];
            for idx in 0..stride {
                new_a[idx] = old_a[idx].add(r.mul(old_a[idx + stride].sub(old_a[idx])));
                new_z[idx] = old_z[idx].add(r.mul(old_z[idx + stride].sub(old_z[idx])));
            }
            self.alpha[q] = new_a;
            self.z[q] = new_z;
        }
        self.blks_per_quad = half_b;

        if self.blks_per_quad == 1 {
            // Materialize 4 blocks of length `n_in` in parallel (`4 * n_in` Q64Exts, ~2 ms!)
            let n_in = self.n_in;
            let dense_vecs: Vec<Vec<Q64Ext>> = par_map_range(4, |q| {
                let mut dst = vec![Q64Ext::ZERO; n_in];
                proj.p1
                    .add_scaled_transpose_into_q64_serial(&mut dst, &self.alpha[q], Q64Ext::ONE);
                dst
            });
            let mut it = dense_vecs.into_iter();
            self.dense = Some([
                it.next().unwrap(),
                it.next().unwrap(),
                it.next().unwrap(),
                it.next().unwrap(),
            ]);
            self.alpha = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            self.z = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        }
    }
}

/// Output of the single-field MSB-first unified Peregrine v5 sumcheck over `Q64Ext`.
pub struct UnifiedPiopOutput {
    pub proof: UnifiedSumcheckProofQ64,
    /// Challenges in LSB order (`r_coef[0..9] || r_sig[0..log_n]`) matching `W` indexing!
    pub r_lsb: Vec<Q64Ext>,
    /// Final `h_tilde(r_sig, r_coef)` value evaluated at `r_lsb`.
    pub v_htilde: Q64Ext,
    /// The 4 witness polynomials folded across all `log_n` signature variables (`512` elems each)
    /// — reused directly by Epoch mode's 9-round offload batching sumcheck!
    pub w_at_r_sig: [Vec<Q64Ext>; 4],
}

/// Prove the unified `log_n + 9`-round MSB-first degree-3 Falcon-512 PIOP sumcheck over `Q64Ext`.
///
/// Checks simultaneously:
/// 1. Norm: `sum_{i, j} eq_norm[i] * (S1[i,j]^2 + S2[i,j]^2 + E[i,j]^2)`
/// 2. Ring: `gamma_ring * sum_{i, j} eq_rsig[i] * (eq_rcoef[j]*S1[i,j] + h_tilde[i,j]*S2[i,j] - 12289*eq_rcoef[j]*K[i,j])`
/// 3. Bin1: `gamma_bin1 * <eta_bin1, Bin1Proj2Level([S1 | S2 | K | E])>`
#[allow(clippy::too_many_arguments)]
pub fn prove_unified_piop_q64(
    n_sigs: usize,
    s1_i64: &[i64],
    s2_i64: &[i64],
    k_i64: &[i64],
    e_i64: &[i64],
    h_tilde_in: Vec<Q64Ext>,
    mut eq_norm: Vec<Q64Ext>,
    mut eq_rsig: Vec<Q64Ext>,
    eq_rcoef: &[Q64Ext; FALCON_N],
    gamma_ring: Q64Ext,
    proj: &Bin1Proj2Level,
    z_blocks: &[[i64; BIN1_OUT]],
    eta_bin1: &[Q64Ext; BIN1_OUT],
    gamma_bin1: Q64Ext,
    tr: &mut Transcript,
    label: &[u8],
) -> UnifiedPiopOutput {
    let m_sig = n_sigs * FALCON_N;
    let log_n = n_sigs.trailing_zeros() as usize;
    let n_vars = log_n + 9;
    assert_eq!(s1_i64.len(), m_sig);
    assert_eq!(s2_i64.len(), m_sig);
    assert_eq!(k_i64.len(), m_sig);
    assert_eq!(e_i64.len(), m_sig);
    assert_eq!(h_tilde_in.len(), m_sig);
    assert_eq!(eq_norm.len(), n_sigs);
    assert_eq!(eq_rsig.len(), n_sigs);

    // Pre-scale `eq_rsig` by `gamma_ring` once so inner loops don't multiply by `gamma_ring`!
    for v in &mut eq_rsig {
        *v = v.mul(gamma_ring);
    }

    let mut bin1 = DeferredBin1Q64::new(proj, m_sig, z_blocks, eta_bin1, gamma_bin1);
    let mut rounds = Vec::with_capacity(n_vars);
    let mut ch_msb = Vec::with_capacity(n_vars);

    // =========================================================================
    // ROUND 0 (Special-cased over raw `i64` witnesses for 4x less DRAM traffic!)
    // =========================================================================
    let half_sigs = n_sigs / 2;
    let nt0 = num_threads().min(half_sigs).max(1);
    let sig_chunk = half_sigs.div_ceil(nt0);
    let mut partials = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt0];

    let eq_norm_ref = eq_norm.as_slice();
    let eq_rsig_ref = eq_rsig.as_slice();
    let ht_ref = h_tilde_in.as_slice();
    let dense_ref = bin1.dense.as_ref();

    par_scope(|s| {
        for (tid, slot) in partials.iter_mut().enumerate() {
            let s_start = tid * sig_chunk;
            let s_end = (s_start + sig_chunk).min(half_sigs);
            if s_start >= s_end {
                continue;
            }
            s.spawn(move || {
                let mut a0 = Q64ExtAcc::ZERO;
                let mut a2 = Q64ExtAcc::ZERO;
                let mut a3 = Q64ExtAcc::ZERO;
                for i in s_start..s_end {
                    let i2 = i + half_sigs;
                    let en0 = eq_norm_ref[i];
                    let en1 = eq_norm_ref[i2];
                    let den = en1.sub(en0);
                    let en2 = en1.add(den);
                    let en3 = en2.add(den);

                    let es0 = eq_rsig_ref[i];
                    let es1 = eq_rsig_ref[i2];
                    let des = es1.sub(es0);
                    let es2 = es1.add(des);
                    let es3 = es2.add(des);

                    let b0 = i * FALCON_N;
                    let b1 = i2 * FALCON_N;
                    let s1_0 = &s1_i64[b0..b0 + FALCON_N];
                    let s1_1 = &s1_i64[b1..b1 + FALCON_N];
                    let s2_0 = &s2_i64[b0..b0 + FALCON_N];
                    let s2_1 = &s2_i64[b1..b1 + FALCON_N];
                    let k_0 = &k_i64[b0..b0 + FALCON_N];
                    let k_1 = &k_i64[b1..b1 + FALCON_N];
                    let e_0 = &e_i64[b0..b0 + FALCON_N];
                    let e_1 = &e_i64[b1..b1 + FALCON_N];
                    let ht_0 = &ht_ref[b0..b0 + FALCON_N];
                    let ht_1 = &ht_ref[b1..b1 + FALCON_N];

                    // Pure integer norm sum across all 512 coeffs (+ 4 slack slots of `e`)!
                    let (mut n0, mut n2, mut n3, r0_fin, r2_fin, r3_fin) = {
                        #[cfg(target_arch = "x86_64")]
                        let avx = if talon_math::arch::avx512::has_avx512_q64() {
                            Some(unsafe {
                                talon_math::arch::avx512::x86::peregrine_round0_sig_eval_avx512(
                                    s1_0, s1_1, s2_0, s2_1, k_0, k_1, ht_0, ht_1, eq_rcoef,
                                    FALCON_Q,
                                )
                            })
                        } else {
                            None
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let avx: Option<(i128, i128, i128, Q64Ext, Q64Ext, Q64Ext)> = None;
                        if let Some(res) = avx {
                            res
                        } else {
                            let mut n0: i128 = 0;
                            let mut n2: i128 = 0;
                            let mut n3: i128 = 0;
                            let mut r0 = Q64ExtAcc::ZERO;
                            let mut r2 = Q64ExtAcc::ZERO;
                            let mut r3 = Q64ExtAcc::ZERO;

                            for j in 0..FALCON_N {
                                let u0 = s1_0[j];
                                let u1 = s1_1[j];
                                let du = u1 - u0;
                                let u2 = u1 + du;
                                let u3 = u2 + du;

                                let v0 = s2_0[j];
                                let v1 = s2_1[j];
                                let dv = v1 - v0;
                                let v2 = v1 + dv;
                                let v3 = v2 + dv;

                                n0 += (u0 * u0 + v0 * v0) as i128;
                                n2 += (u2 * u2 + v2 * v2) as i128;
                                n3 += (u3 * u3 + v3 * v3) as i128;

                                // `eq_rcoef[j] * (s1 - 12289 * k)`
                                let kv0 = k_0[j];
                                let kv1 = k_1[j];
                                let dkv = kv1 - kv0;
                                let kv2 = kv1 + dkv;
                                let kv3 = kv2 + dkv;

                                let lin0 = u0 - FALCON_Q * kv0;
                                let lin2 = u2 - FALCON_Q * kv2;
                                let lin3 = u3 - FALCON_Q * kv3;
                                let ec = eq_rcoef[j];
                                r0.add_scaled_i64(ec, lin0);
                                r2.add_scaled_i64(ec, lin2);
                                r3.add_scaled_i64(ec, lin3);

                                // `h_tilde[j] * s2[j]`
                                let h0 = ht_0[j];
                                let h1 = ht_1[j];
                                let dh = h1.sub(h0);
                                let h2 = h1.add(dh);
                                let h3 = h2.add(dh);
                                r0.add_scaled_i64(h0, v0);
                                r2.add_scaled_i64(h2, v2);
                                r3.add_scaled_i64(h3, v3);
                            }
                            (n0, n2, n3, r0.finalize(), r2.finalize(), r3.finalize())
                        }
                    };
                    // Only first 4 entries of `e` per signature are nonzero!
                    for c in 0..4 {
                        let ev0 = e_0[c];
                        let ev1 = e_1[c];
                        let dev = ev1 - ev0;
                        let ev2 = ev1 + dev;
                        let ev3 = ev2 + dev;
                        n0 += (ev0 * ev0) as i128;
                        n2 += (ev2 * ev2) as i128;
                        n3 += (ev3 * ev3) as i128;
                    }
                    a0.add_scaled_i64(en0, n0 as i64);
                    a2.add_scaled_i64(en2, n2 as i64);
                    a3.add_scaled_i64(en3, n3 as i64);
                    a0.add_mul(es0, r0_fin);
                    a2.add_mul(es2, r2_fin);
                    a3.add_mul(es3, r3_fin);

                    if let Some(d_arr) = dense_ref {
                        for (q_idx, w_pair) in [
                            (0usize, (s1_0, s1_1)),
                            (1, (s2_0, s2_1)),
                            (2, (k_0, k_1)),
                            (3, (e_0, e_1)),
                        ] {
                            let pt0 = &d_arr[q_idx][b0..b0 + FALCON_N];
                            let pt1 = &d_arr[q_idx][b1..b1 + FALCON_N];
                            let (w0, w1) = w_pair;
                            let lim = if q_idx == 3 { 4 } else { FALCON_N };
                            for j in 0..lim {
                                let p0 = pt0[j];
                                let p1 = pt1[j];
                                let dp = p1.sub(p0);
                                let p2 = p1.add(dp);
                                let p3 = p2.add(dp);
                                let x0 = w0[j];
                                let x1 = w1[j];
                                let dx = x1 - x0;
                                let x2 = x1 + dx;
                                let x3 = x2 + dx;
                                a0.add_scaled_i64(p0, x0);
                                a2.add_scaled_i64(p2, x2);
                                a3.add_scaled_i64(p3, x3);
                            }
                        }
                    }
                }
                *slot = (a0, a2, a3);
            });
        }
    });

    let mut t0 = Q64ExtAcc::ZERO;
    let mut t2 = Q64ExtAcc::ZERO;
    let mut t3 = Q64ExtAcc::ZERO;
    for (p0, p2, p3) in &partials {
        t0.add_assign(p0.finalize());
        t2.add_assign(p2.finalize());
        t3.add_assign(p3.finalize());
    }
    if bin1.dense.is_none() {
        let (b0, b2, b3) = bin1.deferred_round_evals();
        t0.add_assign(b0);
        t2.add_assign(b2);
        t3.add_assign(b3);
    }
    let g0 = t0.finalize();
    let g2 = t2.finalize();
    let g3 = t3.finalize();
    absorb_u64s(tr, label, &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
    let r0 = challenge_q64_ext(tr, label);
    rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
    ch_msb.push(r0);

    // Fold Round 0 -> `half_m` `Q64Ext` arrays in parallel (`a + r * (b - a)` = 1 scale_i64)!
    let fold_i64_to_q64 = |src: &[i64], r: Q64Ext| -> Vec<Q64Ext> {
        let half = src.len() / 2;
        let nt = num_threads().min(half / 4096 + 1).max(1);
        let ch = half.div_ceil(nt);
        let mut dst = vec![Q64Ext::ZERO; half];
        par_scope(|s| {
            for (tid, out_ch) in dst.chunks_mut(ch).enumerate() {
                let start = tid * ch;
                s.spawn(move || {
                    #[cfg(target_arch = "x86_64")]
                    if talon_math::arch::avx512::has_avx512_q64() && out_ch.len() >= 8 {
                        let cnt = out_ch.len();
                        unsafe {
                            talon_math::arch::avx512::x86::q64ext_msb_fold_i64_avx512(
                                &src[start..start + cnt],
                                &src[half + start..half + start + cnt],
                                out_ch,
                                r,
                            );
                        }
                        return;
                    }
                    for (loc, slot) in out_ch.iter_mut().enumerate() {
                        let idx = start + loc;
                        let a = src[idx];
                        let b = src[idx + half];
                        let d = b - a;
                        if d == 0 {
                            *slot = if a == 0 {
                                Q64Ext::ZERO
                            } else {
                                Q64Ext::from_base(q_from_i64(a))
                            };
                        } else {
                            let rd = r.scale_i64(d);
                            *slot = Q64Ext {
                                c0: talon_math::field::q64::q_add(q_from_i64(a), rd.c0),
                                c1: rd.c1,
                            };
                        }
                    }
                });
            }
        });
        dst
    };

    // Fold `e_i64` compactly (`half_sigs * 4` instead of `half_sigs * 512` — 128× smaller!)
    let mut ev_compact = vec![Q64Ext::ZERO; half_sigs * 4];
    for i in 0..half_sigs {
        let b0 = i * FALCON_N;
        let b1 = (i + half_sigs) * FALCON_N;
        for c in 0..4 {
            let a = e_i64[b0 + c];
            let b = e_i64[b1 + c];
            let d = b - a;
            let rd = r0.scale_i64(d);
            ev_compact[i * 4 + c] = Q64Ext {
                c0: talon_math::field::q64::q_add(q_from_i64(a), rd.c0),
                c1: rd.c1,
            };
        }
    }

    // In-place parallel MSB-half fold (`buf[0..half] <- buf[0..half] + r * (buf[half..] - buf[0..half])`,
    // then `buf.truncate(half)` — ZERO heap allocations or page faults across all rounds!).
    let fold_q64_in_place = |buf: &mut Vec<Q64Ext>, r: Q64Ext| {
        let half = buf.len() / 2;
        if half >= 8192 && num_threads() > 1 {
            let (lo, hi) = buf.split_at_mut(half);
            let nt = num_threads().min(half / 4096 + 1).max(1);
            let ch = half.div_ceil(nt);
            par_scope(|s| {
                for (lo_ch, hi_ch) in lo.chunks_mut(ch).zip(hi.chunks(ch)) {
                    s.spawn(move || {
                        #[cfg(target_arch = "x86_64")]
                        if talon_math::arch::avx512::has_avx512_q64() && lo_ch.len() >= 8 {
                            unsafe {
                                talon_math::arch::avx512::x86::q64ext_msb_fold_in_place_avx512(
                                    lo_ch, hi_ch, r,
                                );
                            }
                            return;
                        }
                        for (a, &b) in lo_ch.iter_mut().zip(hi_ch.iter()) {
                            let av = *a;
                            *a = av.add(r.mul(b.sub(av)));
                        }
                    });
                }
            });
        } else {
            let (lo, hi) = buf.split_at_mut(half);
            #[cfg(target_arch = "x86_64")]
            if talon_math::arch::avx512::has_avx512_q64() && half >= 8 {
                unsafe {
                    talon_math::arch::avx512::x86::q64ext_msb_fold_in_place_avx512(lo, hi, r);
                }
            } else {
                for (a, &b) in lo.iter_mut().zip(hi.iter()) {
                    let av = *a;
                    *a = av.add(r.mul(b.sub(av)));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for (a, &b) in lo.iter_mut().zip(hi.iter()) {
                let av = *a;
                *a = av.add(r.mul(b.sub(av)));
            }
        }
        buf.truncate(half);
    };

    let mut s1 = fold_i64_to_q64(s1_i64, r0);
    let mut s2 = fold_i64_to_q64(s2_i64, r0);
    let mut kv = fold_i64_to_q64(k_i64, r0);
    let mut ht = h_tilde_in;
    fold_q64_in_place(&mut ht, r0);
    fold_q64_in_place(&mut eq_norm, r0);
    fold_q64_in_place(&mut eq_rsig, r0);
    if bin1.dense.is_none() {
        bin1.fold_deferred(r0, proj);
    } else if let Some(d_arr) = bin1.dense.as_mut() {
        for q in 0..4 {
            fold_q64_in_place(&mut d_arr[q], r0);
        }
    }

    // =========================================================================
    // ROUNDS 1 .. log_n - 1 (Signature folding over `Q64Ext`, in-place!)
    // =========================================================================
    let mut cur_sigs = half_sigs;
    for _rd in 1..log_n {
        let hs = cur_sigs / 2;
        let nt = num_threads().min(hs).max(1);
        let sc = hs.div_ceil(nt);
        let mut parts = vec![(Q64ExtAcc::ZERO, Q64ExtAcc::ZERO, Q64ExtAcc::ZERO); nt];
        let s1_r = s1.as_slice();
        let s2_r = s2.as_slice();
        let kv_r = kv.as_slice();
        let ev_r = ev_compact.as_slice();
        let ht_r = ht.as_slice();
        let en_r = eq_norm.as_slice();
        let es_r = eq_rsig.as_slice();
        let d_opt = bin1.dense.as_ref();

        par_scope(|s| {
            for (tid, slot) in parts.iter_mut().enumerate() {
                let s_start = tid * sc;
                let s_end = (s_start + sc).min(hs);
                if s_start >= s_end {
                    continue;
                }
                s.spawn(move || {
                    let mut a0 = Q64ExtAcc::ZERO;
                    let mut a2 = Q64ExtAcc::ZERO;
                    let mut a3 = Q64ExtAcc::ZERO;
                    for i in s_start..s_end {
                        let i2 = i + hs;
                        let en0 = en_r[i];
                        let en1 = en_r[i2];
                        let den = en1.sub(en0);
                        let en2 = en1.add(den);
                        let en3 = en2.add(den);

                        let es0 = es_r[i];
                        let es1 = es_r[i2];
                        let des = es1.sub(es0);
                        let es2 = es1.add(des);
                        let es3 = es2.add(des);

                        let b0 = i * FALCON_N;
                        let b1 = i2 * FALCON_N;

                        let (n0_512, n2_512, n3_512, r0_fin, r2_fin, r3_fin) = {
                            #[cfg(target_arch = "x86_64")]
                            let avx = if talon_math::arch::avx512::has_avx512_q64() {
                                Some(unsafe {
                                    talon_math::arch::avx512::x86::peregrine_roundk_sig_eval_avx512(
                                        &s1_r[b0..b0 + FALCON_N],
                                        &s1_r[b1..b1 + FALCON_N],
                                        &s2_r[b0..b0 + FALCON_N],
                                        &s2_r[b1..b1 + FALCON_N],
                                        &kv_r[b0..b0 + FALCON_N],
                                        &kv_r[b1..b1 + FALCON_N],
                                        &ht_r[b0..b0 + FALCON_N],
                                        &ht_r[b1..b1 + FALCON_N],
                                        eq_rcoef,
                                        FALCON_Q as u64,
                                    )
                                })
                            } else {
                                None
                            };
                            #[cfg(not(target_arch = "x86_64"))]
                            let avx: Option<(Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext, Q64Ext)> =
                                None;
                            if let Some(res) = avx {
                                res
                            } else {
                                let mut n0 = Q64ExtAcc::ZERO;
                                let mut n2 = Q64ExtAcc::ZERO;
                                let mut n3 = Q64ExtAcc::ZERO;
                                let mut r0_acc = Q64ExtAcc::ZERO;
                                let mut r2_acc = Q64ExtAcc::ZERO;
                                let mut r3_acc = Q64ExtAcc::ZERO;

                                for j in 0..FALCON_N {
                                    let u0 = s1_r[b0 + j];
                                    let u1 = s1_r[b1 + j];
                                    let du = u1.sub(u0);
                                    let u2 = u1.add(du);
                                    let u3 = u2.add(du);

                                    let v0 = s2_r[b0 + j];
                                    let v1 = s2_r[b1 + j];
                                    let dv = v1.sub(v0);
                                    let v2 = v1.add(dv);
                                    let v3 = v2.add(dv);

                                    n0.add_mul(u0, u0);
                                    n0.add_mul(v0, v0);
                                    n2.add_mul(u2, u2);
                                    n2.add_mul(v2, v2);
                                    n3.add_mul(u3, u3);
                                    n3.add_mul(v3, v3);

                                    let k0 = kv_r[b0 + j];
                                    let k1 = kv_r[b1 + j];
                                    let dk = k1.sub(k0);
                                    let k2 = k1.add(dk);
                                    let k3 = k2.add(dk);

                                    let ec = eq_rcoef[j];
                                    let lin0 = u0.sub(k0.scale_base(FALCON_Q as u64));
                                    let lin2 = u2.sub(k2.scale_base(FALCON_Q as u64));
                                    let lin3 = u3.sub(k3.scale_base(FALCON_Q as u64));
                                    r0_acc.add_mul(ec, lin0);
                                    r2_acc.add_mul(ec, lin2);
                                    r3_acc.add_mul(ec, lin3);

                                    let h0 = ht_r[b0 + j];
                                    let h1 = ht_r[b1 + j];
                                    let dh = h1.sub(h0);
                                    let h2 = h1.add(dh);
                                    let h3 = h2.add(dh);
                                    r0_acc.add_mul(h0, v0);
                                    r2_acc.add_mul(h2, v2);
                                    r3_acc.add_mul(h3, v3);
                                }
                                (
                                    n0.finalize(),
                                    n2.finalize(),
                                    n3.finalize(),
                                    r0_acc.finalize(),
                                    r2_acc.finalize(),
                                    r3_acc.finalize(),
                                )
                            }
                        };
                        let mut n0 = Q64ExtAcc::ZERO;
                        let mut n2 = Q64ExtAcc::ZERO;
                        let mut n3 = Q64ExtAcc::ZERO;
                        n0.add_assign(n0_512);
                        n2.add_assign(n2_512);
                        n3.add_assign(n3_512);
                        let eb0 = i * 4;
                        let eb1 = i2 * 4;
                        for c in 0..4 {
                            let e0 = ev_r[eb0 + c];
                            let e1 = ev_r[eb1 + c];
                            let de = e1.sub(e0);
                            let e2 = e1.add(de);
                            let e3 = e2.add(de);
                            n0.add_mul(e0, e0);
                            n2.add_mul(e2, e2);
                            n3.add_mul(e3, e3);
                        }
                        a0.add_mul(en0, n0.finalize());
                        a2.add_mul(en2, n2.finalize());
                        a3.add_mul(en3, n3.finalize());
                        a0.add_mul(es0, r0_fin);
                        a2.add_mul(es2, r2_fin);
                        a3.add_mul(es3, r3_fin);

                        if let Some(d_arr) = d_opt {
                            for (q_idx, w_sl) in [(0usize, s1_r), (1, s2_r), (2, kv_r)] {
                                let pt = &d_arr[q_idx];
                                for j in 0..FALCON_N {
                                    let p0 = pt[b0 + j];
                                    let p1 = pt[b1 + j];
                                    let dp = p1.sub(p0);
                                    let p2 = p1.add(dp);
                                    let p3 = p2.add(dp);
                                    let x0 = w_sl[b0 + j];
                                    let x1 = w_sl[b1 + j];
                                    let dx = x1.sub(x0);
                                    let x2 = x1.add(dx);
                                    let x3 = x2.add(dx);
                                    a0.add_mul(p0, x0);
                                    a2.add_mul(p2, x2);
                                    a3.add_mul(p3, x3);
                                }
                            }
                            let pt_e = &d_arr[3];
                            for c in 0..4 {
                                let p0 = pt_e[b0 + c];
                                let p1 = pt_e[b1 + c];
                                let dp = p1.sub(p0);
                                let p2 = p1.add(dp);
                                let p3 = p2.add(dp);
                                let x0 = ev_r[eb0 + c];
                                let x1 = ev_r[eb1 + c];
                                let dx = x1.sub(x0);
                                let x2 = x1.add(dx);
                                let x3 = x2.add(dx);
                                a0.add_mul(p0, x0);
                                a2.add_mul(p2, x2);
                                a3.add_mul(p3, x3);
                            }
                        }
                    }
                    *slot = (a0, a2, a3);
                });
            }
        });

        let mut t0 = Q64ExtAcc::ZERO;
        let mut t2 = Q64ExtAcc::ZERO;
        let mut t3 = Q64ExtAcc::ZERO;
        for (p0, p2, p3) in &parts {
            t0.add_assign(p0.finalize());
            t2.add_assign(p2.finalize());
            t3.add_assign(p3.finalize());
        }
        if bin1.dense.is_none() {
            let (b0, b2, b3) = bin1.deferred_round_evals();
            t0.add_assign(b0);
            t2.add_assign(b2);
            t3.add_assign(b3);
        }
        let g0 = t0.finalize();
        let g2 = t2.finalize();
        let g3 = t3.finalize();
        absorb_u64s(tr, label, &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        fold_q64_in_place(&mut s1, r);
        fold_q64_in_place(&mut s2, r);
        fold_q64_in_place(&mut kv, r);
        fold_q64_in_place(&mut ev_compact, r);
        fold_q64_in_place(&mut ht, r);
        fold_q64_in_place(&mut eq_norm, r);
        fold_q64_in_place(&mut eq_rsig, r);
        if bin1.dense.is_none() {
            bin1.fold_deferred(r, proj);
        } else if let Some(d_arr) = bin1.dense.as_mut() {
            for q in 0..4 {
                fold_q64_in_place(&mut d_arr[q], r);
            }
        }
        cur_sigs = hs;
    }

    // Expand compact 4-element `ev_compact` to 512 elements (`ev[4..512] = 0`) right before the 9 coeff rounds!
    debug_assert_eq!(cur_sigs, 1);
    debug_assert_eq!(s1.len(), FALCON_N);
    debug_assert_eq!(ev_compact.len(), 4);
    let mut ev = vec![Q64Ext::ZERO; FALCON_N];
    ev[..4].copy_from_slice(&ev_compact);
    let w_at_r_sig = [s1.clone(), s2.clone(), kv.clone(), ev.clone()];

    // =========================================================================
    // LAST 9 ROUNDS (Coefficient folding: 512 -> 1, L1-resident, < 0.05 ms!)
    // =========================================================================
    let en_final = eq_norm[0];
    let es_final = eq_rsig[0];
    let mut ec_cur: Vec<Q64Ext> = eq_rcoef.to_vec();
    let mut pt_cur = bin1
        .dense
        .expect("DeferredBin1Q64 must have materialized dense tables before 512-elem rounds");

    let mut cur_len = FALCON_N;
    for _ in 0..9 {
        let half = cur_len / 2;
        let mut n0 = Q64ExtAcc::ZERO;
        let mut n2 = Q64ExtAcc::ZERO;
        let mut n3 = Q64ExtAcc::ZERO;
        let mut r0_acc = Q64ExtAcc::ZERO;
        let mut r2_acc = Q64ExtAcc::ZERO;
        let mut r3_acc = Q64ExtAcc::ZERO;
        let mut b0_acc = Q64ExtAcc::ZERO;
        let mut b2_acc = Q64ExtAcc::ZERO;
        let mut b3_acc = Q64ExtAcc::ZERO;

        for j in 0..half {
            let j2 = j + half;
            let u0 = s1[j];
            let u1 = s1[j2];
            let du = u1.sub(u0);
            let u2 = u1.add(du);
            let u3 = u2.add(du);

            let v0 = s2[j];
            let v1 = s2[j2];
            let dv = v1.sub(v0);
            let v2 = v1.add(dv);
            let v3 = v2.add(dv);

            let e0 = ev[j];
            let e1 = ev[j2];
            let de = e1.sub(e0);
            let e2 = e1.add(de);
            let e3 = e2.add(de);

            n0.add_mul(u0, u0);
            n0.add_mul(v0, v0);
            n0.add_mul(e0, e0);
            n2.add_mul(u2, u2);
            n2.add_mul(v2, v2);
            n2.add_mul(e2, e2);
            n3.add_mul(u3, u3);
            n3.add_mul(v3, v3);
            n3.add_mul(e3, e3);

            let k0 = kv[j];
            let k1 = kv[j2];
            let dk = k1.sub(k0);
            let k2 = k1.add(dk);
            let k3 = k2.add(dk);

            let c0 = ec_cur[j];
            let c1 = ec_cur[j2];
            let dc = c1.sub(c0);
            let c2 = c1.add(dc);
            let c3 = c2.add(dc);

            let lin0 = u0.sub(k0.scale_base(FALCON_Q as u64));
            let lin2 = u2.sub(k2.scale_base(FALCON_Q as u64));
            let lin3 = u3.sub(k3.scale_base(FALCON_Q as u64));
            r0_acc.add_mul(c0, lin0);
            r2_acc.add_mul(c2, lin2);
            r3_acc.add_mul(c3, lin3);

            let h0 = ht[j];
            let h1 = ht[j2];
            let dh = h1.sub(h0);
            let h2 = h1.add(dh);
            let h3 = h2.add(dh);
            r0_acc.add_mul(h0, v0);
            r2_acc.add_mul(h2, v2);
            r3_acc.add_mul(h3, v3);

            let w0s = [u0, v0, k0, e0];
            let w2s = [u2, v2, k2, e2];
            let w3s = [u3, v3, k3, e3];
            for q in 0..4 {
                let p0 = pt_cur[q][j];
                let p1 = pt_cur[q][j2];
                let dp = p1.sub(p0);
                let p2 = p1.add(dp);
                let p3 = p2.add(dp);
                b0_acc.add_mul(p0, w0s[q]);
                b2_acc.add_mul(p2, w2s[q]);
                b3_acc.add_mul(p3, w3s[q]);
            }
        }

        let g0 = en_final
            .mul(n0.finalize())
            .add(es_final.mul(r0_acc.finalize()))
            .add(b0_acc.finalize());
        let g2 = en_final
            .mul(n2.finalize())
            .add(es_final.mul(r2_acc.finalize()))
            .add(b2_acc.finalize());
        let g3 = en_final
            .mul(n3.finalize())
            .add(es_final.mul(r3_acc.finalize()))
            .add(b3_acc.finalize());

        absorb_u64s(tr, label, &[g0.c0, g0.c1, g2.c0, g2.c1, g3.c0, g3.c1]);
        let r = challenge_q64_ext(tr, label);
        rounds.push(SumcheckRoundDeg3Q64 { g0, g2, g3 });
        ch_msb.push(r);

        let fold_serial = |v: &[Q64Ext]| -> Vec<Q64Ext> {
            (0..half)
                .map(|j| v[j].add(r.mul(v[j + half].sub(v[j]))))
                .collect()
        };
        s1 = fold_serial(&s1);
        s2 = fold_serial(&s2);
        kv = fold_serial(&kv);
        ev = fold_serial(&ev);
        ht = fold_serial(&ht);
        ec_cur = fold_serial(&ec_cur);
        for q in 0..4 {
            pt_cur[q] = fold_serial(&pt_cur[q]);
        }
        cur_len = half;
    }

    let mut r_lsb = ch_msb;
    r_lsb.reverse();

    UnifiedPiopOutput {
        proof: UnifiedSumcheckProofQ64 {
            rounds,
            final_s1: s1[0],
            final_s2: s2[0],
            final_k: kv[0],
            final_e: ev[0],
        },
        r_lsb,
        v_htilde: ht[0],
        w_at_r_sig,
    }
}

/// Evaluate `eq(alpha, r)` for a bitmask-filtered vector: `sum_{i: active} eq(alpha, i) * eq(r, i)`
/// —Wait: for `eq_norm` / `eq_rsig` with arbitrary `bitmask`, we just evaluate `MLE(eq_masked, r_sig)`!
pub fn eval_masked_eq_q64(alpha: &[Q64Ext], bitmask: &[bool], r_sig_lsb: &[Q64Ext]) -> Q64Ext {
    if bitmask.iter().all(|&b| b) {
        return eval_eq_q64_lsb(alpha, r_sig_lsb);
    }
    let eq_a = talon_math::field::q64::build_eq_table_q64_lsb(alpha);
    let eq_r = talon_math::field::q64::build_eq_table_q64_lsb(r_sig_lsb);
    let mut acc = Q64ExtAcc::ZERO;
    for i in 0..bitmask.len() {
        if bitmask[i] {
            acc.add_mul(eq_a[i], eq_r[i]);
        }
    }
    acc.finalize()
}
