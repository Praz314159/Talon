//! Arbitrary-width flat unstructured Ajtai matrix (`Q32TruncatedTreeAjtai`) over
//! $R_{64} = \Z_{q_{32}}[X]/(X^{64} + 1)$ and SHAKE256 leaf commitment digests.

use std::sync::Arc;

use talon_math::config::{num_threads, par_map_range};
use talon_math::ring::r64_q32::{PartialNtt64Q32, Q32_P, Q32Ext8, SlotAcc64Q32, q32_from_i64};
use talon_math::ring::r64_q36::{R64_D, R64_SLOTS};
use talon_math::transcript::Shake256;

use crate::tail::Q32SisNode;

type Q32AjtaiRow = (Vec<[u32; R64_D]>, Vec<Q32Ext8>);

/// Arbitrary-width flat unstructured Module-SIS commitment matrix over
/// $R_{64} = \Z_{q_{32}}[X]/(X^{64} + 1)$ (pure flat $\mathsf{MSIS}$, zero Tree-vSIS levels).
#[derive(Clone)]
pub struct Q32TruncatedTreeAjtai {
    pub ntt: Arc<PartialNtt64Q32>,
    pub kappa: usize,
    pub n_polys: usize,
    /// Flat matrix `kappa * n_polys` in 8-slot NTT domain (row-major).
    pub a_ntt: Vec<[u32; R64_D]>,
    /// Flat matrix `kappa * 8 * n_polys` in $\K_0$ CRT domain in contiguous SoA layout
    /// `((row * R64_SLOTS + s) * n_polys) + j` (eliminates 256B AoS striding in verifier!).
    pub a_k0_soa: Vec<Q32Ext8>,
}

/// Domain-separated SHAKE256 digest binding a sequence of `Q32SisNode` leaf chunk commitments (ROM).
pub fn hash_q32_nodes(label: &[u8], nodes: &[Q32SisNode]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_Q32_NODES_V1:");
    sh.absorb(&(label.len() as u64).to_le_bytes());
    sh.absorb(label);
    sh.absorb(&(nodes.len() as u64).to_le_bytes());
    for node in nodes {
        sh.absorb(&(node.kappa() as u64).to_le_bytes());
        for poly in &node.polys {
            for &c in poly {
                sh.absorb(&c.to_le_bytes());
            }
        }
    }
    let mut out = [0u8; 32];
    sh.squeeze(&mut out);
    out
}

/// Domain-separated SHAKE256 digest binding a sequence of base-ring $R_{64, q_{32}}$ evaluation polynomials (ROM).
pub fn hash_r64_polys(label: &[u8], polys: &[[u32; R64_D]]) -> [u8; 32] {
    let mut sh = Shake256::new();
    sh.absorb(b"KESTREL_R64_POLYS_V1:");
    sh.absorb(&(label.len() as u64).to_le_bytes());
    sh.absorb(label);
    sh.absorb(&(polys.len() as u64).to_le_bytes());
    for poly in polys {
        for &c in poly {
            sh.absorb(&c.to_le_bytes());
        }
    }
    let mut out = [0u8; 32];
    sh.squeeze(&mut out);
    out
}

impl Q32TruncatedTreeAjtai {
    #[inline]
    fn gen_row_scalar(
        ntt: &PartialNtt64Q32,
        seed: &[u8; 32],
        domain_id: u64,
        k: usize,
        n_polys: usize,
    ) -> Q32AjtaiRow {
        let mut xof = Shake256::new();
        xof.absorb(b"KESTREL_Q32_TRUNC_ROW_V1:");
        xof.absorb(seed);
        xof.absorb(&domain_id.to_le_bytes());
        xof.absorb(&(k as u64).to_le_bytes());
        let mut row_ntt = Vec::with_capacity(n_polys);
        let mut row_k0_soa = vec![Q32Ext8::ZERO; R64_SLOTS * n_polys];
        let mut buf = [0u8; R64_D * 4];
        for j in 0..n_polys {
            xof.squeeze(&mut buf);
            let mut p = [0u32; R64_D];
            for c in 0..R64_D {
                let mut v = u32::from_le_bytes([
                    buf[4 * c],
                    buf[4 * c + 1],
                    buf[4 * c + 2],
                    buf[4 * c + 3],
                ]);
                while v >= Q32_P {
                    v = xof.squeeze_u32();
                }
                p[c] = v;
            }
            ntt.forward(&mut p);
            let k0 = ntt.r64_ntt_to_k0_slots(&p);
            row_ntt.push(p);
            for s in 0..R64_SLOTS {
                row_k0_soa[s * n_polys + j] = k0[s];
            }
        }
        (row_ntt, row_k0_soa)
    }

    fn gen_row_group_x8(
        avx: talon_math::arch::avx512::Avx512Q64Token,
        ntt: &PartialNtt64Q32,
        seed: &[u8; 32],
        domain_id: u64,
        k_start: usize,
        count: usize,
        n_polys: usize,
    ) -> Vec<Q32AjtaiRow> {
        debug_assert!((1..=8).contains(&count));
        const PREFIX: &[u8; 25] = b"KESTREL_Q32_TRUNC_ROW_V1:";
        let dom_le = domain_id.to_le_bytes();
        let mut inputs = [[0u8; 73]; 8];
        for l in 0..8 {
            let row_k = k_start + l.min(count - 1);
            inputs[l][0..25].copy_from_slice(PREFIX);
            inputs[l][25..57].copy_from_slice(seed);
            inputs[l][57..65].copy_from_slice(&dom_le);
            inputs[l][65..73].copy_from_slice(&(row_k as u64).to_le_bytes());
        }
        let in_refs: [&[u8]; 8] = std::array::from_fn(|l| inputs[l].as_slice());
        let byte_len = n_polys * R64_D * 4;
        let mut raw_bufs: [Vec<u8>; 8] = std::array::from_fn(|_| vec![0u8; byte_len]);
        {
            let [b0, b1, b2, b3, b4, b5, b6, b7] = &mut raw_bufs;
            let mut out_refs: [&mut [u8]; 8] = [
                b0.as_mut_slice(),
                b1.as_mut_slice(),
                b2.as_mut_slice(),
                b3.as_mut_slice(),
                b4.as_mut_slice(),
                b5.as_mut_slice(),
                b6.as_mut_slice(),
                b7.as_mut_slice(),
            ];
            avx.shake256_x8_squeeze(in_refs, &mut out_refs);
        }
        let mut out = Vec::with_capacity(count);
        for l in 0..count {
            let bytes = &raw_bufs[l];
            let mut rejected = false;
            let mut row_ntt = Vec::with_capacity(n_polys);
            let mut row_k0_soa = vec![Q32Ext8::ZERO; R64_SLOTS * n_polys];
            for j in 0..n_polys {
                let mut p = [0u32; R64_D];
                let base = j * (R64_D * 4);
                for c in 0..R64_D {
                    let bo = base + 4 * c;
                    let v = u32::from_le_bytes([
                        bytes[bo],
                        bytes[bo + 1],
                        bytes[bo + 2],
                        bytes[bo + 3],
                    ]);
                    if v >= Q32_P {
                        rejected = true;
                        break;
                    }
                    p[c] = v;
                }
                if rejected {
                    break;
                }
                ntt.forward(&mut p);
                let k0 = ntt.r64_ntt_to_k0_slots(&p);
                row_ntt.push(p);
                for s in 0..R64_SLOTS {
                    row_k0_soa[s * n_polys + j] = k0[s];
                }
            }
            if rejected {
                // Rare (~0.8%) rejection sampling event: exact scalar fallback preserves bit-exactness.
                out.push(Self::gen_row_scalar(
                    ntt,
                    seed,
                    domain_id,
                    k_start + l,
                    n_polys,
                ));
            } else {
                out.push((row_ntt, row_k0_soa));
            }
        }
        out
    }

    /// Setup an arbitrary-width flat uniform unstructured Ajtai matrix sampled in parallel from 256-bit SHAKE256 XOF.
    pub fn setup(
        ntt: Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        domain_id: u64,
        kappa: usize,
        n_polys: usize,
    ) -> Self {
        let mut batch = Self::setup_batch(&ntt, seed, &[(domain_id, kappa, n_polys)]);
        batch.pop().unwrap()
    }

    /// Setup a batch of `(domain_id, kappa, n_polys)` flat Ajtai matrices in a single parallel pass
    /// (with bit-exact 8-way AVX-512 SHAKE256 XOF when available).
    pub fn setup_batch(
        ntt: &Arc<PartialNtt64Q32>,
        seed: &[u8; 32],
        specs: &[(u64, usize, usize)],
    ) -> Vec<Self> {
        for &(_, kappa, n_polys) in specs {
            assert!(n_polys >= 1 && kappa >= 1);
        }
        if let Some(avx) = talon_math::arch::avx512::Avx512Q64Token::try_new() {
            let mut tasks: Vec<(usize, u64, usize, usize, usize)> = Vec::new();
            for (mi, &(dom, kappa, np)) in specs.iter().enumerate() {
                let mut k = 0usize;
                while k < kappa {
                    let cnt = (kappa - k).min(8);
                    tasks.push((mi, dom, k, cnt, np));
                    k += cnt;
                }
            }
            let run_task = |ti: usize| {
                let (mi, dom, k, cnt, np) = tasks[ti];
                let rows = if cnt >= 2 {
                    Self::gen_row_group_x8(avx, ntt, seed, dom, k, cnt, np)
                } else {
                    vec![Self::gen_row_scalar(ntt, seed, dom, k, np)]
                };
                (mi, rows)
            };
            let groups: Vec<_> = if tasks.len() >= 2 && num_threads() > 1 {
                par_map_range(tasks.len(), run_task)
            } else {
                (0..tasks.len()).map(run_task).collect()
            };
            let mut mats: Vec<Q32AjtaiRow> = specs
                .iter()
                .map(|&(_, k, np)| {
                    (
                        Vec::with_capacity(k * np),
                        Vec::with_capacity(k * R64_SLOTS * np),
                    )
                })
                .collect();
            for (mi, rows) in groups {
                let (ref mut a_ntt, ref mut a_k0_soa) = mats[mi];
                for (mut rn, mut rk) in rows {
                    a_ntt.append(&mut rn);
                    a_k0_soa.append(&mut rk);
                }
            }
            return specs
                .iter()
                .zip(mats)
                .map(|(&(_, kappa, n_polys), (a_ntt, a_k0_soa))| Self {
                    ntt: Arc::clone(ntt),
                    kappa,
                    n_polys,
                    a_ntt,
                    a_k0_soa,
                })
                .collect();
        }

        let mut tasks: Vec<(usize, u64, usize, usize)> = Vec::new();
        for (mi, &(dom, kappa, np)) in specs.iter().enumerate() {
            for k in 0..kappa {
                tasks.push((mi, dom, k, np));
            }
        }
        let run_row = |ti: usize| {
            let (mi, dom, k, np) = tasks[ti];
            (mi, Self::gen_row_scalar(ntt, seed, dom, k, np))
        };
        let rows: Vec<_> = if tasks.len() >= 2 && num_threads() > 1 {
            par_map_range(tasks.len(), run_row)
        } else {
            (0..tasks.len()).map(run_row).collect()
        };
        let mut mats: Vec<Q32AjtaiRow> = specs
            .iter()
            .map(|&(_, k, np)| {
                (
                    Vec::with_capacity(k * np),
                    Vec::with_capacity(k * R64_SLOTS * np),
                )
            })
            .collect();
        for (mi, (mut rn, mut rk)) in rows {
            mats[mi].0.append(&mut rn);
            mats[mi].1.append(&mut rk);
        }
        specs
            .iter()
            .zip(mats)
            .map(|(&(_, kappa, n_polys), (a_ntt, a_k0_soa))| Self {
                ntt: Arc::clone(ntt),
                kappa,
                n_polys,
                a_ntt,
                a_k0_soa,
            })
            .collect()
    }

    /// Commit to `w` (up to `n_polys * 64` signed scalars; shorter slices are zero-padded).
    pub fn commit_i64(&self, w: &[i64]) -> Q32SisNode {
        let active_p = w.len().div_ceil(R64_D).min(self.n_polys);
        if active_p == 0 {
            return Q32SisNode::zero(self.kappa);
        }
        let w_ntt: Vec<[u32; R64_D]> = if active_p >= 64 && num_threads() > 1 {
            par_map_range(active_p, |j| {
                let mut poly = [0u32; R64_D];
                let lo = j * R64_D;
                let hi = (lo + R64_D).min(w.len());
                for t in lo..hi {
                    poly[t - lo] = q32_from_i64(w[t]);
                }
                self.ntt.forward(&mut poly);
                poly
            })
        } else {
            (0..active_p)
                .map(|j| {
                    let mut poly = [0u32; R64_D];
                    let lo = j * R64_D;
                    let hi = (lo + R64_D).min(w.len());
                    for t in lo..hi {
                        poly[t - lo] = q32_from_i64(w[t]);
                    }
                    self.ntt.forward(&mut poly);
                    poly
                })
                .collect()
        };

        let np = self.n_polys;
        let k = self.kappa;
        let ifma_tok = talon_math::arch::avx512::Avx512IfmaToken::try_new();
        let avx_tok = talon_math::arch::avx512::Avx512Q64Token::try_new();
        let commit_row = |row: usize| -> [u32; R64_D] {
            let base = row * np;
            let a_row = &self.a_ntt[base..base + active_p];
            let mut poly = if let Some(ifma) = ifma_tok {
                ifma.q32_slot_dot_row(a_row, &w_ntt, &self.ntt.slot_roots)
            } else if let Some(avx) = avx_tok.filter(|_| active_p <= 4_000_000) {
                avx.q32_slot_dot_row(a_row, &w_ntt, &self.ntt.slot_roots)
            } else {
                let mut acc = SlotAcc64Q32::default();
                for j in 0..active_p {
                    acc.mac(&a_row[j], &w_ntt[j]);
                }
                acc.finish(&self.ntt)
            };
            self.ntt.inverse(&mut poly);
            poly
        };
        let polys: Vec<[u32; R64_D]> = if k >= 4 && active_p >= 64 && num_threads() > 1 {
            par_map_range(k, commit_row)
        } else {
            (0..k).map(commit_row).collect()
        };
        Q32SisNode { polys }
    }

    /// Prover: expand `(alpha^T A)` in $\K_0^8$ domain (`n_polys` entries of `[Q32Ext8; 8]`).
    pub fn expand_transpose_k0(&self, alpha: &[[Q32Ext8; R64_SLOTS]]) -> Vec<[Q32Ext8; R64_SLOTS]> {
        debug_assert_eq!(alpha.len(), self.kappa);
        let k = self.kappa;
        let np = self.n_polys;
        let calc_col = |j: usize| -> [Q32Ext8; R64_SLOTS] {
            let mut out = [Q32Ext8::ZERO; R64_SLOTS];
            for row in 0..k {
                let rbase = row * R64_SLOTS * np;
                for s in 0..R64_SLOTS {
                    out[s] = out[s].add(alpha[row][s].mul(self.a_k0_soa[rbase + s * np + j]));
                }
            }
            out
        };
        if np >= 64 && num_threads() > 1 {
            par_map_range(np, calc_col)
        } else {
            (0..np).map(calc_col).collect()
        }
    }

    /// Verifier: evaluate `sum_{j=0}^{len-1} weights[j] * sum_{s=0}^7 eq_slot[s] * (alpha^T A)_{j, s}` in $\K_0$!
    pub fn eval_transpose_weights_k0(
        &self,
        alpha: &[[Q32Ext8; R64_SLOTS]],
        eq_slot: &[Q32Ext8; R64_SLOTS],
        weights: &[Q32Ext8],
    ) -> Q32Ext8 {
        debug_assert_eq!(alpha.len(), self.kappa);
        let len = weights.len().min(self.n_polys);
        if len == 0 {
            return Q32Ext8::ZERO;
        }
        let k = self.kappa;
        let np = self.n_polys;
        let ifma_tok = talon_math::arch::avx512::Avx512IfmaToken::try_new();
        let avx_tok = talon_math::arch::avx512::Avx512Q64Token::try_new();

        let eval_row = |row: usize| -> Q32Ext8 {
            let rbase = row * R64_SLOTS * np;
            let row_soa = &self.a_k0_soa[rbase..rbase + R64_SLOTS * np];
            let al_r = &alpha[row];
            if let Some(ifma) = ifma_tok {
                let dots = ifma.q32ext8_eval_row_slots_soa(&weights[..len], row_soa, np);
                let mut row_tot = Q32Ext8::ZERO;
                for s in 0..R64_SLOTS {
                    row_tot = row_tot.add(eq_slot[s].mul(al_r[s]).mul(dots[s]));
                }
                return row_tot;
            }
            if let Some(avx) = avx_tok.filter(|_| len <= 4_000_000) {
                let dots = avx.q32ext8_eval_row_slots_soa(&weights[..len], row_soa, np);
                let mut row_tot = Q32Ext8::ZERO;
                for s in 0..R64_SLOTS {
                    row_tot = row_tot.add(eq_slot[s].mul(al_r[s]).mul(dots[s]));
                }
                return row_tot;
            }
            let mut row_tot = Q32Ext8::ZERO;
            for s in 0..R64_SLOTS {
                let a_slot = &row_soa[s * np..s * np + len];
                let mut acc = [0u128; 15];
                for j in 0..len {
                    let w = weights[j];
                    let b = a_slot[j];
                    let b0 = b.c[0] as u64;
                    let b1 = b.c[1] as u64;
                    let b2 = b.c[2] as u64;
                    let b3 = b.c[3] as u64;
                    let b4 = b.c[4] as u64;
                    let b5 = b.c[5] as u64;
                    let b6 = b.c[6] as u64;
                    let b7 = b.c[7] as u64;
                    for i in 0..8 {
                        let ai = w.c[i] as u64;
                        acc[i] += (ai * b0) as u128;
                        acc[i + 1] += (ai * b1) as u128;
                        acc[i + 2] += (ai * b2) as u128;
                        acc[i + 3] += (ai * b3) as u128;
                        acc[i + 4] += (ai * b4) as u128;
                        acc[i + 5] += (ai * b5) as u128;
                        acc[i + 6] += (ai * b6) as u128;
                        acc[i + 7] += (ai * b7) as u128;
                    }
                }
                let dot = Q32Ext8::reduce_conv15(&acc);
                row_tot = row_tot.add(eq_slot[s].mul(al_r[s]).mul(dot));
            }
            row_tot
        };

        if k >= 4 && num_threads() > 1 {
            let parts = par_map_range(k, eval_row);
            let mut tot = Q32Ext8::ZERO;
            for p in parts {
                tot = tot.add(p);
            }
            tot
        } else {
            let mut tot = Q32Ext8::ZERO;
            for row in 0..k {
                tot = tot.add(eval_row(row));
            }
            tot
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_setup_batch_bit_exact_vs_scalar() {
        let ntt = Arc::new(PartialNtt64Q32::new());
        let seed = [0x5Cu8; 32];
        let specs = [
            (0xC28A_0000u64, 10usize, 17usize),
            (0xC28A_0001u64, 1usize, 9usize),
        ];
        let batch = Q32TruncatedTreeAjtai::setup_batch(&ntt, &seed, &specs);
        for (mat, &(dom, kappa, np)) in batch.iter().zip(&specs) {
            assert_eq!(mat.kappa, kappa);
            assert_eq!(mat.n_polys, np);
            for k in 0..kappa {
                let (exp_ntt, exp_k0_soa) =
                    Q32TruncatedTreeAjtai::gen_row_scalar(&ntt, &seed, dom, k, np);
                assert_eq!(&mat.a_ntt[k * np..(k + 1) * np], exp_ntt.as_slice());
                assert_eq!(
                    &mat.a_k0_soa[k * R64_SLOTS * np..(k + 1) * R64_SLOTS * np],
                    exp_k0_soa.as_slice()
                );
            }
        }
    }
}
