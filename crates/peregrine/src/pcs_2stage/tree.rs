#![allow(dead_code)]
//! `GlSisNode`, `GlTreeAjtai` (d=64), and `GlTreeAjtai32` (d=32) over Goldilocks.

use super::challenge::*;
use super::{
    KESTREL_D,
    KESTREL_KAPPA, KESTREL_LOG_D, KESTREL_N_SIS,
    NTT_128, NTT_256, NTT_64, TAIL_D, TAIL_KAPPA,
    TAIL_LEAF_POLYS_32, TAIL_LOG_D, TREE_LEAF_POLYS,
};
use talon_math::field::goldilocks::{
    build_eq_table_gl2_lsb, gl_add, gl_from_i64, gl_mul,
    gl_reduce_u128_hi_nc, gl_sub, Gl2, Gl2Acc, GlNttPlan, GOLDILOCKS_P,
};
use talon_math::transcript::{FastPrng, Transcript};


// =============================================================================
// Goldilocks-Only Module-SIS Node (`384 * 8 B = 3.00 KiB`!)
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlSisNode {
    pub v: Vec<u64>,
}

impl GlSisNode {
    pub fn zero() -> Self {
        Self {
            v: vec![0u64; KESTREL_N_SIS],
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        let mut acc = 0u64;
        for &x in &self.v {
            acc |= x;
        }
        acc == 0
    }

    pub fn add(&self, other: &Self) -> Self {
        Self {
            v: (0..KESTREL_N_SIS)
                .map(|i| gl_add(self.v[i], other.v[i]))
                .collect(),
        }
    }

    pub fn sub(&self, other: &Self) -> Self {
        Self {
            v: (0..KESTREL_N_SIS)
                .map(|i| gl_sub(self.v[i], other.v[i]))
                .collect(),
        }
    }

    pub fn absorb_into(&self, label: &[u8], tr: &mut Transcript) {
        let mut buf = Vec::with_capacity(KESTREL_N_SIS * 8);
        for &x in &self.v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        tr.absorb_bytes(label, &buf);
    }

    pub fn digest(&self, label: &[u8]) -> [u8; 32] {
        let mut tr = Transcript::new(label);
        self.absorb_into(b"root", &mut tr);
        tr.challenge_seed(b"digest")
    }

    pub fn dot_alpha_64(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Gl2 {
        let mut acc = Gl2Acc::ZERO;
        for kap in 0..KESTREL_KAPPA {
            for j in 0..KESTREL_D {
                let sv = self.v[kap * KESTREL_D + j];
                if sv != 0 {
                    acc.add_assign(alpha[kap][j].scale_base(sv));
                }
            }
        }
        acc.finalize()
    }

    pub fn dot_alpha_32(&self, alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA]) -> Gl2 {
        let mut acc = Gl2Acc::ZERO;
        for kap in 0..TAIL_KAPPA {
            for j in 0..TAIL_D {
                let sv = self.v[kap * TAIL_D + j];
                if sv != 0 {
                    acc.add_assign(alpha[kap][j].scale_base(sv));
                }
            }
        }
        acc.finalize()
    }

    pub const fn wire_bytes() -> usize {
        KESTREL_N_SIS * 8 // 384 * 8 = 3,072 bytes = 3.00 KiB!
    }
}

pub(crate) fn sample_alpha_64(tr: &mut Transcript, label: &[u8]) -> [[Gl2; KESTREL_D]; KESTREL_KAPPA] {
    let flat = tr.challenge_gl2_vec(label, KESTREL_N_SIS);
    let mut out = [[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA];
    for kap in 0..KESTREL_KAPPA {
        out[kap].copy_from_slice(&flat[kap * KESTREL_D..(kap + 1) * KESTREL_D]);
    }
    out
}

pub(crate) fn sample_alpha_32(tr: &mut Transcript, label: &[u8]) -> [[Gl2; TAIL_D]; TAIL_KAPPA] {
    let flat = tr.challenge_gl2_vec(label, KESTREL_N_SIS);
    let mut out = [[Gl2::ZERO; TAIL_D]; TAIL_KAPPA];
    for kap in 0..TAIL_KAPPA {
        out[kap].copy_from_slice(&flat[kap * TAIL_D..(kap + 1) * TAIL_D]);
    }
    out
}

// =============================================================================
// Goldilocks-Only Tree-Ajtai (`GlTreeAjtai` for `d = 64`, `GlTreeAjtai32` for `d = 32`)
// =============================================================================

pub struct GlTreeAjtai {
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub n_levels: usize,
    pub ntt128: GlNttPlan,
    pub ntt256: GlNttPlan,
    pub a_leaf_128: Vec<u64>,
    pub a_leaf_rev256: Vec<u64>,
    pub m0_128: Vec<Vec<u64>>,
    pub m0_rev256: Vec<Vec<u64>>,
}

impl GlTreeAjtai {
    pub fn setup(seed: [u8; 32], domain: u64, n_polys: usize, leaf_polys: usize) -> Self {
        assert!(n_polys.is_power_of_two() && leaf_polys.is_power_of_two() && n_polys >= leaf_polys);
        let n_leaves = n_polys / leaf_polys;
        let n_levels = n_leaves.trailing_zeros() as usize;
        let ntt128 = GlNttPlan::new(NTT_128);
        let ntt256 = GlNttPlan::new(NTT_256);

        let sample_mats = |prng: &mut FastPrng, cnt: usize| -> (Vec<u64>, Vec<u64>) {
            let mut m128 = vec![0u64; cnt * NTT_128];
            let mut m256 = vec![0u64; cnt * NTT_256];
            let mut b128 = [0u64; NTT_128];
            let mut b256 = [0u64; NTT_256];
            for idx in 0..cnt {
                b128.fill(0);
                b256.fill(0);
                for j in 0..KESTREL_D {
                    let v = prng.next_u64() % GOLDILOCKS_P;
                    b128[j] = v;
                    b256[KESTREL_D - 1 - j] = v;
                }
                ntt128.forward(&mut b128);
                ntt256.forward(&mut b256);
                m128[idx * NTT_128..(idx + 1) * NTT_128].copy_from_slice(&b128);
                m256[idx * NTT_256..(idx + 1) * NTT_256].copy_from_slice(&b256);
            }
            (m128, m256)
        };

        let mut prng = FastPrng::from_seed(&seed, domain);
        let (a_leaf_128, a_leaf_rev256) = sample_mats(&mut prng, KESTREL_KAPPA * leaf_polys);
        let mut m0_128 = Vec::with_capacity(n_levels);
        let mut m0_rev256 = Vec::with_capacity(n_levels);
        for lvl in 0..n_levels {
            let mut lp = FastPrng::from_seed(&seed, domain.wrapping_add(0x1000 + lvl as u64));
            let (f128, r256) = sample_mats(&mut lp, KESTREL_KAPPA * KESTREL_KAPPA);
            m0_128.push(f128);
            m0_rev256.push(r256);
        }

        Self {
            n_polys,
            leaf_polys,
            n_levels,
            ntt128,
            ntt256,
            a_leaf_128,
            a_leaf_rev256,
            m0_128,
            m0_rev256,
        }
    }

    pub fn commit_leaf(&self, slice: &[i64]) -> GlSisNode {
        debug_assert_eq!(self.leaf_polys, TREE_LEAF_POLYS);
        let mut x_ntt = [[0u64; NTT_128]; TREE_LEAF_POLYS];
        let mut nz_cols = [0usize; TREE_LEAF_POLYS];
        let mut nz_cnt = 0usize;
        for col in 0..TREE_LEAF_POLYS {
            let base = col * KESTREL_D;
            let mut or_bits = 0i64;
            for j in 0..KESTREL_D {
                or_bits |= slice[base + j];
            }
            if or_bits == 0 {
                continue;
            }
            let buf = &mut x_ntt[col];
            for j in 0..KESTREL_D {
                buf[j] = gl_from_i64(slice[base + j]);
            }
            nz_cols[nz_cnt] = col;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut p = 0usize;
        while p + 1 < nz_cnt {
            let c0 = nz_cols[p];
            let c1 = nz_cols[p + 1];
            let (lo, hi) = x_ntt.split_at_mut(c1);
            self.ntt128.forward_zero_half_nc_x2(&mut lo[c0], &mut hi[0]);
            p += 2;
        }
        if p < nz_cnt {
            self.ntt128.forward_zero_half_nc(&mut x_ntt[nz_cols[p]]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_bufs = [[0u64; NTT_128]; KESTREL_KAPPA];
        #[cfg(target_arch = "x86_64")]
        let done_avx_mac = if talon_math::arch::avx512::has_avx512_q64() {
            for kap in 0..KESTREL_KAPPA {
                let row_base = kap * TREE_LEAF_POLYS;
                let acc_buf = &mut acc_bufs[kap];
                for idx in 0..nz_cnt {
                    let col = nz_cols[idx];
                    let a_off = (row_base + col) * NTT_128;
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(
                            acc_buf,
                            &self.a_leaf_128[a_off..a_off + NTT_128],
                            &x_ntt[col],
                        );
                    }
                }
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let done_avx_mac = false;
        if !done_avx_mac {
            for kap in 0..KESTREL_KAPPA {
                let row_base = kap * TREE_LEAF_POLYS;
                let acc_buf = &mut acc_bufs[kap];
                let mut s = 0usize;
                while s < NTT_128 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    let (mut l2, mut h2) = (0u128, 0u64);
                    let (mut l3, mut h3) = (0u128, 0u64);
                    for idx in 0..nz_cnt {
                        let col = nz_cols[idx];
                        let a_off = (row_base + col) * NTT_128 + s;
                        let x_row = &x_ntt[col];
                        unsafe {
                            let ap = self.a_leaf_128.as_ptr().add(a_off);
                            let xp = x_row.as_ptr().add(s);
                            let (sum, c) = l0.overflowing_add((*ap as u128) * (*xp as u128));
                            l0 = sum;
                            h0 += c as u64;
                            let (sum, c) = l1.overflowing_add((*ap.add(1) as u128) * (*xp.add(1) as u128));
                            l1 = sum;
                            h1 += c as u64;
                            let (sum, c) = l2.overflowing_add((*ap.add(2) as u128) * (*xp.add(2) as u128));
                            l2 = sum;
                            h2 += c as u64;
                            let (sum, c) = l3.overflowing_add((*ap.add(3) as u128) * (*xp.add(3) as u128));
                            l3 = sum;
                            h3 += c as u64;
                        }
                    }
                    acc_buf[s] = gl_reduce_u128_hi_nc(l0, h0);
                    acc_buf[s + 1] = gl_reduce_u128_hi_nc(l1, h1);
                    acc_buf[s + 2] = gl_reduce_u128_hi_nc(l2, h2);
                    acc_buf[s + 3] = gl_reduce_u128_hi_nc(l3, h3);
                    s += 4;
                }
            }
        }
        // 3 interleaved `inverse_x2` pairs for `KESTREL_KAPPA = 6`!
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = acc_bufs.split_at_mut(k0 + 1);
            self.ntt128.inverse_x2(&mut lo[k0], &mut hi[0]);
            reduce_mod_f64_gl(&mut lo[k0]);
            reduce_mod_f64_gl(&mut hi[0]);
            out[k0 * KESTREL_D..(k0 + 1) * KESTREL_D].copy_from_slice(&lo[k0][..KESTREL_D]);
            out[(k0 + 1) * KESTREL_D..(k0 + 2) * KESTREL_D].copy_from_slice(&hi[0][..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    /// Fast sparse leaf commit for `E` (`TREE_LEAF_POLYS = 16` polys = 2 Falcon signatures:
    /// ONLY `col = 0` (`e0[0..4]`) and `col = 8` (`e1[0..4]`) are nonzero — 8x fewer NTTs & MACs!).
    pub fn commit_leaf_sparse_e(&self, e8: &[i64]) -> GlSisNode {
        debug_assert_eq!(self.leaf_polys, TREE_LEAF_POLYS);
        debug_assert_eq!(e8.len(), 8);
        let mut x_ntt = [[0u64; NTT_128]; 2];
        let mut nz_cols = [0usize; 2];
        let mut nz_idx = [0usize; 2];
        let mut nz_cnt = 0usize;
        for (slot, col) in [(0usize, 0usize), (1usize, 8usize)] {
            let e4 = &e8[slot * 4..slot * 4 + 4];
            if (e4[0] | e4[1] | e4[2] | e4[3]) == 0 {
                continue;
            }
            let buf = &mut x_ntt[slot];
            for j in 0..4 {
                buf[j] = gl_from_i64(e4[j]);
            }
            self.ntt128.forward_zero_half_nc(buf);
            nz_cols[nz_cnt] = col;
            nz_idx[nz_cnt] = slot;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_128];
        let mut acc_hi = [0u64; NTT_128];
        let mut acc_buf = [0u64; NTT_128];
        for kap in 0..KESTREL_KAPPA {
            let row_base = kap * TREE_LEAF_POLYS;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for k in 0..nz_cnt {
                let col = nz_cols[k];
                let a_row = &self.a_leaf_128[(row_base + col) * NTT_128..(row_base + col + 1) * NTT_128];
                let x_row = &x_ntt[nz_idx[k]];
                for s in 0..NTT_128 {
                    let prod = (a_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_128 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt128.inverse(&mut acc_buf);
            reduce_mod_f64_gl(&mut acc_buf);
            out[kap * KESTREL_D..(kap + 1) * KESTREL_D].copy_from_slice(&acc_buf[..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn mul_m0(&self, node: &GlSisNode, lvl: usize) -> GlSisNode {
        if node.is_zero() {
            return GlSisNode::zero();
        }
        let m0 = &self.m0_128[lvl];
        let mut l_ntt = [[0u64; NTT_128]; KESTREL_KAPPA];
        for ki in 0..KESTREL_KAPPA {
            let src = ki * KESTREL_D;
            l_ntt[ki][..KESTREL_D].copy_from_slice(&node.v[src..src + KESTREL_D]);
        }
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = l_ntt.split_at_mut(k0 + 1);
            self.ntt128.forward_zero_half_nc_x2(&mut lo[k0], &mut hi[0]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_bufs = [[0u64; NTT_128]; KESTREL_KAPPA];
        for ko in 0..KESTREL_KAPPA {
            let row_base = ko * KESTREL_KAPPA;
            let acc_buf = &mut acc_bufs[ko];
            let mut s = 0usize;
            while s < NTT_128 {
                let (mut l0, mut h0) = (0u128, 0u64);
                let (mut l1, mut h1) = (0u128, 0u64);
                let (mut l2, mut h2) = (0u128, 0u64);
                let (mut l3, mut h3) = (0u128, 0u64);
                for ki in 0..KESTREL_KAPPA {
                    let m_off = (row_base + ki) * NTT_128 + s;
                    let x_row = &l_ntt[ki];
                    unsafe {
                        let mp = m0.as_ptr().add(m_off);
                        let xp = x_row.as_ptr().add(s);
                        let (sum, c) = l0.overflowing_add((*mp as u128) * (*xp as u128));
                        l0 = sum;
                        h0 += c as u64;
                        let (sum, c) = l1.overflowing_add((*mp.add(1) as u128) * (*xp.add(1) as u128));
                        l1 = sum;
                        h1 += c as u64;
                        let (sum, c) = l2.overflowing_add((*mp.add(2) as u128) * (*xp.add(2) as u128));
                        l2 = sum;
                        h2 += c as u64;
                        let (sum, c) = l3.overflowing_add((*mp.add(3) as u128) * (*xp.add(3) as u128));
                        l3 = sum;
                        h3 += c as u64;
                    }
                }
                acc_buf[s] = gl_reduce_u128_hi_nc(l0, h0);
                acc_buf[s + 1] = gl_reduce_u128_hi_nc(l1, h1);
                acc_buf[s + 2] = gl_reduce_u128_hi_nc(l2, h2);
                acc_buf[s + 3] = gl_reduce_u128_hi_nc(l3, h3);
                s += 4;
            }
        }
        for pair in 0..(KESTREL_KAPPA / 2) {
            let k0 = 2 * pair;
            let (lo, hi) = acc_bufs.split_at_mut(k0 + 1);
            self.ntt128.inverse_x2(&mut lo[k0], &mut hi[0]);
            reduce_mod_f64_gl(&mut lo[k0]);
            reduce_mod_f64_gl(&mut hi[0]);
            out[k0 * KESTREL_D..(k0 + 1) * KESTREL_D].copy_from_slice(&lo[k0][..KESTREL_D]);
            out[(k0 + 1) * KESTREL_D..(k0 + 2) * KESTREL_D].copy_from_slice(&hi[0][..KESTREL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn combine_binary(&self, left: &GlSisNode, right: &GlSisNode, lvl: usize) -> GlSisNode {
        if left.is_zero() {
            return right.clone();
        }
        let mut prod = self.mul_m0(left, lvl);
        if !right.is_zero() {
            for i in 0..KESTREL_N_SIS {
                prod.v[i] = gl_add(prod.v[i], right.v[i]);
            }
        }
        prod
    }

    /// Single-threaded stack-reduced tree commitment (ZERO nested thread spawning when called from parallel loops!).
    pub fn commit_seq(&self, x: &[i64]) -> GlSisNode {
        assert_eq!(x.len(), self.n_polys * KESTREL_D);
        let leaf_len = self.leaf_polys * KESTREL_D;
        let n_leaves = x.len() / leaf_len;
        let mut stack: Vec<(usize, GlSisNode)> = Vec::with_capacity(self.n_levels + 1);
        for idx in 0..n_leaves {
            let mut cur = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
            let mut cur_lvl = self.n_levels;
            while let Some(&(top_lvl, _)) = stack.last() {
                if top_lvl != cur_lvl {
                    break;
                }
                let (_, left) = stack.pop().unwrap();
                cur_lvl -= 1;
                cur = self.combine_binary(&left, &cur, cur_lvl);
            }
            stack.push((cur_lvl, cur));
        }
        debug_assert_eq!(stack.len(), 1);
        stack.pop().unwrap().1
    }

    /// Single-threaded sparse tree commitment for one column of `E` (`e_compact_col` has `n_leaves * 8` ints!).
    pub fn commit_seq_sparse_e(&self, e_compact_col: &[i64]) -> GlSisNode {
        let n_leaves = self.n_polys / self.leaf_polys;
        assert_eq!(e_compact_col.len(), n_leaves * 8);
        let mut stack: Vec<(usize, GlSisNode)> = Vec::with_capacity(self.n_levels + 1);
        for idx in 0..n_leaves {
            let mut cur = self.commit_leaf_sparse_e(&e_compact_col[idx * 8..(idx + 1) * 8]);
            let mut cur_lvl = self.n_levels;
            while let Some(&(top_lvl, _)) = stack.last() {
                if top_lvl != cur_lvl {
                    break;
                }
                let (_, left) = stack.pop().unwrap();
                cur_lvl -= 1;
                cur = self.combine_binary(&left, &cur, cur_lvl);
            }
            stack.push((cur_lvl, cur));
        }
        debug_assert_eq!(stack.len(), 1);
        stack.pop().unwrap().1
    }

    pub fn commit(&self, x: &[i64]) -> GlSisNode {
        assert_eq!(x.len(), self.n_polys * KESTREL_D);
        let leaf_len = self.leaf_polys * KESTREL_D;
        let n_leaves = x.len() / leaf_len;
        let mut nodes: Vec<GlSisNode> = if n_leaves >= 8 {
            let nt = talon_math::config::num_threads()
                .min(n_leaves / 2)
                .max(1);
            let ch = n_leaves.div_ceil(nt);
            let mut res = vec![GlSisNode::zero(); n_leaves];
            talon_math::config::par_scope(|s| {
                for (tid, dst) in res.chunks_mut(ch).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len();
                    s.spawn(move || {
                        for k in 0..cnt {
                            let idx = start + k;
                            dst[k] = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
                        }
                    });
                }
            });
            res
        } else {
            (0..n_leaves)
                .map(|idx| self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]))
                .collect()
        };

        let mut lvl = self.n_levels;
        while nodes.len() > 1 {
            lvl -= 1;
            let half = nodes.len() / 2;
            if half >= 8 {
                let nt = talon_math::config::num_threads()
                    .min(half / 2)
                    .max(1);
                let ch = half.div_ceil(nt);
                let mut next = vec![GlSisNode::zero(); half];
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len();
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[k] = self.combine_binary(&prev[2 * i], &prev[2 * i + 1], lvl);
                            }
                        });
                    }
                });
                nodes = next;
            } else {
                nodes = (0..half)
                    .map(|i| self.combine_binary(&nodes[2 * i], &nodes[2 * i + 1], lvl))
                    .collect();
            }
        }
        nodes.into_iter().next().unwrap()
    }

    fn mul_m0_transpose(
        &self,
        v: &[[Gl2; KESTREL_D]; KESTREL_KAPPA],
        lvl: usize,
    ) -> [[Gl2; KESTREL_D]; KESTREL_KAPPA] {
        let mut w0_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 128];
        for ko in 0..KESTREL_KAPPA {
            reduce_mod_f64_adjoint_gl2(&v[ko], &mut w_tmp);
            for i in 0..127 {
                w0_ntt[ko][i] = w_tmp[i].c0;
                w1_ntt[ko][i] = w_tmp[i].c1;
            }
            self.ntt256.forward_zero_half_nc_x2(&mut w0_ntt[ko], &mut w1_ntt[ko]);
        }
        let m_rev = &self.m0_rev256[lvl];
        let mut out = [[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA];
        let mut b0 = [0u64; NTT_256];
        let mut b1 = [0u64; NTT_256];
        for ki in 0..KESTREL_KAPPA {
            #[cfg(target_arch = "x86_64")]
            let done_avx_m0 = if talon_math::arch::avx512::has_avx512_q64() {
                b0.fill(0);
                b1.fill(0);
                for ko in 0..KESTREL_KAPPA {
                    let off = (ko * KESTREL_KAPPA + ki) * NTT_256;
                    let m_sl = &m_rev[off..off + NTT_256];
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b0, m_sl, &w0_ntt[ko]);
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b1, m_sl, &w1_ntt[ko]);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx_m0 = false;
            if !done_avx_m0 {
                for s in 0..NTT_256 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    for ko in 0..KESTREL_KAPPA {
                        let m_val = m_rev[(ko * KESTREL_KAPPA + ki) * NTT_256 + s] as u128;
                        let (s0, c0) = l0.overflowing_add(m_val * (w0_ntt[ko][s] as u128));
                        l0 = s0;
                        h0 += c0 as u64;
                        let (s1, c1) = l1.overflowing_add(m_val * (w1_ntt[ko][s] as u128));
                        l1 = s1;
                        h1 += c1 as u64;
                    }
                    b0[s] = gl_reduce_u128_hi_nc(l0, h0);
                    b1[s] = gl_reduce_u128_hi_nc(l1, h1);
                }
            }
            self.ntt256.inverse_x2(&mut b0, &mut b1);
            for j in 0..KESTREL_D {
                out[ki][j] = Gl2 {
                    c0: b0[KESTREL_D - 1 + j],
                    c1: b1[KESTREL_D - 1 + j],
                };
            }
        }
        out
    }

    fn mul_a_leaf_transpose(&self, v: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Vec<[Gl2; KESTREL_D]> {
        let mut w0_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_256]; KESTREL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 128];
        for kap in 0..KESTREL_KAPPA {
            reduce_mod_f64_adjoint_gl2(&v[kap], &mut w_tmp);
            for i in 0..127 {
                w0_ntt[kap][i] = w_tmp[i].c0;
                w1_ntt[kap][i] = w_tmp[i].c1;
            }
            self.ntt256.forward_zero_half_nc_x2(&mut w0_ntt[kap], &mut w1_ntt[kap]);
        }
        let mut out = vec![[Gl2::ZERO; KESTREL_D]; self.leaf_polys];
        let mut b0 = [0u64; NTT_256];
        let mut b1 = [0u64; NTT_256];
        for col in 0..self.leaf_polys {
            #[cfg(target_arch = "x86_64")]
            let done_avx_leaf = if talon_math::arch::avx512::has_avx512_q64() {
                b0.fill(0);
                b1.fill(0);
                for kap in 0..KESTREL_KAPPA {
                    let off = (kap * self.leaf_polys + col) * NTT_256;
                    let a_sl = &self.a_leaf_rev256[off..off + NTT_256];
                    unsafe {
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b0, a_sl, &w0_ntt[kap]);
                        talon_math::arch::avx512::x86::gl_mac_slice_avx512(&mut b1, a_sl, &w1_ntt[kap]);
                    }
                }
                true
            } else {
                false
            };
            #[cfg(not(target_arch = "x86_64"))]
            let done_avx_leaf = false;
            if !done_avx_leaf {
                for s in 0..NTT_256 {
                    let (mut l0, mut h0) = (0u128, 0u64);
                    let (mut l1, mut h1) = (0u128, 0u64);
                    for kap in 0..KESTREL_KAPPA {
                        let a_val = self.a_leaf_rev256[(kap * self.leaf_polys + col) * NTT_256 + s] as u128;
                        let (s0, c0) = l0.overflowing_add(a_val * (w0_ntt[kap][s] as u128));
                        l0 = s0;
                        h0 += c0 as u64;
                        let (s1, c1) = l1.overflowing_add(a_val * (w1_ntt[kap][s] as u128));
                        l1 = s1;
                        h1 += c1 as u64;
                    }
                    b0[s] = gl_reduce_u128_hi_nc(l0, h0);
                    b1[s] = gl_reduce_u128_hi_nc(l1, h1);
                }
            }
            self.ntt256.inverse_x2(&mut b0, &mut b1);
            for j in 0..KESTREL_D {
                out[col][j] = Gl2 {
                    c0: b0[KESTREL_D - 1 + j],
                    c1: b1[KESTREL_D - 1 + j],
                };
            }
        }
        out
    }

    pub fn expand_transpose(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA]) -> Vec<Gl2> {
        let mut nodes = vec![*alpha];
        for lvl in 0..self.n_levels {
            let mut next = vec![[[Gl2::ZERO; KESTREL_D]; KESTREL_KAPPA]; nodes.len() * 2];
            if nodes.len() >= 8 {
                let nt = talon_math::config::num_threads()
                    .min(nodes.len() / 2)
                    .max(1);
                let ch = nodes.len().div_ceil(nt);
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch * 2).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len() / 2;
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[2 * k] = self.mul_m0_transpose(&prev[i], lvl);
                                dst[2 * k + 1] = prev[i];
                            }
                        });
                    }
                });
            } else {
                for (i, n) in nodes.iter().enumerate() {
                    next[2 * i] = self.mul_m0_transpose(n, lvl);
                    next[2 * i + 1] = *n;
                }
            }
            nodes = next;
        }
        let leaf_len = self.leaf_polys * KESTREL_D;
        let mut out = vec![Gl2::ZERO; self.n_polys * KESTREL_D];
        if nodes.len() >= 8 {
            let nt = talon_math::config::num_threads()
                .min(nodes.len() / 2)
                .max(1);
            let ch = nodes.len().div_ceil(nt);
            let nodes_ref = &nodes;
            talon_math::config::par_scope(|s| {
                for (tid, dst) in out.chunks_mut(ch * leaf_len).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len() / leaf_len;
                    s.spawn(move || {
                        for k in 0..cnt {
                            let polys = self.mul_a_leaf_transpose(&nodes_ref[start + k]);
                            for (c, poly) in polys.iter().enumerate() {
                                let off = (k * self.leaf_polys + c) * KESTREL_D;
                                dst[off..off + KESTREL_D].copy_from_slice(poly);
                            }
                        }
                    });
                }
            });
        } else {
            for (i, n) in nodes.iter().enumerate() {
                let polys = self.mul_a_leaf_transpose(n);
                for (c, poly) in polys.iter().enumerate() {
                    let off = (i * self.leaf_polys + c) * KESTREL_D;
                    out[off..off + KESTREL_D].copy_from_slice(poly);
                }
            }
        }
        out
    }

    pub fn eval_transpose_at(&self, alpha: &[[Gl2; KESTREL_D]; KESTREL_KAPPA], r: &[Gl2]) -> Gl2 {
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        let total_vars = KESTREL_LOG_D + log_leaf + self.n_levels;
        assert_eq!(r.len(), total_vars);
        let mut v = *alpha;
        for lvl in 0..self.n_levels {
            let r_bit = r[total_vars - 1 - lvl];
            let one_m_r = Gl2::ONE.sub(r_bit);
            let v_left = self.mul_m0_transpose(&v, lvl);
            for kap in 0..KESTREL_KAPPA {
                for j in 0..KESTREL_D {
                    v[kap][j] = one_m_r.mul(v_left[kap][j]).add(r_bit.mul(v[kap][j]));
                }
            }
        }
        let leaf_polys = self.mul_a_leaf_transpose(&v);
        let eq_leaf = build_eq_table_gl2_lsb(&r[KESTREL_LOG_D..KESTREL_LOG_D + log_leaf]);
        let eq_inner = build_eq_table_gl2_lsb(&r[..KESTREL_LOG_D]);
        let mut acc = Gl2Acc::ZERO;
        for col in 0..self.leaf_polys {
            let ec = eq_leaf[col];
            for j in 0..KESTREL_D {
                acc.add_assign(ec.mul(eq_inner[j]).mul(leaf_polys[col][j]));
            }
        }
        acc.finalize()
    }
}

/// Degree-32 Goldilocks-only Tree-Ajtai (`g_32(Y) = Y^32 + Y^13 - Y^11 + Y + 1`, `TAIL_KAPPA = 12 -> 3.00 KiB/node`)!
/// Serves simultaneously as `a3` (from level `0`), `u_w2` (from level `1`), and `bt2` / `bz2` (from level `2`)
/// so `u_w3` is derived by the verifier for free and `tail` level `0` sends ZERO commitment node!
pub struct GlTreeAjtai32 {
    pub n_polys: usize,
    pub leaf_polys: usize,
    pub n_levels: usize,
    pub ntt64: GlNttPlan,
    pub ntt128: GlNttPlan,
    pub a_leaf_64: Vec<u64>,
    pub a_leaf_rev128: Vec<u64>,
    pub m0_64: Vec<Vec<u64>>,
    pub m0_rev128: Vec<Vec<u64>>,
}

impl GlTreeAjtai32 {
    pub fn setup(seed: [u8; 32], domain: u64, n_polys: usize, leaf_polys: usize) -> Self {
        assert!(n_polys.is_power_of_two() && leaf_polys.is_power_of_two() && n_polys >= leaf_polys);
        let n_leaves = n_polys / leaf_polys;
        let n_levels = n_leaves.trailing_zeros() as usize;
        assert!(n_levels >= 2, "GlTreeAjtai32 requires n_levels >= 2 for shared subtree u_w3 elimination");
        let ntt64 = GlNttPlan::new(NTT_64);
        let ntt128 = GlNttPlan::new(NTT_128);

        let sample_mats = |prng: &mut FastPrng, cnt: usize| -> (Vec<u64>, Vec<u64>) {
            let mut m64 = vec![0u64; cnt * NTT_64];
            let mut m128 = vec![0u64; cnt * NTT_128];
            let mut b64 = [0u64; NTT_64];
            let mut b128 = [0u64; NTT_128];
            for idx in 0..cnt {
                b64.fill(0);
                b128.fill(0);
                for j in 0..TAIL_D {
                    let v = prng.next_u64() % GOLDILOCKS_P;
                    b64[j] = v;
                    b128[TAIL_D - 1 - j] = v;
                }
                ntt64.forward(&mut b64);
                ntt128.forward(&mut b128);
                m64[idx * NTT_64..(idx + 1) * NTT_64].copy_from_slice(&b64);
                m128[idx * NTT_128..(idx + 1) * NTT_128].copy_from_slice(&b128);
            }
            (m64, m128)
        };

        let mut prng = FastPrng::from_seed(&seed, domain);
        let (a_leaf_64, a_leaf_rev128) = sample_mats(&mut prng, TAIL_KAPPA * leaf_polys);
        let mut m0_64 = Vec::with_capacity(n_levels);
        let mut m0_rev128 = Vec::with_capacity(n_levels);
        for lvl in 0..n_levels {
            let mut lp = FastPrng::from_seed(&seed, domain.wrapping_add(0x2000 + lvl as u64));
            let (f64, r128) = sample_mats(&mut lp, TAIL_KAPPA * TAIL_KAPPA);
            m0_64.push(f64);
            m0_rev128.push(r128);
        }

        Self {
            n_polys,
            leaf_polys,
            n_levels,
            ntt64,
            ntt128,
            a_leaf_64,
            a_leaf_rev128,
            m0_64,
            m0_rev128,
        }
    }

    pub fn commit_leaf(&self, slice: &[i64]) -> GlSisNode {
        debug_assert_eq!(slice.len(), self.leaf_polys * TAIL_D);
        debug_assert_eq!(self.leaf_polys, TAIL_LEAF_POLYS_32);
        let mut x_ntt = [[0u64; NTT_64]; TAIL_LEAF_POLYS_32];
        let mut nz_cols = [0usize; TAIL_LEAF_POLYS_32];
        let mut nz_cnt = 0usize;
        for col in 0..TAIL_LEAF_POLYS_32 {
            let base = col * TAIL_D;
            let mut or_bits = 0i64;
            for j in 0..TAIL_D {
                or_bits |= slice[base + j];
            }
            if or_bits == 0 {
                continue;
            }
            let buf = &mut x_ntt[col];
            for j in 0..TAIL_D {
                buf[j] = gl_from_i64(slice[base + j]);
            }
            self.ntt64.forward_zero_half_nc(buf);
            nz_cols[nz_cnt] = col;
            nz_cnt += 1;
        }
        if nz_cnt == 0 {
            return GlSisNode::zero();
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_64];
        let mut acc_hi = [0u64; NTT_64];
        let mut acc_buf = [0u64; NTT_64];
        for kap in 0..TAIL_KAPPA {
            let row_base = kap * TAIL_LEAF_POLYS_32;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for k in 0..nz_cnt {
                let col = nz_cols[k];
                let a_row = &self.a_leaf_64[(row_base + col) * NTT_64..(row_base + col + 1) * NTT_64];
                let x_row = &x_ntt[col];
                for s in 0..NTT_64 {
                    let prod = (a_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_64 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt64.inverse(&mut acc_buf);
            reduce_mod_g32_gl(&mut acc_buf);
            out[kap * TAIL_D..(kap + 1) * TAIL_D].copy_from_slice(&acc_buf[..TAIL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn mul_m0(&self, node: &GlSisNode, lvl: usize) -> GlSisNode {
        if node.is_zero() {
            return GlSisNode::zero();
        }
        let m0 = &self.m0_64[lvl];
        let mut l_ntt = [[0u64; NTT_64]; TAIL_KAPPA];
        for ki in 0..TAIL_KAPPA {
            let src = ki * TAIL_D;
            l_ntt[ki][..TAIL_D].copy_from_slice(&node.v[src..src + TAIL_D]);
            self.ntt64.forward_zero_half_nc(&mut l_ntt[ki]);
        }
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut acc_lo = [0u128; NTT_64];
        let mut acc_hi = [0u64; NTT_64];
        let mut acc_buf = [0u64; NTT_64];
        for ko in 0..TAIL_KAPPA {
            let row_base = ko * TAIL_KAPPA;
            acc_lo.fill(0);
            acc_hi.fill(0);
            for ki in 0..TAIL_KAPPA {
                let m_row = &m0[(row_base + ki) * NTT_64..(row_base + ki + 1) * NTT_64];
                let x_row = &l_ntt[ki];
                for s in 0..NTT_64 {
                    let prod = (m_row[s] as u128) * (x_row[s] as u128);
                    let (sum, carry) = acc_lo[s].overflowing_add(prod);
                    acc_lo[s] = sum;
                    acc_hi[s] += carry as u64;
                }
            }
            for s in 0..NTT_64 {
                acc_buf[s] = gl_reduce_u128_hi_nc(acc_lo[s], acc_hi[s]);
            }
            self.ntt64.inverse(&mut acc_buf);
            reduce_mod_g32_gl(&mut acc_buf);
            out[ko * TAIL_D..(ko + 1) * TAIL_D].copy_from_slice(&acc_buf[..TAIL_D]);
        }
        GlSisNode { v: out }
    }

    pub fn combine_binary(&self, left: &GlSisNode, right: &GlSisNode, lvl: usize) -> GlSisNode {
        if left.is_zero() {
            return right.clone();
        }
        let mut prod = self.mul_m0(left, lvl);
        if !right.is_zero() {
            for i in 0..KESTREL_N_SIS {
                prod.v[i] = gl_add(prod.v[i], right.v[i]);
            }
        }
        prod
    }

    pub fn reconstruct_right(&self, parent: &GlSisNode, left: &GlSisNode, lvl: usize) -> GlSisNode {
        let prod = self.mul_m0(left, lvl);
        parent.sub(&prod)
    }

    pub fn fold_nodes(&self, a: &GlSisNode, b: &GlSisNode, c: &GlRingChallenge32) -> GlSisNode {
        let mut out = vec![0u64; KESTREL_N_SIS];
        let mut buf = [0u64; NTT_64];
        for kap in 0..TAIL_KAPPA {
            let base = kap * TAIL_D;
            buf.fill(0);
            buf[..TAIL_D].copy_from_slice(&b.v[base..base + TAIL_D]);
            self.ntt64.forward(&mut buf);
            for s in 0..NTT_64 {
                buf[s] = gl_mul(buf[s], c.ntt1_64[s]);
            }
            self.ntt64.inverse(&mut buf);
            reduce_mod_g32_gl(&mut buf);
            for j in 0..TAIL_D {
                out[base + j] = gl_add(a.v[base + j], buf[j]);
            }
        }
        GlSisNode { v: out }
    }

    pub fn commit_subtree(&self, x: &[i64], start_lvl: usize) -> GlSisNode {
        let leaf_len = self.leaf_polys * TAIL_D;
        let n_leaves = x.len() / leaf_len;
        debug_assert!(n_leaves.is_power_of_two() && n_leaves >= 1);
        debug_assert_eq!(start_lvl + n_leaves.trailing_zeros() as usize, self.n_levels);
        let mut nodes: Vec<GlSisNode> = if n_leaves >= 4 {
            let nt = talon_math::config::num_threads()
                .min(n_leaves)
                .max(1);
            let ch = n_leaves.div_ceil(nt);
            let mut res = vec![GlSisNode::zero(); n_leaves];
            talon_math::config::par_scope(|s| {
                for (tid, dst) in res.chunks_mut(ch).enumerate() {
                    let start = tid * ch;
                    let cnt = dst.len();
                    s.spawn(move || {
                        for k in 0..cnt {
                            let idx = start + k;
                            dst[k] = self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]);
                        }
                    });
                }
            });
            res
        } else {
            (0..n_leaves)
                .map(|idx| self.commit_leaf(&x[idx * leaf_len..(idx + 1) * leaf_len]))
                .collect()
        };
        let mut lvl = self.n_levels;
        while nodes.len() > 1 {
            lvl -= 1;
            let half = nodes.len() / 2;
            if half >= 4 {
                let nt = talon_math::config::num_threads()
                    .min(half)
                    .max(1);
                let ch = half.div_ceil(nt);
                let mut next = vec![GlSisNode::zero(); half];
                let prev = &nodes;
                talon_math::config::par_scope(|s| {
                    for (tid, dst) in next.chunks_mut(ch).enumerate() {
                        let start = tid * ch;
                        let cnt = dst.len();
                        s.spawn(move || {
                            for k in 0..cnt {
                                let i = start + k;
                                dst[k] = self.combine_binary(&prev[2 * i], &prev[2 * i + 1], lvl);
                            }
                        });
                    }
                });
                nodes = next;
            } else {
                nodes = (0..half)
                    .map(|i| self.combine_binary(&nodes[2 * i], &nodes[2 * i + 1], lvl))
                    .collect();
            }
        }
        nodes.into_iter().next().unwrap()
    }

    fn mul_m0_transpose(
        &self,
        v: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        lvl: usize,
    ) -> [[Gl2; TAIL_D]; TAIL_KAPPA] {
        let mut w0_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 64];
        for ko in 0..TAIL_KAPPA {
            reduce_mod_g32_adjoint_gl2(&v[ko], &mut w_tmp);
            for i in 0..63 {
                w0_ntt[ko][i] = w_tmp[i].c0;
                w1_ntt[ko][i] = w_tmp[i].c1;
            }
            self.ntt128.forward(&mut w0_ntt[ko]);
            self.ntt128.forward(&mut w1_ntt[ko]);
        }
        let m_rev = &self.m0_rev128[lvl];
        let mut out = [[Gl2::ZERO; TAIL_D]; TAIL_KAPPA];
        let mut b0 = [0u64; NTT_128];
        let mut b1 = [0u64; NTT_128];
        for ki in 0..TAIL_KAPPA {
            for s in 0..NTT_128 {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                for ko in 0..TAIL_KAPPA {
                    let m_val = m_rev[(ko * TAIL_KAPPA + ki) * NTT_128 + s];
                    a0 = gl_add(a0, gl_mul(m_val, w0_ntt[ko][s]));
                    a1 = gl_add(a1, gl_mul(m_val, w1_ntt[ko][s]));
                }
                b0[s] = a0;
                b1[s] = a1;
            }
            self.ntt128.inverse(&mut b0);
            self.ntt128.inverse(&mut b1);
            for j in 0..TAIL_D {
                out[ki][j] = Gl2 {
                    c0: b0[TAIL_D - 1 + j],
                    c1: b1[TAIL_D - 1 + j],
                };
            }
        }
        out
    }

    fn mul_a_leaf_transpose(&self, v: &[[Gl2; TAIL_D]; TAIL_KAPPA]) -> Vec<[Gl2; TAIL_D]> {
        let mut w0_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w1_ntt = [[0u64; NTT_128]; TAIL_KAPPA];
        let mut w_tmp = [Gl2::ZERO; 64];
        for kap in 0..TAIL_KAPPA {
            reduce_mod_g32_adjoint_gl2(&v[kap], &mut w_tmp);
            for i in 0..63 {
                w0_ntt[kap][i] = w_tmp[i].c0;
                w1_ntt[kap][i] = w_tmp[i].c1;
            }
            self.ntt128.forward(&mut w0_ntt[kap]);
            self.ntt128.forward(&mut w1_ntt[kap]);
        }
        let mut out = vec![[Gl2::ZERO; TAIL_D]; self.leaf_polys];
        let mut b0 = [0u64; NTT_128];
        let mut b1 = [0u64; NTT_128];
        for col in 0..self.leaf_polys {
            for s in 0..NTT_128 {
                let mut a0 = 0u64;
                let mut a1 = 0u64;
                for kap in 0..TAIL_KAPPA {
                    let a_val = self.a_leaf_rev128[(kap * self.leaf_polys + col) * NTT_128 + s];
                    a0 = gl_add(a0, gl_mul(a_val, w0_ntt[kap][s]));
                    a1 = gl_add(a1, gl_mul(a_val, w1_ntt[kap][s]));
                }
                b0[s] = a0;
                b1[s] = a1;
            }
            self.ntt128.inverse(&mut b0);
            self.ntt128.inverse(&mut b1);
            for j in 0..TAIL_D {
                out[col][j] = Gl2 {
                    c0: b0[TAIL_D - 1 + j],
                    c1: b1[TAIL_D - 1 + j],
                };
            }
        }
        out
    }

    pub fn expand_transpose_from_lvl(
        &self,
        alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        start_lvl: usize,
    ) -> Vec<Gl2> {
        let mut nodes = vec![*alpha];
        for lvl in start_lvl..self.n_levels {
            let mut next = vec![[[Gl2::ZERO; TAIL_D]; TAIL_KAPPA]; nodes.len() * 2];
            for (i, n) in nodes.iter().enumerate() {
                next[2 * i] = self.mul_m0_transpose(n, lvl);
                next[2 * i + 1] = *n;
            }
            nodes = next;
        }
        let leaf_len = self.leaf_polys * TAIL_D;
        let mut out = vec![Gl2::ZERO; nodes.len() * leaf_len];
        for (i, n) in nodes.iter().enumerate() {
            let polys = self.mul_a_leaf_transpose(n);
            for (c, poly) in polys.iter().enumerate() {
                let off = (i * self.leaf_polys + c) * TAIL_D;
                out[off..off + TAIL_D].copy_from_slice(poly);
            }
        }
        out
    }

    pub fn eval_transpose_from_lvl(
        &self,
        alpha: &[[Gl2; TAIL_D]; TAIL_KAPPA],
        r: &[Gl2],
        start_lvl: usize,
    ) -> Gl2 {
        let log_leaf = self.leaf_polys.trailing_zeros() as usize;
        let rem_levels = self.n_levels - start_lvl;
        let total_vars = TAIL_LOG_D + log_leaf + rem_levels;
        assert_eq!(r.len(), total_vars);
        let mut v = *alpha;
        for step in 0..rem_levels {
            let lvl = start_lvl + step;
            let r_bit = r[total_vars - 1 - step];
            let one_m_r = Gl2::ONE.sub(r_bit);
            let v_left = self.mul_m0_transpose(&v, lvl);
            for kap in 0..TAIL_KAPPA {
                for j in 0..TAIL_D {
                    v[kap][j] = one_m_r.mul(v_left[kap][j]).add(r_bit.mul(v[kap][j]));
                }
            }
        }
        let leaf_polys = self.mul_a_leaf_transpose(&v);
        let eq_leaf = build_eq_table_gl2_lsb(&r[TAIL_LOG_D..TAIL_LOG_D + log_leaf]);
        let eq_inner = build_eq_table_gl2_lsb(&r[..TAIL_LOG_D]);
        let mut acc = Gl2Acc::ZERO;
        for col in 0..self.leaf_polys {
            let ec = eq_leaf[col];
            for j in 0..TAIL_D {
                acc.add_assign(ec.mul(eq_inner[j]).mul(leaf_polys[col][j]));
            }
        }
        acc.finalize()
    }
}

