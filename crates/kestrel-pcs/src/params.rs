//! Kestrel parameter profiles, stage layouts, tail modes, proof structures, and wire breakdowns.

use std::sync::Arc;

use talon_math::field::q64::{DualNegacyclicNtt128, Q64Ext, SumcheckProofDeg2Q64, R128_D};
use talon_math::projections::bin1::BIN1_2L_EXTRACTION_FACTOR;
use talon_math::projections::kane_nelson::{kn_y_wire_bytes, KnProjection, KN_2LEVEL_THRESHOLD};
use talon_math::wire::{golomb_rice_i64_bytes, packed_signed_bytes};

use crate::gadget::KR_ELL_G;
use crate::tail::compact32::{Compact32TailParams, Compact32TailProof};
use crate::tail::compact36::{CompactTailParams, CompactTailProof};
use crate::tail::core_svp_bits_generic;
use crate::tail::ultra::{UltraTailParams, UltraTailProof};
use crate::tree_ajtai::{Q64SisNode, Q64TreeAjtai};

/// Target leaf polynomial count for the 1-tier Tree-Ajtai tail.
pub const KR_TAIL_TARGET_LEAF_POLYS: usize = 64;

/// Security profile selecting the Module-SIS rank $\kappa \in \{4, 5, 6\}$ over $R_q = \Z_q\[Y\]/(Y^{128} + 1)$.
///
/// Exact BKZ Core-SVP security depends on the extracted norm $\beta_{\mathrm{ext}}$
/// (see [`KestrelParams::core_svp_bits`] and [`KestrelParams::recommended_profile`]):
/// - Under flat $d=1$ KN ($\log_2 \beta_{\mathrm{ext}} \approx 26.5$):
///   `Profile128` ($\kappa=4$) $\approx$ 129b cl / 117b PQ;
///   `Profile160` ($\kappa=5$) $\approx$ 177b cl / 160b PQ;
///   `Profile192` ($\kappa=6$) $\approx$ 226b cl / 205b PQ.
/// - Under 2-level composed KN (`Kn2Level`, $\log_2 \beta_{\mathrm{ext}} \approx 29.1\text{--}29.7$ at $M = 2^{24}\text{--}2^{28}$):
///   `Profile128` ($\kappa=4$) $\approx$ 93–98b cl / 84–89b PQ;
///   `Profile160` ($\kappa=5$) $\approx$ **128–135b cl / 116–123b PQ**;
///   `Profile192` ($\kappa=6$) $\approx$ **166–175b cl / 151–159b PQ**.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KestrelProfile {
    /// $\kappa = 4$ ($n_{\mathrm{SIS}} = 512$, `4.0 KiB`/node).
    Profile128,
    /// $\kappa = 5$ ($n_{\mathrm{SIS}} = 640$, `5.0 KiB`/node).
    Profile160,
    /// $\kappa = 6$ ($n_{\mathrm{SIS}} = 768$, `6.0 KiB`/node).
    Profile192,
}

impl KestrelProfile {
    #[inline]
    pub const fn kappa(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 => 5,
            Self::Profile192 => 6,
        }
    }

    #[inline]
    pub const fn kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 | Self::Profile192 => 8,
        }
    }

    #[inline]
    pub const fn log_kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 2,
            Self::Profile160 | Self::Profile192 => 3,
        }
    }

    #[inline]
    pub const fn node_bytes(self) -> usize {
        self.kappa() * R128_D * 8
    }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Profile128 => "Profile128 (k=4, n_SIS=512)",
            Self::Profile160 => "Profile160 (k=5, n_SIS=640)",
            Self::Profile192 => "Profile192 (k=6, n_SIS=768)",
        }
    }
}


// =============================================================================
// 4. Layout & Geometry of Each 2-Tier Kestrel Folding Stage
// =============================================================================

/// Block offset & power-of-2 size (in degree-128 polynomials) inside `W_{i+1}`.
#[derive(Clone, Copy, Debug)]
pub struct PolyBlock {
    pub offset: usize,
    pub size: usize, // power of 2
    pub log_size: usize,
}

/// Complete geometry of one 2-tier Kestrel folding stage `W_i -> W_{i+1}`.
///
/// For `kappa > 4`, `T_hat` is split into two exact power-of-2 blocks:
/// - `t_block` (`k = 0..4`: `m_i * 32` polys)
/// - `tb_block` (`k = 4..kappa`: `m_i * (kappa - 4).next_power_of_two() * 8` polys)
///   eliminating all `kappa_pad = 8` waste so `kappa = 5` and `kappa = 6` both fold all the way down to `1024` polys!
#[derive(Clone, Debug)]
pub struct KestrelStageLayout {
    pub in_polys: usize,
    pub r_i: usize,
    pub m_i: usize,
    pub ell_w: usize,
    pub ell_w_pad: usize,
    pub kappa: usize,
    pub kappa_a: usize,      // min(kappa, 4) = 4
    pub kappa_b: usize,      // kappa.saturating_sub(4) (0, 1, or 2)
    pub kappa_b_pad: usize,  // 0 if kappa_b == 0 else kappa_b.next_power_of_two() (1 or 2)
    pub w_block: PolyBlock,
    pub t_block: PolyBlock,
    pub tb_block: Option<PolyBlock>,
    pub z_block: PolyBlock,
    pub active_polys: usize,
    pub out_polys: usize,
    /// Enforced L2 norm bound `beta_{i+1}` on `W_{i+1}` (`||y_{i+1}||_2 <= 11 * beta_{i+1}`).
    pub beta_next: u128,
}

impl KestrelStageLayout {
    /// Choose optimal power-of-2 `(r_i, m_i)` minimizing `out_polys` (with ties broken by smaller `active_polys`).
    pub fn choose(in_polys: usize, profile: KestrelProfile, ell_w: usize) -> Self {
        assert!(in_polys.is_power_of_two() && in_polys >= 4);
        let kappa = profile.kappa();
        let kappa_a = kappa.min(4);
        let kappa_b = kappa.saturating_sub(4);
        let kappa_b_pad = if kappa_b == 0 { 0 } else { kappa_b.next_power_of_two() };
        let ell_w_pad = ell_w.next_power_of_two();
        let log_in = in_polys.trailing_zeros() as usize;

        let mut best: Option<(usize, usize, usize, usize)> = None;
        for log_m in 1..log_in {
            let m_i = 1usize << log_m;
            let r_i = in_polys / m_i;
            let w_sz = r_i * ell_w_pad;
            let ta_sz = m_i * kappa_a * KR_ELL_G;
            let tb_sz = m_i * kappa_b_pad * KR_ELL_G;
            let z_sz = m_i * 2 * KR_ELL_G;
            let active = w_sz + ta_sz + tb_sz + z_sz;
            let out = active.next_power_of_two();
            let better = match best {
                None => true,
                Some((b_out, b_act, _, _)) => out < b_out || (out == b_out && active < b_act),
            };
            if better {
                best = Some((out, active, r_i, m_i));
            }
        }
        let (out_polys, active_polys, r_i, m_i) = best.unwrap();
        let w_sz = r_i * ell_w_pad;
        let ta_sz = m_i * kappa_a * KR_ELL_G;
        let tb_sz = m_i * kappa_b_pad * KR_ELL_G;
        let z_sz = m_i * 2 * KR_ELL_G;

        // Sort the active power-of-2 block sizes descending so every block is naturally aligned with zero gaps!
        let mut order: Vec<(u8, usize)> = vec![(0, w_sz), (1, ta_sz), (2, z_sz)];
        if tb_sz > 0 {
            order.push((3, tb_sz));
        }
        order.sort_by_key(|b| std::cmp::Reverse(b.1));
        let mut cursor = 0usize;
        let mut w_block = PolyBlock { offset: 0, size: w_sz, log_size: w_sz.trailing_zeros() as usize };
        let mut t_block = PolyBlock { offset: 0, size: ta_sz, log_size: ta_sz.trailing_zeros() as usize };
        let mut z_block = PolyBlock { offset: 0, size: z_sz, log_size: z_sz.trailing_zeros() as usize };
        let mut tb_block = if tb_sz > 0 {
            Some(PolyBlock { offset: 0, size: tb_sz, log_size: tb_sz.trailing_zeros() as usize })
        } else {
            None
        };
        for (id, sz) in order {
            debug_assert_eq!(cursor % sz, 0);
            match id {
                0 => w_block.offset = cursor,
                1 => t_block.offset = cursor,
                2 => z_block.offset = cursor,
                3 => tb_block.as_mut().unwrap().offset = cursor,
                _ => unreachable!(),
            }
            cursor += sz;
        }
        debug_assert_eq!(cursor, active_polys);

        let active_scalars = (active_polys * R128_D) as f64;
        let beta_next = (active_scalars.sqrt() * 128.0).ceil() as u128;

        Self {
            in_polys,
            r_i,
            m_i,
            ell_w,
            ell_w_pad,
            kappa,
            kappa_a,
            kappa_b,
            kappa_b_pad,
            w_block,
            t_block,
            tb_block,
            z_block,
            active_polys,
            out_polys,
            beta_next,
        }
    }
}

/// Parameters for one 2-tier Kestrel stage (`A_i` for columns, `B_{i,a}` + optional `B_{i,b}` for `T_hat_i`).
#[derive(Clone)]
pub struct KestrelStageParams {
    pub layout: KestrelStageLayout,
    pub a_tree: Q64TreeAjtai,
    pub b_tree: Q64TreeAjtai,
    pub b_tree_b: Option<Q64TreeAjtai>,
}

/// Commitment matrix structure for $\Kestrel$ Ajtai layers.
///
/// - [`MatrixMode::FlatMsIs`] (default): flat uniform unstructured Ajtai matrices across every
///   outer $q_{64}$ stage (0-byte seed-streamed `FlatStreamKey`), `Fanned` tail, and `Tucked`
///   $q_{32}$ tail (with SHAKE256 ROM digests binding multi-chunk leaf nodes). Soundness reduces
///   strictly to **standard unstructured $\MSIS$** + ROM (SHAKE256).
/// - [`MatrixMode::TreeVsis`]: optional ablation using linear binary Tree-Ajtai
///   ($\bm h_{\mathrm{parent}} = \bm M_\ell \bm h_L + \bm h_R \bmod q$), reducing outer-matrix
///   verifier work to $O(\log N)$ under the structured Matrix-vSIS (Tree-$\MSIS$) assumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MatrixMode {
    #[default]
    FlatMsIs,
    TreeVsis,
}

/// Parameters for the 1-tier KN-reset tail (`W_tail -> leaf`).
#[derive(Clone)]
pub struct KestrelTailParams {
    pub tree: Q64TreeAjtai,
    /// Per-round flat uniform Ajtai matrices (`FlatMsIs` only, length `arities.len()`).
    pub flat_round_mats: Vec<Q64TreeAjtai>,
    /// Folding arities per round (each `4` or `2`), reducing `tree.n_polys -> leaf_polys`.
    pub arities: Vec<usize>,
    pub leaf_polys: usize,
    /// Enforced KN L2 norm bound `beta_t` after each non-final tail round `t`.
    pub round_betas: Vec<u128>,
    /// Enforced L2 norm bound `beta_leaf` on the final leaf.
    pub leaf_beta: u128,
    /// Enforced signed bit-width for packing the final leaf (`|v| < 2^{leaf_bits - 1}`).
    pub leaf_bits: u32,
}

/// Opening tail mode for $\Kestrel$ (all modes share byte-identical [`KestrelCommitment`]s!).
///
/// Named after real kestrel (*Falco tinnunculus*) flight mechanics:
/// - [`TailMode::Fanned`]: direct single-modulus $q_{64}$ tail — wider proof (`95–107 KiB`),
///   fastest verification (`2.8–3.2 ms` 16t / `7–9 ms` 1t) and proving.
/// - [`TailMode::Tucked`]: tucked 32-bit `Bin1` + short-inverse + Golomb–Rice tail —
///   minimum linear Module-SIS proof footprint (`42–49 KiB`, right against the double AM–GM floor).
/// - [`TailMode::Compact36`] and [`TailMode::Compact32`]: intermediate ablation tails along the
///   `Fanned -> Compact36 -> Compact32 -> Tucked` compression ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailMode {
    /// Fanned tail: direct single-modulus $q_{64} = 2^{64} - 59$ 1-tier Tree-Ajtai tail (`95–107 KiB`).
    Fanned,
    /// Ablation tail: pure-$\KN(32, 32)$ 1-shot strict 36-bit limb-bridge tail (`~75–81 KiB`).
    Compact36,
    /// Ablation tail: hybrid $\KN$-outer / `Theorem A.7` `Bin_1`-tail 32-bit limb-bridge tail (`~57–65 KiB`).
    Compact32,
    /// Tucked tail: pure-Module-SIS 32-bit tail with 8-slot Ring-CRT sumcheck, arbitrary-integer
    /// flat Ajtai geometry, balanced base-41 digits, and 2-level outer $\mathrm{Bin}_1^{(2)}$ (`42–49 KiB`).
    Tucked,
}

/// Public parameters of Multi-Stage KN-Reset $\Kestrel$ PCS.
#[derive(Clone)]
pub struct KestrelParams {
    pub profile: KestrelProfile,
    pub tail_mode: TailMode,
    pub matrix_mode: MatrixMode,
    pub kn2_threshold: usize,
    pub m_len: usize,
    pub mu: usize,
    pub ntt: Arc<DualNegacyclicNtt128>,
    pub stages: Vec<KestrelStageParams>,
    pub tail: KestrelTailParams,
    /// Present when `tail_mode == TailMode::Compact36` and `!stages.is_empty()`.
    pub compact_tail: Option<CompactTailParams>,
    /// Present when `tail_mode == TailMode::Compact32` and `!stages.is_empty()`.
    pub compact32_tail: Option<Compact32TailParams>,
    /// Present when `tail_mode == TailMode::Tucked` and `!stages.is_empty()`.
    pub ultra_tail: Option<UltraTailParams>,
    /// Optional Stage-1 Deferred KN bound (`Some(beta_1)` enables $\Pi_{\mathrm{reset}}^{(1)}$).
    pub stage1_kn_beta: Option<u128>,
}

impl KestrelParams {
    /// Setup multi-stage KN-reset $\Kestrel$ with the original single-modulus $q_{64}$ tail.
    pub fn setup(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(seed, m_len, profile, stage1_ell_w, stage1_kn_beta, TailMode::Fanned)
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with the 1-shot strict pure-$\KN(32, 32)$ 36-bit tail.
    pub fn setup_compact(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Compact36,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with the `~58 KiB` 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail.
    pub fn setup_compact32(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Compact32,
        )
    }

    /// Setup multi-stage $\Kestrel$ with the tucked pure-Module-SIS tail (`TailMode::Tucked`, `42–49 KiB`).
    pub fn setup_tucked(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
    ) -> Self {
        Self::setup_with_tail_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            TailMode::Tucked,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ for witness length `m_len` (power of 2, `>= 2^12`)
    /// with an explicit [`TailMode`] under the default standard unstructured $\MSIS$
    /// ([`MatrixMode::FlatMsIs`]).
    pub fn setup_with_tail_mode(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
    ) -> Self {
        Self::setup_with_tail_and_matrix_mode(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            requested_tail_mode,
            MatrixMode::FlatMsIs,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with explicit [`TailMode`] and [`MatrixMode`].
    pub fn setup_with_tail_and_matrix_mode(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
        matrix_mode: MatrixMode,
    ) -> Self {
        assert!(m_len.is_power_of_two() && m_len >= 4096);
        let mu = m_len.trailing_zeros() as usize;
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let kn2_threshold = KN_2LEVEL_THRESHOLD;
        let stop_polys = if matches!(requested_tail_mode, TailMode::Compact32 | TailMode::Tucked) {
            if m_len / R128_D <= 4096 {
                1024usize
            } else {
                4096usize
            }
        } else {
            1024usize
        };
        let (min_cl, min_pq) = match profile {
            KestrelProfile::Profile128 => (128.0, 116.0),
            KestrelProfile::Profile160 => (141.0, 128.0),
            KestrelProfile::Profile192 => (160.0, 145.0),
        };

        let mut cur_polys = m_len / R128_D;
        let mut stages = Vec::new();
        let mut st_idx = 0usize;

        while cur_polys > stop_polys {
            let ell_w = if st_idx == 0 { stage1_ell_w } else { 2 };
            // In Compact32 / Ultra mode, pick per-stage minimal kappa_i for st_idx > 0 while maintaining full profile security!
            let stage_profile = if matches!(requested_tail_mode, TailMode::Compact32 | TailMode::Tucked) && st_idx > 0 {
                let mut chosen = profile;
                for cand in [
                    KestrelProfile::Profile128,
                    KestrelProfile::Profile160,
                    KestrelProfile::Profile192,
                ] {
                    if cand.kappa() > profile.kappa() {
                        continue;
                    }
                    let lay_c = KestrelStageLayout::choose(cur_polys, cand, ell_w);
                    let ef = if lay_c.out_polys <= stop_polys {
                        4u128 // Handoff directly to Bin1Proj256 (3.35x extraction!)
                    } else if requested_tail_mode == TailMode::Tucked {
                        BIN1_2L_EXTRACTION_FACTOR
                    } else {
                        KnProjection::extraction_factor_with_threshold(
                            lay_c.active_polys * R128_D,
                            kn2_threshold,
                        )
                    };
                    let ext = 8u128 * 12 * ef * lay_c.beta_next;
                    let (pq, cl) =
                        core_svp_bits_generic(cand.kappa() * R128_D, (ext as f64).log2(), 64.0);
                    if cl >= min_cl && pq >= min_pq {
                        chosen = cand;
                        break;
                    }
                }
                chosen
            } else {
                profile
            };
            let stage_kappa = stage_profile.kappa();
            let layout = KestrelStageLayout::choose(cur_polys, stage_profile, ell_w);
            if layout.out_polys >= cur_polys {
                break;
            }
            let (a_tree, b_tree, b_tree_b) = match matrix_mode {
                MatrixMode::FlatMsIs => {
                    let a_tree = Q64TreeAjtai::setup_flat_stream(
                        Arc::clone(&ntt),
                        seed,
                        0xA100_0000 + (st_idx as u64) * 3,
                        stage_kappa,
                        layout.r_i,
                    );
                    let b_tree = Q64TreeAjtai::setup_flat_stream(
                        Arc::clone(&ntt),
                        seed,
                        0xA100_0000 + (st_idx as u64) * 3 + 1,
                        stage_kappa,
                        layout.t_block.size,
                    );
                    let b_tree_b = layout.tb_block.map(|tb| {
                        Q64TreeAjtai::setup_flat_stream(
                            Arc::clone(&ntt),
                            seed,
                            0xA100_0000 + (st_idx as u64) * 3 + 2,
                            stage_kappa,
                            tb.size,
                        )
                    });
                    (a_tree, b_tree, b_tree_b)
                }
                MatrixMode::TreeVsis => {
                    let a_max_leaf = if st_idx == 0 && stage1_ell_w == 1 {
                        512usize.min(layout.r_i)
                    } else {
                        128usize.min(layout.r_i)
                    };
                    let b_max_leaf = 128usize.min((layout.t_block.size / 2).max(1));
                    let a_tree = Q64TreeAjtai::setup_with_leaf_polys(
                        Arc::clone(&ntt),
                        seed,
                        0xA100_0000 + (st_idx as u64) * 3,
                        stage_kappa,
                        layout.r_i,
                        a_max_leaf,
                    );
                    let b_tree = Q64TreeAjtai::setup_with_leaf_polys(
                        Arc::clone(&ntt),
                        seed,
                        0xA100_0000 + (st_idx as u64) * 3 + 1,
                        stage_kappa,
                        layout.t_block.size,
                        b_max_leaf,
                    );
                    let b_tree_b = layout.tb_block.map(|tb| {
                        let bb_max_leaf = 128usize.min((tb.size / 2).max(1));
                        Q64TreeAjtai::setup_with_leaf_polys(
                            Arc::clone(&ntt),
                            seed,
                            0xA100_0000 + (st_idx as u64) * 3 + 2,
                            stage_kappa,
                            tb.size,
                            bb_max_leaf,
                        )
                    });
                    (a_tree, b_tree, b_tree_b)
                }
            };
            cur_polys = layout.out_polys;
            stages.push(KestrelStageParams {
                layout,
                a_tree,
                b_tree,
                b_tree_b,
            });
            st_idx += 1;
        }
        let kappa = profile.kappa();
        // Always have at least 1 two-tier stage if `m_len >= 2^{14}`? Wait: for small `m_len` (e.g. `2^{16}` = 512p),
        // `cur_polys = 512 <= 1024`, so going straight to the 1-tier Tree-Ajtai tail works cleanly too!
        // For `m_len >= 2^{18}` (2048p+), `stages` has >= 1 stage (`2^{24}` has 3 stages, `2^{26}` has 4 stages!).

        // Build 1-tier KN-reset tail reducing `cur_polys` -> `<= KR_TAIL_TARGET_LEAF_POLYS` via 4-way / 2-way folds.
        let tail_tree = match matrix_mode {
            MatrixMode::FlatMsIs => {
                Q64TreeAjtai::setup_flat_stream(Arc::clone(&ntt), seed, 0x7A11_0000, kappa, cur_polys)
            }
            MatrixMode::TreeVsis => Q64TreeAjtai::setup_with_leaf_polys(
                Arc::clone(&ntt),
                seed,
                0x7A11_0000,
                kappa,
                cur_polys,
                KR_TAIL_TARGET_LEAF_POLYS.min(cur_polys),
            ),
        };
        let mut arities = Vec::new();
        let mut rem = cur_polys;
        while rem > KR_TAIL_TARGET_LEAF_POLYS {
            if rem >= 4 * KR_TAIL_TARGET_LEAF_POLYS {
                arities.push(4);
                rem /= 4;
            } else if rem >= 2 * KR_TAIL_TARGET_LEAF_POLYS {
                arities.push(2);
                rem /= 2;
            } else {
                break;
            }
        }
        let flat_round_mats = if matrix_mode == MatrixMode::FlatMsIs {
            let mut mats = Vec::with_capacity(arities.len());
            let mut sub_n = cur_polys;
            for (rd_idx, &k) in arities.iter().enumerate() {
                sub_n /= k;
                mats.push(Q64TreeAjtai::setup_flat_stream(
                    Arc::clone(&ntt),
                    seed,
                    0x7A11_1000 + (rd_idx as u64),
                    kappa,
                    sub_n,
                ));
            }
            mats
        } else {
            Vec::new()
        };
        // Compute tight, honest, high-probability (>> 1 - 2^{-128}) norm bounds for each tail round!
        // Starting vector has balanced base-2^8 digits (`|x| <= 128`, RMS <= 74.0; or stage1 input if 0 stages).
        let init_rms = if stages.is_empty() && stage1_ell_w >= 3 {
            4096.0f64
        } else {
            128.0f64 / 3.0f64.sqrt()
        };
        let mut cur_n = cur_polys;
        let mut rms = init_rms;
        let mut round_betas = Vec::new();
        for (idx, &k) in arities.iter().enumerate() {
            cur_n /= k;
            // `W_new = W_0 + sum_{j=1}^{k-1} c_j * W_j` where `||c_j||_2 = sqrt(32)`.
            // Random-challenge RMS scales by `sqrt(1 + 32*(k-1))`; multiply by 1.35 safety margin for L2 bound.
            rms *= (1.0 + 32.0 * (k - 1) as f64).sqrt();
            let beta = ((cur_n * R128_D) as f64).sqrt() * rms * 1.35;
            if idx + 1 < arities.len() {
                round_betas.push(beta.ceil() as u128);
            }
        }
        let leaf_beta = (((cur_n * R128_D) as f64).sqrt() * rms * 1.50).ceil() as u128;
        // Signed bit-width covering `|v| < 2^{leaf_bits - 1}` with >10-sigma margin (`10 * rms`):
        let max_abs_est = (rms * 10.0).ceil().max(128.0) as u64;
        let leaf_bits = (64 - max_abs_est.leading_zeros()) + 1;

        let tail_mode = if stages.is_empty() {
            TailMode::Fanned
        } else {
            requested_tail_mode
        };

        let compact_tail = if tail_mode == TailMode::Compact36 {
            Some(CompactTailParams::setup(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
            ))
        } else {
            None
        };
        let compact32_tail = if tail_mode == TailMode::Compact32 {
            Some(Compact32TailParams::setup(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
            ))
        } else {
            None
        };
        let ultra_tail = if tail_mode == TailMode::Tucked {
            Some(UltraTailParams::setup_with_matrix_mode(
                seed,
                cur_polys * R128_D,
                profile,
                init_rms,
                matrix_mode,
            ))
        } else {
            None
        };

        let tail = KestrelTailParams {
            tree: tail_tree,
            flat_round_mats,
            arities,
            leaf_polys: cur_n,
            round_betas,
            leaf_beta,
            leaf_bits,
        };

        Self {
            profile,
            tail_mode,
            matrix_mode,
            kn2_threshold,
            m_len,
            mu,
            ntt,
            stages,
            tail,
            compact_tail,
            compact32_tail,
            ultra_tail,
            stage1_kn_beta,
        }
    }

    /// Formally extracted MSIS norm bound over $q_{64}$ (`beta_ext = max(8*T*ext_fac*beta_i, ...)`).
    pub fn extracted_msis_norm(&self) -> u128 {
        let mut mx = if self.tail_mode == TailMode::Fanned {
            8u128 * 12 * self.tail.leaf_beta
        } else {
            0u128
        };
        for (idx, st) in self.stages.iter().enumerate() {
            let ext_fac = if matches!(self.tail_mode, TailMode::Compact32 | TailMode::Tucked)
                && idx + 1 == self.stages.len()
            {
                4u128
            } else if self.tail_mode == TailMode::Tucked {
                BIN1_2L_EXTRACTION_FACTOR
            } else {
                KnProjection::extraction_factor_with_threshold(
                    st.layout.active_polys * R128_D,
                    self.kn2_threshold,
                )
            };
            let v = 8u128 * 12 * ext_fac * st.layout.beta_next;
            if v > mx {
                mx = v;
            }
        }
        if self.tail_mode == TailMode::Fanned {
            for &rb in &self.tail.round_betas {
                let v = 40u128 * 12 * rb;
                if v > mx {
                    mx = v;
                }
            }
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ext_fac = KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let v = 2u128 * ext_fac * b1;
            if v > mx {
                mx = v;
            }
        }
        mx
    }

    /// Estimate exact BKZ Core-SVP `(pq_bits, classical_bits)` security across every outer $q_{64}$
    /// stage (using each stage's own rank $\kappa_i$) and any compact small-modulus tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for (idx, st) in self.stages.iter().enumerate() {
            let ef = if matches!(self.tail_mode, TailMode::Compact32 | TailMode::Tucked)
                && idx + 1 == self.stages.len()
            {
                4u128
            } else if self.tail_mode == TailMode::Tucked {
                BIN1_2L_EXTRACTION_FACTOR
            } else {
                KnProjection::extraction_factor_with_threshold(
                    st.layout.active_polys * R128_D,
                    self.kn2_threshold,
                )
            };
            let ext = 8u128 * 12 * ef * st.layout.beta_next;
            let (pq, cl) =
                core_svp_bits_generic(st.layout.kappa * R128_D, (ext.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if self.tail_mode == TailMode::Fanned {
            let mut mx = 8u128 * 12 * self.tail.leaf_beta;
            for &rb in &self.tail.round_betas {
                mx = mx.max(40u128 * 12 * rb);
            }
            let (pq, cl) =
                core_svp_bits_generic(self.profile.kappa() * R128_D, (mx.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ef = KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let ext = 2u128 * ef * b1;
            let (pq, cl) =
                core_svp_bits_generic(self.profile.kappa() * R128_D, (ext.max(2) as f64).log2(), 64.0);
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ct) = &self.compact_tail {
            let (pq, cl) = ct.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ct32) = &self.compact32_tail {
            let (pq, cl) = ct32.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if let Some(ut) = &self.ultra_tail {
            let (pq, cl) = ut.core_svp_bits();
            min_pq = min_pq.min(pq);
            min_cl = min_cl.min(cl);
        }
        if min_pq.is_infinite() { (530.0, 584.0) } else { (min_pq, min_cl) }
    }

    /// Pick the smallest [`KestrelProfile`] ($\kappa \in \{4, 5, 6\}$) whose exact Core-SVP security
    /// (including `Kn2Level`'s `+2.32`-bit extraction factor whenever active) meets both
    /// `min_classical_bits` and `min_pq_bits`.
    pub fn recommended_profile(
        m_len: usize,
        stage1_ell_w: usize,
        min_classical_bits: f64,
        min_pq_bits: f64,
    ) -> KestrelProfile {
        let dummy_seed = [0u8; 32];
        for prof in [
            KestrelProfile::Profile128,
            KestrelProfile::Profile160,
            KestrelProfile::Profile192,
        ] {
            let p = Self::setup(&dummy_seed, m_len, prof, stage1_ell_w, None);
            let (pq, cl) = p.core_svp_bits();
            if cl >= min_classical_bits && pq >= min_pq_bits {
                return prof;
            }
        }
        KestrelProfile::Profile192
    }
}

// =============================================================================
// 5. Commitment State & Proof Structures
// =============================================================================

/// Commitment `u_1 in R_q^kappa`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KestrelCommitment {
    pub root: Q64SisNode,
}

/// Prover commitment state (caches Stage-1 `T_hat_1` so `open` never re-commits `W_1`!).
#[derive(Clone)]
pub struct KestrelCommitState {
    pub commitment: KestrelCommitment,
    /// Stage-1 decomposed column commitments `T_hat_1a` (`k = 0..4`).
    pub stage0_t_hat_a: Vec<i64>,
    /// Stage-1 decomposed column commitments `T_hat_1b` (`k = 4..kappa`, empty if `kappa <= 4`).
    pub stage0_t_hat_b: Vec<i64>,
}

/// Proof data for one 2-tier Kestrel folding + KN-reset stage.
#[derive(Clone, Debug)]
pub struct KestrelStageProof {
    /// Commitment `u_{i+1}` to `W_{i+1}` (`node_bytes`; empty when replaced by `u_next_hash` or compact tail).
    pub u_next: Q64SisNode,
    /// Optional 32-byte SHAKE256 digest binding the `k_0` flat tail chunks on the last stage in `FlatMsIs` `Fanned`.
    pub u_next_hash: Option<[u8; 32]>,
    /// Exact projection `y_{i+1} = Pi_{i+1} W_{i+1}` (`1024` for KN, `256` for `Bin1Proj2Level` in `Ultra`).
    pub y_next: Vec<i64>,
    /// Resampling nonce for outer 2-level $\mathrm{Bin}_1^{(2)}$ projection (`0` for non-`Ultra` modes).
    pub y_nonce: u16,
    /// Bridge `i` degree-2 sumcheck proof over `F_{q^2}` on `W_{i+1}`.
    pub bridge_sc: SumcheckProofDeg2Q64,
}

/// Proof data for one 4-way or 2-way fold round inside the 1-tier Tree-Ajtai tail.
#[derive(Clone, Debug)]
pub struct KestrelTailRoundProof {
    /// `k - 1` chunk commitments `u_0 .. u_{k-2}` (`u_{k-1}` is derived by verifier from `u_cur`).
    pub chunk_nodes: Vec<Q64SisNode>,
    /// `k` chunk evaluation polynomials `Z_0 .. Z_{k-1}` in `F_{q^2}[Y]/(Y^128 + 1)`
    /// (for round 0 or after a KN-reset sumcheck, all `k` are sent and checked against scalar `v_cur`;
    /// wait: sending `k - 1` + deriving the last from `Z_cur` saves 1 poly whenever `Z_cur` is known,
    /// and at round 0 or post-reset we send `Z_0..Z_{k-1}` — actually we ALWAYS send `k` polys at
    /// `round 0` / post-reset and `k-1` otherwise; since every non-final round does KN-reset,
    /// every round receives a scalar `v_cur`, so sending `Z_0..Z_{k-1}`? WAIT: check wire size!
    /// If we send `Z_cur` (`1` poly) + `Z_0..Z_{k-2}` (`k-1` polys), that's STILL `k` polys!
    /// Sending `Z_0..Z_{k-1}` directly is BOTH identical in wire bytes (`k` polys) AND simpler!).
    pub chunk_zs: Vec<[Q64Ext; R128_D]>,
    /// Present on every non-final round: KN-reset projection `y_t` + linking sumcheck!
    pub kn_reset: Option<KestrelTailKnReset>,
}

#[derive(Clone, Debug)]
pub struct KestrelTailKnReset {
    /// Optional 32-byte SHAKE256 digest binding next round's `k_{t+1}` flat chunk commitments (`FlatMsIs` only).
    pub next_hash: Option<[u8; 32]>,
    pub y: Vec<i64>,
    pub sc: SumcheckProofDeg2Q64,
}

/// Complete opening proof of Multi-Stage KN-Reset $\Kestrel$ PCS.
#[derive(Clone, Debug)]
pub struct KestrelProof {
    /// Optional Stage-1 Deferred KN projection `y_1 = Pi_1 W_1`.
    pub stage1_y: Option<Vec<i64>>,
    /// Optional Stage-1 Deferred KN batching sumcheck (only if `stage1_y.is_some()`).
    pub stage1_sc: Option<SumcheckProofDeg2Q64>,
    /// Proofs for each 2-tier Kestrel stage.
    pub stages: Vec<KestrelStageProof>,
    /// Optional initial flat tail chunk hash (`FlatMsIs` + `stages.is_empty()` + `!arities.is_empty()`).
    pub flat_init_hash: Option<[u8; 32]>,
    /// Optional initial flat tail linking sumcheck (`FlatMsIs` + `stages.is_empty()` + `!arities.is_empty()`).
    pub flat_init_sc: Option<SumcheckProofDeg2Q64>,
    /// Proofs for each 4-way / 2-way fold round in the 1-tier tail (`TailMode::Fanned`).
    pub tail_rounds: Vec<KestrelTailRoundProof>,
    /// Final leaf vector `W_leaf` (`TailMode::Fanned`).
    pub leaf: Vec<i64>,
    /// Compact 36-bit pure-$\KN(32, 32)$ tail proof (`TailMode::Compact36`).
    pub compact_tail: Option<CompactTailProof>,
    /// Compact 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail proof (`TailMode::Compact32`).
    pub compact32_tail: Option<Compact32TailProof>,
    /// Ultra-compact pure-Module-SIS 32-bit tail proof (`TailMode::Tucked`).
    pub ultra_tail: Option<UltraTailProof>,
}

/// Detailed byte breakdown of a `KestrelProof`.
#[derive(Clone, Copy, Debug, Default)]
pub struct KestrelWireBreakdown {
    pub stage_nodes_bytes: usize,
    pub stage_kn_bytes: usize,
    pub stage_sc_bytes: usize,
    pub tail_nodes_bytes: usize,
    pub tail_z_bytes: usize,
    pub tail_kn_bytes: usize,
    pub tail_sc_bytes: usize,
    pub leaf_bytes: usize,
    pub stage1_kn_bytes: usize,
    pub total_opening_bytes: usize,
}

impl KestrelProof {
    pub fn wire_breakdown(&self, params: &KestrelParams) -> KestrelWireBreakdown {
        let mut b = KestrelWireBreakdown::default();
        if let Some(ct) = &self.compact_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let cbd = ct.wire_breakdown();
            b.tail_nodes_bytes = cbd.u_init_bytes + cbd.stage_nodes_bytes + cbd.leaf_nodes_bytes;
            b.tail_z_bytes = cbd.leaf_zs_bytes;
            b.tail_kn_bytes = cbd.y0_bytes + cbd.stage_kn_bytes;
            b.tail_sc_bytes = cbd.limb_bridge_bytes + cbd.stage_sc_bytes;
            b.leaf_bytes = cbd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + cbd.total_bytes;
            return b;
        }
        if let Some(ct32) = &self.compact32_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let cbd = ct32.wire_breakdown();
            b.tail_nodes_bytes = cbd.u_init_bytes + cbd.stage_nodes_bytes + cbd.leaf_nodes_bytes;
            b.tail_z_bytes = cbd.leaf_zs_bytes;
            b.tail_kn_bytes = cbd.y0_bytes + cbd.stage_kn_bytes;
            b.tail_sc_bytes = cbd.limb_bridge_bytes + cbd.stage_sc_bytes;
            b.leaf_bytes = cbd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + cbd.total_bytes;
            return b;
        }
        if let Some(ut) = &self.ultra_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_next);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let ubd = ut.wire_breakdown();
            b.tail_nodes_bytes = ubd.u_init_bytes + ubd.stage_nodes_bytes + ubd.leaf_nodes_bytes;
            b.tail_z_bytes = ubd.leaf_zs_bytes;
            b.tail_kn_bytes = ubd.y0_bytes + ubd.stage_kn_bytes;
            b.tail_sc_bytes = ubd.limb_bridge_bytes + ubd.stage_lifts_bytes + ubd.stage_sc_bytes;
            b.leaf_bytes = ubd.leaf_vec_bytes;
            b.total_opening_bytes = b.stage1_kn_bytes
                + b.stage_nodes_bytes
                + b.stage_kn_bytes
                + b.stage_sc_bytes
                + ubd.total_bytes;
            return b;
        }
        if let (Some(_y1), Some(sc1), Some(beta1)) = (&self.stage1_y, &self.stage1_sc, params.stage1_kn_beta) {
            let cfac = KnProjection::completeness_factor(params.m_len);
            b.stage1_kn_bytes = kn_y_wire_bytes(cfac * beta1) + sc1.wire_bytes();
        }
        for (st_p, st_proof) in params.stages.iter().zip(self.stages.iter()) {
            let cfac = KnProjection::completeness_factor(st_p.layout.active_polys * R128_D);
            b.stage_nodes_bytes += if st_proof.u_next_hash.is_some() {
                32
            } else {
                st_proof.u_next.wire_bytes()
            };
            b.stage_kn_bytes += kn_y_wire_bytes(cfac * st_p.layout.beta_next);
            b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
        }
        if self.flat_init_hash.is_some() {
            b.tail_nodes_bytes += 32;
        }
        if let Some(sc0) = &self.flat_init_sc {
            b.tail_sc_bytes += sc0.wire_bytes();
        }
        for (idx, trd) in self.tail_rounds.iter().enumerate() {
            for u in &trd.chunk_nodes {
                b.tail_nodes_bytes += u.wire_bytes();
            }
            b.tail_z_bytes += trd.chunk_zs.len() * R128_D * Q64Ext::WIRE_BYTES;
            if let Some(kn) = &trd.kn_reset {
                if kn.next_hash.is_some() {
                    b.tail_nodes_bytes += 32;
                }
                b.tail_kn_bytes += kn_y_wire_bytes(11 * params.tail.round_betas[idx]);
                b.tail_sc_bytes += kn.sc.wire_bytes();
            }
        }
        b.leaf_bytes = packed_signed_bytes(self.leaf.len(), params.tail.leaf_bits);
        b.total_opening_bytes = b.stage1_kn_bytes
            + b.stage_nodes_bytes
            + b.stage_kn_bytes
            + b.stage_sc_bytes
            + b.tail_nodes_bytes
            + b.tail_z_bytes
            + b.tail_kn_bytes
            + b.tail_sc_bytes
            + b.leaf_bytes;
        b
    }

    pub fn wire_bytes(&self, params: &KestrelParams) -> usize {
        self.wire_breakdown(params).total_opening_bytes
    }
}
