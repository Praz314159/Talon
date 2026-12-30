//! Kestrel parameter profiles, stage layouts, tail modes, proof structures, and wire breakdowns.

use std::sync::Arc;

use talon_math::field::q64::{DualNegacyclicNtt128, Q64_P, Q64Ext, R128_D, SumcheckProofDeg2Q64};
use talon_math::projections::bin1::{BIN1_2L_EXTRACTION_FACTOR, BIN1_EXTRACTION_FACTOR};
use talon_math::projections::kane_nelson::{
    KN_2LEVEL_THRESHOLD, KN_SOUNDNESS_FACTOR, KnProjection,
};
use talon_math::transcript::Shake256;
use talon_math::wire::golomb_rice_i64_bytes;

use crate::gadget::KR_ELL_G;
use crate::tail::compact32::{Compact32TailParams, Compact32TailProof};
use crate::tail::compact36::{CompactTailParams, CompactTailProof};
use crate::tail::core_svp_bits_generic;
use crate::tail::ultra::{UltraTailParams, UltraTailProof};
use crate::tree_ajtai::{Q64SisNode, Q64TreeAjtai};

/// Target leaf polynomial count for the 1-tier flat Ajtai tail.
pub const KR_TAIL_TARGET_LEAF_POLYS: usize = 64;

/// Security profile selecting the baseline Module-SIS rank $\kappa$ and BKZ Core-SVP target
/// over $R_q = \Z_q\[Y\]/(Y^{128} + 1)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KestrelProfile {
    /// $\kappa = 4$ ($n_{\mathrm{SIS}} = 512$, `4.0 KiB`/node): $\ge 128\text{b}$ Cl / $116\text{b}$ PQ Core-SVP.
    Profile128,
    /// $\kappa = 5$ ($n_{\mathrm{SIS}} = 640$, `5.0 KiB`/node): $\ge 141\text{b}$ Cl / $128\text{b}$ PQ Core-SVP (NIST Cat. 1).
    Profile160,
    /// $\kappa = 6$ ($n_{\mathrm{SIS}} = 768$, `6.0 KiB`/node): $\ge 160\text{b}$ Cl / $145\text{b}$ PQ Core-SVP.
    Profile192,
    /// NIST Category 3 ($\beta_{\mathrm{BKZ}} \ge 638$, ML-DSA-65 parity):
    /// $\ge 186\text{b}$ Cl / $169\text{b}$ PQ Core-SVP (baseline $\kappa = 6$, auto-sized per stage).
    Nist3,
}

impl KestrelProfile {
    #[inline]
    pub const fn kappa(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 => 5,
            Self::Profile192 | Self::Nist3 => 6,
        }
    }

    #[inline]
    pub const fn kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 4,
            Self::Profile160 | Self::Profile192 | Self::Nist3 => 8,
        }
    }

    #[inline]
    pub const fn log_kappa_pad(self) -> usize {
        match self {
            Self::Profile128 => 2,
            Self::Profile160 | Self::Profile192 | Self::Nist3 => 3,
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
            Self::Nist3 => "Nist3 (Cat. 3, >=186b Cl / >=169b PQ)",
        }
    }

    #[inline]
    pub(crate) const fn min_svp_targets(self) -> (f64, f64) {
        match self {
            Self::Profile128 => (128.0, 116.0),
            Self::Profile160 => (141.0, 128.0),
            Self::Profile192 => (160.0, 145.0),
            Self::Nist3 => (186.0, 169.0),
        }
    }
}

/// Pick minimal rank `k >= 2` over $R_{128, q_{64}}$ meeting `(min_cl, min_pq)` Core-SVP.
pub(crate) fn min_kappa_q64_z(log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    min_kappa_q64_from(2, log2_beta, min_cl, min_pq)
}

/// Pick minimal rank `k >= 2` over $R_{128, q_{64}}$ meeting `profile`'s Core-SVP targets.
pub fn min_kappa_q64(log2_beta: f64, profile: KestrelProfile) -> usize {
    let (min_cl, min_pq) = profile.min_svp_targets();
    min_kappa_q64_z(log2_beta, min_cl, min_pq)
}

/// Pick minimal rank `k >= k_min` over $R_{128, q_{64}}$ meeting `(min_cl, min_pq)` Core-SVP.
fn min_kappa_q64_from(k_min: usize, log2_beta: f64, min_cl: f64, min_pq: f64) -> usize {
    assert!(
        log2_beta.is_finite() && log2_beta < 64.0,
        "infeasible q64 MSIS bound (log2_beta={log2_beta})"
    );
    for k in k_min..=16 {
        let (pq, cl) = core_svp_bits_generic(k * R128_D, log2_beta, 64.0);
        if cl >= min_cl && pq >= min_pq {
            return k;
        }
    }
    panic!("infeasible q64 MSIS rank for log2_beta={log2_beta:.2}");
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
#[derive(Clone, Debug)]
pub struct KestrelStageLayout {
    pub in_polys: usize,
    pub r_i: usize,
    pub m_i: usize,
    /// Number of active leading columns (`1 <= active_m <= m_i`); columns `active_m..m_i` are
    /// structurally zero and omitted from `t_block`, `tb_block`, and `z_block`.
    pub active_m: usize,
    pub ell_w: usize,
    pub ell_w_pad: usize,
    /// Output commitment rank $\kappa$ of $\bm B_i$ / $\bm u_i$ (auto-sized for strict Core-SVP).
    pub kappa: usize,
    /// Column-commitment rank $\kappa_{A,i} \ge \kappa$ of $\bm A_i$ / $\bm T_i$ (auto-sized for strict Core-SVP).
    pub kappa_a_mat: usize,
    pub kappa_a: usize,     // min(kappa_a_mat, 4) = 4
    pub kappa_b: usize,     // kappa_a_mat.saturating_sub(4)
    pub kappa_b_pad: usize, // 0 if kappa_b == 0 else kappa_b.next_power_of_two()
    /// Rank $\kappa_z \ge 3$ of pre-challenge commitment matrix $\bm B_{z,i}$ binding $\widehat{\bm Z}_i$.
    pub kappa_z: usize,
    pub w_block: PolyBlock,
    pub t_block: PolyBlock,
    pub tb_block: Option<PolyBlock>,
    pub z_block: PolyBlock,
    pub active_polys: usize,
    pub out_polys: usize,
    /// Enforced L2 norm bound `beta_{i+1}` on `W_{i+1}`.
    pub beta_next: u128,
    /// Enforced L2 norm bound `beta_w` on reconstructed `G_w(w_hat)` when `ell_w > 1` (`0` when `ell_w == 1`).
    pub beta_w: u128,
    /// Whether `y_w` uses sublinear 2-level `Bin1Proj2Level` (`S_w = 6`, enabled only when it does
    /// not increase `kappa_a_mat` and `r_i * 128 >= 65_536`).
    pub y_w_use_2level: bool,
}

impl KestrelStageLayout {
    /// Default Stage-0/Stage-$i$ folded-witness norm bound $\beta_{w,i}$ when `ell_w > 1`.
    pub(crate) fn default_beta_w(in_polys: usize, ell_w: usize) -> u128 {
        if ell_w <= 1 {
            return 0;
        }
        let in_rms_cap = if ell_w <= 2 {
            128.0
        } else {
            128.0 * 32.0f64.powi((ell_w - 2) as i32)
        };
        ((32.0 * (in_polys * R128_D) as f64).sqrt() * in_rms_cap * 1.15).ceil() as u128
    }

    /// Choose optimal power-of-2 `(r_i, m_i)` minimizing `out_polys` (with ties broken by smaller `active_polys`).
    pub fn choose(in_polys: usize, profile: KestrelProfile, ell_w: usize) -> Self {
        let k = profile.kappa();
        Self::choose_with_ranks(in_polys, k, k, ell_w, None)
    }

    /// Choose optimal power-of-2 `(r_i, m_i)` with independent $\bm B_i$ rank `kappa` and $\bm A_i$ rank `kappa_a_mat`.
    pub fn choose_with_ranks(
        in_polys: usize,
        kappa: usize,
        kappa_a_mat: usize,
        ell_w: usize,
        beta_w_override: Option<u128>,
    ) -> Self {
        Self::choose_with_ranks_and_active(
            in_polys,
            kappa,
            kappa_a_mat,
            ell_w,
            beta_w_override,
            None,
        )
    }

    /// Choose optimal power-of-2 `(r_i, m_i)` with optional non-power-of-2 active input prefix
    /// `active_in_polys` (`1 <= active_in_polys <= in_polys`), shrinking `t_block`, `tb_block`,
    /// and `z_block` to `active_m = ceil(active_in_polys / r_i)` columns.
    pub fn choose_with_ranks_and_active(
        in_polys: usize,
        kappa: usize,
        kappa_a_mat: usize,
        ell_w: usize,
        beta_w_override: Option<u128>,
        active_in_polys: Option<usize>,
    ) -> Self {
        assert!(in_polys.is_power_of_two() && in_polys >= 4);
        assert!(
            (1..=KR_ELL_G).contains(&ell_w),
            "ell_w must lie in 1..=KR_ELL_G"
        );
        assert!(kappa_a_mat >= kappa && kappa_a_mat >= 4);
        let act_in = active_in_polys.unwrap_or(in_polys).clamp(1, in_polys);
        let kappa_a = kappa_a_mat.min(4);
        let kappa_b = kappa_a_mat.saturating_sub(4);
        let kappa_b_pad = if kappa_b == 0 {
            0
        } else {
            kappa_b.next_power_of_two()
        };
        let ell_w_pad = ell_w.next_power_of_two();
        let log_in = in_polys.trailing_zeros() as usize;

        let place_blocks = |r_i: usize,
                            m_i: usize,
                            active_m: usize|
         -> (usize, PolyBlock, PolyBlock, Option<PolyBlock>, PolyBlock) {
            let w_sz = r_i * ell_w_pad;
            let ta_unit = kappa_a * KR_ELL_G;
            let tb_unit = kappa_b_pad * KR_ELL_G;
            let z_unit = 2 * KR_ELL_G;
            let ta_sz = active_m * ta_unit;
            let tb_sz = active_m * tb_unit;
            let z_sz = active_m * z_unit;

            let mut w_block = PolyBlock {
                offset: 0,
                size: w_sz,
                log_size: w_sz.trailing_zeros() as usize,
            };
            let mut t_block = PolyBlock {
                offset: 0,
                size: ta_sz,
                log_size: ta_sz.trailing_zeros() as usize,
            };
            let mut z_block = PolyBlock {
                offset: 0,
                size: z_sz,
                log_size: z_sz.trailing_zeros() as usize,
            };
            let mut tb_block = if tb_sz > 0 {
                Some(PolyBlock {
                    offset: 0,
                    size: tb_sz,
                    log_size: tb_sz.trailing_zeros() as usize,
                })
            } else {
                None
            };

            let mut cursor = 0usize;
            if active_m == m_i {
                let mut order: Vec<(u8, usize)> = vec![(0, w_sz), (1, ta_sz), (2, z_sz)];
                if tb_sz > 0 {
                    order.push((3, tb_sz));
                }
                order.sort_by_key(|b| std::cmp::Reverse(b.1));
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
            } else {
                // Place power-of-2 `w_block` at offset 0, then pack `(t, tb, z)` by descending
                // power-of-2 column unit (`32`, `kappa_b_pad * 8`, `16`) so each block's offset
                // is naturally aligned to its column unit with zero gap whenever `w_sz >= 32`.
                w_block.offset = 0;
                cursor = w_sz;
                let mut cols: Vec<(u8, usize, usize)> =
                    vec![(1, ta_unit, ta_sz), (2, z_unit, z_sz)];
                if tb_sz > 0 {
                    cols.push((3, tb_unit, tb_sz));
                }
                cols.sort_by_key(|b| std::cmp::Reverse((b.1, b.2)));
                for (id, unit, sz) in cols {
                    cursor = cursor.next_multiple_of(unit);
                    match id {
                        1 => t_block.offset = cursor,
                        2 => z_block.offset = cursor,
                        3 => tb_block.as_mut().unwrap().offset = cursor,
                        _ => unreachable!(),
                    }
                    cursor += sz;
                }
            }
            (cursor, w_block, t_block, tb_block, z_block)
        };

        let mut best: Option<(usize, usize, usize, usize, usize)> = None;
        for log_m in 1..log_in {
            let m_i = 1usize << log_m;
            let r_i = in_polys / m_i;
            let active_m = act_in.div_ceil(r_i).min(m_i).max(1);
            let (active, _, _, _, _) = place_blocks(r_i, m_i, active_m);
            let out = active.next_power_of_two();
            let better = match best {
                None => true,
                Some((b_out, b_act, _, _, _)) => out < b_out || (out == b_out && active < b_act),
            };
            if better {
                best = Some((out, active, r_i, m_i, active_m));
            }
        }
        let (out_polys, active_polys, r_i, m_i, active_m) = best.unwrap();
        let (cursor, w_block, t_block, tb_block, z_block) = place_blocks(r_i, m_i, active_m);
        debug_assert_eq!(cursor, active_polys);

        let active_scalars = (active_polys * R128_D) as f64;
        // Tight honest-complete L2 bound on balanced base-256 digits (uniform RMS = 73.9; 92.0 gives
        // 1.245x headroom even under adversarial-honest worst-case w_hat alongside random t_hat/z_hat).
        let rms_cap = if active_polys >= 512 { 92.0 } else { 108.0 };
        let beta_next = (active_scalars.sqrt() * rms_cap).ceil() as u128;

        let beta_w = if ell_w > 1 {
            beta_w_override.unwrap_or_else(|| Self::default_beta_w(in_polys, ell_w))
        } else {
            0u128
        };

        Self {
            in_polys,
            r_i,
            m_i,
            active_m,
            ell_w,
            ell_w_pad,
            kappa,
            kappa_a_mat,
            kappa_a,
            kappa_b,
            kappa_b_pad,
            kappa_z: 3, // finalized once `ef_next` is known in `KestrelParams::setup_with_tail_mode`
            w_block,
            t_block,
            tb_block,
            z_block,
            active_polys,
            out_polys,
            beta_next,
            beta_w,
            y_w_use_2level: false,
        }
    }
}

/// Parameters for one 2-tier Kestrel stage (`A_i`, `B_{i,a}`, optional `B_{i,b}`, and pre-challenge `B_{z,i}`).
#[derive(Clone)]
pub struct KestrelStageParams {
    pub layout: KestrelStageLayout,
    pub a_tree: Q64TreeAjtai,
    pub b_tree: Q64TreeAjtai,
    pub b_tree_b: Option<Q64TreeAjtai>,
    pub b_z_tree: Q64TreeAjtai,
}

/// Parameters for the 1-tier flat Ajtai $\mathrm{Bin}_1$-reset tail (`W_tail -> leaf`).
#[derive(Clone)]
pub struct KestrelTailParams {
    pub tree: Q64TreeAjtai,
    /// Per-round flat uniform Ajtai matrices (length `arities.len()`).
    pub flat_round_mats: Vec<Q64TreeAjtai>,
    /// Per-round auto-sized MSIS rank $\kappa_{\text{tail}, t}$ (length `arities.len()`).
    pub round_kappas: Vec<usize>,
    /// Folding arities per round (each `4` or `2`), reducing `tree.n_polys -> leaf_polys`.
    pub arities: Vec<usize>,
    pub leaf_polys: usize,
    /// Enforced $\mathrm{Bin}_1$ L2 norm bound `beta_t` after each non-final tail round `t`.
    pub round_betas: Vec<u128>,
    /// Enforced L2 norm bound `beta_leaf` on the final leaf.
    pub leaf_beta: u128,
    /// Enforced signed bit-width for packing the final leaf (`|v| < 2^{leaf_bits - 1}`).
    pub leaf_bits: u32,
}

/// Opening tail mode for $\Kestrel$ (all modes share byte-identical [`KestrelCommitment`]s!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailMode {
    /// Fanned tail: direct single-modulus $q_{64} = 2^{64} - 59$ 1-tier flat Ajtai tail.
    Fanned,
    /// Ablation tail: pure-$\KN(32, 32)$ 1-shot strict 36-bit limb-bridge tail.
    Compact36,
    /// Ablation tail: hybrid $\KN$-outer / `Bin_1`-tail 32-bit limb-bridge tail.
    Compact32,
    /// Tucked tail: pure-Module-SIS 32-bit tail with 8-slot Ring-CRT sumcheck, arbitrary-integer
    /// flat Ajtai geometry, balanced base-41 digits, and 2-level outer $\mathrm{Bin}_1^{(2)}$.
    Tucked,
}

impl TailMode {
    #[inline]
    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Fanned => 0,
            Self::Compact36 => 1,
            Self::Compact32 => 2,
            Self::Tucked => 3,
        }
    }
}

/// Public parameters of Multi-Stage KN-Reset $\Kestrel$ PCS (pure flat unstructured $\mathsf{MSIS}$).
#[derive(Clone)]
pub struct KestrelParams {
    pub profile: KestrelProfile,
    pub tail_mode: TailMode,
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
    /// Cached 32-byte SHAKE256 digest binding the full public parameter set (MED-1).
    pub(crate) cached_params_digest: [u8; 32],
}

impl KestrelParams {
    /// Setup multi-stage KN-reset $\Kestrel$ with the single-modulus $q_{64}$ `Fanned` tail.
    pub fn setup(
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
            TailMode::Fanned,
        )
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

    /// Setup multi-stage KN-reset $\Kestrel$ with the 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail.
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

    /// Setup multi-stage $\Kestrel$ with the tucked pure-Module-SIS tail (`TailMode::Tucked`).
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
    /// with an explicit [`TailMode`] under pure flat unstructured $\mathsf{MSIS}$.
    pub fn setup_with_tail_mode(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
    ) -> Self {
        Self::setup_with_tail_mode_and_beta_w(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            requested_tail_mode,
            None,
        )
    }

    /// Setup multi-stage KN-reset $\Kestrel$ with an optional tight Stage-0 folded-witness bound
    /// `stage0_beta_w` (e.g., for structured witnesses like `Peregrine`'s `[S1 | S2 | K | E]`).
    pub fn setup_with_tail_mode_and_beta_w(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
        stage0_beta_w: Option<u128>,
    ) -> Self {
        Self::setup_inner(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            requested_tail_mode,
            stage0_beta_w,
            None,
            false,
            false,
        )
    }

    /// Setup with an explicit Stage-0 active witness scalar count `stage0_active_scalars <= m_len`
    /// (entries `[stage0_active_scalars .. m_len)` structurally zero), shrinking Stage 0's column
    /// blocks to `active_m = ceil(active_in_polys / r_0)` non-power-of-2 columns.
    #[allow(clippy::too_many_arguments)]
    pub fn setup_with_tail_mode_and_active(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
        stage0_beta_w: Option<u128>,
        stage0_active_scalars: Option<usize>,
    ) -> Self {
        Self::setup_inner(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            requested_tail_mode,
            stage0_beta_w,
            stage0_active_scalars,
            false,
            false,
        )
    }

    /// Setup for non-fused callers (`Peregrine`, `KestrelBin`, standalone) that also propagate
    /// Stage 0's exact unpadded `active_polys` into Stage 1 (eliminating Stage-1 zero-padding
    /// columns and shrinking the `UltraTail` handoff by 20–30%).
    #[allow(clippy::too_many_arguments)]
    pub fn setup_compact_with_active(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
        stage0_beta_w: Option<u128>,
        stage0_active_scalars: Option<usize>,
    ) -> Self {
        Self::setup_inner(
            seed,
            m_len,
            profile,
            stage1_ell_w,
            stage1_kn_beta,
            requested_tail_mode,
            stage0_beta_w,
            stage0_active_scalars,
            false,
            true,
        )
    }

    /// Setup a fused Stage-0 overflow continuation (Stage 1..Tail) for widened `joint_out_polys`.
    ///
    /// Because an overflow continuation is always Stage $\ge 1$ and never receives fused Stage-0
    /// auxiliary slots, its final outer stage hands off the exact unpadded active slice directly
    /// to `UltraTail`.
    pub fn setup_fused_continuation(
        seed: &[u8; 32],
        joint_out_polys: usize,
        profile: KestrelProfile,
        requested_tail_mode: TailMode,
    ) -> Self {
        Self::setup_inner(
            seed,
            joint_out_polys * R128_D,
            profile,
            2,
            None,
            requested_tail_mode,
            None,
            None,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn setup_inner(
        seed: &[u8; 32],
        m_len: usize,
        profile: KestrelProfile,
        stage1_ell_w: usize,
        stage1_kn_beta: Option<u128>,
        requested_tail_mode: TailMode,
        stage0_beta_w: Option<u128>,
        stage0_active_scalars: Option<usize>,
        allow_unpadded_single_stage_handoff: bool,
        compact_stage1: bool,
    ) -> Self {
        assert!(m_len.is_power_of_two() && m_len >= 4096);
        assert!(
            (1..=KR_ELL_G).contains(&stage1_ell_w),
            "stage1_ell_w ({stage1_ell_w}) must lie in 1..={KR_ELL_G}"
        );
        let mu = m_len.trailing_zeros() as usize;
        let ntt = Arc::new(DualNegacyclicNtt128::new());
        let kn2_threshold = KN_2LEVEL_THRESHOLD;
        let stop_polys = match requested_tail_mode {
            TailMode::Tucked => {
                let in_p = m_len / R128_D;
                if in_p <= 2048 {
                    1024usize
                } else if in_p <= 4096 {
                    2048usize
                } else {
                    4096usize
                }
            }
            TailMode::Compact32 => {
                if m_len / R128_D <= 4096 {
                    1024usize
                } else {
                    4096usize
                }
            }
            TailMode::Fanned | TailMode::Compact36 => 1024usize,
        };
        let (min_cl, min_pq) = profile.min_svp_targets();
        let kappa = profile.kappa();

        let mut cur_polys = m_len / R128_D;
        let mut prev_active_polys: Option<usize> = None;
        let mut raw_layouts = Vec::new();
        let mut st_idx = 0usize;
        let stage0_active_in_polys = stage0_active_scalars.map(|s| {
            assert!(
                s >= 1 && s <= m_len,
                "stage0_active_scalars ({s}) must lie in 1..={m_len}"
            );
            s.div_ceil(R128_D)
        });
        while cur_polys > stop_polys {
            let ell_w = if st_idx == 0 { stage1_ell_w } else { 2 };
            let act_in = if st_idx == 0 {
                stage0_active_in_polys
            } else if st_idx >= 2 || compact_stage1 {
                prev_active_polys
            } else {
                None
            };
            let eff_in_polys = act_in.unwrap_or(cur_polys);
            let bw_ov = if st_idx == 0 {
                stage0_beta_w
            } else {
                // Stage `i >= 1` inputs are balanced base-256 digits (uniform RMS 73.9, capped at
                // `rms_cap = 92.0` by Stage `i-1`), so `80.0 * 1.15 = 92.0` is honest-complete even
                // under fused Stage-0 packing and avoids the 1.6x `L_inf = 128` overestimate.
                Some(((32.0 * (eff_in_polys * R128_D) as f64).sqrt() * 80.0 * 1.15).ceil() as u128)
            };
            let (kappa_a_mat, y_w_2l_ok) = if ell_w > 1 {
                let bw =
                    bw_ov.unwrap_or_else(|| KestrelStageLayout::default_beta_w(cur_polys, ell_w));
                let ext_a_1l = 8.0 * 12.0 * BIN1_EXTRACTION_FACTOR * (bw as f64);
                let k_1l = min_kappa_q64_from(kappa, ext_a_1l.max(2.0).log2(), min_cl, min_pq);
                let ext_a_2l = 8.0 * 12.0 * (BIN1_2L_EXTRACTION_FACTOR as f64) * (bw as f64);
                let k_2l = min_kappa_q64_from(kappa, ext_a_2l.max(2.0).log2(), min_cl, min_pq);
                (k_1l, k_2l == k_1l)
            } else {
                let probe = KestrelStageLayout::choose_with_ranks_and_active(
                    cur_polys, kappa, kappa, ell_w, None, act_in,
                );
                // `Fanned` and `Tucked` both use 2-level `Bin1Proj2Level` (`S_proj = 6`) on
                // non-final outer stages (and `<= 10` on single-stage `UltraTail` or `5` on
                // single-stage 1-level `KN` when `m_len <= 2^22`), so sizing `kappa_a_mat` with
                // `BIN1_2L_EXTRACTION_FACTOR` keeps outer Stage-0 commitments 100% byte-identical
                // between `Fanned` and `Tucked` at every witness size while remaining strict.
                let ef_est_for = |pr: &KestrelStageLayout| -> f64 {
                    match requested_tail_mode {
                        TailMode::Fanned | TailMode::Tucked => BIN1_2L_EXTRACTION_FACTOR as f64,
                        TailMode::Compact32 => {
                            if pr.out_polys > stop_polys {
                                KnProjection::extraction_factor_with_threshold(
                                    pr.active_polys * R128_D,
                                    kn2_threshold,
                                ) as f64
                            } else {
                                BIN1_EXTRACTION_FACTOR
                            }
                        }
                        TailMode::Compact36 => {
                            if pr.out_polys > stop_polys {
                                KnProjection::extraction_factor_with_threshold(
                                    pr.active_polys * R128_D,
                                    kn2_threshold,
                                ) as f64
                            } else {
                                KN_SOUNDNESS_FACTOR as f64
                            }
                        }
                    }
                };
                let ext_a = 8.0 * 12.0 * ef_est_for(&probe) * (probe.beta_next as f64);
                let mut k_a = min_kappa_q64_from(kappa, ext_a.max(2.0).log2(), min_cl, min_pq);
                // Re-probe if `k_a > kappa` enlarged `tb_block` and nudged `beta_next` across a rank boundary.
                if k_a > kappa {
                    let probe2 = KestrelStageLayout::choose_with_ranks_and_active(
                        cur_polys, kappa, k_a, ell_w, None, act_in,
                    );
                    let ext_a2 = 8.0 * 12.0 * ef_est_for(&probe2) * (probe2.beta_next as f64);
                    k_a = min_kappa_q64_from(k_a, ext_a2.max(2.0).log2(), min_cl, min_pq);
                }
                (k_a, false)
            };
            let mut layout = KestrelStageLayout::choose_with_ranks_and_active(
                cur_polys,
                kappa,
                kappa_a_mat,
                ell_w,
                bw_ov,
                act_in,
            );
            layout.y_w_use_2level = y_w_2l_ok && (layout.r_i * R128_D >= 65_536);
            if layout.out_polys >= cur_polys {
                break;
            }
            prev_active_polys = Some(layout.active_polys);
            cur_polys = layout.out_polys;
            raw_layouts.push(layout);
            st_idx += 1;
        }

        let tail_mode = if raw_layouts.is_empty() {
            TailMode::Fanned
        } else {
            requested_tail_mode
        };

        let n_stages = raw_layouts.len();
        let mut stages = Vec::with_capacity(n_stages);
        for (idx, mut layout) in raw_layouts.into_iter().enumerate() {
            let active_sc = layout.active_polys * R128_D;
            let ef_next: f64 = if idx + 1 == n_stages {
                match tail_mode {
                    TailMode::Compact32 | TailMode::Tucked => BIN1_EXTRACTION_FACTOR,
                    TailMode::Compact36 => KN_SOUNDNESS_FACTOR as f64,
                    TailMode::Fanned => BIN1_2L_EXTRACTION_FACTOR as f64,
                }
            } else if matches!(tail_mode, TailMode::Fanned | TailMode::Tucked) {
                BIN1_2L_EXTRACTION_FACTOR as f64
            } else {
                KnProjection::extraction_factor_with_threshold(active_sc, kn2_threshold) as f64
            };

            if layout.ell_w > 1 {
                let gw_op: f64 = (0..layout.ell_w)
                    .map(|l| 256.0f64.powi(2 * l as i32))
                    .sum::<f64>()
                    .sqrt();
                assert!(
                    gw_op * ef_next * (layout.beta_next as f64) < (Q64_P as f64) / 2.0,
                    "outer stage {idx}: G_w(W_{{i+1}}) could wrap mod Q64_P (ell_w={})!",
                    layout.ell_w
                );
            }

            let ext_bz = 2.0 * ef_next * (layout.beta_next as f64);
            layout.kappa_z = min_kappa_q64_z(ext_bz.log2(), min_cl, min_pq);
            // Auto-size Stage-0 commitment rank `B_0` using a tail-mode-independent bound so
            // `comm.root` stays 100% byte-identical across all 4 tail modes (`Fanned`/`Compact36`/
            // `Compact32`/`Tucked`) and meets `>= min_pq / min_cl` even under Stage-0 fusion.
            if idx == 0 {
                let ef0_commit = (BIN1_2L_EXTRACTION_FACTOR as f64).max(
                    KnProjection::extraction_factor_with_threshold(active_sc, kn2_threshold) as f64,
                );
                let mut ext_b0 = 2.0 * ef0_commit * (layout.beta_next as f64);
                if let Some(b1) = stage1_kn_beta {
                    let ef_s1 =
                        KnProjection::extraction_factor_with_threshold(m_len, kn2_threshold) as f64;
                    ext_b0 = ext_b0.max(2.0 * ef_s1 * (b1 as f64));
                }
                let k0_min = match profile {
                    KestrelProfile::Profile128 | KestrelProfile::Profile160 => 3,
                    KestrelProfile::Profile192 | KestrelProfile::Nist3 => 4,
                };
                layout.kappa = min_kappa_q64_from(k0_min, ext_b0.log2(), min_cl, min_pq);
            } else {
                layout.kappa = layout.kappa_z;
            }

            let base_dom = 0xA100_0000 + (idx as u64) * 4;
            let a_tree = Q64TreeAjtai::setup_flat_stream(
                Arc::clone(&ntt),
                seed,
                base_dom,
                layout.kappa_a_mat,
                layout.r_i,
            );
            let b_tree = Q64TreeAjtai::setup_flat_stream(
                Arc::clone(&ntt),
                seed,
                base_dom + 1,
                layout.kappa,
                layout.t_block.size,
            );
            let b_tree_b = layout.tb_block.map(|tb| {
                Q64TreeAjtai::setup_flat_stream(
                    Arc::clone(&ntt),
                    seed,
                    base_dom + 2,
                    layout.kappa,
                    tb.size,
                )
            });
            let b_z_tree = Q64TreeAjtai::setup_flat_stream(
                Arc::clone(&ntt),
                seed,
                base_dom + 3,
                layout.kappa_z,
                layout.z_block.size,
            );

            stages.push(KestrelStageParams {
                layout,
                a_tree,
                b_tree,
                b_tree_b,
                b_z_tree,
            });
        }

        // Build 1-tier flat Ajtai KN-reset tail reducing `cur_polys` -> `<= KR_TAIL_TARGET_LEAF_POLYS`.
        let tail_tree =
            Q64TreeAjtai::setup_flat_stream(Arc::clone(&ntt), seed, 0x7A11_0000, kappa, cur_polys);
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
        let init_rms = if stages.is_empty() && stage1_ell_w >= 3 {
            if let Some(bw) = stage0_beta_w {
                ((bw as f64) / (32.0 * (m_len as f64)).sqrt()).max(128.0 / 3.0f64.sqrt())
            } else {
                4096.0f64
            }
        } else {
            128.0f64 / 3.0f64.sqrt()
        };
        let mut cur_n = cur_polys;
        let mut rms = init_rms;
        let mut round_betas = Vec::new();
        for (idx, &k) in arities.iter().enumerate() {
            cur_n /= k;
            rms *= (1.0 + 32.0 * (k - 1) as f64).sqrt();
            let beta = ((cur_n * R128_D) as f64).sqrt() * rms * 1.22;
            if idx + 1 < arities.len() {
                round_betas.push(beta.ceil() as u128);
            }
        }
        let leaf_beta = (((cur_n * R128_D) as f64).sqrt() * rms * 1.28).ceil() as u128;
        let max_abs_est = (rms * 10.0).ceil().max(128.0) as u64;
        let leaf_bits = (64 - max_abs_est.leading_zeros()) + 1;

        let last_stage_ext = if let Some(last_st) = stages.last() {
            2.0 * (BIN1_2L_EXTRACTION_FACTOR as f64) * (last_st.layout.beta_next as f64)
        } else {
            0.0
        };
        let mut round_kappas = Vec::with_capacity(arities.len());
        let mut flat_round_mats = Vec::with_capacity(arities.len());
        let mut sub_n = cur_polys;
        for (rd_idx, &k) in arities.iter().enumerate() {
            sub_n /= k;
            let ext_rd = if rd_idx + 1 < arities.len() {
                let rb_ext = 8.0 * 12.0 * BIN1_EXTRACTION_FACTOR * (round_betas[rd_idx] as f64);
                if rd_idx == 0 {
                    rb_ext.max(last_stage_ext)
                } else {
                    rb_ext
                }
            } else {
                let lf_ext = 8.0 * 12.0 * (leaf_beta as f64);
                if rd_idx == 0 {
                    lf_ext.max(last_stage_ext)
                } else {
                    lf_ext
                }
            };
            let rk = min_kappa_q64_from(2, ext_rd.max(2.0).log2(), min_cl, min_pq);
            round_kappas.push(rk);
            flat_round_mats.push(Q64TreeAjtai::setup_flat_stream(
                Arc::clone(&ntt),
                seed,
                0x7A11_1000 + (rd_idx as u64),
                rk,
                sub_n,
            ));
        }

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
            // When `>= 2` outer stages exist (or this is a Stage-1+ fused overflow continuation),
            // the final outer stage never receives fused Stage-0 auxiliary slots, so entries beyond
            // `active_polys * 128` are identically zero — hand off the exact unpadded active slice
            // directly to `UltraTail` (eliminating 25-45% zero-padding waste).
            let handoff_scalars = if stages.len() >= 2
                || (allow_unpadded_single_stage_handoff && !stages.is_empty())
            {
                stages.last().unwrap().layout.active_polys * R128_D
            } else {
                cur_polys * R128_D
            };
            Some(UltraTailParams::setup(
                seed,
                handoff_scalars,
                profile,
                init_rms,
            ))
        } else {
            None
        };

        let tail = KestrelTailParams {
            tree: tail_tree,
            flat_round_mats,
            round_kappas,
            arities,
            leaf_polys: cur_n,
            round_betas,
            leaf_beta,
            leaf_bits,
        };

        let mut this = Self {
            profile,
            tail_mode,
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
            cached_params_digest: [0u8; 32],
        };
        this.cached_params_digest = this.compute_params_digest();
        this
    }

    /// Rank $\kappa$ of the outer commitment `comm.root` (`stages[0].layout.kappa` when outer
    /// stages exist, or `tail.tree.kappa` for tiny zero-stage witnesses).
    #[inline]
    pub fn commit_kappa(&self) -> usize {
        self.stages
            .first()
            .map_or(self.tail.tree.kappa, |s| s.layout.kappa)
    }

    /// Deterministic 32-byte SHAKE256 digest binding the full public parameter set (MED-1).
    #[inline]
    pub fn params_digest(&self) -> [u8; 32] {
        self.cached_params_digest
    }

    pub(crate) fn refresh_params_digest(&mut self) {
        self.cached_params_digest = self.compute_params_digest();
    }

    fn compute_params_digest(&self) -> [u8; 32] {
        let mut sh = Shake256::new();
        sh.absorb(b"KESTREL_PARAMS_V2:");
        sh.absorb(&(self.profile.kappa() as u64).to_le_bytes());
        if self.profile == KestrelProfile::Nist3 {
            sh.absorb(b":NIST3");
        }
        sh.absorb(&[self.tail_mode.tag()]);
        sh.absorb(&(self.kn2_threshold as u64).to_le_bytes());
        sh.absorb(&(self.m_len as u64).to_le_bytes());
        sh.absorb(&(self.mu as u64).to_le_bytes());
        match self.stage1_kn_beta {
            Some(b) => {
                sh.absorb(&[1]);
                sh.absorb(&b.to_le_bytes());
            }
            None => sh.absorb(&[0]),
        }
        sh.absorb(&(self.stages.len() as u64).to_le_bytes());
        for st in &self.stages {
            let l = &st.layout;
            for v in [
                l.in_polys,
                l.r_i,
                l.m_i,
                l.active_m,
                l.ell_w,
                l.kappa,
                l.kappa_a_mat,
                l.kappa_z,
                l.active_polys,
                l.out_polys,
                l.w_block.offset,
                l.t_block.offset,
                l.tb_block.map_or(0, |b| b.offset),
                l.z_block.offset,
            ] {
                sh.absorb(&(v as u64).to_le_bytes());
            }
            sh.absorb(&l.beta_next.to_le_bytes());
            sh.absorb(&l.beta_w.to_le_bytes());
            sh.absorb(&[u8::from(l.y_w_use_2level)]);
            let ka = st.a_tree.flat_stream_key();
            sh.absorb(ka.key_bytes());
            let kb = st.b_tree.flat_stream_key();
            sh.absorb(kb.key_bytes());
            if let Some(bb) = &st.b_tree_b {
                sh.absorb(&[1]);
                let kbb = bb.flat_stream_key();
                sh.absorb(kbb.key_bytes());
            } else {
                sh.absorb(&[0]);
            }
            let kz = st.b_z_tree.flat_stream_key();
            sh.absorb(kz.key_bytes());
        }
        let kt = self.tail.tree.flat_stream_key();
        sh.absorb(kt.key_bytes());
        sh.absorb(&(self.tail.arities.len() as u64).to_le_bytes());
        for &a in &self.tail.arities {
            sh.absorb(&(a as u64).to_le_bytes());
        }
        for (&rk, m) in self
            .tail
            .round_kappas
            .iter()
            .zip(self.tail.flat_round_mats.iter())
        {
            sh.absorb(&(rk as u64).to_le_bytes());
            let km = m.flat_stream_key();
            sh.absorb(km.key_bytes());
        }
        sh.absorb(&(self.tail.leaf_polys as u64).to_le_bytes());
        sh.absorb(&self.tail.leaf_beta.to_le_bytes());
        sh.absorb(&self.tail.leaf_bits.to_le_bytes());
        if let Some(ut) = &self.ultra_tail {
            sh.absorb(&[1]);
            sh.absorb(&ut.beta_0.to_le_bytes());
            sh.absorb(&ut.max_limb_dot.to_le_bytes());
            sh.absorb(&(ut.stages.len() as u64).to_le_bytes());
            for s in &ut.stages {
                sh.absorb(&(s.r_i as u64).to_le_bytes());
                sh.absorb(&(s.n_i as u64).to_le_bytes());
                sh.absorb(&(s.k1 as u64).to_le_bytes());
                sh.absorb(&(s.k2 as u64).to_le_bytes());
                sh.absorb(&(s.ell_t as u64).to_le_bytes());
                sh.absorb(&s.base_t.to_le_bytes());
                sh.absorb(&(s.ell_w as u64).to_le_bytes());
                sh.absorb(&s.b_w.to_le_bytes());
                sh.absorb(&s.beta_w.to_le_bytes());
                sh.absorb(&s.beta_next.to_le_bytes());
            }
            sh.absorb(&(ut.leaf_arity as u64).to_le_bytes());
            sh.absorb(&(ut.leaf_polys as u64).to_le_bytes());
            sh.absorb(&(ut.leaf_kappa as u64).to_le_bytes());
            sh.absorb(&ut.leaf_beta.to_le_bytes());
        } else if let Some(ct32) = &self.compact32_tail {
            sh.absorb(&[2]);
            sh.absorb(&(ct32.n_scalars as u64).to_le_bytes());
            sh.absorb(&(ct32.in_polys_r64 as u64).to_le_bytes());
            sh.absorb(&ct32.limb_bits.to_le_bytes());
            sh.absorb(&(ct32.limbs_per_coord as u64).to_le_bytes());
            sh.absorb(&ct32.beta_0.to_le_bytes());
            sh.absorb(&ct32.max_limb_dot.to_le_bytes());
            sh.absorb(&(ct32.stages.len() as u64).to_le_bytes());
            for s in &ct32.stages {
                sh.absorb(&(s.in_polys as u64).to_le_bytes());
                sh.absorb(&(s.r_i as u64).to_le_bytes());
                sh.absorb(&(s.r_active as u64).to_le_bytes());
                sh.absorb(&(s.n_i as u64).to_le_bytes());
                sh.absorb(&(s.k1 as u64).to_le_bytes());
                sh.absorb(&(s.k2 as u64).to_le_bytes());
                sh.absorb(&(s.k_z as u64).to_le_bytes());
                sh.absorb(&(s.active_polys as u64).to_le_bytes());
                sh.absorb(&(s.out_polys as u64).to_le_bytes());
                sh.absorb(&(s.max_row_fill as u64).to_le_bytes());
                sh.absorb(&s.beta_in.to_le_bytes());
                sh.absorb(&s.beta_w.to_le_bytes());
                sh.absorb(&s.beta_next.to_le_bytes());
            }
            sh.absorb(&(ct32.leaf_arity as u64).to_le_bytes());
            sh.absorb(&(ct32.leaf_stride_polys as u64).to_le_bytes());
            sh.absorb(&(ct32.leaf_active_polys as u64).to_le_bytes());
            sh.absorb(&(ct32.leaf_kappa as u64).to_le_bytes());
            sh.absorb(&ct32.leaf_beta.to_le_bytes());
        } else if let Some(ct) = &self.compact_tail {
            sh.absorb(&[3]);
            sh.absorb(&(ct.n_scalars as u64).to_le_bytes());
            sh.absorb(&(ct.in_polys_r64 as u64).to_le_bytes());
            sh.absorb(&ct.beta_0.to_le_bytes());
            sh.absorb(&ct.max_limb_dot.to_le_bytes());
            sh.absorb(&(ct.stages.len() as u64).to_le_bytes());
            for s in &ct.stages {
                sh.absorb(&(s.in_polys as u64).to_le_bytes());
                sh.absorb(&(s.r_i as u64).to_le_bytes());
                sh.absorb(&(s.r_active as u64).to_le_bytes());
                sh.absorb(&(s.n_i as u64).to_le_bytes());
                sh.absorb(&(s.k1 as u64).to_le_bytes());
                sh.absorb(&(s.k2 as u64).to_le_bytes());
                sh.absorb(&(s.k_z as u64).to_le_bytes());
                sh.absorb(&(s.active_polys as u64).to_le_bytes());
                sh.absorb(&(s.out_polys as u64).to_le_bytes());
                sh.absorb(&s.beta_in.to_le_bytes());
                sh.absorb(&s.beta_w.to_le_bytes());
                sh.absorb(&s.beta_next.to_le_bytes());
            }
            sh.absorb(&(ct.leaf_arity as u64).to_le_bytes());
            sh.absorb(&(ct.leaf_polys as u64).to_le_bytes());
            sh.absorb(&(ct.leaf_kappa as u64).to_le_bytes());
            sh.absorb(&ct.leaf_beta.to_le_bytes());
        } else {
            sh.absorb(&[0]);
        }
        let mut out = [0u8; 32];
        sh.squeeze(&mut out);
        out
    }

    /// Whether outer stage `idx` projects `W_{idx+1}` via 2-level `Bin1Proj2Level`
    /// (`S_proj = 6`, 256 rows) rather than Kane–Nelson.
    #[inline]
    pub(crate) fn stage_uses_bin1_2l(&self, idx: usize) -> bool {
        self.tail_mode == TailMode::Fanned
            || (idx + 1 < self.stages.len() && self.tail_mode == TailMode::Tucked)
    }

    #[inline]
    fn stage_ef_next(&self, idx: usize) -> f64 {
        let st = &self.stages[idx];
        if idx + 1 == self.stages.len() {
            match self.tail_mode {
                TailMode::Compact32 | TailMode::Tucked => BIN1_EXTRACTION_FACTOR,
                TailMode::Compact36 => KN_SOUNDNESS_FACTOR as f64,
                TailMode::Fanned => BIN1_2L_EXTRACTION_FACTOR as f64,
            }
        } else if self.stage_uses_bin1_2l(idx) {
            BIN1_2L_EXTRACTION_FACTOR as f64
        } else {
            KnProjection::extraction_factor_with_threshold(
                st.layout.active_polys * R128_D,
                self.kn2_threshold,
            ) as f64
        }
    }

    /// Formally extracted worst-case MSIS norm bound over $q_{64}$ across all outer stages and Fanned tail.
    pub fn extracted_msis_norm(&self) -> u128 {
        let mut mx = if self.tail_mode == TailMode::Fanned {
            8u128 * 12 * self.tail.leaf_beta
        } else {
            0u128
        };
        for (idx, st) in self.stages.iter().enumerate() {
            let ef_next = self.stage_ef_next(idx);
            let s_w = if st.layout.y_w_use_2level {
                BIN1_2L_EXTRACTION_FACTOR as f64
            } else {
                BIN1_EXTRACTION_FACTOR
            };
            let ext_a = if st.layout.ell_w > 1 {
                (8.0 * 12.0 * s_w * (st.layout.beta_w as f64)).ceil() as u128
            } else {
                (8.0 * 12.0 * ef_next * (st.layout.beta_next as f64)).ceil() as u128
            };
            let ext_b = (2.0 * ef_next * (st.layout.beta_next as f64)).ceil() as u128;
            mx = mx.max(ext_a).max(ext_b);
        }
        if self.tail_mode == TailMode::Fanned {
            for &rb in &self.tail.round_betas {
                let v = (8.0 * 12.0 * BIN1_EXTRACTION_FACTOR * (rb as f64)).ceil() as u128;
                mx = mx.max(v);
            }
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ext_fac =
                KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let v = 2u128 * ext_fac * b1;
            mx = mx.max(v);
        }
        mx
    }

    /// Estimate exact BKZ Core-SVP `(pq_bits, classical_bits)` security across every outer $q_{64}$
    /// matrix (`A_i`, `B_i`, `B_{z,i}`) and any compact small-modulus tail.
    pub fn core_svp_bits(&self) -> (f64, f64) {
        let mut min_pq = f64::INFINITY;
        let mut min_cl = f64::INFINITY;
        for (idx, st) in self.stages.iter().enumerate() {
            let ef_next = self.stage_ef_next(idx);
            let s_w = if st.layout.y_w_use_2level {
                BIN1_2L_EXTRACTION_FACTOR as f64
            } else {
                BIN1_EXTRACTION_FACTOR
            };
            let ext_a = if st.layout.ell_w > 1 {
                8.0 * 12.0 * s_w * (st.layout.beta_w as f64)
            } else {
                8.0 * 12.0 * ef_next * (st.layout.beta_next as f64)
            };
            let (pq_a, cl_a) =
                core_svp_bits_generic(st.layout.kappa_a_mat * R128_D, ext_a.max(2.0).log2(), 64.0);
            min_pq = min_pq.min(pq_a);
            min_cl = min_cl.min(cl_a);

            let ext_b = 2.0 * ef_next * (st.layout.beta_next as f64);
            let (pq_b, cl_b) =
                core_svp_bits_generic(st.layout.kappa * R128_D, ext_b.max(2.0).log2(), 64.0);
            min_pq = min_pq.min(pq_b);
            min_cl = min_cl.min(cl_b);

            let (pq_z, cl_z) =
                core_svp_bits_generic(st.layout.kappa_z * R128_D, ext_b.max(2.0).log2(), 64.0);
            min_pq = min_pq.min(pq_z);
            min_cl = min_cl.min(cl_z);
        }
        if self.tail_mode == TailMode::Fanned {
            if self.tail.arities.is_empty() {
                let ext = 2.0 * (self.tail.leaf_beta as f64);
                let (pq, cl) =
                    core_svp_bits_generic(self.tail.tree.kappa * R128_D, ext.max(2.0).log2(), 64.0);
                min_pq = min_pq.min(pq);
                min_cl = min_cl.min(cl);
            } else {
                let last_stage_ext = if let Some(last_st) = self.stages.last() {
                    2.0 * self.stage_ef_next(self.stages.len() - 1)
                        * (last_st.layout.beta_next as f64)
                } else {
                    0.0
                };
                for (rd_idx, &rk) in self.tail.round_kappas.iter().enumerate() {
                    let ext_rd = if rd_idx + 1 < self.tail.arities.len() {
                        let rb_ext = 8.0
                            * 12.0
                            * BIN1_EXTRACTION_FACTOR
                            * (self.tail.round_betas[rd_idx] as f64);
                        if rd_idx == 0 {
                            rb_ext.max(last_stage_ext)
                        } else {
                            rb_ext
                        }
                    } else {
                        let lf_ext = 8.0 * 12.0 * (self.tail.leaf_beta as f64);
                        if rd_idx == 0 {
                            lf_ext.max(last_stage_ext)
                        } else {
                            lf_ext
                        }
                    };
                    let (pq, cl) = core_svp_bits_generic(rk * R128_D, ext_rd.max(2.0).log2(), 64.0);
                    min_pq = min_pq.min(pq);
                    min_cl = min_cl.min(cl);
                }
            }
        }
        if let Some(b1) = self.stage1_kn_beta {
            let ef = KnProjection::extraction_factor_with_threshold(self.m_len, self.kn2_threshold);
            let ext = 2u128 * ef * b1;
            let (pq, cl) = core_svp_bits_generic(
                self.commit_kappa() * R128_D,
                (ext.max(2) as f64).log2(),
                64.0,
            );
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
        if min_pq.is_infinite() {
            (530.0, 584.0)
        } else {
            (min_pq, min_cl)
        }
    }

    /// Pick the smallest [`KestrelProfile`] whose exact Core-SVP security meets both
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
            KestrelProfile::Nist3,
        ] {
            let p = Self::setup(&dummy_seed, m_len, prof, stage1_ell_w, None);
            let (pq, cl) = p.core_svp_bits();
            if cl >= min_classical_bits && pq >= min_pq_bits {
                return prof;
            }
        }
        KestrelProfile::Nist3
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

/// Prover commitment state (caches compact Stage-0 column nodes `T_0 = A_0 * W_0`, `~5 MiB` at
/// $M = 2^{28}$ instead of `48 MiB` expanded `Vec<i64>` digits, so `open` never re-commits `W_0`!).
#[derive(Clone)]
pub struct KestrelCommitState {
    pub commitment: KestrelCommitment,
    /// Stage-0 column commitments `col_nodes[j] = A_0 * W_{0,:,j}` (`active_m` nodes of rank `kappa_a_mat`).
    pub stage0_col_nodes: Vec<Q64SisNode>,
}

/// Proof data for one 2-tier Kestrel folding + projection-reset stage.
#[derive(Clone, Debug)]
pub struct KestrelStageProof {
    /// Pre-challenge commitment `u_{z,i} = B_{z,i} * z_hat_i` absorbed strictly before `fold_c` (CRIT-1).
    pub u_z: Q64SisNode,
    /// Pre-challenge `u_z` commitments for two-tier auxiliary items in fused Stage-0 (empty for standard proofs).
    pub aux_u_z: Vec<Q64SisNode>,
    /// Commitment `u_{i+1}` to `W_{i+1}` (empty when replaced by `u_next_hash` or compact tail).
    pub u_next: Q64SisNode,
    /// Optional 32-byte SHAKE256 digest binding the `k_0` flat tail chunks on the last stage in `Fanned`.
    pub u_next_hash: Option<[u8; 32]>,
    /// Exact projection `y_{i+1} = Pi_{i+1} W_{i+1}` (`1024` for KN, `256` for `Bin1Proj2Level` in `Tucked`).
    pub y_next: Vec<i64>,
    /// Resampling nonce for outer 2-level $\mathrm{Bin}_1^{(2)}$ projection (`0` for non-`Tucked` modes).
    pub y_nonce: u16,
    /// Direct linear `Bin1Proj256` projection `y_w = Pi_w * G_w(w_hat)` when `ell_w > 1` (CRIT-5).
    pub y_w: Vec<i64>,
    /// Resampling nonce for `y_w` (`0` when `ell_w == 1`).
    pub y_w_nonce: u16,
    /// Direct `(y_w_nonce, y_w)` projections for two-tier fused auxiliaries with `ell_w > 1`.
    pub aux_y_w: Vec<(u16, Vec<i64>)>,
    /// Bridge `i` degree-2 sumcheck proof over `F_{q^2}` on `W_{i+1}`.
    pub bridge_sc: SumcheckProofDeg2Q64,
}

/// Proof data for one 4-way or 2-way fold round inside the 1-tier flat Ajtai tail.
#[derive(Clone, Debug)]
pub struct KestrelTailRoundProof {
    /// Flat chunk commitments (`k` on non-final rounds; `k - 1` (`u_1..u_{k-1}`) on the final round).
    pub chunk_nodes: Vec<Q64SisNode>,
    /// Present on the final tail round: pre-challenge SHAKE256 digest binding `Z_0..Z_{k-1}`.
    pub z_hash: Option<[u8; 32]>,
    /// Chunk evaluation polynomials (`k` on non-final rounds; `k - 1` (`Z_1..Z_{k-1}`) on the final round).
    pub chunk_zs: Vec<[Q64Ext; R128_D]>,
    /// Present on every non-final round: KN-reset projection `y_t` + linking sumcheck.
    pub kn_reset: Option<KestrelTailKnReset>,
}

#[derive(Clone, Debug)]
pub struct KestrelTailKnReset {
    /// 32-byte SHAKE256 digest binding next round's `k_{t+1}` flat chunk commitments.
    pub next_hash: Option<[u8; 32]>,
    /// Resampling nonce for `Bin1Proj256` (`<= BIN1_MAX_NONCE`).
    pub y_nonce: u16,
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
    /// Optional initial flat tail chunk hash (`stages.is_empty()` + `!arities.is_empty()`).
    pub flat_init_hash: Option<[u8; 32]>,
    /// Optional initial flat tail linking sumcheck (`stages.is_empty()` + `!arities.is_empty()`).
    pub flat_init_sc: Option<SumcheckProofDeg2Q64>,
    /// Proofs for each 4-way / 2-way fold round in the 1-tier tail (`TailMode::Fanned`).
    pub tail_rounds: Vec<KestrelTailRoundProof>,
    /// Final leaf vector `W_leaf` (`TailMode::Fanned`).
    pub leaf: Vec<i64>,
    /// Compact 36-bit pure-$\KN(32, 32)$ tail proof (`TailMode::Compact36`).
    pub compact_tail: Option<CompactTailProof>,
    /// Compact 32-bit hybrid $\KN$/$\mathrm{Bin}_1$ tail proof (`TailMode::Compact32`).
    pub compact32_tail: Option<Compact32TailProof>,
    /// Tucked pure-Module-SIS 32-bit tail proof (`TailMode::Tucked`).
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
    pub fn wire_breakdown(&self, _params: &KestrelParams) -> KestrelWireBreakdown {
        let mut b = KestrelWireBreakdown::default();
        if let Some(ct) = &self.compact_tail {
            if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
                b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
            }
            for (idx, st_proof) in self.stages.iter().enumerate() {
                b.stage_nodes_bytes += st_proof.u_z.wire_bytes();
                for u in &st_proof.aux_u_z {
                    b.stage_nodes_bytes += u.wire_bytes();
                }
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                if !st_proof.y_w.is_empty() {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_w);
                }
                for (_, yw) in &st_proof.aux_y_w {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(yw);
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
                b.stage_nodes_bytes += st_proof.u_z.wire_bytes();
                for u in &st_proof.aux_u_z {
                    b.stage_nodes_bytes += u.wire_bytes();
                }
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += golomb_rice_i64_bytes(&st_proof.y_next);
                }
                if !st_proof.y_w.is_empty() {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_w);
                }
                for (_, yw) in &st_proof.aux_y_w {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(yw);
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
                b.stage_nodes_bytes += st_proof.u_z.wire_bytes();
                for u in &st_proof.aux_u_z {
                    b.stage_nodes_bytes += u.wire_bytes();
                }
                if idx + 1 < self.stages.len() {
                    b.stage_nodes_bytes += st_proof.u_next.wire_bytes();
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_next);
                }
                if !st_proof.y_w.is_empty() {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_w);
                }
                for (_, yw) in &st_proof.aux_y_w {
                    b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(yw);
                }
                b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
            }
            let ubd = ut.wire_breakdown();
            b.tail_nodes_bytes = ubd.u_init_bytes + ubd.stage_nodes_bytes + ubd.leaf_nodes_bytes;
            b.tail_z_bytes = ubd.stage_zs_bytes + ubd.leaf_zs_bytes;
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
        if let (Some(y1), Some(sc1)) = (&self.stage1_y, &self.stage1_sc) {
            b.stage1_kn_bytes = golomb_rice_i64_bytes(y1) + sc1.wire_bytes();
        }
        for st_proof in &self.stages {
            b.stage_nodes_bytes += st_proof.u_z.wire_bytes();
            for u in &st_proof.aux_u_z {
                b.stage_nodes_bytes += u.wire_bytes();
            }
            b.stage_nodes_bytes += if st_proof.u_next_hash.is_some() {
                32
            } else {
                st_proof.u_next.wire_bytes()
            };
            b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_next);
            if !st_proof.y_w.is_empty() {
                b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(&st_proof.y_w);
            }
            for (_, yw) in &st_proof.aux_y_w {
                b.stage_kn_bytes += 2 + golomb_rice_i64_bytes(yw);
            }
            b.stage_sc_bytes += st_proof.bridge_sc.wire_bytes();
        }
        if self.flat_init_hash.is_some() {
            b.tail_nodes_bytes += 32;
        }
        if let Some(sc0) = &self.flat_init_sc {
            b.tail_sc_bytes += sc0.wire_bytes();
        }
        for trd in &self.tail_rounds {
            for u in &trd.chunk_nodes {
                b.tail_nodes_bytes += u.wire_bytes();
            }
            if trd.z_hash.is_some() {
                b.tail_z_bytes += 32;
            }
            b.tail_z_bytes += trd.chunk_zs.len() * R128_D * Q64Ext::WIRE_BYTES;
            if let Some(kn) = &trd.kn_reset {
                if kn.next_hash.is_some() {
                    b.tail_nodes_bytes += 32;
                }
                b.tail_kn_bytes += 2 + golomb_rice_i64_bytes(&kn.y);
                b.tail_sc_bytes += kn.sc.wire_bytes();
            }
        }
        b.leaf_bytes = golomb_rice_i64_bytes(&self.leaf);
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
