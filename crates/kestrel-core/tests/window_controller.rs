//! §7.4 window-controller tests (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! the row's "cost-aware controller" noun): the per-iteration pick of
//! `(mode, W_cap, d_mtp)` among the plan's "precompiled ICB variants
//! (`Tree W≤8`, `ExactCopy W=16`)". The acceptance criterion is the
//! plan's own gain formula —
//!
//! ```text
//! gain = E_committed(W, α_src) / ( (D + S + R·m_est(W) + B_draft) · 1.08 / BW )
//! ```
//!
//! with the §7.1 union model `m(W) = 1 + (m_ind(W)−1)·(1−ρ)`, the §11.2
//! `E = (1−α^W)/(1−α)`, and the §11 roofline guard
//! `time = max(bytes·1.08/BW, FLOPs/2.5 TFLOPS)`. The pinned gains below
//! are computed independently from the plan's constants (D 1.24 GB, S
//! 0.19 GB, R 0.56 GB, BW 90 GB/s, 1.08×, ≈6 GFLOP/token, 2.5 TFLOPS,
//! `B_draft` 0.27 GB/step): the raw W=1 anchor reproduces §11.1's ≈42
//! tok/s and the §11.2 regime rows land within their ±5 % framing
//! (tree W=4 α=0.7 ρ=0 → 59.2 vs 58; tree W=8 α=0.9 ρ=0.35 → 112.0 vs
//! 110; copy W=16 α=0.94 ρ=0.35 → 139.3 vs 148).

use kestrel_core::controller::{
    TrafficModel, WindowInputs, WindowMode, e_committed, pick_window, union_multiplier,
};

/// The plan geometry (§0.3): 256 routed experts, Top-8.
const N_EXPERTS: usize = 256;
const TOP_K: usize = 8;

fn inputs(alpha_ngram: f32, armed: bool) -> WindowInputs {
    WindowInputs {
        alpha_ngram,
        mtp_available: false,
        alpha_mtp: None,
        mtp_kmax: 3,
        d_mtp_cap: 3,
        w_cap: 8,
        exact_copy_armed: armed,
        exact_copy_window: 16,
        rho: 0.0,
        rho_copy: 0.5,
        n_experts: N_EXPERTS,
        top_k: TOP_K,
        traffic: TrafficModel::default(),
    }
}

fn close(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

/// §7.4 acceptance criterion, raw regime: with no accepted drafts
/// (α = 0) every tree candidate commits exactly the correction (E = 1)
/// while bytes grow with the window — the gain-maximizing pick is the
/// W = 1 window at ≈42 tok/s (§11.1's raw decode anchor, computed
/// 41.876 from the plan constants).
#[test]
fn raw_regime_picks_the_single_token_window() {
    let pick = pick_window(&inputs(0.0, false));
    assert_eq!(pick.mode, WindowMode::HybridTree);
    assert_eq!(pick.w_cap, 1);
    assert_eq!(pick.d_mtp, 0);
    assert!(
        close(pick.gain, 41.876, 0.5),
        "raw pick gain {} should sit at the §11.1 anchor (≈42 tok/s)",
        pick.gain
    );
}

/// Structured regime (§11.2 "JSON tool calls / structured diffs", α =
/// 0.9): the tree window's E grows faster than its routed-union bytes
/// all the way to the §7.3 cap — the pick is the full `W ≤ 8` window
/// (gain 87.09 from the plan constants; conservative ρ = 0).
#[test]
fn structured_regime_picks_the_full_tree_window() {
    let pick = pick_window(&inputs(0.9, false));
    assert_eq!(pick.mode, WindowMode::HybridTree);
    assert_eq!(pick.w_cap, 8);
    assert_eq!(pick.d_mtp, 0);
    assert!(close(pick.gain, 87.093, 0.5), "got {}", pick.gain);
}

/// Copy regime (§7.2.1): the armed trigger's `W = 16` chain — with the
/// verbatim-span locality the plan states ("`MoE` routing on verbatim
/// copied code exhibits high temporal locality (ρ ≥ 0.5)") — amortizes
/// the dense bytes 16× and wins the argmax over every tree candidate
/// (165.35 vs the tree's 99.51).
#[test]
fn armed_exact_copy_wins_in_the_copy_regime() {
    let pick = pick_window(&inputs(0.94, true));
    assert_eq!(pick.mode, WindowMode::ExactCopy);
    assert_eq!(pick.w_cap, 16);
    assert_eq!(pick.d_mtp, 0, "the §7.3 chain drafts with `d_mtp = 0`");
    assert!(close(pick.gain, 165.347, 0.5), "got {}", pick.gain);
}

/// Unarmed trigger: the chain is not among the variants — the pick
/// stays on the tree even at copy-regime α.
#[test]
fn unarmed_trigger_never_picks_the_chain() {
    let pick = pick_window(&inputs(0.94, false));
    assert_eq!(pick.mode, WindowMode::HybridTree);
}

/// §3.1 thermal de-rate binds the pick: the governor's `W_max` 8→4
/// caps the tree sweep and the daemon's chain window (16→4) — the
/// armed pick becomes the W = 4 chain (109.59 > the tree's 85.37).
#[test]
fn thermal_cap_binds_the_pick() {
    let mut inp = inputs(0.94, true);
    inp.w_cap = 4;
    inp.exact_copy_window = 4;
    inp.d_mtp_cap = 1;
    let pick = pick_window(&inp);
    assert_eq!(pick.mode, WindowMode::ExactCopy);
    assert_eq!(pick.w_cap, 4);
    assert!(close(pick.gain, 109.594, 0.5), "got {}", pick.gain);
}

/// The MTP source drafts only when it exists AND has measured
/// acceptance: unmeasured `α_mtp` (or an unwired chain) forces `d_mtp = 0`
/// — `B_draft` costs 0.27 GB/step for zero E credit, so d > 0 always
/// loses the argmax.
#[test]
fn unmeasured_mtp_is_never_drafted() {
    let mut inp = inputs(0.5, false);
    inp.mtp_available = true;
    inp.rho = 0.35;
    let pick = pick_window(&inp);
    assert_eq!(pick.d_mtp, 0, "unmeasured MTP acceptance → no draft depth");
    inp.alpha_mtp = Some(0.7);
    inp.mtp_available = false;
    let pick = pick_window(&inp);
    assert_eq!(pick.d_mtp, 0, "no MTP chain → no draft depth");
}

/// Measured MTP acceptance shifts the argmax onto the mixed tree: at
/// `α_ngram` = 0.5, ρ = 0.35 and `α_mtp` = 0.7 the pick is the W = 6
/// window with `d_mtp` = 3 (gain 54.98) — the `B_draft` cost buys more E
/// than widening the n-gram-only window (its W = 8/d = 0 alternative
/// scores 39.17).
#[test]
fn measured_mtp_depth_is_picked_when_gain_positive() {
    let mut inp = inputs(0.5, false);
    inp.mtp_available = true;
    inp.alpha_mtp = Some(0.7);
    inp.rho = 0.35;
    let pick = pick_window(&inp);
    assert_eq!(pick.mode, WindowMode::HybridTree);
    assert_eq!(pick.w_cap, 6);
    assert_eq!(pick.d_mtp, 3);
    assert!(close(pick.gain, 54.978, 0.5), "got {}", pick.gain);
}

/// The §3.1 thermal `d_mtp` cap (3→1) bounds the picked depth below
/// the config's `mtp_kmax`.
#[test]
fn thermal_d_mtp_cap_bounds_the_depth() {
    let mut inp = inputs(0.5, false);
    inp.mtp_available = true;
    inp.alpha_mtp = Some(0.7);
    inp.rho = 0.35;
    inp.d_mtp_cap = 1;
    let pick = pick_window(&inp);
    assert_eq!(pick.d_mtp, 0, "d ≤ 1 candidates all lose the argmax here");
    assert_eq!(pick.w_cap, 3);
}

/// §11 roofline guard: `time = max(bytes·1.08/BW, FLOPs/2.5 TFLOPS)`.
/// With a compute-bound per-token cost (60 GFLOP/token) the FLOPs term
/// dominates from W = 2 and the pick collapses to the raw window
/// (41.67) instead of the bandwidth regime's W = 8.
#[test]
fn roofline_guard_shrinks_the_compute_bound_window() {
    let mut inp = inputs(0.9, false);
    inp.traffic.flops_per_token = 60.0e9;
    let pick = pick_window(&inp);
    assert_eq!(pick.w_cap, 1);
    assert!(close(pick.gain, 41.667, 0.5), "got {}", pick.gain);
}

/// The §11.2 regime anchors, computed through the crate's own helpers
/// from the plan constants (the independent values are in this file's
/// header doc): conservative tree W=4 α=0.7 ρ=0 → 59.17 (plan: 58),
/// expected tree W=8 α=0.9 ρ=0.35 → 111.97 (plan: 110), copy W=16
/// α=0.94 ρ=0.35 → 139.31 (plan: 148, within its ±5 % framing).
#[test]
fn plan_throughput_anchors_reproduce() {
    let traffic = TrafficModel::default();
    let gain = |w: usize, alpha: f32, rho: f32| {
        let bytes =
            traffic.dense_bytes + traffic.routed_bytes * union_multiplier(w, rho, N_EXPERTS, TOP_K);
        let time = (bytes * traffic.overhead / traffic.bandwidth_bps)
            .max(traffic.flops_per_token * w as f32 / traffic.flops_ceiling);
        e_committed(w, alpha) / time
    };
    let tree_w4 = gain(4, 0.7, 0.0);
    let tree_w8 = gain(8, 0.9, 0.35);
    let copy_w16 = gain(16, 0.94, 0.35);
    assert!(close(tree_w4, 59.174, 0.5), "got {tree_w4}");
    assert!(close(tree_w8, 111.972, 0.5), "got {tree_w8}");
    assert!(close(copy_w16, 139.310, 1.0), "got {copy_w16}");
    assert!(
        (41.0..43.0).contains(&gain(1, 0.0, 0.0)),
        "the raw W=1 anchor is §11.1's ≈42 tok/s"
    );
}

/// E semantics: an iteration always commits its correction (E(0) = 1);
/// α = 0 accepts no drafts (E(W, 0) = 1); α = 1 accepts the full
/// window (E(W, 1) = W); the §11.2 formula holds in between.
#[test]
fn e_committed_edge_semantics() {
    assert_eq!(e_committed(0, 0.9), 1.0);
    assert_eq!(e_committed(8, 0.0), 1.0);
    assert_eq!(e_committed(8, 1.0), 8.0);
    assert!(close(e_committed(4, 0.7), 2.533, 1e-3));
    assert!(close(e_committed(16, 0.94), 10.473_8, 1e-3));
}

/// The union multiplier (§7.1): m(1) = 1 (one token's Top-8 read),
/// ρ = 0 recovers `m_ind`, ρ = 1 collapses to 1, and the plan's W=6
/// conservative multiplier is 5.55.
#[test]
fn union_multiplier_matches_the_plan_model() {
    assert!(close(union_multiplier(1, 0.0, N_EXPERTS, TOP_K), 1.0, 1e-5));
    assert!(close(
        union_multiplier(6, 0.0, N_EXPERTS, TOP_K),
        5.553,
        1e-2
    ));
    assert!(close(union_multiplier(6, 1.0, N_EXPERTS, TOP_K), 1.0, 1e-5));
}
