//! §7.4 cost-aware node pruning tests (`docs/ARCHITECTURE.md` §12
//! Days 17–20, the row's "cost-aware controller" noun, second rule):
//! "**Cost-aware pruning:** prefer nodes whose parents were accepted
//! often; drop leaf nodes whose expected expert-union contribution
//! exceeds their expected accept value."
//!
//! The history keys a draft node's own token path with its acceptance
//! outcome, so a leaf's expected accept value is its parent path's
//! rate and the preference key is the same quantity. The pins
//! recompute the decision boundary from the plan's own quantities —
//! the §7.1 union multiplier's marginal `Δm`, the §0.3 routed bytes
//! `R`, the §11 roofline guard and the §11.1 raw iteration the
//! acceptance saves — through the crate's public helpers, so the
//! policy and the pins cannot drift apart.

use kestrel_core::{NodeAcceptance, PruneInputs, TrafficModel, leaf_admitted, union_multiplier};

/// Plan geometry for the boundary math (the §7.4 constants).
const N_EXPERTS: usize = 256;
const TOP_K: usize = 8;
const RHO: f32 = 0.0;

fn inputs() -> PruneInputs {
    PruneInputs {
        traffic: TrafficModel::default(),
        rho: RHO,
        n_experts: N_EXPERTS,
        top_k: TOP_K,
    }
}

/// The admission boundary at window `w`: the leaf is worth drafting
/// iff its expected accept value (its parent path's acceptance rate,
/// times the §11.1 raw iteration it saves) covers the marginal union
/// cost (the §7.1 `Δm` routed bytes under the §11 roofline guard).
fn admits(alpha_parent: f32, window: usize) -> bool {
    let t = TrafficModel::default();
    let m_next = union_multiplier(window + 1, RHO, N_EXPERTS, TOP_K);
    let m_cur = union_multiplier(window, RHO, N_EXPERTS, TOP_K);
    let cost = (t.routed_bytes * (m_next - m_cur) * t.overhead / t.bandwidth_bps)
        .max(t.flops_per_token / t.flops_ceiling);
    let value = alpha_parent * (t.dense_bytes + t.routed_bytes) * t.overhead / t.bandwidth_bps;
    value >= cost
}

/// The neutral prior (0.5, the repo's EMA convention) admits: at the
/// plan constants the boundary sits at α ≈ 0.27 (≈6.5 ms of marginal
/// union against the ≈23.9 ms raw iteration).
#[test]
fn the_neutral_prior_admits_a_leaf() {
    let inputs = inputs();
    let history = NodeAcceptance::new();
    assert!(
        leaf_admitted(&[7], 1, &inputs, &history),
        "an unmeasured parent path drafts (boundary ≈0.27)"
    );
    // The pin agrees with the boundary formula at every small window.
    for w in 1..8usize {
        assert_eq!(
            leaf_admitted(&[7], w, &inputs, &history),
            admits(0.5, w),
            "window {w}"
        );
    }
}

/// Repeated rejections at a parent path drive its rate below the
/// boundary: the leaf is dropped — "drop leaf nodes whose expected
/// expert-union contribution exceeds their expected accept value".
#[test]
fn rejected_parents_lose_their_leaves() {
    let inputs = inputs();
    let mut history = NodeAcceptance::new();
    let parent = [7u32, 11];
    for _ in 0..6 {
        history.observe(&parent, false);
    }
    let alpha = history.acceptance_of(&parent);
    assert!(
        alpha < 0.2,
        "six rejections drive the EMA under the boundary ({alpha})"
    );
    assert_eq!(
        leaf_admitted(&parent, 1, &inputs, &history),
        admits(alpha, 1),
        "the policy is the boundary formula"
    );
    assert!(
        !leaf_admitted(&parent, 1, &inputs, &history),
        "the rejected parent's leaf is dropped"
    );
}

/// Acceptances lift the rate toward the admit side — "prefer nodes
/// whose parents were accepted often": the parent path's rate is the
/// preference key the builder orders the frontier by.
#[test]
fn accepted_parents_rank_first() {
    let mut history = NodeAcceptance::new();
    let hot = [1u32, 2];
    let cold = [3u32, 4];
    history.observe(&hot, true);
    history.observe(&hot, true);
    history.observe(&cold, false);
    assert!(
        history.acceptance_of(&hot) > history.acceptance_of(&cold),
        "the accepted parent outranks the rejected one"
    );
    // Unknown paths sit at the neutral prior.
    assert_eq!(history.acceptance_of(&[9, 9]), 0.5);
}

/// "Nothing anonymous grows" (Axiom 2): the history is bounded —
/// inserting past the cap evicts the oldest paths, so a long session
/// cannot grow the map without limit.
#[test]
fn the_history_is_bounded() {
    let mut history = NodeAcceptance::new();
    let cap = history.capacity();
    for i in 0..(cap + 64) {
        let path = [u32::try_from(i).unwrap_or(u32::MAX)];
        history.observe(&path, true);
    }
    assert_eq!(history.len(), cap, "the map never exceeds its cap");
    // The oldest entries were evicted; the newest survive.
    let oldest = [0u32];
    let newest = [u32::try_from(cap + 63).unwrap_or(u32::MAX)];
    assert_eq!(
        history.acceptance_of(&oldest),
        0.5,
        "the oldest path is gone"
    );
    assert!(
        history.acceptance_of(&newest) > 0.5,
        "the newest path survived"
    );
}
