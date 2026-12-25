//! `ExactCopy` W=16 (`docs/ARCHITECTURE.md` §12 Days 17–20, the row's
//! "`ExactCopy` W=16 linear variant" noun): the §7.2.1 long-span mode —
//! "When a unique 4-gram match occurs inside an active Tier 1 file
//! during an edit/diff span (and `α_ngram > 0.85`), `tree_build` emits
//! a **linear 16-token chain** (no tree branching, `d_mtp = 0`)" — and
//! the §7.3 topology line "Linear Exact-Copy Chain (`W = 16`):
//! Triggered exclusively on high-confidence 4-gram Tier 1 file
//! matches; linear causal mask, zero branching overhead".
//!
//! These tests pin the decision layer the daemon's `tree_build` consumes:
//! the linear chain shape (a degenerate [`DraftTree`] the §7.5 walk
//! already verifies), the window/governor caps, the build-time grammar
//! prune (§7.3 "The gap thread prunes grammar-invalid nodes"), and the
//! §7.4 per-source α EMA whose `α_ngram > 0.85` gate arms the trigger.

use kestrel_core::tree::{EXACT_COPY_ALPHA_GATE, EXACT_COPY_W, SourceAlpha, exact_copy_chain};

/// Identity grammar stepper: every token is legal, the DFA state never
/// moves (the no-grammar case the daemon models with a pass-through).
fn identity_step() -> impl FnMut(u32, u32) -> Option<u32> {
    |_, state| Some(state)
}

/// The §7.3 shape: "a linear 16-token chain" under the `W = 16` window —
/// root plus up to [`EXACT_COPY_W`] - 1 drafted continuations, each node
/// the single child of its predecessor (no branching, `d_mtp = 0`).
#[test]
fn exact_copy_chain_builds_the_linear_w16_window() {
    // 20 verbatim continuations available; the W=16 window drafts the
    // first 15 (root + 15 = 16 nodes).
    let copy: Vec<u32> = (100..120).collect();
    let tree = exact_copy_chain(7, 0, &copy, EXACT_COPY_W, &mut identity_step())
        .expect("a 20-token copy fills the W=16 window");
    assert_eq!(tree.len(), EXACT_COPY_W, "root plus 15 drafted tokens");
    for idx in 0..tree.len() {
        let node = tree.node(idx).expect("node in range");
        assert_eq!(
            node.depth,
            u8::try_from(idx).unwrap_or(u8::MAX),
            "linear depth"
        );
        if idx == 0 {
            assert_eq!(node.parent, None, "the root is the last committed token");
            assert_eq!(node.token, 7);
        } else {
            assert_eq!(
                node.parent,
                Some(idx - 1),
                "each node chains to its predecessor"
            );
            assert_eq!(node.token, copy[idx - 1], "verbatim copy order");
        }
    }
    assert_eq!(tree.children(0).len(), 1, "no branching");
    assert_eq!(tree.children(1).len(), 1, "no branching");
}

/// The window cap binds twice: the §7.3 `W = 16` topology and the
/// governor's window (`w_cap` — the §3.1 thermal de-rate binds the
/// exact-copy window like the tree window).
#[test]
fn exact_copy_chain_caps_at_the_window_and_the_governor() {
    let copy: Vec<u32> = (200..220).collect();
    let tree = exact_copy_chain(1, 0, &copy, 10, &mut identity_step())
        .expect("a 20-token copy fills a 10-node window");
    assert_eq!(tree.len(), 10, "the governor's window caps the chain");
    let tree = exact_copy_chain(1, 0, &copy, 4, &mut identity_step())
        .expect("the thermal cap still leaves a draftable chain");
    assert_eq!(tree.len(), 4, "the §3.1 thermal W_max de-rate binds");
    assert!(exact_copy_chain(1, 0, &copy, 1, &mut identity_step()).is_none());
}

/// §7.3 build-time prune: a token the DFA cannot step never enters the
/// chain — the linear chain truncates at the first invalid token (a
/// linear chain cannot skip a node), so every node carries a DFA state
/// the walk's masks can key on.
#[test]
fn exact_copy_chain_prunes_grammar_invalid_tokens() {
    // The grammar rejects the fifth drafted token: root + 4 legal
    // continuations survive.
    let copy: Vec<u32> = (300..310).collect();
    let mut stepped: Vec<u32> = Vec::new();
    let mut step = |token: u32, state: u32| -> Option<u32> {
        stepped.push(token);
        if token == 304 { None } else { Some(state + 1) }
    };
    let tree = exact_copy_chain(1, 0, &copy, EXACT_COPY_W, &mut step)
        .expect("four legal continuations chain");
    assert_eq!(tree.len(), 5, "the chain truncates at the invalid token");
    assert_eq!(stepped.len(), 5, "stepping stops at the prune");
    for idx in 1..tree.len() {
        let node = tree.node(idx).expect("node in range");
        assert_eq!(
            node.dfa_state,
            u32::try_from(idx).unwrap_or(u32::MAX),
            "stepped state"
        );
    }
}

/// No trigger without draftable tokens: an empty copy, or a grammar
/// that rejects the very first continuation, leaves `tree_build` on the
/// hybrid-tree path.
#[test]
fn exact_copy_chain_needs_draftable_tokens() {
    assert!(exact_copy_chain(1, 0, &[], EXACT_COPY_W, &mut identity_step()).is_none());
    let mut reject_all = |token: u32, state: u32| -> Option<u32> {
        let _ = (token, state);
        None
    };
    assert!(exact_copy_chain(1, 0, &[9, 9, 9], EXACT_COPY_W, &mut reject_all).is_none());
}

/// The §7.4 per-source α EMA and the §7.2.1 arm gate: "and
/// `α_ngram > 0.85`". Seeded at the neutral prior, four fully accepted
/// iterations (the same weight-0.3 EMA the §7.4 `m_est` uses) cross the
/// gate; rejected drafts drop it back out.
#[test]
fn alpha_ema_gates_the_exact_copy_trigger() {
    let mut alpha = SourceAlpha::new();
    assert_eq!(alpha.value(), 0.5, "the neutral prior");
    assert!(!alpha.over_gate(), "the gate is measured, not assumed");
    // Iterations that offer no draft nodes observe nothing (no source
    // evidence either way).
    alpha.observe(0, 0);
    assert_eq!(alpha.value(), 0.5, "an empty iteration is not evidence");
    // Four fully accepted iterations: 0.5 → 0.65 → 0.755 → 0.8285 →
    // 0.87995 > 0.85.
    for k in 1..4 {
        alpha.observe(6, 6);
        assert!(!alpha.over_gate(), "observation {k} stays under the gate");
    }
    alpha.observe(6, 6);
    assert!(
        alpha.value() > EXACT_COPY_ALPHA_GATE,
        "the fourth perfect observation crosses α_ngram > 0.85"
    );
    // A rejected draft source loses the arm immediately.
    alpha.observe(0, 6);
    assert!(!alpha.over_gate(), "rejections disarm the trigger");
    // A budget-truncated walk that accepted everything it could still
    // counts as full acceptance.
    alpha.observe(2, 2);
    assert!(alpha.value() > 0.5, "partial offers still update the EMA");
}
