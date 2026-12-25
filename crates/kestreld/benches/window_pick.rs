//! Window-controller gap-share bench (`docs/ARCHITECTURE.md` §12,
//! Days 17–20, the row's "cost-aware controller" noun): the §7.4
//! pick — "Per iteration pick `(mode, W_cap, d_mtp)` among precompiled
//! ICB variants (`Tree W≤8`, `ExactCopy W=16`) to maximize gain" — is
//! the decision work one verify iteration adds to the §6 gap step.
//! The enumerated candidate set is the daemon's worst case: the full
//! tree sweep (`W ∈ 1..=8 × d ∈ 0..=3`, the governor's caps) plus the
//! armed §7.3 `W = 16` chain candidate, each evaluated under the §7.4
//! gain formula with the §11 roofline guard.
//!
//! Gate: **p99 < 50 µs** — the plan budgets the whole gap step at
//! 50–300 µs (§6), the same floor the other decision-layer benches pin
//! (n-gram insert+draft, tree build+walk); §7.4 itself budgets the
//! controller at "≈1 µs", so the pick must sit far inside the floor.
//! Run with `cargo test -p kestreld --bench window_pick` (also runs in
//! CI).

use std::time::Instant;

use kestrel_core::controller::{TrafficModel, WindowInputs, pick_window};

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    const ITERS: usize = 50_000;
    // The plan geometry (§0.3/§11) — 256 experts, Top-8, the §0.3 byte
    // split, the §11 roofline constants.
    let traffic = TrafficModel::default();
    // Sweep the α range the daemon's EMA actually traverses: from the
    // neutral prior (nothing accepted yet) through the §7.2.1 arm gate
    // to near-perfect acceptance, with the trigger armed on half the
    // iterations — every candidate in the §7.4 variant set gets hit.
    let alphas: [f32; 6] = [0.5, 0.65, 0.745, 0.85, 0.875, 0.94];
    let mut picks = Vec::with_capacity(ITERS);
    let mut modes = [0usize; 2];
    for i in 0..ITERS {
        let alpha = alphas[i % alphas.len()];
        let armed = i % 2 == 1;
        let inputs = WindowInputs {
            alpha_ngram: alpha,
            mtp_available: true,
            alpha_mtp: Some(alpha),
            mtp_kmax: 3,
            d_mtp_cap: 3,
            w_cap: 8,
            exact_copy_armed: armed,
            exact_copy_window: 16,
            rho: 0.0,
            rho_copy: 0.5,
            n_experts: 256,
            top_k: 8,
            traffic,
        };
        let start = Instant::now();
        let pick = pick_window(&inputs);
        picks.push(start.elapsed().as_nanos());
        modes[usize::from(pick.mode.as_str() == "exact_copy")] += 1;
    }
    picks.sort_unstable();
    let p50 = percent(&picks, 0.50);
    let p90 = percent(&picks, 0.90);
    let p99 = percent(&picks, 0.99);
    println!("§7.4 window pick over the full candidate sweep, {ITERS} iterations:");
    println!("  pick    p50 {p50:>8.3} µs  p90 {p90:>8.3} µs  p99 {p99:>8.3} µs");
    println!(
        "  argmax: hybrid_tree {} ×, exact_copy {} × (armed half the sweep)",
        modes[0], modes[1]
    );
    println!("  gate p99 < 50 µs (the §6 gap floor; §7.4 budgets ≈1 µs)");
    assert!(
        p99 < 50.0,
        "window pick p99 {p99:.3} µs exceeds the 50 µs gap-share gate"
    );
    println!("gate PASS");
}
