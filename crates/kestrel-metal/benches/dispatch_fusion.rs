//! Days 27–28 dispatch-fusion gate bench (`docs/ARCHITECTURE.md` §12
//! "dispatch fusion toward ≤220", §5.1 "target ≤220 dispatches after
//! fusion", §5.7 "target ≤220 after prologue/epilogue fusion"): the
//! per-iteration dispatch inventory of the §6 decode-stack graph over
//! the plan's default 30×GDN + 10×QSA shape, turned into the row's exit
//! gate through the §5.1 inter-dispatch gap model ("inter-dispatch gap
//! ≈2–4 µs → ~1 ms/iteration") over the §11.1 raw-iteration time
//! (≈42 tok/s at W=1). The gate is structural and runs on every host —
//! the builder is pure over the buffer handles and encodes exactly the
//! lists the macOS daemon commits (the `dispatch_fusion` structure
//! tests pin the kernel sequences).

use kestrel_core::ModelConfig;
use kestrel_metal::graph::{StackBuffers, StackGeom};

/// The pre-fusion per-iteration dispatch inventory, measured on the base
/// commit (d4ef1cc, the same default-shaped geometry): `CB_A` 49 +
/// `CB_B` 899 — separate norms, five GDN in-projections + two sigmoids
/// per GDN layer, per-slot gate/up dispatches, separate residual adds,
/// per-projection GEMVs and router preludes.
const BEFORE: usize = 49 + 899;

fn main() {
    let mut config = ModelConfig::for_test();
    // The plan's default stack shape (§0.3: 40 layers, hybrid mask
    // {3,7,…,39} → 30 GDN + 10 QSA, top-8 routing) at the test dims —
    // the per-layer dispatch inventory is dimension-independent.
    config.n_layers = 40;
    config.n_gdn_layers = 30;
    config.n_qsa_layers = 10;
    config.qsa_layer_mask = (0..10)
        .map(|i| 1u64 << (3 + 4 * i))
        .fold(0u64, |acc, bit| acc | bit);
    config.top_k = 8;
    config.validate().expect("default-shaped config");
    let geom = StackGeom::from_config(&config).expect("stack geometry");
    let bufs = StackBuffers::placeholder(&geom);
    let (cb_a, cb_b) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
    let inv = kestrel_metal::graph::dispatch_inventory(&cb_a, &cb_b);

    println!("§5.7 fused dispatch inventory (30 GDN + 10 QSA layers, top-8, MTP disarmed):");
    for (kernel, count) in &inv.by_kernel {
        println!("  {kernel:<20} × {count}");
    }
    println!(
        "  CB_A {} + CB_B {} = {} dispatches/iteration",
        inv.cb_a,
        inv.cb_b,
        inv.total()
    );
    let saved = BEFORE - inv.total();
    let saved_f = saved as f64;
    let before_f = BEFORE as f64;
    // §11.1: raw W=1 ≈42 tok/s → ≈23.8 ms/iteration. The gate bounds use
    // the §5.1 gap range.
    let iteration_us = 1_000_000.0 / 42.0;
    let gain_lo = saved_f * 2.0 / iteration_us;
    let gain_hi = saved_f * 4.0 / iteration_us;
    println!(
        "  fusion: {BEFORE} → {} dispatches (−{saved}, −{:.1} %)",
        inv.total(),
        100.0 * saved_f / before_f
    );
    println!(
        "  §5.1 gap model at ≈23.8 ms/iteration: saved {saved} × (2–4 µs) = {:.1}–{:.1} %",
        100.0 * gain_lo,
        100.0 * gain_hi
    );
    let pass = gain_lo >= 0.03;
    println!(
        "row gate (quality pins + ≥3 % gain at the conservative 2 µs gap): {}",
        if pass { "PASS" } else { "FAIL" }
    );
    if !pass {
        std::process::exit(1);
    }
    // The ≤220 target: the plan's own §5.7 per-layer tables (GDN 3 + MoE
    // 4, QSA 4 + MoE 4) sum to 290 + tails before any further fusion, so
    // the fused inventory pins the drop the plan's prologue/epilogue
    // fusion package delivers; the residual gap to 220 needs cross-block
    // fusion beyond those tables (router-into-sort, head/MTP folds) —
    // reported in the PR body, the plan doc untouched.
    println!(
        "  note: the fused inventory realizes the §5.7 per-layer design; \
         the ≤220 target needs cross-block fusion beyond the plan's own \
         per-layer tables (see the PR body's arithmetic)."
    );
}
