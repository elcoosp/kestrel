//! Runnable demo of the §12 Days 27–28 dispatch-fusion seam (the row's
//! fourth noun) through the pure graph builder the daemon encodes:
//!
//! 1. the fused per-iteration dispatch inventory — the §5.7 blocks after
//!    the plan's prologue/epilogue fusion (§5.4 `gdn_inproj`, the fused
//!    slot `moe_gate_up_silu`, the §5.3 residual fold
//!    `moe_down_residual`, the §5.2 norm folds, the projected
//!    `qkv_rope_append`) — printed per kernel with the grids the static
//!    ICBs bake;
//! 2. the row's exit-gate arithmetic: the pre-fusion inventory (948
//!    dispatches on the base commit) vs the fused one, priced through
//!    the §5.1 inter-dispatch gap model ("inter-dispatch gap ≈2–4 µs")
//!    over the §11.1 raw-iteration time (≈42 tok/s at W=1) against the
//!    ≥3 % gain gate.
//!
//! The builder is pure over the buffer handles, so this runs on every
//! host; the macOS device tests dispatch the same lists through real
//! Metal against the CPU oracle.
//!
//! ```sh
//! cargo run -p kestreld --example dispatch_fusion
//! ```

use kestrel_core::ModelConfig;
use kestrel_metal::graph::{StackBuffers, StackGeom};

/// The pre-fusion per-iteration dispatch inventory, measured on the base
/// commit (d4ef1cc, the same default-shaped geometry): `CB_A` 49 +
/// `CB_B` 899.
const BEFORE: usize = 948;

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

    println!("§5.7 fused decode-stack inventory (40 layers: 30 GDN + 10 QSA, top-8):");
    println!(
        "  `CB_A` {} dispatches (embed + the layers 0..2 blocks)",
        inv.cb_a
    );
    println!(
        "  `CB_B` {} dispatches (engram prologue + layers 2..N + the §5.6 head)",
        inv.cb_b
    );
    println!("  per-kernel histogram:");
    for (kernel, count) in &inv.by_kernel {
        println!("    {kernel:<20} × {count}");
    }

    let saved = BEFORE - inv.total();
    let saved_f = saved as f64;
    let iteration_us = 1_000_000.0 / 42.0;
    println!("§5.1 gap model over the fusion (§11.1 raw W=1 ≈42 tok/s → ≈23.8 ms/iteration):");
    println!(
        "  {BEFORE} → {} dispatches/iteration (−{saved}, −{:.1} %)",
        inv.total(),
        100.0 * saved_f / (BEFORE as f64)
    );
    println!(
        "  saved {saved} dispatches × the §5.1 gap (2–4 µs) = {:.1}–{:.1} % of the iteration \
         — the row's ≥3 % gain gate {} at the conservative bound",
        100.0 * saved_f * 2.0 / iteration_us,
        100.0 * saved_f * 4.0 / iteration_us,
        if saved_f * 2.0 / iteration_us >= 0.03 {
            "passes"
        } else {
            "fails"
        }
    );
    println!(
        "  note: the fused inventory realizes the §5.7 per-layer design (GDN 3+MoE 4, \
         QSA 4+MoE 4 = 290 + tails before further fusion); the ≤220 target needs \
         cross-block fusion beyond the plan's own tables — see the PR body."
    );
}
