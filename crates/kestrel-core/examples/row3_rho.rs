//! Row 3 slice 1 example (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! record per-layer routing traces through the full hybrid forward,
//! group them expert-major (`route_select_sort`, §5.3), and measure the
//! expert-union overlap ρ that feeds the D12 `W_max` decision.
//!
//! ```sh
//! cargo run -p kestrel-core --example row3_rho
//! ```

use kestrel_core::ModelConfig;
use kestrel_core::controller::{measure_trace, route_select_sort};
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

fn main() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    let tokens: Vec<u32> = (0..2048u32)
        .map(|i| (i * 37 + 11) % u32::try_from(config.vocab).unwrap_or(1))
        .collect();

    // Forward with routing traces (the Days 4–8 seam this slice consumes).
    let mut state = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    state
        .prefill(&weights, &tokens, Some(&mut trace))
        .expect("prefill");

    // Expert-major grouping of one 4-node window (§5.3): each unique
    // expert streams once; shared expert (u32::MAX placeholder here)
    // would ride the same dispatch.
    let window: Vec<Vec<(u32, f32)>> = trace
        .events()
        .iter()
        .filter(|ev| ev.layer == 0)
        .take(4)
        .map(|ev| ev.selections.clone())
        .collect();
    let grouped = route_select_sort(&window, u32::MAX, config.n_experts);
    println!(
        "route_select_sort: {} nodes, U = {} unique experts (≤ top_k·W = {})",
        window.len(),
        grouped.unique_experts,
        config.top_k * window.len()
    );
    for (e, members) in &grouped.groups {
        println!("  expert {e}: {} node(s)", members.len());
    }

    // ρ measurement + D12 decision over the whole trace.
    let report = measure_trace(&trace, 4, &config);
    println!(
        "rho: {:.3} over {} windows (m_est {:.2} unique experts)",
        report.rho_mean, report.windows, report.m_est
    );
    println!(
        "D12 decision: ρ {} 0.35 → W_max {} ({})",
        if report.rho_mean < 0.35 { "<" } else { "≥" },
        report.w_cap,
        if report.w_cap == 8 {
            "proceed as modeled"
        } else {
            "conservative cap; weight MTP more"
        }
    );
}
