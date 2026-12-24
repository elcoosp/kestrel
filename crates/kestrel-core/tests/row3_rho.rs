//! Row 3 slice 1 tests (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! "measure ρ and α-proxy on recorded agent traces" and §5.3's
//! expert-major `route_select_sort` (counting sort into expert-major
//! lists, unique experts `U ≤ 9·W`, shared expert always last).
//! Decision gate (D12): ρ<0.2 → cap `W_max`=4; ρ≥0.35 → proceed at 8.

use kestrel_core::ModelConfig;
use kestrel_core::controller::{
    estimate_rho, expected_unique_experts, measure_trace, route_select_sort, w_cap_decision,
};
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

/// §5.3: (node, expert) pairs sorted into expert-major lists, one group
/// per unique expert in ascending expert order, shared expert last.
#[test]
fn row3_route_select_sort_groups_by_expert() {
    // 3 nodes × top-2, deliberately overlapping: expert 3 shared by all.
    let nodes = vec![
        vec![(3u32, 0.5f32), (1u32, 0.5f32)],
        vec![(3u32, 0.6f32), (2u32, 0.4f32)],
        vec![(3u32, 0.7f32), (0u32, 0.3f32)],
    ];
    let groups = route_select_sort(&nodes, 8, 4);
    assert_eq!(groups.unique_experts, 4, "experts 0,1,2,3 + shared");
    let ids: Vec<u32> = groups.groups.iter().map(|(e, _)| *e).collect();
    assert_eq!(ids, vec![0, 1, 2, 3, 8], "ascending experts, shared 8 last");
    let shared = &groups.groups[4].1;
    assert_eq!(shared.len(), 3, "shared expert covers every node");
    let e3 = &groups.groups[3].1;
    assert_eq!(e3.len(), 3, "expert 3 selected by all three nodes");
    assert!((e3.iter().map(|(_, w)| w).sum::<f32>() - 1.8).abs() < 1e-5);
}

/// §7.1: ρ endpoints. Perfect overlap (every node identical) → ρ=1;
/// statistically independent routing → ρ≈0.
#[test]
fn row3_rho_endpoints() {
    let cfg = ModelConfig::for_test();
    // Perfect overlap: all four nodes pick the same two experts.
    assert!((estimate_rho(cfg.top_k, 4, &cfg) - 1.0).abs() < 1e-6);
    // Independent routing: U at exactly the §7.1 expectation → ρ = 0.
    // (top_k=4 of 8 experts, W=3: U = 8·(1−0.5³) = 7, exactly integral.)
    let mut cfg2 = cfg.clone();
    cfg2.top_k = 4;
    let u_ind = expected_unique_experts(3, cfg2.n_experts, cfg2.top_k).round() as usize;
    assert_eq!(u_ind, 7, "8·(1−0.5³) = 7");
    assert!(
        (estimate_rho(u_ind, 3, &cfg2)).abs() < 1e-5,
        "independent → ρ≈0"
    );
    // W=1 is trivially ρ = 1 (no union to grow).
    assert!((estimate_rho(2, 1, &cfg) - 1.0).abs() < 1e-6);
}

/// §7.1: the expected-union model `m_ind(W)` matches the plan's table
/// values (256 experts, top-8): `m_ind(1)`=1.0, `m_ind(2)`≈1.97, `m_ind(5)`≈4.70.
#[test]
fn row3_expected_union_matches_plan_table() {
    let (n_experts, top_k) = (256usize, 8usize);
    let m = |w: usize| expected_unique_experts(w, n_experts, top_k) / top_k as f32;
    assert!((m(1) - 1.0).abs() < 1e-4);
    assert!((m(2) - 1.97).abs() < 0.02, "m_ind(2) = {}", m(2));
    assert!((m(5) - 4.70).abs() < 0.05, "m_ind(5) = {}", m(5));
}

/// D12 decision: ρ<0.2 caps `W_max` at 4; ρ≥0.35 proceeds at 8.
#[test]
fn row3_w_cap_decision() {
    assert_eq!(w_cap_decision(0.0), 4);
    assert_eq!(w_cap_decision(0.19), 4);
    assert_eq!(w_cap_decision(0.34), 4);
    assert_eq!(w_cap_decision(0.35), 8);
    assert_eq!(w_cap_decision(1.0), 8);
}

/// End-to-end: prefill a real corpus through the M1 forward, then
/// measure ρ and the W-cap decision from the recorded traces — the
/// observable Days 9–12 behavior.
#[test]
fn row3_trace_to_rho_decision() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    let tokens: Vec<u32> = (0..2048u32)
        .map(|i| (i * 37 + 11) % u32::try_from(config.vocab).unwrap_or(1))
        .collect();
    let mut state = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    state
        .prefill(&weights, &tokens, Some(&mut trace))
        .expect("prefill");

    let report = measure_trace(&trace, 4, &config);
    assert!(report.windows > 0, "sliding windows measured");
    assert!((0.0..=1.0).contains(&report.rho_mean), "rho in [0,1]");
    assert!(
        (0.0..=config.n_experts as f32).contains(&report.m_est),
        "m_est is an expert count"
    );
    let cap = w_cap_decision(report.rho_mean);
    assert!(cap == 4 || cap == 8);
    println!(
        "row3: windows {} rho_mean {:.3} m_est {:.2} → W_max {}",
        report.windows, report.rho_mean, report.m_est, cap
    );
}
