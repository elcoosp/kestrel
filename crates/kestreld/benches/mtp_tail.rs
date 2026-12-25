//! MTP-tail verify bench (`docs/ARCHITECTURE.md` §12, Days 17–20, the
//! row's device half): the host-side cost one verify iteration's §7.2
//! source-2 `CB_B` tail adds beyond the numeric passes the GPU runs —
//! the fail-open verification every iteration performs against the
//! host oracle ([`kestrel_metal::cpu_ref::mtp_tail_cpu`], bitwise the
//! core chain's unmasked stages). The tail adds no decision-layer work
//! (the merge+walk share is the `mtp_draft` bench's; the pick's the
//! `window_pick` bench's): what it adds is the per-iteration stage
//! compare and the oracle recompute the fail-open convention charges —
//! numeric work, priced like the row-3 forward benches (reported, not
//! gated) with one gated exception: the stage-compare walk itself,
//! which rides every iteration at the §6 gap floor's scale.
//!
//! Gated: **compare-walk p99 < 50 µs** (the plan budgets the whole gap
//! step at 50–300 µs, §6, whose tight floor is 50 µs). The verify
//! geometry is the small reference model's (like-with-like with the
//! `mtp_draft` and `tree_verify` benches); the numeric report runs the
//! plan's `d_model` (§0.3). Run with `cargo test -p kestreld --bench
//! mtp_tail` (also runs in CI).

use std::time::Instant;

use kestrel_core::{ModelConfig, ModelWeights};
use kestrel_metal::cpu_ref::mtp_tail_cpu;

const ITERS: usize = 4_000;
const NUMERIC_ITERS: usize = 20;
const DEPTH: usize = 3;
/// The verify geometry is the small reference model's (the `mtp_draft`
/// and `tree_verify` benches pin the same share at the same vocab); the
/// numeric report runs the plan's `d_model` (§0.3).
const VOCAB: usize = 512;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    let mut config = ModelConfig::for_test();
    config.d_model = 2_048;
    config.vocab = VOCAB;
    let weights = ModelWeights::for_config(&config, 0xDA1);
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    numeric_reference(&weights, &hidden);
    verify_share();
}

/// Reference oracle chain (informational, not gated): the host
/// fail-open path's per-iteration cost at the plan's `d_model` — the
/// oracle recompute the daemon charges per verify iteration (the GPU
/// tail makes the passes themselves device-resident; this prices the
/// reference side, row-3 forward-bench scale).
fn numeric_reference(weights: &ModelWeights, hidden: &[f32]) {
    let mut numeric_ns = 0u128;
    for _ in 0..NUMERIC_ITERS {
        let start = Instant::now();
        let _ = mtp_tail_cpu(weights, hidden, DEPTH).expect("oracle chain");
        numeric_ns += start.elapsed().as_nanos();
    }
    let mean = f64::from(u128_to_u32_mean(numeric_ns, NUMERIC_ITERS)) / 1_000.0;
    println!(
        "  oracle chain at the plan's d_model (d = {DEPTH}): {mean:.3} ms/pass-triplet — \
         the fail-open reference the device tail verifies against (informational)"
    );
}

/// Mean nanoseconds per iteration, clamped to the report format's u32
/// µs range (the plan-geometry chain can exceed it; informational).
fn u128_to_u32_mean(total_ns: u128, iters: usize) -> u32 {
    let mean_ns = total_ns / u128::try_from(iters.max(1)).unwrap_or(1);
    u32::try_from(mean_ns / 1_000).unwrap_or(u32::MAX)
}

/// The gated share: the per-iteration stage-compare walk the fail-open
/// verification charges — fused hidden and full-head logits per pass
/// against the precomputed reference (the row-3 relative-tolerance
/// predicate). The oracle recompute at the reference geometry is
/// reported alongside (numeric work, debug-hostile — not gated).
fn verify_share() {
    let mut config = ModelConfig::for_test();
    config.mtp_kmax = DEPTH;
    let weights = ModelWeights::for_config(&config, 0xDA1);
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    let reference = mtp_tail_cpu(&weights, &hidden, DEPTH).expect("reference chain");
    let mut oracle_ns = 0u128;
    let mut verifies = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let start = Instant::now();
        let passes = mtp_tail_cpu(&weights, &hidden, DEPTH).expect("oracle chain");
        oracle_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        for (stage, want) in passes.iter().zip(&reference) {
            for (f, w) in stage.fused.iter().zip(&want.fused) {
                assert!((f - w).abs() <= 1e-3 * w.abs().max(1.0));
            }
            for (g, w) in stage.logits.iter().zip(&want.logits) {
                assert!((g - w).abs() <= 1e-3 * w.abs().max(1.0));
            }
        }
        verifies.push(start.elapsed().as_nanos());
    }
    let mut sorted = verifies.clone();
    sorted.sort_unstable();
    println!("MTP-tail verify share, {ITERS} iterations at d = {DEPTH}:");
    println!(
        "  oracle recompute (informational): mean {:.1} µs per chain",
        f64::from(u128_to_u32_mean(oracle_ns, ITERS)) / 1_000.0
    );
    println!(
        "  compare  p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs  (gate < 50 µs)",
        percent(&sorted, 0.50),
        percent(&sorted, 0.90),
        percent(&sorted, 0.99),
    );
    let p99 = percent(&sorted, 0.99);
    assert!(
        p99 < 50.0,
        "MTP-tail compare-walk p99 {p99} µs exceeds the 50 µs gap floor"
    );
}
