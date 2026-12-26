//! Row 3 recorded-trace measurement bench (`docs/ARCHITECTURE.md` §12,
//! Days 9–12): "measure ρ and α-proxy on recorded agent traces" — the
//! offline D12 job's full cycle over one recorded agent session:
//! record the session into a `.ktrc` artifact, read it back, and run
//! both measurement halves (ρ over the recorded routing events; the
//! §7.4 α-proxy over the recorded tokens, via the §7.2 n-gram replay).
//!
//! The plan sets no µs gate on this measurement — it is an offline
//! job (the 50–300 µs §6 budget binds the *live* gap step, whose pick
//! is benched in `kestreld::window_pick`) — so this bench pins the
//! cost honestly instead: per-phase wall time and the per-position
//! replay cost over the §12 protocol's trace scale (10k committed
//! tokens), at the plan's 2²²-slot index geometry. The measurement's
//! outputs (measured ρ, per-span α, the D12 `W_max` band, the §11.2
//! expected commitment at the measured α) are printed so a trace
//! review reads the decision, not just the cost.
//!
//! Run with `cargo test -p kestrel-core --bench alpha_proxy`.

use std::time::Instant;

use kestrel_core::ModelConfig;
use kestrel_core::controller::{AlphaProxyInputs, e_committed, measure_recorded_trace};
use kestrel_core::forward::{RoutingEvent, RoutingTraceRecorder};
use kestrel_core::trace::{RecordedTrace, SpanKind};

const TOKENS: usize = 10_000;
const ITERS: usize = 100;

fn percent(sorted: &mut [u128], p: f64) -> f64 {
    sorted.sort_unstable();
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    sorted[idx] as f64 / 1_000.0
}

/// Splitmix64 corpus generator (the `row2_forward_gate` convention).
struct Corpus(u64);

impl Corpus {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn token(&mut self, vocab: u32) -> u32 {
        (self.next() % u64::from(vocab)) as u32
    }
}

/// A §12-protocol-shaped agent session: system prompt, free prose,
/// JSON-ish structured turns with local repetition, and repo-file
/// blocks re-emitted verbatim (the exact-copy spans).
fn agent_corpus() -> (Vec<u32>, Vec<SpanKind>) {
    let mut c = Corpus(0x5eed_beef);
    let mut tokens = Vec::with_capacity(TOKENS);
    let mut spans = Vec::with_capacity(TOKENS);
    let push_block =
        |tokens: &mut Vec<u32>, spans: &mut Vec<SpanKind>, block: &[u32], kind: SpanKind| {
            for &t in block {
                tokens.push(t);
                spans.push(kind);
            }
        };
    // System prompt + prose (unique).
    for _ in 0..2_048 {
        tokens.push(c.token(1 << 30));
        spans.push(SpanKind::Free);
    }
    // The repo file (structured), kept for a later verbatim re-emission.
    let repo_file: Vec<u32> = (0..2_048).map(|_| c.token(1 << 30)).collect();
    push_block(&mut tokens, &mut spans, &repo_file, SpanKind::Structured);
    // JSON-ish tool calls: a 4-token cycle (heavy local repetition).
    while tokens.len() < TOKENS - 2_048 {
        for i in 0..64usize {
            tokens.push(1000 + (i % 4) as u32);
            spans.push(SpanKind::Structured);
        }
        for _ in 0..64 {
            tokens.push(c.token(1 << 30));
            spans.push(SpanKind::Free);
        }
    }
    // Re-emit the repo file verbatim (the §7.2.1 span).
    push_block(&mut tokens, &mut spans, &repo_file, SpanKind::Structured);
    tokens.truncate(TOKENS);
    spans.truncate(TOKENS);
    (tokens, spans)
}

/// Layer-0 routing events, one per position (the Days 4–8 record the
/// ρ half consumes; the bench prices the measurement, so the
/// selections are fixture data).
fn synth_events(n: usize, n_experts: usize) -> RoutingTraceRecorder {
    let mut c = Corpus(0x0707_07ee);
    let events = (0..n)
        .map(|i| RoutingEvent {
            layer: 0,
            pos: i as u32,
            selections: vec![
                (c.token(n_experts as u32), 0.4),
                (c.token(n_experts as u32), 0.3),
            ],
        })
        .collect();
    RoutingTraceRecorder::from_events(events)
}

fn main() {
    let config = ModelConfig::for_test();
    let (tokens, spans) = agent_corpus();
    let recorder = synth_events(tokens.len(), config.n_experts);
    let trace = RecordedTrace::record(&config, &tokens, &spans, &recorder);
    let inputs = AlphaProxyInputs::default();
    let dir = std::env::temp_dir().join(format!("kestrel-bench-alpha-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("bench.ktrc");

    let mut record_us = Vec::with_capacity(ITERS);
    let mut read_us = Vec::with_capacity(ITERS);
    let mut measure_us = Vec::with_capacity(ITERS);
    let mut last = None;
    for _ in 0..ITERS {
        let t0 = Instant::now();
        trace.write(&path).expect("write .ktrc");
        let t1 = Instant::now();
        let loaded = RecordedTrace::read(&path).expect("read .ktrc");
        let t2 = Instant::now();
        let report =
            measure_recorded_trace(&loaded, 4, &config, &inputs).expect("measure recorded trace");
        let t3 = Instant::now();
        record_us.push((t1 - t0).as_micros());
        read_us.push((t2 - t1).as_micros());
        measure_us.push((t3 - t2).as_micros());
        last = Some(report);
    }
    let kib = std::fs::metadata(&path).map_or(0, |m| m.len() / 1024);
    let _ = std::fs::remove_dir_all(&dir);
    let report = last.expect("measured");

    // The measurement must have measured: both halves over the full
    // recorded session (the plan's D12 decision consumes the ρ half).
    assert!(report.rho.windows > 0, "ρ measured");
    assert!(report.alpha.positions > 0, "α measured");
    assert_eq!(
        usize::try_from(report.alpha.positions).unwrap_or(0),
        tokens.len() - 3,
        "every position with a continuation was scored (2..len-1)"
    );

    println!(
        "recorded agent trace: {} tokens, {} routing events, .ktrc {} KiB",
        tokens.len(),
        recorder.len(),
        kib
    );
    println!(
        "record+write: p50 {:.1} µs  p99 {:.1} µs",
        percent(&mut record_us, 0.50),
        percent(&mut record_us, 0.99)
    );
    println!(
        "read back:    p50 {:.1} µs  p99 {:.1} µs",
        percent(&mut read_us, 0.50),
        percent(&mut read_us, 0.99)
    );
    let per_position_ns =
        percent(&mut measure_us, 0.50) * 1_000.0 / f64::from(report.alpha.positions);
    println!(
        "measure (ρ + α): p50 {:.1} µs  p99 {:.1} µs  ({per_position_ns:.0} ns/position over the {}-slot §7.2 replay)",
        percent(&mut measure_us, 0.50),
        percent(&mut measure_us, 0.99),
        inputs.ngram_slots
    );
    println!(
        "measured: ρ {:.3} → D12 W_max {}; α_ngram {:.3} (structured {:.3} / free {:.3}, {} / {} drafted), copy positions {}, longest verbatim span {}",
        report.rho.rho_mean,
        report.decision.w_cap,
        report.alpha.alpha_ngram,
        report.alpha.alpha_structured,
        report.alpha.alpha_free,
        report.alpha.structured_drafted,
        report.alpha.free_drafted,
        report.alpha.copy_positions,
        report.alpha.longest_copy_span,
    );
    // The §11.2 commitment the §7.4 controller prices with the
    // measured α — the quantity the row's tok/s gates scale.
    let e = e_committed(4, report.alpha.alpha_ngram.max(1e-6));
    println!("E(W=4, α_measured) = {e:.2} committed tokens/verify");
}
