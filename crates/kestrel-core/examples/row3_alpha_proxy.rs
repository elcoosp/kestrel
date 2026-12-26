//! Row 3 slice 2 example (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! the full "measure ρ **and α-proxy** on **recorded** agent traces"
//! cycle. An agent-like session (system prompt, free prose, JSON-ish
//! tool turns, one repo-file block re-emitted verbatim) is prefilled
//! through the real hybrid forward with per-layer routing traces (the
//! Days 4–8 seam), recorded into a `.ktrc` artifact, read back from
//! disk, and measured: the ρ half (expert-union overlap over the
//! recorded events), the α half (the §7.4 per-source acceptance proxy
//! over the recorded tokens, via the §7.2 n-gram replay — the same
//! insert/draft semantics the daemon's index and the `cpu_ref` oracle
//! use), and the D12 `W_max` decision the measurements feed.
//!
//! ```sh
//! cargo run -p kestrel-core --example row3_alpha_proxy
//! ```

use kestrel_core::ModelConfig;
use kestrel_core::controller::{AlphaProxyInputs, e_committed, measure_recorded_trace};
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};
use kestrel_core::trace::{RecordedTrace, SpanKind};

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

/// The session: prose + one "repo file" emitted verbatim twice (the
/// §7.2.1 edit/re-emission span) around JSON-ish tool-call turns.
fn agent_corpus(vocab: u32) -> (Vec<u32>, Vec<SpanKind>) {
    let mut c = Corpus(0x5eed_beef);
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    for _ in 0..512 {
        tokens.push(c.token(vocab));
        spans.push(SpanKind::Free);
    }
    let repo_file: Vec<u32> = (0..512).map(|_| c.token(vocab)).collect();
    for &t in &repo_file {
        tokens.push(t);
        spans.push(SpanKind::Structured);
    }
    for i in 0..256usize {
        tokens.push(vocab / 2 + (i % 4) as u32);
        spans.push(SpanKind::Structured);
    }
    for &t in &repo_file {
        tokens.push(t);
        spans.push(SpanKind::Structured);
    }
    (tokens, spans)
}

fn main() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    let (tokens, spans) = agent_corpus(u32::try_from(config.vocab).unwrap_or(1));

    // 1. The live seam: prefill the session through the real forward,
    //    recording per-layer routing traces (Days 4–8).
    let mut state = ForwardState::new(&config);
    let mut recorder = RoutingTraceRecorder::new();
    state
        .prefill(&weights, &tokens, Some(&mut recorder))
        .expect("prefill");

    // 2. Record the session into a .ktrc artifact.
    let trace = RecordedTrace::record(&config, &tokens, &spans, &recorder);
    let path = std::env::temp_dir().join(format!("kestrel-row3-alpha-{}.ktrc", std::process::id()));
    trace.write(&path).expect("write .ktrc");

    // 3. Read it back — the measurement consumes the recorded artifact.
    let loaded = RecordedTrace::read(&path).expect("read .ktrc");
    let _ = std::fs::remove_file(&path);
    println!(
        "recorded session: {} tokens ({} structured spans), {} routing events → {}",
        loaded.tokens().len(),
        loaded
            .spans()
            .iter()
            .filter(|s| **s == SpanKind::Structured)
            .count(),
        loaded.events().len(),
        path.display()
    );

    // 4. Measure: ρ + α-proxy + the D12 decision on the recorded trace.
    let report = measure_recorded_trace(&loaded, 4, &config, &AlphaProxyInputs::default())
        .expect("measure recorded trace");
    println!(
        "ρ = {:.3} over {} windows (m_est {:.2}) → D12 W_max {}{}",
        report.rho.rho_mean,
        report.rho.windows,
        report.rho.m_est,
        report.decision.w_cap,
        if report.decision.weight_mtp {
            " (ρ < 0.2: weight MTP more)"
        } else {
            ""
        }
    );
    println!(
        "α-proxy: n-gram α {:.3} (structured {:.3} over {} drafts, free {:.3} over {} drafts), mean accepted depth {:.2}",
        report.alpha.alpha_ngram,
        report.alpha.alpha_structured,
        report.alpha.structured_drafted,
        report.alpha.free_drafted,
        report.alpha.free_drafted,
        report.alpha.mean_accepted
    );
    println!(
        "§7.2.1 exact-copy: {} unique-4-gram positions, longest verbatim span {} tokens, α gate {}",
        report.alpha.copy_positions,
        report.alpha.longest_copy_span,
        if report.alpha.alpha_over_copy_gate {
            "armed (α > 0.85)"
        } else {
            "disarmed"
        }
    );
    let e = e_committed(4, report.alpha.alpha_ngram.max(1e-6));
    println!("§11.2 commitment at the measured α: E(W=4) = {e:.2} committed tokens/verify");
}
