//! Row 3 slice 2 tests (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! "measure ρ and α-proxy on recorded agent traces".
//!
//! The row's ρ half landed with `measure_trace`; this file pins the
//! remaining nouns end-to-end:
//! - the **recorded** half: an agent session's routing trace becomes a
//!   real on-disk artifact (`.ktrc` — magic, version, sha256 payload
//!   checksum, the `.kpfx` header conventions) that round-trips
//!   bit-exactly and rejects corrupt files;
//! - the **α-proxy** half: §7.4's per-source α ("an EMA per (draft
//!   source, position, grammar-span vs. free-text)") measured without
//!   running the speculation loop, by replaying the trace's own token
//!   stream through the §7.2 standard-mode n-gram draft (last-3 with
//!   last-2 fallback, ≤6 continuations, strictly-earlier matches) and
//!   scoring each draft against the recorded continuation — plus the
//!   §7.2.1 unique-4-gram exact-copy match rate behind the trigger's
//!   α gate.

use std::path::PathBuf;

use kestrel_core::ModelConfig;
use kestrel_core::controller::{
    AlphaProxyInputs, d12_decision, e_committed, measure_alpha_proxy, measure_recorded_trace,
    measure_trace,
};
use kestrel_core::forward::{RoutingEvent, RoutingTraceRecorder};
use kestrel_core::trace::{RecordedTrace, SpanKind, TraceError};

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

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kestrel-row3-alpha-{tag}-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Layer-0 recorder over `n` positions with deterministic selections —
/// the fixture the ρ half of the measurement consumes.
fn synth_recorder(n: usize, n_experts: usize) -> RoutingTraceRecorder {
    let experts = n_experts.max(1);
    let events = (0..n)
        .map(|i| RoutingEvent {
            layer: 0,
            pos: u32::try_from(i).unwrap_or(u32::MAX),
            selections: vec![(u32::try_from((i * 7) % experts).unwrap_or(0), 0.25)],
        })
        .collect();
    RoutingTraceRecorder::from_events(events)
}

/// A synthetic agent session (§12 benchmark protocol shape): a
/// system-prompt prefix, free prose, a JSON-ish structured turn with
/// heavy local repetition, and one repo-file block emitted verbatim
/// twice (the edit/re-emission span the §7.2.1 trigger watches).
fn agent_corpus(block_len: usize) -> (Vec<u32>, Vec<SpanKind>) {
    let mut c = Corpus(0x5eed_beef);
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    // System prompt + prose turn (free text, never repeats).
    for _ in 0..160 {
        tokens.push(c.token(1 << 30));
        spans.push(SpanKind::Free);
    }
    // The repo-file block, first emission (structured).
    let block: Vec<u32> = (0..block_len).map(|_| c.token(1 << 30)).collect();
    for &t in &block {
        tokens.push(t);
        spans.push(SpanKind::Structured);
    }
    // A short structured tool call with a 4-token cycle.
    for i in 0..48usize {
        tokens.push(1000 + (i % 4) as u32);
        spans.push(SpanKind::Structured);
    }
    // The same repo-file block again (the re-emission).
    for &t in &block {
        tokens.push(t);
        spans.push(SpanKind::Structured);
    }
    (tokens, spans)
}

#[test]
fn row3_recorded_trace_round_trips_bit_exact() {
    let config = ModelConfig::for_test();
    let (tokens, spans) = agent_corpus(128);
    let recorder = synth_recorder(tokens.len(), config.n_experts);
    let trace = RecordedTrace::record(&config, &tokens, &spans, &recorder);

    let dir = temp_dir("roundtrip");
    let path = dir.join("session.ktrc");
    trace.write(&path).expect("write .ktrc");

    let loaded = RecordedTrace::read(&path).expect("read .ktrc");
    assert_eq!(loaded.config_hash(), trace.config_hash());
    assert_eq!(loaded.tokens(), trace.tokens());
    assert_eq!(loaded.spans(), trace.spans());
    assert_eq!(loaded.events().len(), recorder.len());
    for (a, b) in loaded.events().iter().zip(recorder.events()) {
        assert_eq!(a.layer, b.layer);
        assert_eq!(a.pos, b.pos);
        assert_eq!(a.selections.len(), b.selections.len());
        for (x, y) in a.selections.iter().zip(b.selections.iter()) {
            assert_eq!(x.0, y.0);
            assert_eq!(x.1.to_bits(), y.1.to_bits(), "weights survive bit-exact");
        }
    }
    // The loaded trace feeds the Days 4–8 ρ measurement unchanged.
    let rho_from_loaded = measure_trace(&loaded.to_recorder(), 4, &config);
    let rho_from_recorder = measure_trace(&recorder, 4, &config);
    assert_eq!(rho_from_recorder, rho_from_loaded);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn row3_alpha_proxy_endpoints() {
    let inputs = AlphaProxyInputs::default();
    // Perfect source: a long verbatim block re-emitted — every drafted
    // position inside the second emission matches its recorded
    // continuation, so the α EMA saturates at 1.0, and every 4-gram of
    // the re-emission has exactly one strictly-earlier occurrence.
    let block: Vec<u32> = (0..256u32).collect();
    let mut tokens = block.clone();
    tokens.extend_from_slice(&block);
    // The trace closes on the block's own head, so every scored offer
    // — including the final block→tail transition — predicts what the
    // recording actually holds ("perfect source" means every scored
    // offer, not just the block interior).
    tokens.extend_from_slice(&block[..8]);
    let spans = vec![SpanKind::Structured; tokens.len()];
    let trace = RecordedTrace::record(
        &ModelConfig::for_test(),
        &tokens,
        &spans,
        &RoutingTraceRecorder::new(),
    );
    let report = measure_alpha_proxy(&trace, &inputs).expect("perfect-source measure");
    assert!(report.drafted > 200, "the re-emission drafts: {report:?}");
    assert_eq!(report.first_token_hits, report.drafted, "perfect source");
    assert!((report.alpha_ngram - 1.0).abs() < 1e-6, "α → 1: {report:?}");
    assert!(report.copy_positions > 200, "copy matches: {report:?}");
    assert!(report.longest_copy_span > 200, "long span: {report:?}");
    assert!(report.alpha_over_copy_gate, "the §7.2.1 α gate would arm");

    // Independent source: unrepeatable tokens never draft a hit; the
    // EMA collapses to 0 and nothing arms.
    let mut c = Corpus(0x1bad_5eed);
    let tokens: Vec<u32> = (0..2048).map(|_| c.token(1 << 30)).collect();
    let spans = vec![SpanKind::Free; 2048];
    let trace = RecordedTrace::record(
        &ModelConfig::for_test(),
        &tokens,
        &spans,
        &RoutingTraceRecorder::new(),
    );
    let report = measure_alpha_proxy(&trace, &inputs).expect("independent-source measure");
    assert_eq!(
        report.drafted, 0,
        "unrepeatable tokens offer nothing to score"
    );
    assert_eq!(report.first_token_hits, 0, "no repeats, no hits");
    assert_eq!(report.alpha_ngram, 0.0, "α → 0: {report:?}");
    assert_eq!(report.copy_positions, 0, "no unique 4-gram matches");
    assert!(!report.alpha_over_copy_gate);
}

#[test]
fn row3_alpha_proxy_splits_span_kinds() {
    // The free span never repeats, so it offers no drafts at all; the
    // structured span is a JSON-ish 4-token cycle that closes the
    // trace, where every offer is fully covered by the recording — the
    // per-span split must separate measured-structured from
    // unmeasured-free (§7.4 "per (draft source, position, grammar-span
    // vs. free-text)"; the SourceAlpha convention: an empty offer
    // observes nothing).
    let mut tokens = Vec::new();
    let mut spans = Vec::new();
    let mut c = Corpus(0x50a_5eed);
    for _ in 0..256 {
        tokens.push(c.token(1 << 30));
        spans.push(SpanKind::Free);
    }
    for i in 0..256usize {
        tokens.push(7 + (i % 4) as u32);
        spans.push(SpanKind::Structured);
    }
    let trace = RecordedTrace::record(
        &ModelConfig::for_test(),
        &tokens,
        &spans,
        &RoutingTraceRecorder::new(),
    );
    let report = measure_alpha_proxy(&trace, &AlphaProxyInputs::default()).expect("split measure");
    assert!(
        (report.alpha_structured - 1.0).abs() < 1e-6,
        "the cycle drafts and hits: {report:?}"
    );
    assert_eq!(report.structured_drafted, report.drafted);
    assert_eq!(report.free_drafted, 0, "unique prose offers nothing");
    assert_eq!(report.alpha_free, 0.0, "unmeasured span reads 0");
    assert_eq!(
        report.alpha_ngram, report.alpha_structured,
        "every observation came from the structured span"
    );
}

#[test]
fn row3_trace_report_ties_rho_alpha_and_decision() {
    let config = ModelConfig::for_test();
    let (tokens, spans) = agent_corpus(128);
    let recorder = synth_recorder(tokens.len(), config.n_experts);
    let trace = RecordedTrace::record(&config, &tokens, &spans, &recorder);
    let report = measure_recorded_trace(&trace, 4, &config, &AlphaProxyInputs::default())
        .expect("full measurement");
    assert!(report.rho.windows > 0, "ρ measured on the recorded events");
    assert!(
        report.alpha.positions > 0,
        "α measured on the recorded tokens"
    );
    assert!((0.0..=1.0).contains(&report.alpha.alpha_ngram));
    assert!(
        report.alpha.mean_accepted >= 1.0,
        "the re-emitted block accepts long prefixes: {report:?}"
    );
    assert_eq!(
        report.decision,
        d12_decision(report.rho.rho_mean),
        "the D12 gate consumes the measured ρ"
    );
    // The measured α prices the §11.2 expected commitment the §7.4
    // gain formula consumes (the proxy is the E the controller uses).
    let e = e_committed(4, report.alpha.alpha_ngram.max(1e-6));
    assert!((1.0..=4.0).contains(&e));
}

#[test]
fn row3_recorded_trace_rejects_corrupt_files() {
    let config = ModelConfig::for_test();
    let tokens: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3, 4];
    let spans = vec![SpanKind::Free; 8];
    let trace = RecordedTrace::record(&config, &tokens, &spans, &RoutingTraceRecorder::new());
    let dir = temp_dir("corrupt");
    let path = dir.join("bad.ktrc");
    trace.write(&path).expect("write");
    let raw = std::fs::read(&path).expect("read raw");
    assert!(raw.len() > 8);

    // Bad magic.
    let mut bad = raw.clone();
    bad[0] = b'X';
    std::fs::write(&path, &bad).expect("write bad magic");
    assert!(matches!(
        RecordedTrace::read(&path),
        Err(TraceError::BadMagic)
    ));
    // Unsupported version (offset 4, right after the magic).
    let mut bad = raw.clone();
    let ver = u32::from_le_bytes(bad[4..8].try_into().expect("version bytes"));
    bad[4..8].copy_from_slice(&(ver + 1).to_le_bytes());
    std::fs::write(&path, &bad).expect("write bad version");
    assert!(matches!(
        RecordedTrace::read(&path),
        Err(TraceError::UnsupportedVersion(_))
    ));
    // Corrupted payload → payload checksum mismatch.
    let mut bad = raw.clone();
    let mid = bad.len() / 2;
    bad[mid] ^= 0xff;
    std::fs::write(&path, &bad).expect("write corrupted");
    assert!(matches!(
        RecordedTrace::read(&path),
        Err(TraceError::ChecksumMismatch)
    ));
    // Truncated file.
    std::fs::write(&path, &raw[..raw.len() / 3]).expect("write truncated");
    assert!(matches!(
        RecordedTrace::read(&path),
        Err(TraceError::Truncated(_) | TraceError::Io(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
