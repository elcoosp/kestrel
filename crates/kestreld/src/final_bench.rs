//! The §12 Days 29–30 final-benchmark row's daemon-driving half: the
//! runner that pushes the protocol's three corpora through the **real
//! serving path** — the SDK `Client` over the UDS frame protocol and
//! the SHM rings, the daemon's worker threads and its real forward —
//! and collects the protocol's quantity set ("**tok/s, warm/cold
//! TTFT, RSS curve, swapouts, J/token, acceptance by source, observed
//! ρ and m(W)**") from wall-clock measurements and the daemon's
//! per-session state.
//!
//! The pure half lives in `kestrel_bench::final_bench` (corpora,
//! report types, the head-to-head gate, the `powermetrics` sampler,
//! the gap analysis); this module fills the report from the serve
//! path, so the report's numbers are this host's real measurements —
//! the Metal two-CB graph on a Metal host, the daemon's CPU-forward
//! fail-open path elsewhere. The plan's run is the operational one on
//! the target Mac mini (the `final_bench` example's defaults are the
//! plan's 8k/64k sizes, environment-knobbed exactly like the 10 h
//! soak's `KESTREL_SOAK_SECS`).

use std::io;
use std::path::PathBuf;
use std::time::Instant;

use kestrel_bench::final_bench::{
    AcceptanceBySource, CorpusResult, FinalReport, GateOutcome, RhoSummary, corpora,
};
use kestrel_bench::soak::{SoakRecorder, SoakReport};
use kestrel_core::{ModelConfig, RoutingTraceRecorder, measure_trace};
use kestrel_sdk::Client;

use crate::Daemon;

/// The ρ measurement's sliding window (`measure_trace`'s `window`),
/// the same layer-0 window the Days 9–12 measurement runs.
const RHO_WINDOW: usize = 4;

/// The protocol run's knobs (the `final_bench` example parses them
/// from `KESTREL_FINAL_*` environment variables; tests size them down
/// to keep the suite fast while exercising the same structure).
#[derive(Debug, Clone)]
pub struct BenchOptions {
    /// The JSON-turns corpus's target tokens (§12: "8k-prefix JSON
    /// turns").
    pub json_prefix_tokens: usize,
    /// The retrieval corpus's target tokens (§12: "64k retrieval" —
    /// the 32k–64k ctx point the head-to-head gate compares at).
    pub retrieval_tokens: usize,
    /// The free-prose corpus's target tokens.
    pub prose_tokens: usize,
    /// Decode rounds per corpus (the throughput measurement window).
    pub decode_rounds: usize,
    /// `max_out` per decode round.
    pub gen_max_out: u32,
    /// `Append{STREAM}` chunk size (§10.2: "≥256-token micro-chunks";
    /// the <256-token tail stays buffered until `FINAL`).
    pub stream_chunk_tokens: usize,
    /// Output directory for the prompt files (the identical-prompts
    /// artifact the external baseline legs read) and the gap analysis.
    pub out_dir: PathBuf,
}

/// What [`run_protocol`] measured client-side: one
/// [`CorpusResult`] per corpus (in §12 protocol order), the prompt
/// files written for the baseline legs, and the harness's own
/// measurement share (§1 Axiom 4: "The CPU is never in the token
/// loop" — the runner's bookkeeping must hide under the decode
/// rounds it prices).
#[derive(Debug, Clone)]
pub struct MeasuredRun {
    /// Per-corpus quantities, in protocol order.
    pub corpora: Vec<CorpusResult>,
    /// The prompt files (`<out_dir>/prompts/<corpus>.txt`).
    pub prompt_files: Vec<PathBuf>,
    /// Harness bookkeeping ÷ measured decode time (0.0 with no
    /// decode). The e2e pins this under 5% of the round.
    pub harness_share_ratio: f64,
}

/// Run the §12 protocol through the real serving path: per corpus a
/// cold one-shot session (whole-prompt prefill + first token + the
/// decode rounds) and a warm streamed session (§10.2 `Append{STREAM}`
/// micro-chunks, `FINAL`, first token). Every corpus's RSS is sampled
/// into `recorder` (the soak gate's RSS curve + swapouts over the
/// whole run), and committed tokens fold into the soak tally.
///
/// The daemon is expected to be serving `client` (the socketpair
/// serve-thread idiom the e2e suites and the `soak` example use); the
/// caller shuts the client down afterwards and passes the joined
/// [`Daemon`] to [`collect_observability`].
///
/// # Errors
/// The client's frame I/O errors (socket closed, ring timeout) and
/// prompt-file write failures surface unchanged.
pub fn run_protocol(
    client: &mut Client,
    config: &ModelConfig,
    opts: &BenchOptions,
    recorder: &mut SoakRecorder,
) -> io::Result<MeasuredRun> {
    let corpora = corpora(
        config.vocab,
        opts.json_prefix_tokens,
        opts.retrieval_tokens,
        opts.prose_tokens,
    );

    // The identical-prompts artifact: the corpus text files the
    // external legs read (`KESTREL_H2H_PROMPTS`).
    let prompts_dir = opts.out_dir.join("prompts");
    std::fs::create_dir_all(&prompts_dir)?;
    let mut prompt_files = Vec::new();
    for corpus in &corpora {
        let path = prompts_dir.join(format!("{}.txt", corpus.name));
        std::fs::write(&path, &corpus.text)?;
        prompt_files.push(path);
    }

    let chunk = opts.stream_chunk_tokens.max(1);
    let mut results = Vec::new();
    let mut harness_ns = 0u128;
    let mut decode_ns = 0u128;

    for (idx, corpus) in corpora.iter().enumerate() {
        let sid_cold = 2 * idx as u64 + 1;
        let sid_warm = sid_cold + 1;

        // Cold phase: the one-shot append is the whole-prompt
        // prefill; the first generate round is the first token.
        client.open_session(sid_cold)?;
        let t = Instant::now();
        client.append_tokens(sid_cold, &corpus.tokens, true)?;
        let cold_prefill_ms = ms(t.elapsed());
        let t = Instant::now();
        let first = client.generate(sid_cold, 1, 0, 0, 0)?;
        let ttft_cold_ms = ms(t.elapsed());
        recorder.sample();
        recorder.add_tokens(first.len());

        // Decode phase: the throughput window. The harness's only
        // per-round bookkeeping is the RSS sample — that share is
        // what the Axiom-4 ratio prices.
        let mut decode_tokens = 0usize;
        for _ in 0..opts.decode_rounds.max(1) {
            let t = Instant::now();
            let out = client.generate(sid_cold, opts.gen_max_out, 0, 0, 0)?;
            let round_ns = t.elapsed().as_nanos();
            decode_ns += round_ns;
            decode_tokens += out.len();
            let h = Instant::now();
            recorder.sample();
            harness_ns += h.elapsed().as_nanos();
            recorder.add_tokens(out.len());
        }
        let decode_secs = decode_ns as f64 / 1e9;

        // Warm phase: §10.2 streaming — the daemon prefills whole
        // micro-chunks while the "tool" streams, the <256-token tail
        // stays buffered, `FINAL` closes, and the first token prices
        // the warm tail.
        client.open_session(sid_warm)?;
        let before_stream = client.stats()?.committed_tokens;
        let chunks: Vec<&[u32]> = corpus.tokens.chunks(chunk).collect();
        let t = Instant::now();
        for c in &chunks {
            client.append_tokens(sid_warm, c, false)?;
        }
        let stream_prefill_tokens = (client.stats()?.committed_tokens - before_stream) as usize;
        client.append_tokens(sid_warm, &[], true)?;
        let stream_phase_ms = ms(t.elapsed());
        let t = Instant::now();
        let warm_first = client.generate(sid_warm, 1, 0, 0, 0)?;
        let ttft_warm_ms = ms(t.elapsed());
        recorder.sample();
        recorder.add_tokens(warm_first.len());

        results.push(CorpusResult {
            id: corpus.id,
            name: corpus.name,
            prompt_tokens: corpus.tokens.len(),
            decode_tokens,
            decode_tok_s: if decode_secs > 0.0 {
                decode_tokens as f64 / decode_secs
            } else {
                0.0
            },
            cold_prefill_ms,
            ttft_cold_ms,
            ttft_warm_ms,
            stream_chunks: chunks.len(),
            stream_prefill_tokens,
            stream_phase_ms,
            turn_wall_ms: cold_prefill_ms
                + ttft_cold_ms
                + decode_secs * 1e3
                + stream_phase_ms
                + ttft_warm_ms,
        });
    }

    let harness_share_ratio = if decode_ns > 0 {
        harness_ns as f64 / decode_ns as f64
    } else {
        0.0
    };
    Ok(MeasuredRun {
        corpora: results,
        prompt_files,
        harness_share_ratio,
    })
}

/// Collect the protocol's per-session quantities from the joined
/// daemon: the §7.4 acceptance-by-source counters (α EMAs, forced
/// picks, prune drops, burst depths, window picks) and the "observed
/// ρ and m(W)" measurement over the sessions' recorded routing
/// traces. The gate and the power report are the caller's (the
/// example composes them from the baseline legs and the sampler);
/// both start in their honest not-measured state here.
#[must_use]
pub fn collect_observability(
    daemon: &Daemon,
    config: &ModelConfig,
    measured: &MeasuredRun,
    soak: &SoakReport,
) -> FinalReport {
    let n = measured.corpora.len();
    let mut alpha_ngram = None;
    let mut alpha_mtp = None;
    let mut forced_picks = 0u64;
    let mut mtp_drafts = 0u64;
    let mut pruned_nodes = 0u64;
    let mut window_picks = 0u64;
    let mut max_accepted_depth = 0u8;
    let mut last_pick = None;
    for sid in 1..=(2 * n as u64) {
        if alpha_ngram.is_none() {
            alpha_ngram = daemon.session_alpha_ngram(sid);
        }
        if alpha_mtp.is_none() {
            alpha_mtp = daemon.session_alpha_mtp(sid);
        }
        forced_picks += daemon.session_forced_picks(sid).unwrap_or(0);
        mtp_drafts += daemon.session_mtp_drafts(sid).unwrap_or(0);
        pruned_nodes += daemon.session_pruned_nodes(sid).unwrap_or(0);
        window_picks += daemon.session_window_picks(sid).unwrap_or(0);
        max_accepted_depth =
            max_accepted_depth.max(daemon.session_max_accepted_depth(sid).unwrap_or(0));
        if let Some(pick) = daemon.session_last_window_pick(sid) {
            last_pick = Some(pick);
        }
    }
    let acceptance = AcceptanceBySource {
        alpha_ngram,
        alpha_mtp,
        forced_picks,
        mtp_drafts,
        pruned_nodes,
        max_accepted_depth,
        window_picks,
        last_pick,
    };

    // Observed ρ and m(W): the serving path's recorded routing
    // events (one event per token per layer) through the Days 9–12
    // `measure_trace`.
    let mut events = Vec::new();
    for idx in 0..n {
        let sid = 2 * idx as u64 + 1;
        if let Some(trace) = daemon.session_routing_trace(sid) {
            events.extend(trace.iter().cloned());
        }
    }
    let rho = if events.is_empty() {
        None
    } else {
        let recorder = RoutingTraceRecorder::from_events(events);
        let report = measure_trace(&recorder, RHO_WINDOW, config);
        Some(RhoSummary {
            windows: report.windows,
            rho_mean: report.rho_mean,
            m_est: report.m_est,
            w_cap: report.w_cap,
        })
    };

    FinalReport {
        corpora: measured.corpora.clone(),
        acceptance: Some(acceptance),
        rho,
        power: None,
        gate: GateOutcome::not_run(),
        soak: soak.clone(),
    }
}

/// Elapsed as milliseconds.
fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}
