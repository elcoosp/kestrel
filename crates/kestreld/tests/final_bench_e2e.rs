//! Days 29–30 row end-to-end test (`docs/ARCHITECTURE.md` §12): the
//! §12 final-benchmark row — "**Head-to-head vs oMLX (with `DFlash2` +
//! prompt-copy enabled) and baseRT on identical prompts (8k–64k ctx);
//! `powermetrics` tokens/J; final 10 h soak**" — driven through the
//! real serving path. The §12 protocol's acceptance surface: "**three
//! corpora (8k-prefix JSON turns, 64k retrieval, free prose); report
//! tok/s, warm/cold TTFT, RSS curve, swapouts, J/token, acceptance by
//! source, observed ρ and m(W)**".
//!
//! Every test drives the real `Daemon` serve loop through the real SDK
//! `Client` over a socketpair (the soak example's seam), with reduced
//! context sizes (the plan's 8k/64k shapes stay the operational
//! defaults of the `final_bench` example, exactly like the 10 h soak's
//! `KESTREL_SOAK_SECS` default vs its smoke run).

use std::io;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread::JoinHandle;

use kestrel_bench::final_bench::{CorpusId, GateOutcome, write_gap_analysis};
use kestrel_bench::soak::SoakRecorder;
use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;
use kestreld::final_bench::{BenchOptions, collect_observability, run_protocol};

/// The serve-thread handle: joins the loop and yields the daemon back
/// for the session observability the protocol reports.
type ServerHandle = JoinHandle<(Daemon, io::Result<bool>)>;

fn spawn_daemon(cfg: &ModelConfig, shm_name: &str) -> io::Result<(Client, ServerHandle)> {
    let dir = std::env::temp_dir().join(format!("kestrel-d30-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let mut daemon = Daemon::new(cfg.clone(), shm_name, None, dir)?;
    let (client_stream, server_stream) = UnixStream::pair()?;
    let server = std::thread::spawn(move || {
        let res = daemon.serve_one_connection(server_stream);
        (daemon, res)
    });
    let client = Client::from_stream(client_stream, cfg.config_hash())?;
    Ok((client, server))
}

/// One protocol run over all three §12 corpora through the real serve
/// path, with observability collected from the joined daemon.
fn run_small_protocol(
    cfg: &ModelConfig,
    shm: &str,
) -> (
    kestrel_bench::final_bench::FinalReport,
    Vec<PathBuf>,
    PathBuf,
) {
    let (mut client, server) = spawn_daemon(cfg, shm).expect("daemon");
    let opts = BenchOptions {
        json_prefix_tokens: 300,
        retrieval_tokens: 300,
        // Above the 256-token micro-chunk floor so the §10.2 overlap
        // is observable on every corpus (the <256 tail stays buffered).
        prose_tokens: 300,
        decode_rounds: 4,
        gen_max_out: 16,
        stream_chunk_tokens: 256,
        out_dir: std::env::temp_dir().join(format!("kestrel-d30-out-{}", std::process::id())),
    };
    let mut recorder = SoakRecorder::new();
    let measured = run_protocol(&mut client, cfg, &opts, &mut recorder).expect("protocol run");
    client.shutdown().expect("shutdown");
    let (daemon, res) = server.join().expect("serve thread");
    assert!(res.expect("serve loop"), "shutdown frame honoured");
    let mut report = collect_observability(&daemon, cfg, &measured, &recorder.finish());
    // No baseline binaries are configured here: the head-to-head leg
    // cannot run, so the row's alternative exit gate applies.
    report.gate = GateOutcome::not_run();
    let prompts = measured.prompt_files.clone();
    let gap = write_gap_analysis(cfg, &report);
    let gap_path = opts.out_dir.join("gap_analysis.md");
    std::fs::write(&gap_path, gap).expect("write gap analysis");
    let mut files = vec![gap_path];
    files.extend(prompts);
    (report, files, opts.out_dir)
}

/// The §12 protocol runs end-to-end: three corpora through the real
/// serving path, the full quantity set reported, RSS sampled, and the
/// row's alternative exit gate (the written gap analysis) produced.
#[test]
fn protocol_reports_the_full_quantity_set_through_the_serving_path() {
    let cfg = ModelConfig::for_test();
    let (report, files, out_dir) = run_small_protocol(&cfg, "/kestrel-d30-protocol");

    // Three corpora, in the §12 protocol's order.
    let ids: Vec<CorpusId> = report.corpora.iter().map(|c| c.id).collect();
    assert_eq!(
        ids,
        vec![CorpusId::JsonTurns, CorpusId::Retrieval, CorpusId::Prose],
        "§12: 8k-prefix JSON turns, 64k retrieval, free prose"
    );
    for corpus in &report.corpora {
        assert!(corpus.prompt_tokens > 0, "corpus sized");
        assert!(corpus.decode_tokens > 0, "decode rounds committed");
        assert!(corpus.decode_tok_s > 0.0, "tok/s measured");
        assert!(corpus.ttft_cold_ms > 0.0, "cold TTFT measured");
        assert!(corpus.ttft_warm_ms > 0.0, "warm TTFT measured");
        assert!(corpus.turn_wall_ms > 0.0, "e2e agent turn wall time");
        assert!(corpus.stream_prefill_tokens > 0, "§10.2 streaming overlap");
    }

    // Acceptance by source + observed ρ and m(W), from the real
    // serving path's per-session state.
    let acceptance = report.acceptance.expect("acceptance by source");
    assert!(
        acceptance.alpha_ngram.is_some(),
        "the n-gram source's α EMA must be measurable over the run"
    );
    assert!(acceptance.window_picks > 0, "§7.4 picks ran");
    let rho = report.rho.expect("observed ρ from the session trace");
    assert!(rho.windows > 0, "ρ measured over real routing windows");
    assert!((0.0..=1.0).contains(&rho.rho_mean), "ρ ∈ [0,1]");
    assert!(rho.m_est > 0.0, "m(W) observed");

    // RSS curve + swapouts over the whole run (the soak gate's
    // quantities, sampled per corpus).
    assert!(report.soak.samples >= 3, "RSS sampled per corpus");
    assert!(report.soak.rss_max_bytes > 0);
    assert_eq!(report.soak.swap_max_bytes, 0, "0 swapouts");
    assert!(report.soak.gate_pass, "the soak gate holds over the run");

    // The row's alternative exit gate: the written gap analysis carries
    // the measured numbers, the §5.7/§11 budget table, and a verdict.
    assert!(matches!(report.gate, GateOutcome::NotRun { .. }));
    let gap = std::fs::read_to_string(
        files
            .iter()
            .find(|p| p.file_name().unwrap_or_default() == "gap_analysis.md")
            .expect("gap analysis file"),
    )
    .expect("gap analysis readable");
    assert!(gap.contains("# Per-block gap analysis"), "written report");
    assert!(gap.contains("Measured"), "carries the measured quantities");
    assert!(gap.contains("Verdict"), "carries the conclusion");
    for corpus in &report.corpora {
        let tok_s = format!("{:.2}", corpus.decode_tok_s);
        assert!(
            gap.contains(&tok_s),
            "the analysis embeds the measured {tok_s} tok/s"
        );
    }

    // Identical prompts: the harness leaves the corpus text files for
    // the external legs (the oMLX/baseRT contract).
    assert_eq!(files.len(), 4, "gap analysis + the three prompt files");
    let _ = std::fs::remove_dir_all(&out_dir);
}

/// The benchmark harness's own measurement share stays out of the
/// token loop (§1 Axiom 4): the per-round counter/RSS sampling must
/// hide under the model's decode rounds.
#[test]
fn harness_measurement_share_stays_under_the_iteration() {
    let cfg = ModelConfig::for_test();
    let (mut client, server) = spawn_daemon(&cfg, "/kestrel-d30-overhead").expect("daemon");
    let opts = BenchOptions {
        json_prefix_tokens: 200,
        retrieval_tokens: 200,
        prose_tokens: 200,
        decode_rounds: 2,
        gen_max_out: 8,
        stream_chunk_tokens: 256,
        out_dir: std::env::temp_dir().join(format!("kestrel-d30-ovh-{}", std::process::id())),
    };
    let mut recorder = SoakRecorder::new();
    let measured = run_protocol(&mut client, &cfg, &opts, &mut recorder).expect("run");
    assert!(
        measured.harness_share_ratio < 0.05,
        "the harness's measurement share ({:.3}) must hide under the decode rounds (§1 Axiom 4)",
        measured.harness_share_ratio
    );
    client.shutdown().expect("shutdown");
    let (daemon, res) = server.join().expect("serve thread");
    assert!(res.expect("serve loop"), "shutdown frame honoured");
    let report = collect_observability(&daemon, &cfg, &measured, &recorder.finish());
    assert!(report.soak.samples >= 3);
    let _ = std::fs::remove_dir_all(&opts.out_dir);
}
