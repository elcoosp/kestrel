//! Days 29–30 harness-pricing bench (`docs/ARCHITECTURE.md` §12): the
//! final-benchmark harness runs the §12 protocol through the real
//! serving path, and §1 Axiom 4 — "The CPU is never in the token
//! loop" — binds its own measurement share: the runner's per-round
//! bookkeeping (the RSS sampler, the counter reads) must hide under
//! the decode rounds it prices. This bench pins that share end-to-end
//! through the real seam (real `Daemon`, real SDK client, real
//! forward) and reports the protocol's per-corpus turn quantities at
//! bench-scale sizes (the plan's 8k/64k shapes stay the `final_bench`
//! example's operational defaults).

use std::io;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Instant;

use kestrel_bench::soak::SoakRecorder;
use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;
use kestreld::final_bench::{BenchOptions, run_protocol};

/// The serve-thread handle: joins the loop and yields the daemon back.
type ServerHandle = std::thread::JoinHandle<(Daemon, io::Result<bool>)>;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn spawn_daemon(
    cfg: &ModelConfig,
    shm_name: &str,
    dir: &Path,
) -> io::Result<(Client, ServerHandle)> {
    let mut daemon = Daemon::new(cfg.clone(), shm_name, None, dir.to_path_buf())?;
    let (client_stream, server_stream) = UnixStream::pair()?;
    let server = std::thread::spawn(move || {
        let res = daemon.serve_one_connection(server_stream);
        (daemon, res)
    });
    let client = Client::from_stream(client_stream, cfg.config_hash())?;
    Ok((client, server))
}

fn main() {
    let cfg = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-bench-final-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let (mut client, server) = spawn_daemon(&cfg, "/kestrel-bench-final", &dir).expect("daemon");

    // Bench-scale protocol: the same corpora/turn structure as the
    // plan's run, sized so the bench finishes on any host.
    let opts = BenchOptions {
        json_prefix_tokens: 300,
        retrieval_tokens: 300,
        prose_tokens: 200,
        decode_rounds: 6,
        gen_max_out: 16,
        stream_chunk_tokens: 256,
        out_dir: dir.join("out"),
    };
    let mut recorder = SoakRecorder::new();

    // Warmup round (untimed): the daemon's first-session setup.
    let _ = run_protocol(&mut client, &cfg, &opts, &mut recorder).expect("warmup run");

    let runs = 3;
    let mut round_us: Vec<u128> = Vec::new();
    let mut shares = Vec::new();
    let mut corpus_tok_s = Vec::new();
    let start = Instant::now();
    for _ in 0..runs {
        let mut rec = SoakRecorder::new();
        let measured = run_protocol(&mut client, &cfg, &opts, &mut rec).expect("protocol run");
        shares.push(measured.harness_share_ratio);
        for c in &measured.corpora {
            corpus_tok_s.push(c.decode_tok_s);
        }
        // Per-round times: re-run the decode window of the last
        // corpus via its reported quantities (the runner's own
        // round timing lives inside run_protocol; the bench prices
        // the whole protocol run per iteration).
        // `percent()` converts µs → ms; the turn walls are ms.
        round_us.push(
            measured
                .corpora
                .iter()
                .map(|c| (c.turn_wall_ms * 1e3) as u128)
                .sum::<u128>(),
        );
    }
    let secs = start.elapsed().as_secs_f64();
    client.shutdown().expect("shutdown");
    let (daemon, res) = server.join().expect("serve thread");
    assert!(res.expect("serve loop"), "shutdown frame honoured");

    let _ = daemon; // the counters ride the report above
    let mut sorted = round_us.clone();
    sorted.sort_unstable();
    let p50 = percent(&sorted, 0.50);
    let p99 = percent(&sorted, 0.99);
    let max_share = shares.iter().copied().fold(0.0f64, f64::max);
    let min_tok_s = corpus_tok_s.iter().copied().fold(f64::MAX, f64::min);

    println!(
        "final_bench: {runs} protocol runs in {secs:.2} s; per-run wall p50 {p50:.2} ms / p99 {p99:.2} ms"
    );
    println!(
        "harness measurement share: max {max_share:.4} (gate <0.05, §1 Axiom 4); min corpus tok/s {min_tok_s:.1}"
    );
    assert!(
        min_tok_s.is_finite() && min_tok_s > 0.0,
        "decode throughput measured"
    );
    assert!(
        max_share < 0.05,
        "the harness's measurement share ({max_share:.4}) must hide under the decode rounds"
    );
    assert!(p99 >= p50, "percentiles ordered");
    let _ = std::fs::remove_dir_all(&dir);
}
