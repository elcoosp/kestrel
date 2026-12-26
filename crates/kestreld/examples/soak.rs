//! The §12 Days 13–16 row's operational noun — "**start 10 h soak on
//! D16 night**" — as a runnable harness: a real `Daemon` (UDS frames,
//! SHM E2A ring, worker threads, the real generation path this host
//! has) serves continuous `Generate` rounds while the §12 exit gate's
//! quantities are sampled — RSS every interval (`/proc/self/status`
//! `VmRSS`/`VmSwap` on Linux, `ru_maxrss` elsewhere), swapouts
//! throughout — and the gate ("**soak: 0 swapouts, RSS ≤28 GB**") is
//! evaluated over the whole run.
//!
//! The plan's run is the overnight 10-hour soak on the target Mac
//! mini; this harness makes that run mechanical: the duration and
//! sample interval are environment knobs (`KESTREL_SOAK_SECS`, default
//! 36000 = the plan's 10 h; `KESTREL_SOAK_SAMPLE_SECS`, default 1.0),
//! the report prints at the end, and the process exits nonzero when
//! the gate fails — the exact artifact an overnight cron needs.
//!
//! ```sh
//! cargo run -p kestreld --example soak                      # the plan's 10 h run
//! KESTREL_SOAK_SECS=30 cargo run -p kestreld --example soak # a smoke soak
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use kestrel_bench::soak::SoakRecorder;
use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn env_secs(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .unwrap_or(default)
}

fn main() {
    let duration_secs = env_secs("KESTREL_SOAK_SECS", 36000.0);
    let sample_secs = env_secs("KESTREL_SOAK_SAMPLE_SECS", 1.0).min(duration_secs);
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-soak-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-soak-{}", std::process::id());
    let daemon = Daemon::new(config.clone(), &shm, None, dir.clone()).expect("daemon init");
    let daemon = Arc::new(Mutex::new(daemon));
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let shared = Arc::clone(&daemon);
    let server = std::thread::spawn(move || {
        shared
            .lock()
            .expect("daemon mutex")
            .serve_one_connection(server_stream)
    });
    let mut client = Client::from_stream(client_stream, config.config_hash()).expect("handshake");
    client.open_session(1).expect("open session");
    // The agent-turn workload: an appended prefix (the turn context)
    // then continuous generate rounds — the soak's load.
    let prefix: Vec<u32> = (1..=64u32).collect();
    client.append_tokens(1, &prefix, true).expect("append");

    let mut recorder = SoakRecorder::new();
    let mut rounds: u64 = 0;
    while recorder.elapsed_secs() < duration_secs {
        // One generate round per sample tick: committed tokens fold
        // into the throughput tally, memory folds into the gate.
        let committed = client.generate(1, 32, 0, 0, 0).expect("generate round");
        recorder.add_tokens(committed.len());
        recorder.sample();
        rounds += 1;
        let remaining = duration_secs - recorder.elapsed_secs();
        if remaining > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(sample_secs.min(remaining)));
        }
    }
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    let report = recorder.finish();
    println!(
        "soak: {:.0} s ({:.2} h), {} generate rounds, {} samples, {} committed tokens ({:.1} tok/s)",
        report.duration_secs,
        report.duration_secs / 3600.0,
        rounds,
        report.samples,
        report.tokens_committed,
        report.tok_s
    );
    println!(
        "RSS min {:.1} MiB / mean {:.1} MiB / max {:.1} MiB (gate ≤ 28 GiB), max swap {} B",
        report.rss_min_bytes as f64 / (1024.0 * 1024.0),
        report.rss_mean_bytes as f64 / (1024.0 * 1024.0),
        report.rss_max_bytes as f64 / (1024.0 * 1024.0),
        report.swap_max_bytes
    );
    let _ = std::fs::remove_dir_all(&dir);
    if report.gate_pass {
        println!("§12 Days 13–16 soak gate: PASS (0 swapouts, RSS within the ceiling)");
    } else {
        eprintln!("§12 Days 13–16 soak gate: FAIL — see the report above");
        std::process::exit(1);
    }
}
