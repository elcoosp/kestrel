//! The §12 Days 29–30 row as a runnable harness: the §12 benchmark
//! protocol over its three corpora ("**8k-prefix JSON turns, 64k
//! retrieval, free prose**") through the real serving path — the SDK
//! client, the daemon's worker threads and its real forward — the
//! full protocol quantity set ("**tok/s, warm/cold TTFT, RSS curve,
//! swapouts, J/token, acceptance by source, observed ρ and m(W)**"),
//! the `powermetrics` tokens/J sampler (macOS), the head-to-head legs
//! vs the row's named baselines ("**oMLX (with `DFlash2` + prompt-copy
//! enabled)** and **baseRT**"), and the row's exit gate: "**≥1.25×
//! end-to-end agent turn speed … vs latest oMLX at 32k–64k ctx with 0
//! swapouts, or written per-kernel gap analysis**" (the written gap
//! analysis is emitted either way, and is the satisfied arm when a
//! baseline leg cannot run).
//!
//! The plan's run is the operational one on the target Mac mini — the
//! defaults are the plan's 8k/64k sizes, environment-knobbed exactly
//! like the 10 h soak's `KESTREL_SOAK_SECS`:
//!
//! ```sh
//! cargo run -p kestreld --example final_bench                     # the plan's protocol sizes
//! KESTREL_FINAL_JSON_TOKENS=300 KESTREL_FINAL_RETRIEVAL_TOKENS=300 \
//! KESTREL_FINAL_PROSE_TOKENS=300 KESTREL_FINAL_ROUNDS=4 \
//!   cargo run -p kestreld --example final_bench                   # a smoke run
//! KESTREL_H2H_OMLX_CMD="omlx bench --dflash2 --prompt-copy" \
//!   cargo run -p kestreld --example final_bench                   # with the oMLX leg
//! ```
//!
//! Baseline legs are spawned through `/bin/sh -c` with
//! `KESTREL_H2H_PROMPTS` pointing at the prompts directory; the
//! contract (JSON-lines per corpus) is `kestrel_bench::final_bench::
//! run_baseline`'s. A leg that cannot run is reported honestly and
//! the gap-analysis arm applies. The final 10 h soak rides the same
//! run: the RSS/swap quantities the soak gate reads are sampled for
//! the whole benchmark window (`kestrel_bench::soak`).

use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread::JoinHandle;

use kestrel_bench::final_bench::{
    FinalReport, GateOutcome, LegResult, LegStatus, PowerError, PowerSampler, evaluate_gate,
    run_baseline, write_gap_analysis,
};
use kestrel_bench::soak::SoakRecorder;
use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;
use kestreld::final_bench::{BenchOptions, collect_observability, run_protocol};

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

fn env_secs(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

fn env_opt(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn print_leg(leg: &LegResult) {
    match &leg.status {
        LegStatus::Measured {
            tok_s,
            ttft_cold_ms,
            ttft_warm_ms,
            swapouts,
        } => {
            println!(
                "  {:<28} measured: {:.2} tok/s, TTFT cold {:.1} ms / warm {:.1} ms, swapouts {} B-worth: {}",
                leg.name,
                tok_s,
                ttft_cold_ms,
                ttft_warm_ms,
                swapouts,
                if *swapouts == 0 {
                    "0 swapouts ✓"
                } else {
                    "SWAPPED"
                }
            );
        }
        LegStatus::Unavailable { reason } => {
            println!("  {:<28} not run ({reason})", leg.name);
        }
    }
}

/// The engine config: the test geometry with a context window that
/// fits the protocol's largest corpus plus the decode headroom
/// (page-multiple, the same sizing rule the KV pool uses).
fn protocol_config(retrieval_tokens: usize, rounds: usize, gen_max_out: u32) -> ModelConfig {
    let mut config = ModelConfig::for_test();
    let needed = retrieval_tokens + rounds * usize::try_from(gen_max_out).unwrap_or(32) + 64;
    let page = config.page_tokens.max(1);
    config.max_context = needed.div_ceil(page) * page;
    config
}

/// The protocol report's measured-quantity section.
fn print_report(report: &FinalReport, power_err: Option<&PowerError>) {
    println!("\nMeasured (the real serving path; on this host the daemon's fail-open seam):");
    println!(
        "  {:<12} {:>10} {:>12} {:>12} {:>12} {:>12} {:>10}",
        "corpus", "prompt tok", "tok/s", "TTFT cold ms", "TTFT warm ms", "stream tok", "turn ms"
    );
    for c in &report.corpora {
        println!(
            "  {:<12} {:>10} {:>12.2} {:>12.2} {:>12.2} {:>12} {:>10.2}",
            c.name,
            c.prompt_tokens,
            c.decode_tok_s,
            c.ttft_cold_ms,
            c.ttft_warm_ms,
            c.stream_prefill_tokens,
            c.turn_wall_ms
        );
    }
    if let Some(rho) = &report.rho {
        println!(
            "observed ρ = {:.3} over {} windows, m_est (unique-expert EMA) = {:.2}, D12 `W_max` = {}",
            rho.rho_mean, rho.windows, rho.m_est, rho.w_cap
        );
    }
    if let Some(acc) = &report.acceptance {
        println!(
            "acceptance by source: α_ngram = {}, α_mtp = {}, forced {}, mtp drafts {}, pruned {}, max accepted depth {}",
            acc.alpha_ngram
                .map_or("—".to_string(), |a| format!("{a:.3}")),
            acc.alpha_mtp.map_or("—".to_string(), |a| format!("{a:.3}")),
            acc.forced_picks,
            acc.mtp_drafts,
            acc.pruned_nodes,
            acc.max_accepted_depth
        );
    }
    match &report.power {
        Some(power) => println!(
            "tokens/J: {:.1} over {:.2} J ({} tokens, {} samples)",
            power.tokens_per_joule, power.joules, power.tokens, power.samples
        ),
        None => println!(
            "tokens/J: {}",
            power_err.map_or_else(
                || "unavailable on this host".to_string(),
                std::string::ToString::to_string
            )
        ),
    }
    println!(
        "soak quantities over the run: RSS max {:.1} MiB, swap {} B ({} samples; gate {})",
        report.soak.rss_max_bytes as f64 / (1024.0 * 1024.0),
        report.soak.swap_max_bytes,
        report.soak.samples,
        if report.soak.gate_pass {
            "PASS"
        } else {
            "FAIL"
        }
    );
}

/// The exit-gate line.
fn print_gate(report: &FinalReport) {
    match &report.gate {
        GateOutcome::Speedup {
            speedup,
            baseline,
            swapouts_zero,
            pass,
        } => {
            println!(
                "\n§12 Days 29–30 gate: {:.3}× vs {baseline}, 0-swapouts clause {} → {}",
                speedup,
                if *swapouts_zero { "held" } else { "FAILED" },
                if *pass { "PASS" } else { "FAIL" }
            );
        }
        GateOutcome::NotRun { reason } => {
            println!("\n§12 Days 29–30 gate: primary arm not run ({reason});");
            println!("the row's alternative exit gate applies (the written gap analysis).");
        }
    }
}

fn main() {
    // The §12 protocol's sizes (the plan's 8k/64k defaults).
    let json_tokens = env_usize("KESTREL_FINAL_JSON_TOKENS", 8_000);
    let retrieval_tokens = env_usize("KESTREL_FINAL_RETRIEVAL_TOKENS", 64_000);
    let prose_tokens = env_usize("KESTREL_FINAL_PROSE_TOKENS", 2_048);
    let rounds = env_usize("KESTREL_FINAL_ROUNDS", 8);
    let gen_max_out = u32::try_from(env_usize("KESTREL_FINAL_GEN_MAX", 32)).unwrap_or(32);
    let stream_chunk = env_usize("KESTREL_FINAL_STREAM_CHUNK", 256);
    let config = protocol_config(retrieval_tokens, rounds, gen_max_out);

    let out_dir = env_opt("KESTREL_FINAL_OUT_DIR").map_or_else(
        || std::env::temp_dir().join(format!("kestrel-final-{}", std::process::id())),
        PathBuf::from,
    );
    let opts = BenchOptions {
        json_prefix_tokens: json_tokens,
        retrieval_tokens,
        prose_tokens,
        decode_rounds: rounds,
        gen_max_out,
        stream_chunk_tokens: stream_chunk,
        out_dir: out_dir.clone(),
    };

    let dir = std::env::temp_dir().join(format!("kestrel-final-daemon-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("checkpoint dir");
    let shm = format!("/kestrel-final-{}", std::process::id());
    let daemon = Daemon::new(config.clone(), &shm, None, dir.clone()).expect("daemon init");
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server: JoinHandle<(Daemon, std::io::Result<bool>)> = std::thread::spawn(move || {
        let mut daemon = daemon;
        let res = daemon.serve_one_connection(server_stream);
        (daemon, res)
    });
    let mut client = Client::from_stream(client_stream, config.config_hash()).expect("handshake");

    // The tokens/J sampler: the real `powermetrics` on macOS, an
    // honest unavailability elsewhere.
    let power_interval = env_secs("KESTREL_FINAL_POWER_INTERVAL_MS", 1_000);
    let sampler = PowerSampler::start(power_interval);

    println!("§12 final benchmark protocol over the real serving path");
    println!(
        "  corpora: json_turns ≤{json_tokens} tok, retrieval ≤{retrieval_tokens} tok, prose ≤{prose_tokens} tok; {rounds} decode rounds × ≤{gen_max_out} tok"
    );
    let mut recorder = SoakRecorder::new();
    let measured = run_protocol(&mut client, &config, &opts, &mut recorder).expect("protocol run");
    let total_tokens: usize = measured.corpora.iter().map(|c| c.decode_tokens).sum();

    client.shutdown().expect("shutdown");
    let (daemon, res) = server.join().expect("serve thread");
    assert!(res.expect("serve loop"), "shutdown frame honoured");

    let mut report = collect_observability(&daemon, &config, &measured, &recorder.finish());
    let power_err = match sampler.stop(u64::try_from(total_tokens).unwrap_or(u64::MAX)) {
        Ok(power) => {
            report.power = Some(power);
            None
        }
        Err(e) => Some(e),
    };

    // The head-to-head legs: the row's named baselines, spawned
    // through the contract when configured. The gate's comparator is
    // the oMLX leg ("vs latest oMLX at 32k–64k ctx with 0 swapouts").
    let prompts_dir = opts.out_dir.join("prompts");
    let timeout = env_secs("KESTREL_H2H_TIMEOUT_SECS", 600);
    let omlx_leg = env_opt("KESTREL_H2H_OMLX_CMD").map_or_else(
        || LegResult {
            name: "oMLX (DFlash2 + prompt-copy)".to_string(),
            status: LegStatus::Unavailable {
                reason: "KESTREL_H2H_OMLX_CMD not set".to_string(),
            },
        },
        |cmd| run_baseline("oMLX (DFlash2 + prompt-copy)", &cmd, &prompts_dir, timeout),
    );
    let basert_leg = env_opt("KESTREL_H2H_BASERT_CMD")
        .map(|cmd| run_baseline("baseRT", &cmd, &prompts_dir, timeout));
    report.gate = evaluate_gate(&report, &omlx_leg);

    print_report(&report, power_err.as_ref());
    println!("\nHead-to-head legs:");
    print_leg(&omlx_leg);
    if let Some(leg) = &basert_leg {
        print_leg(leg);
    }
    print_gate(&report);

    // The written gap analysis — the alternative exit gate's artifact,
    // emitted from the run's measured quantities either way.
    let gap = write_gap_analysis(&config, &report);
    let gap_path = opts.out_dir.join("gap_analysis.md");
    std::fs::write(&gap_path, &gap).expect("write gap analysis");
    println!("\n{gap}");
    println!(
        "artifacts: prompts in {}, gap analysis at {}",
        prompts_dir.display(),
        gap_path.display()
    );

    let _ = std::fs::remove_dir_all(&dir);
    let fail = match &report.gate {
        GateOutcome::Speedup { pass, .. } => !*pass,
        GateOutcome::NotRun { .. } => !report.soak.gate_pass,
    };
    if fail {
        std::process::exit(1);
    }
}
