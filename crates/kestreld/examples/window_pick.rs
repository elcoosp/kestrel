//! Runnable demo of the §12 Days 17–20 `cost-aware controller` seam
//! (the row's §7.4 noun) through the real daemon end-to-end:
//!
//! 1. the static regime table: the §7.4 pick — "(`mode`, `W_cap`,
//!    `d_mtp`) among precompiled ICB variants (`Tree W≤8`, `ExactCopy
//!    W=16`) to maximize gain" — evaluated over the acceptance regimes
//!    the α EMA traverses (raw → structured → armed verbatim copy),
//!    printed with the §7.4 gains,
//! 2. the live seam: a "Tier 1 repo file" span is appended, a literal
//!    grammar forces its re-emission (§7.2 source 3), the α EMA climbs,
//!    and the per-iteration pick switches from the `HybridTree` variant
//!    to the `ExactCopy` chain once the gain argmax arms it.
//!
//! ```sh
//! cargo run -p kestreld --example window_pick
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::controller::{TrafficModel, WindowInputs, pick_window};
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    // 1. The §7.4 regime table: the pick over the α EMA's trajectory,
    //    with the §7.2.1 trigger arming at α > 0.85.
    println!(
        "§7.4 pick over the α EMA's trajectory (256 experts, Top-8, ρ_tree = 0, ρ_copy = 0.5):"
    );
    for &alpha in &[0.5f32, 0.65, 0.745, 0.85, 0.875, 0.94] {
        let inputs = WindowInputs {
            alpha_ngram: alpha,
            mtp_available: true,
            alpha_mtp: Some(alpha),
            mtp_kmax: 3,
            d_mtp_cap: 3,
            w_cap: 8,
            exact_copy_armed: alpha > 0.85,
            exact_copy_window: 16,
            rho: 0.0,
            rho_copy: 0.5,
            n_experts: 256,
            top_k: 8,
            traffic: TrafficModel::default(),
        };
        let pick = pick_window(&inputs);
        println!(
            "  α_ngram {:.3} (armed {}) → {:>11} W_cap {:>2} d_mtp {} gain {:>6.1} tok/s",
            alpha,
            if alpha > 0.85 { "yes" } else { "no " },
            pick.mode.as_str(),
            pick.w_cap,
            pick.d_mtp,
            pick.gain,
        );
    }

    // 2. The live seam: the forced re-emission climbs the α EMA and the
    //    per-iteration pick hands the window to the W=16 chain.
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-winpick-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-winpick-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    let file: Vec<u32> = (300..360).collect();
    daemon.register_grammar(7, compile_literal_tokens(config.vocab, &file));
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
    client
        .append_tokens(1, &file, true)
        .expect("append repo file");
    println!("appended repo file of {} distinct tokens", file.len());
    let committed = client.generate(1, 60, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");

    let locked = daemon.lock().expect("daemon mutex");
    let last = locked.session_last_window_pick(1);
    println!(
        "committed: {} tokens — the verbatim copy, exactly; {} §7.4 picks, last = {:?}",
        committed.len(),
        locked.session_window_picks(1).unwrap_or_default(),
        last.map(|p| (p.mode.as_str(), p.w_cap, p.d_mtp)),
    );
    println!(
        "exact-copy iterations: {}; α_ngram {:.3}; deepest acceptance: {} drafted tokens",
        locked.session_exact_copy_queries(1).unwrap_or_default(),
        locked.session_alpha_ngram(1).unwrap_or_default(),
        locked.session_max_accepted_depth(1).unwrap_or_default(),
    );
}
