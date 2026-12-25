//! Runnable demo of the §12 Days 17–20 `block-parallel/sequential MTP
//! chain` seam (the row's §7.2 source-2 noun) through the real daemon
//! end-to-end:
//!
//! 1. the static regime table: the §7.4 pick — "(`mode`, `W_cap`,
//!    `d_mtp`) among precompiled ICB variants" — evaluated over the
//!    MTP source's α regimes at a fixed n-gram regime, printed with
//!    the §7.4 gains (the depth the pick buys as the MTP EMA climbs);
//! 2. the live seam: a "Tier 1 repo file" span is appended, a literal
//!    grammar forces its re-emission (§7.2 source 3), the bootstrap
//!    measurement chain drafts at the governor's cap (the unmeasured
//!    source's first α observation), the MTP EMA climbs as the walk
//!    accepts the chain's drafts, and the per-iteration pick moves
//!    window depth onto the measured source (`d_mtp ≥ 1`).
//!
//! ```sh
//! cargo run -p kestreld --example mtp_draft
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::controller::{TrafficModel, WindowInputs, pick_window};
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    // 1. The §7.4 pick over the MTP source's α trajectory (the n-gram
    //    regime held at the neutral prior; the MTP α climbs as the
    //    walks accept the chain's drafts).
    println!(
        "§7.4 pick over the MTP source's α EMA trajectory (n-gram α 0.5, ρ_tree = 0, \
         mtp_kmax = 3):"
    );
    for &alpha_mtp in &[0.5f32, 0.65, 0.79, 0.88, 0.94, 1.0] {
        let inputs = WindowInputs {
            alpha_ngram: 0.5,
            mtp_available: true,
            alpha_mtp: Some(alpha_mtp),
            mtp_kmax: 3,
            d_mtp_cap: 3,
            w_cap: 8,
            exact_copy_armed: false,
            exact_copy_window: 16,
            rho: 0.0,
            rho_copy: 0.5,
            n_experts: 256,
            top_k: 8,
            traffic: TrafficModel::default(),
        };
        let pick = pick_window(&inputs);
        println!(
            "  α_mtp {:.3} → {:>11} W_cap {:>2} d_mtp {} gain {:>6.1} tok/s",
            alpha_mtp,
            pick.mode.as_str(),
            pick.w_cap,
            pick.d_mtp,
            pick.gain,
        );
    }

    // 2. The live seam: the forced re-emission measures the chain and
    //    the pick moves depth onto it.
    let mut config = ModelConfig::for_test();
    config.mtp_kmax = 3;
    let dir = std::env::temp_dir().join(format!("kestrel-demo-mtp-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-mtp-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    let file: Vec<u32> = (300..340).collect();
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
    let committed = client.generate(1, 40, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");

    let locked = daemon.lock().expect("daemon mutex");
    let last = locked.session_last_window_pick(1);
    println!(
        "committed: {} tokens — the forced stream, exactly; {} §7.4 picks, last = {:?}",
        committed.len(),
        locked.session_window_picks(1).unwrap_or_default(),
        last.map(|p| (p.mode.as_str(), p.w_cap, p.d_mtp)),
    );
    println!(
        "MTP chains drafted: {}; α_mtp {:.3} (measured from the bootstrap chain's \
         accepted drafts); α_ngram {:.3}; deepest acceptance: {} drafted tokens; \
         §7.4 prune dropped {} candidates",
        locked.session_mtp_drafts(1).unwrap_or_default(),
        locked.session_alpha_mtp(1).unwrap_or_default(),
        locked.session_alpha_ngram(1).unwrap_or_default(),
        locked.session_max_accepted_depth(1).unwrap_or_default(),
        locked.session_pruned_nodes(1).unwrap_or_default(),
    );
}
