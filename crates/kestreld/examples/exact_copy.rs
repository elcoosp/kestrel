//! Runnable demo of the §12 Days 17–20 `ExactCopy` seam (the row's
//! "`ExactCopy` W=16 linear variant" noun) through the real daemon
//! end-to-end:
//!
//! 1. a "Tier 1 repo file" span (distinct tokens — every 4-gram unique)
//!    is appended; prefill bulk-inserts its 2/3/4-grams into the
//!    session's §7.2 index and records the span as Tier 0/1 content,
//! 2. a literal grammar forces the file's exact re-emission (§7.2
//!    source 3), so every drafted continuation is the masked argmax and
//!    the §7.4 α EMA for the n-gram source crosses the §7.2.1 arm gate
//!    (`α_ngram > 0.85`),
//! 3. once armed, the §7.2.1 matcher's unique token-verified 4-gram
//!    match (inside the Tier 0/1 span) has `tree_build` emit the §7.3
//!    "Linear Exact-Copy Chain (`W = 16`)" instead of the hybrid tree;
//!    the §7.5 "temperature = 0: argmax comparison along the tree path"
//!    walk is unchanged — the chain is a degenerate tree — and a full
//!    acceptance commits 15 drafted tokens + the correction in one
//!    iteration, published as consecutive `E2aSlot`s (one slot carries
//!    8; the harness pops through to `finish`).
//!
//! ```sh
//! cargo run -p kestreld --example exact_copy
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-xcopy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-xcopy-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    // The "repo file": 60 distinct tokens, re-emitted verbatim under the
    // literal grammar (the structured edit/diff span the §7.2.1 trigger
    // targets).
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

    // 1. The "repo file" append: prefill bulk-inserts its n-grams
    //    (§7.2 (a)) and records the span as Tier 0/1 content.
    client
        .append_tokens(1, &file, true)
        .expect("append repo file");
    println!(
        "appended repo file of {} distinct tokens (bulk-inserted, §7.2 (a))",
        file.len()
    );

    // 2. The forced re-emission: α climbs, the exact-copy trigger arms,
    //    and the linear W=16 chain takes over the window.
    let committed = client.generate(1, 60, 0, 7, 0).expect("generate");
    println!(
        "committed: {} tokens — the verbatim copy, exactly",
        committed.len()
    );

    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    let locked = daemon.lock().expect("daemon mutex");
    println!(
        "deepest §7.5 acceptance: {} drafted tokens in one iteration \
         (the §7.3 W=16 window) — last burst depth {}",
        locked.session_max_accepted_depth(1).unwrap_or_default(),
        locked.session_last_accepted_depth(1).unwrap_or_default(),
    );
    println!(
        "§7.2.1 exact-copy iterations: {}; §7.4 α_ngram EMA {:.3} (gate > 0.85); \
         §7.3 tree probes: {}; n-gram errors: {}; gpu attached: {} (gpu_errors {})",
        locked.session_exact_copy_queries(1).unwrap_or_default(),
        locked.session_alpha_ngram(1).unwrap_or_default(),
        locked.session_tree_queries(1).unwrap_or_default(),
        locked.ngram_errors(),
        locked.gpu_attached(),
        locked.gpu_errors()
    );
    println!(
        "note: the burst stream is the file exactly (the §12 record/replay gate) — \
         the exact_copy_bursts tests pin it"
    );
}
