//! Runnable demo of the §12 Days 17–20 tree-verify seam (the row's
//! "tree verify" noun) through the real daemon end-to-end:
//!
//! 1. a structured "repo file" span is appended; prefill bulk-inserts
//!    its n-grams into the session's §7.2 index,
//! 2. a grammar-forced token cycle (§7.2 source 3) makes the drafted
//!    continuations the model's own argmax, so the §7.3 "Hybrid Tree
//!    (`W ≤ 8`) … root = last committed token" — built per iteration
//!    from the n-gram index — is verified by the §7.5 "temperature = 0:
//!    argmax comparison along the tree path" walk,
//! 3. accepted draft nodes are committed through the real forward and
//!    the burst goes out in one `E2aSlot` with `accepted_depth` ≥ 1
//!    (§2.2 "One `E2aSlot` per iteration carries up to 8 committed
//!    tokens: the harness sees bursts") — multi-token iterations
//!    instead of one-token rounds.
//!
//! On a Metal host the two-CB iteration additionally verifies each
//! forwarded token's GPU decode against the host oracle (fail-open).
//!
//! ```sh
//! cargo run -p kestreld --example tree_verify
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-tree-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    // The structured-trace grammar: the literal token cycle (§7.2
    // source 3 — grammar-forced tokens "grow `W` for free" and feed the
    // n-gram draft).
    let cycle = [50u32, 60, 70];
    let literal: Vec<u32> = cycle.iter().copied().cycle().take(12).collect();
    daemon.register_grammar(7, compile_literal_tokens(config.vocab, &literal));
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

    // 1. The "repo file": one cycle of the structured trace. Prefill
    //    bulk-inserts its 3-grams/2-grams (§7.2 (a)).
    let repo_file: Vec<u32> = cycle.to_vec();
    client
        .append_tokens(1, &repo_file, true)
        .expect("append repo file");
    println!("appended repo file {repo_file:?} (bulk-inserted at prefill, §7.2 (a))");

    // 2. Grammar-forced cycle: the drafted continuations are the masked
    //    argmax, so the §7.5 walk accepts them — bursts with
    //    `accepted_depth` ≥ 1 (§2.2).
    let committed = client.generate(1, 12, 0, 7, 0).expect("generate");
    println!("tree-verified commits: {committed:?}");

    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    let locked = daemon.lock().expect("daemon mutex");
    println!(
        "deepest §7.5 acceptance: {} drafted tokens in one iteration; \
         last burst depth {}",
        locked.session_max_accepted_depth(1).unwrap_or_default(),
        locked.session_last_accepted_depth(1).unwrap_or_default(),
    );
    println!(
        "§7.3 tree probes: {} deep draft queries; §7.2 commit-time drafts: {}; \
         n-gram errors: {}; gpu attached: {} (gpu_errors {})",
        locked.session_tree_queries(1).unwrap_or_default(),
        locked.session_draft_queries(1).unwrap_or_default(),
        locked.ngram_errors(),
        locked.gpu_attached(),
        locked.gpu_errors()
    );
    println!(
        "note: the burst stream is token-exact against sequential decode \
         (the §12 record/replay gate) — the tree_verify_bursts tests pin it"
    );
}
