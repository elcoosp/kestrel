//! Runnable demo of the §12 Days 17–20 slice-1 seam: the §7.2 n-gram
//! draft index through the real daemon end-to-end —
//!
//! 1. a "Tier 1 repo file" span is appended; prefill bulk-inserts its
//!    3-grams and 2-grams into the session's open-addressed table
//!    (§7.2 (a) "Tier 0/1 repo files … inserted by a bulk kernel at
//!    prefill"),
//! 2. every generated token is committed through the real hybrid
//!    forward and its n-grams enter the index (§7.2 (b) "every
//!    committed token, inserted by `accept_commit`"),
//! 3. after every commit the standard-mode draft — "matches the last 3
//!    (fallback: last 2) committed tokens … copies up to 6 continuation
//!    tokens" — is taken; on a device host the two-CB iteration's
//!    static `CB_B` tail (`ngram_insert` + `ngram_draft`) is verified
//!    bitwise against this host oracle each iteration.
//!
//! The structured phase drives the grammar-forced cycle `[50, 60, 70] ×
//! 2` over a one-cycle prompt: the forced tokens repeat the prompt's
//! n-grams, so the later commits draft the earlier occurrences' real
//! continuations (the §7.2 source-3 interplay — forced tokens "grow `W`
//! for free" and feed the n-gram draft).
//!
//! ```sh
//! cargo run -p kestreld --example ngram_draft
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-ngram-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-ngram-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    // The structured-trace grammar: the literal token cycle (§7.2
    // source 3 — grammar-forced tokens with acceptance 1.0).
    daemon.register_grammar(
        7,
        compile_literal_tokens(config.vocab, &[50, 60, 70, 50, 60, 70]),
    );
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
    //    bulk-inserts its 3-grams/2-grams.
    let repo_file: Vec<u32> = vec![50, 60, 70];
    client
        .append_tokens(1, &repo_file, true)
        .expect("append repo file");
    println!("appended repo file {repo_file:?} (bulk-inserted at prefill, §7.2 (a))");

    // 2. Grammar-forced cycle: every commit inserts its n-grams
    //    (§7.2 (b)) and takes the standard-mode draft.
    let committed = client.generate(1, 6, 0, 7, 0).expect("generate");
    println!("grammar-forced commits: {committed:?}");

    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    let locked = daemon.lock().expect("daemon mutex");
    println!(
        "draft after the last commit (last-3, fallback last-2, ≤6 continuations): {:?}",
        locked.session_draft(1).unwrap_or_default()
    );
    println!(
        "draft queries: {} commits; n-gram errors: {}; gpu attached: {} (gpu_errors {})",
        locked.session_draft_queries(1).unwrap_or_default(),
        locked.ngram_errors(),
        locked.gpu_attached(),
        locked.gpu_errors()
    );
    println!(
        "note: on a Metal host the static CB_B tail (ngram_insert + ngram_draft) \
         is verified bitwise against this host table each iteration"
    );
}
