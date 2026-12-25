//! Forced-token daemon tests (`docs/ARCHITECTURE.md` §12, Days 21–23,
//! the row's "forced tokens" noun): §7.2 source 3 — "Grammar-forced
//! tokens. When the DFA has exactly one legal continuation (JSON
//! punctuation, fixed keys), tokens are _forced_ — `W` grows for free
//! and acceptance is 1.0" — and §9's "Forced-token fast path … skips
//! sampling entirely". The daemon's decision layer takes the forced
//! continuation without touching a sampler:
//!
//! - (a) the pre-tree seed pick (`next_token`) returns the DFA state's
//!   single legal token before any logits/sampling work — the
//!   per-session counter proves the fast path ran;
//! - (b) §7.3 `tree_build` "Merges n-gram branch + MTP branch + forced
//!   tokens": forced continuations grow the §7.3 window even when both
//!   draft sources have nothing to offer, and the §7.5 walk accepts
//!   them (acceptance 1.0) as `accepted_depth ≥ 1` bursts;
//! - (c) the row's exit gate — "100 % tool-call schema validity": a
//!   grammar-constrained round emits exactly the schema's token
//!   sequence (the DFA accepts the whole stream).

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

/// Unique SHM name per call: cargo runs one binary's tests in
/// parallel threads, and two daemons with the same per-pid name
/// truncate each other's segment at init (the §2.1 `shm_open` semantics
/// make names live until the daemon unlinks).
fn unique_shm(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    format!(
        "{prefix}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    )
}

type JoinHandle = std::thread::JoinHandle<std::io::Result<bool>>;

/// Real daemon serving one connection on a socketpair, shared with the
/// test through a mutex so post-shutdown state stays inspectable. The
/// grammar registers BEFORE the serve thread starts (the serve loop
/// holds the daemon mutex for the connection's lifetime).
fn spawn_daemon(
    config: &ModelConfig,
    grammar: Option<(u32, kestrel_grammar::TokenDfa)>,
) -> (Client, Arc<Mutex<Daemon>>, JoinHandle) {
    let dir = std::env::temp_dir().join(format!("kestrel-forced-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = unique_shm("/kestrel-forced");
    let mut daemon = Daemon::new(config.clone(), &shm_name, None, dir).expect("daemon init");
    if let Some((id, dfa)) = grammar {
        daemon.register_grammar(id, dfa);
    }
    let daemon = Arc::new(Mutex::new(daemon));
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let shared = Arc::clone(&daemon);
    let server = std::thread::spawn(move || {
        shared
            .lock()
            .expect("daemon mutex")
            .serve_one_connection(server_stream)
    });
    let client = Client::from_stream(client_stream, config.config_hash()).expect("handshake");
    (client, daemon, server)
}

/// (a)+(c) A tool-call schema compiled as a literal token sequence,
/// generated on the seeded-sampler path (`sampler = 1` — the sequential
/// loop routes every pick through `next_token`): the round emits exactly
/// that sequence (the row's "100 % tool-call schema validity" gate —
/// the DFA accepts the whole stream by construction), and every one of
/// the picks was taken through the §9 forced fast path — returned
/// straight from the automaton, skipping the logits computation and the
/// sampler's Gumbel draw — so the per-session counter counts the whole
/// round and the stream stays deterministic under sampling.
#[test]
fn forced_stream_is_the_schema_and_skips_sampling() {
    let config = ModelConfig::for_test();
    // A "tool call" skeleton: fixed keys and punctuation the DFA leaves
    // one legal continuation for, per §7.2 source 3's JSON example.
    let schema: Vec<u32> = [40u32, 41, 42, 43, 44, 45, 46, 47, 48, 49].to_vec();
    let dfa = compile_literal_tokens(config.vocab, &schema);
    assert!(dfa.accepts(&schema), "the schema accepts its own sequence");
    let (mut client, daemon, server) = spawn_daemon(&config, Some((9, dfa)));
    // A prompt that shares nothing with the schema: the n-gram source
    // has no continuations to offer, so every generated token is forced.
    let prompt: Vec<u32> = vec![100, 101, 102, 103, 104];
    client.open_session(1).expect("open");
    client.append_tokens(1, &prompt, true).expect("append");
    let generated = client
        .generate(1, schema.len() as u32, 1, 9, 0)
        .expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    assert_eq!(
        generated, schema,
        "the stream is exactly the schema-valid sequence"
    );
    let daemon = daemon.lock().expect("daemon");
    assert_eq!(
        daemon.session_forced_picks(1),
        Some(u64::try_from(schema.len()).unwrap_or(u64::MAX)),
        "every pick took the §9 forced fast path (the sampler never ran)"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

/// (b) §7.3 `tree_build` merges the forced branch: with both draft
/// sources empty (no n-gram continuations, no MTP pick), the forced
/// continuations alone grow the §7.3 window — the walk accepts the
/// chain (acceptance 1.0) and the burst commits `accepted_depth ≥ 1`.
#[test]
fn forced_nodes_grow_the_tree_without_draft_sources() {
    let config = ModelConfig::for_test();
    let cycle = [50u32, 60, 70, 80, 90, 51, 61, 71, 81, 91];
    let literal: Vec<u32> = cycle.iter().copied().cycle().take(16).collect();
    let (mut client, daemon, server) = spawn_daemon(
        &config,
        Some((7, compile_literal_tokens(config.vocab, &literal))),
    );
    let prompt: Vec<u32> = vec![200, 201, 202, 203, 204];
    client.open_session(1).expect("open");
    client.append_tokens(1, &prompt, true).expect("append");
    let generated = client.generate(1, 16, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    assert_eq!(generated, literal, "the stream is the forced cycle");
    let daemon = daemon.lock().expect("daemon");
    assert!(
        daemon.session_max_accepted_depth(1).unwrap_or_default() >= 1,
        "forced nodes filled the §7.3 window (W grows for free)"
    );
    assert!(
        daemon.session_forced_picks(1).unwrap_or_default() > 0,
        "the forced branch is counted per session"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}
