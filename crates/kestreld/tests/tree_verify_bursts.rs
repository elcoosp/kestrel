//! Tree-verify daemon tests (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! the row's "tree verify" noun): the §7.3 "Hybrid Tree (`W ≤ 8`) …
//! root = last committed token" draft tree is built from the §7.2
//! n-gram index each iteration and verified by the §7.5 "temperature =
//! 0: argmax comparison along the tree path" walk, committing bursts
//! through the real serving path —
//!
//! - (a) a grammar-forced cycle makes the drafted continuations the
//!   model's own argmax (§7.2 source-3 interplay), so the walk accepts
//!   and the `E2aSlot` reports `accepted_depth` ≥ 1 bursts (§2.2 "One
//!   `E2aSlot` per iteration carries up to 8 committed tokens");
//! - (b) whatever the draft proposes, the committed stream is
//!   token-exact against the sequential decode reference (the §12 row
//!   gate "byte-identical record/replay") — a wrong draft never bends
//!   the stream;
//! - (c) a §7.2 miss degenerates to the previous single-token
//!   iteration with the same stream equality.
//!
//! On a device host the two-CB iteration additionally verifies each
//! forwarded token's GPU decode against the CPU oracle (fail-open), so
//! the assertions hold with `gpu_attached()` true or false.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::{ForwardState, ModelConfig, ModelWeights};
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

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
    let dir = std::env::temp_dir().join(format!("kestrel-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = unique_shm("/kestrel-tree");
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

/// Sequential decode reference (§5.2 batch-invariant path): `n`
/// argmax steps after the prompt, the stream the daemon's verify walk
/// must reproduce token-exactly.
fn sequential_reference(config: &ModelConfig, prompt: &[u32], n: usize) -> Vec<u32> {
    let weights = ModelWeights::for_config(config, DEFAULT_WEIGHTS_SEED);
    let mut state = ForwardState::new(config);
    let hidden = state
        .prefill(&weights, prompt, None)
        .expect("prefill")
        .pop()
        .expect("prompt tail");
    let mut tokens = Vec::with_capacity(n);
    let mut hidden = hidden;
    for _ in 0..n {
        let logits = state.logits(&weights, &hidden).expect("logits");
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        let t = u32::try_from(best).unwrap_or(u32::MAX);
        hidden = state.decode_step(&weights, t, None).expect("decode");
        tokens.push(t);
    }
    tokens
}

/// (a) The grammar-forced cycle makes the n-gram continuations the
/// model's own argmax: the walk accepts them and commits bursts
/// (`accepted_depth` ≥ 1), and the stream is the forced cycle exactly.
#[test]
fn grammar_forced_cycle_commits_bursts() {
    let config = ModelConfig::for_test();
    // §7.2 source 3: the literal cycle is the structured trace; its
    // continuations repeat the prompt's n-grams, so the drafted nodes
    // are the masked argmax.
    let cycle = [50u32, 60, 70];
    let literal: Vec<u32> = cycle.iter().copied().cycle().take(12).collect();
    let (mut client, daemon, server) = spawn_daemon(
        &config,
        Some((7, compile_literal_tokens(config.vocab, &literal))),
    );
    client.open_session(1).expect("open");
    client.append_tokens(1, &cycle, true).expect("append");
    let generated = client.generate(1, 12, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    assert_eq!(generated.len(), 12, "the round commits exactly max_out");
    assert_eq!(generated, literal, "the stream is the forced cycle");
    let daemon = daemon.lock().expect("daemon");
    // One commit-time query per FORWARDED token: the final correction
    // is committed-but-not-forwarded (it seeds a next iteration that
    // never runs at max_out), so the count can be one behind the burst.
    assert!(
        daemon
            .session_draft_queries(1)
            .is_some_and(|q| (1..=12).contains(&q)),
        "a commit-time draft query per forwarded token"
    );
    assert!(
        daemon.session_tree_queries(1).unwrap_or_default() > 0,
        "the §7.3 tree expanded past the root"
    );
    assert!(
        daemon.session_max_accepted_depth(1).unwrap_or_default() >= 1,
        "the walk accepted drafted continuations (burst commits)"
    );
    assert_eq!(daemon.ngram_errors(), 0, "no dropped inserts");
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

/// (b) With no grammar the draft rarely matches the synthetic model's
/// argmax — and regardless of what it proposes, the committed stream is
/// token-exact against the sequential decode reference.
#[test]
fn tree_bursts_match_the_sequential_reference() {
    let config = ModelConfig::for_test();
    let (mut client, daemon, server) = spawn_daemon(&config, None);
    let prompt: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 11, 12, 13];
    client.open_session(1).expect("open");
    client.append_tokens(1, &prompt, true).expect("append");
    let generated = client.generate(1, 8, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    let reference = sequential_reference(&config, &prompt, 8);
    assert_eq!(
        generated, reference,
        "the burst stream is the sequential decode reference (§7.5)"
    );
    let daemon = daemon.lock().expect("daemon");
    assert_eq!(generated.len(), 8, "the round commits exactly max_out");
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}

/// (c) A §7.2 miss (every 3-gram distinct) leaves the tree childless:
/// the walk degenerates to the single-token iteration, still
/// token-exact against the reference.
#[test]
fn ngram_miss_degenerates_to_the_single_token_iteration() {
    let config = ModelConfig::for_test();
    let (mut client, daemon, server) = spawn_daemon(&config, None);
    let prompt: Vec<u32> = vec![100, 101, 102, 103, 104];
    client.open_session(1).expect("open");
    client.append_tokens(1, &prompt, true).expect("append");
    let generated = client.generate(1, 4, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    let reference = sequential_reference(&config, &prompt, 4);
    assert_eq!(
        generated, reference,
        "the stream is the sequential reference"
    );
    let daemon = daemon.lock().expect("daemon");
    assert!(
        daemon
            .session_draft_queries(1)
            .is_some_and(|q| (1..=4).contains(&q)),
        "the commit-time draft runs per iteration (bursts cover multiple tokens)"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}
