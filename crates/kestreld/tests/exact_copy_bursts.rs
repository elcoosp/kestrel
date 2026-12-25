//! `ExactCopy` daemon tests (`docs/ARCHITECTURE.md` §12, Days 17–20, the
//! row's "`ExactCopy` W=16 linear variant" noun): the §7.2.1 long-span
//! mode — "When a unique 4-gram match occurs inside an active Tier 1
//! file during an edit/diff span (and `α_ngram > 0.85`), `tree_build`
//! emits a **linear 16-token chain** (no tree branching, `d_mtp = 0`)"
//! — driven end-to-end through the real serving path:
//!
//! - (a) a "repo file" span appended at prefill is the Tier 0/1
//!   content; a literal grammar forcing its exact re-emission makes
//!   every drafted continuation the masked argmax (§7.2 source 3), so
//!   the §7.4 α EMA crosses the 0.85 gate and the §7.3 linear
//!   `W = 16` chain fires — the burst accepts up to 15 drafted tokens
//!   in one iteration and publishes across consecutive `E2aSlot`s (one
//!   slot carries 8; the harness pops through to `finish`);
//! - (b) the committed stream is exactly the forced literal (the §12
//!   row gate "byte-identical record/replay" — a verbatim copy that the
//!   model agrees with must bend nothing);
//! - (c) with the drafts not accepted (no grammar), the α EMA stays
//!   under the gate: no exact-copy iteration fires, and the stream is
//!   still token-exact against the sequential decode reference.
//!
//! On a device host the two-CB iteration additionally verifies each
//! forwarded token's GPU decode against the CPU oracle (fail-open), so
//! the assertions hold with `gpu_attached()` true or false.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::tree::EXACT_COPY_ALPHA_GATE;
use kestrel_core::{ModelConfig, ModelWeights};
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

type JoinHandle = std::thread::JoinHandle<std::io::Result<bool>>;

/// Real daemon serving one connection on a socketpair, shared with the
/// test through a mutex so post-shutdown state stays inspectable. The
/// grammar registers BEFORE the serve thread starts (the serve loop
/// holds the daemon mutex for the connection's lifetime).
fn spawn_daemon(
    tag: &str,
    config: &ModelConfig,
    grammar: Option<(u32, kestrel_grammar::TokenDfa)>,
) -> (Client, Arc<Mutex<Daemon>>, JoinHandle) {
    let dir = std::env::temp_dir().join(format!("kestrel-xcopy-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = format!("/kestrel-xcopy-{tag}-{}", std::process::id());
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
/// argmax steps after the prompt — the stream the exact-copy path must
/// reproduce token-exactly.
fn sequential_reference(config: &ModelConfig, prompt: &[u32], n: usize) -> Vec<u32> {
    let weights = ModelWeights::for_config(config, DEFAULT_WEIGHTS_SEED);
    let mut state = kestrel_core::ForwardState::new(config);
    let mut hidden = state
        .prefill(&weights, prompt, None)
        .expect("prefill")
        .pop()
        .expect("prompt tail");
    let mut tokens = Vec::with_capacity(n);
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

/// (a)+(b) The forced re-emission of the "repo file": the α EMA crosses
/// the §7.2.1 gate, the linear `W = 16` chain fires (the trigger's
/// unique 4-gram match lies inside the bulk-inserted span), and the
/// 16-token bursts go out across consecutive `E2aSlot`s — the stream is
/// the forced literal exactly.
#[test]
fn exact_copy_bursts_fire_through_the_serving_path() {
    let config = ModelConfig::for_test();
    // The "Tier 1 repo file": 60 distinct tokens (every 4-gram unique in
    // the index — the §7.2.1 uniqueness precondition).
    let file: Vec<u32> = (300..360).collect();
    let (mut client, daemon, server) = spawn_daemon(
        "burst",
        &config,
        Some((7, compile_literal_tokens(config.vocab, &file))),
    );
    client.open_session(1).expect("open");
    client.append_tokens(1, &file, true).expect("append");
    let generated = client.generate(1, 60, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    assert_eq!(
        generated, file,
        "the verbatim copy commits the file exactly"
    );
    let daemon = daemon.lock().expect("daemon");
    let alpha = daemon.session_alpha_ngram(1).unwrap_or_default();
    assert!(
        alpha > EXACT_COPY_ALPHA_GATE,
        "the accepted drafts drove α ({alpha}) over the §7.2.1 gate"
    );
    let queries = daemon.session_exact_copy_queries(1).unwrap_or_default();
    assert!(
        queries >= 1,
        "the exact-copy trigger fired ({queries} iterations)"
    );
    assert_eq!(
        daemon.session_max_accepted_depth(1).unwrap_or_default(),
        15,
        "the §7.3 W=16 window accepted a full 15-draft chain in one iteration"
    );
    assert_eq!(daemon.ngram_errors(), 0, "no dropped inserts");
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

/// (c) No grammar: the drafted continuations are not the model's argmax,
/// so the α EMA never crosses the §7.2.1 gate — no exact-copy iteration
/// fires — and the committed stream is still token-exact against the
/// sequential decode reference.
#[test]
fn disarmed_alpha_never_triggers_the_exact_copy() {
    let config = ModelConfig::for_test();
    let file: Vec<u32> = (300..330).collect();
    let (mut client, daemon, server) = spawn_daemon("disarmed", &config, None);
    client.open_session(1).expect("open");
    client.append_tokens(1, &file, true).expect("append");
    let generated = client.generate(1, 8, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    let reference = sequential_reference(&config, &file, 8);
    assert_eq!(
        generated, reference,
        "the stream is the sequential decode reference"
    );
    let daemon = daemon.lock().expect("daemon");
    assert!(
        daemon.session_alpha_ngram(1).unwrap_or_default() <= EXACT_COPY_ALPHA_GATE,
        "unaccepted drafts keep α under the gate"
    );
    assert_eq!(
        daemon.session_exact_copy_queries(1).unwrap_or_default(),
        0,
        "the disarmed trigger never fired"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}
