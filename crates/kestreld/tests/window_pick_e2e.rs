//! §7.4 window-controller daemon tests (`docs/ARCHITECTURE.md` §12,
//! Days 17–20, the row's "cost-aware controller" noun): the
//! per-iteration pick of "(`mode`, `W_cap`, `d_mtp`) among precompiled ICB
//! variants (`Tree W≤8`, `ExactCopy W=16`) to maximize gain" (§7.4)
//! driven end-to-end through the real serving path — the generate
//! loop consults the controller before every verify iteration, and the
//! pick steers which §7.3 topology `tree_build` emits:
//!
//! - (a) the forced verbatim re-emission of an appended "repo file"
//!   drives the §7.4 α EMA over the §7.2.1 arm gate; the controller's
//!   argmax then picks the `ExactCopy` variant (the W = 16 chain) and
//!   the burst stream is the file exactly (the §12 record/replay gate);
//! - (b) the plain tree path: without a grammar the MTP chain still
//!   gets its bootstrap measurement (the unmeasured source's first α
//!   observation), the measured acceptance falls, and the pick keeps
//!   the `HybridTree` variant with `d_mtp = 0` (the source's E credit
//!   never pays its `B_draft` here), the window cap obeys the picked
//!   `W_cap`, and the stream is token-exact against the sequential
//!   decode reference.
//!
//! On a device host the two-CB iteration additionally verifies each
//! forwarded token's GPU decode against the CPU oracle (fail-open), so
//! the assertions hold with `gpu_attached()` true or false.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::controller::WindowMode;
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
    let dir = std::env::temp_dir().join(format!("kestrel-winpick-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = format!("/kestrel-winpick-{tag}-{}", std::process::id());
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
/// argmax steps after the prompt.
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

/// (a) The armed exact-copy pick: the α EMA crosses the §7.2.1 gate,
/// the controller's argmax switches the mode to `ExactCopy` (the §7.3
/// `W = 16` chain — every accepted iteration keeps α above the
/// crossover), and the verbatim file commits exactly. Tree picks ran
/// first (the mode transition is the controller deciding).
#[test]
fn controller_picks_the_exact_copy_chain_through_the_serving_path() {
    let config = ModelConfig::for_test();
    // The "Tier 1 repo file": 60 distinct tokens (every 4-gram unique).
    let file: Vec<u32> = (300..360).collect();
    let (mut client, daemon, server) = spawn_daemon(
        "armed",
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
    let picks = daemon.session_window_picks(1).unwrap_or_default();
    assert!(picks >= 1, "every verify iteration recorded a §7.4 pick");
    let last = daemon
        .session_last_window_pick(1)
        .expect("the last pick is recorded");
    assert_eq!(
        last.mode,
        WindowMode::ExactCopy,
        "the armed argmax picked the §7.3 W=16 chain (last pick: {last:?})"
    );
    assert_eq!(last.w_cap, 16, "the chain window is the §7.2.1 W=16");
    assert_eq!(last.d_mtp, 0, "the chain drafts with d_mtp = 0");
    assert!(
        daemon.session_exact_copy_queries(1).unwrap_or_default() >= 1,
        "the picked chain ran (tree picks happened first: {picks} total)"
    );
    assert!(
        daemon.session_max_accepted_depth(1).unwrap_or_default() == 15,
        "a full 15-draft chain was accepted in one iteration"
    );
    assert_eq!(daemon.ngram_errors(), 0, "no dropped inserts");
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

/// (b) The plain tree path: no grammar → drafts never accepted → the
/// n-gram α stays low → the trigger never arms; the MTP chain gets its
/// bootstrap measurement, its α falls (the unconstrained chain rarely
/// matches the real forward's argmax), and the controller keeps the
/// `HybridTree` variant with `d_mtp = 0` (the source's E credit never
/// pays its `B_draft` at this acceptance); the stream is token-exact
/// against the sequential decode reference.
#[test]
fn tree_picks_stay_token_exact_without_a_grammar() {
    let config = ModelConfig::for_test();
    let file: Vec<u32> = (300..330).collect();
    let (mut client, daemon, server) = spawn_daemon("tree", &config, None);
    client.open_session(1).expect("open");
    client.append_tokens(1, &file, true).expect("append");
    let generated = client.generate(1, 8, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    let reference = sequential_reference(&config, &file, 8);
    assert_eq!(
        generated, reference,
        "the stream is the sequential reference"
    );
    let daemon = daemon.lock().expect("daemon");
    let picks = daemon.session_window_picks(1).unwrap_or_default();
    assert!(picks >= 1, "every verify iteration recorded a §7.4 pick");
    let last = daemon
        .session_last_window_pick(1)
        .expect("the last pick is recorded");
    assert_eq!(
        last.mode,
        WindowMode::HybridTree,
        "the unarmed argmax stays on the hybrid tree"
    );
    assert!(
        last.w_cap <= 8,
        "the picked cap obeys the §7.3 W ≤ 8 window ({last:?})"
    );
    assert_eq!(
        last.d_mtp, 0,
        "the measured MTP source's E credit never pays its B_draft here"
    );
    assert_eq!(
        daemon.session_exact_copy_queries(1).unwrap_or_default(),
        0,
        "the disarmed trigger never fired"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}
