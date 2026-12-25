//! §7.2 source-2 MTP chain daemon tests (`docs/ARCHITECTURE.md` §12,
//! Days 17–20, the row's "block-parallel/sequential MTP chain" noun):
//! the sequential fallback "runs `d ∈ {0..3}` passes" of "`rmsnorm →
//! mtp_block → shared lm_head rows (masked) → sample`" and its drafts
//! feed the §7.4 pick's `d_mtp` — driven end-to-end through the real
//! serving path:
//!
//! - (a) the forced re-emission of an appended "repo file" accepts the
//!   MTP-drafted branch (the masked head drafts the forced token, the
//!   §7.5 walk accepts it), the §7.4 α EMA for the MTP source climbs,
//!   and the pick's argmax moves depth onto `d_mtp ≥ 1` — the chain
//!   the pick paid its `B_draft` for is the branch `tree_build` emits;
//! - (b) without a grammar the MTP drafts are verified like any other
//!   draft: the committed stream stays token-exact against the
//!   sequential decode reference (the row's record/replay gate)
//!   whether or not the pick armed the chain.
//!
//! On a device host the two-CB iteration additionally verifies each
//! forwarded token's GPU decode against the CPU oracle (fail-open), so
//! the assertions hold with `gpu_attached()` true or false.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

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
    let dir = std::env::temp_dir().join(format!("kestrel-mtp-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = format!("/kestrel-mtp-{tag}-{}", std::process::id());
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

/// The test geometry: the small reference model with the plan's
/// `mtp_kmax` (§4.1 "`MTP K_max`") restored to 3 so the §7.4 pick can
/// enumerate the full `d ∈ {0..3}` sweep.
fn mtp_config() -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.mtp_kmax = 3;
    config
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

/// (a) The forced regime: the literal grammar accepts every drafted
/// token, the MTP branch's α EMA climbs, and the §7.4 pick moves the
/// window depth onto the MTP source (`d_mtp ≥ 1` — the pick's
/// `B_draft` buys real E credit). The chain is counted per session.
#[test]
fn the_mtp_chain_drafts_through_the_serving_path() {
    let config = mtp_config();
    // The "Tier 1 repo file": 40 distinct tokens (every 4-gram unique).
    let file: Vec<u32> = (300..340).collect();
    let (mut client, daemon, server) = spawn_daemon(
        "forced",
        &config,
        Some((7, compile_literal_tokens(config.vocab, &file))),
    );
    client.open_session(1).expect("open");
    client.append_tokens(1, &file, true).expect("append");
    let generated = client.generate(1, 40, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    assert_eq!(generated, file, "the forced stream is the file exactly");
    let daemon = daemon.lock().expect("daemon");
    let picks = daemon.session_window_picks(1).unwrap_or_default();
    assert!(
        picks >= 2,
        "several verify iterations recorded picks ({picks})"
    );
    let alpha_mtp = daemon
        .session_alpha_mtp(1)
        .expect("the MTP source's α EMA exists");
    assert!(
        alpha_mtp >= 0.85,
        "the forced regime accepts the MTP drafts — α climbs ({alpha_mtp})"
    );
    let last = daemon
        .session_last_window_pick(1)
        .expect("the last pick is recorded");
    assert_eq!(
        last.mode,
        kestrel_core::WindowMode::HybridTree,
        "the forced tree stays the hybrid topology (no exact-copy fixture)"
    );
    assert!(
        last.d_mtp >= 1,
        "the argmax moved depth onto the measured MTP source (last pick: {last:?})"
    );
    assert!(
        daemon.session_mtp_drafts(1).unwrap_or_default() >= 1,
        "the chain drafted for the picked depth"
    );
    assert!(
        daemon.session_max_accepted_depth(1).unwrap_or_default() >= 1,
        "an MTP-drafted node was accepted"
    );
    assert_eq!(daemon.ngram_errors(), 0, "no dropped inserts");
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

/// (b) The unforced regime: MTP drafts are verified like any draft —
/// the committed stream is token-exact against the sequential decode
/// reference (the row's "byte-identical record/replay" gate), and the
/// source's acceptance is measured from the walk's outcomes.
#[test]
fn mtp_drafts_never_bend_the_stream() {
    let config = mtp_config();
    let file: Vec<u32> = (300..330).collect();
    let (mut client, daemon, server) = spawn_daemon("free", &config, None);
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
    assert!(
        daemon.session_window_picks(1).unwrap_or_default() >= 1,
        "the §7.4 pick ran per iteration"
    );
    assert!(
        daemon.session_alpha_mtp(1).is_some(),
        "the MTP source's acceptance was measured"
    );
    assert_eq!(daemon.ngram_errors(), 0);
    assert_eq!(daemon.gpu_errors(), 0);
}
