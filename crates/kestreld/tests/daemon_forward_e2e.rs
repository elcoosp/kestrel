//! Slice-1 acceptance tests for the §12 Days 9–12 row
//! (`docs/ARCHITECTURE.md`): the daemon's generation loop must run the
//! real hybrid forward (`kestrel-core::forward`) instead of scoring
//! hash embeddings — the README pins this as "the Days 9–12 GPU-loop
//! work" and ARCHITECTURE.md §6 defines the two-command-buffer
//! iteration whose CPU-reference half this slice wires end-to-end.
//!
//! Observable behavior proven here, through the real daemon seam (UDS
//! frames + SHM ring, `kestrel-sdk::Client` on the other end):
//! 1. committed Generate tokens are exactly the ones a standalone
//!    `ForwardState` produces for the same prefix (greedy argmax over
//!    real logits, Axiom 5 determinism);
//! 2. per-layer routing traces are recorded for every daemon-committed
//!    token (§12 Days 4–8 traces, feeding the Days 9–12 ρ measurement);
//! 3. restore replays the persisted token chain, so the adopted session
//!    continues exactly where the checkpoint left off.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights};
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

/// Real daemon serving one connection on a socketpair, shared with the
/// test through a mutex so post-shutdown state stays inspectable.
fn spawn_daemon(config: &ModelConfig) -> (Client, Arc<Mutex<Daemon>>, JoinHandle) {
    let dir = std::env::temp_dir().join(format!("kestrel-fwd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = unique_shm("/kestrel-fwd");
    let daemon = Daemon::new(config.clone(), &shm_name, None, dir).expect("daemon init");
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

type JoinHandle = std::thread::JoinHandle<std::io::Result<bool>>;

/// Greedy continuation through the standalone full hybrid forward: the
/// reference the daemon must reproduce token-for-token.
fn standalone_generate(
    config: &ModelConfig,
    weights: &ModelWeights,
    prefix: &[u32],
    n: usize,
) -> Vec<u32> {
    let mut fs = ForwardState::new(config);
    let hiddens = fs.prefill(weights, prefix, None).expect("prefill");
    let mut hidden = hiddens.last().expect("post-prefix hidden").clone();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let logits = fs.logits(weights, &hidden).expect("logits");
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        let token = u32::try_from(best).expect("vocab fits u32");
        out.push(token);
        hidden = fs.decode_step(weights, token, None).expect("decode");
    }
    out
}

/// §12 Days 9–12 (CPU-reference half): daemon Generate commits the same
/// tokens as the standalone hybrid forward for the same prefix.
#[test]
fn daemon_generate_matches_standalone_forward() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
    let prefix = [1u32, 2, 3, 4, 5];
    let n = 6usize;

    let (mut client, daemon, server) = spawn_daemon(&config);
    client.open_session(1).expect("open");
    client.append_tokens(1, &prefix, true).expect("append");
    let committed = client
        .generate(1, u32::try_from(n).expect("n fits"), 0, 0, 0)
        .expect("generate");
    let expected = standalone_generate(&config, &weights, &prefix, n);
    assert_eq!(
        committed.len(),
        n,
        "daemon must commit exactly max_out tokens"
    );
    assert_eq!(
        committed, expected,
        "daemon tokens must match the real forward, not hash-embedding scores"
    );
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    drop(daemon);
}

/// §12 Days 4–8 traces recorded through the daemon: one routing event
/// per (layer, token) across append + generate — the input the Days
/// 9–12 ρ measurement consumes. The daemon is inspected only after the
/// serve loop returns (it runs while holding the mutex).
#[test]
fn daemon_records_per_layer_routing_traces() {
    let config = ModelConfig::for_test();
    let (mut client, daemon, server) = spawn_daemon(&config);
    client.open_session(1).expect("open");
    client.append_tokens(1, &[1, 2, 3], true).expect("append");
    client.generate(1, 2, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    let events = daemon
        .lock()
        .expect("daemon mutex")
        .routing_events(1)
        .expect("session 1 exists");
    assert_eq!(
        events,
        config.n_layers * 5,
        "one routing event per (layer, token): 3 appended + 2 generated"
    );
    assert!(
        daemon
            .lock()
            .expect("daemon mutex")
            .routing_events(9)
            .is_none(),
        "unknown session reports no traces"
    );
}

/// A round ending on a full 8-token burst is followed by an empty
/// `finish` terminator slot; the next Generate round must still commit
/// its full `max_out` (regression: the client stopped at `max_out`,
/// leaving the terminator to be popped by the next round → 0 tokens).
#[test]
fn consecutive_generate_rounds_commit_fully() {
    let config = ModelConfig::for_test();
    let (mut client, _daemon, server) = spawn_daemon(&config);
    client.open_session(1).expect("open");
    client.append_tokens(1, &[1, 2, 3], true).expect("append");
    let first = client.generate(1, 16, 0, 0, 0).expect("generate round 1");
    assert_eq!(first.len(), 16, "round 1 commits 16 tokens");
    let second = client.generate(1, 16, 0, 0, 0).expect("generate round 2");
    assert_eq!(
        second.len(),
        16,
        "round 2 must not be cut short by round 1's finish terminator"
    );
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
}

/// §8.5/README: restore replays the persisted token chain (`.kpfx` v2),
/// so the adopted session continues exactly like the original one.
#[test]
fn restore_replays_the_token_chain() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
    let dir = std::env::temp_dir().join(format!("kestrel-fwd-restore-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = unique_shm("/kestrel-fwd-restore");
    let daemon = Daemon::new(config.clone(), &shm_name, None, dir.clone()).expect("daemon");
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

    client.open_session(1).expect("open");
    client
        .append_tokens(1, &[7, 8, 9, 10], true)
        .expect("append");
    client.generate(1, 3, 0, 0, 0).expect("generate");
    client.checkpoint(1).expect("checkpoint");
    let snap_path = dir.join("snap-0000000000000001.kpfx");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !snap_path.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(snap_path.exists(), "checkpoint file must exist");
    client
        .restore(snap_path.to_string_lossy().as_bytes())
        .expect("restore");
    client.open_session(3).expect("open restored");
    let continued = client.generate(3, 2, 0, 0, 0).expect("generate adopted");

    // The original session 1 holds [7,8,9,10] + 3 generated tokens; the
    // adopted session must continue that chain from the same state.
    let expected = standalone_generate(&config, &weights, &[7, 8, 9, 10], 3 + 2);
    assert_eq!(
        continued[..],
        expected[3..],
        "adopted session must continue the replayed chain"
    );
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
}
