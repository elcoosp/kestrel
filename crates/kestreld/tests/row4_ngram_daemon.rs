//! Row 4 slice-1 daemon tests (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! slice 1): the generation loop keeps the §7.2 n-gram index fed and
//! drafts from it end to end —
//!
//! - (a) every appended span's 3-grams are bulk-inserted at prefill
//!   ("Tier 0/1 repo files and tool schemas inserted by a bulk kernel
//!   at prefill");
//! - (b) every committed token's 3-gram is inserted ("every committed
//!   token, inserted by `accept_commit`");
//! - the standard-mode draft ("matches the last 3 (fallback: last 2)
//!   committed tokens … copies up to 6 continuation tokens") is taken
//!   after every commit and observable per session.
//!
//! The host table follows the same fixed-order semantics as the Metal
//! kernels (the `row4_ngram` oracle pins); on a device host the two-CB
//! iteration additionally stages the history buffer and verifies the
//! GPU table/draft against this host oracle (fail-open), so the
//! assertions hold with `gpu_attached()` true or false.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_metal::cpu_ref::{NGRAM_SLOTS, ngram_bulk_insert_cpu, ngram_draft_cpu};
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
/// test through a mutex so post-shutdown state stays inspectable.
fn spawn_daemon(config: &ModelConfig) -> (Client, Arc<Mutex<Daemon>>, JoinHandle) {
    let dir = std::env::temp_dir().join(format!("kestrel-ngram-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = unique_shm("/kestrel-ngram");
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

/// The serve thread holds the daemon mutex while blocking on the next
/// frame, so state inspection happens strictly after Shutdown + join
/// (the row-3 test's pattern).
fn run_session(
    config: &ModelConfig,
    sid: u64,
    span: &[u32],
    n: u32,
) -> (Arc<Mutex<Daemon>>, Vec<u32>) {
    let (mut client, daemon, server) = spawn_daemon(config);
    client.open_session(sid).expect("open");
    client.append_tokens(sid, span, true).expect("append");
    let generated = client.generate(sid, n, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");
    (daemon, generated)
}

/// Append a span, generate one token, and require the draft to equal
/// the oracle's standard-mode draft over the resulting history: the
/// (a) prefill bulk insert and (b) per-commit inserts feed the same
/// table the oracle models, and the query happens after every commit.
fn expect_draft_after_generate(sid: u64, span: &[u32]) {
    let cfg = ModelConfig::for_test();
    let (daemon, generated) = run_session(&cfg, sid, span, 1);
    assert_eq!(generated.len(), 1, "one token generated");
    let mut history = span.to_vec();
    history.push(generated[0]);
    let pos = history.len() - 1;
    let mut oracle = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut oracle, &history, 0, history.len()).expect("oracle table");
    let expected = ngram_draft_cpu(&oracle, &history, pos);
    let daemon = daemon.lock().expect("daemon");
    assert_eq!(
        daemon.session_draft(sid).map(<[u32]>::to_vec),
        Some(expected),
        "draft matches the oracle after append + generate"
    );
    assert_eq!(
        daemon.session_draft_queries(sid),
        Some(1),
        "one draft query"
    );
    assert_eq!(daemon.ngram_errors(), 0, "no dropped inserts");
    assert_eq!(daemon.gpu_errors(), 0, "fail-open never latched");
}

#[test]
fn ngram_repeated_3gram_draft_end_to_end() {
    // The 3-gram (11, 12, 13) repeats; the last occurrence's draft must
    // be the earlier occurrence's committed continuations.
    expect_draft_after_generate(1, &[11, 12, 13, 14, 15, 16, 17, 11, 12, 13]);
}

#[test]
fn ngram_last2_fallback_draft_end_to_end() {
    // (7, 1, 2) occurs once; the (1, 2) last-2 fallback carries the
    // draft.
    expect_draft_after_generate(2, &[9, 9, 1, 2, 7, 1, 2]);
}

#[test]
fn ngram_no_match_drafts_nothing() {
    // Every 3-gram distinct: both the last-3 and last-2 probes miss.
    expect_draft_after_generate(3, &[100, 101, 102, 103, 104]);
}

#[test]
fn ngram_gpu_attach_contract() {
    // The two-CB loop carries the n-gram tail when it attaches (macOS
    // + device); off-device the daemon stays CPU-only and fail-open.
    let cfg = ModelConfig::for_test();
    let (daemon, generated) = run_session(&cfg, 4, &[11, 12, 13, 14, 15, 16, 17, 11, 12, 13], 3);
    assert_eq!(generated.len(), 3);
    let daemon = daemon.lock().expect("daemon");
    assert_eq!(daemon.session_draft_queries(4), Some(3));
    if daemon.gpu_attached() {
        assert!(
            daemon.gpu_iterations(4).unwrap_or(0) > 0,
            "GPU iterations ran"
        );
        assert_eq!(daemon.gpu_errors(), 0);
    }
}
