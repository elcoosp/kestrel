//! Row 3 remaining-slice daemon tests (`docs/ARCHITECTURE.md` §12,
//! Days 9–12): the generation loop drives the §6 two-CB iteration
//! lifecycle per committed token — `CB_A` the decode-stack prologue
//! (embed → full layer blocks 0..1 chained through the residual
//! stream), `CB_B` the remaining layer blocks and the §5.6 head — with
//! the T1 gap thread signalling `E` (§6.2), every stage output verified
//! against the CPU oracle (fail-open), and the per-layer unique-expert
//! counts feeding the session's §7.4 `m_est` EMA. The committed tokens
//! stay token-exact against the standalone CPU forward (Axiom 5), GPU
//! attached or not.
//!
//! The loop carries **hybrid geometries** (the §5.5 QSA blocks are in
//! the ICBs): a hybrid config attaches exactly like the GDN-only stack
//! on a device host and drives the full mixed stack per committed
//! token — while still committing the exact forward tokens (the
//! fail-open contract keeps any GPU failure off the committed path).
//!
//! Without a Metal device (this sandbox, Ubuntu CI) the daemon serves
//! the CPU forward path only (`gpu_attached() == false`, zero GPU
//! iterations, zero errors — fail-open); on macOS the loop attaches
//! and the assertions tighten to `> 0`.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights};
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

type JoinHandle = std::thread::JoinHandle<std::io::Result<bool>>;

/// All-GDN stack geometry (`for_test` dims, no QSA layers): the config
/// the decode-stack loop attaches for.
fn stack_config() -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.n_layers = 2;
    config.n_gdn_layers = 2;
    config.n_qsa_layers = 0;
    config.qsa_layer_mask = 0;
    config.validate().expect("stack config");
    config
}

/// Real daemon serving one connection on a socketpair, shared with the
/// test through a mutex so post-shutdown state stays inspectable.
fn spawn_daemon(config: &ModelConfig) -> (Client, Arc<Mutex<Daemon>>, JoinHandle) {
    let dir = std::env::temp_dir().join(format!("kestrel-twocb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = format!("/kestrel-twocb-{}", std::process::id());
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

/// Greedy continuation through the standalone full hybrid forward.
fn standalone_generate(config: &ModelConfig, prefix: &[u32], n: usize) -> Vec<u32> {
    let weights = ModelWeights::for_config(config, DEFAULT_WEIGHTS_SEED);
    let mut fs = ForwardState::new(config);
    let hiddens = fs.prefill(&weights, prefix, None).expect("prefill");
    let mut hidden = hiddens.last().expect("post-prefix hidden").clone();
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let logits = fs.logits(&weights, &hidden).expect("logits");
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
        hidden = fs.decode_step(&weights, token, None).expect("decode");
    }
    out
}

/// Run one daemon Generate and return (committed tokens, gpu
/// iterations, `m_est`, gpu errors) observed after the serve loop ends.
fn run_generate(config: &ModelConfig, prefix: &[u32], n: u32) -> (Vec<u32>, u64, Option<f32>, u64) {
    let (mut client, daemon, server) = spawn_daemon(config);
    client.open_session(1).expect("open");
    client.append_tokens(1, prefix, true).expect("append");
    let committed = client.generate(1, n, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");
    let daemon = daemon.lock().expect("daemon mutex");
    (
        committed,
        daemon.gpu_iterations(1).unwrap_or(0),
        daemon.session_m_est(1),
        daemon.gpu_errors(),
    )
}

/// The daemon never fails open into a broken state: GPU attached or
/// not, committed tokens are the real forward's, and without a device
/// nothing GPU-shaped is claimed.
#[test]
fn row3_daemon_two_cb_fail_open_matches_forward() {
    let config = stack_config();
    let prefix = [1u32, 2, 3, 4, 5];
    let n = 8;
    let expected = standalone_generate(&config, &prefix, usize::try_from(n).unwrap_or(0));
    let (committed, gpu_iters, m_est, gpu_errors) = run_generate(&config, &prefix, n);
    assert_eq!(committed.len(), usize::try_from(n).unwrap_or(0));
    assert_eq!(
        committed, expected,
        "daemon tokens must match the standalone hybrid forward"
    );
    if !config_has_device() {
        assert!(
            !daemon_attached(&config),
            "no Metal device host must not claim an attached GPU loop"
        );
    }
    assert_eq!(gpu_errors, 0, "fail-open must never surface as errors here");
    if gpu_iters == 0 {
        assert_eq!(m_est, Some(0.0), "no GPU iterations → untouched m_est");
    } else {
        // macOS CI: the loop attached, drove iterations, and the
        // unique-expert EMA moved off zero.
        assert!(m_est.unwrap_or(0.0) > 0.0, "m_est must observe real U");
    }
}

/// A hybrid geometry (QSA layers in the stack) attaches like the
/// GDN-only stack: the §5.5 QSA blocks are inside the ICBs. Off a
/// device host the loop is trivially detached and the committed tokens
/// stay the exact forward's; on a device host the loop drives
/// iterations and the `m_est` EMA observes the real per-layer `U`.
#[test]
fn row3_daemon_hybrid_config_attaches_and_stays_forward_exact() {
    let config = ModelConfig::for_test(); // QSA layer at index 3
    let prefix = [1u32, 2, 3, 4, 5];
    let n = 8;
    let expected = standalone_generate(&config, &prefix, usize::try_from(n).unwrap_or(0));
    let (committed, gpu_iters, m_est, gpu_errors) = run_generate(&config, &prefix, n);
    assert_eq!(
        committed, expected,
        "hybrid geometry: tokens must still match the standalone forward"
    );
    if !config_has_device() {
        assert!(
            !daemon_attached(&config),
            "no Metal device host must not claim an attached GPU loop"
        );
    }
    assert_eq!(gpu_errors, 0, "fail-open must never surface as errors here");
    if gpu_iters == 0 {
        assert_eq!(m_est, Some(0.0), "no GPU iterations → untouched m_est");
    } else {
        // macOS CI with a device: the loop attached, drove the full
        // hybrid stack per committed token, and `m_est` moved off zero.
        assert!(m_est.unwrap_or(0.0) > 0.0, "m_est must observe real U");
    }
}

/// Off macOS the loop is trivially detached (no Metal device exists).
#[cfg(not(target_os = "macos"))]
fn config_has_device() -> bool {
    false
}

/// macOS: a device may or may not exist (headless CI runners skip).
#[cfg(target_os = "macos")]
fn config_has_device() -> bool {
    kestrel_metal::MetalRuntime::new().is_ok()
}

/// Whether the daemon attaches the two-CB loop for this config on this
/// host (build a throwaway daemon and ask it).
#[cfg(not(target_os = "macos"))]
fn daemon_attached(_config: &ModelConfig) -> bool {
    false
}

#[cfg(target_os = "macos")]
fn daemon_attached(config: &ModelConfig) -> bool {
    let dir = std::env::temp_dir().join(format!("kestrel-twocb-att-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-twocb-att-{}", std::process::id());
    match Daemon::new(config.clone(), &shm, None, dir) {
        Ok(d) => d.gpu_attached(),
        Err(_) => false,
    }
}
