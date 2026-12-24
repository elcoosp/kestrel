//! Runnable demo of the §12 Days 9–12 two-CB seam (§6 lifecycle): the
//! daemon's generation loop drives the static-ICB + argument-buffer +
//! `MTLSharedEvent` iteration per committed token — `CB_A` the model
//! graph's decode-stack prologue (the §5.7 `embed` of the committed
//! token, then the **full layer blocks** — §5.4 GDN attention chain and
//! §5.3 expert-major block — of layers 0..1 chained through the shared
//! residual stream), `CB_B` the remaining full layer blocks (layers
//! 2..N) plus the §5.6 head (final `RMSNorm` + `lm_head`), behind the
//! `encodeWaitForEvent(E)` the submit encodes. Every stage output is
//! verified against the CPU oracle (bitwise the real forward) per
//! iteration; the committed tokens are verified against the standalone
//! CPU forward, fail-open on any mismatch.
//!
//! The loop attaches for hybrid geometries too (the §5.5 QSA blocks are
//! inside the ICBs), so the demo runs the full `for_test` hybrid shape:
//! layer 3 is a QSA layer, driven by the same static ICBs per committed
//! token.
//!
//! ```sh
//! cargo run -p kestreld --example two_cb_loop
//! ```
//!
//! On macOS with a Metal device the loop attaches and prints per-run
//! GPU statistics; elsewhere (no Metal device) the CPU forward path
//! serves the same run and the output says so.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights};
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

fn main() {
    // Hybrid stack geometry (for_test dims, QSA at layer 3): the
    // decode-stack loop attaches for this on macOS and drives the §5.5
    // QSA blocks per committed token.
    let config = ModelConfig::for_test();
    config.validate().expect("stack config");
    let dir = std::env::temp_dir().join(format!("kestrel-demo-twocb-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-twocb-{}", std::process::id());
    let daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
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

    let prefix = [1u32, 2, 3, 4, 5];
    client.append_tokens(1, &prefix, true).expect("append");
    let committed = client.generate(1, 16, 0, 0, 0).expect("generate");
    client.shutdown().expect("shutdown");
    let _ = server.join().expect("server thread");

    // Verify the committed tokens against the standalone forward.
    let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
    let mut fs = ForwardState::new(&config);
    let hiddens = fs
        .prefill(&weights, &prefix, None)
        .expect("standalone prefill");
    let mut hidden = hiddens.last().expect("hidden").clone();
    let mut expected = Vec::with_capacity(committed.len());
    for _ in 0..committed.len() {
        let logits = fs.logits(&weights, &hidden).expect("standalone logits");
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0usize, |(i, _)| i);
        let token = u32::try_from(best).unwrap_or(0);
        expected.push(token);
        hidden = fs.decode_step(&weights, token, None).expect("decode step");
    }
    let exact = committed == expected;

    let daemon = daemon.lock().expect("daemon mutex");
    let (iters, m_est, errors, attached) = (
        daemon.gpu_iterations(1).unwrap_or(0),
        daemon.session_m_est(1).unwrap_or(0.0),
        daemon.gpu_errors(),
        daemon.gpu_attached(),
    );
    println!(
        "daemon committed {0} tokens; token-exact vs CPU forward: {exact}",
        committed.len()
    );
    if attached {
        println!(
            "two-CB loop: ATTACHED — {iters} GPU iterations driven, \
             §7.4 m_est = {m_est:.2}, gpu_errors = {errors}"
        );
    } else {
        println!(
            "two-CB loop: not attached on this host (no Metal device); \
             the CPU forward path served the run (0 GPU iterations, {errors} errors). \
             CI's macos job runs the loop on real hardware."
        );
    }
}
