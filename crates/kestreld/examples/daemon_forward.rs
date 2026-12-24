//! Runnable demo of the §12 Days 9–12 slice-1 seam: a real `Daemon`
//! (UDS frames, SHM E2A ring, worker threads) commits Generate tokens
//! produced by the real hybrid forward, and the run verifies them
//! against a standalone `kestrel_core::forward` continuation.
//!
//! ```sh
//! cargo run -p kestreld --example daemon_forward
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights};
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

fn main() {
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-fwd-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-fwd-{}", std::process::id());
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
    client.open_session(1).expect("open session");

    let prefix: Vec<u32> = (1..=8u32).collect();
    client.append_tokens(1, &prefix, true).expect("append");
    let committed = client.generate(1, 8, 0, 0, 0).expect("generate");
    println!("daemon committed tokens: {committed:?}");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    println!(
        "routing events recorded: {} ({} layers × {} tokens)",
        daemon
            .lock()
            .expect("daemon mutex")
            .routing_events(1)
            .unwrap_or_default(),
        config.n_layers,
        prefix.len() + committed.len()
    );

    // The same continuation through a standalone ForwardState.
    let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
    let mut fs = ForwardState::new(&config);
    let hiddens = fs.prefill(&weights, &prefix, None).expect("prefill");
    let mut hidden = hiddens.last().expect("hidden").clone();
    let mut expected = Vec::new();
    for _ in 0..committed.len() {
        let logits = fs.logits(&weights, &hidden).expect("logits");
        let mut best = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = u32::try_from(i).unwrap_or(u32::MAX);
            }
        }
        expected.push(best);
        hidden = fs.decode_step(&weights, best, None).expect("decode");
    }
    println!("standalone forward tokens: {expected:?}");
    if committed == expected {
        println!("match: the daemon runs the real hybrid forward.");
    } else {
        println!("MISMATCH: daemon deviates from the standalone forward.");
        std::process::exit(1);
    }
    let _ = std::fs::remove_dir_all(
        std::env::temp_dir().join(format!("kestrel-demo-fwd-{}", std::process::id())),
    );
}
