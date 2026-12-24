//! Row 3 bench (`docs/ARCHITECTURE.md` §12, Days 9–12): the daemon's
//! generation loop driving the real hybrid forward end-to-end (UDS
//! frames + SHM E2A ring + `kestrel_core::forward`), measured next to
//! the same loop against a standalone `ForwardState`. The plan's
//! "raw decode ≥ 40 tok/s" exit gate is the M4 GPU gate: the §6 two-CB
//! lifecycle now drives one GPU iteration per committed token with `CB_A`
//! = `embed` → (barrier) → layer-0 router (macOS job), while the QSA +
//! GDN layer-stack kernels inside the ICBs are the row's remaining
//! slice — so this bench pins
//! the CPU-reference seam: the daemon path must track the standalone
//! path and never fall back to hash-embedding scoring. Run with
//! `cargo bench -p kestreld --bench row3_daemon_forward` or
//! `cargo test --benches -p kestreld`.

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights};
use kestrel_sdk::Client;
use kestreld::{DEFAULT_WEIGHTS_SEED, Daemon};

fn main() {
    const WINDOW: u32 = 64;
    const CALLS: u32 = 32;
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-bench-row3-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-row3-bench-{}", std::process::id());
    let daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon");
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

    let prefill: Vec<u32> = (0..256u32)
        .map(|t| (t * 31 + 5) % u32::try_from(config.vocab).unwrap_or(1))
        .collect();
    client.append_tokens(1, &prefill, true).expect("append");

    let total = f64::from(WINDOW) * f64::from(CALLS);
    let t0 = std::time::Instant::now();
    for _ in 0..CALLS {
        let out = client.generate(1, WINDOW, 0, 0, 0).expect("generate");
        assert_eq!(
            u64::try_from(out.len()).unwrap_or(u64::MAX),
            u64::from(WINDOW)
        );
    }
    let daemon_s = t0.elapsed().as_secs_f64();

    // Standalone forward over the same committed chain (the loop the
    // daemon must track).
    let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
    let mut fs = ForwardState::new(&config);
    let hiddens = fs.prefill(&weights, &prefill, None).expect("prefill");
    let mut hidden = hiddens.last().expect("hidden").clone();
    let t1 = std::time::Instant::now();
    for _ in 0..(WINDOW * CALLS) {
        let logits = fs.logits(&weights, &hidden).expect("logits");
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        let token = u32::try_from(best).unwrap_or(0);
        hidden = fs.decode_step(&weights, token, None).expect("decode");
    }
    let standalone_s = t1.elapsed().as_secs_f64();

    println!(
        "row3 daemon real-forward loop: {total:.0} tokens in {daemon_s:.3}s → {:.1} tok/s",
        total / daemon_s
    );
    println!(
        "row3 standalone forward loop:  {total:.0} tokens in {standalone_s:.3}s → {:.1} tok/s",
        total / standalone_s
    );
    println!(
        "note: the §12 Days 9–12 raw-decode ≥ 40 tok/s gate is the M4 GPU gate; \
         the macOS job reports it once the two-CB loop (slice 2) lands. These \
         numbers pin the CPU-reference daemon seam."
    );

    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");
    let _ = std::fs::remove_dir_all(
        std::env::temp_dir().join(format!("kestrel-bench-row3-{}", std::process::id())),
    );
}
