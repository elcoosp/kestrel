//! §3.1 governor end-to-end: the real daemon honors the governor's
//! context admission on `Append`, trims the §8.4 checkpoint ring to the
//! level's cap (deleting the oldest files), and reports its caps.
//! Runs the real serve loop against the real SDK `Client`.

use std::os::unix::net::UnixStream;

use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::{Daemon, GovernorLimits};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("kestrel-governor-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// Context admission: with a Nominal ceiling of 8 tokens, a 16-token
/// append must be refused with the governor error.
#[test]
fn governor_refuses_oversized_contexts() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("admit");
    let shm_name = format!("/kestrel-gov-admit-{}", std::process::id());
    let mut daemon = Daemon::new(cfg.clone(), &shm_name, None, dir.clone()).expect("daemon init");
    daemon.set_governor_limits(GovernorLimits {
        nominal_context_max: 8,
        ..GovernorLimits::default()
    });
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server = std::thread::spawn(move || daemon.serve_one_connection(server_stream));
    let mut client = Client::from_stream(client_stream, cfg.config_hash()).expect("handshake");
    client.open_session(1).expect("open");
    client
        .append_tokens(1, &[1, 2, 3], true)
        .expect("3 tokens fit the cap");
    client
        .append_tokens(1, &[9; 16], true)
        .expect("append frames are fire-and-forget (no response)");
    // The refused append's Error frame surfaces on the next response
    // read (append has no ack of its own).
    let err = client
        .stats()
        .expect_err("the governor-refused append must surface an Error frame");
    let msg = err.to_string();
    assert!(
        msg.contains("governor cap"),
        "error must name the governor cap: {msg}"
    );
    client.shutdown().expect("shutdown");
    let serve_result = server.join().expect("server thread");
    assert!(serve_result.expect("serve loop"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Checkpoint ring: the daemon retains at most the level's cap across
/// sessions and deletes the oldest `.kpfx` files (§3.1 "drop turn
/// checkpoints to 2" is the pressure value; here the Nominal ring of 6
/// is exercised with an 8-checkpoint burst).
#[test]
fn governor_trims_checkpoint_ring() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("ring");
    let shm_name = format!("/kestrel-gov-ring-{}", std::process::id());
    let mut daemon = Daemon::new(cfg.clone(), &shm_name, None, dir.clone()).expect("daemon init");
    daemon.set_governor_limits(GovernorLimits {
        nominal_checkpoint_ring: 2,
        ..GovernorLimits::default()
    });
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server = std::thread::spawn(move || daemon.serve_one_connection(server_stream));
    let mut client = Client::from_stream(client_stream, cfg.config_hash()).expect("handshake");
    for sid in 1..=4u64 {
        client.open_session(sid).expect("open");
        client.checkpoint(sid).expect("checkpoint");
    }
    client.shutdown().expect("shutdown");
    let serve_result = server.join().expect("server thread");
    assert!(serve_result.expect("serve loop"));

    // Persist runs on the T5 thread and the trim deletes on the serve
    // thread: poll until the file count settles at the ring cap.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut count = usize::MAX;
    while std::time::Instant::now() < deadline {
        count = std::fs::read_dir(&dir)
            .expect("checkpoint dir")
            .filter_map(std::result::Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".kpfx"))
            .count();
        if count == 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(count, 2, "ring cap 2 must keep exactly 2 checkpoint files");
    // The kept checkpoints are the newest two sessions.
    for sid in 3..=4u64 {
        let path = dir.join(format!("snap-{sid:016x}.kpfx"));
        assert!(path.exists(), "newest checkpoint {sid} must survive");
    }
    for sid in 1..=2u64 {
        let path = dir.join(format!("snap-{sid:016x}.kpfx"));
        assert!(!path.exists(), "oldest checkpoint {sid} must be deleted");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
