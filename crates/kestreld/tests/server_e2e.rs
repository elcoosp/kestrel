//! End-to-end daemon test over a socketpair: handshake + fd passing,
//! open/append/generate (grammar-forced), pin, fork+rewind, checkpoint/
//! restore, stats, shutdown. Runs the real `Daemon` serve loop in a
//! thread against the real SDK `Client` on the other socket end.

use std::os::unix::net::UnixStream;

use kestrel_core::ModelConfig;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

#[test]
fn daemon_end_to_end() {
    let cfg = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm_name = format!("/kestrel-e2e-{}", std::process::id());
    let mut daemon = Daemon::new(cfg.clone(), &shm_name, None, dir.clone()).expect("daemon init");
    daemon.register_grammar(7, compile_literal_tokens(cfg.vocab, &[5, 5, 5]));
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server = std::thread::spawn(move || daemon.serve_one_connection(server_stream));

    let mut client = Client::from_stream(client_stream, cfg.config_hash()).expect("handshake");
    client.open_session(1).expect("open");
    client.append_tokens(1, &[1, 2, 3], true).expect("append");

    let pinned = client.pin_prefix(1, 0, 0, 0, 0).expect("pin");
    assert!(
        pinned.snapshot_id.iter().any(|&b| b != 0),
        "snapshot id must be non-zero"
    );

    let forced = client.generate(1, 3, 0, 7, 0).expect("grammar generate");
    assert_eq!(forced, [5, 5, 5], "grammar must force the literal sequence");

    client.fork(1, 2).expect("fork");
    client.rewind(2, 2).expect("rewind");
    let again = client.generate(2, 2, 0, 0, 0).expect("generate after fork");
    assert_eq!(again.len(), 2);
    assert!(
        again
            .iter()
            .all(|&t| usize::try_from(t).unwrap_or(usize::MAX) < cfg.vocab)
    );

    client.checkpoint(1).expect("checkpoint");
    let snap_path = dir.join("snap-0000000000000001.kpfx");
    // Persist runs on the T5 thread: poll briefly instead of racing it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !snap_path.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(
        snap_path.exists(),
        "checkpoint file must exist: {}",
        snap_path.display()
    );
    client
        .restore(snap_path.to_string_lossy().as_bytes())
        .expect("restore");
    client.open_session(3).expect("open restored session");
    let adopted = client.generate(3, 1, 0, 0, 0).expect("generate adopted");
    assert_eq!(adopted.len(), 1);

    let stats = client.stats().expect("stats");
    assert!(
        stats.committed_tokens > 0,
        "stats must count committed tokens"
    );

    let prefix_word = u64::from_le_bytes(pinned.snapshot_id[..8].try_into().expect("8 bytes"));
    client.drop_snapshot(prefix_word).expect("drop snapshot");
    client.cancel(1).expect("cancel");

    client.shutdown().expect("shutdown");
    let serve_result = server.join().expect("server thread");
    assert!(serve_result.expect("serve loop"), "shutdown frame honoured");
    let _ = std::fs::remove_dir_all(&dir);
}
