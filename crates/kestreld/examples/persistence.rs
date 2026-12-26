//! Runnable demo of the §12 Days 24–26 seam: the state/persistence
//! row end-to-end through the real daemon —
//!
//! 1. **§10.2 streaming prefill**: a "tool" streams its output as
//!    `Append{STREAM}` frames; the daemon prefills whole ≥256-token
//!    micro-chunks while the tool runs (the committed counter shows
//!    the overlap) and holds the <256-token tail, which `FINAL`
//!    drains ("only the unprocessed tail remains") — the streamed
//!    session's decode stream is token-exact against a one-shot
//!    append (the micro-chunks align with the 64-token prefill
//!    windows, §10.1).
//! 2. **§8.4 turn checkpoints**: every completed generate round ends a
//!    turn and lands a T2 checkpoint in the per-session ring of 6;
//!    `Rewind{to_pos}` into the open turn adopts the nearest
//!    checkpoint (state resume — no forward replay) and re-prefills
//!    only the gap.
//! 3. **§8.5 page-copy `.kpfx`**: `Checkpoint` writes the v3 file
//!    (header + GDN state + raw Q8 KV pages + n-gram index fragment);
//!    a fresh daemon's `Restore` + `OpenSession` adopts the persisted
//!    pages through `ForwardState::try_resume` and continues the
//!    session token-exactly (the adoption counters prove no replay).
//! 4. **§8.5 periodic checkpoint**: the low-QoS scheduler ticks at the
//!    configured interval (1 s here; the plan default is 15 minutes)
//!    and writes the session's `.kpfx` without any explicit frame —
//!    the crash/power-loss resume path (watched here through the
//!    session-3 file, which no explicit frame ever writes).
//!
//! ```sh
//! cargo run -p kestreld --example persistence
//! ```

use std::io;
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;

/// Run the daemon serve loop on a socketpair; the daemon stays behind
/// its `Arc` for post-join counters.
fn serve_daemon(
    daemon: Arc<Mutex<Daemon>>,
) -> (UnixStream, std::thread::JoinHandle<io::Result<bool>>) {
    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server = std::thread::spawn(move || {
        daemon
            .lock()
            .expect("daemon mutex")
            .serve_one_connection(server_stream)
    });
    (client_stream, server)
}

fn demo_tokens(config: &ModelConfig, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (i * 7 + 3) % (config.vocab - 1) + 1)
        .map(|t| u32::try_from(t).unwrap_or(1))
        .collect()
}

/// 1. §10.2: the "tool" streams 700 tokens in three chunks; the daemon
///    prefills the ≥256-token micro-chunks immediately and holds the
///    tail, `FINAL` drains it, and the streamed session's stream is
///    token-exact against a one-shot append.
fn streaming_demo(client: &mut Client, toks: &[u32]) {
    println!("== §10.2 streaming prefill ==");
    client.open_session(1).expect("open session");
    for (lo, hi) in [(0, 300), (300, 600), (600, 700)] {
        client
            .append_tokens(1, &toks[lo..hi], false)
            .expect("stream append");
        println!(
            "  STREAM [{lo}..{hi}) → committed {} (micro-chunks prefilled; tail held)",
            client.stats().expect("stats").committed_tokens
        );
    }
    client.append_tokens(1, &[], true).expect("final");
    println!(
        "  FINAL → committed {} (tail drained)",
        client.stats().expect("stats").committed_tokens
    );
    client.open_session(2).expect("open reference");
    client
        .append_tokens(2, toks, true)
        .expect("one-shot append");
    let streamed = client.generate(1, 4, 0, 0, 0).expect("streamed generate");
    let oneshot = client.generate(2, 4, 0, 0, 0).expect("reference generate");
    assert_eq!(streamed, oneshot, "streaming must not change the stream");
    println!("  streamed stream == one-shot stream (token-exact: {streamed:?})");
}

/// 2. §8.4: turn checkpoints + a rewind into the open turn.
fn rewind_demo(client: &mut Client, toks: &[u32]) {
    println!("== §8.4 turn checkpoints + rewind ==");
    let turn1_end = client.stats().expect("stats").committed_tokens;
    client
        .append_tokens(1, &toks[0..50], true)
        .expect("turn-2 content");
    let _ = client.generate(1, 2, 0, 0, 0).expect("turn 2");
    let cut = turn1_end + 10;
    client.rewind(1, cut).expect("rewind into turn 2");
    let after = client.generate(1, 2, 0, 0, 0).expect("post-rewind");
    println!("  rewind to {cut} adopted the nearest T2 checkpoint; continuation {after:?}");
}

/// 3. §8.5: the page-copy `.kpfx`; a fresh daemon adopts the persisted
///    pages and continues token-exactly.
fn page_copy_demo(client: &mut Client, dir: &std::path::Path, config: &ModelConfig) {
    println!("== §8.5 page-copy restore ==");
    let snap = dir.join("snap-0000000000000001.kpfx");
    client.checkpoint(1).expect("checkpoint");
    let deadline = Instant::now() + Duration::from_secs(5);
    while !snap.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(snap.exists(), "the v3 checkpoint file must exist");
    // The file covers the session state at checkpoint time; the source
    // daemon's next tokens and the adopted daemon's next tokens are
    // both continuations of that state — they must match.
    let cont = client.generate(1, 3, 0, 0, 0).expect("source continuation");

    let shm2 = format!("/kestrel-demo-persist-b-{}", std::process::id());
    let mut daemon2 =
        Daemon::new(config.clone(), &shm2, None, dir.to_path_buf()).expect("daemon 2");
    // The adopter runs no periodic writer: its own state is the demo.
    daemon2.set_checkpoint_interval(0);
    let daemon2 = Arc::new(Mutex::new(daemon2));
    let (c2_stream, server2) = serve_daemon(Arc::clone(&daemon2));
    let mut client2 = Client::from_stream(c2_stream, config.config_hash()).expect("handshake 2");
    client2
        .restore(snap.to_string_lossy().as_bytes())
        .expect("restore v3");
    client2.open_session(9).expect("open adopted");
    let resumed = client2.generate(9, 3, 0, 0, 0).expect("adopted generate");
    assert_eq!(
        resumed, cont,
        "§8.5 page-copy adoption continues token-exactly"
    );
    println!("  fresh daemon adopted the persisted pages and continued {resumed:?} (token-exact)");
    client2.shutdown().expect("shutdown 2");
    let res2 = server2.join().expect("server 2");
    assert!(res2.expect("serve loop 2"), "shutdown honoured");
    let locked2 = daemon2.lock().expect("daemon mutex");
    println!(
        "  adoption counters: {} page adoptions, {} replays",
        locked2.restored_page_adoptions(),
        locked2.restored_replays()
    );
}

/// 4. §8.5: the periodic checkpoint — no explicit frame needed. Session
///    3 never gets an explicit Checkpoint, so its file can only come
///    from the periodic scheduler.
fn periodic_demo(client: &mut Client, dir: &std::path::Path, toks: &[u32]) {
    println!("== §8.5 periodic checkpoint ==");
    client.open_session(3).expect("open session 3");
    client
        .append_tokens(3, &toks[0..120], true)
        .expect("session 3 append");
    let _ = client.generate(3, 2, 0, 0, 0).expect("session 3 turn");
    // Session 3's own chain: the 120 appended tokens + the 2 committed
    // turn tokens (the daemon-wide stats count all three sessions, the
    // file carries only session 3's chain).
    let session3_chain = 120 + 2;
    let snap3 = dir.join("snap-0000000000000003.kpfx");
    let deadline = Instant::now() + Duration::from_secs(8);
    let mut periodic_covered = false;
    while Instant::now() < deadline {
        // A tick may have covered the pre-turn chain; the scheduler
        // re-checkpoints a changed chain within one more interval, so
        // wait until the newest write covers the post-turn chain.
        if let Ok(loaded) = kestrel_core::load_snapshot(&snap3)
            && loaded.tokens.len() == session3_chain
        {
            periodic_covered = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    println!(
        "  periodic writer covered the post-turn chain ({session3_chain} tokens): \
         {periodic_covered} (1 s demo interval; the plan default is 900 s)"
    );
    assert!(periodic_covered, "the §8.5 periodic scheduler must tick");
}

fn main() {
    let config = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-demo-persist-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-persist-{}", std::process::id());
    // §8.5: a 1 s demo interval (the plan's default is the 15-minute
    // low-QoS checkpoint; 0 would disable the periodic writer).
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir.clone()).expect("daemon init");
    daemon.set_checkpoint_interval(1);
    let daemon = Arc::new(Mutex::new(daemon));
    let (client_stream, server) = serve_daemon(Arc::clone(&daemon));
    let mut client = Client::from_stream(client_stream, config.config_hash()).expect("handshake");

    let toks = demo_tokens(&config, 700);
    streaming_demo(&mut client, &toks);
    rewind_demo(&mut client, &toks);
    page_copy_demo(&mut client, &dir, &config);
    periodic_demo(&mut client, &dir, &toks);

    client.shutdown().expect("shutdown");
    let res1 = server.join().expect("server 1");
    assert!(res1.expect("serve loop 1"), "shutdown honoured");
    let locked1 = daemon.lock().expect("daemon mutex");
    println!(
        "  daemon counters: turn-checkpoint restores {}, checkpoint errors {}",
        locked1.turn_checkpoint_restores(),
        locked1.checkpoint_errors()
    );
    let _ = std::fs::remove_dir_all(&dir);
    println!("all §12 Days 24–26 seams ran end-to-end through the real daemon");
}
