//! Days 24–26 row end-to-end tests (`docs/ARCHITECTURE.md` §12): the
//! §10.2 streaming prefill, the §8.5 `.kpfx` page-copy restore, the
//! §8.4 T2 turn-checkpoint ring + nearest-checkpoint rewind, and the
//! §8.5 periodic crash-resume checkpoint. Every test drives the real
//! `Daemon` serve loop through the real SDK `Client` over a socketpair
//! and pins the row's acceptance behavior on the committed token
//! streams (the same-schedule references below are byte-identical by
//! the §10.1 chunk schedule: 256-token micro-chunks align to the
//! 64-token prefill windows).

use std::io;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestreld::Daemon;

/// The serve-thread handle: joins the loop and yields the daemon back
/// for the observability counters.
type ServerHandle = JoinHandle<(Daemon, io::Result<bool>)>;

/// Spawn the real daemon serve loop on a socketpair and return the
/// SDK client plus a handle that joins the loop (yielding the daemon
/// back for observability counters). `interval_secs` overrides the
/// §8.5 periodic checkpoint interval before serving starts.
fn spawn_daemon(
    cfg: &ModelConfig,
    shm_name: &str,
    checkpoint_dir: &Path,
    interval_secs: Option<u64>,
) -> io::Result<(Client, ServerHandle)> {
    let mut daemon = Daemon::new(cfg.clone(), shm_name, None, checkpoint_dir.to_path_buf())?;
    if let Some(secs) = interval_secs {
        daemon.set_checkpoint_interval(secs);
    }
    let (client_stream, server_stream) = UnixStream::pair()?;
    let server = std::thread::spawn(move || {
        let res = daemon.serve_one_connection(server_stream);
        (daemon, res)
    });
    let client = Client::from_stream(client_stream, cfg.config_hash())?;
    Ok((client, server))
}

/// Deterministic token stream inside the test vocab.
fn tokens(cfg: &ModelConfig, n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| (i * 7 + 3) % (cfg.vocab - 1) + 1)
        .map(|t| u32::try_from(t).unwrap_or(1))
        .collect()
}

fn wait_for_file(path: &Path, secs: u64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(secs);
    while !path.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    path.exists()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kestrel-d24-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// §10.2: STREAM appends prefill ≥256-token micro-chunks while the
/// "tool" streams, hold the <256 tail ("only the unprocessed tail
/// remains"), `FINAL` drains it, and a `Generate` on an open stream
/// drains the tail first. The streamed session's decode stream is
/// token-exact against the one-shot append reference.
#[test]
fn streaming_prefill_overlaps_the_tool_stream() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("stream");
    let (mut client, server) =
        spawn_daemon(&cfg, "/kestrel-d24-stream", &dir, None).expect("daemon");
    let toks = tokens(&cfg, 700);

    client.open_session(1).expect("open");
    // The tool streams three chunks; the daemon prefills the whole
    // micro-chunks immediately.
    client
        .append_tokens(1, &toks[0..300], false)
        .expect("stream 1");
    client
        .append_tokens(1, &toks[300..600], false)
        .expect("stream 2");
    client
        .append_tokens(1, &toks[600..700], false)
        .expect("stream 3");
    let committed = client.stats().expect("stats").committed_tokens;
    assert_eq!(
        committed, 512,
        "§10.2: two 256-token micro-chunks prefilled while streaming; the 188-token tail held"
    );
    // FINAL closes the append: the unprocessed tail drains.
    client.append_tokens(1, &[], true).expect("final");
    assert_eq!(client.stats().expect("stats").committed_tokens, 700);

    // The streamed session generates the one-shot session's stream
    // token-exactly (identical §10.1 chunk schedule).
    client.open_session(2).expect("open 2");
    client
        .append_tokens(2, &toks, true)
        .expect("one-shot append");
    let streamed = client.generate(1, 4, 0, 0, 0).expect("generate streamed");
    let oneshot = client.generate(2, 4, 0, 0, 0).expect("generate one-shot");
    assert_eq!(
        streamed, oneshot,
        "§10.2 streaming must not change the model's token stream"
    );

    // A Generate on an open stream drains the tail first (no FINAL).
    client.open_session(3).expect("open 3");
    client
        .append_tokens(3, &toks[0..100], false)
        .expect("open stream");
    assert_eq!(
        client.stats().expect("stats").committed_tokens,
        1408,
        "sid 3's tail held (700+700 prefilled + the two 4-token generate commits; 100 buffered)"
    );
    client.open_session(4).expect("open 4");
    client
        .append_tokens(4, &toks[0..100], true)
        .expect("reference append");
    let g3 = client
        .generate(3, 2, 0, 0, 0)
        .expect("generate open stream");
    let g4 = client.generate(4, 2, 0, 0, 0).expect("generate reference");
    assert_eq!(g3, g4, "the drained tail feeds the same prefill schedule");

    client.shutdown().expect("shutdown");
    let (_, res) = server.join().expect("server thread");
    assert!(res.expect("serve loop"), "shutdown frame honoured");
    let _ = std::fs::remove_dir_all(&dir);
}

/// §8.5: a `Checkpoint` writes the v3 page-copy `.kpfx`; a fresh
/// daemon (`Restore` + `OpenSession`) adopts the persisted pages via
/// `ForwardState::try_resume` — no forward replay — and continues the
/// session token-exactly within the crash-resume gate (<10 s).
#[test]
fn restore_adopts_the_persisted_pages_without_replay() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("restore");
    let (mut source, server_source) =
        spawn_daemon(&cfg, "/kestrel-d24-restore-a", &dir, None).expect("daemon a");
    let toks = tokens(&cfg, 300);
    source.open_session(1).expect("open");
    source.append_tokens(1, &toks, true).expect("append");
    // Checkpoint BEFORE the continuation: the file covers the 300-token
    // state, so daemon B's next tokens must equal daemon A's next
    // tokens from the same state.
    source.checkpoint(1).expect("checkpoint");
    let snap_path = dir.join("snap-0000000000000001.kpfx");
    assert!(
        wait_for_file(&snap_path, 5),
        "v3 checkpoint file must exist: {}",
        snap_path.display()
    );
    let cont5 = source.generate(1, 5, 0, 0, 0).expect("generate 5");

    // The crash-resume path: a fresh daemon adopts the file.
    let (mut adopter, server_adopter) =
        spawn_daemon(&cfg, "/kestrel-d24-restore-b", &dir, None).expect("daemon b");
    let resume_start = Instant::now();
    adopter
        .restore(snap_path.to_string_lossy().as_bytes())
        .expect("restore");
    adopter.open_session(9).expect("open restored");
    let resumed = adopter.generate(9, 5, 0, 0, 0).expect("generate adopted");
    let resume_elapsed = resume_start.elapsed();
    assert_eq!(
        resumed, cont5,
        "§8.5 crash resume: the adopted session continues token-exactly"
    );
    assert!(
        resume_elapsed < Duration::from_secs(10),
        "§8.5 crash-resume gate <10 s, took {resume_elapsed:?}"
    );
    // Deeper continuation stays equal after the adoption.
    let cont8 = source.generate(1, 3, 0, 0, 0).expect("generate 3 more");
    let resumed8 = adopter.generate(9, 3, 0, 0, 0).expect("adopted 3 more");
    assert_eq!(resumed8, cont8, "post-restore continuation stays exact");

    adopter.shutdown().expect("shutdown b");
    source.shutdown().expect("shutdown a");
    let (da, _) = server_source.join().expect("server a");
    let (db, _) = server_adopter.join().expect("server b");
    assert_eq!(
        da.restored_page_adoptions(),
        0,
        "source daemon never adopted"
    );
    assert_eq!(
        db.restored_page_adoptions(),
        1,
        "the v3 restore block was adopted (page-copy, not replay)"
    );
    assert_eq!(db.restored_replays(), 0, "no chain replay on the v3 path");
    let _ = std::fs::remove_dir_all(&dir);
}

/// §8.4: a rewind into an open turn restores the nearest T2 turn
/// checkpoint (state adopt, no forward replay) and re-prefills only
/// the gap; the continuation is token-exact against a same-schedule
/// reference run.
#[test]
fn rewind_into_the_open_turn_restores_the_checkpoint() {
    let cfg = ModelConfig::for_test();
    let toks = tokens(&cfg, 400);

    // Daemon "gap": rewind into turn 2 — adopt turn 1's checkpoint,
    // re-prefill the 10-token gap.
    let dir_gap = temp_dir("rewind-gap");
    let (mut gap_src, server_gap_src) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-a", &dir_gap, None).expect("daemon a");
    gap_src.open_session(1).expect("open");
    gap_src
        .append_tokens(1, &toks[0..300], true)
        .expect("turn 1 content");
    let _ = gap_src.generate(1, 3, 0, 0, 0).expect("turn 1");
    let pos1 = gap_src.stats().expect("stats").committed_tokens as usize;
    gap_src
        .append_tokens(1, &toks[300..350], true)
        .expect("turn 2 content");
    let _ = gap_src.generate(1, 2, 0, 0, 0).expect("turn 2");
    let cut = u64::try_from(pos1 + 10).expect("cut");
    gap_src.rewind(1, cut).expect("rewind into turn 2");
    let gap_cont = gap_src
        .generate(1, 2, 0, 0, 0)
        .expect("continuation after rewind");

    // Reference: the same schedule (turn 1, then the 10-token gap).
    let dir_gap_ref = temp_dir("rewind-gap-ref");
    let (mut gap_reference, server_gap_reference) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-b", &dir_gap_ref, None).expect("daemon b");
    gap_reference.open_session(2).expect("open");
    gap_reference
        .append_tokens(2, &toks[0..300], true)
        .expect("content");
    let _ = gap_reference.generate(2, 3, 0, 0, 0).expect("turn 1");
    gap_reference
        .append_tokens(2, &toks[300..310], true)
        .expect("gap append");
    let ref_cont = gap_reference
        .generate(2, 2, 0, 0, 0)
        .expect("reference continuation");
    assert_eq!(
        gap_cont, ref_cont,
        "§8.4 checkpoint rewind + gap re-prefill continues token-exactly"
    );

    gap_src.shutdown().expect("shutdown a");
    gap_reference.shutdown().expect("shutdown b");
    let (da, _) = server_gap_src.join().expect("server a");
    let (db, _) = server_gap_reference.join().expect("server b");
    assert_eq!(
        da.turn_checkpoint_restores(),
        1,
        "the gap rewind adopted the turn-1 checkpoint"
    );
    assert_eq!(db.turn_checkpoint_restores(), 0);
    let _ = std::fs::remove_dir_all(&dir_gap);
    let _ = std::fs::remove_dir_all(&dir_gap_ref);
}

/// §8.4: a rewind at a checkpoint boundary adopts exactly (no gap),
/// and a rewind before any checkpoint falls back to the full chain
/// replay; both continuations are token-exact against same-schedule
/// reference runs.
#[test]
fn rewind_at_the_boundary_adopts_and_before_it_replays() {
    let cfg = ModelConfig::for_test();
    let toks = tokens(&cfg, 400);
    let dir_bound = temp_dir("rewind-bound");
    let (mut bound, server_bound) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-c", &dir_bound, None).expect("daemon c");
    bound.open_session(3).expect("open");
    bound.append_tokens(3, &toks[0..300], true).expect("append");
    let _ = bound.generate(3, 3, 0, 0, 0).expect("turn");
    let pos3 = bound.stats().expect("stats").committed_tokens;
    bound.rewind(3, pos3).expect("boundary rewind");
    let bound_cont = bound
        .generate(3, 1, 0, 0, 0)
        .expect("boundary continuation");
    bound.open_session(5).expect("open 5");
    bound
        .append_tokens(5, &toks[0..300], true)
        .expect("append 5");
    let _ = bound.generate(5, 3, 0, 0, 0).expect("turn 5");
    bound.rewind(5, 150).expect("pre-checkpoint rewind");
    let bound_fallback = bound
        .generate(5, 2, 0, 0, 0)
        .expect("fallback continuation");

    let dir_bound_ref = temp_dir("rewind-bound-ref");
    let (mut bound_reference, server_bound_reference) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-d", &dir_bound_ref, None).expect("daemon d");
    bound_reference.open_session(4).expect("open");
    bound_reference
        .append_tokens(4, &toks[0..300], true)
        .expect("append");
    let _ = bound_reference.generate(4, 3, 0, 0, 0).expect("turn");
    let ref_bound = bound_reference
        .generate(4, 1, 0, 0, 0)
        .expect("reference continuation");
    bound_reference.open_session(6).expect("open 6");
    bound_reference
        .append_tokens(6, &toks[0..150], true)
        .expect("append 150");
    let ref_fallback = bound_reference
        .generate(6, 2, 0, 0, 0)
        .expect("fallback reference");
    assert_eq!(
        bound_cont, ref_bound,
        "boundary adopt continues token-exactly"
    );
    assert_eq!(
        bound_fallback, ref_fallback,
        "the pre-checkpoint replay fallback continues token-exactly"
    );
    bound.shutdown().expect("shutdown c");
    bound_reference.shutdown().expect("shutdown d");
    let (dc, _) = server_bound.join().expect("server c");
    let (_, res_d) = server_bound_reference.join().expect("server d");
    assert!(res_d.expect("serve loop d"), "shutdown honoured on d");
    assert_eq!(dc.turn_checkpoint_restores(), 1, "boundary rewind adopted");
    let _ = std::fs::remove_dir_all(&dir_bound);
    let _ = std::fs::remove_dir_all(&dir_bound_ref);
}

/// §8.4 ring of 6: after eight further turns, turn 1's checkpoint is
/// evicted and its rewind takes the replay fallback (same
/// continuation as the reference).
#[test]
fn rewind_past_the_ring_eviction_takes_the_replay_fallback() {
    let cfg = ModelConfig::for_test();
    let toks = tokens(&cfg, 400);
    let dir_ring = temp_dir("rewind-ring");
    let (mut ring, server_ring) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-ring", &dir_ring, None).expect("daemon f");
    ring.open_session(7).expect("open");
    ring.append_tokens(7, &toks[0..300], true).expect("append");
    let _ = ring.generate(7, 3, 0, 0, 0).expect("turn 1");
    let pos_ring = ring.stats().expect("stats").committed_tokens;
    for i in 0..8 {
        ring.append_tokens(7, &[toks[300 + i]], true)
            .expect("turn token");
        let _ = ring.generate(7, 1, 0, 0, 0).expect("turn");
    }
    ring.rewind(7, pos_ring)
        .expect("rewind to the evicted checkpoint");
    let ring_cont = ring
        .generate(7, 1, 0, 0, 0)
        .expect("ring-evicted continuation");
    let dir_ring_ref = temp_dir("rewind-ring-ref");
    let (mut ring_reference, server_ring_reference) =
        spawn_daemon(&cfg, "/kestrel-d24-rewind-ring-ref", &dir_ring_ref, None).expect("daemon g");
    ring_reference.open_session(8).expect("open");
    ring_reference
        .append_tokens(8, &toks[0..300], true)
        .expect("append");
    let _ = ring_reference.generate(8, 3, 0, 0, 0).expect("turn 1");
    let ref_ring = ring_reference
        .generate(8, 1, 0, 0, 0)
        .expect("reference continuation");
    assert_eq!(
        ring_cont, ref_ring,
        "an evicted checkpoint falls back to the replay path, same continuation"
    );
    ring.shutdown().expect("shutdown f");
    ring_reference.shutdown().expect("shutdown g");
    let (df, _) = server_ring.join().expect("server f");
    let (_, res_g) = server_ring_reference.join().expect("server g");
    assert!(res_g.expect("serve loop g"), "shutdown honoured on g");
    assert_eq!(
        df.turn_checkpoint_restores(),
        0,
        "the ring of 6 evicted turn 1's checkpoint: no adoption served"
    );
    let _ = std::fs::remove_dir_all(&dir_ring);
    let _ = std::fs::remove_dir_all(&dir_ring_ref);
}

/// §8.5: the periodic low-QoS checkpoint writes the session's `.kpfx`
/// without any explicit `Checkpoint` frame, and a fresh daemon resumes
/// the session token-exactly within the crash-resume gate.
#[test]
fn periodic_checkpoint_enables_crash_resume() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("periodic");
    // 1 s test interval (the plan default is the 15-minute §8.5 value).
    let (mut source, server_source) =
        spawn_daemon(&cfg, "/kestrel-d24-periodic-a", &dir, Some(1)).expect("daemon a");
    let toks = tokens(&cfg, 200);
    source.open_session(1).expect("open");
    source.append_tokens(1, &toks, true).expect("append");
    let _ = source.generate(1, 2, 0, 0, 0).expect("turn");
    let snap_path = dir.join("snap-0000000000000001.kpfx");
    // The serve loop's SERVE_TICK wake reaches the periodic scheduler
    // even with no client frames in flight; a tick may have covered
    // the pre-turn chain, and the scheduler re-checkpoints a changed
    // chain within one more interval. Wait (content-based) until the
    // newest write covers the post-turn chain.
    let post = source.stats().expect("stats").committed_tokens as usize;
    let deadline = Instant::now() + Duration::from_secs(8);
    loop {
        assert!(
            Instant::now() < deadline,
            "§8.5: the periodic checkpoint never covered the post-turn chain ({post} tokens)"
        );
        if let Ok(loaded) = kestrel_core::load_snapshot(&snap_path)
            && loaded.tokens.len() == post
        {
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    // The crash-resume path: a fresh daemon adopts the periodic
    // checkpoint (the post-turn state) and continues token-exactly.
    let (mut adopter, server_adopter) =
        spawn_daemon(&cfg, "/kestrel-d24-periodic-b", &dir, None).expect("daemon b");
    let resume_start = Instant::now();
    adopter
        .restore(snap_path.to_string_lossy().as_bytes())
        .expect("restore");
    adopter.open_session(5).expect("open restored");
    let resumed = adopter.generate(5, 2, 0, 0, 0).expect("generate adopted");
    let elapsed = resume_start.elapsed();
    let cont2 = source.generate(1, 2, 0, 0, 0).expect("source continuation");
    assert_eq!(
        resumed, cont2,
        "§8.5 crash resume from the periodic checkpoint continues token-exactly"
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "§8.5 crash-resume gate <10 s, took {elapsed:?}"
    );
    adopter.shutdown().expect("shutdown b");
    source.shutdown().expect("shutdown a");
    let (da, _) = server_source.join().expect("server a");
    let (_, res_b) = server_adopter.join().expect("server b");
    assert!(res_b.expect("serve loop b"), "shutdown honoured on b");
    assert!(
        da.periodic_checkpoints() >= 1,
        "the periodic scheduler enqueued at least one checkpoint"
    );
    assert_eq!(da.checkpoint_errors(), 0, "no persist failures");
    assert_eq!(
        da.restored_page_adoptions(),
        0,
        "the source daemon never adopted (only daemon b did)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
