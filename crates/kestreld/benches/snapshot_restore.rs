//! Days 24–26 exit-gate bench (`docs/ARCHITECTURE.md` §12): "restore
//! <2 ms". The gate's plan-scale number (64 MiB GDN blit + block-table
//! copy) is an Apple-hardware quantity; this bench pins the *mechanism*
//! the gate rides on, end-to-end through the real seam — `Restore{path}`,
//! then `OpenSession`, then the first committed token — for both
//! restore layouts the daemon serves: the v3 page-copy `.kpfx`
//! (adopted via `ForwardState::try_resume`, no forward replay) and the
//! v2 chain-only file (the forward replay fallback). The page-copy
//! path must beat the replay path it replaces, and both must continue
//! the session token-exactly (the adoption is bitwise the replayed
//! state).

use std::io;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::Instant;

use kestrel_core::{ModelConfig, load_snapshot, save_snapshot};
use kestrel_sdk::Client;
use kestreld::Daemon;

const ITERS: usize = 60;
const PROMPT_TOKENS: usize = 300;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

/// The serve-thread handle: joins the loop and yields the daemon back
/// for the adoption counters.
type ServerHandle = std::thread::JoinHandle<(Daemon, std::io::Result<bool>)>;

fn spawn_daemon(
    cfg: &ModelConfig,
    shm_name: &str,
    dir: &Path,
) -> io::Result<(Client, ServerHandle)> {
    let mut daemon = Daemon::new(cfg.clone(), shm_name, None, dir.to_path_buf())?;
    let (client_stream, server_stream) = UnixStream::pair()?;
    let server = std::thread::spawn(move || {
        let res = daemon.serve_one_connection(server_stream);
        (daemon, res)
    });
    let client = Client::from_stream(client_stream, cfg.config_hash())?;
    Ok((client, server))
}

/// One crash-resume cycle through the real seam: `Restore{path}` +
/// `OpenSession{sid}` + the first committed token; returns
/// `(elapsed_µs, tokens)`.
fn restore_cycle(client: &mut Client, path: &Path, sid: u64) -> (u128, Vec<u32>) {
    let start = Instant::now();
    client
        .restore(path.to_string_lossy().as_bytes())
        .expect("restore");
    client.open_session(sid).expect("open restored");
    let out = client.generate(sid, 1, 0, 0, 0).expect("first token");
    (start.elapsed().as_micros(), out)
}

fn main() {
    let cfg = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-restore-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let tokens: Vec<u32> = (0..PROMPT_TOKENS)
        .map(|i| (i * 7 + 3) % (cfg.vocab - 1) + 1)
        .map(|t| u32::try_from(t).unwrap_or(1))
        .collect();

    // Produce the two checkpoint layouts from one source daemon: the
    // explicit Checkpoint writes the v3 page-copy file; the v2
    // chain-only file is written directly with the same content key.
    let v3_path = dir.join("snap-0000000000000001.kpfx");
    let v2_path = dir.join("snap-v2.kpfx");
    {
        let (mut src, server) =
            spawn_daemon(&cfg, "/kestrel-restore-bench-src", &dir).expect("source daemon");
        src.open_session(1).expect("open");
        src.append_tokens(1, &tokens, true).expect("append");
        src.checkpoint(1).expect("checkpoint");
        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        while !v3_path.exists() && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        src.shutdown().expect("shutdown");
        let (_, res) = server.join().expect("source server");
        assert!(res.expect("serve loop"), "shutdown honoured");
        let loaded = load_snapshot(&v3_path).expect("v3 checkpoint written");
        save_snapshot(&v2_path, &loaded.snapshot, &loaded.tokens).expect("v2 file");
    }

    let mut adopt_us: Vec<u128> = Vec::with_capacity(ITERS);
    let mut replay_us: Vec<u128> = Vec::with_capacity(ITERS);
    let mut first_adopt: Option<Vec<u32>> = None;
    let mut first_replay: Option<Vec<u32>> = None;

    {
        let (mut client, server) =
            spawn_daemon(&cfg, "/kestrel-restore-bench-adopt", &dir).expect("adopt daemon");
        for i in 0..ITERS {
            let sid = 100 + u64::try_from(i).expect("sid");
            let (elapsed, out) = restore_cycle(&mut client, &v3_path, sid);
            adopt_us.push(elapsed);
            if i == 0 {
                first_adopt = Some(out);
            }
        }
        client.shutdown().expect("shutdown");
        let (daemon, res) = server.join().expect("adopt server");
        assert!(res.expect("serve loop"), "shutdown honoured");
        assert_eq!(
            daemon.restored_page_adoptions(),
            u64::try_from(ITERS).expect("iters"),
            "every v3 restore adopted the persisted pages"
        );
        assert_eq!(daemon.restored_replays(), 0, "no replay on the v3 path");
    }
    {
        let (mut client, server) =
            spawn_daemon(&cfg, "/kestrel-restore-bench-replay", &dir).expect("replay daemon");
        for i in 0..ITERS {
            let sid = 200 + u64::try_from(i).expect("sid");
            let (elapsed, out) = restore_cycle(&mut client, &v2_path, sid);
            replay_us.push(elapsed);
            if i == 0 {
                first_replay = Some(out);
            }
        }
        client.shutdown().expect("shutdown");
        let (daemon, res) = server.join().expect("replay server");
        assert!(res.expect("serve loop"), "shutdown honoured");
        assert_eq!(
            daemon.restored_replays(),
            u64::try_from(ITERS).expect("iters"),
            "every v2 restore took the replay fallback"
        );
    }

    assert_eq!(
        first_adopt, first_replay,
        "the adopted (page-copy) state continues token-exactly like the replayed state"
    );
    adopt_us.sort_unstable();
    replay_us.sort_unstable();
    let adopt_p50 = percent(&adopt_us, 0.50);
    let adopt_p99 = percent(&adopt_us, 0.99);
    let replay_p50 = percent(&replay_us, 0.50);
    let replay_p99 = percent(&replay_us, 0.99);
    println!("restore adopt  (v3 page-copy): p50 {adopt_p50:.1} µs  p99 {adopt_p99:.1} µs");
    println!("restore replay (v2 chain):       p50 {replay_p50:.1} µs  p99 {replay_p99:.1} µs");
    println!(
        "gate: page-copy restore beats the replay it replaces (adopt p99 {adopt_p99:.1} < replay p99 {replay_p99:.1} µs); \
         the plan's <2 ms number is the 64 MiB GDN blit on Apple hardware"
    );
    assert!(
        adopt_p99 < replay_p99,
        "§8.5 page-copy restore must beat the chain replay (adopt p99 {adopt_p99:.1} µs vs replay p99 {replay_p99:.1} µs)"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
