//! Runnable demo of the §12 Days 17–20 row's device half — the §7.2
//! source-2 MTP chain's static `CB_B` tail dispatch ("`rmsnorm →
//! mtp_block → shared lm_head rows (masked) → sample`, run at the end
//! of `CB_B` from the hidden state at the accepted position"):
//!
//! 1. the static tail's shape: the per-pass dispatch sequence the
//!    daemon encodes into the decode-stack `CB_B` (five §5.1-barriered
//!    dispatches per pass, each predicated by the Frame's MTP window —
//!    the picked `d_mtp` flows through the argument buffer, the ICB
//!    never re-encodes, §5.1/§6.6);
//! 2. the numeric contract: the host oracle
//!    (`kestrel_metal::cpu_ref::mtp_tail_cpu`) bitwise reproduces the
//!    core chain's (`kestrel_core::mtp`) unmasked stages, and the
//!    per-pass full-head logits masked at argmax reproduce the chain's
//!    masked drafts (§5.6 `lm_head_rows` semantics);
//! 3. the live seam: a "Tier 1 repo file" span is appended, a literal
//!    grammar forces its re-emission, the bootstrap measurement chain
//!    drafts at the governor's cap, and the per-iteration pick moves
//!    window depth onto the measured source — the depth the tail's
//!    Frame window predicates on. On a Metal host the daemon drives
//!    the tail through the real two-CB loop (device passes verified
//!    fail-open against the host chain per iteration); elsewhere the
//!    CPU path serves and the structure pins carry the contract.
//!
//! ```sh
//! cargo run -p kestreld --example mtp_tail
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::config::ModelConfig;
use kestrel_core::forward::ModelWeights;
use kestrel_core::mtp::MtpStepper;
use kestrel_core::tree::masked_argmax;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    // 1. The static tail's shape (the builder output the daemon
    //    appends to the decode-stack `CB_B` list; the all-host
    //    `mtp_tail` structure tests pin the same commands).
    structure_demo();

    // 2. The numeric contract: oracle ↔ core chain, stage for stage.
    let config = ModelConfig::for_test();
    numeric_demo(&config);

    // 3. The live seam.
    live_seam();
}

/// The §7.2 source-2 tail the daemon encodes (off macOS the placeholder
/// `GpuBuffer` byte bags build the exact command lists; on a Metal host
/// the same builder runs inside `build_gpu_loop` and the `mtp_tail`
/// device tests pin the kernels the commands encode).
fn structure_demo() {
    println!(
        "§7.2 source-2 CB_B tail: five §5.1-barriered dispatches per pass, \
         predicated by the Frame's MTP window at offset {} (depth = the §7.4 \
         pick's d_mtp; a pass whose baked ordinal ≥ depth early-exits — §5.1 \
         predication, the ICB never re-encodes):",
        kestrel_metal::two_cb::MtpWindow::FRAME_OFFSET,
    );
    #[cfg(not(target_os = "macos"))]
    {
        let (d, v, k) = (64usize, 512usize, 3usize);
        let row = vec![0u8; d * 4];
        let logits = vec![0u8; v * 4];
        let tail = kestrel_metal::graph::MtpTailBuffers {
            mtp_norm_w: row.clone(),
            mtp_proj: vec![0u8; d * d * 4],
            final_norm: row.clone(),
            lm_head: vec![0u8; v * d * 4],
            stream: row.clone(),
            hidden: vec![row.clone(); k],
            normed: vec![row.clone(); k],
            proj_out: vec![row.clone(); k],
            head_in: vec![row.clone(); k],
            logits: vec![logits; k],
            arg: vec![0u8; 96],
        };
        let cmds = kestrel_metal::graph::mtp_tail_commands(&tail, d, v, k, 1);
        for seg in cmds.chunks(5) {
            let names: Vec<&str> = seg.iter().map(|c| c.kernel.as_str()).collect();
            let threads: Vec<usize> = seg.iter().map(|c| c.threads).collect();
            let pass = u32::from_le_bytes(seg[0].params[..4].try_into().expect("pass"));
            println!(
                "  pass {pass}: {names:?} threads {threads:?} — {} barriered dispatches",
                seg.len(),
            );
        }
    }
    #[cfg(target_os = "macos")]
    println!(
        "  (Metal host: the same commands encode into the static ICBs; \
         the mtp_tail device tests pin the kernels they dispatch)"
    );
    println!();
}

/// The numeric contract: the host oracle bitwise reproduces the core
/// chain's unmasked stages (the same `rmsnorm`/`matvec` primitives),
/// and the per-pass full-head logits masked at argmax reproduce the
/// chain's masked drafts.
fn numeric_demo(config: &ModelConfig) {
    let weights = ModelWeights::for_config(config, 0x7E5);
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
        .collect();
    let depth = config.mtp_kmax.max(2);
    let passes =
        kestrel_metal::cpu_ref::mtp_tail_cpu(&weights, &hidden, depth).expect("oracle chain");
    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    println!(
        "oracle ↔ core chain at d_model {} (depth {depth}):",
        config.d_model
    );
    for (p, pass) in passes.iter().enumerate() {
        let token = stepper.step(None).expect("pass").expect("argmax");
        let bitwise = pass.fused == stepper.hidden();
        let argmax = masked_argmax(&pass.logits, None).expect("argmax");
        println!(
            "  pass {p}: fused bitwise {} — head argmax {} == draft {token}",
            if bitwise { "yes" } else { "NO" },
            argmax,
        );
        assert!(bitwise, "pass {p}: the oracle must be bitwise the chain");
        assert_eq!(argmax, token, "pass {p}: argmax must be the draft");
    }
    println!();
}

/// The live seam: the forced re-emission measures the chain and the
/// pick moves depth onto it — the depth the tail's Frame window
/// predicates on.
fn live_seam() {
    let mut config = ModelConfig::for_test();
    config.mtp_kmax = 3;
    let dir = std::env::temp_dir().join(format!("kestrel-demo-mtp-tail-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-mtp-tail-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    let file: Vec<u32> = (300..340).collect();
    daemon.register_grammar(7, compile_literal_tokens(config.vocab, &file));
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
    client
        .append_tokens(1, &file, true)
        .expect("append repo file");
    println!("appended repo file of {} distinct tokens", file.len());
    let committed = client.generate(1, 40, 0, 7, 0).expect("generate");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");

    let locked = daemon.lock().expect("daemon mutex");
    let last = locked.session_last_window_pick(1);
    println!(
        "committed: {} tokens — the forced stream, exactly; {} §7.4 picks, last = {:?}",
        committed.len(),
        locked.session_window_picks(1).unwrap_or_default(),
        last.map(|p| (p.mode.as_str(), p.w_cap, p.d_mtp)),
    );
    println!(
        "MTP chains drafted: {}; α_mtp {:.3}; α_ngram {:.3}; deepest acceptance: {} \
         drafted tokens; §7.4 prune dropped {} candidates",
        locked.session_mtp_drafts(1).unwrap_or_default(),
        locked.session_alpha_mtp(1).unwrap_or_default(),
        locked.session_alpha_ngram(1).unwrap_or_default(),
        locked.session_max_accepted_depth(1).unwrap_or_default(),
        locked.session_pruned_nodes(1).unwrap_or_default(),
    );
    println!(
        "on a Metal host the seed iteration's CB_B tail dispatched these passes on \
         device (Frame MTP window = the pick's d_mtp) and verified them fail-open \
         against the host chain per iteration"
    );
}
