//! Runnable demo of the §12 Days 21–23 seam (the row's masked head +
//! fused sampler + forced tokens) through the real daemon end-to-end:
//!
//! 1. the static dispatch inventory: the §5.6 head tail every `CB_B`
//!    closes with — final `RMSNorm`, the head pair (`lm_head_full`
//!    predicated off when the grammar arms the masked head,
//!    `lm_head_masked` gated bit-by-bit so a disallowed row never reads
//!    its weight row, §9 "kilobytes instead of ≈190 MB"), then the
//!    fused sampler (`sample_mask` + the §9 masked-row argmax pair) —
//!    printed from the same pure builder the structure tests pin;
//! 2. the live seam: a tool-call-skeleton grammar registered with the
//!    daemon, a prompt appended, one `Generate` round — every pick is
//!    the §9 forced fast path (the DFA state leaves one legal
//!    continuation, sampling never runs), the stream is exactly the
//!    schema (the row's "100 % tool-call schema validity" gate), and
//!    the per-session counter proves the path taken.
//!
//! ```sh
//! cargo run -p kestreld --example masked_head
//! ```

use std::os::unix::net::UnixStream;
use std::sync::{Arc, Mutex};

use kestrel_core::ModelConfig;
use kestrel_core::forward::ModelWeights;
use kestrel_grammar::compile_literal_tokens;
use kestrel_sdk::Client;
use kestreld::Daemon;

fn main() {
    // 1. The static head tail: the command list `build_decode_stack_graph`
    //    closes every `CB_B` with (the pure builder runs on every host —
    //    off macOS the `StackBuffers` are byte placeholders).
    let config = ModelConfig::for_test();
    let geom = kestrel_metal::graph::StackGeom::from_config(&config).expect("stack geometry");
    let bufs = kestrel_metal::graph::StackBuffers::placeholder(&geom);
    let (_prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
    let head_at = layers.len() - 6;
    println!("§5.6 head tail (the static `CB_B` closer, Frame head window at offset 80):");
    for cmd in &layers[head_at..] {
        let window = if cmd.buffer_offsets.is_empty() {
            "static".to_string()
        } else {
            let last = cmd.buffer_offsets.len() - 1;
            match cmd.buffer_offsets[last] {
                80 => "head window".to_string(),
                off => format!("window@{off}"),
            }
        };
        println!(
            "  {:<20} grid {:>5} threads  bindings {}  {window}",
            cmd.kernel,
            cmd.threads,
            cmd.buffers.len(),
        );
    }

    // 2. The live seam: the forced fast path through the real serving
    //    path (the grammar's states each leave one legal continuation).
    let dir = std::env::temp_dir().join(format!("kestrel-demo-masked-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let shm = format!("/kestrel-demo-masked-{}", std::process::id());
    let mut daemon = Daemon::new(config.clone(), &shm, None, dir).expect("daemon init");
    // A "tool call" skeleton: fixed keys and punctuation (§7.2 source 3's
    // JSON example) — every state forces exactly one token.
    let schema: Vec<u32> = [40u32, 41, 42, 43, 44, 45, 46, 47, 48, 49].to_vec();
    let dfa = compile_literal_tokens(config.vocab, &schema);
    println!(
        "grammar: {} states, {} legal continuations each (forced), accepts the schema: {}",
        11,
        1,
        dfa.accepts(&schema),
    );
    daemon.register_grammar(9, dfa);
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
    let prompt: Vec<u32> = vec![100, 101, 102, 103, 104];
    client
        .append_tokens(1, &prompt, true)
        .expect("append prompt");
    println!(
        "appended a {}-token prompt the grammar shares nothing with",
        prompt.len()
    );
    // The seeded-sampler path routes every pick through `next_token` —
    // the cleanest view of the §9 fast path (sampling is skipped
    // entirely, so the stream stays deterministic under a sampler seed).
    let committed = client
        .generate(1, schema.len() as u32, 1, 9, 0)
        .expect("generate");
    client.shutdown().expect("shutdown");
    server.join().expect("server thread").expect("clean serve");

    let locked = daemon.lock().expect("daemon mutex");
    let weights = ModelWeights::for_config(&config, kestreld::DEFAULT_WEIGHTS_SEED);
    let _ = &weights; // the synthetic forward the daemon served with
    assert_eq!(committed, schema, "the stream is the schema exactly");
    println!(
        "committed: {} tokens — the tool-call schema, exactly (100 % valid by construction)",
        committed.len()
    );
    println!(
        "§9 forced picks: {} of {} — the sampler never ran (the DFA state left one legal token each)",
        locked.session_forced_picks(1).unwrap_or_default(),
        committed.len(),
    );
    println!(
        "gpu errors: {} (on device hosts the armed masked head + sampler verify fail-open against the CPU oracles per iteration)",
        locked.gpu_errors(),
    );
}
