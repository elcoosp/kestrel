//! Row 3 decode-stack CPU-encode gate bench (`docs/ARCHITECTURE.md`
//! §12, Days 9–12: "CPU encode ≤ 200 µs"): the per-iteration CPU cost
//! of the §6 two-CB loop over the **full hybrid decode-stack graph** —
//! `CB_A` = embed + the full layer blocks 0..1 (a §5.4 GDN block and a
//! §5.5 QSA block — `qkv_rope_append` → `qsa_block_select` →
//! `qsa_select_pages` → `flash_decode_sparse` → `fd_reduce_oproj` —
//! each closed by the §5.3 expert block, chained through the residual
//! stream), `CB_B` = the remaining layer blocks + the §5.6 head — plus
//! the one-time init cost of encoding the stack ICBs (§6.6 "encoded
//! once at init"; the static command list grows with the layer count,
//! the per-iteration cost does not). The gate measures only CPU-side
//! work: argument-buffer Frame write (QSA window included) +
//! `CB_A`/`CB_B` submit (encode + commit, GPU wait excluded). Off
//! macOS no device exists and the gate cannot run; CI's macos job
//! reports it. Run with `cargo bench -p kestrel-metal --bench
//! stack_encode` or `cargo test --benches -p kestrel-metal`.

fn main() {
    #[cfg(target_os = "macos")]
    {
        match stack_encode_gate() {
            Ok(stats) => {
                println!(
                    "decode-stack CPU encode: {:.1} µs/iteration (write_frame + submit) — gate ≤ 200 µs: {}",
                    stats.encode_us,
                    if stats.encode_us <= 200.0 {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
                println!(
                    "({} iterations, {} CB_A cmds + {} CB_B cmds over {} layers + head; \
                     init ICB encode {:.1} ms, all GPU waits excluded)",
                    stats.iterations,
                    stats.prologue_len,
                    stats.layers_len,
                    stats.n_layers,
                    stats.init_encode_ms,
                );
            }
            Err(e) => println!("decode-stack encode gate: unavailable: {e}"),
        }
    }
    #[cfg(not(target_os = "macos"))]
    println!(
        "decode-stack CPU encode gate: not runnable on this OS; CI's macos job \
         measures write_frame + submit_iteration over the full stack graph on \
         real Metal."
    );
}

#[cfg(target_os = "macos")]
struct StackEncodeStats {
    encode_us: f64,
    iterations: u32,
    prologue_len: usize,
    layers_len: usize,
    n_layers: usize,
    init_encode_ms: f64,
}

/// Daemon-shaped hybrid decode-stack geometry for the gate (the
/// `for_test` dims; `n_layers = 2` with a QSA layer 1 puts a full GDN
/// block and a full §5.5 QSA block in `CB_A` and the head alone in
/// `CB_B` — the §6 split over the hybrid mask).
#[cfg(target_os = "macos")]
fn stack_gate_config() -> kestrel_core::ModelConfig {
    let mut config = kestrel_core::ModelConfig::for_test();
    config.d_model = 64;
    config.vocab = 2;
    config.n_layers = 2;
    config.n_gdn_layers = 1;
    config.n_qsa_layers = 1;
    config.qsa_layer_mask = 1 << 1;
    config.n_experts = 256;
    config.top_k = 8;
    config.expert_inter = 64;
    config.gdn_v_heads = 8;
    config.gdn_qk_heads = 4;
    config.gdn_head_dim = 16;
    config.validate().expect("hybrid stack gate config");
    config
}

#[cfg(target_os = "macos")]
fn stack_encode_gate() -> Result<StackEncodeStats, String> {
    use kestrel_metal::MetalRuntime;
    use kestrel_metal::graph::{StackGeom, alloc_stack_buffers, build_decode_stack_graph};
    use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams, TwoCbLoop};

    const ITERS: u32 = 64;
    let rt = MetalRuntime::new().map_err(|e| e.to_string())?;
    let config = stack_gate_config();
    let weights = kestrel_core::forward::ModelWeights::for_config(&config, 0x6b_65_73_74);
    weights
        .validate(&config)
        .map_err(|e| format!("weights: {e}"))?;
    let geom = StackGeom::from_config(&config)?;
    let bufs = alloc_stack_buffers(&rt, &geom, &weights).map_err(|e| e.to_string())?;
    let (prologue, layers) = build_decode_stack_graph(&geom, &bufs);
    // §6.6: the ICBs encode ONCE at init — measured separately from the
    // per-iteration gate (the command list grows with the layer count;
    // the per-iteration cost must not).
    let t0 = std::time::Instant::now();
    let (loop_, signal) =
        TwoCbLoop::new(&rt, &prologue, &layers, &bufs.arg).map_err(|e| e.to_string())?;
    let init_encode_ms = t0.elapsed().as_secs_f64() * 1e3;

    let g = &geom.graph;
    let params = SortParams {
        w: 1,
        topk: g.top_k as u32,
        n_experts: g.n_experts as u32,
        shared: u32::MAX,
    };
    let embed_params = EmbedParams {
        n_nodes: 1,
        vocab: g.vocab as u32,
        d_model: g.d_model as u32,
    };

    // Warm one iteration end-to-end so first-use pipeline compilation
    // is out of the measurement. The QSA window rides the Frame (the
    // decode position == the committed KV length at staging time).
    let mut frame = IterationFrame::from_params(0, 0, &params, g.top_k, 1, &embed_params);
    frame.set_qsa_window(1, 1);
    loop_.write_frame(&frame).map_err(|e| e.to_string())?;
    signal.signal(1);
    loop_.submit_iteration(1).map_err(|e| e.to_string())?;
    assert!(
        loop_.wait_iteration(1, 15_000),
        "warm-up iteration must finish"
    );

    // Measure only the CPU-side per-iteration work (§6.1/§6.5/§6.6:
    // frame write + submit; the GPU wait happens after the timer).
    let t1 = std::time::Instant::now();
    for i in 1..ITERS {
        let value = u64::from(i) + 1;
        let mut frame = IterationFrame::from_params(i, 0, &params, g.top_k, value, &embed_params);
        frame.set_qsa_window(u64::from(i), u64::from(i));
        loop_.write_frame(&frame).map_err(|e| e.to_string())?;
        loop_.submit_iteration(value).map_err(|e| e.to_string())?;
        // Interleave: signal + wait keeps the queue drained so the
        // measurement never includes queue backpressure from previous
        // iterations.
        signal.signal(value);
        assert!(loop_.wait_iteration(value, 15_000), "bench iteration hung");
    }
    let encode_us = t1.elapsed().as_secs_f64() * 1e6 / f64::from(ITERS);
    Ok(StackEncodeStats {
        encode_us,
        iterations: ITERS,
        prologue_len: loop_.prologue_len(),
        layers_len: loop_.layers_len(),
        n_layers: geom.n_layers,
        init_encode_ms,
    })
}
