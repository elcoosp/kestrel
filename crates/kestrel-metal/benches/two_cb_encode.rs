//! Row 3 CPU-encode gate bench (`docs/ARCHITECTURE.md` §12, Days 9–12:
//! "CPU encode ≤ 200 µs"): the per-iteration CPU cost of the §6 two-CB
//! loop — argument-buffer Frame write + `CB_A`/`CB_B` submit (encode +
//! commit, GPU wait excluded) — measured on real Metal. Off macOS no
//! device exists and the gate cannot run; CI's macos job reports it.
//! Run with `cargo bench -p kestrel-metal --bench two_cb_encode` or
//! `cargo test --benches -p kestrel-metal`.

fn main() {
    #[cfg(target_os = "macos")]
    {
        match encode_gate() {
            Ok(stats) => {
                println!(
                    "two-CB CPU encode: {:.1} µs/iteration (write_frame + submit) — gate ≤ 200 µs: {}",
                    stats.encode_us,
                    if stats.encode_us <= 200.0 {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
                println!(
                    "({} iterations, {} prologue cmds + {} layer cmds, all GPU waits excluded)",
                    stats.iterations, stats.prologue_len, stats.layers_len
                );
            }
            Err(e) => println!("two-CB encode gate: unavailable: {e}"),
        }
    }
    #[cfg(not(target_os = "macos"))]
    println!(
        "two-CB CPU encode gate: not runnable on this OS; CI's macos job \
         measures write_frame + submit_iteration on real Metal."
    );
}

#[cfg(target_os = "macos")]
struct EncodeStats {
    encode_us: f64,
    iterations: u32,
    prologue_len: usize,
    layers_len: usize,
}

#[cfg(target_os = "macos")]
struct GateLoop {
    loop_: kestrel_metal::two_cb::TwoCbLoop,
    signal: kestrel_metal::two_cb::EventSignal,
    params: kestrel_metal::two_cb::SortParams,
    embed_params: kestrel_metal::two_cb::EmbedParams,
}

/// Build the daemon-shaped loop the encode gate measures: `CB_A` = embed
/// → (§5.1 barrier) → layer-0 router, `CB_B` = the §5.3 sort (§6, R5
/// segments).
#[cfg(target_os = "macos")]
fn build_gate_loop(rt: &kestrel_metal::MetalRuntime) -> Result<GateLoop, String> {
    use kestrel_metal::IndirectCommand;
    use kestrel_metal::two_cb::{EmbedParams, SortParams, TwoCbLoop};

    let (n_experts, topk, d) = (256usize, 8usize, 64usize);
    let (arg_buf, _len) = rt.new_frame_argument_buffer().map_err(|e| e.to_string())?;
    let router: Vec<f32> = (0..n_experts * d)
        .map(|i| ((i % 31) as f32 - 15.0) / 9.0)
        .collect();
    let to_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let router_buf = rt
        .buffer_from_bytes(&to_f32(&router))
        .map_err(|e| e.to_string())?;
    let embed: Vec<f32> = (0..2 * d).map(|i| ((i % 17) as f32 - 8.0) / 3.0).collect();
    let embed_buf = rt
        .buffer_from_bytes(&to_f32(&embed))
        .map_err(|e| e.to_string())?;
    let token_buf = rt.buffer_zeroed(4).map_err(|e| e.to_string())?;
    let hidden_buf = rt.buffer_zeroed(d * 4).map_err(|e| e.to_string())?;
    let logits_buf = rt.buffer_zeroed(n_experts * 4).map_err(|e| e.to_string())?;
    let sel_buf = rt
        .buffer_zeroed(topk * core::mem::size_of::<kestrel_metal::RouteSel>())
        .map_err(|e| e.to_string())?;
    let rows_buf = rt
        .buffer_zeroed((n_experts + 1) * core::mem::size_of::<kestrel_metal::RouteMember>())
        .map_err(|e| e.to_string())?;
    let counts_buf = rt
        .buffer_zeroed((n_experts + 1) * 4)
        .map_err(|e| e.to_string())?;
    let summary_buf = rt.buffer_zeroed(4).map_err(|e| e.to_string())?;
    let mut mat_params = Vec::with_capacity(8);
    mat_params.extend_from_slice(&(n_experts as u32).to_le_bytes());
    mat_params.extend_from_slice(&(d as u32).to_le_bytes());
    // The daemon's CB_A: the §5.7 embed (params window at Frame offset
    // 36), then the dependent layer-0 router projection (§5.1 barrier —
    // the segment split orders the dispatches, R5).
    let prologue = vec![
        IndirectCommand::with_arg_offset(
            "embed",
            vec![embed_buf, token_buf.clone(), hidden_buf.clone()],
            kestrel_metal::two_cb::EmbedParams::FRAME_OFFSET,
            Vec::new(),
            d,
            32,
            false,
        ),
        IndirectCommand::new(
            "dense_gemv",
            vec![router_buf, hidden_buf.clone(), logits_buf],
            mat_params,
            n_experts,
            32,
        ),
    ];
    let layers = vec![IndirectCommand::with_arg_offset(
        "route_select_sort",
        vec![
            sel_buf.clone(),
            rows_buf,
            counts_buf,
            summary_buf,
            arg_buf.clone(),
        ],
        SortParams::FRAME_OFFSET,
        Vec::new(),
        n_experts + 1,
        n_experts + 1,
        false,
    )];
    let (loop_, signal) =
        TwoCbLoop::new(rt, &prologue, &layers, &arg_buf).map_err(|e| e.to_string())?;

    let params = SortParams {
        w: 1,
        topk: topk as u32,
        n_experts: n_experts as u32,
        shared: n_experts as u32,
    };
    let embed_params = EmbedParams {
        n_nodes: 1,
        vocab: 2,
        d_model: d as u32,
    };
    let mut sels = Vec::with_capacity(topk * 12);
    for k in 0..topk {
        sels.extend_from_slice(&u32::try_from(k % n_experts).unwrap_or(0).to_le_bytes());
        sels.extend_from_slice(&0u32.to_le_bytes());
        sels.extend_from_slice(&0.5f32.to_le_bytes());
    }
    rt.write_buffer_bytes(&token_buf, &1u32.to_le_bytes());
    rt.write_buffer_bytes(&sel_buf, &sels);
    Ok(GateLoop {
        loop_,
        signal,
        params,
        embed_params,
    })
}

#[cfg(target_os = "macos")]
fn encode_gate() -> Result<EncodeStats, String> {
    use kestrel_metal::two_cb::IterationFrame;

    const ITERS: u32 = 64;
    let rt = kestrel_metal::MetalRuntime::new().map_err(|e| e.to_string())?;
    let gate = build_gate_loop(&rt)?;
    let topk = gate.params.topk as usize;

    // Warm one iteration end-to-end so first-use pipeline compilation
    // is out of the measurement.
    let frame = IterationFrame::from_params(0, 0, &gate.params, topk, 1, &gate.embed_params);
    gate.loop_.write_frame(&frame).map_err(|e| e.to_string())?;
    gate.signal.signal(1);
    gate.loop_.submit_iteration(1).map_err(|e| e.to_string())?;
    assert!(
        gate.loop_.wait_iteration(1, 5_000),
        "warm-up iteration must finish"
    );

    // Measure only the CPU-side per-iteration work (§6.1/§6.5/§6.6:
    // frame write + submit; the GPU wait happens after the timer).
    let t0 = std::time::Instant::now();
    for i in 1..ITERS {
        let value = u64::from(i) + 1;
        let frame =
            IterationFrame::from_params(i, 0, &gate.params, topk, value, &gate.embed_params);
        gate.loop_.write_frame(&frame).map_err(|e| e.to_string())?;
        gate.loop_
            .submit_iteration(value)
            .map_err(|e| e.to_string())?;
        // Interleave: signal + wait keeps the queue drained so the
        // measurement never includes queue backpressure from previous
        // iterations.
        gate.signal.signal(value);
        assert!(
            gate.loop_.wait_iteration(value, 5_000),
            "bench iteration hung"
        );
    }
    let encode_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(ITERS);
    Ok(EncodeStats {
        encode_us,
        iterations: ITERS,
        prologue_len: gate.loop_.prologue_len(),
        layers_len: gate.loop_.layers_len(),
    })
}
