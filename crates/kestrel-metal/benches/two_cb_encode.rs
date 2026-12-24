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
fn encode_gate() -> Result<EncodeStats, String> {
    use kestrel_metal::two_cb::{IterationFrame, SortParams, TwoCbLoop};
    use kestrel_metal::{GpuBuffer, IndirectCommand, MetalRuntime};

    const ITERS: u32 = 64;
    let rt = MetalRuntime::new().map_err(|e| e.to_string())?;
    let (n_experts, topk, d) = (256usize, 8usize, 64usize);
    let (arg_buf, _len) = rt.new_frame_argument_buffer().map_err(|e| e.to_string())?;
    let router: Vec<f32> = (0..n_experts * d)
        .map(|i| ((i % 31) as f32 - 15.0) / 9.0)
        .collect();
    let to_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let router_buf = rt
        .buffer_from_bytes(&to_f32(&router))
        .map_err(|e| e.to_string())?;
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
    let prologue = vec![IndirectCommand {
        kernel: "dense_gemv".to_string(),
        buffers: vec![router_buf, hidden_buf.clone(), logits_buf],
        params: mat_params,
        threads: n_experts,
        group_threads: 32,
    }];
    let layers = vec![IndirectCommand {
        kernel: "route_select_sort".to_string(),
        buffers: vec![
            sel_buf.clone(),
            rows_buf,
            counts_buf,
            summary_buf,
            arg_buf.clone(),
        ],
        params: Vec::new(),
        threads: n_experts + 1,
        group_threads: n_experts + 1,
    }];
    let (loop_, signal) =
        TwoCbLoop::new(&rt, &prologue, &layers, &arg_buf).map_err(|e| e.to_string())?;

    let params = SortParams {
        w: 1,
        topk: topk as u32,
        n_experts: n_experts as u32,
        shared: n_experts as u32,
    };
    let mut sels = Vec::with_capacity(topk * 12);
    for k in 0..topk {
        sels.extend_from_slice(&u32::try_from(k % n_experts).unwrap_or(0).to_le_bytes());
        sels.extend_from_slice(&0u32.to_le_bytes());
        sels.extend_from_slice(&0.5f32.to_le_bytes());
    }
    let hidden: Vec<f32> = (0..d).map(|i| (i as f32) * 0.1).collect();
    let mut hidden_bytes = Vec::with_capacity(d * 4);
    for v in &hidden {
        hidden_bytes.extend_from_slice(&v.to_le_bytes());
    }
    rt.write_buffer_bytes(&sel_buf, &sels);
    rt.write_buffer_bytes(&hidden_buf, &hidden_bytes);

    // Warm one iteration end-to-end so first-use pipeline compilation
    // is out of the measurement.
    let frame = IterationFrame::from_params(0, 0, &params, topk, 1);
    loop_.write_frame(&frame).map_err(|e| e.to_string())?;
    signal.signal(1);
    loop_.submit_iteration(1).map_err(|e| e.to_string())?;
    assert!(
        loop_.wait_iteration(1, 5_000),
        "warm-up iteration must finish"
    );

    // Measure only the CPU-side per-iteration work (§6.1/§6.5/§6.6:
    // frame write + submit; the GPU wait happens after the timer).
    let t0 = std::time::Instant::now();
    for i in 1..ITERS {
        let value = u64::from(i) + 1;
        let frame = IterationFrame::from_params(i, 0, &params, topk, value);
        loop_.write_frame(&frame).map_err(|e| e.to_string())?;
        loop_.submit_iteration(value).map_err(|e| e.to_string())?;
        // Interleave: signal + wait keeps the queue drained so the
        // measurement never includes queue backpressure from previous
        // iterations.
        signal.signal(value);
        assert!(loop_.wait_iteration(value, 5_000), "bench iteration hung");
    }
    let encode_us = t0.elapsed().as_secs_f64() * 1e6 / f64::from(ITERS);
    Ok(EncodeStats {
        encode_us,
        iterations: ITERS,
        prologue_len: loop_.prologue_len(),
        layers_len: loop_.layers_len(),
    })
}
