//! Row 3 CPU-encode gate bench (`docs/ARCHITECTURE.md` §12, Days 9–12:
//! "CPU encode ≤ 200 µs"): the per-iteration CPU cost of the §6 two-CB
//! loop — argument-buffer Frame write + `CB_A`/`CB_B` submit (encode +
//! commit, GPU wait excluded) — over the daemon's real layer-0 decode
//! graph (`kestrel_metal::graph::build_layer0_graph`, the command
//! structure the `row3_layer_stack` tests pin) at the daemon's GPU
//! geometry. Off macOS no device exists and the gate cannot run; CI's
//! macos job reports it. Run with `cargo bench -p kestrel-metal --bench
//! two_cb_encode` or `cargo test --benches -p kestrel-metal`.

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
                    "({} iterations, {} CB_A cmds + {} CB_B cmds, all GPU waits excluded)",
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
    geom: kestrel_metal::graph::GraphGeom,
}

/// Build the daemon-shaped loop the encode gate measures: the full
/// layer-0 decode graph (`CB_A` = embed → GDN attention chain → router,
/// `CB_B` = sort → expert compute → residual) at the daemon's GPU
/// geometry — the exact command structure the `row3_layer_stack` tests
/// pin (§6, R5 segments). The stage buffers stay zeroed: the gate
/// measures only the CPU-side per-iteration cost.
#[cfg(target_os = "macos")]
fn build_gate_loop(rt: &kestrel_metal::MetalRuntime) -> Result<GateLoop, String> {
    use kestrel_core::GdnGeom;
    use kestrel_metal::graph::{GraphGeom, Layer0Buffers, build_layer0_graph, layer0_sizes};
    use kestrel_metal::two_cb::TwoCbLoop;

    let geom = GraphGeom {
        d_model: 64,
        vocab: 2,
        n_experts: 256,
        top_k: 8,
        expert_inter: 64,
        nodes: 1,
        gdn: GdnGeom {
            v_heads: 8,
            qk_heads: 4,
            head_dim: 16,
        },
    };
    let s = layer0_sizes(&geom);
    let z = |n: usize| -> Result<_, String> { rt.buffer_zeroed(n).map_err(|e| e.to_string()) };
    let bufs = Layer0Buffers {
        arg: z(s.arg)?,
        token: z(s.token)?,
        embed_table: z(s.embed_table)?,
        embed_out: z(s.embed_out)?,
        x: z(s.x)?,
        normed: z(s.normed)?,
        wq: z(s.wq_wk)?,
        wk: z(s.wq_wk)?,
        wv: z(s.wv)?,
        w_beta: z(s.w_beta)?,
        w_alpha: z(s.w_beta)?,
        wo: z(s.wo)?,
        norm_attn: z(s.norm)?,
        norm_moe: z(s.norm)?,
        q: z(s.q)?,
        k: z(s.k)?,
        v: z(s.v)?,
        beta: z(s.beta)?,
        alpha: z(s.alpha)?,
        state: z(s.state)?,
        gdn_out: z(s.gdn_out)?,
        proj: z(s.proj)?,
        router_w: z(s.router_w)?,
        router_logits: z(s.router_logits)?,
        sel: z(s.sel)?,
        rows: z(s.rows)?,
        counts: z(s.counts)?,
        summary: z(s.summary)?,
        inter: z(s.inter)?,
        gate_stage: (0..geom.top_k)
            .map(|_| z(s.gate_up_slot))
            .collect::<Result<Vec<_>, _>>()?,
        up_stage: (0..geom.top_k)
            .map(|_| z(s.gate_up_slot))
            .collect::<Result<Vec<_>, _>>()?,
        down_stage: z(s.down_stage)?,
        moe_weights: z(s.moe_weights)?,
        moe_out: z(s.moe_out)?,
    };
    let (prologue, layers) = build_layer0_graph(&geom, &bufs);
    let (loop_, signal) =
        TwoCbLoop::new(rt, &prologue, &layers, &bufs.arg).map_err(|e| e.to_string())?;
    Ok(GateLoop {
        loop_,
        signal,
        geom,
    })
}

#[cfg(target_os = "macos")]
fn encode_gate() -> Result<EncodeStats, String> {
    use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams};

    const ITERS: u32 = 64;
    let rt = kestrel_metal::MetalRuntime::new().map_err(|e| e.to_string())?;
    let gate = build_gate_loop(&rt)?;
    let geom = &gate.geom;
    let params = SortParams {
        w: 1,
        topk: geom.top_k as u32,
        n_experts: geom.n_experts as u32,
        shared: u32::MAX,
    };
    let embed_params = EmbedParams {
        n_nodes: 1,
        vocab: geom.vocab as u32,
        d_model: geom.d_model as u32,
    };

    // Warm one iteration end-to-end so first-use pipeline compilation
    // is out of the measurement.
    let frame = IterationFrame::from_params(0, 0, &params, geom.top_k, 1, &embed_params);
    gate.loop_.write_frame(&frame).map_err(|e| e.to_string())?;
    gate.signal.signal(1);
    gate.loop_.submit_iteration(1).map_err(|e| e.to_string())?;
    assert!(
        gate.loop_.wait_iteration(1, 15_000),
        "warm-up iteration must finish"
    );

    // Measure only the CPU-side per-iteration work (§6.1/§6.5/§6.6:
    // frame write + submit; the GPU wait happens after the timer).
    let t0 = std::time::Instant::now();
    for i in 1..ITERS {
        let value = u64::from(i) + 1;
        let frame = IterationFrame::from_params(i, 0, &params, geom.top_k, value, &embed_params);
        gate.loop_.write_frame(&frame).map_err(|e| e.to_string())?;
        gate.loop_
            .submit_iteration(value)
            .map_err(|e| e.to_string())?;
        // Interleave: signal + wait keeps the queue drained so the
        // measurement never includes queue backpressure from previous
        // iterations.
        gate.signal.signal(value);
        assert!(
            gate.loop_.wait_iteration(value, 15_000),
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
