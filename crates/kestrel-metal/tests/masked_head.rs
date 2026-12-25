//! Row Days 21–23 tests (`docs/ARCHITECTURE.md` §12): the §5.6/§9
//! masked head + fused sampler — "`lm_head_rows` logits **only** for
//! {tree candidate ids ∪ grammar allowed-set}; bitmask-driven;
//! kilobytes instead of 190 MB", "`sample_mask` fused bitmask AND +
//! argmax" — the row's remaining device nouns. The decode-stack `CB_B`
//! closes with the head pair (`lm_head_full` predicated off when the
//! grammar arms the masked head, `lm_head_masked` gated bit-by-bit —
//! a disallowed row never reads `W`) plus `sample_mask` and the
//! `sample_argmax_part`/`sample_argmax_final` reduction, all predicated
//! by the Frame's head window (offset 80 — §6.6 "dynamic state flows
//! only through the argument buffer", §5.1 "maximum-size grids with
//! early-exit predication ... never by re-encoding").
//!
//! Host tests pin the window layout, the command list the graph closes
//! every `CB_B` with, and the CPU oracles ([`kestrel_metal::cpu_ref::
//! apply_mask_row_cpu`]/[`kestrel_metal::cpu_ref::sample_argmax_cpu`])
//! against the core walk's [`masked_argmax`]. The macOS-gated device
//! tests dispatch the real `kernels.metal` head/sampler kernels through
//! [`MetalRuntime::run_kernel`] and compare every output against the
//! oracles (armed rows bitwise, the -inf mask semantics, the argmax
//! slot, and the unarmed predicate). Without a device (this sandbox,
//! Ubuntu CI) the device tests skip gracefully, exactly like the
//! row-3/row-4 pins.

use kestrel_core::tree::masked_argmax;

// ---------- Frame head window ----------

#[test]
fn head_window_lives_at_the_frame_tail_line() {
    use kestrel_metal::two_cb::HeadWindow;
    // The Frame's sixth 16-byte line: offset 80..84 holds `mask_armed`,
    // 84..96 stay reserved (the §6.5 line-isolated layout).
    assert_eq!(HeadWindow::FRAME_OFFSET, 80);
    let mut frame = [0u8; 96];
    frame[80..84].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(HeadWindow::from_frame(&frame).mask_armed, 1);
    frame[80..84].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(HeadWindow::from_frame(&frame).mask_armed, 0);
}

#[test]
fn frame_setter_arms_the_head_window_in_place() {
    use kestrel_metal::two_cb::{EmbedParams, HeadWindow, IterationFrame, SortParams};
    let params = SortParams {
        w: 1,
        topk: 2,
        n_experts: 8,
        shared: 8,
    };
    let embed = EmbedParams {
        n_nodes: 1,
        vocab: 512,
        d_model: 64,
    };
    let mut frame = IterationFrame::from_params(3, 0, &params, 2, 7, &embed);
    assert_eq!(HeadWindow::from_frame(&frame.as_bytes()).mask_armed, 0);
    frame.set_head_window(true);
    let bytes = frame.as_bytes();
    assert_eq!(HeadWindow::from_frame(&bytes).mask_armed, 1);
    // The other windows keep their bytes (§6.5 line isolation).
    assert_eq!(SortParams::from_frame(&bytes), params);
    assert_eq!(EmbedParams::from_frame(&bytes), embed);
    assert_eq!(frame.event_value(), 7);
}

// ---------- CPU oracles ----------

/// `apply_mask_row_cpu` is the `sample_mask` kernel's mirror: allowed
/// rows keep their logits, disallowed rows are exactly -inf (bitwise
/// the kernel's `logits[i] = -INFINITY`).
#[test]
fn mask_row_oracle_sets_disallowed_rows_to_negative_infinity() {
    let vocab = 200usize;
    let mut logits: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.5 - 30.0).collect();
    // Words 0 and 2 fully allowed; word 1 alternates.
    let mut row: Vec<u64> = vec![u64::MAX, 0x5555_5555_5555_5555, u64::MAX, 0];
    row.truncate(vocab.div_ceil(64));
    kestrel_metal::cpu_ref::apply_mask_row_cpu(&mut logits, &row);
    for (i, &v) in logits.iter().enumerate() {
        let allowed = row[i / 64] & (1u64 << (i % 64)) != 0;
        if allowed {
            assert_eq!(v, (i as f32) * 0.5 - 30.0, "allowed row {i} untouched");
        } else {
            assert_eq!(
                v.to_bits(),
                f32::NEG_INFINITY.to_bits(),
                "disallowed row {i} is bitwise -inf"
            );
        }
    }
}

/// `sample_argmax_cpu` is the argmax pair's mirror: the first strict
/// maximum, including across the 256-token chunk boundaries (a tie at
/// the boundary keeps the earlier chunk's index) — and it agrees with
/// the core walk's `masked_argmax` on the post-mask logits.
#[test]
fn argmax_oracle_is_the_first_strict_maximum() {
    let mut logits = vec![-1.0f32; 600];
    logits[42] = 3.0;
    logits[298] = 3.0; // tie across the 256-token chunk boundary
    logits[599] = 2.0;
    assert_eq!(kestrel_metal::cpu_ref::sample_argmax_cpu(&logits), 42);
    logits[42] = 1.0;
    assert_eq!(
        kestrel_metal::cpu_ref::sample_argmax_cpu(&logits),
        298,
        "the later chunk wins only when strictly greater"
    );
    // The masked contract: applying the row, the sampler's argmax is the
    // walk's masked argmax (§5.6 `sample_mask` "fused bitmask AND +
    // argmax").
    let vocab = logits.len();
    let mut row = vec![0u64; vocab.div_ceil(64)];
    for t in [7u32, 298] {
        row[usize::try_from(t).expect("t") / 64] |= 1u64 << (usize::try_from(t).expect("t") % 64);
    }
    let mut masked = logits.clone();
    kestrel_metal::cpu_ref::apply_mask_row_cpu(&mut masked, &row);
    assert_eq!(
        kestrel_metal::cpu_ref::sample_argmax_cpu(&masked),
        masked_argmax(&masked, None).expect("walk argmax"),
        "the device sampler's mirror is the §7.5 walk's decision"
    );
    assert_eq!(
        masked_argmax(&logits, Some(&row)),
        Some(298),
        "the walk's masked argmax agrees over the raw rows"
    );
}

// ---------- CB_B head-tail structure (hosts with the byte placeholder) ----------

/// The §5.6/§9 head tail `build_decode_stack_graph` closes every `CB_B`
/// with: `rmsnorm` → the mutually exclusive head pair → `sample_mask`
/// → the argmax pair — each argument-buffer command binds the Frame's
/// head window (offset 80), each data buffer at 0, the sampler and the
/// reduction behind §5.1 barriers.
#[cfg(not(target_os = "macos"))]
mod shape {
    use kestrel_core::config::ModelConfig;
    use kestrel_metal::graph::{StackBuffers, StackGeom};
    use kestrel_metal::two_cb::HeadWindow;

    fn head_buffers() -> (StackGeom, StackBuffers) {
        let mut config = ModelConfig::for_test();
        config.n_layers = 2;
        config.n_gdn_layers = 2;
        config.n_qsa_layers = 0;
        config.qsa_layer_mask = 0;
        config.validate().expect("gdn-only config");
        let geom = StackGeom::from_config(&config).expect("geometry");
        let bufs = StackBuffers::placeholder(&geom);
        (geom, bufs)
    }

    #[test]
    fn head_tail_closes_cb_b_with_five_predicated_dispatches() {
        let (geom, bufs) = head_buffers();
        let (_prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
        let g = &geom.graph;
        let names: Vec<&str> = layers[layers.len() - 6..]
            .iter()
            .map(|c| c.kernel.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "rmsnorm",
                "lm_head_full",
                "lm_head_masked",
                "sample_mask",
                "sample_argmax_part",
                "sample_argmax_final"
            ],
            "the §5.6 head tail (Days 21–23)"
        );
        // The head pair shares one ICB segment (mutually exclusive by
        // the head window — exactly one arm writes the logits buffer);
        // the sampler and the argmax pair run behind §5.1 barriers.
        let barriers: Vec<bool> = layers[layers.len() - 6..]
            .iter()
            .map(|c| c.barrier_before)
            .collect();
        assert_eq!(
            barriers,
            [g.d_model != 0, false, false, true, true, true],
            "rmsnorm (barriered), the pair (one segment), sampler + argmax"
        );
        let arg_offset = HeadWindow::FRAME_OFFSET;
        for cmd in &layers[layers.len() - 5..] {
            let last = cmd.buffer_offsets.len() - 1;
            assert_eq!(
                cmd.buffer_offsets[last], arg_offset,
                "{} binds the Frame's head window",
                cmd.kernel
            );
            for off in &cmd.buffer_offsets[..last] {
                assert_eq!(*off, 0, "{} data buffers bind at 0", cmd.kernel);
            }
        }
    }

    #[test]
    fn head_tail_binds_the_mask_and_argmax_buffers() {
        let (geom, bufs) = head_buffers();
        let (_prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
        let head_at = layers.len() - 6;
        let [norm, full, masked, smask, apart, afin] = [
            &layers[head_at],
            &layers[head_at + 1],
            &layers[head_at + 2],
            &layers[head_at + 3],
            &layers[head_at + 4],
            &layers[head_at + 5],
        ];
        // rmsnorm: stream, final gains, normed head.
        assert_eq!(norm.kernel, "rmsnorm");
        assert_eq!(norm.buffers.len(), 3);
        // lm_head_full: W, x, logits, arg.
        assert_eq!(full.buffers.len(), 4);
        // lm_head_masked: W, x, logits, the §9 mask row, arg.
        assert_eq!(masked.buffers.len(), 5);
        // sample_mask: logits, mask row, arg.
        assert_eq!(smask.buffers.len(), 3);
        // argmax part: logits, partial max, partial idx, arg;
        // final: partial max, partial idx, the argmax slot, arg.
        assert_eq!(apart.buffers.len(), 4);
        assert_eq!(afin.buffers.len(), 4);
        // Placeholder handles make the bags distinguishable by length
        // where they differ; the wire itself is pinned by the macOS
        // device tests and the daemon's fail-open verify.
        let g = &geom.graph;
        assert_eq!(full.threads, g.nodes * g.vocab, "one thread per row");
        assert_eq!(masked.threads, g.nodes * g.vocab, "one thread per row");
        assert_eq!(smask.threads, g.vocab, "one thread per logits entry");
        let chunks = g.vocab.div_ceil(kestrel_metal::graph::HEAD_ARGMAX_CHUNK);
        assert_eq!(apart.threads, chunks, "one thread per chunk");
        assert_eq!(afin.threads, 1, "the combine runs on one thread");
    }

    #[test]
    fn head_tail_params_bake_the_geometry() {
        let (geom, bufs) = head_buffers();
        let (_prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
        let g = &geom.graph;
        let le = |params: &[u8], off: usize| -> u32 {
            u32::from_le_bytes(params[off..off + 4].try_into().expect("params"))
        };
        // The head pair: `HeadMatStatic{rows: vocab, cols: d_model}`.
        for name in ["lm_head_full", "lm_head_masked"] {
            let cmd = layers
                .iter()
                .find(|c| c.kernel == name)
                .expect("head command");
            assert_eq!(
                le(&cmd.params, 0),
                u32::try_from(g.vocab).unwrap_or(u32::MAX)
            );
            assert_eq!(
                le(&cmd.params, 4),
                u32::try_from(g.d_model).unwrap_or(u32::MAX)
            );
        }
        // sample_mask: `HeadVecStatic{n: vocab}`.
        let smask = layers
            .iter()
            .find(|c| c.kernel == "sample_mask")
            .expect("s");
        assert_eq!(
            le(&smask.params, 0),
            u32::try_from(g.vocab).unwrap_or(u32::MAX)
        );
        // The argmax pair: `HeadArgStatic{n: vocab, chunks}`.
        let chunks = g.vocab.div_ceil(kestrel_metal::graph::HEAD_ARGMAX_CHUNK);
        for name in ["sample_argmax_part", "sample_argmax_final"] {
            let cmd = layers.iter().find(|c| c.kernel == name).expect("a");
            assert_eq!(
                le(&cmd.params, 0),
                u32::try_from(g.vocab).unwrap_or(u32::MAX)
            );
            assert_eq!(
                le(&cmd.params, 4),
                u32::try_from(chunks).unwrap_or(u32::MAX)
            );
        }
    }
}

// ---------- Device tests (macOS + Metal device; skip elsewhere) ----------

#[cfg(target_os = "macos")]
mod device {
    use kestrel_metal::cpu_ref::{apply_mask_row_cpu, sample_argmax_cpu};
    use kestrel_metal::device::MetalRuntime;

    fn window_bytes(armed: u32) -> Vec<u8> {
        armed.to_le_bytes().to_vec()
    }

    fn head_mat_params(rows: u32, cols: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(8);
        b.extend_from_slice(&rows.to_le_bytes());
        b.extend_from_slice(&cols.to_le_bytes());
        b
    }

    fn head_arg_params(n: u32, chunks: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(8);
        b.extend_from_slice(&n.to_le_bytes());
        b.extend_from_slice(&chunks.to_le_bytes());
        b
    }

    fn stage_f32(rt: &MetalRuntime, v: &[f32]) -> kestrel_metal::device::GpuBuffer {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        rt.buffer_from_bytes(&bytes).expect("staging")
    }

    fn stage_u64(rt: &MetalRuntime, v: &[u64]) -> kestrel_metal::device::GpuBuffer {
        let bytes: Vec<u8> = v.iter().flat_map(|w| w.to_le_bytes()).collect();
        rt.buffer_from_bytes(&bytes).expect("staging")
    }

    fn close(g: f32, w: f32) -> bool {
        if g.is_infinite() || w.is_infinite() {
            return g.to_bits() == w.to_bits();
        }
        f64::from((g - w).abs()) <= 1e-3 * f64::from(w.abs().max(1.0))
    }

    /// Dispatch the real head tail armed: the masked head computes the
    /// allowed rows (bitwise the oracle's dot), the sampler -inf's the
    /// disallowed ones, the argmax pair reduces the post-mask logits to
    /// the first strict maximum — the whole buffer equals the oracle's
    /// post-mask distribution and the slot equals the host sampler.
    #[test]
    fn head_tail_kernels_match_the_oracle_when_armed() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let (d, v) = (64usize, 512usize);
        let row_words = v.div_ceil(64);
        // Allow roughly every third row.
        let row: Vec<u64> = (0..row_words)
            .map(|w| {
                if w % 2 == 0 {
                    0x9249_2492_4924_9249
                } else {
                    0x4924_9249_2492_4924
                }
            })
            .collect();
        let allowed: Vec<usize> = (0..v)
            .filter(|&i| row[i / 64] & (1u64 << (i % 64)) != 0)
            .collect();
        let w: Vec<f32> = (0..v * d).map(|i| ((i % 17) as f32 - 8.0) / 9.0).collect();
        let x: Vec<f32> = (0..d).map(|i| ((i % 11) as f32 - 5.0) / 6.0).collect();
        let oracle_logits: Vec<f32> = (0..v)
            .map(|r| (0..d).map(|k| w[r * d + k] * x[k]).sum())
            .collect();
        let mut want = oracle_logits.clone();
        apply_mask_row_cpu(&mut want, &row);

        let win = rt
            .buffer_from_bytes(&window_bytes(1))
            .expect("window armed");
        let w_buf = stage_f32(&rt, &w);
        let x_buf = stage_f32(&rt, &x);
        let mask_buf = stage_u64(&rt, &row);
        let logits = rt.buffer_zeroed(v * 4).expect("logits");
        let chunks = v.div_ceil(256);
        let part_max = rt.buffer_zeroed(chunks * 4).expect("max");
        let part_idx = rt.buffer_zeroed(chunks * 4).expect("idx");
        let out = rt.buffer_zeroed(4).expect("out");

        let rows = u32::try_from(v).unwrap_or(u32::MAX);
        let cols = u32::try_from(d).unwrap_or(u32::MAX);
        rt.run_kernel(
            "lm_head_full",
            &[&w_buf, &x_buf, &logits, &win],
            &head_mat_params(rows, cols),
            v,
        )
        .expect("predicated full head");
        rt.run_kernel(
            "lm_head_masked",
            &[&w_buf, &x_buf, &logits, &mask_buf, &win],
            &head_mat_params(rows, cols),
            v,
        )
        .expect("masked head");
        rt.run_kernel(
            "sample_mask",
            &[&logits, &mask_buf, &win],
            &vec_params_or(v),
            v,
        )
        .expect("sampler");
        rt.run_kernel(
            "sample_argmax_part",
            &[&logits, &part_max, &part_idx, &win],
            &head_arg_params(rows, u32::try_from(chunks).unwrap_or(u32::MAX)),
            chunks,
        )
        .expect("argmax part");
        rt.run_kernel(
            "sample_argmax_final",
            &[&part_max, &part_idx, &out, &win],
            &head_arg_params(rows, u32::try_from(chunks).unwrap_or(u32::MAX)),
            1,
        )
        .expect("argmax final");

        let gpu = rt.read_f32s(&logits, v);
        for (i, (&g, &w)) in gpu.iter().zip(&want).enumerate() {
            assert!(close(g, w), "logits[{i}]: gpu {g} vs cpu {w}");
        }
        let got = rt.read_u32s(&out, 1)[0];
        assert_eq!(
            got,
            sample_argmax_cpu(&want),
            "the §9 masked-row argmax slot"
        );
        // The allowed rows are the full head's rows (bitwise the same
        // ascending dot the `lm_head_full` arm runs — §5.6's two arms
        // agree on every row they both compute).
        for &r in &allowed {
            assert!(
                close(gpu[r], oracle_logits[r]),
                "allowed row {r}: masked arm vs the full distribution"
            );
        }
    }

    /// The unarmed predicates: the masked head and the sampler exit,
    /// the full head runs — the buffer is the raw distribution and the
    /// argmax slot is its first strict maximum.
    #[test]
    fn head_tail_kernels_run_the_full_arm_when_unarmed() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let (d, v) = (64usize, 512usize);
        let w: Vec<f32> = (0..v * d).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let x: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) / 4.0).collect();
        let oracle_logits: Vec<f32> = (0..v)
            .map(|r| (0..d).map(|k| w[r * d + k] * x[k]).sum())
            .collect();
        let win = rt.buffer_from_bytes(&window_bytes(0)).expect("unarmed");
        let mask_buf = rt.buffer_zeroed(v.div_ceil(64) * 8).expect("zero mask");
        let w_buf = stage_f32(&rt, &w);
        let x_buf = stage_f32(&rt, &x);
        let logits = rt.buffer_zeroed(v * 4).expect("logits");
        let chunks = v.div_ceil(256);
        let part_max = rt.buffer_zeroed(chunks * 4).expect("max");
        let part_idx = rt.buffer_zeroed(chunks * 4).expect("idx");
        let out = rt.buffer_zeroed(4).expect("out");
        let rows = u32::try_from(v).unwrap_or(u32::MAX);
        let cols = u32::try_from(d).unwrap_or(u32::MAX);
        rt.run_kernel(
            "lm_head_masked",
            &[&w_buf, &x_buf, &logits, &mask_buf, &win],
            &head_mat_params(rows, cols),
            v,
        )
        .expect("predicated masked head");
        let untouched = rt.read_f32s(&logits, v);
        assert!(
            untouched.iter().all(|&x| x == 0.0),
            "the unarmed masked head never writes"
        );
        rt.run_kernel(
            "lm_head_full",
            &[&w_buf, &x_buf, &logits, &win],
            &head_mat_params(rows, cols),
            v,
        )
        .expect("full head");
        rt.run_kernel(
            "sample_mask",
            &[&logits, &mask_buf, &win],
            &vec_params_or(v),
            v,
        )
        .expect("predicated sampler");
        let gpu = rt.read_f32s(&logits, v);
        for (i, (&g, &w)) in gpu.iter().zip(&oracle_logits).enumerate() {
            assert!(close(g, w), "full-arm logits[{i}]: gpu {g} vs cpu {w}");
        }
        rt.run_kernel(
            "sample_argmax_part",
            &[&logits, &part_max, &part_idx, &win],
            &head_arg_params(rows, u32::try_from(chunks).unwrap_or(u32::MAX)),
            chunks,
        )
        .expect("argmax part");
        rt.run_kernel(
            "sample_argmax_final",
            &[&part_max, &part_idx, &out, &win],
            &head_arg_params(rows, u32::try_from(chunks).unwrap_or(u32::MAX)),
            1,
        )
        .expect("argmax final");
        assert_eq!(
            rt.read_u32s(&out, 1)[0],
            sample_argmax_cpu(&oracle_logits),
            "the full distribution's argmax"
        );
    }

    fn vec_params_or(n: usize) -> Vec<u8> {
        u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes().to_vec()
    }
}
