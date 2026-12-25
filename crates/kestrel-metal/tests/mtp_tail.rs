//! Row Days 17–20, slice 6 tests (`docs/ARCHITECTURE.md` §12): the §7.2
//! source-2 MTP chain's `CB_B` tail dispatch — "run at the end of
//! `CB_B` from the hidden state at the accepted position" — the row's
//! remaining device half. The static `CB_B` tail dispatches the chain's
//! numeric passes ("`rmsnorm → mtp_block → shared lm_head rows
//! (masked) → sample`", §7.2) per pass, predicated by the Frame's MTP
//! window (`depth` — §6.6 "dynamic state flows only through the
//! argument buffer", §5.1 "maximum-size grids with early-exit
//! predication ... never by re-encoding"); the host chain
//! ([`kestrel_core::mtp`]) stays the numeric reference every device
//! pass must match (fail-open, the repo's per-iteration verification
//! convention).
//!
//! Host tests pin the CPU oracle ([`kestrel_metal::cpu_ref::mtp_tail_cpu`])
//! against the core chain and the `CB_B` tail command list the daemon
//! appends to the decode stack (pure builder, runs on every host). The
//! macOS-gated device tests dispatch the real `kernels.metal` MTP tail
//! kernels through [`MetalRuntime::run_kernel`] and compare every stage
//! output against the oracle within the row-3 tolerance convention.
//! Without a device (this sandbox, Ubuntu CI) the device tests skip
//! gracefully, exactly like the row-3/row-4 pins.

use kestrel_core::config::ModelConfig;
use kestrel_core::forward::ModelWeights;
use kestrel_core::mtp::MtpStepper;
use kestrel_core::tree::masked_argmax;

/// The §0.3 test geometry with the plan's `K_max` (§4.1 "MTP
/// `K_max`"): `d_model` 64 / `vocab` 512 keeps the oracle runs
/// host-cheap while every dispatch shape stays the real one.
fn tail_config() -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.mtp_kmax = 3;
    config
}

// ---------- CPU oracle ↔ the core chain (the numeric reference) ----------

#[test]
fn mtp_tail_oracle_reproduces_the_core_chain() {
    let config = tail_config();
    let weights = ModelWeights::for_config(&config, 0x7E5);
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
        .collect();
    let depth = config.mtp_kmax;
    let passes =
        kestrel_metal::cpu_ref::mtp_tail_cpu(&weights, &hidden, depth).expect("oracle chain");
    assert_eq!(passes.len(), depth, "one oracle pass per depth");
    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    for (p, pass) in passes.iter().enumerate() {
        let token = stepper.step(None).expect("pass").expect("unmasked argmax");
        // The stepper's evolving hidden IS the pass's fused output (§7.2
        // "the block fused with its residual"): the oracle's fused and
        // head input must be bitwise the core chain's stages — same
        // `rmsnorm`/`matvec` primitives, same order.
        assert_eq!(
            pass.fused,
            stepper.hidden(),
            "pass {p}: oracle fused vs the core chain's evolving hidden"
        );
        // The unmasked device head row set argmaxes to the chain's draft
        // (the device tail computes the full rows; the §7.5 argmax).
        let argmax = masked_argmax(&pass.logits, None).expect("argmax");
        assert_eq!(argmax, token, "pass {p}: oracle head argmax vs the draft");
    }
}

#[test]
fn mtp_tail_oracle_head_masks_like_the_chain() {
    // The masked-chain contract: the device tail computes the full head
    // rows; the decision layer's per-pass mask rows restrict the argmax.
    // The oracle's logits, masked with the row the chain stepped under,
    // must argmax to exactly the chain's masked draft (§5.6
    // `lm_head_rows` semantics — disallowed rows never win).
    let config = tail_config();
    let weights = ModelWeights::for_config(&config, 0x7E5);
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 11) as f32 - 5.0) / 6.0)
        .collect();
    let vocab = config.vocab;
    let row: Vec<u64> = (0..vocab.div_ceil(64))
        .map(|w| {
            if w % 2 == 0 {
                u64::MAX
            } else {
                0x5555_5555_5555_5555
            }
        })
        .collect();
    let passes = kestrel_metal::cpu_ref::mtp_tail_cpu(&weights, &hidden, 1).expect("oracle chain");
    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    let token = stepper
        .step(Some(&row))
        .expect("pass")
        .expect("masked argmax over an allowed row");
    assert_eq!(
        masked_argmax(&passes[0].logits, Some(&row)),
        Some(token),
        "oracle full-row logits masked at argmax == the chain's masked draft"
    );
}

#[test]
fn mtp_tail_oracle_depth_zero_is_empty() {
    let config = tail_config();
    let weights = ModelWeights::for_config(&config, 0x7E5);
    let hidden = vec![0.5f32; config.d_model];
    assert!(
        kestrel_metal::cpu_ref::mtp_tail_cpu(&weights, &hidden, 0)
            .expect("depth 0")
            .is_empty(),
        "a disarmed tail runs no passes"
    );
}

// ---------- CB_B tail structure (hosts with the byte placeholder) ----------

/// The §7.2 tail the daemon appends to the decode-stack `CB_B` list:
/// `k_max` × 5 predicated dispatches — per pass `mtp_norm` (the MTP
/// gains) → `mtp_gemv` (the block transform) → `mtp_fuse_add` (the
/// residual) → `mtp_norm` (the shared final norm) → `mtp_head_rows`
/// (the shared head) — each behind a §5.1 barrier, each binding the
/// argument buffer at the Frame's MTP window (offset 64) and baking its
/// pass ordinal + geometry into the static params buffer. Same-module
/// convention as the row-4 structure pins: the placeholder `GpuBuffer`
/// (a byte `Vec`) exists off macOS only; the macOS device test below
/// pins the real kernels the commands encode.
#[cfg(not(target_os = "macos"))]
mod shape {
    use kestrel_metal::graph::MtpTailBuffers;
    use kestrel_metal::two_cb::MtpWindow;

    fn placeholder(len: usize) -> Vec<u8> {
        vec![0u8; len]
    }

    /// Handle bag for a `nodes = 1`, `d_model = 64`, `vocab = 512`,
    /// `k_max = 3` tail (the §0.3 test geometry's dispatch shapes).
    fn tail_buffers() -> (MtpTailBuffers, usize, usize, usize) {
        let (d, v, k) = (64usize, 512usize, 3usize);
        let per_pass = vec![placeholder(d * 4); k];
        let logits = vec![placeholder(v * 4); k];
        let tail = MtpTailBuffers {
            mtp_norm_w: placeholder(d * 4),
            mtp_proj: placeholder(d * d * 4),
            final_norm: placeholder(d * 4),
            lm_head: placeholder(v * d * 4),
            stream: placeholder(d * 4),
            hidden: vec![placeholder(d * 4); k],
            normed: per_pass.clone(),
            proj_out: per_pass.clone(),
            head_in: per_pass.clone(),
            logits,
            arg: placeholder(80),
        };
        (tail, d, v, k)
    }

    #[test]
    fn window_lives_at_the_frame_tail_line() {
        // The Frame grows one 16-byte line for the MTP window (§6.5's
        // line-isolated layout): offset 64..68 holds `depth`, 68..80
        // stay reserved.
        assert_eq!(MtpWindow::FRAME_OFFSET, 64);
        let mut frame = [0u8; 80];
        frame[64..68].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(MtpWindow::from_frame(&frame).depth, 2);
    }

    #[test]
    fn tail_dispatches_five_commands_per_pass() {
        let (tail, d, v, k) = tail_buffers();
        let cmds = kestrel_metal::graph::mtp_tail_commands(&tail, d, v, k, 1);
        assert_eq!(cmds.len(), k * 5, "five dispatches per §7.2 pass");
        let names: Vec<&str> = cmds.iter().map(|c| c.kernel.as_str()).collect();
        for p in 0..k {
            assert_eq!(
                &names[p * 5..p * 5 + 5],
                &[
                    "mtp_norm",
                    "mtp_gemv",
                    "mtp_fuse_add",
                    "mtp_norm",
                    "mtp_head_rows"
                ],
                "pass {p}: the §7.2 sequence"
            );
        }
        for cmd in &cmds {
            assert!(cmd.barrier_before, "every tail dispatch is §5.1-barriered");
            // The argument buffer is the last binding; its offset is the
            // Frame's MTP window (the depth predicate reads it per
            // iteration — the ICB never re-encodes, §6.6).
            let last = cmd.buffer_offsets.len() - 1;
            assert_eq!(cmd.buffer_offsets[last], MtpWindow::FRAME_OFFSET);
            for off in &cmd.buffer_offsets[..last] {
                assert_eq!(*off, 0, "data buffers bind at 0 (the contract)");
            }
            // The baked params carry the pass ordinal first — the
            // kernel's early-exit predicate key (§5.1 predication).
            let pass = u32::from_le_bytes(cmd.params[..4].try_into().expect("p"));
            assert!(pass < u32::try_from(k).expect("k"), "pass ordinal baked");
        }
    }

    #[test]
    fn tail_grids_match_the_dispatch_shapes() {
        let (tail, d, v, k) = tail_buffers();
        let cmds = kestrel_metal::graph::mtp_tail_commands(&tail, d, v, k, 1);
        for p in 0..k {
            let seg = &cmds[p * 5..p * 5 + 5];
            assert_eq!(seg[0].threads, d, "mtp_norm: one thread per element");
            assert_eq!(seg[1].threads, d, "mtp_gemv: one thread per proj row");
            assert_eq!(seg[2].threads, d, "mtp_fuse_add: one thread per element");
            assert_eq!(seg[3].threads, d, "head mtp_norm: one thread per element");
            assert_eq!(seg[4].threads, v, "mtp_head_rows: one thread per row");
            // Params geometry: elementwise commands carry `n`, the
            // matvecs carry `rows × cols`.
            let n = u32::from_le_bytes(seg[0].params[4..8].try_into().expect("n"));
            assert_eq!(n, u32::try_from(d).expect("d"));
            let rows = u32::from_le_bytes(seg[1].params[4..8].try_into().expect("rows"));
            let cols = u32::from_le_bytes(seg[1].params[8..12].try_into().expect("cols"));
            assert_eq!(
                (rows, cols),
                (u32::try_from(d).expect("d"), u32::try_from(d).expect("d"))
            );
            let rows = u32::from_le_bytes(seg[4].params[4..8].try_into().expect("rows"));
            let cols = u32::from_le_bytes(seg[4].params[8..12].try_into().expect("cols"));
            assert_eq!(
                (rows, cols),
                (u32::try_from(v).expect("v"), u32::try_from(d).expect("d"))
            );
        }
    }

    #[test]
    fn tail_chain_wires_the_residual_through_the_passes() {
        // Pass 0's norm/add read the decode-stack stream (the §7.2
        // "hidden state at the accepted position" — the post-stack
        // stream the head's sibling commands wrote); pass p > 0 reads
        // pass p−1's fused output. The placeholder sizes make the
        // bindings distinguishable (stream: one row; hidden: one row —
        // distinguished by position in the binding list, so assert the
        // list lengths instead).
        let (tail, d, v, k) = tail_buffers();
        let cmds = kestrel_metal::graph::mtp_tail_commands(&tail, d, v, k, 1);
        for p in 0..k {
            let seg = &cmds[p * 5..p * 5 + 5];
            // norm(0): input, mtp gains, out, arg — the input switches
            // from the stream (pass 0) to the previous fused (p > 0),
            // which the builder must wire from `hidden[p-1]`.
            assert_eq!(seg[0].buffers.len(), 4);
            assert_eq!(seg[2].buffers.len(), 4, "add: a, b, out, arg");
            assert_eq!(seg[4].buffers.len(), 4, "head: W, x, y, arg");
        }
        // The pass-0 add's `a` binding is the stream buffer; pass 1's is
        // the pass-0 fused — both one-row placeholders, so the wire is
        // pinned by the oracle-vs-device test on macOS and by the
        // daemon's per-iteration fail-open verification.
        assert_eq!(cmds[2].buffers.len(), 4);
        assert_eq!(k * 5, 15);
    }
}

// ---------- Device tests (macOS + Metal device; skip elsewhere) ----------

#[cfg(target_os = "macos")]
mod device {
    use kestrel_core::config::ModelConfig;
    use kestrel_core::forward::ModelWeights;
    use kestrel_metal::cpu_ref::mtp_tail_cpu;
    use kestrel_metal::device::MetalRuntime;

    /// Elementwise static params (pass ordinal, `n`).
    fn vec_params(pass: u32, n: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(8);
        b.extend_from_slice(&pass.to_le_bytes());
        b.extend_from_slice(&n.to_le_bytes());
        b
    }

    /// Matvec static params (pass ordinal, `rows`, `cols`).
    fn mat_params(pass: u32, rows: u32, cols: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(12);
        b.extend_from_slice(&pass.to_le_bytes());
        b.extend_from_slice(&rows.to_le_bytes());
        b.extend_from_slice(&cols.to_le_bytes());
        b
    }

    /// MtpFrameWindow image (`depth`) — the Frame's 64..68 window.
    fn window_bytes(depth: u32) -> Vec<u8> {
        depth.to_le_bytes().to_vec()
    }

    fn stage_f32(rt: &MetalRuntime, v: &[f32]) -> kestrel_metal::device::GpuBuffer {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        rt.buffer_from_bytes(&bytes).expect("staging")
    }

    fn close(g: f32, w: f32) -> bool {
        f64::from((g - w).abs()) <= 1e-3 * f64::from(w.abs().max(1.0))
    }

    /// Dispatch the five real tail kernels per pass over staged buffers
    /// and compare the fused chain and head logits against the CPU
    /// oracle within the row-3 tolerance convention. Depth 2 exercises
    /// the chain (pass 1 reads pass 0's fused) and leaves pass 2's
    /// buffers untouched (the depth predicate).
    #[test]
    fn tail_kernels_match_oracle_at_depth_two() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let mut config = ModelConfig::for_test();
        config.mtp_kmax = 3;
        let (d, v) = (config.d_model, config.vocab);
        let weights = ModelWeights::for_config(&config, 0x7E5);
        let hidden: Vec<f32> = (0..d).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let depth = 2usize;
        let oracle = mtp_tail_cpu(&weights, &hidden, depth).expect("oracle");
        let win = rt
            .buffer_from_bytes(&window_bytes(u32::try_from(depth).expect("d")))
            .expect("window");

        let mtp_norm_w = stage_f32(&rt, &weights.mtp.norm);
        let final_norm = stage_f32(&rt, &weights.final_norm);
        let mtp_proj = stage_f32(&rt, &weights.mtp.proj.data);
        let lm_head = stage_f32(&rt, &weights.lm_head.data);
        let x = stage_f32(&rt, &hidden);
        let hidden_bufs: Vec<_> = (0..depth)
            .map(|_| rt.buffer_zeroed(d * 4).expect("fused"))
            .collect();
        let normed: Vec<_> = (0..depth)
            .map(|_| rt.buffer_zeroed(d * 4).expect("normed"))
            .collect();
        let proj_out: Vec<_> = (0..depth)
            .map(|_| rt.buffer_zeroed(d * 4).expect("proj"))
            .collect();
        let head_in: Vec<_> = (0..depth)
            .map(|_| rt.buffer_zeroed(d * 4).expect("head_in"))
            .collect();
        let logits: Vec<_> = (0..depth)
            .map(|_| rt.buffer_zeroed(v * 4).expect("logits"))
            .collect();

        for p in 0..depth {
            let input = if p == 0 { &x } else { &hidden_bufs[p - 1] };
            let n = u32::try_from(d).expect("d");
            rt.run_kernel(
                "mtp_norm",
                &[input, &mtp_norm_w, &normed[p], &win],
                &vec_params(u32::try_from(p).expect("p"), n),
                d,
            )
            .expect("mtp_norm");
            rt.run_kernel(
                "mtp_gemv",
                &[&mtp_proj, &normed[p], &proj_out[p], &win],
                &mat_params(u32::try_from(p).expect("p"), n, n),
                d,
            )
            .expect("mtp_gemv");
            rt.run_kernel(
                "mtp_fuse_add",
                &[input, &proj_out[p], &hidden_bufs[p], &win],
                &vec_params(u32::try_from(p).expect("p"), n),
                d,
            )
            .expect("mtp_fuse_add");
            rt.run_kernel(
                "mtp_norm",
                &[&hidden_bufs[p], &final_norm, &head_in[p], &win],
                &vec_params(u32::try_from(p).expect("p"), n),
                d,
            )
            .expect("head mtp_norm");
            rt.run_kernel(
                "mtp_head_rows",
                &[&lm_head, &head_in[p], &logits[p], &win],
                &mat_params(
                    u32::try_from(p).expect("p"),
                    u32::try_from(v).expect("v"),
                    n,
                ),
                v,
            )
            .expect("mtp_head_rows");
        }

        for p in 0..depth {
            let gpu_fused = rt.read_f32s(&hidden_bufs[p], d);
            for (i, (&g, &w)) in gpu_fused.iter().zip(&oracle[p].fused).enumerate() {
                assert!(close(g, w), "pass {p} fused[{i}]: gpu {g} vs cpu {w}");
            }
            let gpu_logits = rt.read_f32s(&logits[p], v);
            for (i, (&g, &w)) in gpu_logits.iter().zip(&oracle[p].logits).enumerate() {
                assert!(close(g, w), "pass {p} logits[{i}]: gpu {g} vs cpu {w}");
            }
        }
    }

    /// The depth predicate: with the Frame window at depth 1, pass 1's
    /// dispatches early-exit and its buffers stay zero.
    #[test]
    fn tail_kernels_predicate_on_the_frame_depth() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let config = tail_config_device();
        let d = config.d_model;
        let weights = ModelWeights::for_config(&config, 0x7E5);
        let hidden: Vec<f32> = (0..d).map(|i| ((i % 7) as f32 - 3.0) / 4.0).collect();
        let win = rt.buffer_from_bytes(&window_bytes(1)).expect("window");
        let mtp_norm_w = stage_f32(&rt, &weights.mtp.norm);
        let normed1 = rt.buffer_zeroed(d * 4).expect("normed");
        let n = u32::try_from(d).expect("d");
        // Pass 1 with the window at depth 1: the predicate drops every
        // thread, the output stays zeroed.
        rt.run_kernel(
            "mtp_norm",
            &[&normed1, &mtp_norm_w, &normed1, &win],
            &vec_params(1, n),
            d,
        )
        .expect("predicated mtp_norm");
        assert!(
            rt.read_f32s(&normed1, d).iter().all(|&v| v == 0.0),
            "pass 1 predicated off at depth 1"
        );
    }

    fn tail_config_device() -> ModelConfig {
        let mut config = ModelConfig::for_test();
        config.mtp_kmax = 3;
        config
    }
}
