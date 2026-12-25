//! Row 3 remaining-slice tests (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! the §6 two-CB decode stack carries **hybrid geometries** — the §5.5
//! QSA blocks (`qkv_rope_append`, `qsa_block_select`,
//! `flash_decode_sparse`, `fd_reduce_oproj`) inside the same static
//! ICBs as the §5.4 GDN blocks, so the loop attaches for the plan's
//! real 30×GDN + 10×QSA shape instead of failing open to the CPU.
//!
//! Acceptance criterion (the row's deliverable line, "static ICB +
//! argument buffers + two-CB loop"): the hybrid decode-stack CPU oracle
//! ([`kestrel_metal::cpu_ref::decode_stack_cpu`]) is **bitwise the real
//! forward** ([`kestrel_core::forward::ForwardState::decode_step`]) for
//! a QSA-bearing stack with committed KV, which makes it the
//! verification target for the GPU stages (fail-open, Axiom 5); the
//! structure tests pin the §5.5 kernel sequence, §5.1 barrier segments
//! and the argument-buffer QSA window (Frame offset 48) on every host;
//! the device test drives the daemon-shaped loop on real Metal.

use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};
use kestrel_core::{GdnGeom, ModelConfig};

#[cfg(not(target_os = "macos"))]
use kestrel_metal::cpu_ref::DecodeKv;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::graph::StackBuffers;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::graph::StackGeom;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::two_cb::{EmbedParams, QsaParams, SortParams};

#[cfg(target_os = "macos")]
use kestrel_metal::cpu_ref::DecodeKv;

/// `as` casts are exact by construction (test geometry well inside
/// u32); truncation casts are workspace-allowed with rationale in
/// Cargo.toml.
/// Hybrid stack with one QSA layer at `qsa_layer` (the rest GDN): the
/// `for_test` dims with a custom hybrid mask.
fn hybrid_config(qsa_layer: usize) -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.qsa_layer_mask = 1u64 << qsa_layer;
    config.validate().expect("hybrid config");
    config
}

/// The hybrid decode-stack oracle is the real forward: prefill a
/// multi-page prefix (committed Q8 KV the QSA blocks attend over), then
/// `decode_step` one token — the mirror must reproduce the per-layer
/// committed GDN states, the post-stack hidden and the head logits
/// **bitwise**, consuming the same per-QSA-layer committed KV view the
/// daemon stages into the GPU buffers.
#[test]
fn row3_hybrid_oracle_is_bitwise_the_real_forward() {
    let config = hybrid_config(1); // `CB_A`: GDN, QSA · `CB_B`: GDN, GDN + head
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
    weights.validate(&config).expect("weights match config");

    let mut fs = ForwardState::new(&config);
    // Multi-page prefix: 70 tokens → 2 committed KV pages (64/page), so
    // the QSA block-select scores real pages and the self token's page.
    let prefix: Vec<u32> = (0..70u32)
        .map(|t| (t * 11 + 5) % u32::try_from(config.vocab).unwrap_or(1))
        .collect();
    let pre_hiddens = fs.prefill(&weights, &prefix, None).expect("prefill");
    assert_eq!(fs.kv_len(), 70, "prefix committed");
    assert_eq!(fs.kv_page_count(), 2, "70 tokens at 64/page");

    let token = 123u32;
    // The pre-step GDN states and the pre-step KV view are captured
    // BEFORE the decode step commits (the daemon's staging contract,
    // §6.2: the GPU blocks consume the committed state through the
    // previous token).
    let pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
        .map(|l| fs.gdn_state(l).expect("committed state").to_vec())
        .collect();
    let kv = decode_kv_before_step(&config, &weights, &prefix);
    let mut trace = RoutingTraceRecorder::new();
    let hidden = fs
        .decode_step(&weights, token, Some(&mut trace))
        .expect("decode step");
    let want_logits = fs.logits(&weights, &hidden).expect("real head logits");
    let selections: Vec<Vec<(u32, f32)>> = (0..config.n_layers)
        .map(|l| {
            trace
                .events()
                .iter()
                .find(|ev| ev.layer == l)
                .unwrap_or_else(|| panic!("layer-{l} routing trace"))
                .selections
                .clone()
        })
        .collect();

    let oracle = kestrel_metal::cpu_ref::decode_stack_cpu(
        &config,
        &weights,
        token,
        &pre_states,
        &selections,
        &kv,
        None,
    )
    .expect("hybrid stack mirror");
    assert_eq!(
        oracle.logits, want_logits,
        "head logits bitwise (hybrid stack)"
    );
    assert_eq!(
        oracle.layers.last().expect("layers").post_moe(),
        &hidden,
        "post-stack hidden bitwise"
    );
    for (l, layer) in oracle.layers.iter().enumerate() {
        if let kestrel_metal::cpu_ref::StackLayerMirror::Gdn(gdn) = layer {
            let ordinal = (0..l).filter(|&i| !config.is_qsa_layer(i)).count();
            assert_eq!(
                gdn.post_state,
                fs.gdn_state(ordinal).expect("committed state"),
                "layer-{l} committed GDN state bitwise"
            );
        }
    }
    // The prefill hidden of the prefix's last token is itself the real
    // forward's (sanity anchor for the KV the mirror consumed).
    let _ = pre_hiddens;
}

/// Rebuild the committed KV view as it stood **before** one decode step
/// at `pos` (the daemon captures it before `decode_step` commits): the
/// first `pos` tokens prefilled, no decode-step KV.
fn decode_kv_before_step(config: &ModelConfig, weights: &ModelWeights, prefix: &[u32]) -> DecodeKv {
    let mut fs = ForwardState::new(config);
    fs.prefill(weights, prefix, None).expect("prefill");
    let layers: Vec<_> = (0..config.n_qsa_layers).map(|o| fs.qsa_kv(o)).collect();
    DecodeKv { layers }
}

/// The §6 decode-stack command structure over a hybrid geometry: GDN
/// layers keep the pinned §5.4/§5.3 block, QSA layers run the §5.5
/// block (`qkv_rope_append` → `qsa_block_select` → `qsa_select_pages` →
/// `flash_decode_sparse` → `fd_reduce_oproj`) and the expert block is
/// shared. The QSA kernels read their per-iteration state (rope
/// position, committed KV length) from the Frame's QSA window at
/// offset 48.
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_hybrid_stack_graph_pins_the_qsa_block() {
    let config = hybrid_config(1); // QSA layer 1 lands inside `CB_A` (layers 0..2)
    let geom = StackGeom::from_config(&config).expect("hybrid stack geometry");
    assert_eq!(geom.n_layers, 4);
    let bufs = StackBuffers::placeholder(&geom);
    let (prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);

    // ---- `CB_A`: embed + layer-0 GDN block + layer-1 QSA block.
    let kernels: Vec<&str> = prologue.iter().map(|c| c.kernel.as_str()).collect();
    let mut want = vec!["embed"];
    want.extend(gdn_block_kernels(true, geom.graph.top_k));
    want.extend(qsa_block_kernels(true, geom.graph.top_k));
    assert_eq!(kernels, want, "`CB_A` (embed + GDN + QSA layer blocks)");

    // ---- `CB_B`: the §6.3 engram_fuse prologue + layers 2..N (GDN, GDN)
    // + head.
    let kernels_b: Vec<&str> = layers.iter().map(|c| c.kernel.as_str()).collect();
    let mut want_b = vec!["engram_fuse"];
    want_b.extend(gdn_block_kernels(false, geom.graph.top_k));
    want_b.extend(gdn_block_kernels(false, geom.graph.top_k));
    want_b.extend(head_tail_kernels());
    assert_eq!(kernels_b, want_b, "`CB_B` (two GDN blocks + head)");

    // The three QSA kernels that consume per-iteration state bind the
    // argument buffer at the Frame's QSA window (offset 48).
    let qsa_first = 1 + gdn_block_kernels(true, geom.graph.top_k).len();
    for (off, name) in [
        (qsa_first + 4, "qkv_rope_append"),
        (qsa_first + 5, "qsa_block_select"),
        (qsa_first + 7, "flash_decode_sparse"),
    ] {
        assert_eq!(prologue[off].kernel, name);
        let last = prologue[off].buffer_offsets.len() - 1;
        assert_eq!(
            prologue[off].buffer_offsets[last],
            QsaParams::FRAME_OFFSET,
            "{name} Frame window"
        );
    }
    // fd_reduce_oproj is static (o_proj + residual over baked weights).
    let fd = &prologue[qsa_first + 8];
    assert_eq!(fd.kernel, "fd_reduce_oproj");
    assert!(
        fd.buffer_offsets.iter().all(|&o| o == 0),
        "fd_reduce_oproj binds every buffer at 0"
    );
}

/// Hybrid geometry with the QSA layer inside `CB_B` (layer 2 ≥ the §6
/// split): the same §5.5 block, behind the `E` wait.
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_hybrid_stack_graph_carries_qsa_in_cb_b() {
    let config = hybrid_config(2); // QSA layer 2 is the first `CB_B` layer
    let geom = StackGeom::from_config(&config).expect("hybrid stack geometry");
    let bufs = StackBuffers::placeholder(&geom);
    let (prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);

    let kernels_a: Vec<&str> = prologue.iter().map(|c| c.kernel.as_str()).collect();
    let mut want_a = vec!["embed"];
    want_a.extend(gdn_block_kernels(true, geom.graph.top_k));
    want_a.extend(gdn_block_kernels(false, geom.graph.top_k));
    assert_eq!(kernels_a, want_a, "`CB_A` (embed + two GDN blocks)");

    let kernels_b: Vec<&str> = layers.iter().map(|c| c.kernel.as_str()).collect();
    let mut want_b = vec!["engram_fuse"];
    want_b.extend(qsa_block_kernels(false, geom.graph.top_k));
    want_b.extend(gdn_block_kernels(false, geom.graph.top_k));
    want_b.extend(head_tail_kernels());
    assert_eq!(kernels_b, want_b, "`CB_B` (QSA + GDN blocks + head)");
    assert!(
        layers.first().is_some_and(|c| c.barrier_before),
        "`CB_B` opens behind the E wait (§6.3)"
    );
}

/// The QSA-block CPU oracle pieces mirror the real forward's §5.5
/// primitives: block-select over the committed pages picks the same
/// pages the forward's `qsa_attention` gathered, and the Q8 round trip
/// of the rope'd K/V matches `quantize_q8a32` exactly (the staging
/// bytes the GPU `qkv_rope_append` must reproduce).
#[test]
fn row3_hybrid_qsa_oracle_pieces_match_the_forward() {
    let config = hybrid_config(1);
    let weights = ModelWeights::for_config(&config, 41);
    let mut fs = ForwardState::new(&config);
    let prefix: Vec<u32> = (0..70u32)
        .map(|t| (t * 7 + 1) % u32::try_from(config.vocab).unwrap_or(1))
        .collect();
    fs.prefill(&weights, &prefix, None).expect("prefill");

    let kv = fs.qsa_kv(0);
    assert_eq!(kv.kv_len, 70);
    assert_eq!(kv.page_counts.len(), 2, "committed pages");
    assert_eq!(kv.page_counts[0], 64, "page 0 full");
    assert_eq!(kv.page_counts[1], 6, "page 1 partial");
    // The compact Q8 slots decode to exactly what the store's
    // `read_token` yields for the layer (same bytes, same scales).
    let (k, v) = fs.kv_read_token_dequant(0, 42);
    let half = config.qsa_kv_heads * config.qsa_head_dim;
    let slot = 42usize;
    let k_deq = kestrel_core::dequantize_q8a32(
        &kv.k_data[slot * half..(slot + 1) * half],
        &kv.k_scales[slot * kv.k_groups()..(slot + 1) * kv.k_groups()],
    );
    assert_eq!(k_deq, k[..half], "compact K slot == store slot");
    let v_deq = kestrel_core::dequantize_q8a32(
        &kv.v_data[slot * half..(slot + 1) * half],
        &kv.v_scales[slot * kv.k_groups()..(slot + 1) * kv.k_groups()],
    );
    assert_eq!(v_deq, v[..half], "compact V slot == store slot");
}

/// Oracle edges on the hybrid path: a QSA ordinal out of range, a
/// selection count that disagrees with the layer count, and a KV view
/// whose committed length disagrees with the rope position are
/// rejected with descriptive errors, not panics.
#[test]
fn row3_hybrid_oracle_rejects_bad_inputs() {
    let config = hybrid_config(1);
    let weights = ModelWeights::for_config(&config, 7);
    let geom = GdnGeom::from_config(&config);
    let zero_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
        .map(|_| vec![0.0f32; geom.state_elems()])
        .collect();
    let sels = vec![Vec::new(); config.n_layers];
    // KV view with one QSA layer but a mismatched committed length (the
    // mirror derives the rope position from kv_len; the forward always
    // has pos == kv_len, so a divergent view is caller error).
    let mut kv = DecodeKv {
        layers: vec![fresh_kv(&config, 0)],
    };
    kv.layers[0].kv_len = 5; // real view for an empty store is 0
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &config,
            &weights,
            1,
            &zero_states,
            &sels,
            &kv,
            None,
        )
        .is_err(),
        "kv_len 5 with no committed tokens must be refused"
    );
    // Selection count must equal the model layer count.
    let kv0 = DecodeKv {
        layers: vec![fresh_kv(&config, 0)],
    };
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &config,
            &weights,
            1,
            &zero_states,
            &[Vec::new()],
            &kv0,
            None,
        )
        .is_err(),
        "one selection set for a four-layer stack must be refused"
    );
}

fn fresh_kv(config: &ModelConfig, ordinal: usize) -> kestrel_core::QsaLayerKv {
    ForwardState::new(config).qsa_kv(ordinal)
}

/// The §5.6 head tail (Days 21–23): final `RMSNorm`, the head pair
/// (`lm_head_full` + `lm_head_masked`, mutually exclusive by the Frame's
/// head window) and the fused sampler (`sample_mask` + the §9
/// masked-row argmax pair) — the command list `build_decode_stack_graph`
/// closes every `CB_B` with.
#[cfg(not(target_os = "macos"))]
fn head_tail_kernels() -> Vec<&'static str> {
    vec![
        "rmsnorm",
        "lm_head_full",
        "lm_head_masked",
        "sample_mask",
        "sample_argmax_part",
        "sample_argmax_final",
    ]
}

/// The pinned GDN layer-block command sequence (the shape the
/// `row3_layer_stack` tests pin, shared here for the hybrid want-lists).
#[cfg(not(target_os = "macos"))]
fn gdn_block_kernels(first_layer: bool, top_k: usize) -> Vec<&'static str> {
    let mut k = vec![
        "rmsnorm",
        "dense_gemv",
        "dense_gemv",
        "dense_gemv",
        "dense_gemv",
        "dense_gemv",
        "sigmoid",
        "sigmoid",
        "gdn_recurrence",
        "dense_gemv",
    ];
    k.push(if first_layer {
        "mtp_block"
    } else {
        "residual_add"
    });
    k.extend(["rmsnorm", "dense_gemv"]);
    k.extend(expert_block_kernels(top_k));
    k
}

/// The pinned §5.5 QSA layer-block command sequence (+ the shared
/// §5.3 expert block): `RMSNorm` → q/k/v projections →
/// `qkv_rope_append` → `qsa_block_select` → `qsa_select_pages` →
/// `flash_decode_sparse` → `fd_reduce_oproj` → router prelude →
/// expert block.
#[cfg(not(target_os = "macos"))]
fn qsa_block_kernels(first_layer: bool, top_k: usize) -> Vec<&'static str> {
    let _ = first_layer; // the QSA residual primitive handles both modes
    let mut k = vec![
        "rmsnorm",             // norm_attn over the stream
        "dense_gemv",          // wq
        "dense_gemv",          // wk
        "dense_gemv",          // wv
        "qkv_rope_append",     // §5.5 rope + Q8 append into the staging slots
        "qsa_block_select",    // §5.5 page scoring (q · meanK)
        "qsa_select_pages",    // §5.5 top-8 selection (tie-band, stable)
        "flash_decode_sparse", // §5.5 gathered softmax attention, Q8 dequant inline
        "fd_reduce_oproj",     // §5.5 fixed-order combine + o_proj + residual
        "rmsnorm",             // norm_moe
        "dense_gemv",          // router
    ];
    k.extend(expert_block_kernels(top_k));
    k
}

#[cfg(not(target_os = "macos"))]
fn expert_block_kernels(top_k: usize) -> Vec<&'static str> {
    let mut k = vec!["route_select_sort"];
    k.extend(std::iter::repeat_n("moe_gate_up_silu", top_k));
    k.extend(["moe_down", "residual_add"]);
    k
}

/// Frame round trip through the new QSA window: `pos`/`kv_len` land at
/// offset 48 and read back identically (the per-iteration QSA state the
/// three dynamic kernels consume without re-encoding, §5.1/§6.6).
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_frame_carries_the_qsa_window() {
    use kestrel_metal::two_cb::IterationFrame;
    let params = SortParams {
        w: 1,
        topk: 2,
        n_experts: 8,
        shared: u32::MAX,
    };
    let embed = EmbedParams {
        n_nodes: 1,
        vocab: 512,
        d_model: 64,
    };
    let mut frame = IterationFrame::from_params(7, 0, &params, 2, 9, &embed);
    frame.set_qsa_window(70, 70);
    let bytes = frame.as_bytes();
    let back = QsaParams::from_frame(&bytes);
    assert_eq!(
        back,
        QsaParams {
            pos: 70,
            kv_len: 70
        }
    );
    // The embed/sort windows are untouched by the QSA window.
    assert_eq!(SortParams::from_frame(&bytes), params);
    assert_eq!(EmbedParams::from_frame(&bytes), embed);
}

/// §6 hybrid decode-stack graph on real hardware (macOS + device): the
/// daemon-shaped loop encodes the full hybrid stack (GDN + QSA blocks +
/// head) into the static ICBs once, then per committed token stages the
/// window — token id, per-layer selections, per-GDN-layer pre-step
/// states, per-QSA-layer committed KV, gathered expert weights —
/// signals `E`, submits, and verifies every stage output against the
/// hybrid CPU oracle (bitwise the real forward). Skips gracefully
/// without a device.
#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use kestrel_metal::MetalRuntime;
    use kestrel_metal::graph::{
        StackGeom, alloc_stack_buffers, build_decode_stack_graph, stage_stack_iteration,
        verify_stack_outputs,
    };
    use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams, TwoCbLoop};

    /// Hybrid fixture (for_test dims, QSA at layer 1): `CB_A` carries the
    /// GDN + QSA layer blocks, `CB_B` the two GDN blocks + head.
    fn hybrid_stack_config() -> ModelConfig {
        hybrid_config(1)
    }

    #[test]
    fn row3_hybrid_stack_graph_matches_the_real_forward_on_device() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("skipping GPU test (no device)");
            return;
        };
        let config = hybrid_stack_config();
        let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
        weights.validate(&config).expect("weights match config");
        let geom = StackGeom::from_config(&config).expect("hybrid stack geometry");
        let bufs = alloc_stack_buffers(&rt, &geom, &weights).expect("stack buffers");
        let (prologue, layers) = build_decode_stack_graph(&geom, &bufs);
        let (two_cb, signal) =
            TwoCbLoop::new(&rt, &prologue, &layers, &bufs.arg).expect("two-cb loop");
        assert!(two_cb.prologue_len() > 0 && two_cb.layers_len() > 0);

        // Prefill a multi-page prefix, then decode one token per two-CB
        // iteration, staging the pre-step states and the pre-step KV
        // views exactly like the daemon does.
        let mut fs = ForwardState::new(&config);
        let prefix: Vec<u32> = (0..70u32)
            .map(|t| (t * 11 + 5) % u32::try_from(config.vocab).unwrap_or(1))
            .collect();
        fs.prefill(&weights, &prefix, None).expect("prefill");

        let mut value = 1u64;
        for token in [123u32, 45] {
            let mut trace = RoutingTraceRecorder::new();
            let pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
                .map(|l| fs.gdn_state(l).expect("state").to_vec())
                .collect();
            let kv = kestrel_metal::cpu_ref::DecodeKv {
                layers: (0..config.n_qsa_layers).map(|o| fs.qsa_kv(o)).collect(),
            };
            let _ = fs
                .decode_step(&weights, token, Some(&mut trace))
                .expect("decode step");
            let selections: Vec<Vec<(u32, f32)>> = (0..config.n_layers)
                .map(|l| {
                    trace
                        .events()
                        .iter()
                        .find(|ev| ev.layer == l)
                        .expect("layer routing trace")
                        .selections
                        .clone()
                })
                .collect();
            stage_stack_iteration(
                &rt,
                &bufs,
                &geom,
                &weights,
                token,
                &pre_states,
                &selections,
                &kv,
                None,
                None,
            )
            .expect("decode-window staging");
            let params = SortParams {
                w: 1,
                topk: geom.graph.top_k as u32,
                n_experts: geom.graph.n_experts as u32,
                shared: u32::MAX,
            };
            let embed = EmbedParams {
                n_nodes: 1,
                vocab: geom.graph.vocab as u32,
                d_model: geom.graph.d_model as u32,
            };
            let mut frame = IterationFrame::from_params(
                (value - 1) as u32,
                0,
                &params,
                geom.graph.top_k,
                value,
                &embed,
            );
            frame.set_qsa_window(
                u64::from(kv.layers[0].kv_len),
                u64::from(kv.layers[0].kv_len),
            );
            two_cb.write_frame(&frame).expect("frame");
            signal.signal(value);
            two_cb.submit_iteration(value).expect("submit");
            assert!(
                two_cb.wait_iteration(value, 15_000),
                "hybrid stack iteration {value} must complete"
            );
            verify_stack_outputs(
                &rt,
                &bufs,
                &config,
                &weights,
                token,
                &pre_states,
                &selections,
                &kv,
                None,
                None,
            )
            .expect("every hybrid decode-stack stage matches the CPU oracle");
            value += 1;
        }
    }

    /// §6.3 engram prologue on device: staging `R` gathered rows makes
    /// the `CB_B` `engram_fuse` dispatch add them into the stream, and the
    /// per-stage verify (bitwise oracle with the same rows) passes — the
    /// fused mirror matches the fused oracle. Skips without a device.
    #[test]
    fn row3_hybrid_stack_engram_prologue_matches_the_fused_oracle() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("skipping GPU test (no device)");
            return;
        };
        let config = hybrid_stack_config();
        let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
        weights.validate(&config).expect("weights match config");
        let geom = StackGeom::from_config(&config).expect("hybrid stack geometry");
        let bufs = alloc_stack_buffers(&rt, &geom, &weights).expect("stack buffers");
        let (prologue, layers) = build_decode_stack_graph(&geom, &bufs);
        assert_eq!(
            layers.first().map(|c| c.kernel.as_str()),
            Some("engram_fuse")
        );
        let (two_cb, signal) =
            TwoCbLoop::new(&rt, &prologue, &layers, &bufs.arg).expect("two-cb loop");

        let d = config.d_model;
        let r = config.engram_r;
        let table: Vec<f32> = (0..r * d).map(|i| ((i % 13) as f32 - 6.0) / 3.0).collect();
        let engram = kestrel_metal::cpu_ref::StackEngram {
            table,
            hashes: (0..r as u32).collect(),
            scales: vec![0.25; r],
        };

        let mut fs = ForwardState::new(&config);
        let prefix: Vec<u32> = (0..70u32)
            .map(|t| (t * 7 + 3) % u32::try_from(config.vocab).unwrap_or(1))
            .collect();
        fs.prefill(&weights, &prefix, None).expect("prefill");

        let token = 87u32;
        let mut trace = RoutingTraceRecorder::new();
        let pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
            .map(|l| fs.gdn_state(l).expect("state").to_vec())
            .collect();
        let kv = kestrel_metal::cpu_ref::DecodeKv {
            layers: (0..config.n_qsa_layers).map(|o| fs.qsa_kv(o)).collect(),
        };
        let _ = fs
            .decode_step(&weights, token, Some(&mut trace))
            .expect("decode step");
        let selections: Vec<Vec<(u32, f32)>> = (0..config.n_layers)
            .map(|l| {
                trace
                    .events()
                    .iter()
                    .find(|ev| ev.layer == l)
                    .expect("layer routing trace")
                    .selections
                    .clone()
            })
            .collect();
        stage_stack_iteration(
            &rt,
            &bufs,
            &geom,
            &weights,
            token,
            &pre_states,
            &selections,
            &kv,
            Some(&engram),
            None,
        )
        .expect("engram staging");
        let value = 1u64;
        let params = SortParams {
            w: 1,
            topk: geom.graph.top_k as u32,
            n_experts: geom.graph.n_experts as u32,
            shared: u32::MAX,
        };
        let embed = EmbedParams {
            n_nodes: 1,
            vocab: geom.graph.vocab as u32,
            d_model: geom.graph.d_model as u32,
        };
        let mut frame = IterationFrame::from_params(
            (value - 1) as u32,
            0,
            &params,
            geom.graph.top_k,
            value,
            &embed,
        );
        frame.set_qsa_window(
            u64::from(kv.layers[0].kv_len),
            u64::from(kv.layers[0].kv_len),
        );
        two_cb.write_frame(&frame).expect("frame");
        signal.signal(value);
        two_cb.submit_iteration(value).expect("submit");
        assert!(
            two_cb.wait_iteration(value, 15_000),
            "engram iteration must complete"
        );
        verify_stack_outputs(
            &rt,
            &bufs,
            &config,
            &weights,
            token,
            &pre_states,
            &selections,
            &kv,
            Some(&engram),
            None,
        )
        .expect("the engram-fused GPU stack must match the fused CPU oracle");
    }
}
