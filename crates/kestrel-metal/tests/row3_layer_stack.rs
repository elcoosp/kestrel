//! Row 3 remaining-slice tests (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! the §6 two-CB ICBs carry the model graph's layer-0 decode block —
//! `CB_A` the §5.7 `embed` of the committed token followed by the GDN
//! layer-0 attention chain (§5.4: `RMSNorm` → fused in-projections →
//! sigmoid β/α → `gdn_recurrence` → out-projection → residual) and the
//! layer-0 router projection over the true post-attention input,
//! `CB_B` the §5.3 expert-major `route_select_sort` followed by the
//! expert compute (`moe_gate_up_silu` × top-k → `moe_down` → residual).
//!
//! Structure assertions (kernel sequence, §5.1 barrier segments,
//! argument-buffer windows, static params, thread grids) run on every
//! host against the same [`kestrel_metal::graph::build_layer0_graph`]
//! the macOS daemon encodes; the layer-0 CPU oracle
//! ([`kestrel_metal::cpu_ref::layer0_forward_cpu`]) is pinned bitwise
//! against the real `kestrel-core` hybrid forward, which makes it a
//! valid verification target for the GPU stages (fail-open, Axiom 5).

use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};
use kestrel_core::{GdnGeom, ModelConfig};

use kestrel_metal::graph::GraphGeom;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::graph::Layer0Buffers;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::graph::StackBuffers;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::graph::StackGeom;
#[cfg(not(target_os = "macos"))]
use kestrel_metal::two_cb::{EmbedParams, SortParams};

/// Deterministic single-layer config: layer 0 is a GDN layer, so the
/// real forward's `decode_step` is exactly the layer-0 block the GPU
/// graph implements — the oracle pin below compares the two bitwise.
fn single_layer_config() -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.n_layers = 1;
    config.n_gdn_layers = 1;
    config.n_qsa_layers = 0;
    config.qsa_layer_mask = 0;
    config.validate().expect("single-layer config");
    config
}

#[cfg(not(target_os = "macos"))]
fn le_u32(params: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(params[off..off + 4].try_into().expect("params window"))
}

// `as` casts are exact by construction (test geometry well inside u32);
// truncation casts are workspace-allowed with rationale in Cargo.toml.
#[cfg(not(target_os = "macos"))]
fn u32v(v: usize) -> u32 {
    v as u32
}

/// The §6/§5.7 layer-0 command structure: kernel sequence, §5.1 barrier
/// segments, argument-buffer windows (the embed params window at Frame
/// offset 36, the sort window at offset 4), static per-model params and
/// thread grids — encoded once, never re-encoded (§6.6). Runs on hosts
/// without a Metal device against [`Layer0Buffers::placeholder`] (the
/// macOS job exercises the same graph on real hardware through the
/// device tests and the daemon).
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_layer0_graph_pins_the_plan_split() {
    let config = ModelConfig::for_test();
    let geom = GraphGeom::from_config(&config);
    assert_eq!(geom.d_model, 64);
    assert_eq!(geom.n_experts, 8);
    assert_eq!(geom.top_k, 2);
    assert_eq!(geom.nodes, 1);
    assert_eq!(geom.gdn, GdnGeom::from_config(&config));

    let bufs = Layer0Buffers::placeholder(&geom);
    let (prologue, _layers) = kestrel_metal::graph::build_layer0_graph(&geom, &bufs);

    // ---- `CB_A`: embed → GDN layer-0 attention block → router (§6.1).
    let kernels: Vec<&str> = prologue.iter().map(|c| c.kernel.as_str()).collect();
    assert_eq!(
        kernels,
        vec![
            "embed",          // §5.7 embed (tree nodes) — `CB_A`'s first dispatch
            "rmsnorm",        // norm_attn over the embed row
            "dense_gemv",     // wq
            "dense_gemv",     // wk
            "dense_gemv",     // wv
            "dense_gemv",     // w_beta
            "dense_gemv",     // w_alpha
            "sigmoid",        // β (in place)
            "sigmoid",        // α (in place)
            "gdn_recurrence", // §5.4 delta rule over the staged state
            "dense_gemv",     // wo out-projection
            "mtp_block",      // residual: x = embed_out + proj
            "rmsnorm",        // norm_moe over the post-attention hidden
            "dense_gemv",     // layer-0 router over the true input
        ],
        "`CB_A` command chain"
    );
    // §5.1 barriers: every dependent dispatch starts a new segment; the
    // five in-projections (and the two sigmoids) are mutually
    // independent and share one segment.
    let barrier: Vec<bool> = prologue.iter().map(|c| c.barrier_before).collect();
    assert_eq!(
        barrier,
        vec![
            false, // embed: `CB_A` starts without CPU involvement (§6.1)
            true, true, true, true, true, true,  // in-projs depend on the norm…
            true,  // sigmoid β (after the projections)
            false, // sigmoid α independent of β — same segment
            true, true, true, // recurrence → wo → residual
            true, true, // norm_moe → router
        ],
        "`CB_A` §5.1 barrier segments"
    );
    // Embed: data buffers bind at 0, the §5.1 argument buffer at the
    // Frame's embed window (36) — the kernel reads its params there.
    let embed = &prologue[0];
    assert_eq!(
        embed.buffer_offsets,
        vec![0, 0, 0, EmbedParams::FRAME_OFFSET]
    );
    // Static params of the projection GEMVs (rows × d_model).
    let (qk_total, v_total, d) = (geom.qk_total(), geom.v_total(), geom.d_model);
    let expect_mat = |cmd: &kestrel_metal::IndirectCommand, rows: usize, cols: usize| {
        assert_eq!(le_u32(&cmd.params, 0), u32v(rows), "rows");
        assert_eq!(le_u32(&cmd.params, 4), u32v(cols), "cols");
        assert_eq!(cmd.threads, rows, "one thread per output row");
    };
    expect_mat(&prologue[2], qk_total, d);
    expect_mat(&prologue[3], qk_total, d);
    expect_mat(&prologue[4], v_total, d);
    expect_mat(&prologue[5], geom.gdn.v_heads, d);
    expect_mat(&prologue[6], geom.gdn.v_heads, d);
    expect_mat(&prologue[13], geom.n_experts, d);
    // RMSNorm / sigmoid / residual carry VecParams{n}.
    assert_eq!(le_u32(&prologue[1].params, 0), u32v(d));
    assert_eq!(prologue[1].threads, d);
    assert_eq!(le_u32(&prologue[7].params, 0), u32v(geom.gdn.v_heads));
    assert_eq!(le_u32(&prologue[11].params, 0), u32v(d));
    // GdnParams{v_heads, qk_heads, head_dim} on the recurrence.
    let gdn = &prologue[9];
    assert_eq!(le_u32(&gdn.params, 0), u32v(geom.gdn.v_heads));
    assert_eq!(le_u32(&gdn.params, 4), u32v(geom.gdn.qk_heads));
    assert_eq!(le_u32(&gdn.params, 8), u32v(geom.gdn.head_dim));
    assert_eq!(gdn.threads, geom.gdn.v_heads);
}

/// `CB_B`'s §5.3 expert-major block: the sort (data at 0, params window
/// = Frame offset 4, one threadgroup of `n_experts + 1` threads) followed
/// by the per-slot gathered expert compute, the weighted
/// fixed-order `down` reduction, and the residual add.
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_layer0_cb_b_pins_the_expert_major_block() {
    let geom = GraphGeom::from_config(&ModelConfig::for_test());
    let bufs = Layer0Buffers::placeholder(&geom);
    let (_prologue, layers) = kestrel_metal::graph::build_layer0_graph(&geom, &bufs);
    let d = geom.d_model;
    let layer_kernels: Vec<&str> = layers.iter().map(|c| c.kernel.as_str()).collect();
    let mut want = vec!["route_select_sort"];
    for k in 0..geom.top_k {
        let _ = k;
        want.push("moe_gate_up_silu");
    }
    want.push("moe_down");
    want.push("residual_add");
    assert_eq!(layer_kernels, want, "`CB_B` command chain");
    let layer_barrier: Vec<bool> = layers.iter().map(|c| c.barrier_before).collect();
    assert_eq!(
        layer_barrier,
        {
            let mut b = vec![false]; // sort: first command, gated by E (§6.3)
            b.push(true); // gate_up slot 0 after the sort
            b.extend(std::iter::repeat_n(false, geom.top_k - 1)); // slots independent
            b.push(true); // moe_down needs every slot
            b.push(true); // residual after the MoE output
            b
        },
        "`CB_B` §5.1 barrier segments"
    );
    // Sort: data buffers at 0, the argument buffer at the Frame's sort
    // window (4) — the previous all-offsets binding misbound the data
    // buffers on device (regression pin).
    let sort = &layers[0];
    assert_eq!(
        sort.buffer_offsets,
        vec![0, 0, 0, 0, SortParams::FRAME_OFFSET]
    );
    assert_eq!(sort.threads, geom.n_experts + 1, "§5.3 grid 1 × (n+1)");
    assert_eq!(sort.group_threads, geom.n_experts + 1, "one threadgroup");
    // Expert compute: per-slot staging buffers at 0, the shared
    // intermediate at slot k's offset; MoeParams{d, inter, topk}.
    let inter = geom.expert_inter;
    for k in 0..geom.top_k {
        let cmd = &layers[1 + k];
        assert_eq!(cmd.buffer_offsets[3], k * inter * 4, "inter slot {k}");
        assert_eq!(le_u32(&cmd.params, 0), u32v(d));
        assert_eq!(le_u32(&cmd.params, 4), u32v(inter));
        assert_eq!(le_u32(&cmd.params, 8), u32v(geom.top_k));
        assert_eq!(cmd.threads, inter);
    }
    let down = &layers[1 + geom.top_k];
    assert_eq!(le_u32(&down.params, 8), u32v(geom.top_k));
    assert_eq!(down.threads, d);
    assert_eq!(layers[2 + geom.top_k].threads, d, "residual over d_model");
}

/// The same graph over a wider staged window (`nodes = 2`): the sort's
/// selection/rows buffers and the embed grid scale with the window
/// while the ICB structure (§6.6 "encoded once") stays identical.
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_layer0_graph_scales_with_the_staged_window() {
    let mut config = ModelConfig::for_test();
    let geom_w2 = GraphGeom {
        nodes: 2,
        ..GraphGeom::from_config(&config)
    };
    let _ = &mut config;
    let bufs = Layer0Buffers::placeholder(&geom_w2);
    let (prologue, layers) = kestrel_metal::graph::build_layer0_graph(&geom_w2, &bufs);
    assert_eq!(prologue[0].threads, geom_w2.nodes * geom_w2.d_model);
    assert_eq!(layers[0].threads, geom_w2.n_experts + 1);
    // Selection staging: 2 nodes × top_k RouteSel entries.
    assert_eq!(layers[0].buffers.len(), 5, "4 data bindings + arg buffer");
}

/// The layer-0 CPU oracle is the real forward: with a single-layer
/// config, `layer0_forward_cpu` must reproduce `ForwardState::decode_step`'s
/// post-stack hidden and committed GDN state bitwise (same primitives,
/// same order), and the routing trace's normalized weights must be the
/// exact expert weights the oracle consumes.
#[test]
fn row3_layer0_oracle_is_bitwise_the_real_forward() {
    let config = single_layer_config();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
    weights.validate(&config).expect("weights match config");
    let token = 41u32;

    let mut fs = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    let hidden = fs
        .decode_step(&weights, token, Some(&mut trace))
        .expect("decode step");
    let post_state = fs.gdn_state(0).expect("committed state").to_vec();
    let event = trace.events().first().expect("layer-0 trace");
    assert_eq!(event.layer, 0);
    assert_eq!(event.selections.len(), config.top_k);

    let geom = GraphGeom::from_config(&config);
    let pre_state = vec![0.0; geom.gdn.state_elems()];
    let oracle = kestrel_metal::cpu_ref::layer0_forward_cpu(
        &config,
        &weights,
        token,
        &pre_state,
        &event.selections,
    )
    .expect("layer-0 mirror");

    assert_eq!(oracle.post_moe, hidden, "post-stack hidden, bitwise");
    assert_eq!(oracle.post_state, post_state, "committed state, bitwise");
    assert_eq!(
        oracle.embed_row,
        weights
            .embed
            .row(usize::try_from(token).expect("vocab fits"))
    );
}

/// Oracle edges: a QSA layer 0 (no GDN block to mirror) and a token out
/// of vocab are rejected with descriptive errors, not panics.
#[test]
fn row3_layer0_oracle_rejects_bad_inputs() {
    let mut config = ModelConfig::for_test();
    config.qsa_layer_mask = 1; // layer 0 becomes a QSA layer
    config.validate().expect("qsa-layer-0 config");
    let weights = ModelWeights::for_config(&config, 7);
    let pre_state = vec![0.0; GdnGeom::from_config(&config).state_elems()];
    assert!(
        kestrel_metal::cpu_ref::layer0_forward_cpu(&config, &weights, 1, &pre_state, &[]).is_err()
    );
    let config = single_layer_config();
    let weights = ModelWeights::for_config(&config, 7);
    assert!(
        kestrel_metal::cpu_ref::layer0_forward_cpu(
            &config,
            &weights,
            u32::try_from(config.vocab).expect("fits"),
            &pre_state,
            &[]
        )
        .is_err()
    );
}

/// Deterministic all-GDN config with `n_layers` GDN layers and no QSA
/// layers: the stack slice's decode geometry — every layer is the §5.4
/// GDN block, so the real forward's `decode_step` is exactly the stack
/// the GPU graph implements.
fn gdn_only_config(n_layers: usize) -> ModelConfig {
    let mut config = ModelConfig::for_test();
    config.n_layers = n_layers;
    config.n_gdn_layers = n_layers;
    config.n_qsa_layers = 0;
    config.qsa_layer_mask = 0;
    config.validate().expect("gdn-only config");
    config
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

/// The layer-0 command sequence the §5.4 attention chain encodes (the
/// shared shape of every GDN layer block in the stack).
#[cfg(not(target_os = "macos"))]
fn attn_block_kernels(first_layer: bool) -> Vec<&'static str> {
    let mut k = vec![
        "rmsnorm",        // norm_attn over the stream
        "dense_gemv",     // wq
        "dense_gemv",     // wk
        "dense_gemv",     // wv
        "dense_gemv",     // w_beta
        "dense_gemv",     // w_alpha
        "sigmoid",        // β (in place)
        "sigmoid",        // α (in place)
        "gdn_recurrence", // §5.4 delta rule over the staged state
        "dense_gemv",     // wo out-projection
    ];
    k.push(if first_layer {
        "mtp_block"
    } else {
        "residual_add"
    });
    k.extend(["rmsnorm", "dense_gemv"]); // norm_moe → router
    k
}

/// The §5.3 expert-major block command sequence.
#[cfg(not(target_os = "macos"))]
fn expert_block_kernels(top_k: usize) -> Vec<&'static str> {
    let mut k = vec!["route_select_sort"];
    k.extend(std::iter::repeat_n("moe_gate_up_silu", top_k));
    k.extend(["moe_down", "residual_add"]);
    k
}

/// The §6 decode-stack split over a 2-layer GDN config: `CB_A` carries
/// the embed plus the **full** layer-0 and layer-1 blocks (§6 diagram
/// "embed · L0–L1") and `CB_B` the head (final `RMSNorm` + `lm_head`,
/// §5.6) — the layers 2..N + head list is empty because the fixture has
/// no layers past the `CB_A` boundary. Every stage chains through the one
/// residual stream `x`; layer 1's attention consumes layer 0's post-MoE
/// stream (the barrier segments order the chain, §5.1).
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_stack_graph_pins_the_day9_split() {
    let config = gdn_only_config(2);
    let geom = StackGeom::from_config(&config).expect("stack geometry");
    assert_eq!(geom.n_layers, 2);
    assert_eq!(
        geom.cb_a_layers(),
        2,
        "§6: `CB_A` carries embed + layers 0–1"
    );
    let bufs = StackBuffers::placeholder(&geom);
    let (prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);

    // ---- `CB_A`: embed + layer-0 block + layer-1 block (§6.1).
    let top_k = geom.graph.top_k;
    let mut want = vec!["embed"];
    want.extend(attn_block_kernels(true));
    want.extend(expert_block_kernels(top_k));
    want.extend(attn_block_kernels(false));
    want.extend(expert_block_kernels(top_k));
    let kernels: Vec<&str> = prologue.iter().map(|c| c.kernel.as_str()).collect();
    assert_eq!(kernels, want, "`CB_A` command chain (embed + L0 + L1)");

    // ---- `CB_B`: the §6.3 engram_fuse prologue + final RMSNorm + lm_head
    // (§5.6 head; layers 2..N empty).
    let head_kernels: Vec<&str> = layers.iter().map(|c| c.kernel.as_str()).collect();
    assert_eq!(
        head_kernels,
        vec![
            "engram_fuse",
            "rmsnorm",
            "lm_head_full",
            "lm_head_masked",
            "sample_mask",
            "sample_argmax_part",
            "sample_argmax_final"
        ],
        "`CB_B` chain (engram prologue + head)"
    );

    // §5.1 barriers: the embed starts `CB_A`; each dependent dispatch
    // starts a new segment; the five in-projections and the two
    // sigmoids keep the layer-0 segments; the sort lands after the
    // router projection; the head's norm and GEMV chain.
    let barrier: Vec<bool> = prologue.iter().map(|c| c.barrier_before).collect();
    let attn_barrier = [
        true, true, true, true, true, true, true, false, true, true, true, true, true,
    ];
    let expert_barrier = {
        let mut b = vec![true, true];
        b.extend(std::iter::repeat_n(false, top_k - 1));
        b.extend([true, true]);
        b
    };
    let mut want_barrier = vec![false];
    for _ in 0..2 {
        want_barrier.extend(attn_barrier);
        want_barrier.extend(expert_barrier.clone());
    }
    assert_eq!(barrier, want_barrier, "`CB_A` §5.1 barrier segments");
    // Segments: engram prologue, the head norm, the mutually exclusive
    // head pair (one segment — exactly one arm writes the logits), then
    // the fused sampler and the argmax pair, each behind its barrier.
    assert_eq!(
        layers.iter().map(|c| c.barrier_before).collect::<Vec<_>>(),
        vec![true, true, false, false, true, true, true],
        "`CB_B` barriers (engram prologue + head tail)"
    );

    // Argument-buffer windows: the embed binds the Frame's embed window
    // (36); every per-layer sort binds the sort window (4).
    assert_eq!(
        prologue[0].buffer_offsets,
        vec![0, 0, 0, EmbedParams::FRAME_OFFSET]
    );
    let sort_idx = 1 + attn_block_kernels(true).len();
    assert_eq!(
        prologue[sort_idx].buffer_offsets,
        vec![0, 0, 0, 0, SortParams::FRAME_OFFSET],
        "layer-0 sort window"
    );
    let l1_sort_idx = 1 + 2 * (attn_block_kernels(true).len() + expert_block_kernels(top_k).len())
        - expert_block_kernels(top_k).len();
    assert_eq!(
        prologue[l1_sort_idx].buffer_offsets,
        vec![0, 0, 0, 0, SortParams::FRAME_OFFSET],
        "layer-1 sort window"
    );

    // Static per-model params: the head pair's GEMV is vocab rows over
    // d_model into the logits buffer; the final norm carries
    // VecParams{d_model}; the engram prologue opens `CB_B` with
    // EngramParams{d, rounds, rows}.
    let d = geom.graph.d_model;
    let head_gemv = &layers[2]; // lm_head_full (the unarmed arm)
    assert_eq!(
        le_u32(&head_gemv.params, 0),
        u32v(config.vocab),
        "lm_head rows"
    );
    assert_eq!(le_u32(&head_gemv.params, 4), u32v(d), "lm_head cols");
    assert_eq!(head_gemv.threads, config.vocab, "one thread per logits row");
    assert_eq!(le_u32(&layers[1].params, 0), u32v(d), "rmsnorm width");
    assert_eq!(le_u32(&layers[0].params, 0), u32v(d), "engram d");
    assert_eq!(
        le_u32(&layers[0].params, 4),
        u32v(config.engram_r),
        "engram rounds"
    );
    assert_eq!(
        le_u32(&layers[0].params, 8),
        u32v(config.engram_r),
        "engram staged rows"
    );
    // The recurrence of layer 1 stages through its own state buffer
    // (per-layer GDN state, §5.4): same GdnParams geometry as layer 0.
    let l1_attn_start = 1 + attn_block_kernels(true).len() + expert_block_kernels(top_k).len();
    let l1_rec = &prologue[l1_attn_start + 8];
    assert_eq!(l1_rec.kernel, "gdn_recurrence");
    assert_eq!(le_u32(&l1_rec.params, 0), u32v(geom.graph.gdn.v_heads));
}

/// The §6 split beyond the fixture: a 4-layer GDN config moves layers
/// 2..N into `CB_B` (§6 diagram "L2…L39 · head"), each as a full block
/// chained through the stream, with the head closing `CB_B`.
#[cfg(not(target_os = "macos"))]
#[test]
fn row3_stack_graph_splits_layers_two_plus_into_cb_b() {
    let config = gdn_only_config(4);
    let geom = StackGeom::from_config(&config).expect("stack geometry");
    assert_eq!(geom.cb_a_layers(), 2, "§6: `CB_A` boundary after layer 1");
    let bufs = StackBuffers::placeholder(&geom);
    let (prologue, layers) = kestrel_metal::graph::build_decode_stack_graph(&geom, &bufs);
    let top_k = geom.graph.top_k;

    let mut want = vec!["embed"];
    for first in [true, false] {
        want.extend(attn_block_kernels(first));
        want.extend(expert_block_kernels(top_k));
    }
    let kernels: Vec<&str> = prologue.iter().map(|c| c.kernel.as_str()).collect();
    assert_eq!(kernels, want, "`CB_A` = embed + layers 0–1");

    let mut want_b: Vec<&str> = vec!["engram_fuse"];
    for _ in 0..2 {
        want_b.extend(attn_block_kernels(false));
        want_b.extend(expert_block_kernels(top_k));
    }
    want_b.extend(head_tail_kernels());
    let kernels_b: Vec<&str> = layers.iter().map(|c| c.kernel.as_str()).collect();
    assert_eq!(
        kernels_b, want_b,
        "`CB_B` = engram prologue + layers 2–3 + head"
    );

    // The `CB_B` layer blocks chain behind the E wait (§6.3): the first
    // command of `CB_B` depends on `CB_A`'s stream (new segment).
    assert!(layers.first().is_some_and(|c| c.barrier_before));
}

/// The stack CPU oracle is the real forward: for a GDN-only config,
/// `decode_stack_cpu` must reproduce the full decode — per-layer
/// committed GDN state, post-stack hidden, and the head logits —
/// bitwise across two consecutive tokens (the second stages non-zero
/// pre-states and per-layer routing selections).
#[test]
fn row3_stack_oracle_is_bitwise_the_real_forward() {
    let config = gdn_only_config(2);
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
    weights.validate(&config).expect("weights match config");
    let geom = GdnGeom::from_config(&config);
    let mut fs = ForwardState::new(&config);
    let mut pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
        .map(|_| vec![0.0f32; geom.state_elems()])
        .collect();
    for token in [41u32, 97] {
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
            &no_qsa_kv(),
            None,
        )
        .expect("stack mirror");
        assert_eq!(
            oracle.logits, want_logits,
            "head logits bitwise (token {token})"
        );
        for (l, oracle_layer) in oracle.layers.iter().take(config.n_gdn_layers).enumerate() {
            let kestrel_metal::cpu_ref::StackLayerMirror::Gdn(gdn) = oracle_layer else {
                panic!("GDN-only stack must mirror GDN layers");
            };
            assert_eq!(
                gdn.post_state,
                fs.gdn_state(l).expect("committed state"),
                "layer-{l} committed state bitwise (token {token})"
            );
        }
        assert_eq!(
            oracle.layers.last().expect("stack layers").post_moe(),
            &hidden,
            "post-stack hidden bitwise (token {token})"
        );
        pre_states = (0..config.n_gdn_layers)
            .map(|l| fs.gdn_state(l).expect("state").to_vec())
            .collect();
    }
}

/// Oracle edges: a QSA-bearing config (layers 1..N incl. QSA is the
/// next slice), wrong state/selection counts, and a token out of vocab
/// are rejected with descriptive errors, not panics.
#[test]
fn row3_stack_oracle_rejects_bad_inputs() {
    let config = gdn_only_config(2);
    let weights = ModelWeights::for_config(&config, 7);
    let geom = GdnGeom::from_config(&config);
    let zero = vec![0.0f32; geom.state_elems()];
    // Wrong per-layer state count (one slice for a two-layer stack).
    let sels_empty: Vec<Vec<(u32, f32)>> = vec![Vec::new(); config.n_layers];
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &config,
            &weights,
            1,
            std::slice::from_ref(&zero),
            &sels_empty,
            &no_qsa_kv(),
            None,
        )
        .is_err()
    );
    // Wrong per-layer selection count (one set for a two-layer stack).
    let states = vec![zero.clone(), zero.clone()];
    let sels_one = vec![vec![(0u32, 1.0f32)]];
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &config,
            &weights,
            1,
            &states,
            &sels_one,
            &no_qsa_kv(),
            None,
        )
        .is_err()
    );
    // A hybrid stack without a KV view for its QSA layer is refused.
    let hybrid = ModelConfig::for_test();
    hybrid.validate().expect("for_test config");
    let hybrid_weights = ModelWeights::for_config(&hybrid, 7);
    let hybrid_states: Vec<Vec<f32>> = (0..hybrid.n_gdn_layers)
        .map(|_| vec![0.0f32; GdnGeom::from_config(&hybrid).state_elems()])
        .collect();
    let hybrid_sels: Vec<Vec<(u32, f32)>> = vec![Vec::new(); hybrid.n_layers];
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &hybrid,
            &hybrid_weights,
            1,
            &hybrid_states,
            &hybrid_sels,
            &no_qsa_kv(),
            None,
        )
        .is_err(),
        "a hybrid stack needs one KV view per QSA layer"
    );
    // An empty selection list per layer is valid: the expert block
    // contributes exactly zero (the staged u32::MAX padding, §6).
    let sels_empty: Vec<Vec<(u32, f32)>> = vec![Vec::new(); config.n_layers];
    let zero_moe = kestrel_metal::cpu_ref::decode_stack_cpu(
        &config,
        &weights,
        1,
        &states,
        &sels_empty,
        &no_qsa_kv(),
        None,
    )
    .expect("empty selections are a zero-MoE layer");
    assert!(
        zero_moe
            .layers
            .iter()
            .all(|l| l.moe_out().iter().all(|&m| m == 0.0))
    );
    // Token out of vocab.
    let sels = vec![vec![(0u32, 1.0f32)]; config.n_layers];
    assert!(
        kestrel_metal::cpu_ref::decode_stack_cpu(
            &config,
            &weights,
            u32::try_from(config.vocab).expect("vocab fits"),
            &states,
            &sels,
            &no_qsa_kv(),
            None,
        )
        .is_err()
    );
}

/// No QSA layers in a GDN-only stack: the mirror takes an empty KV
/// view set.
fn no_qsa_kv() -> kestrel_metal::cpu_ref::DecodeKv {
    kestrel_metal::cpu_ref::DecodeKv { layers: Vec::new() }
}

/// §6 decode-stack graph on real hardware (macOS + device): the
/// daemon-shaped loop encodes the full GDN stack + head into the static
/// ICBs once, then per committed token stages the window (token id, the
/// real forward's per-layer routing selections, the per-layer pre-step
/// GDN states, the gathered expert weights), signals `E` (§6.2), and
/// submits `CB_A`/`CB_B`. Every stage output must match
/// [`kestrel_metal::cpu_ref::decode_stack_cpu`] — bitwise the real
/// forward — across two consecutive iterations. Skips gracefully
/// without a device; CI's macos job executes it on Apple Silicon.
#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use kestrel_core::forward::AttnWeights;
    use kestrel_metal::MetalRuntime;
    use kestrel_metal::graph::{
        StackGeom, alloc_stack_buffers, build_decode_stack_graph, build_layer0_graph, layer0_sizes,
        stage_stack_iteration, verify_stack_outputs,
    };
    use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams, TwoCbLoop};

    fn runtime_or_skip() -> Option<MetalRuntime> {
        match MetalRuntime::new() {
            Ok(rt) => Some(rt),
            Err(e) => {
                eprintln!("skipping GPU test (no device): {e}");
                None
            }
        }
    }

    fn to_f32(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    struct Loop {
        two_cb: TwoCbLoop,
        signal: kestrel_metal::two_cb::EventSignal,
        bufs: kestrel_metal::graph::Layer0Buffers,
        geom: GraphGeom,
        next_value: u64,
    }

    /// Build the daemon-shaped layer-0 loop over the real test-model
    /// weights (same allocation + construction as the daemon's
    /// `build_gpu_loop`, minus the daemon).
    fn build(rt: &MetalRuntime, config: &ModelConfig, weights: &ModelWeights) -> Loop {
        let geom = GraphGeom::from_config(config);
        let lw = weights.layers.first().expect("layer 0");
        let gw = match &lw.attn {
            AttnWeights::Gdn(g) => g,
            AttnWeights::Qsa(_) => panic!("layer 0 must be a GDN layer"),
        };
        let s = layer0_sizes(&geom);
        let z = |n: usize| rt.buffer_zeroed(n).expect("zeroed buffer");
        let bufs = kestrel_metal::graph::Layer0Buffers {
            arg: z(s.arg),
            token: z(s.token),
            embed_table: rt
                .buffer_from_bytes(&to_f32(&weights.embed.data))
                .expect("embed"),
            embed_out: z(s.embed_out),
            x: z(s.x),
            normed: z(s.normed),
            wq: rt.buffer_from_bytes(&to_f32(&gw.wq.data)).expect("wq"),
            wk: rt.buffer_from_bytes(&to_f32(&gw.wk.data)).expect("wk"),
            wv: rt.buffer_from_bytes(&to_f32(&gw.wv.data)).expect("wv"),
            w_beta: rt
                .buffer_from_bytes(&to_f32(&gw.w_beta.data))
                .expect("w_beta"),
            w_alpha: rt
                .buffer_from_bytes(&to_f32(&gw.w_alpha.data))
                .expect("w_alpha"),
            wo: rt.buffer_from_bytes(&to_f32(&gw.wo.data)).expect("wo"),
            norm_attn: rt
                .buffer_from_bytes(&to_f32(&lw.norm_attn))
                .expect("norm_attn"),
            norm_moe: rt
                .buffer_from_bytes(&to_f32(&lw.norm_moe))
                .expect("norm_moe"),
            router_w: rt
                .buffer_from_bytes(&to_f32(&lw.moe.router.data))
                .expect("router"),
            q: z(s.q),
            k: z(s.k),
            v: z(s.v),
            beta: z(s.beta),
            alpha: z(s.alpha),
            state: z(s.state),
            gdn_out: z(s.gdn_out),
            proj: z(s.proj),
            router_logits: z(s.router_logits),
            sel: z(s.sel),
            rows: z(s.rows),
            counts: z(s.counts),
            summary: z(s.summary),
            inter: z(s.inter),
            gate_stage: (0..geom.top_k)
                .map(|_| z(s.gate_up_slot))
                .collect::<Vec<_>>(),
            up_stage: (0..geom.top_k)
                .map(|_| z(s.gate_up_slot))
                .collect::<Vec<_>>(),
            down_stage: z(s.down_stage),
            moe_weights: z(s.moe_weights),
            moe_out: z(s.moe_out),
        };
        let (prologue, layers) = build_layer0_graph(&geom, &bufs);
        let (two_cb, signal) =
            TwoCbLoop::new(rt, &prologue, &layers, &bufs.arg).expect("two-cb loop");
        Loop {
            two_cb,
            signal,
            bufs,
            geom,
            next_value: 1,
        }
    }

    /// Stage one committed token the way the daemon does: token id, the
    /// forward's real layer-0 selections (`u32::MAX` padding for surplus
    /// slots), the pre-step state, the gathered expert weights — then
    /// signal `E` (§6.2) and submit.
    fn stage_and_run(
        loop_: &mut Loop,
        rt: &MetalRuntime,
        weights: &ModelWeights,
        token: u32,
        pre_state: &[f32],
        selections: &[(u32, f32)],
    ) {
        let geom = &loop_.geom;
        rt.write_buffer_bytes(&loop_.bufs.token, &token.to_le_bytes());
        let mut sel_bytes = Vec::with_capacity(geom.top_k * 12);
        for k in 0..geom.top_k {
            if let Some(&(expert, weight)) = selections.get(k) {
                sel_bytes.extend_from_slice(&expert.to_le_bytes());
                sel_bytes.extend_from_slice(&0u32.to_le_bytes());
                sel_bytes.extend_from_slice(&weight.to_le_bytes());
            } else {
                sel_bytes.extend_from_slice(&u32::MAX.to_le_bytes());
                sel_bytes.extend_from_slice(&0u32.to_le_bytes());
                sel_bytes.extend_from_slice(&0.0f32.to_le_bytes());
            }
        }
        rt.write_buffer_bytes(&loop_.bufs.sel, &sel_bytes);
        rt.write_buffer_bytes(&loop_.bufs.state, &to_f32(pre_state));
        let moe = &weights.layers[0].moe;
        let mut down_bytes = vec![0u8; geom.top_k * geom.d_model * geom.expert_inter * 4];
        let mut weight_bytes = Vec::with_capacity(geom.top_k * 4);
        for k in 0..geom.top_k {
            match selections.get(k).and_then(|&(expert, weight)| {
                usize::try_from(expert)
                    .ok()
                    .filter(|&e| e < geom.n_experts)
                    .map(|e| (e, weight))
            }) {
                Some((e, weight)) => {
                    rt.write_buffer_bytes(&loop_.bufs.gate_stage[k], &to_f32(&moe.gate[e].data));
                    rt.write_buffer_bytes(&loop_.bufs.up_stage[k], &to_f32(&moe.up[e].data));
                    let off = k * geom.d_model * geom.expert_inter * 4;
                    down_bytes[off..off + geom.d_model * geom.expert_inter * 4]
                        .copy_from_slice(&to_f32(&moe.down[e].data));
                    weight_bytes.extend_from_slice(&weight.to_le_bytes());
                }
                None => weight_bytes.extend_from_slice(&0.0f32.to_le_bytes()),
            }
        }
        rt.write_buffer_bytes(&loop_.bufs.down_stage, &down_bytes);
        rt.write_buffer_bytes(&loop_.bufs.moe_weights, &weight_bytes);
        let params = SortParams {
            w: geom.nodes as u32,
            topk: geom.top_k as u32,
            n_experts: geom.n_experts as u32,
            shared: u32::MAX,
        };
        let embed = EmbedParams {
            n_nodes: geom.nodes as u32,
            vocab: geom.vocab as u32,
            d_model: geom.d_model as u32,
        };
        let value = loop_.next_value;
        let frame =
            IterationFrame::from_params((value - 1) as u32, 0, &params, geom.top_k, value, &embed);
        loop_.two_cb.write_frame(&frame).expect("frame");
        loop_.signal.signal(value);
        loop_.two_cb.submit_iteration(value).expect("submit");
        assert!(
            loop_.two_cb.wait_iteration(value, 5_000),
            "layer-0 iteration {value} must complete"
        );
        loop_.next_value += 1;
    }

    #[test]
    fn row3_layer0_graph_matches_the_real_forward_on_device() {
        let Some(rt) = runtime_or_skip() else {
            return;
        };
        let config = ModelConfig::for_test();
        let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
        weights.validate(&config).expect("weights match config");
        let geom = GraphGeom::from_config(&config);
        let mut loop_ = build(&rt, &config, &weights);
        assert_eq!(loop_.two_cb.prologue_len(), 14, "`CB_A` command count");
        assert_eq!(
            loop_.two_cb.layers_len(),
            3 + geom.top_k,
            "`CB_B` command count"
        );

        // Two committed tokens through the real forward; the GPU graph
        // mirrors each one and every stage is verified (fail-open).
        let mut fs = ForwardState::new(&config);
        let mut trace = RoutingTraceRecorder::new();
        let mut pre_state = vec![0.0f32; geom.gdn.state_elems()];
        for token in [41u32, 97] {
            let _ = fs
                .decode_step(&weights, token, Some(&mut trace))
                .expect("decode step");
            let selections = trace
                .events()
                .iter()
                .rev()
                .find(|ev| ev.layer == 0)
                .expect("layer-0 trace")
                .selections
                .clone();
            stage_and_run(&mut loop_, &rt, &weights, token, &pre_state, &selections);
            let unique = kestrel_metal::graph::verify_layer0_outputs(
                &rt,
                &loop_.bufs,
                &config,
                &weights,
                token,
                &pre_state,
                &selections,
            )
            .expect("every layer-0 stage matches the CPU oracle");
            assert!(
                usize::try_from(unique).expect("U fits") <= geom.n_experts,
                "verified unique-expert union U in range"
            );
            // The next iteration stages the state this token committed
            // (§8.3 committed state through the previous token).
            pre_state = fs.gdn_state(0).expect("committed state").to_vec();
        }
        // The committed tokens themselves stay forward-exact (Axiom 5):
        // the daemon's CPU path produced them; the GPU mirrored the
        // layer-0 block verifiably.
    }

    /// §6 decode-stack graph on real hardware: the daemon-shaped loop
    /// encodes the full GDN stack + head (`CB_A` = embed + layers 0–1
    /// full blocks, `CB_B` = head) into the static ICBs once, then per
    /// committed token stages the window through
    /// [`stage_stack_iteration`] (token id, per-layer routing
    /// selections, per-layer pre-step GDN states, gathered expert
    /// weights), signals `E`, and submits `CB_A`/`CB_B`. Every stage
    /// output must match [`verify_stack_outputs`]' CPU oracle — bitwise
    /// the real forward — across two consecutive iterations (the second
    /// stages the first iteration's committed per-layer states).
    #[test]
    fn row3_stack_graph_matches_the_real_forward_on_device() {
        let Some(rt) = runtime_or_skip() else {
            return;
        };
        let config = gdn_only_config(2);
        let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
        weights.validate(&config).expect("weights match config");
        let geom = StackGeom::from_config(&config).expect("stack geometry");
        let bufs = alloc_stack_buffers(&rt, &geom, &weights).expect("stack buffers");
        let (prologue, layers) = build_decode_stack_graph(&geom, &bufs);
        let (two_cb, signal) =
            TwoCbLoop::new(&rt, &prologue, &layers, &bufs.arg).expect("two-cb loop");
        let top_k = geom.graph.top_k;
        assert_eq!(
            two_cb.prologue_len(),
            1 + 2 * (13 + 3 + top_k),
            "`CB_A` command count (embed + two full layer blocks)"
        );
        assert_eq!(
            two_cb.layers_len(),
            3,
            "`CB_B` command count (engram prologue + head)"
        );

        let mut fs = ForwardState::new(&config);
        let mut pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
            .map(|_| vec![0.0f32; geom.graph.gdn.state_elems()])
            .collect();
        for (value, token) in (1u64..).zip([41u32, 97]) {
            let mut trace = RoutingTraceRecorder::new();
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
                &no_qsa_kv(),
                None,
                None,
            )
            .expect("decode-window staging");
            let params = SortParams {
                w: geom.graph.nodes as u32,
                topk: top_k as u32,
                n_experts: geom.graph.n_experts as u32,
                shared: u32::MAX,
            };
            let embed = EmbedParams {
                n_nodes: geom.graph.nodes as u32,
                vocab: geom.graph.vocab as u32,
                d_model: geom.graph.d_model as u32,
            };
            let frame =
                IterationFrame::from_params((value - 1) as u32, 0, &params, top_k, value, &embed);
            two_cb.write_frame(&frame).expect("frame");
            signal.signal(value);
            two_cb.submit_iteration(value).expect("submit");
            assert!(
                two_cb.wait_iteration(value, 5_000),
                "stack iteration {value} must complete"
            );
            let uniques = verify_stack_outputs(
                &rt,
                &bufs,
                &config,
                &weights,
                token,
                &pre_states,
                &selections,
                &no_qsa_kv(),
                None,
                None,
            )
            .expect("every decode-stack stage matches the CPU oracle");
            assert_eq!(uniques.len(), config.n_layers, "per-layer U");
            for u in &uniques {
                assert!(
                    usize::try_from(*u).unwrap_or(usize::MAX) <= geom.graph.n_experts,
                    "verified unique-expert union U in range"
                );
            }
            // The next iteration stages the states this token committed
            // (§8.3 committed state through the previous token).
            pre_states = (0..config.n_gdn_layers)
                .map(|l| fs.gdn_state(l).expect("committed state").to_vec())
                .collect();
        }
        // The committed tokens themselves stay forward-exact (Axiom 5):
        // the daemon's CPU path produced them; the GPU mirrored the
        // full GDN stack + head verifiably.
    }
}

/// §6.3 engram prologue: the oracle applies the `CB_B` `engram_fuse` add
/// at the `CB_A`/`CB_B` boundary — the staged rows gate into the stream
/// before layer 2, the `CB_A` layers stay bitwise identical, and the head
/// sees the fused stream (the same fixed-order arithmetic the kernel
/// runs).
#[test]
fn row3_stack_oracle_fuses_the_engram_rows_at_the_cb_boundary() {
    let config = gdn_only_config(4);
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6c);
    weights.validate(&config).expect("weights match config");
    let mut fs = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    fs.decode_step(&weights, 41, Some(&mut trace))
        .expect("decode step");
    let sels: Vec<Vec<(u32, f32)>> = trace
        .events()
        .iter()
        .map(|ev| ev.selections.clone())
        .collect();
    let kv = kestrel_metal::cpu_ref::DecodeKv { layers: Vec::new() };
    let pre_states: Vec<Vec<f32>> = (0..config.n_gdn_layers)
        .map(|_| vec![0.0f32; GdnGeom::from_config(&config).state_elems()])
        .collect();

    // The staged gather: R rows of d_model (the gather's §6.2 output),
    // slot indices and unit gains.
    let d = config.d_model;
    let r = config.engram_r;
    let table: Vec<f32> = (0..r * d).map(|i| ((i % 17) as f32 - 8.0) / 4.0).collect();
    let hashes: Vec<u32> = (0..r as u32).collect();
    let scales: Vec<f32> = vec![0.5; r];
    let engram = kestrel_metal::cpu_ref::StackEngram {
        table: table.clone(),
        hashes: hashes.clone(),
        scales: scales.clone(),
    };

    let plain = kestrel_metal::cpu_ref::decode_stack_cpu(
        &config,
        &weights,
        41,
        &pre_states,
        &sels,
        &kv,
        None,
    )
    .expect("unfused oracle");
    let fused = kestrel_metal::cpu_ref::decode_stack_cpu(
        &config,
        &weights,
        41,
        &pre_states,
        &sels,
        &kv,
        Some(&engram),
    )
    .expect("fused oracle");

    // `CB_A` layers (0..boundary) are untouched by the `CB_B` prologue.
    let boundary = kestrel_metal::graph::stack_cb_a_boundary(config.n_layers);
    for l in 0..boundary {
        assert_eq!(plain.layers[l], fused.layers[l], "layer {l} pre-boundary");
    }
    // The fused stream is exactly engram_fuse_cpu at the boundary.
    let mut expect_x = plain.layers[boundary - 1].post_moe().clone();
    kestrel_metal::cpu_ref::engram_fuse_cpu(&table, r, d, &hashes, &scales, &mut expect_x);
    assert_eq!(
        fused.engram_fused.as_ref().expect("fused stream recorded"),
        &expect_x,
        "`CB_B` prologue fuse is bitwise engram_fuse_cpu"
    );
    // Layers at/after the boundary and the head consume the fused stream.
    assert_ne!(plain.layers[boundary], fused.layers[boundary]);
    assert_ne!(plain.logits, fused.logits, "head sees the fused stream");
}
