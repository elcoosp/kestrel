//! The §6/§5.7 layer-0 decode graph of the two-CB iteration lifecycle
//! (§12 Days 9–12 remaining slice: "the rest of the GPU model-graph
//! decode … inside the ICBs", layer-0 vertical slice).
//!
//! [`build_layer0_graph`] turns the model geometry plus the staged
//! buffers into the two static command lists the §6 loop encodes once:
//!
//! - **`CB_A`** (§6.1, no CPU wait): the §5.7 `embed` of the window's
//!   tokens → `RMSNorm` over the `norm_attn` gains → the five fused GDN in-projections
//!   (q/k/v/β/α, §5.4) → sigmoid β/α → [`gdn_recurrence`] over the
//!   staged pre-step state → out-projection → residual add →
//!   `RMSNorm` over the `norm_moe` gains → the layer-0 router projection over the true
//!   post-attention input.
//! - **`CB_B`** (§6.3, gated by `E`): the §5.3 expert-major
//!   `route_select_sort` over the staged routing selections → the
//!   selected experts' `moe_gate_up_silu` (per slot, into the shared
//!   intermediate) → `moe_down` (weighted, fixed expert order) →
//!   residual add into the residual stream.
//!
//! Independent dispatchs share one ICB segment (concurrent dispatch);
//! dependent dispatchs start a new segment (`IndirectCommand::
//! barrier_before`, the §5.1 barrier / R5 fallback). Per-model geometry
//! is baked into static params buffers; per-iteration state flows only
//! through the argument-buffer Frame windows (embed: offset 36, sort:
//! offset 4) and the staged buffers — the ICBs are never re-encoded
//! (§5.1, §6.6).
//!
//! The builder is pure over the buffer handles, so the structure tests
//! run on every host against the exact command lists the macOS daemon
//! encodes. Off macOS [`Layer0Buffers::placeholder`] provides the
//! handle bag; on device the daemon allocates real buffers of the same
//! [`layer0_sizes`] geometry.
//!
//! [`gdn_recurrence`]: crate::cpu_ref::gdn_recurrence_cpu

use crate::device::IndirectCommand;
use crate::two_cb::{EmbedParams, SortParams};
use kestrel_core::GdnGeom;

/// Layer-0 decode-graph geometry (static per model; the window width
/// `nodes` is the staged decode-window size, §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphGeom {
    /// Residual-stream width.
    pub d_model: usize,
    /// Embedding rows (bounds predicate of the embed dispatch).
    pub vocab: usize,
    /// Routed experts (`route_select_sort` slots).
    pub n_experts: usize,
    /// Routed experts per node (the sort's `topk`).
    pub top_k: usize,
    /// Expert FFN intermediate width.
    pub expert_inter: usize,
    /// Active tree nodes staged per iteration (§7.3 window; 1 while the
    /// daemon commits one token per iteration).
    pub nodes: usize,
    /// GDN layer geometry (§5.4).
    pub gdn: GdnGeom,
}

impl GraphGeom {
    /// Geometry of `config` with the one-node decode window the daemon
    /// stages today.
    #[must_use]
    pub fn from_config(config: &kestrel_core::ModelConfig) -> Self {
        Self {
            d_model: config.d_model,
            vocab: config.vocab,
            n_experts: config.n_experts,
            top_k: config.top_k,
            expert_inter: config.expert_inter,
            nodes: 1,
            gdn: GdnGeom::from_config(config),
        }
    }

    /// Fused q/k projection width (`qk_heads × head_dim`).
    #[must_use]
    pub fn qk_total(&self) -> usize {
        self.gdn.qk_heads * self.gdn.head_dim
    }

    /// Value width (`v_heads × head_dim`).
    #[must_use]
    pub fn v_total(&self) -> usize {
        self.gdn.v_heads * self.gdn.head_dim
    }
}

/// Byte sizes of the layer-0 buffers the daemon allocates and the
/// placeholder fills off-macOS (one entry per [`Layer0Buffers`] field;
/// the per-slot staging lists hold `top_k` buffers of their slot size).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layer0Sizes {
    /// §5.1 argument buffer (the Frame windows live here).
    pub arg: usize,
    /// Staged committed-token ids (one per node).
    pub token: usize,
    /// Embedding table (`vocab × d_model` f32).
    pub embed_table: usize,
    /// The embed dispatch's output (`nodes × d_model`), kept pristine —
    /// the residual stream `x` is a separate buffer.
    pub embed_out: usize,
    /// Residual stream (`nodes × d_model`).
    pub x: usize,
    /// Shared `RMSNorm` scratch (the `norm_attn` and `norm_moe`
    /// outputs sequence through it, §5.1 segment ordering).
    pub normed: usize,
    /// q/k projections (`nodes × qk_total`).
    pub q: usize,
    /// k projection (`nodes × qk_total`).
    pub k: usize,
    /// v projection (`nodes × v_total`).
    pub v: usize,
    /// β/α per v-head.
    pub beta: usize,
    /// α per v-head.
    pub alpha: usize,
    /// GDN state (`v_heads × head_dim²`, staged pre-step, updated
    /// in place by the recurrence).
    pub state: usize,
    /// Recurrence output (`nodes × v_total`).
    pub gdn_out: usize,
    /// Out-projection output (`nodes × d_model`).
    pub proj: usize,
    /// Layer-0 router weights (`n_experts × d_model` f32).
    pub router_w: usize,
    /// Router logits (`n_experts` f32).
    pub router_logits: usize,
    /// Staged selections (`nodes × top_k` `RouteSel`).
    pub sel: usize,
    /// Expert-major sort rows (`(n_experts + 1) × nodes` members).
    pub rows: usize,
    /// Per-expert member counts.
    pub counts: usize,
    /// In-kernel unique-expert union `U` (§7.1).
    pub summary: usize,
    /// Shared `MoE` intermediate (`nodes × top_k × expert_inter`).
    pub inter: usize,
    /// One gathered gate/up matrix per slot (`expert_inter × d_model`).
    pub gate_up_slot: usize,
    /// Gathered down matrices (`top_k × d_model × expert_inter`).
    pub down_stage: usize,
    /// Gathered router weights (`top_k` f32).
    pub moe_weights: usize,
    /// `MoE` output (`nodes × d_model`).
    pub moe_out: usize,
    /// Layer-0 GDN weight matrices (`wq`/`wk` `qk_total × d_model`).
    pub wq_wk: usize,
    /// `wv` (`v_total × d_model`).
    pub wv: usize,
    /// `w_beta`/`w_alpha` (`v_heads × d_model`).
    pub w_beta: usize,
    /// `wo` (`d_model × v_total`).
    pub wo: usize,
    /// Norm gains (`d_model` f32).
    pub norm: usize,
}

impl Layer0Sizes {
    /// Per-slot staging buffer size (gate/up matrices, f32 bytes).
    #[must_use]
    pub fn slot(&self) -> usize {
        self.gate_up_slot
    }
}

/// Byte size of every layer-0 buffer for `geom` (4 bytes per f32).
#[must_use]
pub fn layer0_sizes(geom: &GraphGeom) -> Layer0Sizes {
    let n = geom.nodes;
    let f = |elems: usize| elems * 4;
    Layer0Sizes {
        arg: 64,
        token: f(n),
        embed_table: f(geom.vocab * geom.d_model),
        embed_out: f(n * geom.d_model),
        x: f(n * geom.d_model),
        normed: f(n * geom.d_model),
        q: f(n * geom.qk_total()),
        k: f(n * geom.qk_total()),
        v: f(n * geom.v_total()),
        beta: f(n * geom.gdn.v_heads),
        alpha: f(n * geom.gdn.v_heads),
        state: f(geom.gdn.state_elems()),
        gdn_out: f(n * geom.v_total()),
        proj: f(n * geom.d_model),
        router_w: f(geom.n_experts * geom.d_model),
        router_logits: f(geom.n_experts),
        sel: n * geom.top_k * core::mem::size_of::<crate::RouteSel>(),
        rows: (geom.n_experts + 1) * n * core::mem::size_of::<crate::RouteMember>(),
        counts: (geom.n_experts + 1) * 4,
        summary: 4,
        inter: f(n * geom.top_k * geom.expert_inter),
        gate_up_slot: f(geom.expert_inter * geom.d_model),
        down_stage: f(geom.top_k * geom.d_model * geom.expert_inter),
        moe_weights: f(geom.top_k),
        moe_out: f(n * geom.d_model),
        wq_wk: f(geom.qk_total() * geom.d_model),
        wv: f(geom.v_total() * geom.d_model),
        w_beta: f(geom.gdn.v_heads * geom.d_model),
        wo: f(geom.d_model * geom.v_total()),
        norm: f(geom.d_model),
    }
}

/// The buffer handles [`build_layer0_graph`] binds into the static ICB
/// slots. On macOS the daemon fills every field with a real shared
/// `MTLBuffer`; off macOS [`Layer0Buffers::placeholder`] provides a
/// correctly-sized handle bag so the structure tests run everywhere.
#[derive(Debug, Clone)]
pub struct Layer0Buffers {
    pub arg: crate::GpuBuffer,
    pub token: crate::GpuBuffer,
    pub embed_table: crate::GpuBuffer,
    pub embed_out: crate::GpuBuffer,
    pub x: crate::GpuBuffer,
    pub normed: crate::GpuBuffer,
    pub wq: crate::GpuBuffer,
    pub wk: crate::GpuBuffer,
    pub wv: crate::GpuBuffer,
    pub w_beta: crate::GpuBuffer,
    pub w_alpha: crate::GpuBuffer,
    pub wo: crate::GpuBuffer,
    pub norm_attn: crate::GpuBuffer,
    pub norm_moe: crate::GpuBuffer,
    pub q: crate::GpuBuffer,
    pub k: crate::GpuBuffer,
    pub v: crate::GpuBuffer,
    pub beta: crate::GpuBuffer,
    pub alpha: crate::GpuBuffer,
    pub state: crate::GpuBuffer,
    pub gdn_out: crate::GpuBuffer,
    pub proj: crate::GpuBuffer,
    pub router_w: crate::GpuBuffer,
    pub router_logits: crate::GpuBuffer,
    pub sel: crate::GpuBuffer,
    pub rows: crate::GpuBuffer,
    pub counts: crate::GpuBuffer,
    pub summary: crate::GpuBuffer,
    pub inter: crate::GpuBuffer,
    /// One gathered gate matrix per routed slot.
    pub gate_stage: Vec<crate::GpuBuffer>,
    /// One gathered up matrix per routed slot.
    pub up_stage: Vec<crate::GpuBuffer>,
    pub down_stage: crate::GpuBuffer,
    pub moe_weights: crate::GpuBuffer,
    pub moe_out: crate::GpuBuffer,
}

#[cfg(not(target_os = "macos"))]
impl Layer0Buffers {
    /// Zeroed handle bag of the [`layer0_sizes`] geometry (off-macOS
    /// `GpuBuffer` is a byte placeholder; no device ever binds these).
    #[must_use]
    pub fn placeholder(geom: &GraphGeom) -> Self {
        let s = layer0_sizes(geom);
        let z = |n: usize| vec![0u8; n];
        Self {
            arg: z(s.arg),
            token: z(s.token),
            embed_table: z(s.embed_table),
            embed_out: z(s.embed_out),
            x: z(s.x),
            normed: z(s.normed),
            wq: z(s.wq_wk),
            wk: z(s.wq_wk),
            wv: z(s.wv),
            w_beta: z(s.w_beta),
            w_alpha: z(s.w_beta),
            wo: z(s.wo),
            norm_attn: z(s.norm),
            norm_moe: z(s.norm),
            q: z(s.q),
            k: z(s.k),
            v: z(s.v),
            beta: z(s.beta),
            alpha: z(s.alpha),
            state: z(s.state),
            gdn_out: z(s.gdn_out),
            proj: z(s.proj),
            router_w: z(s.router_w),
            router_logits: z(s.router_logits),
            sel: z(s.sel),
            rows: z(s.rows),
            counts: z(s.counts),
            summary: z(s.summary),
            inter: z(s.inter),
            gate_stage: (0..geom.top_k).map(|_| z(s.gate_up_slot)).collect(),
            up_stage: (0..geom.top_k).map(|_| z(s.gate_up_slot)).collect(),
            down_stage: z(s.down_stage),
            moe_weights: z(s.moe_weights),
            moe_out: z(s.moe_out),
        }
    }
}

/// Decode-stack geometry (§6 layer lifecycle over the whole model
/// stack, Days 9–12 remaining slice "the rest of the layer stack
/// (layers 1..N incl. QSA + head) inside the ICBs"). Slice 1 of the
/// slice map: the **GDN stack + head** — every layer is the §5.4 GDN
/// block and the §5.6 head closes the stack; the in-ICB QSA blocks
/// (`qkv_rope_append`, `qsa_block_select`, `flash_decode_sparse`,
/// `fd_reduce_oproj`, §5.5) are the next slice, and
/// [`StackGeom::from_config`] refuses QSA-bearing configs so the graph
/// never encodes a partial stack.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackGeom {
    /// Per-layer decode geometry (the layer-0 geometry, §5.4/§5.3).
    pub graph: GraphGeom,
    /// Model layer count (every layer a GDN block in this slice).
    pub n_layers: usize,
}

impl StackGeom {
    /// Geometry of `config` for the decode-stack graph.
    ///
    /// # Errors
    /// [`StackGeom`] covers the GDN stack + head; a config with QSA
    /// layers is refused until the QSA kernels land in the ICBs (the
    /// next slice) — the daemon stays on the CPU forward for hybrid
    /// geometries instead of encoding a partial stack.
    pub fn from_config(config: &kestrel_core::ModelConfig) -> Result<Self, String> {
        if config.n_qsa_layers != 0 {
            return Err(format!(
                "decode-stack graph: config holds {} QSA layers; the GDN \
                 stack + head slice requires an all-GDN geometry",
                config.n_qsa_layers
            ));
        }
        Ok(Self {
            graph: GraphGeom::from_config(config),
            n_layers: config.n_layers,
        })
    }

    /// Layers `CB_A` carries (§6 diagram: embed · L0–L1 — the first
    /// **full** layer blocks; `CB_B` carries layers 2..N + head, §6.3).
    #[must_use]
    pub fn cb_a_layers(&self) -> usize {
        self.n_layers.min(2)
    }
}

/// Byte sizes of one stack layer's buffers (the layer-0 set minus the
/// shared embed/stream buffers — those live once on [`StackBuffers`]).
pub type StackLayerSizes = Layer0Sizes;

/// Byte sizes of every decode-stack buffer for `geom` (shared buffers
/// plus the per-layer [`StackLayerSizes`] set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackSizes {
    /// §5.1 argument buffer (the Frame windows live here).
    pub arg: usize,
    /// Staged committed-token ids (one per node).
    pub token: usize,
    /// Embedding table (`vocab × d_model` f32).
    pub embed_table: usize,
    /// The embed dispatch's output, kept pristine (layer 0's residual
    /// reads it: `x = embed_out + proj`).
    pub embed_out: usize,
    /// The shared residual stream (`nodes × d_model`) — layer 0
    /// initializes it, every layer's block accumulates into it, the
    /// head reads it.
    pub x: usize,
    /// §5.6 final-norm gains (`d_model` f32).
    pub final_norm: usize,
    /// `lm_head` (`vocab × d_model` f32).
    pub lm_head: usize,
    /// Head logits (`vocab` f32; the Frame's `logits_slot` selects the
    /// §2.3 region slot once the tree-window slice wires it).
    pub logits: usize,
    /// The head norm's output scratch (`nodes × d_model`).
    pub normed_head: usize,
    /// Per-layer buffer sizes (one bag per model layer).
    pub layer: StackLayerSizes,
}

/// Byte size of every decode-stack buffer for `geom` (4 bytes per f32).
#[must_use]
pub fn stack_sizes(geom: &StackGeom) -> StackSizes {
    let g = &geom.graph;
    let f = |elems: usize| elems * 4;
    StackSizes {
        arg: 64,
        token: f(g.nodes),
        embed_table: f(g.vocab * g.d_model),
        embed_out: f(g.nodes * g.d_model),
        x: f(g.nodes * g.d_model),
        final_norm: f(g.d_model),
        lm_head: f(g.vocab * g.d_model),
        logits: f(g.vocab),
        normed_head: f(g.nodes * g.d_model),
        layer: layer0_sizes(g),
    }
}

/// One stack layer's buffer handles: the per-layer GDN weight matrices,
/// norm gains, router weights, and the per-layer scratch the ICB
/// commands sequence through (q/k/v/β/α, state, expert staging). The
/// embed/stream buffers are shared and live on [`StackBuffers`].
#[derive(Debug, Clone)]
pub struct StackLayerBuffers {
    pub wq: crate::GpuBuffer,
    pub wk: crate::GpuBuffer,
    pub wv: crate::GpuBuffer,
    pub w_beta: crate::GpuBuffer,
    pub w_alpha: crate::GpuBuffer,
    pub wo: crate::GpuBuffer,
    pub norm_attn: crate::GpuBuffer,
    pub norm_moe: crate::GpuBuffer,
    pub router_w: crate::GpuBuffer,
    pub normed: crate::GpuBuffer,
    pub q: crate::GpuBuffer,
    pub k: crate::GpuBuffer,
    pub v: crate::GpuBuffer,
    pub beta: crate::GpuBuffer,
    pub alpha: crate::GpuBuffer,
    pub state: crate::GpuBuffer,
    pub gdn_out: crate::GpuBuffer,
    pub proj: crate::GpuBuffer,
    pub router_logits: crate::GpuBuffer,
    pub sel: crate::GpuBuffer,
    pub rows: crate::GpuBuffer,
    pub counts: crate::GpuBuffer,
    pub summary: crate::GpuBuffer,
    pub inter: crate::GpuBuffer,
    /// One gathered gate matrix per routed slot.
    pub gate_stage: Vec<crate::GpuBuffer>,
    /// One gathered up matrix per routed slot.
    pub up_stage: Vec<crate::GpuBuffer>,
    pub down_stage: crate::GpuBuffer,
    pub moe_weights: crate::GpuBuffer,
    pub moe_out: crate::GpuBuffer,
}

/// The decode-stack buffer bag ([`build_decode_stack_graph`] binds
/// these into the static ICB slots). On macOS the daemon fills every
/// field with a real shared `MTLBuffer` via
/// [`alloc_stack_buffers`]; off macOS [`StackBuffers::placeholder`]
/// provides a correctly-sized handle bag so the structure tests run
/// everywhere.
#[derive(Debug, Clone)]
pub struct StackBuffers {
    pub arg: crate::GpuBuffer,
    pub token: crate::GpuBuffer,
    pub embed_table: crate::GpuBuffer,
    pub embed_out: crate::GpuBuffer,
    /// The shared residual stream.
    pub x: crate::GpuBuffer,
    pub final_norm: crate::GpuBuffer,
    pub lm_head: crate::GpuBuffer,
    pub logits: crate::GpuBuffer,
    pub normed_head: crate::GpuBuffer,
    /// One buffer bag per model layer, in stack order.
    pub layers: Vec<StackLayerBuffers>,
}

#[cfg(not(target_os = "macos"))]
impl StackLayerBuffers {
    /// Zeroed per-layer handle bag of the [`layer0_sizes`] geometry
    /// (off-macOS `GpuBuffer` is a byte placeholder; no device ever
    /// binds these).
    #[must_use]
    pub fn placeholder(geom: &GraphGeom) -> Self {
        let s = layer0_sizes(geom);
        let z = |n: usize| vec![0u8; n];
        Self {
            wq: z(s.wq_wk),
            wk: z(s.wq_wk),
            wv: z(s.wv),
            w_beta: z(s.w_beta),
            w_alpha: z(s.w_beta),
            wo: z(s.wo),
            norm_attn: z(s.norm),
            norm_moe: z(s.norm),
            router_w: z(s.router_w),
            normed: z(s.normed),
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
            gate_stage: (0..geom.top_k).map(|_| z(s.gate_up_slot)).collect(),
            up_stage: (0..geom.top_k).map(|_| z(s.gate_up_slot)).collect(),
            down_stage: z(s.down_stage),
            moe_weights: z(s.moe_weights),
            moe_out: z(s.moe_out),
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl StackBuffers {
    /// Zeroed handle bag of the [`stack_sizes`] geometry for the whole
    /// stack (off-macOS `GpuBuffer` is a byte placeholder).
    #[must_use]
    pub fn placeholder(geom: &StackGeom) -> Self {
        let s = stack_sizes(geom);
        Self {
            arg: vec![0u8; s.arg],
            token: vec![0u8; s.token],
            embed_table: vec![0u8; s.embed_table],
            embed_out: vec![0u8; s.embed_out],
            x: vec![0u8; s.x],
            final_norm: vec![0u8; s.final_norm],
            lm_head: vec![0u8; s.lm_head],
            logits: vec![0u8; s.logits],
            normed_head: vec![0u8; s.normed_head],
            layers: (0..geom.n_layers)
                .map(|_| StackLayerBuffers::placeholder(&geom.graph))
                .collect(),
        }
    }
}

/// `MatParams{rows, cols, padded_cols}` — the dense GEMV geometry. The
/// padded third field is unused by `dense_gemv` (f32 weights, no tiles)
/// and stays 0.
fn mat_params(rows: usize, cols: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [rows, cols, 0] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// `VecParams{n}` — elementwise-kernel width (rmsnorm/sigmoid/residual).
fn vec_params(n: usize) -> Vec<u8> {
    u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes().to_vec()
}

/// `MoeParams{d, inter, topk}` — the expert-compute geometry.
fn moe_params(d: usize, inter: usize, topk: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [d, inter, topk] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// `GdnParams{v_heads, qk_heads, d}` — the delta-rule geometry.
fn gdn_params(geom: &GdnGeom) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [geom.v_heads, geom.qk_heads, geom.head_dim] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// Uniform view of one layer's buffer handles, shared by the layer-0
/// graph ([`build_layer0_graph`]) and the decode-stack graph
/// ([`build_decode_stack_graph`]): the per-layer weight matrices,
/// gains, router weights, scratch, and the residual-stream/argument
/// bindings every layer block touches.
struct LayerBufs<'a> {
    wq: &'a crate::GpuBuffer,
    wk: &'a crate::GpuBuffer,
    wv: &'a crate::GpuBuffer,
    w_beta: &'a crate::GpuBuffer,
    w_alpha: &'a crate::GpuBuffer,
    wo: &'a crate::GpuBuffer,
    norm_attn: &'a crate::GpuBuffer,
    norm_moe: &'a crate::GpuBuffer,
    router_w: &'a crate::GpuBuffer,
    normed: &'a crate::GpuBuffer,
    q: &'a crate::GpuBuffer,
    k: &'a crate::GpuBuffer,
    v: &'a crate::GpuBuffer,
    beta: &'a crate::GpuBuffer,
    alpha: &'a crate::GpuBuffer,
    state: &'a crate::GpuBuffer,
    gdn_out: &'a crate::GpuBuffer,
    proj: &'a crate::GpuBuffer,
    router_logits: &'a crate::GpuBuffer,
    sel: &'a crate::GpuBuffer,
    rows: &'a crate::GpuBuffer,
    counts: &'a crate::GpuBuffer,
    summary: &'a crate::GpuBuffer,
    inter: &'a crate::GpuBuffer,
    gate_stage: &'a [crate::GpuBuffer],
    up_stage: &'a [crate::GpuBuffer],
    down_stage: &'a crate::GpuBuffer,
    moe_weights: &'a crate::GpuBuffer,
    moe_out: &'a crate::GpuBuffer,
    /// The residual stream this layer reads (embed row for layer 0,
    /// the accumulated stream for every later layer) and accumulates
    /// into.
    x: &'a crate::GpuBuffer,
    arg: &'a crate::GpuBuffer,
}

impl Layer0Buffers {
    fn bufs(&self) -> LayerBufs<'_> {
        LayerBufs {
            wq: &self.wq,
            wk: &self.wk,
            wv: &self.wv,
            w_beta: &self.w_beta,
            w_alpha: &self.w_alpha,
            wo: &self.wo,
            norm_attn: &self.norm_attn,
            norm_moe: &self.norm_moe,
            router_w: &self.router_w,
            normed: &self.normed,
            q: &self.q,
            k: &self.k,
            v: &self.v,
            beta: &self.beta,
            alpha: &self.alpha,
            state: &self.state,
            gdn_out: &self.gdn_out,
            proj: &self.proj,
            router_logits: &self.router_logits,
            sel: &self.sel,
            rows: &self.rows,
            counts: &self.counts,
            summary: &self.summary,
            inter: &self.inter,
            gate_stage: &self.gate_stage,
            up_stage: &self.up_stage,
            down_stage: &self.down_stage,
            moe_weights: &self.moe_weights,
            moe_out: &self.moe_out,
            x: &self.x,
            arg: &self.arg,
        }
    }
}

impl StackBuffers {
    fn layer_bufs(&self, layer: usize) -> LayerBufs<'_> {
        let l = &self.layers[layer];
        LayerBufs {
            wq: &l.wq,
            wk: &l.wk,
            wv: &l.wv,
            w_beta: &l.w_beta,
            w_alpha: &l.w_alpha,
            wo: &l.wo,
            norm_attn: &l.norm_attn,
            norm_moe: &l.norm_moe,
            router_w: &l.router_w,
            normed: &l.normed,
            q: &l.q,
            k: &l.k,
            v: &l.v,
            beta: &l.beta,
            alpha: &l.alpha,
            state: &l.state,
            gdn_out: &l.gdn_out,
            proj: &l.proj,
            router_logits: &l.router_logits,
            sel: &l.sel,
            rows: &l.rows,
            counts: &l.counts,
            summary: &l.summary,
            inter: &l.inter,
            gate_stage: &l.gate_stage,
            up_stage: &l.up_stage,
            down_stage: &l.down_stage,
            moe_weights: &l.moe_weights,
            moe_out: &l.moe_out,
            x: &self.x,
            arg: &self.arg,
        }
    }
}

/// The §5.4 attention-chain commands of one GDN layer over `stream`
/// (the layer's residual-stream input): `RMSNorm` over the `norm_attn`
/// gains → the five fused in-projections → sigmoid β/α →
/// [`gdn_recurrence`] over the staged per-layer state.
fn gdn_attention_commands(
    geom: &GraphGeom,
    b: &LayerBufs<'_>,
    stream: &crate::GpuBuffer,
) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let (v_heads, qk_total, v_total) = (geom.gdn.v_heads, geom.qk_total(), geom.v_total());
    let nodes = geom.nodes;
    let mut block = Vec::with_capacity(10);
    // norm_attn over the layer's stream input (§5.4 norm-folded
    // prologue, reference form: a separate fixed-order RMSNorm dispatch).
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![stream.clone(), b.norm_attn.clone(), b.normed.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    // The five fused in-projections read the shared normed buffer and
    // write disjoint outputs — mutually independent (one segment).
    for (w, out, rows) in [
        (b.wq, b.q, qk_total),
        (b.wk, b.k, qk_total),
        (b.wv, b.v, v_total),
        (b.w_beta, b.beta, v_heads),
        (b.w_alpha, b.alpha, v_heads),
    ] {
        let mut cmd = IndirectCommand::new(
            "dense_gemv",
            vec![w.clone(), b.normed.clone(), out.clone()],
            mat_params(rows, d),
            nodes * rows,
            32,
        );
        cmd.barrier_before = true;
        block.push(cmd);
    }
    // β/α squashing (§5.4: raw projections through the sigmoid), in
    // place, independent of each other.
    for (idx, buf) in [(7usize, b.beta), (8, b.alpha)] {
        let mut cmd = IndirectCommand::new(
            "sigmoid",
            vec![buf.clone()],
            vec_params(v_heads),
            nodes * v_heads,
            32,
        );
        cmd.barrier_before = idx == 7;
        block.push(cmd);
    }
    // §5.4 gdn_recurrence over the staged per-layer pre-step state
    // (updated in place; the daemon verifies the post-state against the
    // CPU oracle).
    let mut cmd = IndirectCommand::new(
        "gdn_recurrence",
        vec![
            b.state.clone(),
            b.q.clone(),
            b.k.clone(),
            b.v.clone(),
            b.beta.clone(),
            b.alpha.clone(),
            b.gdn_out.clone(),
        ],
        gdn_params(&geom.gdn),
        nodes * v_heads,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    block
}

/// The post-recurrence commands of one GDN layer: out-projection →
/// residual into the stream — `x = embed_out + proj` when `embed_out`
/// is given (layer 0, the §5.6/`MTP` residual primitive over the
/// pristine embed row), `x += proj` otherwise — then `RMSNorm` over the
/// `norm_moe` gains → the layer's router projection over the true
/// post-attention input (§5.3).
fn attn_residual_router_commands(
    geom: &GraphGeom,
    b: &LayerBufs<'_>,
    embed_out: Option<&crate::GpuBuffer>,
) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let v_total = geom.v_total();
    let nodes = geom.nodes;
    let mut block = Vec::with_capacity(4);
    let mut cmd = IndirectCommand::new(
        "dense_gemv",
        vec![b.wo.clone(), b.gdn_out.clone(), b.proj.clone()],
        mat_params(d, v_total),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    let mut cmd = match embed_out {
        Some(embed) => IndirectCommand::new(
            "mtp_block",
            vec![embed.clone(), b.proj.clone(), b.x.clone()],
            vec_params(d),
            nodes * d,
            32,
        ),
        None => IndirectCommand::new(
            "residual_add",
            vec![b.x.clone(), b.proj.clone()],
            vec_params(d),
            nodes * d,
            32,
        ),
    };
    cmd.barrier_before = true;
    block.push(cmd);
    // norm_moe over the post-attention hidden, then the layer's router
    // projection over the true post-attention input (§5.3).
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![b.x.clone(), b.norm_moe.clone(), b.normed.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    let mut cmd = IndirectCommand::new(
        "dense_gemv",
        vec![
            b.router_w.clone(),
            b.normed.clone(),
            b.router_logits.clone(),
        ],
        mat_params(geom.n_experts, d),
        nodes * geom.n_experts,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    block
}

/// One GDN layer's §5.4 attention block over `stream` (the layer's
/// residual-stream input: the pristine embed row for layer 0, the
/// accumulated stream for every later layer), chained through the
/// residual into the stream and closed by the layer's router
/// projection (§5.3).
fn attn_block(
    geom: &GraphGeom,
    b: &LayerBufs<'_>,
    stream: &crate::GpuBuffer,
    embed_out: Option<&crate::GpuBuffer>,
) -> Vec<IndirectCommand> {
    let mut block = gdn_attention_commands(geom, b, stream);
    block.extend(attn_residual_router_commands(geom, b, embed_out));
    block
}

/// One layer's §5.3 expert-major block: `route_select_sort` over the
/// staged per-layer routing selections (params window = Frame offset 4)
/// → the selected experts' `moe_gate_up_silu` (per slot, into the
/// shared intermediate) → the weighted `moe_down` (fixed expert order)
/// → the residual add into the stream. The sort opens a new segment
/// behind the layer's router projection when `sort_barrier` (the stack
/// graph); the layer-0 graph encodes it as `CB_B`'s first command,
/// gated by `E` (§6.3), with no predecessor in its own list.
fn expert_block(geom: &GraphGeom, b: &LayerBufs<'_>, sort_barrier: bool) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let nodes = geom.nodes;
    let mut block = Vec::with_capacity(3 + geom.top_k);
    // §5.3 route_select_sort: data at 0, params window = Frame offset 4.
    block.push(IndirectCommand::with_arg_offset(
        "route_select_sort",
        vec![
            b.sel.clone(),
            b.rows.clone(),
            b.counts.clone(),
            b.summary.clone(),
            b.arg.clone(),
        ],
        SortParams::FRAME_OFFSET,
        Vec::new(),
        geom.n_experts + 1,
        geom.n_experts + 1,
        sort_barrier,
    ));
    // Per-slot expert compute: the gathered gate/up matrices bind at 0,
    // the shared intermediate at slot k's offset (§5.3: the selected
    // experts stream once; slots are independent).
    for k in 0..geom.top_k {
        let mut cmd = IndirectCommand::new(
            "moe_gate_up_silu",
            vec![
                b.gate_stage[k].clone(),
                b.up_stage[k].clone(),
                b.normed.clone(),
                b.inter.clone(),
            ],
            moe_params(d, geom.expert_inter, geom.top_k),
            nodes * geom.expert_inter,
            32,
        );
        cmd.buffer_offsets = vec![0, 0, 0, k * geom.expert_inter * 4];
        cmd.barrier_before = k == 0;
        block.push(cmd);
    }
    // Weighted expert-major reduction in fixed expert order
    // (§5.3: no float atomics, deterministic).
    let mut cmd = IndirectCommand::new(
        "moe_down",
        vec![
            b.inter.clone(),
            b.down_stage.clone(),
            b.moe_weights.clone(),
            b.moe_out.clone(),
        ],
        moe_params(d, geom.expert_inter, geom.top_k),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    // Residual add into the stream: x += moe_out.
    let mut cmd = IndirectCommand::new(
        "residual_add",
        vec![b.x.clone(), b.moe_out.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    block
}

/// The §5.7 embed dispatch of the staged decode window (params window =
/// the Frame's embed geometry; data buffers at 0).
fn embed_command(
    geom: &GraphGeom,
    embed_table: &crate::GpuBuffer,
    token: &crate::GpuBuffer,
    embed_out: &crate::GpuBuffer,
    arg: &crate::GpuBuffer,
) -> IndirectCommand {
    IndirectCommand::with_arg_offset(
        "embed",
        vec![
            embed_table.clone(),
            token.clone(),
            embed_out.clone(),
            arg.clone(),
        ],
        EmbedParams::FRAME_OFFSET,
        Vec::new(),
        geom.nodes * geom.d_model,
        32,
        false,
    )
}

/// Encode the layer-0 decode graph: `(CB_A prologue, CB_B layers)` as
/// static [`IndirectCommand`] lists. Every argument-buffer command
/// binds its data buffers at offset 0 and the argument buffer (last
/// binding) at the kernel's Frame window — [`EmbedParams::FRAME_OFFSET`]
/// for the embed, [`SortParams::FRAME_OFFSET`] for the sort.
///
/// The caller keeps every handle in `b` (and the returned commands'
/// buffers) alive as long as the encoded loop lives (§5.1 static ICB).
#[must_use]
pub fn build_layer0_graph(
    geom: &GraphGeom,
    b: &Layer0Buffers,
) -> (Vec<IndirectCommand>, Vec<IndirectCommand>) {
    let lb = b.bufs();
    let mut prologue = vec![embed_command(
        geom,
        &b.embed_table,
        &b.token,
        &b.embed_out,
        &b.arg,
    )];
    prologue.extend(attn_block(geom, &lb, &b.embed_out, Some(&b.embed_out)));
    (prologue, expert_block(geom, &lb, false))
}

/// Encode the §6 decode-stack graph (Days 9–12 remaining slice, the
/// rest of the layer stack + head inside the ICBs):
/// `(CB_A, CB_B)` as static [`IndirectCommand`] lists over the §6
/// diagram's split —
///
/// - **`CB_A`** (§6.1, no CPU wait): the §5.7 `embed` of the staged
///   window plus the **full** blocks of layers 0..[`StackGeom::
///   cb_a_layers`] (§5.4 attention chain → §5.3 expert block, chained
///   through the shared residual stream so layer 1 consumes layer 0's
///   post-MoE stream).
/// - **`CB_B`** (§6.3, gated by `E`): the full blocks of layers
///   `cb_a_layers()..n_layers`, then the §5.6 head — final `RMSNorm` +
///   `lm_head` into the logits buffer.
///
/// Independent dispatchs share one ICB segment (concurrent dispatch);
/// dependent dispatchs start a new segment (`IndirectCommand::
/// barrier_before`, the §5.1 barrier / R5 fallback). Per-layer state
/// flows through the per-layer `state` buffers (staged pre-step,
/// updated in place by each layer's recurrence); per-iteration dynamic
/// state flows only through the argument-buffer Frame windows (embed:
/// offset 36, sort: offset 4) and the staged buffers — the ICBs are
/// never re-encoded (§5.1, §6.6).
///
/// The builder is pure over the buffer handles, so the structure tests
/// run on every host against the exact command lists the macOS daemon
/// encodes. Requires an all-GDN geometry ([`StackGeom::from_config`]
/// refuses QSA-bearing configs — the in-ICB QSA blocks are the next
/// slice).
#[must_use]
pub fn build_decode_stack_graph(
    geom: &StackGeom,
    b: &StackBuffers,
) -> (Vec<IndirectCommand>, Vec<IndirectCommand>) {
    let g = &geom.graph;
    let split = geom.cb_a_layers();
    let mut cb_a = vec![embed_command(
        g,
        &b.embed_table,
        &b.token,
        &b.embed_out,
        &b.arg,
    )];
    for l in 0..split {
        let lb = b.layer_bufs(l);
        let stream = if l == 0 { &b.embed_out } else { &b.x };
        let embed_out = if l == 0 { Some(&b.embed_out) } else { None };
        cb_a.extend(attn_block(g, &lb, stream, embed_out));
        cb_a.extend(expert_block(g, &lb, true));
    }
    let mut cb_b = Vec::new();
    for l in split..geom.n_layers {
        let lb = b.layer_bufs(l);
        cb_b.extend(attn_block(g, &lb, &b.x, None));
        cb_b.extend(expert_block(g, &lb, true));
    }
    // §5.6 head: final RMSNorm over the post-stack stream, then the
    // `lm_head` GEMV into the logits buffer (the Frame's `logits_slot`
    // names the §2.3 region slot once the tree-window slice wires it).
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![b.x.clone(), b.final_norm.clone(), b.normed_head.clone()],
        vec_params(g.d_model),
        g.nodes * g.d_model,
        32,
    );
    cmd.barrier_before = true;
    cb_b.push(cmd);
    let mut cmd = IndirectCommand::new(
        "dense_gemv",
        vec![b.lm_head.clone(), b.normed_head.clone(), b.logits.clone()],
        mat_params(g.vocab, g.d_model),
        g.nodes * g.vocab,
        32,
    );
    cmd.barrier_before = true;
    cb_b.push(cmd);
    (cb_a, cb_b)
}

/// Per-stage fail-open tolerance: the GPU kernels and the CPU mirror
/// are the same fixed-order arithmetic, but Metal may contract
/// multiply-adds, so stage outputs compare within a relative tolerance
/// over an absolute floor (the row-2 chunked-vs-sequential convention).
#[cfg(target_os = "macos")]
fn stage_close(g: f32, w: f32, tol: f64) -> bool {
    f64::from((g - w).abs()) <= tol * f64::from(w.abs().max(1.0))
}

/// Verify one §5.3 expert-major sort output set against the CPU oracle
/// over the staged selections (counts, members in node order,
/// unique-expert union). Shared by the layer-0 and decode-stack
/// verifiers.
///
/// # Errors
/// A descriptive counts/members/union mismatch message.
#[cfg(target_os = "macos")]
fn verify_sort_outputs(
    rt: &crate::device::MetalRuntime,
    sel: &crate::GpuBuffer,
    rows: &crate::GpuBuffer,
    counts: &crate::GpuBuffer,
    summary: &crate::GpuBuffer,
    geom: &GraphGeom,
    label: &str,
) -> Result<u32, String> {
    let nodes = geom.nodes;
    let top_k = geom.top_k;
    let n_experts = geom.n_experts;
    let staged: Vec<crate::RouteSel> = {
        let raw = rt.read_u32s(sel, nodes * top_k * 3);
        raw.as_chunks::<3>()
            .0
            .iter()
            .map(|c| crate::RouteSel {
                expert: c[0],
                node: c[1],
                weight: f32::from_bits(c[2]),
            })
            .collect()
    };
    let params = crate::SortParams {
        w: u32::try_from(nodes).unwrap_or(u32::MAX),
        topk: u32::try_from(top_k).unwrap_or(u32::MAX),
        n_experts: u32::try_from(n_experts).unwrap_or(u32::MAX),
        shared: u32::MAX,
    };
    let mut oracle_rows = vec![
        crate::RouteMember {
            node: 0,
            weight: 0.0
        };
        (n_experts + 1) * nodes
    ];
    let mut oracle_counts = vec![0u32; n_experts + 1];
    let mut oracle_unique = 0u32;
    crate::cpu_ref::route_select_sort_cpu(
        &staged,
        &params,
        &mut oracle_rows,
        &mut oracle_counts,
        &mut oracle_unique,
    );
    let gpu_counts = rt.read_u32s(counts, n_experts + 1);
    if gpu_counts != oracle_counts {
        return Err(format!(
            "two-cb {label} sort counts mismatch: gpu {gpu_counts:?} vs oracle {oracle_counts:?}"
        ));
    }
    let gpu_members = rt.read_u32s(rows, (n_experts + 1) * nodes * 2);
    for (slot, count) in oracle_counts.iter().enumerate() {
        for k in 0..usize::try_from(*count).unwrap_or(0) {
            let idx = (slot * nodes + k) * 2;
            let node = gpu_members[idx];
            let weight = f32::from_bits(gpu_members[idx + 1]);
            let want = &oracle_rows[slot * nodes + k];
            if node != want.node || (weight - want.weight).abs() > 1e-6 {
                return Err(format!(
                    "two-cb {label} sort member (slot {slot}, k {k}) mismatch: gpu ({node}, {weight}) vs oracle ({}, {})",
                    want.node, want.weight
                ));
            }
        }
    }
    let unique = rt.read_u32s(summary, 1)[0];
    if usize::try_from(unique).unwrap_or(0) != usize::try_from(oracle_unique).unwrap_or(0) {
        return Err(format!(
            "two-cb {label} unique-expert union mismatch: gpu {unique} vs oracle {oracle_unique}"
        ));
    }
    Ok(unique)
}

/// Verify every readable stage output of one committed layer-0
/// iteration against the CPU oracle
/// ([`crate::cpu_ref::layer0_forward_cpu`] — bitwise the real forward)
/// plus the §5.3 sort oracle, and return the GPU's unique-expert union
/// `U` (the §7.4 `m_est` input). Called by the layer-0 macOS device
/// tests (the daemon verifies through
/// [`verify_stack_outputs`]); on hosts without a device nothing ever
/// reaches it.
///
/// Verified stages (§6 `CB_A` → `CB_B` in execution order): the §5.7
/// embed (bitwise — a pure table copy), the fused q/k/v projections and
/// the squashed β/α, the §5.4 post-recurrence GDN state and its output,
/// the out-projection, the `norm_moe` router input, the layer-0 router
/// logits, the per-slot `silu(gate·h)·(up·h)` intermediate, the
/// weighted `moe_down` output, the post-MoE residual stream, and the
/// expert-major sort (counts, members, union).
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure) — the caller
/// latches the GPU loop off and the CPU forward path continues.
#[cfg(target_os = "macos")]
pub fn verify_layer0_outputs(
    rt: &crate::device::MetalRuntime,
    bufs: &Layer0Buffers,
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<u32, String> {
    let geom = GraphGeom::from_config(config);
    let oracle = crate::cpu_ref::layer0_forward_cpu(config, weights, token, pre_state, selections)?;
    let d = geom.d_model;
    // 1: the embed dispatch is a pure table-row copy — bitwise. Node 0
    // carries the committed token; further staged nodes read as zero
    // rows (their token slots are u32::MAX, §6 bounds predicate).
    let gpu_embed = rt.read_f32s(&bufs.embed_out, geom.nodes * d);
    for (i, &g) in gpu_embed.iter().enumerate() {
        let want = if i < d { oracle.embed_row[i] } else { 0.0 };
        if g.to_bits() != want.to_bits() {
            return Err(format!(
                "two-cb embed mismatch at elem {i}: gpu {g} vs cpu {want}"
            ));
        }
    }
    // 2-8: the GDN attention chain (§5.4) and the expert block (§5.3).
    verify_gdn_block_outputs(rt, bufs, &geom, &oracle)?;
    // 9: the post-MoE residual stream and the §5.3 expert-major sort vs
    // the CPU oracle over the staged selections (counts, members in
    // node order, unique-expert union).
    let check = |stage: &str, gpu: &[f32], want: &[f32]| -> Result<(), String> {
        for (i, (&g, &w)) in gpu.iter().zip(want).enumerate() {
            if !stage_close(g, w, 1e-3) {
                return Err(format!(
                    "two-cb {stage} mismatch at {i}: gpu {g} vs cpu {w}"
                ));
            }
        }
        Ok(())
    };
    check(
        "post-moe residual stream",
        &rt.read_f32s(&bufs.x, geom.nodes * d),
        &oracle.post_moe,
    )?;
    verify_sort_outputs(
        rt,
        &bufs.sel,
        &bufs.rows,
        &bufs.counts,
        &bufs.summary,
        &geom,
        "layer 0",
    )
}

/// Verify stages 2–8 of the layer-0 block (§6 `CB_A` → `CB_B` execution
/// order): the fused q/k/v projections and the squashed β/α, the §5.4
/// post-recurrence GDN state and its output, the out-projection, the
/// `norm_moe` router input, the router logits, the per-slot
/// `silu(gate·h)·(up·h)` intermediate, and the weighted `moe_down`
/// output.
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure).
#[cfg(target_os = "macos")]
fn verify_gdn_block_outputs(
    rt: &crate::device::MetalRuntime,
    bufs: &Layer0Buffers,
    geom: &GraphGeom,
    oracle: &crate::cpu_ref::Layer0Oracle,
) -> Result<(), String> {
    let d = geom.d_model;
    let check = |stage: &str, gpu: &[f32], want: &[f32]| -> Result<(), String> {
        for (i, (&g, &w)) in gpu.iter().zip(want).enumerate() {
            if !stage_close(g, w, 1e-3) {
                return Err(format!(
                    "two-cb {stage} mismatch at {i}: gpu {g} vs cpu {w}"
                ));
            }
        }
        if gpu.len() != want.len() {
            return Err(format!(
                "two-cb {stage} length {}: gpu {} vs cpu {}",
                stage,
                gpu.len(),
                want.len()
            ));
        }
        Ok(())
    };
    check(
        "q projection",
        &rt.read_f32s(&bufs.q, geom.qk_total()),
        &oracle.q,
    )?;
    check(
        "k projection",
        &rt.read_f32s(&bufs.k, geom.qk_total()),
        &oracle.k,
    )?;
    check(
        "v projection",
        &rt.read_f32s(&bufs.v, geom.v_total()),
        &oracle.v,
    )?;
    check(
        "beta",
        &rt.read_f32s(&bufs.beta, geom.gdn.v_heads),
        &oracle.beta,
    )?;
    check(
        "alpha",
        &rt.read_f32s(&bufs.alpha, geom.gdn.v_heads),
        &oracle.alpha,
    )?;
    check(
        "gdn post-state",
        &rt.read_f32s(&bufs.state, geom.gdn.state_elems()),
        &oracle.post_state,
    )?;
    check(
        "gdn recurrence output",
        &rt.read_f32s(&bufs.gdn_out, geom.v_total()),
        &oracle.gdn_out,
    )?;
    check("out-projection", &rt.read_f32s(&bufs.proj, d), &oracle.proj)?;
    // The router input and logits over the true post-attention hidden
    // (the GEMV reassociation tolerance the router checks use).
    check(
        "router input",
        &rt.read_f32s(&bufs.normed, d),
        &oracle.router_input,
    )?;
    check(
        "router logits",
        &rt.read_f32s(&bufs.router_logits, geom.n_experts),
        &oracle.router_logits,
    )?;
    // Per-slot expert compute (§5.3) — each staged slot's intermediate
    // must match the oracle's silu(gate·h)·(up·h).
    let gpu_act = rt.read_f32s(&bufs.inter, geom.nodes * geom.top_k * geom.expert_inter);
    for k in 0..geom.top_k {
        let slot = &gpu_act[k * geom.expert_inter..(k + 1) * geom.expert_inter];
        let want = oracle.gate_up.get(k).map_or(&[][..], Vec::as_slice);
        check(&format!("moe slot {k}"), slot, want)?;
        if want.is_empty() {
            for (i, &g) in slot.iter().enumerate() {
                if g != 0.0 {
                    return Err(format!(
                        "two-cb moe slot {k} must be zero (no selection): {i} = {g}"
                    ));
                }
            }
        }
    }
    // The weighted expert-major reduction.
    check(
        "moe output",
        &rt.read_f32s(&bufs.moe_out, d),
        &oracle.moe_out,
    )?;
    Ok(())
}

/// Allocate the decode-stack buffer bag on the device (macOS): the
/// shared embed/stream/head buffers plus one per-layer bag of weight
/// matrices, gains, router weights, and scratch — the exact
/// [`stack_sizes`] geometry [`build_decode_stack_graph`] binds into the
/// static ICB slots. Weights stream from the real model
/// parameterization; scratch starts zeroed (§6.2 staging targets).
///
/// # Errors
/// [`MetalError`] on allocation failure, or [`MetalError::Dispatch`]
/// when any layer is a QSA layer (the GDN stack + head slice encodes
/// all-GDN geometries only — [`StackGeom::from_config`]).
#[cfg(target_os = "macos")]
pub fn alloc_stack_buffers(
    rt: &crate::device::MetalRuntime,
    geom: &StackGeom,
    weights: &kestrel_core::forward::ModelWeights,
) -> Result<StackBuffers, crate::MetalError> {
    use kestrel_core::forward::AttnWeights;
    let g = &geom.graph;
    let s = stack_sizes(geom);
    let zbuf = |n: usize| rt.buffer_zeroed(n);
    let to_f32 = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let mat = |m: &kestrel_core::forward::Matrix| rt.buffer_from_bytes(&to_f32(&m.data));
    let embed_table = mat(&weights.embed)?;
    let final_norm = rt.buffer_from_bytes(&to_f32(&weights.final_norm))?;
    let lm_head = mat(&weights.lm_head)?;
    let mut layers = Vec::with_capacity(geom.n_layers);
    for (l, lw) in weights.layers.iter().enumerate() {
        let gw = match &lw.attn {
            AttnWeights::Gdn(gw) => gw,
            AttnWeights::Qsa(_) => {
                return Err(crate::MetalError::Dispatch(format!(
                    "decode-stack alloc: layer {l} is a QSA layer; the \
                     GDN stack + head slice requires an all-GDN geometry"
                )));
            }
        };
        layers.push(StackLayerBuffers {
            wq: mat(&gw.wq)?,
            wk: mat(&gw.wk)?,
            wv: mat(&gw.wv)?,
            w_beta: mat(&gw.w_beta)?,
            w_alpha: mat(&gw.w_alpha)?,
            wo: mat(&gw.wo)?,
            norm_attn: rt.buffer_from_bytes(&to_f32(&lw.norm_attn))?,
            norm_moe: rt.buffer_from_bytes(&to_f32(&lw.norm_moe))?,
            router_w: mat(&lw.moe.router)?,
            normed: zbuf(s.layer.normed)?,
            q: zbuf(s.layer.q)?,
            k: zbuf(s.layer.k)?,
            v: zbuf(s.layer.v)?,
            beta: zbuf(s.layer.beta)?,
            alpha: zbuf(s.layer.alpha)?,
            state: zbuf(s.layer.state)?,
            gdn_out: zbuf(s.layer.gdn_out)?,
            proj: zbuf(s.layer.proj)?,
            router_logits: zbuf(s.layer.router_logits)?,
            sel: zbuf(s.layer.sel)?,
            rows: zbuf(s.layer.rows)?,
            counts: zbuf(s.layer.counts)?,
            summary: zbuf(s.layer.summary)?,
            inter: zbuf(s.layer.inter)?,
            gate_stage: (0..g.top_k)
                .map(|_| zbuf(s.layer.gate_up_slot))
                .collect::<Result<Vec<_>, _>>()?,
            up_stage: (0..g.top_k)
                .map(|_| zbuf(s.layer.gate_up_slot))
                .collect::<Result<Vec<_>, _>>()?,
            down_stage: zbuf(s.layer.down_stage)?,
            moe_weights: zbuf(s.layer.moe_weights)?,
            moe_out: zbuf(s.layer.moe_out)?,
        });
    }
    Ok(StackBuffers {
        arg: zbuf(s.arg)?,
        token: zbuf(s.token)?,
        embed_table,
        embed_out: zbuf(s.embed_out)?,
        x: zbuf(s.x)?,
        final_norm,
        lm_head,
        logits: zbuf(s.logits)?,
        normed_head: zbuf(s.normed_head)?,
        layers,
    })
}

/// Stage one committed decode-stack iteration (§6.2 gap-thread
/// staging): the committed token id into the GPU tokens buffer, every
/// layer's routing selections into its per-layer `sel` staging buffer
/// (node 0 carries the token's real selections; surplus slots get
/// `u32::MAX`), every layer's gathered expert weights (§5.3
/// expert-major gather, router-rank order), and every GDN layer's
/// pre-step committed state (ordinal == model layer in this slice).
/// Dynamic state flows only through the staged buffers and the
/// argument-buffer Frame — the ICBs are never re-encoded (§5.1).
///
/// # Errors
/// A token outside the geometry vocab, or state/selection counts that
/// disagree with the stack geometry.
#[cfg(target_os = "macos")]
pub fn stage_stack_iteration(
    rt: &crate::device::MetalRuntime,
    bufs: &StackBuffers,
    geom: &StackGeom,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_states: &[Vec<f32>],
    selections: &[Vec<(u32, f32)>],
) -> Result<(), String> {
    let g = &geom.graph;
    if usize::try_from(token).is_ok_and(|t| t >= g.vocab) {
        return Err(format!(
            "stack staging: token {token} out of vocab {}",
            g.vocab
        ));
    }
    if pre_states.len() != geom.n_layers {
        return Err(format!(
            "stack staging: {} pre-state slices for {} GDN layers",
            pre_states.len(),
            geom.n_layers
        ));
    }
    if selections.len() != geom.n_layers {
        return Err(format!(
            "stack staging: {} selection sets for {} layers",
            selections.len(),
            geom.n_layers
        ));
    }
    rt.write_buffer_bytes(&bufs.token, &token.to_le_bytes());
    for l in 0..geom.n_layers {
        let lw = &bufs.layers[l];
        let layer_selections = &selections[l];
        // The decode window's selection staging: node 0 carries the
        // committed token's real selections; further nodes (future tree
        // slices) stage empty; surplus slots get u32::MAX (matches no
        // routed expert, no shared id).
        let mut sel_bytes = Vec::with_capacity(g.nodes * g.top_k * 12);
        for n in 0..g.nodes {
            for i in 0..g.top_k {
                let sel = if n == 0 {
                    layer_selections.get(i)
                } else {
                    None
                };
                if let Some(&(expert, weight)) = sel {
                    sel_bytes.extend_from_slice(&expert.to_le_bytes());
                    sel_bytes
                        .extend_from_slice(&u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
                    sel_bytes.extend_from_slice(&weight.to_le_bytes());
                } else {
                    sel_bytes.extend_from_slice(&u32::MAX.to_le_bytes());
                    sel_bytes
                        .extend_from_slice(&u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
                    sel_bytes.extend_from_slice(&0.0f32.to_le_bytes());
                }
            }
        }
        rt.write_buffer_bytes(&lw.sel, &sel_bytes);
        // The layer's pre-step committed GDN state (§8.3 committed
        // state through the previous token); the recurrence updates the
        // buffer in place and the verifier reads the post-state back.
        rt.write_buffer_bytes(&lw.state, &f32_bytes(&pre_states[l]));
        // §5.3 expert-major gather: each selected expert's gate/up/down
        // matrices stream into the layer's staging buffers exactly once,
        // in router-rank order; unselected slots stay zero with weight 0
        // (their contribution is exactly 0 in the fixed-order reduce).
        let moe = &weights.layers[l].moe;
        let mut down_bytes = vec![0u8; g.top_k * g.d_model * g.expert_inter * 4];
        let mut weight_bytes = Vec::with_capacity(g.top_k * 4);
        for k in 0..g.top_k {
            let picked = layer_selections.get(k).and_then(|&(expert, weight)| {
                usize::try_from(expert)
                    .ok()
                    .filter(|&e| e < g.n_experts)
                    .map(|e| (e, weight))
            });
            match picked {
                Some((e, weight)) => {
                    rt.write_buffer_bytes(&lw.gate_stage[k], &f32_bytes(&moe.gate[e].data));
                    rt.write_buffer_bytes(&lw.up_stage[k], &f32_bytes(&moe.up[e].data));
                    let off = k * g.d_model * g.expert_inter * 4;
                    down_bytes[off..off + g.d_model * g.expert_inter * 4]
                        .copy_from_slice(&f32_bytes(&moe.down[e].data));
                    weight_bytes.extend_from_slice(&weight.to_le_bytes());
                }
                None => weight_bytes.extend_from_slice(&0.0f32.to_le_bytes()),
            }
        }
        rt.write_buffer_bytes(&lw.down_stage, &down_bytes);
        rt.write_buffer_bytes(&lw.moe_weights, &weight_bytes);
    }
    Ok(())
}

/// Little-endian f32 bytes (staging payloads).
#[cfg(target_os = "macos")]
fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Verify every readable stage output of one committed decode-stack
/// iteration against the CPU oracle
/// ([`crate::cpu_ref::decode_stack_cpu`] — bitwise the real forward)
/// plus the §5.3 sort oracle per layer, and return each layer's
/// unique-expert union `U` (the §7.4 `m_est` input; the daemon folds
/// layer 0's into the EMA, the same quantity the layer-0 slice fed).
/// Called by the daemon after each committed iteration (fail-open: any
/// mismatch latches the loop off) and by the macOS device tests.
///
/// Verified stages per layer (§6 `CB_A` → `CB_B` execution order): the
/// fused q/k/v projections and the squashed β/α, the §5.4
/// post-recurrence GDN state and its output, the out-projection, the
/// `norm_moe` router input, the router logits, the per-slot
/// `silu(gate·h)·(up·h)` intermediate, the weighted `moe_down` output,
/// and the expert-major sort (counts, members, union); then the §5.7
/// embed (bitwise — a pure table copy), the post-stack residual stream
/// and the §5.6 head logits. The stream/logits tolerances are the
/// row-2 relative convention widened to 1e-2: the stream accumulates
/// every layer's residual and the head GEMV reads it (Metal may
/// contract multiply-adds per stage).
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure) — the caller
/// latches the GPU loop off and the CPU forward path continues.
#[cfg(target_os = "macos")]
pub fn verify_stack_outputs(
    rt: &crate::device::MetalRuntime,
    bufs: &StackBuffers,
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_states: &[Vec<f32>],
    selections: &[Vec<(u32, f32)>],
) -> Result<Vec<u32>, String> {
    let geom = StackGeom::from_config(config)?;
    let g = &geom.graph;
    let d = g.d_model;
    let oracle = crate::cpu_ref::decode_stack_cpu(config, weights, token, pre_states, selections)?;
    // 1: the embed dispatch is a pure table-row copy — bitwise. Node 0
    // carries the committed token; further staged nodes read as zero
    // rows (their token slots are u32::MAX, §6 bounds predicate).
    let gpu_embed = rt.read_f32s(&bufs.embed_out, g.nodes * d);
    for (i, &gv) in gpu_embed.iter().enumerate() {
        let want = if i < d { oracle.embed_row[i] } else { 0.0 };
        if gv.to_bits() != want.to_bits() {
            return Err(format!(
                "two-cb embed mismatch at elem {i}: gpu {gv} vs cpu {want}"
            ));
        }
    }
    // 2-9: every layer's GDN attention chain (§5.4), expert block
    // (§5.3), and expert-major sort.
    let mut uniques = Vec::with_capacity(geom.n_layers);
    for l in 0..geom.n_layers {
        let unique = verify_stack_layer_outputs(rt, &bufs.layers[l], g, &oracle.layers[l], l)?;
        uniques.push(unique);
    }
    // 10: the post-stack residual stream and the §5.6 head logits (the
    // stream accumulates every layer's residual; 1e-2 is the widened
    // row-2 relative convention).
    let last = oracle.layers.last().ok_or("two-cb stack: no layers")?;
    let check = |stage: &str, gpu: &[f32], want: &[f32], tol: f64| -> Result<(), String> {
        if gpu.len() != want.len() {
            return Err(format!(
                "two-cb {stage} length {}: gpu {} vs cpu {}",
                stage,
                gpu.len(),
                want.len()
            ));
        }
        for (i, (&gv, &w)) in gpu.iter().zip(want).enumerate() {
            if !stage_close(gv, w, tol) {
                return Err(format!(
                    "two-cb {stage} mismatch at {i}: gpu {gv} vs cpu {w}"
                ));
            }
        }
        Ok(())
    };
    check(
        "post-stack residual stream",
        &rt.read_f32s(&bufs.x, g.nodes * d),
        &last.post_moe,
        1e-2,
    )?;
    check(
        "head logits",
        &rt.read_f32s(&bufs.logits, g.vocab),
        &oracle.logits,
        1e-2,
    )?;
    Ok(uniques)
}

/// Verify one stack layer's stage outputs (§6 `CB_A` → `CB_B`
/// execution order): the fused q/k/v projections and the squashed β/α,
/// the §5.4 post-recurrence GDN state and its output, the
/// out-projection, the `norm_moe` router input, the router logits, the
/// per-slot `silu(gate·h)·(up·h)` intermediate, the weighted
/// `moe_down` output, and the §5.3 expert-major sort (counts, members,
/// unique-expert union). Returns the layer's unique-expert count `U`.
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure).
#[cfg(target_os = "macos")]
fn verify_stack_layer_outputs(
    rt: &crate::device::MetalRuntime,
    lb: &StackLayerBuffers,
    g: &GraphGeom,
    ol: &crate::cpu_ref::StackLayerOracle,
    l: usize,
) -> Result<u32, String> {
    let d = g.d_model;
    let name = |stage: &str| format!("layer {l} {stage}");
    let check = |stage: &str, gpu: &[f32], want: &[f32], tol: f64| -> Result<(), String> {
        if gpu.len() != want.len() {
            return Err(format!(
                "two-cb {stage} length {}: gpu {} vs cpu {}",
                stage,
                gpu.len(),
                want.len()
            ));
        }
        for (i, (&gv, &w)) in gpu.iter().zip(want).enumerate() {
            if !stage_close(gv, w, tol) {
                return Err(format!(
                    "two-cb {stage} mismatch at {i}: gpu {gv} vs cpu {w}"
                ));
            }
        }
        Ok(())
    };
    check(
        &name("q projection"),
        &rt.read_f32s(&lb.q, g.qk_total()),
        &ol.q,
        1e-3,
    )?;
    check(
        &name("k projection"),
        &rt.read_f32s(&lb.k, g.qk_total()),
        &ol.k,
        1e-3,
    )?;
    check(
        &name("v projection"),
        &rt.read_f32s(&lb.v, g.v_total()),
        &ol.v,
        1e-3,
    )?;
    check(
        &name("beta"),
        &rt.read_f32s(&lb.beta, g.gdn.v_heads),
        &ol.beta,
        1e-3,
    )?;
    check(
        &name("alpha"),
        &rt.read_f32s(&lb.alpha, g.gdn.v_heads),
        &ol.alpha,
        1e-3,
    )?;
    check(
        &name("gdn post-state"),
        &rt.read_f32s(&lb.state, g.gdn.state_elems()),
        &ol.post_state,
        1e-3,
    )?;
    check(
        &name("gdn recurrence output"),
        &rt.read_f32s(&lb.gdn_out, g.v_total()),
        &ol.gdn_out,
        1e-3,
    )?;
    check(
        &name("out-projection"),
        &rt.read_f32s(&lb.proj, d),
        &ol.proj,
        1e-3,
    )?;
    // The router input and logits over the true post-attention hidden
    // (the GEMV reassociation tolerance the router checks use).
    check(
        &name("router input"),
        &rt.read_f32s(&lb.normed, d),
        &ol.router_input,
        1e-3,
    )?;
    check(
        &name("router logits"),
        &rt.read_f32s(&lb.router_logits, g.n_experts),
        &ol.router_logits,
        1e-2,
    )?;
    // Per-slot expert compute (§5.3), the weighted reduction, and the
    // §5.3 expert-major sort.
    verify_stack_expert_outputs(rt, lb, g, ol, l)
}

/// Verify one stack layer's §5.3 expert half: the per-slot
/// `silu(gate·h)·(up·h)` intermediate, the weighted expert-major
/// reduction, and the expert-major sort (counts, members,
/// unique-expert union). Returns the layer's unique-expert count `U`.
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure).
#[cfg(target_os = "macos")]
fn verify_stack_expert_outputs(
    rt: &crate::device::MetalRuntime,
    lb: &StackLayerBuffers,
    g: &GraphGeom,
    ol: &crate::cpu_ref::StackLayerOracle,
    l: usize,
) -> Result<u32, String> {
    let d = g.d_model;
    let name = |stage: &str| format!("layer {l} {stage}");
    let check = |stage: &str, gpu: &[f32], want: &[f32], tol: f64| -> Result<(), String> {
        if gpu.len() != want.len() {
            return Err(format!(
                "two-cb {stage} length {}: gpu {} vs cpu {}",
                stage,
                gpu.len(),
                want.len()
            ));
        }
        for (i, (&gv, &w)) in gpu.iter().zip(want).enumerate() {
            if !stage_close(gv, w, tol) {
                return Err(format!(
                    "two-cb {stage} mismatch at {i}: gpu {gv} vs cpu {w}"
                ));
            }
        }
        Ok(())
    };
    let gpu_act = rt.read_f32s(&lb.inter, g.nodes * g.top_k * g.expert_inter);
    for k in 0..g.top_k {
        let slot = &gpu_act[k * g.expert_inter..(k + 1) * g.expert_inter];
        let want = ol.gate_up.get(k).map_or(&[][..], Vec::as_slice);
        check(&name(&format!("moe slot {k}")), slot, want, 1e-3)?;
        if want.is_empty() {
            for (i, &gv) in slot.iter().enumerate() {
                if gv != 0.0 {
                    return Err(format!(
                        "two-cb layer {l} moe slot {k} must be zero (no selection): {i} = {gv}"
                    ));
                }
            }
        }
    }
    // The weighted expert-major reduction.
    check(
        &name("moe output"),
        &rt.read_f32s(&lb.moe_out, d),
        &ol.moe_out,
        1e-3,
    )?;
    // The §5.3 expert-major sort vs the CPU oracle over the staged
    // per-layer selections.
    verify_sort_outputs(
        rt,
        &lb.sel,
        &lb.rows,
        &lb.counts,
        &lb.summary,
        g,
        &format!("layer {l}"),
    )
}
