//! The §6/§5.7 decode graphs of the two-CB iteration lifecycle
//! (§12 Days 9–12 remaining slice: "the rest of the GPU model-graph
//! decode … inside the ICBs").
//!
//! [`build_layer0_graph`] turns the model geometry plus the staged
//! buffers into the two static command lists the §6 loop encodes once
//! (the layer-0 vertical slice); [`build_decode_stack_graph`] carries
//! the **full hybrid stack** — every layer's §5.4 GDN block or §5.5
//! QSA block per the hybrid mask, chained through the shared residual
//! stream, closed by the §5.6 head:
//!
//! - **`CB_A`** (§6.1, no CPU wait): the §5.7 `embed` of the window's
//!   tokens → the **full layer blocks** 0..[`StackGeom::cb_a_layers`].
//! - **`CB_B`** (§6.3, gated by `E`): the remaining full layer blocks
//!   plus the §5.6 head — final `RMSNorm` + `lm_head` into the logits
//!   buffer.
//!
//! A GDN layer block is `RMSNorm` → the five fused GDN in-projections
//! → sigmoid β/α → [`gdn_recurrence`] over the staged pre-step state →
//! out-projection → residual; a QSA layer block is `RMSNorm` → the
//! q/k/v projections → [`qkv_rope_append`] (rope + Q8 append into the
//! staged KV slots) → [`qsa_block_select`] (page scoring) →
//! [`qsa_select_pages`] (top-`SELECT_PAGES` selection, §5.1 barrier
//! split) → [`flash_decode_sparse`] (gathered softmax, Q8 dequant
//! inline) → [`fd_reduce_oproj`] (fused `o_proj` + residual). Every
//! layer closes with the §5.3 expert-major block.
//!
//! Independent dispatchs share one ICB segment (concurrent dispatch);
//! dependent dispatchs start a new segment (`IndirectCommand::
//! barrier_before`, the §5.1 barrier / R5 fallback). Per-model geometry
//! is baked into static params buffers; per-iteration state flows only
//! through the argument-buffer Frame windows (embed: offset 36, sort:
//! offset 4, QSA: offset 48) and the staged buffers — the ICBs are
//! never re-encoded (§5.1, §6.6).
//!
//! The builder is pure over the buffer handles, so the structure tests
//! run on every host against the exact command lists the macOS daemon
//! encodes. Off macOS [`StackBuffers::placeholder`] /
//! [`Layer0Buffers::placeholder`] provide the handle bags; on device
//! the daemon allocates real buffers of the same [`stack_sizes`] /
//! [`layer0_sizes`] geometry.
//!
//! [`gdn_recurrence`]: crate::cpu_ref::gdn_recurrence_cpu
//! [`qkv_rope_append`]: crate::cpu_ref::qkv_rope_append_cpu
//! [`qsa_block_select`]: crate::cpu_ref::qsa_block_select_cpu
//! [`qsa_select_pages`]: crate::cpu_ref::qsa_block_select_cpu
//! [`flash_decode_sparse`]: crate::cpu_ref::flash_decode_sparse_cpu
//! [`fd_reduce_oproj`]: crate::cpu_ref::fd_reduce_oproj_cpu

use crate::device::IndirectCommand;
use crate::two_cb::{EmbedParams, QsaParams, SortParams};
use kestrel_core::GdnGeom;

/// Layer-0 decode-graph geometry (static per model; the window width
/// `nodes` is the staged decode-window size, §7.3). `PartialEq` only —
/// the `RoPE` θ is an `f32` (no `Eq`).
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// QSA layer geometry (§5.5): query heads.
    pub qsa_heads: usize,
    /// QSA KV heads (the GQA group is `qsa_heads / qsa_kv_heads`).
    pub qsa_kv_heads: usize,
    /// QSA head dim.
    pub qsa_head_dim: usize,
    /// Tokens per KV page (§3 64-token pages; the block-select grid).
    pub page_tokens: usize,
    /// Committed KV slots the per-layer QSA KV staging buffers hold
    /// (the config's context bound — the §3 QSA KV pool sizing).
    pub max_slots: usize,
    /// Hybrid mask: bit `l` set = model layer `l` is a QSA layer
    /// ([`kestrel_core::ModelConfig::qsa_layer_mask`]).
    pub qsa_mask: u64,
    /// `RoPE` base frequency θ (§0.3; the `qkv_rope_append` rotation).
    pub rope_theta: f32,
    /// Engram rows gathered per iteration (§4.3 `R` rows/token; the
    /// `engram_fuse` `CB_B` prologue's round count).
    pub engram_r: usize,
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
            qsa_heads: config.qsa_heads,
            qsa_kv_heads: config.qsa_kv_heads,
            qsa_head_dim: config.qsa_head_dim,
            page_tokens: config.page_tokens,
            max_slots: config.max_context,
            qsa_mask: config.qsa_layer_mask,
            engram_r: config.engram_r,
            rope_theta: config.rope_theta,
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

    /// QSA query width (`qsa_heads × qsa_head_dim`).
    #[must_use]
    pub fn qsa_q_total(&self) -> usize {
        self.qsa_heads * self.qsa_head_dim
    }

    /// QSA K (or V) width per token (`qsa_kv_heads × qsa_head_dim`).
    #[must_use]
    pub fn qsa_kv_half(&self) -> usize {
        self.qsa_kv_heads * self.qsa_head_dim
    }

    /// Q8A32 scale groups per QSA KV slot.
    #[must_use]
    pub fn qsa_kv_groups(&self) -> usize {
        self.qsa_kv_half().div_ceil(32)
    }

    /// KV pages the staging buffers hold (the block-select grid bound).
    #[must_use]
    pub fn qsa_npages_max(&self) -> usize {
        self.max_slots.div_ceil(self.page_tokens.max(1))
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
        arg: 96,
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
/// stack, Days 9–12 remaining slice). The stack carries **hybrid
/// geometries**: every layer is the §5.4 GDN block or the §5.5 QSA
/// block per the hybrid mask, and the §5.6 head closes the stack —
/// the two-CB loop attaches for the plan's real 30×GDN + 10×QSA shape.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StackGeom {
    /// Per-layer decode geometry (§5.4/§5.3/§5.5).
    pub graph: GraphGeom,
    /// Model layer count (GDN or QSA per the hybrid mask).
    pub n_layers: usize,
}

impl StackGeom {
    /// Geometry of `config` for the decode-stack graph.
    ///
    /// # Errors
    /// A QSA KV width that is not a multiple of 32 (the in-kernel Q8A32
    /// quantize reduces one 32-lane threadgroup per scale group — the
    /// store's grouping requires the slot width to divide evenly), or a
    /// config that fails structural validation.
    pub fn from_config(config: &kestrel_core::ModelConfig) -> Result<Self, String> {
        config
            .validate()
            .map_err(|e| format!("decode-stack graph: {e}"))?;
        let half = config.qsa_kv_heads * config.qsa_head_dim;
        if config.n_qsa_layers != 0 && half % 32 != 0 {
            return Err(format!(
                "decode-stack graph: QSA KV width {half} is not a multiple of \
                 32; the in-kernel Q8A32 quantize needs whole scale groups"
            ));
        }
        Ok(Self {
            graph: GraphGeom::from_config(config),
            n_layers: config.n_layers,
        })
    }

    /// Layers `CB_A` carries (§6 diagram: embed · L0–1 — the first
    /// **full** layer blocks; `CB_B` carries layers 2..N + head, §6.3).
    #[must_use]
    pub fn cb_a_layers(&self) -> usize {
        stack_cb_a_boundary(self.n_layers)
    }

    /// Whether model layer `layer` is a QSA layer (the hybrid mask).
    #[must_use]
    pub fn is_qsa_layer(&self, layer: usize) -> bool {
        layer < 64 && (self.graph.qsa_mask >> layer) & 1 == 1
    }
}

/// The `CB_A`/`CB_B` layer boundary (§6 diagram: `CB_A` = embed + layers
/// 0..1, `CB_B` = the rest + head). Shared by the graph builder and the
/// CPU oracle so the §6.3 `engram_fuse` prologue sits at the same seam
/// on both sides.
#[must_use]
pub fn stack_cb_a_boundary(n_layers: usize) -> usize {
    n_layers.min(2)
}

/// Byte sizes of one stack GDN layer's buffers (the layer-0 set minus
/// the shared embed/stream buffers — those live once on
/// [`StackBuffers`]).
pub type StackLayerSizes = Layer0Sizes;

/// Byte sizes of one stack QSA layer's buffers (§5.5): the four QSA
/// weight matrices, the projection/attention scratch, the staged Q8 KV
/// slots + per-page selection state, and the §5.3 expert scratch (the
/// same shape a GDN layer's expert half uses).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QsaLayerSizes {
    /// QSA weight matrices (`wq`/`wk`/`wv` projections, `wo` out-proj).
    pub wq: usize,
    /// `wk` (`kv_half × d_model`).
    pub wk: usize,
    /// `wv` (`kv_half × d_model`).
    pub wv: usize,
    /// `wo` (`d_model × q_total`).
    pub wo: usize,
    /// Norm gains (`d_model` f32; `norm_attn` and `norm_moe`).
    pub norm: usize,
    /// Layer router weights (`n_experts × d_model` f32).
    pub router_w: usize,
    /// Shared `RMSNorm` scratch (the `norm_attn` and `norm_moe`
    /// outputs sequence through it).
    pub normed: usize,
    /// q projection (`nodes × q_total`).
    pub q: usize,
    /// k projection (`nodes × kv_half`).
    pub k: usize,
    /// v projection (`nodes × kv_half`).
    pub v: usize,
    /// `RoPE`'d q (`nodes × q_total`).
    pub q_rope: usize,
    /// Attention output (`nodes × q_total`).
    pub attn_out: usize,
    /// Staged Q8 K slots (`max_slots × kv_half` bytes; slot `kv_len`
    /// is the self slot the `qkv_rope_append` dispatch writes).
    pub k_q8: usize,
    /// Per-slot Q8 scales (`max_slots × groups` f32).
    pub kv_scales: usize,
    /// Per-page running K sums (`npages_max × kv_half` f32).
    pub page_k_sum: usize,
    /// Committed slot count per page (`npages_max` u32).
    pub page_counts: usize,
    /// Page scores (`npages_max` f32).
    pub scores: usize,
    /// Selected page ids (`SELECT_PAGES` u32).
    pub sel_pages: usize,
    /// Layer router logits (`n_experts` f32).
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
}

impl QsaLayerSizes {
    /// Per-slot staging buffer size (gate/up matrices, f32 bytes).
    #[must_use]
    pub fn slot(&self) -> usize {
        self.gate_up_slot
    }
}

/// Byte sizes of every decode-stack buffer for `geom` (shared buffers
/// plus the per-layer GDN and QSA size sets).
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
    /// §9 mask row (`vocab` bits — one 74 KB-class row, the grammar
    /// allowed-set the masked head/sampler read per iteration).
    pub mask_row: usize,
    /// §9 argmax pass-1 partials: one max per 256-token chunk (f32).
    pub argmax_max: usize,
    /// §9 argmax pass-1 partials: one row index per chunk (u32).
    pub argmax_idx: usize,
    /// §9 argmax slot: the reduced first-strict-maximum row (u32).
    pub argmax_out: usize,
    /// §6.3 engram staging: gathered rows (`R × d_model` f32) the `CB_B`
    /// prologue reads.
    pub engram_table: usize,
    /// §6.3 engram staging: one slot index per round (`R` u32).
    pub engram_hashes: usize,
    /// §6.3 engram staging: one gain scale per round (`R` f32).
    pub engram_scales: usize,
    /// Per-GDN-layer buffer sizes (one bag per GDN layer, ordinal order).
    pub gdn_layer: StackLayerSizes,
    /// Per-QSA-layer buffer sizes (one bag per QSA layer, ordinal order).
    pub qsa_layer: QsaLayerSizes,
}

/// §9 masked-row argmax chunking: the pass-1 kernel scans
/// [`HEAD_ARGMAX_CHUNK`]-token chunks (one thread per chunk), pass 2
/// combines the partials — the chunk count is baked geometry (§5.1, the
/// ICB never re-encodes).
pub const HEAD_ARGMAX_CHUNK: usize = 256;

/// Byte sizes of every decode-stack buffer for `geom` (4 bytes per f32,
/// 1 byte per Q8 slot element).
#[must_use]
pub fn stack_sizes(geom: &StackGeom) -> StackSizes {
    let g = &geom.graph;
    let f = |elems: usize| elems * 4;
    let kv_half = g.qsa_kv_half();
    let groups = g.qsa_kv_groups();
    let npages = g.qsa_npages_max();
    // §9 argmax chunking: 256-token chunks, one partial per chunk.
    let chunks = g.vocab.div_ceil(HEAD_ARGMAX_CHUNK);
    StackSizes {
        arg: 96,
        token: f(g.nodes),
        embed_table: f(g.vocab * g.d_model),
        embed_out: f(g.nodes * g.d_model),
        x: f(g.nodes * g.d_model),
        final_norm: f(g.d_model),
        lm_head: f(g.vocab * g.d_model),
        logits: f(g.vocab),
        normed_head: f(g.nodes * g.d_model),
        mask_row: g.vocab.div_ceil(64) * 8,
        argmax_max: chunks * 4,
        argmax_idx: chunks * 4,
        argmax_out: 4,
        engram_table: f(g.engram_r * g.d_model),
        engram_hashes: f(g.engram_r),
        engram_scales: f(g.engram_r),
        gdn_layer: layer0_sizes(g),
        qsa_layer: QsaLayerSizes {
            wq: f(g.qsa_q_total() * g.d_model),
            wk: f(kv_half * g.d_model),
            wv: f(kv_half * g.d_model),
            wo: f(g.d_model * g.qsa_q_total()),
            norm: f(g.d_model),
            router_w: f(g.n_experts * g.d_model),
            normed: f(g.nodes * g.d_model),
            q: f(g.nodes * g.qsa_q_total()),
            k: f(g.nodes * kv_half),
            v: f(g.nodes * kv_half),
            q_rope: f(g.nodes * g.qsa_q_total()),
            attn_out: f(g.nodes * g.qsa_q_total()),
            k_q8: g.max_slots * kv_half,
            kv_scales: f(g.max_slots * groups),
            page_k_sum: f(npages * kv_half),
            page_counts: npages * 4,
            scores: f(npages),
            sel_pages: kestrel_core::forward::SELECT_PAGES * 4,
            router_logits: f(g.n_experts),
            sel: g.nodes * g.top_k * core::mem::size_of::<crate::RouteSel>(),
            rows: (g.n_experts + 1) * g.nodes * core::mem::size_of::<crate::RouteMember>(),
            counts: (g.n_experts + 1) * 4,
            summary: 4,
            inter: f(g.nodes * g.top_k * g.expert_inter),
            gate_up_slot: f(g.expert_inter * g.d_model),
            down_stage: f(g.top_k * g.d_model * g.expert_inter),
            moe_weights: f(g.top_k),
            moe_out: f(g.nodes * g.d_model),
        },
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

/// One stack QSA layer's buffer handles (§5.5): the four QSA weight
/// matrices, gains, router weights, the projection/attention scratch,
/// the staged Q8 KV slots + per-page selection state, and the §5.3
/// expert scratch — the exact [`stack_sizes`] geometry the static ICB
/// slots bind.
#[derive(Debug, Clone)]
pub struct QsaLayerBuffers {
    pub wq: crate::GpuBuffer,
    pub wk: crate::GpuBuffer,
    pub wv: crate::GpuBuffer,
    pub wo: crate::GpuBuffer,
    pub norm_attn: crate::GpuBuffer,
    pub norm_moe: crate::GpuBuffer,
    pub router_w: crate::GpuBuffer,
    pub normed: crate::GpuBuffer,
    pub q: crate::GpuBuffer,
    pub k: crate::GpuBuffer,
    pub v: crate::GpuBuffer,
    pub q_rope: crate::GpuBuffer,
    pub attn_out: crate::GpuBuffer,
    /// Staged Q8 K slots (slot `kv_len` = the self slot the
    /// `qkv_rope_append` dispatch writes).
    pub k_q8: crate::GpuBuffer,
    pub k_scales: crate::GpuBuffer,
    pub v_q8: crate::GpuBuffer,
    pub v_scales: crate::GpuBuffer,
    pub page_k_sum: crate::GpuBuffer,
    pub page_counts: crate::GpuBuffer,
    pub scores: crate::GpuBuffer,
    pub sel_pages: crate::GpuBuffer,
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
    /// §9 mask row: the grammar allowed-set the masked head and fused
    /// sampler read per iteration (the daemon stages the active DFA
    /// state's row; zeroed = unconstrained, every bit set is required
    /// for a full row anyway).
    pub mask_row: crate::GpuBuffer,
    /// §9 argmax pass-1 partials: per-chunk max (f32) and row index
    /// (u32), reduced by pass 2 into [`StackBuffers::argmax_out`].
    pub argmax_max: crate::GpuBuffer,
    pub argmax_idx: crate::GpuBuffer,
    /// §9 argmax slot: the reduced first-strict-maximum row id (u32) —
    /// the device counterpart the per-iteration verify checks against
    /// the host sampler.
    pub argmax_out: crate::GpuBuffer,
    /// §6.3 engram staging: the gap-thread gather's rows (`engram_fuse`
    /// table), slot indices and gains — zero-staged when the iteration
    /// gathers nothing (the fuse is then a no-op: rounds read 0 rows).
    pub engram_table: crate::GpuBuffer,
    pub engram_hashes: crate::GpuBuffer,
    pub engram_scales: crate::GpuBuffer,
    /// One GDN-layer bag per GDN layer, ordinal order.
    pub gdn_layers: Vec<StackLayerBuffers>,
    /// One QSA-layer bag per QSA layer, ordinal order.
    pub qsa_layers: Vec<QsaLayerBuffers>,
}

#[cfg(not(target_os = "macos"))]
impl QsaLayerBuffers {
    /// Zeroed per-layer handle bag of the [`QsaLayerSizes`] geometry
    /// (off-macOS `GpuBuffer` is a byte placeholder; no device ever
    /// binds these).
    #[must_use]
    pub fn placeholder(geom: &GraphGeom) -> Self {
        let s = qsa_sizes(geom);
        let z = |n: usize| vec![0u8; n];
        Self {
            wq: z(s.wq),
            wk: z(s.wk),
            wv: z(s.wv),
            wo: z(s.wo),
            norm_attn: z(s.norm),
            norm_moe: z(s.norm),
            router_w: z(s.router_w),
            normed: z(s.normed),
            q: z(s.q),
            k: z(s.k),
            v: z(s.v),
            q_rope: z(s.q_rope),
            attn_out: z(s.attn_out),
            k_q8: z(s.k_q8),
            k_scales: z(s.kv_scales),
            v_q8: z(s.k_q8),
            v_scales: z(s.kv_scales),
            page_k_sum: z(s.page_k_sum),
            page_counts: z(s.page_counts),
            scores: z(s.scores),
            sel_pages: z(s.sel_pages),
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

/// [`QsaLayerSizes`] of one QSA layer for `geom` (the per-layer slice
/// of [`stack_sizes`], exposed for the placeholder bags).
#[must_use]
pub fn qsa_sizes(geom: &GraphGeom) -> QsaLayerSizes {
    let g = StackGeom {
        graph: *geom,
        n_layers: 1,
    };
    stack_sizes(&g).qsa_layer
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
    /// stack (off-macOS `GpuBuffer` is a byte placeholder): one GDN bag
    /// per GDN layer and one QSA bag per QSA layer, ordinal order.
    #[must_use]
    pub fn placeholder(geom: &StackGeom) -> Self {
        let s = stack_sizes(geom);
        let n_gdn = geom.n_layers - count_qsa(geom);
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
            mask_row: vec![0u8; s.mask_row],
            argmax_max: vec![0u8; s.argmax_max],
            argmax_idx: vec![0u8; s.argmax_idx],
            argmax_out: vec![0u8; s.argmax_out],
            engram_table: vec![0u8; s.engram_table],
            engram_hashes: vec![0u8; s.engram_hashes],
            engram_scales: vec![0u8; s.engram_scales],
            gdn_layers: (0..n_gdn)
                .map(|_| StackLayerBuffers::placeholder(&geom.graph))
                .collect(),
            qsa_layers: (0..count_qsa(geom))
                .map(|_| QsaLayerBuffers::placeholder(&geom.graph))
                .collect(),
        }
    }
}

/// Number of QSA layers in the stack geometry (hybrid-mask popcount
/// over the model's layer span). Off-macOS only: the on-device
/// allocator walks the hybrid mask directly.
#[cfg(not(target_os = "macos"))]
fn count_qsa(geom: &StackGeom) -> usize {
    let span = if geom.n_layers >= 128 {
        u128::MAX
    } else {
        (1u128 << geom.n_layers) - 1
    };
    usize::try_from((u128::from(geom.graph.qsa_mask) & span).count_ones()).unwrap_or(0)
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

/// `HeadMatStatic{rows, cols}` — the §5.6 head pair's GEMV geometry.
fn head_mat_params(rows: usize, cols: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&u32::try_from(rows).unwrap_or(u32::MAX).to_le_bytes());
    b.extend_from_slice(&u32::try_from(cols).unwrap_or(u32::MAX).to_le_bytes());
    b
}

/// `HeadArgStatic{n, chunks}` — the §9 masked-row argmax pair's
/// reduction geometry (chunk width [`HEAD_ARGMAX_CHUNK`]).
fn head_arg_params(n: usize, chunks: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(8);
    b.extend_from_slice(&u32::try_from(n).unwrap_or(u32::MAX).to_le_bytes());
    b.extend_from_slice(&u32::try_from(chunks).unwrap_or(u32::MAX).to_le_bytes());
    b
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
    /// GDN-layer bag view for GDN-layer `ordinal` (count of GDN layers
    /// below it in the model stack).
    fn gdn_layer_bufs(&self, geom: &StackGeom, model_layer: usize) -> LayerBufs<'_> {
        let ordinal = (0..model_layer).filter(|&i| !geom.is_qsa_layer(i)).count();
        let l = &self.gdn_layers[ordinal];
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

/// The §5.3 expert-block bindings every layer kind shares (the `MoE`
/// scratch the `route_select_sort` → `moe_gate_up_silu` → `moe_down` →
/// residual chain sequences through) plus the residual stream.
struct ExpertBufs<'a> {
    normed: &'a crate::GpuBuffer,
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
    x: &'a crate::GpuBuffer,
    arg: &'a crate::GpuBuffer,
}

impl LayerBufs<'_> {
    fn expert(&self) -> ExpertBufs<'_> {
        ExpertBufs {
            normed: self.normed,
            sel: self.sel,
            rows: self.rows,
            counts: self.counts,
            summary: self.summary,
            inter: self.inter,
            gate_stage: self.gate_stage,
            up_stage: self.up_stage,
            down_stage: self.down_stage,
            moe_weights: self.moe_weights,
            moe_out: self.moe_out,
            x: self.x,
            arg: self.arg,
        }
    }
}

/// The shared post-attention router prelude of every layer block:
/// `RMSNorm` over the `norm_moe` gains → the layer's router projection
/// over the true post-attention input (§5.3).
fn router_prelude(
    geom: &GraphGeom,
    x: &crate::GpuBuffer,
    norm_moe: &crate::GpuBuffer,
    normed: &crate::GpuBuffer,
    router_w: &crate::GpuBuffer,
    router_logits: &crate::GpuBuffer,
) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let nodes = geom.nodes;
    let mut block = Vec::with_capacity(2);
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![x.clone(), norm_moe.clone(), normed.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    let mut cmd = IndirectCommand::new(
        "dense_gemv",
        vec![router_w.clone(), normed.clone(), router_logits.clone()],
        mat_params(geom.n_experts, d),
        nodes * geom.n_experts,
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

/// Borrowed view of one QSA layer's buffer handles (§5.5 block + §5.3
/// expert block) — the bindings [`qsa_block`] sequences through.
struct QsaBufs<'a> {
    wq: &'a crate::GpuBuffer,
    wk: &'a crate::GpuBuffer,
    wv: &'a crate::GpuBuffer,
    wo: &'a crate::GpuBuffer,
    norm_attn: &'a crate::GpuBuffer,
    norm_moe: &'a crate::GpuBuffer,
    router_w: &'a crate::GpuBuffer,
    normed: &'a crate::GpuBuffer,
    q: &'a crate::GpuBuffer,
    k: &'a crate::GpuBuffer,
    v: &'a crate::GpuBuffer,
    q_rope: &'a crate::GpuBuffer,
    attn_out: &'a crate::GpuBuffer,
    k_q8: &'a crate::GpuBuffer,
    k_scales: &'a crate::GpuBuffer,
    v_q8: &'a crate::GpuBuffer,
    v_scales: &'a crate::GpuBuffer,
    page_k_sum: &'a crate::GpuBuffer,
    page_counts: &'a crate::GpuBuffer,
    scores: &'a crate::GpuBuffer,
    sel_pages: &'a crate::GpuBuffer,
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
    x: &'a crate::GpuBuffer,
    arg: &'a crate::GpuBuffer,
}

impl QsaBufs<'_> {
    fn expert(&self) -> ExpertBufs<'_> {
        ExpertBufs {
            normed: self.normed,
            sel: self.sel,
            rows: self.rows,
            counts: self.counts,
            summary: self.summary,
            inter: self.inter,
            gate_stage: self.gate_stage,
            up_stage: self.up_stage,
            down_stage: self.down_stage,
            moe_weights: self.moe_weights,
            moe_out: self.moe_out,
            x: self.x,
            arg: self.arg,
        }
    }
}

impl StackBuffers {
    /// QSA-layer bag view for QSA-layer `model_layer` (count of QSA
    /// layers below it in the model stack).
    fn qsa_layer_bufs(&self, geom: &StackGeom, model_layer: usize) -> QsaBufs<'_> {
        let ordinal = (0..model_layer).filter(|&i| geom.is_qsa_layer(i)).count();
        let l = &self.qsa_layers[ordinal];
        QsaBufs {
            wq: &l.wq,
            wk: &l.wk,
            wv: &l.wv,
            wo: &l.wo,
            norm_attn: &l.norm_attn,
            norm_moe: &l.norm_moe,
            router_w: &l.router_w,
            normed: &l.normed,
            q: &l.q,
            k: &l.k,
            v: &l.v,
            q_rope: &l.q_rope,
            attn_out: &l.attn_out,
            k_q8: &l.k_q8,
            k_scales: &l.k_scales,
            v_q8: &l.v_q8,
            v_scales: &l.v_scales,
            page_k_sum: &l.page_k_sum,
            page_counts: &l.page_counts,
            scores: &l.scores,
            sel_pages: &l.sel_pages,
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

/// `QsaAppendParams{q_total, kv_half, head_dim, theta}` — the
/// `qkv_rope_append` geometry (theta as native f32 bits).
fn qsa_append_params(geom: &GraphGeom) -> Vec<u8> {
    let mut b = Vec::with_capacity(16);
    for v in [geom.qsa_q_total(), geom.qsa_kv_half(), geom.qsa_head_dim] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b.extend_from_slice(&geom.rope_theta.to_bits().to_le_bytes());
    b
}

/// `QsaSelectParams{heads, kv_heads, head_dim, page_tokens}` — the
/// `qsa_block_select` geometry.
fn qsa_select_params(geom: &GraphGeom) -> Vec<u8> {
    let mut b = Vec::with_capacity(16);
    for v in [
        geom.qsa_heads,
        geom.qsa_kv_heads,
        geom.qsa_head_dim,
        geom.page_tokens,
    ] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// `QsaSelArgs{sel_pages, npages_max, page_tokens}` — the
/// `qsa_select_pages` geometry.
fn qsa_sel_args_params(geom: &GraphGeom) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [
        kestrel_core::forward::SELECT_PAGES,
        geom.qsa_npages_max(),
        geom.page_tokens,
    ] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// `QsaFlashParams{heads, kv_heads, head_dim, page_tokens, sel_pages}`
/// — the `flash_decode_sparse` geometry.
fn qsa_flash_params(geom: &GraphGeom) -> Vec<u8> {
    let mut b = Vec::with_capacity(20);
    for v in [
        geom.qsa_heads,
        geom.qsa_kv_heads,
        geom.qsa_head_dim,
        geom.page_tokens,
        kestrel_core::forward::SELECT_PAGES,
    ] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// `FdReduceParams{q_total, d_model, mode}` — the `fd_reduce_oproj`
/// geometry (`mode 1` = layer 0 initializes the stream from the
/// pristine embed row).
fn fd_reduce_params(geom: &GraphGeom, mode: u32) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [geom.qsa_q_total(), geom.d_model, usize::from(mode != 0)] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// One QSA layer's §5.5 attention block over `stream` (the layer's
/// residual-stream input): `RMSNorm` over the `norm_attn` gains → the
/// q/k/v projections → [`qkv_rope_append`] (rope at the Frame's QSA
/// window position + Q8 append into the staged KV slots) →
/// [`qsa_block_select`] (page scoring over the staged per-page K sums)
/// → [`qsa_select_pages`] (top-`SELECT_PAGES` selection behind a §5.1
/// barrier) → [`flash_decode_sparse`] (gathered softmax attention, Q8
/// dequant inline) → [`fd_reduce_oproj`] (fused `o_proj` + residual into
/// the stream), then the shared §5.3 router prelude. The three dynamic
/// kernels bind the argument buffer at the Frame's QSA window (offset
/// 48) — the ICB is never re-encoded (§5.1, §6.6).
///
/// [`qkv_rope_append`]: crate::cpu_ref::qkv_rope_append_cpu
/// [`qsa_block_select`]: crate::cpu_ref::qsa_block_select_cpu
/// [`qsa_select_pages`]: crate::cpu_ref::qsa_block_select_cpu
/// [`flash_decode_sparse`]: crate::cpu_ref::flash_decode_sparse_cpu
/// [`fd_reduce_oproj`]: crate::cpu_ref::fd_reduce_oproj_cpu
fn qsa_attention_commands(
    geom: &GraphGeom,
    qb: &QsaBufs<'_>,
    stream: &crate::GpuBuffer,
    embed_out: Option<&crate::GpuBuffer>,
) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let nodes = geom.nodes;
    let (q_total, kv_half) = (geom.qsa_q_total(), geom.qsa_kv_half());
    let mut block = Vec::with_capacity(9);
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![stream.clone(), qb.norm_attn.clone(), qb.normed.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    // The three projections read the shared normed buffer and write
    // disjoint outputs — mutually independent (one segment).
    for (w, out, rows) in [
        (qb.wq, qb.q, q_total),
        (qb.wk, qb.k, kv_half),
        (qb.wv, qb.v, kv_half),
    ] {
        let mut cmd = IndirectCommand::new(
            "dense_gemv",
            vec![w.clone(), qb.normed.clone(), out.clone()],
            mat_params(rows, d),
            nodes * rows,
            32,
        );
        cmd.barrier_before = true;
        block.push(cmd);
    }
    block.extend(qsa_dynamic_kernel_commands(geom, qb));
    // §5.5 fd_reduce_oproj: fused `o_proj` + residual into the stream
    // (mode 1 for a QSA layer 0: initialize from the pristine embed
    // row — the same primitive the GDN path's mtp_block covers).
    let embed_buf = embed_out.unwrap_or(qb.x);
    let mut cmd = IndirectCommand::new(
        "fd_reduce_oproj",
        vec![
            qb.attn_out.clone(),
            qb.wo.clone(),
            qb.x.clone(),
            embed_buf.clone(),
        ],
        fd_reduce_params(geom, u32::from(embed_out.is_some())),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    block.push(cmd);
    block
}

/// The four §5.5 dispatches that consume per-iteration state through
/// the Frame's QSA window (offset 48): `qkv_rope_append` (rope + Q8
/// append into the staged KV slots), `qsa_block_select` (page scoring),
/// `qsa_select_pages` (top-`SELECT_PAGES` selection) and
/// `flash_decode_sparse` (gathered softmax attention, Q8 dequant
/// inline) — each behind a §5.1 barrier, static params baked, the ICB
/// never re-encoded (§5.1, §6.6).
fn qsa_dynamic_kernel_commands(geom: &GraphGeom, qb: &QsaBufs<'_>) -> Vec<IndirectCommand> {
    let mut block = Vec::with_capacity(4);
    // One 32-thread threadgroup per K group, per V group, then the q
    // elements; params window = the Frame's QSA window.
    let append_tgs = 2 * (geom.qsa_kv_half() / 32) + geom.qsa_q_total().div_ceil(32);
    let cmd = IndirectCommand::with_arg_offset(
        "qkv_rope_append",
        vec![
            qb.q.clone(),
            qb.k.clone(),
            qb.v.clone(),
            qb.q_rope.clone(),
            qb.k_q8.clone(),
            qb.k_scales.clone(),
            qb.v_q8.clone(),
            qb.v_scales.clone(),
            qb.arg.clone(),
        ],
        QsaParams::FRAME_OFFSET,
        qsa_append_params(geom),
        append_tgs * 32,
        32,
        true,
    );
    block.push(cmd);
    // One thread per logical page scores q · ΣK / count over the staged
    // per-page K sums + the self slot.
    let cmd = IndirectCommand::with_arg_offset(
        "qsa_block_select",
        vec![
            qb.q_rope.clone(),
            qb.page_k_sum.clone(),
            qb.page_counts.clone(),
            qb.k_q8.clone(),
            qb.k_scales.clone(),
            qb.scores.clone(),
            qb.arg.clone(),
        ],
        QsaParams::FRAME_OFFSET,
        qsa_select_params(geom),
        geom.qsa_npages_max(),
        32,
        true,
    );
    block.push(cmd);
    // One thread rescans the scores behind a §5.1 barrier (the
    // block-select split).
    let cmd = IndirectCommand::with_arg_offset(
        "qsa_select_pages",
        vec![
            qb.scores.clone(),
            qb.page_counts.clone(),
            qb.sel_pages.clone(),
            qb.arg.clone(),
        ],
        QsaParams::FRAME_OFFSET,
        qsa_sel_args_params(geom),
        32,
        32,
        true,
    );
    block.push(cmd);
    // One thread per q-head over the selected pages + self.
    let cmd = IndirectCommand::with_arg_offset(
        "flash_decode_sparse",
        vec![
            qb.q_rope.clone(),
            qb.k_q8.clone(),
            qb.k_scales.clone(),
            qb.v_q8.clone(),
            qb.v_scales.clone(),
            qb.sel_pages.clone(),
            qb.page_counts.clone(),
            qb.attn_out.clone(),
            qb.arg.clone(),
        ],
        QsaParams::FRAME_OFFSET,
        qsa_flash_params(geom),
        geom.qsa_heads,
        32,
        true,
    );
    block.push(cmd);
    block
}

/// One QSA layer's full block (§5.5 attention + §5.3 router prelude +
/// §5.3 expert block) over the shared residual stream.
fn qsa_block(
    geom: &GraphGeom,
    qb: &QsaBufs<'_>,
    stream: &crate::GpuBuffer,
    embed_out: Option<&crate::GpuBuffer>,
    sort_barrier: bool,
) -> Vec<IndirectCommand> {
    let mut block = qsa_attention_commands(geom, qb, stream, embed_out);
    block.extend(router_prelude(
        geom,
        qb.x,
        qb.norm_moe,
        qb.normed,
        qb.router_w,
        qb.router_logits,
    ));
    block.extend(expert_block(geom, &qb.expert(), sort_barrier));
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
fn expert_block(geom: &GraphGeom, b: &ExpertBufs<'_>, sort_barrier: bool) -> Vec<IndirectCommand> {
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

/// `EngramParams{d, rounds, rows}` — the §6.3 `engram_fuse` `CB_B`
/// prologue geometry (static: `R` staged rows of `d_model` per
/// iteration; dynamic state rides the staged buffers, §5.1).
fn engram_params_bytes(d: usize, rounds: usize, rows: usize) -> Vec<u8> {
    let mut b = Vec::with_capacity(12);
    for v in [d, rounds, rows] {
        b.extend_from_slice(&u32::try_from(v).unwrap_or(u32::MAX).to_le_bytes());
    }
    b
}

/// The §6.3 `CB_B` prologue: `engram_fuse` gates the gap-thread-gathered
/// rows into the stream before layer 2's block. Static params; the
/// dynamic rows/indices/scales ride the staged buffers. `barrier_before`
/// orders it after `CB_A`'s layer segments (§5.1, R5).
fn engram_fuse_command(g: &GraphGeom, b: &StackBuffers) -> IndirectCommand {
    let mut cmd = IndirectCommand::new(
        "engram_fuse",
        vec![
            b.engram_table.clone(),
            b.engram_hashes.clone(),
            b.engram_scales.clone(),
            b.x.clone(),
        ],
        engram_params_bytes(g.d_model, g.engram_r, g.engram_r),
        g.d_model,
        32,
    );
    cmd.barrier_before = true;
    cmd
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

/// Encode the layer-0 decode graph: (`CB_A` prologue, `CB_B` layers) as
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
    (prologue, expert_block(geom, &lb.expert(), false))
}

/// Encode the §6 decode-stack graph (Days 9–12 remaining slice, the
/// rest of the layer stack + head inside the ICBs):
/// (`CB_A`, `CB_B`) as static [`IndirectCommand`] lists over the §6
/// diagram's split —
///
/// - **`CB_A`** (§6.1, no CPU wait): the §5.7 `embed` of the staged
///   window plus the **full** blocks of layers 0..[`StackGeom::
///   cb_a_layers`] (§5.4 GDN attention chain **or** §5.5 QSA block per
///   the hybrid mask → §5.3 expert block, chained through the shared
///   residual stream so layer 1 consumes layer 0's post-MoE stream).
/// - **`CB_B`** (§6.3, gated by `E`): the full blocks of layers
///   `cb_a_layers()..n_layers`, then the §5.6 head — final `RMSNorm` +
///   `lm_head` into the logits buffer.
///
/// Independent dispatchs share one ICB segment (concurrent dispatch);
/// dependent dispatchs start a new segment (`IndirectCommand::
/// barrier_before`, the §5.1 barrier / R5 fallback). Per-layer GDN
/// state flows through the per-layer `state` buffers (staged pre-step,
/// updated in place by each layer's recurrence) and per-QSA-layer KV
/// through the staged Q8 slots (the self slot appended in-graph by
/// `qkv_rope_append`); per-iteration dynamic state flows only through
/// the argument-buffer Frame windows (embed: offset 36, sort: offset 4,
/// QSA: offset 48) and the staged buffers — the ICBs are never
/// re-encoded (§5.1, §6.6).
///
/// The builder is pure over the buffer handles, so the structure tests
/// run on every host against the exact command lists the macOS daemon
/// encodes (the `row3_layer_stack` GDN pins and the `row3_hybrid_stack`
/// hybrid pins).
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
        let stream = if l == 0 { &b.embed_out } else { &b.x };
        let embed_out = if l == 0 { Some(&b.embed_out) } else { None };
        if geom.is_qsa_layer(l) {
            let qb = b.qsa_layer_bufs(geom, l);
            cb_a.extend(qsa_block(g, &qb, stream, embed_out, true));
        } else {
            let lb = b.gdn_layer_bufs(geom, l);
            cb_a.extend(attn_block(g, &lb, stream, embed_out));
            cb_a.extend(expert_block(g, &lb.expert(), true));
        }
    }
    // §6.3: `CB_B` begins with the `engram_fuse` prologue (after the
    // encodeWaitForEvent(E) the submit encodes) — the gather's rows gate
    // into the stream before layer 2's block.
    let mut cb_b = vec![engram_fuse_command(g, b)];
    for l in split..geom.n_layers {
        if geom.is_qsa_layer(l) {
            let qb = b.qsa_layer_bufs(geom, l);
            cb_b.extend(qsa_block(g, &qb, &b.x, None, true));
        } else {
            let lb = b.gdn_layer_bufs(geom, l);
            cb_b.extend(attn_block(g, &lb, &b.x, None));
            cb_b.extend(expert_block(g, &lb.expert(), true));
        }
    }
    // §5.6 head + §9 fused sampler (Days 21–23): the head tail closes
    // `CB_B` — see [`head_tail_commands`].
    cb_b.extend(head_tail_commands(b, g));
    (cb_a, cb_b)
}

/// The §5.6 head tail (Days 21–23) every decode-stack `CB_B` closes
/// with: final `RMSNorm` over the post-stack stream, then the head pair +
/// fused sampler. `lm_head_full` runs the full distribution (free-text
/// spans); `lm_head_masked` computes logits only for the grammar
/// allowed-set's rows — the §9 mask bit gates every weight-row read,
/// kilobytes instead of ≈190 MB. The pair is mutually exclusive by the
/// Frame's head window (offset 80: armed = masked, unarmed = full), so
/// the two dispatches share one ICB segment — exactly one of them
/// writes the logits buffer. `sample_mask` applies the §9 fused bitmask
/// AND behind a §5.1 barrier (disallowed → -inf, coherent under both
/// arms), then the `sample_argmax_part`/`sample_argmax_final` pair
/// reduces the post-mask logits to the §9 masked-row argmax (first
/// strict maximum) into the argmax slot.
///
/// The builder is pure over the buffer handles, so the structure tests
/// run on every host against the exact command list the macOS daemon
/// encodes; the device test pins the kernels the commands encode.
#[must_use]
pub fn head_tail_commands(b: &StackBuffers, g: &GraphGeom) -> Vec<IndirectCommand> {
    let head_window = crate::two_cb::HeadWindow::FRAME_OFFSET;
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![b.x.clone(), b.final_norm.clone(), b.normed_head.clone()],
        vec_params(g.d_model),
        g.nodes * g.d_model,
        32,
    );
    cmd.barrier_before = true;
    let mut cmds = vec![cmd];
    cmds.push(IndirectCommand::with_arg_offset(
        "lm_head_full",
        vec![
            b.lm_head.clone(),
            b.normed_head.clone(),
            b.logits.clone(),
            b.arg.clone(),
        ],
        head_window,
        head_mat_params(g.vocab, g.d_model),
        g.nodes * g.vocab,
        32,
        false,
    ));
    cmds.push(IndirectCommand::with_arg_offset(
        "lm_head_masked",
        vec![
            b.lm_head.clone(),
            b.normed_head.clone(),
            b.logits.clone(),
            b.mask_row.clone(),
            b.arg.clone(),
        ],
        head_window,
        head_mat_params(g.vocab, g.d_model),
        g.nodes * g.vocab,
        32,
        false,
    ));
    cmds.push(IndirectCommand::with_arg_offset(
        "sample_mask",
        vec![b.logits.clone(), b.mask_row.clone(), b.arg.clone()],
        head_window,
        vec_params(g.vocab),
        g.vocab,
        32,
        true,
    ));
    let chunks = g.vocab.div_ceil(HEAD_ARGMAX_CHUNK);
    cmds.push(IndirectCommand::with_arg_offset(
        "sample_argmax_part",
        vec![
            b.logits.clone(),
            b.argmax_max.clone(),
            b.argmax_idx.clone(),
            b.arg.clone(),
        ],
        head_window,
        head_arg_params(g.vocab, chunks),
        chunks,
        32,
        true,
    ));
    cmds.push(IndirectCommand::with_arg_offset(
        "sample_argmax_final",
        vec![
            b.argmax_max.clone(),
            b.argmax_idx.clone(),
            b.argmax_out.clone(),
            b.arg.clone(),
        ],
        head_window,
        head_arg_params(g.vocab, chunks),
        1,
        32,
        true,
    ));
    cmds
}

/// The §7.2 `CB_B` tail (Days 17–20 slice 1): `ngram_insert` — the
/// committed token's 3-gram/2-gram at the accept seam — then
/// `ngram_draft` — the standard-mode last-3 (fallback last-2) probe
/// copying ≤ 6 continuation tokens. Both are one-thread
/// argument-buffer commands (window = the Frame's n-gram window,
/// [`NgramWindow::FRAME_OFFSET`]; static slots/mask baked), each behind
/// a §5.1 barrier: the insert follows the head's logits write, the
/// draft reads the insert's table entries. The daemon appends the
/// returned commands to the decode-stack `CB_B` list; the builder is
/// pure over the buffer handles (the structure test runs where the
/// byte placeholders exist; the macOS device test pins the kernels the
/// commands encode).
///
/// `slots` is the §7.2 table geometry in slots (2²² per the plan's
/// "2²² slots × 8 B"; the static params carry `slots` and `slots − 1`
/// as the probe mask).
#[must_use]
pub fn ngram_tail_commands(
    history: &crate::GpuBuffer,
    table: &crate::GpuBuffer,
    draft_out: &crate::GpuBuffer,
    arg: &crate::GpuBuffer,
    slots: usize,
) -> Vec<IndirectCommand> {
    let slots_u32 = u32::try_from(slots).unwrap_or(u32::MAX);
    let mut params = Vec::with_capacity(8);
    params.extend_from_slice(&slots_u32.to_le_bytes());
    params.extend_from_slice(&slots_u32.wrapping_sub(1).to_le_bytes());
    let insert = IndirectCommand::with_arg_offset(
        "ngram_insert",
        vec![table.clone(), history.clone(), arg.clone()],
        crate::two_cb::NgramWindow::FRAME_OFFSET,
        params.clone(),
        1,
        1,
        true,
    );
    let draft = IndirectCommand::with_arg_offset(
        "ngram_draft",
        vec![
            table.clone(),
            history.clone(),
            draft_out.clone(),
            arg.clone(),
        ],
        crate::two_cb::NgramWindow::FRAME_OFFSET,
        params,
        1,
        1,
        true,
    );
    vec![insert, draft]
}

/// The buffer handles one §7.2 source-2 `CB_B` tail binds: the MTP
/// head's weight matrices (`weights.mtp.norm` / `weights.mtp.proj`,
/// staged once at loop build), the shared `final_norm` gains and
/// `lm_head` (the head's own static bindings), the decode-stack
/// residual stream (pass 0's input — §7.2 "the hidden state at the
/// accepted position"), the per-pass scratch (one row bag per pass
/// ordinal: the fused hidden, the normed/proj/head intermediates, the
/// full-head logits) and the §5.1 argument buffer the depth predicate
/// reads. The daemon keeps every handle alive for the loop's lifetime.
#[derive(Debug, Clone)]
pub struct MtpTailBuffers {
    /// `weights.mtp.norm` gains (`d_model` f32).
    pub mtp_norm_w: crate::GpuBuffer,
    /// `weights.mtp.proj` (`d_model × d_model` f32, row-major).
    pub mtp_proj: crate::GpuBuffer,
    /// `weights.final_norm` gains (`d_model` f32).
    pub final_norm: crate::GpuBuffer,
    /// `weights.lm_head` (`vocab × d_model` f32, row-major).
    pub lm_head: crate::GpuBuffer,
    /// The decode-stack residual stream (`nodes × d_model`) — pass 0's
    /// input (the just-committed token's post-stack hidden).
    pub stream: crate::GpuBuffer,
    /// Per-pass fused hidden (`hidden[p]` = pass `p`'s §7.2 residual
    /// output and pass `p+1`'s input; `k_max` rows of `nodes × d_model`).
    pub hidden: Vec<crate::GpuBuffer>,
    /// Per-pass normed MTP input (the first `mtp_norm`'s output).
    pub normed: Vec<crate::GpuBuffer>,
    /// Per-pass block transform output (the `mtp_gemv`'s output).
    pub proj_out: Vec<crate::GpuBuffer>,
    /// Per-pass head input (the second `mtp_norm`'s output).
    pub head_in: Vec<crate::GpuBuffer>,
    /// Per-pass full-head logits (`nodes × vocab` — the §5.6
    /// `lm_head_rows` dispatch reads the shared head's rows).
    pub logits: Vec<crate::GpuBuffer>,
    /// The §5.1 argument buffer (the Frame's MTP window rides here).
    pub arg: crate::GpuBuffer,
}

/// Encode the §7.2 source-2 `CB_B` tail (Days 17–20, the row's device
/// half): `k_max` × 5 static dispatches — per pass `mtp_norm` (the MTP
/// gains) → `mtp_gemv` (the block transform) → `mtp_fuse_add` (the
/// residual fused with its input) → `mtp_norm` (the shared final norm)
/// → `mtp_head_rows` (the shared head's rows) — the plan's
/// "`rmsnorm → mtp_block → shared lm_head rows (masked) → sample`"
/// sequence (§7.2), "run at the end of `CB_B` from the hidden state at
/// the accepted position". Pass 0's norm/add read the decode-stack
/// stream; pass `p` > 0 reads pass `p−1`'s fused output
/// (`hidden[p−1]`), so the chain is a strictly-sequential §5.1-barrier
/// sequence. Every command is predicated by the Frame's MTP window
/// ([`crate::two_cb::MtpWindow::FRAME_OFFSET`]): a pass whose baked
/// ordinal ≥ the staged `depth` early-exits (§5.1 "maximum-size grids
/// with early-exit predication ... never by re-encoding" — the picked
/// `d_mtp` flows through the argument buffer, the ICB never
/// re-encodes). The head pass runs the full row set (the §7.5 argmax
/// is the decision layer's masked argmax over the returned rows — the
/// §9 mask rows never enter the numeric chain, so the device passes
/// bitwise-match the host reference's unmasked stages).
///
/// The builder is pure over the buffer handles, so the structure tests
/// run on every host against the exact command lists the macOS daemon
/// encodes; the device test pins the kernels the commands encode.
///
/// `k_max` is the config's `mtp_kmax` (§4.1); `d_model`/`vocab` the
/// graph geometry's; the grids stage `nodes` rows per pass (one
/// committed node while the daemon commits one token per iteration).
#[must_use]
pub fn mtp_tail_commands(
    b: &MtpTailBuffers,
    d_model: usize,
    vocab: usize,
    k_max: usize,
    nodes: usize,
) -> Vec<IndirectCommand> {
    let elems = nodes * d_model;
    let head_rows = nodes * vocab;
    let mut cmds = Vec::with_capacity(k_max * 5);
    for pass in 0..k_max {
        let pass_u32 = u32::try_from(pass).unwrap_or(u32::MAX);
        let elems_u32 = u32::try_from(elems).unwrap_or(u32::MAX);
        let d_u32 = u32::try_from(d_model).unwrap_or(u32::MAX);
        let vocab_u32 = u32::try_from(vocab).unwrap_or(u32::MAX);
        let mut vec_params = Vec::with_capacity(8);
        vec_params.extend_from_slice(&pass_u32.to_le_bytes());
        vec_params.extend_from_slice(&elems_u32.to_le_bytes());
        let mut mat_params = Vec::with_capacity(12);
        mat_params.extend_from_slice(&pass_u32.to_le_bytes());
        mat_params.extend_from_slice(&d_u32.to_le_bytes());
        mat_params.extend_from_slice(&d_u32.to_le_bytes());
        let mut head_params = Vec::with_capacity(12);
        head_params.extend_from_slice(&pass_u32.to_le_bytes());
        head_params.extend_from_slice(&vocab_u32.to_le_bytes());
        head_params.extend_from_slice(&d_u32.to_le_bytes());
        let input = if pass == 0 {
            &b.stream
        } else {
            &b.hidden[pass - 1]
        };
        // 1: rmsnorm(hidden_p, mtp.norm) — the §7.2 chain's first stage.
        cmds.push(IndirectCommand::with_arg_offset(
            "mtp_norm",
            vec![
                input.clone(),
                b.mtp_norm_w.clone(),
                b.normed[pass].clone(),
                b.arg.clone(),
            ],
            crate::two_cb::MtpWindow::FRAME_OFFSET,
            vec_params.clone(),
            elems,
            32,
            true,
        ));
        // 2: the block transform (proj @ normed).
        cmds.push(IndirectCommand::with_arg_offset(
            "mtp_gemv",
            vec![
                b.mtp_proj.clone(),
                b.normed[pass].clone(),
                b.proj_out[pass].clone(),
                b.arg.clone(),
            ],
            crate::two_cb::MtpWindow::FRAME_OFFSET,
            mat_params,
            elems,
            32,
            true,
        ));
        // 3: the residual fuse (fused_{p+1} = hidden_p + proj) — the
        // §5.6 inventory's `mtp_block` primitive, out-of-place so the
        // chain's evolving hidden stays readable for verification.
        cmds.push(IndirectCommand::with_arg_offset(
            "mtp_fuse_add",
            vec![
                input.clone(),
                b.proj_out[pass].clone(),
                b.hidden[pass].clone(),
                b.arg.clone(),
            ],
            crate::two_cb::MtpWindow::FRAME_OFFSET,
            vec_params.clone(),
            elems,
            32,
            true,
        ));
        // 4: the shared head's rmsnorm (the §7.2 "shared lm_head rows"
        // read the final-normed fused hidden).
        cmds.push(IndirectCommand::with_arg_offset(
            "mtp_norm",
            vec![
                b.hidden[pass].clone(),
                b.final_norm.clone(),
                b.head_in[pass].clone(),
                b.arg.clone(),
            ],
            crate::two_cb::MtpWindow::FRAME_OFFSET,
            vec_params,
            elems,
            32,
            true,
        ));
        // 5: the shared head's rows (the §5.6 `lm_head_rows` dispatch —
        // full rows; the decision layer's masked argmax consumes them).
        cmds.push(IndirectCommand::with_arg_offset(
            "mtp_head_rows",
            vec![
                b.lm_head.clone(),
                b.head_in[pass].clone(),
                b.logits[pass].clone(),
                b.arg.clone(),
            ],
            crate::two_cb::MtpWindow::FRAME_OFFSET,
            head_params,
            head_rows,
            32,
            true,
        ));
    }
    cmds
}

/// Verify one §7.2 source-2 tail's per-pass outputs against the CPU
/// oracle ([`crate::cpu_ref::mtp_tail_cpu`] — bitwise the host chain's
/// unmasked stages) within the row-3 tolerance convention. Called by
/// the daemon after `CB_B` completes (fail-open: any mismatch latches
/// the loop off) and by the macOS device tests.
///
/// # Errors
/// A descriptive per-pass mismatch message.
#[cfg(target_os = "macos")]
pub fn verify_mtp_tail(
    rt: &crate::device::MetalRuntime,
    tail: &MtpTailBuffers,
    weights: &kestrel_core::forward::ModelWeights,
    hidden0: &[f32],
    depth: usize,
    nodes: usize,
) -> Result<(), String> {
    let oracle = crate::cpu_ref::mtp_tail_cpu(weights, hidden0, depth)?;
    for (p, pass) in oracle.iter().enumerate() {
        let fused = rt.read_f32s(&tail.hidden[p], nodes * pass.fused.len());
        for (i, (&g, &w)) in fused.iter().zip(&pass.fused).enumerate() {
            if !stage_close(g, w, 1e-3) {
                return Err(format!(
                    "mtp tail pass {p} fused[{i}]: gpu {g} vs oracle {w}"
                ));
            }
        }
        let logits = rt.read_f32s(&tail.logits[p], pass.logits.len());
        for (i, (&g, &w)) in logits.iter().zip(&pass.logits).enumerate() {
            if !stage_close(g, w, 1e-3) {
                return Err(format!(
                    "mtp tail pass {p} logits[{i}]: gpu {g} vs oracle {w}"
                ));
            }
        }
    }
    Ok(())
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
/// shared embed/stream/head buffers plus one per-GDN-layer bag and one
/// per-QSA-layer bag (weights, gains, router weights, scratch, staged
/// Q8 KV slots + selection state) — the exact [`stack_sizes`] geometry
/// [`build_decode_stack_graph`] binds into the static ICB slots.
/// Weights stream from the real model parameterization; scratch starts
/// zeroed (§6.2 staging targets).
///
/// # Errors
/// [`MetalError`] on allocation failure.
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
    let mut gdn_layers = Vec::new();
    let mut qsa_layers = Vec::new();
    for (l, lw) in weights.layers.iter().enumerate() {
        if geom.is_qsa_layer(l) {
            let qw = match &lw.attn {
                AttnWeights::Qsa(qw) => qw,
                AttnWeights::Gdn(_) => {
                    return Err(crate::MetalError::Dispatch(format!(
                        "decode-stack alloc: layer {l} claims the hybrid mask but \
                         carries GDN weights"
                    )));
                }
            };
            qsa_layers.push(QsaLayerBuffers {
                wq: mat(&qw.wq)?,
                wk: mat(&qw.wk)?,
                wv: mat(&qw.wv)?,
                wo: mat(&qw.wo)?,
                norm_attn: rt.buffer_from_bytes(&to_f32(&lw.norm_attn))?,
                norm_moe: rt.buffer_from_bytes(&to_f32(&lw.norm_moe))?,
                router_w: mat(&lw.moe.router)?,
                normed: zbuf(s.qsa_layer.normed)?,
                q: zbuf(s.qsa_layer.q)?,
                k: zbuf(s.qsa_layer.k)?,
                v: zbuf(s.qsa_layer.v)?,
                q_rope: zbuf(s.qsa_layer.q_rope)?,
                attn_out: zbuf(s.qsa_layer.attn_out)?,
                k_q8: zbuf(s.qsa_layer.k_q8)?,
                k_scales: zbuf(s.qsa_layer.kv_scales)?,
                v_q8: zbuf(s.qsa_layer.k_q8)?,
                v_scales: zbuf(s.qsa_layer.kv_scales)?,
                page_k_sum: zbuf(s.qsa_layer.page_k_sum)?,
                page_counts: zbuf(s.qsa_layer.page_counts)?,
                scores: zbuf(s.qsa_layer.scores)?,
                sel_pages: zbuf(s.qsa_layer.sel_pages)?,
                router_logits: zbuf(s.qsa_layer.router_logits)?,
                sel: zbuf(s.qsa_layer.sel)?,
                rows: zbuf(s.qsa_layer.rows)?,
                counts: zbuf(s.qsa_layer.counts)?,
                summary: zbuf(s.qsa_layer.summary)?,
                inter: zbuf(s.qsa_layer.inter)?,
                gate_stage: (0..g.top_k)
                    .map(|_| zbuf(s.qsa_layer.gate_up_slot))
                    .collect::<Result<Vec<_>, _>>()?,
                up_stage: (0..g.top_k)
                    .map(|_| zbuf(s.qsa_layer.gate_up_slot))
                    .collect::<Result<Vec<_>, _>>()?,
                down_stage: zbuf(s.qsa_layer.down_stage)?,
                moe_weights: zbuf(s.qsa_layer.moe_weights)?,
                moe_out: zbuf(s.qsa_layer.moe_out)?,
            });
            continue;
        }
        let gw = match &lw.attn {
            AttnWeights::Gdn(gw) => gw,
            AttnWeights::Qsa(_) => {
                return Err(crate::MetalError::Dispatch(format!(
                    "decode-stack alloc: layer {l} is a QSA layer outside the \
                     hybrid mask"
                )));
            }
        };
        gdn_layers.push(StackLayerBuffers {
            wq: mat(&gw.wq)?,
            wk: mat(&gw.wk)?,
            wv: mat(&gw.wv)?,
            w_beta: mat(&gw.w_beta)?,
            w_alpha: mat(&gw.w_alpha)?,
            wo: mat(&gw.wo)?,
            norm_attn: rt.buffer_from_bytes(&to_f32(&lw.norm_attn))?,
            norm_moe: rt.buffer_from_bytes(&to_f32(&lw.norm_moe))?,
            router_w: mat(&lw.moe.router)?,
            normed: zbuf(s.gdn_layer.normed)?,
            q: zbuf(s.gdn_layer.q)?,
            k: zbuf(s.gdn_layer.k)?,
            v: zbuf(s.gdn_layer.v)?,
            beta: zbuf(s.gdn_layer.beta)?,
            alpha: zbuf(s.gdn_layer.alpha)?,
            state: zbuf(s.gdn_layer.state)?,
            gdn_out: zbuf(s.gdn_layer.gdn_out)?,
            proj: zbuf(s.gdn_layer.proj)?,
            router_logits: zbuf(s.gdn_layer.router_logits)?,
            sel: zbuf(s.gdn_layer.sel)?,
            rows: zbuf(s.gdn_layer.rows)?,
            counts: zbuf(s.gdn_layer.counts)?,
            summary: zbuf(s.gdn_layer.summary)?,
            inter: zbuf(s.gdn_layer.inter)?,
            gate_stage: (0..g.top_k)
                .map(|_| zbuf(s.gdn_layer.gate_up_slot))
                .collect::<Result<Vec<_>, _>>()?,
            up_stage: (0..g.top_k)
                .map(|_| zbuf(s.gdn_layer.gate_up_slot))
                .collect::<Result<Vec<_>, _>>()?,
            down_stage: zbuf(s.gdn_layer.down_stage)?,
            moe_weights: zbuf(s.gdn_layer.moe_weights)?,
            moe_out: zbuf(s.gdn_layer.moe_out)?,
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
        mask_row: zbuf(s.mask_row)?,
        argmax_max: zbuf(s.argmax_max)?,
        argmax_idx: zbuf(s.argmax_idx)?,
        argmax_out: zbuf(s.argmax_out)?,
        engram_table: zbuf(s.engram_table)?,
        engram_hashes: zbuf(s.engram_hashes)?,
        engram_scales: zbuf(s.engram_scales)?,
        gdn_layers,
        qsa_layers,
    })
}

/// Stage one committed decode-stack iteration (§6.2 gap-thread
/// staging): the committed token id into the GPU tokens buffer, every
/// layer's routing selections into its per-layer `sel` staging buffer
/// (node 0 carries the token's real selections; surplus slots get
/// `u32::MAX`), every layer's gathered expert weights (§5.3
/// expert-major gather, router-rank order), every GDN layer's pre-step
/// committed state (ordinal == GDN-layer ordinal), and every QSA
/// layer's committed KV view into its staged Q8 slots + per-page
/// selection state (slot `kv_len` stays for the in-graph
/// `qkv_rope_append` self append). Dynamic state flows only through
/// the staged buffers and the argument-buffer Frame — the ICBs are
/// never re-encoded (§5.1).
///
/// # Errors
/// A token outside the geometry vocab, state/selection/KV-view counts
/// that disagree with the stack geometry, or a KV view whose slot data
/// disagrees with `kv_len`.
#[cfg(target_os = "macos")]
pub fn stage_stack_iteration(
    rt: &crate::device::MetalRuntime,
    bufs: &StackBuffers,
    geom: &StackGeom,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_states: &[Vec<f32>],
    selections: &[Vec<(u32, f32)>],
    kv: &crate::cpu_ref::DecodeKv,
    engram: Option<&crate::cpu_ref::StackEngram>,
    mask: Option<&[u64]>,
) -> Result<(), String> {
    let g = &geom.graph;
    if usize::try_from(token).is_ok_and(|t| t >= g.vocab) {
        return Err(format!(
            "stack staging: token {token} out of vocab {}",
            g.vocab
        ));
    }
    if pre_states.len() != config_gdn_layers(geom) {
        return Err(format!(
            "stack staging: {} pre-state slices for {} GDN layers",
            pre_states.len(),
            config_gdn_layers(geom)
        ));
    }
    if selections.len() != geom.n_layers {
        return Err(format!(
            "stack staging: {} selection sets for {} layers",
            selections.len(),
            geom.n_layers
        ));
    }
    if kv.layers.len() != config_qsa_layers(geom) {
        return Err(format!(
            "stack staging: {} KV views for {} QSA layers",
            kv.layers.len(),
            config_qsa_layers(geom)
        ));
    }
    rt.write_buffer_bytes(&bufs.token, &token.to_le_bytes());
    // §6.3 engram staging: the gather's rows/indices/scales for the `CB_B`
    // prologue. `None` stages zeroed rounds — the kernel's `r < p.rounds`
    // loop exits immediately, a no-op fuse, bitwise the unfused oracle.
    match engram {
        Some(e) => {
            let d = g.d_model;
            let rows = e.table.len() / d.max(1);
            if e.hashes.len() != g.engram_r || e.scales.len() != g.engram_r || rows != g.engram_r {
                return Err(format!(
                    "stack staging: engram {} rows/{} hashes/{} scales for R={}",
                    rows,
                    e.hashes.len(),
                    e.scales.len(),
                    g.engram_r
                ));
            }
            let table: Vec<u8> = e.table.iter().flat_map(|f| f.to_le_bytes()).collect();
            rt.write_buffer_bytes(&bufs.engram_table, &table);
            let hashes: Vec<u8> = e.hashes.iter().flat_map(|h| h.to_le_bytes()).collect();
            rt.write_buffer_bytes(&bufs.engram_hashes, &hashes);
            let scales: Vec<u8> = e.scales.iter().flat_map(|f| f.to_le_bytes()).collect();
            rt.write_buffer_bytes(&bufs.engram_scales, &scales);
        }
        None => {
            // Buffer lengths come from the geometry (a `GpuBuffer` is a
            // device handle, not a slice, on macOS).
            let sizes = stack_sizes(geom);
            rt.write_buffer_bytes(&bufs.engram_hashes, &vec![0u8; sizes.engram_hashes]);
            rt.write_buffer_bytes(&bufs.engram_scales, &vec![0u8; sizes.engram_scales]);
        }
    }
    // §9 mask row (Days 21–23): the grammar allowed-set the masked head
    // and fused sampler read. `None` stages a zeroed row and the Frame's
    // head window stays unarmed — the full head's distribution, the
    // sampler predicated off. `Some(row)` stages the bitset words
    // (little-endian, the `ulong` reads) and the caller arms the window.
    match mask {
        Some(row) => {
            if row.len() != g.vocab.div_ceil(64) {
                return Err(format!(
                    "stack staging: {} mask words for {} vocab bits",
                    row.len(),
                    g.vocab
                ));
            }
            let bytes: Vec<u8> = row.iter().flat_map(|w| w.to_le_bytes()).collect();
            rt.write_buffer_bytes(&bufs.mask_row, &bytes);
        }
        None => {
            let sizes = stack_sizes(geom);
            rt.write_buffer_bytes(&bufs.mask_row, &vec![0u8; sizes.mask_row]);
        }
    }
    let mut gdn_ordinal = 0usize;
    let mut qsa_ordinal = 0usize;
    for l in 0..geom.n_layers {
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
                    rt.write_buffer_bytes(
                        &expert_gate_buf(bufs, geom, l, k),
                        &f32_bytes(&moe.gate[e].data),
                    );
                    rt.write_buffer_bytes(
                        &expert_up_buf(bufs, geom, l, k),
                        &f32_bytes(&moe.up[e].data),
                    );
                    let off = k * g.d_model * g.expert_inter * 4;
                    down_bytes[off..off + g.d_model * g.expert_inter * 4]
                        .copy_from_slice(&f32_bytes(&moe.down[e].data));
                    weight_bytes.extend_from_slice(&weight.to_le_bytes());
                }
                None => weight_bytes.extend_from_slice(&0.0f32.to_le_bytes()),
            }
        }
        if geom.is_qsa_layer(l) {
            let lw = &bufs.qsa_layers[qsa_ordinal];
            qsa_ordinal += 1;
            rt.write_buffer_bytes(&lw.sel, &sel_bytes);
            rt.write_buffer_bytes(&lw.down_stage, &down_bytes);
            rt.write_buffer_bytes(&lw.moe_weights, &weight_bytes);
            stage_qsa_kv(rt, lw, g, &kv.layers[qsa_ordinal - 1])?;
        } else {
            let lw = &bufs.gdn_layers[gdn_ordinal];
            gdn_ordinal += 1;
            rt.write_buffer_bytes(&lw.sel, &sel_bytes);
            // The layer's pre-step committed GDN state (§8.3 committed
            // state through the previous token); the recurrence updates
            // the buffer in place and the verifier reads the post-state
            // back.
            rt.write_buffer_bytes(&lw.state, &f32_bytes(&pre_states[gdn_ordinal - 1]));
            rt.write_buffer_bytes(&lw.down_stage, &down_bytes);
            rt.write_buffer_bytes(&lw.moe_weights, &weight_bytes);
        }
    }
    Ok(())
}

/// GDN layer count of the stack geometry.
#[cfg(target_os = "macos")]
fn config_gdn_layers(geom: &StackGeom) -> usize {
    (0..geom.n_layers)
        .filter(|&l| !geom.is_qsa_layer(l))
        .count()
}

/// QSA layer count of the stack geometry.
#[cfg(target_os = "macos")]
fn config_qsa_layers(geom: &StackGeom) -> usize {
    (0..geom.n_layers).filter(|&l| geom.is_qsa_layer(l)).count()
}

/// The gathered gate staging buffer of expert slot `k` on model layer
/// `l` (GDN and QSA bags carry the same expert-stage fields).
#[cfg(target_os = "macos")]
fn expert_gate_buf<'a>(
    bufs: &'a StackBuffers,
    geom: &StackGeom,
    l: usize,
    k: usize,
) -> &'a crate::GpuBuffer {
    if geom.is_qsa_layer(l) {
        let ordinal = (0..l).filter(|&i| geom.is_qsa_layer(i)).count();
        &bufs.qsa_layers[ordinal].gate_stage[k]
    } else {
        let ordinal = (0..l).filter(|&i| !geom.is_qsa_layer(i)).count();
        &bufs.gdn_layers[ordinal].gate_stage[k]
    }
}

/// The gathered up staging buffer of expert slot `k` on model layer `l`.
#[cfg(target_os = "macos")]
fn expert_up_buf<'a>(
    bufs: &'a StackBuffers,
    geom: &StackGeom,
    l: usize,
    k: usize,
) -> &'a crate::GpuBuffer {
    if geom.is_qsa_layer(l) {
        let ordinal = (0..l).filter(|&i| geom.is_qsa_layer(i)).count();
        &bufs.qsa_layers[ordinal].up_stage[k]
    } else {
        let ordinal = (0..l).filter(|&i| !geom.is_qsa_layer(i)).count();
        &bufs.gdn_layers[ordinal].up_stage[k]
    }
}

/// Stage one QSA layer's committed KV view into the GPU buffers (§6.2):
/// the raw Q8 slots `0..kv_len` (the self slot `kv_len` stays for the
/// in-graph `qkv_rope_append` append), the per-page running K sums and
/// committed counts over the whole block-select grid (zeros beyond the
/// committed pages — the grid bound `npages_max` persists across
/// iterations, so every entry is rewritten).
///
/// # Errors
/// A KV view whose slot data disagrees with `kv_len`.
#[cfg(target_os = "macos")]
fn stage_qsa_kv(
    rt: &crate::device::MetalRuntime,
    lw: &QsaLayerBuffers,
    g: &GraphGeom,
    view: &kestrel_core::QsaLayerKv,
) -> Result<(), String> {
    let kv_half = g.qsa_kv_half();
    let npages_max = g.qsa_npages_max();
    let kv_len = view.kv_len as usize;
    if view.k_data.len() != kv_len * kv_half || view.v_data.len() != kv_len * kv_half {
        return Err(format!(
            "stack staging: QSA KV view holds kv_len {kv_len} but its slot \
             data disagrees with the {}-elem slot geometry",
            kv_half
        ));
    }
    let i8_bytes = |v: &[i8]| -> Vec<u8> { v.iter().flat_map(|b| b.to_le_bytes()).collect() };
    rt.write_buffer_bytes(&lw.k_q8, &i8_bytes(&view.k_data));
    rt.write_buffer_bytes(&lw.v_q8, &i8_bytes(&view.v_data));
    rt.write_buffer_bytes(&lw.k_scales, &f32_bytes(&view.k_scales));
    rt.write_buffer_bytes(&lw.v_scales, &f32_bytes(&view.v_scales));
    // Per-page selection state over the whole grid: committed pages
    // carry their running K sum + count; the rest zero (the kernel
    // skips zero-count pages, and the self page's count is added
    // in-kernel from the Frame).
    let committed_pages = view.page_counts.len();
    let mut sum_bytes = vec![0u8; npages_max * kv_half * 4];
    for (p, sum) in view.page_k_sum.chunks(kv_half).enumerate() {
        let off = p * kv_half * 4;
        sum_bytes[off..off + sum.len() * 4].copy_from_slice(&f32_bytes(sum));
    }
    rt.write_buffer_bytes(&lw.page_k_sum, &sum_bytes);
    let mut counts_bytes = vec![0u8; npages_max * 4];
    for (p, &c) in view.page_counts.iter().enumerate() {
        counts_bytes[p * 4..(p + 1) * 4].copy_from_slice(&c.to_le_bytes());
    }
    let _ = committed_pages;
    rt.write_buffer_bytes(&lw.page_counts, &counts_bytes);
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
/// Verified stages per layer (§6 `CB_A` → `CB_B` execution order): a
/// GDN layer's fused q/k/v projections and squashed β/α, the §5.4
/// post-recurrence state and output, out-projection, router input and
/// logits, expert compute and sort; a QSA layer's rope'd q, the staged
/// self slot's Q8 K/V (dequantized), the selected pages, the gathered
/// attention output, the o-projection, router input and logits, expert
/// compute and sort; then the §5.7 embed (bitwise — a pure table
/// copy), the post-stack residual stream and the §5.6 head logits. The
/// stream/logits tolerances are the row-2 relative convention widened
/// to 1e-2: the stream accumulates every layer's residual and the head
/// GEMV reads it (Metal may contract multiply-adds per stage).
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
    kv: &crate::cpu_ref::DecodeKv,
    engram: Option<&crate::cpu_ref::StackEngram>,
    mask: Option<&[u64]>,
) -> Result<Vec<u32>, String> {
    let geom = StackGeom::from_config(config)?;
    let g = &geom.graph;
    let d = g.d_model;
    let oracle = crate::cpu_ref::decode_stack_cpu(
        config, weights, token, pre_states, selections, kv, engram,
    )?;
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
    // 2-9: every layer's attention chain (§5.4 GDN / §5.5 QSA), expert
    // block (§5.3), and expert-major sort.
    let mut uniques = Vec::with_capacity(geom.n_layers);
    for l in 0..geom.n_layers {
        let unique = match &oracle.layers[l] {
            crate::cpu_ref::StackLayerMirror::Gdn(ol) => {
                let ordinal = (0..l).filter(|&i| !geom.is_qsa_layer(i)).count();
                verify_stack_layer_outputs(rt, &bufs.gdn_layers[ordinal], g, ol, l)?
            }
            crate::cpu_ref::StackLayerMirror::Qsa(ol) => {
                let ordinal = (0..l).filter(|&i| geom.is_qsa_layer(i)).count();
                verify_stack_qsa_outputs(rt, &bufs.qsa_layers[ordinal], g, ol, l)?
            }
        };
        uniques.push(unique);
    }
    // 10: the post-stack residual stream and the §5.6 head + fused
    // sampler (Days 21–23). Armed, the masked head wrote the allowed
    // rows and `sample_mask` -inf'd the disallowed ones, so the logits
    // buffer is the oracle's post-mask distribution; unarmed it is the
    // raw full-head rows. The §9 argmax slot must be the post-mask
    // distribution's first strict maximum either way.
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
        last.post_moe(),
        1e-2,
    )?;
    let want_logits = match mask {
        Some(row) => {
            let mut want = oracle.logits.clone();
            crate::cpu_ref::apply_mask_row_cpu(&mut want, row);
            want
        }
        None => oracle.logits.clone(),
    };
    let gpu_logits = rt.read_f32s(&bufs.logits, g.vocab);
    for (i, (&gv, &w)) in gpu_logits.iter().zip(&want_logits).enumerate() {
        // Masked-out entries are exactly -inf on both sides (the
        // sampler's §9 semantics, bitwise) — a `stage_close` compare
        // would NaN out on `-inf − -inf`.
        if gv.is_infinite() || w.is_infinite() {
            if gv.to_bits() != w.to_bits() {
                return Err(format!(
                    "two-cb head logits masked-entry mismatch at {i}: gpu {gv} vs cpu {w}"
                ));
            }
            continue;
        }
        if !stage_close(gv, w, 1e-2) {
            return Err(format!(
                "two-cb head logits mismatch at {i}: gpu {gv} vs cpu {w}"
            ));
        }
    }
    let got = rt
        .read_u32s(&bufs.argmax_out, 1)
        .first()
        .copied()
        .ok_or("two-cb stack: no argmax slot")?;
    let want = crate::cpu_ref::sample_argmax_cpu(&want_logits);
    if got != want {
        return Err(format!(
            "two-cb head sampler argmax mismatch: gpu {got} vs cpu {want}"
        ));
    }
    Ok(uniques)
}

/// The §5.3 expert-verify bindings both layer kinds share.
#[cfg(target_os = "macos")]
struct ExpertVerify<'a> {
    inter: &'a crate::GpuBuffer,
    moe_out: &'a crate::GpuBuffer,
    sel: &'a crate::GpuBuffer,
    rows: &'a crate::GpuBuffer,
    counts: &'a crate::GpuBuffer,
    summary: &'a crate::GpuBuffer,
}

#[cfg(target_os = "macos")]
impl StackLayerBuffers {
    fn expert_verify(&self) -> ExpertVerify<'_> {
        ExpertVerify {
            inter: &self.inter,
            moe_out: &self.moe_out,
            sel: &self.sel,
            rows: &self.rows,
            counts: &self.counts,
            summary: &self.summary,
        }
    }
}

#[cfg(target_os = "macos")]
impl QsaLayerBuffers {
    fn expert_verify(&self) -> ExpertVerify<'_> {
        ExpertVerify {
            inter: &self.inter,
            moe_out: &self.moe_out,
            sel: &self.sel,
            rows: &self.rows,
            counts: &self.counts,
            summary: &self.summary,
        }
    }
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
    verify_stack_expert_outputs(rt, &lb.expert_verify(), g, &ol.gate_up, &ol.moe_out, l)
}

/// Verify one stack QSA layer's stage outputs (§6 `CB_A` → `CB_B`
/// execution order): the rope'd q, the staged self slot's Q8 K/V
/// (compared through their exact dequantization — byte-exact quantize
/// semantics, with the 1-ulp projection drift showing up as a
/// last-bit byte difference at most), the selected pages (bitwise —
/// the discrete selection the tie-band pins), the gathered attention
/// output, the `norm_moe` router input, the router logits, the
/// per-slot expert intermediates, the weighted `moe_down` output, and
/// the §5.3 expert-major sort (counts, members, unique-expert union).
/// The fused `fd_reduce_oproj` o-projection has no standalone buffer —
/// the router input (the post-attention stream through `norm_moe`)
/// covers the whole attention + residual path. Returns the layer's
/// unique-expert count `U`.
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure).
#[cfg(target_os = "macos")]
fn verify_stack_qsa_outputs(
    rt: &crate::device::MetalRuntime,
    lb: &QsaLayerBuffers,
    g: &GraphGeom,
    ol: &crate::cpu_ref::QsaLayerOracle,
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
        &name("qsa rope'd q"),
        &rt.read_f32s(&lb.q_rope, g.qsa_q_total()),
        &ol.q_rope,
        1e-3,
    )?;
    // The staged self slot's Q8 K/V (slot `kv_len`), compared through
    // their exact dequantization.
    let kv_half = g.qsa_kv_half();
    let groups = g.qsa_kv_groups();
    let slot = usize::try_from(ol.kv_len).unwrap_or(usize::MAX);
    let read_i8_slot = |buf: &crate::GpuBuffer| -> Vec<i8> {
        // The self slot sits at byte offset `slot × kv_half`; read the
        // span up to its end and slice the slot's bytes out.
        rt.read_u32s(buf, (slot * kv_half + kv_half).div_ceil(4))
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .skip(slot * kv_half)
            .take(kv_half)
            .map(|b| i8::from_le_bytes([b]))
            .collect()
    };
    let read_scale_slot = |buf: &crate::GpuBuffer| -> Vec<f32> {
        rt.read_f32s(buf, slot * groups + groups)
            .into_iter()
            .skip(slot * groups)
            .collect()
    };
    let gpu_k = read_i8_slot(&lb.k_q8);
    let gpu_k_scales = read_scale_slot(&lb.k_scales);
    let gpu_v = read_i8_slot(&lb.v_q8);
    let gpu_v_scales = read_scale_slot(&lb.v_scales);
    if gpu_k.len() != kv_half || gpu_v.len() != kv_half {
        return Err(format!(
            "two-cb layer {l} staged Q8 slot length {} / {} != kv_half {kv_half}",
            gpu_k.len(),
            gpu_v.len()
        ));
    }
    check(
        &name("qsa staged K (dequant)"),
        &kestrel_core::dequantize_q8a32(&gpu_k, &gpu_k_scales),
        &kestrel_core::dequantize_q8a32(&ol.k_q8, &ol.k_scales),
        1e-3,
    )?;
    check(
        &name("qsa staged V (dequant)"),
        &kestrel_core::dequantize_q8a32(&gpu_v, &gpu_v_scales),
        &kestrel_core::dequantize_q8a32(&ol.v_q8, &ol.v_scales),
        1e-3,
    )?;
    // The selection is discrete: the GPU sel_pages must equal the
    // oracle's rank order bitwise (u32::MAX padding included).
    let gpu_sel = rt.read_u32s(&lb.sel_pages, kestrel_core::forward::SELECT_PAGES);
    if gpu_sel != ol.selected_pages {
        return Err(format!(
            "two-cb layer {l} qsa page selection mismatch: gpu {gpu_sel:?} vs oracle {:?}",
            ol.selected_pages
        ));
    }
    check(
        &name("qsa attention output"),
        &rt.read_f32s(&lb.attn_out, g.qsa_q_total()),
        &ol.attn_out,
        1e-3,
    )?;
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
    verify_stack_expert_outputs(rt, &lb.expert_verify(), g, &ol.gate_up, &ol.moe_out, l)
}

/// Verify one stack layer's §5.3 expert half: the per-slot
/// `silu(gate·h)·(up·h)` intermediate, the weighted expert-major
/// reduction, and the expert-major sort (counts, members,
/// unique-expert union). Shared by the GDN and QSA layer verifiers
/// (both layer kinds run the same expert block). Returns the layer's
/// unique-expert count `U`.
///
/// # Errors
/// A descriptive mismatch message (or an oracle failure).
#[cfg(target_os = "macos")]
fn verify_stack_expert_outputs(
    rt: &crate::device::MetalRuntime,
    evb: &ExpertVerify<'_>,
    g: &GraphGeom,
    gate_up: &[Vec<f32>],
    moe_out: &[f32],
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
    let gpu_act = rt.read_f32s(evb.inter, g.nodes * g.top_k * g.expert_inter);
    for k in 0..g.top_k {
        let slot = &gpu_act[k * g.expert_inter..(k + 1) * g.expert_inter];
        let want = gate_up.get(k).map_or(&[][..], Vec::as_slice);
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
        &rt.read_f32s(evb.moe_out, d),
        moe_out,
        1e-3,
    )?;
    // The §5.3 expert-major sort vs the CPU oracle over the staged
    // per-layer selections.
    verify_sort_outputs(
        rt,
        evb.sel,
        evb.rows,
        evb.counts,
        evb.summary,
        g,
        &format!("layer {l}"),
    )
}
