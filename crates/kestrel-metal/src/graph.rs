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
    (cb_a_prologue(geom, b), cb_b_layers(geom, b))
}

/// `CB_A` (§6.1): the embed of the staged window, the §5.4 GDN
/// layer-0 attention chain over the staged pre-step state, and the
/// layer-0 router projection over the true post-attention input —
/// the first dispatch chain of the model graph, committed without any
/// CPU wait.
fn cb_a_prologue(geom: &GraphGeom, b: &Layer0Buffers) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let (v_heads, qk_total, v_total) = (geom.gdn.v_heads, geom.qk_total(), geom.v_total());
    let nodes = geom.nodes;
    let mut prologue = Vec::with_capacity(14);
    // §5.7 embed: data at 0, params window = the Frame's embed geometry.
    prologue.push(IndirectCommand::with_arg_offset(
        "embed",
        vec![
            b.embed_table.clone(),
            b.token.clone(),
            b.embed_out.clone(),
            b.arg.clone(),
        ],
        EmbedParams::FRAME_OFFSET,
        Vec::new(),
        nodes * d,
        32,
        false,
    ));
    // norm_attn over the embed row (§5.4 norm-folded prologue, reference
    // form: a separate fixed-order RMSNorm dispatch).
    let mut cmd = IndirectCommand::new(
        "rmsnorm",
        vec![b.embed_out.clone(), b.norm_attn.clone(), b.normed.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    prologue.push(cmd);
    // The five fused in-projections read the shared normed buffer and
    // write disjoint outputs — mutually independent (one segment).
    for (w, out, rows) in [
        (&b.wq, &b.q, qk_total),
        (&b.wk, &b.k, qk_total),
        (&b.wv, &b.v, v_total),
        (&b.w_beta, &b.beta, v_heads),
        (&b.w_alpha, &b.alpha, v_heads),
    ] {
        let mut cmd = IndirectCommand::new(
            "dense_gemv",
            vec![w.clone(), b.normed.clone(), out.clone()],
            mat_params(rows, d),
            nodes * rows,
            32,
        );
        cmd.barrier_before = true;
        prologue.push(cmd);
    }
    // β/α squashing (§5.4: raw projections through the sigmoid), in
    // place, independent of each other.
    for (idx, buf) in [(7usize, &b.beta), (8, &b.alpha)] {
        let mut cmd = IndirectCommand::new(
            "sigmoid",
            vec![buf.clone()],
            vec_params(v_heads),
            nodes * v_heads,
            32,
        );
        cmd.barrier_before = idx == 7;
        prologue.push(cmd);
    }
    // §5.4 gdn_recurrence over the staged pre-step state (updated in
    // place; the daemon verifies the post-state against the CPU oracle).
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
    prologue.push(cmd);
    prologue.extend(cb_a_tail(geom, b));
    prologue
}

/// The post-recurrence `CB_A` tail: out-projection → residual add into
/// the stream (`x = embed_out + proj`; the elementwise add is the
/// §5.6/`MTP` residual primitive) → `norm_moe` over the post-attention
/// hidden → the layer-0 router projection over the true post-attention
/// input (§5.3).
fn cb_a_tail(geom: &GraphGeom, b: &Layer0Buffers) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let v_total = geom.v_total();
    let nodes = geom.nodes;
    let mut tail = Vec::with_capacity(4);
    for (kernel, bufs, params, threads) in [
        (
            "dense_gemv",
            vec![b.wo.clone(), b.gdn_out.clone(), b.proj.clone()],
            mat_params(d, v_total),
            nodes * d,
        ),
        (
            "mtp_block",
            vec![b.embed_out.clone(), b.proj.clone(), b.x.clone()],
            vec_params(d),
            nodes * d,
        ),
        (
            "rmsnorm",
            vec![b.x.clone(), b.norm_moe.clone(), b.normed.clone()],
            vec_params(d),
            nodes * d,
        ),
        (
            "dense_gemv",
            vec![
                b.router_w.clone(),
                b.normed.clone(),
                b.router_logits.clone(),
            ],
            mat_params(geom.n_experts, d),
            nodes * geom.n_experts,
        ),
    ] {
        let mut cmd = IndirectCommand::new(kernel, bufs, params, threads, 32);
        cmd.barrier_before = true;
        tail.push(cmd);
    }
    tail
}

/// `CB_B` (§6.3): begins with `encodeWaitForEvent(E, value)`, then the
/// §5.3 expert-major sort and the selected experts' compute over the
/// staged window, and the residual add into the stream.
fn cb_b_layers(geom: &GraphGeom, b: &Layer0Buffers) -> Vec<IndirectCommand> {
    let d = geom.d_model;
    let nodes = geom.nodes;
    let mut layers = Vec::with_capacity(3 + geom.top_k);
    // §5.3 route_select_sort: data at 0, params window = Frame offset 4.
    layers.push(IndirectCommand::with_arg_offset(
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
        false,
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
        layers.push(cmd);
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
    layers.push(cmd);
    // Residual add into the stream: x += moe_out.
    let mut cmd = IndirectCommand::new(
        "residual_add",
        vec![b.x.clone(), b.moe_out.clone()],
        vec_params(d),
        nodes * d,
        32,
    );
    cmd.barrier_before = true;
    layers.push(cmd);
    layers
}

/// Per-stage fail-open tolerance: the GPU kernels and the CPU mirror
/// are the same fixed-order arithmetic, but Metal may contract
/// multiply-adds, so stage outputs compare within a relative tolerance
/// over an absolute floor (the row-2 chunked-vs-sequential convention).
#[cfg(target_os = "macos")]
fn stage_close(g: f32, w: f32, tol: f64) -> bool {
    f64::from((g - w).abs()) <= tol * f64::from(w.abs().max(1.0))
}

/// Verify every readable stage output of one committed layer-0
/// iteration against the CPU oracle
/// ([`crate::cpu_ref::layer0_forward_cpu`] — bitwise the real forward)
/// plus the §5.3 sort oracle, and return the GPU's unique-expert union
/// `U` (the §7.4 `m_est` input). Called by the daemon after each
/// committed iteration (fail-open: any mismatch latches the loop off)
/// and by the macOS device tests; on hosts without a device nothing
/// ever reaches it.
///
/// Verified stages (§6 `CB_A` → `CB_B` in execution order): the §5.7
/// embed (bitwise — a pure table copy), the fused q/k/v projections and
/// the squashed β/α, the §5.4 post-recurrence GDN state and its output,
/// the out-projection, the norm_moe router input, the layer-0 router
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
    geom: &GraphGeom,
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<u32, String> {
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
    // 2-5: the GDN attention chain (§5.4) — projections, squashed
    // β/α, post-recurrence state, recurrence output, out-projection.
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
    // 6: the router input and logits over the true post-attention
    // hidden (the GEMV reassociation tolerance the router checks use).
    check(
        "router input",
        &rt.read_f32s(&bufs.normed, d),
        &oracle.router_input,
    )?;
    let gpu_logits = rt.read_f32s(&bufs.router_logits, geom.n_experts);
    for (i, (&g, &w)) in gpu_logits.iter().zip(&oracle.router_logits).enumerate() {
        if !stage_close(g, w, 1e-2) {
            return Err(format!(
                "two-cb router logit {i} mismatch: gpu {g} vs cpu {w}"
            ));
        }
    }
    // 7: per-slot expert compute (§5.3) — each staged slot's
    // intermediate must match the oracle's silu(gate·h)·(up·h).
    for k in 0..geom.top_k {
        let gpu_act = rt.read_f32s(&bufs.inter, geom.nodes * geom.top_k * geom.expert_inter);
        let slot = &gpu_act[k * geom.expert_inter..(k + 1) * geom.expert_inter];
        let want = oracle.gate_up.get(k).map(Vec::as_slice).unwrap_or(&[]);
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
    // 8: the weighted expert-major reduction and the residual stream.
    check(
        "moe output",
        &rt.read_f32s(&bufs.moe_out, d),
        &oracle.moe_out,
    )?;
    check(
        "post-moe residual stream",
        &rt.read_f32s(&bufs.x, geom.nodes * d),
        &oracle.post_moe,
    )?;
    // 9: the §5.3 expert-major sort vs the CPU oracle over the staged
    // selections (counts, members in node order, unique-expert union).
    let staged: Vec<crate::RouteSel> = {
        let raw = rt.read_u32s(&bufs.sel, geom.nodes * geom.top_k * 3);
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
        w: u32::try_from(geom.nodes).unwrap_or(u32::MAX),
        topk: u32::try_from(geom.top_k).unwrap_or(u32::MAX),
        n_experts: u32::try_from(geom.n_experts).unwrap_or(u32::MAX),
        shared: u32::MAX,
    };
    let mut oracle_rows = vec![
        crate::RouteMember {
            node: 0,
            weight: 0.0
        };
        (geom.n_experts + 1) * geom.nodes
    ];
    let mut oracle_counts = vec![0u32; geom.n_experts + 1];
    let mut oracle_unique = 0u32;
    crate::cpu_ref::route_select_sort_cpu(
        &staged,
        &params,
        &mut oracle_rows,
        &mut oracle_counts,
        &mut oracle_unique,
    );
    let gpu_counts = rt.read_u32s(&bufs.counts, geom.n_experts + 1);
    if gpu_counts != oracle_counts {
        return Err(format!(
            "two-cb sort counts mismatch: gpu {gpu_counts:?} vs oracle {oracle_counts:?}"
        ));
    }
    let gpu_members = rt.read_u32s(&bufs.rows, (geom.n_experts + 1) * geom.nodes * 2);
    for (slot, count) in oracle_counts.iter().enumerate() {
        for k in 0..usize::try_from(*count).unwrap_or(0) {
            let idx = (slot * geom.nodes + k) * 2;
            let node = gpu_members[idx];
            let weight = f32::from_bits(gpu_members[idx + 1]);
            let want = &oracle_rows[slot * geom.nodes + k];
            if node != want.node || (weight - want.weight).abs() > 1e-6 {
                return Err(format!(
                    "two-cb sort member (slot {slot}, k {k}) mismatch: gpu ({node}, {weight}) vs oracle ({}, {})",
                    want.node, want.weight
                ));
            }
        }
    }
    let unique = rt.read_u32s(&bufs.summary, 1)[0];
    if usize::try_from(unique).unwrap_or(0) != usize::try_from(oracle_unique).unwrap_or(0) {
        return Err(format!(
            "two-cb unique-expert union mismatch: gpu {unique} vs oracle {oracle_unique}"
        ));
    }
    Ok(unique)
}
