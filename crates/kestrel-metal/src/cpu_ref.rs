//! CPU reference implementations of every Metal kernel (§5).
//! These are the correctness oracle: GPU shaders in `kernels.metal`
//! must match them (within f32 reassociation), and they keep the
//! engine correct on hosts without a Metal device.

use kestrel_convert::{Dtype, gemv_tiled};

/// Q4A64 GEMV over tiled quantized weights.
#[must_use]
pub fn gemv_q4a64_cpu(weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    gemv_tiled(weights, rows, cols, Dtype::Q4A64, x)
}

/// Execution model of the plane-split `gemv_q4a64` shader (§4.2, §5.2).
///
/// One 32-lane simdgroup per 8-row stripe; lane `l` owns row `l >> 2`
/// and the 64-column group `l & 3` of every 256-wide K tile. The lane's
/// 32 nibble bytes are read as two 16 B chunks (byte `j`: low nibble is
/// weight `k0 + chunk·32 + j`, high nibble `k0 + chunk·32 + 16 + j`).
/// Per tile the lane accumulates `d·Σ(q·x) + m·Σx` — the m-term hoisted
/// onto a precomputed Σx — and the four lanes of a row reduce with the
/// fixed xor-1/xor-2 tree that gives the kernel its batch-invariant
/// reduction order (§5.2). Zero-padding semantics match the shader:
/// `x[k]` reads as 0 beyond `cols`.
#[must_use]
pub fn gemv_q4a64_lanes_cpu(weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let (rows_pad, padded_cols) = kestrel_convert::pad_dims(rows, cols);
    let tiles_per_row = padded_cols / 256;
    let x_at = |k: usize| -> f32 { if k < cols { x[k] } else { 0.0 } };
    let mut y = vec![0.0f32; rows];
    let stripes = rows_pad / 8;
    for stripe in 0..stripes {
        let mut acc = [0.0f32; 32];
        for kt in 0..tiles_per_row {
            let tile = stripe * tiles_per_row + kt;
            let base = tile * 1152;
            for lane in 0..32usize {
                let row_in_stripe = lane >> 2;
                let group = lane & 3;
                let scale_off = base + 1024 + (row_in_stripe * 4 + group) * 4;
                let scale_d = kestrel_convert::f16_to_f32(u16::from_le_bytes([
                    weights[scale_off],
                    weights[scale_off + 1],
                ]));
                let scale_m = kestrel_convert::f16_to_f32(u16::from_le_bytes([
                    weights[scale_off + 2],
                    weights[scale_off + 3],
                ]));
                let k0 = group * 64;
                let mut qsum = 0.0f32;
                let mut xsum = 0.0f32;
                for chunk in 0..2usize {
                    for j in 0..16usize {
                        let byte = weights[base + chunk * 512 + lane * 16 + j];
                        let xa = x_at(kt * 256 + k0 + chunk * 32 + j);
                        let xb = x_at(kt * 256 + k0 + chunk * 32 + 16 + j);
                        qsum += f32::from(byte & 0x0f) * xa + f32::from(byte >> 4) * xb;
                        xsum += xa + xb;
                    }
                }
                acc[lane] += scale_d * qsum + scale_m * xsum;
            }
        }
        // Fixed-order tree over the four s-lanes of each row.
        for lane in 0..32usize {
            acc[lane] += acc[lane ^ 1];
        }
        for lane in 0..32usize {
            acc[lane] += acc[lane ^ 2];
        }
        for lane in (0..32usize).step_by(4) {
            let row = stripe * 8 + (lane >> 2);
            if row < rows {
                y[row] = acc[lane];
            }
        }
    }
    y
}

/// `silu(gate·x) * (up·x)` per intermediate channel.
#[must_use]
pub fn moe_gate_up_silu_cpu(
    gate: &[f32],
    up: &[f32],
    d: usize,
    inter: usize,
    x: &[f32],
) -> Vec<f32> {
    let dot = |w: &[f32], row: usize| -> f32 {
        w[row * d..(row + 1) * d]
            .iter()
            .zip(x)
            .map(|(a, b)| a * b)
            .sum()
    };
    (0..inter)
        .map(|i| {
            let g = dot(gate, i);
            let u = dot(up, i);
            (g / (1.0 + (-g).exp())) * u
        })
        .collect()
}

/// `Σ_e w_e · (down_e · in_e)` with `down` laid out `[topk][d][inter]`.
#[must_use]
pub fn moe_down_cpu(
    inputs: &[f32],
    down: &[f32],
    weights: &[f32],
    d: usize,
    inter: usize,
    topk: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    for e in 0..topk {
        let expert_in = &inputs[e * inter..(e + 1) * inter];
        for o in 0..d {
            let row = &down[(e * d + o) * inter..(e * d + o + 1) * inter];
            let dot: f32 = row.iter().zip(expert_in).map(|(a, b)| a * b).sum();
            out[o] += weights[e] * dot;
        }
    }
    out
}

/// Dense GEMV (router logits / LM-head rows over f32 weights).
#[must_use]
pub fn dense_gemv_cpu(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// GDN delta-rule step via the core reference (`kestrel_core::gdn`).
#[must_use]
pub fn gdn_recurrence_cpu(
    state: &mut [f32],
    geom: &kestrel_core::GdnGeom,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
) -> Vec<f32> {
    let input = kestrel_core::GdnInput {
        q: q.to_vec(),
        k: k.to_vec(),
        v: v.to_vec(),
        beta: beta.to_vec(),
        alpha: alpha.to_vec(),
    };
    kestrel_core::delta_rule_step(state, geom, &input)
}

/// Single-query softmax attention per head; K/V layout `[heads][seq][d]`.
#[must_use]
pub fn flash_decode_sparse_cpu(
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    heads: usize,
    seq: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; heads * d];
    if seq == 0 {
        return out;
    }
    let scale = 1.0 / (d as f32).sqrt();
    for h in 0..heads {
        let qh = &q[h * d..(h + 1) * d];
        let mut scores = vec![0.0f32; seq];
        let mut max = f32::NEG_INFINITY;
        for j in 0..seq {
            let kj = &k_all[(h * seq + j) * d..(h * seq + j + 1) * d];
            let s: f32 = qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
            scores[j] = s;
            max = max.max(s);
        }
        let mut denom = 0.0f32;
        let mut acc = vec![0.0f32; d];
        for j in 0..seq {
            let w = (scores[j] - max).exp();
            denom += w;
            let vj = &v_all[(h * seq + j) * d..(h * seq + j + 1) * d];
            for i in 0..d {
                acc[i] += w * vj[i];
            }
        }
        for i in 0..d {
            out[h * d + i] = acc[i] / denom;
        }
    }
    out
}

/// `x[i] += Σ_r table[hash_r % rows][i] · scale_r`.
pub fn engram_fuse_cpu(
    table: &[f32],
    rows: usize,
    d: usize,
    hashes: &[u32],
    scales: &[f32],
    x: &mut [f32],
) {
    for i in 0..d {
        let mut acc = 0.0f32;
        for (r, &h) in hashes.iter().enumerate() {
            let row = (h as usize) % rows;
            acc += table[row * d + i] * scales[r];
        }
        x[i] += acc;
    }
}

/// Residual add (MTP block output fuse).
#[must_use]
pub fn mtp_block_cpu(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Commit `src` into `dst` when `accepted` (ping-pong accept path).
pub fn accept_commit_cpu(dst: &mut [f32], src: &[f32], accepted: bool) {
    if accepted {
        dst.copy_from_slice(src);
    }
}

/// Zero out masked logits to `-inf` in place.
pub fn sample_mask_cpu(logits: &mut [f32], mask: &[u8]) {
    for (l, &m) in logits.iter_mut().zip(mask) {
        if m == 0 {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// CPU reference of the §5.7 `embed` dispatch (§6 `CB_A` prologue):
/// `hidden[node * d_model + i] = table[tokens[node] * d_model + i]`,
/// one row per active node in node order. Out-of-range ids (never
/// produced by the daemon — the forward validates tokens before
/// staging) yield a zero row, matching the kernel's bounds predicate.
#[must_use]
pub fn embed_cpu(table: &[f32], tokens: &[u32], vocab: usize, d_model: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens.len() * d_model];
    for (node, &t) in tokens.iter().enumerate() {
        let dst = &mut out[node * d_model..(node + 1) * d_model];
        if (t as usize) < vocab {
            let src = &table[t as usize * d_model..(t as usize + 1) * d_model];
            dst.copy_from_slice(src);
        }
    }
    out
}

/// CPU oracle of the §5.3 `route_select_sort` kernel: counting sort of
/// the staged `(node, expert)` pairs into expert-major rows so every
/// expert appears exactly once as a group (errata E6), members in node
/// order, and the shared expert always in the extra slot `n_experts`
/// (`u32::MAX` params.shared leaves that slot empty). Layout matches
/// the kernel's buffers exactly: `rows` is `(n_experts + 1) × w`
/// member slots (per-expert fixed capacity `w`), `counts` has
/// `n_experts + 1` entries, `unique` receives the routed-expert union
/// `U` (the §7.1 quantity the controller's `m_est` consumes).
///
/// # Panics
/// Panics if `rows`/`counts` do not match `(n_experts + 1) × w` /
/// `n_experts + 1` (caller contract, like slice indexing).
pub fn route_select_sort_cpu(
    sels: &[crate::two_cb::RouteSel],
    params: &crate::two_cb::SortParams,
    rows: &mut [crate::two_cb::RouteMember],
    counts: &mut [u32],
    unique: &mut u32,
) {
    use crate::two_cb::RouteMember;
    let w = params.w as usize;
    let n_experts = params.n_experts as usize;
    assert_eq!(rows.len(), (n_experts + 1) * w, "rows capacity");
    assert_eq!(counts.len(), n_experts + 1, "counts capacity");
    // Every expert slot scans the staged selections in node order —
    // the same fixed order the kernel thread `e` walks — so members
    // land in identical positions on both sides.
    for e in 0..n_experts {
        let mut c = 0usize;
        for n in 0..w {
            for k in 0..params.topk as usize {
                let sel = sels[n * params.topk as usize + k];
                if sel.expert as usize == e {
                    rows[e * w + c] = RouteMember {
                        node: sel.node,
                        weight: sel.weight,
                    };
                    c += 1;
                }
            }
        }
        counts[e] = u32::try_from(c).unwrap_or(u32::MAX);
    }
    // Shared expert: always last ("same dispatch, no extra launch").
    if params.shared == u32::MAX {
        counts[n_experts] = 0;
    } else {
        for n in 0..w {
            rows[n_experts * w + n] = RouteMember {
                node: u32::try_from(n).unwrap_or(u32::MAX),
                weight: 1.0,
            };
        }
        counts[n_experts] = params.w;
    }
    *unique = counts
        .iter()
        .take(n_experts)
        .filter(|&&c| c > 0)
        .count()
        .try_into()
        .unwrap_or(u32::MAX);
}

/// CPU mirror of the whole layer-0 decode block the two-CB graph
/// executes on the GPU (§6 `CB_A`/`CB_B`, Days 9–12 remaining slice):
/// embed row → `RMSNorm` over the `norm_attn` gains → fused q/k/v/β/α projections →
/// sigmoid squash → delta-rule step over the staged pre-step state →
/// out-projection → residual → `RMSNorm` over the `norm_moe` gains → router logits →
/// per-selected-expert `silu(gate·h)·(up·h)` → weighted `down` →
/// residual. Every primitive is the exact `kestrel-core` operation the
/// real forward runs (`rmsnorm`, `Matrix::matvec`,
/// `delta_rule_step`), in the same order, so the result is bitwise the
/// model's layer-0 computation (pinned by the `row3_layer_stack`
/// oracle test against a single-layer `ForwardState::decode_step`).
///
/// `pre_state` is the GDN layer-0 state **before** the token is
/// committed (the daemon stages it into the GPU state buffer before
/// `CB_A`); `selections` are the real routing selections the forward
/// recorded for layer 0 (`(expert, normalized weight)` in router-rank
/// order) — the same pairs staged into the sort and the expert
/// gather. The GPU verification compares every readable stage against
/// this oracle (fail-open, Axiom 5).
///
/// # Errors
/// A token outside the config vocab, a QSA layer 0 (no GDN block to
/// mirror), or weights that disagree with `config`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer0Oracle {
    /// The committed token's embedding row (the embed dispatch's
    /// bitwise target).
    pub embed_row: Vec<f32>,
    /// Fused q/k/v projections over the normed embed row.
    pub q: Vec<f32>,
    /// k projection.
    pub k: Vec<f32>,
    /// v projection.
    pub v: Vec<f32>,
    /// Squashed β (`sigmoid(wβ·h)`), per v-head.
    pub beta: Vec<f32>,
    /// Squashed α (`sigmoid(wα·h)`), per v-head.
    pub alpha: Vec<f32>,
    /// GDN layer-0 state after the delta-rule step.
    pub post_state: Vec<f32>,
    /// Recurrence output `Sᵀq` per v-head.
    pub gdn_out: Vec<f32>,
    /// Out-projection `wo·gdn_out`.
    pub proj: Vec<f32>,
    /// Post-attention hidden (`embed_row + proj`).
    pub post_attention: Vec<f32>,
    /// The router/`MoE` input `rmsnorm(post_attention, norm_moe)`.
    pub router_input: Vec<f32>,
    /// Layer-0 router logits over [`Self::router_input`].
    pub router_logits: Vec<f32>,
    /// `silu(gate·h)·(up·h)` per staged slot (router-rank order).
    pub gate_up: Vec<Vec<f32>>,
    /// Weighted expert-major `MoE` output.
    pub moe_out: Vec<f32>,
    /// Layer-0 output hidden (`post_attention + moe_out`) — the value
    /// the real forward's residual stream carries into layer 1.
    pub post_moe: Vec<f32>,
}

/// The `MoE` expert-compute half of the layer-0 mirror (§5.3): the
/// staged selections' `silu(gate·h)·(up·h)` per slot and the weighted,
/// fixed-expert-order `down` reduction. Returns the per-slot
/// intermediates (the GPU `inter` buffer's verification targets) and
/// the summed `MoE` output.
///
/// # Errors
/// A selection expert outside `config.n_experts`.
pub fn moe_expert_compute_cpu(
    config: &kestrel_core::ModelConfig,
    moe: &kestrel_core::forward::MoEWeights,
    router_input: &[f32],
    selections: &[(u32, f32)],
) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
    let d_model = config.d_model;
    let inter = config.expert_inter;
    let mut gate_up = Vec::with_capacity(selections.len());
    let mut moe_out = vec![0.0f32; d_model];
    for &(expert, weight) in selections {
        let expert_idx = usize::try_from(expert).unwrap_or(usize::MAX);
        if expert_idx >= config.n_experts {
            return Err(format!(
                "layer-0 mirror: selection expert {expert} out of range"
            ));
        }
        let act = moe_gate_up_silu_cpu(
            &moe.gate[expert_idx].data,
            &moe.up[expert_idx].data,
            d_model,
            inter,
            router_input,
        );
        gate_up.push(act.clone());
        let down_out = moe.down[expert_idx].matvec(&act);
        for (out_v, down_v) in moe_out.iter_mut().zip(down_out) {
            *out_v += weight * down_v;
        }
    }
    Ok((gate_up, moe_out))
}

/// Compute the [`Layer0Oracle`] mirror for one committed token.
///
/// # Errors
/// See the struct docs.
pub fn layer0_forward_cpu(
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<Layer0Oracle, String> {
    use kestrel_core::forward::AttnWeights;
    weights
        .validate(config)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let vocab = config.vocab;
    if usize::try_from(token).is_ok_and(|t| t >= vocab) {
        return Err(format!(
            "layer-0 mirror: token {token} out of vocab {vocab}"
        ));
    }
    let layer0 = weights
        .layers
        .first()
        .ok_or("layer-0 mirror: model has no layers")?;
    let gw = match &layer0.attn {
        AttnWeights::Gdn(g) => g,
        AttnWeights::Qsa(_) => {
            return Err("layer-0 mirror: layer 0 is a QSA layer; the two-CB \
                        graph mirrors the GDN block"
                .to_string());
        }
    };
    let geom = kestrel_core::GdnGeom::from_config(config);
    if pre_state.len() != geom.state_elems() {
        return Err(format!(
            "layer-0 mirror: pre-state holds {} elems, geometry needs {}",
            pre_state.len(),
            geom.state_elems()
        ));
    }
    let embed_row = weights
        .embed
        .row(usize::try_from(token).unwrap_or(usize::MAX))
        .to_vec();
    let normed = kestrel_core::forward::rmsnorm(&embed_row, &layer0.norm_attn)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let gdn_q = gw.wq.matvec(&normed);
    let gdn_k = gw.wk.matvec(&normed);
    let gdn_v = gw.wv.matvec(&normed);
    let squash = |raw: Vec<f32>| {
        raw.iter()
            .map(|&raw_v| 1.0 / (1.0 + (-raw_v).exp()))
            .collect::<Vec<f32>>()
    };
    let beta = squash(gw.w_beta.matvec(&normed));
    let alpha = squash(gw.w_alpha.matvec(&normed));
    let mut state = pre_state.to_vec();
    let gdn_out = kestrel_core::delta_rule_step(
        &mut state,
        &geom,
        &kestrel_core::GdnInput {
            q: gdn_q.clone(),
            k: gdn_k.clone(),
            v: gdn_v.clone(),
            beta: beta.clone(),
            alpha: alpha.clone(),
        },
    );
    let proj_out = gw.wo.matvec(&gdn_out);
    let post_attention: Vec<f32> = embed_row
        .iter()
        .zip(&proj_out)
        .map(|(a, b)| a + b)
        .collect();
    let router_input = kestrel_core::forward::rmsnorm(&post_attention, &layer0.norm_moe)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let router_logits = layer0.moe.router.matvec(&router_input);
    let (gate_up, moe_out) =
        moe_expert_compute_cpu(config, &layer0.moe, &router_input, selections)?;
    let mut post_moe = post_attention.clone();
    for (x, m) in post_moe.iter_mut().zip(&moe_out) {
        *x += *m;
    }
    Ok(Layer0Oracle {
        embed_row,
        q: gdn_q,
        k: gdn_k,
        v: gdn_v,
        beta,
        alpha,
        post_state: state,
        gdn_out,
        proj: proj_out,
        post_attention,
        router_input,
        router_logits,
        gate_up,
        moe_out,
        post_moe,
    })
}

/// Per-layer mirror of the decode stack: one GDN layer block (§5.4
/// attention chain + §5.3 expert block) exactly as the real forward's
/// `decode_step` runs it.
#[derive(Debug, Clone, PartialEq)]
pub struct StackLayerOracle {
    /// Fused q/k/v projections over the normed stream.
    pub q: Vec<f32>,
    /// k projection.
    pub k: Vec<f32>,
    /// v projection.
    pub v: Vec<f32>,
    /// Squashed β (`sigmoid(wβ·h)`), per v-head.
    pub beta: Vec<f32>,
    /// Squashed α (`sigmoid(wα·h)`), per v-head.
    pub alpha: Vec<f32>,
    /// This layer's GDN state after the delta-rule step.
    pub post_state: Vec<f32>,
    /// Recurrence output `Sᵀq` per v-head.
    pub gdn_out: Vec<f32>,
    /// Out-projection `wo·gdn_out`.
    pub proj: Vec<f32>,
    /// The router/`MoE` input `rmsnorm(post_attention, norm_moe)`.
    pub router_input: Vec<f32>,
    /// This layer's router logits over [`Self::router_input`].
    pub router_logits: Vec<f32>,
    /// `silu(gate·h)·(up·h)` per staged slot (router-rank order).
    pub gate_up: Vec<Vec<f32>>,
    /// Weighted expert-major `MoE` output.
    pub moe_out: Vec<f32>,
    /// The residual stream after this layer — layer `l+1`'s attention
    /// input, and the final layer's is the head input.
    pub post_moe: Vec<f32>,
}

/// Full decode-stack mirror for one committed token (§5.7 "30 × GDN
/// layer + `MoE`" + §5.6 head): the embed row, every layer's GDN block
/// chained through the residual stream, and the final
/// `rmsnorm(final_norm)` + `lm_head` logits — bitwise
/// [`kestrel_core::forward::ForwardState::decode_step`] +
/// [`kestrel_core::forward::ForwardState::logits`] for GDN-only
/// geometries (pinned by the `row3_layer_stack` tests). This is the
/// verification target for the §6 stack graph's GPU stages (fail-open,
/// Axiom 5).
///
/// # Errors
/// A QSA layer anywhere in the stack (the in-ICB QSA blocks are the
/// next slice), a token outside the config vocab, per-layer state or
/// selection counts that disagree with the config, a pre-state slice
/// with the wrong element count, a selection expert outside
/// `n_experts`, or weights that disagree with `config`.
#[derive(Debug, Clone, PartialEq)]
pub struct StackOracle {
    /// The committed token's embedding row (the embed dispatch's
    /// bitwise target).
    pub embed_row: Vec<f32>,
    /// One mirror per model layer, in stack order.
    pub layers: Vec<StackLayerOracle>,
    /// The §5.6 head output `lm_head · rmsnorm(final_norm, hidden)`.
    pub logits: Vec<f32>,
}

/// One GDN layer's mirror (the per-layer body of
/// [`decode_stack_cpu`]): attention chain + `MoE` block over the
/// incoming stream `x`, exactly as the real forward's layer pass runs.
///
/// # Errors
/// A QSA layer, a selection expert outside `n_experts`, or a norm
/// shape mismatch.
fn stack_layer_cpu(
    config: &kestrel_core::ModelConfig,
    lw: &kestrel_core::forward::LayerWeights,
    l: usize,
    x: &[f32],
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<StackLayerOracle, String> {
    use kestrel_core::forward::AttnWeights;
    let gw = match &lw.attn {
        AttnWeights::Gdn(g) => g,
        AttnWeights::Qsa(_) => {
            return Err(format!("stack mirror: layer {l} is a QSA layer"));
        }
    };
    let geom = kestrel_core::GdnGeom::from_config(config);
    if pre_state.len() != geom.state_elems() {
        return Err(format!(
            "stack mirror: layer-{l} pre-state holds {} elems, geometry needs {}",
            pre_state.len(),
            geom.state_elems()
        ));
    }
    let normed = kestrel_core::forward::rmsnorm(x, &lw.norm_attn)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let gdn_q = gw.wq.matvec(&normed);
    let gdn_k = gw.wk.matvec(&normed);
    let gdn_v = gw.wv.matvec(&normed);
    let squash = |raw: Vec<f32>| {
        raw.iter()
            .map(|&raw_v| 1.0 / (1.0 + (-raw_v).exp()))
            .collect::<Vec<f32>>()
    };
    let beta = squash(gw.w_beta.matvec(&normed));
    let alpha = squash(gw.w_alpha.matvec(&normed));
    let mut state = pre_state.to_vec();
    let gdn_out = kestrel_core::delta_rule_step(
        &mut state,
        &geom,
        &kestrel_core::GdnInput {
            q: gdn_q.clone(),
            k: gdn_k.clone(),
            v: gdn_v.clone(),
            beta: beta.clone(),
            alpha: alpha.clone(),
        },
    );
    let proj_out = gw.wo.matvec(&gdn_out);
    let mut post_attention = x.to_vec();
    for (x_v, p) in post_attention.iter_mut().zip(&proj_out) {
        *x_v += *p;
    }
    let router_input = kestrel_core::forward::rmsnorm(&post_attention, &lw.norm_moe)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let router_logits = lw.moe.router.matvec(&router_input);
    let (gate_up, moe_out) = moe_expert_compute_cpu(config, &lw.moe, &router_input, selections)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let mut post_moe = post_attention;
    for (x_v, m) in post_moe.iter_mut().zip(&moe_out) {
        *x_v += *m;
    }
    Ok(StackLayerOracle {
        q: gdn_q,
        k: gdn_k,
        v: gdn_v,
        beta,
        alpha,
        post_state: state,
        gdn_out,
        proj: proj_out,
        router_input,
        router_logits,
        gate_up,
        moe_out,
        post_moe,
    })
}

/// Compute the [`StackOracle`] mirror for one committed token over the
/// whole layer stack.
///
/// # Errors
/// See the struct docs.
pub fn decode_stack_cpu(
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_states: &[Vec<f32>],
    selections: &[Vec<(u32, f32)>],
) -> Result<StackOracle, String> {
    if config.n_qsa_layers != 0 {
        return Err(format!(
            "stack mirror: config holds {} QSA layers; the in-ICB QSA \
             blocks are the next layer-stack slice",
            config.n_qsa_layers
        ));
    }
    weights
        .validate(config)
        .map_err(|e| format!("stack mirror: {e}"))?;
    let vocab = config.vocab;
    if usize::try_from(token).is_ok_and(|t| t >= vocab) {
        return Err(format!("stack mirror: token {token} out of vocab {vocab}"));
    }
    if pre_states.len() != config.n_gdn_layers {
        return Err(format!(
            "stack mirror: {} pre-state slices for {} GDN layers",
            pre_states.len(),
            config.n_gdn_layers
        ));
    }
    if selections.len() != config.n_layers {
        return Err(format!(
            "stack mirror: {} selection sets for {} layers",
            selections.len(),
            config.n_layers
        ));
    }
    let embed_row = weights
        .embed
        .row(usize::try_from(token).unwrap_or(usize::MAX))
        .to_vec();
    let mut x = embed_row.clone();
    let mut layers = Vec::with_capacity(config.n_layers);
    for (l, lw) in weights.layers.iter().enumerate() {
        let layer = stack_layer_cpu(config, lw, l, &x, &pre_states[l], &selections[l])?;
        x.clone_from(&layer.post_moe);
        layers.push(layer);
    }
    // §5.6 head: the same final norm + `lm_head` the real forward's
    // `ForwardState::logits` runs over the post-stack hidden.
    let normed = kestrel_core::forward::rmsnorm(&x, &weights.final_norm)
        .map_err(|e| format!("stack mirror: head: {e}"))?;
    let logits = weights.lm_head.matvec(&normed);
    Ok(StackOracle {
        embed_row,
        layers,
        logits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_convert::quantize_matrix;

    #[test]
    fn gate_up_silu_math() {
        // gate row [1,0]·x=2 → silu=2·σ(2); up row [0,1]·x=3 → 3.
        let gate = vec![1.0, 0.0];
        let up = vec![0.0, 1.0];
        let out = moe_gate_up_silu_cpu(&gate, &up, 2, 1, &[2.0, 3.0]);
        let expected = (2.0 / (1.0 + (-2.0f32).exp())) * 3.0;
        assert!((out[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn moe_down_combines_experts() {
        // topk=2, d=1, inter=1: out = 0.5*(2*3) + 2.0*(5*7) = 3 + 70 = 73.
        let out = moe_down_cpu(&[3.0, 7.0], &[2.0, 5.0], &[0.5, 2.0], 1, 1, 2);
        assert_eq!(out, vec![73.0]);
    }

    #[test]
    fn gemv_matches_dense_reference() {
        let (rows, cols) = (8usize, 256usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 31.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 5) as f32 * 0.2).collect();
        let q = quantize_matrix(&w, rows, cols, Dtype::Q4A64);
        let yq = gemv_q4a64_cpu(&q, rows, cols, &x);
        let yd = dense_gemv_cpu(&w, rows, cols, &x);
        for (a, b) in yq.iter().zip(&yd) {
            assert!((a - b).abs() < 1.0, "{a} vs {b}");
        }
    }

    #[test]
    fn lanes_model_matches_tiled_gemv() {
        // 3 stripes (24 padded rows) x 2 K-tiles: every lane path and
        // the xor-tree reduce run; padded rows are cropped.
        let (rows, cols) = (20usize, 512usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 31.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 * 0.2).collect();
        let q = quantize_matrix(&w, rows, cols, Dtype::Q4A64);
        let lanes = gemv_q4a64_lanes_cpu(&q, rows, cols, &x);
        let tiled = gemv_q4a64_cpu(&q, rows, cols, &x);
        assert_eq!(lanes.len(), tiled.len());
        for (a, b) in lanes.iter().zip(&tiled) {
            assert!((a - b).abs() < 1e-3, "lanes {a} vs tiled {b}");
        }
    }

    #[test]
    fn flash_attention_uniform_over_equal_scores() {
        // q=0 → uniform weights → mean of V.
        let q = vec![0.0f32; 2];
        let k = vec![1.0f32; 4]; // heads=1 seq=2 d=2
        let v = vec![1.0, 3.0, 5.0, 7.0];
        let out = flash_decode_sparse_cpu(&q, &k, &v, 1, 2, 2);
        assert!((out[0] - 3.0).abs() < 1e-6 && (out[1] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn engram_and_mask_and_commit() {
        let mut x = vec![1.0f32, 1.0];
        // rows=2,d=2; hash 3%2=1 → row1 [10,20] * 0.5 → +[5,10].
        engram_fuse_cpu(&[0.0, 0.0, 10.0, 20.0], 2, 2, &[3], &[0.5], &mut x);
        assert_eq!(x, vec![6.0, 11.0]);
        let mut logits = vec![1.0f32, 2.0, 3.0];
        sample_mask_cpu(&mut logits, &[1, 0, 1]);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        let mut dst = vec![0.0f32; 2];
        accept_commit_cpu(&mut dst, &[4.0, 5.0], false);
        assert_eq!(dst, vec![0.0, 0.0]);
        accept_commit_cpu(&mut dst, &[4.0, 5.0], true);
        assert_eq!(dst, vec![4.0, 5.0]);
        assert_eq!(mtp_block_cpu(&[1.0, 2.0], &[3.0, 4.0]), vec![4.0, 6.0]);
    }
}
