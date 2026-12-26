// Kestrel spec kernels (§5). Tile layouts match kestrel-convert exactly.
#include <metal_stdlib>
using namespace metal;

// ---- §6 CB_A embed dispatch (Days 9–12 slice 3: model graph in the ICBs) ----

// The embed kernel's params window: the Frame's bytes 36..48
// (two_cb::EmbedParams::FRAME_OFFSET), bound by the static ICB embed
// command as its params — per-iteration state flows only through the
// argument buffer (§5.1).
struct EmbedParams { uint n_nodes; uint vocab; uint d_model; };

// Embed the active tree nodes (§5.7 "embed (tree nodes)"; §6 "CB_A(i+1)
// (embed + layers 0–1) … consumes the next window's tokens from a GPU
// buffer"): hidden[node * d_model + i] = table[tokens[node] * d_model + i].
// One thread per (node, dim); out-of-range ids (never produced by the
// daemon — the forward validates tokens before staging) read as a zero
// row instead of touching the table.
kernel void embed(device const float* table [[buffer(0)]],
                  device const uint* tokens [[buffer(1)]],
                  device float* hidden [[buffer(2)]],
                  constant EmbedParams& p [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.n_nodes * p.d_model) return;
    uint node = i / p.d_model;
    uint dim = i % p.d_model;
    uint t = tokens[node];
    hidden[i] = (t < p.vocab) ? table[(t * p.d_model) + dim] : 0.0f;
}

struct GemvParams { uint rows; uint cols; uint padded_cols; };

// Q4A64 GEMV over plane-split T8×256 tiles (§4.2, §5.2): one 32-lane
// simdgroup per 8-row stripe; lane l owns row r = l>>2 and the 64-column
// group s = l&3. The lane's 32 nibble bytes are read as two 16 B vector
// loads (coalesced 512 B simdgroup transactions); per tile it accumulates
// d·Σ(q·x) + m·Σx with the m-term hoisted onto a precomputed Σx, and the
// four s-lanes of a row reduce with the fixed xor-1/xor-2 tree that keeps
// the reduction order batch-invariant. The kernel matches
// cpu_ref::gemv_q4a64_lanes_cpu exactly (same order) and
// gemv_q4a64_cpu/gemv_tiled up to f32 reassociation.
static inline float dot8(uint v, uint k0, uint koff, threadgroup const float* xs) {
    // bytes koff..koff+3 of lane l's chunk: low nibbles are weights
    // k0+koff+t, high nibbles k0+koff+16+t (§4.2 plane ordering).
    return float(v & 0xFu)         * xs[k0 + koff]      + float((v >> 4) & 0xFu)  * xs[k0 + koff + 16]
         + float((v >> 8) & 0xFu)  * xs[k0 + koff + 1]  + float((v >> 12) & 0xFu) * xs[k0 + koff + 17]
         + float((v >> 16) & 0xFu) * xs[k0 + koff + 2]  + float((v >> 20) & 0xFu) * xs[k0 + koff + 18]
         + float((v >> 24) & 0xFu) * xs[k0 + koff + 3]  + float((v >> 28) & 0xFu) * xs[k0 + koff + 19];
}

kernel void gemv_q4a64(device const uchar* W [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant GemvParams& p [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_position_in_threadgroup]]) {
    const uint stripe = tg;                    // one 8-row stripe per threadgroup
    const uint r = lane >> 2;                  // row within the stripe
    const uint s = lane & 3;                   // 64-column group within the tile
    const uint row = stripe * 8u + r;
    const uint tiles_per_row = p.padded_cols / 256u;
    threadgroup float xs[256];
    float acc = 0.0f;
    for (uint kt = 0u; kt < tiles_per_row; kt++) {
        // Stage this tile's 256-wide input chunk once per threadgroup;
        // columns beyond cols read as 0 (matches the zero-padded tiles).
        for (uint i = lane; i < 256u; i += 32u) {
            const uint k = kt * 256u + i;
            xs[i] = (k < p.cols) ? x[k] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint tile = stripe * tiles_per_row + kt;
        const uint base = tile * 1152u;
        // Two coalesced 16 B loads: the lane's whole 64-weight slice.
        const uint4 c0 = *reinterpret_cast<device const uint4*>(W + base + 16u * lane);
        const uint4 c1 = *reinterpret_cast<device const uint4*>(W + base + 512u + 16u * lane);
        const half2 dm = *reinterpret_cast<device const half2*>(W + base + 1024u + (r * 4u + s) * 4u);
        const uint k0 = s * 64u;
        float qsum = dot8(c0.x, k0, 0u, xs) + dot8(c0.y, k0, 4u, xs)
                   + dot8(c0.z, k0, 8u, xs) + dot8(c0.w, k0, 12u, xs)
                   + dot8(c1.x, k0, 32u, xs) + dot8(c1.y, k0, 36u, xs)
                   + dot8(c1.z, k0, 40u, xs) + dot8(c1.w, k0, 44u, xs);
        float xsum = 0.0f;
        for (uint j = 0u; j < 64u; j++) {
            xsum += xs[k0 + j];
        }
        acc += float(dm[0]) * qsum + float(dm[1]) * xsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Fixed-order 4-lane tree over s: every window shape reduces
    // identically (batch-invariance, §5.2).
    acc += simd_shuffle_xor(acc, 1u);
    acc += simd_shuffle_xor(acc, 2u);
    if (s == 0u && row < p.rows) {
        y[row] = acc;
    }
}

struct MatParams { uint rows; uint cols; };

// §5.3 router_logits with the §5.2 norm fold: the router projection over
// the raw post-attention stream, each thread recomputing the RMSNorm over
// K=d_model in its prologue ("each TG recomputes the norm — cheaper than
// a dispatch") — bitwise the separate rmsnorm → dense_gemv sequence (same
// op order), one dispatch instead of two.
kernel void router_logits(device const float* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device const float* gain [[buffer(2)]],
                          device float* y [[buffer(3)]],
                          constant MatParams& p [[buffer(4)]],
                          uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) return;
    float ss = 0.0f;
    for (uint k = 0u; k < p.cols; k++) {
        ss += x[k] * x[k];
    }
    float inv = 1.0f / sqrt(ss / float(p.cols) + 1e-6f);
    float acc = 0.0f;
    for (uint k = 0u; k < p.cols; k++) {
        acc += W[r * p.cols + k] * (x[k] * inv * gain[k]);
    }
    y[r] = acc;
}

// §5.4 gdn_inproj (Days 27–28 prologue/epilogue fusion): the norm-folded
// prologue + the five fused q,k,v,β,α in-projections + the sigmoid squash
// on the β/α segments ("fused q,k,v,β,gate + … norm-folded prologue") —
// one dispatch replacing the separate rmsnorm, five dense GEMVs and the
// two sigmoid squashes. One thread per output element of node 0's window
// (surplus threads of a wider staged window early-exit, §5.1 predication);
// the normed input is recomputed per thread bitwise the rmsnorm kernel
// (same op order), so every projection is bitwise the unfused sequence.
struct GdnInprojParams { uint d; uint rows_q; uint rows_k; uint rows_v; uint rows_ba; };

kernel void gdn_inproj(device const float* wq [[buffer(0)]],
                       device const float* wk [[buffer(1)]],
                       device const float* wv [[buffer(2)]],
                       device const float* w_beta [[buffer(3)]],
                       device const float* w_alpha [[buffer(4)]],
                       device const float* x [[buffer(5)]],
                       device const float* gain [[buffer(6)]],
                       device float* q [[buffer(7)]],
                       device float* k [[buffer(8)]],
                       device float* v [[buffer(9)]],
                       device float* beta [[buffer(10)]],
                       device float* alpha [[buffer(11)]],
                       constant GdnInprojParams& p [[buffer(12)]],
                       uint t [[thread_position_in_grid]]) {
    const uint rows_qk = p.rows_q + p.rows_k;
    const uint rows_qkv = rows_qk + p.rows_v;
    const uint rows_total = rows_qkv + p.rows_ba + p.rows_ba;
    if (t >= rows_total) return;
    float ss = 0.0f;
    for (uint i = 0u; i < p.d; i++) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrt(ss / float(p.d) + 1e-6f);
    device const float* w;
    device float* out;
    uint r;
    bool squash;
    if (t < p.rows_q) {
        w = wq; out = q; r = t; squash = false;
    } else if (t < rows_qk) {
        w = wk; out = k; r = t - p.rows_q; squash = false;
    } else if (t < rows_qkv) {
        w = wv; out = v; r = t - rows_qk; squash = false;
    } else if (t < rows_qkv + p.rows_ba) {
        w = w_beta; out = beta; r = t - rows_qkv; squash = true;
    } else {
        w = w_alpha; out = alpha; r = t - rows_qkv - p.rows_ba; squash = true;
    }
    float acc = 0.0f;
    for (uint i = 0u; i < p.d; i++) {
        acc += w[r * p.d + i] * (x[i] * inv * gain[i]);
    }
    // §5.4: raw β/α projections through the sigmoid (1/(1+e^-x), the
    // forward's squash — bitwise the separate sigmoid dispatch).
    out[r] = squash ? (1.0f / (1.0f + exp(-acc))) : acc;
}

kernel void lm_head_rows(device const float* W [[buffer(0)]],
                         device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant MatParams& p [[buffer(3)]],
                         uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) return;
    float acc = 0.0f;
    for (uint k = 0; k < p.cols; k++) {
        acc += W[r * p.cols + k] * x[k];
    }
    y[r] = acc;
}

struct MoeParams { uint d; uint inter; uint topk; };

static inline float silu(float v) { return v / (1.0f + exp(-v)); }

// §5.3 moe_gate_up_silu with the §5.1 maximum-grid fusion (Days 27–28):
// one dispatch covers all `topk` staged slots ("maximum-size grids with
// early-exit predication … never by re-encoding") — thread i owns slot
// `i / inter`'s intermediate element `i % inter`, the slot's gathered
// gate/up matrices riding one staged arena each (slot-major, §5.3
// expert-major gather). The norm fold (§5.2) recomputes the RMSNorm over
// d_model per thread — bitwise the separate rmsnorm the unfused slots
// read — so every slot's `silu(gate·h)·(up·h)` is bitwise the unfused
// per-slot dispatch's.
kernel void moe_gate_up_silu(device const float* gates [[buffer(0)]],
                             device const float* ups [[buffer(1)]],
                             device const float* x [[buffer(2)]],
                             device const float* gain [[buffer(3)]],
                             device float* out [[buffer(4)]],
                             constant MoeParams& p [[buffer(5)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.topk * p.inter) return;
    const uint slot = i / p.inter;
    const uint idx = i % p.inter;
    device const float* gate = gates + slot * p.inter * p.d;
    device const float* up = ups + slot * p.inter * p.d;
    float ss = 0.0f;
    for (uint k = 0u; k < p.d; k++) {
        ss += x[k] * x[k];
    }
    float inv = 1.0f / sqrt(ss / float(p.d) + 1e-6f);
    float g = 0.0f;
    float u = 0.0f;
    for (uint k = 0u; k < p.d; k++) {
        float h = x[k] * inv * gain[k];
        g += gate[idx * p.d + k] * h;
        u += up[idx * p.d + k] * h;
    }
    out[i] = silu(g) * u;
}

// §5.3 moe_down with the residual epilogue (Days 27–28): the weighted
// expert-major reduction writes the next residual stream directly —
// "x_next = residual + Σ partials(≤9 per node) in fixed expert order (no
// float atomics, deterministic)" — replacing the separate moe_down +
// residual_add dispatches. Expert e's down matrix rides the staged arena
// at offset `(e·d + o)·inter`; the accumulation order is the unfused
// kernel's (experts ascending, elements ascending), so the sum is bitwise
// and `x[o] + acc` is the residual_add's `x[o] + moe_out[o]` exactly.
kernel void moe_down_residual(device const float* inputs [[buffer(0)]],
                              device const float* down [[buffer(1)]],
                              device const float* weights [[buffer(2)]],
                              device float* x [[buffer(3)]],
                              constant MoeParams& p [[buffer(4)]],
                              uint o [[thread_position_in_grid]]) {
    if (o >= p.d) return;
    float acc = 0.0f;
    for (uint e = 0u; e < p.topk; e++) {
        float dot = 0.0f;
        for (uint k = 0u; k < p.inter; k++) {
            dot += down[(e * p.d + o) * p.inter + k] * inputs[e * p.inter + k];
        }
        acc += weights[e] * dot;
    }
    x[o] += acc;
}

struct GdnParams { uint v_heads; uint qk_heads; uint d; };

// One thread per v-head: err = v − S·k; S ← αS + β·err⊗k; out = S·q.
kernel void gdn_recurrence(device float* state [[buffer(0)]],
                           device const float* q [[buffer(1)]],
                           device const float* k [[buffer(2)]],
                           device const float* v [[buffer(3)]],
                           device const float* beta [[buffer(4)]],
                           device const float* alpha [[buffer(5)]],
                           device float* out [[buffer(6)]],
                           constant GdnParams& p [[buffer(7)]],
                           uint h [[thread_position_in_grid]]) {
    if (h >= p.v_heads) return;
    uint d = p.d;
    uint group = p.v_heads / p.qk_heads;
    uint qk = h / group;
    uint s_off = h * d * d;
    float err[128];
    for (uint i = 0; i < d; i++) {
        float acc = 0.0f;
        for (uint j = 0; j < d; j++) {
            acc += state[s_off + i * d + j] * k[qk * d + j];
        }
        err[i] = v[h * d + i] - acc;
    }
    for (uint i = 0; i < d; i++) {
        float acc = 0.0f;
        for (uint j = 0; j < d; j++) {
            uint idx = s_off + i * d + j;
            state[idx] = alpha[h] * state[idx] + beta[h] * err[i] * k[qk * d + j];
            acc += state[idx] * q[qk * d + j];
        }
        out[h * d + i] = acc;
    }
}

struct FlashParams { uint heads; uint seq; uint d; };

// ---- §5.5 paged sparse decode (Days 9–12 hybrid slice) ----

// QSA per-iteration window (the Frame's bytes 48..56, bound by the
// static ICB command at two_cb::QsaParams::FRAME_OFFSET): the decode
// window's rope position and committed KV length — per-iteration state
// flows only through the argument buffer (§5.1), the ICB is never
// re-encoded (§6.6).
struct QsaFrame { uint pos; uint kv_len; };

// Map a linear gather index to its (slot, is_self) source over the
// selected pages in rank order — per page, committed slots ascending
// then the self slot (the forward's gather order). Returns false past
// the gather set.
static inline bool qsa_gather_slot(uint t,
                                   device const uint* sel_pages,
                                   uint sel_count,
                                   device const uint* page_counts,
                                   uint self_page,
                                   uint pt,
                                   uint kv_len,
                                   thread uint* slot,
                                   thread bool* is_self) {
    uint remaining = t;
    for (uint s = 0u; s < sel_count; s++) {
        const uint page = sel_pages[s];
        if (page == 0xFFFFFFFFu) continue;
        const uint committed = page_counts[page];
        const uint sources = committed + ((page == self_page) ? 1u : 0u);
        if (remaining < sources) {
            *is_self = remaining >= committed;
            *slot = *is_self ? kv_len : (page * pt + remaining);
            return true;
        }
        remaining -= sources;
    }
    return false;
}

// §5.5 flash_decode_sparse (paged, Q8): one thread per q-head walks the
// selected pages' committed slots (ascending) plus the self slot when
// the page holds the query position, scoring q·K with inline Q8
// dequant (byte × per-32-group scale), then a max-shifted softmax over
// the gathered set in gather order and the weighted V sum — the exact
// order cpu_ref::flash_decode_sparse_cpu runs (scores recomputed per
// pass: the same fixed-order arithmetic, identical f32 values).
struct QsaFlashParams { uint heads; uint kv_heads; uint head_dim; uint page_tokens; uint sel_pages; };

kernel void flash_decode_sparse(device const float* q_rope [[buffer(0)]],
                                device const uchar* k_q8 [[buffer(1)]],
                                device const float* k_scales [[buffer(2)]],
                                device const uchar* v_q8 [[buffer(3)]],
                                device const float* v_scales [[buffer(4)]],
                                device const uint* sel_pages [[buffer(5)]],
                                device const uint* page_counts [[buffer(6)]],
                                device float* attn_out [[buffer(7)]],
                                constant QsaFrame& f [[buffer(8)]],
                                constant QsaFlashParams& p [[buffer(9)]],
                                uint h [[thread_position_in_grid]]) {
    if (h >= p.heads) return;
    const uint dh = p.head_dim;
    const uint half = p.kv_heads * dh;
    const uint groups = half / 32u;
    const uint group = p.heads / p.kv_heads;
    const uint hv = h / group;
    const uint pt = p.page_tokens;
    const uint kv_len = f.kv_len;
    const uint self_page = (kv_len == 0u) ? 0xFFFFFFFFu : kv_len / pt;
    const float attn_scale = 1.0f / sqrt(float(dh));
    // Zero this head's row first: the accumulation below must start
    // from zero on every iteration (the buffer persists across them).
    for (uint i = 0u; i < dh; i++) {
        attn_out[h * dh + i] = 0.0f;
    }
    // Gather set size (the selection always carries ≥1 source: the
    // self token's page scores with count ≥ 1).
    uint total = 0u;
    for (uint s = 0u; s < p.sel_pages; s++) {
        const uint page = sel_pages[s];
        if (page == 0xFFFFFFFFu) continue;
        total += page_counts[page] + ((page == self_page) ? 1u : 0u);
    }
    if (total == 0u) return;
    float max_score = -INFINITY;
    float denom = 0.0f;
    uint slot = 0u;
    bool is_self = false;
    // pass 0: max over the gathered scores.
    for (uint t = 0u; t < total; t++) {
        if (!qsa_gather_slot(t, sel_pages, p.sel_pages, page_counts, self_page, pt, kv_len, &slot, &is_self)) break;
        const uint elem = hv * dh;
        float sc = 0.0f;
        for (uint i = 0u; i < dh; i++) {
            const float k = float(as_type<int8_t>(k_q8[slot * half + elem + i])) * k_scales[slot * groups + (elem + i) / 32u];
            sc += q_rope[h * dh + i] * k;
        }
        max_score = max(max_score, sc * attn_scale);
    }
    // pass 1: denominator (same fixed order).
    for (uint t = 0u; t < total; t++) {
        if (!qsa_gather_slot(t, sel_pages, p.sel_pages, page_counts, self_page, pt, kv_len, &slot, &is_self)) break;
        const uint elem = hv * dh;
        float sc = 0.0f;
        for (uint i = 0u; i < dh; i++) {
            const float k = float(as_type<int8_t>(k_q8[slot * half + elem + i])) * k_scales[slot * groups + (elem + i) / 32u];
            sc += q_rope[h * dh + i] * k;
        }
        denom += exp(sc * attn_scale - max_score);
    }
    if (denom <= 0.0f) denom = 1.0f;
    // pass 2: weighted V sum per source, per element (the forward's
    // order: `out += w · v / denom` inside the source loop).
    for (uint t = 0u; t < total; t++) {
        if (!qsa_gather_slot(t, sel_pages, p.sel_pages, page_counts, self_page, pt, kv_len, &slot, &is_self)) break;
        const uint elem = hv * dh;
        float sc = 0.0f;
        for (uint i = 0u; i < dh; i++) {
            const float k = float(as_type<int8_t>(k_q8[slot * half + elem + i])) * k_scales[slot * groups + (elem + i) / 32u];
            sc += q_rope[h * dh + i] * k;
        }
        const float w = exp(sc * attn_scale - max_score);
        for (uint i = 0u; i < dh; i++) {
            const float v = float(as_type<int8_t>(v_q8[slot * half + elem + i])) * v_scales[slot * groups + (elem + i) / 32u];
            attn_out[h * dh + i] += w * v / denom;
        }
    }
}

// §5.5 qkv_rope_append (Days 9–12 hybrid slice): rope-rotate the raw q
// and k projections at the Frame's rope position, then Q8A32-quantize
// the rotated K and the raw V into the layer's KV staging slot at index
// kv_len — "writes Q8 KV into staging slots; commit is pointer-only"
// (the host commits the store). Quantization is per 32-element group
// (scale = max|x|/127, round-half-away, clamp ±127) with one 32-lane
// threadgroup per group — the exact bytes kestrel_core::quantize_q8a32
// produces and cpu_ref::qkv_rope_append_cpu mirrors. The rope rotation
// mirrors kestrel_core::forward::rope_rows exactly (pair index i:
// lo = a·sin − b·cos, hi = b·sin + a·cos — the forward's sin_cos
// binding). Grid: one 32-thread threadgroup per K group, per V group,
// then the q elements.
struct QsaAppendParams { uint q_total; uint kv_half; uint head_dim; float theta; uint d; };

// §5.5 qkv_rope_append with the Days 27–28 projection fusion: the §5.2
// norm fold + the q/k/v projections fold into the append prologue — one
// dispatch replacing the separate rmsnorm and the three dense GEMVs ("QSA
// layer (4)": append · block-select · flash · reduce, §5.7). Each thread
// projects its element's dot (and its rope partner's, ascending k — the
// unfused GEMV's order, so bitwise the separate rmsnorm → dense_gemv →
// append sequence) against the recomputed normed stream, then ropes and
// Q8-quantizes exactly as before: K/V groups of 32 elements ride one
// 32-lane threadgroup each (the simdgroup IS the group), q groups rope
// pairwise.
kernel void qkv_rope_append(device const float* wq [[buffer(0)]],
                            device const float* wk [[buffer(1)]],
                            device const float* wv [[buffer(2)]],
                            device const float* x [[buffer(3)]],
                            device const float* gain [[buffer(4)]],
                            device float* q_rope [[buffer(5)]],
                            device uchar* k_q8 [[buffer(6)]],
                            device float* k_scales [[buffer(7)]],
                            device uchar* v_q8 [[buffer(8)]],
                            device float* v_scales [[buffer(9)]],
                            constant QsaFrame& f [[buffer(10)]],
                            constant QsaAppendParams& ap [[buffer(11)]],
                            uint tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    const uint k_groups = ap.kv_half / 32u;
    const uint half_dh = ap.head_dim / 2u;
    // §5.2 norm fold: the recomputed norm scale (bitwise the rmsnorm
    // kernel's — same accumulation order, same epsilon).
    float ss = 0.0f;
    for (uint i = 0u; i < ap.d; i++) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / sqrt(ss / float(ap.d) + 1e-6f);
    // One projection dot: `Σ w[row]·normed` in ascending order — bitwise
    // the separate dense_gemv over the rmsnorm output.
    // w: the projection matrix · row: the output row (a KV/q head) ·
    // d: the stream width.
    float a;
    float b;
    float x_v;
    uint elem;
    if (tg < k_groups) {
        // K group: project (own + rope partner), rope, quantize into the
        // staged slot. The projection is one weight row per output
        // element: element `e`'s dot is `wk[e] · normed`; its rope
        // partner `e′ = row·head_dim + partner` shares the head.
        elem = tg * 32u + lane;
        const uint row = elem / ap.head_dim;
        const uint j = elem % ap.head_dim;
        const uint pair = (j < half_dh) ? j : (j - half_dh);
        const uint partner = (j < half_dh) ? (j + half_dh) : (j - half_dh);
        const uint pelem = row * ap.head_dim + partner;
        const float freq = pow(ap.theta, -(2.0f * float(pair)) / float(ap.head_dim));
        const float s = sin(float(f.pos) * freq);
        const float c = cos(float(f.pos) * freq);
        a = 0.0f;
        b = 0.0f;
        for (uint i = 0u; i < ap.d; i++) {
            float h = x[i] * inv * gain[i];
            a += wk[elem * ap.d + i] * h;
            b += wk[pelem * ap.d + i] * h;
        }
        x_v = (j < half_dh) ? (a * s - b * c) : (a * s + b * c);
    } else if (tg < k_groups + k_groups) {
        // V group: project the raw element (no rope).
        elem = (tg - k_groups) * 32u + lane;
        a = 0.0f;
        for (uint i = 0u; i < ap.d; i++) {
            a += wv[elem * ap.d + i] * (x[i] * inv * gain[i]);
        }
        x_v = a;
    } else {
        // q elements: project (own + rope partner), rope.
        elem = (tg - k_groups - k_groups) * 32u + lane;
        if (elem >= ap.q_total) return;
        const uint row = elem / ap.head_dim;
        const uint j = elem % ap.head_dim;
        const uint pair = (j < half_dh) ? j : (j - half_dh);
        const uint partner = (j < half_dh) ? (j + half_dh) : (j - half_dh);
        const uint pelem = row * ap.head_dim + partner;
        const float freq = pow(ap.theta, -(2.0f * float(pair)) / float(ap.head_dim));
        const float s = sin(float(f.pos) * freq);
        const float c = cos(float(f.pos) * freq);
        a = 0.0f;
        b = 0.0f;
        for (uint i = 0u; i < ap.d; i++) {
            float h = x[i] * inv * gain[i];
            a += wq[elem * ap.d + i] * h;
            b += wq[pelem * ap.d + i] * h;
        }
        q_rope[elem] = (j < half_dh) ? (a * s - b * c) : (a * s + b * c);
        return;
    }
    // Per-32-group Q8A32 quantize (the simdgroup IS the group).
    const float m = simd_max(fabs(x_v));
    const float scale = (m > 0.0f) ? (m / 127.0f) : 0.0f;
    const bool is_k = tg < k_groups;
    const uint g = is_k ? tg : (tg - k_groups);
    const uint slot = f.kv_len;
    if (scale > 0.0f) {
        // Two's-complement byte store (the store's i8 layout): the
        // uchar cast of a negative float is undefined in MSL, so the
        // clamped quantized value goes through int8_t's bit pattern.
        const int8_t q = int8_t(clamp(round(x_v / scale), -127.0f, 127.0f));
        if (is_k) {
            k_q8[slot * ap.kv_half + elem] = as_type<uint8_t>(q);
        } else {
            v_q8[slot * ap.kv_half + elem] = as_type<uint8_t>(q);
        }
    } else if (is_k) {
        k_q8[slot * ap.kv_half + elem] = 0u;
    } else {
        v_q8[slot * ap.kv_half + elem] = 0u;
    }
    if (lane == 0u) {
        if (is_k) {
            k_scales[slot * (ap.kv_half / 32u) + g] = scale;
        } else {
            v_scales[slot * (ap.kv_half / 32u) + g] = scale;
        }
    }
}

// §5.5 qsa_block_select (page scoring): one thread per logical page
// scores `q · ΣK / count` — the committed slots' running K sum (host
// staged, commit order) plus the self token's staged K on its own page
// — with the forward's exact accumulation order (head-major, ascending
// element). Pages without any source (no committed slot, not the self
// page) score 0 and are skipped by the selection.
struct QsaSelectParams { uint heads; uint kv_heads; uint head_dim; uint page_tokens; };

kernel void qsa_block_select(device const float* q_rope [[buffer(0)]],
                             device const float* page_k_sum [[buffer(1)]],
                             device const uint* page_counts [[buffer(2)]],
                             device const uchar* k_q8 [[buffer(3)]],
                             device const float* k_scales [[buffer(4)]],
                             device float* scores [[buffer(5)]],
                             constant QsaFrame& f [[buffer(6)]],
                             constant QsaSelectParams& p [[buffer(7)]],
                             uint pg [[thread_position_in_grid]]) {
    // The grid is dispatched with npages_max threads (pg < npages_max
    // by construction); pages beyond the dynamic npages score 0.
    const uint dh = p.head_dim;
    const uint half = p.kv_heads * dh;
    const uint groups = half / 32u;
    const uint group = p.heads / p.kv_heads;
    const uint pt = p.page_tokens;
    const uint kv_len = f.kv_len;
    const uint npages = (kv_len + pt) / pt;
    const uint self_page = kv_len / pt;
    if (pg >= npages) {
        scores[pg] = 0.0f;
        return;
    }
    const uint committed = page_counts[pg];
    const uint count = committed + ((pg == self_page) ? 1u : 0u);
    if (count == 0u) {
        scores[pg] = 0.0f;
        return;
    }
    float numer = 0.0f;
    for (uint hh = 0u; hh < p.heads; hh++) {
        const uint hv = hh / group;
        for (uint i = 0u; i < dh; i++) {
            const uint e = hv * dh + i;
            numer += q_rope[hh * dh + i] * page_k_sum[pg * half + e];
        }
    }
    if (pg == self_page) {
        for (uint hh = 0u; hh < p.heads; hh++) {
            const uint hv = hh / group;
            for (uint i = 0u; i < dh; i++) {
                const uint e = hv * dh + i;
                const float k = float(as_type<int8_t>(k_q8[kv_len * half + e])) * k_scales[kv_len * groups + e / 32u];
                numer += q_rope[hh * dh + i] * k;
            }
        }
    }
    scores[pg] = numer / float(count);
}

// §5.5 qsa_select_pages (top-k selection): one thread rescans the
// scores and keeps the best `sel_pages` pages — ties quantized onto the
// forward's tie-band grid (round-half-away at 1e-5) and broken by the
// lower page id (the stable-sort semantics); untaken slots stay
// u32::MAX. Runs behind a §5.1 barrier after the scoring dispatch.
struct QsaSelArgs { uint sel_pages; uint npages_max; uint page_tokens; };

kernel void qsa_select_pages(device const float* scores [[buffer(0)]],
                             device const uint* page_counts [[buffer(1)]],
                             device uint* sel_pages [[buffer(2)]],
                             constant QsaFrame& f [[buffer(3)]],
                             constant QsaSelArgs& p [[buffer(4)]],
                             uint lane [[thread_index_in_threadgroup]]) {
    if (lane != 0u) return;
    const uint pt = p.page_tokens;
    const uint kv_len = f.kv_len;
    const uint npages = (kv_len + pt) / pt;
    const uint self_page = kv_len / pt;
    for (uint s = 0u; s < p.sel_pages; s++) {
        sel_pages[s] = 0xFFFFFFFFu;
    }
    for (uint s = 0u; s < p.sel_pages; s++) {
        float best = -INFINITY;
        int best_page = -1;
        for (uint pg = 0u; pg < npages; pg++) {
            const uint count = page_counts[pg] + ((pg == self_page) ? 1u : 0u);
            if (count == 0u) continue;
            bool taken = false;
            for (uint t = 0u; t < s; t++) {
                if (sel_pages[t] == pg) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            const float key = round(scores[pg] / 1e-5f) * 1e-5f;
            if (best_page < 0 || key > best) {
                best = key;
                best_page = int(pg);
            }
        }
        if (best_page < 0) return;
        sel_pages[s] = uint(best_page);
    }
}

struct EngramParams { uint d; uint rounds; uint rows; };

// x[i] += Σ_r table[hash_r][i] * scale_r (one thread per dim).
kernel void engram_fuse(device const float* table [[buffer(0)]],
                        device const uint* hashes [[buffer(1)]],
                        device const float* scales [[buffer(2)]],
                        device float* x [[buffer(3)]],
                        constant EngramParams& p [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.d) return;
    float acc = 0.0f;
    for (uint r = 0; r < p.rounds; r++) {
        uint row = hashes[r] % p.rows;
        acc += table[row * p.d + i] * scales[r];
    }
    x[i] += acc;
}

struct VecParams { uint n; };

// RMSNorm with gains (§5.4 norm-folded prologue, reference form):
// y[i] = x[i] / sqrt(mean(x²) + ε) · g[i]. The mean reduces in fixed
// ascending order (Axiom 5 determinism) and the ε matches
// kestrel_core::forward::rmsnorm exactly.
kernel void rmsnorm(device const float* x [[buffer(0)]],
                    device const float* gain [[buffer(1)]],
                    device float* y [[buffer(2)]],
                    constant VecParams& p [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    float ss = 0.0f;
    for (uint k = 0u; k < p.n; k++) {
        ss += x[k] * x[k];
    }
    float inv = 1.0f / sqrt(ss / float(p.n) + 1e-6f);
    y[i] = x[i] * inv * gain[i];
}

// §5.5 fd_reduce_oproj (Days 9–12 hybrid slice; §5.4 gdn_outproj since the
// Days 27–28 fusion): the fixed-order combine fused with the o_proj and
// the residual add — x[d] += wo[d]·attn_out, the row dot in ascending
// order (the forward's matvec), added into the residual stream. Mode 1
// (a layer-0 block — GDN or QSA) initializes the stream from the pristine
// embed row first (x = embed + proj, the layer-0 residual primitive). The
// Days 27–28 fusion binds the §5.4 GDN out-projection to this same
// kernel: one dispatch replaces the separate wo GEMV + residual add.
struct FdReduceParams { uint q_total; uint d_model; uint mode; };

kernel void fd_reduce_oproj(device const float* attn_out [[buffer(0)]],
                            device const float* wo [[buffer(1)]],
                            device float* x [[buffer(2)]],
                            device const float* embed_out [[buffer(3)]],
                            constant FdReduceParams& p [[buffer(4)]],
                            uint d [[thread_position_in_grid]]) {
    if (d >= p.d_model) return;
    float acc = 0.0f;
    for (uint j = 0u; j < p.q_total; j++) {
        acc += wo[d * p.q_total + j] * attn_out[j];
    }
    x[d] = (p.mode == 1u ? embed_out[d] : x[d]) + acc;
}

struct AcceptParams { uint n; uint accepted; };

kernel void accept_commit(device float* dst [[buffer(0)]],
                          device const float* src [[buffer(1)]],
                          constant AcceptParams& p [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= p.n || p.accepted == 0) return;
    dst[i] = src[i];
}

kernel void sample_mask(device float* logits [[buffer(0)]],
                        device const uchar* mask [[buffer(1)]],
                        constant VecParams& p [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    if (mask[i] == 0) {
        logits[i] = -INFINITY;
    }
}

// ---- §7.2 n-gram & exact-copy index (Days 17–20 slice 1) ----
//
// The source-1 draft index: an open-addressed table in a GPU buffer
// (2^22 slots x 8 B: 32-bit key hash -> history position) fed by (a) a
// bulk kernel at prefill and (b) every committed token at the accept
// seam. The `ngram_draft` standard mode matches the last 3 (fallback:
// last 2) committed tokens and copies up to 6 continuation tokens.
// These kernels implement the cpu_ref n-gram section's exact semantics:
// same FNV-1 key hash (multiply-then-XOR per little-endian byte), same
// packed entry (key << 32) | (position + 1) with entry 0 the empty
// sentinel, same linear probe to the first empty slot, entries never
// overwritten or removed (slots only fill, so a probe from a home slot
// always reaches every entry in its chain — the lock-free bulk insert's
// correctness argument). All three run one thread per dispatch (the
// bulk walks the span sequentially), so host and GPU tables stay
// bitwise identical.

struct NgramWindow { uint pos; uint hist_len; };
struct NgramStatic  { uint slots; uint mask; };

// FNV-1 32-bit over `n` tokens' little-endian bytes (cpu_ref
// `ngram_hash_cpu`'s byte-for-byte mirror).
inline uint ngram_hash(device const uint* toks, uint n) {
    uint h = 2166136261u;
    for (uint k = 0u; k < n; ++k) {
        uint t = toks[k];
        for (uint b = 0u; b < 4u; ++b) {
            h = (h * 16777619u) ^ ((t >> (b * 8u)) & 0xFFu);
        }
    }
    return h;
}

// One linear-probe insert: first empty slot from the key's home slot;
// on a full wrap the insert drops (the host oracle reports the full
// table as an error — unreachable at the §7.2 sizing, occupancy < 25%).
inline void ngram_probe_insert(device ulong* table, uint key, uint pos, uint mask) {
    uint home = key & mask;
    uint slot = home;
    while (true) {
        if (table[slot] == 0ul) {
            table[slot] = (ulong(key) << 32) | ulong(pos + 1u);
            return;
        }
        slot = (slot + 1u) & mask;
        if (slot == home) return;
    }
}

// §7.2 (b): the committed token's 3-gram, 2-gram and 4-gram land at the
// accept seam — `w.pos` is the committed token's history index and
// `w.hist_len` the committed history length (the Frame's n-gram window).
// The 4-gram entries (§7.2 "last 3 or 4 committed tokens") feed the
// §7.2.1 exact-copy matcher's host oracle; the insert order (3, 2, 4)
// matches `cpu_ref::ngram_insert_cpu` so the device mirror stays
// bitwise the host table.
kernel void ngram_insert(device ulong* table [[buffer(0)]],
                         device const uint* history [[buffer(1)]],
                         constant NgramWindow& w [[buffer(2)]],
                         constant NgramStatic& s [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    if (i != 0u || w.pos < 2u || w.pos >= w.hist_len) return;
    uint key3 = ngram_hash(history + (w.pos - 2u), 3u);
    uint key2 = ngram_hash(history + (w.pos - 1u), 2u);
    ngram_probe_insert(table, key3, w.pos, s.mask);
    ngram_probe_insert(table, key2, w.pos, s.mask);
    if (w.pos >= 3u) {
        uint key4 = ngram_hash(history + (w.pos - 3u), 4u);
        ngram_probe_insert(table, key4, w.pos, s.mask);
    }
}

// §7.2 (a): the prefill span's 3-grams/2-grams/4-grams, inserted by one
// thread walking `[w.pos, w.hist_len)` in position order (the bulk
// kernel's sequential contract — bitwise the host bulk oracle).
kernel void ngram_bulk_insert(device const uint* history [[buffer(0)]],
                              device ulong* table [[buffer(1)]],
                              constant NgramWindow& w [[buffer(2)]],
                              constant NgramStatic& s [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    uint start = max(w.pos, 2u);
    for (uint pos = start; pos < w.hist_len; ++pos) {
        uint key3 = ngram_hash(history + (pos - 2u), 3u);
        uint key2 = ngram_hash(history + (pos - 1u), 2u);
        ngram_probe_insert(table, key3, pos, s.mask);
        ngram_probe_insert(table, key2, pos, s.mask);
        if (pos >= 3u) {
            uint key4 = ngram_hash(history + (pos - 3u), 4u);
            ngram_probe_insert(table, key4, pos, s.mask);
        }
    }
}

// Copy the committed continuations of one key's probe chain into `out`
// (≤ 6 tokens; the just-inserted match at the history's end has none).
// A chain entry only counts when its indexed n-gram tokens actually
// equal the query (`history[m+1-q_n..=m] == history[q_start..q_start+q_n]`):
// the mixed-width table parks 2-, 3- and 4-gram keys in one space, so
// the hash alone never decides a match — the tokens do (the
// `ngram_copy_continuations` oracle's check, needed for the key4
// entries to coexist with the standard draft's exactness).
inline uint ngram_copy_chain(device const ulong* table,
                             device const uint* history,
                             device uint* out,
                             uint key,
                             uint q_start,
                             uint q_n,
                             uint hist_len,
                             uint mask) {
    uint count = 0u;
    uint home = key & mask;
    uint slot = home;
    while (true) {
        ulong entry = table[slot];
        if (entry == 0ul) break;
        if ((uint)(entry >> 32) == key) {
            uint m = (uint)(entry & 0xFFFFFFFFul);
            m = (m == 0u) ? 0u : m - 1u;
            if (m + 1u >= q_n) {
                bool same = true;
                for (uint k = 0u; k < q_n; ++k) {
                    same = same && (history[m + 1u - q_n + k] == history[q_start + k]);
                }
                if (same) {
                    uint start = m + 1u;
                    if (start < hist_len) {
                        uint take = min(6u - count, hist_len - start);
                        for (uint k = 0u; k < take; ++k) {
                            out[count + k] = history[start + k];
                        }
                        count += take;
                        if (count == 6u) break;
                    }
                }
            }
        }
        slot = (slot + 1u) & mask;
        if (slot == home) break;
    }
    return count;
}

// §7.2 standard mode: match the last 3 committed tokens (fallback: the
// last 2) and copy up to 6 continuation tokens into `out[0..count]`;
// `out[6]` carries the count. One thread; `w.pos` is the last committed
// token's index (`w.hist_len == w.pos + 1`).
kernel void ngram_draft(device const ulong* table [[buffer(0)]],
                        device const uint* history [[buffer(1)]],
                        device uint* out [[buffer(2)]],
                        constant NgramWindow& w [[buffer(3)]],
                        constant NgramStatic& s [[buffer(4)]],
                        uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    for (uint k = 0u; k < 7u; ++k) out[k] = 0u;
    if (w.hist_len == 0u || w.pos + 1u != w.hist_len) return;
    uint count = 0u;
    if (w.pos >= 2u) {
        count = ngram_copy_chain(table, history, out,
                                 ngram_hash(history + (w.pos - 2u), 3u),
                                 w.pos - 2u, 3u,
                                 w.hist_len, s.mask);
    }
    if (count == 0u && w.pos >= 1u) {
        count = ngram_copy_chain(table, history, out,
                                 ngram_hash(history + (w.pos - 1u), 2u),
                                 w.pos - 1u, 2u,
                                 w.hist_len, s.mask);
    }
    out[6] = count;
}

// ---- §5.3 route_select_sort (Days 9–12 slice 2) ----

struct SortParams { uint w; uint topk; uint n_experts; uint shared; };
struct RouteSel   { uint expert; uint node; float weight; };
struct RouteMember{ uint node; float weight; };

// Expert-major counting sort (§5.3, errata E6): the (node, expert)
// pairs staged node-major are re-grouped so every expert appears
// exactly once as a group — each expert's tiles stream once — with
// members in node order (deterministic, no float atomics) and the
// shared expert always in the extra slot n_experts ("same dispatch, no
// extra launch"). One thread per expert slot inside a single
// threadgroup (the plan's "1 × 256" grid); the unique-expert union U
// is reduced in-kernel after a threadgroup barrier. The grid is
// max-size and early-exits by the argument-buffer-driven params (w
// varies per iteration; the ICB is never re-encoded, §5.1).
// ---- §7.2 source-2 MTP chain CB_B tail (Days 17–20, the row's
//      device half) ----
//
// The sequential fallback's draft passes — "`rmsnorm → mtp_block →
// shared lm_head rows (masked) → sample`, run at the end of CB_B from
// the hidden state at the accepted position" — dispatched inside the
// static CB_B tail, one barriered sequence per pass, predicated by the
// Frame's MTP window (`depth`: a pass whose baked ordinal ≥ depth
// early-exits — the §5.1 "maximum-size grids with early-exit
// predication ... never by re-encoding"; the picked `d_mtp` flows
// through the argument buffer, §6.6). Every kernel mirrors
// `cpu_ref::mtp_tail_cpu`'s fixed-order arithmetic (the row-2 rmsnorm's
// ascending reduction, the dense matvec's ascending dot), so the host
// chain (kestrel_core::mtp) stays the numeric reference the tail must
// match — verified per iteration fail-open, like every GPU stage.
//
// All four read the same window binding (buffer(3) = the Frame bytes
// 64..68) and bake their pass ordinal + geometry into a static params
// buffer (buffer(4), bound by the ICB slot at index `buffers.len()`).

struct MtpFrameWindow { uint depth; };
struct MtpVecStatic   { uint pass; uint n; };
struct MtpMatStatic   { uint pass; uint rows; uint cols; };

// The chain's rmsnorm stage: y = rmsnorm(x, gain) — the row-2
// `rmsnorm` kernel's arithmetic with the pass predicate.
kernel void mtp_norm(device const float* x [[buffer(0)]],
                     device const float* gain [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant MtpFrameWindow& w [[buffer(3)]],
                     constant MtpVecStatic& s [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    if (s.pass >= w.depth) return;
    if (i >= s.n) return;
    float ss = 0.0f;
    for (uint k = 0u; k < s.n; k++) {
        ss += x[k] * x[k];
    }
    float inv = 1.0f / sqrt(ss / float(s.n) + 1e-6f);
    y[i] = x[i] * inv * gain[i];
}

// The block transform: y = proj @ x, one thread per row (the dense
// matvec's ascending fixed order).
kernel void mtp_gemv(device const float* W [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant MtpFrameWindow& w [[buffer(3)]],
                     constant MtpMatStatic& s [[buffer(4)]],
                     uint r [[thread_position_in_grid]]) {
    if (s.pass >= w.depth) return;
    if (r >= s.rows) return;
    float acc = 0.0f;
    for (uint k = 0u; k < s.cols; k++) {
        acc += W[r * s.cols + k] * x[k];
    }
    y[r] = acc;
}

// The residual fuse: out = a + b — the §5.6 inventory's `mtp_block`
// primitive, out-of-place so the chain's evolving hidden stays readable
// for verification (pass 0's `a` binds the decode-stack stream, pass
// p > 0 binds pass p−1's fused output).
kernel void mtp_fuse_add(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant MtpFrameWindow& w [[buffer(3)]],
                         constant MtpVecStatic& s [[buffer(4)]],
                         uint i [[thread_position_in_grid]]) {
    if (s.pass >= w.depth) return;
    if (i >= s.n) return;
    out[i] = a[i] + b[i];
}

// The shared head's rows: logits = lm_head @ head_in, one thread per
// vocab row (the §5.6 `lm_head_rows` dispatch — full rows; the
// decision layer's masked argmax consumes the returned rows).
kernel void mtp_head_rows(device const float* W [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant MtpFrameWindow& w [[buffer(3)]],
                          constant MtpMatStatic& s [[buffer(4)]],
                          uint r [[thread_position_in_grid]]) {
    if (s.pass >= w.depth) return;
    if (r >= s.rows) return;
    float acc = 0.0f;
    for (uint k = 0u; k < s.cols; k++) {
        acc += W[r * s.cols + k] * x[k];
    }
    y[r] = acc;
}

kernel void route_select_sort(device const RouteSel* sels [[buffer(0)]],
                              device RouteMember* rows [[buffer(1)]],
                              device uint* counts [[buffer(2)]],
                              device uint* summary [[buffer(3)]],
                              constant SortParams& p [[buffer(4)]],
                              uint e [[thread_position_in_threadgroup]]) {
    uint c = 0;
    if (e < p.n_experts) {
        for (uint n = 0; n < p.w; ++n) {
            device const RouteSel* node_sels = sels + n * p.topk;
            for (uint k = 0; k < p.topk; ++k) {
                if (node_sels[k].expert == e) {
                    rows[e * p.w + c] = RouteMember{node_sels[k].node, node_sels[k].weight};
                    ++c;
                }
            }
        }
        counts[e] = c;
    } else if (e == p.n_experts && p.shared != 0xFFFFFFFFu) {
        for (uint n = 0; n < p.w; ++n) {
            rows[p.n_experts * p.w + n] = RouteMember{n, 1.0f};
        }
        counts[p.n_experts] = p.w;
    } else {
        counts[p.n_experts] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
        uint u = 0;
        for (uint i = 0; i < p.n_experts; ++i) {
            u += (counts[i] > 0u) ? 1u : 0u;
        }
        summary[0] = u;
    }
}

// ---- §5.6 head + sampler (Days 21–23: the masked head + fused
//      sampler) ----
//
// The decode head's §5.6 pair plus the fused sampler, dispatched inside
// the static CB_B after the final RMSNorm: `lm_head_full` runs the
// full-vocab distribution (free-text spans — §5.6 "predicated; early-
// exits … unless a full distribution is needed"), `lm_head_masked`
// computes logits only for the grammar allowed-set's rows — the mask
// bit gates every weight-row read, so a disallowed row never touches
// `W` (§9 masked head: "reads kilobytes instead of ≈190 MB") — and
// `sample_mask` applies the §9 fused bitmask AND (disallowed logits →
// -inf, the `apply_mask_row_cpu` semantics), which makes the logits
// buffer coherent under both arms: armed, the masked head wrote the
// allowed rows and the sampler -inf's the rest; unarmed, the full head
// wrote everything and the sampler is predicated off. The
// `sample_argmax_part` / `sample_argmax_final` pair reduces the
// post-mask logits to the §9 masked-row argmax — first strict maximum,
// the host's tie-break (ascending chunks partition the rows in order,
// each chunk scans ascending, the final combine keeps the earliest
// chunk on a tie, so the reduction is the sequential scan).
//
// Every kernel reads the head window binding (the Frame bytes 80..84 —
// §6.6 "dynamic state flows only through the argument buffer", §5.1
// "maximum-size grids with early-exit predication ... never by
// re-encoding") and bakes its geometry into a static params buffer
// (the ICB slot after the data buffers). The mask row rides its own
// buffer (one §9 row: vocab bits), staged per iteration by the daemon.

struct HeadFrameWindow { uint mask_armed; };
struct HeadVecStatic   { uint n; };
struct HeadMatStatic   { uint rows; uint cols; };
struct HeadArgStatic   { uint n; uint chunks; };

// The §5.6 `lm_head_full` variant: the full-vocab head, predicated off
// when the grammar arms the masked head this iteration.
kernel void lm_head_full(device const float* W [[buffer(0)]],
                         device const float* x [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant HeadFrameWindow& w [[buffer(3)]],
                         constant HeadMatStatic& s [[buffer(4)]],
                         uint r [[thread_position_in_grid]]) {
    if (w.mask_armed != 0u) return;
    if (r >= s.rows) return;
    float acc = 0.0f;
    for (uint k = 0u; k < s.cols; k++) {
        acc += W[r * s.cols + k] * x[k];
    }
    y[r] = acc;
}

// The §5.6 `lm_head_rows` masked head: the mask bit gates the weight
// row read — a thread whose row the grammar disallows returns before
// the first `W` load, an allowed row computes the same ascending dot
// the full head runs (bitwise the oracle's row).
kernel void lm_head_masked(device const float* W [[buffer(0)]],
                           device const float* x [[buffer(1)]],
                           device float* y [[buffer(2)]],
                           device const ulong* mask [[buffer(3)]],
                           constant HeadFrameWindow& w [[buffer(4)]],
                           constant HeadMatStatic& s [[buffer(5)]],
                           uint r [[thread_position_in_grid]]) {
    if (w.mask_armed == 0u) return;
    if (r >= s.rows) return;
    if (((mask[r >> 6u] >> (r & 63u)) & 1ul) == 0ul) return;
    float acc = 0.0f;
    for (uint k = 0u; k < s.cols; k++) {
        acc += W[r * s.cols + k] * x[k];
    }
    y[r] = acc;
}

// The §9 fused sampler: the bitmask AND over the logits buffer
// (disallowed → -inf). Predicated off unarmed — the full head's
// distribution is already unconstrained.
kernel void sample_mask(device float* logits [[buffer(0)]],
                        device const ulong* mask [[buffer(1)]],
                        constant HeadFrameWindow& w [[buffer(2)]],
                        constant HeadVecStatic& s [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (w.mask_armed == 0u) return;
    if (i >= s.n) return;
    if (((mask[i >> 6u] >> (i & 63u)) & 1ul) == 0ul) {
        logits[i] = -INFINITY;
    }
}

// The §9 masked-row argmax, pass 1: one thread per 256-token chunk
// scans its span ascending and reduces it to (max, first index).
kernel void sample_argmax_part(device const float* logits [[buffer(0)]],
                               device float* part_max [[buffer(1)]],
                               device uint* part_idx [[buffer(2)]],
                               constant HeadArgStatic& s [[buffer(3)]],
                               uint c [[thread_position_in_grid]]) {
    if (c >= s.chunks) return;
    uint start = c * 256u;
    uint end = min(start + 256u, s.n);
    float best = -INFINITY;
    uint idx = 0u;
    for (uint i = start; i < end; ++i) {
        float v = logits[i];
        if (v > best) {
            best = v;
            idx = i;
        }
    }
    part_max[c] = best;
    part_idx[c] = idx;
}

// The §9 masked-row argmax, pass 2: one thread combines the chunk
// partials in order — strict-greater keeps the earliest chunk on a tie,
// so the reduction is the sequential first-strict-maximum scan.
kernel void sample_argmax_final(device const float* part_max [[buffer(0)]],
                                device const uint* part_idx [[buffer(1)]],
                                device uint* out [[buffer(2)]],
                                constant HeadArgStatic& s [[buffer(3)]],
                                uint i [[thread_position_in_grid]]) {
    if (i != 0u) return;
    float best = -INFINITY;
    uint idx = 0u;
    for (uint c = 0u; c < s.chunks; ++c) {
        if (part_max[c] > best) {
            best = part_max[c];
            idx = part_idx[c];
        }
    }
    out[0] = idx;
}
