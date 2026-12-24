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

// Generic dense GEMV over f32 row-major weights (router / LM head rows).
kernel void dense_gemv(device const float* W [[buffer(0)]],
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

kernel void router_logits(device const float* W [[buffer(0)]],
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

// out[i] = silu(gate_i · x) * (up_i · x), one thread per intermediate.
kernel void moe_gate_up_silu(device const float* gate [[buffer(0)]],
                             device const float* up [[buffer(1)]],
                             device const float* x [[buffer(2)]],
                             device float* out [[buffer(3)]],
                             constant MoeParams& p [[buffer(4)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= p.inter) return;
    float g = 0.0f;
    float u = 0.0f;
    for (uint k = 0; k < p.d; k++) {
        g += gate[i * p.d + k] * x[k];
        u += up[i * p.d + k] * x[k];
    }
    out[i] = silu(g) * u;
}

// out[o] = Σ_e w_e · (down_e[o] · in_e), down layout [topk][d][inter].
kernel void moe_down(device const float* inputs [[buffer(0)]],
                     device const float* down [[buffer(1)]],
                     device const float* weights [[buffer(2)]],
                     device float* out [[buffer(3)]],
                     constant MoeParams& p [[buffer(4)]],
                     uint o [[thread_position_in_grid]]) {
    if (o >= p.d) return;
    float acc = 0.0f;
    for (uint e = 0; e < p.topk; e++) {
        float dot = 0.0f;
        for (uint k = 0; k < p.inter; k++) {
            dot += down[(e * p.d + o) * p.inter + k] * inputs[e * p.inter + k];
        }
        acc += weights[e] * dot;
    }
    out[o] = acc;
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

// Single-query causal attention reference: softmax(q·K/√d)·V per head.
// K/V layout [heads][seq][d]. The paged sparse variant selects pages
// host-side and passes the gathered sequence here.
kernel void flash_decode_sparse(device const float* q [[buffer(0)]],
                                device const float* K [[buffer(1)]],
                                device const float* V [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant FlashParams& p [[buffer(4)]],
                                uint h [[thread_position_in_grid]]) {
    if (h >= p.heads || p.seq == 0) return;
    float scale = 1.0f / sqrt(float(p.d));
    float max_score = -INFINITY;
    for (uint j = 0; j < p.seq; j++) {
        float s = 0.0f;
        for (uint i = 0; i < p.d; i++) {
            s += q[h * p.d + i] * K[(h * p.seq + j) * p.d + i];
        }
        max_score = max(max_score, s * scale);
    }
    float denom = 0.0f;
    for (uint i = 0; i < p.d; i++) {
        out[h * p.d + i] = 0.0f;
    }
    for (uint j = 0; j < p.seq; j++) {
        float s = 0.0f;
        for (uint i = 0; i < p.d; i++) {
            s += q[h * p.d + i] * K[(h * p.seq + j) * p.d + i];
        }
        float w = exp(s * scale - max_score);
        denom += w;
        for (uint i = 0; i < p.d; i++) {
            out[h * p.d + i] += w * V[(h * p.seq + j) * p.d + i];
        }
    }
    for (uint i = 0; i < p.d; i++) {
        out[h * p.d + i] /= denom;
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

// Sigmoid squash, in place (§5.4: raw β/α projections through the
// sigmoid; 1/(1+e^-x) matches kestrel_core::forward's sigmoid_vec).
kernel void sigmoid(device float* v [[buffer(0)]],
                    constant VecParams& p [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    v[i] = 1.0f / (1.0f + exp(-v[i]));
}

// Residual stream add, in place: x[i] += y[i].
kernel void residual_add(device float* x [[buffer(0)]],
                         device const float* y [[buffer(1)]],
                         constant VecParams& p [[buffer(2)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    x[i] += y[i];
}

kernel void mtp_block(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant VecParams& p [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    out[i] = a[i] + b[i];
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
