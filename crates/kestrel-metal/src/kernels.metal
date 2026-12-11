// Kestrel spec kernels (§5). Tile layouts match kestrel-convert exactly.
#include <metal_stdlib>
using namespace metal;

struct GemvParams { uint rows; uint cols; uint padded_cols; };

static inline float2 load_half2(constant const uchar* p, uint off) {
    half2 v = *reinterpret_cast<constant const half2*>(p + off);
    return float2(v[0], v[1]);
}

// Q4A64 GEMV: one thread per output row; on-the-fly dequantization.
kernel void gemv_q4a64(device const uchar* W [[buffer(0)]],
                       device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant GemvParams& p [[buffer(3)]],
                       uint r [[thread_position_in_grid]]) {
    if (r >= p.rows) return;
    uint tiles_per_row = p.padded_cols / 256;
    float acc = 0.0f;
    for (uint k = 0; k < p.cols; k++) {
        uint tile = (r / 8) * tiles_per_row + (k / 256);
        uint base = tile * 1152;
        uint lr = r % 8;
        uint lk = k % 256;
        uchar byte = W[base + lr * 128 + lk / 2];
        uint code = (lk % 2 == 0) ? (byte & 0x0Fu) : (byte >> 4);
        float2 dm = load_half2(reinterpret_cast<constant const uchar*>(W), base + 1024 + (lr * 4 + lk / 64) * 4);
        float w = dm.x * float(code) + dm.y;
        acc += w * x[k];
    }
    y[r] = acc;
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
