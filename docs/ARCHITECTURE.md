# ARCHITECTURE.md — `kestrel`: single-target Rust + Metal inference engine

**Target:** Mac mini M4 (10c CPU / 10c GPU, 32 GB LPDDR5X, 120 GB/s, NVMe)
**Model:** Qwen4-35B-A3B (30× GatedDeltaNet + 10× QSA, 256+1 experts, Top-8, Layer-2 Engram, native MTP)
**Workload:** B=1 autonomous coding agent, 10+ h/day, 75–85 % static prefix, heavily structured output
**Stack:** Rust 2024, `objc2-metal`, `.metal` → `.metallib` embedded at build time. No Python, Candle, or MLX.

### Axioms (priority order)

1. **Every decode iteration is a bandwidth transaction.** Minimize bytes per _committed_ token. Launch overhead, sampling, IPC and SSD access must hide under that transaction.
2. **Nothing anonymous grows.** Memory is either fixed-size wired GPU memory or clean file-backed pages. Zero swap by construction.
3. **The prefix is an asset.** Snapshot once, persist to NVMe by content hash, restore in <2 ms, branch copy-on-write, stream-prefill tool output while the tool is still running.
4. **The CPU is never in the token loop.** Drafting, verification, acceptance, and state commit are GPU-resident. The CPU runs a short _inter-iteration gap_ (Engram gather, grammar masks) that overlaps early-layer GPU work.
5. **Determinism.** Batch-invariant decode kernels, fixed reduction orders, no float atomics, seeded sampling, record/replay as a CI gate.

---

## 0. Provenance, errata, assumptions

### 0.1 What was and was not verified

- **`baseRT` and `uzu` were not inspected** in producing this document (no repository access in the authoring session). Nothing here is attributed to their code. Every design is derived from Metal semantics, published techniques, and the bandwidth/compute math below. §13.2 is a grep-level checklist mapping each finding you should extract to the section it would change.
- **Ground truth accepted as given** (never re-derived): 40 layers (30 GDN + 10 QSA), 256 routed + 1 shared expert, Top-8, ~35B backbone / ~3B active, Layer-2 Engram ~20.5B params / ~15 GB on disk, 4-bit checkpoint 34–35.5 GB, native MTP head ~2B params, K=3…5.
- **Everything else is marked `↩` (assumed).** The converter reads the real `config.json`; every `↩` value rescales from it without changing the architecture.

### 0.2 Errata against the two earlier drafts (all fixed below)

| #   | Earlier claim                                                     | Problem                                                                                                                         | Fix in this document                                                                        |
| --- | ----------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- |
| E1  | "Tree-verify weight traffic is identical to B=1"                  | False for MoE: W verified tokens touch the **union** of their expert sets (≈4.7× routed bytes at W=5 if routing is independent) | Explicit union model, cost-aware window controller (§7)                                     |
| E2  | GDN rollback replay "<0.2 ms amortized"                           | Partial reject is the _common_ case; eager replay costs ≈1.3 ms (≈5 %) per iteration                                            | **Deferred-commit replay**: zero extra state traffic (§8.3)                                 |
| E3  | CPU suffix/n-gram matcher "runs while GPU executes iteration _i_" | Its context is stale by one iteration; also forces CPU into the loop                                                            | GPU-resident n-gram draft index (§7.2)                                                      |
| E4  | CPU Engram gather fully hidden by previous iteration              | Engram keys depend on the _new_ draft-tree tokens, known only at iteration boundary                                             | Two-CB iteration; gather overlaps layers 0–1 (§6)                                           |
| E5  | "~6.5 TFLOPS achieved f16"                                        | M4 10-core peak ≈4.3 TFLOPS; ~2.5 TFLOPS is a realistic matmul ceiling                                                          | Prefill ≈350–450 tok/s; TTFT numbers corrected (§10, §11)                                   |
| E6  | "Expert weights read once from SLC across the batch"              | Unfounded cache assumption                                                                                                      | Explicit expert-major token grouping so each expert is streamed once by construction (§5.3) |
| E7  | 20 B Q4 groups loaded with byte loops                             | Unaligned, ALU-bound, poor coalescing                                                                                           | Plane-split T8×256 tiles, 16 B vector loads (§4, §5.2)                                      |
| E8  | Expert FFN inter ≈192 ↩                                           | Inconsistent with 35B backbone                                                                                                  | I=512 ↩ (256×40×3×2048×512 = 32.2B experts ✓)                                               |
| E9  | Hot-path result publication waits for CB completion               | Adds ~100 µs/iter                                                                                                               | Fast-path epoch word + completion-handler fallback (§2.4)                                   |
| E10 | Abliterated-checkpoint note                                       | Out of scope for an architecture doc                                                                                            | Removed                                                                                     |

### 0.3 Working dimensions `↩`

| Symbol                               | Value ↩                                                                                                                              | Rationale                                                           |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------- |
| `d_model`                            | 2048                                                                                                                                 | scratch, TG memory                                                  |
| `vocab`                              | 151,936                                                                                                                              | lm_head = 311M params                                               |
| GDN                                  | 32 v-heads, 16 qk-heads, d=128; state 32×128×128 f32 = **2 MiB/layer**                                                               | 60 MiB total; conv state (width 4, 8192 ch) ≈3 MiB total            |
| QSA                                  | 16 q-heads, 4 KV-heads, d_head 128 (KV elems/token/layer = 1024)                                                                     |                                                                     |
| QSA layer ids                        | {3,7,…,39}                                                                                                                           | u64 bitmask in `ModelConfig`                                        |
| Expert FFN inter `I`                 | 512                                                                                                                                  | solves 35B backbone                                                 |
| Active split (params)                | routed ≈1.0B, non-routed ≈1.9B (GDN 1.0, QSA 0.2, shared 0.13, lm_head 0.31, routers/norms 0.05, MTP-incremental ~0.4 at draft time) | sums to ≈3B                                                         |
| Active bytes                         | non-routed **D = 1.24 GB** (≈5.2 bpw, upgraded tensors), routed **R = 0.56 GB** (4.5 bpw)                                            |                                                                     |
| Per-iteration state/KV traffic **S** | 0.19 GB (GDN r+w 0.126, sparse KV + block summaries 0.065)                                                                           |                                                                     |
| Engram                               | 10.0M rows × 2048 dim, R=8 rows/token (multi-head n-gram hashes)                                                                     | structure `↩`: converter reads real layout; gating math runs on GPU |
| MTP incremental active               | ~0.4B ≈ 0.27 GB/draft step                                                                                                           | **highest-risk assumption** (§13.1)                                 |

---

## 1. System topology

```
┌────────────────────────────┐                ┌───────────────────────────────────────────┐
│ agent harness (process A)  │   SEQPACKET    │ kestreld (process B — sole MTLDevice owner)│
│  tokenizer + grammar crate │◄──UDS+SCM_RIGHTS►│ T0 submission thread  (P-core, QoS UI)    │
│  kestrel-sdk (Rust + C ABI)│                │ T1 gap thread         (P-core, spin/park) │
│  SPSC client               │                │ T2,T3 engram gather   (P-cores, NEON)     │
└─────────────┬──────────────┘                │ T4 IPC/kqueue + pressure/thermal sources  │
              │   POSIX shm (16 KB pages)     │ T5 persistence/checkpoint (E-core, low QoS)│
              └─ ring.a2e · ring.e2a · blob · logits · mask · engram_stage ──┘
```

No HTTP, no JSON, no per-token syscalls. Control = one `SOCK_SEQPACKET` Unix socket with fixed 128-byte binary structs. Data = shared memory. The `logits`, `mask`, `engram_stage` and e2a regions are wrapped as `MTLBuffer`s with `newBufferWithBytesNoCopy`: the GPU writes tokens into the same physical pages the harness reads.

---

## 2. IPC protocol

### 2.1 Handshake

1. Harness connects `~/.kestrel/run/ctl.sock` (dir `0700`), sends `Hello{proto, page_size, cache_line=128, sdk_model_hash}`.
2. Daemon `shm_open` (names ≤31 chars) → `ftruncate` (once, 16 KB multiples) → `mmap`, passes fds via `SCM_RIGHTS`, then `shm_unlink`s immediately (no stale files after crash).
3. Daemon asserts `getpagesize()==16384`; all regions are no-copy-buffer eligible. Daemon verifies `sdk_model_hash == .q4m4 config hash` (tokenizer + grammar compatibility).

### 2.2 SPSC rings (no CAS anywhere)

```rust
#[repr(C, align(128))]
pub struct RingHeader {                      // 512 B, slots begin at +512
    pub magic: u64, pub version: u32, pub slot_bytes: u32,
    pub slot_count: u32, pub kind: u32, pub _rsv: [u64; 13],   // line 0: geometry (RO)
    pub head: AtomicU64, pub _pad_h: [u64; 15],                // line 1: producer-owned
    pub tail: AtomicU64, pub _pad_t: [u64; 15],                // line 2: consumer-owned
    pub cancel_epoch: AtomicU64, pub heartbeat: AtomicU64,
    pub active_session: AtomicU64, pub _pad_c: [u64; 13],      // line 3: control
}
#[repr(C, align(64))] pub struct A2eSlot {   // 64 B
    pub tag: u32, pub flags: u32, pub seq: u64, pub payload: [u64; 6],
}
#[repr(C, align(64))] pub struct E2aSlot {   // 64 B
    pub tag: u32, pub n_tokens: u32, pub seq: u64,
    pub tokens: [u32; 8],                    // up to W_max committed tokens per iteration
    pub logprob_q8: [i8; 8], pub pos: u32, pub dfa_state: u32,
    pub accepted_depth: u8, pub finish: u8, pub _rsv: [u8; 6],
}
```

Cursors are monotonic `u64`; `index = cursor % slot_count`. Producer: Acquire `tail` → write slot → Release `head`. 4096 slots (256 KB/ring). Header fields are line-isolated (Apple cache line = 128 B). Backpressure is applied _between_ iterations, never mid-CB.

**One E2aSlot per iteration** carries up to 8 committed tokens: the harness sees bursts, not per-token events.

### 2.3 Regions

| Region                  | Size                      | Contents                                       | GPU-wrapped |
| ----------------------- | ------------------------- | ---------------------------------------------- | ----------- |
| `ring.a2e` / `ring.e2a` | 256 KB × 2                | slots                                          | e2a: yes    |
| `blob`                  | 16 MB                     | token arena (u32), DFA tables, stream buffers  | no          |
| `logits`                | 4 × 608 KB + top-64 lists | f32 logits slots (rarely fully written, §9)    | yes         |
| `mask`                  | 128 × 74 KB ≈ 9.5 MB      | DFA-state → vocab bitmask rows + allowed lists | yes         |
| `engram_stage`          | 2 × 64 KB                 | CPU-gathered Layer-2 vectors per tree node     | yes         |

Total ≈ 27 MB.

### 2.4 GPU → harness publication

- **Fast path:** `accept_commit` writes the E2aSlot body, then a device-scope `atomic_store_explicit(…, memory_order_release)` to the slot's `seq`. The daemon _and_ harness spin-poll `seq` (Acquire). This works in practice on Apple unified memory but is **not documented as guaranteed** (risk R6).
- **Guaranteed path:** the completion handler of the CB stores the ring `head` with Release. Whichever arrives first advances the harness; both are idempotent.
- The harness never touches Metal.

### 2.5 Control messages (128 B structs over UDS)

`OpenSession{sid, model_hash}` · `PinPrefix{tier, parent_snapshot, blob_off, n}` → `PrefixPinned{snapshot_id, state_bytes, kv_blocks, prefill_ms}` · **`Append{sid, blob_off, n, flags: STREAM|FINAL}`** (streaming prefill, §10.2) · `Generate{sid, max_out, sampler, grammar_id, think_mode}` · `Cancel{sid}` · `Fork{src} → {dst}` · `Rewind{sid, to_pos}` · `Checkpoint{sid}` / `Restore{path}` · `DropSnapshot` · `Stats` · `Shutdown` · `Error{code, detail}`.

**Token-exact session continuation:** each session keeps live state across turns. The harness sends only the delta (generated tokens are already in state). `Rewind`/context-compaction reuse the longest matching checkpoint (§8.4).

### 2.6 Cancellation and liveness

`cancel_epoch.fetch_add(1, Relaxed)` — one store. Daemon checks it in the gap thread (between iterations). Worst-case latency = one in-flight iteration (≈25–55 ms); Metal has no mid-CB preemption, so the CB finishes, outputs are discarded, and deferred-commit state (§8.3) simply is not advanced. `heartbeat` (daemon-written) detects a wedged daemon in <1 s; the harness SDK can then `Restore` from the last checkpoint.

---

## 3. Memory: 32 GB budget and SSD tiering

Two classes, deliberately:

- **Class W (wired, GPU-resident):** weights (`mmap` of the `.q4m4` compute sections wrapped as no-copy `MTLBuffer`s), KV pool, states, scratch. Pinned permanently by **one `MTLResidencySet`** attached to the queue. All buffers `StorageModeShared`, `hazardTrackingModeUntracked`, `setPurgeableState(.nonVolatile)`.
- **Class F (clean file pages, evictable):** the Engram table. **Never GPU-mapped.** Under pressure macOS drops and re-reads clean pages from NVMe; clean pages are never swapped. This is the structural reason there is no swap thrash.

| Component                                        |        GB | Class | Notes                                                          |
| ------------------------------------------------ | --------: | ----- | -------------------------------------------------------------- |
| Compute weights (`.q4m4`)                        |     19.50 | W     | hard budget (§4.5)                                             |
| QSA KV pool, Q8, 128k ctx ↩                      |     1.426 | W     | 10,880 B/token; paged (64-token pages)                         |
| KV staging, block tables, block summaries        |      0.10 | W     | mean-pooled K per page for sparse select                       |
| GDN live states ping-pong (2 × 60 MiB)           |     0.126 | W     | §8.3                                                           |
| GDN conv states + replay-input cache + MTP state |      0.02 | W     | replay cache ≈0.5 MB/node × 8 × 2                              |
| Snapshot arena: 8 slots × 64 MiB                 |      0.54 | W     | T0 ×1, T1 ×1, turn checkpoints ×6; KV shared CoW               |
| Scratch `MTLHeap`                                |      0.40 | W     | 2048-token prefill tiles, MoE intermediates                    |
| GPU n-gram draft index + token history           |      0.04 | W     | §7.2                                                           |
| GPU-wrapped shm                                  |      0.03 | W     |                                                                |
| **Wired subtotal**                               | **≈22.2** |       | requires `iogpu.wired_limit_mb ≈ 24576` (verify default first) |
| Engram table on NVMe                             |      15.7 | F     | `MADV_RANDOM`; explicit `F_RDADVISE`                           |
| Engram hot set (governed)                        |      ≤4.5 | F     | system-prompt n-grams stay hot naturally                       |
| Daemon runtime (Rust heap, tokenizer, DFA)       |      0.35 | anon  | bounded, no per-token allocation                               |
| **Daemon peak RSS**                              | **≈27.1** |       | **<28 GB ✓**                                                   |
| macOS + harness                                  |      ~4.5 | —     | outside daemon; governors absorb                               |

**KV math (only 10 QSA layers pay):** per token per layer, K+V = 1024 elems at Q8A32 (34 B/32) = 1088 B; ×10 = **10,880 B/token**. 64k → 713 MB, 128k → 1.426 GB. The 30 GDN layers add nothing as context grows.

### 3.1 Governors

- **Memory pressure** (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE`): WARN → `mincore()`-sample Engram row groups and `madvise(MADV_DONTNEED)` coldest until hot set ≤3 GB; drop turn checkpoints to 2; refuse new contexts >64k. CRITICAL → hot set ≤1.5 GB.
- **Thermal/throughput:** poll `thermalState` every 5 s _and_ track a 60 s EMA of ms/iteration vs. calibrated baseline. On Serious or ≥12 % drift: cap `W_max` 8→4, `d_mtp` 3→1. Recover with hysteresis.
- **Profiles** (converter output, selectable at launch): `balanced` (19.5 GB, default), `turbo` (≈16.5 GB: routed experts `Q3A64`, frees 3 GB for larger Engram hot set + deeper snapshot arena), `safe` (wired ≤20.5 GB if the wired limit cannot be raised).

### 3.2 Cold start

19.5 GB sequential read at 2–3 GB/s ≈ 7–10 s. Pre-fault with 4 parallel `pread`-touch threads in tensor order, then verify `MTLResidencySet` commit before accepting sessions. Cold start happens once per daemon lifetime.

---

## 4. Weight format: `.q4m4`

Single file, little-endian, **every section offset and length a multiple of 16 KB** so each section maps to a no-copy `MTLBuffer` without padding copies. Converter: `kestrel-convert` (pure Rust).

### 4.1 Container

| Offset | Size  | Field                                                                                                                                               |
| ------ | ----- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0      | 8     | magic `Q4M4\0\x01\0\0`                                                                                                                              |
| 8      | 4     | version = 1                                                                                                                                         |
| 12     | 4     | flags (bit0 engram, bit1 MTP, bit2 turbo-profile)                                                                                                   |
| 16     | 32    | config-compat SHA-256 (invalidates snapshots on mismatch)                                                                                           |
| 48     | 4+4   | tensor count, section count                                                                                                                         |
| 64     | 32    | payload SHA-256                                                                                                                                     |
| 128    | 512   | `ModelConfig`: d_model, n_layers, **hybrid mask u64**, n_experts=256, top_k=8, GDN geometry, rope θ, vocab, engram geometry + hash salts, MTP K_max |
| 1024   | n×128 | tensor directory `{name_hash u64, kind u32, dtype u32, off128 u32, len u64, shape[4] u32, rows_pad u32, k_pad u32, flags u32}`                      |
| 16 KB… |       | payload sections                                                                                                                                    |

Tensor addressing is **`base + (off128 << 7)`**: u32 offsets in 128-byte units cover 512 GB. One buffer binding serves all layers and all 256 experts. Per layer, two expert-offset tables (`gate_up`, `down`) of 256 × u32 live in a tiny `meta` section.

### 4.2 Quant types (all tiles are 128 B-multiples and stripe-major)

Weights `W[N_out × K_in]` are padded (K to a multiple of 256, N to a multiple of 8 with zero-weight rows) and stored as **8-row × 256-K tiles**, ordered `[stripe = N/8][ktile = K/256]`. A simdgroup streaming one stripe reads _contiguous_ memory.

| Type            | Per-tile layout (8×256 = 2048 weights)                                     |           Bytes |     bpw | Use                                             |
| --------------- | -------------------------------------------------------------------------- | --------------: | ------: | ----------------------------------------------- |
| `Q4A64`         | nibble plane 1024 B + scale plane 128 B (8 rows × 4 groups × `half2{d,m}`) |  1152 (9 lines) | **4.5** | default bulk: routed + shared experts, QSA proj |
| `Q4A32`         | nibble plane 1024 B + scale plane 256 B (8 × 8 groups)                     | 1280 (10 lines) |     5.0 | sensitive: lm_head, MTP block                   |
| `Q8A32`         | 2048 B i8 + 128 B f16 scales                                               | 2176 (17 lines) |     8.5 | GDN in/out proj if budget allows; KV cache      |
| `Q3A64` (turbo) | 2-bit plane 512 B + 1-bit plane 256 B + scale plane 128 B                  |   896 (7 lines) | **3.5** | routed experts in `turbo` profile               |
| `Q6A256`        | row: 256×6 bit = 192 B + `half2{d,m}`                                      |           196 B |   6.125 | Engram rows (not tiled)                         |

Affine decode `w = d·q + m`; there is no separate zero-point tensor.

**Nibble plane ordering (the coalescing trick).** In a Q4 tile, lane `l` of a simdgroup owns row `r = l>>2`, group `s = l&3` (64 weights). Its 32 nibble-bytes are stored as two 16 B chunks at plane offsets `16·l` and `512 + 16·l`. Each of the two `uint4` loads per lane is therefore a **fully coalesced 512 B simdgroup transaction**. Inside a 16 B chunk, byte `j`'s low nibble is weight `j`, high nibble is weight `j+16` — which lets the kernel decode with the half-precision magic-number trick (`as_type<half>(0x6400 | nib) − 1024h`) on packed words without per-nibble shifts and branches.

**Expert tiles fuse gate+up:** within an 8-row stripe, rows 0–3 are `gate[i..i+3]`, rows 4–7 are `up[i..i+3]`, so one simdgroup produces `silu(gate)·up` for 4 intermediate channels with a single `simd_shuffle` (§5.3).

### 4.3 Engram section (Class F)

- **Directory:** open-addressed hash table, 16M slots × 12 B (`u64 key → u32 row, u16 gain, u16 flags`) ≈192 MB, loaded hot.
- **Rows ↩:** 10.0M × (8 × `Q6A256` = 1568 B + 8 B header) = **1576 B**, 8-byte aligned; a row spans ≤2 pages.
- **Lookup ↩:** `xxh3_64` of 2-gram / 3-gram variants with per-head salts → R=8 rows/token. CPU dequantizes raw row vectors; **gating (context-dependent) runs on the GPU** in `engram_fuse` because it needs the layer-2 hidden state.
- `madvise(MADV_RANDOM)` on the section; targeted prefetch via `fcntl(F_RDADVISE)` (range-precise; `MADV_WILLNEED` fallback).

### 4.4 Zero-copy initialization

```rust
let base = mmap(null, len, PROT_READ, MAP_SHARED, fd, 0)?;
madvise(base + eng.off, eng.len, MADV_RANDOM);                 // Class F
for sec in compute_sections {                                  // Class W
    let buf = device.newBufferWithBytesNoCopy(base.add(sec.off), sec.len,
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked, None)?;
    buf.setPurgeableState(MTLPurgeableState::NonVolatile);
    residency_set.addAllocation(&buf);
}
residency_set.commit(); queue.addResidencySet(&residency_set);  // macOS 15+, process lifetime
```

Engram is deliberately never wrapped (§3).

### 4.5 Precision budget solver

19.5 GB is a hard constraint. Start every compute tensor at `Q4A64`; upgrade in priority order {router gates → f16, lm_head → `Q4A32`, GDN in/out proj → `Q8A32`, MTP block → `Q4A32`, shared expert, QSA proj} while budget remains. Each upgrade must pay for itself in held-out perplexity _and_ tool-call validity on the eval harness. Emit the per-tensor dtype map into the directory. `turbo` additionally tries `Q3A64` on routed experts ranked by routing frequency (hot experts stay `Q4A64`).

---

## 5. Metal kernels and decode dispatch pipeline

### 5.1 Execution model: static ICB, no megakernel in v1

One pre-encoded `MTLIndirectCommandBuffer` per _variant_ (see §6) with baked pipelines/grids; ≈300 dispatches, **zero CPU encoding per token**. Dependent dispatches use barriers; independent work uses `concurrentDispatchThreadgroups`. Variable work (tree width W, expert union U) is handled by **maximum-size grids with early-exit predication** driven by the argument buffer, never by re-encoding. Inter-dispatch gap ≈2–4 µs → ~1 ms/iteration (~4 %); target ≤220 dispatches after fusion (M9).

A persistent megakernel needs a grid-wide barrier, which Metal provides only through device atomics + spin and is safe _only if the whole grid is co-resident_. v1 does not take that risk; an occupancy-probed experimental path is a stretch milestone (§12).

### 5.2 Dense GEMV (workhorse) — `gemv_q4a64`

One simdgroup = one 8-row stripe; TG = 4 simdgroups (32 rows). The input vector, per-64-group sums, and the previous layer's reduction are staged **once per TG**. RMSNorm is folded into the prologue (each TG recomputes the norm over K=2048 — cheaper than a dispatch).

```metal
// y[R] = W[R,K]·x[K].  grid = ceil(R/32) TGs, 128 threads each.
kernel void gemv_q4a64(device const uchar* W      [[buffer(0)]],
                       constant GemvArgs&  a      [[buffer(1)]], // {w_off128, R, K, in_off, out_off, flags}
                       device float*       arena  [[buffer(2)]],
                       threadgroup half*   xs     [[threadgroup(0)]],   // K halves
                       threadgroup half*   xsum   [[threadgroup(1)]],   // K/64 halves
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]])
{
    stage_input_with_rmsnorm_and_partial_sum(arena, a, xs, xsum, tid);   // prologue (fused)
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r = lane >> 2, s = lane & 3;
    const uint stripe = tg * 4 + sg, nkt = a.K >> 8;
    device const uchar* t = W + (a.w_off128 << 7) + (ulong)stripe * nkt * 1152;
    float acc = 0.f;
    #pragma unroll(4)                                       // 4 tiles in flight = 4.5 KB/simdgroup
    for (uint kt = 0; kt < nkt; ++kt, t += 1152) {
        uint4 c0 = *(device const uint4*)(t + 16*lane);
        uint4 c1 = *(device const uint4*)(t + 512 + 16*lane);
        half2 dm = *(device const half2*)(t + 1024 + 4*(r*4 + s));
        const threadgroup half* x = xs + kt*256 + s*64;
        float q = dot_nib32(c0, c1, x);                     // Σ q_i·x_i via magic-number decode, f32 accum
        acc += float(dm.x) * q + float(dm.y) * float(xsum[kt*4 + s]);   // d·Σqx + m·Σx
    }
    acc += simd_shuffle_xor(acc, 1); acc += simd_shuffle_xor(acc, 2);   // fixed tree order → deterministic
    if (s == 0) store_out(arena, a, stripe*8 + r, acc);
}
```

Rewriting `Σ(d·q+m)·x = d·Σq·x + m·Σx` takes the `m` term out of the inner loop (one precomputed `Σx` per 64-group). The inner loop is ≈4 ALU ops/weight; at 90 GB/s and 4.5 bpw that is ≈0.7 Tops/s against ≈4 T available — bandwidth-bound by a safe margin.

**Batch-invariance.** The verify path (W≤8 tokens) uses the **same kernel** with `W` accumulators per lane and identical K-order and shuffle tree, so a token's result is bitwise independent of how many other tokens are in the window. (Prefill uses `simdgroup_matrix`; see §10 for the consequence.)

### 5.3 Fused MoE (expert-major, token-grouped)

Per MoE layer, four dispatches:

| Kernel              | Grid × TG             | Work                                                                                                                                                                                                                                                                                  |
| ------------------- | --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `router_logits`     | 32 × 128              | 256 expert dots per active node; router weights `f16`/`Q8`; x staged once per TG                                                                                                                                                                                                      |
| `route_select_sort` | 1 × 256               | per-node Top-8 (8 `simd_max` passes), normalized weights; **counting sort of (node, expert) pairs into expert-major lists**; compacts unique experts `U ≤ 9·W`; shared expert is always slot 8 (same dispatch, no extra launch)                                                       |
| `moe_gate_up_silu`  | `U_max·(I/4)/…` × 128 | TG ↔ (unique expert, 32-row stripe group). **The TG streams that expert's tiles once** and, for each assigned node (≤W), accumulates against that node's x chunk (K-chunked, 8 KB TG memory). Stripe layout (§4.2) gives `silu(g)·u` via one shuffle; intermediate written to scratch |
| `moe_down`          | `U_max·(d/32)` × 128  | same expert-major scheme; writes per-(node, expert) partials scaled by route weight                                                                                                                                                                                                   |

**Reduction is folded into the next kernel's prologue:** `x_next = residual + Σ partials(≤9 per node)` in fixed expert order (no float atomics, deterministic). The ≈72 KB/TG of partial reads hit L2.

Because grouping is by expert, an expert needed by 3 tree nodes is read **once** (E6 fix). At W=1 this degenerates to the classic Top-8+shared GEMV with `U=9`.

### 5.4 GatedDeltaNet

| Kernel           | Notes                                                                                                                                                                                                                                           |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gdn_inproj`     | fused q,k,v,β,gate + short-conv state update in epilogue; norm-folded prologue                                                                                                                                                                  |
| `gdn_recurrence` | grid 64 × 128: **each TG owns a 128×64 f32 state slice in registers** (64 regs/thread). Reads state once, writes once per iteration (§8.3). Delta rule `S ← α·S + β·k⊗(v − Sᵀk)`. Per-node inputs (q,k,v,β,g) are emitted into the replay cache |
| `gdn_outproj`    | fused gating norm + out-proj + residual                                                                                                                                                                                                         |

For a branching tree, the second branch re-reads the post-replay state from L2 (2 MiB/layer fits in cache), not DRAM. If L2 residency fails on measurement, chain-only trees are the fallback (R4).

### 5.5 QSA (sparse attention) — `↩` design

| Kernel                | Notes                                                                                                                                                              |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `qkv_rope_append`     | writes Q8 KV into **staging** slots; commit is pointer-only                                                                                                        |
| `qsa_block_select`    | q · mean-pooled-K per 64-token page (2048 scores at 128k), top-64 pages → 4096 tokens; caps KV traffic at ≈45 MB + ≈20 MB summaries per step regardless of context |
| `flash_decode_sparse` | split-K over selected pages, online softmax, Q8 dequant inline, tree-attention mask for the window; partials `(m, l, acc[128])`                                    |
| `fd_reduce_oproj`     | fixed-order combine + o_proj + residual                                                                                                                            |

A dense-attention flag exists; sparse is default only above 32k context after the eval gate (R7).

### 5.6 Head, sampling, accept

| Kernel          | Notes                                                                                                                                                                                                   |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lm_head_rows`  | logits **only** for {tree candidate ids ∪ grammar allowed-set}; bitmask-driven; kilobytes instead of 190 MB                                                                                             |
| `lm_head_full`  | predicated; early-exits (≈5 µs) unless a full distribution is needed (free-text span or residual sampling at first rejection)                                                                           |
| `sample_mask`   | fused bitmask AND + argmax/top-p in f32                                                                                                                                                                 |
| `accept_commit` | walks the tree, computes accepted path `j`, appends KV block-table entries (GPU-side), records `pending_replay` for GDN (§8.3), writes the E2aSlot (§2.4), appends committed tokens to the n-gram index |
| `tree_build`    | merges n-gram and MTP branches (§7.3) into the next window                                                                                                                                              |

**Opt-in lossy mode `hot_vocab`:** compute the head over a session-adaptive 32k-token subset (≈40 MB) with a periodic full-head audit every 64 steps measuring miss rate; auto-disabled if misses exceed a threshold. Off by default.

### 5.7 Per-iteration dispatch inventory

| Block                                           |                                                Dispatches |
| ----------------------------------------------- | --------------------------------------------------------: |
| embed (tree nodes), `engram_fuse`               |                                                         3 |
| 30 × GDN layer (3) + MoE (4)                    |                                                       210 |
| 10 × QSA layer (4) + MoE (4)                    |                                                        80 |
| head, sample, accept, tree_build, n-gram insert |                                                         6 |
| MTP draft ×d (each ≈ 6)                         |                                                      0–18 |
| **Total**                                       | **≈300–320** (target ≤220 after prologue/epilogue fusion) |

---

## 6. Iteration lifecycle: two command buffers, CPU in the gap

```
GPU ──[CB_B(i): L2…L39 · head · accept · draft · tree]──►[CB_A(i+1): embed · L0–L1]──►[CB_B(i+1) …]
                                    │  completion/epoch word                  ▲  waitForEvent(E, i+1)
CPU                                 └─ gap thread: read tree → prune by DFA → hash → gather → masks → signal(E)
                                       (≈50–300 µs)       overlaps CB_A(i+1) ≈ 1–2 ms
```

1. **CB_A(i+1)** (embed + layers 0–1) is committed immediately after CB_B(i) on the same serial queue. It consumes the next window's tokens **from a GPU buffer**, so it starts without any CPU involvement.
2. **Gap thread** (spin-parked on the epoch word) reads the new tree and then: (a) sets `node_active` bits (prune grammar-invalid drafts; apply the controller's `W_cap`), (b) computes Engram keys and `F_RDADVISE`s rows for **all active nodes**, (c) NEON-dequants and gathers into `engram_stage`, (d) fetches/computes DFA mask rows for each node's path, (e) writes args and **signals `MTLSharedEvent E`**.
3. **CB_B(i+1)** begins with `encodeWaitForEvent(E, i+1)`, then `engram_fuse` (layer-2 gating/add) and the rest of the model. The GPU stalls only if the gap exceeds CB_A (≈1–2 ms). Warm page-cache gather ≈20–60 µs; cold NVMe ≈0.2 ms (8 parallel 16 KB reads).
4. Masks are needed only at `sample_mask` at the end of CB_B, giving the gap thread ≈20–50 ms of slack for slow DFA-row computation.
5. **Pipelining depth 2** (triple-buffered `Frame{args, logits slot, event value}`); the submission thread only waits on the frame two back.
6. All variants (window caps, MTP depth `d∈{0..3}`, prefill chunk) are encoded **once at init**; dynamic state flows only through the argument buffer and offset tables.

Cancel/thermal/controller decisions are taken in the gap; the GPU never waits on a CPU decision except `E`.

---

## 7. Speculation engine

### 7.1 Why this is a different problem on a MoE

Verifying `W` tokens costs `D + S + R·m(W)` bytes, not `D + S + R`: dense bytes are shared, but each additional token adds new routed experts. With independent routing (256 experts, Top-8), the expected expert-union multiplier is

| W                                | 1   | 2    | 3    | 4    | 5    | 6    |
| -------------------------------- | --- | ---- | ---- | ---- | ---- | ---- |
| `m_ind(W) = 256·(1−(31/32)^W)/8` | 1.0 | 1.97 | 2.91 | 3.81 | 4.70 | 5.55 |

Real routing is temporally correlated; define overlap `ρ ∈ [0,1]` and `m(W) = 1 + (m_ind(W)−1)(1−ρ)`. With the ↩ split (R is only ≈28 % of active bytes) speculation still pays handsomely, but **`ρ` is the number that decides the window size and must be measured on real traces by day 12** (§12).

### 7.2 Draft sources (all GPU-resident; CPU never in the loop)

1. **GPU n-gram & exact-copy index (zero weight traffic).** An open-addressed table in a GPU buffer (2²² slots × 8 B: 32-bit key hash of the last 3 or 4 committed tokens → history position) over (a) Tier 0/1 repo files and tool schemas inserted by a bulk kernel at prefill, and (b) every committed token, inserted by `accept_commit`.
   - **Standard mode:** `ngram_draft` matches the last 3 (fallback: last 2) committed tokens on the GPU and copies up to 6 continuation tokens into the hybrid tree.
   - **Long-span `ExactCopy` mode (`W_copy = 16`):** When a unique 4-gram match occurs inside an active Tier 1 file during an edit/diff span (and `α_ngram > 0.85`), `tree_build` emits a **linear 16-token chain** (no tree branching, `d_mtp = 0`) verified by a dedicated `W=16` ICB variant. Because MoE routing on verbatim copied code exhibits high temporal locality (`ρ ≥ 0.5`), verifying 16 tokens in one pass amortizes dense weights `D+S` by 16×.
2. **Native MTP chain / block-parallel DFlash2-style draft (≈0.27–0.29 GB ↩).** `rmsnorm → mtp_block → shared lm_head rows (masked) → sample`, run at the end of CB_B from the hidden state at the accepted position:
   - _Sequential fallback:_ runs `d ∈ {0..3}` passes (`d × 0.27 GB`).
   - _Block-parallel mode (DFlash2-style, Day-1 `config.json` / `uzu` check):_ if Qwen4's MTP head exposes parallel mask-token slots, all `d=3` draft tokens are predicted in **one single `mtp_block` pass** (~0.29 GB total instead of 0.81 GB), cutting neural draft bandwidth by ~65%.
3. **Grammar-forced tokens.** When the DFA has exactly one legal continuation (JSON punctuation, fixed keys), tokens are _forced_ — `W` grows for free and acceptance is 1.0.

### 7.3 Tree & linear exact-copy shapes

`tree_build` selects between two pre-encoded ICB topologies per iteration:

- **Hybrid Tree (`W ≤ 8`):** Merges n-gram branch + MTP branch + forced tokens (shared-prefix dedupe; root = last committed token). Nodes carry parent index, depth, source tag, and DFA state id. The gap thread prunes grammar-invalid nodes via `node_active`.
- **Linear Exact-Copy Chain (`W = 16`):** Triggered exclusively on high-confidence 4-gram Tier 1 file matches; linear causal mask, zero branching overhead.

### 7.4 Cost-aware window controller (gap thread, ≈1 µs)

Per iteration pick `(mode, W_cap, d_mtp)` among precompiled ICB variants (`Tree W≤8`, `ExactCopy W=16`) to maximize

```text
gain = E_committed(W, α_src) / ( (D + S + R·m_est(W) + B_draft) · 1.08 / BW )
```

- `α` is an EMA per (draft source, position, grammar-span vs. free-text).
- `m_est(W)` is an EMA of _observed_ unique-expert counts from `route_select_sort` (written to a stats ring, per layer-group).
- Compute roofline guard: `time = max(bytes/BW, FLOPs/2.5 TFLOPS)`; at `W=8` tree or `W=16` exact-copy, FLOPs (≈44–88 G, ≈17–35 ms) remain balanced against bandwidth time (`~25–42 ms`).
- **Cost-aware pruning:** prefer nodes whose parents were accepted often; drop leaf nodes whose expected expert-union contribution exceeds their expected accept value.

### 7.5 Verification and sampling

`temperature = 0`: argmax comparison along the tree path. `temperature > 0`: standard speculative rejection sampling; the residual distribution at the first rejected position triggers the predicated full head. RNG is `ChaCha12` keyed by `(seed, position)` so the stream is independent of window shape.

---

## 8. State: snapshots, rollback, persistence, branching

### 8.1 Why the hybrid split helps

30 layers carry O(1) state (60 MiB + ≈3 MiB conv); only 10 layers grow KV (10,880 B/token). An 8k-token prefix costs ≈87 MB of KV pages, shared copy-on-write. A full Tier 0 + Tier 1 snapshot is ≈0.25–0.5 GB, not multi-GB.

### 8.2 Snapshot object

```rust
pub struct Snapshot {
    pub tier: Tier,                       // T0System | T1Repo | T2Turn | T2Branch
    pub parent: Option<SnapshotId>,
    pub gdn_state: GpuSlice,              // 30 × 2 MiB f32 (+ conv) — lossless blit
    pub kv_len: u32, pub kv_pages: Vec<PageId>,   // refcounted, CoW, never copied
    pub pending_replay: ReplayRef,        // §8.3 (empty at turn boundaries)
    pub last3: [u32; 3], pub dfa: u32, pub rng: ChaCha12State, pub config_hash: [u8; 32],
}
```

- **Create:** one GPU blit (≈64 MiB ≈1.3 ms) + page refcount bumps.
- **Restore:** blit back + block-table copy → **<2 ms**.
- **Tiers:** T0 (system + tool schemas, 4–8k tokens, pinned), T1 (repo map + open files, 16–32k, chained on T0, refreshed in the background when files change _without_ re-prefilling T0), T2 (turn checkpoints + branches, LRU).
- **Lossless snapshots only** (f32 states); lossy compression would break replay determinism.

### 8.3 GDN rollback by deferred-commit replay (fixes E2)

State buffers: ping-pong `S_A`/`S_B` per layer. Invariant at iteration `i` start: the stored state is the state after all tokens committed through iteration `i−2`; the **pending list** `P` holds the tokens accepted in iteration `i−1` with their cached per-layer inputs (q,k,v,β,gates ≈ 16.5 KB/token/layer — kept from the verify pass, which is causal and therefore identical to what a replay would recompute).

In `gdn_recurrence` at iteration `i`, each TG:

1. loads its state slice from `S_A` (**one DRAM read**),
2. replays the `j_{i−1}` tokens of `P` from the cache (no outputs, tiny compute),
3. **writes the post-replay slice to `S_B` (one DRAM write)** — this is the committed state through iteration `i−1`,
4. processes the new window's nodes (outputs only; the state is not written), emitting this iteration's inputs to the replay cache.

Then ping-pong. **State traffic per iteration is exactly one read + one write independent of `j`**, with no eager replay and no per-node checkpoints (which would cost W × 60 MiB). Rejected nodes' inputs are simply never replayed.

- **KV (10 QSA layers):** verify writes nodes into staging slots; commit = GPU-side block-table append of the winning path. Rejection is pointer-only, zero data movement.
- **Grammar/RNG:** DFA advances only on committed tokens; RNG is keyed by position (§7.5).
- **Optional `gdn_state=f16` flag:** halves state traffic (−0.063 GB, ≈3 %); registers still accumulate f32. Gated on long-context drift evaluation; off by default.

### 8.4 Rewind, context compaction, branching

- **Checkpoints:** one T2 checkpoint at every turn end (ring of 6), plus T0/T1. `Rewind{to_pos}` restores the nearest checkpoint ≤ `to_pos`, truncates KV (pointer), and re-prefills the gap (≤ one turn).
- **Compaction/edit of history:** the SDK sends the new token list; the daemon finds the longest common prefix against checkpoint boundaries and prefills only the remainder.
- **`Fork`:** refcount bump + CoW; branches share T0/T1 pages physically; abandoned branches return 64-token pages to the pool (fixed-size pages → no defragmentation ever).

### 8.5 NVMe persistence (content-addressed prefix cache)

- Key: `sha256(config_hash ‖ token-chain-hash)`. File `.kpfx` = header + GDN state + KV pages + n-gram index fragment.
- T0/T1 snapshots are written once and **survive daemon restarts and reboots**: the 19 s T0 prefill (§10) is paid once ever per distinct system prompt.
- **15-minute session checkpoint** (live GDN state ≈64 MiB + KV 0.7–1.4 GB + DFA/RNG) written by the low-QoS thread as sequential NVMe I/O (≈0.5 s, no GPU stall — GPU reads the KV pages; no copy kernel). A crash/power loss resumes in seconds.

---

## 9. Grammar-constrained sampling (<0.1 ms visible)

- **Compile** (harness SDK, pure Rust, llguidance-class): JSON Schema/regex → flat DFA/pushdown tables, uploaded once into `blob`. One compiled program, two executors (harness authoritative for committed tokens; daemon gap-thread walker for tree nodes).
- **Scope:** masking applies only inside structured spans (`<tool_call>…</tool_call>`, JSON bodies). Free-text and code run unconstrained so new identifiers are never blocked.
- **Mask cache:** per DFA state, a 74 KB bitmask row + allowed-list when `|allowed| < 4096`, in the GPU-wrapped `mask` region (128-row LRU). Rows for all tree-node states are produced in the gap with ≥20 ms slack.
- **Application:** fused into `sample_mask` (bitwise AND over 18,992 words, ≈10 µs).
- **Masked head:** when the allowed set is small, `lm_head_rows` reads kilobytes instead of ≈190 MB (≈9–10 % of an iteration's bytes) — worth ≈5–10 % end-to-end on structured traces.
- **Forced-token fast path** (§7.2.3) skips sampling entirely.
- **Budget:** DFA advance ≈2 µs + row fetch ≈6 µs + fused apply ≈10 µs → **<30 µs visible**.
- **Thinking suppression:** for routine tool turns the chat template pre-fills an empty think block so no bandwidth is spent on hidden chain-of-thought.

---

## 10. Prefill

### 10.1 Compute and numerics

Chunked (2048 tokens) `simdgroup_matrix` GEMM; dense causal flash attention for QSA; **GDN chunkwise delta rule** (intra-chunk matmuls + inter-chunk state carry); MoE prefill touches most of 256 experts per chunk, so weights amortize. Prefill is **compute-bound**: ≈6 GFLOP/token at ≈2.5 TFLOPS achieved → **≈350–450 tok/s**. A Metal-4 `tensor_ops` matmul path is kept behind a feature flag for hardware with GPU matrix units; on M4 it falls back to `simdgroup_matrix`.

Numerics note: prefill (MMA) and decode (batch-invariant scalar-FMA) differ in float order. Determinism is defined _given the same chunk schedule_, and prefix snapshots always come from prefill; decode replay is bitwise stable.

### 10.2 Streaming prefill (hides tool latency)

`Append{STREAM}` lets the harness push tool stdout/file contents as they arrive. The daemon prefills in ≥256-token micro-chunks (GPU is idle while the tool runs), so by the time the tool exits, most of its output is already in state. `FINAL` closes the append; only the unprocessed tail remains. This turns the dominant agent latency (tool-output ingest, ≈2–5 s per 1–2k tokens) into a mostly overlapped cost.

### 10.3 Between-turn idle work

While the harness thinks, the daemon: refreshes T1 when file hashes change, writes pending `.kpfx`, re-warms Engram hot pages for the active repo, and runs `hot_vocab` audits. All preemptible at chunk granularity by a new `Generate`.

---

## 11. Performance model (M4 base, 120 GB/s peak)

**Assumptions:** sustained GEMV 90 GB/s (75 % of peak; gate ≥88 GB/s microbench), 1.08× overhead factor (dispatch gaps, tails), bytes from §0.3: `D+S = 1.43 GB`, `R = 0.56 GB`. All numbers ±5 %; `α`, `ρ` unmeasured until M5 gate.

### 11.1 Raw decode (B=1)

`1.43 + 0.56 = 1.99 GB → 22.1 ms → ×1.08 = 23.9 ms → ≈42 tok/s` (range 38–48).

### 11.2 Speculative decode, effective tok/s

Free drafts (n-gram / forced / `ExactCopy W=16`) for structured and file-edit spans; block-parallel or sequential MTP drafts for prose. `E = (1−α^W)/(1−α)`.

| Regime                                        | α    | Shape       | Conservative `ρ=0` | **Expected `ρ=0.35`** | Optimistic `ρ=0.6` |
| --------------------------------------------- | ---- | ----------- | -----------------: | --------------------: | -----------------: |
| Raw (no spec)                                 | —    | W=1         |                 42 |                **42** |                 42 |
| Prose / reasoning (MTP d=3, parallel)         | 0.70 | Tree W=4    |                 58 |                **66** |                 72 |
| Mixed agent turn                              | 0.85 | Tree W=6    |                 78 |                **96** |                112 |
| JSON tool calls / structured diffs            | 0.90 | Tree W=8    |                 88 |               **110** |                132 |
| Verbatim file / code-block copy (`ExactCopy`) | 0.94 | Linear W=16 |                112 |               **148** |               175+ |

For a realistic coding-agent turn (50% structured/diffs, 20% exact-copy, 20% mixed, 10% prose), expected blended throughput is **~95–105 tok/s** (conservative ~80, optimistic ~120+).

### 11.3 Latency

| Event                | Time                                                            |
| -------------------- | --------------------------------------------------------------- |
| Prefill throughput   | ≈350–450 tok/s                                                  |
| Cold T0 (8k)         | ≈19 s — **once ever** (persisted, §8.5)                         |
| Cold T1 (32k)        | ≈75 s — once per repo state, refreshed incrementally            |
| Warm-turn restore    | <2 ms                                                           |
| 300-token suffix     | ≈0.7 s; with streaming prefill, tail typically <0.3 s           |
| 2k-token tool result | ≈5 s serial → ≈1 s tail with streaming                          |
| Engram cold miss     | +0.2 ms in the gap, hidden under CB_A                           |
| 128k context         | ≈+5 % decode (sparse KV); dense would be +1.39 GB/step (≈+60 %) |
| Cancel               | ≤ one iteration (25–55 ms)                                      |

### 11.4 Memory and power

Daemon peak RSS ≈27.1 GB, wired ≈22.2 GB, swapouts = 0 by construction. Report tokens/J via `powermetrics` in the final benchmark.

---

## 12. 30-day plan with hard gates and kill criteria

| Days  | Deliverable                                                                                                                                                | Exit gate                                                                                                                                                       |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1–3   | `kestrel-convert` + `.q4m4` + no-copy loader + residency set + `gemv_q4a64` (plane-split T8×256)                                                           | dequant bit-exact vs f64 ref; **GEMV ≥ 88 GB/s** on 4096²; if <75 GB/s, redesign tile before anything else                                                      |
| 4–8   | GDN recurrence (+deferred replay, registers) + chunkwise prefill; QSA Q8 paged KV + sparse flash-decode; full forward; **record per-layer routing traces** | argmax match ≥99.9 % vs reference on 10k tokens, cosine >0.999                                                                                                  |
| 9–12  | Expert-major MoE + static ICB + argument buffers + two-CB loop; **measure `ρ` and α-proxy on recorded agent traces**                                       | raw decode **≥40 tok/s**; CPU encode ≤200 µs; **decision:** `ρ<0.2` → cap `W_max=4` and weight MTP more; `ρ≥0.35` → proceed as modeled                          |
| 13–16 | Engram tier (`F_RDADVISE`, governor, `engram_fuse`) + IPC rings + daemon + SDK (Rust + C ABI); start 10 h soak on D16 night                                | gap-thread p99 <300 µs; ring publish p99 <50 µs; **soak: 0 swapouts, RSS ≤28 GB**                                                                               |
| 17–20 | GPU n-gram index + `ExactCopy W=16` linear variant + tree verify + cost-aware controller + block-parallel/sequential MTP chain                             | **≥80 tok/s** on structured/copy traces; byte-identical record/replay; kill neural MTP if <0.4B-incremental assumption fails and ship n-gram + `ExactCopy` only |
| 21–23 | Grammar DFA + mask cache + masked head + fused sampler + forced tokens                                                                                     | 100 % tool-call schema validity; visible overhead <0.1 ms                                                                                                       |
| 24–26 | 3-tier snapshots + `.kpfx` persistence + streaming prefill + rewind/fork + 15-min checkpoints                                                              | restore <2 ms; warm tail <0.5 s with streaming; crash-resume <10 s                                                                                              |
| 27–28 | Tuning: sparse-QSA eval, `turbo` profile (`Q3A64`), `gdn_state=f16`, dispatch fusion toward ≤220                                                           | each flag ships default-on only if quality gate passes and ≥3 % gain                                                                                            |
| 29–30 | Head-to-head vs **oMLX (with DFlash2 + prompt-copy enabled)** and **baseRT** on identical prompts (8k–64k ctx); `powermetrics` tokens/J; final 10 h soak   | **≥1.25× end-to-end agent turn speed** (decode + streaming tool prefill) vs latest oMLX at 32k–64k ctx with 0 swapouts, **or** written per-kernel gap analysis  |

**Benchmark protocol:** three corpora (8k-prefix JSON turns, 64k retrieval, free prose); report tok/s, warm/cold TTFT, RSS curve, swapouts, J/token, acceptance by source, observed `ρ` and `m(W)`.

**Stretch (post-30 days):** occupancy-probed persistent megakernel; GPU-encoded ICB for data-dependent grids; frequency-ranked per-expert precision; Metal-4 tensor-op prefill on newer silicon.

---

## 13. Risk register and verification

### 13.1 Risks

| #   | Risk                                                                                                       | Mitigation                                                                                                 |
| --- | ---------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| R1  | **MTP head has ~2B _private_ active params** (not ~0.4B incremental) → neural drafting loses to raw decode | Day-1 check from `config.json`; auto-disable MTP, run n-gram + forced tokens only                          |
| R2  | **Expert overlap `ρ` low**                                                                                 | Controller shrinks `W`; `turbo` profile shrinks `R`; decision gate D12                                     |
| R3  | **Wired limit** < 22.2 GB                                                                                  | `safe`/`turbo` profile; verify default `iogpu.wired_limit_mb` before advising `sysctl`                     |
| R4  | GDN second-branch state re-read misses L2                                                                  | chain-only trees (no branching)                                                                            |
| R5  | ICB barrier semantics on `MTLIndirectComputeCommand`                                                       | verify `dispatchThreadgroups` barrier behavior; fallback: per-layer barrier flags / explicit event encodes |
| R6  | Mid-CB GPU→CPU publication via epoch word is undocumented                                                  | completion-handler path is authoritative; fast path is optional                                            |
| R7  | Sparse-attention quality at >32k                                                                           | dense A/B flag, eval-gated                                                                                 |
| R8  | 32 KB TG-memory limit vs W×K staging and GDN register state                                                | K-chunking (8 KB); fallback 128×32 state slices (2× grid)                                                  |
| R9  | Real Engram/QSA/GDN geometry differs from `↩`                                                              | all geometry from `ModelConfig`; shaders specialized by function constants                                 |
| R10 | Cold-start disk speed on small SSD tiers                                                                   | pre-fault, persist prefix cache, report in `Stats`                                                         |

### 13.2 Repo extraction checklist (run against `baseRT`, `uzu`)

| #   | Extract                                                                  | Grep targets                                                                 | Updates                    |
| --- | ------------------------------------------------------------------------ | ---------------------------------------------------------------------------- | -------------------------- |
| 1   | Quant block layout, scale/zero dtype, tile interleave, no-copy alignment | `rg "newBufferWithBytesNoCopy\|pageSize\|0x4000\|scale\|zero"`               | §4 tiles, §5.2             |
| 2   | MoE fusion, hidden-state staging, router→dispatch                        | `rg "top_k\|router\|expert\|simd_sum\|threadgroup"`                          | §5.3, megakernel viability |
| 3   | ICB vs re-encode, shared events, ring slots                              | `rg "IndirectCommandBuffer\|MTLSharedEvent\|addCompletedHandler\|waitUntil"` | §5.1, §6, R5               |
| 4   | Draft placement, verify batch shape, rollback                            | `rg "draft\|spec\|accept\|rollback\|verify\|dflash"`                         | §7, §8.3                   |
| 5   | KV paging/quant, recurrent state handling                                | `rg "page\|block_table\|kv.*q8\|fp8\|state"`                                 | §3, §8                     |
| 6   | Sampling/mask location                                                   | `rg "sample\|mask\|grammar\|logit"`                                          | §9                         |

Any finding that contradicts a choice here should update the cited section; none of the design depends on an unverified claim about those repositories.

---

## 14. Workspace layout

`kestrel-core` (model, state, snapshots, controller) · `kestrel-metal` (kernels, ICB, residency, thermal) · `kestrel-shm` (rings, protocol, persistence) · `kestrel-grammar` (DFA, shared by SDK and daemon) · `kestrel-tokenizer` · `kestrel-sdk` (Rust + C ABI) · `kestrel-convert` · `kestreld` · `kestrel-bench`. Rust 2024 edition; shaders compiled at build time and embedded.
