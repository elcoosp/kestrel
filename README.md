# Kestrel

A Rust inference-engine workspace for Apple Silicon (see
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design).

## Status

**All subsystems implemented and tested (125 tests)** against
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), with honestly documented
scope limits instead of silent stubs:

- No trained weights or vocab files ship in the repo, so weights are
  deterministic synthetic parameterizations (`ModelWeights::for_config`,
  seeded by `DEFAULT_WEIGHTS_SEED`); the daemon's generation loop runs
  the full hybrid forward (`kestrel-core::forward`) end-to-end —
  chunked GDN prefill, sparse QSA attention, top-k MoE, per-layer
  routing traces, `lm_head` logits with grammar masking — verified
  token-exact against a standalone forward run. The GPU (`kestrel-metal`)
  fast path is implemented and GPU-tested but not yet wired into the
  daemon's generation loop (the §12 Days 9–12 two-CB loop is the
  remaining slice of that row); the T2 engram-gather thread joins the
  worker set with the real Engram tier (Days 13–16), not a synthetic one.
- `kestrel-convert` completes SafeTensors + `.q4m4`; ONNX/TensorFlow inputs
  return `Err(UnsupportedFormat)`.
- Grammar masking covers token-level DFAs, literal sequences, and a
  regex-subset compiler; a full JSON-Schema pushdown compiler is not
  implemented.
- `.kpfx` v2 persists GDN state/KV length/last-3 tokens plus the token
  chain, so restore-after-restart replays the chain through the real
  forward and resumes the exact state; KV page contents are still not
  persisted (the §8.5 page-copy restore is the Days 24–26 row).

| Crate | Contents | Status |
|---|---|---|
| `kestrel-shm` | POSIX SHM (one 28 MiB mapping, 6 regions), SPSC rings, 128-byte UDS frames + handshake, `SCM_RIGHTS` fd passing, n-gram/tier-1 indexes | Implemented |
| `kestrel-grammar` | Byte-level DFA + token-level DFA/mask rows, literal + regex-subset compilers | Implemented |
| `kestrel-tokenizer` | Lexical tokenizer + BPE (`vocab.json`/`merges.txt` loader, u32 ids) | Implemented |
| `kestrel-core` | `ModelConfig`, full hybrid forward (chunked GDN prefill §10.1, sparse QSA attention §5.5, top-k MoE with routing traces), cost-aware controller inputs (expert-major `route_select_sort` §5.3, trace ρ measurement, D12 `W_max` decision), GDN delta-rule CPU reference, paged KV (Q8A32, CoW fork), snapshot capture/resume (`ForwardCapture`), `.kpfx` v2 persistence, dense+sparse rollback | Implemented |
| `kestrel-sdk` | Client API (open/append/generate/grammar/pin/fork/rewind/checkpoint) + C ABI | Implemented |
| `kestrel-metal` | Real objc2-Metal backend: embedded shaders (plane-split T8×256 `gemv_q4a64`), no-copy `.q4m4` section buffers + residency set (`load_q4m4`), indirect command buffers, CPU references incl. the GEMV lane model | Implemented (ICB executed sequentially; bindings gap documented) |
| `kestrel-convert` | `.q4m4` container, Q4A64/Q4A32/Q8A32/Q3A64/Q6A256 quantizers (§4.2 plane nibble order), f64-bit-exact dequant, SafeTensors load/save, precision solver, `mmap` no-copy loader (`loader::Q4m4Mapping`) | Implemented (ONNX/TensorFlow → `UnsupportedFormat`) |
| `kestreld` | Serving daemon: control-socket dispatch, T1/T4/T5 worker threads, real hybrid forward generation | Implemented |
| `kestrel-bench` | Timing helpers + harnesses (GEMV GB/s CPU + real-Metal GPU GB/s, GDN tok/s, tokenizer, rollback, RSS, TTFT) | Implemented |

## Build and test

```sh
cargo build --workspace        # debug build
cargo test --workspace         # full test suite
cargo clippy --workspace --all-targets -- -D warnings   # pedantic lints are denied
cargo fmt --all --check
cargo run -p kestreld          # smoke check: creates SHM, prints status, exits
cargo run -p kestreld -- --ctl /tmp/kestrel.sock   # serve mode (Shutdown frame exits)
```

Requires Rust 1.88+ (edition 2024; the locked `sha2 0.11.x` needs 1.88). Release builds use fat LTO
(`[profile.release]` in the root `Cargo.toml`); `.cargo/config.toml` sets
`target-cpu=native` for the build host — delete it for portable builds.

Examples (two processes):

```sh
cargo run --example server_demo -p kestrel-shm   # terminal 1
cargo run --example client_demo -p kestrel-shm   # terminal 2
cargo run -p kestrel-core --example row2_forward_gate   # Days 4–8 gate quantities
cargo run -p kestrel-core --example row3_rho            # Days 9–12 ρ + D12 decision
cargo run -p kestreld --example daemon_forward          # Days 9–12 slice 1: daemon ↔ real forward
```

## Layout notes

- One shared-memory mapping (`/kestrel-blob`, 28 MiB) holds six logical
  sub-regions (A2E/E2A rings, blob, logits, mask, engram stage). The daemon
  passes its fd to clients with `SCM_RIGHTS` after the handshake; clients
  map the same object instead of naming it.
- Control frames are fixed 128-byte `#[repr(C)]` structs (compile-time
  asserted). Handshake is split into client (`Hello`, proto 1) and server
  (`HelloAck`, proto 2) halves with page-size verification.
- Dependencies are minimal and single-versioned where it matters (one
  `libc` across the workspace): `serde`, `sha2`, `libc`, and the `objc2`
  Metal stack on macOS. `cargo audit` and `cargo deny check` are clean;
  `cargo tree --duplicates` reports none.
