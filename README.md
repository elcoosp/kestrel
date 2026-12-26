# Kestrel

A Rust inference-engine workspace for Apple Silicon (see
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full design).

## Status

**All subsystems implemented and tested (299 tests)** against
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), with honestly documented
scope limits instead of silent stubs:

- No trained weights or vocab files ship in the repo, so weights are
  deterministic synthetic parameterizations (`ModelWeights::for_config`,
  seeded by `DEFAULT_WEIGHTS_SEED`); the daemon's generation loop runs
  the full hybrid forward (`kestrel-core::forward`) end-to-end —
  chunked GDN prefill, sparse QSA attention, top-k MoE, per-layer
  routing traces, `lm_head` logits with grammar masking — verified
  token-exact against a standalone forward run. The §12 Days 9–12
  two-CB iteration lifecycle is implemented on the real Metal API
  (static ICBs executed via `executeCommandsInBuffer`, argument
  buffers, `MTLSharedEvent` wait/signal) and the daemon drives one
  iteration per committed token over the model graph's **decode stack**
  (`kestrel-metal::graph`, the full **hybrid** decode stack — GDN and
  QSA blocks per the hybrid mask):
  `CB_A` the §5.7 `embed` of the committed token staged into the §6
  GPU tokens buffer plus the **full layer blocks** 0..1 — per layer
  either the §5.4 GDN attention chain over the staged pre-step state
  (RMSNorm → fused in-projections → sigmoid β/α → `gdn_recurrence` →
  out-projection → residual) or the §5.5 QSA block (`qkv_rope_append`
  rope + Q8 append into the staged KV slots → `qsa_block_select` page
  scoring → `qsa_select_pages` top-8 selection → `flash_decode_sparse`
  gathered softmax with Q8 dequant inline → `fd_reduce_oproj` fused
  o-proj + residual), each closed by the §5.3 expert-major block,
  chained through the shared residual stream so layer 1 consumes
  layer 0's post-MoE output; `CB_B` the remaining full layer blocks
  (layers 2..N) plus the §5.6 head — final `RMSNorm` + `lm_head` into
  the logits buffer — behind the `encodeWaitForEvent(E)` the submit
  encodes. Per-iteration QSA state (rope position, committed KV
  length) flows through the Frame's QSA window (offset 48). Every
  stage output of every layer is verified against the CPU oracle
  (`cpu_ref::decode_stack_cpu`, bitwise the real forward — pinned by
  the `row3_layer_stack` GDN tests and the `row3_hybrid_stack` hybrid
  tests) per iteration (fail-open), and the per-layer unique-expert
  counts (layer 0's into the EMA) feed the §7.4 `m_est`. The fix the
  hybrid mirror surfaced: the forward's QSA attention now softmaxes
  per head (§5.5 flash-decode semantics) instead of jointly across
  heads. The committed tokens stay CPU-forward-exact either way.
- The §12 Days 9–12 row's remaining noun — **measure ρ and α-proxy on
  recorded agent traces** — lands end-to-end: a session's per-layer
  routing trace plus its token stream and per-token span kinds record
  into a real `.ktrc` artifact (`kestrel-core::trace::RecordedTrace`,
  the `.kpfx` header conventions — magic, version, `sha256` payload
  trailer; corrupt files are rejected, f32 weights round-trip
  bit-exact), and the α-proxy measurement replays the trace through
  the §7.2 standard-mode n-gram index (`trace::NgramTable` — the
  daemon session index's insert order and token-verified draft
  semantics, pinned per-position against the `cpu_ref` oracle by the
  kestreld `row3_alpha_proxy` test) scoring every draft against the
  recorded continuation: the §7.4 per-source α EMA split by
  grammar-span vs. free-text (the `α_ngram` the controller and the
  §7.2.1 arm gate consume), the mean accepted depth (the §11.2 `E` the
  gain formula prices), and the §7.2.1 unique-4-gram exact-copy rate
  with the longest verbatim span; `measure_recorded_trace` returns ρ +
  α + the D12 `W_max` decision in one report. The `row3_alpha_proxy`
  core tests pin the artifact round-trip, the corrupt-file errors, and
  the α endpoints (verbatim re-emission → α = 1 and the copy gate
  arms; unrepeatable tokens → α = 0); the `alpha_proxy` bench prices
  the offline measurement at the plan's 2²²-slot geometry over a 10k
  -token §12-protocol session.
- `kestrel-convert` completes SafeTensors + `.q4m4`; ONNX/TensorFlow inputs
  return `Err(UnsupportedFormat)`.
- Grammar masking covers token-level DFAs, literal sequences, and a
  regex-subset compiler; a full JSON-Schema pushdown compiler is not
  implemented.
- `.kpfx` v2 persists GDN state/KV length/last-3 tokens plus the token
  chain, so restore-after-restart replays the chain through the real
  forward and resumes the exact state; KV page contents are still not
  persisted (the §8.5 page-copy restore is the Days 24–26 row).
- The §12 Days 13–16 **Engram tier** lands end-to-end: `fcntl(F_RDADVISE)`
  range prefetch (macOS) with the `MADV_WILLNEED` fallback and the
  `mincore`/`MADV_DONTNEED` hot-set mechanics in `kestrel-convert`; the
  §3.1 governor in `kestreld` (real pressure sources — Jetsam level on
  macOS, PSI/`meminfo` on Linux — thermal EMA with hysteresis, context
  admission, checkpoint-ring trim, hot-set evictions); the §6.2 gather
  (salted keys → real row prefetch → Q6A256 dequant → the §2.3
  `engram_stage` region) and the §6.3 `engram_fuse` CB_B prologue in the
  two-CB loop, bitwise pinned against the CPU oracle. The row's exit
  gates are pinned by benches: ring publish p99 ≈0.06 µs (gate <50 µs),
  engram gather p99 ≈15 µs (gate <300 µs); the 10 h soak's measurement
  half is now mechanical — `kestrel-bench::soak` samples the live
  memory quantities (`/proc/self/status` `VmRSS`/`VmSwap` on Linux,
  `ru_maxrss` elsewhere) and evaluates the row's exit gate (0
  swapouts, RSS ≤ 28 GiB) over the whole run, and `kestreld`'s `soak`
  example is the runnable overnight harness (`KESTREL_SOAK_SECS`,
  default the plan's 36000 s; a gate failure exits nonzero) — the
  10-hour run itself stays an operational run on Apple hardware.
- The §12 Days 17–20 row's **slice 1 — the §7.2 source-1 n-gram draft
  index** lands end-to-end: the open-addressed 2²²-slot × 8 B table
  (FNV-1 3-gram/2-gram keys → history position, entries never
  overwritten) mirrored host-side per session (`kestrel-metal::cpu_ref`
  n-gram section, the oracle) and on device as three real Metal kernels
  (`ngram_bulk_insert` at prefill for Tier 0/1 spans, `ngram_insert` at
  the accept seam inside the static `CB_B` tail, `ngram_draft` — last-3
  with last-2 fallback, ≤6 continuations) bound through the Frame's
  n-gram window (offset 56); the daemon bulk-inserts every appended
  span, inserts every commit, publishes the per-session draft
  (`session_draft`/`session_draft_queries`/`ngram_errors`), and on a
  Metal host verifies the GPU table (bitwise whole-table seed pin +
  per-iteration probe-chain/draft checks) against the host oracle,
  fail-open. The gap-thread share is pinned by the `ngram_draft` bench:
  insert+draft p99 ≈2 µs (gate <50 µs — the §6 gap budget's tight
  floor is 50 µs).
- The §12 Days 17–20 row's **slice 2 — tree verify** lands end-to-end:
  the §7.3 "Hybrid Tree (`W ≤ 8`) … root = last committed token" is
  built per iteration in the daemon from the §7.2 n-gram index (the
  root level drafts from the commit-time query; every deeper node
  expands its own path through the same standard-mode oracle;
  grammar-invalid tokens are pruned at build time and the §3.1 thermal
  `W_max` binds the window cap), and the §7.5 "temperature = 0: argmax
  comparison along the tree path" walk accepts the argmax-matching
  branch — accepted draft nodes commit through the real forward (each
  with its own engram gather and two-CB iteration) and the burst goes
  out in one E2aSlot with `accepted_depth` set (§2.2 "One E2aSlot per
  iteration carries up to 8 committed tokens"). The walk is the host
  reference the GPU verify window will pin: the core tests prove the
  committed burst is token-exact against sequential decode and the
  committed state is bitwise the sequential run's (the row's
  "byte-identical record/replay" gate) for perfect, wrong, and
  branching drafts; the daemon e2e tests pin burst commits through the
  real serving path (a grammar-forced cycle accepts
  `accepted_depth ≥ 1`) and stream equality against a host sequential
  reference. The decision layer's gap share is pinned by the
  `tree_verify` bench: tree build + walk p99 ≈29 µs (gate <50 µs — the
  §6 gap budget's tight floor). The seeded-sampler path (§7.5
  temperature > 0) and the GPU W-node verify window are later slices.
- The §12 Days 17–20 row's **slice 3 — the §7.2.1 long-span ExactCopy
  (`W_copy = 16`) mode** lands end-to-end: the §7.2 index now keys the
  4-gram ("last 3 or 4 committed tokens") alongside the 2/3-gram
  entries (oracle + `ngram_insert`/`ngram_bulk_insert` kernels, same
  insert order, whole-table mirror still bitwise), the copy walk
  verifies each candidate's tokens (the mixed-width key space makes
  hash equality alone insufficient), and `exact_copy_cpu` returns the
  unique strictly-earlier match with up to 15 verbatim continuations.
  The daemon's gap-thread decision arms on the §7.4 α EMA for the
  n-gram source (`NgramAlpha`, weight-0.3, the same α the `m_est` EMA
  uses) crossing the plan's `α_ngram > 0.85` gate, requires the match
  inside a bulk-inserted Tier 0/1 span, and `tree_build` then emits the
  §7.3 "Linear Exact-Copy Chain (`W = 16`)" (`kestrel-core::tree::
  exact_copy_chain`: root + 15 drafted continuations, no branching,
  `d_mtp = 0`, the §3.1 thermal de-rate binding it like the tree
  window) instead of the hybrid tree; the §7.5 walk is unchanged — the
  chain is a degenerate tree — and a full acceptance commits 15 drafted
  tokens + the correction in one iteration, published as consecutive
  `E2aSlot`s (one slot carries 8; the harness pops through to
  `finish`). The e2e tests drive the forced re-emission of an appended
  "repo file" through the real serving path (α climbs, the trigger
  fires, `accepted_depth` = 15, the stream is the file exactly) and pin
  the disarmed path (unaccepted drafts keep α under the gate; the
  stream stays token-exact vs sequential decode). The decision layer's
  gap share is pinned by the `exact_copy` bench: matcher miss p99
  ≈0.07 µs, hit matcher+build p99 ≈1.6 µs, full-acceptance walk p99
  ≈33 µs, combined p99 ≈29 µs (gate <50 µs). The §2.2
  one-slot-per-iteration wording vs the §7.3 `W = 16` window is the
  plan's own tension — the burst resolves it as consecutive slots
  (noted in the PR body; the plan doc is untouched).
- The §12 Days 17–20 row's **slice 4 — the §7.4 cost-aware window
  controller** lands end-to-end: `kestrel-core::controller::pick_window`
  is the plan's per-iteration "(mode, W_cap, d_mtp) among precompiled
  ICB variants (`Tree W≤8`, `ExactCopy W=16`) to maximize gain" — the
  §7.4 gain formula `E_committed(W, α_src) / ((D + S + R·m_est(W) +
  B_draft) · 1.08 / BW)` over the §7.1 union model
  `m(W) = 1 + (m_ind(W)−1)(1−ρ)`, the §11.2 `E = (1−α^W)/(1−α)` and the
  §11 roofline guard `time = max(bytes·1.08/BW, FLOPs/2.5 TFLOPS)`,
  with the §0.3/§11 constants as `TrafficModel::default`. The daemon's
  gap step feeds it the session's α EMA, the governor's §3.1 `W_max`
  and `d_mtp` caps, the config geometry, and the §7.2.1 arm probe
  (α gate + the unique Tier 0/1 4-gram match, probed once and handed
  to the chain when the argmax lands there); the tree union is priced
  at the conservative ρ = 0 column and the chain's at the §7.2.1
  verbatim-span locality (ρ ≥ 0.5). The pick steers the window: the
  tree cap is the picked `W_cap` (no longer the raw governor value —
  the controller narrows it when low α makes wide windows lossy) and
  the exact-copy chain runs only when the argmax picks it; the pick
  `(mode, W_cap, d_mtp)` is recorded per session
  (`session_window_picks`/`session_last_window_pick`). The formula
  reproduces the plan's own anchors from the pinned constants (raw W=1
  ≈42 tok/s §11.1; tree W=4 α=0.7 ρ=0 → 59.2 vs the table's 58; tree
  W=8 α=0.9 ρ=0.35 → 112.0 vs 110), and the unmeasured-MTP semantics
  are honest: `d_mtp` candidates enumerate only when the §7.2 source-2
  chain supplies drafts (`mtp_available`, the row's remaining slice) —
  an unmeasured α_mtp never drafts, since its 0.27 GB/step `B_draft`
  buys zero E credit. The decision's gap share is pinned by the
  `window_pick` bench: pick p99 ≈0.9 µs over the full candidate sweep
  (gate <50 µs; §7.4 budgets the controller at ≈1 µs).
- The §12 Days 17–20 row's **slice 5 — the §7.2 source-2 MTP chain**
  lands end-to-end: the sequential fallback's "`rmsnorm → mtp_block →
  shared lm_head rows (masked) → sample`" passes (§7.2 "runs
  `d ∈ {0..3}` passes") draft from the accepted position's hidden
  state through the real `MtpWeights` (the model's native MTP head,
  `mtp.norm`/`mtp.proj` in `ModelWeights`, synthetic-parameterized
  like every tensor; the head is the shared `lm_head`, masked rows
  only under a grammar — §5.6 `lm_head_rows` semantics — so a
  constrained chain proposes only legal tokens). The §7.3 tree
  "merges n-gram branch + MTP branch" per iteration: the picked
  `d_mtp` chain attaches first (the pick paid its `B_draft`), nodes
  carry the plan's source tags (`NodeSource`), and the shared-prefix
  dedupe joins the branches. The §7.4 pick consumes the chain: the
  MTP source's α EMA (seeded at the neutral 0.5 prior, like the
  n-gram source's first tree) is measured from the walks, and the
  argmax moves depth onto it once the credit pays the `B_draft`
  (per-session `session_alpha_mtp`/`session_mtp_drafts`; the
  `mtp_chain_e2e` tests pin a `d_mtp ≥ 1` pick and a `d = 0` hold).
  An unmeasured source can never win the argmax (its neutral prior's
  E credit loses to the `B_draft` cost), so a session's first verify
  iteration bootstraps the measurement at the governor's cap — the
  row's kill criterion ("kill neural MTP if <0.4B-incremental
  assumption fails") presumes the measurement ran. The row's exit
  gates hold at the decision layer: the `mtp_draft` bench pins
  merge+walk p99 ≈27 µs (gate <50 µs) and the e2e streams stay
  token-exact against sequential decode with MTP drafts armed.
- The row's **device half — the §7.2 source-2 chain's `CB_B` tail
  dispatch** lands end-to-end: the static `CB_B` tail now carries the
  chain's numeric passes ("`rmsnorm → mtp_block → shared lm_head rows
  → sample`", §7.2 "run at the end of `CB_B` from the hidden state at
  the accepted position") — `k_max` × 5 §5.1-barriered dispatches per
  pass (`mtp_norm` with the MTP gains → `mtp_gemv` block transform →
  `mtp_fuse_add` residual fuse → `mtp_norm` with the shared final norm
  → `mtp_head_rows` into per-pass logits), pass 0 reading the
  decode-stack stream (the committed token's post-stack hidden) and
  pass `p` reading pass `p−1`'s fused output. Every dispatch is
  predicated by the Frame's new MTP window (offset 64 — the Frame
  grows one 16-byte line to 80 B): the picked `d_mtp` flows through
  the argument buffer and a pass whose baked ordinal ≥ depth
  early-exits (§5.1 "maximum-size grids with early-exit predication
  ... never by re-encoding"; the ICB is never re-encoded). The head
  pass runs the full row set — the §9 mask rows never enter the
  numeric chain — so the device passes bitwise-match the host
  reference's unmasked stages, and the decision layer's masked argmax
  consumes the rows (§5.6 `lm_head_rows` semantics). The daemon arms
  the seed iteration's tail at the decision's `d_mtp` mirror
  (`plan_mtp_depth`: the same pure pick computation, 0 on an
  `ExactCopy` pick and on walk-draft publications) and verifies every
  armed pass's fused hidden and head logits per iteration against the
  host oracle (`cpu_ref::mtp_tail_cpu`, bitwise the core chain's
  `rmsnorm`/`matvec` primitives; fail-open — any mismatch latches the
  loop off, the host chain supplies the drafts either way). The
  `mtp_tail` structure tests pin the command lists on every host, the
  macOS device tests dispatch the real kernels against the oracle at
  depth 2 with the depth predicate pinned, and the `mtp_tail` bench
  prices the per-iteration fail-open verify share (compare-walk p99
  <50 µs gate; the oracle recompute reported like the row-3 forward
  benches). The §9 masked-row device argmax and the row-list
  `lm_head_rows` filtering stay with the Days 21–23 grammar row's
  masked-head noun.
- The §7.4 **cost-aware node pruning** lands with it: "**prefer nodes
  whose parents were accepted often; drop leaf nodes whose expected
  expert-union contribution exceeds their expected accept value**" —
  a bounded per-path acceptance history (`NodeAcceptance`, one EMA
  per draft node's own token path, FIFO-evicted at 1024 entries —
  "nothing anonymous grows") feeds both rules: the builder's frontier
  expands the unexpanded node whose parent path holds the highest
  acceptance rate first (ties keep insertion order, so an unmeasured
  history behaves exactly like the plain index walk), and every
  draft candidate is admitted only if its parent path's rate prices
  the §7.1 marginal union `R·Δm` (§11 roofline-guarded) under the
  §11.1 raw iteration its acceptance saves (`leaf_admitted`; at the
  plan constants and ρ = 0 the boundary sits at α ≈ 0.27 — the
  neutral prior admits, a repeatedly rejected parent loses its
  leaves). Drops are counted per session (`session_pruned_nodes`).
- The §12 Days 21–23 row's remaining nouns — the **masked head**, the
  **fused sampler**, and the **forced tokens** — land end-to-end
  (the grammar DFA + the §9 mask cache were already in:
  `kestrel-grammar`'s token-level DFAs and the T1 gap thread's
  128-row LRU). The §6.5 Frame grows its sixth line for the head
  window (offset 80, 96 B), and the decode-stack `CB_B` now closes
  with the §5.6 head tail: final `RMSNorm` → the head pair —
  `lm_head_full` predicated off when the grammar arms the masked
  head, `lm_head_masked` computing logits only for the allowed-set
  rows with the §9 mask bit gating every weight-row read (a
  disallowed row never touches `W`, "kilobytes instead of ≈190 MB")
  → `sample_mask` (the fused bitmask AND, disallowed → −inf, coherent
  under both arms) → the `sample_argmax_part`/`sample_argmax_final`
  reduction to the §9 masked-row argmax (first strict maximum, the
  host's tie-break, ascending 256-token chunks). The daemon stages
  the active DFA state's mask row per iteration and arms the window;
  on device hosts the whole buffer verifies against the CPU oracles
  (`apply_mask_row_cpu` + `sample_argmax_cpu`) per iteration,
  fail-open. §7.2 source 3 lands with it: `next_token` returns a
  single-continuation state's token straight from the automaton
  (§9 "skips sampling entirely" — acceptance 1.0, §7.2.3), and
  `tree_build`'s forced pass grows the §7.3 window with
  `NodeSource::Forced` continuations when both draft sources have
  nothing to offer (the walk accepts them at 1.0 as bursts). The e2e
  tests pin the schema-valid stream through the real serving path
  (the row's "100 % tool-call schema validity" gate), the forced
  counter, and the forced-node bursts; the `head_sampler` bench pins
  the gap share (probe → fetch → scan p99 ≈0.4 µs, gate <50 µs; the
  full-vocab CPU apply is measured ungated as the fail-open
  reference — on device it is the wired sampler's ≈10 µs §9 job).
- The §12 Days 27–28 row's **flag slices 1–3** land end-to-end (the
  row's fourth noun — dispatch fusion toward ≤220 — is the next
  slice): **sparse-QSA eval** — the §5.5 dense-attention A/B flag
  (`dense_attention` in `ModelConfig`, R7) switches the QSA attention
  set through the real forward seam (dense gathers every committed
  page in page order; the default keeps the top-8 block select), the
  eval bench measures the gate quantities end-to-end (argmax
  agreement 0.958, min hidden cosine 0.991 at 4× the page cap; sparse
  decode 2.2× dense — the ≥3 % gain gate holds on the host), and the
  flag ships default-off (sparse stays default until device-trace
  quality sign-off); **turbo profile (Q3A64)** — the §3.1 launch
  profiles (`balanced`/`turbo`/`safe` with the plan's budgets) select
  the converter output at launch: the §4.1 flags bit2 rides the
  container (writer → parser → loader), the §4.5 frequency-ranked
  turbo pass keeps hot routed experts `Q4A64` (cold ones take the
  `Q3A64` demotion), and kestreld validates the resolved profile
  against the container flags with the turbo governor limits applied
  (the §3 table's ≤4.5 GB hot set); **`gdn_state=f16`** — the §8.3
  flag arms an f16 committed-state store (compute accumulates f32;
  the state each window commits and each snapshot captures round-trips
  through f16 halves), the §8.5 v3 restore block halves its GDN bytes
  when armed, resume continues bitwise, and the drift eval measures
  the loss over a 1024-step trace (argmax agreement 1.000, min hidden
  cosine 0.9995). The slice also fixes a latent `f16_to_f32`
  subnormal-decode bug (the exponent was off by one — subnormal halves
  decoded at half their value; dormant for the normal-range scale
  planes, fatal for decayed state elements).
- The §12 Days 27–28 row's **slice 4 — dispatch fusion** lands
  end-to-end: the §5.7 per-iteration inventory after the plan's
  prologue/epilogue fusion — `gdn_inproj` (the §5.2 norm fold + the five
  fused q,k,v,β,α projections + the §5.4 sigmoid squash, 9→1 per GDN
  layer), the §5.4 out-projection/residual bound to the fused
  `fd_reduce_oproj` primitive (2→1), the §5.1 maximum-grid
  `moe_gate_up_silu` over slot-major gate/up arenas (all `top_k` slots
  in one dispatch, 8→1 per layer), `moe_down_residual` (the §5.3
  "x_next = residual + Σ partials" fold, 2→1 per layer), the §5.3 router
  with the norm fold in its prologue (2→1 per layer), and the projected
  `qkv_rope_append` (the QSA q/k/v projections + norm ride the append
  prologue, 5→1 per QSA layer). The decode-stack inventory drops 948 →
  **308 dispatches/iteration** (−640, −67.5 %) on the default 30×GDN +
  10×QSA shape (the `dispatch_inventory` API + the `dispatch_fusion`
  bench pin it on every host), and the §5.1 gap model (2–4 µs/dispatch
  over the §11.1 ≈23.8 ms raw iteration) prices the drop at 5.4–10.8 % —
  the row's ≥3 % gain gate passes at the conservative bound; the fused
  kernels keep the oracle-exact numerics (same op order — the
  `row3_layer_stack`/`row3_hybrid_stack` device suites verify the fused
  path bitwise against the CPU oracle, fail-open). The fused inventory
  realizes the §5.7 per-layer tables exactly; the row's ≤220 target
  needs cross-block fusion beyond those tables (the plan-internal
  tension is documented in the PR body; the plan doc is untouched). The
  slice also removes the dead kernels the fusion obsoletes
  (`dense_gemv`/`sigmoid`/`residual_add`/`mtp_block`).

- The §12 Days 24–26 row lands end-to-end: **streaming prefill** — the
  §10.2 `Append{STREAM}` frames prefill whole ≥256-token micro-chunks
  while the tool streams (the committed counter shows the overlap; the
  <256 tail stays buffered — "only the unprocessed tail remains"),
  `FINAL` closes the append and `Generate` drains the tail first; the
  streamed session's stream is token-exact against a one-shot append
  (the micro-chunks align with the 64-token prefill windows, §10.1).
  **`.kpfx` v3 page-copy restore** — the file now carries the §8.5
  "header + GDN state + KV pages + n-gram index fragment": per-layer
  GDN slices, raw Q8A32 page contents, `kv_len`/`pos`, the post-stack
  hidden and the session's n-gram fragment; `Restore` + `OpenSession`
  adopts the persisted pages through the new
  `ForwardState::try_resume` (fallible, validated geometry — a foreign
  file errors instead of panicking) with **no forward replay** (the
  `snapshot_restore` bench: adopt p99 ≈31 µs vs the v2 chain-replay
  path's ≈818 µs; the <2 ms gate's absolute number is the 64 MiB GDN
  blit on Apple hardware). v1/v2 files keep the chain-replay restore.
  **T2 turn checkpoints + rewind** — every completed generate round
  ends a turn and lands a checkpoint in the §8.4 per-session ring of
  6; `Rewind{to_pos}` restores the nearest checkpoint ≤ `to_pos`
  (state resume, no replay) and re-prefills only the gap "≤ one turn"
  (DFA cursor re-stepped over the gap, n-gram index rebuilt over the
  retained chain); the pre-checkpoint fallback stays the full chain
  replay. `PinPrefix` chains parents (§8.2 "T1 … chained on T0") and
  honors `blob_off`/`n` (pins the blob-carried prefix through a real
  prefill, `PrefixPinned.prefill_ms` measured, re-pins reuse the
  stored snapshot without re-prefilling). **15-minute checkpoints** —
  the §8.5 low-QoS periodic writer: the serve loop's scheduler (a
  100 ms read-timeout tick, so an idle daemon reaches it) enqueues
  every changed session's v3 checkpoint to the T5 thread at the
  configured interval (plan default 900 s, `checkpoint_interval_secs`
  in the daemon config; 0 disables); the e2e pins crash-resume
  (restore → adopt → token-exact continuation <10 s) from the
  periodic file alone.

- The §12 Days 29–30 row's **benchmark nouns** land end-to-end: the
  §12 protocol ("three corpora (8k-prefix JSON turns, 64k retrieval,
  free prose); report tok/s, warm/cold TTFT, RSS curve, swapouts,
  J/token, acceptance by source, observed ρ and m(W)") runs through
  the **real serving path** — `kestreld::final_bench::run_protocol`
  drives the SDK client over the UDS frames + SHM rings per corpus
  (cold one-shot prefill + first token + decode rounds; a streamed
  session whose §10.2 overlap the committed counter shows), with RSS
  sampled into the soak gate over the whole run, acceptance-by-source
  and the observed ρ/m(W) collected from the daemon's per-session
  state (`session_routing_trace` → `measure_trace`) and per-session
  counters. The head-to-head legs are real spawned processes
  (`kestrel_bench::final_bench::run_baseline`, `/bin/sh -c` with
  `KESTREL_H2H_PROMPTS` + the JSON-lines contract) for the row's
  named baselines — **oMLX (DFlash2 + prompt-copy enabled)** and
  **baseRT** — and the ≥1.25× gate (`evaluate_gate`, 0-swapouts
  clause on both legs) consumes the oMLX leg's retrieval sample; a
  leg whose binary is absent reports `Unavailable` and the row's
  alternative exit gate applies: the **written per-block gap
  analysis** (`write_gap_analysis` — measured quantities + the §11
  roofline budget recomputed from the `TrafficModel` constants, the
  §5.7 per-block dispatch budget, a computed verdict; the raw-decode
  anchor reproduces the plan's ≈42 tok/s from the constants).
  `powermetrics` tokens/J is the real sampler on macOS (spawn +
  block parse; `PowerError::Unavailable` elsewhere, never a
  synthesized J/token). The baseline runs themselves, the
  plan-geometry comparison, and the **final 10 h soak** stay
  operational runs on the target Mac mini (the example's defaults are
  the plan's 8k/64k sizes, env-knobbed like the soak's); the harness
  makes them mechanical, and its own measurement share is pinned
  under the decode rounds (§1 Axiom 4) by the `final_bench` bench.

| Crate | Contents | Status |
|---|---|---|
| `kestrel-shm` | POSIX SHM (one 28 MiB mapping, 6 regions), SPSC rings, 128-byte UDS frames + handshake, `SCM_RIGHTS` fd passing, n-gram/tier-1 indexes | Implemented |
| `kestrel-grammar` | Byte-level DFA + token-level DFA/mask rows (single-continuation `forced_token`/`mask_choice`), literal + regex-subset compilers, the §9 128-row mask-row LRU | Implemented |
| `kestrel-tokenizer` | Lexical tokenizer + BPE (`vocab.json`/`merges.txt` loader, u32 ids) | Implemented |
| `kestrel-core` | `ModelConfig`, full hybrid forward (chunked GDN prefill §10.1, sparse QSA attention §5.5, top-k MoE with routing traces), cost-aware controller inputs (expert-major `route_select_sort` §5.3, trace ρ measurement, D12 `W_max` decision), the §12 Days 9–12 recorded-trace artifact + α-proxy (`trace::RecordedTrace` `.ktrc` record/read + `trace::NgramTable` §7.2 replay, `measure_alpha_proxy`/`measure_recorded_trace`: per-span-kind α EMAs, mean accepted depth, §7.2.1 unique-4-gram copy rate, the ρ+α+D12 report), GDN delta-rule CPU reference, paged KV (Q8A32, CoW fork), snapshot capture/resume (`ForwardCapture`), `.kpfx` v3 persistence (page-copy restore block + the §8.5 n-gram index fragment), dense+sparse rollback, the §7.3 draft-tree + §7.5 tree-verify walk (token-exact vs sequential decode), the §7.3 linear exact-copy chain builder + §7.4 per-source α EMA (`SourceAlpha`), the §7.4 cost-aware window controller (`pick_window`: the `(mode, W_cap, d_mtp)` gain argmax over the `Tree W≤8`/`ExactCopy W=16` ICB variants, §7.1 union model + §11.2 E + §11 roofline guard, §0.3/§11 constants as `TrafficModel`), the §7.2 source-2 MTP chain (`ModelWeights.mtp` head + `MtpStepper`/`mtp_chain`: the sequential `d ∈ {0..3}` passes through the shared masked `lm_head`), the §7.3 node source tags + `attach_chain` (shared-prefix dedupe), the §7.4 cost-aware node pruning (`NodeAcceptance` per-path acceptance history + `leaf_admitted` marginal-union leaf admission, the frontier preference) | Implemented |
| `kestrel-sdk` | Client API (open/append/generate/grammar/pin/fork/rewind/checkpoint) + C ABI | Implemented |
| `kestrel-metal` | Real objc2-Metal backend: embedded shaders (§5.7 `embed`, §5.4 `gdn_recurrence`, §5.5 `qkv_rope_append`/`qsa_block_select`/`qsa_select_pages`/`flash_decode_sparse`/`fd_reduce_oproj`, §5.3 `route_select_sort` + expert compute, plane-split T8×256 `gemv_q4a64`), no-copy `.q4m4` section buffers + residency set (`load_q4m4`), ICBs executed via `executeCommandsInBuffer`, the §6 two-CB lifecycle with the decode-stack graph (`graph`: static ICB segments barriered at §5.1 dependencies, argument-buffer Frame windows incl. the QSA window at offset 48 and the §7.2 n-gram window at offset 56, `MTLSharedEvent` wait/signal) covering the full **hybrid** layer stack + §5.6 head + the §7.2 n-gram tail (`ngram_insert`/`ngram_draft`) + the §7.2 source-2 MTP tail (`mtp_norm`/`mtp_gemv`/`mtp_fuse_add`/`mtp_head_rows`, per-pass predicated by the Frame's MTP window at offset 64), the §5.6/§9 head tail (`lm_head_full`/`lm_head_masked` predicated by the Frame's head window at offset 80, `sample_mask`, `sample_argmax_part`/`sample_argmax_final` — the Days 21–23 masked head + fused sampler), the Days 27–28 fused per-layer kernels (`gdn_inproj`, the slot-fused `moe_gate_up_silu` over gate/up arenas, `moe_down_residual`, the projected `qkv_rope_append`, the norm-folded `router_logits`), CPU references incl. the layer-0, GDN-stack and hybrid-stack forward mirrors, the §9 row-mask/argmax oracles (`apply_mask_row_cpu`, `sample_argmax_cpu`), the n-gram oracle (`ngram_insert_cpu`/`ngram_bulk_insert_cpu`/`ngram_draft_cpu`, §7.2 semantics, 2/3/4-gram keys, token-verified matches), the §7.2.1 `exact_copy_cpu` long-span matcher, the §7.2 source-2 `mtp_tail_cpu` oracle (bitwise the core chain's unmasked stages) + the `mtp_tail_commands` builder + `verify_mtp_tail`, the §6.3 `engram_fuse` CB_B prologue (staged rows bitwise the oracle) | Implemented |
| `kestrel-convert` | `.q4m4` container, Q4A64/Q4A32/Q8A32/Q3A64/Q6A256 quantizers (§4.2 plane nibble order), f64-bit-exact dequant, SafeTensors load/save, precision solver, `mmap` no-copy loader (`loader::Q4m4Mapping`) with §4.3 Engram-tier mechanics: `F_RDADVISE`/`MADV_WILLNEED` row prefetch, per-row Q6A256 dequant, `mincore` sampling + `MADV_DONTNEED` hot-set eviction | Implemented (ONNX/TensorFlow → `UnsupportedFormat`) |
| `kestreld` | Serving daemon: control-socket dispatch, T1/T4/T5 worker threads (T4 polls the §3.1 governor every 5 s), real hybrid forward generation, §6 two-CB decode loop per committed token driving the full hybrid decode stack (GDN + §5.5 QSA blocks) + head + the §6.3 `engram_fuse` prologue + the §7.2 n-gram tail inside the static ICBs (macOS; fail-open to CPU elsewhere or on any GPU failure), §6.2 Engram gather into the `engram_stage` region, per-session §7.2 n-gram index (prefill bulk insert, per-commit insert, standard-mode draft query) with the device mirror verified bitwise against the host oracle, §3.1 pressure/thermal governor with context admission and checkpoint-ring trim, §7.3/§7.5 tree-verify bursts per iteration (E2aSlot `accepted_depth`), the §7.2.1 ExactCopy trigger (α-gated, Tier 0/1-span matches) with W=16 linear-chain bursts across consecutive slots, the §7.4 controller pick per verify iteration (`pick_window` over the governor's §3.1 caps + the per-source session α EMAs; the picked `W_cap` binds the tree window and the picked mode arms the chain; per-session `session_window_picks`/`session_last_window_pick`), the §7.2 source-2 MTP chain per iteration (`mtp_draft_chain`: the picked `d_mtp` sequential passes from the accepted position's hidden, masked head rows under a grammar, DFA-stepped per draft; the bootstrap measurement chain at the governor's cap on a session's first verify iteration; per-session `session_alpha_mtp`/`session_mtp_drafts`), the §7.2 source-2 `CB_B` tail on device hosts (the seed iteration's static tail armed at the decision's `d_mtp` mirror via the Frame's MTP window; every armed pass's fused hidden and head logits verified per iteration against the `mtp_tail_cpu` oracle, fail-open), the §7.4 cost-aware node pruning in `tree_build` (per-path acceptance history, frontier preference, `leaf_admitted` leaf admission; per-session `session_pruned_nodes`), the Days 21–23 seam: the §9 forced-token fast path (`next_token` returns a single-continuation state's token without sampling, §7.2 source 3; per-session `session_forced_picks`) + the §7.3 forced pass in `tree_build` (`NodeSource::Forced` continuations grow the window when both draft sources are empty) + the masked head (the active DFA state's mask row staged per iteration into the Frame's head window; the head pair + fused sampler verified per iteration against the §9 oracles, fail-open), the §12 Days 29–30 final-bench runner (`final_bench::run_protocol`: the §12 protocol's three corpora through the real serving path — cold prefill + first token + decode rounds, the §10.2 streamed session whose overlap the committed counter shows — with per-corpus tok/s/TTFT/RSS quantities, the soak gate over the whole run, and `collect_observability`: the acceptance-by-source counters + the observed ρ/m(W) from `session_routing_trace` → `measure_trace`) | Implemented |
| `kestrel-bench` | Timing helpers + harnesses (GEMV GB/s CPU + real-Metal GPU GB/s, GDN tok/s, tokenizer, rollback, RSS, TTFT), the §12 Days 13–16 soak sampler + gate (`soak::SoakRecorder`: live `VmRSS`/`VmSwap` sampling, the 0-swapouts / RSS ≤ 28 GiB evaluation, the run report), the §12 Days 29–30 final-bench pure half (`final_bench`: the protocol's deterministic corpora + report types, the ≥1.25× head-to-head gate (`evaluate_gate`, the 0-swapouts clause), the spawned-baseline contract (`run_baseline`: `/bin/sh -c` + `KESTREL_H2H_PROMPTS` + JSON-lines parsing), the real `powermetrics` tokens/J sampler (macOS spawn + block parse, `Unavailable` elsewhere), the §5.7/§11 per-block gap analysis writer | Implemented |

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
cargo run -p kestrel-core --example row3_alpha_proxy    # Days 9–12: .ktrc record/read → ρ + α-proxy → the D12 decision
cargo run -p kestreld --example daemon_forward          # Days 9–12 slice 1: daemon ↔ real forward
cargo run -p kestreld --example two_cb_loop             # Days 9–12 remaining slice: §6 hybrid decode stack (GDN + QSA layers + head) per token
cargo run -p kestreld --example engram_tier             # Days 13–16: F_RDADVISE gather → engram_stage region → governor
cargo run -p kestreld --example ngram_draft             # Days 17–20 slice 1: §7.2 n-gram index → bulk/commit inserts → standard-mode draft
cargo run -p kestreld --example tree_verify            # Days 17–20 slice 2: §7.3 tree build → §7.5 walk → burst commits
cargo run -p kestreld --example exact_copy             # Days 17–20 slice 3: §7.2.1 trigger → §7.3 W=16 chain → multi-slot bursts
cargo run -p kestreld --example window_pick            # Days 17–20 slice 4: §7.4 pick table → the live controller steering the window
cargo run -p kestreld --example mtp_draft              # Days 17–20 slice 5: §7.2 source-2 MTP chain → the pick's d_mtp + the §7.4 prune
cargo run -p kestreld --example mtp_tail               # Days 17–20 device half: §7.2 source-2 CB_B tail → per-pass dispatch shape + the oracle↔chain contract
cargo run -p kestreld --example masked_head        # Days 21–23: §5.6 head tail dispatch shapes → the §9 forced fast path → the schema-valid stream
cargo run -p kestreld --example persistence        # Days 24–26: §10.2 streaming prefill → §8.4 turn rewind → §8.5 page-copy restore + periodic checkpoint
cargo run -p kestrel-core --example qsa_eval        # Days 27–28 slice 1: §5.5 dense A/B flag → the eval quantities + ≥3% gain
cargo run -p kestrel-convert --example turbo_profile # Days 27–28 slice 2: §3.1 profiles → §4.5 ranked turbo → bit2 container
cargo run -p kestrel-core --example gdn_f16_drift   # Days 27–28 slice 3: §8.3 f16 state store → the drift quantities
cargo run -p kestreld --example dispatch_fusion    # Days 27–28 slice 4: the fused dispatch inventory → the §5.1 gap-model ≥3 % gate
cargo run -p kestreld --example final_bench        # Days 29–30: the §12 protocol corpora → the quantity set → the ≥1.25× gate / the written gap analysis
KESTREL_SOAK_SECS=30 cargo run -p kestreld --example soak  # Days 13–16: the soak harness → the §12 0-swapouts / RSS ≤ 28 GiB gate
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
