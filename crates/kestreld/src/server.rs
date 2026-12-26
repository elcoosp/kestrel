//! kestreld server: control-socket listener, frame dispatch (§2.5/§10.2),
//! worker threads (§1: T1 gap/mask, T4 heartbeat, T5 persistence) and a
//! generation loop driving the real hybrid forward
//! (`kestrel_core::forward`: chunked GDN prefill §10.1, sparse QSA
//! attention §5.5, top-k `MoE` with per-layer routing traces, `lm_head`
//! logits with grammar masking §9). T0 (submission) is the serve loop
//! and T3 (executor) the inline generation steps; on GPU hosts the
//! generation loop additionally drives the §6 two-command-buffer
//! iteration lifecycle (`kestrel_metal::two_cb` + `kestrel_metal::graph`):
//! static ICBs + argument buffers + `MTLSharedEvent`, with `CB_A` the
//! model graph's decode-stack prologue — the §5.7 `embed` of the
//! committed token staged into the §6 GPU tokens buffer, then the
//! **full layer blocks** (§5.4 GDN attention chain: `RMSNorm` → fused
//! in-projections → sigmoid β/α → `gdn_recurrence` → out-projection →
//! residual; §5.3 expert-major block: `route_select_sort`, the gathered
//! `moe_gate_up_silu`, the weighted `moe_down`, the residual add) of
//! layers 0..1 chained through the shared residual stream (§5.1
//! barriers via ICB segments, the plan's R5 fallback) — and `CB_B` the
//! remaining full layer blocks (layers 2..N) plus the §5.6 head (final
//! `RMSNorm` + `lm_head` into the logits buffer), behind the
//! `encodeWaitForEvent(E)` the submit encodes. Every GPU stage's output
//! is verified against the CPU oracle
//! (`kestrel_metal::cpu_ref::decode_stack_cpu`, bitwise the real
//! forward — pinned by the `row3_layer_stack` tests) per iteration
//! (fail-open), and the per-layer unique-expert counts (layer 0's into
//! the EMA) feed the session's §7.4 `m_est`. The loop requires an
//! all-GDN geometry: the remaining slice of the Days 9–12 row is the
//! QSA blocks (§5.5 kernels) inside the same stack; the committed
//! tokens stay CPU-forward-exact either way.

use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use kestrel_convert::Profile;
use kestrel_convert::loader::Q4m4Mapping;
use kestrel_metal::cpu_ref::{
    ExactCopyMatch, NGRAM_SLOTS, StackEngram, exact_copy_cpu, ngram_bulk_insert_cpu,
    ngram_draft_cpu, ngram_insert_cpu,
};
#[cfg(target_os = "macos")]
use kestrel_metal::cpu_ref::{NGRAM_DRAFT_TOKENS, ngram_chain_entries_cpu, ngram_hash_cpu};

use crate::engram::{self, EngramSource};
use crate::governor::{Governor, GovernorLimits, PressureLevel, SharedGovernor};

use kestrel_core::{
    Decision, DraftTree, EXACT_COPY_W, ForwardCapture, ForwardState, LoadedSnapshot, ModelConfig,
    ModelWeights, MtpStepper, NodeAcceptance, NodeSource, PageId, PruneInputs, RestoreCapture,
    RoutingEvent, RoutingTraceRecorder, Snapshot, SnapshotId, SourceAlpha, TREE_W_MAX, Tier,
    TrafficModel, TreeVerifier, WindowInputs, WindowMode, WindowPick, exact_copy_chain,
    leaf_admitted, load_snapshot, pick_window, save_snapshot, save_snapshot_v3, snapshot_key,
};
use kestrel_grammar::{MaskCache, TokenDfa};
use kestrel_metal::EventSignal;
#[cfg(target_os = "macos")]
use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams, TwoCbLoop};
#[cfg(target_os = "macos")]
use kestrel_metal::{GpuBuffer, MetalError, MetalRuntime, graph};
use kestrel_shm::protocol::{
    APPEND_FINAL, APPEND_STREAM, Append, Checkpoint, DropSnapshot, Error as ErrorFrame, Fork,
    Generate, Hello, HelloAck, KIND_APPEND, KIND_CANCEL, KIND_CHECKPOINT, KIND_DROP_SNAPSHOT,
    KIND_ERROR, KIND_FORK, KIND_GENERATE, KIND_HELLO, KIND_OPEN_SESSION, KIND_PIN_PREFIX,
    KIND_RESTORE, KIND_REWIND, KIND_SHUTDOWN, KIND_STATS, OpenSession, PinPrefix, PrefixPinned,
    Restore, Rewind, Stats,
};
use kestrel_shm::ring::{E2aSlot, RingHeader, SpscRing};
use kestrel_shm::transport::{
    BLOB_BYTES, CACHE_LINE, PROTO_HELLO, ShmRegion, ShmSet, create_and_unlink_named_with_fd,
    detect_page_size, send_fd,
};

/// Daemon config file (JSON): model config + socket/checkpoint locations.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DaemonConfigFile {
    /// Path to the model's `config.json` (merged over spec defaults).
    pub model_config: Option<String>,
    /// Path to the `.q4m4` weight file: validated at startup through the
    /// §4.1 container loader (`Q4m4Mapping::open`), optionally pinned to
    /// `expected_hash_hex` via the container's config-compat hash.
    pub model: Option<String>,
    /// Control socket path (default `~/.kestrel/run/ctl.sock`).
    pub ctl_sock: Option<String>,
    /// Directory for `.kpfx` checkpoints.
    pub checkpoint_dir: Option<String>,
    /// Expected model config hash (hex, 64 chars); enforced on Hello.
    pub expected_hash_hex: Option<String>,
    /// §8.5 periodic session-checkpoint interval in seconds (the plan's
    /// 15-minute low-QoS checkpoint). Defaults to 900; `0` disables the
    /// periodic writer (explicit `Checkpoint` frames still work).
    pub checkpoint_interval_secs: Option<u64>,
    /// §3.1 launch profile ("balanced" | "turbo" | "safe") — the
    /// converter output the daemon serves. Validated against the
    /// loaded container's §4.1 flags word (turbo requires bit2, the
    /// others reject it) and applied to the governor's hot-set limits.
    pub profile: Option<String>,
}

impl DaemonConfigFile {
    /// The configured profile name, if any.
    #[must_use]
    pub fn profile_name(&self) -> Option<&str> {
        self.profile.as_deref()
    }

    /// Load from a JSON file.
    ///
    /// # Errors
    /// I/O or JSON parse errors.
    pub fn load(path: &std::path::Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        serde_json::from_str(&text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Decode `expected_hash_hex` into 32 bytes, if set and well-formed.
    #[must_use]
    pub fn expected_hash(&self) -> Option<[u8; 32]> {
        let hex = self.expected_hash_hex.as_ref()?;
        if hex.len() != 64 {
            return None;
        }
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).ok()?;
        }
        Some(out)
    }
}

/// Resolve the §3.1 launch profile (`--profile` CLI override, else the
/// config file's `profile` field, else the balanced default) and
/// validate it against the loaded container's §4.1 flags word: the
/// turbo profile requires a bit2 turbo container, and the balanced/safe
/// profiles reject one — the profile names the converter output the
/// daemon serves (§3.1 "converter output, selectable at launch").
///
/// # Errors
/// [`String`] when the configured name is not a §3.1 preset or the
/// flags word disagrees with the resolved profile.
pub fn resolve_launch_profile(
    file: &DaemonConfigFile,
    cli_override: Option<&str>,
    container_flags: u32,
) -> Result<Profile, String> {
    let name = cli_override.or(file.profile_name());
    let profile = match name {
        Some(n) => Profile::for_name(n)
            .ok_or_else(|| format!("error: unknown launch profile {n:?} (balanced|turbo|safe)"))?,
        None => Profile::Balanced,
    };
    let turbo_container = container_flags & Profile::Turbo.container_flags() != 0;
    if profile.is_turbo() && !turbo_container {
        return Err(
            "error: launch profile turbo requires a turbo `.q4m4` container (§4.1 flags bit2)"
                .to_string(),
        );
    }
    if !profile.is_turbo() && turbo_container {
        return Err(
            "error: turbo container served under a non-turbo launch profile; set profile = \"turbo\""
                .to_string(),
        );
    }
    Ok(profile)
}

/// Pre-step GPU staging inputs (§6.2): every GDN layer's committed
/// state plus every QSA layer's committed KV view, captured before a
/// decode token commits and consumed by the two-CB iteration.
type PreStepInputs = (Vec<Vec<f32>>, kestrel_metal::cpu_ref::DecodeKv);

/// What one §7.3 tree build produced: the draft tree, the per-node
/// grammar mask rows the §7.5 walk decides under, and the deep draft
/// probes taken (counted separately from the commit-time queries).
type BuiltDraftTree = (DraftTree, Vec<Option<Vec<u64>>>, u64);

/// One §7.3/§7.5 tree-verify iteration's outcome: the §2.2 burst to
/// publish in one `E2aSlot` and what the loop carries into the next
/// iteration.
struct TreeIteration {
    /// The burst tokens (first-iteration seed if unreported, accepted
    /// path, correction — or the accepted prefix alone on exhaustion).
    burst: Vec<u32>,
    /// Position of the burst's first token.
    pos: u32,
    /// DFA state after the burst's last forwarded node.
    dfa_state: u32,
    /// The next iteration's seed (the correction); `None` when the
    /// round is over.
    next_seed: Option<u32>,
    /// The burst carries the round's finish terminator.
    finish: bool,
}

/// The §7.5 walk's result: the accepted draft path, the correcting
/// argmax (`None` on §9 grammar exhaustion), and the DFA state after
/// the last forwarded node.
/// The n-gram frontier expansion's fixed per-iteration context (the
/// root's DFA state and commit-time draft, the window cap, and the
/// §7.4 prune inputs).
struct FrontierContext<'a> {
    root_dfa: u32,
    root_draft: &'a [u32],
    cap: usize,
    prune_inputs: &'a PruneInputs,
}

struct WalkResult {
    accepted: Vec<u32>,
    /// The accepted path's node indices (the §7.4 per-source α
    /// attribution and acceptance history read the tree with them).
    accepted_nodes: Vec<usize>,
    correction: Option<u32>,
    dfa_state: u32,
    dead_end: bool,
}

/// The §7.4 controller's picked `ExactCopy` variant, resolved to a
/// call: the probed §7.2.1 match (unique token-verified 4-gram inside
/// a bulk-inserted Tier 0/1 span, with its verbatim continuations) and
/// the picked chain window (the §3.1 thermal de-rate bound in).
struct PickedChain {
    matched: ExactCopyMatch,
    window: usize,
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Seed for the deterministic synthetic `ModelWeights::for_config`
/// parameterization the daemon serves (no trained weights ship in the
/// repo; the same seed reproduces the same weights across restarts, so
/// `.kpfx` replay stays exact).
pub const DEFAULT_WEIGHTS_SEED: u64 = 0x6b_65_73_74_72_65_6c;

/// §10.2: STREAM appends prefill in ≥256-token micro-chunks while the
/// tool streams its output ("the GPU is idle while the tool runs"); the
/// <256-token tail stays buffered until `FINAL` (or the next
/// `Generate`) drains it through the real prefill.
const STREAM_MICRO_CHUNK_TOKENS: usize = 256;
/// §8.4: "one T2 checkpoint at every turn end (ring of 6)" — the
/// in-memory per-session turn-checkpoint ring capacity.
const TURN_CHECKPOINT_RING: usize = 6;
/// §8.5: the 15-minute session checkpoint written by the low-QoS T5
/// thread (the plan's default interval; launch- and test-configurable).
const CHECKPOINT_INTERVAL_DEFAULT: Duration = Duration::from_secs(900);
/// Serve-loop wake cadence for the §8.5 periodic scheduler: the read
/// timeout that lets an idle daemon (no client frames in flight) reach
/// a scheduler tick. Matches the T4 heartbeat's 100 ms cadence.
const SERVE_TICK: Duration = Duration::from_millis(100);

/// One client session: token history, the real hybrid forward state
/// (GDN layers + paged Q8 KV + routing traces), grammar cursor, RNG,
/// the §7.2 n-gram draft index over the history, and the §7.4 `m_est`
/// EMA the two-CB loop's unique-expert counts feed.
#[derive(Debug)]
struct Session {
    tokens: Vec<u32>,
    fs: ForwardState,
    /// Per-layer `MoE` routing traces (§12 Days 4–8), one event per
    /// (layer, committed token); the Days 9–12 ρ measurement input.
    trace: RoutingTraceRecorder,
    dfa_state: u32,
    grammar_id: u32,
    /// Post-stack hidden of the last committed token (the `lm_head`
    /// input for the next step).
    last_hidden: Vec<f32>,
    /// §7.2 n-gram index over `tokens` — one host table per session
    /// ([`NGRAM_SLOTS`] × 8 B; zero-init pages stay untouched until
    /// insertions reach them): the CPU-fallback draft index and the
    /// device table's oracle. Every position ≥ 2 is indexed (3-gram and
    /// 2-gram keys → the position, `cpu_ref::ngram_insert_cpu`).
    ngram_table: Vec<u64>,
    /// The latest standard-mode draft (§7.2: last-3, fallback last-2,
    /// ≤ [`NGRAM_DRAFT_TOKENS`] continuation tokens), taken after every
    /// commit; on a device host the two-CB iteration verifies the GPU
    /// draft against this host oracle (fail-open).
    last_draft: Vec<u32>,
    /// Commits whose draft was taken (one per generate iteration).
    draft_queries: u64,
    /// §7.3 tree-build draft probes beyond the root query (one per
    /// drafted node expanded past the root — the per-node continuations
    /// the walk may descend into).
    tree_queries: u64,
    /// §2.2 `accepted_depth` of the most recent verify burst (0 when
    /// the last iteration accepted no draft).
    last_accepted_depth: u8,
    /// Deepest §7.5 acceptance the session has verified (the burst
    /// evidence across the whole session).
    max_accepted_depth: u8,
    /// The n-gram mirror epoch this session was (re)built with: the
    /// device mirror re-seeds whenever the epoch, session id or staged
    /// history length drifts (rewind/restore/re-open replace the table
    /// contents behind a stable session id).
    ngram_epoch: u64,
    /// §7.4 `m_est`: EMA of the observed unique-expert counts `U` the
    /// GPU `route_select_sort` reports per two-CB iteration.
    m_est: f32,
    /// Committed two-CB iterations whose `U` landed in `m_est`.
    gpu_iterations: u64,
    /// The §7.2 (a) bulk-inserted spans (start, end) — the appended Tier
    /// 0/1 content (repo files, tool schemas) the prefill path indexed.
    /// The §7.2.1 exact-copy trigger requires the unique 4-gram match to
    /// lie inside one of these ("inside an active Tier 1 file").
    tier_spans: Vec<(usize, usize)>,
    /// §7.4 α EMA for the n-gram draft source (the §7.2.1 exact-copy
    /// trigger's arm gate, `α_ngram > 0.85`), updated per verify
    /// iteration from the walk's accepted/offered draft nodes.
    alpha_ngram: SourceAlpha,
    /// §7.2.1 exact-copy iterations the trigger fired for (the chain was
    /// built and walked instead of the hybrid tree).
    exact_copy_queries: u64,
    /// §7.4 window picks the verify iterations ran under (one per
    /// `(mode, W_cap, d_mtp)` decision).
    window_picks: u64,
    /// The most recent §7.4 window pick.
    last_pick: Option<WindowPick>,
    /// §7.4 α EMA for the §7.2 source-2 MTP chain (the pick's `d_mtp`
    /// credit), updated per verify iteration from the MTP-tagged
    /// nodes' accepted/offered outcomes.
    alpha_mtp: SourceAlpha,
    /// Verify iterations that offered the MTP source draft nodes (its
    /// α EMA's observation count — zero until the bootstrap chain
    /// measured it).
    mtp_observations: u64,
    /// MTP chain drafts taken (§7.2 "sequential fallback: runs
    /// `d ∈ {0..3}` passes") — the chains `tree_build` merged.
    mtp_drafts: u64,
    /// §7.4 cost-aware node pruning: per-path acceptance history ("prefer
    /// nodes whose parents were accepted often") the builder's frontier
    /// preference and leaf admissions read.
    accept_history: NodeAcceptance,
    /// §7.4 cost-aware node pruning: draft candidates the leaf admission
    /// dropped ("drop leaf nodes whose expected expert-union
    /// contribution exceeds their expected accept value").
    pruned_nodes: u64,
    /// Days 21–23 forced tokens (§7.2 source 3, §9): decisions taken
    /// without sampling because the DFA state left exactly one legal
    /// continuation — the §9 fast-path seed picks (`next_token`) plus
    /// the §7.3 forced tree nodes the builder merged.
    forced_picks: u64,
    /// §10.2 streaming prefill: whether a STREAM append is open (no
    /// `FINAL` seen yet for it).
    stream_open: bool,
    /// §10.2: appended-but-unprefilled tail — the STREAM bytes below the
    /// ≥256-token micro-chunk floor, drained by `FINAL` or the next
    /// `Generate` ("only the unprocessed tail remains").
    pending: Vec<u32>,
    /// §8.4: one T2 checkpoint at every turn end (ring of 6) — newest
    /// first. Rewind adopts the nearest checkpoint ≤ `to_pos` from here
    /// (state resume, no forward replay) and re-prefills only the gap.
    turn_ckpts: VecDeque<TurnCheckpoint>,
}

/// One T2 turn checkpoint (§8.4): the committed forward state at a turn
/// boundary, the token position it covers, the grammar cursor and the
/// post-stack hidden — everything `Rewind` needs to adopt the state and
/// re-prefill only the gap.
#[derive(Clone, Debug)]
struct TurnCheckpoint {
    capture: ForwardCapture,
    tokens_len: u32,
    dfa_state: u32,
    last_hidden: Vec<f32>,
}

impl Session {
    fn new(config: &ModelConfig) -> Self {
        Self {
            tokens: Vec::new(),
            fs: ForwardState::new(config),
            trace: RoutingTraceRecorder::new(),
            dfa_state: 0,
            grammar_id: 0,
            last_hidden: vec![0.0; config.d_model],
            ngram_table: vec![0u64; NGRAM_SLOTS as usize],
            last_draft: Vec::new(),
            draft_queries: 0,
            tree_queries: 0,
            last_accepted_depth: 0,
            max_accepted_depth: 0,
            ngram_epoch: 0,
            m_est: 0.0,
            gpu_iterations: 0,
            tier_spans: Vec::new(),
            alpha_ngram: SourceAlpha::new(),
            exact_copy_queries: 0,
            window_picks: 0,
            last_pick: None,
            alpha_mtp: SourceAlpha::new(),
            mtp_observations: 0,
            mtp_drafts: 0,
            accept_history: NodeAcceptance::new(),
            pruned_nodes: 0,
            forced_picks: 0,
            stream_open: false,
            pending: Vec::new(),
            turn_ckpts: VecDeque::new(),
        }
    }

    fn last3(&self) -> [u32; 3] {
        let n = self.tokens.len();
        [
            if n > 2 { self.tokens[n - 3] } else { 0 },
            if n > 1 { self.tokens[n - 2] } else { 0 },
            if n > 0 { self.tokens[n - 1] } else { 0 },
        ]
    }

    /// §7.2 (a): bulk-insert the span `[start..end)` of the token
    /// history (the prefill path — appended Tier 0/1 repo files and
    /// tool schemas — and the restore/rewind re-prefill). The span is
    /// recorded as Tier 0/1 content: the §7.2.1 exact-copy trigger
    /// requires its unique 4-gram match to lie inside one of these
    /// spans.
    ///
    /// # Errors
    /// The oracle's insert error (bad geometry or a full table — the
    /// kernels drop the same insert, so host/GPU equivalence holds;
    /// the caller counts it in the daemon's `ngram_errors`).
    fn ngram_bulk_insert(&mut self, start: usize, end: usize) -> Result<(), String> {
        let end = end.min(self.tokens.len());
        if start < end {
            self.tier_spans.push((start, end));
        }
        ngram_bulk_insert_cpu(&mut self.ngram_table, &self.tokens, start, end)
    }

    /// §7.2 (b): insert the n-grams ending at the just-committed token
    /// (`pos = tokens.len() - 1`) and take the standard-mode draft
    /// (last-3, fallback last-2, ≤ 6 continuations).
    ///
    /// # Errors
    /// The oracle's insert error (counted by the caller — see
    /// [`Session::ngram_bulk_insert`]).
    fn ngram_commit(&mut self) -> Result<(), String> {
        let pos = self.tokens.len().saturating_sub(1);
        ngram_insert_cpu(&mut self.ngram_table, &self.tokens, pos)?;
        self.last_draft = ngram_draft_cpu(&self.ngram_table, &self.tokens, pos);
        self.draft_queries = self.draft_queries.saturating_add(1);
        Ok(())
    }
}

// Worker threads (§1): T1 gap (mask rows via LRU cache + §6.2 event
// signals), T4 heartbeat (§3.1 governor polls every 5 s), T5
// persistence. Each owns its channel receiver and exits when the sender
// is dropped or shutdown is set. (The §6.2 engram gather runs inline in
// the generation loop over `crate::engram::EngramSource` — see the
// module docs.)
enum GapRequest {
    /// Grammar mask row for a DFA state (§9 mask cache).
    Mask(Arc<TokenDfa>, u32, mpsc::Sender<Vec<u64>>),
    /// §6.2: the generation thread staged the iteration's args —
    /// signal the two-CB gating event `E` at `value` (macOS only; no
    /// shared event exists without a Metal device).
    #[cfg(target_os = "macos")]
    Signal(u64),
}

type PersistRequest = (
    String,
    Snapshot,
    Vec<u32>,
    // The v3 §8.5 page-copy restore block when the checkpoint carries
    // the live KV pages (`save_snapshot_v3`); `None` keeps the v2
    // chain-only layout.
    Option<RestoreCapture>,
    mpsc::Sender<Result<(), String>>,
);

struct DaemonThreads {
    gap_tx: Option<mpsc::Sender<GapRequest>>,
    persist_tx: Option<mpsc::Sender<PersistRequest>>,
    shutdown: Arc<AtomicBool>,
    heartbeat: Arc<AtomicU64>,
    joins: Vec<std::thread::JoinHandle<()>>,
}

impl DaemonThreads {
    fn spawn(event_signal: Option<EventSignal>, governor: Arc<SharedGovernor>) -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let heartbeat = Arc::new(AtomicU64::new(0));
        let (gap_tx, gap_rx) = mpsc::channel::<GapRequest>();
        let (persist_tx, persist_rx) = mpsc::channel::<PersistRequest>();
        let mut joins = Vec::new();
        {
            let stop = shutdown.clone();
            joins.push(
                std::thread::Builder::new()
                    .name("t1-gap".into())
                    .spawn(move || {
                        let _ = &event_signal; // off macOS no E exists
                        let mut cache = MaskCache::default();
                        while !stop.load(Ordering::Relaxed) {
                            match gap_rx.recv() {
                                Ok(GapRequest::Mask(dfa, state, reply)) => {
                                    let row = cache.row_for(&dfa, state as usize).to_vec();
                                    let _ = reply.send(row);
                                }
                                #[cfg(target_os = "macos")]
                                Ok(GapRequest::Signal(value)) => {
                                    // §6.2: after staging, the gap thread
                                    // signals E; `CB_B`'s encodeWaitForEvent
                                    // unblocks.
                                    if let Some(sig) = &event_signal {
                                        sig.signal(value);
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                    })
                    .expect("t1 thread"),
            );
        }
        {
            let stop = shutdown.clone();
            joins.push(
                std::thread::Builder::new()
                    .name("t5-persist".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            match persist_rx.recv() {
                                Ok((path, snap, tokens, restore, reply)) => {
                                    // The T5 thread is the §8.5 low-QoS
                                    // writer: one sequential file write
                                    // per request, v3 page-copy layout
                                    // when the daemon staged the pages.
                                    let res = match &restore {
                                        Some(rc) => save_snapshot_v3(
                                            std::path::Path::new(&path),
                                            &snap,
                                            &tokens,
                                            rc,
                                        ),
                                        None => save_snapshot(
                                            std::path::Path::new(&path),
                                            &snap,
                                            &tokens,
                                        ),
                                    }
                                    .map_err(|e| e.to_string());
                                    let _ = reply.send(res);
                                }
                                Err(_) => break,
                            }
                        }
                    })
                    .expect("t5 thread"),
            );
        }
        {
            let stop = shutdown.clone();
            let hb = heartbeat.clone();
            joins.push(
                std::thread::Builder::new()
                    .name("t4-heartbeat".into())
                    .spawn(move || {
                        // §3.1: poll the thermal/pressure state every 5 s
                        // (50 × 100 ms ticks). The serve loop applies the
                        // resulting actions at frame boundaries.
                        let mut ticks = 0u32;
                        while !stop.load(Ordering::Relaxed) {
                            hb.fetch_add(1, Ordering::Relaxed);
                            ticks += 1;
                            if ticks.is_multiple_of(50)
                                && let Ok(mut gov) = governor.lock()
                            {
                                gov.poll();
                            }
                            std::thread::sleep(Duration::from_millis(100));
                        }
                    })
                    .expect("t4 thread"),
            );
        }
        Self {
            gap_tx: Some(gap_tx),
            persist_tx: Some(persist_tx),
            shutdown,
            heartbeat,
            joins,
        }
    }

    fn gap_mask(&self, dfa: &Arc<TokenDfa>, state: u32) -> Option<Vec<u64>> {
        let tx = self.gap_tx.as_ref()?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send(GapRequest::Mask(dfa.clone(), state, reply_tx))
            .ok()?;
        reply_rx.recv().ok()
    }

    /// §6.2: route the event signal through the T1 gap thread so the
    /// CPU never signals the GPU from the token loop directly.
    #[cfg(target_os = "macos")]
    fn gap_signal(&self, value: u64) -> Result<(), String> {
        let tx = self
            .gap_tx
            .as_ref()
            .ok_or_else(|| "gap thread gone".to_string())?;
        tx.send(GapRequest::Signal(value))
            .map_err(|e| format!("gap signal: {e}"))
    }

    fn persist(
        &self,
        path: String,
        snap: Snapshot,
        tokens: Vec<u32>,
        restore: Option<RestoreCapture>,
    ) -> Result<(), String> {
        let tx = self
            .persist_tx
            .as_ref()
            .ok_or_else(|| "persist thread gone".to_string())?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send((path, snap, tokens, restore, reply_tx))
            .map_err(|e| e.to_string())?;
        reply_rx.recv().map_err(|e| e.to_string())?
    }

    /// Enqueue a checkpoint write without waiting for the T5 thread:
    /// the §8.5 periodic scheduler must not stall the serve loop on
    /// the low-QoS file write.
    fn persist_async(
        &self,
        path: String,
        snap: Snapshot,
        tokens: Vec<u32>,
        restore: Option<RestoreCapture>,
    ) -> Result<(), String> {
        let tx = self
            .persist_tx
            .as_ref()
            .ok_or_else(|| "persist thread gone".to_string())?;
        tx.send((path, snap, tokens, restore, mpsc::channel().0))
            .map_err(|e| e.to_string())
    }

    fn heartbeat(&self) -> u64 {
        self.heartbeat.load(Ordering::Relaxed)
    }
}

impl Drop for DaemonThreads {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        self.gap_tx.take();
        self.persist_tx.take();
        for join in self.joins.drain(..) {
            let _ = join.join();
        }
    }
}

/// macOS GPU decode loop (§1: the daemon is the sole `MTLDevice`
/// owner; §6: the two-CB iteration lifecycle drives the per-iteration
/// GPU dispatch). `CB_A` executes the model graph's decode-stack
/// prologue (Days 9–12 remaining slice, GDN stack + head vertical): the
/// §5.7 `embed` of the committed token — staged into a GPU tokens
/// buffer, §6 "consumes the next window's tokens from a GPU buffer" —
/// then, behind §5.1 barrier segments, the **full layer blocks**
/// (§5.4 GDN attention chain → §5.3 expert block, chained through the
/// shared residual stream) of layers 0..[`StackGeom::cb_a_layers`].
/// `CB_B` waits on `E`, executes the remaining full layer blocks
/// (layers 2..N) and the §5.6 head — final `RMSNorm` + `lm_head` into
/// the logits buffer. Hybrid geometries included: every layer runs its
/// §5.4 GDN block or §5.5 QSA block per the hybrid mask. The loop's
/// per-layer unique-expert counts — layer 0's feeds the session's §7.4
/// `m_est` EMA — and every stage output are verified against
/// [`kestrel_metal::cpu_ref::decode_stack_cpu`]
/// (fail-open: any mismatch latches the loop off; the CPU forward path
/// continues). Off macOS — or without a Metal device — the daemon
/// serves the CPU forward path only ([`Daemon::gpu`] is `None`); any
/// GPU failure latches the loop off (`gpu_errors`).
#[cfg(target_os = "macos")]
struct GpuLoop {
    two_cb: TwoCbLoop,
    /// The decode-stack graph's buffers (§6 `CB_A`/`CB_B` bindings): the
    /// shared embed/stream/head buffers plus one per-layer bag — staged
    /// inputs (token ids, per-layer selections, per-layer pre-step
    /// states, gathered expert weights), the per-layer scratch the ICB
    /// commands sequence through, and the per-layer weight matrices the
    /// static slots reference — all kept alive for the loop's lifetime.
    /// Declared after `two_cb` so the buffers outlive the encoded ICBs
    /// at drop.
    bufs: graph::StackBuffers,
    /// Static graph geometry (§5.1 "encoded once at init"; the staged
    /// decode window is one node while the daemon commits one token per
    /// iteration — the geometry parameterizes a later slice's wider
    /// window).
    geom: graph::StackGeom,
    /// §7.2 n-gram index buffers, bound by the static `CB_B` tail
    /// (`ngram_insert` + `ngram_draft`): the open-addressed table
    /// ([`NGRAM_SLOTS`] × 8 B), the committed-token history
    /// (`max_context` × 4 B) and the draft output
    /// ([`NGRAM_DRAFT_TOKENS`] + 1 u32). The contents mirror the active
    /// session's host table — re-seeded whenever the session changes.
    ngram_table: GpuBuffer,
    ngram_history: GpuBuffer,
    ngram_draft: GpuBuffer,
    /// The mirror state the GPU buffers currently hold: the session id
    /// + mirror epoch they were seeded for and the history length
    /// staged so far (a mismatch at any of the three re-seeds — the
    /// session switched, its table was rebuilt, or an append grew the
    /// history beyond the staged span).
    ngram_mirror: Option<(u64, u64, usize)>,
    /// §7.2 source-2 `CB_B` tail bindings (the row's device half): the
    /// MTP head's weight matrices staged once, the per-pass scratch the
    /// static dispatches sequence through, and the argument buffer the
    /// depth predicate reads. Declared after `two_cb`/`bufs` so the
    /// buffers outlive the encoded ICBs at drop (the same drop-order
    /// contract `bufs` carries).
    mtp: graph::MtpTailBuffers,
    /// The tail depth staged into the Frame's MTP window for the
    /// iteration in flight — the `plan_mtp_depth` mirror of the
    /// decision's `d_mtp` (0 disarms the tail; walk-draft iterations
    /// never draft).
    mtp_depth_staged: usize,
    /// Monotonic `E`/`E'` value for the next iteration (starts at 1).
    next_value: u64,
    /// The owning runtime — kept alive last (device/queue/library).
    rt: MetalRuntime,
}

/// Off macOS no Metal device exists; the daemon never builds a loop
/// and the CPU forward path serves everything.
#[cfg(not(target_os = "macos"))]
struct GpuLoop;

/// Build the §6 two-CB loop for the daemon (macOS + device present):
/// `CB_A` = the decode-stack prologue — the §5.7 `embed` of the
/// committed token (argument-buffer params at Frame offset 36) plus the
/// full layer blocks 0..1 chained through the residual stream;
/// `CB_B` = the remaining full layer blocks (layers 2..N) and the §5.6
/// head (final `RMSNorm` + `lm_head`), behind the `encodeWaitForEvent`
/// the submit encodes (§6.3). The command lists come from
/// [`kestrel_metal::graph::build_decode_stack_graph`] — the exact
/// structure the all-host `row3_layer_stack` (GDN) and
/// `row3_hybrid_stack` (hybrid) tests pin. Returns the loop plus the
/// `E` signal handle for the T1 gap thread; `None` without a
/// device/compatible geometry (the CPU forward path serves instead):
/// no Metal device, or geometry outside the sort's one-threadgroup
/// grid (§5.3).
#[cfg(target_os = "macos")]
fn build_gpu_loop(config: &ModelConfig, weights: &ModelWeights) -> Option<(GpuLoop, EventSignal)> {
    let rt = MetalRuntime::new().ok()?;
    let geom = graph::StackGeom::from_config(config).ok()?;
    // §5.3's sort runs one threadgroup of n_experts + 1 threads (the
    // Metal threadgroup limit is 1024); bigger geometries wait for the
    // multi-threadgroup kernel variant.
    let g = &geom.graph;
    if g.n_experts == 0 || g.top_k == 0 || g.n_experts + 1 > 1024 || g.d_model == 0 || g.vocab == 0
    {
        return None;
    }
    let bufs = graph::alloc_stack_buffers(&rt, &geom, weights).ok()?;
    let (prologue, mut layers) = graph::build_decode_stack_graph(&geom, &bufs);
    // §7.2 n-gram tail (Days 17–20 slice 1): the committed token's
    // insert and the standard-mode draft, inside `CB_B` after the head
    // (§5.7's per-iteration inventory; §6's CB_B "… head · accept ·
    // draft · tree"). Static ICB slots bind the table/history/draft
    // buffers + the argument buffer's n-gram window; the contents are
    // per-session state the gap stages below.
    let ngram_table = rt.buffer_zeroed(NGRAM_SLOTS as usize * 8).ok()?;
    let ngram_history = rt.buffer_zeroed(config.max_context * 4).ok()?;
    let ngram_draft = rt.buffer_zeroed((NGRAM_DRAFT_TOKENS + 1) * 4).ok()?;
    layers.extend(graph::ngram_tail_commands(
        &ngram_history,
        &ngram_table,
        &ngram_draft,
        &bufs.arg,
        NGRAM_SLOTS as usize,
    ));
    // §7.2 source-2 tail (the row's device half): the MTP head's weight
    // matrices staged once (the model's native head — synthetic-
    // parameterized like every tensor), the per-pass scratch the static
    // dispatches sequence through, and the tail commands appended after
    // the n-gram tail (the §5.7 inventory's "MTP draft ×d" dispatches —
    // §6's CB_B "… head · accept · draft · tree").
    let g2 = &geom.graph;
    let stage_f32 = |v: &[f32]| -> Result<GpuBuffer, MetalError> {
        let bytes: Vec<u8> = v.iter().flat_map(|f| f.to_le_bytes()).collect();
        rt.buffer_from_bytes(&bytes)
    };
    let zbuf = |n: usize| rt.buffer_zeroed(n);
    let kmax = config.mtp_kmax;
    let row_elems = g2.nodes * g2.d_model;
    let mtp = graph::MtpTailBuffers {
        mtp_norm_w: stage_f32(&weights.mtp.norm).ok()?,
        mtp_proj: stage_f32(&weights.mtp.proj.data).ok()?,
        final_norm: bufs.final_norm.clone(),
        lm_head: bufs.lm_head.clone(),
        stream: bufs.x.clone(),
        hidden: (0..kmax)
            .map(|_| zbuf(row_elems * 4))
            .collect::<Result<Vec<_>, _>>()
            .ok()?,
        normed: (0..kmax)
            .map(|_| zbuf(row_elems * 4))
            .collect::<Result<Vec<_>, _>>()
            .ok()?,
        proj_out: (0..kmax)
            .map(|_| zbuf(row_elems * 4))
            .collect::<Result<Vec<_>, _>>()
            .ok()?,
        head_in: (0..kmax)
            .map(|_| zbuf(row_elems * 4))
            .collect::<Result<Vec<_>, _>>()
            .ok()?,
        logits: (0..kmax)
            .map(|_| zbuf(g2.nodes * g2.vocab * 4))
            .collect::<Result<Vec<_>, _>>()
            .ok()?,
        arg: bufs.arg.clone(),
    };
    layers.extend(graph::mtp_tail_commands(
        &mtp, g2.d_model, g2.vocab, kmax, g2.nodes,
    ));
    let (two_cb, event_signal) = TwoCbLoop::new(&rt, &prologue, &layers, &bufs.arg).ok()?;
    Some((
        GpuLoop {
            two_cb,
            bufs,
            geom,
            ngram_table,
            ngram_history,
            ngram_draft,
            ngram_mirror: None,
            mtp,
            mtp_depth_staged: 0,
            next_value: 1,
            rt,
        },
        event_signal,
    ))
}

/// The daemon: SHM mapping + fd for passing, session store, snapshot
/// store, grammar registry, worker threads, the real hybrid forward
/// weights shared by every session, and — on macOS with a Metal device
/// — the §6 two-CB decode loop (§1 sole `MTLDevice` owner).
pub struct Daemon {
    config: ModelConfig,
    config_hash: [u8; 32],
    expected_hash: Option<[u8; 32]>,
    shm: ShmSet,
    shm_fd: std::os::raw::c_int,
    /// Deterministic model parameterization shared read-only by all
    /// sessions (no trained weights ship in the repo).
    weights: ModelWeights,
    sessions: HashMap<u64, Session>,
    snapshots: HashMap<[u8; 32], Snapshot>,
    restored: Vec<LoadedSnapshot>,
    grammars: HashMap<u32, Arc<TokenDfa>>,
    threads: DaemonThreads,
    cancel_epoch: Arc<AtomicU64>,
    checkpoint_dir: std::path::PathBuf,
    e2a_seq: u64,
    /// §6 two-CB decode loop (macOS + device; `None` elsewhere or
    /// after a GPU failure latched it off).
    gpu: Option<GpuLoop>,
    /// GPU iterations that failed and latched the loop off (fail-open:
    /// the CPU forward path continued).
    gpu_errors: u64,
    /// §7.2 n-gram inserts the host oracle rejected (bad geometry or a
    /// full table — the kernels drop the same insert, so host/GPU
    /// equivalence holds; counted, never surfaced as a generate error).
    ngram_errors: u64,
    /// Monotonic epoch stamped on every (re)built session (see
    /// [`Session::ngram_epoch`]).
    session_epoch: u64,
    /// §3.1 governor, shared with the T4 heartbeat thread (which polls
    /// the real pressure/thermal sources every 5 s); the serve loop
    /// applies the actions at frame boundaries.
    governor: Arc<SharedGovernor>,
    /// Level the eviction/checkpoint actions were last applied at.
    last_governor_level: PressureLevel,
    /// The loaded `.q4m4` container (when `model` is configured): the
    /// §4.3 Engram-tier source the governor evicts and the gather reads.
    engram_mapping: Option<Arc<Q4m4Mapping>>,
    /// Checkpoint files retained across sessions (§8.4 ring; §3.1 trims
    /// it to 2 under pressure). Oldest first.
    checkpoint_paths: VecDeque<(u64, String)>,
    /// Bytes the governor evicted from the Engram hot set so far.
    governor_evict_bytes: u64,
    /// Governor action failures (evict/delete I/O) — counted, never
    /// fatal (the governor protects, it does not gate correctness).
    governor_errors: u32,
    /// §4.3 Engram source over the loaded container (None without a
    /// usable section): the §6.2 gather's table.
    engram_source: Option<EngramSource>,
    /// §6.2 gathers completed (one per committed token with a usable
    /// Engram section).
    engram_gathers: u64,
    /// Gather/region-write failures (fail-open: the iteration runs
    /// without engram rows).
    engram_errors: u64,
    /// §8.5 periodic session-checkpoint interval (the plan's 15-minute
    /// low-QoS checkpoint; `0` disables the periodic writer).
    checkpoint_interval: Duration,
    /// Last §8.5 periodic scheduler pass (fires at most once per
    /// interval, at frame boundaries and serve-loop wakes).
    last_periodic: Instant,
    /// Token length each session was last periodically checkpointed at
    /// (an unchanged chain is not rewritten).
    periodic_marks: HashMap<u64, usize>,
    /// Restores that adopted the v3 §8.5 page-copy restore block
    /// (`ForwardState::try_resume`, no forward replay).
    restored_adoptions: u64,
    /// Restores served by the v1/v2 chain-replay path.
    restored_replays: u64,
    /// Rewinds served by the §8.4 T2 turn-checkpoint ring (state adopt
    /// + gap re-prefill instead of a full rebuild).
    turn_ckpt_restores: u64,
    /// §8.5 periodic checkpoints enqueued to the T5 thread.
    periodic_ckpts: u64,
    /// Checkpoint persist failures (explicit + periodic), counted.
    checkpoint_errors: u64,
}

fn ring_slot_count(region_bytes: usize, slot_bytes: usize) -> usize {
    let n = region_bytes.saturating_sub(512) / slot_bytes.max(1);
    if n == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

fn init_ring(shm: &ShmSet, region: ShmRegion, slot_bytes: usize) -> io::Result<usize> {
    let ptr = shm
        .region_ptr(region)
        .ok_or_else(|| io::Error::other("ring region out of mapping"))?;
    let count = ring_slot_count(region.bytes(), slot_bytes);
    // SAFETY: ptr is the 128-aligned region base; header occupies 512 B.
    unsafe {
        let header = &mut *ptr.cast::<RingHeader>();
        header.head.store(0, Ordering::Relaxed);
        header.tail.store(0, Ordering::Relaxed);
        {
            header.slot_count = count as u32;
            header.slot_bytes = slot_bytes as u32;
        }
    }
    Ok(count)
}

// SAFETY: Daemon exclusively owns its SHM mapping, KV pool, and session
// store. Moving it to another thread transfers that sole ownership; all
// raw SHM access then happens on the receiving thread (worker threads
// only exchange owned values over channels, never the mapping pointer).
// The Metal objects (macOS only) follow the same confinement: buffers,
// ICBs, command queues and the argument encoder are created and used on
// the generation (serve) thread — the bindings declare `MTLDevice`,
// `MTLCommandQueue` and `MTLLibrary` Send+Sync, and every buffer/ICB is
// immutable after construction. The only object crossing threads is the
// `MTLSharedEvent` wrapped in `EventSignal`, which the bindings declare
// Send+Sync and which hands to the T1 gap thread at spawn time.
unsafe impl Send for Daemon {}

impl std::fmt::Debug for Daemon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Daemon")
            .field("sessions", &self.sessions.len())
            .field("snapshots", &self.snapshots.len())
            .field("gpu", &self.gpu.is_some())
            .field("gpu_errors", &self.gpu_errors)
            .field("engram_gathers", &self.engram_gathers)
            .finish_non_exhaustive()
    }
}

/// What the frame dispatcher wants the connection loop to do next.
enum Flow {
    /// Keep serving; the payload is the (possibly updated) current session.
    Continue(Option<u64>),
    /// `Shutdown` frame seen — close the socket and stop the listener.
    Shutdown,
    /// Protocol error or `Error` frame — end this connection.
    Close,
}

impl Daemon {
    /// Create the SHM mapping (named `shm_name`), initialize rings,
    /// spawn worker threads, and build the deterministic model weights.
    ///
    /// # Errors
    /// I/O errors from SHM creation.
    pub fn new(
        config: ModelConfig,
        shm_name: &str,
        expected_hash: Option<[u8; 32]>,
        checkpoint_dir: std::path::PathBuf,
    ) -> io::Result<Self> {
        let (shm, shm_fd) = create_and_unlink_named_with_fd(shm_name)?;
        init_ring(
            &shm,
            ShmRegion::A2eRing,
            core::mem::size_of::<kestrel_shm::ring::A2eSlot>(),
        )?;
        init_ring(&shm, ShmRegion::E2aRing, core::mem::size_of::<E2aSlot>())?;
        let weights = ModelWeights::for_config(&config, DEFAULT_WEIGHTS_SEED);
        // §1: the daemon is the sole MTLDevice owner. On macOS the
        // §6 two-CB decode loop is built here (event handle included)
        // and its `E` signal handed to the T1 gap thread below; off
        // macOS — or without a device/compatible geometry — the CPU
        // forward path serves everything.
        #[cfg(target_os = "macos")]
        let (gpu, event_signal) = match build_gpu_loop(&config, &weights) {
            Some((loop_, sig)) => (Some(loop_), Some(sig)),
            None => (None, None),
        };
        #[cfg(not(target_os = "macos"))]
        let (gpu, event_signal): (Option<GpuLoop>, Option<EventSignal>) = (None, None);
        let governor = Arc::new(Mutex::new(Governor::new(GovernorLimits::default())));
        let threads = DaemonThreads::spawn(event_signal, governor.clone());
        Ok(Self {
            config_hash: config.config_hash(),
            config,
            expected_hash,
            shm,
            shm_fd,
            weights,
            sessions: HashMap::new(),
            snapshots: HashMap::new(),
            restored: Vec::new(),
            grammars: HashMap::new(),
            threads,
            cancel_epoch: Arc::new(AtomicU64::new(0)),
            checkpoint_dir,
            e2a_seq: 0,
            gpu,
            gpu_errors: 0,
            ngram_errors: 0,
            session_epoch: 0,
            governor,
            last_governor_level: PressureLevel::Nominal,
            engram_mapping: None,
            checkpoint_paths: VecDeque::new(),
            governor_evict_bytes: 0,
            governor_errors: 0,
            engram_source: None,
            engram_gathers: 0,
            engram_errors: 0,
            checkpoint_interval: CHECKPOINT_INTERVAL_DEFAULT,
            last_periodic: Instant::now(),
            periodic_marks: HashMap::new(),
            restored_adoptions: 0,
            restored_replays: 0,
            turn_ckpt_restores: 0,
            periodic_ckpts: 0,
            checkpoint_errors: 0,
        })
    }

    /// Replace the §3.1 governor limits (launch-time configuration;
    /// tests inject tighter caps deterministically).
    pub fn set_governor_limits(&mut self, limits: GovernorLimits) {
        if let Ok(mut gov) = self.governor.lock() {
            *gov = Governor::new(limits);
        }
    }

    /// Attach the loaded §4.1 container (when `model` is configured):
    /// the Engram tier's real mapping the governor evicts and the
    /// §6.2 gather reads. The daemon does not wrap it as GPU-resident
    /// (Class F is never GPU-mapped, §3).
    pub fn attach_engram_mapping(&mut self, mapping: Arc<Q4m4Mapping>) {
        // Days 13–16: a container with a usable §4.3 section (rows
        // d_model-wide, R heads) backs the §6.2 gather; anything else
        // leaves the gather empty (fail-open) while the governor still
        // owns the mapping for hot-set evictions.
        self.engram_mapping = Some(mapping.clone());
        match EngramSource::open(mapping, self.config.d_model, self.config.engram_r) {
            Ok(source) => self.engram_source = source,
            Err(_) => self.engram_errors += 1,
        }
    }

    /// §6.2 gathers completed so far (observability/tests).
    #[must_use]
    pub const fn engram_gathers(&self) -> u64 {
        self.engram_gathers
    }

    /// Gather/region-write failures so far (fail-open count).
    #[must_use]
    pub const fn engram_errors(&self) -> u64 {
        self.engram_errors
    }

    /// Override the §8.5 periodic checkpoint interval at launch time
    /// (tests inject short intervals deterministically; `0` disables
    /// the periodic writer, explicit `Checkpoint` frames still work).
    pub fn set_checkpoint_interval(&mut self, secs: u64) {
        self.checkpoint_interval = Duration::from_secs(secs);
        self.last_periodic = Instant::now();
    }

    /// Restores that adopted the v3 §8.5 page-copy restore block
    /// (no forward replay) so far (observability/tests).
    #[must_use]
    pub const fn restored_page_adoptions(&self) -> u64 {
        self.restored_adoptions
    }

    /// Restores served by the v1/v2 chain-replay path so far
    /// (observability/tests).
    #[must_use]
    pub const fn restored_replays(&self) -> u64 {
        self.restored_replays
    }

    /// Rewinds served by the §8.4 T2 turn-checkpoint ring so far
    /// (observability/tests).
    #[must_use]
    pub const fn turn_checkpoint_restores(&self) -> u64 {
        self.turn_ckpt_restores
    }

    /// §8.5 periodic checkpoints enqueued to the T5 thread so far
    /// (observability/tests).
    #[must_use]
    pub const fn periodic_checkpoints(&self) -> u64 {
        self.periodic_ckpts
    }

    /// Checkpoint persist failures (explicit + periodic), counted
    /// (observability/tests).
    #[must_use]
    pub const fn checkpoint_errors(&self) -> u64 {
        self.checkpoint_errors
    }

    /// The §6.2 engram gather for one committed token: keys → rows →
    /// dequant → the §2.3 `engram_stage` region (all platforms) and the
    /// returned staging for the macOS `engram_fuse` prologue (§6.3).
    /// `None` without a usable Engram source.
    fn gather_engram(&mut self, sid: u64) -> Option<StackEngram> {
        let tokens = self.sessions.get(&sid)?.tokens.clone();
        let source = self.engram_source.as_ref()?;
        match source.gather(&tokens) {
            Ok((staged, _stats))
                if engram::write_stage_region(&self.shm, &staged.table).is_ok() =>
            {
                self.engram_gathers += 1;
                Some(staged)
            }
            Ok(_) | Err(_) => {
                self.engram_errors += 1;
                None
            }
        }
    }

    /// Governor pressure level snapshot (observability/tests).
    #[must_use]
    pub fn governor_level(&self) -> PressureLevel {
        self.governor
            .lock()
            .map_or(PressureLevel::Nominal, |g| g.level())
    }

    /// Is the governor's thermal cap active? (§3.1: `W_max` 8→4.)
    #[must_use]
    pub fn governor_thermal_cap(&self) -> bool {
        self.governor.lock().is_ok_and(|g| g.thermal_cap_active())
    }

    /// Bytes the governor evicted from the Engram hot set so far.
    #[must_use]
    pub const fn governor_evict_bytes(&self) -> u64 {
        self.governor_evict_bytes
    }

    /// Governor action failures so far.
    #[must_use]
    pub const fn governor_errors(&self) -> u32 {
        self.governor_errors
    }

    /// Apply the governor's actions at a frame boundary (§3.1): on a
    /// level transition toward pressure, evict the §4.3 Engram hot set
    /// down to the level's target and trim the §8.4 checkpoint ring.
    /// Context admission (append) and the thermal caps are read live by
    /// their consumers.
    fn apply_governor(&mut self) {
        let (level, hotset_target, ring_cap) = {
            let Ok(gov) = self.governor.lock() else {
                return;
            };
            (
                gov.level(),
                gov.hotset_target_bytes(),
                gov.checkpoint_ring(),
            )
        };
        if level != self.last_governor_level {
            self.last_governor_level = level;
            if level.worse_than(PressureLevel::Nominal)
                && let Some(mapping) = &self.engram_mapping
            {
                match mapping.evict_engram_hotset(hotset_target) {
                    Ok(bytes) => self.governor_evict_bytes += bytes,
                    Err(_) => self.governor_errors += 1,
                }
            }
        }
        self.trim_checkpoints(ring_cap);
    }

    /// Trim the retained checkpoint files to `cap` (§3.1 "drop turn
    /// checkpoints to 2"), oldest first, deleting the dropped files.
    fn trim_checkpoints(&mut self, cap: usize) {
        while self.checkpoint_paths.len() > cap {
            let Some((_, path)) = self.checkpoint_paths.pop_front() else {
                break;
            };
            if std::fs::remove_file(&path).is_err() {
                // The file may already be gone; the ring entry still
                // freed its slot. A real I/O failure counts.
                self.governor_errors += 1;
            }
        }
    }

    /// Model config this daemon serves.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    #[must_use]
    pub fn config_hash(&self) -> [u8; 32] {
        self.config_hash
    }

    /// Heartbeat counter from the T4 thread (liveness proof).
    #[must_use]
    pub fn heartbeat(&self) -> u64 {
        self.threads.heartbeat()
    }

    /// Register a grammar for `Generate(grammar_id)` dispatch.
    pub fn register_grammar(&mut self, id: u32, dfa: TokenDfa) {
        self.grammars.insert(id, Arc::new(dfa));
    }

    /// Per-layer routing events recorded for `sid` (§12 Days 4–8
    /// traces; the Days 9–12 ρ measurement input). `None` for an
    /// unknown session.
    #[must_use]
    pub fn routing_events(&self, sid: u64) -> Option<usize> {
        self.sessions.get(&sid).map(|s| s.trace.len())
    }

    /// The per-layer routing events `sid`'s forward recorded — the
    /// trace the §12 Days 29–30 protocol's "observed ρ and m(W)"
    /// measurement replays through `measure_trace`. `None` for an
    /// unknown session.
    #[must_use]
    pub fn session_routing_trace(&self, sid: u64) -> Option<&[RoutingEvent]> {
        self.sessions.get(&sid).map(|s| s.trace.events())
    }

    /// Two-CB iterations committed for `sid` whose unique-expert count
    /// landed in the §7.4 `m_est` EMA (`None` for an unknown session;
    /// always 0 without a Metal device).
    #[must_use]
    pub fn gpu_iterations(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.gpu_iterations)
    }

    /// The §7.4 `m_est` EMA of observed unique-expert counts for `sid`
    /// (`None` for an unknown session; 0.0 without a Metal device).
    #[must_use]
    pub fn session_m_est(&self, sid: u64) -> Option<f32> {
        self.sessions.get(&sid).map(|s| s.m_est)
    }

    /// The latest §7.2 standard-mode draft for `sid` — the last-3
    /// (fallback last-2) continuations taken after the most recent
    /// commit (`None` for an unknown session; empty until a known
    /// n-gram match exists).
    #[must_use]
    pub fn session_draft(&self, sid: u64) -> Option<&[u32]> {
        self.sessions.get(&sid).map(|s| s.last_draft.as_slice())
    }

    /// Committed tokens whose draft was taken for `sid` (one per
    /// generate iteration; `None` for an unknown session).
    #[must_use]
    pub fn session_draft_queries(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.draft_queries)
    }

    /// §7.3 tree-build draft probes for `sid` (the per-node expansions
    /// past the root's commit-time query; `None` for an unknown
    /// session).
    #[must_use]
    pub fn session_tree_queries(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.tree_queries)
    }

    /// §2.2 `accepted_depth` of the most recent verify burst for `sid`
    /// (`None` for an unknown session; 0 when the last iteration
    /// accepted no draft).
    #[must_use]
    pub fn session_last_accepted_depth(&self, sid: u64) -> Option<u8> {
        self.sessions.get(&sid).map(|s| s.last_accepted_depth)
    }

    /// Deepest §7.5 acceptance `sid` has verified (0 when no draft ever
    /// matched; `None` for an unknown session).
    #[must_use]
    pub fn session_max_accepted_depth(&self, sid: u64) -> Option<u8> {
        self.sessions.get(&sid).map(|s| s.max_accepted_depth)
    }

    /// §7.2.1 exact-copy iterations `sid`'s trigger fired for (the
    /// §7.3 linear chain was built and walked instead of the hybrid
    /// tree); `None` for an unknown session.
    #[must_use]
    pub fn session_exact_copy_queries(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.exact_copy_queries)
    }

    /// The session's §7.4 α EMA for the n-gram draft source — the
    /// quantity the §7.2.1 exact-copy trigger gates on
    /// (`α_ngram > 0.85`); `None` for an unknown session.
    #[must_use]
    pub fn session_alpha_ngram(&self, sid: u64) -> Option<f32> {
        self.sessions.get(&sid).map(|s| s.alpha_ngram.value())
    }

    /// §7.4 α EMA of `sid`'s §7.2 source-2 MTP chain (the pick's
    /// `d_mtp` credit; seeded at the neutral 0.5 prior, updated from
    /// the MTP-tagged nodes' accepted/offered outcomes per verify
    /// iteration); `None` for an unknown session.
    #[must_use]
    pub fn session_alpha_mtp(&self, sid: u64) -> Option<f32> {
        self.sessions.get(&sid).map(|s| s.alpha_mtp.value())
    }

    /// MTP chain drafts `sid`'s verify iterations took (§7.2
    /// "sequential fallback: runs `d ∈ {0..3}` passes" — the chains
    /// `tree_build` merged per picked `d_mtp`); `None` for an unknown
    /// session.
    #[must_use]
    pub fn session_mtp_drafts(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.mtp_drafts)
    }

    /// §7.4 cost-aware prune drops `sid`'s builder made (draft
    /// candidates whose expected expert-union contribution exceeded
    /// their expected accept value); `None` for an unknown session.
    #[must_use]
    pub fn session_pruned_nodes(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.pruned_nodes)
    }

    /// Days 21–23 forced tokens `sid`'s decision layer took without
    /// sampling (§7.2 source 3, §9's "Forced-token fast path … skips
    /// sampling entirely"): the `next_token` picks returned straight
    /// from the DFA's single legal continuation plus the §7.3 forced
    /// tree nodes the builder merged; `None` for an unknown session.
    #[must_use]
    pub fn session_forced_picks(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.forced_picks)
    }

    /// §7.4 window picks `sid`'s verify iterations ran (one `(mode,
    /// W_cap, d_mtp)` decision per iteration); `None` for an unknown
    /// session.
    #[must_use]
    pub fn session_window_picks(&self, sid: u64) -> Option<u64> {
        self.sessions.get(&sid).map(|s| s.window_picks)
    }

    /// The most recent §7.4 window pick `sid`'s verify loop ran under
    /// — the mode (`HybridTree`/`ExactCopy`), the picked `W_cap` and
    /// `d_mtp`, and the §7.4 gain it was picked for; `None` before the
    /// first pick or for an unknown session.
    #[must_use]
    pub fn session_last_window_pick(&self, sid: u64) -> Option<WindowPick> {
        self.sessions.get(&sid).and_then(|s| s.last_pick)
    }

    /// §7.2 n-gram inserts the host oracle rejected (bad geometry or a
    /// full table — the kernels drop the same insert, so host/GPU
    /// equivalence holds).
    #[must_use]
    pub fn ngram_errors(&self) -> u64 {
        self.ngram_errors
    }

    /// GPU iterations that failed and latched the two-CB loop off
    /// (fail-open: the CPU forward path continued serving).
    #[must_use]
    pub fn gpu_errors(&self) -> u64 {
        self.gpu_errors
    }

    /// Whether the §6 two-CB decode loop is currently attached.
    #[must_use]
    pub fn gpu_attached(&self) -> bool {
        self.gpu.is_some()
    }

    /// Append `tokens` to the session: one real chunked-prefill pass
    /// through the hybrid forward (§10.1), routing traces recorded per
    /// layer, and the last post-stack hidden kept for `Generate`.
    fn prefill_tokens(&mut self, sid: u64, tokens: &[u32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let start = self.sessions.get(&sid).map_or(0, |s| s.tokens.len());
        let Some(session) = self.sessions.get_mut(&sid) else {
            return Err(format!("append: unknown session {sid}"));
        };
        let hiddens = session
            .fs
            .prefill(&self.weights, tokens, Some(&mut session.trace))
            .map_err(|e| format!("append prefill: {e}"))?;
        session
            .last_hidden
            .clone_from(hiddens.last().expect("non-empty prefill returns hiddens"));
        session.tokens.extend_from_slice(tokens);
        // §7.2 (a): the appended span's 3-grams/2-grams enter the n-gram
        // index (the prefill bulk-insert path). A full table drops the
        // insert on the host exactly like the kernel drops it on device
        // (counted, never fatal).
        let end = session.tokens.len();
        if session.ngram_bulk_insert(start, end).is_err() {
            self.ngram_errors += 1;
        }
        Ok(())
    }

    fn build_snapshot(&self, session: &Session, tier: Tier) -> Snapshot {
        let cap = session.fs.capture();
        let mut snap = Snapshot::for_model(&self.config, tier);
        let stride = snap.gdn_state.stride;
        for (layer, state) in cap.gdn_states.iter().enumerate() {
            let start = layer * stride;
            let end = (start + state.len()).min(snap.gdn_state.data.len());
            snap.gdn_state.data[start..end].copy_from_slice(&state[..end - start]);
        }
        snap.kv_len = cap.kv_len;
        // Page ids encode the capture ordinal; page contents are not
        // persisted (v1 scope) — restore replays the token chain, which
        // recomputes the identical pages deterministically.
        snap.kv_pages = (0..cap.kv_pages.len())
            .map(|i| {
                let mut b = [0u8; 16];
                b[..8].copy_from_slice(&u64::try_from(i).unwrap_or(u64::MAX).to_le_bytes());
                PageId(b)
            })
            .collect();
        snap.last3 = session.last3();
        snap.dfa = session.dfa_state;
        snap.config_hash = self.config_hash;
        snap
    }

    /// Rebuild a session from a loaded snapshot. The v3 §8.5
    /// page-copy restore block adopts the persisted state directly
    /// (`ForwardState::try_resume` — per-layer GDN slices + raw Q8 KV
    /// pages + the last hidden, no forward replay; the row's "<2 ms"
    /// restore gate). v1/v2 files (or a block whose chain/state pair
    /// disagrees) replay the persisted token chain — or the `last3`
    /// boundary for v1 files — through the real forward; the
    /// deterministic chunk schedule (§10.1) recomputes the exact
    /// committed GDN/KV state of the checkpoint.
    ///
    /// # Errors
    /// A restore block whose geometry disagrees with this daemon's
    /// config (corrupt or foreign `.kpfx` — rejected before any state
    /// is built), a replay token outside the config vocab, or a
    /// forward shape error.
    fn session_from_loaded(&mut self, loaded: &LoadedSnapshot) -> Result<Session, String> {
        let snap = &loaded.snapshot;
        if let Some(rc) = &loaded.restore {
            return self.session_from_restore_block(rc, loaded);
        }
        let replay: Vec<u32> = if loaded.tokens.is_empty() {
            snap.last3.iter().copied().filter(|&t| t != 0).collect()
        } else {
            loaded.tokens.clone()
        };
        let mut session = Session::new(&self.config);
        if !replay.is_empty() {
            let hiddens = session
                .fs
                .prefill(&self.weights, &replay, Some(&mut session.trace))
                .map_err(|e| format!("restore replay: {e}"))?;
            session
                .last_hidden
                .clone_from(hiddens.last().expect("non-empty replay returns hiddens"));
        }
        session.tokens = replay;
        session.dfa_state = snap.dfa;
        // §7.2 (a): the replayed chain re-enters the n-gram index (same
        // drop-on-full contract as the prefill bulk insert).
        let len = session.tokens.len();
        if session.ngram_bulk_insert(0, len).is_err() {
            self.ngram_errors += 1;
        }
        self.stamp_ngram_epoch(&mut session);
        self.restored_replays += 1;
        Ok(session)
    }

    /// Adopt a v3 restore block: the persisted pages and GDN state come
    /// back through [`ForwardState::try_resume`] (validated against
    /// this daemon's config first — a foreign file errors, never
    /// panics), the last hidden and the n-gram fragment load as-is, and
    /// the replay path is skipped entirely.
    fn session_from_restore_block(
        &mut self,
        rc: &RestoreCapture,
        loaded: &LoadedSnapshot,
    ) -> Result<Session, String> {
        let chain: Vec<u32> = loaded.tokens.iter().copied().filter(|&t| t != 0).collect();
        if chain.len() != usize::try_from(rc.kv_len).unwrap_or(usize::MAX) {
            return Err(format!(
                "restore: chain length {} != committed kv_len {}",
                chain.len(),
                rc.kv_len
            ));
        }
        if rc.last_hidden.len() != self.config.d_model {
            return Err(format!(
                "restore: hidden len {} != d_model {}",
                rc.last_hidden.len(),
                self.config.d_model
            ));
        }
        let capture = ForwardCapture {
            gdn_states: rc.gdn_layers.clone(),
            kv_pages: rc.kv_pages.clone(),
            table: (0..u32::try_from(rc.kv_pages.len()).unwrap_or(u32::MAX)).collect(),
            kv_len: rc.kv_len,
            pos: rc.pos,
        };
        let fs = ForwardState::try_resume(&self.config, &capture)
            .map_err(|e| format!("restore page-copy: {e}"))?;
        let mut session = Session::new(&self.config);
        session.fs = fs;
        session.last_hidden.clone_from(&rc.last_hidden);
        session.tokens = chain;
        session.dfa_state = loaded.snapshot.dfa;
        // §8.5: the n-gram index fragment loads as-is (the file's
        // "n-gram index fragment"); a fragment-free block falls back to
        // the chain's bulk insert (the drop-on-full prefill contract).
        if rc.ngram_fragment.is_empty() {
            let len = session.tokens.len();
            if session.ngram_bulk_insert(0, len).is_err() {
                self.ngram_errors += 1;
            }
        } else {
            let slots = u64::from(NGRAM_SLOTS);
            for (slot, entry) in &rc.ngram_fragment {
                if u64::from(*slot) >= slots {
                    return Err(format!("restore: n-gram slot {slot} out of range"));
                }
                session.ngram_table[*slot as usize] = *entry;
            }
        }
        self.stamp_ngram_epoch(&mut session);
        self.restored_adoptions += 1;
        Ok(session)
    }
}

fn frame_of<T: Copy>(buf: &[u8; 128]) -> T {
    // SAFETY: T is a #[repr(C)] frame struct of exactly CACHE_LINE bytes,
    // called only with frame-sized T (128 B protocol structs).
    unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<T>()) }
}

fn frame_bytes<T: Copy>(frame: &T) -> [u8; 128] {
    let mut out = [0u8; 128];
    // SAFETY: frame is a 128 B repr(C) struct; copy its bytes out.
    unsafe {
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(frame).cast::<u8>(),
            out.as_mut_ptr(),
            128,
        );
    }
    out
}

impl Daemon {
    fn write_error(stream: &mut UnixStream, code: u32, detail: &str) -> io::Result<()> {
        let err = ErrorFrame::new(code, detail.as_bytes());
        stream.write_all(&frame_bytes(&err))
    }

    fn push_e2a(
        &mut self,
        tokens: &[u32],
        finish: bool,
        pos: u32,
        dfa_state: u32,
    ) -> io::Result<()> {
        let ptr = self
            .shm
            .region_ptr(ShmRegion::E2aRing)
            .ok_or_else(|| io::Error::other("e2a ring unmapped"))?;
        // SAFETY: header + slots live in the mapped region; slot_count
        // slots of slot_bytes each fit (validated at init).
        let (header, slots) = unsafe {
            let header = &*ptr.cast::<RingHeader>();
            let count = header.slot_count as usize;
            let slot_bytes = header.slot_bytes as usize;
            if count == 0 || slot_bytes == 0 {
                return Err(io::Error::other("e2a ring uninitialised"));
            }
            let base = ptr.add(512);
            let slots = std::slice::from_raw_parts_mut(base.cast::<E2aSlot>(), count);
            (header, slots)
        };
        let slot_count = header.slot_count as usize;
        let header_ref: &RingHeader = header;
        let mut ring = SpscRing::new(header_ref, slots, slot_count);
        let mut slot_tokens = [0u32; 8];
        for (i, token) in tokens.iter().take(8).enumerate() {
            slot_tokens[i] = *token;
        }
        let slot = E2aSlot {
            tag: 0,
            n_tokens: tokens.len().min(8) as u32,
            seq: self.e2a_seq,
            tokens: slot_tokens,
            logprob_q8: [0; 8],
            pos,
            dfa_state,
            accepted_depth: 0,
            finish: u8::from(finish),
            reserved: [0; 6],
        };
        for _ in 0..2000 {
            match ring.try_push(slot) {
                Ok(()) => {
                    self.e2a_seq = self.e2a_seq.wrapping_add(1);
                    return Ok(());
                }
                Err(kestrel_shm::ring::PushError::Full(_)) => {
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) => {
                    return Err(io::Error::other(format!("push failed: {e:?}")));
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "e2a ring stayed full",
        ))
    }

    /// Publish a §2.2 burst as consecutive `E2aSlot`s. The tree window
    /// fits one slot ("One `E2aSlot` per iteration carries up to 8
    /// committed tokens"); the §7.2.1/§7.3 exact-copy window commits up
    /// to 16 tokens per iteration — one slot carries 8, so a larger
    /// burst publishes as consecutive slots the harness pops through to
    /// the round's `finish` terminator (§2.2 "the harness sees bursts";
    /// the SDK reassembles tokens across slots until `finish`). `pos`
    /// tracks each chunk's first token.
    fn push_burst(
        &mut self,
        tokens: &[u32],
        finish: bool,
        pos: u32,
        dfa_state: u32,
    ) -> io::Result<()> {
        if tokens.len() <= 8 {
            return self.push_e2a(tokens, finish, pos, dfa_state);
        }
        let chunks = tokens.chunks(8).len();
        for (ci, chunk) in tokens.chunks(8).enumerate() {
            let chunk_pos = pos.saturating_add(u32::try_from(ci * 8).unwrap_or(u32::MAX));
            let last = ci + 1 == chunks;
            self.push_e2a(chunk, last && finish, chunk_pos, dfa_state)?;
        }
        Ok(())
    }

    /// Bitmask row for the grammar state: the T1 gap thread's LRU-cached
    /// row (§9 mask cache), falling back to a row built from the DFA's
    /// allowed set when the worker is gone.
    fn grammar_mask(&self, dfa: &Arc<TokenDfa>, state: u32) -> Vec<u64> {
        if let Some(row) = self.threads.gap_mask(dfa, state) {
            return row;
        }
        let words = self.config.vocab.div_ceil(64);
        let mut row = vec![0u64; words];
        for token in dfa.allowed_tokens(usize::try_from(state).unwrap_or(usize::MAX)) {
            let idx = usize::try_from(token).unwrap_or(usize::MAX);
            if idx < self.config.vocab {
                row[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        row
    }

    /// Pick the next token from the real forward (§9): `lm_head` logits
    /// over the post-stack hidden state, grammar-disallowed logits
    /// dropped (the `sample_mask` bitwise-AND semantics), then greedy
    /// argmax — first strict maximum wins, the same tie-break the row-2
    /// gate reference uses. `sampler != 0` adds deterministic Gumbel-max
    /// noise keyed by the committed position (Axiom 5: seeded stream).
    fn next_token(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        sampler: u32,
    ) -> Result<Option<u32>, String> {
        // §9 forced-token fast path (§7.2 source 3): a DFA state with
        // exactly one legal continuation forces the token — returned
        // straight from the automaton, skipping the logits computation
        // and any sampling ("skips sampling entirely"); acceptance is
        // 1.0, per §7.2.3.
        let dfa_state = self
            .sessions
            .get(&sid)
            .map_or(0, |s| s.dfa_state)
            .try_into()
            .unwrap_or(usize::MAX);
        if let Some(dfa) = grammar
            && let Some(token) = dfa.forced_token(dfa_state)
            && usize::try_from(token).is_ok_and(|t| t < self.config.vocab)
        {
            if let Some(session) = self.sessions.get_mut(&sid) {
                session.forced_picks = session.forced_picks.saturating_add(1);
            }
            return Ok(Some(token));
        }
        let (logits, dfa_state) = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            let logits = session
                .fs
                .logits(&self.weights, &session.last_hidden)
                .map_err(|e| format!("generate: logits: {e}"))?;
            (logits, session.dfa_state)
        };
        let mask = grammar.map(|dfa| self.grammar_mask(dfa, dfa_state));
        let mut rng = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            u64::from(session.last3()[2])
                ^ 0x5eed_5eed
                ^ (u64::try_from(session.tokens.len()).unwrap_or(u64::MAX) * 0x9e37_79b9)
        };
        let vocab = self.config.vocab;
        let vocab_u32 = u32::try_from(vocab).unwrap_or(u32::MAX);
        // Score one candidate: raw logit, plus Gumbel noise when sampling.
        let mut score = |t: u32, logits: &[f32]| -> f32 {
            let idx = usize::try_from(t).unwrap_or(usize::MAX);
            let mut s = logits.get(idx).copied().unwrap_or(f32::NEG_INFINITY);
            if sampler != 0 {
                rng = splitmix64(rng);
                let u = (((rng >> 40) as f64) / 16_777_216.0).clamp(1e-9, 1.0 - 1e-9);
                s += (-(-u.ln()).ln()) as f32;
            }
            s
        };
        let mut best: Option<(f32, u32)> = None;
        match mask {
            Some(row) => {
                for (wi, word) in row.iter().enumerate() {
                    let mut w = *word;
                    while w != 0 {
                        let idx = wi * 64 + w.trailing_zeros() as usize;
                        w &= w - 1;
                        if idx >= vocab {
                            continue;
                        }
                        let cand = u32::try_from(idx).unwrap_or(u32::MAX);
                        let s = score(cand, &logits);
                        if best.is_none_or(|(bs, _)| s > bs) {
                            best = Some((s, cand));
                        }
                    }
                }
            }
            None => {
                for cand in 0..vocab_u32 {
                    let s = score(cand, &logits);
                    if best.is_none_or(|(bs, _)| s > bs) {
                        best = Some((s, cand));
                    }
                }
            }
        }
        Ok(best.map(|(_, t)| t))
    }

    /// The pre-step GPU staging inputs for one decode iteration (§6.2):
    /// every GDN layer's committed state and every QSA layer's committed
    /// KV view, captured before the token commits.
    fn pre_step_gpu_inputs(&self, sid: u64) -> Option<PreStepInputs> {
        self.sessions.get(&sid).map(|s| {
            (
                (0..self.config.n_gdn_layers)
                    .filter_map(|l| s.fs.gdn_state(l).map(<[f32]>::to_vec))
                    .collect(),
                kestrel_metal::cpu_ref::DecodeKv {
                    layers: (0..self.config.n_qsa_layers)
                        .map(|o| s.fs.qsa_kv(o))
                        .collect(),
                },
            )
        })
    }

    /// Decode and commit one token through the real forward (§5.2
    /// batch-invariant path), advancing the session's grammar DFA.
    /// Returns the new DFA state plus the pre-step GPU staging inputs
    /// captured before the commit (§6.2 — consumed by the two-CB
    /// iteration on device hosts; CPU-only elsewhere).
    ///
    /// # Errors
    /// The session is gone, or the forward rejects the token.
    fn commit_decode_step(
        &mut self,
        sid: u64,
        token: u32,
        grammar: Option<&Arc<TokenDfa>>,
    ) -> Result<(u32, PreStepInputs), String> {
        let pre_step = self.pre_step_gpu_inputs(sid).unwrap_or_default();
        let Some(session) = self.sessions.get_mut(&sid) else {
            return Err("generate: session gone".to_string());
        };
        match session
            .fs
            .decode_step(&self.weights, token, Some(&mut session.trace))
        {
            Ok(hidden) => session.last_hidden = hidden,
            Err(e) => return Err(format!("generate: decode: {e}")),
        }
        session.tokens.push(token);
        if let Some(dfa) = grammar {
            session.dfa_state = dfa
                .step(session.dfa_state as usize, token)
                .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
        }
        // §7.2 (b): the committed token's 3-gram/2-gram enter the index
        // and the standard-mode draft is taken (the host oracle the
        // device iteration verifies against; §7.2 (b) "every committed
        // token, inserted by accept_commit").
        if session.ngram_commit().is_err() {
            self.ngram_errors += 1;
        }
        Ok((session.dfa_state, pre_step))
    }

    /// §6.2 publication for one forwarded token: the engram gather into
    /// the `engram_stage` region and (macOS) the two-CB iteration that
    /// stages the just-committed window and verifies it against the
    /// oracle. The §7.3 walk forwards accepted draft nodes through this
    /// same path as the seed. `mtp_depth` arms the seed iteration's
    /// §7.2 source-2 `CB_B` tail (the device mirror of the decision's
    /// `d_mtp` — see [`Self::plan_mtp_depth`]); walk-draft publications
    /// pass 0 (a draft's own hidden never seeds a chain this
    /// iteration).
    fn publish_forwarded(&mut self, sid: u64, pre_step: &PreStepInputs, mtp_depth: usize) {
        let engram_stage = self.gather_engram(sid);
        // §9 masked head (Days 21–23): the active DFA state's mask row —
        // the state the staged iteration's head logits are picked under
        // (the post-token state). `None` stages a zeroed row and leaves
        // the Frame's head window unarmed (the full head runs).
        let mask = self.session_mask_row(sid);
        #[cfg(target_os = "macos")]
        self.run_gpu_iteration(
            sid,
            &pre_step.0,
            &pre_step.1,
            engram_stage.as_ref(),
            mtp_depth,
            mask.as_deref(),
        );
        #[cfg(not(target_os = "macos"))]
        {
            let _ = engram_stage;
            let _ = mask;
        }
        let _ = pre_step;
        let _ = mtp_depth;
    }

    /// The §9 mask row the next pick decides under (`sid`'s active DFA
    /// state, the LRU-cached T1 row): `None` when the session runs
    /// unconstrained (`grammar_id` 0 or an unknown grammar) — the
    /// masked head stays disarmed and the full head's distribution
    /// serves the pick.
    fn session_mask_row(&self, sid: u64) -> Option<Vec<u64>> {
        let session = self.sessions.get(&sid)?;
        if session.grammar_id == 0 {
            return None;
        }
        let dfa = self.grammars.get(&session.grammar_id)?;
        Some(self.grammar_mask(dfa, session.dfa_state))
    }

    /// The §7.2 source-2 `CB_B` tail depth the seed iteration stages:
    /// the same pure computation the decision applies when it builds
    /// the tree (the §7.4 pick's `d_mtp`, the bootstrap measurement at
    /// the governor's cap, 0 on an `ExactCopy` pick — §7.2.1's linear
    /// chain carries no MTP passes), computed here so the static tail
    /// dispatches exactly the passes the decision will attach. The
    /// inputs (the per-source α EMAs, the governor caps, the §7.2.1
    /// arm probe over the just-committed history) read identically at
    /// both points; a governor cap flip between this staging read and
    /// the decision's own (the T4 thread polls every 5 s) can stage a
    /// different depth than the tree attaches — the tail then verifies
    /// at its own staged depth and the decision layer stays
    /// authoritative (the host chain supplies the drafts either way).
    fn plan_mtp_depth(&self, sid: u64) -> usize {
        let (w_cap, d_mtp_cap) = self
            .governor
            .lock()
            .map_or((TREE_W_MAX, 3), |gov| (gov.w_cap(), gov.d_mtp_cap()));
        let thermal = self.governor_thermal_cap();
        let armed = self.probe_exact_copy_arm(sid).is_some();
        let Ok(pick) = self.window_pick(sid, w_cap, d_mtp_cap, thermal, armed) else {
            return 0;
        };
        if pick.mode == WindowMode::ExactCopy {
            return 0;
        }
        let observations = self.sessions.get(&sid).map_or(0u64, |s| s.mtp_observations);
        if observations == 0 {
            d_mtp_cap.min(self.config.mtp_kmax)
        } else {
            pick.d_mtp
        }
    }

    /// §7.3 `tree_build` (host side): the draft tree for one verify
    /// iteration, rooted at the just-committed seed ("root = last
    /// committed token"). The root level drafts from the commit-time
    /// query (`Session::last_draft` — §7.2 "copies up to 6 continuation
    /// tokens into the hybrid tree"); every deeper node expands its own
    /// path through the same standard-mode oracle
    /// (`ngram_draft_cpu` keyed on the node's last-3/last-2 path
    /// tokens). Grammar-invalid nodes are pruned at build time (§7.3
    /// "The gap thread prunes grammar-invalid nodes via `node_active`"
    /// — a token the DFA cannot step is never proposed), siblings
    /// deduplicate, and the node count obeys the window cap
    /// `min(§7.3 W ≤ 8, governor W_max)` (§3.1 thermal cap). Returns
    /// the tree, the per-node grammar mask rows the §7.5 walk decides
    /// under, and the deep draft probes taken (counted separately from
    /// the commit-time queries).
    fn build_draft_tree(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        w_cap: usize,
        d_mtp: usize,
    ) -> Result<BuiltDraftTree, String> {
        let cap = w_cap.clamp(1, TREE_W_MAX);
        let (seed, root_dfa, root_draft) = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            (
                session
                    .tokens
                    .last()
                    .copied()
                    .ok_or("generate: empty session")?,
                session.dfa_state,
                session.last_draft.clone(),
            )
        };
        let mut tree = DraftTree::root(seed, root_dfa);
        let mut deep_queries = 0u64;
        let mut pruned = 0u64;
        // §7.4 prune inputs: the same conservative ρ column and plan
        // constants the pick prices the tree with.
        let prune_inputs = PruneInputs {
            traffic: TrafficModel::default(),
            rho: 0.0,
            n_experts: self.config.n_experts,
            top_k: self.config.top_k,
        };
        // §7.2 source-2 MTP chain (§7.3 "Merges n-gram branch + MTP
        // branch"): the picked `d_mtp` drafts attach FIRST — the pick
        // paid their `B_draft`, so the picked depth binds — and the
        // n-gram branch fills the remaining slots, deduping into the
        // chain's shared prefixes.
        if d_mtp > 0 {
            pruned += self.attach_mtp_chain(sid, grammar, &mut tree, d_mtp, &prune_inputs)?;
        }
        let frontier = FrontierContext {
            root_dfa,
            root_draft: &root_draft,
            cap,
            prune_inputs: &prune_inputs,
        };
        let (deep, dropped) = self.expand_ngram_frontier(sid, grammar, &frontier, &mut tree);
        deep_queries += deep;
        pruned += dropped;
        // §7.3 "Merges n-gram branch + MTP branch + forced tokens" (§7.2
        // source 3): the forced pass runs after both draft sources — a
        // node whose DFA state leaves exactly one legal continuation
        // grows that child even when nothing drafted (acceptance is 1.0
        // by construction, §7.2.3, so the §7.4 leaf admission's expected
        // accept is the plan's own maximum and the pass skips it), until
        // the window cap.
        let forced = self.expand_forced_frontier(grammar, &frontier, &mut tree);
        let masks: Vec<Option<Vec<u64>>> = match grammar {
            Some(dfa) => (0..tree.len())
                .map(|i| {
                    let st = tree.node(i).map_or(root_dfa, |n| n.dfa_state);
                    Some(self.grammar_mask(dfa, st))
                })
                .collect(),
            None => vec![None; tree.len()],
        };
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.tree_queries += deep_queries;
            session.pruned_nodes = session.pruned_nodes.saturating_add(pruned);
            session.forced_picks = session.forced_picks.saturating_add(forced);
        }
        Ok((tree, masks, deep_queries))
    }

    /// The §7.3 forced-token branch (§7.2 source 3): every unexpanded
    /// node whose DFA state leaves exactly one legal continuation grows
    /// that child — in insertion order (all forced nodes tie at
    /// acceptance 1.0, so the §7.4 preference degenerates to the plain
    /// walk) — until the window cap. No draft probe runs (the
    /// continuation comes from the automaton, not an index), so this
    /// adds no `tree_queries`; the shared-prefix dedupe ([`DraftTree::
    /// add_child`]) merges a forced child into an existing branch and
    /// the loop descends into the merged node instead. Returns the
    /// nodes the pass added.
    fn expand_forced_frontier(
        &self,
        grammar: Option<&Arc<TokenDfa>>,
        ctx: &FrontierContext<'_>,
        tree: &mut DraftTree,
    ) -> u64 {
        let Some(dfa) = grammar else {
            return 0;
        };
        let mut expanded: Vec<bool> = Vec::new();
        let mut added = 0u64;
        loop {
            if tree.len() >= ctx.cap {
                break;
            }
            expanded.resize(tree.len(), false);
            let Some(i) = (0..tree.len()).find(|&i| !expanded[i]) else {
                break;
            };
            expanded[i] = true;
            let dfa_state = tree.node(i).map_or(ctx.root_dfa, |n| n.dfa_state);
            let Some(token) = dfa.forced_token(usize::try_from(dfa_state).unwrap_or(usize::MAX))
            else {
                continue;
            };
            let Ok(token_idx) = usize::try_from(token) else {
                continue;
            };
            if token_idx >= self.config.vocab {
                continue;
            }
            let child_dfa = dfa
                .step(usize::try_from(dfa_state).unwrap_or(usize::MAX), token)
                .map_or(dfa_state, |s| u32::try_from(s).unwrap_or(u32::MAX));
            // A merged child (the dedupe) already proposes the token —
            // the loop visits it as its own candidate.
            if tree
                .add_child(i, token, child_dfa, NodeSource::Forced)
                .is_some()
            {
                added = added.saturating_add(1);
            }
        }
        added
    }

    /// §7.2 source-2 MTP chain attach (§7.3 "Merges n-gram branch + MTP
    /// branch"): the picked `d_mtp` drafts attach FIRST — the pick paid
    /// their `B_draft`, so the picked depth binds — and the n-gram
    /// branch later fills the remaining slots, deduping into the
    /// chain's shared prefixes. Each chain candidate passes the §7.4
    /// leaf admission; a rejected one truncates the chain (a linear
    /// chain cannot skip a node). Adds the taken drafts to the
    /// session's `mtp_drafts` counter; returns the admission drops.
    fn attach_mtp_chain(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        tree: &mut DraftTree,
        d_mtp: usize,
        prune_inputs: &PruneInputs,
    ) -> Result<u64, String> {
        let mtp_drafts = self.mtp_draft_chain(sid, grammar, d_mtp)?;
        if mtp_drafts.is_empty() {
            return Ok(0);
        }
        let mut chain_pruned = 0u64;
        {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            let history = &session.accept_history;
            let mut admit = |parent_path: &[u32], window: usize| {
                let ok = leaf_admitted(parent_path, window, prune_inputs, history);
                if !ok {
                    chain_pruned += 1;
                }
                ok
            };
            tree.attach_chain(0, &mtp_drafts, NodeSource::Mtp, &mut admit);
        }
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.mtp_drafts = session
                .mtp_drafts
                .saturating_add(u64::try_from(mtp_drafts.len()).unwrap_or(u64::MAX));
        }
        Ok(chain_pruned)
    }

    /// The n-gram branch's expansion (§7.3 "every deeper node expands
    /// its own path through the same standard-mode oracle"). The
    /// frontier is visited in the §7.4 preference order — "prefer
    /// nodes whose parents were accepted often": the unexpanded node
    /// whose parent path holds the highest acceptance rate expands
    /// first (ties keep insertion order, so an unmeasured history
    /// behaves exactly like the plain index walk). Candidates pass the
    /// build-time grammar prune (§7.3 "The gap thread prunes
    /// grammar-invalid nodes via `node_active`" — a token the DFA
    /// cannot step is never proposed) and the §7.4 leaf admission.
    /// Returns the deep draft probes taken and the admission drops.
    fn expand_ngram_frontier(
        &self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        ctx: &FrontierContext<'_>,
        tree: &mut DraftTree,
    ) -> (u64, u64) {
        let Some(session) = self.sessions.get(&sid) else {
            return (0, 0);
        };
        let history = &session.accept_history;
        let mut deep_queries = 0u64;
        let mut dropped = 0u64;
        let mut expanded: Vec<bool> = Vec::new();
        loop {
            if tree.len() >= ctx.cap {
                break;
            }
            expanded.resize(tree.len(), false);
            let mut best: Option<(usize, f32)> = None;
            for (i, done) in expanded.iter().enumerate() {
                if *done {
                    continue;
                }
                let path = tree.path_tokens(i);
                let parent = &path[..path.len().saturating_sub(1)];
                let key = history.acceptance_of(parent);
                if best.is_none_or(|(_, b)| key > b) {
                    best = Some((i, key));
                }
            }
            let Some((i, _)) = best else {
                break;
            };
            expanded[i] = true;
            let dfa_state = tree.node(i).map_or(ctx.root_dfa, |n| n.dfa_state);
            let drafts: Vec<u32> = if i == 0 {
                ctx.root_draft.to_vec()
            } else {
                let path = tree.path_tokens(i);
                deep_queries += 1;
                ngram_draft_cpu(&session.ngram_table, &path, path.len().saturating_sub(1))
            };
            for token in drafts {
                if tree.len() >= ctx.cap {
                    break;
                }
                let child_dfa = match grammar {
                    Some(dfa) => {
                        let next =
                            dfa.step(usize::try_from(dfa_state).unwrap_or(usize::MAX), token);
                        match next {
                            Some(s) => u32::try_from(s).unwrap_or(u32::MAX),
                            None => continue,
                        }
                    }
                    None => dfa_state,
                };
                // §7.4 leaf admission ("drop leaf nodes whose expected
                // expert-union contribution exceeds their expected
                // accept value"): the candidate's parent path's
                // acceptance rate prices it.
                let parent_path = tree.path_tokens(i);
                if !leaf_admitted(&parent_path, tree.len(), ctx.prune_inputs, history) {
                    dropped += 1;
                    continue;
                }
                tree.add_child(i, token, child_dfa, NodeSource::Ngram);
            }
        }
        (deep_queries, dropped)
    }

    /// The §7.5 "temperature = 0: argmax comparison along the tree
    /// path" walk over `tree`: at each visited node the decision runs
    /// on the real forward's `lm_head` logits; an accepted child is
    /// committed through the same decode path as the seed (with its own
    /// engram gather and two-CB iteration). Returns the accepted path,
    /// the correcting argmax (`None` on §9 grammar exhaustion), and the
    /// DFA state after the last forwarded node.
    fn verify_walk(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        tree: &DraftTree,
        masks: &[Option<Vec<u64>>],
        max_accepted: usize,
    ) -> Result<WalkResult, String> {
        let mut verifier = TreeVerifier::new(tree, masks, max_accepted);
        let mut dfa_state = self.sessions.get(&sid).map_or(0, |s| s.dfa_state);
        let mut dead_end = false;
        loop {
            let logits = match self.sessions.get(&sid) {
                Some(s) => {
                    s.fs.logits(&self.weights, &s.last_hidden)
                        .map_err(|e| format!("generate: logits: {e}"))
                }
                None => return Err("generate: session gone".to_string()),
            };
            match verifier.decide(&logits?) {
                Decision::Descend { node, token } => {
                    // §5.2 decode + commit of the accepted draft node —
                    // the same real forward path the seed commits
                    // through. The tail stays disarmed (a draft's own
                    // hidden never seeds a chain this iteration).
                    let (dfa, pre) = self.commit_decode_step(sid, token, grammar)?;
                    self.publish_forwarded(sid, &pre, 0);
                    dfa_state = dfa;
                    verifier.descend(node);
                }
                Decision::Commit(_) => break,
                Decision::DeadEnd => {
                    // §9 grammar exhaustion mid-walk: no legal
                    // correction exists; the accepted prefix is the
                    // caller's final burst.
                    dead_end = true;
                    break;
                }
            }
        }
        let accepted = verifier.accepted().to_vec();
        let accepted_nodes = verifier.accepted_nodes().to_vec();
        let correction = if dead_end {
            None
        } else {
            Some(verifier.finish().correction)
        };
        Ok(WalkResult {
            accepted,
            accepted_nodes,
            correction,
            dfa_state,
            dead_end,
        })
    }

    /// The seeded-sampler iteration (§7.5 temperature > 0): one token
    /// per round into the 8-slot batch accumulator — the pre-tree path,
    /// untouched by the verify slice.
    fn sampler_iteration(
        &mut self,
        sid: u64,
        seed: u32,
        batch: &mut Vec<u32>,
        batch_pos: &mut u32,
        slot_dfa: u32,
    ) -> io::Result<()> {
        batch.push(seed);
        if batch.len() == 8 {
            self.push_e2a(batch, false, *batch_pos, slot_dfa)?;
            batch.clear();
            *batch_pos = self.sessions.get(&sid).map_or(*batch_pos, |s| {
                u32::try_from(s.tokens.len()).unwrap_or(u32::MAX)
            });
        }
        Ok(())
    }

    /// The round's finish terminator: burst rounds end at an empty
    /// slot (every committed token went out in its iteration's burst);
    /// the sampler path carries its remaining batch.
    fn push_round_terminator(
        &mut self,
        sid: u64,
        use_tree: bool,
        batch: &mut [u32],
        batch_pos: u32,
    ) -> io::Result<()> {
        let dfa_state = self.sessions.get(&sid).map_or(0, |s| s.dfa_state);
        if use_tree {
            self.push_e2a(&[], true, batch_pos, dfa_state)
        } else {
            self.push_e2a(batch, true, batch_pos, dfa_state)
        }
    }

    /// The iteration's seed: the previous correction, or (first
    /// iteration) the masked argmax over the prompt tail — the
    /// pre-tree path. `Ok(None)` = §9 dead end before the first
    /// decision (the round ends at the empty finish terminator).
    fn iteration_seed(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        sampler: u32,
        pending_seed: &mut Option<u32>,
    ) -> Result<Option<u32>, String> {
        match pending_seed.take() {
            Some(t) => Ok(Some(t)),
            None => self.next_token(sid, grammar, sampler),
        }
    }

    /// The §7.2.1 long-span `ExactCopy` attempt for the just-committed
    /// seed ("When a unique 4-gram match occurs inside an active Tier 1
    /// file during an edit/diff span (and `α_ngram > 0.85`),
    /// `tree_build` emits a linear 16-token chain"): the §7.4
    /// controller picked the `ExactCopy` variant for this iteration
    /// (the caller probed the arm — α gate + the §7.2 matcher's unique
    /// token-verified 4-gram match inside a bulk-inserted Tier 0/1
    /// span — and supplies the `matched` continuations and the picked
    /// chain window), the §7.3 linear chain is built with the
    /// build-time grammar prune before the caller's §7.5 walk runs.
    /// Returns `Ok(None)` when the §7.3 prune leaves nothing draftable
    /// (the whole chain truncates) — the caller falls through to the
    /// hybrid-tree path; the `Err` cases are the walk's.
    ///
    /// The chain window is the controller's picked `W_cap` — the §3.1
    /// thermal de-rate the caller binds into the pick (8 as modeled →
    /// the full [`EXACT_COPY_W`]; throttled → 4).
    fn exact_copy_iteration(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        accept_budget: usize,
        burst: &mut Vec<u32>,
        pos: u32,
        picked: PickedChain,
    ) -> Result<Option<TreeIteration>, String> {
        let PickedChain {
            matched: ExactCopyMatch { continuations, .. },
            window,
        } = picked;
        let (root_token, root_dfa) = {
            let s = self.sessions.get(&sid).ok_or("generate: session gone")?;
            let last = s
                .tokens
                .last()
                .copied()
                .ok_or_else(|| "generate: empty session".to_string())?;
            (last, s.dfa_state)
        };
        // §7.3 build-time grammar prune: the chain truncates at the
        // first token the DFA cannot step (a linear chain cannot skip).
        let mut step = |token: u32, state: u32| -> Option<u32> {
            match grammar {
                Some(dfa) => dfa
                    .step(usize::try_from(state).unwrap_or(usize::MAX), token)
                    .and_then(|next| u32::try_from(next).ok()),
                None => Some(state),
            }
        };
        let Some(tree) = exact_copy_chain(root_token, root_dfa, &continuations, window, &mut step)
        else {
            return Ok(None);
        };
        let masks: Vec<Option<Vec<u64>>> = match grammar {
            Some(dfa) => (0..tree.len())
                .map(|i| {
                    let st = tree.node(i).map_or(root_dfa, |n| n.dfa_state);
                    Some(self.grammar_mask(dfa, st))
                })
                .collect(),
            None => vec![None; tree.len()],
        };
        let max_accepted = tree.len().saturating_sub(1).min(accept_budget);
        let walk = self.verify_walk(sid, grammar, &tree, &masks, max_accepted)?;
        let offered = tree.len().saturating_sub(1).min(max_accepted);
        let depth_of = |n: usize| u8::try_from(n).unwrap_or(u8::MAX);
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.exact_copy_queries = session.exact_copy_queries.saturating_add(1);
            session.alpha_ngram.observe(walk.accepted.len(), offered);
            // The chain's draft outcomes feed the §7.4 acceptance
            // history the same way the hybrid tree's do (the chain is
            // source 1's long-span mode; its nodes tag Ngram).
            for idx in 1..tree.len() {
                session
                    .accept_history
                    .observe(&tree.path_tokens(idx), walk.accepted_nodes.contains(&idx));
            }
            session.last_accepted_depth = depth_of(walk.accepted.len());
            session.max_accepted_depth = session
                .max_accepted_depth
                .max(depth_of(walk.accepted.len()));
        }
        if walk.dead_end {
            // §9 grammar exhaustion mid-chain: the accepted prefix is
            // the final burst (no correction exists to commit).
            let mut taken = std::mem::take(burst);
            taken.extend_from_slice(&walk.accepted);
            return Ok(Some(TreeIteration {
                burst: taken,
                pos,
                dfa_state: walk.dfa_state,
                next_seed: None,
                finish: true,
            }));
        }
        let correction = walk.correction.unwrap_or(u32::MAX);
        let mut taken = std::mem::take(burst);
        taken.extend_from_slice(&walk.accepted);
        taken.push(correction);
        Ok(Some(TreeIteration {
            burst: taken,
            pos,
            dfa_state: walk.dfa_state,
            next_seed: Some(correction),
            finish: false,
        }))
    }

    /// §7.2.1 arm probe — the controller's `ExactCopy` eligibility
    /// (§7.4 "among precompiled ICB variants"): the α gate first
    /// (`α_ngram > 0.85`, cheap), then the §7.2 matcher's unique,
    /// token-verified 4-gram match with draftable continuations inside
    /// a bulk-inserted Tier 0/1 span. `None` = the chain is not among
    /// this iteration's variants.
    fn probe_exact_copy_arm(&self, sid: u64) -> Option<ExactCopyMatch> {
        self.sessions
            .get(&sid)
            .filter(|s| s.alpha_ngram.over_gate())
            .and_then(|s| {
                let pos_idx = s.tokens.len().saturating_sub(1);
                let m = exact_copy_cpu(&s.ngram_table, &s.tokens, pos_idx)?;
                let in_tier = s
                    .tier_spans
                    .iter()
                    .any(|&(start, end)| m.source_pos >= start && m.source_pos < end);
                (in_tier && !m.continuations.is_empty()).then_some(m)
            })
    }

    /// The §7.4 cost-aware window controller: pick `(mode, W_cap,
    /// d_mtp)` among the precompiled ICB variants (`Tree W≤8`,
    /// `ExactCopy W=16`) by the gain formula ("Per iteration pick
    /// (`mode`, `W_cap`, `d_mtp`) among precompiled ICB variants to maximize
    /// gain", §7.4). The inputs are the session's per-source α EMAs
    /// (the n-gram source and the §7.2 source-2 MTP chain — the chain
    /// drafts at the EMA's current value, seeded at the neutral 0.5
    /// prior like the n-gram source's first tree, so its acceptance is
    /// measured from the walks that picked it), the governor's
    /// §3.1 caps (`w_cap`/`d_mtp_cap`, with `thermal` binding the chain
    /// window 16→4 the way the tree cap binds 8→4) and the config
    /// geometry. ρ prices the tree union at the conservative 0.0
    /// column and the chain's at the §7.2.1 verbatim-span locality
    /// ("high temporal locality (ρ ≥ 0.5)").
    fn window_pick(
        &self,
        sid: u64,
        w_cap: usize,
        d_mtp_cap: usize,
        thermal: bool,
        armed: bool,
    ) -> Result<WindowPick, String> {
        let (alpha_ngram, alpha_mtp, mtp_kmax) = {
            let s = self.sessions.get(&sid).ok_or("generate: session gone")?;
            (
                s.alpha_ngram.value(),
                s.alpha_mtp.value(),
                self.config.mtp_kmax,
            )
        };
        let inputs = WindowInputs {
            alpha_ngram,
            mtp_available: true,
            alpha_mtp: Some(alpha_mtp),
            mtp_kmax,
            d_mtp_cap,
            w_cap: w_cap.min(TREE_W_MAX),
            exact_copy_armed: armed,
            exact_copy_window: if thermal { 4 } else { EXACT_COPY_W },
            rho: 0.0,
            rho_copy: 0.5,
            n_experts: self.config.n_experts,
            top_k: self.config.top_k,
            traffic: TrafficModel::default(),
        };
        Ok(pick_window(&inputs))
    }

    /// The §7.2 source-2 MTP chain's drafts for one verify iteration
    /// (§7.2 "sequential fallback: runs `d ∈ {0..3}` passes"): the
    /// daemon drives [`MtpStepper`] from the hidden state at the
    /// accepted position (the session's committed `last_hidden`),
    /// feeding each pass the grammar row for the DFA state the chain
    /// is drafting from — the masked head reads only the allowed rows
    /// (§5.6 `lm_head_rows`), so a grammar-constrained chain proposes
    /// only legal tokens. Each drafted token's DFA successor is
    /// stepped here (the node state §7.3 "DFA state id" carries); a
    /// dead mask or an illegal token truncates the chain (a linear
    /// chain cannot skip a node).
    /// Returns `(token, dfa_state_after)` pairs in draft order.
    fn mtp_draft_chain(
        &self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        depth: usize,
    ) -> Result<Vec<(u32, u32)>, String> {
        if depth == 0 {
            return Ok(Vec::new());
        }
        let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
        let mut stepper = MtpStepper::new(&self.weights, &session.last_hidden)
            .map_err(|e| format!("generate: mtp chain: {e}"))?;
        let mut dfa_state = session.dfa_state;
        let mut drafts = Vec::with_capacity(depth);
        for _ in 0..depth {
            let mask = grammar.map(|dfa| self.grammar_mask(dfa, dfa_state));
            let Some(token) = stepper
                .step(mask.as_deref())
                .map_err(|e| format!("generate: mtp chain: {e}"))?
            else {
                break;
            };
            let next = match grammar {
                Some(dfa) => dfa
                    .step(usize::try_from(dfa_state).unwrap_or(usize::MAX), token)
                    .and_then(|s| u32::try_from(s).ok()),
                None => Some(dfa_state),
            };
            let Some(next) = next else {
                break;
            };
            drafts.push((token, next));
            dfa_state = next;
        }
        Ok(drafts)
    }

    /// §7.4 measurement for one verify iteration: the per-source α
    /// EMAs (the n-gram index and the MTP chain — offered = the
    /// source's draft nodes, capped by the walk's acceptance budget;
    /// accepted = the budget-capped walk's accepted nodes of that
    /// source, via the node source tags §7.3 carries) and the
    /// acceptance history the cost-aware prune reads ("prefer nodes
    /// whose parents were accepted often" — one entry per draft node's
    /// own path). Bumps `mtp_observations` when the MTP source was
    /// offered drafts (its EMA's observation count).
    fn observe_iteration(
        &mut self,
        sid: u64,
        tree: &DraftTree,
        walk: &WalkResult,
        max_accepted: usize,
    ) {
        let mut ngram_acc = 0usize;
        let mut ngram_off = 0usize;
        let mut mtp_acc = 0usize;
        let mut mtp_off = 0usize;
        for idx in 1..tree.len() {
            let Some(node) = tree.node(idx) else {
                continue;
            };
            let accepted = usize::from(walk.accepted_nodes.contains(&idx));
            match node.source {
                Some(NodeSource::Ngram) => {
                    ngram_acc += accepted;
                    ngram_off += 1;
                }
                Some(NodeSource::Mtp) => {
                    mtp_acc += accepted;
                    mtp_off += 1;
                }
                // The root and the §7.2 source-3 forced nodes feed
                // neither α EMA (the root is the committed seed; a
                // forced node's acceptance is 1.0 by construction,
                // §7.2.3).
                Some(NodeSource::Forced) | None => {}
            }
        }
        ngram_off = ngram_off.min(max_accepted);
        mtp_off = mtp_off.min(max_accepted);
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.alpha_ngram.observe(ngram_acc, ngram_off);
            session.alpha_mtp.observe(mtp_acc, mtp_off);
            if mtp_off > 0 {
                session.mtp_observations = session.mtp_observations.saturating_add(1);
            }
            for idx in 1..tree.len() {
                session
                    .accept_history
                    .observe(&tree.path_tokens(idx), walk.accepted_nodes.contains(&idx));
            }
        }
    }

    /// One §7.3/§7.5 tree-verify iteration for the just-committed seed:
    /// the §2.2 burst budget, the §7.3 tree build, the §7.5 walk, and
    /// the burst assembly (accepted path + correction, or the accepted
    /// prefix alone when the grammar exhausts). The seed's commit and
    /// publication are the caller's; the burst slot push is too.
    fn tree_iteration(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        seed: u32,
        first: bool,
        remaining: usize,
    ) -> Result<TreeIteration, String> {
        let burst_pos = self
            .sessions
            .get(&sid)
            .map_or(0, |s| u32::try_from(s.tokens.len()).unwrap_or(u32::MAX));
        let mut burst: Vec<u32> = if first { vec![seed] } else { Vec::new() };
        let pos = if first {
            burst_pos
        } else {
            burst_pos.saturating_add(1)
        };
        let seed_dfa = self.sessions.get(&sid).map_or(0, |s| s.dfa_state);
        let depth_of = |n: usize| u8::try_from(n).unwrap_or(u8::MAX);
        // §2.2 burst budget: accepted path + correction fit the
        // remaining Generate round (and the 8-token slot).
        let accept_budget = remaining.saturating_sub(usize::from(first) + 1);
        if first && remaining < 2 {
            // Only room for the seed itself (max_out == 1 on the first
            // iteration): a plain single-token slot. Any other
            // zero-budget case still walks — a walk with
            // `max_accepted = 0` commits exactly the correction, which
            // fits the remaining round.
            return Ok(TreeIteration {
                burst,
                pos,
                dfa_state: seed_dfa,
                next_seed: None,
                finish: false,
            });
        }
        // §3.1 thermal caps bind the §7.4 inputs: the governor's
        // `W_max` (8 as modeled, 4 under the cap) and its `d_mtp` cap
        // (3 as modeled, 1 under the cap).
        let (w_cap, d_mtp_cap) = self
            .governor
            .lock()
            .map_or((TREE_W_MAX, 3), |gov| (gov.w_cap(), gov.d_mtp_cap()));
        let thermal = self.governor_thermal_cap();
        // §7.2.1 arm probe (the controller's `ExactCopy` eligibility):
        // the α gate first, then the §7.2 matcher — the probed match
        // feeds the chain when the pick lands on `ExactCopy` (the
        // matcher runs once per iteration, not twice).
        let armed_match = self.probe_exact_copy_arm(sid);
        // §7.4 cost-aware window controller: the `(mode, W_cap, d_mtp)`
        // gain argmax over the precompiled ICB variants.
        let pick = self.window_pick(sid, w_cap, d_mtp_cap, thermal, armed_match.is_some())?;
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.window_picks = session.window_picks.saturating_add(1);
            session.last_pick = Some(pick);
        }
        // A `None` chain here is the §7.3 prune truncating the whole
        // chain — fall through to the hybrid-tree path (the pick stays
        // recorded; the build decides what ran).
        if pick.mode == WindowMode::ExactCopy
            && let Some(matched) = armed_match
            && let Some(iteration) = self.exact_copy_iteration(
                sid,
                grammar,
                accept_budget,
                &mut burst,
                pos,
                PickedChain {
                    matched,
                    window: pick.w_cap,
                },
            )?
        {
            return Ok(iteration);
        }
        // The §7.2 source-2 chain's depth: the pick's `d_mtp` — except
        // on a session's first measurement, where the chain drafts at
        // the governor's cap so its α EMA gains its first observation
        // (an unmeasured source can never win the argmax: its `d`
        // candidates enumerate but the neutral prior's E credit loses
        // to the `B_draft` cost, so without one bootstrap measurement
        // the source would never be measured — and the row's kill
        // criterion, "kill neural MTP if <0.4B-incremental assumption
        // fails", presumes the measurement ran). From the first
        // measurement on the pick's argmax governs the depth alone.
        let mtp_observations = self.sessions.get(&sid).map_or(0u64, |s| s.mtp_observations);
        let mtp_depth = if mtp_observations == 0 {
            d_mtp_cap.min(self.config.mtp_kmax)
        } else {
            pick.d_mtp
        };
        let (tree, masks, _deep) = self.build_draft_tree(sid, grammar, pick.w_cap, mtp_depth)?;
        let max_accepted = (TREE_W_MAX - 1 - usize::from(first))
            .min(tree.len().saturating_sub(1))
            .min(accept_budget);
        let walk = self.verify_walk(sid, grammar, &tree, &masks, max_accepted)?;
        self.observe_iteration(sid, &tree, &walk, max_accepted);
        if walk.dead_end {
            burst.extend_from_slice(&walk.accepted);
            return Ok(TreeIteration {
                burst,
                pos,
                dfa_state: walk.dfa_state,
                next_seed: None,
                finish: true,
            });
        }
        let correction = walk.correction.unwrap_or(u32::MAX);
        burst.extend_from_slice(&walk.accepted);
        burst.push(correction);
        let depth = depth_of(walk.accepted.len());
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.last_accepted_depth = depth;
            session.max_accepted_depth = session.max_accepted_depth.max(depth);
        }
        Ok(TreeIteration {
            burst,
            pos,
            dfa_state: walk.dfa_state,
            next_seed: Some(correction),
            finish: false,
        })
    }

    /// Drive one §6 two-CB iteration for the just-committed token. The
    /// loop stages the decode window's inputs — the committed token id
    /// (§6 GPU tokens buffer), every layer's real routing selections
    /// (from the forward's per-layer trace), every GDN layer's pre-step
    /// committed state (captured before `decode_step` committed it),
    /// every QSA layer's pre-step committed KV view (captured the same
    /// way — the staged Q8 slots the §5.5 blocks attend over and append
    /// to), and every layer's selected experts' gate/up/down matrices
    /// (§5.3 expert-major gather: each selected expert streamed once,
    /// router-rank order) — writes the argument-buffer Frame (with the
    /// QSA window's rope position and committed KV length), has the T1
    /// gap thread signal `E` (§6.2), and submits `CB_A`/`CB_B` before
    /// waiting on the completion event.
    ///
    /// Every GPU stage output — each layer's GDN chain or §5.5 QSA
    /// block, expert compute, sort, the post-stack stream and the head
    /// logits — is then verified against
    /// [`kestrel_metal::cpu_ref::decode_stack_cpu`] — bitwise the real
    /// forward's decode (fail-open: any mismatch latches the loop off)
    /// — and layer 0's unique-expert count `U` folds into the session's
    /// §7.4 `m_est` EMA (the same quantity the layer-0 slice fed). The
    /// numeric forward stays the CPU reference (batch-invariant, Axiom
    /// 5); the GPU path runs the real model graph's decode stack inside
    /// the static ICBs, hybrid geometries included.
    #[cfg(target_os = "macos")]
    fn drive_gpu_iteration(
        &mut self,
        sid: u64,
        gpu: &mut GpuLoop,
        pre_states: &[Vec<f32>],
        kv: &kestrel_metal::cpu_ref::DecodeKv,
        engram: Option<&StackEngram>,
        mtp_depth: usize,
        mask: Option<&[u64]>,
    ) -> Result<(), String> {
        // Per-layer selections: every MoE layer records one routing
        // event per committed token (§7.4 trace ρ measurement input).
        let (selections, token) = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            let token = session.tokens.last().copied().ok_or_else(|| {
                "generate: no committed token to stage (append must precede generate)".to_string()
            })?;
            let mut selections = Vec::with_capacity(gpu.geom.n_layers);
            for l in 0..gpu.geom.n_layers {
                let sel = session
                    .trace
                    .events()
                    .iter()
                    .rev()
                    .find(|ev| ev.layer == l)
                    .ok_or_else(|| format!("generate: no layer-{l} routing trace to stage"))?
                    .selections
                    .clone();
                selections.push(sel);
            }
            (selections, token)
        };
        if selections.first().is_none_or(Vec::is_empty) {
            return Ok(());
        }
        let value = gpu.next_value;
        gpu.next_value = gpu.next_value.wrapping_add(1).max(1);
        // Stage the decode window: token id, per-layer selections and
        // gathered expert weights, per-layer pre-step GDN states, and
        // per-QSA-layer pre-step committed KV views (§6.2).
        graph::stage_stack_iteration(
            &gpu.rt,
            &gpu.bufs,
            &gpu.geom,
            &self.weights,
            token,
            pre_states,
            &selections,
            kv,
            engram,
            mask,
        )?;
        // §7.2 n-gram staging (Days 17–20 slice 1): mirror the active
        // session's host table on device — a full-history bulk re-seed
        // whenever the session changes (§7.2 (a) semantics, verified
        // bitwise once), then this iteration's committed-token history
        // byte and the Frame window the static tail dispatches read.
        self.stage_ngram_gpu(sid, gpu)?;
        let g = &gpu.geom.graph;
        // §3.1 thermal cap: the staged window width binds at the
        // governor's `W_max` (8 as modeled, 4 under the cap; the current
        // geometry stages one committed node, the cap binds the tree
        // windows of the Days 17–20 slice).
        let w_cap = self.governor.lock().map_or(usize::MAX, |gov| gov.w_cap());
        let params = SortParams {
            w: (u32::try_from(g.nodes).unwrap_or(u32::MAX))
                .min(u32::try_from(w_cap).unwrap_or(u32::MAX)),
            topk: u32::try_from(g.top_k).unwrap_or(u32::MAX),
            n_experts: u32::try_from(g.n_experts).unwrap_or(u32::MAX),
            shared: u32::MAX,
        };
        let embed = EmbedParams {
            n_nodes: u32::try_from(g.nodes).unwrap_or(u32::MAX),
            vocab: u32::try_from(g.vocab).unwrap_or(u32::MAX),
            d_model: u32::try_from(g.d_model).unwrap_or(u32::MAX),
        };
        let mut frame = IterationFrame::from_params(
            u32::try_from(value - 1).unwrap_or(u32::MAX),
            0,
            &params,
            g.top_k,
            value,
            &embed,
        );
        // §5.5 QSA window: the decode position and committed KV length
        // the three dynamic §5.5 kernels read (zero for GDN-only
        // geometries — those kernels are not dispatched).
        if let Some(view) = kv.layers.first() {
            frame.set_qsa_window(u64::from(view.kv_len), u64::from(view.kv_len));
        }
        // §7.2 n-gram window: the just-committed token's history index
        // and the committed history length — the static `ngram_insert`/
        // `ngram_draft` tail's per-iteration state.
        let (ngram_pos, ngram_len) = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            (
                u64::try_from(session.tokens.len().saturating_sub(1)).unwrap_or(u32::MAX as u64),
                u64::try_from(session.tokens.len()).unwrap_or(u32::MAX as u64),
            )
        };
        frame.set_ngram_window(ngram_pos, ngram_len);
        // §7.2 source-2 window: the tail depth the per-pass kernels
        // predicate on (the decision's `d_mtp` mirror — 0 disarms the
        // tail; §5.1 predication, the ICB never re-encodes).
        frame.set_mtp_window(u64::try_from(mtp_depth).unwrap_or(u32::MAX as u64));
        // §9 head window (Days 21–23): the grammar mask row gates the
        // decode head's row set this iteration — the §5.6 masked head
        // armed, the full head predicated off. The staged row and the
        // window arm move together (the staging stages `mask`; a `None`
        // leaves both unarmed).
        frame.set_head_window(mask.is_some());
        gpu.mtp_depth_staged = mtp_depth;
        gpu.two_cb.write_frame(&frame).map_err(|e| e.to_string())?;
        // §6.2: the T1 gap thread signals E after the staging is done.
        self.threads.gap_signal(value)?;
        gpu.two_cb
            .submit_iteration(value)
            .map_err(|e| e.to_string())?;
        if !gpu.two_cb.wait_iteration(value, 1_000) {
            return Err("two-cb iteration timed out (wedged GPU?)".to_string());
        }
        // Fail-open verification: every stage output of every layer —
        // embed, GDN chains, router, expert compute, sorts, the
        // post-stack stream, the head logits — must match the CPU
        // oracle (bitwise the real forward; Axiom 5; any mismatch
        // latches the loop off). Returns each layer's verified
        // unique-expert union `U`.
        let uniques = graph::verify_stack_outputs(
            &gpu.rt,
            &gpu.bufs,
            &self.config,
            &self.weights,
            token,
            pre_states,
            &selections,
            kv,
            engram,
            mask,
        )?;
        // §7.2 n-gram verification: the tail's draft output and the
        // committed token's probe chains bitwise the host oracle
        // (fail-open — any mismatch latches the loop off).
        self.verify_ngram_gpu(sid, gpu)?;
        // §7.2 source-2 tail verification (the row's device half,
        // fail-open): every armed pass's fused hidden and head logits
        // within the row-3 tolerance of the host chain's unmasked
        // stages ([`kestrel_metal::cpu_ref::mtp_tail_cpu`] — bitwise
        // the core chain's `rmsnorm`/`matvec` primitives). Any mismatch
        // latches the loop off; the host chain supplies the drafts
        // either way.
        if mtp_depth > 0 {
            let hidden0 = self
                .sessions
                .get(&sid)
                .ok_or("generate: session gone")?
                .last_hidden
                .clone();
            graph::verify_mtp_tail(
                &gpu.rt,
                &gpu.mtp,
                &self.weights,
                &hidden0,
                mtp_depth,
                gpu.geom.graph.nodes,
            )?;
        }
        let unique = uniques.first().copied().unwrap_or(0);
        let session = self
            .sessions
            .get_mut(&sid)
            .ok_or("generate: session gone")?;
        // §7.4 m_est: EMA of the observed unique-expert count (α = 0.3,
        // the same constants the controller's trace measurement uses).
        session.m_est = if session.gpu_iterations == 0 {
            unique as f32
        } else {
            0.7 * session.m_est + 0.3 * unique as f32
        };
        session.gpu_iterations += 1;
        Ok(())
    }

    /// Stamp a (re)built session with the next n-gram mirror epoch (see
    /// [`Session::ngram_epoch`]): rewind, restore and re-open replace
    /// the table contents behind a stable session id, so the device
    /// mirror keys its re-seed on the epoch as well.
    fn stamp_ngram_epoch(&mut self, session: &mut Session) {
        self.session_epoch = self.session_epoch.saturating_add(1);
        session.ngram_epoch = self.session_epoch;
    }

    /// §7.2 device staging (Days 17–20 slice 1): mirror the active
    /// session's n-gram state into the static tail's buffers. The GPU
    /// history holds bytes for positions `[0..staged)` — on any drift
    /// (session switch, rebuilt table, an append that grew the history
    /// beyond the staged span) the table is zeroed, the full history
    /// staged and the prefill bulk kernel dispatched (§7.2 (a)
    /// "inserted by a bulk kernel at prefill"), verified bitwise
    /// against the host oracle; the steady path stages only the
    /// committed token's history byte — its table entry is written by
    /// the static `ngram_insert` dispatch inside `CB_B` (§7.2 (b)).
    ///
    /// # Errors
    /// The session is gone, the history exceeds the history buffer, or
    /// a dispatch failed (fail-open: the caller latches the loop off).
    #[cfg(target_os = "macos")]
    fn stage_ngram_gpu(&mut self, sid: u64, gpu: &mut GpuLoop) -> Result<(), String> {
        let (len, pos, token, epoch) = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            (
                session.tokens.len(),
                session.tokens.len().saturating_sub(1),
                session.tokens.last().copied().unwrap_or(0),
                session.ngram_epoch,
            )
        };
        if gpu.ngram_mirror == Some((sid, epoch, len.saturating_sub(1))) {
            gpu.rt
                .write_buffer_bytes_at(&gpu.ngram_history, pos * 4, &token.to_le_bytes());
            gpu.ngram_mirror = Some((sid, epoch, len));
            return Ok(());
        }
        let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
        if len > self.config.max_context {
            return Err(format!(
                "ngram staging: {len} tokens exceed the {}-token history buffer",
                self.config.max_context
            ));
        }
        gpu.rt
            .write_buffer_bytes(&gpu.ngram_table, &vec![0u8; NGRAM_SLOTS as usize * 8]);
        let hist_bytes: Vec<u8> = session
            .tokens
            .iter()
            .flat_map(|t| t.to_le_bytes())
            .collect();
        gpu.rt.write_buffer_bytes(&gpu.ngram_history, &hist_bytes);
        let hist_len = u32::try_from(len).unwrap_or(u32::MAX);
        let mut win = Vec::with_capacity(8);
        win.extend_from_slice(&0u32.to_le_bytes());
        win.extend_from_slice(&hist_len.to_le_bytes());
        let win_buf = gpu.rt.buffer_from_bytes(&win).map_err(|e| e.to_string())?;
        let mut params = Vec::with_capacity(8);
        params.extend_from_slice(&NGRAM_SLOTS.to_le_bytes());
        params.extend_from_slice(&NGRAM_SLOTS.wrapping_sub(1).to_le_bytes());
        gpu.rt
            .run_kernel(
                "ngram_bulk_insert",
                &[&gpu.ngram_history, &gpu.ngram_table, &win_buf],
                &params,
                1,
            )
            .map_err(|e| e.to_string())?;
        // Bitwise whole-table pin: the bulk kernel's one-thread walk
        // must reproduce the host table exactly (same insert order,
        // same probe walk — the row-4 device test pins the same
        // contract at kernel level).
        let words = gpu.rt.read_u32s(&gpu.ngram_table, NGRAM_SLOTS as usize * 2);
        for (i, pair) in words.chunks(2).enumerate() {
            let entry = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            if entry != session.ngram_table[i] {
                gpu.ngram_mirror = None;
                return Err(format!(
                    "ngram bulk seed: slot {i} holds {entry:#x}, host holds {:#x}",
                    session.ngram_table[i]
                ));
            }
        }
        gpu.ngram_mirror = Some((sid, epoch, len));
        Ok(())
    }

    /// §7.2 device verification (fail-open): the static tail's
    /// `ngram_draft` output and the committed token's probe chains must
    /// bitwise match the host oracle (the `ngram_insert` dispatch ran
    /// inside `CB_B` against the same table the bulk seed pinned —
    /// matching `cpu_ref::ngram_draft_cpu` / `ngram_chain_entries_cpu`).
    ///
    /// # Errors
    /// The session is gone or any GPU/host mismatch (the caller latches
    /// the loop off; the CPU draft already published stays correct).
    #[cfg(target_os = "macos")]
    fn verify_ngram_gpu(&mut self, sid: u64, gpu: &mut GpuLoop) -> Result<(), String> {
        let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
        let pos = session.tokens.len().saturating_sub(1);
        let out = gpu.rt.read_u32s(&gpu.ngram_draft, NGRAM_DRAFT_TOKENS + 1);
        let count = out[NGRAM_DRAFT_TOKENS] as usize;
        if count > NGRAM_DRAFT_TOKENS {
            return Err(format!("ngram draft: count {count} exceeds the cap"));
        }
        let gpu_draft: Vec<u32> = out[..count].to_vec();
        if gpu_draft != session.last_draft {
            return Err(format!(
                "ngram draft: GPU {gpu_draft:?} vs host {:?}",
                session.last_draft
            ));
        }
        if pos < 2 {
            return Ok(());
        }
        // The mirror contract covers every key width the insert writes:
        // the 3-gram, the 2-gram, and — since the §7.2.1 exact-copy
        // matcher — the 4-gram.
        let mut keys = vec![
            ngram_hash_cpu(&session.tokens[pos - 2..=pos]),
            ngram_hash_cpu(&session.tokens[pos - 1..=pos]),
        ];
        if pos >= 3 {
            keys.push(ngram_hash_cpu(&session.tokens[pos - 3..=pos]));
        }
        for key in keys {
            for (slot, entry) in ngram_chain_entries_cpu(&session.ngram_table, key) {
                let words = gpu.rt.read_u32s_at(&gpu.ngram_table, slot * 8, 2);
                let gpu_entry = u64::from(words[0]) | (u64::from(words[1]) << 32);
                if gpu_entry != entry {
                    return Err(format!(
                        "ngram insert: slot {slot} holds {gpu_entry:#x}, host holds {entry:#x}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Drive the §6 two-CB iteration for the just-committed token and
    /// latch the loop off on any failure (fail-open: the CPU forward
    /// path continues serving; `gpu_errors` counts the latches).
    #[cfg(target_os = "macos")]
    fn run_gpu_iteration(
        &mut self,
        sid: u64,
        pre_states: &[Vec<f32>],
        kv: &kestrel_metal::cpu_ref::DecodeKv,
        engram: Option<&StackEngram>,
        mtp_depth: usize,
        mask: Option<&[u64]>,
    ) {
        let mut gpu = self.gpu.take();
        if let Some(loop_) = gpu.as_mut()
            && self
                .drive_gpu_iteration(sid, loop_, pre_states, kv, engram, mtp_depth, mask)
                .is_err()
        {
            gpu = None;
            self.gpu_errors += 1;
        }
        self.gpu = gpu;
    }

    /// Serve one control connection until EOF, error, or Shutdown.
    /// Returns true when a Shutdown frame was honoured.
    ///
    /// # Errors
    /// I/O errors on the stream (clean EOF ends the connection Ok).
    pub fn serve_one_connection(&mut self, mut stream: UnixStream) -> io::Result<bool> {
        let mut buf = [0u8; 128];
        // Hello must be the first frame.
        match stream.read_exact(&mut buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
        if frame_of::<u32>(&buf) != KIND_HELLO {
            Self::write_error(&mut stream, 1, "first frame must be Hello")?;
            return Ok(false);
        }
        let hello: Hello = frame_of(&buf);
        if hello.proto != PROTO_HELLO || hello.cache_line != CACHE_LINE {
            Self::write_error(&mut stream, 2, "hello proto/cache_line mismatch")?;
            return Ok(false);
        }
        if let Some(expected) = self.expected_hash
            && expected != hello.sdk_model_hash
        {
            Self::write_error(&mut stream, 3, "model hash mismatch")?;
            return Ok(false);
        }
        let ack = HelloAck::new(
            kestrel_shm::transport::PROTO_HELLO_ACK,
            u32::try_from(detect_page_size()).unwrap_or(u32::MAX),
            CACHE_LINE,
        );
        stream.write_all(&frame_bytes(&ack))?;
        send_fd(stream.as_raw_fd(), self.shm_fd)?;
        // The §8.5 periodic scheduler rides a SERVE_TICK read timeout:
        // an idle daemon (no client frames) still reaches its tick.
        stream.set_read_timeout(Some(SERVE_TICK))?;

        let mut current: Option<u64> = None;
        let mut filled = 0usize;
        loop {
            match stream.read(&mut buf[filled..]) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    filled += n;
                    if filled < buf.len() {
                        continue;
                    }
                    self.apply_governor();
                    self.maybe_periodic_checkpoints();
                    match self.dispatch_frame(&mut stream, &buf, current)? {
                        Flow::Continue(c) => current = c,
                        Flow::Shutdown => return Ok(true),
                        Flow::Close => return Ok(false),
                    }
                    filled = 0;
                }
                // The timeout wake reaches the §8.5 periodic scheduler
                // while an idle connection waits; a partially received
                // frame resumes where it stopped (the wake returns zero
                // bytes).
                Err(ref e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut =>
                {
                    self.maybe_periodic_checkpoints();
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// §8.5 periodic session checkpoint (the plan's 15-minute low-QoS
    /// checkpoint): when the interval elapsed, every live session whose
    /// token chain changed since its last periodic checkpoint is
    /// enqueued to the T5 thread as a v3 `.kpfx` write — sequential
    /// `NVMe` I/O off the serve loop, no GPU stall (the harness's
    /// crash/power-loss resume path; §8.5 "a crash resumes in
    /// seconds").
    fn maybe_periodic_checkpoints(&mut self) {
        if self.checkpoint_interval.is_zero()
            || self.last_periodic.elapsed() < self.checkpoint_interval
        {
            return;
        }
        self.last_periodic = Instant::now();
        let mut work: Vec<(u64, Snapshot, RestoreCapture, Vec<u32>, String)> = Vec::new();
        for (sid, session) in &self.sessions {
            let len = session.tokens.len();
            if len == 0 || self.periodic_marks.get(sid) == Some(&len) {
                continue;
            }
            let snap = self.build_snapshot(session, Tier::T1);
            let restore = Self::build_restore_capture(session);
            let tokens = session.tokens.clone();
            let path = self.checkpoint_dir.join(format!("snap-{sid:016x}.kpfx"));
            work.push((
                *sid,
                snap,
                restore,
                tokens,
                path.to_string_lossy().into_owned(),
            ));
        }
        let mut enqueued = 0u64;
        for (sid, snap, restore, tokens, path_string) in work {
            match self
                .threads
                .persist_async(path_string.clone(), snap, tokens, Some(restore))
            {
                Ok(()) => {
                    self.periodic_marks.insert(sid, {
                        // The mark is the chain length the write covers.
                        self.sessions.get(&sid).map_or(0, |s| s.tokens.len())
                    });
                    self.checkpoint_paths.retain(|(s, _)| *s != sid);
                    self.checkpoint_paths.push_back((sid, path_string));
                    enqueued += 1;
                }
                Err(_) => self.checkpoint_errors += 1,
            }
        }
        if enqueued > 0 {
            self.periodic_ckpts += enqueued;
            let ring_cap = self
                .governor
                .lock()
                .map_or(usize::MAX, |g| g.checkpoint_ring());
            self.trim_checkpoints(ring_cap);
        }
    }

    /// Route one decoded 128-byte control frame to its handler (§2.5).
    ///
    /// # Errors
    /// I/O errors writing response frames.
    fn dispatch_frame(
        &mut self,
        stream: &mut UnixStream,
        buf: &[u8; 128],
        current: Option<u64>,
    ) -> io::Result<Flow> {
        match frame_of::<u32>(buf) {
            KIND_OPEN_SESSION => self.handle_open_session(stream, frame_of(buf)),
            KIND_APPEND => self.handle_append(stream, frame_of(buf), current),
            KIND_GENERATE => self.handle_generate(stream, frame_of(buf), current),
            KIND_CANCEL => {
                self.cancel_epoch.fetch_add(1, Ordering::Relaxed);
                Ok(Flow::Continue(current))
            }
            KIND_PIN_PREFIX => self.handle_pin_prefix(stream, frame_of(buf), current),
            KIND_CHECKPOINT => self.handle_checkpoint(stream, frame_of(buf)),
            KIND_RESTORE => self.handle_restore(stream, frame_of(buf)),
            KIND_FORK => self.handle_fork(stream, frame_of(buf), current),
            KIND_REWIND => self.handle_rewind(stream, frame_of(buf), current),
            KIND_STATS => self.handle_stats(stream).map(|()| Flow::Continue(current)),
            KIND_DROP_SNAPSHOT => {
                self.handle_drop_snapshot(frame_of(buf));
                Ok(Flow::Continue(current))
            }
            KIND_SHUTDOWN => Ok(Flow::Shutdown),
            KIND_ERROR => Ok(Flow::Close),
            other => {
                Self::write_error(stream, 14, &format!("unknown frame kind {other}"))?;
                Ok(Flow::Close)
            }
        }
    }

    /// `OpenSession{sid, model_hash}`: verify the hash (all-zero skips
    /// verification), adopt a queued restored snapshot if present (the
    /// token chain is replayed through the real forward), else create a
    /// fresh session, and make it the current session.
    ///
    /// # Errors
    /// I/O errors writing the mismatch/error frames.
    fn handle_open_session(
        &mut self,
        stream: &mut UnixStream,
        open: OpenSession,
    ) -> io::Result<Flow> {
        if open.model_hash != [0u8; 32] && open.model_hash != self.config_hash {
            Self::write_error(stream, 4, "open_session model hash mismatch")?;
            return Ok(Flow::Close);
        }
        if !self.restored.is_empty() {
            let loaded = self.restored.remove(0);
            match self.session_from_loaded(&loaded) {
                Ok(session) => {
                    self.sessions.insert(open.sid, session);
                }
                Err(msg) => {
                    Self::write_error(stream, 11, &msg)?;
                    return Ok(Flow::Close);
                }
            }
        }
        if !self.sessions.contains_key(&open.sid) {
            let mut session = Session::new(&self.config);
            self.stamp_ngram_epoch(&mut session);
            self.sessions.insert(open.sid, session);
        }
        Ok(Flow::Continue(Some(open.sid)))
    }

    /// `Append{sid, blob_off, n, flags}` (§10.2 streaming prefill):
    /// copy `n` little-endian tokens from the SHM `blob` region into
    /// the session and prefill them through the real hybrid forward. A
    /// `STREAM` append prefills whole ≥[`STREAM_MICRO_CHUNK_TOKENS`]
    /// micro-chunks immediately — the GPU is idle while the tool
    /// streams ("most of its output is already in state") — and
    /// buffers the <256-token tail; `FINAL` closes the append by
    /// draining the tail; a flagless append prefills everything (the
    /// §2.5 legacy shape). The unprocessed tail also drains at the next
    /// `Generate` (§10.2 "only the unprocessed tail remains").
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_append(
        &mut self,
        stream: &mut UnixStream,
        append: Append,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        let sid = append.sid;
        if !self.sessions.contains_key(&sid) {
            Self::write_error(stream, 5, "append: unknown session")?;
            return Ok(Flow::Continue(current));
        }
        if append.flags & !(APPEND_STREAM | APPEND_FINAL) != 0 {
            Self::write_error(stream, 5, "append: unknown flag bits")?;
            return Ok(Flow::Continue(current));
        }
        // §3.1 governor admission: WARN/CRITICAL refuse contexts beyond
        // the level's ceiling (64k under pressure). The §10.2 stream
        // tail counts — it is content the harness already sent.
        let cap = self
            .governor
            .lock()
            .map_or(u32::MAX, |g| g.max_context_tokens());
        let current_len = self.sessions.get(&sid).map_or(0u32, |s| {
            u32::try_from(s.tokens.len() + s.pending.len()).unwrap_or(u32::MAX)
        });
        if current_len.saturating_add(append.n) > cap {
            Self::write_error(stream, 5, "append: context exceeds governor cap")?;
            return Ok(Flow::Continue(current));
        }
        let tokens = match self.read_blob_tokens(append.blob_off, append.n) {
            Ok(t) => t,
            Err(msg) => {
                Self::write_error(stream, 5, &format!("append: {msg}"))?;
                return Ok(Flow::Continue(current));
            }
        };
        if let Err(msg) = self.enqueue_append(sid, &tokens, append.flags & APPEND_STREAM != 0) {
            Self::write_error(stream, 5, &msg)?;
        }
        Ok(Flow::Continue(Some(sid)))
    }

    /// Read `n` little-endian tokens at `blob_off` from the SHM blob
    /// region (`Err` when the range leaves the mapping; empty when the
    /// blob region is unmapped).
    fn read_blob_tokens(&self, blob_off: u64, n: u32) -> Result<Vec<u32>, String> {
        let off = usize::try_from(blob_off).unwrap_or(usize::MAX);
        let n = n as usize; // u32 → usize widening
        if off > BLOB_BYTES || n > (BLOB_BYTES - off) / 4 {
            return Err("blob range out of bounds".to_string());
        }
        let Some(base) = self.shm.region_ptr(ShmRegion::Blob) else {
            return Ok(Vec::new());
        };
        Ok((0..n)
            .map(|i| {
                // SAFETY: bounds-checked against BLOB_BYTES.
                let p = unsafe { base.add(off + i * 4) };
                u32::from_le_bytes(unsafe { std::ptr::read_unaligned(p.cast::<[u8; 4]>()) })
            })
            .collect())
    }

    /// Stage an append's tokens: a STREAM append prefills whole
    /// micro-chunks now and holds the tail (§10.2); `FINAL`/flagless
    /// drains everything through the prefill and closes the stream.
    fn enqueue_append(&mut self, sid: u64, tokens: &[u32], streaming: bool) -> Result<(), String> {
        {
            let session = self
                .sessions
                .get_mut(&sid)
                .ok_or_else(|| format!("append: unknown session {sid}"))?;
            session.pending.extend_from_slice(tokens);
            session.stream_open |= streaming;
        }
        if !streaming {
            return self.drain_stream_tail(sid);
        }
        let chunk = {
            let session = self.sessions.get_mut(&sid).expect("session checked above");
            let chunk = session.pending.len() - session.pending.len() % STREAM_MICRO_CHUNK_TOKENS;
            if chunk == 0 {
                return Ok(());
            }
            session.pending.drain(..chunk).collect::<Vec<u32>>()
        };
        self.prefill_tokens(sid, &chunk)
    }

    /// Drain a session's §10.2 unprocessed tail through the real
    /// prefill and close the stream (used by `FINAL` appends,
    /// `Generate`, checkpointing, rewind and pinning).
    fn drain_stream_tail(&mut self, sid: u64) -> Result<(), String> {
        let Some(session) = self.sessions.get_mut(&sid) else {
            return Ok(());
        };
        session.stream_open = false;
        if session.pending.is_empty() {
            return Ok(());
        }
        let tail = std::mem::take(&mut session.pending);
        self.prefill_tokens(sid, &tail)
    }

    /// Stamp the round's grammar id and drain any open §10.2 stream
    /// tail — "only the unprocessed tail remains" after the streaming
    /// micro-chunks, and the decode consumes it before the first
    /// seeded step.
    fn prep_generate(&mut self, sid: u64, grammar_id: u32) -> Result<(), String> {
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.grammar_id = grammar_id;
        }
        self.drain_stream_tail(sid)
    }

    /// One seeded-sampler step (§7.5 temperature > 0): the step's
    /// failure as the round's slot failure.
    fn sampler_arm(
        &mut self,
        sid: u64,
        seed: u32,
        batch: &mut Vec<u32>,
        batch_pos: &mut u32,
        slot_dfa: u32,
    ) -> Option<String> {
        self.sampler_iteration(sid, seed, batch, batch_pos, slot_dfa)
            .err()
            .map(|e| e.to_string())
    }

    /// Publish one tree iteration's burst: consecutive `E2aSlot`s
    /// (§2.2 "One `E2aSlot` per iteration carries up to 8 committed
    /// tokens: the harness sees bursts" — the §7.3 `ExactCopy` window
    /// commits up to 16, so a larger burst publishes across slots the
    /// harness pops through to `finish`). Returns the slot failure.
    fn absorb_tree_iteration(&mut self, it: &TreeIteration, slot_dfa: u32) -> Option<String> {
        self.push_burst(&it.burst, it.finish, it.pos, slot_dfa)
            .err()
            .map(|e| e.to_string())
    }

    /// `Generate{sid, max_out, sampler, grammar_id}`: run the real
    /// decode loop through the hybrid forward — logits → grammar mask →
    /// argmax → committed token decoded by `ForwardState::decode_step`
    /// (§5.2 batch-invariant path) — batching committed tokens onto the
    /// E2A ring one `E2aSlot` per 8-token burst (§2.2). Honours `Cancel`
    /// by comparing the cancel epoch between iterations; the trailing
    /// slot carries `finish = 1`.
    ///
    /// # Errors
    /// I/O errors writing error frames.
    fn handle_generate(
        &mut self,
        stream: &mut UnixStream,
        generate: Generate,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        let sid = generate.sid;
        if !self.sessions.contains_key(&sid) {
            Self::write_error(stream, 6, "generate: unknown session")?;
            return Ok(Flow::Continue(current));
        }
        let grammar = if generate.grammar_id == 0 {
            None
        } else if let Some(g) = self.grammars.get(&generate.grammar_id) {
            Some(g.clone())
        } else {
            Self::write_error(stream, 7, "generate: unknown grammar id")?;
            return Ok(Flow::Continue(current));
        };
        if let Err(msg) = self.prep_generate(sid, generate.grammar_id) {
            Self::write_error(stream, 6, &msg)?;
            return Ok(Flow::Continue(current));
        }
        let epoch = self.cancel_epoch.load(Ordering::Relaxed);
        // §7.5 temperature-0 verification drives the burst path; the
        // seeded-sampler path keeps the sequential loop (its
        // rejection-sampling integration is a later row slice).
        let use_tree = generate.sampler == 0;
        let mut batch: Vec<u32> = Vec::new();
        let mut batch_pos = self
            .sessions
            .get(&sid)
            .map_or(0, |s| u32::try_from(s.tokens.len()).unwrap_or(u32::MAX));
        let mut pending_seed: Option<u32> = None;
        let mut generated = 0u32;
        let mut failure: Option<String> = None;
        // A mid-round finish terminator (§9 grammar exhaustion) must
        // not double-push, or the next round pops it first.
        let mut round_finished = false;
        while generated < generate.max_out {
            if self.cancel_epoch.load(Ordering::Relaxed) != epoch {
                break;
            }
            // §8.5: a long generate round still hits the periodic
            // checkpoint tick (cheap Instant check; at most one enqueue
            // per interval).
            self.maybe_periodic_checkpoints();
            let iter_start = Instant::now();
            let first = pending_seed.is_none();
            // §7.3 "root = last committed token": each seed is the
            // previous correction; the first is the prompt tail's
            // masked argmax (the pre-tree path).
            let seed = match self.iteration_seed(
                sid,
                grammar.as_ref(),
                generate.sampler,
                &mut pending_seed,
            ) {
                Ok(Some(t)) => t,
                // §9 dead end before the first decision: the round ends
                // at the (empty) finish terminator.
                Ok(None) => break,
                Err(msg) => {
                    failure = Some(msg);
                    break;
                }
            };
            // §5.2 decode + commit, pre-step staging captured first (§6.2).
            let (seed_dfa, pre_step) = match self.commit_decode_step(sid, seed, grammar.as_ref()) {
                Ok(out) => out,
                Err(msg) => {
                    failure = Some(msg);
                    break;
                }
            };
            // §6.2 engram gather + (macOS) two-CB iteration for the
            // seed — the tail armed at the decision's `d_mtp` mirror
            // (§7.2 source-2 `CB_B` tail).
            let mtp_depth = self.plan_mtp_depth(sid);
            self.publish_forwarded(sid, &pre_step, mtp_depth);
            let failure_slot = if use_tree {
                let remaining = usize::try_from(generate.max_out - generated).unwrap_or(usize::MAX);
                match self.tree_iteration(sid, grammar.as_ref(), seed, first, remaining) {
                    Ok(it) => {
                        generated += u32::try_from(it.burst.len()).unwrap_or(u32::MAX);
                        round_finished |= it.finish;
                        let push_failure = self.absorb_tree_iteration(&it, it.dfa_state);
                        pending_seed = it.next_seed;
                        push_failure
                    }
                    Err(msg) => Some(msg),
                }
            } else {
                generated += 1;
                self.sampler_arm(sid, seed, &mut batch, &mut batch_pos, seed_dfa)
            };
            if let Some(msg) = failure_slot {
                failure = Some(msg);
                break;
            }
            if round_finished {
                break;
            }
            self.observe_iteration_thermal(iter_start.elapsed().as_secs_f32() * 1_000.0);
        }
        // The last burst's correction was reported but not forwarded
        // (it seeds an iteration that never runs at `max_out`): commit
        // it through the real forward so the session state matches the
        // reported stream — the §7.3 "root = last committed token"
        // invariant every later round, checkpoint and fork relies on
        // (one routing event per (layer, token), §12 Days 4–8).
        if failure.is_none()
            && let Some(corr) = pending_seed
            && let Err(msg) = self.commit_trailing_seed(sid, corr, grammar.as_ref())
        {
            failure = Some(msg);
        }
        if failure.is_none()
            && !round_finished
            && let Err(e) = self.push_round_terminator(sid, use_tree, &mut batch, batch_pos)
        {
            failure = Some(e.to_string());
        }
        if let Some(msg) = failure {
            Self::write_error(stream, 6, &msg)?;
            return Ok(Flow::Continue(Some(sid)));
        }
        // §8.4: one T2 checkpoint at every turn end (ring of 6) — the
        // round's finish terminator is the turn boundary, and the state
        // above carries the trailing correction commit (the §7.3
        // "root = last committed token" invariant the checkpoint
        // captures).
        self.record_turn_checkpoint(sid);
        Ok(Flow::Continue(Some(sid)))
    }

    /// Commit the round's trailing correction through the real forward:
    /// this commit only restores the §7.3 "root = last committed token"
    /// state invariant — the next round's tree drafts from its own
    /// seed's hidden, so the two-CB tail stays disarmed here.
    fn commit_trailing_seed(
        &mut self,
        sid: u64,
        corr: u32,
        grammar: Option<&Arc<TokenDfa>>,
    ) -> Result<(), String> {
        match self.commit_decode_step(sid, corr, grammar) {
            Ok((_dfa, pre_step)) => {
                self.publish_forwarded(sid, &pre_step, 0);
                Ok(())
            }
            Err(msg) => Err(msg),
        }
    }

    /// §3.1 thermal governor input: the 60 s EMA of ms/iteration vs.
    /// the calibrated baseline.
    fn observe_iteration_thermal(&mut self, iteration_ms: f32) {
        if let Ok(mut gov) = self.governor.lock() {
            gov.observe_iteration_ms(iteration_ms);
        }
    }

    /// Take the session's T2 turn checkpoint (§8.4): the committed
    /// forward state, token position, grammar cursor and post-stack
    /// hidden, newest-first in the [`TURN_CHECKPOINT_RING`] ring.
    fn record_turn_checkpoint(&mut self, sid: u64) {
        let Some(session) = self.sessions.get_mut(&sid) else {
            return;
        };
        let ckpt = TurnCheckpoint {
            capture: session.fs.capture(),
            tokens_len: u32::try_from(session.tokens.len()).unwrap_or(u32::MAX),
            dfa_state: session.dfa_state,
            last_hidden: session.last_hidden.clone(),
        };
        session.turn_ckpts.push_front(ckpt);
        while session.turn_ckpts.len() > TURN_CHECKPOINT_RING {
            session.turn_ckpts.pop_back();
        }
    }

    /// `PinPrefix{tier, parent_snapshot, blob_off, n}` (§2.5): `n = 0`
    /// snapshots the current session at the requested tier, keyed by
    /// the content hash of its token chain (§8.5); `n > 0` pins the
    /// blob-carried prefix itself. Replies with `PrefixPinned`.
    ///
    /// # Errors
    /// I/O errors writing error/reply frames.
    fn handle_pin_prefix(
        &mut self,
        stream: &mut UnixStream,
        pin: PinPrefix,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        let Some(sid) = current else {
            Self::write_error(stream, 8, "pin_prefix: no open session")?;
            return Ok(Flow::Continue(current));
        };
        let tier = match pin.tier {
            0 => Tier::T0,
            1 => Tier::T1,
            2 => Tier::T2,
            other => {
                Self::write_error(stream, 10, &format!("pin_prefix: bad tier {other}"))?;
                return Ok(Flow::Continue(current));
            }
        };
        // The pinned parent chains (§8.2 "T1 … chained on T0"): a
        // non-zero `parent_snapshot` prefixes the pinned snapshot's
        // id — the first 8 bytes of the parent's content key.
        let parent = (pin.parent_snapshot != 0).then(|| {
            let mut id = [0u8; 32];
            id[..8].copy_from_slice(&pin.parent_snapshot.to_le_bytes());
            SnapshotId(id)
        });
        // §2.5 `PinPrefix{tier, parent_snapshot, blob_off, n}`: `n > 0`
        // pins the blob prefix itself — the harness re-pins a T0/T1
        // span (system prompt, repo file) without a session around it.
        // Already-pinned prefixes reuse the stored snapshot (§8.2 "T1 …
        // refreshed … without re-prefilling T0"); a new prefix prefills
        // through the real forward once and reports the real time.
        if pin.n > 0 {
            let tokens = match self.read_blob_tokens(pin.blob_off, pin.n) {
                Ok(t) => t,
                Err(msg) => {
                    Self::write_error(stream, 10, &format!("pin_prefix: {msg}"))?;
                    return Ok(Flow::Continue(current));
                }
            };
            let key = snapshot_key(&self.config_hash, &tokens);
            let (state_bytes, kv_blocks, prefill_ms) = match self.pin_blob_prefix(&tokens, tier) {
                Ok(v) => v,
                Err(msg) => {
                    Self::write_error(stream, 10, &format!("pin_prefix: {msg}"))?;
                    return Ok(Flow::Continue(current));
                }
            };
            if let Some(snap) = self.snapshots.get_mut(&key) {
                snap.parent.clone_from(&parent);
            }
            let pinned = PrefixPinned::new(key, state_bytes, kv_blocks, prefill_ms);
            stream.write_all(&frame_bytes(&pinned))?;
            return Ok(Flow::Continue(current));
        }
        if let Err(msg) = self.drain_stream_tail(sid) {
            Self::write_error(stream, 10, &format!("pin_prefix stream tail: {msg}"))?;
            return Ok(Flow::Continue(current));
        }
        let pin_tokens = self
            .sessions
            .get(&sid)
            .map_or_else(Vec::new, |s| s.tokens.clone());
        let Some(session) = self.sessions.get(&sid) else {
            Self::write_error(stream, 8, "pin_prefix: session gone")?;
            return Ok(Flow::Continue(current));
        };
        let mut snap = self.build_snapshot(session, tier);
        snap.parent.clone_from(&parent);
        let key = snapshot_key(&self.config_hash, &pin_tokens);
        let state_bytes = u64::try_from(snap.gdn_state.data.len() * 4).unwrap_or(u64::MAX);
        let kv_blocks = self
            .sessions
            .get(&sid)
            .map_or(0, |s| u64::try_from(s.fs.kv_page_count()).unwrap_or(0));
        self.snapshots.insert(key, snap);
        let pinned = PrefixPinned::new(key, state_bytes, kv_blocks, 0);
        stream.write_all(&frame_bytes(&pinned))?;
        Ok(Flow::Continue(current))
    }

    /// Pin a blob-carried prefix at `tier`: keyed by its content hash,
    /// prefilled through the real forward the first time (the §2.5
    /// `prefill_ms` reply field is the measured prefill), reused from
    /// the snapshot store on a re-pin. Returns
    /// `(state_bytes, kv_blocks, prefill_ms)` for the `PrefixPinned`
    /// reply.
    fn pin_blob_prefix(&mut self, tokens: &[u32], tier: Tier) -> Result<(u64, u64, u64), String> {
        let key = snapshot_key(&self.config_hash, tokens);
        if self.snapshots.contains_key(&key) {
            // §8.2: an already-pinned prefix refreshes without
            // re-prefilling.
            return Ok((0, 0, 0));
        }
        let start = Instant::now();
        let mut scratch = Session::new(&self.config);
        let hiddens = scratch
            .fs
            .prefill(&self.weights, tokens, Some(&mut scratch.trace))
            .map_err(|e| format!("pin prefill: {e}"))?;
        if let Some(h) = hiddens.last() {
            scratch.last_hidden.clone_from(h);
        }
        scratch.tokens = tokens.to_vec();
        // The pinned span is the §7.2 (a) Tier 0/1 content the
        // exact-copy trigger indexes against.
        if scratch.ngram_bulk_insert(0, scratch.tokens.len()).is_err() {
            self.ngram_errors += 1;
        }
        scratch.tier_spans.push((0, scratch.tokens.len()));
        let snap = self.build_snapshot(&scratch, tier);
        let state_bytes = u64::try_from(snap.gdn_state.data.len() * 4).unwrap_or(u64::MAX);
        let kv_blocks = u64::try_from(scratch.fs.kv_page_count()).unwrap_or(0);
        let prefill_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.snapshots.insert(key, snap);
        Ok((state_bytes, kv_blocks, prefill_ms))
    }

    /// `Checkpoint{sid}`: persist the session as a v3 `.kpfx` to
    /// `<checkpoint_dir>/snap-<sid>.kpfx` via the T5 thread (§8.5) —
    /// the page-copy restore block carries the live KV pages, so a
    /// restart adopts the state through
    /// [`ForwardState::try_resume`] without replaying the chain. Any
    /// open §10.2 stream tail drains first: the checkpoint covers
    /// every token the harness sent.
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_checkpoint(&mut self, stream: &mut UnixStream, ckpt: Checkpoint) -> io::Result<Flow> {
        if let Err(msg) = self.drain_stream_tail(ckpt.sid) {
            Self::write_error(stream, 9, &format!("checkpoint stream tail: {msg}"))?;
            return Ok(Flow::Continue(None));
        }
        let Some(session) = self.sessions.get(&ckpt.sid) else {
            Self::write_error(stream, 9, "checkpoint: unknown session")?;
            return Ok(Flow::Continue(None));
        };
        let snap = self.build_snapshot(session, Tier::T1);
        let restore = Self::build_restore_capture(session);
        let tokens = session.tokens.clone();
        let path = self
            .checkpoint_dir
            .join(format!("snap-{:016x}.kpfx", ckpt.sid));
        let path_string = path.to_string_lossy().into_owned();
        if let Err(e) = self
            .threads
            .persist(path_string.clone(), snap, tokens, Some(restore))
        {
            self.checkpoint_errors += 1;
            Self::write_error(stream, 7, &format!("checkpoint failed: {e}"))?;
        }
        // §8.4/§3.1: the daemon's retained checkpoint set is a ring the
        // governor trims under pressure (oldest file deleted first).
        self.checkpoint_paths.retain(|(s, _)| *s != ckpt.sid);
        self.checkpoint_paths.push_back((ckpt.sid, path_string));
        let ring_cap = self
            .governor
            .lock()
            .map_or(usize::MAX, |g| g.checkpoint_ring());
        self.trim_checkpoints(ring_cap);
        Ok(Flow::Continue(None))
    }

    /// The §8.5 page-copy restore block for a session's live state:
    /// per-layer GDN slices, raw Q8 KV pages, `kv_len`/`pos`, the
    /// post-stack hidden, and the session's n-gram index fragment
    /// (nonzero slot→entry pairs, ascending slot order).
    fn build_restore_capture(session: &Session) -> RestoreCapture {
        let cap = session.fs.capture();
        let ngram_fragment = session
            .ngram_table
            .iter()
            .enumerate()
            .filter(|(_, entry)| **entry != 0)
            .map(|(i, entry)| (u32::try_from(i).unwrap_or(u32::MAX), *entry))
            .collect();
        RestoreCapture {
            gdn_layers: cap.gdn_states,
            gdn_state_f16: session.fs.config().gdn_state_f16,
            kv_pages: cap.kv_pages,
            kv_len: cap.kv_len,
            pos: cap.pos,
            last_hidden: session.last_hidden.clone(),
            ngram_fragment,
        }
    }

    /// `Restore{path}`: load a `.kpfx` snapshot, verify its config hash,
    /// and queue it (state + replayable token chain) for adoption by the
    /// next `OpenSession` (§8.5).
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_restore(&mut self, stream: &mut UnixStream, restore: Restore) -> io::Result<Flow> {
        let len = (restore.path_len as usize).min(restore.path.len());
        let path = String::from_utf8_lossy(&restore.path[..len])
            .trim_matches('\0')
            .to_string();
        match load_snapshot(std::path::Path::new(&path)) {
            Ok(loaded) => {
                let hash = loaded.snapshot.config_hash;
                if hash != [0u8; 32] && hash != self.config_hash {
                    Self::write_error(stream, 11, "restore: config hash mismatch")?;
                } else {
                    self.restored.push(loaded);
                }
            }
            Err(e) => {
                Self::write_error(stream, 8, &format!("restore failed: {e}"))?;
            }
        }
        Ok(Flow::Continue(None))
    }

    /// `Fork{src, dst}`: clone the session (forward state captured and
    /// resumed as independent page copies — the plan's `CoW` sharing is a
    /// GPU-memory optimization, §8.4) and make the branch current.
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_fork(
        &mut self,
        stream: &mut UnixStream,
        fork: Fork,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        let cloned = self.sessions.get(&fork.src).map(|src| Session {
            tokens: src.tokens.clone(),
            fs: ForwardState::resume(&self.config, &src.fs.capture()),
            trace: src.trace.clone(),
            dfa_state: src.dfa_state,
            grammar_id: src.grammar_id,
            last_hidden: src.last_hidden.clone(),
            ngram_table: src.ngram_table.clone(),
            last_draft: src.last_draft.clone(),
            draft_queries: src.draft_queries,
            tree_queries: src.tree_queries,
            last_accepted_depth: src.last_accepted_depth,
            max_accepted_depth: src.max_accepted_depth,
            ngram_epoch: src.ngram_epoch,
            m_est: src.m_est,
            gpu_iterations: src.gpu_iterations,
            tier_spans: src.tier_spans.clone(),
            alpha_ngram: src.alpha_ngram.clone(),
            exact_copy_queries: src.exact_copy_queries,
            window_picks: src.window_picks,
            last_pick: src.last_pick,
            alpha_mtp: src.alpha_mtp.clone(),
            mtp_observations: src.mtp_observations,
            mtp_drafts: src.mtp_drafts,
            accept_history: src.accept_history.clone(),
            pruned_nodes: src.pruned_nodes,
            forced_picks: src.forced_picks,
            // The branch starts at the source's committed state: no
            // open §10.2 stream and no pending tail of its own (the
            // source's tail stays with the source). The §8.4 turn
            // checkpoints are valid ancestors for the branch.
            stream_open: false,
            pending: Vec::new(),
            turn_ckpts: src.turn_ckpts.clone(),
        });
        if let Some(mut session) = cloned {
            // A fresh session id: the device mirror re-seeds for it on
            // the first iteration (the epoch inherits the source's —
            // the table content is a faithful clone of it).
            self.stamp_ngram_epoch(&mut session);
            self.sessions.insert(fork.dst, session);
            return Ok(Flow::Continue(Some(fork.dst)));
        }
        Self::write_error(stream, 12, "fork: unknown session")?;
        Ok(Flow::Continue(current))
    }

    /// `Rewind{sid, to_pos}` (§8.4): restore the nearest checkpoint ≤
    /// `to_pos` — the §8.2/§8.4 T2 turn-checkpoint ring first (state
    /// adopt via [`ForwardState::resume`], no forward replay, then
    /// re-prefill only the gap "≤ one turn") — and fall back to the
    /// full chain replay when no checkpoint covers the cut. Any open
    /// §10.2 stream tail drains first: sent content enters the
    /// committed state the rewind truncates.
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_rewind(
        &mut self,
        stream: &mut UnixStream,
        rewind: Rewind,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        if self.sessions.get_mut(&rewind.sid).is_none() {
            Self::write_error(stream, 13, "rewind: unknown session")?;
            return Ok(Flow::Continue(current));
        }
        if let Err(msg) = self.drain_stream_tail(rewind.sid) {
            Self::write_error(stream, 13, &format!("rewind stream tail: {msg}"))?;
            return Ok(Flow::Continue(current));
        }
        let plan = self.sessions.get(&rewind.sid).map(|s| {
            let to = usize::try_from(rewind.to_pos)
                .unwrap_or(usize::MAX)
                .min(s.tokens.len());
            (s.tokens[..to].to_vec(), s.grammar_id)
        });
        let Some((retained, grammar_id)) = plan else {
            return Ok(Flow::Continue(current));
        };
        // §8.4 "restores the nearest checkpoint ≤ to_pos": newest-first
        // ring scan for the first turn checkpoint that covers the cut.
        let ckpt = self
            .sessions
            .get(&rewind.sid)
            .and_then(|s| {
                let to_u32 = u32::try_from(retained.len()).unwrap_or(u32::MAX);
                s.turn_ckpts.iter().find(|c| c.tokens_len <= to_u32)
            })
            .cloned();
        if let Some(ckpt) = ckpt {
            match self.rewind_via_checkpoint(rewind.sid, &ckpt, &retained, grammar_id) {
                Ok(()) => {
                    self.turn_ckpt_restores += 1;
                    return Ok(Flow::Continue(current));
                }
                Err(msg) => {
                    Self::write_error(stream, 13, &msg)?;
                    return Ok(Flow::Continue(current));
                }
            }
        }
        let grammar = (grammar_id != 0)
            .then(|| self.grammars.get(&grammar_id).cloned())
            .flatten();
        let mut fresh = Session::new(&self.config);
        match fresh
            .fs
            .prefill(&self.weights, &retained, Some(&mut fresh.trace))
        {
            Ok(hiddens) => {
                if let Some(h) = hiddens.last() {
                    fresh.last_hidden.clone_from(h);
                }
                fresh.tokens = retained;
                // §7.2 (a): the retained chain re-enters the n-gram
                // index (same drop-on-full contract as prefill).
                let len = fresh.tokens.len();
                if fresh.ngram_bulk_insert(0, len).is_err() {
                    self.ngram_errors += 1;
                }
                let mut state = 0u32;
                if let Some(dfa) = &grammar {
                    for &token in &fresh.tokens {
                        state = dfa
                            .step(state as usize, token)
                            .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
                    }
                }
                fresh.dfa_state = state;
                fresh.grammar_id = grammar_id;
                self.stamp_ngram_epoch(&mut fresh);
                if let Some(session) = self.sessions.get_mut(&rewind.sid) {
                    *session = fresh;
                }
            }
            Err(e) => {
                Self::write_error(stream, 13, &format!("rewind replay: {e}"))?;
            }
        }
        Ok(Flow::Continue(current))
    }

    /// Adopt a T2 turn checkpoint for `sid` and re-prefill the gap
    /// (§8.4: truncate KV at the checkpoint, replay only the gap —
    /// "≤ one turn"). The n-gram index rebuilds over the retained chain
    /// (checkpoint span + gap), the DFA cursor re-steps the gap, and a
    /// fresh n-gram epoch re-seeds the device mirror.
    fn rewind_via_checkpoint(
        &mut self,
        sid: u64,
        ckpt: &TurnCheckpoint,
        retained: &[u32],
        grammar_id: u32,
    ) -> Result<(), String> {
        let ck_len = usize::try_from(ckpt.tokens_len).unwrap_or(usize::MAX);
        if ck_len > retained.len() {
            return Err("rewind checkpoint beyond the retained chain".to_string());
        }
        let gap = retained[ck_len..].to_vec();
        let mut fresh = Session::new(&self.config);
        fresh.fs = ForwardState::resume(&self.config, &ckpt.capture);
        if gap.is_empty() {
            fresh.last_hidden.clone_from(&ckpt.last_hidden);
        } else {
            let hiddens = fresh
                .fs
                .prefill(&self.weights, &gap, Some(&mut fresh.trace))
                .map_err(|e| format!("rewind gap prefill: {e}"))?;
            if let Some(h) = hiddens.last() {
                fresh.last_hidden.clone_from(h);
            }
        }
        fresh.tokens = retained.to_vec();
        // §7.2 (a): the retained chain re-enters a fresh n-gram index —
        // the checkpoint's span first, then the gap (same drop-on-full
        // contract as the prefill path).
        if fresh.ngram_bulk_insert(0, ck_len).is_err() {
            self.ngram_errors += 1;
        }
        if !gap.is_empty() && fresh.ngram_bulk_insert(ck_len, fresh.tokens.len()).is_err() {
            self.ngram_errors += 1;
        }
        let mut state = ckpt.dfa_state;
        if grammar_id != 0
            && let Some(dfa) = self.grammars.get(&grammar_id)
        {
            for &token in &gap {
                state = dfa
                    .step(state as usize, token)
                    .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
            }
        } else {
            state = 0;
        }
        fresh.dfa_state = state;
        fresh.grammar_id = grammar_id;
        // The old branch's turn checkpoints do not carry over: the ring
        // belongs to the rebuilt session (§8.4 branches accumulate
        // their own turn ends).
        self.stamp_ngram_epoch(&mut fresh);
        if let Some(session) = self.sessions.get_mut(&sid) {
            *session = fresh;
        }
        Ok(())
    }

    /// `Stats`: pending E2A ring depth, committed token totals, and the
    /// push counter, over one reply frame.
    ///
    /// # Errors
    /// I/O errors writing the reply frame.
    fn handle_stats(&mut self, stream: &mut UnixStream) -> io::Result<()> {
        let pending = {
            let ptr = self
                .shm
                .region_ptr(ShmRegion::E2aRing)
                .unwrap_or(std::ptr::null_mut());
            if ptr.is_null() {
                0
            } else {
                // SAFETY: header at region base.
                let header = unsafe { &*ptr.cast::<RingHeader>() };
                let head = header.head.load(Ordering::Relaxed);
                let tail = header.tail.load(Ordering::Relaxed);
                head.wrapping_sub(tail)
            }
        };
        let committed: u64 = self
            .sessions
            .values()
            .map(|s| u64::try_from(s.tokens.len()).unwrap_or(0))
            .sum();
        let mut stats = Stats::new();
        stats.pending_tokens = pending;
        stats.committed_tokens = committed;
        stats.total_pushes = self.e2a_seq;
        stream.write_all(&frame_bytes(&stats))
    }

    /// `DropSnapshot{sid}`: drop snapshots whose content key encodes the
    /// given session id in its first 8 bytes.
    fn handle_drop_snapshot(&mut self, drop_snap: DropSnapshot) {
        let target = drop_snap.sid.to_le_bytes();
        self.snapshots.retain(|key, _| key[..8] != target);
    }

    /// Accept connections until Shutdown (or listener error).
    ///
    /// # Errors
    /// Listener accept errors other than `Interrupted`.
    pub fn serve_listener(&mut self, listener: &UnixListener) -> io::Result<()> {
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    if self.serve_one_connection(stream)? {
                        return Ok(());
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        // SAFETY: shm_fd was returned by create_and_unlink_named_with_fd
        // and is owned solely by this Daemon.
        unsafe {
            libc::close(self.shm_fd);
        }
        self.shm_fd = -1;
    }
}
