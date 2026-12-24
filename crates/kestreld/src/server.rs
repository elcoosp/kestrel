//! kestreld server: control-socket listener, frame dispatch (§2.5/§10.2),
//! worker threads (§1: T1 gap/mask, T4 heartbeat, T5 persistence) and a
//! generation loop driving the real hybrid forward
//! (`kestrel_core::forward`: chunked GDN prefill §10.1, sparse QSA
//! attention §5.5, top-k `MoE` with per-layer routing traces, `lm_head`
//! logits with grammar masking §9). T0 (submission) is the serve loop
//! and T3 (executor) the inline generation steps; on GPU hosts the
//! generation loop additionally drives the §6 two-command-buffer
//! iteration lifecycle (`kestrel_metal::two_cb`: static ICBs +
//! argument buffers + `MTLSharedEvent`) — `CB_A` the model graph's
//! first dispatch chain (Days 9–12 slice 3): the §5.7 `embed` of the
//! committed token staged into the §6 GPU tokens buffer, then the
//! layer-0 router projection over the GPU embed output (§5.1 barrier),
//! `CB_B` the §5.3 expert-major `route_select_sort` over the token's
//! real routing selections, whose unique-expert counts feed the
//! session's §7.4 `m_est` EMA. The GPU embed/logit/sort outputs are
//! verified against the CPU oracles per iteration (fail-open). The T2
//! engram-gather thread joins the worker set with the §4.3 Engram
//! tier; the retired synthetic gather fed hash scores, not the
//! forward.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use kestrel_core::{
    ForwardState, LoadedSnapshot, ModelConfig, ModelWeights, PageId, RoutingTraceRecorder,
    Snapshot, Tier, load_snapshot, save_snapshot, snapshot_key,
};
use kestrel_grammar::{MaskCache, TokenDfa};
use kestrel_metal::EventSignal;
#[cfg(target_os = "macos")]
use kestrel_metal::two_cb::{EmbedParams, IterationFrame, SortParams, TwoCbLoop};
#[cfg(target_os = "macos")]
use kestrel_metal::{GpuBuffer, IndirectCommand, MetalRuntime};
use kestrel_shm::protocol::{
    Append, Checkpoint, DropSnapshot, Error as ErrorFrame, Fork, Generate, Hello, HelloAck,
    KIND_APPEND, KIND_CANCEL, KIND_CHECKPOINT, KIND_DROP_SNAPSHOT, KIND_ERROR, KIND_FORK,
    KIND_GENERATE, KIND_HELLO, KIND_OPEN_SESSION, KIND_PIN_PREFIX, KIND_RESTORE, KIND_REWIND,
    KIND_SHUTDOWN, KIND_STATS, OpenSession, PinPrefix, PrefixPinned, Restore, Rewind, Stats,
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
}

impl DaemonConfigFile {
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

/// One client session: token history, the real hybrid forward state
/// (GDN layers + paged Q8 KV + routing traces), grammar cursor, RNG,
/// and the §7.4 `m_est` EMA the two-CB loop's unique-expert counts
/// feed.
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
    /// §7.4 `m_est`: EMA of the observed unique-expert counts `U` the
    /// GPU `route_select_sort` reports per two-CB iteration.
    m_est: f32,
    /// Committed two-CB iterations whose `U` landed in `m_est`.
    gpu_iterations: u64,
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
            m_est: 0.0,
            gpu_iterations: 0,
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
}

// Worker threads (§1): T1 gap (mask rows via LRU cache + §6.2 event
// signals), T4 heartbeat, T5 persistence. Each owns its channel
// receiver and exits when the sender is dropped or shutdown is set.
// (T2 engram gather joins the worker set with the §4.3 Engram tier —
// see the module docs.)
enum GapRequest {
    /// Grammar mask row for a DFA state (§9 mask cache).
    Mask(Arc<TokenDfa>, u32, mpsc::Sender<Vec<u64>>),
    /// §6.2: the generation thread staged the iteration's args —
    /// signal the two-CB gating event `E` at `value` (macOS only; no
    /// shared event exists without a Metal device).
    #[cfg(target_os = "macos")]
    Signal(u64),
}

type PersistRequest = (String, Snapshot, Vec<u32>, mpsc::Sender<Result<(), String>>);

struct DaemonThreads {
    gap_tx: Option<mpsc::Sender<GapRequest>>,
    persist_tx: Option<mpsc::Sender<PersistRequest>>,
    shutdown: Arc<AtomicBool>,
    heartbeat: Arc<AtomicU64>,
    joins: Vec<std::thread::JoinHandle<()>>,
}

impl DaemonThreads {
    fn spawn(event_signal: Option<EventSignal>) -> Self {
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
                                    // signals E; CB_B's encodeWaitForEvent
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
                                Ok((path, snap, tokens, reply)) => {
                                    let res =
                                        save_snapshot(std::path::Path::new(&path), &snap, &tokens)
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
                        while !stop.load(Ordering::Relaxed) {
                            hb.fetch_add(1, Ordering::Relaxed);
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

    fn persist(&self, path: String, snap: Snapshot, tokens: Vec<u32>) -> Result<(), String> {
        let tx = self
            .persist_tx
            .as_ref()
            .ok_or_else(|| "persist thread gone".to_string())?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send((path, snap, tokens, reply_tx))
            .map_err(|e| e.to_string())?;
        reply_rx.recv().map_err(|e| e.to_string())?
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
/// GPU dispatch). `CB_A` executes the first real dispatch chain of the
/// model graph (Days 9–12 slice 3): the §5.7 `embed` of the committed
/// token — staged into a GPU tokens buffer, §6 "consumes the next
/// window's tokens from a GPU buffer" — followed (§5.1 barrier) by the
/// layer-0 router projection consuming the GPU embed output. `CB_B`
/// executes the §5.3 expert-major `route_select_sort` over the
/// committed token's real routing selections, staged into GPU buffers
/// per iteration. The loop's unique-expert count `U` feeds the
/// session's §7.4 `m_est` EMA, and the GPU embed output is verified
/// bitwise against the CPU forward's embedding row (fail-open).
/// Off macOS — or without a Metal device — the daemon serves the CPU
/// forward path only ([`Daemon::gpu`] is `None`); any GPU failure
/// latches the loop off (`gpu_errors`).
#[cfg(target_os = "macos")]
struct GpuLoop {
    two_cb: TwoCbLoop,
    /// Staged `(expert, node, weight)` selections (one node, `top_k`).
    sel_buf: GpuBuffer,
    /// Expert-major output rows `(n_experts + 1) × 1` (verified against
    /// the CPU oracle per iteration).
    rows_buf: GpuBuffer,
    /// Per-expert member counts (verified against the CPU oracle).
    counts_buf: GpuBuffer,
    /// In-kernel reduced unique-expert union `U` (§7.1).
    summary_buf: GpuBuffer,
    /// Staged committed token ids (one per node; §6 GPU tokens buffer).
    token_buf: GpuBuffer,
    /// `CB_A`'s embed output (`node_count × d_model` f32) — the router
    /// GEMV's input and the bitwise verification target.
    hidden_buf: GpuBuffer,
    /// `CB_A`'s router-logit output (`n_experts` f32; verified against the
    /// CPU dense GEMV over the CPU embedding row).
    logits_buf: GpuBuffer,
    /// ICB-bound weight buffers (embed table + layer-0 router) kept
    /// alive for the loop's lifetime — the static ICB slots reference
    /// them, so they must outlive every submitted iteration.
    _weights_keepalive: Vec<GpuBuffer>,
    n_experts: usize,
    top_k: usize,
    d_model: usize,
    vocab: usize,
    /// Staged decode-window width `W` (§7.3; 1 node while the daemon
    /// commits one token per iteration — the buffer geometry is
    /// parameterized so a later slice widens the window).
    nodes: usize,
    /// Monotonic `E`/`E'` value for the next iteration (starts at 1).
    next_value: u64,
    /// The owning runtime — kept alive last (device/queue/library).
    rt: MetalRuntime,
}

/// Per-iteration GPU-side output verification (the fail-open contract):
/// every committed iteration's outputs are checked against the CPU
/// oracles before they influence any controller statistic.
#[cfg(target_os = "macos")]
impl GpuLoop {
    /// Verify `CB_A`'s embed output bitwise against the CPU embedding row
    /// of `token`, `CB_A`'s router logits against the CPU dense GEMV over
    /// that row, and `CB_B`'s expert-major sort against the CPU oracle
    /// over the staged `sel_bytes` (counts, members, union). Returns the
    /// GPU's unique-expert union `U` on success.
    ///
    /// # Errors
    /// A descriptive mismatch message — the caller latches the loop off
    /// (fail-open; the CPU forward path continues).
    fn verify_outputs(
        &self,
        weights: &ModelWeights,
        token: u32,
        params: &SortParams,
        sel_bytes: &[u8],
    ) -> Result<u32, String> {
        // 1: the embed dispatch is a pure table-row copy — bitwise.
        let row = weights
            .embed
            .row(usize::try_from(token).unwrap_or(usize::MAX));
        let gpu_embed = self.rt.read_f32s(&self.hidden_buf, self.d_model);
        for (i, (&g, &e)) in gpu_embed.iter().zip(row).enumerate() {
            if g.to_bits() != e.to_bits() {
                return Err(format!(
                    "two-cb embed mismatch at dim {i}: gpu {g} vs cpu {e}"
                ));
            }
        }
        // 2: the router logits over the GPU embed output vs the CPU
        // dense GEMV over the CPU embedding row (reassociation tolerance).
        let gpu_logits = self.rt.read_f32s(&self.logits_buf, self.n_experts);
        let want = kestrel_metal::cpu_ref::dense_gemv_cpu(
            &weights.layers.first().expect("layer 0").moe.router.data,
            self.n_experts,
            self.d_model,
            row,
        );
        for (i, (&g, &w)) in gpu_logits.iter().zip(&want).enumerate() {
            if (g - w).abs() > 1e-2 {
                return Err(format!(
                    "two-cb router logit {i} mismatch: gpu {g} vs cpu {w}"
                ));
            }
        }
        // 3: the expert-major sort vs the CPU oracle (counts, members,
        // union) — the same contract the kernel tests pin.
        let staged_sels: Vec<kestrel_metal::RouteSel> = (0..self.nodes * self.top_k)
            .map(|i| {
                let o = i * 12;
                kestrel_metal::RouteSel {
                    expert: u32::from_le_bytes(sel_bytes[o..o + 4].try_into().expect("sel expert")),
                    node: u32::from_le_bytes(sel_bytes[o + 4..o + 8].try_into().expect("sel node")),
                    weight: f32::from_le_bytes(
                        sel_bytes[o + 8..o + 12].try_into().expect("sel weight"),
                    ),
                }
            })
            .collect();
        let mut oracle_rows = vec![
            kestrel_metal::RouteMember {
                node: 0,
                weight: 0.0
            };
            (self.n_experts + 1) * self.nodes
        ];
        let mut oracle_counts = vec![0u32; self.n_experts + 1];
        let mut oracle_unique = 0u32;
        kestrel_metal::cpu_ref::route_select_sort_cpu(
            &staged_sels,
            params,
            &mut oracle_rows,
            &mut oracle_counts,
            &mut oracle_unique,
        );
        let gpu_counts = self.rt.read_u32s(&self.counts_buf, self.n_experts + 1);
        if gpu_counts != oracle_counts {
            return Err(format!(
                "two-cb sort counts mismatch: gpu {gpu_counts:?} vs oracle {oracle_counts:?}"
            ));
        }
        let gpu_members = self
            .rt
            .read_u32s(&self.rows_buf, (self.n_experts + 1) * self.nodes * 2);
        for (slot, count) in oracle_counts.iter().enumerate() {
            for k in 0..*count as usize {
                let idx = (slot * self.nodes + k) * 2;
                let node = gpu_members[idx];
                let weight = f32::from_bits(gpu_members[idx + 1]);
                let want = &oracle_rows[slot * self.nodes + k];
                if node != want.node || (weight - want.weight).abs() > 1e-6 {
                    return Err(format!(
                        "two-cb sort member (slot {slot}, k {k}) mismatch: gpu ({node}, {weight}) vs oracle ({}, {})",
                        want.node, want.weight
                    ));
                }
            }
        }
        let unique = self.rt.read_u32s(&self.summary_buf, 1)[0];
        if usize::try_from(unique).unwrap_or(0) != usize::try_from(oracle_unique).unwrap_or(0) {
            return Err(format!(
                "two-cb unique-expert union mismatch: gpu {unique} vs oracle {oracle_unique}"
            ));
        }
        Ok(unique)
    }
}

/// Off macOS no Metal device exists; the daemon never builds a loop
/// and the CPU forward path serves everything.
#[cfg(not(target_os = "macos"))]
struct GpuLoop;

/// Build the §6 two-CB loop for the daemon (macOS + device present):
/// `CB_A` = the model graph's first two dispatches — the §5.7 `embed` of
/// the committed token (argument-buffer params at Frame offset 36),
/// then (§5.1 barrier) the layer-0 router projection whose input is the
/// GPU embed output; `CB_B` = the expert-major sort whose params come
/// from the argument buffer (offset 4). Returns the loop plus the `E`
/// signal handle for the T1 gap thread.
#[cfg(target_os = "macos")]
fn build_gpu_loop(config: &ModelConfig, weights: &ModelWeights) -> Option<(GpuLoop, EventSignal)> {
    let rt = MetalRuntime::new().ok()?;
    let n_experts = config.n_experts;
    let top_k = config.top_k;
    let d_model = config.d_model;
    let vocab = config.vocab;
    // §5.3's sort runs one threadgroup of n_experts + 1 threads (the
    // Metal threadgroup limit is 1024); bigger geometries wait for the
    // multi-threadgroup kernel variant.
    if n_experts == 0 || top_k == 0 || n_experts + 1 > 1024 || d_model == 0 || vocab == 0 {
        return None;
    }
    let (arg_buf, _arg_len) = rt.new_frame_argument_buffer().ok()?;
    let router = &weights.layers.first()?.moe.router;
    let to_f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let router_buf = rt.buffer_from_bytes(&to_f32_bytes(&router.data)).ok()?;
    let embed_buf = rt
        .buffer_from_bytes(&to_f32_bytes(&weights.embed.data))
        .ok()?;
    // Decode window: one node per iteration (B=1, §7.3 hybrid tree
    // slices widen the staged buffers). The embed output doubles as the
    // router GEMV's input (the layer-0 router consumes the layer-0
    // input, §5.3).
    let nodes = 1usize;
    let token_buf = rt.buffer_zeroed(nodes * 4).ok()?;
    let hidden_buf = rt.buffer_zeroed(nodes * d_model * 4).ok()?;
    let logits_buf = rt.buffer_zeroed(n_experts * 4).ok()?;
    let sel_buf = rt
        .buffer_zeroed(top_k * core::mem::size_of::<kestrel_metal::RouteSel>())
        .ok()?;
    let rows_buf = rt
        .buffer_zeroed((n_experts + 1) * core::mem::size_of::<kestrel_metal::RouteMember>())
        .ok()?;
    let counts_buf = rt.buffer_zeroed((n_experts + 1) * 4).ok()?;
    let summary_buf = rt.buffer_zeroed(4).ok()?;

    let mut mat_params = Vec::with_capacity(8);
    mat_params.extend_from_slice(&u32::try_from(n_experts).unwrap_or(u32::MAX).to_le_bytes());
    mat_params.extend_from_slice(&u32::try_from(d_model).unwrap_or(u32::MAX).to_le_bytes());

    // CB_A (prologue) command 1: the §5.7 embed — its params window is
    // the Frame's embed geometry at byte offset 36 (§5.1 argument
    // buffer; no event wait, §6.1).
    let embed_cmd = IndirectCommand::with_arg_offset(
        "embed",
        vec![embed_buf.clone(), token_buf.clone(), hidden_buf.clone()],
        kestrel_metal::two_cb::EmbedParams::FRAME_OFFSET,
        Vec::new(),
        nodes * d_model,
        32,
        false,
    );
    // CB_A command 2: the router projection — depends on the embed
    // output (§5.1 barrier; the segment split orders the dispatches).
    let router_cmd = IndirectCommand::new(
        "dense_gemv",
        vec![router_buf.clone(), hidden_buf.clone(), logits_buf.clone()],
        mat_params,
        n_experts,
        32,
    );
    let prologue = vec![embed_cmd, router_cmd];
    // CB_B (layers + head): the §5.3 expert-major sort; its params are
    // the argument buffer at byte offset 4 (§5.1 — per-iteration state
    // flows only through the argument buffer, never a re-encode).
    let layers = vec![IndirectCommand::with_arg_offset(
        "route_select_sort",
        vec![
            sel_buf.clone(),
            rows_buf.clone(),
            counts_buf.clone(),
            summary_buf.clone(),
            arg_buf.clone(),
        ],
        SortParams::FRAME_OFFSET,
        Vec::new(),
        n_experts + 1,
        n_experts + 1,
        false,
    )];
    let (two_cb, event_signal) = TwoCbLoop::new(&rt, &prologue, &layers, &arg_buf).ok()?;
    Some((
        GpuLoop {
            two_cb,
            sel_buf,
            rows_buf,
            counts_buf,
            summary_buf,
            token_buf,
            hidden_buf,
            logits_buf,
            _weights_keepalive: vec![router_buf, embed_buf],
            n_experts,
            top_k,
            d_model,
            vocab,
            nodes,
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
        let threads = DaemonThreads::spawn(event_signal);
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
        })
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

    /// Rebuild a session from a loaded snapshot: replay the persisted
    /// token chain (v2) — or the `last3` boundary for v1 files — through
    /// the real forward. The deterministic chunk schedule (§10.1)
    /// recomputes the exact committed GDN/KV state of the checkpoint.
    ///
    /// # Errors
    /// A replay token outside the config vocab (corrupt or foreign
    /// `.kpfx`), or a forward shape error.
    fn session_from_loaded(&self, loaded: &LoadedSnapshot) -> Result<Session, String> {
        let snap = &loaded.snapshot;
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

    /// Drive one §6 two-CB iteration for the just-committed token. The
    /// loop stages the committed token id (§6 GPU tokens buffer) and the
    /// real routing selections, writes the argument-buffer Frame (sort
    /// window + embed window), has the T1 gap thread signal `E` (§6.2),
    /// and submits `CB_A`/`CB_B` before waiting on the completion event.
    ///
    /// The GPU embed output is verified bitwise against the CPU forward's
    /// embedding row (fail-open), and the GPU's unique-expert count `U`
    /// folds into the session's §7.4 `m_est` EMA. The numeric forward stays the CPU
    /// reference (batch-invariant, Axiom 5); the GPU path consumes the
    /// real session data, produces the real controller statistic, and
    /// runs the model graph's first dispatch chain (embed → layer-0
    /// router) inside the static ICBs.
    #[cfg(target_os = "macos")]
    fn drive_gpu_iteration(&mut self, sid: u64, gpu: &mut GpuLoop) -> Result<(), String> {
        let staged = {
            let session = self.sessions.get(&sid).ok_or("generate: session gone")?;
            let sel = session
                .trace
                .events()
                .iter()
                .rev()
                .find(|ev| ev.layer == 0)
                .ok_or("generate: no layer-0 routing trace to stage")?;
            let token = session.tokens.last().copied().ok_or_else(|| {
                "generate: no committed token to stage (append must precede generate)".to_string()
            })?;
            (sel.selections.clone(), token)
        };
        let (selections, token) = staged;
        if selections.is_empty() {
            return Ok(());
        }
        if usize::try_from(token).is_ok_and(|t| t >= gpu.vocab) {
            return Err(format!("generate: staged token {token} out of vocab"));
        }
        let value = gpu.next_value;
        gpu.next_value = gpu.next_value.wrapping_add(1).max(1);
        // Stage the decode window's nodes: one committed token id per
        // node (§6 "consumes the next window's tokens from a GPU
        // buffer") and `top_k` selections per node; surplus slots get
        // u32::MAX (matches no routed expert, no shared id).
        gpu.rt
            .write_buffer_bytes(&gpu.token_buf, &token.to_le_bytes());
        let mut sel_bytes = Vec::with_capacity(gpu.nodes * gpu.top_k * 12);
        for n in 0..gpu.nodes {
            for i in 0..gpu.top_k {
                // Node 0 carries the committed token's real selections;
                // further nodes (future tree slices) stage empty for now.
                let sel = if n == 0 { selections.get(i) } else { None };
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
        gpu.rt.write_buffer_bytes(&gpu.sel_buf, &sel_bytes);
        let params = SortParams {
            w: u32::try_from(gpu.nodes).unwrap_or(u32::MAX),
            topk: u32::try_from(gpu.top_k).unwrap_or(u32::MAX),
            n_experts: u32::try_from(gpu.n_experts).unwrap_or(u32::MAX),
            shared: u32::try_from(gpu.n_experts).unwrap_or(u32::MAX),
        };
        let embed = EmbedParams {
            n_nodes: u32::try_from(gpu.nodes).unwrap_or(u32::MAX),
            vocab: u32::try_from(gpu.vocab).unwrap_or(u32::MAX),
            d_model: u32::try_from(gpu.d_model).unwrap_or(u32::MAX),
        };
        let frame = IterationFrame::from_params(
            u32::try_from(value - 1).unwrap_or(u32::MAX),
            0,
            &params,
            gpu.top_k,
            value,
            &embed,
        );
        gpu.two_cb.write_frame(&frame).map_err(|e| e.to_string())?;
        // §6.2: the T1 gap thread signals E after the staging is done.
        self.threads.gap_signal(value)?;
        gpu.two_cb
            .submit_iteration(value)
            .map_err(|e| e.to_string())?;
        if !gpu.two_cb.wait_iteration(value, 1_000) {
            return Err("two-cb iteration timed out (wedged GPU?)".to_string());
        }
        // Fail-open verification: the GPU embed output must be bitwise
        // identical to the CPU embedding row, the router logits must
        // match the CPU dense GEMV, and the expert-major sort must agree
        // with the CPU oracle (Axiom 5; any mismatch latches the loop
        // off). Returns the verified unique-expert union `U`.
        let unique = gpu.verify_outputs(&self.weights, token, &params, &sel_bytes)?;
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

        let mut current: Option<u64> = None;
        loop {
            match stream.read_exact(&mut buf) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
                Err(e) => return Err(e),
            }
            match self.dispatch_frame(&mut stream, &buf, current)? {
                Flow::Continue(c) => current = c,
                Flow::Shutdown => return Ok(true),
                Flow::Close => return Ok(false),
            }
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
            self.sessions.insert(open.sid, Session::new(&self.config));
        }
        Ok(Flow::Continue(Some(open.sid)))
    }

    /// `Append{sid, blob_off, n, flags}`: copy `n` little-endian tokens
    /// from the SHM `blob` region into the session and run one real
    /// chunked-prefill pass through the hybrid forward. The
    /// `STREAM`/`FINAL` flags of §10.2 are accepted but not yet acted on
    /// (see PR notes — Days 24–26 row).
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
        let n = append.n as usize; // u32 → usize widening
        let off = usize::try_from(append.blob_off).unwrap_or(usize::MAX);
        let blob_len = BLOB_BYTES;
        if off > blob_len || n > (blob_len - off) / 4 {
            Self::write_error(stream, 5, "append: blob range out of bounds")?;
            return Ok(Flow::Continue(current));
        }
        let tokens: Vec<u32> = match self.shm.region_ptr(ShmRegion::Blob) {
            Some(base) => (0..n)
                .map(|i| {
                    // SAFETY: bounds-checked against BLOB_BYTES.
                    let p = unsafe { base.add(off + i * 4) };
                    u32::from_le_bytes(unsafe { std::ptr::read_unaligned(p.cast::<[u8; 4]>()) })
                })
                .collect(),
            None => Vec::new(),
        };
        if let Err(msg) = self.prefill_tokens(sid, &tokens) {
            Self::write_error(stream, 5, &msg)?;
        }
        Ok(Flow::Continue(Some(sid)))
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
        if let Some(session) = self.sessions.get_mut(&sid) {
            session.grammar_id = generate.grammar_id;
        }
        let epoch = self.cancel_epoch.load(Ordering::Relaxed);
        let mut batch: Vec<u32> = Vec::new();
        let mut batch_pos = self
            .sessions
            .get(&sid)
            .map_or(0, |s| u32::try_from(s.tokens.len()).unwrap_or(u32::MAX));
        let mut generated = 0u32;
        let mut failure: Option<String> = None;
        while generated < generate.max_out {
            if self.cancel_epoch.load(Ordering::Relaxed) != epoch {
                break;
            }
            let token = match self.next_token(sid, grammar.as_ref(), generate.sampler) {
                Ok(Some(t)) => t,
                Ok(None) => {
                    failure = Some("no candidate tokens (grammar dead end)".into());
                    break;
                }
                Err(msg) => {
                    failure = Some(msg);
                    break;
                }
            };
            let dfa_state;
            {
                let Some(session) = self.sessions.get_mut(&sid) else {
                    break;
                };
                match session
                    .fs
                    .decode_step(&self.weights, token, Some(&mut session.trace))
                {
                    Ok(hidden) => session.last_hidden = hidden,
                    Err(e) => {
                        failure = Some(format!("generate: decode: {e}"));
                        break;
                    }
                }
                session.tokens.push(token);
                if let Some(dfa) = &grammar {
                    session.dfa_state = dfa
                        .step(session.dfa_state as usize, token)
                        .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
                }
                dfa_state = session.dfa_state;
            }
            // §6 two-CB iteration (macOS + device): stage the token's
            // real routing selections, signal E via T1, submit the
            // static ICBs, fold the GPU's unique-expert count into the
            // §7.4 m_est EMA. Any failure latches the loop off for the
            // daemon's lifetime (fail-open; the CPU path continues).
            #[cfg(target_os = "macos")]
            {
                let mut gpu = self.gpu.take();
                if let Some(loop_) = gpu.as_mut()
                    && self.drive_gpu_iteration(sid, loop_).is_err()
                {
                    gpu = None;
                    self.gpu_errors += 1;
                }
                self.gpu = gpu;
            }
            batch.push(token);
            generated += 1;
            if batch.len() == 8 {
                if let Err(e) = self.push_e2a(&batch, false, batch_pos, dfa_state) {
                    failure = Some(e.to_string());
                    break;
                }
                batch.clear();
                batch_pos = self.sessions.get(&sid).map_or(batch_pos, |s| {
                    u32::try_from(s.tokens.len()).unwrap_or(u32::MAX)
                });
            }
        }
        if failure.is_none() {
            let dfa_state = self.sessions.get(&sid).map_or(0, |s| s.dfa_state);
            if let Err(e) = self.push_e2a(&batch, true, batch_pos, dfa_state) {
                failure = Some(e.to_string());
            }
        }
        if let Some(msg) = failure {
            Self::write_error(stream, 6, &msg)?;
        }
        Ok(Flow::Continue(Some(sid)))
    }

    /// `PinPrefix{tier, ...}`: snapshot the current session at the
    /// requested tier, keyed by the content hash of its token chain
    /// (§2.5, §8.5), and reply with `PrefixPinned`.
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
        let pin_tokens = self
            .sessions
            .get(&sid)
            .map_or_else(Vec::new, |s| s.tokens.clone());
        let Some(session) = self.sessions.get(&sid) else {
            Self::write_error(stream, 8, "pin_prefix: session gone")?;
            return Ok(Flow::Continue(current));
        };
        let snap = self.build_snapshot(session, tier);
        let key = snapshot_key(&self.config_hash, &pin_tokens);
        self.snapshots.insert(key, snap);
        let kv_blocks = self
            .sessions
            .get(&sid)
            .map_or(0, |s| u64::try_from(s.fs.kv_page_count()).unwrap_or(0));
        let pinned = PrefixPinned::new(key, 0, kv_blocks, 0);
        stream.write_all(&frame_bytes(&pinned))?;
        Ok(Flow::Continue(current))
    }

    /// `Checkpoint{sid}`: persist a T1 snapshot of the session to
    /// `<checkpoint_dir>/snap-<sid>.kpfx` via the T5 thread (§8.5).
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_checkpoint(&mut self, stream: &mut UnixStream, ckpt: Checkpoint) -> io::Result<Flow> {
        let Some(session) = self.sessions.get(&ckpt.sid) else {
            Self::write_error(stream, 9, "checkpoint: unknown session")?;
            return Ok(Flow::Continue(None));
        };
        let snap = self.build_snapshot(session, Tier::T1);
        let tokens = session.tokens.clone();
        let path = self
            .checkpoint_dir
            .join(format!("snap-{:016x}.kpfx", ckpt.sid));
        if let Err(e) = self
            .threads
            .persist(path.to_string_lossy().into_owned(), snap, tokens)
        {
            Self::write_error(stream, 7, &format!("checkpoint failed: {e}"))?;
        }
        Ok(Flow::Continue(None))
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
            m_est: src.m_est,
            gpu_iterations: src.gpu_iterations,
        });
        if let Some(session) = cloned {
            self.sessions.insert(fork.dst, session);
            return Ok(Flow::Continue(Some(fork.dst)));
        }
        Self::write_error(stream, 12, "fork: unknown session")?;
        Ok(Flow::Continue(current))
    }

    /// `Rewind{sid, to_pos}`: truncate the token chain to `to_pos`,
    /// rebuild the forward state from scratch, and re-prefill the
    /// retained chain (§8.4: truncate KV, re-prefill the gap), DFA
    /// state included.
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
        let plan = self.sessions.get(&rewind.sid).map(|s| {
            let to = usize::try_from(rewind.to_pos)
                .unwrap_or(usize::MAX)
                .min(s.tokens.len());
            (s.tokens[..to].to_vec(), s.grammar_id)
        });
        let Some((retained, grammar_id)) = plan else {
            return Ok(Flow::Continue(current));
        };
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
