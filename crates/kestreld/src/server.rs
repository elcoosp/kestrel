//! kestreld server: control-socket listener, frame dispatch (§2.5/§10.2),
//! worker threads (§1: T1 gap/mask, T2 engram gather, T4 heartbeat,
//! T5 persistence) and a deterministic CPU reference model (GDN delta
//! rule + paged KV + engram fuse + grammar masking) driving generation.
//! T0 (submission) is the serve loop and T3 (executor) the inline
//! generation steps; on GPU hosts the same steps dispatch to Metal.

use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use kestrel_core::{
    GdnGeom, GdnInput, ModelConfig, PageId, PagedKv, Snapshot, Tier, delta_rule_step,
    load_snapshot, save_snapshot, snapshot_key,
};
use kestrel_grammar::{MaskCache, TokenDfa};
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
    /// Path to the `.q4m4` weight file (loaded for validation/hash).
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

/// Deterministic pseudo-embedding from (token, dim, salt) in [-0.1, 0.1].
fn embedding(token: u32, dim: usize, salt: u64) -> Vec<f32> {
    (0..dim)
        .map(|i| {
            let h = splitmix64(
                u64::from(token)
                    ^ salt.wrapping_mul(0x2545_f491_4f6c_dd1d)
                    ^ ((i as u64) * 0x9e37_79b9),
            );
            let u = (h >> 40) as f32 / 16_777_216.0;
            (u * 2.0 - 1.0) * 0.1
        })
        .collect()
}

/// One client session: token history, per-layer GDN state, KV block
/// table into the daemon pool, grammar cursor, RNG.
#[derive(Debug)]
struct Session {
    tokens: Vec<u32>,
    gdn_states: Vec<Vec<f32>>,
    table: Vec<u32>,
    kv_len: u32,
    dfa_state: u32,
    grammar_id: u32,
    last_hidden: Vec<f32>,
}

impl Session {
    fn new(config: &ModelConfig) -> Self {
        let gdn_states = (0..config.n_gdn_layers)
            .map(|_| vec![0.0f32; config.gdn_elems_per_layer()])
            .collect();
        Self {
            tokens: Vec::new(),
            gdn_states,
            table: Vec::new(),
            kv_len: 0,
            dfa_state: 0,
            grammar_id: 0,
            last_hidden: vec![0.0; config.gdn_v_heads * config.gdn_head_dim],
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

// Worker threads (§1): T1 gap (mask rows via LRU cache), T2 engram
// gather, T4 heartbeat, T5 persistence. Each owns its channel receiver
// and exits when the sender is dropped or shutdown is set.
type GapRequest = (Arc<TokenDfa>, u32, mpsc::Sender<Vec<u64>>);
type EngramRequest = (Vec<u32>, Vec<f32>, usize, mpsc::Sender<Vec<f32>>);
type PersistRequest = (String, Snapshot, Vec<u32>, mpsc::Sender<Result<(), String>>);

struct DaemonThreads {
    gap_tx: Option<mpsc::Sender<GapRequest>>,
    engram_tx: Option<mpsc::Sender<EngramRequest>>,
    persist_tx: Option<mpsc::Sender<PersistRequest>>,
    shutdown: Arc<AtomicBool>,
    heartbeat: Arc<AtomicU64>,
    joins: Vec<std::thread::JoinHandle<()>>,
}

impl DaemonThreads {
    fn spawn() -> Self {
        let shutdown = Arc::new(AtomicBool::new(false));
        let heartbeat = Arc::new(AtomicU64::new(0));
        let (gap_tx, gap_rx) = mpsc::channel::<GapRequest>();
        let (engram_tx, engram_rx) = mpsc::channel::<EngramRequest>();
        let (persist_tx, persist_rx) = mpsc::channel::<PersistRequest>();
        let mut joins = Vec::new();
        {
            let stop = shutdown.clone();
            joins.push(
                std::thread::Builder::new()
                    .name("t1-gap".into())
                    .spawn(move || {
                        let mut cache = MaskCache::default();
                        while !stop.load(Ordering::Relaxed) {
                            match gap_rx.recv() {
                                Ok((dfa, state, reply)) => {
                                    let row = cache.row_for(&dfa, state as usize).to_vec();
                                    let _ = reply.send(row);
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
                    .name("t2-engram".into())
                    .spawn(move || {
                        while !stop.load(Ordering::Relaxed) {
                            match engram_rx.recv() {
                                Ok((hashes, scales, dim, reply)) => {
                                    // Synthetic engram rows: deterministic per (row, dim).
                                    let mut fused = vec![0.0f32; dim];
                                    for (idx, (h, s)) in hashes.iter().zip(&scales).enumerate() {
                                        let _ = idx;
                                        for (i, f) in fused.iter_mut().enumerate() {
                                            let v = splitmix64(
                                                u64::from(*h) ^ ((i as u64) * 0x2545_f491),
                                            );
                                            let u = (v >> 40) as f32 / 16_777_216.0;
                                            *f += (u - 0.5) * s;
                                        }
                                    }
                                    let _ = reply.send(fused);
                                }
                                Err(_) => break,
                            }
                        }
                    })
                    .expect("t2 thread"),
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
            engram_tx: Some(engram_tx),
            persist_tx: Some(persist_tx),
            shutdown,
            heartbeat,
            joins,
        }
    }

    fn gap_mask(&self, dfa: &Arc<TokenDfa>, state: u32) -> Option<Vec<u64>> {
        let tx = self.gap_tx.as_ref()?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send((dfa.clone(), state, reply_tx)).ok()?;
        reply_rx.recv().ok()
    }

    fn engram_fuse(&self, hashes: Vec<u32>, scales: Vec<f32>, dim: usize) -> Option<Vec<f32>> {
        let tx = self.engram_tx.as_ref()?;
        let (reply_tx, reply_rx) = mpsc::channel();
        tx.send((hashes, scales, dim, reply_tx)).ok()?;
        reply_rx.recv().ok()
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
        self.engram_tx.take();
        self.persist_tx.take();
        for join in self.joins.drain(..) {
            let _ = join.join();
        }
    }
}

/// The daemon: SHM mapping + fd for passing, session store, snapshot
/// store, grammar registry, worker threads, CPU reference model.
pub struct Daemon {
    config: ModelConfig,
    config_hash: [u8; 32],
    expected_hash: Option<[u8; 32]>,
    shm: ShmSet,
    shm_fd: std::os::raw::c_int,
    kv: PagedKv,
    sessions: HashMap<u64, Session>,
    snapshots: HashMap<[u8; 32], Snapshot>,
    restored: Vec<Snapshot>,
    grammars: HashMap<u32, Arc<TokenDfa>>,
    threads: DaemonThreads,
    cancel_epoch: Arc<AtomicU64>,
    checkpoint_dir: std::path::PathBuf,
    e2a_seq: u64,
    geom: GdnGeom,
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
unsafe impl Send for Daemon {}

impl std::fmt::Debug for Daemon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Daemon")
            .field("sessions", &self.sessions.len())
            .field("snapshots", &self.snapshots.len())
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
    /// spawn worker threads.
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
        let kv = PagedKv::from_config(&config);
        let geom = GdnGeom::from_config(&config);
        Ok(Self {
            config_hash: config.config_hash(),
            config,
            expected_hash,
            shm,
            shm_fd,
            kv,
            sessions: HashMap::new(),
            snapshots: HashMap::new(),
            restored: Vec::new(),
            grammars: HashMap::new(),
            threads: DaemonThreads::spawn(),
            cancel_epoch: Arc::new(AtomicU64::new(0)),
            checkpoint_dir,
            e2a_seq: 0,
            geom,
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

    fn step_token(&mut self, sid: u64, token: u32) {
        // Precompute inputs + KV vectors before borrowing the session.
        let n_layers = self.config.n_gdn_layers;
        let inputs: Vec<GdnInput> = (0..n_layers)
            .map(|layer| make_gdn_input(&self.geom, token, layer))
            .collect();
        let half = self.config.qsa_kv_heads * self.config.qsa_head_dim;
        let mut k_all = Vec::new();
        let mut v_all = Vec::new();
        for layer in 0..self.config.n_qsa_layers {
            k_all.extend(embedding(token, half, 1000 + layer as u64));
            v_all.extend(embedding(token, half, 2000 + layer as u64));
        }
        let geom = self.geom;
        let Some(session) = self.sessions.get_mut(&sid) else {
            return;
        };
        let last = session.gdn_states.len().saturating_sub(1);
        for (layer, input) in inputs.iter().enumerate() {
            let out = delta_rule_step(&mut session.gdn_states[layer], &geom, input);
            if layer == last {
                session.last_hidden = out;
            }
        }
        // Disjoint fields: self.kv vs self.sessions entries.
        let kv = &mut self.kv;
        kv.append_token(&mut session.table, &mut session.kv_len, &k_all, &v_all);
    }

    fn build_snapshot(&self, session: &Session, tier: Tier) -> Snapshot {
        let mut snap = Snapshot::for_model(&self.config, tier);
        let flat: Vec<f32> = session
            .gdn_states
            .iter()
            .flat_map(|s| s.iter().copied())
            .collect();
        let n = flat.len().min(snap.gdn_state.data.len());
        snap.gdn_state.data[..n].copy_from_slice(&flat[..n]);
        snap.kv_len = session.kv_len;
        snap.kv_pages = session
            .table
            .iter()
            .map(|&id| {
                let mut b = [0u8; 16];
                b[0..4].copy_from_slice(&id.to_le_bytes());
                PageId(b)
            })
            .collect();
        snap.last3 = session.last3();
        snap.dfa = session.dfa_state;
        snap.config_hash = self.config_hash;
        snap
    }

    fn session_from_snapshot(&self, snap: &Snapshot) -> Session {
        let mut s = Session::new(&self.config);
        let per = self.config.gdn_elems_per_layer();
        for (layer, state) in s.gdn_states.iter_mut().enumerate() {
            let start = layer * per;
            let end = (start + per).min(snap.gdn_state.data.len());
            if start < end {
                state[..end - start].copy_from_slice(&snap.gdn_state.data[start..end]);
            }
        }
        s.kv_len = snap.kv_len;
        s.dfa_state = snap.dfa;
        s.tokens = snap.last3.iter().copied().filter(|&t| t != 0).collect();
        s
    }
}

fn make_gdn_input(geom: &GdnGeom, token: u32, layer: usize) -> GdnInput {
    let qk = geom.qk_heads * geom.head_dim;
    let v = geom.v_heads * geom.head_dim;
    let salt = (layer as u64) * 131 + 7;
    GdnInput {
        q: embedding(token, qk, salt),
        k: embedding(token, qk, salt + 1),
        v: embedding(token, v, salt + 2),
        beta: vec![0.5; geom.v_heads],
        alpha: vec![0.95; geom.v_heads],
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

    /// Pick the next token: engram fuse (T2) + grammar mask (T1) +
    /// deterministic embedding scoring. Greedy unless sampler != 0
    /// (Gumbel-max over a splitmix stream seeded from RNG state).
    fn next_token(
        &mut self,
        sid: u64,
        grammar: Option<&Arc<TokenDfa>>,
        sampler: u32,
    ) -> Option<u32> {
        let session = self.sessions.get(&sid)?;
        let mut hidden = session.last_hidden.clone();
        let last_tokens = session.last3();
        let r = self.config.engram_r;
        if r > 0 && self.config.engram_dim > 0 {
            let last = last_tokens[2];
            let hashes: Vec<u32> = (0..r)
                .map(|i| {
                    (splitmix64(u64::from(last) ^ (i as u64).wrapping_mul(0x9e37_79b9)) >> 32)
                        as u32
                })
                .collect();
            let scales = vec![1.0 / r as f32; r];
            if let Some(fused) = self
                .threads
                .engram_fuse(hashes, scales, self.config.engram_dim)
            {
                for (i, h) in hidden.iter_mut().enumerate() {
                    *h += fused[i % fused.len()];
                }
            }
        }
        let state = session.dfa_state;
        let candidates: Vec<u32> = match grammar {
            Some(dfa) => match self.threads.gap_mask(dfa, state) {
                Some(row) => {
                    let mut out = Vec::new();
                    for (wi, word) in row.iter().enumerate() {
                        let mut w = *word;
                        while w != 0 {
                            let idx = wi * 64 + w.trailing_zeros() as usize;
                            if idx < self.config.vocab {
                                out.push(u32::try_from(idx).unwrap_or(u32::MAX));
                            }
                            w &= w - 1;
                        }
                    }
                    out
                }
                None => dfa.allowed_tokens(state as usize),
            },
            None => (0..self.config.vocab as u32).collect(),
        };
        if candidates.is_empty() {
            return None;
        }
        let dim = hidden.len();
        let mut rng_state = {
            let s = self.sessions.get(&sid)?;
            u64::from(s.last3()[2])
                ^ 0x5eed_5eed
                ^ (u64::try_from(s.tokens.len()).unwrap_or(u64::MAX) * 0x9e37_79b9)
        };
        let mut best: Option<(f32, u32)> = None;
        for &cand in &candidates {
            let emb = embedding(cand, dim, 9999);
            let mut score: f32 = emb.iter().zip(&hidden).map(|(a, b)| a * b).sum();
            if sampler != 0 {
                rng_state = splitmix64(rng_state);
                let u = (((rng_state >> 40) as f64) / 16_777_216.0).clamp(1e-9, 1.0 - 1e-9);
                score += (-(-u.ln()).ln()) as f32;
            }
            if best.is_none_or(|(bs, _)| score > bs) {
                best = Some((score, cand));
            }
        }
        best.map(|(_, t)| t)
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
    /// verification), adopt a queued restored snapshot if present, else
    /// create a fresh session, and make it the current session.
    ///
    /// # Errors
    /// I/O errors writing the mismatch error frame.
    fn handle_open_session(
        &mut self,
        stream: &mut UnixStream,
        open: OpenSession,
    ) -> io::Result<Flow> {
        if open.model_hash != [0u8; 32] && open.model_hash != self.config_hash {
            Self::write_error(stream, 4, "open_session model hash mismatch")?;
            return Ok(Flow::Close);
        }
        let sid = if self.restored.is_empty() {
            open.sid
        } else {
            let snap = self.restored.remove(0);
            let session = self.session_from_snapshot(&snap);
            self.sessions.insert(open.sid, session);
            open.sid
        };
        if !self.sessions.contains_key(&sid) {
            self.sessions.insert(sid, Session::new(&self.config));
        }
        Ok(Flow::Continue(Some(sid)))
    }

    /// `Append{sid, blob_off, n, flags}`: copy `n` little-endian tokens
    /// from the SHM `blob` region into the session, running the CPU
    /// reference step per token. The `STREAM`/`FINAL` flags of §10.2 are
    /// accepted but not yet acted on (see PR notes).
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
        for token in tokens {
            self.step_token(sid, token);
            if let Some(session) = self.sessions.get_mut(&sid) {
                session.tokens.push(token);
            }
        }
        Ok(Flow::Continue(Some(sid)))
    }

    /// `Generate{sid, max_out, sampler, grammar_id}`: run the reference
    /// generation loop, batching committed tokens onto the E2A ring one
    /// `E2aSlot` per 8-token burst (§2.2). Honours `Cancel` by comparing
    /// the cancel epoch between iterations; the trailing slot carries
    /// `finish = 1`.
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
            let Some(token) = self.next_token(sid, grammar.as_ref(), generate.sampler) else {
                failure = Some("no candidate tokens (grammar dead end)".into());
                break;
            };
            self.step_token(sid, token);
            let mut dfa_state = 0;
            if let Some(session) = self.sessions.get_mut(&sid) {
                session.tokens.push(token);
                if let Some(dfa) = &grammar {
                    session.dfa_state = dfa
                        .step(session.dfa_state as usize, token)
                        .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
                }
                dfa_state = session.dfa_state;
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
            .map_or(0, |s| u64::try_from(s.table.len()).unwrap_or(0));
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
    /// and queue it for adoption by the next `OpenSession` (§8.5).
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_restore(&mut self, stream: &mut UnixStream, restore: Restore) -> io::Result<Flow> {
        let len = (restore.path_len as usize).min(restore.path.len());
        let path = String::from_utf8_lossy(&restore.path[..len])
            .trim_matches('\0')
            .to_string();
        match load_snapshot(std::path::Path::new(&path)) {
            Ok(snap) => {
                if snap.config_hash != [0u8; 32] && snap.config_hash != self.config_hash {
                    Self::write_error(stream, 11, "restore: config hash mismatch")?;
                } else {
                    self.restored.push(snap);
                }
            }
            Err(e) => {
                Self::write_error(stream, 8, &format!("restore failed: {e}"))?;
            }
        }
        Ok(Flow::Continue(None))
    }

    /// `Fork{src, dst}`: clone the session with a copy-on-write KV block
    /// table (§8.4) and make the branch current.
    ///
    /// # Errors
    /// I/O errors writing the error frame.
    fn handle_fork(
        &mut self,
        stream: &mut UnixStream,
        fork: Fork,
        current: Option<u64>,
    ) -> io::Result<Flow> {
        let cloned = self.sessions.get(&fork.src).map(|src| {
            let table = self.kv.fork_table(&src.table.clone());
            Session {
                tokens: src.tokens.clone(),
                gdn_states: src.gdn_states.clone(),
                table,
                kv_len: src.kv_len,
                dfa_state: src.dfa_state,
                grammar_id: src.grammar_id,
                last_hidden: src.last_hidden.clone(),
            }
        });
        if let Some(session) = cloned {
            self.sessions.insert(fork.dst, session);
            return Ok(Flow::Continue(Some(fork.dst)));
        }
        Self::write_error(stream, 12, "fork: unknown session")?;
        Ok(Flow::Continue(current))
    }

    /// `Rewind{sid, to_pos}`: truncate the token chain to `to_pos`,
    /// reset GDN/KV/grammar state, and replay the retained tokens
    /// through the reference model + DFA (§8.4).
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
        if let Some(session) = self.sessions.get_mut(&rewind.sid) {
            let to = usize::try_from(rewind.to_pos)
                .unwrap_or(usize::MAX)
                .min(session.tokens.len());
            session.tokens.truncate(to);
            let fresh = Session::new(&self.config);
            session.gdn_states = fresh.gdn_states;
            session.table.clear();
            session.kv_len = 0;
            session.dfa_state = 0;
            session.last_hidden = fresh.last_hidden;
        }
        let toks = self
            .sessions
            .get(&rewind.sid)
            .map_or_else(Vec::new, |s| s.tokens.clone());
        let grammar = self.sessions.get(&rewind.sid).and_then(|s| {
            if s.grammar_id == 0 {
                None
            } else {
                self.grammars.get(&s.grammar_id).cloned()
            }
        });
        let mut state = 0u32;
        for &token in &toks {
            self.step_token(rewind.sid, token);
            if let Some(dfa) = &grammar {
                state = dfa
                    .step(state as usize, token)
                    .map_or(0, |s| u32::try_from(s).unwrap_or(u32::MAX));
            }
        }
        if let Some(session) = self.sessions.get_mut(&rewind.sid) {
            session.dfa_state = state;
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
