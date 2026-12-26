//! Recorded agent traces (§12 Days 9–12): the on-disk artifact behind
//! "measure ρ and α-proxy on **recorded** agent traces".
//!
//! The Days 4–8 [`RoutingTraceRecorder`](crate::forward::RoutingTraceRecorder)
//! holds an agent session's per-layer routing decisions in memory; this
//! module persists a session's routing events together with the token
//! stream and the per-token span classification the §7.4 controller's
//! α axis needs ("an EMA per (draft source, position, grammar-span vs.
//! free-text)") into one `.ktrc` file, so a measurement can be run
//! offline — on a harness-collected session — instead of only against a
//! live forward. The format follows the `.kpfx` conventions
//! (`crate::persist`): little-endian, magic + version header, one
//! payload, `sha256(payload)` trailer.
//!
//! It also carries the host-side §7.2 n-gram index replay
//! ([`NgramTable`]) the α-proxy measurement (`controller::
//! measure_alpha_proxy`) drafts with: the same open-addressed
//! 2^`NGRAM_SLOTS_MAX`-slot × 8 B table, FNV-1 keys, insert order
//! (3-gram, 2-gram, 4-gram) and never-overwritten entries as the
//! daemon's session index — semantics pinned bitwise-equivalent against
//! the `kestrel-metal::cpu_ref` oracle by the `row3_alpha_proxy` test
//! in `kestreld` (both crates agree on every draft of a shared token
//! stream).

use std::fs;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::config::ModelConfig;
use crate::forward::{RoutingEvent, RoutingTraceRecorder};

/// File magic: `KTRC 00 00 00 01` (little-endian version 1 follows).
pub const MAGIC: &[u8; 4] = b"KTRC";

/// The only format version this reader accepts.
pub const VERSION: u32 = 1;

/// §7.2 table geometry: 2²² slots × 8 B per session (32 MiB) — the
/// α-proxy measurement's default index size (the `kestrel-metal`
/// oracle's `NGRAM_SLOTS`).
pub const NGRAM_SLOTS: usize = 1 << 22;

/// §7.2 standard mode: "copies up to 6 continuation tokens" — the same
/// cap the daemon's session index drafts with (the `kestrel-metal`
/// oracle's `NGRAM_DRAFT_TOKENS`).
pub const NGRAM_DRAFT_TOKENS: usize = 6;

/// Everything that can go wrong while recording, writing, or reading a
/// [`RecordedTrace`].
#[derive(Debug)]
pub enum TraceError {
    /// Underlying file I/O failure.
    Io(std::io::Error),
    /// The file does not start with [`MAGIC`].
    BadMagic,
    /// The file's version is not [`VERSION`].
    UnsupportedVersion(u32),
    /// `sha256(payload)` does not match the file's trailer.
    ChecksumMismatch,
    /// The file (or a length-prefixed section inside the payload) ends
    /// early.
    Truncated(&'static str),
    /// The payload carries bytes beyond the parsed sections.
    TrailingBytes,
    /// A section length does not fit `u32` on write.
    LengthOverU32,
    /// A span byte is neither `SpanKind::Free` nor `SpanKind::Structured`.
    UnknownSpanKind(u8),
    /// The file's span count does not match its token count.
    SpanTokenMismatch {
        /// Parsed token count.
        tokens: usize,
        /// Parsed span count.
        spans: usize,
    },
    /// The α-proxy measurement's index geometry is not a non-empty
    /// power of two.
    BadGeometry(String),
    /// The n-gram table filled without an empty slot (index geometry
    /// far too small for the trace).
    TableFull,
}

impl std::fmt::Display for TraceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, ".ktrc i/o error: {e}"),
            Self::BadMagic => write!(f, "bad .ktrc magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported .ktrc version {v}"),
            Self::ChecksumMismatch => write!(f, ".ktrc payload checksum mismatch"),
            Self::Truncated(what) => write!(f, "truncated .ktrc {what}"),
            Self::TrailingBytes => write!(f, "trailing bytes in .ktrc payload"),
            Self::LengthOverU32 => write!(f, ".ktrc section exceeds u32 length"),
            Self::UnknownSpanKind(b) => write!(f, "unknown span kind {b}"),
            Self::SpanTokenMismatch { tokens, spans } => {
                write!(f, "{spans} span kinds for {tokens} tokens")
            }
            Self::BadGeometry(msg) => write!(f, "bad n-gram geometry: {msg}"),
            Self::TableFull => write!(f, "n-gram table full"),
        }
    }
}

impl std::error::Error for TraceError {}

impl From<std::io::Error> for TraceError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// One recorded token's span classification — the §7.4 α axis
/// "grammar-span vs. free-text", recorded per token by the harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum SpanKind {
    /// Unconstrained generation (prose, code outside structured spans;
    /// §9 "free-text and code run unconstrained").
    Free,
    /// A grammar-constrained span (JSON bodies, tool-call schemas; §9).
    Structured,
}

impl SpanKind {
    /// The on-disk byte.
    #[must_use]
    pub const fn to_u8(self) -> u8 {
        match self {
            Self::Free => 0,
            Self::Structured => 1,
        }
    }

    /// Parse the on-disk byte.
    ///
    /// # Errors
    /// Any byte other than the two defined discriminants.
    pub const fn from_u8(b: u8) -> Result<Self, TraceError> {
        match b {
            0 => Ok(Self::Free),
            1 => Ok(Self::Structured),
            other => Err(TraceError::UnknownSpanKind(other)),
        }
    }
}

/// One agent session's recorded trace: the committed token stream, the
/// per-token span kinds, and the Days 4–8 routing events — everything
/// the Days 9–12 measurement ("measure ρ and α-proxy on recorded agent
/// traces") consumes, as a real on-disk artifact.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedTrace {
    config_hash: [u8; 32],
    tokens: Vec<u32>,
    spans: Vec<SpanKind>,
    events: Vec<RoutingEvent>,
}

impl RecordedTrace {
    /// Record a session: `config.config_hash()` pins the geometry, and
    /// the recorder's events are stored in append order.
    ///
    /// # Panics
    /// Panics when `spans.len() != tokens.len()` (the caller's fixture
    /// contract, like slice indexing — a trace without one span kind
    /// per token is unmeasurable).
    #[must_use]
    pub fn record(
        config: &ModelConfig,
        tokens: &[u32],
        spans: &[SpanKind],
        recorder: &RoutingTraceRecorder,
    ) -> Self {
        assert!(
            spans.len() == tokens.len(),
            "recorded trace holds {} span kinds for {} tokens",
            spans.len(),
            tokens.len()
        );
        Self {
            config_hash: config.config_hash(),
            tokens: tokens.to_vec(),
            spans: spans.to_vec(),
            events: recorder.events().to_vec(),
        }
    }

    /// The recorded geometry hash (`ModelConfig::config_hash`).
    #[must_use]
    pub const fn config_hash(&self) -> &[u8; 32] {
        &self.config_hash
    }

    /// The committed token stream.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// The per-token span kinds (one per token).
    #[must_use]
    pub fn spans(&self) -> &[SpanKind] {
        &self.spans
    }

    /// The recorded routing events (append order).
    #[must_use]
    pub fn events(&self) -> &[RoutingEvent] {
        &self.events
    }

    /// The events as a fresh recorder — the Days 4–8 ρ measurement
    /// (`controller::measure_trace`) consumes it unchanged.
    #[must_use]
    pub fn to_recorder(&self) -> RoutingTraceRecorder {
        RoutingTraceRecorder::from_events(self.events.clone())
    }

    /// Serialize to `path` (`.ktrc`): magic + version + section counts
    /// + config hash header, one payload, `sha256(payload)` trailer.
    ///
    /// # Errors
    /// Propagates I/O failures; a section exceeding `u32` length is
    /// [`TraceError::LengthOverU32`].
    pub fn write(&self, path: &Path) -> Result<(), TraceError> {
        let payload = self.payload()?;
        let mut file = Vec::with_capacity(payload.len() + 56);
        file.extend_from_slice(MAGIC);
        file.extend_from_slice(&VERSION.to_le_bytes());
        put_len(&mut file, self.tokens.len())?;
        put_len(&mut file, self.spans.len())?;
        put_len(&mut file, self.events.len())?;
        file.extend_from_slice(&self.config_hash);
        file.extend_from_slice(&payload);
        let checksum: [u8; 32] = Sha256::digest(&payload).into();
        file.extend_from_slice(&checksum);
        fs::write(path, &file)?;
        Ok(())
    }

    /// Parse a `.ktrc` written by [`Self::write`]; the token, span and
    /// event sections (including f32 weight bits) round-trip bit-exact.
    ///
    /// # Errors
    /// [`TraceError::BadMagic`], [`TraceError::UnsupportedVersion`],
    /// [`TraceError::ChecksumMismatch`], [`TraceError::Truncated`],
    /// [`TraceError::TrailingBytes`], [`TraceError::UnknownSpanKind`],
    /// [`TraceError::SpanTokenMismatch`], or I/O failures.
    ///
    /// # Panics
    /// Never: the fixed-size `try_into` conversions in the header
    /// parse take 4- and 32-byte slices the `raw.len() >= min_len`
    /// check above has already guaranteed, so their `expect`s are
    /// unreachable; every data-dependent length goes through the
    /// bounds-checked [`get_u32`] cursor instead.
    pub fn read(path: &Path) -> Result<Self, TraceError> {
        let raw = fs::read(path)?;
        let min_len = 4 + 4 + 4 + 4 + 4 + 32 + 32;
        if raw.len() < min_len {
            return Err(TraceError::Truncated("header"));
        }
        if &raw[0..4] != MAGIC {
            return Err(TraceError::BadMagic);
        }
        let version = u32::from_le_bytes(raw[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(TraceError::UnsupportedVersion(version));
        }
        let mut off = 8usize;
        let n_tokens = get_u32(&raw, &mut off, "token count")? as usize;
        let n_spans = get_u32(&raw, &mut off, "span count")? as usize;
        let n_events = get_u32(&raw, &mut off, "event count")? as usize;
        let mut config_hash = [0u8; 32];
        config_hash.copy_from_slice(&raw[off..off + 32]);
        off += 32;
        let body = raw.len() - 32;
        let payload = &raw[off..body];
        let checksum: [u8; 32] = raw[body..].try_into().expect("32 bytes");
        let want: [u8; 32] = Sha256::digest(payload).into();
        if checksum != want {
            return Err(TraceError::ChecksumMismatch);
        }
        // Bound the declared sizes before allocating (the payload must
        // physically hold them; the per-section parse below walks the
        // same bytes again under a bounds-checked cursor).
        let min_payload = n_tokens * 4 + n_spans;
        if payload.len() < min_payload {
            return Err(TraceError::Truncated("payload"));
        }
        let mut cur = 0usize;
        let mut tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(get_u32(payload, &mut cur, "token")?);
        }
        let mut spans = Vec::with_capacity(n_spans);
        for _ in 0..n_spans {
            if cur >= payload.len() {
                return Err(TraceError::Truncated("span"));
            }
            spans.push(SpanKind::from_u8(payload[cur])?);
            cur += 1;
        }
        if spans.len() != tokens.len() {
            return Err(TraceError::SpanTokenMismatch {
                tokens: tokens.len(),
                spans: spans.len(),
            });
        }
        let mut events = Vec::with_capacity(n_events.min(4096));
        for _ in 0..n_events {
            let layer = get_u32(payload, &mut cur, "layer")? as usize;
            let pos = get_u32(payload, &mut cur, "position")?;
            let n_sel = get_u32(payload, &mut cur, "selection count")? as usize;
            let mut selections = Vec::with_capacity(n_sel.min(64));
            for _ in 0..n_sel {
                let expert = get_u32(payload, &mut cur, "expert")?;
                let bits = get_u32(payload, &mut cur, "weight bits")?;
                selections.push((expert, f32::from_bits(bits)));
            }
            events.push(RoutingEvent {
                layer,
                pos,
                selections,
            });
        }
        if cur != payload.len() {
            return Err(TraceError::TrailingBytes);
        }
        Ok(Self {
            config_hash,
            tokens,
            spans,
            events,
        })
    }

    /// The payload body: tokens (LE u32), span kinds (one byte each),
    /// then each event as `layer, pos, n_sel` + `(expert, weight-bits)`
    /// pairs — f32 weights stored as bits so a round trip is bit-exact.
    fn payload(&self) -> Result<Vec<u8>, TraceError> {
        let mut buf = Vec::new();
        for &t in &self.tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        for &s in &self.spans {
            buf.push(s.to_u8());
        }
        for ev in &self.events {
            put_len(&mut buf, ev.layer)?;
            buf.extend_from_slice(&ev.pos.to_le_bytes());
            put_len(&mut buf, ev.selections.len())?;
            for &(expert, weight) in &ev.selections {
                buf.extend_from_slice(&expert.to_le_bytes());
                buf.extend_from_slice(&weight.to_bits().to_le_bytes());
            }
        }
        Ok(buf)
    }
}

fn put_len(buf: &mut Vec<u8>, v: usize) -> Result<(), TraceError> {
    let n = u32::try_from(v).map_err(|_| TraceError::LengthOverU32)?;
    buf.extend_from_slice(&n.to_le_bytes());
    Ok(())
}

fn get_u32(data: &[u8], off: &mut usize, what: &'static str) -> Result<u32, TraceError> {
    let end = off
        .checked_add(4)
        .filter(|&e| e <= data.len())
        .ok_or(TraceError::Truncated(what))?;
    let v = u32::from_le_bytes(data[*off..end].try_into().expect("4 bytes"));
    *off = end;
    Ok(v)
}

/// FNV-1 32-bit over each token's little-endian bytes (multiply, then
/// XOR per byte) — byte-for-byte the key hash the daemon's session
/// index computes (`kestrel-metal::cpu_ref::ngram_hash_cpu`, the
/// oracle the `row3_alpha_proxy` kestreld test pins this replay
/// against).
#[must_use]
pub fn ngram_hash(tokens: &[u32]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for t in tokens {
        for b in t.to_le_bytes() {
            h = h.wrapping_mul(16_777_619) ^ u32::from(b);
        }
    }
    h
}

/// Pack one 8-byte §7.2 entry — key hash in the high 32 bits,
/// `position + 1` in the low half; entry `0` is the empty sentinel
/// (`cpu_ref::ngram_entry_cpu` semantics).
#[must_use]
pub fn ngram_entry(key: u32, position: usize) -> u64 {
    let p = u32::try_from(position).unwrap_or(u32::MAX);
    (u64::from(key) << 32) | u64::from(p.saturating_add(1))
}

/// The host-side §7.2 n-gram index replay: the daemon's open-addressed
/// table (one slot array, linear probing, entries never overwritten or
/// removed — "slots only fill") over a recorded session's token
/// stream. The α-proxy measurement inserts each committed position and
/// drafts with the same probe chains the GPU kernels walk, so the
/// offline measurement sees exactly the draft the live index would
/// have offered at that position.
#[derive(Debug, Clone)]
pub struct NgramTable {
    slots: Vec<u64>,
}

impl NgramTable {
    /// An empty table with `slots` slot entries (a non-empty power of
    /// two, §7.2's 2²² at plan scale).
    ///
    /// # Errors
    /// [`TraceError::BadGeometry`] unless `slots` is a non-empty power
    /// of two.
    pub fn with_slots(slots: usize) -> Result<Self, TraceError> {
        if slots == 0 || !slots.is_power_of_two() {
            return Err(TraceError::BadGeometry(format!(
                "n-gram table holds {slots} slots (want a non-empty power of two)"
            )));
        }
        Ok(Self {
            slots: vec![0; slots],
        })
    }

    /// Slot count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the table holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.slots.iter().all(|&s| s == 0)
    }

    /// Insert the n-grams ending at `pos` — the 3-gram
    /// `hash(tokens[pos-2..=pos])`, the 2-gram
    /// `hash(tokens[pos-1..=pos])`, and the 4-gram
    /// `hash(tokens[pos-3..=pos])` (§7.2 "the last 3 or 4 committed
    /// tokens"), all → `pos`, in the daemon's insert order. Linear
    /// probe from the key's home slot to the first empty slot;
    /// same-key entries accumulate in separate slots.
    ///
    /// # Errors
    /// [`TraceError::BadGeometry`] when `pos < 2` (a 3-gram needs
    /// `pos-2..=pos`) or `pos` is outside `tokens`;
    /// [`TraceError::TableFull`] when the probe wraps without an empty
    /// slot.
    pub fn insert(&mut self, tokens: &[u32], pos: usize) -> Result<(), TraceError> {
        if pos < 2 {
            return Err(TraceError::BadGeometry(format!(
                "n-gram insert at position {pos} has no 3-gram"
            )));
        }
        if pos >= tokens.len() {
            return Err(TraceError::BadGeometry(format!(
                "n-gram insert at {pos} past {}-token history",
                tokens.len()
            )));
        }
        let key3 = ngram_hash(&tokens[pos - 2..=pos]);
        let key2 = ngram_hash(&tokens[pos - 1..=pos]);
        self.probe_insert(key3, pos)?;
        self.probe_insert(key2, pos)?;
        if pos >= 3 {
            let key4 = ngram_hash(&tokens[pos - 3..=pos]);
            self.probe_insert(key4, pos)?;
        }
        Ok(())
    }

    /// One linear-probe insert (the shared walk of [`Self::insert`]).
    fn probe_insert(&mut self, key: u32, position: usize) -> Result<(), TraceError> {
        let mask = self.slots.len() - 1;
        let home = (key as usize) & mask;
        let mut slot = home;
        loop {
            if self.slots[slot] == 0 {
                self.slots[slot] = ngram_entry(key, position);
                return Ok(());
            }
            slot = (slot + 1) & mask;
            if slot == home {
                return Err(TraceError::TableFull);
            }
        }
    }

    /// The probe chain of `key`: every same-key entry's history
    /// position, in slot order (insertion order, deterministic).
    #[must_use]
    pub fn chain(&self, key: u32) -> Vec<usize> {
        let mask = self.slots.len() - 1;
        let home = (key as usize) & mask;
        let mut slot = home;
        let mut found = Vec::new();
        loop {
            let entry = self.slots[slot];
            if entry == 0 {
                break;
            }
            if (entry >> 32) as u32 == key {
                found.push((((entry & 0xFFFF_FFFF) as u32).saturating_sub(1)) as usize);
            }
            slot = (slot + 1) & mask;
            if slot == home {
                break;
            }
        }
        found
    }

    /// The §7.2 standard-mode draft at the history's last committed
    /// token (`pos == history.len() - 1`): probe the last three tokens'
    /// key and copy up to [`NGRAM_DRAFT_TOKENS`] committed
    /// continuations; when the last-3 probe yields nothing, fall back
    /// to the last two tokens' key. Every matched position is verified
    /// token-for-token before it contributes (the one-table
    /// mixed-width key space makes hash equality alone insufficient),
    /// and the just-inserted match at the history's end contributes
    /// nothing — byte-for-byte the daemon oracle's
    /// `ngram_draft_cpu` semantics, so an offline replay drafts exactly
    /// what the live index would have offered.
    ///
    /// Matches are strictly-earlier by construction: the caller's
    /// table only ever holds positions the session had committed when
    /// the draft was due.
    #[must_use]
    pub fn draft(&self, history: &[u32], pos: usize) -> Vec<u32> {
        let mut draft = Vec::with_capacity(NGRAM_DRAFT_TOKENS);
        if history.is_empty() || pos + 1 != history.len() {
            return draft;
        }
        if pos >= 2 {
            let key3 = ngram_hash(&history[pos - 2..=pos]);
            self.copy_continuations(history, key3, &history[pos - 2..=pos], &mut draft);
        }
        if draft.is_empty() && pos >= 1 {
            let key2 = ngram_hash(&history[pos - 1..=pos]);
            self.copy_continuations(history, key2, &history[pos - 1..=pos], &mut draft);
        }
        draft
    }

    /// Copy the committed continuations of one key's chain into `draft`
    /// (§7.2: "copies up to 6 continuation tokens"): for every matched
    /// position `m` whose following tokens are committed
    /// (`m + 1 < history.len()`) *and* whose indexed n-gram tokens
    /// actually equal `query`, copy `history[m+1..]` up to the
    /// [`NGRAM_DRAFT_TOKENS`] cap — the oracle's
    /// `ngram_copy_continuations`.
    fn copy_continuations(&self, history: &[u32], key: u32, query: &[u32], draft: &mut Vec<u32>) {
        for m in self.chain(key) {
            if draft.len() == NGRAM_DRAFT_TOKENS {
                break;
            }
            let width = query.len();
            if m + 1 < width || m >= history.len() || history[m + 1 - width..=m] != *query {
                continue;
            }
            let start = m + 1;
            if start >= history.len() {
                continue;
            }
            let take = (NGRAM_DRAFT_TOKENS - draft.len()).min(history.len() - start);
            draft.extend_from_slice(&history[start..start + take]);
        }
    }
}
