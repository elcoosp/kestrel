//! Full hybrid forward pass (§12 Days 4–8): embed → every layer
//! (`GDN` delta rule or sparse QSA attention per the hybrid mask) →
//! `top-k` `MoE` FFN → final norm → `lm_head`, with per-layer routing
//! traces and chunkwise GDN prefill (§10.1 intra-chunk matmuls +
//! inter-chunk state carry).
//!
//! The forward is the §14 "model" responsibility of `kestrel-core` and
//! is built on the crate's real state components: [`crate::gdn`]
//! (delta rule + geometry) and [`crate::kv::PagedKv`] (Q8 paged KV,
//! `CoW`). Weights are plain `f32` matrices ([`ModelWeights`]); no
//! trained checkpoint ships in the repo, so
//! [`ModelWeights::for_config`] derives a deterministic synthetic
//! parameterization from a seed — the *mechanism* is the deliverable,
//! and every consumer (tests, bench, example) feeds it through the
//! same public API a real `.q4m4`-derived tensor set would use.
//!
//! Two execution paths exist by design and are compared by the row's
//! exit gate (`crates/kestrel-core/tests/row2_forward_gate.rs`):
//! - [`ForwardState::prefill`] — chunked GDN recurrence over
//!   `page_tokens` windows (different reduction order, §10.1), and
//! - [`ForwardState::decode_step`] — the sequential scalar reference
//!   built directly on [`crate::delta_rule_step`] (§5.2 batch
//!   invariance).
//!
//! Numerics note (§10.1): prefill and decode differ in float order;
//! determinism is defined *given the same chunk schedule*, and the
//! prefill path is bitwise reproducible run-to-run.

use crate::config::ModelConfig;
use crate::gdn::{GdnGeom, GdnInput, delta_rule_step};
use crate::kv::{PagedKv, dequantize_q8a32, quantize_q8a32};

const RMS_EPS: f32 = 1e-6;
/// Sparse page candidates per attention query (§5.5 `qsa_block_select`
/// caps the KV traffic by scoring `q · mean-pooled-K` per 64-token page
/// and keeping the best pages; the plan cap is 64 pages at 128k, the
/// reference model uses 8 so the selected set stays the inner loop).
/// Public because the decode-stack graph (§6) bakes the same selection
/// width into its `qsa_select_pages` dispatch.
pub const SELECT_PAGES: usize = 8;
/// Selection tie-band: router and page rankings quantize to this grid
/// so near-tie values (within the float reassociation noise between
/// execution paths, §10.1 numerics note) cannot flip the selected set —
/// Axiom 5 batch-invariant determinism. Values inside the band rank by
/// index, identically on every path.
const TIE_EPS: f32 = 1e-5;

/// Quantize a ranking score onto the [`TIE_EPS`] grid.
fn tie_key(v: f32) -> f32 {
    (v / TIE_EPS).round() * TIE_EPS
}

/// Per-token GDN projections of one window (pre-sigmoid β/α).
struct GdnProj {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta_raw: Vec<f32>,
    alpha_raw: Vec<f32>,
}

/// One stashed `(rope'd K, V)` pair of a window token.
type StashedKv = (Vec<f32>, Vec<f32>);
/// Per-window stash: one `(K, V)` per token, per QSA layer.
type WindowKv = Vec<Vec<StashedKv>>;

/// Per-layer context for the QSA attention phase of one window.
struct QsaPassCtx<'a> {
    cfg: &'a ModelConfig,
    /// Pre-attention norm gains of the layer.
    gains: &'a [f32],
    /// QSA-layer ordinal of the layer.
    ordinal: usize,
    /// Absolute position of the window's first token.
    window_start: u32,
}

/// Errors from the forward pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ForwardError {
    /// A token id is outside `[0, vocab)`.
    TokenOutOfRange {
        /// The offending token id.
        token: u32,
        /// The configured vocabulary size.
        vocab: usize,
    },
    /// The [`ModelConfig`] itself fails structural validation.
    InvalidConfig(String),
    /// A weight matrix does not match the geometry [`ModelConfig`]
    /// implies.
    ShapeMismatch {
        /// Which tensor failed.
        what: String,
        /// Element count the config implies.
        expected: usize,
        /// Element count the weights carry.
        actual: usize,
    },
}

impl core::fmt::Display for ForwardError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ForwardError::TokenOutOfRange { token, vocab } => {
                write!(f, "token {token} out of range for vocab {vocab}")
            }
            ForwardError::InvalidConfig(msg) => write!(f, "invalid model config: {msg}"),
            ForwardError::ShapeMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected {expected} elems, got {actual}"),
        }
    }
}

impl std::error::Error for ForwardError {}

/// Row-major `f32` matrix with a dot-product matvec
/// (`y[r] = Σ_k W[r,k]·x[k]`).
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    /// Row count.
    pub rows: usize,
    /// Column count.
    pub cols: usize,
    /// `rows × cols` values, row-major.
    pub data: Vec<f32>,
}

impl Matrix {
    /// Zero matrix.
    #[must_use]
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Row `r` as a slice.
    ///
    /// # Panics
    /// Panics if `r >= rows` (same contract as slice indexing).
    #[must_use]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// `y = W·x` in fixed row-major reduction order (deterministic).
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        self.data
            .chunks_exact(self.cols)
            .map(|row| row.iter().zip(x).map(|(w, &v)| w * v).sum())
            .collect()
    }
}

/// GDN layer projections (§5.4): fused q/k/v/β/α in-projections and the
/// out-projection. β/α raw outputs are squashed through the sigmoid in
/// the forward to keep them in (0, 1).
#[derive(Debug, Clone, PartialEq)]
pub struct GdnLayerWeights {
    /// `qk_total × d_model` (`qk_total` = `qk_heads × head_dim`).
    pub wq: Matrix,
    /// `qk_total × d_model`.
    pub wk: Matrix,
    /// `v_total × d_model` (`v_total` = `v_heads × head_dim`).
    pub wv: Matrix,
    /// `v_heads × d_model`, raw β pre-sigmoid.
    pub w_beta: Matrix,
    /// `v_heads × d_model`, raw α pre-sigmoid.
    pub w_alpha: Matrix,
    /// `d_model × v_total`.
    pub wo: Matrix,
}

/// QSA layer projections (§5.5) with `RoPE` applied to q/k in the
/// forward.
#[derive(Debug, Clone, PartialEq)]
pub struct QsaLayerWeights {
    /// `heads × head_dim × d_model`.
    pub wq: Matrix,
    /// `kv_heads × head_dim × d_model`.
    pub wk: Matrix,
    /// `kv_heads × head_dim × d_model`.
    pub wv: Matrix,
    /// `d_model × heads × head_dim`.
    pub wo: Matrix,
}

/// `top-k` routed `MoE` FFN (§5.3): one router and per-expert
/// gate/up/down MLPs.
#[derive(Debug, Clone, PartialEq)]
pub struct MoEWeights {
    /// `n_experts × d_model` router.
    pub router: Matrix,
    /// Per-expert `expert_inter × d_model` gate projection.
    pub gate: Vec<Matrix>,
    /// Per-expert `expert_inter × d_model` up projection.
    pub up: Vec<Matrix>,
    /// Per-expert `d_model × expert_inter` down projection.
    pub down: Vec<Matrix>,
}

/// Attention block of one layer: GDN or QSA per the hybrid mask.
#[derive(Debug, Clone, PartialEq)]
pub enum AttnWeights {
    /// `GatedDeltaNet` layer.
    Gdn(GdnLayerWeights),
    /// Sparse-attention layer.
    Qsa(QsaLayerWeights),
}

/// One transformer block: pre-attention norm, attention, pre-`MoE`
/// norm, `MoE` FFN (every layer carries a `MoE` per §5.7's dispatch
/// inventory).
#[derive(Debug, Clone, PartialEq)]
pub struct LayerWeights {
    /// `RMSNorm` gains, `d_model`.
    pub norm_attn: Vec<f32>,
    /// `RMSNorm` gains, `d_model`.
    pub norm_moe: Vec<f32>,
    /// Attention weights (GDN or QSA).
    pub attn: AttnWeights,
    /// `MoE` FFN weights.
    pub moe: MoEWeights,
}

/// The native MTP head (§0.3 "native MTP head", §7.2 source 2): the
/// draft-time block's parameters — "MTP block → `Q4A32`" in the §4.5
/// precision order, "MTP incremental active ~0.4B ≈ 0.27 GB/draft
/// step" (§0.3, the `B_draft` term the §7.4 gain charges per pass).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpWeights {
    /// The block's `RMSNorm` gains, `d_model` ("rmsnorm → `mtp_block`",
    /// §7.2).
    pub norm: Vec<f32>,
    /// The block's `d_model × d_model` transform, fused with the
    /// residual the §5.6 inventory's `mtp_block` primitive adds.
    pub proj: Matrix,
}

/// Whole-model parameters ([`ForwardState`] consumes these).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelWeights {
    /// `vocab × d_model` embedding table.
    pub embed: Matrix,
    /// One block per `n_layers`, ordered.
    pub layers: Vec<LayerWeights>,
    /// Final `RMSNorm` gains, `d_model`.
    pub final_norm: Vec<f32>,
    /// `vocab × d_model` `lm_head`.
    pub lm_head: Matrix,
    /// The native MTP head (§7.2 source 2; shared `lm_head` — the
    /// chain's head reads the same matrix, masked rows only).
    pub mtp: MtpWeights,
}

/// One recorded routing decision (§12 Days 4–8 "record per-layer
/// routing traces"; consumed by the Days 9–12 ρ/`m(W)` measurement).
#[derive(Debug, Clone, PartialEq)]
pub struct RoutingEvent {
    /// Layer ordinal (0-based over `n_layers`).
    pub layer: usize,
    /// Absolute token position.
    pub pos: u32,
    /// Selected `(expert_id, weight)` pairs, router-rank order.
    pub selections: Vec<(u32, f32)>,
}

/// Sink for per-layer routing traces.
#[derive(Debug, Clone, Default)]
pub struct RoutingTraceRecorder {
    events: Vec<RoutingEvent>,
}

impl RoutingTraceRecorder {
    /// Empty recorder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Recorder over pre-built events — the recorded-trace path
    /// (`crate::trace::RecordedTrace` re-loads a session's events into
    /// a fresh recorder so the Days 9–12 ρ measurement consumes a
    /// persisted `.ktrc` exactly like a live capture).
    #[must_use]
    pub fn from_events(events: Vec<RoutingEvent>) -> Self {
        Self { events }
    }

    /// Recorded events in append order (layer-major within a window).
    #[must_use]
    pub fn events(&self) -> &[RoutingEvent] {
        &self.events
    }

    /// Number of recorded events.
    #[must_use]
    pub fn len(&self) -> usize {
        self.events.len()
    }

    /// Whether nothing has been recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.events.is_empty()
    }
}

/// Dequantized mirror of one physical KV page, rebuilt incrementally
/// from [`PagedKv::read_token`] so attention never re-quantizes a page
/// per query. `k`/`v` are laid out `[slot][n_qsa × kv_half]` (the
/// `token_offset` order), `k_sum` is the running per-element K sum over
/// the filled slots (mean-pooled K for block scoring, §5.5).
#[derive(Debug)]
struct PageCache {
    /// Exclusive end position covered (`start + filled`).
    end_pos: u32,
    k: Vec<f32>,
    v: Vec<f32>,
    k_sum: Vec<f32>,
}

/// Stateful forward engine over one session: GDN layer states, paged KV
/// with a dequant page cache, and the absolute position.
#[derive(Debug)]
pub struct ForwardState {
    config: ModelConfig,
    geom: GdnGeom,
    /// One state slice per GDN layer (ordinal, not model layer id).
    /// Under the §8.3 `gdn_state=f16` flag this is the f32
    /// materialization of [`Self::f16_store`] — the values the
    /// recurrence reads and the store commits back.
    gdn_states: Vec<Vec<f32>>,
    /// §8.3 committed-state store when `gdn_state_f16` is armed: one
    /// f16-halves slice per GDN layer. Compute still accumulates f32
    /// (the recurrence is untouched); the state each window commits —
    /// and each snapshot captures — is the store's f16-rounded values
    /// (the plan's halved state traffic; drift is the Days 27–28 eval
    /// quantity).
    f16_store: Vec<Vec<u16>>,
    kv: PagedKv,
    table: Vec<u32>,
    kv_len: u32,
    pos: u32,
    /// Cache indexed by physical page id.
    page_cache: Vec<Option<PageCache>>,
}

/// Committed state of one [`ForwardState`], captured for snapshot /
/// resume (the host-side content of the §8.2 snapshot object: GDN
/// states, raw Q8 KV pages, block table, token position). Capture and
/// resume are byte-exact: a resumed state continues generation with
/// outputs identical to the original.
#[derive(Debug, Clone, PartialEq)]
pub struct ForwardCapture {
    /// One committed state slice per GDN layer (ordinal order).
    pub gdn_states: Vec<Vec<f32>>,
    /// Raw Q8 page contents for every block-table entry, in table
    /// order (position `i` of `table` references `kv_pages[i]`).
    pub kv_pages: Vec<crate::kv::KvPageBytes>,
    /// Block table: logical page `i` → capture-local page index.
    pub table: Vec<u32>,
    /// Committed KV length in tokens.
    pub kv_len: u32,
    /// Absolute position of the next token.
    pub pos: u32,
}

impl ForwardState {
    /// Fresh state for `config` (zeroed GDN states, empty KV).
    #[must_use]
    pub fn new(config: &ModelConfig) -> Self {
        let geom = GdnGeom::from_config(config);
        let gdn_states = (0..config.n_gdn_layers)
            .map(|_| vec![0.0f32; geom.state_elems()])
            .collect();
        let f16_store = if config.gdn_state_f16 {
            (0..config.n_gdn_layers)
                .map(|_| vec![0u16; geom.state_elems()])
                .collect()
        } else {
            Vec::new()
        };
        Self {
            config: config.clone(),
            geom,
            gdn_states,
            f16_store,
            kv: PagedKv::from_config(config),
            table: Vec::new(),
            kv_len: 0,
            pos: 0,
            page_cache: Vec::new(),
        }
    }

    /// §8.3 f16 store: materialize the committed halves into the f32
    /// compute slices (window start). Exact — the store holds the
    /// committed values' bits.
    fn materialize_states(&mut self) {
        if !self.config.gdn_state_f16 {
            return;
        }
        for (dst, src) in self.gdn_states.iter_mut().zip(&self.f16_store) {
            for (d, &h) in dst.iter_mut().zip(src) {
                *d = crate::f16::f16_to_f32(h);
            }
        }
    }

    /// §8.3 f16 store: commit the f32 compute slices through the f16
    /// halves (window end) — the state the next window, capture, and
    /// snapshot see — then reflect the store back so the compute
    /// slices hold exactly the committed values.
    fn commit_states(&mut self) {
        if !self.config.gdn_state_f16 {
            return;
        }
        for (src, dst) in self.gdn_states.iter().zip(self.f16_store.iter_mut()) {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = crate::f16::f32_to_f16(*s);
            }
        }
        self.materialize_states();
    }

    /// Absolute position of the next token.
    #[must_use]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Committed KV length in tokens.
    #[must_use]
    pub fn kv_len(&self) -> u32 {
        self.kv_len
    }

    /// Committed block-table pages (logical KV pages).
    #[must_use]
    pub fn kv_page_count(&self) -> usize {
        self.table.len()
    }

    /// Committed Q8 KV view of QSA-layer ordinal `qsa_ordinal` (§5.5
    /// decode-graph staging): the compact per-slot layout the two-CB
    /// loop stages into the GPU KV buffers and the decode-stack CPU
    /// oracle consumes — one structure, one source of truth (the raw
    /// bytes/scales the paged store holds for the layer, plus each
    /// committed page's running K sum for `qsa_block_select` scoring).
    #[must_use]
    pub fn qsa_kv(&self, qsa_ordinal: usize) -> crate::kv::QsaLayerKv {
        self.kv
            .export_layer_kv(&self.table, self.kv_len, qsa_ordinal)
    }

    /// Dequantized `(k, v)` of committed token `pos` for one QSA-layer
    /// ordinal (`kv_heads × head_dim` each) — the store's own read,
    /// layer-sliced.
    #[must_use]
    pub fn kv_read_token_dequant(&self, qsa_ordinal: usize, pos: u32) -> (Vec<f32>, Vec<f32>) {
        let (k, v) = self.kv.read_token(&self.table, pos);
        let half = self.config.qsa_kv_heads * self.config.qsa_head_dim;
        let lo = qsa_ordinal * half;
        (k[lo..lo + half].to_vec(), v[lo..lo + half].to_vec())
    }

    /// Committed GDN state of GDN-layer ordinal `layer`.
    #[must_use]
    pub fn gdn_state(&self, layer: usize) -> Option<&[f32]> {
        self.gdn_states.get(layer).map(Vec::as_slice)
    }

    /// Current [`ModelConfig`] (cloned at construction).
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Prefill `tokens` in `page_tokens` windows through the full
    /// hybrid stack. Returns the post-stack hidden state per token, in
    /// order. GDN layers run the chunkwise recurrence (§10.1); QSA
    /// layers run sparse attention over cached pages plus the
    /// intra-window tokens; `MoE` layers record routing into `trace`
    /// when given.
    ///
    /// # Errors
    /// [`ForwardError::TokenOutOfRange`] for an invalid token id;
    /// [`ForwardError::ShapeMismatch`] when `weights` disagree with the
    /// config this state was built from.
    pub fn prefill(
        &mut self,
        weights: &ModelWeights,
        tokens: &[u32],
        mut trace: Option<&mut RoutingTraceRecorder>,
    ) -> Result<Vec<Vec<f32>>, ForwardError> {
        weights.validate(&self.config)?;
        let mut outs = Vec::with_capacity(tokens.len());
        for window in tokens.chunks(self.config.page_tokens) {
            outs.extend(self.run_window(weights, window, &mut trace)?);
        }
        Ok(outs)
    }

    /// One sequential decode step (the §5.2 batch-invariant scalar
    /// reference path): GDN via [`crate::delta_rule_step`], QSA over
    /// cached pages plus self, `MoE` with optional routing trace.
    /// Returns the post-stack hidden state.
    ///
    /// # Errors
    /// See [`ForwardState::prefill`].
    pub fn decode_step(
        &mut self,
        weights: &ModelWeights,
        token: u32,
        mut trace: Option<&mut RoutingTraceRecorder>,
    ) -> Result<Vec<f32>, ForwardError> {
        weights.validate(&self.config)?;
        if usize::try_from(token).is_ok_and(|t| t >= self.config.vocab) {
            return Err(ForwardError::TokenOutOfRange {
                token,
                vocab: self.config.vocab,
            });
        }
        Ok(self.run_window(weights, &[token], &mut trace)?.remove(0))
    }

    /// Final `RMSNorm` + `lm_head`: `logits = lm_head · rmsnorm(hidden)`.
    ///
    /// # Errors
    /// [`ForwardError::ShapeMismatch`] on a dimension mismatch.
    pub fn logits(&self, weights: &ModelWeights, hidden: &[f32]) -> Result<Vec<f32>, ForwardError> {
        let normed = rmsnorm(hidden, &weights.final_norm)?;
        Ok(weights.lm_head.matvec(&normed))
    }

    /// Capture the committed state (§8.2): GDN slices, raw Q8 pages,
    /// block table, `kv_len`, `pos`. The dequant page cache is derived
    /// state and is rebuilt lazily on resume, so it is not captured.
    ///
    /// # Panics
    /// Panics if the block table references a page missing from the
    /// store (internal invariant; never reachable through the public
    /// append/decode API).
    #[must_use]
    pub fn capture(&self) -> ForwardCapture {
        // Block-table entries are distinct physical pages within one
        // session, so table order is a canonical page order; entries are
        // renumbered 0..n against `kv_pages` (physical ids are local to
        // a store and do not transfer).
        let kv_pages = self
            .table
            .iter()
            .map(|&id| self.kv.export_page(id).expect("block table page missing"))
            .collect();
        ForwardCapture {
            gdn_states: self.gdn_states.clone(),
            kv_pages,
            table: (0..u32::try_from(self.table.len()).unwrap_or(u32::MAX)).collect(),
            kv_len: self.kv_len,
            pos: self.pos,
        }
    }

    /// Resume from a [`ForwardState::capture`] of a state built from the
    /// same [`ModelConfig`]: an independent copy that continues
    /// generation with outputs identical to the captured state. The
    /// plan's fork/branch `CoW` page sharing (§8.4) is a GPU-memory
    /// optimization; host-side resume imports private page copies.
    ///
    /// # Panics
    /// Panics when `capture` geometry disagrees with `config` (GDN slice
    /// lengths, page byte counts) — captures only come from states built
    /// from this config.
    #[must_use]
    pub fn resume(config: &ModelConfig, capture: &ForwardCapture) -> Self {
        let mut state = Self::new(config);
        assert_eq!(
            capture.gdn_states.len(),
            state.gdn_states.len(),
            "capture GDN layer count != config layer count"
        );
        for (dst, src) in state.gdn_states.iter_mut().zip(&capture.gdn_states) {
            assert_eq!(
                dst.len(),
                src.len(),
                "capture GDN slice length != config geometry"
            );
            dst.clone_from(src);
        }
        // §8.3 f16 store: the capture carries the committed (f16-
        // representable) values — rebuild the halves store and reflect
        // it back so the compute slices hold exactly the stored bits.
        if config.gdn_state_f16 {
            state.f16_store = state
                .gdn_states
                .iter()
                .map(|s| s.iter().map(|&v| crate::f16::f32_to_f16(v)).collect())
                .collect();
            state.commit_states();
        }
        state.table = capture
            .kv_pages
            .iter()
            .map(|page| state.kv.import_page(page.clone()))
            .collect();
        assert_eq!(
            state.table.len(),
            capture.table.len(),
            "capture table length must match imported page count"
        );
        state.kv_len = capture.kv_len;
        state.pos = capture.pos;
        state
    }

    /// Fallible [`ForwardState::resume`]: validates the capture's
    /// geometry against `config` and returns
    /// [`ForwardError::ShapeMismatch`] instead of panicking. The path
    /// foreign (corrupt or third-party `.kpfx`) snapshot restore blocks
    /// take — the daemon must reject them with an error frame, never
    /// abort. A capture that passes validation resumes through the
    /// identical (assert-guarded) [`ForwardState::resume`] path.
    ///
    /// # Errors
    /// [`ForwardError::ShapeMismatch`] on any GDN slice length, page
    /// byte count, or table/page-count disagreement.
    pub fn try_resume(
        config: &ModelConfig,
        capture: &ForwardCapture,
    ) -> Result<Self, ForwardError> {
        let probe = Self::new(config);
        if capture.gdn_states.len() != probe.gdn_states.len() {
            return Err(ForwardError::ShapeMismatch {
                what: "capture GDN layer count".to_string(),
                expected: probe.gdn_states.len(),
                actual: capture.gdn_states.len(),
            });
        }
        for (i, (dst, src)) in probe.gdn_states.iter().zip(&capture.gdn_states).enumerate() {
            if dst.len() != src.len() {
                return Err(ForwardError::ShapeMismatch {
                    what: format!("capture GDN slice {i} length"),
                    expected: dst.len(),
                    actual: src.len(),
                });
            }
        }
        if capture.table.len() != capture.kv_pages.len() {
            return Err(ForwardError::ShapeMismatch {
                what: "capture block table length".to_string(),
                expected: capture.kv_pages.len(),
                actual: capture.table.len(),
            });
        }
        for (i, page) in capture.kv_pages.iter().enumerate() {
            probe
                .kv
                .validate_page_bytes(page)
                .map_err(|(expected, actual)| ForwardError::ShapeMismatch {
                    what: format!("capture KV page {i} byte count"),
                    expected,
                    actual,
                })?;
        }
        Ok(Self::resume(config, capture))
    }

    /// GDN-layer ordinal of model layer `l` (count of GDN layers below
    /// it).
    fn gdn_ordinal(&self, l: usize) -> usize {
        (0..l).filter(|&i| !self.config.is_qsa_layer(i)).count()
    }

    /// QSA-layer ordinal of model layer `l`.
    fn qsa_ordinal(&self, l: usize) -> usize {
        (0..l).filter(|&i| self.config.is_qsa_layer(i)).count()
    }

    /// Bring the dequant page cache up to the committed KV length:
    /// dequantize only the tokens appended since the last refresh.
    fn refresh_page_cache(&mut self) {
        let pt = self.config.page_tokens;
        let pages = self.table.len();
        if self.page_cache.len() < self.kv.page_count() {
            self.page_cache.resize_with(self.kv.page_count(), || None);
        }
        for p in 0..pages {
            let id = usize::try_from(self.table[p]).unwrap_or(usize::MAX);
            let start = u32::try_from(p * pt).unwrap_or(u32::MAX);
            let end = self
                .kv_len
                .min(start + u32::try_from(pt).unwrap_or(u32::MAX));
            if end <= start {
                continue;
            }
            let sum_len =
                self.config.n_qsa_layers * self.config.qsa_kv_heads * self.config.qsa_head_dim;
            if matches!(self.page_cache[id].as_ref(), Some(c) if c.end_pos >= end) {
                continue;
            }
            if self.page_cache[id].is_none() {
                self.page_cache[id] = Some(PageCache {
                    end_pos: start,
                    k: Vec::new(),
                    v: Vec::new(),
                    k_sum: vec![0.0; sum_len],
                });
            }
            let Some(entry) = self.page_cache[id].as_mut() else {
                continue;
            };
            for pos in entry.end_pos..end {
                let (k, v) = self.kv.read_token(&self.table, pos);
                for (sum, x) in entry.k_sum.iter_mut().zip(&k) {
                    *sum += *x;
                }
                entry.k.extend_from_slice(&k);
                entry.v.extend_from_slice(&v);
            }
            entry.end_pos = end;
        }
    }

    /// Process one window of tokens layer-major. This is the shared
    /// body of both paths; only the GDN recurrence differs (chunked vs
    /// sequential), which is what the row's exit gate measures.
    fn run_window(
        &mut self,
        weights: &ModelWeights,
        window: &[u32],
        trace: &mut Option<&mut RoutingTraceRecorder>,
    ) -> Result<Vec<Vec<f32>>, ForwardError> {
        let cfg = self.config.clone();
        let window_start = self.pos;
        for &tok in window {
            if usize::try_from(tok).is_ok_and(|t| t >= cfg.vocab) {
                return Err(ForwardError::TokenOutOfRange {
                    token: tok,
                    vocab: cfg.vocab,
                });
            }
        }
        self.refresh_page_cache();
        // §8.3 f16 store: read the committed halves into the compute
        // slices before any layer runs.
        self.materialize_states();

        // Per-token activations for the window.
        let mut xs: Vec<Vec<f32>> = window
            .iter()
            .map(|&tok| {
                let r = usize::try_from(tok).unwrap_or(0);
                weights.embed.row(r).to_vec()
            })
            .collect();

        // Stashed per-QSA-layer K/V for the window, appended to the
        // store after the whole window (attention reads the cache plus
        // these stashed intra-window vectors instead).
        let mut pending_kv: WindowKv = vec![Vec::new(); cfg.n_qsa_layers];

        for (l, lw) in weights.layers.iter().enumerate() {
            match &lw.attn {
                AttnWeights::Gdn(gw) => {
                    let ordinal = self.gdn_ordinal(l);
                    self.gdn_pass(gw, &lw.norm_attn, ordinal, window, &mut xs)?;
                }
                AttnWeights::Qsa(qw) => {
                    let ctx = QsaPassCtx {
                        cfg: &cfg,
                        gains: &lw.norm_attn,
                        ordinal: self.qsa_ordinal(l),
                        window_start,
                    };
                    self.qsa_pass(qw, &ctx, &mut xs, &mut pending_kv)?;
                }
            }
            self.moe_pass(lw, l, window_start, &mut xs, trace)?;
        }
        // Commit the window's KV (one append per token, store order).
        for t_off in 0..window.len() {
            let mut k_all = Vec::with_capacity(cfg.n_qsa_layers * self.kv.kv_elems());
            let mut v_all = Vec::with_capacity(k_all.capacity());
            for slots in &pending_kv {
                k_all.extend_from_slice(&slots[t_off].0);
                v_all.extend_from_slice(&slots[t_off].1);
            }
            self.kv
                .append_token(&mut self.table, &mut self.kv_len, &k_all, &v_all);
        }
        self.pos += u32::try_from(window.len()).unwrap_or(u32::MAX);
        // §8.3 f16 store: commit the window's post-recurrence states
        // through the halves (compute stayed f32; the store rounds).
        self.commit_states();
        Ok(xs)
    }

    /// GDN attention phase over one window: project every token, then
    /// commit either through the sequential delta rule (single-token
    /// window = the decode reference path) or the chunkwise recurrence.
    fn gdn_pass(
        &mut self,
        gw: &GdnLayerWeights,
        gains: &[f32],
        ordinal: usize,
        window: &[u32],
        xs: &mut [Vec<f32>],
    ) -> Result<(), ForwardError> {
        let projs: Vec<GdnProj> = xs
            .iter()
            .map(|x| {
                let h = rmsnorm(x, gains)?;
                Ok(GdnProj {
                    q: gw.wq.matvec(&h),
                    k: gw.wk.matvec(&h),
                    v: gw.wv.matvec(&h),
                    beta_raw: gw.w_beta.matvec(&h),
                    alpha_raw: gw.w_alpha.matvec(&h),
                })
            })
            .collect::<Result<_, ForwardError>>()?;
        let outs = if window.len() == 1 {
            // Sequential scalar reference (§5.2): the decode path
            // commits through the existing delta rule.
            let first = &projs[0];
            let input = GdnInput {
                q: first.q.clone(),
                k: first.k.clone(),
                v: first.v.clone(),
                beta: sigmoid_vec(&first.beta_raw),
                alpha: sigmoid_vec(&first.alpha_raw),
            };
            vec![delta_rule_step(
                &mut self.gdn_states[ordinal],
                &self.geom,
                &input,
            )]
        } else {
            chunked_gdn_window(&mut self.gdn_states[ordinal], &self.geom, &projs)
        };
        for (x, o) in xs.iter_mut().zip(outs) {
            let proj = gw.wo.matvec(&o);
            for (xi, p) in x.iter_mut().zip(proj) {
                *xi += p;
            }
        }
        Ok(())
    }

    /// QSA attention phase over one window: per token, stash the
    /// `RoPE`'d K and V first (so the attention set includes self),
    /// then attend over sparse page candidates plus the intra-window.
    fn qsa_pass(
        &mut self,
        qw: &QsaLayerWeights,
        ctx: &QsaPassCtx<'_>,
        xs: &mut [Vec<f32>],
        pending_kv: &mut WindowKv,
    ) -> Result<(), ForwardError> {
        for (t_off, x) in xs.iter_mut().enumerate() {
            let h = rmsnorm(x, ctx.gains)?;
            let pos = ctx.window_start + u32::try_from(t_off).unwrap_or(u32::MAX);
            let k_t = rope_rows(
                &qw.wk.matvec(&h),
                ctx.cfg.qsa_head_dim,
                pos,
                ctx.cfg.rope_theta,
            );
            let v_t = qw.wv.matvec(&h);
            // Mirror the Q8 KV store (§5.5 `qkv_rope_append` writes
            // Q8A32): the window's attention reads the same decoded
            // values the paged store holds, so prefill and decode see
            // identical K/V.
            let k_q8 = q8_round_trip(&k_t);
            let v_q8 = q8_round_trip(&v_t);
            pending_kv[ctx.ordinal].push((k_q8, v_q8));
            let win = QsaWindow {
                cfg: ctx.cfg,
                table: &self.table,
                cache: &self.page_cache,
                window_start: ctx.window_start,
                q_layer: ctx.ordinal,
                pending: &pending_kv[ctx.ordinal],
            };
            let attn_out = qsa_attention(&win, qw, &h, pos);
            let proj = qw.wo.matvec(&attn_out);
            for (xi, p) in x.iter_mut().zip(proj) {
                *xi += p;
            }
        }
        Ok(())
    }

    /// `MoE` phase over one window (every layer, §5.7), recording
    /// routing events when `trace` is present.
    fn moe_pass(
        &mut self,
        lw: &LayerWeights,
        layer: usize,
        window_start: u32,
        xs: &mut [Vec<f32>],
        trace: &mut Option<&mut RoutingTraceRecorder>,
    ) -> Result<(), ForwardError> {
        for (t_off, x) in xs.iter_mut().enumerate() {
            let h = rmsnorm(x, &lw.norm_moe)?;
            let (out, sel) = moe_forward(&lw.moe, &h, &self.config);
            for (xi, m) in x.iter_mut().zip(out) {
                *xi += m;
            }
            if let Some(t) = trace.as_mut() {
                t.events.push(RoutingEvent {
                    layer,
                    pos: window_start + u32::try_from(t_off).unwrap_or(u32::MAX),
                    selections: sel,
                });
            }
        }
        Ok(())
    }
}

/// Per-v-head window context for the intra-chunk solve.
struct GdnHeadWindow<'a> {
    kmat: &'a [Vec<f32>],
    vmat: &'a [Vec<f32>],
    log_gamma: &'a [f32],
    beta: &'a [f32],
    s_off: usize,
    dim: usize,
    count: usize,
}

/// Intra-chunk solve (§10.1): build `d_s = γ_s·(S₀·k_s)` and
/// forward-substitute `(I + L)·e = v − d` with
/// `L[s][r] = (γ_s/γ_{r+1})·β_r·(k_r·k_s)` (decay from token r+1
/// through token s−1; γ ratios evaluated in log space).
fn gdn_window_errors(state: &[f32], win: &GdnHeadWindow<'_>) -> Vec<Vec<f32>> {
    let GdnHeadWindow {
        kmat,
        vmat,
        log_gamma,
        beta,
        s_off,
        dim,
        count,
    } = *win;
    let base: Vec<Vec<f32>> = kmat
        .iter()
        .enumerate()
        .map(|(s, k)| {
            let mut dk = vec![0.0f32; dim];
            for (i, dv) in dk.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (j, kj) in k.iter().enumerate() {
                    acc += state[s_off + i * dim + j] * kj;
                }
                *dv = log_gamma[s].exp() * acc;
            }
            dk
        })
        .collect();
    let mut errs: Vec<Vec<f32>> = Vec::with_capacity(count);
    for s in 0..count {
        let mut es = vmat[s].clone();
        for (ev, bv) in es.iter_mut().zip(&base[s]) {
            *ev -= *bv;
        }
        for r in 0..s {
            let mut kd = 0.0f32;
            for (kr, ks) in kmat[r].iter().zip(&kmat[s]) {
                kd += kr * ks;
            }
            let coef = (log_gamma[s] - log_gamma[r + 1]).exp() * beta[r] * kd;
            if coef != 0.0 {
                for (ev, er) in es.iter_mut().zip(&errs[r]) {
                    *ev -= coef * er;
                }
            }
        }
        errs.push(es);
    }
    errs
}

/// Chunkwise GDN recurrence over a window (§10.1): per v-head, build the
/// strictly-lower triangular decay-corrected intra-chunk matrix
/// `L[s][r] = (γ_s/γ_{r+1})·β_r·(k_r·k_s)`, forward-substitute the
/// error vectors `e = v − γ·S₀k − L·e` (one `C×C` solve instead of `C`
/// state round-trips), emit outputs
/// `O_t = γ_{t+1}·S₀q_t + Σ_{s≤t} (γ_{t+1}/γ_{s+1})·β_s·(k_s·q_t)·e_s`,
/// and carry the state once:
/// `S_end = γ_C·S₀ + Σ_s (γ_C/γ_{s+1})·β_s·e_s·k_sᵀ`.
/// γ ratios are evaluated in log space,
/// `exp(ln γ_s − ln γ_r)`, because a raw cumulative product underflows
/// `f32` across a 64-token window (α≈0.5 → `γ_C`≈5e−20, worse for small
/// α) and a 0/0 ratio would poison the state with `NaN`. Algebraically
/// identical to the sequential delta rule; only the reduction order
/// differs (§10.1 numerics note).
fn chunked_gdn_window(state: &mut [f32], geom: &GdnGeom, projs: &[GdnProj]) -> Vec<Vec<f32>> {
    let count = projs.len();
    let dim = geom.head_dim;
    let group = geom.group().max(1);
    let mut outs = vec![vec![0.0f32; geom.v_heads * dim]; count];
    for head in 0..geom.v_heads {
        let qk = head / group;
        let s_off = head * dim * dim;
        // β/α are stored raw (pre-sigmoid); squash them here so the
        // chunked path sees the same (0,1) values as the decode path.
        let alpha: Vec<f32> = projs
            .iter()
            .map(|p| 1.0 / (1.0 + (-p.alpha_raw[head]).exp()))
            .collect();
        let beta: Vec<f32> = projs
            .iter()
            .map(|p| 1.0 / (1.0 + (-p.beta_raw[head]).exp()))
            .collect();
        let mut log_gamma = vec![0.0f32; count + 1];
        for (t, a) in alpha.iter().enumerate() {
            log_gamma[t + 1] = log_gamma[t] + a.ln();
        }
        let kmat: Vec<Vec<f32>> = projs
            .iter()
            .map(|p| p.k[qk * dim..(qk + 1) * dim].to_vec())
            .collect();
        let qmat: Vec<Vec<f32>> = projs
            .iter()
            .map(|p| p.q[qk * dim..(qk + 1) * dim].to_vec())
            .collect();
        let vmat: Vec<Vec<f32>> = projs
            .iter()
            .map(|p| p.v[head * dim..(head + 1) * dim].to_vec())
            .collect();
        let head_win = GdnHeadWindow {
            kmat: &kmat,
            vmat: &vmat,
            log_gamma: &log_gamma,
            beta: &beta,
            s_off,
            dim,
            count,
        };
        let errs = gdn_window_errors(state, &head_win);
        // Outputs: O_t = γ_{t+1}·(S₀·q_t) + Σ_{s≤t} coef_s·e_s.
        for t in 0..count {
            let carried = log_gamma[t + 1].exp();
            let mut o = vec![0.0f32; dim];
            for (i, ov) in o.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (j, qv) in qmat[t].iter().enumerate() {
                    acc += state[s_off + i * dim + j] * qv;
                }
                *ov = carried * acc;
            }
            for s in 0..=t {
                let mut kq = 0.0f32;
                for (ks, qt) in kmat[s].iter().zip(&qmat[t]) {
                    kq += ks * qt;
                }
                let coef = (log_gamma[t + 1] - log_gamma[s + 1]).exp() * beta[s] * kq;
                for (ov, ev) in o.iter_mut().zip(&errs[s]) {
                    *ov += coef * ev;
                }
            }
            outs[t][head * dim..(head + 1) * dim].copy_from_slice(&o);
        }
        // State carry: S_end = γ_C·S₀ + Σ_s (γ_C/γ_{s+1})·β_s·e_s·k_sᵀ.
        let mut delta = vec![0.0f32; dim * dim];
        for s in 0..count {
            let w = (log_gamma[count] - log_gamma[s + 1]).exp() * beta[s];
            for i in 0..dim {
                for j in 0..dim {
                    delta[i * dim + j] += w * errs[s][i] * kmat[s][j];
                }
            }
        }
        for (idx, dv) in delta.iter().enumerate() {
            state[s_off + idx] = state[s_off + idx] * log_gamma[count].exp() + dv;
        }
    }
    outs
}

/// Q8A32 round trip with the store's grouping (one scale per 32
/// elements): the decoded values attention consumes.
fn q8_round_trip(v: &[f32]) -> Vec<f32> {
    let mut q = vec![0i8; v.len()];
    let mut scales = vec![0.0f32; v.len().div_ceil(32)];
    quantize_q8a32(v, &mut q, &mut scales);
    dequantize_q8a32(&q, &scales)
}

/// Sigmoid elementwise.
fn sigmoid_vec(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect()
}

/// `RMSNorm` with gains: `x / sqrt(mean(x²) + ε) · g`.
///
/// # Errors
/// [`ForwardError::ShapeMismatch`] when the gain length differs from `x`.
pub fn rmsnorm(x: &[f32], gain: &[f32]) -> Result<Vec<f32>, ForwardError> {
    if gain.len() != x.len() {
        return Err(ForwardError::ShapeMismatch {
            what: "rmsnorm gain".to_string(),
            expected: x.len(),
            actual: gain.len(),
        });
    }
    let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32;
    let inv = 1.0 / (ms + RMS_EPS).sqrt();
    Ok(x.iter().zip(gain).map(|(&v, &g)| v * inv * g).collect())
}

/// Borrowed view of everything one QSA query attends over: the dequant
/// page cache (indexed by physical page id via `table`), the candidate
/// page indices below the window, and the window's own stashed K/V.
struct QsaWindow<'a> {
    cfg: &'a ModelConfig,
    table: &'a [u32],
    cache: &'a [Option<PageCache>],
    window_start: u32,
    /// QSA-layer ordinal of the querying layer.
    q_layer: usize,
    /// `(rope'd K, V)` per window token, positions `window_start..`.
    pending: &'a [StashedKv],
}

/// Page scoring for one query (§5.5 `qsa_block_select`): every page
/// overlapping `[0, pos]` scores `q · meanK` over its positions ≤ pos —
/// the union of committed cache slots and stashed window tokens, so the
/// selection is identical on the prefill (per-window commit) and decode
/// (per-token commit) paths.
fn score_pages(win: &QsaWindow<'_>, q_all: &[f32], pos: u32) -> Vec<(f32, usize)> {
    let cfg = win.cfg;
    let dh = cfg.qsa_head_dim;
    let half = cfg.qsa_kv_heads * dh;
    let group = cfg.qsa_heads / cfg.qsa_kv_heads.max(1);
    // Score every page overlapping [0, pos] by q · meanK over its
    // positions ≤ pos. The set is the union of the committed cache
    // slots and the stashed window tokens of the page — identical on
    // every execution path (the decode path commits per token, the
    // prefill path per window; the union below does not care).
    let cfg = win.cfg;
    let pt = cfg.page_tokens.max(1);
    let pos_u = pos as usize;
    let win_start_u = win.window_start as usize;
    let npages = (pos_u + 1).div_ceil(pt);
    let mut page_scores: Vec<(f32, usize)> = Vec::with_capacity(npages);
    for p in 0..npages {
        let p_start = p * pt;
        let page_end = p_start + pt;
        let gather_end = (pos_u + 1).min(page_end);
        let st_from = win_start_u.max(p_start);
        let st_to = gather_end;
        let mut numer = 0.0f32;
        let mut count = st_to.saturating_sub(st_from);
        if p < win.table.len() {
            let id = usize::try_from(win.table[p]).unwrap_or(usize::MAX);
            if let Some(cache) = win.cache.get(id).and_then(|c| c.as_ref()) {
                let end_c = (cache.end_pos as usize).min(page_end);
                count += end_c.saturating_sub(p_start);
                for hh in 0..cfg.qsa_heads {
                    let hv = hh / group;
                    let base = win.q_layer * half + hv * dh;
                    let q = &q_all[hh * dh..(hh + 1) * dh];
                    for (i, qv) in q.iter().enumerate() {
                        numer += qv * cache.k_sum[base + i];
                    }
                }
            }
        }
        for tau in st_from..st_to {
            let (k, _) = &win.pending[tau - win_start_u];
            for hh in 0..cfg.qsa_heads {
                let hv = hh / group;
                let q = &q_all[hh * dh..(hh + 1) * dh];
                for (i, qv) in q.iter().enumerate() {
                    numer += qv * k[hv * dh + i];
                }
            }
        }
        if count == 0 {
            continue;
        }
        page_scores.push((numer / count as f32, p));
    }
    page_scores
}

/// QSA attention for one token (§5.5): `RoPE`'d q, page candidates
/// scored by `q·meanK` (block select), top-`SELECT_PAGES` pages plus
/// the intra-window K/V gathered per head into a per-head max-shifted
/// softmax (the §5.5 `flash_decode_sparse` semantics: every head
/// normalizes over its own sources), GQA head mapping, concat heads.
/// The intra-window set includes the query token itself.
///
/// The §5.5 dense-attention A/B flag (R7, Days 27–28 eval) switches the
/// candidate set: `dense_attention = true` attends *every* committed
/// page in ascending page order, while the default keeps the top-8
/// block select gathered in descending-score order — the regime the
/// sparse-QSA eval measures against (§12 row 27–28).
fn qsa_attention(win: &QsaWindow<'_>, qw: &QsaLayerWeights, h: &[f32], pos: u32) -> Vec<f32> {
    let cfg = win.cfg;
    let dh = cfg.qsa_head_dim;
    let half = cfg.qsa_kv_heads * dh;
    let q_all = rope_rows(&qw.wq.matvec(h), dh, pos, cfg.rope_theta);
    let group = cfg.qsa_heads / cfg.qsa_kv_heads.max(1);
    let scale = 1.0 / (dh as f32).sqrt();

    let mut page_scores = score_pages(win, &q_all, pos);
    // `score_pages` emits pages in ascending page order (the dense
    // gather order); the sparse arm re-ranks by score and keeps the
    // top-`SELECT_PAGES` block select (§5.5).
    if !cfg.dense_attention {
        page_scores.sort_by(|a, b| tie_key(b.0).total_cmp(&tie_key(a.0)));
        page_scores.truncate(SELECT_PAGES);
    }
    let selected = &page_scores[..];

    // Per-head gather: per selected page, its committed cache slots
    // then its stashed window slots (ascending positions) — each head
    // accumulates its own score/V list in the same gather order.
    let pt = cfg.page_tokens.max(1);
    let pos_u = pos as usize;
    let win_start_u = win.window_start as usize;
    let mut head_scores: Vec<Vec<f32>> = vec![Vec::new(); cfg.qsa_heads];
    let mut head_vs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); cfg.qsa_heads];
    for &(_, p) in selected {
        let p_start = p * pt;
        let page_end = p_start + pt;
        let gather_end = (pos_u + 1).min(page_end);
        if p < win.table.len() {
            let id = usize::try_from(win.table[p]).unwrap_or(usize::MAX);
            if let Some(cache) = win.cache.get(id).and_then(|c| c.as_ref()) {
                let end_c = (cache.end_pos as usize).min(page_end);
                let mut slot = p_start;
                while slot < end_c {
                    let off = (slot - p_start) * cfg.n_qsa_layers * half;
                    for hh in 0..cfg.qsa_heads {
                        let hv = hh / group;
                        let q = &q_all[hh * dh..(hh + 1) * dh];
                        let k = &cache.k[off + win.q_layer * half + hv * dh..][..dh];
                        let mut sc = 0.0f32;
                        for (qv, kv) in q.iter().zip(k) {
                            sc += qv * kv;
                        }
                        head_scores[hh].push(sc * scale);
                        head_vs[hh]
                            .push(cache.v[off + win.q_layer * half + hv * dh..][..dh].to_vec());
                    }
                    slot += 1;
                }
            }
        }
        for tau in win_start_u.max(p_start)..gather_end {
            let (k, v) = &win.pending[tau - win_start_u];
            for hh in 0..cfg.qsa_heads {
                let hv = hh / group;
                let q = &q_all[hh * dh..(hh + 1) * dh];
                let mut sc = 0.0f32;
                for (i, qv) in q.iter().enumerate() {
                    sc += qv * k[hv * dh + i];
                }
                head_scores[hh].push(sc * scale);
                head_vs[hh].push(v[hv * dh..(hv + 1) * dh].to_vec());
            }
        }
    }
    // Per-head softmax (max-shifted, fixed order) and the weighted
    // value sum: every head normalizes over its own gathered scores
    // (§5.5 flash-decode semantics) and accumulates its own output row.
    let mut out = vec![0.0f32; cfg.qsa_heads * dh];
    for (hh, scores) in head_scores.iter().enumerate() {
        if scores.is_empty() {
            continue;
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        let ws: Vec<f32> = scores
            .iter()
            .map(|&s| {
                let w = (s - max).exp();
                denom += w;
                w
            })
            .collect();
        let denom = if denom <= 0.0 { 1.0 } else { denom };
        for (w, vi) in ws.iter().zip(&head_vs[hh]) {
            for (i, ov) in out[hh * dh..(hh + 1) * dh].iter_mut().enumerate() {
                *ov += w * vi[i] / denom;
            }
        }
    }
    out
}

/// `top-k` routed `MoE` (§5.3): router logits → deterministic `top-k`
/// (total-order sort, stable ties) → softmax over the selected logits →
/// per-expert `down·(silu(gate·h)⊙(up·h))`, summed in selection order.
/// Returns `(output, selections)` for the routing trace.
fn moe_forward(moe: &MoEWeights, h: &[f32], cfg: &ModelConfig) -> (Vec<f32>, Vec<(u32, f32)>) {
    let logits = moe.router.matvec(h);
    let mut ranked: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &l)| (l, i)).collect();
    ranked.sort_by(|a, b| tie_key(b.0).total_cmp(&tie_key(a.0)));
    let k_sel = cfg.top_k.min(ranked.len());
    let mut selections = Vec::with_capacity(k_sel);
    let mut out = vec![0.0f32; h.len()];
    let mut max_logit = f32::NEG_INFINITY;
    for (l, _) in &ranked[..k_sel] {
        max_logit = max_logit.max(*l);
    }
    let mut denom = 0.0f32;
    let mut weights = Vec::with_capacity(k_sel);
    for (l, _) in &ranked[..k_sel] {
        let w = (l - max_logit).exp();
        weights.push(w);
        denom += w;
    }
    for ((_, ei), w) in ranked[..k_sel].iter().zip(weights) {
        let wgt = w / denom;
        let gate_out = moe.gate[*ei].matvec(h);
        let up_out = moe.up[*ei].matvec(h);
        let mut act = vec![0.0f32; gate_out.len()];
        for (a, (gv, uv)) in act.iter_mut().zip(gate_out.iter().zip(&up_out)) {
            *a = (gv / (1.0 + (-gv).exp())) * uv;
        }
        let down_out = moe.down[*ei].matvec(&act);
        for (o, dv) in out.iter_mut().zip(down_out) {
            *o += wgt * dv;
        }
        selections.push((u32::try_from(*ei).unwrap_or(u32::MAX), wgt));
    }
    (out, selections)
}

/// `RoPE` (rotate-half convention) over rows of `n_heads × head_dim`,
/// all at position `pos`. Public because the decode-stack CPU oracle
/// (`kestrel-metal::cpu_ref`) mirrors the exact §5.5 `qkv_rope_append`
/// math and must call this very function — no reimplemented drift.
#[must_use]
pub fn rope_rows(input: &[f32], head_dim: usize, pos: u32, theta: f32) -> Vec<f32> {
    let mut out = input.to_vec();
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for row in out.chunks_exact_mut(head_dim) {
        for i in 0..half {
            let freq = theta.powf(-(2.0 * i as f32) / head_dim as f32);
            let (cos_v, sin_v) = (pos_f * freq).sin_cos();
            let (first, second) = (row[i], row[i + half]);
            row[i] = first * cos_v - second * sin_v;
            row[i + half] = second * cos_v + first * sin_v;
        }
    }
    out
}

fn fill_matrix(rows: usize, cols: usize, scale: f32, next: &mut impl FnMut(f32) -> f32) -> Matrix {
    let mut m = Matrix::zeros(rows, cols);
    for v in &mut m.data {
        *v = next(scale);
    }
    m
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

impl ModelWeights {
    /// Deterministic synthetic parameterization for `config` (no
    /// trained weights ship in the repo): every element is a
    /// splitmix64-derived uniform in [-scale, scale] keyed by
    /// `(seed, tensor, index)`, so the same seed reproduces the same
    /// model bitwise. Norm gains start at 1 with small variation.
    #[must_use]
    pub fn for_config(config: &ModelConfig, seed: u64) -> Self {
        let mut ctr = 0u64;
        let mut next = |scale: f32| -> f32 {
            ctr = ctr.wrapping_add(1);
            let z = splitmix64(seed ^ ctr.wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let u = (z >> 40) as f32 / 16_777_216.0;
            (u * 2.0 - 1.0) * scale
        };
        let d = config.d_model;
        let mut embed = Matrix::zeros(config.vocab, d);
        for v in &mut embed.data {
            *v = next(0.05);
        }
        let qk_total = config.gdn_qk_heads * config.gdn_head_dim;
        let v_total = config.gdn_v_heads * config.gdn_head_dim;
        let qsa_q_total = config.qsa_heads * config.qsa_head_dim;
        let qsa_kv_total = config.qsa_kv_heads * config.qsa_head_dim;
        let mut layers = Vec::with_capacity(config.n_layers);
        for l in 0..config.n_layers {
            let mut norm_attn = vec![0.0f32; d];
            let mut norm_moe = vec![0.0f32; d];
            for (g, m) in norm_attn.iter_mut().zip(&mut norm_moe) {
                *g = 1.0 + next(0.02);
                *m = 1.0 + next(0.02);
            }
            let attn = if config.is_qsa_layer(l) {
                AttnWeights::Qsa(QsaLayerWeights {
                    wq: fill_matrix(qsa_q_total, d, 0.05, &mut next),
                    wk: fill_matrix(qsa_kv_total, d, 0.05, &mut next),
                    wv: fill_matrix(qsa_kv_total, d, 0.05, &mut next),
                    wo: fill_matrix(d, qsa_q_total, 0.05, &mut next),
                })
            } else {
                AttnWeights::Gdn(GdnLayerWeights {
                    wq: fill_matrix(qk_total, d, 0.05, &mut next),
                    wk: fill_matrix(qk_total, d, 0.05, &mut next),
                    wv: fill_matrix(v_total, d, 0.05, &mut next),
                    w_beta: fill_matrix(config.gdn_v_heads, d, 0.05, &mut next),
                    w_alpha: fill_matrix(config.gdn_v_heads, d, 0.05, &mut next),
                    wo: fill_matrix(d, v_total, 0.05, &mut next),
                })
            };
            let mut router = Matrix::zeros(config.n_experts, d);
            for v in &mut router.data {
                *v = next(0.05);
            }
            let mut gate = Vec::with_capacity(config.n_experts);
            let mut up = Vec::with_capacity(config.n_experts);
            let mut down = Vec::with_capacity(config.n_experts);
            for _ in 0..config.n_experts {
                gate.push(fill_matrix(config.expert_inter, d, 0.05, &mut next));
                up.push(fill_matrix(config.expert_inter, d, 0.05, &mut next));
                down.push(fill_matrix(d, config.expert_inter, 0.05, &mut next));
            }
            layers.push(LayerWeights {
                norm_attn,
                norm_moe,
                attn,
                moe: MoEWeights {
                    router,
                    gate,
                    up,
                    down,
                },
            });
        }
        let mut final_norm = vec![0.0f32; d];
        for g in &mut final_norm {
            *g = 1.0 + next(0.02);
        }
        let mut lm_head = Matrix::zeros(config.vocab, d);
        for v in &mut lm_head.data {
            *v = next(0.05);
        }
        // The MTP head's tensors consume the stream AFTER `lm_head`, so
        // every existing tensor keeps its value for a given seed (the
        // synthetic parameterization is a strict element order).
        let mut mtp_norm = vec![0.0f32; d];
        for g in &mut mtp_norm {
            *g = 1.0 + next(0.02);
        }
        let mtp_proj = fill_matrix(d, d, 0.05, &mut next);
        Self {
            embed,
            layers,
            final_norm,
            lm_head,
            mtp: MtpWeights {
                norm: mtp_norm,
                proj: mtp_proj,
            },
        }
    }

    /// Check every tensor against the geometry `config` implies.
    ///
    /// # Errors
    /// [`ForwardError::ShapeMismatch`] naming the first bad tensor.
    pub fn validate(&self, config: &ModelConfig) -> Result<(), ForwardError> {
        config
            .validate()
            .map_err(|e| ForwardError::InvalidConfig(e.to_string()))?;
        let d = config.d_model;
        let qk_total = config.gdn_qk_heads * config.gdn_head_dim;
        let v_total = config.gdn_v_heads * config.gdn_head_dim;
        let qsa_q_total = config.qsa_heads * config.qsa_head_dim;
        let qsa_kv_total = config.qsa_kv_heads * config.qsa_head_dim;
        let check = |len: usize, what: &str, expected: usize| -> Result<(), ForwardError> {
            if len != expected {
                return Err(ForwardError::ShapeMismatch {
                    what: what.to_string(),
                    expected,
                    actual: len,
                });
            }
            Ok(())
        };
        check(self.embed.data.len(), "embed", config.vocab * d)?;
        check(self.layers.len(), "layer count", config.n_layers)?;
        check(self.final_norm.len(), "final_norm", d)?;
        check(self.lm_head.data.len(), "lm_head", config.vocab * d)?;
        check(self.mtp.norm.len(), "mtp.norm", d)?;
        check(self.mtp.proj.data.len(), "mtp.proj", d * d)?;
        for (l, lw) in self.layers.iter().enumerate() {
            let what = |s: &str| format!("layer {l} {s}");
            check(lw.norm_attn.len(), &what("norm_attn"), d)?;
            check(lw.norm_moe.len(), &what("norm_moe"), d)?;
            match &lw.attn {
                AttnWeights::Gdn(g) => {
                    check(g.wq.data.len(), &what("gdn.wq"), qk_total * d)?;
                    check(g.wk.data.len(), &what("gdn.wk"), qk_total * d)?;
                    check(g.wv.data.len(), &what("gdn.wv"), v_total * d)?;
                    check(
                        g.w_beta.data.len(),
                        &what("gdn.w_beta"),
                        config.gdn_v_heads * d,
                    )?;
                    check(
                        g.w_alpha.data.len(),
                        &what("gdn.w_alpha"),
                        config.gdn_v_heads * d,
                    )?;
                    check(g.wo.data.len(), &what("gdn.wo"), d * v_total)?;
                }
                AttnWeights::Qsa(q) => {
                    check(q.wq.data.len(), &what("qsa.wq"), qsa_q_total * d)?;
                    check(q.wk.data.len(), &what("qsa.wk"), qsa_kv_total * d)?;
                    check(q.wv.data.len(), &what("qsa.wv"), qsa_kv_total * d)?;
                    check(q.wo.data.len(), &what("qsa.wo"), d * qsa_q_total)?;
                }
            }
            check(
                lw.moe.router.data.len(),
                &what("moe.router"),
                config.n_experts * d,
            )?;
            check(lw.moe.gate.len(), &what("moe experts"), config.n_experts)?;
            for (e, m) in lw.moe.gate.iter().enumerate() {
                check(
                    m.data.len(),
                    &what(&format!("moe.gate[{e}]")),
                    config.expert_inter * d,
                )?;
            }
            for (e, m) in lw.moe.up.iter().enumerate() {
                check(
                    m.data.len(),
                    &what(&format!("moe.up[{e}]")),
                    config.expert_inter * d,
                )?;
            }
            for (e, m) in lw.moe.down.iter().enumerate() {
                check(
                    m.data.len(),
                    &what(&format!("moe.down[{e}]")),
                    d * config.expert_inter,
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Capture/resume is byte-exact: a resumed state continues the same
    /// greedy generation as the original, bitwise (Axiom 5, §8.2).
    #[test]
    fn capture_resume_continues_bit_identically() {
        let config = ModelConfig::for_test();
        let weights = ModelWeights::for_config(&config, 0x63_61_70_75_72_65u64);
        let prefix: Vec<u32> = (0..130u32)
            .map(|t| (t * 7 + 3) % u32::try_from(config.vocab).unwrap_or(1))
            .collect();
        let mut original = ForwardState::new(&config);
        let hidden = original
            .prefill(&weights, &prefix, None)
            .expect("prefill")
            .pop()
            .expect("hidden");

        let capture = original.capture();
        assert_eq!(capture.table.len(), 3, "130 tokens → 3 pages at 64/page");
        assert_eq!(capture.kv_len, 130);
        let mut resumed = ForwardState::resume(&config, &capture);
        assert_eq!(resumed.pos(), 130);
        assert_eq!(resumed.kv_len(), 130);

        // Continue 8 greedy steps on both; outputs and committed state
        // must match exactly (identical GDN slices and Q8 pages).
        let mut a = hidden.clone();
        let mut b = hidden.clone();
        for _ in 0..8 {
            let ta = argmax_u32(&original.logits(&weights, &a).expect("logits a"));
            let tb = argmax_u32(&resumed.logits(&weights, &b).expect("logits b"));
            assert_eq!(ta, tb, "resumed state must pick the same token");
            a = original.decode_step(&weights, ta, None).expect("decode a");
            b = resumed.decode_step(&weights, tb, None).expect("decode b");
            assert_eq!(a, b, "hidden states diverge after resume");
        }
        let cap_a = original.capture();
        let cap_b = resumed.capture();
        assert_eq!(cap_a.gdn_states, cap_b.gdn_states);
        assert_eq!(cap_a.kv_pages, cap_b.kv_pages);
        assert_eq!(cap_a.kv_len, cap_b.kv_len);
    }

    /// Fork through capture/resume: the resumed copy answers like the
    /// source until the histories diverge.
    #[test]
    fn resume_is_independent_of_source() {
        let config = ModelConfig::for_test();
        let weights = ModelWeights::for_config(&config, 41);
        let prefix: Vec<u32> = (0..10u32)
            .map(|t| (t * 13 + 1) % u32::try_from(config.vocab).unwrap_or(1))
            .collect();
        let mut src = ForwardState::new(&config);
        src.prefill(&weights, &prefix, None).expect("prefill");
        let mut forked = ForwardState::resume(&config, &src.capture());
        // Appending to the fork must not disturb the source's pages.
        let h_src = src.decode_step(&weights, 5, None).expect("src step");
        let h_fork = forked.decode_step(&weights, 5, None).expect("fork step");
        assert_eq!(h_src, h_fork);
        let fork_cap = forked.capture();
        assert_eq!(fork_cap.kv_len, 11);
        assert_eq!(src.capture().kv_len, 11);
    }

    fn argmax_u32(v: &[f32]) -> u32 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > best_v {
                best_v = x;
                best = i;
            }
        }
        u32::try_from(best).unwrap_or(u32::MAX)
    }

    #[test]
    fn rmsnorm_unit_gain_is_normalized() {
        let x = vec![3.0, 4.0];
        let out = rmsnorm(&x, &[1.0, 1.0]).unwrap();
        let ms = out.iter().map(|v| v * v).sum::<f32>() / 2.0;
        assert!((ms - 1.0).abs() < 1e-4, "rms² {ms} != 1");
        let bad = rmsnorm(&x, &[1.0]);
        assert!(matches!(bad, Err(ForwardError::ShapeMismatch { .. })));
    }

    #[test]
    fn rope_rotation_preserves_norm() {
        let input: Vec<f32> = (0..8).map(|i| (i as f32) * 0.25).collect();
        let at_zero = rope_rows(&input, 8, 0, 10_000.0);
        let at_seventeen = rope_rows(&input, 8, 17, 10_000.0);
        let norm = |w: &[f32]| w.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            (norm(&at_zero) - norm(&at_seventeen)).abs() < 1e-4,
            "rope must rotate only"
        );
    }

    #[test]
    fn moe_topk_is_deterministic_and_sums_to_one() {
        let cfg = ModelConfig::for_test();
        let mut moe = MoEWeights {
            router: Matrix::zeros(cfg.n_experts, cfg.d_model),
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
        };
        // Expert 3 gets the largest router weight, expert 1 the second.
        moe.router.data[3 * cfg.d_model] = 2.0;
        moe.router.data[cfg.d_model] = 1.0;
        for _ in 0..cfg.n_experts {
            moe.gate.push(Matrix::zeros(cfg.expert_inter, cfg.d_model));
            moe.up.push(Matrix::zeros(cfg.expert_inter, cfg.d_model));
            moe.down.push(Matrix::zeros(cfg.d_model, cfg.expert_inter));
        }
        let h = vec![1.0; cfg.d_model];
        let (out, sel) = moe_forward(&moe, &h, &cfg);
        assert_eq!(sel.len(), cfg.top_k);
        assert_eq!(sel[0].0, 3, "highest router logit ranks first");
        let total: f32 = sel.iter().map(|(_, w)| w).sum();
        assert!((total - 1.0).abs() < 1e-5, "softmax weights sum {total}");
        assert!(out.iter().all(|&v| v == 0.0), "zero experts → zero output");
    }

    #[test]
    fn chunked_window_degenerates_to_sequential_step() {
        // A one-token window through the chunked path must match
        // delta_rule_step: the formulas coincide algebraically and the
        // single-token reduction orders are identical.
        let cfg = ModelConfig::for_test();
        let geom = GdnGeom::from_config(&cfg);
        let mut s1 = vec![0.5f32; geom.state_elems()];
        let mut s2 = s1.clone();
        let q_in = vec![0.1f32; cfg.gdn_qk_heads * cfg.gdn_head_dim];
        let k_in = vec![0.2f32; q_in.len()];
        let v_in = vec![0.3f32; cfg.gdn_v_heads * cfg.gdn_head_dim];
        // The chunked path squashes raw logits through the sigmoid, so
        // it must receive logit(0.7)/logit(0.9) to match the sequential
        // path's effective β=0.7/α=0.9.
        let logit = |b: f32| (b / (1.0 - b)).ln();
        let input = GdnInput {
            q: q_in.clone(),
            k: k_in.clone(),
            v: v_in.clone(),
            beta: vec![0.7f32; cfg.gdn_v_heads],
            alpha: vec![0.9f32; cfg.gdn_v_heads],
        };
        let _ = delta_rule_step(&mut s1, &geom, &input);
        let projs = vec![GdnProj {
            q: q_in,
            k: k_in,
            v: v_in,
            beta_raw: vec![logit(0.7f32); cfg.gdn_v_heads],
            alpha_raw: vec![logit(0.9f32); cfg.gdn_v_heads],
        }];
        let outs = chunked_gdn_window(&mut s2, &geom, &projs);
        for (x, y) in s1.iter().zip(&s2) {
            assert!((x - y).abs() <= 1e-4, "state {x} vs {y}");
        }
        let _ = outs;
    }

    #[test]
    fn weights_validate_round_trip() {
        let cfg = ModelConfig::for_test();
        let w = ModelWeights::for_config(&cfg, 5);
        w.validate(&cfg).unwrap();
        // A different seed must produce a different model.
        let w2 = ModelWeights::for_config(&cfg, 6);
        assert_ne!(w.embed.data[..16], w2.embed.data[..16]);
    }
}
