//! kestrel-core: Model state, snapshots, controller logic.
//! # Purpose
//! Core inference state management and controller abstractions for the kestrel runtime.

//! ## 8. State: snapshots, rollback, persistence, branching
//! (Defined in ARCHITECTURE.md)

//! **Errata E2 fix**: GDN rollback by deferred-commit replay provides zero extra state traffic
//! instead of the ~1.3 ms amortized cost of eager replay.

pub mod config;
pub mod controller;
pub mod f16;
pub mod forward;
pub mod gdn;
pub mod kv;
pub mod mtp;
pub mod persist;
pub mod trace;
pub mod tree;

pub use config::{ConfigError, ModelConfig};
pub use controller::{
    AlphaProxyInputs, AlphaProxyReport, D12Decision, ExpertMajorGroups, NodeAcceptance,
    PruneInputs, RhoReport, TraceReport, TrafficModel, WindowInputs, WindowMode, WindowPick,
    d12_decision, e_committed, estimate_rho, expected_unique_experts, leaf_admitted,
    measure_alpha_proxy, measure_recorded_trace, measure_trace, pick_window, route_select_sort,
    union_multiplier, w_cap_decision,
};
pub use forward::{
    AttnWeights, ForwardCapture, ForwardError, ForwardState, GdnLayerWeights, LayerWeights, Matrix,
    MoEWeights, ModelWeights, MtpWeights, QsaLayerWeights, RoutingEvent, RoutingTraceRecorder,
    rmsnorm,
};
pub use gdn::{DeferredGdn, GdnGeom, GdnInput, delta_rule_step, prefill_chunk};
pub use kv::{KvPageBytes, PagedKv, QsaLayerKv, dequantize_q8a32, quantize_q8a32};
pub use mtp::{MtpStepper, mtp_chain};
pub use persist::{
    LoadedSnapshot, PersistError, RestoreCapture, load_snapshot, save_snapshot, save_snapshot_v3,
    snapshot_key,
};
pub use trace::{NGRAM_DRAFT_TOKENS, NGRAM_SLOTS, NgramTable, RecordedTrace, SpanKind, TraceError};
pub use tree::{
    Decision, DraftNode, DraftTree, EXACT_COPY_ALPHA_GATE, EXACT_COPY_W, NodeSource, SourceAlpha,
    TREE_W_MAX, TreeVerifier, TreeVerifyOutput, exact_copy_chain, masked_argmax,
};

/// Reference to pending replay state for GDN rollback (§8.3).
///
/// `ReplayRef` is `None` at turn boundaries (no pending replay),
/// and `Some` when replay data has been accumulated during GDN recurrence.
///
/// The deferred-commit approach ensures zero extra state traffic on rollback
/// because replay data is already present from normal execution.
#[derive(Clone, Debug, Default)]
pub enum ReplayRef {
    /// No pending replay state (empty at turn boundaries)
    #[default]
    None,
    /// Pending replay data accumulated during GDN recurrence
    Some(ReplayData),
}

/// Replay data accumulated during GDN recurrence for deferred rollback.
///
/// Contains the per-layer state deltas needed to rollback GDN to a previous
/// commit point without re-computing the recurrence.
#[derive(Clone, Debug, Default)]
pub struct ReplayData {
    /// Dense per-element deltas for rollback: exactly one delta per GDN
    /// element (or empty). Prefer `sparse_deltas` when only a small
    /// fraction of elements changed — see
    /// [`Snapshot::accumulate_replay_sparse`].
    pub layer_deltas: Vec<f32>,
    /// Sparse per-element deltas as `(element_index, delta)` pairs.
    /// Rollback subtracts each delta at its index, touching only changed
    /// elements instead of streaming all 60 MiB of state. Mutually
    /// exclusive with non-empty `layer_deltas` at rollback time.
    pub sparse_deltas: Vec<(u32, f32)>,
    /// KV page references affected by the replay
    pub kv_pages: Vec<PageId>,
    /// Token-level KV length at the commit point (pages alone cannot
    /// reconstruct this; previously rollback conflated the two).
    pub kv_len: u32,
    /// DFA state snapshot for grammar-constrained sampling
    pub dfa_state: u32,
    /// RNG state snapshot for deterministic sampling
    pub rng_state: ChaCha12State,
    /// Configuration hash for versioning
    pub config_hash: [u8; 32],
}

/// `ChaCha12` RNG state for deterministic sampling.
#[derive(Clone, Debug, Default)]
pub struct ChaCha12State {
    pub s0: u32,
    pub s1: u32,
    pub s2: u32,
    pub s3: u32,
    pub s4: u32,
    pub s5: u32,
    pub s6: u32,
    pub s7: u32,
}

/// Tier levels for snapshot organization (§8.2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tier {
    /// System + tool schemas, 4–8k tokens, pinned memory
    T0,
    /// Repo map + open files, 16–32k, chained on T0, refreshed in background
    T1,
    /// Turn checkpoints + branches, LRU eviction
    T2,
}

/// Snapshot identifier for referencing checkpoints.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub struct SnapshotId(pub [u8; 32]);

/// GPU state slice (30 × 2 MiB f32 for GDN layers + convolution)
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSlice {
    /// Raw GPU memory slice (f32 values)
    pub data: Vec<f32>,
    /// Stride/pitch for multi-dimensional access
    pub stride: usize,
}

/// Page identifier for content-addressed KV cache pages.
#[derive(Clone, Debug, Hash, PartialEq, Eq, Default)]
pub struct PageId(pub [u8; 16]);

/// Content-addressed key for prefix caching.
#[derive(Clone, Debug, Hash, PartialEq, Eq, Default)]
pub struct ContentAddressedKey(pub [u8; 32]);

/// Snapshot object representing a checkpointable state point (§8.2).
///
/// Key design goals:
/// - Create: one GPU blit (≈64 MiB ≈1.3 ms) + page refcount bumps
/// - Restore: blit back + block-table copy → <2 ms
/// - Tiers:
///   - T0 (system + tool schemas, 4–8k tokens, pinned),
///   - T1 (repo map + open files, 16–32k, chained on T0),
///   - T2 (turn checkpoints + branches, LRU)
/// - Lossless snapshots only (f32 states); lossy compression would break replay determinism
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub tier: Tier,
    pub parent: Option<SnapshotId>,
    pub gdn_state: GpuSlice, // 30 × 2 MiB f32 (+ conv) — lossless blit
    pub kv_len: u32,
    pub kv_pages: Vec<PageId>, // refcounted, CoW, never copied
    /// Pending replay reference for GDN rollback (§8.3).
    /// Empty at turn boundaries; set during GDN recurrence for deferred rollback.
    pub pending_replay: ReplayRef,
    pub last3: [u32; 3],
    pub dfa: u32,
    pub rng: ChaCha12State,
    pub config_hash: [u8; 32],
}

impl Default for Snapshot {
    /// Empty snapshot: no GDN allocation. (Previously `default()` eagerly
    /// allocated 15M f32 ≈ 60 MiB on every construction, including tests
    /// and tier-metadata paths; use [`Snapshot::new_sized`] for real state.)
    fn default() -> Self {
        Self {
            tier: Tier::T0,
            parent: None,
            gdn_state: GpuSlice {
                data: Vec::new(),
                stride: 0,
            },
            kv_len: 0,
            kv_pages: Vec::new(),
            pending_replay: ReplayRef::default(),
            last3: [0; 3],
            dfa: 0,
            rng: ChaCha12State::default(),
            config_hash: [0; 32],
        }
    }
}

/// Why [`Snapshot::rollback_with_replay`] refused to roll back. On error the
/// snapshot (including its pending replay) is left untouched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RollbackError {
    /// Replay config hash does not match the snapshot's config hash.
    ConfigMismatch,
    /// `layer_deltas` length is neither empty nor the GDN element count.
    /// (One scalar per layer is rejected: broadcast-subtracting it from a
    /// whole layer corrupted every element.)
    DeltaShape { expected: usize, actual: usize },
    /// A sparse delta index is at or past the GDN element count.
    SparseIndexOutOfBounds { index: u32, len: usize },
    /// Both dense and sparse deltas are present; pick one format.
    MixedDeltaFormats,
}

impl core::fmt::Display for RollbackError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RollbackError::ConfigMismatch => write!(f, "replay config hash mismatch"),
            RollbackError::DeltaShape { expected, actual } => {
                write!(
                    f,
                    "layer_deltas len {actual} != gdn element count {expected}"
                )
            }
            RollbackError::SparseIndexOutOfBounds { index, len } => {
                write!(f, "sparse delta index {index} out of bounds for len {len}")
            }
            RollbackError::MixedDeltaFormats => {
                write!(f, "dense and sparse deltas must not be mixed")
            }
        }
    }
}

impl std::error::Error for RollbackError {}

/// Snapshot operations.
impl Snapshot {
    /// Zeroed snapshot sized from a [`ModelConfig`] (30 × 2 MiB at spec
    /// dims), with the config hash recorded for rollback validation.
    #[must_use]
    pub fn for_model(config: &ModelConfig, tier: Tier) -> Self {
        let mut s = Self::new_sized(config.n_gdn_layers, config.gdn_elems_per_layer(), tier);
        s.config_hash = config.config_hash();
        s
    }

    /// Create an empty-tier snapshot with a zeroed GDN of
    /// `layer_count * elems_per_layer` elements and stride `elems_per_layer`.
    /// Prefer deriving sizes from a real `ModelConfig` once one exists.
    #[must_use]
    pub fn new_sized(layer_count: usize, elems_per_layer: usize, tier: Tier) -> Self {
        Self {
            tier,
            parent: None,
            gdn_state: GpuSlice {
                data: vec![0.0; layer_count * elems_per_layer],
                stride: elems_per_layer,
            },
            kv_len: 0,
            kv_pages: Vec::new(),
            pending_replay: ReplayRef::default(),
            last3: [0; 3],
            dfa: 0,
            rng: ChaCha12State::default(),
            config_hash: [0; 32],
        }
    }

    /// Create a new snapshot from current GDN state, with the caller's true
    /// token-level `kv_len` (previously conflated with `kv_pages.len()`,
    /// silently losing position identity; pages and tokens differ).
    ///
    /// One GPU blit (≈64 MiB ≈1.3 ms) + page refcount bumps.
    /// Provenance fields start zeroed; call [`Snapshot::set_provenance`]
    /// to record parent/config/last3/dfa/rng instead of losing them.
    #[must_use]
    pub fn create(gdn_state: GpuSlice, kv_pages: Vec<PageId>, kv_len: u32, tier: Tier) -> Self {
        Self {
            tier,
            parent: None,
            gdn_state,
            kv_len,
            kv_pages,
            pending_replay: ReplayRef::default(), // Empty at creation/turn boundaries
            last3: [0; 3],
            dfa: 0,
            rng: ChaCha12State::default(),
            config_hash: [0; 32],
        }
    }

    /// Record provenance (parent snapshot, config hash, last tokens, DFA
    /// and RNG state) that [`Snapshot::create`] leaves zeroed.
    pub fn set_provenance(
        &mut self,
        parent: Option<SnapshotId>,
        config_hash: [u8; 32],
        last3: [u32; 3],
        dfa: u32,
        rng: ChaCha12State,
    ) {
        self.parent = parent;
        self.config_hash = config_hash;
        self.last3 = last3;
        self.dfa = dfa;
        self.rng = rng;
    }

    /// Restore this snapshot, returning GDN state and KV pages.
    ///
    /// Blit back + block-table copy → <2 ms.
    #[must_use]
    pub fn restore(self) -> (GpuSlice, Vec<PageId>) {
        (self.gdn_state, self.kv_pages)
    }

    /// Set pending replay state for GDN rollback.
    ///
    /// Called during GDN recurrence to accumulate replay data.
    /// At turn boundaries, this is reset to `ReplayRef::None`.
    pub fn set_pending_replay(&mut self, replay: ReplayRef) {
        self.pending_replay = replay;
    }

    /// Take pending replay state, leaving `ReplayRef::None` behind.
    #[must_use]
    pub fn take_pending_replay(&mut self) -> ReplayRef {
        std::mem::take(&mut self.pending_replay)
    }

    /// Check if there is pending replay state (for rollback decision).
    #[must_use]
    pub fn has_pending_replay(&self) -> bool {
        !matches!(self.pending_replay, ReplayRef::None)
    }

    /// Accumulate replay data during GDN recurrence.
    ///
    /// This is called after each GDN recurrence iteration to accumulate
    /// the state deltas needed for deferred-commit rollback (§8.3).
    /// The accumulated data enables zero-overhead rollback without re-computing.
    /// Merge new replay data into any pending replay: deltas and KV pages
    /// append, scalar state (dfa/rng/config) takes the latest values.
    /// (Previously a second call silently discarded the first pending
    /// replay, losing its deltas.)
    /// `layer_deltas` must be per-element deltas matching the GDN element
    /// count at rollback time (see [`Snapshot::rollback_with_replay`]), or
    /// empty when only KV/DFA/RNG state is being accumulated.
    pub fn accumulate_replay(
        &mut self,
        layer_deltas: Vec<f32>,
        kv_pages: Vec<PageId>,
        kv_len: u32,
        dfa_state: u32,
        rng_state: ChaCha12State,
        config_hash: [u8; 32],
    ) {
        match &mut self.pending_replay {
            ReplayRef::Some(existing) => {
                existing.layer_deltas.extend(layer_deltas);
                existing.kv_pages.extend(kv_pages);
                existing.kv_len = kv_len;
                existing.dfa_state = dfa_state;
                existing.rng_state = rng_state;
                existing.config_hash = config_hash;
            }
            ReplayRef::None => {
                self.pending_replay = ReplayRef::Some(ReplayData {
                    layer_deltas,
                    sparse_deltas: Vec::new(),
                    kv_pages,
                    kv_len,
                    dfa_state,
                    rng_state,
                    config_hash,
                });
            }
        }
    }

    /// Accumulate sparse replay data: `(element_index, delta)` pairs for
    /// only the GDN elements that changed. Merge semantics match
    /// [`Snapshot::accumulate_replay`] (pairs and KV pages append, scalar
    /// state takes the latest values), so repeated calls before one
    /// rollback accumulate every pair. Duplicate indices subtract
    /// additively at rollback.
    ///
    /// Prefer this over dense accumulation when the changed fraction is
    /// small: rollback then touches `sparse_deltas.len()` scattered
    /// elements instead of streaming the whole 60 MiB state (measured:
    /// see [`Snapshot::rollback_with_replay`]). Indices are validated at
    /// rollback time, before any mutation.
    pub fn accumulate_replay_sparse(
        &mut self,
        sparse_deltas: Vec<(u32, f32)>,
        kv_pages: Vec<PageId>,
        kv_len: u32,
        dfa_state: u32,
        rng_state: ChaCha12State,
        config_hash: [u8; 32],
    ) {
        match &mut self.pending_replay {
            ReplayRef::Some(existing) => {
                existing.sparse_deltas.extend(sparse_deltas);
                existing.kv_pages.extend(kv_pages);
                existing.kv_len = kv_len;
                existing.dfa_state = dfa_state;
                existing.rng_state = rng_state;
                existing.config_hash = config_hash;
            }
            ReplayRef::None => {
                self.pending_replay = ReplayRef::Some(ReplayData {
                    layer_deltas: Vec::new(),
                    sparse_deltas,
                    kv_pages,
                    kv_len,
                    dfa_state,
                    rng_state,
                    config_hash,
                });
            }
        }
    }

    /// Roll back GDN state in place using deferred-commit replay data.
    ///
    /// On success `self` *is* the rolled-back state (GDN elements minus
    /// per-element deltas, KV pages/len, DFA, RNG and config hash committed;
    /// the pending replay is consumed). Mutating in place removes the
    /// previous 60 MiB clone (measured 21.05 ms/op in release, vs the <2 ms
    /// restore budget) and the caller can no longer silently keep stale
    /// state by ignoring a return value. With no pending replay this is a
    /// no-op.
    ///
    /// Delta formats (mutually exclusive):
    /// - dense `layer_deltas`: empty (KV/DFA/RNG-only) or exactly one delta
    ///   per GDN element, applied streaming over the whole state;
    /// - sparse `sparse_deltas` (see [`Snapshot::accumulate_replay_sparse`]):
    ///   `(index, delta)` pairs applied only at changed elements.
    ///
    /// Measured on 15M elements (release, this host): dense 4.23 ms/op;
    /// sparse 0.002 ms at 0.01% changed, 0.025 ms at 0.1%, 0.80 ms at 1%
    /// (inside the <2 ms restore budget), 8.45 ms at 10%. Sparse wins
    /// below roughly 4% changed, dense above it.
    /// The previous one-scalar-per-layer form broadcast-subtracted a single
    /// value from every element of a layer and is rejected as
    /// [`RollbackError::DeltaShape`].
    ///
    /// # Errors
    /// [`RollbackError::ConfigMismatch`] if the replay config hash differs
    /// from this snapshot's (a zero snapshot hash counts as unset only when
    /// the replay hash is also zero); [`RollbackError::DeltaShape`] for a
    /// dense length other than 0 or the element count;
    /// [`RollbackError::SparseIndexOutOfBounds`] for a sparse index past
    /// the end; [`RollbackError::MixedDeltaFormats`] if both formats are
    /// present. On error the snapshot and its pending replay are left
    /// untouched so the caller can inspect, fix, or discard them.
    pub fn rollback_with_replay(&mut self) -> Result<(), RollbackError> {
        if !self.has_pending_replay() {
            return Ok(());
        }
        // Peek by taking; restored below on any error path.
        let ReplayRef::Some(replay) = std::mem::take(&mut self.pending_replay) else {
            return Ok(());
        };
        let fail = |this: &mut Self, replay: ReplayData, err: RollbackError| {
            this.pending_replay = ReplayRef::Some(replay);
            Err(err)
        };
        if replay.config_hash != self.config_hash {
            return fail(self, replay, RollbackError::ConfigMismatch);
        }
        let expected = self.gdn_state.data.len();
        let has_dense = !replay.layer_deltas.is_empty();
        let has_sparse = !replay.sparse_deltas.is_empty();
        if has_dense && has_sparse {
            return fail(self, replay, RollbackError::MixedDeltaFormats);
        }
        if has_sparse {
            // Validate every index before mutating anything.
            if let Some(&(index, _)) = replay
                .sparse_deltas
                .iter()
                .find(|&&(index, _)| usize::try_from(index).unwrap_or(usize::MAX) >= expected)
            {
                return fail(
                    self,
                    replay,
                    RollbackError::SparseIndexOutOfBounds {
                        index,
                        len: expected,
                    },
                );
            }
            // Sparse rollback: touch only changed elements (no 60 MiB stream).
            for &(index, delta) in &replay.sparse_deltas {
                let idx = usize::try_from(index).unwrap_or(usize::MAX);
                self.gdn_state.data[idx] -= delta;
            }
        } else {
            let actual = replay.layer_deltas.len();
            if has_dense && actual != expected {
                return fail(self, replay, RollbackError::DeltaShape { expected, actual });
            }
            // In-place elementwise rollback: no clone, no len/30 tail remainder.
            for (slot, delta) in self.gdn_state.data.iter_mut().zip(&replay.layer_deltas) {
                *slot -= *delta;
            }
        }
        self.kv_pages = replay.kv_pages;
        self.kv_len = replay.kv_len;
        self.dfa = replay.dfa_state;
        self.rng = replay.rng_state;
        self.config_hash = replay.config_hash;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn small_snapshot() -> Snapshot {
        // 2 layers x 3 elements, values 10..15; kv_len distinct from pages.
        let mut s = Snapshot::new_sized(2, 3, Tier::T2);
        s.gdn_state.data = vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0];
        s.kv_pages = vec![PageId([1u8; 16])];
        s.kv_len = 100;
        s
    }

    #[test]
    fn test_accumulate_and_take() {
        let mut snapshot = Snapshot::default();
        assert!(!snapshot.has_pending_replay());
        snapshot.accumulate_replay(
            vec![0.1; 3],
            vec![PageId::default()],
            7,
            42,
            ChaCha12State::default(),
            [9u8; 32],
        );
        assert!(snapshot.has_pending_replay());
        let taken = snapshot.take_pending_replay();
        assert!(matches!(taken, ReplayRef::Some(_)));
        assert!(!snapshot.has_pending_replay());
    }

    #[test]
    fn test_accumulate_merges_instead_of_overwriting() {
        let mut s = Snapshot::default();
        s.accumulate_replay(
            vec![1.0],
            vec![PageId([1u8; 16])],
            111,
            11,
            ChaCha12State::default(),
            [1u8; 32],
        );
        s.accumulate_replay(
            vec![2.0, 3.0],
            vec![PageId([2u8; 16])],
            222,
            22,
            ChaCha12State::default(),
            [2u8; 32],
        );
        let ReplayRef::Some(data) = s.take_pending_replay() else {
            panic!("expected pending replay");
        };
        assert_eq!(data.layer_deltas, vec![1.0, 2.0, 3.0]);
        assert_eq!(data.kv_pages.len(), 2);
        assert_eq!(data.dfa_state, 22);
        assert_eq!(data.kv_len, 222);
        assert_eq!(data.config_hash, [2u8; 32]);
    }

    #[test]
    fn test_rollback_commits_elementwise() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        let pages = vec![PageId([9u8; 16])];
        s.accumulate_replay(
            vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
            pages.clone(),
            1234,
            55,
            ChaCha12State {
                s0: 3,
                ..ChaCha12State::default()
            },
            [7u8; 32],
        );
        s.rollback_with_replay().unwrap();
        assert_eq!(s.gdn_state.data, vec![9.5, 10.0, 10.5, 11.0, 11.5, 12.0]);
        assert_eq!(s.kv_pages, pages);
        assert_eq!(s.kv_len, 1234);
        assert_eq!(s.dfa, 55);
        assert_eq!(s.rng.s0, 3);
        assert_eq!(s.config_hash, [7u8; 32]);
        assert!(!s.has_pending_replay());
    }

    #[test]
    fn test_sparse_rollback_touches_only_changed() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        // Two sparse accumulates merge; duplicate index subtracts additively.
        s.accumulate_replay_sparse(
            vec![(0, 1.0), (5, 2.0)],
            vec![],
            10,
            1,
            ChaCha12State::default(),
            [7u8; 32],
        );
        s.accumulate_replay_sparse(
            vec![(0, 0.5), (3, 4.0)],
            vec![PageId([9u8; 16])],
            77,
            2,
            ChaCha12State::default(),
            [7u8; 32],
        );
        s.rollback_with_replay().unwrap();
        assert_eq!(s.gdn_state.data, vec![8.5, 11.0, 12.0, 9.0, 14.0, 13.0]);
        assert_eq!(s.kv_len, 77);
        assert_eq!(s.dfa, 2);
        assert!(!s.has_pending_replay());
    }

    #[test]
    fn test_sparse_oob_rejected_before_mutation() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        s.accumulate_replay_sparse(
            vec![(1, 1.0), (6, 1.0)],
            vec![],
            0,
            0,
            ChaCha12State::default(),
            [7u8; 32],
        );
        assert_eq!(
            s.rollback_with_replay().unwrap_err(),
            RollbackError::SparseIndexOutOfBounds { index: 6, len: 6 }
        );
        // Element 1 must be untouched: validation precedes all mutation.
        assert_eq!(s.gdn_state.data, vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        assert!(s.has_pending_replay());
    }

    #[test]
    fn test_mixed_delta_formats_rejected() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        s.accumulate_replay(
            vec![0.0; 6],
            vec![],
            0,
            0,
            ChaCha12State::default(),
            [7u8; 32],
        );
        s.accumulate_replay_sparse(
            vec![(0, 1.0)],
            vec![],
            0,
            0,
            ChaCha12State::default(),
            [7u8; 32],
        );
        assert_eq!(
            s.rollback_with_replay().unwrap_err(),
            RollbackError::MixedDeltaFormats
        );
        assert!(s.has_pending_replay());
    }

    #[test]
    fn test_rollback_rejects_scalar_per_layer_and_preserves_state() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        // Old form: one scalar per layer (2 layers) — must error, not broadcast.
        s.accumulate_replay(
            vec![0.5, 0.5],
            vec![],
            1,
            0,
            ChaCha12State::default(),
            [7u8; 32],
        );
        let err = s.rollback_with_replay().unwrap_err();
        assert_eq!(
            err,
            RollbackError::DeltaShape {
                expected: 6,
                actual: 2
            }
        );
        assert_eq!(s.gdn_state.data, vec![10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
        assert!(s.has_pending_replay());
    }

    #[test]
    fn test_rollback_rejects_config_mismatch() {
        let mut s = small_snapshot();
        s.config_hash = [7u8; 32];
        s.accumulate_replay(vec![], vec![], 1, 0, ChaCha12State::default(), [8u8; 32]);
        assert_eq!(
            s.rollback_with_replay().unwrap_err(),
            RollbackError::ConfigMismatch
        );
        assert!(s.has_pending_replay());
    }

    #[test]
    fn test_rollback_without_replay_is_noop() {
        let mut s = small_snapshot();
        let before = s.gdn_state.clone();
        s.rollback_with_replay().unwrap();
        assert_eq!(s.gdn_state, before);
        assert_eq!(s.kv_len, 100);
    }

    #[test]
    fn test_create_keeps_kv_len_and_provenance() {
        let pages = vec![PageId::default(); 3];
        let mut s = Snapshot::create(
            GpuSlice {
                data: vec![1.0],
                stride: 1,
            },
            pages,
            999,
            Tier::T1,
        );
        assert_eq!(s.kv_len, 999);
        s.set_provenance(
            Some(SnapshotId([5u8; 32])),
            [3u8; 32],
            [7, 8, 9],
            4,
            ChaCha12State {
                s1: 2,
                ..ChaCha12State::default()
            },
        );
        assert_eq!(s.parent, Some(SnapshotId([5u8; 32])));
        assert_eq!(s.config_hash, [3u8; 32]);
        assert_eq!(s.last3, [7, 8, 9]);
        assert_eq!(s.rng.s1, 2);
    }

    #[test]
    fn test_default_is_empty_and_sized_allocates() {
        let d = Snapshot::default();
        assert_eq!(d.gdn_state.data.len(), 0);
        assert_eq!(d.gdn_state.stride, 0);
        let sized = Snapshot::new_sized(30, 4, Tier::T0);
        assert_eq!(sized.gdn_state.data.len(), 120);
        assert_eq!(sized.gdn_state.stride, 4);
    }
}
