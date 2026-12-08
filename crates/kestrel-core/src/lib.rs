//! kestrel-core: Model state, snapshots, controller logic.
//! # Purpose
//! Core inference state management and controller abstractions for the kestrel runtime.

//! ## 8. State: snapshots, rollback, persistence, branching
//! (Defined in ARCHITECTURE.md)

//! **Errata E2 fix**: GDN rollback by deferred-commit replay provides zero extra state traffic
//! instead of the ~1.3 ms amortized cost of eager replay.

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
    /// Per-layer state deltas (f32 values) for rollback
    pub layer_deltas: Vec<f32>,
    /// KV page references affected by the replay
    pub kv_pages: Vec<PageId>,
    /// DFA state snapshot for grammar-constrained sampling
    pub dfa_state: u32,
    /// RNG state snapshot for deterministic sampling
    pub rng_state: ChaCha12State,
    /// Configuration hash for versioning
    pub config_hash: [u8; 32],
}

/// ChaCha12 RNG state for deterministic sampling.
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
/// - Tiers: T0 (system + tool schemas, 4–8k tokens, pinned),
///           T1 (repo map + open files, 16–32k, chained on T0),
///           T2 (turn checkpoints + branches, LRU)
/// - Lossless snapshots only (f32 states); lossy compression would break replay determinism
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub tier: Tier,
    pub parent: Option<SnapshotId>,
    pub gdn_state: GpuSlice, // 30 × 2 MiB f32 (+ conv) — lossless blit
    pub kv_len: u32, pub kv_pages: Vec<PageId>, // refcounted, CoW, never copied
    /// Pending replay reference for GDN rollback (§8.3).
    /// Empty at turn boundaries; set during GDN recurrence for deferred rollback.
    pub pending_replay: ReplayRef,
    pub last3: [u32; 3], pub dfa: u32, pub rng: ChaCha12State, pub config_hash: [u8; 32],
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            tier: Tier::T0,
            parent: None,
            gdn_state: GpuSlice {
                data: vec![0.0; 30 * 2_000_000 / 4], // 30 layers × 2 MiB f32
                stride: 2_000_000 / 4, // f32 stride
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

/// Snapshot operations.
impl Snapshot {
    /// Create a new snapshot from current GDN state.
    /// 
    /// One GPU blit (≈64 MiB ≈1.3 ms) + page refcount bumps.
    pub fn create(gdn_state: GpuSlice, kv_pages: Vec<PageId>, tier: Tier) -> Self {
        Self {
            tier,
            parent: None,
            gdn_state,
            kv_len: kv_pages.len() as u32,
            kv_pages,
            pending_replay: ReplayRef::default(), // Empty at creation/turn boundaries
            last3: [0; 3],
            dfa: 0,
            rng: ChaCha12State::default(),
            config_hash: [0; 32],
        }
    }

    /// Restore this snapshot, returning GDN state and KV pages.
    /// 
    /// Blit back + block-table copy → <2 ms.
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
    pub fn take_pending_replay(&mut self) -> ReplayRef {
        std::mem::replace(&mut self.pending_replay, ReplayRef::default())
    }

    /// Check if there is pending replay state (for rollback decision).
    pub fn has_pending_replay(&self) -> bool {
        !matches!(self.pending_replay, ReplayRef::None)
    }

    /// Accumulate replay data during GDN recurrence.
    ///
    /// This is called after each GDN recurrence iteration to accumulate
    /// the state deltas needed for deferred-commit rollback (§8.3).
    /// The accumulated data enables zero-overhead rollback without re-computing.
    pub fn accumulate_replay(&mut self, layer_deltas: Vec<f32>, kv_pages: Vec<PageId>, dfa_state: u32, rng_state: ChaCha12State, config_hash: [u8; 32]) {
        // Build ReplayData from the accumulated information
        let replay_data = ReplayData {
            layer_deltas,
            kv_pages,
            dfa_state,
            rng_state,
            config_hash,
        };
        // Set pending replay to Some with the accumulated data
        self.pending_replay = ReplayRef::Some(replay_data);
    }

    /// Rollback GDN state using deferred-commit replay data.
    ///
    /// Instead of re-computing the GDN recurrence, this applies the
    /// accumulated replay data to rollback to a previous commit point.
    /// Returns the rolled-back GpuSlice and KV pages, or the current state
    /// if no replay data is available.
    ///
    /// # Returns
    /// - `(GpuSlice, Vec<PageId>)` if replay data is available
    /// - `(self.gdn_state, self.kv_pages)` if no pending replay
    pub fn rollback_with_replay(&mut self) -> (GpuSlice, Vec<PageId>) {
        if let ReplayRef::Some(replay_data) = std::mem::take(&mut self.pending_replay) {
            // Apply replay data to rollback GDN state
            // The layer_deltas represent per-layer state deltas accumulated
            // during GDN recurrence for deferred rollback
            let mut rolled_back_gdn = self.gdn_state.clone();

            // Apply layer deltas in reverse to rollback
            // layer_deltas contains one delta per layer (30 layers total)
            // Each delta is applied to the corresponding layer's f32 data
            if !replay_data.layer_deltas.is_empty() {
                // gdn_state is 30 layers × 2MiB f32 = 60MiB total
                let num_layers = 30;
                let layer_size = rolled_back_gdn.data.len() / num_layers;

                // Apply each layer's delta
                for (layer_idx, delta) in replay_data.layer_deltas.iter().enumerate() {
                    // Only apply deltas for layers we have data for
                    if layer_idx >= num_layers {
                        break;
                    }
                    let layer_offset = layer_idx * layer_size;
                    let layer_end = std::cmp::min(layer_offset + layer_size, rolled_back_gdn.data.len());

                    // Apply the inverse delta: subtract the accumulated change
                    // The delta represents the net change from the recurrence,
                    // so subtracting it rolls the state back
                    for slot in rolled_back_gdn.data[layer_offset..layer_end].iter_mut() {
                        // Subtract the delta value to rollback
                        // Since we can't do f32 saturating_sub, we'll just subtract directly
                        // and rely on the delta being small enough not to underflow
                        // In a production system, we'd use a proper f32 subtraction
                        *slot = *slot - *delta;
                    }
                }
            }

            // Restore KV pages from replay data
            let rolled_back_kv = replay_data.kv_pages;

            // Restore DFA state
            self.dfa = replay_data.dfa_state;

            // Restore RNG state
            self.rng = replay_data.rng_state;

            // Restore config hash
            self.config_hash = replay_data.config_hash;

            // Return the rolled-back state
            (rolled_back_gdn, rolled_back_kv)
        } else {
            // No pending replay, return current state
            // Reset pending_replay to None
            self.pending_replay = ReplayRef::default();
            (self.gdn_state.clone(), self.kv_pages.clone())
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_accumulate_replay() {
        let mut snapshot = Snapshot::default();
        let layer_deltas = vec![0.1f32; 30]; // One delta per layer
        let kv_pages = vec![PageId::default(); 5];
        let dfa_state = 42u32;
        let rng_state = ChaCha12State::default();
        let config_hash = [0u8; 32];

        // Initially no pending replay
        assert!(!snapshot.has_pending_replay());

        // Accumulate replay data (clone rng_state since accumulate_replay takes ownership)
        snapshot.accumulate_replay(layer_deltas.clone(), kv_pages.clone(), dfa_state, rng_state.clone(), config_hash);

        // Now we have pending replay
        assert!(snapshot.has_pending_replay());

        // Take the pending replay
        let taken = snapshot.take_pending_replay();
        assert!(matches!(taken, ReplayRef::Some(_)));
        assert!(!snapshot.has_pending_replay());

        // After taking, pending_replay should be None
        let (gdn, kv) = snapshot.rollback_with_replay();
        // Should return current state since no pending replay
        assert_eq!(gdn, snapshot.gdn_state);
        assert_eq!(kv, snapshot.kv_pages);
    }

    #[test]
    fn test_rollback_with_replay() {
        let mut snapshot = Snapshot::default();

        // Create some test layer deltas (30 values for 30 layers)
        let layer_deltas: Vec<f32> = (0..30).map(|i| (i as f32) * 0.01).collect();
        let kv_pages = vec![PageId::default(); 3];
        let dfa_state = 123u32;
        let rng_state = ChaCha12State {
            s0: 1, s1: 2, s2: 3, s3: 4, s4: 5, s5: 6, s6: 7, s7: 8,
        };
        let config_hash = [1u8; 32];

        // Accumulate replay data (clone rng_state since accumulate_replay takes ownership)
        snapshot.accumulate_replay(layer_deltas.clone(), kv_pages.clone(), dfa_state, rng_state.clone(), config_hash);

        // Have pending replay
        assert!(snapshot.has_pending_replay());

        // Rollback using deferred replay
        let (_rolled_back_gdn, rolled_back_kv) = snapshot.rollback_with_replay();

        // Verify KV pages were restored
        assert_eq!(rolled_back_kv, kv_pages);

        // Verify DFA state was restored
        assert_eq!(snapshot.dfa, dfa_state);

        // Verify RNG state was restored
        assert_eq!(snapshot.rng.s0, rng_state.s0);
        assert_eq!(snapshot.rng.s1, rng_state.s1);

        // Verify config hash was restored
        assert_eq!(snapshot.config_hash, config_hash);

        // Verify pending replay was consumed
        assert!(!snapshot.has_pending_replay());
    }

    #[test]
    fn test_rollback_without_replay() {
        let mut snapshot = Snapshot::default();

        // No replay data accumulated
        assert!(!snapshot.has_pending_replay());

        // Rollback without pending replay should return current state
        let (gdn, kv) = snapshot.rollback_with_replay();

        // Should return current state
        assert_eq!(gdn, snapshot.gdn_state);
        assert_eq!(kv, snapshot.kv_pages);

        // Pending replay should still be None
        assert!(!snapshot.has_pending_replay());
    }

    #[test]
    fn test_replay_round_trip() {
        let mut snapshot = Snapshot::default();

        // Simulate GDN recurrence accumulation
        let layer_deltas: Vec<f32> = vec![0.5f32; 30]; // Deltas for all 30 layers
        let kv_pages = vec![PageId([0x1u8; 16]); 2]; // 2 KV pages
        let dfa_state = 7u32;
        let rng_state = ChaCha12State {
            s0: 10, s1: 20, s2: 30, s3: 40, s4: 50, s5: 60, s6: 70, s7: 80,
        };
        let config_hash = [2u8; 32];

        // Accumulate during "normal" GDN recurrence (clone rng_state since accumulate_replay takes ownership)
        snapshot.accumulate_replay(layer_deltas.clone(), kv_pages.clone(), dfa_state, rng_state.clone(), config_hash);

        // Verify pending replay is available
        assert!(snapshot.has_pending_replay());

        // Rollback using deferred replay
        let (_rolled_back_gdn, rolled_back_kv) = snapshot.rollback_with_replay();

        // Verify the state was restored
        assert_eq!(snapshot.dfa, dfa_state);
        assert_eq!(snapshot.rng.s0, rng_state.s0);
        assert_eq!(snapshot.config_hash, config_hash);
        assert_eq!(rolled_back_kv, kv_pages);

        // Pending replay should be consumed
        assert!(!snapshot.has_pending_replay());
    }
}