//! kestreld: Kestrel daemon.
//!
//! The serving daemon ([`Daemon`]): control-socket dispatch over fixed
//! 128-byte frames (§2.5), worker threads (§1), and a generation loop
//! driving the real hybrid forward (`kestrel_core::forward`). Shared
//! memory is one mapping with six logical sub-regions (§2.3).

pub mod engram;
pub mod final_bench;
pub mod governor;
pub mod server;

pub use governor::{Governor, GovernorLimits, GovernorSources, PressureLevel};
pub use server::{DEFAULT_WEIGHTS_SEED, Daemon, DaemonConfigFile};

/// Constants for SHM ring configuration per §2.3.
///
/// The six names are *logical* subdivisions of the single mapping created
/// by `kestrel_shm::transport::create_and_unlink`; there is one `mmap`, not
/// six regions, and no fd passing yet.
pub mod constants {
    /// Total SHM bytes. Re-exported from the single source of truth in
    /// `kestrel-shm` (a restated copy here previously drifted by 1 MiB:
    /// 27 MiB claimed vs 28 MiB actual).
    pub const TOTAL_SHM_BYTES: usize = kestrel_shm::transport::TOTAL_SHM_BYTES;
    /// Number of logical SHM sub-regions
    pub const NUM_SHM_REGIONS: usize = 6;
    /// SHM sub-region names per §2.3
    pub const SHM_REGIONS: [&str; 6] = [
        "a2e_ring",
        "e2a_ring",
        "blob",
        "logits",
        "mask",
        "engram_stage",
    ];
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_constants() {
        assert_eq!(
            constants::TOTAL_SHM_BYTES,
            kestrel_shm::transport::TOTAL_SHM_BYTES
        );
        assert_eq!(constants::TOTAL_SHM_BYTES, 28 * 1024 * 1024);
        assert_eq!(constants::NUM_SHM_REGIONS, 6);
        assert_eq!(constants::SHM_REGIONS.len(), 6);
        assert!(constants::SHM_REGIONS.contains(&"a2e_ring"));
    }
}
