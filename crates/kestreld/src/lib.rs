//! kestreld: Kestrel daemon.
//! Main daemon entry point, SHM ring management, and RPC server for the kestrel runtime.

//! # Daemon Entry Point
//!
//! Provides the main entry point for the kestrel daemon, including SHM ring management and RPC server functionality.

//! # SHM Ring Management
//!
//! Manages shared memory ring buffers per §2.3 of the kestrel specification.

//! # RPC Server
//!
//! Handles the Unix domain socket handshake protocol for client communication.

pub mod server;

pub use server::{Daemon, DaemonConfigFile};

/// Represents the kestrel daemon with SHM ring and RPC capabilities.
pub struct KestrelDaemon {
    /// Page size detected for SHM operations
    page_size: usize,
    /// Whether the daemon is initialized
    initialized: bool,
}

impl KestrelDaemon {
    /// Create a new kestrel daemon
    #[must_use]
    pub fn new(page_size: usize) -> Self {
        KestrelDaemon {
            page_size,
            initialized: false,
        }
    }

    /// Mark the daemon initialized.
    ///
    /// NOTE: this only flips the flag (legacy smoke path). The real
    /// serving daemon is [`Daemon`] in the `server` module.
    ///
    /// # Errors
    /// Never fails currently; the `Result` is kept for the future setup steps.
    pub fn initialize(&mut self) -> Result<(), String> {
        self.initialized = true;
        Ok(())
    }

    /// Check if the daemon is initialized
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Get the page size
    #[must_use]
    pub fn page_size(&self) -> usize {
        self.page_size
    }
}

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

/// Represents the UDS handshake protocol state
#[derive(Debug, Clone, PartialEq)]
pub enum HandshakeState {
    /// Initial state, waiting for client Hello
    Hello,
    /// Acknowledging the client Hello
    HelloAck,
    /// Handshake complete
    Complete,
}

impl HandshakeState {
    /// Move to the next state in the handshake protocol
    #[must_use]
    pub fn next(&self) -> Option<Self> {
        match self {
            HandshakeState::Hello => Some(HandshakeState::HelloAck),
            HandshakeState::HelloAck => Some(HandshakeState::Complete),
            HandshakeState::Complete => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_daemon_creation() {
        let mut daemon = KestrelDaemon::new(16384);
        assert!(!daemon.is_initialized());
        daemon.initialize().unwrap();
        assert!(daemon.is_initialized());
        assert_eq!(daemon.page_size(), 16384);
    }

    #[test]
    fn test_handshake_protocol() {
        let state = HandshakeState::Hello;
        let next = state.next();
        assert_eq!(next, Some(HandshakeState::HelloAck));

        let state2 = HandshakeState::HelloAck;
        let next2 = state2.next();
        assert_eq!(next2, Some(HandshakeState::Complete));

        let state3 = HandshakeState::Complete;
        let next3 = state3.next();
        assert!(next3.is_none());
    }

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
