// Region sizes from §2.3
pub const RING_BYTES: usize = 262_144; // 256 KB × 2 (a2e + e2a rings)
pub const BLOB_BYTES: usize = 16_777_216; // 16 MB
pub const LOGITS_BYTES: usize = 4 * 608 * 1024; // 4 × 608 KB (logits slots)
pub const MASK_BYTES: usize = 128 * 74 * 1024; // ≈9.5 MB (DFA state → vocab bitmask rows)
pub const ENGRAM_STAGE_BYTES: usize = 131_072; // 128 KB (2 × 64 KB)

// Total shared memory footprint: 28 MiB exactly. This is the single source
// of truth for region sizes; other crates must re-export this constant
// instead of restating the sum (a restated copy previously drifted by 1 MiB).
pub const TOTAL_SHM_BYTES: usize =
    RING_BYTES + BLOB_BYTES + LOGITS_BYTES + MASK_BYTES + ENGRAM_STAGE_BYTES;

// Fixed 128-byte control message structs for UDS protocol (§2.5)
// All structs are #[repr(C)] with explicit padding to exactly 128 bytes.

/// Frame kind words (first u32 of every control frame; Hello/HelloAck
/// keep their historical proto values 1/2).
pub const KIND_HELLO: u32 = 1;
pub const KIND_HELLO_ACK: u32 = 2;
pub const KIND_OPEN_SESSION: u32 = 3;
pub const KIND_PIN_PREFIX: u32 = 4;
pub const KIND_PREFIX_PINNED: u32 = 5;
pub const KIND_APPEND: u32 = 6;
pub const KIND_GENERATE: u32 = 7;
pub const KIND_CANCEL: u32 = 8;
pub const KIND_FORK: u32 = 9;
pub const KIND_REWIND: u32 = 10;
pub const KIND_CHECKPOINT: u32 = 11;
pub const KIND_RESTORE: u32 = 12;
pub const KIND_DROP_SNAPSHOT: u32 = 13;
pub const KIND_STATS: u32 = 14;
pub const KIND_SHUTDOWN: u32 = 15;
pub const KIND_ERROR: u32 = 16;

/// Append flags (§10.2).
pub const APPEND_STREAM: u32 = 1;
pub const APPEND_FINAL: u32 = 2;

/// 128-byte Hello struct sent over UDS handshake (§2.1)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hello {
    pub proto: u32,
    pub page_size: u32,
    pub cache_line: u32,
    pub sdk_model_hash: [u8; 32],
    pub reserved: [u8; 84],
}

impl Hello {
    #[must_use]
    pub const fn new(
        proto: u32,
        page_size: u32,
        cache_line: u32,
        sdk_model_hash: [u8; 32],
    ) -> Self {
        Self {
            proto,
            page_size,
            cache_line,
            sdk_model_hash,
            reserved: [0u8; 84],
        }
    }
}

/// 128-byte Ack sent after Hello handshake
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HelloAck {
    pub proto: u32,
    pub page_size: u32,
    pub cache_line: u32,
    pub reserved: [u8; 116],
}

impl HelloAck {
    #[must_use]
    pub const fn new(proto: u32, page_size: u32, cache_line: u32) -> Self {
        Self {
            proto,
            page_size,
            cache_line,
            reserved: [0u8; 116],
        }
    }
}

// Other control messages (128 bytes each) §2.5

/// 128-byte `PinPrefix` struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinPrefix {
    pub kind: u32,
    pub reserved0: u32,
    pub tier: u32,
    pub parent_snapshot: u64,
    pub blob_off: u64,
    pub n: u32,
    pub reserved: [u8; 92],
}

impl PinPrefix {
    #[must_use]
    pub const fn new(tier: u32, parent_snapshot: u64, blob_off: u64, n: u32) -> Self {
        Self {
            kind: KIND_PIN_PREFIX,
            reserved0: 0,
            tier,
            parent_snapshot,
            blob_off,
            n,
            reserved: [0u8; 92],
        }
    }
}

/// 128-byte `PrefixPinned` struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPinned {
    pub kind: u32,
    pub reserved0: u32,
    pub snapshot_id: [u8; 32],
    pub state_bytes: u64,
    pub kv_blocks: u64,
    pub prefill_ms: u64,
    pub reserved: [u8; 64],
}

impl PrefixPinned {
    #[must_use]
    pub const fn new(
        snapshot_id: [u8; 32],
        state_bytes: u64,
        kv_blocks: u64,
        prefill_ms: u64,
    ) -> Self {
        Self {
            kind: KIND_PREFIX_PINNED,
            reserved0: 0,
            snapshot_id,
            state_bytes,
            kv_blocks,
            prefill_ms,
            reserved: [0u8; 64],
        }
    }
}

/// 128-byte Append struct (streaming prefill, §10.2)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Append {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub blob_off: u64,
    pub n: u32,
    pub flags: u32, // APPEND_STREAM|APPEND_FINAL
    pub reserved: [u8; 92],
}

impl Append {
    #[must_use]
    pub const fn new(sid: u64, blob_off: u64, n: u32, flags: u32) -> Self {
        Self {
            kind: KIND_APPEND,
            reserved0: 0,
            sid,
            blob_off,
            n,
            flags,
            reserved: [0u8; 92],
        }
    }
}

/// 128-byte Generate struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Generate {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub max_out: u32,
    pub sampler: u32,
    pub grammar_id: u32,
    pub think_mode: u32,
    pub reserved: [u8; 92],
}

impl Generate {
    #[must_use]
    pub const fn new(
        sid: u64,
        max_out: u32,
        sampler: u32,
        grammar_id: u32,
        think_mode: u32,
    ) -> Self {
        Self {
            kind: KIND_GENERATE,
            reserved0: 0,
            sid,
            max_out,
            sampler,
            grammar_id,
            think_mode,
            reserved: [0u8; 92],
        }
    }
}

/// 128-byte Cancel struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancel {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub reserved: [u8; 112],
}

impl Cancel {
    #[must_use]
    pub const fn new(sid: u64) -> Self {
        Self {
            kind: KIND_CANCEL,
            reserved0: 0,
            sid,
            reserved: [0u8; 112],
        }
    }
}

/// 128-byte Fork struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fork {
    pub kind: u32,
    pub reserved0: u32,
    pub src: u64,
    pub dst: u64,
    pub reserved: [u8; 104],
}

impl Fork {
    #[must_use]
    pub const fn new(src: u64, dst: u64) -> Self {
        Self {
            kind: KIND_FORK,
            reserved0: 0,
            src,
            dst,
            reserved: [0u8; 104],
        }
    }
}

/// 128-byte Rewind struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewind {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub to_pos: u64,
    pub reserved: [u8; 104],
}

impl Rewind {
    #[must_use]
    pub const fn new(sid: u64, to_pos: u64) -> Self {
        Self {
            kind: KIND_REWIND,
            reserved0: 0,
            sid,
            to_pos,
            reserved: [0u8; 104],
        }
    }
}

/// 128-byte Checkpoint struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub reserved: [u8; 112],
}

impl Checkpoint {
    #[must_use]
    pub const fn new(sid: u64) -> Self {
        Self {
            kind: KIND_CHECKPOINT,
            reserved0: 0,
            sid,
            reserved: [0u8; 112],
        }
    }
}

/// 128-byte Restore struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restore {
    pub kind: u32,
    pub reserved0: u32,
    pub path_len: u32,
    pub reserved1: [u8; 4],
    pub path: [u8; 104],
    pub reserved: [u8; 8],
}

impl Restore {
    #[must_use]
    pub fn new(_path_len: u32, path: &[u8]) -> Self {
        // `path_len` on the wire is always the number of valid bytes copied,
        // never the caller-supplied length (which previously disagreed with
        // the copied bytes and made peers read zeros or truncated paths).
        let mut buf = [0u8; 104];
        let len = path.len().min(104);
        buf[..len].copy_from_slice(&path[..len]);
        #[allow(clippy::cast_possible_truncation)]
        let path_len_val = len as u32;
        Self {
            kind: KIND_RESTORE,
            reserved0: 0,
            path_len: path_len_val,
            reserved1: [0u8; 4],
            path: buf,
            reserved: [0u8; 8],
        }
    }
}

/// 128-byte `DropSnapshot` struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DropSnapshot {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub reserved: [u8; 112],
}

impl DropSnapshot {
    #[must_use]
    pub const fn new(sid: u64) -> Self {
        Self {
            kind: KIND_DROP_SNAPSHOT,
            reserved0: 0,
            sid,
            reserved: [0u8; 112],
        }
    }
}

/// 128-byte `OpenSession` struct (§2.1, after `Hello`/`Ack` + fd passing)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenSession {
    pub kind: u32,
    pub reserved0: u32,
    pub sid: u64,
    pub model_hash: [u8; 32],
    pub reserved: [u8; 80],
}

impl OpenSession {
    #[must_use]
    pub const fn new(sid: u64, model_hash: [u8; 32]) -> Self {
        Self {
            kind: KIND_OPEN_SESSION,
            reserved0: 0,
            sid,
            model_hash,
            reserved: [0u8; 80],
        }
    }
}

/// 128-byte Stats struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub kind: u32,
    pub reserved0: u32,
    pub pending_tokens: u64,
    pub committed_tokens: u64,
    pub total_pops: u64,
    pub total_pushes: u64,
    pub enqueue_latency_us: u64,
    pub dequeue_latency_us: u64,
    pub reserved: [u8; 72],
}

impl Stats {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            kind: KIND_STATS,
            reserved0: 0,
            pending_tokens: 0,
            committed_tokens: 0,
            total_pops: 0,
            total_pushes: 0,
            enqueue_latency_us: 0,
            dequeue_latency_us: 0,
            reserved: [0u8; 72],
        }
    }
}

impl Default for Stats {
    fn default() -> Self {
        Self::new()
    }
}

/// 128-byte Shutdown struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shutdown {
    pub kind: u32,
    pub reserved0: u32,
    pub reserved: [u8; 120],
}

impl Shutdown {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            kind: KIND_SHUTDOWN,
            reserved0: 0,
            reserved: [0u8; 120],
        }
    }
}

impl Default for Shutdown {
    fn default() -> Self {
        Self::new()
    }
}

/// 128-byte Error struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    pub kind: u32,
    pub reserved0: u32,
    pub code: u32,
    pub detail_len: u32,
    pub detail: [u8; 112],
}

impl Error {
    #[must_use]
    pub fn new(code: u32, detail: &[u8]) -> Self {
        let mut buf = [0u8; 112];
        let len = detail.len().min(112);
        buf[..len].copy_from_slice(&detail[..len]);
        #[allow(clippy::cast_possible_truncation)]
        let detail_len = if detail.len() > 112 {
            112
        } else {
            detail.len()
        } as u32;
        Self {
            kind: KIND_ERROR,
            reserved0: 0,
            code,
            detail_len,
            detail: buf,
        }
    }
}

/// UDS message types for handshake protocol
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UdsMessage {
    Hello,
    HelloAck,
    OpenSession,
    PinPrefix,
    PrefixPinned,
    Append,
    Generate,
    Cancel,
    Fork,
    Rewind,
    Checkpoint,
    Restore,
    DropSnapshot,
    Stats,
    Shutdown,
    Error,
}

impl UdsMessage {
    /// Wire kind word for this message.
    #[must_use]
    pub const fn kind(self) -> u32 {
        match self {
            Self::Hello => KIND_HELLO,
            Self::HelloAck => KIND_HELLO_ACK,
            Self::OpenSession => KIND_OPEN_SESSION,
            Self::PinPrefix => KIND_PIN_PREFIX,
            Self::PrefixPinned => KIND_PREFIX_PINNED,
            Self::Append => KIND_APPEND,
            Self::Generate => KIND_GENERATE,
            Self::Cancel => KIND_CANCEL,
            Self::Fork => KIND_FORK,
            Self::Rewind => KIND_REWIND,
            Self::Checkpoint => KIND_CHECKPOINT,
            Self::Restore => KIND_RESTORE,
            Self::DropSnapshot => KIND_DROP_SNAPSHOT,
            Self::Stats => KIND_STATS,
            Self::Shutdown => KIND_SHUTDOWN,
            Self::Error => KIND_ERROR,
        }
    }
}

impl std::fmt::Display for UdsMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            UdsMessage::Hello => "Hello",
            UdsMessage::HelloAck => "HelloAck",
            UdsMessage::OpenSession => "OpenSession",
            UdsMessage::PinPrefix => "PinPrefix",
            UdsMessage::PrefixPinned => "PrefixPinned",
            UdsMessage::Append => "Append",
            UdsMessage::Generate => "Generate",
            UdsMessage::Cancel => "Cancel",
            UdsMessage::Fork => "Fork",
            UdsMessage::Rewind => "Rewind",
            UdsMessage::Checkpoint => "Checkpoint",
            UdsMessage::Restore => "Restore",
            UdsMessage::DropSnapshot => "DropSnapshot",
            UdsMessage::Stats => "Stats",
            UdsMessage::Shutdown => "Shutdown",
            UdsMessage::Error => "Error",
        };
        write!(f, "{name}")
    }
}

// Compile-time proof of the fixed 128-byte wire contract. Seven structs
// previously violated it (112 or 136 bytes) and desynchronised peers.

const _: [(); core::mem::size_of::<Hello>()] = [(); 128];
const _: [(); core::mem::size_of::<HelloAck>()] = [(); 128];
const _: [(); core::mem::size_of::<PinPrefix>()] = [(); 128];
const _: [(); core::mem::size_of::<PrefixPinned>()] = [(); 128];
const _: [(); core::mem::size_of::<Append>()] = [(); 128];
const _: [(); core::mem::size_of::<Generate>()] = [(); 128];
const _: [(); core::mem::size_of::<Cancel>()] = [(); 128];
const _: [(); core::mem::size_of::<Fork>()] = [(); 128];
const _: [(); core::mem::size_of::<Rewind>()] = [(); 128];
const _: [(); core::mem::size_of::<Checkpoint>()] = [(); 128];
const _: [(); core::mem::size_of::<Restore>()] = [(); 128];
const _: [(); core::mem::size_of::<DropSnapshot>()] = [(); 128];
const _: [(); core::mem::size_of::<OpenSession>()] = [(); 128];
const _: [(); core::mem::size_of::<Stats>()] = [(); 128];
const _: [(); core::mem::size_of::<Shutdown>()] = [(); 128];
const _: [(); core::mem::size_of::<Error>()] = [(); 128];
/// Serialize a `UdsMessage` kind word to a 128-byte frame.
///
/// Only the protocol word is encoded here; the remaining fields travel in
/// the dedicated `Hello`/`HelloAck` structs, which callers send in full.
#[must_use]
pub fn serialize_uds_message(msg: &UdsMessage) -> [u8; 128] {
    let mut buf = [0u8; 128];
    buf[0..4].copy_from_slice(&msg.kind().to_le_bytes());
    buf
}

/// Deserialize a `UdsMessage` kind word from a 128-byte frame.
///
/// # Errors
/// Returns an error if the frame is not exactly 128 bytes or the kind
/// word is not a known `KIND_*` value.
pub fn deserialize_uds_message(buf: &[u8]) -> Result<UdsMessage, String> {
    if buf.len() != 128 {
        return Err(format!("frame must be 128 bytes, got {}", buf.len()));
    }
    let kind = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    Ok(match kind {
        KIND_HELLO => UdsMessage::Hello,
        KIND_HELLO_ACK => UdsMessage::HelloAck,
        KIND_OPEN_SESSION => UdsMessage::OpenSession,
        KIND_PIN_PREFIX => UdsMessage::PinPrefix,
        KIND_PREFIX_PINNED => UdsMessage::PrefixPinned,
        KIND_APPEND => UdsMessage::Append,
        KIND_GENERATE => UdsMessage::Generate,
        KIND_CANCEL => UdsMessage::Cancel,
        KIND_FORK => UdsMessage::Fork,
        KIND_REWIND => UdsMessage::Rewind,
        KIND_CHECKPOINT => UdsMessage::Checkpoint,
        KIND_RESTORE => UdsMessage::Restore,
        KIND_DROP_SNAPSHOT => UdsMessage::DropSnapshot,
        KIND_STATS => UdsMessage::Stats,
        KIND_SHUTDOWN => UdsMessage::Shutdown,
        KIND_ERROR => UdsMessage::Error,
        _ => return Err(format!("unknown kind: {kind}")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_control_structs_are_128_bytes() {
        // Compile-time equality is enforced at module scope; mirror it here
        // so this test documents the contract per struct.
        const _: [(); core::mem::size_of::<Hello>()] = [(); 128];
        const _: [(); core::mem::size_of::<HelloAck>()] = [(); 128];
        const _: [(); core::mem::size_of::<Append>()] = [(); 128];
        const _: [(); core::mem::size_of::<Generate>()] = [(); 128];
        const _: [(); core::mem::size_of::<Fork>()] = [(); 128];
        const _: [(); core::mem::size_of::<Rewind>()] = [(); 128];
        const _: [(); core::mem::size_of::<Stats>()] = [(); 128];
        let sizes = [
            core::mem::size_of::<PinPrefix>(),
            core::mem::size_of::<PrefixPinned>(),
            core::mem::size_of::<Cancel>(),
            core::mem::size_of::<Checkpoint>(),
            core::mem::size_of::<Restore>(),
            core::mem::size_of::<DropSnapshot>(),
            core::mem::size_of::<Shutdown>(),
            core::mem::size_of::<Error>(),
        ];
        assert!(sizes.iter().all(|&n| n == 128));
    }

    #[test]
    fn restore_path_len_matches_copied_bytes() {
        assert_eq!(Restore::new(999, b"hi").path_len, 2);
        let long = [b'a'; 200];
        let r = Restore::new(2, &long);
        assert_eq!(r.path_len, 104);
        assert!(r.path.iter().all(|&b| b == b'a'));
    }

    #[test]
    fn uds_message_round_trips_and_rejects_bad_frames() {
        assert_eq!(
            deserialize_uds_message(&serialize_uds_message(&UdsMessage::Hello)),
            Ok(UdsMessage::Hello)
        );
        assert_eq!(
            deserialize_uds_message(&serialize_uds_message(&UdsMessage::HelloAck)),
            Ok(UdsMessage::HelloAck)
        );
        assert!(deserialize_uds_message(&[0u8; 4]).is_err());
        let mut bad = [0u8; 128];
        bad[0] = 99;
        assert!(deserialize_uds_message(&bad).is_err());
    }

    #[test]
    fn total_is_28_mib() {
        let total = TOTAL_SHM_BYTES;
        assert_eq!(total, 28 * 1024 * 1024);
    }
}
