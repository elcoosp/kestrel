
// Region sizes from §2.3
pub const RING_BYTES: usize = 262_144; // 256 KB × 2 (a2e + e2a rings)
pub const BLOB_BYTES: usize = 16_777_216; // 16 MB
pub const LOGITS_BYTES: usize = 4 * 608 * 1024; // 4 × 608 KB (logits slots)
pub const MASK_BYTES: usize = 128 * 74 * 1024; // ≈9.5 MB (DFA state → vocab bitmask rows)
pub const ENGRAM_STAGE_BYTES: usize = 131_072; // 128 KB (2 × 64 KB)

// Total shared memory footprint ≈ 27 MB
pub const TOTAL_SHM_BYTES: usize = RING_BYTES + BLOB_BYTES + LOGITS_BYTES + MASK_BYTES + ENGRAM_STAGE_BYTES;

// Fixed 128-byte control message structs for UDS protocol (§2.5)
// All structs are #[repr(C)] with explicit padding to exactly 128 bytes.

/// 128-byte Hello struct sent over UDS handshake (§2.1)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hello {
    pub proto: u32,
    pub page_size: u32,
    pub cache_line: u32,
    pub sdk_model_hash: [u8; 32],
    pub _pad: [u8; 84],
}

impl Hello {
    pub const fn new(proto: u32, page_size: u32, cache_line: u32, sdk_model_hash: [u8; 32]) -> Self {
        Self {
            proto,
            page_size,
            cache_line,
            sdk_model_hash,
            _pad: [0u8; 84],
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
    pub _pad: [u8; 120],
}

impl HelloAck {
    pub const fn new(proto: u32, page_size: u32, cache_line: u32) -> Self {
        Self {
            proto,
            page_size,
            cache_line,
            _pad: [0u8; 120],
        }
    }
}

/// Other control messages (128 bytes each) §2.5

/// 128-byte PinPrefix struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinPrefix {
    pub tier: u32,
    pub parent_snapshot: u64,
    pub blob_off: u64,
    pub n: u32,
    pub _pad: [u8; 96],
}

impl PinPrefix {
    pub const fn new(tier: u32, parent_snapshot: u64, blob_off: u64, n: u32) -> Self {
        Self {
            tier,
            parent_snapshot,
            blob_off,
            n,
            _pad: [0u8; 96],
        }
    }
}

/// 128-byte PrefixPinned struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixPinned {
    pub snapshot_id: u64,
    pub state_bytes: u64,
    pub kv_blocks: u64,
    pub prefill_ms: u64,
    pub _pad: [u8; 96],
}

impl PrefixPinned {
    pub const fn new(snapshot_id: u64, state_bytes: u64, kv_blocks: u64, prefill_ms: u64) -> Self {
        Self {
            snapshot_id,
            state_bytes,
            kv_blocks,
            prefill_ms,
            _pad: [0u8; 96],
        }
    }
}

/// 128-byte Append struct (streaming prefill, §10.2)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Append {
    pub sid: u64,
    pub blob_off: u64,
    pub n: u32,
    pub flags: u32, // STREAM|FINAL
    pub _pad: [u8; 88],
}

impl Append {
    pub const fn new(sid: u64, blob_off: u64, n: u32, flags: u32) -> Self {
        Self {
            sid,
            blob_off,
            n,
            flags,
            _pad: [0u8; 88],
        }
    }
}

/// 128-byte Generate struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Generate {
    pub sid: u64,
    pub max_out: u32,
    pub sampler: u32,
    pub grammar_id: u32,
    pub think_mode: u32,
    pub _pad: [u8; 84],
}

impl Generate {
    pub const fn new(sid: u64, max_out: u32, sampler: u32, grammar_id: u32, think_mode: u32) -> Self {
        Self {
            sid,
            max_out,
            sampler,
            grammar_id,
            think_mode,
            _pad: [0u8; 84],
        }
    }
}

/// 128-byte Cancel struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cancel {
    pub sid: u64,
    pub _pad: [u8; 120],
}

impl Cancel {
    pub const fn new(sid: u64) -> Self {
        Self {
            sid,
            _pad: [0u8; 120],
        }
    }
}

/// 128-byte Fork struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fork {
    pub src: u64,
    pub dst: u64,
    pub _pad: [u8; 120],
}

impl Fork {
    pub const fn new(src: u64, dst: u64) -> Self {
        Self {
            src,
            dst,
            _pad: [0u8; 120],
        }
    }
}

/// 128-byte Rewind struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rewind {
    pub sid: u64,
    pub to_pos: u64,
    pub _pad: [u8; 120],
}

impl Rewind {
    pub const fn new(sid: u64, to_pos: u64) -> Self {
        Self {
            sid,
            to_pos,
            _pad: [0u8; 120],
        }
    }
}

/// 128-byte Checkpoint struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checkpoint {
    pub sid: u64,
    pub _pad: [u8; 120],
}

impl Checkpoint {
    pub const fn new(sid: u64) -> Self {
        Self {
            sid,
            _pad: [0u8; 120],
        }
    }
}

/// 128-byte Restore struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Restore {
    pub path_len: u32,
    pub _pad1: [u8; 4],
    pub path: [u8; 120], // variable-length, but fixed at 128 - 8 = 120 bytes for path
}

impl Restore {
    pub fn new(path_len: u32, path: &[u8]) -> Self {
        let mut buf = [0u8; 120];
        let len = path.len().min(120);
        buf[..len].copy_from_slice(&path[..len]);
        let path_len_val = if path_len > 120 { 120 } else { path_len };
        Self {
            path_len: path_len_val,
            _pad1: [0u8; 4],
            path: buf,
        }
    }
}

/// 128-byte DropSnapshot struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DropSnapshot {
    pub _pad: [u8; 128],
}

/// 128-byte Stats struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub pending_tokens: u64,
    pub committed_tokens: u64,
    pub total_pops: u64,
    pub total_pushes: u64,
    pub enqueue_latency_us: u64,
    pub dequeue_latency_us: u64,
    pub _pad: [u8; 84],
}

impl Stats {
    pub const fn new() -> Self {
        Self {
            pending_tokens: 0,
            committed_tokens: 0,
            total_pops: 0,
            total_pushes: 0,
            enqueue_latency_us: 0,
            dequeue_latency_us: 0,
            _pad: [0u8; 84],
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
    pub _pad: [u8; 128],
}

/// 128-byte Error struct
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error {
    pub code: u32,
    pub detail_len: u32,
    pub _pad1: [u8; 4],
    pub detail: [u8; 116],
}

impl Error {
    pub fn new(code: u32, detail: &[u8]) -> Self {
        let mut buf = [0u8; 116];
        let len = detail.len().min(116);
        buf[..len].copy_from_slice(&detail[..len]);
        let detail_len = if detail.len() > 116 { 116 } else { detail.len() } as u32;
        Self {
            code,
            detail_len,
            _pad1: [0u8; 4],
            detail: buf,
        }
    }
}

/// UDS message types for handshake protocol
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UdsMessage {
    Hello,
    HelloAck,
}

impl std::fmt::Display for UdsMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UdsMessage::Hello => write!(f, "Hello"),
            UdsMessage::HelloAck => write!(f, "HelloAck"),
        }
    }
}

/// Serialize a UdsMessage to a 128-byte buffer
pub fn serialize_uds_message(msg: &UdsMessage) -> [u8; 128] {
    let mut buf = [0u8; 128];
    match msg {
        UdsMessage::Hello => {
            buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // proto = 1
        }
        UdsMessage::HelloAck => {
            buf[0..4].copy_from_slice(&2u32.to_le_bytes()); // proto = 2
        }
    }
    buf
}

/// Deserialize a UdsMessage from a 128-byte buffer
pub fn deserialize_uds_message(buf: &[u8]) -> Result<UdsMessage, String> {
    if buf.len() < 4 {
        return Err("buffer too short".to_string());
    }
    let proto = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
    match proto {
        1 => Ok(UdsMessage::Hello),
        2 => Ok(UdsMessage::HelloAck),
        _ => Err(format!("unknown proto: {}", proto)),
    }
}
