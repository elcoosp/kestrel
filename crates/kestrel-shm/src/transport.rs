// ---------- Utility functions (must be before any other use) ----------

use std::io;

use std::os::raw::c_uint;

use crate::protocol;

fn shm_name(region: &str) -> std::ffi::CString {
    let name = if region.starts_with('/') {
        region.to_string()
    } else {
        format!("/kestrel-{region}")
    };
    std::ffi::CString::new(name).unwrap()
}

pub fn detect_page_size() -> usize {
    #[cfg(target_os = "macos")]
    {
        16384
    }
    #[cfg(not(target_os = "macos"))]
    {
        const PAGE: usize = 4096;
        PAGE
    }
}

// ---------- Region sizes from §2.3 ----------

pub const RING_BYTES: usize = 262_144; // 256 KB × 2 (a2e + e2a rings)
pub const BLOB_BYTES: usize = 16_777_216; // 16 MB
pub const LOGITS_BYTES: usize = 4 * 608 * 1024; // 4 × 608 KB (logits slots)
pub const MASK_BYTES: usize = 128 * 74 * 1024; // ≈9.5 MB (DFA state → vocab bitmask rows)
pub const ENGRAM_STAGE_BYTES: usize = 131_072; // 128 KB (2 × 64 KB)
pub const TOTAL_SHM_BYTES: usize = RING_BYTES + BLOB_BYTES + LOGITS_BYTES + MASK_BYTES + ENGRAM_STAGE_BYTES;

// ---------- Engram tier — three-level memory hierarchy per architecture §13.1 / Days 13-16 ----------

/// Engram tier levels: HOT (SHM), WARM (file-backed), COLD (disk/persistent)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramTier {
    Hot,     // In shared memory, nearest to GPU, lowest latency
    Warm,    // File-backed via F_RDADVISE/MADV_DONTNEED, moderate latency
    Cold,    // On-disk, paged out, highest latency but unlimited capacity
}

// ---------- NgramIndex — Days 17-20 n-gram hash table ----------

/// GPU-accelerated n-gram hash table for speculative decoding
#[derive(Clone, Debug, PartialEq)]
pub struct NgramIndex {
    /// GPU buffer containing the n-gram hash table
    pub buffer: *mut u8,
    /// Number of slots in the table (power of 2, min 1024)
    pub slot_count: u32,
    /// Mask for slot index (slot_count - 1, must be power of 2 - 1)
    pub slot_mask: u32,
    /// Per-head hash salts (from ModelConfig)
    pub head_salts: Vec<u32>,
}

impl NgramIndex {
    /// Create a new n-gram index with the given slot count and head salts
    pub fn new(slot_count: u32, head_salts: Vec<u32>) -> Result<Self, io::Error> {
        if slot_count == 0 || (slot_count & (slot_count - 1)) != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "slot_count must be power of 2"));
        }
        Ok(NgramIndex {
            buffer: unsafe { std::alloc::alloc(std::alloc::Layout::array::<u8>(slot_count as usize * 8).unwrap()) } as *mut u8,
            slot_count,
            slot_mask: slot_count - 1,
            head_salts,
        })
    }

    /// Probe the n-gram table for a given token sequence
    /// Returns up to max_tokens continuation tokens found in the index.
    pub fn probe(&self, token_seq: &[u32], max_tokens: u32) -> Vec<u32> {
        if token_seq.is_empty() {
            return vec![];
        }

        let key = self.hash_token_seq(token_seq);

        let mut results = Vec::new();
        let mut i = 0usize;
        let mut probed = 0usize;

        while probed < self.slot_count as usize && results.len() < max_tokens as usize {
            let slot_key = unsafe { std::ptr::read_unaligned(self.buffer.add(i).cast::<u64>()) };
            let stored_key: u32 = (slot_key >> 32) as u32;
            let position = slot_key & 0xFFFFFFFF;

            if stored_key == key {
                results.push(position as u32);
            }

            i = (i + 4) & (self.slot_mask as usize);
            probed += 1;
        }

        results
    }

    /// Simplified hash for 4-gram lookup
    fn hash_token_seq(&self, token_seq: &[u32]) -> u32 {
        let mut h: u32 = 0;
        for (i, &token) in token_seq.iter().enumerate() {
            h ^= token.wrapping_mul(0x9e3779b9u32.wrapping_add(i as u32));
        }
        for (i, &salt) in self.head_salts.iter().enumerate() {
            h ^= salt.wrapping_mul(i as u32 + 1);
        }
        h
    }

    /// Insert a new token sequence into the n-gram index
    /// Called by the harness after each committed token sequence.
    /// The gap thread or submission thread inserts keys for n-gram matching.
    pub fn insert(&mut self, key: u32, position: u32) {
        let slot = (key as usize & self.slot_mask as usize) * 8;
        unsafe {
            std::ptr::write_unaligned(
                self.buffer.add(slot).cast::<u64>(),
                (key as u64) << 32 | (position as u64)
            );
        }
    }

    /// Get the number of slots in the table
    pub fn slot_count(&self) -> u32 {
        self.slot_count
    }

    /// Get the slot mask for index computation
    pub fn slot_mask(&self) -> u32 {
        self.slot_mask
    }
}

// ---------- Tier1Index — Days 17-20 4-gram lookup index ----------

/// Tier 1 index for 4-gram lookup using open-addressed hash table
pub struct Tier1Index {
    /// Hash table for 4-gram matches (high 32 bits = key, low 32 bits = position)
    pub table: Vec<u32>,
    /// Mask for index computation
    pub mask: u32,
}

impl Tier1Index {
    /// Create a new Tier 1 index from file hashes
    pub fn new() -> Self {
        Self {
            table: vec![0; 4_194_304], // 4M slots
            mask: 4_194_304 - 1,
        }
    }

    /// Lookup a 4-gram in the Tier 1 index
    pub fn lookup(&self, four_gram: &[u32]) -> Option<u32> {
        if four_gram.len() < 4 {
            return None;
        }

        let hash = self.hash_token_seq(four_gram);
        let slot = (hash & self.mask) as usize;

        if self.table[slot] == hash {
            Some(self.table[slot + 1]) // return position
        } else {
            let mut i = (slot + 1) & self.mask as usize;
            while i != slot {
                if self.table[i] == hash {
                    return Some(self.table[i + 1]);
                }
                if self.table[i] == 0 {
                    return None; // empty slot, not found
                }
                i = (i + 1) & self.mask as usize;
            }
            None
        }
    }

    /// Simplified hash for 4-gram lookup
    fn hash_token_seq(&self, four_gram: &[u32]) -> u32 {
        let mut h: u32 = 0;
        for (i, &token) in four_gram.iter().enumerate() {
            h ^= token.wrapping_mul(0x9e3779b9u32.wrapping_add(i as u32));
        }
        h
    }

    /// Insert a 4-gram into the Tier 1 index
    pub fn insert(&mut self, key: u32, position: u32) {
        let slot = (key & self.mask) as usize;

        if self.table[slot] == 0 || self.table[slot] == key {
            self.table[slot] = key;
            self.table[slot + 1] = position;
        } else {
            let mut i = (slot + 1) & self.mask as usize;
            while i != slot {
                if self.table[i] == 0 || self.table[i] == key {
                    self.table[i] = key;
                    self.table[i + 1] = position;
                    return;
                }
                i = (i + 1) & self.mask as usize;
            }
        }
    }
}

// ---------- Speculative modes and DFA — Days 17-20 grammar-constrained sampling ----------

/// Speculative modes from the cost-aware controller
pub enum SpeculativeMode {
    /// No speculation (W=1, pure decode)
    None,
    /// Tree search with W tokens
    Tree(u32),
    /// ExactCopy linear chain W=16 tokens
    ExactCopy,
}

/// DFA for grammar-constrained sampling (from §9)
pub struct Dfa {
    /// Compiled DFA states
    pub states: Vec<DfaState>,
    /// Transition table
    pub transitions: Vec<DfaTransition>,
    /// Output map per state
    pub outputs: Vec<Vec<u32>>,
    /// Start state index
    pub start_state: u32,
}

impl Dfa {
    /// Get the current state index
    pub fn current_state(&self) -> u32 {
        self.start_state
    }
}

/// DFA state
pub struct DfaState {
    pub index: u32,
    pub allowed_mask: [u64; 12], // 18992 words ≈ 12 × 64-bit words
    pub allowed_count: u16,
}

/// DFA transition
pub struct DfaTransition {
    pub from_state: u32,
    pub input_token: u32,
    pub to_state: u32,
}

// ---------- Shared memory set returned by create_and_unlink ----------

/// Wrapper for shared memory regions created by `create_and_unlink()`.
/// Provides access to the mmap'd blob and region size.
#[derive(Debug)]
pub struct ShmSet {
    /// Mmap'd pointer to the shared memory blob
    pub ptr: *mut u8,
    /// Total size of the shared memory region
    pub total_bytes: usize,
}

// ---------------------------------------------------------------------------
// create_and_unlink — create shared memory regions and unlink the name
// ---------------------------------------------------------------------------

/// Create shared memory regions and return a shm_set for mmap access.
/// This creates anonymous SHM using `shm_open`/`mmap` and ensures cleanup.
pub fn create_and_unlink() -> Result<ShmSet, io::Error> {
    // Use shm_open to create/anonymous SHM region
    let shm_name_cstr = shm_name("blob");

    let shm_fd = unsafe {
        libc::shm_open(
            shm_name_cstr.as_ptr(),
            libc::O_CREAT | libc::O_RDWR,
            libc::S_IRUSR as c_uint | libc::S_IWUSR as c_uint,
        )
    };

    if shm_fd < 0 {
        return Err(io::Error::last_os_error());
    }

    // Set the size
    let rc = unsafe { libc::ftruncate(shm_fd, TOTAL_SHM_BYTES as i64) };
    if rc != 0 {
        let _ = unsafe { libc::close(shm_fd) };
        return Err(io::Error::last_os_error());
    }

    // Map the region
    let ptr_raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            TOTAL_SHM_BYTES,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            shm_fd,
            0,
        )
    };
    let ptr = ptr_raw as *mut u8;

    if ptr_raw == libc::MAP_FAILED {
        let _ = unsafe { libc::close(shm_fd) };
        return Err(io::Error::last_os_error());
    }

    // Close the file descriptor (mmap owns the memory)
    let _ = unsafe { libc::close(shm_fd) };

    // Unlink the SHM name so it's cleaned up when all references are gone
    let _ = unsafe { libc::shm_unlink(shm_name_cstr.as_ptr()) };

    Ok(ShmSet {
        ptr,
        total_bytes: TOTAL_SHM_BYTES,
    })
}

// ---------------------------------------------------------------------------
// UDS handshake protocol (Hello → HelloAck)
// ---------------------------------------------------------------------------

/// Perform the UDS handshake protocol: send Hello, receive HelloAck.
/// This is used for server-client coordination via Unix domain socket.
///
/// # Arguments
///
/// * `socket_fd` - Raw Unix domain socket file descriptor (e.g., from `UnixStream::as_raw_fd()`)
pub fn uds_hello_ack(socket_fd: std::os::raw::c_int) -> io::Result<()> {
    // Send Hello message
    let hello = protocol::Hello::new(1, 16384, 64, [0u8; 32]);
    let hello_bytes = unsafe {
        std::slice::from_raw_parts(
            (&hello as * const protocol::Hello) as *const u8,
            std::mem::size_of::<protocol::Hello>(),
        )
    };
    // Use libc write for the raw fd
    let _ = unsafe { libc::write(socket_fd, hello_bytes.as_ptr() as *const ::std::os::raw::c_void, hello_bytes.len()) };

    // Receive HelloAck message
    let mut ack_buf = [0u8; 128];
    let _ = unsafe { libc::read(socket_fd, ack_buf.as_mut_ptr() as *mut ::std::os::raw::c_void, ack_buf.len()) };

    // Deserialize and validate the ack (simple copy - check magic bytes)
    // HelloAck has proto=1 at offset 0, same as Hello
    if hello_bytes.len() >= 4 {
        let ack_proto = u32::from_le_bytes([ack_buf[0], ack_buf[1], ack_buf[2], ack_buf[3]]);
        if ack_proto != 1 {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("expected proto=1 in HelloAck, got {}", ack_proto),
            ));
        }
    } else {
        return Err(io::Error::new(io::ErrorKind::Other, "HelloAck too short"));
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// ExactCopy W=16 linear variant for speculative decoding (Days 17-20)
// ---------------------------------------------------------------------------
