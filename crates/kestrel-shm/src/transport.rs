// ---------- Utility functions (must be before any other use) ----------

use std::io;

use crate::protocol;

// ---------- Region sizes from §2.3 ----------
// Single source of truth lives in `protocol`; re-exported here so existing
// `transport::TOTAL_SHM_BYTES` paths keep working. (A duplicated copy in
// kestreld previously drifted from this total by 1 MiB.)
pub use crate::protocol::{
    BLOB_BYTES, ENGRAM_STAGE_BYTES, LOGITS_BYTES, MASK_BYTES, RING_BYTES, TOTAL_SHM_BYTES,
};

fn shm_name(region: &str) -> Result<std::ffi::CString, io::Error> {
    let name = if region.starts_with('/') {
        region.to_string()
    } else {
        format!("/kestrel-{region}")
    };
    std::ffi::CString::new(name).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("shm name contains interior NUL: {e}"),
        )
    })
}

/// Detect the host page size via `sysconf(_SC_PAGESIZE)` (the previous
/// hardcode of 16 KiB on all macOS / 4 KiB elsewhere was wrong on Intel Macs
/// and Linux arm64). Falls back to 4096 if the query fails.
#[must_use]
pub fn detect_page_size() -> usize {
    let rc = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    usize::try_from(rc).ok().filter(|&n| n > 0).unwrap_or(4096)
}

// ---------- Engram tier — three-level memory hierarchy per architecture §13.1 / Days 13-16 ----------

/// Engram tier levels: HOT (SHM), WARM (file-backed), COLD (disk/persistent)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EngramTier {
    Hot,  // In shared memory, nearest to GPU, lowest latency
    Warm, // File-backed via F_RDADVISE/MADV_DONTNEED, moderate latency
    Cold, // On-disk, paged out, highest latency but unlimited capacity
}

// ---------- NgramIndex — Days 17-20 n-gram hash table ----------

/// N-gram hash table for speculative decoding (CPU-side index).
///
/// Entries are packed `(key << 32) | position` in a zero-initialised
/// `Vec<u64>` plus a separate occupancy bitmap, so key `0` is legitimate
/// rather than the empty sentinel. (The previous raw-pointer buffer was
/// unchecked on OOM, read uninitialised memory, leaked without `Drop`, and
/// `Clone` aliased the raw pointer between two owners; `probe` also scanned
/// from byte 0 with a 4-byte stride over 8-byte entries, duplicating hits.)
/// No `Clone`: cloning an index would silently fork the table.
#[derive(Debug, PartialEq)]
pub struct NgramIndex {
    /// Packed entry table, length `slot_count`.
    pub buffer: Vec<u64>,
    /// Occupancy flags, parallel to `buffer`.
    pub occupied: Vec<bool>,
    /// Number of slots in the table (power of 2)
    pub slot_count: u32,
    /// Mask for slot index (`slot_count - 1`)
    pub slot_mask: u32,
    /// Per-head hash salts (from `ModelConfig`)
    pub head_salts: Vec<u32>,
}

impl NgramIndex {
    /// Create a new n-gram index with the given slot count and head salts.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] if `slot_count` is not a
    /// non-zero power of two, or [`io::ErrorKind::OutOfMemory`] if the
    /// table allocation fails (checked, never an unchecked null deref).
    pub fn new(slot_count: u32, head_salts: Vec<u32>) -> Result<Self, io::Error> {
        if slot_count == 0 || (slot_count & (slot_count - 1)) != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "slot_count must be power of 2",
            ));
        }
        let n = slot_count as usize;
        let mut buffer: Vec<u64> = Vec::new();
        buffer.try_reserve_exact(n).map_err(|e| {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!("ngram table alloc: {e}"),
            )
        })?;
        buffer.resize(n, 0);
        Ok(NgramIndex {
            buffer,
            occupied: vec![false; n],
            slot_count,
            slot_mask: slot_count - 1,
            head_salts,
        })
    }

    /// Probe the n-gram table for a given token sequence.
    /// Returns up to `max_tokens` continuation positions found.
    /// Starts at the hash home slot and stops at the first empty slot.
    #[must_use]
    pub fn probe(&self, token_seq: &[u32], max_tokens: u32) -> Vec<u32> {
        if token_seq.is_empty() || max_tokens == 0 {
            return vec![];
        }
        let key = self.hash_token_seq(token_seq);
        let mut results = Vec::new();
        let mask = self.slot_mask as usize;
        let home = (key as usize) & mask;
        let mut slot = home;
        loop {
            if !self.occupied[slot] {
                break;
            }
            let entry = self.buffer[slot];
            let stored_key = (entry >> 32) as u32;
            if stored_key == key {
                results.push((entry & 0xFFFF_FFFF) as u32);
                if results.len() >= max_tokens as usize {
                    break;
                }
            }
            slot = (slot + 1) & mask;
            if slot == home {
                break;
            }
        }
        results
    }

    /// Hash a token sequence with this index's head salts. `insert` takes a
    /// key produced here (or by the caller, if it replicates this hash).
    #[must_use]
    pub fn hash_for(&self, token_seq: &[u32]) -> u32 {
        self.hash_token_seq(token_seq)
    }

    /// Simplified hash for 4-gram lookup
    fn hash_token_seq(&self, token_seq: &[u32]) -> u32 {
        let mut h: u32 = 0;
        for (i, &token) in token_seq.iter().enumerate() {
            let n = u32::try_from(i).unwrap_or(u32::MAX);
            h ^= token.wrapping_mul(0x9e37_79b9u32.wrapping_add(n));
        }
        for (i, &salt) in self.head_salts.iter().enumerate() {
            let n = u32::try_from(i).unwrap_or(u32::MAX);
            h ^= salt.wrapping_mul(n.saturating_add(1));
        }
        h
    }

    /// Insert `position` under precomputed `key` (see [`NgramIndex::hash_for`]).
    /// Called by the harness after each committed token sequence.
    /// Linear-probes to the first empty or same-key slot.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] if the table is full.
    pub fn insert(&mut self, key: u32, position: u32) -> Result<(), io::Error> {
        let mask = self.slot_mask as usize;
        let home = (key as usize) & mask;
        let mut slot = home;
        loop {
            if !self.occupied[slot] {
                self.buffer[slot] = (u64::from(key) << 32) | u64::from(position);
                self.occupied[slot] = true;
                return Ok(());
            }
            let stored_key = (self.buffer[slot] >> 32) as u32;
            if stored_key == key {
                self.buffer[slot] = (u64::from(key) << 32) | u64::from(position);
                return Ok(());
            }
            slot = (slot + 1) & mask;
            if slot == home {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "ngram index full",
                ));
            }
        }
    }

    /// Get the number of slots in the table.
    #[must_use]
    pub fn slot_count(&self) -> u32 {
        self.slot_count
    }

    /// Get the slot mask for index computation.
    #[must_use]
    pub fn slot_mask(&self) -> u32 {
        self.slot_mask
    }
}

// ---------- Tier1Index — Days 17-20 4-gram lookup index ----------

/// Tier 1 index for 4-gram lookup using an open-addressed hash table.
///
/// Keys and positions live in parallel vectors with a separate occupancy
/// bitmap. (The previous interleaved `Vec<u32>` stepped by 1, misaligning
/// key/position pairs after collisions, indexed `slot + 1` past the end on
/// the last slot, and treated hash `0` as the empty sentinel — so a lookup
/// of `[0,0,0,0]` on an empty table returned `Some(0)`.)
#[derive(Debug)]
pub struct Tier1Index {
    /// Stored keys, length `mask + 1`.
    pub keys: Vec<u32>,
    /// Stored positions, parallel to `keys`.
    pub positions: Vec<u32>,
    /// Occupancy flags, parallel to `keys`.
    pub occupied: Vec<bool>,
    /// Mask for index computation
    pub mask: u32,
}

impl Default for Tier1Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Tier1Index {
    /// Create a new Tier 1 index (4,194,304 slots).
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(4_194_304)
    }

    /// Create a Tier 1 index with `slot_count` slots (power of two).
    ///
    /// # Panics
    /// Panics if `slot_count` is zero or not a power of two.
    #[must_use]
    pub fn with_capacity(slot_count: usize) -> Self {
        assert!(
            slot_count.is_power_of_two(),
            "Tier1Index slot_count must be a power of two, got {slot_count}"
        );
        let mask = u32::try_from(slot_count - 1).unwrap_or(u32::MAX);
        Self {
            keys: vec![0; slot_count],
            positions: vec![0; slot_count],
            occupied: vec![false; slot_count],
            mask,
        }
    }

    /// Hash a 4-gram the way [`Tier1Index::lookup`] does. `insert` takes a
    /// raw key that the caller must have produced with this hash (or an
    /// equivalent), matching the previous API contract.
    #[must_use]
    pub fn hash_for(&self, four_gram: &[u32]) -> u32 {
        Self::hash_token_seq(four_gram)
    }

    /// Lookup a 4-gram in the Tier 1 index.
    #[must_use]
    pub fn lookup(&self, four_gram: &[u32]) -> Option<u32> {
        if four_gram.len() < 4 {
            return None;
        }
        let hash = Self::hash_token_seq(four_gram);
        let mask = self.mask as usize;
        let home = (hash as usize) & mask;
        let mut slot = home;
        loop {
            if !self.occupied[slot] {
                return None;
            }
            if self.keys[slot] == hash {
                return Some(self.positions[slot]);
            }
            slot = (slot + 1) & mask;
            if slot == home {
                return None;
            }
        }
    }

    /// Simplified hash for 4-gram lookup
    fn hash_token_seq(four_gram: &[u32]) -> u32 {
        let mut h: u32 = 0;
        for (i, &token) in four_gram.iter().enumerate() {
            let n = u32::try_from(i).unwrap_or(u32::MAX);
            h ^= token.wrapping_mul(0x9e37_79b9u32.wrapping_add(n));
        }
        h
    }

    /// Insert `position` under raw `key` (see [`Tier1Index::hash_for`]).
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] if the table is full (the
    /// previous implementation silently dropped the entry).
    pub fn insert(&mut self, key: u32, position: u32) -> Result<(), io::Error> {
        let mask = self.mask as usize;
        let home = (key as usize) & mask;
        let mut slot = home;
        loop {
            if !self.occupied[slot] || self.keys[slot] == key {
                self.keys[slot] = key;
                self.positions[slot] = position;
                self.occupied[slot] = true;
                return Ok(());
            }
            slot = (slot + 1) & mask;
            if slot == home {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "tier1 index full",
                ));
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
    /// `ExactCopy` linear chain W=16 tokens
    ExactCopy,
}

// NOTE: a duplicate dead `Dfa`/`DfaState`/`DfaTransition` set used to live
// here; its `current_state()` always returned the start state and it had no
// transition method. The single DFA implementation is `kestrel_grammar::DFA`.

// ---------- Shared memory set returned by create_and_unlink ----------

/// Logical sub-regions of the single mapping (§2.3). Six names/offsets
/// into one `mmap`; fd passing (§2.1) transfers the mapping itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShmRegion {
    A2eRing,
    E2aRing,
    Blob,
    Logits,
    Mask,
    EngramStage,
}

/// Ring sub-region size (each ring is half of `RING_BYTES`).
pub const RING_EACH_BYTES: usize = RING_BYTES / 2;
pub const A2E_OFFSET: usize = 0;
pub const E2A_OFFSET: usize = A2E_OFFSET + RING_EACH_BYTES;
pub const BLOB_OFFSET: usize = E2A_OFFSET + RING_EACH_BYTES;
pub const LOGITS_OFFSET: usize = BLOB_OFFSET + BLOB_BYTES;
pub const MASK_OFFSET: usize = LOGITS_OFFSET + LOGITS_BYTES;
pub const ENGRAM_OFFSET: usize = MASK_OFFSET + MASK_BYTES;

const _: [(); ENGRAM_OFFSET + ENGRAM_STAGE_BYTES] = [(); TOTAL_SHM_BYTES];

impl ShmRegion {
    #[must_use]
    pub const fn offset(self) -> usize {
        match self {
            Self::A2eRing => A2E_OFFSET,
            Self::E2aRing => E2A_OFFSET,
            Self::Blob => BLOB_OFFSET,
            Self::Logits => LOGITS_OFFSET,
            Self::Mask => MASK_OFFSET,
            Self::EngramStage => ENGRAM_OFFSET,
        }
    }

    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::A2eRing | Self::E2aRing => RING_EACH_BYTES,
            Self::Blob => BLOB_BYTES,
            Self::Logits => LOGITS_BYTES,
            Self::Mask => MASK_BYTES,
            Self::EngramStage => ENGRAM_STAGE_BYTES,
        }
    }

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::A2eRing => "a2e_ring",
            Self::E2aRing => "e2a_ring",
            Self::Blob => "blob",
            Self::Logits => "logits",
            Self::Mask => "mask",
            Self::EngramStage => "engram_stage",
        }
    }

    /// All six regions in layout order.
    #[must_use]
    pub const fn all() -> [Self; 6] {
        [
            Self::A2eRing,
            Self::E2aRing,
            Self::Blob,
            Self::Logits,
            Self::Mask,
            Self::EngramStage,
        ]
    }
}

/// Owner of the single shared-memory mapping created by
/// [`create_and_unlink`]. The six §2.3 regions are logical subdivisions of
/// this one mapping (there is no per-region `mmap` or `SCM_RIGHTS` passing
/// yet). Dropping the set `munmap`s the region; previously the mapping
/// leaked for the life of the process.
#[derive(Debug)]
pub struct ShmSet {
    ptr: *mut u8,
    total_bytes: usize,
}

impl ShmSet {
    /// Raw base pointer of the mapping. Callers must not write outside
    /// `total_bytes` and must stop using it after the set is dropped.
    #[must_use]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    /// Total size of the mapping in bytes.
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Byte range of `region` inside the mapping, if it fits.
    #[must_use]
    pub fn region_range(&self, region: ShmRegion) -> Option<std::ops::Range<usize>> {
        let start = region.offset();
        let end = start.checked_add(region.bytes())?;
        (end <= self.total_bytes).then_some(start..end)
    }

    /// Base pointer of `region`, if it fits inside the mapping.
    /// Caller must respect the region bounds while the set is alive.
    #[must_use]
    pub fn region_ptr(&self, region: ShmRegion) -> Option<*mut u8> {
        let range = self.region_range(region)?;
        // SAFETY: ptr is offset by a bounds-checked in-mapping offset.
        Some(unsafe { self.ptr.add(range.start) })
    }
}

impl Drop for ShmSet {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `ptr` came from `mmap` in `create_and_unlink_named`
            // with exactly `total_bytes` length and is owned solely here.
            unsafe {
                let _ = libc::munmap(self.ptr.cast::<libc::c_void>(), self.total_bytes);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// create_and_unlink — create the shared memory region and unlink the name
// ---------------------------------------------------------------------------

fn step_err(step: &str, name: &std::ffi::CString) -> io::Error {
    let e = io::Error::last_os_error();
    io::Error::new(
        e.kind(),
        format!("{step} failed for {}: {e}", name.to_string_lossy()),
    )
}

/// Create the shared-memory region under `region` (see [`shm_name`]) and
/// return its mapping, unlinking the name immediately.
///
/// Any pre-existing object under the same name is unlinked first, then the
/// object is created with `O_EXCL`: the previous fixed-name
/// `O_CREAT|O_RDWR` open failed with `EINVAL` on stale objects and let two
/// daemons truncate each other's live mapping.
///
/// # Errors
/// Propagates the failing step (`shm_unlink`/`shm_open`/`ftruncate`/`mmap`)
/// with its OS error and the object name.
pub fn create_and_unlink_named(region: &str) -> Result<ShmSet, io::Error> {
    let (set, fd) = create_and_unlink_named_with_fd(region)?;
    unsafe {
        let _ = libc::close(fd);
    }
    Ok(set)
}

/// Like [`create_and_unlink_named`] but also returns the still-open SHM
/// fd for `SCM_RIGHTS` passing to clients (§2.1). The object name is
/// unlinked immediately, so the fd is the only handle: the caller owns
/// it and must close it when done passing/sharing.
///
/// # Panics
/// The `TOTAL_SHM_BYTES` → `i64` conversion is a compile-time constant
/// far below `i64::MAX`; its `expect` is unreachable.
///
/// # Errors
/// As [`create_and_unlink_named`].
pub fn create_and_unlink_named_with_fd(
    region: &str,
) -> Result<(ShmSet, std::os::raw::c_int), io::Error> {
    let name = shm_name(region)?;
    // Best-effort: remove a stale object from a crashed previous run.
    // ENOENT (nothing stale) is expected and ignored.
    unsafe {
        let _ = libc::shm_unlink(name.as_ptr());
    }
    let shm_fd = unsafe {
        libc::shm_open(
            name.as_ptr(),
            libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
            // `mode_t` is u16 on Darwin; variadic calls there reject it
            // outright (E0617), so promote to c_uint on every host.
            libc::c_uint::from(libc::S_IRUSR | libc::S_IWUSR),
        )
    };
    if shm_fd < 0 {
        return Err(step_err("shm_open", &name));
    }
    let rc = unsafe {
        libc::ftruncate(
            shm_fd,
            i64::try_from(TOTAL_SHM_BYTES).expect("shm length fits i64"),
        )
    };
    if rc != 0 {
        let err = step_err("ftruncate", &name);
        unsafe {
            let _ = libc::close(shm_fd);
            let _ = libc::shm_unlink(name.as_ptr());
        }
        return Err(err);
    }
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
    if ptr_raw == libc::MAP_FAILED {
        let err = step_err("mmap", &name);
        unsafe {
            let _ = libc::close(shm_fd);
            let _ = libc::shm_unlink(name.as_ptr());
        }
        return Err(err);
    }
    unsafe {
        let _ = libc::shm_unlink(name.as_ptr());
    }
    Ok((
        ShmSet {
            ptr: ptr_raw.cast::<u8>(),
            total_bytes: TOTAL_SHM_BYTES,
        },
        shm_fd,
    ))
}

/// Create the default `/kestrel-blob` shared-memory region; see
/// [`create_and_unlink_named`].
///
/// # Errors
/// See [`create_and_unlink_named`].
pub fn create_and_unlink() -> Result<ShmSet, io::Error> {
    create_and_unlink_named("blob")
}

/// Map an existing shared-memory fd (received via [`recv_fd`] or from
/// `shm_open`) of `len` bytes. The caller keeps ownership of `fd` and
/// may close it after a successful map; the returned set `munmap`s on drop.
///
/// # Errors
/// Returns the OS error if `mmap` fails.
pub fn map_fd(fd: std::os::raw::c_int, len: usize) -> Result<ShmSet, io::Error> {
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    Ok(ShmSet {
        ptr: ptr.cast::<u8>(),
        total_bytes: len,
    })
}

/// Send one fd over a connected unix socket with `SCM_RIGHTS` (§2.1 fd
/// passing), preceded by a single payload byte. Loops on `EINTR`.
///
/// # Errors
/// Returns the OS error on send failure.
pub fn send_fd(sock_fd: std::os::raw::c_int, fd_to_send: std::os::raw::c_int) -> io::Result<()> {
    use std::os::raw::c_int;
    let mut payload = *b"F";
    let mut iov = libc::iovec {
        iov_base: payload.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: payload.len(),
    };
    let payload_len = u32::try_from(core::mem::size_of::<c_int>()).unwrap_or(u32::MAX);
    // CMSG_SPACE/CMSG_LEN return c_uint; the msghdr/cmsg_len fields are
    // c_uint on macOS and size_t on Linux, so keep the lengths in u32
    // and widen only where the target field is size_t.
    let ctrl_len: u32 = unsafe { libc::CMSG_SPACE(payload_len) };
    let mut ctrl = vec![0u8; ctrl_len as usize];
    let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
    msg.msg_iov = std::ptr::addr_of_mut!(iov);
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl.as_mut_ptr().cast::<libc::c_void>();
    #[cfg(target_os = "macos")]
    {
        msg.msg_controllen = ctrl_len;
    }
    #[cfg(not(target_os = "macos"))]
    {
        // u32 → usize widens; cannot truncate on any supported target.
        msg.msg_controllen = ctrl_len as usize;
    }
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(std::ptr::addr_of!(msg).cast_mut()) };
    if cmsg.is_null() {
        return Err(io::Error::other("CMSG_FIRSTHDR null"));
    }
    unsafe {
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        #[cfg(target_os = "macos")]
        {
            (*cmsg).cmsg_len = libc::CMSG_LEN(payload_len);
        }
        #[cfg(not(target_os = "macos"))]
        {
            (*cmsg).cmsg_len = libc::CMSG_LEN(payload_len) as usize;
        }
        let data = libc::CMSG_DATA(cmsg);
        let fd_bytes = fd_to_send.to_ne_bytes();
        std::ptr::copy_nonoverlapping(fd_bytes.as_ptr(), data.cast::<u8>(), fd_bytes.len());
    }
    loop {
        let n = unsafe { libc::sendmsg(sock_fd, std::ptr::addr_of!(msg).cast_mut(), 0) };
        if n >= 0 {
            return Ok(());
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

/// Receive one fd sent by [`send_fd`]. The returned fd is owned by the
/// caller (close it when done mapping).
///
/// # Errors
/// Returns the OS error, or `InvalidData` if no fd arrived.
pub fn recv_fd(sock_fd: std::os::raw::c_int) -> io::Result<std::os::raw::c_int> {
    use std::os::raw::c_int;
    let mut payload = [0u8; 1];
    let mut iov = libc::iovec {
        iov_base: payload.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: payload.len(),
    };
    let payload_len = u32::try_from(core::mem::size_of::<c_int>()).unwrap_or(u32::MAX);
    let ctrl_len: u32 = unsafe { libc::CMSG_SPACE(payload_len) };
    let mut ctrl = vec![0u8; ctrl_len as usize];
    let mut msg: libc::msghdr = unsafe { core::mem::zeroed() };
    msg.msg_iov = std::ptr::addr_of_mut!(iov);
    msg.msg_iovlen = 1;
    msg.msg_control = ctrl.as_mut_ptr().cast::<libc::c_void>();
    #[cfg(target_os = "macos")]
    {
        msg.msg_controllen = ctrl_len;
    }
    #[cfg(not(target_os = "macos"))]
    {
        msg.msg_controllen = ctrl_len as usize;
    }
    loop {
        let n = unsafe { libc::recvmsg(sock_fd, std::ptr::addr_of_mut!(msg), 0) };
        if n >= 0 {
            break;
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
    let cmsg = unsafe { libc::CMSG_FIRSTHDR(std::ptr::addr_of!(msg).cast_mut()) };
    if cmsg.is_null() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no control message",
        ));
    }
    let (level, ty) = unsafe { ((*cmsg).cmsg_level, (*cmsg).cmsg_type) };
    if level != libc::SOL_SOCKET || ty != libc::SCM_RIGHTS {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not SCM_RIGHTS"));
    }
    let data = unsafe { libc::CMSG_DATA(cmsg) };
    let fd = unsafe { std::ptr::read_unaligned(data.cast::<c_int>()) };
    Ok(fd)
}

// ---------------------------------------------------------------------------
// UDS handshake protocol (Hello → HelloAck)
// ---------------------------------------------------------------------------

/// App cache-line size advertised in the handshake (ARCHITECTURE §2.1).
pub const CACHE_LINE: u32 = 128;
/// Protocol word for `Hello`.
pub const PROTO_HELLO: u32 = 1;
/// Protocol word for `HelloAck`.
pub const PROTO_HELLO_ACK: u32 = 2;

fn write_all_fd(fd: std::os::raw::c_int, mut buf: &[u8]) -> io::Result<()> {
    while !buf.is_empty() {
        let n = unsafe { libc::write(fd, buf.as_ptr().cast::<libc::c_void>(), buf.len()) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "write returned 0 bytes",
            ));
        }
        let written = usize::try_from(n).unwrap_or(0);
        buf = &buf[written.min(buf.len())..];
    }
    Ok(())
}

fn read_exact_fd(fd: std::os::raw::c_int, buf: &mut [u8]) -> io::Result<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = unsafe {
            libc::read(
                fd,
                buf.as_mut_ptr().add(filled).cast::<libc::c_void>(),
                buf.len() - filled,
            )
        };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "peer closed connection mid-frame",
            ));
        }
        let read = usize::try_from(n).unwrap_or(0);
        filled += read.min(buf.len() - filled);
    }
    Ok(())
}

fn hello_bytes() -> [u8; 128] {
    let hello = protocol::Hello::new(
        PROTO_HELLO,
        u32::try_from(detect_page_size()).unwrap_or(4096),
        CACHE_LINE,
        [0u8; 32],
    );
    let mut out = [0u8; 128];
    out.copy_from_slice(unsafe {
        std::slice::from_raw_parts(
            std::ptr::addr_of!(hello).cast::<u8>(),
            core::mem::size_of::<protocol::Hello>(),
        )
    });
    out
}

fn hello_ack_bytes() -> [u8; 128] {
    let ack = protocol::HelloAck::new(
        PROTO_HELLO_ACK,
        u32::try_from(detect_page_size()).unwrap_or(4096),
        CACHE_LINE,
    );
    let mut out = [0u8; 128];
    out.copy_from_slice(unsafe {
        std::slice::from_raw_parts(
            std::ptr::addr_of!(ack).cast::<u8>(),
            core::mem::size_of::<protocol::HelloAck>(),
        )
    });
    out
}

fn proto_of(frame: &[u8; 128]) -> u32 {
    u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]])
}

fn page_size_of(frame: &[u8; 128]) -> u32 {
    u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]])
}

/// Client half of the UDS handshake (§2.1): send `Hello` (proto 1), then
/// require a `HelloAck` (proto 2) advertising this host's page size.
/// Writes/reads loop over partial transfers and `EINTR`; results are never
/// discarded. (The previous single-shot version discarded both return
/// counts, validated its own sent length instead of bytes read, hardcoded
/// page size 16384/cache line 64, and demanded ack proto 1 while
/// `serialize_uds_message(HelloAck)` writes proto 2.)
///
/// # Errors
/// Returns an I/O error on short/failed transfer, or
/// [`io::ErrorKind::InvalidData`] if the peer's frame is not a `HelloAck` for
/// this page size.
pub fn uds_client_hello(socket_fd: std::os::raw::c_int) -> io::Result<()> {
    write_all_fd(socket_fd, &hello_bytes())?;
    let mut ack = [0u8; 128];
    read_exact_fd(socket_fd, &mut ack)?;
    if proto_of(&ack) != PROTO_HELLO_ACK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "expected HelloAck proto={PROTO_HELLO_ACK}, got {}",
                proto_of(&ack)
            ),
        ));
    }
    let expected = u32::try_from(detect_page_size()).unwrap_or(0);
    if page_size_of(&ack) != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "HelloAck page_size {} != local {expected}",
                page_size_of(&ack)
            ),
        ));
    }
    Ok(())
}

/// Server half of the UDS handshake (§2.1): require `Hello` (proto 1) for
/// this host's page size, then reply `HelloAck` (proto 2).
///
/// # Errors
/// As [`uds_client_hello`].
pub fn uds_server_hello(socket_fd: std::os::raw::c_int) -> io::Result<()> {
    let mut hello = [0u8; 128];
    read_exact_fd(socket_fd, &mut hello)?;
    if proto_of(&hello) != PROTO_HELLO {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "expected Hello proto={PROTO_HELLO}, got {}",
                proto_of(&hello)
            ),
        ));
    }
    let expected = u32::try_from(detect_page_size()).unwrap_or(0);
    if page_size_of(&hello) != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Hello page_size {} != local {expected}",
                page_size_of(&hello)
            ),
        ));
    }
    write_all_fd(socket_fd, &hello_ack_bytes())
}

/// Perform the UDS handshake from the client side. Kept for compatibility;
/// new code should call [`uds_client_hello`] / [`uds_server_hello`]
/// explicitly (both demos previously called this same client-style
/// function, so each side sent `Hello` and each accepted it as the "ack").
///
/// # Errors
/// As [`uds_client_hello`].
pub fn uds_hello_ack(socket_fd: std::os::raw::c_int) -> io::Result<()> {
    uds_client_hello(socket_fd)
}

// ---------------------------------------------------------------------------
// ExactCopy W=16 linear variant for speculative decoding (Days 17-20)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read as _;
    use std::os::fd::AsRawFd as _;
    use std::os::unix::net::UnixStream;

    #[test]
    fn ngram_insert_probe_round_trip_no_duplicates() {
        let mut idx = NgramIndex::new(1024, vec![]).unwrap();
        let key = idx.hash_for(&[42]);
        idx.insert(key, 777).unwrap();
        assert_eq!(idx.probe(&[42], 4), vec![777]);
        // Key 0 must not alias the empty sentinel.
        idx.insert(0, 55).unwrap();
        assert_eq!(idx.buffer[0], 55);
        assert!(idx.occupied[0]);
    }

    #[test]
    fn ngram_rejects_non_pow2() {
        assert!(NgramIndex::new(1000, vec![]).is_err());
        assert!(NgramIndex::new(0, vec![]).is_err());
    }

    #[test]
    fn tier1_last_slot_and_hash_zero() {
        let mut t = Tier1Index::with_capacity(8);
        // Hash-0 lookup on empty table must miss (previously Some(0)).
        assert_eq!(t.lookup(&[0, 0, 0, 0]), None);
        // Last-slot insert must not panic (previously index OOB).
        t.insert(t.mask, 777).unwrap();
        assert_eq!(t.positions[t.mask as usize], 777);
        // Round-trip through hash_for/lookup.
        let gram = [10u32, 20, 30, 40];
        let key = t.hash_for(&gram);
        t.insert(key, 99).unwrap();
        assert_eq!(t.lookup(&gram), Some(99));
        // Short gram misses.
        assert_eq!(t.lookup(&[1, 2]), None);
    }

    #[test]
    fn tier1_full_table_errors() {
        let mut t = Tier1Index::with_capacity(2);
        t.insert(0, 1).unwrap();
        t.insert(1, 2).unwrap();
        assert!(t.insert(2, 3).is_err());
    }

    #[test]
    fn handshake_client_server_pair() {
        let (client, server) = UnixStream::pair().unwrap();
        let server_thread = std::thread::spawn(move || uds_server_hello(server.as_raw_fd()));
        let client_result = uds_client_hello(client.as_raw_fd());
        assert!(client_result.is_ok(), "client: {client_result:?}");
        assert!(server_thread.join().unwrap().is_ok());
    }

    #[test]
    fn handshake_rejects_wrong_proto() {
        use std::io::Write as _;
        let (mut client, mut server) = UnixStream::pair().unwrap();
        // Fake server replies with proto=1 (Hello) instead of HelloAck.
        let fake = hello_bytes();
        let handle = std::thread::spawn(move || {
            let mut buf = [0u8; 128];
            let _ = server.read_exact(&mut buf);
            let _ = server.write_all(&fake);
            let _ = buf;
        });
        assert!(uds_client_hello(client.as_raw_fd()).is_err());
        let _ = handle.join();
        let _ = client.flush();
    }

    #[test]
    fn page_size_is_detected() {
        assert!(detect_page_size().is_power_of_two());
    }

    #[test]
    fn region_layout_covers_total_without_gaps() {
        let mut expect = 0usize;
        for region in ShmRegion::all() {
            assert_eq!(region.offset(), expect, "gap before {}", region.name());
            expect += region.bytes();
        }
        assert_eq!(expect, TOTAL_SHM_BYTES);
    }

    #[test]
    fn fd_passing_shares_memory_coherently() {
        use std::os::unix::io::AsRawFd;
        // Create a named SHM object manually so we keep an fd to send.
        let name = format!("/kestrel-fdpass-test-{}", std::process::id());
        let cname = std::ffi::CString::new(name.clone()).unwrap();
        let fd = unsafe {
            libc::shm_unlink(cname.as_ptr());
            libc::shm_open(
                cname.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                0o600,
            )
        };
        assert!(fd >= 0, "shm_open failed: {}", io::Error::last_os_error());
        assert_eq!(unsafe { libc::ftruncate(fd, 4096) }, 0);
        let original = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            )
        };
        assert_ne!(original, libc::MAP_FAILED);

        let (a, b) = UnixStream::pair().unwrap();
        let sender = std::thread::spawn(move || send_fd(a.as_raw_fd(), fd));
        let received = recv_fd(b.as_raw_fd()).unwrap();
        sender.join().unwrap().unwrap();
        assert!(received >= 0);
        let shared = map_fd(received, 4096).unwrap();
        assert!(shared.region_range(ShmRegion::A2eRing).is_none()); // larger than 4 KiB test map
        // Write via received mapping, read via original mapping.
        unsafe {
            *shared.ptr().add(100) = 0xAB;
            assert_eq!(*(original.cast::<u8>().add(100)), 0xAB);
        }
        drop(shared);
        unsafe {
            let _ = libc::close(received);
            let _ = libc::munmap(original, 4096);
            let _ = libc::close(fd);
            let _ = libc::shm_unlink(cname.as_ptr());
        }
    }
}
