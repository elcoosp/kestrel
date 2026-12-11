use std::sync::atomic::Ordering;

#[derive(Debug)]
pub struct SpscRing<'a, T: Copy> {
    header: &'a RingHeader,
    slots: &'a mut [T],
    slot_count: u64,
    mask: u64,
}

/// Shared-memory ring header. `align(128)` means the allocation backing it
/// must be 128-byte aligned (a page-aligned SHM mapping qualifies; a plain
/// `Vec<u8>` does not — casting one previously relied on allocator luck).
/// The `AtomicU64` cursors assume lock-free 64-bit atomics in shared memory,
/// true on `aarch64`/`x86_64`; validate with [`SpscRing::new_checked`] before
/// trusting a header from another process.
#[repr(C, align(128))]
#[derive(Debug)]
pub struct RingHeader {
    pub magic: u64,
    pub version: u32,
    pub slot_bytes: u32,
    pub slot_count: u32,
    pub kind: u32,
    pub reserved: [u64; 13],
    pub head: std::sync::atomic::AtomicU64,
    pub reserved_h: [u64; 15],
    pub tail: std::sync::atomic::AtomicU64,
    pub reserved_t: [u64; 15],
    pub cancel_epoch: std::sync::atomic::AtomicU64,
    pub heartbeat: std::sync::atomic::AtomicU64,
    pub active_session: std::sync::atomic::AtomicU64,
    pub reserved_c: [u64; 13],
}

#[repr(C, align(64))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct A2eSlot {
    pub tag: u32,
    pub flags: u32,
    pub seq: u64,
    pub payload: [u64; 6],
}

#[repr(C, align(64))]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct E2aSlot {
    pub tag: u32,
    pub n_tokens: u32,
    pub seq: u64,
    pub tokens: [u32; 8],
    pub logprob_q8: [i8; 8],
    pub pos: u32,
    pub dfa_state: u32,
    pub accepted_depth: u8,
    pub finish: u8,
    pub reserved: [u8; 6],
}

/// Why a push failed. `Full` is the normal back-pressure case; `Misconfigured`
/// means the ring geometry cannot address the caller's slice at all.
#[derive(Debug, PartialEq, Eq)]
pub enum PushError<T> {
    Full(T),
    Misconfigured(T),
}

/// Why a pop failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopError {
    Misconfigured,
}

impl core::fmt::Display for PopError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PopError::Misconfigured => write!(f, "ring geometry does not match slot slice"),
        }
    }
}

impl std::error::Error for PopError {}

/// Why a header/slice combination was rejected by [`SpscRing::new_checked`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RingConfigError {
    NotPowerOfTwo(usize),
    TooSmall(usize),
    HeaderMismatch { expected: u32, actual: u32 },
}

impl core::fmt::Display for RingConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            RingConfigError::NotPowerOfTwo(n) => write!(f, "slot_count {n} is not a power of two"),
            RingConfigError::TooSmall(n) => write!(f, "slot_count {n} is below the minimum of 2"),
            RingConfigError::HeaderMismatch { expected, actual } => {
                write!(
                    f,
                    "header field {actual} does not match expected {expected}"
                )
            }
        }
    }
}

impl std::error::Error for RingConfigError {}

fn pow2_floor(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

impl<'a, T: Copy> SpscRing<'a, T> {
    /// Length-checked constructor: the effective slot count is the largest
    /// power of two not exceeding both `slot_count` and the slice length.
    /// (Previously the count was rounded *up*, so a 3000-slot slice silently
    /// behaved as a 4096-slot ring and rejected pushes past 3000.)
    #[must_use]
    pub fn new(header: &'a RingHeader, slots: &'a mut [T], slot_count: usize) -> Self {
        let usable = slot_count.min(slots.len());
        let sc = pow2_floor(usable);
        #[allow(clippy::cast_possible_truncation)]
        let sc_u64 = sc as u64;
        SpscRing {
            header,
            slots,
            slot_count: sc_u64,
            mask: sc_u64.wrapping_sub(1),
        }
    }

    /// Strict constructor for opening a ring in shared memory: requires a
    /// power-of-two count that fits the slice and a header whose
    /// `slot_count`/`slot_bytes` agree with the caller's geometry.
    ///
    /// # Errors
    /// Returns [`RingConfigError`] on any mismatch; never trusts header
    /// fields without validating them first.
    pub fn new_checked(
        header: &'a RingHeader,
        slots: &'a mut [T],
        slot_count: usize,
    ) -> Result<Self, RingConfigError> {
        if slot_count == 0 {
            return Err(RingConfigError::TooSmall(slot_count));
        }
        if !slot_count.is_power_of_two() {
            return Err(RingConfigError::NotPowerOfTwo(slot_count));
        }
        if slot_count < 2 || slot_count > slots.len() {
            return Err(RingConfigError::TooSmall(slot_count));
        }
        #[allow(clippy::cast_possible_truncation)]
        let expected_count = slot_count as u32;
        if header.slot_count != expected_count {
            return Err(RingConfigError::HeaderMismatch {
                expected: expected_count,
                actual: header.slot_count,
            });
        }
        #[allow(clippy::cast_possible_truncation)]
        let expected_bytes = core::mem::size_of::<T>() as u32;
        if header.slot_bytes != expected_bytes {
            return Err(RingConfigError::HeaderMismatch {
                expected: expected_bytes,
                actual: header.slot_bytes,
            });
        }
        Ok(Self::new(header, slots, slot_count))
    }

    /// Number of addressable slots (power of two, or 0 if misconfigured).
    #[must_use]
    pub fn slot_count(&self) -> u64 {
        self.slot_count
    }

    /// Usable capacity: `slot_count - 1` (one slot distinguishes full/empty).
    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.slot_count.saturating_sub(1)
    }

    /// Push one item. `head` is the producer cursor, `tail` the consumer's.
    ///
    /// # Errors
    /// [`PushError::Full`] when at capacity; [`PushError::Misconfigured`]
    /// when the ring geometry cannot address the slot slice.
    pub fn try_push(&mut self, item: T) -> Result<(), PushError<T>> {
        let tail = self.header.tail.load(Ordering::Relaxed);
        let head = self.header.head.load(Ordering::Acquire);
        let available = head.wrapping_sub(tail);
        if available >= self.capacity() {
            return Err(PushError::Full(item));
        }
        let idx = usize::try_from(head & self.mask).unwrap_or(usize::MAX);
        if self.slot_count < 2 || idx >= self.slots.len() {
            return Err(PushError::Misconfigured(item));
        }
        self.slots[idx] = item;
        self.header
            .head
            .store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Pop one item, or `None` when empty.
    ///
    /// # Errors
    /// [`PopError::Misconfigured`] when the ring geometry cannot address
    /// the slot slice (distinct from empty).
    pub fn try_pop(&mut self) -> Result<Option<T>, PopError> {
        let tail = self.header.tail.load(Ordering::Relaxed);
        let head = self.header.head.load(Ordering::Acquire);
        if head == tail {
            return Ok(None);
        }
        let idx = usize::try_from(tail & self.mask).unwrap_or(usize::MAX);
        if self.slot_count < 2 || idx >= self.slots.len() {
            return Err(PopError::Misconfigured);
        }
        let item = self.slots[idx];
        self.header
            .tail
            .store(tail.wrapping_add(1), Ordering::Release);
        Ok(Some(item))
    }
}
