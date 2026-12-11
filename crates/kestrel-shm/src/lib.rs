//! Kestrel SHM - Shared memory and IPC for the kestrel inference engine.
//!
//! This crate provides:
//! - `SpscRing`: Generic single-producer, single-consumer ring buffer backed by shared memory
//! - `protocol`: Fixed 128-byte control message structs for UDS communication
//! - `transport`: POSIX `shm_open` + `mmap` + UDS handshake transport
//! - `ring.rs` types: `RingHeader`, `A2eSlot`, `E2aSlot`

pub mod protocol;
pub mod ring;
pub mod transport;

// Re-export key types for convenience
pub use ring::{A2eSlot, E2aSlot, PopError, PushError, RingConfigError, RingHeader, SpscRing};

/// 128-byte aligned zeroed allocation for `RingHeader` tests (a plain
/// `Vec<u8>` is only 1-byte aligned and casting it to `*mut RingHeader`
/// is UB that previously passed by allocator luck).
#[cfg(test)]
struct AlignedAlloc {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

#[cfg(test)]
impl AlignedAlloc {
    fn new(size: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(size, 128).unwrap();
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned test allocation failed");
        Self { ptr, layout }
    }

    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: allocation is `layout.size()` bytes, exclusively owned.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

#[cfg(test)]
impl Drop for AlignedAlloc {
    fn drop(&mut self) {
        // SAFETY: ptr/layout came from `alloc_zeroed` in `new`; freed once.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

#[test]
#[allow(clippy::cast_ptr_alignment)] // AlignedAlloc guarantees 128-byte alignment
fn test_wrap_around_push_pop() {
    // Power-of-2 SPSC ring: can hold (slot_count - 1) items while
    // distinguishing full from empty. The last slot is reserved as a "full" marker.
    // With new(4096), effective capacity is 4095 items.
    let slot_count = 4096usize;
    let slot_bytes = u32::try_from(std::mem::size_of::<A2eSlot>()).unwrap();
    let mut buf = AlignedAlloc::new(512 + 4096 * 64);
    let header = unsafe { &mut *buf.as_mut_slice().as_mut_ptr().cast::<RingHeader>() };
    #[allow(clippy::cast_possible_truncation)]
    {
        header.slot_count = slot_count as u32;
    }
    header.slot_bytes = slot_bytes;

    let slots: &mut [A2eSlot] = unsafe {
        std::slice::from_raw_parts_mut(
            buf.as_mut_slice()[512..].as_mut_ptr().cast::<A2eSlot>(),
            slot_count,
        )
    };

    let mut ring = SpscRing::new_checked(header, slots, slot_count).unwrap();
    assert_eq!(ring.capacity(), 4095);

    for i in 0..4095u64 {
        assert!(
            ring.try_push(A2eSlot {
                tag: 0,
                flags: 0,
                seq: i,
                payload: [i; 6],
            })
            .is_ok(),
            "push slot {i} should succeed"
        );
    }
    // 4096th push should fail (buffer full), distinctly from misconfiguration.
    assert!(matches!(
        ring.try_push(A2eSlot {
            tag: 0,
            flags: 0,
            seq: 4095,
            payload: [42u64; 6],
        }),
        Err(PushError::Full(_))
    ));

    for i in 0..4095u64 {
        let val = ring.try_pop().unwrap();
        assert!(val.is_some(), "pop slot {i} should succeed");
        let v = val.unwrap();
        assert_eq!(v.seq, i, "popped value should match expected");
    }
    // 4096th pop should report empty.
    assert_eq!(ring.try_pop().unwrap(), None);

    // Interleaved wrap: push/pop alternating must keep mask indexing correct.
    for i in 0..8192u64 {
        ring.try_push(A2eSlot {
            tag: 0,
            flags: 0,
            seq: i,
            payload: [0; 6],
        })
        .unwrap();
        assert_eq!(ring.try_pop().unwrap().unwrap().seq, i);
    }
}

#[test]
#[allow(clippy::cast_ptr_alignment)] // AlignedAlloc guarantees 128-byte alignment
fn ring_geometry_clamps_and_checked_rejects() {
    let mut buf = AlignedAlloc::new(512 + 3000 * 64);
    let header = unsafe { &mut *buf.as_mut_slice().as_mut_ptr().cast::<RingHeader>() };
    header.slot_count = 3000;
    header.slot_bytes = u32::try_from(std::mem::size_of::<A2eSlot>()).unwrap();
    let slots: &mut [A2eSlot] = unsafe {
        std::slice::from_raw_parts_mut(
            buf.as_mut_slice()[512..].as_mut_ptr().cast::<A2eSlot>(),
            3000,
        )
    };
    // Checked construction rejects non-power-of-two geometry.
    assert_eq!(
        SpscRing::new_checked(header, slots, 3000).unwrap_err(),
        RingConfigError::NotPowerOfTwo(3000)
    );
    // Lenient construction clamps to the largest pow2 that fits (2048).
    let ring = SpscRing::new(header, slots, 3000);
    assert_eq!(ring.slot_count(), 2048);
    assert_eq!(ring.capacity(), 2047);
}
