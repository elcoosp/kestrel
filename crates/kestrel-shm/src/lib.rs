/// Kestrel SHM - Shared memory and IPC for the kestrel inference engine.
///
/// This crate provides:
/// - `SpscRing`: Generic single-producer, single-consumer ring buffer backed by shared memory
/// - `protocol`: Fixed 128-byte control message structs for UDS communication
/// - `transport`: POSIX shm_open + mmap + UDS handshake transport
/// - `ring.rs` types: `RingHeader`, `A2eSlot`, `E2aSlot`
pub mod ring;
pub mod protocol;
pub mod transport;

// Re-export key types for convenience
pub use ring::{RingHeader, A2eSlot, E2aSlot, SpscRing};

#[test]
fn test_wrap_around_push_pop() {
    // Power-of-2 SPSC ring: can hold (slot_count - 1) items while
    // distinguishing full from empty. The last slot is reserved as a "full" marker.
    // With new(4096), effective capacity is 4095 items.
    let slot_count = 4096;
    let slot_bytes = std::mem::size_of::<A2eSlot>() as u32;
    let total_size = 512 + (slot_count as usize) * (slot_bytes as usize);
    let mut buf = vec![0u8; total_size];
    let header = unsafe { &mut *(buf.as_mut_ptr() as *mut RingHeader) };
    header.slot_count = slot_count as u32;
    header.slot_bytes = slot_bytes;

    let mut slots: &mut [A2eSlot] = unsafe {
        std::slice::from_raw_parts_mut(
            buf[512..].as_ptr() as *mut A2eSlot,
            slot_count as usize,
        )
    };

    let mut ring = SpscRing::new(header, &mut slots, slot_count as usize);

    let mut cursor: u64 = 0;
    for i in 0..4095 {
        assert!(ring.try_push(A2eSlot {
            tag: 0,
            flags: 0,
            seq: i as u64,
            payload: [i as u64; 6],
        }).is_ok(), "push slot {} should succeed", i);
    }
    // 4096th push should fail (buffer full)
    assert!(ring.try_push(A2eSlot {
        tag: 0, flags: 0, seq: 4095, payload: [42u64; 6],
    }).is_err(), "push beyond slot_count should fail");

    cursor = 0;
    for i in 0..4095 {
        let val = ring.try_pop();
        assert!(val.is_some(), "pop slot {} should succeed", i);
        let v = val.unwrap();
        assert_eq!(v.seq, i, "popped value should match expected");
    }
    // 4096th pop should return None (buffer empty)
    let val = ring.try_pop();
    assert!(val.is_none(), "pop beyond available should return None");
}
