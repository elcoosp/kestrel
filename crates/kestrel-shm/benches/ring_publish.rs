//! Row 13–16 exit-gate bench (`docs/ARCHITECTURE.md` §12, Days 13–16):
//! "ring publish p99 <50 µs". Publishes through the real SPSC ring
//! (`SpscRing::try_push` + the head release the §2.2 protocol uses) and
//! reports the push/pop latency percentiles. Run with
//! `cargo test -p kestrel-shm --bench ring_publish` (also runs in CI).

use std::time::Instant;

use kestrel_shm::ring::{RingHeader, SpscRing};

/// One 64-byte A2E slot (the §2.2 ring slot the harness publishes).
#[derive(Clone, Copy, Debug)]
struct Slot {
    seq: u64,
    payload: [u64; 6],
}

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    const ITERS: usize = 20_000;
    const SLOTS: usize = 4096;
    let header = RingHeader {
        magic: 0,
        version: 1,
        slot_count: u32::try_from(SLOTS).unwrap_or(u32::MAX),
        slot_bytes: u32::try_from(size_of::<Slot>()).unwrap_or(u32::MAX),
        kind: 0,
        reserved: [0; 13],
        head: std::sync::atomic::AtomicU64::new(0),
        reserved_h: [0; 15],
        tail: std::sync::atomic::AtomicU64::new(0),
        reserved_t: [0; 15],
        cancel_epoch: std::sync::atomic::AtomicU64::new(0),
        heartbeat: std::sync::atomic::AtomicU64::new(0),
        active_session: std::sync::atomic::AtomicU64::new(0),
        reserved_c: [0; 13],
    };
    let mut slots = vec![
        Slot {
            seq: 0,
            payload: [0; 6],
        };
        SLOTS
    ];
    let mut ring = SpscRing::new(&header, &mut slots, SLOTS);

    let mut pushes = Vec::with_capacity(ITERS);
    let mut pops = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        let slot = Slot {
            seq: i as u64,
            payload: [1; 6],
        };
        // The publish path the daemon runs every iteration (§2.2):
        // write the slot, release the head. The ring never fills — the
        // harness consumes between iterations (the pop below).
        let t0 = Instant::now();
        ring.try_push(slot)
            .expect("ring holds one slot per iteration");
        pushes.push(t0.elapsed().as_nanos());
        let t1 = Instant::now();
        let popped = ring
            .try_pop()
            .expect("pop must not fail")
            .expect("just-pushed slot must pop");
        // The popped slot must carry the sequence + payload the publish
        // wrote (the full 64-byte §2.2 slot roundtrips).
        assert_eq!(popped.seq, i as u64, "slot roundtrip");
        assert_eq!(popped.payload, [1; 6], "payload roundtrip");
        pops.push(t1.elapsed().as_nanos());
    }
    pushes.sort_unstable();
    pops.sort_unstable();
    println!(
        "ring publish: p50 {:.3} µs, p99 {:.3} µs, max {:.3} µs — gate p99 < 50 µs: {}",
        percent(&pushes, 0.50),
        percent(&pushes, 0.99),
        percent(&pushes, 1.0),
        if percent(&pushes, 0.99) < 50.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    println!(
        "ring pop:     p50 {:.3} µs, p99 {:.3} µs, max {:.3} µs",
        percent(&pops, 0.50),
        percent(&pops, 0.99),
        percent(&pops, 1.0)
    );
}
