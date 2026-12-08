use std::sync::atomic::Ordering;

#[derive(Debug)]
pub struct SpscRing<'a, T: Copy> {
    header: &'a RingHeader,
    slots: &'a mut [T],
    slot_count: u64,
}

#[repr(C, align(128))]
#[derive(Debug)]
pub struct RingHeader {
    pub magic: u64,
    pub version: u32,
    pub slot_bytes: u32,
    pub slot_count: u32,
    pub kind: u32,
    pub _rsv: [u64; 13],
    pub head: std::sync::atomic::AtomicU64,
    pub _pad_h: [u64; 15],
    pub tail: std::sync::atomic::AtomicU64,
    pub _pad_t: [u64; 15],
    pub cancel_epoch: std::sync::atomic::AtomicU64,
    pub heartbeat: std::sync::atomic::AtomicU64,
    pub active_session: std::sync::atomic::AtomicU64,
    pub _pad_c: [u64; 13],
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
pub struct A2eSlot {
    pub tag: u32,
    pub flags: u32,
    pub seq: u64,
    pub payload: [u64; 6],
}

#[repr(C, align(64))]
#[derive(Copy, Clone)]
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
    pub _rsv: [u8; 6],
}

impl<'a, T: Copy> SpscRing<'a, T> {
    pub fn new(header: &'a RingHeader, slots: &'a mut [T], slot_count: usize) -> Self {
        let sc = slot_count.next_power_of_two();
        SpscRing { header, slots, slot_count: sc as u64 }
    }

    pub fn try_push(&mut self, item: T) -> Result<(), T> {
        let tail = self.header.tail.load(Ordering::Relaxed);
        let head = self.header.head.load(Ordering::Acquire);
        let available = head.wrapping_sub(tail);
        // Capacity = slot_count - 1 (one slot reserved to distinguish full from empty)
        if available >= self.slot_count.saturating_sub(1) {
            return Err(item);
        }
        let idx = (head % self.slot_count) as usize;
        if idx >= self.slots.len() {
            return Err(item);
        }
        self.slots[idx] = item;
        self.header.head.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    pub fn try_pop(&mut self) -> Option<T> {
        let tail = self.header.tail.load(Ordering::Relaxed);
        let head = self.header.head.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = (tail % self.slot_count) as usize;
        if idx >= self.slots.len() {
            return None;
        }
        let item = self.slots[idx];
        self.header.tail.store(tail.wrapping_add(1), Ordering::Release);
        Some(item)
    }
}
