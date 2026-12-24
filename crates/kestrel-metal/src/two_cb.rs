//! The §6 two-command-buffer iteration lifecycle (§12 Days 9–12
//! "static ICB + argument buffers + two-CB loop").
//!
//! Per iteration the loop submits two command buffers on the same
//! serial queue (§6):
//!
//! - **`CB_A`** (embed + layers 0–1 prologue) is committed immediately —
//!   it never waits on a CPU-side decision (§6.1 "starts without any
//!   CPU involvement").
//! - **`CB_B`** (layers 2..N + head) *begins* with
//!   `encodeWaitForEvent(E, value)` (§6.3), executes the layer-stack
//!   ICB, and signals the completion event `E'` as its last command —
//!   the §2.4 guaranteed publication path (`R6`: the completion event,
//!   not the fast path, is authoritative).
//!
//! The gap thread (§6.2) stages per-iteration state into GPU-visible
//! buffers and then signals `E` through [`EventSignal`]. Dynamic state
//! flows **only** through the argument buffer (§5.1/§6.6 "never by
//! re-encoding"): the ICBs are encoded once at [`TwoCbLoop::new`] and
//! reused for every iteration.
//!
//! Off macOS no Metal device exists; every entry point reports
//! [`MetalError::NoDevice`] and no `TwoCbLoop` is ever constructed
//! (the CPU references in [`crate::cpu_ref`] apply instead).

use crate::device::{GpuBuffer, IndirectCommand, MetalError};

/// One staged `(expert, node, weight)` routing selection (§5.3
/// `route_select_sort` input; node-major, rank order preserved).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct RouteSel {
    /// Selected expert id (`< n_experts`).
    pub expert: u32,
    /// Tree-node ordinal the selection belongs to.
    pub node: u32,
    /// Router weight of the selection.
    pub weight: f32,
}

/// One expert-major group member: `(node, weight)` (the kernel's
/// `route_select_sort` output row entry, node order within a group).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct RouteMember {
    /// Tree-node ordinal.
    pub node: u32,
    /// Router weight of the `(node, expert)` pair.
    pub weight: f32,
}

/// Per-iteration sort geometry, read by the `route_select_sort`
/// kernel. Embedded inside [`IterationFrame`] at byte offset
/// [`SortParams::FRAME_OFFSET`], so one static ICB command binds the
/// argument buffer (offset 4) as its params — the frame changes,
/// the ICB never re-encodes (§5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct SortParams {
    /// Window width `W` (active tree nodes; early-exit predicate).
    pub w: u32,
    /// Routed experts per node (`top_k`).
    pub topk: u32,
    /// Routed expert count (rows `0..n_experts`).
    pub n_experts: u32,
    /// Shared-expert id (always slot `n_experts`, §5.3 "same dispatch,
    /// no extra launch"); `u32::MAX` when the graph has none.
    pub shared: u32,
}

impl SortParams {
    /// Byte offset of `SortParams` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 4;

    /// Decode the geometry from a 64-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 20 bytes (the caller stages
    /// whole 64-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            w: read(Self::FRAME_OFFSET),
            topk: read(Self::FRAME_OFFSET + 4),
            n_experts: read(Self::FRAME_OFFSET + 8),
            shared: read(Self::FRAME_OFFSET + 12),
        }
    }
}

/// The §6.5 per-iteration `Frame{args, logits slot, event value}` —
/// the entire dynamic state of one iteration. 64 B (four 16 B lines).
///
/// The fields up to `sel_count` are also the kernel-visible
/// `SortParams` window (offset 4..20).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct IterationFrame {
    /// Monotonic iteration ordinal (frame ring index, §6.5).
    pub frame_index: u32,
    /// Window width `W` of this iteration.
    pub window_w: u32,
    /// Routed experts per node.
    pub top_k: u32,
    /// Routed expert count.
    pub n_experts: u32,
    /// Shared-expert id (`u32::MAX` = none).
    pub shared_expert: u32,
    /// Total staged selections (`W × top_k`).
    pub sel_count: u32,
    /// The `E`/`E'` event value gating this iteration.
    pub event_value: u64,
    /// Logits slot this iteration's head output lands in (§2.3
    /// `logits` region; slice-2 wiring with the full head graph).
    pub logits_slot: u32,
    /// Reserved for future per-iteration state (zeroed).
    pub reserved: [u8; 28],
}

impl IterationFrame {
    /// Frame for one iteration from the sort geometry.
    ///
    /// The `sel_count as u32` cast is bounded by construction: a
    /// window's selection count is `W × top_k`, both u32 geometry
    /// fields (workspace-cast rationale in Cargo.toml).
    #[must_use]
    pub fn from_params(
        frame_index: u32,
        logits_slot: u32,
        params: &SortParams,
        sel_count: usize,
        event_value: u64,
    ) -> Self {
        Self {
            frame_index,
            window_w: params.w,
            top_k: params.topk,
            n_experts: params.n_experts,
            shared_expert: params.shared,
            sel_count: sel_count as u32,
            event_value,
            logits_slot,
            reserved: [0; 28],
        }
    }

    /// Little-endian 64-byte image (the exact bytes staged into the
    /// argument buffer).
    #[must_use]
    pub fn as_bytes(&self) -> [u8; 64] {
        let mut b = [0u8; 64];
        for (off, v) in [
            (0, self.frame_index),
            (4, self.window_w),
            (8, self.top_k),
            (12, self.n_experts),
            (16, self.shared_expert),
            (20, self.sel_count),
        ] {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[24..32].copy_from_slice(&self.event_value.to_le_bytes());
        b[32..36].copy_from_slice(&self.logits_slot.to_le_bytes());
        b[36..64].copy_from_slice(&self.reserved);
        b
    }

    /// The `E`/`E'` event value of this frame.
    #[must_use]
    pub fn event_value(&self) -> u64 {
        self.event_value
    }
}

/// The gap thread's handle to the gating event `E` (§6.2): after
/// staging per-iteration args/masks, the gap thread calls
/// [`EventSignal::signal`] and `CB_B` — which began with
/// `encodeWaitForEvent(E, value)` — unblocks.
#[derive(Debug)]
pub struct EventSignal {
    #[cfg(target_os = "macos")]
    event: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    #[cfg(not(target_os = "macos"))]
    _unreachable: (),
}

impl EventSignal {
    /// GPU-observable signal of `E` at `value` (one store; §2.6).
    pub fn signal(&self, value: u64) {
        #[cfg(target_os = "macos")]
        self.event.setSignaledValue(value);
        #[cfg(not(target_os = "macos"))]
        unreachable!("no shared event exists without a Metal device (value {value})");
    }

    /// Current `E` value (fast-path epoch read, §2.4).
    #[must_use]
    pub fn value(&self) -> u64 {
        #[cfg(target_os = "macos")]
        return self.event.signaledValue();
        #[cfg(not(target_os = "macos"))]
        unreachable!("no shared event exists without a Metal device");
    }
}

/// The two-CB iteration loop: static ICB variants + argument buffer +
/// `MTLSharedEvent` pair (§6). Created once per daemon (the sole
/// `MTLDevice` owner, §1); the [`EventSignal`] clone may move to the
/// gap thread.
#[cfg(target_os = "macos")]
pub struct TwoCbLoop {
    /// Gating event `E` — CB_B waits on it before executing layers.
    event: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    /// `E` as the protocol `encodeWaitForEvent` takes.
    event_proto: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent>>,
    /// Completion event `E'` — CB_B's last command signals it (§2.4).
    done: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    /// `E'` as the protocol `encodeSignalEvent` takes.
    done_proto: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent>>,
    /// Prologue ICB (embed + L0–1 slot), encoded once (§6.6).
    icb_prologue: objc2::rc::Retained<
        objc2::runtime::ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>,
    >,
    /// Layer-stack ICB (L2..N + head slot), encoded once (§6.6).
    icb_layers: objc2::rc::Retained<
        objc2::runtime::ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>,
    >,
    /// Command counts baked into each ICB.
    prologue_len: usize,
    layers_len: usize,
    /// The §5.1 argument buffer (encoder-declared Frame constants).
    arg_buffer: GpuBuffer,
    /// Encoder over `arg_buffer` (write path for `write_frame`).
    arg_encoder:
        objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLArgumentEncoder>>,
    arg_bytes: usize,
    /// Static params buffers baked into the ICBs (keepalive).
    _params_keepalive: Vec<GpuBuffer>,
    /// The owning runtime's queue (command buffers come from it).
    queue: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLCommandQueue>>,
}

#[cfg(target_os = "macos")]
impl TwoCbLoop {
    /// Encode both ICB variants once (§6.6) and build the event pair +
    /// argument buffer. `prologue` becomes CB_A's ICB, `layers`
    /// CB_B's; every command in `layers` that wants per-iteration
    /// state binds `arg_buf` (its bytes change via [`Self::write_frame`],
    /// the ICB never re-encodes).
    ///
    /// # Errors
    /// [`MetalError::NoDevice`] without a device; pipeline/ICB errors
    /// on encode failure.
    pub fn new(
        rt: &crate::device::MetalRuntime,
        prologue: &[IndirectCommand],
        layers: &[IndirectCommand],
        arg_buf: &GpuBuffer,
    ) -> Result<(Self, EventSignal), MetalError> {
        use objc2::rc::Retained;
        use objc2::runtime::ProtocolObject;
        use objc2_metal::{MTLIndirectCommandBuffer, MTLSharedEvent};

        let device = rt.device();
        let event = device.newSharedEvent().ok_or(MetalError::NoDevice)?;
        let done = device.newSharedEvent().ok_or(MetalError::NoDevice)?;
        let event_proto = unsafe {
            Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLEvent>>(event.clone())
        };
        let done_proto = unsafe {
            Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLEvent>>(done.clone())
        };
        let (icb_prologue, _ka_prologue) = rt.encode_icb(prologue)?;
        let (icb_layers, _ka_layers) = rt.encode_icb(layers)?;
        let (arg_encoder, arg_bytes) = rt.new_frame_argument_encoder()?;
        Ok((
            Self {
                event,
                event_proto,
                done,
                done_proto,
                icb_prologue,
                icb_layers,
                prologue_len: prologue.len(),
                layers_len: layers.len(),
                arg_buffer: arg_buf.clone(),
                arg_encoder,
                arg_bytes,
                _params_keepalive: Vec::new(),
                queue: rt.queue(),
            },
            EventSignal { event },
        ))
    }

    /// Command count of the prologue ICB (CB_A).
    #[must_use]
    pub fn prologue_len(&self) -> usize {
        self.prologue_len
    }

    /// Command count of the layer-stack ICB (CB_B).
    #[must_use]
    pub fn layers_len(&self) -> usize {
        self.layers_len
    }

    /// Argument-buffer capacity in bytes.
    #[must_use]
    pub fn frame_bytes(&self) -> usize {
        self.arg_bytes
    }

    /// The argument buffer (kernels bind it — e.g. at offset
    /// [`SortParams::FRAME_OFFSET`] — inside their static ICB slots).
    #[must_use]
    pub fn arg_buffer(&self) -> &GpuBuffer {
        &self.arg_buffer
    }

    /// The gap thread's signal handle for event `E` (§6.2).
    #[must_use]
    pub fn event_signal(&self) -> EventSignal {
        EventSignal {
            event: self.event.clone(),
        }
    }

    /// Write one iteration's Frame into the argument buffer (§6.5).
    /// This is the ONLY per-iteration CPU-visible state change — the
    /// ICBs are static.
    ///
    /// # Errors
    /// [`MetalError::Dispatch`] when the frame exceeds the encoded
    /// argument-buffer length.
    pub fn write_frame(&self, frame: &IterationFrame) -> Result<(), MetalError> {
        use objc2_metal::MTLArgumentEncoder;
        if self.arg_bytes < 64 {
            return Err(MetalError::Dispatch(format!(
                "argument buffer holds {} B, frame needs 64 B",
                self.arg_bytes
            )));
        }
        // SAFETY: setArgumentBuffer aims the encoder at our shared
        // buffer (offset 0); constantDataAtIndex is valid only after
        // it and stays within `arg_bytes` (checked above).
        unsafe {
            self.arg_encoder
                .setArgumentBuffer_offset(&self.arg_buffer, 0);
        }
        let bytes = frame.as_bytes();
        // SAFETY: constantDataAtIndex(0) is the first constant's region
        // inside the argument buffer; the frame (64 B) fits (checked).
        let dst = unsafe { self.arg_encoder.constantDataAtIndex(0) };
        // SAFETY: dst is writable for arg_bytes and does not overlap
        // the stack-local `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast::<u8>().as_mut_ptr(), 64);
        }
        Ok(())
    }

    /// Submit one iteration (§6): CB_A commits immediately (§6.1);
    /// CB_B begins with `encodeWaitForEvent(E, value)` (§6.3), executes
    /// the layer ICB, then `encodeSignalEvent(E', value)` as its last
    /// command (§2.4 guaranteed publication). Both on the same serial
    /// queue.
    ///
    /// # Errors
    /// [`MetalError`] on queue/encoder failure.
    pub fn submit_iteration(&self, value: u64) -> Result<(), MetalError> {
        use objc2_foundation::NSRange;
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};

        // CB_A(i+1): embed + L0–1 — no event wait (§6.1).
        let cb_a = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
        {
            // SAFETY: the ICB was encoded from validated commands at
            // construction and stays alive for the loop's lifetime.
            let enc = cb_a
                .computeCommandEncoder()
                .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
            unsafe {
                enc.executeCommandsInBuffer_withRange(
                    &self.icb_prologue,
                    NSRange::new(0, self.prologue_len),
                );
            }
            enc.endEncoding();
        }
        cb_a.commit();

        // CB_B(i): wait E(value) → layers ICB → signal E'(value) (§6.3).
        let cb_b = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
        cb_b.encodeWaitForEvent_value(&self.event_proto, value);
        {
            // SAFETY: as above for the layer-stack ICB.
            let enc = cb_b
                .computeCommandEncoder()
                .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
            unsafe {
                enc.executeCommandsInBuffer_withRange(
                    &self.icb_layers,
                    NSRange::new(0, self.layers_len),
                );
            }
            enc.endEncoding();
        }
        cb_b.encodeSignalEvent_value(&self.done_proto, value);
        cb_b.commit();
        Ok(())
    }

    /// Host-side wait for iteration `value` on the completion event
    /// `E'` (§2.4 guaranteed path). Returns `false` on timeout — the
    /// §2.6 wedged-daemon contract: the harness restores from the last
    /// checkpoint instead of spinning forever.
    #[must_use]
    pub fn wait_iteration(&self, value: u64, timeout_ms: u64) -> bool {
        use objc2_metal::MTLSharedEvent as _;
        self.done
            .waitUntilSignaledValue_timeoutMS(value, timeout_ms)
    }

    /// Current completion-event value (poll form of [`Self::wait_iteration`]).
    #[must_use]
    pub fn completed_value(&self) -> u64 {
        self.done.signaledValue()
    }
}

/// Off-macOS placeholder: no Metal device exists, [`TwoCbLoop::new`]
/// always fails and no instance is ever constructed.
#[cfg(not(target_os = "macos"))]
pub struct TwoCbLoop {
    _unconstructable: std::convert::Infallible,
}

#[cfg(not(target_os = "macos"))]
impl TwoCbLoop {
    /// # Errors
    /// Always [`MetalError::NoDevice`] off macOS.
    pub fn new(
        _rt: &crate::device::MetalRuntime,
        _prologue: &[IndirectCommand],
        _layers: &[IndirectCommand],
        _arg_buf: &GpuBuffer,
    ) -> Result<(Self, EventSignal), MetalError> {
        Err(MetalError::NoDevice)
    }

    /// # Errors
    /// Always [`MetalError::NoDevice`] off macOS (no instance exists).
    pub fn write_frame(&self, _frame: &IterationFrame) -> Result<(), MetalError> {
        Err(MetalError::NoDevice)
    }

    /// # Errors
    /// Always [`MetalError::NoDevice`] off macOS (no instance exists).
    pub fn submit_iteration(&self, _value: u64) -> Result<(), MetalError> {
        Err(MetalError::NoDevice)
    }

    /// Off-macOS placeholder (no instance exists).
    #[must_use]
    pub fn prologue_len(&self) -> usize {
        0
    }

    /// Off-macOS placeholder (no instance exists).
    #[must_use]
    pub fn layers_len(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_round_trips_through_argument_buffer_image() {
        let p = SortParams {
            w: 3,
            topk: 8,
            n_experts: 256,
            shared: 256,
        };
        let f = IterationFrame::from_params(11, 2, &p, 24, 0x12_34_56_78_9a_bc_de_f0);
        let bytes = f.as_bytes();
        assert_eq!(bytes.len(), 64);
        let back = SortParams::from_frame(&bytes);
        assert_eq!(back, p);
        assert_eq!(f.event_value(), 0x12_34_56_78_9a_bc_de_f0);
        // Line isolation: the Frame's u64 sits on its own 8-byte field
        // at offset 24 (the §2.2 line-isolated header pattern).
        assert_eq!(
            u64::from_le_bytes(bytes[24..32].try_into().expect("frame")),
            f.event_value
        );
    }
}
