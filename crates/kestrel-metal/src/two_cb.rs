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
//! reused for every iteration. `CB_A`'s command list starts with the
//! §5.7 `embed` dispatch (params window at Frame offset 36,
//! [`EmbedParams::FRAME_OFFSET`]); a command with
//! [`IndirectCommand::barrier_before`] starts a new ICB segment that
//! the command encoder orders after its predecessor (§5.1 barrier, R5
//! fallback — objc2-metal binds only the concurrent in-ICB dispatch).
//!
//! Off macOS no Metal device exists; every entry point reports
//! [`MetalError::NoDevice`] and no `TwoCbLoop` is ever constructed
//! (the CPU references in [`crate::cpu_ref`] apply instead).

use crate::device::{GpuBuffer, IndirectCommand, MetalError};

#[cfg(target_os = "macos")]
use objc2::runtime::ProtocolObject;
#[cfg(target_os = "macos")]
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLDevice, MTLIndirectCommandBuffer, MTLSharedEvent,
};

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

/// Per-iteration embed dispatch geometry (§6 `CB_A` "embed + layers 0–1";
/// §5.7 "embed (tree nodes)"), read by the `embed` kernel. Embedded
/// inside [`IterationFrame`] at byte offset [`EmbedParams::FRAME_OFFSET`]
/// (the previously-reserved tail), so one static ICB `embed` command
/// binds the argument buffer at that offset — the frame changes, the
/// ICB never re-encodes (§5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct EmbedParams {
    /// Active tree nodes (`W`; the staged `tokens` buffer holds one id
    /// per node, §6 "consumes the next window's tokens from a GPU
    /// buffer").
    pub n_nodes: u32,
    /// Embedding-table row count (bounds predicate).
    pub vocab: u32,
    /// Embedding width `d_model`.
    pub d_model: u32,
}

impl EmbedParams {
    /// Byte offset of `EmbedParams` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 36;

    /// Decode the geometry from a 64-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 48 bytes (the caller stages
    /// whole 64-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            n_nodes: read(Self::FRAME_OFFSET),
            vocab: read(Self::FRAME_OFFSET + 4),
            d_model: read(Self::FRAME_OFFSET + 8),
        }
    }
}

/// Per-iteration QSA geometry (§5.5 decode blocks), read by the three
/// dynamic §5.5 kernels (`qkv_rope_append`, `qsa_block_select` /
/// `qsa_select_pages`, `flash_decode_sparse`). Embedded inside
/// [`IterationFrame`] at byte offset [`QsaParams::FRAME_OFFSET`] (the
/// previously-reserved tail 48..56), so one static ICB command binds
/// the argument buffer at that offset — the frame changes, the ICB
/// never re-encodes (§5.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct QsaParams {
    /// The decode window's rope position (the committed token's
    /// absolute position; the forward's `window_start`).
    pub pos: u32,
    /// Committed KV slots the QSA blocks attend over and append to
    /// (the self slot index; the forward's `kv_len` at staging time).
    pub kv_len: u32,
}

impl QsaParams {
    /// Byte offset of `QsaParams` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 48;

    /// Decode the geometry from a 64-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 56 bytes (the caller stages
    /// whole 64-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            pos: read(Self::FRAME_OFFSET),
            kv_len: read(Self::FRAME_OFFSET + 4),
        }
    }
}

/// Per-iteration n-gram window (§7.2, Days 17–20 slice 1) — the history
/// geometry the `ngram_insert`/`ngram_draft` kernels read. Embedded
/// inside [`IterationFrame`] at byte offset [`NgramWindow::FRAME_OFFSET`]
/// (the previously-reserved tail 56..64), so one static ICB command
/// binds the argument buffer at that offset — the frame changes, the
/// ICB never re-encodes (§5.1). `pos` is the last committed token's
/// history index and `hist_len` the committed history length
/// (`pos + 1`); the bulk prefill kernel reuses the fields as the span
/// bounds `[pos, hist_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct NgramWindow {
    /// The last committed token's history index (bulk insert: the span
    /// start).
    pub pos: u32,
    /// Committed history length (bulk insert: the span end).
    pub hist_len: u32,
}

impl NgramWindow {
    /// Byte offset of `NgramWindow` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 56;

    /// Decode the geometry from a 64-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 64 bytes (the caller stages
    /// whole 64-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            pos: read(Self::FRAME_OFFSET),
            hist_len: read(Self::FRAME_OFFSET + 4),
        }
    }
}

/// Per-iteration MTP window (§7.2 source-2 tail, the row's device
/// half) — the chain depth the static `CB_B` tail's per-pass kernels
/// predicate on. Embedded inside [`IterationFrame`] at byte offset
/// [`MtpWindow::FRAME_OFFSET`] (the Frame's fifth 16 B line), so one
/// static ICB command binds the argument buffer at that offset — the
/// frame changes, the ICB never re-encodes (§5.1). `depth` is the §7.4
/// pick's `d_mtp` (the bootstrap measurement chain drafts at the
/// governor's cap); a pass whose baked ordinal ≥ `depth` early-exits
/// (§5.1 "maximum-size grids with early-exit predication ... never by
/// re-encoding").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct MtpWindow {
    /// Draft passes the tail runs this iteration (0 disarms the tail).
    pub depth: u32,
}

impl MtpWindow {
    /// Byte offset of `MtpWindow` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 64;

    /// Decode the geometry from a 96-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 68 bytes (the caller stages
    /// whole 96-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            depth: read(Self::FRAME_OFFSET),
        }
    }
}

/// The §9 head window (Days 21–23, the row's masked head + fused
/// sampler): whether the decode head's row set is grammar-masked this
/// iteration. 1 arms the §5.6 `lm_head_masked` dispatch (the bitmask
/// row the daemon stages into the head's mask buffer gates every weight
/// row read — kilobytes instead of the full head's ≈190 MB) and
/// predicates the full head off; 0 runs the full `lm_head_full`
/// distribution (free-text spans) and disarms the masked dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadWindow {
    /// 1 = the grammar mask row gates the head; 0 = full head.
    pub mask_armed: u32,
}

impl HeadWindow {
    /// Byte offset of `HeadWindow` inside [`IterationFrame::as_bytes`].
    pub const FRAME_OFFSET: usize = 80;

    /// Decode the window from a 96-byte frame buffer.
    ///
    /// # Panics
    /// Panics if `frame` is shorter than 84 bytes (the caller stages
    /// whole 96-byte frames, like slice indexing).
    #[must_use]
    pub fn from_frame(frame: &[u8]) -> Self {
        let read = |off: usize| -> u32 {
            u32::from_le_bytes(frame[off..off + 4].try_into().expect("frame slice"))
        };
        Self {
            mask_armed: read(Self::FRAME_OFFSET),
        }
    }
}

/// The §6.5 per-iteration `Frame{args, logits slot, event value}` —
/// the entire dynamic state of one iteration. 96 B (six 16 B lines).
///
/// The fields up to `sel_count` are also the kernel-visible
/// `SortParams` window (offset 4..20); the tail 36..48 is the embed
/// window ([`EmbedParams`]), 48..56 the QSA window ([`QsaParams`]),
/// 56..64 the n-gram window ([`NgramWindow`], §7.2), 64..80 the MTP
/// window ([`MtpWindow`], §7.2 source-2 tail) and 80..96 the head
/// window ([`HeadWindow`], §9 masked head).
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
    /// `logits` region). The decode-stack slice's head writes the
    /// graph's logits buffer; the multi-slot §2.3 region ring wiring
    /// lands with the tree-window slice.
    pub logits_slot: u32,
    /// Embed window (offset 36..48): active tree nodes and the
    /// embedding-table geometry the `embed` dispatch reads.
    pub node_count: u32,
    /// Embed window: embedding-table rows (vocab).
    pub embed_vocab: u32,
    /// Embed window: embedding width `d_model`.
    pub embed_d_model: u32,
    /// QSA window (offset 48..56): rope position + committed KV length
    /// ([`QsaParams`]; zero unless the geometry dispatches QSA blocks).
    pub qsa_pos: u32,
    /// QSA window: committed KV slots (the self slot index).
    pub qsa_kv_len: u32,
    /// N-gram window (offset 56..64): the last committed token's
    /// history index and the committed history length
    /// ([`NgramWindow`]; zero while the session has no n-gram window to
    /// stage — before the first commit).
    pub ngram_pos: u32,
    /// N-gram window: committed history length (`ngram_pos + 1`).
    pub ngram_hist_len: u32,
    /// MTP window (offset 64..68): the §7.2 source-2 chain's draft
    /// depth the static `CB_B` tail predicates on ([`MtpWindow`]; zero
    /// disarms the tail — no §7.4 pick depth this iteration, or the
    /// dispatch stage ran before the seed's tree was planned).
    pub mtp_depth: u32,
    /// Head window (offset 80..84): whether the §9 grammar mask row
    /// gates the decode head this iteration ([`HeadWindow`]; 0 runs the
    /// full `lm_head_full` distribution and disarms the masked head).
    pub mask_armed: u32,
}

impl IterationFrame {
    /// Frame for one iteration from the sort and embed geometry.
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
        embed: &EmbedParams,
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
            node_count: embed.n_nodes,
            embed_vocab: embed.vocab,
            embed_d_model: embed.d_model,
            qsa_pos: 0,
            qsa_kv_len: 0,
            ngram_pos: 0,
            ngram_hist_len: 0,
            mtp_depth: 0,
            mask_armed: 0,
        }
    }

    /// Set the QSA window (§5.5): the decode window's rope position and
    /// committed KV length. Values beyond `u32::MAX` clamp (positions
    /// fit u32 by config contract; the kernels early-exit instead).
    pub fn set_qsa_window(&mut self, pos: u64, kv_len: u64) {
        self.qsa_pos = u32::try_from(pos).unwrap_or(u32::MAX);
        self.qsa_kv_len = u32::try_from(kv_len).unwrap_or(u32::MAX);
    }

    /// Set the n-gram window (§7.2): the last committed token's history
    /// index and the committed history length. Values beyond `u32::MAX`
    /// clamp (history positions fit u32 by the §3 context cap).
    pub fn set_ngram_window(&mut self, pos: u64, hist_len: u64) {
        self.ngram_pos = u32::try_from(pos).unwrap_or(u32::MAX);
        self.ngram_hist_len = u32::try_from(hist_len).unwrap_or(u32::MAX);
    }

    /// Set the MTP window (§7.2 source-2 tail): the chain depth the
    /// static tail's per-pass kernels predicate on. Values beyond
    /// `u32::MAX` clamp (the depth is a picked `d_mtp`, far under it).
    pub fn set_mtp_window(&mut self, depth: u64) {
        self.mtp_depth = u32::try_from(depth).unwrap_or(u32::MAX);
    }

    /// Set the head window (§9 masked head): whether the grammar mask
    /// row gates the decode head's row set this iteration (1 arms the
    /// `lm_head_masked` dispatch; 0 runs the full head).
    pub fn set_head_window(&mut self, mask_armed: bool) {
        self.mask_armed = u32::from(mask_armed);
    }

    /// Little-endian 96-byte image (the exact bytes staged into the
    /// argument buffer).
    #[must_use]
    pub fn as_bytes(&self) -> [u8; 96] {
        let mut b = [0u8; 96];
        for (off, v) in [
            (0, self.frame_index),
            (4, self.window_w),
            (8, self.top_k),
            (12, self.n_experts),
            (16, self.shared_expert),
            (20, self.sel_count),
            (36, self.node_count),
            (40, self.embed_vocab),
            (44, self.embed_d_model),
            (48, self.qsa_pos),
            (52, self.qsa_kv_len),
            (56, self.ngram_pos),
            (60, self.ngram_hist_len),
            (64, self.mtp_depth),
            (80, self.mask_armed),
        ] {
            b[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        b[24..32].copy_from_slice(&self.event_value.to_le_bytes());
        b[32..36].copy_from_slice(&self.logits_slot.to_le_bytes());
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
    /// Gating event `E` — `CB_B` waits on it before executing layers.
    event: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    /// `E` as the protocol `encodeWaitForEvent` takes.
    event_proto: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent>>,
    /// Completion event `E'` — `CB_B`'s last command signals it (§2.4).
    done: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLSharedEvent>>,
    /// `E'` as the protocol `encodeSignalEvent` takes.
    done_proto: objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLEvent>>,
    /// Prologue ICBs (embed + L0–1 slot), encoded once (§6.6). The
    /// command list is segmented at [`IndirectCommand::barrier_before`]
    /// boundaries (§5.1 "dependent dispatches use barriers"): objc2-metal
    /// 0.3.2 binds only the *concurrent* in-ICB dispatch (which ignores
    /// ICB barriers), so a dependent command starts a new ICB segment and
    /// the compute command encoder orders the segments — the plan's R5
    /// fallback ("per-layer barrier flags") until the serial
    /// `dispatchThreadgroups` ICB command is bound.
    prologue_icbs: Vec<objc2::rc::Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>>,
    /// Layer-stack ICB segments (L2..N + head slot), encoded once (§6.6).
    layers_icbs: Vec<objc2::rc::Retained<ProtocolObject<dyn MTLIndirectCommandBuffer>>>,
    /// Command counts of each prologue segment (parallel to
    /// `prologue_icbs`).
    prologue_lens: Vec<usize>,
    /// Command counts of each layer segment (parallel to `layers_icbs`).
    layers_lens: Vec<usize>,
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
    /// Encode the ICB variants once (§6.6) and build the event pair +
    /// argument buffer. `prologue` becomes `CB_A`'s command list, `layers`
    /// `CB_B`'s; every command in `layers` that wants per-iteration state
    /// binds `arg_buf` (its bytes change via [`Self::write_frame`], the
    /// ICB never re-encodes). Command lists with
    /// [`IndirectCommand::barrier_before`] commands are split into ICB
    /// segments that the command encoders execute in order (§5.1, R5).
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

        let device = rt.device();
        let event = device.newSharedEvent().ok_or(MetalError::NoDevice)?;
        let done = device.newSharedEvent().ok_or(MetalError::NoDevice)?;
        let event_proto = unsafe {
            Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLEvent>>(event.clone())
        };
        let done_proto = unsafe {
            Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLEvent>>(done.clone())
        };
        let (prologue_icbs, prologue_lens, prologue_ka) = rt.encode_icb_segments(prologue)?;
        let (layers_icbs, layers_lens, layers_ka) = rt.encode_icb_segments(layers)?;
        let (arg_encoder, arg_bytes) = rt.new_frame_argument_encoder()?;
        Ok((
            Self {
                event: event.clone(),
                event_proto,
                done,
                done_proto,
                prologue_icbs,
                layers_icbs,
                prologue_lens,
                layers_lens,
                arg_buffer: arg_buf.clone(),
                arg_encoder,
                arg_bytes,
                _params_keepalive: [prologue_ka, layers_ka].concat(),
                queue: rt.queue(),
            },
            EventSignal { event },
        ))
    }

    /// Total command count of the prologue ICBs (`CB_A`).
    #[must_use]
    pub fn prologue_len(&self) -> usize {
        self.prologue_lens.iter().sum()
    }

    /// Total command count of the layer-stack ICBs (`CB_B`).
    #[must_use]
    pub fn layers_len(&self) -> usize {
        self.layers_lens.iter().sum()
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
    /// The 96-byte frame image lands at argument 0's data (buffer
    /// offset 0) and covers the sort window (4..20), the embed window
    /// (36..48), the QSA window (48..56), the n-gram window (56..64),
    /// the MTP window (64..68) and the head window (80..84). The bound
    /// is the argument buffer's real allocation — the encoder's
    /// `encodedLength` only covers declared arguments, not the reserved
    /// tail the kernels read through their own bindings.
    ///
    /// # Errors
    /// [`MetalError::Dispatch`] when the frame exceeds the argument
    /// buffer allocation.
    pub fn write_frame(&self, frame: &IterationFrame) -> Result<(), MetalError> {
        use objc2_metal::MTLArgumentEncoder;
        let buf_len = self.arg_buffer.length();
        if buf_len < 96 {
            return Err(MetalError::Dispatch(format!(
                "argument buffer holds {buf_len} B, frame needs 96 B"
            )));
        }
        // SAFETY: setArgumentBuffer aims the encoder at our shared
        // buffer (offset 0); constantDataAtIndex is valid only after
        // it and stays within the buffer (checked above).
        unsafe {
            self.arg_encoder
                .setArgumentBuffer_offset(Some(&*self.arg_buffer), 0);
        }
        let bytes = frame.as_bytes();
        // SAFETY: constantDataAtIndex(0) is the first constant's region
        // inside the argument buffer; the frame (96 B) fits (checked).
        let dst = unsafe { self.arg_encoder.constantDataAtIndex(0) };
        // SAFETY: dst is writable for 96 B and does not overlap the
        // stack-local `bytes`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast::<u8>().as_ptr(), 96);
        }
        Ok(())
    }

    /// Submit one iteration (§6): `CB_A` commits immediately (§6.1);
    /// `CB_B` begins with `encodeWaitForEvent(E, value)` (§6.3), executes
    /// the layer ICBs, then `encodeSignalEvent(E', value)` as its last
    /// command (§2.4 guaranteed publication). Both on the same serial
    /// queue. Within one command buffer the ICB segments execute in
    /// order — the segment boundary is the §5.1 barrier (R5 fallback).
    ///
    /// # Errors
    /// [`MetalError`] on queue/encoder failure.
    pub fn submit_iteration(&self, value: u64) -> Result<(), MetalError> {
        use objc2_foundation::NSRange;
        use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};

        // CB_A(i+1): embed, then the dependent prologue commands — no
        // event wait (§6.1). The embed ICB completes before the next
        // segment is executed (encoder ordering; §5.1 barrier).
        let cb_a = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
        for (icb, len) in self.prologue_icbs.iter().zip(&self.prologue_lens) {
            {
                // SAFETY: the ICB was encoded from validated commands
                // at construction and stays alive for the loop's
                // lifetime.
                let enc = cb_a
                    .computeCommandEncoder()
                    .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
                unsafe {
                    enc.executeCommandsInBuffer_withRange(icb, NSRange::new(0, *len));
                }
                enc.endEncoding();
            }
        }
        cb_a.commit();

        // CB_B(i): wait E(value) → layers ICBs → signal E'(value) (§6.3).
        let cb_b = self
            .queue
            .commandBuffer()
            .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
        cb_b.encodeWaitForEvent_value(&self.event_proto, value);
        for (icb, len) in self.layers_icbs.iter().zip(&self.layers_lens) {
            {
                // SAFETY: as above for the layer-stack ICB segment.
                let enc = cb_b
                    .computeCommandEncoder()
                    .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
                unsafe {
                    enc.executeCommandsInBuffer_withRange(icb, NSRange::new(0, *len));
                }
                enc.endEncoding();
            }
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
        let embed = EmbedParams {
            n_nodes: 1,
            vocab: 512,
            d_model: 64,
        };
        let f = IterationFrame::from_params(11, 2, &p, 24, 0x12_34_56_78_9a_bc_de_f0, &embed);
        let bytes = f.as_bytes();
        // 96 B: the four §6.5 Frame lines plus the MTP window's line
        // (§7.2 source-2 tail — the depth predicate reads it per
        // iteration) and the head window's line (§9 masked head — the
        // arm predicate reads it per iteration).
        assert_eq!(bytes.len(), 96);
        let back = SortParams::from_frame(&bytes);
        assert_eq!(back, p);
        let embed_back = EmbedParams::from_frame(&bytes);
        assert_eq!(embed_back, embed);
        assert_eq!(f.event_value(), 0x12_34_56_78_9a_bc_de_f0);
        // QSA window: zeroed by from_params, set per hybrid iteration,
        // and read back at its own offset without touching the others.
        assert_eq!(
            QsaParams::from_frame(&bytes),
            QsaParams { pos: 0, kv_len: 0 }
        );
        // N-gram window: the same contract at the Frame's tail (§7.2).
        assert_eq!(
            NgramWindow::from_frame(&bytes),
            NgramWindow {
                pos: 0,
                hist_len: 0
            }
        );
        // MTP window: the same contract on the Frame's fifth line (§7.2
        // source-2 tail depth — zero until the decision stages it).
        assert_eq!(MtpWindow::from_frame(&bytes).depth, 0);
        let mut hybrid = f;
        hybrid.set_qsa_window(70, 70);
        hybrid.set_ngram_window(41, 42);
        hybrid.set_mtp_window(2);
        let hb = hybrid.as_bytes();
        assert_eq!(
            QsaParams::from_frame(&hb),
            QsaParams {
                pos: 70,
                kv_len: 70
            }
        );
        assert_eq!(
            NgramWindow::from_frame(&hb),
            NgramWindow {
                pos: 41,
                hist_len: 42
            }
        );
        assert_eq!(MtpWindow::from_frame(&hb).depth, 2);
        assert_eq!(HeadWindow::from_frame(&hb).mask_armed, 0);
        assert_eq!(SortParams::from_frame(&hb), p);
        assert_eq!(EmbedParams::from_frame(&hb), embed);
        // Line isolation: the Frame's u64 sits on its own 8-byte field
        // at offset 24 (the §2.2 line-isolated header pattern).
        assert_eq!(
            u64::from_le_bytes(bytes[24..32].try_into().expect("frame")),
            f.event_value
        );
    }
}
