//! Real Metal runtime (§5): system-default device, command queue,
//! embedded shader library (`kernels.metal` compiled at startup),
//! compute pipelines, shared buffers, residency sets, and indirect
//! command buffers. On non-macOS hosts every entry point reports
//! [`MetalError::NoDevice`] and the CPU references in `cpu_ref` apply.

/// Embedded Metal shader source (all §5 kernels).
pub const KERNELS_METAL: &str = include_str!("kernels.metal");

/// Errors from the Metal runtime.
#[derive(Debug)]
pub enum MetalError {
    NoDevice,
    Compile(String),
    Pipeline(String),
    Dispatch(String),
}

impl core::fmt::Display for MetalError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            MetalError::NoDevice => write!(f, "no Metal device available"),
            MetalError::Compile(m) => write!(f, "shader compile failed: {m}"),
            MetalError::Pipeline(m) => write!(f, "pipeline creation failed: {m}"),
            MetalError::Dispatch(m) => write!(f, "dispatch failed: {m}"),
        }
    }
}

impl std::error::Error for MetalError {}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::{IndirectCommand, MetalError};

    /// Placeholder buffer type off-macOS (no GPU buffers exist there).
    pub type GpuBuffer = Vec<u8>;

    pub struct MetalRuntime;

    impl MetalRuntime {
        /// # Errors
        /// Always [`MetalError::NoDevice`] off macOS.
        pub fn new() -> Result<Self, MetalError> {
            Err(MetalError::NoDevice)
        }

        /// # Errors
        /// Always [`MetalError::NoDevice`] off macOS.
        pub fn execute_indirect(&self, _commands: &[IndirectCommand]) -> Result<(), MetalError> {
            Err(MetalError::NoDevice)
        }

        /// # Errors
        /// Always [`MetalError::NoDevice`] off macOS.
        pub fn new_frame_argument_buffer(&self) -> Result<(GpuBuffer, usize), MetalError> {
            Err(MetalError::NoDevice)
        }
    }

    impl Default for MetalRuntime {
        fn default() -> Self {
            Self
        }
    }
}

#[cfg(target_os = "macos")]
mod imp {
    use super::{IndirectCommand, KERNELS_METAL, MetalError};
    // Defined at file scope (below); the no-copy section loader and the
    // Q4m4 GPU-weights wrapper live in these impls.
    use super::{Q4m4GpuWeights, SectionMapping};
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
        MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
        MTLIndirectComputeCommand, MTLLibrary, MTLResidencySet, MTLResource, MTLSize,
    };
    use std::collections::HashMap;

    pub type GpuBuffer = Retained<ProtocolObject<dyn MTLBuffer>>;
    pub type GpuResidencySet = Retained<ProtocolObject<dyn MTLResidencySet>>;

    fn ns_error_string(e: &Retained<objc2_foundation::NSError>) -> String {
        format!("{e}")
    }

    /// One encoded §5.1 static indirect command buffer.
    pub type Icb = Retained<ProtocolObject<dyn objc2_metal::MTLIndirectCommandBuffer>>;

    /// Encoded ICB segments: one `Icb` per §5.1 barrier split, each
    /// segment's command count, and the params buffers its slots
    /// reference (the caller keeps them alive with the ICBs).
    pub type IcbSegments = (Vec<Icb>, Vec<usize>, Vec<GpuBuffer>);

    pub struct MetalRuntime {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
        library: Retained<ProtocolObject<dyn MTLLibrary>>,
        pipelines: std::sync::Mutex<
            HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
        >,
    }

    impl MetalRuntime {
        /// System-default device + queue + compiled embedded library.
        ///
        /// # Errors
        /// [`MetalError::NoDevice`] when no device exists,
        /// [`MetalError::Compile`] when the embedded shaders fail.
        pub fn new() -> Result<Self, MetalError> {
            let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
            let queue = device.newCommandQueue().ok_or(MetalError::NoDevice)?;
            let source = NSString::from_str(KERNELS_METAL);
            let library = device
                .newLibraryWithSource_options_error(&source, None)
                .map_err(|e| MetalError::Compile(ns_error_string(&e)))?;
            Ok(Self {
                device,
                queue,
                library,
                pipelines: std::sync::Mutex::new(HashMap::new()),
            })
        }

        fn pipeline(
            &self,
            kernel: &str,
        ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, MetalError> {
            if let Some(p) = self.pipelines.lock().unwrap().get(kernel) {
                return Ok(p.clone());
            }
            let name = NSString::from_str(kernel);
            let function = self
                .library
                .newFunctionWithName(&name)
                .ok_or_else(|| MetalError::Pipeline(format!("kernel {kernel} not found")))?;
            let state = self
                .device
                .newComputePipelineStateWithFunction_error(&function)
                .map_err(|e| MetalError::Pipeline(ns_error_string(&e)))?;
            self.pipelines
                .lock()
                .unwrap()
                .insert(kernel.to_string(), state.clone());
            Ok(state)
        }

        /// Shared-storage buffer initialized from `bytes`.
        ///
        /// # Panics
        /// The fixed one-byte fallback pointer is never null, so its
        /// `NonNull` unwrap cannot fire.
        ///
        /// # Errors
        /// [`MetalError::Dispatch`] on allocation failure.
        pub fn buffer_from_bytes(&self, bytes: &[u8]) -> Result<GpuBuffer, MetalError> {
            let (ptr, len) = if bytes.is_empty() {
                (
                    std::ptr::NonNull::new(c"".as_ptr().cast::<std::ffi::c_void>().cast_mut())
                        .unwrap(),
                    1usize,
                )
            } else {
                (
                    std::ptr::NonNull::new(bytes.as_ptr().cast::<std::ffi::c_void>().cast_mut())
                        .unwrap(),
                    bytes.len(),
                )
            };
            let buf = unsafe {
                self.device.newBufferWithBytes_length_options(
                    ptr,
                    len,
                    objc2_metal::MTLResourceOptions::StorageModeShared,
                )
            };
            buf.ok_or_else(|| MetalError::Dispatch("buffer allocation failed".to_string()))
        }

        /// Zeroed shared-storage buffer of `len` bytes.
        ///
        /// # Errors
        /// [`MetalError::Dispatch`] on allocation failure.
        pub fn buffer_zeroed(&self, len: usize) -> Result<GpuBuffer, MetalError> {
            self.device
                .newBufferWithLength_options(
                    len.max(1),
                    objc2_metal::MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| MetalError::Dispatch("buffer allocation failed".to_string()))
        }

        /// Copy `n` f32s out of a buffer.
        #[must_use]
        pub fn read_f32s(&self, buf: &GpuBuffer, n: usize) -> Vec<f32> {
            let mut out = vec![0.0f32; n];
            let src = buf.contents().as_ptr().cast::<f32>();
            // SAFETY: buffer holds at least n f32s by caller contract.
            unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), n) };
            out
        }

        /// Dispatch `kernel` over `threads` threads (32-thread groups).
        /// `params` bytes become the buffer at index `buffers.len()`.
        ///
        /// # Errors
        /// [`MetalError`] on pipeline/queue/dispatch failure.
        pub fn run_kernel(
            &self,
            kernel: &str,
            buffers: &[&GpuBuffer],
            params: &[u8],
            threads: usize,
        ) -> Result<(), MetalError> {
            if threads == 0 {
                return Ok(());
            }
            let pipeline = self.pipeline(kernel)?;
            let params_buf = self.buffer_from_bytes(params)?;
            let cb = self
                .queue
                .commandBuffer()
                .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
            {
                let encoder = cb
                    .computeCommandEncoder()
                    .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
                encoder.setComputePipelineState(&pipeline);
                for (i, b) in buffers.iter().enumerate() {
                    // SAFETY: indices 0..buffers.len() are the kernel's declared buffers.
                    unsafe { encoder.setBuffer_offset_atIndex(Some(&**b), 0, i) };
                }
                // SAFETY: params index follows the caller's buffers by contract.
                unsafe { encoder.setBuffer_offset_atIndex(Some(&*params_buf), 0, buffers.len()) };
                let groups = threads.div_ceil(32);
                encoder.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: groups,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: 32,
                        height: 1,
                        depth: 1,
                    },
                );
                encoder.endEncoding();
            }
            cb.commit();
            cb.waitUntilCompleted();
            Ok(())
        }

        /// Q4A64 GEMV on GPU (see `kernels.metal::gemv_q4a64`).
        ///
        /// # Panics
        /// Panics if the quantized weight length disagrees with
        /// `rows`/`cols` (internal invariant; callers pass convert output).
        ///
        /// # Errors
        /// [`MetalError`] on allocation/dispatch failure.
        pub fn dispatch_gemv_q4a64(
            &self,
            weights: &[u8],
            rows: usize,
            cols: usize,
            x: &[f32],
        ) -> Result<Vec<f32>, MetalError> {
            let (rows_pad, padded_cols) = kestrel_convert::pad_dims(rows, cols);
            let mut params = Vec::with_capacity(12);
            {
                params.extend_from_slice(&u32::try_from(rows).unwrap().to_le_bytes());
                params.extend_from_slice(&u32::try_from(cols).unwrap().to_le_bytes());
                params.extend_from_slice(&(padded_cols as u32).to_le_bytes());
            }
            let w_buf = self.buffer_from_bytes(weights)?;
            let x_buf = self.buffer_from_bytes(unsafe {
                std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4)
            })?;
            let y_buf = self.buffer_zeroed(rows * 4)?;
            // Plane-split grid: one 32-lane threadgroup per 8-row stripe
            // (§5.2); the kernel maps tg -> stripe, lane -> (row, group).
            let stripes = rows_pad / 8;
            let threads = stripes * 32;
            self.run_kernel("gemv_q4a64", &[&w_buf, &x_buf, &y_buf], &params, threads)?;
            Ok(self.read_f32s(&y_buf, rows))
        }

        /// Map one `.q4m4` section of an open file as a no-copy
        /// `MTLBuffer` (§4.4): `mmap(PROT_READ, MAP_SHARED)` the
        /// page-rounded span, wrap it with `newBufferWithBytesNoCopy`
        /// (shared storage, hazard-tracking untracked) and pin it
        /// purgeable non-volatile. `off` must be 16 KB-aligned, which
        /// `Q4m4Mapping::open` already enforces (§4.1). The returned
        /// [`SectionMapping`] unmaps the pages on drop and must outlive
        /// the buffer.
        ///
        /// # Errors
        /// [`MetalError::Dispatch`] on mmap or buffer-creation failure.
        pub fn map_file_section_nocopy(
            &self,
            fd: std::os::raw::c_int,
            off: usize,
            len: usize,
        ) -> Result<(GpuBuffer, SectionMapping), MetalError> {
            let page =
                usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096);
            let map_off = (off / page) * page;
            let span = off + len - map_off;
            let span = span.div_ceil(page) * page;
            // SAFETY: fd is a valid open file descriptor; the range is
            // within the file (Q4m4Mapping validated the section bounds).
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    span,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    fd,
                    libc::off_t::try_from(map_off).unwrap_or(0),
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(MetalError::Dispatch(format!(
                    "mmap of section at {off} failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let mapping = SectionMapping {
                ptr: ptr.cast::<std::ffi::c_void>(),
                len: span,
            };
            let nonnull = std::ptr::NonNull::new(ptr.cast::<std::ffi::c_void>())
                .ok_or_else(|| MetalError::Dispatch("mmap returned null".to_string()))?;
            // SAFETY: the pointer is page-aligned and holds `span` bytes
            // for the lifetime of `mapping`, which the caller keeps alive
            // alongside the buffer; no deallocator is passed, so Metal
            // never frees the mapping.
            let buf = unsafe {
                self.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        nonnull,
                        span,
                        objc2_metal::MTLResourceOptions::StorageModeShared
                            | objc2_metal::MTLResourceOptions::HazardTrackingModeUntracked,
                        None,
                    )
            }
            .ok_or_else(|| MetalError::Dispatch("no-copy buffer wrap failed".to_string()))?;
            // SAFETY: every MTLBuffer is an MTLResource (protocol
            // inheritance); the retained clone keeps the object alive.
            let resource = unsafe {
                Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLResource>>(
                    buf.clone(),
                )
            };
            let _ = resource.setPurgeableState(objc2_metal::MTLPurgeableState::NonVolatile);
            Ok((buf, mapping))
        }

        /// Load a real `.q4m4` file through the §4.4 zero-copy path:
        /// open + validate with [`kestrel_convert::loader::Q4m4Mapping`],
        /// wrap every compute section as a no-copy `MTLBuffer`, commit
        /// one `MTLResidencySet` over all of them (§3 Class W). The
        /// Class-F Engram section is never GPU-mapped (§3, §4.3).
        ///
        /// # Errors
        /// [`MetalError`] on loader validation, mapping, or residency-set
        /// failure.
        pub fn load_q4m4(&self, path: &str) -> Result<Q4m4GpuWeights, MetalError> {
            let mapping = kestrel_convert::loader::Q4m4Mapping::open(std::path::Path::new(path))
                .map_err(|e| MetalError::Dispatch(format!("q4m4 load failed: {e}")))?;
            let fd = mapping.fd();
            let mut buffers = Vec::new();
            let mut maps = Vec::new();
            for e in mapping.entries() {
                // Class F: the Engram table stays on clean file pages and
                // is advised MADV_RANDOM by the loader, never GPU-mapped.
                if e.kind == kestrel_convert::TensorKind::Engram {
                    continue;
                }
                let (buf, map) = self.map_file_section_nocopy(fd, e.offset, e.len)?;
                buffers.push(buf);
                maps.push(map);
            }
            let refs: Vec<&GpuBuffer> = buffers.iter().collect();
            let residency = self.make_residency_set(&refs)?;
            Ok(Q4m4GpuWeights {
                buffers,
                residency,
                maps,
            })
        }

        /// Real `MTLResidencySet` over `buffers`, committed + requested.
        ///
        /// # Errors
        /// [`MetalError::Dispatch`] on set creation failure.
        pub fn make_residency_set(
            &self,
            buffers: &[&GpuBuffer],
        ) -> Result<GpuResidencySet, MetalError> {
            use objc2_metal::{MTLResidencySet, MTLResidencySetDescriptor};
            let desc = MTLResidencySetDescriptor::new();
            let set = self
                .device
                .newResidencySetWithDescriptor_error(&desc)
                .map_err(|e| MetalError::Dispatch(ns_error_string(&e)))?;
            for b in buffers {
                // SAFETY: every MTLBuffer is an MTLAllocation (protocol
                // inheritance); the retained clone keeps the object alive
                // for the addAllocation call.
                let alloc = unsafe {
                    Retained::cast_unchecked::<ProtocolObject<dyn objc2_metal::MTLAllocation>>(
                        (*b).clone(),
                    )
                };
                set.addAllocation(&alloc);
            }
            set.commit();
            set.requestResidency();
            Ok(set)
        }

        /// Execute indirect commands: fills a real `MTLIndirectCommandBuffer`
        /// (§5.1 static ICB — baked pipelines/grids) and executes it
        /// through `MTLComputeCommandEncoder::executeCommandsInBuffer:`
        /// — the real indirect execution path (objc2-metal 0.3 exposes
        /// it on the compute encoder; the 0.3.0-era note claiming only
        /// MTL4 encoders have it was wrong and is fixed here).
        ///
        /// # Errors
        /// [`MetalError`] on ICB allocation or dispatch failure.
        pub fn execute_indirect(&self, commands: &[IndirectCommand]) -> Result<(), MetalError> {
            use objc2_foundation::NSRange;
            use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder};
            if commands.is_empty() {
                return Ok(());
            }
            let (icb, _params_keepalive) = self.encode_icb(commands)?;
            let cb = self
                .queue
                .commandBuffer()
                .ok_or_else(|| MetalError::Dispatch("no command buffer".to_string()))?;
            {
                // SAFETY: the ICB was encoded from validated commands
                // just above and is kept alive by `icb` for the encode;
                // shared-storage CPU-filled ICBs execute in-range per
                // the Metal ICB contract.
                let encoder = cb
                    .computeCommandEncoder()
                    .ok_or_else(|| MetalError::Dispatch("no compute encoder".to_string()))?;
                unsafe {
                    encoder
                        .executeCommandsInBuffer_withRange(&icb, NSRange::new(0, commands.len()));
                }
                encoder.endEncoding();
            }
            cb.commit();
            cb.waitUntilCompleted();
            Ok(())
        }

        /// Build one `MTLIndirectCommandBuffer` from `commands` (§5.1
        /// static ICB encoding). Returns the ICB plus the static params
        /// buffers its slots reference (the caller must keep them
        /// alive as long as the ICB lives — the two-CB loop stores the
        /// keepalive list).
        ///
        /// # Errors
        /// [`MetalError`] on ICB allocation or pipeline failure.
        pub fn encode_icb(
            &self,
            commands: &[IndirectCommand],
        ) -> Result<(Icb, Vec<GpuBuffer>), MetalError> {
            use objc2_metal::{
                MTLIndirectCommandBuffer, MTLIndirectCommandBufferDescriptor,
                MTLIndirectCommandType,
            };
            let desc = MTLIndirectCommandBufferDescriptor::new();
            desc.setCommandTypes(MTLIndirectCommandType::ConcurrentDispatch);
            let icb = unsafe {
                self.device
                    .newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                        &desc,
                        commands.len(),
                        objc2_metal::MTLResourceOptions::StorageModeShared,
                    )
            }
            .ok_or_else(|| MetalError::Dispatch("ICB allocation failed".to_string()))?;
            let mut keepalive = Vec::with_capacity(commands.len());
            for (i, cmd) in commands.iter().enumerate() {
                let slot = unsafe { icb.indirectComputeCommandAtIndex(i) };
                let pipeline = self.pipeline(&cmd.kernel)?;
                slot.setComputePipelineState(&pipeline);
                for (bi, b) in cmd.buffers.iter().enumerate() {
                    let proto: &ProtocolObject<dyn MTLBuffer> = b;
                    let offset = cmd.buffer_offsets.get(bi).copied().unwrap_or(0);
                    // SAFETY: indices 0..buffers.len() are the kernel's
                    // declared buffers; the offset is the caller's
                    // declared binding window (0 unless specified).
                    unsafe { slot.setKernelBuffer_offset_atIndex(proto, offset, bi) };
                }
                let params_buf = self.buffer_from_bytes(&cmd.params)?;
                let params_proto: &ProtocolObject<dyn MTLBuffer> = &params_buf;
                unsafe { slot.setKernelBuffer_offset_atIndex(params_proto, 0, cmd.buffers.len()) };
                keepalive.push(params_buf);
                let tpb = cmd.tpb().max(1);
                let groups = cmd.threads.div_ceil(tpb).max(1);
                slot.concurrentDispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: groups,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: tpb,
                        height: 1,
                        depth: 1,
                    },
                );
            }
            Ok((icb, keepalive))
        }

        /// Split `commands` into ICB segments at
        /// [`IndirectCommand::barrier_before`] boundaries and encode one
        /// `MTLIndirectCommandBuffer` per segment (§5.1 barriers via the
        /// command encoder's segment ordering — the R5 fallback while
        /// objc2-metal binds only the concurrent in-ICB dispatch, which
        /// ignores ICB barriers). Returns the segments with their command
        /// counts plus the params buffers the slots reference (the caller
        /// must keep them alive as long as the ICBs live).
        ///
        /// # Errors
        /// [`MetalError`] on ICB allocation or pipeline failure.
        pub fn encode_icb_segments(
            &self,
            commands: &[IndirectCommand],
        ) -> Result<IcbSegments, MetalError> {
            let mut icbs = Vec::new();
            let mut lens = Vec::new();
            let mut keepalive = Vec::new();
            let mut segment: Vec<IndirectCommand> = Vec::new();
            for cmd in commands {
                if cmd.barrier_before && !segment.is_empty() {
                    let (icb, mut ka) = self.encode_icb(&segment)?;
                    lens.push(segment.len());
                    icbs.push(icb);
                    keepalive.append(&mut ka);
                    segment.clear();
                }
                segment.push(cmd.clone());
            }
            if !segment.is_empty() {
                let (icb, mut ka) = self.encode_icb(&segment)?;
                lens.push(segment.len());
                icbs.push(icb);
                keepalive.append(&mut ka);
            }
            Ok((icbs, lens, keepalive))
        }

        /// The underlying device (shared-event / argument-encoder
        /// construction in the two-CB lifecycle, [`crate::two_cb`]).
        #[must_use]
        pub fn device(&self) -> &Retained<ProtocolObject<dyn MTLDevice>> {
            &self.device
        }

        /// The owning command queue (serial submission order, §6.1).
        #[must_use]
        pub fn queue(&self) -> Retained<ProtocolObject<dyn MTLCommandQueue>> {
            self.queue.clone()
        }

        /// Build the §5.1 argument-buffer encoder for one
        /// [`crate::two_cb::IterationFrame`]: eleven constant arguments
        /// covering the live Frame bytes 0..48 — six `UInt`, one `ULong`,
        /// four `UInt` — laid out in index order, so `SortParams` sits
        /// contiguously at bytes 4..20 and `EmbedParams` at bytes 36..48,
        /// and a static ICB command binds the buffer at either offset as
        /// its params. The reserved tail (48..64) is intentionally not
        /// declared; [`crate::two_cb::TwoCbLoop::write_frame`] bounds
        /// against the buffer allocation, not `encodedLength`.
        ///
        /// # Errors
        /// [`MetalError::Dispatch`] on encoder creation failure.
        pub fn new_frame_argument_encoder(
            &self,
        ) -> Result<
            (
                Retained<ProtocolObject<dyn objc2_metal::MTLArgumentEncoder>>,
                usize,
            ),
            MetalError,
        > {
            use objc2_foundation::NSArray;
            use objc2_metal::{
                MTLArgumentDescriptor, MTLArgumentEncoder, MTLBindingAccess, MTLDataType,
            };
            let mk = |index: usize, ty: MTLDataType| {
                let d = MTLArgumentDescriptor::argumentDescriptor();
                d.setIndex(index);
                d.setDataType(ty);
                d.setAccess(MTLBindingAccess::ReadOnly);
                d
            };
            let descs = [
                mk(0, MTLDataType::UInt),  // frame_index
                mk(1, MTLDataType::UInt),  // window_w      ─ SortParams
                mk(2, MTLDataType::UInt),  // top_k         ─ (bytes 4..20)
                mk(3, MTLDataType::UInt),  // n_experts     ─
                mk(4, MTLDataType::UInt),  // shared_expert ─
                mk(5, MTLDataType::UInt),  // sel_count
                mk(6, MTLDataType::ULong), // event_value
                mk(7, MTLDataType::UInt),  // logits_slot
                mk(8, MTLDataType::UInt),  // node_count    ─ EmbedParams
                mk(9, MTLDataType::UInt),  // embed_vocab   ─ (bytes 36..48)
                mk(10, MTLDataType::UInt), // embed_d_model ─
            ];
            let arr = NSArray::from_retained_slice(&descs);
            let encoder = self
                .device
                .newArgumentEncoderWithArguments(&arr)
                .ok_or_else(|| MetalError::Dispatch("argument encoder failed".to_string()))?;
            // NSUInteger == usize on every supported host; no
            // conversion (and no overflow path) applies.
            let len = encoder.encodedLength();
            Ok((encoder, len))
        }

        /// Allocate the §5.1 argument buffer sized for one
        /// [`crate::two_cb::IterationFrame`]: encoder-declared
        /// constants, shared storage (the host writes per-iteration
        /// state; kernels read it inside static ICB slots). Returns
        /// the buffer and its encoded length.
        ///
        /// # Errors
        /// [`MetalError`] on encoder or allocation failure.
        pub fn new_frame_argument_buffer(&self) -> Result<(GpuBuffer, usize), MetalError> {
            let (_encoder, len) = self.new_frame_argument_encoder()?;
            let buf = self
                .device
                .newBufferWithLength_options(
                    len.max(64),
                    objc2_metal::MTLResourceOptions::StorageModeShared,
                )
                .ok_or_else(|| MetalError::Dispatch("argument buffer failed".to_string()))?;
            Ok((buf, len))
        }

        /// Write host bytes into a shared-storage buffer (per-iteration
        /// staging, §6.2).
        ///
        /// # Panics
        /// Panics if `bytes` exceeds the buffer length (caller contract,
        /// like slice indexing).
        pub fn write_buffer_bytes(&self, buf: &GpuBuffer, bytes: &[u8]) {
            let len = buf.length();
            assert!(
                bytes.len() <= len,
                "write {} B into {} B buffer",
                bytes.len(),
                len
            );
            if bytes.is_empty() {
                return;
            }
            // SAFETY: contents() yields at least `bytes.len()` writable
            // bytes (checked above); the regions do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().cast::<u8>().as_ptr(),
                    bytes.len(),
                );
            }
        }

        /// Copy `n` u32s out of a buffer.
        #[must_use]
        pub fn read_u32s(&self, buf: &GpuBuffer, n: usize) -> Vec<u32> {
            let mut out = vec![0u32; n];
            let src = buf.contents().as_ptr().cast::<u32>();
            // SAFETY: buffer holds at least n u32s by caller contract.
            unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), n) };
            out
        }

        /// Copy `n` u32s out of a buffer at `offset` bytes (the §7.2
        /// device verifier's per-slot table reads — the 32 MiB n-gram
        /// table is compared one probe chain at a time).
        ///
        /// # Panics
        /// Panics if `offset + 4·n` exceeds the buffer length (caller
        /// contract, like slice indexing).
        #[must_use]
        pub fn read_u32s_at(&self, buf: &GpuBuffer, offset: usize, n: usize) -> Vec<u32> {
            let len = buf.length();
            assert!(
                offset.saturating_add(n * 4) <= len,
                "read {} u32 at offset {} from {} B buffer",
                n,
                offset,
                len
            );
            let mut out = vec![0u32; n];
            // SAFETY: offset bytes land inside the buffer (asserted
            // above against `buf.length()`), so the pointer arithmetic
            // stays in bounds.
            let src = unsafe {
                buf.contents()
                    .as_ptr()
                    .cast::<u8>()
                    .add(offset)
                    .cast::<u32>()
            };
            // SAFETY: offset + n u32s are inside the buffer (checked).
            unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), n) };
            out
        }

        /// Write `bytes` at `offset` into a buffer (shared storage, no
        /// encode — the §7.2 n-gram history grows one committed token at
        /// a time, so each iteration stages only the tail token).
        ///
        /// # Panics
        /// Panics if `offset + bytes.len()` exceeds the buffer length
        /// (caller contract, like slice indexing).
        pub fn write_buffer_bytes_at(&self, buf: &GpuBuffer, offset: usize, bytes: &[u8]) {
            let len = buf.length();
            assert!(
                offset.saturating_add(bytes.len()) <= len,
                "write {} B at offset {} into {} B buffer",
                bytes.len(),
                offset,
                len
            );
            if bytes.is_empty() {
                return;
            }
            // SAFETY: contents() yields at least `offset + bytes.len()`
            // writable bytes (checked above); the regions do not overlap.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    buf.contents().cast::<u8>().as_ptr().add(offset),
                    bytes.len(),
                );
            }
        }
    }
}

/// One indirect compute command: kernel + buffers + params + thread
/// count. `group_threads` is the threadgroup width (§5.2's kernels use
/// the 32-lane simdgroup default; §5.3's `route_select_sort` uses one
/// threadgroup of `n_experts + 1` threads for its barrier reduction).
///
/// `buffer_offsets[i]` is the byte offset `buffers[i]` binds at — the
/// argument-buffer commands bind it at their kernel-params window inside
/// the §6.5 Frame ([`crate::two_cb::SortParams::FRAME_OFFSET`] = 4 for
/// the sort, [`crate::two_cb::EmbedParams::FRAME_OFFSET`] = 36 for the
/// embed; absent entries bind at 0). `barrier_before` marks the command
/// dependent on its predecessor (§5.1 "dependent dispatches use
/// barriers"): ICB encoding splits the list into segments there, so the
/// command encoders order the segments — the R5 fallback while
/// objc2-metal binds only the concurrent in-ICB dispatch.
#[derive(Clone, Debug)]
pub struct IndirectCommand {
    pub kernel: String,
    pub buffers: Vec<GpuBuffer>,
    pub buffer_offsets: Vec<usize>,
    pub params: Vec<u8>,
    pub threads: usize,
    pub group_threads: usize,
    pub barrier_before: bool,
}

impl IndirectCommand {
    /// Command with all buffer bindings at offset 0 and no predecessor
    /// dependency.
    #[must_use]
    pub fn new(
        kernel: &str,
        buffers: Vec<GpuBuffer>,
        params: Vec<u8>,
        threads: usize,
        group_threads: usize,
    ) -> Self {
        Self {
            kernel: kernel.to_string(),
            buffer_offsets: Vec::new(),
            params,
            threads,
            group_threads,
            barrier_before: false,
            buffers,
        }
    }

    /// Command for an argument-buffer-driven kernel (§5.1 "dynamic
    /// state flows only through the argument buffer"): the LAST entry
    /// of `buffers` is the §5.1 argument buffer, bound at `arg_offset`
    /// (the kernel's params window inside the Frame — e.g.
    /// [`crate::two_cb::EmbedParams::FRAME_OFFSET`] for the embed);
    /// every data buffer binds at offset 0. The command has no
    /// predecessor dependency unless `barrier_before`.
    ///
    /// Data buffers must bind at 0: a kernel indexes its own buffers
    /// from their start, so shifting a data binding by the params
    /// window offset misreads the whole dispatch (the previous
    /// all-offsets behavior did exactly that on device — fixed here;
    /// the `row3_layer_stack` tests pin the per-binding offsets).
    ///
    /// # Panics
    /// Panics when `buffers` is empty (an argument-buffer command binds
    /// at least the argument buffer, like slice indexing).
    #[must_use]
    pub fn with_arg_offset(
        kernel: &str,
        buffers: Vec<GpuBuffer>,
        arg_offset: usize,
        params: Vec<u8>,
        threads: usize,
        group_threads: usize,
        barrier_before: bool,
    ) -> Self {
        assert!(
            !buffers.is_empty(),
            "argument-buffer commands bind at least the argument buffer"
        );
        let mut cmd = Self::new(kernel, buffers, params, threads, group_threads);
        cmd.buffer_offsets = vec![0; cmd.buffers.len()];
        if let Some(last) = cmd.buffer_offsets.last_mut() {
            *last = arg_offset;
        }
        cmd.barrier_before = barrier_before;
        cmd
    }

    /// Command with per-binding byte offsets (`bindings[i].1` is the
    /// offset `bindings[i].0` binds at) and no predecessor dependency.
    /// Used when one command's outputs land at per-slot windows inside
    /// a shared buffer (the §5.3 expert-compute intermediate).
    ///
    /// # Panics
    /// Panics when `bindings` is empty (a command binds at least one
    /// buffer, like slice indexing).
    #[must_use]
    pub fn with_bindings(
        kernel: &str,
        bindings: Vec<(GpuBuffer, usize)>,
        params: Vec<u8>,
        threads: usize,
        group_threads: usize,
    ) -> Self {
        assert!(!bindings.is_empty(), "a command binds at least one buffer");
        let (buffers, offsets): (Vec<GpuBuffer>, Vec<usize>) = bindings.into_iter().unzip();
        Self {
            kernel: kernel.to_string(),
            buffer_offsets: offsets,
            params,
            threads,
            group_threads,
            barrier_before: false,
            buffers,
        }
    }

    /// Effective threadgroup width (0/absent → the 32-lane default).
    /// Only the macOS ICB encoder dispatches with it.
    #[cfg(target_os = "macos")]
    fn tpb(&self) -> usize {
        if self.group_threads == 0 {
            32
        } else {
            self.group_threads
        }
    }
}

/// A live `mmap` backing one no-copy section buffer. Dropping unmaps
/// the pages, so it must be dropped strictly after the [`GpuBuffer`]
/// that views them ([`Q4m4GpuWeights`] orders its fields accordingly).
#[derive(Debug)]
#[cfg(target_os = "macos")]
pub struct SectionMapping {
    ptr: *mut std::ffi::c_void,
    len: usize,
}

#[cfg(target_os = "macos")]
impl Drop for SectionMapping {
    fn drop(&mut self) {
        // SAFETY: ptr/len were returned by mmap in
        // `map_file_section_nocopy` and not unmapped before.
        unsafe {
            let _ = libc::munmap(self.ptr, self.len);
        }
    }
}

/// Compute sections of one `.q4m4` loaded through the §4.4 no-copy
/// path: one `MTLBuffer` per compute section (the pages of the file
/// itself, zero copies), a single committed residency set, and the
/// live mappings. Field order is the drop order: buffers, then the
/// residency set, then the page mappings.
#[derive(Debug)]
#[cfg(target_os = "macos")]
pub struct Q4m4GpuWeights {
    pub buffers: Vec<GpuBuffer>,
    pub residency: GpuResidencySet,
    maps: Vec<SectionMapping>,
}

#[cfg(target_os = "macos")]
impl Q4m4GpuWeights {
    /// Number of file sections wired into GPU buffers.
    #[must_use]
    pub fn section_count(&self) -> usize {
        self.buffers.len()
    }

    /// Number of live `mmap` section mappings (dropped strictly after
    /// the buffers that view the same pages).
    #[must_use]
    pub fn mapping_count(&self) -> usize {
        self.maps.len()
    }
}

#[cfg(target_os = "macos")]
pub use imp::{GpuBuffer, GpuResidencySet, MetalRuntime};
#[cfg(not(target_os = "macos"))]
pub use imp::{GpuBuffer, MetalRuntime};

#[cfg(all(test, target_os = "macos"))]
mod gpu_tests {
    use super::*;
    use crate::cpu_ref;

    fn runtime_or_skip() -> Option<MetalRuntime> {
        match MetalRuntime::new() {
            Ok(rt) => Some(rt),
            Err(e) => {
                eprintln!("skipping GPU test (no device): {e}");
                None
            }
        }
    }

    #[test]
    fn gemv_gpu_matches_cpu() {
        let Some(rt) = runtime_or_skip() else { return };
        let (rows, cols) = (16usize, 512usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 89) as f32 - 44.0) / 23.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32 * 0.15).collect();
        let q = kestrel_convert::quantize_matrix(&w, rows, cols, kestrel_convert::Dtype::Q4A64);
        let gpu = rt.dispatch_gemv_q4a64(&q, rows, cols, &x).unwrap();
        let cpu = cpu_ref::gemv_q4a64_cpu(&q, rows, cols, &x);
        for (a, b) in gpu.iter().zip(&cpu) {
            assert!((a - b).abs() < 1e-2, "gpu {a} vs cpu {b}");
        }
    }

    #[test]
    fn residency_set_and_indirect_execute() {
        let Some(rt) = runtime_or_skip() else { return };
        let buf = rt.buffer_from_bytes(b"hello residency").unwrap();
        let set = rt.make_residency_set(&[&buf]).unwrap();
        drop(set);
        // Indirect: gemv via ICB-filled commands.
        let (rows, cols) = (8usize, 256usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 53) as f32 - 26.0) / 19.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 5) as f32 * 0.2).collect();
        let q = kestrel_convert::quantize_matrix(&w, rows, cols, kestrel_convert::Dtype::Q4A64);
        let w_buf = rt.buffer_from_bytes(&q).unwrap();
        let x_buf = rt
            .buffer_from_bytes(unsafe {
                std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), x.len() * 4)
            })
            .unwrap();
        let y_buf = rt.buffer_zeroed(rows * 4).unwrap();
        let mut params = Vec::new();
        params.extend_from_slice(&u32::try_from(rows).unwrap().to_le_bytes());
        params.extend_from_slice(&u32::try_from(cols).unwrap().to_le_bytes());
        params.extend_from_slice(&u32::try_from(cols).unwrap().to_le_bytes());
        rt.execute_indirect(&[IndirectCommand::new(
            "gemv_q4a64",
            vec![w_buf, x_buf, y_buf.clone()],
            params,
            rows,
            32,
        )])
        .unwrap();
        let gpu = rt.read_f32s(&y_buf, rows);
        let cpu = cpu_ref::gemv_q4a64_cpu(&q, rows, cols, &x);
        for (a, b) in gpu.iter().zip(&cpu) {
            assert!((a - b).abs() < 1e-2, "gpu {a} vs cpu {b}");
        }
    }

    #[test]
    fn moe_gate_up_gpu_matches_cpu() {
        let Some(rt) = runtime_or_skip() else { return };
        let (d, inter) = (8usize, 4usize);
        let gate: Vec<f32> = (0..inter * d)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.3)
            .collect();
        let up: Vec<f32> = (0..inter * d)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.4)
            .collect();
        let x: Vec<f32> = (0..d).map(|i| i as f32 * 0.25).collect();
        let to_bytes =
            |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let g_buf = rt.buffer_from_bytes(to_bytes(&gate)).unwrap();
        let u_buf = rt.buffer_from_bytes(to_bytes(&up)).unwrap();
        let x_buf = rt.buffer_from_bytes(to_bytes(&x)).unwrap();
        let o_buf = rt.buffer_zeroed(inter * 4).unwrap();
        let mut params = Vec::new();
        {
            params.extend_from_slice(&(d as u32).to_le_bytes());
            params.extend_from_slice(&(inter as u32).to_le_bytes());
            params.extend_from_slice(&0u32.to_le_bytes());
        }
        rt.run_kernel(
            "moe_gate_up_silu",
            &[&g_buf, &u_buf, &x_buf, &o_buf],
            &params,
            inter,
        )
        .unwrap();
        let gpu = rt.read_f32s(&o_buf, inter);
        let cpu = cpu_ref::moe_gate_up_silu_cpu(&gate, &up, d, inter, &x);
        for (a, b) in gpu.iter().zip(&cpu) {
            assert!((a - b).abs() < 1e-3, "gpu {a} vs cpu {b}");
        }
    }
}
