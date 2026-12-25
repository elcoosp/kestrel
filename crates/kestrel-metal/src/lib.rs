//! kestrel-metal: CUDA/Metal kernels, ICB, residency, thermal.
//! # Purpose
//! GPU kernel interfaces, indirect command buffer management, and thermal throttling for the kestrel runtime.
//!
//! Real Metal backend via objc2-metal: system-default device, command
//! queue, embedded shader library (`kernels.metal`, all §5 kernels),
//! shared buffers, `MTLResidencySet`, and `MTLIndirectCommandBuffer`
//! encoding — with CPU reference implementations in [`cpu_ref`] that
//! double as the correctness oracle and the no-device fallback.
//! The legacy [`IndirectCommandBuffer`] state machine above is kept for
//! API compatibility; real execution goes through
//! [`device::MetalRuntime::execute_indirect`] (real
//! `executeCommandsInBuffer` on a compute encoder) and the §6
//! two-command-buffer iteration lifecycle in [`two_cb`] (static ICB
//! variants + argument buffers incl. the QSA window + `MTLSharedEvent`
//! gating) with the decode graphs built by [`graph`] (§6/§5.7/§5.5:
//! the layer-0 slice and the full hybrid GDN + QSA decode stack).

pub mod cpu_ref;
pub mod device;
pub mod graph;
pub mod two_cb;

pub use device::{GpuBuffer, IndirectCommand, MetalError, MetalRuntime};
#[cfg(target_os = "macos")]
pub use device::{Q4m4GpuWeights, SectionMapping};
pub use two_cb::{
    EventSignal, IterationFrame, NgramWindow, QsaParams, RouteMember, RouteSel, SortParams,
    TwoCbLoop,
};

// # GPU Kernel Management
//
// Provides GPU kernel interfaces and indirect command buffer management for the kestrel runtime.

// Kernel stage enumeration
#[derive(Debug, Clone, PartialEq)]
pub enum KernelStage {
    /// Setup phase (compilation, validation)
    Setup,
    /// Execution phase (running the kernel)
    Execute,
    /// Teardown phase (cleanup, resource release)
    Teardown,
}

/// Indirect command buffer for GPU operations
#[derive(Debug, Clone)]
pub struct IndirectCommandBuffer {
    /// Buffer size in bytes
    pub size: usize,
    /// Number of commands in the buffer
    pub command_count: u32,
    /// Whether the buffer is currently active
    pub active: bool,
}

impl IndirectCommandBuffer {
    /// Create a new indirect command buffer
    #[must_use]
    pub fn new(size: usize, command_count: u32) -> Self {
        IndirectCommandBuffer {
            size,
            command_count,
            active: true,
        }
    }

    /// Execute the commands in this buffer
    ///
    /// # Errors
    /// Returns [`KernelError::BufferInactive`] if the buffer is not active.
    pub fn execute(&mut self) -> Result<(), KernelError> {
        if !self.active {
            return Err(KernelError::BufferInactive);
        }
        self.active = false;
        Ok(())
    }

    /// Reactivate the buffer for further commands
    pub fn reactivate(&mut self) {
        self.active = true;
    }
}

/// Error type for kernel operations
#[derive(Debug)]
pub enum KernelError {
    /// Buffer is not in an active state
    BufferInactive,
    /// Invalid kernel configuration
    InvalidConfig(String),
    /// Out of resources (memory, etc.)
    OutOfResources,
}

impl std::fmt::Display for KernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            KernelError::BufferInactive => write!(f, "Kernel buffer is not active"),
            KernelError::InvalidConfig(msg) => write!(f, "Invalid kernel configuration: {msg}"),
            KernelError::OutOfResources => write!(f, "Out of GPU resources"),
        }
    }
}

impl std::error::Error for KernelError {}

/// Manage GPU kernel residency
pub struct KernelResidencyManager {
    /// Whether residency is active
    active: bool,
    /// Buffer names registered for residency (deduped).
    buffers: Vec<String>,
}

impl Default for KernelResidencyManager {
    fn default() -> Self {
        Self::new()
    }
}

impl KernelResidencyManager {
    /// Create a new residency manager
    #[must_use]
    pub fn new() -> Self {
        KernelResidencyManager {
            active: false,
            buffers: Vec::new(),
        }
    }

    /// Register a buffer name for residency. Returns `false` if already present.
    pub fn add_buffer(&mut self, name: &str) -> bool {
        if self.buffers.iter().any(|b| b == name) {
            return false;
        }
        self.buffers.push(name.to_string());
        true
    }

    /// Number of registered buffers.
    #[must_use]
    pub fn buffer_count(&self) -> usize {
        self.buffers.len()
    }

    /// Activate kernel residency
    pub fn activate(&mut self) {
        self.active = true;
    }

    /// Deactivate kernel residency
    pub fn deactivate(&mut self) {
        self.active = false;
    }

    /// Check if residency is active
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active
    }
}

/// Manage thermal throttling
pub struct ThermalThrottling {
    /// Current temperature threshold
    temperature: f32,
    /// Whether throttling is active
    throttling: bool,
}

impl ThermalThrottling {
    /// Create a new thermal throttling manager
    #[must_use]
    pub fn new(temperature: f32) -> Self {
        ThermalThrottling {
            temperature,
            throttling: false,
        }
    }

    /// Level-triggered check: `true` whenever `current_temp` strictly
    /// exceeds the threshold, regardless of the latch flag.
    /// (Previously `&& !self.throttling` made this return `false` at 90 °C
    /// *after* throttling was enabled — inverted for level-triggered use.
    /// Edge-triggered "newly overheated" callers can combine this with
    /// [`ThermalThrottling::is_throttling`].)
    #[must_use]
    pub fn should_throttle(&self, current_temp: f32) -> bool {
        current_temp > self.temperature
    }

    /// Activate throttling
    pub fn set_throttling(&mut self, enabled: bool) {
        self.throttling = enabled;
    }

    /// Is throttling currently active?
    #[must_use]
    pub fn is_throttling(&self) -> bool {
        self.throttling
    }

    /// Estimated temperature from the OS thermal state (macOS):
    /// Nominal→25, Fair→55, Serious→85, Critical→105 (°C estimates for
    /// threshold comparison only). Off macOS returns `None`.
    #[must_use]
    pub fn system_temperature_estimate() -> Option<f32> {
        #[cfg(target_os = "macos")]
        {
            use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};
            let info = NSProcessInfo::processInfo();
            let state = info.thermalState();
            Some(if state == NSProcessInfoThermalState::Fair {
                55.0
            } else if state == NSProcessInfoThermalState::Serious {
                85.0
            } else if state == NSProcessInfoThermalState::Critical {
                105.0
            } else {
                25.0
            })
        }
        #[cfg(not(target_os = "macos"))]
        {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_stage_enum() {
        let setup = KernelStage::Setup;
        let execute = KernelStage::Execute;
        let teardown = KernelStage::Teardown;

        assert_ne!(setup, execute);
        assert_ne!(execute, teardown);
    }

    #[test]
    fn test_indirect_command_buffer() {
        let mut buffer = IndirectCommandBuffer::new(4096, 100);
        assert!(buffer.active);
        assert_eq!(buffer.size, 4096);
        assert_eq!(buffer.command_count, 100);

        buffer.execute().unwrap();
        assert!(!buffer.active);

        buffer.reactivate();
        assert!(buffer.active);
    }

    #[test]
    fn test_kernel_error_display() {
        let err = KernelError::BufferInactive;
        let display = format!("{err}");
        assert!(display.contains("not active"));

        let err2 = KernelError::InvalidConfig("test".to_string());
        let display2 = format!("{err2}");
        assert!(display2.contains("Invalid kernel configuration"));
    }

    #[test]
    fn test_kernel_residency_manager() {
        let mut manager = KernelResidencyManager::new();
        assert!(!manager.is_active());
        manager.activate();
        assert!(manager.is_active());
        manager.deactivate();
        assert!(!manager.is_active());
    }

    #[test]
    fn test_thermal_throttling() {
        let mut throttling = ThermalThrottling::new(80.0);
        assert!(!throttling.is_throttling());
        assert!(throttling.should_throttle(90.0));
        assert!(!throttling.should_throttle(70.0));

        throttling.set_throttling(true);
        assert!(throttling.is_throttling());
        // Level-triggered: still overheating after enabling the latch.
        assert!(throttling.should_throttle(90.0));
        assert!(!throttling.should_throttle(80.0));
    }
}
