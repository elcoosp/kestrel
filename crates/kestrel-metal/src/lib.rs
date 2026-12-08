//! kestrel-metal: CUDA/Metal kernels, ICB, residency, thermal.
//! # Purpose
//! GPU kernel interfaces, indirect command buffer management, and thermal throttling for the kestrel runtime.

//! # GPU Kernel Management
//! 
//! Provides GPU kernel interfaces and indirect command buffer management for the kestrel runtime.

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
    pub fn new(size: usize, command_count: u32) -> Self {
        IndirectCommandBuffer {
            size,
            command_count,
            active: true,
        }
    }

    /// Execute the commands in this buffer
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
            KernelError::InvalidConfig(msg) => write!(f, "Invalid kernel configuration: {}", msg),
            KernelError::OutOfResources => write!(f, "Out of GPU resources"),
        }
    }
}

impl std::error::Error for KernelError {}

/// Manage GPU kernel residency
pub struct KernelResidencyManager {
    /// Whether residency is active
    active: bool,
}

impl KernelResidencyManager {
    /// Create a new residency manager
    pub fn new() -> Self {
        KernelResidencyManager { active: false }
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
    pub fn new(temperature: f32) -> Self {
        ThermalThrottling {
            temperature,
            throttling: false,
        }
    }

    /// Check if the system should throttle
    pub fn should_throttle(&self, current_temp: f32) -> bool {
        current_temp > self.temperature && !self.throttling
    }

    /// Activate throttling
    pub fn set_throttling(&mut self, enabled: bool) {
        self.throttling = enabled;
    }

    /// Is throttling currently active?
    pub fn is_throttling(&self) -> bool {
        self.throttling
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

        assert!(setup != execute);
        assert!(execute != teardown);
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
        let display = format!("{}", err);
        assert!(display.contains("not active"));

        let err2 = KernelError::InvalidConfig("test".to_string());
        let display2 = format!("{}", err2);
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
    }
}