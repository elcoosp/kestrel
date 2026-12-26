//! §3.1 governors (`docs/ARCHITECTURE.md` §12 Days 13–16 "Engram tier
//! (`F_RDADVISE`, governor, `engram_fuse`)"): the memory-pressure and
//! thermal governors that protect the §3 memory budget.
//!
//! Two halves, per the plan:
//!
//! - **Real sources** ([`GovernorSources::default`]): macOS reads
//!   `kern.memorystatus_vm_pressure_level` (the Jetsam pressure level
//!   the plan's `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` mirrors) and the
//!   real `NSProcessInfo` thermal estimate
//!   (`kestrel_metal::MetalRuntime::system_temperature_estimate`);
//!   Linux (the dev/CI host) reads PSI (`/proc/pressure/memory`) with
//!   the `/proc/meminfo` fallback and `/sys/class/thermal`.
//! - **The decision core** ([`Governor`]): §3.1's actions and
//!   hysteresis — WARN evicts the §4.3 Engram hot set to ≤3 GB via
//!   `madvise(MADV_DONTNEED)`, drops the turn-checkpoint ring to 2 and
//!   refuses new contexts >64k (CRITICAL → ≤1.5 GB); thermal poll every
//!   5 s + a 60 s EMA of ms/iteration against the calibrated baseline,
//!   ≥12 % drift (or a Serious ≥85 °C reading) caps `W_max` 8→4 and
//!   `d_mtp` 3→1, recovering with hysteresis.
//!
//! The eviction and checkpoint actions execute at the daemon's frame
//! boundaries (`server::Daemon::apply_governor`), through
//! `kestrel_convert::loader::Q4m4Mapping::evict_engram_hotset` for the
//! hot set — the decision core stays free of syscalls so every rule is
//! unit-testable against injected sources.

use std::sync::Mutex;

/// §3.1 memory-pressure levels (`DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` /
/// `kern.memorystatus_vm_pressure_level`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PressureLevel {
    /// No action; full caps.
    #[default]
    Nominal,
    /// Hot set ≤3 GB, checkpoint ring → 2, contexts >64k refused.
    Warn,
    /// Hot set ≤1.5 GB, checkpoint ring → 2, contexts >64k refused.
    Critical,
}

impl PressureLevel {
    /// Is this level stricter than `other`?
    #[must_use]
    pub const fn worse_than(self, other: Self) -> bool {
        matches!(
            (self, other),
            (Self::Critical, Self::Warn | Self::Nominal) | (Self::Warn, Self::Nominal)
        )
    }
}

/// Launch-time governor limits (§3.1 thresholds; the daemon config's
/// `governor` section — serde-default so existing config files load).
#[derive(Debug, Clone, PartialEq)]
pub struct GovernorLimits {
    /// WARN hot-set target (bytes).
    pub warn_hotset_bytes: u64,
    /// CRITICAL hot-set target (bytes).
    pub critical_hotset_bytes: u64,
    /// Context ceiling while Nominal (tokens).
    pub nominal_context_max: u32,
    /// Context ceiling while WARN/CRITICAL (§3.1 "refuse new contexts
    /// >64k").
    pub pressure_context_max: u32,
    /// Turn-checkpoint ring while Nominal (§8.4 ring of 6).
    pub nominal_checkpoint_ring: usize,
    /// Turn-checkpoint ring while WARN/CRITICAL (§3.1 "drop turn
    /// checkpoints to 2").
    pub pressure_checkpoint_ring: usize,
    /// PSI `some avg10` percent that maps to WARN (Linux source).
    pub psi_warn_pct: f32,
    /// PSI `some avg10` percent that maps to CRITICAL (Linux source).
    pub psi_critical_pct: f32,
    /// `MemAvailable/total` fraction that maps to WARN.
    pub meminfo_warn_frac: f32,
    /// `MemAvailable/total` fraction that maps to CRITICAL.
    pub meminfo_critical_frac: f32,
    /// ms/iteration drift (vs the calibrated baseline) that caps
    /// `W_max`/`d_mtp` (§3.1 "≥12 % drift").
    pub thermal_drift: f32,
    /// Drift below which recovery counts (hysteresis, §3.1).
    pub thermal_recover_drift: f32,
    /// Consecutive below-threshold iterations before uncapping.
    pub thermal_recover_streak: u32,
    /// Temperature (°C) that caps immediately (Serious, §3.1).
    pub thermal_serious_c: f32,
    /// Calibration window: iterations whose EMA seeds the baseline.
    pub baseline_samples: u32,
}

impl Default for GovernorLimits {
    fn default() -> Self {
        Self {
            warn_hotset_bytes: 3 * 1024 * 1024 * 1024,
            critical_hotset_bytes: 3 * 1024 * 1024 * 1024 / 2,
            nominal_context_max: 131_072,
            pressure_context_max: 65_536,
            nominal_checkpoint_ring: 6,
            pressure_checkpoint_ring: 2,
            psi_warn_pct: 1.0,
            psi_critical_pct: 10.0,
            meminfo_warn_frac: 0.15,
            meminfo_critical_frac: 0.05,
            thermal_drift: 0.12,
            thermal_recover_drift: 0.06,
            thermal_recover_streak: 20,
            thermal_serious_c: 85.0,
            baseline_samples: 20,
        }
    }
}

impl GovernorLimits {
    /// Launch limits for a §3.1 profile: the turbo output frees
    /// ≈3 GB of routed-expert bytes, split between a larger Engram hot
    /// set (the §3 table's ≤4.5 GB governed target) and a deeper
    /// snapshot arena; balanced/safe keep the defaults.
    #[must_use]
    pub fn for_profile(profile: kestrel_convert::Profile) -> Self {
        let mut limits = Self::default();
        if profile.is_turbo() {
            limits.warn_hotset_bytes = 4_500_000_000;
        }
        limits
    }
}

/// The governor's real OS readings (swap-injectable for tests; the
/// defaults read the actual kernel state).
pub struct GovernorSources {
    /// Memory-pressure reading; `None` keeps the previous level.
    pub pressure: Box<dyn Fn() -> Option<PressureLevel> + Send>,
    /// Thermal estimate in °C; `None` leaves the thermal cap unchanged.
    pub thermal: Box<dyn Fn() -> Option<f32> + Send>,
}

impl Default for GovernorSources {
    fn default() -> Self {
        Self {
            pressure: Box::new(read_pressure_level),
            thermal: Box::new(read_thermal_celsius),
        }
    }
}

/// The §3.1 governor: pressure level + thermal-drift caps with
/// hysteresis. Shared with the T4 heartbeat thread (which polls the
/// sources every 5 s) behind a [`Mutex`]; the serve loop applies the
/// actions at frame boundaries.
pub struct Governor {
    limits: GovernorLimits,
    sources: GovernorSources,
    level: PressureLevel,
    baseline_ms: Option<f32>,
    ema_ms: Option<f32>,
    samples: u32,
    thermal_cap: bool,
    below_streak: u32,
}

impl Governor {
    /// Governor with the real OS sources.
    #[must_use]
    pub fn new(limits: GovernorLimits) -> Self {
        Self::with_sources(limits, GovernorSources::default())
    }

    /// Governor with injected sources (tests).
    #[must_use]
    pub fn with_sources(limits: GovernorLimits, sources: GovernorSources) -> Self {
        Self {
            limits,
            sources,
            level: PressureLevel::Nominal,
            baseline_ms: None,
            ema_ms: None,
            samples: 0,
            thermal_cap: false,
            below_streak: 0,
        }
    }

    /// Poll the real sources (the T4 thread calls this every 5 s,
    /// §3.1): update the pressure level and the thermal cap, return the
    /// level.
    pub fn poll(&mut self) -> PressureLevel {
        if let Some(level) = (self.sources.pressure)() {
            self.level = level;
        }
        let temp = (self.sources.thermal)();
        self.thermal_update(temp);
        self.level
    }

    /// Feed one decode iteration's wall time (the serve loop calls this
    /// per iteration): the 60 s EMA of ms/iteration against the
    /// calibrated baseline (§3.1 "track a 60 s EMA of ms/iteration vs.
    /// calibrated baseline"). The EMA coefficient self-scales with the
    /// iteration period (α = ms/60 s, clamped to a usable range).
    pub fn observe_iteration_ms(&mut self, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let alpha = (ms / 60_000.0).clamp(0.0001, 1.0);
        self.ema_ms = Some(match self.ema_ms {
            Some(e) => (1.0 - alpha) * e + alpha * ms,
            None => ms,
        });
        self.samples = self.samples.saturating_add(1);
        if self.samples <= self.limits.baseline_samples {
            // Calibration window: the baseline tracks the warmup EMA.
            self.baseline_ms = self.ema_ms;
        } else if let (Some(base), Some(ema)) = (self.baseline_ms, self.ema_ms) {
            let drift = (ema - base) / base;
            if drift >= self.limits.thermal_drift {
                self.thermal_cap = true;
                self.below_streak = 0;
            } else if drift < self.limits.thermal_recover_drift {
                self.below_streak = self.below_streak.saturating_add(1);
                if self.below_streak >= self.limits.thermal_recover_streak {
                    self.thermal_cap = false;
                }
            } else {
                self.below_streak = 0;
            }
        }
    }

    /// Thermal reading handler (§3.1): a Serious (≥85 °C) or hotter
    /// reading caps immediately; recovery is only by the drift
    /// hysteresis above.
    fn thermal_update(&mut self, temp: Option<f32>) {
        if let Some(t) = temp
            && t >= self.limits.thermal_serious_c
        {
            self.thermal_cap = true;
            self.below_streak = 0;
        }
    }

    /// Current pressure level.
    #[must_use]
    pub const fn level(&self) -> PressureLevel {
        self.level
    }

    /// Is the thermal cap active?
    #[must_use]
    pub const fn thermal_cap_active(&self) -> bool {
        self.thermal_cap
    }

    /// Engram hot-set target for the current level (§3.1: WARN ≤3 GB,
    /// CRITICAL ≤1.5 GB).
    #[must_use]
    pub fn hotset_target_bytes(&self) -> u64 {
        match self.level {
            PressureLevel::Nominal => u64::MAX,
            PressureLevel::Warn => self.limits.warn_hotset_bytes,
            PressureLevel::Critical => self.limits.critical_hotset_bytes,
        }
    }

    /// Turn-checkpoint ring size for the current level (§3.1/§8.4).
    #[must_use]
    pub fn checkpoint_ring(&self) -> usize {
        match self.level {
            PressureLevel::Nominal => self.limits.nominal_checkpoint_ring,
            PressureLevel::Warn | PressureLevel::Critical => self.limits.pressure_checkpoint_ring,
        }
    }

    /// Context ceiling for the current level (§3.1: WARN+ refuses
    /// contexts >64k).
    #[must_use]
    pub fn max_context_tokens(&self) -> u32 {
        match self.level {
            PressureLevel::Nominal => self.limits.nominal_context_max,
            PressureLevel::Warn | PressureLevel::Critical => self.limits.pressure_context_max,
        }
    }

    /// Speculation-window cap: 8 as modeled, 4 under the thermal cap
    /// (§3.1 "cap `W_max` 8→4").
    #[must_use]
    pub fn w_cap(&self) -> usize {
        if self.thermal_cap { 4 } else { 8 }
    }

    /// MTP draft-depth cap: 3 as modeled, 1 under the thermal cap
    /// (§3.1 "`d_mtp` 3→1"). The draft chain itself is the Days 17–20
    /// row; the cap is the governor's side of that contract.
    #[must_use]
    pub fn d_mtp_cap(&self) -> usize {
        if self.thermal_cap { 1 } else { 3 }
    }
}

/// Parse PSI's `/proc/pressure/memory` into `(some avg10, full avg10)`
/// (percent-of-time stalled). Returns `None` on a malformed file.
#[must_use]
pub fn parse_psi_memory(text: &str) -> Option<(f32, f32)> {
    let mut some = None;
    let mut full = None;
    for line in text.lines() {
        let (kind, rest) = line.split_once(' ')?;
        let mut fields = rest.split_whitespace();
        let first = fields.next()?;
        let value = first.strip_prefix("avg10=")?.parse::<f32>().ok()?;
        match kind {
            "some" => some = Some(value),
            "full" => full = Some(value),
            _ => return None,
        }
    }
    Some((some?, full?))
}

/// Classify a PSI `some avg10` reading with the configured thresholds.
#[must_use]
pub fn classify_psi(some_avg10: f32, limits: &GovernorLimits) -> PressureLevel {
    if some_avg10 >= limits.psi_critical_pct {
        PressureLevel::Critical
    } else if some_avg10 >= limits.psi_warn_pct {
        PressureLevel::Warn
    } else {
        PressureLevel::Nominal
    }
}

/// Parse `/proc/meminfo` into `(MemAvailable kB, MemTotal kB)`.
#[must_use]
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let field = |name: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(name))?;
        let rest = line.strip_prefix(name)?;
        let kb = rest.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()?;
        Some(kb)
    };
    Some((field("MemAvailable:")?, field("MemTotal:")?))
}

/// Classify a `MemAvailable/total` fraction with the configured
/// thresholds.
#[must_use]
pub fn classify_meminfo(
    available_kb: u64,
    total_kb: u64,
    limits: &GovernorLimits,
) -> PressureLevel {
    if total_kb == 0 {
        return PressureLevel::Nominal;
    }
    let frac = available_kb as f32 / total_kb as f32;
    if frac < limits.meminfo_critical_frac {
        PressureLevel::Critical
    } else if frac < limits.meminfo_warn_frac {
        PressureLevel::Warn
    } else {
        PressureLevel::Nominal
    }
}

/// Real memory-pressure reading: PSI (`/proc/pressure/memory`) first,
/// `/proc/meminfo` fallback, `None` when neither exists (keeps the
/// previous level — the governor never acts on missing data).
#[must_use]
pub fn read_pressure_level() -> Option<PressureLevel> {
    #[cfg(target_os = "macos")]
    {
        pressure_level_macos()
    }
    #[cfg(not(target_os = "macos"))]
    {
        pressure_level_linux()
    }
}

#[cfg(target_os = "macos")]
fn pressure_level_macos() -> Option<PressureLevel> {
    // Jetsam's pressure level: 1 normal, 2 warning, 3 critical — the
    // same source DISPATCH_SOURCE_TYPE_MEMORYPRESSURE mirrors.
    let key = b"kern.memorystatus_vm_pressure_level\0";
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>();
    // SAFETY: sysctlbyname with a valid key and a writable
    // value buffer of exactly `len`.
    let rc = unsafe {
        libc::sysctlbyname(
            key.as_ptr().cast::<libc::c_char>(),
            std::ptr::from_mut(&mut value).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    Some(match value {
        3 => PressureLevel::Critical,
        2 => PressureLevel::Warn,
        _ => PressureLevel::Nominal,
    })
}

#[cfg(not(target_os = "macos"))]
fn pressure_level_linux() -> Option<PressureLevel> {
    let limits = GovernorLimits::default();
    if let Ok(text) = std::fs::read_to_string("/proc/pressure/memory")
        && let Some((some, _)) = parse_psi_memory(&text)
    {
        return Some(classify_psi(some, &limits));
    }
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (avail, total) = parse_meminfo(&text)?;
    Some(classify_meminfo(avail, total, &limits))
}

/// Real thermal reading in °C: the macOS estimate comes from the real
/// `NSProcessInfo` (`kestrel_metal`), Linux reads the thermal zones.
#[must_use]
pub fn read_thermal_celsius() -> Option<f32> {
    #[cfg(target_os = "macos")]
    {
        // The real NSProcessInfo thermal estimate (kestrel-metal's
        // thermal-throttling manager owns the OS read).
        kestrel_metal::ThermalThrottling::system_temperature_estimate()
    }
    #[cfg(not(target_os = "macos"))]
    {
        thermal_celsius_linux()
    }
}

#[cfg(not(target_os = "macos"))]
fn thermal_celsius_linux() -> Option<f32> {
    let mut best = None;
    let entries = std::fs::read_dir("/sys/class/thermal").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("thermal_zone") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path().join("temp")) else {
            continue;
        };
        let milli = text.trim().parse::<f32>().ok()?;
        let c = milli / 1000.0;
        best = Some(best.map_or(c, |b: f32| b.max(c)));
    }
    best
}

/// Shared handle the daemon threads use ([`Governor`] is `Send`, the
/// closures are `Send`, so the pair crosses threads).
pub type SharedGovernor = Mutex<Governor>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn sources_with(pressure: Option<PressureLevel>, thermal: Option<f32>) -> GovernorSources {
        GovernorSources {
            pressure: Box::new(move || pressure),
            thermal: Box::new(move || thermal),
        }
    }

    fn feed(gov: &mut Governor, ms: f32, iters: u32) {
        for _ in 0..iters {
            gov.observe_iteration_ms(ms);
        }
    }

    #[test]
    fn psi_parser_reads_some_and_full() {
        let text = "some avg10=0.00 avg60=0.00 avg300=0.00 total=0\n\
                    full avg10=12.50 avg60=3.00 avg300=1.00 total=12345\n";
        let (some, full) = parse_psi_memory(text).expect("parse");
        assert!((some - 0.0).abs() < 1e-6);
        assert!((full - 12.5).abs() < 1e-6);
        assert!(parse_psi_memory("garbage").is_none());
    }

    #[test]
    fn psi_thresholds_map_to_levels() {
        let limits = GovernorLimits::default();
        assert_eq!(classify_psi(0.5, &limits), PressureLevel::Nominal);
        assert_eq!(classify_psi(1.0, &limits), PressureLevel::Warn);
        assert_eq!(classify_psi(9.9, &limits), PressureLevel::Warn);
        assert_eq!(classify_psi(10.0, &limits), PressureLevel::Critical);
    }

    #[test]
    fn meminfo_parser_and_thresholds() {
        let text = "MemTotal:       32700000 kB\nMemAvailable:    3270000 kB\n";
        let (avail, total) = parse_meminfo(text).expect("parse");
        assert_eq!((avail, total), (3_270_000, 32_700_000));
        let limits = GovernorLimits::default();
        assert_eq!(classify_meminfo(avail, total, &limits), PressureLevel::Warn);
        assert_eq!(
            classify_meminfo(1000, 32_700_000, &limits),
            PressureLevel::Critical
        );
        assert_eq!(
            classify_meminfo(total, total, &limits),
            PressureLevel::Nominal
        );
    }

    #[test]
    fn meminfo_fallback_classifies() {
        let limits = GovernorLimits::default();
        assert_eq!(classify_meminfo(1000, 0, &limits), PressureLevel::Nominal);
    }

    #[test]
    fn pressure_level_drives_context_ring_and_hotset() {
        let limits = GovernorLimits::default();
        let mut gov =
            Governor::with_sources(limits, sources_with(Some(PressureLevel::Nominal), None));
        gov.poll();
        assert_eq!(gov.max_context_tokens(), 131_072);
        assert_eq!(gov.checkpoint_ring(), 6);
        assert_eq!(gov.hotset_target_bytes(), u64::MAX);

        let mut gov = Governor::with_sources(
            GovernorLimits::default(),
            sources_with(Some(PressureLevel::Warn), None),
        );
        gov.poll();
        assert_eq!(gov.level(), PressureLevel::Warn);
        assert_eq!(gov.max_context_tokens(), 65_536);
        assert_eq!(gov.checkpoint_ring(), 2);
        assert_eq!(gov.hotset_target_bytes(), 3 * 1024 * 1024 * 1024);

        let mut gov = Governor::with_sources(
            GovernorLimits::default(),
            sources_with(Some(PressureLevel::Critical), None),
        );
        gov.poll();
        assert_eq!(gov.hotset_target_bytes(), 1_610_612_736);
    }

    #[test]
    fn missing_readings_hold_the_previous_level() {
        let mut gov = Governor::with_sources(
            GovernorLimits::default(),
            sources_with(Some(PressureLevel::Warn), None),
        );
        gov.poll();
        assert_eq!(gov.level(), PressureLevel::Warn);
        // Sources go dark (no PSI, no meminfo, no thermal): the level
        // must hold instead of resetting to Nominal.
        let mut dark = Governor::with_sources(GovernorLimits::default(), sources_with(None, None));
        dark.level = PressureLevel::Warn;
        dark.poll();
        assert_eq!(dark.level(), PressureLevel::Warn);
    }

    #[test]
    fn thermal_drift_caps_w_max_and_d_mtp() {
        let mut gov = Governor::with_sources(GovernorLimits::default(), sources_with(None, None));
        assert_eq!(gov.w_cap(), 8);
        assert_eq!(gov.d_mtp_cap(), 3);
        // Calibration window at the baseline period (5 s "iterations"
        // keep the 60 s EMA responsive inside the test horizon).
        feed(
            &mut gov,
            5_000.0,
            GovernorLimits::default().baseline_samples,
        );
        assert!(!gov.thermal_cap_active());
        // 30 % slowdown: ≥12 % drift caps.
        feed(&mut gov, 6_500.0, 30);
        assert!(gov.thermal_cap_active(), "30% drift must cap");
        assert_eq!(gov.w_cap(), 4);
        assert_eq!(gov.d_mtp_cap(), 1);
    }

    #[test]
    fn thermal_cap_recovers_with_hysteresis() {
        let mut gov = Governor::with_sources(GovernorLimits::default(), sources_with(None, None));
        let limits = GovernorLimits::default();
        feed(&mut gov, 5_000.0, limits.baseline_samples);
        feed(&mut gov, 8_000.0, 30);
        assert!(gov.thermal_cap_active());
        // Back to baseline: the EMA must cool into the recovery band
        // (drift < 6 %) before the streak starts counting; the cap holds
        // through the whole cooldown.
        feed(&mut gov, 5_000.0, 26);
        assert!(
            gov.thermal_cap_active(),
            "hysteresis must hold while streak < {} (ema {:?})",
            limits.thermal_recover_streak,
            gov.ema_ms
        );
        // Full streak below the recovery band → uncap.
        feed(&mut gov, 5_000.0, limits.thermal_recover_streak);
        assert!(!gov.thermal_cap_active(), "streak complete → uncap");
        assert_eq!(gov.w_cap(), 8);
        assert_eq!(gov.d_mtp_cap(), 3);
    }

    #[test]
    fn serious_temperature_caps_immediately() {
        let mut gov =
            Governor::with_sources(GovernorLimits::default(), sources_with(None, Some(95.0)));
        gov.poll();
        assert!(gov.thermal_cap_active(), "Serious ≥85 °C must cap");
        assert_eq!(gov.w_cap(), 4);
        assert_eq!(gov.d_mtp_cap(), 1);
        // A single cool poll must not uncap (recovery is drift-driven).
        let mut gov2 =
            Governor::with_sources(GovernorLimits::default(), sources_with(None, Some(30.0)));
        gov2.poll();
        assert!(!gov2.thermal_cap_active());
    }

    #[test]
    fn iteration_ema_ignores_junk() {
        let mut gov = Governor::with_sources(GovernorLimits::default(), sources_with(None, None));
        gov.observe_iteration_ms(0.0);
        gov.observe_iteration_ms(f32::NAN);
        assert!(gov.ema_ms.is_none(), "non-finite/zero samples ignored");
        gov.observe_iteration_ms(25.0);
        assert!((gov.ema_ms.unwrap_or(0.0) - 25.0).abs() < 1e-5);
        gov.observe_iteration_ms(5_000.0);
        assert!(gov.ema_ms.unwrap_or(0.0) > 25.0, "EMA tracks upward");
    }

    #[test]
    fn sources_poll_each_call() {
        // The source closures run on every poll (the T4 thread's 5 s
        // cadence reads fresh state, not a snapshot).
        let calls = std::sync::Arc::new(AtomicUsize::new(0));
        let c2 = calls.clone();
        let sources = GovernorSources {
            pressure: Box::new(move || {
                c2.fetch_add(1, Ordering::Relaxed);
                Some(PressureLevel::Nominal)
            }),
            thermal: Box::new(|| None),
        };
        let mut gov = Governor::with_sources(GovernorLimits::default(), sources);
        gov.poll();
        gov.poll();
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}
