//! kestrel-bench: Benchmarking suite.
//! # Purpose
//! Benchmarking tools and metrics for evaluating the kestrel runtime performance.

//! # Benchmarking Suite
//!
//! Provides benchmarking tools and metrics for evaluating the kestrel runtime performance.

use std::time::{Duration, Instant};

/// Measures the execution time of a function.
pub fn measure_time<T, F>(f: F) -> (T, Duration)
where
    F: FnOnce() -> T,
{
    let start = Instant::now();
    let result = f();
    let elapsed = start.elapsed();
    (result, elapsed)
}

/// Measures the throughput of iterations per second.
/// With `iterations == 0` returns `(R::default(), 0.0)` without calling `f`
/// (previously the zero case was inconsistent across helpers).
#[must_use]
pub fn measure_throughput<F, R>(iterations: u64, f: F) -> (R, f64)
where
    F: Fn() -> R,
    R: Default,
{
    if iterations == 0 {
        return (R::default(), 0.0);
    }
    let start = Instant::now();
    let mut result = R::default();
    for _ in 0..iterations {
        result = std::hint::black_box(f());
    }
    let seconds = start.elapsed().as_secs_f64();
    let throughput = if seconds > 0.0 {
        iterations as f64 / seconds
    } else {
        f64::MAX
    };
    (result, throughput)
}

/// Benchmarks a function over multiple runs and returns average time.
///
/// Runs one untimed warmup call first (so `f` executes `iterations + 1`
/// times when `iterations > 0`), accumulates sum/min/max incrementally
/// without retaining every sample time, and `black_box`es each result so
/// the compiler cannot elide the work. With `iterations == 0` returns
/// zeros (no NaN; previously `0/0` produced NaN avg/throughput and the
/// `try_into().unwrap()` capacity conversion could panic).
///
/// `results` still retains one value per iteration for API compatibility;
/// prefer [`measure_throughput`] for large iteration counts.
#[must_use]
pub fn benchmark_function<F, R>(name: &str, iterations: u64, f: F) -> BenchmarkResult<R>
where
    F: Fn() -> R,
    R: Default + std::fmt::Debug,
{
    // Saturating capacity: absurd counts must not abort the process.
    let capacity = usize::try_from(iterations)
        .unwrap_or(usize::MAX)
        .min(1 << 20);
    let mut results: Vec<R> = Vec::with_capacity(capacity);
    if iterations == 0 {
        return BenchmarkResult {
            name: name.to_string(),
            iterations,
            avg_time: 0.0,
            min_time: 0.0,
            max_time: 0.0,
            throughput: 0.0,
            results,
        };
    }
    let _ = std::hint::black_box(f()); // warmup, untimed
    let mut sum = 0.0f64;
    let mut min_time = f64::INFINITY;
    let mut max_time = 0.0f64;
    for _ in 0..iterations {
        let start = Instant::now();
        let result = std::hint::black_box(f());
        let elapsed = start.elapsed().as_secs_f64();
        sum += elapsed;
        min_time = min_time.min(elapsed);
        max_time = max_time.max(elapsed);
        results.push(result);
    }
    if !min_time.is_finite() {
        min_time = 0.0;
    }
    let avg_time = sum / iterations as f64;
    let throughput = if avg_time > 0.0 {
        iterations as f64 / avg_time
    } else {
        0.0
    };
    BenchmarkResult {
        name: name.to_string(),
        iterations,
        avg_time,
        min_time,
        max_time,
        throughput,
        results,
    }
}

/// Benchmark result containing timing and throughput metrics.
#[derive(Debug, Clone)]
pub struct BenchmarkResult<R> {
    /// Name of the benchmarked function
    pub name: String,
    /// Number of iterations
    pub iterations: u64,
    /// Average execution time in seconds
    pub avg_time: f64,
    /// Minimum single-iteration time in seconds
    pub min_time: f64,
    /// Maximum single-iteration time in seconds
    pub max_time: f64,
    /// Throughput in iterations per second
    pub throughput: f64,
    /// Individual results from each iteration
    pub results: Vec<R>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_measure_time() {
        let (result, duration) = measure_time(|| {
            std::thread::sleep(Duration::from_millis(10));
            42
        });
        assert_eq!(result, 42);
        assert!(duration.as_millis() >= 10);
    }

    #[test]
    fn test_measure_throughput() {
        let (result, throughput) = measure_throughput(100, || 42u64);
        assert_eq!(result, 42);
        assert!(throughput > 0.0);
    }

    #[test]
    fn test_benchmark_function() {
        let result = benchmark_function("test", 10, || -> u32 { 42 });
        assert_eq!(result.name, "test");
        assert_eq!(result.iterations, 10);
        assert!(result.avg_time > 0.0);
        assert!(result.throughput > 0.0);
        assert_eq!(result.results.len(), 10);
        assert!(result.min_time <= result.avg_time);
        assert!(result.max_time >= result.avg_time);
    }

    #[test]
    fn test_benchmark_zero_iterations_no_nan() {
        let result = benchmark_function("z", 0, || -> u32 { 42 });
        assert_eq!(result.avg_time, 0.0);
        assert_eq!(result.throughput, 0.0);
        assert_eq!(result.results.len(), 0);
        let (value, throughput) = measure_throughput(0, || 42u64);
        assert_eq!(value, 0); // f is never called at 0 iterations
        assert_eq!(throughput, 0.0);
    }
}

/// Concrete harnesses over the real kernels (CPU references):
/// quantized GEMV bandwidth, GDN decode token rate, tokenizer
/// throughput, dense-vs-sparse rollback cost, RSS, and a TTFT proxy
/// (one GEMV-dominated first-token step). All return plain numbers so
/// callers (tests, `kestrel-bench` binaries, CI) can assert sanity.
pub mod harness {
    use std::time::Instant;

    use kestrel_convert::{Dtype, gemv_tiled, quantize_matrix, tiled_bytes};
    use kestrel_core::{
        ChaCha12State, GdnGeom, GdnInput, ModelConfig, Snapshot, Tier, delta_rule_step,
    };

    fn fill_pattern(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (i as u64).wrapping_mul(2_654_435_761);
                let x = (h >> 40) as f32 / 16_777_216.0;
                (x - 0.5) * seed
            })
            .collect()
    }

    /// Effective weight-streaming bandwidth of the tiled Q4A64 GEMV
    /// in GB/s over `iters` runs. Returns 0.0 for degenerate shapes.
    #[must_use]
    pub fn bench_gemv_gbs(rows: usize, cols: usize, iters: usize) -> f64 {
        if rows == 0 || cols == 0 || iters == 0 {
            return 0.0;
        }
        let weights = quantize_matrix(&fill_pattern(rows * cols, 0.2), rows, cols, Dtype::Q4A64);
        let x = fill_pattern(cols, 0.2);
        let bytes = tiled_bytes(rows, cols, Dtype::Q4A64) as f64 * iters as f64;
        let start = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            let out = gemv_tiled(&weights, rows, cols, Dtype::Q4A64, &x);
            acc += std::hint::black_box(out[0]);
        }
        let secs = start.elapsed().as_secs_f64();
        if secs <= 0.0 || !acc.is_finite() {
            return 0.0;
        }
        bytes / secs / 1e9
    }

    /// Days 1–3 exit-gate harness (`docs/ARCHITECTURE.md` §12): GEMV
    /// bandwidth through the **real Metal path** — quantized tile bytes
    /// streamed per second at `[rows × cols]` via
    /// `MetalRuntime::dispatch_gemv_q4a64`, including the one-time
    /// pipeline compile in a warmup dispatch. The plan gate is
    /// ≥ 88 GB/s on 4096² Apple Silicon; on hosts without a Metal
    /// device this returns an `Err` (never a simulated number).
    ///
    /// # Errors
    /// The Metal runtime error string when no device/pipeline exists.
    #[cfg(target_os = "macos")]
    pub fn bench_gemv_gbs_metal(rows: usize, cols: usize, iters: usize) -> Result<f64, String> {
        if rows == 0 || cols == 0 || iters == 0 {
            return Ok(0.0);
        }
        let rt = kestrel_metal::MetalRuntime::new().map_err(|e| e.to_string())?;
        let weights = quantize_matrix(&fill_pattern(rows * cols, 0.2), rows, cols, Dtype::Q4A64);
        let x = fill_pattern(cols, 0.2);
        // Warmup: shader compile + pipeline cache.
        rt.dispatch_gemv_q4a64(&weights, rows, cols, &x)
            .map_err(|e| e.to_string())?;
        let bytes = tiled_bytes(rows, cols, Dtype::Q4A64) as f64 * iters as f64;
        let start = Instant::now();
        let mut acc = 0.0f32;
        for _ in 0..iters {
            let out = rt
                .dispatch_gemv_q4a64(&weights, rows, cols, &x)
                .map_err(|e| e.to_string())?;
            acc += std::hint::black_box(out[0]);
        }
        let secs = start.elapsed().as_secs_f64();
        if secs <= 0.0 || !acc.is_finite() {
            return Ok(0.0);
        }
        Ok(bytes / secs / 1e9)
    }

    /// Time-to-first-token proxy: one cold GEMV step in milliseconds.
    #[must_use]
    pub fn bench_ttft_ms(rows: usize, cols: usize) -> f64 {
        if rows == 0 || cols == 0 {
            return 0.0;
        }
        let weights = quantize_matrix(&fill_pattern(rows * cols, 0.2), rows, cols, Dtype::Q4A64);
        let x = fill_pattern(cols, 0.2);
        let start = Instant::now();
        let out = gemv_tiled(&weights, rows, cols, Dtype::Q4A64, &x);
        std::hint::black_box(&out);
        start.elapsed().as_secs_f64() * 1000.0
    }

    /// GDN delta-rule decode rate (tokens/sec) for the given config.
    #[must_use]
    pub fn bench_gdn_tok_s(config: &ModelConfig, steps: usize) -> f64 {
        if steps == 0 {
            return 0.0;
        }
        let geom = GdnGeom::from_config(config);
        let mut state = vec![0.0f32; geom.state_elems()];
        let qk = geom.qk_heads * geom.head_dim;
        let v = geom.v_heads * geom.head_dim;
        let input = GdnInput {
            q: fill_pattern(qk, 0.2),
            k: fill_pattern(qk, 0.2),
            v: fill_pattern(v, 0.2),
            beta: vec![0.5; geom.v_heads],
            alpha: vec![0.95; geom.v_heads],
        };
        let _ = delta_rule_step(&mut state, &geom, &std::hint::black_box(input.clone()));
        let start = Instant::now();
        for _ in 0..steps {
            let out = delta_rule_step(&mut state, &geom, &input);
            std::hint::black_box(&out);
        }
        let secs = start.elapsed().as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            steps as f64 / secs
        }
    }

    /// Lexical tokenizer throughput in characters/sec.
    #[must_use]
    pub fn bench_tokenizer_chars_s(text: &str, iters: usize) -> f64 {
        if text.is_empty() || iters == 0 {
            return 0.0;
        }
        let tok = kestrel_tokenizer::Tokenizer::new(151_936, false);
        let start = Instant::now();
        let mut total = 0usize;
        for _ in 0..iters {
            total = total.wrapping_add(std::hint::black_box(tok.tokenize(text).tokens.len()));
        }
        std::hint::black_box(total);
        let secs = start.elapsed().as_secs_f64();
        if secs <= 0.0 {
            0.0
        } else {
            (text.len() * iters) as f64 / secs
        }
    }

    /// Rollback cost in ms/op. `dense=true` streams every element;
    /// `dense=false` applies only the changed `frac` fraction (sparse).
    #[must_use]
    pub fn bench_rollback_ms(elems: usize, frac: f64, dense: bool, iters: usize) -> f64 {
        if elems == 0 || iters == 0 {
            return 0.0;
        }
        let mut snap = Snapshot::new_sized(1, elems, Tier::T2);
        snap.config_hash = [7u8; 32];
        let changed = ((elems as f64) * frac) as usize;
        let total = {
            let start = Instant::now();
            for _ in 0..iters {
                if dense {
                    snap.accumulate_replay(
                        vec![0.001; elems],
                        Vec::new(),
                        0,
                        0,
                        ChaCha12State::default(),
                        [7u8; 32],
                    );
                } else {
                    let pairs: Vec<(u32, f32)> = (0..changed)
                        .map(|i| (u32::try_from(i).unwrap_or(u32::MAX), 0.001))
                        .collect();
                    snap.accumulate_replay_sparse(
                        pairs,
                        Vec::new(),
                        0,
                        0,
                        ChaCha12State::default(),
                        [7u8; 32],
                    );
                }
                // Timing includes replay accumulation + rollback (the
                // end-to-end caller cost); sparse setup is O(changed).
                let _ = std::hint::black_box(snap.rollback_with_replay());
            }
            start.elapsed().as_secs_f64() * 1000.0
        };
        total / iters as f64
    }

    /// Peak RSS in bytes (`ru_maxrss`; KiB on Linux, bytes elsewhere).
    #[must_use]
    pub fn rss_bytes() -> u64 {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: usage points to valid writable storage; RUSAGE_SELF.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        if rc != 0 {
            return 0;
        }
        // SAFETY: getrusage initialized the struct on success.
        let usage = unsafe { usage.assume_init() };
        #[cfg(target_os = "linux")]
        {
            u64::try_from(usage.ru_maxrss).unwrap_or(0) * 1024
        }
        #[cfg(not(target_os = "linux"))]
        {
            u64::try_from(usage.ru_maxrss).unwrap_or(0)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gemv_bandwidth_sane() {
            let gbs = bench_gemv_gbs(512, 512, 4);
            assert!(gbs.is_finite() && gbs > 0.0, "gemv GB/s = {gbs}");
            assert!(bench_ttft_ms(512, 512) > 0.0);
            assert_eq!(bench_gemv_gbs(0, 512, 4), 0.0);
        }

        #[test]
        fn gdn_tok_s_sane() {
            let cfg = ModelConfig::for_test();
            let tps = bench_gdn_tok_s(&cfg, 8);
            assert!(tps.is_finite() && tps > 0.0, "gdn tok/s = {tps}");
        }

        #[test]
        fn tokenizer_throughput_sane() {
            let cps = bench_tokenizer_chars_s("hello world 123.45 don't stop", 16);
            assert!(cps.is_finite() && cps > 0.0, "chars/s = {cps}");
        }

        #[test]
        fn rollback_dense_vs_sparse() {
            let elems = 200_000;
            let dense_ms = bench_rollback_ms(elems, 1.0, true, 3);
            let sparse_ms = bench_rollback_ms(elems, 0.001, false, 3);
            assert!(dense_ms.is_finite() && dense_ms > 0.0);
            assert!(sparse_ms.is_finite() && sparse_ms > 0.0);
            assert!(
                sparse_ms < dense_ms,
                "sparse ({sparse_ms} ms) must beat dense ({dense_ms} ms) at 0.1% changed"
            );
        }

        #[test]
        fn rss_nonzero() {
            assert!(rss_bytes() > 0, "ru_maxrss must report resident size");
        }
    }
}

/// The §12 Days 29–30 final-benchmark row's pure measurement half:
/// the benchmark protocol's corpora + report types, the head-to-head
/// gate ("**≥1.25× … vs latest oMLX … with 0 swapouts, or written
/// per-kernel gap analysis**"), the real spawned-process baseline
/// legs, the `powermetrics` tokens/J sampler, and the written
/// per-block gap analysis. `kestreld::final_bench` is the
/// daemon-driving half that fills the report from the real serving
/// path.
pub mod final_bench;

/// The §12 Days 13–16 soak's measurement half: the RSS/swap sampler,
/// the gate evaluation ("**soak: 0 swapouts, RSS ≤28 GB**"), and the
/// report the overnight run leaves behind. The operational half —
/// driving the daemon under real agent load for the plan's 10 hours —
/// is `kestreld`'s `soak` example; on this host the gate quantities
/// the sampler reads are `/proc/self/status` (`VmRSS`, `VmSwap`).
pub mod soak {
    /// §12 exit gate: the soak's resident ceiling ("RSS ≤28 GB"; the
    /// §11.4 model puts the daemon's peak at ≈27.1 GB).
    pub const RSS_GATE_BYTES: u64 = 28 * 1024 * 1024 * 1024;

    /// One periodic memory sample. `swap_bytes > 0` anywhere is a
    /// swapout — the gate's zero-swapouts clause fails the run.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct SoakSample {
        /// Seconds since the soak started.
        pub elapsed_secs: f64,
        /// Current resident set (Linux `VmRSS`; `ru_maxrss` peak
        /// elsewhere).
        pub rss_bytes: u64,
        /// Currently swapped-out bytes (Linux `VmSwap`; 0 where the
        /// platform reports none).
        pub swap_bytes: u64,
    }

    /// What the soak run produced, and whether the row's exit gate
    /// holds over it.
    #[derive(Debug, Clone, PartialEq)]
    pub struct SoakReport {
        /// Wall seconds the soak ran.
        pub duration_secs: f64,
        /// Samples taken (`duration_secs / sample_interval`, ≥ 1).
        pub samples: u32,
        /// Smallest observed RSS.
        pub rss_min_bytes: u64,
        /// Largest observed RSS — the quantity the RSS gate binds.
        pub rss_max_bytes: u64,
        /// Mean RSS.
        pub rss_mean_bytes: u64,
        /// Largest observed swap (0 = no swapouts observed).
        pub swap_max_bytes: u64,
        /// Committed tokens the workload produced over the run (the
        /// throughput the report pairs with the memory gate).
        pub tokens_committed: u64,
        /// Mean decode throughput (committed tokens / wall seconds).
        pub tok_s: f64,
        /// **The §12 exit gate:** 0 swapouts **and** RSS ≤
        /// [`RSS_GATE_BYTES`] throughout.
        pub gate_pass: bool,
    }

    /// Read one memory sample. Linux parses `/proc/self/status`
    /// (`VmRSS`/`VmSwap`, KiB units); any other platform (and any
    /// read failure) falls back to the `ru_maxrss` peak with 0 swap,
    /// documented as such in the report's semantics.
    #[must_use]
    pub fn sample_memory(elapsed_secs: f64) -> SoakSample {
        #[cfg(target_os = "linux")]
        {
            if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
                let rss = read_status_kib(&status, "VmRSS:");
                let swap = read_status_kib(&status, "VmSwap:");
                if let (Some(rss), Some(swap)) = (rss, swap) {
                    return SoakSample {
                        elapsed_secs,
                        rss_bytes: rss.saturating_mul(1024),
                        swap_bytes: swap.saturating_mul(1024),
                    };
                }
            }
        }
        SoakSample {
            elapsed_secs,
            rss_bytes: crate::harness::rss_bytes(),
            swap_bytes: 0,
        }
    }

    /// Pull one `field: <KiB> kB` value out of a `/proc` status file.
    #[cfg(target_os = "linux")]
    fn read_status_kib(status: &str, field: &str) -> Option<u64> {
        status.lines().find_map(|line| {
            let rest = line.strip_prefix(field)?;
            rest.split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
        })
    }

    /// Fold one sample into the running aggregates.
    #[derive(Debug)]
    pub struct SoakRecorder {
        started: std::time::Instant,
        samples: u32,
        rss_min: u64,
        rss_max: u64,
        rss_sum: u128,
        swap_max: u64,
        tokens: u64,
    }

    impl Default for SoakRecorder {
        fn default() -> Self {
            Self::new()
        }
    }

    impl SoakRecorder {
        /// Start recording at now.
        #[must_use]
        pub fn new() -> Self {
            Self {
                started: std::time::Instant::now(),
                samples: 0,
                rss_min: u64::MAX,
                rss_max: 0,
                rss_sum: 0,
                swap_max: 0,
                tokens: 0,
            }
        }

        /// Seconds elapsed since the soak started.
        #[must_use]
        pub fn elapsed_secs(&self) -> f64 {
            self.started.elapsed().as_secs_f64()
        }

        /// Take one sample now and fold it in.
        pub fn sample(&mut self) -> SoakSample {
            let s = sample_memory(self.elapsed_secs());
            self.samples += 1;
            self.rss_min = self.rss_min.min(s.rss_bytes);
            self.rss_max = self.rss_max.max(s.rss_bytes);
            self.rss_sum += u128::from(s.rss_bytes);
            self.swap_max = self.swap_max.max(s.swap_bytes);
            s
        }

        /// Add a generate round's committed tokens to the throughput
        /// tally.
        pub fn add_tokens(&mut self, committed: usize) {
            self.tokens += committed as u64;
        }

        /// Finish the run: compute the report and evaluate the §12
        /// exit gate (0 swapouts, RSS ≤ [`RSS_GATE_BYTES`]).
        #[must_use]
        pub fn finish(&self) -> SoakReport {
            let rss_mean = if self.samples == 0 {
                0
            } else {
                u64::try_from(self.rss_sum / u128::from(self.samples)).unwrap_or(u64::MAX)
            };
            let duration = self.elapsed_secs();
            SoakReport {
                duration_secs: duration,
                samples: self.samples,
                rss_min_bytes: if self.samples == 0 { 0 } else { self.rss_min },
                rss_max_bytes: self.rss_max,
                rss_mean_bytes: rss_mean,
                swap_max_bytes: self.swap_max,
                tokens_committed: self.tokens,
                tok_s: if duration > 0.0 {
                    self.tokens as f64 / duration
                } else {
                    0.0
                },
                gate_pass: self.swap_max == 0 && self.rss_max <= RSS_GATE_BYTES,
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn gate_binds_rss_and_swap() {
            // A run inside the gate passes.
            let mut rec = SoakRecorder::new();
            rec.sample();
            rec.add_tokens(128);
            let report = rec.finish();
            assert!(report.gate_pass, "no swap, tiny RSS: {report:?}");
            assert!(report.tok_s > 0.0);
            assert!(report.samples >= 1);
        }

        #[test]
        fn swapouts_fail_the_gate() {
            // Simulate a swapout by folding a sample by hand: the
            // recorder's fold is what the gate reads.
            let mut rec = SoakRecorder::new();
            let swapped = SoakSample {
                elapsed_secs: 1.0,
                rss_bytes: 1024,
                swap_bytes: 4096,
            };
            rec.samples += 1;
            rec.rss_min = rec.rss_min.min(swapped.rss_bytes);
            rec.rss_max = rec.rss_max.max(swapped.rss_bytes);
            rec.rss_sum += u128::from(swapped.rss_bytes);
            rec.swap_max = rec.swap_max.max(swapped.swap_bytes);
            let report = rec.finish();
            assert!(!report.gate_pass, "any swapout fails: {report:?}");
            assert_eq!(report.swap_max_bytes, 4096);
        }

        #[test]
        fn over_rss_gate_fails() {
            let mut rec = SoakRecorder::new();
            let huge = SoakSample {
                elapsed_secs: 1.0,
                rss_bytes: RSS_GATE_BYTES + 1,
                swap_bytes: 0,
            };
            rec.samples += 1;
            rec.rss_min = rec.rss_min.min(huge.rss_bytes);
            rec.rss_max = rec.rss_max.max(huge.rss_bytes);
            rec.rss_sum += u128::from(huge.rss_bytes);
            let report = rec.finish();
            assert!(!report.gate_pass, "RSS over the gate fails: {report:?}");
            assert_eq!(report.rss_max_bytes, RSS_GATE_BYTES + 1);
        }

        #[test]
        fn sampler_reads_this_host() {
            let s = sample_memory(0.5);
            assert!((s.elapsed_secs - 0.5).abs() < 1.0);
            assert!(s.rss_bytes > 0, "this host must report resident size");
        }
    }
}
