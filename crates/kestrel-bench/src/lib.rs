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
pub fn measure_throughput<F, R>(iterations: u64, f: F) -> (R, f64)
where
    F: Fn() -> R,
    R: Default,
{
    let start = Instant::now();
    let result = (0..iterations).map(|_| f()).last();
    let elapsed = start.elapsed();
    let seconds = elapsed.as_secs_f64();
    let throughput = if seconds > 0.0 {
        iterations as f64 / seconds
    } else {
        f64::MAX
    };
    (result.unwrap_or_default(), throughput)
}

/// Benchmarks a function over multiple runs and returns average time.
pub fn benchmark_function<F, R>(name: &str, iterations: u64, f: F) -> BenchmarkResult<R>
where
    F: Fn() -> R,
    R: Default + std::fmt::Debug,
{
    let capacity: usize = iterations.try_into().unwrap();
    let mut times: Vec<f64> = Vec::with_capacity(capacity);
    let mut results: Vec<R> = Vec::with_capacity(capacity);

    for _ in 0..iterations {
        let start = Instant::now();
        let result = f();
        let elapsed = start.elapsed();
        times.push(elapsed.as_secs_f64());
        results.push(result);
    }

    let avg_time: f64 = times.iter().sum::<f64>() / times.len() as f64;
    let throughput = iterations as f64 / avg_time;

    BenchmarkResult {
        name: name.to_string(),
        iterations,
        avg_time,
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
    }
}