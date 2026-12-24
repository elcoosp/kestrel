//! Row 1 exit-gate bench (`docs/ARCHITECTURE.md` §12, Days 1–3):
//! "GEMV ≥ 88 GB/s on 4096²". Prints the CPU reference bandwidth
//! everywhere, and the real Metal bandwidth on macOS (where the plan's
//! gate applies). Run with `cargo bench -p kestreld --bench row1_gemv`
//! or `cargo test --benches -p kestreld`.

fn main() {
    let (rows, cols, iters) = (4096, 4096, 8);
    let cpu = kestrel_bench::harness::bench_gemv_gbs(rows, cols, iters);
    println!("gemv_q4a64 CPU reference: {cpu:.2} GB/s ({rows}x{cols}, {iters} iters)");

    #[cfg(target_os = "macos")]
    {
        match kestrel_bench::harness::bench_gemv_gbs_metal(rows, cols, iters) {
            Ok(gbs) => println!(
                "gemv_q4a64 Metal (plane-split T8×256): {gbs:.2} GB/s — gate ≥ 88 GB/s: {}",
                if gbs >= 88.0 { "PASS" } else { "FAIL" }
            ),
            Err(e) => println!("gemv_q4a64 Metal: unavailable: {e}"),
        }
    }
    #[cfg(not(target_os = "macos"))]
    println!(
        "gemv_q4a64 Metal gate: not runnable on this OS; CI's macos job runs \
         kestrel_bench::harness::bench_gemv_gbs_metal for the ≥ 88 GB/s verdict."
    );
}
