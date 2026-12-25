//! Row 13–16 exit-gate bench (`docs/ARCHITECTURE.md` §12, Days 13–16):
//! "gap-thread p99 <300 µs". The gap thread's engram work is the §6.2
//! gather — salted keys over the committed-token tail, real row
//! prefetch (`fcntl(F_RDADVISE)`/`madvise`), Q6A256 dequant, and the
//! §2.3 region staging. This bench measures the whole gather per
//! committed token over a real mapped container.

use std::time::Instant;

use kestrel_convert::{Dtype, Q4m4Tensor, TensorKind, quantize_matrix, write_q4m4_bytes};
use kestrel_core::ModelConfig;
use kestreld::engram::EngramSource;
use std::sync::Arc;

const ITERS: usize = 2_000;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    let cfg = ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-engram-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    // 4096 rows × 64 columns (a realistic small section; the plan's
    // 10.0M-row table only scales the row count, not the per-gather
    // work: R salted hashes + R row prefetches + dequants).
    let (rows, dim) = (4096usize, cfg.engram_dim);
    let data: Vec<f32> = (0..rows)
        .flat_map(|r| {
            (0..256).map(move |i| {
                if i < dim {
                    ((r * 17 + i * 3) % 31) as f32 / 6.0 - 2.5
                } else {
                    0.0
                }
            })
        })
        .collect();
    let path = dir.join("engram.q4m4");
    std::fs::write(
        &path,
        write_q4m4_bytes(
            &cfg,
            &[Q4m4Tensor {
                name: "engram.table".to_string(),
                kind: TensorKind::Engram,
                dtype: Dtype::Q6A256,
                shape: [
                    u32::try_from(rows).unwrap_or(u32::MAX),
                    u32::try_from(dim).unwrap_or(u32::MAX),
                ],
                payload: quantize_matrix(&data, rows, 256, Dtype::Q6A256),
            }],
        ),
    )
    .expect("write container");
    let mapping =
        Arc::new(kestrel_convert::loader::Q4m4Mapping::open(&path).expect("open mapping"));
    let source = EngramSource::open(mapping, cfg.d_model, cfg.engram_r)
        .expect("source open")
        .expect("engram section");

    let mut samples = Vec::with_capacity(ITERS);
    for i in 0..ITERS {
        // The committed-token tail the gap thread hashes (3-gram).
        let tail = vec![
            (i % 509) as u32,
            ((i * 7 + 1) % 511) as u32,
            ((i * 13 + 5) % 512) as u32,
        ];
        let t0 = Instant::now();
        let (staged, stats) = source.gather(&tail).expect("gather");
        let _ = staged.table.len();
        samples.push(t0.elapsed().as_nanos());
        assert_eq!(stats.rows_gathered, cfg.engram_r);
    }
    samples.sort_unstable();
    println!(
        "engram gather ({} rows × {} cols, R={}): p50 {:.3} µs, p99 {:.3} µs, max {:.3} µs — gate p99 < 300 µs: {}",
        rows,
        dim,
        cfg.engram_r,
        percent(&samples, 0.50),
        percent(&samples, 0.99),
        percent(&samples, 1.0),
        if percent(&samples, 0.99) < 300.0 {
            "PASS"
        } else {
            "FAIL"
        }
    );
    let _ = std::fs::remove_dir_all(&dir);
}
