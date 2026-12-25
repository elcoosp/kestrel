//! Days 13–16 Engram tier example (`docs/ARCHITECTURE.md` §12): the
//! §4.3 Class-F table through the real seams end-to-end —
//!
//! 1. a synthetic `.q4m4` container with an Engram section is written
//!    and `mmap`-loaded (§4.4),
//! 2. the §6.2 gather salts a committed-token tail per head, prefetched
//!    rows with `fcntl(F_RDADVISE)` (macOS) / `madvise(MADV_WILLNEED)`
//!    and dequantizes them bit-exactly,
//! 3. the staged rows land in the §2.3 `engram_stage` region,
//! 4. the §3.1 governor polls the real pressure/thermal sources and
//!    evicts the hot set with `mincore` + `madvise(MADV_DONTNEED)`.
//!
//! ```sh
//! cargo run -p kestreld --example engram_tier
//! ```

use std::sync::Arc;

use kestrel_convert::{Dtype, Q4m4Tensor, TensorKind, quantize_matrix, write_q4m4_bytes};
use kestrel_core::ModelConfig;
use kestreld::engram::{EngramSource, write_stage_region};
use kestreld::governor::{Governor, GovernorLimits, PressureLevel};

fn main() {
    let cfg = ModelConfig::for_test();

    // 1. Container + no-copy loader (§4.1/§4.4).
    let dir = std::env::temp_dir().join(format!("kestrel-engram-example-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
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
    let mapping = Arc::new(kestrel_convert::loader::Q4m4Mapping::open(&path).expect("open"));
    // §4.3: the Class-F table is MADV_RANDOM-advised and never GPU-mapped.
    println!(
        "MADV_RANDOM advised on {} Engram section(s)",
        mapping.advise_engram_random().expect("madvise")
    );

    // 2. The §6.2 gather over a committed-token tail.
    let source = EngramSource::open(mapping.clone(), cfg.d_model, cfg.engram_r)
        .expect("source open")
        .expect("container carries an Engram section");
    let tail = vec![7u32, 11, 13];
    let (staged, stats) = source.gather(&tail).expect("gather");
    println!(
        "gather: tail {tail:?} → {} rows, {} bytes prefetched (fcntl(F_RDADVISE)/MADV_WILLNEED)",
        stats.rows_gathered, stats.bytes_prefetched
    );
    println!(
        "staged row 0 head: {:?}…",
        &staged.table[..staged.table.len().min(4)]
    );

    // 3. The §2.3 engram_stage region write (the harness/GPU's view).
    let (shm, _fd) =
        kestrel_shm::transport::create_and_unlink_named_with_fd("/kestrel-engram-example")
            .expect("shm set");
    let written = write_stage_region(&shm, &staged.table).expect("region write");
    println!("engram_stage region: wrote {written} bytes");

    // 4. The §3.1 governor: real pressure/thermal sources + the hot-set
    // eviction path (Nominal here — a WARN level would evict to ≤3 GB).
    let mut governor = Governor::new(GovernorLimits::default());
    let level = governor.poll();
    println!(
        "governor: level {level:?}, w_cap {}, d_mtp_cap {}, hotset target {}",
        governor.w_cap(),
        governor.d_mtp_cap(),
        match governor.hotset_target_bytes() {
            u64::MAX => "none (nominal)".to_string(),
            bytes => format!("{} GiB", bytes / (1024 * 1024 * 1024)),
        }
    );
    if level.worse_than(PressureLevel::Nominal) {
        let evicted = mapping
            .evict_engram_hotset(governor.hotset_target_bytes())
            .expect("evict");
        println!("evicted {evicted} bytes of the hot set");
    } else {
        let residency = mapping.engram_resident_pages().expect("mincore");
        println!(
            "hot set: {}/{} pages resident (mincore)",
            residency.resident_pages, residency.total_pages
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
