//! §4.3/§6.2 Engram-tier gather (`docs/ARCHITECTURE.md` §12 Days 13–16
//! "Engram tier (`F_RDADVISE`, governor, `engram_fuse`)"): the
//! daemon-side half of the tier.
//!
//! Per committed token the gather turns the §7.2-style n-gram keys into
//! §4.3 table rows: one salted hash per head (`R` =
//! `ModelConfig::engram_r`), each key selects a row of the container's
//! Engram section, the row's byte range is prefetched with the real
//! `fcntl(F_RDADVISE)` syscall (macOS) or the plan's `MADV_WILLNEED`
//! fallback (`Q4m4Mapping::dequant_engram_row` does both), the row is
//! dequantized bit-exactly (Q6A256), and the staged rows land in the
//! §2.3 `engram_stage` region (the GPU-wrapped staging the harness/GPU
//! read) plus the two-CB iteration's argument staging. Off macOS the
//! region write is the observable end-to-end path; on macOS the same
//! rows stage into the `engram_fuse` `CB_B` prologue (§6.3).
//!
//! The per-head salts ride the `NgramIndex` salt mechanism; the real
//! container's salt section (§4.1 "engram geometry + hash salts") is
//! not yet carried by `ModelConfig` — the gather therefore salts heads
//! by index, documented plan drift (see the PR body).

use std::io;
use std::sync::Arc;

use kestrel_convert::loader::Q4m4Mapping;
use kestrel_metal::cpu_ref::StackEngram;
use kestrel_shm::transport::{NgramIndex, ShmRegion, ShmSet};

/// What one gather produced (observability + the bench).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatherStats {
    /// Rows dequantized (with duplicates across heads — the fuse sums
    /// rounds, so duplicates double-count exactly like the GPU kernel).
    pub rows_gathered: usize,
    /// Bytes the row prefetched covered (`F_RDADVISE` range total).
    pub bytes_prefetched: u64,
}

/// The §4.3 Engram source over a loaded container. `None`-safe: a
/// container without an Engram section (or with rows not `d_model`
/// wide) builds nothing and the daemon gathers nothing (fail-open).
pub struct EngramSource {
    mapping: Arc<Q4m4Mapping>,
    rows: usize,
    cols: usize,
    /// One salted hasher per head (§4.3 "per-head salts"; salt = head
    /// index until the container's salt section reaches `ModelConfig`).
    hashers: Vec<NgramIndex>,
}

impl EngramSource {
    /// Build the source over a loaded `.q4m4`, if it carries a usable
    /// Engram section (`rows × d_model`).
    ///
    /// # Errors
    /// Salted-hasher construction failures (allocation).
    pub fn open(
        mapping: Arc<Q4m4Mapping>,
        d_model: usize,
        engram_r: usize,
    ) -> io::Result<Option<Self>> {
        let Some(entry) = mapping.engram_entry() else {
            return Ok(None);
        };
        let rows = usize::try_from(entry.shape[0]).unwrap_or(0);
        let cols = usize::try_from(entry.shape[1]).unwrap_or(0);
        if rows == 0 || cols != d_model.max(1) || engram_r == 0 {
            return Ok(None);
        }
        let mut hashers = Vec::with_capacity(engram_r);
        for head in 0..engram_r {
            // §4.3 salts: one salt per head until the container's salt
            // section ships (documented drift). A 2-slot table is just
            // the hash carrier — the gather never probes it.
            hashers.push(NgramIndex::new(
                2,
                vec![u32::try_from(head).unwrap_or(u32::MAX)],
            )?);
        }
        Ok(Some(Self {
            mapping,
            rows,
            cols,
            hashers,
        }))
    }

    /// Row count of the section.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Gather `R` rows for the token tail: the last 3 committed tokens
    /// (the §7.2 3-gram window) hashed per head, each key mapped into
    /// the section. Every row is prefetched (real syscall) and
    /// dequantized bit-exactly.
    ///
    /// # Errors
    /// Row dequantization/prefetch I/O failures (the caller fails open:
    /// the iteration runs without engram rows).
    pub fn gather(&self, tokens: &[u32]) -> io::Result<(StackEngram, GatherStats)> {
        let mut gram: Vec<u32> = tokens.iter().rev().take(3).rev().copied().collect();
        if gram.is_empty() {
            // No committed context yet: a stable zero key keeps the
            // gather deterministic (row 0) instead of skipping.
            gram.push(0);
        }
        let r = self.hashers.len();
        let mut table = Vec::with_capacity(r * self.cols);
        let mut hashes = Vec::with_capacity(r);
        let mut scales = Vec::with_capacity(r);
        let mut bytes = 0u64;
        for hasher in &self.hashers {
            let key = u64::from(hasher.hash_for(&gram));
            let row = usize::try_from(key % u64::try_from(self.rows).unwrap_or(1)).unwrap_or(0);
            let vec = self
                .mapping
                .dequant_engram_row(row)
                .map_err(|e| io::Error::other(format!("engram row {row}: {e}")))?;
            table.extend_from_slice(&vec);
            // The kernel reads `hashes[r] % rows` — the staged slot IS
            // the row, so the gather writes the slot index directly.
            hashes.push(u32::try_from(hashes.len()).unwrap_or(u32::MAX));
            scales.push(1.0);
            bytes += u64::try_from(self.mapping.engram_row_stride().unwrap_or(0)).unwrap_or(0);
        }
        Ok((
            StackEngram {
                table,
                hashes,
                scales,
            },
            GatherStats {
                rows_gathered: r,
                bytes_prefetched: bytes,
            },
        ))
    }
}

/// Write the staged rows into the §2.3 `engram_stage` region (the
/// GPU-wrapped staging the harness maps). Truncates at the region's
/// fixed size (64 KB holds `R × d_model` f32 for the plan geometry);
/// returns the bytes written.
///
/// # Errors
/// The region is missing from the mapping, or the SHM write fails
/// (never: the region is a mapped span — reported for the caller's
/// fail-open counter).
pub fn write_stage_region(shm: &ShmSet, staged: &[f32]) -> io::Result<usize> {
    let Some(base) = shm.region_ptr(ShmRegion::EngramStage) else {
        return Err(io::Error::other("no engram_stage region"));
    };
    let cap = ShmRegion::EngramStage.bytes();
    let mut bytes: Vec<u8> = staged.iter().flat_map(|f| f.to_le_bytes()).collect();
    bytes.truncate(cap);
    // SAFETY: base..base+bytes.len() is inside the mapped region
    // (truncated above).
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), base, bytes.len());
    }
    Ok(bytes.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_convert::{Dtype, Q4m4Tensor, TensorKind, quantize_matrix, write_q4m4_bytes};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("kestrel-engram-{tag}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    /// A container whose Engram section holds 8 rows × 64 real columns
    /// (the `for_test` geometry: `d_model` 64, `R` 2).
    fn engram_container(cfg: &kestrel_core::ModelConfig) -> std::path::PathBuf {
        // Distinct per call (the temp_dir tag is unique per invocation).
        let rows = 8usize;
        let dim = cfg.engram_dim;
        let data: Vec<f32> = (0..rows)
            .flat_map(|r| {
                (0..256).map(move |i| {
                    if i < dim {
                        ((r * 13 + i * 5) % 23) as f32 / 4.0 - 2.0
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let dir = temp_dir("src");
        let path = dir.join("engram.q4m4");
        std::fs::write(
            &path,
            write_q4m4_bytes(
                cfg,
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
        path
    }

    #[test]
    fn source_refuses_without_section_or_dim_mismatch() {
        let cfg = kestrel_core::ModelConfig::for_test();
        // A dense-only container builds no source.
        let dir = temp_dir("nosec");
        let path = dir.join("dense.q4m4");
        std::fs::write(
            &path,
            write_q4m4_bytes(
                &cfg,
                &[Q4m4Tensor {
                    name: "w".to_string(),
                    kind: TensorKind::Dense,
                    dtype: Dtype::Q4A64,
                    shape: [8, 256],
                    payload: quantize_matrix(&vec![0.0; 8 * 256], 8, 256, Dtype::Q4A64),
                }],
            ),
        )
        .expect("write");
        let mapping = Arc::new(Q4m4Mapping::open(&path).expect("open"));
        assert!(
            EngramSource::open(mapping, cfg.d_model, cfg.engram_r)
                .expect("open")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&dir);

        // A section whose rows are not d_model wide builds no source.
        let path = engram_container(&cfg);
        let mapping = Arc::new(Q4m4Mapping::open(&path).expect("open"));
        assert!(
            EngramSource::open(mapping, cfg.d_model + 8, cfg.engram_r)
                .expect("open")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn gather_maps_keys_to_real_dequanted_rows() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let path = engram_container(&cfg);
        let mapping = Arc::new(Q4m4Mapping::open(&path).expect("open"));
        let source = EngramSource::open(mapping.clone(), cfg.d_model, cfg.engram_r)
            .expect("open")
            .expect("section present");
        assert_eq!(source.rows(), 8);

        let (engram, stats) = source.gather(&[5, 9, 3]).expect("gather");
        assert_eq!(stats.rows_gathered, cfg.engram_r);
        assert!(stats.bytes_prefetched > 0);
        assert_eq!(engram.hashes, (0..cfg.engram_r as u32).collect::<Vec<_>>());
        assert_eq!(engram.scales, vec![1.0; cfg.engram_r]);

        // Every staged row is a real dequantized row of the section
        // (bit-exact), selected by the salted key the gather computed.
        let entry = mapping.engram_entry().expect("entry").clone();
        let whole = mapping
            .section(entry.name_hash)
            .expect("section bytes")
            .to_vec();
        let dq_all = kestrel_convert::dequantize_matrix(&whole, 8, 256, Dtype::Q6A256);
        for r in 0..cfg.engram_r {
            let staged = &engram.table[r * cfg.d_model..(r + 1) * cfg.d_model];
            // Find which row of the container this staged row is, by
            // exact match — the gather's key % rows mapped somewhere.
            let mut found = None;
            for row in 0..8usize {
                if dq_all[row * 256..row * 256 + cfg.d_model] == *staged {
                    found = Some(row);
                    break;
                }
            }
            assert!(found.is_some(), "staged row {r} must be a container row");
        }
        // Deterministic: the same tail gathers the same rows.
        let again = source.gather(&[5, 9, 3]).expect("gather").0;
        assert_eq!(again, engram);
        let _ = std::fs::remove_dir_all(path.parent().expect("parent"));
    }

    #[test]
    fn stage_region_write_lands_in_real_shm() {
        let name = format!("/kestrel-engram-stage-{}", std::process::id());
        let (shm, _fd) =
            kestrel_shm::transport::create_and_unlink_named_with_fd(&name).expect("shm set");
        let staged: Vec<f32> = (0..128).map(|i| i as f32 / 8.0).collect();
        let written = write_stage_region(&shm, &staged).expect("write");
        assert_eq!(written, staged.len() * 4);
        let base = shm.region_ptr(ShmRegion::EngramStage).expect("region");
        // Read the region back through the mapping.
        let back: Vec<f32> = (0..staged.len())
            .map(|i| {
                let p = unsafe { base.add(i * 4) };
                f32::from_le_bytes(unsafe { std::ptr::read_unaligned(p.cast::<[u8; 4]>()) })
            })
            .collect();
        assert_eq!(back, staged);
    }
}
