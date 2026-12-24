//! `.q4m4` no-copy loader walkthrough (§4.4): write a sample container,
//! memory-map it read-only, list the validated 16 KB-aligned sections,
//! read one section zero-copy, `MADV_RANDOM` the Engram section, and
//! parse the config. Runs on any POSIX host; on macOS the same mapping
//! backs `MetalRuntime::load_q4m4` no-copy `MTLBuffer`s.
//!
//! Run: `cargo run --example load_q4m4 -p kestrel-convert`

use std::path::PathBuf;

use kestrel_convert::loader::Q4m4Mapping;
use kestrel_convert::{Dtype, Q4m4Tensor, TensorKind, quantize_matrix, write_q4m4_bytes};

fn main() {
    let cfg = kestrel_core::ModelConfig::for_test();
    let dir = std::env::temp_dir().join(format!("kestrel-load-demo-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path: PathBuf = dir.join("demo.q4m4");

    let weights: Vec<f32> = (0..8 * 256)
        .map(|i| ((i % 89) as f32 - 44.0) / 23.0)
        .collect();
    let engram: Vec<f32> = (0..8 * 256)
        .map(|i| ((i % 31) as f32 - 15.0) / 7.0)
        .collect();
    let image = write_q4m4_bytes(
        &cfg,
        &[
            Q4m4Tensor {
                name: "layers.0.mlp.gate".to_string(),
                kind: TensorKind::Dense,
                dtype: Dtype::Q4A64,
                shape: [8, 256],
                payload: quantize_matrix(&weights, 8, 256, Dtype::Q4A64),
            },
            Q4m4Tensor {
                name: "engram.table".to_string(),
                kind: TensorKind::Engram,
                dtype: Dtype::Q6A256,
                shape: [8, 256],
                payload: quantize_matrix(&engram, 8, 256, Dtype::Q6A256),
            },
        ],
    );
    std::fs::write(&path, &image).expect("write demo.q4m4");

    let mapping = Q4m4Mapping::open(&path).expect("open + validate .q4m4");
    println!(
        "mapped {} bytes; flags = {:#x}; config hash = {}",
        mapping.as_slice().len(),
        mapping.flags(),
        hex(&mapping.config_hash()[..8]),
    );
    for e in mapping.entries() {
        println!(
            "section {:#018x} kind {:?} dtype {:?} off {} len {} shape {}x{}",
            e.name_hash, e.kind, e.dtype, e.offset, e.len, e.shape[0], e.shape[1],
        );
    }
    let dense = &mapping.entries()[0];
    let view = mapping.section(dense.name_hash).expect("dense section");
    println!(
        "zero-copy view of first section: {} bytes, first tile byte {:#04x}",
        view.len(),
        view[0],
    );
    let advised = mapping.advise_engram_random().expect("madvise");
    println!("MADV_RANDOM advised on {advised} Engram section(s)");
    let (parsed_cfg, tensors) = mapping.parse().expect("parse");
    println!(
        "in-place parse: config hash match = {}, tensors = {}",
        parsed_cfg.config_hash() == *mapping.config_hash(),
        tensors.len(),
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(bytes.len() * 2), |mut out, b| {
            let _ = write!(out, "{b:02x}");
            out
        })
}
