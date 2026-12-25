//! Days 13–16 Engram tier end-to-end: the daemon serves with a loaded
//! container whose §4.3 Engram section backs the §6.2 gather — each
//! committed token prefetches real rows (fcntl/madvise), dequantizes
//! them bit-exactly, and stages them into the §2.3 `engram_stage`
//! region the client maps (the harness's observable path).

use std::os::unix::net::UnixStream;
use std::sync::Arc;

use kestrel_convert::{Dtype, Q4m4Tensor, TensorKind, quantize_matrix, write_q4m4_bytes};
use kestrel_core::ModelConfig;
use kestrel_sdk::Client;
use kestrel_shm::transport::ShmRegion;
use kestreld::Daemon;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("kestrel-engram-e2e-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// A container whose Engram section holds 8 rows × 64 real columns
/// (the `for_test` geometry: `d_model` 64, `R` 2, rows 1024 config, but the
/// section carries 8 physical rows).
fn engram_container(cfg: &ModelConfig, dir: &std::path::Path) -> std::path::PathBuf {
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
    let path = dir.join("model.q4m4");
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
fn daemon_gathers_engram_rows_into_the_stage_region() {
    let cfg = ModelConfig::for_test();
    let dir = temp_dir("daemon");
    let path = engram_container(&cfg, &dir);
    let mapping = Arc::new(kestrel_convert::loader::Q4m4Mapping::open(&path).expect("open"));

    let shm_name = format!("/kestrel-engram-e2e-{}", std::process::id());
    let mut daemon = Daemon::new(cfg.clone(), &shm_name, None, dir.clone()).expect("daemon init");
    daemon.attach_engram_mapping(mapping);
    assert_eq!(daemon.engram_errors(), 0, "container must build a source");

    let (client_stream, server_stream) = UnixStream::pair().expect("socketpair");
    let server = std::thread::spawn(move || daemon.serve_one_connection(server_stream));
    let mut client = Client::from_stream(client_stream, cfg.config_hash()).expect("handshake");
    client.open_session(1).expect("open");
    client.append_tokens(1, &[7, 11, 13], true).expect("append");
    let tokens = client.generate(1, 1, 0, 0, 0).expect("generate");
    assert_eq!(tokens.len(), 1);

    client.shutdown().expect("shutdown");
    let serve_result = server.join().expect("server thread");
    assert!(serve_result.expect("serve loop"), "shutdown frame honoured");

    // The client maps the daemon's single mapping: the §2.3
    // `engram_stage` region must hold the staged rows for the committed
    // token (tail = the appended prompt + the generated token).
    let base = client.shm_ptr();
    let region_range = {
        // Region layout is public via the transport constants.
        let off = kestrel_shm::transport::ShmRegion::EngramStage.offset();
        (off, ShmRegion::EngramStage.bytes())
    };
    // Recompute the gather independently: same salted hashes → same rows.
    let container = kestrel_convert::loader::Q4m4Mapping::open(&path).expect("reopen");
    let rows = usize::try_from(container.engram_entry().expect("entry").shape[0]).unwrap_or(0);
    let gram: Vec<u32> = {
        let mut t = vec![7u32, 11, 13];
        t.extend(tokens.iter().copied());
        t.iter().rev().take(3).rev().copied().collect()
    };
    let mut expect = Vec::new();
    for head in 0..cfg.engram_r {
        let hasher = kestrel_shm::transport::NgramIndex::new(2, vec![head as u32]).expect("hasher");
        let key = u64::from(hasher.hash_for(&gram));
        let row = usize::try_from(key % u64::try_from(rows).unwrap_or(1)).unwrap_or(0);
        expect.extend(container.dequant_engram_row(row).expect("row"));
    }
    // Read the region: the staged f32 rows, little-endian.
    let staged: Vec<f32> = expect
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let p = unsafe { base.add(region_range.0 + i * 4) };
            f32::from_le_bytes(unsafe { std::ptr::read_unaligned(p.cast::<[u8; 4]>()) })
        })
        .collect();
    assert_eq!(staged, expect, "engram_stage region must hold the gather");
    let _ = std::fs::remove_dir_all(&dir);
}
