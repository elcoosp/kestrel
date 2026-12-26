//! Days 27–28 slice 2 demo (`docs/ARCHITECTURE.md` §12 row "27–28",
//! §3.1 profiles + §4.5 turbo pass): the converter's launch profiles
//! end to end — solve a tensor list for each §3.1 profile, write the
//! turbo output with its §4.1 bit2 flags word, and read the profile
//! back off the container the way the daemon's launch check does.
//!
//! ```sh
//! cargo run -p kestrel-convert --example turbo_profile
//! ```

use kestrel_convert::{
    Dtype, Profile, Q4m4Tensor, SolverTensor, TensorKind, parse_q4m4, quantize_matrix,
    solve_precision_ranked, tiled_bytes, write_q4m4_bytes_profile,
};
use kestrel_core::ModelConfig;

fn main() {
    let cfg = ModelConfig::for_test();
    // A §4.5-shaped slice: router, lm_head, dense, two routed experts
    // (one measurably hotter), shared expert.
    let tensors = [
        SolverTensor {
            kind: TensorKind::Router,
            rows: 256,
            cols: 256,
        },
        SolverTensor {
            kind: TensorKind::LmHead,
            rows: 256,
            cols: 256,
        },
        SolverTensor {
            kind: TensorKind::Dense,
            rows: 256,
            cols: 256,
        },
        SolverTensor {
            kind: TensorKind::RoutedExpert,
            rows: 256,
            cols: 256,
        },
        SolverTensor {
            kind: TensorKind::RoutedExpert,
            rows: 256,
            cols: 256,
        },
        SolverTensor {
            kind: TensorKind::SharedExpert,
            rows: 256,
            cols: 256,
        },
    ];
    let freq = [0.0, 0.0, 0.0, 0.92, 0.08, 0.0];
    println!("§3.1 launch profiles (weights budgets, §4.5 turbo pass):");
    for (name, profile) in [
        ("balanced", Profile::Balanced),
        ("turbo", Profile::Turbo),
        ("safe", Profile::Safe),
    ] {
        let chosen = solve_precision_ranked(&tensors, profile.budget_bytes(), profile, &freq);
        let total: usize = tensors
            .iter()
            .zip(&chosen)
            .map(|(t, d)| tiled_bytes(t.rows, t.cols, *d))
            .sum();
        println!(
            "  {name:8} budget {:.1} GB → {total} bytes solved; routed dtypes {:?} + {:?} (flags bit2 {})",
            profile.budget_bytes() as f64 / 1e9,
            chosen[3],
            chosen[4],
            profile.container_flags() & 0b100 != 0
        );
    }

    // The §4.5 ranking on a budget that only fits one routed
    // re-upgrade: the hot expert (frequency 0.92) keeps Q4A64, the cold
    // one (0.08) stays demoted at Q3A64.
    let q4 = tiled_bytes(256, 256, Dtype::Q4A64);
    let q3 = tiled_bytes(256, 256, Dtype::Q3A64);
    let tight =
        solve_precision_ranked(&tensors, 4 * q4 + 2 * q3 + (q4 - q3), Profile::Turbo, &freq);
    println!(
        "  turbo, tight budget (§4.5 ranked): routed dtypes {:?} + {:?} — hot stays Q4A64, cold takes Q3A64",
        tight[3], tight[4]
    );

    // The turbo output as a container: the solver's dtype map, bit2
    // set, and the profile read back through the loader (the daemon's
    // §3.1 launch check consumes the same word).
    let q4m4: Vec<Q4m4Tensor> = tensors
        .iter()
        .zip(&tight)
        .enumerate()
        .map(|(i, (t, dtype))| Q4m4Tensor {
            name: format!("t{i}"),
            kind: t.kind,
            dtype: *dtype,
            payload: quantize_matrix(
                &(0..t.rows * t.cols)
                    .map(|x| (x % 13) as f32 * 0.5 - 3.0)
                    .collect::<Vec<_>>(),
                t.rows,
                t.cols,
                *dtype,
            ),
            shape: [
                u32::try_from(t.rows).unwrap_or(0),
                u32::try_from(t.cols).unwrap_or(0),
            ],
        })
        .collect();
    let image = write_q4m4_bytes_profile(&cfg, &q4m4, Profile::Turbo);
    let (_, loaded) = parse_q4m4(&image).expect("parse turbo container");
    println!("turbo container: {} tensors, routed experts:", loaded.len());
    for t in loaded.iter().filter(|t| t.kind == TensorKind::RoutedExpert) {
        println!(
            "  {:?} ({} bytes/tile)",
            t.dtype,
            tiled_bytes(256, 256, t.dtype)
        );
    }
    println!(
        "launch: profile = turbo requires the bit2 flags word ({})",
        image[12] & 0b100 != 0
    );
}
