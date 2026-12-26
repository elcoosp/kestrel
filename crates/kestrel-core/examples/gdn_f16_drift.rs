//! Days 27–28 slice 3 demo (`docs/ARCHITECTURE.md` §12 row "27–28",
//! §8.3 `gdn_state=f16`): the flag arming the f16 committed-state store
//! end to end through the real forward seam. Runs one long decode
//! trace with the store in f32 and f16 modes and prints the drift the
//! rounding buys (hidden cosine, argmax agreement) plus the state-block
//! halving.
//!
//! ```sh
//! cargo run -p kestrel-core --example gdn_f16_drift
//! ```

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

fn corpus(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut x = seed;
    for _ in 0..n {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        out.push(u32::try_from((x >> 33) % u64::try_from(vocab).unwrap_or(u64::MAX)).unwrap_or(0));
    }
    out
}

fn run_arm(config: &ModelConfig, prompt: &[u32], steps: usize) -> Vec<(Vec<f32>, u32)> {
    let weights = ModelWeights::for_config(config, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(config);
    state
        .prefill(&weights, prompt, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    let mut out = Vec::with_capacity(steps);
    for &t in &corpus(steps, config.vocab, 0x51e5_1e5d) {
        let hidden = state.decode_step(&weights, t, None).expect("decode");
        let logits = state.logits(&weights, &hidden).expect("logits");
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| u32::try_from(i).unwrap_or(0));
        out.push((hidden, best));
    }
    out
}

fn main() {
    let mut f32_cfg = ModelConfig::for_test();
    f32_cfg.gdn_state_f16 = false;
    let mut f16_cfg = f32_cfg.clone();
    f16_cfg.gdn_state_f16 = true;

    let prompt = corpus(2 * f32_cfg.page_tokens, f32_cfg.vocab, 0x9e37_79b9);
    let steps = 256;
    println!("gdn_state=f16 demo (§8.3 flag, §12 row 27–28)");
    let base = run_arm(&f32_cfg, &prompt, steps);
    let halved = run_arm(&f16_cfg, &prompt, steps);
    let mut agree = 0usize;
    let mut min_cos = 2.0f32;
    for ((bh, bt), (hh, ht)) in base.iter().zip(&halved) {
        let dot: f32 = bh.iter().zip(hh).map(|(x, y)| x * y).sum();
        let nb = bh.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nh = hh.iter().map(|x| x * x).sum::<f32>().sqrt();
        if nb > 0.0 && nh > 0.0 {
            min_cos = min_cos.min(dot / (nb * nh));
        }
        agree += usize::from(bt == ht);
    }
    println!(
        "  committed state block: {b} B/layer (f32) → {h} B/layer (f16) — halved, §8.3 −0.063 GB at plan dims",
        b = f32_cfg.gdn_elems_per_layer() * 4,
        h = f32_cfg.gdn_elems_per_layer() * 2
    );
    println!(
        "  drift over {steps} steps: min hidden cosine {min_cos:.6}, argmax agreement {:.3}",
        f64::from(agree as u32) / f64::from(steps as u32)
    );
    println!(
        "  the flag ships off by default (drift-gated); snapshots persist f16 halves when armed"
    );
}
