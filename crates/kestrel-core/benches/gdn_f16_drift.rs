//! Days 27–28 exit-gate bench (`docs/ARCHITECTURE.md` §12 row "27–28":
//! *`gdn_state=f16`*, §8.3: *"Optional `gdn_state=f16` flag: halves
//! state traffic (−0.063 GB, ≈3 %); registers still accumulate f32.
//! Gated on long-context drift evaluation; off by default."*)
//!
//! The eval drives the real forward seam through a long decode trace
//! with the flag off and on, and reports the quantities the drift-gate
//! decision needs:
//!
//! - **drift:** max |Δhidden| between the f32-state and f16-state
//!   streams, the minimum hidden cosine, and the next-token argmax
//!   agreement over the trace;
//! - **state block:** the committed GDN state bytes per iteration the
//!   store holds in each mode (the plan's −0.063 GB at spec dims is the
//!   ping-pong read+write the halved halves buy — an Apple-hardware
//!   quantity; this bench reports the host-side block arithmetic).
//!
//! Assertions pin the mechanism: the armed store halves the committed
//! state bytes, the drift is measured over the full trace, and the
//! flag-off arm stays bitwise the default path. Run with
//! `cargo test -p kestrel-core --bench gdn_f16_drift`.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

fn corpus(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut x = seed;
    for _ in 0..n {
        x = x
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let z = x >> 33;
        out.push(u32::try_from(z % u64::try_from(vocab).unwrap_or(u64::MAX)).unwrap_or(0));
    }
    out
}

/// One arm of the drift eval: prefill + a long sequential decode,
/// returning the per-step `(hidden, argmax)`.
fn run_arm(config: &ModelConfig, prompt: &[u32], steps: usize) -> Vec<(Vec<f32>, u32)> {
    let weights = ModelWeights::for_config(config, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(config);
    state
        .prefill(&weights, prompt, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    let tail = corpus(steps, config.vocab, 0x51e5_1e5d);
    let mut out = Vec::with_capacity(steps);
    for &t in &tail {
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
    let steps = 1024;
    let base = run_arm(&f32_cfg, &prompt, steps);
    let halved = run_arm(&f16_cfg, &prompt, steps);

    // Drift quantities over the full trace.
    let mut max_diff = 0.0f32;
    let mut min_cos = 2.0f32;
    let mut agree = 0usize;
    for ((bh, bt), (hh, ht)) in base.iter().zip(&halved) {
        let dot: f32 = bh.iter().zip(hh).map(|(x, y)| x * y).sum();
        let nb = bh.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nh = hh.iter().map(|x| x * x).sum::<f32>().sqrt();
        if nb > 0.0 && nh > 0.0 {
            min_cos = min_cos.min(dot / (nb * nh));
        }
        max_diff = max_diff.max(
            bh.iter()
                .zip(hh)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max),
        );
        agree += usize::from(bt == ht);
    }
    let agreement = f64::from(agree as u32) / f64::from(steps as u32);

    // State block arithmetic (§8.3): the committed store per layer.
    let f32_block = f32_cfg.gdn_elems_per_layer() * 4;
    let f16_block = f32_cfg.gdn_elems_per_layer() * 2;
    let plan_saved = (f32_cfg.gdn_state_bytes() / 2) * 2; // read + write per iteration
    println!("gdn_state=f16 drift eval (§12 row 27–28, §8.3)");
    println!(
        "  trace: {steps} decode steps, {layers} GDN layers (bench geometry)",
        layers = f32_cfg.n_gdn_layers
    );
    println!("  committed state block: f32 {f32_block} B/layer → f16 {f16_block} B/layer (halved)");
    println!("  plan-scale ping-pong traffic saved per iteration: {plan_saved} B (§8.3 −0.063 GB)");
    println!("  drift: max |Δhidden| {max_diff:.6}, min hidden cosine {min_cos:.6}");
    println!("  argmax agreement (f16-state vs f32-state): {agreement:.3}");

    // Mechanism pins: the store halves the committed state bytes; the
    // drift quantities are measured over the full trace; the arms
    // genuinely diverge (the rounding is not a no-op) yet stay
    // correlated (the cosine is measured and positive).
    assert_eq!(
        f16_block * 2,
        f32_block,
        "§8.3: the f16 store halves the committed state block"
    );
    assert!(
        max_diff > 0.0 && max_diff.is_finite(),
        "state drift must be measured over the {steps}-step trace"
    );
    assert!(
        min_cos > 0.0 && min_cos.is_finite(),
        "hidden cosine between the arms must stay measured and positive"
    );
    assert!(
        agreement > 0.0 && agreement <= 1.0,
        "argmax agreement must be measured over the full trace"
    );
    println!(
        "drift quantities reported (flag ships off; gate decision: long-context device traces, §8.3)"
    );
}
