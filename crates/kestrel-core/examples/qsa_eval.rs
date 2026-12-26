//! Days 27–28 slice 1 demo (`docs/ARCHITECTURE.md` §12 row "27–28",
//! §5.5/R7): the §5.5 dense-attention A/B flag driving the sparse-QSA
//! eval end to end through the real forward seam. Runs one long-context
//! trace (more committed pages than the §5.5 top-8 block select holds)
//! through both arms and prints the quantities the gate decision
//! prices: the KV-traffic share the select gathers, the argmax
//! agreement and hidden cosine between the arms, and the end-to-end
//! decode gain.
//!
//! ```sh
//! cargo run -p kestrel-core --example qsa_eval
//! ```

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder, SELECT_PAGES};

fn corpus(n: usize, vocab: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..n {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        out.push(u32::try_from(z % u64::try_from(vocab).unwrap_or(u64::MAX)).unwrap_or(0));
    }
    out
}

/// One arm of the eval: prefill + decode, returning per-step
/// `(hidden, argmax)` and the decode wall-clock.
fn run_arm(config: &ModelConfig, prompt: &[u32], steps: usize) -> (Vec<(Vec<f32>, u32)>, f64) {
    let weights = ModelWeights::for_config(config, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(config);
    state
        .prefill(&weights, prompt, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    let t0 = std::time::Instant::now();
    let mut out = Vec::with_capacity(steps);
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..steps {
        rng = rng
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let tok = u32::try_from((rng >> 33) % u64::try_from(config.vocab).unwrap_or(u64::MAX))
            .unwrap_or(0);
        let hidden = state.decode_step(&weights, tok, None).expect("decode");
        let logits = state.logits(&weights, &hidden).expect("logits");
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| u32::try_from(i).unwrap_or(0));
        out.push((hidden, best));
    }
    (out, t0.elapsed().as_secs_f64())
}

fn main() {
    let mut cfg = ModelConfig::for_test();
    cfg.dense_attention = false;
    let mut dense_cfg = cfg.clone();
    dense_cfg.dense_attention = true;

    let prompt = corpus(16 * cfg.page_tokens, cfg.vocab);
    let steps = 24;
    println!("sparse-QSA eval demo (§5.5 dense A/B flag, §12 row 27–28)");
    let (sparse_stream, sparse_s) = run_arm(&cfg, &prompt, steps);
    let (dense_stream, dense_s) = run_arm(&dense_cfg, &prompt, steps);

    let npages = prompt.len().div_ceil(cfg.page_tokens.max(1));
    let selected = npages.min(SELECT_PAGES);
    let mut agree = 0usize;
    let mut min_cos = 2.0f32;
    for ((sh, st), (dh, dt)) in sparse_stream.iter().zip(&dense_stream) {
        agree += usize::from(st == dt);
        let dot: f32 = sh.iter().zip(dh).map(|(x, y)| x * y).sum();
        let na = sh.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = dh.iter().map(|x| x * x).sum::<f32>().sqrt();
        if na > 0.0 && nb > 0.0 {
            min_cos = min_cos.min(dot / (na * nb));
        }
    }
    println!(
        "  trace: {npages} pages; select gathers {selected}/{npages} pages ({:.1} % of dense KV traffic)",
        100.0 * f64::from(selected as u32) / f64::from(npages as u32)
    );
    println!(
        "  quality: argmax agreement {:.3}, min hidden cosine {:.6}",
        f64::from(agree as u32) / f64::from(steps as u32),
        min_cos
    );
    let sparse_tps = steps as f64 / sparse_s;
    let dense_tps = steps as f64 / dense_s;
    println!(
        "  decode: sparse {sparse_tps:.0} tok/s vs dense {dense_tps:.0} tok/s (gain {:.1} %, row gate ≥3 %)",
        100.0 * (sparse_tps / dense_tps - 1.0)
    );
    println!(
        "  the flag ships default-off: sparse stays default until the device-trace quality gate passes"
    );
}
