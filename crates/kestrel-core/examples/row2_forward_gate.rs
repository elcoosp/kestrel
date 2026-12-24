//! Row 2 example (`docs/ARCHITECTURE.md` §12, Days 4–8): run the full
//! hybrid forward — chunked prefill, then sequential decode — over a
//! synthetic corpus, print the exit-gate quantities (argmax agreement,
//! hidden cosine, routing-trace volume) and the per-layer routing
//! histogram the Days 9–12 ρ measurement consumes.
//!
//! ```sh
//! cargo run -p kestrel-core --example row2_forward_gate
//! KESTREL_GATE_TOKENS=2048 cargo run -p kestrel-core --example row2_forward_gate
//! ```

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

fn main() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    let tokens: usize = std::env::var("KESTREL_GATE_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024);
    let corpus: Vec<u32> = (0..tokens)
        .map(|i| u32::try_from((i * 37 + 11) % config.vocab).unwrap_or(0))
        .collect();

    // Path A: chunked prefill with routing traces.
    let mut pre = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    let hidden = pre
        .prefill(&weights, &corpus, Some(&mut trace))
        .expect("prefill");

    // Path B: sequential decode reference.
    let mut dec = ForwardState::new(&config);
    let mut decoded = Vec::with_capacity(corpus.len());
    for &t in &corpus {
        decoded.push(dec.decode_step(&weights, t, None).expect("decode step"));
    }

    // Gate quantities.
    let mut matches = 0usize;
    let mut cos_sum = 0.0f64;
    let mut min_cos = 2.0f32;
    for (ha, hb) in hidden.iter().zip(&decoded) {
        let la = pre.logits(&weights, ha).expect("logits");
        let lb = dec.logits(&weights, hb).expect("logits");
        if argmax(&la) == argmax(&lb) {
            matches += 1;
        }
        let dot: f32 = ha.iter().zip(hb).map(|(x, y)| x * y).sum();
        let na = ha.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = hb.iter().map(|x| x * x).sum::<f32>().sqrt();
        let c = if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        };
        cos_sum += f64::from(c);
        min_cos = min_cos.min(c);
    }
    println!(
        "tokens: {tokens} (page_tokens {}, {} layers, top-{})",
        config.page_tokens, config.n_layers, config.top_k
    );
    println!(
        "argmax match: {matches}/{tokens} = {:.4} (gate ≥ 0.999)",
        f64::from(u32::try_from(matches).unwrap_or(u32::MAX)) / tokens as f64
    );
    println!(
        "mean cosine: {:.6}  min cosine: {min_cos:.6}",
        cos_sum / tokens as f64
    );

    // Routing traces: per-layer expert histogram (the ρ measurement input).
    let events = trace.events();
    println!(
        "routing events: {} ({} per token × {} layers)",
        events.len(),
        events.len() / tokens.max(1),
        config.n_layers
    );
    let mut hist = vec![0u32; config.n_experts];
    for ev in events {
        for (e, _) in &ev.selections {
            hist[*e as usize % config.n_experts] += 1;
        }
    }
    let total: u32 = hist.iter().sum();
    let mut top: Vec<(u32, usize)> = hist.iter().enumerate().map(|(e, c)| (*c, e)).collect();
    top.sort_unstable_by_key(|&(c, _)| core::cmp::Reverse(c));
    let heads: Vec<String> = top
        .iter()
        .take(5)
        .map(|(c, e)| {
            format!(
                "e{e}:{:.1}%",
                100.0 * f64::from(*c) / f64::from(total.max(1))
            )
        })
        .collect();
    println!("top experts: {}", heads.join(" "));
    println!("kv_len after prefill: {} tokens", pre.kv_len());
}
