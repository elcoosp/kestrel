//! Row 2 bench (`docs/ARCHITECTURE.md` §12, Days 4–8): chunked-prefill
//! and sequential-decode throughput of the full hybrid forward, plus
//! the chunked-vs-sequential agreement check. Run with
//! `cargo bench -p kestrel-core --bench row2_forward` or
//! `cargo test --benches -p kestrel-core`.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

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

fn main() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    let tokens = corpus(4096, config.vocab);

    let t0 = std::time::Instant::now();
    let mut pre = ForwardState::new(&config);
    let hidden = pre
        .prefill(&weights, &tokens, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    let pre_s = t0.elapsed().as_secs_f64();
    let pre_tps = tokens.len() as f64 / pre_s;

    let t1 = std::time::Instant::now();
    let mut dec = ForwardState::new(&config);
    let mut dec_hidden = Vec::with_capacity(tokens.len());
    for &t in &tokens {
        dec_hidden.push(dec.decode_step(&weights, t, None).expect("decode"));
    }
    let dec_s = t1.elapsed().as_secs_f64();
    let dec_tps = tokens.len() as f64 / dec_s;

    // Agreement (the §12 gate quantity, at bench scale).
    let mut min_cos = 2.0f32;
    for (a, b) in hidden.iter().zip(&dec_hidden) {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        min_cos = min_cos.min(if na > 0.0 && nb > 0.0 {
            dot / (na * nb)
        } else {
            0.0
        });
    }

    println!(
        "chunked prefill: {pre_tps:.0} tok/s ({len} tokens, {pre_s:.3}s, page_tokens {})",
        config.page_tokens,
        len = tokens.len()
    );
    println!("sequential decode: {dec_tps:.0} tok/s ({dec_s:.3}s)");
    println!("hidden cosine min (prefill vs decode): {min_cos:.6}");
}
