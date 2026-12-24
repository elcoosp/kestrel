//! Row 2 exit gate (`docs/ARCHITECTURE.md` §12, Days 4–8):
//! "argmax match ≥99.9 % vs reference on 10k tokens, cosine >0.999".
//!
//! Two execution paths over the identical full hybrid forward
//! (embed → per-layer GDN/QSA + `MoE` → final norm → `lm_head`):
//! - Path A: chunked prefill — GDN via intra-chunk matmuls with
//!   inter-chunk state carry (§10.1 numerics).
//! - Path B: sequential scalar decode — one `delta_rule_step` per token
//!   (the batch-invariant reference, §5.2/§10.1 numerics note).
//!
//! Per the plan's numerics note the two paths legitimately differ in
//! float reduction order (near-tie router/page rankings can flip under
//! that noise), so the gate is a rate: argmax agreement on ≥99.9 % of
//! the 10 000 positions, mean hidden cosine >0.999, and ≤0.1 % of
//! positions below the 0.999 cosine bar.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardError, ForwardState, ModelWeights, RoutingTraceRecorder};

const GATE_TOKENS: usize = 10_000;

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

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

/// The row's acceptance criterion, quoted in the module doc above.
#[test]
fn row2_exit_gate_argmax_cosine_vs_reference() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 0x6b_65_73_74_72_65_6cu64);
    weights.validate(&config).expect("weights match config");
    let tokens = corpus(GATE_TOKENS, config.vocab);

    // Path A: chunked prefill through the full forward.
    let mut a = ForwardState::new(&config);
    let mut trace = RoutingTraceRecorder::new();
    let hidden_a = a
        .prefill(&weights, &tokens, Some(&mut trace))
        .expect("prefill");

    // Path B: sequential decode reference through the same forward.
    let mut b = ForwardState::new(&config);
    let mut hidden_b = Vec::with_capacity(tokens.len());
    for &t in &tokens {
        hidden_b.push(b.decode_step(&weights, t, None).expect("decode step"));
    }

    assert_eq!(hidden_a.len(), GATE_TOKENS);
    assert_eq!(hidden_b.len(), GATE_TOKENS);

    // Cosine gate: mean >0.999, with ≤0.1 % of positions below the bar
    // (near-tie selection flips under reassociation noise, §10.1).
    let mut cos_sum = 0.0f64;
    let mut min_cos = 2.0f32;
    let mut below_bar = 0usize;
    for (i, (ha, hb)) in hidden_a.iter().zip(&hidden_b).enumerate() {
        let c = cosine(ha, hb);
        cos_sum += f64::from(c);
        min_cos = min_cos.min(c);
        if c <= 0.999 {
            below_bar += 1;
            assert!(
                c > 0.99,
                "position {i}: hidden cosine {c} below the 0.99 floor"
            );
        }
    }
    let mean_cos = cos_sum / GATE_TOKENS as f64;
    let below_rate = below_bar as f64 / GATE_TOKENS as f64;
    assert!(
        mean_cos > 0.999,
        "mean hidden cosine {mean_cos:.6} ≤ 0.999 (plan gate; min {min_cos})"
    );
    assert!(
        below_rate <= 0.001,
        "{below_bar} positions ({below_rate:.4}) at or below cosine 0.999 (min {min_cos})"
    );

    // Argmax gate: ≥99.9 % of 10k positions agree on the lm_head argmax.
    let mut matches = 0usize;
    for (ha, hb) in hidden_a.iter().zip(&hidden_b) {
        let la = a.logits(&weights, ha).expect("logits a");
        let lb = b.logits(&weights, hb).expect("logits b");
        if argmax(&la) == argmax(&lb) {
            matches += 1;
        }
    }
    let rate = f64::from(u32::try_from(matches).unwrap_or(u32::MAX)) / GATE_TOKENS as f64;
    assert!(
        rate >= 0.999,
        "argmax match rate {rate:.4} < 0.999 over {GATE_TOKENS} tokens (min cosine {min_cos})"
    );

    // Routing traces: one event per (layer, token).
    assert_eq!(
        trace.events().len(),
        config.n_layers * GATE_TOKENS,
        "routing traces must record every layer of every token"
    );
    let first = &trace.events()[0];
    assert_eq!(
        first.selections.len(),
        config.top_k,
        "top-k experts recorded"
    );
    assert!(
        first
            .selections
            .iter()
            .all(|(e, _)| (*e as usize) < config.n_experts)
    );
}

/// Determinism (Axiom 5): the same chunk schedule must reproduce the
/// prefill bitwise, including recorded routing traces.
#[test]
fn row2_prefill_is_bitwise_reproducible() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 42);
    let tokens = corpus(512, config.vocab);
    let mut a = ForwardState::new(&config);
    let mut ta = RoutingTraceRecorder::new();
    let ha = a.prefill(&weights, &tokens, Some(&mut ta)).expect("run a");
    let mut b = ForwardState::new(&config);
    let mut tb = RoutingTraceRecorder::new();
    let hb = b.prefill(&weights, &tokens, Some(&mut tb)).expect("run b");
    assert_eq!(ha, hb, "prefill must be bitwise deterministic");
    assert_eq!(ta.events(), tb.events());
}

/// The chunked GDN window must agree with the sequential delta rule on
/// a single layer even before the full-stack gate runs.
#[test]
fn row2_chunked_gdn_matches_sequential_reference() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 7);
    let tokens = corpus(600, config.vocab);
    let mut chunked = ForwardState::new(&config);
    chunked.prefill(&weights, &tokens, None).expect("chunked");
    let mut seq = ForwardState::new(&config);
    for &t in &tokens {
        seq.decode_step(&weights, t, None).expect("sequential");
    }
    // Same committed GDN states (f32 reassociation only).
    let ga = chunked.gdn_state(0).expect("gdn state");
    let gb = seq.gdn_state(0).expect("gdn state");
    for (x, y) in ga.iter().zip(gb) {
        assert!(
            (x - y).abs() <= 1e-3 * y.abs().max(1.0),
            "chunked vs sequential state drift: {x} vs {y}"
        );
    }
}

/// API errors: out-of-range tokens and mismatched weight shapes.
#[test]
fn row2_forward_rejects_bad_inputs() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, 1);
    let mut s = ForwardState::new(&config);
    assert!(matches!(
        s.decode_step(
            &weights,
            u32::try_from(config.vocab).unwrap_or(u32::MAX),
            None
        ),
        Err(ForwardError::TokenOutOfRange { .. })
    ));
    let mut bad = weights.clone();
    bad.embed = kestrel_core::Matrix {
        rows: 1,
        cols: 8,
        data: vec![0.0; 8],
    };
    assert!(matches!(
        bad.validate(&config),
        Err(ForwardError::ShapeMismatch { .. })
    ));
}
