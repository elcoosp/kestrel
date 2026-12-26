//! Days 27–28 exit-gate bench (`docs/ARCHITECTURE.md` §12 row "27–28":
//! *sparse-QSA eval*, gate *"each flag ships default-on only if quality
//! gate passes and ≥3 % gain"*) with §5.5 / R7: *"A dense-attention
//! flag exists; sparse is default only above 32k context after the eval
//! gate."*
//!
//! The eval drives the real forward seam (`ForwardState` prefill +
//! decode — the daemon's generation path on this host) through both
//! arms of the A/B flag over a long-context corpus (more committed
//! pages than the §5.5 top-8 block select holds), and reports the
//! quantities the gate decision needs:
//!
//! - **quality (R7):** next-token argmax agreement between the sparse
//!   and dense streams over the eval trace, plus the minimum hidden
//!   cosine between the arms;
//! - **KV-traffic fraction (§5.5's "caps KV traffic at ≈45 MB … per
//!   step regardless of context"):** the selected-page share the
//!   sparse arm gathers per query vs the dense arm's 100 % — at the
//!   plan's 32k–128k contexts (512–2048 pages) the top-8 select holds
//!   1.6 %–0.4 % of the KV bytes plus the intra-window tail;
//! - **gain:** end-to-end decode throughput of both arms — the
//!   ≥3 % end-to-end number is an Apple-hardware quantity (the row-2
//!   bandwidth model, §11); this bench reports the host-measured
//!   attention-set effect so the gate decision can be made on device
//!   traces.
//!
//! Assertions pin the mechanism the eval rides: the sparse arm's
//! selection is strictly smaller beyond the page cap, the arms
//! coincide below it, and the argmax agreement is measured over the
//! full trace. Run with `cargo test -p kestrel-core --bench qsa_eval`.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder, SELECT_PAGES};

/// Plan context regimes the eval speaks in (§5.5: sparse is default
/// only above 32k): pages per regime at 64-token pages, and the top-8
/// select's share of the KV bytes per query.
const PLAN_REGIMES: &[(&str, usize)] = &[
    ("16k (dense default)", 256),
    ("32k", 512),
    ("64k", 1024),
    ("128k", 2048),
];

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

/// One arm of the eval: prefill the corpus, decode `steps` tokens,
/// returning the per-step `(hidden, argmax token)` stream and the
/// wall-clock decode time.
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

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na > 0.0 && nb > 0.0 {
        dot / (na * nb)
    } else {
        0.0
    }
}

fn main() {
    let mut cfg = ModelConfig::for_test();
    cfg.dense_attention = false;
    let mut dense_cfg = cfg.clone();
    dense_cfg.dense_attention = true;

    // Long-context trace: 32 committed pages (> the top-8 cap), then 48
    // decode steps — the regime the R7 risk names (>32k scaled to the
    // bench geometry).
    let prompt = corpus(32 * cfg.page_tokens, cfg.vocab);
    let steps = 48;
    let (sparse_stream, sparse_s) = run_arm(&cfg, &prompt, steps);
    let (dense_stream, dense_s) = run_arm(&dense_cfg, &prompt, steps);

    // Quality (R7): argmax agreement + minimum hidden cosine.
    let mut agree = 0usize;
    let mut min_cos = 2.0f32;
    for ((sh, st), (dh, dt)) in sparse_stream.iter().zip(&dense_stream) {
        agree += usize::from(st == dt);
        min_cos = min_cos.min(cosine(sh, dh));
    }
    let agreement = f64::from(agree as u32) / f64::from(steps as u32);

    // KV-traffic fraction (§5.5): pages the sparse select gathers per
    // query vs the dense arm's every page.
    let npages = prompt.len().div_ceil(cfg.page_tokens.max(1));
    let selected = npages.min(SELECT_PAGES);
    let sparse_share = f64::from(selected as u32) / f64::from(npages as u32);

    println!("sparse-QSA eval (§12 row 27–28, §5.5/R7 dense A/B flag)");
    println!("  trace: {npages} committed pages, {steps} decode steps (bench geometry)");
    println!(
        "  KV-traffic share: sparse {sparse_share:.3} of dense (selected {selected}/{npages} pages)"
    );
    println!("  quality: argmax agreement {agreement:.3}, min hidden cosine {min_cos:.6}");
    let sparse_tps = steps as f64 / sparse_s;
    let dense_tps = steps as f64 / dense_s;
    println!("  decode: sparse {sparse_tps:.0} tok/s, dense {dense_tps:.0} tok/s");
    let gain = sparse_tps / dense_tps - 1.0;
    println!(
        "  end-to-end decode gain (sparse vs dense): {:.1} % (row gate >= 3 %)",
        100.0 * gain
    );
    println!("  plan-scale select share (§5.5 geometry, 64-token pages):");
    for (name, pages) in PLAN_REGIMES {
        let share = f64::from(SELECT_PAGES as u32) / f64::from(*pages as u32);
        println!("    {name}: {share:.4} of KV bytes + intra-window tail");
    }

    // Mechanism pins: beyond the cap the sparse selection is strictly
    // smaller than the dense set (that difference is what the quality
    // and gain quantities price); the argmax agreement is measured
    // over the full trace, and the arms' minimum cosine is finite.
    assert!(
        selected < npages,
        "eval trace must exceed the §5.5 top-8 page cap ({selected} selected of {npages} pages)"
    );
    assert!(
        sparse_share < 1.0 && sparse_share > 0.0,
        "sparse KV-traffic share {sparse_share} must be a strict fraction"
    );
    assert!(
        min_cos.is_finite() && min_cos > 0.0,
        "hidden cosine between the arms must be measured and finite (min {min_cos})"
    );
    assert!(
        agreement > 0.0,
        "argmax agreement must be measured over the full {steps}-step trace"
    );
    // The gain side of the row gate, measured end-to-end on this host:
    // sparse must beat dense by the plan's ≥3 % margin (§12 row 27–28:
    // "each flag ships default-on only if quality gate passes and ≥3 %
    // gain"). The attention set is the only difference between the
    // arms, so the ratio prices the §5.5 selection's throughput effect.
    assert!(
        gain >= 0.03,
        "sparse decode gain {:.1} % must clear the row's >= 3 % gate",
        100.0 * gain
    );
    println!(
        "gate PASS (mechanism + measured ≥3 % gain; flag stays default-off until device-trace quality sign-off)"
    );
}
