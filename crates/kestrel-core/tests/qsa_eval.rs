//! Days 27–28 slice 1 integration pins (`docs/ARCHITECTURE.md` §12 row
//! "27–28": *sparse-QSA eval*, gate *each flag ships default-on only if
//! quality gate passes and ≥3 % gain*) and §5.5: *"A dense-attention
//! flag exists; sparse is default only above 32k context after the eval
//! gate (R7)."* The flag is the R7 A/B switch: it must select the QSA
//! attention set through the real forward seam (`ForwardState` — the
//! daemon's generation path on this host), stay sparse-off by default
//! (the eval gate has not passed on real traces), and degenerate to the
//! sparse selection when the committed page set fits the §5.5 top-8
//! block select.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardState, ModelWeights, RoutingTraceRecorder};

/// Deterministic pseudo-random token corpus (the row-2 bench's
/// generator) so both arms see byte-identical inputs.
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

/// Hidden-state streams of one full pass (prefill + a few decode
/// steps) over `config` — the seam both arms of the eval run.
fn run_stream(config: &ModelConfig, prompt: &[u32], tail: &[u32]) -> Vec<Vec<f32>> {
    let weights = ModelWeights::for_config(config, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(config);
    let mut out = state
        .prefill(&weights, prompt, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    for &t in tail {
        out.push(state.decode_step(&weights, t, None).expect("decode"));
    }
    out
}

fn max_abs_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

/// §5.5 default: `dense_attention` is `false` (sparse top-8 block
/// select — today's pinned behavior), survives the serde + §4.1 config
/// section round trips, and the config-compat hash (§4.1 "invalidates
/// snapshots on mismatch") is sensitive to it.
#[test]
fn dense_attention_defaults_off_and_round_trips() {
    let cfg = ModelConfig::for_test();
    assert!(
        !cfg.dense_attention,
        "§5.5: sparse stays the default until the R7 eval gate passes"
    );
    let json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(ModelConfig::from_json_str(&json).unwrap(), cfg);
    let flipped_json = r#"{"dense_attention":true}"#;
    let flipped = ModelConfig::from_json_str(flipped_json).unwrap();
    assert!(flipped.dense_attention);
    assert_eq!(
        ModelConfig::from_section_bytes(&flipped.to_section_bytes()),
        flipped,
        "the §4.1 512-byte config section round-trips the flag"
    );
    let mut probe = cfg.clone();
    probe.dense_attention = true;
    assert_ne!(
        cfg.config_hash(),
        probe.config_hash(),
        "the attention mode changes KV semantics and must invalidate snapshots"
    );
}

/// The flag switches the attention set: with more committed pages than
/// the §5.5 `SELECT_PAGES` top-8, dense and sparse streams diverge
/// (dense gathers every page; sparse keeps only the top-8 scored
/// pages). Long context, per §5.5 — the regime the R7 eval targets.
#[test]
fn dense_flag_switches_the_attention_set_beyond_the_page_cap() {
    let cfg = ModelConfig::for_test();
    let mut dense_cfg = cfg.clone();
    dense_cfg.dense_attention = true;
    // 12 pages of committed context (page_tokens = 64): the sparse
    // top-8 excludes ≥ 4 pages of K/V that dense attends.
    let prompt = corpus(12 * cfg.page_tokens, cfg.vocab);
    let tail = corpus(8, cfg.vocab);
    let sparse = run_stream(&cfg, &prompt, &tail);
    let dense = run_stream(&dense_cfg, &prompt, &tail);
    let diff = max_abs_diff(&sparse, &dense);
    assert!(
        diff > 1e-3,
        "dense attention must attend pages the sparse top-8 excludes; max |Δhidden| {diff}"
    );
}

/// Below the §5.5 page cap the selection is the identity: with ≤
/// `SELECT_PAGES` committed pages every page is attended either way,
/// so the two arms agree up to reduction order.
#[test]
fn selection_is_the_identity_below_the_page_cap() {
    let cfg = ModelConfig::for_test();
    let mut dense_cfg = cfg.clone();
    dense_cfg.dense_attention = true;
    let prompt = corpus(6 * cfg.page_tokens, cfg.vocab);
    let tail = corpus(4, cfg.vocab);
    let sparse = run_stream(&cfg, &prompt, &tail);
    let dense = run_stream(&dense_cfg, &prompt, &tail);
    let diff = max_abs_diff(&sparse, &dense);
    assert!(
        diff <= 1e-4,
        "with every page selected the arms coincide up to float order; max |Δhidden| {diff}"
    );
}

/// Flag off is bitwise the pre-flag behavior: the default config and an
/// explicit `dense_attention = false` produce identical streams (the
/// sparse path is untouched by the slice).
#[test]
fn flag_off_is_bitwise_the_pinned_sparse_path() {
    let cfg = ModelConfig::for_test();
    let mut explicit = cfg.clone();
    explicit.dense_attention = false;
    let prompt = corpus(10 * cfg.page_tokens, cfg.vocab);
    let tail = corpus(4, cfg.vocab);
    let a = run_stream(&cfg, &prompt, &tail);
    let b = run_stream(&explicit, &prompt, &tail);
    assert!(
        max_abs_diff(&a, &b) == 0.0,
        "an explicit sparse flag must not perturb the pinned sparse path"
    );
}
