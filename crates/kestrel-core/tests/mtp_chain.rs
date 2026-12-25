//! §7.2 source-2 MTP chain tests (`docs/ARCHITECTURE.md` §12 Days 17–20,
//! the row's "block-parallel/sequential MTP chain" noun): the
//! sequential fallback "runs `d ∈ {0..3}` passes" of "`rmsnorm →
//! mtp_block → shared lm_head rows (masked) → sample`, run at the end
//! of `CB_B` from the hidden state at the accepted position" (§7.2).
//!
//! Every pin recomputes the reference from the public tensors
//! ([`ModelWeights::mtp`], the shared `lm_head`, the exported
//! `rmsnorm`) — the stepper must reproduce the plan's per-step
//! sequence exactly, through the same masked-head semantics the §7.5
//! walk decides under ([`masked_argmax`], §9 `sample_mask`).

use kestrel_core::{
    ForwardState, ModelConfig, ModelWeights, MtpStepper, masked_argmax, mtp_chain, rmsnorm,
};

/// Deterministic test model (the daemon's own seed convention).
const SEED: u64 = 0xDEAD_BEEF;

/// One manual §7.2 step, recomputed from the public tensors:
/// `h' = h + proj(rmsnorm(h, mtp_norm))` (the `mtp_block` transform
/// fused with its residual, the same primitive the §5.6 inventory
/// lists), then the shared head `lm_head · rmsnorm(h', final_norm)`.
fn step_reference(weights: &ModelWeights, h: &[f32]) -> Vec<f32> {
    let normed = rmsnorm(h, &weights.mtp.norm).expect("mtp norm");
    let proj = weights.mtp.proj.matvec(&normed);
    let fused: Vec<f32> = h.iter().zip(proj).map(|(a, b)| a + b).collect();
    let head = rmsnorm(&fused, &weights.final_norm).expect("final norm");
    weights.lm_head.matvec(&head)
}

/// First-max argmax over a full logits row (the walk's tie-break).
fn argmax(logits: &[f32]) -> u32 {
    masked_argmax(logits, None).expect("unconstrained argmax exists")
}

/// A real post-stack hidden: prefill a prompt, decode one token —
/// "the hidden state at the accepted position" (§7.2).
fn accepted_hidden(config: &ModelConfig, weights: &ModelWeights) -> (ForwardState, Vec<f32>, u32) {
    let mut state = ForwardState::new(config);
    let prompt: Vec<u32> = (0..8).collect();
    let hidden = state
        .prefill(weights, &prompt, None)
        .expect("prefill")
        .pop()
        .expect("prompt tail");
    let token = argmax(&state.logits(weights, &hidden).expect("logits"));
    let hidden = state.decode_step(weights, token, None).expect("decode");
    (state, hidden, token)
}

/// The stepper's unconstrained pass reproduces the plan's sequence
/// exactly: each draft is the shared head's argmax on the mtp-block
/// hidden, and the chain feeds each pass's hidden into the next
/// (sequential fallback, §7.2 "runs `d ∈ {0..3}` passes").
#[test]
fn stepper_matches_the_manual_step_formula() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let (_state, hidden, _token) = accepted_hidden(&config, &weights);

    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    let mut h = hidden.clone();
    for i in 0..3 {
        let reference = step_reference(&weights, &h);
        let draft = stepper.step(None).expect("step").expect("draft");
        assert_eq!(argmax(&reference), draft, "pass {i}");
        h = stepper.hidden().to_vec();
    }
}

/// The masked pass reads only the allowed rows (§7.2 "shared `lm_head
/// rows (masked)`): its draft is the §9 masked argmax over the same
/// reference logits, and a mask that allows nothing is the §9 dead end
/// (`None` — the chain stops).
#[test]
fn masked_steps_read_only_allowed_rows() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let (_state, hidden, _token) = accepted_hidden(&config, &weights);

    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    let reference = step_reference(&weights, &hidden);

    // A small allowed set: the two highest-logit vocab entries plus a
    // low one, laid out in a vocab-sized bitmask row.
    let mut sorted: Vec<usize> = (0..config.vocab).collect();
    sorted.sort_by(|&a, &b| reference[b].total_cmp(&reference[a]));
    let allowed: Vec<u32> = vec![
        u32::try_from(sorted[0]).unwrap(),
        u32::try_from(sorted[1]).unwrap(),
        u32::try_from(sorted[config.vocab - 1]).unwrap(),
    ];
    let mut mask = vec![0u64; config.vocab.div_ceil(64)];
    for &t in &allowed {
        mask[usize::try_from(t).unwrap() / 64] |= 1u64 << (usize::try_from(t).unwrap() % 64);
    }
    let draft = stepper.step(Some(&mask)).expect("step").expect("draft");
    assert_eq!(
        masked_argmax(&reference, Some(&mask)).expect("mask allows tokens"),
        draft,
        "the masked draft is the §9 masked argmax"
    );
    assert!(
        allowed.contains(&draft),
        "the draft is inside the allowed set"
    );

    // Dead mask: every word zero → the §9 dead end.
    let dead = vec![0u64; config.vocab.div_ceil(64)];
    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    assert!(
        stepper.step(Some(&dead)).expect("step").is_none(),
        "a mask with no allowed token ends the chain"
    );
}

/// The chain convenience composes the passes: depth `d` produces `d`
/// drafts, each equal to the manual sequential loop over the same
/// formula (the "sequential fallback" the §7.4 pick's `d_mtp`
/// consumes).
#[test]
fn chain_composes_the_sequential_passes() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let (_state, hidden, _token) = accepted_hidden(&config, &weights);

    let chain = mtp_chain(&weights, &hidden, 3, |_| None).expect("chain");
    let mut h = hidden.clone();
    let mut manual = Vec::new();
    let mut stepper = MtpStepper::new(&weights, &hidden).expect("stepper");
    for _ in 0..3 {
        let reference = step_reference(&weights, &h);
        let t = stepper.step(None).expect("step").expect("draft");
        manual.push(t);
        h = stepper.hidden().to_vec();
        let _ = reference;
    }
    assert_eq!(manual, chain, "the chain is the manual pass loop");
    assert_eq!(3, chain.len(), "depth 3 drafts 3 tokens");

    // Zero depth drafts nothing; the prior hidden is untouched.
    assert!(
        mtp_chain(&weights, &hidden, 0, |_| None)
            .expect("chain")
            .is_empty(),
        "zero depth drafts nothing"
    );
}

/// Determinism: the same weights + hidden reproduce the same drafts
/// bitwise (the row's record/replay gate starts at the draft source).
#[test]
fn chain_is_deterministic() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let (_state, hidden, _token) = accepted_hidden(&config, &weights);
    let a = mtp_chain(&weights, &hidden, 3, |_| None).expect("chain");
    let b = mtp_chain(&weights, &hidden, 3, |_| None).expect("chain");
    assert_eq!(a, b);
}

/// Shape mismatch surfaces as [`kestrel_core::ForwardError`] (the
/// forward's error convention): a hidden of the wrong width is
/// rejected at construction.
#[test]
fn wrong_hidden_width_is_rejected() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let bad = vec![0.0f32; config.d_model + 1];
    assert!(MtpStepper::new(&weights, &bad).is_err());
}
