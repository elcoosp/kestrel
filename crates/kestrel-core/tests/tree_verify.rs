//! Tree verify (`docs/ARCHITECTURE.md` §12 Days 17–20, the row's "tree
//! verify" noun): the §7.3 "Hybrid Tree (`W ≤ 8`) … root = last
//! committed token" draft tree, verified by the §7.5 "temperature = 0:
//! argmax comparison along the tree path" walk. The row's exit gate
//! pins "byte-identical record/replay", so every acceptance decision is
//! checked against the sequential decode reference (§5.2 batch-invariant
//! path): the committed burst must be token-exact and the committed
//! state bitwise equal — a draft that agrees with the model is free
//! throughput, a draft that disagrees must never bend the stream.

use kestrel_core::tree::{
    Decision, DraftTree, NodeSource, TREE_W_MAX, TreeVerifier, TreeVerifyOutput, masked_argmax,
};
use kestrel_core::{ForwardCapture, ForwardState, ModelConfig, ModelWeights};

const SEED: u64 = 0x6b_65_73_74_72_65_6c;

/// Deterministic token corpus (the row-2 gate's generator).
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

/// First strict maximum (§7.5 argmax; the row-2 gate reference's
/// tie-break).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    u32::try_from(best).unwrap_or(u32::MAX)
}

/// First token id in `0..vocab` that is none of `not` — a wrong-draft
/// stand-in.
fn alt(vocab: usize, not: &[u32]) -> u32 {
    (0..u32::try_from(vocab).unwrap_or(u32::MAX))
        .find(|t| !not.contains(t))
        .expect("vocab larger than the excluded set")
}

/// The daemon-side session shape: forward state plus the post-stack
/// hidden of the last forwarded token (`Session::last_hidden` in
/// `kestreld`).
struct Session {
    state: ForwardState,
    hidden: Vec<f32>,
}

impl Session {
    fn prefill(&mut self, weights: &ModelWeights, prompt: &[u32]) {
        self.hidden = self
            .state
            .prefill(weights, prompt, None)
            .expect("prefill")
            .pop()
            .expect("prompt tail");
    }

    fn logits(&self, weights: &ModelWeights) -> Vec<f32> {
        self.state.logits(weights, &self.hidden).expect("logits")
    }

    fn decode(&mut self, weights: &ModelWeights, token: u32) {
        self.hidden = self
            .state
            .decode_step(weights, token, None)
            .expect("decode");
    }
}

/// Sequential decode reference: `n` argmax steps after the prompt, the
/// committed token sequence and the bitwise capture of the state.
fn sequential_run(
    config: &ModelConfig,
    weights: &ModelWeights,
    prompt: &[u32],
    n: usize,
) -> (Vec<u32>, ForwardCapture) {
    let mut s = Session {
        state: ForwardState::new(config),
        hidden: Vec::new(),
    };
    s.prefill(weights, prompt);
    let mut tokens = Vec::with_capacity(n);
    for _ in 0..n {
        let t = argmax(&s.logits(weights));
        s.decode(weights, t);
        tokens.push(t);
    }
    (tokens, s.state.capture())
}

/// One verify iteration against a chain draft: the daemon's cycle — the
/// seed is already committed and forwarded (its hidden is current), the
/// drafted chain hangs under it, the §7.5 walk forwards each accepted
/// node, and the burst is the accepted path plus the correction. The
/// correction is left unforwarded (it seeds the next iteration).
fn verify_iteration(
    session: &mut Session,
    weights: &ModelWeights,
    drafts: &[u32],
    max_accepted: usize,
) -> TreeVerifyOutput {
    let mut tree = DraftTree::root(argmax(&session.logits(weights)), 0);
    let mut parent = 0usize;
    for &d in drafts {
        if let Some(idx) = tree.add_child(parent, d, 0, NodeSource::Ngram) {
            parent = idx;
        }
    }
    let masks = vec![None; tree.len()];
    let mut verifier = TreeVerifier::new(&tree, &masks, max_accepted);
    loop {
        let logits = session.logits(weights);
        match verifier.decide(&logits) {
            Decision::Descend { node, token } => {
                session.decode(weights, token);
                verifier.descend(node);
            }
            Decision::Commit(_) | Decision::DeadEnd => break,
        }
    }
    verifier.finish()
}

/// THE oracle pin: with a perfect draft (the model's own argmax chain)
/// the verify bursts are token-exact against sequential decode, and
/// after the same committed stream the captures are bitwise equal —
/// the §12 Days 17–20 gate "byte-identical record/replay".
#[test]
fn perfect_draft_verify_is_token_exact_and_bitwise_the_sequential_run() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(12, config.vocab);
    let reference_len = 30;
    let (reference, _) = sequential_run(&config, &weights, &prompt, reference_len);

    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let mut produced: Vec<u32> = Vec::new();
    // Invariant: `produced == reference[..cursor]` — the committed
    // stream is the reference's own prefix.
    let mut cursor = 0usize;
    let mut next_seed: Option<u32> = None;
    let mut final_correction = 0u32;
    for _ in 0..3 {
        // The seed is the previous iteration's correction (the first
        // iteration's seed is the masked argmax over the prompt tail,
        // the daemon's `next_token` path); committing forwards it.
        let seed = next_seed
            .take()
            .unwrap_or_else(|| argmax(&session.logits(&weights)));
        session.decode(&weights, seed);
        if produced.is_empty() {
            produced.push(seed);
            cursor += 1;
        }
        // Perfect draft: the next six reference tokens (a full window
        // under the §7.3 `W ≤ 8` node cap: root + 7 drafts).
        let drafts: Vec<u32> = reference[cursor..(cursor + 6).min(reference.len())].to_vec();
        assert!(!drafts.is_empty(), "reference continues the stream");
        let out = verify_iteration(&mut session, &weights, &drafts, 7);
        assert_eq!(
            out.accepted_depth as usize,
            drafts.len(),
            "every correct draft token is accepted (§7.5)"
        );
        produced.extend_from_slice(&out.committed);
        cursor += out.committed.len();
        final_correction = out.correction;
        next_seed = Some(out.correction);
    }
    assert_eq!(
        produced,
        reference[..produced.len()],
        "verify bursts are token-exact against sequential decode (§7.5)"
    );
    assert!(
        produced.len() > 12,
        "three iterations produced a stream ({})",
        produced.len()
    );

    // The final correction forwards as the next iteration's seed; after
    // the same committed stream the captures are bitwise equal.
    session.decode(&weights, final_correction);
    let (full_reference, seq_capture) = sequential_run(&config, &weights, &prompt, produced.len());
    assert_eq!(
        produced,
        full_reference[..produced.len()],
        "stream stays exact with the final correction forwarded"
    );
    assert_eq!(
        session.state.capture(),
        seq_capture,
        "byte-identical record/replay: committed state is bitwise the sequential run's"
    );
}

/// A wrong draft never bends the stream: the accepted prefix stays the
/// model's argmax chain, the correction is the model's own next token,
/// and the committed state is the sequential run's.
#[test]
fn wrong_draft_commits_the_sequential_argmax() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(10, config.vocab);
    let (reference, _) = sequential_run(&config, &weights, &prompt, 4);

    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let seed = argmax(&session.logits(&weights));
    session.decode(&weights, seed);
    assert_eq!(seed, reference[0], "seed is the sequential first token");

    // Draft agrees for two levels, then diverges: the depth-3 child is
    // anything but the model's argmax at that position.
    let wrong = alt(config.vocab, &[reference[3]]);
    let drafts = [reference[1], reference[2], wrong, wrong];
    let out = verify_iteration(&mut session, &weights, &drafts, 7);
    assert_eq!(out.accepted_depth, 2, "only the agreeing prefix accepts");
    assert_eq!(
        out.correction, reference[3],
        "correction is the model's argmax"
    );
    assert_eq!(out.rejected, 2, "the diverged tail rejects");

    let mut produced = vec![seed];
    produced.extend_from_slice(&out.committed);
    assert_eq!(
        produced, reference,
        "committed stream is the sequential run (§7.5)"
    );

    // The correction forwards as the next seed; the state is bitwise
    // the sequential run's (the §12 record/replay gate).
    session.decode(&weights, out.correction);
    let (_, seq_capture) = sequential_run(&config, &weights, &prompt, 4);
    assert_eq!(session.state.capture(), seq_capture);
}

/// §7.3 "merges n-gram branch + MTP branch + forced tokens
/// (shared-prefix dedupe; root = last committed token)": sibling
/// hypotheses compete; only the argmax-matching branch is walked, the
/// others reject without touching the state.
#[test]
fn branching_tree_takes_the_matching_branch() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(8, config.vocab);
    let (reference, _) = sequential_run(&config, &weights, &prompt, 3);

    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let seed = argmax(&session.logits(&weights));
    session.decode(&weights, seed);
    assert_eq!(seed, reference[0]);

    let mut tree = DraftTree::root(seed, 0);
    let wrong_a = alt(config.vocab, &[reference[1]]);
    let wrong_b = alt(config.vocab, &[reference[1], wrong_a]);
    let a = tree
        .add_child(0, wrong_a, 0, NodeSource::Ngram)
        .expect("sibling a");
    let _good = tree
        .add_child(0, reference[1], 0, NodeSource::Ngram)
        .expect("matching branch");
    let _b = tree
        .add_child(0, wrong_b, 0, NodeSource::Ngram)
        .expect("sibling b");
    // Branches under a rejected sibling are never walked.
    let _ = tree
        .add_child(a, wrong_a, 0, NodeSource::Ngram)
        .expect("a's subtree");
    let _ = tree
        .add_child(a, wrong_b, 0, NodeSource::Ngram)
        .expect("a's subtree");

    let masks = vec![None; tree.len()];
    let mut verifier = TreeVerifier::new(&tree, &masks, 7);
    let mut forwards = 0usize;
    loop {
        let logits = session.logits(&weights);
        match verifier.decide(&logits) {
            Decision::Descend { node, token } => {
                session.decode(&weights, token);
                verifier.descend(node);
                forwards += 1;
            }
            Decision::Commit(_) | Decision::DeadEnd => break,
        }
    }
    let out = verifier.finish();
    assert_eq!(forwards, 1, "only the matching branch is forwarded");
    assert_eq!(out.accepted_depth, 1);
    assert_eq!(out.correction, reference[2]);
    assert_eq!(
        out.rejected, 4,
        "two siblings + one sibling's subtree reject"
    );
    assert_eq!(out.committed, vec![reference[1], reference[2]]);
}

/// §7.3 "The gap thread prunes grammar-invalid nodes via
/// `node_active`": a mask that forbids the drafted token forces the
/// correction to the masked argmax; an empty mask row is a dead end.
#[test]
fn grammar_mask_forces_the_correction_and_detects_dead_ends() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(8, config.vocab);
    let (reference, _) = sequential_run(&config, &weights, &prompt, 3);

    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let seed = argmax(&session.logits(&weights));
    session.decode(&weights, seed);
    assert_eq!(seed, reference[0]);

    // Mask forbids the model's argmax at the root: the drafted child
    // (the argmax) can no longer match, so the walk commits the best
    // *allowed* token.
    let banned = reference[1];
    let allowed = alt(config.vocab, &[banned]);
    let mut row = vec![0u64; config.vocab.div_ceil(64)];
    let a_idx = usize::try_from(allowed).unwrap_or(0);
    row[a_idx / 64] |= 1u64 << (a_idx % 64);
    let mut tree = DraftTree::root(seed, 0);
    let _child = tree
        .add_child(0, banned, 0, NodeSource::Ngram)
        .expect("draft");
    let masks = vec![Some(row), None];
    let mut verifier = TreeVerifier::new(&tree, &masks, 7);
    let decision = verifier.decide(&session.logits(&weights));
    assert!(
        matches!(decision, Decision::Commit(c) if c == allowed),
        "masked walk commits the best allowed token, not the drafted one"
    );
    let out = verifier.finish();
    assert_eq!(out.accepted_depth, 0);
    assert_eq!(out.committed, vec![allowed]);

    // Empty mask row: §9 grammar dead end.
    let masks = vec![Some(Vec::new()), None];
    let mut verifier = TreeVerifier::new(&tree, &masks, 7);
    assert_eq!(
        verifier.decide(&session.logits(&weights)),
        Decision::DeadEnd,
        "an empty mask row reports the dead end"
    );
}

/// The §7.3 window cap (`W ≤ 8` nodes) and the burst-budget cap
/// (§2.2 "One `E2aSlot` per iteration carries up to 8 committed tokens")
/// both bound the walk: node overflows refuse, and a capped verifier
/// terminates early committing the argmax as correction.
#[test]
fn tree_and_burst_caps_bound_the_walk() {
    let mut tree = DraftTree::root(1, 0);
    let mut last = 0usize;
    for _ in 0..TREE_W_MAX {
        let token = u32::try_from(tree.len()).unwrap_or(u32::MAX) + 1;
        match tree.add_child(last, token, 0, NodeSource::Ngram) {
            Some(idx) => last = idx,
            None => break,
        }
    }
    assert_eq!(tree.len(), TREE_W_MAX, "node cap pins the §7.3 W ≤ 8 tree");
    assert!(
        tree.add_child(last, 9_999, 0, NodeSource::Ngram).is_none(),
        "no node lands past the cap"
    );

    // Burst cap: max_accepted = 2 over a 5-deep perfect draft commits
    // exactly 2 accepted + the argmax correction (a 3-token burst).
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(9, config.vocab);
    let (reference, _) = sequential_run(&config, &weights, &prompt, 5);
    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let seed = argmax(&session.logits(&weights));
    session.decode(&weights, seed);
    let drafts: Vec<u32> = reference[1..5].to_vec();
    let out = verify_iteration(&mut session, &weights, &drafts, 2);
    assert_eq!(out.accepted_depth, 2, "the cap stops acceptance");
    assert_eq!(
        out.correction, reference[3],
        "capped walk commits the argmax"
    );
    assert_eq!(
        out.committed.len(),
        3,
        "burst stays inside the 8-token slot"
    );
}

/// No draft at all (§7.2 miss): the walk degenerates to the previous
/// single-token iteration — burst = the model's argmax, depth 0.
#[test]
fn empty_draft_degenerates_to_the_single_token_iteration() {
    let config = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&config, SEED);
    let prompt = corpus(6, config.vocab);
    let (reference, _) = sequential_run(&config, &weights, &prompt, 2);
    let mut session = Session {
        state: ForwardState::new(&config),
        hidden: Vec::new(),
    };
    session.prefill(&weights, &prompt);
    let seed = argmax(&session.logits(&weights));
    session.decode(&weights, seed);
    assert_eq!(seed, reference[0]);

    let tree = DraftTree::root(seed, 0);
    let masks = vec![None];
    let mut verifier = TreeVerifier::new(&tree, &masks, 7);
    let decision = verifier.decide(&session.logits(&weights));
    let Decision::Commit(c) = decision else {
        panic!("childless root must commit");
    };
    assert_eq!(c, reference[1]);
    let out = verifier.finish();
    assert_eq!(out.committed, vec![reference[1]]);
    assert_eq!(out.accepted_depth, 0);
    assert_eq!(out.rejected, 0);
}

/// `masked_argmax` is the §9 `sample_mask` bitwise-AND semantics with
/// the first strict maximum tie-break; mask words past the vocab are
/// ignored.
#[test]
fn masked_argmax_semantics() {
    let logits = [1.0f32, 3.0, 2.0, 3.0];
    assert_eq!(
        masked_argmax(&logits, None),
        Some(1),
        "first strict maximum wins"
    );
    let mask = [0b1010u64]; // tokens 1 and 3 allowed
    assert_eq!(
        masked_argmax(&logits, Some(&mask)),
        Some(1),
        "tie keeps the first allowed"
    );
    let mask = [0b0100u64]; // only token 2
    assert_eq!(masked_argmax(&logits, Some(&mask)), Some(2));
    assert_eq!(
        masked_argmax(&logits, Some(&[])),
        None,
        "empty mask = dead end"
    );
    let mask = [0u64, 0b1u64]; // token 64 — past the logits
    assert_eq!(
        masked_argmax(&logits, Some(&mask)),
        None,
        "out-of-range bits drop"
    );
    assert_eq!(masked_argmax(&[], None), None, "empty logits = dead end");
}
