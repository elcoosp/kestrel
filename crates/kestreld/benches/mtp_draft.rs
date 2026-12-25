//! MTP-chain gap-share bench (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! the row's "block-parallel/sequential MTP chain" noun): the host
//! decision work one verify iteration's §7.2 source-2 chain adds to
//! the §6 gap step ("read tree → prune → hash → gather → masks →
//! signal") — the §7.3 merge of the chain into the draft tree
//! (shared-prefix dedupe under the §7.4 leaf admission) and the walk
//! decisions the merged window adds. The chain's numeric passes and
//! per-pass masked argmax (the "`rmsnorm → mtp_block → shared lm_head
//! rows (masked) → sample`" sequence) are §7.2 "run at the end of
//! `CB_B`" head work in the plan's execution model, like the forward's
//! own math — the row-3 benches price that side, this bench prices the
//! decision layer.
//!
//! Gate: **p99 < 50 µs** — the plan budgets the whole gap step at
//! 50–300 µs (§6), whose tight floor is 50 µs (the row-4 n-gram
//! bench's insert+draft share). The decision-layer geometry is the
//! small reference model's (the tree-verify and exact-copy benches pin
//! the same share at the same vocab, so the floor compares like with
//! like); the numeric report below runs the plan's `d_model` (§0.3).
//! Run with `cargo test -p kestreld --bench mtp_draft` (also runs in
//! CI).

use std::time::Instant;

use kestrel_core::{
    Decision, DraftTree, ModelConfig, ModelWeights, MtpStepper, NodeSource, TreeVerifier,
};

const ITERS: usize = 4_000;
const NUMERIC_ITERS: usize = 20;
const DEPTH: usize = 3;
/// The decision-layer geometry is the small reference model's (the
/// tree-verify and exact-copy benches pin the same share at the same
/// vocab); the numeric report runs the plan's `d_model` (§0.3).
const VOCAB: usize = 512;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    let mut config = ModelConfig::for_test();
    config.d_model = 2_048;
    config.vocab = VOCAB;
    let weights = ModelWeights::for_config(&config, 0xDA0);
    // The §9 mask-row scale at this vocab: half allowed (a permissive
    // structured span — the widest rows the mask cache serves before
    // the allowed-list form takes over).
    let mask: Vec<u64> = (0..VOCAB.div_ceil(64))
        .map(|w| {
            if w % 2 == 0 {
                u64::MAX
            } else {
                0x5555_5555_5555_5555
            }
        })
        .collect();
    let hidden: Vec<f32> = (0..config.d_model)
        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
        .collect();
    numeric_reference(&weights, &mask, &hidden);
    decision_share();
}

/// Reference numeric chain (informational, not gated): `d` sequential
/// "`rmsnorm → mtp_block → shared lm_head rows (masked) → sample`"
/// passes from the accepted position's hidden — the §7.2 "run at the
/// end of `CB_B`" GPU work at the plan's `d_model`; the host reference
/// here is the fail-open path's cost (row-3 forward-bench scale).
fn numeric_reference(weights: &ModelWeights, mask: &[u64], hidden: &[f32]) {
    let mut numeric_ns = 0u128;
    for _ in 0..NUMERIC_ITERS {
        let start = Instant::now();
        let mut stepper = MtpStepper::new(weights, hidden).expect("stepper");
        for _ in 0..DEPTH {
            if stepper.step(Some(mask)).expect("pass").is_none() {
                break;
            }
        }
        numeric_ns += start.elapsed().as_nanos();
    }
    println!(
        "  numeric chain (rmsnorm → mtp_block → masked rows, d = {DEPTH}): {:.3} \
         ms/pass-triplet — the §7.2 `CB_B`-tail GPU work; the host reference is \
         the fail-open path (row-3 forward-bench scale)",
        numeric_ns as f64 / 1_000_000.0 / NUMERIC_ITERS as f64
    );
}

/// The gated decision share: per iteration the gap thread merges the
/// chain's drafts into the window's §7.3 tree (shared-prefix dedupe
/// under the §7.4 leaf admission) and decides the merged window's
/// walk — the two quantities the MTP slice adds to the 50–300 µs gap
/// budget (§6).
fn decision_share() {
    // The chain's drafts (the numeric passes' output, as the daemon's
    // `mtp_draft_chain` produces them: the forced span's tokens with
    // their DFA steps — deterministic, so the merge below is the real
    // §7.3 shared-prefix work).
    let mut merges = Vec::with_capacity(ITERS);
    let mut walks = Vec::with_capacity(ITERS);
    let mut merged_total = 0usize;
    for i in 0..ITERS {
        let mut drafts = Vec::with_capacity(DEPTH);
        for pass in 0..DEPTH {
            let pick = u32::try_from((i * 131 + pass * 37 + 5) % VOCAB).unwrap_or(0);
            let dfa = (u32::try_from(pass).unwrap_or(0) + 1) % 4;
            drafts.push((pick, dfa));
        }

        // §7.3 merge (gated decision share): the chain hangs off the
        // root of a pre-built n-gram tree under the §7.4 leaf
        // admission (always-admit here: the prior-rate regime the
        // first windows run in).
        let start = Instant::now();
        let mut tree = DraftTree::root(u32::try_from((i * 131) % VOCAB).unwrap_or(0), 0);
        for t in 0..4u32 {
            tree.add_child(
                0,
                (t * 37 + 5) % u32::try_from(VOCAB).unwrap_or(1),
                0,
                NodeSource::Ngram,
            );
        }
        let added = tree.attach_chain(0, &drafts, NodeSource::Mtp, &mut |_, _| true);
        merged_total += added;
        merges.push(start.elapsed().as_nanos());

        // §7.5 walk decisions over the merged window: the synthetic
        // logits make the argmax the first child's token (the
        // grammar-forced shape the forced regime runs), so the walk
        // descends until the acceptance cap or a childless node — the
        // decision-heavy path.
        let start = Instant::now();
        let walk_masks: Vec<Option<Vec<u64>>> = vec![None; tree.len()];
        let mut verifier = TreeVerifier::new(&tree, &walk_masks, 7);
        let mut cur = 0usize;
        let mut logits = vec![0.0f32; VOCAB];
        loop {
            let child = tree.children(cur).into_iter().next();
            logits.fill(0.0);
            let pick = child
                .and_then(|c| tree.node(c).map(|n| n.token))
                .unwrap_or(u32::try_from(VOCAB - 1).unwrap_or(u32::MAX));
            let idx = usize::try_from(pick).unwrap_or(0);
            if idx < VOCAB {
                logits[idx] = 1.0;
            }
            match verifier.decide(&logits) {
                Decision::Descend { node, .. } => {
                    verifier.descend(node);
                    cur = node;
                }
                Decision::Commit(_) | Decision::DeadEnd => break,
            }
        }
        walks.push(start.elapsed().as_nanos());
    }

    let combined: Vec<u128> = merges
        .iter()
        .zip(walks.iter())
        .map(|(a, b)| a + b)
        .collect();
    let mut combined_sorted = combined.clone();
    combined_sorted.sort_unstable();
    println!("MTP-chain decision share, {ITERS} iterations at d = {DEPTH}:");
    println!(
        "  merge   p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&merges, 0.50),
        percent(&merges, 0.90),
        percent(&merges, 0.99),
    );
    println!(
        "  walk    p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&walks, 0.50),
        percent(&walks, 0.90),
        percent(&walks, 0.99),
    );
    let p99 = percent(&combined_sorted, 0.99);
    println!("  combined p99 {p99:.3} µs (gate < 50 µs)");
    println!(
        "  merged {:.2}/iteration (the §7.3 dedupe reuses the n-gram branch's \
         shared prefixes)",
        merged_total as f64 / ITERS as f64
    );
    assert!(
        p99 < 50.0,
        "MTP chain decision p99 {p99:.3} µs exceeds the 50 µs gap-share gate"
    );
    println!("gate PASS");
}
