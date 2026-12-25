//! `ExactCopy` gap-share bench (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! the row's "`ExactCopy` W=16 linear variant" noun): the host decision
//! work one long-span iteration adds to the §6 gap step — the §7.2.1
//! matcher over the session index (probe the last-4 key's chain, verify
//! each candidate's tokens, assemble the verbatim continuations), the
//! §7.3 linear chain build with the grammar prune, and the §7.5 walk
//! decisions the chain adds. The forward itself is the decode path the
//! row-3 benches measure; this bench pins the decision layer's share at
//! the §7.2 full table geometry (`NGRAM_SLOTS` = 2²² slots × 8 B), both
//! trigger paths:
//!
//! - **miss** — an ambiguous last-4 (the history cycles a repeating
//!   pattern, so the query's 4-gram has two prior occurrences): the
//!   matcher verifies candidates until the uniqueness precondition
//!   fails and the iteration falls through to the hybrid-tree path
//!   (the `tree_verify` bench's quantity);
//! - **hit** — a unique prior occurrence inside the appended "Tier 1
//!   file" span: the matcher returns 15 verbatim continuations, the
//!   chain builds, and the walk accepts the full `W = 16` window (the
//!   §7.2 source-3 forced shape: the masked argmax is the drafted
//!   token).
//!
//! Gate: **p99 < 50 µs** — the plan budgets the whole gap step at
//! 50–300 µs (§6), whose tight floor (the n-gram insert+draft share) is
//! 50 µs; the exact-copy decision is the same hash-table work plus a
//! linear walk, so it must sit inside the same floor. Run with `cargo
//! test -p kestreld --bench exact_copy` (also runs in CI).

use std::time::Instant;

use kestrel_core::tree::{Decision, DraftTree, EXACT_COPY_W, TreeVerifier, exact_copy_chain};
use kestrel_metal::cpu_ref::{
    NGRAM_SLOTS, exact_copy_cpu, ngram_bulk_insert_cpu, ngram_insert_cpu,
};

const ITERS: usize = 20_000;
const HIT_ITERS: usize = 3_000;
const SPAN: usize = 4096;
const CYCLE: usize = 2048;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

/// The miss path: an ambiguous 4-gram (two prior occurrences). The
/// pattern cycles every `CYCLE` tokens, so the query's 4-gram repeats
/// twice before the history's end — the matcher walks the chain,
/// verifies both candidates token-for-token, and reports no match (the
/// tree path serves the iteration instead).
fn run_miss_phase() -> Vec<u128> {
    let pattern: Vec<u32> = (0..3 * CYCLE + ITERS)
        .map(|i| u32::try_from((i % CYCLE) * 131 % CYCLE + 1).unwrap_or(0))
        .collect();
    let mut table = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut table, &pattern, 0, 3 * CYCLE).expect("seed bulk insert");
    let mut miss_history = pattern;
    let mut misses = Vec::with_capacity(ITERS);
    for pos in 3 * CYCLE..3 * CYCLE + ITERS {
        miss_history.push(miss_history[pos]);
        ngram_insert_cpu(&mut table, &miss_history, pos).expect("commit insert");
        let start = Instant::now();
        let matched = exact_copy_cpu(&table, &miss_history, pos);
        debug_assert!(matched.is_none(), "the cycled pattern stays ambiguous");
        misses.push(start.elapsed().as_nanos());
    }
    misses
}

/// The hit path: the verbatim-copy replay. Each iteration pushes the
/// next file token — the last-4 of the history is the replay window's
/// own 4-gram, whose unique prior occurrence is the span's (the e2e
/// fixture's shape) — so the matcher returns 15 verbatim continuations
/// and the §7.3 chain builds.
fn run_hit_phase() -> (Vec<u128>, Vec<u128>, usize) {
    let file: Vec<u32> = (1..=SPAN as u32).collect();
    let mut history: Vec<u32> = file.clone();
    let mut table = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("seed bulk insert");
    let words = (SPAN + 1).div_ceil(64);
    let mut logits = vec![0.0f32; SPAN + 1];
    let mut hits = Vec::with_capacity(HIT_ITERS);
    let mut walks = Vec::with_capacity(HIT_ITERS);
    let mut accepted_total = 0usize;
    for pos in SPAN..SPAN + HIT_ITERS {
        history.push(file[(pos - SPAN) % SPAN]);
        ngram_insert_cpu(&mut table, &history, pos).expect("commit insert");
        // §7.2.1 matcher + §7.3 chain build — the trigger's host cost.
        let start = Instant::now();
        let built = exact_copy_cpu(&table, &history, pos).and_then(|m| {
            exact_copy_chain(
                history[pos],
                0,
                &m.continuations,
                EXACT_COPY_W,
                &mut |_, s| Some(s),
            )
        });
        hits.push(start.elapsed().as_nanos());
        // §7.5 walk over the built chain: each node's mask allows only
        // its drafted child (the §9 masked path — the §7.2 source-3
        // forced shape), so every level descends until the chain ends.
        if let Some(tree) = built {
            let masks: Vec<Option<Vec<u64>>> = (0..tree.len())
                .map(|i| {
                    let mut row = vec![0u64; words];
                    let allowed = tree
                        .children(i)
                        .first()
                        .and_then(|c| tree.node(*c))
                        .map_or(0u32, |n| n.token);
                    let idx = usize::try_from(allowed).unwrap_or(0);
                    row[idx / 64] |= 1u64 << (idx % 64);
                    Some(row)
                })
                .collect();
            let start = Instant::now();
            accepted_total += walk_chain(&tree, &masks, &mut logits);
            walks.push(start.elapsed().as_nanos());
        }
    }
    (hits, walks, accepted_total)
}

/// One full-acceptance walk: the lit logit is the drafted child's own
/// token, so the masked argmax descends the chain until the window or
/// the chain ends. Returns the accepted draft count.
fn walk_chain(tree: &DraftTree, masks: &[Option<Vec<u64>>], logits: &mut [f32]) -> usize {
    let mut verifier = TreeVerifier::new(tree, masks, EXACT_COPY_W - 1);
    let mut cur = 0usize;
    let mut lit = usize::MAX;
    loop {
        let child = tree.children(cur).into_iter().next();
        if lit < logits.len() {
            logits[lit] = 0.0;
        }
        let pick = child
            .and_then(|c| tree.node(c).map(|n| n.token))
            .unwrap_or(0);
        lit = usize::try_from(pick).unwrap_or(0);
        logits[lit] = 1.0;
        match verifier.decide(logits) {
            Decision::Descend { node, .. } => {
                verifier.descend(node);
                cur = node;
            }
            Decision::Commit(_) | Decision::DeadEnd => break,
        }
    }
    verifier.accepted().len()
}

fn main() {
    let misses = run_miss_phase();
    let (hits, walks, accepted_total) = run_hit_phase();

    let mut miss_sorted = misses.clone();
    miss_sorted.sort_unstable();
    let mut hit_sorted = hits.clone();
    hit_sorted.sort_unstable();
    let mut walk_sorted = walks.clone();
    walk_sorted.sort_unstable();
    println!("exact-copy decision share over {NGRAM_SLOTS} slots, {ITERS} iterations/path:");
    println!(
        "  matcher miss (ambiguous)  p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&miss_sorted, 0.50),
        percent(&miss_sorted, 0.90),
        percent(&miss_sorted, 0.99),
    );
    println!(
        "  matcher+build hit         p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&hit_sorted, 0.50),
        percent(&hit_sorted, 0.90),
        percent(&hit_sorted, 0.99),
    );
    println!(
        "  §7.5 walk hit             p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&walk_sorted, 0.50),
        percent(&walk_sorted, 0.90),
        percent(&walk_sorted, 0.99),
    );
    let mut combined: Vec<u128> = misses.clone();
    for (hit, walk) in hits.iter().zip(walks.iter()) {
        combined.push(hit + walk);
    }
    combined.sort_unstable();
    let p99 = percent(&combined, 0.99);
    println!("  combined p99 {p99:.3} µs (gate < 50 µs)");
    println!(
        "  acceptance {:.2} accepted drafts/hit iteration (the §7.3 W=16 window: the full \
         chain accepts — multi-slot §2.2 bursts)",
        accepted_total as f64 / walks.len().max(1) as f64
    );
    assert!(
        p99 < 50.0,
        "exact-copy decision share p99 {p99:.3} µs exceeds the 50 µs gate"
    );
    println!("gate PASS");
}
