//! Row 4 slice-1 gap-thread bench (`docs/ARCHITECTURE.md` §12, Days
//! 17–20): the §6 gap thread's n-gram share — the per-commit
//! `ngram_insert` (the committed token's 3-gram + 2-gram into the
//! open-addressed table) plus the standard-mode `ngram_draft` (last-3,
//! fallback last-2, ≤ 6 continuations) — measured over the full §7.2
//! table geometry (`NGRAM_SLOTS` = 2²² slots × 8 B).
//!
//! Gate: **p99 < 50 µs**. The plan budgets the whole gap step ("read
//! tree → prune → hash → gather → masks → signal") at 50–300 µs (§6),
//! and the Days 13–16 row pinned the engram gather's share at <300 µs —
//! the n-gram index is pure hash-table work with "zero weight traffic"
//! (§7.2), so its share must sit an order under the tightest floor.
//! Run with `cargo test -p kestrel-metal --bench ngram_draft` (also
//! runs in CI).

use std::time::Instant;

use kestrel_metal::cpu_ref::{
    NGRAM_DRAFT_TOKENS, NGRAM_SLOTS, ngram_bulk_insert_cpu, ngram_draft_cpu, ngram_insert_cpu,
};

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    const ITERS: usize = 20_000;
    const HISTORY: usize = 4096;
    // A synthetic history with plenty of repeated n-grams (tokens mod a
    // small vocabulary), so the probe chains are the real depth the
    // daemon drafts from — not a degenerate empty table.
    let mut history: Vec<u32> = (0..HISTORY)
        .map(|i| u32::try_from((i * 131 + i / 17) % 512).unwrap_or(0))
        .collect();
    let mut table = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut table, &history, 0, HISTORY).expect("seed bulk insert");

    let mut inserts = Vec::with_capacity(ITERS);
    let mut drafts = Vec::with_capacity(ITERS);
    // The committed token cycles through the vocabulary so the insert
    // always lands (the table fills with ~ITERS entries, well under the
    // §7.2 sizing); positions run HISTORY..HISTORY+ITERS.
    let token_seq = (0..ITERS).map(|i| (i * 7 + i / 512) % 512);
    let positions = HISTORY..HISTORY + ITERS;
    for (pos, token) in positions.zip(token_seq) {
        history.push(u32::try_from(token).expect("vocab fits u32"));
        let start = Instant::now();
        ngram_insert_cpu(&mut table, &history, pos).expect("insert");
        inserts.push(start.elapsed().as_nanos());
        let start = Instant::now();
        let draft = ngram_draft_cpu(&table, &history, pos);
        drafts.push(start.elapsed().as_nanos());
        assert!(draft.len() <= NGRAM_DRAFT_TOKENS);
    }

    inserts.sort_unstable();
    drafts.sort_unstable();
    let combined: Vec<u128> = inserts
        .iter()
        .zip(&drafts)
        .map(|(a, b)| a + b)
        .collect::<Vec<_>>();
    let mut combined_sorted = combined.clone();
    combined_sorted.sort_unstable();
    println!("n-gram gap share over {NGRAM_SLOTS} slots, {ITERS} iterations:");
    println!(
        "  insert  p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&inserts, 0.50),
        percent(&inserts, 0.90),
        percent(&inserts, 0.99),
    );
    println!(
        "  draft   p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&drafts, 0.50),
        percent(&drafts, 0.90),
        percent(&drafts, 0.99),
    );
    let p99 = percent(&combined_sorted, 0.99);
    println!("  combined p99 {p99:.3} µs (gate < 50 µs)");
    assert!(
        p99 < 50.0,
        "n-gram gap share p99 {p99:.3} µs exceeds the 50 µs gate"
    );
    println!("gate PASS");
}
