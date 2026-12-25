//! Tree-verify gap-share bench (`docs/ARCHITECTURE.md` §12, Days 17–20,
//! the row's "tree verify" noun): the host decision work one verify
//! iteration adds to the §6 gap step ("read tree → prune → hash →
//! gather → masks → signal") — the §7.3 tree build (the root's
//! commit-time draft plus the per-node §7.2 probes over the node paths)
//! and the §7.5 walk decisions (the argmax comparison that accepts a
//! drafted child or commits the correction). The forward itself is the
//! decode path the row-3 benches measure; this bench pins the decision
//! layer's share at the §7.2 full table geometry (`NGRAM_SLOTS` = 2²²
//! slots × 8 B).
//!
//! Gate: **p99 < 50 µs** — the plan budgets the whole gap step at
//! 50–300 µs (§6), whose tight floor (the n-gram insert+draft share,
//! pinned by the row-4 bench) is 50 µs; the tree build is the same
//! hash-table work plus the walk's argmax scans, so the pair must sit
//! inside the same floor. (At production vocab the walk's argmax is the
//! §9 `sample_mask` fused apply, ≈10 µs on device; the CPU scan here is
//! the fail-open reference path the §7.4 controller's "≈1 µs" decision
//! budget plugs into.) Run with `cargo test -p kestreld --bench
//! tree_verify` (also runs in CI).

use std::time::Instant;

use kestrel_core::{Decision, DraftTree, NodeSource, TreeVerifier};
use kestrel_metal::cpu_ref::{NGRAM_SLOTS, ngram_bulk_insert_cpu, ngram_draft_cpu};

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

fn main() {
    const ITERS: usize = 20_000;
    const HISTORY: usize = 4096;
    const VOCAB: usize = 512;
    // A synthetic history with plenty of repeated n-grams (tokens mod a
    // small vocabulary), so every node's §7.2 probe walks real chains —
    // the depth the daemon actually drafts from.
    let mut history: Vec<u32> = (0..HISTORY)
        .map(|i| u32::try_from((i * 131) % VOCAB).unwrap_or(0))
        .collect();
    let mut table = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut table, &history, 0, HISTORY).expect("seed bulk insert");

    let mut builds = Vec::with_capacity(ITERS);
    let mut walks = Vec::with_capacity(ITERS);
    let mut accepted_total = 0usize;
    // Synthetic logits with a deterministic argmax that matches the
    // first drafted child (the §7.2 source-3 grammar-forced shape): the
    // walk descends the full window — the decision-heavy path. The
    // commit-time insert is the row-4 bench's quantity; this bench
    // starts from the just-taken draft, exactly as the generation loop
    // does after `commit_decode_step`.
    for pos in HISTORY..HISTORY + ITERS {
        // The pushed tokens continue the seeded generator, so the
        // last-3 of the history is an indexed 3-gram and every probe
        // hits real chains (the repeated-span structured trace the
        // row's exit gate measures).
        history.push(u32::try_from((pos * 131) % VOCAB).unwrap_or(0));
        // §7.3 tree build: root draft (the commit-time query) + BFS
        // expansion, every deeper node probing its own path.
        let start = Instant::now();
        let mut tree = DraftTree::root(history[pos], 0);
        let mut root_draft = ngram_draft_cpu(&table, &history, pos);
        let mut i = 0usize;
        while i < tree.len() && tree.len() < 8 {
            let node_drafts: Vec<u32> = if i == 0 {
                std::mem::take(&mut root_draft)
            } else {
                let path = tree.path_tokens(i);
                ngram_draft_cpu(&table, &path, path.len().saturating_sub(1))
            };
            for token in node_drafts {
                if tree.len() >= 8 {
                    break;
                }
                tree.add_child(i, token, 0, NodeSource::Ngram);
            }
            i += 1;
        }
        builds.push(start.elapsed().as_nanos());

        // §7.5 walk: masked argmax per visited node; the synthetic
        // logits make the argmax the first child's token, so every
        // level descends until the acceptance cap or a childless node.
        let start = Instant::now();
        let masks = vec![None; tree.len()];
        let mut verifier = TreeVerifier::new(&tree, &masks, 7);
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
        accepted_total += verifier.accepted().len();
        walks.push(start.elapsed().as_nanos());
    }

    let combined: Vec<u128> = builds
        .iter()
        .zip(walks.iter())
        .map(|(a, b)| a + b)
        .collect();
    let mut combined_sorted = combined.clone();
    combined_sorted.sort_unstable();
    println!("tree-verify decision share over {NGRAM_SLOTS} slots, {ITERS} iterations:");
    println!(
        "  build   p50 {:>8.3} µs  p90 {:>8.3} µs  p99 {:>8.3} µs",
        percent(&builds, 0.50),
        percent(&builds, 0.90),
        percent(&builds, 0.99),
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
        "  acceptance {:.2} accepted drafts/iteration (the §7.3 8-node window: a full \
         level-1 fan-out spends the node budget — depth-first chain shapes are \
         the §7.4 controller slice)",
        accepted_total as f64 / ITERS as f64
    );
    assert!(
        p99 < 50.0,
        "tree-verify decision share p99 {p99:.3} µs exceeds the 50 µs gate"
    );
    println!("gate PASS");
}
