//! Head-sampler gap-share bench (`docs/ARCHITECTURE.md` §12, Days 21–23,
//! the row's masked head + fused sampler + forced tokens): the host
//! decision work one decode iteration adds to the §6 gap step for the
//! §9 grammar path — the DFA advance, the forced-token probe (§7.2
//! source 3), the §9 mask-row fetch (the T1 gap thread's LRU), the
//! per-node row union the masked head stages (the §5.6 "tree candidate
//! ids ∪ grammar allowed-set" row set) and the masked argmax scan the
//! decision runs over the row's allowed set (row-proportional: the
//! `next_token` scan iterates the mask row's set bits, never the full
//! vocab).
//!
//! The §9 "fused apply ≈10 µs" (the full-logits bitwise AND) is the
//! device seam — the wired `sample_mask`/`sample_argmax_*` kernels the
//! row adds; the CPU mirror ([`apply_mask_row_cpu`] +
//! [`sample_argmax_cpu`]) is the fail-open verification's reference,
//! measured here ungated (its absolute cost is the host's, not the gap
//! budget's).
//!
//! Gate: **p99 < 50 µs** — the §6 gap budget's tight floor (the same
//! gate the row-4 n-gram bench pins; §9's own visible budget is
//! "<30 µs: DFA advance ≈2 µs + row fetch ≈6 µs + fused apply ≈10 µs").
//! At the §0.3 test geometry (the same 512-token vocab the row's other
//! decision benches pin — `tree_verify`, `mtp_draft`, `mtp_tail`): rows are 8
//! words, the union spans the 8-node §7.3 window.
//!
//! Run with `cargo test -p kestreld --bench head_sampler` (also runs in
//! CI).

use std::time::Instant;

use kestrel_grammar::{MaskCache, TokenDfa};
use kestrel_metal::cpu_ref::{apply_mask_row_cpu, sample_argmax_cpu};

const VOCAB: usize = 512;
const STATES: usize = 64;
const ITERS: usize = 20_000;
const NODES: usize = 8;

fn percent(sorted: &[u128], p: f64) -> f64 {
    let idx = ((sorted.len() as f64 - 1.0) * p).round() as usize;
    let idx = idx.min(sorted.len() - 1);
    f64::from(u32::try_from(sorted[idx]).unwrap_or(u32::MAX)) / 1_000.0
}

/// A synthetic grammar with ~4-way branching per state (the
/// structured-span shape the masked head serves).
fn branching_dfa(vocab: usize, states: usize, fanout: usize) -> TokenDfa {
    let mut dfa = TokenDfa::new(vocab);
    for s in 0..states {
        for k in 0..fanout {
            let token = (s * fanout + k) % vocab;
            dfa.add_transition(s, u32::try_from(token).unwrap_or(u32::MAX), s + 1);
        }
    }
    dfa.set_accepting(states, None);
    dfa
}

/// A literal chain (§7.2 source 3): every state leaves exactly one
/// legal continuation — the forced-token shape.
fn forced_dfa(vocab: usize, len: usize) -> TokenDfa {
    let mut dfa = TokenDfa::new(vocab);
    for (i, t) in (7..7 + len).enumerate() {
        dfa.add_transition(i, u32::try_from(t % vocab).unwrap_or(u32::MAX), i + 1);
    }
    dfa.set_accepting(len, None);
    dfa
}

fn synthetic_logits(vocab: usize) -> Vec<f32> {
    (0..vocab)
        .map(|i| ((i * 2_654_435_761) % 4096) as f32 / 4096.0 - 3.0)
        .collect()
}

/// The decision-layer argmax over the row's allowed set (the
/// `next_token` scan: walk the mask row's set bits, score each
/// candidate logit, keep the first strict maximum).
fn masked_scan(logits: &[f32], row: &[u64], vocab: usize) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    for (wi, &word) in row.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let idx = wi * 64 + w.trailing_zeros() as usize;
            w &= w - 1;
            if idx >= vocab {
                continue;
            }
            let cand = u32::try_from(idx).unwrap_or(u32::MAX);
            let s = logits.get(idx).copied().unwrap_or(f32::NEG_INFINITY);
            if best.is_none_or(|(bs, _)| s > bs) {
                best = Some((s, cand));
            }
        }
    }
    best.map(|(_, t)| t)
}

/// The DFA advance (§9 "DFA advance ≈2 µs").
fn bench_advance(dfa: &TokenDfa) -> Vec<u128> {
    let mut out = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let state = (it * 7) % STATES;
        let start = Instant::now();
        let _ = dfa.step(state, u32::try_from(it % VOCAB).unwrap_or(0));
        out.push(start.elapsed().as_nanos());
    }
    out
}

/// The forced-token probe (§7.2 source 3, §9 fast path).
fn bench_forced(forced: &TokenDfa) -> Vec<u128> {
    let mut out = Vec::with_capacity(ITERS);
    for state in 0..ITERS {
        let start = Instant::now();
        let _ = forced.forced_token((state / 2) % (STATES * 2));
        out.push(start.elapsed().as_nanos());
    }
    out
}

/// The §9 mask-row fetch: LRU hit and miss (a cold state computes the
/// row, cycling past the 128-row LRU).
fn bench_fetch(dfa: &TokenDfa) -> (Vec<u128>, Vec<u128>) {
    let mut cache = MaskCache::default();
    let mut hit = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let state = it % 16; // a hot working set the cache holds
        let start = Instant::now();
        let _ = cache.row_for(dfa, state);
        hit.push(start.elapsed().as_nanos());
    }
    let mut cache = MaskCache::default();
    let mut miss = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let state = (it / 128) % STATES;
        let start = Instant::now();
        let _ = cache.row_for(dfa, state);
        miss.push(start.elapsed().as_nanos());
    }
    (hit, miss)
}

/// The per-node row union (the masked head's staged row set).
fn bench_union(dfa: &TokenDfa) -> Vec<u128> {
    let words = VOCAB.div_ceil(64);
    let mut out = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let base = it % STATES;
        let start = Instant::now();
        let mut row = vec![0u64; words];
        for node in 0..NODES {
            let node_row = dfa.mask_row((base + node) % STATES);
            for (w, r) in row.iter_mut().zip(&node_row) {
                *w |= *r;
            }
        }
        out.push(start.elapsed().as_nanos());
        std::hint::black_box(row);
    }
    out
}

/// The masked argmax scan (row-proportional) and the fail-open
/// reference (the full-vocab CPU apply + argmax, ungated).
fn bench_scan_and_apply(logits: &[f32], row: &[u64]) -> (Vec<u128>, Vec<u128>) {
    let mut scan = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let start = Instant::now();
        let pick = masked_scan(logits, row, VOCAB);
        scan.push(start.elapsed().as_nanos());
        std::hint::black_box(pick);
    }
    let mut apply = Vec::with_capacity(ITERS);
    let mut masked = logits.to_vec();
    for _ in 0..ITERS {
        let start = Instant::now();
        apply_mask_row_cpu(&mut masked, row);
        let pick = sample_argmax_cpu(&masked);
        apply.push(start.elapsed().as_nanos());
        std::hint::black_box(pick);
    }
    (scan, apply)
}

/// The gated combined share: the §6 gap step's host work for one
/// grammar-constrained iteration (probe → fetch → scan).
fn bench_combined(logits: &[f32], dfa: &TokenDfa, forced: &TokenDfa) -> Vec<u128> {
    let mut cache = MaskCache::default();
    let mut out = Vec::with_capacity(ITERS);
    for it in 0..ITERS {
        let state = it % STATES;
        let start = Instant::now();
        let _ = forced.forced_token(state);
        let row = cache.row_for(dfa, state);
        let pick = masked_scan(logits, row, VOCAB);
        std::hint::black_box(pick);
        out.push(start.elapsed().as_nanos());
    }
    out
}

fn report(name: &str, samples: &[u128]) {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    println!(
        "  {name:<28} p50 {:>7.3} µs   p99 {:>7.3} µs",
        percent(&sorted, 0.5),
        percent(&sorted, 0.99),
    );
}

fn main() {
    let dfa = branching_dfa(VOCAB, STATES, 4);
    let forced = forced_dfa(VOCAB, STATES * 2);
    let words = VOCAB.div_ceil(64);
    let logits = synthetic_logits(VOCAB);
    let row = dfa.mask_row(0);

    let advance = bench_advance(&dfa);
    let forced_probe = bench_forced(&forced);
    let (fetch_hit, fetch_miss) = bench_fetch(&dfa);
    let union = bench_union(&dfa);
    let (scan, apply) = bench_scan_and_apply(&logits, &row);
    let total = bench_combined(&logits, &dfa, &forced);

    println!("head-sampler gap share at vocab {VOCAB} ({words} words/row, {NODES}-node union):");
    report("dfa advance", &advance);
    report("forced probe", &forced_probe);
    report("mask fetch (LRU hit)", &fetch_hit);
    report("mask fetch (miss, compute)", &fetch_miss);
    report("node-row union (8 nodes)", &union);
    report("masked argmax scan", &scan);
    let mut sorted = total.clone();
    sorted.sort_unstable();
    let p99 = percent(&sorted, 0.99);
    println!(
        "  {:<28} p99 {:>7.3} µs   (gate < 50 µs)",
        "combined gap share", p99
    );
    let mut sorted = apply;
    sorted.sort_unstable();
    println!(
        "  {:<28} p99 {:>7.3} µs   (the device sampler's §9 job; the CPU mirror is the fail-open reference)",
        "full apply + argmax (ref.)",
        percent(&sorted, 0.99)
    );
    assert!(
        p99 < 50.0,
        "head-sampler gap share p99 {p99} µs must sit under the §6 50 µs floor"
    );
}
