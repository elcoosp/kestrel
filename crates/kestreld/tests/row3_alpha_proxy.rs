//! Row 3 α-proxy oracle pin (`docs/ARCHITECTURE.md` §12, Days 9–12):
//! "measure ρ and α-proxy on recorded agent traces". The α proxy's
//! replay index (`kestrel-core::trace::NgramTable`) must draft exactly
//! what the daemon's session index drafts — `kestrel-metal::cpu_ref`
//! is that index's oracle ("mirrored host-side per session ... the
//! oracle"), so this test drives both implementations over one shared
//! token stream, in the daemon's insert-every-commit-then-draft order,
//! and pins the per-position outcomes together: drafts offered,
//! first-token hits, accepted depths, and the §7.2.1 unique 4-gram
//! exact-copy matches.

use kestrel_core::ModelConfig;
use kestrel_core::controller::{AlphaProxyInputs, measure_alpha_proxy};
use kestrel_core::forward::RoutingTraceRecorder;
use kestrel_core::trace::{NGRAM_DRAFT_TOKENS, NGRAM_SLOTS, RecordedTrace, SpanKind};
use kestrel_metal::cpu_ref::{
    NGRAM_DRAFT_TOKENS as ORACLE_DRAFT_TOKENS, NGRAM_SLOTS as ORACLE_NGRAM_SLOTS, exact_copy_cpu,
    ngram_draft_cpu, ngram_insert_cpu,
};

/// Fixture geometry: a small replay index both sides share (plan scale
/// is `NGRAM_SLOTS`; 2¹⁴ keeps this test fast) and a token vocab small
/// enough to force real 3-gram repeats (vocab³ must sit well under
/// TOKENS²) and 4-gram ambiguity — the interesting cases the
/// token-verified match rule exists for.
const SLOTS: usize = 1 << 14;
const TOKENS: usize = 2048;
const VOCAB: u32 = 20;

fn splitmix(seed: u64) -> u64 {
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[test]
fn row3_alpha_proxy_matches_ngram_oracle() {
    // The plan geometry the replay defaults to is the oracle's.
    assert_eq!(NGRAM_SLOTS as u32, ORACLE_NGRAM_SLOTS);
    assert_eq!(NGRAM_DRAFT_TOKENS, ORACLE_DRAFT_TOKENS);

    let mut x = 0x6b_65_73_74_72_65_6cu64;
    let tokens: Vec<u32> = (0..TOKENS)
        .map(|_| {
            x = splitmix(x);
            (x % u64::from(VOCAB)) as u32
        })
        .collect();
    let spans = vec![SpanKind::Free; TOKENS];
    let config = ModelConfig::for_test();
    let trace = RecordedTrace::record(&config, &tokens, &spans, &RoutingTraceRecorder::new());
    let report = measure_alpha_proxy(&trace, &AlphaProxyInputs { ngram_slots: SLOTS })
        .expect("core α-proxy measurement");

    // The oracle loop: the daemon's real order — insert every commit,
    // then draft/probe at that position (the just-inserted entry never
    // contributes: the draft requires `m + 1 < history.len()`, the
    // copy matcher skips `m == pos`).
    let mut table = vec![0u64; SLOTS];
    let mut folded = 0u32;
    let mut hits = 0u32;
    let mut sum_accepted = 0u64;
    let mut copy_positions = 0u32;
    for pos in 2..TOKENS - 1 {
        ngram_insert_cpu(&mut table, &tokens, pos).expect("oracle insert");
        let history = &tokens[..=pos];
        let draft = ngram_draft_cpu(&table, history, pos);
        if !draft.is_empty() {
            if draft[0] == tokens[pos + 1] {
                hits += 1;
            }
            // The same scoreability rule the core measurement folds
            // under: an offer reaching past the recording is not an
            // observation.
            if pos + 1 + draft.len() <= TOKENS {
                let mut acc = 0usize;
                while acc < draft.len() && draft[acc] == tokens[pos + 1 + acc] {
                    acc += 1;
                }
                sum_accepted += acc as u64;
                folded += 1;
            }
        }
        if pos >= 3 && exact_copy_cpu(&table, history, pos).is_some() {
            copy_positions += 1;
        }
    }

    assert!(folded > 100, "the small vocab forces real drafts");
    assert_eq!(report.drafted, folded, "same drafts offered");
    assert_eq!(report.first_token_hits, hits, "same first-token outcomes");
    assert_eq!(
        report.copy_positions, copy_positions,
        "same exact-copy matches"
    );
    let oracle_mean = if folded == 0 {
        0.0
    } else {
        sum_accepted as f32 / folded as f32
    };
    assert!(
        (report.mean_accepted - oracle_mean).abs() < 1e-6,
        "same accepted depths: {} vs {oracle_mean}",
        report.mean_accepted
    );
}
