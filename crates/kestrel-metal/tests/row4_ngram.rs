//! Row 4 slice-1 tests (`docs/ARCHITECTURE.md` §12, Days 17–20): the
//! §7.2 source-1 n-gram index — "An open-addressed table in a GPU
//! buffer (2²² slots × 8 B: 32-bit key hash of the last 3 or 4
//! committed tokens → history position) over (a) Tier 0/1 repo files
//! and tool schemas inserted by a bulk kernel at prefill, and (b) every
//! committed token, inserted by `accept_commit`. Standard mode:
//! `ngram_draft` matches the last 3 (fallback: last 2) committed tokens
//! on the GPU and copies up to 6 continuation tokens into the hybrid
//! tree."
//!
//! Host tests pin the CPU oracle ([`kestrel_metal::cpu_ref`] n-gram
//! section) — the same fixed-order semantics the kernels implement —
//! and the `CB_B` tail command list the daemon appends to the decode
//! stack (pure builder, runs on every host). The macOS-gated device
//! tests dispatch the real `kernels.metal` n-gram kernels through
//! [`MetalRuntime::run_kernel`] and compare the table/draft outputs
//! against the oracle bitwise. Without a device (this sandbox, Ubuntu
//! CI) the device tests skip gracefully, exactly like the row-3 pins.

use kestrel_metal::cpu_ref::{
    NGRAM_DRAFT_TOKENS, NGRAM_SLOTS, ngram_bulk_insert_cpu, ngram_chain_cpu, ngram_draft_cpu,
    ngram_hash_cpu, ngram_insert_cpu,
};

/// A synthetic "Tier 1 repo file" token span with a repeated 3-gram:
/// `(11, 12, 13)` ends at positions 2 and 9, so the draft of the last
/// occurrence must copy the earlier occurrence's continuations — capped
/// at [`NGRAM_DRAFT_TOKENS`].
fn repeated_span() -> Vec<u32> {
    vec![11, 12, 13, 14, 15, 16, 17, 11, 12, 13]
}

#[test]
fn ngram_hash_matches_fnv1_spec() {
    // FNV-1 32-bit (multiply, then XOR) over each token's little-endian
    // bytes; the kernel implements the same byte loop in Metal.
    let mut h: u32 = 2_166_136_261;
    for b in 11u32.to_le_bytes() {
        h = h.wrapping_mul(16_777_619) ^ u32::from(b);
    }
    assert_eq!(ngram_hash_cpu(&[11]), h);
    // Order-sensitive: a swapped pair hashes differently.
    assert_ne!(ngram_hash_cpu(&[1, 2, 3]), ngram_hash_cpu(&[3, 2, 1]));
}

#[test]
fn ngram_insert_probe_round_trip() {
    let history = repeated_span();
    let mut table = vec![0u64; 1024];
    for pos in 2..history.len() {
        ngram_insert_cpu(&mut table, &history, pos).expect("insert");
    }
    // Entry layout per §7.2: high 32 bits = key, low 32 = position+1
    // (position 0 stays a legitimate value; 0 = empty) — the chain walk
    // decodes same-key entries in slot order.
    let key = ngram_hash_cpu(&[11, 12, 13]);
    let chain = ngram_chain_cpu(&table, key);
    assert!(!chain.is_empty(), "repeated 3-gram must be indexed");
    for pos in &chain {
        assert_eq!(&history[*pos - 2..=*pos], &[11, 12, 13]);
    }
    // Two occurrences of the same 3-gram accumulate in separate slots,
    // in insertion order (the probe chain's slot order).
    assert_eq!(chain.len(), 2, "both occurrences indexed");
}

#[test]
fn ngram_draft_copies_up_to_six_continuations() {
    // The acceptance behavior: drafting at the last occurrence of a
    // known 3-gram copies the earlier occurrence's continuations, up to
    // the §7.2 cap of six (here the first match's six committed tokens
    // fill the window before the second match is reached).
    let history = repeated_span();
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    let pos = history.len() - 1;
    let draft = ngram_draft_cpu(&table, &history, pos);
    assert_eq!(draft, vec![14, 15, 16, 17, 11, 12]);
}

#[test]
fn ngram_draft_falls_back_to_last2() {
    // Last-3 never repeats; the last-2 does — the fallback must fire.
    let history = vec![9, 9, 1, 2, 7, 1, 2];
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    let pos = history.len() - 1;
    // (7, 1, 2) occurs once with no committed continuation; the (1, 2)
    // fallback matches at position 3, whose continuation is (7, 1, 2).
    let draft = ngram_draft_cpu(&table, &history, pos);
    assert_eq!(draft, vec![7, 1, 2], "last-2 fallback continuations");
}

#[test]
fn ngram_draft_short_history_is_empty() {
    let table = vec![0u64; 1024];
    assert_eq!(ngram_draft_cpu(&table, &[], 0), Vec::<u32>::new());
    assert_eq!(ngram_draft_cpu(&table, &[7], 0), Vec::<u32>::new());
    assert_eq!(ngram_draft_cpu(&table, &[7, 8], 1), Vec::<u32>::new());
}

#[test]
fn ngram_draft_cap_is_six_tokens() {
    // The last-3 repeats: the earlier occurrence has nine committed
    // continuations, and exactly NGRAM_DRAFT_TOKENS are copied — the
    // cap truncates mid-match.
    let mut history = vec![42u32, 43, 44];
    history.extend(1000..1008);
    history.extend_from_slice(&[42, 43, 44]);
    let mut table = vec![0u64; NGRAM_SLOTS as usize];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    let draft = ngram_draft_cpu(&table, &history, history.len() - 1);
    assert_eq!(draft.len(), NGRAM_DRAFT_TOKENS);
    assert_eq!(draft, vec![1000, 1001, 1002, 1003, 1004, 1005]);
}

#[test]
fn ngram_bulk_insert_matches_sequential_inserts() {
    let history: Vec<u32> = (0..200).map(|i| (i * 37 + i / 11) % 512).collect();
    let mut bulk = vec![0u64; 4096];
    ngram_bulk_insert_cpu(&mut bulk, &history, 0, history.len()).expect("bulk");
    let mut sequential = vec![0u64; 4096];
    for pos in 2..history.len() {
        ngram_insert_cpu(&mut sequential, &history, pos).expect("insert");
    }
    assert_eq!(bulk, sequential, "bulk is the sequential contract");
}

#[test]
fn ngram_insert_rejects_bad_geometry() {
    let mut table = vec![0u64; 1024];
    let history = vec![1, 2, 3];
    // A 3-gram needs positions 0..=2; pos < 2 has no 3 tokens.
    assert!(ngram_insert_cpu(&mut table, &history, 1).is_err());
    // pos beyond the history is out of bounds.
    assert!(ngram_insert_cpu(&mut table, &history, 3).is_err());
}

#[test]
fn ngram_full_table_is_an_error() {
    // One slot, but every position inserts a 3-gram and a 2-gram: the
    // first key takes the slot, the second has nowhere to go.
    let mut table = vec![0u64; 1];
    assert!(ngram_insert_cpu(&mut table, &[1, 2, 3], 2).is_err());
}

#[test]
fn ngram_plan_geometry_is_the_section_pin() {
    // §7.2: "2²² slots × 8 B" and standard mode's "up to 6 continuation
    // tokens" — the constants the GPU buffers and the daemon size by.
    assert_eq!(NGRAM_SLOTS, 1 << 22);
    assert_eq!(NGRAM_DRAFT_TOKENS, 6);
}

// ---------- CB_B tail structure (hosts with the byte placeholder) ----------

/// The §7.2 tail the daemon appends to the decode-stack `CB_B` list:
/// `ngram_insert` then `ngram_draft`, both one-thread argument-buffer
/// commands (window = Frame offset 56), each behind a §5.1 barrier.
/// Same-module convention as the row-3 structure pins: the placeholder
/// `GpuBuffer` (a byte `Vec`) exists off macOS only; the macOS device
/// test below pins the real kernels the commands encode.
#[cfg(not(target_os = "macos"))]
#[test]
fn ngram_tail_commands_shape() {
    let slots = 1024usize;
    let history = Vec::<u8>::new();
    let table = Vec::<u8>::new();
    let draft = Vec::<u8>::new();
    let arg = Vec::<u8>::new();
    let cmds = kestrel_metal::graph::ngram_tail_commands(&history, &table, &draft, &arg, slots);
    assert_eq!(cmds.len(), 2, "insert + draft");
    assert_eq!(cmds[0].kernel, "ngram_insert");
    assert_eq!(cmds[1].kernel, "ngram_draft");
    for cmd in &cmds {
        assert!(cmd.barrier_before, "each tail dispatch is §5.1-barriered");
        assert_eq!(cmd.threads, 1, "one thread per tail dispatch");
        // The argument buffer is the last binding; its offset is the
        // §6.5 Frame's n-gram window.
        let last = cmd.buffer_offsets.len() - 1;
        assert_eq!(
            cmd.buffer_offsets[last],
            kestrel_metal::two_cb::NgramWindow::FRAME_OFFSET
        );
        // Data buffers bind at 0 (the with_arg_offset contract).
        for off in &cmd.buffer_offsets[..last] {
            assert_eq!(*off, 0);
        }
    }
    // insert(table, history, arg) and draft(table, history, out, arg):
    // bindings follow the kernel signatures.
    assert_eq!(cmds[0].buffers.len(), 3);
    assert_eq!(cmds[1].buffers.len(), 4);
    // Static geometry rides the baked params buffer (slots, mask).
    assert_eq!(cmds[0].params.len(), 8);
    assert_eq!(
        u32::from_le_bytes(cmds[0].params[..4].try_into().expect("p")),
        1024
    );
    assert_eq!(
        u32::from_le_bytes(cmds[0].params[4..].try_into().expect("p")),
        1023
    );
}

// ---------- Device tests (macOS + Metal device; skip elsewhere) ----------

#[cfg(target_os = "macos")]
mod device {
    use kestrel_metal::cpu_ref::{
        NGRAM_DRAFT_TOKENS, ngram_bulk_insert_cpu, ngram_draft_cpu, ngram_insert_cpu,
    };
    use kestrel_metal::device::MetalRuntime;

    /// NgramStatic params image (slots, mask) — the baked geometry the
    /// ICB slots bind (index `buffers.len()`).
    fn static_params(slots: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(8);
        b.extend_from_slice(&slots.to_le_bytes());
        b.extend_from_slice(&(slots - 1).to_le_bytes());
        b
    }

    /// NgramWindow image (pos, hist_len) — the Frame's 56..64 window.
    fn window_bytes(pos: u32, hist_len: u32) -> Vec<u8> {
        let mut b = Vec::with_capacity(8);
        b.extend_from_slice(&pos.to_le_bytes());
        b.extend_from_slice(&hist_len.to_le_bytes());
        b
    }

    fn u64s_from_u32s(pairs: &[u32]) -> Vec<u64> {
        pairs
            .chunks(2)
            .map(|c| u64::from(c[0]) | (u64::from(c[1]) << 32))
            .collect()
    }

    /// Dispatch the three real kernels over a staged history and
    /// compare the GPU table + draft against the CPU oracle bitwise.
    #[test]
    fn kernels_match_oracle_bitwise() {
        let Some(rt) = MetalRuntime::new().ok() else {
            eprintln!("no Metal device; skipping");
            return;
        };
        let slots = 1u32 << 16;
        let history: Vec<u32> = vec![11, 12, 13, 14, 15, 16, 17, 11, 12, 13];
        let table_bytes = slots as usize * 8;
        let table = rt.buffer_zeroed(table_bytes).expect("table buffer");
        let hist_u8: Vec<u8> = history.iter().flat_map(|t| t.to_le_bytes()).collect();
        let hist_buf = rt.buffer_from_bytes(&hist_u8).expect("history buffer");
        let draft_buf = rt
            .buffer_zeroed((NGRAM_DRAFT_TOKENS + 1) * 4)
            .expect("draft buffer");
        let stat = static_params(slots);

        // (a) prefill bulk insert — one dispatch over the whole span.
        let win_bulk = rt
            .buffer_from_bytes(&window_bytes(0, u32::try_from(history.len()).expect("len")))
            .expect("window");
        rt.run_kernel(
            "ngram_bulk_insert",
            &[&hist_buf, &table, &win_bulk],
            &stat,
            1,
        )
        .expect("bulk insert");
        let mut oracle = vec![0u64; slots as usize];
        ngram_bulk_insert_cpu(&mut oracle, &history, 0, history.len()).expect("oracle bulk");
        let gpu_table = u64s_from_u32s(&rt.read_u32s(&table, table_bytes / 4));
        assert_eq!(gpu_table, oracle, "bulk table bitwise the oracle");

        // (b) the accept seam: insert the 3-gram of a fresh commit.
        let committed = vec![11u32, 12, 13];
        let extra_u8: Vec<u8> = committed.iter().flat_map(|t| t.to_le_bytes()).collect();
        rt.write_buffer_bytes_at(&hist_buf, history.len() * 4, &extra_u8);
        let mut full_history = history.clone();
        full_history.extend_from_slice(&committed);
        let pos = full_history.len() - 1;
        let win_insert = rt
            .buffer_from_bytes(&window_bytes(
                u32::try_from(pos).expect("pos"),
                u32::try_from(full_history.len()).expect("len"),
            ))
            .expect("window");
        rt.run_kernel("ngram_insert", &[&table, &hist_buf, &win_insert], &stat, 1)
            .expect("insert");
        ngram_insert_cpu(&mut oracle, &full_history, pos).expect("oracle insert");
        let gpu_table = u64s_from_u32s(&rt.read_u32s(&table, table_bytes / 4));
        assert_eq!(gpu_table, oracle, "committed insert bitwise the oracle");

        // (c) standard-mode draft: last 3 (fallback last 2), ≤6 tokens.
        let win_draft = rt
            .buffer_from_bytes(&window_bytes(
                u32::try_from(pos).expect("pos"),
                u32::try_from(full_history.len()).expect("len"),
            ))
            .expect("window");
        rt.run_kernel(
            "ngram_draft",
            &[&table, &hist_buf, &draft_buf, &win_draft],
            &stat,
            1,
        )
        .expect("draft");
        let out = rt.read_u32s(&draft_buf, NGRAM_DRAFT_TOKENS + 1);
        let count = out[NGRAM_DRAFT_TOKENS] as usize;
        assert!(count <= NGRAM_DRAFT_TOKENS, "kernel respects the cap");
        let gpu_draft: Vec<u32> = out[..count].to_vec();
        assert_eq!(gpu_draft, ngram_draft_cpu(&oracle, &full_history, pos));
    }
}

// ---------- §7.2.1 long-span ExactCopy mode (Days 17–20 slice 3) ----------

use kestrel_core::tree::EXACT_COPY_W;
use kestrel_metal::cpu_ref::{ExactCopyMatch, exact_copy_cpu};

/// The §7.2 key layout now spans the "last 3 or 4 committed tokens":
/// every insert also lands the 4-gram key, so the exact-copy matcher can
/// find its unique prior occurrence.
#[test]
fn ngram_insert_indexes_the_4gram_key() {
    let history = repeated_span();
    let mut table = vec![0u64; 1024];
    for pos in 2..history.len() {
        ngram_insert_cpu(&mut table, &history, pos).expect("insert");
    }
    let key4 = ngram_hash_cpu(&[15, 16, 17, 11]);
    let chain = ngram_chain_cpu(&table, key4);
    assert_eq!(chain, vec![7], "the 4-gram ending at position 7 is indexed");
    for pos in &chain {
        assert_eq!(&history[*pos - 3..=*pos], &[15, 16, 17, 11]);
    }
}

/// The §7.2.1 trigger's happy path: the last 4 committed tokens repeat a
/// unique prior occurrence, and the matcher returns it with the
/// verbatim continuations — the tokens `tree_build` lays out as the
/// §7.3 linear chain.
#[test]
fn exact_copy_matches_a_unique_prior_4gram() {
    // File span 1..=40, then the replay re-enters at (37, 38, 39, 40):
    // the last-4 of the history is unique to the span occurrence, whose
    // continuations are exactly the replayed tail.
    let mut history: Vec<u32> = (1..=40).collect();
    history.extend_from_slice(&[37, 38, 39, 40]);
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    let pos = history.len() - 1;
    let m = exact_copy_cpu(&table, &history, pos).expect("unique prior 4-gram");
    assert_eq!(
        m,
        ExactCopyMatch {
            source_pos: 39,
            continuations: vec![37, 38, 39, 40],
        }
    );
}

/// The §7.2.1 window cap: the match's continuations truncate at
/// [`EXACT_COPY_W`] − 1 (the tokens the §7.3 `W = 16` window drafts
/// under the root), never more.
#[test]
fn exact_copy_caps_continuations_at_the_w16_window() {
    // (37, 38, 39, 40) occurs once (position 39) followed by 16
    // committed tokens (41..=56), then the history re-enters with the
    // same 4-gram: the matcher offers the first 15 continuations only.
    let mut history: Vec<u32> = (1..=36).collect();
    history.extend_from_slice(&[37, 38, 39, 40]);
    history.extend(41..=56u32);
    history.extend_from_slice(&[37, 38, 39, 40]);
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    let pos = history.len() - 1;
    let m = exact_copy_cpu(&table, &history, pos).expect("unique prior 4-gram");
    assert_eq!(m.source_pos, 39);
    assert_eq!(m.continuations.len(), EXACT_COPY_W - 1);
    assert_eq!(m.continuations, (41..=55).collect::<Vec<u32>>());
}

/// Uniqueness precondition: a second prior occurrence of the 4-gram —
/// the plan's "a unique 4-gram match" — means no exact-copy match; the
/// standard-mode draft still serves those histories.
#[test]
fn exact_copy_rejects_an_ambiguous_4gram() {
    // (37, 38, 39, 40) occurs at positions 3 (prefix) and 43 (span end)
    // before the query at the tail.
    let mut history: Vec<u32> = vec![37, 38, 39, 40];
    history.extend(1..=36);
    history.extend_from_slice(&[37, 38, 39, 40]);
    history.extend_from_slice(&[37, 38, 39, 40]);
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    assert!(exact_copy_cpu(&table, &history, history.len() - 1).is_none());
}

/// No prior occurrence, no match: the query's own just-inserted entry
/// never counts (its continuations are the tokens being drafted), and
/// the just-appended tail's 4-grams have no committed continuations
/// either way.
#[test]
fn exact_copy_needs_a_strictly_earlier_occurrence() {
    // repeated_span's last-4 (17, 11, 12, 13) occurs only at the query
    // position itself.
    let history = repeated_span();
    let mut table = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut table, &history, 0, history.len()).expect("bulk");
    assert!(exact_copy_cpu(&table, &history, history.len() - 1).is_none());
    // Short histories have no 4-gram to match.
    let short = vec![1, 2, 3];
    let mut t2 = vec![0u64; 1024];
    ngram_bulk_insert_cpu(&mut t2, &short, 0, short.len()).expect("bulk");
    assert!(exact_copy_cpu(&t2, &short, 2).is_none());
}
