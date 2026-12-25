//! CPU reference implementations of every Metal kernel (§5).
//! These are the correctness oracle: GPU shaders in `kernels.metal`
//! must match them (within f32 reassociation), and they keep the
//! engine correct on hosts without a Metal device.

use kestrel_convert::{Dtype, gemv_tiled};
use kestrel_core::tree::EXACT_COPY_W;

/// Q4A64 GEMV over tiled quantized weights.
#[must_use]
pub fn gemv_q4a64_cpu(weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    gemv_tiled(weights, rows, cols, Dtype::Q4A64, x)
}

/// Execution model of the plane-split `gemv_q4a64` shader (§4.2, §5.2).
///
/// One 32-lane simdgroup per 8-row stripe; lane `l` owns row `l >> 2`
/// and the 64-column group `l & 3` of every 256-wide K tile. The lane's
/// 32 nibble bytes are read as two 16 B chunks (byte `j`: low nibble is
/// weight `k0 + chunk·32 + j`, high nibble `k0 + chunk·32 + 16 + j`).
/// Per tile the lane accumulates `d·Σ(q·x) + m·Σx` — the m-term hoisted
/// onto a precomputed Σx — and the four lanes of a row reduce with the
/// fixed xor-1/xor-2 tree that gives the kernel its batch-invariant
/// reduction order (§5.2). Zero-padding semantics match the shader:
/// `x[k]` reads as 0 beyond `cols`.
#[must_use]
pub fn gemv_q4a64_lanes_cpu(weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let (rows_pad, padded_cols) = kestrel_convert::pad_dims(rows, cols);
    let tiles_per_row = padded_cols / 256;
    let x_at = |k: usize| -> f32 { if k < cols { x[k] } else { 0.0 } };
    let mut y = vec![0.0f32; rows];
    let stripes = rows_pad / 8;
    for stripe in 0..stripes {
        let mut acc = [0.0f32; 32];
        for kt in 0..tiles_per_row {
            let tile = stripe * tiles_per_row + kt;
            let base = tile * 1152;
            for lane in 0..32usize {
                let row_in_stripe = lane >> 2;
                let group = lane & 3;
                let scale_off = base + 1024 + (row_in_stripe * 4 + group) * 4;
                let scale_d = kestrel_convert::f16_to_f32(u16::from_le_bytes([
                    weights[scale_off],
                    weights[scale_off + 1],
                ]));
                let scale_m = kestrel_convert::f16_to_f32(u16::from_le_bytes([
                    weights[scale_off + 2],
                    weights[scale_off + 3],
                ]));
                let k0 = group * 64;
                let mut qsum = 0.0f32;
                let mut xsum = 0.0f32;
                for chunk in 0..2usize {
                    for j in 0..16usize {
                        let byte = weights[base + chunk * 512 + lane * 16 + j];
                        let xa = x_at(kt * 256 + k0 + chunk * 32 + j);
                        let xb = x_at(kt * 256 + k0 + chunk * 32 + 16 + j);
                        qsum += f32::from(byte & 0x0f) * xa + f32::from(byte >> 4) * xb;
                        xsum += xa + xb;
                    }
                }
                acc[lane] += scale_d * qsum + scale_m * xsum;
            }
        }
        // Fixed-order tree over the four s-lanes of each row.
        for lane in 0..32usize {
            acc[lane] += acc[lane ^ 1];
        }
        for lane in 0..32usize {
            acc[lane] += acc[lane ^ 2];
        }
        for lane in (0..32usize).step_by(4) {
            let row = stripe * 8 + (lane >> 2);
            if row < rows {
                y[row] = acc[lane];
            }
        }
    }
    y
}

/// `silu(gate·x) * (up·x)` per intermediate channel.
#[must_use]
pub fn moe_gate_up_silu_cpu(
    gate: &[f32],
    up: &[f32],
    d: usize,
    inter: usize,
    x: &[f32],
) -> Vec<f32> {
    let dot = |w: &[f32], row: usize| -> f32 {
        w[row * d..(row + 1) * d]
            .iter()
            .zip(x)
            .map(|(a, b)| a * b)
            .sum()
    };
    (0..inter)
        .map(|i| {
            let g = dot(gate, i);
            let u = dot(up, i);
            (g / (1.0 + (-g).exp())) * u
        })
        .collect()
}

/// `Σ_e w_e · (down_e · in_e)` with `down` laid out `[topk][d][inter]`.
#[must_use]
pub fn moe_down_cpu(
    inputs: &[f32],
    down: &[f32],
    weights: &[f32],
    d: usize,
    inter: usize,
    topk: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    for e in 0..topk {
        let expert_in = &inputs[e * inter..(e + 1) * inter];
        for o in 0..d {
            let row = &down[(e * d + o) * inter..(e * d + o + 1) * inter];
            let dot: f32 = row.iter().zip(expert_in).map(|(a, b)| a * b).sum();
            out[o] += weights[e] * dot;
        }
    }
    out
}

/// Dense GEMV (router logits / LM-head rows over f32 weights).
#[must_use]
pub fn dense_gemv_cpu(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// GDN delta-rule step via the core reference (`kestrel_core::gdn`).
#[must_use]
pub fn gdn_recurrence_cpu(
    state: &mut [f32],
    geom: &kestrel_core::GdnGeom,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    alpha: &[f32],
) -> Vec<f32> {
    let input = kestrel_core::GdnInput {
        q: q.to_vec(),
        k: k.to_vec(),
        v: v.to_vec(),
        beta: beta.to_vec(),
        alpha: alpha.to_vec(),
    };
    kestrel_core::delta_rule_step(state, geom, &input)
}

/// `x[i] += Σ_r table[hash_r % rows][i] · scale_r`.
pub fn engram_fuse_cpu(
    table: &[f32],
    rows: usize,
    d: usize,
    hashes: &[u32],
    scales: &[f32],
    x: &mut [f32],
) {
    for i in 0..d {
        let mut acc = 0.0f32;
        for (r, &h) in hashes.iter().enumerate() {
            let row = (h as usize) % rows;
            acc += table[row * d + i] * scales[r];
        }
        x[i] += acc;
    }
}

/// Residual add (MTP block output fuse).
#[must_use]
pub fn mtp_block_cpu(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Commit `src` into `dst` when `accepted` (ping-pong accept path).
pub fn accept_commit_cpu(dst: &mut [f32], src: &[f32], accepted: bool) {
    if accepted {
        dst.copy_from_slice(src);
    }
}

/// Zero out masked logits to `-inf` in place.
pub fn sample_mask_cpu(logits: &mut [f32], mask: &[u8]) {
    for (l, &m) in logits.iter_mut().zip(mask) {
        if m == 0 {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// The §9 fused sampler's row-set form (Days 21–23): zero the logits of
/// every token the 64-bit mask row disallows (the `sample_mask`
/// kernel's `ulong` word reads — one bit per token). The byte-form
/// [`sample_mask_cpu`] stays for the byte-masked callers; the row form
/// is the one the decode head's armed iteration verifies against.
pub fn apply_mask_row_cpu(logits: &mut [f32], row: &[u64]) {
    for (i, l) in logits.iter_mut().enumerate() {
        let word = row.get(i / 64).copied().unwrap_or(0);
        if word & (1u64 << (i % 64)) == 0 {
            *l = f32::NEG_INFINITY;
        }
    }
}

/// The §9 masked-row argmax's host mirror (Days 21–23): the first
/// strict maximum over `logits` — the same scan the
/// `sample_argmax_part`/`sample_argmax_final` pair reduces (ascending
/// 256-token chunks partition the rows in order, each chunk scans
/// ascending, the final combine keeps the earliest chunk on a tie, so
/// the reduction is this sequential scan). All-`-inf` logits degenerate
/// to token 0 (the kernels' init) — unreachable for real forward
/// logits, which are finite f32.
#[must_use]
pub fn sample_argmax_cpu(logits: &[f32]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut idx = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > best {
            best = v;
            idx = i;
        }
    }
    u32::try_from(idx).unwrap_or(u32::MAX)
}

// ---------- §7.2 n-gram & exact-copy index (Days 17–20 slice 1) ----------
//
// The plan's source-1 draft index: "An open-addressed table in a GPU
// buffer (2²² slots × 8 B: 32-bit key hash of the last 3 or 4 committed
// tokens → history position) over (a) Tier 0/1 repo files and tool
// schemas inserted by a bulk kernel at prefill, and (b) every committed
// token, inserted by `accept_commit`. Standard mode: `ngram_draft` matches
// the last 3 (fallback: last 2) committed tokens on the GPU and copies
// up to 6 continuation tokens into the hybrid tree."
//
// These are the host-side reference semantics the `ngram_insert`,
// `ngram_bulk_insert` and `ngram_draft` kernels implement
// (kernels.metal), byte-for-byte: same FNV-1a key hash, same packed
// entry layout, same probe walk, same fallback. The daemon keeps one
// host table per session (the CPU-fallback index and the device
// verifier's oracle); the GPU table mirrors it inside the static ICBs.

/// §7.2 table geometry: 2²² slots × 8 B per session (32 MiB).
pub const NGRAM_SLOTS: u32 = 1 << 22;

/// §7.2 standard mode: "copies up to 6 continuation tokens".
pub const NGRAM_DRAFT_TOKENS: usize = 6;

/// FNV-1 32-bit over each token's little-endian bytes (multiply, then
/// XOR per byte) — the key hash both the Metal kernels and this oracle
/// compute (salt-free, order-sensitive; the same token sequence always
/// hashes to the same home slot, so host and GPU probe chains stay
/// identical).
#[must_use]
pub fn ngram_hash_cpu(tokens: &[u32]) -> u32 {
    let mut h: u32 = 2_166_136_261;
    for t in tokens {
        for b in t.to_le_bytes() {
            h = h.wrapping_mul(16_777_619) ^ u32::from(b);
        }
    }
    h
}

/// Pack one 8-byte §7.2 entry: key hash in the high 32 bits,
/// `position + 1` in the low half. Entry `0` is the empty sentinel —
/// offsetting the position keeps history position 0 a legitimate value
/// (a saturating add: history positions are bounded by the §3 context
/// cap, far below `u32::MAX`).
#[must_use]
pub fn ngram_entry_cpu(key: u32, position: usize) -> u64 {
    let p = u32::try_from(position).unwrap_or(u32::MAX);
    (u64::from(key) << 32) | u64::from(p.saturating_add(1))
}

/// Insert the n-grams ending at `pos` — the 3-gram
/// `hash(history[pos-2..=pos])`, the 2-gram
/// `hash(history[pos-1..=pos])`, and the 4-gram
/// `hash(history[pos-3..=pos])` (§7.2 "32-bit key hash of the last 3 or
/// 4 committed tokens"; the 4-gram entries feed the §7.2.1 exact-copy
/// matcher), all → `pos` — into the open-addressed table. Linear probe
/// from the key's home slot to the first empty slot; same-key entries
/// accumulate in separate slots so the probe chain keeps every
/// occurrence the draft can copy, and entries are never overwritten or
/// removed: slots only fill, so a probe from a home slot always reaches
/// every entry ever inserted into its chain (the lock-free bulk
/// kernel's correctness argument, §7.2 (a)). The insert order (3-gram,
/// 2-gram, 4-gram) is the Metal kernels' order — the whole-table device
/// mirror is verified bitwise against this oracle.
///
/// # Errors
/// A descriptive message when `table` is not a non-empty power of two
/// slots, `pos < 2` (a 3-gram needs positions `pos-2..=pos`), `pos` is
/// outside `history`, or the probe wraps without an empty slot (table
/// full).
pub fn ngram_insert_cpu(table: &mut [u64], history: &[u32], pos: usize) -> Result<(), String> {
    let slots = table.len();
    if slots == 0 || !slots.is_power_of_two() {
        return Err(format!(
            "ngram table holds {slots} slots (want a power of two)"
        ));
    }
    if pos < 2 {
        return Err(format!("ngram insert at position {pos} has no 3-gram"));
    }
    if pos >= history.len() {
        return Err(format!(
            "ngram insert at {pos} past {}-token history",
            history.len()
        ));
    }
    let key3 = ngram_hash_cpu(&history[pos - 2..=pos]);
    let key2 = ngram_hash_cpu(&history[pos - 1..=pos]);
    ngram_probe_insert(table, key3, pos)?;
    ngram_probe_insert(table, key2, pos)?;
    if pos >= 3 {
        let key4 = ngram_hash_cpu(&history[pos - 3..=pos]);
        ngram_probe_insert(table, key4, pos)?;
    }
    Ok(())
}

/// One linear-probe insert of `position` under `key` (the shared walk
/// of [`ngram_insert_cpu`]; the Metal `ngram_insert` kernel implements
/// the same loop).
fn ngram_probe_insert(table: &mut [u64], key: u32, position: usize) -> Result<(), String> {
    let mask = table.len() - 1;
    let home = (key as usize) & mask;
    let mut slot = home;
    loop {
        if table[slot] == 0 {
            table[slot] = ngram_entry_cpu(key, position);
            return Ok(());
        }
        slot = (slot + 1) & mask;
        if slot == home {
            return Err("ngram table full".to_string());
        }
    }
}

/// The probe chain of `key`: every same-key entry's history position
/// from the home slot to the first empty slot (or a full wrap), in slot
/// order — insertion order, deterministic. Shared by the draft and the
/// device verifier's per-key table comparison.
#[must_use]
pub fn ngram_chain_cpu(table: &[u64], key: u32) -> Vec<usize> {
    let slots = table.len();
    if slots == 0 || !slots.is_power_of_two() {
        return Vec::new();
    }
    let mask = slots - 1;
    let home = (key as usize) & mask;
    let mut slot = home;
    let mut found = Vec::new();
    loop {
        let entry = table[slot];
        if entry == 0 {
            break;
        }
        if (entry >> 32) as u32 == key {
            found.push((((entry & 0xFFFF_FFFF) as u32).saturating_sub(1)) as usize);
        }
        slot = (slot + 1) & mask;
        if slot == home {
            break;
        }
    }
    found
}

/// The probe chain of `key` as `(slot, entry)` pairs — the device
/// verifier's read window (compare the GPU table's slots against the
/// host oracle's entries bitwise after each staged iteration).
#[must_use]
pub fn ngram_chain_entries_cpu(table: &[u64], key: u32) -> Vec<(usize, u64)> {
    let slots = table.len();
    if slots == 0 || !slots.is_power_of_two() {
        return Vec::new();
    }
    let mask = slots - 1;
    let home = (key as usize) & mask;
    let mut slot = home;
    let mut found = Vec::new();
    loop {
        let entry = table[slot];
        if entry == 0 {
            break;
        }
        found.push((slot, entry));
        slot = (slot + 1) & mask;
        if slot == home {
            break;
        }
    }
    found
}

/// Copy the committed continuations of one key's chain into `draft`
/// (§7.2: "copies up to 6 continuation tokens"): for every matched
/// position `m` whose following tokens are committed
/// (`m + 1 < history.len()`) *and* whose indexed n-gram tokens actually
/// equal `query` (`history[m+1-query.len()..=m] == query`), copy
/// `history[m+1..]` up to the [`NGRAM_DRAFT_TOKENS`] cap. The token
/// check is what keeps the standard draft exact under the §7.2
/// mixed-width table: the same table holds 2-, 3- and 4-gram keys, so a
/// hash collision can park a different-width entry inside this key's
/// probe chain — the hash alone never decides a match, the tokens do.
/// The just-inserted match (`m` at the history's end) has no
/// continuations yet and contributes nothing.
fn ngram_copy_continuations(
    table: &[u64],
    history: &[u32],
    key: u32,
    query: &[u32],
    draft: &mut Vec<u32>,
) {
    for m in ngram_chain_cpu(table, key) {
        if draft.len() == NGRAM_DRAFT_TOKENS {
            break;
        }
        let width = query.len();
        // `m` indexes the table's history; when the caller passes a
        // shorter slice (the daemon drafts deep nodes over the node's
        // own path), positions past its end were always skipped at the
        // copy step — the same bound guards the token check.
        if m + 1 < width || m >= history.len() || history[m + 1 - width..=m] != *query {
            continue;
        }
        let start = m + 1;
        if start >= history.len() {
            continue;
        }
        let take = (NGRAM_DRAFT_TOKENS - draft.len()).min(history.len() - start);
        draft.extend_from_slice(&history[start..start + take]);
    }
}

/// §7.2 standard-mode draft at the history's last committed token
/// (`pos == history.len() - 1`): probe the last three tokens' key and
/// copy up to [`NGRAM_DRAFT_TOKENS`] committed continuations; when the
/// last-3 probe yields nothing, fall back to the last two tokens' key.
/// Empty until at least one occurrence with committed continuations is
/// indexed (2-token histories draft nothing — see [`ngram_insert_cpu`]).
#[must_use]
pub fn ngram_draft_cpu(table: &[u64], history: &[u32], pos: usize) -> Vec<u32> {
    let mut draft = Vec::with_capacity(NGRAM_DRAFT_TOKENS);
    if history.is_empty() || pos + 1 != history.len() {
        return draft;
    }
    if pos >= 2 {
        let key3 = ngram_hash_cpu(&history[pos - 2..=pos]);
        ngram_copy_continuations(table, history, key3, &history[pos - 2..=pos], &mut draft);
    }
    if draft.is_empty() && pos >= 1 {
        let key2 = ngram_hash_cpu(&history[pos - 1..=pos]);
        ngram_copy_continuations(table, history, key2, &history[pos - 1..=pos], &mut draft);
    }
    draft
}

/// Bulk-insert every position in `[start..end)` (§7.2 (a): the prefill
/// span — Tier 0/1 repo files and tool schemas — "inserted by a bulk
/// kernel at prefill"). Sequential in position order, which is exactly
/// the Metal kernel's one-thread loop contract: the dispatch is one
/// thread walking the span, so host and GPU tables stay bitwise
/// identical (concurrent same-slot races are a later slice's
/// optimization; the plan's "zero weight traffic" holds either way).
///
/// # Errors
/// Any per-position insert error (bad geometry, full table).
pub fn ngram_bulk_insert_cpu(
    table: &mut [u64],
    history: &[u32],
    start: usize,
    end: usize,
) -> Result<(), String> {
    let end = end.min(history.len());
    for pos in start.max(2)..end {
        ngram_insert_cpu(table, history, pos)?;
    }
    Ok(())
}

// ---------- §7.2.1 long-span ExactCopy mode (Days 17–20 slice 3) ----------
//
// "Long-span `ExactCopy` mode (`W_copy = 16`): When a unique 4-gram
// match occurs inside an active Tier 1 file during an edit/diff span
// (and `α_ngram > 0.85`), `tree_build` emits a **linear 16-token
// chain** (no tree branching, `d_mtp = 0`)". This oracle implements the
// index side of that trigger — the unique verified 4-gram match and its
// verbatim continuations; the daemon's gap-thread decision (the
// α_ngram gate, the Tier 0/1 span membership, the `core::tree::
// exact_copy_chain` build and the §7.5 walk) consumes it. The matched
// position and every copied token are *verified against the history
// tokens*, not just the key hash — the one-table mixed-width key space
// makes hash equality alone insufficient.

/// One §7.2.1 exact-copy match: the unique prior position whose 4-gram
/// equals the last 4 committed tokens, and its verbatim continuations —
/// up to [`EXACT_COPY_W`] − 1 of them (the §7.3 `W = 16` window drafts
/// the chain under the root).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactCopyMatch {
    /// History position of the unique prior 4-gram occurrence.
    pub source_pos: usize,
    /// The verbatim continuation tokens (`history[source_pos+1..]`,
    /// ≤ [`EXACT_COPY_W`] − 1, all committed).
    pub continuations: Vec<u32>,
}

/// The §7.2.1 exact-copy match at the history's last committed token
/// (`pos == history.len() - 1`, `pos ≥ 3`): the 4-gram ending at `pos`
/// must have **exactly one** strictly-earlier occurrence in the index
/// (the just-inserted entry at `pos` itself never counts — its only
/// continuations are the tokens being drafted). Occurrences are
/// verified token-for-token (`history[m-3..=m] == history[pos-3..=pos]`)
/// before they count, so a same-hash different-width entry in the probe
/// chain cannot fake a match; the verbatim continuations are capped at
/// the [`EXACT_COPY_W`] − 1 tokens the §7.3 window drafts under the
/// root. `None` when the match is absent or ambiguous (the §7.2
/// standard-mode draft still serves those).
#[must_use]
pub fn exact_copy_cpu(table: &[u64], history: &[u32], pos: usize) -> Option<ExactCopyMatch> {
    if history.is_empty() || pos + 1 != history.len() || pos < 3 {
        return None;
    }
    let query = &history[pos - 3..=pos];
    let key4 = ngram_hash_cpu(query);
    let mut matched: Option<usize> = None;
    for m in ngram_chain_cpu(table, key4) {
        if m == pos || m < 3 || history[m - 3..=m] != *query {
            continue;
        }
        if matched.is_some() {
            // A second prior occurrence: the plan's uniqueness
            // precondition fails, the matcher reports no match.
            return None;
        }
        matched = Some(m);
    }
    let source_pos = matched?;
    let start = source_pos + 1;
    let take = (EXACT_COPY_W - 1).min(pos + 1 - start);
    Some(ExactCopyMatch {
        source_pos,
        continuations: history[start..start + take].to_vec(),
    })
}

/// One §7.2 source-2 tail pass's verifiable outputs (the device's
/// static `CB_B` tail computes exactly these stages — the fused hidden,
/// the head input, and the full-head logits the decision layer's
/// masked argmax consumes).
#[derive(Debug, Clone, PartialEq)]
pub struct MtpPassRef {
    /// The pass's residual-fused hidden (`fused_p = hidden_p + proj`,
    /// the next pass's input and the chain's evolving state).
    pub fused: Vec<f32>,
    /// The shared head's rmsnormed input (`rmsnorm(fused, final_norm)`).
    pub head_in: Vec<f32>,
    /// The shared head's full row logits (`lm_head @ head_in` — the
    /// §5.6 `lm_head_rows` dispatch's row set).
    pub logits: Vec<f32>,
}

/// CPU reference of the §7.2 source-2 `CB_B` tail (Days 17–20, the
/// row's device half): `depth` sequential "`rmsnorm → mtp_block →
/// shared lm_head rows → sample`" passes from `hidden0` — the hidden
/// state at the accepted position (§7.2). Bitwise the host chain
/// ([`kestrel_core::mtp::MtpStepper`]'s unmasked stages — the same
/// `rmsnorm` and `matvec` primitives in the same order): the numeric
/// passes are mask-free (the §9 mask rows restrict the decision
/// layer's argmax, never the chain's arithmetic), so this is both the
/// device tail's oracle and the host chain the daemon fail-opens to.
///
/// # Errors
/// A tensor disagreement (the same errors
/// [`kestrel_core::forward::ModelWeights::validate`] catches).
pub fn mtp_tail_cpu(
    weights: &kestrel_core::forward::ModelWeights,
    hidden0: &[f32],
    depth: usize,
) -> Result<Vec<MtpPassRef>, String> {
    let mut passes = Vec::with_capacity(depth);
    let mut hidden = hidden0.to_vec();
    for _ in 0..depth {
        let normed = kestrel_core::forward::rmsnorm(&hidden, &weights.mtp.norm)
            .map_err(|e| e.to_string())?;
        let proj = weights.mtp.proj.matvec(&normed);
        let fused: Vec<f32> = hidden.iter().zip(proj).map(|(h, p)| h + p).collect();
        let head_in = kestrel_core::forward::rmsnorm(&fused, &weights.final_norm)
            .map_err(|e| e.to_string())?;
        let logits = weights.lm_head.matvec(&head_in);
        hidden = fused;
        passes.push(MtpPassRef {
            fused: hidden.clone(),
            head_in,
            logits,
        });
    }
    Ok(passes)
}

/// CPU reference of the §5.7 `embed` dispatch (§6 `CB_A` prologue):
/// `hidden[node * d_model + i] = table[tokens[node] * d_model + i]`,
/// one row per active node in node order. Out-of-range ids (never
/// produced by the daemon — the forward validates tokens before
/// staging) yield a zero row, matching the kernel's bounds predicate.
#[must_use]
pub fn embed_cpu(table: &[f32], tokens: &[u32], vocab: usize, d_model: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; tokens.len() * d_model];
    for (node, &t) in tokens.iter().enumerate() {
        let dst = &mut out[node * d_model..(node + 1) * d_model];
        if (t as usize) < vocab {
            let src = &table[t as usize * d_model..(t as usize + 1) * d_model];
            dst.copy_from_slice(src);
        }
    }
    out
}

/// CPU oracle of the §5.3 `route_select_sort` kernel: counting sort of
/// the staged `(node, expert)` pairs into expert-major rows so every
/// expert appears exactly once as a group (errata E6), members in node
/// order, and the shared expert always in the extra slot `n_experts`
/// (`u32::MAX` params.shared leaves that slot empty). Layout matches
/// the kernel's buffers exactly: `rows` is `(n_experts + 1) × w`
/// member slots (per-expert fixed capacity `w`), `counts` has
/// `n_experts + 1` entries, `unique` receives the routed-expert union
/// `U` (the §7.1 quantity the controller's `m_est` consumes).
///
/// # Panics
/// Panics if `rows`/`counts` do not match `(n_experts + 1) × w` /
/// `n_experts + 1` (caller contract, like slice indexing).
pub fn route_select_sort_cpu(
    sels: &[crate::two_cb::RouteSel],
    params: &crate::two_cb::SortParams,
    rows: &mut [crate::two_cb::RouteMember],
    counts: &mut [u32],
    unique: &mut u32,
) {
    use crate::two_cb::RouteMember;
    let w = params.w as usize;
    let n_experts = params.n_experts as usize;
    assert_eq!(rows.len(), (n_experts + 1) * w, "rows capacity");
    assert_eq!(counts.len(), n_experts + 1, "counts capacity");
    // Every expert slot scans the staged selections in node order —
    // the same fixed order the kernel thread `e` walks — so members
    // land in identical positions on both sides.
    for e in 0..n_experts {
        let mut c = 0usize;
        for n in 0..w {
            for k in 0..params.topk as usize {
                let sel = sels[n * params.topk as usize + k];
                if sel.expert as usize == e {
                    rows[e * w + c] = RouteMember {
                        node: sel.node,
                        weight: sel.weight,
                    };
                    c += 1;
                }
            }
        }
        counts[e] = u32::try_from(c).unwrap_or(u32::MAX);
    }
    // Shared expert: always last ("same dispatch, no extra launch").
    if params.shared == u32::MAX {
        counts[n_experts] = 0;
    } else {
        for n in 0..w {
            rows[n_experts * w + n] = RouteMember {
                node: u32::try_from(n).unwrap_or(u32::MAX),
                weight: 1.0,
            };
        }
        counts[n_experts] = params.w;
    }
    *unique = counts
        .iter()
        .take(n_experts)
        .filter(|&&c| c > 0)
        .count()
        .try_into()
        .unwrap_or(u32::MAX);
}

/// CPU mirror of the whole layer-0 decode block the two-CB graph
/// executes on the GPU (§6 `CB_A`/`CB_B`, Days 9–12 remaining slice):
/// embed row → `RMSNorm` over the `norm_attn` gains → fused q/k/v/β/α projections →
/// sigmoid squash → delta-rule step over the staged pre-step state →
/// out-projection → residual → `RMSNorm` over the `norm_moe` gains → router logits →
/// per-selected-expert `silu(gate·h)·(up·h)` → weighted `down` →
/// residual. Every primitive is the exact `kestrel-core` operation the
/// real forward runs (`rmsnorm`, `Matrix::matvec`,
/// `delta_rule_step`), in the same order, so the result is bitwise the
/// model's layer-0 computation (pinned by the `row3_layer_stack`
/// oracle test against a single-layer `ForwardState::decode_step`).
///
/// `pre_state` is the GDN layer-0 state **before** the token is
/// committed (the daemon stages it into the GPU state buffer before
/// `CB_A`); `selections` are the real routing selections the forward
/// recorded for layer 0 (`(expert, normalized weight)` in router-rank
/// order) — the same pairs staged into the sort and the expert
/// gather. The GPU verification compares every readable stage against
/// this oracle (fail-open, Axiom 5).
///
/// # Errors
/// A token outside the config vocab, a QSA layer 0 (no GDN block to
/// mirror), or weights that disagree with `config`.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer0Oracle {
    /// The committed token's embedding row (the embed dispatch's
    /// bitwise target).
    pub embed_row: Vec<f32>,
    /// Fused q/k/v projections over the normed embed row.
    pub q: Vec<f32>,
    /// k projection.
    pub k: Vec<f32>,
    /// v projection.
    pub v: Vec<f32>,
    /// Squashed β (`sigmoid(wβ·h)`), per v-head.
    pub beta: Vec<f32>,
    /// Squashed α (`sigmoid(wα·h)`), per v-head.
    pub alpha: Vec<f32>,
    /// GDN layer-0 state after the delta-rule step.
    pub post_state: Vec<f32>,
    /// Recurrence output `Sᵀq` per v-head.
    pub gdn_out: Vec<f32>,
    /// Out-projection `wo·gdn_out`.
    pub proj: Vec<f32>,
    /// Post-attention hidden (`embed_row + proj`).
    pub post_attention: Vec<f32>,
    /// The router/`MoE` input `rmsnorm(post_attention, norm_moe)`.
    pub router_input: Vec<f32>,
    /// Layer-0 router logits over [`Self::router_input`].
    pub router_logits: Vec<f32>,
    /// `silu(gate·h)·(up·h)` per staged slot (router-rank order).
    pub gate_up: Vec<Vec<f32>>,
    /// Weighted expert-major `MoE` output.
    pub moe_out: Vec<f32>,
    /// Layer-0 output hidden (`post_attention + moe_out`) — the value
    /// the real forward's residual stream carries into layer 1.
    pub post_moe: Vec<f32>,
}

/// The `MoE` expert-compute half of the layer-0 mirror (§5.3): the
/// staged selections' `silu(gate·h)·(up·h)` per slot and the weighted,
/// fixed-expert-order `down` reduction. Returns the per-slot
/// intermediates (the GPU `inter` buffer's verification targets) and
/// the summed `MoE` output.
///
/// # Errors
/// A selection expert outside `config.n_experts`.
pub fn moe_expert_compute_cpu(
    config: &kestrel_core::ModelConfig,
    moe: &kestrel_core::forward::MoEWeights,
    router_input: &[f32],
    selections: &[(u32, f32)],
) -> Result<(Vec<Vec<f32>>, Vec<f32>), String> {
    let d_model = config.d_model;
    let inter = config.expert_inter;
    let mut gate_up = Vec::with_capacity(selections.len());
    let mut moe_out = vec![0.0f32; d_model];
    for &(expert, weight) in selections {
        let expert_idx = usize::try_from(expert).unwrap_or(usize::MAX);
        if expert_idx >= config.n_experts {
            return Err(format!(
                "layer-0 mirror: selection expert {expert} out of range"
            ));
        }
        let act = moe_gate_up_silu_cpu(
            &moe.gate[expert_idx].data,
            &moe.up[expert_idx].data,
            d_model,
            inter,
            router_input,
        );
        gate_up.push(act.clone());
        let down_out = moe.down[expert_idx].matvec(&act);
        for (out_v, down_v) in moe_out.iter_mut().zip(down_out) {
            *out_v += weight * down_v;
        }
    }
    Ok((gate_up, moe_out))
}

/// Compute the [`Layer0Oracle`] mirror for one committed token.
///
/// # Errors
/// See the struct docs.
pub fn layer0_forward_cpu(
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<Layer0Oracle, String> {
    use kestrel_core::forward::AttnWeights;
    weights
        .validate(config)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let vocab = config.vocab;
    if usize::try_from(token).is_ok_and(|t| t >= vocab) {
        return Err(format!(
            "layer-0 mirror: token {token} out of vocab {vocab}"
        ));
    }
    let layer0 = weights
        .layers
        .first()
        .ok_or("layer-0 mirror: model has no layers")?;
    let gw = match &layer0.attn {
        AttnWeights::Gdn(g) => g,
        AttnWeights::Qsa(_) => {
            return Err("layer-0 mirror: layer 0 is a QSA layer; the two-CB \
                        graph mirrors the GDN block"
                .to_string());
        }
    };
    let geom = kestrel_core::GdnGeom::from_config(config);
    if pre_state.len() != geom.state_elems() {
        return Err(format!(
            "layer-0 mirror: pre-state holds {} elems, geometry needs {}",
            pre_state.len(),
            geom.state_elems()
        ));
    }
    let embed_row = weights
        .embed
        .row(usize::try_from(token).unwrap_or(usize::MAX))
        .to_vec();
    let normed = kestrel_core::forward::rmsnorm(&embed_row, &layer0.norm_attn)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let gdn_q = gw.wq.matvec(&normed);
    let gdn_k = gw.wk.matvec(&normed);
    let gdn_v = gw.wv.matvec(&normed);
    let squash = |raw: Vec<f32>| {
        raw.iter()
            .map(|&raw_v| 1.0 / (1.0 + (-raw_v).exp()))
            .collect::<Vec<f32>>()
    };
    let beta = squash(gw.w_beta.matvec(&normed));
    let alpha = squash(gw.w_alpha.matvec(&normed));
    let mut state = pre_state.to_vec();
    let gdn_out = kestrel_core::delta_rule_step(
        &mut state,
        &geom,
        &kestrel_core::GdnInput {
            q: gdn_q.clone(),
            k: gdn_k.clone(),
            v: gdn_v.clone(),
            beta: beta.clone(),
            alpha: alpha.clone(),
        },
    );
    let proj_out = gw.wo.matvec(&gdn_out);
    let post_attention: Vec<f32> = embed_row
        .iter()
        .zip(&proj_out)
        .map(|(a, b)| a + b)
        .collect();
    let router_input = kestrel_core::forward::rmsnorm(&post_attention, &layer0.norm_moe)
        .map_err(|e| format!("layer-0 mirror: {e}"))?;
    let router_logits = layer0.moe.router.matvec(&router_input);
    let (gate_up, moe_out) =
        moe_expert_compute_cpu(config, &layer0.moe, &router_input, selections)?;
    let mut post_moe = post_attention.clone();
    for (x, m) in post_moe.iter_mut().zip(&moe_out) {
        *x += *m;
    }
    Ok(Layer0Oracle {
        embed_row,
        q: gdn_q,
        k: gdn_k,
        v: gdn_v,
        beta,
        alpha,
        post_state: state,
        gdn_out,
        proj: proj_out,
        post_attention,
        router_input,
        router_logits,
        gate_up,
        moe_out,
        post_moe,
    })
}

/// Committed KV views of every QSA layer (§5.5 decode-graph staging),
/// in QSA-ordinal order — the exact [`kestrel_core::QsaLayerKv`] views
/// `ForwardState::qsa_kv` builds and the daemon stages into the GPU KV
/// buffers before each iteration. GDN-only geometries carry an empty
/// `layers`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DecodeKv {
    /// One committed KV view per QSA layer (ordinal order).
    pub layers: Vec<kestrel_core::QsaLayerKv>,
}

/// Output of the §5.5 `qkv_rope_append` mirror: the rope'd query (the
/// `qsa_block_select` / `flash_decode_sparse` input) and the new
/// token's Q8 K/V staging slot (`kv_half` bytes + per-32-group scales),
/// exactly what the kernel writes into the layer's KV buffers at slot
/// `kv_len`.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeAppendOutput {
    /// `RoPE`'d query, `heads × head_dim` (position = `pos`).
    pub q_rope: Vec<f32>,
    /// Quantized K of the staged slot.
    pub k_q8: Vec<i8>,
    /// Per-32-group scales of [`Self::k_q8`].
    pub k_scales: Vec<f32>,
    /// Quantized V of the staged slot.
    pub v_q8: Vec<i8>,
    /// Per-32-group scales of [`Self::v_q8`].
    pub v_scales: Vec<f32>,
}

/// Mirror of the §5.5 `qkv_rope_append` kernel (§12 Days 9–12 hybrid
/// slice): rope-rotate the raw q and k projections at `pos`, then
/// Q8A32-quantize the rotated K and the raw V with the store's exact
/// semantics ([`kestrel_core::quantize_q8a32`] — per-32-group
/// `scale = max|x|/127`, round-half-away, clamp ±127). The staged slot
/// bytes are the bytes the paged store commits for the token
/// (`quantize` of the round-tripped values is idempotent), so the GPU
/// staging slot and the committed store agree bitwise.
#[must_use]
pub fn qkv_rope_append_cpu(
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    head_dim: usize,
    pos: u32,
    theta: f32,
) -> RopeAppendOutput {
    let q_rope = kestrel_core::forward::rope_rows(q_raw, head_dim, pos, theta);
    let k_rope = kestrel_core::forward::rope_rows(k_raw, head_dim, pos, theta);
    let mut k_q8 = vec![0i8; k_rope.len()];
    let mut k_scales = vec![0.0f32; k_rope.len().div_ceil(32)];
    kestrel_core::quantize_q8a32(&k_rope, &mut k_q8, &mut k_scales);
    let mut v_q8 = vec![0i8; v_raw.len()];
    let mut v_scales = vec![0.0f32; v_raw.len().div_ceil(32)];
    kestrel_core::quantize_q8a32(v_raw, &mut v_q8, &mut v_scales);
    RopeAppendOutput {
        q_rope,
        k_q8,
        k_scales,
        v_q8,
        v_scales,
    }
}

/// Output of the §5.5 `qsa_block_select` mirror: every scored page's
/// `q · meanK` score (scored-page order, ascending page id) and the
/// selected page ids in rank order (`u32::MAX`-padded to
/// `select_pages`).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockSelectOutput {
    /// Score per scored page (ascending page id among scored pages).
    pub scores: Vec<f32>,
    /// Selected page ids, best first, `u32::MAX` when fewer pages
    /// scored than the selection width.
    pub selected: Vec<u32>,
}

/// Selection tie-band ([`kestrel_core::forward`] routing/page rankings
/// quantize onto this grid so float reassociation between execution
/// paths cannot flip the selected set — Axiom 5). Mirrors the forward's
/// private `tie_key` exactly.
fn tie_key(v: f32) -> f32 {
    const TIE_EPS: f32 = 1e-5;
    (v / TIE_EPS).round() * TIE_EPS
}

/// Mirror of the §5.5 `qsa_block_select` + `qsa_select_pages` kernels
/// (the graph splits the block-select across a §5.1 barrier: scores,
/// then the single-thread selection). Per page `p < npages` (npages =
/// committed pages ∪ the self token's page): score
/// `(q·ΣK_committed + q·k_self·𝟙[p = self page]) / (committed + self)`,
/// quantize onto the tie-band, and keep the best `select_pages` pages —
/// ties ranked by page id (the forward's stable sort semantics).
///
/// Every input is the decode window's staged state: the committed KV
/// view (per-page K sums + counts), and the self slot's Q8 K the
/// `qkv_rope_append` dispatch wrote (dequantized for scoring — the
/// same values the forward's stashed round-tripped K carries).
#[must_use]
pub fn qsa_block_select_cpu(
    q_rope: &[f32],
    committed: &kestrel_core::QsaLayerKv,
    k_self: &[i8],
    k_self_scales: &[f32],
    heads: usize,
    select_pages: usize,
) -> BlockSelectOutput {
    let dh = committed.head_dim;
    let half = committed.kv_half();
    let group = heads / committed.kv_heads.max(1);
    let pt = committed.page_tokens.max(1);
    let kv_len = committed.kv_len as usize;
    let pos = kv_len; // decode window: the query token's position == kv_len
    let npages = (pos + 1).div_ceil(pt);
    let self_page = pos / pt;
    let k_self_deq = kestrel_core::dequantize_q8a32(k_self, k_self_scales);
    let mut page_scores: Vec<(f32, usize)> = Vec::with_capacity(npages);
    for p in 0..npages {
        let committed_count =
            usize::try_from(committed.page_counts.get(p).copied().unwrap_or(0)).unwrap_or(0);
        let count = committed_count + usize::from(p == self_page);
        if count == 0 {
            continue;
        }
        // q · ΣK over the page's committed slots (head-major, ascending
        // element — the forward's exact accumulation order).
        let mut numer = 0.0f32;
        let sum = &committed.page_k_sum[p * half..(p + 1) * half];
        for hh in 0..heads {
            let hv = hh / group;
            for (i, qv) in q_rope[hh * dh..(hh + 1) * dh].iter().enumerate() {
                numer += qv * sum[hv * dh + i];
            }
        }
        // The self token's K on its own page.
        if p == self_page {
            for hh in 0..heads {
                let hv = hh / group;
                for (i, qv) in q_rope[hh * dh..(hh + 1) * dh].iter().enumerate() {
                    numer += qv * k_self_deq[hv * dh + i];
                }
            }
        }
        page_scores.push((numer / count as f32, p));
    }
    // Stable rank by tie-banded score (ties keep ascending page id) —
    // the forward's exact sort expression.
    page_scores.sort_by(|a, b| tie_key(b.0).total_cmp(&tie_key(a.0)));
    let take = page_scores.len().min(select_pages);
    let mut selected = vec![u32::MAX; select_pages];
    for (slot, &(_, p)) in page_scores[..take].iter().enumerate() {
        selected[slot] = u32::try_from(p).unwrap_or(u32::MAX);
    }
    BlockSelectOutput {
        scores: page_scores[..take].iter().map(|&(s, _)| s).collect(),
        selected,
    }
}

/// The staged inputs of the §5.5 `flash_decode_sparse` mirror: the
/// `RoPE`'d query, the committed KV view, the staged self slot's Q8
/// bytes/scales, and the rank-ordered page selection (`u32::MAX` =
/// empty slot).
pub struct FlashSparseInputs<'a> {
    /// `RoPE`'d query, `heads × head_dim`.
    pub q_rope: &'a [f32],
    /// The layer's committed KV view (raw Q8 slots + page state).
    pub committed: &'a kestrel_core::QsaLayerKv,
    /// The staged self slot's Q8 K bytes (slot `kv_len`).
    pub k_self: &'a [i8],
    /// Scales of [`Self::k_self`].
    pub k_self_scales: &'a [f32],
    /// The staged self slot's Q8 V bytes.
    pub v_self: &'a [i8],
    /// Scales of [`Self::v_self`].
    pub v_self_scales: &'a [f32],
    /// Selected page ids, rank order, `u32::MAX`-padded.
    pub sel: &'a [u32],
}

/// Mirror of the §5.5 `flash_decode_sparse` kernel (paged Q8): per
/// head, walk the selected pages' committed slots (ascending) plus the
/// self slot when the page holds the query position, score
/// `q·K·scale` with inline Q8 dequant, then a max-shifted softmax over
/// the gathered set in gather order and the weighted V sum (dequant
/// inline).
#[must_use]
pub fn flash_decode_sparse_cpu(inputs: &FlashSparseInputs<'_>, heads: usize) -> Vec<f32> {
    let FlashSparseInputs {
        q_rope,
        committed,
        k_self,
        k_self_scales,
        v_self,
        v_self_scales,
        sel,
    } = *inputs;
    let dh = committed.head_dim;
    let group = heads / committed.kv_heads.max(1);
    let pt = committed.page_tokens.max(1);
    let kv_len = committed.kv_len as usize;
    let self_page = if kv_len == 0 { usize::MAX } else { kv_len / pt };
    let scale = 1.0 / (dh as f32).sqrt();
    let k_self_deq = kestrel_core::dequantize_q8a32(k_self, k_self_scales);
    let v_self_deq = kestrel_core::dequantize_q8a32(v_self, v_self_scales);
    let mut out = vec![0.0f32; heads * dh];
    for h in 0..heads {
        let hv = h / group;
        let q = &q_rope[h * dh..(h + 1) * dh];
        // Gather pass: (source score, source V) in gather order.
        let mut scores = Vec::new();
        let mut vs = Vec::new();
        for &p in sel {
            if p == u32::MAX {
                continue;
            }
            let page = p as usize;
            let p_start = page * pt;
            let committed_count =
                usize::try_from(committed.page_counts.get(page).copied().unwrap_or(0)).unwrap_or(0);
            for slot in p_start..p_start + committed_count {
                let k = committed.k_dequant(slot);
                let mut sc = 0.0f32;
                for (qv, kv_v) in q.iter().zip(&k[hv * dh..(hv + 1) * dh]) {
                    sc += qv * kv_v;
                }
                scores.push(sc * scale);
                vs.push(committed.v_dequant(slot)[hv * dh..(hv + 1) * dh].to_vec());
            }
            if page == self_page {
                let mut sc = 0.0f32;
                for (qv, kv_v) in q.iter().zip(&k_self_deq[hv * dh..(hv + 1) * dh]) {
                    sc += qv * kv_v;
                }
                scores.push(sc * scale);
                vs.push(v_self_deq[hv * dh..(hv + 1) * dh].to_vec());
            }
        }
        if scores.is_empty() {
            continue;
        }
        // Max-shifted softmax over the gathered set (fixed order), then
        // the weighted V sum per element (the forward's exact order:
        // per source, per element, divided by the final denominator).
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut denom = 0.0f32;
        let ws: Vec<f32> = scores
            .iter()
            .map(|&s| {
                let w = (s - max).exp();
                denom += w;
                w
            })
            .collect();
        let denom = if denom <= 0.0 { 1.0 } else { denom };
        let acc = &mut out[h * dh..(h + 1) * dh];
        for (w, v) in ws.iter().zip(&vs) {
            for (o, vv) in acc.iter_mut().zip(v) {
                *o += w * vv / denom;
            }
        }
    }
    out
}

/// Mirror of the §5.5 `fd_reduce_oproj` kernel: the fixed-order combine
/// (`o_proj` GEMV over the concatenated heads) fused with the residual
/// add into the stream — `x += wo · attn_out` in the forward's exact
/// order (complete row dot, then the add).
pub fn fd_reduce_oproj_cpu(attn_out: &[f32], wo: &kestrel_core::Matrix, x: &mut [f32]) {
    let proj = wo.matvec(attn_out);
    for (xi, p) in x.iter_mut().zip(&proj) {
        *xi += *p;
    }
}

/// The §5.5 QSA block stages of one layer (the mirror of everything
/// the hybrid graph's QSA dispatches compute, in execution order).
#[derive(Debug, Clone, PartialEq)]
pub struct QsaLayerOracle {
    /// The committed KV length the step decoded at (the staged self
    /// slot index; == the rope position).
    pub kv_len: u32,
    /// `RoPE`'d query (`heads × head_dim`) at the decode position.
    pub q_rope: Vec<f32>,
    /// The staged slot's Q8 K bytes (the `qkv_rope_append` target).
    pub k_q8: Vec<i8>,
    /// Per-32-group scales of [`Self::k_q8`].
    pub k_scales: Vec<f32>,
    /// The staged slot's Q8 V bytes.
    pub v_q8: Vec<i8>,
    /// Per-32-group scales of [`Self::v_q8`].
    pub v_scales: Vec<f32>,
    /// Block-select scores, best first (ranked order).
    pub page_scores: Vec<f32>,
    /// Selected page ids, rank order, `u32::MAX`-padded.
    pub selected_pages: Vec<u32>,
    /// Gathered softmax attention output (`heads × head_dim`).
    pub attn_out: Vec<f32>,
    /// `o_proj` output (pre-residual; the `fd_reduce_oproj` GEMV).
    pub proj: Vec<f32>,
    /// The router/`MoE` input `rmsnorm(post_attention, norm_moe)`.
    pub router_input: Vec<f32>,
    /// This layer's router logits over [`Self::router_input`].
    pub router_logits: Vec<f32>,
    /// `silu(gate·h)·(up·h)` per staged slot (router-rank order).
    pub gate_up: Vec<Vec<f32>>,
    /// Weighted expert-major `MoE` output.
    pub moe_out: Vec<f32>,
    /// The residual stream after this layer — layer `l+1`'s attention
    /// input, and the final layer's is the head input.
    pub post_moe: Vec<f32>,
}

/// Validate one QSA layer's committed KV view against the config and
/// its own slot data (the caller's staging contract).
fn validate_qsa_kv(
    config: &kestrel_core::ModelConfig,
    kv: &kestrel_core::QsaLayerKv,
    l: usize,
) -> Result<(), String> {
    if kv.kv_heads != config.qsa_kv_heads || kv.head_dim != config.qsa_head_dim {
        return Err(format!(
            "stack mirror: layer {l} KV view geometry {}×{} != config {}×{}",
            kv.kv_heads, kv.head_dim, config.qsa_kv_heads, config.qsa_head_dim
        ));
    }
    if kv.page_tokens != config.page_tokens {
        return Err(format!(
            "stack mirror: layer {l} KV view page_tokens {} != config {}",
            kv.page_tokens, config.page_tokens
        ));
    }
    let half = kv.kv_half();
    let groups = kv.k_groups();
    let kv_len = kv.kv_len as usize;
    if kv.k_data.len() != kv_len * half
        || kv.k_scales.len() != kv_len * groups
        || kv.v_data.len() != kv_len * half
        || kv.v_scales.len() != kv_len * groups
    {
        return Err(format!(
            "stack mirror: layer {l} KV view holds kv_len {kv_len} but its slot \
             data/scales disagree with the {}×{} geometry",
            kv.kv_heads, kv.head_dim
        ));
    }
    Ok(())
}

/// The §5.5 QSA attention stages of one decode step (projections →
/// `qkv_rope_append` → `qsa_block_select` → `flash_decode_sparse`), bitwise the
/// real forward's `qsa_pass` at window width 1. `x` is untouched (the
/// caller owns the residual); the stages are returned for the per-stage
/// GPU verification.
fn qsa_attention_stages(
    config: &kestrel_core::ModelConfig,
    qw: &kestrel_core::forward::QsaLayerWeights,
    norm_attn: &[f32],
    x: &[f32],
    kv: &kestrel_core::QsaLayerKv,
) -> Result<QsaStages, String> {
    let dh = config.qsa_head_dim;
    let heads = config.qsa_heads;
    let select_pages = kestrel_core::forward::SELECT_PAGES;
    let h = kestrel_core::forward::rmsnorm(x, norm_attn).map_err(|e| e.to_string())?;
    let q_raw = qw.wq.matvec(&h);
    let k_raw = qw.wk.matvec(&h);
    let v_raw = qw.wv.matvec(&h);
    let pos = u32::try_from(kv.kv_len as usize).unwrap_or(u32::MAX);
    let rope = qkv_rope_append_cpu(&q_raw, &k_raw, &v_raw, dh, pos, config.rope_theta);
    let sel = qsa_block_select_cpu(
        &rope.q_rope,
        kv,
        &rope.k_q8,
        &rope.k_scales,
        heads,
        select_pages,
    );
    let attn_out = flash_decode_sparse_cpu(
        &FlashSparseInputs {
            q_rope: &rope.q_rope,
            committed: kv,
            k_self: &rope.k_q8,
            k_self_scales: &rope.k_scales,
            v_self: &rope.v_q8,
            v_self_scales: &rope.v_scales,
            sel: &sel.selected,
        },
        heads,
    );
    Ok(QsaStages {
        rope,
        page_scores: sel.scores,
        selected_pages: sel.selected,
        attn_out,
    })
}

/// The §5.5 QSA attention stages of one layer (the pre-residual part of
/// [`QsaLayerOracle`]).
struct QsaStages {
    rope: RopeAppendOutput,
    page_scores: Vec<f32>,
    selected_pages: Vec<u32>,
    attn_out: Vec<f32>,
}

/// One QSA layer's mirror of the decode-stack graph (§5.5 block + §5.3
/// expert block) — bitwise the real forward's QSA decode path
/// (`ForwardState::qsa_pass` at window width 1), pinned by the
/// `row3_hybrid_stack` tests.
///
/// `x` is the incoming residual stream (updated in place through the
/// attention and `MoE` residual adds, exactly like
/// [`stack_layer_cpu`]'s `GDN` flow); `kv` is the layer's committed KV
/// view (the staged GPU buffers' content); `selections` are the
/// layer's routing selections.
///
/// # Errors
/// A view that disagrees with the config geometry, slot data that
/// disagrees with `kv_len`, a selection expert outside `n_experts`, or
/// a norm shape mismatch.
fn stack_qsa_layer_cpu(
    config: &kestrel_core::ModelConfig,
    lw: &kestrel_core::forward::LayerWeights,
    l: usize,
    x: &mut [f32],
    kv: &kestrel_core::QsaLayerKv,
    selections: &[(u32, f32)],
) -> Result<QsaLayerOracle, String> {
    use kestrel_core::forward::AttnWeights;
    let qw = match &lw.attn {
        AttnWeights::Qsa(q) => q,
        AttnWeights::Gdn(_) => {
            return Err(format!("stack mirror: layer {l} is a GDN layer"));
        }
    };
    validate_qsa_kv(config, kv, l)?;
    let stages = qsa_attention_stages(config, qw, &lw.norm_attn, x, kv)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    // §5.5 fd_reduce_oproj: fused o_proj + residual into the stream.
    fd_reduce_oproj_cpu(&stages.attn_out, &qw.wo, x);
    let proj = qw.wo.matvec(&stages.attn_out);
    // §5.3 expert block over the true post-attention input.
    let router_input = kestrel_core::forward::rmsnorm(x, &lw.norm_moe)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let router_logits = lw.moe.router.matvec(&router_input);
    let (gate_up, moe_out) = moe_expert_compute_cpu(config, &lw.moe, &router_input, selections)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    for (x_v, m) in x.iter_mut().zip(&moe_out) {
        *x_v += *m;
    }
    Ok(QsaLayerOracle {
        kv_len: kv.kv_len,
        q_rope: stages.rope.q_rope,
        k_q8: stages.rope.k_q8,
        k_scales: stages.rope.k_scales,
        v_q8: stages.rope.v_q8,
        v_scales: stages.rope.v_scales,
        page_scores: stages.page_scores,
        selected_pages: stages.selected_pages,
        attn_out: stages.attn_out,
        proj,
        router_input,
        router_logits,
        gate_up,
        moe_out,
        post_moe: x.to_vec(),
    })
}

/// Per-layer mirror of the decode stack: one GDN layer block (§5.4
/// attention chain + §5.3 expert block) exactly as the real forward's
/// `decode_step` runs it.
#[derive(Debug, Clone, PartialEq)]
pub struct StackLayerOracle {
    /// Fused q/k/v projections over the normed stream.
    pub q: Vec<f32>,
    /// k projection.
    pub k: Vec<f32>,
    /// v projection.
    pub v: Vec<f32>,
    /// Squashed β (`sigmoid(wβ·h)`), per v-head.
    pub beta: Vec<f32>,
    /// Squashed α (`sigmoid(wα·h)`), per v-head.
    pub alpha: Vec<f32>,
    /// This layer's GDN state after the delta-rule step.
    pub post_state: Vec<f32>,
    /// Recurrence output `Sᵀq` per v-head.
    pub gdn_out: Vec<f32>,
    /// Out-projection `wo·gdn_out`.
    pub proj: Vec<f32>,
    /// The router/`MoE` input `rmsnorm(post_attention, norm_moe)`.
    pub router_input: Vec<f32>,
    /// This layer's router logits over [`Self::router_input`].
    pub router_logits: Vec<f32>,
    /// `silu(gate·h)·(up·h)` per staged slot (router-rank order).
    pub gate_up: Vec<Vec<f32>>,
    /// Weighted expert-major `MoE` output.
    pub moe_out: Vec<f32>,
    /// The residual stream after this layer — layer `l+1`'s attention
    /// input, and the final layer's is the head input.
    pub post_moe: Vec<f32>,
}

/// One stack layer's mirror: a GDN block ([`StackLayerOracle`], §5.4 +
/// §5.3) or a QSA block ([`QsaLayerOracle`], §5.5 + §5.3) — the decode
/// stack dispatches per layer kind over the hybrid mask.
#[derive(Debug, Clone, PartialEq)]
pub enum StackLayerMirror {
    /// `GatedDeltaNet` layer block (§5.4).
    Gdn(StackLayerOracle),
    /// Sparse-attention layer block (§5.5).
    Qsa(QsaLayerOracle),
}

impl StackLayerMirror {
    /// The residual stream after this layer (the next layer's attention
    /// input; the last layer's feeds the head).
    #[must_use]
    pub fn post_moe(&self) -> &Vec<f32> {
        match self {
            Self::Gdn(g) => &g.post_moe,
            Self::Qsa(q) => &q.post_moe,
        }
    }

    /// The layer's weighted expert-major `MoE` output.
    #[must_use]
    pub fn moe_out(&self) -> &Vec<f32> {
        match self {
            Self::Gdn(g) => &g.moe_out,
            Self::Qsa(q) => &q.moe_out,
        }
    }
}

/// Full decode-stack mirror for one committed token (§5.7 "30 × GDN
/// layer + `MoE`" + §5.6 head): the embed row, every layer's block
/// (§5.4 GDN or §5.5 QSA per the hybrid mask) chained through the
/// residual stream, and the final `rmsnorm(final_norm)` + `lm_head`
/// logits — bitwise [`kestrel_core::forward::ForwardState::decode_step`]
/// and [`kestrel_core::forward::ForwardState::logits`], pinned by the
/// `row3_layer_stack` `GDN` tests and the `row3_hybrid_stack` hybrid
/// tests. This is the verification target for the §6 stack graph's GPU
/// stages (fail-open, Axiom 5).
///
/// # Errors
/// A token outside the config vocab, per-layer GDN-state counts or
/// selection counts that disagree with the config, a QSA-layer KV view
/// that disagrees with the config geometry or its own slot data, a
/// pre-state slice with the wrong element count, a selection expert
/// outside `n_experts`, or weights that disagree with `config`.
#[derive(Debug, Clone, PartialEq)]
pub struct StackOracle {
    /// The committed token's embedding row (the embed dispatch's
    /// bitwise target).
    pub embed_row: Vec<f32>,
    /// One mirror per model layer, in stack order.
    pub layers: Vec<StackLayerMirror>,
    /// The §5.6 head output `lm_head · rmsnorm(final_norm, hidden)`.
    pub logits: Vec<f32>,
    /// The stream right after the §6.3 `engram_fuse` prologue (when the
    /// iteration staged engram rows) — the `CB_B` layers' input.
    pub engram_fused: Option<Vec<f32>>,
}

/// One GDN layer's mirror (the per-layer body of
/// [`decode_stack_cpu`]): attention chain + `MoE` block over the
/// incoming stream `x`, exactly as the real forward's layer pass runs.
///
/// # Errors
/// A QSA layer, a selection expert outside `n_experts`, or a norm
/// shape mismatch.
fn stack_layer_cpu(
    config: &kestrel_core::ModelConfig,
    lw: &kestrel_core::forward::LayerWeights,
    l: usize,
    x: &[f32],
    pre_state: &[f32],
    selections: &[(u32, f32)],
) -> Result<StackLayerOracle, String> {
    use kestrel_core::forward::AttnWeights;
    let gw = match &lw.attn {
        AttnWeights::Gdn(g) => g,
        AttnWeights::Qsa(_) => {
            return Err(format!("stack mirror: layer {l} is a QSA layer"));
        }
    };
    let geom = kestrel_core::GdnGeom::from_config(config);
    if pre_state.len() != geom.state_elems() {
        return Err(format!(
            "stack mirror: layer-{l} pre-state holds {} elems, geometry needs {}",
            pre_state.len(),
            geom.state_elems()
        ));
    }
    let normed = kestrel_core::forward::rmsnorm(x, &lw.norm_attn)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let gdn_q = gw.wq.matvec(&normed);
    let gdn_k = gw.wk.matvec(&normed);
    let gdn_v = gw.wv.matvec(&normed);
    let squash = |raw: Vec<f32>| {
        raw.iter()
            .map(|&raw_v| 1.0 / (1.0 + (-raw_v).exp()))
            .collect::<Vec<f32>>()
    };
    let beta = squash(gw.w_beta.matvec(&normed));
    let alpha = squash(gw.w_alpha.matvec(&normed));
    let mut state = pre_state.to_vec();
    let gdn_out = kestrel_core::delta_rule_step(
        &mut state,
        &geom,
        &kestrel_core::GdnInput {
            q: gdn_q.clone(),
            k: gdn_k.clone(),
            v: gdn_v.clone(),
            beta: beta.clone(),
            alpha: alpha.clone(),
        },
    );
    let proj_out = gw.wo.matvec(&gdn_out);
    let mut post_attention = x.to_vec();
    for (x_v, p) in post_attention.iter_mut().zip(&proj_out) {
        *x_v += *p;
    }
    let router_input = kestrel_core::forward::rmsnorm(&post_attention, &lw.norm_moe)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let router_logits = lw.moe.router.matvec(&router_input);
    let (gate_up, moe_out) = moe_expert_compute_cpu(config, &lw.moe, &router_input, selections)
        .map_err(|e| format!("stack mirror: layer {l}: {e}"))?;
    let mut post_moe = post_attention;
    for (x_v, m) in post_moe.iter_mut().zip(&moe_out) {
        *x_v += *m;
    }
    Ok(StackLayerOracle {
        q: gdn_q,
        k: gdn_k,
        v: gdn_v,
        beta,
        alpha,
        post_state: state,
        gdn_out,
        proj: proj_out,
        router_input,
        router_logits,
        gate_up,
        moe_out,
        post_moe,
    })
}

/// Compute the [`StackOracle`] mirror for one committed token over the
/// whole layer stack (hybrid geometries included: every QSA layer's
/// committed KV view rides in `kv`).
///
/// # Errors
/// See the struct docs.
/// §6.2 engram staging for one decode-stack iteration (the Days 13–16
/// `engram_fuse` seam): the rows the gap-thread gather dequantized out
/// of the §4.3 Class-F table, staged for the `CB_B` prologue
/// (`engram_fuse` adds their gated sum into the stream, §6.3).
#[derive(Debug, Clone, PartialEq)]
pub struct StackEngram {
    /// Gathered row vectors, row-major `rows × d_model` f32.
    pub table: Vec<f32>,
    /// One staged slot index per round (`hash % rows`; the gather writes
    /// each row's slot directly so the kernel's modulo lands on it).
    pub hashes: Vec<u32>,
    /// Per-row gain scales (§4.3 row gain; 1.0 for the synthetic table).
    pub scales: Vec<f32>,
}

/// # Errors
/// A descriptive mismatch message when the token is out of vocab, the
/// pre-state/selection/KV-view counts disagree with the config, or the
/// stack mirror fails a layer.
pub fn decode_stack_cpu(
    config: &kestrel_core::ModelConfig,
    weights: &kestrel_core::forward::ModelWeights,
    token: u32,
    pre_states: &[Vec<f32>],
    selections: &[Vec<(u32, f32)>],
    kv: &DecodeKv,
    engram: Option<&StackEngram>,
) -> Result<StackOracle, String> {
    weights
        .validate(config)
        .map_err(|e| format!("stack mirror: {e}"))?;
    let vocab = config.vocab;
    if usize::try_from(token).is_ok_and(|t| t >= vocab) {
        return Err(format!("stack mirror: token {token} out of vocab {vocab}"));
    }
    if pre_states.len() != config.n_gdn_layers {
        return Err(format!(
            "stack mirror: {} pre-state slices for {} GDN layers",
            pre_states.len(),
            config.n_gdn_layers
        ));
    }
    if selections.len() != config.n_layers {
        return Err(format!(
            "stack mirror: {} selection sets for {} layers",
            selections.len(),
            config.n_layers
        ));
    }
    if kv.layers.len() != config.n_qsa_layers {
        return Err(format!(
            "stack mirror: {} KV views for {} QSA layers",
            kv.layers.len(),
            config.n_qsa_layers
        ));
    }
    let embed_row = weights
        .embed
        .row(usize::try_from(token).unwrap_or(usize::MAX))
        .to_vec();
    let mut x = embed_row.clone();
    let mut layers = Vec::with_capacity(config.n_layers);
    let mut gdn_ordinal = 0usize;
    let mut qsa_ordinal = 0usize;
    // §6.3: `CB_B`'s prologue is the `engram_fuse` gating add — the same
    // boundary the graph builder puts it at (after `CB_A`'s layer
    // blocks, before layer 2's).
    let cb_a_boundary = crate::graph::stack_cb_a_boundary(config.n_layers);
    let mut engram_fused: Option<Vec<f32>> = None;
    for (l, lw) in weights.layers.iter().enumerate() {
        let layer = if config.is_qsa_layer(l) {
            let view = kv
                .layers
                .get(qsa_ordinal)
                .ok_or_else(|| format!("stack mirror: layer {l} has no KV view"))?;
            qsa_ordinal += 1;
            StackLayerMirror::Qsa(stack_qsa_layer_cpu(
                config,
                lw,
                l,
                &mut x,
                view,
                &selections[l],
            )?)
        } else {
            let layer =
                stack_layer_cpu(config, lw, l, &x, &pre_states[gdn_ordinal], &selections[l])?;
            gdn_ordinal += 1;
            StackLayerMirror::Gdn(layer)
        };
        x.clone_from(layer.post_moe());
        layers.push(layer);
        if l + 1 == cb_a_boundary
            && let Some(e) = engram
        {
            let rows = e.table.len() / config.d_model.max(1);
            engram_fuse_cpu(&e.table, rows, config.d_model, &e.hashes, &e.scales, &mut x);
            engram_fused = Some(x.clone());
        }
    }
    // §5.6 head: the same final norm + `lm_head` the real forward's
    // `ForwardState::logits` runs over the post-stack hidden.
    let normed = kestrel_core::forward::rmsnorm(&x, &weights.final_norm)
        .map_err(|e| format!("stack mirror: head: {e}"))?;
    let logits = weights.lm_head.matvec(&normed);
    Ok(StackOracle {
        embed_row,
        layers,
        logits,
        engram_fused,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use kestrel_convert::quantize_matrix;

    #[test]
    fn gate_up_silu_math() {
        // gate row [1,0]·x=2 → silu=2·σ(2); up row [0,1]·x=3 → 3.
        let gate = vec![1.0, 0.0];
        let up = vec![0.0, 1.0];
        let out = moe_gate_up_silu_cpu(&gate, &up, 2, 1, &[2.0, 3.0]);
        let expected = (2.0 / (1.0 + (-2.0f32).exp())) * 3.0;
        assert!((out[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn moe_down_combines_experts() {
        // topk=2, d=1, inter=1: out = 0.5*(2*3) + 2.0*(5*7) = 3 + 70 = 73.
        let out = moe_down_cpu(&[3.0, 7.0], &[2.0, 5.0], &[0.5, 2.0], 1, 1, 2);
        assert_eq!(out, vec![73.0]);
    }

    #[test]
    fn gemv_matches_dense_reference() {
        let (rows, cols) = (8usize, 256usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 31.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 5) as f32 * 0.2).collect();
        let q = quantize_matrix(&w, rows, cols, Dtype::Q4A64);
        let yq = gemv_q4a64_cpu(&q, rows, cols, &x);
        let yd = dense_gemv_cpu(&w, rows, cols, &x);
        for (a, b) in yq.iter().zip(&yd) {
            assert!((a - b).abs() < 1.0, "{a} vs {b}");
        }
    }

    #[test]
    fn lanes_model_matches_tiled_gemv() {
        // 3 stripes (24 padded rows) x 2 K-tiles: every lane path and
        // the xor-tree reduce run; padded rows are cropped.
        let (rows, cols) = (20usize, 512usize);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i % 97) as f32 - 48.0) / 31.0)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| (i % 13) as f32 * 0.2).collect();
        let q = quantize_matrix(&w, rows, cols, Dtype::Q4A64);
        let lanes = gemv_q4a64_lanes_cpu(&q, rows, cols, &x);
        let tiled = gemv_q4a64_cpu(&q, rows, cols, &x);
        assert_eq!(lanes.len(), tiled.len());
        for (a, b) in lanes.iter().zip(&tiled) {
            assert!((a - b).abs() < 1e-3, "lanes {a} vs tiled {b}");
        }
    }

    #[test]
    fn flash_attention_uniform_over_equal_scores() {
        // q=0 → uniform weights → mean of the gathered V (the selected
        // page's committed slots plus the zero self slot).
        let view = kestrel_core::QsaLayerKv {
            kv_heads: 1,
            head_dim: 2,
            page_tokens: 4,
            k_data: vec![1, 1, 1, 1],
            k_scales: vec![1.0, 1.0],
            v_data: vec![1, 3, 5, 7],
            v_scales: vec![1.0, 1.0],
            page_k_sum: vec![2.0, 2.0],
            page_counts: vec![2],
            kv_len: 2,
        };
        let q = vec![0.0f32; 2];
        let out = flash_decode_sparse_cpu(
            &FlashSparseInputs {
                q_rope: &q,
                committed: &view,
                k_self: &[0, 0],
                k_self_scales: &[0.0],
                v_self: &[0, 0],
                v_self_scales: &[0.0],
                sel: &[0],
            },
            1,
        );
        // gathered V = [1,3] (slot 0) + [5,7] (slot 1) + [0,0] (self):
        // mean = [2.0, 10/3].
        assert!((out[0] - 2.0).abs() < 1e-6 && (out[1] - 10.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn engram_and_mask_and_commit() {
        let mut x = vec![1.0f32, 1.0];
        // rows=2,d=2; hash 3%2=1 → row1 [10,20] * 0.5 → +[5,10].
        engram_fuse_cpu(&[0.0, 0.0, 10.0, 20.0], 2, 2, &[3], &[0.5], &mut x);
        assert_eq!(x, vec![6.0, 11.0]);
        let mut logits = vec![1.0f32, 2.0, 3.0];
        sample_mask_cpu(&mut logits, &[1, 0, 1]);
        assert_eq!(logits[1], f32::NEG_INFINITY);
        let mut dst = vec![0.0f32; 2];
        accept_commit_cpu(&mut dst, &[4.0, 5.0], false);
        assert_eq!(dst, vec![0.0, 0.0]);
        accept_commit_cpu(&mut dst, &[4.0, 5.0], true);
        assert_eq!(dst, vec![4.0, 5.0]);
        assert_eq!(mtp_block_cpu(&[1.0, 2.0], &[3.0, 4.0]), vec![4.0, 6.0]);
    }
}
