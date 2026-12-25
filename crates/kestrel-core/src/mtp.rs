//! §7.2 source-2 MTP chain (§12 Days 17–20, the row's
//! "block-parallel/sequential MTP chain" noun): the sequential
//! fallback's draft passes — "`rmsnorm → mtp_block → shared lm_head
//! rows (masked) → sample`, run at the end of `CB_B` from the hidden
//! state at the accepted position" (§7.2). Each pass transforms the
//! previous pass's hidden (the block fused with its residual, the
//! §5.6 inventory's `mtp_block` primitive) and samples the shared
//! `lm_head` — masked rows only when a grammar constrains the span
//! (§5.6 `lm_head_rows`: "logits **only** for {tree candidate ids ∪
//! grammar allowed-set}"), the full head otherwise — at the §7.5
//! temperature-0 argmax.
//!
//! The plan assigns the model to `kestrel-core` (§14 "model, state,
//! snapshots, controller"); the chain is a pure function of the
//! weights and the accepted position's hidden state — drafting is
//! speculative, so it never touches the committed state (§8.3: verify
//! writes staging slots; commit is the walk's pointer append). The
//! drafts feed the §7.3 `tree_build`'s MTP branch, and their
//! acceptance is measured into the §7.4 per-source α EMA the pick's
//! `d_mtp` consumes.

use crate::forward::{ForwardError, ModelWeights, rmsnorm};
use crate::tree::masked_argmax;

/// One sequential MTP draft pass ([`MtpStepper`]) — the §7.2
/// "sequential fallback: runs `d ∈ {0..3}` passes (`d × 0.27 GB`)".
///
/// The stepper holds the evolving hidden state; each [`MtpStepper::step`]
/// runs the plan's sequence and returns the drafted token. `None`
/// means the masked head allowed no token (the §9 dead end) — the
/// chain stops and the caller keeps the drafts taken so far.
///
/// The mask argument is the grammar row for the state the chain is
/// drafting from (`None` = unconstrained). A masked pass reads only
/// the allowed rows of the shared head — the §5.6 masked-head win the
/// plan budgets the chain's bandwidth with — so a grammar-constrained
/// chain proposes only legal tokens by construction; the caller still
/// owns the DFA and steps it per accepted draft.
#[derive(Debug)]
pub struct MtpStepper<'a> {
    weights: &'a ModelWeights,
    hidden: Vec<f32>,
    steps: usize,
}

impl<'a> MtpStepper<'a> {
    /// A chain from the accepted position's hidden state.
    ///
    /// # Errors
    /// [`ForwardError::ShapeMismatch`] when `hidden` disagrees with
    /// the weights' `d_model` (the forward's error convention).
    pub fn new(weights: &'a ModelWeights, hidden: &[f32]) -> Result<Self, ForwardError> {
        let d = weights.mtp.norm.len();
        if hidden.len() != d {
            return Err(ForwardError::ShapeMismatch {
                what: "mtp hidden".to_string(),
                expected: d,
                actual: hidden.len(),
            });
        }
        Ok(Self {
            weights,
            hidden: hidden.to_vec(),
            steps: 0,
        })
    }

    /// The chain's evolving hidden state (the next pass's input).
    #[must_use]
    pub fn hidden(&self) -> &[f32] {
        &self.hidden
    }

    /// Draft passes taken so far (the chain's depth so far).
    #[must_use]
    pub const fn steps(&self) -> usize {
        self.steps
    }

    /// One pass: `h' = h + proj(rmsnorm(h, mtp_norm))` (the block
    /// fused with its residual), then the shared head on `h'` —
    /// masked rows when `mask` is given, the full head otherwise —
    /// and the §7.5 temperature-0 argmax as the draft.
    ///
    /// # Errors
    /// [`ForwardError::ShapeMismatch`] on a tensor disagreement (the
    /// same errors [`ModelWeights::validate`] catches).
    pub fn step(&mut self, mask: Option<&[u64]>) -> Result<Option<u32>, ForwardError> {
        let w = self.weights;
        let normed = rmsnorm(&self.hidden, &w.mtp.norm)?;
        let proj = w.mtp.proj.matvec(&normed);
        let fused: Vec<f32> = self.hidden.iter().zip(proj).map(|(h, p)| h + p).collect();
        let head = rmsnorm(&fused, &w.final_norm)?;
        let draft = match mask {
            Some(row) => masked_argmax(&mtp_masked_head_logits(w, &head, row), Some(row)),
            None => masked_argmax(&w.lm_head.matvec(&head), None),
        };
        if draft.is_some() {
            self.hidden = fused;
            self.steps += 1;
        }
        Ok(draft)
    }
}

/// The shared head's logits restricted to the mask's allowed rows
/// (§5.6 `lm_head_rows` host semantics: the head reads kilobytes —
/// the allowed rows — instead of the full `vocab × d_model` matrix).
/// Disallowed entries never participate in the argmax, so the masked
/// draft equals the §9 `sample_mask` argmax over the full head.
fn mtp_masked_head_logits(weights: &ModelWeights, head: &[f32], row: &[u64]) -> Vec<f32> {
    let rows = weights.lm_head.rows;
    let mut logits = vec![0.0f32; rows];
    for (wi, &word) in row.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            let idx = wi * 64 + w.trailing_zeros() as usize;
            w &= w - 1;
            if idx >= rows {
                continue;
            }
            // Fixed ascending reduction order (the matvec's order).
            logits[idx] = weights
                .lm_head
                .row(idx)
                .iter()
                .zip(head)
                .map(|(w, &v)| w * v)
                .sum();
        }
    }
    logits
}

/// The whole chain: `depth` sequential passes from `hidden`
/// (§7.2 "sequential fallback: runs `d ∈ {0..3}` passes"). Convenience
/// over [`MtpStepper`] for callers that draft under one grammar
/// context; `mask_of` produces the per-pass grammar row (keyed on the
/// pass ordinal — the caller's DFA is still theirs to step), or
/// `None` for an unconstrained chain.
///
/// # Errors
/// See [`MtpStepper::new`] / [`MtpStepper::step`].
pub fn mtp_chain(
    weights: &ModelWeights,
    hidden: &[f32],
    depth: usize,
    mut mask_of: impl FnMut(usize) -> Option<Vec<u64>>,
) -> Result<Vec<u32>, ForwardError> {
    let mut stepper = MtpStepper::new(weights, hidden)?;
    let mut drafts = Vec::with_capacity(depth);
    for pass in 0..depth {
        let mask = mask_of(pass);
        let Some(token) = stepper.step(mask.as_deref())? else {
            break;
        };
        drafts.push(token);
    }
    Ok(drafts)
}
