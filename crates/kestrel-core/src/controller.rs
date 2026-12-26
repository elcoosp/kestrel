//! Cost-aware window controller inputs (§12 Days 9–12): expert-major
//! grouping (§5.3 `route_select_sort`), the expert-union overlap ρ
//! measured on recorded routing traces, and the D12 `W_max` decision.
//!
//! It also carries the §7.4 cost-aware window controller itself (§12
//! Days 17–20, the row's "cost-aware controller" noun): the
//! per-iteration pick of [`WindowPick`] `(mode, W_cap, d_mtp)` among
//! the plan's "precompiled ICB variants (`Tree W≤8`, `ExactCopy W=16`)"
//! by the §7.4 gain formula
//!
//! ```text
//! gain = E_committed(W, α_src) / ( (D + S + R·m_est(W) + B_draft) · 1.08 / BW )
//! ```
//!
//! with the §7.1 union model `m(W) = 1 + (m_ind(W)−1)·(1−ρ)`, the §11.2
//! `E = (1−α^W)/(1−α)`, and the §11 roofline guard
//! `time = max(bytes·1.08/BW, FLOPs/2.5 TFLOPS)` — the gap thread's
//! "≈1 µs" decision (§7.4).
//!
//! The plan assigns the controller to `kestrel-core` (§14 "model,
//! state, snapshots, controller"). These are the host-side reference
//! semantics the GPU `route_select_sort` kernel (§5.3, slice 2) and the
//! gap-thread controller (§7.4) must reproduce: a counting sort into
//! expert-major lists so each expert streams once (errata E6), the
//! ρ estimator that turns the Days 4–8 routing traces into the D12
//! `W_max` decision, and the gain argmax the daemon's verify loop runs
//! per iteration.

use std::collections::{HashMap, VecDeque};

use crate::config::ModelConfig;
use crate::forward::RoutingTraceRecorder;
use crate::trace::{NGRAM_SLOTS, NgramTable, RecordedTrace, TraceError, ngram_hash};
use crate::tree::{EXACT_COPY_ALPHA_GATE, TREE_W_MAX};

/// One expert's routed work: `(node, route_weight)` pairs in node order.
pub type ExpertGroup = (u32, Vec<(u32, f32)>);

/// Expert-major grouping of one window's routing decisions (§5.3
/// `route_select_sort`): counting sort of the `(node, expert)` pairs so
/// every expert appears exactly once as a group (errata E6), groups in
/// ascending expert order, and the shared expert appended last (slot
/// `top_k`, "same dispatch, no extra launch") covering every node.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertMajorGroups {
    /// `(expert_id, [(node, weight)])` groups, ascending expert id,
    /// shared expert last.
    pub groups: Vec<ExpertGroup>,
    /// Unique routed experts `U` (the §7.1 union size, excluding the
    /// shared expert).
    pub unique_experts: usize,
}

/// Group `nodes`' top-k selections expert-major. `shared_expert` is the
/// always-on expert id appended last; `n_experts` sizes the counting
/// array (an id ≥ `n_experts` panics — caller contract, like slice
/// indexing).
///
/// # Panics
/// Panics if an expert id is ≥ `n_experts`.
#[must_use]
pub fn route_select_sort(
    nodes: &[Vec<(u32, f32)>],
    shared_expert: u32,
    n_experts: usize,
) -> ExpertMajorGroups {
    // Counting sort pass 1: occurrences per expert.
    let mut counts = vec![0u32; n_experts];
    for node_sel in nodes {
        for &(e, _) in node_sel {
            assert!(
                (e as usize) < n_experts,
                "expert id {e} out of range for {n_experts} experts"
            );
            counts[e as usize] += 1;
        }
    }
    // Pass 2: emit groups in ascending expert order (each expert's
    // tiles stream exactly once, §5.3/E6).
    let mut groups: Vec<ExpertGroup> = Vec::new();
    let mut unique = 0usize;
    for (e, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        unique += 1;
        let mut members = Vec::with_capacity(c as usize);
        for (node, sel) in nodes.iter().enumerate() {
            for &(eid, w) in sel {
                if eid as usize == e {
                    members.push((u32::try_from(node).unwrap_or(u32::MAX), w));
                }
            }
        }
        groups.push((u32::try_from(e).unwrap_or(u32::MAX), members));
    }
    let all_nodes: Vec<(u32, f32)> = (0..nodes.len())
        .map(|n| (u32::try_from(n).unwrap_or(u32::MAX), 1.0))
        .collect();
    groups.push((shared_expert, all_nodes));
    ExpertMajorGroups {
        groups,
        unique_experts: unique,
    }
}

/// Expected unique-expert union for a window of `window` nodes routing
/// independently over `n_experts` experts at `top_k` (§7.1):
/// `n_experts·(1−((n_experts−top_k)/n_experts)^W)`. Units: expert
/// counts (multiply the plan's per-expert multiplier by nothing — the
/// plan's `m_ind` table is this quantity divided by `top_k`).
#[must_use]
pub fn expected_unique_experts(window: usize, n_experts: usize, top_k: usize) -> f32 {
    if window == 0 || n_experts == 0 || top_k == 0 {
        return 0.0;
    }
    let n = n_experts as f32;
    let k = top_k.min(n_experts) as f32;
    let miss = (n - k) / n;
    let unique = n * (1.0 - miss.powf(window as f32));
    unique.max(k)
}

/// Invert the union model (§7.1) for ρ:
/// `U_obs = top_k·(1 + (m_ind(W)−1)·(1−ρ))` solved for ρ, clamped to
/// [0, 1]. `W = 1` is trivially ρ = 1 (one node, no union to grow).
#[must_use]
pub fn estimate_rho(unique_experts: usize, window: usize, config: &ModelConfig) -> f32 {
    let top_k = config.top_k.max(1);
    if window <= 1 {
        return 1.0;
    }
    let m_ind = expected_unique_experts(window, config.n_experts, top_k) / top_k as f32;
    if (m_ind - 1.0) <= 1e-6 {
        return 1.0;
    }
    let u = unique_experts as f32 / top_k as f32;
    let rho = 1.0 - (u - 1.0) / (m_ind - 1.0);
    rho.clamp(0.0, 1.0)
}

/// The D12 `W_max` decision (§12 Days 9–12): `ρ < 0.35` keeps the
/// conservative cap of 4 (the plan's kill-criteria anchor), `ρ ≥ 0.35`
/// proceeds as modeled with the full window of 8.
#[must_use]
pub fn w_cap_decision(rho: f32) -> usize {
    if rho < 0.35 { 4 } else { 8 }
}

/// The full D12 decision (§12 Days 9–12 exit gate): "`ρ<0.2` → cap
/// `W_max=4` and weight MTP more; `ρ≥0.35` → proceed as modeled".
/// `w_cap` follows [`w_cap_decision`] (the low-ρ and middle bands both
/// keep the conservative cap of 4); `weight_mtp` adds the plan's MTP
/// weighting inside the `ρ < 0.2` band — the MTP chain itself is the
/// Days 17–20 row's MTP slice, so the flag is the decision's output,
/// not a drafting behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct D12Decision {
    /// `W_max` cap (4 conservative / middle, 8 as modeled).
    pub w_cap: usize,
    /// `ρ < 0.2`: weight the MTP draft source more (§12 decision band).
    pub weight_mtp: bool,
}

/// Measure the D12 decision from a measured `rho` (§12 Days 9–12).
#[must_use]
pub fn d12_decision(rho: f32) -> D12Decision {
    D12Decision {
        w_cap: w_cap_decision(rho),
        weight_mtp: rho < 0.2,
    }
}

/// What one trace measurement produced (§12 Days 9–12 outputs).
#[derive(Debug, Clone, PartialEq)]
pub struct RhoReport {
    /// Sliding windows measured across the trace.
    pub windows: u32,
    /// Mean ρ over the measured windows.
    pub rho_mean: f32,
    /// EMA of the observed unique-expert count (§7.4 `m_est(W)`).
    pub m_est: f32,
    /// `W_max` chosen by the D12 gate on `rho_mean`.
    pub w_cap: usize,
}

/// Measure ρ over `window`-node sliding windows of the trace's
/// layer-0 routing events (one event per token per layer; layer 0 is
/// the first layer of every token, the same layer-group the plan's
/// per-layer traces feed). Each window's unique-expert count comes from
/// the same counting sort as [`route_select_sort`], so the estimator
/// and the dispatcher agree on what "unique" means.
#[must_use]
pub fn measure_trace(
    trace: &RoutingTraceRecorder,
    window: usize,
    config: &ModelConfig,
) -> RhoReport {
    let layer0: Vec<&[(u32, f32)]> = trace
        .events()
        .iter()
        .filter(|ev| ev.layer == 0)
        .map(|ev| ev.selections.as_slice())
        .collect();
    let step = window.max(1);
    let mut rho_sum = 0.0f32;
    let mut rho_n = 0u32;
    let mut m_est = 0.0f32;
    let mut windows = 0u32;
    let mut idx = 0usize;
    while idx + step <= layer0.len() {
        let nodes: Vec<Vec<(u32, f32)>> = layer0[idx..idx + step]
            .iter()
            .map(|sel| (*sel).to_vec())
            .collect();
        let grouped = route_select_sort(&nodes, u32::MAX, config.n_experts.max(1));
        // Shared expert is appended by the sort; exclude it from the
        // union measurement (it is not a routed expert).
        let rho = estimate_rho(grouped.unique_experts, step, config);
        rho_sum += rho;
        rho_n += 1;
        // §7.4 m_est EMA of the observed unique count (α = 0.3).
        let observed = grouped.unique_experts as f32;
        m_est = if windows == 0 {
            observed
        } else {
            0.7 * m_est + 0.3 * observed
        };
        windows += 1;
        idx += step;
    }
    let rho_mean = if rho_n == 0 {
        1.0
    } else {
        rho_sum / rho_n as f32
    };
    RhoReport {
        windows,
        rho_mean,
        m_est,
        w_cap: w_cap_decision(rho_mean),
    }
}

// ---------- §12 Days 9–12: the recorded-trace α proxy ----------
//
// The row's remaining noun half: "measure ρ **and α-proxy** on
// **recorded** agent traces". The ρ half is [`measure_trace`] over the
// recorded events; this half replays the trace's own token stream
// through the §7.2 standard-mode n-gram draft (`NgramTable`, the
// daemon index's semantics) and scores every draft against the
// recorded continuation — the per-source α the §7.4 controller
// consumes ("an EMA per (draft source, position, grammar-span vs.
// free-text)"), measured offline without running the speculation loop.
// It also measures the §7.2.1 exact-copy trigger's index quantity: the
// unique strictly-earlier 4-gram match rate that arms the `W = 16`
// chain once α crosses the gate.

/// Inputs for [`measure_alpha_proxy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlphaProxyInputs {
    /// The replayed §7.2 index's slot count — a non-empty power of two;
    /// [`crate::trace::NGRAM_SLOTS`] (the plan's 2²²) at scale, smaller
    /// for fixtures.
    pub ngram_slots: usize,
}

impl Default for AlphaProxyInputs {
    fn default() -> Self {
        Self {
            ngram_slots: NGRAM_SLOTS,
        }
    }
}

/// What the recorded-trace α-proxy measurement produced (§12 Days 9–12
/// outputs, the α half of the row's noun).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AlphaProxyReport {
    /// Drafting opportunities measured: positions with a recorded
    /// continuation (trace length − 2).
    pub positions: u32,
    /// Positions where the §7.2 standard-mode draft offered tokens and
    /// the recording covers the whole offer — an offer reaching past
    /// the trace's end is not an observation (the live loop's verify
    /// walk supplies every drafted token's outcome; a truncated
    /// recording cannot), so it is neither counted nor folded.
    pub drafted: u32,
    /// Drafts whose first token equals the recorded continuation (the
    /// temperature-0 walk's acceptance condition).
    pub first_token_hits: u32,
    /// The n-gram source's α EMA (weight 0.3, the repo's EMA weight,
    /// over per-draft `accepted/offered`); 0.0 when nothing drafted.
    pub alpha_ngram: f32,
    /// The same EMA restricted to structured-span drafts (§7.4's
    /// "grammar-span" axis); 0.0 when none measured.
    pub alpha_structured: f32,
    /// The same EMA restricted to free-text drafts; 0.0 when none
    /// measured.
    pub alpha_free: f32,
    /// Scored drafts whose continuation tokens sit in a structured
    /// span (the structured EMA's observation count).
    pub structured_drafted: u32,
    /// Scored drafts whose continuation tokens sit in free text.
    pub free_drafted: u32,
    /// Mean accepted prefix depth over scored drafts (≤
    /// [`crate::trace::NGRAM_DRAFT_TOKENS`]; `E − 1` evidence for the
    /// §11.2 commitment the §7.4 gain formula prices).
    pub mean_accepted: f32,
    /// Positions holding a unique strictly-earlier verified 4-gram
    /// match (§7.2.1 — the exact-copy trigger's index quantity).
    pub copy_positions: u32,
    /// Longest run of consecutive copy positions (the verbatim span
    /// length the `W = 16` chain would carry).
    pub longest_copy_span: usize,
    /// Whether the measured α crosses the §7.2.1 arm gate
    /// (`EXACT_COPY_ALPHA_GATE`): the trigger's α half on real trace
    /// data.
    pub alpha_over_copy_gate: bool,
}

/// One fold of the α EMA: the first observation seeds with the raw
/// rate, later ones apply the repo's 0.3-weight update.
fn fold_alpha(prev: f32, rate: f32, first: bool) -> f32 {
    if first {
        rate
    } else {
        prev.mul_add(0.7, 0.3 * rate)
    }
}

/// Measure the §7.4 α-proxy on a recorded agent trace (§12 Days 9–12):
/// replay `trace`'s token stream through the §7.2 standard-mode n-gram
/// draft — inserting each committed position into the replayed index,
/// drafting at the position the live daemon would have, and scoring
/// the draft against the recorded continuation — and fold the
/// per-draft acceptance into the per-span-kind α EMAs the §7.4
/// controller consumes. A draft never sees its own future: the replay
/// table holds only strictly-earlier positions, so every drafted token
/// comes from the trace's committed past, exactly as in the live
/// serving loop.
///
/// Also measures the §7.2.1 exact-copy trigger's index quantity per
/// position — the unique strictly-earlier verified 4-gram match — and
/// the longest consecutive verbatim span it would drive the `W = 16`
/// chain over.
///
/// # Errors
/// [`TraceError::BadGeometry`] for a non-power-of-two
/// [`AlphaProxyInputs::ngram_slots`]; [`TraceError::TableFull`] when
/// that index fills (geometry far too small for the trace).
#[must_use = "the measurement runs the full §7.2 replay"]
pub fn measure_alpha_proxy(
    trace: &RecordedTrace,
    inputs: &AlphaProxyInputs,
) -> Result<AlphaProxyReport, TraceError> {
    let tokens = trace.tokens();
    let spans = trace.spans();
    let mut table = NgramTable::with_slots(inputs.ngram_slots)?;
    let mut report = AlphaProxyReport::default();
    let mut sum_accepted = 0u64;
    let mut current_run = 0usize;
    let mut last_copy_pos: Option<usize> = None;
    // Every position with a recorded continuation is a drafting
    // opportunity; the last token has none and neither drafts nor
    // inserts (the cross-pinned loop inserts 2..len-1, mirroring the
    // daemon's insert-every-commit before the next draft).
    if tokens.len() < 3 {
        report.alpha_over_copy_gate = report.alpha_ngram > EXACT_COPY_ALPHA_GATE;
        return Ok(report);
    }
    for pos in 2..tokens.len() - 1 {
        table.insert(tokens, pos)?;
        report.positions += 1;

        // §7.2 standard-mode draft, scored against the recorded
        // continuation (temperature 0: accept the matching prefix).
        // An offer reaching past the recording is not an observation:
        // the live loop's verify walk always supplies the outcome for
        // every drafted token, a truncated recording cannot, and
        // folding it would book unconfirmable tokens as misses.
        let history = &tokens[..=pos];
        let draft = table.draft(history, pos);
        if !draft.is_empty() && pos + 1 + draft.len() <= tokens.len() {
            let mut accepted = 0usize;
            while accepted < draft.len() && draft[accepted] == tokens[pos + 1 + accepted] {
                accepted += 1;
            }
            report.drafted += 1;
            report.first_token_hits += u32::from(draft[0] == tokens[pos + 1]);
            sum_accepted += accepted as u64;
            let rate = accepted as f32 / draft.len() as f32;
            let first = report.drafted == 1;
            report.alpha_ngram = fold_alpha(report.alpha_ngram, rate, first);
            match spans[pos + 1] {
                crate::trace::SpanKind::Structured => {
                    let first_span = report.structured_drafted == 0;
                    report.structured_drafted += 1;
                    report.alpha_structured = fold_alpha(report.alpha_structured, rate, first_span);
                }
                crate::trace::SpanKind::Free => {
                    let first_span = report.free_drafted == 0;
                    report.free_drafted += 1;
                    report.alpha_free = fold_alpha(report.alpha_free, rate, first_span);
                }
            }
        }

        // §7.2.1 exact-copy quantity: the 4-gram ending at `pos` must
        // have exactly one strictly-earlier verified occurrence (the
        // just-inserted entry at `pos` never counts).
        if pos >= 3 {
            let query = &tokens[pos - 3..=pos];
            let key4 = ngram_hash(query);
            let mut matched: Option<usize> = None;
            let mut ambiguous = false;
            for m in table.chain(key4) {
                if m == pos || m < 3 || tokens[m - 3..=m] != *query {
                    continue;
                }
                if matched.is_some() {
                    ambiguous = true;
                    break;
                }
                matched = Some(m);
            }
            if !ambiguous && matched.is_some() {
                report.copy_positions += 1;
                current_run = if last_copy_pos == Some(pos - 1) {
                    current_run + 1
                } else {
                    1
                };
                last_copy_pos = Some(pos);
                report.longest_copy_span = report.longest_copy_span.max(current_run);
            }
        }
    }
    report.mean_accepted = if report.drafted == 0 {
        0.0
    } else {
        sum_accepted as f32 / report.drafted as f32
    };
    report.alpha_over_copy_gate = report.alpha_ngram > EXACT_COPY_ALPHA_GATE;
    Ok(report)
}

/// The full Days 9–12 measurement over one recorded agent trace: the
/// ρ half ([`measure_trace`] over the recorded events), the α half
/// ([`measure_alpha_proxy`] over the recorded tokens), and the D12
/// gate's decision on the measured ρ — the row's
/// "measure ρ and α-proxy on recorded agent traces" observable, plus
/// the §12 decision band it feeds.
///
/// # Errors
/// Propagates [`measure_alpha_proxy`]'s errors.
#[must_use = "the measurement runs the full §7.2 replay"]
pub fn measure_recorded_trace(
    trace: &RecordedTrace,
    window: usize,
    config: &ModelConfig,
    inputs: &AlphaProxyInputs,
) -> Result<TraceReport, TraceError> {
    let rho = measure_trace(&trace.to_recorder(), window, config);
    let alpha = measure_alpha_proxy(trace, inputs)?;
    let decision = d12_decision(rho.rho_mean);
    Ok(TraceReport {
        rho,
        alpha,
        decision,
    })
}

/// Everything one recorded-trace measurement produced (§12 Days 9–12).
#[derive(Debug, Clone, PartialEq)]
pub struct TraceReport {
    /// The ρ half: sliding-window routing overlap over the recorded
    /// events.
    pub rho: RhoReport,
    /// The α half: the §7.4 per-source α proxies over the recorded
    /// tokens.
    pub alpha: AlphaProxyReport,
    /// The D12 decision band on the measured ρ.
    pub decision: D12Decision,
}

/// §7.4 window-controller constants: the §0.3 byte split and §11
/// roofline numbers the gain denominator needs. The daemon serves the
/// plan's target model, so it uses [`TrafficModel::default`]; the
/// fields are parameters so the core tests can pin the formula against
/// the plan's own worked anchors and sweep regimes around them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrafficModel {
    /// Dense per-iteration bytes `D + S` (§0.3: non-routed 1.24 GB +
    /// per-iteration state/KV 0.19 GB).
    pub dense_bytes: f32,
    /// One token's routed read `R` (§0.3: 0.56 GB at 4.5 bpw) —
    /// scaled by the §7.1 union multiplier `m(W)`.
    pub routed_bytes: f32,
    /// Sustained GEMV bandwidth (§11: 90 GB/s, 75 % of peak).
    pub bandwidth_bps: f32,
    /// Dispatch-gap/tail overhead factor (§11: 1.08).
    pub overhead: f32,
    /// Per-token compute (§10.1: ≈6 GFLOP/token), scaled by the
    /// window width in the roofline guard.
    pub flops_per_token: f32,
    /// Achieved matmul ceiling (errata E5: 2.5 TFLOPS on M4).
    pub flops_ceiling: f32,
    /// One MTP draft step's incremental bytes (§0.3: ≈0.27 GB/draft
    /// step, "highest-risk assumption") — the `B_draft(d)` term.
    pub mtp_draft_bytes: f32,
}

impl Default for TrafficModel {
    fn default() -> Self {
        Self {
            dense_bytes: 1.24e9 + 0.19e9,
            routed_bytes: 0.56e9,
            bandwidth_bps: 90.0e9,
            overhead: 1.08,
            flops_per_token: 6.0e9,
            flops_ceiling: 2.5e12,
            mtp_draft_bytes: 0.27e9,
        }
    }
}

/// §7.4 expected committed tokens per verify iteration,
/// `E = (1−α^W)/(1−α)` (§11.2). A verify iteration always commits its
/// correction, so `E(0, α) = 1`; α = 0 accepts no drafts (E = 1, the
/// raw-decode anchor); α ≥ 1 is the perfect-acceptance limit (E = W).
#[must_use]
pub fn e_committed(w: usize, alpha: f32) -> f32 {
    if w == 0 {
        return 1.0;
    }
    if alpha >= 1.0 {
        return w as f32;
    }
    (1.0 - alpha.powi(i32::try_from(w).unwrap_or(i32::MAX))) / (1.0 - alpha)
}

/// §7.1 union multiplier for a window of `w` nodes:
/// `m(W) = 1 + (m_ind(W)−1)·(1−ρ)` where
/// `m_ind(W) = n_experts·(1−((n−top_k)/n)^W)/top_k` is the
/// independent-routing multiplier (the [`expected_unique_experts`]
/// union divided by `top_k`) and ρ is the measured routing overlap.
/// At `W = 1` (or ρ = 1) the window reads one token's Top-8: m = 1.
#[must_use]
pub fn union_multiplier(w: usize, rho: f32, n_experts: usize, top_k: usize) -> f32 {
    if w <= 1 || n_experts == 0 || top_k == 0 {
        return 1.0;
    }
    let m_ind = expected_unique_experts(w, n_experts, top_k) / top_k.max(1) as f32;
    1.0 + (m_ind - 1.0) * (1.0 - rho.clamp(0.0, 1.0))
}

/// Shared evaluation geometry for the §7.4 gain: the byte/roofline
/// model plus the routing geometry the §7.1 union multiplier needs.
#[derive(Clone, Copy)]
struct GainGeom<'a> {
    traffic: &'a TrafficModel,
    n_experts: usize,
    top_k: usize,
}

/// One verify iteration's gain (§7.4): expected committed tokens over
/// the iteration's roofline time. `w` is the verified window width
/// (tree nodes or chain positions), `d` the MTP draft depth inside it
/// (its drafts add `B_draft` bytes; their acceptance credit comes from
/// `alpha_mtp`, `None` = unmeasured → no credit), and `rho` the
/// measured overlap for the window's routing union.
fn window_gain(
    w: usize,
    d: usize,
    alpha_src: f32,
    alpha_mtp: Option<f32>,
    rho: f32,
    geom: &GainGeom<'_>,
) -> f32 {
    let traffic = geom.traffic;
    // Mixed-source numerator: the n-gram-drafted prefix plus the MTP
    // depth's own acceptance, minus the correction both E terms count
    // (one verify iteration commits one correction).
    let mtp_alpha = alpha_mtp.unwrap_or(0.0);
    let e = (e_committed(w - d, alpha_src) + e_committed(d, mtp_alpha) - 1.0).max(1.0);
    let bytes = traffic.dense_bytes
        + traffic.routed_bytes * union_multiplier(w, rho, geom.n_experts, geom.top_k)
        + traffic.mtp_draft_bytes * d as f32;
    let time = (bytes * traffic.overhead / traffic.bandwidth_bps)
        .max(traffic.flops_per_token * w as f32 / traffic.flops_ceiling);
    e / time
}

/// The §7.4 pick among the plan's "precompiled ICB variants (`Tree
/// W≤8`, `ExactCopy W=16`)": enumerate every eligible variant's
/// `(W, d_mtp)` and return the gain-maximizing one (ties keep the
/// first candidate — trees sweep ascending `W` then `d`, so a tie
/// resolves to the smallest, most conservative window).
///
/// Eligibility: the tree sweeps `W ∈ 1..=w_cap` with
/// `d ∈ 0..=min(d_mtp_cap, mtp_kmax)` (MTP depths only when the
/// §7.2 source-2 chain supplies drafts — `mtp_available`; an
/// unmeasured `alpha_mtp` still enumerates but never wins, since its
/// drafts cost `B_draft` for zero E credit); the §7.3 Linear
/// Exact-Copy Chain sweeps its single `W = exact_copy_window` when —
/// and only when — the §7.2.1 trigger is armed (`exact_copy_armed`:
/// the α gate plus the unique Tier 0/1 4-gram match, conditions the
/// caller probes). The chain's gain uses `rho_copy` — the plan
/// attributes verbatim-copy spans their own "high temporal locality
/// (ρ ≥ 0.5)" (§7.2.1) — while the tree uses `rho`.
///
/// The caller owns the §3.1 bindings: `w_cap` is the governor's
/// `W_max` (8 as modeled, 4 throttled), `d_mtp_cap` its `d_mtp` cap
/// (3 nominal, 1 throttled), and `exact_copy_window` the chain's
/// thermal-bound window (16 nominal, 4 throttled — the daemon's
/// established de-rate). `rho` is the conservative 0.0 until
/// multi-node verify windows measure the overlap (§7.1's ρ model then
/// prices the union; the D12 offline measurement feeds it the same
/// way).
#[must_use]
pub fn pick_window(inputs: &WindowInputs) -> WindowPick {
    let geom = GainGeom {
        traffic: &inputs.traffic,
        n_experts: inputs.n_experts,
        top_k: inputs.top_k,
    };
    let w_max = inputs.w_cap.clamp(1, TREE_W_MAX);
    let d_max = if inputs.mtp_available {
        inputs.d_mtp_cap.min(inputs.mtp_kmax)
    } else {
        0
    };
    let mut best: Option<WindowPick> = None;
    for w in 1..=w_max {
        for d in 0..=d_max.min(w - 1) {
            let gain = window_gain(
                w,
                d,
                inputs.alpha_ngram,
                inputs.alpha_mtp,
                inputs.rho,
                &geom,
            );
            let pick = WindowPick {
                mode: WindowMode::HybridTree,
                w_cap: w,
                d_mtp: d,
                gain,
            };
            if best.is_none_or(|b| gain > b.gain) {
                best = Some(pick);
            }
        }
    }
    let tree = best.unwrap_or(WindowPick {
        mode: WindowMode::HybridTree,
        w_cap: 1,
        d_mtp: 0,
        gain: 0.0,
    });
    if inputs.exact_copy_armed && inputs.exact_copy_window > 0 {
        let gain = window_gain(
            inputs.exact_copy_window,
            0,
            inputs.alpha_ngram,
            None,
            inputs.rho_copy,
            &geom,
        );
        if gain > tree.gain {
            return WindowPick {
                mode: WindowMode::ExactCopy,
                w_cap: inputs.exact_copy_window,
                d_mtp: 0,
                gain,
            };
        }
    }
    tree
}

/// §7.4 pick variants — the plan's "precompiled ICB variants (`Tree
/// W≤8`, `ExactCopy W=16`)".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowMode {
    /// §7.3 "Hybrid Tree (`W ≤ 8`)": the merged n-gram (+ MTP, once the
    /// §7.2 source-2 chain lands) draft tree.
    HybridTree,
    /// §7.3 "Linear Exact-Copy Chain (`W = 16`)": the §7.2.1
    /// long-span verbatim chain.
    ExactCopy,
}

impl WindowMode {
    /// Stable name for stats surfaces and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HybridTree => "hybrid_tree",
            Self::ExactCopy => "exact_copy",
        }
    }
}

/// The §7.4 controller's per-iteration decision
/// `(mode, W_cap, d_mtp)` plus the gain it was picked for (expected
/// tok/s under the §7.4 formula — the quantity to compare against the
/// row's ≥80 tok/s exit gate once real traces run).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowPick {
    /// The ICB variant to run this iteration.
    pub mode: WindowMode,
    /// The window cap: tree nodes for [`WindowMode::HybridTree`], the
    /// chain's linear length for [`WindowMode::ExactCopy`].
    pub w_cap: usize,
    /// MTP draft depth (§6 "d∈{0..3}"): the depth the tree's MTP
    /// branch drafts at once the §7.2 source-2 chain supplies drafts;
    /// 0 until then.
    pub d_mtp: usize,
    /// The winning variant's gain (§7.4 formula, expected tok/s).
    pub gain: f32,
}

/// The §7.4 controller's measured inputs — every field is a quantity
/// the daemon already tracks (session α EMAs, governor caps, config
/// geometry) or a documented plan constant ([`TrafficModel`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowInputs {
    /// The n-gram source's §7.4 α EMA ([`SourceAlpha`]'s instance),
    /// both the tree numerator's α and the §7.2.1 arm gate's quantity.
    pub alpha_ngram: f32,
    /// Whether the §7.2 source-2 MTP chain supplies draft nodes.
    /// `false` until the chain lands; the pick then carries `d_mtp`.
    pub mtp_available: bool,
    /// The MTP source's §7.4 α EMA, once its acceptance is measured.
    /// `None` = unmeasured: MTP candidates enumerate but never win
    /// (0.27 GB/step of `B_draft` for zero E credit).
    pub alpha_mtp: Option<f32>,
    /// The model's MTP `K_max` (`ModelConfig::mtp_kmax`, §4.1).
    pub mtp_kmax: usize,
    /// The governor's §3.1 `d_mtp` cap (3 nominal, 1 throttled).
    pub d_mtp_cap: usize,
    /// The governor's §3.1 `W_max` (8 as modeled, 4 throttled).
    pub w_cap: usize,
    /// The §7.2.1 trigger armed: α over the 0.85 gate AND a unique,
    /// token-verified 4-gram match inside a bulk-inserted Tier 0/1
    /// span (the caller probes the matcher).
    pub exact_copy_armed: bool,
    /// The chain's window: `EXACT_COPY_W` (16) nominal, the §3.1
    /// thermal de-rate (4) throttled.
    pub exact_copy_window: usize,
    /// Measured routing overlap ρ for tree windows (§7.1); 0.0 is the
    /// conservative column until multi-node windows measure it.
    pub rho: f32,
    /// Routing overlap on verbatim-copy spans (§7.2.1: "high temporal
    /// locality (ρ ≥ 0.5)").
    pub rho_copy: f32,
    /// Routed-expert count (`ModelConfig::n_experts`).
    pub n_experts: usize,
    /// Router Top-k (`ModelConfig::top_k`).
    pub top_k: usize,
    /// The §0.3/§11 byte + roofline constants.
    pub traffic: TrafficModel,
}

/// The §7.4 cost-aware node pruning's inputs: the byte/roofline
/// constants the marginal-union cost prices, the routing geometry the
/// §7.1 union multiplier needs, and the window's measured overlap ρ
/// (the same conservative column the pick prices the tree at).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PruneInputs {
    /// The §0.3/§11 byte + roofline constants.
    pub traffic: TrafficModel,
    /// Measured routing overlap ρ for the window (§7.1).
    pub rho: f32,
    /// Routed-expert count (`ModelConfig::n_experts`).
    pub n_experts: usize,
    /// Router Top-k (`ModelConfig::top_k`).
    pub top_k: usize,
}

/// The §7.4 cost-aware pruning's per-path acceptance history — the
/// "**prefer nodes whose parents were accepted often**" signal (§7.4).
/// One entry per draft node's own token path (root inclusive): an EMA
/// of that path's verify-walk acceptance outcome (1.0 accepted, 0.0
/// rejected), weight 0.3 (the repo's EMA weight — the same α update
/// the per-source EMAs and `m_est` use) over the neutral 0.5 prior.
///
/// A leaf's expected accept value is its parent path's rate ("parents
/// accepted often"), and the builder's frontier preference orders by
/// the same quantity — one signal, both §7.4 rules. "Nothing anonymous
/// grows" (Axiom 2): the map is bounded — inserting past
/// [`NodeAcceptance::CAPACITY`] evicts the oldest paths, so a long
/// session cannot grow it without limit.
#[derive(Debug, Clone, Default)]
pub struct NodeAcceptance {
    entries: HashMap<Vec<u32>, f32>,
    order: VecDeque<Vec<u32>>,
}

impl NodeAcceptance {
    /// Bounded entry count (paths up to [`TREE_W_MAX`] tokens; 1024
    /// paths is far above any window's per-session frontier).
    pub const CAPACITY: usize = 1024;

    /// Empty history (every path reads the neutral prior).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Live entry count (bounded by [`NodeAcceptance::CAPACITY`]).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing has been observed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The bound ([`NodeAcceptance::CAPACITY`]).
    #[must_use]
    pub const fn capacity(&self) -> usize {
        Self::CAPACITY
    }

    /// Fold one draft node's walk outcome into its path's EMA.
    pub fn observe(&mut self, path: &[u32], accepted: bool) {
        if self.entries.len() >= Self::CAPACITY
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        let rate = f32::from(u8::from(accepted));
        let value = self
            .entries
            .get(path)
            .map_or(0.5, |&v| v)
            .mul_add(0.7, 0.3 * rate);
        if self.entries.insert(path.to_vec(), value).is_none() {
            self.order.push_back(path.to_vec());
        }
    }

    /// The path's acceptance rate (§7.4 preference key and the leaf
    /// admission's expected accept value). Unobserved paths read the
    /// neutral 0.5 prior.
    #[must_use]
    pub fn acceptance_of(&self, path: &[u32]) -> f32 {
        self.entries.get(path).copied().unwrap_or(0.5)
    }
}

/// §7.4 cost-aware leaf admission (the pruning's second rule): "**drop
/// leaf nodes whose expected expert-union contribution exceeds their
/// expected accept value**". `parent_path` is the candidate leaf's
/// parent token path (the rate [`NodeAcceptance`] stores for it is the
/// leaf's expected accept probability); `window` is the width the
/// window already carries (the leaf would widen it to `window + 1`).
///
/// The two sides are the plan's own quantities:
///
/// - *cost* — the marginal routed bytes the leaf's expert set adds,
///   `R·(m(window+1) − m(window))` under the §7.1 union model, guarded
///   by the §11 roofline (`time = max(bytes·1.08/BW, FLOPs/2.5
///   TFLOPS)` on the marginal too);
/// - *value* — the expected acceptance `α_parent` times the §11.1 raw
///   iteration `(D + S + R)·1.08/BW` the accepted leaf saves (the
///   counterfactual is plain decode of that token).
///
/// At the plan constants and ρ = 0 the boundary sits at α ≈ 0.27 for
/// the first leaf: the neutral prior admits, a repeatedly rejected
/// parent path loses its leaves.
#[must_use]
pub fn leaf_admitted(
    parent_path: &[u32],
    window: usize,
    inputs: &PruneInputs,
    history: &NodeAcceptance,
) -> bool {
    let w = window.max(1);
    let t = &inputs.traffic;
    let m_next = union_multiplier(w + 1, inputs.rho, inputs.n_experts, inputs.top_k);
    let m_cur = union_multiplier(w, inputs.rho, inputs.n_experts, inputs.top_k);
    let cost = (t.routed_bytes * (m_next - m_cur) * t.overhead / t.bandwidth_bps)
        .max(t.flops_per_token / t.flops_ceiling);
    let alpha_parent = history.acceptance_of(parent_path);
    let value = alpha_parent * (t.dense_bytes + t.routed_bytes) * t.overhead / t.bandwidth_bps;
    value >= cost
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The §12 Days 9–12 decision bands: "ρ<0.2 → cap `W_max=4` and
    /// weight MTP more; ρ≥0.35 → proceed as modeled" — the middle band
    /// keeps the conservative cap without the MTP weighting.
    #[test]
    fn d12_bands_cap_and_weight_mtp() {
        let low = d12_decision(0.1);
        assert_eq!(low.w_cap, 4, "low ρ keeps the conservative cap");
        assert!(low.weight_mtp, "low ρ weights MTP more");
        let mid = d12_decision(0.3);
        assert_eq!(mid.w_cap, 4, "the middle band keeps the conservative cap");
        assert!(!mid.weight_mtp, "only the ρ<0.2 band weights MTP");
        let high = d12_decision(0.4);
        assert_eq!(high.w_cap, 8, "ρ≥0.35 proceeds as modeled");
        assert!(!high.weight_mtp);
        let edge = d12_decision(0.2);
        assert_eq!(edge.w_cap, 4);
        assert!(!edge.weight_mtp, "the band is ρ<0.2, not ≤");
    }
}
