//! Cost-aware window controller inputs (§12 Days 9–12): expert-major
//! grouping (§5.3 `route_select_sort`), the expert-union overlap ρ
//! measured on recorded routing traces, and the D12 `W_max` decision.
//!
//! The plan assigns the controller to `kestrel-core` (§14 "model,
//! state, snapshots, controller"). These are the host-side reference
//! semantics the GPU `route_select_sort` kernel (§5.3, slice 2) and the
//! gap-thread controller (§7.4) must reproduce: a counting sort into
//! expert-major lists so each expert streams once (errata E6), and the
//! ρ estimator that turns the Days 4–8 routing traces into the D12
//! `W_max` decision.

use crate::config::ModelConfig;
use crate::forward::RoutingTraceRecorder;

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
