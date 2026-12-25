//! Tree verify (§12 Days 17–20): the §7.3 draft-tree shape and the
//! §7.5 temperature-0 acceptance walk — the decision layer that turns a
//! draft ("the GPU n-gram & exact-copy index … copies up to 6
//! continuation tokens into the hybrid tree", §7.2) into committed
//! tokens.
//!
//! The plan assigns "model, state, snapshots, controller" to
//! `kestrel-core` (§14); the tree is the controller-side half of the
//! speculation engine: [`DraftTree`] carries the §7.3 node table
//! ("Nodes carry parent index, depth, source tag, and DFA state id" —
//! the daemon's builder resolves grammar state per node; nodes are
//! tagged with their §7.2 draft source — the n-gram index or the MTP
//! chain — so the §7.4 per-source α attribution and the cost-aware
//! pruning's acceptance history key on them), and
//! [`TreeVerifier`] runs the §7.5 "temperature = 0: argmax comparison
//! along the tree path" walk: at each visited node the model's masked
//! argmax either matches one of the node's drafted children (that
//! child is accepted and forwarded; its siblings reject without
//! touching the state) or nothing matches and the argmax itself is the
//! correction that closes the burst.
//!
//! Determinism is the row's exit gate ("byte-identical record/replay"):
//! the walk forwards accepted nodes through the same sequential
//! reference path as plain decode, so for any draft the committed burst
//! is token-exact and the committed state bitwise equal to what
//! sequential decode would have produced from the same position —
//! a draft that agrees with the model is free throughput, one that
//! disagrees never bends the stream.
//!
//! Burst size is bounded twice: the tree caps at [`TREE_W_MAX`] nodes
//! (§7.3 "Hybrid Tree (`W ≤ 8`)"), and the walk accepts at most
//! `max_accepted` drafts so the committed burst (accepted path plus
//! correction) fits the §2.2 slot ("One `E2aSlot` per iteration carries
//! up to 8 committed tokens").

/// §7.3 window cap: "Hybrid Tree (`W ≤ 8`)" — root plus up to 7 draft
/// nodes. The committed burst stays inside the §2.2 8-token slot
/// (accepted path + correction).
pub const TREE_W_MAX: usize = 8;

/// §7.2.1/§7.3 exact-copy window: "Linear Exact-Copy Chain (`W = 16`)"
/// — root (the last committed token) plus up to [`EXACT_COPY_W`] − 1
/// verbatim continuation tokens, no branching (`d_mtp = 0`). The
/// committed burst spans consecutive §2.2 slots (one `E2aSlot` carries
/// 8 tokens; a full 15-acceptance burst publishes as two).
pub const EXACT_COPY_W: usize = 16;

/// §7.2.1 arm gate: "and `α_ngram > 0.85`" — the n-gram source's
/// acceptance EMA (§7.4 "α is an EMA per (draft source, …)") must
/// exceed this before `tree_build` emits the long-span chain. The
/// comparison is strict (`>`, the plan's own inequality).
pub const EXACT_COPY_ALPHA_GATE: f32 = 0.85;

/// The §7.4 per-draft-source acceptance EMA (α) — "an EMA per (draft
/// source, position, grammar-span vs. free-text)" (§7.4). Each draft
/// source keeps its own instance: the n-gram source's gates the
/// §7.2.1 exact-copy trigger, the MTP source's feeds the §7.4 pick's
/// `d_mtp` credit. Seeded at the neutral 0.5 prior and updated with
/// weight 0.3 (the same weight the §7.4 `m_est` EMA uses) from each
/// verify iteration's observed acceptance rate `accepted / offered`,
/// where `offered` is the source's draft nodes the walk decided over
/// (capped by the walk's acceptance budget — a budget-truncated walk
/// that accepted everything it was allowed is a fully accepted
/// observation). An iteration that offered the source no draft nodes
/// observes nothing: no source evidence either way, and the EMA keeps
/// its value.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceAlpha {
    value: f32,
}

impl SourceAlpha {
    /// The neutral prior: an unmeasured source drafts at the prior
    /// (the same convention the n-gram source's first tree uses).
    #[must_use]
    pub const fn new() -> Self {
        Self { value: 0.5 }
    }

    /// The current EMA value (§7.4 α for the owning source).
    #[must_use]
    pub const fn value(&self) -> f32 {
        self.value
    }

    /// Whether the §7.2.1 arm gate holds (`α_ngram > 0.85`) for the
    /// instance that gates the exact-copy trigger.
    #[must_use]
    pub const fn over_gate(&self) -> bool {
        self.value > EXACT_COPY_ALPHA_GATE
    }

    /// Fold one verify iteration's outcome into the EMA. `offered == 0`
    /// (a childless root, a §7.2 miss) observes nothing.
    pub fn observe(&mut self, accepted: usize, offered: usize) {
        if offered == 0 {
            return;
        }
        let accepted = u32::try_from(accepted).unwrap_or(u32::MAX) as f32;
        let offered = u32::try_from(offered).unwrap_or(u32::MAX) as f32;
        let rate = accepted / offered;
        self.value = 0.7 * self.value + 0.3 * rate;
    }
}

impl Default for SourceAlpha {
    fn default() -> Self {
        Self::new()
    }
}

/// §7.3 `tree_build`'s second topology — the Linear Exact-Copy Chain:
/// "Triggered exclusively on high-confidence 4-gram Tier 1 file
/// matches; linear causal mask, zero branching overhead" (§7.2.1: "a
/// linear 16-token chain (no tree branching, `d_mtp = 0`)"). `copy`
/// holds the §7.2 index's verbatim continuations of the unique 4-gram
/// match (the daemon passes `cpu_ref::exact_copy_cpu`'s output); the
/// builder lays them out as a single root-to-leaf path under the
/// `min(EXACT_COPY_W, w_cap)` window — the §3.1 governor's thermal
/// de-rate binds the exact-copy window the same way it binds the tree
/// window — and steps `step(token, dfa_state)` per drafted token, the
/// §7.3 build-time grammar prune: a token the DFA cannot step never
/// enters the chain (a linear chain cannot skip a node, so the chain
/// truncates at the first invalid token and every node keeps a DFA
/// state the §7.5 walk's masks key on). `None` when nothing is
/// draftable (empty copy, every token pruned, or a window too small to
/// draft into) — the caller falls through to the hybrid-tree path.
pub fn exact_copy_chain(
    root_token: u32,
    root_dfa_state: u32,
    copy: &[u32],
    w_cap: usize,
    step: &mut impl FnMut(u32, u32) -> Option<u32>,
) -> Option<DraftTree> {
    let chain_max = copy
        .len()
        .min(EXACT_COPY_W - 1)
        .min(w_cap.saturating_sub(1));
    let mut nodes = Vec::with_capacity(chain_max + 1);
    nodes.push(DraftNode {
        parent: None,
        depth: 0,
        token: root_token,
        dfa_state: root_dfa_state,
        source: None,
    });
    let mut dfa_state = root_dfa_state;
    for &token in copy.iter().take(chain_max) {
        let Some(next) = step(token, dfa_state) else {
            break;
        };
        dfa_state = next;
        nodes.push(DraftNode {
            parent: Some(nodes.len() - 1),
            depth: u8::try_from(nodes.len()).unwrap_or(u8::MAX),
            token,
            dfa_state,
            // The §7.2.1 chain drafts from the same index the
            // standard mode queries — source 1, exact-copy mode.
            source: Some(NodeSource::Ngram),
        });
    }
    if nodes.len() <= 1 {
        return None;
    }
    Some(DraftTree { nodes })
}

/// The §7.3 node's draft source tag ("Nodes carry parent index,
/// depth, source tag, and DFA state id"): which §7.2 draft source
/// proposed the node. The root carries no tag — it is the last
/// committed token, not a draft ([`DraftNode::source`] is `None`
/// there), so per-source acceptance attribution never counts it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeSource {
    /// §7.2 source 1: the GPU n-gram & exact-copy index — the
    /// standard-mode continuations and the §7.2.1 verbatim chain (the
    /// plan treats `ExactCopy` as a mode of the same source).
    Ngram,
    /// §7.2 source 2: the native MTP chain's sequential passes.
    Mtp,
    /// §7.2 source 3 ("Grammar-forced tokens. When the DFA has exactly
    /// one legal continuation …, tokens are _forced_ — `W` grows for
    /// free and acceptance is 1.0"): the builder's forced continuations
    /// — each node's DFA state leaves exactly one legal token, so the
    /// §7.5 walk accepts it with probability 1 and no sampler runs.
    Forced,
}

impl NodeSource {
    /// Stable name for stats surfaces and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ngram => "ngram",
            Self::Mtp => "mtp",
            Self::Forced => "forced",
        }
    }
}

/// One §7.3 draft-tree node: parent index (`None` for the root — the
/// last committed token), depth, the drafted token, and the grammar
/// state the node's path leaves the session DFA in (the daemon's
/// builder resolves it; the walk's masks are keyed by node index).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftNode {
    /// Parent node index; `None` for the root.
    pub parent: Option<usize>,
    /// Depth below the root (root = 0).
    pub depth: u8,
    /// The drafted token id.
    pub token: u32,
    /// DFA state after this node's token (§7.3 "DFA state id").
    pub dfa_state: u32,
    /// The §7.2 draft source that proposed this node; `None` for the
    /// root (the committed seed — not a draft).
    pub source: Option<NodeSource>,
}

/// The §7.3 draft tree: root = last committed token, draft hypotheses
/// as nodes. Siblings are deduplicated ("shared-prefix dedupe") and the
/// node count is capped at [`TREE_W_MAX`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftTree {
    nodes: Vec<DraftNode>,
}

impl DraftTree {
    /// A tree whose root is the last committed token (§7.3 "root = last
    /// committed token"). `dfa_state` is the session DFA state the
    /// root's path leaves; the root's decision mask keys on it.
    #[must_use]
    pub fn root(token: u32, dfa_state: u32) -> Self {
        Self {
            nodes: vec![DraftNode {
                parent: None,
                depth: 0,
                token,
                dfa_state,
                source: None,
            }],
        }
    }

    /// Add `token` as a child of `parent` (§7.3 node insert) tagged
    /// with the drafting source. Returns the new node index, or `None`
    /// when the tree is at the [`TREE_W_MAX`] node cap, `parent` is
    /// out of range, or a sibling already proposes the same token
    /// (shared-prefix dedupe — [`DraftTree::child_with_token`] finds
    /// the existing node a merged chain continues under).
    pub fn add_child(
        &mut self,
        parent: usize,
        token: u32,
        dfa_state: u32,
        source: NodeSource,
    ) -> Option<usize> {
        if self.nodes.len() >= TREE_W_MAX {
            return None;
        }
        let p = self.nodes.get(parent)?;
        if self.nodes[parent..]
            .iter()
            .any(|n| n.parent == Some(parent) && n.token == token)
        {
            return None;
        }
        let node = DraftNode {
            parent: Some(parent),
            depth: p.depth + 1,
            token,
            dfa_state,
            source: Some(source),
        };
        let idx = self.nodes.len();
        self.nodes.push(node);
        Some(idx)
    }

    /// The child of `parent` proposing `token`, if any — the node a
    /// §7.3 shared-prefix dedupe merges a draft chain into.
    #[must_use]
    pub fn child_with_token(&self, parent: usize, token: u32) -> Option<usize> {
        self.nodes
            .iter()
            .enumerate()
            .find(|(_, n)| n.parent == Some(parent) && n.token == token)
            .map(|(idx, _)| idx)
    }

    /// Attach a linear draft chain (the §7.2 source-2 MTP chain's
    /// sequential passes: draft `i`'s hidden is pass `i−1`'s, so the
    /// branch is a path) under `start`, tagged `source`. §7.3
    /// "shared-prefix dedupe": a draft whose token an existing child
    /// of the current tail already proposes merges into that node (no
    /// duplicate node — the branches join at the shared prefix) and
    /// the chain continues beneath it. `admit` is the caller's
    /// build-time admission policy for new nodes (the §7.4 cost-aware
    /// prune and any further pruning; `(window_width, parent_path)` —
    /// a rejected candidate truncates the chain there: a linear chain
    /// cannot skip a node). Returns the number of nodes added (merged
    /// steps add none); the [`TREE_W_MAX`] cap stops it.
    pub fn attach_chain(
        &mut self,
        start: usize,
        drafts: &[(u32, u32)],
        source: NodeSource,
        admit: &mut impl FnMut(&[u32], usize) -> bool,
    ) -> usize {
        let mut cur = start;
        let mut added = 0usize;
        for &(token, dfa_state) in drafts {
            if let Some(existing) = self.child_with_token(cur, token) {
                cur = existing;
                continue;
            }
            let parent_path = self.path_tokens(cur);
            if !admit(&parent_path, self.len()) {
                break;
            }
            match self.add_child(cur, token, dfa_state, source) {
                Some(idx) => {
                    cur = idx;
                    added += 1;
                }
                None => break,
            }
        }
        added
    }

    /// Node count (root included).
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// A tree always carries the root, so this is `false` — present for
    /// the `len`/`is_empty` convention.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Node `idx`, or `None` out of range.
    #[must_use]
    pub fn node(&self, idx: usize) -> Option<&DraftNode> {
        self.nodes.get(idx)
    }

    /// The root (the last committed token the tree hangs under).
    ///
    /// # Panics
    /// Never — every tree is built with its root.
    #[must_use]
    pub fn root_node(&self) -> &DraftNode {
        &self.nodes[0]
    }

    /// Child indices of `parent`, in insertion order (the walk scans
    /// this order; siblings are deduplicated at insert time).
    #[must_use]
    pub fn children(&self, parent: usize) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(idx, n)| (n.parent == Some(parent)).then_some(idx))
            .collect()
    }

    /// The token chain from the root to `idx` inclusive — the path a
    /// per-node draft query is keyed on (§7.2 last-3/last-2 of the
    /// node's path).
    ///
    /// # Panics
    /// Panics when `idx` is out of range (caller contract, like slice
    /// indexing).
    #[must_use]
    pub fn path_tokens(&self, idx: usize) -> Vec<u32> {
        let mut path = Vec::new();
        let mut cur = idx;
        loop {
            let node = &self.nodes[cur];
            path.push(node.token);
            match node.parent {
                Some(p) => cur = p,
                None => break,
            }
        }
        path.reverse();
        path
    }
}

/// One §7.5 walk decision at the current node. `Commit` closes the walk
/// with the masked argmax as the correction (either no drafted child
/// matched, or the acceptance cap is spent); `Descend` accepts the
/// matching child — the caller forwards it and calls
/// [`TreeVerifier::descend`]; `DeadEnd` means the node's grammar mask
/// allows no token at all (§9 dead end).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Commit the masked argmax as the burst's correction token.
    Commit(u32),
    /// Accept the drafted child `node` (its token is `token`); the
    /// caller forwards it through the real forward.
    Descend { node: usize, token: u32 },
    /// The current node's mask allows no token (§9 grammar dead end).
    DeadEnd,
}

/// What one verify walk decided (§7.5 acceptance + §2.2 burst): the
/// accepted draft path plus the correcting argmax.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeVerifyOutput {
    /// Committed tokens in order: the accepted draft path, then the
    /// correction. The correction is *not* forwarded by the walk — it
    /// seeds the next iteration (the daemon commits it there).
    pub committed: Vec<u32>,
    /// Accepted draft tokens (§2.2 `accepted_depth`).
    pub accepted_depth: u8,
    /// The model's argmax at the rejection point — the token that
    /// closes the burst.
    pub correction: u32,
    /// Draft nodes not on the accepted path (rejected siblings and
    /// their subtrees; they never ran through the forward).
    pub rejected: usize,
    /// The accepted path's node indices (in accept order) — the key
    /// the §7.4 per-source α attribution and the cost-aware pruning's
    /// acceptance history read the tree with.
    pub accepted_nodes: Vec<usize>,
}

/// The §7.5 temperature-0 walk over one [`DraftTree`]. The caller owns
/// the forward: it feeds [`TreeVerifier::decide`] the current node's
/// logits and forwards every accepted child ([`Decision::Descend`])
/// through the real model before the next decide. The walk visits at
/// most one root-to-leaf path — the argmax is a single token, so at
/// most one child per node can match; rejected branches never touch
/// the state.
#[derive(Debug)]
pub struct TreeVerifier<'t> {
    tree: &'t DraftTree,
    /// Per-node grammar mask rows (§9 `sample_mask` semantics, keyed by
    /// node index). A missing row means unconstrained; an *empty* row
    /// (present, zero words) or a row of all-zero words means the §9
    /// dead end.
    masks: &'t [Option<Vec<u64>>],
    cur: usize,
    max_accepted: usize,
    accepted: Vec<u32>,
    accepted_nodes: Vec<usize>,
    correction: Option<u32>,
}

impl<'t> TreeVerifier<'t> {
    /// Walk `tree` with per-node `masks`, accepting at most
    /// `max_accepted` drafts (the §2.2 burst-budget cap: accepted path
    /// + correction must fit the 8-token slot).
    #[must_use]
    pub fn new(tree: &'t DraftTree, masks: &'t [Option<Vec<u64>>], max_accepted: usize) -> Self {
        Self {
            tree,
            masks,
            cur: 0,
            max_accepted,
            accepted: Vec::new(),
            accepted_nodes: Vec::new(),
            correction: None,
        }
    }

    /// §7.5 "argmax comparison along the tree path" at the current
    /// node: the model's masked argmax either matches a drafted child
    /// (accept it) or becomes the correction. After a `Commit` or
    /// `DeadEnd` the walk is over; [`TreeVerifier::finish`] produces
    /// the output.
    pub fn decide(&mut self, logits: &[f32]) -> Decision {
        let mask = self.masks.get(self.cur).and_then(|m| m.as_deref());
        let Some(pick) = masked_argmax(logits, mask) else {
            return Decision::DeadEnd;
        };
        if self.accepted.len() >= self.max_accepted {
            self.correction = Some(pick);
            return Decision::Commit(pick);
        }
        for child in self.tree.children(self.cur) {
            let Some(node) = self.tree.node(child) else {
                continue;
            };
            if node.token == pick {
                return Decision::Descend {
                    node: child,
                    token: pick,
                };
            }
        }
        self.correction = Some(pick);
        Decision::Commit(pick)
    }

    /// Confirm the accepted child was forwarded: the walk advances to
    /// `node` and records its token on the accepted path.
    ///
    /// # Panics
    /// Panics when `node` is not a child of the current node (caller
    /// contract: only nodes a `Decision::Descend` offered).
    pub fn descend(&mut self, node: usize) {
        let n = self
            .tree
            .node(node)
            .unwrap_or_else(|| panic!("descend: node {node} out of range"));
        assert_eq!(
            n.parent,
            Some(self.cur),
            "descend: node {node} is not a child of the current node"
        );
        self.accepted.push(n.token);
        self.accepted_nodes.push(node);
        self.cur = node;
    }

    /// The accepted draft tokens so far. The [`Decision::DeadEnd`] terminal (§9
    /// grammar exhaustion mid-walk) has no correction to commit — the
    /// caller reports the accepted prefix as the final burst and ends
    /// the round; [`TreeVerifier::finish`] stays reserved for the
    /// `Commit` terminal.
    #[must_use]
    pub fn accepted(&self) -> &[u32] {
        &self.accepted
    }

    /// The accepted path's node indices so far (see
    /// [`TreeVerifier::descend`]).
    #[must_use]
    pub fn accepted_nodes(&self) -> &[usize] {
        &self.accepted_nodes
    }

    /// The walk's output: accepted path + correction (the §2.2 burst),
    /// the acceptance depth for the slot's `accepted_depth`, and the
    /// reject count.
    ///
    /// # Panics
    /// Panics when the walk never decided a terminal ([`Decision::Commit`])
    /// or decided [`Decision::DeadEnd`] instead — every walk ends in
    /// exactly one terminal, and only `Commit` closes a burst with a
    /// correction.
    #[must_use]
    pub fn finish(self) -> TreeVerifyOutput {
        let correction = self
            .correction
            .unwrap_or_else(|| panic!("finish: the walk never decided a Commit terminal"));
        let rejected = self.tree.len() - 1 - self.accepted.len();
        let mut committed = self.accepted.clone();
        committed.push(correction);
        TreeVerifyOutput {
            committed,
            accepted_depth: u8::try_from(self.accepted.len()).unwrap_or(u8::MAX),
            correction,
            rejected,
            accepted_nodes: self.accepted_nodes,
        }
    }
}

/// §9 `sample_mask` host semantics: logits with grammar-disallowed
/// tokens dropped (the bitmask AND), then the first strict maximum
/// (the same tie-break the row-2 gate reference and the daemon's
/// sampler use). `None` mask = unconstrained full-vocab argmax; a mask
/// with no allowed token (empty row, all-zero words, or words only past
/// the logits) yields `None` — the §9 dead end.
#[must_use]
pub fn masked_argmax(logits: &[f32], mask: Option<&[u64]>) -> Option<u32> {
    let mut best: Option<(usize, f32)> = None;
    match mask {
        None => {
            for (i, &v) in logits.iter().enumerate() {
                if best.is_none_or(|(_, b)| v > b) {
                    best = Some((i, v));
                }
            }
        }
        Some(row) => {
            for (wi, &word) in row.iter().enumerate() {
                let mut w = word;
                while w != 0 {
                    let idx = wi * 64 + w.trailing_zeros() as usize;
                    w &= w - 1;
                    let Some(&v) = logits.get(idx) else {
                        continue;
                    };
                    if best.is_none_or(|(_, b)| v > b) {
                        best = Some((idx, v));
                    }
                }
            }
        }
    }
    best.map(|(i, _)| u32::try_from(i).unwrap_or(u32::MAX))
}
