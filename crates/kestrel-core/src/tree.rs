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
//! the daemon's builder tags grammar state per node; the draft-source
//! tags land with the MTP/forced-token slices), and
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
            }],
        }
    }

    /// Add `token` as a child of `parent` (§7.3 node insert). Returns
    /// the new node index, or `None` when the tree is at the
    /// [`TREE_W_MAX`] node cap, `parent` is out of range, or a sibling
    /// already proposes the same token (shared-prefix dedupe).
    pub fn add_child(&mut self, parent: usize, token: u32, dfa_state: u32) -> Option<usize> {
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
        };
        let idx = self.nodes.len();
        self.nodes.push(node);
        Some(idx)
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
