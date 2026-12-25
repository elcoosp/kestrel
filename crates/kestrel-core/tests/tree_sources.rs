//! §7.3 draft-tree node identity tests (`docs/ARCHITECTURE.md` §12
//! Days 17–20): "Nodes carry parent index, depth, **source tag**, and
//! DFA state id" — the draft-source tags land with the MTP slice (the
//! tree.rs doc reserves them for it), and §7.3 `tree_build` "Merges
//! n-gram branch + MTP branch + forced tokens (**shared-prefix
//! dedupe**; root = last committed token)" — the MTP chain merges
//! into any existing path that shares its prefix instead of
//! duplicating nodes.

use kestrel_core::{DraftTree, NodeSource};

/// Nodes carry the plan's source tag; the root (the last committed
/// token — not a draft) carries none.
#[test]
fn nodes_carry_their_source_tag() {
    let mut tree = DraftTree::root(7, 0);
    assert_eq!(
        tree.root_node().source,
        None,
        "the root is the committed seed, not a draft"
    );
    let ngram = tree
        .add_child(0, 11, 1, NodeSource::Ngram)
        .expect("ngram child");
    assert_eq!(
        tree.node(ngram).expect("node").source,
        Some(NodeSource::Ngram)
    );
    let mtp = tree
        .add_child(0, 12, 2, NodeSource::Mtp)
        .expect("mtp child");
    assert_eq!(tree.node(mtp).expect("node").source, Some(NodeSource::Mtp));
    assert_eq!(NodeSource::Mtp.as_str(), "mtp");
    assert_eq!(NodeSource::Ngram.as_str(), "ngram");
}

/// §7.3 shared-prefix dedupe: the MTP chain reuses an existing node
/// that already proposes the same token under the same parent, and
/// continues under it — the branches merge at the shared prefix.
#[test]
fn attach_chain_merges_into_a_shared_prefix() {
    let mut tree = DraftTree::root(7, 0);
    // The n-gram branch already proposes 11 under the root.
    let ngram = tree.add_child(0, 11, 1, NodeSource::Ngram).expect("child");
    // The MTP chain drafts 11 → 13 → 14: 11 merges into the existing
    // node, 13/14 hang under it tagged Mtp. One node added per new
    // token; the merge itself adds none.
    let added = tree.attach_chain(
        0,
        &[(11, 1), (13, 2), (14, 3)],
        NodeSource::Mtp,
        &mut |_, _| true,
    );
    assert_eq!(added, 2, "11 merged, 13 and 14 are new");
    let merged_children = tree.children(ngram);
    assert_eq!(merged_children.len(), 1, "13 hangs under the merged node");
    let n13 = tree.node(merged_children[0]).expect("node 13");
    assert_eq!(n13.token, 13);
    assert_eq!(n13.source, Some(NodeSource::Mtp));
    assert_eq!(n13.dfa_state, 2);
    let n14 = tree
        .node(tree.children(merged_children[0])[0])
        .expect("node 14");
    assert_eq!(n14.token, 14);
    assert_eq!(n14.dfa_state, 3);
}

/// A chain with no existing prefix attaches as a linear path off the
/// start node (draft `i`'s hidden is pass `i−1`'s — the branch hangs
/// off the root one link at a time), and an empty chain adds nothing.
#[test]
fn attach_chain_builds_the_branch() {
    let mut tree = DraftTree::root(7, 0);
    assert_eq!(
        tree.attach_chain(0, &[], NodeSource::Mtp, &mut |_, _| true),
        0,
        "nothing to attach"
    );
    let added = tree.attach_chain(0, &[(20, 0), (21, 0)], NodeSource::Mtp, &mut |_, _| true);
    assert_eq!(added, 2);
    let kids = tree.children(0);
    assert_eq!(kids.len(), 1, "the chain's first link hangs off the root");
    let n20 = tree.node(kids[0]).expect("node 20");
    assert_eq!(n20.token, 20);
    assert_eq!(n20.source, Some(NodeSource::Mtp));
    let kids21 = tree.children(kids[0]);
    assert_eq!(kids21.len(), 1, "the chain continues linearly");
    let n21 = tree.node(kids21[0]).expect("node 21");
    assert_eq!(n21.token, 21);
    assert_eq!(n21.depth, 2);
}

/// The window cap binds the chain: [`TREE_W_MAX`] nodes total — the
/// attach stops at the cap instead of overflowing the §7.3 window.
#[test]
fn attach_chain_respects_the_window_cap() {
    let mut tree = DraftTree::root(7, 0);
    // Fill to the cap minus one, then attach a longer chain than fits.
    let mut last = 0usize;
    for t in 100..106u32 {
        last = tree.add_child(last, t, 0, NodeSource::Ngram).expect("fill");
    }
    let before = tree.len();
    let added = tree.attach_chain(
        0,
        &[(1, 0), (2, 0), (3, 0)],
        NodeSource::Mtp,
        &mut |_, _| true,
    );
    assert_eq!(added, 1, "only the free slot was filled");
    assert_eq!(tree.len(), before + added);
    assert!(tree.len() <= kestrel_core::TREE_W_MAX);
}

/// §7.2 source 3 (`docs/ARCHITECTURE.md` §7.2 "Grammar-forced tokens.
/// When the DFA has exactly one legal continuation …, tokens are
/// _forced_ — `W` grows for free and acceptance is 1.0"): forced
/// continuations are their own draft source — the builder tags them
/// [`NodeSource::Forced`], the §7.3 shared-prefix dedupe still merges
/// them into any existing branch, and the tag names the source in the
/// stats surfaces like the other two.
#[test]
fn forced_nodes_carry_the_forced_source_tag() {
    let mut tree = DraftTree::root(7, 0);
    let forced = tree
        .add_child(0, 10, 3, NodeSource::Forced)
        .expect("forced child");
    assert_eq!(
        tree.node(forced).expect("node").source,
        Some(NodeSource::Forced)
    );
    assert_eq!(NodeSource::Forced.as_str(), "forced");
    assert!(
        tree.add_child(0, 10, 3, NodeSource::Forced).is_none(),
        "the §7.3 shared-prefix dedupe merges forced nodes like drafts"
    );
}
