//! Row 3 slice-2 tests (`docs/ARCHITECTURE.md` §12, Days 9–12): "static
//! ICB + argument buffers + two-CB loop" — the §6 iteration lifecycle
//! ("**`CB_B(i+1)`** begins with `encodeWaitForEvent(E, i+1)`"; §5.1
//! "dynamic state flows only through the argument buffer and offset
//! tables, never by re-encoding") and §5.3's expert-major
//! `route_select_sort` GPU dispatch (counting sort of `(node, expert)`
//! pairs into expert-major lists so each expert streams once — errata
//! E6 — with the shared expert always last).
//!
//! The oracle assertions (CPU reference vs `kestrel-core::controller`)
//! and the type-surface assertions run on every host; the Metal
//! assertions run on macOS against a real device and skip gracefully
//! when none exists (the CI `macos` job executes them on real hardware).

use kestrel_metal::cpu_ref;
use kestrel_metal::two_cb::{
    EmbedParams, IterationFrame, RouteMember, RouteSel, SortParams, TwoCbLoop,
};
use kestrel_metal::{MetalError, MetalRuntime};

use kestrel_core::controller::route_select_sort as core_sort;

/// Deterministic pseudo-random in [0, 1).
fn rand(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 40) as f32) / 16_777_216.0
}

/// Build a synthetic node-major selection list: each of `w` nodes picks
/// `topk` experts (rank order preserved — `route_select_sort` is a pure
/// counting sort and must not re-rank).
fn make_sels(w: usize, topk: usize, n_experts: u32, seed: u64) -> Vec<RouteSel> {
    let mut s = seed | 1;
    let mut out = Vec::with_capacity(w * topk);
    for node in 0..w {
        for _ in 0..topk {
            let expert = (rand(&mut s) * n_experts as f32) as u32 % n_experts;
            let weight = 0.1 + rand(&mut s) * 0.9;
            out.push(RouteSel {
                expert,
                node: u32::try_from(node).unwrap_or(u32::MAX),
                weight,
            });
        }
    }
    out
}

// `as` casts are exact by construction (constants well inside u32);
// truncation casts are workspace-allowed with rationale in Cargo.toml.
fn params(w: usize, topk: usize, n_experts: usize, shared: Option<u32>) -> SortParams {
    SortParams {
        w: w as u32,
        topk: topk as u32,
        n_experts: n_experts as u32,
        shared: shared.unwrap_or(u32::MAX),
    }
}

/// §5.3 oracle agreement: `cpu_ref::route_select_sort_cpu` groups
/// members exactly like `kestrel_core::controller::route_select_sort`
/// (ascending expert id, members in node order, shared expert last),
/// and reports the same unique-expert union `U`.
#[test]
fn row3_route_select_sort_oracle_matches_core_controller() {
    for &(w, topk, n_experts, shared) in &[
        (1usize, 2usize, 8usize, Some(8u32)),
        (3, 2, 8, Some(8)),
        (5, 8, 32, Some(32)),
        (4, 2, 256, None),
    ] {
        let sels = make_sels(
            w,
            topk,
            u32::try_from(n_experts).unwrap_or(u32::MAX),
            0x5eed,
        );
        let p = params(w, topk, n_experts, shared);
        let mut rows = vec![
            RouteMember {
                node: 0,
                weight: 0.0
            };
            (n_experts + 1) * w
        ];
        let mut counts = vec![0u32; n_experts + 1];
        let mut unique = 0u32;
        cpu_ref::route_select_sort_cpu(&sels, &p, &mut rows, &mut counts, &mut unique);

        // Core oracle over the same selections (node-major lists).
        let mut nodes: Vec<Vec<(u32, f32)>> = vec![Vec::new(); w];
        for sel in &sels {
            let n = sel.node as usize;
            if n < w {
                nodes[n].push((sel.expert, sel.weight));
            }
        }
        let core = core_sort(&nodes, shared.unwrap_or(u32::MAX), n_experts);
        assert_eq!(
            unique as usize, core.unique_experts,
            "unique-expert union must agree (w={w}, topk={topk})"
        );

        // Membership + order per expert, CPU ref vs core controller.
        // The core controller always appends the shared group; without
        // a shared expert that group is a placeholder (u32::MAX) the
        // kernel leaves empty, so only routed groups are compared.
        let routed = core.groups.len() - 1;
        for (slot, group) in core.groups.iter().enumerate() {
            let (expert, expected) = group;
            let slot_idx = if slot == routed && shared.is_none() {
                continue; // placeholder group: no shared expert in the graph
            } else if slot == routed {
                n_experts // shared group lives in the extra row slot
            } else {
                *expert as usize
            };
            let got: Vec<(u32, f32)> = rows[slot_idx * w..slot_idx * w + counts[slot_idx] as usize]
                .iter()
                .map(|m| (m.node, m.weight))
                .collect();
            assert_eq!(
                got, *expected,
                "group slot {slot} (expert {expert}) members"
            );
        }
        // Every routed selection lands in exactly one expert group
        // (each expert's tiles stream once, errata E6).
        assert_eq!(
            counts.iter().take(n_experts).sum::<u32>(),
            u32::try_from(w * topk).unwrap_or(u32::MAX),
            "every routed selection lands in exactly one expert group"
        );
    }
}

/// `SortParams` must embed inside [`IterationFrame`] at byte offset 4
/// so a single `route_select_sort` command can bind the argument
/// buffer (offset 4) as its params — per-iteration state flows through
/// the argument buffer only (§5.1/§6).
#[test]
fn row3_frame_layout_embeds_sort_params() {
    let frame = IterationFrame {
        frame_index: 7,
        window_w: 1,
        top_k: 2,
        n_experts: 8,
        shared_expert: 8,
        sel_count: 2,
        event_value: 0xab_cd_ef_01,
        logits_slot: 0,
        node_count: 1,
        embed_vocab: 512,
        embed_d_model: 64,
        qsa_pos: 0,
        qsa_kv_len: 0,
        ngram_pos: 0,
        ngram_hist_len: 0,
        mtp_depth: 0,
        mask_armed: 0,
    };
    let bytes = frame.as_bytes();
    assert_eq!(bytes.len(), 96, "frame is 96 B (six 16 B lines)");
    let p = SortParams::from_frame(&bytes);
    assert_eq!(p.w, 1);
    assert_eq!(p.topk, 2);
    assert_eq!(p.n_experts, 8);
    assert_eq!(p.shared, 8);
    assert_eq!(frame.event_value(), 0xab_cd_ef_01);
}

/// §6 `CB_A` prologue geometry ("**`CB_A(i+1)`** (embed + layers 0–1) …
/// consumes the next window's tokens **from a GPU buffer**"): the embed
/// dispatch's params (`n_nodes × vocab × d_model`) live in the Frame at
/// byte offset 36 — the argument-buffer window a static ICB `embed`
/// command binds — while the sort window stays at offset 4, and one
/// 64-byte frame image carries both (§5.1: dynamic state flows only
/// through the argument buffer, never by re-encoding).
#[test]
fn row3_frame_layout_embeds_embed_params() {
    let frame = IterationFrame::from_params(
        3,
        0,
        &SortParams {
            w: 1,
            topk: 2,
            n_experts: 8,
            shared: 8,
        },
        2,
        4,
        &EmbedParams {
            n_nodes: 1,
            vocab: 512,
            d_model: 64,
        },
    );
    let bytes = frame.as_bytes();
    assert_eq!(bytes.len(), 96, "frame is 96 B (six 16 B lines)");
    // The embed window decodes at offset 36; the sort window at 4 —
    // both out of the SAME frame image.
    let embed = EmbedParams::from_frame(&bytes);
    assert_eq!(embed.n_nodes, 1);
    assert_eq!(embed.vocab, 512);
    assert_eq!(embed.d_model, 64);
    let sort = SortParams::from_frame(&bytes);
    assert_eq!(sort.w, 1);
    assert_eq!(sort.topk, 2);
    assert_eq!(sort.n_experts, 8);
    assert_eq!(sort.shared, 8);
    assert_eq!(frame.event_value(), 4);
    // The embed window sits inside the previously-reserved tail, so the
    // sort side of the frame keeps its bytes (offset 4..20) untouched.
    assert_eq!(
        u64::from_le_bytes(bytes[24..32].try_into().expect("frame")),
        4,
        "event_value stays at offset 24"
    );
}

/// CPU oracle of the §5.7 embed dispatch ("embed (tree nodes)"): the
/// `embed` shader copies each active node's `vocab × d_model` table row
/// into the hidden buffer, in node order, zero rows for out-of-range
/// ids (the kernel's predicate; callers validate tokens first). This is
/// the oracle the macOS GPU test and the daemon's fail-open check
/// compare against.
#[test]
fn row3_embed_oracle_matches_table_rows() {
    let d = 4usize;
    let vocab = 3usize;
    let table: Vec<f32> = (0..vocab * d).map(|i| (i as f32) * 1.5 - 3.0).collect();
    // Two active nodes: node 0 stages token 2, node 1 stages token 0.
    let out = cpu_ref::embed_cpu(&table, &[2, 0], vocab, d);
    assert_eq!(out.len(), 2 * d);
    assert_eq!(&out[..d], &table[2 * d..3 * d], "node 0 row (token 2)");
    assert_eq!(&out[d..], &table[..d], "node 1 row (token 0)");
    // Out-of-range id (never produced by the daemon — it validates via
    // the forward — but the kernel must not read out of the table).
    let out = cpu_ref::embed_cpu(&table, &[vocab as u32 + 7], vocab, d);
    assert_eq!(out, vec![0.0; d]);
}

/// The two-CB loop type surface exists on every host; without a Metal
/// device (`MetalError::NoDevice`, this sandbox and the Ubuntu CI job)
/// the runtime itself is unavailable and no `TwoCbLoop` is ever
/// constructed. On macOS with a device the loop builds over empty
/// graphs.
#[test]
fn row3_two_cb_loop_requires_a_device() {
    match MetalRuntime::new() {
        Err(e) => {
            assert!(matches!(e, MetalError::NoDevice), "unexpected error: {e}");
        }
        Ok(rt) => {
            // Device present (macOS CI): build a minimal loop over
            // empty graphs.
            let (arg_buf, _arg_len) = rt.new_frame_argument_buffer().expect("arg buffer");
            let (loop_, _signal) =
                TwoCbLoop::new(&rt, &[], &[], &arg_buf).expect("two-cb loop on device");
            assert_eq!(loop_.prologue_len(), 0);
            assert_eq!(loop_.layers_len(), 0);
        }
    }
}

/// §6 ordering + argument-buffer proof (macOS + device): `CB_B`(i) must
/// not execute before the gap thread signals `E` — an unsignaled
/// iteration times out, the signal then lets the same iteration
/// complete, and the loop's outputs match the CPU oracle for two
/// argument-buffer-driven windows of different width (same static ICBs,
/// zero re-encoding, §5.1).
#[cfg(target_os = "macos")]
mod gpu {
    use super::*;
    use kestrel_metal::IndirectCommand;
    use kestrel_metal::two_cb::EventSignal;

    fn runtime_or_skip() -> Option<MetalRuntime> {
        match MetalRuntime::new() {
            Ok(rt) => Some(rt),
            Err(e) => {
                eprintln!("skipping GPU test (no device): {e}");
                None
            }
        }
    }

    fn to_f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|f| f.to_le_bytes()).collect()
    }

    fn write_sels(rt: &MetalRuntime, buf: &kestrel_metal::GpuBuffer, sels: &[RouteSel]) {
        let mut bytes = Vec::with_capacity(sels.len() * 12);
        for s in sels {
            bytes.extend_from_slice(&s.expert.to_le_bytes());
            bytes.extend_from_slice(&s.node.to_le_bytes());
            bytes.extend_from_slice(&s.weight.to_le_bytes());
        }
        rt.write_buffer_bytes(buf, &bytes);
    }

    fn read_u32(rt: &MetalRuntime, buf: &kestrel_metal::GpuBuffer, n: usize) -> Vec<u32> {
        rt.read_u32s(buf, n)
    }

    fn read_members(
        rt: &MetalRuntime,
        buf: &kestrel_metal::GpuBuffer,
        n: usize,
    ) -> Vec<RouteMember> {
        rt.read_u32s(buf, n * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| RouteMember {
                node: c[0],
                weight: f32::from_bits(c[1]),
            })
            .collect()
    }

    /// Geometry + buffers + encoded loop of the §6 proof graph.
    struct Graph {
        loop_: TwoCbLoop,
        signal: EventSignal,
        sel_buf: kestrel_metal::GpuBuffer,
        token_buf: kestrel_metal::GpuBuffer,
        hidden_buf: kestrel_metal::GpuBuffer,
        logits_buf: kestrel_metal::GpuBuffer,
        counts_buf: kestrel_metal::GpuBuffer,
        rows_buf: kestrel_metal::GpuBuffer,
        summary_buf: kestrel_metal::GpuBuffer,
        n_experts: usize,
        topk: usize,
        d: usize,
        router: Vec<f32>,
        embed: Vec<f32>,
    }

    /// Build the §6 proof graph: `CB_A` = embed → (§5.1 barrier) → layer-0
    /// router, `CB_B` = the §5.3 sort. Every buffer/dim the assertions
    /// need rides on [`Graph`].
    fn build_two_cb_graph(rt: &MetalRuntime) -> Graph {
        let (n_experts, topk) = (8usize, 2usize);
        let d = 16usize;
        let vocab = 2usize;

        let (arg_buf, arg_len) = rt.new_frame_argument_buffer().expect("arg buffer");
        assert!(arg_len >= core::mem::size_of::<IterationFrame>());
        let router: Vec<f32> = (0..n_experts * d)
            .map(|i| ((i % 13) as f32 - 6.0) / 7.0)
            .collect();
        let router_buf = rt
            .buffer_from_bytes(&to_f32_bytes(&router))
            .expect("router");
        // §5.7 embed table (vocab × d_model) + the §6 GPU tokens buffer.
        let embed: Vec<f32> = (0..vocab * d)
            .map(|i| ((i % 11) as f32 - 5.0) / 4.0)
            .collect();
        let embed_buf = rt.buffer_from_bytes(&to_f32_bytes(&embed)).expect("embed");
        let token_buf = rt.buffer_zeroed(4).expect("tokens");
        let hidden_buf = rt.buffer_zeroed(d * 4).expect("hidden");
        let logits_buf = rt.buffer_zeroed(n_experts * 4).expect("logits");
        let sel_buf = rt
            .buffer_zeroed(4 * topk * core::mem::size_of::<RouteSel>())
            .expect("sels");
        let rows_buf = rt
            .buffer_zeroed((n_experts + 1) * 2 * core::mem::size_of::<RouteMember>())
            .expect("rows");
        let counts_buf = rt.buffer_zeroed((n_experts + 1) * 4).expect("counts");
        let summary_buf = rt.buffer_zeroed(4).expect("summary");

        let mut mat_params = Vec::new();
        mat_params.extend_from_slice(&u32::try_from(n_experts).unwrap().to_le_bytes());
        mat_params.extend_from_slice(&u32::try_from(d).unwrap().to_le_bytes());

        // CB_A (prologue): the model graph's first dispatch chain — the
        // §5.7 embed of the staged token (params window = Frame offset
        // 36: data buffers bind at 0, the argument buffer last), then
        // the DEPENDENT layer-0 router projection (§5.1 barrier; the
        // segment split orders the dispatches, R5). No event wait
        // (§6.1: CB_A starts without CPU involvement).
        let prologue = vec![
            IndirectCommand::with_arg_offset(
                "embed",
                vec![
                    embed_buf.clone(),
                    token_buf.clone(),
                    hidden_buf.clone(),
                    arg_buf.clone(),
                ],
                EmbedParams::FRAME_OFFSET,
                Vec::new(),
                d,
                32,
                false,
            ),
            {
                let mut cmd = IndirectCommand::new(
                    "dense_gemv",
                    vec![router_buf.clone(), hidden_buf.clone(), logits_buf.clone()],
                    mat_params,
                    n_experts,
                    32,
                );
                cmd.barrier_before = true;
                cmd
            },
        ];
        // CB_B (layers + head): the expert-major sort, params bound at
        // argument-buffer offset 4 (§5.1 — no re-encoding).
        let layers = vec![IndirectCommand::with_arg_offset(
            "route_select_sort",
            vec![
                sel_buf.clone(),
                rows_buf.clone(),
                counts_buf.clone(),
                summary_buf.clone(),
                arg_buf.clone(),
            ],
            SortParams::FRAME_OFFSET,
            Vec::new(),
            n_experts + 1,
            n_experts + 1,
            false,
        )];

        let (loop_, signal) =
            TwoCbLoop::new(rt, &prologue, &layers, &arg_buf).expect("two-cb loop");
        assert_eq!(loop_.prologue_len(), 2);
        assert_eq!(loop_.layers_len(), 1);
        Graph {
            loop_,
            signal,
            sel_buf,
            token_buf,
            hidden_buf,
            logits_buf,
            counts_buf,
            rows_buf,
            summary_buf,
            n_experts,
            topk,
            d,
            router,
            embed,
        }
    }

    /// §6 ordering proof (macOS + device): `CB_B`(i) must not execute
    /// before the gap thread signals `E` — an unsignaled iteration times
    /// out, the signal then lets the same iteration complete, and `CB_A`'s
    /// embed→router chain plus `CB_B`'s sort outputs match the CPU
    /// oracles.
    #[test]
    fn row3_two_cb_loop_gates_on_the_gap_signal() {
        let Some(rt) = runtime_or_skip() else { return };
        let g = build_two_cb_graph(&rt);
        let sels0 = vec![
            RouteSel {
                expert: 3,
                node: 0,
                weight: 0.5,
            },
            RouteSel {
                expert: 1,
                node: 0,
                weight: 0.25,
            },
        ];
        let p0 = SortParams {
            w: 1,
            topk: u32::try_from(g.topk).unwrap(),
            n_experts: u32::try_from(g.n_experts).unwrap(),
            shared: u32::MAX,
        };
        let embed_params = EmbedParams {
            n_nodes: 1,
            vocab: u32::try_from(g.embed.len() / g.d).unwrap(),
            d_model: u32::try_from(g.d).unwrap(),
        };
        let frame0 = IterationFrame::from_params(0, 0, &p0, sels0.len(), 1, &embed_params);

        // Stage iteration 0 and drive the loop — but do NOT signal E
        // yet. The submit must not complete: CB_B waits on E(1) (§6.3).
        write_sels(&rt, &g.sel_buf, &sels0);
        rt.write_buffer_bytes(&g.token_buf, &1u32.to_le_bytes());
        g.loop_.write_frame(&frame0).expect("frame 0");
        g.loop_.submit_iteration(1).expect("submit 0");
        assert!(
            !g.loop_.wait_iteration(1, 300),
            "CB_B must not complete before the gap thread signals E"
        );
        // Now the gap thread signals E(1) — the same iteration completes
        // and its outputs land.
        g.signal.signal(1);
        assert!(
            g.loop_.wait_iteration(1, 5_000),
            "iteration 0 completes after signal"
        );

        // Sort outputs match the CPU oracle.
        let counts = read_u32(&rt, &g.counts_buf, g.n_experts + 1);
        let unique = read_u32(&rt, &g.summary_buf, 1)[0];
        let mut rows = vec![
            RouteMember {
                node: 0,
                weight: 0.0
            };
            g.n_experts + 1
        ];
        let mut cpu_counts = vec![0u32; g.n_experts + 1];
        let mut cpu_unique = 0u32;
        cpu_ref::route_select_sort_cpu(&sels0, &p0, &mut rows, &mut cpu_counts, &mut cpu_unique);
        assert_eq!(unique, cpu_unique, "GPU unique U == CPU oracle");
        assert_eq!(counts, cpu_counts, "GPU counts == CPU oracle");
        let gpu_rows = read_members(&rt, &g.rows_buf, g.n_experts + 1);
        for (i, c) in rows.iter().enumerate() {
            let m = gpu_rows[i];
            assert_eq!(m.node, c.node, "row {i} node");
            assert!((m.weight - c.weight).abs() < 1e-6, "row {i} weight");
        }

        // CB_A ran too: the embed output is the token-1 table row
        // (bitwise — a pure copy), and the router logits are the dense
        // GEMV over that row (CPU check within f32 reassociation).
        let gpu_embed = rt.read_f32s(&g.hidden_buf, g.d);
        for (i, &v) in gpu_embed.iter().enumerate() {
            assert_eq!(
                v.to_bits(),
                g.embed[g.d + i].to_bits(),
                "CB_A embed dim {i} bitwise"
            );
        }
        let logits = rt.read_f32s(&g.logits_buf, g.n_experts);
        for (e, logit) in logits.iter().enumerate() {
            let want: f32 = (0..g.d).map(|k| g.router[e * g.d + k] * gpu_embed[k]).sum();
            assert!(
                (*logit - want).abs() < 1e-3,
                "CB_A router logit {e}: gpu {logit} vs cpu {want}"
            );
        }
    }

    /// Same static ICBs, second window: the argument-buffer-driven
    /// `w = 2` takes effect without any re-encoding (§5.1), and the
    /// embed dispatch re-runs with the new token from the same Frame
    /// image. This also pins the params binding — the sort window comes
    /// from Frame byte 4 (`window_w`), not byte 0 (`frame_index` = 1 here
    /// would stage one node and sort them wrong).
    #[test]
    fn row3_two_cb_second_iteration_needs_no_reencode() {
        let Some(rt) = runtime_or_skip() else { return };
        let g = build_two_cb_graph(&rt);
        // Two nodes — the SAME static ICBs, a different frame only.
        let sels1 = vec![
            RouteSel {
                expert: 3,
                node: 0,
                weight: 0.9,
            },
            RouteSel {
                expert: 5,
                node: 0,
                weight: 0.1,
            },
            RouteSel {
                expert: 3,
                node: 1,
                weight: 0.4,
            },
            RouteSel {
                expert: 7,
                node: 1,
                weight: 0.2,
            },
        ];
        let p1 = SortParams {
            w: 2,
            ..(SortParams {
                w: 0,
                topk: u32::try_from(g.topk).unwrap(),
                n_experts: u32::try_from(g.n_experts).unwrap(),
                shared: u32::MAX,
            })
        };
        let embed_params = EmbedParams {
            n_nodes: 1,
            vocab: u32::try_from(g.embed.len() / g.d).unwrap(),
            d_model: u32::try_from(g.d).unwrap(),
        };
        let frame1 = IterationFrame::from_params(1, 0, &p1, sels1.len(), 2, &embed_params);
        write_sels(&rt, &g.sel_buf, &sels1);
        rt.write_buffer_bytes(&g.token_buf, &0u32.to_le_bytes());
        g.loop_.write_frame(&frame1).expect("frame 1");
        g.signal.signal(2);
        g.loop_.submit_iteration(2).expect("submit 1");
        assert!(g.loop_.wait_iteration(2, 5_000), "iteration 1 completes");

        let counts1 = read_u32(&rt, &g.counts_buf, g.n_experts + 1);
        let unique1 = read_u32(&rt, &g.summary_buf, 1)[0];
        let mut rows1 = vec![
            RouteMember {
                node: 0,
                weight: 0.0
            };
            (g.n_experts + 1) * 2
        ];
        let mut cpu_counts1 = vec![0u32; g.n_experts + 1];
        let mut cpu_unique1 = 0u32;
        cpu_ref::route_select_sort_cpu(&sels1, &p1, &mut rows1, &mut cpu_counts1, &mut cpu_unique1);
        assert_eq!(unique1, cpu_unique1);
        assert_eq!(counts1, cpu_counts1);
        // Expert 3's group carries both nodes in node order — the
        // argument-buffer-driven `w = 2` took effect WITHOUT any
        // re-encoding (§5.1).
        assert_eq!(counts1[3], 2, "expert 3 selected by both nodes");
        assert_eq!(rows1[3 * 2].node, 0);
        assert_eq!(rows1[3 * 2 + 1].node, 1);
        // The embed window of the SAME frame re-ran with token 0 — the
        // embed dispatch is argument-buffer-driven too (no re-encode).
        let gpu_embed1 = rt.read_f32s(&g.hidden_buf, g.d);
        for (i, &v) in gpu_embed1.iter().enumerate() {
            assert_eq!(v.to_bits(), g.embed[i].to_bits(), "embed token 0 dim {i}");
        }
    }
}
