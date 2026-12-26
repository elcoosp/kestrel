//! Days 27–28 slice 3 integration pins (`docs/ARCHITECTURE.md` §12 row
//! "27–28": *`gdn_state=f16`*, §8.3: *"Optional `gdn_state=f16` flag:
//! halves state traffic (−0.063 GB, ≈3 %); registers still accumulate
//! f32. Gated on long-context drift evaluation; off by default."*)
//!
//! The flag arms a f16 committed-state store: compute accumulates in
//! f32 (the recurrence is untouched), and the state each iteration
//! commits — and each snapshot captures — round-trips through f16
//! halves. Pins: default off; the committed state is f16-representable
//! when armed; resume from a f16 capture continues bitwise; the f32
//! path is untouched when the flag is off; the §8.5 v3 restore block
//! halves its GDN bytes; the drift the rounding buys is real and
//! measured by the row's drift bench.

use kestrel_core::ModelConfig;
use kestrel_core::forward::{ForwardCapture, ForwardState, ModelWeights, RoutingTraceRecorder};
use kestrel_core::persist::{RestoreCapture, load_snapshot, save_snapshot_v3};
use kestrel_core::{Snapshot, Tier};

fn corpus(n: usize, vocab: usize) -> Vec<u32> {
    let mut out = Vec::with_capacity(n);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    for _ in 0..n {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        out.push(u32::try_from(z % u64::try_from(vocab).unwrap_or(u64::MAX)).unwrap_or(0));
    }
    out
}

fn f16_round_trip(v: f32) -> f32 {
    kestrel_core::f16::f16_to_f32(kestrel_core::f16::f32_to_f16(v))
}

/// §8.3 default: `gdn_state_f16` is off, survives the serde + §4.1
/// section round trips, and the config-compat hash is sensitive to it
/// (the state representation changes what a snapshot means).
#[test]
fn f16_state_defaults_off_and_round_trips() {
    let cfg = ModelConfig::for_test();
    assert!(
        !cfg.gdn_state_f16,
        "§8.3: the flag ships off by default (drift-gated)"
    );
    let json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(ModelConfig::from_json_str(&json).unwrap(), cfg);
    let flipped = ModelConfig::from_json_str(r#"{"gdn_state_f16":true}"#).unwrap();
    assert!(flipped.gdn_state_f16);
    assert_eq!(
        ModelConfig::from_section_bytes(&flipped.to_section_bytes()),
        flipped,
        "the §4.1 512-byte config section round-trips the flag"
    );
    let mut probe = cfg.clone();
    probe.gdn_state_f16 = true;
    assert_ne!(cfg.config_hash(), probe.config_hash());
}

/// Armed: every committed GDN state value survives the f16 round trip
/// exactly — the state each window commits is the stored f16 state.
#[test]
fn armed_committed_state_is_f16_representable() {
    let mut cfg = ModelConfig::for_test();
    cfg.gdn_state_f16 = true;
    let weights = ModelWeights::for_config(&cfg, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(&cfg);
    state
        .prefill(
            &weights,
            &corpus(200, cfg.vocab),
            Some(&mut RoutingTraceRecorder::new()),
        )
        .expect("prefill");
    state.decode_step(&weights, 42, None).expect("decode");
    for layer in 0..cfg.n_gdn_layers {
        let s = state.gdn_state(layer).expect("layer state");
        assert!(
            // The round trip is a bit-level mapping (f16 halves are
            // exact); compare bits, not floats.
            s.iter()
                .all(|&v| f16_round_trip(v).to_bits() == v.to_bits()),
            "layer {layer} committed state must be f16-representable"
        );
    }
}

/// The committed f16 state continues generation bitwise: a capture →
/// resume under the armed flag replays identically (the store is the
/// state — nothing extra is lost across the boundary).
#[test]
fn armed_capture_resume_continues_bitwise() {
    let mut cfg = ModelConfig::for_test();
    cfg.gdn_state_f16 = true;
    let weights = ModelWeights::for_config(&cfg, 0x6b_65_73_74_72_65_6cu64);
    let prompt = corpus(96, cfg.vocab);
    let mut state = ForwardState::new(&cfg);
    state
        .prefill(&weights, &prompt, Some(&mut RoutingTraceRecorder::new()))
        .expect("prefill");
    let capture: ForwardCapture = state.capture();
    let mut original = state;
    let mut resumed = ForwardState::resume(&cfg, &capture);
    let mut rng = 0x5eed_u64;
    let next = |rng: &mut u64| {
        *rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        u32::try_from((*rng >> 33) % u64::try_from(cfg.vocab).unwrap_or(u64::MAX)).unwrap_or(0)
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    for _ in 0..6 {
        let t = next(&mut rng);
        a.push(original.decode_step(&weights, t, None).expect("orig"));
        b.push(resumed.decode_step(&weights, t, None).expect("resumed"));
    }
    assert_eq!(a, b, "resume from the f16 store must continue bitwise");
}

/// Flag off is bitwise the pre-flag path: the f32 committed state
/// carries non-f16-representable values (the rounding never touches
/// it), and an explicit-off run matches the default run exactly.
#[test]
fn flag_off_keeps_the_f32_state_path() {
    let cfg = ModelConfig::for_test();
    let weights = ModelWeights::for_config(&cfg, 0x6b_65_73_74_72_65_6cu64);
    let mut state = ForwardState::new(&cfg);
    state
        .prefill(
            &weights,
            &corpus(200, cfg.vocab),
            Some(&mut RoutingTraceRecorder::new()),
        )
        .expect("prefill");
    let raw: Vec<&[f32]> = (0..cfg.n_gdn_layers)
        .filter_map(|l| state.gdn_state(l))
        .collect();
    assert!(
        // Bit-level comparison: the round trip is an exact mapping.
        raw.iter().any(|s| s
            .iter()
            .any(|&v| f16_round_trip(v).to_bits() != v.to_bits())),
        "an f32-armed state must carry values the f16 store cannot hold"
    );
    let mut explicit = cfg.clone();
    explicit.gdn_state_f16 = false;
    let mut s2 = ForwardState::new(&explicit);
    s2.prefill(&weights, &corpus(200, cfg.vocab), None)
        .expect("prefill 2");
    for (a, b) in raw
        .iter()
        .zip((0..cfg.n_gdn_layers).filter_map(|l| s2.gdn_state(l)))
    {
        assert_eq!(*a, b, "explicit-off must be bitwise the default path");
    }
}

/// §8.5 v3 restore block: armed snapshots persist the GDN slices as
/// f16 halves — the file's GDN bytes halve — and the loaded capture
/// adopts bitwise (values are f16-representable by the store
/// invariant above).
#[test]
fn v3_restore_block_halves_the_gdn_bytes_when_armed() {
    let dir = std::env::temp_dir().join(format!("kestrel-f16-persist-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();

    let build = |f16: bool, path: &std::path::Path| {
        let mut cfg = ModelConfig::for_test();
        cfg.gdn_state_f16 = f16;
        let weights = ModelWeights::for_config(&cfg, 0x6b_65_73_74_72_65_6cu64);
        let mut state = ForwardState::new(&cfg);
        state
            .prefill(
                &weights,
                &corpus(96, cfg.vocab),
                Some(&mut RoutingTraceRecorder::new()),
            )
            .expect("prefill");
        let cap: ForwardCapture = state.capture();
        let rc = RestoreCapture {
            gdn_layers: cap.gdn_states.clone(),
            kv_pages: cap.kv_pages.clone(),
            kv_len: cap.kv_len,
            pos: cap.pos,
            last_hidden: vec![0.0; cfg.d_model],
            ngram_fragment: Vec::new(),
            gdn_state_f16: f16,
        };
        let snap = Snapshot::for_model(&cfg, Tier::T1);
        save_snapshot_v3(path, &snap, &corpus(96, cfg.vocab), &rc).unwrap();
        let meta = std::fs::metadata(path).unwrap();
        (cfg, cap, meta.len())
    };

    let f32_path = dir.join("s32.kpfx");
    let f16_path = dir.join("s16.kpfx");
    let (cfg, _, f32_len) = build(false, &f32_path);
    let (_, cap16, f16_len) = build(true, &f16_path);

    // The GDN state dominates the payload at this scale; armed storage
    // must shrink the file (the state block halves).
    assert!(
        f16_len < f32_len,
        "f16 state storage must shrink the v3 file: {f16_len} vs {f32_len}"
    );

    // The armed file loads and adopts bitwise: the loaded capture's
    // GDN slices equal the writer's (f16-representable) values.
    let loaded = load_snapshot(&f16_path).expect("load armed v3");
    let rc = loaded.restore.expect("v3 restore block");
    assert!(rc.gdn_state_f16);
    assert_eq!(rc.gdn_layers, cap16.gdn_states, "adoption is bitwise");
    assert_eq!(rc.gdn_layers.len(), cfg.n_gdn_layers);
    let _ = load_snapshot(&f32_path).expect("load f32 v3");
    std::fs::remove_dir_all(dir).ok();
}
