//! `.kpfx` `NVMe` persistence (§8.5): content-addressed prefix-cache
//! snapshots surviving daemon restarts.
//!
//! Format (little-endian): magic `KPFX`, `version` u32, `header_len` u32,
//! `config_hash[32]`, `token_chain_hash[32]`, `payload_len` u64, `payload`,
//! `sha256(payload)[32]`. Payload: `tier` u32, `gdn` `stride` u32, `kv_len` u32,
//! `last3[3]` u32, `dfa` u32, `rng[8]` u32, `config_hash[32]`, `parent` flag u8 +
//! `parent[32]` (if set), `gdn` f32 elements, `kv` page count u32 + page ids;
//! **v2 appends** the token chain (`count` u32 + tokens u32) so a restart
//! can replay the chain through the real forward and resume with the
//! exact committed state (KV page contents are still not persisted —
//! replay recomputes them deterministically; §8.5's page-copy restore is
//! the Days 24–26 row). v1 files (no token chain) load with an empty
//! chain; consumers fall back to the `last3` boundary.

use std::io::{Read, Write};

use sha2::{Digest, Sha256};

use crate::{ChaCha12State, GpuSlice, PageId, Snapshot, SnapshotId, Tier};

const MAGIC: &[u8; 4] = b"KPFX";
const VERSION: u32 = 2;
/// Oldest payload layout [`load_snapshot`] accepts.
const MIN_VERSION: u32 = 1;
const HEADER_LEN: usize = 4 + 4 + 4 + 32 + 32 + 8;

/// Why persistence failed.
#[derive(Debug)]
pub enum PersistError {
    Io(std::io::Error),
    BadMagic,
    UnsupportedVersion(u32),
    Truncated(&'static str),
    ChecksumMismatch,
    TrailingBytes,
}

impl core::fmt::Display for PersistError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            PersistError::Io(e) => write!(f, "io: {e}"),
            PersistError::BadMagic => write!(f, "bad .kpfx magic"),
            PersistError::UnsupportedVersion(v) => write!(f, "unsupported .kpfx version {v}"),
            PersistError::Truncated(what) => write!(f, "truncated .kpfx: {what}"),
            PersistError::ChecksumMismatch => write!(f, ".kpfx payload checksum mismatch"),
            PersistError::TrailingBytes => write!(f, "trailing bytes in .kpfx"),
        }
    }
}

impl std::error::Error for PersistError {}

impl From<std::io::Error> for PersistError {
    fn from(e: std::io::Error) -> Self {
        PersistError::Io(e)
    }
}

/// Content key: `sha256(config_hash ‖ tokens as LE u32)` (§8.5).
#[must_use]
pub fn snapshot_key(config_hash: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(config_hash);
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn tier_to_u32(t: &Tier) -> u32 {
    match t {
        Tier::T0 => 0,
        Tier::T1 => 1,
        Tier::T2 => 2,
    }
}

fn tier_from_u32(v: u32) -> Result<Tier, PersistError> {
    match v {
        0 => Ok(Tier::T0),
        1 => Ok(Tier::T1),
        2 => Ok(Tier::T2),
        other => Err(PersistError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("unknown tier {other}"),
        ))),
    }
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Serialize a `usize` field, refusing sizes that do not fit `u32`
/// instead of silently truncating the on-disk length.
fn put_len_u32(buf: &mut Vec<u8>, v: usize) -> Result<(), PersistError> {
    let n = u32::try_from(v).map_err(|_| {
        PersistError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "snapshot field exceeds u32",
        ))
    })?;
    put_u32(buf, n);
    Ok(())
}

fn get_u32(data: &[u8], off: &mut usize, what: &'static str) -> Result<u32, PersistError> {
    let end = off
        .checked_add(4)
        .filter(|&e| e <= data.len())
        .ok_or(PersistError::Truncated(what))?;
    let v = u32::from_le_bytes(data[*off..end].try_into().unwrap());
    *off = end;
    Ok(v)
}

/// Serialize `snap` for `path`: the payload carries the snapshot state
/// plus the token chain (v2) that restore replays; `tokens` also feed
/// the content key (§8.5).
///
/// # Errors
/// Propagates I/O failures writing the file.
pub fn save_snapshot(
    path: &std::path::Path,
    snap: &Snapshot,
    tokens: &[u32],
) -> Result<(), PersistError> {
    let mut payload: Vec<u8> = Vec::new();
    put_u32(&mut payload, tier_to_u32(&snap.tier));
    put_len_u32(&mut payload, snap.gdn_state.stride)?;
    put_u32(&mut payload, snap.kv_len);
    for v in snap.last3 {
        put_u32(&mut payload, v);
    }
    put_u32(&mut payload, snap.dfa);
    for v in [
        snap.rng.s0,
        snap.rng.s1,
        snap.rng.s2,
        snap.rng.s3,
        snap.rng.s4,
        snap.rng.s5,
        snap.rng.s6,
        snap.rng.s7,
    ] {
        put_u32(&mut payload, v);
    }
    payload.extend_from_slice(&snap.config_hash);
    match &snap.parent {
        Some(id) => {
            payload.push(1);
            payload.extend_from_slice(&id.0);
        }
        None => payload.push(0),
    }
    put_len_u32(&mut payload, snap.gdn_state.data.len())?;
    for x in &snap.gdn_state.data {
        payload.extend_from_slice(&x.to_le_bytes());
    }
    put_len_u32(&mut payload, snap.kv_pages.len())?;
    for p in &snap.kv_pages {
        payload.extend_from_slice(&p.0);
    }
    // v2: the token chain, so restore can replay the exact prefix
    // through the forward (§8.5 snapshot lives by its token chain).
    put_len_u32(&mut payload, tokens.len())?;
    for t in tokens {
        put_u32(&mut payload, *t);
    }
    let checksum: [u8; 32] = Sha256::digest(&payload).into();
    let key = snapshot_key(&snap.config_hash, tokens);

    let header_len =
        u32::try_from(HEADER_LEN).map_err(|_| PersistError::Truncated("header length"))?;
    let payload_len = u64::try_from(payload.len()).map_err(|_| PersistError::TrailingBytes)?;
    let mut file = std::fs::File::create(path)?;
    file.write_all(MAGIC)?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&header_len.to_le_bytes())?;
    file.write_all(&snap.config_hash)?;
    file.write_all(&key)?;
    file.write_all(&payload_len.to_le_bytes())?;
    file.write_all(&payload)?;
    file.write_all(&checksum)?;
    Ok(())
}

/// Parse + validate the fixed file header; returns
/// `(payload_end_offset, expected_payload_sha256, version)`.
///
/// # Panics
/// The `try_into().unwrap()` calls cannot fire: the length check runs
/// before any fixed-size slice is taken.
fn parse_header(bytes: &[u8]) -> Result<(usize, [u8; 32], u32), PersistError> {
    if bytes.len() < HEADER_LEN + 32 {
        return Err(PersistError::Truncated("header"));
    }
    if &bytes[0..4] != MAGIC {
        return Err(PersistError::BadMagic);
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if !(MIN_VERSION..=VERSION).contains(&version) {
        return Err(PersistError::UnsupportedVersion(version));
    }
    let payload_len = usize::try_from(u64::from_le_bytes(bytes[76..84].try_into().unwrap()))
        .unwrap_or(usize::MAX);
    let payload_end = HEADER_LEN
        .checked_add(payload_len)
        .ok_or(PersistError::Truncated("payload"))?;
    if bytes.len() < payload_end + 32 {
        return Err(PersistError::Truncated("payload"));
    }
    if bytes.len() > payload_end + 32 {
        return Err(PersistError::TrailingBytes);
    }
    let expect: [u8; 32] = bytes[payload_end..payload_end + 32].try_into().unwrap();
    Ok((payload_end, expect, version))
}

/// A loaded `.kpfx`: the snapshot state plus the persisted token chain
/// (empty for v1 files, which carried only the `last3` boundary).
#[derive(Debug)]
pub struct LoadedSnapshot {
    /// Snapshot state (GDN, KV length, provenance).
    pub snapshot: Snapshot,
    /// Token chain to replay through the forward on adoption.
    pub tokens: Vec<u32>,
}

/// Load and verify a `.kpfx` snapshot, including the v2 token chain.
///
/// # Panics
/// Internal fixed-size conversions are bounds-checked before use; no
/// panic path is reachable from malformed input (errors are returned).
///
/// # Errors
/// [`PersistError::ChecksumMismatch`] on corruption, plus magic/version/
/// truncation errors; see enum.
pub fn load_snapshot(path: &std::path::Path) -> Result<LoadedSnapshot, PersistError> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut bytes)?;
    let (payload_end, expect, version) = parse_header(&bytes)?;
    let payload = &bytes[HEADER_LEN..payload_end];
    let actual: [u8; 32] = Sha256::digest(payload).into();
    if expect != actual {
        return Err(PersistError::ChecksumMismatch);
    }
    let mut off = 0usize;
    let tier = tier_from_u32(get_u32(payload, &mut off, "tier")?)?;
    let stride = get_u32(payload, &mut off, "stride")? as usize;
    let kv_len = get_u32(payload, &mut off, "kv_len")?;
    let mut last3 = [0u32; 3];
    for v in &mut last3 {
        *v = get_u32(payload, &mut off, "last3")?;
    }
    let dfa = get_u32(payload, &mut off, "dfa")?;
    let mut rng_words = [0u32; 8];
    for v in &mut rng_words {
        *v = get_u32(payload, &mut off, "rng")?;
    }
    let take32 = |off: &mut usize| -> Result<[u8; 32], PersistError> {
        let end = off
            .checked_add(32)
            .filter(|&e| e <= payload.len())
            .ok_or(PersistError::Truncated("hash"))?;
        let v: [u8; 32] = payload[*off..end].try_into().unwrap();
        *off = end;
        Ok(v)
    };
    let config_hash = take32(&mut off)?;
    let has_parent = *payload
        .get(off)
        .ok_or(PersistError::Truncated("parent flag"))?;
    off += 1;
    let parent = if has_parent == 1 {
        Some(SnapshotId(take32(&mut off)?))
    } else {
        None
    };
    let n_gdn = get_u32(payload, &mut off, "gdn len")? as usize;
    let mut data = Vec::with_capacity(n_gdn);
    for _ in 0..n_gdn {
        let end = off
            .checked_add(4)
            .filter(|&e| e <= payload.len())
            .ok_or(PersistError::Truncated("gdn data"))?;
        data.push(f32::from_le_bytes(payload[off..end].try_into().unwrap()));
        off = end;
    }
    let n_pages = get_u32(payload, &mut off, "page count")? as usize;
    let mut kv_pages = Vec::with_capacity(n_pages);
    for _ in 0..n_pages {
        let end = off
            .checked_add(16)
            .filter(|&e| e <= payload.len())
            .ok_or(PersistError::Truncated("kv pages"))?;
        let mut id = [0u8; 16];
        id.copy_from_slice(&payload[off..end]);
        kv_pages.push(PageId(id));
        off = end;
    }
    // v2 token chain; v1 files end here (empty chain, last3 fallback).
    let mut tokens = Vec::new();
    if version >= 2 {
        let n_tokens = get_u32(payload, &mut off, "token count")? as usize;
        tokens = Vec::with_capacity(n_tokens);
        for _ in 0..n_tokens {
            tokens.push(get_u32(payload, &mut off, "token")?);
        }
    }
    if off != payload.len() {
        return Err(PersistError::TrailingBytes);
    }
    Ok(LoadedSnapshot {
        snapshot: Snapshot {
            tier,
            parent,
            gdn_state: GpuSlice { data, stride },
            kv_len,
            kv_pages,
            pending_replay: crate::ReplayRef::default(),
            last3,
            dfa,
            rng: ChaCha12State {
                s0: rng_words[0],
                s1: rng_words[1],
                s2: rng_words[2],
                s3: rng_words[3],
                s4: rng_words[4],
                s5: rng_words[5],
                s6: rng_words[6],
                s7: rng_words[7],
            },
            config_hash,
        },
        tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Tier;

    fn sample() -> Snapshot {
        let mut s = Snapshot::new_sized(2, 3, Tier::T1);
        s.gdn_state.data = vec![1.5, -2.5, 3.25, 4.0, 5.0, 6.0];
        s.kv_len = 999;
        s.kv_pages = vec![PageId([7u8; 16]), PageId([8u8; 16])];
        s.last3 = [11, 22, 33];
        s.dfa = 4;
        s.rng.s3 = 77;
        s.config_hash = [9u8; 32];
        s.parent = Some(SnapshotId([3u8; 32]));
        s
    }

    #[test]
    fn round_trip_and_checksum() {
        let dir = std::env::temp_dir().join(format!("kestrel-kpfx-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("snap.kpfx");
        let snap = sample();
        let chain = [1u32, 2, 3, 4, 5, 6, 7];
        save_snapshot(&path, &snap, &chain).unwrap();
        let back = load_snapshot(&path).unwrap();
        assert_eq!(back.snapshot.gdn_state, snap.gdn_state);
        assert_eq!(
            (
                back.snapshot.kv_len,
                back.snapshot.kv_pages.len(),
                back.snapshot.dfa
            ),
            (999, 2, 4)
        );
        assert_eq!(back.snapshot.last3, [11, 22, 33]);
        assert_eq!(back.snapshot.rng.s3, 77);
        assert_eq!(back.snapshot.parent, snap.parent);
        assert_eq!(back.snapshot.config_hash, [9u8; 32]);
        assert_eq!(back.tokens, chain, "v2 persists the replayable chain");
        // Corrupt one payload byte → checksum mismatch, never silent data.
        let mut bytes = std::fs::read(&path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&path, &bytes).unwrap();
        assert!(matches!(
            load_snapshot(&path),
            Err(PersistError::ChecksumMismatch)
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// v1 files (no token chain) still load: empty chain, snapshot intact.
    /// The v1 payload is hand-serialized here because the chain is inside
    /// the v2 payload body (not trailing it).
    #[test]
    fn v1_files_load_with_empty_chain() {
        let dir = std::env::temp_dir().join(format!("kestrel-kpfx-v1-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("snap-v1.kpfx");
        let snap = sample();
        let mut payload: Vec<u8> = Vec::new();
        put_u32(&mut payload, tier_to_u32(&snap.tier));
        put_u32(
            &mut payload,
            u32::try_from(snap.gdn_state.stride).unwrap_or(u32::MAX),
        );
        put_u32(&mut payload, snap.kv_len);
        for v in snap.last3 {
            put_u32(&mut payload, v);
        }
        put_u32(&mut payload, snap.dfa);
        for v in [
            snap.rng.s0,
            snap.rng.s1,
            snap.rng.s2,
            snap.rng.s3,
            snap.rng.s4,
            snap.rng.s5,
            snap.rng.s6,
            snap.rng.s7,
        ] {
            put_u32(&mut payload, v);
        }
        payload.extend_from_slice(&snap.config_hash);
        payload.push(0); // no parent
        put_u32(
            &mut payload,
            u32::try_from(snap.gdn_state.data.len()).unwrap_or(u32::MAX),
        );
        for x in &snap.gdn_state.data {
            payload.extend_from_slice(&x.to_le_bytes());
        }
        put_u32(
            &mut payload,
            u32::try_from(snap.kv_pages.len()).unwrap_or(u32::MAX),
        );
        for p in &snap.kv_pages {
            payload.extend_from_slice(&p.0);
        }
        let checksum: [u8; 32] = Sha256::digest(&payload).into();
        let key = snapshot_key(&snap.config_hash, &[1, 2, 3]);
        let mut file = std::fs::File::create(&path).unwrap();
        file.write_all(MAGIC).unwrap();
        file.write_all(&1u32.to_le_bytes()).unwrap(); // v1
        file.write_all(&u32::try_from(HEADER_LEN).unwrap_or(u32::MAX).to_le_bytes())
            .unwrap();
        file.write_all(&snap.config_hash).unwrap();
        file.write_all(&key).unwrap();
        file.write_all(
            &u64::try_from(payload.len())
                .unwrap_or(u64::MAX)
                .to_le_bytes(),
        )
        .unwrap();
        file.write_all(&payload).unwrap();
        file.write_all(&checksum).unwrap();
        drop(file);

        let back = load_snapshot(&path).unwrap();
        assert!(back.tokens.is_empty(), "v1 carries no chain");
        assert_eq!(back.snapshot.gdn_state, snap.gdn_state);
        assert_eq!(back.snapshot.kv_pages, snap.kv_pages);
        assert_eq!(back.snapshot.last3, [11, 22, 33]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn key_depends_on_tokens() {
        let cfg = [1u8; 32];
        assert_ne!(snapshot_key(&cfg, &[1, 2]), snapshot_key(&cfg, &[1, 3]));
        assert_eq!(snapshot_key(&cfg, &[1, 2]), snapshot_key(&cfg, &[1, 2]));
    }
}
