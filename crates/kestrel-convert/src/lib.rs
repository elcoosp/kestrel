//! kestrel-convert: `.q4m4` weight container (§4), quant-tile codecs
//! (`Q4A64`/`Q4A32`/`Q8A32`/`Q3A64`/`Q6A256`), precision solver (§4.5), and
//! `SafeTensors` import/export. Pure Rust; dequantization is the CPU
//! reference the Metal kernels must match.

pub mod loader;

use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq)]
pub struct WeightTensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
    pub transposed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    Kestrel,
    Safe,
    Onnx,
    TensorFlow,
}

/// Quantization dtype (§4.2). Discriminants are stored in the directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Q4A64 = 0,
    Q4A32 = 1,
    Q8A32 = 2,
    Q3A64 = 3,
    F16 = 4,
    Q6A256 = 5,
}

impl Dtype {
    #[must_use]
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Q4A64),
            1 => Some(Self::Q4A32),
            2 => Some(Self::Q8A32),
            3 => Some(Self::Q3A64),
            4 => Some(Self::F16),
            5 => Some(Self::Q6A256),
            _ => None,
        }
    }

    /// Bytes per 8×256 tile (Q6A256 is per-row: 8 rows × 196).
    #[must_use]
    pub const fn tile_bytes(self) -> usize {
        match self {
            Self::Q4A64 => 1152,
            Self::Q4A32 => 1280,
            Self::Q8A32 => 2176,
            Self::Q3A64 => 896,
            Self::F16 => 4096,
            Self::Q6A256 => 8 * 196,
        }
    }

    /// Bits per weight (padded matrix basis).
    #[must_use]
    pub const fn bpw(self) -> f32 {
        match self {
            Self::Q4A64 => 4.5,
            Self::Q4A32 => 5.0,
            Self::Q8A32 => 8.5,
            Self::Q3A64 => 3.5,
            Self::F16 => 16.0,
            Self::Q6A256 => 6.125,
        }
    }
}

/// Tensor kind stored in the directory (§4.5 solver input).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorKind {
    Dense = 0,
    RoutedExpert = 1,
    SharedExpert = 2,
    Router = 3,
    LmHead = 4,
    GdnProj = 5,
    QsaProj = 6,
    Mtp = 7,
    Engram = 8,
    Other = 9,
}

#[derive(Debug)]
pub enum ConversionError {
    UnsupportedFormat,
    InvalidData,
    ShapeMismatch,
    IoError(String),
}

impl std::fmt::Display for ConversionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ConversionError::UnsupportedFormat => write!(f, "Unsupported weight format conversion"),
            ConversionError::InvalidData => write!(f, "Invalid weight data provided"),
            ConversionError::ShapeMismatch => write!(f, "Shape mismatch during conversion"),
            ConversionError::IoError(msg) => write!(f, "IO error: {msg}"),
        }
    }
}

impl std::error::Error for ConversionError {}

impl From<std::io::Error> for ConversionError {
    fn from(e: std::io::Error) -> Self {
        ConversionError::IoError(e.to_string())
    }
}

// ---------- f16 helpers (scales are half2{d,m} per §4.2) ----------

pub use kestrel_core::f16::{f16_to_f32, f32_to_f16};

fn put_half2(buf: &mut [u8], d: f32, m: f32) {
    buf[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    buf[2..4].copy_from_slice(&f32_to_f16(m).to_le_bytes());
}

pub(crate) fn get_half2(buf: &[u8]) -> (f32, f32) {
    (
        f16_to_f32(u16::from_le_bytes([buf[0], buf[1]])),
        f16_to_f32(u16::from_le_bytes([buf[2], buf[3]])),
    )
}

/// Padded dims for tiled storage: rows → multiple of 8, cols → 256.
#[must_use]
pub fn pad_dims(rows: usize, cols: usize) -> (usize, usize) {
    (rows.div_ceil(8) * 8, cols.div_ceil(256) * 256)
}

// ---------- Tile codecs (8 rows × 256 cols per tile) ----------

fn affine_params(chunk: &[f32], levels: f32) -> (f32, f32) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &x in chunk {
        mn = mn.min(x);
        mx = mx.max(x);
    }
    if !mn.is_finite() || !mx.is_finite() || mx <= mn {
        return (0.0, if mn.is_finite() { mn } else { 0.0 });
    }
    ((mx - mn) / levels, mn)
}

/// Byte offset + nibble shift of weight column `k` of row `r` in a Q4
/// tile's nibble plane, in the §4.2 plane order: lane `l = r·4 + k/64`
/// owns 64 weights as two 16 B chunks at plane offsets `16·l` (weights
/// `k%64 ∈ [0,32)`) and `512 + 16·l` (`[32,64)`); within a chunk, byte
/// `j`'s low nibble is weight `j` and its high nibble weight `j + 16`.
/// This is the layout the coalesced two-`uint4`-load shader decode and
/// the lane-model oracle both assume.
#[must_use]
fn q4_nibble_slot(r: usize, k: usize) -> (usize, u32) {
    let l = r * 4 + k / 64;
    let p = k % 64;
    if p < 32 {
        (16 * l + (p % 16), if p < 16 { 0 } else { 4 })
    } else {
        (512 + 16 * l + (p % 16), if p < 48 { 0 } else { 4 })
    }
}

fn quant_code(x: f32, d: f32, m: f32, max_code: f32) -> u32 {
    if d <= 0.0 {
        return 0;
    }
    ((x - m) / d).round().clamp(0.0, max_code) as u32
}

/// Quantize one 8×256 tile (row-major, exactly 2048 weights).
///
/// # Panics
/// Panics if `tile.len() != 2048`.
#[must_use]
pub fn quantize_tile(tile: &[f32], dtype: Dtype) -> Vec<u8> {
    assert_eq!(tile.len(), 2048, "tile must be 8x256");
    match dtype {
        Dtype::Q4A64 | Dtype::Q4A32 => {
            let group = if dtype == Dtype::Q4A64 { 64 } else { 32 };
            let groups_per_row = 256 / group;
            let scales_at = 1024usize;
            let mut out = vec![0u8; dtype.tile_bytes()];
            for r in 0..8 {
                for g in 0..groups_per_row {
                    let chunk = &tile[r * 256 + g * group..r * 256 + (g + 1) * group];
                    let (d, m) = affine_params(chunk, 15.0);
                    put_half2(&mut out[scales_at + (r * groups_per_row + g) * 4..], d, m);
                    for (i, &x) in chunk.iter().enumerate() {
                        let k = g * group + i;
                        let code = quant_code(x, d, m, 15.0) as u8;
                        let (byte, shift) = q4_nibble_slot(r, k);
                        out[byte] |= code << shift;
                    }
                }
            }
            out
        }
        Dtype::Q8A32 => {
            let mut out = vec![0u8; dtype.tile_bytes()];
            for r in 0..8 {
                for g in 0..8 {
                    let chunk = &tile[r * 256 + g * 32..r * 256 + (g + 1) * 32];
                    let max = chunk.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
                    let scale = if max > 0.0 { max / 127.0 } else { 0.0 };
                    let s_off = 2048 + (r * 8 + g) * 2;
                    out[s_off..s_off + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
                    for (i, &x) in chunk.iter().enumerate() {
                        let q = if scale > 0.0 {
                            (x / scale).round().clamp(-127.0, 127.0) as i8
                        } else {
                            0
                        };
                        out[r * 256 + g * 32 + i] = q as u8;
                    }
                }
            }
            out
        }
        Dtype::Q3A64 => {
            // 3-bit codes split: low 2 bits in plane0 (512 B), high bit in
            // plane1 (256 B), half2{d,m} per row-group64 at +768.
            let mut out = vec![0u8; dtype.tile_bytes()];
            for r in 0..8 {
                for g in 0..4 {
                    let chunk = &tile[r * 256 + g * 64..r * 256 + (g + 1) * 64];
                    let (d, m) = affine_params(chunk, 7.0);
                    put_half2(&mut out[768 + (r * 4 + g) * 4..], d, m);
                    for (i, &x) in chunk.iter().enumerate() {
                        let w = r * 256 + g * 64 + i;
                        let code = quant_code(x, d, m, 7.0);
                        out[w / 4] |= ((code & 3) as u8) << ((w % 4) * 2);
                        out[512 + w / 8] |= (((code >> 2) & 1) as u8) << (w % 8);
                    }
                }
            }
            out
        }
        Dtype::F16 => {
            let mut out = vec![0u8; dtype.tile_bytes()];
            for (i, &x) in tile.iter().enumerate() {
                out[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(x).to_le_bytes());
            }
            out
        }
        Dtype::Q6A256 => {
            // Per row: 256 6-bit codes packed LSB-first (192 B) + half2 at +192.
            let mut out = vec![0u8; dtype.tile_bytes()];
            for r in 0..8 {
                let row = &tile[r * 256..(r + 1) * 256];
                let (d, m) = affine_params(row, 63.0);
                let base = r * 196;
                put_half2(&mut out[base + 192..], d, m);
                let mut acc: u64 = 0;
                let mut nbits: u32 = 0;
                let mut pos = base;
                for &x in row {
                    acc |= u64::from(quant_code(x, d, m, 63.0)) << nbits;
                    nbits += 6;
                    while nbits >= 8 {
                        out[pos] = (acc & 0xff) as u8;
                        pos += 1;
                        acc >>= 8;
                        nbits -= 8;
                    }
                }
                if nbits > 0 {
                    out[pos] = (acc & 0xff) as u8;
                }
            }
            out
        }
    }
}

/// Dequantize one tile back to 2048 f32 (inverse of [`quantize_tile`]).
///
/// # Panics
/// Panics if `bytes.len() < dtype.tile_bytes()`.
#[must_use]
pub fn dequantize_tile(bytes: &[u8], dtype: Dtype) -> Vec<f32> {
    assert!(bytes.len() >= dtype.tile_bytes(), "tile bytes too short");
    let mut out = vec![0.0f32; 2048];
    match dtype {
        Dtype::Q4A64 | Dtype::Q4A32 => {
            let group = if dtype == Dtype::Q4A64 { 64 } else { 32 };
            let groups_per_row = 256 / group;
            for r in 0..8 {
                for g in 0..groups_per_row {
                    let (d, m) = get_half2(&bytes[1024 + (r * groups_per_row + g) * 4..]);
                    for i in 0..group {
                        let k = g * group + i;
                        let (byte, shift) = q4_nibble_slot(r, k);
                        let code = (bytes[byte] >> shift) & 0x0f;
                        out[r * 256 + k] = d * f32::from(code) + m;
                    }
                }
            }
        }
        Dtype::Q8A32 => {
            for r in 0..8 {
                for g in 0..8 {
                    let s = f16_to_f32(u16::from_le_bytes([
                        bytes[2048 + (r * 8 + g) * 2],
                        bytes[2048 + (r * 8 + g) * 2 + 1],
                    ]));
                    for i in 0..32 {
                        out[r * 256 + g * 32 + i] =
                            f32::from(i8::from_le_bytes([bytes[r * 256 + g * 32 + i]])) * s;
                    }
                }
            }
        }
        Dtype::Q3A64 => {
            for r in 0..8 {
                for g in 0..4 {
                    let (d, m) = get_half2(&bytes[768 + (r * 4 + g) * 4..]);
                    for i in 0..64 {
                        let w = r * 256 + g * 64 + i;
                        let lo = (bytes[w / 4] >> ((w % 4) * 2)) & 3;
                        let hi = (bytes[512 + w / 8] >> (w % 8)) & 1;
                        out[w] = d * f32::from(lo | (hi << 2)) + m;
                    }
                }
            }
        }
        Dtype::F16 => {
            for i in 0..2048 {
                out[i] = f16_to_f32(u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]));
            }
        }
        Dtype::Q6A256 => {
            for r in 0..8 {
                let base = r * 196;
                let (d, m) = get_half2(&bytes[base + 192..]);
                let mut acc: u64 = 0;
                let mut nbits: u32 = 0;
                let mut pos = base;
                for k in 0..256 {
                    while nbits < 6 {
                        acc |= u64::from(bytes[pos]) << nbits;
                        pos += 1;
                        nbits += 8;
                    }
                    let code = (acc & 0x3f) as u32;
                    acc >>= 6;
                    nbits -= 6;
                    out[r * 256 + k] = d * code as f32 + m;
                }
            }
        }
    }
    out
}

/// Quantize a row-major `[rows × cols]` f32 matrix into tiled bytes.
/// Returns `(bytes, padded_rows, padded_cols)`.
#[must_use]
pub fn quantize_matrix(data: &[f32], rows: usize, cols: usize, dtype: Dtype) -> Vec<u8> {
    let (pr, pc) = pad_dims(rows, cols);
    let mut padded = vec![0.0f32; pr * pc];
    for r in 0..rows {
        padded[r * pc..r * pc + cols].copy_from_slice(&data[r * cols..(r + 1) * cols]);
    }
    let mut out = Vec::with_capacity((pr / 8) * (pc / 256) * dtype.tile_bytes());
    for tr in (0..pr).step_by(8) {
        for tc in (0..pc).step_by(256) {
            let mut tile = vec![0.0f32; 2048];
            for r in 0..8 {
                tile[r * 256..(r + 1) * 256]
                    .copy_from_slice(&padded[(tr + r) * pc + tc..(tr + r) * pc + tc + 256]);
            }
            out.extend_from_slice(&quantize_tile(&tile, dtype));
        }
    }
    out
}

/// Dequantize tiled bytes back to `[rows × cols]` (cropped from padding).
#[must_use]
pub fn dequantize_matrix(bytes: &[u8], rows: usize, cols: usize, dtype: Dtype) -> Vec<f32> {
    let (pr, pc) = pad_dims(rows, cols);
    let mut padded = vec![0.0f32; pr * pc];
    let tb = dtype.tile_bytes();
    let tiles_per_row = pc / 256;
    for tr in (0..pr).step_by(8) {
        for tc_i in 0..tiles_per_row {
            let tile_idx = (tr / 8) * tiles_per_row + tc_i;
            let tile = dequantize_tile(&bytes[tile_idx * tb..(tile_idx + 1) * tb], dtype);
            for r in 0..8 {
                padded[(tr + r) * pc + tc_i * 256..(tr + r) * pc + (tc_i + 1) * 256]
                    .copy_from_slice(&tile[r * 256..(r + 1) * 256]);
            }
        }
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        out[r * cols..(r + 1) * cols].copy_from_slice(&padded[r * pc..r * pc + cols]);
    }
    out
}

/// CPU reference GEMV over tiled quantized weights: `y = W·x`.
/// `weights` is `quantize_matrix` output for `[rows × cols]`.
#[must_use]
pub fn gemv_tiled(weights: &[u8], rows: usize, cols: usize, dtype: Dtype, x: &[f32]) -> Vec<f32> {
    let w = dequantize_matrix(weights, rows, cols, dtype);
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        y[r] = w[r * cols..(r + 1) * cols]
            .iter()
            .zip(x)
            .map(|(a, b)| a * b)
            .sum();
    }
    y
}

/// Byte size of tiled storage for `[rows × cols]` at `dtype` (padded).
#[must_use]
pub fn tiled_bytes(rows: usize, cols: usize, dtype: Dtype) -> usize {
    let (pr, pc) = pad_dims(rows, cols);
    (pr / 8) * (pc / 256) * dtype.tile_bytes()
}

/// One tensor's precision-solver input (§4.5).
#[derive(Debug, Clone, Copy)]
pub struct SolverTensor {
    pub kind: TensorKind,
    pub rows: usize,
    pub cols: usize,
}

/// §3.1 launch profiles — the converter output the daemon selects at
/// launch: *"balanced (19.5 GB, default), turbo (≈16.5 GB: routed
/// experts `Q3A64`, frees 3 GB for larger Engram hot set + deeper
/// snapshot arena), safe (wired ≤20.5 GB if the wired limit cannot be
/// raised)"*.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    /// The plan default: `Q4A64` everywhere, §4.5 upgrades while the
    /// 19.5 GB weights budget allows.
    #[default]
    Balanced,
    /// §4.5's two-pass turbo: routed experts demote to `Q3A64` (hot
    /// ones re-upgrade first when routing frequencies are supplied) and
    /// the weights budget drops to ≈16.5 GB.
    Turbo,
    /// The wired-ceiling fallback: no routed demotion, weights budget
    /// keeps headroom under the plan's 20.5 GB wired cap (the §3
    /// table's ≈1.7 GB of non-weight wired state: KV 1.426 + staging
    /// 0.10 + GDN 0.126 + conv/replay/MTP 0.02 + snapshot arena 0.54 —
    /// rounded to the GB grid).
    Safe,
}

impl Profile {
    /// Parse the launch-config profile name.
    #[must_use]
    pub fn for_name(name: &str) -> Option<Self> {
        match name {
            "balanced" => Some(Self::Balanced),
            "turbo" => Some(Self::Turbo),
            "safe" => Some(Self::Safe),
            _ => None,
        }
    }

    /// §3.1 weights byte budget for the profile.
    #[must_use]
    pub const fn budget_bytes(self) -> usize {
        match self {
            Self::Balanced => 19_500_000_000,
            Self::Turbo => 16_500_000_000,
            Self::Safe => 17_800_000_000,
        }
    }

    /// Whether the profile carries the §4.5 turbo pass.
    #[must_use]
    pub const fn is_turbo(self) -> bool {
        matches!(self, Self::Turbo)
    }

    /// §4.1 container flags word for the profile: bit2 turbo-profile,
    /// clear on the other outputs.
    #[must_use]
    pub const fn container_flags(self) -> u32 {
        if self.is_turbo() { 0b0100 } else { 0 }
    }
}

/// Greedy precision solver over a §3.1 profile (the
/// [`solve_precision`] turbo flag generalized): start every tensor at
/// `Q4A64` (routed experts at `Q3A64` under [`Profile::Turbo`]), then
/// apply priority upgrades while the byte budget allows.
///
/// `frequency` (parallel to `tensors`, `0.0` for non-routed tensors)
/// feeds §4.5's *"tries `Q3A64` on routed experts ranked by routing
/// frequency (hot experts stay `Q4A64`)"*: under [`Profile::Turbo`],
/// routed experts re-upgrade to `Q4A64` hottest-first while the budget
/// holds. An empty `frequency` slice keeps the unranked two-pass
/// behavior (every routed expert demoted).
#[must_use]
pub fn solve_precision_ranked(
    tensors: &[SolverTensor],
    budget_bytes: usize,
    profile: Profile,
    frequency: &[f32],
) -> Vec<Dtype> {
    let turbo = profile.is_turbo();
    let mut chosen: Vec<Dtype> = tensors
        .iter()
        .map(|t| {
            if turbo && t.kind == TensorKind::RoutedExpert {
                Dtype::Q3A64
            } else {
                Dtype::Q4A64
            }
        })
        .collect();
    let total = |c: &[Dtype]| -> usize {
        tensors
            .iter()
            .zip(c)
            .map(|(t, d)| tiled_bytes(t.rows, t.cols, *d))
            .sum()
    };
    // §4.5 hot-expert retention: re-upgrade routed experts to `Q4A64`
    // hottest-first while the budget allows (frequency ties keep tensor
    // order, so an unmeasured list behaves deterministically).
    if turbo && frequency.len() == tensors.len() {
        let mut ranked: Vec<usize> = (0..tensors.len())
            .filter(|&i| tensors[i].kind == TensorKind::RoutedExpert && chosen[i] != Dtype::Q4A64)
            .collect();
        ranked.sort_by(|a, b| {
            frequency[*b]
                .total_cmp(&frequency[*a])
                .then_with(|| a.cmp(b))
        });
        for &i in &ranked {
            let delta = i64::try_from(tiled_bytes(tensors[i].rows, tensors[i].cols, Dtype::Q4A64))
                .unwrap_or(i64::MAX)
                - i64::try_from(tiled_bytes(tensors[i].rows, tensors[i].cols, chosen[i]))
                    .unwrap_or(i64::MAX);
            let total_now = i64::try_from(total(&chosen)).unwrap_or(i64::MAX);
            let budget = i64::try_from(budget_bytes).unwrap_or(i64::MAX);
            if delta > 0 && total_now + delta <= budget {
                chosen[i] = Dtype::Q4A64;
            }
        }
    }
    // Priority upgrades in §4.5 order.
    let upgrades: [(TensorKind, Dtype); 5] = [
        (TensorKind::LmHead, Dtype::Q4A32),
        (TensorKind::GdnProj, Dtype::Q8A32),
        (TensorKind::Mtp, Dtype::Q4A32),
        (TensorKind::SharedExpert, Dtype::Q4A32),
        (TensorKind::QsaProj, Dtype::Q4A32),
    ];
    for (kind, up) in upgrades {
        for (i, t) in tensors.iter().enumerate() {
            if t.kind != kind || chosen[i] == up {
                continue;
            }
            let delta = i64::try_from(tiled_bytes(t.rows, t.cols, up)).unwrap_or(i64::MAX)
                - i64::try_from(tiled_bytes(t.rows, t.cols, chosen[i])).unwrap_or(i64::MAX);
            let total_now = i64::try_from(total(&chosen)).unwrap_or(i64::MAX);
            let budget = i64::try_from(budget_bytes).unwrap_or(i64::MAX);
            if delta <= 0 || total_now + delta <= budget {
                chosen[i] = up;
            }
        }
    }
    chosen
}

/// Greedy precision solver: start every tensor at Q4A64, then apply
/// priority upgrades while the byte budget allows. With `turbo`,
/// routed experts start at Q3A64 in pass 1 (freeing budget), matching
/// §4.5's two-pass turbo behavior.
#[must_use]
pub fn solve_precision(tensors: &[SolverTensor], budget_bytes: usize, turbo: bool) -> Vec<Dtype> {
    solve_precision_ranked(
        tensors,
        budget_bytes,
        if turbo {
            Profile::Turbo
        } else {
            Profile::Balanced
        },
        &[],
    )
}

// ---------- `.q4m4` container (§4.1) ----------

/// File magic: `Q4M4 00 01 00 00`.
pub const Q4M4_MAGIC: [u8; 8] = [0x51, 0x34, 0x4d, 0x34, 0x00, 0x01, 0x00, 0x00];
pub(crate) const HEADER_BYTES: usize = 1024;
pub(crate) const DATA_START: usize = 16_384;
pub(crate) const DIR_ENTRY: usize = 128;

/// SHA-256 of the tensor name, first 8 bytes as directory `name_hash`.
///
/// # Panics
/// The `try_into().unwrap()` cannot fire: the slice is a fixed 8-byte
/// window of a 32-byte digest.
#[must_use]
pub fn name_hash(name: &str) -> u64 {
    let digest: [u8; 32] = Sha256::digest(name.as_bytes()).into();
    u64::from_le_bytes(digest[0..8].try_into().unwrap())
}

/// One tensor to write into a `.q4m4`.
#[derive(Debug, Clone)]
pub struct Q4m4Tensor {
    pub name: String,
    pub kind: TensorKind,
    pub dtype: Dtype,
    pub shape: [u32; 2],
    /// Quantized tile bytes for `[shape0 × shape1]`.
    pub payload: Vec<u8>,
}

/// A parsed `.q4m4` tensor (dequantized).
#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name_hash: u64,
    pub kind: TensorKind,
    pub dtype: Dtype,
    pub tensor: WeightTensor,
}

fn align16k(n: usize) -> usize {
    n.div_ceil(DATA_START) * DATA_START
}

/// Serialize a full `.q4m4` image in memory with the §4.1 container
/// flags word set for `profile` (bit2 turbo-profile on the turbo
/// output, clear otherwise — the word the daemon's launch profile
/// check reads back through `Q4m4Mapping::flags`).
///
/// # Panics
/// Panics if a payload length disagrees with its shape/dtype tiles.
#[must_use]
pub fn write_q4m4_bytes_profile(
    config: &kestrel_core::ModelConfig,
    tensors: &[Q4m4Tensor],
    profile: Profile,
) -> Vec<u8> {
    write_q4m4_bytes_flags(config, tensors, profile.container_flags())
}

/// Serialize a full `.q4m4` image in memory with an explicit §4.1
/// flags word (bit0 engram, bit1 MTP, bit2 turbo-profile).
///
/// # Panics
/// Panics if a payload length disagrees with its shape/dtype tiles.
#[must_use]
pub fn write_q4m4_bytes_flags(
    config: &kestrel_core::ModelConfig,
    tensors: &[Q4m4Tensor],
    flags: u32,
) -> Vec<u8> {
    let cfg_hash = config.config_hash();
    let mut offsets: Vec<u32> = Vec::new();
    let mut cursor = DATA_START;
    for t in tensors {
        offsets.push(u32::try_from(cursor).unwrap_or(u32::MAX));
        cursor += align16k(t.payload.len().max(1));
    }
    let total_len = cursor;
    let mut out = vec![0u8; total_len];
    out[0..8].copy_from_slice(&Q4M4_MAGIC);
    out[8..12].copy_from_slice(&1u32.to_le_bytes());
    out[12..16].copy_from_slice(&flags.to_le_bytes());
    out[16..48].copy_from_slice(&cfg_hash);
    out[48..52].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
    out[52..56].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
    out[128..640].copy_from_slice(&config.to_section_bytes());
    for (i, t) in tensors.iter().enumerate() {
        let base = HEADER_BYTES + i * DIR_ENTRY;
        out[base..base + 8].copy_from_slice(&name_hash(&t.name).to_le_bytes());
        out[base + 8..base + 12].copy_from_slice(&(t.kind as u32).to_le_bytes());
        out[base + 12..base + 16].copy_from_slice(&(t.dtype as u32).to_le_bytes());
        out[base + 16..base + 20].copy_from_slice(&offsets[i].to_le_bytes());
        out[base + 20..base + 28].copy_from_slice(&(t.payload.len() as u64).to_le_bytes());
        out[base + 28..base + 32].copy_from_slice(&t.shape[0].to_le_bytes());
        out[base + 32..base + 36].copy_from_slice(&t.shape[1].to_le_bytes());
        let (pr, pc) = pad_dims(t.shape[0] as usize, t.shape[1] as usize);
        {
            out[base + 36..base + 40].copy_from_slice(&(pr as u32).to_le_bytes());
            out[base + 40..base + 44].copy_from_slice(&(pc as u32).to_le_bytes());
        }
        let off = offsets[i] as usize;
        out[off..off + t.payload.len()].copy_from_slice(&t.payload);
    }
    let digest: [u8; 32] = Sha256::digest(&out[DATA_START..]).into();
    out[64..96].copy_from_slice(&digest);
    out
}

/// Serialize a full `.q4m4` image in memory with a clear §4.1 flags
/// word (the pre-profile entry point the Engram fixtures and examples
/// use).
///
/// # Panics
/// Panics if a payload length disagrees with its shape/dtype tiles.
#[must_use]
pub fn write_q4m4_bytes(config: &kestrel_core::ModelConfig, tensors: &[Q4m4Tensor]) -> Vec<u8> {
    write_q4m4_bytes_flags(config, tensors, 0)
}

pub(crate) fn kind_from_u32(v: u32) -> Result<TensorKind, ConversionError> {
    Ok(match v {
        0 => TensorKind::Dense,
        1 => TensorKind::RoutedExpert,
        2 => TensorKind::SharedExpert,
        3 => TensorKind::Router,
        4 => TensorKind::LmHead,
        5 => TensorKind::GdnProj,
        6 => TensorKind::QsaProj,
        7 => TensorKind::Mtp,
        8 => TensorKind::Engram,
        9 => TensorKind::Other,
        _ => return Err(ConversionError::InvalidData),
    })
}

/// Parse and verify a `.q4m4` image (magic + payload SHA-256).
///
/// # Panics
/// Fixed-size `try_into().unwrap()` calls are guarded by the length
/// checks above them; malformed input returns errors instead.
///
/// # Errors
/// [`ConversionError::InvalidData`] on truncation, bad magic, unknown
/// dtype/kind, or checksum mismatch.
pub fn parse_q4m4(
    bytes: &[u8],
) -> Result<(kestrel_core::ModelConfig, Vec<LoadedTensor>), ConversionError> {
    if bytes.len() < HEADER_BYTES || bytes[0..8] != Q4M4_MAGIC {
        return Err(ConversionError::InvalidData);
    }
    if u32::from_le_bytes(bytes[8..12].try_into().unwrap()) != 1 {
        return Err(ConversionError::InvalidData);
    }
    let n_tensors = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
    if bytes.len() < HEADER_BYTES + n_tensors * DIR_ENTRY {
        return Err(ConversionError::InvalidData);
    }
    let stored: [u8; 32] = bytes[64..96].try_into().unwrap();
    let actual: [u8; 32] = Sha256::digest(&bytes[DATA_START.min(bytes.len())..]).into();
    if bytes.len() >= DATA_START && stored != actual {
        return Err(ConversionError::InvalidData);
    }
    let mut cfg_bytes = [0u8; 512];
    cfg_bytes.copy_from_slice(&bytes[128..640]);
    let config = kestrel_core::ModelConfig::from_section_bytes(&cfg_bytes);
    let mut loaded = Vec::new();
    for i in 0..n_tensors {
        let base = HEADER_BYTES + i * DIR_ENTRY;
        let hash = u64::from_le_bytes(bytes[base..base + 8].try_into().unwrap());
        let kind = kind_from_u32(u32::from_le_bytes(
            bytes[base + 8..base + 12].try_into().unwrap(),
        ))?;
        let dtype = Dtype::from_u32(u32::from_le_bytes(
            bytes[base + 12..base + 16].try_into().unwrap(),
        ))
        .ok_or(ConversionError::InvalidData)?;
        let off = u32::from_le_bytes(bytes[base + 16..base + 20].try_into().unwrap()) as usize;
        let len = usize::try_from(u64::from_le_bytes(
            bytes[base + 20..base + 28].try_into().unwrap(),
        ))
        .unwrap_or(usize::MAX);
        let rows = u32::from_le_bytes(bytes[base + 28..base + 32].try_into().unwrap()) as usize;
        let cols = u32::from_le_bytes(bytes[base + 32..base + 36].try_into().unwrap()) as usize;
        if off.checked_add(len).is_none_or(|e| e > bytes.len()) {
            return Err(ConversionError::InvalidData);
        }
        let data = dequantize_matrix(&bytes[off..off + len], rows, cols, dtype);
        loaded.push(LoadedTensor {
            name_hash: hash,
            kind,
            dtype,
            tensor: WeightTensor {
                data,
                shape: vec![rows, cols],
                transposed: false,
            },
        });
    }
    Ok((config, loaded))
}

// ---------- SafeTensors (F32/F16/BF16 subset) ----------

/// Parse a `SafeTensors` image into `(name, tensor)` pairs (header order).
///
/// # Panics
/// Fixed-size `try_into().unwrap()` calls are guarded by the length
/// checks above them; malformed input returns errors instead.
///
/// # Errors
/// [`ConversionError::InvalidData`] on malformed headers/offsets or
/// unsupported element dtypes.
pub fn parse_safetensors(bytes: &[u8]) -> Result<Vec<(String, WeightTensor)>, ConversionError> {
    if bytes.len() < 8 {
        return Err(ConversionError::InvalidData);
    }
    let hlen =
        usize::try_from(u64::from_le_bytes(bytes[0..8].try_into().unwrap())).unwrap_or(usize::MAX);
    if bytes.len() < 8 + hlen {
        return Err(ConversionError::InvalidData);
    }
    let header: serde_json::Value =
        serde_json::from_slice(&bytes[8..8 + hlen]).map_err(|_| ConversionError::InvalidData)?;
    let obj = header.as_object().ok_or(ConversionError::InvalidData)?;
    let mut names: Vec<String> = obj
        .keys()
        .filter(|k| *k != "__metadata__")
        .cloned()
        .collect();
    names.sort();
    let mut out = Vec::new();
    for name in names {
        let meta = &obj[name.as_str()];
        let dtype = meta["dtype"].as_str().ok_or(ConversionError::InvalidData)?;
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or(ConversionError::InvalidData)?
            .iter()
            .map(|v| usize::try_from(v.as_u64().unwrap_or(0)).unwrap_or(usize::MAX))
            .collect();
        let offs = meta["data_offsets"]
            .as_array()
            .ok_or(ConversionError::InvalidData)?;
        let (start, end) = (
            usize::try_from(offs[0].as_u64().ok_or(ConversionError::InvalidData)?)
                .unwrap_or(usize::MAX),
            usize::try_from(offs[1].as_u64().ok_or(ConversionError::InvalidData)?)
                .unwrap_or(usize::MAX),
        );
        let buf_start = 8 + hlen;
        if buf_start + end > bytes.len() || end < start {
            return Err(ConversionError::InvalidData);
        }
        let raw = &bytes[buf_start + start..buf_start + end];
        let n: usize = shape.iter().product::<usize>().max(1);
        let mut data = Vec::with_capacity(n);
        match dtype {
            "F32" => {
                if raw.len() < n * 4 {
                    return Err(ConversionError::InvalidData);
                }
                for i in 0..n {
                    data.push(f32::from_le_bytes(
                        raw[i * 4..i * 4 + 4].try_into().unwrap(),
                    ));
                }
            }
            "F16" => {
                if raw.len() < n * 2 {
                    return Err(ConversionError::InvalidData);
                }
                for i in 0..n {
                    data.push(f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])));
                }
            }
            "BF16" => {
                if raw.len() < n * 2 {
                    return Err(ConversionError::InvalidData);
                }
                for i in 0..n {
                    let bits = u32::from(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]])) << 16;
                    data.push(f32::from_bits(bits));
                }
            }
            _ => return Err(ConversionError::UnsupportedFormat),
        }
        out.push((
            name,
            WeightTensor {
                data,
                shape,
                transposed: false,
            },
        ));
    }
    Ok(out)
}

/// Write tensors as a `SafeTensors` `F32` image.
///
/// # Panics
/// Panics if a tensor's data length disagrees with its shape product.
#[must_use]
pub fn write_safetensors(tensors: &[(String, WeightTensor)]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut buffer: Vec<u8> = Vec::new();
    for (name, tensor) in tensors {
        let start = buffer.len();
        for x in &tensor.data {
            buffer.extend_from_slice(&x.to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [start, buffer.len()],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut out = Vec::new();
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&buffer);
    out
}

// ---------- Public API ----------

/// Convert weights between container formats.
///
/// - `Safe → Kestrel`: parse `SafeTensors`, quantize every 2-D tensor at
///   `Q4A64` into a `.q4m4` (spec-default `ModelConfig` in the header).
/// - `Kestrel → Safe`: parse `.q4m4`, dequantize, emit `SafeTensors`
///   (names become `t0,t1,…` — the `.q4m4` directory stores `hashes`).
/// - `Kestrel → Kestrel`: validated canonical re-emit.
/// - `Onnx`/`TensorFlow` (either side): [`ConversionError::UnsupportedFormat`].
///
/// # Errors
/// Propagates parse errors as [`ConversionError::InvalidData`].
pub fn convert_weights(
    source: &[u8],
    from_format: WeightFormat,
    to_format: WeightFormat,
) -> Result<Vec<u8>, ConversionError> {
    match (from_format, to_format) {
        (WeightFormat::Onnx | WeightFormat::TensorFlow, _)
        | (_, WeightFormat::Onnx | WeightFormat::TensorFlow) => {
            Err(ConversionError::UnsupportedFormat)
        }
        (WeightFormat::Safe, WeightFormat::Kestrel) => {
            let tensors = parse_safetensors(source)?;
            let mut q_tensors = Vec::new();
            for (name, tensor) in &tensors {
                let (rows, cols) = match tensor.shape.as_slice() {
                    [r, c] => (*r, *c),
                    _ => return Err(ConversionError::ShapeMismatch),
                };
                q_tensors.push(Q4m4Tensor {
                    name: name.clone(),
                    kind: TensorKind::Dense,
                    dtype: Dtype::Q4A64,
                    shape: [
                        u32::try_from(rows).unwrap_or(u32::MAX),
                        u32::try_from(cols).unwrap_or(u32::MAX),
                    ],
                    payload: quantize_matrix(&tensor.data, rows, cols, Dtype::Q4A64),
                });
            }
            Ok(write_q4m4_bytes(
                &kestrel_core::ModelConfig::default(),
                &q_tensors,
            ))
        }
        (WeightFormat::Kestrel, WeightFormat::Safe) => {
            let (_cfg, loaded) = parse_q4m4(source)?;
            let named: Vec<(String, WeightTensor)> = loaded
                .into_iter()
                .enumerate()
                .map(|(i, l)| (format!("t{i}"), l.tensor))
                .collect();
            Ok(write_safetensors(&named))
        }
        (WeightFormat::Kestrel, WeightFormat::Kestrel) => {
            let (cfg, loaded) = parse_q4m4(source)?;
            let mut q_tensors = Vec::new();
            for l in &loaded {
                let (rows, cols) = (l.tensor.shape[0], l.tensor.shape[1]);
                q_tensors.push(Q4m4Tensor {
                    name: format!("{}", l.name_hash),
                    kind: l.kind,
                    dtype: l.dtype,
                    shape: [
                        u32::try_from(rows).unwrap_or(u32::MAX),
                        u32::try_from(cols).unwrap_or(u32::MAX),
                    ],
                    payload: quantize_matrix(&l.tensor.data, rows, cols, l.dtype),
                });
            }
            Ok(write_q4m4_bytes(&cfg, &q_tensors))
        }
        (WeightFormat::Safe, WeightFormat::Safe) => {
            let tensors = parse_safetensors(source)?;
            Ok(write_safetensors(&tensors))
        }
    }
}

/// Load weights from `path`. For `.q4m4` returns the *first* tensor
/// (directory order); use [`load_all_weights`] for everything.
///
/// # Errors
/// [`ConversionError::UnsupportedFormat`] for Onnx/TensorFlow;
/// [`ConversionError::IoError`] on filesystem failures.
pub fn load_weights(path: &str, format: WeightFormat) -> Result<WeightTensor, ConversionError> {
    match format {
        WeightFormat::Kestrel => {
            let bytes = std::fs::read(path)?;
            let (_cfg, loaded) = parse_q4m4(&bytes)?;
            loaded
                .into_iter()
                .next()
                .map(|l| l.tensor)
                .ok_or(ConversionError::InvalidData)
        }
        WeightFormat::Safe => {
            let bytes = std::fs::read(path)?;
            let tensors = parse_safetensors(&bytes)?;
            tensors
                .into_iter()
                .next()
                .map(|(_, t)| t)
                .ok_or(ConversionError::InvalidData)
        }
        WeightFormat::Onnx | WeightFormat::TensorFlow => Err(ConversionError::UnsupportedFormat),
    }
}

/// Load every tensor from a `.q4m4` path (dequantized).
///
/// # Errors
/// See [`parse_q4m4`].
pub fn load_all_weights(
    path: &str,
) -> Result<(kestrel_core::ModelConfig, Vec<LoadedTensor>), ConversionError> {
    let bytes = std::fs::read(path)?;
    parse_q4m4(&bytes)
}

/// Save one tensor to `path` in `format` (`.q4m4` uses `Q4A64` named
/// `weight` with spec-default config; `SafeTensors` writes `F32` `weight`).
///
/// # Errors
/// [`ConversionError::UnsupportedFormat`] for Onnx/TensorFlow;
/// [`ConversionError::ShapeMismatch`] for non-2D `.q4m4` tensors.
pub fn save_weights(
    tensor: &WeightTensor,
    path: &str,
    format: WeightFormat,
) -> Result<(), ConversionError> {
    match format {
        WeightFormat::Kestrel => {
            let (rows, cols) = match tensor.shape.as_slice() {
                [r, c] => (*r, *c),
                _ => return Err(ConversionError::ShapeMismatch),
            };
            let bytes = write_q4m4_bytes(
                &kestrel_core::ModelConfig::default(),
                &[Q4m4Tensor {
                    name: "weight".to_string(),
                    kind: TensorKind::Dense,
                    dtype: Dtype::Q4A64,
                    shape: [
                        u32::try_from(rows).unwrap_or(u32::MAX),
                        u32::try_from(cols).unwrap_or(u32::MAX),
                    ],
                    payload: quantize_matrix(&tensor.data, rows, cols, Dtype::Q4A64),
                }],
            );
            std::fs::write(path, bytes)?;
            Ok(())
        }
        WeightFormat::Safe => {
            let bytes = write_safetensors(&[("weight".to_string(), tensor.clone())]);
            std::fs::write(path, bytes)?;
            Ok(())
        }
        WeightFormat::Onnx | WeightFormat::TensorFlow => Err(ConversionError::UnsupportedFormat),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i % 251) as f32 - 125.0) / 37.0).collect()
    }

    /// Independent f64 affine decode of a stored tile: the reference the
    /// plan's Days 1–3 exit gate pins ("dequant bit-exact vs f64 ref").
    /// Decodes raw codes and half-precision scales from the tile bytes
    /// with no f32 intermediate, so `dequantize_tile` output must equal
    /// `ref as f32` bit-for-bit.
    fn f64_dequant_reference(bytes: &[u8], dtype: Dtype) -> Vec<f64> {
        let mut out = vec![0.0f64; 2048];
        match dtype {
            Dtype::Q4A64 | Dtype::Q4A32 => {
                let group = if dtype == Dtype::Q4A64 { 64 } else { 32 };
                let groups_per_row = 256 / group;
                for r in 0..8 {
                    for g in 0..groups_per_row {
                        let (d, m) = get_half2(&bytes[1024 + (r * groups_per_row + g) * 4..]);
                        for i in 0..group {
                            let k = g * group + i;
                            let (byte, shift) = q4_nibble_slot(r, k);
                            let code = u32::from((bytes[byte] >> shift) & 0x0f);
                            out[r * 256 + k] = f64::from(d) * f64::from(code) + f64::from(m);
                        }
                    }
                }
            }
            Dtype::Q8A32 => {
                for r in 0..8 {
                    for g in 0..8 {
                        let s = f16_to_f32(u16::from_le_bytes([
                            bytes[2048 + (r * 8 + g) * 2],
                            bytes[2048 + (r * 8 + g) * 2 + 1],
                        ]));
                        for i in 0..32 {
                            let q = i8::from_le_bytes([bytes[r * 256 + g * 32 + i]]);
                            out[r * 256 + g * 32 + i] = f64::from(q) * f64::from(s);
                        }
                    }
                }
            }
            Dtype::Q3A64 => {
                for r in 0..8 {
                    for g in 0..4 {
                        let (d, m) = get_half2(&bytes[768 + (r * 4 + g) * 4..]);
                        for i in 0..64 {
                            let w = r * 256 + g * 64 + i;
                            let lo = u32::from((bytes[w / 4] >> ((w % 4) * 2)) & 3);
                            let hi = u32::from((bytes[512 + w / 8] >> (w % 8)) & 1);
                            out[w] = f64::from(d) * f64::from(lo | (hi << 2)) + f64::from(m);
                        }
                    }
                }
            }
            Dtype::F16 => {
                for i in 0..2048 {
                    out[i] = f64::from(f16_to_f32(u16::from_le_bytes([
                        bytes[i * 2],
                        bytes[i * 2 + 1],
                    ])));
                }
            }
            Dtype::Q6A256 => {
                for r in 0..8 {
                    let base = r * 196;
                    let (d, m) = get_half2(&bytes[base + 192..]);
                    let mut acc: u64 = 0;
                    let mut nbits: u32 = 0;
                    let mut pos = base;
                    for k in 0..256 {
                        while nbits < 6 {
                            acc |= u64::from(bytes[pos]) << nbits;
                            pos += 1;
                            nbits += 8;
                        }
                        let code = u32::try_from(acc & 0x3f).unwrap_or(63);
                        acc >>= 6;
                        nbits -= 6;
                        out[r * 256 + k] = f64::from(d) * f64::from(code) + f64::from(m);
                    }
                }
            }
        }
        out
    }

    /// Plan gate (`docs/ARCHITECTURE.md` §12, Days 1–3): "dequant
    /// bit-exact vs f64 ref". Every dequantized weight must be the f32
    /// rounding of the exact affine decode `d·q + m` in f64 — never an
    /// f32-intermediate approximation of it.
    #[test]
    fn dequant_bit_exact_vs_f64_reference() {
        let tile: Vec<f32> = (0..2048)
            .map(|i| ((i * 37) % 251) as f32 / 8.0 - 15.0)
            .collect();
        for dtype in [
            Dtype::Q4A64,
            Dtype::Q4A32,
            Dtype::Q8A32,
            Dtype::Q3A64,
            Dtype::Q6A256,
            Dtype::F16,
        ] {
            let bytes = quantize_tile(&tile, dtype);
            let refs = f64_dequant_reference(&bytes, dtype);
            let got = dequantize_tile(&bytes, dtype);
            for (i, (g, r)) in got.iter().zip(&refs).enumerate() {
                let exact = *r as f32;
                assert_eq!(*g, exact, "{dtype:?}[{i}]: {g} vs f64 ref {r}");
            }
        }
    }

    #[test]
    fn f16_round_trip_dyadic() {
        for v in [0.0f32, 1.0, -2.5, 0.375, 1536.0, -(1.0f32 / 16_384.0)] {
            let back = f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() < 1e-6 * v.abs().max(1.0), "{v} -> {back}");
        }
    }

    #[test]
    fn tile_codecs_round_trip_bounded() {
        let tile = ramp(2048);
        for dtype in [
            Dtype::Q4A64,
            Dtype::Q4A32,
            Dtype::Q8A32,
            Dtype::Q3A64,
            Dtype::Q6A256,
        ] {
            let bytes = quantize_tile(&tile, dtype);
            assert_eq!(bytes.len(), dtype.tile_bytes(), "{dtype:?}");
            let back = dequantize_tile(&bytes, dtype);
            let tol = match dtype {
                Dtype::Q8A32 => 0.1,
                Dtype::Q3A64 => 2.5,
                _ => 1.2,
            };
            for (a, b) in tile.iter().zip(&back) {
                assert!((a - b).abs() <= tol, "{dtype:?}: {a} vs {b}");
            }
        }
        let t16: Vec<f32> = (0..2048).map(|i| (i % 16) as f32 * 0.25 - 2.0).collect();
        assert_eq!(
            dequantize_tile(&quantize_tile(&t16, Dtype::F16), Dtype::F16),
            t16
        );
    }

    #[test]
    fn matrix_and_gemv() {
        let (rows, cols) = (16usize, 300usize);
        let w = ramp(rows * cols);
        let x: Vec<f32> = (0..cols).map(|i| (i % 7) as f32 * 0.1).collect();
        let bytes = quantize_matrix(&w, rows, cols, Dtype::Q4A64);
        assert_eq!(bytes.len(), tiled_bytes(rows, cols, Dtype::Q4A64));
        let y = gemv_tiled(&bytes, rows, cols, Dtype::Q4A64, &x);
        let expect: Vec<f32> = (0..rows)
            .map(|r| {
                w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| a * b)
                    .sum()
            })
            .collect();
        for (a, b) in y.iter().zip(&expect) {
            assert!((a - b).abs() < 2.0, "{a} vs {b}");
        }
    }

    #[test]
    fn q4m4_round_trip_and_checksum() {
        let cfg = kestrel_core::ModelConfig::for_test();
        let w = ramp(8 * 256);
        let bytes = write_q4m4_bytes(
            &cfg,
            &[Q4m4Tensor {
                name: "layers.0.mlp.gate".to_string(),
                kind: TensorKind::Dense,
                dtype: Dtype::Q4A64,
                shape: [8, 256],
                payload: quantize_matrix(&w, 8, 256, Dtype::Q4A64),
            }],
        );
        assert_eq!(&bytes[0..8], &Q4M4_MAGIC);
        let (parsed_cfg, loaded) = parse_q4m4(&bytes).unwrap();
        assert_eq!(parsed_cfg, cfg);
        assert_eq!(loaded[0].name_hash, name_hash("layers.0.mlp.gate"));
        assert_eq!(loaded[0].tensor.shape, vec![8, 256]);
        for (a, b) in w.iter().zip(&loaded[0].tensor.data) {
            assert!((a - b).abs() <= 1.2);
        }
        let mut corrupt = bytes.clone();
        corrupt[20_000] ^= 0x55;
        assert!(parse_q4m4(&corrupt).is_err());
    }

    #[test]
    fn safetensors_and_convert_round_trip() {
        let w = ramp(8 * 256);
        let tensor = WeightTensor {
            data: w.clone(),
            shape: vec![8, 256],
            transposed: false,
        };
        let st = write_safetensors(&[("w".to_string(), tensor)]);
        let parsed = parse_safetensors(&st).unwrap();
        assert_eq!(parsed[0].1.data, w);
        let q4 = convert_weights(&st, WeightFormat::Safe, WeightFormat::Kestrel).unwrap();
        let back_st = convert_weights(&q4, WeightFormat::Kestrel, WeightFormat::Safe).unwrap();
        let back = parse_safetensors(&back_st).unwrap();
        assert_eq!(back.len(), 1);
        for (a, b) in w.iter().zip(&back[0].1.data) {
            assert!((a - b).abs() <= 1.2);
        }
        assert!(matches!(
            convert_weights(&st, WeightFormat::Onnx, WeightFormat::Kestrel),
            Err(ConversionError::UnsupportedFormat)
        ));
    }

    #[test]
    fn solver_upgrades_within_budget() {
        let tensors = vec![
            SolverTensor {
                kind: TensorKind::LmHead,
                rows: 256,
                cols: 256,
            },
            SolverTensor {
                kind: TensorKind::Dense,
                rows: 256,
                cols: 256,
            },
            SolverTensor {
                kind: TensorKind::RoutedExpert,
                rows: 256,
                cols: 256,
            },
        ];
        let base = tiled_bytes(256, 256, Dtype::Q4A64) * 3;
        let delta = tiled_bytes(256, 256, Dtype::Q4A32) - tiled_bytes(256, 256, Dtype::Q4A64);
        let chosen = solve_precision(&tensors, base + delta, false);
        assert_eq!(chosen, vec![Dtype::Q4A32, Dtype::Q4A64, Dtype::Q4A64]);
        let turbo = solve_precision(&tensors, usize::MAX, true);
        assert_eq!(turbo[2], Dtype::Q3A64);
    }

    #[test]
    fn save_load_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("kestrel-convert-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.q4m4");
        let tensor = WeightTensor {
            data: ramp(8 * 256),
            shape: vec![8, 256],
            transposed: false,
        };
        save_weights(&tensor, path.to_str().unwrap(), WeightFormat::Kestrel).unwrap();
        let loaded = load_weights(path.to_str().unwrap(), WeightFormat::Kestrel).unwrap();
        assert_eq!(loaded.shape, vec![8, 256]);
        assert!(matches!(
            load_weights("/nonexistent/w.bin", WeightFormat::Kestrel),
            Err(ConversionError::IoError(_))
        ));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
