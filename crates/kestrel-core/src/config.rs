//! `ModelConfig`: every geometry value the engine is specialized by
//! (ARCHITECTURE §0.3, §4.1). All `↩` assumed values live here with the
//! spec defaults; the converter/daemon override them from the real
//! `config.json` without changing any architecture.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Complete model geometry. Field order matches the `.q4m4` 128-byte
/// header layout in §4.1 (plus extension fields serialized after it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelConfig {
    pub d_model: usize,
    pub vocab: usize,
    pub n_layers: usize,
    pub n_gdn_layers: usize,
    pub n_qsa_layers: usize,
    /// Bitmask of QSA layer ids (spec: layers {3,7,…,39}).
    pub qsa_layer_mask: u64,
    pub gdn_v_heads: usize,
    pub gdn_qk_heads: usize,
    pub gdn_head_dim: usize,
    pub qsa_heads: usize,
    pub qsa_kv_heads: usize,
    pub qsa_head_dim: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub expert_inter: usize,
    pub rope_theta: f32,
    pub engram_rows: usize,
    pub engram_dim: usize,
    pub engram_r: usize,
    pub mtp_kmax: usize,
    pub max_context: usize,
    /// Tokens per KV page (§3: 64-token pages).
    pub page_tokens: usize,
    /// §5.5 dense-attention A/B flag (R7): when `true`, QSA layers
    /// attend every committed page instead of the §5.5 top-8 block
    /// select. Sparse stays the default — the flag ships default-on
    /// only if the §12 Days 27–28 eval's quality gate passes with ≥3 %
    /// gain, so the eval bench (`qsa_eval`) is its measurement.
    pub dense_attention: bool,
    /// §8.3 `gdn_state=f16` flag: when `true`, the committed GDN state
    /// store rounds through f16 halves (compute accumulates f32; the
    /// recurrence is untouched). Halves the state block the §8.5
    /// snapshots persist and the ping-pong store holds (the plan's
    /// −0.063 GB, ≈3 %); ships off by default, gated on the Days 27–28
    /// long-context drift evaluation.
    pub gdn_state_f16: bool,
}

/// Errors from [`ModelConfig::from_json_str`] / validation.
#[derive(Debug)]
pub enum ConfigError {
    Invalid(String),
    Json(serde_json::Error),
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ConfigError::Invalid(m) => write!(f, "invalid model config: {m}"),
            ConfigError::Json(e) => write!(f, "model config JSON: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl Default for ModelConfig {
    /// Spec `↩` working dimensions (§0.3).
    fn default() -> Self {
        let mut mask = 0u64;
        let mut layer = 3usize;
        while layer < 40 {
            mask |= 1u64 << layer;
            layer += 4;
        }
        Self {
            d_model: 2048,
            vocab: 151_936,
            n_layers: 40,
            n_gdn_layers: 30,
            n_qsa_layers: 10,
            qsa_layer_mask: mask,
            gdn_v_heads: 32,
            gdn_qk_heads: 16,
            gdn_head_dim: 128,
            qsa_heads: 16,
            qsa_kv_heads: 4,
            qsa_head_dim: 128,
            n_experts: 256,
            top_k: 8,
            expert_inter: 512,
            rope_theta: 1_000_000.0,
            engram_rows: 10_000_000,
            engram_dim: 2048,
            engram_r: 8,
            mtp_kmax: 3,
            max_context: 131_072,
            page_tokens: 64,
            dense_attention: false,
            gdn_state_f16: false,
        }
    }
}

impl ModelConfig {
    /// Tiny geometry for tests and the CPU reference model.
    #[must_use]
    pub fn for_test() -> Self {
        Self {
            d_model: 64,
            vocab: 512,
            n_layers: 4,
            n_gdn_layers: 3,
            n_qsa_layers: 1,
            qsa_layer_mask: 1u64 << 3,
            gdn_v_heads: 4,
            gdn_qk_heads: 2,
            gdn_head_dim: 16,
            qsa_heads: 4,
            qsa_kv_heads: 2,
            qsa_head_dim: 16,
            n_experts: 8,
            top_k: 2,
            expert_inter: 32,
            rope_theta: 10_000.0,
            engram_rows: 1024,
            engram_dim: 64,
            engram_r: 2,
            mtp_kmax: 1,
            max_context: 4096,
            page_tokens: 64,
            dense_attention: false,
            gdn_state_f16: false,
        }
    }

    /// Parse a `config.json`-shaped document (missing fields keep
    /// defaults, so a partial real-world config still loads).
    ///
    /// # Errors
    /// Returns [`ConfigError::Json`] on malformed JSON or
    /// [`ConfigError::Invalid`] when the merged values fail `validate`.
    pub fn from_json_str(text: &str) -> Result<Self, ConfigError> {
        let cfg: ModelConfig = serde_json::from_str(text).map_err(ConfigError::Json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Structural validation: layer split, mask popcount, divisibility.
    ///
    /// # Errors
    /// Returns [`ConfigError::Invalid`] describing the first violation.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let bad = |m: &str| Err(ConfigError::Invalid(m.to_string()));
        if self.n_gdn_layers + self.n_qsa_layers != self.n_layers {
            return bad("gdn + qsa layer counts must equal n_layers");
        }
        if self.qsa_layer_mask.count_ones() as usize != self.n_qsa_layers {
            return bad("qsa_layer_mask popcount must equal n_qsa_layers");
        }
        if self.qsa_layer_mask >> self.n_layers != 0 && self.n_layers < 64 {
            return bad("qsa_layer_mask has bits past n_layers");
        }
        if self.d_model == 0 || self.vocab == 0 || self.gdn_head_dim == 0 {
            return bad("d_model/vocab/gdn_head_dim must be non-zero");
        }
        if !self.gdn_v_heads.is_multiple_of(self.gdn_qk_heads.max(1)) {
            return bad("gdn_v_heads must be a multiple of gdn_qk_heads");
        }
        if !self.qsa_heads.is_multiple_of(self.qsa_kv_heads.max(1)) {
            return bad("qsa_heads must be a multiple of qsa_kv_heads");
        }
        if self.top_k == 0 || self.top_k > self.n_experts {
            return bad("top_k must be within 1..=n_experts");
        }
        if self.page_tokens == 0 {
            return bad("page_tokens must be non-zero");
        }
        Ok(())
    }

    /// QSA layer ids derived from the mask, ascending.
    #[must_use]
    pub fn qsa_layer_ids(&self) -> Vec<usize> {
        (0..self.n_layers)
            .filter(|&l| self.is_qsa_layer(l))
            .collect()
    }

    /// Whether `layer` is a QSA (attention) layer.
    #[must_use]
    pub fn is_qsa_layer(&self, layer: usize) -> bool {
        layer < 64 && (self.qsa_layer_mask >> layer) & 1 == 1
    }

    /// GDN state elements per layer: `v_heads × d × d` (2 MiB at spec dims).
    #[must_use]
    pub fn gdn_elems_per_layer(&self) -> usize {
        self.gdn_v_heads * self.gdn_head_dim * self.gdn_head_dim
    }

    /// Total GDN state bytes across layers.
    #[must_use]
    pub fn gdn_state_bytes(&self) -> usize {
        self.gdn_elems_per_layer() * self.n_gdn_layers * core::mem::size_of::<f32>()
    }

    /// KV elements per token per QSA layer (K and V).
    #[must_use]
    pub fn kv_elems_per_token_layer(&self) -> usize {
        2 * self.qsa_kv_heads * self.qsa_head_dim
    }

    /// Canonical SHA-256 config hash (snapshot invalidation, §4.1).
    #[must_use]
    pub fn config_hash(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.d_model.to_le_bytes());
        h.update(self.vocab.to_le_bytes());
        h.update(self.n_layers.to_le_bytes());
        h.update(self.n_gdn_layers.to_le_bytes());
        h.update(self.n_qsa_layers.to_le_bytes());
        h.update(self.qsa_layer_mask.to_le_bytes());
        h.update(self.gdn_v_heads.to_le_bytes());
        h.update(self.gdn_qk_heads.to_le_bytes());
        h.update(self.gdn_head_dim.to_le_bytes());
        h.update(self.qsa_heads.to_le_bytes());
        h.update(self.qsa_kv_heads.to_le_bytes());
        h.update(self.qsa_head_dim.to_le_bytes());
        h.update(self.n_experts.to_le_bytes());
        h.update(self.top_k.to_le_bytes());
        h.update(self.expert_inter.to_le_bytes());
        h.update(self.rope_theta.to_bits().to_le_bytes());
        h.update(self.engram_rows.to_le_bytes());
        h.update(self.engram_dim.to_le_bytes());
        h.update(self.engram_r.to_le_bytes());
        h.update(self.mtp_kmax.to_le_bytes());
        h.update(self.max_context.to_le_bytes());
        h.update(self.page_tokens.to_le_bytes());
        // The attention mode changes which KV pages inform the outputs,
        // so a snapshot captured under one mode must not restore under
        // the other (§4.1 "invalidates snapshots on mismatch").
        h.update([u8::from(self.dense_attention)]);
        h.update([u8::from(self.gdn_state_f16)]);
        h.finalize().into()
    }

    /// Serialize the leading fields into the 512-byte `.q4m4` config
    /// section (§4.1: `d_model, n_layers, hybrid mask u64, n_experts,
    /// top_k, GDN geometry, rope θ, vocab, engram geometry + salts,
    /// MTP K_max`), little-endian, zero-padded.
    #[must_use]
    pub fn to_section_bytes(&self) -> [u8; 512] {
        let mut b = [0u8; 512];
        let mut put64 = |off: usize, v: u64| b[off..off + 8].copy_from_slice(&v.to_le_bytes());
        put64(0, self.d_model as u64);
        put64(8, self.n_layers as u64);
        put64(16, self.qsa_layer_mask);
        put64(24, self.n_experts as u64);
        put64(32, self.top_k as u64);
        put64(40, self.gdn_v_heads as u64);
        put64(48, self.gdn_qk_heads as u64);
        put64(56, self.gdn_head_dim as u64);
        // rope_theta stored as native f32 bits for exact round-trip.
        put64(64, u64::from(self.rope_theta.to_bits()));
        put64(72, self.vocab as u64);
        put64(80, self.engram_rows as u64);
        put64(88, self.engram_dim as u64);
        put64(96, self.engram_r as u64);
        put64(104, self.mtp_kmax as u64);
        put64(112, self.n_gdn_layers as u64);
        put64(120, self.n_qsa_layers as u64);
        put64(128, self.qsa_heads as u64);
        put64(136, self.qsa_kv_heads as u64);
        put64(144, self.qsa_head_dim as u64);
        put64(152, self.expert_inter as u64);
        put64(160, self.max_context as u64);
        put64(168, self.page_tokens as u64);
        b[176] = u8::from(self.dense_attention);
        b[177] = u8::from(self.gdn_state_f16);
        b
    }

    /// Inverse of [`ModelConfig::to_section_bytes`]; fields not in the
    /// section keep their spec defaults.
    ///
    /// # Panics
    /// The `try_into().unwrap()` calls cannot fire: every slice is a
    /// fixed 8-byte window into the 512-byte section.
    #[must_use]
    pub fn from_section_bytes(b: &[u8; 512]) -> Self {
        let get = |off: usize| {
            usize::try_from(u64::from_le_bytes(b[off..off + 8].try_into().unwrap()))
                .unwrap_or(usize::MAX)
        };
        let rope_theta = f32::from_bits(
            u32::try_from(u64::from_le_bytes(b[64..72].try_into().unwrap())).unwrap_or(0),
        );
        Self {
            d_model: get(0),
            n_layers: get(8),
            qsa_layer_mask: u64::from_le_bytes(b[16..24].try_into().unwrap()),
            n_experts: get(24),
            top_k: get(32),
            gdn_v_heads: get(40),
            gdn_qk_heads: get(48),
            gdn_head_dim: get(56),
            rope_theta,
            vocab: get(72),
            engram_rows: get(80),
            engram_dim: get(88),
            engram_r: get(96),
            mtp_kmax: get(104),
            n_gdn_layers: get(112),
            n_qsa_layers: get(120),
            qsa_heads: get(128),
            qsa_kv_heads: get(136),
            qsa_head_dim: get(144),
            expert_inter: get(152),
            max_context: get(160),
            page_tokens: get(168),
            dense_attention: b[176] != 0,
            gdn_state_f16: b[177] != 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_defaults_match_section_0_3() {
        let c = ModelConfig::default();
        assert_eq!((c.d_model, c.vocab, c.n_layers), (2048, 151_936, 40));
        assert_eq!((c.n_gdn_layers, c.n_qsa_layers), (30, 10));
        assert_eq!(
            c.qsa_layer_ids(),
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
        );
        assert_eq!(c.gdn_elems_per_layer(), 32 * 128 * 128);
        assert_eq!(c.gdn_state_bytes(), 30 * 2 * 1024 * 1024);
        assert_eq!(c.kv_elems_per_token_layer(), 1024);
        c.validate().unwrap();
    }

    #[test]
    fn section_round_trip_and_json() {
        let c = ModelConfig::for_test();
        assert_eq!(ModelConfig::from_section_bytes(&c.to_section_bytes()), c);
        let json = serde_json::to_string(&c).unwrap();
        assert_eq!(ModelConfig::from_json_str(&json).unwrap(), c);
        // Partial config keeps defaults for missing fields.
        let partial = ModelConfig::from_json_str(r#"{"d_model":1024}"#).unwrap();
        assert_eq!(partial.d_model, 1024);
        assert_eq!(partial.vocab, 151_936);
    }

    #[test]
    fn validation_rejects_bad_geometry() {
        let mut c = ModelConfig::for_test();
        c.n_gdn_layers = 99;
        assert!(c.validate().is_err());
        let mut c = ModelConfig::for_test();
        c.qsa_layer_mask = 0;
        assert!(c.validate().is_err());
        assert!(ModelConfig::from_json_str("{not json").is_err());
    }

    #[test]
    fn hash_is_stable_and_sensitive() {
        let a = ModelConfig::default();
        let h = a.config_hash();
        assert_eq!(h, a.config_hash());
        let mut b = a.clone();
        b.vocab += 1;
        assert_ne!(h, b.config_hash());
    }
}
