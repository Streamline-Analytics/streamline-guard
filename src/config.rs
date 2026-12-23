use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_factor")]
    pub factor: f64,
    #[serde(default = "default_orig_max_pos")]
    pub original_max_position_embeddings: usize,
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f64,
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f64,
    #[serde(default = "default_mscale")]
    pub mscale: f64,
    #[serde(default = "default_mscale")]
    pub mscale_all_dim: f64,
    #[serde(default = "default_llama4_beta")]
    pub llama_4_scaling_beta: f64,
}

fn default_rope_type() -> String {
    "yarn".to_string()
}
fn default_rope_theta() -> f64 {
    5_000_000.0
}
fn default_factor() -> f64 {
    16.0
}
fn default_orig_max_pos() -> usize {
    16_384
}
fn default_beta_fast() -> f64 {
    32.0
}
fn default_beta_slow() -> f64 {
    1.0
}
fn default_mscale() -> f64 {
    1.0
}
fn default_llama4_beta() -> f64 {
    0.1
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_type: default_rope_type(),
            rope_theta: default_rope_theta(),
            factor: default_factor(),
            original_max_position_embeddings: default_orig_max_pos(),
            beta_fast: default_beta_fast(),
            beta_slow: default_beta_slow(),
            mscale: default_mscale(),
            mscale_all_dim: default_mscale(),
            llama_4_scaling_beta: default_llama4_beta(),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    #[serde(default)]
    pub is_causal: bool,
    #[serde(default = "default_mask_token_id")]
    pub mask_token_id: u32,
    #[serde(default = "default_state_end_token_id")]
    pub state_end_token_id: u32,
    #[serde(default)]
    pub rope_parameters: RopeParameters,
}

fn default_mask_token_id() -> u32 {
    100
}
fn default_state_end_token_id() -> u32 {
    101
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionLabels {
    pub choice: Vec<String>,
    pub score: Vec<String>,
    pub noul: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionTemperature {
    pub choice: f32,
    pub score: f32,
    pub noul: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecisionConfig {
    pub labels: DecisionLabels,
    pub temperature: DecisionTemperature,
    pub noul_options: Vec<String>,
    #[serde(default = "default_max_candidates")]
    pub max_candidates_per_read: usize,
    #[serde(default = "default_max_questions")]
    pub max_questions: usize,
    #[serde(default = "default_max_input_tokens")]
    pub max_input_tokens: usize,
    #[serde(default = "default_state_end_token_id")]
    pub state_end_token_id: u32,
    #[serde(default = "default_mask_token_id")]
    pub readout_token_id: u32,
}

fn default_max_candidates() -> usize {
    1024
}
fn default_max_questions() -> usize {
    512
}
fn default_max_input_tokens() -> usize {
    131_072
}

/// Safe temperature bounds preventing `1.0 / T` overflow into `Inf -> NaN`.
pub const MIN_TEMPERATURE: f32 = 1e-4;
pub const MAX_TEMPERATURE: f32 = 1e4;

pub fn validate_temperature(t: f32) -> Result<()> {
    if !t.is_finite() || !(MIN_TEMPERATURE..=MAX_TEMPERATURE).contains(&t) {
        bail!(
            "Invalid temperature {}: must be finite within {}..={}",
            t,
            MIN_TEMPERATURE,
            MAX_TEMPERATURE
        );
    }
    Ok(())
}

impl ModelConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("config.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.head_dim != 128 {
            bail!(
                "Unsupported head_dim {}: CUDA flash attention kernel is specialized for head_dim=128",
                self.head_dim
            );
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
        {
            bail!(
                "Invalid GQA head configuration: {} q heads / {} kv heads",
                self.num_attention_heads,
                self.num_key_value_heads
            );
        }
        if self.hidden_size == 0
            || self.intermediate_size == 0
            || self.num_hidden_layers == 0
            || self.vocab_size == 0
        {
            bail!("Invalid zero model dimension in config.json");
        }
        if self.hidden_size != self.num_attention_heads * self.head_dim {
            bail!(
                "hidden_size {} != num_attention_heads {} * head_dim {}",
                self.hidden_size,
                self.num_attention_heads,
                self.head_dim
            );
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            bail!("Invalid rms_norm_eps {}", self.rms_norm_eps);
        }
        if self.is_causal {
            bail!("Expected bidirectional attention (is_causal=false) for Nemotron Decision");
        }
        let rp = &self.rope_parameters;
        if rp.original_max_position_embeddings == 0
            || !rp.rope_theta.is_finite()
            || rp.rope_theta <= 1.0
            || !rp.factor.is_finite()
            || rp.factor <= 0.0
            || !rp.beta_fast.is_finite()
            || rp.beta_fast <= 0.0
            || !rp.beta_slow.is_finite()
            || rp.beta_slow <= 0.0
            || !rp.llama_4_scaling_beta.is_finite()
        {
            bail!("Invalid rope_parameters in config.json");
        }
        Ok(())
    }

    /// Compute YaRN inverse frequencies (`[head_dim / 2]`) and mscale factor
    /// matching HuggingFace / SGLang `Ministral3` / `NemotronForDecision`.
    pub fn compute_yarn_inv_freq(&self) -> (Vec<f32>, f32) {
        let rp = &self.rope_parameters;
        let dim = self.head_dim;
        let half = dim / 2;
        let base = rp.rope_theta;

        let pos_freqs: Vec<f64> = (0..half)
            .map(|i| base.powf((2 * i) as f64 / dim as f64))
            .collect();
        let inv_freq_extrapolation: Vec<f64> = pos_freqs.iter().map(|&f| 1.0 / f).collect();

        if rp.rope_type != "yarn" || (rp.factor - 1.0).abs() < 1e-6 {
            return (
                inv_freq_extrapolation.iter().map(|&x| x as f32).collect(),
                1.0,
            );
        }

        let inv_freq_interpolation: Vec<f64> =
            pos_freqs.iter().map(|&f| 1.0 / (rp.factor * f)).collect();

        let find_correction_dim = |num_rotations: f64| -> f64 {
            (dim as f64
                * (rp.original_max_position_embeddings as f64
                    / (num_rotations * 2.0 * std::f64::consts::PI))
                    .ln())
                / (2.0 * base.ln())
        };

        let low = find_correction_dim(rp.beta_fast).floor().max(0.0);
        let high = find_correction_dim(rp.beta_slow)
            .ceil()
            .min((dim - 1) as f64);
        let denom = if (high - low).abs() < 1e-6 {
            0.001
        } else {
            high - low
        };

        let mut inv_freq = Vec::with_capacity(half);
        for i in 0..half {
            let linear = ((i as f64) - low) / denom;
            let ramp = linear.clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            let freq = inv_freq_interpolation[i] * (1.0 - extrap_factor)
                + inv_freq_extrapolation[i] * extrap_factor;
            inv_freq.push(freq as f32);
        }

        let get_mscale = |scale: f64, mscale: f64| -> f64 {
            if scale <= 1.0 {
                1.0
            } else {
                0.1 * mscale * scale.ln() + 1.0
            }
        };
        let mscale =
            (get_mscale(rp.factor, rp.mscale) / get_mscale(rp.factor, rp.mscale_all_dim)) as f32;

        (inv_freq, mscale)
    }
}

impl DecisionConfig {
    pub fn load(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("decision.json");
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&raw)
            .with_context(|| format!("Failed to parse {}", path.display()))?;
        if cfg.noul_options.len() != 2 || cfg.labels.noul.len() != 2 {
            bail!("Invalid noul config in decision.json: expected exactly 2 options/labels");
        }
        if !cfg.noul_options.iter().any(|s| s == "true")
            || !cfg.noul_options.iter().any(|s| s == "false")
        {
            bail!("Invalid noul_options in decision.json: must contain both 'true' and 'false'");
        }
        if cfg.max_candidates_per_read == 0 || cfg.max_questions == 0 || cfg.max_input_tokens == 0 {
            bail!("Invalid zero limits in decision.json");
        }
        validate_temperature(cfg.temperature.choice)?;
        validate_temperature(cfg.temperature.score)?;
        validate_temperature(cfg.temperature.noul)?;
        Ok(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_mscale_is_one_for_equal_mscales() {
        let cfg = ModelConfig {
            hidden_size: 4096,
            intermediate_size: 14336,
            num_hidden_layers: 34,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            rms_norm_eps: 1e-5,
            vocab_size: 131072,
            is_causal: false,
            mask_token_id: 100,
            state_end_token_id: 101,
            rope_parameters: RopeParameters::default(),
        };
        assert!(cfg.validate().is_ok());
        let (inv_freq, mscale) = cfg.compute_yarn_inv_freq();
        assert_eq!(inv_freq.len(), 64);
        assert!((mscale - 1.0).abs() < 1e-6);
        assert!(inv_freq.iter().all(|v| v.is_finite() && *v > 0.0));
        for w in inv_freq.windows(2) {
            assert!(w[0] >= w[1], "inv_freq not monotonic: {} < {}", w[0], w[1]);
        }
    }

    #[test]
    fn temperature_rejects_extreme_values() {
        assert!(validate_temperature(1.0).is_ok());
        assert!(validate_temperature(1e-40).is_err());
        assert!(validate_temperature(0.0).is_err());
        assert!(validate_temperature(-1.0).is_err());
        assert!(validate_temperature(f32::NAN).is_err());
        assert!(validate_temperature(f32::INFINITY).is_err());
    }
}
