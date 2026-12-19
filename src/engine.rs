use crate::config::{validate_temperature, DecisionConfig, ModelConfig};
use crate::cuda_ffi::{CudaContext, DeviceBuf};
use crate::prompt::{BuiltPrompt, PromptBuilder, QuestionSpec};
use crate::weights::{LinearWeight, ModelWeights};
use anyhow::{bail, Result};
use half::bf16;
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Serialize)]
pub struct DecisionResult {
    pub choice: String,
    pub probabilities: BTreeMap<String, f32>,
    pub confidence: f32,
    pub prompt_tokens: usize,
    pub latency_ms: f64,
}

struct ScratchBuffers {
    /// Shared BF16 buffer for dequantizing the active linear weight (`[max_dim, hidden]`, 112 MiB).
    w_dequant: DeviceBuf,
    /// Residual stream `[max_seq, hidden]`
    x: DeviceBuf,
    /// Normalized hidden / residual delta `[max_seq, hidden]`
    norm: DeviceBuf,
    /// Reusable wide buffer 1: Q during attention (`[seq, 4096]`), Gate during MLP (`[seq, 14336]`)
    wide1: DeviceBuf,
    /// Reusable wide buffer 2: AttnOut during attention (`[seq, 4096]`), Up during MLP (`[seq, 14336]`)
    wide2: DeviceBuf,
    /// K buffer (`[max_seq, kv_dim]`)
    k: DeviceBuf,
    /// V buffer (`[max_seq, kv_dim]`)
    v: DeviceBuf,
    /// Precomputed YaRN `inv_freq` (`[head_dim / 2]` F32)
    inv_freq: DeviceBuf,
    total_bytes: usize,
}

impl ScratchBuffers {
    fn alloc(cfg: &ModelConfig, max_seq_len: usize, inv_freq_host: &[f32]) -> Result<Self> {
        let max_linear_elems = cfg
            .intermediate_size
            .max(cfg.hidden_size)
            .checked_mul(cfg.hidden_size)
            .ok_or_else(|| anyhow::anyhow!("w_dequant size overflow"))?;
        let w_dequant = DeviceBuf::alloc(
            max_linear_elems
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("w_dequant byte size overflow"))?,
        )?;

        let hidden_bytes = max_seq_len
            .checked_mul(cfg.hidden_size)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("hidden scratch size overflow"))?;
        let wide_bytes = max_seq_len
            .checked_mul(cfg.intermediate_size.max(cfg.hidden_size))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("wide scratch size overflow"))?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| anyhow::anyhow!("kv_dim overflow"))?;
        let kv_bytes = max_seq_len
            .checked_mul(kv_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("kv scratch size overflow"))?;

        let x = DeviceBuf::alloc(hidden_bytes)?;
        let norm = DeviceBuf::alloc(hidden_bytes)?;
        let wide1 = DeviceBuf::alloc(wide_bytes)?;
        let wide2 = DeviceBuf::alloc(wide_bytes)?;
        let k = DeviceBuf::alloc(kv_bytes)?;
        let v = DeviceBuf::alloc(kv_bytes)?;

        let inv_freq_bytes: Vec<u8> = inv_freq_host
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let inv_freq = DeviceBuf::from_host_bytes(&inv_freq_bytes)?;

        let total_bytes = w_dequant.bytes()
            + x.bytes()
            + norm.bytes()
            + wide1.bytes()
            + wide2.bytes()
            + k.bytes()
            + v.bytes()
            + inv_freq.bytes();

        Ok(Self {
            w_dequant,
            x,
            norm,
            wide1,
            wide2,
            k,
            v,
            inv_freq,
            total_bytes,
        })
    }
}

pub struct DecisionEngine {
    cuda: CudaContext,
    cfg: ModelConfig,
    weights: ModelWeights,
    prompt_builder: Arc<PromptBuilder>,
    scratch: ScratchBuffers,
    yarn_mscale: f32,
    max_seq_len: usize,
    host_embed_staging: Vec<u8>,
    host_last_hidden_bytes: Vec<u8>,
}

impl DecisionEngine {
    pub fn load(model_dir: &Path, max_seq_len: usize) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = ModelConfig::load(model_dir)?;
        let decision = DecisionConfig::load(model_dir)?;
        if cfg.mask_token_id != decision.readout_token_id {
            bail!(
                "config.json mask_token_id ({}) != decision.json readout_token_id ({})",
                cfg.mask_token_id,
                decision.readout_token_id
            );
        }
        if cfg.state_end_token_id != decision.state_end_token_id {
            bail!(
                "config.json state_end_token_id ({}) != decision.json state_end_token_id ({})",
                cfg.state_end_token_id,
                decision.state_end_token_id
            );
        }
        if max_seq_len < 1024 || max_seq_len > decision.max_input_tokens {
            bail!(
                "max_seq_len {} out of valid range 1024..={}",
                max_seq_len,
                decision.max_input_tokens
            );
        }
        let prompt_builder = Arc::new(PromptBuilder::load(model_dir, decision)?);

        let cuda = CudaContext::new()?;
        let weights =
            ModelWeights::load(model_dir, &cfg, prompt_builder.unique_label_token_ids())?;

        let (inv_freq_host, yarn_mscale) = cfg.compute_yarn_inv_freq();
        let scratch = ScratchBuffers::alloc(&cfg, max_seq_len, &inv_freq_host)?;

        tracing::info!(
            "Loaded Nemotron 3.5 Decision 8B in {:.2}s | layers={} (FP8={}, NVFP4={}) | VRAM: weights={:.1} MiB, scratch={:.1} MiB (max_seq={})",
            t0.elapsed().as_secs_f64(),
            cfg.num_hidden_layers,
            weights.fp8_count,
            weights.nvfp4_count,
            weights.vram_bytes as f64 / (1024.0 * 1024.0),
            scratch.total_bytes as f64 / (1024.0 * 1024.0),
            max_seq_len,
        );

        let host_last_hidden_bytes = vec![0u8; cfg.hidden_size * 2];
        Ok(Self {
            cuda,
            cfg,
            weights,
            prompt_builder,
            scratch,
            yarn_mscale,
            max_seq_len,
            host_embed_staging: Vec::new(),
            host_last_hidden_bytes,
        })
    }

    pub fn prompt_builder(&self) -> Arc<PromptBuilder> {
        Arc::clone(&self.prompt_builder)
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn vram_weights_bytes(&self) -> usize {
        self.weights.vram_bytes
    }

    pub fn vram_scratch_bytes(&self) -> usize {
        self.scratch.total_bytes
    }

    pub fn evaluate_question(
        &mut self,
        state: &Value,
        question: &QuestionSpec,
        temperature_override: Option<f32>,
    ) -> Result<DecisionResult> {
        let built = self
            .prompt_builder
            .build_prompt(state, question, temperature_override)?;
        self.run_built_prompt(&built)
    }

    pub fn run_built_prompt(&mut self, built: &BuiltPrompt) -> Result<DecisionResult> {
        let t0 = Instant::now();
        validate_temperature(built.temperature)?;
        let seq_len = built.token_ids.len();
        if seq_len == 0 {
            bail!("Empty token sequence");
        }
        if seq_len > self.max_seq_len {
            bail!(
                "Prompt length {} tokens exceeds configured max_seq_len {}",
                seq_len,
                self.max_seq_len
            );
        }

        // 1. Gather embeddings on CPU mmap and upload `[seq_len, hidden_size]` BF16 -> GPU `x`
        self.weights
            .gather_embeddings(&built.token_ids, &mut self.host_embed_staging)?;
        self.scratch.x.copy_from_host(&self.host_embed_staging)?;

        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
        let l4_beta = self.cfg.rope_parameters.llama_4_scaling_beta as f32;
        let orig_max_pos = self.cfg.rope_parameters.original_max_position_embeddings as f32;

        // 2. Run all 34 bidirectional Ministral 3 Transformer layers
        for layer in &self.weights.layers {
            self.cuda.rmsnorm_bf16(
                &self.scratch.x,
                &layer.input_layernorm,
                &self.scratch.norm,
                seq_len,
                hidden,
                eps,
            )?;

            project_linear(
                &self.cuda,
                &self.scratch.norm,
                &layer.q_proj,
                &self.scratch.w_dequant,
                &self.scratch.wide1,
                seq_len,
            )?;
            project_linear(
                &self.cuda,
                &self.scratch.norm,
                &layer.k_proj,
                &self.scratch.w_dequant,
                &self.scratch.k,
                seq_len,
            )?;
            project_linear(
                &self.cuda,
                &self.scratch.norm,
                &layer.v_proj,
                &self.scratch.w_dequant,
                &self.scratch.v,
                seq_len,
            )?;

            self.cuda.yarn_rope_l4(
                &self.scratch.wide1,
                &self.scratch.k,
                &self.scratch.inv_freq,
                seq_len,
                n_q,
                n_kv,
                head_dim,
                self.yarn_mscale,
                l4_beta,
                orig_max_pos,
            )?;

            self.cuda.bidirectional_flash_attn(
                &self.scratch.wide1,
                &self.scratch.k,
                &self.scratch.v,
                &self.scratch.wide2,
                seq_len,
                n_q,
                n_kv,
                sm_scale,
            )?;

            project_linear(
                &self.cuda,
                &self.scratch.wide2,
                &layer.o_proj,
                &self.scratch.w_dequant,
                &self.scratch.norm,
                seq_len,
            )?;
            self.cuda
                .residual_add_bf16(&self.scratch.x, &self.scratch.norm, seq_len * hidden)?;

            self.cuda.rmsnorm_bf16(
                &self.scratch.x,
                &layer.post_attention_layernorm,
                &self.scratch.norm,
                seq_len,
                hidden,
                eps,
            )?;

            project_linear(
                &self.cuda,
                &self.scratch.norm,
                &layer.gate_proj,
                &self.scratch.w_dequant,
                &self.scratch.wide1,
                seq_len,
            )?;
            project_linear(
                &self.cuda,
                &self.scratch.norm,
                &layer.up_proj,
                &self.scratch.w_dequant,
                &self.scratch.wide2,
                seq_len,
            )?;
            self.cuda.swiglu_bf16(
                &self.scratch.wide1,
                &self.scratch.wide2,
                &self.scratch.wide1,
                seq_len * inter,
            )?;

            project_linear(
                &self.cuda,
                &self.scratch.wide1,
                &layer.down_proj,
                &self.scratch.w_dequant,
                &self.scratch.norm,
                seq_len,
            )?;
            self.cuda
                .residual_add_bf16(&self.scratch.x, &self.scratch.norm, seq_len * hidden)?;
        }

        // 3. Final RMSNorm
        self.cuda.rmsnorm_bf16(
            &self.scratch.x,
            &self.weights.final_norm,
            &self.scratch.norm,
            seq_len,
            hidden,
            eps,
        )?;
        self.cuda.sync()?;

        // 4. Copy ONLY the final readout token (`<SPECIAL_100>`, index `seq_len - 1`) hidden vector (8 KiB)
        let last_offset = (seq_len - 1) * hidden * 2;
        self.scratch
            .norm
            .copy_slice_to_host(last_offset, &mut self.host_last_hidden_bytes)?;

        let mut hidden_f32 = Vec::with_capacity(hidden);
        for chunk in self.host_last_hidden_bytes.chunks_exact(2) {
            let v = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            if !v.is_finite() {
                bail!("Non-finite hidden activation encountered at readout token");
            }
            hidden_f32.push(v);
        }

        // 5. Compute exact FP32 candidate logits + temperature-scaled softmax (strictly finite)
        let inv_temp = 1.0f32 / built.temperature;
        let mut scaled_logits = Vec::with_capacity(built.candidates.len());
        let mut max_logit = f32::NEG_INFINITY;
        for cand in &built.candidates {
            let raw = self.weights.candidate_logit(&hidden_f32, cand.token_id)?;
            let logit = raw * inv_temp;
            if !logit.is_finite() {
                bail!(
                    "Non-finite scaled logit ({}) for candidate '{}' (temperature={})",
                    logit,
                    cand.label,
                    built.temperature
                );
            }
            if logit > max_logit {
                max_logit = logit;
            }
            scaled_logits.push(logit);
        }

        let mut exps = Vec::with_capacity(scaled_logits.len());
        let mut sum_exp = 0.0f32;
        for &l in &scaled_logits {
            let e = (l - max_logit).exp();
            if !e.is_finite() {
                bail!("Non-finite softmax exponential encountered");
            }
            sum_exp += e;
            exps.push(e);
        }
        if !sum_exp.is_finite() || sum_exp <= 0.0 {
            bail!("Invalid softmax denominator {}", sum_exp);
        }

        let mut probabilities = BTreeMap::new();
        let mut best_label = String::new();
        let mut best_prob = -1.0f32;
        for (cand, e) in built.candidates.iter().zip(exps.iter()) {
            let p = *e / sum_exp;
            if !p.is_finite() {
                bail!("Non-finite probability for candidate '{}'", cand.label);
            }
            probabilities.insert(cand.label.clone(), p);
            if p > best_prob {
                best_prob = p;
                best_label = cand.label.clone();
            }
        }

        Ok(DecisionResult {
            choice: best_label,
            probabilities,
            confidence: best_prob,
            prompt_tokens: seq_len,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

fn project_linear(
    cuda: &CudaContext,
    input: &DeviceBuf,
    weight: &LinearWeight,
    w_dequant: &DeviceBuf,
    output: &DeviceBuf,
    seq_len: usize,
) -> Result<()> {
    match weight {
        LinearWeight::Fp8 {
            weight: w_fp8,
            weight_scale,
            out_dim,
            in_dim,
        } => {
            cuda.dequant_fp8_to_bf16(w_fp8, *weight_scale, w_dequant, (*out_dim) * (*in_dim))?;
            cuda.gemm_bf16(input, w_dequant, output, seq_len, *out_dim, *in_dim)
        }
        LinearWeight::Nvfp4 {
            weight: w_u8,
            weight_scale,
            weight_scale_2,
            out_dim,
            in_dim,
        } => {
            cuda.dequant_nvfp4_to_bf16(
                w_u8,
                weight_scale,
                *weight_scale_2,
                w_dequant,
                *out_dim,
                *in_dim,
            )?;
            cuda.gemm_bf16(input, w_dequant, output, seq_len, *out_dim, *in_dim)
        }
    }
}
