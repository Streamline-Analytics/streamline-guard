use crate::config::{validate_temperature, DecisionConfig, ModelConfig};
use crate::cuda_ffi::{CudaContext, DeviceBuf};
use crate::prompt::{BuiltPrompt, PromptBuilder, QuestionKind, QuestionSpec};
use crate::weights::{GateUpWeights, LinearWeight, ModelWeights, QkvWeights};
use anyhow::{bail, Result};
use half::bf16;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const LT_WORKSPACE_BYTES: usize = 32 * 1024 * 1024; // 32 MiB cuBLASLt Tensor Core workspace
const WMMA_ATTN_BR: usize = 64;
pub const MAX_BATCH_PROMPTS: usize = 32;
const GRAPH_BUCKETS: &[usize] = &[
    128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2176, 2304,
];

fn graph_bucket_for(seq_len: usize, max_seq_len: usize) -> Option<usize> {
    GRAPH_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= seq_len && b <= max_seq_len.div_ceil(128) * 128)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scaling {
    /// Use the checkpoint's calibrated input scales for both solo and packed reads.
    Checkpoint,
    /// Compute activation scales per forward pass. With --pack this reproduces v0.1.2 scaling.
    Dynamic,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionResult {
    pub choice: String,
    pub probabilities: BTreeMap<String, f32>,
    pub confidence: f32,
    pub prompt_tokens: usize,
    pub latency_ms: f64,
    #[serde(skip)]
    pub readout_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantCache {
    None,
    Fp8 {
        input_ptr: usize,
        seq_len: usize,
        m_pad: usize,
        in_dim: usize,
        dynamic_seq: bool,
        scale_bits: u32,
    },
    Nvfp4 {
        input_ptr: usize,
        seq_len: usize,
        m_pad: usize,
        in_dim: usize,
        dynamic_seq: bool,
        scale_bits: u32,
    },
}

struct ScratchBuffers {
    /// cuBLASLt Tensor Core workspace (32 MiB)
    lt_workspace: DeviceBuf,
    /// Quantized activation scratch (`[max_seq_pad, max_in]` FP8 or `[max_seq_pad, max_in/2]` NVFP4)
    act_q: DeviceBuf,
    /// Swizzled NVFP4 activation block scales (`[max_seq_pad, max_in / 16]` UE4M3)
    act_scales_sw: DeviceBuf,
    /// 4-byte device uint32 for absmax atomic reduction
    d_absmax_bits: DeviceBuf,
    /// 4-byte device float for FP8 `act_scale` or NVFP4 `act_scale_2`
    d_act_scale: DeviceBuf,
    /// 8-byte device float[2] for NVFP4 `[alpha, beta]`
    d_alpha_beta: DeviceBuf,
    /// 4-byte device int32 for dynamic active seq_len inside CUDA Graphs
    d_seq_len: DeviceBuf,
    /// Device int32 `[MAX_BATCH_PROMPTS + 1]` cumulative sequence offsets
    d_seq_offsets: DeviceBuf,
    /// Device int32 `[max_seq_pad]` local RoPE positions for packed varlen batches
    d_pos_ids: DeviceBuf,
    /// Device int32 `[max_q_tiles]` batch index per attention Q-tile
    d_tile_seq_idx: DeviceBuf,
    /// Device int32 `[max_q_tiles]` token offset within sequence per attention Q-tile
    d_tile_q_offset: DeviceBuf,
    /// Residual stream `[max_seq_pad, hidden]`
    x: DeviceBuf,
    /// Normalized hidden / residual delta `[max_seq_pad, hidden]`
    norm: DeviceBuf,
    /// Reusable wide buffer for fused QKV (`[seq, 6144]`), AttnOut (`[seq, 4096]`), and fused Gate+Up (`[seq, 28672]`)
    wide_gu: DeviceBuf,
    /// Reusable wide buffer for rotated Q (`[seq, 4096]`) and SwiGLU output (`[seq, 14336]`)
    wide_act: DeviceBuf,
    /// K buffer (`[max_seq_pad, kv_dim]`)
    k: DeviceBuf,
    /// V buffer (`[max_seq_pad, kv_dim]`)
    v: DeviceBuf,
    /// Precomputed YaRN `inv_freq` (`[head_dim / 2]` F32)
    inv_freq: DeviceBuf,
    total_bytes: usize,
}

impl ScratchBuffers {
    fn alloc(cfg: &ModelConfig, max_seq_len: usize, inv_freq_host: &[f32]) -> Result<Self> {
        let max_seq_pad = max_seq_len.div_ceil(128) * 128;
        let max_in = cfg.intermediate_size.max(cfg.hidden_size);
        let k_blocks_pad = ((max_in / 16) + 3) & !3;
        let max_q_tiles = (max_seq_pad / WMMA_ATTN_BR) + MAX_BATCH_PROMPTS + 1;

        let lt_workspace = DeviceBuf::alloc(LT_WORKSPACE_BYTES)?;
        let act_q = DeviceBuf::alloc(
            max_seq_pad
                .checked_mul(max_in)
                .ok_or_else(|| anyhow::anyhow!("act_q size overflow"))?,
        )?;
        let act_scales_sw = DeviceBuf::alloc(
            max_seq_pad
                .checked_mul(k_blocks_pad)
                .ok_or_else(|| anyhow::anyhow!("act_scales_sw size overflow"))?,
        )?;
        let d_absmax_bits = DeviceBuf::alloc(16)?;
        let d_act_scale = DeviceBuf::alloc(16)?;
        let d_alpha_beta = DeviceBuf::alloc(16)?;
        let d_seq_len = DeviceBuf::alloc(16)?;
        let d_seq_offsets = DeviceBuf::alloc((MAX_BATCH_PROMPTS + 1) * 4)?;
        let d_pos_ids = DeviceBuf::alloc(max_seq_pad * 4)?;
        let d_tile_seq_idx = DeviceBuf::alloc(max_q_tiles * 4)?;
        let d_tile_q_offset = DeviceBuf::alloc(max_q_tiles * 4)?;

        let hidden_bytes = max_seq_pad
            .checked_mul(cfg.hidden_size)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("hidden scratch size overflow"))?;
        let wide_act_bytes = max_seq_pad
            .checked_mul(max_in)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("wide_act scratch size overflow"))?;
        let qkv_dim = cfg
            .hidden_size
            .checked_add(
                cfg.num_key_value_heads
                    .checked_mul(cfg.head_dim)
                    .and_then(|kv| kv.checked_mul(2))
                    .ok_or_else(|| anyhow::anyhow!("qkv_dim overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("qkv_dim overflow"))?;
        let wide_gu_cols = cfg
            .intermediate_size
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("wide_gu cols overflow"))?
            .max(qkv_dim);
        let wide_gu_bytes = max_seq_pad
            .checked_mul(wide_gu_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("wide_gu scratch size overflow"))?;
        let kv_dim = cfg
            .num_key_value_heads
            .checked_mul(cfg.head_dim)
            .ok_or_else(|| anyhow::anyhow!("kv_dim overflow"))?;
        let kv_bytes = max_seq_pad
            .checked_mul(kv_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("kv scratch size overflow"))?;

        let x = DeviceBuf::alloc(hidden_bytes)?;
        let norm = DeviceBuf::alloc(hidden_bytes)?;
        let wide_gu = DeviceBuf::alloc(wide_gu_bytes)?;
        let wide_act = DeviceBuf::alloc(wide_act_bytes)?;
        let k = DeviceBuf::alloc(kv_bytes)?;
        let v = DeviceBuf::alloc(kv_bytes)?;

        let inv_freq_bytes: Vec<u8> = inv_freq_host.iter().flat_map(|f| f.to_le_bytes()).collect();
        let inv_freq = DeviceBuf::from_host_bytes(&inv_freq_bytes)?;

        let total_bytes = lt_workspace.bytes()
            + act_q.bytes()
            + act_scales_sw.bytes()
            + d_absmax_bits.bytes()
            + d_act_scale.bytes()
            + d_alpha_beta.bytes()
            + d_seq_len.bytes()
            + d_seq_offsets.bytes()
            + d_pos_ids.bytes()
            + d_tile_seq_idx.bytes()
            + d_tile_q_offset.bytes()
            + x.bytes()
            + norm.bytes()
            + wide_gu.bytes()
            + wide_act.bytes()
            + k.bytes()
            + v.bytes()
            + inv_freq.bytes();

        Ok(Self {
            lt_workspace,
            act_q,
            act_scales_sw,
            d_absmax_bits,
            d_act_scale,
            d_alpha_beta,
            d_seq_len,
            d_seq_offsets,
            d_pos_ids,
            d_tile_seq_idx,
            d_tile_q_offset,
            x,
            norm,
            wide_gu,
            wide_act,
            k,
            v,
            inv_freq,
            total_bytes,
        })
    }
}

pub struct DecisionEngine {
    cfg: ModelConfig,
    weights: ModelWeights,
    prompt_builder: Arc<PromptBuilder>,
    scratch: ScratchBuffers,
    yarn_mscale: f32,
    max_seq_len: usize,
    host_embed_staging: Vec<u8>,
    host_last_hidden_bytes: Vec<u8>,
    scaling: Scaling,
    pub pack: bool,
    pub graphs_enabled: bool,
    graph_warmed: HashSet<usize>,
    graph_failed: HashSet<usize>,
    // Declared last so GPU buffers drop before cublasLt/stream/graph handle destruction.
    cuda: CudaContext,
}

impl Drop for DecisionEngine {
    fn drop(&mut self) {
        let _ = self.cuda.sync();
    }
}

impl DecisionEngine {
    pub fn load(model_dir: &Path, max_seq_len: usize, scaling: Scaling) -> Result<Self> {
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
        if cfg.head_dim != 128 {
            bail!("Only head_dim=128 is supported (found {})", cfg.head_dim);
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

        let weights = ModelWeights::load(
            model_dir,
            &cfg,
            prompt_builder.unique_label_token_ids(),
            scaling == Scaling::Checkpoint,
        )?;
        let (inv_freq_host, yarn_mscale) = cfg.compute_yarn_inv_freq();
        let scratch = ScratchBuffers::alloc(&cfg, max_seq_len, &inv_freq_host)?;
        // Guarantee all stream-0 weight & inv_freq H2D transfers complete before ctx->stream executes.
        cuda.sync_device()?;

        let load_s = t0.elapsed().as_secs_f64();
        tracing::info!(
            "Loaded Nemotron 3.5 Decision 8B (cuBLASLt FP8+NVFP4 + Fused QKV/MLP/Epilogues + WMMA FlashAttn + CUDA Graphs) in {:.2}s | layers={} (FP8={}, NVFP4={}, fused_qkv={}/{}, fused_mlp={}/{}) | VRAM: weights={:.1} MiB, scratch={:.1} MiB (max_seq={})",
            load_s,
            cfg.num_hidden_layers,
            weights.fp8_count,
            weights.nvfp4_count,
            weights.fused_qkv_layers,
            cfg.num_hidden_layers,
            weights.fused_mlp_layers,
            cfg.num_hidden_layers,
            weights.vram_bytes as f64 / (1024.0 * 1024.0),
            scratch.total_bytes as f64 / (1024.0 * 1024.0),
            max_seq_len,
        );

        Ok(Self {
            host_embed_staging: Vec::with_capacity(max_seq_len.min(4096) * cfg.hidden_size * 2),
            host_last_hidden_bytes: vec![0u8; cfg.hidden_size * 2],
            cfg,
            weights,
            prompt_builder,
            scratch,
            yarn_mscale,
            max_seq_len,
            scaling,
            pack: false,
            graphs_enabled: true,
            graph_warmed: HashSet::new(),
            graph_failed: HashSet::new(),
            cuda,
        })
    }

    /// Warm only explicitly selected input lengths before accepting requests.
    pub fn warmup(&mut self, lengths: &[usize], profile_samples: usize) -> Result<()> {
        if lengths.is_empty() {
            return Ok(());
        }
        let question = QuestionSpec {
            kind: QuestionKind::Noul,
            instructions: "Is this a warmup probe?".into(),
            options: None,
            meanings: None,
            temperature: None,
        };
        let mut probe = self
            .prompt_builder
            .build_prompt(&Value::Null, &question, None)?;
        let readout = *probe
            .token_ids
            .last()
            .ok_or_else(|| anyhow::anyhow!("missing readout"))?;
        for &length in lengths {
            if length == 0 || length > self.max_seq_len {
                bail!("warmup length {length} outside configured token budget");
            }
            probe.token_ids = vec![crate::prompt::FIRST_REGULAR_TOKEN_ID; length];
            probe.token_ids[length - 1] = readout;
            let bucket = graph_bucket_for(length, self.max_seq_len).filter(|_| self.graphs_enabled);
            let mut reference = None;
            for pass in 1..=3 {
                let result = self.run_built_prompt(&probe)?;
                let score = result.probabilities["true"];
                let baseline = *reference.get_or_insert(score);
                if (score - baseline).abs() > 0.001 {
                    bail!("graph warmup score changed at length {length}: {baseline} -> {score}");
                }
                let captured = bucket.is_some_and(|b| self.cuda.graph_has(b));
                tracing::info!(
                    length,
                    ?bucket,
                    pass,
                    captured,
                    score,
                    ms = result.latency_ms,
                    "warmup"
                );
            }
            if profile_samples > 0 {
                if bucket.is_some_and(|b| !self.cuda.graph_has(b)) {
                    bail!("graph capture failed for profile length {length}");
                }
                let mut eager = Vec::new();
                let mut replay = Vec::new();
                let baseline = reference.unwrap();
                for iteration in 0..profile_samples {
                    for phase in 0..2 {
                        let graph = (iteration + phase) % 2 == 0;
                        let previous = std::mem::replace(&mut self.graphs_enabled, graph);
                        let result = self.run_built_prompt(&probe);
                        self.graphs_enabled = previous;
                        let result = result?;
                        let score = result.probabilities["true"];
                        if (score - baseline).abs() > 0.001 {
                            bail!("eager/replay drift at {length}: {score} versus {baseline}");
                        }
                        if graph {
                            replay.push(result.latency_ms)
                        } else {
                            eager.push(result.latency_ms)
                        }
                    }
                }
                eager.sort_by(f64::total_cmp);
                replay.sort_by(f64::total_cmp);
                let median = |v: &[f64]| (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0;
                let (free, total) = CudaContext::mem_info()?;
                println!(
                    "{}",
                    serde_json::json!({"length":length, "bucket":bucket,"samples":profile_samples,
                    "eager_p50_ms":median(&eager),"graph_p50_ms":bucket.map(|_|median(&replay)),
                    "device_free_mib":free>>20,"device_total_mib":total>>20,"score":baseline})
                );
            }
        }
        Ok(())
    }

    pub fn scaling(&self) -> Scaling {
        self.scaling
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

    /// Execute the 34-layer Transformer + final RMSNorm forward pass.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_transformer_layers(
        &self,
        active_rows: usize,
        grid_rows: usize,
        force_m_pad: Option<usize>,
        d_seq_len: Option<&DeviceBuf>,
        d_pos_ids: Option<&DeviceBuf>,
        d_seq_offsets: Option<&DeviceBuf>,
        d_tile_seq_idx: Option<&DeviceBuf>,
        d_tile_q_offset: Option<&DeviceBuf>,
        num_q_tiles: usize,
    ) -> Result<()> {
        let hidden = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_q = self.cfg.num_attention_heads;
        let n_kv = self.cfg.num_key_value_heads;
        let head_dim = self.cfg.head_dim;
        let eps = self.cfg.rms_norm_eps;
        let sm_scale = 1.0f32 / (head_dim as f32).sqrt();
        let l4_beta = self.cfg.rope_parameters.llama_4_scaling_beta as f32;
        let orig_max_pos = self.cfg.rope_parameters.original_max_position_embeddings as f32;

        let num_layers = self.weights.layers.len();
        if num_layers == 0 {
            return self.cuda.rmsnorm_fused_bf16(
                &self.scratch.x,
                None,
                &self.weights.final_norm,
                &self.scratch.norm,
                None,
                d_seq_len,
                grid_rows,
                hidden,
                eps,
            );
        }

        // Layer 0 input RMSNorm + precomputed absmax into d_absmax_bits
        self.cuda.rmsnorm_fused_bf16(
            &self.scratch.x,
            None,
            &self.weights.layers[0].input_layernorm,
            &self.scratch.norm,
            (self.scaling != Scaling::Checkpoint).then_some(&self.scratch.d_absmax_bits),
            d_seq_len,
            grid_rows,
            hidden,
            eps,
        )?;

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            let mut qcache = QuantCache::None;
            match &layer.qkv {
                QkvWeights::Fused(w_qkv) => {
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        w_qkv,
                        &self.scratch,
                        &self.scratch.wide_gu,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        true,
                        &mut qcache,
                    )?;
                    self.cuda.split_qkv_yarn_rope_l4(
                        &self.scratch.wide_gu,
                        &self.scratch.wide_act,
                        &self.scratch.k,
                        &self.scratch.v,
                        &self.scratch.inv_freq,
                        d_pos_ids,
                        d_seq_len,
                        grid_rows,
                        n_q,
                        n_kv,
                        head_dim,
                        self.yarn_mscale,
                        l4_beta,
                        orig_max_pos,
                    )?;
                }
                QkvWeights::Split { q, k, v } => {
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        q,
                        &self.scratch,
                        &self.scratch.wide_act,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        true,
                        &mut qcache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        k,
                        &self.scratch,
                        &self.scratch.k,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        false,
                        &mut qcache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        v,
                        &self.scratch,
                        &self.scratch.v,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        false,
                        &mut qcache,
                    )?;
                    self.cuda.yarn_rope_l4(
                        &self.scratch.wide_act,
                        &self.scratch.k,
                        &self.scratch.inv_freq,
                        d_pos_ids,
                        d_seq_len,
                        grid_rows,
                        n_q,
                        n_kv,
                        head_dim,
                        self.yarn_mscale,
                        l4_beta,
                        orig_max_pos,
                    )?;
                }
            }

            self.cuda.bidirectional_flash_attn(
                &self.scratch.wide_act,
                &self.scratch.k,
                &self.scratch.v,
                &self.scratch.wide_gu,
                d_seq_offsets,
                d_tile_seq_idx,
                d_tile_q_offset,
                num_q_tiles,
                grid_rows,
                n_q,
                n_kv,
                sm_scale,
            )?;

            let mut o_cache = QuantCache::None;
            project_linear(
                &self.cuda,
                &self.scratch.wide_gu,
                &layer.o_proj,
                &self.scratch,
                &self.scratch.norm,
                active_rows,
                force_m_pad,
                d_seq_len,
                false,
                &mut o_cache,
            )?;

            // Fused x += o_proj_out (norm) -> post_attention_layernorm -> norm + absmax
            self.cuda.rmsnorm_fused_bf16(
                &self.scratch.x,
                Some(&self.scratch.norm),
                &layer.post_attention_layernorm,
                &self.scratch.norm,
                (self.scaling != Scaling::Checkpoint).then_some(&self.scratch.d_absmax_bits),
                d_seq_len,
                grid_rows,
                hidden,
                eps,
            )?;

            let mut mlp_cache = QuantCache::None;
            let (down_in, down_skip_absmax) = match &layer.gate_up {
                GateUpWeights::Fused(w_gu) => {
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        w_gu,
                        &self.scratch,
                        &self.scratch.wide_gu,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        true,
                        &mut mlp_cache,
                    )?;
                    self.cuda.swiglu_interleaved_absmax_bf16(
                        &self.scratch.wide_gu,
                        &self.scratch.wide_act,
                        (self.scaling != Scaling::Checkpoint)
                            .then_some(&self.scratch.d_absmax_bits),
                        d_seq_len,
                        grid_rows,
                        inter,
                    )?;
                    (&self.scratch.wide_act, true)
                }
                GateUpWeights::Split { gate, up } => {
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        gate,
                        &self.scratch,
                        &self.scratch.wide_gu,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        true,
                        &mut mlp_cache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        up,
                        &self.scratch,
                        &self.scratch.wide_act,
                        active_rows,
                        force_m_pad,
                        d_seq_len,
                        false,
                        &mut mlp_cache,
                    )?;
                    self.cuda.swiglu_bf16(
                        &self.scratch.wide_gu,
                        &self.scratch.wide_act,
                        &self.scratch.wide_gu,
                        d_seq_len,
                        grid_rows,
                        inter,
                    )?;
                    (&self.scratch.wide_gu, false)
                }
            };

            let mut down_cache = QuantCache::None;
            project_linear(
                &self.cuda,
                down_in,
                &layer.down_proj,
                &self.scratch,
                &self.scratch.norm,
                active_rows,
                force_m_pad,
                d_seq_len,
                down_skip_absmax,
                &mut down_cache,
            )?;

            // Fused x += down_proj_out (norm) -> next layer input_layernorm (+ absmax) or final_norm
            if layer_idx + 1 < num_layers {
                self.cuda.rmsnorm_fused_bf16(
                    &self.scratch.x,
                    Some(&self.scratch.norm),
                    &self.weights.layers[layer_idx + 1].input_layernorm,
                    &self.scratch.norm,
                    (self.scaling != Scaling::Checkpoint).then_some(&self.scratch.d_absmax_bits),
                    d_seq_len,
                    grid_rows,
                    hidden,
                    eps,
                )?;
            } else {
                self.cuda.rmsnorm_fused_bf16(
                    &self.scratch.x,
                    Some(&self.scratch.norm),
                    &self.weights.final_norm,
                    &self.scratch.norm,
                    None,
                    d_seq_len,
                    grid_rows,
                    hidden,
                    eps,
                )?;
            }
        }
        Ok(())
    }

    fn decode_readout_row(
        &mut self,
        built: &BuiltPrompt,
        row_index: usize,
        latency_ms: f64,
    ) -> Result<DecisionResult> {
        let start = Instant::now();
        let hidden = self.cfg.hidden_size;
        let offset = row_index * hidden * 2;
        self.scratch
            .norm
            .copy_slice_to_host(offset, &mut self.host_last_hidden_bytes)?;

        let mut hidden_f32 = Vec::with_capacity(hidden);
        for chunk in self.host_last_hidden_bytes.as_chunks::<2>().0 {
            let v = bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
            if !v.is_finite() {
                bail!("Non-finite hidden activation encountered at readout token");
            }
            hidden_f32.push(v);
        }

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

        let readout_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(DecisionResult {
            choice: best_label,
            probabilities,
            confidence: best_prob,
            prompt_tokens: built.token_ids.len(),
            latency_ms: latency_ms + readout_ms,
            readout_ms,
        })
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

        // Gather embeddings on CPU mmap and upload `[seq_len, hidden_size]` BF16 on ctx->stream
        self.weights
            .gather_embeddings(&built.token_ids, &mut self.host_embed_staging)?;
        self.cuda
            .memcpy_h2d_async(&self.scratch.x, &self.host_embed_staging)?;

        if let Some(bucket) =
            graph_bucket_for(seq_len, self.max_seq_len).filter(|_| self.graphs_enabled)
        {
            let seq_i32 = i32::try_from(seq_len)?;
            self.cuda
                .memcpy_h2d_async(&self.scratch.d_seq_len, &seq_i32.to_le_bytes())?;
            let offsets: [u8; 8] = {
                let mut b = [0u8; 8];
                b[0..4].copy_from_slice(&0i32.to_le_bytes());
                b[4..8].copy_from_slice(&seq_i32.to_le_bytes());
                b
            };
            self.cuda
                .memcpy_h2d_async(&self.scratch.d_seq_offsets, &offsets)?;

            let num_q_tiles = bucket.div_ceil(WMMA_ATTN_BR);

            if self.cuda.graph_has(bucket) {
                self.cuda.graph_launch(bucket)?;
            } else if self.graph_warmed.contains(&bucket) && !self.graph_failed.contains(&bucket) {
                // Capture CUDA Graph on second invocation (cuBLASLt heuristics are already cached)
                let capture_res = (|| -> Result<()> {
                    self.cuda.graph_begin_capture()?;
                    if let Err(e) = self.dispatch_transformer_layers(
                        bucket,
                        bucket,
                        Some(bucket),
                        Some(&self.scratch.d_seq_len),
                        None,
                        Some(&self.scratch.d_seq_offsets),
                        None,
                        None,
                        num_q_tiles,
                    ) {
                        self.cuda.graph_abort_capture();
                        return Err(e);
                    }
                    self.cuda.graph_end_capture(bucket)?;
                    Ok(())
                })();
                match capture_res {
                    Ok(()) => {
                        self.cuda.graph_launch(bucket)?;
                    }
                    Err(e) => {
                        tracing::warn!(
                            "CUDA Graph capture failed for bucket {} ({}); falling back to eager",
                            bucket,
                            e
                        );
                        self.graph_failed.insert(bucket);
                        self.dispatch_transformer_layers(
                            bucket,
                            bucket,
                            Some(bucket),
                            Some(&self.scratch.d_seq_len),
                            None,
                            Some(&self.scratch.d_seq_offsets),
                            None,
                            None,
                            num_q_tiles,
                        )?;
                    }
                }
            } else {
                // First call for this bucket: run eager to warm cuBLASLt heuristic cache
                self.dispatch_transformer_layers(
                    bucket,
                    bucket,
                    Some(bucket),
                    Some(&self.scratch.d_seq_len),
                    None,
                    Some(&self.scratch.d_seq_offsets),
                    None,
                    None,
                    num_q_tiles,
                )?;
                self.graph_warmed.insert(bucket);
            }
        } else {
            // No matching bucket: run eager path with exact seq_len
            let num_q_tiles = seq_len.div_ceil(WMMA_ATTN_BR);
            self.dispatch_transformer_layers(
                seq_len,
                seq_len,
                None,
                None,
                None,
                None,
                None,
                None,
                num_q_tiles,
            )?;
        }

        self.cuda.sync()?;
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.decode_readout_row(built, seq_len - 1, latency_ms)
    }

    /// Independent forward passes by default. Packing changes matrix shapes and can
    /// change probabilities near a threshold even with fixed activation scales.
    pub fn run_built_prompts_batch(
        &mut self,
        prompts: &[&BuiltPrompt],
    ) -> Result<Vec<DecisionResult>> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        if prompts.len() == 1 {
            return Ok(vec![self.run_built_prompt(prompts[0])?]);
        }
        if prompts.len() > MAX_BATCH_PROMPTS {
            bail!(
                "Batch size {} exceeds MAX_BATCH_PROMPTS ({})",
                prompts.len(),
                MAX_BATCH_PROMPTS
            );
        }

        let t0 = Instant::now();
        let mut total_tokens = 0usize;
        for p in prompts {
            validate_temperature(p.temperature)?;
            if p.token_ids.is_empty() {
                bail!("Empty token sequence in batch");
            }
            total_tokens = total_tokens
                .checked_add(p.token_ids.len())
                .ok_or_else(|| anyhow::anyhow!("Batch token count overflow"))?;
        }
        if total_tokens > self.max_seq_len {
            bail!(
                "Combined batch length {} tokens exceeds configured max_seq_len {}",
                total_tokens,
                self.max_seq_len
            );
        }

        if !self.pack {
            return prompts.iter().map(|p| self.run_built_prompt(p)).collect();
        }

        // Pack token IDs, cumulative offsets, local RoPE positions, and WMMA Q-tile map
        let mut packed_ids = Vec::with_capacity(total_tokens);
        let mut seq_offsets: Vec<i32> = Vec::with_capacity(prompts.len() + 1);
        let mut pos_ids: Vec<i32> = Vec::with_capacity(total_tokens);
        let mut tile_seq_idx: Vec<i32> = Vec::new();
        let mut tile_q_offset: Vec<i32> = Vec::new();

        seq_offsets.push(0);
        for (b, p) in prompts.iter().enumerate() {
            let len = p.token_ids.len();
            packed_ids.extend_from_slice(&p.token_ids);
            for pos in 0..len {
                pos_ids.push(i32::try_from(pos)?);
            }
            let n_tiles = len.div_ceil(WMMA_ATTN_BR);
            for t in 0..n_tiles {
                tile_seq_idx.push(i32::try_from(b)?);
                tile_q_offset.push(i32::try_from(t * WMMA_ATTN_BR)?);
            }
            let next_off = seq_offsets
                .last()
                .copied()
                .unwrap_or(0)
                .checked_add(i32::try_from(len)?)
                .ok_or_else(|| anyhow::anyhow!("seq_offsets overflow"))?;
            seq_offsets.push(next_off);
        }

        self.weights
            .gather_embeddings(&packed_ids, &mut self.host_embed_staging)?;
        self.cuda
            .memcpy_h2d_async(&self.scratch.x, &self.host_embed_staging)?;

        let to_le_bytes = |slice: &[i32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        };
        let seq_offsets_bytes = to_le_bytes(&seq_offsets);
        let pos_ids_bytes = to_le_bytes(&pos_ids);
        let tile_seq_idx_bytes = to_le_bytes(&tile_seq_idx);
        let tile_q_offset_bytes = to_le_bytes(&tile_q_offset);
        self.cuda
            .memcpy_h2d_async(&self.scratch.d_seq_offsets, &seq_offsets_bytes)?;
        self.cuda
            .memcpy_h2d_async(&self.scratch.d_pos_ids, &pos_ids_bytes)?;
        self.cuda
            .memcpy_h2d_async(&self.scratch.d_tile_seq_idx, &tile_seq_idx_bytes)?;
        self.cuda
            .memcpy_h2d_async(&self.scratch.d_tile_q_offset, &tile_q_offset_bytes)?;

        let num_q_tiles = tile_seq_idx.len();
        self.dispatch_transformer_layers(
            total_tokens,
            total_tokens,
            None,
            None,
            Some(&self.scratch.d_pos_ids),
            Some(&self.scratch.d_seq_offsets),
            Some(&self.scratch.d_tile_seq_idx),
            Some(&self.scratch.d_tile_q_offset),
            num_q_tiles,
        )?;

        self.cuda.sync()?;
        let batch_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let amortized_ms = batch_ms / (prompts.len() as f64);

        let mut results = Vec::with_capacity(prompts.len());
        for (b, p) in prompts.iter().enumerate() {
            let readout_row = (seq_offsets[b + 1] as usize) - 1;
            results.push(self.decode_readout_row(p, readout_row, amortized_ms)?);
        }
        Ok(results)
    }
}

#[allow(clippy::too_many_arguments)]
fn project_linear(
    cuda: &CudaContext,
    input: &DeviceBuf,
    weight: &LinearWeight,
    scratch: &ScratchBuffers,
    output: &DeviceBuf,
    seq_len: usize,
    force_m_pad: Option<usize>,
    d_seq_len: Option<&DeviceBuf>,
    skip_absmax: bool,
    qcache: &mut QuantCache,
) -> Result<()> {
    let input_ptr = input.as_ptr() as usize;
    if input_ptr == output.as_ptr() as usize {
        bail!("project_linear input and output buffers must not alias");
    }
    let dynamic_seq = d_seq_len.is_some();
    match weight {
        LinearWeight::Fp8 {
            input_scale,
            weight: w_fp8,
            weight_scale,
            out_dim,
            in_dim,
        } => {
            // Align FP8 m_pad to 128 (matching NVFP4 & ScratchBuffers::max_seq_pad) so
            // varlen packed batches reuse autotuned cuBLASLt heuristics with minimal cache misses.
            let m_pad = force_m_pad.unwrap_or_else(|| seq_len.div_ceil(128) * 128);
            let want = QuantCache::Fp8 {
                input_ptr,
                seq_len,
                m_pad,
                in_dim: *in_dim,
                dynamic_seq,
                scale_bits: input_scale.unwrap_or(0.0).to_bits(),
            };
            if *qcache != want {
                cuda.quant_bf16_to_fp8(
                    input,
                    &scratch.d_absmax_bits,
                    &scratch.act_q,
                    &scratch.d_act_scale,
                    d_seq_len,
                    seq_len,
                    m_pad,
                    *in_dim,
                    skip_absmax,
                    input_scale.unwrap_or(0.0),
                )?;
                *qcache = want;
            }
            cuda.gemm_fp8_lt(
                &scratch.act_q,
                &scratch.d_act_scale,
                w_fp8,
                weight_scale,
                output,
                m_pad,
                *out_dim,
                *in_dim,
                &scratch.lt_workspace,
            )
        }
        LinearWeight::Nvfp4 {
            input_scale,
            weight: w_fp4,
            weight_scale_sw,
            weight_scale_2,
            out_dim,
            in_dim,
        } => {
            let m_pad = force_m_pad.unwrap_or_else(|| seq_len.div_ceil(128) * 128);
            let want = QuantCache::Nvfp4 {
                input_ptr,
                seq_len,
                m_pad,
                in_dim: *in_dim,
                dynamic_seq,
                scale_bits: input_scale.unwrap_or(0.0).to_bits(),
            };
            if *qcache != want {
                cuda.quant_bf16_to_nvfp4(
                    input,
                    &scratch.d_absmax_bits,
                    &scratch.act_q,
                    &scratch.act_scales_sw,
                    &scratch.d_act_scale,
                    d_seq_len,
                    seq_len,
                    m_pad,
                    *in_dim,
                    skip_absmax,
                    input_scale.unwrap_or(0.0),
                )?;
                *qcache = want;
            }
            cuda.gemm_nvfp4_lt(
                &scratch.act_q,
                &scratch.act_scales_sw,
                &scratch.d_act_scale,
                w_fp4,
                weight_scale_sw,
                *weight_scale_2,
                &scratch.d_alpha_beta,
                output,
                m_pad,
                *out_dim,
                *in_dim,
                &scratch.lt_workspace,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn graph_buckets_cover_full_chunks_and_respect_scratch() {
        assert_eq!(graph_bucket_for(2048, 8192), Some(2048));
        assert_eq!(graph_bucket_for(2252, 4096), Some(2304));
        assert_eq!(graph_bucket_for(2049, 2049), Some(2176));
        assert_eq!(graph_bucket_for(2177, 2176), None);
        assert_eq!(graph_bucket_for(2305, 4096), None);
        let cuda = include_str!("../cuda/kernels.cu");
        for b in GRAPH_BUCKETS {
            assert!(cuda.contains(&format!("m == {b}")));
        }
    }
}
