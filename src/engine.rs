use crate::config::{validate_temperature, DecisionConfig, ModelConfig};
use crate::cuda_ffi::{Attention, CudaContext, DeviceBuf, QuantSource};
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
const ATTN_TILE_ROWS: usize = 64;
pub const MAX_BATCH_PROMPTS: usize = 32;
const GRAPH_LIMIT: usize = 2304;

// Use the same matrix dimensions in eager and graph execution. Finer buckets
// save work on short GB10 prompts. Activation storage and NVFP4 scale tiles
// stay padded to 128 rows, including when a matrix ends halfway through a tile.
fn matrix_rows(seq_len: usize, attention: Attention) -> usize {
    let step = if attention == Attention::Mma && (257..=640).contains(&seq_len) {
        64
    } else {
        128
    };
    seq_len.div_ceil(step) * step
}

fn graph_bucket_for(seq_len: usize, max_seq_len: usize, attention: Attention) -> Option<usize> {
    (1..=max_seq_len.min(GRAPH_LIMIT))
        .contains(&seq_len)
        .then(|| matrix_rows(seq_len, attention))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Scaling {
    /// Use the checkpoint's calibrated input scales for both solo and packed reads.
    Checkpoint,
    /// Compute activation scales per forward pass. With --pack this reproduces v0.1.2 scaling.
    Dynamic,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Packing {
    #[value(alias = "false", alias = "0")]
    Off,
    Short,
    #[value(alias = "true", alias = "1")]
    All,
}

impl Packing {
    /// Group only adjacent prompts within a request. The GB10 sweep found
    /// little benefit for two questions at about 1,000 combined tokens.
    pub fn groups<'a>(
        self,
        mut prompts: &'a [&'a BuiltPrompt],
        max_tokens: usize,
    ) -> impl Iterator<Item = &'a [&'a BuiltPrompt]> {
        let limit = match self {
            Self::Off => 0,
            Self::Short => max_tokens.min(896),
            Self::All => max_tokens,
        };
        std::iter::from_fn(move || {
            let mut tokens = prompts.first()?.token_ids.len();
            let mut count = 1;
            for p in &prompts[1..] {
                tokens = tokens.saturating_add(p.token_ids.len());
                if count == MAX_BATCH_PROMPTS || tokens > limit {
                    break;
                }
                count += 1;
            }
            let (group, rest) = prompts.split_at(count);
            prompts = rest;
            Some(group)
        })
    }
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
        in_dim: usize,
        dynamic_seq: bool,
        gate_up: bool,
        scale_bits: u32,
    },
    Nvfp4 {
        input_ptr: usize,
        seq_len: usize,
        in_dim: usize,
        dynamic_seq: bool,
        gate_up: bool,
        scale_bits: u32,
    },
}

enum GraphStep {
    Warmed,
    Replayed,
    CaptureFailed,
}

/// Only graph replay obtains its active row count from device memory.
/// Packed prompts have separate position IDs and a per-sequence tile map.
#[derive(Clone, Copy)]
enum Layout {
    Single,
    Graph,
    Packed { prompts: usize, tiles: usize },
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
    /// Compact residual rows, plus storage for split projections or dynamic SwiGLU when needed.
    aux: DeviceBuf,
    /// K buffer (`[max_seq_pad, kv_dim]`)
    k: DeviceBuf,
    /// V buffer (`[max_seq_pad, kv_dim]`)
    v: DeviceBuf,
    /// Precomputed YaRN `inv_freq` (`[head_dim / 2]` F32)
    inv_freq: DeviceBuf,
    total_bytes: usize,
}

// The fully fused checkpoint path needs neither a separate Q tensor nor a
// materialized SwiGLU output. The final layer keeps at most one residual per prompt.
fn aux_shape(
    padded_rows: usize,
    hidden: usize,
    inter: usize,
    all_qkv_fused: bool,
    all_mlp_fused: bool,
    scaling: Scaling,
) -> (usize, usize) {
    if !all_mlp_fused || scaling == Scaling::Dynamic {
        (padded_rows, hidden.max(inter))
    } else if !all_qkv_fused {
        (padded_rows, hidden)
    } else {
        (MAX_BATCH_PROMPTS, hidden)
    }
}

impl ScratchBuffers {
    fn alloc(
        cfg: &ModelConfig,
        weights: &ModelWeights,
        scaling: Scaling,
        max_seq_len: usize,
        inv_freq_host: &[f32],
    ) -> Result<Self> {
        let max_seq_pad = max_seq_len.div_ceil(128) * 128;
        let max_in = cfg.intermediate_size.max(cfg.hidden_size);
        let k_blocks_pad = ((max_in / 16) + 3) & !3;
        let max_q_tiles = (max_seq_pad / ATTN_TILE_ROWS) + MAX_BATCH_PROMPTS + 1;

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
        let (aux_rows, aux_cols) = aux_shape(
            max_seq_pad,
            cfg.hidden_size,
            cfg.intermediate_size,
            weights.fused_qkv_layers == cfg.num_hidden_layers,
            weights.fused_mlp_layers == cfg.num_hidden_layers,
            scaling,
        );
        let aux_bytes = aux_rows
            .checked_mul(aux_cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("aux scratch size overflow"))?;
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
        let aux = DeviceBuf::alloc(aux_bytes)?;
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
            + aux.bytes()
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
            aux,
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
    pub packing: Packing,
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
    pub fn attention(&self) -> Attention {
        self.cuda.attention
    }

    pub fn load(
        model_dir: &Path,
        max_seq_len: usize,
        scaling: Scaling,
        attention: Attention,
    ) -> Result<Self> {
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
        let cuda = CudaContext::new(attention)?;

        let weights = ModelWeights::load(
            model_dir,
            &cfg,
            prompt_builder.unique_label_token_ids(),
            scaling == Scaling::Checkpoint,
        )?;
        let (inv_freq_host, yarn_mscale) = cfg.compute_yarn_inv_freq();
        let scratch = ScratchBuffers::alloc(&cfg, &weights, scaling, max_seq_len, &inv_freq_host)?;
        // Guarantee all stream-0 weight & inv_freq H2D transfers complete before ctx->stream executes.
        cuda.sync_device()?;

        let load_s = t0.elapsed().as_secs_f64();
        tracing::info!(
            "Loaded Nemotron 3.5 Decision 8B (cuBLASLt FP8+NVFP4 + Fused QKV/MLP/Epilogues + CUDA Graphs) in {:.2}s | layers={} (FP8={}, NVFP4={}, fused_qkv={}/{}, fused_mlp={}/{}) | VRAM: weights={:.1} MiB, scratch={:.1} MiB (max_seq={})",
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
            packing: Packing::Off,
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
            let bucket = graph_bucket_for(length, self.max_seq_len, self.attention())
                .filter(|_| self.graphs_enabled);
            let mut reference = None;
            let mut warmup_ms = [0.0; 3];
            let mut max_delta = 0.0_f32;
            for (idx, elapsed) in warmup_ms.iter_mut().enumerate() {
                let result = self.run_built_prompt(&probe)?;
                *elapsed = result.latency_ms;
                let score = result.probabilities["true"];
                let baseline = *reference.get_or_insert(score);
                max_delta = max_delta.max((score - baseline).abs());
                if max_delta > 0.001 {
                    bail!("graph warmup score changed at length {length}: {baseline} -> {score}");
                }
                let captured = bucket.is_some_and(|b| self.cuda.graph_has(b));
                tracing::info!(
                    length,
                    ?bucket,
                    pass = idx + 1,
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
                        if graph && bucket.is_none() {
                            continue;
                        }
                        let previous = std::mem::replace(&mut self.graphs_enabled, graph);
                        let result = self.run_built_prompt(&probe);
                        self.graphs_enabled = previous;
                        let result = result?;
                        let score = result.probabilities["true"];
                        max_delta = max_delta.max((score - baseline).abs());
                        if max_delta > 0.001 {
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
                    "warmup_ms":warmup_ms,"max_delta":max_delta,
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

    // No operation after the last attention mixes rows under checkpoint scaling.
    // Fused gate/up leaves the compact residuals in aux untouched. Dynamic
    // scaling still needs every token to determine the activation maximum.
    fn compact_readout(&self) -> bool {
        self.scaling == Scaling::Checkpoint
            && self.attention() == Attention::Mma
            && self
                .weights
                .layers
                .last()
                .is_some_and(|l| matches!(l.gate_up, GateUpWeights::Fused(_)))
    }

    fn normalize_input(
        &self,
        residual: &DeviceBuf,
        delta: Option<&DeviceBuf>,
        norm: &DeviceBuf,
        grid_rows: usize,
        d_seq_len: Option<&DeviceBuf>,
    ) -> Result<()> {
        self.cuda.rmsnorm_fused_bf16(
            residual,
            delta,
            norm,
            &self.scratch.norm,
            (self.scaling != Scaling::Checkpoint).then_some(&self.scratch.d_absmax_bits),
            d_seq_len,
            grid_rows,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
        )
    }

    /// QKV and gate/up each consume one normalized activation when fused.
    /// A fixed checkpoint scale lets us compute its packed form in one pass.
    fn project_after_norm(
        &self,
        residual: &DeviceBuf,
        delta: Option<&DeviceBuf>,
        norm: &DeviceBuf,
        projection: &LinearWeight,
        grid_rows: usize,
        d_seq_len: Option<&DeviceBuf>,
    ) -> Result<()> {
        let (scale, scales) = match projection {
            LinearWeight::Fp8 {
                input_scale,
                in_dim: 4096,
                ..
            } => (*input_scale, None),
            LinearWeight::Nvfp4 {
                input_scale,
                in_dim: 4096,
                ..
            } => (*input_scale, Some(&self.scratch.act_scales_sw)),
            _ => (None, None),
        };
        let scratch = &self.scratch;
        let output = &scratch.wide_gu;
        if let Some(scale) =
            scale.filter(|_| self.scaling == Scaling::Checkpoint && self.cfg.hidden_size == 4096)
        {
            let m_pad = grid_rows.div_ceil(128) * 128;
            self.cuda.rmsnorm_quant_4096(
                residual,
                delta,
                norm,
                &scratch.act_q,
                scales,
                &scratch.d_act_scale,
                d_seq_len,
                grid_rows,
                m_pad,
                self.cfg.rms_norm_eps,
                scale,
            )?;
            project_quantized(&self.cuda, projection, scratch, output, grid_rows)
        } else {
            self.normalize_input(residual, delta, norm, grid_rows, d_seq_len)?;
            project_linear(
                &self.cuda,
                &scratch.norm,
                projection,
                scratch,
                output,
                grid_rows,
                d_seq_len,
                QuantSource::MaxReady,
                &mut QuantCache::None,
            )
        }
    }

    /// Execute the 34-layer Transformer + final RMSNorm forward pass.
    fn dispatch_transformer_layers(&self, grid_rows: usize, layout: Layout) -> Result<()> {
        let (batch_size, num_q_tiles) = match layout {
            Layout::Packed { prompts, tiles } => (prompts, tiles),
            _ => (1, grid_rows.div_ceil(ATTN_TILE_ROWS)),
        };
        let packed = matches!(layout, Layout::Packed { .. });
        let graph = matches!(layout, Layout::Graph);
        let d_seq_len = graph.then_some(&self.scratch.d_seq_len);
        let d_seq_offsets = (graph || packed).then_some(&self.scratch.d_seq_offsets);
        let d_pos_ids = packed.then_some(&self.scratch.d_pos_ids);
        let d_tile_seq_idx = packed.then_some(&self.scratch.d_tile_seq_idx);
        let d_tile_q_offset = packed.then_some(&self.scratch.d_tile_q_offset);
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

        for (layer_idx, layer) in self.weights.layers.iter().enumerate() {
            // The previous layer left its down projection in the norm buffer.
            let delta = (layer_idx > 0).then_some(&self.scratch.norm);
            // Fused QKV consumes the normalized input in one product. The
            // following RoPE kernel can reuse that storage for Q. Separate
            // projections still need the input for K and V.
            let query = match &layer.qkv {
                QkvWeights::Fused(w_qkv) => {
                    self.project_after_norm(
                        &self.scratch.x,
                        delta,
                        &layer.input_layernorm,
                        w_qkv,
                        grid_rows,
                        d_seq_len,
                    )?;
                    self.cuda.split_qkv_yarn_rope_l4(
                        &self.scratch.wide_gu,
                        &self.scratch.norm,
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
                    &self.scratch.norm
                }
                QkvWeights::Split { q, k, v } => {
                    self.normalize_input(
                        &self.scratch.x,
                        delta,
                        &layer.input_layernorm,
                        grid_rows,
                        d_seq_len,
                    )?;
                    let mut qcache = QuantCache::None;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        q,
                        &self.scratch,
                        &self.scratch.aux,
                        grid_rows,
                        d_seq_len,
                        QuantSource::MaxReady,
                        &mut qcache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        k,
                        &self.scratch,
                        &self.scratch.k,
                        grid_rows,
                        d_seq_len,
                        QuantSource::Values,
                        &mut qcache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        v,
                        &self.scratch,
                        &self.scratch.v,
                        grid_rows,
                        d_seq_len,
                        QuantSource::Values,
                        &mut qcache,
                    )?;
                    self.cuda.yarn_rope_l4(
                        &self.scratch.aux,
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
                    &self.scratch.aux
                }
            };

            let compact = layer_idx + 1 == num_layers && self.compact_readout();
            self.cuda.bidirectional_flash_attn(
                query,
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
                compact.then_some((&self.scratch.x, &self.scratch.aux, batch_size)),
            )?;

            // Dense readout rows occupy the first batch_size entries. No device
            // length is needed for the remaining projections, even during replay.
            let (residual, grid_rows, d_seq_len) = if compact {
                (&self.scratch.aux, batch_size, None)
            } else {
                (&self.scratch.x, grid_rows, d_seq_len)
            };
            let mut o_cache = QuantCache::None;
            project_linear(
                &self.cuda,
                &self.scratch.wide_gu,
                &layer.o_proj,
                &self.scratch,
                &self.scratch.norm,
                grid_rows,
                d_seq_len,
                QuantSource::Values,
                &mut o_cache,
            )?;

            let delta = Some(&self.scratch.norm);
            let (down_in, down_source) = match &layer.gate_up {
                GateUpWeights::Fused(w_gu) => {
                    self.project_after_norm(
                        residual,
                        delta,
                        &layer.post_attention_layernorm,
                        w_gu,
                        grid_rows,
                        d_seq_len,
                    )?;
                    if self.scaling == Scaling::Checkpoint {
                        // The scale is fixed. Round the activation to BF16 in the quantizer
                        // without writing a full intermediate to device memory.
                        (&self.scratch.wide_gu, QuantSource::GateUp)
                    } else {
                        self.cuda.swiglu_interleaved_absmax_bf16(
                            &self.scratch.wide_gu,
                            &self.scratch.aux,
                            Some(&self.scratch.d_absmax_bits),
                            d_seq_len,
                            grid_rows,
                            inter,
                        )?;
                        (&self.scratch.aux, QuantSource::MaxReady)
                    }
                }
                GateUpWeights::Split { gate, up } => {
                    self.normalize_input(
                        residual,
                        delta,
                        &layer.post_attention_layernorm,
                        grid_rows,
                        d_seq_len,
                    )?;
                    let mut mlp_cache = QuantCache::None;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        gate,
                        &self.scratch,
                        &self.scratch.wide_gu,
                        grid_rows,
                        d_seq_len,
                        QuantSource::MaxReady,
                        &mut mlp_cache,
                    )?;
                    project_linear(
                        &self.cuda,
                        &self.scratch.norm,
                        up,
                        &self.scratch,
                        &self.scratch.aux,
                        grid_rows,
                        d_seq_len,
                        QuantSource::Values,
                        &mut mlp_cache,
                    )?;
                    self.cuda.swiglu_bf16(
                        &self.scratch.wide_gu,
                        &self.scratch.aux,
                        &self.scratch.wide_gu,
                        d_seq_len,
                        grid_rows,
                        inter,
                    )?;
                    (&self.scratch.wide_gu, QuantSource::Values)
                }
            };

            let mut down_cache = QuantCache::None;
            project_linear(
                &self.cuda,
                down_in,
                &layer.down_proj,
                &self.scratch,
                &self.scratch.norm,
                grid_rows,
                d_seq_len,
                down_source,
                &mut down_cache,
            )?;

            if layer_idx + 1 == num_layers {
                self.cuda.rmsnorm_fused_bf16(
                    residual,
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
        for cand in built.candidates.iter() {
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

    fn dispatch_bucket(&self, bucket: usize) -> Result<GraphStep> {
        if self.cuda.graph_has(bucket) {
            self.cuda.graph_launch(bucket)?;
            return Ok(GraphStep::Replayed);
        }
        if self.graph_warmed.contains(&bucket) && !self.graph_failed.contains(&bucket) {
            // The first pass populated the cuBLASLt cache before capture.
            let capture = (|| {
                self.cuda.graph_begin_capture()?;
                if let Err(e) = self.dispatch_transformer_layers(bucket, Layout::Graph) {
                    self.cuda.graph_abort_capture();
                    return Err(e);
                }
                self.cuda.graph_end_capture(bucket)
            })();
            match capture {
                Ok(()) => {
                    self.cuda.graph_launch(bucket)?;
                    return Ok(GraphStep::Replayed);
                }
                Err(e) => {
                    tracing::warn!(
                        "CUDA Graph capture failed for bucket {} ({}); falling back to eager",
                        bucket,
                        e
                    );
                    self.dispatch_transformer_layers(bucket, Layout::Graph)?;
                    return Ok(GraphStep::CaptureFailed);
                }
            }
        }
        self.dispatch_transformer_layers(bucket, Layout::Graph)?;
        Ok(GraphStep::Warmed)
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
        let embeddings = (&self.scratch.x, self.host_embed_staging.as_slice());
        if let Some(bucket) = graph_bucket_for(seq_len, self.max_seq_len, self.attention())
            .filter(|_| self.graphs_enabled)
        {
            let length = i32::try_from(seq_len)?.to_le_bytes();
            let mut offsets = [0; 8];
            offsets[4..].copy_from_slice(&length);
            let uploads = [
                embeddings,
                (&self.scratch.d_seq_len, length.as_slice()),
                (&self.scratch.d_seq_offsets, offsets.as_slice()),
            ];
            let step = self
                .cuda
                .with_uploads(&uploads, || self.dispatch_bucket(bucket))?;
            match step {
                GraphStep::Warmed => {
                    self.graph_warmed.insert(bucket);
                }
                GraphStep::CaptureFailed => {
                    self.graph_failed.insert(bucket);
                }
                GraphStep::Replayed => {}
            }
        } else {
            self.cuda.with_uploads(&[embeddings], || {
                self.dispatch_transformer_layers(seq_len, Layout::Single)
            })?;
        }
        let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.decode_readout_row(
            built,
            if self.compact_readout() {
                0
            } else {
                seq_len - 1
            },
            latency_ms,
        )
    }

    /// Direct CLI inference uses the same grouping policy as the HTTP queue.
    pub fn run_built_prompts_batch(
        &mut self,
        prompts: &[&BuiltPrompt],
    ) -> Result<Vec<DecisionResult>> {
        let mut out = Vec::with_capacity(prompts.len());
        for group in self.packing.groups(prompts, self.max_seq_len) {
            out.extend(self.run_group(group)?);
        }
        Ok(out)
    }

    /// Run one preselected group. Never combine prompts from separate requests.
    pub fn run_group(&mut self, prompts: &[&BuiltPrompt]) -> Result<Vec<DecisionResult>> {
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

        // Pack token IDs, cumulative offsets, local RoPE positions, and attention Q-tile map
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
            let n_tiles = len.div_ceil(ATTN_TILE_ROWS);
            for t in 0..n_tiles {
                tile_seq_idx.push(i32::try_from(b)?);
                tile_q_offset.push(i32::try_from(t * ATTN_TILE_ROWS)?);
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
        self.cuda.with_uploads(
            &[
                (&self.scratch.x, &self.host_embed_staging),
                (&self.scratch.d_seq_offsets, &seq_offsets_bytes),
                (&self.scratch.d_pos_ids, &pos_ids_bytes),
                (&self.scratch.d_tile_seq_idx, &tile_seq_idx_bytes),
                (&self.scratch.d_tile_q_offset, &tile_q_offset_bytes),
            ],
            || {
                self.dispatch_transformer_layers(
                    total_tokens,
                    Layout::Packed {
                        prompts: prompts.len(),
                        tiles: tile_seq_idx.len(),
                    },
                )
            },
        )?;
        let batch_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let amortized_ms = batch_ms / (prompts.len() as f64);

        let mut results = Vec::with_capacity(prompts.len());
        for (b, p) in prompts.iter().enumerate() {
            let readout_row = if self.compact_readout() {
                b
            } else {
                (seq_offsets[b + 1] as usize) - 1
            };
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
    d_seq_len: Option<&DeviceBuf>,
    source: QuantSource,
    qcache: &mut QuantCache,
) -> Result<()> {
    let input_ptr = input.as_ptr() as usize;
    if input_ptr == output.as_ptr() as usize {
        bail!("project_linear input and output buffers must not alias");
    }
    let dynamic_seq = d_seq_len.is_some();
    // Always clear whole activation tiles. For graphs, seq_len is the
    // matrix height and d_seq_len selects its active rows.
    let m_pad = seq_len.div_ceil(128) * 128;
    match weight {
        LinearWeight::Fp8 {
            input_scale,
            in_dim,
            ..
        } => {
            let want = QuantCache::Fp8 {
                input_ptr,
                seq_len,
                in_dim: *in_dim,
                dynamic_seq,
                gate_up: source == QuantSource::GateUp,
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
                    source,
                    input_scale.unwrap_or(0.0),
                )?;
                *qcache = want;
            }
        }
        LinearWeight::Nvfp4 {
            input_scale,
            in_dim,
            ..
        } => {
            let want = QuantCache::Nvfp4 {
                input_ptr,
                seq_len,
                in_dim: *in_dim,
                dynamic_seq,
                gate_up: source == QuantSource::GateUp,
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
                    source,
                    input_scale.unwrap_or(0.0),
                )?;
                *qcache = want;
            }
        }
    }
    project_quantized(cuda, weight, scratch, output, seq_len)
}

fn project_quantized(
    cuda: &CudaContext,
    weight: &LinearWeight,
    scratch: &ScratchBuffers,
    output: &DeviceBuf,
    rows: usize,
) -> Result<()> {
    let m_pad = matrix_rows(rows, cuda.attention);
    match weight {
        LinearWeight::Fp8 {
            weight: w_fp8,
            weight_scale,
            out_dim,
            in_dim,
            ..
        } => cuda.gemm_fp8_lt(
            &scratch.act_q,
            &scratch.d_act_scale,
            w_fp8,
            weight_scale,
            output,
            m_pad,
            *out_dim,
            *in_dim,
            &scratch.lt_workspace,
        ),
        LinearWeight::Nvfp4 {
            weight: w_fp4,
            weight_scale_sw,
            weight_scale_2,
            out_dim,
            in_dim,
            ..
        } => cuda.gemm_nvfp4_lt(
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
        ),
    }
}

#[cfg(all(test, not(feature = "cpu_stub")))]
mod projection_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aux_covers_compact_and_fallback_layouts() {
        for qkv in [true, false] {
            for gate_up in [true, false] {
                let shape = |scaling| aux_shape(8192, 4096, 14336, qkv, gate_up, scaling);
                assert_eq!(shape(Scaling::Dynamic), (8192, 14336));
                let expected = match (qkv, gate_up) {
                    (true, true) => (MAX_BATCH_PROMPTS, 4096),
                    (false, true) => (8192, 4096),
                    (_, false) => (8192, 14336),
                };
                assert_eq!(shape(Scaling::Checkpoint), expected);
            }
        }
        // The split Q projection may be wider than a custom MLP.
        assert_eq!(
            aux_shape(1152, 4096, 2048, false, false, Scaling::Checkpoint),
            (1152, 4096)
        );
    }

    #[test]
    fn packing_respects_order_and_splits_large_groups() {
        let prompts = [256, 640, 449, 448, 1100, 1, 127].map(|n| BuiltPrompt {
            token_ids: vec![101; n],
            candidates: Arc::from([]),
            temperature: 1.0,
        });
        let refs = prompts.iter().collect::<Vec<_>>();
        let groups = |mode: Packing| {
            mode.groups(&refs, 4096)
                .map(|g| g.iter().map(|p| p.token_ids.len()).sum::<usize>())
                .collect::<Vec<_>>()
        };
        assert_eq!(groups(Packing::Off), [256, 640, 449, 448, 1100, 1, 127]);
        assert_eq!(groups(Packing::Short), [896, 449, 448, 1100, 128]);
        assert_eq!(groups(Packing::All), [3021]);
        assert_eq!(Packing::Short.groups(&[], 4096).count(), 0);
        let lengths = |limit| {
            Packing::All
                .groups(&refs, limit)
                .map(<[_]>::len)
                .collect::<Vec<_>>()
        };
        assert_eq!(lengths(1024), [2, 2, 1, 2]);
        assert_eq!(lengths(896), [2, 1, 1, 1, 2]);
        let many = vec![&prompts[5]; MAX_BATCH_PROMPTS + 1];
        assert_eq!(
            Packing::All
                .groups(&many, 4096)
                .map(<[_]>::len)
                .collect::<Vec<_>>(),
            [MAX_BATCH_PROMPTS, 1]
        );
    }

    #[test]
    fn graph_buckets_cover_full_chunks_and_respect_scratch() {
        let graph_bucket_for = |n, cap| super::graph_bucket_for(n, cap, Attention::Mma);
        assert_eq!(graph_bucket_for(2048, 8192), Some(2048));
        assert_eq!(graph_bucket_for(2252, 4096), Some(2304));
        assert_eq!(graph_bucket_for(2049, 2049), Some(2176));
        assert_eq!(graph_bucket_for(2177, 2176), None);
        assert_eq!(graph_bucket_for(2305, 4096), None);
        let cuda = include_str!("../cuda/kernels.cu");
        assert!(cuda.contains(&format!("m <= {GRAPH_LIMIT}")));
        for length in 1..=GRAPH_LIMIT {
            let storage = length.div_ceil(128) * 128;
            let rows = graph_bucket_for(length, 8192).unwrap();
            assert!(rows >= length && rows <= storage && rows % 64 == 0);
            assert_eq!(rows, matrix_rows(length, Attention::Mma));
            assert_eq!(matrix_rows(rows, Attention::Mma), rows);
            assert_eq!(
                super::graph_bucket_for(length, 8192, Attention::Wmma),
                Some(storage)
            );
        }
        assert_eq!(graph_bucket_for(1, 8192), Some(128));
        assert_eq!(graph_bucket_for(146, 8192), Some(256));
        assert_eq!(graph_bucket_for(256, 8192), Some(256));
        for end in [320, 448, 576] {
            assert_eq!(graph_bucket_for(end - 63, 8192), Some(end));
            assert_eq!(graph_bucket_for(end, 8192), Some(end));
            assert_eq!(graph_bucket_for(end + 1, 8192), Some(end + 64));
        }
        assert_eq!(graph_bucket_for(641, 8192), Some(768));
        assert_eq!(graph_bucket_for(0, 8192), None);
        assert_eq!(graph_bucket_for(1026, 1025), None);
    }
}
