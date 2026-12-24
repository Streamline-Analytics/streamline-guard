use crate::config::ModelConfig;
use crate::cuda_ffi::DeviceBuf;
use anyhow::{bail, Context, Result};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub enum LinearWeight {
    Fp8 {
        input_scale: Option<f32>,
        weight: DeviceBuf,       // [out_dim, in_dim] F8_E4M3
        weight_scale: DeviceBuf, // [1] F32 device scalar for cuBLASLt
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
        input_scale: Option<f32>,
        weight: DeviceBuf,          // [out_dim, in_dim / 2] U8
        weight_scale_sw: DeviceBuf, // [out_dim, in_dim / 16] F8_E4M3 swizzled 128x4 for cuBLASLt VEC16_UE4M3
        weight_scale_2: f32,
        out_dim: usize,
        in_dim: usize,
    },
}

impl LinearWeight {
    pub fn vram_bytes(&self) -> usize {
        match self {
            LinearWeight::Fp8 {
                weight,
                weight_scale,
                ..
            } => weight.bytes() + weight_scale.bytes(),
            LinearWeight::Nvfp4 {
                weight,
                weight_scale_sw,
                ..
            } => weight.bytes() + weight_scale_sw.bytes(),
        }
    }
}

/// Swizzle logical `[rows, k_blocks]` row-major `UE4M3` scale factors into NVIDIA Blackwell's
/// `128x4` tile layout expected by `CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3`.
fn append_nvfp4_scales(out: &mut Vec<u8>, raw: &[u8], rows: usize, k_blocks: usize) -> Result<()> {
    if rows == 0 || k_blocks == 0 || !rows.is_multiple_of(128) || !k_blocks.is_multiple_of(4) {
        bail!(
            "NVFP4 swizzle requires non-zero rows ({}) % 128 == 0 and k_blocks ({}) % 4 == 0",
            rows,
            k_blocks
        );
    }
    let expected = rows
        .checked_mul(k_blocks)
        .ok_or_else(|| anyhow::anyhow!("NVFP4 scale size overflow"))?;
    if raw.len() != expected {
        bail!("NVFP4 scale length {} != expected {}", raw.len(), expected);
    }
    // Each input projection spans whole 128-row tiles. Write directly to
    // the next part of the fused buffer, four adjacent scale bytes at a time.
    let start = out.len();
    out.try_reserve(expected).context("reserve NVFP4 scales")?;
    out.resize(start + expected, 0);
    let width = k_blocks / 4;
    let source = raw.as_chunks::<4>().0;
    let target = out[start..].as_chunks_mut::<4>().0;
    for (src, dst) in source
        .chunks_exact(128 * width)
        .zip(target.chunks_exact_mut(128 * width))
    {
        for (column, tile) in dst.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            for (group, four) in tile.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                for (sub, word) in four.iter_mut().enumerate() {
                    let row = group + sub * 32;
                    *word = src[row * width + column];
                }
            }
        }
    }
    Ok(())
}

pub enum QkvWeights {
    Fused(LinearWeight),
    Split {
        q: LinearWeight,
        k: LinearWeight,
        v: LinearWeight,
    },
}

impl QkvWeights {
    pub fn vram_bytes(&self) -> usize {
        match self {
            QkvWeights::Fused(w) => w.vram_bytes(),
            QkvWeights::Split { q, k, v } => q.vram_bytes() + k.vram_bytes() + v.vram_bytes(),
        }
    }
}

pub enum GateUpWeights {
    Fused(LinearWeight),
    Split {
        gate: LinearWeight,
        up: LinearWeight,
    },
}

impl GateUpWeights {
    pub fn vram_bytes(&self) -> usize {
        match self {
            GateUpWeights::Fused(w) => w.vram_bytes(),
            GateUpWeights::Split { gate, up } => gate.vram_bytes() + up.vram_bytes(),
        }
    }
}

pub struct TransformerLayerWeights {
    pub input_layernorm: DeviceBuf,
    pub qkv: QkvWeights,
    pub o_proj: LinearWeight,
    pub post_attention_layernorm: DeviceBuf,
    pub gate_up: GateUpWeights,
    pub down_proj: LinearWeight,
}

impl TransformerLayerWeights {
    pub fn vram_bytes(&self) -> usize {
        self.input_layernorm.bytes()
            + self.qkv.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.post_attention_layernorm.bytes()
            + self.gate_up.vram_bytes()
            + self.down_proj.vram_bytes()
    }
}

pub struct ModelWeights {
    mmap: Mmap,
    embed_byte_offset: usize,
    embed_row_bytes: usize,
    vocab_size: usize,
    /// Pre-converted FP32 `lm_head` rows for ONLY the `decision.json` candidate label token IDs (~4 MiB CPU RAM).
    lm_head_label_rows: HashMap<u32, Vec<f32>>,
    pub layers: Vec<TransformerLayerWeights>,
    pub final_norm: DeviceBuf,
    pub vram_bytes: usize,
    pub fp8_count: usize,
    pub nvfp4_count: usize,
    pub fused_qkv_layers: usize,
    pub fused_mlp_layers: usize,
}

impl ModelWeights {
    #[cfg(all(test, not(feature = "cpu_stub")))]
    pub(crate) fn checkpoint(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.mmap)?)
    }

    pub fn load(
        model_dir: &Path,
        cfg: &ModelConfig,
        candidate_token_ids: &[u32],
        checkpoint_scaling: bool,
    ) -> Result<Self> {
        let st_path = model_dir.join("model.safetensors");
        let file = File::open(&st_path)
            .with_context(|| format!("Failed to open {}", st_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap {}", st_path.display()))?;
        let mmap_base = mmap.as_ptr() as usize;

        let st = SafeTensors::deserialize(&mmap).with_context(|| {
            format!(
                "Failed to parse safetensors header in {}",
                st_path.display()
            )
        })?;

        // 1. Validate embed_tokens on CPU mmap (zero GPU VRAM!)
        let embed = st
            .tensor("model.embed_tokens.weight")
            .context("Missing model.embed_tokens.weight")?;
        if embed.dtype() != Dtype::BF16 || embed.shape() != [cfg.vocab_size, cfg.hidden_size] {
            bail!(
                "Unexpected embed_tokens dtype/shape: {:?} {:?}",
                embed.dtype(),
                embed.shape()
            );
        }
        let embed_data = embed.data();
        let embed_byte_offset = (embed_data.as_ptr() as usize)
            .checked_sub(mmap_base)
            .ok_or_else(|| anyhow::anyhow!("embed_tokens pointer outside mmap"))?;
        let embed_row_bytes = cfg
            .hidden_size
            .checked_mul(2)
            .ok_or_else(|| anyhow::anyhow!("embed_row_bytes overflow"))?;
        let total_embed_bytes = cfg
            .vocab_size
            .checked_mul(embed_row_bytes)
            .ok_or_else(|| anyhow::anyhow!("total_embed_bytes overflow"))?;
        let embed_end = embed_byte_offset
            .checked_add(total_embed_bytes)
            .ok_or_else(|| anyhow::anyhow!("embed_end overflow"))?;
        if embed_end > mmap.len() {
            bail!("embed_tokens slice exceeds mmap length");
        }

        // 2. Extract ONLY candidate label rows of lm_head into FP32 on CPU (~4 MiB!)
        let lm_head = st
            .tensor("lm_head.weight")
            .context("Missing lm_head.weight")?;
        if lm_head.dtype() != Dtype::BF16 || lm_head.shape() != [cfg.vocab_size, cfg.hidden_size] {
            bail!(
                "Unexpected lm_head dtype/shape: {:?} {:?}",
                lm_head.dtype(),
                lm_head.shape()
            );
        }
        let lm_bytes = lm_head.data();
        let mut lm_head_label_rows = HashMap::with_capacity(candidate_token_ids.len());
        for &tid in candidate_token_ids {
            let idx = tid as usize;
            if idx >= cfg.vocab_size {
                bail!(
                    "Candidate token_id {} >= vocab_size {}",
                    tid,
                    cfg.vocab_size
                );
            }
            let start = idx
                .checked_mul(embed_row_bytes)
                .ok_or_else(|| anyhow::anyhow!("lm_head offset overflow"))?;
            let end = start
                .checked_add(embed_row_bytes)
                .ok_or_else(|| anyhow::anyhow!("lm_head end overflow"))?;
            let row_slice = &lm_bytes[start..end];
            let mut row_f32 = Vec::with_capacity(cfg.hidden_size);
            for chunk in row_slice.as_chunks::<2>().0 {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                row_f32.push(bf16::from_bits(bits).to_f32());
            }
            lm_head_label_rows.insert(tid, row_f32);
        }

        // 3. Upload final RMSNorm
        let final_norm = upload_bf16_1d(&st, "model.norm.weight", cfg.hidden_size)?;

        // 4. Upload all 34 transformer layers (native FP8 + pre-swizzled Blackwell NVFP4, fused QKV & Gate+Up)
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut uploads = ProjectionUploads {
            checkpoint_scaling,
            ..Default::default()
        };
        let mut fused_qkv_layers = 0usize;
        let mut fused_mlp_layers = 0usize;
        let mut vram_bytes = final_norm.bytes();

        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let input_layernorm =
                upload_bf16_1d(&st, &format!("{p}.input_layernorm.weight"), cfg.hidden_size)?;

            let q_pref = format!("{p}.self_attn.q_proj");
            let k_pref = format!("{p}.self_attn.k_proj");
            let v_pref = format!("{p}.self_attn.v_proj");
            let qkv = if let Some(fused) = try_upload_fused_linear(
                &st,
                &[
                    (&q_pref, cfg.hidden_size),
                    (&k_pref, kv_dim),
                    (&v_pref, kv_dim),
                ],
                cfg.hidden_size,
                &mut uploads,
            )? {
                fused_qkv_layers += 1;
                QkvWeights::Fused(fused)
            } else {
                QkvWeights::Split {
                    q: upload_linear(&st, &q_pref, cfg.hidden_size, cfg.hidden_size, &mut uploads)?,
                    k: upload_linear(&st, &k_pref, kv_dim, cfg.hidden_size, &mut uploads)?,
                    v: upload_linear(&st, &v_pref, kv_dim, cfg.hidden_size, &mut uploads)?,
                }
            };

            let o_proj = upload_linear(
                &st,
                &format!("{p}.self_attn.o_proj"),
                cfg.hidden_size,
                cfg.hidden_size,
                &mut uploads,
            )?;
            let post_attention_layernorm = upload_bf16_1d(
                &st,
                &format!("{p}.post_attention_layernorm.weight"),
                cfg.hidden_size,
            )?;

            let g_pref = format!("{p}.mlp.gate_proj");
            let u_pref = format!("{p}.mlp.up_proj");
            let gate_up = if let Some(fused) = try_upload_fused_linear(
                &st,
                &[
                    (&g_pref, cfg.intermediate_size),
                    (&u_pref, cfg.intermediate_size),
                ],
                cfg.hidden_size,
                &mut uploads,
            )? {
                fused_mlp_layers += 1;
                GateUpWeights::Fused(fused)
            } else {
                GateUpWeights::Split {
                    gate: upload_linear(
                        &st,
                        &g_pref,
                        cfg.intermediate_size,
                        cfg.hidden_size,
                        &mut uploads,
                    )?,
                    up: upload_linear(
                        &st,
                        &u_pref,
                        cfg.intermediate_size,
                        cfg.hidden_size,
                        &mut uploads,
                    )?,
                }
            };

            let down_proj = upload_linear(
                &st,
                &format!("{p}.mlp.down_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                &mut uploads,
            )?;

            let layer = TransformerLayerWeights {
                input_layernorm,
                qkv,
                o_proj,
                post_attention_layernorm,
                gate_up,
                down_proj,
            };
            vram_bytes += layer.vram_bytes();
            layers.push(layer);
        }

        Ok(Self {
            mmap,
            embed_byte_offset,
            embed_row_bytes,
            vocab_size: cfg.vocab_size,
            lm_head_label_rows,
            layers,
            final_norm,
            vram_bytes,
            fp8_count: uploads.fp8_count,
            nvfp4_count: uploads.nvfp4_count,
            fused_qkv_layers,
            fused_mlp_layers,
        })
    }

    /// Gather BF16 embedding rows for `token_ids` directly from CPU mmap into a contiguous host byte buffer.
    pub fn gather_embeddings(&self, token_ids: &[u32], out_bytes: &mut Vec<u8>) -> Result<()> {
        out_bytes.clear();
        let total = token_ids
            .len()
            .checked_mul(self.embed_row_bytes)
            .ok_or_else(|| anyhow::anyhow!("embedding staging size overflow"))?;
        out_bytes.reserve(total);
        for &tid in token_ids {
            let idx = tid as usize;
            if idx >= self.vocab_size {
                bail!("Input token_id {} >= vocab_size {}", tid, self.vocab_size);
            }
            let start = self.embed_byte_offset + idx * self.embed_row_bytes;
            let end = start + self.embed_row_bytes;
            out_bytes.extend_from_slice(&self.mmap[start..end]);
        }
        Ok(())
    }

    /// Compute exact FP32 dot product between final hidden state (`[hidden_size]`) and a candidate `lm_head` row.
    pub fn candidate_logit(&self, hidden_f32: &[f32], token_id: u32) -> Result<f32> {
        let row = self.lm_head_label_rows.get(&token_id).ok_or_else(|| {
            anyhow::anyhow!("Candidate token_id {} not preloaded in lm_head", token_id)
        })?;
        if hidden_f32.len() != row.len() {
            bail!(
                "Hidden size mismatch: {} != {}",
                hidden_f32.len(),
                row.len()
            );
        }
        let mut acc = 0.0f32;
        for (&h, &w) in hidden_f32.iter().zip(row.iter()) {
            acc += h * w;
        }
        Ok(acc)
    }
}

fn upload_bf16_1d(st: &SafeTensors<'_>, name: &str, expected_len: usize) -> Result<DeviceBuf> {
    let t = st
        .tensor(name)
        .with_context(|| format!("Missing tensor {name}"))?;
    if t.dtype() != Dtype::BF16 || t.shape() != [expected_len] {
        bail!(
            "Unexpected {name} dtype/shape: {:?} {:?} (expected BF16 [{}])",
            t.dtype(),
            t.shape(),
            expected_len
        );
    }
    DeviceBuf::from_host_bytes(t.data())
}

fn read_scalar_f32(st: &SafeTensors<'_>, name: &str) -> Result<f32> {
    let t = st
        .tensor(name)
        .with_context(|| format!("Missing scalar tensor {name}"))?;
    if t.dtype() != Dtype::F32 || t.data().len() != 4 {
        bail!(
            "Unexpected scalar {name}: dtype={:?}, len={}",
            t.dtype(),
            t.data().len()
        );
    }
    let val = f32::from_le_bytes(t.data()[0..4].try_into().unwrap());
    if !val.is_finite() || val <= 0.0 {
        bail!("Invalid non-finite or non-positive scale in {name}: {val}");
    }
    Ok(val)
}

/// Only lives during model load. Reuse one ordinary host allocation for all
/// projections, including one-part matrices. Copying directly from a file
/// mapping into CUDA can be much slower on GB10. The synchronous upload stages
/// the bytes before we reuse the buffer.
#[derive(Default)]
struct ProjectionUploads {
    checkpoint_scaling: bool,
    fp8_count: usize,
    nvfp4_count: usize,
    weights: Vec<u8>,
    scales: Vec<u8>,
}

impl ProjectionUploads {
    fn start_matrix(&mut self, rows: usize, bytes_per_row: usize) -> Result<()> {
        let size = rows
            .checked_mul(bytes_per_row)
            .context("projection size overflow")?;
        self.weights.clear();
        self.scales.clear();
        self.weights
            .try_reserve_exact(size)
            .context("reserve projection staging")?;
        Ok(())
    }
}

/// Fuse multiple row-aligned linear projections (e.g. Q+K+V or Gate+Up) into a single
/// bit-exact `LinearWeight` when all components share the exact same dtype and global scale.
/// Returns `Ok(None)` if scales or dtypes differ so the caller falls back to split GEMMs.
fn try_upload_fused_linear(
    st: &SafeTensors<'_>,
    parts: &[(&str, usize)],
    in_dim: usize,
    uploads: &mut ProjectionUploads,
) -> Result<Option<LinearWeight>> {
    if parts.is_empty() {
        return Ok(None);
    }
    let input_scale = if uploads.checkpoint_scaling {
        let first = read_scalar_f32(st, &format!("{}.input_scale", parts[0].0))?;
        for &(prefix, _) in &parts[1..] {
            if read_scalar_f32(st, &format!("{prefix}.input_scale"))? != first {
                return Ok(None);
            }
        }
        Some(first)
    } else {
        None
    };
    let first_w = st
        .tensor(&format!("{}.weight", parts[0].0))
        .with_context(|| format!("Missing {}.weight", parts[0].0))?;
    let dtype = first_w.dtype();
    let total_out = parts
        .iter()
        .try_fold(0usize, |total, (_, rows)| total.checked_add(*rows))
        .context("projection row count overflow")?;

    match dtype {
        Dtype::F8_E4M3 => {
            if total_out == 0
                || !total_out.is_multiple_of(8)
                || in_dim == 0
                || !in_dim.is_multiple_of(16)
            {
                return Ok(None);
            }
            let base_scale = read_scalar_f32(st, &format!("{}.weight_scale", parts[0].0))?;
            uploads.start_matrix(total_out, in_dim)?;
            for &(prefix, out_dim) in parts {
                let w_name = format!("{prefix}.weight");
                let w = st
                    .tensor(&w_name)
                    .with_context(|| format!("Missing {w_name}"))?;
                if w.dtype() != Dtype::F8_E4M3 {
                    return Ok(None);
                }
                if w.shape() != [out_dim, in_dim] {
                    bail!(
                        "Unexpected FP8 shape for {w_name}: {:?} != [{}, {}]",
                        w.shape(),
                        out_dim,
                        in_dim
                    );
                }
                let s = read_scalar_f32(st, &format!("{prefix}.weight_scale"))?;
                if s.to_bits() != base_scale.to_bits() {
                    return Ok(None);
                }
                uploads.weights.extend_from_slice(w.data());
            }
            let weight = DeviceBuf::from_host_bytes(&uploads.weights)?;
            let weight_scale = DeviceBuf::from_host_bytes(&base_scale.to_le_bytes())?;
            uploads.fp8_count += parts.len();
            Ok(Some(LinearWeight::Fp8 {
                input_scale,
                weight,
                weight_scale,
                out_dim: total_out,
                in_dim,
            }))
        }
        Dtype::U8 => {
            if total_out < 128
                || !total_out.is_multiple_of(128)
                || in_dim < 64
                || !in_dim.is_multiple_of(64)
            {
                return Ok(None);
            }
            let k_blocks = in_dim / 16;
            let base_scale_2 = read_scalar_f32(st, &format!("{}.weight_scale_2", parts[0].0))?;
            uploads.start_matrix(total_out, in_dim / 2)?;
            for &(prefix, out_dim) in parts {
                if out_dim < 128 || out_dim % 128 != 0 {
                    return Ok(None);
                }
                let w_name = format!("{prefix}.weight");
                let w = st
                    .tensor(&w_name)
                    .with_context(|| format!("Missing {w_name}"))?;
                if w.dtype() != Dtype::U8 {
                    return Ok(None);
                }
                if w.shape() != [out_dim, in_dim / 2] {
                    bail!(
                        "Unexpected NVFP4 weight shape for {w_name}: {:?} != [{}, {}]",
                        w.shape(),
                        out_dim,
                        in_dim / 2
                    );
                }
                let ws_name = format!("{prefix}.weight_scale");
                let ws = st
                    .tensor(&ws_name)
                    .with_context(|| format!("Missing {ws_name}"))?;
                if ws.dtype() != Dtype::F8_E4M3 || ws.shape() != [out_dim, k_blocks] {
                    bail!(
                        "Unexpected NVFP4 scale {ws_name}: {:?} {:?} != F8_E4M3 [{}, {}]",
                        ws.dtype(),
                        ws.shape(),
                        out_dim,
                        k_blocks
                    );
                }
                if let Some(bad) = ws.data().iter().copied().find(|&b| b >= 0x7F) {
                    bail!(
                        "Invalid NVFP4 UE4M3 scale byte 0x{bad:02X} in {ws_name} (expected unsigned non-NaN 0x00..=0x7E)"
                    );
                }
                let s2 = read_scalar_f32(st, &format!("{prefix}.weight_scale_2"))?;
                if s2.to_bits() != base_scale_2.to_bits() {
                    return Ok(None);
                }
                uploads.weights.extend_from_slice(w.data());
                append_nvfp4_scales(&mut uploads.scales, ws.data(), out_dim, k_blocks)?;
            }
            let weight = DeviceBuf::from_host_bytes(&uploads.weights)?;
            let weight_scale_sw = DeviceBuf::from_host_bytes(&uploads.scales)?;
            uploads.nvfp4_count += parts.len();
            Ok(Some(LinearWeight::Nvfp4 {
                input_scale,
                weight,
                weight_scale_sw,
                weight_scale_2: base_scale_2,
                out_dim: total_out,
                in_dim,
            }))
        }
        _ => Ok(None),
    }
}

fn upload_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    uploads: &mut ProjectionUploads,
) -> Result<LinearWeight> {
    try_upload_fused_linear(st, &[(prefix, out_dim)], in_dim, uploads)?.with_context(|| {
        format!(
            "unsupported projection format or dimensions at {prefix}.weight [{out_dim}, {in_dim}]"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_match_independent_byte_offsets_for_every_tile() {
        let rows = 256;
        for kb in [4, 8, 256, 896] {
            let raw: Vec<_> = (0..rows * kb).map(|i| (i % 251) as u8).collect();
            let mut out = Vec::new();
            append_nvfp4_scales(&mut out, &raw, rows, kb).unwrap();
            assert_eq!(out.len(), raw.len());
            for r in 0..rows {
                for c in 0..kb {
                    let tile = (r / 128) * (kb / 4) + c / 4;
                    let dst = tile * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + c % 4;
                    assert_eq!(out[dst], raw[r * kb + c]);
                }
            }
        }
    }

    #[test]
    fn matrix_staging_is_reusable_after_partial_fusion() {
        let mut uploads = ProjectionUploads::default();
        uploads.start_matrix(128, 64).unwrap();
        uploads.weights.extend_from_slice(&[1; 64]);
        let capacity = uploads.weights.capacity();
        append_nvfp4_scales(&mut uploads.scales, &[2; 512], 128, 4).unwrap();
        uploads.start_matrix(8, 16).unwrap();
        assert!(uploads.scales.is_empty() && uploads.weights.is_empty());
        assert_eq!(uploads.weights.capacity(), capacity);
        assert!(uploads.start_matrix(usize::MAX, 2).is_err());
        for (rows, blocks) in [(0, 4), (128, 1), (120, 4), (128, 8), (128, usize::MAX - 3)] {
            assert!(append_nvfp4_scales(&mut uploads.scales, &[0; 512], rows, blocks).is_err());
            assert!(uploads.scales.is_empty());
        }
    }

    #[test]
    fn incompatible_fusion_and_invalid_scales_stop_before_cuda_upload() -> Result<()> {
        use safetensors::tensor::{serialize, TensorView};
        let one = 1.0_f32.to_le_bytes();
        let two = 2.0_f32.to_le_bytes();
        let scalar = TensorView::new(Dtype::F32, vec![], &one)?;
        let fp8 = TensorView::new(Dtype::F8_E4M3, vec![8, 16], &[1; 128])?;
        let data = serialize(
            [
                ("a.weight", fp8.clone()),
                ("a.weight_scale", scalar.clone()),
                ("b.weight", fp8),
                ("b.weight_scale", TensorView::new(Dtype::F32, vec![], &two)?),
                (
                    "c.weight",
                    TensorView::new(Dtype::U8, vec![128, 32], &[0; 4096])?,
                ),
                (
                    "c.weight_scale",
                    TensorView::new(Dtype::F8_E4M3, vec![128, 4], &[0x7f; 512])?,
                ),
                ("c.weight_scale_2", scalar),
            ],
            &None,
        )?;
        let st = SafeTensors::deserialize(&data)?;
        let mut u = ProjectionUploads::default();
        assert!(try_upload_fused_linear(&st, &[("a", 8), ("b", 8)], 16, &mut u)?.is_none());
        let error = upload_linear(&st, "c", 128, 64, &mut u)
            .err()
            .expect("NaN scale");
        assert!(error.to_string().contains("Invalid NVFP4 UE4M3 scale byte"));
        assert!(u.weights.is_empty() && u.scales.is_empty());
        assert_eq!((u.fp8_count, u.nvfp4_count), (0, 0));
        Ok(())
    }

    #[test]
    fn swizzle_nvfp4_scales_row_concat_matches_tile_concat() {
        let kb = 16;
        let a: Vec<u8> = (0..(128 * kb)).map(|i| (i % 120) as u8).collect();
        let b: Vec<u8> = (0..(256 * kb)).map(|i| ((i + 7) % 120) as u8).collect();
        let mut combined_raw = Vec::with_capacity(a.len() + b.len());
        combined_raw.extend_from_slice(&a);
        combined_raw.extend_from_slice(&b);
        let mut sw_combined = Vec::new();
        append_nvfp4_scales(&mut sw_combined, &combined_raw, 384, kb).unwrap();
        let mut sw_concat = Vec::new();
        append_nvfp4_scales(&mut sw_concat, &a, 128, kb).unwrap();
        append_nvfp4_scales(&mut sw_concat, &b, 256, kb).unwrap();
        assert_eq!(sw_combined, sw_concat);
    }
}
