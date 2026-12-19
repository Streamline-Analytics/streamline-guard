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
        weight: DeviceBuf,       // [out_dim, in_dim] F8_E4M3
        weight_scale: DeviceBuf, // [1] F32 device scalar for cuBLASLt
        out_dim: usize,
        in_dim: usize,
    },
    Nvfp4 {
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
pub fn swizzle_nvfp4_scales(raw: &[u8], rows: usize, k_blocks: usize) -> Result<Vec<u8>> {
    if rows == 0 || k_blocks == 0 || rows % 128 != 0 || k_blocks % 4 != 0 {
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
    let mut out = vec![0u8; expected];
    let tiles_per_row = k_blocks / 4;
    for r in 0..rows {
        let r_tile = r >> 7;
        let r_in = r & 127;
        let grp = r_in & 31;
        let sub = r_in >> 5;
        let row_base = r * k_blocks;
        for c in 0..k_blocks {
            let c_tile = c >> 2;
            let c_in = c & 3;
            let tile_idx = r_tile * tiles_per_row + c_tile;
            let dst = tile_idx * 512 + grp * 16 + sub * 4 + c_in;
            out[dst] = raw[row_base + c];
        }
    }
    Ok(out)
}

pub struct TransformerLayerWeights {
    pub input_layernorm: DeviceBuf,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub post_attention_layernorm: DeviceBuf,
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl TransformerLayerWeights {
    pub fn vram_bytes(&self) -> usize {
        self.input_layernorm.bytes()
            + self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.o_proj.vram_bytes()
            + self.post_attention_layernorm.bytes()
            + self.gate_proj.vram_bytes()
            + self.up_proj.vram_bytes()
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
}

impl ModelWeights {
    pub fn load(
        model_dir: &Path,
        cfg: &ModelConfig,
        candidate_token_ids: &[u32],
    ) -> Result<Self> {
        let st_path = model_dir.join("model.safetensors");
        let file = File::open(&st_path)
            .with_context(|| format!("Failed to open {}", st_path.display()))?;
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("Failed to mmap {}", st_path.display()))?;
        let mmap_base = mmap.as_ptr() as usize;

        let st = SafeTensors::deserialize(&mmap).with_context(|| {
            format!("Failed to parse safetensors header in {}", st_path.display())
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
                bail!("Candidate token_id {} >= vocab_size {}", tid, cfg.vocab_size);
            }
            let start = idx
                .checked_mul(embed_row_bytes)
                .ok_or_else(|| anyhow::anyhow!("lm_head offset overflow"))?;
            let end = start
                .checked_add(embed_row_bytes)
                .ok_or_else(|| anyhow::anyhow!("lm_head end overflow"))?;
            let row_slice = &lm_bytes[start..end];
            let mut row_f32 = Vec::with_capacity(cfg.hidden_size);
            for chunk in row_slice.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                row_f32.push(bf16::from_bits(bits).to_f32());
            }
            lm_head_label_rows.insert(tid, row_f32);
        }

        // 3. Upload final RMSNorm
        let final_norm = upload_bf16_1d(&st, "model.norm.weight", cfg.hidden_size)?;

        // 4. Upload all 34 transformer layers (native FP8 + pre-swizzled Blackwell NVFP4)
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut fp8_count = 0usize;
        let mut nvfp4_count = 0usize;
        let mut vram_bytes = final_norm.bytes();

        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let input_layernorm =
                upload_bf16_1d(&st, &format!("{p}.input_layernorm.weight"), cfg.hidden_size)?;
            let q_proj = upload_linear(
                &st,
                &format!("{p}.self_attn.q_proj"),
                cfg.hidden_size,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let k_proj = upload_linear(
                &st,
                &format!("{p}.self_attn.k_proj"),
                kv_dim,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let v_proj = upload_linear(
                &st,
                &format!("{p}.self_attn.v_proj"),
                kv_dim,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let o_proj = upload_linear(
                &st,
                &format!("{p}.self_attn.o_proj"),
                cfg.hidden_size,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let post_attention_layernorm = upload_bf16_1d(
                &st,
                &format!("{p}.post_attention_layernorm.weight"),
                cfg.hidden_size,
            )?;
            let gate_proj = upload_linear(
                &st,
                &format!("{p}.mlp.gate_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let up_proj = upload_linear(
                &st,
                &format!("{p}.mlp.up_proj"),
                cfg.intermediate_size,
                cfg.hidden_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;
            let down_proj = upload_linear(
                &st,
                &format!("{p}.mlp.down_proj"),
                cfg.hidden_size,
                cfg.intermediate_size,
                &mut fp8_count,
                &mut nvfp4_count,
            )?;

            let layer = TransformerLayerWeights {
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                post_attention_layernorm,
                gate_proj,
                up_proj,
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
            fp8_count,
            nvfp4_count,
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

fn upload_linear(
    st: &SafeTensors<'_>,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    fp8_count: &mut usize,
    nvfp4_count: &mut usize,
) -> Result<LinearWeight> {
    let w_name = format!("{prefix}.weight");
    let w = st
        .tensor(&w_name)
        .with_context(|| format!("Missing {w_name}"))?;

    match w.dtype() {
        Dtype::F8_E4M3 => {
            if out_dim == 0 || out_dim % 8 != 0 || in_dim == 0 || in_dim % 16 != 0 {
                bail!(
                    "FP8 layer {w_name} requires out_dim ({}) % 8 == 0 and in_dim ({}) % 16 == 0",
                    out_dim,
                    in_dim
                );
            }
            if w.shape() != [out_dim, in_dim] {
                bail!(
                    "Unexpected FP8 shape for {w_name}: {:?} != [{}, {}]",
                    w.shape(),
                    out_dim,
                    in_dim
                );
            }
            let ws_val = read_scalar_f32(st, &format!("{prefix}.weight_scale"))?;
            let weight = DeviceBuf::from_host_bytes(w.data())?;
            let weight_scale = DeviceBuf::from_host_bytes(&ws_val.to_le_bytes())?;
            *fp8_count += 1;
            Ok(LinearWeight::Fp8 {
                weight,
                weight_scale,
                out_dim,
                in_dim,
            })
        }
        Dtype::U8 => {
            if out_dim < 128 || out_dim % 128 != 0 || in_dim < 64 || in_dim % 64 != 0 {
                bail!(
                    "NVFP4 layer {w_name} requires out_dim ({}) % 128 == 0 and in_dim ({}) % 64 == 0",
                    out_dim,
                    in_dim
                );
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
            let k_blocks = in_dim / 16;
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
            let weight_scale_2 = read_scalar_f32(st, &format!("{prefix}.weight_scale_2"))?;
            let swizzled = swizzle_nvfp4_scales(ws.data(), out_dim, k_blocks)?;
            let weight = DeviceBuf::from_host_bytes(w.data())?;
            let weight_scale_sw = DeviceBuf::from_host_bytes(&swizzled)?;
            *nvfp4_count += 1;
            Ok(LinearWeight::Nvfp4 {
                weight,
                weight_scale_sw,
                weight_scale_2,
                out_dim,
                in_dim,
            })
        }
        other => bail!("Unsupported linear weight dtype {:?} for {}", other, w_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swizzle_nvfp4_scales_is_bijection() {
        let rows = 256;
        let kb = 8;
        let mut raw = vec![0u8; rows * kb];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let sw = swizzle_nvfp4_scales(&raw, rows, kb).expect("swizzle");
        assert_eq!(sw.len(), raw.len());
        // Sum of bytes must match identically (bijective permutation)
        let s1: usize = raw.iter().map(|&b| b as usize).sum();
        let s2: usize = sw.iter().map(|&b| b as usize).sum();
        assert_eq!(s1, s2);
    }
}
