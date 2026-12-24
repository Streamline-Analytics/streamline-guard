//! Independent sparse products against the original row-major checkpoint.
//! A single nonzero per row removes all reduction-order ambiguity. The CPU
//! oracle never sees a fused matrix, a swizzled scale or a CUDA datatype.
use super::*;
use safetensors::SafeTensors;

const ROWS: usize = 128;

fn e4m3(x: u8) -> f32 {
    assert_ne!(x & 0x7f, 0x7f);
    let exponent = i32::from((x >> 3) & 15);
    let frac = f32::from(x & 7);
    let mag = if exponent == 0 {
        frac / 512.0
    } else {
        (1.0 + frac / 8.0) * 2.0_f32.powi(exponent - 7)
    };
    if x & 128 != 0 {
        -mag
    } else {
        mag
    }
}

fn e2m1(x: u8) -> f32 {
    let mag = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(x & 7)];
    if x & 8 != 0 {
        -mag
    } else {
        mag
    }
}

fn scalar(st: &SafeTensors<'_>, name: &str) -> Result<f32> {
    let scale = f32::from_le_bytes(st.tensor(name)?.data().try_into()?);
    assert!(scale.is_finite() && scale > 0.0);
    Ok(scale)
}

fn check_group(
    engine: &DecisionEngine,
    st: &SafeTensors<'_>,
    weight: &LinearWeight,
    layer: usize,
    parts: &[&str],
) -> Result<usize> {
    let prefix = |part: &str| format!("model.layers.{layer}.{part}");
    let (n, k, fp4) = match weight {
        LinearWeight::Nvfp4 {
            out_dim, in_dim, ..
        } => (*out_dim, *in_dim, true),
        LinearWeight::Fp8 {
            out_dim, in_dim, ..
        } => (*out_dim, *in_dim, false),
    };
    let scale = scalar(st, &format!("{}.input_scale", prefix(parts[0])))?;
    let channel = |r: usize| match r {
        0 => 0,
        1 => k - 1,
        _ => 1 + (r * 113 + layer * 17) % (k - 2),
    };
    // Exact E4M3 values with ample rounding margin after staging through BF16.
    // For NVFP4 the local scale becomes |v|, and the encoded value is +/-6.
    let signal = |r: usize| {
        let v = [0.25, -1.25, 2.5, -4.0, -0.5, 1.75, -3.0, 0.75][r % 8];
        v * scale * if fp4 { 6.0 } else { 1.0 }
    };
    let mut x = vec![0u8; ROWS * k * 2];
    for r in 0..ROWS {
        let idx = (r * k + channel(r)) * 2;
        x[idx..idx + 2].copy_from_slice(&bf16::from_f32(signal(r)).to_le_bytes());
    }
    let scratch = &engine.scratch;
    engine.cuda.with_uploads(&[(&scratch.x, &x)], || {
        project_linear(
            &engine.cuda,
            &scratch.x,
            weight,
            scratch,
            &scratch.wide_gu,
            ROWS,
            None,
            QuantSource::Values,
            &mut QuantCache::None,
        )
    })?;
    let mut y = vec![0u8; ROWS * n * 2];
    scratch.wide_gu.copy_slice_to_host(0, &mut y)?;
    let mut offset = 0;
    let mut rounded = 0;
    for part in parts {
        let name = prefix(part);
        assert_eq!(scale, scalar(st, &format!("{name}.input_scale"))?);
        let weight = st.tensor(&format!("{name}.weight"))?;
        let width = weight.shape()[0];
        let w = weight.data();
        let scales = st.tensor(&format!("{name}.weight_scale"))?;
        let global = scalar(
            st,
            &format!("{name}.weight_scale{}", if fp4 { "_2" } else { "" }),
        )?;
        assert!(width.is_multiple_of(ROWS));
        for j in 0..ROWS {
            let col = match j {
                0 => 0,
                _ if j == ROWS - 1 => width - 1,
                _ => j * (width / ROWS) + (j * 37 + layer) % (width / ROWS),
            };
            for r in 0..ROWS {
                let index = col * k + channel(r);
                let coeff = if fp4 {
                    let nibble = w[index / 2] >> (4 * (index % 2));
                    e2m1(nibble) * e4m3(scales.data()[index / 16])
                } else {
                    e4m3(w[index])
                };
                let expected = bf16::from_f32(coeff * global * signal(r));
                let idx = (r * n + offset + col) * 2;
                let got = bf16::from_le_bytes([y[idx], y[idx + 1]]);
                // Tensor and output scale multiplication may round in a different order.
                assert!(
                    got.is_finite()
                        && expected.is_finite()
                        && (got == expected || got.to_bits().abs_diff(expected.to_bits()) == 1),
                    "{name} row {r}, col {col}, input {}: {got} vs {expected}",
                    channel(r)
                );
                rounded += usize::from(got != expected);
            }
        }
        offset += width;
    }
    assert_eq!(offset, n);
    Ok(rounded)
}

#[test]
#[ignore = "requires a Blackwell GPU and the NVFP4 checkpoint"]
fn checkpoint_projection_products() -> Result<()> {
    let dir =
        std::env::var_os("STREAMLINE_GUARD_MODEL_DIR").expect("set STREAMLINE_GUARD_MODEL_DIR");
    let engine = DecisionEngine::load(Path::new(&dir), 1024, Scaling::Checkpoint, Attention::Auto)?;
    let st = engine.weights.checkpoint()?;
    let mut projections = 0;
    let mut rounded = 0;
    for (i, layer) in engine.weights.layers.iter().enumerate() {
        let QkvWeights::Fused(qkv) = &layer.qkv else {
            bail!("expected fused QKV at {i}")
        };
        let GateUpWeights::Fused(mlp) = &layer.gate_up else {
            bail!("expected fused MLP at {i}")
        };
        for (weight, names) in [
            (
                qkv,
                &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"][..],
            ),
            (&layer.o_proj, &["self_attn.o_proj"][..]),
            (mlp, &["mlp.gate_proj", "mlp.up_proj"][..]),
            (&layer.down_proj, &["mlp.down_proj"][..]),
        ] {
            rounded += check_group(&engine, &st, weight, i, names)?;
            projections += names.len();
        }
    }
    assert_eq!(projections, 238);
    println!(
        "{projections} projections, {} products, {rounded} differed by one BF16 step",
        projections * ROWS * ROWS
    );
    Ok(())
}
