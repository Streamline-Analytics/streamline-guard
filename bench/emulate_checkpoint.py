"""CPU cross-check of NVIDIA's mixed-precision checkpoint using unfused PyTorch operations.

The decoded FP4 * FP8 block scales fit exactly in BF16. Compute the dense
product in FP32 before applying the global scales. This reproduces the
quantization formats and scale placement, not a specific Tensor Core reduction.
"""

import hashlib
import math

import torch
from safetensors import safe_open
from torch import nn

REVISION = "c6b695cf42f0130b159163e580d1af765c9fd804"
WEIGHT_SHA256 = "a2da22b9a29275b583ada99ddbf7022c9d8c142c37a917c53ad1d7fb4db2c443"
MAGNITUDES = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
MIDPOINTS = (MAGNITUDES[1:] + MAGNITUDES[:-1]) / 2
# bucketize assigns ties to the left. Move the boundary down by one FP32
# step when the right neighbour has an even bit pattern.
MIDPOINTS[1::2] = torch.nextafter(MIDPOINTS[1::2], torch.zeros_like(MIDPOINTS[1::2]))
NIBBLES = torch.cat((MAGNITUDES, -MAGNITUDES))
BYTES = torch.arange(256)
PAIRS = torch.stack((NIBBLES[BYTES % 16], NIBBLES[BYTES // 16]), dim=1).to(torch.bfloat16)


def e4m3(x):
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def e2m1(x):
    return torch.copysign(MAGNITUDES[torch.bucketize(x.abs(), MIDPOINTS)], x)


def fp4_input(x, scale):
    blocks = x.float().reshape(-1, 16)
    local = e4m3(blocks.abs().amax(dim=1, keepdim=True) / (6. * scale))
    effective = local * scale
    inv = torch.where(effective > 0, effective.reciprocal(), 0.)
    return (e2m1(blocks * inv) * local).reshape(x.shape)


def unpack(packed, scales):
    if packed.dtype != torch.uint8 or scales.dtype != torch.float8_e4m3fn:
        raise ValueError("unexpected NVFP4 storage type")
    rows, pairs = packed.shape
    if scales.shape != (rows, pairs // 8) or pairs % 8:
        raise ValueError("unexpected block scale shape")
    out = torch.empty((rows, pairs * 2), dtype=torch.bfloat16)
    for i in range(0, rows, 512):
        values = PAIRS[packed[i:i + 512].long()].flatten(1)
        factors = scales[i:i + 512].to(torch.bfloat16)
        out[i:i + 512] = (values.unflatten(1, (-1, 16)) * factors.unsqueeze(-1)).flatten(1)
    return out


class Projection(nn.Module):
    def __init__(self, weight, activation, global_scale, fp4):
        super().__init__()
        self.fp4 = fp4
        self.input_scale = activation
        self.output_scale = activation * global_scale
        self.register_buffer("unscaled", weight)

    def forward(self, x):
        if self.fp4:
            activations = fp4_input(x, self.input_scale)
        else:
            activations = e4m3(x.float() * (1. / self.input_scale))
        result = nn.functional.linear(activations, self.unscaled.float())
        return (result * self.output_scale).to(x.dtype)


def install(model, path):
    """Replace every parameter, including embeddings, norms and the output head."""
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError(f"expected NVIDIA NVFP4 weights from {REVISION}")
    count = {False: 0, True: 0}
    names = [k for k, _ in model.named_parameters()]
    with safe_open(path, framework="pt", device="cpu") as tensors:
        unused = set(tensors.keys())

        def read(key):
            unused.remove(key)
            return tensors.get_tensor(key)

        def scalar(key):
            t = read(key)
            if t.ndim or t.dtype != torch.float32 or not math.isfinite(t.item()) or t.item() <= 0:
                raise ValueError(f"invalid scale {key}")
            return t.item()

        for name in names:
            prefix, field = name.rsplit(".", 1)
            layer = model.get_submodule(prefix)
            data = read(name)
            if data.dtype == torch.bfloat16:
                if data.shape != getattr(layer, field).shape:
                    raise ValueError(f"unexpected BF16 shape {name}")
                setattr(layer, field, nn.Parameter(data, requires_grad=False))
                continue
            if field != "weight" or not isinstance(layer, nn.Linear) or layer.bias is not None:
                raise ValueError(f"unexpected projection {name}")
            fp4 = data.dtype == torch.uint8
            scale = scalar(prefix + (".weight_scale_2" if fp4 else ".weight_scale"))
            if fp4:
                w = unpack(data, read(prefix + ".weight_scale"))
            elif data.dtype == torch.float8_e4m3fn:
                w = data.to(torch.bfloat16)
            else:
                raise ValueError(f"unknown type for {name}")
            if w.shape != layer.weight.shape:
                raise ValueError(f"unexpected decoded shape for {name}")
            count[fp4] += 1
            replacement = Projection(w, scalar(prefix + ".input_scale"), scale, fp4)
            model.set_submodule(prefix, replacement)
        if unused or count != {True: 139, False: 99}:
            raise ValueError(f"incomplete parameter replacement {count}, {len(unused)} unused")
    return model.eval()
