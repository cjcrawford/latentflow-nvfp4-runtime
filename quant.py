"""Pure-PyTorch NVFP4 (4-bit E2M1 + FP8-E4M3 block-16 scales + FP32 tensor scale) linear layer & streaming quantizer.

Supports:
1. Streaming shard-by-shard quantization of BF16/FP16/FP32 checkpoints directly onto GPU with chunked peak memory (<100 MB temporary buffer).
2. Pre-quantized ComfyUI ``nvfp4`` checkpoints (untiling cuBLAS block scales once at load time).
3. Decoding with comfy-kitchen's CUDA ``dequantize_nvfp4`` kernel when the package is installed, and with a 256-entry
   byte-pair lookup table otherwise (same values, several times slower); chunked for large vocab heads (e.g. 248K ``lm_head``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from latentflow.models.common.comfy_files import from_tiled

_BLOCK = 16
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_PAIR_LUTS: dict[tuple[torch.device, torch.dtype], Tensor] = {}
_ROW_CHUNK_QUANT = 4096
_ROW_CHUNK_FORWARD = 65536


_KITCHEN: list = []  # [module or None] once looked up
_KITCHEN_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def kitchen():
    """comfy-kitchen when its CUDA NVFP4 kernels can be used here, else None (the layers then decode
    with the lookup table below, which is several times slower)."""
    if not _KITCHEN:
        found = None
        try:
            import comfy_kitchen

            cuda = comfy_kitchen.list_backends().get("cuda") or {}
            if cuda.get("available") and not cuda.get("disabled") and "dequantize_nvfp4" in cuda.get("capabilities", ()):
                found = comfy_kitchen
        except Exception:
            found = None
        _KITCHEN.append(found)
    return _KITCHEN[0]


def _up(value: int, step: int = _BLOCK) -> int:
    return -(-value // step) * step


def _pair_lut(device: torch.device, dtype: torch.dtype) -> Tensor:
    key = (device, dtype)
    lut = _PAIR_LUTS.get(key)
    if lut is None:
        base = torch.tensor(_E2M1, dtype=torch.float32, device=device)
        idx = torch.arange(256, dtype=torch.long, device=device)
        lut = torch.stack((base[idx >> 4], base[idx & 0x0F]), dim=-1).to(dtype)
        _PAIR_LUTS[key] = lut
    return lut


@torch.no_grad()
def quantize_to_nvfp4(weight: Tensor, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """Quantize a 2D weight tensor into (packed_u8, fp8_block_scales, fp32_tensor_scale) on ``device``."""
    out_f, in_f = weight.shape
    rows, cols = _up(out_f, _BLOCK), _up(in_f, _BLOCK)

    # Compute global max in chunks to avoid full-tensor copies
    amax_global = 0.0
    for r0 in range(0, out_f, _ROW_CHUNK_QUANT):
        sub = weight[r0 : min(r0 + _ROW_CHUNK_QUANT, out_f)].to(device=device)
        val = float(sub.abs().max().item()) if sub.numel() else 0.0
        if val > amax_global:
            amax_global = val

    tensor_scale = max(amax_global / (6.0 * 448.0), 1e-12)
    packed = torch.zeros((rows, cols // 2), dtype=torch.uint8, device=device)
    block_scales = torch.zeros((rows, cols // _BLOCK), dtype=torch.float8_e4m3fn, device=device)
    midpoints = torch.tensor(_MIDPOINTS, dtype=torch.float32, device=device)

    for r0 in range(0, out_f, _ROW_CHUNK_QUANT):
        r1 = min(r0 + _ROW_CHUNK_QUANT, out_f)
        chunk = weight[r0:r1].to(device=device, dtype=torch.float32)
        c_rows = _up(chunk.shape[0], _BLOCK)
        if chunk.shape[0] != c_rows or chunk.shape[1] != cols:
            chunk = F.pad(chunk, (0, cols - chunk.shape[1], 0, c_rows - chunk.shape[0]))
        blocks = chunk.reshape(c_rows, cols // _BLOCK, _BLOCK)
        b_amax = blocks.abs().amax(dim=-1)
        fp8_s = (b_amax / (6.0 * tensor_scale)).clamp(max=448.0).to(torch.float8_e4m3fn)
        eff_s = (fp8_s.float() * tensor_scale).clamp(min=1e-12)
        normed = blocks / eff_s.unsqueeze(-1)
        mag = torch.bucketize(normed.abs(), midpoints)
        codes = mag | ((normed < 0).to(torch.int64) << 3)
        packed[r0 : r0 + c_rows] = ((codes[..., 0::2] << 4) | codes[..., 1::2]).reshape(c_rows, cols // 2).to(torch.uint8)
        block_scales[r0 : r0 + c_rows] = fp8_s

    return packed, block_scales, torch.tensor(tensor_scale, dtype=torch.float32, device=device)


class FastNVFP4Linear(nn.Module):
    """4-bit NVFP4 linear layer with contiguous FP8 block scales and fast byte-pair LUT decoding."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, smoothed: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        rows, cols = _up(out_features, _BLOCK), _up(in_features, _BLOCK)
        self.rows = rows
        self.cols = cols
        self.register_buffer("packed", torch.empty((rows, cols // 2), dtype=torch.uint8))
        self.register_buffer("block_scales", torch.empty((rows, cols // _BLOCK), dtype=torch.float8_e4m3fn))
        self.register_buffer("tensor_scale", torch.empty((), dtype=torch.float32))
        self.register_buffer("smoothing", torch.empty(in_features, dtype=torch.bfloat16) if smoothed else None)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.bfloat16), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        # Block scales in the cuBLAS tiled order comfy-kitchen reads, one tensor per row chunk; made on
        # first use on a GPU with comfy-kitchen, after which `block_scales` is no longer held.
        self._tiled: list[Tensor] | None = None

    @property
    def _row_chunk(self) -> int:
        return _ROW_CHUNK_FORWARD if self.out_features > _ROW_CHUNK_FORWARD else self.rows

    def scale_bytes(self) -> int:
        return sum(t.numel() for t in self._tiled) if self._tiled is not None else 0

    def _weight(self, r0: int, r1: int, dtype: torch.dtype) -> Tensor:
        """Rows ``r0:r1`` of the weight in ``dtype``: comfy-kitchen's CUDA kernel when it can be used,
        the lookup table otherwise. Both give the same values."""
        lib = kitchen() if self.packed.is_cuda and dtype in _KITCHEN_DTYPES else None
        if lib is None or (self._tiled is None and self.block_scales.numel() == 0):
            return self._decode_slice(r0, r1, dtype)
        if self._tiled is None:
            step = self._row_chunk
            tiled = [lib.to_blocked(self.block_scales[a : a + step], flatten=False).contiguous() for a in range(0, self.rows, step)]
            out = lib.dequantize_nvfp4(self.packed[r0:r1], self.tensor_scale, tiled[r0 // step], output_type=dtype)
            self._tiled = tiled  # only once the kernel has worked: the plain scales are dropped here
            self.block_scales = self.block_scales.new_empty((0, self.block_scales.shape[1]))
            return out[:, : self.in_features]
        out = lib.dequantize_nvfp4(self.packed[r0:r1], self.tensor_scale, self._tiled[r0 // self._row_chunk], output_type=dtype)
        return out[:, : self.in_features]

    def load_quantized(
        self,
        packed: Tensor,
        block_scales: Tensor,
        tensor_scale: Tensor,
        bias: Tensor | None = None,
        smoothing: Tensor | None = None,
        *,
        tiled_scales: bool = False,
    ) -> None:
        if tiled_scales:
            block_scales = from_tiled(block_scales, self.rows, self.cols // _BLOCK).to(torch.float8_e4m3fn).contiguous()
        self.packed = packed.contiguous()
        self.block_scales = block_scales.contiguous()
        self.tensor_scale = tensor_scale.float()
        if smoothing is not None:
            self.smoothing = smoothing.to(device=packed.device, dtype=torch.bfloat16)
        if bias is not None and self.bias is not None:
            self.bias = nn.Parameter(bias.to(device=packed.device, dtype=torch.bfloat16), requires_grad=False)

    def _decode_slice(self, r0: int, r1: int, dtype: torch.dtype) -> Tensor:
        lut = _pair_lut(self.packed.device, dtype)
        # int32 indices and an in-place scale: half the index traffic of int64 and one copy less per decode
        vals = F.embedding(self.packed[r0:r1].int(), lut).reshape(r1 - r0, self.cols // _BLOCK, _BLOCK)
        scales = (self.block_scales[r0:r1].float() * self.tensor_scale).to(dtype).unsqueeze(-1)
        return vals.mul_(scales).reshape(r1 - r0, self.cols)[:, : self.in_features]

    def forward(self, x: Tensor) -> Tensor:
        compute_dtype = x.dtype if x.is_floating_point() else torch.bfloat16
        if self.smoothing is not None:
            x = x * self.smoothing.to(compute_dtype)

        if self.out_features <= _ROW_CHUNK_FORWARD:
            weight = self._weight(0, self.rows, compute_dtype)[: self.out_features]
            bias = None if self.bias is None else self.bias.to(compute_dtype)
            return F.linear(x.to(compute_dtype), weight, bias)

        # Chunked projection for large vocabulary heads (e.g. 248,320 rows)
        outs = []
        x_cast = x.to(compute_dtype)
        for r0 in range(0, self.rows, _ROW_CHUNK_FORWARD):
            r1 = min(r0 + _ROW_CHUNK_FORWARD, self.rows)
            valid_end = min(r1, self.out_features) - r0
            if valid_end <= 0:
                break
            w_chunk = self._weight(r0, r1, compute_dtype)[:valid_end]
            b_chunk = None if self.bias is None else self.bias[r0 : r0 + valid_end].to(compute_dtype)
            outs.append(F.linear(x_cast, w_chunk, b_chunk))
        return torch.cat(outs, dim=-1)


def replace_linears_with_nvfp4(
    root: nn.Module,
    *,
    skip_prefixes: tuple[str, ...] = ("visual.",),
    min_elements: int = 65_536,
) -> set[str]:
    """Replace eligible ``nn.Linear`` submodules on ``root`` (built on meta device) with ``FastNVFP4Linear``."""
    replaced: set[str] = set()
    for name, module in list(root.named_modules()):
        if type(module) is not nn.Linear:
            continue
        if any(name.startswith(p) for p in skip_prefixes):
            continue
        if module.in_features * module.out_features < min_elements:
            continue
        parent_name, _, leaf = name.rpartition(".")
        parent = root.get_submodule(parent_name) if parent_name else root
        with torch.device("meta"):
            new_mod = FastNVFP4Linear(module.in_features, module.out_features, bias=module.bias is not None)
        setattr(parent, leaf, new_mod)
        replaced.add(name)
    return replaced


def cache_key_for_source(folder: Path) -> str:
    stat_sig = []
    for sf in sorted(folder.glob("*.safetensors")):
        st = sf.stat()
        stat_sig.append((sf.name, st.st_size, int(st.st_mtime)))
    digest = hashlib.sha256(json.dumps([str(folder.resolve()), stat_sig]).encode()).hexdigest()[:12]
    return f"{folder.name}--{digest}"
