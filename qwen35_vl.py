"""Pure-PyTorch Multimodal Qwen3.5 / Qwen3.8 (+ Vision) & Qwen3-VL loader with streaming NVFP4 quantization.

Implements ``Qwen3_5ForConditionalGeneration`` natively in PyTorch:
- 27-layer 2D-RoPE ``VisionTower`` + 2x2 patch merger
- Hybrid 3:1 Gated DeltaNet ``LinearAttention`` (with O(1) recurrent conv + memory decode cache)
  and output-gated ``FullAttention`` (with partial interleaved 3D M-RoPE + KV cache)
- Streaming shard-by-shard NVFP4 quantization & optional disk cache in ``workspace/cache/nvfp4/``
"""

from __future__ import annotations

import gc
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from latentflow.core.cancel import check
from latentflow.core.database import REPO_ROOT as LATENTFLOW_ROOT
from latentflow.models.common.downloads import fetch_folder
from latentflow.models.common.layers import GatedMLP, rotate
from latentflow.models.qwen3_vl.config import VisionConfig
from latentflow.models.qwen3_vl.preprocess import MAX_PIXELS, MERGE, prepare
from latentflow.models.qwen3_vl.vision import VisionTower

from .quant import FastNVFP4Linear, cache_key_for_source, quantize_to_nvfp4, replace_linears_with_nvfp4

logger = logging.getLogger("latentflow.custom_modules.nvfp4_runtime")

# The LatentFlow checkout, taken from core rather than from this file's location, so the module
# works from both custom_modules/ and workspace/custom_modules/.
REPO_ROOT = Path(LATENTFLOW_ROOT)
NVFP4_CACHE_ROOT = REPO_ROOT / "workspace" / "cache" / "nvfp4"


# A state is kept this many tokens before the end of a prompt: the last tokens (the end of the turn
# and the start of the reply) are not part of the next prompt, and the token before them may merge
# differently once text follows it.
_KEEP_BEFORE_END = 24
# Tokens per chunk when a run of tokens is read by the linear-attention layers (see _delta_chunked).
_DELTA_CHUNK = 64


@dataclass(frozen=True)
class Qwen35TextSpec:
    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_layers: int = 64
    layer_types: tuple[str, ...] = ()
    num_heads: int = 24
    num_kv_heads: int = 4
    head_dim: int = 256
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    key_heads: int = 16
    value_heads: int = 48
    key_dim: int = 128
    value_dim: int = 128
    conv_kernel: int = 4
    rms_eps: float = 1e-6
    tie_word_embeddings: bool = False
    image_token_id: int = 248056
    vision_start_id: int = 248053
    vision_end_id: int = 248054
    eos_token_ids: tuple[int, ...] = (248044, 248046)


class OffsetRMSNorm(nn.Module):
    """Qwen3.5 RMSNorm where stored weights represent offset from 1.0."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight.float())).to(x.dtype)


class GatedNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor, gate: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * y * F.silu(gate.float())).to(x.dtype)


def _delta_step_or_seq(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    decay_log: Tensor,
    beta: Tensor,
    memory: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Gated DeltaNet recurrence returning (output, final_memory) for prefill & O(1) decode."""
    repeat = v.shape[2] // k.shape[2]
    q = (q.float() * torch.rsqrt(q.float().pow(2).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(repeat, 2) * (
        q.shape[-1] ** -0.5
    )
    k = (k.float() * torch.rsqrt(k.float().pow(2).sum(-1, keepdim=True) + 1e-6)).repeat_interleave(repeat, 2)
    v_f, decay, beta_f = v.float(), decay_log.float().exp(), beta.float()
    if memory is None:
        memory = v_f.new_zeros(v_f.shape[0], v_f.shape[2], k.shape[-1], v_f.shape[-1])
    if v_f.shape[1] == 1:
        memory = memory * decay[:, 0, :, None, None]
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, 0], memory)
        update = (v_f[:, 0] - recalled) * beta_f[:, 0, :, None]
        memory = memory + k[:, 0, :, :, None] * update[:, :, None, :]
        out = torch.einsum("bhk,bhkv->bhv", q[:, 0], memory).unsqueeze(1)
        return out, memory

    if v_f.shape[1] >= _DELTA_CHUNK // 2:
        return _delta_chunked(q, k, v_f, decay_log.float(), beta_f, memory)

    outs = []
    for t in range(v_f.shape[1]):
        memory = memory * decay[:, t, :, None, None]
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, t], memory)
        update = (v_f[:, t] - recalled) * beta_f[:, t, :, None]
        memory = memory + k[:, t, :, :, None] * update[:, :, None, :]
        outs.append(torch.einsum("bhk,bhkv->bhv", q[:, t], memory))
    return torch.stack(outs, dim=1), memory


def _delta_chunked(q: Tensor, k: Tensor, v: Tensor, decay_log: Tensor, beta: Tensor, memory: Tensor) -> tuple[Tensor, Tensor]:
    """The same recurrence as the token-by-token loop, for a long run of tokens: the run is cut in
    chunks of ``_DELTA_CHUNK``, what the tokens of a chunk do to each other is solved for all chunks
    at once, and only the memory is carried from chunk to chunk. This is the chunked form of the
    gated delta rule (Yang et al., Gated Delta Networks). All of q, k (normalised, per value head),
    v, decay_log and beta are float32 and (batch, tokens, heads, ...).
    """
    size = _DELTA_CHUNK
    batch, length, heads, value_dim = v.shape
    pad = (size - length % size) % size
    q, k, v = (F.pad(t.transpose(1, 2), (0, 0, 0, pad)) for t in (q, k, v))          # (B, H, T, D)
    beta, decay_log = (F.pad(t.transpose(1, 2), (0, pad)) for t in (beta, decay_log))   # (B, H, T): padding neither decays nor writes
    chunks = (length + pad) // size
    q, k, v = (t.reshape(batch, heads, chunks, size, t.shape[-1]) for t in (q, k, v))
    beta = beta.reshape(batch, heads, chunks, size)
    log = decay_log.reshape(batch, heads, chunks, size).cumsum(-1)                       # decay from the chunk start, in logs
    k_beta, v_beta = k * beta[..., None], v * beta[..., None]

    between = (log[..., :, None] - log[..., None, :]).tril().exp().tril()                # decay from token j to token i >= j
    upper = torch.ones(size, size, dtype=torch.bool, device=v.device).triu()
    inner = -((k_beta @ k.transpose(-1, -2)) * between).masked_fill(upper, 0)
    for i in range(1, size):                                                             # forward substitution, every chunk at once
        row = inner[..., i, :i].clone()
        inner[..., i, :i] = row + (row[..., None] * inner[..., :i, :i].clone()).sum(-2)
    inner = inner + torch.eye(size, dtype=inner.dtype, device=inner.device)
    written = inner @ v_beta
    recalled = inner @ (k_beta * log.exp()[..., None])

    out = torch.empty_like(written)
    strictly_upper = upper.triu(1)
    for c in range(chunks):
        q_c, k_c, log_c = q[:, :, c], k[:, :, c], log[:, :, c]
        new = written[:, :, c] - recalled[:, :, c] @ memory
        within = (q_c @ k_c.transpose(-1, -2) * between[:, :, c]).masked_fill(strictly_upper, 0)
        out[:, :, c] = (q_c * log_c.exp()[..., None]) @ memory + within @ new
        memory = memory * log_c[..., -1, None, None].exp() + (k_c * (log_c[..., -1, None] - log_c).exp()[..., None]).transpose(-1, -2) @ new
    out = out.reshape(batch, heads, chunks * size, value_dim)[:, :, :length].transpose(1, 2)
    return out, memory


class CachedLinearAttention(nn.Module):
    def __init__(self, c: Qwen35TextSpec) -> None:
        super().__init__()
        self.c = c
        keys, values = c.key_heads * c.key_dim, c.value_heads * c.value_dim
        mixed = keys * 2 + values
        self.mixed_dim = mixed
        self.in_proj_qkv = nn.Linear(c.hidden_size, mixed, bias=False)
        self.in_proj_z = nn.Linear(c.hidden_size, values, bias=False)
        self.in_proj_b = nn.Linear(c.hidden_size, c.value_heads, bias=False)
        self.in_proj_a = nn.Linear(c.hidden_size, c.value_heads, bias=False)
        self.conv1d = nn.Conv1d(mixed, mixed, c.conv_kernel, groups=mixed, padding=c.conv_kernel - 1, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(c.value_heads))
        self.A_log = nn.Parameter(torch.zeros(c.value_heads))
        self.norm = GatedNorm(c.value_dim, c.rms_eps)
        self.out_proj = nn.Linear(values, c.hidden_size, bias=False)

    def forward(
        self, x: Tensor, past: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        c = self.c
        batch, length, _ = x.shape
        raw = self.in_proj_qkv(x).transpose(1, 2)  # (B, mixed, L)
        pad_len = c.conv_kernel - 1
        if past is None:
            conv_state = F.pad(raw, (max(0, pad_len - length), 0))[..., -pad_len:].contiguous()
            mixed = F.silu(self.conv1d(raw.to(self.conv1d.weight.dtype))[..., :length]).to(x.dtype).transpose(1, 2)
            mem_in = None
        else:
            prev_conv, mem_in = past
            window = torch.cat((prev_conv, raw), dim=-1)
            conv_state = window[..., -pad_len:].contiguous()
            conv_out = F.conv1d(
                window.to(self.conv1d.weight.dtype),
                self.conv1d.weight,
                bias=self.conv1d.bias,
                groups=self.mixed_dim,
            )
            mixed = F.silu(conv_out).to(x.dtype).transpose(1, 2)

        keys = c.key_heads * c.key_dim
        q, k, v = mixed.split((keys, keys, c.value_heads * c.value_dim), dim=-1)
        q = q.reshape(batch, length, c.key_heads, c.key_dim)
        k = k.reshape(batch, length, c.key_heads, c.key_dim)
        v = v.reshape(batch, length, c.value_heads, c.value_dim)
        decay_log = -self.A_log.float().exp() * F.softplus(self.in_proj_a(x).float() + self.dt_bias.float())
        beta = torch.sigmoid(self.in_proj_b(x).float())
        read, mem_out = _delta_step_or_seq(q, k, v, decay_log, beta, mem_in)
        gate = self.in_proj_z(x).reshape(batch, length, c.value_heads, c.value_dim)
        out = self.out_proj(self.norm(read.to(x.dtype), gate).reshape(batch, length, -1))
        return out, (conv_state, mem_out)


class CachedFullAttention(nn.Module):
    def __init__(self, c: Qwen35TextSpec) -> None:
        super().__init__()
        self.c = c
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = OffsetRMSNorm(c.head_dim, c.rms_eps)
        self.k_norm = OffsetRMSNorm(c.head_dim, c.rms_eps)

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, past: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        c = self.c
        batch, length, _ = x.shape
        q, gate = self.q_proj(x).view(batch, length, c.num_heads, c.head_dim * 2).chunk(2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(batch, length, c.num_kv_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, c.num_kv_heads, c.head_dim).transpose(1, 2)

        q = torch.cat((rotate(q[..., : c.rotary_dim], cos, sin), q[..., c.rotary_dim :]), dim=-1)
        k = torch.cat((rotate(k[..., : c.rotary_dim], cos, sin), k[..., c.rotary_dim :]), dim=-1)

        if past is not None:
            k = torch.cat((past[0], k), dim=2)
            v = torch.cat((past[1], v), dim=2)
        stored = (k, v)
        repeat = c.num_heads // c.num_kv_heads
        # several new tokens after a kept state: each sees the kept ones and the new ones up to itself
        allowed = None
        if past is not None and length > 1:
            total = k.shape[2]
            allowed = torch.ones(length, total, dtype=torch.bool, device=x.device).tril(diagonal=total - length)
        out = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(repeat, dim=1),
            v.repeat_interleave(repeat, dim=1),
            attn_mask=allowed,
            is_causal=past is None and length > 1,
        )
        gated = out.transpose(1, 2).reshape(batch, length, -1) * torch.sigmoid(gate.reshape(batch, length, -1).float()).to(
            x.dtype
        )
        return self.o_proj(gated), stored


class HybridDecoderLayer(nn.Module):
    def __init__(self, c: Qwen35TextSpec, kind: str) -> None:
        super().__init__()
        self.full = kind == "full_attention"
        if self.full:
            self.self_attn = CachedFullAttention(c)
        else:
            self.linear_attn = CachedLinearAttention(c)
        self.input_layernorm = OffsetRMSNorm(c.hidden_size, c.rms_eps)
        self.post_attention_layernorm = OffsetRMSNorm(c.hidden_size, c.rms_eps)
        self.mlp = GatedMLP(c.hidden_size, c.intermediate_size)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor, past: Any = None) -> tuple[Tensor, Any]:
        normed = self.input_layernorm(x)
        if self.full:
            delta, state = self.self_attn(normed, cos, sin, past)
        else:
            delta, state = self.linear_attn(normed, past)
        x = x + delta
        return x + self.mlp(self.post_attention_layernorm(x)), state


def _mrope_interleaved(c: Qwen35TextSpec, positions: Tensor) -> tuple[Tensor, Tensor]:
    """Interleaved 3D M-RoPE over the first ``c.rotary_dim`` dimensions of each head."""
    device = positions.device
    inv = 1.0 / (c.rope_theta ** (torch.arange(0, c.rotary_dim, 2, dtype=torch.float32, device=device) / c.rotary_dim))
    angles = positions[:, :, None].float() * inv  # (3, L, rotary_dim // 2)
    mixed = angles[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        sec = c.mrope_section[axis]
        if sec > 0:
            mixed[:, slice(offset, sec * 3, 3)] = angles[axis][:, slice(offset, sec * 3, 3)]
    mixed = torch.cat((mixed, mixed), dim=-1)
    return mixed.cos()[None, None], mixed.sin()[None, None]


def _positions_for(ids: list[int], grids: list[tuple[int, int]], image_token_id: int, device: torch.device) -> Tensor:
    out: list[Tensor] = []
    current, index, picture = 0, 0, 0
    while index < len(ids):
        if ids[index] == image_token_id and picture < len(grids):
            rows, cols = (side // MERGE for side in grids[picture])
            r, c = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
            out.append(torch.stack((torch.zeros_like(r), r, c)).reshape(3, -1) + current)
            current += max(rows, cols)
            index += rows * cols
            picture += 1
        else:
            out.append(torch.full((3, 1), current, device=device))
            current += 1
            index += 1
    return torch.cat(out, dim=1)


class Qwen35LanguageBackbone(nn.Module):
    def __init__(self, c: Qwen35TextSpec) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = nn.ModuleList(HybridDecoderLayer(c, c.layer_types[i]) for i in range(c.num_layers))
        self.norm = OffsetRMSNorm(c.hidden_size, c.rms_eps)

    def forward(
        self,
        embeddings: Tensor,
        positions: Tensor,
        cache: list[Any] | None = None,
        image_mask: Tensor | None = None,
        deepstack: list[Tensor] | None = None,
    ) -> tuple[Tensor, list[Any]]:
        cos, sin = _mrope_interleaved(self.config, positions)
        x = embeddings
        new_cache: list[Any] = []
        for idx, layer in enumerate(self.layers):
            check()
            x, st = layer(x, cos, sin, None if cache is None else cache[idx])
            new_cache.append(st)
            if deepstack and image_mask is not None and idx < len(deepstack):
                x = x.clone()
                x[0, image_mask] = x[0, image_mask] + deepstack[idx].to(x.dtype)
        return self.norm(x), new_cache


class Qwen35TokenizerWrap:
    def __init__(self, tokenizer_json: Path, spec: Qwen35TextSpec) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json))
        self._tok.no_padding()
        self._tok.no_truncation()
        self.spec = spec
        extra_stops = set(spec.eos_token_ids)
        for sym in ("<|im_end|>", "<|endoftext|>"):
            tid = self._tok.token_to_id(sym)
            if isinstance(tid, int) and tid >= 0:
                extra_stops.add(tid)
        self.stop_ids = frozenset(extra_stops)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def chat(self, picture_tokens: list[int], text: str, system: str = "", thinking: bool = False) -> list[int]:
        ids = self.encode(f"<|im_start|>system\n{system}<|im_end|>\n") if system else []
        ids += self.encode("<|im_start|>user\n")
        for count in picture_tokens:
            ids += [self.spec.vision_start_id, *([self.spec.image_token_id] * count), self.spec.vision_end_id]
        suffix = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
        return ids + self.encode(f"{text}<|im_end|>\n<|im_start|>assistant\n{suffix}")


class Qwen35VLModel(nn.Module):
    def __init__(self, text_spec: Qwen35TextSpec, vision_spec: VisionConfig | None) -> None:
        super().__init__()
        self.text_spec = text_spec
        self.visual = VisionTower(vision_spec) if vision_spec is not None else None
        self.language_model = Qwen35LanguageBackbone(text_spec)
        self.lm_head = None if text_spec.tie_word_embeddings else nn.Linear(text_spec.hidden_size, text_spec.vocab_size, bias=False)
        self.tokenizer: Qwen35TokenizerWrap | None = None
        # States kept from earlier prompts, by name: (the tokens they cover, the per-layer state after them).
        # A prompt that starts with the same tokens continues from there instead of being read again.
        self._kept: dict[str, tuple[list[int], list[Any]]] = {}

    def attach(self, tokenizer: Qwen35TokenizerWrap) -> "Qwen35VLModel":
        self.tokenizer = tokenizer
        return self

    @property
    def device(self) -> torch.device:
        return self.language_model.embed_tokens.weight.device

    def logits(self, hidden_last: Tensor) -> Tensor:
        if self.lm_head is not None:
            return self.lm_head(hidden_last).float()
        return hidden_last.float() @ self.language_model.embed_tokens.weight.float().t()

    def _read_prompt(
        self,
        ids: list[int],
        embeddings: Tensor,
        positions: Tensor,
        mask: Tensor,
        deepstack: list[Tensor] | None,
        system_end: int,
    ) -> tuple[Tensor, list[Any]]:
        """Run the prompt through the model, continuing from a kept state when the prompt starts with
        the tokens that state covers (the system prompt and tool list of the assistant, or the
        conversation so far), and keeping states for the next prompt.

        A state is kept at the end of the system block and a little before the end of the prompt.
        States never cover a picture: what follows one depends on the picture, not only on its tokens.
        """
        total = len(ids)
        pictures_at = mask.nonzero()
        limit = int(pictures_at[0].item()) if pictures_at.numel() else total
        start, cache = 0, None
        for kept_ids, kept_cache in self._kept.values():
            size = len(kept_ids)
            if start < size <= min(limit, total - 1) and ids[:size] == kept_ids:
                start, cache = size, kept_cache

        system = self._kept.get("system")
        marks = {}
        if not (system and ids[: len(system[0])] == system[0] and len(system[0]) == system_end):
            marks[system_end] = "system"
        marks[total - _KEEP_BEFORE_END] = "recent"
        stops = sorted(m for m in marks if start < m <= limit and m < total)

        hidden = None
        for stop in (*stops, total):
            part = slice(start, stop)
            with_pictures = bool(mask[part].any())
            hidden, cache = self.language_model(
                embeddings[:, part],
                positions[:, part],
                cache,
                mask[part] if with_pictures else None,
                deepstack if with_pictures else None,
            )
            if stop in marks:
                self._kept[marks[stop]] = (ids[:stop], cache)
            start = stop
        assert hidden is not None
        return hidden, cache

    @torch.no_grad()
    def generate(
        self,
        images: list[Image.Image],
        text: str,
        system: str = "",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 0,
        max_pixels: int = MAX_PIXELS,
        thinking: bool = False,
    ) -> str:
        assert self.tokenizer is not None
        if images and self.visual is None:
            raise RuntimeError("Vision is disabled on this model instance; enable Vision in NVFP4 settings.")

        pictures, grids = [], []
        for image in images:
            patches, grid = prepare(image, max_pixels)
            pictures.append(self.visual(patches.to(self.device), grid))
            grids.append(grid)

        pic_counts = [rows * cols // (MERGE**2) for rows, cols in grids]
        ids = self.tokenizer.chat(pic_counts, text, system, thinking=thinking)
        system_end = len(self.tokenizer.encode(f"<|im_start|>system\n{system}<|im_end|>\n")) if system else 0
        tensor = torch.tensor([ids], device=self.device)
        embeddings = self.language_model.embed_tokens(tensor)
        mask = tensor[0] == self.text_spec.image_token_id
        deepstack = None
        if pictures:
            embeddings = embeddings.clone()
            embeddings[0, mask] = torch.cat([tokens for tokens, _ in pictures]).to(embeddings.dtype)
            if pictures[0][1]:
                deepstack = [torch.cat([side[i] for _, side in pictures]) for i in range(len(pictures[0][1]))]

        positions = _positions_for(ids, grids, self.text_spec.image_token_id, self.device)
        generator = torch.Generator(self.device).manual_seed(seed)
        hidden, cache = self._read_prompt(ids, embeddings, positions, mask, deepstack, system_end)
        next_pos = int(positions.max().item()) + 1
        produced: list[int] = []

        for _ in range(max_new_tokens):
            check()
            scores = self.logits(hidden[0, -1])
            if temperature > 0:
                token = int(torch.multinomial(torch.softmax(scores / temperature, dim=-1), 1, generator=generator).item())
            else:
                token = int(scores.argmax().item())
            if token in self.tokenizer.stop_ids:
                break
            produced.append(token)
            step_emb = self.language_model.embed_tokens(torch.tensor([[token]], device=self.device))
            hidden, cache = self.language_model(step_emb, torch.full((3, 1), next_pos, device=self.device), cache)
            next_pos += 1

        decoded = self.tokenizer.decode(produced)
        return (f"<think>\n{decoded}" if thinking else decoded).strip()


def read_qwen35_specs(config_path: Path, enable_vision: bool = True) -> tuple[str, Qwen35TextSpec | None, VisionConfig | None]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    model_type = str(data.get("model_type") or "")
    archs = data.get("architectures") or []
    is_qwen35 = model_type.startswith("qwen3_5") or any("Qwen3_5" in a for a in archs)
    if not is_qwen35:
        return model_type, None, None

    t = data.get("text_config") or data
    num_layers = int(t["num_hidden_layers"])
    interval = int(t.get("full_attention_interval", 4))
    raw_types = t.get("layer_types")
    layer_types = (
        tuple(str(x) for x in raw_types)
        if raw_types
        else tuple("full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_layers))
    )
    head_dim = int(t.get("head_dim", int(t["hidden_size"]) // int(t["num_attention_heads"])))
    rope_p = t.get("rope_parameters") or t.get("rope_scaling") or {}
    partial = float(t.get("partial_rotary_factor") or rope_p.get("partial_rotary_factor", 0.25))
    rotary_dim = int(round(head_dim * partial))
    eos_raw = t.get("eos_token_id", 248044)
    eos_ids = tuple(eos_raw) if isinstance(eos_raw, list) else (int(eos_raw),)

    text_spec = Qwen35TextSpec(
        vocab_size=int(t["vocab_size"]),
        hidden_size=int(t["hidden_size"]),
        intermediate_size=int(t["intermediate_size"]),
        num_layers=num_layers,
        layer_types=layer_types,
        num_heads=int(t["num_attention_heads"]),
        num_kv_heads=int(t["num_key_value_heads"]),
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=float(t.get("rope_theta") or rope_p.get("rope_theta", 10_000_000.0)),
        mrope_section=tuple(int(x) for x in rope_p.get("mrope_section", (11, 11, 10))),
        key_heads=int(t.get("linear_num_key_heads", 16)),
        value_heads=int(t.get("linear_num_value_heads", 48)),
        key_dim=int(t.get("linear_key_head_dim", 128)),
        value_dim=int(t.get("linear_value_head_dim", 128)),
        conv_kernel=int(t.get("linear_conv_kernel_dim", 4)),
        rms_eps=float(t.get("rms_norm_eps", 1e-6)),
        tie_word_embeddings=bool(data.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
        image_token_id=int(data.get("image_token_id", 248056)),
        vision_start_id=int(data.get("vision_start_token_id", 248053)),
        vision_end_id=int(data.get("vision_end_token_id", 248054)),
        eos_token_ids=eos_ids,
    )

    vision_spec = None
    if enable_vision and "vision_config" in data:
        v = data["vision_config"]
        vision_spec = VisionConfig(
            hidden_size=int(v["hidden_size"]),
            intermediate_size=int(v["intermediate_size"]),
            depth=int(v["depth"]),
            num_heads=int(v["num_heads"]),
            out_hidden_size=int(v["out_hidden_size"]),
            patch_size=int(v.get("patch_size", 16)),
            temporal_patch_size=int(v.get("temporal_patch_size", 2)),
            merge_size=int(v.get("spatial_merge_size", 2)),
            positions=int(v.get("num_position_embeddings", 2304)),
            deepstack=tuple(int(x) for x in v.get("deepstack_visual_indexes", ())),
            rope_theta=float(v.get("rope_theta", 10_000.0)),
        )
    return "qwen3_5", text_spec, vision_spec


def _normalize_qwen_key(raw_key: str, *, is_qwen35: bool) -> str | None:
    if raw_key.startswith(("mtp.", "rope.")):
        return None
    if raw_key == "lm_head.weight":
        return raw_key
    name = raw_key
    if name.startswith("model.visual."):
        return name.removeprefix("model.")
    if name.startswith("visual."):
        return name
    if name.startswith("model.language_model."):
        return name.removeprefix("model.")
    if name.startswith("language_model."):
        return name
    if name.startswith("model."):
        return f"language_model.{name.removeprefix('model.')}"
    if name.startswith(("layers.", "embed_tokens.", "norm.")):
        return f"language_model.{name}"
    return name


def _stream_load_into_module(
    factory,
    folder: Path,
    device: torch.device,
    dtype: str,
    *,
    is_qwen35: bool,
    enable_vision: bool,
    cache_on_disk: bool,
) -> nn.Module:
    from safetensors import safe_open
    from safetensors.torch import save_file

    with torch.device("meta"):
        model = factory()

    nvfp4_mods: set[str] = set()
    if dtype == "nvfp4":
        nvfp4_mods = replace_linears_with_nvfp4(model, skip_prefixes=("visual.",))

    expected = set(model.state_dict().keys())
    state: dict[str, Tensor] = {}
    base_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    cache_dir: Path | None = None
    if dtype == "nvfp4" and cache_on_disk:
        cache_dir = NVFP4_CACHE_ROOT / (cache_key_for_source(folder) + ("--vis" if enable_vision else "--txt"))
        if cache_dir.is_dir() and (cache_dir / "complete.json").is_file():
            logger.info("[nvfp4_runtime] Loading pre-quantized NVFP4 shards from %s", cache_dir)
            for cf in sorted(cache_dir.glob("*.safetensors")):
                with safe_open(str(cf), framework="pt", device=str(device)) as handle:
                    for k in handle.keys():
                        if k in expected:
                            state[k] = handle.get_tensor(k)
            missing = sorted(expected - set(state))
            if not missing:
                model.load_state_dict(state, assign=True)
                return model.eval().requires_grad_(False)
            logger.warning("[nvfp4_runtime] Cached shards incomplete (%d missing), re-quantizing...", len(missing))
            state.clear()

    shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise RuntimeError(f"No .safetensors files found in {folder}")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for shard_idx, shard in enumerate(shards):
        check()
        shard_out: dict[str, Tensor] = {}
        with safe_open(str(shard), framework="pt", device="cpu") as handle:
            keys = list(handle.keys())
            comfy_nvfp4_layers: set[str] = set()
            for k in keys:
                if k.endswith(".comfy_quant"):
                    meta = json.loads(bytes(handle.get_tensor(k).tolist()).decode())
                    if meta.get("format") == "nvfp4":
                        comfy_nvfp4_layers.add(k.removesuffix(".comfy_quant"))

            for raw_key in keys:
                if raw_key.endswith((".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale", ".pre_quant_scale")):
                    continue
                norm_key = _normalize_qwen_key(raw_key, is_qwen35=is_qwen35)
                if norm_key is None:
                    continue
                if not enable_vision and norm_key.startswith("visual."):
                    continue

                if norm_key.endswith(".weight"):
                    mod_name = norm_key.removesuffix(".weight")
                    if mod_name in nvfp4_mods:
                        raw_stem = raw_key.removesuffix(".weight")
                        if raw_stem in comfy_nvfp4_layers:
                            submod: FastNVFP4Linear = model.get_submodule(mod_name)
                            packed = handle.get_tensor(raw_key).to(device)
                            b_scales = handle.get_tensor(f"{raw_stem}.weight_scale").to(device)
                            t_scale = handle.get_tensor(f"{raw_stem}.weight_scale_2").to(device)
                            smooth = (
                                handle.get_tensor(f"{raw_stem}.pre_quant_scale").to(device)
                                if f"{raw_stem}.pre_quant_scale" in keys
                                else None
                            )
                            submod_tmp = FastNVFP4Linear(
                                submod.in_features, submod.out_features, bias=submod.bias is not None, smoothed=smooth is not None
                            ).to("meta")
                            submod_tmp.load_quantized(packed, b_scales, t_scale, smoothing=smooth, tiled_scales=True)
                            state[f"{mod_name}.packed"] = submod_tmp.packed
                            state[f"{mod_name}.block_scales"] = submod_tmp.block_scales
                            state[f"{mod_name}.tensor_scale"] = submod_tmp.tensor_scale
                            if smooth is not None:
                                setattr(
                                    model.get_submodule(mod_name.rpartition(".")[0]) if "." in mod_name else model,
                                    mod_name.rpartition(".")[2],
                                    FastNVFP4Linear(submod.in_features, submod.out_features, bias=submod.bias is not None, smoothed=True),
                                )
                                expected.add(f"{mod_name}.smoothing")
                                state[f"{mod_name}.smoothing"] = submod_tmp.smoothing
                        else:
                            raw_w = handle.get_tensor(raw_key)
                            packed, b_scales, t_scale = quantize_to_nvfp4(raw_w, device)
                            del raw_w
                            state[f"{mod_name}.packed"] = packed
                            state[f"{mod_name}.block_scales"] = b_scales
                            state[f"{mod_name}.tensor_scale"] = t_scale
                            if cache_dir is not None:
                                shard_out[f"{mod_name}.packed"] = packed.cpu()
                                shard_out[f"{mod_name}.block_scales"] = b_scales.cpu()
                                shard_out[f"{mod_name}.tensor_scale"] = t_scale.cpu()
                        continue

                if norm_key not in expected:
                    continue
                tensor = handle.get_tensor(raw_key)
                placed = tensor.to(device=device, dtype=base_dtype) if tensor.is_floating_point() else tensor.to(device=device)
                state[norm_key] = placed
                if cache_dir is not None:
                    shard_out[norm_key] = placed.cpu()
                del tensor

        if cache_dir is not None and shard_out:
            save_file(shard_out, str(cache_dir / f"shard-{shard_idx:04d}-of-{len(shards):04d}.safetensors"))
            shard_out.clear()

    missing = sorted(expected - set(state))
    if missing:
        raise RuntimeError(f"Checkpoint missing {len(missing)} expected tensor(s), e.g.: {missing[:5]}")

    if cache_dir is not None:
        (cache_dir / "complete.json").write_text(json.dumps({"shards": len(shards)}), encoding="utf-8")

    model.load_state_dict(state, assign=True)
    state.clear()
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if dtype == "int8" and device.type == "cuda":
        from latentflow.vlm.sessions import _to_int8

        _to_int8(model, device)

    return model.eval().requires_grad_(False)


def load_any_vlm(
    source: str,
    *,
    device: torch.device | str = "cuda:0",
    dtype: str = "nvfp4",
    enable_vision: bool = True,
    cache_on_disk: bool = False,
) -> nn.Module:
    """Load either ``Qwen3_5ForConditionalGeneration`` (Qwen3.5/3.8 + Vision) or ``Qwen3VL`` in ``nvfp4``/``int8``/``bf16``."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    eff_dtype = dtype if dev.type == "cuda" else "bf16"

    folder = Path(source).expanduser()
    if not folder.is_dir():
        folder = fetch_folder(source, ["*.safetensors", "config.json", "tokenizer.json"])

    config_path = folder / "config.json"
    if not config_path.is_file():
        raise RuntimeError(f"Missing config.json in {folder}")

    tok_path = folder / "tokenizer.json"
    if not tok_path.is_file() and (folder / "processor" / "tokenizer.json").is_file():
        tok_path = folder / "processor" / "tokenizer.json"
    if not tok_path.is_file():
        raise RuntimeError(f"Missing tokenizer.json in {folder}")

    kind, q35_text, q35_vis = read_qwen35_specs(config_path, enable_vision=enable_vision)
    if kind == "qwen3_5" and q35_text is not None:
        model = _stream_load_into_module(
            lambda: Qwen35VLModel(q35_text, q35_vis),
            folder,
            dev,
            eff_dtype,
            is_qwen35=True,
            enable_vision=q35_vis is not None,
            cache_on_disk=cache_on_disk,
        )
        assert isinstance(model, Qwen35VLModel)
        return model.attach(Qwen35TokenizerWrap(tok_path, q35_text))

    # Standard Qwen3-VL checkpoint
    from latentflow.models.qwen3_vl.config import read_config
    from latentflow.models.qwen3_vl.model import Qwen3VL
    from latentflow.models.qwen3_vl.tokenizer import QwenVLTokenizer

    t_cfg, v_cfg = read_config(config_path)
    model = _stream_load_into_module(
        lambda: Qwen3VL(t_cfg, v_cfg),
        folder,
        dev,
        eff_dtype,
        is_qwen35=False,
        enable_vision=True,
        cache_on_disk=cache_on_disk,
    )
    assert isinstance(model, Qwen3VL)
    return model.attach(QwenVLTokenizer(tok_path))
