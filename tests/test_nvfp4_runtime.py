from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

import latentflow.main  # noqa: F401


def test_nvfp4_linear_quantization_and_xml_tool_parser() -> None:
    import importlib

    quant = importlib.import_module("latentflow_custom_nvfp4_runtime.quant")
    local_mod = sys.modules["latentflow.assistant.providers.local"]

    torch.manual_seed(42)
    weight = torch.randn(64, 128, dtype=torch.bfloat16) * 0.08
    bias = torch.randn(64, dtype=torch.bfloat16) * 0.01
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)

    packed, b_scales, t_scale = quant.quantize_to_nvfp4(weight, torch.device("cpu"))
    layer = quant.FastNVFP4Linear(128, 64, bias=True)
    layer.load_quantized(packed, b_scales, t_scale, bias=bias)

    ref_out = F.linear(x.float(), weight.float(), bias.float())
    q_out = layer(x).float()
    cos_sim = F.cosine_similarity(ref_out.flatten(), q_out.flatten(), dim=0).item()
    assert cos_sim > 0.985

    raw_reply = (
        "Checking mappings.\n\n"
        "<tool_call>\n<function=scan_local_model_mappings>\n"
        "<parameter=comfy_models_dir>\n/path/to/ComfyUI/models\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    parsed = local_mod.parse(raw_reply)
    assert len(parsed.calls) == 1
    assert parsed.calls[0].name == "scan_local_model_mappings"
    assert parsed.calls[0].args == {"comfy_models_dir": "/path/to/ComfyUI/models"}


def test_checkpoints_are_found_two_levels_below_a_search_folder(tmp_path) -> None:
    import importlib

    integration = importlib.import_module("latentflow_custom_nvfp4_runtime.integration")

    deep = tmp_path / "Org" / "Model-A"
    deep.mkdir(parents=True)
    (deep / "config.json").write_text('{"model_type": "qwen3_5", "vision_config": {}}', encoding="utf-8")
    (deep / "model.safetensors").write_bytes(b"0" * 16)
    (tmp_path / "Org" / "not-a-model").mkdir()
    (tmp_path / ".hidden" / "Model-B").mkdir(parents=True)
    ((tmp_path / ".hidden" / "Model-B") / "config.json").write_text("{}", encoding="utf-8")

    found = integration.discover_local_vlms(str(tmp_path))
    assert [m["path"] for m in found] == [str(deep)]
    assert found[0]["has_vision"] is True and found[0]["arch"] == "qwen3_5 +vision"


def test_a_prompt_continued_from_a_kept_state_gives_the_same_result() -> None:
    """Reading a prompt in parts from kept states must give what reading it whole gives."""
    import importlib

    qwen = importlib.import_module("latentflow_custom_nvfp4_runtime.qwen35_vl")

    torch.manual_seed(0)
    spec = qwen.Qwen35TextSpec(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_layers=4,
        layer_types=("linear_attention", "linear_attention", "linear_attention", "full_attention"),
        num_heads=4, num_kv_heads=2, head_dim=8, rotary_dim=4, mrope_section=(1, 1, 0),
        key_heads=2, value_heads=4, key_dim=8, value_dim=8, image_token_id=96,
    )
    model = qwen.Qwen35VLModel(spec, None).float().eval()
    for param in model.parameters():
        torch.nn.init.normal_(param, std=0.2)

    def read(ids: list[int], system_end: int):
        tokens = torch.tensor([ids])
        positions = torch.arange(len(ids)).expand(3, -1)
        mask = torch.zeros(len(ids), dtype=torch.bool)
        with torch.no_grad():
            hidden, _ = model._read_prompt(ids, model.language_model.embed_tokens(tokens), positions, mask, None, system_end)
            return model.logits(hidden[0, -1])

    def whole(ids: list[int]):
        tokens = torch.tensor([ids])
        with torch.no_grad():
            hidden, _ = model.language_model(model.language_model.embed_tokens(tokens), torch.arange(len(ids)).expand(3, -1))
            return model.logits(hidden[0, -1])

    system = [int(t) for t in torch.randint(0, 90, (40,))]
    first = system + [int(t) for t in torch.randint(0, 90, (50,))]
    longer = first[:-10] + [int(t) for t in torch.randint(0, 90, (45,))]   # same conversation, one turn later
    other = system + [int(t) for t in torch.randint(0, 90, (33,))]          # another conversation, same system

    assert torch.allclose(read(first, 40), whole(first), atol=1e-4)
    assert set(model._kept) == {"system", "recent"}
    assert torch.allclose(read(longer, 40), whole(longer), atol=1e-4)       # continues from "recent"
    assert torch.allclose(read(other, 40), whole(other), atol=1e-4)         # continues from "system"
    changed = [5] + other[1:]
    assert torch.allclose(read(changed, 40), whole(changed), atol=1e-4)     # nothing fits: read whole


def test_the_kitchen_kernel_and_the_lookup_table_decode_the_same_weights() -> None:
    """With comfy-kitchen and a GPU the layer uses its kernel; it must give what the table gives."""
    import importlib

    import pytest

    quant = importlib.import_module("latentflow_custom_nvfp4_runtime.quant")
    if not torch.cuda.is_available() or quant.kitchen() is None:
        pytest.skip("needs a CUDA GPU and comfy-kitchen")
    device = torch.device("cuda")
    torch.manual_seed(1)
    for rows, cols, chunk in ((48, 320, None), (1000, 300, None), (640, 256, 256)):
        weight = (torch.randn(rows, cols, device=device) * 0.05).to(torch.bfloat16)
        layer = quant.FastNVFP4Linear(cols, rows)
        layer.load_quantized(*quant.quantize_to_nvfp4(weight, device))
        table = layer._decode_slice(0, layer.rows, torch.bfloat16)[:rows].float()
        x = torch.randn(3, cols, device=device, dtype=torch.bfloat16)
        if chunk:  # a head with more rows than one chunk
            quant._ROW_CHUNK_FORWARD, kept = chunk, quant._ROW_CHUNK_FORWARD
        try:
            out = layer(x).float()
        finally:
            if chunk:
                quant._ROW_CHUNK_FORWARD = kept
        assert layer._tiled is not None and layer.block_scales.numel() == 0
        expected = F.linear(x.float(), table)
        assert torch.allclose(out, expected, rtol=3e-2, atol=3e-2)


def test_reading_tokens_in_chunks_matches_reading_them_one_by_one() -> None:
    """The chunked linear-attention recurrence must give what the token-by-token loop gives."""
    import importlib

    qwen = importlib.import_module("latentflow_custom_nvfp4_runtime.qwen35_vl")
    torch.manual_seed(3)
    for length in (32, 64, 150, 333):
        q, k = torch.randn(1, length, 2, 16), torch.randn(1, length, 2, 16)
        v = torch.randn(1, length, 4, 8)
        decay_log = -torch.rand(1, length, 4) * 0.5
        beta = torch.rand(1, length, 4)
        start = torch.randn(1, 4, 16, 8) * 0.3

        memory, outs = start, []
        for t in range(length):  # one token at a time: the reference
            out, memory = qwen._delta_step_or_seq(q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], decay_log[:, t : t + 1], beta[:, t : t + 1], memory)
            outs.append(out)
        chunk_out, chunk_memory = qwen._delta_step_or_seq(q, k, v, decay_log, beta, start)
        assert torch.allclose(chunk_out, torch.cat(outs, dim=1), atol=2e-4, rtol=2e-4)
        assert torch.allclose(chunk_memory, memory, atol=2e-4, rtol=2e-4)
