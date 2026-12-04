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
