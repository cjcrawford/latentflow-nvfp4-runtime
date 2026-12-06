"""LatentFlow Custom Module: Pure-PyTorch In-Process NVFP4 VLM Runtime (`nvfp4_runtime`), for LatentFlow 1.0.27+.

Registers via LatentFlow's custom_modules loader (custom_modules/README.md in LatentFlow):
- `register_module_router`: `/api/custom-modules/nvfp4-runtime/*` endpoints (LatentFlow 1.0.27+)
- `register_ui_extension` + `web/index.js`: "NVFP4 Runtime" top bar button, modal and Node Inspector widget
  (only on a host with a plugin UI; no released LatentFlow has one)
- `@register_node` + `@executor`: `nvfp4_vlm` workflow node
- `install_hooks()`: patches the Studio Assistant's local provider and model list, and the
  `vlm_critic` node / VLM sessions, so they can use this runtime (see README, "What it changes in
  LatentFlow")

Nothing is loaded onto a GPU and nothing is downloaded at import time.
Trust note: this code runs inside the LatentFlow backend with full privileges.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import latentflow.core.custom_modules as _host
from latentflow.core.registry import BaseNode, NodeRegistry, register_node
from latentflow.core.types import GraphNode, NodeSpec, ParamSpec, PortSpec, PortType
from latentflow.engine.data_pipeline import Item
from latentflow.execution.core import ExecutionContext, NodeResult, executor, implemented_node_types, in_thread, stream
from latentflow.vlm import SCORING_REQUEST, VlmAnswer, parse_score

from .api import router
from .integration import get_or_load_session, install_hooks, load_nvfp4_config

# The host decides what a module can register. A LatentFlow without module routers or without the
# plugin UI still gets the node, the Assistant hook and the VLM session hook; see README, "Requirements".
# LatentFlow 1.0.27 has module routers and no plugin UI.
HAS_ROUTER = hasattr(_host, "register_module_router")
HAS_UI = hasattr(_host, "register_ui_extension") and hasattr(_host, "UIExtensionSpec")

# LatentFlow imports a module as `latentflow_custom_<folder>` and accepts a router only during that
# import. pytest imports this folder a second time under its bare name (see tests/conftest.py); that
# copy registers nothing with the host.
LOADED_BY_HOST = __name__.startswith("latentflow_custom_")

if HAS_ROUTER and LOADED_BY_HOST:
    _host.register_module_router(router)
if HAS_UI and LOADED_BY_HOST:
    _host.register_ui_extension(
        _host.UIExtensionSpec(
            id="nvfp4_runtime",
            title="NVFP4 Runtime",
            subtitle="In-process pure-PyTorch 4-bit NVFP4 loader for Qwen3.8-VL & Qwen3-VL Assistant and VLM nodes",
            icon="cpu",
            accent="#a855f7",
            slot="topbar",
            max_width="860px",
        )
    )


if NodeRegistry.get("nvfp4_vlm") is None:

    @register_node
    class NVFP4VLMNode(BaseNode):
        spec = NodeSpec(
            type="nvfp4_vlm",
            title="NVFP4 Vision-Language Model",
            category="AI Loop",
            icon="brain",
            accent="#a855f7",
            description=(
                "Runs Qwen3.8 / Qwen3.5-VL (+Vision) or Qwen3-VL in-process using pure-PyTorch 4-bit NVFP4 "
                "(E2M1 + FP8 block scales) for dataset auto-captioning, curation, or RL reward scoring."
            ),
            inputs=[
                PortSpec(id="media", label="Dataset Media", port_type=PortType.MEDIA_BATCH, required=False),
                PortSpec(id="text", label="Prompts", port_type=PortType.TEXT_BATCH, required=False),
                PortSpec(id="prediction", label="Generated Sample", port_type=PortType.PREDICTION, required=False),
            ],
            outputs=[
                PortSpec(id="media", label="Scored Media", port_type=PortType.MEDIA_BATCH),
                PortSpec(id="text", label="Refined Captions", port_type=PortType.TEXT_BATCH),
                PortSpec(id="reward", label="Reward / Score", port_type=PortType.REWARD),
            ],
            params=[
                ParamSpec(
                    name="role",
                    label="Operating Mode",
                    kind="select",
                    default="auto_captioner",
                    options=["auto_captioner", "dataset_curator", "rl_reward_judge"],
                    option_help={
                        "auto_captioner": "Generate descriptive training captions for every image or video item.",
                        "dataset_curator": "Score every dataset sample from 0 to 10 against the quality rubric.",
                        "rl_reward_judge": "Score generated rollout samples during Flow-GRPO reinforcement learning.",
                    },
                    description="Whether this VLM writes training captions, scores dataset items, or judges RL rollouts.",
                ),
                ParamSpec(
                    name="model_path",
                    label="Checkpoint Folder or Repo",
                    kind="string",
                    default="",
                    placeholder="/path/to/checkpoint-folder or org/repo",
                    description=(
                        "Local Hugging Face checkpoint folder (BF16 or NVFP4) or Hub repo ID. "
                        "Empty = use the checkpoint saved in the NVFP4 Runtime modal."
                    ),
                ),
                ParamSpec(
                    name="dtype",
                    label="Weight Precision",
                    kind="select",
                    default="nvfp4",
                    options=["nvfp4", "int8", "bf16"],
                    option_help={
                        "nvfp4": "4-bit E2M1 weights with FP8-E4M3 16-element block scales (~16 GB VRAM for 27B).",
                        "int8": "8-bit ConvRot tensorwise quantization (~28 GB VRAM for 27B).",
                        "bf16": "Unquantized bfloat16 weights (~54 GB VRAM for 27B).",
                    },
                    description="nvfp4 compresses 27B weights from ~54 GB to ~16 GB VRAM in pure PyTorch.",
                ),
                ParamSpec(
                    name="device",
                    label="GPU Device",
                    kind="string",
                    default="cuda:0",
                    placeholder="cuda:0",
                    description="CUDA device where quantized NVFP4 buffers and vision features reside (e.g. cuda:0 or cuda:1).",
                ),
                ParamSpec(
                    name="enable_vision",
                    label="Enable Vision Tower",
                    kind="boolean",
                    default=True,
                    description="Load the multimodal vision encoder so the model can inspect images and video frames.",
                ),
                ParamSpec(
                    name="cache_on_disk",
                    label="Cache NVFP4 Shards on Disk",
                    kind="boolean",
                    default=False,
                    description="Persist quantized NVFP4 shards under workspace/cache/nvfp4/ for fast reloads.",
                ),
                ParamSpec(
                    name="trigger_prefix",
                    label="Trigger Prefix",
                    kind="string",
                    default="",
                    visible_when={"role": ["auto_captioner", "dataset_curator"]},
                    description="Optional activation token or phrase prepended to generated captions.",
                ),
                ParamSpec(
                    name="video_frames_to_sample",
                    label="Video Frames",
                    kind="integer",
                    default=4,
                    min=1,
                    max=16,
                    description="Number of evenly spaced frames extracted when captioning or scoring video clips.",
                ),
                ParamSpec(
                    name="rubric",
                    label="Instruction / Rubric",
                    kind="code",
                    default="Write a detailed training caption describing subject, pose, lighting, and framing. Output only the caption.",
                    description="Prompt instruction for caption generation or quality scoring criteria.",
                ),
            ],
        )


if "nvfp4_vlm" not in implemented_node_types():

    @executor("nvfp4_vlm")
    async def _run_nvfp4_vlm(node: GraphNode, inputs: dict[str, Any], ctx: ExecutionContext) -> NodeResult:
        role = str(node.params.get("role", "auto_captioner"))
        cfg = load_nvfp4_config()
        model_path = str(node.params.get("model_path") or cfg.get("model_path") or "").strip()
        dtype = str(node.params.get("dtype") or "nvfp4")
        device = str(node.params.get("device") or cfg.get("device") or "cuda:0")
        enable_vis = bool(node.params.get("enable_vision", True))
        cache_disk = bool(node.params.get("cache_on_disk", False))
        frames = int(node.params.get("video_frames_to_sample", 4) or 4)

        if role == "rl_reward_judge":
            return NodeResult(
                values={"reward": {}},
                label="NVFP4 Judge",
                value=f"{dtype} on {device}",
                details={"model": model_path, "dtype": dtype, "device": device},
            )

        items = stream(inputs.get("media")) or stream(inputs.get("text"))
        if not items:
            raise RuntimeError("nvfp4_vlm: connect a Dataset Loader or Media stream to process items.")

        session = await in_thread(
            lambda: get_or_load_session(
                model_path,
                dtype=dtype,
                device=device,
                enable_vision=enable_vis,
                cache_on_disk=cache_disk,
                frames=frames,
            )
        )
        rubric = str(node.params.get("rubric") or "").strip()
        prefix = str(node.params.get("trigger_prefix") or "").strip()
        kept: list[Item] = []
        preview: str | None = None

        instruction = (
            rubric or "Write a detailed training caption for this file. Output only the caption."
            if role == "auto_captioner"
            else f"{rubric or 'Rate the visual quality of this training sample.'}\n\n{SCORING_REQUEST}"
        )

        try:
            for idx, item in enumerate(items, start=1):
                if ctx.should_stop():
                    break
                ans: VlmAnswer = await in_thread(session.ask, item.path, instruction, prefix if role == "auto_captioner" else "")
                preview = ans.preview or preview
                await ctx.progress(node.id, idx, len(items), ans.preview)
                if ans.error:
                    await ctx.log("warn", f"[NVFP4-VLM] [{idx}/{len(items)}] {item.path.name}: {ans.error}")
                    continue
                if role == "auto_captioner":
                    updated = replace(item, caption=ans.text)
                    kept.append(updated)
                    await ctx.log("info", f"[NVFP4-VLM] [{idx}/{len(items)}] {item.path.name} -> {ans.text[:100]}")
                else:
                    sc = parse_score(ans.text)
                    if sc is None:
                        await ctx.log("warn", f"[NVFP4-VLM] [{idx}/{len(items)}] {item.path.name}: no score parsed")
                        continue
                    kept.append(replace(item, score=sc))
                    await ctx.log("info", f"[NVFP4-VLM] [{idx}/{len(items)}] {item.path.name} -> {sc:g}/10")
        finally:
            await in_thread(session.close)

        if not kept:
            raise RuntimeError("nvfp4_vlm: no items could be processed.")

        if role == "auto_captioner":
            if not any(n.type == "save_to_disk" for n in ctx.plan.nodes_by_id.values()):
                for item in kept:
                    item.path.with_suffix(".txt").write_text(item.caption + "\n", encoding="utf-8")
            label, val = "Captioned", f"{len(kept)}/{len(items)} ({dtype})"
        else:
            mean_sc = sum(i.score for i in kept if i.score is not None) / len(kept)
            label, val = "Mean score", f"{mean_sc:.2f} ({len(kept)}/{len(items)})"

        scores = {str(i.path): i.score for i in kept if i.score is not None}
        return NodeResult(values={"media": kept, "text": kept, "reward": scores}, label=label, value=val, preview=preview)


install_hooks()
