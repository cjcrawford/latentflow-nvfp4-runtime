"""Hooks pure-PyTorch NVFP4 VLM loading into LatentFlow's Assistant, Model Catalogue, and VLM Sessions."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import re
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import torch

import latentflow.assistant.providers.catalogue as catalogue_mod
import latentflow.assistant.providers.local as local_mod
import latentflow.vlm.sessions as vlm_sessions_mod
from latentflow.assistant import settings as assistant_settings
from latentflow.assistant.providers.base import arguments
from latentflow.assistant.types import AssistantError, Reply, ToolCall, ToolSpec
from latentflow.core.database import db_get_config, db_set_config, init_db
from latentflow.core.registry import NodeRegistry
from latentflow.engine.media import media_kind

from .qwen35_vl import Qwen35VLModel, load_any_vlm

logger = logging.getLogger("latentflow.custom_modules.nvfp4_runtime")

CONFIG_KEY = "custom_module:nvfp4_runtime"
DEFAULT_NVFP4_CONFIG: dict[str, Any] = {
    "model_path": "",
    "dtype": "nvfp4",
    "device": "cuda:0",
    "search_dir": "",
    "enable_vision": True,
    "cache_quantized_on_disk": False,
    "allow_during_training": False,
}

_XML_TOOL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
    re.DOTALL,
)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)

_LOCK = threading.Lock()
_ACTIVE_SESSION: "NVFP4Session | None" = None
_ACTIVE_KEY: tuple[Any, ...] | None = None


def load_nvfp4_config() -> dict[str, Any]:
    init_db()
    saved = db_get_config(CONFIG_KEY)
    out = dict(DEFAULT_NVFP4_CONFIG)
    if isinstance(saved, dict):
        out.update(saved)
    return out


def save_nvfp4_config(updates: dict[str, Any], *, bind_assistant: bool = False) -> dict[str, Any]:
    cfg = load_nvfp4_config()
    for k in DEFAULT_NVFP4_CONFIG:
        if k in updates and updates[k] is not None:
            cfg[k] = type(DEFAULT_NVFP4_CONFIG[k])(updates[k])
    init_db()
    db_set_config(CONFIG_KEY, cfg)
    if bind_assistant and cfg["model_path"]:
        assistant_settings.save(
            {
                "enabled": True,
                "provider": "local_transformers",
                "model": cfg["model_path"],
                "vision": bool(cfg["enable_vision"]),
            }
        )
    return cfg


def _location_roots() -> list[Path]:
    """The enabled model locations of a LatentFlow that has them (Settings > Model locations)."""
    try:
        from latentflow.core import model_locations
    except ImportError:
        return []
    try:
        return [root for root, loc in model_locations.readable_roots() if loc.get("kind") != "huggingface_cache"]
    except Exception:
        return []


def _checkpoint_folders(root: Path, depth: int = 2) -> list[Path]:
    """`root` and the folders up to `depth` levels below it (org/model layouts), hidden ones skipped."""
    out, level = [root], [root]
    for _ in range(depth):
        below: list[Path] = []
        for folder in level:
            try:
                below += [d for d in sorted(folder.iterdir()) if d.is_dir() and not d.name.startswith(".")]
            except OSError:
                continue
        out += below
        level = below
    return out[:2000]


def discover_local_vlms(search_dir: str | None = None) -> list[dict[str, Any]]:
    cfg = load_nvfp4_config()
    roots = []
    for candidate in (search_dir, cfg.get("search_dir"), str(Path(cfg.get("model_path", "")).parent) if cfg.get("model_path") else "",
                      *_location_roots()):
        if candidate:
            p = Path(candidate).expanduser()
            if p.is_dir() and p not in roots:
                roots.append(p)

    found: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for root in roots:
        for d in _checkpoint_folders(root):
            resolved = d.resolve()
            if resolved in seen:
                continue
            cfg_file = d / "config.json"
            sfs = list(d.glob("*.safetensors"))
            if not cfg_file.is_file() or not sfs:
                continue
            seen.add(resolved)
            try:
                meta = json.loads(cfg_file.read_text(encoding="utf-8"))
                arch = (meta.get("architectures") or [meta.get("model_type", "LLM")])[0]
                has_vis = "vision_config" in meta
                size_gb = round(sum(f.stat().st_size for f in sfs) / (1024**3), 2)
                found.append(
                    {
                        "name": d.name,
                        "path": str(d),
                        "arch": f"{arch}{' +vision' if has_vis else ''}",
                        "has_vision": has_vis,
                        "size_gb": size_gb,
                    }
                )
            except Exception:
                continue
    return found


def gpu_inventory() -> list[dict[str, Any]]:
    if not torch.cuda.is_available():
        return []
    out = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        out.append(
            {
                "index": idx,
                "name": props.name,
                "total_gb": round(props.total_memory / (1024**3), 1),
            }
        )
    return out


class NVFP4Session:
    """Drop-in compatible with ``NativeSession`` & ``LocalProvider``."""

    def __init__(
        self,
        source: str,
        *,
        dtype: str = "nvfp4",
        device: str = "cuda:0",
        enable_vision: bool = True,
        cache_on_disk: bool = False,
        frames: int = 4,
    ) -> None:
        self.source = source
        self.dtype = dtype
        self.device_str = device
        self.frames = max(1, frames)
        self.model = load_any_vlm(
            source,
            device=device,
            dtype=dtype,
            enable_vision=enable_vision,
            cache_on_disk=cache_on_disk,
        )

    def generate_chat(
        self, images: list[Any], text: str, system: str = "", *, max_new_tokens: int = 2048, thinking: bool = False
    ) -> str:
        if isinstance(self.model, Qwen35VLModel):
            return self.model.generate(images, text, system, max_new_tokens=max_new_tokens, thinking=thinking)
        return self.model.generate(images, text, system, max_new_tokens=max_new_tokens)

    def ask(self, path: Path, instruction: str, prefix: str) -> vlm_sessions_mod.VlmAnswer:
        from latentflow.execution.core import image_data_url
        from latentflow.vlm.frames import pictures_of

        try:
            pictures = pictures_of(path, self.frames)
        except Exception as exc:
            return vlm_sessions_mod.VlmAnswer("", None, str(exc))
        video = media_kind(path) == "video"
        question = (
            f"{instruction}\n\n(The pictures are {len(pictures)} frames of one video in order; describe it as a video, including motion.)"
            if video and len(pictures) > 1
            else instruction
        )
        max_px = vlm_sessions_mod._VIDEO_PIXELS if video else vlm_sessions_mod._IMAGE_PIXELS
        text = self.model.generate(pictures, question, max_new_tokens=320, max_pixels=max_px)
        if prefix and not text.lower().startswith(prefix.lower()):
            text = f"{prefix}, {text}"
        return vlm_sessions_mod.VlmAnswer(
            text, image_data_url(pictures[0], 320), "" if text else "the model returned nothing"
        )

    def vram_gb(self) -> float:
        if self.model is None:
            return 0.0
        total = sum(t.numel() * t.element_size() for t in self.model.parameters())
        total += sum(b.numel() * b.element_size() for b in self.model.buffers())
        total += sum(m.scale_bytes() for m in self.model.modules() if hasattr(m, "scale_bytes"))
        return round(total / (1024**3), 2)

    def close(self) -> None:
        """Keep quantized weights warm across calls; release transient allocator blocks only."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def get_or_load_session(
    source: str,
    *,
    dtype: str | None = None,
    device: str | None = None,
    enable_vision: bool | None = None,
    cache_on_disk: bool | None = None,
    frames: int = 4,
) -> NVFP4Session:
    global _ACTIVE_SESSION, _ACTIVE_KEY
    cfg = load_nvfp4_config()
    eff_source = source or cfg.get("model_path") or local_mod.DEFAULT_MODEL
    eff_dtype = dtype or cfg.get("dtype", "nvfp4")
    eff_dev = device or cfg.get("device", "cuda:0")
    eff_vis = bool(cfg.get("enable_vision", True)) if enable_vision is None else enable_vision
    eff_cache = bool(cfg.get("cache_quantized_on_disk", False)) if cache_on_disk is None else cache_on_disk
    key = (str(Path(eff_source).expanduser()), eff_dtype, eff_dev, eff_vis)

    with _LOCK:
        if _ACTIVE_SESSION is not None and _ACTIVE_SESSION.model is not None and _ACTIVE_KEY == key:
            _ACTIVE_SESSION.frames = max(1, frames)
            return _ACTIVE_SESSION
        if _ACTIVE_SESSION is not None:
            _ACTIVE_SESSION.unload()
            _ACTIVE_SESSION = None
        _ACTIVE_SESSION = NVFP4Session(
            eff_source,
            dtype=eff_dtype,
            device=eff_dev,
            enable_vision=eff_vis,
            cache_on_disk=eff_cache,
            frames=frames,
        )
        _ACTIVE_KEY = key
        return _ACTIVE_SESSION


def unload_active_session() -> bool:
    global _ACTIVE_SESSION, _ACTIVE_KEY
    with _LOCK:
        if _ACTIVE_SESSION is None:
            return False
        _ACTIVE_SESSION.unload()
        _ACTIVE_SESSION = None
        _ACTIVE_KEY = None
        return True


def runtime_state() -> dict[str, Any]:
    cfg = load_nvfp4_config()
    loaded = _ACTIVE_SESSION is not None and _ACTIVE_SESSION.model is not None
    return {
        "config": cfg,
        "loaded": loaded,
        "loaded_source": _ACTIVE_SESSION.source if loaded and _ACTIVE_SESSION else "",
        "loaded_vram_gb": _ACTIVE_SESSION.vram_gb() if loaded and _ACTIVE_SESSION else 0.0,
        "gpus": gpu_inventory(),
        "discovered_models": discover_local_vlms(),
    }


def _parse_with_xml_fallback(orig_parse, raw_text: str) -> Reply:
    reply = orig_parse(raw_text)
    if reply.calls or "<tool_call>" not in reply.text:
        return reply
    calls: list[ToolCall] = []
    for match in _XML_TOOL_RE.finditer(reply.text):
        fn_name = match.group(1).strip()
        body = match.group(2)
        parsed_args: dict[str, Any] = {}
        for pm in _XML_PARAM_RE.finditer(body):
            pk, pv = pm.group(1).strip(), pm.group(2).strip()
            try:
                parsed_args[pk] = json.loads(pv)
            except Exception:
                parsed_args[pk] = pv
        if fn_name:
            calls.append(ToolCall(uuid.uuid4().hex[:12], fn_name, arguments(parsed_args)))
    cleaned = _XML_TOOL_RE.sub("", reply.text).strip()
    return Reply(cleaned, calls)


def _is_nvfp4_candidate(source: str, cfg: dict[str, Any]) -> bool:
    if cfg.get("dtype") == "nvfp4":
        return True
    p = Path(source).expanduser()
    if p.is_dir() and (p / "config.json").is_file():
        try:
            meta = json.loads((p / "config.json").read_text(encoding="utf-8"))
            if str(meta.get("model_type", "")).startswith("qwen3_5"):
                return True
        except Exception:
            pass
    return False


def install_hooks() -> None:
    if getattr(local_mod, "_lf_nvfp4_hooked", False):
        return
    local_mod._lf_nvfp4_hooked = True

    # 1. Parse both ```tool blocks and Qwen3.8 <tool_call><function=...> blocks
    orig_parse = local_mod.parse
    local_mod.parse = lambda text: _parse_with_xml_fallback(orig_parse, text)

    # 2. Hook LocalProvider so in-app Assistant runs Qwen3.8 / Qwen3-VL in NVFP4 natively
    orig_reply = local_mod.LocalProvider.reply
    orig_close = local_mod.LocalProvider.close

    async def nvfp4_reply(self: local_mod.LocalProvider, system: str, messages: list[dict[str, Any]], tools: list[ToolSpec]) -> Reply:
        cfg = load_nvfp4_config()
        chosen = self.source
        if chosen in ("", local_mod.DEFAULT_MODEL, "Qwen/Qwen3.5-9B") and cfg.get("model_path"):
            chosen = str(cfg["model_path"])
        if not _is_nvfp4_candidate(chosen, cfg):
            return await orig_reply(self, system, messages, tools)

        from latentflow.main import trainer

        if trainer.status == "running" and not cfg.get("allow_during_training", False):
            raise AssistantError(
                "Training is active and NVFP4 'Allow During Training' is disabled. Enable it in the NVFP4 Runtime settings or wait for the run."
            )

        listed = "\n".join(
            f"- {t.name}: {t.description} Arguments: {json.dumps(t.schema.get('properties', {}))}" for t in tools
        )
        pictures = [url for m in messages for url in m.get("images") or []][-4:]

        def _run_gen() -> str:
            from latentflow.assistant.tools.pictures import open_data_url

            session = get_or_load_session(chosen)
            imgs = [open_data_url(u).convert("RGB") for u in pictures] if cfg.get("enable_vision", True) else []
            budget = self.reply_tokens + 4096 if self.thinking else self.reply_tokens
            return session.generate_chat(
                imgs,
                f"{local_mod.transcript(messages)}",
                f"{system}\n\n{local_mod.PROTOCOL}{listed}",
                max_new_tokens=budget,
                thinking=bool(self.thinking),
            )

        raw = await asyncio.to_thread(_run_gen)
        return local_mod.parse(raw)

    async def nvfp4_close(self: local_mod.LocalProvider) -> None:
        await orig_close(self)

    local_mod.LocalProvider.reply = nvfp4_reply  # type: ignore[method-assign]
    local_mod.LocalProvider.close = nvfp4_close  # type: ignore[method-assign]

    # 3. Surface discovered local checkpoints in Assistant ModelPicker
    orig_list_models = catalogue_mod.list_models

    async def patched_list_models(provider: str) -> dict[str, Any]:
        res = await orig_list_models(provider)
        if provider in ("local", "local_transformers"):
            cfg = load_nvfp4_config()
            local_paths = [m["path"] for m in discover_local_vlms()]
            cfg_path = str(cfg.get("model_path") or "").strip()
            if cfg_path and cfg_path not in local_paths:
                local_paths.insert(0, cfg_path)
            merged = [*local_paths, *[m for m in res.get("models", []) if m not in local_paths]]
            default = cfg_path or (local_paths[0] if local_paths else res.get("default", ""))
            return {"models": merged, "default": default, "error": None}
        return res

    catalogue_mod.list_models = patched_list_models
    if "latentflow.api.assistant" in sys.modules:
        sys.modules["latentflow.api.assistant"].list_models = patched_list_models

    # 4. Extend VLMCriticNode & vlm.sessions.open_session to support nvfp4 & Qwen3.5/3.8-VL
    node_cls = NodeRegistry.get("vlm_critic")
    if node_cls is not None:
        for p in node_cls.spec.params:
            if p.name == "model_precision":
                if p.options and "nvfp4" not in p.options:
                    p.options = ["nvfp4", *p.options]
                p.option_help = {
                    **(p.option_help or {}),
                    "nvfp4": "4-bit NVFP4 (E2M1 + FP8 block scales): runs 27B VLMs in ~16 GB VRAM.",
                }
                if p.visible_when and "provider" in p.visible_when and "local_transformers" not in p.visible_when["provider"]:
                    p.visible_when["provider"] = [*p.visible_when["provider"], "local_transformers"]

    orig_open_session = vlm_sessions_mod.open_session

    def patched_open_session(node):
        params = dict(node.params)
        provider = str(params.get("provider", vlm_sessions_mod.NATIVE))
        precision = str(params.get("model_precision", "bf16"))
        source = str(params.get("model_name", "") or "").strip()
        cfg = load_nvfp4_config()
        if provider in (vlm_sessions_mod.NATIVE, "local_transformers", "local_qwen35_9b"):
            if precision == "nvfp4" or _is_nvfp4_candidate(source, {"dtype": precision}):
                target_src = source or str(cfg.get("model_path") or local_mod.DEFAULT_MODEL)
                return get_or_load_session(
                    target_src,
                    dtype="nvfp4" if precision == "nvfp4" else precision,
                    frames=int(params.get("video_frames_to_sample", 4) or 4),
                )
        return orig_open_session(node)

    vlm_sessions_mod.open_session = patched_open_session
    for mod_name in ("latentflow.vlm", "latentflow.execution.nodes.vlm", "latentflow.training.rl.judge"):
        if mod_name in sys.modules and hasattr(sys.modules[mod_name], "open_session"):
            setattr(sys.modules[mod_name], "open_session", patched_open_session)
