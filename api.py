"""FastAPI endpoints for inspecting, configuring, preloading & unloading the In-Process NVFP4 VLM Runtime."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .integration import get_or_load_session, load_nvfp4_config, runtime_state, save_nvfp4_config, unload_active_session

router = APIRouter(prefix="/api/custom-modules/nvfp4-runtime", tags=["custom:nvfp4_runtime"])


class Nvfp4SaveBody(BaseModel):
    model_path: str | None = None
    dtype: str | None = None
    device: str | None = None
    search_dir: str | None = None
    enable_vision: bool | None = None
    cache_quantized_on_disk: bool | None = None
    allow_during_training: bool | None = None
    bind_assistant: bool = True


@router.get("/state")
def get_nvfp4_state() -> dict[str, Any]:
    return runtime_state()


@router.post("/save")
def post_nvfp4_save(body: Nvfp4SaveBody) -> dict[str, Any]:
    updates = body.model_dump(exclude={"bind_assistant"}, exclude_none=True)
    save_nvfp4_config(updates, bind_assistant=body.bind_assistant)
    return runtime_state()


@router.post("/preload")
async def post_nvfp4_preload() -> dict[str, Any]:
    cfg = load_nvfp4_config()
    src = str(cfg.get("model_path") or "").strip()
    if not src:
        raise HTTPException(status_code=400, detail="Set a checkpoint path or repo ID before preloading.")
    try:
        await asyncio.to_thread(lambda: get_or_load_session(src))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return runtime_state()


@router.post("/unload")
def post_nvfp4_unload() -> dict[str, Any]:
    freed = unload_active_session()
    return {"unloaded": freed, **runtime_state()}
