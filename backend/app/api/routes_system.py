"""System health, GPU/VRAM telemetry, model preloading, and runtime preferences."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import RuntimePreferences, settings
from app.database import BenchmarkRun, Meeting, TtsArtifact, get_db
from app.services.ami_corpus import list_cached_ami_samples
from app.services.model_manager import model_manager

router = APIRouter(prefix="/api/v1/system", tags=["system"])


@router.get("/health")
async def system_health(db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    telemetry = model_manager.get_system_telemetry()
    meetings_count = (await db.execute(select(func.count(Meeting.id)))).scalar_one()
    tts_count = (await db.execute(select(func.count(TtsArtifact.id)))).scalar_one()
    bench_count = (await db.execute(select(func.count(BenchmarkRun.id)))).scalar_one()
    ami_count = len(list_cached_ami_samples())

    telemetry["counts"] = {
        "meetings": meetings_count,
        "ami_cached": ami_count,
        "tts_artifacts": tts_count,
        "benchmarks": bench_count,
    }
    return telemetry


@router.get("/settings", response_model=RuntimePreferences)
async def get_settings() -> RuntimePreferences:
    prefs = settings.load_runtime_preferences()
    # Mask API keys in GET responses while signaling presence
    masked = prefs.model_copy()
    if masked.openai_api_key:
        masked.openai_api_key = "sk-***" + masked.openai_api_key[-4:]
    if masked.hf_token:
        masked.hf_token = "hf_***" + masked.hf_token[-4:]
    return masked


@router.put("/settings", response_model=RuntimePreferences)
async def update_settings(new_prefs: RuntimePreferences) -> RuntimePreferences:
    current = settings.load_runtime_preferences()
    # Keep existing secret if client echoed masked placeholder
    if new_prefs.openai_api_key.startswith("sk-***"):
        new_prefs.openai_api_key = current.openai_api_key
    if new_prefs.hf_token.startswith("hf_***"):
        new_prefs.hf_token = current.hf_token
    saved = settings.save_runtime_preferences(new_prefs)
    return saved


@router.post("/models/preload")
async def preload_models() -> dict[str, Any]:
    assets = await asyncio.to_thread(model_manager.preload_onnx_assets)
    return {"ready": all(assets.values()), "assets": assets}


@router.get("/llm/models")
async def list_llm_models() -> dict[str, Any]:
    prefs = settings.load_runtime_preferences()
    if not prefs.openai_base_url:
        return {"ok": False, "error": "openai_base_url is not configured.", "models": []}
    url = prefs.openai_base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {prefs.openai_api_key}"} if prefs.openai_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()
            models = [m.get("id", "") for m in payload.get("data", []) if isinstance(m, dict) and m.get("id")]
            return {"ok": True, "models": models}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "models": []}


@router.post("/llm/test")
async def test_llm_connection() -> dict[str, Any]:
    prefs = settings.load_runtime_preferences()
    if not prefs.openai_api_key:
        return {"ok": False, "error": "API key is empty."}
    t0 = time.perf_counter()

    def _ping() -> str:
        from openai import OpenAI

        client = OpenAI(
            api_key=prefs.openai_api_key,
            base_url=prefs.openai_base_url,
            timeout=45.0,
        )
        resp = client.chat.completions.create(
            model=prefs.openai_model,
            messages=[{"role": "user", "content": "Reply with OK"}],
            max_tokens=128,
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()

    try:
        reply = await asyncio.to_thread(_ping)
        return {
            "ok": True,
            "model": prefs.openai_model,
            "reply": reply,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        return {
            "ok": False,
            "model": prefs.openai_model,
            "error": f"{type(exc).__name__}: {exc}",
        }
