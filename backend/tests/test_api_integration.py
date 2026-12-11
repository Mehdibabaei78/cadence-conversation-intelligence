"""End-to-end FastAPI integration tests across REST endpoints and pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from app.database import init_db
from app.main import app
from app.services.audio_utils import save_wav_float32


@pytest.mark.asyncio
async def test_health_upload_pipeline_and_exports(tmp_path: Path) -> None:
    await init_db()
    # Create a short 1.5s test WAV to exercise upload + pipeline + exports cleanly
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    audio = 0.05 * np.sin(2 * np.pi * 220 * t)
    wav_file = tmp_path / "sample_meeting.wav"
    save_wav_float32(audio, wav_file, sr)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/api/v1/system/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        with wav_file.open("rb") as f:
            up = await client.post(
                "/api/v1/meetings/upload",
                files={"file": ("sample_meeting.wav", f, "audio/wav")},
                data={"title": "Integration Test Meeting", "auto_run": "false"},
            )
        assert up.status_code == 200
        mtg = up.json()
        mtg_id = mtg["id"]

        run_resp = await client.post(
            f"/api/v1/meetings/{mtg_id}/run",
            json={
                "whisper_model": "base",
                "diarizer": "acoustic_fallback",
                "llm_provider": "extractive",
                "generate_tts_briefing": True,
            },
        )
        assert run_resp.status_code == 200

        # Poll until completed
        detail = None
        for _ in range(45):
            await asyncio.sleep(0.5)
            r = await client.get(f"/api/v1/meetings/{mtg_id}")
            detail = r.json()
            if detail["status"] in {"completed", "failed"}:
                break
        assert detail is not None
        assert detail["status"] == "completed", detail.get("error_message")
        assert detail["intelligence"] is not None
        assert len(detail["tts_artifacts"]) >= 1

        for fmt in ("json", "markdown", "srt", "vtt", "csv"):
            exp = await client.get(f"/api/v1/meetings/{mtg_id}/export/{fmt}")
            assert exp.status_code == 200

        del_r = await client.delete(f"/api/v1/meetings/{mtg_id}")
        assert del_r.status_code == 200
