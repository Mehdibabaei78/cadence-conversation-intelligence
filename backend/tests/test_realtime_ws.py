"""Tests for Stage 4 Real-time streaming engine and WebSocket protocol."""

from __future__ import annotations

import numpy as np
import pytest
from starlette.testclient import TestClient

from app.main import app
from app.services.realtime_engine import OnlineSpeakerTracker, RealtimeMeetingSession


@pytest.mark.asyncio
async def test_realtime_session_and_speaker_tracker() -> None:
    tracker = OnlineSpeakerTracker()
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone_a = 0.25 * np.sin(2 * np.pi * 180 * t)
    spk1 = tracker.identify(tone_a, sr)
    spk2 = tracker.identify(tone_a, sr)
    assert spk1 == "SPEAKER_00"
    assert spk2 == "SPEAKER_00"

    session = RealtimeMeetingSession(asr_model="base", title="RT Unit Test")
    pcm_silence = (np.zeros(int(sr * 0.5), dtype=np.int16)).tobytes()
    events = await session.process_pcm16_chunk(pcm_silence)
    assert isinstance(events, list)
    fin = await session.finalize()
    assert isinstance(fin, list)


def test_websocket_mic_session_lifecycle() -> None:
    with TestClient(app) as client:
        with client.websocket_connect("/ws/realtime") as ws:
            ws.send_json({"type": "start", "mode": "mic", "asr_model": "base", "title": "WS Test"})
            started = ws.receive_json()
            assert started["type"] == "session_started"
            assert started["mode"] == "mic"

            # Send 0.5s of quiet PCM16 audio and stop
            pcm = np.zeros(8000, dtype=np.int16).tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"type": "stop"})

            saved = ws.receive_json()
            while saved["type"] != "session_saved":
                saved = ws.receive_json()
            mtg_id = saved["meeting_id"]
            assert mtg_id.startswith("mtg_")

        # Clean up created meeting
        client.delete(f"/api/v1/meetings/{mtg_id}")
