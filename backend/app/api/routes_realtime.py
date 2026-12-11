"""WebSocket route for Stage 4 Real-time Conversation Intelligence."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.config import settings
from app.database import (
    AsyncSessionLocal,
    Meeting,
    MeetingIntelligenceRecord,
    TranscriptSegment,
    new_id,
)
from app.schemas.realtime import RealtimeStartConfig
from app.services.ami_corpus import get_cached_ami_bundle
from app.services.audio_library import get_library_bundle
from app.services.audio_utils import compute_waveform_peaks, load_audio_float32
from app.services.diarization import compute_speaker_stats
from app.services.realtime_engine import RealtimeMeetingSession, iter_wav_pcm_chunks
from app.services.structured_output import _extractive_intelligence

router = APIRouter(tags=["realtime"])


async def _persist_realtime_session(
    session: RealtimeMeetingSession,
    ami_meeting_id: Optional[str],
) -> str:
    meeting_id = new_id("mtg")
    wav_path = settings.media_dir / "uploads" / f"{meeting_id}_realtime.wav"
    duration = await asyncio.to_thread(session.save_audio, wav_path)
    audio_np, _ = await asyncio.to_thread(load_audio_float32, wav_path, 16000)
    peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)
    stats = compute_speaker_stats(session.committed_segments)
    intel = _extractive_intelligence(session.committed_segments, stats, session.title)

    async with AsyncSessionLocal() as db:
        meeting = Meeting(
            id=meeting_id,
            title=session.title,
            source="realtime",
            ami_meeting_id=ami_meeting_id,
            audio_path=str(wav_path),
            duration_sec=round(duration, 3),
            sample_rate=16000,
            language="en",
            status="completed",
            current_stage="completed",
            progress_pct=100,
            speaker_stats_json=json.dumps([s.model_dump() for s in stats]),
            waveform_peaks_json=json.dumps(peaks),
        )
        db.add(meeting)
        for seg in session.committed_segments:
            db.add(
                TranscriptSegment(
                    meeting_id=meeting_id,
                    segment_index=seg.segment_index,
                    start_time=seg.start_time,
                    end_time=seg.end_time,
                    speaker_id=seg.speaker_id,
                    speaker_name=seg.speaker_name,
                    text=seg.text,
                    confidence=seg.confidence,
                    words_json="[]",
                )
            )
        db.add(
            MeetingIntelligenceRecord(
                meeting_id=meeting_id,
                provider="extractive_realtime",
                model_name="cadence-rt-v1",
                payload_json=intel.model_dump_json(),
            )
        )
        await db.commit()
    return meeting_id


@router.websocket("/ws/realtime")
async def realtime_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    session: Optional[RealtimeMeetingSession] = None
    sim_task: Optional[asyncio.Task[None]] = None
    ami_id: Optional[str] = None
    stop_requested = asyncio.Event()

    async def _send_events(events: list[dict]) -> None:
        for ev in events:
            await websocket.send_json(ev)

    async def _run_ami_sim(cfg: RealtimeStartConfig, sess: RealtimeMeetingSession) -> None:
        nonlocal ami_id
        sample_key = cfg.ami_meeting_id or ""
        try:
            bundle = await asyncio.to_thread(get_library_bundle, sample_key)
        except FileNotFoundError:
            bundle = await asyncio.to_thread(get_cached_ami_bundle, sample_key)
        ami_id = bundle.get("ami_meeting_id") or bundle.get("sample_id") or sample_key
        wav_path = Path(bundle["wav_path"])
        await websocket.send_json(
            {
                "type": "session_started",
                "mode": "ami_sim",
                "ami_meeting_id": ami_id,
                "duration_sec": bundle["duration_sec"],
            }
        )
        async for pcm in iter_wav_pcm_chunks(wav_path, chunk_ms=250, speed=cfg.speed):
            if stop_requested.is_set():
                break
            events = await sess.process_pcm16_chunk(pcm)
            await _send_events(events)

        fin_events = await sess.finalize()
        await _send_events(fin_events)
        saved_id = await _persist_realtime_session(sess, ami_id)
        await websocket.send_json({"type": "session_saved", "meeting_id": saved_id})

    try:
        while True:
            msg = await websocket.receive()
            if msg["type"] == "websocket.disconnect":
                break

            if "text" in msg and msg["text"] is not None:
                payload = json.loads(msg["text"])
                mtype = payload.get("type")

                if mtype == "start":
                    cfg = RealtimeStartConfig.model_validate(payload)
                    stop_requested.clear()
                    title = cfg.title or (
                        f"Live AMI Stream ({cfg.ami_meeting_id})"
                        if cfg.mode == "ami_sim"
                        else "Live Microphone Session"
                    )
                    session = RealtimeMeetingSession(asr_model=cfg.asr_model, title=title)

                    if cfg.mode == "ami_sim":
                        if not cfg.ami_meeting_id:
                            await websocket.send_json(
                                {"type": "error", "message": "ami_meeting_id is required for ami_sim mode."}
                            )
                            continue
                        sim_task = asyncio.create_task(_run_ami_sim(cfg, session))
                    else:
                        await websocket.send_json({"type": "session_started", "mode": "mic"})

                elif mtype == "stop":
                    stop_requested.set()
                    if sim_task is not None and not sim_task.done():
                        await sim_task
                    elif session is not None:
                        fin_events = await session.finalize()
                        await _send_events(fin_events)
                        saved_id = await _persist_realtime_session(session, ami_id)
                        await websocket.send_json({"type": "session_saved", "meeting_id": saved_id})
                    session = None

            elif "bytes" in msg and msg["bytes"] is not None and session is not None:
                events = await session.process_pcm16_chunk(msg["bytes"])
                await _send_events(events)

    except WebSocketDisconnect:
        stop_requested.set()
    except Exception as exc:
        try:
            await websocket.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        stop_requested.set()
        if sim_task is not None and not sim_task.done():
            sim_task.cancel()
