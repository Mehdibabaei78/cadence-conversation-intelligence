"""REST API routes for Stage 5 Text-to-Speech Studio."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import settings
from app.database import Meeting, TtsArtifact, get_db, new_id
from app.schemas.intelligence import MeetingIntelligence
from app.schemas.meeting import SegmentDTO
from app.schemas.tts import (
    TtsArtifactDTO,
    TtsBriefingRequest,
    TtsCustomRequest,
    TtsDialogueRequest,
    VoiceInfo,
)
from app.services.audio_utils import path_to_media_url
from app.services.tts_engine import (
    list_all_voices,
    synthesize_briefing,
    synthesize_dialogue_replay,
    synthesize_text,
)

router = APIRouter(prefix="/api/v1/tts", tags=["tts"])


def _to_dto(art: TtsArtifact) -> TtsArtifactDTO:
    return TtsArtifactDTO(
        id=art.id,
        meeting_id=art.meeting_id,
        mode=art.mode,
        engine=art.engine,
        voice=art.voice,
        text_input=art.text_input,
        audio_url=path_to_media_url(Path(art.audio_path), settings.media_dir),
        duration_sec=art.duration_sec,
        created_at=art.created_at,
    )


@router.get("/voices", response_model=list[VoiceInfo])
async def get_voices() -> list[VoiceInfo]:
    return list_all_voices()


@router.post("/briefing/{meeting_id}", response_model=TtsArtifactDTO)
async def create_meeting_briefing_tts(
    meeting_id: str,
    req: TtsBriefingRequest,
    db: AsyncSession = Depends(get_db),
) -> TtsArtifactDTO:
    stmt = (
        select(Meeting)
        .where(Meeting.id == meeting_id)
        .options(selectinload(Meeting.intelligence_records))
    )
    meeting = (await db.execute(stmt)).scalar_one_or_none()
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    if not meeting.intelligence_records and not req.custom_script:
        raise HTTPException(status_code=400, detail="Run Stage 3 Structured Output first or provide custom_script.")

    intel = (
        MeetingIntelligence.model_validate_json(meeting.intelligence_records[0].payload_json)
        if meeting.intelligence_records
        else MeetingIntelligence(
            executive_summary=req.custom_script or meeting.title,
            briefing_script=req.custom_script or meeting.title,
        )
    )
    prefs = settings.load_runtime_preferences()
    art_id = new_id("tts")
    out_wav = settings.media_dir / "tts" / f"{art_id}_briefing.wav"

    dur, eng, voice, script = await synthesize_briefing(
        intel,
        output_path=out_wav,
        engine=req.engine or prefs.tts_engine,
        voice=req.voice or prefs.tts_voice,
        speed=req.speed,
        custom_script=req.custom_script,
    )
    art = TtsArtifact(
        id=art_id,
        meeting_id=meeting_id,
        mode="briefing",
        engine=eng,
        voice=voice,
        text_input=script,
        audio_path=str(out_wav),
        duration_sec=dur,
    )
    db.add(art)
    await db.commit()
    await db.refresh(art)
    return _to_dto(art)


@router.post("/dialogue/{meeting_id}", response_model=TtsArtifactDTO)
async def create_dialogue_replay_tts(
    meeting_id: str,
    req: TtsDialogueRequest,
    db: AsyncSession = Depends(get_db),
) -> TtsArtifactDTO:
    stmt = select(Meeting).where(Meeting.id == meeting_id).options(selectinload(Meeting.segments))
    meeting = (await db.execute(stmt)).scalar_one_or_none()
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    if not meeting.segments:
        raise HTTPException(status_code=400, detail="Meeting has no transcript segments yet.")

    segments = [
        SegmentDTO(
            id=s.id,
            segment_index=s.segment_index,
            start_time=s.start_time,
            end_time=s.end_time,
            speaker_id=s.speaker_id,
            speaker_name=s.speaker_name,
            text=s.text,
            confidence=s.confidence,
        )
        for s in sorted(meeting.segments, key=lambda x: x.segment_index)
    ]
    prefs = settings.load_runtime_preferences()
    art_id = new_id("tts")
    out_wav = settings.media_dir / "tts" / f"{art_id}_dialogue.wav"

    dur, eng, voice_summary, script_preview = await synthesize_dialogue_replay(
        segments,
        output_path=out_wav,
        engine=req.engine or prefs.tts_engine,
        speaker_voice_map=req.speaker_voice_map,
        max_turns=req.max_turns,
        speed=req.speed,
    )
    art = TtsArtifact(
        id=art_id,
        meeting_id=meeting_id,
        mode="dialogue",
        engine=eng,
        voice=voice_summary,
        text_input=script_preview,
        audio_path=str(out_wav),
        duration_sec=dur,
    )
    db.add(art)
    await db.commit()
    await db.refresh(art)
    return _to_dto(art)


@router.post("/synthesize", response_model=TtsArtifactDTO)
async def synthesize_custom_tts(
    req: TtsCustomRequest,
    db: AsyncSession = Depends(get_db),
) -> TtsArtifactDTO:
    prefs = settings.load_runtime_preferences()
    art_id = new_id("tts")
    out_wav = settings.media_dir / "tts" / f"{art_id}_custom_{int(time.time())}.wav"

    dur, eng, voice = await synthesize_text(
        req.text,
        output_path=out_wav,
        engine=req.engine or prefs.tts_engine,
        voice=req.voice or prefs.tts_voice,
        speed=req.speed,
    )
    art = TtsArtifact(
        id=art_id,
        meeting_id=req.meeting_id,
        mode="custom",
        engine=eng,
        voice=voice,
        text_input=req.text,
        audio_path=str(out_wav),
        duration_sec=dur,
    )
    db.add(art)
    await db.commit()
    await db.refresh(art)
    return _to_dto(art)


@router.get("/artifacts", response_model=list[TtsArtifactDTO])
async def list_tts_artifacts(db: AsyncSession = Depends(get_db)) -> list[TtsArtifactDTO]:
    rows = (await db.execute(select(TtsArtifact).order_by(TtsArtifact.created_at.desc()))).scalars().all()
    return [_to_dto(r) for r in rows if Path(r.audio_path).exists()]


@router.delete("/artifacts/{artifact_id}")
async def delete_tts_artifact(artifact_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, bool]:
    art = await db.get(TtsArtifact, artifact_id)
    if art is None:
        raise HTTPException(status_code=404, detail="TTS artifact not found")
    Path(art.audio_path).unlink(missing_ok=True)
    await db.delete(art)
    await db.commit()
    return {"deleted": True}
