"""REST API routes for Meetings, Pipeline execution, Speaker management, and Exports."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import settings
from app.database import Meeting, MeetingIntelligenceRecord, TranscriptSegment, get_db, new_id
from app.schemas.intelligence import MeetingIntelligence
from app.schemas.meeting import (
    MeetingDetailDTO,
    MeetingSummaryDTO,
    PipelineRunRequest,
    RenameSpeakerRequest,
    SegmentDTO,
    SpeakerStat,
    TtsArtifactRef,
    WordTiming,
)
from app.services.audio_utils import (
    compute_waveform_peaks,
    load_audio_float32,
    normalize_to_wav_16k_mono,
    path_to_media_url,
)
from app.services.exporter import (
    export_action_items_csv,
    export_json,
    export_markdown,
    export_srt,
    export_vtt,
)
from app.services.pipeline import run_meeting_pipeline

router = APIRouter(prefix="/api/v1/meetings", tags=["meetings"])


def _audio_url_for_meeting(audio_path: str) -> str:
    p = Path(audio_path).resolve()
    try:
        return path_to_media_url(p, settings.media_dir)
    except ValueError:
        try:
            rel_ami = p.relative_to((settings.ami_dir / "samples").resolve())
            return f"/ami-media/{rel_ami.as_posix()}"
        except ValueError:
            try:
                rel_lib = p.relative_to(settings.library_dir.resolve())
                return f"/library-media/{rel_lib.as_posix()}"
            except ValueError:
                return f"/media/{p.name}"


def _build_meeting_detail(meeting: Meeting) -> MeetingDetailDTO:
    segments_dto: list[SegmentDTO] = []
    for seg in sorted(meeting.segments, key=lambda s: s.segment_index):
        words = [WordTiming.model_validate(w) for w in json.loads(seg.words_json or "[]")]
        segments_dto.append(
            SegmentDTO(
                id=seg.id,
                segment_index=seg.segment_index,
                start_time=seg.start_time,
                end_time=seg.end_time,
                speaker_id=seg.speaker_id,
                speaker_name=seg.speaker_name,
                text=seg.text,
                confidence=seg.confidence,
                words=words,
            )
        )

    intel_dto = None
    intel_meta = None
    if meeting.intelligence_records:
        latest_rec = meeting.intelligence_records[0]
        intel_dto = MeetingIntelligence.model_validate_json(latest_rec.payload_json)
        intel_meta = {
            "provider": latest_rec.provider,
            "model_name": latest_rec.model_name,
            "created_at": latest_rec.created_at.isoformat(),
        }

    tts_refs = [
        TtsArtifactRef(
            id=art.id,
            mode=art.mode,
            engine=art.engine,
            voice=art.voice,
            audio_url=_audio_url_for_meeting(art.audio_path),
            duration_sec=art.duration_sec,
            created_at=art.created_at,
        )
        for art in meeting.tts_artifacts
        if Path(art.audio_path).exists()
    ]

    return MeetingDetailDTO(
        id=meeting.id,
        title=meeting.title,
        source=meeting.source,
        ami_meeting_id=meeting.ami_meeting_id,
        audio_url=_audio_url_for_meeting(meeting.audio_path),
        duration_sec=meeting.duration_sec,
        sample_rate=meeting.sample_rate,
        language=meeting.language,
        status=meeting.status,
        current_stage=meeting.current_stage,
        progress_pct=meeting.progress_pct,
        stage_timings=json.loads(meeting.stage_timings_json or "{}"),
        waveform_peaks=json.loads(meeting.waveform_peaks_json or "[]"),
        speaker_stats=[SpeakerStat.model_validate(s) for s in json.loads(meeting.speaker_stats_json or "[]")],
        segments=segments_dto,
        intelligence=intel_dto,
        intelligence_meta=intel_meta,
        tts_artifacts=tts_refs,
        error_message=meeting.error_message,
        created_at=meeting.created_at,
        updated_at=meeting.updated_at,
    )


@router.get("", response_model=list[MeetingSummaryDTO])
async def list_meetings(db: AsyncSession = Depends(get_db)) -> list[MeetingSummaryDTO]:
    stmt = (
        select(Meeting)
        .options(
            selectinload(Meeting.segments),
            selectinload(Meeting.intelligence_records),
        )
        .order_by(Meeting.created_at.desc())
    )
    rows = (await db.execute(stmt)).scalars().all()
    out: list[MeetingSummaryDTO] = []
    for m in rows:
        stats = json.loads(m.speaker_stats_json or "[]")
        out.append(
            MeetingSummaryDTO(
                id=m.id,
                title=m.title,
                source=m.source,
                ami_meeting_id=m.ami_meeting_id,
                audio_url=_audio_url_for_meeting(m.audio_path),
                duration_sec=m.duration_sec,
                language=m.language,
                status=m.status,
                current_stage=m.current_stage,
                progress_pct=m.progress_pct,
                speaker_count=len(stats),
                segment_count=len(m.segments),
                has_intelligence=len(m.intelligence_records) > 0,
                created_at=m.created_at,
                updated_at=m.updated_at,
            )
        )
    return out


@router.post("/upload", response_model=MeetingDetailDTO)
async def upload_meeting_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(""),
    language: str = Form("auto"),
    auto_run: bool = Form(True),
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    meeting_id = new_id("mtg")
    raw_ext = Path(file.filename or "audio.wav").suffix or ".wav"
    raw_path = settings.media_dir / "uploads" / f"{meeting_id}_raw{raw_ext}"
    norm_path = settings.media_dir / "uploads" / f"{meeting_id}.wav"

    with raw_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        duration = await asyncio.to_thread(normalize_to_wav_16k_mono, raw_path, norm_path)
        audio_np, _ = await asyncio.to_thread(load_audio_float32, norm_path, 16000)
        peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)
    finally:
        raw_path.unlink(missing_ok=True)

    clean_title = title.strip() or Path(file.filename or "Uploaded Meeting").stem
    meeting = Meeting(
        id=meeting_id,
        title=clean_title,
        source="upload",
        audio_path=str(norm_path),
        duration_sec=round(duration, 3),
        sample_rate=16000,
        language=language or "auto",
        status="pending",
        current_stage="queued",
        progress_pct=0,
        waveform_peaks_json=json.dumps(peaks),
    )
    db.add(meeting)
    await db.commit()

    if auto_run:
        background_tasks.add_task(run_meeting_pipeline, meeting_id, PipelineRunRequest())

    return await get_meeting_detail(meeting_id, db)


@router.get("/{meeting_id}", response_model=MeetingDetailDTO)
async def get_meeting_detail(meeting_id: str, db: AsyncSession = Depends(get_db)) -> MeetingDetailDTO:
    stmt = (
        select(Meeting)
        .where(Meeting.id == meeting_id)
        .options(
            selectinload(Meeting.segments),
            selectinload(Meeting.intelligence_records),
            selectinload(Meeting.tts_artifacts),
        )
    )
    meeting = (await db.execute(stmt)).scalar_one_or_none()
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    return _build_meeting_detail(meeting)


@router.delete("/{meeting_id}")
async def delete_meeting(meeting_id: str, db: AsyncSession = Depends(get_db)) -> dict[str, bool]:
    meeting = await db.get(Meeting, meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    p = Path(meeting.audio_path).resolve()
    if p.is_relative_to(settings.media_dir.resolve()):
        p.unlink(missing_ok=True)
    await db.delete(meeting)
    await db.commit()
    return {"deleted": True}


@router.post("/{meeting_id}/run", response_model=MeetingDetailDTO)
async def trigger_pipeline(
    meeting_id: str,
    req: PipelineRunRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    meeting = await db.get(Meeting, meeting_id)
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")
    meeting.status = "pending"
    meeting.current_stage = "queued"
    meeting.progress_pct = 5
    meeting.error_message = None
    await db.commit()

    background_tasks.add_task(run_meeting_pipeline, meeting_id, req)
    return await get_meeting_detail(meeting_id, db)


@router.patch("/{meeting_id}/speakers", response_model=MeetingDetailDTO)
async def rename_speaker(
    meeting_id: str,
    req: RenameSpeakerRequest,
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    stmt = select(Meeting).where(Meeting.id == meeting_id).options(selectinload(Meeting.segments))
    meeting = (await db.execute(stmt)).scalar_one_or_none()
    if meeting is None:
        raise HTTPException(status_code=404, detail="Meeting not found")

    for seg in meeting.segments:
        if seg.speaker_id == req.speaker_id:
            seg.speaker_name = req.new_name

    stats = json.loads(meeting.speaker_stats_json or "[]")
    for st in stats:
        if st.get("speaker_id") == req.speaker_id:
            st["speaker_name"] = req.new_name
    meeting.speaker_stats_json = json.dumps(stats)
    await db.commit()
    return await get_meeting_detail(meeting_id, db)


@router.get("/{meeting_id}/export/{fmt}")
async def export_meeting(
    meeting_id: str,
    fmt: Literal["json", "markdown", "srt", "vtt", "csv"],
    db: AsyncSession = Depends(get_db),
) -> Response:
    detail = await get_meeting_detail(meeting_id, db)
    safe_name = detail.ami_meeting_id or detail.id
    if fmt == "json":
        return Response(
            content=export_json(detail),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.json"'},
        )
    if fmt == "markdown":
        return PlainTextResponse(
            content=export_markdown(detail),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.md"'},
        )
    if fmt == "srt":
        return PlainTextResponse(
            content=export_srt(detail.segments),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.srt"'},
        )
    if fmt == "vtt":
        return PlainTextResponse(
            content=export_vtt(detail.segments),
            media_type="text/vtt; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{safe_name}.vtt"'},
        )
    return PlainTextResponse(
        content=export_action_items_csv(detail),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_actions.csv"'},
    )
