"""REST API routes for the unified multi-source Audio Library & Benchmarks."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes_meetings import get_meeting_detail
from app.config import settings
from app.database import BenchmarkRun, Meeting, get_db, new_id
from app.schemas.ami import BenchmarkResultDTO
from app.schemas.library import (
    AudioSourceInfo,
    LibraryDemoRequest,
    LibraryFetchRequest,
    LibraryImportRequest,
    LibrarySampleDTO,
    LibraryUrlImportRequest,
)
from app.schemas.meeting import MeetingDetailDTO, PipelineRunRequest
from app.services.audio_library import (
    download_audio_url_to_wav,
    fetch_source_samples,
    generate_builtin_demo,
    get_library_bundle,
    list_all_library_samples,
    list_audio_sources,
)
from app.services.audio_utils import compute_waveform_peaks, load_audio_float32
from app.services.diarization import diarize_audio
from app.services.evaluation import compute_asr_metrics, compute_der
from app.services.pipeline import run_meeting_pipeline
from app.services.transcription import transcribe_audio

router = APIRouter(prefix="/api/v1/library", tags=["library"])


@router.get("/sources", response_model=list[AudioSourceInfo])
async def get_sources() -> list[AudioSourceInfo]:
    return list_audio_sources()


@router.get("/samples", response_model=list[LibrarySampleDTO])
async def get_samples() -> list[LibrarySampleDTO]:
    return await asyncio.to_thread(list_all_library_samples)


@router.post("/fetch", response_model=list[LibrarySampleDTO])
async def fetch_from_source(req: LibraryFetchRequest) -> list[LibrarySampleDTO]:
    try:
        return await asyncio.to_thread(fetch_source_samples, req.source_id, req.count, req.clip_seconds)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed fetching from {req.source_id}: {exc}") from exc


@router.post("/generate-demo", response_model=LibrarySampleDTO)
async def create_demo_sample(req: LibraryDemoRequest) -> LibrarySampleDTO:
    try:
        return await generate_builtin_demo(req.preset)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Demo generation failed: {exc}") from exc


@router.post("/import/{sample_id}", response_model=MeetingDetailDTO)
async def import_library_sample(
    sample_id: str,
    req: LibraryImportRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    try:
        bundle = await asyncio.to_thread(get_library_bundle, sample_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    wav_path = Path(bundle["wav_path"])
    audio_np, _ = await asyncio.to_thread(load_audio_float32, wav_path, 16000)
    peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)

    meeting_id = new_id("mtg")
    source_label = "ami" if str(bundle.get("source_id", "")).startswith("ami") else str(bundle.get("source_id", "library"))
    meeting = Meeting(
        id=meeting_id,
        title=bundle.get("title", sample_id),
        source=source_label,
        ami_meeting_id=bundle.get("ami_meeting_id") or sample_id,
        audio_path=str(wav_path),
        duration_sec=float(bundle.get("duration_sec", len(audio_np) / 16000.0)),
        sample_rate=16000,
        language=bundle.get("language", "auto"),
        status="pending",
        current_stage="queued",
        progress_pct=0,
        waveform_peaks_json=json.dumps(peaks),
    )
    db.add(meeting)
    await db.commit()

    if req.run_pipeline:
        pipe_req = PipelineRunRequest(
            whisper_model=req.whisper_model,
            diarizer=req.diarizer,
            llm_provider=req.llm_provider,
            num_speakers=len(bundle.get("speakers", [])) or None,
        )
        background_tasks.add_task(run_meeting_pipeline, meeting_id, pipe_req)

    return await get_meeting_detail(meeting_id, db)


@router.post("/import-url", response_model=MeetingDetailDTO)
async def import_from_url(
    req: LibraryUrlImportRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    meeting_id = new_id("mtg")
    norm_path = settings.media_dir / "uploads" / f"{meeting_id}_url.wav"
    try:
        duration = await download_audio_url_to_wav(req.url, norm_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"URL audio import failed: {exc}") from exc

    audio_np, _ = await asyncio.to_thread(load_audio_float32, norm_path, 16000)
    peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)
    clean_title = req.title.strip() or Path(req.url.split("?")[0]).stem or "Imported Audio URL"

    meeting = Meeting(
        id=meeting_id,
        title=clean_title,
        source="url",
        audio_path=str(norm_path),
        duration_sec=round(duration, 3),
        sample_rate=16000,
        language=req.language or "auto",
        status="pending",
        current_stage="queued",
        progress_pct=0,
        waveform_peaks_json=json.dumps(peaks),
    )
    db.add(meeting)
    await db.commit()

    if req.auto_run:
        background_tasks.add_task(run_meeting_pipeline, meeting_id, PipelineRunRequest())

    return await get_meeting_detail(meeting_id, db)


@router.post("/benchmark/{sample_id}", response_model=BenchmarkResultDTO)
async def benchmark_library_sample(
    sample_id: str,
    whisper_model: str = "base",
    diarizer: str = "sherpa",
    db: AsyncSession = Depends(get_db),
) -> BenchmarkResultDTO:
    try:
        bundle = await asyncio.to_thread(get_library_bundle, sample_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    wav_path = Path(bundle["wav_path"])
    lang_hint = bundle.get("language") if bundle.get("language") not in {None, "", "auto"} else None
    t0 = time.perf_counter()
    asr_res = await asyncio.to_thread(transcribe_audio, wav_path, whisper_model, lang_hint)
    num_spk = len(bundle.get("speakers", [])) or None
    turns, diar_sec, diar_used = await asyncio.to_thread(diarize_audio, wav_path, diarizer, num_spk)
    total_proc = round(time.perf_counter() - t0, 3)

    asr_metrics = compute_asr_metrics(bundle.get("reference_text", ""), asr_res.text)
    ref_turns = [(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in bundle.get("turns", [])]
    hyp_turns = [(t.start, t.end, t.speaker) for t in turns]
    der_metrics = compute_der(ref_turns, hyp_turns, collar=0.25)

    dur = float(bundle.get("duration_sec", 0.0))
    rtf = round(total_proc / max(dur, 0.01), 4)
    details = {
        "source_id": bundle.get("source_id", "library"),
        "ref_speakers": len(bundle.get("speakers", [])),
        "hyp_speakers": len({t.speaker for t in turns}),
        "asr_sec": asr_res.processing_sec,
        "diarization_sec": diar_sec,
    }

    rec = BenchmarkRun(
        ami_meeting_id=bundle.get("ami_meeting_id") or sample_id,
        subset=bundle.get("source_id", "library"),
        asr_model=whisper_model,
        diarizer=diar_used,
        wer=asr_metrics["wer"],
        cer=asr_metrics["cer"],
        der=der_metrics["der"],
        missed_speech_rate=der_metrics["missed_speech_rate"],
        false_alarm_rate=der_metrics["false_alarm_rate"],
        speaker_confusion_rate=der_metrics["speaker_confusion_rate"],
        rtf=rtf,
        audio_duration_sec=dur,
        processing_sec=total_proc,
        details_json=json.dumps(details),
    )
    db.add(rec)
    await db.commit()
    await db.refresh(rec)

    return BenchmarkResultDTO(
        id=rec.id,
        ami_meeting_id=rec.ami_meeting_id,
        subset=rec.subset,
        asr_model=rec.asr_model,
        diarizer=rec.diarizer,
        wer=rec.wer,
        cer=rec.cer,
        der=rec.der,
        missed_speech_rate=rec.missed_speech_rate,
        false_alarm_rate=rec.false_alarm_rate,
        speaker_confusion_rate=rec.speaker_confusion_rate,
        rtf=rec.rtf,
        audio_duration_sec=rec.audio_duration_sec,
        processing_sec=rec.processing_sec,
        details=details,
        created_at=rec.created_at,
    )
