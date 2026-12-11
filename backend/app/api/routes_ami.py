"""REST API routes for AMI Meeting Corpus management & WER/DER Benchmarking."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import BenchmarkRun, Meeting, get_db, new_id
from app.schemas.ami import (
    AmiFetchRequest,
    AmiImportRequest,
    AmiSampleDTO,
    BenchmarkRequest,
    BenchmarkResultDTO,
)
from app.schemas.meeting import MeetingDetailDTO, PipelineRunRequest
from app.services.ami_corpus import (
    fetch_ami_samples,
    get_cached_ami_bundle,
    list_cached_ami_samples,
)
from app.services.audio_utils import compute_waveform_peaks, load_audio_float32
from app.services.diarization import diarize_audio
from app.services.evaluation import compute_asr_metrics, compute_der
from app.services.pipeline import run_meeting_pipeline
from app.services.transcription import transcribe_audio
from app.api.routes_meetings import get_meeting_detail

router = APIRouter(prefix="/api/v1/ami", tags=["ami"])


@router.get("/catalog", response_model=list[AmiSampleDTO])
async def get_ami_catalog() -> list[AmiSampleDTO]:
    return await asyncio.to_thread(list_cached_ami_samples)


@router.post("/fetch", response_model=list[AmiSampleDTO])
async def fetch_ami(req: AmiFetchRequest) -> list[AmiSampleDTO]:
    try:
        return await asyncio.to_thread(
            fetch_ami_samples,
            req.count,
            req.subset,
            req.split,
            req.clip_seconds,
            req.meeting_ids,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"AMI fetch failed: {exc}") from exc


@router.post("/import/{ami_meeting_id}", response_model=MeetingDetailDTO)
async def import_ami_meeting(
    ami_meeting_id: str,
    req: AmiImportRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> MeetingDetailDTO:
    try:
        bundle = await asyncio.to_thread(get_cached_ami_bundle, ami_meeting_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    wav_path = Path(bundle["wav_path"])
    audio_np, _ = await asyncio.to_thread(load_audio_float32, wav_path, 16000)
    peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)

    meeting_id = new_id("mtg")
    meeting = Meeting(
        id=meeting_id,
        title=f"AMI Meeting {bundle['ami_meeting_id']} ({bundle['subset'].upper()})",
        source="ami",
        ami_meeting_id=bundle["ami_meeting_id"],
        audio_path=str(wav_path),
        duration_sec=float(bundle["duration_sec"]),
        sample_rate=16000,
        language="en",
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


@router.post("/benchmark", response_model=BenchmarkResultDTO)
async def run_ami_benchmark(
    req: BenchmarkRequest,
    db: AsyncSession = Depends(get_db),
) -> BenchmarkResultDTO:
    try:
        bundle = await asyncio.to_thread(get_cached_ami_bundle, req.ami_meeting_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    wav_path = Path(bundle["wav_path"])
    t0 = time.perf_counter()

    asr_res = await asyncio.to_thread(transcribe_audio, wav_path, req.whisper_model)
    num_spk = req.num_speakers or (len(bundle.get("speakers", [])) or None)
    turns, diar_sec, diar_used = await asyncio.to_thread(
        diarize_audio, wav_path, req.diarizer, num_spk
    )
    total_proc = round(time.perf_counter() - t0, 3)

    asr_metrics = compute_asr_metrics(bundle.get("reference_text", ""), asr_res.text)
    ref_turns = [(float(t["start"]), float(t["end"]), str(t["speaker"])) for t in bundle.get("turns", [])]
    hyp_turns = [(t.start, t.end, t.speaker) for t in turns]
    der_metrics = compute_der(ref_turns, hyp_turns, collar=0.25)

    dur = float(bundle["duration_sec"])
    rtf = round(total_proc / max(dur, 0.01), 4)
    details = {
        "ref_speakers": len(bundle.get("speakers", [])),
        "hyp_speakers": len({t.speaker for t in turns}),
        "asr_sec": asr_res.processing_sec,
        "diarization_sec": diar_sec,
        "hyp_preview": asr_res.text[:300],
        "ref_preview": bundle.get("reference_text", "")[:300],
    }

    rec = BenchmarkRun(
        ami_meeting_id=bundle["ami_meeting_id"],
        subset=bundle["subset"],
        asr_model=req.whisper_model,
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


@router.get("/benchmarks", response_model=list[BenchmarkResultDTO])
async def list_benchmarks(db: AsyncSession = Depends(get_db)) -> list[BenchmarkResultDTO]:
    rows = (
        await db.execute(select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()))
    ).scalars().all()
    return [
        BenchmarkResultDTO(
            id=r.id,
            ami_meeting_id=r.ami_meeting_id,
            subset=r.subset,
            asr_model=r.asr_model,
            diarizer=r.diarizer,
            wer=r.wer,
            cer=r.cer,
            der=r.der,
            missed_speech_rate=r.missed_speech_rate,
            false_alarm_rate=r.false_alarm_rate,
            speaker_confusion_rate=r.speaker_confusion_rate,
            rtf=r.rtf,
            audio_duration_sec=r.audio_duration_sec,
            processing_sec=r.processing_sec,
            details=json.loads(r.details_json or "{}"),
            created_at=r.created_at,
        )
        for r in rows
    ]
