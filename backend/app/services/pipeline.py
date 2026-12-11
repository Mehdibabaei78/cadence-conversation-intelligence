"""End-to-end 5-Stage Pipeline Orchestrator with database persistence."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Optional

from sqlalchemy import delete, select

from app.config import settings
from app.database import (
    AsyncSessionLocal,
    Meeting,
    MeetingIntelligenceRecord,
    TranscriptSegment,
    TtsArtifact,
)
from app.schemas.meeting import PipelineRunRequest
from app.services.audio_utils import compute_waveform_peaks, load_audio_float32
from app.services.diarization import align_transcript_with_diarization, diarize_audio
from app.services.structured_output import extract_meeting_intelligence
from app.services.transcription import transcribe_audio
from app.services.tts_engine import synthesize_briefing


async def run_meeting_pipeline(meeting_id: str, options: Optional[PipelineRunRequest] = None) -> None:
    """Execute Stages 1 -> 2 -> 3 -> (optional 5) on a Meeting and persist results."""
    opts = options or PipelineRunRequest()
    prefs = settings.load_runtime_preferences()

    whisper_model = opts.whisper_model or prefs.whisper_model
    diarizer_engine = opts.diarizer or prefs.diarizer
    llm_provider = opts.llm_provider or prefs.llm_provider
    tts_engine = opts.tts_engine or prefs.tts_engine
    tts_voice = opts.tts_voice or prefs.tts_voice

    async with AsyncSessionLocal() as db:
        meeting = await db.get(Meeting, meeting_id)
        if meeting is None:
            return
        wav_path = Path(meeting.audio_path)
        title = meeting.title
        lang_hint = meeting.language if meeting.language and meeting.language != "auto" else None
        meeting.status = "running"
        meeting.current_stage = "stage_1_transcription"
        meeting.progress_pct = 10
        meeting.error_message = None
        await db.commit()

    timings: dict[str, float] = {}
    try:
        # Ensure waveform peaks exist
        audio_np, _ = await asyncio.to_thread(load_audio_float32, wav_path, 16000)
        peaks = await asyncio.to_thread(compute_waveform_peaks, audio_np, 240)

        # Stage 1: Transcription
        asr_res = await asyncio.to_thread(transcribe_audio, wav_path, whisper_model, lang_hint)
        timings["transcription_sec"] = asr_res.processing_sec

        async with AsyncSessionLocal() as db:
            m = await db.get(Meeting, meeting_id)
            if m:
                m.duration_sec = asr_res.duration_sec or round(len(audio_np) / 16000.0, 3)
                m.language = asr_res.language
                m.waveform_peaks_json = json.dumps(peaks)
                m.current_stage = "stage_2_diarization"
                m.progress_pct = 40
                m.stage_timings_json = json.dumps(timings)
                await db.commit()

        # Stage 2: Speaker Diarization + Word-Speaker Alignment
        turns, diar_sec, diar_used = await asyncio.to_thread(
            diarize_audio,
            wav_path,
            diarizer_engine,
            opts.num_speakers,
            prefs.hf_token,
        )
        timings["diarization_sec"] = diar_sec

        segments, speaker_stats = await asyncio.to_thread(
            align_transcript_with_diarization,
            asr_res,
            turns,
        )

        async with AsyncSessionLocal() as db:
            await db.execute(delete(TranscriptSegment).where(TranscriptSegment.meeting_id == meeting_id))
            for seg in segments:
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
                        words_json=json.dumps([w.model_dump() for w in seg.words]),
                    )
                )
            m = await db.get(Meeting, meeting_id)
            if m:
                m.speaker_stats_json = json.dumps([s.model_dump() for s in speaker_stats])
                m.current_stage = "stage_3_structured_output"
                m.progress_pct = 72
                m.stage_timings_json = json.dumps(timings)
                await db.commit()

        # Stage 3: Structured Output
        intel, provider_used, model_used, intel_sec = await asyncio.to_thread(
            extract_meeting_intelligence,
            segments,
            speaker_stats,
            title,
            llm_provider,
        )
        timings["structured_output_sec"] = intel_sec

        async with AsyncSessionLocal() as db:
            await db.execute(
                delete(MeetingIntelligenceRecord).where(MeetingIntelligenceRecord.meeting_id == meeting_id)
            )
            db.add(
                MeetingIntelligenceRecord(
                    meeting_id=meeting_id,
                    provider=provider_used,
                    model_name=model_used,
                    payload_json=intel.model_dump_json(),
                )
            )
            m = await db.get(Meeting, meeting_id)
            if m:
                m.current_stage = "stage_5_tts" if opts.generate_tts_briefing else "completed"
                m.progress_pct = 90 if opts.generate_tts_briefing else 100
                m.stage_timings_json = json.dumps(timings)
                if not opts.generate_tts_briefing:
                    m.status = "completed"
                await db.commit()

        # Optional Stage 5: Executive Audio Briefing
        if opts.generate_tts_briefing:
            t_tts0 = time.perf_counter()
            out_wav = settings.media_dir / "tts" / f"{meeting_id}_briefing_{int(time.time())}.wav"
            dur, used_eng, used_voice, script = await synthesize_briefing(
                intel,
                output_path=out_wav,
                engine=tts_engine,
                voice=tts_voice,
            )
            timings["tts_sec"] = round(time.perf_counter() - t_tts0, 3)

            async with AsyncSessionLocal() as db:
                db.add(
                    TtsArtifact(
                        meeting_id=meeting_id,
                        mode="briefing",
                        engine=used_eng,
                        voice=used_voice,
                        text_input=script,
                        audio_path=str(out_wav),
                        duration_sec=dur,
                    )
                )
                m = await db.get(Meeting, meeting_id)
                if m:
                    m.status = "completed"
                    m.current_stage = "completed"
                    m.progress_pct = 100
                    m.stage_timings_json = json.dumps(timings)
                    await db.commit()

    except Exception as exc:
        async with AsyncSessionLocal() as db:
            m = await db.get(Meeting, meeting_id)
            if m:
                m.status = "failed"
                m.current_stage = "failed"
                m.error_message = str(exc)
                await db.commit()
