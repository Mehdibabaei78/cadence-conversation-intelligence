"""Schemas for AMI Meeting Corpus management and WER/DER benchmarking."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class AmiGroundTruthTurn(BaseModel):
    start: float
    end: float
    speaker: str
    text: Optional[str] = None


class AmiSampleDTO(BaseModel):
    ami_meeting_id: str
    subset: Literal["ihm", "sdm"]
    split: str
    duration_sec: float
    speaker_count: int
    speakers: list[str] = Field(default_factory=list)
    utterance_count: int = 0
    audio_url: str
    cached: bool = True
    has_reference_transcript: bool = False
    preview_text: str = ""


class AmiFetchRequest(BaseModel):
    count: int = Field(default=3, ge=1, le=10)
    subset: Literal["ihm", "sdm"] = "ihm"
    split: Literal["test", "validation"] = "test"
    clip_seconds: int = Field(default=90, ge=30, le=600)
    meeting_ids: Optional[list[str]] = None


class AmiImportRequest(BaseModel):
    run_pipeline: bool = True
    whisper_model: Optional[Literal["tiny", "base", "small", "medium", "large-v3-turbo"]] = None
    diarizer: Optional[Literal["sherpa", "pyannote", "acoustic_fallback"]] = None
    llm_provider: Optional[Literal["auto", "extractive", "local_llm", "openai_compatible"]] = None


class BenchmarkRequest(BaseModel):
    ami_meeting_id: str
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v3-turbo"] = "base"
    diarizer: Literal["sherpa", "pyannote", "acoustic_fallback"] = "sherpa"
    num_speakers: Optional[int] = Field(default=None, ge=1, le=12)


class BenchmarkResultDTO(BaseModel):
    id: str
    ami_meeting_id: str
    subset: str
    asr_model: str
    diarizer: str
    wer: float
    cer: float
    der: float
    missed_speech_rate: float
    false_alarm_rate: float
    speaker_confusion_rate: float
    rtf: float
    audio_duration_sec: float
    processing_sec: float
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
