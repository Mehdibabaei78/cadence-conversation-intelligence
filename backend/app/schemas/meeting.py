"""Pydantic schemas for Meetings, Transcripts, Diarization, and Pipeline execution."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.intelligence import MeetingIntelligence


class WordTiming(BaseModel):
    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: float = Field(default=1.0, ge=0.0, le=1.0)


class SegmentDTO(BaseModel):
    id: str
    segment_index: int
    start_time: float
    end_time: float
    speaker_id: str
    speaker_name: str
    text: str
    confidence: float = 1.0
    words: list[WordTiming] = Field(default_factory=list)


class SpeakerStat(BaseModel):
    speaker_id: str
    speaker_name: str
    talk_time_sec: float
    talk_ratio_pct: float
    turn_count: int
    word_count: int
    avg_turn_sec: float
    wpm: float
    overlap_count: int = 0


class MeetingSummaryDTO(BaseModel):
    id: str
    title: str
    source: str
    ami_meeting_id: Optional[str] = None
    audio_url: str
    duration_sec: float
    language: str
    status: str
    current_stage: str
    progress_pct: int
    speaker_count: int = 0
    segment_count: int = 0
    has_intelligence: bool = False
    created_at: datetime
    updated_at: datetime


class TtsArtifactRef(BaseModel):
    id: str
    mode: str
    engine: str
    voice: str
    audio_url: str
    duration_sec: float
    created_at: datetime


class MeetingDetailDTO(BaseModel):
    id: str
    title: str
    source: str
    ami_meeting_id: Optional[str] = None
    audio_url: str
    duration_sec: float
    sample_rate: int
    language: str
    status: str
    current_stage: str
    progress_pct: int
    stage_timings: dict[str, float] = Field(default_factory=dict)
    waveform_peaks: list[float] = Field(default_factory=list)
    speaker_stats: list[SpeakerStat] = Field(default_factory=list)
    segments: list[SegmentDTO] = Field(default_factory=list)
    intelligence: Optional[MeetingIntelligence] = None
    intelligence_meta: Optional[dict[str, str]] = None
    tts_artifacts: list[TtsArtifactRef] = Field(default_factory=list)
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class PipelineRunRequest(BaseModel):
    whisper_model: Optional[Literal["tiny", "base", "small", "medium", "large-v3-turbo"]] = None
    diarizer: Optional[Literal["sherpa", "pyannote", "acoustic_fallback"]] = None
    llm_provider: Optional[Literal["auto", "extractive", "local_llm", "openai_compatible"]] = None
    num_speakers: Optional[int] = Field(default=None, ge=1, le=12)
    generate_tts_briefing: bool = False
    tts_engine: Optional[Literal["kokoro", "edge"]] = None
    tts_voice: Optional[str] = None


class RenameSpeakerRequest(BaseModel):
    speaker_id: str
    new_name: str = Field(min_length=1, max_length=80)
