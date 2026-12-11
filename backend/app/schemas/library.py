"""Schemas for the unified multi-source Audio Library (AMI, Common Voice FA, Earnings22, LibriSpeech, MINDS-14, Demos, URL)."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class AudioSourceInfo(BaseModel):
    id: str
    name_en: str
    name_fa: str
    description_en: str
    description_fa: str
    language: str
    category: str
    supports_benchmark: bool = True


class LibrarySampleDTO(BaseModel):
    sample_id: str
    source_id: str
    title: str
    language: str
    duration_sec: float
    speaker_count: int
    speakers: list[str] = Field(default_factory=list)
    turn_count: int = 0
    audio_url: str
    has_ground_truth: bool = False
    preview_text: str = ""


class LibraryFetchRequest(BaseModel):
    source_id: Literal[
        "ami_ihm",
        "ami_sdm",
        "common_voice_fa",
        "earnings22",
        "librispeech_clean",
        "minds14_en",
    ]
    count: int = Field(default=1, ge=1, le=5)
    clip_seconds: int = Field(default=45, ge=15, le=180)


class LibraryDemoRequest(BaseModel):
    preset: Literal["fa_product_meeting", "fa_support_call", "en_sprint_planning"] = "fa_product_meeting"


class LibraryImportRequest(BaseModel):
    run_pipeline: bool = True
    whisper_model: Optional[Literal["tiny", "base", "small", "medium", "large-v3-turbo"]] = None
    diarizer: Optional[Literal["sherpa", "pyannote", "acoustic_fallback"]] = None
    llm_provider: Optional[Literal["auto", "extractive", "local_llm", "openai_compatible"]] = None


class LibraryUrlImportRequest(BaseModel):
    url: str = Field(min_length=8)
    title: str = ""
    language: str = "auto"
    auto_run: bool = True
