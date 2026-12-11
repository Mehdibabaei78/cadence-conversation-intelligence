"""Schemas for Stage 5 Text-to-Speech Studio."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class VoiceInfo(BaseModel):
    id: str
    name: str
    engine: Literal["kokoro", "edge"]
    language: str
    gender: str
    description: str


class TtsBriefingRequest(BaseModel):
    engine: Optional[Literal["kokoro", "edge"]] = None
    voice: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    custom_script: Optional[str] = None


class TtsDialogueRequest(BaseModel):
    engine: Optional[Literal["kokoro", "edge"]] = None
    speaker_voice_map: dict[str, str] = Field(default_factory=dict)
    max_turns: int = Field(default=16, ge=1, le=60)
    speed: float = Field(default=1.0, ge=0.6, le=1.6)


class TtsCustomRequest(BaseModel):
    text: str = Field(min_length=2, max_length=5000)
    engine: Optional[Literal["kokoro", "edge"]] = None
    voice: Optional[str] = None
    speed: float = Field(default=1.0, ge=0.6, le=1.6)
    meeting_id: Optional[str] = None


class TtsArtifactDTO(BaseModel):
    id: str
    meeting_id: Optional[str] = None
    mode: str
    engine: str
    voice: str
    text_input: str
    audio_url: str
    duration_sec: float
    created_at: datetime
