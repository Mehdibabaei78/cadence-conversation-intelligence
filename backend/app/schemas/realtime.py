"""WebSocket protocol schemas for Stage 4 Real-time Processing."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.schemas.intelligence import ActionItem, TopicChapter
from app.schemas.meeting import SegmentDTO, SpeakerStat


class RealtimeStartConfig(BaseModel):
    type: Literal["start"] = "start"
    mode: Literal["mic", "ami_sim"] = "ami_sim"
    ami_meeting_id: Optional[str] = None
    asr_model: Literal["tiny", "base", "small"] = "base"
    speed: float = Field(default=2.0, ge=0.5, le=8.0)
    title: Optional[str] = None


class PartialTranscriptEvent(BaseModel):
    type: Literal["partial_transcript"] = "partial_transcript"
    text: str
    speaker_id: str
    start: float
    end: float
    rms_level: float = 0.0


class CommittedSegmentEvent(BaseModel):
    type: Literal["committed_segment"] = "committed_segment"
    segment: SegmentDTO


class SpeakerStatsEvent(BaseModel):
    type: Literal["speaker_stats"] = "speaker_stats"
    active_speaker: str
    speakers: list[SpeakerStat] = Field(default_factory=list)


class LiveIntelligenceEvent(BaseModel):
    type: Literal["live_intelligence"] = "live_intelligence"
    summary: str
    topics: list[TopicChapter] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
