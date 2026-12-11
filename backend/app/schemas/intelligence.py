"""Strict Pydantic v2 schemas for Stage 3 Structured Output (Meeting Intelligence)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class TopicChapter(BaseModel):
    title: str = Field(min_length=2, max_length=160)
    start_time: float = Field(ge=0.0)
    end_time: float = Field(ge=0.0)
    summary: str = Field(min_length=5)
    key_points: list[str] = Field(default_factory=list)


class DecisionItem(BaseModel):
    decision: str = Field(min_length=3)
    owner: str = Field(default="Team")
    timestamp: float = Field(default=0.0, ge=0.0)
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)


class ActionItem(BaseModel):
    task: str = Field(min_length=3)
    assignee: str = Field(default="Unassigned")
    priority: Literal["high", "medium", "low"] = "medium"
    due_hint: str = Field(default="Next milestone")
    timestamp: float = Field(default=0.0, ge=0.0)
    evidence_quote: str = Field(default="")


class OpenQuestion(BaseModel):
    question: str = Field(min_length=3)
    raised_by: str = Field(default="SPEAKER_00")
    timestamp: float = Field(default=0.0, ge=0.0)
    status: Literal["open", "resolved_later"] = "open"


class SpeakerInsight(BaseModel):
    speaker_id: str
    inferred_role: str = Field(default="Participant")
    talk_ratio_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    communication_style: str = Field(default="Collaborative")
    key_contributions: list[str] = Field(default_factory=list)


class MeetingIntelligence(BaseModel):
    """Canonical structured output produced by Stage 3."""

    executive_summary: str = Field(min_length=10)
    meeting_type: Literal[
        "design_review",
        "standup",
        "planning",
        "brainstorm",
        "decision",
        "general",
    ] = "general"
    sentiment_overall: Literal["positive", "neutral", "mixed", "tense"] = "neutral"
    keywords: list[str] = Field(default_factory=list)
    topics: list[TopicChapter] = Field(default_factory=list)
    decisions: list[DecisionItem] = Field(default_factory=list)
    action_items: list[ActionItem] = Field(default_factory=list)
    open_questions: list[OpenQuestion] = Field(default_factory=list)
    key_entities: list[str] = Field(default_factory=list)
    speaker_profiles: list[SpeakerInsight] = Field(default_factory=list)
    briefing_script: str = Field(min_length=10)

    @field_validator("executive_summary", "briefing_script")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 10:
            raise ValueError("Summary and briefing_script must contain meaningful text.")
        return cleaned
