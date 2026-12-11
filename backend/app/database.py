"""Async SQLAlchemy database setup and ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}_{uid}" if prefix else uid


class Base(DeclarativeBase):
    pass


class Meeting(Base):
    __tablename__ = "meetings"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("mtg"))
    title: Mapped[str] = mapped_column(String(255))
    source: Mapped[str] = mapped_column(String(32), default="upload")  # upload | ami | realtime
    ami_meeting_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    audio_path: Mapped[str] = mapped_column(String(512))
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    sample_rate: Mapped[int] = mapped_column(Integer, default=16000)
    language: Mapped[str] = mapped_column(String(16), default="en")
    status: Mapped[str] = mapped_column(String(32), default="pending")  # pending | running | completed | failed
    current_stage: Mapped[str] = mapped_column(String(64), default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)
    stage_timings_json: Mapped[str] = mapped_column(Text, default="{}")
    speaker_stats_json: Mapped[str] = mapped_column(Text, default="[]")
    waveform_peaks_json: Mapped[str] = mapped_column(Text, default="[]")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now)

    segments: Mapped[list["TranscriptSegment"]] = relationship(
        back_populates="meeting",
        cascade="all, delete-orphan",
        order_by="TranscriptSegment.segment_index",
    )
    intelligence_records: Mapped[list["MeetingIntelligenceRecord"]] = relationship(
        back_populates="meeting",
        cascade="all, delete-orphan",
        order_by="MeetingIntelligenceRecord.created_at.desc()",
    )
    tts_artifacts: Mapped[list["TtsArtifact"]] = relationship(
        back_populates="meeting",
        cascade="all, delete-orphan",
        order_by="TtsArtifact.created_at.desc()",
    )


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("seg"))
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id", ondelete="CASCADE"), index=True)
    segment_index: Mapped[int] = mapped_column(Integer)
    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    speaker_id: Mapped[str] = mapped_column(String(64), default="SPEAKER_00")
    speaker_name: Mapped[str] = mapped_column(String(128), default="SPEAKER_00")
    text: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    words_json: Mapped[str] = mapped_column(Text, default="[]")

    meeting: Mapped["Meeting"] = relationship(back_populates="segments")


class MeetingIntelligenceRecord(Base):
    __tablename__ = "meeting_intelligence"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("intel"))
    meeting_id: Mapped[str] = mapped_column(ForeignKey("meetings.id", ondelete="CASCADE"), index=True)
    provider: Mapped[str] = mapped_column(String(64))
    model_name: Mapped[str] = mapped_column(String(128))
    payload_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    meeting: Mapped["Meeting"] = relationship(back_populates="intelligence_records")


class TtsArtifact(Base):
    __tablename__ = "tts_artifacts"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("tts"))
    meeting_id: Mapped[Optional[str]] = mapped_column(
        ForeignKey("meetings.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    mode: Mapped[str] = mapped_column(String(32))  # briefing | dialogue | custom
    engine: Mapped[str] = mapped_column(String(32))
    voice: Mapped[str] = mapped_column(String(128))
    text_input: Mapped[str] = mapped_column(Text)
    audio_path: Mapped[str] = mapped_column(String(512))
    duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    meeting: Mapped[Optional["Meeting"]] = relationship(back_populates="tts_artifacts")


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: new_id("bench"))
    ami_meeting_id: Mapped[str] = mapped_column(String(64), index=True)
    subset: Mapped[str] = mapped_column(String(16), default="ihm")
    asr_model: Mapped[str] = mapped_column(String(64))
    diarizer: Mapped[str] = mapped_column(String(64))
    wer: Mapped[float] = mapped_column(Float)
    cer: Mapped[float] = mapped_column(Float)
    der: Mapped[float] = mapped_column(Float)
    missed_speech_rate: Mapped[float] = mapped_column(Float, default=0.0)
    false_alarm_rate: Mapped[float] = mapped_column(Float, default=0.0)
    speaker_confusion_rate: Mapped[float] = mapped_column(Float, default=0.0)
    rtf: Mapped[float] = mapped_column(Float, default=0.0)
    audio_duration_sec: Mapped[float] = mapped_column(Float, default=0.0)
    processing_sec: Mapped[float] = mapped_column(Float, default=0.0)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


engine = create_async_engine(settings.async_database_url, echo=False, future=True)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db() -> None:
    settings.ensure_dirs()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db() -> Any:
    async with AsyncSessionLocal() as session:
        yield session
