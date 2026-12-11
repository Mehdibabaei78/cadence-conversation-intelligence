"""Tests for unified multi-source Audio Library and Persian Stage 3 intelligence."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.database import init_db
from app.main import app
from app.schemas.meeting import SegmentDTO, SpeakerStat
from app.services.structured_output import extract_meeting_intelligence


@pytest.mark.asyncio
async def test_library_sources_and_samples_endpoint() -> None:
    await init_db()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        src_res = await client.get("/api/v1/library/sources")
        assert src_res.status_code == 200
        sources = src_res.json()
        ids = {s["id"] for s in sources}
        assert {"ami_ihm", "ami_sdm", "common_voice_fa", "earnings22", "librispeech_clean", "minds14_en"} <= ids

        smp_res = await client.get("/api/v1/library/samples")
        assert smp_res.status_code == 200
        assert isinstance(smp_res.json(), list)


def test_persian_extractive_structured_output() -> None:
    segs = [
        SegmentDTO(
            id="s1",
            segment_index=0,
            start_time=0.0,
            end_time=4.2,
            speaker_id="SPEAKER_00",
            speaker_name="مدیر محصول",
            text="سلام دوستان، امروز باید درباره طراحی رابط کاربری جدید تصمیم بگیریم.",
            confidence=0.95,
        ),
        SegmentDTO(
            id="s2",
            segment_index=1,
            start_time=4.5,
            end_time=9.1,
            speaker_id="SPEAKER_01",
            speaker_name="مهندس نرم‌افزار",
            text="آیا اضافه کردن منابع صوتی فارسی باعث کند شدن صفحه نمی‌شود؟",
            confidence=0.93,
        ),
        SegmentDTO(
            id="s3",
            segment_index=2,
            start_time=9.4,
            end_time=14.0,
            speaker_id="SPEAKER_00",
            speaker_name="مدیر محصول",
            text="خیر، توافق شد نسخه بهینه را تا فردا حتماً آماده کن و تست کامل را ارسال کن.",
            confidence=0.94,
        ),
    ]
    stats = [
        SpeakerStat(
            speaker_id="SPEAKER_00",
            speaker_name="مدیر محصول",
            talk_time_sec=8.8,
            talk_ratio_pct=65.7,
            turn_count=2,
            word_count=24,
            avg_turn_sec=4.4,
            wpm=163.6,
        ),
        SpeakerStat(
            speaker_id="SPEAKER_01",
            speaker_name="مهندس نرم‌افزار",
            talk_time_sec=4.6,
            talk_ratio_pct=34.3,
            turn_count=1,
            word_count=11,
            avg_turn_sec=4.6,
            wpm=143.5,
        ),
    ]
    intel, provider, _, _ = extract_meeting_intelligence(segs, stats, title="جلسه فارسی", provider="extractive")
    assert provider == "extractive"
    assert "جلسه" in intel.executive_summary
    assert len(intel.decisions) >= 1
    assert len(intel.action_items) >= 1
    assert len(intel.open_questions) >= 1
