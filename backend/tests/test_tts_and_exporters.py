"""Tests for Stage 5 TTS and all 5 Meeting Exporters."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.schemas.intelligence import ActionItem, DecisionItem, MeetingIntelligence, TopicChapter
from app.schemas.meeting import MeetingDetailDTO, SegmentDTO, SpeakerStat
from app.services.exporter import (
    export_action_items_csv,
    export_json,
    export_markdown,
    export_srt,
    export_vtt,
)
from app.services.tts_engine import list_all_voices, synthesize_text


def test_exporters_all_formats() -> None:
    now = datetime.now(timezone.utc)
    segs = [
        SegmentDTO(
            id="s1",
            segment_index=0,
            start_time=0.5,
            end_time=3.5,
            speaker_id="SPEAKER_00",
            speaker_name="Alice",
            text="We decided to ship the new remote casing.",
            confidence=0.95,
        )
    ]
    intel = MeetingIntelligence(
        executive_summary="Team aligned on shipping the remote casing.",
        meeting_type="decision",
        sentiment_overall="positive",
        keywords=["remote", "casing"],
        topics=[TopicChapter(title="Casing Decision", start_time=0.5, end_time=3.5, summary="Aligned on casing.")],
        decisions=[DecisionItem(decision="Ship new remote casing", owner="Alice", timestamp=0.5)],
        action_items=[ActionItem(task="Finalize CAD file", assignee="Bob", priority="high", timestamp=2.0)],
        briefing_script="Executive briefing: the team decided to ship the new remote casing.",
    )
    detail = MeetingDetailDTO(
        id="mtg_test",
        title="Test Export Meeting",
        source="ami",
        ami_meeting_id="EN2002a",
        audio_url="/media/test.wav",
        duration_sec=4.0,
        sample_rate=16000,
        language="en",
        status="completed",
        current_stage="completed",
        progress_pct=100,
        speaker_stats=[
            SpeakerStat(
                speaker_id="SPEAKER_00",
                speaker_name="Alice",
                talk_time_sec=3.0,
                talk_ratio_pct=100.0,
                turn_count=1,
                word_count=8,
                avg_turn_sec=3.0,
                wpm=160.0,
            )
        ],
        segments=segs,
        intelligence=intel,
        created_at=now,
        updated_at=now,
    )

    assert '"mtg_test"' in export_json(detail)
    assert "# Test Export Meeting" in export_markdown(detail)
    assert "00:00:00,500 --> 00:00:03,500" in export_srt(segs)
    assert "<v Alice>We decided to ship the new remote casing." in export_vtt(segs)
    assert "Finalize CAD file" in export_action_items_csv(detail)


@pytest.mark.asyncio
async def test_kokoro_tts_synthesis(tmp_path: Path) -> None:
    voices = list_all_voices()
    assert any(v.engine == "kokoro" for v in voices)
    assert any(v.language == "fa-IR" for v in voices)

    out_wav = tmp_path / "briefing.wav"
    dur, eng, voice = await synthesize_text(
        "Cadence conversation intelligence pipeline test completed.",
        output_path=out_wav,
        engine="kokoro",
        voice="af_heart",
        speed=1.0,
    )
    assert out_wav.exists()
    assert out_wav.stat().st_size > 1000
    assert dur > 0.5
    assert eng in {"kokoro", "edge", "sapi5"}
    assert len(voice) > 0
