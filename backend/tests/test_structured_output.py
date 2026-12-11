"""Tests for Stage 3 Structured Output Pydantic schema validation & extraction."""

from __future__ import annotations

from app.schemas.intelligence import MeetingIntelligence
from app.schemas.meeting import SegmentDTO, SpeakerStat
from app.services.structured_output import extract_meeting_intelligence


def test_structured_output_schema_and_extractive_engine() -> None:
    segments = [
        SegmentDTO(
            id="s1",
            segment_index=0,
            start_time=0.0,
            end_time=4.5,
            speaker_id="SPEAKER_00",
            speaker_name="Project Manager",
            text="Let's review the remote control prototype design and decide on the casing material.",
            confidence=0.95,
        ),
        SegmentDTO(
            id="s2",
            segment_index=1,
            start_time=4.8,
            end_time=9.2,
            speaker_id="SPEAKER_01",
            speaker_name="Industrial Designer",
            text="Should we use curved rubber buttons or a touch LCD panel?",
            confidence=0.92,
        ),
        SegmentDTO(
            id="s3",
            segment_index=2,
            start_time=9.5,
            end_time=14.0,
            speaker_id="SPEAKER_00",
            speaker_name="Project Manager",
            text="We agreed on rubber buttons for cost efficiency. You need to prepare the updated CAD mockup by Friday.",
            confidence=0.94,
        ),
    ]
    stats = [
        SpeakerStat(
            speaker_id="SPEAKER_00",
            speaker_name="Project Manager",
            talk_time_sec=9.0,
            talk_ratio_pct=67.2,
            turn_count=2,
            word_count=31,
            avg_turn_sec=4.5,
            wpm=206.7,
        ),
        SpeakerStat(
            speaker_id="SPEAKER_01",
            speaker_name="Industrial Designer",
            talk_time_sec=4.4,
            talk_ratio_pct=32.8,
            turn_count=1,
            word_count=11,
            avg_turn_sec=4.4,
            wpm=150.0,
        ),
    ]

    intel, provider, model_name, elapsed = extract_meeting_intelligence(
        segments, stats, title="AMI Remote Prototype Review", provider="extractive"
    )
    assert isinstance(intel, MeetingIntelligence)
    assert provider == "extractive"
    assert elapsed >= 0.0
    assert intel.meeting_type == "design_review"
    assert len(intel.topics) >= 1
    assert len(intel.decisions) >= 1
    assert len(intel.action_items) >= 1
    assert len(intel.open_questions) >= 1
    assert len(intel.speaker_profiles) == 2
    assert len(intel.briefing_script) > 20
