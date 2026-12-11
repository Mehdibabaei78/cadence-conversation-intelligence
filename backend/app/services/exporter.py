"""Exporters for Meeting Transcripts & Structured Intelligence (JSON, Markdown, SRT, VTT, CSV)."""

from __future__ import annotations

import csv
import io
import json
from typing import Optional

from app.schemas.intelligence import MeetingIntelligence
from app.schemas.meeting import MeetingDetailDTO, SegmentDTO


def _fmt_srt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def _fmt_vtt_ts(seconds: float) -> str:
    return _fmt_srt_ts(seconds).replace(",", ".")


def export_json(detail: MeetingDetailDTO) -> str:
    return detail.model_dump_json(indent=2)


def export_markdown(detail: MeetingDetailDTO) -> str:
    lines: list[str] = [
        f"# {detail.title}",
        "",
        f"- **Meeting ID:** `{detail.id}`",
        f"- **Source:** `{detail.source}`" + (f" (`{detail.ami_meeting_id}`)" if detail.ami_meeting_id else ""),
        f"- **Duration:** {detail.duration_sec:.1f}s",
        f"- **Language:** `{detail.language}`",
        "",
    ]
    intel: Optional[MeetingIntelligence] = detail.intelligence
    if intel:
        lines.extend(
            [
                "## Executive Summary",
                "",
                intel.executive_summary,
                "",
                f"**Type:** `{intel.meeting_type}` | **Sentiment:** `{intel.sentiment_overall}`",
                "",
                "## Topic Chapters",
                "",
            ]
        )
        for ch in intel.topics:
            lines.append(f"### {ch.title} ({ch.start_time:.1f}s – {ch.end_time:.1f}s)")
            lines.append(ch.summary)
            for kp in ch.key_points:
                lines.append(f"- {kp}")
            lines.append("")

        lines.extend(["## Decisions", ""])
        if intel.decisions:
            for d in intel.decisions:
                lines.append(f"- **[{d.timestamp:.1f}s] {d.owner}:** {d.decision}")
        else:
            lines.append("- None explicitly recorded.")
        lines.append("")

        lines.extend(["## Action Items", ""])
        if intel.action_items:
            lines.append("| Assignee | Priority | Task | Timestamp |")
            lines.append("| --- | --- | --- | --- |")
            for a in intel.action_items:
                task_clean = a.task.replace("|", "\\|")
                lines.append(f"| {a.assignee} | {a.priority} | {task_clean} | {a.timestamp:.1f}s |")
        else:
            lines.append("- None identified.")
        lines.append("")

    if detail.speaker_stats:
        lines.extend(["## Speaker Analytics", ""])
        lines.append("| Speaker | Talk Time | Share | Turns | Words | WPM |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for st in detail.speaker_stats:
            lines.append(
                f"| {st.speaker_name} | {st.talk_time_sec:.1f}s | {st.talk_ratio_pct:.1f}% | "
                f"{st.turn_count} | {st.word_count} | {st.wpm:.0f} |"
            )
        lines.append("")

    lines.extend(["## Diarized Transcript", ""])
    for seg in detail.segments:
        lines.append(f"**[{seg.start_time:.2f}s – {seg.end_time:.2f}s] {seg.speaker_name}:** {seg.text}")
        lines.append("")

    return "\n".join(lines)


def export_srt(segments: list[SegmentDTO]) -> str:
    blocks: list[str] = []
    for idx, seg in enumerate(segments, start=1):
        blocks.append(
            f"{idx}\n{_fmt_srt_ts(seg.start_time)} --> {_fmt_srt_ts(seg.end_time)}\n[{seg.speaker_name}] {seg.text}\n"
        )
    return "\n".join(blocks)


def export_vtt(segments: list[SegmentDTO]) -> str:
    lines = ["WEBVTT", ""]
    for seg in segments:
        lines.append(
            f"{_fmt_vtt_ts(seg.start_time)} --> {_fmt_vtt_ts(seg.end_time)}\n<v {seg.speaker_name}>{seg.text}\n"
        )
    return "\n".join(lines)


def export_action_items_csv(detail: MeetingDetailDTO) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["meeting_id", "title", "assignee", "priority", "due_hint", "timestamp_sec", "task", "evidence_quote"])
    if detail.intelligence:
        for item in detail.intelligence.action_items:
            writer.writerow(
                [
                    detail.id,
                    detail.title,
                    item.assignee,
                    item.priority,
                    item.due_hint,
                    f"{item.timestamp:.2f}",
                    item.task,
                    item.evidence_quote,
                ]
            )
    return buf.getvalue()
