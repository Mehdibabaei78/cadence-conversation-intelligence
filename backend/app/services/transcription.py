"""Stage 1: Automatic Speech Recognition (Transcription) using faster-whisper."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from app.schemas.meeting import WordTiming
from app.services.audio_utils import load_audio_float32
from app.services.model_manager import model_manager


@dataclass
class AsrSegment:
    start: float
    end: float
    text: str
    confidence: float
    words: list[WordTiming] = field(default_factory=list)


@dataclass
class TranscriptionResult:
    text: str
    language: str
    duration_sec: float
    processing_sec: float
    rtf: float
    segments: list[AsrSegment]
    words: list[WordTiming]


def transcribe_audio(
    wav_path: Path,
    model_size: str = "base",
    language: Optional[str] = None,
    vad_filter: bool = True,
    beam_size: int = 5,
) -> TranscriptionResult:
    """Run Stage 1 ASR with word-level timestamps via faster-whisper."""
    t0 = time.perf_counter()
    model = model_manager.get_whisper(model_size)
    audio_np, sr = load_audio_float32(wav_path, target_sr=16000)

    segments_iter, info = model.transcribe(
        audio_np,
        language=language,
        beam_size=beam_size,
        vad_filter=vad_filter,
        vad_parameters={"min_silence_duration_ms": 400, "speech_pad_ms": 200},
        word_timestamps=True,
        condition_on_previous_text=False,
    )

    asr_segments: list[AsrSegment] = []
    all_words: list[WordTiming] = []
    full_texts: list[str] = []

    for seg in segments_iter:
        seg_text = seg.text.strip()
        if not seg_text:
            continue
        seg_words: list[WordTiming] = []
        probs: list[float] = []
        if seg.words:
            for w in seg.words:
                w_text = w.word.strip()
                if not w_text:
                    continue
                prob = float(max(0.0, min(1.0, getattr(w, "probability", 1.0))))
                wt = WordTiming(
                    word=w_text,
                    start=round(float(w.start), 3),
                    end=round(max(float(w.start), float(w.end)), 3),
                    probability=round(prob, 4),
                )
                seg_words.append(wt)
                all_words.append(wt)
                probs.append(prob)

        avg_conf = float(sum(probs) / len(probs)) if probs else 0.9
        asr_segments.append(
            AsrSegment(
                start=round(float(seg.start), 3),
                end=round(float(seg.end), 3),
                text=seg_text,
                confidence=round(avg_conf, 4),
                words=seg_words,
            )
        )
        full_texts.append(seg_text)

    elapsed = time.perf_counter() - t0
    duration = float(getattr(info, "duration", 0.0) or 0.0)
    if duration <= 0.0 and asr_segments:
        duration = asr_segments[-1].end

    return TranscriptionResult(
        text=" ".join(full_texts),
        language=getattr(info, "language", None) or (language or "en"),
        duration_sec=round(duration, 3),
        processing_sec=round(elapsed, 3),
        rtf=round(elapsed / max(duration, 0.01), 4),
        segments=asr_segments,
        words=all_words,
    )
