"""Tests for audio utilities and Stage 2 word-to-speaker alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app.schemas.meeting import WordTiming
from app.services.audio_utils import (
    compute_waveform_peaks,
    load_audio_float32,
    save_wav_float32,
    slice_wav,
    stitch_wavs,
)
from app.services.diarization import DiarizationTurn, align_transcript_with_diarization
from app.services.transcription import AsrSegment, TranscriptionResult


def test_audio_roundtrip_and_peaks(tmp_path: Path) -> None:
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    wave = 0.4 * np.sin(2 * np.pi * 440 * t)
    wav_path = tmp_path / "tone.wav"
    dur = save_wav_float32(wave, wav_path, sr)
    assert 1.95 <= dur <= 2.05

    loaded, loaded_sr = load_audio_float32(wav_path, target_sr=16000)
    assert loaded_sr == 16000
    assert len(loaded) == len(wave)

    peaks = compute_waveform_peaks(loaded, num_bars=40)
    assert len(peaks) == 40
    assert max(peaks) == 1.0

    sliced = tmp_path / "slice.wav"
    slice_dur = slice_wav(wav_path, sliced, 0.5, 1.5)
    assert 0.95 <= slice_dur <= 1.05

    stitched = tmp_path / "stitched.wav"
    stitch_dur = stitch_wavs([sliced, sliced], stitched, pause_ms=200, target_sr=16000)
    assert 2.1 <= stitch_dur <= 2.3


def test_word_to_speaker_alignment() -> None:
    words = [
        WordTiming(word="Hello", start=0.1, end=0.5, probability=0.95),
        WordTiming(word="everyone", start=0.55, end=1.0, probability=0.92),
        WordTiming(word="let's", start=1.1, end=1.4, probability=0.90),
        WordTiming(word="review", start=2.2, end=2.6, probability=0.91),
        WordTiming(word="the", start=2.65, end=2.8, probability=0.96),
        WordTiming(word="prototype", start=2.85, end=3.4, probability=0.93),
    ]
    asr = TranscriptionResult(
        text="Hello everyone let's review the prototype",
        language="en",
        duration_sec=3.5,
        processing_sec=0.2,
        rtf=0.05,
        segments=[AsrSegment(start=0.1, end=3.4, text="Hello everyone let's review the prototype", confidence=0.93, words=words)],
        words=words,
    )
    turns = [
        DiarizationTurn(start=0.0, end=1.6, speaker="SPEAKER_00"),
        DiarizationTurn(start=2.0, end=3.5, speaker="SPEAKER_01"),
    ]
    segments, stats = align_transcript_with_diarization(asr, turns, {"SPEAKER_00": "Alice", "SPEAKER_01": "Bob"})
    assert len(segments) == 2
    assert segments[0].speaker_name == "Alice"
    assert segments[0].text == "Hello everyone let's"
    assert segments[1].speaker_name == "Bob"
    assert segments[1].text == "review the prototype"
    assert len(stats) == 2
    assert abs(sum(s.talk_ratio_pct for s in stats) - 100.0) <= 0.5
