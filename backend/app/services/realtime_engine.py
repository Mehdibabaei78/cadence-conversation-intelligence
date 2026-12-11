"""Stage 4: Real-time Streaming ASR, Online Speaker Clustering, and Rolling Intelligence."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import numpy as np

from app.schemas.meeting import SegmentDTO, SpeakerStat
from app.schemas.realtime import (
    CommittedSegmentEvent,
    LiveIntelligenceEvent,
    PartialTranscriptEvent,
    SpeakerStatsEvent,
)
from app.services.audio_utils import load_audio_float32, save_wav_float32
from app.services.diarization import compute_speaker_stats
from app.services.model_manager import model_manager
from app.services.structured_output import _extractive_intelligence


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class OnlineSpeakerTracker:
    """Incremental cosine-centroid speaker tracker using sherpa-onnx speaker embeddings."""

    def __init__(self, similarity_threshold: float = 0.56, max_speakers: int = 8) -> None:
        self.similarity_threshold = similarity_threshold
        self.max_speakers = max_speakers
        self._centroids: dict[str, np.ndarray] = {}
        self._counts: dict[str, int] = {}
        self._extractor: Any = None
        self._extractor_failed = False

    def _get_extractor(self) -> Any:
        if self._extractor_failed:
            return None
        if self._extractor is None:
            try:
                self._extractor = model_manager.get_speaker_extractor()
            except Exception:
                self._extractor_failed = True
                return None
        return self._extractor

    def _fallback_embedding(self, audio: np.ndarray) -> np.ndarray:
        spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
        bands = np.array_split(np.log1p(spec[:512]), 24)
        return np.array([float(np.mean(b)) for b in bands], dtype=np.float32)

    def identify(self, audio: np.ndarray, sr: int = 16000) -> str:
        if len(audio) < int(0.45 * sr):
            return next(iter(self._centroids), "SPEAKER_00")

        emb: Optional[np.ndarray] = None
        ext = self._get_extractor()
        if ext is not None:
            try:
                stream = ext.create_stream()
                stream.accept_waveform(sample_rate=sr, waveform=audio.tolist())
                stream.input_finished()
                if ext.is_ready(stream):
                    emb = np.array(ext.compute(stream), dtype=np.float32)
            except Exception:
                emb = None

        if emb is None:
            emb = self._fallback_embedding(audio)

        if not self._centroids:
            self._centroids["SPEAKER_00"] = emb
            self._counts["SPEAKER_00"] = 1
            return "SPEAKER_00"

        best_spk = "SPEAKER_00"
        best_sim = -1.0
        for spk, centroid in self._centroids.items():
            sim = _cosine_similarity(emb, centroid)
            if sim > best_sim:
                best_sim = sim
                best_spk = spk

        if best_sim >= self.similarity_threshold or len(self._centroids) >= self.max_speakers:
            n = self._counts[best_spk]
            self._centroids[best_spk] = (self._centroids[best_spk] * n + emb) / (n + 1)
            self._counts[best_spk] = n + 1
            return best_spk

        new_spk = f"SPEAKER_{len(self._centroids):02d}"
        self._centroids[new_spk] = emb
        self._counts[new_spk] = 1
        return new_spk


class RealtimeMeetingSession:
    """
    Stateful streaming processor for Stage 4 Real-time Processing.
    Supports both live microphone PCM16 chunks and AMI live stream playback.
    """

    def __init__(self, asr_model: str = "base", title: str = "Live Session") -> None:
        self.sr = 16000
        self.asr_model = asr_model
        self.title = title
        self.speaker_tracker = OnlineSpeakerTracker()

        self.all_audio: list[np.ndarray] = []
        self.window_audio = np.zeros(0, dtype=np.float32)
        self.window_start_sec: float = 0.0
        self.total_samples: int = 0

        self.silence_sec: float = 0.0
        self.samples_since_decode: int = 0
        self.prev_hyp_words: list[str] = []
        self.committed_word_count: int = 0

        self.committed_segments: list[SegmentDTO] = []
        self.last_intel_seg_count: int = 0
        self.latest_summary: str = ""

    def _run_window_asr(self, audio_win: np.ndarray) -> tuple[str, list[str]]:
        model = model_manager.get_whisper(self.asr_model)
        segs, _ = model.transcribe(
            audio_win,
            language="en",
            beam_size=1,
            vad_filter=True,
            word_timestamps=False,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
        return text, text.split()

    def _commit_prefix(self, text: str, start_t: float, end_t: float, audio_slice: np.ndarray) -> CommittedSegmentEvent:
        cleaned = " ".join(text.strip().split())
        spk = self.speaker_tracker.identify(audio_slice, self.sr)
        idx = len(self.committed_segments)
        seg = SegmentDTO(
            id=f"rt_seg_{idx:04d}",
            segment_index=idx,
            start_time=round(start_t, 3),
            end_time=round(max(end_t, start_t + 0.1), 3),
            speaker_id=spk,
            speaker_name=spk,
            text=cleaned,
            confidence=0.92,
            words=[],
        )
        self.committed_segments.append(seg)
        return CommittedSegmentEvent(segment=seg)

    async def process_pcm16_chunk(self, pcm_bytes: bytes) -> list[dict[str, Any]]:
        """Process a raw 16kHz mono PCM16 chunk and return serialized WebSocket events."""
        if not pcm_bytes:
            return []
        chunk = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        return await self.process_float32_chunk(chunk)

    async def process_float32_chunk(self, chunk: np.ndarray) -> list[dict[str, Any]]:
        if len(chunk) == 0:
            return []

        events: list[dict[str, Any]] = []
        self.all_audio.append(chunk)
        self.window_audio = np.concatenate([self.window_audio, chunk])
        self.total_samples += len(chunk)
        self.samples_since_decode += len(chunk)

        chunk_dur = len(chunk) / self.sr
        rms = float(np.sqrt(np.mean(chunk**2)))
        is_speech = rms > 0.012
        if is_speech:
            self.silence_sec = 0.0
        else:
            self.silence_sec += chunk_dur

        current_time = self.total_samples / self.sr
        win_dur = len(self.window_audio) / self.sr

        # Decode every ~1.2s of new audio when window has speech, or on >= 0.7s silence boundary
        should_flush = self.silence_sec >= 0.75 and win_dur >= 1.2
        should_decode = self.samples_since_decode >= int(1.2 * self.sr) and win_dur >= 0.8

        if not (should_flush or should_decode):
            return events

        self.samples_since_decode = 0
        _, words = await asyncio.to_thread(self._run_window_asr, self.window_audio)

        if should_flush or win_dur >= 9.0:
            uncommitted = words[self.committed_word_count :]
            if uncommitted:
                committed_evt = await asyncio.to_thread(
                    self._commit_prefix,
                    " ".join(uncommitted),
                    self.window_start_sec,
                    current_time,
                    self.window_audio,
                )
                events.append(committed_evt.model_dump())
                stats = compute_speaker_stats(self.committed_segments)
                events.append(
                    SpeakerStatsEvent(
                        active_speaker=committed_evt.segment.speaker_id,
                        speakers=stats,
                    ).model_dump()
                )
            # Reset sliding window cleanly
            self.window_audio = np.zeros(0, dtype=np.float32)
            self.window_start_sec = current_time
            self.prev_hyp_words = []
            self.committed_word_count = 0
        elif words:
            # LocalAgreement-2: commit stable prefix common to previous & current hypotheses
            lcp = 0
            limit = min(len(self.prev_hyp_words), len(words))
            while lcp < limit and self.prev_hyp_words[lcp].lower() == words[lcp].lower():
                lcp += 1

            # Commit stable chunk when at least 6 new confirmed words accumulate
            if lcp - self.committed_word_count >= 6:
                newly_stable = words[self.committed_word_count : lcp]
                frac_start = self.committed_word_count / max(len(words), 1)
                frac_end = lcp / max(len(words), 1)
                seg_s = self.window_start_sec + frac_start * win_dur
                seg_e = self.window_start_sec + frac_end * win_dur
                s_idx = int(frac_start * len(self.window_audio))
                e_idx = int(frac_end * len(self.window_audio))
                committed_evt = await asyncio.to_thread(
                    self._commit_prefix,
                    " ".join(newly_stable),
                    seg_s,
                    seg_e,
                    self.window_audio[s_idx:e_idx],
                )
                self.committed_word_count = lcp
                events.append(committed_evt.model_dump())
                stats = compute_speaker_stats(self.committed_segments)
                events.append(
                    SpeakerStatsEvent(
                        active_speaker=committed_evt.segment.speaker_id,
                        speakers=stats,
                    ).model_dump()
                )

            trailing = words[self.committed_word_count :]
            if trailing:
                spk_hint = self.speaker_tracker.identify(self.window_audio[-min(len(self.window_audio), 24000) :], self.sr)
                events.append(
                    PartialTranscriptEvent(
                        text=" ".join(trailing),
                        speaker_id=spk_hint,
                        start=round(self.window_start_sec, 2),
                        end=round(current_time, 2),
                        rms_level=round(min(1.0, rms * 6.0), 3),
                    ).model_dump()
                )
            self.prev_hyp_words = words

        # Periodic live intelligence update every 3 newly committed segments
        if len(self.committed_segments) - self.last_intel_seg_count >= 3:
            self.last_intel_seg_count = len(self.committed_segments)
            stats = compute_speaker_stats(self.committed_segments)
            intel = _extractive_intelligence(self.committed_segments, stats, self.title)
            self.latest_summary = intel.executive_summary
            events.append(
                LiveIntelligenceEvent(
                    summary=intel.executive_summary,
                    topics=intel.topics,
                    action_items=intel.action_items,
                ).model_dump()
            )

        return events

    async def finalize(self) -> list[dict[str, Any]]:
        """Flush remaining buffered audio and produce final live intelligence event."""
        events: list[dict[str, Any]] = []
        if len(self.window_audio) >= int(0.4 * self.sr):
            _, words = await asyncio.to_thread(self._run_window_asr, self.window_audio)
            uncommitted = words[self.committed_word_count :]
            if uncommitted:
                committed_evt = await asyncio.to_thread(
                    self._commit_prefix,
                    " ".join(uncommitted),
                    self.window_start_sec,
                    self.total_samples / self.sr,
                    self.window_audio,
                )
                events.append(committed_evt.model_dump())

        if self.committed_segments:
            stats = compute_speaker_stats(self.committed_segments)
            intel = _extractive_intelligence(self.committed_segments, stats, self.title)
            events.append(
                SpeakerStatsEvent(
                    active_speaker=self.committed_segments[-1].speaker_id,
                    speakers=stats,
                ).model_dump()
            )
            events.append(
                LiveIntelligenceEvent(
                    summary=intel.executive_summary,
                    topics=intel.topics,
                    action_items=intel.action_items,
                ).model_dump()
            )
        return events

    def save_audio(self, output_path: Path) -> float:
        merged = np.concatenate(self.all_audio) if self.all_audio else np.zeros(1600, dtype=np.float32)
        return save_wav_float32(merged, output_path, self.sr)


async def iter_wav_pcm_chunks(wav_path: Path, chunk_ms: int = 250, speed: float = 2.0) -> AsyncIterator[bytes]:
    """Stream a 16kHz mono WAV file as PCM16 chunks paced by `speed` for AMI simulation."""
    audio, sr = load_audio_float32(wav_path, target_sr=16000)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    samples_per_chunk = int(sr * (chunk_ms / 1000.0))
    delay = (chunk_ms / 1000.0) / max(speed, 0.25)

    for pos in range(0, len(pcm16), samples_per_chunk):
        yield pcm16[pos : pos + samples_per_chunk].tobytes()
        await asyncio.sleep(delay)
