"""Stage 2: Speaker Diarization (sherpa-onnx + optional pyannote) and Word-Speaker Alignment."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from app.schemas.meeting import SegmentDTO, SpeakerStat, WordTiming
from app.services.audio_utils import load_audio_float32
from app.services.model_manager import model_manager
from app.services.transcription import TranscriptionResult


@dataclass
class DiarizationTurn:
    start: float
    end: float
    speaker: str


def _diarize_with_sherpa(
    wav_path: Path,
    num_speakers: Optional[int] = None,
    threshold: float = 0.5,
) -> list[DiarizationTurn]:
    import sherpa_onnx

    seg_model, emb_model = model_manager.ensure_diarization_models()
    audio, _ = load_audio_float32(wav_path, target_sr=16000)
    if len(audio) < 1600:
        return []

    seg_cfg = sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(seg_model))
    )
    emb_cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(emb_model),
        num_threads=4,
        provider="cpu",
    )
    clust_cfg = sherpa_onnx.FastClusteringConfig(
        num_clusters=int(num_speakers) if num_speakers and num_speakers > 0 else -1,
        threshold=float(threshold),
    )
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=seg_cfg,
        embedding=emb_cfg,
        clustering=clust_cfg,
        min_duration_on=0.25,
        min_duration_off=0.35,
    )
    diarizer = sherpa_onnx.OfflineSpeakerDiarization(config)
    result = diarizer.process(audio)
    sorted_segments = result.sort_by_start_time()

    turns: list[DiarizationTurn] = []
    for seg in sorted_segments:
        start = round(float(seg.start), 3)
        end = round(float(seg.end), 3)
        if end <= start:
            continue
        turns.append(
            DiarizationTurn(
                start=start,
                end=end,
                speaker=f"SPEAKER_{int(seg.speaker):02d}",
            )
        )
    return turns


def _diarize_with_pyannote(
    wav_path: Path,
    hf_token: str,
    num_speakers: Optional[int] = None,
) -> list[DiarizationTurn]:
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required for pyannote.audio diarizer.")
    from pyannote.audio import Pipeline
    import torch

    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=hf_token)
    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
    kwargs = {"num_speakers": num_speakers} if num_speakers else {}
    diarization = pipeline(str(wav_path), **kwargs)

    speaker_map: dict[str, str] = {}
    turns: list[DiarizationTurn] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        if speaker not in speaker_map:
            speaker_map[speaker] = f"SPEAKER_{len(speaker_map):02d}"
        turns.append(
            DiarizationTurn(
                start=round(float(turn.start), 3),
                end=round(float(turn.end), 3),
                speaker=speaker_map[speaker],
            )
        )
    return turns


def _diarize_acoustic_fallback(
    wav_path: Path,
    num_speakers: Optional[int] = None,
) -> list[DiarizationTurn]:
    """Lightweight energy + spectral-feature clustering fallback when ONNX models are unavailable."""
    audio, sr = load_audio_float32(wav_path, target_sr=16000)
    win = int(1.0 * sr)
    hop = int(0.5 * sr)
    if len(audio) < win:
        return [DiarizationTurn(start=0.0, end=round(len(audio) / sr, 3), speaker="SPEAKER_00")]

    feats: list[np.ndarray] = []
    spans: list[tuple[float, float]] = []
    rms_all = []
    for pos in range(0, len(audio) - win + 1, hop):
        chunk = audio[pos : pos + win]
        rms = float(np.sqrt(np.mean(chunk**2)))
        rms_all.append(rms)

    noise_floor = max(1e-4, float(np.percentile(rms_all, 15)) * 1.8) if rms_all else 1e-4
    for pos in range(0, len(audio) - win + 1, hop):
        chunk = audio[pos : pos + win]
        rms = float(np.sqrt(np.mean(chunk**2)))
        if rms < noise_floor:
            continue
        spec = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
        bands = np.array_split(np.log1p(spec[:256]), 16)
        feat = np.array([float(np.mean(b)) for b in bands], dtype=np.float32)
        zcr = float(np.mean(np.abs(np.diff(np.signbit(chunk)))))
        feats.append(np.append(feat, zcr))
        spans.append((round(pos / sr, 3), round((pos + win) / sr, 3)))

    if not spans:
        return [DiarizationTurn(start=0.0, end=round(len(audio) / sr, 3), speaker="SPEAKER_00")]
    if len(spans) == 1:
        return [DiarizationTurn(start=spans[0][0], end=spans[0][1], speaker="SPEAKER_00")]

    n_clusters = min(num_speakers or 2, len(spans))
    labels = AgglomerativeClustering(n_clusters=n_clusters).fit_predict(np.vstack(feats))

    turns: list[DiarizationTurn] = []
    for (s, e), lbl in zip(spans, labels):
        spk = f"SPEAKER_{int(lbl):02d}"
        if turns and turns[-1].speaker == spk and s <= turns[-1].end + 0.35:
            turns[-1].end = max(turns[-1].end, e)
        else:
            turns.append(DiarizationTurn(start=s, end=e, speaker=spk))
    return turns


def diarize_audio(
    wav_path: Path,
    engine: str = "sherpa",
    num_speakers: Optional[int] = None,
    hf_token: str = "",
    threshold: float = 0.5,
) -> tuple[list[DiarizationTurn], float, str]:
    """Run Stage 2 Speaker Diarization and return (turns, elapsed_sec, engine_used)."""
    t0 = time.perf_counter()
    used = engine
    if engine == "pyannote":
        turns = _diarize_with_pyannote(wav_path, hf_token=hf_token, num_speakers=num_speakers)
    elif engine == "acoustic_fallback":
        turns = _diarize_acoustic_fallback(wav_path, num_speakers=num_speakers)
    else:
        try:
            turns = _diarize_with_sherpa(wav_path, num_speakers=num_speakers, threshold=threshold)
        except Exception:
            used = "acoustic_fallback"
            turns = _diarize_acoustic_fallback(wav_path, num_speakers=num_speakers)

    elapsed = round(time.perf_counter() - t0, 3)
    return turns, elapsed, used


def _assign_speaker_to_interval(
    start: float,
    end: float,
    turns: list[DiarizationTurn],
    tolerance: float = 0.6,
) -> str:
    if not turns:
        return "SPEAKER_00"

    overlap_by_speaker: dict[str, float] = {}
    for t in turns:
        ov = min(end, t.end) - max(start, t.start)
        if ov > 0:
            overlap_by_speaker[t.speaker] = overlap_by_speaker.get(t.speaker, 0.0) + ov

    if overlap_by_speaker:
        return max(overlap_by_speaker.items(), key=lambda x: x[1])[0]

    # Nearest turn fallback
    mid = (start + end) / 2.0
    nearest_turn = min(
        turns,
        key=lambda t: 0.0 if t.start <= mid <= t.end else min(abs(mid - t.start), abs(mid - t.end)),
    )
    dist = 0.0 if nearest_turn.start <= mid <= nearest_turn.end else min(
        abs(mid - nearest_turn.start), abs(mid - nearest_turn.end)
    )
    if dist <= tolerance:
        return nearest_turn.speaker
    return nearest_turn.speaker


def align_transcript_with_diarization(
    asr_result: TranscriptionResult,
    turns: list[DiarizationTurn],
    speaker_names: Optional[dict[str, str]] = None,
) -> tuple[list[SegmentDTO], list[SpeakerStat]]:
    """
    Align word-level ASR timestamps with speaker diarization turns, merge consecutive
    same-speaker words into natural conversational segments, and compute speaker analytics.
    """
    names = speaker_names or {}
    words = asr_result.words

    if not words:
        # Segment-level fallback when word timestamps are absent
        aligned: list[SegmentDTO] = []
        for idx, seg in enumerate(asr_result.segments):
            spk = _assign_speaker_to_interval(seg.start, seg.end, turns)
            aligned.append(
                SegmentDTO(
                    id=f"seg_{idx:04d}",
                    segment_index=idx,
                    start_time=seg.start,
                    end_time=seg.end,
                    speaker_id=spk,
                    speaker_name=names.get(spk, spk),
                    text=seg.text,
                    confidence=seg.confidence,
                    words=seg.words,
                )
            )
        return aligned, compute_speaker_stats(aligned, turns)

    tagged_words: list[tuple[WordTiming, str]] = []
    for w in words:
        spk = _assign_speaker_to_interval(w.start, max(w.end, w.start + 0.02), turns)
        tagged_words.append((w, spk))

    # Smooth single-word speaker flicker inside a continuous speaker span
    if len(tagged_words) >= 3:
        for i in range(1, len(tagged_words) - 1):
            prev_spk = tagged_words[i - 1][1]
            curr_spk = tagged_words[i][1]
            next_spk = tagged_words[i + 1][1]
            if prev_spk == next_spk and curr_spk != prev_spk:
                tagged_words[i] = (tagged_words[i][0], prev_spk)

    merged_segments: list[SegmentDTO] = []
    buf_words: list[WordTiming] = []
    buf_speaker = tagged_words[0][1]

    def _flush() -> None:
        if not buf_words:
            return
        idx = len(merged_segments)
        text = " ".join(w.word for w in buf_words).strip()
        avg_conf = sum(w.probability for w in buf_words) / len(buf_words)
        merged_segments.append(
            SegmentDTO(
                id=f"seg_{idx:04d}",
                segment_index=idx,
                start_time=round(buf_words[0].start, 3),
                end_time=round(max(buf_words[-1].end, buf_words[0].start + 0.05), 3),
                speaker_id=buf_speaker,
                speaker_name=names.get(buf_speaker, buf_speaker),
                text=text,
                confidence=round(avg_conf, 4),
                words=list(buf_words),
            )
        )

    for w, spk in tagged_words:
        if not buf_words:
            buf_words.append(w)
            buf_speaker = spk
            continue
        pause = w.start - buf_words[-1].end
        if spk != buf_speaker or pause > 1.6 or len(buf_words) >= 48:
            _flush()
            buf_words = [w]
            buf_speaker = spk
        else:
            buf_words.append(w)
    _flush()

    return merged_segments, compute_speaker_stats(merged_segments, turns)


def compute_speaker_stats(
    segments: list[SegmentDTO],
    turns: Optional[list[DiarizationTurn]] = None,
) -> list[SpeakerStat]:
    """Compute per-speaker talk time, ratios, turns, words, and speaking rate."""
    acc: dict[str, dict[str, float | int | str]] = {}
    for seg in segments:
        sid = seg.speaker_id
        if sid not in acc:
            acc[sid] = {
                "speaker_id": sid,
                "speaker_name": seg.speaker_name or sid,
                "talk_time_sec": 0.0,
                "turn_count": 0,
                "word_count": 0,
                "overlap_count": 0,
            }
        dur = max(0.05, seg.end_time - seg.start_time)
        acc[sid]["talk_time_sec"] = float(acc[sid]["talk_time_sec"]) + dur
        acc[sid]["turn_count"] = int(acc[sid]["turn_count"]) + 1
        acc[sid]["word_count"] = int(acc[sid]["word_count"]) + len(seg.text.split())

    if turns and len(turns) > 1:
        sorted_t = sorted(turns, key=lambda x: x.start)
        for i in range(1, len(sorted_t)):
            prev_t, curr_t = sorted_t[i - 1], sorted_t[i]
            if curr_t.speaker != prev_t.speaker and curr_t.start < prev_t.end - 0.05:
                if curr_t.speaker in acc:
                    acc[curr_t.speaker]["overlap_count"] = int(acc[curr_t.speaker]["overlap_count"]) + 1

    total_talk = sum(float(v["talk_time_sec"]) for v in acc.values()) or 1.0
    stats: list[SpeakerStat] = []
    for sid, v in sorted(acc.items(), key=lambda kv: float(kv[1]["talk_time_sec"]), reverse=True):
        talk = float(v["talk_time_sec"])
        turns_n = int(v["turn_count"])
        words_n = int(v["word_count"])
        stats.append(
            SpeakerStat(
                speaker_id=sid,
                speaker_name=str(v["speaker_name"]),
                talk_time_sec=round(talk, 2),
                talk_ratio_pct=round((talk / total_talk) * 100.0, 1),
                turn_count=turns_n,
                word_count=words_n,
                avg_turn_sec=round(talk / max(turns_n, 1), 2),
                wpm=round((words_n / max(talk, 0.5)) * 60.0, 1),
                overlap_count=int(v["overlap_count"]),
            )
        )
    return stats
