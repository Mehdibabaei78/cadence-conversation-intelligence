"""Audio normalization, slicing, waveform peak generation, and WAV stitching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf


def normalize_to_wav_16k_mono(input_path: Path, output_path: Path) -> float:
    """Convert any audio/video container to 16kHz mono 16-bit PCM WAV and return duration in seconds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg normalization failed: {proc.stderr[-500:]}")
    info = sf.info(str(output_path))
    return float(info.duration)


def load_audio_float32(wav_path: Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load WAV audio as mono float32 normalized in [-1, 1], resampling if needed."""
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    if sr != target_sr and len(audio) > 0:
        from scipy.signal import resample_poly
        import math

        g = math.gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g).astype(np.float32)
        sr = target_sr
    return audio.astype(np.float32), int(sr)


def save_wav_float32(audio: np.ndarray, output_path: Path, sample_rate: int = 16000) -> float:
    """Write float32 mono audio to PCM_16 WAV and return duration in seconds."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    sf.write(str(output_path), clipped, sample_rate, subtype="PCM_16")
    return float(len(clipped) / sample_rate)


def get_audio_duration(wav_path: Path) -> float:
    info = sf.info(str(wav_path))
    return float(info.duration)


def compute_waveform_peaks(audio: np.ndarray, num_bars: int = 240) -> list[float]:
    """Compute normalized [0..1] amplitude peaks for compact UI timeline rendering."""
    if len(audio) == 0 or num_bars <= 0:
        return [0.0] * max(num_bars, 1)
    abs_audio = np.abs(audio)
    chunks = np.array_split(abs_audio, num_bars)
    peaks = [float(np.percentile(c, 95)) if len(c) > 0 else 0.0 for c in chunks]
    max_peak = max(peaks) if peaks else 1.0
    if max_peak <= 1e-6:
        return [0.02 for _ in peaks]
    return [round(min(1.0, p / max_peak), 4) for p in peaks]


def slice_wav(input_path: Path, output_path: Path, start_sec: float, end_sec: float) -> float:
    """Extract [start_sec, end_sec] from a WAV file and save to output_path."""
    audio, sr = sf.read(str(input_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    s_idx = max(0, int(start_sec * sr))
    e_idx = min(len(audio), int(end_sec * sr))
    sliced = audio[s_idx:e_idx]
    return save_wav_float32(sliced, output_path, sr)


def stitch_wavs(
    wav_paths: Iterable[Path],
    output_path: Path,
    pause_ms: int = 250,
    target_sr: int = 24000,
) -> float:
    """Concatenate multiple audio files with clean silence gaps between turns."""
    segments: list[np.ndarray] = []
    silence = np.zeros(int(target_sr * (pause_ms / 1000.0)), dtype=np.float32)

    for path in wav_paths:
        audio, _ = load_audio_float32(path, target_sr=target_sr)
        if len(audio) == 0:
            continue
        if segments:
            segments.append(silence)
        segments.append(audio)

    if not segments:
        return save_wav_float32(np.zeros(int(target_sr * 0.2), dtype=np.float32), output_path, target_sr)

    merged = np.concatenate(segments)
    peak = float(np.max(np.abs(merged))) if len(merged) > 0 else 1.0
    if peak > 0.98:
        merged = merged * (0.95 / peak)
    return save_wav_float32(merged, output_path, target_sr)


def path_to_media_url(path: Path, media_dir: Path) -> str:
    """Convert an on-disk path inside data/media to a /media/... URL."""
    rel = path.resolve().relative_to(media_dir.resolve())
    return f"/media/{rel.as_posix()}"
