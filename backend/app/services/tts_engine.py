"""Stage 5: Neural Text-to-Speech (kokoro-onnx local + edge-tts EN/FA) & Dialogue Replay."""

from __future__ import annotations

import asyncio
import re
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from app.schemas.intelligence import MeetingIntelligence
from app.schemas.meeting import SegmentDTO
from app.schemas.tts import VoiceInfo
from app.services.audio_utils import get_audio_duration, normalize_to_wav_16k_mono, save_wav_float32, stitch_wavs
from app.services.model_manager import model_manager

KOKORO_VOICES: list[VoiceInfo] = [
    VoiceInfo(id="af_heart", name="Heart (US Female)", engine="kokoro", language="en-US", gender="Female", description="Warm, natural studio narrator"),
    VoiceInfo(id="af_bella", name="Bella (US Female)", engine="kokoro", language="en-US", gender="Female", description="Clear executive presenter"),
    VoiceInfo(id="am_michael", name="Michael (US Male)", engine="kokoro", language="en-US", gender="Male", description="Balanced analytical baritone"),
    VoiceInfo(id="am_fenrir", name="Fenrir (US Male)", engine="kokoro", language="en-US", gender="Male", description="Crisp energetic speaker"),
    VoiceInfo(id="bf_emma", name="Emma (UK Female)", engine="kokoro", language="en-GB", gender="Female", description="British studio voice"),
    VoiceInfo(id="bm_george", name="George (UK Male)", engine="kokoro", language="en-GB", gender="Male", description="British executive voice"),
]

EDGE_VOICES: list[VoiceInfo] = [
    VoiceInfo(id="en-US-AriaNeural", name="Aria (US English)", engine="edge", language="en-US", gender="Female", description="Microsoft neural English female"),
    VoiceInfo(id="en-US-GuyNeural", name="Guy (US English)", engine="edge", language="en-US", gender="Male", description="Microsoft neural English male"),
    VoiceInfo(id="fa-IR-DilaraNeural", name="Dilara (Persian / فارسی)", engine="edge", language="fa-IR", gender="Female", description="Persian neural female voice"),
    VoiceInfo(id="fa-IR-FaridNeural", name="Farid (Persian / فارسی)", engine="edge", language="fa-IR", gender="Male", description="Persian neural male voice"),
]


def list_all_voices() -> list[VoiceInfo]:
    return KOKORO_VOICES + EDGE_VOICES


def _split_sentences(text: str, max_chars: int = 320) -> list[str]:
    raw_parts = re.split(r"(?<=[.!?؟])\s+", text.strip())
    chunks: list[str] = []
    buf = ""
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(buf) + len(part) + 1 <= max_chars:
            buf = f"{buf} {part}".strip()
        else:
            if buf:
                chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)
    return chunks or [text.strip()]


KOKORO_VOICE_SID_MAP: dict[str, int] = {
    "af_heart": 0,
    "af": 0,
    "af_bella": 1,
    "af_nicole": 2,
    "af_sarah": 3,
    "af_sky": 4,
    "am_adam": 5,
    "am_michael": 6,
    "am_fenrir": 5,
    "bf_emma": 7,
    "bf_isabella": 8,
    "bm_george": 9,
    "bm_lewis": 10,
}


def _synthesize_kokoro(text: str, voice: str, speed: float, output_path: Path) -> float:
    kokoro = model_manager.get_kokoro()
    chunks = _split_sentences(text)
    audio_parts: list[np.ndarray] = []
    sr_out = int(getattr(kokoro, "sample_rate", 24000))
    pause = np.zeros(int(sr_out * 0.14), dtype=np.float32)

    sid = KOKORO_VOICE_SID_MAP.get(voice, 0)

    for chunk in chunks:
        audio_obj = kokoro.generate(chunk, sid=sid, speed=float(speed))
        sr_out = int(getattr(audio_obj, "sample_rate", sr_out))
        samples = np.asarray(audio_obj.samples, dtype=np.float32)
        if audio_parts:
            audio_parts.append(np.zeros(int(sr_out * 0.14), dtype=np.float32))
        audio_parts.append(samples)

    merged = np.concatenate(audio_parts) if audio_parts else np.zeros(int(sr_out * 0.2), dtype=np.float32)
    return save_wav_float32(merged, output_path, sample_rate=sr_out)


async def _synthesize_edge_async(text: str, voice: str, speed: float, output_path: Path) -> float:
    import edge_tts

    pct = int(round((speed - 1.0) * 100))
    rate = f"{pct:+d}%"
    valid_edge = {v.id for v in EDGE_VOICES}
    chosen_voice = voice if voice in valid_edge else "en-US-AriaNeural"

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = Path(tmp.name)
    try:
        comm = edge_tts.Communicate(text=text, voice=chosen_voice, rate=rate)
        await comm.save(str(mp3_path))
        return normalize_to_wav_16k_mono(mp3_path, output_path)
    finally:
        mp3_path.unlink(missing_ok=True)


def _synthesize_sapi5_offline(text: str, output_path: Path, speed: float = 1.0) -> float:
    """Instant offline Windows SAPI5 speech synthesis fallback when ONNX bundle is absent."""
    import os
    import subprocess

    if os.name != "nt":
        raise RuntimeError("Offline SAPI5 fallback only available on Windows.")
    rate = max(-6, min(6, int(round((speed - 1.0) * 8))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    escaped = text.replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = {rate}; "
        f"$s.SetOutputToWaveFile('{output_path}'); "
        f"$s.Speak('{escaped}'); "
        "$s.Dispose();"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"SAPI5 synthesis failed: {proc.stderr}")
    return get_audio_duration(output_path)


async def synthesize_text(
    text: str,
    output_path: Path,
    engine: str = "kokoro",
    voice: Optional[str] = None,
    speed: float = 1.0,
) -> tuple[float, str, str]:
    """Synthesize speech to WAV and return (duration_sec, engine_used, voice_used)."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        raise ValueError("Text for synthesis cannot be empty.")

    if engine == "edge":
        chosen_voice = voice or "en-US-AriaNeural"
        try:
            dur = await _synthesize_edge_async(cleaned, chosen_voice, speed, output_path)
            return dur, "edge", chosen_voice
        except Exception:
            pass

    # Use local Kokoro ONNX if already downloaded locally (avoid blocking on slow mirrors)
    kokoro_model_file = (
        model_manager.ensure_kokoro_models.__self__ if False else None
    )
    from app.config import settings as _cfg

    kokoro_ready = (_cfg.models_dir / "tts" / "kokoro-int8-en-v0_19" / "model.int8.onnx").exists()
    if engine == "kokoro" and kokoro_ready:
        chosen_voice = voice or "af_heart"
        dur = await asyncio.to_thread(_synthesize_kokoro, cleaned, chosen_voice, speed, output_path)
        return dur, "kokoro", chosen_voice

    # Try Edge Neural TTS next (fast online neural voices)
    edge_voice = voice if (voice and "Neural" in voice) else "en-US-AriaNeural"
    try:
        dur = await _synthesize_edge_async(cleaned, edge_voice, speed, output_path)
        return dur, "edge", edge_voice
    except Exception:
        # Final 100% offline local fallback (Windows SAPI5)
        dur = await asyncio.to_thread(_synthesize_sapi5_offline, cleaned, output_path, speed)
        return dur, "sapi5", "local-offline"


async def synthesize_briefing(
    intelligence: MeetingIntelligence,
    output_path: Path,
    engine: str = "kokoro",
    voice: Optional[str] = None,
    speed: float = 1.0,
    custom_script: Optional[str] = None,
) -> tuple[float, str, str, str]:
    """Synthesize an Executive Audio Briefing from Stage 3 intelligence."""
    script = (custom_script or intelligence.briefing_script).strip()
    dur, used_engine, used_voice = await synthesize_text(
        script, output_path=output_path, engine=engine, voice=voice, speed=speed
    )
    return dur, used_engine, used_voice, script


async def synthesize_dialogue_replay(
    segments: list[SegmentDTO],
    output_path: Path,
    engine: str = "kokoro",
    speaker_voice_map: Optional[dict[str, str]] = None,
    max_turns: int = 16,
    speed: float = 1.0,
) -> tuple[float, str, str, str]:
    """Synthesize multi-speaker meeting turns with distinct voices per speaker."""
    if not segments:
        raise ValueError("Cannot synthesize dialogue replay for empty transcript.")

    selected = [s for s in segments if len(s.text.strip()) > 1][:max_turns]
    if not selected:
        raise ValueError("No spoken turns available for dialogue replay.")

    palette = (
        [v.id for v in KOKORO_VOICES]
        if engine != "edge"
        else ["en-US-AriaNeural", "en-US-GuyNeural", "en-US-AriaNeural", "en-US-GuyNeural"]
    )
    voice_map = dict(speaker_voice_map or {})
    unique_speakers = []
    for seg in selected:
        if seg.speaker_id not in unique_speakers:
            unique_speakers.append(seg.speaker_id)
    for idx, sid in enumerate(unique_speakers):
        if sid not in voice_map:
            voice_map[sid] = palette[idx % len(palette)]

    turn_files: list[Path] = []
    used_engine = engine
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for idx, seg in enumerate(selected):
            turn_wav = tmp_root / f"turn_{idx:03d}.wav"
            v = voice_map.get(seg.speaker_id, palette[0])
            _, used_engine, _ = await synthesize_text(
                seg.text,
                output_path=turn_wav,
                engine=used_engine,
                voice=v,
                speed=speed,
            )
            turn_files.append(turn_wav)

        target_sr = 24000 if used_engine == "kokoro" else 16000
        dur = await asyncio.to_thread(stitch_wavs, turn_files, output_path, 240, target_sr)

    transcript_preview = "\n".join(f"{s.speaker_name}: {s.text}" for s in selected)
    voice_summary = ", ".join(f"{k}={v}" for k, v in voice_map.items())
    return dur, used_engine, voice_summary[:120], transcript_preview
