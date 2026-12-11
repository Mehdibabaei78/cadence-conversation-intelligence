"""Unified multi-source Audio Library: AMI IHM/SDM, Persian Common Voice, Earnings22, LibriSpeech, MINDS-14, Built-in Demos, and Direct URL."""

from __future__ import annotations

import asyncio
import json
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np

from app.config import settings
from app.schemas.library import AudioSourceInfo, LibrarySampleDTO
from app.services.ami_corpus import (
    _decode_audio_bytes,
    fetch_ami_samples,
    list_cached_ami_samples,
)
from app.services.audio_utils import normalize_to_wav_16k_mono, save_wav_float32, stitch_wavs
from app.services.tts_engine import synthesize_text


AUDIO_SOURCES: list[AudioSourceInfo] = [
    AudioSourceInfo(
        id="ami_ihm",
        name_en="AMI Meeting Corpus (IHM)",
        name_fa="جلسات AMI (میکروفون هدست)",
        description_en="Real multi-speaker workplace design meetings with close-talking headset audio.",
        description_fa="جلسات واقعی طراحی محصول با میکروفون نزدیک و خط‌زمان دقیق گویندگان.",
        language="en",
        category="Meetings",
        supports_benchmark=True,
    ),
    AudioSourceInfo(
        id="ami_sdm",
        name_en="AMI Meeting Corpus (SDM)",
        name_fa="جلسات AMI (میکروفون اتاق / Far-field)",
        description_en="Challenging single distant room-microphone recordings from AMI meetings.",
        description_fa="ضبط با میکروفون مرکزی اتاق (چالش واقعی نویز و اکو در محیط جلسه).",
        language="en",
        category="Meetings (Noisy)",
        supports_benchmark=True,
    ),
    AudioSourceInfo(
        id="common_voice_fa",
        name_en="Common Voice Persian (FA)",
        name_fa="گفتار فارسی (Common Voice)",
        description_en="Real multi-speaker Persian sentences stitched into a conversational test clip.",
        description_fa="گفتار واقعی فارسی با گویندگان مختلف (مناسب تست گفتار به متن و تشخیص گوینده فارسی).",
        language="fa",
        category="Persian / فارسی",
        supports_benchmark=True,
    ),
    AudioSourceInfo(
        id="earnings22",
        name_en="Earnings-22 Financial Calls",
        name_fa="تماس‌های مالی Earnings-22",
        description_en="Corporate earnings conference call recordings with financial terminology.",
        description_fa="کنفرانس‌های مالی شرکتی واقعی با اصطلاحات تخصصی اقتصادی.",
        language="en",
        category="Finance",
        supports_benchmark=True,
    ),
    AudioSourceInfo(
        id="librispeech_clean",
        name_en="LibriSpeech Multi-Speaker",
        name_fa="کلام استودیویی LibriSpeech",
        description_en="Studio-quality multi-speaker English audio for clean ASR & diarization baselines.",
        description_fa="صدای باکیفیت استودیویی چندگوینده‌ای انگلیسی برای تست دقت پایه.",
        language="en",
        category="Clean Studio",
        supports_benchmark=True,
    ),
    AudioSourceInfo(
        id="minds14_en",
        name_en="MINDS-14 Support Calls",
        name_fa="تماس‌های پشتیبانی بانکی MINDS-14",
        description_en="Real customer banking & support voice queries across callers.",
        description_fa="پرسش‌های واقعی مشتریان در مرکز تماس بانکی و پشتیبانی.",
        language="en",
        category="Support Calls",
        supports_benchmark=True,
    ),
]


DEMO_SCRIPTS: dict[str, dict[str, Any]] = {
    "fa_product_meeting": {
        "title": "دموی جلسه محصول فارسی (هوش مصنوعی)",
        "language": "fa",
        "turns": [
            ("SPEAKER_00", "fa-IR-FaridNeural", "سلام به همگی. امروز باید درباره نسخه جدید دستیار هوشمندی مکالمه تصمیم بگیریم."),
            ("SPEAKER_01", "fa-IR-DilaraNeural", "بله، کاربران گفته‌اند رابط کاربری باید ساده‌تر شود و منابع صوتی متنوع‌تری برای تست داشته باشند."),
            ("SPEAKER_00", "fa-IR-FaridNeural", "موافقم. آیا اضافه کردن گفتار فارسی و تماس‌های مالی مشکل کارایی ایجاد نمی‌کند؟"),
            ("SPEAKER_01", "fa-IR-DilaraNeural", "خیر، با کش کردن وضعیت کارت گرافیک سرعت داشبورد بسیار بالا می‌ماند."),
            ("SPEAKER_00", "fa-IR-FaridNeural", "عالی، پس تصمیم گرفتیم امروز طراحی جدید را نهایی کنیم و حتماً تست کامل را انجام بده."),
            ("SPEAKER_01", "fa-IR-DilaraNeural", "حتماً، تا پایان امروز گزارش تست و نسخه آماده را ارسال می‌کنم."),
        ],
    },
    "fa_support_call": {
        "title": "دموی تماس پشتیبانی فنی فارسی",
        "language": "fa",
        "turns": [
            ("SPEAKER_00", "fa-IR-DilaraNeural", "سلام، من در اتصال کلید API مدل زبانی به خطای امنیتی برخورد می‌کنم."),
            ("SPEAKER_01", "fa-IR-FaridNeural", "سلام. لطفاً بررسی کنید که دامنه سرویس در تنظیمات VPN یا پروکسی شما مسدود نشده باشد."),
            ("SPEAKER_00", "fa-IR-DilaraNeural", "بله، وقتی VPN فعال است اتصال قطع می‌شود. آیا می‌توانم از حالت آفلاین استفاده کنم؟"),
            ("SPEAKER_01", "fa-IR-FaridNeural", "بله، سیستم به‌صورت خودکار روی موتور آفلاین سوئیچ می‌کند تا تحلیل مکالمه متوقف نشود."),
            ("SPEAKER_00", "fa-IR-DilaraNeural", "خیلی خوب، حتماً مستندات تست اتصال را هم در بخش تنظیمات بررسی می‌کنم."),
        ],
    },
    "en_sprint_planning": {
        "title": "Demo: Product Sprint Planning (EN)",
        "language": "en",
        "turns": [
            ("SPEAKER_00", "en-US-GuyNeural", "Welcome everyone. Let's review our Q4 milestone for the Conversation Intelligence platform."),
            ("SPEAKER_01", "en-US-AriaNeural", "We improved GPU transcription speed, and now we need to simplify the workspace layout for new users."),
            ("SPEAKER_00", "en-US-GuyNeural", "Should we add Persian Common Voice and Earnings22 calls directly into the audio library?"),
            ("SPEAKER_01", "en-US-AriaNeural", "Yes, we agreed on adding multi-source audio presets so anyone can benchmark ASR and diarization in one click."),
            ("SPEAKER_00", "en-US-GuyNeural", "Great decision. Please prepare the updated benchmark report and verify WebSocket streaming before Friday."),
        ],
    },
}


def _library_dir() -> Path:
    d = settings.library_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_audio_sources() -> list[AudioSourceInfo]:
    return AUDIO_SOURCES


def _ami_to_library_dto(ami_meta: dict[str, Any]) -> LibrarySampleDTO:
    wav_path = Path(ami_meta["wav_path"])
    subset = str(ami_meta.get("subset", "ihm")).lower()
    source_id = "ami_sdm" if subset == "sdm" else "ami_ihm"
    mid = str(ami_meta["ami_meeting_id"])
    return LibrarySampleDTO(
        sample_id=f"{source_id}__{mid}",
        source_id=source_id,
        title=f"AMI {mid} ({subset.upper()})",
        language="en",
        duration_sec=float(ami_meta["duration_sec"]),
        speaker_count=len(ami_meta.get("speakers", [])),
        speakers=list(ami_meta.get("speakers", [])),
        turn_count=len(ami_meta.get("turns", [])),
        audio_url=f"/ami-media/{wav_path.name}",
        has_ground_truth=bool(ami_meta.get("turns") and ami_meta.get("reference_text")),
        preview_text=str(ami_meta.get("reference_text", ""))[:220],
    )


def list_all_library_samples() -> list[LibrarySampleDTO]:
    items: list[LibrarySampleDTO] = []

    # 1. Existing AMI samples
    ami_dir = settings.ami_dir / "samples"
    if ami_dir.exists():
        for meta_file in sorted(ami_dir.glob("*.json")):
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if Path(meta["wav_path"]).exists():
                    items.append(_ami_to_library_dto(meta))
            except Exception:
                continue

    # 2. Multi-source library samples
    for meta_file in sorted(_library_dir().glob("*.json"), reverse=True):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            wav_path = Path(meta["wav_path"])
            if not wav_path.exists():
                continue
            items.append(
                LibrarySampleDTO(
                    sample_id=meta["sample_id"],
                    source_id=meta["source_id"],
                    title=meta["title"],
                    language=meta.get("language", "en"),
                    duration_sec=float(meta["duration_sec"]),
                    speaker_count=len(meta.get("speakers", [])),
                    speakers=list(meta.get("speakers", [])),
                    turn_count=len(meta.get("turns", [])),
                    audio_url=f"/library-media/{wav_path.name}",
                    has_ground_truth=bool(meta.get("turns") and meta.get("reference_text")),
                    preview_text=str(meta.get("reference_text", ""))[:220],
                )
            )
        except Exception:
            continue

    return items


def get_library_bundle(sample_id: str) -> dict[str, Any]:
    """Retrieve full metadata, wav_path, turns, and reference_text for any library or AMI sample."""
    # Check library dir directly
    direct = _library_dir() / f"{sample_id}.json"
    if direct.exists():
        return json.loads(direct.read_text(encoding="utf-8"))

    # Check AMI format "<source_id>__<ami_id>" or raw "<ami_id>"
    if "__" in sample_id:
        src, mid = sample_id.split("__", 1)
        subset = "sdm" if src == "ami_sdm" else "ihm"
        ami_meta = settings.ami_dir / "samples" / f"{mid}_{subset}.json"
        if ami_meta.exists():
            meta = json.loads(ami_meta.read_text(encoding="utf-8"))
            meta["sample_id"] = sample_id
            meta["source_id"] = src
            meta["title"] = f"AMI {mid} ({subset.upper()})"
            meta["language"] = "en"
            return meta

    # Fallback: match raw AMI meeting ID
    for cand in sorted((settings.ami_dir / "samples").glob(f"{sample_id}_*.json")):
        meta = json.loads(cand.read_text(encoding="utf-8"))
        subset = meta.get("subset", "ihm")
        meta["sample_id"] = f"ami_{subset}__{meta['ami_meeting_id']}"
        meta["source_id"] = f"ami_{subset}"
        meta["title"] = f"AMI {meta['ami_meeting_id']} ({subset.upper()})"
        meta["language"] = "en"
        return meta

    raise FileNotFoundError(f"Audio sample '{sample_id}' not found.")


def _assemble_utterances_to_sample(
    sample_id: str,
    source_id: str,
    title: str,
    language: str,
    utterances: list[dict[str, Any]],
    pause_sec: float = 0.35,
) -> LibrarySampleDTO:
    sr = 16000
    cursor = 0.25
    turns: list[dict[str, Any]] = []
    chunks: list[np.ndarray] = [np.zeros(int(cursor * sr), dtype=np.float32)]
    pause_arr = np.zeros(int(pause_sec * sr), dtype=np.float32)

    for idx, utt in enumerate(utterances):
        audio_np: np.ndarray = utt["audio"]
        dur = len(audio_np) / sr
        if dur < 0.2:
            continue
        if idx > 0:
            chunks.append(pause_arr)
            cursor += pause_sec
        chunks.append(audio_np)
        turns.append(
            {
                "start": round(cursor, 3),
                "end": round(cursor + dur, 3),
                "speaker": str(utt["speaker"]),
                "text": str(utt["text"]),
            }
        )
        cursor += dur

    merged = np.concatenate(chunks) if chunks else np.zeros(sr, dtype=np.float32)
    peak = float(np.max(np.abs(merged))) if len(merged) > 0 else 1.0
    if peak > 0.95:
        merged = merged * (0.92 / peak)

    wav_path = _library_dir() / f"{sample_id}.wav"
    duration_sec = save_wav_float32(merged, wav_path, sr)
    speakers = sorted({t["speaker"] for t in turns})
    ref_text = " ".join(t["text"] for t in turns).strip()

    bundle = {
        "sample_id": sample_id,
        "source_id": source_id,
        "title": title,
        "language": language,
        "wav_path": str(wav_path),
        "duration_sec": round(duration_sec, 3),
        "speakers": speakers,
        "turns": turns,
        "reference_text": ref_text,
    }
    (_library_dir() / f"{sample_id}.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    return LibrarySampleDTO(
        sample_id=sample_id,
        source_id=source_id,
        title=title,
        language=language,
        duration_sec=round(duration_sec, 3),
        speaker_count=len(speakers),
        speakers=speakers,
        turn_count=len(turns),
        audio_url=f"/library-media/{wav_path.name}",
        has_ground_truth=bool(turns and ref_text),
        preview_text=ref_text[:220],
    )


def _download_rows_audio(
    rows: list[dict[str, Any]],
    text_key: str,
    speaker_fn: Any,
    clip_seconds: int,
    max_items: int = 12,
) -> list[dict[str, Any]]:
    def _one(item: dict[str, Any]) -> Optional[dict[str, Any]]:
        try:
            row = item["row"]
            txt = str(row.get(text_key, "")).strip()
            audio_entries = row.get("audio") or []
            if not txt or not audio_entries or "src" not in audio_entries[0]:
                return None
            with httpx.Client(timeout=25.0, follow_redirects=True) as c:
                ar = c.get(audio_entries[0]["src"])
                if ar.status_code != 200:
                    return None
                audio_np, sr = _decode_audio_bytes(ar.content)
            return {
                "audio": audio_np,
                "sr": sr,
                "text": txt,
                "speaker": str(speaker_fn(row)),
            }
        except Exception:
            return None

    selected = rows[:max_items]
    with ThreadPoolExecutor(max_workers=6) as pool:
        decoded = [u for u in pool.map(_one, selected) if u is not None]

    out: list[dict[str, Any]] = []
    acc_dur = 0.0
    for u in decoded:
        out.append(u)
        acc_dur += len(u["audio"]) / 16000.0
        if acc_dur >= clip_seconds and len(out) >= 4:
            break
    return out


def fetch_source_samples(
    source_id: str,
    count: int = 1,
    clip_seconds: int = 45,
) -> list[LibrarySampleDTO]:
    """Fetch real audio samples from any supported HuggingFace dataset source."""
    if source_id in {"ami_ihm", "ami_sdm"}:
        subset = "sdm" if source_id == "ami_sdm" else "ihm"
        ami_list = fetch_ami_samples(count=count, subset=subset, split="test", clip_seconds=clip_seconds)
        return [
            LibrarySampleDTO(
                sample_id=f"{source_id}__{s.ami_meeting_id}",
                source_id=source_id,
                title=f"AMI {s.ami_meeting_id} ({subset.upper()})",
                language="en",
                duration_sec=s.duration_sec,
                speaker_count=s.speaker_count,
                speakers=s.speakers,
                turn_count=s.utterance_count,
                audio_url=s.audio_url,
                has_ground_truth=s.has_reference_transcript,
                preview_text=s.preview_text,
            )
            for s in ami_list
        ]

    dataset_map = {
        "common_voice_fa": (
            "hezarai/common-voice-13-fa",
            "default",
            "test",
            "fa",
            "sentence",
            lambda r: f"FA_{str(r.get('client_id', 'spk'))[:6]}",
            "گفتار واقعی فارسی (Common Voice)",
        ),
        "earnings22": (
            "distil-whisper/earnings22",
            "chunked",
            "test",
            "en",
            "transcription",
            lambda r: f"EXEC_{str(r.get('file_id', 'call'))[:6]}",
            "Earnings-22 Financial Call",
        ),
        "librispeech_clean": (
            "openslr/librispeech_asr",
            "clean",
            "test",
            "en",
            "text",
            lambda r: f"SPK_{r.get('speaker_id', '0')}",
            "LibriSpeech Multi-Speaker",
        ),
        "minds14_en": (
            "PolyAI/minds14",
            "en-US",
            "train",
            "en",
            "transcription",
            lambda r: f"CALLER_{r.get('intent_class', '0')}",
            "MINDS-14 Support Calls",
        ),
    }
    if source_id not in dataset_map:
        raise ValueError(f"Unknown audio source: {source_id}")

    ds_name, cfg, split, lang, txt_key, spk_fn, base_title = dataset_map[source_id]
    results: list[LibrarySampleDTO] = []

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for i in range(count):
            offset = random.randint(0, 200) if i > 0 else random.choice([0, 20, 45, 80])
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset={ds_name}&config={cfg}&split={split}&offset={offset}&length=16"
            )
            resp = client.get(url)
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            utts = _download_rows_audio(rows, txt_key, spk_fn, clip_seconds=clip_seconds, max_items=12)
            if not utts:
                continue

            # Remap raw speaker IDs cleanly to SPEAKER_00..N
            spk_map: dict[str, str] = {}
            for u in utts:
                raw_s = u["speaker"]
                if raw_s not in spk_map:
                    spk_map[raw_s] = f"SPEAKER_{len(spk_map):02d}"
                u["speaker"] = spk_map[raw_s]

            uid = f"{source_id}_{offset}_{len(utts)}"
            dto = _assemble_utterances_to_sample(
                sample_id=uid,
                source_id=source_id,
                title=f"{base_title} #{offset}",
                language=lang,
                utterances=utts,
            )
            results.append(dto)

    return results


async def generate_builtin_demo(preset: str) -> LibrarySampleDTO:
    """Synthesize a clean multi-speaker Persian or English conversation demo with exact ground truth."""
    if preset not in DEMO_SCRIPTS:
        raise ValueError(f"Unknown demo preset: {preset}")

    spec = DEMO_SCRIPTS[preset]
    sample_id = f"demo__{preset}"
    sr = 16000
    turn_files: list[Path] = []
    turns: list[dict[str, Any]] = []
    cursor = 0.25

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, (spk, voice, text) in enumerate(spec["turns"]):
            turn_wav = tmp / f"turn_{idx:02d}.wav"
            dur, _, _ = await synthesize_text(text, output_path=turn_wav, engine="edge", voice=voice, speed=1.0)
            norm_wav = tmp / f"turn_{idx:02d}_16k.wav"
            dur_16k = await asyncio.to_thread(normalize_to_wav_16k_mono, turn_wav, norm_wav)
            turn_files.append(norm_wav)
            turns.append(
                {
                    "start": round(cursor, 3),
                    "end": round(cursor + dur_16k, 3),
                    "speaker": spk,
                    "text": text,
                }
            )
            cursor += dur_16k + 0.28

        wav_path = _library_dir() / f"{sample_id}.wav"
        total_dur = await asyncio.to_thread(stitch_wavs, turn_files, wav_path, 280, sr)

    speakers = sorted({t["speaker"] for t in turns})
    ref_text = " ".join(t["text"] for t in turns)
    bundle = {
        "sample_id": sample_id,
        "source_id": "demo",
        "title": spec["title"],
        "language": spec["language"],
        "wav_path": str(wav_path),
        "duration_sec": round(total_dur, 3),
        "speakers": speakers,
        "turns": turns,
        "reference_text": ref_text,
    }
    (_library_dir() / f"{sample_id}.json").write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")

    return LibrarySampleDTO(
        sample_id=sample_id,
        source_id="demo",
        title=spec["title"],
        language=spec["language"],
        duration_sec=round(total_dur, 3),
        speaker_count=len(speakers),
        speakers=speakers,
        turn_count=len(turns),
        audio_url=f"/library-media/{wav_path.name}",
        has_ground_truth=True,
        preview_text=ref_text[:220],
    )


async def download_audio_url_to_wav(url: str, output_wav: Path) -> float:
    """Download an audio URL safely (max 35 MB) and normalize to 16kHz mono WAV."""
    max_bytes = 35 * 1024 * 1024
    suffix = Path(url.split("?")[0]).suffix or ".mp3"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        raw_path = Path(tmp.name)

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=60.0) as client:
            async with client.stream("GET", url) as resp:
                resp.raise_for_status()
                written = 0
                with raw_path.open("wb") as f:
                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 128):
                        written += len(chunk)
                        if written > max_bytes:
                            raise ValueError("Audio file exceeds 35 MB URL import limit.")
                        f.write(chunk)
        return await asyncio.to_thread(normalize_to_wav_16k_mono, raw_path, output_wav)
    finally:
        raw_path.unlink(missing_ok=True)
