"""AMI Meeting Corpus streaming connector & local sample pack manager."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
import soundfile as sf

from app.config import settings
from app.schemas.ami import AmiGroundTruthTurn, AmiSampleDTO
from app.services.audio_utils import save_wav_float32


def _samples_dir() -> Path:
    d = settings.ami_dir / "samples"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _decode_audio_bytes(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = np.mean(data, axis=1)
    if sr != 16000 and len(data) > 0:
        import math
        from scipy.signal import resample_poly

        g = math.gcd(sr, 16000)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
        sr = 16000
    return data.astype(np.float32), int(sr)


def _decode_hf_audio(audio_obj: dict[str, Any]) -> tuple[np.ndarray, int]:
    """Decode HF Audio(decode=False) bytes/path robustly on Windows using soundfile."""
    raw_bytes = audio_obj.get("bytes")
    if raw_bytes:
        return _decode_audio_bytes(raw_bytes)
    if audio_obj.get("path"):
        data, sr = sf.read(str(audio_obj["path"]), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = np.mean(data, axis=1)
        return data.astype(np.float32), int(sr)
    raise ValueError("HF audio entry contains neither bytes nor path.")


def _sample_meta_path(ami_meeting_id: str, subset: str) -> Path:
    return _samples_dir() / f"{ami_meeting_id}_{subset}.json"


def _sample_wav_path(ami_meeting_id: str, subset: str) -> Path:
    return _samples_dir() / f"{ami_meeting_id}_{subset}.wav"


def list_cached_ami_samples() -> list[AmiSampleDTO]:
    """Return all cached AMI meeting clips with ground-truth metadata."""
    out: list[AmiSampleDTO] = []
    for meta_file in sorted(_samples_dir().glob("*.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            wav_path = Path(meta["wav_path"])
            if not wav_path.exists():
                continue
            out.append(
                AmiSampleDTO(
                    ami_meeting_id=meta["ami_meeting_id"],
                    subset=meta["subset"],
                    split=meta["split"],
                    duration_sec=meta["duration_sec"],
                    speaker_count=len(meta["speakers"]),
                    speakers=meta["speakers"],
                    utterance_count=len(meta.get("turns", [])),
                    audio_url=f"/ami-media/{wav_path.name}",
                    cached=True,
                    has_reference_transcript=bool(meta.get("reference_text", "").strip()),
                    preview_text=meta.get("reference_text", "")[:220],
                )
            )
        except Exception:
            continue
    return out


def get_cached_ami_bundle(ami_meeting_id: str, subset: Optional[str] = None) -> dict[str, Any]:
    """Load full cached AMI metadata + ground truth turns + reference transcript."""
    candidates = (
        [_sample_meta_path(ami_meeting_id, subset)]
        if subset
        else sorted(_samples_dir().glob(f"{ami_meeting_id}_*.json"))
    )
    for c in candidates:
        if c.exists():
            return json.loads(c.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"AMI sample '{ami_meeting_id}' not found in local cache.")


def _fetch_via_datasets_server(
    count: int,
    subset: str,
    split: str,
    clip_seconds: int,
    meeting_ids: Optional[list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """
    Fast, concurrent AMI fetcher using HuggingFace datasets-server /rows API.
    Samples across distinct offset strides so multiple real AMI meetings are discovered cleanly.
    """
    from concurrent.futures import ThreadPoolExecutor

    wanted = set(meeting_ids) if meeting_ids else None
    grouped: dict[str, list[dict[str, Any]]] = {}

    offsets = [0, 1200, 2600, 4200, 6000, 8000] if not wanted else list(range(0, 12000, 200))

    def _download_utt(row: dict[str, Any]) -> Optional[dict[str, Any]]:
        try:
            txt = str(row["text"]).strip()
            if not txt:
                return None
            audio_entries = row.get("audio") or []
            if not audio_entries or "src" not in audio_entries[0]:
                return None
            with httpx.Client(timeout=25.0, follow_redirects=True) as c:
                ar = c.get(audio_entries[0]["src"])
                if ar.status_code != 200:
                    return None
                audio_np, sr = _decode_audio_bytes(ar.content)
            return {
                "begin_time": float(row["begin_time"]),
                "end_time": float(row["end_time"]),
                "speaker_id": str(row["speaker_id"]),
                "text": txt,
                "audio": audio_np,
                "sr": sr,
            }
        except Exception:
            return None

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for base_offset in offsets:
            if len(grouped) >= (len(wanted) if wanted else count):
                break

            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset=edinburghcstr/ami&config={subset}&split={split}&offset={base_offset}&length=80"
            )
            try:
                resp = client.get(url)
                resp.raise_for_status()
                rows = resp.json().get("rows", [])
            except Exception:
                continue
            if not rows:
                break

            by_mid: dict[str, list[dict[str, Any]]] = {}
            for item in rows:
                row = item["row"]
                mid = str(row["meeting_id"])
                if wanted and mid not in wanted:
                    continue
                if mid in grouped:
                    continue
                by_mid.setdefault(mid, []).append(row)

            candidates = sorted(
                by_mid.items(),
                key=lambda kv: (len({r["speaker_id"] for r in kv[1]}), len(kv[1])),
                reverse=True,
            )
            for mid, m_rows in candidates:
                if len(grouped) >= (len(wanted) if wanted else count):
                    break
                chosen_rows: list[dict[str, Any]] = []
                est_dur = 0.0
                for r in m_rows:
                    if not str(r.get("text", "")).strip():
                        continue
                    chosen_rows.append(r)
                    est_dur += max(0.5, float(r["end_time"]) - float(r["begin_time"]))
                    if est_dur >= clip_seconds and len(chosen_rows) >= 12:
                        break
                    if len(chosen_rows) >= 28:
                        break

                if len(chosen_rows) < 6:
                    continue

                with ThreadPoolExecutor(max_workers=8) as pool:
                    decoded = [u for u in pool.map(_download_utt, chosen_rows) if u is not None]
                if decoded:
                    grouped[mid] = decoded
    return grouped


def _fetch_via_hf_streaming(
    count: int,
    subset: str,
    split: str,
    clip_seconds: int,
    meeting_ids: Optional[list[str]],
) -> dict[str, list[dict[str, Any]]]:
    from datasets import Audio, load_dataset

    utt_ds = load_dataset("edinburghcstr/ami", subset, split=split, streaming=True)
    utt_ds = utt_ds.cast_column("audio", Audio(decode=False))

    wanted_ids = set(meeting_ids) if meeting_ids else None
    grouped: dict[str, list[dict[str, Any]]] = {}
    target_meetings = len(wanted_ids) if wanted_ids else count

    for row in utt_ds:
        mid = str(row["meeting_id"])
        if wanted_ids and mid not in wanted_ids:
            continue
        if mid not in grouped:
            if len(grouped) >= target_meetings and all(len(v) >= 22 for v in grouped.values()):
                break
            grouped[mid] = []

        existing = grouped[mid]
        if existing:
            span = float(row["end_time"]) - float(existing[0]["begin_time"])
            if span > clip_seconds + 30 and len(existing) >= 18:
                if len(grouped) >= target_meetings and all(len(v) >= 18 for v in grouped.values()):
                    break
                continue

        audio_np, sr = _decode_hf_audio(row["audio"])
        grouped[mid].append(
            {
                "begin_time": float(row["begin_time"]),
                "end_time": float(row["end_time"]),
                "speaker_id": str(row["speaker_id"]),
                "text": str(row["text"]).strip(),
                "audio": audio_np,
                "sr": sr,
            }
        )
    return grouped


def fetch_ami_samples(
    count: int = 3,
    subset: str = "ihm",
    split: str = "test",
    clip_seconds: int = 90,
    meeting_ids: Optional[list[str]] = None,
) -> list[AmiSampleDTO]:
    """
    Stream real AMI Meeting Corpus recordings (`edinburghcstr/ami`) and assemble
    timeline-accurate multi-speaker audio mixes with exact ground-truth RTTM turns
    and verbatim reference transcripts.
    """
    try:
        grouped = _fetch_via_datasets_server(count, subset, split, clip_seconds, meeting_ids)
    except Exception:
        grouped = {}

    if not grouped:
        grouped = _fetch_via_hf_streaming(count, subset, split, clip_seconds, meeting_ids)

    results: list[AmiSampleDTO] = []
    sr = 16000

    for mid, utts in list(grouped.items())[:count]:
        utts.sort(key=lambda u: u["begin_time"])
        if not utts:
            continue

        turns: list[AmiGroundTruthTurn] = []
        ref_texts: list[str] = []

        # Timeline-accurate multi-speaker assembly preserving natural overlaps & compact pauses
        cursor = 0.25
        prev_orig_end = utts[0]["begin_time"]
        placed: list[tuple[float, float, dict[str, Any]]] = []
        for u in utts:
            gap = u["begin_time"] - prev_orig_end
            if gap < 0:
                cursor = max(0.0, cursor + max(-0.35, gap))
            else:
                cursor += min(gap, 0.5)
            dur_u = len(u["audio"]) / sr
            if cursor + dur_u > clip_seconds and len(placed) >= 8:
                break
            placed.append((cursor, cursor + dur_u, u))
            prev_orig_end = max(prev_orig_end, u["end_time"])
            cursor = cursor + dur_u

        total_dur = max((e for _, e, _ in placed), default=1.0) + 0.35
        clip_audio = np.zeros(int(total_dur * sr), dtype=np.float32)
        for s_t, e_t, u in placed:
            idx_s = int(s_t * sr)
            chunk = u["audio"]
            end_idx = min(len(clip_audio), idx_s + len(chunk))
            clip_audio[idx_s:end_idx] += chunk[: end_idx - idx_s]
            turns.append(
                AmiGroundTruthTurn(
                    start=round(s_t, 3),
                    end=round(e_t, 3),
                    speaker=u["speaker_id"],
                    text=u["text"],
                )
            )
            ref_texts.append(u["text"])

        peak = float(np.max(np.abs(clip_audio))) if len(clip_audio) > 0 else 1.0
        if peak > 0.95:
            clip_audio = clip_audio * (0.92 / peak)

        wav_path = _sample_wav_path(mid, subset)
        duration_sec = save_wav_float32(clip_audio, wav_path, sr)
        speakers = sorted({t.speaker for t in turns})
        reference_text = " ".join(ref_texts).strip()

        bundle = {
            "ami_meeting_id": mid,
            "subset": subset,
            "split": split,
            "wav_path": str(wav_path),
            "duration_sec": round(duration_sec, 3),
            "speakers": speakers,
            "turns": [t.model_dump() for t in turns],
            "reference_text": reference_text,
        }
        _sample_meta_path(mid, subset).write_text(json.dumps(bundle, indent=2), encoding="utf-8")

        results.append(
            AmiSampleDTO(
                ami_meeting_id=mid,
                subset=subset,
                split=split,
                duration_sec=round(duration_sec, 3),
                speaker_count=len(speakers),
                speakers=speakers,
                utterance_count=len(turns),
                audio_url=f"/ami-media/{wav_path.name}",
                cached=True,
                has_reference_transcript=bool(reference_text),
                preview_text=reference_text[:220],
            )
        )

    return results
