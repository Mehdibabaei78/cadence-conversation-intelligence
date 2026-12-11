"""Lazy model registry, ONNX auto-downloader, and RTX 4070 VRAM lifecycle manager."""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import httpx

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


def _register_cuda_dll_dirs() -> None:
    """Register pip-installed or local conda NVIDIA CUDA/cuDNN DLL folders on Windows."""
    if os.name != "nt":
        return
    candidates = list((Path(sys.prefix) / "Lib" / "site-packages" / "nvidia").glob("*/bin"))
    # Also check user's existing CUDA 12 conda torch/lib if present
    conda_envs = Path.home() / "anaconda3" / "envs"
    if conda_envs.exists():
        for torch_lib in conda_envs.glob("*/Lib/site-packages/torch/lib"):
            if (torch_lib / "cublas64_12.dll").exists():
                candidates.append(torch_lib)

    for bin_dir in candidates:
        if bin_dir.is_dir():
            bin_str = str(bin_dir)
            try:
                os.add_dll_directory(bin_str)
            except OSError:
                pass
            if bin_str not in os.environ.get("PATH", ""):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


_register_cuda_dll_dirs()

from app.config import settings

DIARIZATION_SEG_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
)
DIARIZATION_EMB_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_CAM++_LM.onnx"
)
KOKORO_BUNDLE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "tts-models/kokoro-int8-en-v0_19.tar.bz2"
)


def _download_with_retries(url: str, dest: Path, retries: int = 4, timeout: float = 120.0) -> Path:
    """Download a binary file atomically using chunked IPv4 streaming and retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            with httpx.Client(follow_redirects=True, timeout=timeout) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            if chunk:
                                f.write(chunk)
            if tmp.stat().st_size == 0:
                raise RuntimeError("Downloaded file was 0 bytes")
            tmp.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


class ModelManager:
    """Thread-safe lazy loader for ASR, Diarization, Embeddings, TTS, and Local LLM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._whisper_models: dict[str, Any] = {}
        self._speaker_extractor: Any = None
        self._kokoro: Any = None
        self._llm_bundle: Optional[tuple[str, Any, Any]] = None
        self._gpu_cache: Optional[tuple[float, tuple[Optional[str], float, float]]] = None

    def resolve_device(self) -> tuple[str, str]:
        """Determine optimal device and compute type for faster-whisper."""
        pref = settings.device.lower()
        ct2_cuda = False
        try:
            import ctranslate2

            ct2_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            ct2_cuda = False
        torch_cuda = bool(torch is not None and torch.cuda.is_available())
        use_cuda = pref == "cuda" or (pref == "auto" and (ct2_cuda or torch_cuda))
        if use_cuda:
            compute = settings.whisper_compute_type
            if compute == "auto":
                compute = "float16"
            return "cuda", compute
        compute = settings.whisper_compute_type
        if compute == "auto":
            compute = "int8"
        return "cpu", compute

    def get_whisper(self, model_size: str = "base") -> Any:
        with self._lock:
            if model_size in self._whisper_models:
                return self._whisper_models[model_size]
            # Keep at most 2 whisper models loaded to protect 8 GB VRAM
            if len(self._whisper_models) >= 2:
                oldest = next(iter(self._whisper_models))
                del self._whisper_models[oldest]
                self.release_vram()

            from faster_whisper import WhisperModel

            device, compute_type = self.resolve_device()
            try:
                model = WhisperModel(model_size, device=device, compute_type=compute_type)
            except Exception:
                if device == "cuda":
                    model = WhisperModel(model_size, device="cpu", compute_type="int8")
                else:
                    raise
            self._whisper_models[model_size] = model
            return model

    def ensure_diarization_models(self) -> tuple[Path, Path]:
        """Ensure sherpa-onnx segmentation + WeSpeaker CAM++ embedding models exist locally."""
        diar_dir = settings.models_dir / "diarization"
        seg_model = diar_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
        emb_model = diar_dir / "wespeaker_en_voxceleb_CAM++_LM.onnx"

        if not seg_model.exists():
            archive_path = diar_dir / "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
            _download_with_retries(DIARIZATION_SEG_URL, archive_path)
            with tarfile.open(archive_path, "r:bz2") as tar:
                tar.extractall(diar_dir)
            archive_path.unlink(missing_ok=True)

        if not emb_model.exists():
            _download_with_retries(DIARIZATION_EMB_URL, emb_model)

        return seg_model, emb_model

    def get_speaker_extractor(self) -> Any:
        """Lazy load sherpa-onnx SpeakerEmbeddingExtractor for online Stage 4 tracking."""
        with self._lock:
            if self._speaker_extractor is not None:
                return self._speaker_extractor
            import sherpa_onnx

            _, emb_model = self.ensure_diarization_models()
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(emb_model),
                num_threads=4,
                provider="cpu",
            )
            self._speaker_extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            return self._speaker_extractor

    def ensure_kokoro_models(self) -> Path:
        tts_dir = settings.models_dir / "tts"
        kokoro_dir = tts_dir / "kokoro-int8-en-v0_19"
        model_path = kokoro_dir / "model.int8.onnx"
        if not model_path.exists():
            archive_path = tts_dir / "kokoro-int8-en-v0_19.tar.bz2"
            _download_with_retries(KOKORO_BUNDLE_URL, archive_path, timeout=240.0)
            with tarfile.open(archive_path, "r:bz2") as tar:
                tar.extractall(tts_dir)
            archive_path.unlink(missing_ok=True)
        return kokoro_dir

    def get_kokoro(self) -> Any:
        with self._lock:
            if self._kokoro is not None:
                return self._kokoro
            import sherpa_onnx

            kokoro_dir = self.ensure_kokoro_models()
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                        model=str(kokoro_dir / "model.int8.onnx"),
                        voices=str(kokoro_dir / "voices.bin"),
                        tokens=str(kokoro_dir / "tokens.txt"),
                        data_dir=str(kokoro_dir / "espeak-ng-data"),
                    ),
                    num_threads=4,
                    provider="cpu",
                ),
                max_num_sentences=2,
            )
            self._kokoro = sherpa_onnx.OfflineTts(cfg)
            return self._kokoro

    def get_local_llm(self, model_name: str) -> tuple[Any, Any]:
        """Load local HuggingFace causal LM (e.g., Qwen2.5-1.5B-Instruct) with VRAM protection."""
        with self._lock:
            if self._llm_bundle is not None and self._llm_bundle[0] == model_name:
                return self._llm_bundle[1], self._llm_bundle[2]

            # Free other GPU allocations before loading local LLM
            self._whisper_models.clear()
            self.release_vram()

            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self._llm_bundle = (model_name, tokenizer, model)
            return tokenizer, model

    def unload_llm(self) -> None:
        with self._lock:
            if self._llm_bundle is not None:
                self._llm_bundle = None
        self.release_vram()

    def release_vram(self) -> None:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def preload_onnx_assets(self) -> dict[str, bool]:
        seg, emb = self.ensure_diarization_models()
        kokoro_dir = self.ensure_kokoro_models()
        return {
            "diarization_segmentation": seg.exists(),
            "diarization_embedding": emb.exists(),
            "kokoro_model": (kokoro_dir / "model.int8.onnx").exists(),
            "kokoro_voices": (kokoro_dir / "voices.bin").exists(),
        }

    def get_system_telemetry(self) -> dict[str, Any]:
        torch_cuda = bool(torch is not None and torch.cuda.is_available())
        ct2_cuda = False
        try:
            import ctranslate2

            ct2_cuda = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            ct2_cuda = False

        cuda_ok = torch_cuda or ct2_cuda
        gpu_name = torch.cuda.get_device_name(0) if torch_cuda else None
        vram_total_mb = 0.0
        vram_allocated_mb = 0.0
        if torch_cuda:
            props = torch.cuda.get_device_properties(0)
            vram_total_mb = round(props.total_memory / (1024 * 1024), 1)
            vram_allocated_mb = round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1)
        elif ct2_cuda:
            now = time.monotonic()
            if self._gpu_cache and (now - self._gpu_cache[0]) < 15.0:
                gpu_name, vram_total_mb, vram_allocated_mb = self._gpu_cache[1]
            else:
                try:
                    out = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=name,memory.total,memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        timeout=3,
                    ).strip()
                    if out:
                        parts = [p.strip() for p in out.splitlines()[0].split(",")]
                        gpu_name = parts[0]
                        vram_total_mb = float(parts[1])
                        vram_allocated_mb = float(parts[2])
                except Exception:
                    gpu_name = "NVIDIA CUDA GPU"
                self._gpu_cache = (now, (gpu_name, vram_total_mb, vram_allocated_mb))

        diar_dir = settings.models_dir / "diarization"
        tts_dir = settings.models_dir / "tts"
        disk = shutil.disk_usage(settings.data_dir)
        ffmpeg_ok = shutil.which("ffmpeg") is not None

        return {
            "status": "ok",
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_total_mb": vram_total_mb,
            "vram_allocated_mb": vram_allocated_mb,
            "ffmpeg_available": ffmpeg_ok,
            "loaded_whisper_models": list(self._whisper_models.keys()),
            "loaded_llm": self._llm_bundle[0] if self._llm_bundle else None,
            "assets_ready": {
                "diarization": (diar_dir / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx").exists()
                and (diar_dir / "wespeaker_en_voxceleb_CAM++_LM.onnx").exists(),
                "kokoro_tts": (tts_dir / "kokoro-int8-en-v0_19" / "model.int8.onnx").exists()
                and (tts_dir / "kokoro-int8-en-v0_19" / "voices.bin").exists(),
            },
            "disk_free_gb": round(disk.free / (1024**3), 2),
        }


model_manager = ModelManager()
