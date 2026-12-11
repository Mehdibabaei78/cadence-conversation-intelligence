"""Application configuration and runtime settings persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


class RuntimePreferences(BaseModel):
    """Mutable runtime preferences persisted to data/settings.json."""

    whisper_model: Literal["tiny", "base", "small", "medium", "large-v3-turbo"] = "base"
    diarizer: Literal["sherpa", "pyannote", "acoustic_fallback"] = "sherpa"
    llm_provider: Literal["auto", "extractive", "local_llm", "openai_compatible"] = "auto"
    local_llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    hf_token: str = ""
    tts_engine: Literal["kokoro", "edge"] = "kokoro"
    tts_voice: str = "af_heart"


class Settings(BaseSettings):
    """Environment-backed application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="CADENCE_",
        env_file=str(PROJECT_ROOT / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Cadence Conversation Intelligence"
    device: str = "auto"
    whisper_model: str = "base"
    whisper_compute_type: str = "auto"
    diarizer: str = "sherpa"

    llm_provider: str = "auto"
    local_llm_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"
    hf_token: str = ""

    tts_engine: str = "kokoro"
    tts_voice: str = "af_heart"

    data_dir: Path = DATA_DIR
    ami_dir: Path = DATA_DIR / "ami"
    library_dir: Path = DATA_DIR / "library"
    media_dir: Path = DATA_DIR / "media"
    models_dir: Path = DATA_DIR / "models"
    exports_dir: Path = DATA_DIR / "exports"
    db_path: Path = DATA_DIR / "cadence.db"
    settings_file: Path = DATA_DIR / "settings.json"

    cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:3000",
    ]

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.ami_dir,
            self.ami_dir / "samples",
            self.library_dir,
            self.media_dir,
            self.media_dir / "uploads",
            self.media_dir / "tts",
            self.models_dir,
            self.models_dir / "diarization",
            self.models_dir / "tts",
            self.exports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def async_database_url(self) -> str:
        return f"sqlite+aiosqlite:///{self.db_path.as_posix()}"

    def load_runtime_preferences(self) -> RuntimePreferences:
        self.ensure_dirs()
        defaults = RuntimePreferences(
            whisper_model=self.whisper_model if self.whisper_model in {"tiny", "base", "small", "medium", "large-v3-turbo"} else "base",
            diarizer=self.diarizer if self.diarizer in {"sherpa", "pyannote", "acoustic_fallback"} else "sherpa",
            llm_provider=self.llm_provider if self.llm_provider in {"auto", "extractive", "local_llm", "openai_compatible"} else "auto",
            local_llm_model=self.local_llm_model,
            openai_api_key=self.openai_api_key,
            openai_base_url=self.openai_base_url,
            openai_model=self.openai_model,
            hf_token=self.hf_token,
            tts_engine=self.tts_engine if self.tts_engine in {"kokoro", "edge"} else "kokoro",
            tts_voice=self.tts_voice,
        )
        if self.settings_file.exists():
            try:
                raw = json.loads(self.settings_file.read_text(encoding="utf-8"))
                merged = {**defaults.model_dump(), **raw}
                return RuntimePreferences.model_validate(merged)
            except Exception:
                return defaults
        return defaults

    def save_runtime_preferences(self, prefs: RuntimePreferences) -> RuntimePreferences:
        self.ensure_dirs()
        self.settings_file.write_text(
            json.dumps(prefs.model_dump(), indent=2),
            encoding="utf-8",
        )
        return prefs


settings = Settings()
settings.ensure_dirs()
