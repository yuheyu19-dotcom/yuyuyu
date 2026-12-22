"""Persistent application configuration."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
CONFIG_FILE = PROJECT_ROOT / "config.json"


def is_loopback_url(url: str) -> bool:
    """Only loopback hosts can bypass the user's network proxy for local inference."""
    try:
        return urlsplit(url).hostname in ("127.0.0.1", "localhost", "::1")
    except ValueError:
        return False


def _default_models_dir() -> str:
    """Keep fresh installs portable. Saved model locations always take priority."""
    return str(PROJECT_ROOT / "models")


def _default_data_dir() -> str:
    """Keep meeting text in a local directory unless another path is chosen."""
    return str(PROJECT_ROOT / "data" / "meetings")


@dataclass
class AppConfig:
    """User-configurable settings persisted to config.json."""

    # Storage paths
    models_dir: str = ""
    data_dir: str = ""

    # Recording preferences
    record_mode: str = "dual"  # "dual" | "mic" | "system"
    mic_device_index: int = -1  # -1 = system default
    loopback_device_index: int = -1  # -1 = system default
    my_speaker_name: str = "我"
    echo_suppression: bool = True  # Reduce speaker bleed into mic in dual mode
    live_transcribe: bool = True  # Show text while people are still speaking

    # ASR & Diarization settings
    asr_language: str = "auto"  # "auto", "zh", "en", "yue", "ja", "ko"
    enable_diarization: bool = True
    diarize_mic_in_dual: bool = True  # Also cluster multiple speakers on local mic in dual mode
    expected_speakers: int = 0  # 0 = auto detect
    speaker_similarity_threshold: float = (
        0.36  # ERes2Net cosine similarity threshold (higher = more speakers)
    )
    voiceprint_match_threshold: float = 0.48  # Auto-match known speakers in local VoiceprintDB
    num_threads: int = 4

    # LLM Engine: Local Ollama OR Cloud / OpenAI-compatible API
    llm_provider: str = "ollama"  # "ollama" | "openai_compatible"
    llm_preset: str = "ollama"  # "ollama" | "deepseek" | "dashscope" | "zhipu" | "moonshot" | "custom"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"
    cloud_base_url: str = "https://api.deepseek.com/v1"
    cloud_model: str = "deepseek-chat"
    openai_api_key: str = ""
    summary_template_id: str = "standard"
    auto_summarize_after_transcribe: bool = True
    temperature: float = 0.2

    # Desktop & storage behavior (temporary audio is always discarded after transcription)
    minimize_to_tray: bool = True
    export_include_transcript: bool = False
    dark_mode: bool = False
    expand_local_search: bool = True

    def __post_init__(self) -> None:
        if not self.models_dir:
            self.models_dir = _default_models_dir()
        if not self.data_dir:
            self.data_dir = _default_data_dir()
        if self.num_threads <= 0:
            self.num_threads = max(2, min(8, (os.cpu_count() or 4) // 2))

    @property
    def voiceprints_path(self) -> Path:
        return PROJECT_ROOT / "data" / "voiceprints.json"

    @property
    def glossary_path(self) -> Path:
        return PROJECT_ROOT / "data" / "glossary.json"

    @property
    def active_llm_model(self) -> str:
        if self.llm_provider == "openai_compatible":
            return self.cloud_model.strip() or "deepseek-chat"
        return self.ollama_model.strip() or "qwen2.5:7b"

    @property
    def active_llm_url(self) -> str:
        if self.llm_provider == "openai_compatible":
            return self.cloud_base_url.strip() or "https://api.deepseek.com/v1"
        return self.ollama_base_url.strip() or "http://127.0.0.1:11434"

    @classmethod
    def load(cls, path: Path = CONFIG_FILE) -> "AppConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
            valid_fields = {f for f in cls.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            return cls(**filtered)
        except Exception:
            return cls()

    def save(self, path: Path = CONFIG_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        from app.storage import atomic_text

        atomic_text(path, json.dumps(asdict(self), ensure_ascii=False, indent=2))
