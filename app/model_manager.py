"""Offline ONNX model manager for sherpa-onnx ASR, VAD, and Speaker Diarization."""

from __future__ import annotations

import shutil
import tarfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and download sources for a local ONNX model asset."""

    key: str
    display_name: str
    description: str
    approx_mb: float
    urls: tuple[str, ...]
    archive: bool  # True if .tar.bz2, False if raw .onnx file
    target_rel: str  # Relative folder (for archive) or relative file path
    required_files: tuple[str, ...]  # Relative to models_dir / target_rel (or filename for single file)


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="sense_voice",
        display_name="SenseVoiceSmall 语音识别（中/英/粤/日/韩 + 标点）",
        description="阿里 FunAudioLLM INT8 量化版，自动添加标点与数字规范化，CPU 即可高速离线运行",
        approx_mb=155.5,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        ),
        archive=True,
        target_rel="sense-voice",
        required_files=("model.int8.onnx", "tokens.txt"),
    ),
    ModelSpec(
        key="pyannote_seg",
        display_name="Pyannote 3.0 语音分段模型",
        description="离线识别多人轮流与交叉发言边界，无需 HuggingFace Token",
        approx_mb=6.6,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
        ),
        archive=True,
        target_rel="pyannote-segmentation-3-0",
        required_files=("model.onnx",),
    ),
    ModelSpec(
        key="speaker_embedding",
        display_name="阿里 3D-Speaker ERes2Net 中文声纹模型",
        description="提取每位发言人声纹特征并进行聚类，精准区分发言人A/B/C",
        approx_mb=37.8,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        ),
        archive=False,
        target_rel="3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",
        required_files=("3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx",),
    ),
    ModelSpec(
        key="silero_vad",
        display_name="Silero VAD 语音活动检测",
        description="精准过滤静音段并切分个人麦克风语音",
        approx_mb=0.6,
        urls=(
            "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        ),
        archive=False,
        target_rel="silero_vad.onnx",
        required_files=("silero_vad.onnx",),
    ),
)


@dataclass
class ModelPaths:
    """Resolved on-disk paths for all local ONNX models."""

    sense_voice_model: Path
    sense_voice_tokens: Path
    pyannote_seg_model: Path
    speaker_embedding_model: Path
    silero_vad_model: Path


ProgressCallback = Callable[[str, int, int, str], None]


class ModelManager:
    """Downloads, verifies, and resolves local sherpa-onnx models."""

    def __init__(self, models_dir: str | Path) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

    def _find_in_dir(self, directory: Path, filename: str) -> Path | None:
        direct = directory / filename
        if direct.is_file() and direct.stat().st_size > 0:
            return direct
        if directory.is_dir():
            for match in directory.rglob(filename):
                if match.is_file() and match.stat().st_size > 0:
                    return match
        return None

    def is_model_ready(self, spec: ModelSpec) -> bool:
        if spec.archive:
            folder = self.models_dir / spec.target_rel
            if not folder.is_dir():
                return False
            for fname in spec.required_files:
                if self._find_in_dir(folder, fname) is None:
                    return False
            return True
        path = self.models_dir / spec.target_rel
        return path.is_file() and path.stat().st_size > 10_000

    def get_status(self) -> list[tuple[ModelSpec, bool]]:
        return [(spec, self.is_model_ready(spec)) for spec in MODEL_SPECS]

    def all_ready(self) -> bool:
        return all(ready for _, ready in self.get_status())

    def resolve_paths(self) -> ModelPaths:
        """Return resolved paths for all required ONNX files, raising if any are missing."""
        missing = [spec.display_name for spec, ok in self.get_status() if not ok]
        if missing:
            raise FileNotFoundError(
                "以下离线语音模型尚未下载，请先在「设置 → 模型 → 离线语音模型」中一键下载：\n- "
                + "\n- ".join(missing)
            )

        sv_dir = self.models_dir / "sense-voice"
        sv_model = self._find_in_dir(sv_dir, "model.int8.onnx") or self._find_in_dir(sv_dir, "model.onnx")
        sv_tokens = self._find_in_dir(sv_dir, "tokens.txt")

        seg_dir = self.models_dir / "pyannote-segmentation-3-0"
        seg_model = self._find_in_dir(seg_dir, "model.onnx") or self._find_in_dir(seg_dir, "model.int8.onnx")

        emb_model = self.models_dir / "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
        vad_model = self.models_dir / "silero_vad.onnx"

        assert sv_model and sv_tokens and seg_model
        return ModelPaths(
            sense_voice_model=sv_model,
            sense_voice_tokens=sv_tokens,
            pyannote_seg_model=seg_model,
            speaker_embedding_model=emb_model,
            silero_vad_model=vad_model,
        )

    def ensure_all_models(
        self,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelPaths:
        """Download any missing models with progress reporting."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for spec in MODEL_SPECS:
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("用户取消了模型下载")
            if self.is_model_ready(spec):
                if progress_cb:
                    progress_cb(spec.key, 1, 1, f"已就绪：{spec.display_name}")
                continue
            self._download_spec(spec, progress_cb=progress_cb, cancel_event=cancel_event)
        return self.resolve_paths()

    def _download_spec(
        self,
        spec: ModelSpec,
        progress_cb: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        last_error: Exception | None = None
        for url in spec.urls:
            try:
                self._download_from_url(spec, url, progress_cb, cancel_event)
                if self.is_model_ready(spec):
                    return
                raise RuntimeError(f"下载校验失败：{spec.display_name} 缺少关键模型文件")
            except Exception as exc:
                last_error = exc
                if cancel_event and cancel_event.is_set():
                    raise RuntimeError("用户取消了模型下载") from exc
        raise RuntimeError(f"下载模型「{spec.display_name}」失败：{last_error}")

    def _download_from_url(
        self,
        spec: ModelSpec,
        url: str,
        progress_cb: ProgressCallback | None,
        cancel_event: threading.Event | None,
    ) -> None:
        tmp_name = f".download_{spec.key}.part"
        part_path = self.models_dir / tmp_name
        if part_path.exists():
            part_path.unlink(missing_ok=True)

        if progress_cb:
            progress_cb(spec.key, 0, 100, f"正在连接下载：{spec.display_name}...")

        timeout = httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0)
        with httpx.Client(follow_redirects=True, timeout=timeout) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", "0") or "0")
                downloaded = 0
                with open(part_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=131072):
                        if cancel_event and cancel_event.is_set():
                            raise RuntimeError("用户取消了模型下载")
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        if progress_cb:
                            mb_done = downloaded / (1024 * 1024)
                            mb_tot = total / (1024 * 1024) if total > 0 else spec.approx_mb
                            progress_cb(
                                spec.key,
                                downloaded,
                                total if total > 0 else int(spec.approx_mb * 1024 * 1024),
                                f"正在下载 {spec.display_name} ({mb_done:.1f} / {mb_tot:.1f} MB)",
                            )

        if spec.archive:
            if progress_cb:
                progress_cb(spec.key, 99, 100, f"正在解压 {spec.display_name}...")
            target_dir = self.models_dir / spec.target_rel
            staging_dir = self.models_dir / f".extract_{spec.key}"
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)
            try:
                with tarfile.open(part_path, "r:bz2") as tf:
                    for member in tf.getmembers():
                        # Guard against path traversal
                        member_path = (staging_dir / member.name).resolve()
                        if not str(member_path).startswith(str(staging_dir.resolve())):
                            continue
                        tf.extract(member, staging_dir)
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
                staging_dir.rename(target_dir)
            finally:
                part_path.unlink(missing_ok=True)
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
        else:
            final_path = self.models_dir / spec.target_rel
            final_path.parent.mkdir(parents=True, exist_ok=True)
            if final_path.exists():
                final_path.unlink(missing_ok=True)
            part_path.rename(final_path)

        if progress_cb:
            progress_cb(spec.key, 100, 100, f"完成：{spec.display_name}")
