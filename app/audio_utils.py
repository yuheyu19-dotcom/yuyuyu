"""Audio loading, resampling (including bundled FFmpeg), and bleed suppression."""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


TARGET_SAMPLE_RATE = 16000


def resample_to_16k(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample 1D float32 audio array to 16000 Hz mono float32."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim == 2:
        audio = audio.mean(axis=1, dtype=np.float32)
    if orig_sr == TARGET_SAMPLE_RATE or audio.size == 0:
        return np.ascontiguousarray(audio, dtype=np.float32)
    g = math.gcd(TARGET_SAMPLE_RATE, int(orig_sr))
    up = TARGET_SAMPLE_RATE // g
    down = int(orig_sr) // g
    resampled = resample_poly(audio, up, down).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def get_ffmpeg_path() -> str:
    """Return path to bundled ffmpeg executable via imageio-ffmpeg."""
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio_16k_mono(file_path: str | Path) -> tuple[np.ndarray, float]:
    """Load any audio/video file into 16kHz mono float32 array and duration (s)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"找不到音频文件: {path}")

    # Fast native path for WAV/FLAC/OGG
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
            audio = resample_to_16k(data, sr)
            duration = float(len(audio)) / TARGET_SAMPLE_RATE
            return audio, duration
        except Exception:
            pass  # Fall back to ffmpeg for exotic codecs inside .wav

    # Universal path via bundled FFmpeg (mp3, m4a, mp4, mkv, webm, aac, wma, etc.)
    ffmpeg_exe = get_ffmpeg_path()
    cmd = [
        ffmpeg_exe,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-f",
        "f32le",
        "pipe:1",
    ]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        creationflags=creationflags,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 解码音频失败: {err or '未知错误'}")

    audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    duration = float(len(audio)) / TARGET_SAMPLE_RATE
    return audio, duration


def save_wav_16k(file_path: str | Path, samples: np.ndarray) -> None:
    """Save 16kHz mono float32 audio as 16-bit PCM WAV."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    sf.write(str(path), clipped, TARGET_SAMPLE_RATE, subtype="PCM_16")


def mix_tracks_to_wav(
    mic_path: str | Path | None,
    sys_path: str | Path | None,
    output_path: str | Path,
) -> float:
    """Mix mic and system tracks into a single 16kHz mono WAV and return duration."""
    tracks: list[np.ndarray] = []
    for p in (mic_path, sys_path):
        if p and Path(p).exists():
            audio, _ = load_audio_16k_mono(p)
            if audio.size > 0:
                tracks.append(audio)

    if not tracks:
        save_wav_16k(output_path, np.zeros(0, dtype=np.float32))
        return 0.0

    max_len = max(len(t) for t in tracks)
    mixed = np.zeros(max_len, dtype=np.float32)
    scale = 0.85 if len(tracks) > 1 else 1.0
    for t in tracks:
        mixed[: len(t)] += t * scale
    mixed = np.tanh(mixed) if np.max(np.abs(mixed)) > 1.0 else mixed
    save_wav_16k(output_path, mixed)
    return float(max_len) / TARGET_SAMPLE_RATE


def compress_tracks_to_m4a(
    mic_path: str | Path | None,
    sys_path: str | Path | None,
    output_path: str | Path,
) -> Path | None:
    """Mix tracks into a compact mono AAC (.m4a, ~32 kbps) file for optional short-term audio review."""
    import tempfile

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lmm_mix_") as tmp:
        wav_path = Path(tmp) / "mixed.wav"
        dur = mix_tracks_to_wav(mic_path, sys_path, wav_path)
        if dur <= 0.05 or not wav_path.is_file():
            return None
        try:
            ffmpeg_exe = get_ffmpeg_path()
            cmd = [
                ffmpeg_exe,
                "-nostdin",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-ac",
                "1",
                "-ar",
                str(TARGET_SAMPLE_RATE),
                "-c:a",
                "aac",
                "-b:a",
                "32k",
                "-movflags",
                "+faststart",
                str(out),
            ]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
                creationflags=creationflags,
            )
            if proc.returncode == 0 and out.is_file() and out.stat().st_size > 0:
                return out
        except Exception:
            pass
        # Fallback: copy 16kHz mono wav when AAC encoder is unavailable
        fallback = out.with_suffix(".wav")
        fallback.write_bytes(wav_path.read_bytes())
        return fallback


def suppress_speaker_bleed(
    mic_audio: np.ndarray,
    sys_audio: np.ndarray,
    sr: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Attenuate faint laptop speaker acoustic bleed into the microphone track.

    When a user joins an online meeting without headphones, remote audio playing
    from laptop speakers can bleed into the local microphone at lower volume.
    This gentle frame-wise gate ducks mic frames only when system audio is active
    and mic energy is clearly lower than system energy, preserving real local speech.
    """
    if mic_audio.size == 0 or sys_audio.size == 0:
        return mic_audio

    frame_len = int(sr * 0.05)  # 50 ms frames
    n = min(len(mic_audio), len(sys_audio))
    num_frames = n // frame_len
    if num_frames == 0:
        return mic_audio

    out = mic_audio.copy()
    gain = np.ones(num_frames, dtype=np.float32)

    for i in range(num_frames):
        s = i * frame_len
        e = s + frame_len
        mic_rms = float(np.sqrt(np.mean(mic_audio[s:e] ** 2) + 1e-12))
        sys_rms = float(np.sqrt(np.mean(sys_audio[s:e] ** 2) + 1e-12))

        # If system is actively playing and mic is much weaker, likely acoustic bleed
        if sys_rms > 0.012 and mic_rms < sys_rms * 0.38:
            gain[i] = 0.05

    # Smooth gain transitions with 3-frame moving average to avoid clicks
    if num_frames >= 3:
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        gain = np.convolve(gain, kernel, mode="same")

    for i in range(num_frames):
        s = i * frame_len
        e = s + frame_len
        out[s:e] *= gain[i]

    return out
