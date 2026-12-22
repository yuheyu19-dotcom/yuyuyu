"""Windows dual-track audio recorder (WASAPI Loopback + Microphone) via PyAudioWPatch."""

from __future__ import annotations

import math
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyaudiowpatch as pyaudio
from scipy.signal import resample_poly

from app.audio_utils import TARGET_SAMPLE_RATE, mix_tracks_to_wav
from app.models import AudioDeviceInfo


@dataclass
class RecordingResult:
    """Output paths and duration produced after stopping a recording."""

    mic_path: str
    system_path: str
    mixed_path: str
    duration_seconds: float
    mode: str


def list_audio_devices() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo], int, int]:
    """Return (mic_devices, loopback_devices, default_mic_idx, default_loopback_idx)."""
    mics: list[AudioDeviceInfo] = []
    loopbacks: list[AudioDeviceInfo] = []
    default_mic = -1
    default_loopback = -1

    pa = pyaudio.PyAudio()
    try:
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_idx = int(wasapi_info["index"])
            default_mic = int(wasapi_info.get("defaultInputDevice", -1))
        except Exception:
            wasapi_idx = -1

        # Default WASAPI loopback corresponding to default speakers
        try:
            def_lb = pa.get_default_wasapi_loopback()
            if def_lb:
                default_loopback = int(def_lb["index"])
        except Exception:
            pass

        # Enumerate WASAPI loopback devices
        seen_lb: set[int] = set()
        try:
            for dev in pa.get_loopback_device_info_generator():
                idx = int(dev["index"])
                if idx in seen_lb:
                    continue
                seen_lb.add(idx)
                loopbacks.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=str(dev["name"]),
                        is_loopback=True,
                        channels=max(1, int(dev.get("maxInputChannels", 2))),
                        default_sample_rate=int(dev.get("defaultSampleRate", 48000)),
                    )
                )
        except Exception:
            pass

        # Enumerate microphones (prefer WASAPI host API to avoid duplicate MME/DirectSound entries)
        for i in range(pa.get_device_count()):
            dev = pa.get_device_info_by_index(i)
            if dev.get("isLoopbackDevice", False):
                continue
            if int(dev.get("maxInputChannels", 0)) <= 0:
                continue
            if wasapi_idx >= 0 and int(dev.get("hostApi", -1)) != wasapi_idx:
                continue
            mics.append(
                AudioDeviceInfo(
                    index=int(dev["index"]),
                    name=str(dev["name"]),
                    is_loopback=False,
                    channels=max(1, int(dev.get("maxInputChannels", 1))),
                    default_sample_rate=int(dev.get("defaultSampleRate", 48000)),
                )
            )

        # Fallback if no WASAPI mic found (include any host API)
        if not mics:
            for i in range(pa.get_device_count()):
                dev = pa.get_device_info_by_index(i)
                if dev.get("isLoopbackDevice", False):
                    continue
                if int(dev.get("maxInputChannels", 0)) <= 0:
                    continue
                mics.append(
                    AudioDeviceInfo(
                        index=int(dev["index"]),
                        name=str(dev["name"]),
                        is_loopback=False,
                        channels=max(1, int(dev.get("maxInputChannels", 1))),
                        default_sample_rate=int(dev.get("defaultSampleRate", 44100)),
                        host_api="Default",
                    )
                )
            try:
                default_mic = int(pa.get_default_input_device_info()["index"])
            except Exception:
                default_mic = mics[0].index if mics else -1

        if default_loopback < 0 and loopbacks:
            default_loopback = loopbacks[0].index
    finally:
        pa.terminate()

    return mics, loopbacks, default_mic, default_loopback


# (track, start_sample, samples): 16 kHz mono float32 aligned to the shared recording clock
SampleSink = Callable[[str, int, np.ndarray], None]


class _TrackWriter:
    """Thread-safe 16kHz mono PCM WAV writer synchronized to a shared monotonic clock.

    WASAPI loopback streams emit zero callbacks during complete system silence.
    Syncing each incoming block against active_elapsed() inserts exact silent gaps
    so mic.wav and system.wav stay tightly aligned throughout long meetings.
    """

    def __init__(
        self,
        wav_path: Path,
        src_sr: int,
        src_channels: int,
        sample_format: int,
        elapsed_fn: Callable[[], float],
        sink: Callable[[int, np.ndarray], None] | None = None,
    ) -> None:
        self.wav_path = wav_path
        self.src_sr = int(src_sr)
        self.src_channels = max(1, int(src_channels))
        self.sample_format = sample_format
        self.elapsed_fn = elapsed_fn
        self._sink = sink

        g = math.gcd(TARGET_SAMPLE_RATE, self.src_sr)
        self._up = TARGET_SAMPLE_RATE // g
        self._down = self.src_sr // g

        self._lock = threading.Lock()
        self._wf = wave.open(str(wav_path), "wb")
        self._wf.setnchannels(1)
        self._wf.setsampwidth(2)  # 16-bit PCM
        self._wf.setframerate(TARGET_SAMPLE_RATE)

        self.samples_written = 0
        self.level = 0.0
        self._closed = False

    def push_raw(self, raw_bytes: bytes, is_paused: bool) -> None:
        if self._closed or not raw_bytes:
            return

        if self.sample_format == pyaudio.paFloat32:
            arr = np.frombuffer(raw_bytes, dtype=np.float32)
        else:
            arr = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if self.src_channels > 1:
            frames = len(arr) // self.src_channels
            if frames <= 0:
                return
            mono = arr[: frames * self.src_channels].reshape(frames, self.src_channels).mean(axis=1)
        else:
            mono = arr

        if mono.size == 0:
            return

        rms = float(np.sqrt(np.mean(mono * mono) + 1e-12))
        # Perceptual boost for responsive VU meter display
        vu = min(1.0, rms * 3.8)

        if is_paused:
            self.level = 0.0
            return

        self.level = vu

        if self.src_sr != TARGET_SAMPLE_RATE:
            resampled = resample_poly(mono, self._up, self._down).astype(np.float32)
        else:
            resampled = mono.astype(np.float32, copy=False)

        now_elapsed = self.elapsed_fn()
        with self._lock:
            if self._closed:
                return
            expected_end_samples = int(round(now_elapsed * TARGET_SAMPLE_RATE))
            projected_end = self.samples_written + len(resampled)
            gap_samples = expected_end_samples - projected_end

            # Pad silence when WASAPI loopback was idle for > 60 ms
            if gap_samples > int(0.06 * TARGET_SAMPLE_RATE):
                self._write_zeros(gap_samples)
            elif gap_samples < -int(0.20 * TARGET_SAMPLE_RATE):
                # Rare overrun: trim excess head slightly to avoid accumulating lag
                trim = min(len(resampled) - 1, -gap_samples // 2)
                if trim > 0:
                    resampled = resampled[trim:]

            pcm = np.clip(resampled, -1.0, 1.0)
            pcm16 = (pcm * 32767.0).astype(np.int16)
            start_sample = self.samples_written
            self._wf.writeframes(pcm16.tobytes())
            self.samples_written += len(pcm16)

        if self._sink is not None:
            try:
                self._sink(start_sample, pcm)
            except Exception:
                self._sink = None  # live captions must never disturb the recording itself

    def _write_zeros(self, count: int) -> None:
        chunk_size = TARGET_SAMPLE_RATE * 2
        remaining = count
        zero_buf = np.zeros(min(remaining, chunk_size), dtype=np.int16).tobytes()
        while remaining > 0:
            n = min(remaining, chunk_size)
            if n == len(zero_buf) // 2:
                self._wf.writeframes(zero_buf)
            else:
                self._wf.writeframes(np.zeros(n, dtype=np.int16).tobytes())
            self.samples_written += n
            remaining -= n

    def finalize(self, total_duration: float) -> None:
        with self._lock:
            if self._closed:
                return
            target_samples = int(round(max(0.0, total_duration) * TARGET_SAMPLE_RATE))
            if target_samples > self.samples_written:
                self._write_zeros(target_samples - self.samples_written)
            self._wf.close()
            self._closed = True
            self.level = 0.0


class DualTrackRecorder:
    """Manages simultaneous Windows WASAPI Loopback + Microphone recording."""

    def __init__(self) -> None:
        self._pa: pyaudio.PyAudio | None = None
        self._mic_stream = None
        self._sys_stream = None
        self._mic_writer: _TrackWriter | None = None
        self._sys_writer: _TrackWriter | None = None

        self._recording = False
        self._paused = False
        self._mode = "dual"
        self._output_dir: Path | None = None
        self._on_samples: SampleSink | None = None

        self._start_mono = 0.0
        self._pause_started = 0.0
        self._accumulated_pause = 0.0
        self._state_lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_paused(self) -> bool:
        return self._paused

    def elapsed_seconds(self) -> float:
        with self._state_lock:
            if not self._recording:
                return 0.0
            now = self._pause_started if self._paused else time.monotonic()
            return max(0.0, now - self._start_mono - self._accumulated_pause)

    def get_levels(self) -> tuple[float, float]:
        """Return (mic_level, system_level) each in 0.0..1.0."""
        mic_lvl = self._mic_writer.level if (self._mic_writer and not self._paused) else 0.0
        sys_lvl = self._sys_writer.level if (self._sys_writer and not self._paused) else 0.0
        # Decay levels gently if loopback is currently silent (no callback)
        if self._sys_writer and self._sys_writer.level > 0.01:
            self._sys_writer.level *= 0.85
        return mic_lvl, sys_lvl

    def start(
        self,
        output_dir: str | Path,
        mode: str = "dual",
        mic_device_index: int = -1,
        loopback_device_index: int = -1,
        on_samples: SampleSink | None = None,
    ) -> list[str]:
        """Start recording and return any non-fatal warnings.

        ``on_samples`` receives every captured block (from the audio thread) for live captions.
        """
        if self._recording:
            raise RuntimeError("当前正在录音中")
        self._on_samples = on_samples

        warnings: list[str] = []
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._mode = mode

        self._pa = pyaudio.PyAudio()
        mics, loopbacks, def_mic, def_lb = list_audio_devices()

        want_mic = mode in ("dual", "mic")
        want_sys = mode in ("dual", "system")

        mic_idx = mic_device_index if mic_device_index >= 0 else def_mic
        lb_idx = loopback_device_index if loopback_device_index >= 0 else def_lb

        # Validate chosen indices still exist
        valid_mic_ids = {d.index for d in mics}
        valid_lb_ids = {d.index for d in loopbacks}
        if want_mic and mic_idx not in valid_mic_ids:
            mic_idx = def_mic if def_mic in valid_mic_ids else (mics[0].index if mics else -1)
        if want_sys and lb_idx not in valid_lb_ids:
            lb_idx = def_lb if def_lb in valid_lb_ids else (loopbacks[0].index if loopbacks else -1)

        with self._state_lock:
            self._start_mono = time.monotonic()
            self._accumulated_pause = 0.0
            self._pause_started = 0.0
            self._paused = False
            self._recording = True

        try:
            if want_mic:
                if mic_idx < 0:
                    warnings.append("未检测到可用麦克风设备，本次仅录制系统声音。")
                else:
                    try:
                        self._mic_stream, self._mic_writer = self._open_input_stream(
                            device_index=mic_idx,
                            wav_path=self._output_dir / "mic.wav",
                            track="mic",
                        )
                    except Exception as exc:
                        warnings.append(f"麦克风打开失败（{exc}），将尝试继续其他音轨。")

            if want_sys:
                if lb_idx < 0:
                    warnings.append("未检测到系统回环输出设备，本次仅录制麦克风。")
                else:
                    try:
                        self._sys_stream, self._sys_writer = self._open_input_stream(
                            device_index=lb_idx,
                            wav_path=self._output_dir / "system.wav",
                            track="system",
                        )
                    except Exception as exc:
                        warnings.append(f"系统声音回环打开失败（{exc}）。")

            if self._mic_stream is None and self._sys_stream is None:
                self._cleanup_failed_start()
                raise RuntimeError(
                    "无法打开任何录音设备。请检查 Windows 麦克风权限与音频输出设备。"
                    + (" " + " ".join(warnings) if warnings else "")
                )

            if self._mic_stream:
                self._mic_stream.start_stream()
            if self._sys_stream:
                self._sys_stream.start_stream()

        except Exception:
            self._cleanup_failed_start()
            raise

        return warnings

    def _open_input_stream(self, device_index: int, wav_path: Path, track: str):
        assert self._pa is not None
        on_samples = self._on_samples
        sink = (lambda start, pcm: on_samples(track, start, pcm)) if on_samples else None
        dev = self._pa.get_device_info_by_index(device_index)
        src_sr = int(dev.get("defaultSampleRate", 48000))
        max_ch = max(1, int(dev.get("maxInputChannels", 1)))
        channels = min(max_ch, 2)

        last_err: Exception | None = None
        for fmt in (pyaudio.paInt16, pyaudio.paFloat32):
            writer = _TrackWriter(
                wav_path=wav_path,
                src_sr=src_sr,
                src_channels=channels,
                sample_format=fmt,
                elapsed_fn=self.elapsed_seconds,
                sink=sink,
            )

            def _make_cb(w: _TrackWriter):
                def _callback(in_data, frame_count, time_info, status):
                    w.push_raw(in_data, self._paused)
                    return (None, pyaudio.paContinue)

                return _callback

            try:
                stream = self._pa.open(
                    format=fmt,
                    channels=channels,
                    rate=src_sr,
                    input=True,
                    input_device_index=device_index,
                    frames_per_buffer=int(src_sr * 0.05),  # 50 ms frames
                    stream_callback=_make_cb(writer),
                    start=False,
                )
                return stream, writer
            except Exception as exc:
                last_err = exc
                writer.finalize(0.0)
                if wav_path.exists():
                    wav_path.unlink(missing_ok=True)

        raise RuntimeError(str(last_err or "音频流初始化失败"))

    def pause(self) -> None:
        with self._state_lock:
            if self._recording and not self._paused:
                self._paused = True
                self._pause_started = time.monotonic()

    def resume(self) -> None:
        with self._state_lock:
            if self._recording and self._paused:
                self._accumulated_pause += time.monotonic() - self._pause_started
                self._paused = False

    def stop(self, create_mixed: bool = False) -> RecordingResult:
        """Stop streams and finalize synced temporary WAV files."""
        if not self._recording:
            raise RuntimeError("当前未在记录中")

        total_dur = self.elapsed_seconds()
        with self._state_lock:
            self._recording = False
            self._paused = False

        for stream in (self._mic_stream, self._sys_stream):
            if stream is not None:
                try:
                    stream.stop_stream()
                except Exception:
                    pass
                try:
                    stream.close()
                except Exception:
                    pass
        self._mic_stream = None
        self._sys_stream = None

        mic_path = ""
        sys_path = ""
        if self._mic_writer is not None:
            self._mic_writer.finalize(total_dur)
            mic_path = str(self._mic_writer.wav_path)
            self._mic_writer = None
        if self._sys_writer is not None:
            self._sys_writer.finalize(total_dur)
            sys_path = str(self._sys_writer.wav_path)
            self._sys_writer = None

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

        assert self._output_dir is not None
        mixed_path = ""
        actual_dur = total_dur
        if create_mixed:
            mixed_path = str(self._output_dir / "mixed.wav")
            actual_dur = mix_tracks_to_wav(mic_path or None, sys_path or None, mixed_path) or total_dur

        return RecordingResult(
            mic_path=mic_path,
            system_path=sys_path,
            mixed_path=mixed_path,
            duration_seconds=actual_dur,
            mode=self._mode,
        )

    def _cleanup_failed_start(self) -> None:
        with self._state_lock:
            self._recording = False
            self._paused = False
        for stream in (self._mic_stream, self._sys_stream):
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
        self._mic_stream = None
        self._sys_stream = None
        for writer in (self._mic_writer, self._sys_writer):
            if writer is not None:
                try:
                    writer.finalize(0.0)
                except Exception:
                    pass
        self._mic_writer = None
        self._sys_writer = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
