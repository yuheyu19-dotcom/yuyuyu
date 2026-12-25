"""Live captions while recording: simulated streaming on top of the offline SenseVoice model.

SenseVoice is not a streaming model, but on a desktop CPU it decodes a few seconds of speech in
~0.1 s. So while someone is speaking we re-decode their current utterance a few times per second
(the text grows and corrects itself), and once Silero VAD hears the pause we decode it one last
time, label the speaker by voice, and freeze it. No extra model download is needed.

These captions are a preview: after the meeting the full offline pass still produces the final
transcript, with global speaker clustering. If that pass is cancelled or fails, the captions are
kept as the transcript, so nothing that was said is lost.
"""

from __future__ import annotations

import difflib
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import sherpa_onnx

from app import speakers
from app.audio_utils import TARGET_SAMPLE_RATE, suppress_speaker_bleed
from app.config import AppConfig
from app.glossary import Glossary
from app.model_manager import ModelPaths
from app.models import TranscriptSegment
from app.transcriber import OfflineMeetingTranscriber, _clean_asr_text, _speaker_label
from app.voiceprint_db import VoiceprintDB

SR = TARGET_SAMPLE_RATE
_WINDOW = 512  # Silero VAD frame
_KEEP_SECONDS = 45  # rolling audio kept per track (longest utterance + context)
_PAD = int(0.12 * SR)  # context around an utterance, so first/last syllables survive
_MIN_PARTIAL_INTERVAL = 0.35
_IDLE_LAG = 0.35  # loopback sends nothing during silence: assume silence up to (now - lag)


@dataclass(frozen=True)
class LiveUtterance:
    """One spoken sentence. Re-sent with the same uid as it grows; empty final text = retract it."""

    uid: int
    track: str
    start: float
    end: float
    speaker: str  # "" while the voice is not recognized yet
    text: str
    final: bool


UpdateFn = Callable[[LiveUtterance], None]
StateFn = Callable[[str, str], None]  # ("loading" | "ready" | "error", message)


@dataclass
class _Track:
    name: str
    vad: sherpa_onnx.VoiceActivityDetector
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    base: int = 0  # timeline sample index of audio[0]
    fed: int = 0  # timeline sample index up to which the VAD has consumed
    active: bool = False  # has ever delivered audio
    uid: int = 0  # current utterance, 0 = nobody speaking
    speaker: str = ""
    speaker_tried: bool = False
    last_text: str = ""
    last_partial: float = 0.0

    @property
    def end(self) -> int:
        return self.base + len(self.audio)

    def slice(self, start: int, stop: int) -> np.ndarray:
        a = max(0, start - self.base)
        b = max(a, min(len(self.audio), stop - self.base))
        return self.audio[a:b]


def _plain(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


class LiveTranscriber:
    """Consumes aligned 16 kHz blocks from the recorder and reports growing utterances."""

    def __init__(
        self,
        config: AppConfig,
        transcriber: OfflineMeetingTranscriber,
        mode: str,
        elapsed_fn: Callable[[], float],
        on_update: UpdateFn,
        on_state: StateFn | None = None,
    ) -> None:
        self.config = config
        self.mode = mode
        self._transcriber = transcriber  # shares its loaded models with the final pass
        self._elapsed = elapsed_fn
        self._on_update = on_update
        self._on_state = on_state or (lambda _state, _msg: None)

        self._queue: queue.Queue[tuple[str, int, np.ndarray]] = queue.Queue()
        self._stop = threading.Event()
        self._abort = threading.Event()
        self._thread: threading.Thread | None = None

        self._tracks: dict[str, _Track] = {}
        self._next_uid = 1
        self._finals: list[LiveUtterance] = []
        self._decode_cost = 0.1

        self._recognizer = None
        self._extractor = None
        self._glossary: Glossary | None = None
        self._voiceprints: VoiceprintDB | None = None
        self._clusters: list[tuple[str, np.ndarray, float]] = []  # (label, mean vector, seconds heard)

    # -- called from the UI / audio threads ---------------------------------

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="live-captions", daemon=True)
        self._thread.start()

    def feed(self, track: str, start_sample: int, samples: np.ndarray) -> None:
        if not self._stop.is_set():
            self._queue.put((track, start_sample, samples))

    def request_stop(self) -> None:
        """Finish the sentence in progress, then end (returns immediately)."""
        self._stop.set()

    def abort(self) -> None:
        self._abort.set()
        self._stop.set()

    def join(self, timeout: float = 15.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def segments(self) -> list[TranscriptSegment]:
        """Everything captioned so far, as transcript segments in time order."""
        return [
            TranscriptSegment(
                start=round(u.start, 2), end=round(u.end, 2), speaker=u.speaker, text=u.text, track=u.track
            )
            for u in sorted(self._finals, key=lambda u: (u.start, u.end))
        ]

    # -- worker thread ------------------------------------------------------

    def _run(self) -> None:
        try:
            self._on_state("loading", "正在准备实时识别…")
            paths = self._transcriber._get_model_paths()
            self._recognizer = self._transcriber._get_recognizer(paths)
            self._extractor = self._transcriber._get_embedding_extractor(paths)
            self._glossary = Glossary.load(self.config.glossary_path)
            self._voiceprints = VoiceprintDB(self.config.voiceprints_path)
            wanted = {"dual": ("mic", "system"), "mic": ("mic",), "system": ("system",)}
            for name in wanted.get(self.mode, ("mic", "system")):
                self._tracks[name] = _Track(name=name, vad=self._make_vad(paths))
            self._on_state("ready", "")
            while not self._abort.is_set():
                stopping = self._stop.is_set()
                self._drain(wait=0.0 if stopping else 0.05)
                for track in self._tracks.values():
                    if not stopping:
                        self._fill_silence(track)
                    self._run_vad(track)
                if stopping and self._queue.empty():
                    break
                self._emit_partials()
            if not self._abort.is_set():
                for track in self._tracks.values():
                    track.vad.flush()
                    self._collect_finished(track)
                    self._retract(track)
        except Exception as exc:
            self._on_state("error", str(exc))

    @staticmethod
    def _make_vad(paths: ModelPaths) -> sherpa_onnx.VoiceActivityDetector:
        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(paths.silero_vad_model),
                threshold=0.45,
                min_silence_duration=0.45,
                min_speech_duration=0.20,
                window_size=_WINDOW,
                max_speech_duration=14.0,
            ),
            sample_rate=SR,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60.0)

    def _drain(self, wait: float) -> None:
        blocks: dict[str, list[np.ndarray]] = {}
        ends: dict[str, int] = {}
        try:
            item = self._queue.get(timeout=wait) if wait else self._queue.get_nowait()
            while True:
                name, start, samples = item
                track = self._tracks.get(name)
                if track is not None:
                    track.active = True
                    end = ends.get(name, track.end)
                    if start > end:
                        blocks.setdefault(name, []).append(np.zeros(start - end, dtype=np.float32))
                    elif start < end:
                        samples = samples[end - start :]
                    if len(samples):
                        blocks.setdefault(name, []).append(samples.astype(np.float32, copy=False))
                    ends[name] = max(end, start + len(item[2]))
                item = self._queue.get_nowait()
        except queue.Empty:
            pass
        for name, parts in blocks.items():
            self._append(self._tracks[name], np.concatenate(parts))

    def _append(self, track: _Track, samples: np.ndarray) -> None:
        track.audio = np.concatenate((track.audio, samples))
        # Never drop audio the VAD has not seen yet (e.g. while the model was still loading)
        excess = min(len(track.audio) - _KEEP_SECONDS * SR, track.fed - track.base - _KEEP_SECONDS * SR // 2)
        if excess > 5 * SR:
            track.audio = track.audio[excess:].copy()
            track.base += excess

    def _fill_silence(self, track: _Track) -> None:
        if track.active and self._queue.empty():
            target = int((self._elapsed() - _IDLE_LAG) * SR)
            if target - track.end > _WINDOW:
                self._append(track, np.zeros(target - track.end, dtype=np.float32))

    def _run_vad(self, track: _Track) -> None:
        while track.end - track.fed >= _WINDOW:
            track.vad.accept_waveform(np.ascontiguousarray(track.slice(track.fed, track.fed + _WINDOW)))
            track.fed += _WINDOW
            if not track.vad.empty():
                self._collect_finished(track)

    # -- decoding -----------------------------------------------------------

    def _clip(self, track: _Track, start: int, stop: int) -> np.ndarray:
        """Utterance audio with a little context; empty if it is only speaker bleed into the mic."""
        a, b = max(0, start - _PAD), stop + _PAD
        clip = track.slice(a, b)
        other = self._tracks.get("system")
        if track.name == "mic" and other is not None and other.active and self.config.echo_suppression:
            far = other.slice(a, b)
            if len(far) >= SR // 4:
                clip = suppress_speaker_bleed(clip, far)
        if len(clip) < SR // 5 or float(np.sqrt(np.mean(clip * clip) + 1e-12)) < 0.003:
            return np.zeros(0, dtype=np.float32)
        return np.ascontiguousarray(clip, dtype=np.float32)

    def _decode(self, clip: np.ndarray) -> str:
        t0 = time.perf_counter()
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SR, clip)
        self._recognizer.decode_stream(stream)
        text = _clean_asr_text(stream.result.text)
        self._decode_cost = 0.6 * self._decode_cost + 0.4 * (time.perf_counter() - t0)
        return self._glossary.apply_to_text(text) if text else ""

    def _emit_partials(self) -> None:
        interval = max(_MIN_PARTIAL_INTERVAL, 2.0 * self._decode_cost)
        # Remote side first, so a mic partial can be compared with what the speakers are playing
        for track in sorted(self._tracks.values(), key=lambda t: t.name == "mic"):
            if self._stop.is_set() or not track.vad.is_speech_detected():
                continue
            # Behind real time (slow CPU / model just loaded): only finished sentences count
            if self._elapsed() * SR - track.fed > 4 * SR:
                continue
            if time.monotonic() - track.last_partial < interval:
                continue
            start = int(track.vad.current_segment.start)
            clip = self._clip(track, start, track.fed)
            track.last_partial = time.monotonic()
            if len(clip) < SR // 2:
                continue
            # The model closes every clip with a full stop; mid-sentence that would be wrong
            text = self._decode(clip).rstrip("。.，,、 ")
            if not text or self._may_be_echo(track, text):
                continue
            if not track.uid:
                track.uid, self._next_uid = self._next_uid, self._next_uid + 1
            if not track.speaker and track.name == "mic" and self.mode == "dual":
                track.speaker = (self.config.my_speaker_name or "我").strip() or "我"
            if not track.speaker and not track.speaker_tried and len(clip) >= int(1.6 * SR):
                track.speaker_tried = True
                track.speaker = self._identify(track, clip, final=False)
            if text != track.last_text:
                track.last_text = text
                self._send(track, start / SR, track.fed / SR, track.speaker, text, final=False)

    def _collect_finished(self, track: _Track) -> None:
        while not track.vad.empty():
            seg = track.vad.front
            start, stop = int(seg.start), int(seg.start) + len(seg.samples)
            track.vad.pop()
            clip = self._clip(track, start, stop)
            text = self._decode(clip) if len(clip) else ""
            if text and self._is_echo(track, start / SR, stop / SR, text):
                text = ""
            if not text:
                self._retract(track)
                continue
            speaker = self._identify(track, clip, final=True)
            if not track.uid:
                track.uid, self._next_uid = self._next_uid, self._next_uid + 1
            self._send(track, start / SR, stop / SR, speaker, text, final=True)
            self._reset(track)

    def _retract(self, track: _Track) -> None:
        if track.uid and track.last_text:
            self._send(track, 0.0, 0.0, "", "", final=True)
        self._reset(track)

    @staticmethod
    def _reset(track: _Track) -> None:
        track.uid = 0
        track.speaker = ""
        track.speaker_tried = False
        track.last_text = ""

    def _send(self, track: _Track, start: float, end: float, speaker: str, text: str, final: bool) -> None:
        utt = LiveUtterance(track.uid, track.name, start, end, speaker, text, final)
        if final and text:
            self._finals.append(utt)
        self._on_update(utt)

    def _may_be_echo(self, track: _Track, text: str) -> bool:
        """For unfinished text: hold it back while it still resembles what the speakers are playing."""
        far = self._tracks.get("system")
        if track.name != "mic" or far is None or not self.config.echo_suppression:
            return False
        if not far.vad.is_speech_detected():
            return False
        mine, other = _plain(text), _plain(far.last_text)
        if not other:
            return True
        n = min(len(mine), len(other))
        return difflib.SequenceMatcher(None, mine[-n:], other[-n:]).ratio() > 0.5 or mine in other

    def _is_echo(self, track: _Track, start: float, end: float, text: str) -> bool:
        """Laptop speakers picked up by the mic: same words on both tracks at the same time."""
        if track.name != "mic" or "system" not in self._tracks or not self.config.echo_suppression:
            return False
        mine = _plain(text)
        candidates = [u.text for u in self._finals[-12:] if u.track == "system" and u.start < end and u.end > start]
        far = self._tracks["system"]
        if far.uid and far.last_text:
            candidates.append(far.last_text)
        for other in map(_plain, candidates):
            if len(mine) >= 4 and other and (
                mine in other or difflib.SequenceMatcher(None, mine, other).ratio() > 0.72
            ):
                return True
        return False

    # -- who is speaking ----------------------------------------------------

    def _identify(self, track: _Track, clip: np.ndarray, final: bool) -> str:
        """Known voiceprint → real name; my own mic → me; otherwise a running 发言人A/B/C label."""
        me = (self.config.my_speaker_name or "我").strip() or "我"
        is_my_mic = track.name == "mic" and self.mode == "dual"
        if not is_my_mic and not self.config.enable_diarization:
            return "电脑音频" if self.mode == "dual" else "发言人A"

        vec = None
        if len(clip) >= int(0.8 * SR):
            vec = self._transcriber._extract_embedding(self._extractor, clip)
        if vec is not None:
            matched = self._voiceprints.match_clusters(
                {0: vec}, threshold=float(np.clip(self.config.voiceprint_match_threshold, 0.30, 0.80))
            )
            if 0 in matched:
                return matched[0][0]
        if is_my_mic:
            return me

        fallback = self._clusters[-1][0] if self._clusters else _speaker_label(0)
        if vec is None:
            return fallback if final else ""
        if self._clusters:
            best = max(range(len(self._clusters)), key=lambda i: float(np.dot(self._clusters[i][1], vec)))
            label, mean, secs = self._clusters[best]
            now = len(clip) / SR
            odds = speakers.evidence(mean, secs, max(1, round(secs / 3)), vec, now, 1)
            if odds + speakers.leaning(self.config.speaker_similarity_threshold) >= 0:
                if final:
                    merged = mean * min(secs, 40.0) + vec * now
                    self._clusters[best] = (label, merged / (np.linalg.norm(merged) + 1e-8), secs + now)
                return label
            if final and len(clip) < int(1.5 * SR):
                return label  # too short to trust as a brand-new voice
        if not final:
            return ""
        limit = int(self.config.expected_speakers)
        if limit > 0 and len(self._clusters) >= limit:
            return max(self._clusters, key=lambda c: float(np.dot(c[1], vec)))[0]
        label = _speaker_label(len(self._clusters))
        self._clusters.append((label, vec, len(clip) / SR))
        return label
