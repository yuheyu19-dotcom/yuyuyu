"""Offline ASR (SenseVoiceSmall) + 3D-Speaker ERes2Net Voiceprint Diarization + Known-Speaker DB + Glossary."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import sherpa_onnx
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from app.audio_utils import TARGET_SAMPLE_RATE, load_audio_16k_mono, suppress_speaker_bleed
from app.config import AppConfig
from app.glossary import Glossary
from app.model_manager import ModelManager, ModelPaths
from app.models import TranscriptSegment
from app.voiceprint_db import VoiceprintDB


ProgressFn = Callable[[float, str], None]  # (percent 0..100, status_text)

_SPECIAL_TAG_RE = re.compile(r"<\|[^|]+\|>")
_PUNCT_ONLY_RE = re.compile(r"^[\s\W_]+$")


@dataclass
class _RawSpan:
    start: float
    end: float
    speaker_id: int


def _speaker_label(order_index: int, prefix: str = "发言人") -> str:
    """Convert 0-based speaker appearance order to '<prefix>A', '<prefix>B', ..."""
    if 0 <= order_index < 26:
        return f"{prefix}{chr(ord('A') + order_index)}"
    return f"{prefix}{order_index + 1}"


def _clean_asr_text(raw: str) -> str:
    text = _SPECIAL_TAG_RE.sub("", raw or "").strip()
    text = re.sub(r"\s+", " ", text).strip()
    if not text or _PUNCT_ONLY_RE.match(text):
        return ""
    return text


def _find_quiet_split(audio: np.ndarray, approx_sec: float, radius_sec: float = 0.45) -> float:
    """Snap a split boundary to the lowest-energy frame within +-radius_sec."""
    sr = TARGET_SAMPLE_RATE
    lo = max(0, int((approx_sec - radius_sec) * sr))
    hi = min(len(audio), int((approx_sec + radius_sec) * sr))
    win = int(0.08 * sr)
    if hi - lo <= win * 2:
        return approx_sec

    best_rms = float("inf")
    best_pos = int(approx_sec * sr)
    for pos in range(lo, hi - win, win // 2):
        rms = float(np.mean(audio[pos : pos + win] ** 2))
        if rms < best_rms:
            best_rms = rms
            best_pos = pos + win // 2
    return best_pos / sr


def _merge_and_split_spans(
    spans: list[_RawSpan],
    audio: np.ndarray,
    max_gap: float = 0.85,
    max_chunk_sec: float = 22.0,
    min_duration_sec: float = 0.25,
) -> list[_RawSpan]:
    """Merge adjacent same-speaker spans and split very long monologues cleanly."""
    filtered = [s for s in spans if (s.end - s.start) >= min_duration_sec]
    if not filtered:
        return []

    filtered.sort(key=lambda s: (s.start, s.end))

    # Step 1: merge close spans from the same speaker
    merged: list[_RawSpan] = [
        _RawSpan(filtered[0].start, filtered[0].end, filtered[0].speaker_id)
    ]
    for sp in filtered[1:]:
        prev = merged[-1]
        if (
            sp.speaker_id == prev.speaker_id
            and (sp.start - prev.end) <= max_gap
            and (sp.end - prev.start) <= max_chunk_sec
        ):
            prev.end = max(prev.end, sp.end)
        else:
            merged.append(_RawSpan(sp.start, sp.end, sp.speaker_id))

    # Step 2: split spans longer than max_chunk_sec near quietest point
    sr = TARGET_SAMPLE_RATE
    final_spans: list[_RawSpan] = []
    for sp in merged:
        cur_start = sp.start
        while (sp.end - cur_start) > max_chunk_sec:
            search_lo = int((cur_start + max_chunk_sec * 0.65) * sr)
            search_hi = min(len(audio), int((cur_start + max_chunk_sec) * sr))
            split_time = cur_start + max_chunk_sec
            if search_hi - search_lo > sr // 2:
                win = int(0.1 * sr)
                best_rms = float("inf")
                best_idx = search_hi
                for pos in range(search_lo, search_hi - win, win):
                    rms = float(np.mean(audio[pos : pos + win] ** 2))
                    if rms < best_rms:
                        best_rms = rms
                        best_idx = pos + win // 2
                split_time = best_idx / sr
            final_spans.append(_RawSpan(cur_start, split_time, sp.speaker_id))
            cur_start = split_time
        if (sp.end - cur_start) >= min_duration_sec:
            final_spans.append(_RawSpan(cur_start, sp.end, sp.speaker_id))

    return final_spans


class OfflineMeetingTranscriber:
    """Runs 100% offline SenseVoice ASR + 3D-Speaker ERes2Net voiceprint diarization & recognition."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._recognizer: sherpa_onnx.OfflineRecognizer | None = None
        self._loaded_key: tuple | None = None
        self._extractor: sherpa_onnx.SpeakerEmbeddingExtractor | None = None
        self._extractor_key: tuple | None = None

    def _get_model_paths(self) -> ModelPaths:
        mgr = ModelManager(self.config.models_dir)
        return mgr.resolve_paths()

    def _get_recognizer(self, paths: ModelPaths) -> sherpa_onnx.OfflineRecognizer:
        lang = "" if self.config.asr_language in ("", "auto") else self.config.asr_language
        key = (str(paths.sense_voice_model), lang, self.config.num_threads)
        if self._recognizer is not None and self._loaded_key == key:
            return self._recognizer

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(paths.sense_voice_model),
            tokens=str(paths.sense_voice_tokens),
            num_threads=max(1, int(self.config.num_threads)),
            use_itn=True,
            language=lang,
            provider="cpu",
            debug=False,
        )
        self._loaded_key = key
        return self._recognizer

    def _get_embedding_extractor(self, paths: ModelPaths) -> sherpa_onnx.SpeakerEmbeddingExtractor:
        key = (str(paths.speaker_embedding_model), self.config.num_threads)
        if self._extractor is not None and self._extractor_key == key:
            return self._extractor

        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(paths.speaker_embedding_model),
            num_threads=max(1, int(self.config.num_threads)),
            provider="cpu",
            debug=False,
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self._extractor_key = key
        return self._extractor

    def _extract_embedding(
        self,
        extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
        samples: np.ndarray,
    ) -> np.ndarray | None:
        """Compute an L2-normalized 3D-Speaker ERes2Net voiceprint vector."""
        if len(samples) < int(0.30 * TARGET_SAMPLE_RATE):
            return None
        if float(np.sqrt(np.mean(samples * samples) + 1e-12)) < 0.0025:
            return None
        stream = extractor.create_stream()
        stream.accept_waveform(TARGET_SAMPLE_RATE, np.ascontiguousarray(samples, dtype=np.float32))
        stream.input_finished()
        if not extractor.is_ready(stream):
            return None
        vec = np.asarray(extractor.compute(stream), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8 or not np.isfinite(norm):
            return None
        return vec / norm

    def extract_voiceprint_from_file(self, audio_path: str | Path) -> np.ndarray:
        """Extract a clean averaged L2-normalized voiceprint from a single-speaker voice clip."""
        paths = self._get_model_paths()
        audio, _ = load_audio_16k_mono(audio_path)
        if not self._has_signal(audio):
            raise ValueError("音频文件中未检测到有效人声")
        extractor = self._get_embedding_extractor(paths)
        vad_spans = self._detect_vad_spans(audio, paths, min_silence_duration=0.35, merge_gap=0.5)
        vecs: list[np.ndarray] = []
        sr = TARGET_SAMPLE_RATE
        for sp in vad_spans:
            v = self._extract_embedding(extractor, audio[int(sp.start * sr) : int(sp.end * sr)])
            if v is not None:
                vecs.append(v)
        if not vecs:
            v = self._extract_embedding(extractor, audio)
            if v is None:
                raise ValueError("音频过短或声音过小，无法提取声纹特征（建议 3 秒以上清晰人声）")
            return v
        mean_v = np.mean(vecs, axis=0)
        return mean_v / (float(np.linalg.norm(mean_v)) + 1e-8)

    def _detect_vad_spans(
        self,
        audio: np.ndarray,
        paths: ModelPaths,
        cancel_event: threading.Event | None = None,
        min_silence_duration: float = 0.40,
        max_speech_duration: float = 22.0,
        merge_gap: float = 0.70,
    ) -> list[_RawSpan]:
        vad_cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(paths.silero_vad_model),
                threshold=0.45,
                min_silence_duration=min_silence_duration,
                min_speech_duration=0.25,
                window_size=512,
                max_speech_duration=max_speech_duration,
            ),
            sample_rate=TARGET_SAMPLE_RATE,
            num_threads=1,
            provider="cpu",
            debug=False,
        )
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60.0)
        window = 512
        spans: list[_RawSpan] = []

        total_len = len(audio)
        pos = 0
        while pos < total_len:
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("用户取消了语音转写")
            chunk = audio[pos : pos + window]
            if len(chunk) < window:
                chunk = np.pad(chunk, (0, window - len(chunk)), mode="constant")
            vad.accept_waveform(chunk)
            pos += window

            while not vad.empty():
                seg = vad.front
                start_s = float(seg.start) / TARGET_SAMPLE_RATE
                end_s = start_s + float(len(seg.samples)) / TARGET_SAMPLE_RATE
                spans.append(_RawSpan(start=start_s, end=end_s, speaker_id=0))
                vad.pop()

        vad.flush()
        while not vad.empty():
            seg = vad.front
            start_s = float(seg.start) / TARGET_SAMPLE_RATE
            end_s = start_s + float(len(seg.samples)) / TARGET_SAMPLE_RATE
            spans.append(_RawSpan(start=start_s, end=end_s, speaker_id=0))
            vad.pop()

        if merge_gap > 0:
            return _merge_and_split_spans(spans, audio, max_gap=merge_gap, max_chunk_sec=max_speech_duration)
        return [s for s in spans if (s.end - s.start) >= 0.25]

    def _compute_single_centroid(
        self,
        audio: np.ndarray,
        spans: list[_RawSpan],
        paths: ModelPaths,
    ) -> dict[int, np.ndarray]:
        """Compute one representative L2-normalized voiceprint centroid for single-speaker spans."""
        extractor = self._get_embedding_extractor(paths)
        sr = TARGET_SAMPLE_RATE
        vecs: list[np.ndarray] = []
        for sp in spans:
            v = self._extract_embedding(extractor, audio[int(sp.start * sr) : int(sp.end * sr)])
            if v is not None:
                vecs.append(v)
        if not vecs:
            return {}
        mean_v = np.mean(vecs, axis=0)
        norm = float(np.linalg.norm(mean_v))
        return {0: mean_v / norm} if norm > 1e-8 else {}

    def _split_long_turns_by_timbre(
        self,
        audio: np.ndarray,
        vad_spans: list[_RawSpan],
        extractor: sherpa_onnx.SpeakerEmbeddingExtractor,
        sim_threshold: float,
        cancel_event: threading.Event | None,
    ) -> list[tuple[float, float]]:
        """Detect mid-turn speaker changes inside long continuous speech using ERes2Net windows."""
        sr = TARGET_SAMPLE_RATE
        win_sec = 2.4
        min_tail_sec = 1.4
        turns: list[tuple[float, float]] = []

        for sp in vad_spans:
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("用户取消了语音转写")
            dur = sp.end - sp.start
            if dur <= 4.2:
                turns.append((sp.start, sp.end))
                continue

            sub_bounds: list[tuple[float, float]] = []
            cur = sp.start
            while cur < sp.end:
                nxt = min(sp.end, cur + win_sec)
                if sp.end - nxt < min_tail_sec:
                    nxt = sp.end
                sub_bounds.append((cur, nxt))
                cur = nxt

            sub_embs = [
                self._extract_embedding(extractor, audio[int(a * sr) : int(b * sr)])
                for a, b in sub_bounds
            ]

            cur_start, cur_end = sub_bounds[0]
            cur_embs = [sub_embs[0]] if sub_embs[0] is not None else []

            for i in range(1, len(sub_bounds)):
                a, b = sub_bounds[i]
                emb = sub_embs[i]
                if emb is None or not cur_embs:
                    cur_end = b
                    if emb is not None:
                        cur_embs.append(emb)
                    continue

                prev_emb = cur_embs[-1]
                mean_emb = np.mean(cur_embs, axis=0)
                mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-8)

                sim_prev = float(np.dot(prev_emb, emb))
                sim_mean = float(np.dot(mean_emb, emb))
                if max(sim_prev, sim_mean) >= sim_threshold:
                    cur_end = b
                    cur_embs.append(emb)
                else:
                    split_t = _find_quiet_split(audio, a, radius_sec=0.45)
                    split_t = max(cur_start + 0.5, min(b - 0.5, split_t))
                    turns.append((cur_start, split_t))
                    cur_start = split_t
                    cur_end = b
                    cur_embs = [emb]

            turns.append((cur_start, cur_end))

        return turns

    def _diarize_by_voiceprint(
        self,
        audio: np.ndarray,
        paths: ModelPaths,
        progress_cb: ProgressFn | None,
        progress_start: float,
        progress_end: float,
        label_prefix: str,
        cancel_event: threading.Event | None,
    ) -> tuple[list[_RawSpan], dict[int, np.ndarray]]:
        """Separate speakers by voice timbre and return (spans, cluster_centroids)."""
        if progress_cb:
            progress_cb(progress_start, f"{label_prefix}正在进行语音活动检测（VAD）...")

        vad_spans = self._detect_vad_spans(
            audio,
            paths,
            cancel_event=cancel_event,
            min_silence_duration=0.35,
            max_speech_duration=18.0,
            merge_gap=0.0,
        )
        if not vad_spans:
            return [], {}

        if progress_cb:
            p_mid1 = progress_start + (progress_end - progress_start) * 0.25
            progress_cb(p_mid1, f"{label_prefix}正在加载阿里 3D-Speaker 声纹模型...")

        extractor = self._get_embedding_extractor(paths)
        sim_th = float(np.clip(self.config.speaker_similarity_threshold, 0.18, 0.72))

        if progress_cb:
            p_mid2 = progress_start + (progress_end - progress_start) * 0.45
            progress_cb(p_mid2, f"{label_prefix}正在检测连续对话中的音色切换点...")

        turns = self._split_long_turns_by_timbre(
            audio=audio,
            vad_spans=vad_spans,
            extractor=extractor,
            sim_threshold=sim_th,
            cancel_event=cancel_event,
        )
        if not turns:
            return [], {}

        sr = TARGET_SAMPLE_RATE
        turn_embs: list[np.ndarray | None] = []
        n_turns = len(turns)
        for idx, (a, b) in enumerate(turns):
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("用户取消了语音转写")
            sl = audio[int(a * sr) : int(b * sr)]
            turn_embs.append(self._extract_embedding(extractor, sl))
            if progress_cb and (idx % 3 == 0 or idx == n_turns - 1):
                frac = 0.45 + 0.45 * ((idx + 1) / float(n_turns))
                pct = progress_start + frac * (progress_end - progress_start)
                progress_cb(pct, f"{label_prefix}提取声纹特征 ({idx + 1}/{n_turns})...")

        anchor_indices = [
            i for i, ((a, b), e) in enumerate(zip(turns, turn_embs))
            if e is not None and (b - a) >= 0.80
        ]
        if not anchor_indices:
            anchor_indices = [i for i, e in enumerate(turn_embs) if e is not None]

        if not anchor_indices:
            return [_RawSpan(start=a, end=b, speaker_id=0) for a, b in turns], {}

        if progress_cb:
            p_clust = progress_start + (progress_end - progress_start) * 0.94
            progress_cb(p_clust, f"{label_prefix}正在执行声纹余弦聚类与熟人匹配...")

        anchor_labels: dict[int, int] = {}
        if len(anchor_indices) == 1:
            anchor_labels[anchor_indices[0]] = 0
        else:
            mat = np.stack([turn_embs[i] for i in anchor_indices])  # type: ignore[arg-type]
            dists = np.clip(pdist(mat, metric="cosine"), 0.0, 2.0)
            Z = linkage(dists, method="average")

            expected = int(self.config.expected_speakers)
            if expected > 0:
                k = min(expected, len(anchor_indices))
                raw_ids = fcluster(Z, t=k, criterion="maxclust")
            else:
                dist_threshold = max(0.10, min(0.95, 1.0 - sim_th))
                raw_ids = fcluster(Z, t=dist_threshold, criterion="distance")

            for idx_pos, cid in zip(anchor_indices, raw_ids):
                anchor_labels[idx_pos] = int(cid) - 1

        cluster_vecs: dict[int, list[np.ndarray]] = {}
        for i, cid in anchor_labels.items():
            vec = turn_embs[i]
            if vec is not None:
                cluster_vecs.setdefault(cid, []).append(vec)
        centroids: dict[int, np.ndarray] = {}
        for cid, vecs in cluster_vecs.items():
            c = np.mean(vecs, axis=0)
            centroids[cid] = c / (np.linalg.norm(c) + 1e-8)

        final_labels: list[int] = [0] * n_turns
        for i in range(n_turns):
            if i in anchor_labels:
                final_labels[i] = anchor_labels[i]
                continue
            emb = turn_embs[i]
            if emb is not None and centroids:
                best_cid = max(centroids, key=lambda c: float(np.dot(centroids[c], emb)))
                best_sim = float(np.dot(centroids[best_cid], emb))
                if best_sim >= sim_th - 0.12 or int(self.config.expected_speakers) > 0:
                    final_labels[i] = best_cid
                    continue
            a, b = turns[i]
            mid = 0.5 * (a + b)
            nearest = min(
                anchor_indices,
                key=lambda ai: min(abs(turns[ai][0] - mid), abs(turns[ai][1] - mid)),
            )
            final_labels[i] = anchor_labels[nearest]

        raw_spans = [
            _RawSpan(start=a, end=b, speaker_id=cid)
            for (a, b), cid in zip(turns, final_labels)
        ]
        merged_spans = _merge_and_split_spans(raw_spans, audio, max_gap=0.85, max_chunk_sec=22.0)
        return merged_spans, centroids

    def _build_speaker_name_map(
        self,
        spans: list[_RawSpan],
        centroids: dict[int, np.ndarray],
        prefix: str,
        single_fallback_name: str | None = None,
        reserved_names: set[str] | None = None,
    ) -> tuple[dict[int, str], dict[str, list[float]]]:
        """Match speaker clusters against local VoiceprintDB and assign clean fallback names."""
        vp_db = VoiceprintDB(self.config.voiceprints_path)
        matched = vp_db.match_clusters(
            centroids,
            threshold=float(np.clip(self.config.voiceprint_match_threshold, 0.30, 0.80)),
        )

        # Avoid colliding with already-claimed known names from another track
        used_names = set(reserved_names or set())
        ordered_cids: list[int] = []
        for sp in spans:
            if sp.speaker_id not in ordered_cids:
                ordered_cids.append(sp.speaker_id)

        id_to_name: dict[int, str] = {}
        unknown_counter = 0
        for cid in ordered_cids:
            if cid in matched and matched[cid][0] not in used_names:
                name = matched[cid][0]
                id_to_name[cid] = name
                used_names.add(name)
            elif len(ordered_cids) == 1 and single_fallback_name:
                id_to_name[cid] = single_fallback_name
                used_names.add(single_fallback_name)
            else:
                while True:
                    cand = _speaker_label(unknown_counter, prefix=prefix)
                    unknown_counter += 1
                    if cand not in used_names:
                        id_to_name[cid] = cand
                        used_names.add(cand)
                        break

        name_to_emb: dict[str, list[float]] = {}
        for cid, name in id_to_name.items():
            if cid in centroids:
                name_to_emb[name] = [round(float(x), 6) for x in centroids[cid].tolist()]

        return id_to_name, name_to_emb

    def _transcribe_spans(
        self,
        audio: np.ndarray,
        spans: list[_RawSpan],
        recognizer: sherpa_onnx.OfflineRecognizer,
        speaker_mapper: Callable[[int], str],
        glossary: Glossary,
        track_name: str,
        progress_cb: ProgressFn | None,
        progress_start: float,
        progress_end: float,
        label_prefix: str,
        cancel_event: threading.Event | None,
    ) -> list[TranscriptSegment]:
        if not spans:
            return []

        sr = TARGET_SAMPLE_RATE
        pad_samples = int(0.10 * sr)
        n_total = len(spans)
        results: list[TranscriptSegment] = []

        for idx, sp in enumerate(spans):
            if cancel_event and cancel_event.is_set():
                raise RuntimeError("用户取消了语音转写")

            s_idx = max(0, int(round(sp.start * sr)) - pad_samples)
            e_idx = min(len(audio), int(round(sp.end * sr)) + pad_samples)
            if e_idx - s_idx < int(0.20 * sr):
                continue

            slice_audio = np.ascontiguousarray(audio[s_idx:e_idx], dtype=np.float32)
            if float(np.sqrt(np.mean(slice_audio * slice_audio) + 1e-12)) < 0.003:
                continue

            stream = recognizer.create_stream()
            stream.accept_waveform(sr, slice_audio)
            recognizer.decode_stream(stream)
            text = _clean_asr_text(stream.result.text)
            if text:
                text = glossary.apply_to_text(text)
                results.append(
                    TranscriptSegment(
                        start=round(sp.start, 2),
                        end=round(sp.end, 2),
                        speaker=speaker_mapper(sp.speaker_id),
                        text=text,
                        track=track_name,
                    )
                )

            if progress_cb:
                frac = (idx + 1) / float(n_total)
                pct = progress_start + frac * (progress_end - progress_start)
                progress_cb(pct, f"{label_prefix}离线语音转写 ({idx + 1}/{n_total})...")

        return results

    def _has_signal(self, audio: np.ndarray) -> bool:
        if audio.size < TARGET_SAMPLE_RATE // 4:
            return False
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-12))
        return peak > 0.015 and rms > 0.001

    def transcribe_single_file(
        self,
        audio_path: str | Path,
        progress_cb: ProgressFn | None = None,
        cancel_event: threading.Event | None = None,
        force_speaker_name: str | None = None,
    ) -> tuple[list[TranscriptSegment], float, dict[str, list[float]]]:
        """Transcribe a single audio/video file with voiceprint diarization, known-speaker ID, and glossary."""
        paths = self._get_model_paths()
        glossary = Glossary.load(self.config.glossary_path)
        if progress_cb:
            progress_cb(3.0, "正在读取并解码音频文件...")

        audio, duration = load_audio_16k_mono(audio_path)
        if not self._has_signal(audio):
            if progress_cb:
                progress_cb(100.0, "未检测到有效语音信号")
            return [], duration, {}

        if progress_cb:
            progress_cb(8.0, "正在加载 SenseVoice 离线语音识别引擎...")
        recognizer = self._get_recognizer(paths)

        use_diar = self.config.enable_diarization and force_speaker_name is None
        if use_diar:
            spans, centroids = self._diarize_by_voiceprint(
                audio=audio,
                paths=paths,
                progress_cb=progress_cb,
                progress_start=10.0,
                progress_end=55.0,
                label_prefix="",
                cancel_event=cancel_event,
            )
            id_to_name, speaker_embs = self._build_speaker_name_map(
                spans=spans,
                centroids=centroids,
                prefix="发言人",
            )
            mapper = lambda raw_id: id_to_name.get(raw_id, "发言人A")
        else:
            if progress_cb:
                progress_cb(20.0, "正在进行 Silero VAD 语音切分...")
            spans = self._detect_vad_spans(audio, paths, cancel_event)
            centroids = self._compute_single_centroid(audio, spans, paths)
            sp_name = force_speaker_name or "发言人A"
            speaker_embs = (
                {sp_name: [round(float(x), 6) for x in centroids[0].tolist()]}
                if 0 in centroids
                else {}
            )
            mapper = lambda _: sp_name

        segments = self._transcribe_spans(
            audio=audio,
            spans=spans,
            recognizer=recognizer,
            speaker_mapper=mapper,
            glossary=glossary,
            track_name="mixed",
            progress_cb=progress_cb,
            progress_start=56.0 if use_diar else 35.0,
            progress_end=98.0,
            label_prefix="",
            cancel_event=cancel_event,
        )

        if progress_cb:
            progress_cb(100.0, f"转写完成，共识别 {len(segments)} 段发言")
        return segments, duration, speaker_embs

    def transcribe_dual_tracks(
        self,
        mic_path: str | Path | None,
        system_path: str | Path | None,
        progress_cb: ProgressFn | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[list[TranscriptSegment], float, dict[str, list[float]]]:
        """Transcribe dual-track meeting with voiceprint matching on both Mic and System tracks."""
        has_mic = bool(mic_path and Path(mic_path).exists())
        has_sys = bool(system_path and Path(system_path).exists())

        if has_mic and not has_sys:
            return self.transcribe_single_file(
                mic_path,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                force_speaker_name=None,
            )
        if has_sys and not has_mic:
            return self.transcribe_single_file(
                system_path,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                force_speaker_name=None,
            )
        if not has_mic and not has_sys:
            raise FileNotFoundError("未找到录音文件。")

        paths = self._get_model_paths()
        glossary = Glossary.load(self.config.glossary_path)
        if progress_cb:
            progress_cb(3.0, "正在读取双轨录音（本机麦克风 + 电脑系统音）...")

        mic_audio, mic_dur = load_audio_16k_mono(mic_path)  # type: ignore[arg-type]
        sys_audio, sys_dur = load_audio_16k_mono(system_path)  # type: ignore[arg-type]
        duration = max(mic_dur, sys_dur)

        mic_active = self._has_signal(mic_audio)
        sys_active = self._has_signal(sys_audio)
        if not mic_active and not sys_active:
            if progress_cb:
                progress_cb(100.0, "录音中未检测到有效语音信号")
            return [], duration, {}

        if mic_active and sys_active and self.config.echo_suppression:
            if progress_cb:
                progress_cb(6.0, "正在执行扬声器串音抑制（防回声重复识别）...")
            mic_audio = suppress_speaker_bleed(mic_audio, sys_audio)
            mic_active = self._has_signal(mic_audio)

        if progress_cb:
            progress_cb(10.0, "正在加载 SenseVoice 离线语音识别模型...")
        recognizer = self._get_recognizer(paths)

        all_segments: list[TranscriptSegment] = []
        all_embeddings: dict[str, list[float]] = {}
        claimed_names: set[str] = set()
        mic_multi_speakers = False

        # Track 1: Local microphone
        if mic_active:
            my_name = (self.config.my_speaker_name or "我").strip() or "我"
            if self.config.diarize_mic_in_dual and self.config.enable_diarization:
                mic_spans, mic_centroids = self._diarize_by_voiceprint(
                    audio=mic_audio,
                    paths=paths,
                    progress_cb=progress_cb,
                    progress_start=12.0,
                    progress_end=28.0 if sys_active else 55.0,
                    label_prefix="[本地麦克风] ",
                    cancel_event=cancel_event,
                )
                distinct_mic_ids = {sp.speaker_id for sp in mic_spans}
                mic_multi_speakers = len(distinct_mic_ids) >= 2
                mic_id_map, mic_embs = self._build_speaker_name_map(
                    spans=mic_spans,
                    centroids=mic_centroids,
                    prefix="本地发言人",
                    single_fallback_name=my_name,
                    reserved_names=claimed_names,
                )
                claimed_names.update(mic_id_map.values())
                all_embeddings.update(mic_embs)
                mic_mapper = lambda raw_id: mic_id_map.get(raw_id, my_name)
            else:
                if progress_cb:
                    progress_cb(14.0, "正在切分本机麦克风语音...")
                mic_spans = self._detect_vad_spans(mic_audio, paths, cancel_event)
                mic_centroids = self._compute_single_centroid(mic_audio, mic_spans, paths)
                mic_id_map, mic_embs = self._build_speaker_name_map(
                    spans=mic_spans,
                    centroids=mic_centroids,
                    prefix="本地发言人",
                    single_fallback_name=my_name,
                    reserved_names=claimed_names,
                )
                claimed_names.update(mic_id_map.values())
                all_embeddings.update(mic_embs)
                mic_mapper = lambda raw_id: mic_id_map.get(raw_id, my_name)

            mic_segments = self._transcribe_spans(
                audio=mic_audio,
                spans=mic_spans,
                recognizer=recognizer,
                speaker_mapper=mic_mapper,
                glossary=glossary,
                track_name="mic",
                progress_cb=progress_cb,
                progress_start=28.0 if (self.config.diarize_mic_in_dual and sys_active) else 18.0,
                progress_end=45.0 if sys_active else 98.0,
                label_prefix="[本机麦克风] ",
                cancel_event=cancel_event,
            )
            all_segments.extend(mic_segments)

        # Track 2: Computer System Audio
        if sys_active:
            start_p = 46.0 if mic_active else 12.0
            if self.config.enable_diarization:
                sys_spans, sys_centroids = self._diarize_by_voiceprint(
                    audio=sys_audio,
                    paths=paths,
                    progress_cb=progress_cb,
                    progress_start=start_p,
                    progress_end=72.0,
                    label_prefix="[电脑音频] ",
                    cancel_event=cancel_event,
                )
                sys_prefix = "电脑发言人" if mic_multi_speakers else "发言人"
                sys_id_map, sys_embs = self._build_speaker_name_map(
                    spans=sys_spans,
                    centroids=sys_centroids,
                    prefix=sys_prefix,
                    reserved_names=claimed_names,
                )
                claimed_names.update(sys_id_map.values())
                all_embeddings.update(sys_embs)
                sys_mapper = lambda raw_id: sys_id_map.get(raw_id, "发言人A")
            else:
                if progress_cb:
                    progress_cb(start_p + 5.0, "正在切分电脑系统声音...")
                sys_spans = self._detect_vad_spans(sys_audio, paths, cancel_event)
                sys_centroids = self._compute_single_centroid(sys_audio, sys_spans, paths)
                if 0 in sys_centroids:
                    all_embeddings["电脑音频"] = [round(float(x), 6) for x in sys_centroids[0].tolist()]
                sys_mapper = lambda _: "电脑音频"

            sys_segments = self._transcribe_spans(
                audio=sys_audio,
                spans=sys_spans,
                recognizer=recognizer,
                speaker_mapper=sys_mapper,
                glossary=glossary,
                track_name="system",
                progress_cb=progress_cb,
                progress_start=73.0,
                progress_end=98.0,
                label_prefix="[电脑音频] ",
                cancel_event=cancel_event,
            )
            all_segments.extend(sys_segments)

        all_segments.sort(key=lambda s: (s.start, s.end))
        if progress_cb:
            progress_cb(100.0, f"双轨转写完成，共识别 {len(all_segments)} 段发言")
        return all_segments, duration, all_embeddings
