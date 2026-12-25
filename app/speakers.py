"""Who is who: decide how many people spoke, and which turn belongs to whom.

A voiceprint of a two-second remark is mostly noise: the same person scores about 0.35 against themselves,
strangers about 0.13, while ten seconds of speech reach 0.7. So similarity is always judged against what the
length of the speech allows, and another person is only added when there is real evidence for one.
"""

from __future__ import annotations

import numpy as np
import sherpa_onnx

SR = 16000
WINDOW = 10.0  # seconds the change detector looks at in one go

_NOISE = 2.8  # seconds of speech at which half of a voiceprint is noise
_MOOD = .12  # how much one person varies from turn to turn, however long they speak
_STRANGER = .14  # usual similarity of two different people
_SPREAD = .10
_LEAN = 3.0  # how strongly to prefer fewer people
_BOND = 2.5  # what the change detector's opinion on two turns in one window is worth


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (float(np.linalg.norm(v)) + 1e-9)


def evidence(a: np.ndarray, a_secs: float, a_turns: int, b: np.ndarray, b_secs: float, b_turns: int) -> float:
    """Log odds that two voiceprints are one person; above zero means yes."""
    same = 1 / np.sqrt((1 + _MOOD / a_turns + _NOISE / a_secs) * (1 + _MOOD / b_turns + _NOISE / b_secs))
    same = max(float(same), _STRANGER + .06)
    return (same - _STRANGER) / _SPREAD**2 * (float(a @ b) - (same + _STRANGER) / 2)


def leaning(sensitivity: float) -> float:
    """The 区分灵敏度 setting (0.36 is neutral, higher splits more readily)."""
    return _LEAN - (float(np.clip(sensitivity, .18, .72)) - .36) * 25


def group(vecs, secs, count: int = 0, lean: float = _LEAN, bond: np.ndarray | None = None) -> np.ndarray:
    """One person number per turn. ``count`` fixes how many people there are; 0 finds out."""
    n = len(vecs)
    vecs, secs = np.stack(vecs), np.maximum(np.asarray(secs, float), .1)
    if bond is None:
        bond = np.zeros((n, n))

    def voice(turns) -> np.ndarray:
        return _unit((vecs[turns] * secs[turns][:, None]).sum(0))

    def agree(a, b) -> float:
        return evidence(voice(a), secs[a].sum(), len(a), voice(b), secs[b].sum(), len(b)) + bond[np.ix_(a, b)].sum()

    people = [[i] for i in range(n)]
    table = np.full((n, n), -np.inf)
    for i in range(n):
        for j in range(i):
            table[i, j] = table[j, i] = agree(people[i], people[j])
    alive = list(range(n))
    while len(alive) > max(1, count):
        part = table[np.ix_(alive, alive)]
        k = int(np.argmax(part))
        if count <= 0 and part.flat[k] + lean < 0:
            break
        i, j = alive[k // len(alive)], alive[k % len(alive)]
        people[i] = people[i] + people[j]
        alive.remove(j)
        for m in alive:
            if m != i:
                table[i, m] = table[m, i] = agree(people[i], people[m])
    labels = np.zeros(n, int)
    for k, i in enumerate(alive):
        labels[people[i]] = k

    for _ in range(8):  # look at every turn again, now that the voices are known better
        again = labels.copy()
        for i in range(n):
            if (labels == labels[i]).sum() == 1:
                continue
            others = {k: [j for j in np.flatnonzero(labels == k) if j != i] for k in range(len(alive))}
            again[i] = max((k for k in others if others[k]), key=lambda k: agree([i], others[k]))
        if (again == labels).all():
            break
        labels = again

    if count <= 0:  # a cough or a single "嗯" is not one more person
        spoken = {k: secs[labels == k].sum() for k in set(labels.tolist())}
        need = max(1.5, min(3.0, .03 * secs.sum()))
        big = {k: voice(np.flatnonzero(labels == k)) for k, s in spoken.items() if s >= need}
        if big:
            for i in range(n):
                if labels[i] not in big:
                    labels[i] = max(big, key=lambda k: float(big[k] @ vecs[i]))
    order: dict[int, int] = {}
    return np.array([order.setdefault(int(k), len(order)) for k in labels])


class ChangeDetector:
    """Hears where one voice takes over from another (Pyannote segmentation, ten seconds at a time)."""

    def __init__(self, segmentation: str, embedding: str, threads: int) -> None:
        threads = max(1, int(threads))
        self._model = sherpa_onnx.OfflineSpeakerDiarization(sherpa_onnx.OfflineSpeakerDiarizationConfig(
            segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=segmentation),
                num_threads=threads),
            embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=embedding, num_threads=threads),
            clustering=sherpa_onnx.FastClusteringConfig(num_clusters=-1, threshold=1e-4),  # keep every voice apart
            min_duration_on=.2, min_duration_off=.3))

    def _voices(self, audio: np.ndarray, start: float) -> list[tuple[float, float, int]]:
        clip = audio[int(start * SR) : int((start + WINDOW) * SR)]
        if len(clip) < SR // 2:
            return []
        found = self._model.process(np.ascontiguousarray(clip, dtype=np.float32)).sort_by_start_time()
        return [(start + s.start, start + s.end, s.speaker) for s in found]

    def cut(self, audio: np.ndarray, spans, check=lambda: None) -> list[tuple[float, float, int, int]]:
        """Split speech where the voice changes: (start, end, window, voice within that window)."""
        turns: list[tuple[float, float, int, int]] = []
        window, until, voices = -1, -1.0, []
        for start, end in spans:
            at = start
            while at < end - 1e-3:
                if at >= until - .3:
                    check()
                    window, until, voices = window + 1, at + WINDOW, self._voices(audio, at)
                stop = end if end - min(end, until) < .8 else until
                turns += [(at + i / 100, at + j / 100, window, k) for i, j, k in _runs(voices, at, stop)]
                at = stop
        return turns


def _runs(voices, start: float, stop: float, least: int = 60) -> list[list[int]]:
    """Stretches of one voice between two moments, in hundredths of a second, none shorter than ``least``."""
    n = max(1, round((stop - start) * 100))
    line = np.full(n, -1)
    for a, b, k in sorted(voices, key=lambda v: v[0] - v[1]):  # where two overlap, the shorter one is heard
        i, j = int((a - start) * 100), int((b - start) * 100)
        if j > 0 and i < n:
            line[max(0, i) : min(n, j)] = k
    runs: list[list[int]] = []
    for q, k in enumerate(line.tolist()):
        if runs and (k == -1 or runs[-1][2] in (k, -1)):
            runs[-1][1] = q + 1
            runs[-1][2] = k if k != -1 else runs[-1][2]
        else:
            runs.append([q, q + 1, k])
    while len(runs) > 1 and min(r[1] - r[0] for r in runs) < least:
        i = min(range(len(runs)), key=lambda x: runs[x][1] - runs[x][0])
        near = [x for x in (i - 1, i + 1) if 0 <= x < len(runs)]
        j = max(near, key=lambda x: runs[x][1] - runs[x][0])
        runs[j] = [min(runs[i][0], runs[j][0]), max(runs[i][1], runs[j][1]), runs[j][2]]
        del runs[i]
        joined = [runs[0]]
        for r in runs[1:]:
            if r[2] == joined[-1][2]:
                joined[-1][1] = r[1]
            else:
                joined.append(r)
        runs = joined
    return runs


def bonds(turns) -> np.ndarray:
    """The change detector's opinion on every pair of turns it heard within one window."""
    w, v = np.array([t[2] for t in turns]), np.array([t[3] for t in turns])
    known = (w[:, None] == w) & (v[:, None] >= 0) & (v >= 0)
    out = np.where(known, np.where(v[:, None] == v, _BOND, -_BOND), 0.0)
    np.fill_diagonal(out, 0.0)
    return out
