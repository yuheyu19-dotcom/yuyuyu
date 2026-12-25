"""Pictures computed from a meeting: who spoke, and when.

The interface itself is black, white and grey; every color in it comes from these pictures. Each voice is a
bundle of light: it swells while that person talks and thins out while they listen. Nothing here is random —
the same meeting always gives the same picture.
"""

from __future__ import annotations

import math
import queue
import threading
from functools import lru_cache

import numpy as np
from PySide6.QtCore import QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap

Span = tuple[int, float, float]  # (voice, from, to), both within 0..1 of the meeting

# One hue per voice, in order of appearance: (on black, on white)
HUES: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = [
    ((110, 150, 255), (44, 84, 220)),
    ((255, 140, 90), (226, 96, 30)),
    ((190, 120, 255), (132, 60, 210)),
    ((90, 215, 225), (14, 150, 165)),
    ((255, 110, 150), (214, 44, 96)),
    ((235, 205, 95), (176, 130, 10)),
]
TILE = (13, 13, 17)  # small covers stay dark in both themes, like a photo would

# Shown until there is a meeting to draw: three people, one leading
SAMPLE: tuple[Span, ...] = (
    (0, .00, .10), (1, .11, .17), (0, .18, .27), (2, .28, .39), (0, .40, .44), (1, .45, .60),
    (2, .59, .64), (0, .65, .74), (1, .75, .79), (2, .80, .92), (0, .93, 1.0),
)


def talk_spans(segments, duration: float = 0.0, limit: int = 160) -> tuple[Span, ...]:
    """Who spoke when, small enough to keep in memory for every meeting in the list."""
    turns = [(s.speaker, float(s.start), float(s.end)) for s in segments if s.end > s.start]
    if not turns:
        return ()
    first = min(t[1] for t in turns)
    total = max(max(t[2] for t in turns) - first, 1e-3)
    order: dict[str, int] = {}
    merged: list[list] = []
    gap = total / limit
    for who, a, b in sorted(turns, key=lambda t: t[1]):
        voice = order.setdefault(who, len(order))
        if merged and merged[-1][0] == voice and a - merged[-1][2] <= gap:
            merged[-1][2] = max(merged[-1][2], b)
        else:
            merged.append([voice, a, b])
    if len(merged) > limit:  # keep the longest turns, still in order
        floor = sorted((m[2] - m[1] for m in merged), reverse=True)[limit - 1]
        merged = [m for m in merged if m[2] - m[1] >= floor][:limit]
    return tuple((v, round((a - first) / total, 4), round((b - first) / total, 4)) for v, a, b in merged)


def _seed(spans) -> int:
    value = 2166136261
    for v, a, b in spans:
        for part in (v, int(a * 9999), int(b * 9999)):
            value = ((value ^ part) * 16777619) & 0xFFFFFFFF
    return value


def _envelopes(spans, n: int, soft: float) -> np.ndarray:
    """How present each voice is along the meeting, 0..1, with soft shoulders."""
    voices = max((s[0] for s in spans), default=-1) + 1
    env = np.zeros((voices, n), np.float32)
    x = np.linspace(0, 1, n, dtype=np.float32)
    for v, a, b in spans:
        rise = 1 / (1 + np.exp(np.clip((a - x) / soft, -40, 40)))
        fall = 1 / (1 + np.exp(np.clip((x - b) / soft, -40, 40)))
        env[v] = np.maximum(env[v], rise * fall)
    return np.clip(env, 0, 1)


def _blur(img: np.ndarray, radius: int) -> np.ndarray:
    """Three box passes on both axes, close enough to a gaussian."""
    if radius < 1:
        return img
    for _ in range(2):  # one pair of axes per turn, so every pass runs along the fast axis
        k = 2 * radius + 1
        for _ in range(3):
            c = np.cumsum(np.pad(img, ((radius + 1, radius), (0, 0), (0, 0))), axis=0, dtype=np.float32)
            img = (c[k:] - c[:-k]) / k
        img = img.transpose(1, 0, 2)
    return img


def _shrink(img: np.ndarray, f: int) -> np.ndarray:
    h, w = img.shape[0] // f * f, img.shape[1] // f * f
    return img[:h, :w].reshape(h // f, f, w // f, f, -1).mean(axis=(1, 3))


def _splat(w: int, h: int, px, py, rgb) -> np.ndarray:
    """Add points of light with sub-pixel placement."""
    x0, y0 = np.floor(px).astype(np.int32), np.floor(py).astype(np.int32)
    fx, fy = px - x0, py - y0
    out = np.zeros((h * w, 3), np.float32)
    for dx, dy, share in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        x, y = x0 + dx, y0 + dy
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        at = y[ok] * w + x[ok]
        for c in range(3):
            out[:, c] += np.bincount(at, weights=(rgb[:, c] * share)[ok], minlength=h * w).astype(np.float32)
    return out.reshape(h, w, 3)


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear enlargement."""
    H, W = img.shape[:2]
    y = np.clip((np.arange(h) + .5) * H / h - .5, 0, H - 1)
    x = np.clip((np.arange(w) + .5) * W / w - .5, 0, W - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    fy, fx = (y - y0)[:, None, None].astype(np.float32), (x - x0)[None, :, None].astype(np.float32)
    rows0, rows1 = img[y0], img[y1]
    top = rows0[:, x0] * (1 - fx) + rows0[:, x1] * fx
    low = rows1[:, x0] * (1 - fx) + rows1[:, x1] * fx
    return top * (1 - fy) + low * fy


def _develop(light: np.ndarray, dark: bool, base) -> np.ndarray:
    """Turn piled-up light into pixels: bright cores go white on black, ink pools on white."""
    base = np.array(base, np.float32)
    if dark:
        lit = 1 - np.exp(-light)
        return np.clip(base + (255 - base) * lit, 0, 255)
    return np.clip(base * np.exp(-light), 0, 255)


def _to_image(rgb: np.ndarray) -> QImage:
    h, w = rgb.shape[:2]
    buf = np.empty((h, w, 4), np.uint8)
    buf[..., 0], buf[..., 1], buf[..., 2], buf[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
    return QImage(buf.tobytes(), w, h, w * 4, QImage.Format.Format_RGB32).copy()


def tint(voice: int, dark: bool) -> np.ndarray:
    on_black, on_white = HUES[voice % len(HUES)]
    c = np.array(on_black if dark else on_white, np.float32) / 255
    return c if dark else 1 - c * .92  # on white the picture is ink, so work with what it absorbs


def bundles(spans) -> tuple[np.random.Generator, np.ndarray, list[tuple[float, tuple, np.ndarray]]]:
    """How each voice of a meeting flows: (lane, three frequencies, four phases), plus who is present when."""
    rng = np.random.default_rng(_seed(spans))
    env = _envelopes(spans, 1024, .012)
    voices = len(env)
    shapes = []
    for v in range(voices):
        lane = .40 + .20 * ((v + .5) / voices - .5) * min(voices, 4)
        phase = rng.uniform(0, 2 * math.pi, 4)
        shapes.append((lane, (rng.uniform(1.1, 1.9), rng.uniform(2.6, 4.0), rng.uniform(9, 14)), phase))
    return rng, env, shapes


def grains(spans, total: int = 120_000) -> tuple[np.ndarray, np.ndarray, int]:
    """The same picture as loose grains for the graphics card (see ``stage.py``), in random order.

    Returns eight numbers per grain, the presence of every voice, and how many grains one voice has."""
    rng, env, shapes = bundles(spans)
    each = min(42_000, total // len(shapes))
    sparks = each // 28
    rows = []
    for v in range(len(shapes)):
        n = each + sparks
        g = np.empty((n, 8), np.float32)
        loose = np.arange(n) >= each
        g[:, 0] = rng.random(n)
        g[:, 1] = rng.uniform(-1, 1, n)
        g[:, 2] = rng.normal(0, 1, n)
        g[:, 3] = np.where(loose, rng.gamma(1.2, .8, n), rng.gamma(1.4, .7, n))
        g[:, 4] = v
        g[:, 5] = rng.uniform(0, 2 * math.pi, n)
        g[:, 6] = rng.uniform(.5, 1.7, n)
        g[:, 7] = loose
        rows.append(g)
    out = np.concatenate(rows)
    return out[rng.permutation(len(out))], env, each


def hero(spans, w: int, h: int, dark: bool, base: tuple[int, int, int]) -> QImage:
    """The wide picture on the start page: every voice of one meeting as a flowing bundle of light."""
    spans = tuple(spans) or SAMPLE
    rng, env, shapes = bundles(spans)
    strands, along = 34, max(520, int(w * .62))
    grid = np.linspace(0, 1, env.shape[1])
    px, py, rgb = [], [], []
    slope = -.16 * h
    for v, (lane, (f1, f2, f3), phase) in enumerate(shapes):
        lane *= h
        color = tint(v, dark)
        t = (np.arange(along)[None, :] + rng.random((strands, along))) / along
        k = np.linspace(-1, 1, strands)[:, None]
        e = np.interp(t, grid, env[v])
        swell = .16 + e
        flow = lane + slope * (t - .5) + h * .10 * np.sin(2 * math.pi * f1 * t + phase[0]) \
            + h * .035 * np.sin(2 * math.pi * f2 * t + phase[1])
        open_ = h * .155 * swell * k * np.sin(2 * math.pi * f2 * .5 * t + phase[2] + k * .9)
        voice = h * .045 * e * np.sin(2 * math.pi * f3 * t + phase[3] + k * 2.4) * (1 - .5 * np.abs(k))
        y = flow + open_ + voice + rng.normal(0, 1, t.shape) * h * (.0016 + .004 * e)
        x = (t * 1.16 - .08) * w
        power = (.16 + .95 * e) * rng.gamma(1.4, .7, t.shape) * (.45 + .55 * (1 - np.abs(k)))
        px.append(x.ravel()), py.append(y.ravel())
        rgb.append(power.ravel()[:, None].astype(np.float32) * color)
        dust = int(along * 1.1)  # loose sparks around the bundle while the voice is on
        td = rng.random(dust)
        ed = np.interp(td, grid, env[v])
        yd = lane + slope * (td - .5) + h * .10 * np.sin(2 * math.pi * f1 * td + phase[0]) \
            + rng.normal(0, 1, dust) * h * (.05 + .12 * ed)
        px.append((td * 1.16 - .08) * w), py.append(yd)
        rgb.append(((.1 + ed) * rng.gamma(1.2, .8, dust))[:, None].astype(np.float32) * color * .8)
    dots = _splat(w, h, np.concatenate(px).astype(np.float32), np.concatenate(py).astype(np.float32), np.concatenate(rgb))
    return _to_image(_glow(dots, w, h, dark, base))


def _glow(dots, w, h, dark, base, haze: float = 1.0):
    s = max(1.0, h / 900)
    near = _blur(dots, max(1, round(.9 * s)))
    small = _shrink(dots, 4)
    mid = _resize(_blur(small, max(1, round(2.2 * s))), w, h)
    tiny = _shrink(small, 4)
    far = _resize(_blur(tiny, max(1, round(3.2 * s))), w, h)
    if dark:
        light = dots * .9 + near * 2.6 + mid * 2.2 * haze + far * 1.5 * haze
    else:
        light = dots * .55 + near * 1.5 + mid * 1.0 + far * .42
    return _develop(light, dark, base)


def cover(spans, px: int = 200) -> QImage:
    """The same meeting as a ring: once around is the whole meeting, clockwise from the top."""
    spans = tuple(spans)
    if not spans:
        return _to_image(np.full((px, px, 3), TILE, np.float32))
    rng = np.random.default_rng(_seed(spans))
    n = 720
    env = _envelopes(spans, n, .008)
    voices = len(env)
    grid = np.linspace(0, 1, n)
    shown = min(voices, 6)
    strands, along = (24, 560)
    px_, py_, rgb = [], [], []
    for v in range(voices):
        lane = .205 + (.17 * (v % shown) / max(1, shown - 1) if shown > 1 else .09)
        phase = rng.uniform(0, 2 * math.pi, 3)
        t = (np.arange(along)[None, :] + rng.random((strands, along))) / along
        k = np.linspace(-1, 1, strands)[:, None]
        e = np.interp(t, grid, env[v])
        wave = np.sin(2 * math.pi * (5 + v) * t + phase[0] + k * 1.6)
        r = lane + .016 * np.sin(2 * math.pi * 2 * t + phase[1]) + (.012 + .085 * e) * k * (.45 + .55 * wave) \
            + rng.normal(0, 1, t.shape) * .004
        a = 2 * math.pi * (t * .985 + .0075) - math.pi / 2
        power = (.10 + 1.25 * e) * rng.gamma(1.6, .62, t.shape) * (.5 + .5 * (1 - np.abs(k)))
        px_.append((px * (.5 + r * np.cos(a))).ravel()), py_.append((px * (.5 + r * np.sin(a))).ravel())
        rgb.append(power.ravel()[:, None].astype(np.float32) * tint(v, True))
    light = np.concatenate(rgb) * (px / 420) ** 2 * 1.25
    dots = _splat(px, px, np.concatenate(px_).astype(np.float32), np.concatenate(py_).astype(np.float32), light)
    return _to_image(_glow(dots, px, px, True, TILE, haze=.55))


@lru_cache(maxsize=1)
def emblem() -> QImage:
    """The sample meeting's cover: the application icon."""
    return cover(SAMPLE)


class _Easel(QObject):
    """Draws covers on one background thread, so that a long list of meetings scrolls without a hitch."""

    ready = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._done: dict[tuple, QImage] = {}
        self._waiting: queue.SimpleQueue = queue.SimpleQueue()
        self._asked: set[tuple] = set()
        self._thread: threading.Thread | None = None

    def image(self, spans: tuple) -> QImage | None:
        """The finished cover, or None while it is being drawn (``ready`` follows)."""
        found = self._done.get(spans)
        if found is None and spans not in self._asked:
            self._asked.add(spans)
            self._waiting.put(spans)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="covers", daemon=True)
                self._thread.start()
        return found

    def _work(self) -> None:
        while True:
            spans = self._waiting.get()
            picture = cover(spans)
            if len(self._done) > 200:
                old = next(iter(self._done))
                self._done.pop(old)
                self._asked.discard(old)
            self._done[spans] = picture
            try:
                self.ready.emit()
            except RuntimeError:  # the application is closing
                return


@lru_cache(maxsize=1)
def easel() -> _Easel:
    return _Easel()


def cover_pixmap(spans, size: int, radius: float, dpr: float = 1.0) -> QPixmap:
    """A rounded cover, ready to draw; a plain dark tile until the picture is finished."""
    picture = easel().image(tuple(spans)) if spans else None
    return _rounded(tuple(spans) if picture is not None else (), size, radius, dpr)


@lru_cache(maxsize=800)
def _rounded(spans: tuple, size: int, radius: float, dpr: float) -> QPixmap:
    px = max(1, round(size * dpr))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    shape = QPainterPath()
    shape.addRoundedRect(QRectF(0, 0, px, px), radius * dpr, radius * dpr)
    picture = easel().image(spans) if spans else None
    if picture is None:
        p.fillPath(shape, QColor(*TILE))  # nothing said, or still being drawn: just a faint ring
        p.setPen(QPen(QColor(255, 255, 255, 46), max(1.0, px / 30)))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QRectF(px * .27, px * .27, px * .46, px * .46))
    else:
        p.setClipPath(shape)
        p.drawImage(0, 0, picture.scaled(px, px, Qt.AspectRatioMode.IgnoreAspectRatio,
                                         Qt.TransformationMode.SmoothTransformation))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm
