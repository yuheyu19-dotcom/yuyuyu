"""Live captions, and the voices of the running recording as two threads of light."""

from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import (
    QColor,
    QFontMetricsF,
    QLinearGradient,
    QPainter,
    QPixmap,
    QRadialGradient,
    QTextCharFormat,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QPushButton, QWidget

from app.live_transcriber import LiveUtterance
from app.models import format_timestamp
from app.ui import art, icons
from app.ui.components import avatar_letter
from app.ui.styles import C, EMPHASIS, SELF_COLOR, SPEAKER_COLORS, font, is_dark, speaker_tint

_AVATAR = 34
_GUTTER = 14
_TEXT_PX = 17
_LINE = 1.72
_GAP = 24
_COLUMN = 800
_JOIN_GAP = 8.0  # seconds: same speaker carrying on stays in one paragraph
_JOIN_CHARS = 220


@dataclass
class _Paragraph:
    speaker: str
    start: float
    end: float
    done: str = ""
    partial: str = ""


class CaptionView(QAbstractScrollArea):
    """Large, self-scrolling captions. Text still being spoken is lighter and carries a caret."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QAbstractScrollArea { background: transparent; border: none; }")
        self.viewport().setAutoFillBackground(False)
        self._me = "我"
        self._utts: dict[int, LiveUtterance] = {}
        self._paras: list[_Paragraph] = []
        self._tops: list[float] = []
        self._total = 0.0
        self._layouts: OrderedDict[tuple, tuple[QTextLayout, float]] = OrderedDict()  # on-screen text
        self._heights: dict[tuple, float] = {}  # every paragraph, so hours of text stay cheap
        self._colors: dict[str, tuple[str, str]] = {}
        self._hint = ("正在聆听", "有人说话时，文字会实时出现在这里")
        self._follow = True
        self._caret_on = True

        self._scroll_anim = QVariantAnimation(self)
        self._scroll_anim.setDuration(180)
        self._scroll_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_anim.valueChanged.connect(lambda v: self.verticalScrollBar().setValue(int(v)))
        self.verticalScrollBar().sliderMoved.connect(self._user_scrolled)

        self._blink = QTimer(self)
        self._blink.setInterval(530)
        self._blink.timeout.connect(self._toggle_caret)

        self._latest_btn = QPushButton("回到最新", self.viewport())
        self._latest_btn.setObjectName("ChipBtn")
        self._latest_btn.setIcon(icons.icon("arrow_down", C["text2"]))
        self._latest_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._latest_btn.clicked.connect(self.follow_latest)
        self._latest_btn.hide()

    # -- content --------------------------------------------------------------

    def reset(self, my_name: str) -> None:
        self._me = my_name or "我"
        self._utts.clear()
        self._layouts.clear()
        self._heights.clear()
        self._colors = {self._me: SELF_COLOR}
        self._follow = True
        self._blink.start()
        self._rebuild()

    def stop(self) -> None:
        self._blink.stop()

    def set_hint(self, title: str, body: str) -> None:
        self._hint = (title, body)
        self.viewport().update()

    def apply(self, utt: LiveUtterance) -> None:
        if utt.final and not utt.text:
            self._utts.pop(utt.uid, None)
        else:
            self._utts[utt.uid] = utt
        self._rebuild()

    def text(self) -> str:
        return "\n".join(f"[{format_timestamp(p.start)}] {p.speaker or '发言人'}：{p.done or p.partial}" for p in self._paras)

    def latest(self):
        return "\n".join(f"{p.speaker or '发言人'}：{p.done}{p.partial}" for p in self._paras[-2:])[-105:]

    def is_empty(self) -> bool:
        return not self._paras

    def _rebuild(self) -> None:
        paras: list[_Paragraph] = []
        last_track = ""
        for u in sorted(self._utts.values(), key=lambda u: (u.start, u.uid)):
            prev = paras[-1] if paras else None
            speaker = u.speaker
            if not speaker and prev and last_track == u.track and u.start - prev.end < 1.5:
                speaker = prev.speaker  # voice not identified yet: most likely still the same person
            joins = (
                prev is not None
                and prev.speaker == speaker
                and speaker
                and not prev.partial
                and u.start - prev.end < _JOIN_GAP
                and len(prev.done) < _JOIN_CHARS
            )
            if not joins:
                prev = _Paragraph(speaker, u.start, u.end)
                paras.append(prev)
            prev.end = max(prev.end, u.end)
            if u.final:
                prev.done += u.text
            else:
                prev.partial = u.text
            last_track = u.track
        self._paras = paras
        for p in paras:
            if p.speaker and p.speaker not in self._colors:
                used = len(self._colors) - (1 if self._me in self._colors else 0)
                self._colors[p.speaker] = SPEAKER_COLORS[(used + 1) % len(SPEAKER_COLORS)]  # the first hue is mine
        self._relayout()

    # -- layout ---------------------------------------------------------------

    def _column(self) -> tuple[float, float]:
        width = min(_COLUMN, max(240.0, self.viewport().width() - 72.0))
        return (self.viewport().width() - width) / 2, width

    def _layout_for(self, p: _Paragraph, width: float) -> tuple[QTextLayout, float]:
        key = (p.done, p.partial, int(width))
        hit = self._layouts.get(key)
        if hit is not None:
            self._layouts.move_to_end(key)
            return hit
        lay = QTextLayout(p.done + p.partial, font(_TEXT_PX))
        opt = QTextOption()
        opt.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
        lay.setTextOption(opt)
        done, live = QTextCharFormat(), QTextCharFormat()
        done.setForeground(QColor(C["ink"]))
        live.setForeground(QColor(C["text3"]))
        ranges = []
        for start, text, fmt in ((0, p.done, done), (len(p.done), p.partial, live)):
            if text:
                r = QTextLayout.FormatRange()
                r.start, r.length, r.format = start, len(text), fmt
                ranges.append(r)
        lay.setFormats(ranges)
        step = round(_TEXT_PX * _LINE)
        y = 0.0
        lay.beginLayout()
        while True:
            line = lay.createLine()
            if not line.isValid():
                break
            line.setLineWidth(width)
            line.setPosition(QPointF(0, y + (step - line.height()) / 2))
            y += step
        lay.endLayout()
        self._layouts[key] = (lay, y)
        if len(self._layouts) > 80:
            self._layouts.popitem(last=False)
        if not p.partial:
            self._heights[key] = y
        return lay, y

    def _height_of(self, p: _Paragraph, width: float) -> float:
        known = self._heights.get((p.done, p.partial, int(width)))
        return known if known is not None else self._layout_for(p, width)[1]

    def _relayout(self) -> None:
        _, width = self._column()
        text_w = width - _AVATAR - _GUTTER
        y = 28.0
        self._tops = []
        for p in self._paras:
            self._tops.append(y)
            y += 24 + self._height_of(p, text_w) + _GAP
        self._total = y + 12
        bar = self.verticalScrollBar()
        page = self.viewport().height()
        bar.setPageStep(page)
        bar.setSingleStep(48)
        bar.setRange(0, max(0, int(self._total - page)))
        if self._follow:
            self._scroll_to_end()
        self._latest_btn.setVisible(not self._follow and bool(self._paras))
        self.viewport().update()

    def _scroll_to_end(self) -> None:
        bar = self.verticalScrollBar()
        if bar.value() == bar.maximum():
            return
        self._scroll_anim.stop()
        if not self.isVisible():
            bar.setValue(bar.maximum())
            return
        self._scroll_anim.setStartValue(float(bar.value()))
        self._scroll_anim.setEndValue(float(bar.maximum()))
        self._scroll_anim.start()

    def follow_latest(self) -> None:
        self._follow = True
        self._latest_btn.hide()
        self._scroll_to_end()

    def _user_scrolled(self, *_args) -> None:
        self._scroll_anim.stop()
        bar = self.verticalScrollBar()
        self._follow = bar.maximum() - bar.value() < 40
        self._latest_btn.setVisible(not self._follow and bool(self._paras))

    def wheelEvent(self, event) -> None:  # noqa: N802
        self._scroll_anim.stop()
        super().wheelEvent(event)
        self._user_scrolled()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()
        size = self._latest_btn.sizeHint()
        self._latest_btn.setGeometry(
            (self.viewport().width() - size.width()) // 2, self.viewport().height() - size.height() - 12,
            size.width(), size.height(),
        )

    def scrollContentsBy(self, dx: int, dy: int) -> None:  # noqa: N802
        self.viewport().update()

    # -- painting -------------------------------------------------------------

    def _toggle_caret(self) -> None:
        self._caret_on = not self._caret_on
        if any(p.partial for p in self._paras):
            self.viewport().update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self.viewport())
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        if not self._paras:
            self._paint_hint(p)
            return
        left, width = self._column()
        text_x = left + _AVATAR + _GUTTER
        text_w = width - _AVATAR - _GUTTER
        offset = self.verticalScrollBar().value()
        view_h = self.viewport().height()
        first = max(0, bisect_right(self._tops, offset) - 1)
        for para, top in zip(self._paras[first:], self._tops[first:]):
            y = top - offset
            if y > view_h:
                break
            lay, _ = self._layout_for(para, text_w)
            known = bool(para.speaker)
            fg, bg = speaker_tint(self._colors[para.speaker]) if para.speaker in self._colors else (C["text3"], C["well"])
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(bg))
            circle = QRectF(left, y + 1, _AVATAR, _AVATAR)
            p.drawEllipse(circle)
            p.setPen(QColor(fg))
            p.setFont(font(14, EMPHASIS))
            p.drawText(circle, int(Qt.AlignmentFlag.AlignCenter), avatar_letter(para.speaker) if known else "…")
            p.setPen(QColor(C["ink" if known else "text3"]))

            name_font = font(14, EMPHASIS)
            p.setFont(name_font)
            name = para.speaker if known else "正在识别发言人"
            p.drawText(QPointF(text_x, y + 14), name)
            p.setFont(font(12))
            p.setPen(QColor(C["text3"]))
            p.drawText(QPointF(text_x + QFontMetricsF(name_font).horizontalAdvance(name) + 10, y + 14),
                       format_timestamp(para.start))

            lay.draw(p, QPointF(text_x, y + 24))
            if para.partial and self._caret_on and lay.lineCount():
                line = lay.lineAt(lay.lineCount() - 1)
                x = text_x + line.naturalTextWidth() + 4
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(C["brand"]))
                p.drawRoundedRect(QRectF(x, y + 24 + line.y() + line.height() * 0.12, 2.5, line.height() * 0.76), 1.2, 1.2)

    def _paint_hint(self, p: QPainter) -> None:
        r = QRectF(self.viewport().rect())
        title, body = self._hint
        p.setFont(font(24, EMPHASIS, display=True))
        p.setPen(QColor(C["ink"]))
        p.drawText(QRectF(r.left(), r.center().y() - 40, r.width(), 30), int(Qt.AlignmentFlag.AlignCenter), title)
        p.setFont(font(15))
        p.setPen(QColor(C["text2"]))
        p.drawText(QRectF(r.left(), r.center().y() + 2, r.width(), 24), int(Qt.AlignmentFlag.AlignCenter), body)


def _spark(rgb: tuple[int, int, int], size: float, dpr: float) -> QPixmap:
    """One point of light: a hot core that falls off quickly."""
    px = max(2, round(size * dpr))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    g = QRadialGradient(px / 2, px / 2, px / 2)
    for at, alpha in ((0, 1.0), (.22, .72), (.5, .16), (1, 0)):
        c = QColor(*rgb)
        c.setAlphaF(alpha)
        g.setColorAt(at, c)
    p = QPainter(pm)
    p.fillRect(0, 0, px, px, g)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


class WaveView(QWidget):
    """What is being recorded right now: one thread for the microphone, one for the computer.

    A thread stays thin in silence and bursts open with the voice, like in the picture of the finished meeting.
    New sound enters on the right; only that sliver is painted, the rest of the strip just moves along.
    """

    _STEP = 4  # logical px per reading

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(120)
        self.setFixedHeight(128)
        self._mode = "dual"
        self._levels: deque[tuple[float, float]] = deque(maxlen=900)
        self._paused = False
        self._tick = 0
        self._strip: QPixmap | None = None
        self._look: tuple | None = None
        self._sparks: list[tuple[QPixmap, QPixmap]] = []

    def reset(self, mode: str) -> None:
        self._mode = mode
        self._paused = False
        self._levels.clear()
        self._tick = 0
        self._strip = None
        self.update()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.update()

    def push(self, mic: float, system: float) -> None:
        self._levels.append((max(0.0, min(1.0, mic)), max(0.0, min(1.0, system))))
        self._tick += 1
        if self._strip is not None:
            shift = round(self._STEP * self._strip.devicePixelRatio())
            self._strip.scroll(-shift, 0, self._strip.rect())
            p = QPainter(self._strip)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            p.fillRect(QRectF(self._strip.deviceIndependentSize().width() - self._STEP * 4, 0, self._STEP * 4,
                              self.height()), Qt.GlobalColor.transparent)
            p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            for back in range(6):  # sparks are wider than one step, so repaint the last few readings
                self._column(p, back)
            p.end()
        self.update()

    def _column(self, p: QPainter, back: int) -> None:
        """One reading, ``back`` steps before the newest."""
        tick = self._tick - back
        levels = self._levels[-1 - back] if back < len(self._levels) else (0.0, 0.0)
        x = self._strip.deviceIndependentSize().width() - self._STEP * (back + 4)
        h = self.height()
        shown = {"dual": (0, 1), "mic": (0,), "system": (1,)}[self._mode]
        for voice in shown:
            level = levels[voice] ** .55 if levels[voice] > .004 else 0.0
            sway = math.sin(tick * .021 + voice * 2.1) * h * .10 + math.sin(tick * .0093 + voice) * h * .06
            mid = h * (.5 + (.0 if len(shown) == 1 else (-.12, .12)[voice])) + sway
            small, large = self._sparks[voice]
            rng = random.Random(tick * 31 + voice)
            for _ in range(2):
                p.setOpacity(.35 + .4 * level)
                at = QPointF(x + rng.random() * self._STEP, mid + rng.gauss(0, 1.3))
                p.drawPixmap(at - QPointF(2.5, 2.5), small)
            for _ in range(int(level * 9 + .5)):
                k = rng.uniform(-1, 1)
                p.setOpacity(min(1.0, .3 + .7 * rng.random()))
                at = QPointF(x + rng.random() * self._STEP, mid + k * level * h * .40)
                if rng.random() < .22:
                    p.drawPixmap(at - QPointF(6, 6), large)
                else:
                    p.drawPixmap(at - QPointF(2.5, 2.5), small)
        p.setOpacity(1)

    def _repaint_strip(self, look: tuple) -> None:
        dpr = max(1.0, self.devicePixelRatioF())
        side = 0 if is_dark() else 1
        self._sparks = [(_spark(art.HUES[i][side], 5, dpr), _spark(art.HUES[i][side], 12, dpr)) for i in (0, 1)]
        self._strip = QPixmap(round(self.width() * dpr), round(self.height() * dpr))
        self._strip.setDevicePixelRatio(dpr)
        self._strip.fill(Qt.GlobalColor.transparent)
        p = QPainter(self._strip)
        for back in range(self.width() // self._STEP + 1, -1, -1):
            self._column(p, back)
        p.end()
        self._look = look

    def paintEvent(self, event) -> None:  # noqa: N802
        look = (self.width(), self.height(), self.devicePixelRatioF(), is_dark())
        if self._strip is None or self._look != look:
            self._repaint_strip(look)
        p = QPainter(self)
        p.setOpacity(.35 if self._paused else 1.0)
        p.drawPixmap(0, 0, self._strip)
        p.setOpacity(1.0)
        solid, clear = QColor(C["surface"]), QColor(C["surface"])
        clear.setAlpha(0)
        for x0, x1 in ((0, 150), (self.width(), self.width() - 60)):  # both ends dissolve into the page
            fade = QLinearGradient(x0, 0, x1, 0)
            fade.setColorAt(0, solid)
            fade.setColorAt(1, clear)
            p.fillRect(QRectF(min(x0, x1), 0, abs(x1 - x0), self.height()), fade)
        p.end()
