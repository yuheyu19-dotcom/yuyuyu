"""Live caption view and recording waveform."""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass

from PySide6.QtCore import QEasingCurve, QPointF, QRectF, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QTextCharFormat, QTextLayout, QTextOption
from PySide6.QtWidgets import QAbstractScrollArea, QFrame, QPushButton, QWidget

from app.live_transcriber import LiveUtterance
from app.models import format_timestamp
from app.ui import icons
from app.ui.components import avatar_letter
from app.ui.styles import C, FONT_FAMILY, SELF_COLOR, SPEAKER_COLORS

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


def _font(px: int, bold: bool = False) -> QFont:
    f = QFont(FONT_FAMILY)
    f.setPixelSize(px)
    f.setBold(bold)
    return f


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
        self._latest_btn.setIcon(icons.icon("arrow_down", C["brand_text"]))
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
                self._colors[p.speaker] = SPEAKER_COLORS[used % len(SPEAKER_COLORS)]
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
        lay = QTextLayout(p.done + p.partial, _font(_TEXT_PX))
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
            fg, bg = self._colors.get(para.speaker, (C["text3"], C["well"]))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(bg))
            circle = QRectF(left, y + 1, _AVATAR, _AVATAR)
            p.drawEllipse(circle)
            p.setPen(QColor(fg))
            p.setFont(_font(14, True))
            p.drawText(circle, int(Qt.AlignmentFlag.AlignCenter), avatar_letter(para.speaker) if known else "…")

            name_font = _font(13, True)
            p.setFont(name_font)
            name = para.speaker if known else "正在识别发言人"
            if QColor(C["surface"]).lightness() < 100:
                p.setPen(QColor(bg).lighter(110))
            p.drawText(QPointF(text_x, y + 14), name)
            p.setFont(_font(12))
            p.setPen(QColor(C["faint"]))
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
        p.setFont(_font(20, True))
        p.setPen(QColor(C["text2"]))
        p.drawText(QRectF(r.left(), r.center().y() - 40, r.width(), 30), int(Qt.AlignmentFlag.AlignCenter), title)
        p.setFont(_font(14))
        p.setPen(QColor(C["text3"]))
        p.drawText(QRectF(r.left(), r.center().y() - 2, r.width(), 24), int(Qt.AlignmentFlag.AlignCenter), body)


class WaveView(QWidget):
    """Scrolling voice history: microphone rises above the center line, computer audio hangs below."""

    _BAR, _SPACE = 3.0, 2.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(120)
        self.setFixedHeight(52)
        self._mode = "dual"
        self._levels: deque[tuple[float, float]] = deque(maxlen=600)
        self._paused = False

    def reset(self, mode: str) -> None:
        self._mode = mode
        self._paused = False
        self._levels.clear()
        self.update()

    def set_paused(self, paused: bool) -> None:
        self._paused = paused
        self.update()

    def push(self, mic: float, system: float) -> None:
        self._levels.append((max(0.0, min(1.0, mic)), max(0.0, min(1.0, system))))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        labels = {"dual": ("麦克风", "电脑"), "mic": ("麦克风", ""), "system": ("电脑", "")}[self._mode]
        dual = self._mode == "dual"
        mid = self.height() / 2
        p.setFont(_font(11))
        p.setPen(QColor(C["text3"]))
        x0 = 42.0
        if dual:
            p.drawText(QRectF(0, 4, x0, mid - 4), int(Qt.AlignmentFlag.AlignVCenter), labels[0])
            p.drawText(QRectF(0, mid, x0, mid - 4), int(Qt.AlignmentFlag.AlignVCenter), labels[1])
        else:
            p.drawText(QRectF(0, 0, x0, self.height()), int(Qt.AlignmentFlag.AlignVCenter), labels[0])

        step = self._BAR + self._SPACE
        count = max(1, int((self.width() - x0) / step))
        recent = list(self._levels)[-count:]
        strong = QColor(C["faint"] if self._paused else C["red"])
        soft = QColor(C["border2"] if self._paused else "#F0A39B")
        idle = QColor(C["border"])
        half = mid - 3
        p.setPen(Qt.PenStyle.NoPen)
        for i in range(count):
            x = x0 + i * step
            k = i - (count - len(recent))
            mic, system = recent[k] if k >= 0 else (0.0, 0.0)
            if dual:
                up, down = max(1.0, half * mic ** 0.55), max(1.0, half * system ** 0.55)
                p.setBrush(strong if mic > 0.02 else idle)
                p.drawRoundedRect(QRectF(x, mid - 0.5 - up, self._BAR, up), 1.2, 1.2)
                p.setBrush(soft if system > 0.02 else idle)
                p.drawRoundedRect(QRectF(x, mid + 0.5, self._BAR, down), 1.2, 1.2)
            else:
                level = system if self._mode == "system" else mic
                h = max(1.0, half * level ** 0.55)
                p.setBrush(strong if level > 0.02 else idle)
                p.drawRoundedRect(QRectF(x, mid - h, self._BAR, h * 2), 1.4, 1.4)
        p.end()
