"""Hand-painted controls shared by the main window: icon buttons, segmented switch, meta line, floating glass.

Colors are looked up by token name while painting, so every control follows a live theme switch.
"""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEasingCurve, QEvent, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.ui import art, icons
from app.ui.styles import C, font as ui_font, is_dark


def _painter(widget: QWidget) -> QPainter:
    p = QPainter(widget)
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
    return p


def _draw_icon(p: QPainter, name: str, color: str, box: QRectF, dpr: float) -> None:
    p.drawImage(box, icons.render_image(name, color, box.width(), max(1.0, dpr)))


class Glyph(QWidget):
    """A small icon tinted with a theme token."""

    def __init__(self, name: str, token: str = "text2", size: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name, self._token = name, token
        self.setFixedSize(size, size)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def set_glyph(self, name: str, token: str) -> None:
        if (name, token) != (self._name, self._token):
            self._name, self._token = name, token
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        _draw_icon(p, self._name, C[self._token], QRectF(self.rect()), self.devicePixelRatioF())
        p.end()


class IconButton(QAbstractButton):
    """Icon-only button with a comfortable hit area; ``dot`` flags something that needs attention."""

    def __init__(self, name: str, tip: str, slot=None, size: int = 36, glyph: int = 18,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._name, self._glyph, self._token, self._dot = name, glyph, "text2", ""
        self.setFixedSize(size, size)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.describe(tip)
        if slot:
            self.clicked.connect(lambda _checked=False: slot())

    def describe(self, tip: str) -> None:
        self.setToolTip(tip)
        self.setAccessibleName(tip)

    def set_glyph(self, name: str, token: str = "text2") -> None:
        if (name, token) != (self._name, self._token):
            self._name, self._token = name, token
            self.update()

    def set_dot(self, token: str) -> None:
        if token != self._dot:
            self._dot = token
            self.update()

    def dot(self) -> str:
        return self._dot

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        hot = self.isEnabled() and (self.underMouse() or self.isDown())
        p.setPen(QPen(QColor(C["text3"]), 1) if self.hasFocus() else Qt.PenStyle.NoPen)
        p.setBrush(QColor(C["press" if self.isDown() else "well"]) if hot else Qt.BrushStyle.NoBrush)
        p.drawEllipse(r)
        color = C["faint"] if not self.isEnabled() else C["ink"] if hot and self._token == "text2" else C[self._token]
        box = QRectF(0, 0, self._glyph, self._glyph)
        box.moveCenter(QRectF(self.rect()).center())
        _draw_icon(p, self._name, color, box, self.devicePixelRatioF())
        if self._dot:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C[self._dot]))
            p.drawEllipse(QRectF(box.right() - 2, box.top() - 3, 6, 6))
        p.end()


class Segmented(QWidget):
    """A row of choices on a quiet track; a raised thumb slides to the current one."""

    picked = Signal(int)

    def __init__(self, labels: tuple[str, ...] | list[str] = (), parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._row = QHBoxLayout(self)
        self._row.setContentsMargins(3, 3, 3, 3)
        self._row.setSpacing(1)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.group = QButtonGroup(self)
        self._thumb = QRectF()
        self._slide = QVariantAnimation(self)
        self._slide.setDuration(170)
        self._slide.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._slide.valueChanged.connect(self._move_thumb)
        self.group.idToggled.connect(lambda _i, on: self._follow(True) if on else None)
        self.group.idClicked.connect(self.picked)
        for text in labels:
            self.add(text)

    def add(self, text: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("Seg")
        btn.setCheckable(True)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.group.addButton(btn, self._row.count())
        self._row.addWidget(btn)
        btn.installEventFilter(self)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)  # never clip a label
        return btn

    def button(self, index: int) -> QAbstractButton:
        return self.group.button(index)

    def set_tight(self, tight: bool) -> None:
        for btn in self.group.buttons():
            _restyle(btn, "tight", tight)
        self._row.invalidate()
        self.updateGeometry()

    def set_current(self, index: int) -> None:
        btn = self.group.button(index)
        if btn is not None:
            btn.setChecked(True)

    def _move_thumb(self, rect) -> None:
        self._thumb = QRectF(rect)
        self.update()

    def _follow(self, animated: bool = False) -> None:
        btn = self.group.checkedButton()
        if btn is None:
            return
        target = QRectF(btn.geometry())
        self._slide.stop()
        if animated and self.isVisible() and self._thumb.width() > 0:
            self._slide.setStartValue(QRectF(self._thumb))
            self._slide.setEndValue(target)
            self._slide.start()
        else:
            self._move_thumb(target)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
            self._follow()  # a label changed or a choice appeared: the thumb must stay under its button
        return False

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(C["track"]))
        full = QRectF(self.rect())
        p.drawRoundedRect(full, full.height() / 2, full.height() / 2)
        if self._thumb.width() > 0:
            p.setBrush(QColor(C["thumb"]))
            p.drawRoundedRect(self._thumb, self._thumb.height() / 2, self._thumb.height() / 2)
        p.end()


class SegmentedTabs(QTabWidget):
    """QTabWidget whose native tab bar is replaced by ``switch``, a Segmented placed by the caller."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDocumentMode(True)
        self.tabBar().hide()
        self.switch = Segmented()
        self.switch.picked.connect(self.setCurrentIndex)
        self.currentChanged.connect(self.switch.set_current)

    def addTab(self, page: QWidget, text: str) -> int:  # noqa: N802
        self.switch.add(text)
        index = super().addTab(page, text)
        self.tabBar().hide()
        self.switch.set_current(self.currentIndex())
        return index

    def setTabText(self, index: int, text: str) -> None:  # noqa: N802
        super().setTabText(index, text)
        self.switch.button(index).setText(text)

    def setTabVisible(self, index: int, visible: bool) -> None:  # noqa: N802
        super().setTabVisible(index, visible)
        self.tabBar().hide()
        self.switch.button(index).setVisible(visible)


def _restyle(widget: QWidget, name: str, value: bool) -> None:
    if bool(widget.property(name)) != value:
        widget.setProperty(name, value)
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.updateGeometry()


class CompactButton(QPushButton):
    """Icon + label; ``set_compact`` drops the label when a toolbar runs out of room (the tooltip stays)."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._label, self._compact = text, False
        self.setAccessibleName(text)

    def text(self) -> str:
        return self._label

    def setText(self, text: str) -> None:  # noqa: N802
        self._label = text
        self.setAccessibleName(text)
        super().setText("" if self._compact else text)

    def set_compact(self, compact: bool) -> None:
        if compact != self._compact:
            self._compact = compact
            _restyle(self, "compact", compact)
            self.setText(self._label)


class Toolbar(QWidget):
    """Row that folds its CompactButtons to icons instead of squeezing everything when the pane is narrow."""

    def __init__(self, height: int, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(height)
        self.row = QHBoxLayout(self)
        self.row.setSpacing(4)

    def fit(self) -> None:
        buttons = self.findChildren(CompactButton)
        switches = self.findChildren(Segmented)
        for compact, tight in ((False, False), (True, False), (True, True)):
            for btn in buttons:
                btn.set_compact(compact)
            for switch in switches:
                switch.set_tight(tight)
            self.row.invalidate()
            if self.row.sizeHint().width() <= self.width():
                break

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.fit()


class MetaLine(QWidget):
    """One quiet line of icon + text facts; whatever does not fit is elided, never pushes the window wider."""

    _GAP, _ICON = 16, 14

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, str]] = []
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(20)

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self._items = [(name, text) for name, text in items if text]
        self.setAccessibleName(self.text())
        self.setToolTip(self.text())
        self.update()

    def text(self) -> str:
        return "   ·   ".join(text for _, text in self._items)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        face = ui_font(13)
        p.setFont(face)
        fm = QFontMetricsF(face)
        x, h = 0.0, float(self.height())
        for name, text in self._items:
            room = self.width() - x - self._ICON - 5
            if room < 28:
                break
            _draw_icon(p, name, C["text3"], QRectF(x, (h - self._ICON) / 2, self._ICON, self._ICON), self.devicePixelRatioF())
            x += self._ICON + 5
            shown = fm.elidedText(text, Qt.TextElideMode.ElideRight, room)
            p.setPen(QColor(C["text2"]))
            p.drawText(QRectF(x, 0, room, h), int(Qt.AlignmentFlag.AlignVCenter), shown)
            x += fm.horizontalAdvance(shown) + self._GAP
        p.end()


class Cover(QWidget):
    """The picture of one meeting, as a small rounded square."""

    def __init__(self, size: int, radius: float, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._size, self._radius, self._spans = size, radius, ()
        self.setFixedSize(size, size)
        art.easel().ready.connect(self.update)
        self.setToolTip("一圈是整场会议，从顶上开始顺时针走；一种颜色是一个人，鼓起来的地方是在说话")

    def set_spans(self, spans) -> None:
        self._spans = tuple(spans)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        p.drawPixmap(0, 0, art.cover_pixmap(self._spans, self._size, self._radius, self.devicePixelRatioF()))
        p.end()


class Glass(QWidget):
    """A floating card. ``backdrop`` paints a blurred copy of the picture it lies on, if there is one."""

    RADIUS = 20

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.backdrop: Callable[[QPainter, QWidget], None] | None = None

    def paintEvent(self, event) -> None:  # noqa: N802
        p = _painter(self)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = min(self.RADIUS, r.height() / 2)
        shape = QPainterPath()
        shape.addRoundedRect(r, radius, radius)
        if self.backdrop is not None:
            p.save()
            p.setClipPath(shape)
            self.backdrop(p, self)
            p.restore()
        p.fillPath(shape, QColor(C["glass"]))
        p.setPen(QPen(QColor(C["edge"]), 1))
        p.drawPath(shape)
        p.end()


class _Shade(QWidget):
    """Soft shadow under the floating sidebar; a separate layer, so it never catches a click."""

    SPREAD = 26

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def paintEvent(self, event) -> None:  # noqa: N802
        if is_dark():
            return
        p = _painter(self)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 1))  # two dozen near-transparent layers add up to a smooth falloff
        s = self.SPREAD
        card = QRectF(self.rect()).adjusted(s, s, -s, -s)
        around, hole = QPainterPath(), QPainterPath()  # the card is glass: no shadow shows through it
        around.addRect(QRectF(self.rect()))
        hole.addRoundedRect(card, 20, 20)
        p.setClipPath(around - hole)
        for i in range(s, 2, -1):
            p.drawRoundedRect(card.adjusted(-i * .8, -i * .55, i * .8, i * .95), 20 + i * .8, 20 + i * .8)
        p.end()


class Shell(QWidget):
    """Pages fill the whole window; the sidebar floats over their left edge.

    ``inset_changed`` tells the pages how much room to leave there.
    """

    inset_changed = Signal(int)
    GAP = 10

    def __init__(self, pages: QWidget, sidebar: QWidget, rail: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pages, self._sides, self._inset = pages, (sidebar, rail), -1
        pages.setParent(self)
        self._shade = _Shade(self)
        for side in self._sides:
            side.setParent(self)
            side.installEventFilter(self)

    def inset(self) -> int:
        side = next((s for s in self._sides if not s.isHidden()), self._sides[0])
        return self.GAP + side.width()

    def place(self) -> None:
        self._pages.setGeometry(self.rect())
        side = next((s for s in self._sides if not s.isHidden()), None)
        for s in self._sides:
            s.setGeometry(self.GAP, self.GAP, s.width(), max(1, self.height() - 2 * self.GAP))
        self._shade.setVisible(side is not None)
        if side is not None:
            m = _Shade.SPREAD
            self._shade.setGeometry(side.geometry().adjusted(-m, -m, m, m))
        if self.inset() != self._inset:
            self._inset = self.inset()
            self.inset_changed.emit(self._inset)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.place()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            self.place()
        return False


class Rail(Glass):
    """What is left of the sidebar while it is folded: every entry keeps its icon, and any empty spot unfolds it."""

    expand_requested = Signal()
    WIDTH = 54

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedWidth(self.WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("展开侧栏  Ctrl+B")
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(9, 13, 9, 11)
        self.column.setSpacing(4)

    def add(self, button: IconButton) -> IconButton:
        self.column.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        return button

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.expand_requested.emit()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self.WIDTH, 400)
