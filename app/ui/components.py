"""Presentation building blocks for the main window.

- ElidedLabel / StatusDot: compact status line pieces
- RichTextView / MarkdownView: QTextBrowser with a drawn empty state, generated speaker avatars,
  and Markdown re-styled for reading (Qt's rich text ignores most CSS, so formats are set directly)
- HistoryDelegate: painted history rows with date groups and status pills
- html builders for the transcript and the Q&A conversation
"""

from __future__ import annotations

import html
import re
from datetime import datetime
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QUrl
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QLinearGradient,
    QPainter,
    QPen,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextFormat,
    QTextFrameFormat,
    QTextLength,
    QTextTable,
    QTextTableFormat,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QTextBrowser,
    QWidget,
)

from app.review import STAMP, seconds, search_text
from app.models import MeetingRecord, format_timestamp
from app.ui import art, icons
from app.ui.controls import Glyph
from app.ui.styles import (
    C,
    EMPHASIS,
    FONT_FAMILIES,
    MONO_FAMILY,
    SELF_COLOR,
    SPEAKER_COLORS,
    font as ui_font,
    repolish,
    speaker_tint,
)

ROLE_KIND = Qt.ItemDataRole.UserRole + 1
ROLE_META = Qt.ItemDataRole.UserRole + 2
ROLE_STATUS = Qt.ItemDataRole.UserRole + 3
ROLE_SPANS = Qt.ItemDataRole.UserRole + 4

_PROPORTIONAL = QTextBlockFormat.LineHeightTypes.ProportionalHeight.value


# ---------------------------------------------------------------------------
# Small widgets
# ---------------------------------------------------------------------------


class ElidedLabel(QLabel):
    """Single-line label that elides instead of forcing the window wider."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(24)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802
        self._full = text or ""
        self._apply()

    def text(self) -> str:
        return self._full

    def _apply(self) -> None:
        width = self.contentsRect().width()
        shown = self._full
        if width > 0:
            shown = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight, width)
        self.setToolTip(self._full if shown != self._full else "")
        QLabel.setText(self, shown)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._apply()


class StatusDot(QWidget):
    """Status light; with a phase in [0, 1) it draws an expanding 'live' halo."""

    def __init__(self, color: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._color = QColor(color)
        self._phase: float | None = None
        self.setFixedSize(16, 16)

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def set_phase(self, phase: float | None) -> None:
        self._phase = phase
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        center = QPointF(self.width() / 2, self.height() / 2)
        if self._phase is not None:
            halo = QColor(self._color)
            halo.setAlphaF(0.35 * (1.0 - self._phase))
            radius = 4.0 + 4.0 * self._phase
            p.setBrush(halo)
            p.drawEllipse(center, radius, radius)
        p.setBrush(self._color)
        p.drawEllipse(center, 4.0, 4.0)
        p.end()


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("Divider")
    line.setFixedHeight(1)
    return line


def make_nav_row(icon_name: str, text: str, tooltip: str, slot, value: QLabel | None = None) -> QPushButton:
    """Quiet sidebar row: icon · label ··· optional state text"""
    btn = QPushButton()
    btn.setObjectName("NavRow")
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    btn.setToolTip(tooltip)
    btn.setAccessibleName(text)
    lay = QHBoxLayout(btn)
    lay.setContentsMargins(11, 0, 12, 0)
    lay.setSpacing(11)
    ic = Glyph(icon_name, "ink", 18)
    lbl = QLabel(text)
    lbl.setObjectName("NavText")
    parts = [ic, lbl]
    lay.addWidget(ic)
    lay.addWidget(lbl)
    lay.addStretch(1)
    if value is not None:
        lay.addWidget(value)
        parts.append(value)
    for w in parts:
        w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    btn.clicked.connect(slot)
    return btn


class FocusTint(QObject):
    """Mirror a child's keyboard focus onto a container's `focus` property (for :focus-within looks)."""

    def __init__(self, watched: QWidget, container: QWidget) -> None:
        super().__init__(container)
        self._container = container
        watched.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self._container.setProperty("focus", event.type() == QEvent.Type.FocusIn)
            repolish(self._container)
        return False


# ---------------------------------------------------------------------------
# Rich text views
# ---------------------------------------------------------------------------


class RichTextView(QTextBrowser):
    """Read-only rich text with an illustrated empty state and generated avatar images."""

    def __init__(self, empty_icon: str, empty_title: str, empty_body: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DocView")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setOpenExternalLinks(False)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._empty = (empty_icon, empty_title, empty_body)
        self._avatars: dict[str, tuple[str, str, str]] = {}
        self._margin, self._right, self._top = 20, 20, 20
        self._column = 0  # widest comfortable reading column; 0 = use all the room
        self._base = "surface"  # what the page behind this view is painted with
        self._blocks: list[tuple[object, str]] = []  # frames that get a rounded fill: callouts, chat bubbles
        self._stamps: list[tuple[int, int]] = []  # (from, to) of every [mm:ss]
        self._focus = -1  # a position in the turn that was jumped to
        self.document().setDocumentMargin(self._margin)

    def set_empty(self, icon_name: str, title: str, body: str) -> None:
        self._empty = (icon_name, title, body)
        self.viewport().update()

    def set_document_margin(self, margin: int, right: int | None = None, top: int | None = None) -> None:
        self._margin = margin
        self._right = margin if right is None else right
        self._top = margin if top is None else top
        self._fit_column()

    def set_reading_column(self, width: int) -> None:
        self._column = width
        self._fit_column()

    def set_base(self, token: str) -> None:
        self._base = token

    def set_focus_position(self, position: int) -> None:
        self._focus = position
        self.viewport().update()

    def _fit_column(self) -> None:
        """Side margins grow on wide windows, so a line never gets too long to read comfortably."""
        doc = self.document()
        if doc.documentMargin() != self._margin:
            doc.setDocumentMargin(self._margin)
        spare = float((self.viewport().width() - self._column) // 2) if self._column else 0.0
        left, right, top = max(self._margin, spare), max(self._right, spare), float(self._top)
        root = doc.rootFrame()
        fmt = root.frameFormat()
        if (fmt.leftMargin(), fmt.rightMargin(), fmt.topMargin()) != (left, right, top):
            fmt.setLeftMargin(left)
            fmt.setRightMargin(right)
            fmt.setTopMargin(top)
            root.setFrameFormat(fmt)

    def resizeEvent(self, event) -> None:  # noqa: N802
        if self._column:
            self._fit_column()
        super().resizeEvent(event)

    def _forget_marks(self) -> None:
        self._blocks, self._stamps, self._focus = [], [], -1

    def setHtml(self, text: str) -> None:  # noqa: N802
        self._forget_marks()
        super().setHtml(text)
        soften_bold(self.document())
        self._fit_column()
        self._adopt_bubbles()

    def clear(self) -> None:
        self._forget_marks()
        super().clear()

    def _adopt_bubbles(self) -> None:
        """Qt's rich text has no rounded corners, so find the chat bubbles and paint their shape here."""
        pending = list(self.document().rootFrame().childFrames())
        while pending:
            frame = pending.pop()
            pending.extend(frame.childFrames())
            if not isinstance(frame, QTextTable) or frame.rows() != 1 or frame.columns() != 1:
                continue
            if frame.cellAt(0, 0).format().toTableCellFormat().leftPadding() == _BUBBLE_PAD:
                self._blocks.append((frame, "bubble"))

    def _paint_blocks(self) -> None:
        if not self._blocks and not self._stamps and self._focus < 0:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.translate(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        layout = self.document().documentLayout()
        if self._focus >= 0:
            turn = layout.blockBoundingRect(self.document().findBlock(self._focus))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C["press"]))
            p.drawRoundedRect(turn.adjusted(-10, -3, 6, 3), 11, 11)
        for frame, kind in self._blocks:
            fmt = frame.frameFormat()
            r = layout.frameBoundingRect(frame).adjusted(
                fmt.leftMargin(), fmt.topMargin(), -fmt.rightMargin(), -fmt.bottomMargin()
            )
            if isinstance(frame, QTextTable):  # Qt reports nested tables shifted by their cell padding
                r.translate(-_BUBBLE_PAD, -_BUBBLE_PAD_V)
            p.setPen(Qt.PenStyle.NoPen)
            if kind == "bubble":
                p.setBrush(QColor(C["well"]))
                p.drawRoundedRect(r, 18, 18)
            else:  # a quotation: one upright line, no box
                p.setBrush(QColor(C["ink"]))
                p.drawRoundedRect(QRectF(r.left() + 1, r.top() + 13, 2.5, max(8.0, r.height() - 31)), 1.2, 1.2)
        self._paint_stamps(p, layout)
        p.end()

    def _paint_stamps(self, p: QPainter, layout) -> None:
        """A [mm:ss] reference looks like a small pill; its brackets are transparent and act as padding."""
        doc = self.document()
        top = self.verticalScrollBar().value() - 40
        bottom = top + self.viewport().height() + 80
        p.setPen(Qt.PenStyle.NoPen)
        for start, end in self._stamps:
            block = doc.findBlock(start)
            box = layout.blockBoundingRect(block)
            if box.bottom() < top or box.top() > bottom:
                continue
            p.setBrush(QColor(C["well"]))
            origin = box.topLeft()
            text = block.layout()
            at, stop = start - block.position(), end - block.position()
            while at < stop:
                line = text.lineForTextPosition(at)
                if not line.isValid():
                    break
                until = min(stop, line.textStart() + line.textLength())
                x1, x2 = _cursor_x(line, at), _cursor_x(line, until)
                y = origin.y() + line.y() + line.ascent()
                p.drawRoundedRect(QRectF(origin.x() + x1, y - 14, x2 - x1, 19), 9, 9)
                at = max(until, at + 1)

    def _paint_scroll_edge(self) -> None:
        """Text fades out under the toolbar instead of being cut through the middle of a line."""
        gone = self.verticalScrollBar().value()
        if gone <= 0:
            return
        p = QPainter(self.viewport())
        solid, clear = QColor(C[self._base]), QColor(C[self._base])
        solid.setAlphaF(min(1.0, gone / 24))
        clear.setAlpha(0)
        fade = QLinearGradient(0, 0, 0, 26)
        fade.setColorAt(0.15, solid)
        fade.setColorAt(1, clear)
        p.fillRect(QRectF(0, 0, self.viewport().width(), 26), fade)
        p.end()

    def set_avatars(self, mapping: dict[str, tuple[str, str, str]]) -> None:
        """{key: (letter, fg, bg)}; letter '*' draws the assistant sparkle."""
        self._avatars.update(mapping)

    def loadResource(self, rtype, name):  # noqa: N802
        if isinstance(name, QUrl) and name.scheme() == "avatar":
            spec = self._avatars.get(name.path())
            if spec:
                return self._avatar_image(*spec)
        return super().loadResource(rtype, name)

    def _avatar_image(self, letter: str, fg: str, bg: str, size: int = 28) -> QImage:
        dpr = max(1.0, self.devicePixelRatioF())
        px = int(round(size * dpr))
        img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        if letter == "*":
            fg, bg = C["onact"], C["brand"]  # the assistant is black and white, in whichever theme is on
        p.setBrush(QColor(bg))
        p.drawEllipse(QRectF(0, 0, px, px))
        if letter == "*":
            inner = icons.render_image("sparkle", fg, px * 0.62)
            off = (px - inner.width()) / 2
            p.drawImage(QPointF(off, off), inner)
        else:
            p.setFont(ui_font(max(8, int(px * 0.45)), EMPHASIS))
            p.setPen(QColor(fg))
            p.drawText(QRectF(0, 0, px, px - 1), Qt.AlignmentFlag.AlignCenter, letter)
        p.end()
        img.setDevicePixelRatio(dpr)
        return img

    def paintEvent(self, event) -> None:  # noqa: N802
        self._paint_blocks()
        super().paintEvent(event)
        self._paint_scroll_edge()
        if not self.document().isEmpty() or not self._empty:
            return
        icon_name, title, body = self._empty
        r = QRectF(self.viewport().rect())
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        body_font = ui_font(14)
        text_w = min(r.width() - 48, 340.0)
        body_rect = QFontMetrics(body_font).boundingRect(
            0, 0, int(max(40, text_w)), 400, int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap), body
        )
        block_h = 30 + 16 + 26 + 6 + body_rect.height()
        top = r.center().y() - block_h / 2 - 12
        cx = r.center().x()

        glyph = icons.render_image(icon_name, C["text3"], 28, max(1.0, self.devicePixelRatioF()))
        p.drawImage(QPointF(cx - 14, top), glyph)

        p.setFont(ui_font(17, EMPHASIS, display=True))
        p.setPen(QColor(C["ink"]))
        p.drawText(QRectF(r.left() + 16, top + 44, r.width() - 32, 26), Qt.AlignmentFlag.AlignCenter, title)

        p.setFont(body_font)
        p.setPen(QColor(C["text2"]))
        p.drawText(
            QRectF(cx - text_w / 2, top + 76, text_w, body_rect.height() + 4),
            int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            body,
        )
        p.end()


def _cursor_x(line, position: int) -> float:
    x = line.cursorToX(position)
    return x[0] if isinstance(x, tuple) else x


def link_timestamps(view):
    view._stamps = []
    block = view.document().begin()
    while block.isValid():
        for match in STAMP.finditer(block.text()):
            c = QTextCursor(block)
            # Qt counts UTF-16 units, including surrogate pairs.
            start = block.position() + len(block.text()[:match.start()].encode("utf-16-le")) // 2
            end = start + len(match[0])
            c.setPosition(start)
            c.setPosition(end, QTextCursor.KeepAnchor)
            fmt = _px_format(12)
            fmt.setAnchor(True)
            fmt.setAnchorHref("stamp:" + str(seconds(match[1])))
            fmt.setForeground(QColor(C["text2"]))
            fmt.setFontWeight(400)
            fmt.setFontUnderline(False)
            fmt.setBackground(QBrush(Qt.BrushStyle.NoBrush))
            c.mergeCharFormat(fmt)
            unseen = QTextCharFormat()
            unseen.setForeground(QColor(0, 0, 0, 0))
            for at in (start, end - 1):
                c.setPosition(at)
                c.setPosition(at + 1, QTextCursor.KeepAnchor)
                c.mergeCharFormat(unseen)
            view._stamps.append((start, end))
        block = block.next()


class MarkdownView(RichTextView):
    """Renders meeting minutes Markdown with document-like typography."""

    def __init__(self, empty_icon: str, empty_title: str, empty_body: str, parent: QWidget | None = None) -> None:
        super().__init__(empty_icon, empty_title, empty_body, parent)
        self.set_document_margin(30, top=10)
        self.set_reading_column(780)

    def set_markdown(self, md: str) -> None:
        if not (md or "").strip():
            self.clear()
            return
        self._forget_marks()
        # Some models omit the blockquote marker even when the template requests it.
        md = re.sub(r"(?m)^(\*\*核心结论(?:速览)?\*\*.*)$", r"> \1", md,count=1)
        self.setMarkdown(md)
        frames = style_markdown_document(self.document())
        soften_bold(self.document())
        for frame in frames:
            self._blocks.append((frame, "callout"))
        self._fit_column()
        link_timestamps(self)
        self.moveCursor(QTextCursor.MoveOperation.Start)
        self.verticalScrollBar().setValue(0)


def soften_bold(doc: QTextDocument) -> None:
    """Qt's rich text only knows regular and bold; give bold runs the same lighter weight as the headings."""
    runs = []
    block = doc.begin()
    while block.isValid():
        it = block.begin()
        while not it.atEnd():
            frag = it.fragment()
            if frag.isValid() and frag.charFormat().fontWeight() >= QFont.Weight.DemiBold:
                runs.append((frag.position(), frag.length(), frag.charFormat().font().pixelSize()))
            it += 1
        block = block.next()
    cursor = QTextCursor(doc)
    cursor.beginEditBlock()
    for start, length, px in runs:
        cursor.setPosition(start)
        cursor.setPosition(start + length, QTextCursor.MoveMode.KeepAnchor)
        fmt = QTextCharFormat()
        fmt.setFont(ui_font(px if px > 0 else 14, EMPHASIS))
        cursor.mergeCharFormat(fmt)
    cursor.endEditBlock()


def _px_format(px: int) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setProperty(QTextFormat.Property.FontPixelSize, px)
    return fmt


def style_markdown_document(doc: QTextDocument, base_px: int = 14) -> list:
    """Apply reading typography to a setMarkdown() document; returns the callout frames to paint."""
    ink = QColor(C["ink"])
    heading_px = {1: 24, 2: 17, 3: 15, 4: 14, 5: 14, 6: 14}
    doc.setIndentWidth(20)
    quote_runs: list[list[int]] = []
    callouts: list = []
    tables = {}

    cursor = QTextCursor(doc)
    cursor.beginEditBlock()
    block = doc.begin()
    prev_quote = False
    while block.isValid():
        bf = block.blockFormat()
        level = bf.headingLevel()
        is_quote = bf.intProperty(QTextFormat.Property.BlockQuoteLevel) > 0
        bc = QTextCursor(block)
        table = bc.currentTable()
        nbf = QTextBlockFormat(bf)

        if level > 0:
            nbf.setTopMargin(30 if level <= 2 else 16)
            nbf.setBottomMargin(10 if level <= 2 else 5)
            nbf.setLineHeight(140, _PROPORTIONAL)
            bc.setBlockFormat(nbf)
            cf = QTextCharFormat()
            cf.setFont(ui_font(heading_px.get(level, base_px), EMPHASIS, display=level <= 2))
            cf.setForeground(ink)
            bc.movePosition(QTextCursor.MoveOperation.StartOfBlock)
            bc.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
            bc.setCharFormat(cf)
        else:
            if table is not None:
                nbf.setLineHeight(135, _PROPORTIONAL)
                nbf.setBottomMargin(0)
                tables[table.firstPosition()] = table
            elif block.textList() is not None:
                nbf.setLineHeight(150, _PROPORTIONAL)
                nbf.setBottomMargin(5)
            else:
                nbf.setLineHeight(160, _PROPORTIONAL)
                nbf.setBottomMargin(10)
            if is_quote:
                nbf.setLeftMargin(0)
                nbf.setRightMargin(0)
                nbf.setIndent(0)
                nbf.setBottomMargin(2)
                nbf.clearProperty(QTextFormat.Property.BlockQuoteLevel)
            bc.setBlockFormat(nbf)
            if block.textList() is not None and table is None:  # the bullet takes the paragraph's own color
                dot = QTextCharFormat(block.charFormat())
                dot.setForeground(QColor(C["text3"]))
                bc.setBlockCharFormat(dot)

            # inline `code` (used for time references like (05:12))
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().fontFixedPitch():
                    fc = QTextCursor(doc)
                    fc.setPosition(frag.position())
                    fc.setPosition(frag.position() + frag.length(), QTextCursor.MoveMode.KeepAnchor)
                    code = _px_format(base_px - 2)
                    code.setFontFamilies([MONO_FAMILY, *FONT_FAMILIES])
                    code.setFontFixedPitch(True)
                    code.setForeground(QColor(C["text2"]))
                    code.setBackground(QColor(C["surface2"]))
                    fc.mergeCharFormat(code)
                it += 1

        if is_quote:
            end = block.position() + max(0, block.length() - 1)
            if prev_quote and quote_runs:
                quote_runs[-1][1] = end
            else:
                quote_runs.append([block.position(), end])
        prev_quote = is_quote
        block = block.next()

    for table in tables.values():
        _style_table(table, base_px)

    # block quotes → soft "callout" boxes (e.g. 核心结论速览)
    for start, end in reversed(quote_runs):
        qc = QTextCursor(doc)
        qc.setPosition(start)
        qc.setPosition(end, QTextCursor.MoveMode.KeepAnchor)
        ff = QTextFrameFormat()
        ff.setPadding(16)
        ff.setTopMargin(2)
        ff.setBottomMargin(0)
        frame = qc.insertFrame(ff)
        callouts.append(frame)
        spaced = QTextBlockFormat()  # insertFrame() starts new blocks, which lose their line height
        spaced.setLineHeight(150, _PROPORTIONAL)
        part = doc.findBlock(frame.firstPosition())
        while part.isValid() and part.position() <= frame.lastPosition():
            QTextCursor(part).mergeBlockFormat(spaced)
            it = part.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().fontWeight() >= QFont.Weight.DemiBold:
                    label = QTextCursor(doc)
                    label.setPosition(frag.position())
                    label.setPosition(frag.position() + frag.length(), QTextCursor.MoveMode.KeepAnchor)
                    tint = QTextCharFormat()
                    tint.setForeground(QColor(C["ink"]))
                    label.mergeCharFormat(tint)
                it += 1
            part = part.next()

    # Frames (callouts, tables) leave empty paragraphs around them — collapse those to ~1px.
    root = doc.rootFrame()
    rule = QTextFormat.Property.BlockTrailingHorizontalRulerWidth
    block = doc.begin()
    while block.isValid():
        if not block.text() and block.textList() is None and not block.blockFormat().hasProperty(rule):
            bc = QTextCursor(block)
            if bc.currentFrame() == root and bc.currentTable() is None:
                flat = QTextBlockFormat()
                flat.setTopMargin(0)
                flat.setBottomMargin(0)
                flat.setLineHeight(1, QTextBlockFormat.LineHeightTypes.FixedHeight.value)
                bc.setBlockFormat(flat)
                bc.setBlockCharFormat(_px_format(1))
        block = block.next()

    cursor.endEditBlock()
    return callouts


def _style_table(table, base_px: int) -> None:
    tf: QTextTableFormat = table.format()
    tf.setBorder(0)
    tf.setBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_None)
    tf.setBorderCollapse(True)
    tf.setCellSpacing(0)
    tf.setCellPadding(0)
    tf.setWidth(QTextLength(QTextLength.Type.PercentageLength, 100))
    tf.setTopMargin(6)
    tf.setBottomMargin(14)
    tf.setHeaderRowCount(1)
    table.setFormat(tf)

    def cell_text(r: int, c: int) -> str:
        cell = table.cellAt(r, c)
        tc = cell.firstCursorPosition()
        tc.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
        return tc.selectedText().strip()

    header = [cell_text(0, c) for c in range(table.columns())]
    prio_col = next((i for i, h in enumerate(header) if "优先" in h), -1)
    owner_col = next((i for i, h in enumerate(header) if "负责" in h), -1)
    prio_colors = {"高": C["ink"], "紧急": C["ink"], "P0": C["ink"], "中": C["text2"], "P1": C["text2"],
                   "低": C["text3"], "P2": C["text3"]}

    for r in range(table.rows()):
        for c in range(table.columns()):
            cell = table.cellAt(r, c)
            cfmt = cell.format().toTableCellFormat()
            cfmt.setLeftPadding(2 if c == 0 else 10)
            cfmt.setRightPadding(10)
            cfmt.setTopPadding(11)
            cfmt.setBottomPadding(11)
            cfmt.setBottomBorder(1)
            cfmt.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            cfmt.setBottomBorderBrush(QBrush(QColor(C["border2"] if r == 0 else C["border"])))
            cell.setFormat(cfmt)

            tc = cell.firstCursorPosition()
            tc.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
            ch = _px_format(base_px - 1)
            if r == 0:
                ch.setFontWeight(QFont.Weight.Normal)
                ch.setForeground(QColor(C["text3"]))
            else:
                text = tc.selectedText().strip()
                if c == prio_col and text in prio_colors:
                    ch.setForeground(QColor(prio_colors[text]))
                elif text == "待确认":
                    ch.setForeground(QColor(C["text3"]))
                elif c == owner_col:
                    ch.setForeground(QColor(C["ink"]))
            tc.mergeCharFormat(ch)


# ---------------------------------------------------------------------------
# HTML builders (Qt rich-text subset: tables + inline styles)
# ---------------------------------------------------------------------------

_BUBBLE_PAD_V = 10
_BUBBLE_PAD = 17  # one-cell tables with this side padding are chat bubbles; RichTextView paints them round

_PLACEHOLDER_PREFIXES = ("电脑发言人", "本地发言人", "发言人")


def avatar_letter(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return "?"
    for prefix in _PLACEHOLDER_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):][-1].upper()
    return name[0].upper()


def speaker_colors(record: MeetingRecord) -> dict[str, tuple[str, str]]:
    """Hues go by who spoke first, exactly as in the meeting's picture."""
    order = dict.fromkeys(s.speaker for s in sorted(record.segments, key=lambda s: s.start) if s.end > s.start)
    order.update(dict.fromkeys(record.unique_speakers()))
    return {sp: SPEAKER_COLORS[i % len(SPEAKER_COLORS)] for i, sp in enumerate(order)}


def build_transcript_html(
    record: MeetingRecord,
    my_name: str,
    playable: bool = False,
) -> tuple[str, dict[str, tuple[str, str, str]]]:
    """Group consecutive turns of one speaker; avatar + name + time (optional play link), then paragraphs."""
    colors = speaker_colors(record)
    groups: list[tuple[str, list]] = []
    for seg in record.segments:
        if groups and groups[-1][0] == seg.speaker and seg.start - groups[-1][1][-1].end < 20:
            groups[-1][1].append(seg)
        else:
            groups.append((seg.speaker, [seg]))

    avatars: dict[str, tuple[str, str, str]] = {}
    parts: list[str] = []
    index = 0
    for speaker, segs in groups:
        name = record.resolved_speaker(speaker)
        if record.is_research and speaker in record.advisors:
            name += " · 导师"
        fg, bg = speaker_tint(colors.get(speaker, SELF_COLOR))
        letter = avatar_letter(name)
        key = f"s{ord(letter):x}-{fg[1:]}"
        avatars[key] = (letter, fg, bg)
        time_txt = format_timestamp(segs[0].start)
        if len(segs) > 1 or segs[0].end - segs[0].start >= 1:
            time_txt += f" – {format_timestamp(segs[-1].end)}"
        play_html = (
            f"&nbsp;&nbsp;<a href='play:{index}' style='color:{C['text2']}; text-decoration:none; font-size:11px;'>▶ 试听</a>"
            if playable
            else ""
        )
        paras = "".join(
            f"<p style='margin:{0 if i == 0 else 8}px 0 0 0; line-height:142%; color:{C['body']};'>"
            f"<a href='segment:{index+i}' style='color:{C['body']};text-decoration:none;'>{html.escape(s.text)}</a></p>"
            for i, s in enumerate(segs)
        )
        index += len(segs)
        parts.append(
            "<table width='100%' cellspacing='0' cellpadding='0' style='margin-bottom:20px;'><tr>"
            f"<td width='40' valign='top'><img src='avatar:{key}' width='28' height='28'></td>"
            "<td valign='top'>"
            f"<p style='margin:3px 0 5px 0;'><span style='color:{C['ink']}; font-weight:700;'>{html.escape(name)}</span>"
            f"<span style='color:{C['text3']}; font-size:12px;'>&nbsp;&nbsp;{time_txt}</span>{play_html}</p>"
            f"{paras}</td></tr></table>"
        )
    return "".join(parts), avatars


ASSISTANT_AVATAR = {"bot": ("*", "", "")}  # painted in the current theme's black and white


def _inline_markdown(text: str) -> str:
    body = html.escape(text.strip())
    body = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", body)
    body = re.sub(r"(?m)^\s*[-*]\s+", "• ", body)
    return body.replace("\n", "<br>")


def build_qa_html(items: list[dict[str, str]], streaming: bool = False) -> str:
    parts: list[str] = []
    last = len(items) - 1
    for idx, msg in enumerate(items):
        content = msg.get("content", "")
        if msg.get("role") == "user":
            body = html.escape(content.strip()).replace("\n", "<br>")
            parts.append(
                "<table width='100%' cellspacing='0' cellpadding='0' style='margin:16px 0 4px 0;'><tr>"
                "<td width='22%'></td><td align='right'>"
                "<table cellspacing='0' cellpadding='0'><tr>"
                f"<td style='padding:{_BUBBLE_PAD_V}px {_BUBBLE_PAD}px; color:{C['ink']};'>{body}</td>"
                "</tr></table></td></tr></table>"
            )
        else:
            if streaming and idx == last and content.strip() in ("", "正在查阅逐字稿并思考..."):
                body = f"<span style='color:{C['text3']};'>正在查阅逐字稿并思考…</span>"
            else:
                body = _inline_markdown(content)
            parts.append(
                "<table width='100%' cellspacing='0' cellpadding='0' style='margin:10px 0 6px 0;'><tr>"
                "<td width='36' valign='top'><img src='avatar:bot' width='26' height='26'></td>"
                "<td valign='top'>"
                f"<p style='margin:4px 0 4px 0; color:{C['text3']}; font-size:13px;'>会议助手</p>"
                f"<p style='margin:0; line-height:158%; color:{C['body']};'>{body}</p>"
                "</td><td width='6%'></td></tr></table>"
            )
    return "".join(parts)


# ---------------------------------------------------------------------------
# History list
# ---------------------------------------------------------------------------

# Only unusual rows are labelled; a finished meeting needs no badge.
_STATUS_STYLE = {
    "transcript": "未出纪要",
    "empty": "无内容",
}


def parse_created(created_at: str) -> datetime | None:
    try:
        return datetime.strptime(created_at[:19], "%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return None


def history_group(created_at: str, now: datetime | None = None) -> str:
    dt = parse_created(created_at)
    if dt is None:
        return "更早"
    now = now or datetime.now()
    days = (now.date() - dt.date()).days
    if days <= 0:
        return "今天"
    if days == 1:
        return "昨天"
    if days < 7:
        return "近 7 天"
    if dt.year == now.year:
        return f"{dt.month} 月"
    return f"{dt.year} 年 {dt.month} 月"


def history_meta(record: MeetingRecord, group: str) -> str:
    dt = parse_created(record.created_at)
    if dt is None:
        when = record.created_at[5:16]
    elif group in ("今天", "昨天"):
        when = dt.strftime("%H:%M")
    else:
        when = f"{dt.month}月{dt.day}日 {dt.strftime('%H:%M')}"
    parts = [when]
    if record.is_research:
        parts.insert(0, "组会")
    if record.duration_seconds > 0:
        parts.append(format_timestamp(record.duration_seconds))
    n_spk = len(record.unique_speakers())
    if n_spk:
        parts.append(f"{n_spk} 人")
    return " · ".join(parts)


def history_status(record: MeetingRecord) -> str:
    if record.minutes_markdown.strip():
        return "minutes"
    if record.segments:
        return "transcript"
    return "empty"


@dataclass(frozen=True)
class HistoryEntry:
    """Small in-memory list row, without voiceprints, version bodies or raw Q&A."""
    meeting_id: str
    created_at: str
    title: str
    group: str
    meta: str
    status: str
    search: str
    project: str = ""
    spans: tuple = ()  # who spoke when, for the cover
    when: datetime | None = None
    duration: float = 0.0
    tasks: tuple = ()  # still open: (what, who, by when)


def history_card(r):
    group = history_group(r.created_at)
    status = history_status(r)
    meta = history_meta(r,group)
    if status != "minutes" and group not in ("今天","昨天"):
        meta = meta.split(" · ",1)[0]
    return HistoryEntry(r.meeting_id,r.created_at,("可恢复 · " if r.draft else "")+r.title,
                        group,meta,status,search_text(r),r.project if r.is_research else "",
                        art.talk_spans(r.segments), parse_created(r.created_at), r.duration_seconds,
                        tuple((t.get("text", ""), t.get("owner", ""), t.get("due", ""))
                              for t in r.tasks if not t.get("done")))


def history_entries(storage, cache, pending=None):
    """Don't decode hundreds of unchanged JSON transcripts on every UI refresh."""
    updated = {}
    today = datetime.now().date()
    storage.base_dir.mkdir(parents=True, exist_ok=True)
    for directory in storage.base_dir.iterdir():
        if not directory.is_dir() or directory.is_symlink():
            continue
        path = directory / "meeting.json"
        try:
            stat = path.stat()
        except OSError:
            continue
        key = (path, stat.st_mtime_ns, stat.st_size, today)
        card = cache.get(key)
        if not card:
            r = storage.load_meeting(directory.name)
            if not r:
                continue
            card=history_card(r)
        updated[key]=card
    cache.clear()
    cache.update(updated)
    rows = {card.meeting_id:card for card in updated.values()}
    rows.update({mid:history_card(record) for mid,record in (pending or {}).items()})
    return sorted(rows.values(), key=lambda c:(c.created_at,c.meeting_id),reverse=True)


class HistoryDelegate(QStyledItemDelegate):
    """Sidebar rows: group captions, and meetings with their cover, title and one quiet line."""

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        height = {"header": 34, "empty": 90}.get(index.data(ROLE_KIND), 54)
        return QSize(option.rect.width(), height)

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        r = QRectF(option.rect)
        kind = index.data(ROLE_KIND)
        text = index.data(Qt.ItemDataRole.DisplayRole) or ""
        middle = int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        if kind in ("header", "empty"):
            p.setFont(ui_font(12 if kind == "header" else 13))
            p.setPen(QColor(C["text3"]))
            if kind == "header":
                p.drawText(r.adjusted(11, 10, -8, 0), middle, text)
            else:
                p.drawText(r.adjusted(10, 0, -10, 0),
                           int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)
            p.restore()
            return

        enabled = bool(option.state & QStyle.StateFlag.State_Enabled)
        row = r.adjusted(0, 1, 0, -1)
        fill = ("press" if option.state & QStyle.StateFlag.State_Selected
                else "well" if option.state & QStyle.StateFlag.State_MouseOver else "")
        if fill:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C[fill]))
            p.drawRoundedRect(row, 12, 12)

        cover = QRectF(row.left() + 8, row.center().y() - 18, 36, 36)
        dpr = option.widget.devicePixelRatioF() if option.widget else 1.0
        p.setOpacity(1.0 if enabled else .45)
        p.drawPixmap(cover.topLeft(), art.cover_pixmap(index.data(ROLE_SPANS) or (), 36, 9, dpr))
        left = cover.right() + 10
        width = row.right() - left - 10

        face = ui_font(14)
        p.setFont(face)
        p.setPen(QColor(C["ink"]))
        p.drawText(QRectF(left, row.top() + 6, width, 21), middle,
                   QFontMetrics(face).elidedText(text, Qt.TextElideMode.ElideRight, int(width)))
        face = ui_font(12)
        p.setFont(face)
        fm = QFontMetrics(face)
        status = _STATUS_STYLE.get(index.data(ROLE_STATUS) or "", "")
        room = fm.horizontalAdvance(status) + 8 if status else 0
        p.setPen(QColor(C["text2"]))
        p.drawText(QRectF(left, row.top() + 27, width - room, 18), middle,
                   fm.elidedText(index.data(ROLE_META) or "", Qt.TextElideMode.ElideRight, int(width - room)))
        if status:
            p.setPen(QColor(C["amber"]))
            p.drawText(QRectF(left, row.top() + 27, width, 18),
                       int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter), status)
        p.restore()


class TaskDelegate(QStyledItemDelegate):
    """Keep native keyboard checks and give the title, owner and deadline distinct roles."""

    HEIGHT = 60

    def sizeHint(self,option,index):
        return QSize(225,self.HEIGHT)

    def paint(self,p,option,index):
        p.save()
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        rect = QRectF(option.rect)
        checked = index.data(Qt.CheckStateRole) == Qt.Checked.value
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        task = index.data(Qt.UserRole) or {}
        if selected or hover:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(C["well"]))
            p.drawRoundedRect(rect.adjusted(0,1,0,-1),12,12)
        elif index.row():
            p.fillRect(QRectF(rect.left()+42,rect.top(),rect.width()-42,1),QColor(C["border"]))
        box = QRectF(rect.left()+12,rect.center().y()-9.5,19,19)
        p.setBrush(QColor(C["brand"]) if checked else Qt.NoBrush)
        p.setPen(QPen(QColor(C["brand" if checked else "line_hover"]),1.4))
        p.drawEllipse(box)
        if checked:
            p.drawImage(box.adjusted(3,3,-3,-3),icons.render_image("check",C["onact"],13,2.0))
        left = box.right()+12
        width = max(0,int(rect.right()-left-12))
        title = ui_font(14)
        title.setStrikeOut(checked)
        p.setFont(title)
        p.setPen(QColor(C["text3" if checked else "ink"]))
        text = QFontMetrics(title).elidedText(task.get("text",""),Qt.ElideRight,width)
        p.drawText(QRectF(left,rect.top()+9,width,22),Qt.AlignVCenter|Qt.AlignLeft,text)
        sub = ui_font(12)
        p.setFont(sub)
        p.setPen(QColor(C["text2"]))
        label = (task.get("owner") or "待认领")+" · "+(task.get("due") or "时间待定")
        if checked:
            label+=" · 已完成"
        tag = format_timestamp(task["time"]) if task.get("time") is not None else ""
        room = QFontMetrics(sub).horizontalAdvance(tag)+14 if tag else 0
        p.drawText(QRectF(left,rect.top()+31,width-room,20),Qt.AlignVCenter|Qt.AlignLeft,
                   QFontMetrics(sub).elidedText(label,Qt.ElideRight,max(0,width-room)))
        if tag:
            p.setPen(QColor(C["text3"]))
            p.drawText(QRectF(left,rect.top()+31,width,20),Qt.AlignVCenter|Qt.AlignRight,tag)
        p.restore()

    @staticmethod
    def fit(view, row_height):
        """Let a list take only the height its rows need, so whatever follows sits right below it."""
        view.setMaximumHeight(max(1,view.count())*(row_height+view.spacing())+view.spacing()+4)

    def editorEvent(self,event,model,option,index):
        if event.type() in (QEvent.MouseButtonPress,QEvent.MouseButtonDblClick,QEvent.MouseButtonRelease):
            if event.button()==Qt.LeftButton and 0<=event.position().x()-option.rect.left()<=40:
                if event.type()==QEvent.MouseButtonRelease:
                    state=Qt.Unchecked if index.data(Qt.CheckStateRole)==Qt.Checked.value else Qt.Checked
                    model.setData(index,state.value,Qt.CheckStateRole)
                return True
            return False
        return super().editorEvent(event,model,option,index)


class MarkerDelegate(QStyledItemDelegate):
    """A marked moment: its time as a pill, then what was being said."""

    HEIGHT = 38

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        return QSize(200, self.HEIGHT)

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        r = QRectF(option.rect)
        if option.state & (QStyle.StateFlag.State_MouseOver | QStyle.StateFlag.State_Selected):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C["well"]))
            p.drawRoundedRect(r, 12, 12)
        clock, _, line = (index.data(Qt.ItemDataRole.DisplayRole) or "").partition("   ")
        font = ui_font(12)
        p.setFont(font)
        pill = QRectF(r.left() + 10, r.center().y() - 10, QFontMetrics(font).horizontalAdvance(clock) + 16, 20)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(C["well"]))
        p.drawRoundedRect(pill, 10, 10)
        p.setPen(QColor(C["text2"]))
        p.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), clock)
        font = ui_font(14)
        p.setFont(font)
        p.setPen(QColor(C["body"]))
        room = r.right() - pill.right() - 22
        p.drawText(QRectF(pill.right() + 12, r.top(), room, r.height()), int(Qt.AlignmentFlag.AlignVCenter),
                   QFontMetrics(font).elidedText(line, Qt.TextElideMode.ElideRight, int(max(0, room))))
        p.restore()
