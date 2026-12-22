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
    QPainter,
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
from app.ui import icons
from app.ui.styles import C, FONT_FAMILY, MONO_FAMILY, SELF_COLOR, SPEAKER_COLORS, repolish

ROLE_KIND = Qt.ItemDataRole.UserRole + 1
ROLE_META = Qt.ItemDataRole.UserRole + 2
ROLE_STATUS = Qt.ItemDataRole.UserRole + 3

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
    lay.setContentsMargins(10, 0, 10, 0)
    lay.setSpacing(10)
    ic = QLabel()
    ic.setPixmap(icons.pixmap(icon_name, C["text2"], 16))
    ic.setFixedSize(16, 16)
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
        self._margin = 20
        self._blocks: list[tuple[object, QColor]] = []  # rounded fills painted behind these frames
        self.document().setDocumentMargin(self._margin)

    def set_empty(self, icon_name: str, title: str, body: str) -> None:
        self._empty = (icon_name, title, body)
        self.viewport().update()

    def set_document_margin(self, margin: int) -> None:
        self._margin = margin
        self.document().setDocumentMargin(margin)

    def setHtml(self, text: str) -> None:  # noqa: N802
        self._blocks = []
        super().setHtml(text)
        self.document().setDocumentMargin(self._margin)
        self._adopt_bubbles()

    def clear(self) -> None:
        self._blocks = []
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
                self._blocks.append((frame, QColor(C["brand_soft"])))

    def _paint_blocks(self) -> None:
        if not self._blocks:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.translate(-self.horizontalScrollBar().value(), -self.verticalScrollBar().value())
        layout = self.document().documentLayout()
        for frame, fill in self._blocks:
            fmt = frame.frameFormat()
            r = layout.frameBoundingRect(frame).adjusted(
                fmt.leftMargin(), fmt.topMargin(), -fmt.rightMargin(), -fmt.bottomMargin()
            )
            if isinstance(frame, QTextTable):  # Qt reports nested tables shifted by their cell padding
                r.translate(-_BUBBLE_PAD, -_BUBBLE_PAD_V)
            p.setBrush(fill)
            p.drawRoundedRect(r, 11, 11)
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
        p.setBrush(QColor(bg))
        p.drawEllipse(QRectF(0, 0, px, px))
        if letter == "*":
            inner = icons.render_image("sparkle", fg, px * 0.62)
            off = (px - inner.width()) / 2
            p.drawImage(QPointF(off, off), inner)
        else:
            font = QFont(FONT_FAMILY)
            font.setPixelSize(max(8, int(px * 0.45)))
            font.setBold(True)
            p.setFont(font)
            p.setPen(QColor(fg))
            p.drawText(QRectF(0, 0, px, px - 1), Qt.AlignmentFlag.AlignCenter, letter)
        p.end()
        img.setDevicePixelRatio(dpr)
        return img

    def paintEvent(self, event) -> None:  # noqa: N802
        self._paint_blocks()
        super().paintEvent(event)
        if not self.document().isEmpty() or not self._empty:
            return
        icon_name, title, body = self._empty
        r = QRectF(self.viewport().rect())
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)

        body_font = QFont(FONT_FAMILY)
        body_font.setPixelSize(12)
        text_w = min(r.width() - 48, 340.0)
        body_rect = QFontMetrics(body_font).boundingRect(
            0, 0, int(max(40, text_w)), 400, int(Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap), body
        )
        block_h = 44 + 16 + 22 + 6 + body_rect.height()
        top = r.center().y() - block_h / 2 - 12
        cx = r.center().x()

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(C["surface2"]))
        p.drawEllipse(QRectF(cx - 22, top, 44, 44))
        glyph = icons.render_image(icon_name, C["text3"], 20, max(1.0, self.devicePixelRatioF()))
        p.drawImage(QPointF(cx - 10, top + 12), glyph)

        title_font = QFont(FONT_FAMILY)
        title_font.setPixelSize(14)
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor(C["text2"]))
        p.drawText(QRectF(r.left() + 16, top + 60, r.width() - 32, 22), Qt.AlignmentFlag.AlignCenter, title)

        p.setFont(body_font)
        p.setPen(QColor(C["text3"]))
        p.drawText(
            QRectF(cx - text_w / 2, top + 88, text_w, body_rect.height() + 4),
            int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap),
            body,
        )
        p.end()


def link_timestamps(view):
    block = view.document().begin()
    while block.isValid():
        for match in STAMP.finditer(block.text()):
            c = QTextCursor(block)
            # Qt counts UTF-16 units, including surrogate pairs.
            start = len(block.text()[:match.start()].encode("utf-16-le")) // 2
            c.setPosition(block.position() + start)
            c.setPosition(c.position()+len(match[0]), QTextCursor.KeepAnchor)
            fmt = QTextCharFormat()
            fmt.setAnchor(True)
            fmt.setAnchorHref("stamp:" + str(seconds(match[1])))
            fmt.setForeground(QColor(C["brand_text"]))
            fmt.setBackground(QColor(C["brand_soft"]))
            fmt.setFontWeight(600)
            c.mergeCharFormat(fmt)
        block = block.next()


class MarkdownView(RichTextView):
    """Renders meeting minutes Markdown with document-like typography."""

    def __init__(self, empty_icon: str, empty_title: str, empty_body: str, parent: QWidget | None = None) -> None:
        super().__init__(empty_icon, empty_title, empty_body, parent)
        self.set_document_margin(30)

    def set_markdown(self, md: str) -> None:
        if not (md or "").strip():
            self.clear()
            return
        self._blocks = []
        # Some models omit the blockquote marker even when the template requests it.
        md = re.sub(r"(?m)^(\*\*核心结论(?:速览)?\*\*.*)$", r"> \1", md,count=1)
        self.setMarkdown(md)
        for frame in style_markdown_document(self.document()):
            self._blocks.append((frame, QColor(C["brand_soft"])))
        self.document().setDocumentMargin(self._margin)
        link_timestamps(self)
        self.moveCursor(QTextCursor.MoveOperation.Start)
        self.verticalScrollBar().setValue(0)


def _px_format(px: int) -> QTextCharFormat:
    fmt = QTextCharFormat()
    fmt.setProperty(QTextFormat.Property.FontPixelSize, px)
    return fmt


def style_markdown_document(doc: QTextDocument, base_px: int = 14) -> list:
    """Apply reading typography to a setMarkdown() document; returns the callout frames to paint."""
    ink = QColor(C["ink"])
    heading_px = {1: 21, 2: 17, 3: 15, 4: 14, 5: 14, 6: 13}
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
            nbf.setTopMargin(24 if level <= 2 else 16)
            nbf.setBottomMargin(8 if level <= 2 else 6)
            nbf.setLineHeight(140, _PROPORTIONAL)
            bc.setBlockFormat(nbf)
            cf = QTextCharFormat()
            cf.setFontFamilies([FONT_FAMILY])
            cf.setProperty(QTextFormat.Property.FontPixelSize, heading_px.get(level, base_px))
            cf.setFontWeight(QFont.Weight.Bold)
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

            # inline `code` (used for time references like (05:12))
            it = block.begin()
            while not it.atEnd():
                frag = it.fragment()
                if frag.isValid() and frag.charFormat().fontFixedPitch():
                    fc = QTextCursor(doc)
                    fc.setPosition(frag.position())
                    fc.setPosition(frag.position() + frag.length(), QTextCursor.MoveMode.KeepAnchor)
                    code = _px_format(base_px - 2)
                    code.setFontFamilies([MONO_FAMILY, FONT_FAMILY])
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
        ff.setPadding(15)
        ff.setTopMargin(2)
        ff.setBottomMargin(8)
        callouts.append(qc.insertFrame(ff))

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
    prio_colors = {"高": C["red_text"], "紧急": C["red_text"], "P0": C["red_text"], "中": C["amber"], "P1": C["amber"],
                   "低": C["text3"], "P2": C["text3"]}

    for r in range(table.rows()):
        for c in range(table.columns()):
            cell = table.cellAt(r, c)
            cfmt = cell.format().toTableCellFormat()
            cfmt.setLeftPadding(10)
            cfmt.setRightPadding(10)
            cfmt.setTopPadding(9)
            cfmt.setBottomPadding(9)
            cfmt.setBottomBorder(1)
            cfmt.setBottomBorderStyle(QTextFrameFormat.BorderStyle.BorderStyle_Solid)
            cfmt.setBottomBorderBrush(QBrush(QColor(C["border2"] if r == 0 else C["border"])))
            cell.setFormat(cfmt)

            tc = cell.firstCursorPosition()
            tc.setPosition(cell.lastCursorPosition().position(), QTextCursor.MoveMode.KeepAnchor)
            ch = _px_format(base_px - 1)
            if r == 0:
                ch.setFontWeight(QFont.Weight.Bold)
                ch.setForeground(QColor(C["text3"]))
            else:
                text = tc.selectedText().strip()
                if c == prio_col and text in prio_colors:
                    ch.setForeground(QColor(prio_colors[text]))
                    ch.setFontWeight(QFont.Weight.Bold)
                elif text == "待确认":
                    ch.setForeground(QColor(C["text3"]))
                elif c == owner_col:
                    ch.setForeground(QColor(C["ink"]))
            tc.mergeCharFormat(ch)


# ---------------------------------------------------------------------------
# HTML builders (Qt rich-text subset: tables + inline styles)
# ---------------------------------------------------------------------------

_BUBBLE_PAD_V = 10
_BUBBLE_PAD = 15  # one-cell tables with this side padding are chat bubbles; RichTextView paints them round

_PLACEHOLDER_PREFIXES = ("电脑发言人", "本地发言人", "发言人")


def avatar_letter(name: str) -> str:
    name = (name or "").strip()
    if not name:
        return "?"
    for prefix in _PLACEHOLDER_PREFIXES:
        if name.startswith(prefix) and len(name) > len(prefix):
            return name[len(prefix):][-1].upper()
    return name[0].upper()


def speaker_colors(record: MeetingRecord, my_name: str) -> dict[str, tuple[str, str]]:
    colors: dict[str, tuple[str, str]] = {}
    i = 0
    for sp in record.unique_speakers():
        if sp == my_name:
            colors[sp] = SELF_COLOR
        else:
            colors[sp] = SPEAKER_COLORS[i % len(SPEAKER_COLORS)]
            i += 1
    return colors


def build_transcript_html(record: MeetingRecord, my_name: str) -> tuple[str, dict[str, tuple[str, str, str]]]:
    """Group consecutive turns of one speaker; avatar + name + time, then the paragraphs."""
    colors = speaker_colors(record, my_name)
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
        fg, bg = colors.get(speaker, SELF_COLOR)
        letter = avatar_letter(name)
        key = f"s{ord(letter):x}-{fg[1:]}"
        avatars[key] = (letter, fg, bg)
        if QColor(C["surface"]).lightness() < 100:
            fg = QColor(fg).lighter(190).name()
        time_txt = format_timestamp(segs[0].start)
        if len(segs) > 1 or segs[0].end - segs[0].start >= 1:
            time_txt += f" – {format_timestamp(segs[-1].end)}"
        paras = "".join(
            f"<p style='margin:{0 if i == 0 else 6}px 0 0 0; line-height:155%; color:{C['body']};'>"
            f"<a href='segment:{index+i}' style='color:{C['body']};text-decoration:none;'>{html.escape(s.text)}</a></p>"
            for i, s in enumerate(segs)
        )
        index += len(segs)
        parts.append(
            "<table width='100%' cellspacing='0' cellpadding='0' style='margin-bottom:18px;'><tr>"
            f"<td width='40' valign='top'><img src='avatar:{key}' width='28' height='28'></td>"
            "<td valign='top'>"
            f"<p style='margin:1px 0 3px 0;'><span style='color:{fg}; font-weight:700;'>{html.escape(name)}</span>"
            f"<span style='color:{C['text3']}; font-size:12px;'>&nbsp;&nbsp;{time_txt}</span></p>"
            f"{paras}</td></tr></table>"
        )
    return "".join(parts), avatars


ASSISTANT_AVATAR = {"bot": ("*", "#FFFFFF", C["brand"])}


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
                f"<td style='padding:{_BUBBLE_PAD_V}px {_BUBBLE_PAD}px; color:{C['brand_text']};'>{body}</td>"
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
                f"<p style='margin:3px 0 3px 0; color:{C['text3']}; font-size:12px; font-weight:700;'>会议助手</p>"
                f"<p style='margin:0; line-height:158%; color:{C['body']};'>{body}</p>"
                "</td><td width='6%'></td></tr></table>"
            )
    return "".join(parts)


# ---------------------------------------------------------------------------
# History list
# ---------------------------------------------------------------------------

# Only unusual rows are labelled; a finished meeting needs no badge.
_STATUS_STYLE = {
    "transcript": ("未出纪要", "amber", "amber_soft"),
    "empty": ("无内容", "text3", "well"),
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


def history_card(r):
    group = history_group(r.created_at)
    status = history_status(r)
    meta = history_meta(r,group)
    if status != "minutes" and group not in ("今天","昨天"):
        meta = meta.split(" · ",1)[0]
    return HistoryEntry(r.meeting_id,r.created_at,("可恢复 · " if r.draft else "")+r.title,
                        group,meta,status,search_text(r),r.project if r.is_research else "")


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
    """Paints history rows: group captions, and meeting cards with title / meta / status pill."""

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        kind = index.data(ROLE_KIND)
        if kind == "header":
            return QSize(option.rect.width(), 30)
        if kind == "empty":
            return QSize(option.rect.width(), 90)
        return QSize(option.rect.width(), 58)

    def paint(self, p: QPainter, option, index) -> None:
        p.save()
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        r = QRectF(option.rect)
        kind = index.data(ROLE_KIND)
        text = index.data(Qt.ItemDataRole.DisplayRole) or ""

        if kind == "header":
            f = QFont(FONT_FAMILY)
            f.setPixelSize(11)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(C["text3"]))
            p.drawText(r.adjusted(10, 8, -8, 0), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), text)
            p.restore()
            return
        if kind == "empty":
            f = QFont(FONT_FAMILY)
            f.setPixelSize(12)
            p.setFont(f)
            p.setPen(QColor(C["text3"]))
            p.drawText(r.adjusted(10, 0, -10, 0), int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)
            p.restore()
            return

        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        card = r.adjusted(2, 2, -2, -2)
        if selected:
            p.setPen(QColor(C["border"]))
            p.setBrush(QColor(C["surface"]))
            p.drawRoundedRect(card.adjusted(0.5, 0.5, -0.5, -0.5), 9, 9)
        elif hovered:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C["well"]))
            p.drawRoundedRect(card, 9, 9)

        left = card.left() + 12
        width = card.width() - 24

        title_font = QFont(FONT_FAMILY)
        title_font.setPixelSize(13)
        title_font.setBold(selected)
        p.setFont(title_font)
        p.setPen(QColor(C["ink"] if option.state & QStyle.StateFlag.State_Enabled else C["text3"]))
        title = QFontMetrics(title_font).elidedText(text, Qt.TextElideMode.ElideRight, int(width))
        p.drawText(QRectF(left, card.top() + 8, width, 20), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), title)

        meta_font = QFont(FONT_FAMILY)
        meta_font.setPixelSize(11)
        p.setFont(meta_font)
        fm = QFontMetrics(meta_font)
        pill_space = 0.0
        status = _STATUS_STYLE.get(index.data(ROLE_STATUS) or "")
        if status:
            label, fg, bg = status
            pw = fm.horizontalAdvance(label) + 14
            pill = QRectF(card.right() - 10 - pw, card.top() + 32, pw, 17)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C[bg]))
            p.drawRoundedRect(pill, 8.5, 8.5)
            p.setPen(QColor(C[fg]))
            p.drawText(pill, int(Qt.AlignmentFlag.AlignCenter), label)
            pill_space = pw + 8
        p.setPen(QColor(C["text3"]))
        meta = fm.elidedText(index.data(ROLE_META) or "", Qt.TextElideMode.ElideRight, int(width - pill_space))
        p.drawText(QRectF(left, card.top() + 32, width - pill_space, 17), int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), meta)
        p.restore()


class TaskDelegate(QStyledItemDelegate):
    """Keep native keyboard checks and give the title, owner and deadline distinct roles."""
    def sizeHint(self,option,index):
        return QSize(225,68)

    def paint(self,p,option,index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(option.rect).adjusted(1,1,-1,-1)
        checked = index.data(Qt.CheckStateRole) == Qt.Checked.value
        selected = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        task = index.data(Qt.UserRole) or {}
        bg = "brand_soft" if selected else ("well" if hover else "surface2")
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C[bg]))
        p.drawRoundedRect(rect,9,9)
        box = QRectF(rect.left()+12,rect.center().y()-8,16,16)
        p.setBrush(QColor(C["brand"] if checked else C["surface"]))
        p.setPen(QColor(C["brand"] if checked else C["text3"]))
        p.drawRoundedRect(box,4,4)
        if checked:
            p.drawPixmap(box.toRect(),icons.pixmap("check","#FFFFFF",16))
        left = box.right()+11
        width = max(0,int(rect.right()-left-12))
        title = QFont(FONT_FAMILY)
        title.setPixelSize(14)
        title.setBold(not checked)
        title.setStrikeOut(checked)
        p.setFont(title)
        p.setPen(QColor(C["text3" if checked else "ink"]))
        text = QFontMetrics(title).elidedText(task.get("text",""),Qt.ElideRight,width)
        p.drawText(QRectF(left,rect.top()+9,width,22),Qt.AlignVCenter|Qt.AlignLeft,text)
        sub=QFont(FONT_FAMILY)
        sub.setPixelSize(12)
        p.setFont(sub)
        p.setPen(QColor(C["text2"]))
        label = (task.get("owner") or "待认领")+"   ·   "+(task.get("due") or "时间待定")
        if checked:
            label+="   ·   已完成"
        tag = format_timestamp(task["time"]) if task.get("time") is not None else ""
        room = QFontMetrics(sub).horizontalAdvance(tag)+14 if tag else 0
        p.drawText(QRectF(left,rect.top()+33,width-room,22),Qt.AlignVCenter|Qt.AlignLeft,
                   QFontMetrics(sub).elidedText(label,Qt.ElideRight,max(0,width-room)))
        if tag:
            p.setPen(QColor(C["brand_text"]))
            p.drawText(QRectF(left,rect.top()+33,width,22),Qt.AlignVCenter|Qt.AlignRight,tag)
        p.restore()

    def editorEvent(self,event,model,option,index):
        if event.type() in (QEvent.MouseButtonPress,QEvent.MouseButtonDblClick,QEvent.MouseButtonRelease):
            if event.button()==Qt.LeftButton and 0<=event.position().x()-option.rect.left()<=37:
                if event.type()==QEvent.MouseButtonRelease:
                    state=Qt.Unchecked if index.data(Qt.CheckStateRole)==Qt.Checked.value else Qt.Checked
                    model.setData(index,state.value,Qt.CheckStateRole)
                return True
            return False
        return super().editorEvent(event,model,option,index)
