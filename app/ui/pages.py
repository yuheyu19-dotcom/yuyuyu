"""The two full-page scenes besides the meeting document: start screen and live recording."""

from __future__ import annotations

import threading
from datetime import datetime

from PySide6.QtCore import QEasingCurve, QEvent, QObject, QPointF, QRectF, QSize, QSizeF, Qt, QTimer, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QLinearGradient, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui import art, icons, stage
from app.ui.components import ElidedLabel, StatusDot
from app.ui.controls import Glass, Glyph, Segmented
from app.ui.live_view import CaptionView, WaveView
from app.ui.styles import C, EMPHASIS, font, is_dark, repolish

MODES = [
    ("dual", "线上会议", "同时听电脑声音和麦克风"),
    ("mic", "线下会议", "用麦克风收现场的声音"),
    ("system", "只听电脑", "网课、直播、视频回放"),
]
_MARGIN = 44  # from the sidebar to the text, and at the right edge
_WEEKDAYS = "一二三四五六日"


class _Courier(QObject):
    """Brings a finished picture back from the drawing thread."""

    done = Signal(object, object)


class _DropFrame(QWidget):
    """Shown over the picture while a file is held above the window."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(C["ink"]), 2))
        p.setBrush(QColor(C["well"]))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(11, 11, -11, -11), 20, 20)
        p.end()


class HeroArt(QWidget):
    """The picture of one meeting across the whole start page, fading into the page at the bottom.

    It moves where the graphics card allows it (``stage``); otherwise a still is painted in the background.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spans: tuple = art.SAMPLE
        self._pictures: dict[tuple, QPixmap] = {}
        self._shown: QPixmap | None = None
        self._soft: QPixmap | None = None  # the same picture, blurred, for the glass on top of it
        self._wanted: tuple | None = None
        self._opacity = 0.0
        self.cards: tuple = ()  # glass that may lie on top
        self._words: QWidget | None = None
        self.stage: stage.Stage | None = None
        if stage.wanted():
            self.stage = stage.Stage(self)
            self.stage.surroundings = self._surroundings
            self.stage.renderFailed.connect(self._stay_still)
        self._frame = _DropFrame(self)
        self._courier = _Courier()
        self._courier.done.connect(self._arrived)
        self._later = QTimer(self)
        self._later.setSingleShot(True)
        self._later.setInterval(160)  # a window being resized asks once, not for every pixel
        self._later.timeout.connect(self._draw)
        self._fade = QVariantAnimation(self)
        self._fade.setDuration(700)
        self._fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.valueChanged.connect(self._fading)

    def set_spans(self, spans) -> None:
        spans = tuple(spans) or art.SAMPLE
        if spans != self._spans:
            self._spans = spans
            if self.stage is not None:
                self.stage.set_spans(spans)
                self._fading(0.0)
                if self.isVisible():
                    self._fade.start()
            self._ask()

    def set_drop(self, on: bool) -> None:
        self._frame.setVisible(on)

    def set_words(self, topmost: QWidget) -> None:
        """The first line of text on the picture; the light thins out from there on."""
        self._words = topmost
        topmost.installEventFilter(self)

    def _words_at(self) -> float:
        return float(self._words.y()) if self._words is not None else self.height() * .62

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Move:
            self.update()
            self.touch_glass()
        return False

    def _surroundings(self) -> tuple[float, QRectF, float]:
        card = next((c for c in self.cards if c.isVisible()), None)
        if card is None:
            return self._words_at(), QRectF(), 0.0
        corner = card.mapTo(self.window(), QPointF(0, 0)) - self.mapTo(self.window(), QPointF(0, 0))
        return self._words_at(), QRectF(corner, QSizeF(card.size())), float(card.RADIUS)

    def _stay_still(self) -> None:
        """No usable graphics card after all: go on with the still picture."""
        if self.stage is not None:
            self.stage.hide()
            self.stage.deleteLater()
            self.stage = None
            self._fade.stop()
            self._opacity = 0.0
            self._ask()
            self.touch_glass()

    def _key(self) -> tuple:
        scale = min(self.devicePixelRatioF(), 2200 / max(1, self.width()))
        return self._spans, max(8, round(self.width() * scale)), max(8, round(self.height() * scale)), is_dark()

    def _ask(self) -> None:
        if self.stage is None and self.isVisible() and self._key() != self._wanted:
            self._later.start()

    def _draw(self) -> None:
        key = self._key()
        if key == self._wanted:
            return
        self._wanted = key
        ready = self._pictures.get(key)
        if ready is not None:
            self._show(ready)
            return
        spans, w, h, dark = key
        base = QColor(C["surface"]).getRgb()[:3]
        courier = self._courier

        def work() -> None:
            picture = art.hero(spans, w, h, dark, base)
            try:
                courier.done.emit(key, picture)
            except RuntimeError:  # the window is gone
                pass

        threading.Thread(target=work, name="hero-art", daemon=True).start()

    def _arrived(self, key: tuple, picture: QImage) -> None:
        pm = QPixmap.fromImage(picture)
        if len(self._pictures) > 3:
            self._pictures.clear()
        self._pictures[key] = pm
        if key == self._wanted:
            self._show(pm)

    def _show(self, pm: QPixmap) -> None:
        self._shown = pm
        tiny = pm.scaled(max(1, pm.width() // 40), max(1, pm.height() // 40), Qt.AspectRatioMode.IgnoreAspectRatio,
                         Qt.TransformationMode.SmoothTransformation)
        self._soft = tiny.scaled(max(1, pm.width() // 4), max(1, pm.height() // 4),
                                 Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        if self._opacity < 1:
            self._fade.start()
        self.update()
        self.touch_glass()

    def _fading(self, value) -> None:
        self._opacity = float(value)
        if self.stage is not None:
            self.stage.opacity = self._opacity
            self.stage.update()
            return
        self.update()
        self.touch_glass()

    def touch_glass(self, *_value) -> None:
        if self.stage is not None:
            self.stage.refresh()  # it also draws what the glass shows
            return
        for card in self.window().findChildren(Glass):
            card.update()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.stage is not None:
            self.stage.setGeometry(self.rect())
        self._frame.setGeometry(self.rect())
        self._ask()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self.stage is not None and self._opacity < 1:
            self._fade.start()
        self._ask()

    def refresh_theme(self) -> None:
        self._shown = None
        self._opacity = 0.0
        if self.stage is not None:
            self._fade.start()
        self._ask()
        self.update()

    def _paint_picture(self, p: QPainter, pm: QPixmap | None) -> None:
        full = QRectF(self.rect())
        p.fillRect(full, QColor(C["surface"]))
        if pm is None:
            return
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.setOpacity(self._opacity)
        p.drawPixmap(full, pm, QRectF(pm.rect()))
        p.setOpacity(1.0)
        # the picture bows out where the words begin, however tall the window is
        words = self._words_at()
        down = QLinearGradient(0, 0, 0, full.height())
        for y, alpha in ((words - 190, 0.0), (words + 20, .6), (words + 110, .88), (full.height(), 1.0)):
            c = QColor(C["surface"])
            c.setAlphaF(alpha)
            down.setColorAt(min(1.0, max(0.0, y / full.height())), c)
        p.fillRect(full, down)

    def paintEvent(self, event) -> None:  # noqa: N802
        if self.stage is None:
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            self._paint_picture(p, self._shown)
            p.end()

    def paint_soft(self, p: QPainter, card: QWidget) -> None:
        """What a glass card on top of the picture shows: the same spot, out of focus."""
        if self.stage is not None:
            return  # already on the picture itself, right where the card lies
        offset = self.mapTo(self.window(), QPointF(0, 0)) - card.mapTo(self.window(), QPointF(0, 0))
        p.fillRect(QRectF(card.rect()), QColor(C["surface"]))
        p.save()
        p.translate(offset)
        p.setClipRect(QRectF(self.rect()), Qt.ClipOperation.IntersectClip)
        self._paint_picture(p, self._soft)
        p.restore()


class MeetingRow(QAbstractButton):
    """Cover, title and one quiet line; rows are told apart by a hairline."""

    HEIGHT = 60

    def __init__(self, spans, title: str, meta: str, first: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spans, self._title, self._meta, self._first = tuple(spans), title, meta, first
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.setAccessibleName(f"{title}，{meta}")
        art.easel().ready.connect(self.update)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(280, self.HEIGHT)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        r = QRectF(self.rect())
        if self.underMouse() or self.isDown() or self.hasFocus():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(C["well"]))
            p.drawRoundedRect(r.adjusted(0, 1, 0, -1), 12, 12)
        elif not self._first:
            p.fillRect(QRectF(62, 0, r.width() - 62, 1), QColor(C["border"]))
        p.drawPixmap(QPointF(10, r.center().y() - 20), art.cover_pixmap(self._spans, 40, 9, self.devicePixelRatioF()))
        x, w = 62.0, r.width() - 74
        face = font(14)
        p.setFont(face)
        p.setPen(QColor(C["ink"]))
        p.drawText(QRectF(x, 10, w, 21), int(Qt.AlignmentFlag.AlignVCenter),
                   QFontMetricsF(face).elidedText(self._title, Qt.TextElideMode.ElideRight, w))
        face = font(12)
        p.setFont(face)
        p.setPen(QColor(C["text2"]))
        p.drawText(QRectF(x, 31, w, 19), int(Qt.AlignmentFlag.AlignVCenter),
                   QFontMetricsF(face).elidedText(self._meta, Qt.TextElideMode.ElideRight, w))
        p.end()


class StatsLine(QWidget):
    """A few figures in a row: number, then what it counts, with hairlines between them."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[tuple[str, str]] = []
        self.setFixedHeight(64)

    def set_items(self, items: list[tuple[str, str]]) -> None:
        self._items = items
        self.setAccessibleName("，".join(f"{label} {number}" for number, label in items))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        big, small = font(21, EMPHASIS, display=True), font(13)
        x, base = 0.0, 39.0
        for i, (number, label) in enumerate(self._items):
            need = QFontMetricsF(big).horizontalAdvance(number) + 8 + QFontMetricsF(small).horizontalAdvance(label)
            if x + need > self.width():
                break
            if i:
                p.fillRect(QRectF(x - 24, 21, 1, 22), QColor(C["border2"]))
            p.setFont(big)
            p.setPen(QColor(C["ink"]))
            p.drawText(QPointF(x, base), number)
            x += QFontMetricsF(big).horizontalAdvance(number) + 8
            p.setFont(small)
            p.setPen(QColor(C["text2"]))
            p.drawText(QPointF(x, base), label)
            x += QFontMetricsF(small).horizontalAdvance(label) + 48
        p.fillRect(QRectF(0, self.height() - 1, self.width(), 1), QColor(C["border"]))
        p.end()


class HomePage(QScrollArea):
    start_requested = Signal()
    import_requested = Signal()
    mode_changed = Signal(str)
    open_requested = Signal(str, int)  # meeting id, tab

    def __init__(self, mode: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PageScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        page = QWidget()
        page.setObjectName("Page")
        self.setWidget(page)
        whole = QVBoxLayout(page)
        whole.setContentsMargins(0, 0, 0, 0)
        whole.setSpacing(0)

        self.art = HeroArt()
        whole.addWidget(self.art)
        self._hero_box = QVBoxLayout(self.art)
        self._hero_box.setSpacing(0)
        v = self._hero_box
        v.addStretch(1)

        self.kicker = QLabel()
        self.kicker.setObjectName("Kicker")
        self.art.set_words(self.kicker)
        self.hero = QLabel()
        self.hero.setObjectName("Hero")
        self.hero.setMinimumWidth(1)
        self.sub = QLabel()
        self.sub.setObjectName("HeroSub")
        self.sub.setMinimumWidth(1)
        v.addWidget(self.kicker)
        v.addSpacing(4)
        v.addWidget(self.hero)
        v.addSpacing(6)
        v.addWidget(self.sub)
        v.addSpacing(26)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("StartTitle")
        self.title_edit.setMinimumWidth(210)
        self.title_edit.setMaximumWidth(340)
        self.title_edit.returnPressed.connect(self.start_requested)
        row.addWidget(self.title_edit, 1)
        self.modes = Segmented([name for _, name, _ in MODES])
        for i, (_, _, about) in enumerate(MODES):
            self.modes.button(i).setToolTip(about)
        self.modes.picked.connect(self._mode_picked)
        row.addWidget(self.modes)
        kind = Segmented(["常规会议", "科研组会"])
        self.session_type = kind.group
        self.normal, self.research = kind.button(0), kind.button(1)
        self.normal.setChecked(True)
        self.research.setToolTip("适用于录音、导入文件和示例会议。转写后可指定本场导师。")
        row.addWidget(kind)
        row.addStretch(1)
        v.addLayout(row)

        self.project_row = QWidget()
        line = QHBoxLayout(self.project_row)
        line.setContentsMargins(0, 10, 0, 0)
        self.project = QComboBox()
        self.project.setObjectName("Tall")
        self.project.setEditable(True)
        self.project.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.project.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.project.setAccessibleName("科研课题")
        self.project.setMaximumWidth(340)
        self.project.lineEdit().setMaxLength(80)
        self.project.lineEdit().setPlaceholderText("输入或选择课题（选填）")
        self.project.setToolTip("写上课题，下次组会就能看到上次的待办")
        line.addWidget(self.project, 1)
        line.addStretch(1)
        v.addWidget(self.project_row)
        self.project_row.hide()
        v.addSpacing(16)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.start_btn = QPushButton("开始记录")
        self.start_btn.setObjectName("RecordBtn")
        self.start_btn.setIcon(icons.icon("record", C["red"]))
        self.start_btn.setIconSize(QSize(18, 18))
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_requested)
        self.import_btn = QPushButton("导入录音或视频")
        self.import_btn.setObjectName("BigBtn")
        self.import_btn.setToolTip("也可以把文件直接拖进窗口。支持 wav / mp3 / m4a / flac / mp4 / mkv 等；只读取，不复制原文件")
        self.import_btn.clicked.connect(self.import_requested)
        self.demo = QPushButton()
        self.check_audio = QPushButton("检查录音设备")
        row.addWidget(self.start_btn)
        row.addWidget(self.import_btn)
        for btn in (self.demo, self.check_audio):
            btn.setObjectName("BigGhost")
            row.addWidget(btn)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(18)

        foot = QHBoxLayout()
        foot.setSpacing(7)
        self.privacy = ElidedLabel("录音只在这台电脑上处理，转成文字后立即删除")
        self.privacy.setObjectName("Fine")
        foot.addWidget(Glyph("shield", "text3", 15))
        foot.addWidget(self.privacy, 3)
        self.caption = QLabel()
        self.caption.setObjectName("Fine")
        self.caption.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        foot.addWidget(self.caption, 0)
        v.addLayout(foot)
        self._notices = QVBoxLayout()
        self._notices.setSpacing(8)
        v.addLayout(self._notices)

        # below the picture: figures, recent meetings, open tasks
        self.shelf = QWidget()
        self._shelf_box = QVBoxLayout(self.shelf)
        self._shelf_box.setSpacing(0)
        self.stats = StatsLine()
        self._shelf_box.addWidget(self.stats)
        self._shelf_box.addSpacing(26)
        columns = QHBoxLayout()
        columns.setSpacing(48)
        self._recent, self._open_tasks = QVBoxLayout(), QVBoxLayout()
        self._column_titles = []
        for box, name in ((self._recent, "最近的会议"), (self._open_tasks, "还没做完的事")):
            col = QVBoxLayout()
            col.setSpacing(8)
            head = QLabel(name)
            head.setObjectName("ColumnTitle")
            head.setContentsMargins(10, 0, 0, 0)
            self._column_titles.append(head)
            box.setSpacing(0)
            col.addWidget(head)
            col.addLayout(box)
            col.addStretch(1)
            columns.addLayout(col, 1)
        self._shelf_box.addLayout(columns)
        whole.addWidget(self.shelf)
        self.shelf.hide()

        # the scroll bar lies on the picture instead of cutting a strip off it
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        real = self.verticalScrollBar()
        self._bar = QScrollBar(Qt.Orientation.Vertical, self)
        self._bar.valueChanged.connect(real.setValue)
        real.valueChanged.connect(self._bar.setValue)
        real.valueChanged.connect(self.art.touch_glass)
        real.rangeChanged.connect(self._place_bar)

        self._inset = 0
        self.set_inset(262)
        self.set_mode(mode)
        self.research.toggled.connect(self._change_session)
        self._change_session(False)
        self.refresh_greeting()

    # -- size -------------------------------------------------------------------

    def set_inset(self, inset: int) -> None:
        self._inset = inset
        left = inset + _MARGIN
        self._hero_box.setContentsMargins(left, 24, _MARGIN, 20)
        self._shelf_box.setContentsMargins(left, 0, _MARGIN, 40)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._fit()
        self._place_bar()

    def _place_bar(self, *_range) -> None:
        real = self.verticalScrollBar()
        self._bar.setRange(real.minimum(), real.maximum())
        self._bar.setPageStep(real.pageStep())
        self._bar.setSingleStep(real.singleStep())
        self._bar.setGeometry(self.width() - 12, 0, 12, self.height())
        self._bar.setVisible(real.maximum() > 0)
        self._bar.raise_()

    def _fit(self) -> None:
        """The picture takes the window; when there are meetings, their figures peek in at the bottom."""
        room = self.viewport().height() - (76 if not self.shelf.isHidden() else 0)
        self.art.setFixedHeight(max(520, room))

    # -- state ------------------------------------------------------------------

    def _mode_picked(self, index: int) -> None:
        self.mode_changed.emit(MODES[index][0])
        self._describe()

    def _change_session(self, on: bool) -> None:
        self.project_row.setVisible(on)
        self.demo.setText("看组会示例" if on else "看示例会议")
        self.title_edit.setPlaceholderText("本次组会主题（可不填）" if on else "会议主题（可不填）")
        self.start_btn.setText("开始组会" if on else "开始记录")
        self._describe()

    def _describe(self) -> None:
        if self.research.isChecked():
            self.sub.setText("按课题归档，转写后可以指定导师，核对实验进展、论文修改和分工。")
        else:
            about = next(text for key, _, text in MODES if key == self.mode())
            self.sub.setText(f"说话的同时出文字，结束后自动整理成纪要。{about}。")

    def set_projects(self, projects) -> None:
        names = list(dict.fromkeys(p for p in projects if p))
        if names == [self.project.itemText(i) for i in range(self.project.count())]:
            return
        current = self.project.currentText()
        self.project.clear()
        self.project.addItems(names)
        self.project.setCurrentIndex(-1)
        self.project.setEditText(current)

    def set_meetings(self, cards) -> None:
        """``cards``: every meeting, newest first (see ``components.HistoryEntry``)."""
        for box in (self._recent, self._open_tasks):
            while box.count():
                w = box.takeAt(0).widget()
                if w:
                    w.deleteLater()
        self.shelf.setVisible(bool(cards))
        drawn = next((c for c in cards if len(c.spans) > 2), None)
        self.art.set_spans(drawn.spans if drawn else ())
        voices = len({s[0] for s in drawn.spans}) if drawn else 3
        what = f"「{drawn.title if len(drawn.title) <= 14 else drawn.title[:13] + '…'}」" if drawn else "一场三个人的会"
        self.caption.setText(f"画的是{what} · {voices} 束光，一束是一个人，说话时亮起来")
        if cards:
            now = datetime.now()
            week = [c for c in cards if c.when and (now.date() - c.when.date()).days < 7]
            minutes = round(sum(c.duration for c in week) / 60)
            spent = f"{minutes // 60} 小时 {minutes % 60} 分" if minutes >= 60 else f"{minutes} 分钟"
            todo = [(c, t) for c in cards for t in c.tasks]
            self.stats.set_items([(str(len(week)), "场，近 7 天"), (spent, "近 7 天的录音"), (str(len(cards)), "场，全部会议"),
                                  (str(len(todo)), "件事还没做完")])
            for i, c in enumerate(cards[:4]):
                row = MeetingRow(c.spans, c.title, f"{c.group} · {c.meta}" if c.group in ("今天", "昨天") else c.meta, i == 0)
                row.clicked.connect(lambda _c=False, mid=c.meeting_id: self.open_requested.emit(mid, 0))
                self._recent.addWidget(row)
            for i, (c, (text, owner, due)) in enumerate(todo[:4]):
                row = MeetingRow(c.spans, text, f"{owner or '待认领'} · {due or '时间待定'} · {c.title}", i == 0)
                row.clicked.connect(lambda _c=False, mid=c.meeting_id: self.open_requested.emit(mid, 2))
                self._open_tasks.addWidget(row)
            if not todo:
                none = QLabel("都做完了。会议里定下的事会出现在这里。")
                none.setObjectName("MutedLabel")
                none.setContentsMargins(10, 8, 0, 0)
                self._open_tasks.addWidget(none)
        self._fit()

    def refresh_greeting(self) -> None:
        now = datetime.now()
        h = now.hour
        part = "夜深了" if h < 5 else "早上好" if h < 11 else "中午好" if h < 13 else "下午好" if h < 18 else "晚上好"
        self.kicker.setText(f"{now.month} 月 {now.day} 日 星期{_WEEKDAYS[now.weekday()]}")
        self.hero.setText(f"{part}，要记录哪场会议？")

    def showEvent(self, event) -> None:  # noqa: N802
        self.refresh_greeting()
        super().showEvent(event)

    def set_mode(self, mode: str) -> None:
        self.modes.set_current(next((i for i, m in enumerate(MODES) if m[0] == mode), 0))

    def mode(self) -> str:
        return MODES[max(0, self.modes.group.checkedId())][0]

    def set_drag_active(self, active: bool) -> None:
        self.art.set_drop(active)
        if active:
            self.hero.setText("松开鼠标，开始转成文字")
        else:
            self.refresh_greeting()

    def set_notices(self, notices: list[tuple[str, str, object]]) -> None:
        """[(message, button label, slot)] — only shown while something still needs setting up."""
        while self._notices.count():
            w = self._notices.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._notices.setContentsMargins(0, 14 if notices else 0, 0, 0)
        for text, action, slot in notices:
            box = QFrame()
            box.setObjectName("Notice")
            box.setMaximumWidth(760)
            h = QHBoxLayout(box)
            h.setContentsMargins(16, 8, 8, 8)
            h.setSpacing(10)
            btn = QPushButton(action)
            btn.clicked.connect(slot)
            h.addWidget(Glyph("alert", "amber", 18))
            h.addWidget(ElidedLabel(text), 1)
            h.addWidget(btn)
            self._notices.addWidget(box)


class LivePage(QWidget):
    pause_requested = Signal()
    stop_requested = Signal()
    copy_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Page")
        self._mode_label = ""
        self._box = v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(_MARGIN, 22, 24, 10)
        head.setSpacing(4)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("TitleEdit")
        self.title_edit.setPlaceholderText("未命名会议")
        self.title_edit.setToolTip("会议主题，录音过程中也可以改")
        self.dot = StatusDot(C["red"])
        self.pill = QLabel("录音中")
        self.pill.setObjectName("LivePill")
        names = QVBoxLayout()
        names.setSpacing(2)
        names.addWidget(self.title_edit)
        state = QHBoxLayout()
        state.setSpacing(6)
        state.addWidget(self.dot)
        state.addWidget(self.pill, 1)
        names.addLayout(state)
        head.addLayout(names, 1)
        self.mark = QPushButton("标重点")
        self.mark.setToolTip("标记当前位置（Ctrl+M / 全局 Ctrl+Alt+M）")
        self.capture_btn = QPushButton("截屏锚点")
        self.capture_btn.setToolTip("截取当前画面或粘贴剪贴板截图，绑定到当前时间点（全局 Ctrl+Alt+S）")
        self.float_btn = QPushButton("悬浮字幕")
        self.copy_btn = QPushButton("复制文字")
        self.copy_btn.setToolTip("复制到目前为止的实时文字")
        self.copy_btn.clicked.connect(self.copy_requested)
        for btn, glyph in (
            (self.mark, "bookmark"),
            (self.capture_btn, "camera"),
            (self.float_btn, "captions"),
            (self.copy_btn, "copy"),
        ):
            btn.setObjectName("GhostBtn")
            btn.setIcon(icons.icon(glyph, C["text2"]))
            head.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
        v.addLayout(head)

        self.captions = CaptionView()
        v.addWidget(self.captions, 1)
        self.wave = WaveView()
        v.addWidget(self.wave)

        dock = Glass()
        dock.setFixedHeight(66)
        dock.RADIUS = 33
        d = QHBoxLayout(dock)
        d.setContentsMargins(28, 0, 12, 0)
        d.setSpacing(8)
        self.timer = QLabel("00:00:00")
        self.timer.setObjectName("Timer")
        self.timer.setMinimumWidth(122)
        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setObjectName("PauseBtn")
        self.pause_btn.setIcon(icons.icon("pause", C["ink"]))
        self.pause_btn.clicked.connect(self.pause_requested)
        self.stop_btn = QPushButton("结束并生成纪要")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setIcon(icons.icon("stop", C["onact"]))
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.clicked.connect(self.stop_requested)
        d.addWidget(self.timer)
        d.addWidget(self.pause_btn)
        d.addWidget(self.stop_btn)
        row = QHBoxLayout()
        row.setContentsMargins(0, 8, 0, 24)
        row.addStretch(1)
        row.addWidget(dock)
        row.addStretch(1)
        v.addLayout(row)

    def set_inset(self, inset: int) -> None:
        self._box.setContentsMargins(inset, 0, 0, 0)

    def begin(self, title: str, mode: str, mode_label: str, my_name: str) -> None:
        self.title_edit.setText(title)
        self._mode_label = mode_label
        self.captions.reset(my_name)
        self.wave.reset(mode)
        self.timer.setText("00:00:00")
        self.set_paused(False)

    def set_paused(self, paused: bool) -> None:
        label = self._mode_label
        self.pill.setText("已暂停" if paused else f"录音中 · {label}" if label else "录音中")
        self.pause_btn.setText("继续" if paused else "暂停")
        self.pause_btn.setIcon(icons.icon("play" if paused else "pause", C["ink"]))
        self.dot.set_color(C["text3"] if paused else C["red"])
        self.dot.set_phase(None)
        self.timer.setProperty("paused", paused)
        repolish(self.timer)
        self.wave.set_paused(paused)
