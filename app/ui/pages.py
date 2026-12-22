"""The two full-page scenes besides the meeting document: start screen and live recording."""

from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.ui import icons
from app.ui.components import ElidedLabel, StatusDot, divider
from app.ui.live_view import CaptionView, WaveView
from app.ui.styles import C, FONT_FAMILY, repolish

MODES = [
    ("dual", "monitor", "线上会议", "同时听电脑声音和麦克风"),
    ("mic", "users", "线下会议", "用麦克风收现场的声音"),
    ("system", "speaker", "只听电脑", "网课、直播、视频回放"),
]


class ModeCard(QAbstractButton):
    def __init__(self, icon_name: str, title: str, desc: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._icon, self._title, self._desc = icon_name, title, desc
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(68)
        self.setAccessibleName(f"{title}：{desc}")
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(200, 68)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing)
        on = self.isChecked()
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QPen(QColor(C["brand"] if on else (C["border2"] if self.underMouse() else C["border"])), 1.6 if on else 1))
        p.setBrush(QColor(C["brand_soft"] if on else (C["surface2"] if self.underMouse() else C["surface"])))
        p.drawRoundedRect(r, 11, 11)

        glyph = icons.render_image(self._icon, C["brand"] if on else C["text2"], 22, max(1.0, self.devicePixelRatioF()))
        p.drawImage(QRectF(r.left() + 14, r.center().y() - 11, 22, 22), glyph)
        x = r.left() + 48
        w = r.right() - x - 8
        f = QFont(FONT_FAMILY)
        f.setPixelSize(14)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(C["brand_text"] if on else C["ink"]))
        p.drawText(QRectF(x, r.top() + 13, w, 20), int(Qt.AlignmentFlag.AlignVCenter), self._title)
        f.setPixelSize(12)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor(C["brand_text"] if on else C["text3"]))
        desc = p.fontMetrics().elidedText(self._desc, Qt.TextElideMode.ElideRight, int(w))
        p.drawText(QRectF(x, r.top() + 34, w, 18), int(Qt.AlignmentFlag.AlignVCenter), desc)
        p.end()


class HomePage(QScrollArea):
    start_requested = Signal()
    import_requested = Signal()
    mode_changed = Signal(str)

    def __init__(self, mode: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("PageScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.viewport().setAutoFillBackground(False)
        page = QWidget()
        page.setObjectName("Page")
        self.setWidget(page)

        outer = QHBoxLayout(page)
        outer.setContentsMargins(36, 32, 36, 32)
        column = QWidget()
        column.setMaximumWidth(760)
        outer.addStretch(1)
        outer.addWidget(column, 100)
        outer.addStretch(1)
        v = QVBoxLayout(column)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addStretch(2)

        self.hero = QLabel()
        self.hero.setObjectName("Hero")
        self.sub = QLabel("说话的同时出文字，结束后自动整理成纪要")
        self.sub.setObjectName("HeroSub")
        top = QHBoxLayout()
        top.addWidget(self.hero, 1)
        toggle = QFrame()
        toggle.setObjectName("SessionToggle")
        bar = QHBoxLayout(toggle)
        bar.setContentsMargins(4, 4, 4, 4)
        bar.setSpacing(2)
        self.session_type = QButtonGroup(self)
        self.normal = QPushButton("常规会议")
        self.research = QPushButton("科研组会")
        for choice in (self.normal, self.research):
            choice.setCheckable(True)
            choice.setObjectName("SessionChoice")
            choice.setCursor(Qt.PointingHandCursor)
            self.session_type.addButton(choice)
            bar.addWidget(choice)
        self.normal.setChecked(True)
        self.research.setToolTip("适用于录音、导入文件和示例会议。转写后可指定本场导师。")
        top.addWidget(toggle)
        v.addLayout(top)
        v.addSpacing(6)
        v.addWidget(self.sub)
        v.addSpacing(24)

        # Start card
        card = QFrame()
        card.setObjectName("StartCard")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(24, 20, 24, 20)
        cv.setSpacing(0)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("StartTitle")
        self.title_edit.setPlaceholderText("这场会议叫什么？（可不填）")
        self.title_edit.returnPressed.connect(self.start_requested)
        cv.addWidget(self.title_edit)
        self.project_row = QWidget()
        project_line = QHBoxLayout(self.project_row)
        project_line.setContentsMargins(0, 10, 0, 0)
        project_line.setSpacing(12)
        label = QLabel("课题")
        label.setObjectName("DialogBody")
        project_line.addWidget(label)
        self.project = QComboBox()
        self.project.setEditable(True)
        self.project.setInsertPolicy(QComboBox.NoInsert)
        self.project.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.project.setAccessibleName("科研课题")
        self.project.lineEdit().setMaxLength(80)
        self.project.lineEdit().setPlaceholderText("输入或选择课题，便于回看上次组会待办（选填）")
        project_line.addWidget(self.project, 1)
        cv.addWidget(self.project_row)
        self.project_row.hide()
        cv.addSpacing(14)
        cv.addWidget(divider())
        cv.addSpacing(18)

        modes = QHBoxLayout()
        modes.setSpacing(10)
        self._group = QButtonGroup(self)
        self._cards: dict[str, ModeCard] = {}
        for key, icon_name, title, desc in MODES:
            c = ModeCard(icon_name, title, desc)
            self._cards[key] = c
            self._group.addButton(c)
            modes.addWidget(c, 1)
            c.clicked.connect(lambda _c=False, k=key: self.mode_changed.emit(k))
        cv.addLayout(modes)
        cv.addSpacing(20)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        lock = QLabel()
        lock.setPixmap(icons.pixmap("shield", C["brand"], 18))
        note = ElidedLabel("录音只在这台电脑上处理，转成文字后立即删除")
        self.privacy = note
        note.setObjectName("MutedLabel")
        foot.addWidget(lock)
        foot.addWidget(note, 1)
        self.start_btn = QPushButton("开始记录")
        self.start_btn.setObjectName("RecordBtn")
        self.start_btn.setIcon(icons.icon("record", "#FFFFFF"))
        self.start_btn.setIconSize(QSize(16, 16))
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_requested)
        foot.addWidget(self.start_btn)
        cv.addLayout(foot)
        v.addWidget(card)
        v.addSpacing(14)

        # Import
        self.drop = QFrame()
        self.drop.setObjectName("DropZone")
        dh = QHBoxLayout(self.drop)
        dh.setContentsMargins(20, 14, 16, 14)
        dh.setSpacing(12)
        di = QLabel()
        di.setPixmap(icons.pixmap("import", C["text2"], 20))
        dt = ElidedLabel("已有录音或视频？拖到窗口里，直接转成文字和纪要")
        dt.setObjectName("DialogBody")
        db = QPushButton("选择文件")
        db.setToolTip("支持 wav / mp3 / m4a / flac / mp4 / mkv 等；只读取，不复制原文件")
        db.clicked.connect(self.import_requested)
        dh.addWidget(di)
        dh.addWidget(dt, 1)
        dh.addWidget(db)
        v.addWidget(self.drop)

        tools = QHBoxLayout()
        self.check_audio = QPushButton("检查录音设备")
        self.demo = QPushButton("打开示例会议")
        self.theme = QPushButton("切换外观")
        for button in (self.check_audio, self.demo, self.theme):
            button.setObjectName("GhostBtn")
            tools.addWidget(button)
        tools.addStretch()
        v.addSpacing(10)
        v.addLayout(tools)
        self._notices = QVBoxLayout()
        self._notices.setContentsMargins(0, 14, 0, 0)
        self._notices.setSpacing(8)
        v.addLayout(self._notices)
        v.addStretch(3)

        self.set_mode(mode)
        self.research.toggled.connect(self._change_session)
        self.refresh_greeting()

    def _change_session(self, on):
        self.project_row.setVisible(on)
        self.sub.setText("按课题归档，转写后可指定导师并核对实验进展、论文修改与分工" if on
                         else "说话的同时出文字，结束后自动整理成纪要")
        self.demo.setText("打开组会示例" if on else "打开示例会议")
        self.title_edit.setPlaceholderText("本次组会主题（可不填）" if on else "这场会议叫什么？（可不填）")
        self.start_btn.setText("开始组会" if on else "开始记录")

    def set_projects(self, projects):
        names = list(dict.fromkeys(p for p in projects if p))
        if names == [self.project.itemText(i) for i in range(self.project.count())]:
            return
        current = self.project.currentText()
        self.project.clear()
        self.project.addItems(names)
        self.project.setCurrentIndex(-1)
        self.project.setEditText(current)

    def refresh_greeting(self) -> None:
        h = datetime.now().hour
        part = "凌晨好" if h < 5 else "早上好" if h < 11 else "中午好" if h < 13 else "下午好" if h < 18 else "晚上好"
        self.hero.setText(f"{part}，要记录哪场会议？")

    def showEvent(self, event) -> None:  # noqa: N802
        self.refresh_greeting()
        super().showEvent(event)

    def set_mode(self, mode: str) -> None:
        self._cards.get(mode, self._cards["dual"]).setChecked(True)

    def mode(self) -> str:
        return next((k for k, c in self._cards.items() if c.isChecked()), "dual")

    def set_drag_active(self, active: bool) -> None:
        self.drop.setProperty("hot", active)
        repolish(self.drop)

    def set_notices(self, notices: list[tuple[str, str, object]]) -> None:
        """[(message, button label, slot)] — only shown while something still needs setting up."""
        while self._notices.count():
            w = self._notices.takeAt(0).widget()
            if w:
                w.deleteLater()
        for text, action, slot in notices:
            box = QFrame()
            box.setObjectName("Notice")
            h = QHBoxLayout(box)
            h.setContentsMargins(16, 9, 10, 9)
            h.setSpacing(10)
            ic = QLabel()
            ic.setPixmap(icons.pixmap("alert", C["amber"], 18))
            btn = QPushButton(action)
            btn.clicked.connect(slot)
            h.addWidget(ic)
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
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(28, 16, 24, 14)
        head.setSpacing(12)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("TitleEdit")
        self.title_edit.setPlaceholderText("未命名会议")
        self.title_edit.setToolTip("会议主题，录音过程中也可以改")
        head.addWidget(self.title_edit, 1)
        self.dot = StatusDot(C["red"])
        self.pill = QLabel("录音中")
        self.pill.setObjectName("LivePill")
        self.copy_btn = QPushButton("复制文字")
        self.copy_btn.setObjectName("GhostBtn")
        self.copy_btn.setIcon(icons.icon("copy", C["text2"]))
        self.copy_btn.setToolTip("复制到目前为止的实时文字")
        self.copy_btn.clicked.connect(self.copy_requested)
        state = QHBoxLayout()
        state.setSpacing(4)
        state.addWidget(self.dot)
        state.addWidget(self.pill)
        head.addLayout(state)
        self.mark = QPushButton("标重点")
        self.mark.setToolTip("标记当前位置（Ctrl+M）")
        self.float_btn = QPushButton("悬浮字幕")
        for btn in (self.mark, self.float_btn):
            btn.setObjectName("GhostBtn")
            head.addWidget(btn)
        head.addWidget(self.copy_btn)
        v.addLayout(head)
        v.addWidget(divider())

        self.captions = CaptionView()
        v.addWidget(self.captions, 1)

        dock_row = QHBoxLayout()
        dock_row.setContentsMargins(28, 10, 28, 22)
        dock = QFrame()
        dock.setObjectName("Dock")
        dock.setMaximumWidth(920)
        d = QHBoxLayout(dock)
        d.setContentsMargins(22, 12, 14, 12)
        d.setSpacing(18)
        self.timer = QLabel("00:00:00")
        self.timer.setObjectName("Timer")
        self.timer.setMinimumWidth(104)
        self.wave = WaveView()
        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setObjectName("PauseBtn")
        self.pause_btn.setIcon(icons.icon("pause", C["ink"]))
        self.pause_btn.clicked.connect(self.pause_requested)
        self.stop_btn = QPushButton("结束并生成纪要")
        self.stop_btn.setObjectName("StopBtn")
        self.stop_btn.setIcon(icons.icon("stop", "#FFFFFF"))
        self.stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stop_btn.clicked.connect(self.stop_requested)
        d.addWidget(self.timer)
        d.addWidget(self.wave, 1)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.pause_btn)
        buttons.addWidget(self.stop_btn)
        d.addLayout(buttons)
        dock_row.addStretch(1)
        dock_row.addWidget(dock, 100)
        dock_row.addStretch(1)
        v.addLayout(dock_row)

    def begin(self, title: str, mode: str, mode_label: str, my_name: str) -> None:
        self.title_edit.setText(title)
        self._mode_label = mode_label
        self.captions.reset(my_name)
        self.wave.reset(mode)
        self.timer.setText("00:00:00")
        self.set_paused(False)

    def set_paused(self, paused: bool) -> None:
        self.pill.setText("已暂停" if paused else f"录音中 · {self._mode_label}")
        self.pause_btn.setText("继续" if paused else "暂停")
        self.pause_btn.setIcon(icons.icon("play" if paused else "pause", C["ink"]))
        self.dot.set_color(C["amber_dot"] if paused else C["red"])
        self.dot.set_phase(None)
        for w in (self.pill, self.timer):
            w.setProperty("paused", paused)
            repolish(w)
        self.wave.set_paused(paused)
