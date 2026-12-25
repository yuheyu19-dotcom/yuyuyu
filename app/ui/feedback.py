"""How the app talks back: toasts for good news, themed dialogs for questions, and a toggle switch."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QEasingCurve, QEvent, QPropertyAnimation, QRectF, QSize, Qt, QTimer, QVariantAnimation
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.ui import icons
from app.ui.styles import C, emphasize, finish, tint_title_bar


class AppDialog(QDialog):
    """QDialog whose native title bar matches the app."""

    _finished = False

    def showEvent(self, event) -> None:  # noqa: N802
        tint_title_bar(self)
        if not self._finished:
            self._finished = True
            finish(self)
        super().showEvent(event)


class FormDialog(AppDialog):
    """Dialog with a Save button: closing it with unsaved changes asks first."""

    unsaved_text = "关闭后，刚才的改动不会生效。"
    _clean: object = None

    def form_state(self) -> object:
        """Everything the user can change, in comparable form."""
        raise NotImplementedError

    def save_form(self) -> None:
        """Store the form and accept()."""
        raise NotImplementedError

    def mark_clean(self) -> None:
        self._clean = self.form_state()

    def has_changes(self) -> bool:
        return self._clean is not None and self.form_state() != self._clean

    def reject(self) -> None:  # also reached by Esc and the window's close button
        if self.has_changes():
            answer = ask_unsaved(self, self.unsaved_text)
            if answer == "save":
                self.save_form()
                return
            if answer == "back":
                return
        super().reject()


class ToggleSwitch(QCheckBox):
    """Animated on/off switch (drop-in for QCheckBox, no label)."""

    def __init__(self, checked: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(42, 25)
        self.setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._moved)
        self.toggled.connect(self._slide)

    def _slide(self, on: bool) -> None:
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def _moved(self, value) -> None:
        self._pos = float(value)
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(42, 25)

    def hitButton(self, pos) -> bool:  # noqa: N802
        return self.rect().contains(pos)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        off, on = QColor(C["scroll"]), QColor(C["brand"])
        t = self._pos
        mix = QColor(*(int(a + (b - a) * t) for a, b in zip(off.getRgb(), on.getRgb())))
        if not self.isEnabled():
            mix.setAlphaF(0.45)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(mix)
        p.drawRoundedRect(QRectF(0, 0, 42, 25), 12.5, 12.5)
        p.setBrush(QColor(C["onact"]) if t > .5 else QColor("#FFFFFF"))
        p.drawEllipse(QRectF(2 + 17 * t, 2, 21, 21))
        if self.hasFocus():
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QColor(C["text3"]))
            p.drawRoundedRect(QRectF(0.5, 0.5, 41, 24), 12, 12)
        p.end()


class Toast(QFrame):
    """Small dark confirmation at the top of the content area; replaces 'success' message boxes."""

    def __init__(self, host: QWidget, left_inset: int = 0) -> None:
        super().__init__(host)
        self._host = host
        self._inset = left_inset  # center over the content, not under the sidebar
        self.setObjectName("Toast")
        self._dress()
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 0, 18, 0)
        row.setSpacing(10)
        self._icon = QLabel()
        self._text = QLabel()
        self._action = QPushButton()
        emphasize(self._action)
        self._action.setCursor(Qt.CursorShape.PointingHandCursor)
        self._slot: Callable[[], None] | None = None
        self._action.clicked.connect(self._run_action)
        row.addWidget(self._icon)
        row.addWidget(self._text)
        row.addWidget(self._action)

        self._fx = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self._fx)
        self._fade = QPropertyAnimation(self._fx, b"opacity", self)
        self._fade.setDuration(160)
        self._fade.finished.connect(self._faded)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        host.installEventFilter(self)
        self.hide()

    def _dress(self) -> None:
        self.setStyleSheet(
            f"QFrame#Toast {{ background: {C['toast']}; border-radius: 21px; min-height: 42px; max-height: 42px; }}"
            "QFrame#Toast QLabel { color: #F5F5F7; font-size: 14px; }"
            "QFrame#Toast QPushButton { background: transparent; border: none; border-radius: 0; color: #FFFFFF;"
            " padding: 2px 4px; min-height: 0; text-decoration: underline; }"
        )

    def set_inset(self, left_inset: int) -> None:
        self._inset = left_inset
        if self.isVisible():
            self._place()

    def message(self) -> str:
        return self._text.text() if self.isVisibleTo(self._host) else ""

    def notify(self, text: str, kind: str = "ok", action: str = "", slot: Callable[[], None] | None = None) -> None:
        glyph, color = {"ok": ("check_circle", "#F5F5F7"), "warn": ("alert", "#FF8F52"), "info": ("info", "#A1A1A8")}[kind]
        self._dress()
        self._icon.setPixmap(icons.pixmap(glyph, color, 18))
        metrics = self._text.fontMetrics()
        self._text.setText(metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, max(240, self._host.width() - self._inset - 320)))
        self._text.setToolTip(text)
        self._action.setText(action)
        self._action.setVisible(bool(action))
        self._slot = slot
        self.adjustSize()
        self._place()
        self.show()
        self.raise_()
        self._animate(1.0)
        self._timer.start(7000 if action else 3400)

    def dismiss(self) -> None:
        self._animate(0.0)

    def _animate(self, target: float) -> None:
        self._fade.stop()
        self._fade.setStartValue(self._fx.opacity() if self.isVisible() and target == 0.0 else 0.0)
        self._fade.setEndValue(target)
        self._fade.start()

    def _faded(self) -> None:
        if self._fade.endValue() == 0.0:
            self.hide()

    def _run_action(self) -> None:
        if self._slot:
            self._slot()
        self.dismiss()

    def _place(self) -> None:
        self.move(self._inset + (self._host.width() - self._inset - self.width()) // 2, 18)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if obj is self._host and event.type() == QEvent.Type.Resize and self.isVisible():
            self._place()
        return False


class _MessageDialog(AppDialog):
    def __init__(
        self, parent: QWidget | None, title: str, text: str, ok: str, cancel: str, kind: str, danger: bool
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setFixedWidth(440)
        box = QVBoxLayout(self)
        box.setContentsMargins(26, 24, 26, 20)
        box.setSpacing(0)

        row = QHBoxLayout()
        row.setSpacing(14)
        glyph, color, tint = {
            "info": ("info", C["ink"], C["well"]),
            "ask": ("info", C["ink"], C["well"]),
            "warn": ("alert", C["amber"], C["well"]),
            "danger": ("alert", C["red_text"], C["red_soft"]),
        }[kind]
        badge = QLabel()
        badge.setFixedSize(40, 40)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setPixmap(icons.pixmap(glyph, color, 22))
        badge.setStyleSheet(f"background: {tint}; border-radius: 20px;")
        row.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)

        col = QVBoxLayout()
        col.setSpacing(6)
        head = QLabel(title)
        head.setObjectName("DialogTitle")
        head.setWordWrap(True)
        body = QLabel(text)
        body.setTextFormat(Qt.TextFormat.PlainText)
        body.setObjectName("DialogBody")
        body.setWordWrap(True)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        col.addWidget(head)
        col.addWidget(body)
        row.addLayout(col, 1)
        box.addLayout(row)
        box.addSpacing(22)

        self.buttons = buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        if cancel:
            cancel_btn = QPushButton(cancel)
            cancel_btn.setAutoDefault(False)
            cancel_btn.clicked.connect(self.reject)
            buttons.addWidget(cancel_btn)
        ok_btn = QPushButton(ok)
        ok_btn.setObjectName("DangerPrimaryBtn" if danger else "PrimaryBtn")
        ok_btn.setDefault(not danger)
        ok_btn.clicked.connect(self.accept)
        buttons.addWidget(ok_btn)
        box.addLayout(buttons)


def inform(parent: QWidget | None, title: str, text: str, kind: str = "info") -> None:
    _MessageDialog(parent, title, text, "知道了", "", kind, False).exec()


def confirm(
    parent: QWidget | None, title: str, text: str, ok: str = "确定", cancel: str = "取消", danger: bool = False
) -> bool:
    kind = "danger" if danger else "ask"
    return bool(_MessageDialog(parent, title, text, ok, cancel, kind, danger).exec())


def ask_unsaved(parent: QWidget | None, text: str) -> str:
    """'save' | 'discard' | 'back' (closing the question means going back, never losing work)."""
    dlg = _MessageDialog(parent, "改动还没有保存", text, "保存", "继续编辑", "warn", False)
    discard = QPushButton("不保存")
    discard.setObjectName("GhostBtn")
    discard.setAutoDefault(False)
    discard.clicked.connect(lambda: dlg.done(2))
    dlg.buttons.insertWidget(0, discard)
    return {1: "save", 2: "discard"}.get(dlg.exec(), "back")


def ask_text(parent: QWidget | None, title: str, label: str, text: str = "", ok: str = "确定") -> str | None:
    """Single-line prompt; None when cancelled or left empty."""
    dlg = AppDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setFixedWidth(420)
    box = QVBoxLayout(dlg)
    box.setContentsMargins(26, 24, 26, 20)
    box.setSpacing(10)
    head = QLabel(title)
    head.setObjectName("DialogTitle")
    hint = QLabel(label)
    hint.setObjectName("DialogBody")
    hint.setWordWrap(True)
    edit = QLineEdit(text)
    edit.selectAll()
    box.addWidget(head)
    box.addWidget(hint)
    box.addWidget(edit)
    box.addSpacing(10)
    box.addLayout(_ok_cancel(dlg, ok))
    if not dlg.exec():
        return None
    return edit.text().strip() or None


def ask_instruction(parent: QWidget | None, title: str, label: str, presets: list[tuple[str, str]]) -> str | None:
    """Multi-line prompt with one-tap suggestions."""
    dlg = AppDialog(parent)
    dlg.setWindowTitle(title)
    dlg.setFixedWidth(520)
    box = QVBoxLayout(dlg)
    box.setContentsMargins(26, 24, 26, 20)
    box.setSpacing(10)
    head = QLabel(title)
    head.setObjectName("DialogTitle")
    hint = QLabel(label)
    hint.setObjectName("DialogBody")
    hint.setWordWrap(True)
    edit = QPlainTextEdit()
    edit.setPlaceholderText("例如：把结论提前，删掉闲聊内容，待办按负责人分组")
    edit.setFixedHeight(104)
    box.addWidget(head)
    box.addWidget(hint)
    chips = QHBoxLayout()
    chips.setSpacing(6)
    for name, prompt in presets:
        chip = QPushButton(name)
        chip.setObjectName("ChipBtn")
        chip.setToolTip(prompt)
        chip.setAutoDefault(False)
        chip.setCursor(Qt.CursorShape.PointingHandCursor)
        chip.clicked.connect(lambda _c=False, t=prompt: edit.setPlainText(t))
        chips.addWidget(chip)
    chips.addStretch(1)
    box.addLayout(chips)
    box.addWidget(edit)
    box.addSpacing(8)
    box.addLayout(_ok_cancel(dlg, "开始润色"))
    edit.setFocus()
    if not dlg.exec():
        return None
    return edit.toPlainText().strip() or None


def _ok_cancel(dlg: QDialog, ok: str) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(8)
    row.addStretch(1)
    cancel_btn = QPushButton("取消")
    cancel_btn.setAutoDefault(False)
    cancel_btn.clicked.connect(dlg.reject)
    ok_btn = QPushButton(ok)
    ok_btn.setObjectName("PrimaryBtn")
    ok_btn.setDefault(True)
    ok_btn.clicked.connect(dlg.accept)
    row.addWidget(cancel_btn)
    row.addWidget(ok_btn)
    return row
