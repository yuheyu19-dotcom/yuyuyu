"""Visual theme — "paper · ink · vermilion" (纸 · 墨 · 朱).

Warm paper-white surfaces, ink-black text and primary actions, and a vermilion red that is
reserved for recording. The app runs on the Fusion style with an explicit light palette, so it
looks the same whether Windows is in light or dark mode (in dark mode the old stylesheet left
many labels white-on-white).
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QComboBox, QStyledItemDelegate, QWidget

from app.ui import icons

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

C: dict[str, str] = {
    # surfaces
    "paper": "#F7F6F3",      # window background
    "sidebar": "#F0EFEB",
    "surface": "#FFFFFF",    # cards
    "surface2": "#F4F3F0",   # subtle fills inside cards
    "well": "#EBE9E4",       # hover on paper / inset wells
    "border": "#E6E3DD",
    "border2": "#D7D3CB",    # input outlines
    # text
    "ink": "#1C1B19",
    "ink_hover": "#36332F",
    "body": "#2B2926",
    "text2": "#5B5750",
    "text3": "#8C877E",
    "faint": "#B1ACA3",
    # recording (vermilion)
    "red": "#CF3B28",
    "red_hover": "#B8321F",
    "red_press": "#9E2A19",
    "red_soft": "#FBEBE7",
    "red_line": "#F2CEC6",
    "red_text": "#A52F1F",
    # processing (indigo)
    "blue": "#3F5FC8",
    "blue_soft": "#EEF1FA",
    "blue_line": "#D7DEF3",
    "blue_text": "#2F4A9E",
    # states
    "green": "#22774C",
    "green_dot": "#2EA36B",
    "green_soft": "#E4F2E9",
    "amber": "#94570A",
    "amber_dot": "#E09A2D",
    "amber_soft": "#FAF0DC",
    "callout": "#FBF6E9",
    "callout_line": "#EEE1BD",
    "select": "#DCE2F5",
}

FONT_FAMILY = "Microsoft YaHei UI"
MONO_FAMILY = "Cascadia Mono"

# Speaker colors for transcript names/avatars: (text, tint). All ≥4.5:1 on white.
SPEAKER_COLORS: list[tuple[str, str]] = [
    ("#3B5CC4", "#E7ECF9"),  # indigo
    ("#23785D", "#E1F1EA"),  # jade
    ("#A2650E", "#F7EBD7"),  # amber
    ("#8546B8", "#EFE6F6"),  # plum
    ("#0E6F8A", "#DDEEF3"),  # teal
    ("#B7385F", "#F8E4EA"),  # raspberry
    ("#5B7319", "#EAF0DA"),  # olive
]
SELF_COLOR: tuple[str, str] = ("#1C1B19", "#E9E7E2")


# ---------------------------------------------------------------------------
# Style sheet (tokens are written as @name and substituted at build time)
# ---------------------------------------------------------------------------

_QSS = r"""
QMainWindow, QDialog { background: @paper; }
QWidget#MainArea { background: @paper; }
QLabel { background: transparent; }
QToolTip { background: @ink; color: #FFFFFF; border: none; padding: 5px 8px; font-size: 12px; }

/* ---------- typography ---------- */
QLabel#AppTitle { font-size: 15px; font-weight: 700; color: @ink; }
QLabel#AppSub { font-size: 11px; color: @text3; }
QLabel#SectionCaption { font-size: 11px; font-weight: 700; color: @text3; padding: 0 8px 4px 8px; }
QLabel#SectionTitle { font-size: 14px; font-weight: 700; color: @ink; }
QLabel#CountLabel, QLabel#MutedLabel, QLabel#MetaLabel { font-size: 12px; color: @text3; }
QLabel#StatusRowText { color: @text2; }
QLabel#TimerLabel {
    font-family: "Cascadia Mono", "Consolas", monospace; font-size: 19px; font-weight: 600;
    color: @red; padding: 0 2px;
}
QLabel#TimerLabel[paused="true"] { color: @amber; }
QLabel#BadgeOk, QLabel#BadgeWarn {
    border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600;
}
QLabel#BadgeOk { background: @green_soft; color: @green; }
QLabel#BadgeWarn { background: @amber_soft; color: @amber; }

/* ---------- frames ---------- */
QFrame#Sidebar { background: @sidebar; border: none; border-right: 1px solid @border; }
QFrame#Card { background: @surface; border: 1px solid @border; border-radius: 12px; }
QFrame#Divider { background: @border; border: none; min-height: 1px; max-height: 1px; }
QFrame#EngineBox { background: transparent; border: none; border-top: 1px solid @border; }
QFrame#StatusStrip { background: @well; border: 1px solid transparent; border-radius: 9px; }
QFrame#StatusStrip[state="recording"] { background: @red_soft; border-color: @red_line; }
QFrame#StatusStrip[state="paused"] { background: @amber_soft; border-color: #F0DDB5; }
QFrame#StatusStrip[state="busy"] { background: @blue_soft; border-color: @blue_line; }
QFrame#StatusStrip QLabel#StatusText { color: @text2; }
QFrame#StatusStrip[state="recording"] QLabel#StatusText { color: @red_text; }
QFrame#StatusStrip[state="paused"] QLabel#StatusText { color: @amber; }
QFrame#StatusStrip[state="busy"] QLabel#StatusText { color: @blue_text; }
QFrame#Composer { background: @surface; border: 1px solid @border2; border-radius: 10px; }
QFrame#Composer[focus="true"] { border-color: @ink; }
QFrame#Composer QLineEdit { background: transparent; border: none; padding: 6px 2px; }

/* ---------- buttons ---------- */
QPushButton {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 8px;
    padding: 6px 12px; min-height: 18px;
}
QPushButton:hover { background: @surface2; border-color: #C6C1B8; }
QPushButton:pressed { background: @well; }
QPushButton:checked { background: @well; border-color: #C6C1B8; }
QPushButton:disabled { background: @paper; color: @faint; border-color: @border; }
QPushButton::menu-indicator {
    image: url("@img_chevron_down"); subcontrol-origin: padding; subcontrol-position: center right;
    width: 12px; height: 12px; right: 2px;
}
QPushButton[hasMenu="true"] { padding-right: 24px; }

QPushButton#PrimaryBtn {
    background: @ink; color: #FFFFFF; border: 1px solid @ink; font-weight: 600; padding: 6px 14px;
}
QPushButton#PrimaryBtn:hover { background: @ink_hover; border-color: @ink_hover; }
QPushButton#PrimaryBtn:pressed { background: #000000; border-color: #000000; }
QPushButton#PrimaryBtn:disabled { background: #CBC7BF; border-color: #CBC7BF; color: #F7F6F3; }

QPushButton#RecordBtn, QPushButton#StopBtn {
    color: #FFFFFF; border: none; border-radius: 10px; font-size: 14px; font-weight: 700;
    padding: 8px 18px 8px 14px; min-height: 22px;
}
QPushButton#RecordBtn { background: @red; min-width: 104px; }
QPushButton#RecordBtn:hover { background: @red_hover; }
QPushButton#RecordBtn:pressed { background: @red_press; }
QPushButton#RecordBtn:disabled { background: #E6B3AA; color: #FFFFFF; }
QPushButton#StopBtn { background: @ink; min-width: 136px; }
QPushButton#StopBtn:hover { background: @ink_hover; }
QPushButton#StopBtn:pressed { background: #000000; }

QPushButton#GhostBtn {
    background: transparent; border: 1px solid transparent; color: @text2; padding: 5px 9px;
}
QPushButton#GhostBtn:hover { background: @well; color: @ink; }
QPushButton#GhostBtn:pressed { background: #E2DFD9; }
QPushButton#GhostBtn:checked { background: @well; color: @ink; }
QPushButton#GhostBtn:disabled { background: transparent; color: @faint; }
QPushButton#IconBtn {
    background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 5px; min-height: 0;
}
QPushButton#IconBtn:hover { background: @well; }
QPushButton#IconBtn:pressed { background: #E2DFD9; }

QPushButton#DangerBtn { background: @surface; color: @red_text; border: 1px solid @red_line; }
QPushButton#DangerBtn:hover { background: @red_soft; border-color: #E9B5AA; }
QPushButton#StripBtn {
    background: transparent; color: @blue_text; border: 1px solid @blue_line; border-radius: 7px;
    padding: 3px 10px; min-height: 0; font-size: 12px;
}
QPushButton#StripBtn:hover { background: #FFFFFF; }

QPushButton#ChipBtn {
    background: @surface; color: @text2; border: 1px solid @border; border-radius: 13px;
    padding: 4px 11px; min-height: 0; font-size: 12px;
}
QPushButton#ChipBtn:hover { background: @surface2; color: @ink; border-color: @border2; }
QPushButton#ChipBtn:disabled { color: @faint; }

QPushButton#SendBtn {
    background: @ink; border: none; border-radius: 8px; padding: 0; min-width: 32px; max-width: 32px;
    min-height: 30px; max-height: 30px;
}
QPushButton#SendBtn:hover { background: @ink_hover; }
QPushButton#SendBtn:disabled { background: #CBC7BF; }

QPushButton#StatusRow {
    background: transparent; border: none; border-radius: 8px; padding: 0; text-align: left;
    min-height: 34px; max-height: 34px;
}
QPushButton#StatusRow:hover { background: @well; }
QPushButton#StatusRow:pressed { background: #E2DFD9; }

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 8px;
    padding: 6px 10px; selection-background-color: @select; selection-color: @ink;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #C2BDB3; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: @ink; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: @paper; color: @faint; border-color: @border;
}
QLineEdit#TitleEdit {
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    font-size: 21px; font-weight: 700; color: @ink; padding: 2px 6px; margin-left: -7px;
}
QLineEdit#TitleEdit:hover { background: @well; }
QLineEdit#TitleEdit:focus { background: @surface; border-color: @border2; }
QLineEdit#SearchEdit { background: @surface; border-color: @border; padding: 6px 8px; }
QLineEdit#SearchEdit:focus { border-color: @ink; }

QComboBox { padding-right: 30px; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: center right; width: 28px; border: none;
}
QComboBox::down-arrow { image: url("@img_chevron_down"); width: 14px; height: 14px; }
QComboBox::down-arrow:disabled { image: url("@img_chevron_down_off"); }
QComboBox QLineEdit { background: transparent; border: none; padding: 0; }
QComboBox QAbstractItemView {
    background: @surface; color: @ink; border: 1px solid @border2; padding: 4px; outline: 0;
    selection-background-color: @surface2; selection-color: @ink;
}
QComboBox QAbstractItemView::item { min-height: 30px; padding: 0 8px; border-radius: 6px; }
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {
    background: @surface2; color: @ink;
}

QSpinBox, QDoubleSpinBox { padding-right: 26px; }
QAbstractSpinBox QLineEdit { background: transparent; border: none; padding: 0; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; width: 22px; border: none; border-left: 1px solid @border; background: transparent;
}
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 8px; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 8px; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: @surface2; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("@img_chevron_up"); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("@img_chevron_down"); width: 10px; height: 10px; }
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled { image: url("@img_chevron_up_off"); }
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled { image: url("@img_chevron_down_off"); }

QPlainTextEdit, QTextEdit, QTextBrowser {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 8px; padding: 4px;
    selection-background-color: @select; selection-color: @ink;
}
QPlainTextEdit:focus, QTextEdit:focus { border-color: @ink; }
QTextBrowser#DocView, QTextBrowser#ChatView, QPlainTextEdit#DocEditor {
    background: transparent; border: none; border-radius: 0; padding: 0; color: @body;
}
QTextBrowser#DocView { font-size: 14px; }
QTextBrowser#ChatView { font-size: 13px; }
QPlainTextEdit#DocEditor { font-size: 13px; }

QCheckBox, QRadioButton { spacing: 8px; color: @ink; background: transparent; }
QCheckBox:disabled, QRadioButton:disabled { color: @faint; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #B9B4AA; border-radius: 5px; background: @surface;
}
QCheckBox::indicator:hover { border-color: @ink; }
QCheckBox::indicator:checked { background: @ink; border-color: @ink; image: url("@img_check"); }
QCheckBox::indicator:disabled { background: @paper; border-color: @border; }
QCheckBox::indicator:checked:disabled { background: #CBC7BF; border-color: #CBC7BF; }
QRadioButton::indicator {
    width: 16px; height: 16px; border: 1px solid #B9B4AA; border-radius: 9px; background: @surface;
}
QRadioButton::indicator:hover { border-color: @ink; }
QRadioButton::indicator:checked { width: 10px; height: 10px; border: 4px solid @ink; border-radius: 9px; }

QGroupBox {
    background: @surface; border: 1px solid @border; border-radius: 12px;
    margin-top: 26px; padding: 10px 6px 6px 6px; font-weight: 700; color: @text2;
}
QGroupBox QWidget { font-weight: 400; }
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left; left: 4px; padding: 0 0 6px 0; color: @text2;
}

/* ---------- lists, tabs, menus ---------- */
QListWidget {
    background: @surface; border: 1px solid @border; border-radius: 10px; padding: 4px; outline: 0;
}
QListWidget::item { padding: 8px 10px; border-radius: 7px; color: @ink; }
QListWidget::item:hover { background: @surface2; }
QListWidget::item:selected { background: @well; color: @ink; }
QListWidget#HistoryList { background: transparent; border: none; padding: 0; }

QTabWidget::pane { border: none; border-top: 1px solid @border; top: -1px; background: transparent; }
QTabWidget::tab-bar { left: 14px; }
QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent; color: @text3; border: none; border-bottom: 2px solid transparent;
    padding: 11px 1px 9px 1px; margin-right: 22px; font-size: 13px; font-weight: 700;
}
QTabBar::tab:hover { color: @text2; }
QTabBar::tab:selected { color: @ink; border-bottom: 2px solid @ink; }

QMenu { background: @surface; border: 1px solid @border2; padding: 5px; }
QMenu::item { padding: 7px 28px 7px 10px; border-radius: 6px; color: @ink; background: transparent; }
QMenu::item:selected { background: @surface2; }
QMenu::item:disabled { color: @faint; }
QMenu::icon { padding-left: 6px; }
QMenu::separator { height: 1px; background: @border; margin: 5px 6px; }

/* ---------- progress, splitter, scrollbars ---------- */
QProgressBar {
    background: #E4E1DA; border: none; border-radius: 3px; min-height: 6px; max-height: 6px;
    text-align: center; color: transparent;
}
QProgressBar::chunk { background: @blue; border-radius: 3px; }
QFrame#StatusStrip QProgressBar { background: @blue_line; }

QSplitter::handle { background: transparent; }

QScrollBar:vertical { background: transparent; width: 10px; margin: 2px 1px 2px 0; }
QScrollBar::handle:vertical { background: #D6D2CA; border-radius: 3px; min-height: 32px; margin: 0 2px; }
QScrollBar::handle:vertical:hover { background: #B6B0A6; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0 2px 1px 2px; }
QScrollBar::handle:horizontal { background: #D6D2CA; border-radius: 3px; min-width: 32px; margin: 2px 0; }
QScrollBar::handle:horizontal:hover { background: #B6B0A6; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; background: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""


def _asset_dir() -> Path:
    return Path(tempfile.gettempdir()) / "lmm_ui_assets_v1"


def build_stylesheet() -> str:
    assets = icons.write_qss_assets(_asset_dir(), C)
    tokens: dict[str, str] = dict(C)
    tokens.update({f"img_{k}": v for k, v in assets.items()})
    return re.sub(r"@([a-z0-9_]+)", lambda m: tokens.get(m.group(1), m.group(0)), _QSS)


def _light_palette() -> QPalette:
    pal = QPalette()
    ink, paper, surface = QColor(C["ink"]), QColor(C["paper"]), QColor(C["surface"])
    roles = {
        QPalette.ColorRole.Window: paper,
        QPalette.ColorRole.WindowText: ink,
        QPalette.ColorRole.Base: surface,
        QPalette.ColorRole.AlternateBase: QColor(C["surface2"]),
        QPalette.ColorRole.Text: ink,
        QPalette.ColorRole.Button: surface,
        QPalette.ColorRole.ButtonText: ink,
        QPalette.ColorRole.BrightText: QColor("#FFFFFF"),
        QPalette.ColorRole.Highlight: QColor(C["select"]),
        QPalette.ColorRole.HighlightedText: ink,
        QPalette.ColorRole.ToolTipBase: ink,
        QPalette.ColorRole.ToolTipText: QColor("#FFFFFF"),
        QPalette.ColorRole.PlaceholderText: QColor(C["faint"]),
        QPalette.ColorRole.Link: QColor(C["blue"]),
        QPalette.ColorRole.LinkVisited: QColor(C["blue_text"]),
        QPalette.ColorRole.Light: surface,
        QPalette.ColorRole.Midlight: QColor(C["surface2"]),
        QPalette.ColorRole.Mid: QColor(C["border2"]),
        QPalette.ColorRole.Dark: QColor(C["text3"]),
        QPalette.ColorRole.Shadow: QColor("#9A958C"),
    }
    for role, color in roles.items():
        pal.setColor(role, color)
    if hasattr(QPalette.ColorRole, "Accent"):
        pal.setColor(QPalette.ColorRole.Accent, ink)
    faint = QColor(C["faint"])
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, faint)
    return pal


def apply_theme(app: QApplication) -> None:
    """Force a consistent light theme regardless of the Windows light/dark setting."""
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Light)  # Qt ≥ 6.8: also light title bars
    except Exception:
        pass
    app.setStyle("Fusion")
    app.setPalette(_light_palette())
    font = QFont(FONT_FAMILY)
    font.setPixelSize(13)
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(font)
    app.setStyleSheet(build_stylesheet())


def polish_combos(root: QWidget) -> None:
    """QComboBox popups only honour ::item style rules with a QStyledItemDelegate."""
    for combo in root.findChildren(QComboBox):
        if not combo.property("_lmmPolished"):
            combo.setItemDelegate(QStyledItemDelegate(combo))
            combo.setProperty("_lmmPolished", True)


def repolish(widget: QWidget, recursive: bool = False) -> None:
    """Re-evaluate style sheet rules after a dynamic property / objectName change."""
    targets = [widget] + (widget.findChildren(QWidget) if recursive else [])
    for w in targets:
        st = w.style()
        st.unpolish(w)
        st.polish(w)
        w.update()


# Kept for backwards compatibility (run.py used to import it directly).
APP_STYLESHEET = build_stylesheet()


# ---------------------------------------------------------------------------
# App / tray icon
# ---------------------------------------------------------------------------


def paint_app_icon(p: QPainter, size: float, recording: bool = False) -> None:
    """Ink tile with a white microphone; vermilion tile + white dot while recording."""
    k = size / 64.0
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    tile = QRectF(3 * k, 3 * k, 58 * k, 58 * k)
    p.setPen(Qt.PenStyle.NoPen)
    if recording:
        p.setBrush(QColor(C["red"]))
    else:
        grad = QLinearGradient(tile.topLeft(), tile.bottomLeft())
        grad.setColorAt(0.0, QColor("#3A3631"))
        grad.setColorAt(1.0, QColor("#1E1C19"))
        p.setBrush(grad)
    p.drawRoundedRect(tile, 15 * k, 15 * k)
    if not recording:  # faint rim so the tile still reads on a dark taskbar
        rim = max(1.0, 1.4 * k)
        p.setPen(QPen(QColor(255, 255, 255, 46), rim))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(tile.adjusted(rim / 2, rim / 2, -rim / 2, -rim / 2), 15 * k, 15 * k)
        p.setPen(Qt.PenStyle.NoPen)

    white = QColor("#FFFFFF")
    p.setBrush(white)
    p.drawRoundedRect(QRectF(25 * k, 12 * k, 14 * k, 25 * k), 7 * k, 7 * k)

    pen = QPen(white, 3.8 * k, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(18 * k, 20 * k, 28 * k, 25 * k), 180 * 16, 180 * 16)
    p.drawLine(QPointF(32 * k, 45.5 * k), QPointF(32 * k, 51.5 * k))
    p.drawLine(QPointF(25 * k, 51.5 * k), QPointF(39 * k, 51.5 * k))

    if recording:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(white)
        p.drawEllipse(QRectF(45 * k, 8.5 * k, 10.5 * k, 10.5 * k))


def create_app_icon(recording: bool = False) -> QIcon:
    """Crisp vector-painted icon for the window and the system tray (several sizes)."""
    ic = QIcon()
    for s in (16, 20, 24, 32, 40, 48, 64, 128):
        pm = QPixmap(s, s)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        paint_app_icon(p, s, recording)
        p.end()
        ic.addPixmap(pm)
    return ic
