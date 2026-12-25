"""Visual theme, shared with the study app 回甘: black, white and grey only.

Three rules. Color comes from voices (``app.ui.art``), never from the interface; red is reserved for recording
and errors. Areas are told apart by space and hairlines, not by tinted panels. One filled button per screen.

Fills and lines are translucent (#AARRGGBB), so the same control sits equally well on the page, on the floating
sidebar and on top of a picture. Text and icon colors stay opaque.
"""

from __future__ import annotations

import ctypes
import re
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPainterPath, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QComboBox, QGroupBox, QMenu, QPushButton, QStyledItemDelegate, QWidget

from app.ui import art, icons

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

C: dict[str, str] = {
    # surfaces
    "chrome": "#FFFFFF",      # window, dialogs
    "surface": "#FFFFFF",     # whatever needs an opaque page color
    "pane": "#FFFFFF",
    "surface2": "#F5F5F7",    # quiet opaque fill
    "float": "#FCFCFD",       # menus and pop-ups
    "glass": "#B8FAFAFC",     # the sidebar and the recording bar
    "edge": "#17000000",      # their outline
    "well": "#0E000000",      # fields, plain buttons
    "press": "#1A000000",     # hover, the chosen item
    "track": "#0E000000",     # segmented switch
    "thumb": "#1A000000",
    "border": "#17000000",
    "border2": "#2E000000",
    "line_hover": "#52000000",
    "scroll": "#26000000",
    "scroll_hover": "#4D000000",
    # text
    "ink": "#1D1D1F",
    "body": "#2A2A2D",
    "text2": "#63636A",
    "text3": "#77777E",
    "faint": "#A6A6AD",
    # the one filled button, and whatever is switched on
    "brand": "#1D1D1F",
    "onact": "#FFFFFF",
    "brand_hover": "#3A3A3E",
    "brand_press": "#55555B",
    "brand_soft": "#0E000000",
    "brand_line": "#2E000000",
    "brand_text": "#1D1D1F",
    "brand_off": "#C6C6CB",
    # recording and errors
    "red": "#E5372C",
    "red_hover": "#CC2C22",
    "red_press": "#B0241B",
    "red_soft": "#14E5372C",
    "red_line": "#40E5372C",
    "red_text": "#C4302B",
    # needs attention
    "amber": "#B8470F",
    "amber_dot": "#EB7A35",
    "amber_soft": "#0E000000",
    "amber_line": "#17000000",
    "select": "#C6D4F5",
    "toast": "#1D1D1F",
}

# The same pair of faces as 回甘. Machines without Noto Sans SC fall back to Microsoft YaHei UI.
FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI", "Noto Sans SC", "Microsoft YaHei UI"]
DISPLAY_FAMILIES = ["Segoe UI Variable Display", "Segoe UI", "Noto Sans SC", "Microsoft YaHei UI"]
FONT_FAMILY = ", ".join(FONT_FAMILIES)  # QFont() takes a comma-separated list
MONO_FAMILY = "Cascadia Mono"


EMPHASIS = 560  # headings and buttons: a touch heavier than the text, never black
_WGHT = QFont.Tag("wght")


def font(px: int, weight: int = 400, display: bool = False) -> QFont:
    """A font at an exact weight. Both faces are variable; without the axis Qt only knows regular and bold."""
    f = QFont()
    f.setFamilies(DISPLAY_FAMILIES if display else FONT_FAMILIES)
    f.setPixelSize(px)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    if weight != 400:
        f.setWeight(QFont.Weight.DemiBold)  # what a static fallback face goes by
        f.setVariableAxis(_WGHT, weight)
    return f


def _hex(rgb) -> str:
    return "#%02X%02X%02X" % tuple(int(round(v)) for v in rgb)


def _mix(rgb, base, k: float) -> str:
    return _hex(a * k + b * (1 - k) for a, b in zip(rgb, base))


# (text, disc) per speaker. The hues are those of the meeting's picture, so a name and its light match.
SPEAKER_COLORS: list[tuple[str, str]] = [(_hex(w), _mix(w, (255, 255, 255), .13)) for _, w in art.HUES]
SELF_COLOR: tuple[str, str] = SPEAKER_COLORS[0]


def is_dark() -> bool:
    return QColor(C["surface"]).lightness() < 100


def speaker_tint(pair: tuple[str, str]) -> tuple[str, str]:
    """(text, disc) of a speaker in the current theme; pale discs would glare on a dark page."""
    if not is_dark():
        return pair
    for known, (on_black, _) in zip(SPEAKER_COLORS, art.HUES):
        if known[0] == pair[0]:
            return _hex(on_black), _mix(on_black, QColor(C["surface"]).getRgb()[:3], .24)
    return pair


# ---------------------------------------------------------------------------
# Style sheet (tokens are written as @name and substituted at build time)
#
# Qt drops a corner radius that is larger than half the box, so pills state their height.
# ---------------------------------------------------------------------------

_QSS = r"""
QMainWindow, QDialog { background: @chrome; }
QLabel { background: transparent; }
QToolTip { background: @toast; color: #FFFFFF; border: none; padding: 6px 10px; font-size: 12px; }

/* ---------- layout ---------- */
QWidget#TranscriptPane, QFrame#Sheet, QWidget#Page, QWidget#PageScroll, QScrollArea#PageScroll {
    background: transparent; border: none;
}
QFrame#Divider { background: @border; border: none; min-height: 1px; max-height: 1px; }
QFrame#VDivider { background: @border; border: none; min-width: 1px; max-width: 1px; }
QFrame#Card { background: transparent; border: 1px solid @border; border-radius: 16px; }
QPushButton#Seg {
    background: transparent; border: none; color: @text2; padding: 0 15px; font-size: 13px; font-weight: 400;
    min-height: 30px; max-height: 30px; border-radius: 15px;
}
QPushButton#Seg[tight="true"] { padding: 0 8px; }
QPushButton#Seg:hover { color: @ink; }
QPushButton#Seg:checked { color: @ink; }
QPushButton#Seg:focus { color: @ink; }
QPushButton#ResearchProfile { background: transparent; color: @text2; font-weight: 400; padding: 0 12px; }
QPushButton#ResearchProfile:hover { background: @well; color: @ink; }
QPushButton#ResearchProfile:disabled { color: @faint; background: transparent; }
QDialogButtonBox { button-layout: 3; }  /* the way out on the left, the main button last */
QLabel#ResearchTitle { color: @ink; font-size: 17px; font-weight: 600; }
QLabel#ResearchNote { color: @text2; font-size: 13px; }
QLabel#ResearchHead { color: @ink; font-size: 15px; font-weight: 600; }
QFrame#Banner { background: @well; border: none; border-radius: 16px; }
QFrame#Banner QLabel { color: @text2; }
QFrame#Notice { background: @well; border: none; border-radius: 16px; }
QFrame#Notice QLabel { color: @ink; }
QFrame#Composer { background: @well; border: 1px solid transparent; border-radius: 22px; }
QFrame#Composer[focus="true"] { border-color: @text3; }
QFrame#Composer QLineEdit { background: transparent; border: none; padding: 0 2px; min-height: 32px; border-radius: 0; }

/* ---------- typography ---------- */
QLabel#Kicker { font-size: 15px; color: @text2; }
QLabel#Hero { font-family: @display; font-size: 44px; font-weight: 600; color: @ink; }
QLabel#HeroSub { font-size: 17px; color: @text2; }
QLabel#Fine { font-size: 12px; color: @text3; }
QLabel#StatNumber { font-family: @display; font-size: 21px; font-weight: 600; color: @ink; }
QLabel#StatText { font-size: 13px; color: @text2; }
QLabel#ColumnTitle { font-family: @display; font-size: 17px; font-weight: 600; color: @ink; }
QLabel#AppTitle { font-size: 14px; font-weight: 600; color: @ink; }
QLabel#AppSub { font-size: 12px; color: @text3; }
QLabel#DialogTitle { font-family: @display; font-size: 20px; font-weight: 600; color: @ink; }
QLabel#DialogBody { font-size: 14px; color: @text2; }
QLabel#SectionTitle { font-size: 15px; font-weight: 600; color: @ink; }
QLabel#SettingName { font-size: 14px; color: @ink; }
QLabel#CountLabel, QLabel#MutedLabel, QLabel#MetaLabel { font-size: 13px; color: @text3; }
QLabel#Timer { font-family: @display; font-size: 24px; font-weight: 600; color: @ink; }
QLabel#Timer[paused="true"] { color: @text3; }
QLabel#LivePill { color: @text2; font-size: 13px; }
QLabel#BadgeOk, QLabel#BadgeWarn { border-radius: 10px; padding: 2px 10px; font-size: 12px; background: @well; }
QLabel#BadgeOk { color: @text2; }
QLabel#BadgeWarn { color: @amber; }

/* ---------- buttons ---------- */
QPushButton {
    background: @well; color: @ink; border: 1px solid transparent; border-radius: 17px;
    padding: 0 16px; min-height: 32px; max-height: 32px; font-weight: 600;
}
QPushButton:hover { background: @press; }
QPushButton:pressed { background: @border2; }
QPushButton:focus { border-color: @border2; }
QPushButton:disabled { background: @well; color: @faint; }
QPushButton::menu-indicator {
    image: url("@img_chevron_down"); subcontrol-origin: padding; subcontrol-position: center right;
    width: 12px; height: 12px; right: 12px;
}
QPushButton[hasMenu="true"] { padding-right: 32px; }

QPushButton#PrimaryBtn { background: @brand; color: @onact; }
QPushButton#PrimaryBtn:hover { background: @brand_hover; }
QPushButton#PrimaryBtn:pressed { background: @brand_press; }
QPushButton#PrimaryBtn:disabled { background: @brand_off; color: @onact; }
QPushButton#PrimaryBtn::menu-indicator { image: url("@img_chevron_down_onact"); }

QPushButton#BigBtn, QPushButton#RecordBtn, QPushButton#StopBtn, QPushButton#PauseBtn, QPushButton#BigGhost {
    font-size: 15px; min-height: 42px; max-height: 42px; border-radius: 22px; padding: 0 22px;
}
QPushButton#RecordBtn, QPushButton#StopBtn { background: @brand; color: @onact; padding: 0 24px 0 18px; }
QPushButton#RecordBtn:hover, QPushButton#StopBtn:hover { background: @brand_hover; }
QPushButton#RecordBtn:pressed, QPushButton#StopBtn:pressed { background: @brand_press; }
QPushButton#RecordBtn:disabled { background: @brand_off; }
QPushButton#PauseBtn { padding: 0 20px 0 16px; }
QPushButton#BigGhost { background: transparent; color: @text2; font-weight: 400; padding: 0 14px; }
QPushButton#BigGhost:hover { background: @well; color: @ink; }

QPushButton#GhostBtn { background: transparent; color: @text2; font-weight: 400; padding: 0 12px; }
QPushButton#GhostBtn:hover, QPushButton#GhostBtn:checked { background: @well; color: @ink; }
QPushButton#GhostBtn:pressed { background: @press; }
QPushButton#GhostBtn[compact="true"] { padding: 0 8px; }
QPushButton#GhostBtn:disabled { background: transparent; color: @faint; }
QPushButton#LinkBtn {
    background: transparent; border: none; color: @ink; padding: 2px 4px; min-height: 0; border-radius: 0;
}
QPushButton#LinkBtn:hover { text-decoration: underline; }
QPushButton#DangerBtn { color: @red_text; }
QPushButton#DangerBtn:hover { background: @red_soft; }
QPushButton#DangerPrimaryBtn { background: @red; color: #FFFFFF; }
QPushButton#DangerPrimaryBtn:hover { background: @red_hover; }
QPushButton#DangerPrimaryBtn:pressed { background: @red_press; }
QPushButton#StripBtn, QPushButton#ChipBtn {
    background: @well; color: @text2; border: none; border-radius: 15px; padding: 0 14px;
    min-height: 30px; max-height: 30px; font-size: 13px; font-weight: 400;
}
QPushButton#StripBtn:hover, QPushButton#ChipBtn:hover { background: @press; color: @ink; }
QPushButton#ChipBtn:disabled { color: @faint; }
QPushButton#SendBtn {
    background: @brand; border: none; border-radius: 16px; padding: 0;
    min-width: 32px; max-width: 32px; min-height: 32px; max-height: 32px;
}
QPushButton#SendBtn:hover { background: @brand_hover; }
QPushButton#SendBtn:disabled { background: @brand_off; }

QPushButton#NavRow {
    background: transparent; border: none; border-radius: 11px; padding: 0; text-align: left;
    min-height: 36px; max-height: 36px;
}
QPushButton#NavRow:hover { background: @well; }
QPushButton#NavRow:pressed, QPushButton#NavRow[current="true"] { background: @press; }
QLabel#NavText { color: @ink; font-size: 14px; }
QLabel#NavOk, QLabel#NavWarn { font-size: 13px; }
QLabel#NavOk { color: @text2; }
QLabel#NavWarn { color: @amber; }

QPushButton#SettingsTab {
    background: transparent; border: none; border-radius: 11px; color: @ink; text-align: left; font-weight: 400;
    padding: 0 12px; min-height: 36px; max-height: 36px;
}
QPushButton#SettingsTab:hover { background: @well; }
QPushButton#SettingsTab:checked { background: @press; }

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: @well; color: @ink; border: 1px solid transparent; border-radius: 11px;
    padding: 0 12px; min-height: 34px; selection-background-color: @select; selection-color: @ink;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: @border2; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: @text3; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: @faint; border-color: transparent; }
QLineEdit#TitleEdit {
    background: transparent; border: 1px solid transparent; border-radius: 11px; font-family: @display;
    font-size: 24px; font-weight: 600; padding: 0 8px; margin-left: -9px; min-height: 36px;
}
QLineEdit#TitleEdit:hover { background: @well; }
QLineEdit#TitleEdit:focus { background: @well; }
QLineEdit#StartTitle { border-radius: 22px; min-height: 42px; max-height: 42px; font-size: 15px; padding: 0 20px; }
QLineEdit#SearchEdit { border-radius: 17px; min-height: 32px; max-height: 32px; padding: 0 6px; }

QComboBox { padding-right: 32px; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: center right; width: 32px; border: none;
}
QComboBox::down-arrow { image: url("@img_chevron_down"); width: 14px; height: 14px; }
QComboBox::down-arrow:disabled { image: url("@img_chevron_down_off"); }
QComboBox QLineEdit { background: transparent; border: none; padding: 0; min-height: 0; border-radius: 0; }
QComboBoxPrivateContainer { background: transparent; border: none; }
QComboBox QAbstractItemView {
    background: @float; color: @ink; border: 1px solid @border2; border-radius: 12px; padding: 5px; outline: 0;
    selection-background-color: @press; selection-color: @ink;
}
QComboBox QAbstractItemView::item { min-height: 32px; padding: 0 10px; border-radius: 8px; }
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {
    background: @press; color: @ink;
}
QComboBox#Tall { border-radius: 22px; min-height: 42px; max-height: 42px; font-size: 15px; padding-left: 20px; }

QSpinBox, QDoubleSpinBox { padding-right: 28px; }
QAbstractSpinBox QLineEdit { background: transparent; border: none; padding: 0; min-height: 0; border-radius: 0; }
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; width: 26px; border: none; background: transparent;
}
QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-position: top right; border-top-right-radius: 11px; }
QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-position: bottom right; border-bottom-right-radius: 11px; }
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: @well; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("@img_chevron_up"); width: 10px; height: 10px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("@img_chevron_down"); width: 10px; height: 10px; }
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled { image: url("@img_chevron_up_off"); }
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled { image: url("@img_chevron_down_off"); }

QPlainTextEdit, QTextEdit, QTextBrowser {
    background: @well; color: @ink; border: 1px solid transparent; border-radius: 14px; padding: 6px;
    selection-background-color: @select; selection-color: @ink;
}
QPlainTextEdit:focus, QTextEdit:focus { border-color: @text3; }
QTextBrowser#DocView, QTextBrowser#ChatView, QPlainTextEdit#DocEditor {
    background: transparent; border: none; border-radius: 0; padding: 0; color: @body; font-size: 14px;
}

QCheckBox, QRadioButton { spacing: 9px; color: @ink; background: transparent; }
QCheckBox:disabled, QRadioButton:disabled { color: @faint; }
QCheckBox::indicator, QListView::indicator {
    width: 16px; height: 16px; border: 1px solid @line_hover; border-radius: 6px; background: transparent;
}
QCheckBox::indicator:hover, QListView::indicator:hover { border-color: @ink; }
QCheckBox::indicator:checked, QListView::indicator:checked {
    background: @brand; border-color: @brand; image: url("@img_check");
}
QCheckBox::indicator:disabled { border-color: @border; }
QCheckBox::indicator:checked:disabled { background: @brand_off; border-color: @brand_off; }
QRadioButton::indicator { width: 16px; height: 16px; border: 1px solid @line_hover; border-radius: 9px; background: transparent; }
QRadioButton::indicator:hover { border-color: @ink; }
QRadioButton::indicator:checked { width: 8px; height: 8px; border: 5px solid @brand; border-radius: 9px; }

QGroupBox {
    background: transparent; border: 1px solid @border; border-radius: 16px;
    margin-top: 28px; padding: 12px 8px 8px 8px; font-weight: 600; color: @ink;
}
QGroupBox QWidget { font-weight: 400; }
QGroupBox QPushButton { font-weight: 600; }
QGroupBox QPushButton#GhostBtn { font-weight: 400; }
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left; left: 4px; padding: 0 0 8px 0; color: @ink;
}

/* ---------- lists, tabs, menus ---------- */
QListWidget { background: transparent; border: 1px solid @border; border-radius: 16px; padding: 6px; outline: 0; }
QListWidget::item { padding: 9px 10px; border-radius: 10px; color: @ink; }
QListWidget::item:hover { background: @well; }
QListWidget::item:selected { background: @press; color: @ink; }
QListWidget#HistoryList, QListWidget#PlainList { background: transparent; border: none; border-radius: 0; padding: 0; }
QListWidget#HistoryList::item, QListWidget#PlainList::item { background: transparent; }

QTabWidget::pane { border: none; border-top: 1px solid @border; top: -1px; background: transparent; }
QTabWidget::tab-bar { left: 18px; }
QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent; color: @text2; border: none; border-bottom: 2px solid transparent;
    padding: 13px 1px 11px 1px; margin-right: 18px; font-size: 14px;
}
QTabBar::tab:hover { color: @ink; }
QTabBar::tab:selected { color: @ink; border-bottom: 2px solid @ink; }

QMenu { background: @float; border: 1px solid @border2; border-radius: 14px; padding: 6px; }
QMenu::item { padding: 8px 28px 8px 10px; border-radius: 9px; color: @ink; background: transparent; }
QMenu::item:selected { background: @press; color: @ink; }
QMenu::item:disabled { color: @faint; }
QMenu::icon { padding-left: 8px; }
QMenu::separator { height: 1px; background: @border; margin: 6px 8px; }

/* ---------- progress, splitter, scrollbars ---------- */
QProgressBar {
    background: @press; border: none; border-radius: 2px; min-height: 4px; max-height: 4px;
    text-align: center; color: transparent;
}
QProgressBar::chunk { background: @brand; border-radius: 2px; }

QSplitter::handle { background: @border; }
QSplitter::handle:hover { background: @line_hover; }

QScrollBar:vertical { background: transparent; width: 10px; margin: 4px 1px 4px 0; }
QScrollBar::handle:vertical { background: @scroll; border-radius: 3px; min-height: 36px; margin: 0 2px; }
QScrollBar::handle:vertical:hover { background: @scroll_hover; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0 4px 1px 4px; }
QScrollBar::handle:horizontal { background: @scroll; border-radius: 3px; min-width: 36px; margin: 2px 0; }
QScrollBar::handle:horizontal:hover { background: @scroll_hover; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; background: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""


def _asset_dir() -> Path:
    return Path(tempfile.gettempdir()) / "lmm_ui_assets_v3"


def build_stylesheet() -> str:
    assets = icons.write_qss_assets(_asset_dir(), C)
    tokens: dict[str, str] = dict(C)
    tokens.update({f"img_{k}": v for k, v in assets.items()})
    tokens["display"] = ", ".join(f'"{name}"' for name in DISPLAY_FAMILIES)
    return re.sub(r"@([a-z0-9_]+)", lambda m: tokens.get(m.group(1), m.group(0)), _QSS)


def _light_palette() -> QPalette:
    pal = QPalette()
    ink, chrome, surface = QColor(C["ink"]), QColor(C["chrome"]), QColor(C["surface"])
    roles = {
        QPalette.ColorRole.Window: chrome,
        QPalette.ColorRole.WindowText: ink,
        QPalette.ColorRole.Base: surface,
        QPalette.ColorRole.AlternateBase: QColor(C["surface2"]),
        QPalette.ColorRole.Text: ink,
        QPalette.ColorRole.Button: surface,
        QPalette.ColorRole.ButtonText: ink,
        QPalette.ColorRole.BrightText: QColor("#FFFFFF"),
        QPalette.ColorRole.Highlight: QColor(C["select"]),
        QPalette.ColorRole.HighlightedText: ink,
        QPalette.ColorRole.ToolTipBase: QColor(C["toast"]),
        QPalette.ColorRole.ToolTipText: QColor("#FFFFFF"),
        QPalette.ColorRole.PlaceholderText: QColor(C["text3"]),
        QPalette.ColorRole.Link: QColor(C["brand"]),
        QPalette.ColorRole.LinkVisited: QColor(C["brand_text"]),
        QPalette.ColorRole.Light: surface,
        QPalette.ColorRole.Midlight: QColor(C["surface2"]),
        QPalette.ColorRole.Mid: QColor(C["border2"]),
        QPalette.ColorRole.Dark: QColor(C["text3"]),
        QPalette.ColorRole.Shadow: QColor("#8E8E93"),
    }
    for role, color in roles.items():
        pal.setColor(role, color)
    if hasattr(QPalette.ColorRole, "Accent"):
        pal.setColor(QPalette.ColorRole.Accent, QColor(C["brand"]))
    faint = QColor(C["faint"])
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, faint)
    return pal


_LIGHT = C.copy()
_DARK = dict(
    chrome="#0B0B0D", surface="#0B0B0D", pane="#0B0B0D", surface2="#1A1A1D", float="#232327", glass="#A8242428",
    edge="#1FFFFFFF", well="#17FFFFFF", press="#29FFFFFF", track="#17FFFFFF", thumb="#29FFFFFF",
    border="#1AFFFFFF", border2="#38FFFFFF", line_hover="#66FFFFFF", scroll="#33FFFFFF", scroll_hover="#59FFFFFF",
    ink="#F5F5F7", body="#E4E4E8", text2="#A1A1A8", text3="#8B8B93", faint="#5E5E66",
    brand="#F5F5F7", onact="#0B0B0D", brand_hover="#D8D8DD", brand_press="#B9B9C0", brand_soft="#17FFFFFF",
    brand_line="#38FFFFFF", brand_text="#F5F5F7", brand_off="#47474D",
    red="#FF5148", red_hover="#FF6F67", red_press="#E0443B", red_soft="#29FF5148", red_line="#59FF5148",
    red_text="#FF7D76", amber="#FF8F52", amber_dot="#FF8F52", amber_soft="#17FFFFFF", amber_line="#1AFFFFFF",
    select="#33497D", toast="#323237",
)


def apply_theme(app: QApplication, dark=False) -> None:
    C.update(_LIGHT)
    if dark:
        C.update(_DARK)
    try:
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if dark else Qt.ColorScheme.Light)  # Qt ≥ 6.8: also light title bars
    except Exception:
        pass
    app.setStyle("Fusion")
    app.setPalette(_light_palette())
    app.setFont(font(14))
    app.setStyleSheet(build_stylesheet())


def tint_title_bar(window: QWidget, color: str | None = None) -> None:
    """Windows 11: paint the native title bar in the app's own color, so chrome and content join up."""
    if sys.platform != "win32":
        return
    try:
        def ref(hex_color: str) -> ctypes.c_int:
            c = QColor(hex_color)
            return ctypes.c_int(c.red() | (c.green() << 8) | (c.blue() << 16))

        hwnd = ctypes.c_void_p(int(window.winId()))
        for attribute, value in ((35, ref(color or C["chrome"])), (34, ref(color or C["chrome"])), (36, ref(C["ink"]))):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), 4)
    except Exception:
        pass  # Windows 10 and older simply keep the default title bar


def _see_through(popup: QWidget) -> None:
    """Rounded corners on a pop-up need a transparent window behind them."""
    popup.setWindowFlags(popup.windowFlags() | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.NoDropShadowWindowHint)
    popup.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)


def soft_menu(menu: QMenu) -> QMenu:
    if not menu.property("_lmmPolished"):
        menu.setProperty("_lmmPolished", True)
        _see_through(menu)
    return menu


def polish_combos(root: QWidget) -> None:
    """QComboBox popups only honour ::item style rules with a QStyledItemDelegate."""
    for combo in root.findChildren(QComboBox):
        if not combo.property("_lmmPolished"):
            combo.setItemDelegate(QStyledItemDelegate(combo))
            combo.setProperty("_lmmPolished", True)
            _see_through(combo.view().window())


_EMPHASIZED = {
    "Hero", "StatNumber", "ColumnTitle", "AppTitle", "DialogTitle", "SectionTitle", "Timer", "ResearchTitle",
    "ResearchHead", "TitleEdit", "PrimaryBtn", "RecordBtn", "StopBtn", "PauseBtn", "BigBtn", "DangerBtn",
    "DangerPrimaryBtn", "LinkBtn",
}


def emphasize(widget: QWidget, on: bool = True) -> None:
    """Style sheets cannot reach the weight axis, so it is set on the widget's own font."""
    f = widget.font()
    f.setVariableAxis(_WGHT, EMPHASIS if on else 400)
    widget.setFont(f)


def finish(root: QWidget) -> None:
    """Call once a window is built: heading weights, drop-down lists and menus."""
    for w in root.findChildren(QWidget):
        name = w.objectName()
        if name in _EMPHASIZED or (not name and isinstance(w, QPushButton)):
            emphasize(w)
        elif isinstance(w, QGroupBox):
            emphasize(w)
            for child in w.findChildren(QWidget):  # its title is a heading, what is inside is not
                emphasize(child, False)
        elif isinstance(w, QMenu):
            soft_menu(w)
    polish_combos(root)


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
    """A meeting's ring of voices on a black tile; a red dot in its middle while recording."""
    k = size / 64.0
    p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
    p.setPen(Qt.PenStyle.NoPen)
    tile = QRectF(2 * k, 2 * k, 60 * k, 60 * k)
    shape = QPainterPath()
    shape.addRoundedRect(tile, 15 * k, 15 * k)
    p.fillPath(shape, QColor(*art.TILE))
    if size < 28:  # the ring turns to mush in the tray; three bars of light stay legible
        colors = [QColor("#FFFFFF")] * 3 if recording else [QColor(*art.HUES[i][0]) for i in (0, 1, 2)]
        if recording:
            p.setBrush(QColor("#FF453A"))
            p.drawEllipse(QRectF(17 * k, 17 * k, 30 * k, 30 * k))
            return
        for x, h, color in zip((15, 28, 41), (20, 36, 26), colors):
            p.setBrush(color)
            p.drawRoundedRect(QRectF(x * k, (32 - h / 2) * k, 8 * k, h * k), 4 * k, 4 * k)
        return
    p.save()
    p.setClipPath(shape)
    p.drawImage(tile, art.emblem())
    p.restore()
    if recording:
        p.setBrush(QColor("#FF453A"))
        p.drawEllipse(QRectF(23 * k, 23 * k, 18 * k, 18 * k))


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
