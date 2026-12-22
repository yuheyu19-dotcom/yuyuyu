"""Visual theme: cool neutral chrome, a white content sheet, one brand color (pine teal).

Color carries meaning only: teal = brand / ready / in progress, red = recording, amber = needs
attention, plus one hue per speaker. The app runs on the Fusion style with an explicit light
palette, so it looks the same whether Windows is in light or dark mode.
"""

from __future__ import annotations

import ctypes
import re
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QComboBox, QStyledItemDelegate, QWidget

from app.ui import icons

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

C: dict[str, str] = {
    # surfaces
    "chrome": "#F3F5F6",     # title bar, sidebar, dialog background
    "surface": "#FFFFFF",    # content sheet, cards
    "surface2": "#F6F8F9",   # quiet fills on white
    "well": "#E9EDEF",       # hover on chrome, pressed fills
    "border": "#E5E9EB",
    "border2": "#D3D9DD",    # input outlines
    # text
    "ink": "#13181B",
    "body": "#262D31",
    "text2": "#525C63",
    "text3": "#7D878E",
    "faint": "#A9B1B7",
    # brand
    "brand": "#0B7568",
    "brand_hover": "#096358",
    "brand_press": "#075248",
    "brand_soft": "#E7F3F1",
    "brand_line": "#C2E0DB",
    "brand_text": "#0A6358",
    "brand_off": "#A9CFC9",
    # recording
    "red": "#D93A2B",
    "red_hover": "#C23022",
    "red_press": "#A8281C",
    "red_soft": "#FDEEEC",
    "red_line": "#F6CFCA",
    "red_text": "#B12C1F",
    # needs attention
    "amber": "#935A0B",
    "amber_dot": "#E29A2A",
    "amber_soft": "#FCF3E1",
    "amber_line": "#F0DDB5",
    "select": "#CDE8E3",
    "toast": "#1D2427",
}

FONT_FAMILY = "Microsoft YaHei UI"
MONO_FAMILY = "Cascadia Mono"
NUM_FAMILY = "Segoe UI Variable Display"  # tabular digits for the recording timer

# Speaker colors for transcript names/avatars: (text, tint). All ≥4.5:1 on white.
SPEAKER_COLORS: list[tuple[str, str]] = [
    ("#3B5CC4", "#E7ECF9"),  # indigo
    ("#4B6A1B", "#EAF1DB"),  # moss
    ("#A2650E", "#F7EBD7"),  # amber
    ("#8546B8", "#EFE6F6"),  # plum
    ("#0E6F8A", "#DDEEF3"),  # teal
    ("#B7385F", "#F8E4EA"),  # raspberry
]
SELF_COLOR: tuple[str, str] = (C["brand_text"], "#DDEFEC")


# ---------------------------------------------------------------------------
# Style sheet (tokens are written as @name and substituted at build time)
# ---------------------------------------------------------------------------

_QSS = r"""
QMainWindow, QDialog { background: @chrome; }
QLabel { background: transparent; }
QToolTip { background: @toast; color: #FFFFFF; border: none; padding: 5px 8px; font-size: 12px; }

/* ---------- layout surfaces ---------- */
QFrame#Sidebar { background: @chrome; border: none; }
QFrame#Sheet {
    background: @surface; border: 1px solid @border; border-right: none; border-bottom: none;
    border-top-left-radius: 14px;
}
QWidget#Page, QWidget#PageScroll, QScrollArea#PageScroll { background: transparent; border: none; }
QFrame#Divider { background: @border; border: none; min-height: 1px; max-height: 1px; }
QFrame#VDivider { background: @border; border: none; min-width: 1px; max-width: 1px; }
QFrame#Card { background: @surface; border: 1px solid @border; border-radius: 12px; }
QFrame#SessionToggle { background: @surface2; border: 1px solid @border; border-radius: 12px; }
QPushButton#SessionChoice {
    background: transparent; border: none; color: @text2; padding: 5px 14px; min-height: 20px; border-radius: 8px;
}
QPushButton#SessionChoice:hover { color: @brand_text; background: @brand_soft; }
QPushButton#SessionChoice:checked { background: @brand; color: #FFFFFF; font-weight: 700; }
QPushButton#ResearchProfile {
    color: @brand_text; background: @brand_soft; border: 1px solid @brand_line; padding: 5px 11px;
}
QPushButton#ResearchProfile:hover { border-color: @brand; }
QPushButton#ResearchProfile:disabled { color: @faint; background: @surface2; }
QLabel#ResearchTitle { color: @ink; font-size: 17px; font-weight: 700; }
QLabel#ResearchNote { color: @text2; font-size: 12px; }
QLabel#ResearchHead { color: @brand_text; font-size: 14px; font-weight: 700; }
QFrame#StartCard { background: @surface; border: 1px solid @border2; border-radius: 16px; }
QFrame#Dock { background: @surface; border: 1px solid @border2; border-radius: 16px; }
QFrame#Banner { background: @brand_soft; border: 1px solid @brand_line; border-radius: 10px; }
QFrame#Banner QLabel { color: @brand_text; }
QFrame#Notice { background: @amber_soft; border: 1px solid @amber_line; border-radius: 10px; }
QFrame#Notice QLabel { color: @amber; }
QFrame#DropZone { background: transparent; border: 1px dashed @border2; border-radius: 12px; }
QFrame#DropZone[hot="true"] { background: @brand_soft; border: 1px dashed @brand; }
QFrame#Composer { background: @surface; border: 1px solid @border2; border-radius: 12px; }
QFrame#Composer[focus="true"] { border-color: @brand; }
QFrame#Composer QLineEdit { background: transparent; border: none; padding: 6px 2px; }

/* ---------- typography ---------- */
QLabel#AppTitle { font-size: 14px; font-weight: 700; color: @ink; }
QLabel#AppSub { font-size: 11px; color: @text3; }
QLabel#Hero { font-size: 27px; font-weight: 700; color: @ink; }
QLabel#HeroSub { font-size: 14px; color: @text2; }
QLabel#DialogTitle { font-size: 17px; font-weight: 700; color: @ink; }
QLabel#DialogBody { font-size: 13px; color: @text2; }
QLabel#SectionTitle { font-size: 14px; font-weight: 700; color: @ink; }
QLabel#SettingName { font-size: 13px; color: @ink; }
QLabel#CountLabel, QLabel#MutedLabel, QLabel#MetaLabel { font-size: 12px; color: @text3; }
QLabel#Timer { font-family: "Segoe UI Variable Display", "Segoe UI"; font-size: 24px; font-weight: 600; color: @ink; }
QLabel#Timer[paused="true"] { color: @text3; }
QLabel#LivePill {
    background: @red_soft; color: @red_text; border-radius: 11px; padding: 3px 10px; font-size: 12px; font-weight: 700;
}
QLabel#LivePill[paused="true"] { background: @amber_soft; color: @amber; }
QLabel#BadgeOk, QLabel#BadgeWarn { border-radius: 9px; padding: 1px 8px; font-size: 11px; font-weight: 600; }
QLabel#BadgeOk { background: @brand_soft; color: @brand_text; }
QLabel#BadgeWarn { background: @amber_soft; color: @amber; }

/* ---------- buttons ---------- */
QPushButton {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 8px;
    padding: 6px 13px; min-height: 18px;
}
QPushButton:hover { background: @surface2; border-color: #BFC7CC; }
QPushButton:pressed { background: @well; }
QPushButton:disabled { background: @surface2; color: @faint; border-color: @border; }
QPushButton::menu-indicator {
    image: url("@img_chevron_down"); subcontrol-origin: padding; subcontrol-position: center right;
    width: 12px; height: 12px; right: 4px;
}
QPushButton[hasMenu="true"] { padding-right: 26px; }

QPushButton#PrimaryBtn {
    background: @brand; color: #FFFFFF; border: 1px solid @brand; font-weight: 600; padding: 6px 15px;
}
QPushButton#PrimaryBtn:hover { background: @brand_hover; border-color: @brand_hover; }
QPushButton#PrimaryBtn:pressed { background: @brand_press; border-color: @brand_press; }
QPushButton#PrimaryBtn:disabled { background: @brand_off; border-color: @brand_off; color: #FFFFFF; }
QPushButton#PrimaryBtn::menu-indicator { image: url("@img_chevron_down_white"); }

QPushButton#NewBtn {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 10px; font-weight: 700;
    padding: 8px 12px; min-height: 20px;
}
QPushButton#NewBtn:hover { border-color: @brand; color: @brand_text; }
QPushButton#NewBtn[recording="true"] { background: @red_soft; border-color: @red_line; color: @red_text; }

QPushButton#RecordBtn, QPushButton#StopBtn {
    color: #FFFFFF; border: none; border-radius: 12px; font-size: 15px; font-weight: 700;
    padding: 0 24px 0 20px; min-height: 46px;
}
QPushButton#RecordBtn { background: @red; }
QPushButton#RecordBtn:hover { background: @red_hover; }
QPushButton#RecordBtn:pressed { background: @red_press; }
QPushButton#RecordBtn:disabled { background: #EDB0A9; }
QPushButton#StopBtn { background: #13181B; font-size: 14px; min-height: 42px; border-radius: 11px; }
QPushButton#StopBtn:hover { background: #2C3438; }
QPushButton#StopBtn:pressed { background: #000000; }
QPushButton#PauseBtn { border-radius: 11px; min-height: 40px; padding: 0 16px 0 13px; font-weight: 600; }

QPushButton#GhostBtn {
    background: transparent; border: 1px solid transparent; color: @text2; padding: 5px 9px;
}
QPushButton#GhostBtn:hover, QPushButton#GhostBtn:checked { background: @well; color: @ink; }
QPushButton#GhostBtn:pressed { background: #DDE2E5; }
QPushButton#GhostBtn:disabled { background: transparent; color: @faint; }
QPushButton#LinkBtn {
    background: transparent; border: none; color: @brand_text; font-weight: 600; padding: 2px 4px; min-height: 0;
}
QPushButton#LinkBtn:hover { color: @brand_press; text-decoration: underline; }
QPushButton#DangerBtn { background: @surface; color: @red_text; border: 1px solid @red_line; }
QPushButton#DangerBtn:hover { background: @red_soft; border-color: #EDB0A9; }
QPushButton#DangerPrimaryBtn { background: @red; color: #FFFFFF; border: 1px solid @red; font-weight: 600; }
QPushButton#DangerPrimaryBtn:hover { background: @red_hover; border-color: @red_hover; }
QPushButton#StripBtn {
    background: transparent; color: @brand_text; border: 1px solid @brand_line; border-radius: 7px;
    padding: 3px 11px; min-height: 0; font-size: 12px;
}
QPushButton#StripBtn:hover { background: @surface; }
QPushButton#ChipBtn {
    background: @surface; color: @text2; border: 1px solid @border2; border-radius: 13px;
    padding: 4px 12px; min-height: 0; font-size: 12px;
}
QPushButton#ChipBtn:hover { background: @brand_soft; color: @brand_text; border-color: @brand_line; }
QPushButton#ChipBtn:disabled { color: @faint; }
QPushButton#SendBtn {
    background: @brand; border: none; border-radius: 9px; padding: 0;
    min-width: 32px; max-width: 32px; min-height: 30px; max-height: 30px;
}
QPushButton#SendBtn:hover { background: @brand_hover; }
QPushButton#SendBtn:disabled { background: @brand_off; }

QPushButton#NavRow {
    background: transparent; border: none; border-radius: 8px; padding: 0; text-align: left;
    min-height: 32px; max-height: 32px;
}
QPushButton#NavRow:hover { background: @well; }
QPushButton#NavRow:pressed { background: #DDE2E5; }
QLabel#NavText { color: @text2; }
QLabel#NavOk, QLabel#NavWarn { font-size: 12px; }
QLabel#NavOk { color: @text3; }
QLabel#NavWarn { color: @amber; font-weight: 600; }

QPushButton#SettingsTab {
    background: transparent; border: none; border-radius: 8px; color: @text2; text-align: left;
    padding: 8px 12px; min-height: 18px;
}
QPushButton#SettingsTab:hover { background: @well; color: @ink; }
QPushButton#SettingsTab:checked { background: @surface; color: @brand_text; font-weight: 700; }

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background: @surface; color: @ink; border: 1px solid @border2; border-radius: 8px;
    padding: 6px 10px; selection-background-color: @select; selection-color: @ink;
}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover { border-color: #BFC7CC; }
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border-color: @brand; }
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {
    background: @surface2; color: @faint; border-color: @border;
}
QLineEdit#TitleEdit {
    background: transparent; border: 1px solid transparent; border-radius: 8px;
    font-size: 21px; font-weight: 700; color: @ink; padding: 2px 6px; margin-left: -7px;
}
QLineEdit#TitleEdit:hover { background: @surface2; }
QLineEdit#TitleEdit:focus { background: @surface; border-color: @brand; }
QLineEdit#StartTitle {
    background: transparent; border: none; font-size: 18px; font-weight: 600; padding: 2px 0;
}
QLineEdit#SearchEdit { background: @well; border-color: @well; padding: 6px 8px; }
QLineEdit#SearchEdit:hover { border-color: @border2; }
QLineEdit#SearchEdit:focus { background: @surface; border-color: @brand; }

QComboBox { padding-right: 30px; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: center right; width: 28px; border: none;
}
QComboBox::down-arrow { image: url("@img_chevron_down"); width: 14px; height: 14px; }
QComboBox::down-arrow:disabled { image: url("@img_chevron_down_off"); }
QComboBox QLineEdit { background: transparent; border: none; padding: 0; }
QComboBox QAbstractItemView {
    background: @surface; color: @ink; border: 1px solid @border2; padding: 4px; outline: 0;
    selection-background-color: @brand_soft; selection-color: @ink;
}
QComboBox QAbstractItemView::item { min-height: 30px; padding: 0 8px; border-radius: 6px; }
QComboBox QAbstractItemView::item:hover, QComboBox QAbstractItemView::item:selected {
    background: @brand_soft; color: @brand_text;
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
QPlainTextEdit:focus, QTextEdit:focus { border-color: @brand; }
QTextBrowser#DocView, QTextBrowser#ChatView, QPlainTextEdit#DocEditor {
    background: transparent; border: none; border-radius: 0; padding: 0; color: @body;
}
QTextBrowser#DocView { font-size: 14px; }
QTextBrowser#ChatView { font-size: 13px; }
QPlainTextEdit#DocEditor { font-size: 13px; }

QCheckBox, QRadioButton { spacing: 8px; color: @ink; background: transparent; }
QCheckBox:disabled, QRadioButton:disabled { color: @faint; }
QCheckBox::indicator {
    width: 16px; height: 16px; border: 1px solid #AEB7BD; border-radius: 5px; background: @surface;
}
QCheckBox::indicator:hover { border-color: @brand; }
QCheckBox::indicator:checked { background: @brand; border-color: @brand; image: url("@img_check"); }
QCheckBox::indicator:disabled { background: @surface2; border-color: @border; }
QCheckBox::indicator:checked:disabled { background: @brand_off; border-color: @brand_off; }
QRadioButton::indicator {
    width: 16px; height: 16px; border: 1px solid #AEB7BD; border-radius: 9px; background: @surface;
}
QRadioButton::indicator:hover { border-color: @brand; }
QRadioButton::indicator:checked { width: 10px; height: 10px; border: 4px solid @brand; border-radius: 9px; }

QGroupBox {
    background: @surface; border: 1px solid @border; border-radius: 12px;
    margin-top: 26px; padding: 10px 6px 6px 6px; font-weight: 700; color: @text2;
}
QGroupBox QWidget { font-weight: 400; }
QGroupBox QPushButton#PrimaryBtn { font-weight: 600; }
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left; left: 4px; padding: 0 0 6px 0; color: @text2;
}

/* ---------- lists, tabs, menus ---------- */
QListWidget {
    background: @surface; border: 1px solid @border; border-radius: 12px; padding: 5px; outline: 0;
}
QListWidget::item { padding: 9px 10px; border-radius: 8px; color: @ink; }
QListWidget::item:hover { background: @surface2; }
QListWidget::item:selected { background: @brand_soft; color: @brand_text; }
QListWidget#HistoryList { background: transparent; border: none; padding: 0; }

QTabWidget::pane { border: none; border-top: 1px solid @border; top: -1px; background: transparent; }
QTabWidget::tab-bar { left: 18px; }
QTabBar { background: transparent; }
QTabBar::tab {
    background: transparent; color: @text3; border: none; border-bottom: 2px solid transparent;
    padding: 13px 1px 11px 1px; margin-right: 15px; font-size: 13px; font-weight: 700;
}
QTabBar::tab:hover { color: @text2; }
QTabBar::tab:selected { color: @brand_text; border-bottom: 2px solid @brand; }

QMenu { background: @surface; border: 1px solid @border2; padding: 5px; }
QMenu::item { padding: 8px 28px 8px 10px; border-radius: 6px; color: @ink; background: transparent; }
QMenu::item:selected { background: @brand_soft; color: @brand_text; }
QMenu::item:disabled { color: @faint; }
QMenu::icon { padding-left: 6px; }
QMenu::separator { height: 1px; background: @border; margin: 5px 6px; }

/* ---------- progress, splitter, scrollbars ---------- */
QProgressBar {
    background: @brand_line; border: none; border-radius: 3px; min-height: 6px; max-height: 6px;
    text-align: center; color: transparent;
}
QProgressBar::chunk { background: @brand; border-radius: 3px; }

QSplitter::handle { background: @border; }
QSplitter::handle:hover { background: @brand; }

QScrollBar:vertical { background: transparent; width: 10px; margin: 2px 1px 2px 0; }
QScrollBar::handle:vertical { background: #D2D8DB; border-radius: 3px; min-height: 32px; margin: 0 2px; }
QScrollBar::handle:vertical:hover { background: #AEB7BD; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0 2px 1px 2px; }
QScrollBar::handle:horizontal { background: #D2D8DB; border-radius: 3px; min-width: 32px; margin: 2px 0; }
QScrollBar::handle:horizontal:hover { background: #AEB7BD; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; border: none; background: none; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
"""


def _asset_dir() -> Path:
    return Path(tempfile.gettempdir()) / "lmm_ui_assets_v2"


def build_stylesheet() -> str:
    assets = icons.write_qss_assets(_asset_dir(), C)
    tokens: dict[str, str] = dict(C)
    tokens.update({f"img_{k}": v for k, v in assets.items()})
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
        QPalette.ColorRole.PlaceholderText: QColor(C["faint"]),
        QPalette.ColorRole.Link: QColor(C["brand"]),
        QPalette.ColorRole.LinkVisited: QColor(C["brand_text"]),
        QPalette.ColorRole.Light: surface,
        QPalette.ColorRole.Midlight: QColor(C["surface2"]),
        QPalette.ColorRole.Mid: QColor(C["border2"]),
        QPalette.ColorRole.Dark: QColor(C["text3"]),
        QPalette.ColorRole.Shadow: QColor("#9A958C"),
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
_DARK = dict(chrome="#161C21",surface="#20282E",surface2="#27323A",well="#32404A",
             border="#34434B",border2="#465960",ink="#F3F7FA",body="#E2E8EC",
             text2="#B7C5CE",text3="#A1B1BB",faint="#82959F",brand="#148274",
             brand_soft="#1A3F3C",brand_line="#33675F",brand_text="#74DDC9",brand_off="#446663",
             red_soft="#482726",red_text="#FFAB9B",amber="#F9CA88",amber_soft="#48371F",
             amber_line="#72512C",select="#295E58",toast="#38484E")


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
    font = QFont(FONT_FAMILY)
    font.setPixelSize(13)
    font.setHintingPreference(QFont.HintingPreference.PreferDefaultHinting)
    app.setFont(font)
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
        for attribute, value in ((35, ref(color or C["chrome"])), (34, ref(C["border2"])), (36, ref(C["ink"]))):
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(value), 4)
    except Exception:
        pass  # Windows 10 and older simply keep the default title bar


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
    """Voice bars on a brand tile; the tile turns red while recording."""
    k = size / 64.0
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    tile = QRectF(3 * k, 3 * k, 58 * k, 58 * k)
    grad = QLinearGradient(tile.topLeft(), tile.bottomRight())
    top, bottom = ("#F0594A", "#C42C1E") if recording else ("#16A08F", "#08594F")
    grad.setColorAt(0.0, QColor(top))
    grad.setColorAt(1.0, QColor(bottom))
    p.setBrush(grad)
    p.drawRoundedRect(tile, 15 * k, 15 * k)

    p.setBrush(QColor("#FFFFFF"))
    if size < 22:  # fewer, bolder bars stay crisp in the tray
        bars, width, gap = (16, 32, 22), 7.5, 5.0
    else:
        bars, width, gap = (13, 25, 36, 20, 10), 5.4, 4.0
    x = 32 - (len(bars) * width + (len(bars) - 1) * gap) / 2
    for h in bars:
        p.drawRoundedRect(QRectF(x * k, (32 - h / 2) * k, width * k, h * k), width * k / 2, width * k / 2)
        x += width + gap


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
