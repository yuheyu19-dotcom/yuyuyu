"""Small line-icon set drawn for this app (24×24 grid), rendered from inline SVG.

Every icon is plain SVG with ``currentColor`` so it can be tinted to any theme color.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

_STROKE = (
    'fill="none" stroke="currentColor" stroke-width="{sw}" '
    'stroke-linecap="round" stroke-linejoin="round"'
)
_FILL = 'fill="currentColor" stroke="none"'

_FILE = '<path d="M14 3.5H7.2A2.2 2.2 0 0 0 5 5.7v12.6a2.2 2.2 0 0 0 2.2 2.2h9.6a2.2 2.2 0 0 0 2.2-2.2V8.5z"/><path d="M14 3.5v5h5"/>'

_PATHS: dict[str, str] = {
    # recording & audio
    "mic": '<rect x="9" y="2.5" width="6" height="12" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0"/><path d="M12 17.5V21"/><path d="M8.5 21h7"/>',
    "monitor": '<rect x="3" y="4" width="18" height="12.5" rx="2"/><path d="M8.5 20.5h7"/><path d="M12 16.5v4"/>',
    "speaker": '<path d="M4 9.5h3.2L11.5 6v12l-4.3-3.5H4z"/><path d="M15.5 9.2a4 4 0 0 1 0 5.6"/><path d="M18.3 6.5a7.8 7.8 0 0 1 0 11"/>',
    "record": '<circle cx="12" cy="12" r="6"/>',
    "stop": '<rect x="6.5" y="6.5" width="11" height="11" rx="2.2"/>',
    "pause": '<rect x="6.5" y="5" width="4" height="14" rx="1.3"/><rect x="13.5" y="5" width="4" height="14" rx="1.3"/>',
    "play": '<path d="M8 5.2v13.6a.8.8 0 0 0 1.2.7l10.6-6.8a.8.8 0 0 0 0-1.4L9.2 4.5A.8.8 0 0 0 8 5.2z"/>',
    "waveform": '<path d="M4 10v4"/><path d="M8 6.5v11"/><path d="M12 3.5v17"/><path d="M16 7.5v9"/><path d="M20 10.5v3"/>',
    "voice": '<circle cx="9.5" cy="8" r="3.6"/><path d="M3 20.5c0-3.7 2.9-6.3 6.5-6.3 1.6 0 3 .5 4.1 1.3"/><path d="M17 11.3a3.2 3.2 0 0 1 0 4.4"/><path d="M19.6 8.8a6.8 6.8 0 0 1 0 9.4"/>',
    # actions
    "plus": '<path d="M12 5v14"/><path d="M5 12h14"/>',
    "import": '<path d="M12 3.5v11"/><path d="M7.5 10L12 14.5 16.5 10"/><path d="M4 16.5v2A2 2 0 0 0 6 20.5h12a2 2 0 0 0 2-2v-2"/>',
    "export": '<path d="M12 14.5v-11"/><path d="M7.5 8L12 3.5 16.5 8"/><path d="M4 13.5v5A2 2 0 0 0 6 20.5h12a2 2 0 0 0 2-2v-5"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M16 16l4.5 4.5"/>',
    "sparkle": '<path d="M12 3.5l1.8 4.9a2 2 0 0 0 1.2 1.2l4.9 1.8-4.9 1.8a2 2 0 0 0-1.2 1.2L12 19.3l-1.8-4.9a2 2 0 0 0-1.2-1.2L4.1 11.4 9 9.6a2 2 0 0 0 1.2-1.2z"/>',
    "wand": '<path d="M4 20L14.5 9.5"/><path d="M12.8 7.8l3.4 3.4"/><path d="M18 3v3"/><path d="M16.5 4.5h3"/><path d="M20 10v2"/><path d="M19 11h2"/><path d="M10 3.5v2"/><path d="M9 4.5h2"/>',
    "pencil": '<path d="M16 4.2a2.1 2.1 0 0 1 3 3L8.5 17.7 4 19l1.3-4.5z"/><path d="M14.3 5.9l3.8 3.8"/>',
    "eye": '<path d="M2.5 12S6 5.5 12 5.5 21.5 12 21.5 12 18 18.5 12 18.5 2.5 12 2.5 12z"/><circle cx="12" cy="12" r="2.8"/>',
    "copy": '<rect x="8.5" y="8.5" width="12" height="12" rx="2.2"/><path d="M15.5 8.5V6a2.2 2.2 0 0 0-2.2-2.2H6A2.2 2.2 0 0 0 3.8 6v7.3A2.2 2.2 0 0 0 6 15.5h2.5"/>',
    "users": '<circle cx="9" cy="8" r="3.5"/><path d="M2.8 20c0-3.6 2.8-6.2 6.2-6.2s6.2 2.6 6.2 6.2"/><path d="M15.8 4.7a3.5 3.5 0 0 1 0 6.6"/><path d="M18.2 14.2c1.8.7 3 2.9 3 5.8"/>',
    "arrow_up": '<path d="M12 19.5v-15"/><path d="M6 10.5l6-6 6 6"/>',
    "trash": '<path d="M4 6.5h16"/><path d="M9.5 6.5V4.8a1.3 1.3 0 0 1 1.3-1.3h2.4a1.3 1.3 0 0 1 1.3 1.3v1.7"/><path d="M6.2 6.5l.9 12.3a1.8 1.8 0 0 0 1.8 1.7h6.2a1.8 1.8 0 0 0 1.8-1.7l.9-12.3"/><path d="M10 10.5v6"/><path d="M14 10.5v6"/>',
    "sliders": '<path d="M4 7h9.5"/><path d="M18.5 7H20"/><circle cx="16" cy="7" r="2.3"/><path d="M4 17h1.5"/><path d="M10.5 17H20"/><circle cx="8" cy="17" r="2.3"/>',
    "book": '<path d="M5 19V5a1.5 1.5 0 0 1 1.5-1.5H19v14H6.5A1.5 1.5 0 0 0 5 19a1.5 1.5 0 0 0 1.5 1.5H19"/><path d="M9 8h6"/>',
    "folder": '<path d="M3.5 7.2a2 2 0 0 1 2-2h3.7l2.1 2.3h7.2a2 2 0 0 1 2 2v8.3a2 2 0 0 1-2 2H5.5a2 2 0 0 1-2-2z"/>',
    "x": '<path d="M6.5 6.5l11 11"/><path d="M17.5 6.5l-11 11"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "chevron_right": '<path d="M9.5 6l6 6-6 6"/>',
    "chevron_down": '<path d="M6 9.5l6 6 6-6"/>',
    "chevron_up": '<path d="M6 14.5l6-6 6 6"/>',
    # documents & conversation
    "file_text": _FILE + '<path d="M8.8 12.5h6.4"/><path d="M8.8 16.2h6.4"/>',
    "file_plus": _FILE + '<path d="M12 11.2v6"/><path d="M9 14.2h6"/>',
    "hash": '<path d="M9.5 4L7.5 20"/><path d="M16.5 4l-2 16"/><path d="M4.5 9h15.5"/><path d="M4 15h15.5"/>',
    "message": '<path d="M20.5 14.5a2.2 2.2 0 0 1-2.2 2.2H9l-4.5 3.8V5.7a2.2 2.2 0 0 1 2.2-2.2h11.6a2.2 2.2 0 0 1 2.2 2.2z"/><path d="M8.5 9h7"/><path d="M8.5 12.5h4.5"/>',
    "home": '<path d="M4 11l8-7 8 7"/><path d="M6 9.5V19a1.5 1.5 0 0 0 1.5 1.5h9A1.5 1.5 0 0 0 18 19V9.5"/>',
    "alert": '<path d="M12 4L2.8 19.5h18.4z"/><path d="M12 10v4.5"/><path d="M12 17.2v.1"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5"/><path d="M12 8v.1"/>',
    "check_circle": '<circle cx="12" cy="12" r="8.5"/><path d="M8.3 12.3l2.6 2.6 4.8-5.2"/>',
    "shield": '<path d="M12 3.2l7.5 2.6v5.4c0 4.7-3 8-7.5 9.6-4.5-1.6-7.5-4.9-7.5-9.6V5.8z"/><path d="M8.8 12l2.3 2.3 4.2-4.6"/>',
    "arrow_down": '<path d="M12 4.5v15"/><path d="M6 13.5l6 6 6-6"/>',
    "window": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.2"/><path d="M3.5 9h17"/>',
    "panel": '<rect x="3.5" y="4.5" width="17" height="15" rx="2.8"/><path d="M9.5 4.5v15"/><path d="M6.3 8.3h.4"/><path d="M6.3 11.3h.4"/>',
    "library": '<path d="M4.5 4.5h3.6v15H4.5z"/><path d="M8.1 4.5h3.6v15H8.1z"/><path d="M14 6l3.4-.9 3.6 13.6-3.4.9z"/>',
    "calendar": '<rect x="4" y="5.2" width="16" height="15" rx="2.4"/><path d="M4 10h16"/><path d="M8.3 3.2v3.6"/><path d="M15.7 3.2v3.6"/>',
    "clock": '<circle cx="12" cy="12" r="8.5"/><path d="M12 7.3V12l3.2 2"/>',
    "history": '<path d="M4 12a8 8 0 1 0 2.6-5.9L4 8.5"/><path d="M4 4.3v4.2h4.2"/><path d="M12 8v4.2l2.9 1.8"/>',
    "bookmark": '<path d="M7 4h10a1.5 1.5 0 0 1 1.5 1.5v15L12 16l-6.5 4.5v-15A1.5 1.5 0 0 1 7 4z"/>',
    "captions": '<rect x="3.5" y="5" width="17" height="14" rx="2.6"/><path d="M7.3 11.2h5"/><path d="M15 11.2h1.7"/><path d="M7.3 14.8h2"/><path d="M12 14.8h4.7"/>',
    "tag": '<path d="M4 5.5v6.2a2 2 0 0 0 .6 1.4l7 7a2 2 0 0 0 2.8 0l5.6-5.6a2 2 0 0 0 0-2.8l-7-7a2 2 0 0 0-1.4-.6H5.5A1.5 1.5 0 0 0 4 5.5z"/><path d="M8.3 8.3v.1"/>',
    "moon": '<path d="M19.5 14.2A8 8 0 0 1 9.8 4.5a8 8 0 1 0 9.7 9.7z"/>',
    "sun": '<circle cx="12" cy="12" r="4.1"/><path d="M12 2.8v2.4M12 18.8v2.4M2.8 12h2.4M18.8 12h2.4M5.5 5.5l1.7 1.7M16.8 16.8l1.7 1.7M5.5 18.5l1.7-1.7M16.8 7.2l1.7-1.7"/>',
    "back": '<path d="M14.5 5.5L8 12l6.5 6.5"/>',
    "power": '<path d="M12 3.5v8"/><path d="M7 6.3a7.5 7.5 0 1 0 10 0"/>',
    "camera": '<path d="M4 8.5A2.2 2.2 0 0 1 6.2 6.3h2.1l1.4-2h4.6l1.4 2h2.1A2.2 2.2 0 0 1 20 8.5v9a2.2 2.2 0 0 1-2.2 2.2H6.2A2.2 2.2 0 0 1 4 17.5z"/><circle cx="12" cy="12.8" r="3.2"/>',
    "layers": '<path d="M12 3.5L3.5 8l8.5 4.5L20.5 8z"/><path d="M3.5 12.5L12 17l8.5-4.5"/><path d="M3.5 16.5L12 21l8.5-4.5"/>',
    "archive": '<rect x="3.5" y="4.5" width="17" height="4.2" rx="1.3"/><path d="M5.2 8.7v9.5a1.8 1.8 0 0 0 1.8 1.8h10a1.8 1.8 0 0 0 1.8-1.8V8.7"/><path d="M9.5 13h5"/>',
    "replace": '<path d="M4 7.5h12.5"/><path d="M13 4l3.5 3.5L13 11"/><path d="M20 16.5H7.5"/><path d="M11 13l-3.5 3.5L11 20"/>',
}

_FILLED = {"record", "stop", "pause", "play"}

_SIZES = (12, 14, 16, 18, 20, 24, 28, 32, 40, 48)
_icon_cache: dict[tuple, QIcon] = {}


def svg_bytes(name: str, color: str, stroke_width: float = 1.7) -> bytes:
    attrs = _FILL if name in _FILLED else _STROKE.format(sw=stroke_width)
    doc = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24">'
        f"<g {attrs}>{_PATHS[name]}</g></svg>"
    )
    return doc.replace("currentColor", color).encode("utf-8")


def render_image(name: str, color: str, size: float, dpr: float = 1.0) -> QImage:
    px = max(1, int(round(size * dpr)))
    img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(svg_bytes(name, color))).render(p, QRectF(0, 0, px, px))
    p.end()
    img.setDevicePixelRatio(dpr)
    return img


def _pm(name: str, color: str, size: int) -> QPixmap:
    return QPixmap.fromImage(render_image(name, color, size))


def icon(name: str, color: str, disabled: str | None = None, on: str | None = None) -> QIcon:
    """Theme-tinted icon. ``on`` = color for the checked/selected state, ``disabled`` for disabled."""
    key = (name, color, disabled, on)
    cached = _icon_cache.get(key)
    if cached is not None:
        return cached
    ic = QIcon()
    for s in _SIZES:
        ic.addPixmap(_pm(name, color, s), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(_pm(name, on or color, s), QIcon.Mode.Normal, QIcon.State.On)
        if disabled:
            ic.addPixmap(_pm(name, disabled, s), QIcon.Mode.Disabled, QIcon.State.Off)
            ic.addPixmap(_pm(name, disabled, s), QIcon.Mode.Disabled, QIcon.State.On)
    _icon_cache[key] = ic
    return ic


def retint(widgets, colors: dict[str, str]) -> None:
    """After a theme switch: redraw the icons these widgets already carry in the new theme's colors."""
    known = {ic.cacheKey(): key for key, ic in _icon_cache.items()}
    for w in widgets:
        key = known.get(w.icon().cacheKey())
        if key is None:
            continue
        if key[0] == "toggle":
            _, off_name, on_name, color, disabled = key
            w.setIcon(toggle_icon(off_name, on_name, colors.get(color, color), colors.get(disabled, disabled)))
        else:
            name, *tints = key
            w.setIcon(icon(name, *(colors.get(t, t) for t in tints)))


def toggle_icon(off_name: str, on_name: str, color: str, disabled: str | None = None) -> QIcon:
    """Icon that switches glyph when a checkable button is toggled on."""
    key = ("toggle", off_name, on_name, color, disabled)
    cached = _icon_cache.get(key)
    if cached is not None:
        return cached
    ic = QIcon()
    for s in _SIZES:
        ic.addPixmap(_pm(off_name, color, s), QIcon.Mode.Normal, QIcon.State.Off)
        ic.addPixmap(_pm(on_name, color, s), QIcon.Mode.Normal, QIcon.State.On)
        if disabled:
            ic.addPixmap(_pm(off_name, disabled, s), QIcon.Mode.Disabled, QIcon.State.Off)
            ic.addPixmap(_pm(on_name, disabled, s), QIcon.Mode.Disabled, QIcon.State.On)
    _icon_cache[key] = ic
    return ic


def pixmap(name: str, color: str, size: int) -> QPixmap:
    app = QGuiApplication.instance()
    dpr = app.devicePixelRatio() if app else 1.0
    return QPixmap.fromImage(render_image(name, color, size, dpr))


def write_qss_assets(folder: Path, colors: dict[str, str]) -> dict[str, str]:
    """Write the few SVGs that Qt style sheets must load from disk; return {key: url-ready path}."""
    folder.mkdir(parents=True, exist_ok=True)
    specs = {
        "check": ("check", colors["onact"], 2.6),
        "chevron_down": ("chevron_down", colors["text2"], 2.0),
        "chevron_down_onact": ("chevron_down", colors["onact"], 2.0),
        "chevron_down_off": ("chevron_down", colors["faint"], 2.0),
        "chevron_up": ("chevron_up", colors["text2"], 2.0),
        "chevron_up_off": ("chevron_up", colors["faint"], 2.0),
    }
    out: dict[str, str] = {}
    for key, (name, color, sw) in specs.items():
        path = folder / f"{key}.svg"
        data = svg_bytes(name, color, sw)
        try:
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
        except OSError:
            pass
        out[key] = path.as_posix()
    return out


def icon_size(px: int) -> QSize:
    return QSize(px, px)
