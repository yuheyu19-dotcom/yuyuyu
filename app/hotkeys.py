"""Lightweight Windows global hotkey registration via Win32 RegisterHotKey."""

from __future__ import annotations

import ctypes
import os
import sys
from ctypes import wintypes
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QObject
from PySide6.QtWidgets import QApplication

_WM_HOTKEY = 0x0312
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_SHIFT = 0x0004
_MOD_WIN = 0x0008
_MOD_NOREPEAT = 0x4000


class _MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


def parse_hotkey(spec: str) -> tuple[int, int] | None:
    """Parse strings like 'Ctrl+Alt+M' or 'Ctrl+Shift+F9' into (win32_mods, vk_code)."""
    parts = [p.strip().upper() for p in (spec or "").split("+") if p.strip()]
    if not parts:
        return None
    mods = _MOD_NOREPEAT
    key_token = ""
    for part in parts:
        if part in ("CTRL", "CONTROL"):
            mods |= _MOD_CONTROL
        elif part == "ALT":
            mods |= _MOD_ALT
        elif part == "SHIFT":
            mods |= _MOD_SHIFT
        elif part in ("WIN", "META", "SUPER"):
            mods |= _MOD_WIN
        else:
            key_token = part
    if not key_token:
        return None
    if len(key_token) == 1 and ("A" <= key_token <= "Z" or "0" <= key_token <= "9"):
        vk = ord(key_token)
    elif key_token.startswith("F") and key_token[1:].isdigit():
        num = int(key_token[1:])
        if not 1 <= num <= 12:
            return None
        vk = 0x70 + (num - 1)
    else:
        return None
    return mods, vk


class _WinHotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, dispatch: Callable[[int], None]) -> None:
        super().__init__()
        self._dispatch = dispatch

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        if event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                msg = _MSG.from_address(int(message))
                if msg.message == _WM_HOTKEY:
                    self._dispatch(int(msg.wParam))
                    return True, 0
            except Exception:
                pass
        return False, 0


class GlobalHotkeyManager(QObject):
    """Register global Windows hotkeys safely; becomes a clean no-op in headless/non-Win environments."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._callbacks: dict[int, Callable[[], None]] = {}
        self._registered: set[int] = set()
        self._next_id = 0x4C4D
        self._filter: _WinHotkeyFilter | None = None

    @staticmethod
    def supported() -> bool:
        return sys.platform == "win32" and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"

    def _ensure_filter(self) -> None:
        if self._filter is None and self.supported():
            app = QApplication.instance()
            if app is not None:
                self._filter = _WinHotkeyFilter(self._on_hotkey)
                app.installNativeEventFilter(self._filter)

    def _on_hotkey(self, hotkey_id: int) -> None:
        cb = self._callbacks.get(hotkey_id)
        if cb is not None:
            try:
                cb()
            except Exception:
                pass

    def register(self, spec: str, callback: Callable[[], None]) -> bool:
        """Register one global hotkey. Returns True if OS registration succeeded."""
        if not self.supported():
            return False
        parsed = parse_hotkey(spec)
        if parsed is None:
            return False
        self._ensure_filter()
        mods, vk = parsed
        hid = self._next_id
        self._next_id += 1
        try:
            ok = bool(ctypes.windll.user32.RegisterHotKey(None, hid, mods, vk))
        except Exception:
            return False
        if ok:
            self._registered.add(hid)
            self._callbacks[hid] = callback
        return ok

    def unregister_all(self) -> None:
        if self.supported():
            for hid in list(self._registered):
                try:
                    ctypes.windll.user32.UnregisterHotKey(None, hid)
                except Exception:
                    pass
        self._registered.clear()
        self._callbacks.clear()
        if self._filter is not None:
            app = QApplication.instance()
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._filter)
                except Exception:
                    pass
            self._filter = None
