"""Only one copy of the app per Windows user.

Two copies would overwrite each other's settings, and a second start-up clears "orphaned" capture
folders that may belong to a recording in progress. Opening the app again therefore just brings
the running window to the front.
"""

from __future__ import annotations

import ctypes
import getpass
import hashlib
import sys
import time
from typing import Callable

from PySide6.QtCore import QDir, QLockFile, QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket

_SHOW, _ACK = b"show", b"ok"


class SingleInstance(QObject):
    def __init__(self, app_id: str, parent: QObject | None = None) -> None:
        super().__init__(parent)
        user = hashlib.sha1(getpass.getuser().encode("utf-8")).hexdigest()[:10]
        self._name = f"{app_id}-{user}"
        self._lock = QLockFile(QDir.temp().filePath(f"{self._name}.lock"))
        self._lock.setStaleLockTime(0)  # a live owner never expires; a crashed one is detected by its PID
        self._server: QLocalServer | None = None
        self._on_show: Callable[[], bool] | None = None

    def acquire(self, wait_seconds: float = 10.0) -> str:
        """'primary' = go ahead; 'shown' = the running copy came to the front; 'busy' = it did not answer."""
        deadline = time.monotonic() + wait_seconds
        while True:
            if self._lock.tryLock(0):
                self._server = QLocalServer(self)
                self._server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
                self._server.newConnection.connect(self._answer)
                QLocalServer.removeServer(self._name)
                self._server.listen(self._name)
                return "primary"
            if self._ask_to_show():
                return "shown"
            if time.monotonic() > deadline:
                return "busy"
            time.sleep(0.2)  # the other copy is still starting, or on its way out

    def on_show(self, callback: Callable[[], bool]) -> None:
        """Called when the app is opened again; return False while shutting down."""
        self._on_show = callback

    def _ask_to_show(self) -> bool:
        if sys.platform == "win32":
            ctypes.windll.user32.AllowSetForegroundWindow(-1)  # let the running copy take the focus
        sock = QLocalSocket()
        sock.connectToServer(self._name)
        if not sock.waitForConnected(300):
            return False
        sock.write(_SHOW)
        sock.waitForBytesWritten(300)
        return sock.waitForReadyRead(1000) and bytes(sock.readAll().data()) == _ACK

    def _answer(self) -> None:
        while self._server is not None and self._server.hasPendingConnections():
            sock = self._server.nextPendingConnection()
            sock.disconnected.connect(sock.deleteLater)
            sock.readyRead.connect(lambda s=sock: self._handle(s))
            if sock.bytesAvailable():
                self._handle(sock)

    def _handle(self, sock: QLocalSocket) -> None:
        if bytes(sock.readAll().data()) == _SHOW and self._on_show is not None and self._on_show():
            sock.write(_ACK)
            sock.flush()
