"""Lazy QtMultimedia audio snippet player for verifying transcript segments."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QTimer, QUrl, Signal


class SegmentAudioPlayer(QObject):
    """Plays short time-bounded slices of a kept local meeting audio file."""

    state_changed = Signal(bool, str)  # (is_playing, label)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._player = None
        self._audio_out = None
        self._current_file: Path | None = None
        self._pending_start_ms = 0
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self.stop)
        self._playing = False
        self._label = ""

    def _ensure_backend(self) -> bool:
        if self._player is not None:
            return True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_out = QAudioOutput(self)
            self._audio_out.setVolume(1.0)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.mediaStatusChanged.connect(self._on_media_status)
            self._player.playbackStateChanged.connect(self._on_playback_state)
            return True
        except Exception:
            self._player = None
            self._audio_out = None
            return False

    def _on_media_status(self, status) -> None:
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            if status in (QMediaPlayer.MediaStatus.LoadedMedia, QMediaPlayer.MediaStatus.BufferedMedia):
                if self._pending_start_ms > 0 and self._player is not None:
                    pos = self._pending_start_ms
                    self._pending_start_ms = 0
                    self._player.setPosition(pos)
            elif status == QMediaPlayer.MediaStatus.EndOfMedia:
                self.stop()
        except Exception:
            pass

    def _on_playback_state(self, state) -> None:
        try:
            from PySide6.QtMultimedia import QMediaPlayer

            if state == QMediaPlayer.PlaybackState.StoppedState and self._playing:
                self._playing = False
                self._stop_timer.stop()
                self.state_changed.emit(False, "")
        except Exception:
            pass

    @property
    def is_playing(self) -> bool:
        return self._playing

    def play_segment(self, audio_path: str | Path, start_s: float, end_s: float, label: str = "") -> bool:
        """Play [start_s - 0.3, end_s + 0.5] from audio_path. Returns True if playback started."""
        path = Path(audio_path)
        if not path.is_file() or not self._ensure_backend():
            return False
        self._stop_timer.stop()
        start_ms = max(0, int((float(start_s) - 0.3) * 1000))
        duration_ms = max(1200, int((max(float(end_s) - float(start_s), 0.5) + 0.8) * 1000))
        if self._current_file != path:
            self._current_file = path
            self._pending_start_ms = start_ms
            self._player.setSource(QUrl.fromLocalFile(str(path)))
        else:
            self._pending_start_ms = 0
            self._player.setPosition(start_ms)
        self._playing = True
        self._label = label
        self._player.play()
        self._stop_timer.start(duration_ms)
        self.state_changed.emit(True, label)
        return True

    def stop(self) -> None:
        self._stop_timer.stop()
        self._pending_start_ms = 0
        was_playing = self._playing
        self._playing = False
        self._label = ""
        if self._player is not None:
            try:
                self._player.stop()
            except Exception:
                pass
        if was_playing:
            self.state_changed.emit(False, "")
