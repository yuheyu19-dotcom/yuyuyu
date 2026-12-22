"""Application entry point for Local Meeting Minutes Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app import __app_name__
from app.config import AppConfig
from app.single_instance import SingleInstance
from app.ui.feedback import inform
from app.ui.main_window import MainWindow
from app.ui.styles import apply_theme


def main() -> int:
    # Ensure project root is on sys.path even when launched via VBS/shortcut
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setQuitOnLastWindowClosed(False)
    apply_theme(app)

    if "--self-test" in sys.argv:
        import tempfile
        from unittest.mock import patch

        from PySide6.QtWidgets import QSystemTrayIcon

        import app.config as settings
        from app.exporter import export_to_docx
        from app.ui import main_window as mw

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(settings, "PROJECT_ROOT", Path(tmp)),
            patch.object(mw, "cleanup_orphaned_temp_captures"),
            patch.object(QSystemTrayIcon, "show"),
            patch.object(MainWindow, "_check_llm_async"),
        ):
            cfg = AppConfig(data_dir=str(Path(tmp) / "data"), models_dir=str(Path(tmp) / "models"))
            window = MainWindow(cfg)
            window._demo()
            window._jump(39)
            export_to_docx(window.current_record, Path(tmp) / "test.docx")
            if window.task_list.count() != 2 or not window.transcript_view.extraSelections():
                return 1
            window._prepare_new_session()
            window.home.research.click()
            window.home.demo.click()
            window.right_tabs.setCurrentIndex(3)
            if not window.current_record.is_research or window.quotes.count() != 3:
                return 3
            window._open_quote(window.quotes.item(1))
            export_to_docx(window.current_record, Path(tmp) / "科研组会.docx")
            if "--test-audio" in sys.argv:
                cfg.models_dir = sys.argv[sys.argv.index("--test-audio") + 1]
                from app.transcriber import OfflineMeetingTranscriber

                segs, _, _ = OfflineMeetingTranscriber(cfg).transcribe_single_file(
                    sys.argv[sys.argv.index("--test-audio") + 2]
                )
                if not segs:
                    return 2
            return 0 if window.task_list.count() == 2 and window.transcript_view.extraSelections() else 1

    # Must come first: creating the window clears leftover recordings and loads shared settings
    instance = SingleInstance("local-meeting-minutes")
    state = instance.acquire()
    if state != "primary":
        if state == "busy":
            inform(None, "程序已经打开了", "它正在忙，暂时没有响应。请看右下角托盘里的图标，稍等一会儿再试。")
        return 0

    config = AppConfig.load()
    if config.dark_mode:
        apply_theme(app, True)
    window = MainWindow(config)
    instance.on_show(window.bring_to_front)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
