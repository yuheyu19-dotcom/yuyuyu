"""Exercise the real Qt views with private, temporary data only."""

import os
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from docx import Document
from PySide6.QtCore import QPoint, Qt, QUrl
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QLabel, QSystemTrayIcon

from app import config as settings
from app.audio_recorder import RecordingResult
from app.review import demo_meeting
from app.summarizer import LocalSummarizer
from app.ui.main_window import MainWindow
from app.ui.review import Library
from app.ui.styles import apply_theme
from app.ui.widgets import SpeakerRenameDialog


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        ctx = ExitStack()
        self.addCleanup(ctx.close)
        self.root = Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        ctx.enter_context(patch.object(settings, "PROJECT_ROOT", self.root))
        ctx.enter_context(patch("app.ui.main_window.cleanup_orphaned_temp_captures"))
        ctx.enter_context(patch.object(QSystemTrayIcon, "show"))
        ctx.enter_context(patch.object(MainWindow, "_check_llm_async"))
        ctx.enter_context(patch.object(settings.AppConfig, "save"))
        ctx.enter_context(patch("app.ui.main_window.inform"))
        ctx.enter_context(patch("app.ui.review.inform"))
        cfg = settings.AppConfig(data_dir=str(self.root / "data"), models_dir=str(self.root / "models"))
        self.w = MainWindow(cfg)
        self.w.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.w.resize(1080, 680)
        self.w.show()
        self.app.processEvents()
        self.w.home.demo.click()
        self.app.processEvents()
        self.r = self.w.current_record
        self.w.toast.hide()

    def tearDown(self):
        self.w._checkpoint.stop()
        self.w._auto_edit.stop()
        self.w.ui_timer.stop()
        self.w.mini.hide()
        self.w.mini.deleteLater()
        self.w.hide()
        self.w.deleteLater()
        self.app.processEvents()

    def test_real_timestamp_link_and_task_jump(self):
        w = self.w
        self.assertIn("stamp:39", w.minutes_preview.document().toHtml())
        self.assertIn("segment:3", w.transcript_view.document().toHtml())
        w.minutes_preview.anchorClicked.emit(QUrl("stamp:39"))
        highlights = w.transcript_view.extraSelections()
        self.assertIn("周五前发给大家", highlights[0].cursor.selectedText())
        self.r.qa_history = [dict(role="assistant", content="👉 小林 [00:39]，我 [00:52]")]
        w._render_qa_history(self.r)
        self.assertIn("stamp:52", w.qa_view.document().toHtml())
        w.right_tabs.setCurrentIndex(2)
        w.task_list.setCurrentRow(1)
        w._task_source()
        highlights = w.transcript_view.extraSelections()
        self.assertIn("我周一", highlights[0].cursor.selectedText())

    def test_task_completed_and_library(self):
        w = self.w
        w.right_tabs.setCurrentIndex(2)
        w.task_list.item(0).setCheckState(Qt.Checked)
        w._prepare_new_session()
        w._open_meeting(self.r.meeting_id)
        self.assertEqual(w.task_list.item(0).checkState(), Qt.Checked)
        dlg = Library(w)
        dlg.mode.setCurrentIndex(1)
        self.assertEqual(dlg.lst.count(), 1)
        self.assertIn("汇总", dlg.lst.item(0).text())
        dlg.deleteLater()

    def test_search_non_title(self):
        w = self.w
        w._prepare_new_session()
        w.search_edit.setText("随机种子")
        self.assertFalse(w.history_list.item(1).isHidden())
        w._open_meeting(self.r.meeting_id)
        self.assertEqual(w.transcript_view.textCursor().selectedText(), "随机种子")
        w.search_edit.setText("完全没提到的词")
        self.assertTrue(w.history_list.item(1).isHidden())

    def test_saved_edits_and_restore(self):
        w = self.w
        old = self.r.minutes_markdown
        w.edit_toggle_btn.click()
        w.minutes_editor.setPlainText("今天暂缓。")
        w._flush_edit()
        self.assertEqual(w.storage.load_meeting(self.r.meeting_id).minutes_markdown, "今天暂缓。")
        w._prepare_new_session()
        w._open_meeting(self.r.meeting_id)
        with patch("app.ui.review.form", return_value=True):
            w._version()
        self.assertEqual(w.current_record.minutes_markdown, old)
        self.assertEqual(w.current_record.versions[-1]["md"], "今天暂缓。")

    def test_edit_one_turn_and_split(self):
        def choose(parent, title, rows):
            combo, editor, split = [field for _, field in rows]
            combo.setCurrentText("小明")
            editor.setPlainText("✅先检查数据。再做实验。")
            cursor = editor.textCursor()
            cursor.setPosition(7)
            editor.setTextCursor(cursor)
            split.setChecked(True)
            return True

        w = self.w
        with patch("app.ui.review.form", side_effect=choose):
            w._follow_link(QUrl("segment:2"))
        segs = w.storage.load_meeting(self.r.meeting_id).segments
        self.assertEqual(len(segs), 7)
        self.assertEqual(segs[2].text, "✅先检查数据。")
        self.assertEqual(segs[3].speaker, "小明")
        self.assertEqual(segs[2].end, segs[3].start)
        self.assertEqual(segs[0].speaker, "王老师")

    def test_voiceprint_is_opt_in(self):
        dialog = SpeakerRenameDialog(
            ["我", "发言人A"], {}, available_embeddings={"我": [1.0], "发言人A": [1.0]}, parent=self.w
        )
        dialog._edits["我"].setText("小张")
        self.assertEqual(dialog.get_enroll_targets(), {})
        self.assertFalse(dialog.should_replace_in_minutes())
        dialog.deleteLater()

    def test_export_privacy(self):
        w = self.w
        w.task_list.item(0).setCheckState(Qt.Checked)
        for full in (False, True):

            def choose(parent, title, rows, ok):
                self.assertFalse(rows[-1][1].isChecked())
                rows[-1][1].setChecked(full)
                rows[1][1].setChecked(full)
                return True

            for method, ext in [(w._export_word, "docx"), (w._export_markdown, "md")]:
                target = self.root / ("out." + ext)
                with (
                    patch("app.ui.main_window.form", side_effect=choose),
                    patch.object(QFileDialog, "getSaveFileName", return_value=(str(target), "")),
                ):
                    method()
                output = target.read_text(encoding="utf8") if ext == "md" else Document(target).element.xml
                self.assertEqual("我周一把结果" in output, full)
                self.assertEqual("跟进清单" in output, full)
                self.assertNotIn("跟进清单", self.r.minutes_markdown)

    def _recording(self):
        w = self.w
        w._prepare_new_session()
        w.recorder = Mock(is_recording=True, is_paused=False)
        w.recorder.elapsed_seconds.return_value = 41.2
        w._live = Mock()
        w._live.segments.return_value = demo_meeting().segments[:3]
        w._started_at = "2026-11-03 15:07:03"
        w.live.begin("模拟中断", "dual", "线上会议", "我")
        w._mark()
        return w._draft.meeting_id

    def test_draft_recovery(self):
        w = self.w
        mid = self._recording()
        # Simulate a clean re-open without any recorder state.
        w.recorder.is_recording = False
        w._draft = None
        w._live = None
        w._reload_history()
        w._open_meeting(mid)
        self.assertTrue(w.current_record.draft)
        self.assertEqual(w.current_record.markers, [41])
        self.assertEqual(len(w.current_record.segments), 3)
        w._recover(w.current_record)
        self.assertFalse(w.storage.load_meeting(mid).draft)
        self.assertFalse(list(self.root.rglob("*.wav")))

    def test_finish_recording_reuses_draft(self):
        w = self.w
        mid = self._recording()
        w.recorder.stop.return_value = RecordingResult("", "", "", 41.2, "dual")
        with patch.object(w, "_launch_transcribe_worker"):
            w._stop_recording_and_process()
        self.assertEqual(w.current_record.meeting_id, mid)
        self.assertEqual(w.current_record.markers, [41])
        self.assertFalse(w.current_record.draft)
        self.assertEqual(len(w.storage.list_meetings()), 2)

    def test_library_sends_only_explicit_selection(self):
        w = self.w
        other = demo_meeting()
        other.title = "未选中的保密项目"
        other.meeting_id = "private"
        w.storage.save_meeting(other)
        dlg = Library(w)
        i = next(i for i, row in enumerate(dlg.records) if row.meeting_id == self.r.meeting_id)
        dlg.lst.item(i).setCheckState(Qt.Checked)
        dlg.query.setText("讨论了什么？")
        with patch.object(LocalSummarizer, "_stream_messages", return_value="第一场 [00:39]") as stream:
            dlg.ask()
            deadline = time.monotonic() + 5
            while dlg.worker and time.monotonic() < deadline:
                QTest.qWait(20)
            self.assertIsNone(dlg.worker)
            self.assertEqual(stream.call_count, 1)
            self.assertIn(self.r.title, str(stream.call_args))
            self.assertNotIn(other.title, str(stream.call_args))
            self.assertIn("第一场", dlg.answer.toPlainText())
        dlg.deleteLater()

    def test_cloud_library_does_not_send_without_consent(self):
        self.w.config.llm_provider = "openai_compatible"
        dlg = Library(self.w)
        dlg.lst.item(0).setCheckState(Qt.Checked)
        dlg.query.setText("今天有什么决定？")
        with (
            patch("app.ui.review.confirm", return_value=False),
            patch.object(LocalSummarizer, "_stream_messages") as stream,
        ):
            dlg.ask()
            self.assertIsNone(dlg.worker)
            stream.assert_not_called()
        dlg.deleteLater()

    def test_library_clickable_sources(self):
        dlg = Library(self.w)
        dlg.cited = [self.r]
        dlg.show_answer("小林负责整理 [1@00:39] <a href='file:///x'>外部内容</a>")
        self.assertIn("source:0/39", dlg.answer.toHtml())
        self.assertNotIn('href="file:', dlg.answer.toHtml())
        dlg.open_source(QUrl("source:4/39"))
        self.assertIsNone(dlg.selected)
        dlg.open_source(QUrl("source:0/39"))
        self.assertEqual(dlg.selected, self.r.meeting_id)
        self.assertEqual(dlg.when, 39)
        dlg.deleteLater()

    def test_history_edit_when_switching(self):
        w = self.w
        r = self.r
        w.edit_toggle_btn.click()
        w.minutes_editor.setPlainText("第一场独有内容")
        w._demo()
        self.assertNotEqual(r.meeting_id, w.current_record.meeting_id)
        self.assertNotIn("第一场独有内容", w.current_record.minutes_markdown)
        self.assertEqual(w.storage.load_meeting(r.meeting_id).minutes_markdown, "第一场独有内容")

    def test_collapsed_sidebar_always_has_a_way_back(self):
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QShortcut
        from PySide6.QtTest import QTest

        w = self.w
        w.setAttribute(Qt.WA_DontShowOnScreen, True)
        w.show()
        self.assertFalse(w.rail.isVisible())

        def collapse():
            w.collapse_btn.click()
            self.app.processEvents()
            self.assertFalse(w.sidebar.isVisible())
            self.assertTrue(w.rail.isVisible())
            self.assertTrue(w.expand_btn.isVisible())
            self.assertGreaterEqual(min(w.expand_btn.width(), w.expand_btn.height()), 32)

        def opened():
            self.app.processEvents()
            self.assertTrue(w.sidebar.isVisible())
            self.assertFalse(w.rail.isVisible())

        collapse()
        QTest.mouseClick(w.expand_btn, Qt.LeftButton)
        opened()
        collapse()  # clicking anywhere empty on the strip works too
        QTest.mouseClick(w.rail, Qt.LeftButton, Qt.NoModifier, QPoint(w.rail.width() // 2, w.rail.height() // 2))
        opened()
        collapse()
        keys = [s for s in w.findChildren(QShortcut) if s.key().toString() == "Ctrl+B"]
        self.assertEqual(len(keys), 1)
        keys[0].activated.emit()
        opened()

    def test_tab_switch_follows_the_pages(self):
        w = self.w
        tabs = w.right_tabs
        for i in range(3):
            tabs.setCurrentIndex(i)
            self.assertTrue(tabs.switch.button(i).isChecked())
        tabs.switch.button(0).click()
        self.assertEqual(tabs.currentIndex(), 0)

    def test_narrow_toolbar_folds_labels_instead_of_clipping(self):
        w = self.w
        w.setAttribute(Qt.WA_DontShowOnScreen, True)
        w.show()
        bar = w.doc_toolbar
        w.right_tabs.setCurrentIndex(0)
        bar.resize(900, bar.height())
        bar.fit()
        self.assertFalse(w.edit_toggle_btn.property("compact"))
        w.right_tabs.setTabVisible(3, True)  # the widest case: a research meeting has a fourth tab
        narrow = w.doc_toolbar.parentWidget().minimumWidth()
        bar.resize(narrow, bar.height())
        bar.fit()
        self.assertLessEqual(bar.row.sizeHint().width(), narrow)
        self.assertTrue(w.edit_toggle_btn.property("compact"))
        self.assertTrue(w.edit_toggle_btn.text())  # callers still read the label
        self.assertTrue(w.edit_toggle_btn.toolTip())

    def test_start_page_opens_meetings_and_open_tasks(self):
        from app.ui.pages import MeetingRow

        w = self.w
        w._prepare_new_session()
        w._reload_history()
        self.assertFalse(w.home.shelf.isHidden())
        self.assertIn(self.r.title, w.home.caption.text())
        recent = w.home._recent.itemAt(0).widget()
        todo = w.home._open_tasks.itemAt(0).widget()
        self.assertIsInstance(recent, MeetingRow)
        self.assertIsInstance(todo, MeetingRow)
        todo.click()
        self.assertEqual(w.current_record.meeting_id, self.r.meeting_id)
        self.assertEqual(w.right_tabs.currentIndex(), 2)
        w._prepare_new_session()
        recent.click()
        self.assertIs(w.pages.currentWidget(), w.meeting_page)
        self.assertEqual(w.right_tabs.currentIndex(), 0)

    def test_pages_keep_clear_of_the_floating_sidebar(self):
        w = self.w
        w.setAttribute(Qt.WA_DontShowOnScreen, True)
        w.show()
        self.app.processEvents()
        left = lambda: w.transcript_view.mapTo(w, QPoint(0, 0)).x()
        self.assertGreaterEqual(left(), w.sidebar.geometry().right())
        w._toggle_side()
        self.app.processEvents()
        self.assertGreaterEqual(left(), w.rail.geometry().right())
        self.assertLess(left(), w.sidebar.width())
        w._toggle_side()

    def test_picture_and_avatars_share_one_color_per_person(self):
        from app.ui import art
        from app.ui.components import speaker_colors
        from app.ui.styles import SPEAKER_COLORS

        spans = art.talk_spans(self.r.segments)
        colors = speaker_colors(self.r)
        for seg, (voice, start, end) in zip(sorted(self.r.segments, key=lambda s: s.start), spans):
            self.assertEqual(colors[seg.speaker], SPEAKER_COLORS[voice])
            self.assertLess(start, end)
        self.assertEqual(art.cover(spans, 48).size().width(), 48)
        self.assertEqual(art.talk_spans([]), ())

    def test_picture_stays_still_without_a_graphics_card(self):
        picture = self.w.home.art
        self.w._prepare_new_session()
        self.assertIsNone(picture.stage)
        for _ in range(400):
            if picture._shown is not None:
                break
            self.app.processEvents()
            time.sleep(.02)  # unlike QTest.qWait this lets the painting thread run
        self.assertIsNotNone(picture._shown)

    def test_picture_moves_only_while_it_is_looked_at(self):
        from app.ui import art, stage

        spans = art.talk_spans(self.r.segments)
        grains, presence, each = art.grains(spans, 3000)
        self.assertEqual(grains.shape[1], 8)
        self.assertEqual({int(v) for v in grains[:, 4]}, {v for v, _, _ in spans})
        self.assertGreater(each, 100)
        self.assertTrue(all(stage._shader(name).isValid() for name in stage.PACK))

        picture = stage.Stage()
        with patch.object(stage.Stage, "_moving", return_value=True):
            picture._wake()
            self.assertTrue(picture._timer.isActive())
            QTest.qWait(200)
        moved = picture._clock
        self.assertGreater(moved, 0)
        QTest.qWait(900)  # nobody looks: it drifts to a halt and stops asking for frames
        self.assertFalse(picture._timer.isActive())
        rested = picture._clock
        QTest.qWait(100)
        self.assertEqual(picture._clock, rested)
        picture.deleteLater()

    def test_settings_lead_to_the_engines(self):
        from PySide6.QtWidgets import QPushButton

        from app.ui.widgets import SettingsDialog

        opened = []
        state = QLabel("待下载")
        state.setObjectName("NavWarn")

        def visit():
            opened.append(True)
            state.setText("已就绪")
            state.setObjectName("NavOk")

        with patch("app.ui.widgets.list_audio_devices", return_value=([], [], -1, -1)):
            dlg = SettingsDialog(self.w.config, self.w, (("离线语音模型", "说明", state, visit),))
        next(b for b in dlg.findChildren(QPushButton) if b.text() == "去配置").click()
        self.assertTrue(opened)
        self.assertTrue([x for x in dlg.findChildren(QLabel) if x.text() == "已就绪"])
        dlg.deleteLater()

    def test_mini_captions_and_sidebar(self):
        from app.live_transcriber import LiveUtterance

        w = self.w
        w._toggle_side()
        self.assertTrue(w.sidebar.isHidden())
        self.assertFalse(w.expand_btn.isHidden())
        w._focus_search()
        self.assertFalse(w.sidebar.isHidden())
        self._recording()
        w.live.captions.apply(LiveUtterance(1, "mic", 0, 1, "我", "实时字幕", True))
        w.live.captions.apply(LiveUtterance(2, "mic", 1, 2, "我", "正在听", False))
        self.assertIn("实时字幕正在听", w.live.captions.latest())
        w.mini.setAttribute(Qt.WA_DontShowOnScreen, True)
        w._float()
        self.assertIn("正在听", w.mini_text.text())
        w._reset_recording_ui()
        self.assertTrue(w.mini.isHidden())

    def test_theme_and_settings(self):
        from app.ui.widgets import SettingsDialog

        w = self.w
        w._prepare_new_session()
        w._theme()
        self.assertTrue(w.config.dark_mode)
        w._theme()
        self.assertFalse(w.config.dark_mode)
        with patch("app.ui.widgets.list_audio_devices", return_value=([], [], -1, -1)):
            dlg = SettingsDialog(w.config, w)
            self.assertTrue(dlg.expand_cb.isChecked())
            dlg.expand_cb.setChecked(False)
            dlg.save_form()
            self.assertFalse(w.config.expand_local_search)
            dlg.deleteLater()

    def test_meter_opens_only_on_click_and_does_not_record(self):
        import numpy as np

        from app.models import AudioDeviceInfo
        from app.ui.devices import DeviceCheck

        fake = Mock()
        streams = []

        def open_stream(**kw):
            result = Mock()
            streams.append(result)
            data = (np.ones(1024, dtype=np.int16) * 4000).tobytes()
            kw["stream_callback"](data, 1024, None, 0)
            return result

        fake.open.side_effect = open_stream
        mic = AudioDeviceInfo(0, "内置麦克风", False, 1, 16000)
        computer = AudioDeviceInfo(1, "电脑声音", True, 2, 48000)
        with (
            patch("app.ui.devices.list_audio_devices", return_value=([mic], [computer], 0, 1)),
            patch("app.ui.devices.audio.PyAudio", return_value=fake),
        ):
            dlg = DeviceCheck(self.w)
            fake.open.assert_not_called()
            dlg.test.click()
            dlg.update_levels()
            self.assertEqual(len(streams), 2)
            self.assertTrue(all(meter.value() > 0 for _, _, _, meter, _ in dlg.controls))
            dlg.deadline = 0
            dlg.update_levels()
            self.assertFalse(dlg._timer.isActive())
            fake.terminate.assert_called_once()
            self.assertTrue(all(s.close.called for s in streams))
            self.assertFalse(list(self.root.rglob("*.wav")))
            self.assertTrue(all(cb.isEnabled() for _, cb, _, _, _ in dlg.controls))
            dlg.deleteLater()

    def test_toggle_with_mouse(self):
        from PySide6.QtCore import QPoint

        w = self.w
        w.right_tabs.setCurrentIndex(2)
        self.app.processEvents()
        item = w.task_list.item(0)
        rect = w.task_list.visualItemRect(item)
        QTest.mouseClick(
            w.task_list.viewport(), Qt.LeftButton, Qt.NoModifier, QPoint(rect.x() + 19, rect.center().y())
        )
        self.assertEqual(item.checkState(), Qt.Checked)
        self.assertTrue(w.storage.load_meeting(self.r.meeting_id).tasks[0]["done"])

    def test_automatic_save_after_edit_pause(self):
        w = self.w
        w._auto_edit.setInterval(10)
        w.edit_toggle_btn.click()
        w.minutes_editor.setPlainText("新会议结论")
        QTest.qWait(80)
        self.assertEqual(w.storage.load_meeting(self.r.meeting_id).minutes_markdown, "新会议结论")
        self.assertIn("已保存", w.save_info.text())

    def test_automatic_checkpoint(self):
        w = self.w
        mid = self._recording()
        w._live.segments.return_value = demo_meeting().segments[:5]
        w._checkpoint.start(20)
        QTest.qWait(100)
        w._checkpoint.stop()
        self.assertEqual(len(w.storage.load_meeting(mid).segments), 5)
        self.assertFalse(list(self.root.rglob("*.wav")))

    def test_history_cache_refresh_and_removed_folder(self):
        w = self.w
        r = self.r
        with patch.object(w.storage, "load_meeting", wraps=w.storage.load_meeting) as load:
            w._reload_history()
            self.assertEqual(load.call_count, 0)
            r.title = "修改后的标题"
            w.storage.save_meeting(r)
            load.reset_mock()
            w._reload_history()
            self.assertEqual(load.call_count, 1)
            self.assertIn("修改后的标题", w.history_list.item(1).text())
            w._prepare_new_session()
            w.storage.delete_meeting(r.meeting_id)
            w._reload_history()
            self.assertFalse(w._search_index)
            self.assertFalse(w._history_cache)

    def test_real_qt_click_on_minutes_citation(self):
        w = self.w
        view = w.minutes_preview
        cursor = view.document().find("[00:39]")
        self.assertFalse(cursor.isNull())
        view.setTextCursor(cursor)
        view.ensureCursorVisible()
        self.app.processEvents()
        pos = view.cursorRect(cursor).center()
        from PySide6.QtCore import QPoint

        point = pos - QPoint(6, 0)
        self.assertEqual(view.anchorAt(point), "stamp:39")
        QTest.mouseClick(view.viewport(), Qt.LeftButton, Qt.NoModifier, point)
        self.app.processEvents()
        selection = w.transcript_view.extraSelections()
        self.assertIn("周五前发给大家", selection[0].cursor.selectedText())

    def test_temporarily_unwritable_folder_keeps_unsaved_edits(self):
        w = self.w
        r = self.r
        with patch.object(w.storage, "save_meeting", side_effect=PermissionError("locked")):
            w.edit_toggle_btn.click()
            w.minutes_editor.setPlainText("这段是修改后的文字")
            w._flush_edit()
            self.assertFalse(w.save_warning.isHidden())
            w._prepare_new_session()
            w._open_meeting(r.meeting_id)
            self.assertEqual(w.current_record.minutes_markdown, "这段是修改后的文字")
            self.assertFalse(w._retry_pending())
        self.assertTrue(w._retry_pending())
        self.assertTrue(w.save_warning.isHidden())
        self.assertEqual(w.storage.load_meeting(r.meeting_id).minutes_markdown, "这段是修改后的文字")
        self.assertEqual(
            (w.storage.meeting_dir(r.meeting_id) / "minutes.md").read_text(encoding="utf8"),
            "这段是修改后的文字",
        )

    def test_shutdown_requires_confirm_without_tray(self):
        w = self.w
        self._recording()
        w.config.minimize_to_tray = False
        with (
            patch("app.ui.main_window.confirm", return_value=False),
            patch.object(w, "_discard_active_capture") as discard,
        ):
            self.assertFalse(w.close())
            discard.assert_not_called()
            self.assertFalse(w._quitting)

    def test_transcription_cancel_keeps_confirmed_text(self):
        w = self.w
        r = self.r
        confirmed = r.format_transcript_text()
        w._busy_record = r
        w._on_transcribe_failed(r, "用户取消")
        self.assertEqual(w.storage.load_meeting(r.meeting_id).format_transcript_text(), confirmed)
        self.assertIsNone(w._busy_record)

    def test_cloud_single_meeting_requires_consent_before_text(self):
        w, r = self.w, self.r
        w.config.llm_provider = "openai_compatible"
        w.qa_input.setText("谁来负责？")
        saved = r.minutes_markdown
        with (
            patch("app.ui.review.confirm", return_value=False) as ask,
            patch.object(w, "_verify_llm_ready", return_value=(True, "")),
            patch("app.ui.main_window._SummarizeWorker") as summary,
            patch("app.ui.main_window._AskMeetingWorker") as qa,
        ):
            w._start_summarize(r, fallback_if_unavailable=True)
            w._run_minutes_worker(r, "精简纪要")
            w._ask_question(w.qa_input.text())
            self.assertEqual(ask.call_count, 3)
            self.assertIn("api.deepseek.com", ask.call_args.args[2])
            summary.assert_not_called()
            qa.assert_not_called()
            self.assertEqual(w.qa_input.text(), "谁来负责？")
            self.assertEqual(r.minutes_markdown, saved)
            self.assertFalse(w._is_processing())

    def test_consent_tied_to_meeting_endpoint_and_model(self):
        w, r = self.w, self.r
        with patch("app.ui.review.confirm", return_value=True) as ask:
            self.assertTrue(w._allow_meeting_text(r))
            ask.assert_not_called()
            w.config.ollama_base_url = "http://remote.example:11434"
            self.assertTrue(w._allow_meeting_text(r))
            self.assertTrue(w._allow_meeting_text(r))
            self.assertEqual(ask.call_count, 1)
            w.config.ollama_model = "other"
            w._allow_meeting_text(r)
            w.config.ollama_base_url = "http://other.example:11434"
            w._allow_meeting_text(r)
            w._allow_meeting_text(demo_meeting())
            self.assertEqual(ask.call_count, 4)

    def test_markers_follow_final_text(self):
        w, r = self.w, self.r
        r.segments[3].text = "这是最终校对的文字。"
        w._render_transcript(r)
        self.assertIn("最终校对", w.marker_list.item(0).text())

    def test_manual_task_source_persistence(self):
        w, r = self.w, self.r
        attempts = iter(["错误", "23:50", "00:52"])

        def edit(parent, title, rows):
            rows[0][1].setText("整理图表")
            rows[1][1].setText("我")
            rows[3][1].setText(next(attempts))
            return True

        with patch("app.ui.review.form", side_effect=edit), patch("app.ui.review.inform") as msg:
            w._task_form(-1)
            self.assertEqual(msg.call_count, 2)
        self.assertEqual(w.storage.load_meeting(r.meeting_id).tasks[-1]["time"], 52)
        w._task_source()
        highlights = w.transcript_view.extraSelections()
        self.assertIn("我周一", highlights[0].cursor.selectedText())

    def test_task_dialog_keeps_input_when_time_needs_fix(self):
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QLineEdit

        seen = []

        def enter_time():
            dlg = self.app.activeModalWidget()
            if not dlg:
                return
            fields = dlg.findChildren(QLineEdit)
            if len(fields) != 4 or len(seen) >= 2:
                dlg.reject()
                return
            seen.append(fields[0].text())
            if len(seen) == 1:
                fields[0].setText("确认对照组")
                fields[3].setText("00:85")
                QTimer.singleShot(35, enter_time)
            else:
                fields[3].setText("00:39")
            dlg.accept()

        QTimer.singleShot(30, enter_time)
        self.w._task_form(-1)
        self.assertEqual(seen, ["", "确认对照组"])
        self.assertEqual(self.r.tasks[-1]["time"], 39)

    def _lab(self):
        self.w._prepare_new_session()
        self.w.home.research.click()
        self.w.home.demo.click()
        self.w.toast.hide()
        self.app.processEvents()
        return self.w.current_record

    def test_group_home_sample_search_and_back(self):
        w = self.w
        group = self._lab()
        self.assertEqual(group.template_id, "research")
        self.assertTrue(w.right_tabs.isTabVisible(3))
        self.assertEqual(w.qa_chips[0].text(), "导师意见")
        self.assertIn("· 导师", w.transcript_view.toPlainText())
        self.assertGreaterEqual(w.home.project.findText(group.project), 0)
        w.search_edit.setText(group.project)
        self.assertFalse(w.history_list.currentItem().isHidden())
        w.search_edit.clear()
        w._open_meeting(self.r.meeting_id)
        self.assertFalse(w.current_record.is_research)
        self.assertFalse(w.right_tabs.isTabVisible(3))
        self.assertEqual(w.qa_chips[0].text(), "待办和负责人")
        w._prepare_new_session()
        w.home.normal.click()
        self.assertTrue(w.home.project_row.isHidden())
        self.assertEqual(w._session_fields(), {"template_id": "standard"})

    def test_group_import_and_checkpoint(self):
        w = self.w
        w._prepare_new_session()
        w.home.research.click()
        w.home.project.setEditText("测试项目 A")
        f = self.root / "研究一.wav"
        f.write_bytes(b"fake")
        with (
            patch.object(w, "_ensure_models_before_transcribe", return_value=True),
            patch.object(w, "_launch_transcribe_worker") as launch,
        ):
            w._import_audio_file(f)
        r = launch.call_args.kwargs["record"]
        self.assertTrue(r.is_research)
        self.assertEqual(self.w.storage.load_meeting(r.meeting_id).project, "测试项目 A")
        self.assertEqual(r.source_mode, "import")
        w.home.project.setEditText("中断前的课题")
        mid = self._recording()
        draft = w.storage.load_meeting(mid)
        self.assertTrue(draft.is_research)
        self.assertEqual(draft.project, "中断前的课题")
        w.recorder.stop.return_value = RecordingResult("", "", "", 41.2, "dual")
        with patch.object(w, "_launch_transcribe_worker"):
            w._stop_recording_and_process()
        self.assertTrue(w.current_record.is_research)
        self.assertEqual(w.current_record.project, "中断前的课题")

    def test_group_source_filter_real_click_and_task(self):
        w = self.w
        r = self._lab()
        w.right_tabs.setCurrentIndex(3)
        self.app.processEvents()
        self.assertEqual(w.quotes.count(), 3)
        w.quote_search.setText("图 3")
        self.assertEqual(w.quotes.count(), 1)
        rect = w.quotes.visualItemRect(w.quotes.item(0))
        QTest.mouseClick(w.quotes.viewport(), Qt.LeftButton, pos=rect.center())
        sel = w.transcript_view.extraSelections()
        self.assertIn("样本数量", sel[0].cursor.selectedText())

        def choose(parent, title, rows):
            self.assertEqual(rows[3][1].text(), "01:00")
            self.assertIn("图 3", rows[0][1].text())
            self.assertNotEqual(rows[1][1].text(), "王老师")
            rows[1][1].setText("我")
            rows[2][1].setText("周四")
            return True

        with patch("app.ui.review.form", side_effect=choose):
            w.quote_task.click()
        self.assertEqual(w.right_tabs.currentIndex(), 2)
        self.assertEqual(w.storage.load_meeting(r.meeting_id).tasks[-1]["time"], 60)
        w.right_tabs.setCurrentIndex(3)
        w.quote_task.click()
        self.assertEqual(len(r.tasks), 3)
        self.assertEqual(w.task_list.currentRow(), 2)
        w.right_tabs.setCurrentIndex(3)
        w.quote_search.clear()
        w.quote_mode.setCurrentIndex(1)
        self.assertEqual(w.quotes.count(), 2)
        w.quote_mode.setCurrentIndex(2)
        self.assertEqual(w.quotes.count(), 8)

    def test_group_settings_change_advisor_restore_and_cancel(self):
        from PySide6.QtCore import QTimer

        w = self.w
        r = self._lab()
        original = r.minutes_markdown
        before = r.tasks.copy()

        def apply():
            d = self.app.activeModalWidget()
            if not d:
                return
            d.project.setText("新课题")
            for i in range(d.speakers.count()):
                item = d.speakers.item(i)
                item.setCheckState(Qt.Checked if item.data(Qt.UserRole) == "小林" else Qt.Unchecked)
            d.ok.click()

        QTimer.singleShot(45, apply)
        w.research_btn.click()
        self.assertEqual(r.project, "新课题")
        self.assertEqual(r.advisors, ["小林"])
        self.assertEqual(r.tasks, before)
        self.assertIn("0.84", r.minutes_markdown.split("## 2.")[1].split("## 3.")[0])
        self.assertEqual(w.storage.load_meeting(r.meeting_id).advisors, ["小林"])
        QTimer.singleShot(45, lambda: self.app.activeModalWidget().reject())
        w.research_btn.click()
        self.assertEqual(r.project, "新课题")
        with patch("app.ui.review.form", return_value=True):
            w._version()
        self.assertEqual(r.minutes_markdown, original)
        self.assertEqual(r.advisors, ["王老师"])
        self.assertEqual(r.project, "低照度图像增强")

    def test_convert_existing_meeting_local_no_model_and_restore(self):
        from PySide6.QtCore import QTimer

        w = self.w
        original = self.r.minutes_markdown

        def choose():
            d = self.app.activeModalWidget()
            d.action.setCurrentIndex(d.action.findData("local"))
            d.project.setText("从历史转换")
            d.speakers.item(0).setCheckState(Qt.Checked)
            d.ok.click()

        with patch.object(w, "_verify_llm_ready") as check:
            QTimer.singleShot(45, choose)
            w._template_acts["research"].trigger()
            check.assert_not_called()
        self.assertTrue(self.r.is_research)
        self.assertEqual(self.r.project, "从历史转换")
        self.assertIn("导师意见", self.r.minutes_markdown)
        self.assertFalse(w.home.research.isChecked())
        self.assertEqual(self.r.versions[-1]["md"], original)
        with patch("app.ui.review.form", return_value=True):
            w._version()
        self.assertFalse(self.r.is_research)
        self.assertFalse(w.right_tabs.isTabVisible(3))

    def test_group_model_failure_and_declined_consent_do_not_change_old_minutes(self):
        from dataclasses import replace

        w = self.w
        w.config.llm_provider = "openai_compatible"
        original = self.r.to_dict()
        proposed = replace(self.r, template_id="research", project="待确认", advisors=["王老师"])
        with (
            patch("app.ui.review.confirm", return_value=False),
            patch.object(w, "_verify_llm_ready", return_value=(True, "")),
            patch("app.ui.main_window._SummarizeWorker") as make,
        ):
            w._start_summarize(self.r, profile=proposed)
            make.assert_not_called()
        self.assertEqual(self.r.to_dict(), original)
        w._on_summary_failed(self.r, "取消")
        self.assertEqual(self.r.to_dict(), original)
        with patch("app.ui.review.confirm", return_value=True) as ask:
            w._allow_meeting_text(self.r)
            w._allow_meeting_text(proposed)
            self.assertEqual(ask.call_count, 2)

    def test_group_model_report_shows_after_worker_and_no_default_leak(self):
        from dataclasses import replace

        w = self.w
        new = replace(self.r, template_id="research", project="组会", advisors=["王老师"])
        with (
            patch.object(w, "_verify_llm_ready", return_value=(True, "")),
            patch.object(LocalSummarizer, "_stream_messages", return_value="[]"),
        ):
            w._start_summarize(self.r, profile=new)
            deadline = time.monotonic() + 8
            while w._is_processing() and time.monotonic() < deadline:
                QTest.qWait(20)
        self.assertFalse(w._is_processing())
        self.assertEqual(w.current_record.project, "组会")
        self.assertTrue(w.research_btn.isVisible())
        self.assertTrue(w.right_tabs.isTabVisible(3))
        self.assertIn("导师意见", w.minutes_preview.toPlainText())
        self.assertEqual(w._session_fields()["template_id"], "standard")

    def test_group_qa_needs_mentor_and_model_offline_fallback(self):
        w = self.w
        r = self._lab()
        r.advisors = []
        r.minutes_markdown = ""
        w._render_transcript(r)
        with patch.object(w, "_verify_llm_ready", return_value=(False, "未连接")) as check:
            w.qa_chips[0].click()
            check.assert_not_called()
            w._start_summarize(r, True)
            self.assertIn("尚未指定导师", r.minutes_markdown)
        self.assertEqual(w.research_btn.text(), "指定导师")
        w.right_tabs.setCurrentIndex(3)
        self.assertEqual(w.quotes.count(), 0)
        self.assertTrue(w.choose_advisor.isVisible())
        self.assertFalse(w.quote_task.isEnabled())

    def test_prior_group_action_opens_only_matching_topic(self):
        from PySide6.QtCore import QTimer
        from app import research as lab

        w = self.w
        current = self._lab()
        old = lab.demo()
        old.meeting_id = "prev"
        old.created_at = "2025-09-10 15:00:00"
        w.storage.save_meeting(old)
        other = lab.demo()
        other.meeting_id = "nonmatch"
        other.created_at = "2025-09-11 15:00:00"
        other.project = "其他课题"
        w.storage.save_meeting(other)
        w.right_tabs.setCurrentIndex(3)
        with patch.object(LocalSummarizer, "_stream_messages") as model:
            QTimer.singleShot(50, lambda: self.app.activeModalWidget().accept())
            w.prior_btn.click()
            self.assertEqual(w.current_record.meeting_id, old.meeting_id)
            self.assertEqual(w.right_tabs.currentIndex(), 2)
            model.assert_not_called()
        self.assertNotEqual(current.meeting_id, w.current_record.meeting_id)
