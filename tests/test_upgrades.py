"""Regression tests for v2.7 optimization features: security, captures, audio, continuity, editing, templates, and exports."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from docx import Document
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from app import config as settings
from app import research as lab
from app import review
from app.audio_recorder import RecordingResult
from app.audio_utils import compress_tracks_to_m4a, save_wav_16k
from app.exporter import export_to_docx, export_to_markdown, export_to_srt
from app.glossary import Glossary
from app.hotkeys import parse_hotkey
from app.models import MeetingRecord, SummaryTemplate, TranscriptSegment
from app.storage import MeetingStorage
from app.summarizer import (
    LocalSummarizer,
    all_templates,
    get_template,
    load_custom_templates,
    save_custom_templates,
)
from app.ui.main_window import MainWindow
from app.ui.review import Library
from app.ui.styles import apply_theme


class UpgradeCoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.storage = MeetingStorage(self.dir / "meetings")

    def test_dpapi_api_key_encryption_and_legacy_migration(self):
        cfg_path = self.dir / "config.json"
        cfg = settings.AppConfig(
            data_dir=str(self.dir / "meetings"),
            models_dir=str(self.dir / "models"),
            openai_api_key="sk-secret-test-99999",
        )
        cfg.save(cfg_path)
        raw_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        if sys.platform == "win32":
            self.assertTrue(raw_disk["openai_api_key"].startswith("dpapi:"))
            self.assertNotIn("sk-secret-test-99999", cfg_path.read_text(encoding="utf-8"))
        loaded = settings.AppConfig.load(cfg_path)
        self.assertEqual(loaded.openai_api_key, "sk-secret-test-99999")
        self.assertEqual(loaded, cfg)

        # Legacy plaintext config must load transparently
        raw_disk["openai_api_key"] = "sk-legacy-plain"
        cfg_path.write_text(json.dumps(raw_disk), encoding="utf-8")
        self.assertEqual(settings.AppConfig.load(cfg_path).openai_api_key, "sk-legacy-plain")

    def test_shared_data_paths_follow_custom_data_dir(self):
        c1 = settings.AppConfig(data_dir=str(self.dir / "sync" / "meetings"))
        self.assertEqual(c1.voiceprints_path, self.dir / "sync" / "voiceprints.json")
        self.assertEqual(c1.glossary_path, self.dir / "sync" / "glossary.json")
        self.assertEqual(c1.custom_templates_path, self.dir / "sync" / "custom_templates.json")

        c2 = settings.AppConfig(data_dir=str(self.dir / "flat_data"))
        self.assertEqual(c2.voiceprints_path, self.dir / "flat_data" / "voiceprints.json")

    def test_backup_zip_export_import_and_zip_slip_guard(self):
        r = review.demo_meeting()
        r.upsert_marker(39, note="PPT 第 5 页", image="captures/shot.png")
        self.storage.save_meeting(r)
        cap = self.storage.meeting_dir(r.meeting_id) / "captures" / "shot.png"
        cap.parent.mkdir(parents=True, exist_ok=True)
        cap.write_bytes(b"png-bytes")
        # Also create an audio file to ensure include_audio=False skips it
        aud = self.storage.meeting_dir(r.meeting_id) / "audio.m4a"
        aud.write_bytes(b"audio-bytes")

        glossary_p = self.dir / "glossary.json"
        Glossary(terms=["LoRA"], replacements={"罗拉": "LoRA"}).save(glossary_p)
        tpl_p = self.dir / "custom_templates.json"
        save_custom_templates(
            tpl_p,
            [SummaryTemplate("custom_1", "我的周报", "描述", "sys", "正文 {transcript}")],
        )
        cfg_p = self.dir / "config.json"
        cfg_p.write_text('{"openai_api_key": "DO_NOT_EXPORT"}', encoding="utf-8")

        zip_out = self.dir / "backup.zip"
        n_m, n_f = self.storage.export_backup_zip(
            zip_out,
            extra_files={"glossary.json": glossary_p, "custom_templates.json": tpl_p, "config.json": cfg_p},
            include_audio=False,
        )
        self.assertEqual(n_m, 1)
        self.assertGreaterEqual(n_f, 4)
        with zipfile.ZipFile(zip_out, "r") as zf:
            names = zf.namelist()
            self.assertFalse(any("config.json" in n for n in names))
            self.assertFalse(any(n.endswith(".m4a") for n in names))
            self.assertTrue(any(n.endswith("captures/shot.png") for n in names))

        # Restore into a brand-new storage directory
        dest_root = self.dir / "restored"
        dest_db = MeetingStorage(dest_root / "meetings")
        dest_gl = dest_root / "glossary.json"
        dest_tpl = dest_root / "custom_templates.json"
        stats = dest_db.import_backup_zip(
            zip_out, extra_targets={"glossary.json": dest_gl, "custom_templates.json": dest_tpl}
        )
        self.assertEqual(stats["meetings_added"], 1)
        self.assertEqual(stats["meetings_skipped"], 0)
        self.assertEqual(stats["shared_restored"], 2)
        self.assertTrue((dest_db.meeting_dir(r.meeting_id) / "captures" / "shot.png").is_file())
        self.assertIn("LoRA", Glossary.load(dest_gl).terms)
        self.assertIn("custom_1", load_custom_templates(dest_tpl))

        # Second import skips already-existing meeting
        stats2 = dest_db.import_backup_zip(zip_out)
        self.assertEqual(stats2["meetings_added"], 0)
        self.assertEqual(stats2["meetings_skipped"], 1)

        # Malicious zip-slip path must be ignored
        bad_zip = self.dir / "evil.zip"
        with zipfile.ZipFile(bad_zip, "w") as zf:
            zf.writestr("meetings/../../escaped.txt", "boom")
        dest_db.import_backup_zip(bad_zip)
        self.assertFalse((self.dir / "escaped.txt").exists())

    def test_research_sentence_level_progress_classification(self):
        r = lab.demo()
        r.segments = [
            TranscriptSegment(
                0,
                15,
                "小林",
                "本周完成了低照度基线实验，PSNR 达到 28.5 dB。不过结果偏低可能是曝光噪声导致的。下周我来补跑消融。",
            ),
            TranscriptSegment(
                16,
                25,
                "小林",
                "可能是曝光噪声导致准确率达到 90%。",
            ),
        ]
        cats0 = lab.classify(r, 0)
        self.assertIn("progress", cats0)
        self.assertIn("idea", cats0)
        self.assertIn("task", cats0)
        self.assertIn("problem", cats0)
        cats1 = lab.classify(r, 1)
        self.assertNotIn("progress", cats1)
        self.assertIn("idea", cats1)

    def test_research_carry_over_and_project_ideas(self):
        old = lab.demo()
        old.meeting_id = "old_lab"
        old.created_at = "2026-03-01 10:00:00"
        review.merge_tasks(old)
        old.tasks[0]["done"] = True
        old.idea_statuses["3"] = "已验证"

        cur = lab.demo()
        cur.meeting_id = "cur_lab"
        cur.created_at = "2026-03-08 10:00:00"
        cur.tasks = []
        cur.tasks_initialized = True

        added = lab.carry_over_tasks(cur, old)
        self.assertEqual(added, 1)
        self.assertEqual(cur.tasks[0]["owner"], "小林")
        self.assertEqual(lab.carry_over_tasks(cur, old), 0)  # idempotent

        ideas = lab.project_ideas(old.project, [cur, old])
        self.assertTrue(any(item["meeting_id"] == "old_lab" and item["status"] == "已验证" for item in ideas))

    def test_custom_templates_and_opt_in_context_notes(self):
        tpl_path = self.dir / "custom_templates.json"
        save_custom_templates(
            tpl_path,
            [
                SummaryTemplate(
                    id="custom_lab",
                    name="课题双周报",
                    description="精炼双周进度",
                    system_prompt="你是双周报整理助手。",
                    user_prompt_template="主题：{title}\n{glossary_block}请总结：\n{transcript}",
                )
            ],
        )
        self.assertIn("custom_lab", all_templates(tpl_path))
        self.assertEqual(get_template("custom_lab", tpl_path).name, "课题双周报")

        r = review.demo_meeting()
        r.notes = "私人秘密不得发送"
        r.context_notes = "本次讨论涉及 LoRA 微调与 PSNR 指标"
        cfg = settings.AppConfig(data_dir=str(self.dir / "meetings"))
        engine = LocalSummarizer(cfg)
        with patch.object(engine, "_stream_messages", return_value="## 汇总\n完成测试 [00:13]") as call:
            out = engine.summarize(r, template_id="custom_lab")
        self.assertIn("完成测试", out)
        prompt = call.call_args.kwargs["messages"][1]["content"]
        self.assertIn("LoRA 微调", prompt)
        self.assertNotIn("私人秘密", prompt)

    def test_srt_export_and_minimal_classic_docx_with_captures(self):
        r = lab.demo()
        m_dir = self.storage.meeting_dir(r.meeting_id)
        cap = m_dir / "captures" / "slide1.png"
        cap.parent.mkdir(parents=True, exist_ok=True)
        app = QApplication.instance() or QApplication([])
        pm = QPixmap(80, 50)
        pm.fill(QColor("#222222"))
        self.assertTrue(pm.save(str(cap), "PNG"))
        r.upsert_marker(30, note="消融实验对比图", image="captures/slide1.png")
        self.storage.save_meeting(r)

        srt_path = export_to_srt(r, self.dir / "out.srt")
        srt_txt = srt_path.read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:12,000", srt_txt)
        self.assertIn("小林：本周完成了夜景对照实验", srt_txt)

        md_path = export_to_markdown(r, self.dir / "out.md", include_transcript=False, meeting_dir=m_dir)
        md_txt = md_path.read_text(encoding="utf-8")
        self.assertIn("消融实验对比图", md_txt)
        self.assertIn("out_captures/01_slide1.png", md_txt)
        self.assertTrue((self.dir / "out_captures" / "01_slide1.png").is_file())

        for style in ("minimal", "classic"):
            docx_path = export_to_docx(
                r, self.dir / f"out_{style}.docx", include_transcript=False, style=style, meeting_dir=m_dir
            )
            doc = Document(docx_path)
            xml = doc.element.xml
            self.assertIn("消融实验对比图", xml)
            self.assertIn("a:blip", xml)  # Embedded screenshot image

    def test_audio_compression_retention_and_expiry_cleanup(self):
        wav_src = self.dir / "tone.wav"
        t = np.linspace(0, 0.6, int(16000 * 0.6), dtype=np.float32)
        save_wav_16k(wav_src, 0.2 * np.sin(2 * np.pi * 440 * t))

        old_rec = review.demo_meeting()
        old_rec.meeting_id = "old_audio_meeting"
        old_rec.created_at = "2020-01-01 10:00:00"
        old_dir = self.storage.meeting_dir(old_rec.meeting_id)
        compressed = compress_tracks_to_m4a(wav_src, None, old_dir / "audio.m4a")
        self.assertIsNotNone(compressed)
        self.assertTrue(compressed.is_file())
        old_rec.mixed_audio_path = compressed.name
        self.storage.save_meeting(old_rec)

        fresh_rec = review.demo_meeting()
        fresh_rec.meeting_id = "fresh_audio_meeting"
        fresh_dir = self.storage.meeting_dir(fresh_rec.meeting_id)
        fresh_aud = compress_tracks_to_m4a(wav_src, None, fresh_dir / "audio.m4a")
        fresh_rec.mixed_audio_path = fresh_aud.name
        self.storage.save_meeting(fresh_rec)

        cleaned = self.storage.cleanup_expired_audio(keep_days=7)
        self.assertEqual(cleaned, 1)
        self.assertIsNone(self.storage.resolve_meeting_audio(self.storage.load_meeting(old_rec.meeting_id)))
        self.assertIsNotNone(self.storage.resolve_meeting_audio(self.storage.load_meeting(fresh_rec.meeting_id)))
        # Transcript survives audio deletion
        self.assertEqual(len(self.storage.load_meeting(old_rec.meeting_id).segments), len(old_rec.segments))

    def test_proofread_transcript_guards_timestamps_and_hallucinations(self):
        r = review.demo_meeting()
        orig_len = len(r.segments)
        engine = LocalSummarizer(settings.AppConfig(data_dir=str(self.dir / "meetings")))
        fake_reply = json.dumps(
            [
                {"id": 1, "text": "这次先看夜景样本，固定随机种子后背景还有明显变化吗？"},
                {"id": 2, "text": "短"},  # Unsafe over-truncation -> must be rejected
                {"id": 99, "text": "不存在的段落"},
            ],
            ensure_ascii=False,
        )
        with patch.object(engine, "_stream_messages", return_value=fake_reply):
            updated, changed = engine.proofread_transcript(r)
        self.assertEqual(len(updated), orig_len)
        self.assertEqual(changed, 1)
        self.assertEqual(updated[0].start, r.segments[0].start)
        self.assertEqual(updated[0].end, r.segments[0].end)
        self.assertEqual(updated[0].speaker, r.segments[0].speaker)
        self.assertEqual(updated[1].text, r.segments[1].text)

    def test_hotkey_parser(self):
        self.assertIsNotNone(parse_hotkey("Ctrl+Alt+M"))
        self.assertIsNotNone(parse_hotkey("Ctrl+Shift+F9"))
        self.assertIsNone(parse_hotkey(""))
        self.assertIsNone(parse_hotkey("Ctrl+Alt+InvalidKey"))


class UpgradeWindowTests(unittest.TestCase):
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
        self.w._audio_player.stop()
        self.w._hotkeys.unregister_all()
        self.w.mini.hide()
        self.w.mini.deleteLater()
        self.w.hide()
        self.w.deleteLater()
        self.app.processEvents()

    def test_library_direct_task_toggle_and_multi_meeting_digest(self):
        w = self.w
        dlg = Library(w)
        dlg.mode.setCurrentIndex(1)
        self.assertEqual(dlg.lst.count(), 2)
        # Toggle first task done directly inside Library
        dlg.lst.item(0).setCheckState(Qt.Checked)
        self.assertTrue(w.storage.load_meeting(self.r.meeting_id).tasks[0]["done"])
        self.assertEqual(w.task_list.item(0).checkState(), Qt.Checked)

        # Switch back to mode 0 and generate multi-meeting weekly digest
        dlg.mode.setCurrentIndex(0)
        dlg.lst.item(0).setCheckState(Qt.Checked)
        with patch.object(LocalSummarizer, "_stream_messages", return_value="## 阶段周报\n整理夜景样本 [1@00:39]"):
            dlg.digest()
            deadline = time.monotonic() + 5
            while dlg.worker and time.monotonic() < deadline:
                QTest.qWait(20)
        self.assertIsNone(dlg.worker)
        self.assertIn("阶段周报", dlg.answer.toPlainText())
        self.assertFalse(dlg.save_digest_btn.isHidden())
        before_count = len(w.storage.list_meetings())
        dlg.save_as_meeting()
        self.assertEqual(len(w.storage.list_meetings()), before_count + 1)
        dlg.deleteLater()

    def test_transcript_merge_delete_undo_find_replace_and_glossary(self):
        w, r = self.w, self.r
        orig_count = len(r.segments)
        w._merge_segment(1, -1)
        self.assertEqual(len(r.segments), orig_count - 1)
        self.assertIn("稳定了一些", r.segments[0].text)
        w._undo_transcript_edit()
        self.assertEqual(len(r.segments), orig_count)

        w._delete_segment(0)
        self.assertEqual(len(r.segments), orig_count - 1)
        w._undo_transcript_edit()
        self.assertEqual(len(r.segments), orig_count)

        def fill_replace(parent, title, rows, ok):
            rows[0][1].setText("夜景")
            rows[1][1].setText("低照度夜景")
            rows[2][1].setChecked(True)
            rows[3][1].setChecked(True)
            return True

        with patch("app.ui.review.form", side_effect=fill_replace):
            w._find_replace_dialog()
        self.assertIn("低照度夜景", r.segments[0].text)
        self.assertIn("低照度夜景", r.minutes_markdown)
        self.assertEqual(Glossary.load(w.config.glossary_path).replacements.get("夜景"), "低照度夜景")

    def test_capture_anchor_during_recording_and_mini_theme_sync(self):
        w = self.w
        w._prepare_new_session()
        w.recorder = Mock(is_recording=True, is_paused=False)
        w.recorder.elapsed_seconds.return_value = 25.0
        w._live = Mock()
        w._live.segments.return_value = review.demo_meeting().segments[:2]
        w._started_at = "2026-12-25 10:00:00"
        w.live.begin("截屏测试", "dual", "线上会议", "我")

        pm = QPixmap(64, 48)
        pm.fill(QColor("#336699"))
        QApplication.clipboard().setPixmap(pm)
        w._capture_anchor()
        self.assertEqual(w._markers, [25])
        self.assertEqual(len(w._marker_notes), 1)
        img_rel = w._marker_notes[0]["image"]
        self.assertTrue((w.storage.meeting_dir(w._draft.meeting_id) / img_rel).is_file())

        w.recorder.stop.return_value = RecordingResult("", "", "", 25.0, "dual")
        with patch.object(w, "_launch_transcribe_worker"):
            w._stop_recording_and_process()
        self.assertEqual(len(w.current_record.marker_notes), 1)
        self.assertIn("[图]", w.marker_list.item(0).text())

        # Mini window theme follows dark mode switch
        light_ss = w.mini.styleSheet()
        w._theme()
        dark_ss = w.mini.styleSheet()
        self.assertNotEqual(light_ss, dark_ss)

    def test_batch_import_queue_advances_sequentially(self):
        w = self.w
        f1 = self.root / "part1.wav"
        f2 = self.root / "part2.wav"
        f1.write_bytes(b"fake1")
        f2.write_bytes(b"fake2")
        launched = []
        with (
            patch.object(w, "_ensure_models_before_transcribe", return_value=True),
            patch.object(w, "_launch_transcribe_worker", side_effect=lambda **kw: launched.append(kw["record"].title)),
        ):
            w._enqueue_import_files([f1, f2])
            self.assertEqual(launched, ["part1"])
            self.assertEqual(w._import_queue, [f2])
            w._advance_import_queue()
            self.assertEqual(launched, ["part1", "part2"])
            self.assertEqual(w._import_queue, [])

    def test_research_quote_ideas_mode_and_carry_over(self):
        w = self.w
        w._prepare_new_session()
        w.home.research.click()
        w.home.demo.click()
        w.toast.hide()
        self.app.processEvents()
        w.right_tabs.setCurrentIndex(3)
        w.quote_mode.setCurrentIndex(3)  # 待验证想法
        self.assertGreaterEqual(w.quotes.count(), 1)
        self.assertIn("待验证", w.quotes.item(0).data(Qt.UserRole + 1)[0])
