"""No microphone, real meeting data, model calls or network required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import review
from app.config import AppConfig
from app.models import MeetingRecord, TranscriptSegment
from app.storage import MeetingStorage
from app.summarizer import LocalSummarizer


class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.storage = MeetingStorage(tmp.name)
        self.record = review.demo_meeting()
        self.path = Path(tmp.name) / self.record.meeting_id

    def test_legacy_load_and_round_trip(self):
        old = MeetingRecord.from_dict(
            {
                "meeting_id": "legacy",
                "title": "上周会",
                "notes": "保留",
                "segments": [dict(speaker="发言人A", start=1, end=2, text="hello")],
                "speaker_aliases": {"发言人A": "明明"},
                "speaker_embeddings": {"发言人A": [1.0]},
                "qa_history": [{"role": "user", "content": "例子"}],
            }
        )
        self.assertFalse(old.draft)
        self.assertFalse(old.tasks)
        self.storage.save_meeting(old)
        self.assertEqual(old, self.storage.load_meeting("legacy"))

    def test_versions_and_clearing_sidecar(self):
        r = self.record
        self.storage.save_meeting(r)
        for i in range(15):
            r.minutes_markdown = f"版本 {i}"
            self.storage.save_meeting(r)
            self.storage.save_meeting(r)
        r.minutes_markdown = ""
        self.storage.save_meeting(r)
        self.assertFalse((self.path / "minutes.md").exists())
        self.assertEqual(len(r.versions), 10)
        self.assertEqual(r.versions[-1]["md"], "版本 14")
        self.assertEqual(r, self.storage.load_meeting(r.meeting_id))

    def test_failure_before_replace_preserves_previous_record(self):
        r = self.record
        self.storage.save_meeting(r)
        original = r.minutes_markdown
        r.minutes_markdown = "这次写入模拟磁盘故障"
        with patch.object(Path, "replace", side_effect=PermissionError("只读")):
            with self.assertRaises(PermissionError):
                self.storage.save_meeting(r)
        self.assertEqual(self.storage.load_meeting(r.meeting_id).minutes_markdown, original)
        self.assertFalse(list(self.path.glob("*.tmp")))

    def test_search_all_fields(self):
        r = self.record
        r.tasks = [{"text": "做一次 C1 消融", "owner": "李明", "done": False}]
        index = review.search_text(r)
        for word in ("c1 消融", "王老师", "李明", "下次组会看", "待确认", "夜景对照实验"):
            self.assertIn(word, index)

    def test_parse_all_templates(self):
        for text, owner, due in [
            ("待办事项", "负责人", "截止时间"),
            ("事项", "负责人", "时间节点"),
            ("任务内容", "责任人", "预计完成时间"),
            ("跟进事项", "负责人", "计划时间"),
            ("开发/整改项", "负责人", "截止时间"),
        ]:
            md = f"| 序号 | {text} | {owner} | {due} |\n| --- | --- | --- | --- |\n|1|读论文 [01:12:56]|小林|周四|"
            self.assertEqual(
                list(review.parse_tasks(md)),
                [dict(text="读论文", owner="小林", due="周四", done=False, time=4376)],
            )

    def test_task_completion_survives_regeneration(self):
        r = self.record
        review.merge_tasks(r)
        r.tasks[0]["done"] = True
        review.merge_tasks(r)
        self.assertEqual(len(r.tasks), 2)
        self.assertIn("已完成", review.task_markdown(r))
        self.storage.save_meeting(r)
        self.assertTrue(self.storage.load_meeting(r.meeting_id).tasks[0]["done"])

    def test_simultaneous_name_change(self):
        names = {"我": "小张", "小张": "小林", "发言人A": "我"}
        before = "我：我来汇总，我们明天开会。\n| 我 | 小张 |\n发言人A提交实验，发言人AA暂缓。"
        after = "小张：我来汇总，我们明天开会。\n| 小张 | 小林 |\n我提交实验，发言人AA暂缓。"
        self.assertEqual(review.rename_labels(before, names), after)

    def test_time_and_evidence(self):
        self.assertEqual(review.nearest(self.record, 41), 3)
        self.assertIsNone(review.nearest(MeetingRecord("a", "b"), 10))
        self.assertEqual(review.seconds("01:02:03"), 3723)
        self.assertIn("00:39", review.sources(self.record))

    def test_long_meeting_includes_middle_and_end(self):
        r = self.record
        r.segments = [
            TranscriptSegment(i * 6, i * 6 + 5, "小林", "继续讨论组会进度和常规实验。" * 6)
            for i in range(1200)
        ]
        r.segments[587].text = "消融的具体阈值改成零点七三。"
        r.segments[-1].text = "最后决定周五发最终结果。"
        for provider in ("ollama", "openai_compatible"):
            engine = LocalSummarizer(AppConfig(llm_provider=provider))
            with (
                patch.object(engine, "_load_glossary_block", return_value=""),
                patch.object(
                    engine, "_stream_messages", side_effect=lambda messages, **params: str(messages)
                ),
            ):
                for prompt in (
                    engine.ask_meeting(r, "消融的阈值是什么？"),
                    engine.refine_minutes(r, "补充消融的阈值"),
                ):
                    self.assertIn("零点七三", prompt)
                    self.assertIn("周五发最终结果", prompt)
                    self.assertNotIn("完整会议逐字稿", prompt)

    def test_config_roundtrip(self):
        target = self.storage.base_dir / "demo.json"
        config = AppConfig(dark_mode=True, models_dir="other_disk", data_dir="history")
        self.assertFalse(config.export_include_transcript)
        config.save(target)
        self.assertEqual(AppConfig.load(target), config)

    def test_invalid_meeting_id(self):
        for name in ("", "..", ".", "../other"):
            with self.assertRaises(ValueError):
                self.storage.meeting_dir(name)

    def test_date_safeguard(self):
        r = self.record
        draft = r.minutes_markdown.replace("周五前", "2026年12月29日").replace("周一", "下次组会前")
        cleaned = review.check_generated(draft, r)
        tasks = list(review.parse_tasks(cleaned))
        self.assertEqual(tasks[0]["due"], "周五前（待核对）")
        self.assertEqual(tasks[1]["due"], "周一（待核对）")
        self.assertNotIn("12月29", cleaned)
        self.assertEqual(review.check_generated(cleaned, r), cleaned)
        with self.assertRaises(ValueError):
            review.check_generated("  ", r)

    def test_multiple_assignees_and_range(self):
        r = self.record
        r.minutes_markdown = "| 任务 | 负责人 | 截止时间 |\n| --- | --- | --- |\n|整理 [00:39 - 00:49]|小林|周五|\n|整理|小明|周一|"
        review.merge_tasks(r)
        self.assertEqual(len(r.tasks), 2)
        self.assertEqual(r.tasks[0]["time"], 39)
        self.assertEqual(review.seconds(review.STAMP.search("[01:02:03 – 01:02:15]")[1]), 3723)

    def test_optional_query_expansion_stays_local(self):
        engine = LocalSummarizer(AppConfig())
        with patch.object(engine, "_stream_messages", return_value="交稿 提交 截止") as stream:
            q = "交付期限"
            self.assertIn("交稿", engine.expanded_query(q, [self.record], 30))
            self.assertEqual(engine.expanded_query(q, [self.record], 10000), q)
            engine.config.llm_provider = "openai_compatible"
            self.assertEqual(engine.expanded_query(q, [self.record], 30), q)
            engine.config.llm_provider = "ollama"
            engine.config.ollama_base_url = "http://external.example:11434"
            self.assertEqual(engine.expanded_query(q, [self.record], 30), q)
            self.assertEqual(stream.call_count, 1)

    def test_local_model_endpoint_detection(self):
        from app.config import is_loopback_url

        for url in ("http://127.0.0.1", "http://localhost:11434", "http://[::1]/v1"):
            self.assertTrue(is_loopback_url(url))
        for url in ("http://example.org/localhost", "http://127.0.0.1.example.org", "http://[", ""):
            self.assertFalse(is_loopback_url(url))
