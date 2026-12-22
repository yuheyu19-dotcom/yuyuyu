"""Regression tests for the six research sections, attributed evidence and privacy."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from docx import Document
from app import research as lab, review
from app.config import AppConfig
from app.exporter import export_to_docx, export_to_markdown
from app.models import MeetingRecord, TranscriptSegment
from app.storage import MeetingStorage
from app.summarizer import LocalSummarizer, build_offline_basic_minutes, get_template


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.r = lab.demo()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.db = MeetingStorage(self.dir)

    def test_legacy_and_roundtrip(self):
        old = MeetingRecord.from_dict({"meeting_id": "legacy", "title": "王老师课题组会"})
        self.assertFalse(old.is_research)
        self.assertEqual(old.advisor_names(), [])
        self.assertEqual(old.project, "")
        self.assertEqual(MeetingRecord.from_dict({"advisors": "bogus"}).advisors, [])
        self.db.save_meeting(self.r)
        self.assertEqual(self.db.load_meeting(self.r.meeting_id), self.r)
        self.assertIn(self.r.project, review.search_text(self.r))
        self.assertEqual(get_template("research").name, "科研组会")

    def test_local_report_sections_numbers_and_tasks(self):
        md = build_offline_basic_minutes(self.r)
        for title in lab.HEADINGS.values():
            self.assertIn(title, md)
        self.assertIn("0.81 提升到 0.84", md)
        self.assertNotIn("误差范围", md.split("## 3. 实验问题")[1].split("## 4.")[0])
        self.assertIn("可能是采集", md.split("## 5. 待验证想法")[1])
        self.assertNotIn("可能是采集", md.split("## 2.")[0])
        tasks = list(review.parse_tasks(md))
        self.assertEqual(
            [(t["owner"], t["due"], t["time"]) for t in tasks], [("我", "周五前", 75), ("小林", "下周一", 90)]
        )
        review.merge_tasks(self.r)
        self.r.tasks[0]["done"] = True
        review.merge_tasks(self.r)
        self.assertEqual(len(self.r.tasks), 2)
        self.assertTrue(self.r.tasks[0]["done"])

    def test_do_not_guess_advisor_even_with_title(self):
        r = self.r
        r.advisors = []
        block = lab.report(r).split("## 2. 导师意见")[1].split("## 3.")[0]
        self.assertIn("尚未指定导师", block)
        self.assertNotIn("王老师", block)
        self.assertNotIn("（导师）", review.evidence(r, "导师", 5000))
        r.advisors = ["不在场"]
        self.assertFalse(r.advisor_keys())

    def test_multiple_advisors_and_rename(self):
        r = self.r
        r.advisors = ["王老师", "小林"]
        r.speaker_aliases = {"王老师": "王教授"}
        self.assertIn("王教授", r.advisor_names())
        lines = "\n".join(lab.advisor_lines(r))
        self.assertIn("王教授", lines)
        self.assertIn("小林", lines)
        self.assertNotIn("我来重画", lines)
        self.assertIn("王教授（导师）", review.evidence(r, "导师", 5000))
        self.assertNotIn("我（导师）", r.format_transcript_text(include_roles=True))

    def test_section_only_refresh_preserves_hand_edits_and_profile_history(self):
        r = self.r
        r.minutes_markdown += "\n\n## 自己的备注\n保留这行 | 不更改"
        self.db.save_meeting(r)
        before = r.minutes_markdown
        r.project = "实验二"
        r.advisors = ["小林"]
        r.minutes_markdown = lab.update_advisor_section(r)
        self.assertIn("实验二", r.minutes_markdown)
        self.assertEqual(before.split("## 3.")[1], r.minutes_markdown.split("## 3.")[1])
        self.assertNotIn("王老师", r.minutes_markdown.split("## 2.")[1].split("## 3.")[0])
        self.db.save_meeting(r)
        self.assertEqual(r.versions[-1]["advisors"], ["王老师"])
        self.assertEqual(r.versions[-1]["md"], before)
        r.minutes_markdown = "手写内容"
        self.assertIsNone(lab.update_advisor_section(r))

    def test_explicit_assignments_only(self):
        for text in [
            "可能下周一提交。",
            "是否下周先做消融？",
            "暂不安排小周整理数据。",
            "我已经完成了实验。",
            "我们不需要重跑。",
            "我会觉得很有用。",
        ]:
            self.assertFalse(lab.is_assignment(text), text)
        r = self.r
        r.segments = [TranscriptSegment(3661, 3664, "王老师", "请小林在周五之前整理数据。")]
        task = list(review.parse_tasks(lab.report(r)))[0]
        self.assertEqual((task["owner"], task["due"], task["time"]), ("小林", "周五之前", 3661))
        r.segments[0].text = "请补做一组对照。"
        self.assertEqual(lab.suggested_task(r, 0)["owner"], "")
        self.assertEqual(lab.suggested_task(r, 0)["due"], "")
        r.segments[0].text = "我负责周五前提交或下周一发给大家。"
        self.assertEqual(lab.suggested_task(r, 0)["due"], "")

    def test_model_cannot_invent_quotes_or_reassign_speaker(self):
        r = self.r
        rows = list(lab._split_turns(r))[0]
        entries = [
            dict(id=1, type="导师意见", quote=r.segments[0].text),
            dict(id=99, type="实验问题", quote="虚构内容"),
            dict(id=2, type="下周任务", quote=r.segments[1].text),
            dict(id=3, type="导师意见", quote="导师已经决定更换模型"),
            dict(id=4, type="实验进展", quote=r.segments[3].text),
            dict(id=3, type="导师意见", quote=r.segments[2].text),
        ]
        self.assertEqual(lab.read_picks(json.dumps(entries), rows), {(2, "mentor"): True})
        out = lab.generate(r, Mock(return_value=json.dumps(entries)))
        self.assertNotIn("导师已经决定更换模型", out)
        self.assertEqual(len(list(review.parse_tasks(out))), 2)
        self.assertEqual(lab.generate(r, Mock(return_value="unstructured answer")), lab.report(r))

    def test_large_meeting_chunks_and_cancellation(self):
        r = self.r
        r.segments = [
            TranscriptSegment(10 * i, 10 * i + 5, "小林", f"这一段的编号是第{i}段。" + "长内容" * 120)
            for i in range(50)
        ]
        r.segments[27].text = "我负责下周二汇总对照结果。"
        chunks = list(lab._split_turns(r))
        self.assertGreater(len(chunks), 2)
        self.assertEqual([row["id"] for c in chunks for row in c], list(range(1, 51)))
        out = lab.generate(r, Mock(return_value="[]"))
        self.assertIn("下周二", out)
        cancel = threading.Event()

        def stop(**kwargs):
            cancel.set()
            return "[]"

        with self.assertRaisesRegex(RuntimeError, "取消"):
            lab.generate(r, stop, cancel_event=cancel)
        self.assertNotEqual(r.minutes_markdown, out)

    def test_full_model_path_does_not_leak_private_notes_or_other_meetings(self):
        r = self.r
        r.notes = "私人备注不得出现"
        r.versions = [{"md": "旧版敏感草稿"}]
        model = LocalSummarizer(AppConfig())
        with (
            patch.object(model, "_load_glossary_block", return_value=""),
            patch.object(model, "_stream_messages", return_value="[]") as call,
        ):
            body = model.summarize(r)
        self.assertEqual(body, lab.report(r))
        prompt = call.call_args.kwargs["messages"][1]["content"]
        self.assertNotIn("私人备注", prompt)
        self.assertNotIn("旧版敏感草稿", prompt)
        self.assertIn('"role": "导师"', prompt)
        self.assertIn(r.project, prompt)

    def test_only_previous_same_project(self):
        r = self.r
        r.created_at = "2026-03-09 12:30:00"
        older = replace(r, meeting_id="older", created_at="2026-03-01")
        previous = replace(r, meeting_id="previous", created_at="2026-03-06")
        ignore = [
            replace(previous, template_id="standard", created_at="2026-03-08"),
            replace(previous, draft=True, created_at="2026-03-07"),
            replace(previous, project="另一个课题", created_at="2026-03-08"),
            replace(previous, created_at="2026-03-10"),
        ]
        self.assertIs(lab.previous_meeting(r, [older, previous, *ignore, r]), previous)
        self.assertIsNone(lab.previous_meeting(r, ignore))
        self.assertIsNone(lab.previous_meeting(replace(r, project=""), [replace(older, project="")]))

    def test_docx_markdown_and_table_safe_transcript(self):
        r = self.r
        r.project = "图像 | 对照 <1>"
        r.segments[-2].text = "我来提交数据 | 表格和模型 [11:59]，周三完成。"
        r.minutes_markdown = lab.report(r)
        self.assertEqual(list(review.parse_tasks(r.minutes_markdown))[-1]["time"], 90)
        word = export_to_docx(r, self.dir / "组会.docx", False)
        md = export_to_markdown(r, self.dir / "组会.md", False)
        doc = Document(word)
        self.assertIn("指定导师", doc.element.xml)
        self.assertIn("任务", doc.element.xml)
        self.assertIn("王老师", doc.element.xml)
        self.assertIn("图像 ／ 对照 ＜1＞", md.read_text(encoding="utf8"))
        self.assertNotIn("会议发言逐字稿", doc.element.xml)

    def test_citations_normalize_to_real_turn_starts_only(self):
        r = self.r
        self.assertEqual(lab.normalize_citations("论文 [01:12]。", r), "论文 [01:00]。")
        self.assertEqual(lab.normalize_citations("结果 [00:00-00:12]", r), "结果 [00:00]")
        self.assertIn("待核对", lab.normalize_citations("结论 [59:52]。", r))
        self.assertNotIn("[00:14]", lab.normalize_citations("[00:14]", r))
        r.segments.append(TranscriptSegment(59, 70, "我", "同时发言。"))
        self.assertIn("待核对", lab.normalize_citations("[01:05]", r))
        model = LocalSummarizer(AppConfig())
        with (
            patch.object(model, "_load_glossary_block", return_value=""),
            patch.object(model, "_stream_messages", return_value="实验方案 [00:42]"),
        ):
            self.assertEqual(model.ask_meeting(r, "导师意见"), "实验方案 [00:30]")

    def test_mentor_opinions_prioritize_feedback_but_preserve_marked_turns(self):
        r = self.r
        rows = lab.advisor_lines(r)
        self.assertTrue(any("实验设计" in s for s in rows))
        self.assertTrue(any("论文修改" in s for s in rows))
        self.assertTrue(any("待验证" in s for s in rows))
        r.markers = [245]
        r.segments = [
            TranscriptSegment(10 * i, 10 * i + 8, "王老师", f"建议补做第{i}项实验。") for i in range(25)
        ]
        lines = lab.advisor_lines(r)
        self.assertEqual(sum(line.startswith("- ") for line in lines), 10)
        self.assertIn("第24项", "\n".join(lines))
        self.assertIn("全部", lines[-1])

    def test_regular_mode_remains_separate(self):
        r = replace(self.r, template_id="standard", minutes_markdown="")
        self.assertNotIn("导师意见", build_offline_basic_minutes(r))
        self.assertNotIn("（导师）", review.evidence(r, "图表", 10000))
        self.assertFalse(r.advisor_keys())
        self.assertNotIn("低照度图像增强", review.search_text(r))
        self.assertFalse(lab.advisor_context(r))
