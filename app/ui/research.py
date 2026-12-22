"""Research meeting controls and local source review."""

from __future__ import annotations

from dataclasses import replace
from PySide6.QtCore import Qt, QSize, QRect
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QCompleter,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from app import research, review
from app.models import format_timestamp
from app.ui.components import ElidedLabel
from app.ui.feedback import AppDialog, inform
from app.ui.review import button
from app.ui.styles import C, FONT_FAMILY

REGULAR_QUESTIONS = (
    ("待办和负责人", "列出所有待办事项、负责人和截止时间"),
    ("还有哪些分歧", "会议中有哪些分歧或尚未解决的问题？"),
    ("写一段群通知", "整理一段 200 字以内适合发群里的会议同步"),
)
LAB_QUESTIONS = (
    ("导师意见", "只列本场指定导师的意见和修改要求，按发言时间引用原话，未指定导师则说明。"),
    ("还缺哪些实验", "哪些实验已完成，哪些对照、消融或假设仍待验证？区分建议和定论，注明原话。"),
    ("下周计划", "按负责人列出组会中明确约定的后续计划和时间，保留未确定项，不要推算日期。"),
)


def label(text, style="ResearchNote"):
    w = QLabel(text)
    w.setTextFormat(Qt.PlainText)
    w.setWordWrap(True)
    w.setObjectName(style)
    return w


class GroupSettings(AppDialog):
    def __init__(self, parent, record):
        super().__init__(parent)
        self.setWindowTitle("科研组会 · 课题与导师")
        self.resize(560, 510)
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 21, 24, 20)
        v.setSpacing(11)
        v.addWidget(label("本次组会", "ResearchTitle"))
        self.project = QLineEdit(record.project)
        self.project.setMaxLength(80)
        self.project.setPlaceholderText("课题名称（可选），用于查找同一课题的上次组会")
        self.project.setAccessibleName("课题名称")
        names = [parent.home.project.itemText(i) for i in range(parent.home.project.count())]
        self.project.setCompleter(QCompleter(names, self.project))
        v.addWidget(self.project)
        v.addWidget(label("哪些发言人是导师？", "ResearchHead"))
        v.addWidget(label("可多选，不确定时留空。仅标记本次组会，不录入熟人声纹库。"))
        self.speakers = QListWidget()
        self.speakers.setAccessibleName("勾选本场导师")
        self.speakers.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.speakers.setTextElideMode(Qt.ElideRight)
        samples = {}
        for seg in record.segments:
            if seg.speaker not in samples or len(samples[seg.speaker].text.strip()) < 8:
                samples[seg.speaker] = seg
        for key, sample in samples.items():
            name = record.resolved_speaker(key)
            if key != name:
                name += f"（{key}）"
            text = f"{name}    ·    {format_timestamp(sample.start)}\n{' '.join(sample.text.split())}"
            item = QListWidgetItem(text)
            item.setCheckState(Qt.Checked if key in record.advisors else Qt.Unchecked)
            item.setData(Qt.UserRole, key)
            item.setToolTip(text)
            item.setSizeHint(QSize(0, 56))
            self.speakers.addItem(item)
        v.addWidget(self.speakers, 1)
        self.action = QComboBox()
        self.action.setAccessibleName("整理方式")
        if record.is_research and research.update_advisor_section(record) is not None:
            self.action.addItem("只更新课题和导师意见，保留其他段落", "section")
        self.action.addItem("使用已配置的模型整理整场组会", "model")
        self.action.addItem("只在本机按原话整理，无需模型", "local")
        if record.is_research:
            self.action.addItem("仅保存设置，不改纪要正文", "settings")
        v.addWidget(self.action)
        if record.minutes_markdown:
            v.addWidget(label("更新正文前将保留旧版纪要，可在「历史版本」中找回。"))
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(button("取消", self.reject))
        self.ok = button("保存", self.accept, True)
        row.addWidget(self.ok)
        v.addLayout(row)
        self.action.currentIndexChanged.connect(self.action_changed)
        self.action_changed()

    def action_changed(self):
        self.ok.setText(
            {
                "settings": "保存设置",
                "section": "更新导师意见",
                "model": "生成组会纪要",
                "local": "按原话整理",
            }[self.action.currentData()]
        )

    def selected(self):
        return [
            self.speakers.item(i).data(Qt.UserRole)
            for i in range(self.speakers.count())
            if self.speakers.item(i).checkState() == Qt.Checked
        ]


class TurnDelegate(QStyledItemDelegate):
    """A short, selectable excerpt. The adjoining transcript always holds the entire turn."""

    def sizeHint(self, option, index):
        return QSize(160, 91)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = option.rect.adjusted(0, 2, 0, -2)
        chosen = bool(option.state & QStyle.State_Selected)
        hover = bool(option.state & QStyle.State_MouseOver)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(C["brand_soft" if chosen else ("well" if hover else "surface2")]))
        p.drawRoundedRect(r, 10, 10)
        name, clock, text = index.data(Qt.UserRole + 1)
        font = QFont(FONT_FAMILY)
        font.setPixelSize(13)
        font.setBold(True)
        p.setFont(font)
        p.setPen(QColor(C["brand_text"]))
        fm = QFontMetrics(font)
        p.drawText(
            QRect(r.left() + 13, r.top() + 9, r.width() - 109, 20),
            Qt.AlignLeft | Qt.AlignVCenter,
            fm.elidedText(name, Qt.ElideRight, max(1, r.width() - 109)),
        )
        p.drawText(QRect(r.right() - 96, r.top() + 9, 83, 20), Qt.AlignRight | Qt.AlignVCenter, clock)
        font.setBold(False)
        p.setFont(font)
        p.setPen(QColor(C["body"]))
        fm = QFontMetrics(font)
        w = max(1, r.width() - 26)
        snippet = fm.elidedText(text, Qt.ElideRight, max(1, 2 * w - 38))
        p.drawText(
            QRect(r.left() + 13, r.top() + 34, w, 46),
            Qt.AlignLeft | Qt.AlignTop | Qt.TextWrapAnywhere,
            snippet,
        )
        p.restore()


class ResearchActions:
    def _session_fields(self):
        if self.home.research.isChecked():
            return dict(template_id=research.ID, project=self.home.project.currentText().strip())
        return dict(template_id=self._template_id if self._template_id != research.ID else "standard")

    def _group_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(20, 16, 20, 14)
        v.setSpacing(10)
        h = QHBoxLayout()
        self.group_name = ElidedLabel("")
        self.group_name.setTextFormat(Qt.PlainText)
        self.group_name.setObjectName("ResearchTitle")
        h.addWidget(self.group_name, 1)
        self.prior_btn = button("上次待办", self._previous_group)
        self.prior_btn.setToolTip("只在本机查看同一课题上一次组会的待办，不会并入当前模型请求")
        h.addWidget(self.prior_btn)
        v.addLayout(h)
        self.mentor_summary = ElidedLabel("")
        self.mentor_summary.setTextFormat(Qt.PlainText)
        self.mentor_summary.setObjectName("ResearchNote")
        v.addWidget(self.mentor_summary)
        row = QHBoxLayout()
        self.quote_mode = QComboBox()
        self.quote_mode.addItems(["导师发言", "会中标记", "全部发言"])
        self.quote_mode.setAccessibleName("筛选组会发言")
        self.quote_search = QLineEdit()
        self.quote_search.setClearButtonEnabled(True)
        self.quote_search.setPlaceholderText("筛选发言人或关键词")
        row.addWidget(self.quote_mode)
        row.addWidget(self.quote_search, 1)
        v.addLayout(row)
        self.quotes = QListWidget()
        self.quotes.setItemDelegate(TurnDelegate(self.quotes))
        self.quotes.setUniformItemSizes(True)
        self.quotes.setMouseTracking(True)
        self.quotes.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.quotes.setAccessibleName("本场组会原话")
        v.addWidget(self.quotes, 1)
        self.quotes_empty = label("", "DialogBody")
        self.quotes_empty.setAlignment(Qt.AlignCenter)
        v.addWidget(self.quotes_empty, 1)
        self.choose_advisor = button("指定本场导师", self._research_settings, True)
        v.addWidget(self.choose_advisor, 0, Qt.AlignHCenter)
        row = QHBoxLayout()
        self.quote_count = ElidedLabel("")
        self.quote_count.setObjectName("ResearchNote")
        row.addWidget(self.quote_count, 1)
        self.copy_quotes = button("复制摘录", self._copy_excerpts)
        self.copy_quotes.setToolTip("复制当前筛选结果及发言时间")
        row.addWidget(self.copy_quotes)
        self.quote_task = button("转为待办", self._task_from_quote, True)
        row.addWidget(self.quote_task)
        v.addLayout(row)
        self.quote_mode.currentIndexChanged.connect(self._fill_quotes)
        self.quote_search.textChanged.connect(self._fill_quotes)
        self.quotes.itemClicked.connect(self._open_quote)
        self.quotes.itemActivated.connect(self._open_quote)
        return page

    def _research_settings(self):
        r = self.current_record
        if not r or not r.segments or self._is_processing():
            return
        self._leave_editor()
        dialog = GroupSettings(self, r)
        if not dialog.exec():
            dialog.deleteLater()
            return
        project = dialog.project.text().strip()
        advisors = dialog.selected()
        action = dialog.action.currentData()
        dialog.deleteLater()
        if self.current_record is not r or self._is_processing():
            return
        data = replace(r, template_id=research.ID, project=project, advisors=advisors)
        if action == "model":
            self._start_summarize(r, fallback_if_unavailable=True, profile=data)
            return
        if action == "section":
            body = research.update_advisor_section(data)
            if body is None:
                inform(self, "未修改纪要", "没有找到原有的导师意见段落。请改选整场整理。")
                return
        elif action == "local":
            body = research.report(data)
        else:
            body = r.minutes_markdown
        self._set_profile(r, data)
        r.minutes_markdown = body
        if action == "local":
            r.llm_model_used = "本机原话整理"
            review.merge_tasks(r)
        saved = self._persist(r)
        self._display_record(r)
        self._reload_history(r.meeting_id)
        if action == "settings":
            self.right_tabs.setCurrentIndex(3)
        if saved:
            msg = {
                "section": "已更新课题与导师意见，其他段落保持原样",
                "local": "已在本机整理组会纪要",
                "settings": "已更新组会设置，纪要正文保持原样",
            }
            self.toast.notify(msg[action])

    @staticmethod
    def _set_profile(r, profile):
        r.template_id = profile.template_id
        r.project = profile.project
        r.advisors = profile.advisors.copy()

    def _sync_research(self, r):
        on = r.is_research
        self.research_btn.setVisible(on)
        self.research_btn.setText("组会设置" if r.advisor_keys() else "指定导师")
        self.right_tabs.setTabVisible(3, on)
        for chip, (title, question) in zip(self.qa_chips, LAB_QUESTIONS if on else REGULAR_QUESTIONS):
            chip.setText(title)
            chip.setToolTip(question)
        if not on:
            self.quotes.clear()
            return
        self.group_name.setText(r.project or "未填写课题")
        self.prior_btn.setEnabled(bool(r.project.strip()))
        names = "、".join(r.advisor_names())
        self.mentor_summary.setText("导师  ·  " + names if names else "暂未指定导师，可在上方选择本场发言人")
        if getattr(self, "_quoted_record", None) != r.meeting_id:
            self.quote_search.blockSignals(True)
            self.quote_search.clear()
            self.quote_search.blockSignals(False)
            self.quote_mode.blockSignals(True)
            self.quote_mode.setCurrentIndex(0)
            self.quote_mode.blockSignals(False)
        self._quoted_record = r.meeting_id
        if self.right_tabs.currentIndex() == 3:
            self._fill_quotes()

    def _fill_quotes(self, *_):
        r = self.current_record
        self.quotes.clear()
        if not r or not r.is_research:
            return
        mode = self.quote_mode.currentIndex()
        query = self.quote_search.text().strip().casefold()
        advisors = r.advisor_keys()
        marked = {review.nearest(r, t) for t in r.markers} if mode == 1 else set()
        for i, seg in enumerate(r.segments):
            if (mode == 0 and seg.speaker not in advisors) or (mode == 1 and i not in marked):
                continue
            name = r.resolved_speaker(seg.speaker)
            text = " ".join(seg.text.split())
            if query and query not in (name + " " + text).casefold():
                continue
            stamp = format_timestamp(seg.start)
            it = QListWidgetItem(f"[{stamp}] {name}　{text}")
            it.setData(Qt.UserRole, i)
            it.setData(Qt.UserRole + 1, (name, stamp, text))
            it.setToolTip(it.text())
            self.quotes.addItem(it)
        count = self.quotes.count()
        self.quote_count.setText(f"{count} 段 · 点击定位原话")
        self.quotes.setVisible(count > 0)
        self.quotes_empty.setVisible(not count)
        need_mentor = mode == 0 and not advisors
        self.choose_advisor.setVisible(need_mentor and bool(r.segments))
        self.quotes_empty.setText(
            "指定发言人后，这里会列出导师的原话。"
            if need_mentor
            else ("本场没有会中标记" if mode == 1 and not marked else "未找到匹配的发言")
        )
        for b in (self.copy_quotes, self.quote_task):
            b.setEnabled(count > 0)
        if count:
            self.quotes.setCurrentRow(0)

    def _open_quote(self, item):
        idx = item.data(Qt.UserRole)
        if self.current_record and 0 <= idx < len(self.current_record.segments):
            self._jump_index(idx)

    def _copy_excerpts(self):
        if self.quotes.count():
            QApplication.clipboard().setText(
                "\n".join(self.quotes.item(i).text() for i in range(self.quotes.count()))
            )
            self.toast.notify(f"已复制 {self.quotes.count()} 段原话")

    def _task_from_quote(self):
        item = self.quotes.currentItem()
        r = self.current_record
        if not item or not r or self._is_processing():
            return
        idx = item.data(Qt.UserRole)
        t = research.suggested_task(r, idx)
        for j, task in enumerate(r.tasks):
            if task.get("time") == t["time"] and task.get("text") == research.plain(t["text"]):
                self.right_tabs.setCurrentIndex(2)
                self.task_list.setCurrentRow(j)
                self.toast.notify("已有这条待办，已定位", kind="info")
                return
        if self._task_form(-1, prefill=t):
            self.right_tabs.setCurrentIndex(2)

    def _previous_group(self):
        r = self.current_record
        if not r or self._is_processing() or not r.is_research:
            return
        if self._pending_saves and not self._retry_pending():
            return
        try:
            old = research.previous_meeting(r, self.storage.list_meetings())
        except OSError as exc:
            inform(self, "无法读取上次组会", str(exc), kind="warn")
            return
        if not old:
            inform(self, "暂无上次组会", "同名课题下更早的组会会出现在这里。未完成的录音草稿已排除。")
            return
        if not old.tasks_initialized:
            review.merge_tasks(old)
        d = AppDialog(self)
        d.setWindowTitle("上次组会 · " + r.project)
        d.resize(550, 390)
        v = QVBoxLayout(d)
        v.setContentsMargins(22, 20, 22, 20)
        v.addWidget(label(old.title, "ResearchTitle"))
        left = sum(1 for t in old.tasks if not t.get("done"))
        v.addWidget(label(f"{old.created_at}    ·    {len(old.tasks)} 项待办，{left} 项未完成"))
        lst = QListWidget()
        for t in sorted(old.tasks, key=lambda t: bool(t.get("done"))):
            item = QListWidgetItem(
                ("已完成" if t.get("done") else "待跟进")
                + "    "
                + t["text"]
                + "\n"
                + (t.get("owner") or "待认领")
                + "    ·    "
                + (t.get("due") or "时间待定")
            )
            item.setToolTip(item.text())
            item.setSizeHint(QSize(0, 57))
            lst.addItem(item)
        if not old.tasks:
            lst.addItem("上次组会没有记录待办。")
        v.addWidget(lst, 1)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(button("返回本次组会", d.reject))
        row.addWidget(button("打开上次组会", d.accept, True))
        v.addLayout(row)
        if d.exec():
            self._open_meeting(old.meeting_id)
            self.right_tabs.setCurrentIndex(2)
        d.deleteLater()
