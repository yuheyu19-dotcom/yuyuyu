"""Main PySide6 window for capture, transcription and meeting review."""

from __future__ import annotations

import re
from dataclasses import replace
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox,
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStackedWidget,
    QSystemTrayIcon,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app import __app_name__, review, research
from app.ui.research import ResearchActions, REGULAR_QUESTIONS, LAB_QUESTIONS
from app.ui.review import ReviewActions, form, button, endpoint, local
from app.ui.components import link_timestamps
from app.audio_recorder import DualTrackRecorder
from app.config import AppConfig
from app.exporter import export_to_docx, export_to_markdown
from app.glossary import Glossary
from app.live_transcriber import LiveTranscriber, LiveUtterance
from app.model_manager import ModelManager
from app.models import MeetingRecord, TranscriptSegment, format_timestamp
from app.storage import MeetingStorage
from app.summarizer import (
    SUMMARY_TEMPLATES,
    LocalSummarizer,
    build_offline_basic_minutes,
    check_active_llm_status,
    find_ollama_executable,
    start_local_ollama_background,
)
from app.transcriber import OfflineMeetingTranscriber
from app.ui import icons
from app.ui.components import (
    ASSISTANT_AVATAR,
    ROLE_KIND,
    ROLE_META,
    ROLE_STATUS,
    ElidedLabel,
    FocusTint,
    HistoryDelegate,
    MarkdownView,
    RichTextView,
    build_qa_html,
    build_transcript_html,
    divider,
    history_entries,
    make_nav_row,
    parse_created,
)
from app.ui.feedback import Toast, ask_instruction, ask_text, confirm, inform
from app.ui.pages import HomePage, LivePage
from app.ui.styles import C, create_app_icon, repolish, tint_title_bar
from app.ui.widgets import (
    GlossaryDialog,
    LLMSetupDialog,
    ModelSetupDialog,
    SettingsDialog,
    SpeakerRenameDialog,
    VoiceprintDialog,
)
from app.voiceprint_db import VoiceprintDB


TEMP_CAPTURE_PREFIX = "lmm_capture_"

SUPPORTED_MEDIA_EXTS = {
    ".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".wma", ".opus",
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
}

MODE_LABELS = {
    "dual": "线上会议",
    "mic": "线下会议",
    "system": "电脑声音",
    "import": "导入文件",
}


def cleanup_orphaned_temp_captures() -> None:
    """Remove any leftover temporary audio capture directories from unexpected shutdowns."""
    tmp_root = Path(tempfile.gettempdir())
    for entry in tmp_root.glob(f"{TEMP_CAPTURE_PREFIX}*"):
        if entry.is_dir():
            shutil.rmtree(entry, ignore_errors=True)


# ---------------------------------------------------------------------------
# Background QThread Workers
# ---------------------------------------------------------------------------


class _LLMStatusWorker(QThread):
    checked = Signal(bool, list, str)

    def __init__(self, config: AppConfig, auto_start_ollama: bool = False) -> None:
        super().__init__()
        self.config = config
        self.auto_start_ollama = auto_start_ollama

    def run(self) -> None:
        ok, models, msg = check_active_llm_status(self.config)
        if not ok and self.auto_start_ollama and self.config.llm_provider == "ollama":
            if find_ollama_executable():
                start_local_ollama_background()
                ok, models, msg = check_active_llm_status(self.config)
        self.checked.emit(ok, models, msg)


class _TranscribeWorker(QThread):
    """Transcribes temporary capture audio (or external imported file) and immediately destroys temp audio."""

    captions = Signal(list)  # complete live captions, once the last sentence is in
    progress = Signal(float, str)
    finished_ok = Signal(list, float, dict)
    failed = Signal(str)

    def __init__(
        self,
        transcriber: OfflineMeetingTranscriber,
        source_mode: str,
        mic_path: str = "",
        system_path: str = "",
        single_path: str = "",
        temp_dir_to_delete: Path | None = None,
        live: LiveTranscriber | None = None,
    ) -> None:
        super().__init__()
        self.live = live
        self.transcriber = transcriber
        self.source_mode = source_mode
        self.mic_path = mic_path
        self.system_path = system_path
        self.single_path = single_path
        self.temp_dir_to_delete = temp_dir_to_delete
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            cb = lambda pct, msg: self.progress.emit(pct, msg)
            if self.live is not None:
                self.live.request_stop()
                self.live.join()
                self.captions.emit(self.live.segments())
            if self.source_mode == "dual":
                segs, dur, embs = self.transcriber.transcribe_dual_tracks(
                    mic_path=self.mic_path or None,
                    system_path=self.system_path or None,
                    progress_cb=cb,
                    cancel_event=self.cancel_event,
                )
            else:
                target = self.single_path or self.mic_path or self.system_path
                segs, dur, embs = self.transcriber.transcribe_single_file(
                    audio_path=target,
                    progress_cb=cb,
                    cancel_event=self.cancel_event,
                )
            self.finished_ok.emit(segs, dur, embs)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            # Burn temporary capture audio unconditionally after transcription/error/cancel
            if self.temp_dir_to_delete and self.temp_dir_to_delete.exists():
                shutil.rmtree(self.temp_dir_to_delete, ignore_errors=True)


class _SummarizeWorker(QThread):
    token = Signal(str)
    status = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        record: MeetingRecord,
        template_id: str,
        refine_instruction: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.record = record
        self.template_id = template_id
        self.refine_instruction = refine_instruction
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            summarizer = LocalSummarizer(self.config)
            if self.refine_instruction:
                self.status.emit(f"正在按指令润色会议纪要（{self.config.active_llm_model}）...")
                result = summarizer.refine_minutes(
                    record=self.record,
                    instruction=self.refine_instruction,
                    token_cb=lambda chunk: self.token.emit(chunk),
                    cancel_event=self.cancel_event,
                )
            else:
                result = summarizer.summarize(
                    record=self.record,
                    template_id=self.template_id,
                    token_cb=lambda chunk: self.token.emit(chunk),
                    status_cb=lambda msg: self.status.emit(msg),
                    cancel_event=self.cancel_event,
                )
            self.finished_ok.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class _AskMeetingWorker(QThread):
    token = Signal(str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        config: AppConfig,
        record: MeetingRecord,
        question: str,
        history: list[dict[str, str]],
    ) -> None:
        super().__init__()
        self.config = config
        self.record = record
        self.question = question
        self.history = list(history)
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            summarizer = LocalSummarizer(self.config)
            answer = summarizer.ask_meeting(
                record=self.record,
                question=self.question,
                history=self.history,
                token_cb=lambda chunk: self.token.emit(chunk),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(answer)
        except Exception as exc:
            self.failed.emit(str(exc))


# ---------------------------------------------------------------------------
# Main Desktop Window
# ---------------------------------------------------------------------------


class MainWindow(QMainWindow, ReviewActions, ResearchActions):
    """Sidebar + content sheet with three scenes: start, live recording, meeting document."""

    live_update = Signal(object, object)  # (LiveTranscriber session, LiveUtterance)
    live_state = Signal(object, str, str)  # (session, state, message)

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        cleanup_orphaned_temp_captures()
        self.config = config
        self.storage = MeetingStorage(config.data_dir)
        self.recorder = DualTrackRecorder()
        self.transcriber = OfflineMeetingTranscriber(config)

        self.current_record: MeetingRecord | None = None
        self._busy_record: MeetingRecord | None = None  # being transcribed / summarized / questioned
        self._live: LiveTranscriber | None = None
        self._temp_capture_dir: Path | None = None
        self._template_id = config.summary_template_id if config.summary_template_id in SUMMARY_TEMPLATES else "standard"

        self._capture_profile = None
        self._transcribe_worker: _TranscribeWorker | None = None
        self._summarize_worker: _SummarizeWorker | None = None
        self._ask_worker: _AskMeetingWorker | None = None
        self._llm_worker: _LLMStatusWorker | None = None
        self._retired: list[QThread] = []
        self._llm_ok = False
        self._llm_checked = False
        self._llm_models: list[str] = []
        self._quitting = False
        self._tray_notified_once = False
        self._qa_stream_buf: list[str] = []
        self._pending_qa_question: str = ""
        self._summary_buf: list[str] = []
        self._rec_t0 = 0.0

        self.setWindowTitle(__app_name__)
        self.setWindowIcon(create_app_icon(recording=False))
        width, height, min_w, min_h = 1320, 840, 1080, 680
        screen = QApplication.primaryScreen()
        if screen is not None:  # never open larger than a small / highly scaled screen
            avail = screen.availableGeometry()
            width, height = min(width, int(avail.width() * 0.94)), min(height, int(avail.height() * 0.92))
            min_w, min_h = min(min_w, avail.width() - 40), min(min_h, avail.height() - 40)
        self.resize(width, height)
        self.setMinimumSize(min_w, min_h)
        self.setAcceptDrops(True)

        self._build_ui()
        self._setup_tray()
        self._setup_timers()
        self._init_review()
        self.live_update.connect(self._on_live_update)
        self.live_state.connect(self._on_live_state)

        self._history_cache = {}
        self._pending_saves = {}
        self._reload_history()
        self._refresh_engine_badges()
        self._check_llm_async(auto_start_ollama=True)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.sidebar = self._build_sidebar()
        row.addWidget(self.sidebar)
        self.expand_btn = button("›",self._toggle_side)
        self.expand_btn.setFixedWidth(30)
        self.expand_btn.setToolTip("展开侧栏  Ctrl+B")
        self.expand_btn.hide()
        row.addWidget(self.expand_btn)

        sheet = QFrame()
        sheet.setObjectName("Sheet")
        sl = QVBoxLayout(sheet)
        sl.setContentsMargins(1, 1, 0, 0)
        self.save_warning = button("",self._retry_pending)
        self.save_warning.setObjectName("LinkBtn")
        self.save_warning.hide()
        sl.addWidget(self.save_warning)
        self.pages = QStackedWidget()
        sl.addWidget(self.pages)
        row.addWidget(sheet, 1)

        self.home = HomePage(self.config.record_mode)
        self.home.research.setChecked(self._template_id == research.ID)
        self.home.start_requested.connect(self._start_recording)
        self.home.import_requested.connect(self._import_audio_dialog)
        self.home.mode_changed.connect(self._on_mode_changed)
        self.live = LivePage()
        self.live.pause_requested.connect(self._toggle_pause)
        self.live.stop_requested.connect(self._stop_recording_and_process)
        self.live.copy_requested.connect(self._copy_live_text)
        self.meeting_page = self._build_meeting_page()
        for page in (self.home, self.live, self.meeting_page):
            self.pages.addWidget(page)

        self.toast = Toast(root, left_inset=256)
        self._update_minutes_actions()

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(256)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(12, 10, 12, 12)
        sb.setSpacing(0)

        brand = QHBoxLayout()
        brand.setContentsMargins(6, 0, 0, 0)
        brand.setSpacing(10)
        self.logo = QLabel()
        self.logo.setPixmap(create_app_icon(recording=False).pixmap(30, 30))
        self.logo.setFixedSize(30, 30)
        name = QLabel(__app_name__)
        name.setObjectName("AppTitle")
        brand.addWidget(self.logo)
        brand.addWidget(name, 1)
        collapse = button("‹",self._toggle_side)
        collapse.setToolTip("收起侧栏  Ctrl+B")
        brand.addWidget(collapse)
        sb.addLayout(brand)
        sb.addSpacing(16)

        self.new_btn = QPushButton("新建记录")
        self.new_btn.setObjectName("NewBtn")
        self.new_btn.setIcon(icons.icon("plus", C["brand"]))
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.setToolTip("回到首页，开始录音或导入文件")
        self.new_btn.clicked.connect(self._prepare_new_session)
        sb.addWidget(self.new_btn)
        sb.addWidget(button("会议库  ·  跨会议提问与待办",self._library))
        sb.addSpacing(10)

        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("SearchEdit")
        self.search_edit.setPlaceholderText("搜索课题、标题和发言")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(icons.icon("search", C["text3"]), QLineEdit.ActionPosition.LeadingPosition)
        self.search_edit.textChanged.connect(self._apply_history_filter)
        sb.addWidget(self.search_edit)
        sb.addSpacing(4)

        self.history_list = QListWidget()
        self.history_list.setObjectName("HistoryList")
        self.history_list.setItemDelegate(HistoryDelegate(self.history_list))
        self.history_list.setMouseTracking(True)
        self.history_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self._show_history_context_menu)
        self.history_list.currentItemChanged.connect(self._on_history_selected)
        self.history_list.itemClicked.connect(self._on_history_clicked)
        sb.addWidget(self.history_list, 1)
        sb.addSpacing(8)
        sb.addWidget(divider())
        sb.addSpacing(8)

        self.asr_badge, self.llm_badge, self.vp_badge = QLabel("检测中"), QLabel("检测中"), QLabel("")
        for badge in (self.asr_badge, self.llm_badge, self.vp_badge):
            badge.setObjectName("NavOk")
        for icon_name, text, tip, slot, value in (
            ("sparkle", "纪要大模型", "本地 Ollama 或云端 API，用来生成纪要和回答提问", self._open_llm_dialog, self.llm_badge),
            ("waveform", "离线语音模型", "语音识别与声纹模型，下载一次即可断网使用", self._open_model_dialog, self.asr_badge),
            ("voice", "熟人声纹", "录入过声音的人，开会时会自动显示名字", self._open_voiceprint_dialog, self.vp_badge),
            ("book", "热词词典", "人名、项目名和同音纠错，让文字更准确", self._open_glossary_dialog, None),
            ("sliders", "设置", "录音设备、识别方式、文件位置等", self._open_settings_dialog, None),
        ):
            sb.addWidget(make_nav_row(icon_name, text, tip, slot, value))
        return sidebar

    def _build_meeting_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("Page")
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        head = QHBoxLayout()
        head.setContentsMargins(28, 16, 24, 14)
        head.setSpacing(16)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("TitleEdit")
        self.title_edit.setPlaceholderText("未命名会议")
        self.title_edit.setToolTip("点击即可修改会议主题")
        self.title_edit.editingFinished.connect(self._on_title_edited)
        self.meta_lbl = ElidedLabel("")
        self.meta_lbl.setObjectName("MetaLabel")
        col.addWidget(self.title_edit)
        col.addWidget(self.meta_lbl)
        head.addLayout(col, 1)

        self.recover_btn = button("保留草稿为会议",self._recover_current,True)
        head.addWidget(self.recover_btn)
        self.recover_btn.hide()
        self.save_info = QLabel()
        self.save_info.setObjectName("MutedLabel")
        self.save_info.hide()
        head.addWidget(self.save_info)
        self.research_btn = button("指定导师", self._research_settings)
        self.research_btn.setToolTip("修改科研课题、指定导师或单独更新导师意见")
        self.research_btn.setObjectName("ResearchProfile")
        head.addWidget(self.research_btn)
        self.research_btn.hide()
        self.version_btn = button("历史版本",self._version)
        head.addWidget(self.version_btn)
        self.export_btn = QPushButton("导出")
        self.export_btn.setObjectName("PrimaryBtn")
        self.export_btn.setIcon(icons.icon("export", "#FFFFFF"))
        self.export_btn.setProperty("hasMenu", True)
        menu = QMenu(self.export_btn)
        for icon_name, text, slot in (
            ("file_text", "Word 文档 (.docx)", self._export_word),
            ("hash", "Markdown (.md)", self._export_markdown),
        ):
            menu.addAction(icons.icon(icon_name, C["text2"]), text).triggered.connect(slot)
        menu.addSeparator()
        menu.addAction(icons.icon("copy", C["text2"]), "复制纪要文字").triggered.connect(self._copy_minutes)
        self.export_btn.setMenu(menu)
        head.addWidget(self.export_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        v.addLayout(head)

        # Progress banner (transcribing / writing / answering)
        self.banner = QFrame()
        self.banner.setObjectName("Banner")
        self.banner.setFixedHeight(44)
        b = QHBoxLayout(self.banner)
        b.setContentsMargins(16, 0, 10, 0)
        b.setSpacing(12)
        self.banner_lbl = ElidedLabel("")
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(200)
        self.cancel_task_btn = QPushButton("取消")
        self.cancel_task_btn.setObjectName("StripBtn")
        self.cancel_task_btn.clicked.connect(self._cancel_background_tasks)
        b.addWidget(self.banner_lbl, 1)
        b.addWidget(self.progress_bar)
        b.addWidget(self.cancel_task_btn)
        self.banner_box = QWidget()
        bb = QVBoxLayout(self.banner_box)
        bb.setContentsMargins(28, 0, 24, 14)
        bb.addWidget(self.banner)
        self.banner_box.setVisible(False)
        v.addWidget(self.banner_box)
        v.addWidget(divider())

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(1)
        splitter.setChildrenCollapsible(False)
        document = self._build_document_pane()
        splitter.addWidget(self._build_transcript_pane())
        splitter.addWidget(document)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([430, 630])
        v.addWidget(splitter, 1)
        return page

    def _build_transcript_pane(self) -> QWidget:
        pane = QWidget()
        pane.setMinimumWidth(310)
        v = QVBoxLayout(pane)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        head_box = QWidget()
        head = QHBoxLayout(head_box)
        head.setContentsMargins(28, 0, 10, 0)
        head.setSpacing(4)
        title = QLabel("逐字稿")
        title.setObjectName("SectionTitle")
        self.tr_count_lbl = ElidedLabel("")
        self.tr_count_lbl.setObjectName("CountLabel")
        self.rename_spk_btn = QPushButton("发言人")
        title.setToolTip("点击逐字稿中的文字，校对发言人或拆分段落")
        self.rename_spk_btn.setObjectName("GhostBtn")
        self.rename_spk_btn.setIcon(icons.icon("users", C["text2"]))
        self.rename_spk_btn.setToolTip("把「发言人A」改成真实姓名，并记住声音，下次开会自动认出")
        self.rename_spk_btn.clicked.connect(self._rename_speakers)
        copy_btn = QPushButton()
        copy_btn.setObjectName("GhostBtn")
        copy_btn.setIcon(icons.icon("copy", C["text2"]))
        copy_btn.setToolTip("复制逐字稿（含时间）")
        copy_btn.setAccessibleName("复制逐字稿")
        copy_btn.clicked.connect(self._copy_transcript)
        head.addWidget(title)
        head.addSpacing(6)
        head.addWidget(self.tr_count_lbl, 1)
        head.addWidget(self.rename_spk_btn)
        head.addWidget(copy_btn)
        # same height as the tab bar on the right, so the two header rules line up
        self.right_tabs.tabBar().ensurePolished()
        head_box.setFixedHeight(max(42, self.right_tabs.tabBar().sizeHint().height() - 1))
        v.addWidget(head_box)
        v.addWidget(divider())

        self.transcript_view = RichTextView("waveform", "这场会议没有文字记录", "没有听到清晰的人声，可以在「设置」里检查录音设备")
        self.transcript_view.set_document_margin(21)
        self.transcript_view.setToolTip("点击文字校对或拆分发言")
        v.addWidget(self.transcript_view, 1)
        return pane

    def _build_document_pane(self) -> QWidget:
        pane = QWidget()
        pane.setMinimumWidth(460)
        v = QVBoxLayout(pane)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.right_tabs = QTabWidget()
        self.right_tabs.setIconSize(QSize(16, 16))

        def ghost(text: str, icon, tip: str, slot=None) -> QPushButton:
            btn = QPushButton(text)
            btn.setObjectName("GhostBtn")
            btn.setIcon(icon)
            btn.setToolTip(tip)
            if slot:
                btn.clicked.connect(slot)
            return btn

        # Actions sit in the tab bar and follow the active tab
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 14, 0)
        cl.setSpacing(4)
        self.edit_toggle_btn = ghost("编辑", icons.toggle_icon("pencil", "eye", C["text2"]), "修改纪要原文 / 查看排版效果")
        self.edit_toggle_btn.setCheckable(True)
        self.edit_toggle_btn.toggled.connect(self._toggle_minutes_edit_mode)
        self.refine_btn = ghost("润色", icons.icon("wand", C["text2"], disabled=C["faint"]),
                                "告诉大模型怎么改，例如「压缩到一页」", self._start_refine_minutes)
        self.summarize_btn = QPushButton("生成纪要")
        self.summarize_btn.setIconSize(QSize(15, 15))
        self.summarize_btn.setProperty("hasMenu", True)
        self.template_menu = QMenu(self.summarize_btn)
        self.template_menu.setToolTipsVisible(True)
        self._template_acts: dict[str, QAction] = {}
        for tid, tpl in SUMMARY_TEMPLATES.items():
            act = self.template_menu.addAction(icons.icon("file_text", C["text2"]), tpl.name)
            act.setToolTip(tpl.description)
            act.triggered.connect(lambda _c=False, t=tid: self._summarize_with(t))
            self._template_acts[tid] = act
        self.summarize_btn.setMenu(self.template_menu)
        self.append_qa_btn = ghost("追加到纪要", icons.icon("file_plus", C["text2"]),
                                   "把最新一条回答放进纪要末尾", self._append_last_qa_to_minutes)
        self.clear_qa_btn = ghost("清空", icons.icon("trash", C["text2"]), "清空这场会议的问答", self._clear_qa_history)
        doc_actions = (self.edit_toggle_btn, self.refine_btn, self.summarize_btn)
        qa_actions = (self.append_qa_btn, self.clear_qa_btn)
        for btn in (*doc_actions, *qa_actions):
            cl.addWidget(btn)

        def switch(idx: int) -> None:
            for btn in doc_actions:
                btn.setVisible(idx == 0)
            for btn in qa_actions:
                btn.setVisible(idx == 1)

        self.right_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.right_tabs.currentChanged.connect(switch)
        switch(0)

        # == Minutes ==
        self.minutes_stack = QStackedWidget()
        self.minutes_preview = MarkdownView("file_text", "还没有纪要", "点右上角「生成纪要」，选一个模板就能开始")
        self.minutes_editor = QPlainTextEdit()
        self.minutes_editor.setObjectName("DocEditor")
        self.minutes_editor.setPlaceholderText("在这里直接修改纪要（Markdown 格式）")
        self.minutes_editor.document().setDocumentMargin(28)
        self.minutes_editor.textChanged.connect(self._on_minutes_editor_changed)
        self.minutes_stack.addWidget(self.minutes_preview)
        self.minutes_stack.addWidget(self.minutes_editor)

        # == Q&A ==
        qa_tab = QWidget()
        qv = QVBoxLayout(qa_tab)
        qv.setContentsMargins(0, 0, 0, 0)
        qv.setSpacing(0)
        self.qa_view = RichTextView("message", "关于这场会议，想问什么？", "回答只依据逐字稿，并注明是谁在什么时间说的")
        self.qa_view.setObjectName("ChatView")
        self.qa_view.set_document_margin(24)
        self.qa_view.set_avatars(ASSISTANT_AVATAR)
        qv.addWidget(self.qa_view, 1)
        area = QVBoxLayout()
        area.setContentsMargins(22, 8, 22, 20)
        area.setSpacing(10)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        self.qa_chips = []
        for label, prompt in REGULAR_QUESTIONS:
            chip = QPushButton(label)
            chip.setObjectName("ChipBtn")
            chip.setToolTip(prompt)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _checked=False, c=chip: self._ask_question(c.toolTip()))
            self.qa_chips.append(chip)
            chips.addWidget(chip)
        chips.addStretch(1)
        area.addLayout(chips)
        self.composer = QFrame()
        self.composer.setObjectName("Composer")
        co = QHBoxLayout(self.composer)
        co.setContentsMargins(14, 5, 6, 5)
        co.setSpacing(6)
        self.qa_input = QLineEdit()
        self.qa_input.setPlaceholderText("问问这场会议，按回车发送")
        self.qa_input.returnPressed.connect(lambda: self._ask_question(self.qa_input.text()))
        self.qa_send_btn = QPushButton()
        self.qa_send_btn.setObjectName("SendBtn")
        self.qa_send_btn.setIcon(icons.icon("arrow_up", "#FFFFFF", disabled="#FFFFFF"))
        self.qa_send_btn.setIconSize(QSize(16, 16))
        self.qa_send_btn.setToolTip("发送")
        self.qa_send_btn.clicked.connect(lambda: self._ask_question(self.qa_input.text()))
        co.addWidget(self.qa_input, 1)
        co.addWidget(self.qa_send_btn)
        FocusTint(self.qa_input, self.composer)
        area.addWidget(self.composer)
        qv.addLayout(area)

        self.right_tabs.addTab(self.minutes_stack, "纪要")
        self.right_tabs.addTab(qa_tab, "提问")
        self.right_tabs.addTab(self._task_page(),"待办")
        self.right_tabs.addTab(self._group_page(),"组会")
        self.right_tabs.setTabVisible(3, False)
        self.right_tabs.currentChanged.connect(lambda i: self._fill_quotes() if i == 3 else None)
        self.right_tabs.currentChanged.connect(lambda i:self._leave_editor() if i else None)
        v.addWidget(self.right_tabs, 1)
        return pane

    # ------------------------------------------------------------------
    # System Tray & Timers
    # ------------------------------------------------------------------

    def _setup_tray(self) -> None:
        self.tray_icon = QSystemTrayIcon(create_app_icon(recording=False), self)
        self.tray_icon.setToolTip(f"{__app_name__}（就绪）")
        self.tray_icon.activated.connect(self._on_tray_activated)

        menu = QMenu(self)
        self.tray_show_act = QAction(icons.icon("window", C["text2"]), "显示主窗口", self)
        self.tray_show_act.triggered.connect(self._restore_from_tray)
        self.tray_record_act = QAction(icons.icon("record", C["red"]), "开始记录", self)
        self.tray_record_act.triggered.connect(self._toggle_recording)
        self.tray_pause_act = QAction(icons.icon("pause", C["text2"]), "暂停记录", self)
        self.tray_pause_act.setVisible(False)
        self.tray_pause_act.triggered.connect(self._toggle_pause)
        self.tray_import_act = QAction(icons.icon("import", C["text2"]), "导入录音或视频…", self)
        self.tray_import_act.triggered.connect(self._tray_import)
        self.tray_quit_act = QAction(icons.icon("power", C["text2"]), "退出", self)
        self.tray_quit_act.triggered.connect(self._quit_app)

        menu.addAction(self.tray_show_act)
        menu.addSeparator()
        menu.addAction(self.tray_record_act)
        menu.addAction(self.tray_pause_act)
        menu.addAction(self.tray_import_act)
        menu.addSeparator()
        menu.addAction(self.tray_quit_act)
        self.tray_icon.setContextMenu(menu)
        self.tray_icon.show()

    def _setup_timers(self) -> None:
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(80)
        self.ui_timer.timeout.connect(self._update_recording_ui)
        self.summary_timer = QTimer(self)  # repaint streamed minutes a few times per second, not per token
        self.summary_timer.setInterval(280)
        self.summary_timer.timeout.connect(self._paint_summary_stream)

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)  # keep it maximized if it was
        self.show()
        self.raise_()
        self.activateWindow()

    def bring_to_front(self) -> bool:
        """The app was opened a second time."""
        if self._quitting:
            return False
        self._restore_from_tray()
        return True

    def _tray_import(self) -> None:
        self._restore_from_tray()
        self._import_audio_dialog()

    def _notify_tray(self, title: str, msg: str) -> None:
        """System notification, only when the window itself cannot tell the user."""
        if self.tray_icon.isVisible() and not self.isActiveWindow():
            self.tray_icon.showMessage(title, msg, QSystemTrayIcon.MessageIcon.Information, 3000)

    def showEvent(self, event) -> None:  # noqa: N802
        tint_title_bar(self)
        super().showEvent(event)

    def _discard_active_capture(self) -> None:
        if self._live is not None:
            self._live.abort()
            self._live = None
        if self.recorder.is_recording:
            try:
                self.ui_timer.stop()
                self.recorder.stop(create_mixed=False)
            except Exception:
                pass
            self._reset_recording_ui()
        if self._temp_capture_dir and self._temp_capture_dir.exists():
            shutil.rmtree(self._temp_capture_dir, ignore_errors=True)
        self._temp_capture_dir = None

    def _quit_app(self) -> None:
        if self.recorder.is_recording:
            self._restore_from_tray()
            if not confirm(self, "还在录音，确定退出吗？", "现在退出，这场会议的录音和文字都会丢失。",
                           ok="退出并丢弃", cancel="继续录音", danger=True):
                return
            self._discard_active_capture()
            if self._draft:
                self.storage.delete_meeting(self._draft.meeting_id)
                self._draft = None
        self._discard_pending=False
        self.mini.close()
        self._leave_editor()
        if self._pending_saves and not self._retry_pending():
            self._restore_from_tray()
            if not confirm(self,"仍有文字未保存","请先检查磁盘空间或关闭占用文件的程序。强制退出会丢失未写入的改动。",ok="放弃改动并退出",cancel="返回",danger=True):
                return
            self._discard_pending=True
        self._cancel_background_tasks()
        self._quitting = True
        self.tray_icon.hide()
        self.hide()
        self._finish_exit()

    def _finish_exit(self):
        """Leave the event loop alive while a cancelled worker releases its resources."""
        running = (self._transcribe_worker,self._summarize_worker,self._ask_worker,self._llm_worker,*self._retired)
        if any(w and w.isRunning() for w in running):
            QTimer.singleShot(100,self._finish_exit)
            return
        if self._pending_saves and not self._discard_pending and not self._retry_pending():
            self._quitting=False
            self.tray_icon.show()
            self._restore_from_tray()
            return
        QApplication.quit()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._quitting:
            event.accept()
            return
        if self.config.minimize_to_tray and self.tray_icon.isVisible():
            event.ignore()
            self._leave_editor()
            self.hide()
            if not self._tray_notified_once:
                self._tray_notified_once = True
                self._notify_tray(__app_name__, "已收到右下角托盘，右键图标可以开始录音或退出。")
            return
        event.ignore()
        self._quit_app()

    # ------------------------------------------------------------------
    # Drag & Drop Media Import
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if Path(u.toLocalFile()).suffix.lower() in SUPPORTED_MEDIA_EXTS:
                    event.acceptProposedAction()
                    self.home.set_drag_active(True)
                    return
        event.ignore()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self.home.set_drag_active(False)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self.home.set_drag_active(False)
        for u in event.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS:
                self._import_audio_file(p)
                return

    # ------------------------------------------------------------------
    # Engine Status & Setup Dialogs
    # ------------------------------------------------------------------

    @staticmethod
    def _set_nav(label: QLabel, text: str, ok: bool) -> None:
        label.setText(text if len(text) <= 14 else text[:13] + "…")
        label.setObjectName("NavOk" if ok else "NavWarn")
        repolish(label)

    def _refresh_engine_badges(self) -> None:
        models_ready = ModelManager(self.config.models_dir).all_ready()
        self._set_nav(self.asr_badge, "已就绪" if models_ready else "待下载", models_ready)
        count = VoiceprintDB(self.config.voiceprints_path).count()
        self._set_nav(self.vp_badge, f"{count} 人" if count else "", True)

        is_api = self.config.llm_provider == "openai_compatible"
        llm_ready = self._llm_ok and (is_api or bool(self._llm_models))
        if not self._llm_checked:
            self._set_nav(self.llm_badge, "检测中", True)
        elif llm_ready:
            self._set_nav(self.llm_badge, self.config.active_llm_model, True)
        else:
            self._set_nav(self.llm_badge, "待下载模型" if self._llm_ok else "未连接", False)

        self.home.privacy.setText("录音仅在本机转写，转写后删除  ·  纪要在本机生成" if local(self.config)
                                  else f"录音仅在本机转写  ·  生成纪要和提问时文字发往 {endpoint(self.config)}")
        notices: list[tuple[str, str, object]] = []
        if not models_ready:
            notices.append(("第一次使用需要下载语音模型（约 200 MB），之后断网也能用", "去下载", self._open_model_dialog))
        if self._llm_checked and not llm_ready:
            notices.append(("纪要大模型还没连上：文字照常记录，但暂时不能自动写纪要", "去设置", self._open_llm_dialog))
        self.home.set_notices(notices)

    def _retire(self, worker: QThread | None) -> None:
        """Let go of a worker safely.

        Its result signal arrives while run() may still be cleaning up (deleting the temporary
        audio). Dropping the last reference to a running QThread aborts the whole process.
        """
        self._retired = [w for w in self._retired if w.isRunning()]
        if worker is not None and worker.isRunning():
            self._retired.append(worker)

    def _check_llm_async(self, auto_start_ollama: bool = False) -> None:
        if self._llm_worker:
            self._llm_worker.checked.disconnect(self._on_llm_checked)
        self._retire(self._llm_worker)
        self._llm_worker = _LLMStatusWorker(replace(self.config), auto_start_ollama=auto_start_ollama)
        self._llm_worker.checked.connect(self._on_llm_checked)
        self._llm_worker.start()

    def _on_llm_checked(self, ok: bool, models: list, msg: str) -> None:
        self._llm_checked = True
        self._llm_ok = ok
        self._llm_models = models
        if (
            ok
            and self.config.llm_provider == "ollama"
            and models
            and self.config.ollama_model not in models
        ):
            for preferred in ("qwen2.5:7b", "qwen3:8b", "qwen2.5:3b"):
                if preferred in models:
                    self.config.ollama_model = preferred
                    self.config.save()
                    break
        self._refresh_engine_badges()

    def _open_model_dialog(self) -> None:
        ModelSetupDialog(self.config, self).exec()
        self.transcriber = OfflineMeetingTranscriber(self.config)
        self._refresh_engine_badges()

    def _open_voiceprint_dialog(self) -> None:
        VoiceprintDialog(self.config, self.transcriber, self).exec()
        self._refresh_engine_badges()

    def _open_glossary_dialog(self) -> None:
        dlg = GlossaryDialog(self.config, self)
        if not dlg.exec():
            return
        changed = 0
        if dlg.apply_to_current and self.current_record and self.current_record.segments:
            glossary = Glossary.load(self.config.glossary_path)
            for seg in self.current_record.segments:
                fixed = glossary.apply_to_text(seg.text)
                if fixed != seg.text:
                    seg.text = fixed
                    changed += 1
            if changed:
                self._persist(self.current_record)
                self._render_transcript(self.current_record)
                self._reload_history(self.current_record.meeting_id)
        self.toast.notify(f"词典已保存，并修正了这份逐字稿里的 {changed} 处" if changed else "词典已保存，下次识别时生效")

    def _open_llm_dialog(self) -> None:
        if self._busy_record or self.recorder.is_recording:
            self.toast.notify("请在录音和生成结束后切换模型",kind="info")
            return
        if LLMSetupDialog(self.config, self).exec():
            self._approved_meetings.clear()
            where = "本机" if local(self.config) else endpoint(self.config)
            self.toast.notify(f"已保存，纪要改由{where}的 {self.config.active_llm_model} 来写")
        self._refresh_engine_badges()
        self._check_llm_async()

    def _open_settings_dialog(self) -> None:
        if self.recorder.is_recording or self._busy_record:
            self.toast.notify("请在本场录音和处理结束后更改设置",kind="info")
            return
        self._leave_editor()
        if self._pending_saves and not self._retry_pending():
            return
        old_data_dir = self.config.data_dir
        if SettingsDialog(self.config, self).exec():
            self.transcriber = OfflineMeetingTranscriber(self.config)
            if self.config.data_dir != old_data_dir:
                self._prepare_new_session()
                self.storage = MeetingStorage(self.config.data_dir)
                self._reload_history()
            self.toast.notify("设置已保存")

    # ------------------------------------------------------------------
    # Live Meeting Listening Lifecycle (Zero Permanent Audio)
    # ------------------------------------------------------------------

    def _on_mode_changed(self, mode: str) -> None:
        self.config.record_mode = mode
        self.config.save()

    def _on_title_edited(self) -> None:
        if self.current_record:
            new_title = self.title_edit.text().strip()
            if new_title and new_title != self.current_record.title:
                self.current_record.title = new_title
                self._persist(self.current_record)
                self._reload_history(select_id=self.current_record.meeting_id)

    def _prepare_new_session(self) -> None:
        if self.recorder.is_recording:
            self.pages.setCurrentWidget(self.live)
            return
        self._leave_editor()
        self.current_record = None
        self._select_history_row(None)
        self.pages.setCurrentWidget(self.home)
        self.home.title_edit.setFocus()

    def _toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self._stop_recording_and_process()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if self.recorder.is_recording:
            return
        if self._is_processing():
            inform(self, "上一场会议还在处理", "等它完成（或取消）之后就可以开始新的记录。")
            return
        # Ask now rather than after an hour of talking
        if not self._ensure_models_before_transcribe():
            return

        mode = self.home.mode()
        title = self.home.title_edit.text().strip()
        temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_CAPTURE_PREFIX))

        live: LiveTranscriber | None = None
        if self.config.live_transcribe:
            live = LiveTranscriber(
                self.config,
                self.transcriber,
                mode,
                self.recorder.elapsed_seconds,
                on_update=lambda utt: self.live_update.emit(live, utt),
                on_state=lambda state, msg: self.live_state.emit(live, state, msg),
            )
        try:
            warnings = self.recorder.start(
                output_dir=temp_dir,
                mode=mode,
                mic_device_index=self.config.mic_device_index,
                loopback_device_index=self.config.loopback_device_index,
                on_samples=live.feed if live else None,
            )
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            inform(self, "没能打开录音设备", str(exc), kind="warn")
            return

        self._capture_profile = self._session_fields()
        self._started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._draft = None
        self._markers = []
        self.live.mark.setText("标重点")
        self._checkpoint.start()
        self._live = live
        self._temp_capture_dir = temp_dir
        self._leave_editor()
        self.current_record = None
        self._select_history_row(None)
        self.history_list.setEnabled(False)

        self.live.begin(title, mode, MODE_LABELS.get(mode, ""), (self.config.my_speaker_name or "我").strip())
        if live:
            self.live.captions.set_hint("正在准备实时识别", "声音已经在录了，马上就能看到文字")
            live.start()
        else:
            self.live.captions.set_hint("正在录音", "实时文字已在设置里关闭，结束后会自动转成文字")
        self.pages.setCurrentWidget(self.live)
        self.home.title_edit.clear()
        self._rec_t0 = time.monotonic()
        self.new_btn.setProperty("recording", True)
        self.new_btn.setIcon(icons.icon("record", C["red"]))
        repolish(self.new_btn)

        self.setWindowIcon(create_app_icon(recording=True))
        self.logo.setPixmap(create_app_icon(recording=True).pixmap(30, 30))
        self.tray_icon.setIcon(create_app_icon(recording=True))
        self.tray_icon.setToolTip(f"{__app_name__} — 正在录音：{title or '未命名会议'}")
        self.tray_record_act.setText("结束并生成纪要")
        self.tray_record_act.setIcon(icons.icon("stop", C["ink"]))
        self.tray_pause_act.setText("暂停记录")
        self.tray_pause_act.setIcon(icons.icon("pause", C["text2"]))
        self.tray_pause_act.setVisible(True)

        if warnings:
            self.toast.notify(" ".join(warnings), kind="warn")
        self._notify_tray("开始录音", f"正在记录「{title or '未命名会议'}」")
        self.ui_timer.start()

    def _on_live_update(self, session: LiveTranscriber, utt: LiveUtterance) -> None:
        if session is self._live:
            self.live.captions.apply(utt)
            if self.mini.isVisible():
                self.mini_text.setText(self.live.captions.latest())

    def _on_live_state(self, session: LiveTranscriber, state: str, msg: str) -> None:
        if session is not self._live:
            return
        if state == "ready":
            self.live.captions.set_hint("正在聆听", "有人说话时，文字会实时出现在这里")
        elif state == "error":
            self.live.captions.set_hint("实时文字暂时不可用", "录音不受影响，结束后仍会完整转成文字")
            self.toast.notify(f"实时文字已停止：{msg}", kind="warn")

    def _copy_live_text(self) -> None:
        if self.live.captions.is_empty():
            self.toast.notify("还没有可以复制的文字", kind="info")
            return
        QApplication.clipboard().setText(self.live.captions.text())
        self.toast.notify("已复制到目前为止的文字")

    def _toggle_pause(self) -> None:
        if not self.recorder.is_recording:
            return
        paused = not self.recorder.is_paused
        self.recorder.pause() if paused else self.recorder.resume()
        self.live.set_paused(paused)
        self.tray_pause_act.setText("继续记录" if paused else "暂停记录")
        self.tray_pause_act.setIcon(icons.icon("play" if paused else "pause", C["text2"]))

    def _update_recording_ui(self) -> None:
        if not self.recorder.is_recording:
            self.ui_timer.stop()
            return
        h, rem = divmod(int(self.recorder.elapsed_seconds()), 3600)
        m, s = divmod(rem, 60)
        clock = f"{h:02d}:{m:02d}:{s:02d}"
        self.mini_clock.setText(("暂停  " if self.recorder.is_paused else "录音  ")+clock)
        if self.live.timer.text() != clock:
            self.live.timer.setText(clock)
        self.new_btn.setText(f"{'已暂停' if self.recorder.is_paused else '正在录音'}  {clock}")
        if not self.recorder.is_paused:
            self.live.wave.push(*self.recorder.get_levels())
            self.live.dot.set_phase(((time.monotonic() - self._rec_t0) % 1.4) / 1.4)

    def _stop_recording_and_process(self) -> None:
        if not self.recorder.is_recording:
            return
        if self.recorder.elapsed_seconds() >= 0.8:
            self._save_draft()
        self.ui_timer.stop()
        temp_dir, self._temp_capture_dir = self._temp_capture_dir, None
        live, self._live = self._live, None
        title = self.live.title_edit.text().strip()
        try:
            res = self.recorder.stop(create_mixed=False)
        except Exception as exc:
            if live:
                live.abort()
            self._reset_recording_ui()
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            self.pages.setCurrentWidget(self.home)
            self._reload_history()
            inform(self, "停止录音时出错", str(exc), kind="warn")
            return

        self._reset_recording_ui()
        if live:
            live.request_stop()
        if res.duration_seconds < 0.8:
            if live:
                live.abort()
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            self.home.title_edit.setText(title)
            self.pages.setCurrentWidget(self.home)
            self.toast.notify("录音不到 1 秒，没有保存", kind="info")
            return

        if self._draft:
            meeting_id, clean_title = self._draft.meeting_id, title or self._draft.title
        else:
            meeting_id, clean_title = self._allocate_record(title)
        record = MeetingRecord(
            markers=self._markers.copy(),
            created_at=self._started_at,
            meeting_id=meeting_id,
            title=clean_title,
            duration_seconds=res.duration_seconds,
            source_mode=res.mode,
            segments=live.segments() if live else [],
            **(self._capture_profile or self._session_fields()),
        )
        self._persist(record)
        self.current_record = record
        self._draft = None
        self._display_record(record)
        self._reload_history(select_id=record.meeting_id)
        self._launch_transcribe_worker(
            record=record,
            source_mode=res.mode,
            mic_path=res.mic_path,
            system_path=res.system_path,
            single_path="",
            temp_dir_to_delete=temp_dir,
            live=live,
        )

    def _reset_recording_ui(self) -> None:
        self._checkpoint.stop()
        self.mini.hide()
        self.mini.setWindowTitle("实时字幕")
        self.mini_text.clear()
        self.live.captions.stop()
        self.live.set_paused(False)
        self.history_list.setEnabled(True)
        self.new_btn.setText("新建记录")
        self.new_btn.setIcon(icons.icon("plus", C["brand"]))
        self.new_btn.setProperty("recording", False)
        repolish(self.new_btn)
        self.setWindowIcon(create_app_icon(recording=False))
        self.logo.setPixmap(create_app_icon(recording=False).pixmap(30, 30))
        self.tray_icon.setIcon(create_app_icon(recording=False))
        self.tray_icon.setToolTip(f"{__app_name__}（就绪）")
        self.tray_record_act.setText("开始记录")
        self.tray_record_act.setIcon(icons.icon("record", C["red"]))
        self.tray_pause_act.setVisible(False)

    # ------------------------------------------------------------------
    # Import External Audio / Video (Read-Only, Zero Audio Copy Stored)
    # ------------------------------------------------------------------

    def _import_audio_dialog(self) -> None:
        if self.recorder.is_recording or self._is_processing():
            inform(self, "请稍等一下", "先结束当前的录音或处理任务，再导入文件。")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择录音或视频（只读取，不复制原文件）",
            "",
            "音视频文件 (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma *.mp4 *.mkv *.webm *.mov);;所有文件 (*.*)",
        )
        if file_path:
            self._import_audio_file(Path(file_path))

    def _import_audio_file(self, src: Path) -> None:
        if self.recorder.is_recording or self._is_processing():
            inform(self, "请稍等一下", "先结束当前的录音或处理任务，再导入文件。")
            return
        if not self._ensure_models_before_transcribe():
            return
        self._leave_editor()
        meeting_id, clean_title = self._allocate_record(src.stem)
        record = MeetingRecord(
            meeting_id=meeting_id,
            title=clean_title,
            source_mode="import",
            **self._session_fields(),
        )
        self._persist(record)
        self.current_record = record
        self._reload_history(select_id=record.meeting_id)
        self._display_record(record)
        self._launch_transcribe_worker(
            record=record,
            source_mode="import",
            single_path=str(src),
            temp_dir_to_delete=None,  # Never touch user's external source file
        )

    # ------------------------------------------------------------------
    # Offline Transcription, Voiceprint Auto-ID & Burn Temp Audio
    # ------------------------------------------------------------------

    def _ensure_models_before_transcribe(self) -> bool:
        if ModelManager(self.config.models_dir).all_ready():
            return True
        if confirm(self, "先下载语音模型", "识别语音需要约 200 MB 的离线模型，只需下载一次，之后断网也能用。",
                   ok="现在下载", cancel="以后再说"):
            self._open_model_dialog()
            return ModelManager(self.config.models_dir).all_ready()
        return False

    def _launch_transcribe_worker(
        self,
        record: MeetingRecord,
        source_mode: str,
        mic_path: str = "",
        system_path: str = "",
        single_path: str = "",
        temp_dir_to_delete: Path | None = None,
        live: LiveTranscriber | None = None,
    ) -> None:
        self._busy_record = record
        self._set_busy_ui(True, "正在通读全程录音，校对文字和发言人" if live else "正在把声音转成文字，并区分发言人")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(2)

        self._transcribe_worker = _TranscribeWorker(
            transcriber=self.transcriber,
            source_mode=source_mode,
            mic_path=mic_path,
            system_path=system_path,
            single_path=single_path,
            temp_dir_to_delete=temp_dir_to_delete,
            live=live,
        )
        self._transcribe_worker.captions.connect(lambda segs: self._on_captions_final(record, segs))
        self._transcribe_worker.progress.connect(self._on_transcribe_progress)
        self._transcribe_worker.finished_ok.connect(
            lambda segs, dur, embs: self._on_transcribe_done(record, segs, dur, embs)
        )
        self._transcribe_worker.failed.connect(lambda err: self._on_transcribe_failed(record, err))
        self._transcribe_worker.start()

    def _is_current(self, record: MeetingRecord) -> bool:
        return self.current_record is not None and self.current_record.meeting_id == record.meeting_id

    def _on_captions_final(self, record: MeetingRecord, segments: list[TranscriptSegment]) -> None:
        """The last sentence was still being decoded when recording stopped."""
        if len(segments) > len(record.segments):
            record.segments = segments
            self._persist(record)
            if self._is_current(record):
                self._render_transcript(record)

    def _on_transcribe_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(min(100, max(0, int(pct))))
        self.banner_lbl.setToolTip(msg)

    def _on_transcribe_done(
        self,
        record: MeetingRecord,
        segments: list[TranscriptSegment],
        duration: float,
        speaker_embeddings: dict[str, list[float]],
    ) -> None:
        self._retire(self._transcribe_worker)
        self._transcribe_worker = None
        if segments:
            record.segments = segments
            record.speaker_embeddings = speaker_embeddings
        if duration > 0:
            record.duration_seconds = duration
        self._persist(record)
        self._after_transcript(record)

    def _after_transcript(self, record: MeetingRecord) -> None:
        self._busy_record = None
        self._set_busy_ui(False)
        self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
        if self._is_current(record):
            self._render_transcript(record)
            self._update_meta(record)

        if not record.segments:
            inform(self, "没有听到说话声", "可能是选错了录音设备。可以在「设置」里换一个麦克风或扬声器，再试一次。", kind="warn")
            return
        self._notify_tray("文字整理好了", f"「{record.title}」共 {len(record.segments)} 段发言")
        if self._quitting:
            return
        if self.config.auto_summarize_after_transcribe:
            self._start_summarize(record, fallback_if_unavailable=True)
        else:
            self.toast.notify(f"文字整理好了，共 {len(record.segments)} 段发言")

    def _on_transcribe_failed(self, record: MeetingRecord, err: str) -> None:
        self._retire(self._transcribe_worker)
        self._transcribe_worker = None
        self._busy_record = None
        self._set_busy_ui(False)
        self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
        if record.segments:  # live captions survive a cancelled or failed final pass
            if self._is_current(record):
                self._render_transcript(record)
            self.toast.notify("已停止校对，保留录音时的实时文字", kind="info")
        elif "取消" in err:
            self.toast.notify("已取消", kind="info")
        else:
            inform(self, "没能转成文字", err, kind="warn")

    # ------------------------------------------------------------------
    # LLM Summarization & Instruction-Based Document Refinement
    # ------------------------------------------------------------------

    def _verify_llm_ready(self) -> tuple[bool, str]:
        ok, models, msg = check_active_llm_status(self.config)
        self._llm_checked = True
        self._llm_ok = ok
        self._llm_models = models
        self._refresh_engine_badges()

        if self.config.llm_provider == "ollama":
            if not ok:
                return False, msg
            if not models:
                return False, "Ollama 已经运行，但还没有下载模型（建议 qwen2.5:7b）。"
            if self.config.ollama_model not in models:
                self.config.ollama_model = models[0]
                self.config.save()
                self._refresh_engine_badges()
            return True, ""
        return (True, "") if ok else (False, msg)

    def _offer_llm_setup(self, err: str) -> None:
        if confirm(self, "纪要大模型还没连上", err, ok="去设置", cancel="以后再说"):
            self._open_llm_dialog()

    def _summarize_with(self, template_id: str) -> None:
        record = self.current_record
        if not record or not record.segments or self._is_processing():
            return
        if template_id == research.ID:
            self._research_settings()
            return
        if record.minutes_markdown.strip() and not confirm(
            self, "重新生成纪要？", f"会用「{SUMMARY_TEMPLATES[template_id].name}」重写，替换现在这份纪要。", ok="重新生成"
        ):
            return
        self._template_id = template_id
        self.config.summary_template_id = template_id
        self.config.save()
        self._start_summarize(record, fallback_if_unavailable=False,
                              profile=replace(record, template_id=template_id))

    def _start_refine_minutes(self) -> None:
        record = self.current_record
        if not record or not record.minutes_markdown.strip() or self._is_processing():
            return
        self._leave_editor()
        instruction = ask_instruction(
            self,
            "润色纪要",
            "想怎么改？选一个常用要求，或者直接写。",
            [
                ("压缩到一页", "精简篇幅，压缩为一页以内可直接发给领导的正式汇报版"),
                ("补充讨论细节", "结合原始逐字稿补充更详细的讨论过程、具体数据和时间点引用"),
                ("细化待办", "重点强化「待办事项」表格，细化每项任务的交付标准与责任人"),
                ("更正式", "调整为更正式严谨的书面公文风格，消除所有口语化表达"),
            ],
        )
        if not instruction:
            return
        ready, err = self._verify_llm_ready()
        if not ready:
            self._offer_llm_setup(err)
            return
        self._run_minutes_worker(record, refine_instruction=instruction)

    def _start_summarize(self, record: MeetingRecord, fallback_if_unavailable: bool = False, profile=None) -> None:
        self._leave_editor()
        request = profile or record
        ready, err = self._verify_llm_ready()
        if ready:
            self._run_minutes_worker(record, refine_instruction=None, profile=request)
            return
        if not record.minutes_markdown.strip() or request.is_research:
            self._set_profile(record, request)
            record.minutes_markdown = build_offline_basic_minutes(record)
            record.llm_model_used = "本机原话整理" if record.is_research else "离线基础整理（待配置大模型）"
            if record.is_research:
                review.merge_tasks(record)
            self._persist(record)
            if self._is_current(record):
                self._render_transcript(record)
                self._render_minutes(record)
                self._update_meta(record)
                self.right_tabs.setCurrentIndex(0)
            self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
        if fallback_if_unavailable:
            msg = "模型未连接，已按组会原话整理" if request.is_research else "大模型没连上，先放了一份基础整理"
            self.toast.notify(msg, kind="warn", action="去设置", slot=self._open_llm_dialog)
        else:
            self._offer_llm_setup(err)

    def _run_minutes_worker(self, record: MeetingRecord, refine_instruction: str | None, profile=None) -> None:
        self._leave_editor()
        request = profile or record
        if not self._allow_meeting_text(request):
            return
        self._busy_record = record
        verb = "润色" if refine_instruction else "撰写"
        self._set_busy_ui(True, f"{self.config.active_llm_model} 正在{verb}纪要")
        self.progress_bar.setRange(0, 0)
        if self._is_current(record):
            self.right_tabs.setCurrentIndex(0)
        self._summary_buf = []
        self.summary_timer.start()

        self._summarize_worker = _SummarizeWorker(
            replace(self.config), request, request.template_id, refine_instruction=refine_instruction
        )
        self._summarize_worker.token.connect(self._summary_buf.append)
        self._summarize_worker.status.connect(self.banner_lbl.setText)
        self._summarize_worker.finished_ok.connect(lambda md: self._on_summary_done(record, md, request))
        self._summarize_worker.failed.connect(lambda err: self._on_summary_failed(record, err))
        self._summarize_worker.start()

    def _paint_summary_stream(self) -> None:
        if not self._busy_record or not self._is_current(self._busy_record) or not self._summary_buf:
            return
        text = "".join(self._summary_buf)
        if text == getattr(self, "_summary_painted", ""):
            return
        self._summary_painted = text
        bar = self.minutes_preview.verticalScrollBar()
        follow = bar.maximum() - bar.value() < 60
        keep = bar.value()
        self.minutes_preview.set_markdown(text)
        bar.setValue(bar.maximum() if follow and keep else keep)

    def _finish_summary(self) -> None:
        self._retire(self._summarize_worker)
        self._summarize_worker = None
        self._busy_record = None
        self.summary_timer.stop()
        self._summary_buf = []
        self._summary_painted = ""

    def _on_summary_done(self, record: MeetingRecord, md_text: str, profile=None) -> None:
        self._finish_summary()
        if profile is not None:
            self._set_profile(record, profile)
        record.minutes_markdown = md_text
        review.merge_tasks(record)
        provider_tag = "Ollama" if self.config.llm_provider == "ollama" else self.config.llm_preset.upper()
        record.llm_model_used = f"{provider_tag} / {self.config.active_llm_model}"
        if record.is_research and "本机原话整理" in md_text.splitlines()[0]:
            record.llm_model_used = "本机原话整理"
        self._persist(record)
        self._set_busy_ui(False)
        self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
        if self._is_current(record):
            self._render_transcript(record)
            self._render_minutes(record)
            self._update_meta(record)
            if record.is_research and not record.advisor_keys():
                self.toast.notify("已整理组会，可补选导师后单独更新意见", action="指定导师", slot=self._research_settings)
            else:
                self.toast.notify("纪要写好了", action="导出 Word", slot=self._export_word)
        else:
            self.toast.notify(f"「{record.title}」的纪要写好了", action="查看", slot=lambda: self._open_meeting(record.meeting_id))
        self._notify_tray("纪要写好了", f"「{record.title}」可以查看和导出了")

    def _on_summary_failed(self, record: MeetingRecord, err: str) -> None:
        self._finish_summary()
        self._set_busy_ui(False)
        if self._is_current(record):
            self._render_minutes(record)  # put the previous version back
        if "取消" in err:
            self.toast.notify("已取消，纪要没有改动", kind="info")
        else:
            inform(self, "纪要没有写成", err, kind="warn")

    # ------------------------------------------------------------------
    # Ask This Meeting (Multi-turn Grounded Q&A)
    # ------------------------------------------------------------------

    def _ask_question(self, question: str) -> None:
        q = question.strip()
        record = self.current_record
        if not q or not record or self._is_processing():
            return
        if record.is_research and not record.advisor_keys() and q == LAB_QUESTIONS[0][1]:
            self.toast.notify("请先指定本场导师，避免误认发言人", action="指定导师", slot=self._research_settings)
            return
        if not record.segments and not record.minutes_markdown.strip():
            self.toast.notify("这场会议还没有文字，暂时不能提问", kind="info")
            return
        ready, err = self._verify_llm_ready()
        if not ready:
            self._offer_llm_setup(err)
            return

        if not self._allow_meeting_text(record):
            return
        self.qa_input.clear()
        self.right_tabs.setCurrentIndex(1)
        self._pending_qa_question = q
        self._qa_stream_buf = []
        self._busy_record = record
        self._render_qa_history(record, streaming_q=q, streaming_a="")
        self._set_busy_ui(True, f"正在查阅逐字稿：{q}")
        self.progress_bar.setRange(0, 0)

        self._ask_worker = _AskMeetingWorker(replace(self.config), record, q, record.qa_history)
        self._ask_worker.token.connect(lambda chunk: self._on_qa_token(record, chunk))
        self._ask_worker.finished_ok.connect(lambda ans: self._on_qa_done(record, q, ans))
        self._ask_worker.failed.connect(lambda e: self._on_qa_failed(record, e))
        self._ask_worker.start()

    def _on_qa_token(self, record: MeetingRecord, chunk: str) -> None:
        self._qa_stream_buf.append(chunk)
        if self._is_current(record):
            self._render_qa_history(
                record, streaming_q=self._pending_qa_question, streaming_a="".join(self._qa_stream_buf)
            )

    def _on_qa_done(self, record: MeetingRecord, question: str, answer: str) -> None:
        self._retire(self._ask_worker)
        self._ask_worker = None
        self._busy_record = None
        record.qa_history.append({"role": "user", "content": question})
        record.qa_history.append({"role": "assistant", "content": answer})
        self._persist(record)
        self._set_busy_ui(False)
        if self._is_current(record):
            self._render_qa_history(record)

    def _on_qa_failed(self, record: MeetingRecord, err: str) -> None:
        self._retire(self._ask_worker)
        self._ask_worker = None
        self._busy_record = None
        self._set_busy_ui(False)
        if self._is_current(record):
            self._render_qa_history(record)
        if "取消" not in err:
            inform(self, "没能回答这个问题", err, kind="warn")

    def _render_qa_history(
        self,
        record: MeetingRecord,
        streaming_q: str | None = None,
        streaming_a: str | None = None,
    ) -> None:
        items = list(record.qa_history)
        if streaming_q is not None:
            items.append({"role": "user", "content": streaming_q})
            items.append({"role": "assistant", "content": streaming_a or ""})
        has_answer = any(m["role"] == "assistant" for m in record.qa_history)
        self.append_qa_btn.setEnabled(has_answer and self._busy_record is None)
        self.clear_qa_btn.setEnabled(has_answer and self._busy_record is None)
        if not items:
            self.qa_view.clear()
            return
        self.qa_view.setHtml(build_qa_html(items, streaming=streaming_q is not None))
        link_timestamps(self.qa_view)
        sb = self.qa_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _append_last_qa_to_minutes(self) -> None:
        record = self.current_record
        if not record or not record.qa_history:
            return
        last_q = ""
        last_a = ""
        for msg in reversed(record.qa_history):
            if msg["role"] == "assistant" and not last_a:
                last_a = msg["content"]
            elif msg["role"] == "user" and last_a and not last_q:
                last_q = msg["content"]
                break
        if not last_a:
            return
        self._leave_editor()
        addition = f"\n\n---\n\n### 补充问答：{last_q}\n\n{last_a.strip()}"
        record.minutes_markdown = (record.minutes_markdown or "").rstrip() + addition
        self._persist(record)
        self._render_minutes(record)
        self.right_tabs.setCurrentIndex(0)
        self.toast.notify("已放到纪要末尾")

    def _clear_qa_history(self) -> None:
        if not self.current_record or not self.current_record.qa_history:
            return
        if not confirm(self, "清空这场会议的问答？", "清空后无法恢复，纪要和逐字稿不受影响。", ok="清空", danger=True):
            return
        self.current_record.qa_history = []
        self._persist(self.current_record)
        self._render_qa_history(self.current_record)

    # ------------------------------------------------------------------
    # Busy State & Cancellation
    # ------------------------------------------------------------------

    def _is_processing(self) -> bool:
        return bool(
            self._busy_record is not None
            or (self._transcribe_worker and self._transcribe_worker.isRunning())
            or (self._summarize_worker and self._summarize_worker.isRunning())
            or (self._ask_worker and self._ask_worker.isRunning())
        )

    def _set_busy_ui(self, busy: bool, text: str = "") -> None:
        self.banner_box.setVisible(busy)
        self.cancel_task_btn.setEnabled(busy)
        if busy:
            other = self._busy_record is not None and not self._is_current(self._busy_record)
            self.banner_lbl.setText(f"「{self._busy_record.title}」{text}" if other else text)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        self._busy = busy
        self._update_minutes_actions()

    def _update_minutes_actions(self) -> None:
        """Buttons reflect what is possible right now, instead of explaining it in a pop-up later."""
        rec = self.current_record
        idle = not getattr(self, "_busy", False)
        has_text = bool(rec and rec.segments)
        has_minutes = bool(rec and rec.minutes_markdown.strip())
        self.summarize_btn.setEnabled(idle and has_text)
        self.summarize_btn.setText("重新生成" if has_minutes else "生成纪要")
        self.summarize_btn.setObjectName("" if has_minutes else "PrimaryBtn")
        self.summarize_btn.setIcon(
            icons.icon("sparkle", C["brand"] if has_minutes else "#FFFFFF", disabled=C["faint"] if has_minutes else "#FFFFFF")
        )
        repolish(self.summarize_btn)
        self.refine_btn.setEnabled(idle and has_minutes)
        self.edit_toggle_btn.setEnabled(idle and bool(rec))
        self.qa_send_btn.setEnabled(idle)
        self.rename_spk_btn.setEnabled(idle and has_text)
        self.export_btn.setEnabled(has_text or has_minutes)
        self.right_tabs.widget(2).setEnabled(idle)
        self.append_qa_btn.setEnabled(idle and bool(rec and rec.qa_history))
        self.clear_qa_btn.setEnabled(idle and bool(rec and rec.qa_history))
        self.version_btn.setEnabled(idle and bool(rec))
        self.research_btn.setEnabled(idle and has_text)
        self.right_tabs.widget(3).setEnabled(idle)
        for tid, act in self._template_acts.items():
            act.setText(SUMMARY_TEMPLATES[tid].name + ("    ✓" if rec and tid == rec.template_id else ""))

    def _update_meta(self, record: MeetingRecord) -> None:
        parts: list[str] = []
        if record.is_research:
            parts.append("科研组会")
            if record.project:
                parts.append(record.project)
        dt = parse_created(record.created_at)
        if dt is not None:
            day = f"{dt.month}月{dt.day}日" if dt.year == datetime.now().year else f"{dt.year}年{dt.month}月{dt.day}日"
            parts.append(f"{day} {dt:%H:%M}")
        if record.duration_seconds > 0:
            parts.append(format_timestamp(record.duration_seconds))
        n_spk = len(record.unique_speakers())
        if n_spk:
            parts.append(f"{n_spk} 人发言")
        if MODE_LABELS.get(record.source_mode):
            parts.append(MODE_LABELS[record.source_mode])
        if record.minutes_markdown.strip() and record.llm_model_used:
            parts.append(f"由 {record.llm_model_used} 整理" if "/" in record.llm_model_used else record.llm_model_used)
        self.meta_lbl.setText("   ·   ".join(parts))

    def _cancel_background_tasks(self) -> None:
        for worker in (self._transcribe_worker, self._summarize_worker, self._ask_worker):
            if worker and worker.isRunning():
                worker.cancel()
                self.banner_lbl.setText("正在取消…")
                self.cancel_task_btn.setEnabled(False)

    # ------------------------------------------------------------------
    # History & Display Rendering
    # ------------------------------------------------------------------

    def _reload_history(self, select_id: str | None = None) -> None:
        try:
            records = history_entries(self.storage,self._history_cache,self._pending_saves)
        except OSError as exc:
            self.toast.notify("无法读取会议目录："+str(exc),kind="warn")
            return
        self.home.set_projects(r.project for r in records)
        self._search_index = {r.meeting_id:r.search for r in records}
        self.history_list.blockSignals(True)
        self.history_list.clear()
        last_group = None
        for rec in records:
            group = rec.group
            if group != last_group:
                header = QListWidgetItem(group)
                header.setData(ROLE_KIND, "header")
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                self.history_list.addItem(header)
                last_group = group
            item = QListWidgetItem(rec.title)
            item.setData(Qt.ItemDataRole.UserRole, rec.meeting_id)
            item.setData(ROLE_KIND, "meeting")
            item.setData(ROLE_META,rec.meta)
            busy = self._busy_record is not None and self._busy_record.meeting_id == rec.meeting_id
            item.setData(ROLE_STATUS, "" if busy else rec.status)
            item.setToolTip(rec.title)
            self.history_list.addItem(item)
        if not records:
            empty = QListWidgetItem("会议记录会出现在这里")
            empty.setData(ROLE_KIND, "empty")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.history_list.addItem(empty)
        self.history_list.blockSignals(False)
        self._select_history_row(select_id)
        self._apply_history_filter(self.search_edit.text())

    def _select_history_row(self, meeting_id: str | None) -> None:
        """Move the highlight without opening the meeting."""
        self.history_list.blockSignals(True)
        self.history_list.setCurrentRow(-1)
        self.history_list.clearSelection()
        for i in range(self.history_list.count() if meeting_id else 0):
            if self.history_list.item(i).data(Qt.ItemDataRole.UserRole) == meeting_id:
                self.history_list.setCurrentRow(i)
                break
        self.history_list.blockSignals(False)

    def _apply_history_filter(self, text: str = "") -> None:
        needle = (text or "").strip().lower()
        header: QListWidgetItem | None = None
        header_visible = False
        for i in range(self.history_list.count()):
            item = self.history_list.item(i)
            kind = item.data(ROLE_KIND)
            if kind == "header":
                if header is not None:
                    header.setHidden(not header_visible)
                header, header_visible = item, False
            elif kind == "meeting":
                haystack = f"{item.text()} {item.data(ROLE_META) or ''}".lower()
                mid = item.data(Qt.UserRole)
                match = not needle or needle in haystack or needle in self._search_index.get(mid,"")
                item.setHidden(not match)
                header_visible = header_visible or match
        if header is not None:
            header.setHidden(not header_visible)
        if self.current_record:
            self._highlight_query()

    def _highlight_query(self):
        needle = self.search_edit.text().strip()
        for view in (self.transcript_view,self.minutes_preview):
            if not needle:
                cursor = view.textCursor()
                cursor.clearSelection()
                view.setTextCursor(cursor)
                continue
            hit = view.document().find(needle)
            if not hit.isNull():
                view.setTextCursor(hit)
                view.ensureCursorVisible()

    def _load(self, meeting_id: str) -> MeetingRecord | None:
        """Prefer the in-memory object, so background work and edits never overwrite each other."""
        for rec in (self._busy_record, self.current_record):
            if rec is not None and rec.meeting_id == meeting_id:
                return rec
        return self._pending_saves.get(meeting_id) or self.storage.load_meeting(meeting_id)

    def _open_meeting(self, meeting_id: str) -> None:
        if self.recorder.is_recording:
            return
        self._leave_editor()
        rec = self._load(meeting_id)
        if rec:
            self.current_record = rec
            self._display_record(rec)
            self._highlight_query()
            self._select_history_row(meeting_id)
            if rec.draft:
                self.toast.notify("这是上次中断前保存的文字，可能不完整",kind="info")

    def _recover_current(self):
        if self.current_record and self.current_record.draft:
            self._recover(self.current_record)

    def _recover(self,rec):
        rec.draft = False
        self._persist(rec)
        self.recover_btn.hide()
        self._reload_history(self.current_record.meeting_id if self.current_record else None)

    def _on_history_selected(self, current: QListWidgetItem | None, previous) -> None:
        mid = current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        if mid:
            self._open_meeting(mid)

    def _on_history_clicked(self, item: QListWidgetItem) -> None:
        """Clicking the row that is already highlighted still brings its page back."""
        mid = item.data(Qt.ItemDataRole.UserRole)
        if mid and self.pages.currentWidget() is not self.meeting_page:
            self._open_meeting(mid)

    def _show_history_context_menu(self, pos) -> None:
        item = self.history_list.itemAt(pos)
        if not item or not item.data(Qt.ItemDataRole.UserRole):
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        rec = self._load(mid)
        if not rec:
            return

        menu = QMenu(self)
        act_rename = menu.addAction(icons.icon("pencil", C["text2"]), "重命名")
        act_folder = menu.addAction(icons.icon("folder", C["text2"]), "打开所在文件夹")
        menu.addSeparator()
        act_del = menu.addAction(icons.icon("trash", C["red_text"], disabled=C["faint"]), "删除")
        act_del.setEnabled(rec is not self._busy_record)

        chosen = menu.exec(self.history_list.mapToGlobal(pos))
        if chosen == act_rename:
            new_title = ask_text(self, "重命名会议", "给这场会议起个新名字", rec.title, ok="保存")
            if new_title:
                rec.title = new_title
                self._persist(rec)
                if self._is_current(rec):
                    self.title_edit.setText(rec.title)
                self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
        elif chosen == act_folder:
            folder = self.storage.meeting_dir(mid)
            if folder.exists():
                subprocess.Popen(["explorer", str(folder)])
        elif chosen == act_del:
            if confirm(self, "删除这场会议？", f"「{rec.title}」的逐字稿和纪要会被永久删除，无法恢复。",
                       ok="删除", danger=True):
                was_current = self._is_current(rec)
                self.storage.delete_meeting(mid)
                self._approved_meetings = {key for key in self._approved_meetings if key[1] != mid}
                self._pending_saves.pop(mid,None)
                self.save_warning.setVisible(bool(self._pending_saves))
                if was_current:
                    self.current_record = None
                    self._prepare_new_session()
                self._reload_history(select_id=self.current_record.meeting_id if self.current_record else None)
                self.toast.notify("已删除")

    def _display_record(self, record: MeetingRecord) -> None:
        self.right_tabs.setCurrentIndex(0)
        self.recover_btn.setVisible(record.draft)
        self.title_edit.setText(record.title)
        self.title_edit.setCursorPosition(0)
        self._update_meta(record)
        self._render_transcript(record)
        self._render_minutes(record)
        if self._busy_record is record and self._ask_worker is not None:
            self._render_qa_history(record, self._pending_qa_question, "".join(self._qa_stream_buf))
        else:
            self._render_qa_history(record)
        self.pages.setCurrentWidget(self.meeting_page)

    def _render_transcript(self, record: MeetingRecord) -> None:
        self.transcript_view.setExtraSelections([])
        self._markers_view(record)
        self._sync_research(record)
        n_seg = len(record.segments)
        n_spk = len(record.unique_speakers())
        self.tr_count_lbl.setText(f"{n_spk} 人 · {n_seg} 段" if n_seg else "")
        self._update_minutes_actions()
        if not record.segments:
            waiting = record is self._busy_record
            self.transcript_view.set_empty(
                "waveform",
                "正在转成文字" if waiting else "这场会议没有文字记录",
                "完成后会显示在这里" if waiting else "没有听到清晰的人声，可以在「设置」里检查录音设备",
            )
            self.transcript_view.clear()
            return
        body, avatars = build_transcript_html(record, self.config.my_speaker_name)
        self.transcript_view.set_avatars(avatars)
        self.transcript_view.setHtml(body)

    def _render_minutes(self, record: MeetingRecord) -> None:
        md = record.minutes_markdown or ""
        self.minutes_editor.blockSignals(True)
        self.minutes_editor.setPlainText(md)
        self.minutes_editor.blockSignals(False)
        self.minutes_preview.set_markdown(md)
        self._tasks()
        self._update_minutes_actions()

    def _toggle_minutes_edit_mode(self, checked: bool) -> None:
        self.edit_toggle_btn.setText("完成" if checked else "编辑")
        self.save_info.setVisible(checked)
        self.save_info.setText("等待重试" if self.current_record and self.current_record.meeting_id in self._pending_saves else "已保存至本机")
        if checked:
            self.minutes_stack.setCurrentIndex(1)
            self.minutes_editor.setFocus()
            return
        self._auto_edit.stop()
        md = self.minutes_editor.toPlainText()
        self.minutes_preview.set_markdown(md)
        if self.current_record and self.current_record.minutes_markdown != self._saved_minutes(self.current_record):
            self._persist(self.current_record)
        if self.current_record:
            self._tasks()
            self._search_index[self.current_record.meeting_id]=review.search_text(self.current_record)
        self.minutes_stack.setCurrentIndex(0)
        self._update_minutes_actions()

    def _saved_minutes(self, record: MeetingRecord) -> str:
        stored = self.storage.load_meeting(record.meeting_id)
        return stored.minutes_markdown if stored else ""

    def _leave_editor(self) -> None:
        """Save and close the Markdown editor before anything else takes the page."""
        if self.edit_toggle_btn.isChecked():
            self.edit_toggle_btn.setChecked(False)

    def _on_minutes_editor_changed(self) -> None:
        if self.current_record and self.edit_toggle_btn.isChecked():
            self.current_record.minutes_markdown = self.minutes_editor.toPlainText()
            self.save_info.setText("等待保存…")
            self._auto_edit.start()

    # ------------------------------------------------------------------
    # Speaker Renaming + Auto-Enroll Voiceprints, Copy & Export
    # ------------------------------------------------------------------

    def _rename_speakers(self) -> None:
        if not self.current_record or not self.current_record.segments:
            return
        self._leave_editor()
        speakers = self.current_record.unique_speakers()
        old_resolved = {sp: self.current_record.resolved_speaker(sp) for sp in speakers}
        dlg = SpeakerRenameDialog(
            speakers,
            self.current_record.speaker_aliases,
            available_embeddings=self.current_record.speaker_embeddings,
            parent=self,
        )
        if not dlg.exec():
            return

        new_aliases = dlg.get_aliases()
        self.current_record.speaker_aliases = new_aliases

        enrolled_names: list[str] = []
        enroll_targets = dlg.get_enroll_targets()
        if enroll_targets:
            vp_db = VoiceprintDB(self.config.voiceprints_path)
            for raw_sp, real_name in enroll_targets.items():
                vec = self.current_record.speaker_embeddings.get(raw_sp)
                if vec:
                    try:
                        vp_db.enroll_embedding(real_name, vec)
                        enrolled_names.append(real_name)
                    except Exception:
                        continue

        if dlg.should_replace_in_minutes() and self.current_record.minutes_markdown:
            mapping = {old_resolved[k]:self.current_record.resolved_speaker(k) for k in speakers}
            self.current_record.minutes_markdown = review.rename_labels(self.current_record.minutes_markdown,mapping)
            for t in self.current_record.tasks:
                if t.get("owner") in mapping:
                    t["owner"] = mapping[t["owner"]]

        self._persist(self.current_record)
        self._reload_history(self.current_record.meeting_id)
        self._render_transcript(self.current_record)
        self._render_minutes(self.current_record)
        self._refresh_engine_badges()
        self.toast.notify(f"已记住 {'、'.join(enrolled_names)} 的声音，下次自动认出" if enrolled_names else "发言人已更新")

    def _copy_transcript(self) -> None:
        if not self.current_record or not self.current_record.segments:
            return
        QApplication.clipboard().setText(self.current_record.format_transcript_text(include_timestamps=True))
        self.toast.notify("逐字稿已复制")

    def _copy_minutes(self) -> None:
        if not self.current_record or not self.current_record.minutes_markdown.strip():
            self.toast.notify("还没有纪要可以复制", kind="info")
            return
        QApplication.clipboard().setText(self.current_record.minutes_markdown)
        self.toast.notify("纪要已复制")

    def _export_markdown(self) -> None:
        self._export("Markdown", "md", "Markdown 文件 (*.md)", export_to_markdown)

    def _export_word(self) -> None:
        self._export("Word", "docx", "Word 文档 (*.docx)", export_to_docx)

    def _export(self, label: str, suffix: str, file_filter: str, writer) -> None:
        if not self.current_record:
            return
        self._leave_editor()
        transcript = QCheckBox("附上逐字稿（含全部发言和姓名）")
        transcript.setChecked(self.config.export_include_transcript or not self.current_record.minutes_markdown.strip())
        tasks = QCheckBox("附上跟进清单与完成状态")
        tasks.setEnabled(bool(self.current_record.tasks))
        if not form(self,"导出 "+label,[("默认内容",QLabel("会议纪要及基本信息")),("",tasks),("",transcript)],"选择保存位置"):
            return
        if not transcript.isChecked() and not tasks.isChecked() and not self.current_record.minutes_markdown.strip():
            inform(self,"缺少内容","尚未生成纪要，请勾选逐字稿或跟进清单。")
            return
        export_record = self.current_record
        if tasks.isChecked():
            export_record = replace(export_record,minutes_markdown=export_record.minutes_markdown.rstrip()+"\n\n"+review.task_markdown(export_record))
        safe_name = re.sub(r'[\\/:*?"<>|]',"_",export_record.title)
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            f"导出 {label}",
            str(Path.home() / "Desktop" / f"{safe_name}_会议纪要.{suffix}"),
            file_filter,
        )
        if not out_path:
            return
        try:
            saved = Path(writer(export_record, out_path, include_transcript=transcript.isChecked()))
        except Exception as exc:
            inform(self, "导出失败", str(exc), kind="warn")
            return
        self.toast.notify(
            f"已导出 {saved.name}", action="打开", slot=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved)))
        )
