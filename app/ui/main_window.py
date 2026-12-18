"""Main PySide6 desktop window: zero-audio burn-after-transcribe meeting scribe with voiceprint DB, glossary, dual LLM/API & Q&A."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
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

from app import __app_name__, __version__
from app.audio_recorder import DualTrackRecorder
from app.config import AppConfig
from app.exporter import export_to_docx, export_to_markdown
from app.glossary import Glossary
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
    StatusDot,
    build_qa_html,
    build_transcript_html,
    divider,
    history_group,
    history_meta,
    history_status,
    make_status_row,
    parse_created,
)
from app.ui.styles import C, create_app_icon, polish_combos, repolish
from app.ui.widgets import (
    GlossaryDialog,
    LevelMeter,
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

IDLE_STATUS = "就绪 · 点击「开始记录」监听会议，结束后自动转写，临时音频随即销毁，只保留文档"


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
    ) -> None:
        super().__init__()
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


class MainWindow(QMainWindow):
    """Pure-text meeting documentation assistant (temporary audio burned immediately after transcription)."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        cleanup_orphaned_temp_captures()
        self.config = config
        self.storage = MeetingStorage(config.data_dir)
        self.recorder = DualTrackRecorder()
        self.transcriber = OfflineMeetingTranscriber(config)

        self.current_record: MeetingRecord | None = None
        self._temp_capture_dir: Path | None = None
        self._active_capture_title: str = ""
        self._active_capture_mode: str = "dual"

        self._transcribe_worker: _TranscribeWorker | None = None
        self._summarize_worker: _SummarizeWorker | None = None
        self._ask_worker: _AskMeetingWorker | None = None
        self._llm_worker: _LLMStatusWorker | None = None
        self._llm_ok = False
        self._llm_models: list[str] = []
        self._quitting = False
        self._tray_notified_once = False
        self._qa_stream_buf: list[str] = []
        self._pending_qa_question: str = ""
        self._rec_t0 = 0.0

        self.setWindowTitle(f"{__app_name__} v{__version__}")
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

        self._reload_history()
        self._refresh_engine_badges()
        self._check_llm_async(auto_start_ollama=True)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(self._build_sidebar())
        root_layout.addWidget(self._build_main_area(), 1)
        polish_combos(self)
        self._set_status_state("idle")
        self._update_meta(None)

    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(272)
        sb = QVBoxLayout(sidebar)
        sb.setContentsMargins(14, 18, 14, 12)
        sb.setSpacing(0)

        # Brand
        brand = QHBoxLayout()
        brand.setContentsMargins(4, 0, 0, 0)
        brand.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(create_app_icon(recording=False).pixmap(32, 32))
        logo.setFixedSize(32, 32)
        names = QVBoxLayout()
        names.setSpacing(1)
        title_lbl = QLabel(__app_name__)
        title_lbl.setObjectName("AppTitle")
        sub_lbl = QLabel(f"全本地离线 · 不留存录音 · v{__version__}")
        sub_lbl.setObjectName("AppSub")
        names.addWidget(title_lbl)
        names.addWidget(sub_lbl)
        brand.addWidget(logo)
        brand.addLayout(names, 1)
        sb.addLayout(brand)
        sb.addSpacing(18)

        # New / import
        actions = QHBoxLayout()
        actions.setSpacing(8)
        new_btn = QPushButton("新建会议")
        new_btn.setIcon(icons.icon("plus", C["ink"]))
        new_btn.setToolTip("清空当前内容，准备记录一场新会议")
        new_btn.clicked.connect(self._prepare_new_session)
        import_btn = QPushButton("导入音视频")
        import_btn.setIcon(icons.icon("import", C["ink"]))
        import_btn.setToolTip("把已有录音 / 视频转成逐字稿和纪要（只读取，不复制音频）\n也可以直接把文件拖进窗口")
        import_btn.clicked.connect(self._import_audio_dialog)
        actions.addWidget(new_btn, 1)
        actions.addWidget(import_btn, 1)
        sb.addLayout(actions)
        sb.addSpacing(10)

        # Search + history
        self.search_edit = QLineEdit()
        self.search_edit.setObjectName("SearchEdit")
        self.search_edit.setPlaceholderText("搜索会议")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(icons.icon("search", C["text3"]), QLineEdit.ActionPosition.LeadingPosition)
        self.search_edit.textChanged.connect(self._apply_history_filter)
        sb.addWidget(self.search_edit)
        sb.addSpacing(6)

        self.history_list = QListWidget()
        self.history_list.setObjectName("HistoryList")
        self.history_list.setItemDelegate(HistoryDelegate(self.history_list))
        self.history_list.setMouseTracking(True)
        self.history_list.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.history_list.customContextMenuRequested.connect(self._show_history_context_menu)
        self.history_list.currentItemChanged.connect(self._on_history_selected)
        sb.addWidget(self.history_list, 1)

        # Engines & knowledge (each row opens its setup dialog)
        engine = QFrame()
        engine.setObjectName("EngineBox")
        ev = QVBoxLayout(engine)
        ev.setContentsMargins(0, 10, 0, 0)
        ev.setSpacing(1)
        caption = QLabel("引擎与资料")
        caption.setObjectName("SectionCaption")
        ev.addWidget(caption)

        self.asr_badge = QLabel("检测中")
        self.asr_badge.setObjectName("BadgeWarn")
        self.vp_badge = QLabel("0 人")
        self.vp_badge.setObjectName("BadgeOk")
        self.llm_badge = QLabel("检测中")
        self.llm_badge.setObjectName("BadgeWarn")
        ev.addWidget(make_status_row(
            "waveform", "离线语音模型", self.asr_badge,
            "管理离线语音识别与声纹模型（约 200 MB，下载一次永久离线可用）", self._open_model_dialog,
        ))
        ev.addWidget(make_status_row(
            "voice", "熟人声纹库", self.vp_badge,
            "管理已录入的熟人声纹，开会时自动认出是谁", self._open_voiceprint_dialog,
        ))
        ev.addWidget(make_status_row(
            "sparkle", "纪要大模型", self.llm_badge,
            "配置本地 Ollama 或云端 OpenAI 兼容 API", self._open_llm_dialog,
        ))

        tools = QHBoxLayout()
        tools.setContentsMargins(0, 6, 0, 0)
        tools.setSpacing(6)
        glossary_btn = QPushButton("热词词典")
        glossary_btn.setObjectName("GhostBtn")
        glossary_btn.setIcon(icons.icon("book", C["text2"]))
        glossary_btn.setToolTip("维护人名、项目名和同音纠错规则，让逐字稿与纪要更准确")
        glossary_btn.clicked.connect(self._open_glossary_dialog)
        settings_btn = QPushButton("应用设置")
        settings_btn.setObjectName("GhostBtn")
        settings_btn.setIcon(icons.icon("sliders", C["text2"]))
        settings_btn.setToolTip("设备、识别语言、音色区分灵敏度、存储目录等")
        settings_btn.clicked.connect(self._open_settings_dialog)
        tools.addWidget(glossary_btn, 1)
        tools.addWidget(settings_btn, 1)
        ev.addLayout(tools)
        sb.addWidget(engine)
        return sidebar

    def _build_main_area(self) -> QWidget:
        main_area = QWidget()
        main_area.setObjectName("MainArea")
        ml = QVBoxLayout(main_area)
        ml.setContentsMargins(26, 16, 24, 20)
        ml.setSpacing(12)

        # 1) Header: editable title + meta line, recording controls on the right
        header = QHBoxLayout()
        header.setSpacing(12)
        title_col = QVBoxLayout()
        title_col.setSpacing(0)
        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("TitleEdit")
        self.title_edit.setPlaceholderText("未命名会议")
        self.title_edit.setToolTip("会议主题，可随时修改；留空则按开始时间自动命名")
        self.title_edit.editingFinished.connect(self._on_title_edited)
        self.meta_lbl = ElidedLabel("")
        self.meta_lbl.setObjectName("MetaLabel")
        title_col.addWidget(self.title_edit)
        title_col.addWidget(self.meta_lbl)
        header.addLayout(title_col, 1)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.mode_combo = QComboBox()
        self.mode_combo.setObjectName("ModeCombo")
        self.mode_combo.setIconSize(QSize(16, 16))
        self.mode_combo.addItem(icons.icon("monitor", C["text2"]), "线上会议 · 电脑声音 + 麦克风", "dual")
        self.mode_combo.addItem(icons.icon("mic", C["text2"]), "线下会议 · 仅麦克风", "mic")
        self.mode_combo.addItem(icons.icon("speaker", C["text2"]), "仅录电脑声音", "system")
        self.mode_combo.setToolTip(
            "线上会议：同时监听电脑声音和麦克风，你的发言标为「我」，远端按音色区分\n"
            "线下会议：只用本机麦克风，现场多人按音色区分"
        )
        mi = self.mode_combo.findData(self.config.record_mode)
        if mi >= 0:
            self.mode_combo.setCurrentIndex(mi)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        controls.addWidget(self.mode_combo)

        self.timer_lbl = QLabel("00:00:00")
        self.timer_lbl.setObjectName("TimerLabel")
        self.timer_lbl.setVisible(False)
        controls.addWidget(self.timer_lbl)

        self.pause_btn = QPushButton("暂停")
        self.pause_btn.setIcon(icons.icon("pause", C["ink"]))
        self.pause_btn.setVisible(False)
        self.pause_btn.clicked.connect(self._toggle_pause)
        controls.addWidget(self.pause_btn)

        self.record_btn = QPushButton("开始记录")
        self.record_btn.setObjectName("RecordBtn")
        self.record_btn.setIcon(icons.icon("record", "#FFFFFF"))
        self.record_btn.setIconSize(QSize(14, 14))
        self.record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.record_btn.clicked.connect(self._toggle_recording)
        controls.addWidget(self.record_btn)
        header.addLayout(controls)
        header.setAlignment(controls, Qt.AlignmentFlag.AlignTop)
        ml.addLayout(header)

        # 2) Status strip: state light + message; meters while recording, progress while busy
        self.status_strip = QFrame()
        self.status_strip.setObjectName("StatusStrip")
        self.status_strip.setFixedHeight(36)
        strip = QHBoxLayout(self.status_strip)
        strip.setContentsMargins(8, 0, 6, 0)
        strip.setSpacing(8)
        self.status_dot = StatusDot(C["green_dot"])
        strip.addWidget(self.status_dot)
        self.status_lbl = ElidedLabel(IDLE_STATUS)
        self.status_lbl.setObjectName("StatusText")
        strip.addWidget(self.status_lbl, 1)

        self.meter_box = QWidget()
        mb = QHBoxLayout(self.meter_box)
        mb.setContentsMargins(0, 0, 4, 0)
        mb.setSpacing(6)
        self.mic_meter_icon = QLabel()
        self.mic_meter_icon.setPixmap(icons.pixmap("mic", C["red_text"], 14))
        self.mic_meter_icon.setToolTip("麦克风音量")
        self.mic_meter = LevelMeter(C["red"])
        self.mic_meter.setFixedWidth(104)
        self.sys_meter_icon = QLabel()
        self.sys_meter_icon.setPixmap(icons.pixmap("speaker", C["red_text"], 14))
        self.sys_meter_icon.setToolTip("电脑声音音量")
        self.sys_meter = LevelMeter(C["red"])
        self.sys_meter.setFixedWidth(104)
        mb.addWidget(self.mic_meter_icon)
        mb.addWidget(self.mic_meter)
        mb.addSpacing(10)
        mb.addWidget(self.sys_meter_icon)
        mb.addWidget(self.sys_meter)
        self.meter_box.setVisible(False)
        strip.addWidget(self.meter_box)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedWidth(180)
        self.progress_bar.setVisible(False)
        strip.addWidget(self.progress_bar)

        self.cancel_task_btn = QPushButton("取消")
        self.cancel_task_btn.setObjectName("StripBtn")
        self.cancel_task_btn.setToolTip("取消当前的转写 / 生成任务")
        self.cancel_task_btn.setVisible(False)
        self.cancel_task_btn.clicked.connect(self._cancel_background_tasks)
        strip.addWidget(self.cancel_task_btn)
        ml.addWidget(self.status_strip)

        # 3) Workspace: transcript | minutes & Q&A
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setHandleWidth(12)
        splitter.setChildrenCollapsible(False)
        doc_card = self._build_document_card()
        splitter.addWidget(self._build_transcript_card())
        splitter.addWidget(doc_card)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([420, 600])
        ml.addWidget(splitter, 1)
        return main_area

    def _build_transcript_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(300)
        v = QVBoxLayout(card)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)

        head_box = QWidget()
        head = QHBoxLayout(head_box)
        head.setContentsMargins(16, 0, 10, 0)
        head.setSpacing(6)
        self.tr_title_lbl = QLabel("逐字稿")
        self.tr_title_lbl.setObjectName("SectionTitle")
        self.tr_count_lbl = ElidedLabel("")
        self.tr_count_lbl.setObjectName("CountLabel")
        head.addWidget(self.tr_title_lbl)
        head.addSpacing(4)
        head.addWidget(self.tr_count_lbl, 1)
        self.rename_spk_btn = QPushButton("改名 / 存声纹")
        self.rename_spk_btn.setObjectName("GhostBtn")
        self.rename_spk_btn.setIcon(icons.icon("users", C["text2"]))
        self.rename_spk_btn.setToolTip("把「发言人A」改成真实姓名，并可一键存入熟人声纹库，下次开会自动认出")
        self.rename_spk_btn.clicked.connect(self._rename_speakers)
        copy_tr_btn = QPushButton()
        copy_tr_btn.setObjectName("IconBtn")
        copy_tr_btn.setIcon(icons.icon("copy", C["text2"]))
        copy_tr_btn.setToolTip("复制逐字稿（含时间戳）")
        copy_tr_btn.clicked.connect(self._copy_transcript)
        head.addWidget(self.rename_spk_btn)
        head.addWidget(copy_tr_btn)
        # keep the header the same height as the tab bar on the right, so the dividers line up
        self.right_tabs.tabBar().ensurePolished()
        head_box.setFixedHeight(max(40, self.right_tabs.tabBar().sizeHint().height() - 1))
        v.addWidget(head_box)
        v.addWidget(divider())

        self.transcript_view = RichTextView(
            "waveform",
            "还没有逐字稿",
            "开始记录或导入音视频后，逐字稿会显示在这里\n"
            "也可以把音视频文件直接拖进窗口",
        )
        v.addWidget(self.transcript_view, 1)
        return card

    def _build_document_card(self) -> QWidget:
        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(400)
        v = QVBoxLayout(card)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)

        self.right_tabs = QTabWidget()
        self.right_tabs.setObjectName("DocTabs")
        self.right_tabs.setIconSize(QSize(16, 16))

        # Copy / export live in the tab bar corner (minutes tab only)
        corner = QWidget()
        cl = QHBoxLayout(corner)
        cl.setContentsMargins(0, 0, 10, 0)
        cl.setSpacing(4)
        copy_min_btn = QPushButton("复制")
        copy_min_btn.setObjectName("GhostBtn")
        copy_min_btn.setIcon(icons.icon("copy", C["text2"]))
        copy_min_btn.setToolTip("复制纪要的 Markdown 文本")
        copy_min_btn.clicked.connect(self._copy_minutes)
        self.export_btn = QPushButton("导出")
        self.export_btn.setIcon(icons.icon("export", C["ink"]))
        self.export_btn.setProperty("hasMenu", True)
        export_menu = QMenu(self.export_btn)
        export_menu.setToolTipsVisible(True)
        act_docx = export_menu.addAction(icons.icon("file_text", C["text2"]), "导出 Word 文档 (.docx)")
        act_docx.setToolTip("含规范页眉页脚与页码、高亮结论框、自适应表格")
        act_docx.triggered.connect(self._export_word)
        act_md = export_menu.addAction(icons.icon("hash", C["text2"]), "导出 Markdown (.md)")
        act_md.triggered.connect(self._export_markdown)
        self.export_btn.setMenu(export_menu)
        cl.addWidget(copy_min_btn)
        cl.addWidget(self.export_btn)
        self.right_tabs.setCornerWidget(corner, Qt.Corner.TopRightCorner)
        self.right_tabs.currentChanged.connect(lambda idx: corner.setVisible(idx == 0))

        # == Tab 1: minutes document ==
        doc_tab = QWidget()
        dv = QVBoxLayout(doc_tab)
        dv.setContentsMargins(0, 0, 0, 0)
        dv.setSpacing(0)
        bar = QHBoxLayout()
        bar.setContentsMargins(14, 10, 12, 10)
        bar.setSpacing(6)
        self.template_combo = QComboBox()
        for tid, tpl in SUMMARY_TEMPLATES.items():
            self.template_combo.addItem(tpl.name, tid)
            self.template_combo.setItemData(
                self.template_combo.count() - 1, tpl.description, Qt.ItemDataRole.ToolTipRole
            )
        ti = self.template_combo.findData(self.config.summary_template_id)
        if ti >= 0:
            self.template_combo.setCurrentIndex(ti)
        self.template_combo.setToolTip("纪要模板")
        # preferred ≈ full template name; may shrink (eliding) when the window is narrow
        self.template_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.template_combo.setMinimumContentsLength(22)
        self.template_combo.setMinimumWidth(132)
        self.template_combo.setMaximumWidth(250)
        self.template_combo.currentIndexChanged.connect(self._on_template_changed)
        bar.addWidget(self.template_combo)

        self.summarize_btn = QPushButton("生成纪要")
        self.summarize_btn.setObjectName("PrimaryBtn")
        self.summarize_btn.setIcon(icons.icon("sparkle", "#FFFFFF", disabled="#F7F6F3"))
        self.summarize_btn.clicked.connect(self._start_summarize_current)
        bar.addWidget(self.summarize_btn)

        self.refine_btn = QPushButton("润色")
        self.refine_btn.setIcon(icons.icon("wand", C["ink"], disabled=C["faint"]))
        self.refine_btn.setToolTip("输入修改要求（如精简篇幅、补充技术细节），让大模型改写整份文档")
        self.refine_btn.clicked.connect(self._start_refine_minutes)
        bar.addWidget(self.refine_btn)
        bar.addStretch(1)

        self.edit_toggle_btn = QPushButton("编辑")
        self.edit_toggle_btn.setObjectName("GhostBtn")
        self.edit_toggle_btn.setCheckable(True)
        self.edit_toggle_btn.setIcon(icons.toggle_icon("pencil", "eye", C["text2"]))
        self.edit_toggle_btn.setToolTip("切换：编辑 Markdown 原文 / 预览排版效果")
        self.edit_toggle_btn.toggled.connect(self._toggle_minutes_edit_mode)
        bar.addWidget(self.edit_toggle_btn)
        dv.addLayout(bar)
        dv.addWidget(divider())

        self.minutes_stack = QStackedWidget()
        self.minutes_preview = MarkdownView(
            "file_text",
            "纪要会在转写完成后自动生成",
            "也可以选好模板后点击「生成纪要」\n"
            "生成后可编辑、润色，并导出 Word / Markdown",
        )
        self.minutes_preview.setOpenExternalLinks(True)
        self.minutes_editor = QPlainTextEdit()
        self.minutes_editor.setObjectName("DocEditor")
        self.minutes_editor.setPlaceholderText("在此直接编辑 Markdown 格式的会议纪要…")
        self.minutes_editor.document().setDocumentMargin(20)
        self.minutes_editor.textChanged.connect(self._on_minutes_editor_changed)
        self.minutes_stack.addWidget(self.minutes_preview)
        self.minutes_stack.addWidget(self.minutes_editor)
        dv.addWidget(self.minutes_stack, 1)

        # == Tab 2: ask this meeting ==
        qa_tab = QWidget()
        qv = QVBoxLayout(qa_tab)
        qv.setContentsMargins(0, 0, 0, 0)
        qv.setSpacing(0)
        qbar = QHBoxLayout()
        qbar.setContentsMargins(16, 10, 12, 10)
        qbar.setSpacing(6)
        qa_tip = ElidedLabel("基于完整逐字稿回答，并注明发言人与时间点")
        qa_tip.setObjectName("MutedLabel")
        qbar.addWidget(qa_tip, 1)
        self.append_qa_btn = QPushButton("追加到纪要")
        self.append_qa_btn.setObjectName("GhostBtn")
        self.append_qa_btn.setIcon(icons.icon("file_plus", C["text2"]))
        self.append_qa_btn.setToolTip("把最新一条回答追加到会议纪要末尾")
        self.append_qa_btn.clicked.connect(self._append_last_qa_to_minutes)
        clear_qa_btn = QPushButton("清空")
        clear_qa_btn.setObjectName("GhostBtn")
        clear_qa_btn.setIcon(icons.icon("trash", C["text2"]))
        clear_qa_btn.setToolTip("清空这场会议的问答记录")
        clear_qa_btn.clicked.connect(self._clear_qa_history)
        qbar.addWidget(self.append_qa_btn)
        qbar.addWidget(clear_qa_btn)
        qv.addLayout(qbar)
        qv.addWidget(divider())

        self.qa_view = RichTextView(
            "message",
            "向这场会议提问",
            "例如：「王总对预算和排期是怎么表态的？」\n回答只依据逐字稿，并注明发言人与时间点",
        )
        self.qa_view.setObjectName("ChatView")
        self.qa_view.set_avatars(ASSISTANT_AVATAR)
        qv.addWidget(self.qa_view, 1)

        composer_area = QVBoxLayout()
        composer_area.setContentsMargins(14, 8, 14, 14)
        composer_area.setSpacing(8)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        quick_prompts = [
            ("待办与负责人", "列出所有待办事项、负责人和截止时间"),
            ("分歧与未决问题", "会议中有哪些分歧或尚未解决的问题？"),
            ("写一段群同步", "整理一段 200 字以内适合发群里的会议同步"),
        ]
        for label, prompt in quick_prompts:
            chip = QPushButton(label)
            chip.setObjectName("ChipBtn")
            chip.setToolTip(prompt)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _checked=False, q=prompt: self._ask_question(q))
            chips.addWidget(chip)
        chips.addStretch(1)
        composer_area.addLayout(chips)

        self.composer = QFrame()
        self.composer.setObjectName("Composer")
        co = QHBoxLayout(self.composer)
        co.setContentsMargins(12, 3, 4, 3)
        co.setSpacing(6)
        self.qa_input = QLineEdit()
        self.qa_input.setPlaceholderText("追问这场会议的任何细节，回车发送…")
        self.qa_input.returnPressed.connect(lambda: self._ask_question(self.qa_input.text()))
        self.qa_send_btn = QPushButton()
        self.qa_send_btn.setObjectName("SendBtn")
        self.qa_send_btn.setIcon(icons.icon("arrow_up", "#FFFFFF", disabled="#F7F6F3"))
        self.qa_send_btn.setIconSize(QSize(16, 16))
        self.qa_send_btn.setToolTip("发送提问")
        self.qa_send_btn.clicked.connect(lambda: self._ask_question(self.qa_input.text()))
        co.addWidget(self.qa_input, 1)
        co.addWidget(self.qa_send_btn)
        FocusTint(self.qa_input, self.composer)
        composer_area.addWidget(self.composer)
        qv.addLayout(composer_area)

        self.right_tabs.addTab(doc_tab, icons.icon("file_text", C["text3"], on=C["ink"]), "会议纪要")
        self.right_tabs.addTab(qa_tab, icons.icon("message", C["text3"], on=C["ink"]), "向会议提问")
        v.addWidget(self.right_tabs, 1)
        return card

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

        self.tray_import_act = QAction(icons.icon("import", C["text2"]), "导入音视频转文档...", self)
        self.tray_import_act.triggered.connect(self._tray_import)

        self.tray_quit_act = QAction(icons.icon("power", C["text2"]), "退出程序", self)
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

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.DoubleClick,
            QSystemTrayIcon.ActivationReason.Trigger,
        ):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _tray_import(self) -> None:
        self._restore_from_tray()
        self._import_audio_dialog()

    def _notify_tray(self, title: str, msg: str) -> None:
        if self.tray_icon.isVisible():
            self.tray_icon.showMessage(title, msg, QSystemTrayIcon.MessageIcon.Information, 3000)

    def _discard_active_capture(self) -> None:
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
            ans = QMessageBox.question(
                self,
                "正在记录会议",
                "当前正在监听记录会议，直接退出将丢弃本次未转写的临时内容，确定退出吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            )
            if ans == QMessageBox.StandardButton.Cancel:
                return
            self._discard_active_capture()
        self._cancel_background_tasks()
        self._quitting = True
        self.tray_icon.hide()
        QApplication.quit()

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._quitting and self.config.minimize_to_tray and self.tray_icon.isVisible():
            event.ignore()
            self.hide()
            if not self._tray_notified_once:
                self._tray_notified_once = True
                self._notify_tray(
                    __app_name__,
                    "程序已最小化到右下角系统托盘，右键托盘图标可随时开始/停止记录或退出。",
                )
            return
        self._cancel_background_tasks()
        self._discard_active_capture()
        self.tray_icon.hide()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Drag & Drop Media Import
    # ------------------------------------------------------------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            for u in event.mimeData().urls():
                if Path(u.toLocalFile()).suffix.lower() in SUPPORTED_MEDIA_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for u in event.mimeData().urls():
            p = Path(u.toLocalFile())
            if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS:
                self._import_audio_file(p)
                return

    # ------------------------------------------------------------------
    # Engine Status & Setup Dialogs
    # ------------------------------------------------------------------

    def _refresh_engine_badges(self) -> None:
        mgr = ModelManager(self.config.models_dir)
        if mgr.all_ready():
            self.asr_badge.setText("已就绪")
            self.asr_badge.setObjectName("BadgeOk")
        else:
            self.asr_badge.setText("待下载")
            self.asr_badge.setObjectName("BadgeWarn")
        self.asr_badge.style().unpolish(self.asr_badge)
        self.asr_badge.style().polish(self.asr_badge)

        vp_count = VoiceprintDB(self.config.voiceprints_path).count()
        self.vp_badge.setText(f"{vp_count} 人" if vp_count > 0 else "未录入")
        self.vp_badge.setObjectName("BadgeOk" if vp_count > 0 else "BadgeWarn")
        self.vp_badge.style().unpolish(self.vp_badge)
        self.vp_badge.style().polish(self.vp_badge)

        if self.config.llm_provider == "openai_compatible":
            m_short = self.config.active_llm_model
            if len(m_short) > 14:
                m_short = m_short[:13] + "…"
            if self._llm_ok:
                self.llm_badge.setText(f"API·{m_short}")
                self.llm_badge.setObjectName("BadgeOk")
            else:
                self.llm_badge.setText("API未就绪")
                self.llm_badge.setObjectName("BadgeWarn")
        else:
            if self._llm_ok:
                m_short = self.config.ollama_model
                if len(m_short) > 14:
                    m_short = m_short[:13] + "…"
                self.llm_badge.setText(m_short if self._llm_models else "待拉取模型")
                self.llm_badge.setObjectName("BadgeOk" if self._llm_models else "BadgeWarn")
            else:
                self.llm_badge.setText("未连接")
                self.llm_badge.setObjectName("BadgeWarn")
        self.llm_badge.style().unpolish(self.llm_badge)
        self.llm_badge.style().polish(self.llm_badge)

    def _check_llm_async(self, auto_start_ollama: bool = False) -> None:
        self._llm_worker = _LLMStatusWorker(self.config, auto_start_ollama=auto_start_ollama)
        self._llm_worker.checked.connect(self._on_llm_checked)
        self._llm_worker.start()

    def _on_llm_checked(self, ok: bool, models: list, msg: str) -> None:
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
        dlg = ModelSetupDialog(self.config, self)
        dlg.exec()
        self.transcriber = OfflineMeetingTranscriber(self.config)
        self._refresh_engine_badges()

    def _open_voiceprint_dialog(self) -> None:
        dlg = VoiceprintDialog(self.config, self.transcriber, self)
        dlg.exec()
        self._refresh_engine_badges()

    def _open_glossary_dialog(self) -> None:
        dlg = GlossaryDialog(self.config, self)
        if dlg.exec() and dlg.apply_to_current and self.current_record and self.current_record.segments:
            glossary = Glossary.load(self.config.glossary_path)
            changed = 0
            for seg in self.current_record.segments:
                fixed = glossary.apply_to_text(seg.text)
                if fixed != seg.text:
                    seg.text = fixed
                    changed += 1
            if changed > 0:
                self.storage.save_meeting(self.current_record)
                self._render_transcript(self.current_record)
                self.status_lbl.setText(f"词典已保存，并自动修正当前逐字稿中的 {changed} 处用词。")
            else:
                self.status_lbl.setText("热词与纠错词典已保存，将在下次转写和生成纪要时自动生效。")

    def _open_llm_dialog(self) -> None:
        dlg = LLMSetupDialog(self.config, self)
        dlg.exec()
        self._check_llm_async()

    def _open_settings_dialog(self) -> None:
        old_data_dir = self.config.data_dir
        dlg = SettingsDialog(self.config, self)
        if dlg.exec():
            self.transcriber = OfflineMeetingTranscriber(self.config)
            if self.config.data_dir != old_data_dir:
                self.storage = MeetingStorage(self.config.data_dir)
                self._reload_history()

    # ------------------------------------------------------------------
    # Live Meeting Listening Lifecycle (Zero Permanent Audio)
    # ------------------------------------------------------------------

    def _on_mode_changed(self) -> None:
        self.config.record_mode = str(self.mode_combo.currentData())
        self.config.save()

    def _on_template_changed(self) -> None:
        self.config.summary_template_id = str(self.template_combo.currentData())
        self.config.save()

    def _on_title_edited(self) -> None:
        if self.current_record and not self.recorder.is_recording:
            new_title = self.title_edit.text().strip()
            if new_title and new_title != self.current_record.title:
                self.current_record.title = new_title
                self.storage.save_meeting(self.current_record)
                self._reload_history(select_id=self.current_record.meeting_id)

    def _prepare_new_session(self) -> None:
        if self.recorder.is_recording:
            return
        self.current_record = None
        self.history_list.clearSelection()
        self.title_edit.clear()
        self.transcript_view.clear()
        self.minutes_preview.clear()
        self.minutes_editor.blockSignals(True)
        self.minutes_editor.clear()
        self.minutes_editor.blockSignals(False)
        self.qa_view.clear()
        self.tr_count_lbl.setText("")
        self._update_meta(None)
        self.status_lbl.setText("已准备好新会议：输入主题（可选）后点击「开始记录」")

    def _toggle_recording(self) -> None:
        if self.recorder.is_recording:
            self._stop_recording_and_process()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        if self._is_processing():
            QMessageBox.information(self, "正在处理任务", "请等待当前转写或文档生成完成后再开始新记录。")
            return

        mode = str(self.mode_combo.currentData())
        temp_dir = Path(tempfile.mkdtemp(prefix=TEMP_CAPTURE_PREFIX))

        try:
            warnings = self.recorder.start(
                output_dir=temp_dir,
                mode=mode,
                mic_device_index=self.config.mic_device_index,
                loopback_device_index=self.config.loopback_device_index,
            )
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            QMessageBox.critical(self, "无法启动声音监听", str(exc))
            return

        self._temp_capture_dir = temp_dir
        self._active_capture_mode = mode
        self._active_capture_title = self.title_edit.text().strip()

        self.current_record = None
        self.history_list.clearSelection()
        self.transcript_view.clear()
        self.minutes_preview.clear()
        self.minutes_editor.blockSignals(True)
        self.minutes_editor.clear()
        self.minutes_editor.blockSignals(False)
        self.qa_view.clear()

        self.record_btn.setText("结束并生成纪要")
        self.record_btn.setObjectName("StopBtn")
        self.record_btn.setIcon(icons.icon("stop", "#FFFFFF"))
        repolish(self.record_btn)

        self.timer_lbl.setText("00:00:00")
        self.timer_lbl.setProperty("paused", False)
        repolish(self.timer_lbl)
        self.timer_lbl.setVisible(True)

        self.pause_btn.setText("暂停")
        self.pause_btn.setIcon(icons.icon("pause", C["ink"]))
        self.pause_btn.setVisible(True)
        self.mode_combo.setEnabled(False)
        self.mode_combo.setVisible(False)

        self.meter_box.setVisible(True)
        uses_mic = mode in ("dual", "mic")
        uses_sys = mode in ("dual", "system")
        self.mic_meter_icon.setVisible(uses_mic)
        self.mic_meter.setVisible(uses_mic)
        self.sys_meter_icon.setVisible(uses_sys)
        self.sys_meter.setVisible(uses_sys)
        self._rec_t0 = time.monotonic()
        self._set_status_state("recording")
        self.meta_lbl.setText(
            f"正在记录 · {MODE_LABELS.get(mode, '')} · 录音只在本机用于转写，结束后立即销毁"
        )

        self.setWindowIcon(create_app_icon(recording=True))
        self.tray_icon.setIcon(create_app_icon(recording=True))
        display_name = self._active_capture_title or "当前会议"
        self.tray_icon.setToolTip(f"{__app_name__} — 正在记录：{display_name}")
        self.tray_record_act.setText("停止记录并生成文档")
        self.tray_record_act.setIcon(icons.icon("stop", C["ink"]))
        self.tray_pause_act.setText("暂停记录")
        self.tray_pause_act.setIcon(icons.icon("pause", C["text2"]))
        self.tray_pause_act.setVisible(True)

        msg = f"正在记录「{display_name}」· 结束后自动转写并销毁临时音频"
        if warnings:
            msg += "（" + " ".join(warnings) + "）"
        self.status_lbl.setText(msg)
        self._notify_tray("开始会议记录", f"正在监听「{display_name}」（仅输出文字文档，不留存录音）")
        self.ui_timer.start()

    def _toggle_pause(self) -> None:
        if not self.recorder.is_recording:
            return
        if self.recorder.is_paused:
            self.recorder.resume()
            self.pause_btn.setText("暂停")
            self.pause_btn.setIcon(icons.icon("pause", C["ink"]))
            self.tray_pause_act.setText("暂停记录")
            self.tray_pause_act.setIcon(icons.icon("pause", C["text2"]))
            self.timer_lbl.setProperty("paused", False)
            repolish(self.timer_lbl)
            self._set_status_state("recording")
            self.status_lbl.setText("会议记录已继续…")
        else:
            self.recorder.pause()
            self.pause_btn.setText("继续")
            self.pause_btn.setIcon(icons.icon("play", C["ink"]))
            self.tray_pause_act.setText("继续记录")
            self.tray_pause_act.setIcon(icons.icon("play", C["text2"]))
            self.timer_lbl.setProperty("paused", True)
            repolish(self.timer_lbl)
            self._set_status_state("paused")
            self.status_lbl.setText("已暂停 · 点击「继续」恢复记录")

    def _update_recording_ui(self) -> None:
        if not self.recorder.is_recording:
            self.ui_timer.stop()
            return
        sec = self.recorder.elapsed_seconds()
        total = int(sec)
        h, rem = divmod(total, 3600)
        m, s = divmod(rem, 60)
        self.timer_lbl.setText(f"{h:02d}:{m:02d}:{s:02d}")
        mic_lvl, sys_lvl = self.recorder.get_levels()
        self.mic_meter.set_level(mic_lvl)
        self.sys_meter.set_level(sys_lvl)
        if not self.recorder.is_paused:
            self.status_dot.set_phase(((time.monotonic() - self._rec_t0) % 1.4) / 1.4)

    def _stop_recording_and_process(self) -> None:
        self.ui_timer.stop()
        temp_dir = self._temp_capture_dir
        self._temp_capture_dir = None
        try:
            res = self.recorder.stop(create_mixed=False)
        except Exception as exc:
            self._reset_recording_ui()
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            QMessageBox.critical(self, "停止记录失败", str(exc))
            return

        self._reset_recording_ui()

        if res.duration_seconds < 0.8:
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            self.status_lbl.setText("记录时长过短（不足 1 秒），已自动释放临时音频。")
            return

        if not self._ensure_models_before_transcribe():
            if temp_dir and temp_dir.exists():
                shutil.rmtree(temp_dir, ignore_errors=True)
            self.status_lbl.setText("未下载离线语音模型，已释放本次临时音频。")
            return

        title_input = self.title_edit.text().strip() or self._active_capture_title
        meeting_id, _, clean_title = self.storage.create_meeting_folder(title_input)
        record = MeetingRecord(
            meeting_id=meeting_id,
            title=clean_title,
            duration_seconds=res.duration_seconds,
            source_mode=res.mode,
            template_id=str(self.template_combo.currentData()),
        )
        self.storage.save_meeting(record)
        self.current_record = record
        self.title_edit.setText(clean_title)
        self._reload_history(select_id=record.meeting_id)

        self._launch_transcribe_worker(
            record=record,
            source_mode=res.mode,
            mic_path=res.mic_path,
            system_path=res.system_path,
            single_path="",
            temp_dir_to_delete=temp_dir,
        )

    def _reset_recording_ui(self) -> None:
        self.mic_meter.reset()
        self.sys_meter.reset()
        self.meter_box.setVisible(False)
        self.timer_lbl.setText("00:00:00")
        self.timer_lbl.setProperty("paused", False)
        repolish(self.timer_lbl)
        self.timer_lbl.setVisible(False)

        self.record_btn.setText("开始记录")
        self.record_btn.setObjectName("RecordBtn")
        self.record_btn.setIcon(icons.icon("record", "#FFFFFF"))
        repolish(self.record_btn)

        self.pause_btn.setVisible(False)
        self.mode_combo.setEnabled(True)
        self.mode_combo.setVisible(True)
        self._set_status_state("idle")
        self._update_meta(self.current_record)

        self.setWindowIcon(create_app_icon(recording=False))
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
            QMessageBox.information(self, "提示", "请先结束当前记录或处理任务，再导入文件。")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择要转为文档的音视频文件（仅读取转写，不拷贝音频）",
            "",
            "音视频文件 (*.wav *.mp3 *.m4a *.flac *.ogg *.aac *.wma *.mp4 *.mkv *.webm *.mov);;所有文件 (*.*)",
        )
        if file_path:
            self._import_audio_file(Path(file_path))

    def _import_audio_file(self, src: Path) -> None:
        if self.recorder.is_recording or self._is_processing():
            QMessageBox.information(self, "提示", "请等待当前任务完成后再导入。")
            return
        if not self._ensure_models_before_transcribe():
            return

        meeting_id, _, clean_title = self.storage.create_meeting_folder(src.stem)
        record = MeetingRecord(
            meeting_id=meeting_id,
            title=clean_title,
            source_mode="import",
            template_id=str(self.template_combo.currentData()),
        )
        self.storage.save_meeting(record)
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
        mgr = ModelManager(self.config.models_dir)
        if mgr.all_ready():
            return True
        ans = QMessageBox.question(
            self,
            "需要首次下载离线语音模型",
            "检测到离线语音识别与声纹模型尚未下载（总计约 200 MB，仅首次需要联网下载，之后 100% 离线可用）。\n\n"
            "是否现在打开模型管理窗口一键下载？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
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
    ) -> None:
        self._set_busy_ui(True, "正在离线转写文字、分离音色并匹配熟人声纹...")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(2)

        self._transcribe_worker = _TranscribeWorker(
            transcriber=self.transcriber,
            source_mode=source_mode,
            mic_path=mic_path,
            system_path=system_path,
            single_path=single_path,
            temp_dir_to_delete=temp_dir_to_delete,
        )
        self._transcribe_worker.progress.connect(self._on_transcribe_progress)
        self._transcribe_worker.finished_ok.connect(
            lambda segs, dur, embs: self._on_transcribe_done(record, segs, dur, embs)
        )
        self._transcribe_worker.failed.connect(self._on_transcribe_failed)
        self._transcribe_worker.start()

    def _on_transcribe_progress(self, pct: float, msg: str) -> None:
        self.progress_bar.setValue(min(100, max(0, int(pct))))
        self.status_lbl.setText(msg)

    def _on_transcribe_done(
        self,
        record: MeetingRecord,
        segments: list[TranscriptSegment],
        duration: float,
        speaker_embeddings: dict[str, list[float]],
    ) -> None:
        self._transcribe_worker = None
        record.segments = segments
        record.speaker_embeddings = speaker_embeddings
        if duration > 0:
            record.duration_seconds = duration
        self.storage.save_meeting(record)

        self._set_busy_ui(
            False,
            f"文字转写完成：共 {len(segments)} 段发言，{len(record.unique_speakers())} 位发言人（临时音频已销毁）",
        )
        self._reload_history(select_id=record.meeting_id)
        if self.current_record and self.current_record.meeting_id == record.meeting_id:
            self._render_transcript(record)
            self._update_meta(record)

        if not segments:
            QMessageBox.information(
                self,
                "未识别到语音",
                "本次监听中未检测到清晰人声。请确认在「应用设置」中选择了正确的麦克风和电脑输出设备。",
            )
            return

        self._notify_tray("文字记录完成", f"「{record.title}」已提取 {len(segments)} 段发言（未保存录音）")

        if self.config.auto_summarize_after_transcribe:
            self._start_summarize(record, fallback_if_unavailable=True)

    def _on_transcribe_failed(self, err: str) -> None:
        self._transcribe_worker = None
        self._set_busy_ui(False, f"转写中断：{err}")
        if "取消" not in err:
            QMessageBox.warning(self, "转写失败", err)

    # ------------------------------------------------------------------
    # LLM Summarization & Instruction-Based Document Refinement
    # ------------------------------------------------------------------

    def _verify_llm_ready(self) -> tuple[bool, str]:
        ok, models, msg = check_active_llm_status(self.config)
        self._llm_ok = ok
        self._llm_models = models
        self._refresh_engine_badges()

        if self.config.llm_provider == "ollama":
            if not ok:
                return False, msg
            if not models:
                return False, "Ollama 运行中，但尚未拉取任何模型（建议拉取 qwen2.5:7b）。"
            if self.config.ollama_model not in models:
                self.config.ollama_model = models[0]
                self.config.save()
                self._refresh_engine_badges()
            return True, ""

        if not ok:
            return False, msg
        return True, ""

    def _start_summarize_current(self) -> None:
        if not self.current_record or not self.current_record.segments:
            QMessageBox.information(self, "暂无文字内容", "请先记录会议或导入文件完成转写，再生成会议纪要。")
            return
        if self._is_processing():
            return
        self._start_summarize(self.current_record, fallback_if_unavailable=False)

    def _start_refine_minutes(self) -> None:
        if not self.current_record or (
            not self.current_record.segments and not self.current_record.minutes_markdown.strip()
        ):
            QMessageBox.information(self, "提示", "请先准备会议逐字稿或纪要草稿，再使用指令润色。")
            return
        if self._is_processing():
            return

        presets = [
            "精简篇幅，压缩为一页以内可直接发给领导的正式汇报版",
            "结合原始逐字稿补充更详细的讨论过程、具体数据和时间点引用",
            "重点强化「待办事项」表格，细化每项任务的交付标准与责任人",
            "调整为更正式严谨的书面公文风格，消除所有口语化表达",
        ]
        instruction, ok = QInputDialog.getItem(
            self,
            "指令润色 / 改写会议纪要",
            "请选择常用改写指令，或直接输入你的自定义修改要求：",
            presets,
            0,
            True,
        )
        if not ok or not instruction.strip():
            return

        ready, err = self._verify_llm_ready()
        if not ready:
            QMessageBox.warning(self, "大模型未就绪", f"{err}\n\n请先点击左下角「模型 / API」完成配置。")
            return

        self._run_minutes_worker(self.current_record, refine_instruction=instruction.strip())

    def _start_summarize(self, record: MeetingRecord, fallback_if_unavailable: bool = False) -> None:
        ready, err = self._verify_llm_ready()
        if not ready:
            basic = build_offline_basic_minutes(record)
            record.minutes_markdown = basic
            record.llm_model_used = "离线基础整理（待配置大模型）"
            self.storage.save_meeting(record)
            if self.current_record and self.current_record.meeting_id == record.meeting_id:
                self._render_minutes(record)
            if fallback_if_unavailable:
                self.status_lbl.setText(
                    "大模型尚未就绪，已先生成基础整理版；点击左下角「模型 / API」配置本地 Ollama 或云端 API 即可生成完整文档。"
                )
            else:
                ans = QMessageBox.question(
                    self,
                    "纪要大模型尚未就绪",
                    f"{err}\n\n已先为你生成「基础整理版」文档。是否现在打开「模型 / API」配置本地 Ollama 或 DeepSeek/通义千问 API？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self._open_llm_dialog()
            return

        self._run_minutes_worker(record, refine_instruction=None)

    def _run_minutes_worker(self, record: MeetingRecord, refine_instruction: str | None) -> None:
        template_id = str(self.template_combo.currentData())
        record.template_id = template_id

        model_label = self.config.active_llm_model
        action_label = "润色改写" if refine_instruction else "生成会议纪要"
        self._set_busy_ui(True, f"正在调用 {model_label} {action_label}...")
        self.progress_bar.setRange(0, 0)
        self.right_tabs.setCurrentIndex(0)

        self.edit_toggle_btn.blockSignals(True)
        self.edit_toggle_btn.setChecked(True)
        self.edit_toggle_btn.setText("预览")
        self.edit_toggle_btn.blockSignals(False)
        self.minutes_stack.setCurrentIndex(1)
        self.minutes_editor.blockSignals(True)
        self.minutes_editor.clear()
        self.minutes_editor.blockSignals(False)

        self._summarize_worker = _SummarizeWorker(
            self.config,
            record,
            template_id,
            refine_instruction=refine_instruction,
        )
        self._summarize_worker.token.connect(self._on_summary_token)
        self._summarize_worker.status.connect(lambda msg: self.status_lbl.setText(msg))
        self._summarize_worker.finished_ok.connect(lambda md: self._on_summary_done(record, md))
        self._summarize_worker.failed.connect(self._on_summary_failed)
        self._summarize_worker.start()

    def _on_summary_token(self, chunk: str) -> None:
        self.minutes_editor.blockSignals(True)
        cursor = self.minutes_editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        cursor.insertText(chunk)
        self.minutes_editor.setTextCursor(cursor)
        self.minutes_editor.ensureCursorVisible()
        self.minutes_editor.blockSignals(False)

    def _on_summary_done(self, record: MeetingRecord, md_text: str) -> None:
        self._summarize_worker = None
        record.minutes_markdown = md_text
        provider_tag = "Ollama" if self.config.llm_provider == "ollama" else self.config.llm_preset.upper()
        record.llm_model_used = f"{provider_tag} / {self.config.active_llm_model}"
        self.storage.save_meeting(record)

        self._set_busy_ui(False, f"会议纪要文档已完成（{record.llm_model_used}）")
        self._reload_history(select_id=record.meeting_id)

        if self.current_record and self.current_record.meeting_id == record.meeting_id:
            self._render_minutes(record)
            self._update_meta(record)
            self.edit_toggle_btn.blockSignals(True)
            self.edit_toggle_btn.setChecked(False)
            self.edit_toggle_btn.setText("编辑")
            self.edit_toggle_btn.blockSignals(False)
            self.minutes_stack.setCurrentIndex(0)

        self._notify_tray("会议纪要文档已生成", f"「{record.title}」文档已就绪，可直接导出 Word 或 Markdown。")

    def _on_summary_failed(self, err: str) -> None:
        self._summarize_worker = None
        self._set_busy_ui(False, f"文档生成中断：{err}")
        if "取消" not in err:
            QMessageBox.warning(self, "生成纪要失败", err)

    # ------------------------------------------------------------------
    # Ask This Meeting (Multi-turn Grounded Q&A)
    # ------------------------------------------------------------------

    def _ask_question(self, question: str) -> None:
        q = question.strip()
        if not q:
            return
        if not self.current_record or (
            not self.current_record.segments and not self.current_record.minutes_markdown.strip()
        ):
            QMessageBox.information(self, "提示", "请先选中一场已有文字记录的会议，再进行提问。")
            return
        if self._is_processing():
            return

        ready, err = self._verify_llm_ready()
        if not ready:
            QMessageBox.warning(self, "大模型未就绪", f"{err}\n\n请先点击左下角「模型 / API」完成配置。")
            return

        self.qa_input.clear()
        self.right_tabs.setCurrentIndex(1)
        self._pending_qa_question = q
        self._qa_stream_buf = []
        self._render_qa_history(self.current_record, streaming_q=q, streaming_a="正在查阅逐字稿并思考...")

        self._set_busy_ui(True, f"正在基于会议逐字稿回答：{q[:24]}...")
        self.progress_bar.setRange(0, 0)

        self._ask_worker = _AskMeetingWorker(
            self.config,
            self.current_record,
            q,
            self.current_record.qa_history,
        )
        self._ask_worker.token.connect(self._on_qa_token)
        self._ask_worker.finished_ok.connect(
            lambda ans: self._on_qa_done(self.current_record, q, ans)  # type: ignore[arg-type]
        )
        self._ask_worker.failed.connect(self._on_qa_failed)
        self._ask_worker.start()

    def _on_qa_token(self, chunk: str) -> None:
        self._qa_stream_buf.append(chunk)
        if self.current_record:
            self._render_qa_history(
                self.current_record,
                streaming_q=self._pending_qa_question,
                streaming_a="".join(self._qa_stream_buf),
            )

    def _on_qa_done(self, record: MeetingRecord, question: str, answer: str) -> None:
        self._ask_worker = None
        record.qa_history.append({"role": "user", "content": question})
        record.qa_history.append({"role": "assistant", "content": answer})
        self.storage.save_meeting(record)
        self._set_busy_ui(False, "追问已回答完毕，可点击「将最新回答追加到纪要」纳入正式文档。")
        if self.current_record and self.current_record.meeting_id == record.meeting_id:
            self._render_qa_history(record)

    def _on_qa_failed(self, err: str) -> None:
        self._ask_worker = None
        self._set_busy_ui(False, f"提问中断：{err}")
        if self.current_record:
            self._render_qa_history(self.current_record)
        if "取消" not in err:
            QMessageBox.warning(self, "提问失败", err)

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

        if not items:
            self.qa_view.clear()
            return

        self.qa_view.setHtml(build_qa_html(items, streaming=streaming_q is not None))
        sb = self.qa_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _append_last_qa_to_minutes(self) -> None:
        if not self.current_record or not self.current_record.qa_history:
            QMessageBox.information(self, "提示", "当前还没有问答记录可追加。")
            return
        last_q = ""
        last_a = ""
        for msg in reversed(self.current_record.qa_history):
            if msg["role"] == "assistant" and not last_a:
                last_a = msg["content"]
            elif msg["role"] == "user" and last_a and not last_q:
                last_q = msg["content"]
                break
        if not last_a:
            return
        addition = f"\n\n---\n\n### 补充问答：{last_q}\n\n{last_a.strip()}"
        self.current_record.minutes_markdown = (self.current_record.minutes_markdown or "").rstrip() + addition
        self.storage.save_meeting(self.current_record)
        self._render_minutes(self.current_record)
        self.right_tabs.setCurrentIndex(0)
        self.status_lbl.setText("已将该条问答补充写入会议纪要文档。")

    def _clear_qa_history(self) -> None:
        if not self.current_record:
            return
        self.current_record.qa_history = []
        self.storage.save_meeting(self.current_record)
        self.qa_view.clear()

    # ------------------------------------------------------------------
    # Busy State & Cancellation
    # ------------------------------------------------------------------

    def _is_processing(self) -> bool:
        return bool(
            (self._transcribe_worker and self._transcribe_worker.isRunning())
            or (self._summarize_worker and self._summarize_worker.isRunning())
            or (self._ask_worker and self._ask_worker.isRunning())
        )

    def _set_busy_ui(self, busy: bool, status_text: str) -> None:
        self.status_lbl.setText(status_text)
        self.progress_bar.setVisible(busy)
        self.cancel_task_btn.setVisible(busy)
        self.record_btn.setEnabled(not busy)
        self.summarize_btn.setEnabled(not busy)
        self.refine_btn.setEnabled(not busy)
        self.qa_send_btn.setEnabled(not busy)
        if not busy:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        if not self.recorder.is_recording:
            self._set_status_state("busy" if busy else "idle")

    def _set_status_state(self, state: str) -> None:
        """idle | recording | paused | busy — tints the status strip and its light."""
        self.status_strip.setProperty("state", state)
        repolish(self.status_strip, recursive=True)
        self.status_dot.set_color(
            {"recording": C["red"], "paused": C["amber_dot"], "busy": C["blue"]}.get(state, C["green_dot"])
        )
        if state != "recording":
            self.status_dot.set_phase(None)

    def _update_meta(self, record: MeetingRecord | None) -> None:
        if record is None:
            self.meta_lbl.setText("新会议 · 主题可留空（按开始时间自动命名）· 录音只在本机转写，转写完即销毁")
            return
        parts: list[str] = []
        dt = parse_created(record.created_at)
        if dt is not None:
            day = f"{dt.month}月{dt.day}日" if dt.year == datetime.now().year else f"{dt.year}年{dt.month}月{dt.day}日"
            parts.append(f"{day} {dt:%H:%M}")
        if record.duration_seconds > 0:
            parts.append(f"时长 {format_timestamp(record.duration_seconds)}")
        n_spk = len(record.unique_speakers())
        if n_spk:
            parts.append(f"{n_spk} 位发言人")
        if MODE_LABELS.get(record.source_mode):
            parts.append(MODE_LABELS[record.source_mode])
        if record.minutes_markdown.strip() and record.llm_model_used:
            parts.append(f"纪要：{record.llm_model_used}")
        self.meta_lbl.setText("  ·  ".join(parts))

    def _cancel_background_tasks(self) -> None:
        if self._transcribe_worker and self._transcribe_worker.isRunning():
            self._transcribe_worker.cancel()
            self.status_lbl.setText("正在取消转写任务...")
        if self._summarize_worker and self._summarize_worker.isRunning():
            self._summarize_worker.cancel()
            self.status_lbl.setText("正在取消纪要生成...")
        if self._ask_worker and self._ask_worker.isRunning():
            self._ask_worker.cancel()
            self.status_lbl.setText("正在取消提问...")

    # ------------------------------------------------------------------
    # History & Display Rendering
    # ------------------------------------------------------------------

    def _reload_history(self, select_id: str | None = None) -> None:
        records = self.storage.list_meetings()
        self.history_list.blockSignals(True)
        self.history_list.clear()
        target_row = -1
        last_group = None
        for rec in records:
            group = history_group(rec.created_at)
            if group != last_group:
                header = QListWidgetItem(group)
                header.setData(ROLE_KIND, "header")
                header.setFlags(Qt.ItemFlag.NoItemFlags)
                self.history_list.addItem(header)
                last_group = group
            item = QListWidgetItem(rec.title)
            item.setData(Qt.ItemDataRole.UserRole, rec.meeting_id)
            item.setData(ROLE_KIND, "meeting")
            item.setData(ROLE_META, history_meta(rec, group))
            item.setData(ROLE_STATUS, history_status(rec))
            item.setToolTip(rec.title)
            self.history_list.addItem(item)
            if select_id and rec.meeting_id == select_id:
                target_row = self.history_list.count() - 1
        if not records:
            empty = QListWidgetItem("还没有会议记录\n点击右上角「开始记录」或导入音视频")
            empty.setData(ROLE_KIND, "empty")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            self.history_list.addItem(empty)
        if target_row >= 0:
            self.history_list.setCurrentRow(target_row)
        self.history_list.blockSignals(False)
        self._apply_history_filter(self.search_edit.text())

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
                match = not needle or needle in haystack
                item.setHidden(not match)
                header_visible = header_visible or match
        if header is not None:
            header.setHidden(not header_visible)

    def _on_history_selected(self, current: QListWidgetItem | None, previous) -> None:
        if current is None or self.recorder.is_recording or self._is_processing():
            return
        mid = current.data(Qt.ItemDataRole.UserRole)
        if not mid:
            return
        rec = self.storage.load_meeting(mid)
        if rec:
            self.current_record = rec
            self._display_record(rec)
            self.status_lbl.setText(IDLE_STATUS)

    def _show_history_context_menu(self, pos) -> None:
        item = self.history_list.itemAt(pos)
        if not item or not item.data(Qt.ItemDataRole.UserRole):
            return
        mid = item.data(Qt.ItemDataRole.UserRole)
        rec = self.storage.load_meeting(mid)
        if not rec:
            return

        menu = QMenu(self)
        act_rename = menu.addAction(icons.icon("pencil", C["text2"]), "重命名会议")
        act_folder = menu.addAction(icons.icon("folder", C["text2"]), "打开文档文件夹")
        menu.addSeparator()
        act_del = menu.addAction(icons.icon("trash", C["red_text"]), "删除此会议文档")

        chosen = menu.exec(self.history_list.mapToGlobal(pos))
        if chosen == act_rename:
            new_title, ok = QInputDialog.getText(self, "重命名会议", "请输入新会议主题：", text=rec.title)
            if ok and new_title.strip():
                rec.title = new_title.strip()
                self.storage.save_meeting(rec)
                if self.current_record and self.current_record.meeting_id == rec.meeting_id:
                    self.current_record = rec
                    self.title_edit.setText(rec.title)
                self._reload_history(select_id=rec.meeting_id)
        elif chosen == act_folder:
            folder = self.storage.meeting_dir(mid)
            if folder.exists():
                subprocess.Popen(["explorer", str(folder)])
        elif chosen == act_del:
            ans = QMessageBox.question(
                self,
                "确认删除",
                f"确定永久删除会议文档「{rec.title}」吗？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans == QMessageBox.StandardButton.Yes:
                self.storage.delete_meeting(mid)
                if self.current_record and self.current_record.meeting_id == mid:
                    self._prepare_new_session()
                self._reload_history()

    def _display_record(self, record: MeetingRecord) -> None:
        self.title_edit.setText(record.title)
        self.title_edit.setCursorPosition(0)
        self._update_meta(record)
        ti = self.template_combo.findData(record.template_id)
        if ti >= 0:
            self.template_combo.blockSignals(True)
            self.template_combo.setCurrentIndex(ti)
            self.template_combo.blockSignals(False)
        self._render_transcript(record)
        self._render_minutes(record)
        self._render_qa_history(record)

    def _render_transcript(self, record: MeetingRecord) -> None:
        n_seg = len(record.segments)
        n_spk = len(record.unique_speakers())
        self.tr_count_lbl.setText(f"{n_spk} 位发言人 · {n_seg} 段" if n_seg else "")

        if not record.segments:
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

    def _toggle_minutes_edit_mode(self, checked: bool) -> None:
        if checked:
            self.edit_toggle_btn.setText("预览")
            self.minutes_stack.setCurrentIndex(1)
        else:
            self.edit_toggle_btn.setText("编辑")
            md = self.minutes_editor.toPlainText()
            self.minutes_preview.set_markdown(md)
            if self.current_record:
                self.current_record.minutes_markdown = md
                self.storage.save_meeting(self.current_record)
            self.minutes_stack.setCurrentIndex(0)

    def _on_minutes_editor_changed(self) -> None:
        if self.current_record and not self._is_processing():
            self.current_record.minutes_markdown = self.minutes_editor.toPlainText()

    # ------------------------------------------------------------------
    # Speaker Renaming + Auto-Enroll Voiceprints, Copy & Export
    # ------------------------------------------------------------------

    def _rename_speakers(self) -> None:
        if not self.current_record or not self.current_record.segments:
            QMessageBox.information(self, "提示", "当前没有已识别的发言人。")
            return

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
            updated_md = self.current_record.minutes_markdown
            for sp in speakers:
                old_name = old_resolved[sp]
                new_name = self.current_record.resolved_speaker(sp)
                if old_name and new_name and old_name != new_name:
                    updated_md = updated_md.replace(old_name, new_name)
            self.current_record.minutes_markdown = updated_md

        self.storage.save_meeting(self.current_record)
        self._render_transcript(self.current_record)
        self._render_minutes(self.current_record)
        self._refresh_engine_badges()

        if enrolled_names:
            self.status_lbl.setText(
                f"发言人已重命名，并已将 {'、'.join(enrolled_names)} 存入本地声纹库（下次开会自动认出）！"
            )
        else:
            self.status_lbl.setText("发言人名称已更新并保存。")

    def _copy_transcript(self) -> None:
        if not self.current_record or not self.current_record.segments:
            return
        QApplication.clipboard().setText(
            self.current_record.format_transcript_text(include_timestamps=True)
        )
        self.status_lbl.setText("已复制完整发言人逐字稿到剪贴板。")

    def _copy_minutes(self) -> None:
        if not self.current_record or not self.current_record.minutes_markdown.strip():
            return
        QApplication.clipboard().setText(self.current_record.minutes_markdown)
        self.status_lbl.setText("已复制会议纪要文档到剪贴板。")

    def _export_markdown(self) -> None:
        if not self.current_record:
            QMessageBox.information(self, "提示", "当前没有可导出的会议文档。")
            return
        default_name = f"{self.current_record.title}_会议纪要.md"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 Markdown 会议纪要",
            str(Path.home() / "Desktop" / default_name),
            "Markdown 文件 (*.md)",
        )
        if not out_path:
            return
        try:
            saved = export_to_markdown(
                self.current_record,
                out_path,
                include_transcript=self.config.export_include_transcript,
            )
            self.status_lbl.setText(f"已导出 Markdown：{saved}")
            QMessageBox.information(self, "导出成功", f"Markdown 会议纪要已保存至：\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))

    def _export_word(self) -> None:
        if not self.current_record:
            QMessageBox.information(self, "提示", "当前没有可导出的会议文档。")
            return
        default_name = f"{self.current_record.title}_会议纪要.docx"
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 Word 会议纪要",
            str(Path.home() / "Desktop" / default_name),
            "Word 文档 (*.docx)",
        )
        if not out_path:
            return
        try:
            saved = export_to_docx(
                self.current_record,
                out_path,
                include_transcript=self.config.export_include_transcript,
            )
            self.status_lbl.setText(f"已导出 Word 文档：{saved}")
            QMessageBox.information(self, "导出成功", f"Word 会议纪要已保存至：\n{saved}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
