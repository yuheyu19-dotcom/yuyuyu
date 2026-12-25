"""Dialogs: model downloader, LLM/API setup, voiceprint DB, glossary, speaker naming, settings."""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app import __app_name__, __version__
from app.audio_recorder import list_audio_devices
from app.config import AppConfig
from app.glossary import Glossary
from app.model_manager import MODEL_SPECS, ModelManager
from app.summarizer import (
    CLOUD_API_PRESETS,
    SUMMARY_TEMPLATES,
    check_cloud_api_status,
    check_ollama_status,
    load_custom_templates,
    pull_ollama_model,
    save_custom_templates,
    start_local_ollama_background,
)
from app.models import SummaryTemplate
from app.transcriber import OfflineMeetingTranscriber
from app.ui import icons
from app.ui.components import divider
from app.ui.feedback import AppDialog, FormDialog, ToggleSwitch, ask_text, confirm, inform
from app.ui.styles import C, create_app_icon, emphasize, polish_combos, repolish
from app.voiceprint_db import VoiceprintDB


# ---------------------------------------------------------------------------
# Offline ONNX Model Download Dialog
# ---------------------------------------------------------------------------


_winding_down: list[QThread] = []


def _stop_worker(worker) -> None:
    """Cancel a dialog's background download; keep it referenced until it has really ended."""
    _winding_down[:] = [w for w in _winding_down if w.isRunning()]
    if worker is not None and worker.isRunning():
        worker.cancel()
        if not worker.wait(1500):
            _winding_down.append(worker)


class _ModelDownloadWorker(QThread):
    progress = Signal(str, int, int, str)
    finished_ok = Signal()
    failed = Signal(str)

    def __init__(self, models_dir: str) -> None:
        super().__init__()
        self.models_dir = models_dir
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            mgr = ModelManager(self.models_dir)
            mgr.ensure_all_models(
                progress_cb=lambda k, d, t, msg: self.progress.emit(k, d, t, msg),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class ModelSetupDialog(AppDialog):
    """Shows local sherpa-onnx model status and lets the user download all with one click."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._worker: _ModelDownloadWorker | None = None
        self.setWindowTitle("离线语音模型")
        self.setMinimumWidth(620)
        self._build_ui()
        self._refresh_status()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)

        intro = QLabel(
            "所有语音识别与说话人声纹提取均在本地 CPU 离线运行（总计约 200 MB），下载一次后断网即可永久使用，不占用显卡显存。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        layout.addWidget(intro)

        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("模型存放目录："))
        self.dir_edit = QLineEdit(self.config.models_dir)
        dir_row.addWidget(self.dir_edit, 1)
        browse_btn = QPushButton("更改目录")
        browse_btn.clicked.connect(self._browse_dir)
        dir_row.addWidget(browse_btn)
        layout.addLayout(dir_row)

        self.status_labels: dict[str, QLabel] = {}
        card = QFrame()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(16, 14, 16, 14)
        card_layout.setSpacing(14)
        for spec in MODEL_SPECS:
            row = QHBoxLayout()
            left = QVBoxLayout()
            left.setSpacing(2)
            title = QLabel(f"{spec.display_name}  ({spec.approx_mb:.1f} MB)")
            emphasize(title)
            desc = QLabel(spec.description)
            desc.setObjectName("MutedLabel")
            desc.setWordWrap(True)
            left.addWidget(title)
            left.addWidget(desc)

            badge = QLabel("检查中")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setFixedWidth(74)
            self.status_labels[spec.key] = badge

            row.addLayout(left, 1)
            row.addWidget(badge, 0, Qt.AlignmentFlag.AlignVCenter)
            card_layout.addLayout(row)
        layout.addWidget(card)

        self.progress_label = QLabel("")
        self.progress_label.setObjectName("MutedLabel")
        layout.addWidget(self.progress_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        btn_row = QHBoxLayout()
        self.download_btn = QPushButton("一键下载缺失的离线模型")
        self.download_btn.setObjectName("PrimaryBtn")
        self.download_btn.clicked.connect(self._start_download)

        self.cancel_dl_btn = QPushButton("取消下载")
        self.cancel_dl_btn.setVisible(False)
        self.cancel_dl_btn.clicked.connect(self._cancel_download)

        open_dir_btn = QPushButton("打开模型目录")
        open_dir_btn.clicked.connect(self._open_dir)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)

        btn_row.addWidget(self.download_btn)
        btn_row.addWidget(self.cancel_dl_btn)
        btn_row.addWidget(open_dir_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _browse_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择模型保存目录", self.dir_edit.text())
        if chosen:
            self.dir_edit.setText(chosen)
            self.config.models_dir = chosen
            self.config.save()
            self._refresh_status()

    def _open_dir(self) -> None:
        p = Path(self.dir_edit.text().strip() or self.config.models_dir)
        p.mkdir(parents=True, exist_ok=True)
        subprocess.Popen(["explorer", str(p)])

    def _refresh_status(self) -> None:
        mgr = ModelManager(self.dir_edit.text().strip() or self.config.models_dir)
        all_ok = True
        for spec, ready in mgr.get_status():
            lbl = self.status_labels[spec.key]
            if ready:
                lbl.setText("已就绪")
                lbl.setObjectName("BadgeOk")
            else:
                lbl.setText("未下载")
                lbl.setObjectName("BadgeWarn")
                all_ok = False
            lbl.style().unpolish(lbl)
            lbl.style().polish(lbl)

        if all_ok:
            self.download_btn.setText("全部离线模型已就绪")
            self.download_btn.setEnabled(False)
            self.progress_label.setText("所有离线识别与说话人声纹模型均已安装完毕，可完全离线使用。")
        else:
            self.download_btn.setText("一键下载缺失的离线模型")
            self.download_btn.setEnabled(True)

    def _start_download(self) -> None:
        target_dir = self.dir_edit.text().strip()
        if not target_dir:
            return
        self.config.models_dir = target_dir
        self.config.save()

        self.download_btn.setEnabled(False)
        self.cancel_dl_btn.setVisible(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.progress_label.setText("正在准备下载...")

        self._worker = _ModelDownloadWorker(target_dir)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _cancel_download(self) -> None:
        if self._worker:
            self._worker.cancel()
            self.progress_label.setText("正在取消下载...")

    def _on_progress(self, key: str, done: int, total: int, msg: str) -> None:
        self.progress_label.setText(msg)
        if total > 0:
            self.progress_bar.setValue(min(100, int(done * 100 / total)))
        self._refresh_status()
        self.download_btn.setEnabled(False)

    def _on_finished(self) -> None:
        self._worker.wait()  # result signal arrives just before the thread ends
        self._worker = None
        self.cancel_dl_btn.setVisible(False)
        self.progress_bar.setValue(100)
        self._refresh_status()
        inform(self, "语音模型准备好了", "现在断网也能把会议转成文字了。")

    def _on_failed(self, err: str) -> None:
        self._worker.wait()  # result signal arrives just before the thread ends
        self._worker = None
        self.cancel_dl_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.progress_label.setText(f"提示：{err}")
        self._refresh_status()
        if "取消" not in err:
            inform(self, "下载没有完成", err, kind="warn")

    def done(self, result: int) -> None:  # every way of closing ends here
        _stop_worker(self._worker)
        super().done(result)


# ---------------------------------------------------------------------------
# Dual-Engine LLM Setup Dialog (Local Ollama + Cloud OpenAI-Compatible APIs)
# ---------------------------------------------------------------------------


class _OllamaPullWorker(QThread):
    progress = Signal(int, int, str)
    finished_ok = Signal(str)
    failed = Signal(str)

    def __init__(self, base_url: str, model_name: str) -> None:
        super().__init__()
        self.base_url = base_url
        self.model_name = model_name
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            pull_ollama_model(
                self.base_url,
                self.model_name,
                progress_cb=lambda c, t, msg: self.progress.emit(c, t, msg),
                cancel_event=self.cancel_event,
            )
            self.finished_ok.emit(self.model_name)
        except Exception as exc:
            self.failed.emit(str(exc))


class LLMSetupDialog(FormDialog):
    """Unified dialog supporting both 100% Local Ollama and Cloud OpenAI-compatible APIs."""

    unsaved_text = "现在关闭，纪要仍会用原来的大模型来写。要保存刚才的设置吗？"

    RECOMMENDED_OLLAMA = [
        ("qwen2.5:7b", "通义千问 2.5 7B（约 4.7GB，RTX 3060 6GB 强烈推荐）"),
        ("qwen3:8b", "通义千问 3 8B（约 5.2GB，新一代中文推理与总结模型）"),
        ("qwen2.5:3b", "通义千问 2.5 3B（约 1.9GB，轻量极速，适合轻薄本）"),
        ("deepseek-r1:7b", "DeepSeek-R1 7B（约 4.7GB，深度逻辑分析）"),
    ]

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._pull_worker: _OllamaPullWorker | None = None
        self.setWindowTitle("纪要大模型")
        self.setMinimumWidth(650)
        self._build_ui()
        self._refresh_ollama()
        self.mark_clean()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)

        # Provider radio bar
        mode_card = QFrame()
        mode_card.setObjectName("Card")
        mode_row = QHBoxLayout(mode_card)
        mode_row.setContentsMargins(14, 10, 14, 10)
        mode_row.addWidget(QLabel("当前启用引擎："))
        self.radio_ollama = QRadioButton("Ollama（建议连接本机服务）")
        self.radio_cloud = QRadioButton("云端 / OpenAI 兼容 API（DeepSeek / 通义千问等，无独显可用）")
        mode_row.addWidget(self.radio_ollama)
        mode_row.addWidget(self.radio_cloud)
        mode_row.addStretch()
        layout.addWidget(mode_card)

        self.tabs = QTabWidget()

        # ---- Tab 1: Local Ollama ----
        ollama_tab = QWidget()
        ov = QVBoxLayout(ollama_tab)
        ov.setContentsMargins(6, 10, 6, 6)
        ov.setSpacing(10)

        conn_group = QGroupBox("本地 Ollama 服务状态")
        conn_form = QFormLayout(conn_group)
        conn_form.setHorizontalSpacing(14)
        conn_form.setVerticalSpacing(10)

        url_row = QHBoxLayout()
        self.ollama_url_edit = QLineEdit(self.config.ollama_base_url)
        refresh_btn = QPushButton("检测连接")
        refresh_btn.clicked.connect(self._refresh_ollama)
        url_row.addWidget(self.ollama_url_edit, 1)
        url_row.addWidget(refresh_btn)
        conn_form.addRow("服务地址：", url_row)

        self.ollama_status_lbl = QLabel("检测中...")
        conn_form.addRow("当前状态：", self.ollama_status_lbl)

        self.installed_combo = QComboBox()
        self.installed_combo.setEditable(True)
        self.installed_combo.setCurrentText(self.config.ollama_model)
        conn_form.addRow("使用模型：", self.installed_combo)
        ov.addWidget(conn_group)

        pull_group = QGroupBox("拉取本地中文大模型")
        pull_v = QVBoxLayout(pull_group)
        pull_row = QHBoxLayout()
        self.rec_combo = QComboBox()
        for name, desc in self.RECOMMENDED_OLLAMA:
            self.rec_combo.addItem(f"{name}  —  {desc}", name)
        self.pull_btn = QPushButton("拉取模型")
        self.pull_btn.setObjectName("PrimaryBtn")
        self.pull_btn.clicked.connect(self._start_pull)
        self.cancel_pull_btn = QPushButton("取消")
        self.cancel_pull_btn.setVisible(False)
        self.cancel_pull_btn.clicked.connect(self._cancel_pull)
        pull_row.addWidget(self.rec_combo, 1)
        pull_row.addWidget(self.pull_btn)
        pull_row.addWidget(self.cancel_pull_btn)
        pull_v.addLayout(pull_row)

        self.pull_status = QLabel("")
        self.pull_status.setObjectName("MutedLabel")
        pull_v.addWidget(self.pull_status)

        self.pull_bar = QProgressBar()
        self.pull_bar.setRange(0, 100)
        self.pull_bar.setVisible(False)
        pull_v.addWidget(self.pull_bar)
        ov.addWidget(pull_group)

        guide_group = QGroupBox("尚未安装 Ollama？")
        gv = QVBoxLayout(guide_group)
        tip = QLabel(
            "安装时优先沿用 OLLAMA_MODELS。未设置时优先使用 E 盘，没有 E 盘则使用用户目录。"
            "安装完毕后点上方「检测连接」即可拉取 qwen2.5:7b。"
        )
        tip.setWordWrap(True)
        tip.setObjectName("MutedLabel")
        gv.addWidget(tip)

        install_row = QHBoxLayout()
        winget_btn = QPushButton("打开终端安装 Ollama")
        winget_btn.clicked.connect(self._launch_install_terminal)
        start_btn = QPushButton("启动本机 Ollama")
        start_btn.clicked.connect(self._start_ollama_service)
        install_row.addWidget(winget_btn)
        install_row.addWidget(start_btn)
        install_row.addStretch()
        gv.addLayout(install_row)
        ov.addWidget(guide_group)

        # ---- Tab 2: Cloud / OpenAI-Compatible API ----
        cloud_tab = QWidget()
        cv = QVBoxLayout(cloud_tab)
        cv.setContentsMargins(6, 10, 6, 6)
        cv.setSpacing(10)

        cloud_intro = QLabel(
            "如果希望更强的长文总结质量，或分享给无独立显卡的同事使用，可直接配置 DeepSeek、通义千问等 OpenAI 兼容 API（发送逐字稿、相关纪要、热词及提问等文字，不上传录音文件）。"
        )
        cloud_intro.setWordWrap(True)
        cloud_intro.setObjectName("MutedLabel")
        cv.addWidget(cloud_intro)

        api_group = QGroupBox("API 接口配置")
        af = QFormLayout(api_group)
        af.setHorizontalSpacing(14)
        af.setVerticalSpacing(10)

        self.preset_combo = QComboBox()
        for preset in CLOUD_API_PRESETS:
            self.preset_combo.addItem(preset.name, preset.id)
        pi = self.preset_combo.findData(self.config.llm_preset)
        if pi >= 0:
            self.preset_combo.setCurrentIndex(pi)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        af.addRow("服务商预设：", self.preset_combo)

        self.preset_hint_lbl = QLabel("")
        self.preset_hint_lbl.setObjectName("MutedLabel")
        self.preset_hint_lbl.setWordWrap(True)
        af.addRow("", self.preset_hint_lbl)

        self.cloud_url_edit = QLineEdit(self.config.cloud_base_url)
        af.addRow("API Base URL：", self.cloud_url_edit)

        key_row = QHBoxLayout()
        self.api_key_edit = QLineEdit(self.config.openai_api_key)
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("输入 sk-...（本地兼容服务可留空）")
        self.show_key_btn = QPushButton("显示")
        self.show_key_btn.setCheckable(True)
        self.show_key_btn.setFixedWidth(56)
        self.show_key_btn.toggled.connect(
            lambda checked: (
                self.api_key_edit.setEchoMode(
                    QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
                ),
                self.show_key_btn.setText("隐藏" if checked else "显示"),
            )
        )
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.show_key_btn)
        af.addRow("API Key：", key_row)

        self.cloud_model_combo = QComboBox()
        self.cloud_model_combo.setEditable(True)
        self._populate_preset_models(keep_current=True)
        self.cloud_model_combo.setCurrentText(self.config.cloud_model)
        af.addRow("模型名称：", self.cloud_model_combo)

        test_row = QHBoxLayout()
        test_api_btn = QPushButton("测试 API 连接")
        test_api_btn.clicked.connect(self._test_cloud_api)
        self.cloud_status_lbl = QLabel("未测试")
        self.cloud_status_lbl.setObjectName("MutedLabel")
        test_row.addWidget(test_api_btn)
        test_row.addWidget(self.cloud_status_lbl, 1)
        af.addRow("连通测试：", test_row)

        cv.addWidget(api_group)
        cv.addStretch()

        self.tabs.addTab(ollama_tab, "本地离线 Ollama")
        self.tabs.addTab(cloud_tab, "云端 / OpenAI 兼容 API")
        layout.addWidget(self.tabs)

        # Sync radios & tabs
        is_cloud = self.config.llm_provider == "openai_compatible"
        self.radio_cloud.setChecked(is_cloud)
        self.radio_ollama.setChecked(not is_cloud)
        self.tabs.setCurrentIndex(1 if is_cloud else 0)

        self.radio_ollama.toggled.connect(lambda c: self.tabs.setCurrentIndex(0) if c else None)
        self.radio_cloud.toggled.connect(lambda c: self.tabs.setCurrentIndex(1) if c else None)
        self.tabs.currentChanged.connect(
            lambda idx: (
                self.radio_ollama.setChecked(idx == 0),
                self.radio_cloud.setChecked(idx == 1),
            )
        )

        # Save / Cancel
        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("保存并应用")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._save_and_close)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        layout.addLayout(btns)
        polish_combos(self)

    def _current_preset(self):
        pid = str(self.preset_combo.currentData())
        for p in CLOUD_API_PRESETS:
            if p.id == pid:
                return p
        return CLOUD_API_PRESETS[0]

    def _populate_preset_models(self, keep_current: bool = False) -> None:
        preset = self._current_preset()
        self.preset_hint_lbl.setText(preset.hint)
        prev = self.cloud_model_combo.currentText()
        self.cloud_model_combo.clear()
        self.cloud_model_combo.addItems(list(preset.example_models))
        if keep_current and prev:
            self.cloud_model_combo.setCurrentText(prev)
        else:
            self.cloud_model_combo.setCurrentText(preset.default_model)

    def _on_preset_changed(self) -> None:
        preset = self._current_preset()
        self.cloud_url_edit.setText(preset.base_url)
        self._populate_preset_models(keep_current=False)

    def _test_cloud_api(self) -> None:
        url = self.cloud_url_edit.text().strip()
        key = self.api_key_edit.text().strip()
        self.cloud_status_lbl.setText("正在检测...")
        ok, models, msg = check_cloud_api_status(url, key)
        self.cloud_status_lbl.setText(f"{msg}，点「保存并应用」后生效" if ok else msg)
        self.cloud_status_lbl.setStyleSheet(
            f"color: {C['brand_text'] if ok else C['red_text']};"
        )
        if ok and models:
            cur = self.cloud_model_combo.currentText().strip()
            existing = {self.cloud_model_combo.itemText(i) for i in range(self.cloud_model_combo.count())}
            for m in models[:30]:
                if m not in existing:
                    self.cloud_model_combo.addItem(m)
            if cur:
                self.cloud_model_combo.setCurrentText(cur)

    def _refresh_ollama(self) -> None:
        base_url = self.ollama_url_edit.text().strip() or "http://127.0.0.1:11434"
        ok, models, err = check_ollama_status(base_url)
        current_text = self.installed_combo.currentText().strip() or self.config.ollama_model
        self.installed_combo.clear()
        if ok:
            if models:
                self.ollama_status_lbl.setText(f"已连接（检测到 {len(models)} 个本地模型）")
                self.ollama_status_lbl.setStyleSheet(f"color: {C['brand_text']};")
                self.installed_combo.addItems(models)
                self.installed_combo.setCurrentText(current_text if current_text in models else models[0])
            else:
                self.ollama_status_lbl.setText("Ollama 运行中，但尚未下载模型，请在下方拉取 qwen2.5:7b")
                self.ollama_status_lbl.setStyleSheet(f"color: {C['amber']};")
                self.installed_combo.setCurrentText(current_text)
            self.pull_btn.setEnabled(True)
        else:
            self.ollama_status_lbl.setText(err)
            self.ollama_status_lbl.setStyleSheet(f"color: {C['red_text']};")
            self.installed_combo.setCurrentText(current_text)
            self.pull_btn.setEnabled(False)

    def _launch_install_terminal(self) -> None:
        target_models_dir = os.environ.get("OLLAMA_MODELS") or str(Path.home() / "OllamaModels")
        target_models_dir = target_models_dir.replace("'", "''")
        cmd = (
            f"Write-Host '=== 1/3 设置 Ollama 模型存储目录到 {target_models_dir} ===' -ForegroundColor Cyan; "
            f"New-Item -ItemType Directory -Force -Path '{target_models_dir}' | Out-Null; "
            f"[Environment]::SetEnvironmentVariable('OLLAMA_MODELS', '{target_models_dir}', 'User'); "
            f"$env:OLLAMA_MODELS = '{target_models_dir}'; "
            "Write-Host '=== 2/3 使用 winget 安装 Ollama ===' -ForegroundColor Cyan; "
            "winget install -e --id Ollama.Ollama --accept-source-agreements --accept-package-agreements; "
            "Write-Host '=== 3/3 安装完成后可拉取 qwen2.5:7b，或在软件中点击检测连接 ===' -ForegroundColor Green"
        )
        subprocess.Popen(["powershell", "-NoExit", "-Command", cmd])

    def _start_ollama_service(self) -> None:
        ok, msg = start_local_ollama_background()
        if ok:
            self.pull_status.setText(msg)
            self._refresh_ollama()
        else:
            inform(self, "没有找到 Ollama", msg, kind="warn")

    def _start_pull(self) -> None:
        model = str(self.rec_combo.currentData())
        base_url = self.ollama_url_edit.text().strip() or "http://127.0.0.1:11434"
        self.pull_btn.setEnabled(False)
        self.cancel_pull_btn.setVisible(True)
        self.pull_bar.setVisible(True)
        self.pull_bar.setValue(0)
        self.pull_status.setText(f"正在拉取 {model}...")

        self._pull_worker = _OllamaPullWorker(base_url, model)
        self._pull_worker.progress.connect(self._on_pull_progress)
        self._pull_worker.finished_ok.connect(self._on_pull_ok)
        self._pull_worker.failed.connect(self._on_pull_err)
        self._pull_worker.start()

    def _cancel_pull(self) -> None:
        if self._pull_worker:
            self._pull_worker.cancel()

    def _on_pull_progress(self, completed: int, total: int, msg: str) -> None:
        self.pull_status.setText(msg)
        if total > 0:
            self.pull_bar.setValue(min(100, int(completed * 100 / total)))

    def _on_pull_ok(self, model_name: str) -> None:
        self._pull_worker.wait()
        self._pull_worker = None
        self.cancel_pull_btn.setVisible(False)
        self.pull_bar.setValue(100)
        self.pull_status.setText(f"模型 {model_name} 下载完成！")
        self._refresh_ollama()
        self.installed_combo.setCurrentText(model_name)
        inform(self, "大模型下载好了", f"已自动选用 {model_name}。")

    def _on_pull_err(self, err: str) -> None:
        self._pull_worker.wait()
        self._pull_worker = None
        self.cancel_pull_btn.setVisible(False)
        self.pull_bar.setVisible(False)
        self.pull_btn.setEnabled(True)
        self.pull_status.setText(f"提示：{err}")
        if "取消" not in err:
            inform(self, "大模型下载失败", err, kind="warn")

    def _save_and_close(self) -> None:
        self.config.llm_provider = "openai_compatible" if self.radio_cloud.isChecked() else "ollama"
        self.config.llm_preset = (
            str(self.preset_combo.currentData()) if self.radio_cloud.isChecked() else "ollama"
        )
        self.config.ollama_base_url = self.ollama_url_edit.text().strip() or "http://127.0.0.1:11434"
        self.config.ollama_model = self.installed_combo.currentText().strip() or "qwen2.5:7b"
        self.config.cloud_base_url = self.cloud_url_edit.text().strip() or "https://api.deepseek.com/v1"
        self.config.cloud_model = self.cloud_model_combo.currentText().strip() or "deepseek-chat"
        self.config.openai_api_key = self.api_key_edit.text().strip()
        self.config.save()
        self.accept()

    save_form = _save_and_close

    def form_state(self) -> tuple:
        fields = (
            self.ollama_url_edit.text().strip(),
            self.installed_combo.currentText().strip(),
            self.cloud_url_edit.text().strip(),
            self.api_key_edit.text().strip(),
            self.cloud_model_combo.currentText().strip(),
        )
        cloud = self.radio_cloud.isChecked()
        # Just looking at the cloud tab, with no key entered yet, is not a change worth asking about
        ready = self.config.llm_provider == "openai_compatible" or fields[3] not in ("", "ollama", "local")
        return (*fields, cloud and ready)

    def done(self, result: int) -> None:  # every way of closing ends here
        _stop_worker(self._pull_worker)
        super().done(result)


# Backwards-compatible alias
OllamaSetupDialog = LLMSetupDialog


# ---------------------------------------------------------------------------
# Voiceprint Library Management Dialog
# ---------------------------------------------------------------------------


class VoiceprintDialog(AppDialog):
    """Manage local known-speaker voiceprints (enroll from clip, rename, delete)."""

    def __init__(
        self,
        config: AppConfig,
        transcriber: OfflineMeetingTranscriber,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.transcriber = transcriber
        self.db = VoiceprintDB(config.voiceprints_path)
        self.setWindowTitle("熟人声纹")
        self.setMinimumSize(540, 440)
        self._build_ui()
        self._reload_list()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        tip = QLabel(
            "声纹库基于阿里 3D-Speaker 声纹特征，全部保存在本机。录入同事或自己的声音后，后续开会无需手动重命名即可自动识别出真实姓名。\n"
            "• 快捷方式：在会议页点「发言人」，勾选「存入声纹库」就能记住这个声音。"
        )
        tip.setWordWrap(True)
        tip.setObjectName("MutedLabel")
        layout.addWidget(tip)

        self.list_widget = QListWidget()
        layout.addWidget(self.list_widget, 1)

        btn_row = QHBoxLayout()
        enroll_btn = QPushButton("从音频文件录入声纹...")
        enroll_btn.setObjectName("PrimaryBtn")
        enroll_btn.clicked.connect(self._enroll_from_file)

        rename_btn = QPushButton("重命名")
        rename_btn.clicked.connect(self._rename_selected)

        del_btn = QPushButton("删除")
        del_btn.setObjectName("DangerBtn")
        del_btn.clicked.connect(self._delete_selected)

        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)

        btn_row.addWidget(enroll_btn)
        btn_row.addWidget(rename_btn)
        btn_row.addWidget(del_btn)
        btn_row.addStretch()
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

    def _reload_list(self) -> None:
        self.db.load()
        self.list_widget.clear()
        self.list_widget.setWordWrap(True)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        if not self.db.profiles:
            item = QListWidgetItem("还没有录入任何人。可以在会议页点「发言人」存入，或从下面选一段单人录音")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_widget.addItem(item)
            return
        for prof in self.db.profiles:
            text = f"{prof.name}    （{prof.sample_count} 条声纹样本 · 更新于 {prof.updated_at}）"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, prof.name)
            self.list_widget.addItem(item)

    def _enroll_from_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择仅包含目标本人说话的清晰音频（建议 3~30 秒）",
            "",
            "音视频文件 (*.wav *.mp3 *.m4a *.flac *.ogg *.mp4 *.mkv);;所有文件 (*.*)",
        )
        if not file_path:
            return
        name = ask_text(self, "这是谁的声音？", "填姓名或称呼，例如王总、张工", Path(file_path).stem, ok="录入")
        if not name:
            return
        try:
            vec = self.transcriber.extract_voiceprint_from_file(file_path)
            self.db.enroll_embedding(name.strip(), vec)
            self._reload_list()
            inform(self, f"记住{name}的声音了", "下次开会听到这个声音，会自动显示名字。")
        except Exception as exc:
            inform(self, "没能提取声音特征", str(exc), kind="warn")

    def _rename_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        old_name = item.data(Qt.ItemDataRole.UserRole)
        if not old_name:
            return
        new_name = ask_text(self, "修改名字", "以后听到这个声音，会显示新名字", old_name, ok="保存")
        if new_name and new_name != old_name:
            self.db.rename_profile(old_name, new_name)
            self._reload_list()

    def _delete_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        if not name:
            return
        if confirm(self, f"删除{name}的声纹？", "删除后，开会时不会再自动认出这个声音。", ok="删除", danger=True):
            self.db.delete_profile(name)
            self._reload_list()


# ---------------------------------------------------------------------------
# Custom Glossary & Hotwords Dialog
# ---------------------------------------------------------------------------


class GlossaryDialog(FormDialog):
    """Edit domain hotwords and deterministic ASR homophone replacements."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.glossary = Glossary.load(config.glossary_path)
        self.apply_to_current = False
        self.setWindowTitle("热词词典")
        self.setMinimumSize(580, 500)
        self._build_ui()
        self.mark_clean()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        intro = QLabel(
            "将常用人名、项目代号、专业缩写和容易被听错的同音词维护在这里，可显著提高逐字稿和会议纪要文档的专业准确度。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        layout.addWidget(intro)

        # Terms box
        g1 = QGroupBox("专有名词 / 项目热词 / 人名（每行一个，或用顿号/逗号隔开，自动注入大模型纠错）")
        v1 = QVBoxLayout(g1)
        self.terms_edit = QPlainTextEdit()
        self.terms_edit.setPlaceholderText("例如：\n星辰项目\n王建国\nKubernetes\nOKR\nQ4营收目标")
        self.terms_edit.setPlainText("\n".join(self.glossary.terms))
        v1.addWidget(self.terms_edit)
        layout.addWidget(g1, 1)

        # Replacement rules box
        g2 = QGroupBox("同音误识别自动替换规则（每行一条：错词=正词，转写后立即自动修正逐字稿）")
        v2 = QVBoxLayout(g2)
        self.rep_edit = QPlainTextEdit()
        self.rep_edit.setPlaceholderText("例如：\n会议既要=会议纪要\n会议机要=会议纪要\n王建过=王建国")
        rep_lines = [f"{k}={v}" for k, v in self.glossary.replacements.items()]
        self.rep_edit.setPlainText("\n".join(rep_lines))
        v2.addWidget(self.rep_edit)
        layout.addWidget(g2, 1)

        self.apply_cb = QCheckBox("保存后立即对当前打开的会议逐字稿执行替换规则")
        self.apply_cb.setChecked(True)
        layout.addWidget(self.apply_cb)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("保存词典")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.clicked.connect(self._save)
        btns.addWidget(cancel_btn)
        btns.addWidget(save_btn)
        layout.addLayout(btns)

    def form_state(self) -> tuple:
        return self.terms_edit.toPlainText().strip(), self.rep_edit.toPlainText().strip()

    def save_form(self) -> None:
        self._save()

    def _save(self) -> None:
        raw_terms = self.terms_edit.toPlainText()
        terms: list[str] = []
        seen: set[str] = set()
        for line in raw_terms.splitlines():
            for piece in line.replace("、", ",").replace("，", ",").split(","):
                t = piece.strip()
                if t and t not in seen:
                    seen.add(t)
                    terms.append(t)

        reps: dict[str, str] = {}
        for line in self.rep_edit.toPlainText().splitlines():
            line = line.strip()
            if not line:
                continue
            sep = "=" if "=" in line else ("->" if "->" in line else ("→" if "→" in line else ""))
            if not sep:
                continue
            parts = line.split(sep, 1)
            wrong, right = parts[0].strip(), parts[1].strip()
            if wrong and right:
                reps[wrong] = right

        self.glossary.terms = terms
        self.glossary.replacements = reps
        self.glossary.save(self.config.glossary_path)
        self.apply_to_current = self.apply_cb.isChecked()
        self.accept()


# ---------------------------------------------------------------------------
# Speaker Rename Dialog (with One-Click Voiceprint Enrollment!)
# ---------------------------------------------------------------------------


class SpeakerRenameDialog(AppDialog):
    """Map raw speaker labels to real names and optionally enroll them into local VoiceprintDB."""

    def __init__(
        self,
        speakers: list[str],
        current_aliases: dict[str, str],
        available_embeddings: dict[str, list[float]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("标记发言人")
        self.setMinimumWidth(520)
        self._edits: dict[str, QLineEdit] = {}
        self._enroll_cbs: dict[str, QCheckBox] = {}
        embs = available_embeddings or {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(14)
        tip = QLabel("填写发言人真实姓名后，勾选右侧「存入声纹库」，下次会议出现该声音将自动识别出姓名：")
        tip.setWordWrap(True)
        tip.setObjectName("MutedLabel")
        layout.addWidget(tip)

        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(10)
        for sp in speakers:
            row = QHBoxLayout()
            row.setSpacing(14)
            edit = QLineEdit(current_aliases.get(sp, ""))
            edit.setPlaceholderText(f"输入真实姓名（当前：{sp}）")
            row.addWidget(edit, 1)

            cb = QCheckBox("存入声纹库")
            has_emb = bool(embs.get(sp))
            cb.setEnabled(has_emb)
            cb.setChecked(False)
            if not has_emb:
                cb.setToolTip("该旧记录未包含声纹特征，无法存入声纹库")
            row.addWidget(cb)

            form.addRow(f"{sp} →", row)
            self._edits[sp] = edit
            self._enroll_cbs[sp] = cb
        layout.addLayout(form)

        self.replace_in_minutes_cb = QCheckBox("同步修改纪要中的发言人标签和负责人单元格")
        self.replace_in_minutes_cb.setChecked(False)
        layout.addWidget(self.replace_in_minutes_cb)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("应用并保存")
        buttons.button(QDialogButtonBox.StandardButton.Ok).setObjectName("PrimaryBtn")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_aliases(self) -> dict[str, str]:
        return {sp: ed.text().strip() for sp, ed in self._edits.items() if ed.text().strip()}

    def get_enroll_targets(self) -> dict[str, str]:
        """Return {raw_speaker: real_name} for speakers the user wants enrolled in VoiceprintDB."""
        targets: dict[str, str] = {}
        for sp, ed in self._edits.items():
            cb = self._enroll_cbs[sp]
            if not cb.isEnabled() or not cb.isChecked():
                continue
            final_name = ed.text().strip() or sp
            # Skip enrolling generic placeholders like 发言人A / 电脑发言人A
            if any(final_name.startswith(p) for p in ("发言人", "本地发言人", "电脑发言人")):
                continue
            targets[sp] = final_name
        return targets

    def should_replace_in_minutes(self) -> bool:
        return self.replace_in_minutes_cb.isChecked()


# ---------------------------------------------------------------------------
# Custom Summary Templates Dialog
# ---------------------------------------------------------------------------


class CustomTemplatesDialog(AppDialog):
    """Create, edit, duplicate, and delete user-defined Markdown summary templates."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._templates: list[SummaryTemplate] = list(
            load_custom_templates(config.custom_templates_path).values()
        )
        self._current_idx = -1
        self.setWindowTitle("自定义纪要模板")
        self.setMinimumSize(780, 560)
        self._build_ui()
        self._reload_list()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 18)
        outer.setSpacing(12)

        intro = QLabel(
            "按团队或课题习惯定制专属纪要模板，保存在本机 custom_templates.json。"
            "正文模板支持占位符：{title}、{created_at}、{duration}、{speakers}、{glossary_block}、{transcript}。"
        )
        intro.setWordWrap(True)
        intro.setObjectName("MutedLabel")
        outer.addWidget(intro)

        body = QHBoxLayout()
        body.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(8)
        self.list_widget = QListWidget()
        self.list_widget.setFixedWidth(220)
        self.list_widget.currentRowChanged.connect(self._on_select)
        left.addWidget(self.list_widget, 1)

        lbtns = QHBoxLayout()
        lbtns.setSpacing(6)
        add_btn = QPushButton("新建模板")
        add_btn.setObjectName("PrimaryBtn")
        add_btn.clicked.connect(self._new_template)
        del_btn = QPushButton("删除")
        del_btn.setObjectName("DangerBtn")
        del_btn.clicked.connect(self._delete_current)
        lbtns.addWidget(add_btn, 1)
        lbtns.addWidget(del_btn)
        left.addLayout(lbtns)
        body.addLayout(left)

        right = QVBoxLayout()
        right.setSpacing(8)
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如：实验室月度汇报 / 论文审稿讨论")
        self.desc_edit = QLineEdit()
        self.desc_edit.setPlaceholderText("一句话说明这个模板适合什么场景")
        self.base_combo = QComboBox()
        self.base_combo.addItem("从内置模板填入结构…", "")
        for tid, tpl in SUMMARY_TEMPLATES.items():
            if tid != "research":
                self.base_combo.addItem(f"参考：{tpl.name}", tid)
        self.base_combo.currentIndexChanged.connect(self._apply_preset_base)
        form.addRow("模板名称：", self.name_edit)
        form.addRow("场景说明：", self.desc_edit)
        form.addRow("快捷参考：", self.base_combo)
        right.addLayout(form)

        sys_lbl = QLabel("角色与写作要求（System Prompt，可留空使用默认严谨秘书要求）：")
        sys_lbl.setObjectName("MutedLabel")
        right.addWidget(sys_lbl)
        self.sys_edit = QPlainTextEdit()
        self.sys_edit.setFixedHeight(78)
        right.addWidget(self.sys_edit)

        usr_lbl = QLabel("输出结构与提示词模板（必须包含你要的 Markdown 标题与表格结构）：")
        usr_lbl.setObjectName("MutedLabel")
        right.addWidget(usr_lbl)
        self.usr_edit = QPlainTextEdit()
        self.usr_edit.setPlaceholderText(
            "例如：\n请根据以下会议逐字稿整理纪要：\n\n"
            "> **核心结论**：...\n\n## 1. 关键进展\n## 2. 问题与方案\n## 3. 下一步计划\n"
            "| 任务 | 负责人 | 截止时间 |\n| --- | --- | --- |\n\n---\n{transcript}"
        )
        right.addWidget(self.usr_edit, 1)

        apply_row = QHBoxLayout()
        self.save_item_btn = QPushButton("暂存当前模板改动")
        self.save_item_btn.clicked.connect(self._commit_current)
        apply_row.addWidget(self.save_item_btn)
        apply_row.addStretch()
        right.addLayout(apply_row)

        body.addLayout(right, 1)
        outer.addLayout(body, 1)

        foot = QHBoxLayout()
        foot.addStretch()
        cancel_btn = QPushButton("取消")
        cancel_btn.clicked.connect(self.reject)
        done_btn = QPushButton("保存全部模板")
        done_btn.setObjectName("PrimaryBtn")
        done_btn.clicked.connect(self._save_all)
        foot.addWidget(cancel_btn)
        foot.addWidget(done_btn)
        outer.addLayout(foot)
        polish_combos(self)

    def _set_editor_enabled(self, on: bool) -> None:
        for w in (self.name_edit, self.desc_edit, self.base_combo, self.sys_edit, self.usr_edit, self.save_item_btn):
            w.setEnabled(on)

    def _reload_list(self, select_row: int = 0) -> None:
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for t in self._templates:
            self.list_widget.addItem(t.name)
        self.list_widget.blockSignals(False)
        if self._templates:
            row = max(0, min(select_row, len(self._templates) - 1))
            self._current_idx = row
            self.list_widget.setCurrentRow(row)
            self._load_into_editor(self._templates[row])
            self._set_editor_enabled(True)
        else:
            self._current_idx = -1
            self.name_edit.clear()
            self.desc_edit.clear()
            self.sys_edit.clear()
            self.usr_edit.clear()
            self._set_editor_enabled(False)

    def _load_into_editor(self, tpl: SummaryTemplate) -> None:
        self.name_edit.setText(tpl.name)
        self.desc_edit.setText(tpl.description)
        self.sys_edit.setPlainText(tpl.system_prompt)
        self.usr_edit.setPlainText(tpl.user_prompt_template)
        self.base_combo.blockSignals(True)
        self.base_combo.setCurrentIndex(0)
        self.base_combo.blockSignals(False)

    def _commit_current(self) -> bool:
        if not (0 <= self._current_idx < len(self._templates)):
            return True
        name = self.name_edit.text().strip()
        usr = self.usr_edit.toPlainText().strip()
        if not name or not usr:
            inform(self, "请填写模板名称和结构内容", "模板名称和输出结构不能为空。", kind="warn")
            return False
        cur = self._templates[self._current_idx]
        self._templates[self._current_idx] = SummaryTemplate(
            id=cur.id,
            name=name,
            description=self.desc_edit.text().strip() or "自定义模板",
            system_prompt=self.sys_edit.toPlainText().strip() or SUMMARY_TEMPLATES["standard"].system_prompt,
            user_prompt_template=usr,
        )
        it = self.list_widget.item(self._current_idx)
        if it is not None:
            it.setText(name)
        return True

    def _on_select(self, row: int) -> None:
        if row == self._current_idx or row < 0:
            return
        if 0 <= self._current_idx < len(self._templates):
            self._commit_current()
        self._current_idx = row
        if 0 <= row < len(self._templates):
            self._load_into_editor(self._templates[row])

    def _new_template(self) -> None:
        if 0 <= self._current_idx < len(self._templates):
            self._commit_current()
        import time as _time

        tid = f"custom_{int(_time.time() * 1000) % 10000000}"
        base = SUMMARY_TEMPLATES["standard"]
        tpl = SummaryTemplate(
            id=tid,
            name=f"自定义模板 {len(self._templates) + 1}",
            description="我的自定义会议纪要结构",
            system_prompt=base.system_prompt,
            user_prompt_template=(
                "请根据以下会议信息与逐字稿，生成结构化会议纪要：\n\n"
                "- **主题**：{title}\n- **时间**：{created_at}\n- **参会人**：{speakers}\n\n"
                "{glossary_block}"
                "> **核心结论**：1~2 句话概括关键结论。\n\n"
                "## 1. 核心讨论\n"
                "## 2. 决定事项\n"
                "## 3. 待办事项\n"
                "| 待办事项 | 负责人 | 截止时间 |\n| --- | --- | --- |\n\n"
                "---\n【会议录音逐字稿】\n{transcript}"
            ),
        )
        self._templates.append(tpl)
        self._reload_list(len(self._templates) - 1)
        self.name_edit.selectAll()
        self.name_edit.setFocus()

    def _apply_preset_base(self) -> None:
        tid = str(self.base_combo.currentData() or "")
        if not tid or tid not in SUMMARY_TEMPLATES:
            return
        base = SUMMARY_TEMPLATES[tid]
        self.sys_edit.setPlainText(base.system_prompt)
        self.usr_edit.setPlainText(base.user_prompt_template)

    def _delete_current(self) -> None:
        if not (0 <= self._current_idx < len(self._templates)):
            return
        name = self._templates[self._current_idx].name
        if confirm(self, f"删除模板「{name}」？", "删除后不会影响已生成的历史纪要。", ok="删除", danger=True):
            self._templates.pop(self._current_idx)
            self._reload_list(max(0, self._current_idx - 1))

    def _save_all(self) -> None:
        if 0 <= self._current_idx < len(self._templates):
            if not self._commit_current():
                return
        save_custom_templates(self.config.custom_templates_path, self._templates)
        self.accept()


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class SettingsDialog(FormDialog):
    """Settings grouped by task; every row is a plain-language name, one line of help, and a control."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None, models: tuple = ()) -> None:
        """``models``: (name, what it is for, label holding its state, dialog to open) for each engine."""
        super().__init__(parent)
        self.config = config
        self._models = models
        self.setWindowTitle("设置")
        self.setMinimumSize(820, 620)
        self._build_ui()
        self._load_audio_devices()
        self.mark_clean()

    # -- layout helpers -------------------------------------------------------

    def _page(self, title: str) -> QVBoxLayout:
        scroll = QScrollArea()
        scroll.setObjectName("PageScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        body = QWidget()
        body.setObjectName("Page")
        v = QVBoxLayout(body)
        v.setContentsMargins(30, 24, 30, 24)
        v.setSpacing(0)
        head = QLabel(title)
        head.setObjectName("DialogTitle")
        v.addWidget(head)
        v.addSpacing(10)
        scroll.setWidget(body)
        self.stack.addWidget(scroll)
        return v

    @staticmethod
    def _row(page: QVBoxLayout, name: str, desc: str, control: QWidget, last: bool = False) -> None:
        row = QHBoxLayout()
        row.setContentsMargins(0, 13, 0, 13)
        row.setSpacing(24)
        text = QVBoxLayout()
        text.setSpacing(3)
        n = QLabel(name)
        n.setObjectName("SettingName")
        text.addWidget(n)
        if desc:
            d = QLabel(desc)
            d.setObjectName("MutedLabel")
            d.setWordWrap(True)
            text.addWidget(d)
        row.addLayout(text, 1)
        row.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        control.setAccessibleName(name)
        page.addLayout(row)
        if not last:
            page.addWidget(divider())

    @staticmethod
    def _group(page: QVBoxLayout, title: str) -> None:
        page.addSpacing(18)
        lbl = QLabel(title)
        lbl.setObjectName("SectionTitle")
        page.addWidget(lbl)
        page.addSpacing(2)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setSpacing(0)
        outer.addLayout(body, 1)

        nav = QVBoxLayout()
        nav.setContentsMargins(14, 18, 6, 14)
        nav.setSpacing(2)
        sheet = QFrame()
        sheet.setObjectName("Sheet")
        sl = QVBoxLayout(sheet)
        sl.setContentsMargins(1, 1, 0, 0)
        sl.setSpacing(0)
        self.stack = QStackedWidget()
        sl.addWidget(self.stack, 1)
        group = QButtonGroup(self)
        for i, (icon_name, text) in enumerate(
            (("mic", "录音"), ("waveform", "识别"), ("file_text", "纪要与文件"), ("sparkle", "模型"), ("info", "关于"))
        ):
            tab = QPushButton(text)
            tab.setObjectName("SettingsTab")
            tab.setCheckable(True)
            tab.setAutoDefault(False)
            tab.setIcon(icons.icon(icon_name, C["ink"]))
            tab.setMinimumWidth(148)
            tab.clicked.connect(lambda _c=False, idx=i: self.stack.setCurrentIndex(idx))
            group.addButton(tab)
            nav.addWidget(tab)
            if i == 0:
                tab.setChecked(True)
        nav.addStretch(1)
        body.addLayout(nav)
        body.addWidget(sheet, 1)

        cfg = self.config

        # ---- 录音 ----
        page = self._page("录音")
        self.mic_combo, self.lb_combo = QComboBox(), QComboBox()
        for combo in (self.mic_combo, self.lb_combo):
            combo.setFixedWidth(280)
        self._row(page, "麦克风", "收你自己和现场的声音", self.mic_combo)
        self._row(page, "电脑声音", "收线上会议里其他人的声音", self.lb_combo)
        refresh = QPushButton("重新检测设备")
        refresh.setAutoDefault(False)
        refresh.clicked.connect(self._load_audio_devices)
        self._row(page, "没找到刚插上的设备？", "", refresh)
        self.my_name_edit = QLineEdit(cfg.my_speaker_name)
        self.my_name_edit.setFixedWidth(160)
        self._row(page, "我的称呼", "线上会议里，你的发言会用这个名字显示", self.my_name_edit)
        self.echo_cb = ToggleSwitch(cfg.echo_suppression)
        self._row(page, "外放时减少回声", "没戴耳机时，避免对方的话被麦克风重复录一遍", self.echo_cb)
        self.hotkey_cb = ToggleSwitch(cfg.global_hotkeys_enabled)
        self._row(
            page,
            "全局标重点 / 截屏快捷键",
            "在全屏会议或看 PPT 时，也能直接按快捷键标记重点与抓屏",
            self.hotkey_cb,
        )
        hk_box = QWidget()
        hkl = QHBoxLayout(hk_box)
        hkl.setContentsMargins(0, 0, 0, 0)
        hkl.setSpacing(6)
        self.hk_mark_edit = QLineEdit(cfg.hotkey_mark)
        self.hk_mark_edit.setFixedWidth(122)
        self.hk_mark_edit.setPlaceholderText("Ctrl+Alt+M")
        self.hk_mark_edit.setToolTip("全局标重点快捷键")
        self.hk_shot_edit = QLineEdit(cfg.hotkey_capture)
        self.hk_shot_edit.setFixedWidth(122)
        self.hk_shot_edit.setPlaceholderText("Ctrl+Alt+S")
        self.hk_shot_edit.setToolTip("全局截屏锚点快捷键")
        hkl.addWidget(QLabel("重点"))
        hkl.addWidget(self.hk_mark_edit)
        hkl.addWidget(QLabel("截屏"))
        hkl.addWidget(self.hk_shot_edit)
        self._row(page, "快捷键组合", "支持 Ctrl/Alt/Shift + 字母、数字或 F1~F12", hk_box, last=True)
        page.addStretch(1)

        # ---- 识别 ----
        page = self._page("识别")
        self.live_cb = ToggleSwitch(cfg.live_transcribe)
        self._row(page, "说话时实时显示文字", "会多占用约一个处理器核心；电脑较慢时可以关掉，结束后仍会完整转写", self.live_cb)
        self.lang_combo = QComboBox()
        self.lang_combo.setFixedWidth(200)
        for code, label in (
            ("auto", "自动（中英混合）"), ("zh", "中文"), ("en", "英文"), ("yue", "粤语"), ("ja", "日语"), ("ko", "韩语"),
        ):
            self.lang_combo.addItem(label, code)
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(cfg.asr_language)))
        self._row(page, "识别语言", "", self.lang_combo)
        self.diar_cb = ToggleSwitch(cfg.enable_diarization)
        self._row(page, "区分不同的发言人", "按声音把每个人的话分开", self.diar_cb)
        self.diar_mic_cb = ToggleSwitch(cfg.diarize_mic_in_dual)
        self._row(page, "线上会议时，也区分我身边的人", "适合几个人围着一台电脑开会", self.diar_mic_cb)
        self.spk_spin = QSpinBox()
        self.spk_spin.setRange(0, 15)
        self.spk_spin.setSpecialValueText("自动判断")
        self.spk_spin.setValue(cfg.expected_speakers)
        self.spk_spin.setFixedWidth(120)
        self._row(page, "发言人数", "知道有几个人开会时，填上会分得更准", self.spk_spin, last=True)
        self._group(page, "高级")
        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.20, 0.65)
        self.thresh_spin.setSingleStep(0.02)
        self.thresh_spin.setValue(cfg.speaker_similarity_threshold)
        self._row(page, "区分灵敏度", "同一个人被拆成几个就调低，不同的人混在一起就调高（默认 0.36）", self.thresh_spin)
        self.vp_match_spin = QDoubleSpinBox()
        self.vp_match_spin.setRange(0.32, 0.75)
        self.vp_match_spin.setSingleStep(0.02)
        self.vp_match_spin.setValue(cfg.voiceprint_match_threshold)
        self._row(page, "认人严格程度", "认错人就调高，认不出熟人就调低（默认 0.48）", self.vp_match_spin)
        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 16)
        self.threads_spin.setValue(cfg.num_threads)
        self._row(page, "识别使用的线程数", "越多越快，也越占处理器（默认 4）", self.threads_spin, last=True)
        for spin in (self.thresh_spin, self.vp_match_spin, self.threads_spin):
            spin.setFixedWidth(120)
        page.addStretch(1)

        # ---- 纪要与文件 ----
        page = self._page("纪要与文件")
        self.auto_sum_cb = ToggleSwitch(cfg.auto_summarize_after_transcribe)
        self._row(page, "录音结束后自动写纪要", "关闭后，可以在会议页手动生成", self.auto_sum_cb)
        self.expand_cb = ToggleSwitch(cfg.expand_local_search)
        self._row(page, "长会议检索时扩展同义词", "仅在本机 Ollama 可用时生效，可能稍慢", self.expand_cb)
        self.exp_tr_cb = ToggleSwitch(cfg.export_include_transcript)
        self._row(page, "导出时默认选中完整逐字稿", "放在 Word / Markdown 的附录里", self.exp_tr_cb)
        self.docx_style_combo = QComboBox()
        self.docx_style_combo.setFixedWidth(200)
        self.docx_style_combo.addItem("极简科研风（黑白灰，推荐）", "minimal")
        self.docx_style_combo.addItem("经典商务蓝（深蓝标题）", "classic")
        self.docx_style_combo.setCurrentIndex(max(0, self.docx_style_combo.findData(cfg.docx_style)))
        self._row(page, "Word 默认排版风格", "导出 .docx 时也可以按场临时切换", self.docx_style_combo)
        self.keep_audio_combo = QComboBox()
        self.keep_audio_combo.setFixedWidth(220)
        for days, label in (
            (0, "转写后立即删除（默认）"),
            (7, "短期保留 7 天（压缩音频）"),
            (14, "短期保留 14 天（压缩音频）"),
            (30, "短期保留 30 天（压缩音频）"),
        ):
            self.keep_audio_combo.addItem(label, days)
        k_idx = self.keep_audio_combo.findData(cfg.keep_audio_days)
        self.keep_audio_combo.setCurrentIndex(k_idx if k_idx >= 0 else 0)
        self._row(
            page,
            "压缩录音留存（用于核对原声）",
            "默认关闭。开启后将保留约 14 MB/小时的本机压缩音频供点按回听，到期自动清理，也可单场随时清除",
            self.keep_audio_combo,
        )
        folder = QWidget()
        fl = QHBoxLayout(folder)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(6)
        self.data_dir_edit = QLineEdit(cfg.data_dir)
        self.data_dir_edit.setFixedWidth(230)
        self.data_dir_edit.setToolTip(cfg.data_dir)
        data_btn = QPushButton("更改")
        data_btn.setAutoDefault(False)
        data_btn.clicked.connect(self._browse_data_dir)
        fl.addWidget(self.data_dir_edit)
        fl.addWidget(data_btn)
        self._row(page, "会议保存位置", "包括逐字稿、纪要版本、待办、声纹库与热词词典", folder)
        backup_box = QWidget()
        bl = QHBoxLayout(backup_box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(8)
        self.export_zip_btn = QPushButton("导出整份备份…")
        self.export_zip_btn.setAutoDefault(False)
        self.export_zip_btn.clicked.connect(self._export_backup_zip)
        self.import_zip_btn = QPushButton("从备份恢复…")
        self.import_zip_btn.setAutoDefault(False)
        self.import_zip_btn.clicked.connect(self._import_backup_zip)
        bl.addWidget(self.export_zip_btn)
        bl.addWidget(self.import_zip_btn)
        self._row(
            page,
            "数据备份与换机迁移",
            "打包全部会议、截屏、声纹库、热词与自定义模板为 ZIP（不包含 API Key）",
            backup_box,
        )
        self.tray_cb = ToggleSwitch(cfg.minimize_to_tray)
        self._row(page, "关闭窗口后留在托盘", "从右下角图标随时开始录音", self.tray_cb, last=True)
        page.addStretch(1)

        # ---- 模型 ----
        page = self._page("模型")
        for i, (name, about, state, slot) in enumerate(self._models):
            box = QWidget()
            line = QHBoxLayout(box)
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(14)
            now = QLabel(state.text())
            now.setObjectName(state.objectName())
            change = QPushButton("更改" if state.objectName() == "NavOk" else "去配置")
            change.setAutoDefault(False)
            change.clicked.connect(lambda _c=False, run=slot, src=state, dst=now: self._visit(run, src, dst))
            line.addWidget(now)
            line.addWidget(change)
            self._row(page, name, about, box, last=i == len(self._models) - 1)
        page.addStretch(1)

        # ---- 关于 ----
        page = self._page("关于")
        about = QHBoxLayout()
        about.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(create_app_icon().pixmap(56, 56))
        about.addWidget(logo)
        names = QVBoxLayout()
        names.setSpacing(3)
        n = QLabel(__app_name__)
        n.setObjectName("DialogTitle")
        ver = QLabel(f"版本 {__version__} · 开源软件，MIT 许可")
        ver.setObjectName("MutedLabel")
        names.addWidget(n)
        names.addWidget(ver)
        about.addLayout(names, 1)
        page.addSpacing(8)
        page.addLayout(about)
        self._group(page, "隐私")
        privacy = QLabel(
            "录音默认在本机临时缓存，转写结束后立即清理（若手动开启短期留存，到期自动删除且支持随时清除）。"
            "会议文件可能包含发言人声纹特征，只有勾选入库后才用于日后认人。云端 API Key 通过 Windows DPAPI 绑定当前账户加密保存。"
            "使用外部推理服务时，可能发送会议标题、逐字稿、纪要、热词、会前背景和问答文字。录音与私人备注不会上传。"
        )
        privacy.setObjectName("DialogBody")
        privacy.setWordWrap(True)
        page.addSpacing(4)
        page.addWidget(privacy)
        page.addStretch(1)

        foot = QHBoxLayout()
        foot.setContentsMargins(20, 12, 20, 16)
        foot.setSpacing(8)
        foot.addStretch(1)
        cancel_btn = QPushButton("取消")
        cancel_btn.setAutoDefault(False)
        cancel_btn.clicked.connect(self.reject)
        save_btn = QPushButton("保存")
        save_btn.setObjectName("PrimaryBtn")
        save_btn.setDefault(True)
        save_btn.clicked.connect(self._save)
        foot.addWidget(cancel_btn)
        foot.addWidget(save_btn)
        sl.addWidget(divider())
        sl.addLayout(foot)
        polish_combos(self)

    @staticmethod
    def _visit(run, source: QLabel, shown: QLabel) -> None:
        """Open an engine's own dialog, then read its state again."""
        run()
        shown.setText(source.text())
        shown.setObjectName(source.objectName())
        repolish(shown)

    def _load_audio_devices(self) -> None:
        mics, loopbacks, def_mic, def_lb = list_audio_devices()
        for combo, devices, default, saved, auto in (
            (self.mic_combo, mics, def_mic, self.config.mic_device_index, "跟随系统默认"),
            (self.lb_combo, loopbacks, def_lb, self.config.loopback_device_index, "跟随系统默认"),
        ):
            combo.clear()
            combo.addItem(auto, -1)
            for d in devices:
                name = d.name.replace("[Loopback]", "").strip()
                combo.addItem(f"{name}（当前默认）" if d.index == default else name, d.index)
                combo.setItemData(combo.count() - 1, d.name, Qt.ItemDataRole.ToolTipRole)
            found = combo.findData(saved)
            combo.setCurrentIndex(found if found >= 0 else 0)

    def _browse_data_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择会议保存位置", self.data_dir_edit.text())
        if chosen:
            self.data_dir_edit.setText(chosen)

    def _export_backup_zip(self) -> None:
        from datetime import datetime
        from app.storage import MeetingStorage

        default_name = f"会议纪要备份_{datetime.now().strftime('%Y%m%d_%H%M')}.zip"
        out_path, _ = QFileDialog.getSaveFileName(
            self, "导出整份数据备份", str(Path.home() / "Desktop" / default_name), "ZIP 压缩包 (*.zip)"
        )
        if not out_path:
            return
        try:
            storage = MeetingStorage(self.data_dir_edit.text().strip() or self.config.data_dir)
            extra = {
                "voiceprints.json": self.config.voiceprints_path,
                "glossary.json": self.config.glossary_path,
                "custom_templates.json": self.config.custom_templates_path,
            }
            n_meetings, n_files = storage.export_backup_zip(out_path, extra_files=extra, include_audio=False)
            inform(self, "备份导出完成", f"已导出 {n_meetings} 场会议与 {n_files} 个文件（不含 API Key 与录音）。")
        except Exception as exc:
            inform(self, "导出备份失败", str(exc), kind="warn")

    def _import_backup_zip(self) -> None:
        from app.storage import MeetingStorage

        src_path, _ = QFileDialog.getOpenFileName(self, "选择备份 ZIP 文件", "", "ZIP 压缩包 (*.zip)")
        if not src_path:
            return
        try:
            storage = MeetingStorage(self.data_dir_edit.text().strip() or self.config.data_dir)
            extra = {
                "voiceprints.json": self.config.voiceprints_path,
                "glossary.json": self.config.glossary_path,
                "custom_templates.json": self.config.custom_templates_path,
            }
            stats = storage.import_backup_zip(src_path, extra_targets=extra)
            self._backup_imported = True
            inform(
                self,
                "备份恢复完成",
                f"新增 {stats['meetings_added']} 场会议，跳过已存在 {stats['meetings_skipped']} 场，"
                f"同步共享词库/配置 {stats['shared_restored']} 项。",
            )
        except Exception as exc:
            inform(self, "恢复备份失败", str(exc), kind="warn")

    def form_state(self) -> tuple:
        toggles = (
            self.echo_cb,
            self.hotkey_cb,
            self.live_cb,
            self.diar_cb,
            self.diar_mic_cb,
            self.auto_sum_cb,
            self.expand_cb,
            self.exp_tr_cb,
            self.tray_cb,
        )
        spins = (self.spk_spin, self.thresh_spin, self.vp_match_spin, self.threads_spin)
        return (
            *(
                c.currentData()
                for c in (self.mic_combo, self.lb_combo, self.lang_combo, self.docx_style_combo, self.keep_audio_combo)
            ),
            *(t.isChecked() for t in toggles),
            *(round(float(x.value()), 3) for x in spins),
            self.my_name_edit.text().strip(),
            self.data_dir_edit.text().strip(),
            self.hk_mark_edit.text().strip(),
            self.hk_shot_edit.text().strip(),
        )

    def save_form(self) -> None:
        self._save()

    def _save(self) -> None:
        self.config.mic_device_index = int(self.mic_combo.currentData())
        self.config.loopback_device_index = int(self.lb_combo.currentData())
        self.config.my_speaker_name = self.my_name_edit.text().strip() or "我"
        self.config.echo_suppression = self.echo_cb.isChecked()
        self.config.global_hotkeys_enabled = self.hotkey_cb.isChecked()
        self.config.hotkey_mark = self.hk_mark_edit.text().strip() or "Ctrl+Alt+M"
        self.config.hotkey_capture = self.hk_shot_edit.text().strip() or "Ctrl+Alt+S"
        self.config.live_transcribe = self.live_cb.isChecked()
        self.config.asr_language = str(self.lang_combo.currentData())
        self.config.enable_diarization = self.diar_cb.isChecked()
        self.config.diarize_mic_in_dual = self.diar_mic_cb.isChecked()
        self.config.expected_speakers = int(self.spk_spin.value())
        self.config.speaker_similarity_threshold = float(self.thresh_spin.value())
        self.config.voiceprint_match_threshold = float(self.vp_match_spin.value())
        self.config.num_threads = int(self.threads_spin.value())
        self.config.data_dir = self.data_dir_edit.text().strip() or self.config.data_dir
        self.config.auto_summarize_after_transcribe = self.auto_sum_cb.isChecked()
        self.config.expand_local_search = self.expand_cb.isChecked()
        self.config.export_include_transcript = self.exp_tr_cb.isChecked()
        self.config.docx_style = str(self.docx_style_combo.currentData() or "minimal")
        self.config.keep_audio_days = int(self.keep_audio_combo.currentData() or 0)
        self.config.minimize_to_tray = self.tray_cb.isChecked()
        self.config.save()
        self.accept()
