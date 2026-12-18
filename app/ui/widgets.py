"""Custom widgets and dialogs: VU meter, model downloader, LLM/API setup, voiceprint DB, glossary, speaker rename, settings."""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.audio_recorder import list_audio_devices
from app.config import AppConfig
from app.glossary import Glossary
from app.model_manager import MODEL_SPECS, ModelManager
from app.summarizer import (
    CLOUD_API_PRESETS,
    check_cloud_api_status,
    check_ollama_status,
    pull_ollama_model,
    start_local_ollama_background,
)
from app.transcriber import OfflineMeetingTranscriber
from app.ui.styles import C, polish_combos
from app.voiceprint_db import VoiceprintDB


class LevelMeter(QWidget):
    """Segmented audio level meter (fast attack, smooth release) for mic & system loopback."""

    def __init__(self, accent_hex: str = C["red"], parent: QWidget | None = None, segments: int = 16) -> None:
        super().__init__(parent)
        self._level = 0.0
        self._accent = QColor(accent_hex)
        self._segments = max(4, segments)
        self.setFixedHeight(10)
        self.setMinimumWidth(80)

    def set_level(self, value: float) -> None:
        target = max(0.0, min(1.0, float(value)))
        shown = target if target >= self._level else self._level * 0.78 + target * 0.22
        if abs(shown - self._level) > 0.004:
            self._level = shown
            self.update()

    def reset(self) -> None:
        self._level = 0.0
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        n = self._segments
        gap = 2.0
        h = float(self.height())
        w = (self.width() - gap * (n - 1)) / n
        lit = int(round(self._level * n))
        off = QColor(self._accent)
        off.setAlphaF(0.16)
        for i in range(n):
            p.setBrush(self._accent if i < lit else off)
            p.drawRoundedRect(QRectF(i * (w + gap), 0, w, h), 2, 2)
        p.end()


# ---------------------------------------------------------------------------
# Offline ONNX Model Download Dialog
# ---------------------------------------------------------------------------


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


class ModelSetupDialog(QDialog):
    """Shows local sherpa-onnx model status and lets the user download all with one click."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._worker: _ModelDownloadWorker | None = None
        self.setWindowTitle("离线语音与说话人模型管理")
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
            title.setStyleSheet(f"font-weight: 700; color: {C['ink']};")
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
            row.addWidget(badge)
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
        self._worker = None
        self.cancel_dl_btn.setVisible(False)
        self.progress_bar.setValue(100)
        self._refresh_status()
        QMessageBox.information(self, "下载完成", "所有离线语音识别与声纹模型已准备就绪！")

    def _on_failed(self, err: str) -> None:
        self._worker = None
        self.cancel_dl_btn.setVisible(False)
        self.progress_bar.setVisible(False)
        self.progress_label.setText(f"提示：{err}")
        self._refresh_status()
        if "取消" not in err:
            QMessageBox.warning(self, "下载未完成", err)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2000)
        super().closeEvent(event)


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


class LLMSetupDialog(QDialog):
    """Unified dialog supporting both 100% Local Ollama and Cloud OpenAI-compatible APIs."""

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
        self.setWindowTitle("大模型引擎配置（本地 Ollama / 云端 API）")
        self.setMinimumWidth(650)
        self._build_ui()
        self._refresh_ollama()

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
        self.radio_ollama = QRadioButton("本地 Ollama（100% 离线隐私）")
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

        guide_group = QGroupBox("尚未安装 Ollama？（自动设模型目录到 E 盘防占满 C 盘）")
        gv = QVBoxLayout(guide_group)
        tip = QLabel(
            "点击下方按钮会打开终端将 OLLAMA_MODELS 设为 E:\\OllamaModels 并通过 winget 安装 Ollama；"
            "安装完毕后点上方「检测连接」即可拉取 qwen2.5:7b。"
        )
        tip.setWordWrap(True)
        tip.setObjectName("MutedLabel")
        gv.addWidget(tip)

        install_row = QHBoxLayout()
        winget_btn = QPushButton("打开终端：设模型到 E 盘并安装 Ollama")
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
            "如果希望更强的长文总结质量，或分享给无独立显卡的同事使用，可直接配置 DeepSeek、通义千问等 OpenAI 兼容 API（仅发送整理后的文字逐字稿，不上传录音文件）。"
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
        self.cloud_status_lbl.setText(msg)
        self.cloud_status_lbl.setStyleSheet(
            f"color: {C['green'] if ok else C['red_text']}; font-weight: 700;"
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
                self.ollama_status_lbl.setStyleSheet(f"color: {C['green']}; font-weight: 700;")
                self.installed_combo.addItems(models)
                self.installed_combo.setCurrentText(current_text if current_text in models else models[0])
            else:
                self.ollama_status_lbl.setText("Ollama 运行中，但尚未下载模型，请在下方拉取 qwen2.5:7b")
                self.ollama_status_lbl.setStyleSheet(f"color: {C['amber']}; font-weight: 700;")
                self.installed_combo.setCurrentText(current_text)
            self.pull_btn.setEnabled(True)
        else:
            self.ollama_status_lbl.setText(err)
            self.ollama_status_lbl.setStyleSheet(f"color: {C['red_text']}; font-weight: 700;")
            self.installed_combo.setCurrentText(current_text)
            self.pull_btn.setEnabled(False)

    def _launch_install_terminal(self) -> None:
        target_models_dir = "E:\\OllamaModels" if Path("E:/").exists() else str(Path.home() / "OllamaModels")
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
            QMessageBox.information(self, "未检测到 Ollama", msg)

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
        self._pull_worker = None
        self.cancel_pull_btn.setVisible(False)
        self.pull_bar.setValue(100)
        self.pull_status.setText(f"模型 {model_name} 下载完成！")
        self._refresh_ollama()
        self.installed_combo.setCurrentText(model_name)
        QMessageBox.information(self, "下载完成", f"本地大模型 {model_name} 已下载完毕并自动选中！")

    def _on_pull_err(self, err: str) -> None:
        self._pull_worker = None
        self.cancel_pull_btn.setVisible(False)
        self.pull_bar.setVisible(False)
        self.pull_btn.setEnabled(True)
        self.pull_status.setText(f"提示：{err}")
        if "取消" not in err:
            QMessageBox.warning(self, "模型拉取失败", err)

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

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._pull_worker and self._pull_worker.isRunning():
            self._pull_worker.cancel()
            self._pull_worker.wait(2000)
        super().closeEvent(event)


# Backwards-compatible alias
OllamaSetupDialog = LLMSetupDialog


# ---------------------------------------------------------------------------
# Voiceprint Library Management Dialog
# ---------------------------------------------------------------------------


class VoiceprintDialog(QDialog):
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
        self.setWindowTitle("本地熟人声纹库")
        self.setMinimumSize(540, 440)
        self._build_ui()
        self._reload_list()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)

        tip = QLabel(
            "声纹库基于阿里 3D-Speaker 声纹特征，全部保存在本机。录入同事或自己的声音后，后续开会无需手动重命名即可自动识别出真实姓名。\n"
            "• 快捷方式：在任意会议中点「重命名发言人」并勾选「存入声纹库」即可一键记住该发言人声音！"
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
        if not self.db.profiles:
            item = QListWidgetItem("（声纹库为空：可在会议中点「重命名发言人」存入，或点击下方从单人语音文件录入）")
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
        name, ok = QInputDialog.getText(
            self,
            "录入熟人姓名",
            "请输入这位发言人的真实姓名或称呼（如：王总 / 张工）：",
            text=Path(file_path).stem,
        )
        if not ok or not name.strip():
            return
        try:
            vec = self.transcriber.extract_voiceprint_from_file(file_path)
            self.db.enroll_embedding(name.strip(), vec)
            self._reload_list()
            QMessageBox.information(
                self,
                "声纹录入成功",
                f"已成功将「{name.strip()}」的声音存入本地声纹库！下次会议出现该声音时将自动标出姓名。",
            )
        except Exception as exc:
            QMessageBox.warning(self, "声纹提取失败", str(exc))

    def _rename_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        old_name = item.data(Qt.ItemDataRole.UserRole)
        if not old_name:
            return
        new_name, ok = QInputDialog.getText(self, "重命名声纹档案", "请输入新姓名：", text=old_name)
        if ok and new_name.strip() and new_name.strip() != old_name:
            self.db.rename_profile(old_name, new_name.strip())
            self._reload_list()

    def _delete_selected(self) -> None:
        item = self.list_widget.currentItem()
        if not item:
            return
        name = item.data(Qt.ItemDataRole.UserRole)
        if not name:
            return
        ans = QMessageBox.question(
            self,
            "确认删除声纹",
            f"确定从声纹库删除「{name}」吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.db.delete_profile(name)
            self._reload_list()


# ---------------------------------------------------------------------------
# Custom Glossary & Hotwords Dialog
# ---------------------------------------------------------------------------


class GlossaryDialog(QDialog):
    """Edit domain hotwords and deterministic ASR homophone replacements."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.glossary = Glossary.load(config.glossary_path)
        self.apply_to_current = False
        self.setWindowTitle("热词与专有名词纠错词典")
        self.setMinimumSize(580, 500)
        self._build_ui()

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


class SpeakerRenameDialog(QDialog):
    """Map raw speaker labels to real names and optionally enroll them into local VoiceprintDB."""

    def __init__(
        self,
        speakers: list[str],
        current_aliases: dict[str, str],
        available_embeddings: dict[str, list[float]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("重命名发言人 & 录入熟人声纹")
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
            edit = QLineEdit(current_aliases.get(sp, ""))
            edit.setPlaceholderText(f"输入真实姓名（当前：{sp}）")
            row.addWidget(edit, 1)

            cb = QCheckBox("存入声纹库")
            has_emb = bool(embs.get(sp))
            cb.setEnabled(has_emb)
            cb.setChecked(has_emb)
            if not has_emb:
                cb.setToolTip("该旧记录未包含声纹特征，无法存入声纹库")
            row.addWidget(cb)

            form.addRow(f"{sp} →", row)
            self._edits[sp] = edit
            self._enroll_cbs[sp] = cb
        layout.addLayout(form)

        self.replace_in_minutes_cb = QCheckBox("同步替换当前会议纪要中的旧称呼")
        self.replace_in_minutes_cb.setChecked(True)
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
# General Settings Dialog
# ---------------------------------------------------------------------------


class SettingsDialog(QDialog):
    """Audio devices, diarization/voiceprint thresholds, storage paths, and auto-cleanup."""

    def __init__(self, config: AppConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("应用设置")
        self.setMinimumWidth(580)
        self._build_ui()
        self._load_audio_devices()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 14, 22, 18)
        layout.setSpacing(6)

        audio_group = QGroupBox("声音监听设备与声道设置（仅实时转文字，不保存录音）")
        af = QFormLayout(audio_group)
        af.setHorizontalSpacing(14)
        af.setVerticalSpacing(10)

        self.mic_combo = QComboBox()
        self.lb_combo = QComboBox()
        refresh_dev_btn = QPushButton("刷新设备列表")
        refresh_dev_btn.clicked.connect(self._load_audio_devices)

        af.addRow("麦克风设备：", self.mic_combo)
        af.addRow("电脑系统声音（回环）：", self.lb_combo)
        af.addRow("", refresh_dev_btn)

        self.my_name_edit = QLineEdit(self.config.my_speaker_name)
        af.addRow("本机麦克风默认称呼：", self.my_name_edit)

        self.echo_cb = QCheckBox("开启扬声器串音抑制（未戴耳机开外放时，减少远端声音串入麦克风）")
        self.echo_cb.setChecked(self.config.echo_suppression)
        af.addRow("", self.echo_cb)
        layout.addWidget(audio_group)

        asr_group = QGroupBox("离线识别、音色分离与熟人声纹匹配")
        sf = QFormLayout(asr_group)
        sf.setHorizontalSpacing(14)
        sf.setVerticalSpacing(10)

        self.lang_combo = QComboBox()
        langs = [
            ("auto", "自动检测（中/英混合推荐）"),
            ("zh", "强制中文"),
            ("en", "强制英文"),
            ("yue", "粤语"),
            ("ja", "日语"),
            ("ko", "韩语"),
        ]
        for code, label in langs:
            self.lang_combo.addItem(label, code)
        idx = self.lang_combo.findData(self.config.asr_language)
        if idx >= 0:
            self.lang_combo.setCurrentIndex(idx)
        sf.addRow("识别语言：", self.lang_combo)

        self.diar_cb = QCheckBox("启用按音色区分发言人（电脑音频/导入文件自动区分 发言人A / B / C...）")
        self.diar_cb.setChecked(self.config.enable_diarization)
        sf.addRow("", self.diar_cb)

        self.diar_mic_cb = QCheckBox("双轨模式下也对本地麦克风按音色区分多人（适合身旁还有同事说话时）")
        self.diar_mic_cb.setChecked(self.config.diarize_mic_in_dual)
        sf.addRow("", self.diar_mic_cb)

        self.spk_spin = QSpinBox()
        self.spk_spin.setRange(0, 15)
        self.spk_spin.setSpecialValueText("自动判断人数")
        self.spk_spin.setValue(self.config.expected_speakers)
        sf.addRow("预期发言人数：", self.spk_spin)

        self.thresh_spin = QDoubleSpinBox()
        self.thresh_spin.setRange(0.20, 0.65)
        self.thresh_spin.setSingleStep(0.02)
        self.thresh_spin.setValue(self.config.speaker_similarity_threshold)
        self.thresh_spin.setToolTip(
            "3D-Speaker 音色聚类阈值（默认 0.36）：调高更容易拆出更多发言人；调低更倾向合并相近音色"
        )
        sf.addRow("音色区分灵敏度：", self.thresh_spin)

        self.vp_match_spin = QDoubleSpinBox()
        self.vp_match_spin.setRange(0.32, 0.75)
        self.vp_match_spin.setSingleStep(0.02)
        self.vp_match_spin.setValue(self.config.voiceprint_match_threshold)
        self.vp_match_spin.setToolTip(
            "与本地声纹库自动认人的相似度门槛（默认 0.48）：调高更严谨防误认，调低更容易匹配熟人"
        )
        sf.addRow("声纹库自动认人阈值：", self.vp_match_spin)

        self.threads_spin = QSpinBox()
        self.threads_spin.setRange(1, 16)
        self.threads_spin.setValue(self.config.num_threads)
        sf.addRow("CPU 推理线程数：", self.threads_spin)
        layout.addWidget(asr_group)

        beh_group = QGroupBox("文档与存储偏好")
        bf = QFormLayout(beh_group)
        bf.setHorizontalSpacing(14)
        bf.setVerticalSpacing(10)

        data_row = QHBoxLayout()
        self.data_dir_edit = QLineEdit(self.config.data_dir)
        data_btn = QPushButton("选择...")
        data_btn.clicked.connect(self._browse_data_dir)
        data_row.addWidget(self.data_dir_edit, 1)
        data_row.addWidget(data_btn)
        bf.addRow("会议文档存储目录：", data_row)

        self.auto_sum_cb = QCheckBox("文字转写完成后自动调用大模型生成结构化会议纪要")
        self.auto_sum_cb.setChecked(self.config.auto_summarize_after_transcribe)
        bf.addRow("", self.auto_sum_cb)

        privacy_note = QLabel(
            "隐私说明：会议监听产生的临时音频仅用于离线转写与声纹识别，结束后自动彻底销毁，本地仅保存文字与文档。"
        )
        privacy_note.setWordWrap(True)
        privacy_note.setObjectName("MutedLabel")
        bf.addRow("", privacy_note)

        self.exp_tr_cb = QCheckBox("导出 Markdown / Word 时在附录中包含完整发言逐字稿")
        self.exp_tr_cb.setChecked(self.config.export_include_transcript)
        bf.addRow("", self.exp_tr_cb)

        self.tray_cb = QCheckBox("关闭主窗口时最小化到右下角系统托盘（不退出程序）")
        self.tray_cb.setChecked(self.config.minimize_to_tray)
        bf.addRow("", self.tray_cb)
        layout.addWidget(beh_group)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("保存设置")
        buttons.button(QDialogButtonBox.StandardButton.Save).setObjectName("PrimaryBtn")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addSpacing(10)
        layout.addWidget(buttons)
        polish_combos(self)

    def _load_audio_devices(self) -> None:
        mics, loopbacks, def_mic, def_lb = list_audio_devices()
        self.mic_combo.clear()
        self.mic_combo.addItem("系统默认麦克风（自动检测）", -1)
        for m in mics:
            tag = " [默认]" if m.index == def_mic else ""
            self.mic_combo.addItem(f"{m.name}{tag}", m.index)
        mi = self.mic_combo.findData(self.config.mic_device_index)
        self.mic_combo.setCurrentIndex(mi if mi >= 0 else 0)

        self.lb_combo.clear()
        self.lb_combo.addItem("系统默认扬声器输出（自动检测）", -1)
        for lb in loopbacks:
            tag = " [默认]" if lb.index == def_lb else ""
            self.lb_combo.addItem(f"{lb.name}{tag}", lb.index)
        li = self.lb_combo.findData(self.config.loopback_device_index)
        self.lb_combo.setCurrentIndex(li if li >= 0 else 0)

    def _browse_data_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择会议数据存储目录", self.data_dir_edit.text())
        if chosen:
            self.data_dir_edit.setText(chosen)

    def _save(self) -> None:
        self.config.mic_device_index = int(self.mic_combo.currentData())
        self.config.loopback_device_index = int(self.lb_combo.currentData())
        self.config.my_speaker_name = self.my_name_edit.text().strip() or "我"
        self.config.echo_suppression = self.echo_cb.isChecked()
        self.config.asr_language = str(self.lang_combo.currentData())
        self.config.enable_diarization = self.diar_cb.isChecked()
        self.config.diarize_mic_in_dual = self.diar_mic_cb.isChecked()
        self.config.expected_speakers = int(self.spk_spin.value())
        self.config.speaker_similarity_threshold = float(self.thresh_spin.value())
        self.config.voiceprint_match_threshold = float(self.vp_match_spin.value())
        self.config.num_threads = int(self.threads_spin.value())
        self.config.data_dir = self.data_dir_edit.text().strip() or self.config.data_dir
        self.config.auto_summarize_after_transcribe = self.auto_sum_cb.isChecked()
        self.config.export_include_transcript = self.exp_tr_cb.isChecked()
        self.config.minimize_to_tray = self.tray_cb.isChecked()
        self.config.save()
        self.accept()
