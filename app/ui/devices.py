"""Optional pre-meeting audio meters. No raw frames are stored or transcribed."""

from __future__ import annotations

import time
from contextlib import ExitStack

import numpy as np
import pyaudiowpatch as audio
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from app.audio_recorder import list_audio_devices
from app.ui.feedback import AppDialog, inform
from app.ui.styles import polish_combos


class DeviceCheck(AppDialog):
    """Open only the selected tracks, and only on an explicit meter-test click."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("检查录音设备")
        self.setMinimumWidth(510)
        self.config = parent.config
        self._resources = None
        self._levels = {}
        self._timer = QTimer(self, interval=80)
        self._timer.timeout.connect(self.update_levels)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        title = QLabel("检查本次会议的声音来源")
        title.setObjectName("DialogTitle")
        layout.addWidget(title)
        hint = QLabel("点击测试后，请说话或播放电脑声音。只显示音量，10 秒后自动停止，不保存声音。")
        hint.setWordWrap(True)
        hint.setObjectName("DialogBody")
        layout.addWidget(hint)
        self.controls = []
        mics, outputs, mic_id, out_id = list_audio_devices()
        mode = parent.home.mode()
        for key, label, devices, default in [
            ("mic_device_index", "麦克风", mics, mic_id),
            ("loopback_device_index", "电脑声音", outputs, out_id),
        ]:
            if (mode == "system" and key == "mic_device_index") or (
                mode == "mic" and key == "loopback_device_index"
            ):
                continue
            layout.addWidget(QLabel(label))
            combo = QComboBox()
            combo.setMinimumContentsLength(26)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.addItem("跟随系统默认", -1)
            for d in devices:
                name = d.name.replace("[Loopback]", "").strip()
                combo.addItem(name + ("（系统默认）" if d.index == default else ""), d.index)
                if d.index == default:
                    combo.setItemText(0, "跟随系统 · " + name)
            saved = getattr(self.config, key)
            if saved >= 0 and combo.findData(saved) < 0:
                combo.addItem("上次选择的设备已断开，请重新选择", saved)
            combo.setCurrentIndex(combo.findData(saved))
            layout.addWidget(combo)
            meter = QProgressBar()
            meter.setRange(0, 100)
            meter.setValue(0)
            layout.addWidget(meter)
            status = QLabel()
            status.setObjectName("MutedLabel")
            layout.addWidget(status)
            lookup = {d.index: d for d in devices}
            if default in lookup:
                lookup[-1] = lookup[default]
            self.controls.append((key, combo, lookup, meter, status))
            combo.currentIndexChanged.connect(self.reset_status)
        self.test = QPushButton("测试音量  ·  10 秒")
        self.test.setAutoDefault(False)
        self.test.clicked.connect(self.toggle)
        self.reset_status()
        actions = QHBoxLayout()
        actions.addWidget(self.test)
        actions.addStretch()
        box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        box.button(QDialogButtonBox.Ok).setText("保存选择")
        box.button(QDialogButtonBox.Cancel).setText("关闭")
        box.button(QDialogButtonBox.Ok).setObjectName("PrimaryBtn")
        box.accepted.connect(self.save_devices)
        box.rejected.connect(self.reject)
        actions.addWidget(box)
        layout.addLayout(actions)
        polish_combos(self)

    def reset_status(self):
        for _, combo, lookup, meter, label in self.controls:
            meter.setValue(0)
            label.setText("等待测试" if combo.currentData() in lookup else "设备不可用，请检查连接或重新选择")

    def save_devices(self):
        self.stop()
        for key, combo, lookup, _, _ in self.controls:
            if combo.currentData() in lookup:
                setattr(self.config, key, combo.currentData())
        self.config.save()
        self.accept()

    def _open_meter(self, pa, key, device):
        def callback(dtype, scale):
            def measure(raw, frame_count, time_info, flags):
                if raw:
                    data = np.frombuffer(raw, dtype=dtype).astype(np.float32, copy=False)
                    rms = float(np.sqrt(np.mean(data * data))) / scale
                    self._levels[key] = (time.monotonic(), min(100, int(500 * rms)))
                return (None, audio.paContinue)

            return measure

        for fmt, dtype, scale in ((audio.paInt16, np.int16, 32768), (audio.paFloat32, np.float32, 1)):
            try:
                rate = device.default_sample_rate
                stream = pa.open(
                    format=fmt,
                    channels=min(2, device.channels),
                    rate=rate,
                    input=True,
                    input_device_index=device.index,
                    frames_per_buffer=max(1, rate // 20),
                    stream_callback=callback(dtype, scale),
                )
                self._resources.callback(stream.close)
                return
            except (ValueError, OSError):
                if fmt == audio.paFloat32:
                    raise

    def toggle(self):
        if self._resources is not None:
            self.stop()
            return
        self._resources = ExitStack()
        self._levels.clear()
        self.reset_status()
        try:
            pa = audio.PyAudio()
            self._resources.callback(pa.terminate)
            started = False
            for key, combo, lookup, _, label in self.controls:
                device = lookup.get(combo.currentData())
                if not device:
                    continue
                try:
                    self._open_meter(pa, key, device)
                    label.setText("正在测试，暂未检测到声音")
                    started = True
                except (ValueError, OSError) as exc:
                    label.setText("无法打开设备，请检查权限和连接")
                    label.setToolTip(str(exc))
            if not started:
                self.stop()
                return
            for _, combo, *_ in self.controls:
                combo.setEnabled(False)
            self.deadline = time.monotonic() + 10
            self.test.setText("停止测试")
            self._timer.start()
        except Exception as exc:
            self.stop()
            inform(self, "设备测试失败", str(exc), kind="warn")

    def update_levels(self):
        now = time.monotonic()
        for key, _, _, bar, status in self.controls:
            stamp, level = self._levels.get(key, (0, 0))
            bar.setValue(level if now - stamp < 0.25 else 0)
            if bar.value() >= 2:
                status.setText("已检测到声音")
        if now >= self.deadline:
            self.stop()

    def stop(self):
        self._timer.stop()
        if self._resources is not None:
            resources, self._resources = self._resources, None
            resources.close()
        self._levels.clear()
        self.test.setText("测试音量  ·  10 秒")
        for _, combo, _, bar, label in self.controls:
            combo.setEnabled(True)
            bar.setValue(0)
            if label.text().startswith("正在测试"):
                label.setText("未检测到声音，请检查静音状态或切换设备")

    def done(self, result):
        self.stop()
        super().done(result)
