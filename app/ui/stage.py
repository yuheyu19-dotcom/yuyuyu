"""The start page's picture, alive: the graphics card moves every grain of light, about 30 times a second.

``art.hero`` paints the same meeting as a still. That one is used wherever this cannot run.
"""

from __future__ import annotations

import base64
import ctypes
import logging
import struct
import sys
import time
from collections.abc import Callable

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QRhiDriverInfo,
    QGuiApplication,
    QImage,
    QRhiBuffer,
    QRhiDepthStencilClearValue,
    QRhiGraphicsPipeline,
    QRhiSampler,
    QRhiShaderResourceBinding,
    QRhiShaderStage,
    QRhiTexture,
    QRhiTextureRenderTargetDescription,
    QRhiColorAttachment,
    QRhiVertexInputAttribute,
    QRhiVertexInputBinding,
    QRhiVertexInputLayout,
    QRhiViewport,
    QShader,
)
from PySide6.QtWidgets import QRhiWidget, QWidget

from app.ui import art
from app.ui.shader_pack import PACK
from app.ui.styles import C, is_dark

log = logging.getLogger(__name__)

_VOICES = 16
_SOFT = 8  # the haze is drawn on a canvas this many times smaller
_REPLAY = 48.0  # seconds for the quiet light that walks through the meeting
_SCENE = 64 + 16 * 3 + 16 * 3 * _VOICES
_FRAME = 64 + 16 * 5


def wanted() -> bool:
    """Moving pictures need a real screen and a graphics card."""
    return QGuiApplication.platformName() not in ("offscreen", "minimal")


def calm() -> bool:
    """The user has switched animations off in Windows."""
    if sys.platform != "win32":
        return False
    on = ctypes.c_int(1)
    ctypes.windll.user32.SystemParametersInfoW(0x1042, 0, ctypes.byref(on), 0)  # SPI_GETCLIENTAREAANIMATION
    return not on.value


def _shader(name: str) -> QShader:
    return QShader.fromSerialized(base64.b64decode(PACK[name]))


class Stage(QRhiWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._grains, self._env, self._each = art.grains(art.SAMPLE)
        self._shapes = art.bundles(art.SAMPLE)[2]
        self._fresh = True  # the grains still have to be handed to the card
        self._gpu: dict = {}
        self._rhi = None
        self._broken = False
        # asked before every frame: where the text begins, the glass card lying on top, its corner radius
        self.surroundings: Callable[[], tuple[float, QRectF, float]] = lambda: (self.height() * .62, QRectF(), 0.0)
        self.opacity = 1.0
        self._clock = 0.0  # seconds of movement so far
        self._pace = 0.0  # 0 resting .. 1 moving
        self._last = 0.0
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)  # the default rounds 33 ms up to 47
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)
        QGuiApplication.instance().applicationStateChanged.connect(self._wake)

    # -- what is shown -------------------------------------------------------------

    def set_spans(self, spans) -> None:
        spans = tuple(s for s in spans if s[0] < _VOICES) or art.SAMPLE
        self._grains, self._env, self._each = art.grains(spans)
        self._shapes = art.bundles(spans)[2]
        self._fresh = True
        self.update()

    # -- movement ------------------------------------------------------------------

    def _moving(self) -> bool:
        app_in_front = QGuiApplication.applicationState() == Qt.ApplicationState.ApplicationActive
        return (app_in_front and self.isVisible() and not self.window().isMinimized()
                and not self.visibleRegion().isEmpty() and not calm())

    def _wake(self, *_state) -> None:
        if self._moving() and not self._timer.isActive():
            self._last = time.perf_counter()
            self._timer.start()

    def _tick(self) -> None:
        now = time.perf_counter()
        step = min(.1, now - self._last)
        self._last = now
        goal = 1.0 if self._moving() else 0.0
        self._pace += max(-step / .5, min(step / 1.2, goal - self._pace))  # drifts off and to a halt, never jerks
        self._clock += step * self._pace
        self.update()
        if goal == 0.0 and self._pace <= 0.0:
            self._timer.stop()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._wake()

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        self._timer.stop()

    def refresh(self) -> None:
        """Something around the picture has moved."""
        self.update()
        self._wake()

    # -- drawing -------------------------------------------------------------------

    def releaseResources(self) -> None:  # noqa: N802
        self._gpu = {}
        self._rhi = None

    def _give_up(self, why) -> None:
        if not self._broken:
            self._broken = True
            log.warning("the moving picture is unavailable: %s", why)
            QTimer.singleShot(0, self.renderFailed.emit)

    def initialize(self, cb) -> None:
        try:
            self._prepare()
        except Exception as error:  # noqa: BLE001 - whatever the driver dislikes, the still picture works
            self._give_up(error)

    def render(self, cb) -> None:
        if self._broken:
            return
        try:
            self._draw(cb)
        except Exception as error:  # noqa: BLE001
            self._give_up(error)

    def _prepare(self) -> None:
        rhi = self.rhi()
        if rhi.driverInfo().deviceType == QRhiDriverInfo.DeviceType.CpuDevice:
            raise RuntimeError("no graphics card, only software rendering")
        if rhi is not self._rhi and self._rhi is not None:
            self._gpu = {}
        self._rhi = rhi
        if not self._gpu:
            self._build(rhi)
        self._canvases(rhi, self.renderTarget().pixelSize())

    def _build(self, rhi) -> None:
        g = self._gpu
        dynamic, uniform = QRhiBuffer.Type.Dynamic, QRhiBuffer.UsageFlag.UniformBuffer
        g["corner"] = rhi.newBuffer(QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.VertexBuffer, 32)
        g["corner"].create()
        g["scenes"] = [rhi.newBuffer(dynamic, uniform, _SCENE) for _ in range(3)]
        g["frame"] = rhi.newBuffer(dynamic, uniform, _FRAME)
        for buf in (*g["scenes"], g["frame"]):
            buf.create()
        linear, clamp = QRhiSampler.Filter.Linear, QRhiSampler.AddressMode.ClampToEdge
        g["sampler"] = rhi.newSampler(linear, linear, QRhiSampler.Filter.None_, clamp, clamp)
        g["sampler"].create()
        g["presence"] = rhi.newTexture(QRhiTexture.Format.RGBA8, QSize(1024, _VOICES))
        g["presence"].create()
        self._fresh = True
        g["corners_sent"] = False

    def _canvases(self, rhi, size: QSize) -> None:
        g = self._gpu
        if g.get("size") == size:
            return
        g["size"] = QSize(size)
        flags = QRhiTexture.Flag.RenderTarget
        soft = QSize(max(1, size.width() // _SOFT), max(1, size.height() // _SOFT))
        for name, s in (("fine", size), ("soft", soft)):
            tex = rhi.newTexture(QRhiTexture.Format.RGBA16F, s, 1, flags)
            tex.create()
            target = rhi.newTextureRenderTarget(QRhiTextureRenderTargetDescription(QRhiColorAttachment(tex)))
            g[name + "_pass"] = target.newCompatibleRenderPassDescriptor()
            target.setRenderPassDescriptor(g[name + "_pass"])
            target.create()
            g[name], g[name + "_target"] = tex, target
        bind, stage = QRhiShaderResourceBinding, QRhiShaderResourceBinding.StageFlag
        both = stage.VertexStage | stage.FragmentStage
        g["scene_binds"] = []
        for buf in g["scenes"]:
            srb = rhi.newShaderResourceBindings()
            srb.setBindings([bind.uniformBuffer(0, both, buf),
                             bind.sampledTexture(1, stage.VertexStage, g["presence"], g["sampler"])])
            srb.create()
            g["scene_binds"].append(srb)
        srb = g["frame_binds"] = rhi.newShaderResourceBindings()
        srb.setBindings([bind.uniformBuffer(0, both, g["frame"]),
                         bind.sampledTexture(1, stage.FragmentStage, g["fine"], g["sampler"]),
                         bind.sampledTexture(2, stage.FragmentStage, g["soft"], g["sampler"])])
        srb.create()
        if "add" not in g:
            g["add"] = self._pipeline(rhi, "grain", g["scene_binds"][0], g["fine_pass"], True)
            g["develop"] = self._pipeline(rhi, "develop", srb, self.renderTarget().renderPassDescriptor(), False)

    @staticmethod
    def _pipeline(rhi, name: str, binds, render_pass, additive: bool):
        pipe = rhi.newGraphicsPipeline()
        pipe.setShaderStages([QRhiShaderStage(QRhiShaderStage.Type.Vertex, _shader(name + ".vert")),
                              QRhiShaderStage(QRhiShaderStage.Type.Fragment, _shader(name + ".frag"))])
        if additive:
            layout = QRhiVertexInputLayout()
            layout.setBindings([QRhiVertexInputBinding(8),
                                QRhiVertexInputBinding(32, QRhiVertexInputBinding.Classification.PerInstance)])
            attr, fmt = QRhiVertexInputAttribute, QRhiVertexInputAttribute.Format
            layout.setAttributes([attr(0, 0, fmt.Float2, 0), attr(1, 1, fmt.Float4, 0), attr(1, 2, fmt.Float4, 16)])
            pipe.setVertexInputLayout(layout)
            pipe.setTopology(QRhiGraphicsPipeline.Topology.TriangleStrip)
            blend, factor = QRhiGraphicsPipeline.TargetBlend(), QRhiGraphicsPipeline.BlendFactor
            blend.enable = True
            blend.srcColor = blend.dstColor = blend.srcAlpha = blend.dstAlpha = factor.One
            pipe.setTargetBlends([blend])
        pipe.setShaderResourceBindings(binds)
        pipe.setRenderPassDescriptor(render_pass)
        if not pipe.create():
            raise RuntimeError(f"cannot create the {name} pipeline")
        return pipe

    def _scene(self, clip: bytes, w: float, h: float, gain: float, half: float, inner, outer) -> bytes:
        dark = is_dark()
        head = -.2 + 1.5 * ((self._clock / _REPLAY) % 1.0)
        waves, phases, tints = [], [], []
        for v in range(_VOICES):
            lane, freq, phase = self._shapes[v] if v < len(self._shapes) else (0.0, (0.0,) * 3, (0.0,) * 4)
            waves += (lane, *freq)
            phases += [float(p) for p in phase]
            tints += (*(float(c) for c in art.tint(v, dark)), 0.0)
        return clip + struct.pack(f"<{12 + 12 * _VOICES}f", w, h, self._clock, gain, half, *inner, 0.0, *outer, head,
                                  .9, *waves, *phases, *tints)

    def _draw(self, cb) -> None:
        g, rhi = self._gpu, self._rhi
        size = g["size"]
        w, h = float(size.width()), float(size.height())
        dpr = self.devicePixelRatioF()
        res = rhi.nextResourceUpdateBatch()
        if not g["corners_sent"]:
            res.uploadStaticBuffer(g["corner"], struct.pack("<8f", -1, -1, 1, -1, -1, 1, 1, 1))
            g["corners_sent"] = True
        if self._fresh:
            data = self._grains.tobytes()
            if g.get("grains") is None or g["grains"].size() != len(data):
                g["grains"] = rhi.newBuffer(QRhiBuffer.Type.Immutable, QRhiBuffer.UsageFlag.VertexBuffer, len(data))
                g["grains"].create()
            res.uploadStaticBuffer(g["grains"], data)
            table = np.zeros((_VOICES, 1024, 4), np.uint8)
            table[: len(self._env), :, 0] = np.round(self._env[:_VOICES] * 255)
            res.uploadTexture(g["presence"], QImage(table.tobytes(), 1024, _VOICES, 4096, QImage.Format.Format_RGBA8888))
            self._fresh = False

        clip = struct.pack("<16f", *rhi.clipSpaceCorrMatrix().data())
        dark = is_dark()
        count = len(self._grains)
        gain = 34 * max(520, w * .62) / self._each  # as much light as the still picture has
        scale = max(1.0, h / 1230)
        core, near, mid, far = (.9, 2.6, 2.2, 1.5) if dark else (.55, 1.5, 1.0, .42)
        some, few = min(count, 24_000), min(count, 4_000)  # haze needs far fewer grains than dots do
        draws = ((count, gain, 3.6 * scale, (.55, core), (1.41 * scale, near)),
                 (some, gain * count / some, 33 * scale, (14 * scale, mid), (1.0, 0.0)),
                 (few, gain * count / few, 160 * scale, (71 * scale, far), (1.0, 0.0)))
        for buf, (_, power, half, inner, outer) in zip(g["scenes"], draws):
            res.updateDynamicBuffer(buf, 0, self._scene(clip, w, h, power, half, inner, outer))
        base = QColor(C["surface"])
        words, r, radius = self.surroundings()
        res.updateDynamicBuffer(g["frame"], 0, clip + struct.pack(
            "<20f", w, h, float(rhi.isYUpInFramebuffer()), dpr, base.redF(), base.greenF(), base.blueF(), float(dark),
            (words - 190) * dpr, (words + 20) * dpr, (words + 110) * dpr, self.opacity,
            r.left() * dpr, r.top() * dpr, r.right() * dpr, r.bottom() * dpr, radius * dpr, 1.9, 0, 0))

        nothing, depth = QColor(0, 0, 0, 0), QRhiDepthStencilClearValue(1.0, 0)
        for target, jobs in (("fine", (0,)), ("soft", (1, 2))):
            cb.beginPass(g[target + "_target"], nothing, depth, res)
            res = None
            s = g[target + "_target"].pixelSize()
            cb.setGraphicsPipeline(g["add"])
            cb.setViewport(QRhiViewport(0, 0, s.width(), s.height()))
            for i in jobs:
                cb.setShaderResources(g["scene_binds"][i])
                cb.setVertexInput(0, [(g["corner"], 0), (g["grains"], 0)])
                cb.draw(4, draws[i][0])
            cb.endPass()
        cb.beginPass(self.renderTarget(), base, depth)
        cb.setGraphicsPipeline(g["develop"])
        cb.setViewport(QRhiViewport(0, 0, w, h))
        cb.setShaderResources(g["frame_binds"])
        cb.draw(3)
        cb.endPass()
