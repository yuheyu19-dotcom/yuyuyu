# 本地会议纪要助手（Local Meeting Minutes）

> **零录音留存 · 离线声纹自动认人 · 专业会议文档生成（Windows 桌面应用）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6.svg)](#快速开始)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#快速开始)

一款专为 Windows 打造的 **隐私优先、纯文本文档导向** 的开源会议纪要桌面工具。支持免虚拟声卡监听线上/线下会议，本地离线完成中文/中英混合语音转写与多人音色分离，结束后**立即销毁临时音频（零录音文件残留）**，并结合 **熟人声纹库、热词纠错词典与本地 Ollama / 云端 API 双引擎大模型** 生成可直接归档分发的专业 Word / Markdown 会议纪要。

---

## 核心特性

- **零录音留存（转完即焚）**
  - 会议期间仅在系统临时目录缓存音频流，转写并提取完声纹特征后**自动彻底销毁临时音频**，本地仅留存结构化文本逐字稿、512 维声纹向量与会议纪要文档。
  - 支持直接导入外部音视频文件（`.wav / .mp3 / .m4a / .mp4 / .mkv` 等，内置 FFmpeg 免安装）转为文档，同样不复制音频副本。
- **Windows 原生双轨监听（免装虚拟声卡）**
  - 基于 **WASAPI Loopback**（`PyAudioWPatch`），同时采集**电脑系统声音**（腾讯会议 / Zoom / Teams / 飞书 / 浏览器等）与**本机麦克风**，内置外放防串音抑制与单调时钟防漂移对齐。
- **100% 本地离线语音识别 + 多人音色分离**
  - **语音识别**：阿里 FunAudioLLM **SenseVoiceSmall INT8**（中英双语自动加标点与数字规范化，亦支持粤/日/韩）。
  - **声纹分离**：**Silero VAD + 滑动窗口 3D-Speaker ERes2Net 音色突变检测 + 余弦距离层次聚类**，电脑音轨与本地麦克风均可按音色自动拆出多位发言人。
  - 全程基于 `sherpa-onnx` 在 CPU 上高速离线推理（总模型体积仅 ~200 MB），不与本地大模型抢占显卡显存。
- **本地熟人声纹库（自动认人）**
  - 在任意会议中重命名发言人（如 `发言人A → 王总`）时勾选「存入声纹库」，或从语音片段录入；以后每次开会自动标出真实姓名，无需重复改名。
- **自定义热词 & 同音纠错词典**
  - 支持维护项目代号、人名、专业术语热词以及 `错词=正词` 自动替换规则（例如 `会议既要=会议纪要`），同时作用于逐字稿与大模型提示词。
- **本地 Ollama + 云端 API 双引擎，文档级输出**
  - **100% 本地离线模式**：无缝对接 **Ollama**（支持自动静默拉起本机 Ollama、推荐 `qwen2.5:7b` / `qwen3:8b` / `qwen2.5:3b`，长会议自动 Map-Reduce 分段汇总）。
  - **云端 / 兼容 API 模式**：内置 **DeepSeek、通义千问（百炼）、智谱 GLM、Kimi、硅基流动、自定义 OpenAI 兼容接口** 6 套预设（仅发送文字逐字稿，适合无独显电脑）。
  - 内置 **5 套会议模板**（标准会议纪要 / 精简群发版 / 项目周会 / 客户访谈 / 技术评审）、**一键「指令润色」**、**「向这场会议提问」多轮追问**（带 `[MM:SS]` 时间戳定位，支持一键追加进纪要）。
- **行政级 Word (`.docx`) & Markdown 导出**
  - 导出的 Word 文档自带微软雅黑排版、会议主题页眉、动态页码（`第 X 页 / 共 Y 页`）、2×2 信息卡片、浅蓝竖条「核心结论」高亮框、自适应列宽且跨页重复表头的待办事项表。
  - 常驻 Windows 系统托盘，关闭窗口最小化到托盘，录音/监听时托盘图标自动变红提示。

---

## 技术架构

```mermaid
flowchart LR
    A["Windows WASAPI 双轨采集\n(电脑系统声音 + 本机麦克风)"] --> B["系统临时缓存\n(转写完成后自动销毁)"]
    B --> C["sherpa-onnx 离线引擎\nSilero VAD + 3D-Speaker ERes2Net + SenseVoice"]
    VP["本地熟人声纹库"] -.自动匹配真实姓名.-> C
    GL["自定义热词与纠错词典"] -.自动纠错 & 提示词注入.-> C
    C --> D["带发言人与时间戳逐字稿"]
    GL -.-> E
    D --> E["双引擎大模型\n(本地 Ollama / OpenAI 兼容 API)"]
    E --> F["结构化会议纪要 + 指令润色 + 向会议提问"]
    F --> G["Word (.docx) / Markdown (.md) 专业文档导出"]
```

---

## 快速开始（Windows 10 / 11）

### 1. 克隆项目

```bash
git clone https://github.com/yuheyu19-dotcom/yuyuyu.git
cd yuyuyu
```

### 2. 一键安装依赖并启动

直接双击项目根目录的 **`首次安装依赖.bat`**（需预先安装 Python 3.10 ~ 3.12），脚本会自动创建 `.venv` 虚拟环境、安装依赖并启动主窗口。

或者手动在终端执行：

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python run.py
```

### 3. 首次使用配置

1. **下载离线语音与声纹模型（仅首次需要，约 200 MB）**：点击主界面左下角 **「语音模型」** → **「一键下载缺失的离线模型」**，完成后即可 100% 离线转写与区分发言人。
2. **配置纪要大模型**：点击左下角 **「模型 / API」**：
   - **纯本地离线**：安装 [Ollama](https://ollama.com/) 并拉取 `qwen2.5:7b`（6GB+ 显存推荐）或 `qwen2.5:3b`（轻量推荐）；建议先设置环境变量 `OLLAMA_MODELS` 到非系统盘避免占满 C 盘。
   - **云端 API**：切换到「云端 / OpenAI 兼容 API」标签页，选择 DeepSeek / 通义千问等预设并填入 API Key。
3. **可选创建桌面图标**：右键 **`创建桌面快捷方式.ps1`** →「使用 PowerShell 运行」，即可在桌面与开始菜单生成带麦克风图标的快捷方式。

---

## 项目结构

```text
local-meeting-minutes/
├── run.py                          # 程序入口
├── requirements.txt                # Python 依赖清单
├── 首次安装依赖.bat                 # 一键配环境并启动
├── 启动会议纪要助手.bat             # 快速启动脚本
├── 启动会议纪要助手(无黑框).vbs      # 无控制台静默启动
├── 创建桌面快捷方式.ps1             # 创建桌面与开始菜单快捷方式
├── assets/app_icon.ico             # 应用图标
└── app/
    ├── config.py                   # 持久化配置管理
    ├── models.py                   # 会议记录、发言片段与模板数据模型
    ├── storage.py                  # 本地纯文档历史库管理
    ├── audio_recorder.py           # Windows WASAPI 双轨同步监听采集
    ├── audio_utils.py              # FFmpeg 多格式解码、重采样、串音抑制
    ├── model_manager.py            # 离线 ONNX 模型下载与校验
    ├── voiceprint_db.py            # 本地熟人声纹库（512 维 ERes2Net）
    ├── glossary.py                 # 自定义热词与同音纠错词典
    ├── transcriber.py              # SenseVoice + 3D-Speaker 离线识别与聚类
    ├── summarizer.py               # Ollama / 云端 API 流式总结、润色与问答
    ├── exporter.py                 # 行政级排版 Word (.docx) & Markdown 导出
    └── ui/                         # PySide6 桌面主窗口、系统托盘与配置弹窗
```

---

## 致谢与开源模型许可

本项目代码采用 **[MIT License](LICENSE)** 开源。运行所依赖的开源模型与核心框架均在用户本地按需下载，各自遵循其原始开源协议：

| 组件 / 模型 | 用途 | 开源协议 |
| :--- | :--- | :--- |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 离线 ONNX 语音推理框架 | Apache-2.0 |
| [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) | 多语种语音识别与标点恢复 | Apache-2.0 / FunAudioLLM |
| [3D-Speaker ERes2Net](https://github.com/modelscope/3D-Speaker) | 中文说话人声纹提取与聚类 | Apache-2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | 语音活动检测 | MIT |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) | Windows WASAPI 回环采集 | MIT |
| [PySide6](https://doc.qt.io/qtforpython-6/) | Qt 6 桌面界面框架 | LGPL-3.0 |
| [python-docx](https://github.com/python-openxml/python-docx) | Word 文档排版生成 | MIT |
