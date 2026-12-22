# 本地会议纪要助手 · Local Meeting Minutes

Windows 10 / 11 桌面应用，支持录制线上和线下会议、导入已有音视频、本机转写、整理纪要和跟进待办。**2.3.0** 增加了原话定位、会议重点、待办、历史版本、跨会议提问和深色外观。

**[下载 Windows x64 免安装版（142 MB）](https://github.com/yuheyu19-dotcom/yuyuyu/releases/download/v2.3.0/LocalMeetingMinutes-2.3.0-Windows-x64.zip)** · [版本说明与校验文件](https://github.com/yuheyu19-dotcom/yuyuyu/releases/tag/v2.3.0) · [所有版本](https://github.com/yuheyu19-dotcom/yuyuyu/releases)

![示例组会的纪要与逐字稿。单击右侧的 00:39 后，左侧高亮小林的发言。](docs/minutes.png)

[开始记录](docs/start.png) · [实时字幕](docs/captions.png) · [待办与重点](docs/follow-up.png) · [深色外观](docs/evening.png) · [便携版说明](docs/便携版说明.txt)

截图使用虚构的示例会议，录音界面使用模拟字幕与音量。应用使用本机语音模型识别音频，生成智能纪要和问答时可选择本机 Ollama 或外部模型服务。

## 两分钟试用

1. 在首页点击 **打开示例会议**。示例保存在本机历史列表，可右键删除。查看示例无需录音或下载模型。
2. 点击纪要中「整理并分享夜景样本」旁的 **[00:39]**，左侧会高亮小林的原话。点击发言可以校对文字、调整发言人或拆分段落。
3. 打开 **待办**，勾选第一项，查看未完成计数。可以手动增删、填写负责人、截止时间和原话时间，或从纪要表格中补充任务。手动改动待办后，纪要正文保持原样。
4. 修改纪要后打开 **历史版本**，对照旧稿或恢复。每场会议保留最近 10 份非空旧纪要。版本历史仅覆盖纪要正文。
5. 在 **会议库** 查看所有未完成事项。连接模型后可勾选 1 至 6 场会议提问，例如「小林承诺的交付时间有哪些变化？」。点击来源时间可回到对应会议核对。

## 安装与启动

### 便携版

将 Windows x64 压缩包完整解压到可写目录，保留 `_internal` 文件夹，双击 `LocalMeetingMinutes.exe`。首次使用需要下载或指定离线语音模型。包内没有个人数据、密钥和模型。若已有实例在运行，双击会唤起旧窗口。请先结束录音，等待处理完成，从系统托盘退出旧版后再启动新版。

### 从源码启动

在包含 `run.py` 的源码目录内双击 **首次安装依赖.bat**。也可使用 Python 3.10～3.12，在 PowerShell 中运行以下命令。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

后续可用 `启动会议纪要助手(无黑框).vbs` 启动。运行 `创建桌面快捷方式.ps1` 可创建桌面和开始菜单入口。

### 首次配置

- **离线语音模型**。在左侧下载模型或指定已有目录。SenseVoiceSmall 负责转写，Silero VAD 和 3D-Speaker ERes2Net 协助分段和区分发言人。语音识别通过 sherpa-onnx 在本机 CPU 上运行。
- **纪要大模型**。如需本地生成，安装 [Ollama](https://ollama.com/)，运行 `ollama pull qwen2.5:7b` 并确认本机服务可用。资源有限时可在设置中选择较小模型。也支持使用自己的 OpenAI 兼容服务。未连接模型时仍可转写、校对、手动整理和导出。
- **检查录音设备**。线上会议同时捕获麦克风和电脑声音，线下会议使用麦克风，只听电脑适合网课或回放。通过 Windows WASAPI 回环采集电脑声音。正式录制前可选择设备并短暂测试两路音量，测试不保存音频。也可以直接拖入 WAV、MP3、M4A、MP4 或 MKV 等文件。

## 记录、复核和导出

| 操作 | 用法 |
|---|---|
| 录音时记重点 | 按 `Ctrl+M` 或点「标重点」。快捷键在主窗口或悬浮字幕窗口获得焦点时有效。会后在「待办」中查看和定位。 |
| 同时看其他窗口 | 打开置顶的悬浮字幕，可暂停、继续、标记或返回。首页可切换深浅外观。 |
| 查找会议 | `Ctrl+F` 聚焦侧栏搜索，可查标题、发言人、逐字稿、纪要与待办。`Ctrl+B` 折叠或展开侧栏。 |
| 整理文字 | 提供标准纪要、精简群发、项目周会、客户访谈和技术评审模板，支持指令润色和单场追问。可在热词词典设置 `错词=正词`。 |
| 导出 | 选择 Word 或 Markdown，在确认窗口独立选择是否附上逐字稿与跟进清单。新安装默认不附逐字稿，升级时沿用原设置。 |

长会议提问先按关键词和发言上下文选取节选。本机 Ollama 可辅助扩展查询词。跨会议回答下方另列关键词匹配的原话，便于与模型回答对照。模型可能遗漏内容或误解人名、相对日期和责任归属，**发出纪要前请核对时间戳与逐字稿**。时间戳用于定位文字，应用不提供会后录音回放。

## 保存、恢复与隐私

- 录制前请向参会人说明录音方式和文字用途。录制期间使用临时音频，处理完毕后清理，下次正常启动时尝试清理遗留缓存。不保证异常断电后无残留或磁盘安全擦除。导入的原始文件由你保管。
- 开启实时转写后，每 15 秒检查并保存有变化的定稿文字和标记。异常中断后，从历史列表的「可恢复」记录取回已落盘内容。尚未定稿的发言或未到保存时间的部分可能丢失。编辑纪要后约 2.5 秒自动保存。若提示保存失败，请恢复目录写权限或磁盘空间后点击重试，再退出程序。
- 默认在程序目录存放 `config.json`、`data/` 和 `models/`。会议、模型可以设置到其他位置。备份或迁移时请同时检查配置的实际路径。旧会议可直接打开，回退旧版本前请另存新版数据，旧程序可能忽略或丢弃新增字段。
- `config.json` 可能包含明文 API 密钥。会议目录可能包含逐字稿、纪要历史、任务及发言人特征向量。改名时默认不加入熟人声纹库，选中后才用于后续匹配。请勿将配置、会议目录、声纹库、词典、导出文档或个人备份提交到公开仓库。
- 使用外部模型时，标题、发言、纪要、热词、问题及相关上下文可能发送到指定服务。单场会议第一次向外部模型发送文字时请求确认。授权仅限本次运行、该会议和该模型服务，后续润色与追问可沿用。跨会议提问只使用勾选的会议，向外部模型提问时每次确认。需要完全本地处理时，请预先备好模型，选择本机 Ollama 并核对服务地址。

## 测试与打包

在已安装依赖的源码目录运行以下命令。自动化测试使用临时目录、虚构记录和模拟设备。自检包含示例会议、原话定位、待办及 Word 导出。可额外指定本地模型目录与一段有人声的音频，检查离线识别。

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B run.py --self-test
.\.venv\Scripts\python.exe -B run.py --self-test --test-audio ".\models" ".\sample.wav"
```

在 Windows x64 上构建免安装包时再安装 PyInstaller。构建脚本会运行自检、打包并校验 ZIP，输出到 `dist/`，附有 SHA-256 文件。已有同版本压缩包时需要先另存。可给构建脚本传入相同的 `--test-audio` 参数。

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller
.\.venv\Scripts\python.exe tools\build_windows.py
```

## 项目结构

```text
local-meeting-minutes/
├── docs/                           # 便携版说明与示例截图
├── tests/                          # 业务逻辑、存储和 Qt 交互回归测试
├── tools/build_windows.py          # Windows 便携版构建与校验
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
    ├── review.py                   # 原话检索、时间戳、待办解析和示例会议
    ├── storage.py                  # 本地纯文档历史库管理
    ├── audio_recorder.py           # Windows WASAPI 双轨同步监听采集
    ├── audio_utils.py              # FFmpeg 多格式解码、重采样、串音抑制
    ├── model_manager.py            # 离线 ONNX 模型下载与校验
    ├── voiceprint_db.py            # 本地熟人声纹库（512 维 ERes2Net）
    ├── glossary.py                 # 自定义热词与同音纠错词典
    ├── transcriber.py              # SenseVoice + 3D-Speaker 离线识别与聚类
    ├── live_transcriber.py         # 录音时的实时字幕引擎（VAD + 滚动重识别 + 在线声纹）
    ├── summarizer.py               # Ollama / 云端 API 流式总结、润色与问答
    ├── exporter.py                 # 行政级排版 Word (.docx) & Markdown 导出
    └── ui/                         # PySide6 界面
        ├── main_window.py          # 主窗口：导航、会议页、录音与生成流程
        ├── review.py               # 会议库、重点、待办、历史版本与自动保存
        ├── devices.py              # 录音输入选择与电平检查
        ├── pages.py                # 首页与录音页
        ├── live_view.py            # 实时字幕视图与声波
        ├── components.py           # 富文本、历史列表等通用组件
        ├── feedback.py             # 轻提示、对话框、开关
        ├── widgets.py              # 设置、模型、声纹、词典等窗口
        └── styles.py / icons.py    # 主题与图标
```

---

## 致谢与开源模型许可

本项目代码采用 **[MIT License](LICENSE)** 开源。模型、框架及其他依赖适用各自的许可，具体版本请参阅相应项目和随附许可文件。

| 组件 / 模型 | 用途 | 开源协议 |
| :--- | :--- | :--- |
| [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | 离线 ONNX 语音推理框架 | Apache-2.0 |
| [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) | 多语种语音识别与标点恢复 | Apache-2.0 / FunAudioLLM |
| [3D-Speaker ERes2Net](https://github.com/modelscope/3D-Speaker) | 中文说话人声纹提取与聚类 | Apache-2.0 |
| [Silero VAD](https://github.com/snakers4/silero-vad) | 语音活动检测 | MIT |
| [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) | Windows WASAPI 回环采集 | MIT |
| [PySide6](https://doc.qt.io/qtforpython-6/) | Qt 6 桌面界面框架 | LGPL-3.0 |
| [python-docx](https://github.com/python-openxml/python-docx) | Word 文档排版生成 | MIT |
