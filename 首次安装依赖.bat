@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================================
echo   本地会议纪要助手 - 首次环境一键配置脚本
echo ========================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.12（安装时勾选 Add Python to PATH）。
    echo 下载地址：https://www.python.org/downloads/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

echo [2/3] 正在安装依赖包（PySide6 / PyAudioWPatch / sherpa-onnx / python-docx 等）...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [错误] 依赖安装失败，请检查网络连接或尝试配置国内 PyPI 镜像后重试。
    pause
    exit /b 1
)

echo.
echo [3/3] 依赖安装完成！正在启动「本地会议纪要助手」...
start "" ".venv\Scripts\pythonw.exe" "run.py"
echo 提示：首次使用时在软件左下角点击「语音模型」一键下载约 200MB 离线识别模型即可断网使用。
echo 如需桌面图标，可右键运行「创建桌面快捷方式.ps1」。
pause
