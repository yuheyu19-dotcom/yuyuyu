@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "run.py"
) else (
    echo 未找到虚拟环境 .venv，正在尝试使用系统 Python 启动...
    python run.py
    pause
)
