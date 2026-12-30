@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 启动 realtime-translate 桌面透明悬浮字幕 + 实时双语服务...
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset call_low_latency
pause
