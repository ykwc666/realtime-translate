@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 启动 BabelLive 桌面透明悬浮字幕（纯本地 Opus-MT + HY-MT1.5-1.8B，零回声 peer_only 播报）...
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset local_hymt_hybrid --tts-route peer_only
pause
