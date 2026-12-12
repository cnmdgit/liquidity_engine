@echo off
cd /d "%~dp0"
start "" "http://127.0.0.1:8765"
python dashboard.py --host 127.0.0.1 --port 8765 --poll-seconds 60
pause
