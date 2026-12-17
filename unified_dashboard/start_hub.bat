@echo off
cd /d "%~dp0"
python hub_server.py --host 127.0.0.1 --port 8760
pause
