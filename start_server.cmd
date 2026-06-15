@echo off
cd /d "%~dp0"
python app.py 8000 >> work\server.out.log 2>> work\server.err.log
