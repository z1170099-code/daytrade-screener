@echo off
cd /d "%~dp0"
python build.py
if errorlevel 1 pause
start "" "%~dp0index.html"
