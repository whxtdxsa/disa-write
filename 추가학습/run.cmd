@echo off
set PYTHONUTF8=1
"%~dp0..\.venv\Scripts\python.exe" "%~dp0engine\main.py" %*
