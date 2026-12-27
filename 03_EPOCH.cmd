@echo off
cd /d "%~dp0" || exit /b 1
".venv\Scripts\python.exe" -u test_lora.py --epoch
set "rc=%errorlevel%"
if not "%rc%"=="0" echo FAILED - check the error above.
pause
exit /b %rc%
