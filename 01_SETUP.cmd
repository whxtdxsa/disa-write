@echo off
cd /d "%~dp0" || exit /b 1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
set "rc=%errorlevel%"
if not "%rc%"=="0" echo FAILED - check the error above.
pause
exit /b %rc%
