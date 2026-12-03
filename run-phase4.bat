@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B "phase4.py" %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%

