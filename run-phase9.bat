@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B "phase9.py" --strict
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%

