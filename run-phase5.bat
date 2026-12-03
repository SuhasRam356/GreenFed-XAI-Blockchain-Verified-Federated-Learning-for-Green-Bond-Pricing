@echo off
setlocal
cd /d "%~dp0"
"runtime\python.exe" -B "fabric\network.py" %*
set "result=%errorlevel%"
if "%~1"=="" pause
exit /b %result%


