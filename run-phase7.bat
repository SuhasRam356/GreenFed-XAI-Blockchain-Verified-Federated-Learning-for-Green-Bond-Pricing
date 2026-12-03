@echo off
setlocal
cd /d "%~dp0"
if not exist "frontend\dist\index.html" (
    echo Building frontend production bundle...
    pushd frontend
    call npm.cmd run build
    popd
)
start "" "http://127.0.0.1:8765"
"runtime\python.exe" -B "phase7_api.py" --port 8765
endlocal
