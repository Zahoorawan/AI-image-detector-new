@echo off
REM One-click run on Windows. Pass options through, e.g.:  run.bat --mode full
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 run_all.py %*
) else (
    python run_all.py %*
)
pause
