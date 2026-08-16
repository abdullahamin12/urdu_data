@echo off
start "" powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "%~dp0main\start_pipeline.ps1"
echo.
echo Urdu LLM pipeline launcher started.
echo (If it was already running, this does nothing — see main\launcher.log)
echo.
echo Progress : main\pipeline.log
echo Launcher : main\launcher.log
echo.
pause
