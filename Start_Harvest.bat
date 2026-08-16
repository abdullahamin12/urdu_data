@echo off
start "" powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "%~dp0text_dataset_harvest\start_harvest.ps1"
echo.
echo Urdu text dataset harvest launcher started.
echo (If it was already running, this does nothing - see text_dataset_harvest\launcher.log)
echo.
echo Progress  : text_dataset_harvest\harvest.log
echo Manifest  : text_dataset_harvest\sources_manifest.md
echo Errors    : text_dataset_harvest\error_log.txt
echo Output    : \\10.3.16.100\abdullahamin\Urdu_Text_Datasets
echo.
pause
