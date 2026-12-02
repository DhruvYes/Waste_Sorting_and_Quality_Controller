@echo off
title Waste Sorting & Quality Controller Server
cls
echo =============================================================
echo   Starting DeepSort Waste Sorting & Quality Controller Server
echo =============================================================
echo.
cd /d "%~dp0WEB_APP"
python app.py
pause
