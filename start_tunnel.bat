@echo off
title Cloudflare Secure Tunnel - iPhone Live Feed
cls
echo =============================================================
echo   Starting Cloudflare Secure Tunnel for iPhone Live Stream
echo =============================================================
echo.
echo Look for the line:
echo ^| https://xxxxxxxxxxxxxx.trycloudflare.com
echo.
echo Open that link on your iPhone Safari browser!
echo =============================================================
echo.

"%~dp0cloudflared.exe" tunnel --url http://127.0.0.1:5000
pause
