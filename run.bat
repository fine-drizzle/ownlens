@echo off
rem OwnLens - launcher.
rem
rem Usage:
rem   run.bat           open in your default browser (keeps console for logs)
rem   run.bat desktop   open in a standalone desktop window (Edge WebView2)
rem
rem Phone / LAN access is toggled directly inside Settings (General), so there
rem is no separate LAN launcher.
rem
rem All environment setup (Python, PyTorch CPU/GPU, packages) lives in
rem scripts\setup.ps1, so there is exactly one copy of that logic and every
rem launcher shares it. On a machine with no Python at all, setup.ps1
rem downloads a self-contained installer (uv) and a private Python for you.
rem
rem This file is kept plain ASCII on purpose: cmd.exe reads .bat using the
rem console codepage, and non-ASCII text in here produced garbled
rem "not recognized as a command" errors during testing.
setlocal
cd /d "%~dp0"

set "PS_ARGS="
if /I "%~1"=="desktop" set "PS_ARGS=-Desktop"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" %PS_ARGS%
exit /b %errorlevel%
