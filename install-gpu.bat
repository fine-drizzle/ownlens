@echo off
rem ============================================================
rem  Reinstall PyTorch with the correct CPU / GPU build.
rem ------------------------------------------------------------
rem  You normally do NOT need this file: run.bat already picks the
rem  right build automatically the first time it installs.
rem  This is the rescue path for when something changed afterwards:
rem  a new graphics card, an updated driver, or a broken install.
rem
rem  Usage:
rem    install-gpu.bat            auto-detect (recommended)
rem    install-gpu.bat cpu        force the CPU build
rem    install-gpu.bat cu126      force one specific CUDA build
rem
rem  Why you do NOT need to install the CUDA Toolkit: the PyTorch GPU
rem  wheel bundles its own CUDA runtime. The "CUDA Version" shown by
rem  nvidia-smi ("CUDA UMD Version" on newer drivers) is the maximum
rem  your driver supports, not something you must install or match.
rem
rem  This file is kept plain ASCII on purpose (see run.bat).
rem ============================================================
setlocal
cd /d "%~dp0"

set "VARIANT=auto"
if not "%~1"=="" set "VARIANT=%~1"

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" -EnsureOnly -RepairTorch -TorchVariant %VARIANT%
set "RC=%errorlevel%"

echo.
pause
exit /b %RC%
