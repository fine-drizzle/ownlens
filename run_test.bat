@echo off
setlocal
rem Frontend test mode: isolated DB, no password, auto-imports .\test_img.
rem Environment setup is shared with run.bat via scripts\setup.ps1.
cd /d "%~dp0"

if not exist "test_img" mkdir "test_img"

set "LIS_TEST_MODE=1"
set "LIS_TEST_MEDIA_DIR=%~dp0test_img"
set "LIS_DATA_DIR=%~dp0data-test"
set "LIS_JOB_WORKERS=3"

rem Optional: run_test.bat reset clears test metadata/derived files but keeps
rem downloaded model weights for a fast clean test run.
if /I "%~1"=="reset" (
    echo Resetting isolated frontend test data...
    if exist "data-test\library.sqlite3" del /f /q "data-test\library.sqlite3"
    if exist "data-test\library.sqlite3-wal" del /f /q "data-test\library.sqlite3-wal"
    if exist "data-test\library.sqlite3-shm" del /f /q "data-test\library.sqlite3-shm"
    if exist "data-test\thumbs" rmdir /s /q "data-test\thumbs"
    if exist "data-test\transcodes" rmdir /s /q "data-test\transcodes"
    if exist "data-test\backups" rmdir /s /q "data-test\backups"
)

echo Test media: %LIS_TEST_MEDIA_DIR%
echo Test data : %LIS_DATA_DIR%

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup.ps1" -Port 8011
exit /b %errorlevel%
