@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   المكتبة الشاملة المطورة 2.0 - التجهيز والتشغيل التلقائي
echo ============================================================
echo.

set "NUQTA_DIR=%~dp0ext_runtime\ocr_core\models\nuqta"
if not exist "%NUQTA_DIR%" mkdir "%NUQTA_DIR%"

REM 1. Assemble split 4B model if present in current folder or Downloads
set "DL_DIR=%USERPROFILE%\Downloads"
for %%D in ("%~dp0." "%DL_DIR%") do (
    if not exist "%NUQTA_DIR%\nuqta-ocr-4b-Q4_K_M.gguf" (
        if exist "%%~D\nuqta-ocr-4b-Q4_K_M.gguf.part01" if exist "%%~D\nuqta-ocr-4b-Q4_K_M.gguf.part02" (
            echo [*] جاري تجميع نموذج Nuqta-4B من %%~D ...
            copy /b "%%~D\nuqta-ocr-4b-Q4_K_M.gguf.part01" + "%%~D\nuqta-ocr-4b-Q4_K_M.gguf.part02" "%NUQTA_DIR%\nuqta-ocr-4b-Q4_K_M.gguf" >nul
        )
    )
    for %%F in (nuqta-ocr-4b-mmproj-f16.gguf nuqta-ocr-0.8b-Q4_K_M.gguf nuqta-ocr-0.8b-mmproj-f16.gguf) do (
        if not exist "%NUQTA_DIR%\%%F" if exist "%%~D\%%F" (
            echo [*] جاري نقل %%F إلى مجلد النماذج...
            move /y "%%~D\%%F" "%NUQTA_DIR%\%%F" >nul
        )
    )
)

REM 2. Create Desktop shortcut
echo [*] جاري إنشاء اختصار على سطح المكتب...
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ws = New-Object -ComObject WScript.Shell; " ^
  "$desk = [Environment]::GetFolderPath('Desktop'); " ^
  "$sc = $ws.CreateShortcut((Join-Path $desk 'المكتبة الشاملة المطورة 2.0.lnk')); " ^
  "$sc.TargetPath = '%~dp0shamela.exe'; " ^
  "$sc.WorkingDirectory = '%~dp0'; " ^
  "$sc.Save()"

echo [*] جاري تشغيل المكتبة الشاملة المطورة 2.0...
start "" "%~dp0shamela.exe"
exit /b 0
