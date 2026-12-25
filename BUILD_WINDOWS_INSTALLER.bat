@echo off
title AXIRO Studio v1.0.1 - Windows Installer Compiler (.exe and .msi)
echo ==============================================================
echo   AXIRO Studio v1.0.1 - Windows-Only Installer Compiler
echo   Pilih format installer Windows yang ingin dikompilasi:
echo ==============================================================
echo   [1] Keduanya: NSIS (.exe) + WiX (.msi)  [Rekomendasi]
echo   [2] Hanya Setup .exe (NSIS)
echo   [3] Hanya Installer .msi (WiX)
echo   [4] Keduanya + Native AVX2 CPU + Cranelift JIT
echo   [5] Keduanya + Native NVIDIA CUDA FP64
echo ==============================================================
set /p CHOICE="Masukkan pilihan (1-5) [default 1]: "

if "%CHOICE%"=="" set CHOICE=1

if "%CHOICE%"=="1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target both -Mode portable
) else if "%CHOICE%"=="2" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target exe -Mode portable
) else if "%CHOICE%"=="3" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target msi -Mode portable
) else if "%CHOICE%"=="4" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target both -Mode native -IncludeJit
) else if "%CHOICE%"=="5" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target both -Mode portable -IncludeCuda
) else (
    echo Pilihan tidak dikenal. Menjalankan default [1]...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build-windows-installer.ps1" -Target both -Mode portable
)

echo.
pause
