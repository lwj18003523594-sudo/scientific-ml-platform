@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem 1) 全离线完整包（x64 Windows）直接零等待无黑框启动
if not "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
  if exist "runtime\python\pythonw.exe" (
    start "" "runtime\python\pythonw.exe" -s "%~dp0scripts\launch_platform.py"
    exit /b 0
  )
)

rem 2) 已自动初始化过 .venv_win 或 .venv 的机器直接无黑框启动
if exist ".venv_win\Scripts\pythonw.exe" (
  start "" ".venv_win\Scripts\pythonw.exe" -s "%~dp0scripts\launch_platform.py"
  exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" (
  start "" ".venv\Scripts\pythonw.exe" "%~dp0scripts\launch_platform.py"
  exit /b 0
)

rem 3) 轻量通用包或 Windows ARM64 笔记本：首次自动调用内置 uv 部署环境，完成后立即启动
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap_win.ps1"
if errorlevel 1 (
  echo.
  echo [错误] 首次环境配置未完成，请检查网络连接或确认压缩包已完整解压到普通文件夹。
  pause
  exit /b 1
)
if exist ".venv_win\Scripts\pythonw.exe" (
  start "" ".venv_win\Scripts\pythonw.exe" -s "%~dp0scripts\launch_platform.py"
  exit /b 0
)
pause
exit /b 1
