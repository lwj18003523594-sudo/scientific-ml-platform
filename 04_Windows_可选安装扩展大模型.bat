@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PYEXE="
if not "%PROCESSOR_ARCHITECTURE%"=="ARM64" (
  if exist "runtime\python\python.exe" set "PYEXE=%~dp0runtime\python\python.exe"
)
if not defined PYEXE if exist ".venv_win\Scripts\python.exe" set "PYEXE=%~dp0.venv_win\Scripts\python.exe"
if not defined PYEXE if exist ".venv\Scripts\python.exe" set "PYEXE=%~dp0.venv\Scripts\python.exe"
if not defined PYEXE (
  echo 检测到尚未初始化运行环境，正在先自动配置核心环境 ...
  powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\bootstrap_win.ps1"
  if errorlevel 1 ( pause & exit /b 1 )
  set "PYEXE=%~dp0.venv_win\Scripts\python.exe"
)

echo ============================================================
echo  科研机器学习平台 V4.2.0 · Windows 可选扩展大模型安装工具
echo  （TabPFN v2 / TabICLv2 / RealMLP / TabM + PyTorch）
echo ============================================================
echo.
echo 说明：核心 15 种机器学习模型、SHAP 与 3D 颗粒演化已内置可用；
echo       运行本工具需联网，会自动识别显卡并冻结现有依赖版本。
echo.
pause
"%PYEXE%" -s "%~dp0scripts\install_models.py"
echo.
echo 如需立即生效，请先运行「03_Windows_停止平台.bat」再重新启动平台。
pause
