@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
echo ============================================================
echo  科研机器学习平台 V4.2.0 · 创建 Windows 桌面与开始菜单快捷方式
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\create_shortcuts.ps1"
echo.
echo 如桌面图标未立即刷新，按 F5 刷新桌面即可。
pause
