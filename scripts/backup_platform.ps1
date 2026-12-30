# 备份快捷方式的薄包装——优先使用内置便携运行时 runtime\python\python.exe
param(
    [switch]$Headless
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$PyExe = Join-Path $Root "runtime\python\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = Join-Path $Root ".venv\Scripts\python.exe" }
$out = & $PyExe -s (Join-Path $Root "scripts\backup_platform.py") 2>&1
$rc = $LASTEXITCODE
$text = ($out | Select-Object -Last 12) -join "`n"
if ($Headless) {
    Write-Output "[BACKUP rc=$rc] $text"
    exit $rc
}
Add-Type -AssemblyName System.Windows.Forms
$title = switch ($rc) {
    0 { "科研机器学习平台 · 备份完成" }
    3 { "科研机器学习平台 · 备份已取消" }
    default { "科研机器学习平台 · 备份失败" }
}
if (-not $text) { $text = "未执行备份。" }
[System.Windows.Forms.MessageBox]::Show($text, $title) | Out-Null
exit $rc
