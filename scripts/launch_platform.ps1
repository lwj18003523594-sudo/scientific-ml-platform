# 启动脚本薄调用层——优先使用内置便携运行时 runtime\python\python.exe
param(
    [switch]$Headless,
    [int]$Port = 0,
    [string]$HealthUrl = "",
    [string]$PreflightScript = ""
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = Split-Path -Parent $PSScriptRoot
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$PyExe = Join-Path $Root "runtime\python\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = Join-Path $Root ".venv\Scripts\python.exe" }
$args2 = @("-s", (Join-Path $Root "scripts\launch_platform.py"))
if ($Port -gt 0) { $args2 += @("--port", "$Port") }
if ($Headless) { $args2 += "--headless" }
if ($HealthUrl) { $args2 += @("--health-url", $HealthUrl) }
if ($PreflightScript) { $args2 += @("--preflight-script", $PreflightScript) }
& $PyExe @args2
exit $LASTEXITCODE
