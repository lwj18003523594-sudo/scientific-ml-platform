# 停止脚本（PowerShell）——精准结束属于本纯 ML 实例的 Streamlit 与 Worker 进程
param(
    [int]$Port = 0,
    [switch]$Headless
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path.TrimEnd("\")
$rootLower = $Root.ToLowerInvariant()
$rootPrefix = $rootLower + "\"

function Test-PathMatchesRoot([string]$Text) {
    if (-not $Text) { return $false }
    $t = $Text.ToLowerInvariant()
    if ($t.Contains($rootPrefix)) { return $true }
    $idx = $t.IndexOf($rootLower)
    if ($idx -lt 0) { return $false }
    $end = $idx + $rootLower.Length
    if ($end -ge $t.Length) { return $true }
    $ch = $t[$end]
    return ($ch -eq '\' -or $ch -eq '/' -or $ch -eq '"' -or $ch -eq "'" -or $ch -eq ' ')
}

function Test-BelongsToInstance([int]$ProcId) {
    $current = $ProcId
    for ($depth = 0; $depth -lt 3; $depth++) {
        $info = Get-CimInstance Win32_Process -Filter "ProcessId=$current" -ErrorAction SilentlyContinue
        if ($null -eq $info) { return $false }
        foreach ($text in @($info.CommandLine, $info.ExecutablePath)) {
            if (Test-PathMatchesRoot $text) { return $true }
        }
        if (-not $info.ParentProcessId) { return $false }
        $current = [int]$info.ParentProcessId
    }
    return $false
}

$stateFile = Join-Path $Root "runs\active_instance.json"
$targetPorts = @()
if ($Port -gt 0) {
    $targetPorts += $Port
} else {
    if (Test-Path $stateFile) {
        try {
            $st = Get-Content $stateFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($st.port) { $targetPorts += [int]$st.port }
        } catch {}
    }
    if ($targetPorts -notcontains 8501) { $targetPorts += 8501 }
}

$pids = @()
foreach ($tp in $targetPorts) {
    $conns = Get-NetTCPConnection -LocalPort $tp -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        $op = [int]$c.OwningProcess
        if ($op -gt 0 -and ($pids -notcontains $op)) { $pids += $op }
    }
}

# 同时定位属于本实例根目录的 Streamlit 与 Worker 进程
$pyProcs = Get-CimInstance Win32_Process -Filter "Name LIKE 'python%'" -ErrorAction SilentlyContinue | Where-Object {
    $_.CommandLine -and ($_.CommandLine -match "src\.worker\.worker|app_v3\.py") -and (
        (Test-PathMatchesRoot $_.CommandLine) -or (Test-PathMatchesRoot $_.ExecutablePath)
    )
}
foreach ($pp in $pyProcs) {
    $op = [int]$pp.ProcessId
    if ($op -gt 0 -and ($pids -notcontains $op)) { $pids += $op }
}

$killed = @()
$skipped = @()
foreach ($procId in $pids) {
    $p = Get-Process -Id $procId -ErrorAction SilentlyContinue
    if ($null -eq $p) { continue }
    if (Test-BelongsToInstance $procId) {
        try {
            Stop-Process -Id $procId -Force -ErrorAction Stop
            $killed += "$($p.ProcessName)($procId)"
        } catch {
            $skipped += "$($p.ProcessName)($procId)[终止失败]"
        }
    }
}

if (Test-Path $stateFile) {
    Remove-Item -LiteralPath $stateFile -Force -ErrorAction SilentlyContinue
}

$msg = if ($killed.Count -gt 0) {
    "已停止科研机器学习平台进程：`n" + ($killed -join "`n")
} else {
    "未发现正在运行的科研机器学习平台进程。"
}
if ($Headless) {
    Write-Output "[STOP] $msg"
} else {
    Add-Type -AssemblyName System.Windows.Forms
    [System.Windows.Forms.MessageBox]::Show($msg, "科研机器学习平台 · 停止") | Out-Null
}
exit 0
