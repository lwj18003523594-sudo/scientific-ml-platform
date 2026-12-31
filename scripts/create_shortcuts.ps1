# 科研机器学习平台（纯 ML 绿色便携版）创建桌面与开始菜单快捷方式（重复运行幂等）
param(
    [string]$DesktopDir = "",
    [string]$StartMenuDir = "",
    [switch]$SkipIconRefresh
)
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Desktop = if ($DesktopDir) { $DesktopDir } else { [Environment]::GetFolderPath("Desktop") }
$ProgramsDir = [Environment]::GetFolderPath("Programs")
$StartDir = if ($StartMenuDir) { $StartMenuDir } else { Join-Path $ProgramsDir "科研机器学习平台" }
$AppName = "科研机器学习平台"
$Wsh = New-Object -ComObject WScript.Shell

function New-PlatformShortcut {
    param([string]$LnkPath, [string]$Target, [string]$Arguments, [string]$Icon, [string]$Desc)
    $lnk = $Wsh.CreateShortcut($LnkPath)
    $lnk.TargetPath = $Target
    $lnk.Arguments = $Arguments
    $lnk.WorkingDirectory = $Root
    $iconFull = Join-Path $Root $Icon
    if (Test-Path $iconFull) { $lnk.IconLocation = "$iconFull,0" }
    $lnk.Description = $Desc
    $lnk.Save()
    Write-Host "已创建/覆盖：$LnkPath"
}

function Get-PsArgs([string]$Script) {
    return "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Root\$Script`""
}

# 优先使用内置便携 pythonw.exe，其次 .venv_win / .venv（无黑框，零系统 Python 依赖）
$PortablePyw = Join-Path $Root "runtime\python\pythonw.exe"
$VenvWinPyw = Join-Path $Root ".venv_win\Scripts\pythonw.exe"
$VenvPyw = Join-Path $Root ".venv\Scripts\pythonw.exe"
if (Test-Path $PortablePyw) {
    $launchTarget = $PortablePyw
    $launchArgs = "-s `"$Root\scripts\launch_platform.py`""
} elseif (Test-Path $VenvWinPyw) {
    $launchTarget = $VenvWinPyw
    $launchArgs = "-s `"$Root\scripts\launch_platform.py`""
} elseif (Test-Path $VenvPyw) {
    $launchTarget = $VenvPyw
    $launchArgs = "`"$Root\scripts\launch_platform.py`""
} else {
    $launchTarget = Join-Path $Root "01_Windows_启动平台.bat"
    $launchArgs = ""
}

# 1) 桌面主图标
New-PlatformShortcut -LnkPath (Join-Path $Desktop "$AppName.lnk") -Target $launchTarget `
    -Arguments $launchArgs -Icon "assets\platform.ico" `
    -Desc "科研机器学习平台 V4.2.1（纯 ML 绿色便携版）"

# 2) 开始菜单：启动 / 停止 / 备份
New-Item -ItemType Directory -Force -Path $StartDir | Out-Null
New-PlatformShortcut -LnkPath (Join-Path $StartDir "$AppName.lnk") -Target $launchTarget `
    -Arguments $launchArgs -Icon "assets\platform.ico" `
    -Desc "科研机器学习平台 V4.2.1（纯 ML 绿色便携版）"
New-PlatformShortcut -LnkPath (Join-Path $StartDir "停止平台.lnk") -Target "powershell.exe" `
    -Arguments (Get-PsArgs "scripts\stop_platform.ps1") -Icon "assets\platform_stop.ico" `
    -Desc "结束科研机器学习平台的后台进程"
New-PlatformShortcut -LnkPath (Join-Path $StartDir "备份数据与模型.lnk") -Target "powershell.exe" `
    -Arguments (Get-PsArgs "scripts\backup_platform.ps1") -Icon "assets\platform_backup.ico" `
    -Desc "备份科研机器学习平台的数据、账本与模型"

if (-not $SkipIconRefresh) {
    try {
        Add-Type -Namespace SciML -Name Shell -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("shell32.dll")]
public static extern void SHChangeNotify(int eventId, int flags, System.IntPtr item1, System.IntPtr item2);
'@
        & "$env:SystemRoot\System32\ie4uinit.exe" -show
        [SciML.Shell]::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
    } catch {
        Write-Host "图标缓存刷新未完成（不影响使用）：$_"
    }
}
Write-Host "完成（桌面：$Desktop；开始菜单：$StartDir）"
