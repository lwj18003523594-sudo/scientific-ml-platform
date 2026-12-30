# Windows 首次自动环境引导脚本（仅在轻量版无 runtime\python 或 Windows ARM64 设备上自动触发）
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

$VenvDir = Join-Path $Root ".venv_win"
$PyExe = Join-Path $VenvDir "Scripts\python.exe"
$ReadyFlag = Join-Path $VenvDir ".mlp_ready"
if ((Test-Path $PyExe) -and (Test-Path $ReadyFlag)) {
    exit 0
}

Write-Host "============================================================"
Write-Host "  科研机器学习平台 V4.2.0 · Windows 首次自动配置环境"
Write-Host "  （内置免安装 uv 引擎，无需预装 Python，约 1-3 分钟）"
Write-Host "============================================================"

$arch = $env:PROCESSOR_ARCHITECTURE
if ($arch -eq "ARM64" -and (Test-Path "$Root\runtime\uv\win-arm64\uv.exe")) {
    $UvBin = "$Root\runtime\uv\win-arm64\uv.exe"
} elseif (Test-Path "$Root\runtime\uv\win-x64\uv.exe") {
    $UvBin = "$Root\runtime\uv\win-x64\uv.exe"
} else {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { $UvBin = $cmd.Source } else { throw "未找到内置 uv.exe，请检查压缩包是否完整解压。" }
}

$env:UV_PYTHON_INSTALL_DIR = Join-Path $Root "runtime\py_win"
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONHOME = ""
$env:PYTHONPATH = ""

Write-Host "[1/3] 正在准备独立隔离的 Python 3.13 运行时与 .venv_win ..."
& $UvBin python install 3.13 --managed-python --install-dir $env:UV_PYTHON_INSTALL_DIR
if ($LASTEXITCODE -ne 0) { throw "Python 3.13 自动下载失败，请检查网络连接。" }
& $UvBin venv --python 3.13 --clear $VenvDir
if ($LASTEXITCODE -ne 0) { throw "创建 .venv_win 失败。" }

Write-Host "[2/3] 正在通过高速镜像安装核心机器学习依赖 ..."
$pkgs = @(
    "pip==26.2.2", "streamlit==1.67.0", "pandas==2.3.3", "numpy==2.5.5", "scipy==1.18.1",
    "scikit-learn==1.9.1", "xgboost==3.4.1", "lightgbm==4.7.0", "catboost==1.2.10",
    "lifelines==0.30.3", "sympy==1.14.0", "tqdm==4.70.1", "interpret-core==0.7.8",
    "shap==0.54.1", "joblib==1.6.0", "openpyxl==3.1.5", "PyYAML==6.0.4",
    "matplotlib==3.11.2", "plotly==7.2.0", "kaleido==1.5.2", "tabulate==0.10.0",
    "pydantic==2.14.4", "pyarrow==26.0.1", "Pillow==13.0.0", "psutil",
    "pytest==9.2.0", "dulwich==1.2.22"
)
& $UvBin pip install --python $PyExe --default-index https://pypi.tuna.tsinghua.edu.cn/simple --index https://pypi.org/simple @pkgs
if ($LASTEXITCODE -ne 0) { throw "核心依赖安装失败，请检查网络后重试。" }
& $UvBin pip install --python $PyExe --no-deps --default-index https://pypi.tuna.tsinghua.edu.cn/simple --index https://pypi.org/simple "ngboost==0.6.1"
if ($LASTEXITCODE -ne 0) { throw "NGBoost 安装失败。" }

Write-Host "[3/3] 正在运行完整性预检 ..."
& $PyExe -s "$Root\scripts\preflight.py" --strict
if ($LASTEXITCODE -ne 0) { throw "安装后预检未通过。" }
New-Item -ItemType File -Force -Path $ReadyFlag | Out-Null
Write-Host "Windows 环境配置完成！"
