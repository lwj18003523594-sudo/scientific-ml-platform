#!/bin/bash
# macOS 一键启动入口（支持 Apple Silicon M1/M2/M3/M4 与 Intel Mac）
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# 自动清除 Gatekeeper 隔离标记（避免首次下载解压后内置 uv 被系统拦截）
xattr -cr "$ROOT" 2>/dev/null || true

# 离线加载已经核对过的本机权重
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export TABPFN_DISABLE_AUTO_DOWNLOAD=1 TABPFN_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 TRANSFORMERS_OFFLINE=1
unset MLP_WORKSPACE
# 将字体缓存留在本安装内，避免桌面预检被全局字体索引阻塞。
export MPLCONFIGDIR="$ROOT/outputs/mplcache"
mkdir -p "$MPLCONFIGDIR"
# 若首次运行尚未建立 .venv_mac，自动调用内置 uv 免预装部署
if [ ! -x "$ROOT/.venv_mac/bin/python" ] || [ ! -f "$ROOT/.venv_mac/.mlp_ready" ]; then
  /bin/bash "$ROOT/scripts/bootstrap_mac.sh"
fi

PY_EXE="$ROOT/.venv_mac/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
unset PYTHONHOME
unset PYTHONPATH

OMP_DIRS=""
for d in "$ROOT/.venv_mac"/lib/python*/site-packages/sklearn/.dylibs "$ROOT/.venv_mac/lib" /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib; do
  if [ -f "$d/libomp.dylib" ]; then
    OMP_DIRS="${OMP_DIRS:+$OMP_DIRS:}$d"
  fi
done
if [ -n "$OMP_DIRS" ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$OMP_DIRS${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
  export DYLD_LIBRARY_PATH="$OMP_DIRS${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

echo "正在启动科研机器学习平台（就绪后将自动打开浏览器，可随时关闭本终端窗口）..."
"$PY_EXE" -s "$ROOT/scripts/launch_platform.py"
