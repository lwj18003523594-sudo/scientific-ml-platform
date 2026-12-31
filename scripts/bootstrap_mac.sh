#!/bin/bash
# macOS 首次免预装环境自动部署脚本（支持 Apple Silicon M1/M2/M3/M4 与 Intel Mac）
# 无需预装 Python、无需 Xcode、无需 Homebrew（自动复用内置 uv 与 scikit-learn 内置 libomp.dylib）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT"

# 1. 自动解除 macOS Gatekeeper 下载隔离属性（避免内置 uv 与动态库被拦截）
xattr -cr "$ROOT" 2>/dev/null || true

VENV_DIR="$ROOT/.venv_mac"
PY_EXE="$VENV_DIR/bin/python"

if [ -x "$PY_EXE" ] && [ -f "$VENV_DIR/.mlp_ready" ]; then
  exit 0
fi

echo "============================================================"
echo "  科研机器学习平台 V4.2.1 · macOS 首次自动配置环境"
echo "  （无需预装 Python / Homebrew，仅首次运行需联网约 1-3 分钟）"
echo "============================================================"

ARCH="$(uname -m)"
if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
  UV_BIN="$ROOT/runtime/uv/macos-arm64/uv"
  echo "[1/4] 检测到 Apple Silicon ($ARCH) 架构"
else
  UV_BIN="$ROOT/runtime/uv/macos-x64/uv"
  echo "[1/4] 检测到 Intel ($ARCH) 架构"
fi

if [ -f "$UV_BIN" ]; then
  chmod +x "$UV_BIN" 2>/dev/null || true
elif command -v uv >/dev/null 2>&1; then
  UV_BIN="$(command -v uv)"
else
  echo "[错误] 未找到内置 uv 引擎：$UV_BIN，请确认压缩包已完整解压。"
  exit 1
fi

export UV_PYTHON_INSTALL_DIR="$ROOT/runtime/py_mac"
export PYTHONNOUSERSITE=1
unset PYTHONHOME
unset PYTHONPATH

echo "[2/4] 正在拉取独立隔离的 Python 3.13 运行时并创建 .venv_mac ..."
"$UV_BIN" python install 3.13 --managed-python --install-dir "$UV_PYTHON_INSTALL_DIR"
"$UV_BIN" venv --python 3.13 --clear "$VENV_DIR"

echo "[3/4] 正在通过高速镜像安装核心机器学习依赖与 Apple Vision OCR ..."
TSINGHUA="https://pypi.tuna.tsinghua.edu.cn/simple"
PYPI="https://pypi.org/simple"

CORE_PKGS=(
  "pip==26.2.2"
  "streamlit==1.67.0"
  "pandas==2.3.3"
  "numpy==2.5.5"
  "scipy==1.18.1"
  "scikit-learn==1.9.1"
  "xgboost==3.4.1"
  "lightgbm==4.7.0"
  "catboost==1.2.10"
  "lifelines==0.30.3"
  "sympy==1.14.0"
  "tqdm==4.70.1"
  "interpret-core==0.7.8"
  "shap==0.54.1"
  "joblib==1.6.0"
  "openpyxl==3.1.5"
  "PyYAML==6.0.4"
  "matplotlib==3.11.2"
  "plotly==7.2.0"
  "kaleido==1.5.2"
  "tabulate==0.10.0"
  "pydantic==2.14.4"
  "pyarrow==26.0.1"
  "Pillow==13.0.0"
  "psutil"
  "pytest==9.2.0"
  "dulwich==1.2.22"
  "ocrmac>=1.0.1"
)

"$UV_BIN" pip install --python "$PY_EXE" --default-index "$TSINGHUA" --index "$PYPI" "${CORE_PKGS[@]}"
"$UV_BIN" pip install --python "$PY_EXE" --no-deps --default-index "$TSINGHUA" --index "$PYPI" "ngboost==0.6.1"

echo "[4/4] 正在配置 macOS OpenMP 动态库（免 Homebrew）并执行完整性自检 ..."
"$PY_EXE" -s - <<'PYEOF'
import shutil, subprocess, sys
from pathlib import Path

venv = Path(sys.prefix)
sp_list = list(venv.glob("lib/python*/site-packages"))
if sp_list:
    sp = sp_list[0]
    omp_cands = list(sp.glob("sklearn/.dylibs/libomp*.dylib"))
    if omp_cands:
        omp_src = omp_cands[0]
        targets = [
            venv / "lib" / "libomp.dylib",
            Path(sys.base_prefix) / "lib" / "libomp.dylib",
            sp / "xgboost" / "lib" / "libomp.dylib",
            sp / "lightgbm" / "lib" / "libomp.dylib",
        ]
        for dst in targets:
            if dst.parent.is_dir() and not dst.exists():
                shutil.copy2(omp_src, dst)
                subprocess.run(["codesign", "--force", "--sign", "-", str(dst)],
                               capture_output=True, check=False)
        for dylib in (sp / "xgboost" / "lib" / "libxgboost.dylib", sp / "lightgbm" / "lib" / "lib_lightgbm.dylib"):
            if dylib.is_file():
                subprocess.run(["install_name_tool", "-add_rpath", "@loader_path", str(dylib)],
                               capture_output=True, check=False)
                subprocess.run(["codesign", "--force", "--sign", "-", str(dylib)],
                               capture_output=True, check=False)
        print(f"[ OK ] 已自动部署内置 OpenMP 动态库 ({omp_src.name})")
PYEOF

OMP_DIRS=""
for d in "$VENV_DIR"/lib/python*/site-packages/sklearn/.dylibs "$VENV_DIR/lib" /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib; do
  if [ -f "$d/libomp.dylib" ]; then
    OMP_DIRS="${OMP_DIRS:+$OMP_DIRS:}$d"
  fi
done
if [ -n "$OMP_DIRS" ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$OMP_DIRS${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
  export DYLD_LIBRARY_PATH="$OMP_DIRS${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi

"$PY_EXE" -s "$ROOT/scripts/preflight.py" --strict
touch "$VENV_DIR/.mlp_ready"
echo "============================================================"
echo "  macOS 环境配置与自检全部通过！"
echo "============================================================"
