#!/bin/bash
# macOS 可选扩展大模型安装工具（TabPFN v2 / TabICLv2 / RealMLP / TabM + PyTorch）
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
xattr -cr "$ROOT" 2>/dev/null || true

if [ ! -x "$ROOT/.venv_mac/bin/python" ] || [ ! -f "$ROOT/.venv_mac/.mlp_ready" ]; then
  echo "检测到尚未完成 macOS 基础环境初始化，正在先自动配置核心环境 ..."
  /bin/bash "$ROOT/scripts/bootstrap_mac.sh"
fi

echo "============================================================"
echo "  科研机器学习平台 V4.2.1 · macOS 可选扩展大模型安装工具"
echo "  （TabPFN v2 / TabICLv2 / RealMLP / TabM + PyTorch）"
echo "============================================================"
echo "说明：核心 15 种机器学习模型、SHAP 与 3D 颗粒演化已内置可用；"
echo "      运行本工具需联网（约 1-2 GB），安装过程自动保护现有核心版本。"
read -r -p "按回车开始安装（或按 Ctrl+C 取消）..." _

export PYTHONNOUSERSITE=1
unset PYTHONHOME
unset PYTHONPATH
"$ROOT/.venv_mac/bin/python" -s "$ROOT/scripts/install_models.py"
echo ""
echo "如需立即生效，请先运行 03_Mac_停止平台.command 再重新启动平台。"
read -r -p "按回车关闭窗口..." _
