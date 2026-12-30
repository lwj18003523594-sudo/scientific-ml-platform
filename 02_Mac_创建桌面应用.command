#!/bin/bash
# macOS 一键在桌面生成带高清图标的原生「科研机器学习平台.app」
ROOT="$(cd "$(dirname "$0")" && pwd)"
/bin/bash "$ROOT/scripts/create_mac_app.sh"
if [ "$1" != "--headless" ]; then
  read -r -p "按回车关闭窗口..." _
fi
