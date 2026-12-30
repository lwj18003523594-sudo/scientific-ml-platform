#!/bin/bash
# macOS 原生桌面应用 (.app) 一键生成器（基于系统自带 osacompile + sips + iconutil）
# 本地编译生成的 .app 不会被 Gatekeeper 隔离弹窗，且在环境就绪后双击无黑框/无终端窗口静默启动。
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
xattr -cr "$ROOT" 2>/dev/null || true

DESKTOP_DIR="$HOME/Desktop"
[ -d "$DESKTOP_DIR" ] || DESKTOP_DIR="$ROOT"
APP_NAME="科研机器学习平台.app"
APP_PATH="$DESKTOP_DIR/$APP_NAME"
LOCAL_APP="$ROOT/$APP_NAME"

# AppleScript 逻辑：已安装 .venv_mac 时后台静默拉起；尚未完成首次安装时自动唤起 Terminal 显示安装进度
ESCAPED_ROOT="${ROOT//\\/\\\\}"
ESCAPED_ROOT="${ESCAPED_ROOT//\"/\\\"}"

APPLESCRIPT_SRC=$(cat <<EOF
set rootDir to "$ESCAPED_ROOT"
set readyFlag to rootDir & "/.venv_mac/.mlp_ready"
set cmdScript to rootDir & "/01_Mac_启动平台.command"
set existCheck to do shell script "if [ -f " & quoted form of readyFlag & " ]; then echo yes; else echo no; fi"
if existCheck is "yes" then
    do shell script "/bin/bash " & quoted form of cmdScript & " --from-app >/dev/null 2>&1 &"
else
    tell application "Terminal"
        activate
        do script "/bin/bash " & quoted form of cmdScript
    end tell
end if
EOF
)

rm -rf "$APP_PATH" "$LOCAL_APP"
osacompile -o "$APP_PATH" -e "$APPLESCRIPT_SRC"

# 将 assets/platform_icon.png 转换为高清 Retina .icns 注入 .app
ICON_PNG="$ROOT/assets/platform_icon.png"
if [ -f "$ICON_PNG" ] && command -v sips >/dev/null 2>&1 && command -v iconutil >/dev/null 2>&1; then
  TMP_ICONDIR="$(mktemp -d)/applet.iconset"
  mkdir -p "$TMP_ICONDIR"
  for sz in 16 32 128 256 512; do
    sips -z $sz $sz "$ICON_PNG" --out "$TMP_ICONDIR/icon_${sz}x${sz}.png" >/dev/null 2>&1 || true
    sz2=$((sz * 2))
    sips -z $sz2 $sz2 "$ICON_PNG" --out "$TMP_ICONDIR/icon_${sz}x${sz}@2x.png" >/dev/null 2>&1 || true
  done
  if iconutil -c icns "$TMP_ICONDIR" -o "$APP_PATH/Contents/Resources/applet.icns" >/dev/null 2>&1; then
    touch "$APP_PATH"
  fi
  rm -rf "$(dirname "$TMP_ICONDIR")"
fi

cp -R "$APP_PATH" "$LOCAL_APP" 2>/dev/null || true

echo "============================================================"
echo "  已在桌面生成原生 macOS 应用：$APP_PATH"
echo "  （项目目录内亦同步生成了一份：$LOCAL_APP）"
echo "  以后可直接双击桌面「科研机器学习平台」图标无窗口启动！"
echo "  注意：如果后续移动了整个项目文件夹，重新运行一次本脚本即可。"
echo "============================================================"
