#!/bin/bash
# macOS 精准停止脚本——仅终止属于当前目录实例的 Streamlit 与后台 Worker 进程
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HEADLESS=0
if [ "$1" = "--headless" ]; then
  HEADLESS=1
fi

KILLED=()
while IFS= read -r line; do
  [ -z "$line" ] && continue
  pid="$(echo "$line" | awk '{print $1}')"
  cmd="$(echo "$line" | cut -d' ' -f2-)"
  case "$cmd" in
    *"$ROOT"*"app_v3.py"*|*"$ROOT"*"src.worker.worker"*|*".venv_mac/bin/python"*"src.worker.worker"*)
      if kill -TERM "$pid" 2>/dev/null; then
        KILLED+=("$pid")
      fi
      ;;
  esac
done < <(ps -axo pid=,command= 2>/dev/null)

# 同时检查 active_instance.json 登记的 PID
STATE_FILE="$ROOT/runs/active_instance.json"
if [ -f "$STATE_FILE" ]; then
  ST_PID="$(grep -Eo '"pid"[[:space:]]*:[[:space:]]*[0-9]+' "$STATE_FILE" | grep -Eo '[0-9]+' | head -n 1)"
  if [ -n "$ST_PID" ] && kill -0 "$ST_PID" 2>/dev/null; then
    if kill -TERM "$ST_PID" 2>/dev/null; then
      KILLED+=("$ST_PID")
    fi
  fi
  rm -f "$STATE_FILE"
fi

if [ ${#KILLED[@]} -gt 0 ]; then
  sleep 1
  for p in "${KILLED[@]}"; do
    kill -KILL "$p" 2>/dev/null || true
  done
  MSG="已停止科研机器学习平台后台进程（PID: ${KILLED[*]}）。"
else
  MSG="未发现正在运行的科研机器学习平台进程。"
fi

echo "[STOP] $MSG"
if [ "$HEADLESS" -eq 0 ] && command -v osascript >/dev/null 2>&1; then
  osascript -e "display dialog \"$MSG\" with title \"科研机器学习平台 · 停止\" buttons {\"好\"} default button 1" >/dev/null 2>&1 || true
fi
exit 0
