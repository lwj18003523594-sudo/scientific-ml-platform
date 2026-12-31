#!/bin/bash
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="$ROOT/.venv_mac/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3 || echo /usr/bin/python3)"
fi
status=0
message=$("$PY_BIN" -IsB "$ROOT/scripts/stop_local.py") || status=$?
printf '%s\n' "$message"
if [ "${1:-}" != "--headless" ] && command -v osascript >/dev/null 2>&1; then
  osascript - "$message" <<'APPLESCRIPT' || true
on run argv
    display dialog (item 1 of argv) with title "科研机器学习平台 · 停止" buttons {"好"} default button 1
end run
APPLESCRIPT
fi
exit "$status"
