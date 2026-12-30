#!/bin/bash
# macOS 一键停止当前实例的后台 Streamlit 与 Worker 进程
ROOT="$(cd "$(dirname "$0")" && pwd)"
/bin/bash "$ROOT/scripts/stop_platform.sh" "$@"
