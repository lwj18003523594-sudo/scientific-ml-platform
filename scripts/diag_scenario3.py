# -*- coding: utf-8 -*-
"""场景 3 单独诊断：python 层与 ps1 层分别跑模拟预检 rc=1。"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PS = "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
VENV_PY = sys.executable  # worktree 无 .venv，直接用当前解释器

T = Path(tempfile.mkdtemp(prefix="diag3_"))
(T / "pf1.py").write_text("import sys\nprint('FAKE rc=1')\nsys.exit(1)\n", encoding="utf-8")

print("=== python 层 ===")
r = subprocess.run([str(VENV_PY), "-u", str(ROOT / "scripts" / "launch_platform.py"),
                    "--headless", "--port", "8521",
                    "--preflight-script", str(T / "pf1.py")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace",
                   timeout=120, cwd=str(ROOT))
print(f"rc={r.returncode}")
print("stdout:", r.stdout.strip()[:200])
print("stderr:", r.stderr.strip()[:200])

print()
print("=== ps1 层 ===")
r2 = subprocess.run([PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                     str(ROOT / "scripts" / "launch_platform.ps1"),
                     "-Headless", "-Port", "8521",
                     "-PreflightScript", str(T / "pf1.py")],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=120)
print(f"rc={r2.returncode}")
print("stdout:", r2.stdout.strip()[:200])
print("stderr:", r2.stderr.strip()[:300])
