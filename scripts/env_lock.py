# -*- coding: utf-8 -*-
"""V1.9 依赖锁定（对应盘点报告 R12）。

requirements.txt 只精确锁了 scikit-learn，其余为 >= 下限：今天在新机器上安装会拿到
pandas 3.x / numpy 2.x 等大版本，与开发验证环境不同。本脚本在「全量回归通过」的机器上
把实际版本写入 requirements-lock.txt（入库），另一台机器用它安装即可得到同一环境：

  python scripts/env_lock.py                 # 写出 requirements-lock.txt
  python scripts/env_lock.py --check         # 只对比当前环境与锁文件（preflight 也会做）
  pip install -r requirements-lock.txt       # 复现环境（平台相关包按 marker 自动跳过）
"""
import argparse
import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-lock.txt"
EXTRA = ["scipy", "threadpoolctl", "pyarrow", "altair", "narwhals", "tornado", "protobuf"]


def top_level():
    names = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        marker = line.split(";", 1)[1].strip() if ";" in line else ""
        name = line.split(";")[0]
        for sep in ("==", ">=", "<=", "~=", ">", "<"):
            name = name.split(sep)[0]
        names.append((name.strip(), marker))
    return names


def current():
    out = {}
    for name, marker in top_level() + [(e, "") for e in EXTRA]:
        try:
            out[name] = (metadata.version(name), marker)
        except metadata.PackageNotFoundError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    cur = current()
    if a.check:
        if not LOCK.exists():
            print("无 requirements-lock.txt")
            return 1
        bad = 0
        for line in LOCK.read_text(encoding="utf-8").splitlines():
            line = line.split("#")[0].split(";")[0].strip()
            if "==" in line:
                n, v = line.split("==")
                have = cur.get(n.strip(), (None,))[0]
                if have != v.strip():
                    bad += 1
                    print(f"[漂移] {n.strip()}: 锁定 {v.strip()} / 当前 {have}")
        print("一致" if not bad else f"{bad} 个包与锁文件不一致")
        return 1 if bad else 0
    lines = [f"# 由 scripts/env_lock.py 于 {datetime.now():%Y-%m-%d %H:%M} 生成",
             f"# 生成环境：Python {platform.python_version()} / {sys.platform} / {platform.machine()}",
             "# 仅在全量回归（scripts/run_all.py --full）通过后生成并提交。"]
    for name, (ver, marker) in sorted(cur.items(), key=lambda kv: kv[0].lower()):
        lines.append(f"{name}=={ver}" + (f"; {marker}" if marker else ""))
    LOCK.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"已写入 {LOCK.name}（{len(cur)} 个包）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
