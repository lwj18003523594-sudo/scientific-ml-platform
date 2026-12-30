# -*- coding: utf-8 -*-
"""V1.10 T2 备份/恢复测试（SYNTHETIC 流程测试）

断言：
  1. 备份到临时目录 → 目录结构齐全（bundle/zip/manifest）+ git bundle verify；
  2. manifest 逐文件 sha256 与盘上重算一致；
  3. 从备份恢复到另一临时目录 → bundle 克隆出仓库 + 数据解压；
  4. 恢复仓库内关键文件（app.py/VERSION/data demo）与源实例逐字节一致；
  5. 平台版本记录正确。
"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.backup_platform import run_backup, restore_from_backup, sha256_of


def _find_git():
    """动态定位 git.exe（R13 教训：不硬编码 PortableGit 版本路径）。"""
    import shutil
    w = shutil.which("git")
    if w:
        return w
    import glob
    cands = sorted(glob.glob("C:/Users/14045/.workbuddy/binaries/PortableGit/versions/*/cmd/git.exe"))
    return cands[-1] if cands else "git"


GIT = _find_git()

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


target = Path(tempfile.mkdtemp(prefix="bk_target_"))
bdir, mf = run_backup(target_dir=target, quiet=True)
check("1a. 备份执行成功", bdir is not None and bdir.is_dir(), str(bdir))
check("1b. 三件套齐全（bundle + workspace zip + manifest）",
      (bdir / "repo_full.bundle").is_file()
      and (bdir / "workspace_data.zip").is_file()
      and (bdir / "manifest.json").is_file())
r = subprocess.run([GIT, "-C", str(ROOT), "bundle", "verify",
                    str(bdir / "repo_full.bundle")], capture_output=True, text=True)
check("1c. git bundle verify 通过", r.returncode == 0, (r.stdout or r.stderr)[:60])

# 2. manifest sha256 复核
mf = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
mismatch = [k for k, v in mf["files"].items()
            if sha256_of(bdir / k) != v]
check("2. manifest 逐文件 sha256 与盘上一致", not mismatch,
      f"{len(mf['files'])} 个文件；不一致 {len(mismatch)}")
check("2b. manifest 记录平台版本", mf.get("platform_version") is not None,
      mf.get("platform_version"))

# 3. 恢复到另一临时目录
restore_root = Path(tempfile.mkdtemp(prefix="bk_restore_"))
res = restore_from_backup(bdir, restore_root)
repo = res["repo"]
check("3a. bundle 克隆出完整仓库", (repo / ".git").is_dir()
      and (repo / "app.py").is_file())
check("3b. 数据解压（data/demo 存在）",
      (repo / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx").is_file())

# 4. 关键文件逐字节一致
def norm_sha(p):
    # 行尾归一化口径（git 克隆检出 CRLF 与源工作区 LF 的差异不算内容差异）
    return norm_sha_bytes(Path(p).read_bytes())


def norm_sha_bytes(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


# 比对基准 = git HEAD 提交版（bundle 打包的是已提交内容；工作区未提交改动不在备份内）
def git_show(rel):
    r = subprocess.run([GIT, "-C", str(ROOT), "show", f"HEAD:{rel}"],
                       capture_output=True)
    return r.stdout if r.returncode == 0 else None


diffs = []
for rel in ("app.py", "VERSION", "requirements.txt",
            "data/demo/DEMO_双阳极喷涂数据.xlsx", "config/schema_layers.yaml"):
    b_ = repo / rel
    head = git_show(rel)
    if head is None:
        diffs.append(rel + "(HEAD 无此文件)")
        continue
    if not b_.is_file():
        diffs.append(rel + "(恢复缺失)")
        continue
    if norm_sha_bytes(head) != norm_sha(b_):
        diffs.append(rel)
check("4. 恢复仓库关键文件与 git HEAD 提交版一致（行尾归一化）", not diffs, str(diffs))

# 5. 恢复仓库 preflight（git 检出环境齐全 → 严格口径可用）
r5 = subprocess.run([sys.executable, str(repo / "scripts" / "preflight.py")],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=300, cwd=str(repo))
check("5. 恢复仓库 preflight 通过（0 错误）", "0 个错误" in (r5.stdout or "")
      or r5.returncode in (0, 2), (r5.stdout or "")[-100:])

print()
if failures:
    print(f"BACKUP TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("BACKUP TEST PASSED")
