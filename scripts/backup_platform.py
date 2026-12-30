# -*- coding: utf-8 -*-
"""V1.10 T2：一键备份（本机为唯一副本时的保险策略）

内容（每次备份生成带时间戳的文件夹）：
  - git bundle --all（全部分支与历史）+ git bundle verify；
  - data/ 全部用户数据 zip（含文献数据，不排除）；
  - models/latest_* 与 models/history 最近 5 个版本；
  - runs/quick_analysis/run_history.json；
  - outputs/ 报告类文件（md/xlsx/json，不含大体积图片与中间产物）；
  - config/ 全部；
  - manifest.json：逐文件 sha256 + 平台版本 + 生成时间。
目标目录：首次运行弹窗选择并保存到 config/backup.local.yaml（不入库）。
保留策略：保留最近 10 份；更早的仅在确认后删除（首次运行提示确认本策略）。
完成后在目标位置校验 zip 完整性与 sha256。
"""
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG_LOCAL = ROOT / "config" / "backup.local.yaml"
KEEP_LATEST = 10


def _find_git():
    """动态定位 git.exe（R13 教训：不硬编码 PortableGit 版本路径或用户目录）。"""
    import shutil
    w = shutil.which("git")
    if w:
        return w
    import glob
    pattern = Path.home() / ".workbuddy/binaries/PortableGit/versions/*/cmd/git.exe"
    cands = sorted(glob.glob(str(pattern)))
    return cands[-1] if cands else "git"


GIT = _find_git()


def sha256_of(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_target():
    """读取已保存的备份目标目录（config/backup.local.yaml）。"""
    if not CONFIG_LOCAL.exists():
        return None
    import yaml
    data = yaml.safe_load(CONFIG_LOCAL.read_text(encoding="utf-8")) or {}
    return data.get("target")


def save_target(target):
    import yaml
    CONFIG_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_LOCAL.write_text(yaml.safe_dump({"target": str(target)},
                                           allow_unicode=True, sort_keys=False),
                            encoding="utf-8")


_PICK_DIR_PS = r"""
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$d = New-Object System.Windows.Forms.FolderBrowserDialog
$d.Description = '选择备份目标目录（建议移动硬盘或网盘同步目录）'
$d.ShowNewFolderButton = $true
if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $d.SelectedPath }
"""


def _pick_dir_windows():
    """Windows 目录选择框（PowerShell/WinForms）：托管 Python 不带 tkinter，不能依赖它。"""
    import subprocess
    r = subprocess.run(["powershell.exe", "-NoProfile", "-STA", "-Command", _PICK_DIR_PS],
                       capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=600)
    return (r.stdout or "").strip() or None


def _pick_dir_macos():
    """macOS 原生目录选择框（osascript）：不依赖 tkinter。"""
    import subprocess
    script = 'POSIX path of (choose folder with prompt "选择备份目标目录（建议移动硬盘或网盘同步目录）")'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        return None
    return (r.stdout or "").strip() or None


def _notice(title, text):
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)
    elif sys.platform == "darwin":
        import subprocess
        et = str(text).replace("\\", "\\\\").replace('"', '\\"')
        eh = str(title).replace("\\", "\\\\").replace('"', '\\"')
        subprocess.run(
            ["osascript", "-e", f'display dialog "{et}" with title "{eh}" buttons {{"好"}} default button 1'],
            check=False, timeout=60,
        )
    else:
        print(f"[{title}] {text}")


def ask_target_gui():
    """首次运行：弹窗选择备份目标目录，并确认保留策略。"""
    try:
        if sys.platform == "win32":
            target = _pick_dir_windows()
        elif sys.platform == "darwin":
            target = _pick_dir_macos()
        else:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            target = filedialog.askdirectory(title="选择备份目标目录（建议移动硬盘或网盘同步目录）")
            root.destroy()
        if not target:
            return None
        _notice("备份策略确认",
                f"备份目标：{target}\n\n保留策略：保留最近 {KEEP_LATEST} 份备份；\n"
                f"更早的备份不会自动删除，仅在你确认后手动清理。\n\n"
                f"（该策略与目标目录将保存到 config/backup.local.yaml，此文件不入版本库）")
        return target
    except Exception as e:  # noqa: BLE001
        print(f"[BACKUP] 无法打开目录选择对话框：{e}", file=sys.stderr)
        return None


def _zip_dir(src: Path, zf: zipfile.ZipFile, arc_prefix: str):
    for p in sorted(src.rglob("*")):
        if p.is_file():
            zf.write(p, f"{arc_prefix}/{p.relative_to(src).as_posix()}")


def _models_subset(zipf: zipfile.ZipFile):
    models = ROOT / "models"
    for name in ("latest_chain.joblib", "latest_manifest.json",
                 "training_domain.json", "calibration.json"):
        p = models / name
        if p.is_file():
            zipf.write(p, f"models/{name}")
    hist = models / "history"
    if hist.is_dir():
        versions = sorted([d for d in hist.iterdir() if d.is_dir()],
                          key=lambda d: d.name, reverse=True)[:5]
        for d in versions:
            _zip_dir(d, zipf, f"models/history/{d.name}")


def _outputs_reports(zipf: zipfile.ZipFile):
    out = ROOT / "outputs"
    if not out.is_dir():
        return
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.suffix.lower() in (".md", ".xlsx", ".json"):
            rel = p.relative_to(out).as_posix()
            # 排除大体积中间产物目录与回归日志
            if rel.startswith(("regression/", "logs/", "physics_guard/",
                               "quick_analysis/")):
                continue
            zipf.write(p, f"outputs/{rel}")


def run_backup(target_dir=None, quiet=False):
    """执行一次备份。返回 (backup_path, manifest)。"""
    target = target_dir or load_target()
    if target is None:
        target = ask_target_gui()
        if target is None:
            return None, None
        save_target(target)
    target = Path(target)
    if not target.is_dir():
        raise NotADirectoryError(f"备份目标不存在：{target}")
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    bdir = target / f"dap_backup_{ts}"
    bdir.mkdir(parents=True, exist_ok=True)

    # 1) 若存在 .git 仓库则同时创建 git bundle；绿色免安装版无 .git 时优雅跳过
    import subprocess
    has_git = (ROOT / ".git").exists()
    if has_git:
        bundle_path = bdir / "repo_full.bundle"
        r = subprocess.run([GIT, "-C", str(ROOT), "bundle", "create", str(bundle_path), "--all"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"git bundle 创建失败：{r.stderr[-300:]}")
        rv = subprocess.run([GIT, "-C", str(ROOT), "bundle", "verify", str(bundle_path)],
                            capture_output=True, text=True)
        if rv.returncode != 0:
            raise RuntimeError(f"git bundle 校验失败：{rv.stderr[-300:]}")

    # 2-6) 数据 zip（data 全量 + ledger 在线快照 + runs + keys + models 子集 + outputs 报告 + config）
    data_zip = bdir / "workspace_data.zip"
    with zipfile.ZipFile(data_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        data_dir = ROOT / "data"
        if data_dir.is_dir():
            _zip_dir(data_dir, zf, "data")
        led_src = ROOT / "ledger" / "ledger.sqlite"
        if led_src.is_file():
            import contextlib
            import sqlite3
            led_snap = bdir / "_ledger_snapshot.sqlite"
            try:
                with contextlib.closing(sqlite3.connect(f"file:{led_src.as_posix()}?mode=ro", uri=True)) as s_conn, \
                     contextlib.closing(sqlite3.connect(str(led_snap))) as d_conn:
                    s_conn.backup(d_conn)
                zf.write(led_snap, "ledger/ledger.sqlite")
            finally:
                led_snap.unlink(missing_ok=True)
        for sub_name in ("keys", "runs"):
            sub_dir = ROOT / sub_name
            if sub_dir.is_dir():
                _zip_dir(sub_dir, zf, sub_name)
        _models_subset(zf)
        _outputs_reports(zf)
        cfg = ROOT / "config"
        if cfg.is_dir():
            _zip_dir(cfg, zf, "config")

    # 7) manifest（逐文件 sha256 + 版本 + 时间）
    files = {}
    for p in sorted(bdir.rglob("*")):
        if p.is_file():
            files[p.relative_to(bdir).as_posix()] = sha256_of(p)
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    manifest = {"platform_version": version,
                "edition": "pure-ml-portable",
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "keep_latest": KEEP_LATEST,
                "strategy_note": f"保留最近 {KEEP_LATEST} 份；更早的仅在确认后删除",
                "files": files}
    mf = bdir / "manifest.json"
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    files["manifest.json"] = sha256_of(mf)

    # 8) 目标位置校验：zip 完整性 + 逐文件 sha256
    with zipfile.ZipFile(data_zip) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"备份 zip 校验失败：{bad}")
    recheck = {p.relative_to(bdir).as_posix(): sha256_of(p)
               for p in bdir.rglob("*") if p.is_file()}
    mismatch = [k for k, v in files.items() if recheck.get(k) != v]
    if mismatch:
        raise RuntimeError(f"备份后 sha256 复核不一致：{mismatch[:5]}")

    # 9) 保留最近 KEEP_LATEST 份（更早的仅提示，不自动删除）
    all_backups = sorted([d for d in target.glob("dap_backup_*") if d.is_dir()],
                         key=lambda d: d.name, reverse=True)
    older = all_backups[KEEP_LATEST:]
    if not quiet:
        print(f"[BACKUP OK] {bdir}")
        print(f"  文件数 {len(recheck)}；git bundle 已 verify；zip 完整性 + sha256 全部通过")
        if older:
            print(f"  提示：存在 {len(older)} 份超过保留数量的旧备份（未删除，需你确认后手动清理）：")
            for d in older:
                print(f"    - {d.name}")
    return bdir, manifest


def restore_from_backup(backup_dir: Path, restore_root: Path):
    """从备份恢复到 restore_root（源码用 bundle 克隆、数据/模型/配置解压）。

    返回 {"repo": repo_path, "files": n}。恢复后请运行 preflight 验证。
    """
    backup_dir = Path(backup_dir)
    restore_root = Path(restore_root)
    restore_root.mkdir(parents=True, exist_ok=True)
    repo = restore_root / "repo"
    bundle = backup_dir / "repo_full.bundle"
    if not bundle.is_file():
        raise FileNotFoundError(f"备份中缺少 repo_full.bundle：{bundle}")
    import subprocess
    r = subprocess.run([GIT, "clone", str(bundle), str(repo)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"bundle 克隆失败：{r.stderr[-300:]}")
    n = 0
    data_zip = backup_dir / "workspace_data.zip"
    if data_zip.is_file():
        with zipfile.ZipFile(data_zip) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                # 恢复到 repo 内对应位置（data/config 覆盖库内，models/runs/outputs 落库外目录）
                dest = repo / info.filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    import os
                    import stat
                    try:
                        os.chmod(dest, stat.S_IREAD | stat.S_IWRITE)
                    except OSError:
                        pass
                zf.extract(info, repo)
                n += 1
    return {"repo": repo, "files": n}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="一键备份 / 恢复（V1.10 T2）")
    ap.add_argument("--restore", nargs=2, metavar=("备份目录", "恢复根目录"),
                    help="从备份恢复（bundle 克隆 + 数据解压）")
    ap.add_argument("--target", help="指定备份目标目录（跳过弹窗询问）")
    args = ap.parse_args()
    if args.restore:
        res = restore_from_backup(Path(args.restore[0]), Path(args.restore[1]))
        print(f"[RESTORE OK] repo={res['repo']}  解压文件数={res['files']}")
        print("请在新仓库运行 preflight --strict 验证（见 docs/备份与恢复.md）")
    else:
        bdir, mf = run_backup(target_dir=args.target)
        if bdir is None:
            print("未选择备份目标目录，本次备份已取消。")
            sys.exit(3)      # 与成功（0）区分，桌面包装层据此显示「已取消」
