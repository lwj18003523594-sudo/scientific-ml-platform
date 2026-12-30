# -*- coding: utf-8 -*-
"""备份与恢复（规范第 8.4 节）：``mlp restore --to <空目录>`` 与恢复后自动校验
（账本完整性、文件哈希、模型包签名；可选随机抽取一次回放）。密钥随备份一起保存，否则恢复后旧包无法校验。"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import shutil
import sqlite3
import stat
from datetime import datetime
from pathlib import Path

from .pipeline import Workspace

USER_DIRS = ("ledger", "data/datasets", "runs", "keys", "inbox", "weights", "models", "outputs")


def _copy_safe(src: str | os.PathLike, dst: str | os.PathLike, *, follow_symlinks: bool = True):
    """复制文件前若目标已存在且带 Windows 只读锁，先解除写保护再覆盖。"""
    dst_p = Path(dst)
    if dst_p.exists():
        try:
            os.chmod(dst_p, stat.S_IREAD | stat.S_IWRITE)
        except OSError:
            pass
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def backup(dest: str | Path, workspace=None) -> dict:
    ws = Workspace(workspace)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    led = ws.ledger()
    try:
        led.conn.execute("PRAGMA wal_checkpoint(FULL)")
        copied = []
        for d in USER_DIRS:
            src = ws.root / d
            if src.exists():
                if d == "ledger":
                    (dest / d).mkdir(parents=True, exist_ok=True)
                    snap = dest / d / "ledger.sqlite"
                    if snap.exists():
                        try:
                            os.chmod(snap, stat.S_IREAD | stat.S_IWRITE)
                        except OSError:
                            pass
                    with contextlib.closing(sqlite3.connect(str(snap))) as b:
                        led.conn.backup(b)
                else:
                    shutil.copytree(src, dest / d, dirs_exist_ok=True, copy_function=_copy_safe)
                copied.append(d)
    finally:
        led.close()
    (dest / "BACKUP.json").write_text(json.dumps({"created": datetime.now().isoformat(timespec="seconds"),
                                                  "from": str(ws.root), "dirs": copied}, ensure_ascii=False),
                                      encoding="utf-8")
    return {"ok": True, "dest": str(dest), "dirs": copied}


def verify_workspace(root: Path, do_replay: bool = False) -> dict:
    from .ledger import Ledger
    from .packages import PackageError, verify
    led = Ledger(root / "ledger" / "ledger.sqlite")
    try:
        rep = {"ledger_integrity": led.integrity_ok(), "packages": [], "bad_hash": [], "bad_signature": []}
        for p in led.q("SELECT * FROM packages"):
            path = Path(p["path"])
            if not path.is_absolute() or not path.exists():
                # 路径改写到新根目录（runs/<run>/packages/<x>.mlpkg）
                parts = path.parts
                if "runs" in parts:
                    path = root.joinpath(*parts[parts.index("runs"):])
            ok_hash = path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == p["sha256"]
            try:
                verify(path, workspace=root)
                ok_sig = True
            except (PackageError, FileNotFoundError):
                ok_sig = False
            rep["packages"].append({"id": p["id"], "hash_ok": ok_hash, "signature_ok": ok_sig})
            if not ok_hash:
                rep["bad_hash"].append(p["id"])
            if not ok_sig:
                rep["bad_signature"].append(p["id"])
        for ds in led.q("SELECT id FROM datasets"):
            if not (root / "data" / "datasets" / ds["id"] / "meta.json").exists():
                rep.setdefault("missing_datasets", []).append(ds["id"])
        runs = [r["id"] for r in led.q("SELECT id FROM runs WHERE parent_run_id IS NULL")] if do_replay else []
    finally:
        led.close()
    if do_replay and runs:
        from .replay import replay
        rid = random.Random(0).choice(runs)
        rep["replay"] = replay(rid, workspace=str(root))
    rep["ok"] = rep["ledger_integrity"] and not rep["bad_hash"] and not rep["bad_signature"] and \
        not rep.get("missing_datasets") and (not do_replay or rep.get("replay", {}).get("identical", True))
    return rep


def restore(to: Path, source: Path | None = None, workspace=None, do_replay: bool = False) -> dict:
    to = Path(to)
    if to.exists() and any(to.iterdir()):
        raise FileExistsError("E-RESTORE-001：恢复目标必须是空目录，以免覆盖现有数据。请换一个空目录。")
    src = Path(source) if source else Workspace(workspace).root
    if not src.is_dir():
        raise FileNotFoundError(f"E-RESTORE-002：备份源不是有效目录：{src}。请传入由 backup 生成的备份目录。")
    copied = [d for d in USER_DIRS if (src / d).exists()]
    if not copied:
        raise FileNotFoundError(f"E-RESTORE-003：备份源目录 {src} 中未发现任何可恢复的工作区数据（ledger/runs/data 等）。")
    to.mkdir(parents=True, exist_ok=True)
    for d in copied:
        shutil.copytree(src / d, to / d, dirs_exist_ok=True, copy_function=_copy_safe)
    rep = verify_workspace(to, do_replay)
    rep["restored_to"] = str(to)
    return rep
