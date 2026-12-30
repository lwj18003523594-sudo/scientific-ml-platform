# -*- coding: utf-8 -*-
"""V3.1 运行可靠性：工作进程单实例锁、任务原子领取、模型包路径纠正、界面进程内缓存。"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_worker_lock_is_exclusive_and_released(tmp_path):
    from src.worker.worker import acquire_worker_lock, worker_lock_held, _unlock
    assert worker_lock_held(tmp_path) is False
    a = acquire_worker_lock(tmp_path)
    assert a is not None
    assert worker_lock_held(tmp_path) is True
    assert acquire_worker_lock(tmp_path) is None          # 第二个工作进程拿不到锁
    _unlock(a)
    a.close()
    assert worker_lock_held(tmp_path) is False
    b = acquire_worker_lock(tmp_path)                       # 释放后可以再拿
    assert b is not None
    _unlock(b)
    b.close()


def test_second_worker_process_exits_immediately(tmp_path):
    """已有工作进程持锁时，再启动一个会立即退出（V3.0 会出现两个进程抢同一个任务）。"""
    from src.worker.worker import acquire_worker_lock, _unlock
    ws = tmp_path / "ws"
    (ws / "runs").mkdir(parents=True)
    held = acquire_worker_lock(ws)
    try:
        r = subprocess.run([sys.executable, "-m", "src.worker.worker", "--workspace", str(ws)], cwd=ROOT,
                           env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        assert r.returncode == 0
        assert "已有后台工作进程" in r.stdout
    finally:
        _unlock(held)
        held.close()


def test_claim_job_is_atomic(tmp_path):
    from src.core.pipeline import Workspace
    from src.worker.worker import submit
    led = Workspace(str(tmp_path)).ledger()
    j = submit(led, {"data": "x.csv"})
    assert led.claim_job(j, "queued", message="开始") is True
    assert led.claim_job(j, "queued", message="开始") is False      # 已被领取，第二次失败
    assert led.job(j)["status"] == "running"


def test_resolve_package_path_after_folder_move(tmp_path):
    """平台文件夹搬家后，账本里的旧绝对路径自动改到当前工作区（V3.0 预测页会直接报错）。"""
    from src.core.packages import resolve_path
    new = tmp_path / "new_root"
    f = new / "runs" / "run_x" / "packages" / "y.mlpkg"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"zip")
    old = tmp_path / "old_root_deleted" / "runs" / "run_x" / "packages" / "y.mlpkg"
    assert resolve_path(old, new) == f
    assert resolve_path(f, new) == f                                  # 现路径有效时原样返回
    missing = tmp_path / "nowhere" / "z.mlpkg"
    assert resolve_path(missing, new) == missing                      # 找不到时原样返回，由调用方报错


def test_moved_package_still_loads_and_verifies(tmp_path, monkeypatch):
    from src.core.packages import load_package, write_package
    old_ws = tmp_path / "old"
    p = old_ws / "runs" / "run_a" / "packages" / "t.mlpkg"
    p.parent.mkdir(parents=True)
    monkeypatch.delenv("MLP_WORKSPACE", raising=False)
    write_package(p, objects={"m": [1, 2, 3]}, manifest={"kind": "test"}, workspace=old_ws)
    new_ws = tmp_path / "new"
    shutil.copytree(old_ws, new_ws)
    shutil.rmtree(old_ws)
    man, objs = load_package(p, new_ws)                               # 旧路径 → 新工作区，签名照常校验
    assert objs["m"] == [1, 2, 3]


def test_ui_ledger_and_workspace_are_reused(tmp_path, monkeypatch):
    from src.ui.pages import common as K
    monkeypatch.setenv("MLP_WORKSPACE", str(tmp_path / "a"))
    l1, l2 = K.ledger(), K.ledger()
    assert l1 is l2                                                    # 不再每次新开 SQLite 连接
    assert K.workspace() is K.workspace()
    monkeypatch.setenv("MLP_WORKSPACE", str(tmp_path / "b"))
    assert K.ledger() is not l1                                        # 换工作区自动换连接


def test_ui_json_cache_invalidates_on_change(tmp_path, monkeypatch):
    import json
    import time
    from src.ui.pages import common as K
    monkeypatch.setenv("MLP_WORKSPACE", str(tmp_path))
    rd = K.workspace().runs / "run_1"
    rd.mkdir(parents=True)
    (rd / "results.json").write_text(json.dumps({"y": {"grade": {"grade": "B"}}}), encoding="utf-8")
    res, _ = K.read_run("run_1")
    assert res["y"]["grade"]["grade"] == "B"
    time.sleep(0.02)
    (rd / "results.json").write_text(json.dumps({"y": {"grade": {"grade": "A"}}, "z": {}}), encoding="utf-8")
    res, _ = K.read_run("run_1")
    assert res["y"]["grade"]["grade"] == "A"                           # 文件一变缓存就失效
    (rd / "results.json").write_text("{\"y\": ", encoding="utf-8")     # 工作进程写到一半
    assert K.read_run("run_1") == (None, None)                         # 当作暂缺，不让整页报错
    assert K.first_result(None) == {} and K.first_result({}) == {}
