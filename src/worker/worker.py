# -*- coding: utf-8 -*-
"""后台工作进程主循环（纯机器学习平台 · 单实例锁与断点续跑）。

- 任务表 jobs：queued / running / paused / interrupted / done / failed / cancelled；
- 每秒轮询；运行中每 5 秒写心跳；启动时把遗留 running 任务改为 interrupted，
  interrupted 任务自动续跑（同一 run_id，跳过已完成的阶段与模型 → 与不中断运行逐位一致）；
- 控制标志：{"cancel": true} 取消，{"pause": true} 在阶段边界或两个模型之间停靠；
- 模型拟合在常驻子进程（FitProcess）中执行，单模型超时可强制终止。
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HEARTBEAT_S = 5
STALE_S = int(os.environ.get("MLP_STALE_S", "60"))
LOCK_NAME = "worker.lock"


def _lock_path(root) -> Path:
    return Path(root) / "runs" / LOCK_NAME


def _try_lock(fh) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def acquire_worker_lock(root):
    """拿到锁返回打开的文件句柄（进程存活期间保持打开）；已有工作进程时返回 None。"""
    p = _lock_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    fh = open(p, "a+b")
    if fh.tell() == 0:
        fh.write(b"0")
        fh.flush()
    if _try_lock(fh):
        return fh
    fh.close()
    return None


def worker_lock_held(root) -> bool:
    """有没有工作进程正持有锁（界面用来提示「后台工作进程没有运行」；只探测，不占用）。"""
    p = _lock_path(root)
    if not p.exists():
        return False
    try:
        fh = open(p, "a+b")
    except OSError:
        return True
    try:
        if _try_lock(fh):
            _unlock(fh)
            return False
        return True
    finally:
        fh.close()


def submit(ledger, spec: dict, kind: str = "run") -> str:
    """界面 / 命令行提交任务（只写任务表，不创建进程）。run_id 预先分配，续跑时沿用。"""
    job_id = "job_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    spec = dict(spec)
    spec.setdefault("run_id", "run_" + job_id[4:])
    ledger.add_job(job_id, kind, json.dumps(spec, ensure_ascii=False, default=str), run_id=spec["run_id"])
    return job_id


def _parse(ts):
    try:
        return datetime.fromisoformat(ts)
    except Exception:  # noqa: BLE001
        return None


def mark_stale(ledger, stale_s: int = STALE_S):
    now = datetime.now()
    for j in ledger.jobs("running"):
        hb = _parse(j.get("heartbeat") or "")
        if stale_s <= 0 or hb is None or now - hb > timedelta(seconds=stale_s):
            ledger.update_job(j["id"], status="interrupted", message="心跳超时或工作进程重启：将从断点幂等续跑")


def _flags(ledger, job_id):
    j = ledger.job(job_id)
    try:
        return json.loads(j.get("control_flags") or "{}")
    except Exception:  # noqa: BLE001
        return {}


def run_job(ledger, job, workspace=None, fit_process=None):
    from src.core.pipeline import RunCancelled, RunConfig, run
    spec = json.loads(job["spec"])
    job_id = job["id"]
    if not ledger.claim_job(job_id, job.get("status") or "queued",
                            heartbeat=datetime.now().isoformat(timespec="seconds"), message="开始"):
        return
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_S):
            try:
                if hasattr(ledger, "heartbeat_job"):
                    ledger.heartbeat_job(job_id)
                else:
                    ledger.update_job(job_id, heartbeat=datetime.now().isoformat(timespec="seconds"))
            except Exception:  # noqa: BLE001
                pass

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    state = {"p": 0.0}

    def progress(f, msg):
        state["p"] = max(state["p"], f)
        ledger.update_job(job_id, progress=state["p"], message=msg,
                          heartbeat=datetime.now().isoformat(timespec="seconds"))

    def should_stop():
        fl = _flags(ledger, job_id)
        return bool(fl.get("cancel") or fl.get("pause"))

    try:
        if job.get("kind") == "replay":
            from src.core.replay import replay
            rep = replay(spec["replay_of"], workspace=workspace)
            ledger.update_job(job_id, status="done", progress=1.0, message="回放：" + rep["label"])
            return
        if job.get("kind") == "package":
            from src.core.pipeline import Workspace
            from src.paper_v3 import build_result_package
            ws = Workspace(workspace)
            rp = build_result_package(ws.runs / spec["package_of"], preset=spec.get("preset", "nature"),
                                      workspace=workspace, progress=progress, lang=spec.get("lang"))
            ledger.event(spec["package_of"], "result_package", {"zip": rp["zip"], "s8_ok": rp["s8_ok"],
                                                                "n_figures": len(rp["figures"])})
            ledger.update_job(job_id, status="done", progress=1.0,
                              message=f"结果包已生成：{len(rp['figures'])} 张图" + ("" if rp["s8_ok"] else "（S8 样式自检有未通过项）"))
            return
        cfg = RunConfig(**{k: v for k, v in spec.items() if k in RunConfig.__dataclass_fields__})
        cfg.workspace = cfg.workspace or workspace
        res = run(cfg, progress, should_stop, evaluator=fit_process)
        ledger.update_job(job_id, status="done", progress=1.0, message="完成：" + res["run_id"])
    except RunCancelled:
        fl = _flags(ledger, job_id)
        ledger.update_job(job_id, status="cancelled" if fl.get("cancel") else "paused",
                          message="已取消" if fl.get("cancel") else "已暂停（恢复后从断点续跑）")
    except Exception as e:  # noqa: BLE001
        ledger.update_job(job_id, status="failed", message=f"E-RUN-001：{type(e).__name__}: {str(e)[:300]}")
        (Path(workspace or ROOT) / "runs").mkdir(parents=True, exist_ok=True)
        with open(Path(workspace or ROOT) / "runs" / "worker_errors.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.now()}] {job_id}\n{traceback.format_exc()}\n")
    finally:
        stop.set()
        th.join(timeout=2.0)


def next_job(ledger):
    for st in ("interrupted", "queued"):
        js = ledger.jobs(st)
        if js:
            return js[0]
    for j in ledger.jobs("paused"):
        if not _flags(ledger, j["id"]).get("pause"):
            return j
    return None


def main(once: bool = False, workspace=None, stale_s: int = STALE_S, use_subprocess: bool = True):
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_k, "1")
    from src.core.pipeline import Workspace
    ws = Workspace(workspace)
    lock = acquire_worker_lock(ws.root)
    if lock is None:
        print("[worker] 已有后台工作进程在处理这个工作区，本进程退出。", flush=True)
        return 0
    led = ws.ledger()
    mark_stale(led, 0)
    fp = None
    pid_file = ws.root / "runs" / "worker.pid"
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    try:
        if use_subprocess:
            from src.worker.fitproc import FitProcess
            fp = FitProcess()
        while True:
            job = next_job(led)
            if job is None:
                if once:
                    return 0
                time.sleep(1.0)
                continue
            run_job(led, job, str(ws.root) if workspace else None, fp)
            if once and next_job(led) is None:
                return 0
    finally:
        if fp is not None:
            fp.close()
        _unlock(lock)
        lock.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--workspace")
    ap.add_argument("--stale", type=int, default=STALE_S)
    ap.add_argument("--no-subprocess", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a.once, a.workspace, a.stale, not a.no_subprocess))
