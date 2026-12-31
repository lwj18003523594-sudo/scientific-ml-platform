# -*- coding: utf-8 -*-
"""常驻拟合子进程（规范第 8.2 节）：multiprocessing spawn 方式；单模型超时或内存超过
物理内存 75% 时终止子进程、标记该模型、重建子进程。子进程内只允许一层并行（不嵌套进程池）。"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import replace

_CTX = mp.get_context("spawn")


def _child(conn):
    os.environ.setdefault("MPLBACKEND", "Agg")
    # 防止多核 Windows 上 OpenMP/BLAS 线程过度争抢导致中小样本拟合慢 10 倍以上
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(_k, "1")
    import warnings
    warnings.filterwarnings("ignore")
    from src.core.seeds import derive
    from src.core.selection.tournament import evaluate
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                break
            if msg is None:
                break
            cand, td, table, master, purpose, timeout_s, tune_cfg = msg
            try:
                if isinstance(cand.spec, str):
                    # 只按键名传模型；子进程自己从模型库（含扩展插件，规范第 13.7 节）取回 ModelSpec
                    from src import model_zoo as zoo
                    cand = replace(cand, spec=zoo.get(cand.spec))
                res = evaluate(cand, td, table, lambda *a: derive(master, *purpose, *a), timeout_s=timeout_s,
                               tune_cfg=tune_cfg)
                payload = ("ok", res)
            except Exception as e:  # noqa: BLE001
                payload = ("err", f"{type(e).__name__}: {e}")
            try:
                conn.send(payload)
            except (EOFError, BrokenPipeError, OSError):
                break
    except (KeyboardInterrupt, SystemExit):
        pass


def _mem_fraction(pid) -> float | None:
    if not pid:
        return None
    try:
        import psutil  # 可选依赖
        p = psutil.Process(pid)
        return p.memory_info().rss / psutil.virtual_memory().total
    except Exception:  # noqa: BLE001
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if not k32.GlobalMemoryStatusEx(ctypes.byref(ms)) or ms.ullTotalPhys <= 0:
                return None
            get_mem = getattr(k32, "K32GetProcessMemoryInfo", None)
            if get_mem is None:
                return None
            hp = k32.OpenProcess(0x1000, False, int(pid))
            if not hp:
                return None
            try:
                pmc = PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                if get_mem(hp, ctypes.byref(pmc), pmc.cb):
                    return float(pmc.WorkingSetSize) / float(ms.ullTotalPhys)
            finally:
                k32.CloseHandle(hp)
        except Exception:  # noqa: BLE001
            return None
    elif sys.platform == "darwin":
        try:
            import subprocess
            tot_out = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=1.5).strip()
            rss_out = subprocess.check_output(["/bin/ps", "-o", "rss=", "-p", str(int(pid))], text=True, timeout=1.5).strip()
            tot_bytes = float(tot_out)
            rss_bytes = float(rss_out) * 1024.0
            if tot_bytes > 0 and rss_bytes >= 0:
                return rss_bytes / tot_bytes
        except Exception:  # noqa: BLE001
            return None
    return None


class FitProcess:
    """评估器：evaluate(cand, td, table, seed_fn_spec, timeout_s) 在子进程中按需惰性启动并隔离执行。"""

    def __init__(self, mem_limit: float = 0.75):
        self.mem_limit = mem_limit
        self.parent = None
        self.proc = None

    def _ensure_started(self):
        if self.proc is None or not self.proc.is_alive() or self.parent is None:
            self._stop_proc()
            self._start()

    def _start(self):
        self.parent, child = _CTX.Pipe()
        self.proc = _CTX.Process(target=_child, args=(child,), daemon=True)
        self.proc.start()
        try:
            child.close()
        except OSError:
            pass

    def _stop_proc(self):
        if self.parent is not None:
            try:
                self.parent.close()
            except Exception:  # noqa: BLE001
                pass
            self.parent = None
        if self.proc is not None:
            try:
                if self.proc.is_alive():
                    self.proc.terminate()
                    self.proc.join(3)
                if self.proc.is_alive():
                    self.proc.kill()
                    self.proc.join(2)
            except Exception:  # noqa: BLE001
                pass
            self.proc = None

    def restart(self):
        self._stop_proc()
        self._start()

    def close(self):
        if self.parent is not None and self.proc is not None and self.proc.is_alive():
            try:
                self.parent.send(None)
                self.proc.join(3)
            except Exception:  # noqa: BLE001
                pass
        self._stop_proc()

    def __call__(self, cand, td, table, master_seed, purpose, timeout_s, tune_cfg=None):
        from src.core.selection.tournament import EvalResult
        self._ensure_started()
        # 扩展插件的工厂函数来自动态加载的模块，spawn 子进程无法按模块名反序列化：只传键名
        key = getattr(cand.spec, "key", None)
        wire = replace(cand, spec=key) if isinstance(key, str) else cand
        t0 = time.time()
        try:
            self.parent.send((wire, td, table, master_seed, purpose, timeout_s, tune_cfg))
        except (EOFError, BrokenPipeError, OSError) as exc:
            self.restart()
            return EvalResult(cid=cand.cid, key=cand.key, status="timeout",
                              reason=f"拟合子进程管道断开（{type(exc).__name__}），已自动重建子进程，标「超时未评」",
                              tier=cand.tier, family=cand.family, manual=cand.manual,
                              seconds=round(time.time() - t0, 1))
        while True:
            try:
                ready = self.parent.poll(0.2)
            except (EOFError, BrokenPipeError, OSError) as exc:
                self.restart()
                return EvalResult(cid=cand.cid, key=cand.key, status="timeout",
                                  reason=f"拟合子进程状态轮询异常（{type(exc).__name__}），已自动重建子进程，标「超时未评」",
                                  tier=cand.tier, family=cand.family, manual=cand.manual,
                                  seconds=round(time.time() - t0, 1))
            if ready:
                try:
                    kind, payload = self.parent.recv()
                except (EOFError, BrokenPipeError, OSError) as exc:
                    self.restart()
                    return EvalResult(cid=cand.cid, key=cand.key, status="timeout",
                                      reason=f"拟合子进程异常退出导致管道关闭（{type(exc).__name__}），已自动重建子进程，标「超时未评」",
                                      tier=cand.tier, family=cand.family, manual=cand.manual,
                                      seconds=round(time.time() - t0, 1))
                if kind == "ok":
                    return payload
                return EvalResult(cid=cand.cid, key=cand.key, status="failed", reason=payload,
                                  tier=cand.tier, family=cand.family, manual=cand.manual)
            alive = self.proc is not None and self.proc.is_alive()
            mem = _mem_fraction(self.proc.pid) if alive else None
            over_mem = mem is not None and mem > self.mem_limit
            if time.time() - t0 > timeout_s or over_mem or not alive:
                self.restart()
                why = ("内存超过物理内存的 75%" if over_mem else "子进程异常退出" if not alive
                       else f"超过单模型时限 {timeout_s:.0f} 秒")
                return EvalResult(cid=cand.cid, key=cand.key, status="timeout",
                                  reason=f"{why}，子进程已终止，标「超时未评」，不参与排名",
                                  tier=cand.tier, family=cand.family, manual=cand.manual,
                                  seconds=round(time.time() - t0, 1))
