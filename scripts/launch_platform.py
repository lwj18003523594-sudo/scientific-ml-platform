# -*- coding: utf-8 -*-
"""科研机器学习平台（Windows + macOS 跨平台通用版）统一启动器。

跨平台特性：
  1) 自动按当前操作系统选择独立运行时：
     - Windows: runtime/python -> .venv_win -> .venv -> sys.executable
     - macOS/POSIX: runtime/python_mac -> .venv_mac -> .venv -> sys.executable
     （Windows 与 macOS 环境目录互不覆盖，即使放在同一个移动硬盘/U盘上也能双系统切换使用）
  2) 强制隔离宿主机全局 Python 环境（PYTHONNOUSERSITE=1，清空 PYTHONPATH/PYTHONHOME）；
  3) macOS 自动注入 scikit-learn 内置的 libomp.dylib 搜索路径，无需安装 Homebrew 即可运行 XGBoost / LightGBM；
  4) 单实例防重入锁（Windows 命名互斥量 / macOS fcntl 文件锁）+ 端口占用自动顺延（8501 -> 8506..8535）；
  5) 原生系统提示框（Windows Win32 MessageBox / macOS AppleScript Dialog）与原生浏览器唤起。
"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IS_WIN = os.name == "nt"
IS_MAC = sys.platform == "darwin"


def _resolve_python() -> Path:
    if IS_WIN:
        candidates = (
            ROOT / "runtime" / "python" / "python.exe",
            ROOT / ".venv_win" / "Scripts" / "python.exe",
            ROOT / ".venv" / "Scripts" / "python.exe",
        )
    else:
        candidates = (
            ROOT / "runtime" / "python_mac" / "bin" / "python3",
            ROOT / ".venv_mac" / "bin" / "python",
            ROOT / ".venv" / "bin" / "python",
        )
    for c in candidates:
        if c.exists():
            return c
    return Path(sys.executable)


RUN_PY = _resolve_python()
CREATE_NO_WINDOW = 0x08000000 if IS_WIN else 0
HOST = "127.0.0.1"
ERROR_ALREADY_EXISTS = 183
APP_LABEL = "科研机器学习平台"


def msg(headless, text, title):
    """跨平台原生消息框提示（不依赖 tkinter）。"""
    if headless:
        print(f"[MSG] {title} :: {text}")
        return
    if IS_WIN:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[MSG] {title} :: {text}（弹窗失败：{e}）")
            return
    if IS_MAC:
        try:
            esc_t = str(text).replace("\\", "\\\\").replace('"', '\\"')
            esc_h = str(title).replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                ["osascript", "-e", f'display dialog "{esc_t}" with title "{esc_h}" buttons {{"好"}} default button 1'],
                check=False, timeout=60,
            )
            return
        except Exception as e:  # noqa: BLE001
            print(f"[MSG] {title} :: {text}（弹窗失败：{e}）")
            return
    print(f"[MSG] {title} :: {text}")


def health_ok(url):
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            body = r.read().decode("utf-8", errors="replace")
            return r.status == 200 or "ok" in body
    except Exception:  # noqa: BLE001
        return False


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, port)) != 0


def _instance_state_path() -> Path:
    return ROOT / "runs" / "active_instance.json"


def _read_instance_state() -> dict:
    p = _instance_state_path()
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _write_instance_state(port: int, pid: int | None) -> None:
    p = _instance_state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "root": str(ROOT.resolve()),
        "os": sys.platform,
        "port": int(port),
        "pid": pid,
        "version": _current_version(),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if IS_WIN:
        try:
            import ctypes
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong()
                if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return code.value == STILL_ACTIVE
                return False
            finally:
                k32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _pick_port(preferred: int) -> int:
    if _port_free(preferred):
        return preferred
    for cand in range(8506, 8536):
        if _port_free(cand):
            return cand
    return preferred


def open_browser(port):
    url = f"http://{HOST}:{port}"
    try:
        if IS_WIN:
            subprocess.Popen(["cmd", "/c", "start", "", url],
                             creationflags=CREATE_NO_WINDOW,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif IS_MAC:
            subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 打开浏览器失败：{e}")


def open_loading_page(port):
    page = ROOT / "assets" / "loading.html"
    if not page.exists():
        return False
    try:
        query = "" if port == 8501 else f"?port={port}"
        uri = page.resolve().as_uri() + query
        if IS_MAC:
            # macOS `open` 对本地带查询串的 file:// URL 某些浏览器会丢失参数；端口为 8501 时直接 open 文件路径最稳
            if port == 8501:
                subprocess.Popen(["open", str(page.resolve())], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
            import webbrowser
            return webbrowser.open(uri)
        import webbrowser
        return webbrowser.open(uri)
    except Exception as e:  # noqa: BLE001
        print(f"[WARN] 打开加载页失败：{e}")
        return False


def acquire_single_instance():
    if IS_WIN:
        try:
            import ctypes
            h_root = hashlib.sha1(str(ROOT.resolve()).lower().encode("utf-8")).hexdigest()[:12]
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CreateMutexW.restype = ctypes.c_void_p
            h = k32.CreateMutexW(None, False, f"Local\\SciML_launch_{h_root}")
            return ctypes.get_last_error() != ERROR_ALREADY_EXISTS, h
        except Exception:  # noqa: BLE001
            return True, None
    try:
        import fcntl
        lp = ROOT / "runs" / "launch.lock"
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lp, "a+b")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True, fh
        except OSError:
            fh.close()
            return False, None
    except Exception:  # noqa: BLE001
        return True, None


def _mac_omp_dirs(py_exe: Path) -> list[str]:
    """在 macOS 下收集内置 OpenMP (libomp.dylib) 目录，免除用户手动 brew install libomp。"""
    dirs: list[str] = []
    env_root = py_exe.absolute().parent.parent
    for pat in ("lib/python*/site-packages/sklearn/.dylibs", "lib"):
        for d in env_root.glob(pat):
            if (d / "libomp.dylib").exists():
                dirs.append(str(d))
    for sys_omp in ("/opt/homebrew/opt/libomp/lib", "/usr/local/opt/libomp/lib"):
        if Path(sys_omp, "libomp.dylib").exists():
            dirs.append(sys_omp)
    return list(dict.fromkeys(dirs))


def child_env():
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    py_dir = str(RUN_PY.parent)
    extra_paths = [py_dir]
    if IS_WIN and (RUN_PY.parent / "Scripts").is_dir():
        extra_paths.append(str(RUN_PY.parent / "Scripts"))
    env["PATH"] = os.pathsep.join(extra_paths + ([env["PATH"]] if env.get("PATH") else []))
    if IS_MAC:
        omp_dirs = _mac_omp_dirs(RUN_PY)
        if omp_dirs:
            joined = ":".join(omp_dirs)
            for k in ("DYLD_FALLBACK_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
                env[k] = f"{joined}:{env[k]}" if env.get(k) else joined
    return env


def tail(path, n=8):
    try:
        return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


def _current_version():
    try:
        return (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return "4.2.0"


def _version_marker(port):
    return ROOT / "runs" / f"platform_{port}.version"


def worker_alive():
    try:
        sys.path.insert(0, str(ROOT))
        from src.worker.worker import worker_lock_held
        return worker_lock_held(ROOT)
    except Exception:  # noqa: BLE001
        return False


def start_worker(log):
    if worker_alive():
        return None
    (ROOT / "runs").mkdir(exist_ok=True)
    kw = {"cwd": str(ROOT), "env": child_env()}
    if IS_WIN:
        kw["creationflags"] = CREATE_NO_WINDOW
    else:
        kw["start_new_session"] = True
    with open(str(log) + ".worker", "ab") as out:
        return subprocess.Popen([str(RUN_PY), "-s", "-m", "src.worker.worker"], stdout=out, stderr=out, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--port", type=int, default=0, help="指定端口；默认 0 表示优先 8501 并在被占时自动顺延")
    ap.add_argument("--health-url", default="")
    ap.add_argument("--preflight-script", default="")
    ap.add_argument("--no-worker", action="store_true")
    a = ap.parse_args()

    # 1) 检查本实例是否已在当前机器上运行
    if not a.health_url:
        st_info = _read_instance_state()
        if (st_info.get("version")==_current_version()
                and st_info.get("root") == str(ROOT.resolve())
                and st_info.get("os") == sys.platform
                and _pid_alive(st_info.get("pid"))
                and isinstance(st_info.get("port"), int)):
            exist_port = int(st_info["port"])
            if a.port in (0, exist_port) and health_ok(f"http://{HOST}:{exist_port}/_stcore/health"):
                if not a.no_worker:
                    log_dir = ROOT / "outputs" / "logs"
                    log_dir.mkdir(parents=True, exist_ok=True)
                    start_worker(log_dir / f"launch_{time.strftime('%Y%m%d_%H%M%S')}.log")
                if not a.headless:
                    open_browser(exist_port)
                print(f"[LAUNCH] 本实例已在 http://{HOST}:{exist_port} 运行")
                return 0

    port = a.port if a.port > 0 else _pick_port(8501)
    health_url = a.health_url or f"http://{HOST}:{port}/_stcore/health"

    if a.health_url and health_ok(health_url):
        if not a.headless:
            open_browser(port)
        return 0

    first, _lock_handle = acquire_single_instance()
    if not first:
        print("[LAUNCH] 已有启动流程在进行，本次退出")
        return 0

    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log = log_dir / f"launch_{ts}.log"

    loading_shown = (not a.headless) and open_loading_page(port)

    # 2) 预检
    pf = a.preflight_script or str(ROOT / "scripts" / "preflight.py")
    run_kw = {
        "capture_output": True, "text": True, "encoding": "utf-8", "errors": "replace",
        "timeout": 300, "cwd": str(ROOT), "env": child_env(),
    }
    if IS_WIN:
        run_kw["creationflags"] = CREATE_NO_WINDOW
    try:
        r = subprocess.run([str(RUN_PY), "-s", pf], **run_kw)
    except (subprocess.TimeoutExpired, OSError) as e:
        log.write_text(f"[PREFLIGHT BLOCKED] 预检未能完成：{e}\n", encoding="utf-8")
        msg(a.headless, f"启动预检未能完成：{e}\n\n日志：{log}", f"{APP_LABEL} · 启动预检失败")
        return 1
    rc = r.returncode
    log.write_text((r.stdout or "") + (r.stderr or "")
                   + ("\n[PREFLIGHT BLOCKED] rc=1" if rc == 1 else ""), encoding="utf-8")
    if rc == 1:
        summary = "\n".join(((r.stdout or "") + (r.stderr or "")).splitlines()[-8:])
        msg(a.headless, f"启动预检未通过（阻断性错误），平台未启动。\n\n{summary}\n\n日志：{log}",
            f"{APP_LABEL} · 启动预检失败")
        return 1

    # 3) 启动单实例 Worker + Streamlit
    if not a.no_worker:
        start_worker(log)
    app = ROOT / "src" / "ui" / "app_v3.py"
    streamlit_args = [str(RUN_PY), "-s", "-m", "streamlit", "run", str(app),
                      "--server.headless", "true", "--server.port", str(port),
                      "--server.address", HOST, "--browser.gatherUsageStats", "false",
                      "--server.fileWatcherType", "none", "--server.runOnSave", "false"]
    err_log = Path(str(log) + ".err")
    pop_kw = {"cwd": str(ROOT), "env": child_env()}
    if IS_WIN:
        pop_kw["creationflags"] = CREATE_NO_WINDOW
    else:
        pop_kw["start_new_session"] = True
    with open(log, "ab") as out, open(err_log, "ab") as err:
        proc = subprocess.Popen(streamlit_args, stdout=out, stderr=err, **pop_kw)

    # 4) 每秒轮询健康检查，最多 90 秒
    deadline = time.time() + 90
    while time.time() < deadline:
        time.sleep(1)
        if health_ok(health_url):
            try:
                mp = _version_marker(port)
                mp.parent.mkdir(parents=True, exist_ok=True)
                mp.write_text(_current_version(), encoding="utf-8")
                _write_instance_state(port, proc.pid)
            except OSError:
                pass
            if not loading_shown and not a.headless:
                open_browser(port)
            with open(log, "ab") as f:
                f.write(f"\n[LAUNCH OK] {time.strftime('%H:%M:%S')} port={port}\n".encode("utf-8"))
            print(f"[LAUNCH OK] http://{HOST}:{port}")
            return 0
        if proc.poll() is not None:
            break
    exited = proc.poll() is not None
    with open(log, "ab") as f:
        f.write((f"\n[LAUNCH EXITED] rc={proc.poll()}\n" if exited
                 else "\n[LAUNCH TIMEOUT] 90 seconds without healthy response\n").encode("utf-8"))
    if exited:
        hint = "端口可能被占用，或程序启动时报错。"
        msg(a.headless, f"平台进程已提前退出（{hint}）\n\n{tail(err_log)}\n\n日志：{log}",
            f"{APP_LABEL} · 启动失败")
    else:
        msg(a.headless, f"平台启动超时（90 秒内健康检查未通过）。\n\n日志：{log}",
            f"{APP_LABEL} · 启动超时")
    return 2


if __name__ == "__main__":
    sys.exit(main())
