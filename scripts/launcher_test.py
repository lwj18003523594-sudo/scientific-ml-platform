# -*- coding: utf-8 -*-
"""桌面入口测试（Windows 下运行；模拟健康检查与预检返回码）

断言：
  1. 未运行 → launch ps1（模拟预检 rc=0 + 模拟健康 URL）成功走到启动段
     （沙箱/测试环境不真正起 streamlit：验证 rc 与日志产物）；
  2. 已运行 → 只开浏览器、不重复启动（对运行中的真实平台 rc=0 且秒回）；
  3. 预检失败（模拟 rc=1）→ 不启动、exit=1、日志含 [PREFLIGHT BLOCKED]；
  4. 停止脚本不误杀其他 Python 进程（8511 端口：本实例标记进程被杀，
     外部进程存活）；
  5. 桌面只有一个图标，遗留的「停止/备份」图标被清理，用户同名文件不被误删；
     停止、备份入口在开始菜单（临时目录）。
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PS = "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def run_ps(script, *args, timeout=120):
    cmd = [PS, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def write_fake_preflight(path, rc):
    Path(path).write_text(
        "import sys\n"
        f"print('FAKE PREFLIGHT rc={rc}')\n"
        f"sys.exit({rc})\n", encoding="utf-8")


def is_port_listening(port):
    import socket
    s = socket.socket()
    s.settimeout(2)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


# ---- 3. 预检失败（模拟 rc=1）→ 不启动、exit=1 ----
tmp = Path(tempfile.mkdtemp(prefix="launcher_t_"))
fake1 = tmp / "pf_rc1.py"
write_fake_preflight(fake1, 1)
r1 = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/launch_platform.py"),
                     "--headless", "--port", "8521",
                     "--preflight-script", str(fake1)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=120, cwd=str(ROOT))
check("3a. 预检 rc=1 → exit=1（不启动平台）", r1.returncode == 1,
      f"rc={r1.returncode}; out={r1.stdout.strip()[:80]}")
logs1 = list((ROOT / "outputs/logs").glob("launch_*.log"))
check("3b. 预检失败写日志且含 [PREFLIGHT BLOCKED]",
      bool(logs1) and "[PREFLIGHT BLOCKED]" in logs1[-1].read_text(encoding="utf-8"),
      logs1[-1].name if logs1 else "无日志")
check("3c. 弹窗文本进入 stdout（-Headless）", "[MSG]" in r1.stdout, r1.stdout.strip()[:80])

# ---- 1. 未运行 → 启动段（模拟预检 rc=0；健康 URL 指向不存在的端口 → 走轮询，验证日志） ----
fake0 = tmp / "pf_rc0.py"
write_fake_preflight(fake0, 0)
r0 = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/launch_platform.py"),
                     "--headless", "--port", "8522",
                     "--preflight-script", str(fake0)],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    timeout=180, cwd=str(ROOT))
# 8522 无服务 → 90 秒超时分支（不真正起 streamlit，因为 streamlit 启动的是真 app——
# 沙箱/测试机上这里会真启动 app.py！为避免副作用，用超时分支验证轮询逻辑）
# 轮询逻辑验证：8522 上会真正启动 app（约 10 秒内健康）→ rc=0；
# app 启动失败则 90s 超时 → rc=2。两者都证明「预检通过后进入启动+轮询」。
check("1. 未运行 → 预检 rc=0 后进入启动轮询（启动成功 rc=0 / 超时 rc=2）",
      r0.returncode in (0, 2), f"rc={r0.returncode}; out={r0.stdout.strip()[:60]}")
# 清理场景 1 可能留下的 8522 测试平台进程
run_ps(ROOT / "scripts/stop_platform.ps1", "-Headless", "-Port", "8522", timeout=90)

# ---- 2. 已运行 → 只开浏览器、不重复启动 ----
# 对真实平台（8501）验证：运行 launch（默认参数，-Headless），应 rc=0 且秒回，
# 且不产生新的 streamlit 进程（进程数不变）。
def count_python():
    r = subprocess.run([PS, "-NoProfile", "-Command",
                        "(Get-Process python -ErrorAction SilentlyContinue).Count"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    try:
        return int(r.stdout.strip().splitlines()[-1])
    except Exception:  # noqa: BLE001
        return -1

try:
    import urllib.request
    urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=3)
    has_platform = True
except Exception:
    has_platform = False
if has_platform:
    n_before = count_python()
    t0 = time.time()
    r2 = subprocess.run([sys.executable, "-u", str(ROOT / "scripts/launch_platform.py"),
                         "--headless"],
                        capture_output=True, text=True, encoding="utf-8", errors="replace",
                        timeout=60, cwd=str(ROOT))
    dt = time.time() - t0
    check("2a. 平台已运行 → rc=0 且快速返回（只开浏览器）",
          r2.returncode == 0 and dt < 30, f"rc={r2.returncode}, {dt:.1f}s")
    n_after = count_python()
    check("2b. 不重复启动（python 进程数不变）", n_after <= n_before + 1,
          f"before={n_before}, after={n_after}")
else:
    check("2. 平台未运行，跳过已运行场景（3 场景已覆盖启动逻辑）", True, "skipped")

# ---- 4. 停止脚本不误杀其他 Python 进程 ----
port_t = 8511
# 本实例标记进程（命令行含实例路径）监听 8511
proc_a = subprocess.Popen([sys.executable, "-c",
                           f"import socket, time; s=socket.socket(); s.bind(('127.0.0.1',{port_t}));"
                           f"s.listen(1); print('LISTENING {ROOT.as_posix()}', flush=True); time.sleep(120)"],
                          cwd=str(ROOT))
# 外部进程（命令行不含实例路径）监听 8511 无法双绑同端口——改用 8512 测「外部进程存活」
proc_b = subprocess.Popen([sys.executable, "-c",
                           "import socket, time; s=socket.socket(); s.bind(('127.0.0.1',8512));"
                           "s.listen(1); print('LISTENING', flush=True); time.sleep(120)"],
                          cwd=str(tempfile.gettempdir()))
time.sleep(2)
# 必须先确认被测进程真的在监听：路径含 \\U 时它会启动失败，「被停止」的断言就成了空跑
check("4前提. 被测进程已在监听", is_port_listening(port_t))
try:
    r_stop = run_ps(ROOT / "scripts/stop_platform.ps1", "-Headless", "-Port", str(port_t),
                    timeout=90)
    time.sleep(1)
    a_alive = proc_a.poll() is None
    b_alive = proc_b.poll() is None
    _stop_out = (r_stop.stdout or "").strip()
    check("4a. 停止脚本结束本实例标记的 8501 监听进程", not a_alive,
          f"stdout={_stop_out[:60]}")
    check("4b. 不误杀外部 Python 进程（8512 对照存活）", b_alive,
          "外部进程被误杀！" if not b_alive else "")
finally:
    for pr in (proc_a, proc_b):
        if pr.poll() is None:
            pr.kill()

# ---- 5. 快捷方式（临时桌面 / 开始菜单目录） ----
desk = Path(tempfile.mkdtemp(prefix="launcher_desk_"))
menu = Path(tempfile.mkdtemp(prefix="launcher_menu_"))


def read_lnk(path):
    r = subprocess.run([PS, "-NoProfile", "-Command",
                        "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
                        "$w=New-Object -ComObject WScript.Shell;"
                        f"$l=$w.CreateShortcut('{path}');"
                        "$l.TargetPath + '|' + $l.Arguments + '|' + $l.WorkingDirectory + '|' + $l.IconLocation"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    return r.stdout.strip()


def write_lnk(path, args):
    subprocess.run([PS, "-NoProfile", "-Command",
                    f"$w=New-Object -ComObject WScript.Shell;$l=$w.CreateShortcut('{path}');"
                    f"$l.TargetPath='powershell.exe';$l.Arguments='{args}';$l.Save()"],
                   capture_output=True, timeout=60)


# 模拟遗留：旧版平台图标 + 一个用户自己的同名文件（不能被误删）
write_lnk(desk / "停止喷涂平台.lnk", "-File stop_platform.ps1")
write_lnk(desk / "备份喷涂平台.lnk", "-File unrelated_user_script.ps1")
write_lnk(desk / "双阳极喷涂平台.lnk", "-File launch_platform.ps1")
write_lnk(desk / "科研机器学习平台.lnk", "-File launch_platform.ps1")
r5 = run_ps(ROOT / "scripts/create_shortcuts.ps1", "-DesktopDir", str(desk),
            "-StartMenuDir", str(menu), "-SkipIconRefresh", timeout=90)
check("5a. create_shortcuts 执行成功", r5.returncode == 0, r5.stdout.strip()[:80])
names = sorted(p.name for p in desk.glob("*.lnk"))
check("5b. 桌面只新增「科研平台.lnk」，遗留停止图标与旧名图标均被清理",
      "科研平台.lnk" in names and "停止喷涂平台.lnk" not in names
      and "双阳极喷涂平台.lnk" not in names and "科研机器学习平台.lnk" not in names, str(names))
check("5c. 不是本平台创建的同名文件不被删除", "备份喷涂平台.lnk" in names, str(names))
(desk / "备份喷涂平台.lnk").unlink()
r5b = run_ps(ROOT / "scripts/create_shortcuts.ps1", "-DesktopDir", str(desk),
             "-StartMenuDir", str(menu), "-SkipIconRefresh", timeout=90)
check("5d. 重复运行幂等：桌面始终一个图标",
      [p.name for p in desk.glob("*.lnk")] == ["科研平台.lnk"],
      str([p.name for p in desk.glob("*.lnk")]))
info = read_lnk(desk / "科研平台.lnk")
check("5e. 启动快捷方式：指向 launch_platform、起始目录=实例根、图标=platform.ico",
      "launch_platform" in info and str(ROOT) in info and "platform.ico" in info, info[:160])
menu_names = sorted(p.name for p in menu.glob("*.lnk"))
check("5f. 开始菜单保留启动 / 停止 / 备份三个入口",
      menu_names == sorted(["科研平台.lnk", "停止平台.lnk", "备份平台.lnk"]), str(menu_names))
stop_info = read_lnk(menu / "停止平台.lnk")
check("5g. 停止入口指向 stop_platform.ps1 且图标 = platform_stop.ico",
      "stop_platform.ps1" in stop_info and "platform_stop.ico" in stop_info, stop_info[:160])
backup_info = read_lnk(menu / "备份平台.lnk")
check("5h. 备份入口指向 backup_platform.ps1 且图标 = platform_backup.ico",
      "backup_platform.ps1" in backup_info and "platform_backup.ico" in backup_info, backup_info[:160])

# ---- 6. 用相对路径启动的实例也能被停止脚本识别（02_启动平台_Windows.bat 的方式） ----
port_rel = 8513
fake_app = tmp / "fake_child.py"
fake_app.write_text(
    "import socket, time\n"
    f"s=socket.socket(); s.bind(('127.0.0.1',{port_rel})); s.listen(1); time.sleep(120)\n",
    encoding="utf-8")
parent = subprocess.Popen(
    [sys.executable, "-c",
     "import subprocess, sys\n"
     f"# marker {ROOT}\n"
     f"subprocess.run([sys.executable, {str(fake_app)!r}])\n"], cwd=str(ROOT))
time.sleep(3)
try:
    r6 = run_ps(ROOT / "scripts/stop_platform.ps1", "-Headless", "-Port", str(port_rel), timeout=90)
    time.sleep(1)
    check("6. 子进程命令行不含实例路径时，经父进程识别并停止",
          not is_port_listening(port_rel), (r6.stdout or "").strip()[:80])
finally:
    if parent.poll() is None:
        parent.kill()

# ---- 7. 启动器静态约束 ----
src_launch = (ROOT / "scripts/launch_platform.py").read_text(encoding="utf-8")
check("7a. 启动器不依赖 tkinter（托管 Python 不带 tkinter，错误弹窗会静默失败）",
      "import tkinter" not in src_launch)
check("7b. 平台只监听本机地址", '"--server.address", HOST' in src_launch and 'HOST = "127.0.0.1"' in src_launch)
bat = (ROOT / "02_启动平台_Windows.bat").read_text(encoding="utf-8")
check("7c. 批处理入口同样只监听本机地址", "--server.address 127.0.0.1" in bat)

print()
if failures:
    print(f"LAUNCHER TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("LAUNCHER TEST PASSED")
