"""Stop the registered macOS instance only after checking command, cwd, owner and ledger."""
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def registered(root=ROOT):
    state=root/"runs"/"active_instance.json"
    worker=root/"runs"/"worker.pid"
    if state.exists():
        info=json.loads(state.read_text())
        if info.get("root")==str(root) and info.get("os")==sys.platform:
            yield state,info.get("pid"),"web"
    if worker.exists():
        yield worker,int(worker.read_text().strip()),"worker"


def owns(root,pid,kind):
    if type(pid) is not int or pid<=1:
        return False
    res=subprocess.run(["/bin/ps","-ww","-p",str(pid),"-o","uid=,command="],capture_output=True,text=True)
    if res.returncode:
        return False
    uid,cmd=res.stdout.strip().split(None,1)
    python=str(root/".venv_mac/bin/python")
    expected=python+" -s -m "
    if kind=="web":
        match=cmd.startswith(expected+"streamlit run "+str(root/"src/ui/app_v3.py")+" ")
    else:
        match=kind=="worker" and cmd==expected+"src.worker.worker"
    if not match or int(uid)!=os.getuid():
        return False
    check=subprocess.run(["/usr/sbin/lsof","-a","-d","cwd","-p",str(pid),"-Fn"],capture_output=True,text=True)
    return "n"+str(root) in check.stdout.splitlines()


def idle(root=ROOT):
    db=root/"ledger/ledger.sqlite"
    if not db.is_file():
        return
    cx=sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    try:
        if cx.execute("SELECT count(*) FROM jobs WHERE lower(status) IN ('pending','queued','running','cancelling','stopping')").fetchone()[0]:
            raise RuntimeError("仍有任务在排队或执行。请待任务结束后再停止。")
    finally:
        cx.close()


def stop(root=ROOT):
    idle(root)
    stopped=[]
    for path,pid,kind in list(registered(root)):
        unchanged=path.read_bytes()
        if not owns(root,pid,kind):
            continue
        idle(root)
        if owns(root,pid,kind):
            os.kill(pid,signal.SIGTERM)
            for _ in range(100):
                time.sleep(.1)
                if not owns(root,pid,kind):
                    break
            else:
                raise RuntimeError(f"进程 {pid} 未正常退出，未强制终止。")
            stopped.append(pid)
            if path.exists() and path.read_bytes()==unchanged:
                path.unlink(missing_ok=True)
    return stopped


if __name__=="__main__":
    try:
        ids=stop()
        print("已停止本平台进程 "+"、".join(map(str,ids)) if ids else "未找到经验证属于本目录的运行实例。")
    except (RuntimeError,ValueError,OSError,sqlite3.Error) as e:
        print("停止失败，"+str(e))
        sys.exit(1)
