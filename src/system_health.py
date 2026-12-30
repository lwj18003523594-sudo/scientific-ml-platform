# -*- coding: utf-8 -*-
"""V2.1 平台运行状态与日常维护（稳定性）

- housekeeping()：启动时执行一次——清理超过保留期的日志（outputs/logs），不碰数据 / 模型 / 结果；
- health_report()：版本、磁盘余量、各目录占用、模型库状态、近 7 天页面错误数，供「系统状态」面板与排错；
- disk_ok()：剩余空间检查（训练 / 导出前提示）。
全部函数失败静默（返回可读说明），不影响平台运行。
"""
from __future__ import annotations

import platform
import re
import shutil
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from .config import ROOT

LOG_DIR = ROOT / "outputs" / "logs"
LOG_KEEP_DAYS = 60
DISK_WARN_GB = 2.0


def housekeeping(keep_days: int = LOG_KEEP_DAYS) -> dict:
    """删除 keep_days 天前的日志文件（app_*.log / launch_*.log*）。返回 {removed, kept}。"""
    removed, kept = 0, 0
    try:
        cutoff = time.time() - keep_days * 86400
        for p in LOG_DIR.glob("*.log*"):
            if not re.match(r"^(app_|launch_)", p.name):
                continue
            if p.stat().st_mtime < cutoff:
                p.unlink(missing_ok=True)
                removed += 1
            else:
                kept += 1
    except Exception:  # noqa: BLE001
        pass
    return {"removed": removed, "kept": kept}


def disk_free_gb(path: Path = ROOT) -> float | None:
    try:
        return shutil.disk_usage(path).free / 1024 ** 3
    except Exception:  # noqa: BLE001
        return None


def disk_ok(min_gb: float = DISK_WARN_GB) -> tuple[bool, str]:
    free = disk_free_gb()
    if free is None:
        return True, ""
    if free < min_gb:
        return False, f"平台所在磁盘只剩 {free:.1f} GB，训练和导出可能失败，请先清理空间。"
    return True, f"磁盘剩余 {free:.1f} GB"


def _dir_size_mb(p: Path) -> float:
    try:
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024 ** 2
    except Exception:  # noqa: BLE001
        return 0.0


def recent_page_errors(days: int = 7) -> list[dict]:
    """近 days 天日志中的页面错误（run_page 记录的 page_error 事件）。"""
    out = []
    since = datetime.now() - timedelta(days=days)
    try:
        for p in sorted(LOG_DIR.glob("app_*.log")):
            try:
                day = datetime.strptime(p.stem[4:12], "%Y%m%d")
            except ValueError:
                continue
            if day < since - timedelta(days=1):
                continue
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r"^\[(.+?)\] page_error \| (.+)$", line)
                if m:
                    out.append({"时间": m.group(1), "页面与错误": m.group(2)[:160]})
    except Exception:  # noqa: BLE001
        pass
    return out[-20:]


def health_report() -> dict:
    from . import model_zoo
    versions = {"Python": platform.python_version()}
    for mod, name in (("streamlit", "Streamlit"), ("sklearn", "scikit-learn"), ("xgboost", "XGBoost"),
                      ("pandas", "pandas"), ("numpy", "NumPy"), ("torch", "PyTorch"), ("tabpfn", "TabPFN")):
        try:
            versions[name] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            versions[name] = "未安装"
    try:
        ver = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    except Exception:  # noqa: BLE001
        ver = "?"
    specs = model_zoo.all_specs()
    n_ok = sum(model_zoo.available(s.key) for s in specs)
    return {
        "platform_version": ver,
        "os": f"{platform.system()} {platform.release()}",
        "python_exe": sys.executable,
        "versions": versions,
        "disk_free_gb": disk_free_gb(),
        "sizes_mb": {d: round(_dir_size_mb(ROOT / d), 1) for d in ("data", "models", "outputs", "runs")},
        "models_total": len(specs),
        "models_available": n_ok,
        "plugin_errors": model_zoo.plugin_errors(),
        "page_errors_7d": recent_page_errors(7),
    }


def render_status_panel(st, ui):
    """侧边栏「设置与维护」中的系统状态（两类工作区共用）。"""
    st.markdown(ui.group_title_html("系统状态"), unsafe_allow_html=True)
    if st.button("检查运行状态", key="sys_health_btn", icon=":material/monitor_heart:", width="stretch"):
        st.session_state["sys_health"] = health_report()
    rep = st.session_state.get("sys_health")
    if not rep:
        return
    free = rep["disk_free_gb"]
    lines = [f"平台 {rep['platform_version']} · {rep['os']}",
             "磁盘剩余 " + (f"{free:.1f} GB" if free is not None else "未知")
             + ("（偏低，建议清理）" if free is not None and free < DISK_WARN_GB else ""),
             "占用：" + "，".join(f"{k} {v:.0f} MB" for k, v in rep["sizes_mb"].items()),
             f"模型库：{rep['models_available']}/{rep['models_total']} 个可用",
             "版本：" + "，".join(f"{k} {v}" for k, v in rep["versions"].items())]
    st.caption("  \n".join(lines))
    if rep["plugin_errors"]:
        st.warning("模型插件加载失败：" + "；".join(f"{k}（{v[:60]}）" for k, v in rep["plugin_errors"].items()))
    errs = rep["page_errors_7d"]
    if errs:
        st.warning(f"近 7 天有 {len(errs)} 次页面错误（已隔离，未影响其他页面），最近一次："
                   f"{errs[-1]['时间']} {errs[-1]['页面与错误'][:80]}")
    else:
        st.caption("近 7 天没有页面错误。")
