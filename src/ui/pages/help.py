# -*- coding: utf-8 -*-
"""帮助：术语、环境检查、系统诊断包（纯机器学习平台独立版）。"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import datetime

import pandas as pd
import streamlit as st

from .. import components as C
from ..copy import terms
from . import common as K


def render(expert: bool = False):
    C.page_header("帮助", "常用术语说明、运行环境检查与系统诊断工具。", eyebrow="GLOSSARY · ENVIRONMENT · DIAGNOSTICS")
    t1, t2, t3 = st.tabs(["常用词", "环境检查", "系统诊断包"])
    with t1:
        C.glossary_grid(terms())
        C.caption("可信度等级说明：A 档可直接写入论文结论；B 档可使用但需注明适用范围；C 档仅作趋势参考；D 档表示样本量尚不足。"
                  "「模型概率（未校准）」不代表统计置信度；特征影响方向反映模型学到的统计关联，不等同于物理因果。")
    with t2:
        _env()
    with t3:
        with C.sheet("diag_card"):
            C.heading("系统诊断包")
            C.body("若运行或页面出现异常，可导出不含任何实验数据行的系统诊断包用于排查问题。")
            diagnostics()


def _env():
    C.body(f"数据、模型和运行记录都保存在：{K.workspace().root}")
    from src.model_zoo.admin import catalog
    cat = pd.DataFrame(catalog())
    show = cat[[c for c in ("label", "status", "tier") if c in cat.columns]].copy()
    if "tier" in show:
        show["tier"] = show["tier"].map(K.tier_label)
    C.table(show.rename(columns={"label": "模型名称", "status": "可用状态", "tier": "复杂度档位"}))
    C.caption("标记为「未就绪」的表格基础模型（如 TabPFN / TabICLv2 / RealMLP / TabM）属于可选扩展模型，"
              "可在联网环境下运行项目目录的「04_Windows_可选安装扩展大模型.bat」（macOS 为「04_Mac_可选安装扩展大模型.command」）按需安装；即使不安装，内置全部核心模型均可离线正常运行。")
    C.caption("显卡与深度学习后端状态：" + _gpu_status_text())


@st.cache_resource(show_spinner=False)
def _gpu_status_text() -> str:
    """每个进程只检测一次真实物理显卡型号与 PyTorch CUDA 架构算子可执行性。"""
    try:
        from src.core.gpu_guard import gpu_environment_report
        return str(gpu_environment_report().get("summary_zh") or "未检测到独立显卡，将按处理器（CPU）运行。")
    except Exception:  # noqa: BLE001
        return "显卡探测暂不可用，将按处理器（CPU）安全运行。"


def diagnostics(key: str = "diag"):
    state_key = f"_diag_bytes_{key}"
    if C.secondary("生成诊断包（不含数据行）", key, icon=":material/medical_services:"):
        buf = io.BytesIO()
        ws = K.workspace().root
        try:
            ver = (K.ROOT / "VERSION").read_text(encoding="utf-8").strip()
        except OSError:
            ver = "4.2.0"
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("system.json", json.dumps({
                "app": "科研机器学习平台",
                "edition": "pure-ml-portable",
                "version": ver,
                "time": datetime.now().isoformat(),
                "python": sys.version,
                "root": str(ws),
            }, ensure_ascii=False, indent=1))
            try:
                from src.core.gpu_guard import gpu_environment_report
                z.writestr("gpu_environment.json", json.dumps(gpu_environment_report(), ensure_ascii=False, default=str, indent=1))
            except Exception as exc:  # noqa: BLE001
                z.writestr("gpu_environment.json", json.dumps({"error": str(exc)}, ensure_ascii=False))
            logs = ws / "outputs" / "logs"
            for p in sorted(logs.glob("launch_*.log"))[-5:] if logs.exists() else []:
                z.write(p, f"logs/{p.name}")
            for name in ("ui_errors.log", "ui_perf.log"):
                if (logs / name).exists():
                    z.write(logs / name, f"logs/{name}")
            if (ws / "runs" / "worker_errors.log").exists():
                z.write(ws / "runs" / "worker_errors.log", "logs/worker_errors.log")
            for rd in sorted(K.workspace().runs.glob("run_*"))[-5:]:
                if (rd / "run_manifest.json").exists():
                    z.write(rd / "run_manifest.json", f"runs/{rd.name}/run_manifest.json")
            z.writestr("jobs.json", json.dumps(K.ledger().jobs(), ensure_ascii=False, default=str))
        st.session_state[state_key] = buf.getvalue()
    if st.session_state.get(state_key):
        st.download_button("下载诊断包", st.session_state[state_key], file_name="诊断包.zip", key=f"{key}_dl",
                           icon=":material/download:")
        C.caption("诊断包只含系统状态、运行日志和任务清单，不含任何实验数据行。")
