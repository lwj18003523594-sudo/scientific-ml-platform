# -*- coding: utf-8 -*-
"""K3 / K5 / A19：内核不导入 streamlit；内核中无 joblib.load / pickle.load / pd.read_pickle；
不用 eval / exec 解析配置；不在运行期替换模块函数。"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "src" / "core"


def _core_sources():
    return [p for p in CORE.rglob("*.py")]


def test_a19_core_import_has_no_streamlit():
    code = ("import sys, pkgutil, importlib, src.core as c\n"
            "for m in pkgutil.walk_packages(c.__path__, 'src.core.'): importlib.import_module(m.name)\n"
            "print('streamlit' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def test_k3_static_no_streamlit_import():
    bad = [p.name for p in _core_sources() if re.search(r"^\s*(import|from)\s+streamlit", p.read_text(encoding="utf-8"), re.M)]
    assert not bad, bad


def test_k5_static_no_unpickling():
    pat = re.compile(r"(joblib\.load\s*\(|pickle\.loads?\s*\(|read_pickle\s*\(|allow_pickle\s*=\s*True)")
    bad = [p.name for p in _core_sources() if pat.search(p.read_text(encoding="utf-8"))]
    assert not bad, bad


def test_no_eval_exec_in_core():
    pat = re.compile(r"(?<![\w.])(eval|exec)\s*\(")
    bad = [p.name for p in _core_sources() if pat.search(p.read_text(encoding="utf-8"))]
    assert not bad, bad


def test_d3_no_runtime_patching_in_core():
    pat = re.compile(r"(setattr\(\s*(mc|model_chain)|mc\._\w+\s*=|model_chain\._\w+\s*=|inject_learners|inject_monotone)")
    bad = [p.name for p in _core_sources() if pat.search(p.read_text(encoding="utf-8"))]
    assert not bad, bad
