# -*- coding: utf-8 -*-
"""模型库管理：总表、插件目录影子升级（规范第 9.4 节通道 1）、准入自检（第 9.5 节）、脚手架（第 13.7 节）。

``mlp models sync`` 扫描 plugins/models/<id>/：新增或代码哈希变化的插件进入「候选」，自动跑准入自检
（训练 → 保存 → 在新进程加载 → 预测一致；断网后能否加载），并在固定构造数据上与内置模型做同划分影子对比，
生成差异审计单；你确认后才切换为现行版。有语法错误的插件显示「加载失败」，平台正常启动。
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import model_zoo as zoo
from ..core.policy import ROOT

PLUGIN_DIR = ROOT / "plugins" / "models"
STATE = ROOT / "plugins" / "models_state.json"


def catalog() -> list:
    rows = []
    for s in zoo.all_specs():
        ok, why = zoo.status(s.key)
        rows.append({"key": s.key, "label": s.label, "status": "可用" if ok else why, "tier": s.complexity_tier,
                     "experimental": s.experimental, "stores_training_data": s.stores_training_data,
                     "network": s.network, "weights_license": s.weights_license, "since": s.since})
    for name, err in zoo.plugin_errors().items():
        rows.append({"key": name, "label": name, "status": f"加载失败：{err[:80]}", "tier": None,
                     "experimental": None, "stores_training_data": None, "network": None,
                     "weights_license": "", "since": ""})
    return rows


def _code_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*.py")):
        h.update(p.relative_to(d).as_posix().encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def _load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"active": {}, "candidates": {}}


ADMISSION_SCRIPT = r"""
import sys, json, pickle, importlib.util, numpy as np
sys.path.insert(0, sys.argv[1])
spec_path, key, out = sys.argv[2], sys.argv[3], sys.argv[4]
from src import model_zoo as zoo
m = importlib.util.spec_from_file_location("cand_plugin", spec_path)
mod = importlib.util.module_from_spec(m); m.loader.exec_module(mod)
s = zoo.get(key)
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 4)); y = X[:, 0] * 2 - X[:, 1] + rng.normal(0, 0.1, 60)
task = "regression" if s.make_reg else "classification"
if task == "classification": y = (y > 0).astype(int)
est = zoo.call_factory(s, task, 0)[0].fit(X, y)
p1 = np.asarray(est.predict(X[:10]), float)
open(out, "wb").write(pickle.dumps(est))
json.dump({"task": task, "pred": p1.tolist(), "network": s.network, "stores": s.stores_training_data,
           "license": s.weights_license}, open(out + ".json", "w"))
"""

RELOAD_SCRIPT = r"""
import sys, json, pickle, numpy as np, socket
sys.path.insert(0, sys.argv[1])
def _no_net(*a, **k): raise OSError("network disabled for admission test")
socket.socket.connect = _no_net
est = pickle.loads(open(sys.argv[2], "rb").read())
rng = np.random.default_rng(0)
X = rng.normal(size=(60, 4))
print(json.dumps(np.asarray(est.predict(X[:10]), float).tolist()))
"""


def admission_selftest(plugin_file: Path, key: str, workdir: Path) -> dict:
    """准入自检：训练 → 保存 → 新进程（断网）加载 → 预测一致。"""
    workdir.mkdir(parents=True, exist_ok=True)
    out = workdir / f"{key}.pkl"
    a = workdir / "admit.py"
    b = workdir / "reload.py"
    a.write_text(ADMISSION_SCRIPT, encoding="utf-8")
    b.write_text(RELOAD_SCRIPT, encoding="utf-8")
    r1 = subprocess.run([sys.executable, str(a), str(ROOT), str(plugin_file), key, str(out)],
                        capture_output=True, text=True, timeout=600)
    if r1.returncode != 0:
        return {"ok": False, "stage": "train", "error": r1.stderr[-500:]}
    info = json.loads(Path(str(out) + ".json").read_text())
    r2 = subprocess.run([sys.executable, str(b), str(ROOT), str(out)], capture_output=True, text=True, timeout=600)
    if r2.returncode != 0:
        return {"ok": False, "stage": "reload_offline", "error": r2.stderr[-500:]}
    same = np.allclose(json.loads(r2.stdout.strip().splitlines()[-1]), info["pred"], rtol=1e-9, atol=0)
    ok = same and not info["network"]
    return {"ok": bool(ok), "stage": "done", "prediction_identical": bool(same), "network": info["network"],
            "stores_training_data": info["stores"], "weights_license": info["license"]}


def shadow_compare(key: str, plugin_file: Path) -> dict:
    """影子对比：在固定构造数据上与 ridge / rf 同划分比较 RMSE（差异审计单的一部分）。"""
    import pandas as pd
    from ..core.seeds import derive
    from ..core.selection.tournament import Candidate, TaskData, evaluate
    from ..core.split import make_split_table, plan_split
    from ..core.policy import load_policy
    m = importlib.util.spec_from_file_location("cand_plugin_" + key, plugin_file)
    mod = importlib.util.module_from_spec(m)
    m.loader.exec_module(mod)
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 4)), columns=list("abcd"))
    y = (2 * X["a"] - X["b"] + rng.normal(0, 0.3, 60)).to_numpy()
    g = np.array([f"g{i}" for i in range(60)])
    td = TaskData("regression", "y", X, y, g, list("abcd"), [])
    P = load_policy()
    tab = make_split_table(g, plan_split(g, P, seed_fn=lambda *a: derive(0, *a)))
    out = {}
    for k in ("ridge", "rf", key):
        r = evaluate(Candidate(k, zoo.get(k)), td, tab, lambda *a: derive(0, *a))
        out[k] = r.metrics.get("RMSE") if r.status == "ok" else r.reason
    return out


def sync() -> dict:
    """扫描 plugins/models/：新增或代码变化的插件进入候选并生成差异审计单（不自动切换）。"""
    st = _load_state()
    report = {"scanned": [], "candidates": [], "failed": []}
    if not PLUGIN_DIR.exists():
        return report
    for d in sorted(p for p in PLUGIN_DIR.iterdir() if p.is_dir()):
        f = d / "plugin.py"
        if not f.exists():
            continue
        sha = _code_sha(d)
        report["scanned"].append(d.name)
        if st["active"].get(d.name, {}).get("sha") == sha:
            continue
        try:
            compile(f.read_text(encoding="utf-8"), str(f), "exec")
        except SyntaxError as e:
            report["failed"].append({"id": d.name, "error": f"加载失败：语法错误 第 {e.lineno} 行"})
            continue
        audit = {"id": d.name, "sha": sha, "time": datetime.now().isoformat(timespec="seconds")}
        try:
            audit["selftest"] = admission_selftest(f, d.name, ROOT / "runs" / "_admission" / d.name)
            audit["shadow"] = shadow_compare(d.name, f)
        except Exception as e:  # noqa: BLE001
            audit["selftest"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        st["candidates"][d.name] = audit
        report["candidates"].append(audit)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    return report


def activate(plugin_id: str, confirmed: bool) -> dict:
    """研究者确认后切换为现行版；旧代码归档供回放（plugin_archive/）。"""
    if not confirmed:
        raise PermissionError("切换现行插件需要你确认差异审计单")
    st = _load_state()
    cand = st["candidates"].pop(plugin_id)
    if not cand.get("selftest", {}).get("ok"):
        raise ValueError("准入自检未通过，不能切换")
    arch = ROOT / "plugin_archive" / f"{plugin_id}_{cand['sha'][:12]}"
    if not arch.exists():
        import shutil
        shutil.copytree(PLUGIN_DIR / plugin_id, arch)
    st["active"][plugin_id] = cand
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    return cand


SCAFFOLD = '''# -*- coding: utf-8 -*-
"""{id} —— 模型插件脚手架（mlp new-plugin 生成；规范第 9.1、9.5、13.7 节）。

填写工厂函数与准入声明后运行 `python -m scripts.mlp models sync` 生成差异审计单。
"""
from src.model_zoo import ModelSpec, register


def make_reg(seed=42, *, monotone=None, params=None):
    from sklearn.linear_model import Ridge
    return Ridge(**(params or {{}}))


register(ModelSpec(
    "{id}", "{id}（新插件）", "线性", make_reg, None, scale=True, since="V3.x",
    complexity_tier=1, cost_hint=1, min_groups=6,
    weights_license="", requires_login=False, network=False, stores_training_data=False,
    note="请写一句话说明适用场景", reference=""))
'''

TEST_SCAFFOLD = '''# -*- coding: utf-8 -*-
from pathlib import Path
from src.model_zoo.admin import admission_selftest


def test_{id}_admission(tmp_path):
    f = Path(__file__).parent / "plugin.py"
    assert admission_selftest(f, "{id}", tmp_path)["ok"]
'''


def scaffold(kind: str, pid: str) -> Path:
    if kind != "model":
        d = ROOT / "plugins" / f"{kind}s" / pid
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(f"# {pid}\n\n接口说明见 docs/extending/{kind}s.md\n", encoding="utf-8")
        return d
    d = PLUGIN_DIR / pid
    d.mkdir(parents=True, exist_ok=True)
    (d / "plugin.py").write_text(SCAFFOLD.format(id=pid), encoding="utf-8")
    (d / f"test_{pid}.py").write_text(TEST_SCAFFOLD.format(id=pid), encoding="utf-8")
    return d
