# -*- coding: utf-8 -*-
"""回放（规范第 8.4 节）：用原数据集、原政策与配置归档、原种子重跑并比对折外预测。

确定性模型（scikit-learn、XGBoost CPU）逐位一致（相对差 < 1e-9）；torch 类相对差 ≤ 1e-3。
超差写入红色事件；环境锁不同则标「环境已变」。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .pipeline import RunConfig, Workspace, env_lock_sha, run


def _compare(a: Path, b: Path, rtol: float):
    x, y = pd.read_csv(a), pd.read_csv(b)
    if len(x) != len(y):
        return float("inf")
    cols = [c for c in x.columns if c == "oof" or c.startswith("p_")]
    if not cols:
        return float("inf")
    worst = 0.0
    for c in cols:
        if c not in y.columns:
            return float("inf")
        u, v = x[c].to_numpy(float), y[c].to_numpy(float)
        if np.any(np.isnan(u) != np.isnan(v)):
            return float("inf")
        both_nan = np.isnan(u) & np.isnan(v)
        scale = np.maximum(np.maximum(np.abs(u), np.abs(v)), 1e-12)
        d = np.abs(u - v) / scale
        d[both_nan | (u == v)] = 0.0
        worst = max(worst, float(np.max(d)) if len(d) else 0.0)
    return worst


def replay(run_id: str, workspace=None) -> dict:
    ws = Workspace(workspace)
    led = ws.ledger()
    try:
        row = led.run(run_id)
        if not row:
            raise KeyError(f"账本中没有运行 {run_id}")
        man = json.loads(row["manifest"] or "{}")
        cfgd = dict(man.get("config") or {})
        run_dir = ws.runs / run_id
        policy = json.loads((run_dir / "archive" / "policy.json").read_text(encoding="utf-8"))
        data = ws.datasets.load(row["dataset_id"])
        keep = {k: v for k, v in cfgd.items() if k in RunConfig.__dataclass_fields__ and k not in
                ("data", "run_id", "workspace", "policy_overrides", "parent_run_id", "domain_config_path")}
        keep["dataset_id"] = row["dataset_id"]
        if row.get("project_id") and not keep.get("project"):
            keep["project"] = row["project_id"]
        arch_dom = run_dir / "archive" / "domain.yaml"
        if arch_dom.is_file():
            keep["domain_config_path"] = str(arch_dom)
        keep["master_seed"] = int(row["master_seed"])
        keep["parent_run_id"] = run_id
        keep["workspace"] = workspace
        if keep.get("is_demo") is None:
            ds_rows = led.q("SELECT is_demo FROM datasets WHERE id=?", (row["dataset_id"],))
            if ds_rows:
                keep["is_demo"] = bool(ds_rows[0]["is_demo"])
        cfg = RunConfig(data=data, **keep)
        cfg.policy_overrides = _flatten(policy)
        res = run(cfg)
        env_changed = env_lock_sha() != row["env_lock_sha256"]
        replay_dir = Path(res["run_dir"])
        orig_oofs = [p for p in sorted(run_dir.glob("oof_*.csv")) if not p.name.startswith("oof_reps_")]
        rep_oofs = [p for p in sorted(replay_dir.glob("oof_*.csv")) if not p.name.startswith("oof_reps_")]
        worst = {}
        for p in orig_oofs:
            q = replay_dir / p.name
            worst[p.stem[4:]] = _compare(p, q, 1e-9) if q.exists() else float("inf")
        for q in rep_oofs:
            tname = q.stem[4:]
            if tname not in worst:
                worst[tname] = float("inf")
        torch_tokens = ("tabpfn", "tabicl", "pinn", "tabm", "realmlp")
        torch_like = any(
            any(tok in str(r.get("decision", {})).lower() for tok in torch_tokens)
            for r in res["results"].values()
        )
        tol = 1e-3 if torch_like else 1e-9
        if not orig_oofs and not rep_oofs:
            orig_res = json.loads((run_dir / "results.json").read_text(encoding="utf-8")) if (run_dir / "results.json").is_file() else {}
            orig_blocked = {t: bool((orig_res.get(t) or {}).get("blocked")) for t in res["results"]}
            rep_blocked = {t: bool(r.get("blocked")) for t, r in res["results"].items()}
            identical = bool(rep_blocked) and (orig_blocked == rep_blocked)
        else:
            identical = bool(worst) and all(np.isfinite(v) and v < tol for v in worst.values())
        led.event(run_id, "replay", {"replay_run": res["run_id"], "worst_rel_diff": worst, "tolerance": tol,
                                     "identical": identical, "env_changed": env_changed,
                                     "level": "ok" if identical else "red"})
        return {"run_id": run_id, "replay_run": res["run_id"], "worst_rel_diff": worst, "tolerance": tol,
                "identical": identical, "env_changed": env_changed,
                "label": ("环境已变" if env_changed else "") + ("一致" if identical else "超差")}
    finally:
        led.close()


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out
