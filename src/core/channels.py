# -*- coding: utf-8 -*-
"""三通道同步（规范第 9.4 节）。

通道 1（插件目录影子升级）见 src/model_zoo/admin.py。
通道 2：收件箱签名包。工作进程每 10 秒扫描 <工作区>/inbox/，校验签名、特征契约和环境版本。
  - 携带「未拟合估计器」：平台对它跑完整协议，与内置模型同等对待；
  - 携带「已拟合模型」：只能用于预测与优化，标「外部训练，未经本平台交叉验证」，R3–R6 记为「未检验」。
通道 3：实验回填与盲测（扩展 V2.1 L2 validation_tracker）：新批次实测追加后生成新数据集版本，
  ① 冻结的现行模型对新批次盲测；② 在新数据集上用同一协议训练挑战者；③ 对比报告，按第 5.9 节
  「现行模型保持」规则决定是否建议切换，确认后才切换。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .packages import PackageError, load_package, verify
from .pipeline import RunConfig, Workspace, run

EXTERNAL_LABEL = "外部训练，未经本平台交叉验证"


def scan_inbox(workspace=None, data=None, target=None, run_kw=None) -> list:
    ws = Workspace(workspace)
    inbox = ws.root / "inbox"
    inbox.mkdir(exist_ok=True)
    led = ws.ledger()
    out = []
    for p in sorted(inbox.glob("*.mlpkg")):
        rec = {"file": p.name}
        try:
            man = verify(p, ws.root)
        except PackageError as e:
            rec.update(status="rejected", reason=str(e))
            (inbox / "rejected").mkdir(exist_ok=True)
            shutil.move(str(p), inbox / "rejected" / p.name)
            out.append(rec)
            led.event(None, "inbox_rejected", rec)
            continue
        kind = man.get("kind")
        if kind == "unfitted_estimator":
            if data is None:
                rec.update(status="pending", reason="未拟合估计器包：需要指定数据集后跑完整协议")
            else:
                _, objs = load_package(p, ws.root)
                est = objs["estimator"]
                from .. import model_zoo as zoo
                from ..model_zoo import ModelSpec
                key = man.get("plugin_id", "ext_" + p.stem)

                def _factory(seed=42, *, params=None, _e=est):
                    from sklearn.base import clone
                    return clone(_e)
                zoo.register(ModelSpec(key, man.get("label", key), "外部模型", _factory, None,
                                       complexity_tier=int(man.get("complexity_tier", 3)), since="inbox",
                                       network=False, stores_training_data=bool(man.get("stores_training_data"))))
                res = run(RunConfig(data=data, targets=[target], workspace=str(ws.root), manual_models=[key],
                                    **(run_kw or {})))
                rec.update(status="evaluated", run_id=res["run_id"], plugin_id=key)
        elif kind == "fitted_model":
            rec.update(status="prediction_only", label=EXTERNAL_LABEL,
                       gates={g: "未检验" for g in ("R3", "R4", "R5", "R6")})
        else:
            rec.update(status="rejected", reason="未知的包类型")
        (inbox / "accepted").mkdir(exist_ok=True)
        if rec["status"] != "rejected":
            shutil.move(str(p), inbox / "accepted" / p.name)
        led.event(None, "inbox", rec)
        out.append(rec)
    return out


def export_package(path, *, estimator, fitted: bool, features: list, target: str, task="regression",
                   workspace=None, **extra):
    """sdk/mlp_export 的实现：在同一台电脑的外部环境中打包（经 MLP_WORKSPACE 找到密钥）。"""
    from .packages import write_package
    man = {"kind": "fitted_model" if fitted else "unfitted_estimator", "target": target, "task": task,
           "feature_contract": {"features": features, "numeric": features, "categorical": []}, **extra}
    return write_package(path, objects={"estimator": estimator}, manifest=man, workspace=workspace)


def retention_decision(active: dict, challenger: dict, rule: dict | None = None) -> dict:
    """第 5.9 节：现行模型默认保持；全部满足才「推荐替换」，替换仍须研究者确认。"""
    a, c = active, challenger
    targets = set(a.get("rmse") or {})
    def valid(obj, key):
        value = obj.get(key)
        return isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value) and value >= 0
    complete = bool(targets) and targets == set(c.get("rmse") or {}) and all(
        valid(a["rmse"], name) and valid(c["rmse"], name) and valid(c.get("se") or {}, name)
        for name in targets)
    phys = all(valid(d, key) for d in (a, c) for key in ("physics_block_rate", "fp_violations"))
    conds = {
        "同一独立验证集": bool(a.get("holdout_id")) and a.get("holdout_id") == c.get("holdout_id"),
        "全部主目标 RMSE 更优": bool(complete and all(c["rmse"][t] < a["rmse"][t] for t in targets)),
        "优势大于一倍校正标准误": bool(complete and all(a["rmse"][t] - c["rmse"][t] > c["se"][t] for t in targets)),
        "物理拦截率不高于现行": bool(phys and c["physics_block_rate"] <= a["physics_block_rate"] <= 1),
        "第一性原理违反不多于现行": bool(phys and c["fp_violations"] <= a["fp_violations"]),
    }
    return {"recommend_replace": all(conds.values()), "conditions": conds, "requires_confirmation": True,
            "statements": ["小样本下候选差异常在折间波动内", "同时比较多个模型存在选优偏差", "文献数据不是本设备实测"]}


def backfill(base_dataset_id: str, new_rows: pd.DataFrame, active_package: str, target: str, workspace=None,
             run_kw=None) -> dict:
    """通道 3：回填新批次 → 新数据集版本 → 盲测 → 挑战者 → 对比报告。"""
    from .predict import LoadedModel
    ws = Workspace(workspace)
    base = ws.datasets.load(base_dataset_id)
    combined = pd.concat([base, new_rows], ignore_index=True)
    rec = ws.datasets.put(combined, parent_id=base_dataset_id, note=f"回填 {len(new_rows)} 行新批次实测",
                          changes=[{"op": "append", "rows": int(len(new_rows))}])
    with ws.ledger() as led:
        led.add_dataset(rec)
    lm = LoadedModel(active_package, ws.root)
    pr = lm.predict(new_rows)
    tab = pr["table"]
    y = pd.to_numeric(new_rows[target], errors="coerce").to_numpy(float)
    pred = tab["prediction"].to_numpy(float)
    valid = tab["shown"].to_numpy(bool) & np.isfinite(y) & np.isfinite(pred)
    err = y[valid] - pred[valid]
    blind = {"n": int(len(y)), "n_valid": int(valid.sum()), "n_excluded": int((~valid).sum()),
             "rmse": float(np.sqrt(np.mean(err ** 2))) if len(err) else None,
             "mae": float(np.mean(np.abs(err))) if len(err) else None,
             "domain": tab["domain"].value_counts().to_dict()}
    if "lower" in tab:
        lo, hi = tab["lower"].to_numpy(float), tab["upper"].to_numpy(float)
        paired = valid & np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
        inside = (y[paired] >= lo[paired]) & (y[paired] <= hi[paired])
        blind["n_interval"] = int(paired.sum())
        blind["coverage"] = float(np.mean(inside)) if len(inside) else None
        blind["mean_width"] = float(np.mean(hi[paired] - lo[paired])) if len(inside) else None
    res = run(RunConfig(data=combined, targets=[target], workspace=str(ws.root), **(run_kw or {})))
    ch = res["results"][target]
    comp = {"active_package": lm.manifest["package_id"], "blind_test": blind, "challenger_run": res["run_id"],
            "challenger_metrics": ch.get("champion_metrics"), "new_dataset": rec.id}
    comp["comparison_note"] = "现行模型使用新增行，挑战者使用扩展数据交叉验证。两者缺少共同独立验证集，暂停替换建议。"
    comp["retention"] = retention_decision({"rmse": {target: blind["rmse"]}},
                                           {"rmse": {target: (ch.get("champion_metrics") or {}).get("RMSE", np.inf)}})
    with ws.ledger() as led:
        led.event(res["run_id"], "backfill", comp)
    out = ws.runs / res["run_id"] / "blind_test_report.json"
    out.write_text(json.dumps(comp, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return comp
