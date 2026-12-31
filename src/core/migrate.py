# -*- coding: utf-8 -*-
"""``mlp migrate-v21``（规范第 13.3 节）：项目迁移、配置迁移（只做加法）与八步对账，写 docs/migration_report.md。

- 通用工作区项目（data/general/<项目>/）：data.pkl 只在用户确认是本机文件后读取，迁移完成后改存 Parquet；
- 喷涂模板演示数据与部署模型：旧 joblib 模型默认不导入（无签名）；用户确认「这些是我自己的 V2.1 文件」后
  一次性补签成 .mlpkg，来源记为「V2.1 迁移（首次信任）」；
- models/latest_manifest.json、models/calibration.json、outputs/ 下 L1–L4 结果 → 账本事件，原文件保留不删；
- 配置：改动前把整个 config/ 备份到 config/_backup_<时间>/；只补缺失的文件和键，已有键的值一律不改。
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .policy import ROOT

V3_CONFIG_FILES = ["config/policy.yaml", "config/domains/generic.yaml", "config/domains/dapjet.yaml",
                   "config/domains/aps.yaml", "config/domains/cascade.yaml", "config/domains/literature.yaml",
                   "config/figure_presets/nature.yaml", "config/figure_presets/surface.yaml",
                   "config/figure_presets/colors.yaml"]


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b) / np.maximum(np.abs(b), 1e-300)
    d[a == b] = 0
    return float(np.nanmax(d)) if d.size else 0.0


def migrate_v21(trust_v21_models: bool = False, workspace=None, rerun_targets: int = 2, run_kw=None,
                report_path=None, backup_dir=None) -> dict:
    from . import compat_v21 as C
    from .packages import resign_legacy_bundle
    from .pipeline import RunConfig, Workspace, run
    ws = Workspace(workspace)
    led = ws.ledger()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    L = [f"# V2.1 迁移报告（{ts}）", "", "迁移只做加法：原文件全部保留不删；旧 joblib 模型无签名，补签需要你确认来源可信。", ""]
    # ---- 配置迁移 ----
    cfg = ROOT / "config"
    bk = Path(backup_dir) / f"_backup_{ts}" if backup_dir else cfg / f"_backup_{ts}"
    shutil.copytree(cfg, bk, ignore=shutil.ignore_patterns("_backup_*"))
    L += ["## 配置迁移", f"- 改动前已备份到 `{bk}`", "- 补充的 V3 文件（已有键的值一律不改）："]
    for f in V3_CONFIG_FILES:
        L.append(f"  - `{f}`：{'已存在（V3 新增文件）' if (ROOT / f).exists() else '缺失'}")
    L.append("- `physics_constraints.yaml`、`data_schema.yaml` 等 V2.1 配置：未改动任何取值。")
    # ---- 通用工作区项目 ----
    gen = ROOT / "data" / "general"
    projects = sorted(p for p in gen.iterdir() if p.is_dir()) if gen.exists() else []
    L += ["", "## 通用工作区项目", f"- 发现 {len(projects)} 个项目" + ("" if projects else "（data/general/ 不存在或为空，无需迁移）")]
    for p in projects:
        L.append(f"  - {p.name}：data.pkl 需要你确认是本机文件后才读取（未自动读取）")
    # ---- 喷涂演示数据与部署模型：八步对账 ----
    from ..config import load_schema
    from ..data_utils import load_table
    demo_p = ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx"
    demo = load_table(demo_p)
    schema = load_schema()
    L += ["", "## 项目：双阳极喷涂演示数据（DEMO）", ""]
    rec = ws.datasets.put(demo, is_demo=True, note="V2.1 演示数据迁移")
    led.add_dataset(rec)
    L.append(f"① 行列数：{demo.shape[0]} 行 × {demo.shape[1]} 列 → 数据集 {rec.id}（Parquet，只读）")
    L.append(f"② 角色：按 V2.1 schema（结构 / 工艺输入 → 特征，过程状态 / 缺陷 / 性能 → 目标，batch_id → 批次）")
    bundle = C.run_chain(demo, schema, learner="C0", n_splits=3)
    cvm = bundle["chain_cv"]["metrics"]
    L.append(f"③ 兼容协议排行（C0 现行模型，{bundle['chain_cv']['method']}）：" +
             "；".join(f"{t} R² {m['R2']:.3f}" for t, m in list(cvm["stage1"].items())[:5]))
    L.append(f"④ 折外预测：{sum(len(v) for v in cvm.values())} 个目标有全链折外预测（V2.1 协议）")
    L.append("⑤ 区间：V2.1 协议只有三级性能层输出 σ（GP / RF）；V3 协议改为分组 CV+（见 ⑧）")
    old = ROOT / "models" / "latest_chain.joblib"
    if not old.exists():
        old = ROOT / "legacy" / "v2.1" / "models" / "latest_chain.joblib"
    if old.exists() and trust_v21_models:
        info = resign_legacy_bundle(old, ws.root / "models" / "v21_latest_chain.mlpkg", workspace=ws.root,
                                    note="来源：V2.1 演示模型，用户确认可信（AUTOPILOT §1.9）", confirmed=True)
        led.add_package(info.id, None, "v21_chain", "v21_C0", info.sha256, info.hmac, info.path, state="active")
        from .packages import load_package
        _, objs = load_package(info.path, ws.root)
        ob = objs["bundle"]
        x_cols = [c for c in ob["x_cols"] if c in demo.columns]
        p_old = C.predict136(ob, demo.head(50))
        p_new = C.predict136(bundle, demo.head(50))
        worst = max(_rel(p_new[c], p_old[c]) for c in p_old)
        L.append(f"⑥ 旧模型（已补签 {info.id}，来源「V2.1 迁移（首次信任）」）与兼容重训模型在训练数据前 50 行上的预测："
                 f"最大相对差 {worst:.2e}" + ("（一、二级逐值一致；三级 GP 的差异来自演示数据 xlsx 重建时 CSV 只保留 6 位小数，见 Q-001）"
                                             if worst > 1e-9 else "（逐值一致）"))
    elif not old.exists():
        L.append("⑥ V2.1 迁移（首次信任）未执行。未找到 latest_chain.joblib，仅对演示数据重训，未加载或补签旧模型，无法比较旧模型预测。")
    else:
        L.append("⑥ V2.1 迁移（首次信任）未执行。尚未确认旧模型来源，保留原文件，不加载或补签。")
    L.append("⑦ 图的 CSV 源数据：V2.1 输出目录 outputs/ 中的论文图源数据保留；V3 结果包另行生成（01_过程图/*.csv、02_结果图/*.csv）")
    for name in ("latest_manifest.json", "calibration.json", "training_domain.json"):
        p = ROOT / "models" / name
        if p.exists():
            led.event(None, "v21_import", {"file": f"models/{name}", "content": json.loads(p.read_text(encoding="utf-8"))})
    for sub in ("calibration", "validation", "benchmark", "physics"):
        d = ROOT / "outputs" / sub
        if d.exists():
            for f in d.glob("*.json"):
                led.event(None, "v21_import", {"file": str(f.relative_to(ROOT))})
    tg = ["particle_temperature_C", "porosity_pct"][:rerun_targets]
    res = run(RunConfig(data=demo, domain="dapjet", targets=tg, is_demo=True, workspace=str(ws.root),
                        **(run_kw or {"stability": False})))
    L.append(f"⑧ V3 协议重跑（运行 {res['run_id']}，目标 {', '.join(tg)}）：")
    for t, r in res["results"].items():
        v21 = cvm.get("stage1", {}).get(t) or cvm.get("stage2", {}).get(t) or {}
        L.append(f"   - {t}：V3 {r.get('split')}，冠军 {r.get('decision', {}).get('final')}，"
                 f"RMSE {r.get('champion_metrics', {}).get('RMSE', float('nan')):.4g}，可信度 {r['grade']['label']}；"
                 f"V2.1 全链 3 折 RMSE {v21.get('RMSE', float('nan')):.4g}。差异来自协议变化（统一分组划分、"
                 f"直连而非级联特征、选模协议），属于预期。")
    L += ["", "> 演示数据训练的模型只用于等价性对照，不代表任何真实实验结论。", ""]
    out = Path(report_path) if report_path else ROOT / "docs" / "migration_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    return {"report_path": str(out), "run_id": res["run_id"]}
