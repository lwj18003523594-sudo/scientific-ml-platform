# -*- coding: utf-8 -*-
"""V1.10 T5 研究阶段配置测试（SYNTHETIC 数据）"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.research_stage import (suggest_stage, recommendations, attach_to_bundle,
                                stage_transition_notice, load_config)

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def df_with_origin(n_lit=50, n_exp=0, batches=0, seed=0):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_lit):
        rows.append({"batch_id": f"LIT_B{i % 5}", "data_origin": "literature"})
    for i in range(n_exp):
        rows.append({"batch_id": f"EXP_B{i % max(1, batches)}",
                     "data_origin": "experimental"})
    return pd.DataFrame(rows)


cfg = load_config()
check("1. 配置包含三阶段定义", all(s in (cfg.get("stages") or {})
                                 for s in ("literature", "experimental_early",
                                           "experimental_rich")))

s1, r1 = suggest_stage(df_with_origin(50, 0))
check("2a. 纯文献数据 → 建议 literature", s1 == "literature", r1["reason"])

s2, r2 = suggest_stage(df_with_origin(20, 30, batches=4))
check("2b. 少量实测（30 行/4 批）→ 建议 experimental_early", s2 == "experimental_early",
      r2["reason"])

s3, r3 = suggest_stage(df_with_origin(10, 80, batches=12))
check("2c. 实测充足（80 行/12 批）→ 建议 experimental_rich", s3 == "experimental_rich",
      r3["reason"])

rec = recommendations("literature")
check("3a. literature 推荐：留一文献 + 对照 + monotone 关 + 派生关",
      rec.get("evaluation") == "lopo" and rec.get("model_comparison") == "recommended"
      and rec.get("monotone") == "off" and rec.get("derived_features") == "off")
rec2 = recommendations("experimental_early")
check("3b. experimental_early 推荐：分组 CV + 派生推荐 + monotone 需确认",
      rec2.get("evaluation") == "group_cv"
      and rec2.get("derived_features") == "recommended"
      and rec2.get("monotone") == "confirm_first")

b = {}
attach_to_bundle(b, "experimental_early")
check("4. 阶段写入 bundle 元数据",
      b.get("research_stage", {}).get("stage") == "experimental_early"
      and "recommendations" in b["research_stage"])

notice = stage_transition_notice("literature", "experimental_early")
check("5. 文献→实测切换提示先验参照", notice is not None and "先验参照" in notice)
check("5b. 同阶段切换无提示", stage_transition_notice("literature", "literature") is None)

print()
if failures:
    print(f"RESEARCH STAGE TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("RESEARCH STAGE TEST PASSED")
