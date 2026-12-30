# -*- coding: utf-8 -*-
"""界面测试共用：一个含三次分析的工作区（验收数据 A、B、C，均为合成数据）。

三次分析分别给出 C 档（A）、D 档被拦截（B）、B 档（C）的结论卡，覆盖结论卡的全部状态（U6、U8）。
整个测试会话只建一次。
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
ACC = ROOT / "data" / "acceptance"
FAST = {"selection.stability_seeds": 2, "selection.tune_max_configs": 4, "sample_tiers.n_repeats": 2,
        "selection.loo_reference_max_n": 0}


@pytest.fixture(scope="session")
def ui_ws(tmp_path_factory):
    """返回 (工作区路径, {"good": B 档运行, "weak": D 档运行, "mid": C 档运行})。"""
    from src.core.pipeline import RunConfig, run
    ws = str(tmp_path_factory.mktemp("ui_ws"))
    a = next(ACC.glob("A_双阳极*.xlsx"))
    b = next(ACC.glob("B_双阳极*.xlsx"))
    c = next(ACC.glob("C_通用_32行_APS*.csv"))
    weak = run(RunConfig(data=str(b), domain="dapjet", workspace=ws, master_seed=3, stability=False,
                         targets=["particle_temperature_C"], policy_overrides=FAST))
    good = run(RunConfig(data=str(c), workspace=ws, master_seed=11, stability=False, policy_overrides=FAST))
    mid = run(RunConfig(data=str(a), domain="dapjet", workspace=ws, master_seed=5, stability=False, nested=True,
                        targets=["particle_temperature_C", "porosity_pct"], policy_overrides=FAST))
    runs = {"good": good["run_id"], "weak": weak["run_id"], "mid": mid["run_id"]}
    grades = {k: {t: x["grade"]["grade"] for t, x in r["results"].items()}
              for k, r in (("good", good), ("weak", weak), ("mid", mid))}
    return Path(ws), runs, grades
