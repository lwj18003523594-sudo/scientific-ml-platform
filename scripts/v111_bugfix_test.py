# -*- coding: utf-8 -*-
"""V1.11 缺陷修复回归（SYNTHETIC：演示数据 + 构造场景，仅验证软件行为）

每一项都对应 V1.10 上可复现的真实缺陷：
  1. 逆向设计结果与「导出验证任务单」跨页面刷新保留（原按钮嵌套，导出永远不生效）；
  2. 含重复测量的数据不再让 ② 数据管理整页报错（DataFrame or ...）；
  3. 旧版模型（无全链 CV 记录）不再触发未定义变量；
  4. 模型无 feature_importances_ 时 ⑤ 模型解析不报错；
  5. 训练被打断后不会一直显示「训练中」；
  6. 页面渲染不调用 kaleido（单次约 6 秒）；
  7. quick_analysis 的 log_event 已定义；
  8. 备份取消返回非成功状态，且不依赖 tkinter；
  9. 同步脚本覆盖入口脚本、图标与主题；
 10. 新模式首次上传数据（还没有模型）时页面不崩溃；
 11. 文献变量选择的结果（data_origin 等）跨页面刷新保留，且写入数据文件；
 12. 换成行数更少的数据后，旧模型的 OOF 不再按行号比较（V1.10 整页 KeyError）；
 13. 本机设置 config/*.local.yaml 不进发布清单（否则首次备份后严格预检阻断启动）。
"""
import ast
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def boot():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def has_bundle():
    return (ROOT / "models" / "latest_chain.joblib").exists()


# ---- 1. 逆向设计结果 + 验证任务单 ----
if has_bundle():
    at = boot()
    [b for b in at.button if "开始多目标逆向寻优" in b.label][0].click()
    at.run()
    check("1a. 寻优完成且无异常", not at.exception, str([e.value[:80] for e in at.exception]))
    n_metrics = len(at.metric)
    export = [b for b in at.button if b.key == "vt_export"]
    check("1b. 导出按钮出现", bool(export))
    if export:
        export[0].click()
        at.run()
        check("1c. 点击导出后 Pareto 结果仍在页面上（V1.10 这里会消失）",
              len(at.metric) == n_metrics, f"{n_metrics} → {len(at.metric)}")
        check("1d. 导出成功提示出现", any("验证任务单已导出" in s.value for s in at.success),
              str([s.value[:40] for s in at.success])[:120])
    at.run()
    check("1e. 无关刷新后结果保留", any(b.key == "vt_export" for b in at.button))

    # ---- 2. 重复测量 ----
    df = pd.read_excel(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx")
    df["sample_id"] = (list(range(len(df) // 2)) * 2 + [0, 0])[:len(df)]
    at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at2.session_state["df_dual_anode_demo"] = df
    at2.run()
    check("2. 含重复测量的数据页面正常（V1.10：DataFrame 真值报错）", not at2.exception,
          str([e.value[:80] for e in at2.exception]))

    # ---- 3 + 4. 旧版模型 / 无重要性的模型 ----
    import joblib
    bundle = dict(joblib.load(ROOT / "models" / "latest_chain.joblib"))
    legacy = dict(bundle)
    legacy["chain_cv"] = {}
    legacy.setdefault("metrics", {"stage1": {"x": {"R2": .5, "RMSE": 1., "MAE": 1.}}, "stage2": {}})
    at3 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at3.session_state["bundle_dual_anode"] = legacy
    at3.run()
    check("3. 旧版模型（无全链 CV）页面正常（V1.10：kind 未定义）", not at3.exception,
          str([e.value[:80] for e in at3.exception]))

    class NoImportance:
        def predict(self, X):
            return [0.0] * len(X)

    no_imp = dict(bundle)
    no_imp["stage1_models"] = {
        t: type("P", (), {"named_steps": {"model": NoImportance()},
                          "predict": lambda self, X: [0.0] * len(X)})()
        for t in bundle["stage1_models"]}
    at4 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at4.session_state["bundle_dual_anode"] = no_imp
    at4.run()
    check("4. 模型无 feature_importances_ 时页面正常", not at4.exception,
          str([e.value[:80] for e in at4.exception]))

    # ---- 5. 训练被打断 ----
    at5 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at5.session_state["train_status_dual_anode"] = "running"
    at5.run()
    check("5. 被打断的训练状态自动纠正", at5.session_state["train_status_dual_anode"] == "done",
          str(at5.session_state["train_status_dual_anode"]))

    # ---- 6. 渲染不调用 kaleido ----
    import plotly.graph_objects as go
    with patch.object(go.Figure, "to_image", side_effect=AssertionError("render must not export")) as mock:
        at6 = boot()
    check("6. 页面渲染不调用 fig.to_image", mock.call_count == 0 and not at6.exception,
          f"calls={mock.call_count}")
else:
    print("[SKIP] 无部署模型，跳过 1–6（沙箱未复制模型时）")

# ---- 12. 换数据后旧模型 OOF 不可对照 ----
if has_bundle():
    from src.data_utils import load_table as _lt
    small = _lt(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx").head(60)
    at8 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at8.run()
    at8.selectbox(key="src_dual_anode").set_value("真实实验数据")
    at8.run()
    [u for u in at8.file_uploader if u.key == "up_dual_anode_real"][0].set_value(
        ("SYNTHETIC_small.csv", small.to_csv(index=False).encode("utf-8-sig"), "text/csv"))
    at8.run()
    check("12. 行数更少的数据 + 旧模型页面正常（V1.10：KeyError）", not at8.exception,
          str([e.value[:80] for e in at8.exception]))

# ---- 10 + 11. 文献模式：真实走一遍上传 → 应用变量选择 → 再刷新 ----
if (ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx").exists():
    from src.data_utils import load_table
    lit = load_table(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx").head(40).copy()
    lit["source_id"] = ["S1"] * 20 + ["S2"] * 20
    lit = lit.drop(columns=[c for c in lit.columns if c == "data_origin"])
    at7 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at7.run()
    at7.selectbox(key="research_mode").set_value("literature")
    at7.run()
    [u for u in at7.file_uploader if u.key == "up_literature_literature"][0].set_value(
        ("SYNTHETIC_lit.csv", lit.to_csv(index=False).encode("utf-8-sig"), "text/csv"))
    at7.run()
    check("10. 无模型时上传数据页面正常（V1.10：None.get 崩溃）", not at7.exception,
          str([e.value[:80] for e in at7.exception]))
    at7.multiselect(key="lit_x").set_value(["anode1_current_A", "anode2_current_A"])
    at7.multiselect(key="lit_perf").set_value(["porosity_pct", "bond_strength_MPa"])
    at7.run()
    [b for b in at7.button if b.key == "lit_apply"][0].click()
    at7.run()
    check("11a. 应用变量选择无异常", not at7.exception, str([e.value[:80] for e in at7.exception]))
    check("11b. data_origin 已写入会话数据", "data_origin" in at7.session_state["df_literature_literature"].columns)
    at7.run()
    check("11c. 再次刷新后仍保留（V1.10：被原始上传文件覆盖）",
          "data_origin" in at7.session_state["df_literature_literature"].columns)
    from src.modes import data_file
    saved = load_table(data_file("literature", "literature"))
    check("11d. 数据文件同步写入", "data_origin" in saved.columns)

# ---- 7. 静态 ----
qa_src = (ROOT / "src" / "quick_analysis.py").read_text(encoding="utf-8")
check("7. quick_analysis 导入 log_event", "from .research_utils import log_event" in qa_src)

# ---- 8. 备份 ----
sys.path.insert(0, str(ROOT / "scripts"))
import backup_platform as bk

bk_src = (ROOT / "scripts" / "backup_platform.py").read_text(encoding="utf-8")
check("8a. 备份取消返回 rc=3（不再报告成功）", "sys.exit(3)" in bk_src)
check("8b. Windows 分支不依赖 tkinter", "_pick_dir_windows" in bk_src)
check("8c. git 探测不写死用户目录", "C:/Users/" not in bk_src)
with patch.object(bk, "load_target", return_value=None), \
     patch.object(bk, "ask_target_gui", return_value=None):
    check("8d. 用户未选择目录时不执行备份", bk.run_backup() == (None, None))

# ---- 9. 同步范围 ----
import safe_code_update as sync

names = {p.relative_to(ROOT).as_posix() for p in sync.source_files(ROOT)}
for must in ("assets/platform.ico", "assets/platform_icon.png", "assets/loading.html",
             "scripts/launch_platform.ps1", ".streamlit/config.toml"):
    check(f"9. 同步范围含 {must}", must in names)

# ---- 13. 本机设置不入清单 ----
import preflight as pf

probe = ROOT / "config" / "backup.local.yaml"
created = not probe.exists()
if created:
    probe.write_text("target: SYNTHETIC\n", encoding="utf-8")
try:
    check("13. config/backup.local.yaml 不进发布清单",
          probe not in pf.code_files(ROOT) and probe.resolve() not in pf.code_files(ROOT))
finally:
    if created:
        probe.unlink()

# ---- 14. 源数据 Excel ----
if has_bundle():
    import io as _io
    import joblib as _jl
    from src import data_export as _dx
    from src.data_utils import load_table as _lt2
    _raw = _dx.build_workbook(_lt2(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx"),
                              _jl.load(ROOT / "models" / "latest_chain.joblib"), demo=True)
    _book = pd.read_excel(_io.BytesIO(_raw), sheet_name=None)
    check("14a. 源数据 Excel 含全部 9 张表", list(_book) == list(_dx.SHEET_NAMES), str(list(_book)))
    _oof = _book["折外预测_实测对照"]
    check("14b. 折外预测表含实测、预测与残差", {"实测值", "折外预测值", "残差（实测−预测）"} <= set(_oof.columns)
          and len(_oof) > 0)

# ---- 10. 语法 ----
ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))

print()
if failures:
    print(f"V1.11 BUGFIX TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("V1.11 BUGFIX TEST PASSED")
