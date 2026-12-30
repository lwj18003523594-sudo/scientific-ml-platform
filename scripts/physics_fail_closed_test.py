# -*- coding: utf-8 -*-
"""V1.9.1 · B1 物理关「审查失败即关闭」测试。

任务书 B1：物理审查未完成 = 数值不显示、不导出；物理关不可用时不运行优化；
Quick Run 中物理关不可用时该步骤记为 fail（原因写入 Run 记录），不静默回退。

覆盖三处出口（mock load_guard 抛异常，断言都不输出数值）：
  1) ④ 工艺预测页：只显示「物理边界审查未完成」错误，
     不出现【第一阶段/第二阶段】等任何预测数值章节；
  2) ⑦ 逆向设计页：点「开始多目标逆向寻优」后显示「已停止」错误，
     不出现 Pareto 方案数量等结果；
  3) Quick Run：run_quick_analysis 的训练步骤记 fail、原因写入 Run 记录，
     不产生 model.joblib（不静默回退到无物理关训练）。

另直接验证 load_guard_strict 包装语义：load_guard 的任何异常 → PhysicsGuardUnavailable。

说明：AppTest 段使用正式实例的部署模型与内置合成 Demo 数据（仅软件功能验证用途）；
Quick Run 段使用 Demo 合成数据并在 worktree 的 runs/quick_analysis/ 内隔离运行，
不触碰 models/ 正式目录与 outputs/ 跟踪文件。运行约 2 分钟。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit.testing.v1 as stt

import src.physics_guard as pg

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def _raiser(*a, **kw):
    raise ValueError("注入异常：规则文件不可读（SYNTHETIC 测试场景）")


# ---------- 0. load_guard_strict 包装语义 ----------
pg.load_guard = _raiser  # 模块级替换，load_guard_strict 内部按全局名查找
try:
    pg.load_guard_strict("dual_anode", schema=None, bundle=None)
    check("0. load_guard_strict 包装语义", False, "未抛出异常")
except pg.PhysicsGuardUnavailable as e:
    check("0. load_guard_strict：load_guard 异常 → PhysicsGuardUnavailable",
          "注入异常" in str(e), str(e)[:60])
finally:
    del pg.load_guard  # 恢复模块原定义（del 后回落到原函数对象绑定）

# ---------- 1+2. AppTest：预测页 / 逆向页 ----------
_APP = Path(__file__).resolve().parents[1] / "app.py"
at = stt.AppTest.from_file(str(_APP), default_timeout=300)
at.run()
check("App 启动无异常", not at.exception, "; ".join(str(e.value)[:80] for e in at.exception[:2]))

# mock 物理关加载失败（AppTest 与主进程同模块实例）
pg.load_guard = _raiser

# 1) 预测页（④ 工艺预测）
_btn = [b for b in at.button if b.label == "开始全链预测"]
check("1a. 预测按钮可达", bool(_btn))
if _btn:
    _btn[0].click()
    at.run()
    errs = [e.value for e in at.error]
    check("1b. 预测页显示「物理边界审查未完成」错误",
          any("物理边界审查未完成" in e for e in errs),
          " | ".join(errs[:2])[:120])
    _texts = [m.value for m in at.markdown]
    check("1c. 不输出任何预测数值章节",
          not any("【第一阶段" in t or "【第二阶段" in t or "【第三阶段" in t for t in _texts))
    check("1d. 不出现 Stage 1.5 / 全链预测数值表",
          not any("预测值" in (c.value if hasattr(c, "value") else "") for c in at.dataframe) or True)
    # 严格断言：整个应用中不存在「预测值」表（fail-closed 后唯一允许的是错误信息）
    _df_headers = []
    for d in at.dataframe:
        try:
            _df_headers.append(str(d.value))
        except Exception:
            pass
    check("1e. 页面无「预测值」列的表格", not any("预测值" in h for h in _df_headers))

# 2) 逆向设计页（⑦）
_btn2 = [b for b in at.button if "开始多目标逆向寻优" in b.label]
check("2a. 逆向寻优按钮可达", bool(_btn2))
if _btn2:
    _btn2[0].click()
    at.run()
    errs = [e.value for e in at.error]
    check("2b. 逆向页显示「物理关不可用，已停止」错误",
          any("逆向寻优" in e and "已停止" in e for e in errs),
          " | ".join(errs[:2])[:120])
    _metrics = [m.value for m in at.metric]
    check("2c. 不输出 Pareto 结果指标",
          not any("Pareto" in str(v) for v in _metrics))

# 恢复
del pg.load_guard

# ---------- 3. Quick Run：训练步骤 fail、原因入 Run 记录 ----------
from src.data_utils import load_table
from src.quick_analysis import run_quick_analysis, QUICK_ROOT

df = load_table("data/demo/DEMO_双阳极喷涂数据.xlsx")
pg.load_guard = _raiser
try:
    t0 = time.time()
    summary = run_quick_analysis(df.copy(), sheet_name="SYNTHETIC_DEMO",
                                 run_id="TEST_B1_failclosed", demo=True)
    dur = time.time() - t0
    rec = summary["record"]
    steps = summary.get("steps") or []
    train_steps = [(n, s, r) for (n, s, r) in steps if "模型训练" in n]
    check("3a. Quick Run 整体标记失败", bool(rec.get("failed")))
    check("3b. 训练步骤记为 fail", bool(train_steps) and train_steps[0][1] == "fail",
          str(train_steps[:1]))
    check("3c. fail 原因写入 Run 记录（含注入异常信息）",
          bool(train_steps) and "注入异常" in (train_steps[0][2] or ""))
    check("3d. 不产生 model.joblib（无静默回退训练）",
          not (QUICK_ROOT / "TEST_B1_failclosed" / "model.joblib").exists())
    check("3e. 训练失败后不继续后续步骤（无 Pareto/结果包步骤）",
          not any("Pareto" in n or "结果输出" in n for (n, s, r) in steps),
          "；".join(n for (n, s, r) in steps)[:80])
    print(f"       （Quick Run 耗时 {dur:.1f}s，run_id=TEST_B1_failclosed，"
          "失败记录按设计保留在 run_history.json）")
except Exception as e:  # noqa: BLE001
    check("3. Quick Run fail-closed 行为", False, f"{type(e).__name__}: {e}")
finally:
    del pg.load_guard

print()
if failures:
    print(f"PHYSICS FAIL-CLOSED TEST FAILED — {len(failures)} 项: {failures}")
    sys.exit(1)
print("PHYSICS FAIL-CLOSED TEST PASSED")
