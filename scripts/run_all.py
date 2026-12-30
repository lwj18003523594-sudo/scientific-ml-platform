# -*- coding: utf-8 -*-
"""V1.9 一键全量回归入口（Windows / macOS 通用）—— 对应盘点报告 R5。

特点：
  - **隔离运行**：先把源码、配置、Demo 数据复制到临时目录再跑测试。旧做法直接在工作目录
    运行 smoke/output 等测试，会覆盖被 git 跟踪的 models/latest_chain.joblib 与
    outputs/ 下的正式验证报告（R7 冲突源之一）；隔离后工作目录零写入。
  - **分层**：quick（< 3 分钟，提交前）/ full（全部，发布前）；按平台自动标记依赖
    macOS 或 streamlit 的测试为 SKIP 而非 FAIL。
  - **结构化结果**：控制台汇总 + outputs/regression/<时间戳>/summary.json / summary.md /
    每个测试的完整日志；返回码 0=全部通过，1=有失败。

用法：
  python scripts/run_all.py              # quick
  python scripts/run_all.py --full       # 全量
  python scripts/run_all.py --only physics_guard_test leakage_test
  python scripts/run_all.py --jobs 3     # 并行（默认 1；各测试在独立副本中运行，可安全并行）
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = 1


def _ensure_git_on_path():
    """本机 git 可能只在 WorkBuddy 自带的 PortableGit 里：测试与沙箱都用裸 git 调用，
    不在 PATH 上时 make_sandbox 会静默跳过 git 元数据，依赖 HEAD 的对比也就失效了。"""
    if shutil.which("git"):
        return
    versions = Path.home() / ".workbuddy" / "binaries" / "PortableGit" / "versions"
    cands = sorted(versions.glob("*/cmd/git.exe")) if versions.is_dir() else []
    if cands:
        os.environ["PATH"] = str(cands[-1].parent) + os.pathsep + os.environ.get("PATH", "")


_ensure_git_on_path()

# (脚本, 层级, 需要的条件)
TESTS = [
    ("preflight.py",                     "quick", ()),
    ("release_manifest_test.py",         "quick", ()),
    ("physics_guard_test.py",            "quick", ()),
    ("leakage_test.py",                  "quick", ()),
    ("mode_switch_test.py",              "quick", ()),
    ("context_state_test.py",            "quick", ()),
    ("figure_analysis_test.py",          "quick", ()),
    ("safe_code_update_test.py",         "quick", ()),
    ("image_import_test.py",             "quick", ()),
    ("ui_consistency_test.py",           "quick", ()),
    ("ui_theme_test.py",                 "quick", ()),
    ("verify_v16.py",                    "quick", ()),
    ("literature_mode_test.py",          "quick", ()),
    ("smoke_test.py",                    "full", ()),
    ("cascade_mode_test.py",             "full", ()),
    ("insight_test.py",                  "full", ()),
    ("optional_stage_test.py",           "full", ()),
    ("melting_state_test.py",            "full", ()),
    ("output_test.py",                   "full", ()),
    ("usability_test.py",                "full", ()),
    ("quick_analysis_test.py",           "full", ()),
    ("v132_check.py",                    "full", ("real_xgboost",)),
    ("platform_check.py",                "full", ("streamlit",)),
    ("mixed_version_startup_test.py",    "full", ("streamlit",)),
    ("quick_analysis_v18_regression.py", "full", ("streamlit",)),
    ("physics_fail_closed_test.py",      "quick", ("streamlit",)),   # V1.9.1 B1
    ("output_gate_release_test.py",      "quick", ()),               # V1.9.1 B2
    ("literature_stage_test.py",         "quick", ()),               # V1.9.1 B3/B4
    ("launcher_test.py",                 "quick", ()),               # V1.10 T1
    ("backup_test.py",                   "quick", ()),               # V1.10 T2
    ("learners_test.py",                 "full", ()),                # V1.10 T3（多次全链训练，耗时长）
    ("model_selection_test.py",          "full", ()),                # V1.10 T4（多候选对照）
    ("research_stage_test.py",           "quick", ()),               # V1.10 T5
    ("derived_features_test.py",         "full", ()),                # V1.10 T6（两次全链训练）
    ("v111_bugfix_test.py",              "quick", ("streamlit",)),   # V1.11 缺陷修复回归
    ("paper_nature_test.py",             "full", ()),                # V1.11 论文图 Nature 规范 + 模块 K
    ("general_ml_test.py",               "quick", ("streamlit",)),   # V2.0 通用机器学习工作区
    ("spray_pages_test.py",              "quick", ("streamlit",)),   # V2.1 页面拆分 + 页面级错误隔离
    ("model_zoo_test.py",                "full", ()),                # V2.1 统一模型库（含 TabPFN / LightGBM）
    ("accuracy_audit_test.py",           "quick", ()),               # V2.1 准确性审计：独立复算 + 答案已知的构造数据
    ("ml_core_01_test.py",               "quick", ()),               # ML-CORE-01：2–3 个批次时层内 OOF 按批次隔离
]

# 与基线逐值比较的测试：OMP 线程数会改变 XGBoost 浮点结果，不能在并行时限线程
EXACT_BASELINE_TESTS = {"v132_check.py", "learners_test.py", "derived_features_test.py"}

COPY_DIRS = ("src", "scripts", "config", "data/demo", "data/template", "docs", "patches",
             "assets", ".streamlit")
COPY_FILES = ("app.py", "VERSION", "requirements.txt", "requirements-models.txt", "CODE_MANIFEST.json",
              "requirements-lock.txt", "outputs/v191_baseline_predictions.json",
              "models/latest_chain.joblib", "models/latest_manifest.json",
              "models/training_domain.json", "models/calibration.json")


def _has(mod):
    return importlib.util.find_spec(mod) is not None


def conditions():
    c = set()
    if _has("streamlit"):
        c.add("streamlit")
    try:
        import xgboost  # noqa: F401
        if not str(getattr(xgboost, "__version__", "")).endswith("shim"):
            c.add("real_xgboost")
    except Exception:  # noqa: BLE001
        pass
    return c


def make_sandbox(base):
    sb = Path(tempfile.mkdtemp(prefix="dap_regress_", dir=base))
    for d in COPY_DIRS:
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, sb / d, ignore=shutil.ignore_patterns("__pycache__"))
    entry_files = [p.relative_to(ROOT).as_posix()
                   for pattern in ("*.bat", "*.command") for p in ROOT.glob(pattern)]
    for f in (*COPY_FILES, *entry_files):
        if (ROOT / f).is_file():
            (sb / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / f, sb / f)
    # 模型目录给空的，测试自行训练；git 元数据软拷贝以便 physics_guard_test 对比 HEAD
    (sb / "models").mkdir(exist_ok=True)
    if (ROOT / ".git").exists():
        try:
            subprocess.run(["git", "init", "-q", str(sb)], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(sb), "fetch", "-q", str(ROOT), "HEAD"],
                           check=True, capture_output=True)
            subprocess.run(["git", "-C", str(sb), "update-ref", "HEAD", "FETCH_HEAD"],
                           check=True, capture_output=True)
        except Exception:  # noqa: BLE001
            pass
    return sb


def run_one(script, timeout, log_dir, keep):
    sb = make_sandbox(Path(tempfile.gettempdir()))
    t0 = time.time()
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
    # 并行时限制每个测试的 OpenMP 线程数：XGBoost(n_jobs=-1) 等多进程叠加多线程会严重超订 CPU
    if JOBS > 1 and "OMP_NUM_THREADS" not in os.environ and script not in EXACT_BASELINE_TESTS:
        env["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 2) // JOBS))
    try:
        p = subprocess.run([sys.executable, str(sb / "scripts" / script)], cwd=sb, env=env,
                           capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        rc, out = p.returncode, p.stdout + "\n--- stderr ---\n" + p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out = -9, f"TIMEOUT after {timeout}s\n{e.stdout or ''}"
    dt = time.time() - t0
    (log_dir / f"{script}.log").write_text(out, encoding="utf-8")
    if not keep:
        shutil.rmtree(sb, ignore_errors=True)
    if script == "preflight.py" and rc == 2:
        rc = 0          # 预检仅警告视为通过
    return {"test": script, "rc": rc, "seconds": round(dt, 1),
            "status": "PASS" if rc == 0 else ("TIMEOUT" if rc == -9 else "FAIL"),
            "tail": "\n".join(out.strip().splitlines()[-6:])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--keep", action="store_true", help="保留沙箱目录便于排查")
    a = ap.parse_args()
    global JOBS
    JOBS = max(1, a.jobs)
    have = conditions()
    plan = []
    for script, tier, needs in TESTS:
        if a.only and Path(script).stem not in a.only and script not in a.only:
            continue
        if not a.only and tier == "full" and not a.full:
            continue
        if not (ROOT / "scripts" / script).exists():
            continue
        missing = [n for n in needs if n not in have]
        plan.append((script, missing))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = ROOT / "outputs" / "regression" / stamp
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"== 回归测试（{'full' if a.full else 'quick'}）{len(plan)} 项 · 日志 {log_dir} ==")
    results = []
    todo = []
    for script, missing in plan:
        if missing:
            results.append({"test": script, "rc": None, "seconds": 0, "status": "SKIP",
                            "tail": "缺少运行条件：" + "、".join(missing)})
            print(f"[SKIP] {script}（缺少 {', '.join(missing)}）")
        else:
            todo.append(script)

    def _go(s):
        r = run_one(s, a.timeout, log_dir, a.keep)
        print(f"[{r['status']:>7}] {s}  {r['seconds']}s")
        return r
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        results += list(ex.map(_go, todo))
    n_fail = sum(r["status"] in ("FAIL", "TIMEOUT") for r in results)
    summary = {"time": stamp, "python": sys.version.split()[0], "platform": sys.platform,
               "tier": "full" if a.full else "quick", "conditions": sorted(have),
               "n": len(results), "n_fail": n_fail,
               "n_skip": sum(r["status"] == "SKIP" for r in results), "results": results}
    (log_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    md = [f"# 回归结果 {stamp}", "", f"- 平台 {sys.platform} / Python {summary['python']} / "
          f"{summary['tier']}", f"- 通过 {summary['n'] - n_fail - summary['n_skip']} ｜ "
          f"失败 {n_fail} ｜ 跳过 {summary['n_skip']}", "", "| 测试 | 结果 | 耗时(s) |",
          "|---|---|---|"]
    md += [f"| {r['test']} | {r['status']} | {r['seconds']} |" for r in results]
    for r in results:
        if r["status"] in ("FAIL", "TIMEOUT"):
            md += ["", f"### {r['test']}", "```", r["tail"], "```"]
    (log_dir / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"== 完成：失败 {n_fail} / 共 {len(results)}（跳过 {summary['n_skip']}）==")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
