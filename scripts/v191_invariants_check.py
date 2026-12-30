# -*- coding: utf-8 -*-
"""V1.9.1 不变量核验（阶段 C.3，可重复执行）

核验项（对应任务书 C.3）：
  1. src/model_chain.py 行尾归一化 sha256 == V2.1 + ML-CORE-01 基线（V1.9 原基线 f925aa0c… 已由 ML-CORE-01 有意替换）
     （口径说明：git 在 Windows 检出为 CRLF，故以 preflight._sha 同款
       CRLF→LF 归一化哈希为准；git blob 层两边同为 1a4e6edc）
  2. patches/ML-CORE-01 已应用（补丁原样在盘 + 源码含两处 ML-CORE-01 修复，阈值为 >= 2）
  3. 预测链路代码文件 git blob 与检查点一致（接线不变的代码层证明）
  4. Demo 8 条工况 × 17 个状态/缺陷/性能输出 = 136 个预测值，
     与「正式实例（V1.9 代码）+ 同一部署模型」的预测逐值相同。
     【口径声明】8 条工况 = Demo 数据全部 6 行 + 2 条 SYNTHETIC 固定构造工况
     （v132_check 同款中点/固定输入，非任何实验或文献数据）；
     本核验是 V1.9.1 与 V1.9 代码在同一部署模型上的逐值对照，
     不是对 Codex 原 8 条工况的复现。
  5. config/physics_constraints.yaml 行尾归一化哈希不变（阈值未改）

用法：
  python scripts/v191_invariants_check.py --peer <正式实例路径>   # 完整核验
  python scripts/v191_invariants_check.py --peer-dump <对端路径>  # 对端模式：
      以 <对端路径> 的 src 代码预测（模型与数据文件仍取本实例），输出 JSON
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MC_BASELINE_V19 = "f925aa0c052a1b555fd0a594041471080520fd38937e56f7f48d502be443a7b8"  # 修复前（存档）
MC_BASELINE = "51021b9c56370e13c8bb25c4f5969fcd6fb5e3b92ad038ae964664ee936693f3"  # V2.1 + ML-CORE-01（2026-11-16 用户批准合入）
PC_BASELINE = "5fdd987c51bb39e24dc0d981ec33595741eb6bc4c1083a761a12cfbca6467e2c"
# B 系列有意修改的文件（预测链路核验时排除；lopo_eval 为 B4 新增）
INTENTIONALLY_CHANGED = {
    "src/paper_output.py", "src/quick_analysis.py", "src/literature.py",
    "src/validation_tracker.py", "src/physics_guard/__init__.py", "src/lopo_eval.py",
}
PREDICT_CHAIN_FILES = [
    "src/model_chain.py", "src/features.py", "src/config.py",
    "src/physics_guard/engine.py", "src/physics_guard/spec.py",
    "src/physics_guard/registry.py", "src/physics_guard/expr.py",
    "src/physics_guard/training.py", "src/physics_guard/gate.py",
    "src/physics_guard/crosscheck.py",
]


def norm_sha(p):
    """行尾归一化（CRLF→LF）sha256——与 preflight._sha 同口径。"""
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def git_blob(path):
    out = subprocess.run(["git", "ls-files", "-s", path], cwd=ROOT,
                         capture_output=True, text=True)
    return out.stdout.split()[1] if out.stdout.strip() else None


def _demo8_frame():
    """8 条工况 = Demo 数据全部 6 行 + 2 条 SYNTHETIC 固定构造工况
    （v132_check 同款中点/固定输入；SYNTHETIC=合成构造，非实验/文献数据；
    跨机可重复）。本核验为 V1.9.1 与 V1.9 代码在同一部署模型上的逐值对照，
    不是对 Codex 原 8 条工况的复现。"""
    import pandas as pd
    from src.config import load_schema
    demo = pd.read_excel(ROOT / "data/demo/DEMO_双阳极喷涂数据.xlsx")
    schema = load_schema()
    row_mid = {}
    for sec in ["structure_inputs", "process_inputs"]:
        for col, spec in schema[sec].items():
            row_mid[col] = (float(spec["min"]) + float(spec["max"])) / 2
    row_alt = dict(row_mid)
    row_alt.update({"anode_spacing_mm": 6.0, "nozzle_throat_mm": 8.0, "nozzle_exit_mm": 10.0,
                    "secondary_laval_length_mm": 30.0, "powder_injection_angle_deg": 60.0,
                    "anode1_current_A": 400.0, "anode2_current_A": 380.0, "Ar_flow_slpm": 50.0,
                    "H2_flow_slpm": 8.0, "powder_feed_g_min": 25.0, "spray_distance_mm": 100.0,
                    "traverse_speed_mm_s": 200.0})
    return pd.concat([demo, pd.DataFrame([row_mid, row_alt])],
                     ignore_index=True).head(8).copy()


def _demo136_dump():
    """用「当前 sys.path 生效的 src」预测 8×17=136 值并输出 JSON。"""
    import joblib
    import pandas as pd
    from src.model_chain import predict_chain
    bundle = joblib.load(ROOT / "models/latest_chain.joblib")
    demo8 = _demo8_frame()
    x_cols = [c for c in (bundle.get("x_cols") or []) if c in demo8.columns]
    states, defects, perf, _unc = predict_chain(demo8[x_cols], bundle)
    m = pd.concat([states, defects, perf], axis=1)
    m = m.loc[:, ~m.columns.duplicated(keep="last")]
    return {"columns": list(m.columns),
            "values": {c: [None if pd.isna(v) else float(v) for v in m[c]]
                       for c in m.columns}}


def main(peer_root=None):
    import joblib
    import pandas as pd
    from src.model_chain import predict_chain

    failures = []

    def check(name, ok, detail=""):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    # 1. model_chain.py 哈希（行尾归一化口径）
    h = norm_sha(ROOT / "src/model_chain.py")
    check("1. model_chain.py 与 V2.1 + ML-CORE-01 基线一致（行尾归一化 sha256）",
          h == MC_BASELINE, h[:16])

    # 2. ML-CORE-01 已应用（2026-11-16 用户批准合入）
    patch = ROOT / "patches/ML-CORE-01_inner_oof_group_cv.patch"
    src_txt = (ROOT / "src/model_chain.py").read_text(encoding="utf-8")
    check("2. ML-CORE-01 已应用（补丁在盘，源码两处修复、无 >= 4 旧阈值）",
          patch.is_file() and src_txt.count("ML-CORE-01") == 2
          and src_txt.count("gv.nunique() >= 2") == 2
          and "gv.nunique() >= 4" not in src_txt)

    # 3. 预测链路文件 blob 与检查点一致
    drifted = []
    for f in PREDICT_CHAIN_FILES:
        if (ROOT / f).is_file():
            blob = git_blob(f)
            head = subprocess.run(["git", "rev-parse", f"HEAD:{f}"], cwd=ROOT,
                                  capture_output=True, text=True).stdout.strip()
            if blob != head:
                drifted.append(f)
    check("3. 预测链路 10 个代码文件 blob 与检查点一致（接线不变）",
          not drifted, f"漂移: {drifted}" if drifted else "全部一致")

    # 5. 物理约束配置未改（行尾归一化口径）
    h2 = norm_sha(ROOT / "config/physics_constraints.yaml")
    check("5. physics_constraints.yaml 与 V1.9 基线一致（阈值未改）",
          h2 == PC_BASELINE, h2[:16])

    # 4. Demo 8 工况 136 预测值（本机 V1.9.1 代码）
    bundle = joblib.load(ROOT / "models/latest_chain.joblib")
    demo8 = _demo8_frame()
    x_cols = [c for c in (bundle.get("x_cols") or []) if c in demo8.columns]
    states, defects, perf, _unc = predict_chain(demo8[x_cols], bundle)
    mine = pd.concat([states, defects, perf], axis=1)
    mine = mine.loc[:, ~mine.columns.duplicated(keep="last")]
    n_values = mine.size
    check("4a. Demo 8 工况（6 行 Demo + 2 条 SYNTHETIC 固定工况）× 17 输出 = 136 个预测值",
          len(mine) == 8 and n_values == 136,
          f"rows={len(mine)}, values={n_values}（对照口径：V1.9.1 与 V1.9 代码在同一"
          f"部署模型上逐值对比，非 Codex 原 8 条工况复现）")

    # 存档本机结果（V1.9.1 口径）
    out = ROOT / "outputs" / "v191_demo136_predictions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "_meta": {"model_version": str(bundle.get("model_version")),
                  "note": "V1.9.1 不变量核验存档（C.3-4）：8 条工况 = Demo 数据 6 行 + "
                          "2 条 SYNTHETIC 固定构造工况（非实验/文献数据）；本核验是 "
                          "V1.9.1 与 V1.9 代码在同一部署模型上的逐值对照，不是对 Codex "
                          "原 8 条工况的复现；V1.9/V1.9.1 预测逐值相同见核验项 4b"},
        "columns": list(mine.columns),
        "values": {c: [None if pd.isna(v) else float(v) for v in mine[c]]
                   for c in mine.columns},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"       （已存档 {out.name}）")

    if peer_root:
        peer = Path(peer_root)
        # 对端模式：对端解释器 + 对端 src（V1.9 代码），模型/数据文件取本实例路径
        code = (
            "import sys, json;"
            f"sys.path.insert(0, r'{peer}');"
            "import importlib.util as _iu;"
            f"_spec = _iu.spec_from_file_location('inv', r'{Path(__file__).resolve()}');"
            "_m = _iu.module_from_spec(_spec);"
            "_spec.loader.exec_module(_m);"
            "print(json.dumps(_m._demo136_dump()))"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                           encoding="utf-8", cwd=peer)
        if r.returncode != 0:
            check("4b. 与正式实例（V1.9 代码）136 值逐值相同", False,
                  f"对端执行失败: {r.stderr.strip()[-200:]}")
        else:
            peer_out = json.loads(r.stdout.strip().splitlines()[-1])
            same_cols = peer_out["columns"] == list(mine.columns)
            diff_vals = []
            for c in mine.columns:
                for i, (a, b_) in enumerate(zip(mine[c].tolist(), peer_out["values"][c])):
                    fa = None if a is None or (isinstance(a, float) and pd.isna(a)) else float(a)
                    fb = None if b_ is None else float(b_)
                    if fa != fb and not (fa is None and fb is None):
                        diff_vals.append(f"{c}[{i}]: {fa} != {fb}")
            check("4b. 与正式实例（V1.9 代码，同一部署模型）136 值逐值相同",
                  same_cols and not diff_vals,
                  f"列一致={same_cols}，差异 {len(diff_vals)} 项" +
                  (f"：{diff_vals[:3]}" if diff_vals else ""))

    print()
    if failures:
        print(f"INVARIANTS CHECK FAILED — {len(failures)} 项: {failures}")
        return 1
    print("INVARIANTS CHECK PASSED")
    return 0


if __name__ == "__main__":
    if "--peer-dump" in sys.argv:
        print(json.dumps(_demo136_dump()))
        sys.exit(0)
    peer = None
    if "--peer" in sys.argv:
        peer = sys.argv[sys.argv.index("--peer") + 1]
    sys.exit(main(peer))
