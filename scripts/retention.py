# -*- coding: utf-8 -*-
"""V1.9 生成产物保留策略（默认只演练）—— 对应盘点报告 R6 / R14。

规则（可用参数调整）：
  models/<mode>/history/   保留最近 N 个版本（默认 10）+ 被 runs/run_history 或 latest_manifest
                           引用的版本；其余打包归档
  runs/quick_analysis/     保留最近 N 个 Run（默认 20）+ 被标记为正式模型来源的 Run；其余归档
  outputs/paper_output_*   保留最近 N 个结果包（默认 10）；其余归档
  outputs/regression/      保留最近 N 次回归日志（默认 10）；其余直接删除（可再生）
  outputs/logs/            保留最近 D 天（默认 60）
归档 = 打成 zip 移到 archive/<时间戳>/（archive/ 已在 .gitignore 外，请纳入备份介质），
不是直接删除——科研过程数据可追溯性优先于磁盘空间。

用法：
  python scripts/retention.py                 # 演练：列出将归档/删除的内容与可释放空间
  python scripts/retention.py --apply         # 执行
  python scripts/retention.py --keep-models 5 --keep-runs 10 --apply
"""
import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _size(p):
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _newest_first(paths):
    return sorted(paths, key=lambda p: p.stat().st_mtime, reverse=True)


def _protected_runs():
    keep = set()
    hist = ROOT / "runs" / "quick_analysis" / "run_history.json"
    try:
        for rec in json.loads(hist.read_text(encoding="utf-8")):
            if rec.get("promoted") or rec.get("is_formal"):
                keep.add(str(rec.get("run_id")))
    except Exception:  # noqa: BLE001
        pass
    return keep


def plan(a):
    actions = []   # (动作, 路径, 字节)
    for hist in (ROOT / "models").glob("**/history"):
        vers = _newest_first([p for p in hist.iterdir() if p.is_dir()])
        live = set()
        for mf in hist.parent.glob("latest_manifest.json"):
            try:
                live.add(json.loads(mf.read_text(encoding="utf-8")).get("model_version"))
            except Exception:  # noqa: BLE001
                pass
        for v in vers[a.keep_models:]:
            if v.name not in live:
                actions.append(("archive", v, _size(v)))
    qa = ROOT / "runs" / "quick_analysis"
    if qa.is_dir():
        prot = _protected_runs()
        runs = _newest_first([p for p in qa.iterdir() if p.is_dir()])
        for r in runs[a.keep_runs:]:
            if r.name not in prot:
                actions.append(("archive", r, _size(r)))
    outs = ROOT / "outputs"
    if outs.is_dir():
        for r in _newest_first(list(outs.glob("paper_output_*")))[a.keep_papers:]:
            actions.append(("archive", r, _size(r)))
        reg = outs / "regression"
        if reg.is_dir():
            for r in _newest_first([p for p in reg.iterdir() if p.is_dir()])[a.keep_regression:]:
                actions.append(("delete", r, _size(r)))
        logs = outs / "logs"
        if logs.is_dir():
            cutoff = time.time() - a.log_days * 86400
            for f in logs.glob("*.log"):
                if f.stat().st_mtime < cutoff:
                    actions.append(("archive", f, _size(f)))
    return actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--keep-models", type=int, default=10)
    ap.add_argument("--keep-runs", type=int, default=20)
    ap.add_argument("--keep-papers", type=int, default=10)
    ap.add_argument("--keep-regression", type=int, default=10)
    ap.add_argument("--log-days", type=int, default=60)
    a = ap.parse_args()
    acts = plan(a)
    total = sum(b for _, _, b in acts)
    print(f"计划：{len(acts)} 项，涉及 {total / 1e6:.1f} MB")
    for act, p, b in acts[:60]:
        print(f"  [{act}] {p.relative_to(ROOT)}  {b / 1e6:.1f} MB")
    if len(acts) > 60:
        print(f"  … 另有 {len(acts) - 60} 项")
    if not a.apply:
        print("（演练模式，未改动任何文件；确认后加 --apply）")
        return 0
    dest = ROOT / "archive" / datetime.now().strftime("%Y%m%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    index = []
    for act, p, b in acts:
        rel = p.relative_to(ROOT)
        if act == "archive":
            target = dest / (str(rel).replace("/", "__").replace("\\", "__"))
            if p.is_dir():
                shutil.make_archive(str(target), "zip", root_dir=p)
                shutil.rmtree(p)
            else:
                shutil.move(str(p), str(target))
        else:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        index.append({"action": act, "path": str(rel), "bytes": b})
    (dest / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成：归档目录 {dest.relative_to(ROOT)}（index.json 记录原路径，可按需还原）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
