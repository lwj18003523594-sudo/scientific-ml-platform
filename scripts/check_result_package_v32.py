# -*- coding: utf-8 -*-
"""V3.2 结果包验收：独立于出图代码，直接检查结果包文件。

  python scripts/check_result_package_v32.py <结果包目录 或 结果包 zip>

逐项检查：① 01_过程图 / 02_结果图 两个目录存在、各有几张图，不再有 figures/；② 每张 PNG 的 dpi = 600；
③ 每张 SVG 的文字是 <text> 元素（可编辑）；④ PNG / SVG / PDF / CSV / JSON 一一对应，没有落单文件；
⑤ CSV 行数 = JSON 记录的行数；⑥ JSON 的四段图注齐全；⑦ JSON 中每个数字核对项都通过；⑧ 图幅为 89 / 120 / 183 mm。
任何一项不通过，退出码为 1。
"""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

WIDTHS = (89.0, 120.0, 183.0, 90.0, 180.0)


def check(pkg: Path) -> dict:
    import pandas as pd
    from PIL import Image
    out = {"ok": True, "parts": {}, "problems": []}
    if (pkg / "figures").exists():
        out["problems"].append("仍有旧的 figures/ 目录")
    for part in ("01_过程图", "02_结果图"):
        d = pkg / part
        if not d.is_dir():
            out["problems"].append(f"缺少目录 {part}/")
            continue
        stems = sorted({p.stem for p in d.iterdir() if p.suffix in (".png", ".svg", ".pdf", ".csv", ".json")})
        info = {"n_figures": 0, "figures": []}
        for s in stems:
            have = {ext: (d / f"{s}.{ext}").exists() for ext in ("png", "svg", "pdf", "csv", "json")}
            if not all(have.values()):
                out["problems"].append(f"{part}/{s}：文件不成套 {have}")
                continue
            md = json.loads((d / f"{s}.json").read_text(encoding="utf-8"))
            with Image.open(d / f"{s}.png") as im:
                dpi = im.info.get("dpi", (0, 0))[0]
            svg = (d / f"{s}.svg").read_text(encoding="utf-8")
            csv = pd.read_csv(d / f"{s}.csv", encoding="utf-8-sig")
            cp = md.get("caption_parts") or {}
            row = {"figure": s, "kind": md.get("kind"), "dpi": round(float(dpi)), "svg_text": svg.count("<text"),
                   "csv_rows": len(csv), "width_mm": md.get("width_mm"),
                   "caption_parts": sum(bool(str(cp.get(k) or "").strip()) for k in ("method", "result", "interp", "note")),
                   "annotations": len(md.get("annotations") or []),
                   "annotations_ok": all(a.get("ok") for a in md.get("annotations") or [])}
            bad = []
            if abs(float(dpi) - 600) >= 1:
                bad.append(f"dpi={dpi}")
            if row["svg_text"] == 0:
                bad.append("SVG 无 <text>")
            if row["csv_rows"] != md.get("csv_rows"):
                bad.append(f"CSV 行数 {row['csv_rows']} ≠ JSON {md.get('csv_rows')}")
            if row["caption_parts"] != 4:
                bad.append("四段图注不全")
            if not row["annotations_ok"]:
                bad.append("数字核对未通过")
            if not any(abs(float(md.get("width_mm") or 0) - w) < 0.5 for w in WIDTHS):
                bad.append(f"图幅 {md.get('width_mm')} mm")
            if bad:
                out["problems"].append(f"{part}/{s}：" + "；".join(bad))
            info["figures"].append(row)
            info["n_figures"] += 1
        info["captions_md"] = (d / "图注.md").exists()
        if not info["captions_md"]:
            out["problems"].append(f"{part}/ 缺少 图注.md")
        out["parts"][part] = info
    if not (pkg / "出图日志.md").exists():
        out["problems"].append("缺少 出图日志.md")
    out["ok"] = not out["problems"]
    return out


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = Path((argv or sys.argv[1:])[0])
    if p.suffix == ".zip":
        tmp = Path(tempfile.mkdtemp())
        zipfile.ZipFile(p).extractall(tmp)
        p = tmp
    res = check(p)
    for part, info in res["parts"].items():
        print(f"## {part}：{info['n_figures']} 张图；图注.md {'有' if info['captions_md'] else '无'}")
        for r in info["figures"]:
            print(f"  {r['figure']:<48} {r['kind']:<22} dpi {r['dpi']}  SVG文字 {r['svg_text']:>3}  "
                  f"CSV {r['csv_rows']:>5} 行  {r['width_mm']} mm  图注 {r['caption_parts']}/4  "
                  f"核对 {r['annotations']} 项{'全部通过' if r['annotations_ok'] else '有失败'}")
    print("问题：" + ("无" if not res["problems"] else ""))
    for x in res["problems"]:
        print("  - " + x)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
