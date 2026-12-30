# -*- coding: utf-8 -*-
"""按 PINN 网络设计文件画网络结构图（V3.2，01_过程图 P5）。

结构图只取决于网络设计，不依赖训练结果，因此可以在没有训练任何 PINN 的情况下单独生成：
  python scripts/draw_pinn_architecture.py --design config/pinn/example_jet_field.yaml --out <输出目录> [--lang en]
输出与结果包中其他图相同的一套文件：600 dpi PNG、可编辑 SVG、PDF、CSV（节点 / 连线 / 损失项坐标）、JSON（四段图注），
另加一份 PlotNeuralNet 风格的 TikZ 源文件（.tex，坐标与 SVG 相同）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from src import paper_v3 as PV
    from src import process_figures as PF
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--design", required=True, help="PINN 设计 YAML（格式见 config/pinn/example_jet_field.yaml）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    ap.add_argument("--preset", default="nature", choices=["nature", "surface"])
    a = ap.parse_args(argv)
    design = PF.load_pinn_design(a.design)
    fw = PV.FigureWriter(Path(a.out), a.preset, {"design": str(a.design)}, False, [], lang=a.lang,
                         names=PV.Names(a.lang))
    md = PF.draw_pinn_architecture(fw, design, source=design.get("source") or str(a.design))
    print(f"已生成：{Path(a.out) / md['figure_id']}.png / .svg / .pdf / .csv / .json / .tex；"
          f"样式自检 {'通过' if md['s8']['passed'] else '未通过'}")
    return md


if __name__ == "__main__":
    main()
