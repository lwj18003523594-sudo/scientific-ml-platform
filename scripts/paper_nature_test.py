# -*- coding: utf-8 -*-
"""V1.11 论文图 Nature 规范 + 模块 K（学习过程）回归（SYNTHETIC：演示数据，仅验证软件行为）

覆盖：
  1. 论文图字体 = Arial 无衬线（中文回退无衬线黑体），不含可变字重的思源黑体 / 黑体；
  2. 单位排版 uA/cm^2 → μA/cm²、degC → °C；
  3. nature_finalize 把写死的字号 / 散点大小收敛到规范，去掉上 / 右轴线；
  4. 模块 K 生成 K0–K3（PNG 600 dpi + 可编辑 SVG + 数据 CSV + 元数据），无跳过；
  5. 中文 SHAP 图不残留英文 High / Low / SHAP value；
  6. 论文标签不出现 pred_ 原始列名。
训练与导出全部写入临时目录，不覆盖 models/ 与 outputs/ 中的用户文件。
用法：python scripts/paper_nature_test.py
"""
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.config import load_schema
from src.data_utils import load_table
from src.model_chain import train_chain_full
from src.paper_labels import paper_label
from src.paper_output import PaperExporter
from src import paper_style as pst

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


# 1. 字体
pst.apply_paper_style("zh")
fam = list(plt.rcParams["font.family"])
check("1. 论文图字体链以无衬线开头（Arial 已安装时为 Arial）",
      bool(fam) and (fam[0] == "Arial" or "Arial" not in pst._installed(["Arial"])), str(fam[:3]))
check("1b. 不使用可变字重思源黑体 / 无粗体的黑体", "Noto Sans SC" not in pst.CJK_SANS
      and "SimHei" not in pst.CJK_SANS)
check("1c. SVG 文字可编辑、PDF 嵌入 TrueType", plt.rcParams["svg.fonttype"] == "none"
      and plt.rcParams["pdf.fonttype"] == 42)

# 2. 单位
check("2. 单位排版", pst.pretty_unit("uA/cm^2") == "μA/cm²" and pst.pretty_unit("degC") == "°C"
      and pst.pretty_unit("mm^3/N/m") == "mm³/N/m" and pst.pretty_unit("L/min") == "L/min",
      f"{pst.pretty_unit('uA/cm^2')} {pst.pretty_unit('degC')}")

# 3. nature_finalize
fig, ax = plt.subplots()
sc = ax.scatter([1, 2], [1, 2], s=40)
ax.set_title("t", fontsize=14)
lab = ax.text(0.5, 0.5, "x", fontsize=11)
pst.nature_finalize(fig)
check("3. 字号收敛到 ≤ 8 pt、散点缩小、上 / 右轴线隐藏",
      ax.title.get_fontsize() == pst.FONT_TITLE and lab.get_fontsize() <= 8
      and max(sc.get_sizes()) == 20 and not ax.spines["top"].get_visible()
      and not ax.spines["right"].get_visible())
check("3b. 幂等（重复调用不再缩小散点）",
      pst.nature_finalize(fig) is fig and max(sc.get_sizes()) == 20)
plt.close(fig)

# 6. 标签
from src.paper_labels import PAPER_LABELS
_known = next(iter(PAPER_LABELS))
lbl_zh, lbl_en = paper_label(f"pred_{_known}", "zh"), paper_label(f"pred_{_known}", "en")
check("6. pred_ 列显示为「（预测）/ Predicted」", "pred_" not in lbl_zh + lbl_en, f"{lbl_zh} | {lbl_en}")

# 4–5. 训练 + 导出（临时目录）
with tempfile.TemporaryDirectory(prefix="dap_nature_") as tmp:
    tmp = Path(tmp)
    schema = load_schema()
    df = load_table(ROOT / "data" / "demo" / "DEMO_双阳极喷涂数据.xlsx")
    print("== 训练（n_splits=3，写入临时目录）==")
    bundle = train_chain_full(df, schema, tmp / "chain.joblib", n_splits=3)
    ex = PaperExporter(df, schema, bundle, lang="zh", formats=("png_svg",), demo=True,
                       run_dir=tmp / "run_zh", mode_id="dual_anode")
    paths, skipped = ex.module_k_learning()
    figs = ex.run_dir / "figures"
    names = [p.name for p in figs.glob("*.png")]
    for code in ("K0", "K1", "K2", "K3"):
        check(f"4. {code} 已生成（PNG + SVG）",
              any(f"Fig_{code}_" in n for n in names)
              and any(f"Fig_{code}_" in p.name for p in figs.glob("*.svg")))
    check("4b. K 模块无跳过", not skipped, str(skipped))
    check("4c. K 数据表与元数据随图导出",
          any("Data_K" in Path(p).name for p in paths) and len(list((ex.run_dir / "metadata").glob("*Fig_K*.json"))) >= 4)
    k0 = next(figs.glob("*Fig_K0_*.png"), None)
    dpi = Image.open(k0).info.get("dpi", (0, 0))[0] if k0 else 0
    check("4d. PNG 600 dpi", round(dpi) == 600, str(dpi))
    k0_svg = next(figs.glob("*Fig_K0_*.svg"), None)
    svg = k0_svg.read_text(encoding="utf-8") if k0_svg else ""
    sizes = [float(s) for s in re.findall(r"font-size:\s*([\d.]+)px", svg)]
    check("4e. SVG 文字为可编辑 <text>，字号 ≤ 8 pt（≈ 10.7 px）",
          "<text" in svg and sizes and max(sizes) <= 10.7, f"max {max(sizes) if sizes else None}")

    s1 = list(bundle["stage1_models"])[0]
    ex.fig_c_shap_summary("stage1", s1)
    shap_svg = next(figs.glob("*SHAP_Summary*.svg"), None)
    txt = " ".join(re.findall(r">([^<>]+)</text>", shap_svg.read_text(encoding="utf-8"))) if shap_svg else ""
    check("5. 中文 SHAP 图无英文 High / Low / SHAP value 残留",
          bool(shap_svg) and not re.search(r"\b(High|Low)\b|SHAP value", txt), txt[:120])

    s3 = ex.metrics["stage3"]
    ex.fig_parity("stage3", max(s3, key=lambda t: s3[t]["R2"]))
    all_txt = " ".join(p.read_text(encoding="utf-8") for p in figs.glob("*.svg"))
    check("2b. 导出图中不残留 uA / ^2 / degC 原始单位写法",
          not re.search(r"uA/|\^2|degC", all_txt))

print(f"\n== 结果：{'全部通过' if not failures else f'{len(failures)} 项失败'} ==")
sys.exit(1 if failures else 0)
