# -*- coding: utf-8 -*-
"""测试用构造数据（固定种子）。``python tests/synth.py`` 把全部数据写入 tests/data/。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"


def condition_effect(seed=1):
    """A2：40 个条件 × 5 次重复；条件效应无法由输入解释。"""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (40, 4))
    effect = rng.normal(0, 3, 40)                    # 与输入无关的条件效应
    rows = []
    for i in range(40):
        for r in range(5):
            rows.append({**{f"x{j}": X[i, j] for j in range(4)}, "batch_id": f"C{i:02d}",
                         "y": effect[i] + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def batch_offset(seed=2):
    """A3：20 批次 × 3 样品，批次间有大的随机偏移。"""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(20):
        off = rng.normal(0, 5)
        for s in range(3):
            x = rng.uniform(0, 1, 3)
            rows.append({"x0": x[0], "x1": x[1], "x2": x[2], "batch_id": f"B{b:02d}",
                         "y": 2 * x[0] + off + rng.normal(0, 0.2)})
    return pd.DataFrame(rows)


def linear(n=60, seed=3, noise=0.3, groups=None):
    """A8：线性数据。"""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, 4))
    y = 3 * X[:, 0] - 2 * X[:, 1] + 0.5 * X[:, 2] + rng.normal(0, noise, n)
    df = pd.DataFrame(X, columns=[f"x{j}" for j in range(4)])
    df["y"] = y
    if groups:
        df["batch_id"] = [f"G{i % groups:02d}" for i in range(n)]
    return df


def pure_noise(n=60, seed=4):
    """A7：纯噪声。"""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0, 1, (n, 5)), columns=[f"x{j}" for j in range(5)])
    df["y"] = rng.normal(0, 1, n)
    df["batch_id"] = [f"B{i:02d}" for i in range(n)]
    return df


def one_feature(n=200, seed=5):
    """A14：只有一个特征真实起作用。"""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.uniform(-1, 1, (n, 5)), columns=[f"x{j}" for j in range(5)])
    # 噪声足够大，使 |r(x2, y)| ≈ 0.92 < 0.98，不触发 R2 泄漏门（否则 x2 会被当作泄漏特征剔除）
    df["y"] = 4 * df["x2"] + rng.normal(0, 1.0, n)
    df["batch_id"] = [f"B{i:03d}" for i in range(n)]
    return df


def hetero(n_train=400, n_test=4000, seed=6):
    """A11：异方差数据（噪声随 x 增大）。"""
    rng = np.random.default_rng(seed)

    def make(n):
        x = rng.uniform(0, 1, n)
        sd = 0.05 + 0.6 * x ** 2
        y = np.sin(3 * x) + rng.normal(0, sd)
        return pd.DataFrame({"x": x, "y": y, "sd": sd})
    return make(n_train), make(n_test)


def correlated(n=300, seed=7):
    """A13：两个强相关特征 + 一个类别特征。"""
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    b = a + rng.normal(0, 0.05, n)
    cat = rng.choice(["Al", "Cu"], n)
    return pd.DataFrame({"a": a, "b": b, "cat": cat})


def few_batches(n_batches=5, per=4, seed=8):
    """A9 / A10：给定批次数。"""
    rng = np.random.default_rng(seed)
    rows = []
    for b in range(n_batches):
        for s in range(per):
            x = rng.normal(0, 1, 3)
            rows.append({"x0": x[0], "x1": x[1], "x2": x[2], "batch_id": f"B{b:02d}",
                         "y": x[0] + 0.5 * x[1] + rng.normal(0, 0.3)})
    return pd.DataFrame(rows)


def leak(seed=9, n=60):
    """A16：目标的换算列；目标 = f1 + f2 精确成立。"""
    rng = np.random.default_rng(seed)
    f1, f2, f3 = rng.normal(10, 2, n), rng.normal(5, 1, n), rng.normal(0, 1, n)
    y = f1 + f2
    conv = pd.DataFrame({"f1": f1, "f3": f3, "y_K": y + 273.15, "y": y,
                         "batch_id": [f"B{i:02d}" for i in range(n)]})
    exact = pd.DataFrame({"f1": f1, "f2": f2, "y": y, "batch_id": [f"B{i:02d}" for i in range(n)]})
    return conv, exact


def collinear(n=60, seed=10):
    """E6：强共线数据。"""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n)
    df = pd.DataFrame({f"x{j}": z + rng.normal(0, 0.01, n) for j in range(5)})
    df["y"] = z + rng.normal(0, 0.1, n)
    df["batch_id"] = [f"B{i:02d}" for i in range(n)]
    return df


def categorical_heavy(n=80, seed=11):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"c1": rng.choice(list("ABCDE"), n), "c2": rng.choice(list("XYZ"), n),
                       "c3": rng.choice(["p", "q"], n), "x0": rng.normal(0, 1, n)})
    df["y"] = df["c1"].map({"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}) + df["x0"] + rng.normal(0, 0.2, n)
    df["batch_id"] = [f"B{i:02d}" for i in range(n)]
    return df


def missing_heavy(n=80, seed=12):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(0, 1, (n, 4)), columns=[f"x{j}" for j in range(4)])
    df["y"] = df["x0"] - df["x1"] + rng.normal(0, 0.2, n)
    mask = rng.uniform(0, 1, df[["x0", "x1", "x2", "x3"]].shape) < 0.2
    df[["x0", "x1", "x2", "x3"]] = df[["x0", "x1", "x2", "x3"]].mask(mask)
    df["batch_id"] = [f"B{i:02d}" for i in range(n)]
    return df


def dirty_table():
    """E2：合并单元格、「约 200」、「<0.1」、全角数字、Al / al / 铝、重复行、表头单位与数值不符。"""
    rows = []
    for i in range(24):
        rows.append({"batch_id": f"B{i // 3:02d}" if i % 3 == 0 else None,   # 合并单元格：只有首行有批次号
                     "material": ["Al", "al", "铝", "Cu"][i % 4],
                     "power_kW": 30 + i, "thickness_mm": 0.05 + 0.004 * i,   # mm 列取值 0.05–0.15
                     "hardness_HV": 500 + 10 * i, "impurity_pct": 1.0 + 0.01 * i})
    df = pd.DataFrame(rows)
    df["hardness_HV"] = df["hardness_HV"].astype(object)
    df["impurity_pct"] = df["impurity_pct"].astype(object)
    df.loc[2, "hardness_HV"] = "约 200"
    df.loc[5, "impurity_pct"] = "<0.1"
    df.loc[7, "hardness_HV"] = "５６０"
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True)       # 重复行
    return df


def two_sources(seed=13, n=40):
    """E4：两个来源，其中一个整体偏移 +200 °C。"""
    rng = np.random.default_rng(seed)
    x = rng.uniform(300, 600, n)
    d = rng.uniform(50, 150, n)
    y = 2000 + 1.2 * x - 2 * d + rng.normal(0, 15, n)
    src = np.where(np.arange(n) < n // 2, "paperA", "paperB")
    y = y + np.where(src == "paperB", 200, 0)
    return pd.DataFrame({"current_A": x, "distance_mm": d, "particle_temperature_C": y, "source_id": src})


def write_all():
    DATA.mkdir(exist_ok=True)
    frames = {"A2_condition_effect": condition_effect(), "A3_batch_offset": batch_offset(),
              "A8_linear": linear(groups=60), "A7_noise": pure_noise(), "A14_one_feature": one_feature(),
              "A13_correlated": correlated(), "A9_five_batches": few_batches(5), "A10_ten_batches": few_batches(10),
              "E6_collinear": collinear(), "E6_categorical": categorical_heavy(), "E6_missing": missing_heavy(),
              "E2_dirty": dirty_table(), "E4_two_sources": two_sources()}
    tr, te = hetero()
    frames["A11_train"], frames["A11_test"] = tr, te
    c, e = leak()
    frames["A16_conv"], frames["A16_exact"] = c, e
    for k, v in frames.items():
        v.to_csv(DATA / f"{k}.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    write_all()
