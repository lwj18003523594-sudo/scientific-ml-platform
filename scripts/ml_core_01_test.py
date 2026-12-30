# -*- coding: utf-8 -*-
"""ML-CORE-01 回归测试：批次数少（2–3 个）时层内 OOF 也必须按批次隔离

背景：V1.9–V2.1 中 _fit_one_oof / _fit_one_classif_oof 只在批次数 >= 4 时才按批次分组，
而外层 cross_validate_chain 在 >= 2 个批次时就分组。2–3 个批次时层内 OOF 按行随机划分，
同一批次的重复样本可同时出现在训练折与验证折，下游层学到偏乐观的级联特征。

验证内容：
1. 3 个批次（每批 6 个强相关样本）时，回归 OOF 使用 GroupKFold，且每一折
   训练集与验证集没有共同批次；
2. 2 个批次时同样分组；
3. 批次标签为整数与字符串两种口径结果一致（标签统一转为字符串）；
4. 分类 OOF（Stage 1.5 路径）同样分组；
5. 没有批次列时仍退回 KFold（行为不变）。

修复前第 1、2、4 项必须失败，修复后全部通过。
用法：python scripts/ml_core_01_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

import src.model_chain as mc

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        failures.append(name)


_seen = []
_OrigGKF = mc.GroupKFold


class _SpyGroupKFold(_OrigGKF):
    def split(self, X, y=None, groups=None):
        g = np.asarray(groups)
        for tr, va in super().split(X, y, groups):
            _seen.append(sorted(set(g[tr]) & set(g[va])))
            yield tr, va


def _data(n_batches, per=6, seed=0):
    rng = np.random.default_rng(seed)
    lv = np.repeat(np.arange(n_batches, dtype=float), per)
    X = pd.DataFrame({"x1": lv + rng.normal(0, 0.01, lv.size),
                      "x2": rng.normal(0, 1, lv.size)})
    y = pd.Series(10.0 * lv + rng.normal(0, 0.1, lv.size))
    g = pd.Series(np.repeat(np.arange(1, n_batches + 1), per))
    return X, y, g


def _run(fn, *args, **kw):
    _seen.clear()
    out = fn(*args, **kw)
    return out, list(_seen)


mc.GroupKFold = _SpyGroupKFold
try:
    # 1. 三个批次，整数标签
    X, y, g = _data(3)
    _, seen = _run(mc._fit_one_oof, X, y, groups=g, seed=42)
    check("1. 3 个批次：回归 OOF 按批次分组", len(seen) == 3, f"折数={len(seen)}")
    check("1b. 3 个批次：每折训练/验证无共同批次", bool(seen) and all(not s for s in seen), str(seen))

    # 2. 两个批次
    X2, y2, g2 = _data(2)
    _, seen2 = _run(mc._fit_one_oof, X2, y2, groups=g2, seed=42)
    check("2. 2 个批次：回归 OOF 按批次分组且无共同批次",
          len(seen2) == 2 and all(not s for s in seen2), str(seen2))

    # 3. 整数与字符串标签口径一致
    (_, oof_int, _), _ = _run(mc._fit_one_oof, X, y, groups=g, seed=42)
    (_, oof_str, _), _ = _run(mc._fit_one_oof, X, y, groups=g.map(lambda v: f"B{v:02d}"), seed=42)
    check("3. 整数 / 字符串批次标签的 OOF 一致",
          np.allclose(oof_int.values, oof_str.values, equal_nan=True))

    # 4. 分类路径
    yc = pd.Series(np.where(y > 10, "hi", "lo"))
    _, seen_c = _run(mc._fit_one_classif_oof, X, yc, groups=g, seed=42)
    check("4. 3 个批次：分类 OOF 按批次分组且无共同批次",
          len(seen_c) == 3 and all(not s for s in seen_c), str(seen_c))

    # 5. 无批次列时行为不变
    _, seen5 = _run(mc._fit_one_oof, X, y, groups=None, seed=42)
    check("5. 无批次：不使用 GroupKFold（退回 KFold）", len(seen5) == 0)
finally:
    mc.GroupKFold = _OrigGKF

print()
if failures:
    print(f"ML-CORE-01 测试未通过：{len(failures)} 项")
    sys.exit(1)
print("ML-CORE-01 测试全部通过")
