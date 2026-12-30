# -*- coding: utf-8 -*-
"""主种子派生（规范第 4.2 节，缺陷 D13）。

一次运行一个主种子；划分种子、每个（模型, 折）的模型种子都由
``numpy.random.SeedSequence`` 按「用途字符串」确定性派生，并全部记录。
兼容协议 compat_v21 不走这里（保持 V2.1 的 42）。
"""
from __future__ import annotations

import hashlib

import numpy as np


def _key(purpose: str) -> int:
    return int.from_bytes(hashlib.sha256(purpose.encode("utf-8")).digest()[:8], "little")


def derive(master_seed: int, *purpose) -> int:
    """确定性派生一个 32 位种子；同一 (主种子, 用途) 永远得到同一值。"""
    tag = "/".join(str(p) for p in purpose)
    ss = np.random.SeedSequence([int(master_seed) & 0xFFFFFFFF, _key(tag)])
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


class SeedLog:
    """记录本次运行派生过的全部种子（写入运行清单）。"""

    def __init__(self, master_seed: int):
        self.master_seed = int(master_seed)
        self.derived: dict[str, int] = {}

    def __call__(self, *purpose) -> int:
        tag = "/".join(str(p) for p in purpose)
        if tag not in self.derived:
            self.derived[tag] = derive(self.master_seed, *purpose)
        return self.derived[tag]

    def to_dict(self) -> dict:
        return {"master_seed": self.master_seed, "derived": dict(self.derived)}
