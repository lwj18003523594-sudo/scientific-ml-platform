# -*- coding: utf-8 -*-
"""OutputGate —— 平台所有「模型推断类」输出的最后一道物理关。

任何要离开平台的模型数值（预测页结果、Pareto 推荐方案、验证任务单、论文图表数据表）
都应经过 release()：
  - 物理边界内        → 放行，证据标签「模型推断｜物理边界内」
  - 小幅越界已投影    → 放行，标签注明原值与投影（不得当作实测值）
  - 软约束异常        → 放行但标注「需复核」
  - 违反硬约束/大幅越界 → 拦截，进入 gate.blocked，不出现在发布表中
与平台三源证据分级一致：模型输出永远是「模型推断」，物理关只决定它能否被发布。
"""
import pandas as pd

from .engine import (PhysicsGuard, ROW_OK, ROW_FLAGGED, ROW_PROJECTED, ROW_REJECTED,
                     ROW_STATUS_ZH)

EVIDENCE_LABEL = {
    ROW_OK: "模型推断｜物理边界内",
    ROW_FLAGGED: "模型推断｜软约束异常·需复核",
    ROW_PROJECTED: "模型推断｜已投影回物理边界",
    ROW_REJECTED: "已拦截｜违反物理硬约束",
}


class OutputGate:
    def __init__(self, guard: PhysicsGuard):
        self.guard = guard
        self.blocked = pd.DataFrame()
        self.last_report = None

    def release(self, table, *, prefix="pred_", keep_blocked=False):
        """table：输入列 + 预测列（可带 pred_ 前缀）。返回可发布表（附物理状态与证据标签）。"""
        frame = table.copy()
        ren = {c: c[len(prefix):] for c in frame.columns
               if prefix and c.startswith(prefix) and c[len(prefix):] not in frame.columns}
        frame = frame.rename(columns=ren)
        guarded, status, notes, adj, rep = self.guard.guard_frame(frame, source="model")
        out = table.copy()
        back = {v: k for k, v in ren.items()}
        for c in guarded.columns:
            tgt = back.get(c, c)
            if tgt in out.columns:
                out[tgt] = guarded[c]
        out["物理边界状态"] = status.map(ROW_STATUS_ZH)
        out["物理审查说明"] = notes
        out["证据标签"] = status.map(EVIDENCE_LABEL)
        out["物理规则版本"] = self.guard.version
        self.last_report = rep
        self.adjustments = adj
        rejected = status == ROW_REJECTED
        self.blocked = out.loc[rejected].copy()
        return out if keep_blocked else out.loc[~rejected].copy()

    def assert_clean(self, table, *, prefix="pred_"):
        """导出前断言：存在任何被拦截行即抛错（用于论文/报告导出等「不得含越界值」的出口）。"""
        self.release(table, prefix=prefix, keep_blocked=True)
        if len(self.blocked):
            raise ValueError(f"导出被物理关阻止：{len(self.blocked)} 行违反物理硬约束"
                             f"（规则版本 {self.guard.version}）")
        return True
