# -*- coding: utf-8 -*-
"""S1 导入与指纹（规范第 3.1 节）。

- CSV 依次尝试 UTF-8（含 BOM）、GBK；Excel 读全部工作表。
- 多工作表：说明类工作表当元数据，数据工作表各自独立，**绝不自动合并**（沿用 quick_analysis）。
- ``file_sha256`` = 原始字节哈希；``dataset_hash`` 沿用 V2.1 定义 sha256(df.to_csv(index=True))。
"""
from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

_NOTE_SHEET = re.compile(r"(说明|readme|read_me|字段|字典|公式|notes?|about|答案|清单|template|info)", re.I)


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dataset_hash(df: pd.DataFrame) -> str:
    """V2.1 口径的数据集哈希（保证旧模型 manifest 仍能对上）。"""
    return hashlib.sha256(df.to_csv(index=True).encode("utf-8")).hexdigest()


def dataset_id(df: pd.DataFrame) -> str:
    return "ds_" + dataset_hash(df)[:12]


@dataclass
class ImportResult:
    path: str
    file_sha256: str
    sheets: dict = field(default_factory=dict)      # 数据工作表名 → DataFrame
    notes: dict = field(default_factory=dict)       # 说明类工作表名 → DataFrame
    encoding: str | None = None
    chosen: str | None = None                       # 默认数据工作表

    @property
    def frame(self) -> pd.DataFrame:
        return self.sheets[self.chosen]


def _read_csv_bytes(raw: bytes):
    for enc in ("utf-8-sig", "gbk"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, float_precision="round_trip"), enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError("E-DATA-001：CSV 既不是 UTF-8 也不是 GBK 编码，无法读取。"
                     "请用 Excel「另存为 CSV UTF-8」后重试。")


def classify_sheet(name: str, df: pd.DataFrame) -> str:
    """'data' 或 'note'。规则：名字像说明，或列数 ≤ 3 且多为文本 → note。"""
    if name == "Experiments":
        return "data"
    if _NOTE_SHEET.search(str(name)):
        return "note"
    if df.shape[1] <= 3 and df.select_dtypes("number").shape[1] == 0:
        return "note"
    if df.empty:
        return "note"
    return "data"


def load_file(path: str | Path | None = None, *, data: bytes | None = None,
              name: str | None = None, sheet: str | None = None) -> ImportResult:
    """读取 CSV / Excel / Parquet。返回 ImportResult（多工作表不合并）。"""
    if data is None:
        p = Path(path)
        data = p.read_bytes()
        name = name or p.name
    name = name or "upload"
    res = ImportResult(path=str(path or name), file_sha256=file_sha256(data))
    suffix = Path(name).suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        book = pd.read_excel(io.BytesIO(data), sheet_name=None)
        for sname, df in book.items():
            (res.sheets if classify_sheet(sname, df) == "data" else res.notes)[sname] = df
        if not res.sheets:
            raise ValueError("E-DATA-002：工作簿中没有可识别的数据工作表。")
        if sheet and sheet in res.sheets:
            res.chosen = sheet
        elif "Experiments" in res.sheets:
            res.chosen = "Experiments"
        else:
            res.chosen = next(iter(res.sheets))
    elif suffix in (".parquet", ".pq"):
        df = pd.read_parquet(io.BytesIO(data))
        res.encoding = "parquet"
        res.sheets["data"] = df
        res.chosen = "data"
    else:
        df, enc = _read_csv_bytes(data)
        res.encoding = enc
        res.sheets["data"] = df
        res.chosen = "data"
    return res


def read_pasted(text: str) -> pd.DataFrame:
    """粘贴的表格（制表符或逗号分隔）。"""
    sep = "\t" if "\t" in text.splitlines()[0] else ","
    return pd.read_csv(io.StringIO(text), sep=sep)
