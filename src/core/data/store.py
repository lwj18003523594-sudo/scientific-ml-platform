# -*- coding: utf-8 -*-
"""不可变数据集版本库（规范第 3.1 节）：Parquet 存储，创建后只读。

删行、改值、追加回填都生成新数据集，记录 parent_id 与变更说明；原始文件永不改动。
"""
from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .io import dataset_hash


@dataclass
class DatasetRecord:
    id: str
    content_sha256: str
    file_sha256: str | None
    parent_id: str | None
    is_demo: bool
    n_rows: int
    n_cols: int
    note: str
    path: str


def _parquet_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype == object:
            vals = out[c].dropna()
            if len(vals) and not all(isinstance(v, str) for v in vals):
                out[c] = out[c].map(lambda v: v if pd.isna(v) else str(v))
    out.columns = [str(c) for c in out.columns]
    return out


class DatasetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, df: pd.DataFrame, *, file_sha256: str | None = None, parent_id: str | None = None,
            is_demo: bool = False, note: str = "", changes: list | None = None) -> DatasetRecord:
        h = dataset_hash(df)
        ds_id = "ds_" + h[:12]
        d = self.root / ds_id
        meta_p = d / "meta.json"
        if meta_p.exists():          # 同内容 = 同版本（幂等）
            return self.record(ds_id)
        d.mkdir(parents=True, exist_ok=True)
        pq = d / "data.parquet"
        _parquet_safe(df).to_parquet(pq, index=True)
        meta = {"id": ds_id, "content_sha256": h, "file_sha256": file_sha256,
                "parent_id": parent_id, "is_demo": bool(is_demo), "n_rows": int(len(df)),
                "n_cols": int(df.shape[1]), "note": note, "changes": changes or [],
                "columns": [str(c) for c in df.columns],
                "dtypes": {str(c): str(t) for c, t in df.dtypes.items()}}
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        for f in (pq, meta_p):
            os.chmod(f, stat.S_IREAD)            # 只读
        return self.record(ds_id)

    def record(self, ds_id: str) -> DatasetRecord:
        meta = json.loads((self.root / ds_id / "meta.json").read_text(encoding="utf-8"))
        return DatasetRecord(id=meta["id"], content_sha256=meta["content_sha256"],
                             file_sha256=meta.get("file_sha256"), parent_id=meta.get("parent_id"),
                             is_demo=bool(meta.get("is_demo")), n_rows=meta["n_rows"],
                             n_cols=meta["n_cols"], note=meta.get("note", ""),
                             path=str(self.root / ds_id / "data.parquet"))

    def meta(self, ds_id: str) -> dict:
        return json.loads((self.root / ds_id / "meta.json").read_text(encoding="utf-8"))

    def load(self, ds_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.root / ds_id / "data.parquet")

    def exists(self, ds_id: str) -> bool:
        return (self.root / ds_id / "meta.json").exists()
