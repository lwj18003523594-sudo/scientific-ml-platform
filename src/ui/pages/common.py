# -*- coding: utf-8 -*-
"""页面共用：工作区、账本、本机偏好、运行结果读取。界面只读写任务表与账本，不创建子进程（缺陷 D14）。

V3.1：交互提速。V3.0 每次刷新都会新建 Workspace（含 mkdir）与 Ledger（新开 SQLite 连接、跑迁移检查且从不关闭），
一次点击要开十几个连接；结果 JSON 经 st.cache_data 每次深拷贝；一键分析的体检、提问两步每点一下都重读 Excel、
重跑数据体检。这里统一改为进程内复用，缓存键带文件的修改时间与大小（账本带 inode），文件一变自动失效。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from pathlib import Path

import streamlit as st
import yaml

from src.core.domain_config import load_domain
from src.core.workspace import Workspace   # V3.1：轻量模块，首屏不必等 scikit-learn

ROOT = Path(__file__).resolve().parents[3]
ACC_DIR = ROOT / "data" / "acceptance"

# ---------------------------------------------------------------- 进程内缓存
_LOCK = threading.RLock()
_MEMO: "OrderedDict[tuple, object]" = OrderedDict()
_MEMO_MAX = 256
_WS: dict = {}
_LEDGERS: dict = {}


def memo(key: tuple, fn):
    """线程安全的小型 LRU：命中直接返回同一对象（调用方只读，不得修改）。"""
    with _LOCK:
        if key in _MEMO:
            _MEMO.move_to_end(key)
            return _MEMO[key]
    val = fn()
    with _LOCK:
        _MEMO[key] = val
        _MEMO.move_to_end(key)
        while len(_MEMO) > _MEMO_MAX:
            _MEMO.popitem(last=False)
    return val


def file_sig(p) -> tuple | None:
    """文件签名（修改时间、大小）：内容变了签名就变。文件不存在返回 None。"""
    try:
        s = os.stat(p)
    except (OSError, TypeError, ValueError):
        return None
    return (s.st_mtime_ns, s.st_size)


def _ws_root() -> str:
    return str(Path(os.environ.get("MLP_WORKSPACE") or ROOT))


def workspace() -> Workspace:
    """同一工作区在进程内只构造一次（构造时会建目录）；切换 MLP_WORKSPACE 后自动换新。"""
    root = _ws_root()
    with _LOCK:
        ws = _WS.get(root)
        if ws is None or not ws.runs.exists():
            ws = _WS[root] = Workspace(root)
        return ws


def _ino(p) -> int | None:
    try:
        return os.stat(p).st_ino
    except OSError:
        return None


def ledger():
    """账本连接按进程复用（Ledger 自带锁，可跨线程）。账本文件被替换（如恢复备份）后自动重连。"""
    ws = workspace()
    p = ws.ledger_path
    ino = _ino(p)
    with _LOCK:
        hit = _LEDGERS.get(str(p))
        if hit and ino is not None and hit[0] == ino:
            return hit[1]
        led = ws.ledger()
        if hit:
            try:
                hit[1].close()
            except Exception:  # noqa: BLE001
                pass
        _LEDGERS[str(p)] = (_ino(p), led)
        return led


# ---------------------------------------------------------------- 本机偏好（只存在本机）
def _ui_state() -> Path:
    """偏好文件放在工作区里（与账本同处，只存在本机）；不写进 config/，也不会被测试写到仓库里。"""
    return workspace().root / "ui.local.yaml"


def prefs() -> dict:
    p = _ui_state()
    sig = file_sig(p)
    if sig is None:
        return {}

    def _read():
        try:
            return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001
            return {}
    return dict(memo(("prefs", str(p), sig), _read))


def save_prefs(**kw) -> None:
    d = prefs()
    if all(d.get(k) == v for k, v in kw.items()):
        return
    d.update(kw)
    try:
        p = _ui_state()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    except OSError:
        pass


# ---------------------------------------------------------------- 数据
def store_upload(name: str, data: bytes) -> Path:
    up = workspace().root / "data" / "uploads"
    up.mkdir(parents=True, exist_ok=True)
    p = up / f"{hashlib.sha256(data).hexdigest()[:16]}_{Path(name).name}"
    if not p.exists():
        p.write_bytes(data)
    return p


def store_uploaded_file(up) -> Path:
    """上传控件里的文件只在第一次出现时计算哈希、落盘；之后每次刷新直接复用路径。"""
    key = f"_upload_path_{getattr(up, 'file_id', '')}_{up.name}_{getattr(up, 'size', '')}"
    p = st.session_state.get(key)
    if p and Path(p).exists():
        return Path(p)
    p = store_upload(up.name, up.getvalue())
    st.session_state[key] = str(p)
    return p


def load_import(path):
    """读入 CSV / Excel（按文件签名缓存：同一文件在一键分析各步之间只解析一次）。"""
    from src.core.data.io import load_file
    return memo(("import", str(path), file_sig(path)), lambda: load_file(path))


def load_sheet(path, sheet=None):
    """返回 (ImportResult, 选中的表名, 表的副本)。副本让调用方可以放心修改。"""
    imp = load_import(path)
    s = sheet if sheet in imp.sheets else imp.chosen
    return imp, s, imp.sheets[s].copy()


def infer_roles_cached(path, sheet, df, domain_name: str) -> dict:
    from src.core.data.roles import infer_roles
    dom = load_domain(domain_name)
    return dict(memo(("roles", str(path), file_sig(path), sheet, domain_name),
                     lambda: infer_roles(df, dom.roles_hint())))


def doctor_report(path, sheet, df, roles: dict, domain_name: str, with_guard: bool = True):
    """数据体检结果按（文件签名、表、角色、领域）缓存：拨开关、改选项不再重跑体检。"""
    from src.core.data import doctor as DOC
    key = ("doctor", str(path), file_sig(path), sheet, domain_name, with_guard,
           json.dumps(roles, ensure_ascii=False, sort_keys=True, default=str))

    def _run():
        dom = load_domain(domain_name)
        guard = None
        if with_guard:
            try:
                guard = dom.guard()
            except Exception:  # noqa: BLE001
                guard = None
        return DOC.examine(df, roles, bounds=dom.bounds, guard=guard, require_batch=dom.require_batch,
                           units=dom.units)
    return memo(key, _run)


def acceptance_files() -> list:
    if not ACC_DIR.exists():
        return []
    return sorted(p.name for p in ACC_DIR.iterdir()
                  if p.suffix in (".csv", ".xlsx") and not p.name.startswith("C_通用_32行_标准"))


def demo_file() -> Path | None:
    """首页「先用示例数据看看」用的合成数据；示例数据被删掉时返回 None（不再抛 StopIteration）。"""
    return next(iter(sorted(ACC_DIR.glob("C_通用_32行_APS*.csv"))), None) if ACC_DIR.exists() else None


def guess_domain(cols) -> str:
    col_set = set(cols)
    if "batch_id" not in col_set:
        return "generic"
    try:
        if "anode1_current_A" in col_set or "anode2_current_A" in col_set:
            d_dap = load_domain("dapjet")
            if len(col_set & set(d_dap.column_roles)) / max(len(col_set), 1) >= 0.6:
                return "dapjet"
        if "arc_current_A" in col_set:
            d_aps = load_domain("aps")
            if len(col_set & set(d_aps.column_roles)) / max(len(col_set), 1) >= 0.6:
                return "aps"
        d = load_domain("dapjet")
        share = len(col_set & set(d.column_roles)) / max(len(col_set), 1)
        return "dapjet" if share >= 0.6 else "generic"
    except Exception:  # noqa: BLE001
        return "generic"


def excel_row(i) -> int:
    from src.core.data.doctor import _excel_row
    return _excel_row(i)


# ---------------------------------------------------------------- 运行结果
def runs(limit: int = 50) -> list:
    try:
        return ledger().q("SELECT id, dataset_id, mode, created_at FROM runs ORDER BY created_at DESC LIMIT ?",
                          (limit,))
    except Exception:  # noqa: BLE001
        return []


def finished_runs(limit: int = 50) -> list:
    """已完成（有 results.json 且内容非空）的运行，最新的在前。"""
    out = []
    for r in runs(limit * 2):
        res, _ = read_run(r["id"])
        if res:
            out.append(r)
        if len(out) >= limit:
            break
    return out


def _read_json(path: Path):
    """按文件签名缓存 JSON（返回共享对象，调用方只读）。读到一半的文件（工作进程正在写）当作暂缺。"""
    sig = file_sig(path)
    if sig is None:
        return None

    def _load():
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    val = memo(("json", str(path), sig), _load)
    if val is None:  # 不缓存失败结果：下次刷新再读
        with _LOCK:
            _MEMO.pop(("json", str(path), sig), None)
    return val


def read_run(run_id: str) -> tuple:
    rd = workspace().runs / str(run_id)
    res = _read_json(rd / "results.json")
    if not isinstance(res, dict) or not res:
        return None, None
    man = _read_json(rd / "run_manifest.json") or {}
    return res, man


def first_result(res) -> dict:
    """结果里的第一个目标（没有目标时返回空字典，避免 StopIteration 让整页报错）。"""
    return next(iter((res or {}).values()), None) or {}


def facts(run_id: str) -> dict:
    """结论卡里的数字一律取自账本 facts（SPEC 第 5.7 节 / E8）。"""
    try:
        ev = ledger().events(run_id, "facts")
        return {k: v.get("text") for k, v in json.loads(ev[-1]["payload"]).items()} if ev else {}
    except Exception:  # noqa: BLE001
        return {}


def _sig(x, n: int = 4):
    """显示用的有效位数（不改账本里的原值）。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return x
    if x != x:  # NaN
        return None
    a = abs(x)
    d = 0 if a >= 1000 else 1 if a >= 100 else 2 if a >= 10 else 3 if a >= 1 else n
    return round(x, d)


# ---------------------------------------------------------------- 界面简体中文映射（仅影响显示，不改底层字段与交付物）
DOMAIN_ZH = {
    "generic": "通用科研数据（无预设物理约束）",
    "dapjet": "双阳极等离子喷涂（DAPJet 实验涂层）",
    "aps": "常规大气等离子喷涂（APS）",
    "cascade": "多电极级联喷涂（Cascade）",
    "literature": "多文献汇总数据（按文献分组）",
}

MODE_ZH = {
    "L2": "全自动模式（推荐，自动选模与检验）",
    "L1": "引导模式（可逐项审阅与放行白名单）",
    "L3": "专家手动模式（可自选模型与签字放行）",
}
MODE_SHORT_ZH = {"L2": "全自动", "L1": "引导", "L3": "专家手动"}

GATE_ZH = {
    "R1": "R1 · 样本量与独立批次",
    "R2": "R2 · 数据泄漏检查",
    "R3": "R3 · 超越均值基线检验",
    "R4": "R4 · 预测区间覆盖率",
    "R5": "R5 · 逐批次残差一致性",
    "R6": "R6 · 随机种子稳定性",
    "R7": "R7 · 适用域与外推核对",
    "R8": "R8 · 物理规律与硬边界核对",
}

DOCTOR_CODE_ZH = {
    "E-DOC-001": "整行为空",
    "E-DOC-002": "疑似汇总或小计行",
    "E-DOC-003": "重复表头行",
    "E-DOC-010": "检出限或删失值（如 <0.1）",
    "E-DOC-011": "文本型异常数值",
    "E-DOC-012": "带格式数值文本",
    "E-DOC-020": "疑似单位混用或量级跳变",
    "E-DOC-021": "超出物理合理边界",
    "E-DOC-022": "表头与单位写法异常",
    "E-DOC-023": "极端离群值",
    "E-DOC-030": "物理约束引擎执行异常",
    "E-DOC-031": "违反第一性原理硬物理约束",
    "E-DOC-032": "违反经验或工程软物理约束",
    "E-DOC-040": "缺少独立批次列",
    "E-DOC-041": "批次列存在缺失值（疑似合并单元格）",
    "E-DOC-050": "类别名称写法不统一",
    "E-DOC-060": "完全重复的行",
    "E-DOC-061": "实验编号重复但记录内容不同",
    "E-DOC-062": "跨文献来源出现完全相同记录",
    "E-DOC-070": "不同来源数据分布偏移",
    "E-DOC-080": "文献来源元数据缺失",
    "E-DOC-081": "文献元数据校验异常",
    "W-DOC-080": "文献元数据待核实提示",
}

ZOO_FIELD_ZH = {
    "key": "内部编号",
    "label": "模型名称",
    "status": "可用状态",
    "tier": "复杂度档位",
    "experimental": "是否实验性模型",
    "stores_training_data": "模型包是否包含训练数据",
    "network": "运行时是否需要联网",
    "weights_license": "权重许可协议",
    "since": "引入版本",
}

TIER_ZH = {
    1: "1 档（线性 / 极简）",
    2: "2 档（核方法 / 近邻 / 贝叶斯）",
    3: "3 档（树集成 / 经典非线性）",
    4: "4 档（概率提升 / 复杂非线性）",
    5: "5 档（表格基础模型 / 深度模型）",
}

ERROR_TYPE_ZH = {
    "ValueError": "数据格式或内容不符合要求",
    "UnicodeDecodeError": "文件文字编码无法识别，建议另存为 UTF-8 编码或 Excel 格式",
    "PermissionError": "没有读取权限，或文件正被 Excel 等其他程序占用",
    "FileNotFoundError": "找不到指定文件",
    "IsADirectoryError": "选中的是文件夹而不是数据文件",
    "EmptyDataError": "表格内容为空",
    "ParserError": "表格分隔符或列结构无法解析",
    "BadZipFile": "Excel 文件已损坏或不是标准 .xlsx 格式",
    "KeyError": "缺少必需的列名或配置项",
    "OSError": "文件读写失败",
    "MemoryError": "可用内存不足",
}

STATUS_ZH = {
    "ok": "正常",
    "failed": "失败",
    "timeout": "超时",
    "skipped": "跳过",
    "error": "出错",
}

EXTRA_COL_ZH = {
    "source_id": "文献来源编号",
    "data_origin": "数据来源类型",
    "sample_id": "试样编号",
    "replicate_id": "重复测量编号",
    "run_id": "运行编号",
    "condition_id": "工艺条件编号",
    "powder_type": "粉末类型",
    "feeding_type": "送粉方式",
    "carrier_gas_pressure_psi": "载气压力",
    "carrier_gas_pressure_MPa": "载气压力",
    "carrier_gas_pressure_bar": "载气压力",
    "plume_x_mm": "羽流径向位置 X",
    "plume_y_mm": "羽流轴向位置 Y",
    "plume_z_mm": "羽流纵向位置 Z",
    "particle_flow_rate_s": "粒子流率",
    "target_particle_flow_rate_s": "粒子流率",
    "true_particle_temperature_C": "真实粒子温度",
    "true_particle_velocity_m_s": "真实粒子速度",
    "coating_thickness_um": "涂层厚度",
    "substrate_temperature_C": "基体温度",
    "carrier_gas_slpm": "载气流量",
    "primary_gas_flow_slpm": "主气流量",
    "secondary_gas_flow_slpm": "辅助气流量",
    "power_kW": "输入功率",
    "current_A": "电弧电流",
    "voltage_V": "电弧电压",
    "standoff_distance_mm": "喷涂距离",
    "sim_specific_enthalpy_MJ_kg": "L0 射流有效比焓先验",
    "sim_surface_temp_C": "L0 颗粒表面温度先验",
    "sim_impact_velocity_m_s": "L0 撞击法向速度先验",
    "sim_melt_fraction_pct": "L0 体积熔融度先验",
    "sim_spread_factor": "L0 撞击铺展比先验",
    "sim_sommerfeld_K": "L0 冲击数 K 先验",
    "case_id": "算例编号",
    "case_uid": "算例全局唯一号",
    "elapsed_s": "仿真耗时",
    "r_out_mm": "喷管出口半径",
    "P0_MPa": "入口绝对总压",
    "P0_Pa": "入口绝对总压（Pa）",
    "mdot_kg_s": "质量流量",
    "exit_mach": "出口轴线马赫数",
    "exit_p_abs_kPa": "出口轴线绝对静压",
    "exit_T_static_K": "出口轴线静温",
    "sonic_x_mm": "声速点轴向位置",
    "throat_x_mm": "实测喉部轴向位置",
    "throat_r_mm": "实测喉部半径",
    "area_mm2": "轴对称截面面积",
    "theory_exit_mach": "1D 等熵出口马赫数",
    "theory_exit_p_kPa": "1D 等熵出口静压",
    "regime_zh": "流态与激波风险预判",
    "domain": "适用域状态",
    "pareto": "Pareto 最优",
    "score": "综合得分",
    "is_valid": "门控有效性",
    "mass_imbalance": "质量守恒残差",
    "outlet_mach_area_avg": "出口面均马赫数",
    "mass_flow_deviation": "相对 1D 流量偏差",
    "y_plus_max": "最大壁面 y+",
    "r_t1": "一级喉部半径",
    "r_e1": "一级阳极出口半径",
    "r_t2": "二级喉部半径",
    "r_e2": "二级阳极出口半径",
    "I1_A": "一级阳极电流",
    "I2_A": "二级阳极电流",
    "h2_vol_frac": "氢气体积分数",
    "inlet_p_avg_kpa": "入口面平均绝对静压",
    "fluid_t_max_k": "流场最高等离子温度",
    "exit_t_avg_k": "喷嘴出口质量加权均温",
    "exit_v_avg_m_s": "喷嘴出口质量加权均速",
    "exit_mach_avg": "喷嘴出口面平均马赫数",
    "jet_t_100mm_k": "100 mm 驻点射流温度",
    "jet_v_100mm_m_s": "100 mm 驻点射流速度",
    "ceramic_p_max_kpa": "陶瓷绝缘环峰值压力",
    "ceramic_q_max_mw_m2": "陶瓷绝缘环峰值热流密度",
    "energy_closure_pct": "炬内能量闭合偏差",
    "P_eff_kW": "有效入弧热功率",
    "specific_enthalpy_MJ_kg": "单位质量平均比焓",
}

EXTRA_UNIT_ZH = {
    "carrier_gas_pressure_psi": "psi",
    "carrier_gas_pressure_bar": "bar",
    "target_particle_diameter_um": "μm",
    "particle_diameter_um": "μm",
    "target_particle_flow_rate_s": "个/s",
    "particle_flow_rate_s": "个/s",
    "plume_x_mm": "mm",
    "plume_y_mm": "mm",
    "plume_z_mm": "mm",
    "sim_specific_enthalpy_MJ_kg": "MJ/kg",
    "r_out_mm": "mm",
    "P0_MPa": "MPa",
    "P0_Pa": "Pa",
    "mdot_kg_s": "kg/s",
    "exit_p_abs_kPa": "kPa",
    "exit_T_static_K": "K",
    "sonic_x_mm": "mm",
    "throat_x_mm": "mm",
    "throat_r_mm": "mm",
    "area_mm2": "mm²",
    "theory_exit_p_kPa": "kPa",
    "elapsed_s": "s",
    "r_t1": "mm",
    "r_e1": "mm",
    "r_t2": "mm",
    "r_e2": "mm",
    "I1_A": "A",
    "I2_A": "A",
    "inlet_p_avg_kpa": "kPa",
    "fluid_t_max_k": "K",
    "exit_t_avg_k": "K",
    "exit_v_avg_m_s": "m/s",
    "jet_t_100mm_k": "K",
    "jet_v_100mm_m_s": "m/s",
    "ceramic_p_max_kpa": "kPa",
    "ceramic_q_max_mw_m2": "MW/m²",
    "energy_closure_pct": "%",
    "P_eff_kW": "kW",
    "specific_enthalpy_MJ_kg": "MJ/kg",
}

CAT_VALUE_ZH = {
    "External": "外部送粉",
    "Internal": "内部送粉",
    "Axial": "轴向送粉",
    "external": "外部送粉",
    "internal": "内部送粉",
    "axial": "轴向送粉",
    "oxide": "氧化物陶瓷",
    "ceramic": "先进陶瓷",
    "alloy": "高温粘结层合金",
    "metal": "纯金属与结构合金",
    "cermet": "金属陶瓷",
    "composite": "复合粉末",
    "spherical": "球形团聚致密粉",
    "agglomerated": "团聚烧结粉",
    "fused_crushed": "熔融破碎粉",
    "Yes": "是",
    "No": "否",
    "True": "是",
    "False": "否",
    "cae_simulation": "CAE 协同仿真",
}


def _has_zh(s: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in str(s or ""))


def _strip_unit_paren(s: str) -> str:
    import re
    return re.sub(r"\s*[（(][^()（）]+[)）]\s*$", "", str(s or "")).strip()


def _figure_columns_zh() -> dict:
    """读取工作区已保存的列中文名设置（按文件签名缓存，热刷新零开销）。"""
    p = workspace().root / "ledger" / "figure_labels.yaml"
    sig = file_sig(p)
    if sig is None:
        return {}

    def _read():
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            cols = raw.get("columns") or {}
            return {str(k): dict(v) for k, v in cols.items() if isinstance(v, dict)}
        except Exception:  # noqa: BLE001
            return {}
    return memo(("fig_cols_zh", str(p), sig), _read)


def _builtin_col_map() -> dict:
    def _build():
        out = dict(EXTRA_COL_ZH)
        try:
            from src.paper_labels import PAPER_LABELS
            for k, v in PAPER_LABELS.items():
                if isinstance(v, dict) and v.get("zh"):
                    out[str(k)] = str(v["zh"]).strip()
        except Exception:  # noqa: BLE001
            pass
        try:
            from src.ui_labels import COLUMN_LABELS
            for k, v in COLUMN_LABELS.items():
                out.setdefault(str(k), _strip_unit_paren(v))
        except Exception:  # noqa: BLE001
            pass
        try:
            from src.paper_v3 import DEFAULT_NAMES
            for k, v in DEFAULT_NAMES.items():
                if isinstance(v, dict) and v.get("zh"):
                    out.setdefault(str(k), str(v["zh"]).strip())
        except Exception:  # noqa: BLE001
            pass
        return out
    return memo(("builtin_col_zh",), _build)


_DERIVED_COL_SUFFIXES = (
    ("_pred", "预测值"),
    ("_lower", "区间下界"),
    ("_upper", "区间上界"),
    ("_std", "标准差"),
)

_PRETTY_UNIT_MAP = {
    "um": "μm",
    "mm2": "mm²",
    "cm2": "cm²",
    "m2": "m²",
    "MW/m2": "MW/m²",
    "MW/m^2": "MW/m²",
    "W/m2": "W/m²",
    "kg/m3": "kg/m³",
    "g/cm3": "g/cm³",
}


def normalize_unit_str(u: str | None) -> str:
    s = str(u or "").strip()
    if not s or s in ("-", "1", "dimensionless"):
        return ""
    return _PRETTY_UNIT_MAP.get(s, s)


def col_zh_name(col: str) -> str:
    """只返回列的中文基础名（不含原列名括号）；支持预测/区间后缀与未知英文列回退。"""
    s = str(col)
    if _has_zh(s):
        return s
    custom = _figure_columns_zh().get(s) or {}
    if custom.get("zh"):
        return str(custom["zh"]).strip()
    m = _builtin_col_map()
    if s in m:
        return m[s]
    low = s.lower()
    if low.startswith("target_"):
        stem = s[7:]
        if stem in m:
            return m[stem]
    for suf, tag in _DERIVED_COL_SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf):
            base = s[: -len(suf)]
            base_zh = col_zh_name(base)
            if base_zh != base:
                return f"{base_zh}·{tag}"
    return s


def col_label(col: str, show_raw: bool = False) -> str:
    """列的界面中文展示名；show_raw=True 时为英文列附带原列名便于对照表格。"""
    s = str(col)
    zh = col_zh_name(s)
    if show_raw and zh != s:
        return f"{zh}（{s}）"
    return zh


def col_unit(col: str, units: dict | None = None) -> str:
    """列的显示单位（用于界面滑块与预测指标展示）。"""
    s = str(col)
    base_s = s
    for suf, _ in _DERIVED_COL_SUFFIXES:
        if s.endswith(suf) and len(s) > len(suf):
            base_s = s[: -len(suf)]
            break
    custom = _figure_columns_zh().get(s) or _figure_columns_zh().get(base_s) or {}
    if "unit" in custom and custom.get("unit") is not None:
        u = str(custom["unit"]).strip()
    elif units and (units.get(s) or units.get(base_s)):
        u = str(units.get(s) or units.get(base_s)).strip()
    elif s in EXTRA_UNIT_ZH:
        u = EXTRA_UNIT_ZH[s]
    elif base_s in EXTRA_UNIT_ZH:
        u = EXTRA_UNIT_ZH[base_s]
    else:
        try:
            from src.core.data.units import unit_of
            u = str(unit_of(base_s) or "").strip()
        except Exception:  # noqa: BLE001
            u = ""
    return normalize_unit_str(u)


def col_label_with_unit(col: str, units: dict | None = None, show_raw: bool = False) -> str:
    """带单位的中文列名（滑块、表格头使用）。"""
    s = str(col)
    zh = col_zh_name(s)
    u = col_unit(s, units=units)
    if u and f"（{u}）" not in zh and f"({u})" not in zh:
        zh = f"{zh}（{u}）"
    if show_raw and col_zh_name(s) != s:
        return f"{zh} · {s}"
    return zh


def cat_value_label(v) -> str:
    """分类特征取值的中文显示（底层预测仍传原值）。"""
    s = str(v)
    return CAT_VALUE_ZH.get(s, s)


def localize_text(text_str: str, cols=None) -> str:
    """仅用于界面展示：把结论句里出现的英文列名替换为中文名，不改动账本与交付物。"""
    s = str(text_str or "")
    if not s:
        return s
    import re
    cand = list(cols or [])
    for k in _builtin_col_map():
        if k in s:
            cand.append(k)
    for k in _figure_columns_zh():
        if k in s:
            cand.append(k)
    for c in sorted(set(str(x) for x in cand if x), key=len, reverse=True):
        zh = col_zh_name(c)
        if zh != c and c in s:
            s = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(c)}(?![A-Za-z0-9_])", zh, s)
    return s


def run_label(run_id: str) -> str:
    """历史运行记录的友好中文显示名（目标中文名 · 时间），替代原始 run_YYYYMMDD 编号。"""
    rid = str(run_id)
    title = run_title(rid)
    import re
    m = re.match(r"^run_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})", rid)
    when = f"{m.group(1)}-{m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}" if m else rid
    return f"{title} · {when}" if title and title != rid else when


def rename_df_for_display(df, units: dict | None = None):
    """仅用于界面展示表格的列名中文化，不改动原 DataFrame 与导出文件。"""
    out = df.copy()
    seen = {}
    new_cols = []
    for c in out.columns:
        lbl = col_label_with_unit(str(c), units=units) if not _has_zh(str(c)) else str(c)
        if lbl in seen:
            lbl = f"{lbl} [{c}]"
        seen[lbl] = True
        new_cols.append(lbl)
    out.columns = new_cols
    return out


def domain_label(name: str) -> str:
    return DOMAIN_ZH.get(str(name), str(name))


def mode_label(mode: str) -> str:
    code = str(mode or "L2").split()[0]
    return MODE_ZH.get(code, str(mode))


def mode_short_label(mode: str) -> str:
    code = str(mode or "L2").split()[0]
    return MODE_SHORT_ZH.get(code, str(mode))


def gate_label(gate: str) -> str:
    return GATE_ZH.get(str(gate), str(gate))


def doctor_code_label(code: str) -> str:
    zh = DOCTOR_CODE_ZH.get(str(code))
    return f"{zh}（{code}）" if zh else str(code)


def tier_label(tier) -> str:
    try:
        return TIER_ZH.get(int(tier), str(tier))
    except (TypeError, ValueError):
        return "—" if tier is None else str(tier)


def fmt_bool(v) -> str:
    if v is True:
        return "是"
    if v is False:
        return "否"
    if v is None or v == "":
        return "无"
    return str(v)


def error_zh(exc: Exception) -> str:
    return ERROR_TYPE_ZH.get(type(exc).__name__, "文件读取或解析异常")


def leaderboard_view(lb):
    """模型排行的展示视图：中文列名、只留读得懂的列、数字按有效位数显示（UI 规范第 4、7 节）。
    原始全部列在账本与结果包里，这里只是显示格式，不改写任何指标。"""
    import pandas as pd
    df = pd.DataFrame(lb or [])
    if not len(df):
        return df
    out = pd.DataFrame({"模型": df.get("模型", df.get("model"))})
    for c, name in (("家族", "模型家族"), ("复杂度档", "复杂度档位")):
        if c in df:
            out[name] = df[c]
    for c, name in (("RMSE", "均方根误差 (RMSE)"), ("MAE", "平均绝对误差 (MAE)"),
                    ("与最优差", "与最优差"), ("标准误", "标准误")):
        if c in df:
            out[name] = df[c].map(_sig)
    if "R2" in df:
        out["决定系数 (R²)"] = df["R2"].map(lambda v: None if v is None or v != v else round(float(v), 2))
    if "并列" in df:
        out["并列集"] = df["并列"].map(lambda v: "并列" if v is True else "")
    if "人工指定" in df and df["人工指定"].fillna(False).astype(bool).any():
        out["人工指定"] = df["人工指定"].map(lambda v: "是" if v is True else "")
    if "status" in df and (df["status"] != "ok").any():
        out["状态"] = df["status"].map(lambda s: STATUS_ZH.get(str(s), str(s)))
        out["原因"] = df.get("原因", "")
    if "耗时s" in df:
        out["耗时（秒）"] = df["耗时s"].map(lambda v: _sig(v, 2))
    return out


def clean_upload_filename(raw_path_or_name: str) -> str:
    import re
    name = Path(str(raw_path_or_name or "")).name
    return re.sub(r"^[0-9a-f]{16}_", "", name)


def run_title(run_id: str) -> str:
    res, man = read_run(run_id)
    if not res:
        return str(run_id)
    ds = clean_upload_filename(str((man or {}).get("data_path") or (man or {}).get("dataset_name") or ""))
    tg = "、".join(col_label(t) for t in list(res)[:3]) + ("等" if len(res) > 3 else "")
    return f"{tg}" + (f" · {ds}" if ds else "")


def active_jobs() -> list[dict]:
    try:
        return ledger().q("SELECT * FROM jobs WHERE status IN ('queued','running','paused','interrupted') "
                          "ORDER BY created_at DESC")
    except Exception:  # noqa: BLE001
        return []


def active_job():
    js = active_jobs()
    return js[0] if js else None


def worker_running() -> bool | None:
    """后台工作进程是否在运行（看它持有的锁文件；V3.1）。无法判断时返回 None。"""
    try:
        from src.worker.worker import worker_lock_held
        return worker_lock_held(workspace().root)
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------- V4.0 三域隔离状态管理（ml.* / cae.* / bridge.*）
def ns_get(ns: str, key: str, default=None):
    return st.session_state.get(f"{ns}.{key}", default)


def ns_set(ns: str, **kw) -> None:
    for k, v in kw.items():
        st.session_state[f"{ns}.{k}"] = v


def ml_get(key: str, default=None):
    return st.session_state.get(f"ml.{key}", st.session_state.get(key, default))


def ml_set(**kw) -> None:
    for k, v in kw.items():
        st.session_state[f"ml.{k}"] = v
        # 兼容历史页面直接读取 res_run / flow 的调用点
        if k in ("res_run", "flow", "pred_view"):
            st.session_state[k] = v


def cae_get(key: str, default=None):
    return st.session_state.get(f"cae.{key}", default)


def cae_set(**kw) -> None:
    for k, v in kw.items():
        st.session_state[f"cae.{k}"] = v


def bridge_get(key: str, default=None):
    return st.session_state.get(f"bridge.{key}", default)


def bridge_set(**kw) -> None:
    for k, v in kw.items():
        st.session_state[f"bridge.{k}"] = v


def go_ml(ml_page: str = "start", **ml_state) -> None:
    """切换至科研机器学习工作台指定页面。"""
    st.session_state["nav_target"] = ml_page
    ml_set(**ml_state)
    st.rerun()


def go(page: str, **state) -> None:
    """统一页面跳转接口。"""
    st.session_state["nav_target"] = page
    for k, v in state.items():
        st.session_state[k] = v
        st.session_state[f"ml.{k}"] = v
    st.rerun()
