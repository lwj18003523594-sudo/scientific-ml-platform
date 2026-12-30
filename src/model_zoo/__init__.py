# -*- coding: utf-8 -*-
"""V2.1 统一模型库（Model Zoo）——全平台唯一的模型注册处

为什么要有它：平台会持续加入新的机器学习模型。以前模型分散在两处
（通用工作区 general_ml.MODEL_ZOO、喷涂模板 learners.registry），每加一个模型要改多处代码。
现在所有模型都在这里登记一次，两类工作区自动可选：

- 通用机器学习工作区：训练页的候选模型列表 = 本库中支持该任务且已安装的模型；
- 喷涂模板：学习器预设（config/learners.yaml 或内置 C0–C5）可以引用本库任何模型名。

如何加入一个新模型（不需要改平台其他代码）：
    在 src/model_zoo/plugins/ 新建一个 .py 文件，调用 register(ModelSpec(...))。
    参考 plugins/tabpfn_model.py。工厂函数必须是模块级函数（保证 joblib 可保存 / 加载）。

稳定性约定：
- 插件导入失败不会影响平台启动：错误被记录，在模型库列表中显示为「加载失败」；
- 依赖未安装的模型显示为「未安装」，不会出现在可训练列表里；
- 每个模型可声明样本数 / 特征数 / 类别数上限，超限时自动跳过并说明原因。
"""
from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

REG, CLF = "regression", "classification"


@dataclass(frozen=True)
class ModelSpec:
    key: str                                  # 注册名（英文小写，全局唯一）
    label: str                                # 界面显示名
    family: str                               # 模型家族：树集成 / 线性 / 核方法 / 近邻 / 概率模型 / 表格基础模型
    make_reg: Optional[Callable] = None       # 回归工厂：make_reg(seed) -> 未拟合估计器
    make_clf: Optional[Callable] = None       # 分类工厂：make_clf(seed) -> 未拟合估计器
    scale: bool = False                       # 是否需要标准化（线性 / 核 / 近邻类）
    max_n: Optional[int] = None               # 训练样本上限（超过则跳过）
    max_features: Optional[int] = None        # 特征数上限
    max_classes: Optional[int] = None         # 分类类别数上限
    requires: tuple = ()                      # 需要的 Python 包（import 名）
    install: str = ""                         # 安装提示（pip 包名）
    slow: bool = False                        # 预测较慢（解释 / 优化时自动降低计算量）
    default_for: tuple = ()                   # 在哪些任务的默认候选集中
    small_data: bool = False                  # 是否特别适合小样本
    note: str = ""                            # 一句话说明（适用场景）
    reference: str = ""                       # 参考文献
    since: str = "V2.0"                       # 加入平台的版本
    check: Optional[Callable] = None          # 额外可用性检查：check() -> (ok, 原因)
    en_name: str = ""                         # 英文名（论文方法描述 / 英文图表）
    # ---- V3 新增字段（规范第 9.1 节；全部有默认值，V2.1 插件不改也能用）----
    plugin_api: int = 1
    complexity_tier: int = 3            # 1 线性 … 5 基础模型 / 深度模型（第 5.3 节）
    min_groups: int = 6                 # 批次数低于此则 S4 出局
    capabilities: frozenset = frozenset()
    # 可选能力：predict_std / sample_weight / sigma_alpha / monotone / native_missing / quantiles
    search_space: dict = field(default_factory=dict)   # 有界调参，不超过 20 组
    cost_hint: int = 2                  # 相对耗时 1–5
    experimental: bool = False          # True：默认关闭，不参与自动冠军
    weights_license: str = ""
    requires_login: bool = False
    network: bool = False               # 运行时是否联网；正式池必须为 False
    stores_training_data: bool = False  # 模型文件是否含训练数据（TabPFN、KNN、GP 等）
    predict_std: Optional[Callable] = None   # predict_std(est, X) -> ndarray
    fit_kwargs: Optional[Callable] = None    # fit_kwargs(sigma_y, sample_weight) -> dict
    is_foundation: bool = False         # 表格基础模型（T1 也可上场，第 4.1 节）

    @property
    def en(self) -> str:
        return self.en_name or self.key

    @property
    def tasks(self) -> tuple:
        return tuple(t for t, f in ((REG, self.make_reg), (CLF, self.make_clf)) if f is not None)

    def factory(self, task: str) -> Callable:
        f = self.make_reg if task == REG else self.make_clf
        if f is None:
            raise KeyError(f"模型 {self.key} 不支持{'回归' if task == REG else '分类'}任务")
        return f


_REGISTRY: dict[str, ModelSpec] = {}
_PLUGIN_ERRORS: dict[str, str] = {}
_STATUS_CACHE: dict[str, tuple] = {}
_LOADED = False


def register(spec: ModelSpec) -> ModelSpec:
    """登记一个模型；同名重复登记以后者为准（便于插件升级内置模型的参数）。"""
    _REGISTRY[spec.key] = spec
    _STATUS_CACHE.pop(spec.key, None)
    return spec


def _load_all():
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import builtin  # noqa: F401  内置模型
    from . import plugins as _pkg
    for m in pkgutil.iter_modules(_pkg.__path__):
        if m.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"{_pkg.__name__}.{m.name}")
        except Exception as e:  # noqa: BLE001 —— 插件出错不能拖垮平台
            _PLUGIN_ERRORS[m.name] = f"{type(e).__name__}: {e}"
    _load_extension_plugins()


def _load_extension_plugins():
    """V3 扩展点 plugins/models/<id>/plugin.py（规范第 13.7 节）：只加载已确认为「现行」的插件；
    语法错误等失败显示「加载失败」，平台照常启动。"""
    import json
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    base = Path(os.environ.get("MLP_PLUGIN_DIR") or (root / "plugins" / "models"))
    state_p = base.parent / "models_state.json"
    active = set()
    if state_p.exists():
        try:
            active = set(json.loads(state_p.read_text(encoding="utf-8")).get("active", {}))
        except Exception:  # noqa: BLE001
            active = set()
    if os.environ.get("MLP_LOAD_ALL_PLUGINS") == "1" and base.is_dir():
        active |= {p.name for p in base.iterdir() if p.is_dir()}
    for pid in sorted(active):
        f = base / pid / "plugin.py"
        if not f.exists():
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"mlp_ext_plugin_{pid}", f)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
        except Exception as e:  # noqa: BLE001
            _PLUGIN_ERRORS[pid] = f"{type(e).__name__}: {e}"


def get(key: str) -> ModelSpec:
    _load_all()
    if key not in _REGISTRY:
        raise KeyError(f"模型库中没有「{key}」（可选：{', '.join(sorted(_REGISTRY))}）")
    return _REGISTRY[key]


def all_specs() -> list[ModelSpec]:
    """全部模型，顺序固定：按加入版本，同版本按登记顺序（与插件被导入的先后无关）。"""
    _load_all()
    order = {k: i for i, k in enumerate(_REGISTRY)}
    return sorted(_REGISTRY.values(), key=lambda s: (s.since, order[s.key]))


def plugin_errors() -> dict:
    _load_all()
    return dict(_PLUGIN_ERRORS)


def status(key: str) -> tuple[bool, str]:
    """(是否可用, 原因)。依赖检查结果按进程缓存（安装新包后重启平台生效）。"""
    if key in _STATUS_CACHE:
        return _STATUS_CACHE[key]
    spec = get(key)
    res = (True, "可用")
    for mod in spec.requires:
        if importlib.util.find_spec(mod) is None:
            res = (False, f"未安装（需要 {spec.install or mod}）")
            break
    if res[0] and spec.check is not None:
        try:
            ok, why = spec.check()
            res = (bool(ok), why or ("可用" if ok else "不可用"))
        except Exception as e:  # noqa: BLE001
            res = (False, f"检查失败：{e}")
    _STATUS_CACHE[key] = res
    return res


def available(key: str) -> bool:
    return status(key)[0]


def for_task(task: str, only_available: bool = True) -> list[ModelSpec]:
    return [s for s in all_specs() if task in s.tasks and (available(s.key) or not only_available)]


def fits_data(spec: ModelSpec, n_rows: int, n_features: int, n_classes: int | None = None) -> tuple[bool, str]:
    """样本数 / 特征数 / 类别数是否在该模型的适用范围内。"""
    if spec.max_n and n_rows > spec.max_n:
        return False, f"样本数 {n_rows} 超过上限 {spec.max_n}"
    if spec.max_features and n_features > spec.max_features:
        return False, f"特征数 {n_features} 超过上限 {spec.max_features}"
    if n_classes and spec.max_classes and n_classes > spec.max_classes:
        return False, f"类别数 {n_classes} 超过上限 {spec.max_classes}"
    return True, ""


def make(key: str, task: str, seed: int = 42):
    ok, why = status(key)
    if not ok:
        raise RuntimeError(f"模型「{get(key).label}」当前不可用：{why}")
    return get(key).factory(task)(seed)


def call_factory(spec: ModelSpec, task: str, seed: int, *, monotone=None, params=None):
    """V3 工厂调用：make_reg(seed, *, monotone=None, params=None)。

    旧插件不接受新参数时按旧签名 make_reg(seed) 调用（第 9.1 节），此时 monotone / params 被忽略
    并在返回的第二个值中说明。返回 (估计器, 说明列表)。
    """
    import inspect
    f = spec.factory(task)
    notes = []
    try:
        sig = inspect.signature(f)
        accepts = {p.name for p in sig.parameters.values()}
        var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        accepts, var_kw = set(), False
    kw = {}
    if monotone is not None:
        if "monotone" in accepts or var_kw:
            kw["monotone"] = monotone
        else:
            notes.append("该模型不支持单调约束，未施加")
    if params:
        if "params" in accepts or var_kw:
            kw["params"] = params
        else:
            notes.append("旧插件不接受超参，使用默认参数")
    return f(seed, **kw), notes


def catalog_rows() -> list[dict]:
    """模型库总表（界面 / 说明书 / 导出用）。"""
    rows = []
    for s in all_specs():
        ok, why = status(s.key)
        rows.append({"注册名": s.key, "模型": s.label, "家族": s.family,
                     "任务": " / ".join({"regression": "回归", "classification": "分类"}[t] for t in s.tasks),
                     "状态": "可用" if ok else why,
                     "适用": s.note, "样本上限": s.max_n or "—", "加入版本": s.since,
                     "参考文献": s.reference})
    for name, err in plugin_errors().items():
        rows.append({"注册名": name, "模型": name, "家族": "插件", "任务": "—",
                     "状态": f"加载失败：{err[:80]}", "适用": "", "样本上限": "—", "加入版本": "—",
                     "参考文献": ""})
    return rows
