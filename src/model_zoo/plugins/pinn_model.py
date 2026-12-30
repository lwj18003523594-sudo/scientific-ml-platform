# -*- coding: utf-8 -*-
"""PINN —— 物理信息神经网络（V3.3 新增；规范第 9.2、13.7 节「先声明控制方程与边界条件」）

参考：Raissi M., Perdikaris P., Karniadakis G. E., J. Comput. Phys. 378, 686–707 (2019)。

做法（表格版 PINN）：网络 ŷ = f(x) 以工艺参数为输入。训练损失由三项组成：
    L = L_Data + λ_PDE · L_PDE + λ_BC · L_BC
- L_Data：训练样品上的均方误差（目标标准化后）；
- L_PDE：方程残差。用自动微分在「训练范围外扩 10% 的整个输入空间」内的配点（Sobol 序列）上求 ∂ŷ/∂x、∂²ŷ/∂x²，
  惩罚违反已声明物理规律的地方：单调（∂ŷ/∂x 的符号）、凹凸（∂²ŷ/∂x² 的符号）、
  微分方程或不等式（例如 D(y, spray_distance_mm) + k·(y − y_inf) = 0，k 可学习、有界）；
- L_BC：边界条件。指定输入取值处的输出值或范围（boundary），以及输出的物理上下界（bound）。
物理规律只来自研究者声明（src/core/pinn_physics.py 汇总），没有适用的方程项时 PINN 不上场。

小样本设计：网络 = 线性主干 + 小型 tanh 神经网络修正（修正部分加 L2 衰减、末层初始化很小），
起点接近线性模型，数据与物理共同决定要偏离线性多少；全批量 Adam + 余弦退火，固定轮数，固定种子，单线程（逐位可复现）。

模型包：只存网络权重（numpy 数组）与标准化参数，不存训练数据、不存 torch 对象（受限反序列化白名单不含 torch）；
读回后按权重重建网络，预测逐值一致。训练记录 loss_history_（total / data / pde / bc）、
网络设计 architecture_、物理检查 physics_report_，供 01_过程图 P1 / P5 / M10 使用。
"""
from __future__ import annotations

import ast

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .. import REG, ModelSpec, register

_FUNCS = ("exp", "log", "sqrt", "abs", "tanh", "sin", "cos")
TOL = 1e-3
N_CHECK = 1024


def describe_rule(r: dict, target: str = "y") -> str:
    k = r["kind"]
    if k == "monotone":
        return f"∂y/∂{r['x']} {'≥' if r['dir'] > 0 else '≤'} 0"
    if k == "curvature":
        return f"∂²y/∂{r['x']}² {'≥' if r['sign'] > 0 else '≤'} 0"
    if k == "equation":
        rel = {"=": "=", "<=": "≤", ">=": "≥"}[r["relation"]]
        return f"{r['expr']} {rel} 0"
    if k == "bound":
        lo = "" if r.get("min") is None else f"{r['min']:g} ≤ "
        hi = "" if r.get("max") is None else f" ≤ {r['max']:g}"
        return f"{lo}y{hi}"
    if k == "boundary":
        at = ", ".join(f"{c}={v:g}" for c, v in r["at"].items())
        if "value" in r:
            return f"y({at}) = {r['value']:g}"
        lo = "" if r.get("min") is None else f"{r['min']:g} ≤ "
        hi = "" if r.get("max") is None else f" ≤ {r['max']:g}"
        return f"{lo}y({at}){hi}"
    return k


class _Expr:
    """方程残差的安全求值：遍历 ast（语法已由 core.pinn_physics.check_expression 校验），不调用 eval。"""

    def __init__(self, expr: str):
        self.tree = ast.parse(expr, mode="eval")
        self.derivs = set()
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("D", "D2"):
                self.derivs.add((n.func.id, n.args[1].id))

    def __call__(self, env, torch):
        def ev(n):
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.BinOp):
                a, b = ev(n.left), ev(n.right)
                op = type(n.op)
                return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                        ast.Div: lambda: a / b, ast.Pow: lambda: a ** b}[op]()
            if isinstance(n, ast.UnaryOp):
                v = ev(n.operand)
                return -v if isinstance(n.op, ast.USub) else v
            if isinstance(n, ast.Constant):
                return float(n.value)
            if isinstance(n, ast.Name):
                return env[n.id]
            if isinstance(n, ast.Call):
                f = n.func.id
                if f in ("D", "D2"):
                    return env[(f, n.args[1].id)]
                arg = ev(n.args[0])
                if not isinstance(arg, torch.Tensor):
                    arg = torch.tensor(float(arg), dtype=torch.float64)
                return getattr(torch, f)(arg)
            raise ValueError(type(n).__name__)
        return ev(self.tree)


def _make_net(torch, p, hidden, activation):
    act = {"tanh": torch.nn.Tanh, "silu": torch.nn.SiLU, "softplus": torch.nn.Softplus}[activation]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(p, 1)
            layers, d = [], p
            for h in hidden:
                layers += [torch.nn.Linear(d, int(h)), act()]
                d = int(h)
            layers.append(torch.nn.Linear(d, 1))
            self.mlp = torch.nn.Sequential(*layers)

        def forward(self, x):
            return (self.lin(x) + self.mlp(x)).squeeze(-1)

    return Net().double()


class PINNRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, physics=None, hidden=(32, 32), activation="tanh", epochs=800, lr=5e-3,
                 weight_decay=1e-3, n_colloc=128, colloc_margin=0.1, random_state=42):
        self.physics = physics
        self.hidden = hidden
        self.activation = activation
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_colloc = n_colloc
        self.colloc_margin = colloc_margin
        self.random_state = random_state

    # ------------------------------------------------------------------ 训练
    def fit(self, X, y):
        import torch
        prev = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            return self._fit(torch, np.asarray(X, float), np.asarray(y, float).ravel())
        finally:
            torch.set_num_threads(prev)

    def _fit(self, torch, X, y):
        # 显式锁定 CPU 执行双精度二阶自动微分（消费级 GeForce GPU 的 FP64 吞吐仅为 FP32 的 1/64，小网络 CPU 快 10 倍且逐位可复现）
        cpu_dev = torch.device("cpu")
        n, p = X.shape
        rs = int(self.random_state) % (2 ** 31)
        torch.manual_seed(rs)
        rng = np.random.default_rng(rs)
        self.n_features_in_ = p
        self.x_mean_ = X.mean(0)
        sx = X.std(0)
        sx[sx < 1e-12] = 1.0
        self.x_scale_ = sx
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        phys = self.physics or {}
        feats = [f for f in (phys.get("features") or [])][:p]
        col = {f: i for i, f in enumerate(feats)}
        target = phys.get("target") or "y"
        rules = [dict(r) for r in (phys.get("rules") or []) if self._usable(r, col)]   # 复制：不改动超参 physics
        w = phys.get("weights") or {}
        lam_pde, lam_bc = float(w.get("pde", 5.0)), float(w.get("bc", 1.0))
        self.target_, self.features_ = target, feats
        self.rules_ = rules

        Xs = (X - self.x_mean_) / sx
        ys = (y - self.y_mean_) / self.y_scale_
        Xt = torch.tensor(Xs, dtype=torch.float64, device=cpu_dev)
        yt = torch.tensor(ys, dtype=torch.float64, device=cpu_dev)
        draw = self._sampler(torch, Xs, col, rng, rs)          # 每轮重新取配点（Sobol 序列续取，可复现）
        net = _make_net(torch, p, tuple(self.hidden), self.activation).to(cpu_dev)
        with torch.no_grad():                       # 起点接近线性模型
            net.mlp[-1].weight.mul_(0.1)
            net.mlp[-1].bias.zero_()
        consts, cparams = {}, []
        for r in rules:
            if r["kind"] == "equation":
                r["_expr"] = _Expr(r["expr"])
                for k, c in r["constants"].items():
                    if k in consts:
                        continue
                    if "value" in c:
                        consts[k] = ("fixed", float(c["value"]))
                    else:
                        z0 = np.log((c["init"] - c["min"]) / (c["max"] - c["init"]))
                        prm = torch.nn.Parameter(torch.tensor(z0, dtype=torch.float64))
                        consts[k] = ("free", prm, c["min"], c["max"])
                        cparams.append(prm)
        groups = [{"params": net.lin.parameters(), "weight_decay": 0.0},
                  {"params": net.mlp.parameters(), "weight_decay": float(self.weight_decay)}]
        if cparams:
            groups.append({"params": cparams, "weight_decay": 0.0})
        opt = torch.optim.Adam(groups, lr=float(self.lr))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(self.epochs))
        has_pde = any(r["kind"] in ("monotone", "curvature", "equation") for r in rules)
        has_bc = any(r["kind"] in ("bound", "boundary") for r in rules)
        hist = {"total": [], "data": []} | ({"pde": []} if has_pde else {}) | ({"bc": []} if has_bc else {})
        for _ in range(int(self.epochs)):
            opt.zero_grad()
            l_data = torch.mean((net(Xt) - yt) ** 2)
            terms = self._physics_terms(torch, net, Xt, draw(int(self.n_colloc)) if rules else None, rules, col,
                                        consts)
            l_pde = torch.stack(terms["pde"]).mean() if terms["pde"] else None
            l_bc = torch.stack(terms["bc"]).mean() if terms["bc"] else None
            total = l_data + (lam_pde * l_pde if l_pde is not None else 0.0) + (lam_bc * l_bc if l_bc is not None else 0.0)
            total.backward()
            opt.step()
            sched.step()
            hist["total"].append(float(total.detach()))
            hist["data"].append(float(l_data.detach()))
            if l_pde is not None:
                hist["pde"].append(float(l_pde.detach()))
            if l_bc is not None:
                hist["bc"].append(float(l_bc.detach()))
        self.loss_history_ = hist
        self.state_ = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        self.constants_ = {k: float(torch.as_tensor(self._const_value(torch, c)).detach())   # 存 float，不存张量
                           for k, c in consts.items()}
        self._net = net
        # 物理检查用训练时没见过的另一组 Sobol 点（种子不同），报告的是对整个输入空间的泛化，而不是对配点的拟合
        check = self._sampler(torch, Xs, col, np.random.default_rng(rs + 1), rs + 1)(N_CHECK) if rules else None
        self.physics_report_ = self._report(torch, net, Xt, check, rules, col, consts)
        for r in rules:
            r.pop("_expr", None)
        self.architecture_ = self._design(feats, p, target, rules, lam_pde, lam_bc, has_pde, has_bc)
        return self

    @staticmethod
    def _usable(r, col):
        if r["kind"] in ("monotone", "curvature"):
            return r.get("x") in col
        if r["kind"] == "boundary":
            return all(c in col for c in r.get("at", {}))
        return r["kind"] in ("equation", "bound")

    def _sampler(self, torch, Xs, col, rng, rs):
        """配点：数值输入在「训练范围外扩 colloc_margin」的盒子内取 Sobol 点；非数值列（独热）取自随机训练样品。"""
        n, p = Xs.shape
        idx = sorted(col.values()) or list(range(p))
        lo, hi = Xs[:, idx].min(0), Xs[:, idx].max(0)
        span = np.where(hi - lo > 0, hi - lo, 1.0)
        lo, hi = lo - self.colloc_margin * span, hi + self.colloc_margin * span
        eng = torch.quasirandom.SobolEngine(dimension=len(idx), scramble=True, seed=rs)

        def draw(m):
            base = Xs[rng.integers(0, n, size=m)].copy()
            base[:, idx] = lo + eng.draw(m).double().cpu().numpy() * (hi - lo)
            return torch.tensor(base, dtype=torch.float64, device=torch.device("cpu"))
        return draw

    @staticmethod
    def _const_value(torch, c):
        if c[0] == "fixed":
            return c[1]
        _, prm, lo, hi = c
        return lo + (hi - lo) * torch.sigmoid(prm)

    def _physics_terms(self, torch, net, Xt, Xc, rules, col, consts, report=False):
        out = {"pde": [], "bc": [], "rep": []}
        if not rules:
            return out
        sy, my = self.y_scale_, self.y_mean_
        need_grad = any(r["kind"] in ("monotone", "curvature", "equation") for r in rules)
        Xg = Xc.clone().requires_grad_(need_grad)
        yc = net(Xg)
        g = torch.autograd.grad(yc.sum(), Xg, create_graph=True)[0] if need_grad else None
        h_cache = {}

        def hess(j):
            if j not in h_cache:
                h_cache[j] = torch.autograd.grad(g[:, j].sum(), Xg, create_graph=True)[0][:, j]
            return h_cache[j]
        relu = torch.relu
        for r in rules:
            k = r["kind"]
            if k == "monotone":
                d = r["dir"] * g[:, col[r["x"]]]
                out["pde"].append(torch.mean(relu(-d)))
                out["rep"].append((r, "share", d.detach()))
            elif k == "curvature":
                d = r["sign"] * hess(col[r["x"]])
                out["pde"].append(torch.mean(relu(-d)))
                out["rep"].append((r, "share", d.detach()))
            elif k == "equation":
                env = {"y": yc * sy + my, self.target_: yc * sy + my}
                for f, j in col.items():
                    env[f] = Xg[:, j] * self.x_scale_[j] + self.x_mean_[j]
                for name, c in consts.items():
                    env[name] = self._const_value(torch, c)
                for (op, f) in r["_expr"].derivs:
                    j = col[f]
                    env[(op, f)] = g[:, j] * sy / self.x_scale_[j] if op == "D" else hess(j) * sy / self.x_scale_[j] ** 2
                res = r["_expr"](env, torch) / r["scale"]
                if r["relation"] == "=":
                    out["pde"].append(torch.mean(res ** 2))
                    out["rep"].append((r, "rms", res.detach()))
                else:
                    v = relu(res) if r["relation"] == "<=" else relu(-res)
                    out["pde"].append(torch.mean(v))
                    out["rep"].append((r, "share", -v.detach()))
            elif k == "bound":
                yb = torch.cat([net(Xt), yc]) * sy + my
                v = torch.zeros_like(yb)
                if r.get("min") is not None:
                    v = v + relu((float(r["min"]) - yb) / sy)
                if r.get("max") is not None:
                    v = v + relu((yb - float(r["max"])) / sy)
                out["bc"].append(torch.mean(v))
                out["rep"].append((r, "share", -v.detach()))
            elif k == "boundary":
                Xb = Xc.detach().clone()
                for c, val in r["at"].items():
                    j = col[c]
                    Xb[:, j] = (val - self.x_mean_[j]) / self.x_scale_[j]
                yb = net(Xb) * sy + my
                if "value" in r:
                    res = (yb - float(r["value"])) / sy
                    out["bc"].append(torch.mean(res ** 2))
                    out["rep"].append((r, "rms", res.detach()))
                else:
                    v = torch.zeros_like(yb)
                    if r.get("min") is not None:
                        v = v + relu((float(r["min"]) - yb) / sy)
                    if r.get("max") is not None:
                        v = v + relu((yb - float(r["max"])) / sy)
                    out["bc"].append(torch.mean(v))
                    out["rep"].append((r, "share", -v.detach()))
        return out

    def _report(self, torch, net, Xt, Xc, rules, col, consts):
        if not rules:
            return []
        terms = self._physics_terms(torch, net, Xt, Xc, rules, col, consts)
        rep = []
        for r, kind, v in terms["rep"]:
            v = v.numpy()
            row = {"id": r["id"], "kind": r["kind"], "rule": describe_rule(r, self.target_),
                   "source": r.get("source", ""), "n_points": int(v.size)}
            if kind == "share":
                # 容差 1e-3（标准化单位：导数为 Δy/σy ÷ Δx/σx，越界量为 Δy/σy），免得数值噪声算作违反
                row["satisfied_share"] = float(np.mean(v >= -TOL))
                row["tolerance"] = TOL
            else:
                row["rms_normalized"] = float(np.sqrt(np.mean(v ** 2)))
            rep.append(row)
        return rep

    def _design(self, feats, p, target, rules, lam_pde, lam_bc, has_pde, has_bc):
        names = list(feats) + [f"x{i + 1}" for i in range(len(feats), p)]
        inputs = [{"name": f, "symbol": f"x{i + 1}", "label": f} for i, f in enumerate(names)]
        pde = [describe_rule(r, target) for r in rules if r["kind"] in ("monotone", "curvature", "equation")]
        bc = [describe_rule(r, target) for r in rules if r["kind"] in ("bound", "boundary")]
        losses = []                                 # 方程项排第一，紧挨结构图中的「自动微分」框
        if has_pde:
            losses.append({"key": "pde", "label": "方程残差 L_PDE", "expression": "\n".join(pde[:4]) +
                           (f"\n…（共 {len(pde)} 条）" if len(pde) > 4 else ""), "weight": lam_pde})
        if has_bc:
            losses.append({"key": "bc", "label": "边界条件 L_BC", "expression": "\n".join(bc[:3]) +
                           (f"\n…（共 {len(bc)} 条）" if len(bc) > 3 else ""), "weight": lam_bc})
        losses.append({"key": "data", "label": "数据 L_Data", "expression": "(ŷ(x_i) − y_i)²", "weight": 1.0})
        return {"name": f"PINN · {target}", "inputs": inputs, "hidden": [int(h) for h in self.hidden],
                "activation": self.activation, "outputs": [{"name": target, "symbol": "ŷ", "label": target}],
                "losses": losses, "skip": "线性主干（输入直连输出）+ 神经网络修正",
                "autodiff": "∂ŷ/∂x, ∂²ŷ/∂x²", "epochs": int(self.epochs)}

    # ------------------------------------------------------------------ 预测
    def _ensure(self):
        if getattr(self, "_net", None) is None:
            import torch
            cpu_dev = torch.device("cpu")
            net = _make_net(torch, self.n_features_in_, tuple(self.hidden), self.activation).to(cpu_dev)
            net.load_state_dict({k: torch.tensor(v, device=cpu_dev) for k, v in self.state_.items()})
            net.eval()
            self._net = net
        return self._net

    def predict(self, X):
        import torch
        net = self._ensure()
        Xs = (np.asarray(X, float) - self.x_mean_) / self.x_scale_
        with torch.no_grad():
            ys = net(torch.tensor(Xs, dtype=torch.float64, device=torch.device("cpu"))).cpu().numpy()
        return ys * self.y_scale_ + self.y_mean_

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_net", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._net = None


def make_reg(seed=42, *, params=None):
    return PINNRegressor(random_state=seed, **(params or {}))


register(ModelSpec(
    "pinn", "物理信息神经网络 PINN", "物理信息模型", make_reg, None, en_name="PINN",
    requires=("torch",), install="pip install torch（运行 04 可选安装扩展大模型脚本即可）",
    small_data=True, complexity_tier=4, cost_hint=3, min_groups=10,
    capabilities=frozenset({"physics"}),
    note="数据损失 + 自动微分方程残差 + 边界条件；物理规律来自 config/pinn/physics.yaml 与物理约束配置，"
         "该目标没有已启用的方程项时不上场",
    reference="Raissi, Perdikaris & Karniadakis, J. Comput. Phys. 378, 686–707 (2019)", since="V3.3",
    stores_training_data=False, network=False))
