"""A steady two-zone energy balance for DAPJet, for sensitivity analysis only.

Wall heat transfer follows dP/dx=-h perimeter (Tgas-Twall). Local equilibrium
density and enthalpy come from the same reference-pressure table as the jet.
The interpolation of bore diameters describes two tapered control volumes,
not a reconstruction of an arc, a pressure field or a shock pattern.
"""
from __future__ import annotations
import math
import numpy as np

FIELDS = {"eta1":"anode1_efficiency", "eta2":"anode2_efficiency",
          "spacing_mm":"anode_spacing_mm", "throat1_mm":"nozzle_throat_mm",
          "throat2_mm":"secondary_throat_mm", "length2_mm":"secondary_laval_length_mm",
          "wall_K":"channel_wall_K", "wall_h":"channel_htc_W_m2K"}


def balance(arc, inputs, mdot, exit_mm, temperatures, table):
    if not isinstance(inputs, dict) or set(inputs) != set(FIELDS):
        raise ValueError("两级换热需要完整的分级效率、几何、壁温和换热系数。")
    cfg = {k:float(v) for k,v in inputs.items()}
    if not all(math.isfinite(v) for v in (*cfg.values(), mdot, exit_mm, *arc)):
        raise ValueError("双阳极输入中存在无效值。")
    if not (0 < cfg["eta1"] <= 1 and 0 < cfg["eta2"] <= 1 and mdot > 0
            and 0 < cfg["throat1_mm"] <= cfg["throat2_mm"] <= exit_mm
            and cfg["spacing_mm"] > 0 and cfg["length2_mm"] > 0 and cfg["wall_h"] >= 0
            and 0 < cfg["wall_K"] < float(temperatures[-1]) and min(arc)>0):
        raise ValueError("核对分级效率、正长度、壁温与非负换热系数。需满足一级喉径 ≤ 二级喉径 ≤ 出口直径。")
    i1,u1,i2,u2 = arc
    p1,p2 = i1*u1, i2*u2
    add1,add2 = p1*cfg["eta1"], p2*cfg["eta2"]
    rho = np.asarray(table["rho"][-1])
    h = np.asarray(table["h"][-1])

    def section(power, d_in, d_out, length, n):
        dx = length * .001/n
        loss = 0.
        dt = 0.
        for j in range(n):
            d = .001*(d_in + (d_out-d_in)*(j+.5)/n)
            velocity = mdot / (rho * math.pi*d*d/4)
            flux = mdot * (h + .5*velocity**2)
            if power < flux[0] or power > flux[-1] or not np.all(np.diff(flux)>0):
                raise ValueError("通道热流超出当前参考压物性表，不可外推。")
            # Implicit midpoint. Solve for the midpoint flux, then reflect to the end.
            ua = cfg["wall_h"]*math.pi*d*dx
            target = flux + .5*ua*np.maximum(temperatures-cfg["wall_K"], 0.)
            if power < target[0]:
                raise ValueError("壁冷却超出物性表。")
            T = float(np.interp(power, target, temperatures))
            dq = ua*max(0., T-cfg["wall_K"])
            dt += dx/float(np.interp(T,temperatures,velocity))
            power -= dq
            loss += dq
            if power <= 0 or power < flux[0]:
                raise ValueError("通道能量不足或壁冷却不收敛。请复核输入单位。")
        return power,loss,dt

    def solve(n):
        res1 = section(add1,cfg["throat1_mm"],cfg["throat2_mm"],cfg["spacing_mm"],n)
        res2 = section(res1[0]+add2,cfg["throat2_mm"],exit_mm,cfg["length2_mm"],n)
        return res1,res2
    old = solve(16)
    a,b = solve(32)
    discrepancy=max(abs(old[0][0]-a[0])/a[0],abs(old[1][0]-b[0])/b[0])
    if discrepancy>.001:
        raise ValueError("两段换热加密前后偏差超过 0.1%，本次停用预测。")
    error = abs((add1+add2)-(a[1]+b[1]+b[0]))/(add1+add2)
    if error>1e-9:
        raise ValueError("分段功率未闭合。")
    return dict(model="串联双热源 · 参考压换热近似",**cfg,
                electrical1_W=p1,electrical2_W=p2,gas1_W=add1,gas2_W=add2,
                wall1_W=a[1],wall2_W=b[1],into_stage2_W=a[0],before_cooling2_W=a[0]+add2,
                dwell1_us=1e6*a[2],dwell2_us=1e6*b[2],exit_W=b[0],
                balance_error=error,refinement_error=discrepancy)
