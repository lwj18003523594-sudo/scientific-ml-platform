# -*- coding: utf-8 -*-
"""生成平台原创 Mistral 日落暖调双核科研图标（多尺寸 .ico + 高分 PNG）· V4.2 Mistral 焕新版。

设计语言（与全站 Mistral AI 暖奶油 + 日落橙红金视觉体系同源）：
- 底板：连续曲率超椭圆（n=4.6），深曜石暖炭黑基底（#211D1A → #131110），在深浅色桌面壁纸与任务栏上均具备极高对比度与边界锐利度；
- Mistral 标志性日落光谱带：底部五阶暖日落几何色带（金黄 #FFD900 → 琥珀 #FFB83E → 暖橙 #FF8105 → 饱和橙 #FA520F → 深陶红 #CC3A05），形成极强品牌辨识度；
- 双核科研徽标：
  1) CAE 对称流道与置信包络：极简轴对称双曲线流线轮廓 + 暖金色半透 90% 置信丝带；
  2) ML 代理演化曲线：温润象牙白（#FFFBF2）平滑三次 Catmull-Rom 样条，节点采用深炭玉芯与日落橙金发光最优收敛峰值，摒弃廉价通用星芒；
- 分级细节（LOD）：64–256px 呈现完整日落五阶条带、对称流线、置信包络与精细节点；
  32–48px 加粗主曲线与三阶日落带保持桌面中等图标通透锐利；16–24px 提炼高对比主曲线与底部日落基条，任务栏一眼可辨。

运行：python scripts/make_icons.py（幂等，覆盖 assets/ 下产物）
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parents[1] / "assets"
ICO_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)

# 柔光暮色落日色板（降饱和 ~25% 温柔余晖，摒弃刺眼正午亮黄亮橙）
C_CHARCOAL_TOP = np.array([44.0, 38.0, 35.0])     # 顶左：暖暮炭灰
C_CHARCOAL_MID = np.array([29.0, 25.0, 23.0])     # 中场：柔和曜石暖黑
C_CHARCOAL_BOT = np.array([21.0, 18.0, 17.0])     # 底部：沉稳暮色黑
C_SUNSET_GLOW = np.array([208.0, 104.0, 68.0])    # 暮色陶土橙 #D06844
C_GOLD_GLOW = np.array([223.0, 166.0, 102.0])     # 柔杏金 #DFA666
C_CREAM_GLOW = np.array([246.0, 238.0, 224.0])    # 浅亚麻奶油 #F6EEE0

SUNSET_BANDS = [
    (232, 202, 130),  # #E8CA82 暖麦穗微光
    (223, 166, 102),  # #DFA666 柔杏落日金
    (216, 127, 80),   # #D87F50 晚霞浅珊瑚橙
    (204, 94, 56),    # #CC5E38 暮色陶土橙
    (162, 66, 40),    # #A24228 沉稳落日余烬红
]

IVORY = (252, 248, 240)
CREAM_RING = (246, 238, 224)
OBSIDIAN_CORE = (32, 28, 25)
APEX_ORANGE = (208, 96, 58)
APEX_GOLD = (223, 166, 102)

# 主演化/预测样条控制点（与底部日落带留出舒展呼吸感）
CTRL_PTS = [(0.19, 0.59), (0.39, 0.43), (0.57, 0.49), (0.80, 0.25)]
# 下侧对称流道轮廓参考点（象征拉瓦尔喷管/射流轴对称 CAE 内流道）
NOZZLE_UPPER = [(0.17, 0.36), (0.38, 0.41), (0.56, 0.38), (0.83, 0.27)]
NOZZLE_LOWER = [(0.17, 0.65), (0.38, 0.57), (0.56, 0.60), (0.83, 0.67)]


def _superellipse(px: int, inset: float, n: float = 4.6) -> Image.Image:
    """连续曲率超椭圆遮罩（平滑抗锯齿边缘）。"""
    a = max(2.0, px / 2.0 - inset)
    y, x = np.mgrid[0:px, 0:px].astype(float) + 0.5
    d = (np.abs(x - px / 2.0) / a) ** n + (np.abs(y - px / 2.0) / a) ** n
    edge = (1.0 - d) * (a / n)
    return Image.fromarray(np.uint8(np.clip(edge + 0.5, 0.0, 1.0) * 255.0), "L")


def _catmull_rom_spline(pts: list[tuple[float, float]], samples_per_seg: int = 72) -> np.ndarray:
    """生成平滑向心 Catmull-Rom 样条点列。"""
    p = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = [np.asarray(k, dtype=float) for k in (p[i - 1], p[i], p[i + 1], p[i + 2])]
        t_vals = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == len(p) - 3))
        for t in t_vals:
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    return np.asarray(out, dtype=float)


def _base(px: int, inset: float, detail_level: int) -> Image.Image:
    """暖炭黑曜石基底 + 柔和日落漫射光晕 + 底部 Mistral 日落五阶光谱带 + 暖金内描边。"""
    y, x = np.mgrid[0:px, 0:px].astype(float) / float(px)

    # 1) 暖曜石渐变基底
    diag = np.clip(0.62 * y + 0.38 * x, 0.0, 1.0)
    s = diag * diag * (3.0 - 2.0 * diag)
    w_low = np.clip(1.0 - s * 2.0, 0.0, 1.0)[..., None]
    w_hi = np.clip((s - 0.5) * 2.0, 0.0, 1.0)[..., None]
    w_mid = 1.0 - w_low - w_hi
    rgb = C_CHARCOAL_TOP * w_low + C_CHARCOAL_MID * w_mid + C_CHARCOAL_BOT * w_hi

    # 2) 右上暖金峰值余辉 + 底部日落橘光漫反射
    g_apex = np.exp(-(((x - 0.80) / 0.34) ** 2 + ((y - 0.24) / 0.30) ** 2))[..., None]
    g_horizon = np.exp(-(((x - 0.50) / 0.65) ** 2 + ((y - 0.84) / 0.24) ** 2))[..., None]
    g_cream = np.exp(-(((x - 0.18) / 0.42) ** 2 + ((y - 0.14) / 0.32) ** 2))[..., None]

    rgb = rgb * (1.0 - 0.24 * g_apex) + C_SUNSET_GLOW * (0.24 * g_apex)
    rgb = rgb * (1.0 - 0.18 * g_horizon) + C_GOLD_GLOW * (0.18 * g_horizon)
    rgb = rgb * (1.0 - 0.07 * g_cream) + C_CREAM_GLOW * (0.07 * g_cream)

    # 3) 底部 Mistral 标志性阶梯日落光谱带
    stripe_top = 0.765 if detail_level >= 1 else 0.74
    stripe_bot = 1.0
    bands = SUNSET_BANDS if detail_level >= 1 else [SUNSET_BANDS[0], SUNSET_BANDS[2], SUNSET_BANDS[3]]
    n_bands = len(bands)
    band_h = (stripe_bot - stripe_top) / float(n_bands)
    for idx, bcol in enumerate(bands):
        y0 = stripe_top + idx * band_h
        y1 = y0 + band_h + 0.002
        in_band = (y >= y0) & (y < y1)
        if np.any(in_band):
            # 轻微水平暖度渐变，让纯色阶梯有丝绒微光感
            shade = (0.94 + 0.08 * (1.0 - np.abs(x - 0.38)))[..., None]
            band_rgb = np.clip(np.array(bcol, dtype=float) * shade, 0, 255)
            rgb = np.where(in_band[..., None], band_rgb, rgb)

    # 日落带上方 1px 柔和暖金分隔线
    sep = np.exp(-(((y - stripe_top) / 0.0045) ** 2))[..., None]
    rgb = rgb * (1.0 - 0.45 * sep) + C_CREAM_GLOW * (0.45 * sep)

    alpha = np.full((px, px), 255, dtype=np.uint8)
    img = Image.fromarray(np.dstack([np.uint8(np.clip(rgb, 0, 255)), alpha]), "RGBA")
    mask = _superellipse(px, inset)
    img.putalpha(mask)

    # 4) 精密暖金高光细内描边（增强桌面各种壁纸下的精致轮廓）
    rim_w = max(2.4, px * 0.011)
    inner = _superellipse(px, inset + rim_w)
    rim = np.array(ImageChops.subtract(mask, inner), dtype=float) / 255.0
    spec_dir = np.clip(1.0 - (0.55 * y + 0.45 * x) * 0.72, 0.28, 1.0) ** 1.15
    hi_alpha = np.uint8(np.clip(rim * spec_dir * 0.62 * 255.0, 0, 255))
    rim_rgb = np.empty((px, px, 3), dtype=np.uint8)
    rim_rgb[..., 0] = 255
    rim_rgb[..., 1] = 236
    rim_rgb[..., 2] = 196
    hi = Image.fromarray(np.dstack([rim_rgb, hi_alpha]), "RGBA")
    img.alpha_composite(hi)
    return img


def _glyph(px: int, stroke: float, dot: float, detail_level: int) -> Image.Image:
    """CAE 轴对称微流线 + 暖金置信包络 + ML 象牙白主曲线 + 日落橙金最优收敛节点。"""
    g = Image.new("RGBA", (px, px), (255, 255, 255, 0))
    curve = _catmull_rom_spline(CTRL_PTS, samples_per_seg=72) * float(px)

    # 1) 精致科学刻度底网（仅大尺寸可见，克制低对比）
    if detail_level >= 2:
        grid_layer = Image.new("RGBA", (px, px), (255, 255, 255, 0))
        gd = ImageDraw.Draw(grid_layer, "RGBA")
        lw = max(1, int(round(0.003 * px)))
        for gy in (0.28, 0.46, 0.64):
            gd.line([(0.14 * px, gy * px), (0.86 * px, gy * px)], fill=(255, 240, 194, 24), width=lw)
        for gx in (0.26, 0.50, 0.74):
            gd.line([(gx * px, 0.16 * px), (gx * px, 0.70 * px)], fill=(255, 240, 194, 20), width=lw)
        # CAE 下侧微流道虚廓线（象征双核 CAE 仿真）
        n_low = _catmull_rom_spline(NOZZLE_LOWER, samples_per_seg=48) * float(px)
        low_r = 0.007 * px
        for idx in range(0, len(n_low), 2):
            cx, cy = n_low[idx]
            gd.ellipse([cx - low_r, cy - low_r, cx + low_r, cy + low_r], fill=(255, 184, 62, 68))
        g.alpha_composite(grid_layer)

    # 2) 半透明暖金 90% 预测置信区间丝带
    if detail_level >= 1:
        band_layer = Image.new("RGBA", (px, px), (255, 255, 255, 0))
        bd = ImageDraw.Draw(band_layer, "RGBA")
        t_norm = np.linspace(0.0, 1.0, len(curve))
        envelope = (0.044 + 0.032 * np.sin(np.pi * t_norm)) * px
        upper = [(float(pt[0]), float(pt[1] - env * 0.78)) for pt, env in zip(curve, envelope)]
        lower = [(float(pt[0]), float(pt[1] + env * 1.02)) for pt, env in reversed(list(zip(curve, envelope)))]
        bd.polygon(upper + lower, fill=(255, 184, 62, 68 if detail_level == 2 else 54))
        band_layer = band_layer.filter(ImageFilter.GaussianBlur(0.005 * px))
        g.alpha_composite(band_layer)

    # 3) 超采样象牙白主曲线（起点暖奶油 → 终点纯亮象牙白）
    d = ImageDraw.Draw(g, "RGBA")
    half_w = 0.5 * stroke * px
    n_pts = len(curve)
    for i, (cx, cy) in enumerate(curve):
        t = i / max(1, n_pts - 1)
        col = (
            int(255),
            int(242 + 12 * t),
            int(218 + 30 * t),
            252,
        )
        d.ellipse([cx - half_w, cy - half_w, cx + half_w, cy + half_w], fill=col)

    # 4) 关键数据节点：中间节点采用象牙环 + 深曜石芯；终点峰值采用日落橙金双光晕 + 纯白核心
    r = dot * px
    key_nodes = [CTRL_PTS[0], CTRL_PTS[-1]] if detail_level == 0 else CTRL_PTS
    for idx, (nx, ny) in enumerate(key_nodes):
        cx, cy = nx * px, ny * px
        is_apex = (idx == len(key_nodes) - 1)
        if is_apex:
            if detail_level >= 1:
                halo_outer = r * 2.05
                halo_mid = r * 1.48
                d.ellipse([cx - halo_outer, cy - halo_outer, cx + halo_outer, cy + halo_outer], fill=APEX_GOLD + (62,))
                d.ellipse([cx - halo_mid, cy - halo_mid, cx + halo_mid, cy + halo_mid], fill=APEX_ORANGE + (238,))
                r_core = r * 0.76
                d.ellipse([cx - r_core, cy - r_core, cx + r_core, cy + r_core], fill=IVORY + (255,))
            else:
                r_ap = r * 1.18
                d.ellipse([cx - r_ap, cy - r_ap, cx + r_ap, cy + r_ap], fill=APEX_ORANGE + (255,))
                r_in = r * 0.52
                d.ellipse([cx - r_in, cy - r_in, cx + r_in, cy + r_in], fill=IVORY + (255,))
        elif detail_level >= 2:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=IVORY + (255,))
            inner_r = r * 0.46
            d.ellipse([cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r], fill=OBSIDIAN_CORE + (255,))
        else:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=IVORY + (255,))

    return g


SPEC = {
    # level: (内缩比, 曲线线宽比, 节点半径比, 柔和投影)
    2: (0.036, 0.046, 0.045, True),
    1: (0.030, 0.066, 0.056, False),
    0: (0.020, 0.104, 0.078, False),
}


def draw_master(size: int, level: int) -> Image.Image:
    px = max(size * 4, 768)
    inset_r, stroke, dot, shadow = SPEC[level]
    img = _base(px, inset_r * px, level)
    mask = img.getchannel("A")
    g = _glyph(px, stroke, dot, level)
    if shadow:
        sh = Image.new("RGBA", (px, px), (10, 6, 3, 0))
        sh.putalpha(g.getchannel("A").point(lambda v: int(v * 0.44)))
        sh = sh.filter(ImageFilter.GaussianBlur(0.015 * px))
        img.alpha_composite(sh, (0, int(0.014 * px)))
    img.alpha_composite(g)
    img.putalpha(ImageChops.multiply(img.getchannel("A"), mask))
    return img


def _gradient_circle(px: int, top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int]) -> Image.Image:
    y, x = np.mgrid[0:px, 0:px].astype(float) / float(px)
    t = np.clip(0.65 * y + 0.35 * x, 0.0, 1.0)[..., None]
    rgb = np.array(top_rgb, float) * (1.0 - t) + np.array(bot_rgb, float) * t
    c = Image.fromarray(np.dstack([np.uint8(np.clip(rgb, 0, 255)), np.full((px, px), 255, np.uint8)]), "RGBA")
    r = px / 2.0 - 1.0
    cy, cx = np.mgrid[0:px, 0:px].astype(float) + 0.5 - px / 2.0
    dist = np.sqrt(cx * cx + cy * cy)
    alpha = np.uint8(np.clip(r - dist + 0.5, 0.0, 1.0) * 255.0)
    c.putalpha(Image.fromarray(alpha, "L"))
    return c


def add_badge(img: Image.Image, kind: str) -> Image.Image:
    """右下角功能徽标：stop=深陶红，backup=暖松绿。"""
    s = img.width / 1024.0
    out = img.copy()
    r = int(round(192 * s))
    pad = int(round(16 * s))
    cx = int(round(img.width - r - 12 * s))
    cy = int(round(img.height - r - 12 * s))

    d = ImageDraw.Draw(out, "RGBA")
    d.ellipse([cx - r - pad, cy - r - pad, cx + r + pad, cy + r + pad], fill=CREAM_RING + (248,))

    if kind == "stop":
        badge_bg = _gradient_circle(2 * r, (224, 72, 48), (176, 38, 24))
    else:
        badge_bg = _gradient_circle(2 * r, (46, 158, 102), (26, 114, 70))
    out.alpha_composite(badge_bg, (cx - r, cy - r))

    d = ImageDraw.Draw(out, "RGBA")
    if kind == "stop":
        a = 84 * s
        d.rounded_rectangle([cx - a, cy - a, cx + a, cy + a], radius=22 * s, fill=IVORY + (255,))
    else:
        w = 30 * s
        d.rounded_rectangle([cx - w, cy - 110 * s, cx + w, cy + 12 * s], radius=14 * s, fill=IVORY + (255,))
        d.polygon([(cx - 84 * s, cy + 2 * s), (cx + 84 * s, cy + 2 * s), (cx, cy + 90 * s)], fill=IVORY + (255,))
        d.rounded_rectangle([cx - 108 * s, cy + 106 * s, cx + 108 * s, cy + 134 * s], radius=12 * s, fill=IVORY + (255,))
    return out


def _level_for(size: int) -> int:
    return 2 if size >= 64 else 1 if size >= 32 else 0


def _render(size: int, badge: str | None = None) -> Image.Image:
    img = draw_master(size, _level_for(size))
    if badge:
        img = add_badge(img, badge)
    return img.resize((size, size), Image.LANCZOS)


def make_ico(path: Path, badge: str | None = None) -> None:
    frames = [_render(sz, badge) for sz in ICO_SIZES]
    frames[-1].save(path, format="ICO", sizes=[(sz, sz) for sz in ICO_SIZES], append_images=frames[:-1])
    print(f"已生成 {path.name}（{'/'.join(str(s) for s in ICO_SIZES)}）")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_ico(OUT / "platform.ico")
    make_ico(OUT / "platform_stop.ico", badge="stop")
    make_ico(OUT / "platform_backup.ico", badge="backup")
    _render(256).save(OUT / "platform_icon.png")
    print("已生成 platform_icon.png（256）")
