"""把 `G×G` 栅格贴到 CS2 雷达底图上（坐标链和 `app/radar.py` 完全一致）。

**"能走"只有一张图**（来自雷达底图，见 `data.walkable_from_radar`）；**模型输出也只有一片
场**（一把 logit，CT / T 共用），所以每张图是同一片场画两遍：`logit.png` 画 `z − 该图中位
数`，`sigmoid.png` 画它的 `σ`（概率刻度），各自挂一个发散色标。

**不可走的地方染成暗红**（`radar_with_unwalkable`）：雷达底图的背景是黑的，而发散色表中
间那一段也很暗，两边一样 → 低值格子看起来像 mask 又破了个洞。染红之后一眼能读出"这块不是
地"，不用猜"这里是没值还是真的走不了"。

三个坐标系之间只有一条链，`data.MapFrame` 已经写死了：

    [0,1] 格子 (i, j) → 世界 (HU) → 雷达像素 (px, py) = ((x - pos_x)/scale, (pos_y - y)/scale)

渲染走的是**反查**：先把雷达画布上每个像素的中心反解回 `[0,1]²`，落在哪个格子就取哪个
格子的值（`MapFrame.radar_cells`）。每个雷达像素都一定被处理一次，不会漏缝。`[0,1]²` 只
覆盖 ±5000 HU，而 G=1024 时一个格子 9.8 HU、雷达像素 4~7 HU，所以图上看到的就是模型连续场
本身，没有格子块感。

图的标题一律用英文：matplotlib 默认字体没有中文，写中文会变成一串豆腐块。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.colors import Normalize                # noqa: E402
from matplotlib.cm import ScalarMappable               # noqa: E402
from matplotlib.patches import Patch                   # noqa: E402

from experiment.aim_advantage.data import GRID, MapFrame, radar_rgba      # noqa: E402

#: 发散色表：红 = 比中位强，蓝 = 比中位弱，白 = 中位。差值图只该用它。
CMAP_DIFF = "RdBu_r"
#: `mask`（"能走"）的单色：琥珀色，压在雷达的灰蓝色调子上一眼能分开。
MASK_RGBA = np.array([255, 202, 61], dtype=np.float32)
#: 叠加层的不透明度。太高看不清雷达的墙，太低看不清热力图。
ALPHA_MASK = 0.55
#: 场图的不透明度**按"离中位多远"渐变**（见 `_div_rgba`）：中位附近那一大片是白色，平铺
#: 0.86 会把雷达底图整个糊掉；正中位、两头才是有信息的地方，所以从 `ALPHA_NEAR` 拉到 `ALPHA_FAR`。
ALPHA_NEAR = 0.35
ALPHA_FAR = 0.82
#: **不可走**（雷达底图的透明底）染成暗红：黑底和色表中间那档太像，染红才读得出来。
UNWALKABLE_RGB = np.array([188, 46, 52], dtype=np.float32)
ALPHA_UNWALKABLE = 0.34
#: 图注 / 图例 / 色标文字的颜色：深色底上默认的黑色看不见。
TEXT_COLOR = "#c8d2de"


def to_canvas(frame: MapFrame, arr: np.ndarray, grid: int = GRID,
              *, fill: float = np.nan) -> np.ndarray:
    """`(G, G)` 栅格 → `(size, size)` 的雷达画布（反查；出界处填 `fill`）。"""
    i, j, ok = frame.radar_cells(grid)
    out = np.full((frame.size, frame.size), fill, dtype=np.float64)
    out[ok] = np.asarray(arr, dtype=np.float64)[j[ok], i[ok]]
    return out


def radar_with_unwalkable(frame: MapFrame, mask: np.ndarray, grid: int = GRID) -> np.ndarray:
    """雷达底图 `(size, size, 3)` uint8，`mask == False`（不可走）染成暗红。

    红不是纯色压上去，而是和底图按 `ALPHA_UNWALKABLE` 混的：黑底变成暗红、边缘的抗锯齿
    还是渐变的，不会出现一条硬锯齿。
    """
    rgb = radar_rgba(frame)[..., :3].astype(np.float32)
    bg = ~to_canvas(frame, mask.astype(np.float64), grid, fill=0.0).astype(bool)
    out = rgb.copy()
    out[bg] = rgb[bg] * (1.0 - ALPHA_UNWALKABLE) + UNWALKABLE_RGB * ALPHA_UNWALKABLE
    return np.round(out).astype(np.uint8)


def _div_rgba(values: np.ndarray, vmin: float, vmax: float, *,
              alpha_near: float = ALPHA_NEAR, alpha_far: float = ALPHA_FAR) -> np.ndarray:
    """数值 → RGBA：发散色表（红 = 高、蓝 = 低），`NaN` 全透明。

    `vmin / vmax` 不一定对称：logit 图是 `±vlim`，概率图是 `0.5 ± (σ(vlim) − 0.5)` —— 两端
    跟 logit 图用**同一个 `vlim`** 换算，所以两张图哪几格饱和到顶是完全一样的，只是读数不同。

    **透明度跟着"离中点多远"走**（`|v − 中点| / 半幅`）：中位附近那一大片白不透明度只有
    `alpha_near`，雷达的小地图、墙、路都透得出来；越红 / 越蓝越实，到头是 `alpha_far`。
    平铺一个大的 alpha 会把底图盖死，平铺一个小的 alpha 又会让热点看不见。
    """
    center = 0.5 * (vmin + vmax)
    half = max(0.5 * (vmax - vmin), 1e-12)
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    valid = np.isfinite(values)
    rgba = (matplotlib.colormaps[CMAP_DIFF](norm(np.where(valid, values, center))) * 255.0)
    rgba = rgba.astype(np.uint8)
    far = np.clip(np.abs(np.where(valid, values, center) - center) / half, 0.0, 1.0)
    a = alpha_near + (alpha_far - alpha_near) * far
    rgba[..., 3] = np.where(valid, np.round(a * 255.0), 0).astype(np.uint8)
    return rgba


def _div_mappable(vmin: float, vmax: float) -> ScalarMappable:
    """色标用**独立的** `ScalarMappable`：贴上去的是 0..255 的 RGBA，直接 `colorbar(im)`
    会把色标标成像素值而不是场值。"""
    return ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax),
                          cmap=matplotlib.colormaps[CMAP_DIFF])


def _unwalkable_entry() -> tuple[str, object]:
    """图例里"不可走"那一格：和 `radar_with_unwalkable` 混出来的颜色一致。"""
    return ("not walkable (radar background)",
            tuple(UNWALKABLE_RGB * ALPHA_UNWALKABLE / 255.0))


def _mask_rgba(values: np.ndarray) -> np.ndarray:
    """`mask` 画布 → RGBA：能走 = 琥珀色，不能走全透明（露底下的暗红）。"""
    rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = MASK_RGBA.astype(np.uint8)
    rgba[..., 3] = np.where(values > 0, int(ALPHA_MASK * 255), 0)
    return rgba


def _radar_panel(ax, frame: MapFrame, title: str, *, mask: np.ndarray | None = None,
                 grid: int = GRID) -> None:
    """铺雷达底图。给了 `mask` 就把不可走的部分染成暗红（见 `radar_with_unwalkable`）。"""
    img = radar_rgba(frame)[..., :3] if mask is None else radar_with_unwalkable(frame, mask, grid)
    ax.imshow(img, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11, color=TEXT_COLOR)
    for s in ax.spines.values():
        s.set_color("#444")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#0b0e14")
    plt.close(fig)
    return path


def _legend_row(fig, entries: Sequence[tuple[str, object]], *, y: float,
                fontsize: float = 10) -> None:
    """底部横排的色块图例。`entries` = `[(说明, 颜色), …]`。

    用图例而不是靠标题里的简写：红 / 白 / 蓝 / 暗红各是什么意思，必须写在图上，否则拿到
    PNG 的人只能猜。
    """
    handles = [Patch(facecolor=c, edgecolor="#666", linewidth=0.6, label=t)
               for t, c in entries]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=len(handles), frameon=False, fontsize=fontsize,
               handlelength=1.1, handleheight=1.0, columnspacing=1.8,
               labelcolor=TEXT_COLOR)


# ═══════════════════════════════════════════════════════════════════════════
# 交付图：mask / logit（一片场）
# ═══════════════════════════════════════════════════════════════════════════


def figure_mask(frame: MapFrame, mask: np.ndarray, path: str | Path, *,
                grid: int = GRID) -> Path:
    """能走 / 不能走，压在雷达上。只有两档：琥珀 = 能走，暗红 = 雷达背景。"""
    canvas = to_canvas(frame, mask.astype(np.float64), grid, fill=0.0)
    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0b0e14")
    _radar_panel(ax, frame, f"{frame.name}  walkable cells ({grid}x{grid})  "
                 f"{int((mask > 0).sum())}/{grid * grid}", mask=mask, grid=grid)
    ax.imshow(_mask_rgba(canvas), interpolation="nearest")
    _legend_row(fig, (
        ("walkable (radar canvas)", tuple(MASK_RGBA / 255.0)),
        ("not walkable (radar background)",
         tuple(UNWALKABLE_RGB * ALPHA_UNWALKABLE / 255.0)),
    ), y=0.045)
    return _save(fig, Path(path))


def _figure_field(
    frame: MapFrame, values: np.ndarray, path: str | Path, *,
    vmin: float, vmax: float, title: str, cbar_label: str,
    ticks: Sequence[float], tick_format: str,
    entries: Sequence[tuple[str, object]],
    grid: int = GRID, mask: np.ndarray | None = None, note: str = "",
) -> Path:
    """一张发散场图：`values` 压在雷达底图上 + 右侧色标 + 底部图例。两张交付图共用。

    `vmin / vmax` 决定色标两端（不必对称，见 `_div_rgba`）；`ticks` 的标签用
    `tick_format.format(x)`，所以 logit 图是 `{:+.2f}`、概率图是 `{:.2f}`。
    """
    radar = radar_rgba(frame)[..., :3] if mask is None else radar_with_unwalkable(
        frame, mask, grid)
    fig, ax = plt.subplots(figsize=(8.8, 8.8), facecolor="#0b0e14")
    fig.subplots_adjust(left=0.02, right=0.90, top=0.91, bottom=0.10)
    ax.imshow(radar, interpolation="nearest")
    ax.imshow(_div_rgba(to_canvas(frame, values, grid), vmin, vmax), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#444")
    ax.set_title(title, fontsize=12, color=TEXT_COLOR, pad=8)
    cb = fig.colorbar(_div_mappable(vmin, vmax), ax=ax, fraction=0.046, pad=0.02,
                      ticks=ticks)
    cb.set_ticklabels([tick_format.format(x) for x in ticks])
    cb.ax.tick_params(labelsize=9, colors=TEXT_COLOR)
    cb.set_label(cbar_label, fontsize=9, color=TEXT_COLOR)
    _legend_row(fig, entries, y=0.04)
    if note:
        fig.text(0.5, 0.012, note, ha="center", fontsize=8, color="#9aa4b2")
    return _save(fig, Path(path))


def figure_logit(frame: MapFrame, z: np.ndarray, path: str | Path, *,
                 vlim: float, grid: int = GRID,
                 mask: np.ndarray | None = None, note: str = "") -> Path:
    """交付图：`z − 该图中位数`，整张图**一片场**。

    红 = 这个位置比这张图的中位站位**更占优**（站在这儿的人更常是对枪的赢家）。
    `note` 写在对数的数字上（"每格 0.25 m / 数据集 252k 对"这类），不占画面。
    """
    v = z[np.isfinite(z)]
    entries: list[tuple[str, object]] = [
        ("better than the median spot", matplotlib.colormaps[CMAP_DIFF](1.0)),
        ("worse", matplotlib.colormaps[CMAP_DIFF](0.0)),
    ]
    if mask is not None:
        entries.append(_unwalkable_entry())
    return _figure_field(
        frame, z, path, vmin=-vlim, vmax=vlim, entries=entries, grid=grid, mask=mask,
        note=note,
        title=(f"{frame.name}   ·   duel logit   ·   mean {v.mean():+.2f}   ·   "
               f"{100.0 * (v > 0).mean():.0f}% of cells above median"),
        cbar_label="logit − map median",
        ticks=np.linspace(-vlim, vlim, 5), tick_format="{:+.2f}",
    )


def figure_sigmoid(frame: MapFrame, p: np.ndarray, path: str | Path, *,
                   lo: float, hi: float, grid: int = GRID,
                   mask: np.ndarray | None = None, note: str = "") -> Path:
    """交付图：`σ(z − 该图中位数)`，也就是 `logit.png` 换到概率刻度。

    红 = 站在这儿的人赢下"站在中位站位的人"的概率**高于一半**。读数和 `logit.png` 一一对应
    （`σ` 单调），只是换成"几成胜率"更好跟人讲。

    为什么不画 `σ(z 原值)`：`z` 的绝对水平不可辨识（把一张图整体 +c，成对损失分毫不变），
    `σ(原值)` 会跟着那个自由常数整体平移，画出来没有意义。减掉中位数之后 0.5 有确切含义
    —— 和中位站位对枪赢一半 —— 而且 `σ(z_k − z_v)` 本来就是模型对"这一枪"的预测。

    `lo / hi` 是色标两端（以 0.5 为中心），由 `export.prob_scale(vlim)` 按 logit 图的同一个
    `vlim` 换算，所以两张图饱和到顶的格子完全一致。
    """
    v = p[np.isfinite(p)]
    entries: list[tuple[str, object]] = [
        ("more likely to win than the median spot", matplotlib.colormaps[CMAP_DIFF](1.0)),
        ("less likely", matplotlib.colormaps[CMAP_DIFF](0.0)),
    ]
    if mask is not None:
        entries.append(_unwalkable_entry())
    return _figure_field(
        frame, p, path, vmin=lo, vmax=hi, entries=entries, grid=grid, mask=mask,
        note=note,
        title=(f"{frame.name}   ·   win prob vs. map median   ·   mean {v.mean():.2f}   ·   "
               f"p1–p99 {np.percentile(v, 1.0):.2f}–{np.percentile(v, 99.0):.2f}"),
        cbar_label="P(win) vs. the median spot  =  σ(logit − median)",
        ticks=np.linspace(lo, hi, 5), tick_format="{:.2f}",
    )
