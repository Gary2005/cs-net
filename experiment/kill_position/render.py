"""把 256² 栅格贴到 CS2 雷达底图上（坐标变换和 `app/radar.py` 完全一致）。

**"能走"只有一张图**（两队合并）；**概率是一个队伍一张**（CT / T），两张图共用同一个
色标，所以能直接对看"同一个位置，CT 站 vs T 站差多少"。

两个坐标系之间只有一条链，`data.MapFrame` 已经写死了：

    [0,1] 格子 (i, j) → 世界 (HU) → 雷达像素 (px, py) = ((x - pos_x)/scale, (pos_y - y)/scale)

渲染走的是**反查**：先把雷达画布上每个像素的中心反解回 `[0,1]²`，落在哪个格子就取哪个
格子的值（`MapFrame.radar_cells`）。比正着画多边形省事，也不会漏缝 —— 每个雷达像素都
一定被处理一次。代价是 `[0,1]²` 只覆盖 ±5000 HU：格子大小 10000/256 ≈ 39 HU，而雷达
上 1 像素 = `scale` HU（4.4~7 HU），所以**一个格子约占 6~9 个雷达像素**，肉眼能看出格子
边界，这是故意的（说明分辨率是 256 而不是 1024）。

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

from experiment.kill_position.data import GRID, MapFrame, radar_rgba   # noqa: E402

#: `prob` 用的色表。turbo 是 esports 热力图那种蓝→红，比 viridis 更容易看出"热点"。
CMAP_PROB = "turbo"
#: 差值（CT − T）用的发散色表：红 = CT 高，蓝 = T 高，白 = 一样。
CMAP_DIFF = "RdBu_r"
#: `mask`（"能走"）的单色：琥珀色，压在雷达的灰蓝色上调子上一眼能分开。
MASK_RGBA = np.array([255, 202, 61], dtype=np.float32)
#: 叠加层的不透明度。太高就看不清雷达的墙，太低就看不清热力图。
ALPHA_MASK = 0.55
ALPHA_PROB = 0.80
#: **这一队没站过**的格子（但整体能走）：中性灰。用来把"有实测支撑的格子"和"纯外推的
#: 格子"分开，见 `_prob_rgba` 的 `support` 参数。
NO_SUPPORT_RGB = np.array([128, 132, 140], dtype=np.float32)
NO_SUPPORT_ALPHA = 0.55


def to_canvas(frame: MapFrame, arr: np.ndarray, grid: int = GRID,
              *, fill: float = np.nan) -> np.ndarray:
    """`(G, G)` 栅格 → `(size, size)` 的雷达画布（反查；出界处填 `fill`）。"""
    i, j, ok = frame.radar_cells(grid)
    out = np.full((frame.size, frame.size), fill, dtype=np.float64)
    out[ok] = np.asarray(arr, dtype=np.float64)[j[ok], i[ok]]
    return out


def _prob_rgba(values: np.ndarray, vmin: float, vmax: float,
               *, alpha: float = ALPHA_PROB,
               support: np.ndarray | None = None) -> np.ndarray:
    """数值 → RGBA uint8；`NaN`（不可走）全透明。

    `support`（可选，同形状的 bool）是"**这一队真的在这站过**"的格子：那里用色表上色，
    其余能走的格子涂成中性灰（外推）。不传就全都上色。

    为什么需要它：全量数据上 94%~99.8% 的可走格子两队都站过，但**总有边角只有一队去过**
    （6 张图各有 1~370 格，见 `export.team_effect`），那些格子的值纯靠模型外推。把外推的
    部分标出来，读数时才知道哪块能信。
    """
    cmap = matplotlib.colormaps[CMAP_PROB]
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    valid = np.isfinite(values)
    safe = np.where(valid, values, vmin)
    rgba = (cmap(norm(safe)) * 255.0).astype(np.uint8)
    rgba[..., 3] = np.where(valid, int(alpha * 255), 0)
    if support is not None:
        extra = valid & ~np.asarray(support, dtype=bool)
        rgba[extra, :3] = NO_SUPPORT_RGB.astype(np.uint8)
        rgba[..., 3] = np.where(extra, int(NO_SUPPORT_ALPHA * 255), rgba[..., 3])
    return rgba


def _div_rgba(values: np.ndarray, vlim: float, *, alpha: float = ALPHA_PROB) -> np.ndarray:
    """差值 → RGBA：发散色表、以 0 为中心（红 = 正、蓝 = 负），`NaN` 全透明。"""
    norm = Normalize(vmin=-vlim, vmax=vlim, clip=True)
    valid = np.isfinite(values)
    rgba = (matplotlib.colormaps[CMAP_DIFF](norm(np.where(valid, values, 0.0))) * 255.0)
    rgba = rgba.astype(np.uint8)
    rgba[..., 3] = np.where(valid, int(alpha * 255), 0)
    return rgba


def _div_mappable(vlim: float) -> ScalarMappable:
    return ScalarMappable(norm=Normalize(vmin=-vlim, vmax=vlim),
                          cmap=matplotlib.colormaps[CMAP_DIFF])


def _mask_rgba(values: np.ndarray) -> np.ndarray:
    rgba = np.zeros(values.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = MASK_RGBA.astype(np.uint8)
    rgba[..., 3] = np.where(values > 0, int(ALPHA_MASK * 255), 0)
    return rgba


def _prob_mappable(vmin: float, vmax: float) -> ScalarMappable:
    """色标用**独立的** `ScalarMappable`：贴上去的 RGBA 图 `imshow` 之后是 0..255 的
    uint8，直接 `colorbar(im)` 会把色标标成像素值（0~255）而不是概率。"""
    return ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax),
                          cmap=matplotlib.colormaps[CMAP_PROB])


def _radar_panel(ax, frame: MapFrame, title: str) -> None:
    ax.imshow(radar_rgba(frame)[..., :3], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=11)
    for s in ax.spines.values():
        s.set_color("#444")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="#0b0e14")
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════
# 三张图
# ═══════════════════════════════════════════════════════════════════════════


def figure_mask(frame: MapFrame, mask: np.ndarray, path: str | Path, *,
                grid: int = GRID, note: str = "") -> Path:
    """交付物 ①：训练数据出现过 / 没出现过的格子，压在雷达上。"""
    canvas = to_canvas(frame, mask.astype(np.float64), grid, fill=0.0)
    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#0b0e14")
    _radar_panel(ax, frame, f"{frame.name}  train-data cells ({grid}x{grid})  walkable"
                 f" {int((mask > 0).sum())}/{grid * grid}")
    ax.imshow(_mask_rgba(canvas), interpolation="nearest")
    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=8, color="#9aa4b2")
    return _save(fig, Path(path))


def figure_prob(frame: MapFrame, prob: np.ndarray, path: str | Path, *,
                vmin: float, vmax: float, grid: int = GRID, team: str = "",
                support: np.ndarray | None = None,
                title: str | None = None, note: str = "") -> Path:
    """交付物 ②：模型给每个能走的格子算的概率，压在雷达上（**一个队伍一张**）。

    `support` 是"这一队真在这站过"的格子；其余能走的格子涂灰（外推），见 `_prob_rgba`。
    """
    canvas = to_canvas(frame, prob, grid)
    sup_canvas = None if support is None else to_canvas(frame, support.astype(np.float64),
                                                        grid, fill=0.0) > 0.5
    fig, ax = plt.subplots(figsize=(7.6, 7), facecolor="#0b0e14")
    _radar_panel(ax, frame, title or f"{frame.name}  {team}  P(obtainable kill)")
    ax.imshow(_prob_rgba(canvas, vmin, vmax, support=sup_canvas), interpolation="nearest")
    cb = fig.colorbar(_prob_mappable(vmin, vmax), ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("P(kill obtainable | standing here)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=8, color="#9aa4b2")
    return _save(fig, Path(path))


def figure_prob_plain(prob: np.ndarray, path: str | Path, *,
                      vmin: float, vmax: float, title: str = "",
                      support: np.ndarray | None = None,
                      note: str = "") -> Path:
    """同一份概率，不带雷达底图（看数值结构用；`origin="lower"` 让 +y 朝上）。"""
    fig, ax = plt.subplots(figsize=(6.4, 6), facecolor="#0b0e14")
    # 直接拼 RGBA 再 `imshow`：`NaN`（不可走）会自动落成全透明，`support=False` 落成灰，
    # 色标用独立的 `ScalarMappable`（否则会被标成 0~255 的像素值）。
    rgba = _prob_rgba(np.asarray(prob, dtype=np.float64), vmin, vmax, support=support)
    ax.imshow(rgba, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest")
    ax.set_facecolor("#0b0e14")
    ax.set_xlabel("x (normalized, [0,1])")
    ax.set_ylabel("y (normalized, [0,1])")
    ax.set_title(title, fontsize=10)
    cb = fig.colorbar(_prob_mappable(vmin, vmax), ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("P", fontsize=9)
    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=8, color="#9aa4b2")
    return _save(fig, Path(path))


def figure_summary(frame: MapFrame, mask: np.ndarray, prob: dict[int, np.ndarray],
                   empirical: dict[int, np.ndarray], path: str | Path, *,
                   vmin: float, vmax: float, grid: int = GRID,
                   teams: tuple[str, ...] = ("CT", "T"),
                   support: dict[int, np.ndarray] | None = None,
                   subtitle: str = "") -> Path:
    """一张图看全（2×3）：

        雷达                  | 能走的格子（两队合并） | 训练数据经验均值 CT
        模型 CT                | 模型 T                 | 训练数据经验均值 T

    上面一行是"条件"，下面一行是 CT / T 的模型 vs 实测。六个面板共用同一个色标。

    ⚠ 模型面板里**这一队没站过的格子涂灰**（外推，见 `_prob_rgba` 的 `support`）；
    实测面板本来就只有这一队站过的格子有颜色，其余是空的。所以"模型那两格看起来像
    复制粘贴"不一定是模型没用队伍 —— 先看灰色区域有多大。
    """
    radar = radar_rgba(frame)[..., :3]
    m_canvas = to_canvas(frame, mask.astype(np.float64), grid, fill=0.0)
    p_canvas = {t: to_canvas(frame, prob[t], grid) for t in range(len(teams))}
    e_canvas = {t: to_canvas(frame, empirical[t], grid) for t in range(len(teams))}
    sup_canvas = {
        t: to_canvas(frame, support[t].astype(np.float64), grid, fill=0.0) > 0.5
        for t in range(len(teams))
    } if support is not None else {t: None for t in range(len(teams))}

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 12.4), facecolor="#0b0e14")
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#444")
    ax_radar, ax_mask, ax_ect, ax_pct, ax_pt, ax_et = axes.ravel()

    ax_radar.imshow(radar, interpolation="nearest")
    ax_radar.set_title(f"{frame.name}  radar", fontsize=11)
    ax_mask.imshow(radar, interpolation="nearest")
    ax_mask.imshow(_mask_rgba(m_canvas), interpolation="nearest")
    ax_mask.set_title(f"walkable cells ({int((mask > 0).sum())})", fontsize=11)

    for ax, t, nm in ((ax_pct, 0, teams[0]), (ax_pt, 1, teams[1])):
        ax.imshow(radar, interpolation="nearest")
        ax.imshow(_prob_rgba(p_canvas[t], vmin, vmax, support=sup_canvas[t]),
                  interpolation="nearest")
        n_sup = int(support[t].sum()) if support is not None else int(mask.sum())
        ax.set_title(f"model  {nm}  P(obtainable kill)  ·  {n_sup} cells with {nm} data",
                     fontsize=10)
    for ax, t, nm in ((ax_ect, 0, teams[0]), (ax_et, 1, teams[1])):
        ax.imshow(radar, interpolation="nearest")
        ax.imshow(_prob_rgba(e_canvas[t], vmin, vmax), interpolation="nearest")
        ax.set_title(f"train-data empirical  {nm}", fontsize=11)

    cb = fig.colorbar(_prob_mappable(vmin, vmax), ax=[ax_pct, ax_pt, ax_ect, ax_et],
                      fraction=0.018, pad=0.01)
    cb.set_label("P", fontsize=9)
    if subtitle:
        fig.suptitle(subtitle, fontsize=10, color="#9aa4b2", y=0.035)
    return _save(fig, Path(path))


def figure_labels(frame: MapFrame, probs: dict[str, dict[int, np.ndarray]],
                  path: str | Path, *, labels: Sequence[str],
                  scales: dict[str, tuple[float, float]], vlim: dict[str, float],
                  grid: int = GRID, teams: tuple[str, ...] = ("CT", "T"),
                  row_notes: dict[str, str] | None = None, note: str = "") -> Path:
    """**跨标签**对比一张图：一行一个标签，三列 = 模型 CT | 模型 T | CT − T。

    这张图的用途是回答"换个标签，两队分得开一点吗"：

    * 前两列看**结构**（热区在不在同一个地方）；
    * 第三列是**差值**，发散色表以 0 为中心 —— 白色就是"这格两队一样"，红/蓝越深差越大。
      这一列是唯一能一眼看出"区分够不够大"的图；`±p99|Δ|` 写在标题里。

    ⚠ **每一行有自己的色标**：不同标签的概率范围差一个量级（`can_kill` 0.03~0.6、
    `next_kill` 0.005~0.15），共用一条色标就只剩一片同色。所以跨行只能比结构和差值，
    不能比"颜色浓淡"；每行的范围印在色标条上。
    """
    radar = radar_rgba(frame)[..., :3]
    n = len(labels)
    fig, axes = plt.subplots(n, 3, figsize=(15.6, 4.8 * n), facecolor="#0b0e14",
                             squeeze=False)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#444")

    for r, lab in enumerate(labels):
        vmin, vmax = scales[lab]
        for c, t in enumerate((0, 1)):
            ax = axes[r, c]
            ax.imshow(radar, interpolation="nearest")
            ax.imshow(_prob_rgba(to_canvas(frame, probs[lab][t], grid), vmin, vmax),
                      interpolation="nearest")
            extra = f"  ·  {row_notes[lab]}" if c == 0 and row_notes else ""
            ax.set_title(f"{lab}  ·  model {teams[t]}{extra}", fontsize=10)
        cb = fig.colorbar(_prob_mappable(vmin, vmax), ax=[axes[r, 0], axes[r, 1]],
                          fraction=0.035, pad=0.01)
        cb.set_label(f"P ∈ [{vmin:.3f}, {vmax:.3f}]", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        ax = axes[r, 2]
        ax.imshow(radar, interpolation="nearest")
        ax.imshow(_div_rgba(to_canvas(frame, probs[lab][0] - probs[lab][1], grid),
                            vlim[lab]), interpolation="nearest")
        ax.set_title(f"{lab}  ·  {teams[0]} − {teams[1]}  ·  ±{vlim[lab]:.3f} (p99)",
                     fontsize=10)

    if note:
        fig.text(0.5, 0.02, note, ha="center", fontsize=8, color="#9aa4b2")
    return _save(fig, Path(path))
