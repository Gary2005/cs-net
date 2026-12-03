"""推理 + 交付：每张图产出 `mask.npy`（一张，合并队伍）+ `prob_ct/prob_t.npy` + 图。

## 交付物（`out/<map>/` 下）

    mask.npy    (256, 256) bool        训练数据有没有在这里出现过（"能不能走"的下界）
                                       **不分队伍**：两队合并，一张图
    prob_ct.npy (256, 256) float32     CT 站在这格的可获得击杀概率；**不可走 = NaN**
    prob_t.npy  (256, 256) float32     T  站在这格的
    grid.npz    xc/yc/mask/prob_ct/prob_t/counts_ct/counts_t/empirical_ct/empirical_t
    meta.json   坐标链、数据来源、指标、数组方向（给别的程序读）
    mask.png                mask 叠雷达
    prob_ct.png / prob_t.png 两张概率图叠雷达（带色标）
    prob_ct_plain.png / prob_t_plain.png   裸热图（+y 朝上）
    summary.png             雷达 | mask | 模型 CT | 模型 T | 实测 CT | 实测 T（2×3）

同一份权重只换 `team` 的输入，所以两张图**共享一切别的条件**（同一张图的 embedding、
同一个位置函数）—— 它们的差别就是"队伍"这一个变量，这正是要看的。

概率是在**格子中心**上算的：`(i + 0.5) / 256`。格子内其他点的值模型并没有算过 ——
39 HU 见方的格子，热力图给的是这一格的代表值。

色标是**跨图、跨队伍统一**的（`out/manifest.json` 的 `scale`）：每张图各自按自己的
min/max 归一的话，6 张图 × CT/T 之间的颜色就没法比了。范围取所有图所有可走格子的
`p1 ~ p99`。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiment.kill_position import render
from experiment.kill_position.data import (
    GRID,
    N_TEAMS,
    TEAM_NAMES,
    MapFrame,
    MapScan,
    cell_centers,
    map_frame,
)
from experiment.kill_position.train import binary_report, pearson, write_json

#: 算"经验均值"时至少要几行才参与相关性统计（1~2 行的格子全是噪声）。
MIN_CELL_ROWS = 5


def predict_map(model: torch.nn.Module, frame: MapFrame, team: int, grid: int = GRID,
                *, device: torch.device | None = None) -> np.ndarray:
    """一张图 + 一个队伍 → 整张 `(G, G)` 概率（`[j, i]`，`j` = y）。不遮罩。"""
    device = device or next(model.parameters()).device
    xc, yc = cell_centers(grid)
    xx, yy = np.meshgrid(xc, yc)                     # (G,G)，都是 [j, i]
    xy = torch.from_numpy(
        np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    )
    mid = torch.full((xy.shape[0],), frame.map_id, dtype=torch.long)
    tid = torch.full((xy.shape[0],), int(team), dtype=torch.long)

    model.eval()
    out: list[torch.Tensor] = []
    with torch.no_grad():
        for a in range(0, xy.shape[0], 1 << 18):
            out.append(torch.sigmoid(model(xy[a:a + (1 << 18)].to(device),
                                           mid[a:a + (1 << 18)].to(device),
                                           tid[a:a + (1 << 18)].to(device))))
    return torch.cat(out).float().cpu().numpy().reshape(grid, grid)


def row_metrics(model: torch.nn.Module, scan: MapScan,
                device: torch.device | None = None) -> dict:
    """在这张图的训练行上再见一次（**训练集拟合度**，不是泛化 —— 泛化看 holdout）。"""
    device = device or next(model.parameters()).device
    ps: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for a in range(0, scan.n_rows, 1 << 18):
            b = slice(a, a + (1 << 18))
            xy = torch.from_numpy(scan.x[b])
            mid = torch.full((xy.shape[0],), scan.map_id, dtype=torch.long)
            tid = torch.from_numpy(scan.team[b].astype(np.int64))
            ps.append(torch.sigmoid(model(xy.to(device), mid.to(device), tid.to(device)))
                      .float().cpu().numpy())
    p = np.concatenate(ps) if ps else np.zeros(0)
    out = binary_report(scan.y, p)
    out["by_team"] = {}
    for t in range(N_TEAMS):
        sel = scan.team == t
        if int(sel.sum()) >= 2:
            out["by_team"][str(t)] = binary_report(scan.y[sel], p[sel])
    return out


def cell_metrics(prob: np.ndarray, scan: MapScan, team: int) -> dict:
    """模型热力图 vs 训练数据的格子经验均值（`sums / counts`，**只算这一队**）。"""
    counts = scan.counts[int(team)].astype(np.float64)
    emp = scan.empirical(int(team))
    ok = (counts >= MIN_CELL_ROWS) & np.isfinite(prob)
    if ok.sum() < 3:
        return {"cells_scored": int(ok.sum()), "pearson": None, "mae": None}
    a, b = prob[ok], emp[ok]
    return {
        "cells_scored": int(ok.sum()),
        "pearson": pearson(a, b),
        "mae": float(np.mean(np.abs(a - b))),
    }


def team_effect(prob: dict[int, np.ndarray], scan: MapScan) -> dict:
    """两张图到底差多少、差得对不对 —— 判断"队伍这一维有没有意义"的判据。

    为什么可能几乎不差：**队伍和位置在数据里共线**。样本小的时候一个格子里通常只有一支
    队伍站过（CT 的架点 / T 的推进路线不重叠），"同一个人站在同一格、只换队伍"这件事
    在数据里没发生过，模型没有任何信息去区分它 —— 两张图自然一样。这是**可辨识性**
    问题，不是 bug。全量数据上这条已经不成立了：6 张图各有 **94%~99.8% 的可走格子
    两队都站过**（4,283~6,167 格，其中各 ≥10 行的 4,233~5,807 格）。

    ⚠ `pearson` 不是"两张图像不像"，它由三个 std 唯一决定
    （`r = (σct² + σt² − σd²) / (2σctσt)`）：`r = 1` 表示队伍完全不改变输出，
    `r ≈ 0` 表示"换个队伍的差"和"换个位置的差"一样大。实测 σd ≈ 0.12、
    σ ≈ 0.07~0.13，所以 r 落在 −0.09~0.30 是**应该的**，不代表队伍维失效。

    要知道这个差**对不对**，看 `diff_vs_empirical`：模型的两队差 vs 训练数据的经验
    两队差（只在两队各 ≥10 行的格子上比，否则经验差自己被抽样噪声主导）。实测
    r = 0.67~0.88 —— 队伍这一维真的学到了东西，而不只是给整张图加了个常数。
    """
    ct, tt = prob[0], prob[1]
    ok = scan.mask & np.isfinite(ct) & np.isfinite(tt)
    if not ok.any():
        return {"cells_with_both_teams": 0, "max_abs_diff": None}
    d = ct[ok] - tt[ok]
    both = (scan.counts[0] > 0) & (scan.counts[1] > 0)
    both10 = (scan.counts[0] >= 10) & (scan.counts[1] >= 10)
    #: 两队各 ≥10 行 ⇒ 两个经验均值都有限，不用再挡 NaN
    md, ed = (ct - tt)[both10], (scan.empirical(0) - scan.empirical(1))[both10]
    return {
        "cells_with_both_teams": int(both.sum()),
        "cells_with_both_teams_10rows": int(both10.sum()),
        "max_abs_diff": float(np.abs(d).max()),
        "mean_abs_diff": float(np.abs(d).mean()),
        "pearson": pearson(ct[ok], tt[ok]),
        "diff_vs_empirical": {
            "cells": int(both10.sum()),
            "pearson": pearson(md, ed) if md.size >= 3 else None,
            "mae": float(np.abs(md - ed).mean()) if md.size else None,
        },
        "note": ("pearson 是同一格上 CT/T 两图的相关系数：1 = 队伍不影响输出，"
                 "0 = 换队伍的差和换位置一样大；差得对不对看 diff_vs_empirical"),
    }


def export_map(
    model: torch.nn.Module,
    scan: MapScan,
    cfg: dict,
    out_dir: str | Path,
    *,
    vmin: float,
    vmax: float,
    grid: int = GRID,
    draw: bool = True,
    probs: dict[int, np.ndarray] | None = None,
    model_metrics: dict | None = None,
    n_maps_trained: int = 1,
) -> dict:
    """一张图的全部产物，返回它的 meta dict。"""
    out = Path(out_dir) / scan.name
    out.mkdir(parents=True, exist_ok=True)
    frame = map_frame(scan.name)

    #: `{team: (G,G)}`；不传就算一遍（整张图 2×65536 次前向，可以忽略）
    if probs is None:
        probs = {t: predict_map(model, frame, t, grid) for t in range(N_TEAMS)}

    mask = scan.mask                                   # (G,G) bool，两队合并
    prob = {t: np.where(mask, probs[t], np.nan).astype(np.float32) for t in range(N_TEAMS)}
    counts_all = scan.counts_all
    #: "这一队真在这站过"的格子。图里**只在这涂色**，其余能走的格子涂灰（外推）。
    #: 数据文件仍然覆盖整个 mask（按任务要求：每个能走的格子都要有值）。
    support = {t: scan.counts[t] > 0 for t in range(N_TEAMS)}
    emp = {t: np.where(mask, scan.empirical(t), np.nan).astype(np.float32)
           for t in range(N_TEAMS)}
    xc, yc = cell_centers(grid)

    np.save(out / "mask.npy", mask)
    for t in range(N_TEAMS):
        np.save(out / f"prob_{TEAM_NAMES[t].lower()}.npy", prob[t])
    np.savez_compressed(
        out / "grid.npz",
        xc=xc, yc=yc, mask=mask,
        prob_ct=prob[0], prob_t=prob[1],
        counts_ct=scan.counts[0].astype(np.uint32), counts_t=scan.counts[1].astype(np.uint32),
        empirical_ct=emp[0], empirical_t=emp[1],
    )

    rows = row_metrics(model, scan)
    cells = {str(t): cell_metrics(prob[t], scan, t) for t in range(N_TEAMS)}
    data_cfg = cfg.get("data") or {}
    meta = {
        "map": scan.name,
        "map_id": int(scan.map_id),
        "grid": int(grid),
        "label": str(data_cfg.get("label", "can_kill")),
        "teams": list(TEAM_NAMES),
        "what": ("P(label | player standing here, team) predicted by KillPositionMLP; "
                 "mask.npy is merged over both teams"),
        # ── 数组方向：最容易踩的一点 ──────────────────────────────────────
        "array_convention": {
            "shape": [int(grid), int(grid)],
            "index": "[j, i]：j = y 格（0 = y01≈0，地图下方），i = x 格（0 = x01≈0）",
            "cell_i": f"x01 ∈ [i/{grid}, (i+1)/{grid})，中心 = (i+0.5)/{grid}",
            "cell_j": f"y01 ∈ [j/{grid}, (j+1)/{grid})，中心 = (j+0.5)/{grid}",
            "display": "plt.imshow(arr, origin='lower', extent=(0,1,0,1)) 与雷达同向",
            "prob_files": "prob_ct.npy / prob_t.npy 各一张；mask.npy 两队合并，只有一张",
            "prob_nan": "mask == False 处是 NaN（不可走 / 训练数据没出现过）",
        },
        "coord": {
            "x01_to_world": "world_x = (x01*2-1) * MAP_RANGE_X + MAP_CENTER.x",
            "y01_to_world": "world_y = (y01*2-1) * MAP_RANGE_Y + MAP_CENTER.y",
            "map_center": list(frame.center),
            "range": [frame.range_x, frame.range_y],
            "world_to_radar_px": "(x - pos_x)/scale, (pos_y - y)/scale  （同 app/radar.py）",
            "radar": {
                "pos_x": frame.pos_x, "pos_y": frame.pos_y,
                "scale": frame.scale, "size": frame.size, "image": frame.image,
            },
        },
        "data": {
            "root": str(data_cfg.get("root", "")),
            "split": str(data_cfg.get("split", "train")),
            "files": int(scan.n_files),
            "rows_all": int(counts_all.sum()),
            "rows_used_for_fit": int(scan.n_rows),
            "rows_by_team": {TEAM_NAMES[t]: int(scan.counts[t].sum()) for t in range(N_TEAMS)},
        },
        "cells": {
            "walkable": int(mask.sum()),
            "total": int(grid * grid),
            **{f"walkable_{TEAM_NAMES[t]}": int((scan.counts[t] > 0).sum())
               for t in range(N_TEAMS)},
            **{f"prob_{TEAM_NAMES[t]}_min": float(np.nanmin(prob[t]))
               for t in range(N_TEAMS)},
            **{f"prob_{TEAM_NAMES[t]}_max": float(np.nanmax(prob[t]))
               for t in range(N_TEAMS)},
        },
        "metrics": {
            "rows_train_fit": rows,
            "cells_vs_empirical": cells,
            "team_effect": team_effect(prob, scan),
        },
    }
    write_json(out / "meta.json", meta)

    if draw:
        h = (model_metrics or {}).get("holdout") or {}
        bits = [f"{scan.name}", f"label={meta['label']}"]
        if h:
            bits.append(f"holdout AUC {h['auc']:.3f} (n={h['n']:,})")
        for t in range(N_TEAMS):
            c = cells[str(t)]
            if c.get("pearson") is not None:
                bits.append(f"{TEAM_NAMES[t]} cell r {c['pearson']:.3f}")
        cell_hu = 2.0 * frame.range_x / grid
        mask_note = (f"{int(counts_all.sum()):,} rows from {scan.n_files} train files  ·  "
                     f"1 cell = {cell_hu:.0f} HU ≈ {cell_hu * 0.0254:.1f} m  ·  "
                     f"indexed [j, i] (j = y), display with origin='lower'")
        base_note = (f"trained on {n_maps_trained} map{'s' if n_maps_trained != 1 else ''}"
                     f"{' (de_nuke / de_overpass excluded)' if n_maps_trained < 8 else ''}"
                     f"  ·  colour scale shared across maps/teams: P ∈ [{vmin:.3f}, {vmax:.3f}]")
        render.figure_mask(frame, mask, out / "mask.png", grid=grid, note=mask_note)
        for t in range(N_TEAMS):
            nm = TEAM_NAMES[t]
            prob_note = (f"grey = {nm} never stood there ({int(support[t].sum())} of "
                         f"{int(mask.sum())} walkable cells have {nm} data; grey is extrapolated)"
                         f"  ·  {base_note}")
            render.figure_prob(frame, prob[t], out / f"prob_{nm.lower()}.png",
                               vmin=vmin, vmax=vmax, grid=grid, note=prob_note,
                               team=nm, support=support[t])
            render.figure_prob_plain(prob[t], out / f"prob_{nm.lower()}_plain.png",
                                     vmin=vmin, vmax=vmax,
                                     title=f"{scan.name}  {nm}  model P({meta['label']})",
                                     support=support[t], note=prob_note)
        render.figure_summary(frame, mask, prob, emp, out / "summary.png", vmin=vmin,
                              vmax=vmax, grid=grid, support=support,
                              subtitle="  ·  ".join(bits))
    return meta


def prob_scale(probs: dict[str, dict[int, np.ndarray]], *, lo: float = 1.0, hi: float = 99.0
               ) -> tuple[float, float]:
    """所有图、所有队伍的可走格子合起来取 `p_lo ~ p_hi`，做**统一**色标。"""
    vals = []
    for per_team in probs.values():
        for p in per_team.values():
            if np.isfinite(p).any():
                vals.append(p[np.isfinite(p)])
    if not vals:
        return 0.0, 1.0
    v = np.concatenate(vals)
    a, b = np.percentile(v, [lo, hi])
    if b - a < 1e-6:
        a, b = float(v.min()), float(max(v.max(), v.min() + 1e-6))
    return float(a), float(b)
