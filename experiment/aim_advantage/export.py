"""导出：把训练好的 `z(x, y, map)` 算到 `G²` 栅格上，一张图**一片场**。

## 交付什么

    out/<map>/mask.npy     (G,G) bool      雷达底图上画实了的格子（"能不能走"）
    out/<map>/logit.npy    (G,G) float32   z − 该图中位数，不可走处 NaN
    out/<map>/sigmoid.npy  (G,G) float32   同一片场的 σ（概率刻度），不可走处 NaN
    out/<map>/grid.npz     上面几样 + grid / center / vlim / prob_scale，一个文件带走
    out/<map>/meta.json    图名 / 对数 / 中位数 / 色标上端 / 场本身和两队击杀者站位的统计
    out/<map>/logit.png    整张图一片场，压在雷达底图上
    out/<map>/sigmoid.png  同一片场换到概率刻度画一遍
    out/<map>/mask.png     能走 / 不能走

## 为什么要减掉中位数

模型的输出只在**同一张图内部**有意义：把一张图上所有位置同时 +c，任意一对的差值不变，
损失完全一样。所以 `z` 的绝对水平是不可辨识的，画绝对值等于画一个随机的常数。减去
**该图所有可走格子的中位数**之后：

* 0 = 这张图的中位站位，红 = 比中位强，蓝 = 比中位弱；
* 跨图可比（每张图自己归零）。

色标是**发散的、以 0 为中心**，上下端取交付的所有图合起来的 p99（`shared_vlim`），所以两张
图之间深浅可以直接比。

## sigmoid 图画的是什么

`σ(z − 该图中位数)`，**不是** `σ(z)`：`z` 的绝对水平不可辨识（见上一节），`σ(原值)` 会跟着
那个自由常数整体平移 —— 一张全 0.9 的图不代表"哪儿都占优"，只代表中位数被画到了 0.9。减完
中位数之后 0.5 有确切含义：**和中位站位对枪赢一半**。而 `σ(z_k − z_v)` 本来就是模型对"这一
枪"的预测，所以这张图就是模型自己的概率读数，和 `logit.png` 一一对应（`σ` 单调，形状完全
一样，只是换了根坐标轴）。

色标以 0.5 为中心，半幅 `σ(vlim) − 0.5`：和 logit 图共用同一个 `vlim`（`prob_scale`），两张
图饱和到顶的格子一致。

## CT 和 T 现在怎么读

模型不吃队伍（见 `model.py`），所以只有一片场 —— "CT 相对 T 强多少"不是两张图的差，而是
**两队击杀者站位上的 `z` 均值之差**（`meta["ct_minus_t"]`）：正值 = 击杀者的站位整体上更
偏 CT 那一侧。这个量在损失里是可辨识的（每对样本两人必然不同队），口径和上一版两张图相减
一致，只是现在它是从一片场里统计出来的。
"""

from __future__ import annotations

import numpy as np
import torch

from experiment.aim_advantage import render
from experiment.aim_advantage.data import (
    GRID,
    N_TEAMS,
    TEAM_NAMES,
    MapFrame,
    PairScan,
    cell_centers,
    cell_of,
    walkable_from_radar,
)
from experiment.aim_advantage.model import predict_logits
from experiment.aim_advantage.train import write_json


def predict_field(model: torch.nn.Module, frame: MapFrame, grid: int = GRID,
                  *, batch: int = 1 << 18) -> tuple[np.ndarray, float]:
    """`(raw logit (G,G), 该图的中位数)`。下标 `[j, i]`（行 = y）。"""
    device = next(model.parameters()).device
    xc, yc = cell_centers(grid)
    xx, yy = np.meshgrid(xc, yc)                     # (G,G)，xx 沿列变、yy 沿行变
    xy = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)
    n = xy.shape[0]
    raw = predict_logits(
        model, torch.from_numpy(xy).to(device),
        torch.full((n,), int(frame.map_id), dtype=torch.long, device=device), batch=batch,
    ).float().cpu().numpy().reshape(grid, grid)
    #: 中位数只在**可走**格子上取：雷达背景上的值是模型对"地图外"的外推，不该参与定零。
    return raw, float(np.median(raw[walkable_from_radar(frame, grid)]))


def centered(raw: np.ndarray, center: float, mask: np.ndarray) -> np.ndarray:
    """`raw − 该图的中位数`，不可走处填 NaN（画图那边靠它判"没有值"）。"""
    return np.where(mask, raw - center, np.nan).astype(np.float32)


def shared_vlim(z: dict[str, np.ndarray]) -> float:
    """交付的所有图合起来的 `|z|` p99 —— 发散色标的上下端（NaN 自动跳过）。"""
    vals = np.concatenate([z[name][np.isfinite(z[name])] for name in z])
    return float(np.percentile(np.abs(vals), 99.0))


def to_prob(z: np.ndarray) -> np.ndarray:
    """`σ(z)`。传进来的 `z` 已经减过中位数，所以 0.5 = "和中位站位对枪五五开"。

    NaN（不可走处）自然传成 NaN：`σ` 在 NaN 上还是 NaN，画图那边靠它判透明。
    """
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def prob_scale(vlim: float) -> tuple[float, float]:
    """概率色标两端 `(lo, hi) = (σ(−vlim), σ(+vlim))`，以 0.5 为中心。

    拿**同一个 `vlim`** 换算，`logit.png` 和 `sigmoid.png` 饱和到顶的格子就是同一批。
    """
    hi = float(1.0 / (1.0 + np.exp(-vlim)))
    return 1.0 - hi, hi


def export_map(
    frame: MapFrame,
    z: np.ndarray,
    *,
    scan: PairScan,
    center: float,
    vlim: float,
    grid: int = GRID,
    out_dir: str | None = None,
    draw: bool = True,
    note: str = "",
) -> dict:
    """一张图的全部产物（数组 + 三张 png）。`out_dir=None` 就只算不写。

    `scan` 是这张图的 eval 对（`data.PairScan`），只用来数对数、以及统计**两队击杀者站位**
    上的场值 —— 模型看不到队伍，这个统计就是"一片场对两队都成立"的证据。
    """
    from pathlib import Path

    mask = walkable_from_radar(frame, grid)
    v = z[mask]
    p = to_prob(z)
    vp = p[mask]
    lo, hi = prob_scale(vlim)
    meta: dict = {
        "name": frame.name,
        "map_id": int(frame.map_id),
        "grid": int(grid),
        #: 一次击杀 = 一条轨迹；训练时每条轨迹出 `T` 行（`n_rows`）。
        "n_pairs": int(scan.n_pairs),
        "n_rows": int(scan.n_rows),
        "center": float(center),
        "vlim": float(vlim),
        "prob_scale": [lo, hi],
        "cells_walkable": int(mask.sum()),
        "field": {
            "mean": float(v.mean()),
            "p1": float(np.percentile(v, 1.0)),
            "p99": float(np.percentile(v, 99.0)),
            "pos_frac": float((v > 0).mean()),
        },
        #: 概率刻度上的同一片场：`mean` 和中位数取 0.5 对齐（一片场自己归零），
        #: 所以 `mean` 偏离 0.5 的程度就是"这张图的场整体偏红/偏蓝"。
        "prob": {
            "mean": float(vp.mean()),
            "p1": float(np.percentile(vp, 1.0)),
            "p99": float(np.percentile(vp, 99.0)),
            "above_half_frac": float((vp > 0.5).mean()),
        },
        "duels": {},
        "files": {},
    }
    #: 击杀者站位上的场值（已减中位数），按杀手队伍拆。**只取击杀当帧**（`last_rows`）：
    #: 整条轨迹都算进来会把"走位经过"当成"击杀站位"。`z` 在不可走处是 NaN（击杀点偶尔
    #: 落在雷达没画到的格子上），先滤掉再统计。
    last = scan.k[scan.last_rows]
    i, j = cell_of(last[:, 0], last[:, 1], grid)
    zk = z[j, i]
    for t in range(N_TEAMS):
        got = zk[scan.kteam == t]
        got = got[np.isfinite(got)]
        meta["duels"][TEAM_NAMES[t]] = {
            "n": int(got.size),
            "mean": float(got.mean()) if got.size else float("nan"),
            "pos_frac": float((got > 0).mean()) if got.size else float("nan"),
        }
    #: 同一张图内 CT 相对 T 的整体高低（可辨识量，见模块 docstring）。正值 = CT 更占优。
    meta["ct_minus_t"] = meta["duels"]["CT"]["mean"] - meta["duels"]["T"]["mean"]

    if out_dir is None:
        return meta

    d = Path(out_dir) / frame.name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "mask.npy", mask)
    np.save(d / "logit.npy", z)
    np.save(d / "sigmoid.npy", p)
    np.savez_compressed(
        d / "grid.npz",
        logit=z, sigmoid=p, mask=mask,
        grid=np.int32(grid), center=np.float32(center), vlim=np.float32(vlim),
        prob_scale=np.float32([lo, hi]),
    )
    if draw:
        render.figure_logit(frame, z, d / "logit.png", vlim=vlim, grid=grid, mask=mask,
                            note=note)
        render.figure_sigmoid(frame, p, d / "sigmoid.png", lo=lo, hi=hi, grid=grid,
                              mask=mask, note=note)
        render.figure_mask(frame, mask, d / "mask.png", grid=grid)
    meta["files"] = {
        "mask": "mask.npy",
        "logit": "logit.npy",
        "sigmoid": "sigmoid.npy",
        "grid": "grid.npz",
        "figure": "logit.png" if draw else None,
        "sigmoid_figure": "sigmoid.png" if draw else None,
        "mask_figure": "mask.png" if draw else None,
    }
    write_json(d / "meta.json", meta)
    return meta
