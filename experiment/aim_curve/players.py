"""按选手聚合「对枪胜率曲线」：每人一条均值曲线 + 逐人数据 / 图。

对每一条击杀（`kills` 表一行，`p_victim` = P(受害者赢)）：

* 击杀者视角：``c_killer = [1 - p_victim, 1.0]``
* 被击杀者视角：``c_victim = [p_victim, 0.0]``（正好是 ``1 - c_killer``）

最后补的那个点代表 `player_death` 事件本身：击杀者 100%，被击杀者 0%。
数据里 `kill_seconds - window_end_seconds` 恒为 ``1/64`` 秒，所以补点的
x 是 ``+1/64``，不是重复的 0。

把某个选手作为击杀者 / 被击杀者的所有曲线放在一起，逐 tick 取算术平均，
就是「这个选手的对枪胜率随时间变化」。端点天然等于他的击杀占比。

输出（默认 ``experiment/aim_curve/out/players``）：

    players.npz            所有选手的均值 / 标准差 / 标准误 / 分位数 / 计数
    duels.npz              每一条击杀的击杀者视角曲线 + 双方选手下标
    players_summary.csv    一人一行：计数、关键时刻的值、AUC、趋势
    curves/<player>.csv    一人一个逐 tick 明细
    plots/<player>.png     一人一张图
    _overview.png          所有选手的总览
    README.md              口径说明

用法::

    python -m experiment.aim_curve.players
    python -m experiment.aim_curve.players --no-plots
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from experiment.aim_curve.store import (
    CURVE_FRAMES,
    CURVE_T,
    TICK_HZ,
    load_curves,
)

try:  # numpy >= 2.0
    _trapezoid = np.trapezoid
except AttributeError:  # numpy 1.x
    _trapezoid = np.trapz

#: 补点相对最后活帧的偏移：`player_death` 比 `window_end` 晚一个 tick。
FINAL_DT = 1.0 / TICK_HZ

#: 聚合曲线的 x 轴：129 个原始点 + 击杀事件那一点。
PLAYER_T = np.concatenate([CURVE_T, [CURVE_T[-1] + FINAL_DT]])

#: 画图用的颜色。
BLUE = "#2b6cb0"
RED = "#c53030"
GRAY = "#718096"
LIGHT = "#e2e8f0"

#: 关键时刻（秒，相对最后活帧）。
KEY_TIMES = (-2.0, -1.5, -1.0, -0.5, -0.25, -0.1, 0.0, FINAL_DT)


# ═══════════════════════════════════════════════════════════════════════════
# 聚合
# ═══════════════════════════════════════════════════════════════════════════


def build_players(data: dict[str, Any]) -> dict[str, Any]:
    """把 :func:`load_curves` 的结果聚合成「一人一条曲线」。

    返回的字典直接喂给 :func:`write_npz` / :func:`write_summary_csv`。
    """
    p_victim = np.asarray(data["p_victim"], dtype=np.float64)
    if p_victim.ndim != 2 or p_victim.shape[1] != CURVE_FRAMES:
        raise ValueError(f"p_victim 形状不对：{p_victim.shape}")

    n_kills_total = p_victim.shape[0]
    names = sorted(set(data["killer"]) | set(data["victim"]), key=str.casefold)
    if len(names) != len({n.casefold() for n in names}):
        raise ValueError("选手名大小写折叠后有重复")
    index = {name: i for i, name in enumerate(names)}
    n_players = len(names)

    killer_idx = np.fromiter(
        (index[name] for name in data["killer"]), dtype=np.int32, count=n_kills_total
    )
    victim_idx = np.fromiter(
        (index[name] for name in data["victim"]), dtype=np.int32, count=n_kills_total
    )

    # 击杀者视角：P(击杀者赢)，末点补 1。
    killer_curve = np.concatenate(
        [1.0 - p_victim, np.ones((n_kills_total, 1), dtype=np.float64)], axis=1
    )
    # 被击杀者视角：1 - 击杀者曲线，末点自然是 0。
    victim_curve = 1.0 - killer_curve

    mean = np.full((n_players, CURVE_FRAMES + 1), np.nan, dtype=np.float32)
    std = np.full_like(mean, np.nan)
    se = np.full_like(mean, np.nan)
    p10 = np.full_like(mean, np.nan)
    p25 = np.full_like(mean, np.nan)
    p50 = np.full_like(mean, np.nan)
    p75 = np.full_like(mean, np.nan)
    p90 = np.full_like(mean, np.nan)
    mean_killer = np.full_like(mean, np.nan)
    std_killer = np.full_like(mean, np.nan)
    mean_victim = np.full_like(mean, np.nan)
    std_victim = np.full_like(mean, np.nan)

    n_kills = np.zeros(n_players, dtype=np.int32)
    n_deaths = np.zeros(n_players, dtype=np.int32)

    for i in range(n_players):
        kc = killer_curve[killer_idx == i]
        vc = victim_curve[victim_idx == i]
        nk, nd = len(kc), len(vc)
        n_kills[i], n_deaths[i] = nk, nd
        pieces = []
        if nk:
            pieces.append(kc)
        if nd:
            pieces.append(vc)
        if not pieces:
            continue
        allc = np.concatenate(pieces, axis=0)

        mean[i] = allc.mean(axis=0)
        std[i] = allc.std(axis=0, ddof=1) if len(allc) > 1 else 0.0
        se[i] = std[i] / math.sqrt(len(allc))
        q = np.quantile(allc, [0.10, 0.25, 0.50, 0.75, 0.90], axis=0)
        p10[i], p25[i], p50[i], p75[i], p90[i] = q

        if nk:
            mean_killer[i] = kc.mean(axis=0)
            std_killer[i] = kc.std(axis=0, ddof=1) if nk > 1 else 0.0
        if nd:
            mean_victim[i] = vc.mean(axis=0)
            std_victim[i] = vc.std(axis=0, ddof=1) if nd > 1 else 0.0

    n_duels = n_kills + n_deaths
    kill_share = np.divide(
        n_kills, n_duels, out=np.zeros(n_players, dtype=np.float64), where=n_duels > 0
    )

    if not np.allclose(mean[:, -1], kill_share, atol=1e-6, rtol=0):
        raise AssertionError("端点均值不等于击杀占比")
    if not np.all(np.isfinite(mean)):
        raise AssertionError("有选手没有对枪数据")
    if int(n_kills.sum()) != n_kills_total or int(n_deaths.sum()) != n_kills_total:
        raise AssertionError("击杀 / 被击杀计数不等于总击杀数")

    return {
        "names": np.asarray(names, dtype=str),
        "t": PLAYER_T.astype(np.float64),
        "mean": mean,
        "std": std,
        "se": se,
        "p10": p10,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p90": p90,
        "mean_killer": mean_killer,
        "std_killer": std_killer,
        "mean_victim": mean_victim,
        "std_victim": std_victim,
        "n_kills": n_kills,
        "n_deaths": n_deaths,
        "n_duels": n_duels.astype(np.int32),
        "kill_share": kill_share.astype(np.float32),
        "killer_curve": killer_curve.astype(np.float32),
        "killer_idx": killer_idx,
        "victim_idx": victim_idx,
        "n_kills_total": n_kills_total,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 落盘
# ═══════════════════════════════════════════════════════════════════════════


def write_npz(agg: dict[str, Any], out_dir: Path) -> None:
    """写 ``players.npz``（聚合）和 ``duels.npz``（逐杀原始曲线）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "players.npz",
        names=agg["names"],
        t=agg["t"],
        mean=agg["mean"],
        std=agg["std"],
        se=agg["se"],
        p10=agg["p10"],
        p25=agg["p25"],
        p50=agg["p50"],
        p75=agg["p75"],
        p90=agg["p90"],
        mean_killer=agg["mean_killer"],
        std_killer=agg["std_killer"],
        mean_victim=agg["mean_victim"],
        std_victim=agg["std_victim"],
        n_kills=agg["n_kills"],
        n_deaths=agg["n_deaths"],
        n_duels=agg["n_duels"],
        kill_share=agg["kill_share"],
    )
    np.savez(
        out_dir / "duels.npz",
        t=agg["t"],
        curve=agg["killer_curve"],
        killer_idx=agg["killer_idx"],
        victim_idx=agg["victim_idx"],
    )


def _at(t: np.ndarray, curve: np.ndarray, x: float) -> float:
    """取离 ``x`` 最近的那个 tick 的值。"""
    return float(curve[int(np.argmin(np.abs(t - x)))])


def write_summary_csv(agg: dict[str, Any], path: Path) -> None:
    """一人一行：计数、关键时刻的值、AUC、趋势。"""
    t = agg["t"]
    fields = [
        "player", "n_kills", "n_deaths", "n_duels", "kill_share",
        "p_at_-2s", "p_at_-1.5s", "p_at_-1s", "p_at_-0.5s",
        "p_at_-0.25s", "p_at_-0.1s", "p_at_0s", "p_at_death",
        "delta_start_death", "avg_win_prob", "min_win_prob", "t_min",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, name in enumerate(agg["names"]):
            curve = agg["mean"][i].astype(np.float64)
            # 末点是补的实际结果（0/1），不是模型预测，不参与「最小预测值」。
            j_min = int(np.argmin(curve[:-1]))
            row = {
                "player": str(name),
                "n_kills": int(agg["n_kills"][i]),
                "n_deaths": int(agg["n_deaths"][i]),
                "n_duels": int(agg["n_duels"][i]),
                "kill_share": f"{float(agg['kill_share'][i]):.6f}",
                "p_at_-2s": _at(t, curve, -2.0),
                "p_at_-1.5s": _at(t, curve, -1.5),
                "p_at_-1s": _at(t, curve, -1.0),
                "p_at_-0.5s": _at(t, curve, -0.5),
                "p_at_-0.25s": _at(t, curve, -0.25),
                "p_at_-0.1s": _at(t, curve, -0.1),
                "p_at_0s": _at(t, curve, 0.0),
                "p_at_death": float(curve[-1]),
                "delta_start_death": float(curve[-1] - curve[0]),
                "avg_win_prob": float(
                    _trapezoid(curve, t) / (t[-1] - t[0])
                ),
                "min_win_prob": float(curve[j_min]),
                "t_min": float(t[j_min]),
            }
            writer.writerow(row)


def write_player_csvs(agg: dict[str, Any], curve_dir: Path) -> dict[str, str]:
    """一人一个逐 tick CSV；返回 ``player -> 文件名 stem``。"""
    if curve_dir.exists():
        shutil.rmtree(curve_dir)
    curve_dir.mkdir(parents=True, exist_ok=True)

    t = agg["t"]
    stems: dict[str, str] = {}
    used: set[str] = set()
    for i, name in enumerate(agg["names"]):
        stem = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(name))
        base, n = stem, 2
        while stem.casefold() in used:
            stem = f"{base}_{n}"
            n += 1
        used.add(stem.casefold())
        stems[str(name)] = stem

        path = curve_dir / f"{stem}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "t_seconds", "mean_win_prob", "std", "se",
                "p10", "p25", "median", "p75", "p90",
                "mean_as_killer", "mean_as_victim",
            ])
            for j in range(len(t)):
                writer.writerow([
                    f"{t[j]:.6f}",
                    f"{agg['mean'][i, j]:.6f}",
                    f"{agg['std'][i, j]:.6f}",
                    f"{agg['se'][i, j]:.6f}",
                    f"{agg['p10'][i, j]:.6f}",
                    f"{agg['p25'][i, j]:.6f}",
                    f"{agg['p50'][i, j]:.6f}",
                    f"{agg['p75'][i, j]:.6f}",
                    f"{agg['p90'][i, j]:.6f}",
                    f"{agg['mean_killer'][i, j]:.6f}",
                    f"{agg['mean_victim'][i, j]:.6f}",
                ])
    return stems


def write_readme(
    agg: dict[str, Any],
    out_dir: Path,
    dpi: int,
    *,
    db_path: Optional[Path] = None,
    stages: Optional[list[str]] = None,
) -> None:
    n_players = len(agg["names"])
    n_duels = int(agg["n_duels"].sum())
    min_n = int(agg["n_duels"].min())
    max_n = int(agg["n_duels"].max())
    err = float(np.max(np.abs(agg["mean"][:, -1] - agg["kill_share"])))
    source = str(db_path) if db_path is not None else "experiment/aim_curve/out/aim_curve.db"
    stage_line = (
        f"覆盖 stage：{' / '.join(stages)}。\n" if stages else ""
    )
    text = f"""# 按选手聚合的对枪胜率曲线

数据源：`{source}`（{agg['n_kills_total']} 条击杀）。{stage_line}
本目录由 `python -m experiment.aim_curve.players` 生成。

## 口径

每一条击杀都有 `p_victim` = **P(受害者赢下这次对枪)**，模型两个方向精确互补：

```
P(击杀者赢) = 1 - p_victim
```

对击杀者补一个「击杀事件」点，得到：

```
C_killer = [1 - p_victim, 1.0]      # 130 个点；最后一点 = 100%
C_victim = 1 - C_killer = [p_victim, 0.0]   # 最后一点 = 0%
```

补点的 x 是 `+1/64 s`：所有击杀的 `kill_seconds - window_end_seconds`
都恰好是 `1/64 s`，所以它就是 `player_death` 事件本身，不是重复的 0。

对选手 p，收集：

* p 作为击杀者的全部 `C_killer`；
* p 作为被击杀者的全部 `C_victim`（已做 `1 - x`，描述的是 p 的胜率）。

逐 tick 取**算术平均**，就是 `players.npz["mean"]` 里的一行。端点因此等于
p 的击杀占比 `n_kills / (n_kills + n_deaths)`；本目录的端点校验最大误差
`{err:.2e}`。

`t = -2.0 … 0.0` 是模型的 129 个原始 tick，`+{FINAL_DT:.6f}` 是补的击杀事件点。
`0` = 受害者最后一个活帧（回放页的 `duel.t1`）。

## 文件

| 文件 | 内容 |
|---|---|
| `players.npz` | 聚合数据：`names (P,)`、`t (130,)`、`mean/std/se (P,130)`、`p10/p25/p50/p75/p90`、`mean_killer/mean_victim`、`n_kills/n_deaths/n_duels`、`kill_share` |
| `duels.npz` | 逐杀原始数据：`curve (N,130)` = 击杀者视角曲线（末点 1）、`killer_idx/victim_idx` 指向 `names` |
| `players_summary.csv` | 一人一行：计数、-2 s / -1.5 s / … / 0 s / 击杀点的值、`delta_start_death`、时间平均胜率、最小值（不含末点） |
| `curves/<player>.csv` | 一人一个 130 行明细：均值、标准差、标准误、分位数、击杀者/被击杀者分线 |
| `plots/<player>.png` | 一人一张图：均值 ± 95% CI、击杀占比、样本量 |
| `_overview.png` | 全部 {n_players} 名选手的小图总览（按名字排序） |

## 读法

* 曲线是**平均概率**，不是某个选手的「实力轨迹」：它混合了该选手所有击杀
  和所有死亡，端点必然等于击杀占比。
* 因此末点之前可能出现「越接近击杀反而越低」：混合曲线里被击杀侧的塌缩
  会把均值拉下去，末点再跳到实际击杀占比。末点用虚线画，表示它不是模型
  预测；想看纯击杀侧的趋势，用 `mean_as_killer` / `curves/*.csv` 里的
  `mean_as_killer` 列。
* 击杀者分线（`mean_as_killer`）末点为 1，被击杀者分线（`mean_as_victim`）
  末点为 0；两条线按 `n_kills : n_deaths` 加权就是总均值。
* 接近 0 的那一端是「死前 2 秒模型已经看完的信息」，不是赛前先验。
* 每名选手的样本量 {min_n}–{max_n} 次对枪；`std` 是个体曲线的离散度，
  图中画的是 `mean ± 1.96 * se`（95% 置信区间），不是个体分布。
* 逐人图的 y 轴按该选手自己的均值 ± CI 收紧，便于看形状；跨选手比较看
  `_overview.png`（所有小图共用收紧后的 y 轴）。

## 复现

```bash
python -m experiment.aim_curve.players
```

可选：`--db <path>`、`--out <dir>`、`--dpi {dpi}`、`--no-plots`、
`--no-overview`。

## 关键数字

* 选手：**{n_players}**
* 击杀（对枪）：**{agg['n_kills_total']}**
* 选手视角曲线：**{n_duels}**（每条击杀贡献 2 条）
* 每人样本：{min_n}–{max_n}
* 曲线点：{len(agg['t'])}（129 原始 + 1 击杀事件）
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 画图
# ═══════════════════════════════════════════════════════════════════════════


def _setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    plt._percent_formatter = PercentFormatter(1.0, decimals=0)
    return plt


def plot_player(
    plt: Any,
    name: str,
    t: np.ndarray,
    mean: np.ndarray,
    se: np.ndarray,
    n_kills: int,
    n_deaths: int,
    out_path: Path,
    dpi: int,
) -> None:
    """一张图：均值曲线 + 95% CI + 端点（击杀占比）。"""
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    n = n_kills + n_deaths
    share = n_kills / n if n else 0.0
    delta = float(mean[-1] - mean[0])

    lo = mean - 1.96 * se
    hi = mean + 1.96 * se

    ax.axhline(0.5, color=GRAY, lw=0.9, ls=(0, (4, 3)), alpha=0.65, zorder=0)
    # 末点是补的实际结果，不是模型预测，不给它画置信区间。
    ax.fill_between(
        t[:-1], lo[:-1], hi[:-1],
        color=BLUE, alpha=0.16, lw=0, label="95% 置信区间",
    )
    ax.plot(t[:-1], mean[:-1], color=BLUE, lw=2.4, label="均值", zorder=3)
    # 末点是补的实际结果，用虚线画最后 1/64 s 的跳变，避免被误读成模型预测。
    ax.plot(
        t[-2:], mean[-2:],
        color=BLUE, lw=2.0, ls=(0, (3, 2)), zorder=3,
    )
    ax.axvline(0.0, color=GRAY, lw=1.0, ls=":", alpha=0.85, zorder=1)
    ax.plot(t[-1], mean[-1], "o", ms=7.5, color=RED, zorder=5)
    ax.annotate(
        f"{share:.1%}",
        (t[-1], mean[-1]),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=RED,
        annotation_clip=False,
    )

    ax.set_title(str(name), loc="left", fontsize=17, fontweight="bold", pad=16)
    ax.text(
        0.0, 1.012,
        f"对枪胜率曲线 · {n} 次对枪（击杀 {n_kills} / 被击杀 {n_deaths}）",
        transform=ax.transAxes,
        fontsize=10,
        color=GRAY,
        va="bottom",
        ha="left",
    )

    ax.text(
        0.015, 0.975,
        f"样本  {n} 次\n"
        f"击杀占比  {share:.1%}\n"
        f"Δ(-2 s → 末点)  {delta:+.1%}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        color="#2d3748",
        linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=LIGHT, alpha=0.92),
    )

    ax.set_xlim(-2.03, 0.065)
    ax.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax.set_xlabel(
        "相对击杀时刻（秒）· 0 = 最后活帧 · 末点 = 实际击杀结果",
        fontsize=10,
    )
    ax.set_ylabel("P(赢下这次对枪)", fontsize=10)
    ax.yaxis.set_major_formatter(plt._percent_formatter)

    # y 轴按均值 ± CI 收紧（不是 0..1），否则曲线变化会看不见。
    lo_y = float(np.min(lo)) - 0.02
    hi_y = float(np.max(hi)) + 0.02
    if hi_y - lo_y < 0.12:
        mid = (lo_y + hi_y) / 2
        lo_y, hi_y = mid - 0.06, mid + 0.06
    ax.set_ylim(max(0.0, lo_y), min(1.0, hi_y))

    ax.grid(axis="y", color=LIGHT, lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cbd5e0")
    ax.tick_params(colors="#4a5568", labelsize=9)

    ax.annotate(
        "0 = 最后活帧",
        xy=(0.0, 0.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, 5),
        textcoords="offset points",
        fontsize=8,
        color=GRAY,
    )

    ax.legend(
        loc="lower left",
        fontsize=9,
        frameon=True,
        framealpha=0.9,
        edgecolor=LIGHT,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_overview(
    plt: Any,
    agg: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> None:
    """8 列小图总览，按名字排序。"""
    names = agg["names"]
    n = len(names)
    ncols = 8
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 2.55, nrows * 2.45),
        sharex=True, sharey=True,
    )
    axes = np.atleast_2d(axes)
    t = agg["t"]

    # 总览要能看出形状：所有小图共用同一个收紧后的 y 轴，而不是 0..1。
    means = agg["mean"]
    y_lo = max(0.0, float(np.min(means)) - 0.02)
    y_hi = min(1.0, float(np.max(means)) + 0.02)
    y_lo = min(y_lo, 0.48)
    y_hi = max(y_hi, 0.52)
    y_ticks = [v for v in (0.4, 0.45, 0.5, 0.55, 0.6) if y_lo <= v <= y_hi]
    if len(y_ticks) < 3:
        y_ticks = np.linspace(y_lo, y_hi, 3)

    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        if i >= n:
            ax.axis("off")
            continue
        ax.axhline(0.5, color=GRAY, lw=0.6, ls=(0, (3, 3)), alpha=0.7)
        ax.plot(t, agg["mean"][i], color=BLUE, lw=1.25)
        ax.plot(t[-1], agg["mean"][i, -1], "o", ms=3.0, color=RED)
        ax.set_xlim(-2.04, 0.06)
        ax.set_ylim(y_lo, y_hi)
        ax.set_title(str(names[i]), fontsize=8.2, pad=2.5)
        ax.tick_params(labelsize=5.5, length=2, pad=1.5)
        ax.set_xticks([-2.0, -1.0, 0.0])
        ax.set_yticks(y_ticks)
        ax.yaxis.set_major_formatter(plt._percent_formatter)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for r in range(nrows - 1):
        for c in range(ncols):
            axes[r, c].tick_params(labelbottom=False)
    for r in range(nrows):
        for c in range(1, ncols):
            axes[r, c].tick_params(labelleft=False)

    fig.suptitle(
        f"{n} 名选手 · 平均对枪胜率曲线（按名字排序）",
        fontsize=17, y=0.997,
    )
    fig.text(
        0.5, 0.977,
        "每格：逐 tick 均值；红点 = 端点 = 击杀占比；横轴 -2 s → +15.6 ms。",
        ha="center", fontsize=9.5, color=GRAY,
    )
    fig.text(0.008, 0.5, "P(赢下对枪)", va="center", rotation="vertical", fontsize=10)
    fig.text(0.5, 0.012, "相对击杀时刻（秒）", ha="center", fontsize=10)
    fig.subplots_adjust(
        left=0.045, right=0.995, top=0.952, bottom=0.04,
        wspace=0.18, hspace=0.32,
    )
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════


def main(argv: Optional[list[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="python -m experiment.aim_curve.players",
        description="按选手聚合对枪胜率曲线，写 NPZ / CSV / 逐人图。",
    )
    parser.add_argument("--db", default=str(here / "out" / "aim_curve.db"),
                        help="aim_curve.db 路径")
    parser.add_argument("--out", default=str(here / "out" / "players"),
                        help="输出目录")
    parser.add_argument("--dpi", type=int, default=160, help="逐人图 DPI")
    parser.add_argument("--no-plots", action="store_true", help="只写数据，不画图")
    parser.add_argument("--no-overview", action="store_true", help="不画总览图")
    args = parser.parse_args(argv)

    t0 = time.time()
    db_path = Path(args.db)
    out_dir = Path(args.out)
    if not db_path.exists():
        parser.error(f"找不到 {db_path}")

    print(f"读取 {db_path} …")
    data = load_curves(db_path)
    print(f"  {len(data['p_victim'])} 条击杀 / "
          f"{len(set(data['killer']) | set(data['victim']))} 名选手")

    agg = build_players(data)
    n_players = len(agg["names"])
    n_duels = int(agg["n_duels"].sum())
    err = float(np.max(np.abs(agg["mean"][:, -1] - agg["kill_share"])))
    print(f"聚合：{n_players} 名选手 / {n_duels} 条选手视角曲线")
    print(f"校验：端点 = 击杀占比，最大误差 {err:.2e}")

    write_npz(agg, out_dir)
    write_summary_csv(agg, out_dir / "players_summary.csv")
    stems = write_player_csvs(agg, out_dir / "curves")
    print(f"数据：{out_dir / 'players.npz'}")
    print(f"      {out_dir / 'duels.npz'}")
    print(f"      {out_dir / 'players_summary.csv'}")
    print(f"      {out_dir / 'curves'}（{len(stems)} 个 CSV）")

    if not args.no_plots:
        plt = _setup_matplotlib()
        plot_dir = out_dir / "plots"
        if plot_dir.exists():
            shutil.rmtree(plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        for i, name in enumerate(agg["names"]):
            plot_player(
                plt,
                str(name),
                agg["t"],
                agg["mean"][i],
                agg["se"][i],
                int(agg["n_kills"][i]),
                int(agg["n_deaths"][i]),
                plot_dir / f"{stems[str(name)]}.png",
                args.dpi,
            )
            if (i + 1) % 10 == 0 or i + 1 == n_players:
                print(f"  画图 {i + 1}/{n_players}")
        print(f"图片：{plot_dir}")

        if not args.no_overview:
            plot_overview(plt, agg, out_dir / "_overview.png", min(args.dpi, 120))
            print(f"      {out_dir / '_overview.png'}")

    write_readme(
        agg, out_dir, args.dpi, db_path=db_path,
        stages=sorted(s for s in set(data.get("stage", [])) if s),
    )
    print(f"说明：{out_dir / 'README.md'}")
    print(f"完成，用时 {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
